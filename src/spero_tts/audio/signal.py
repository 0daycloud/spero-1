"""Objective signal checks for the defect layer (docs/ruler-design.md §5).

Run these on the clip as the system produced it (decoded at its native rate, before standardisation): clipping
plateaus and digital-zero dropouts survive a pure gain change but not resampling or a lossy codec.
Thresholds here are provisional defaults; the defect layer fits its own cut-offs on labelled clips.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import maximum_filter1d, median_filter  # type: ignore[import-untyped]
from scipy.signal import lfilter, stft  # type: ignore[import-untyped]

from spero_tts.audio.io import as_mono
from spero_tts.audio.pauses import (
    FLOOR_DB,
    BoolArray,
    VadConfig,
    frame_levels_db,
    frame_samples,
    internal_pauses,
    speech_mask,
    speech_segments,
    true_runs,
)
from spero_tts.audio.whistle import whistle_metrics

P56_TIME_CONSTANT_S = 0.03
P56_HANGOVER_S = 0.2
P56_MARGIN_DB = 15.9


def _db(power: float) -> float:
    return max(10.0 * math.log10(power), FLOOR_DB) if power > 0 else FLOOR_DB


def _keep_runs(mask: BoolArray, min_run: int) -> BoolArray:
    out = np.zeros_like(mask)
    for start, end in zip(*true_runs(mask), strict=True):
        if end - start >= min_run:
            out[start:end] = True
    return out


def clipping_ratio(x: npt.ArrayLike, *, min_run: int = 3, rel_tol: float = 1e-6) -> float:
    """Share of samples on clipping plateaus: runs of at least min_run samples held at the clip's own positive or
    negative extreme. Works at any clip level and after a pure gain change."""
    a = as_mono(x).astype(np.float64)
    if a.size == 0:
        return 0.0
    clipped = np.zeros(a.size, dtype=np.bool_)
    for signed in (a, -a):
        peak = float(signed.max())
        if peak > 0:
            clipped |= _keep_runs(signed >= peak * (1.0 - rel_tol), min_run)
    return float(clipped.mean())


def dropout_runs(
    x: npt.ArrayLike,
    sr: int,
    *,
    floor_dbfs: float = -90.0,
    min_seconds: float = 0.005,
    flank_seconds: float = 0.02,
    flank_range_db: float = 35.0,
) -> list[tuple[float, float]]:
    """Runs of exact or near digital zero inside the speech span whose 20 ms flanks on both sides are at speech
    level, as (start, end) seconds. A hard-gated pause cut straight out of speech also qualifies."""
    a = as_mono(x)
    mask = speech_mask(a, sr)
    speech = np.flatnonzero(mask)
    if speech.size == 0:
        return []
    hop = frame_samples(sr, VadConfig().frame_s)
    span_start, span_end = int(speech[0]) * hop, min(a.size, (int(speech[-1]) + 1) * hop)
    speech_db = float(np.percentile(frame_levels_db(a, sr)[mask], 90))
    min_level = speech_db - flank_range_db
    flank = frame_samples(sr, flank_seconds)
    min_len = frame_samples(sr, min_seconds)
    near_zero = np.abs(a) <= 10.0 ** (floor_dbfs / 20.0)
    runs: list[tuple[float, float]] = []
    for start, end in zip(*true_runs(near_zero), strict=True):
        if end - start < min_len or start < span_start or end > span_end:
            continue
        before = a[max(0, start - flank) : start].astype(np.float64)
        after = a[end : end + flank].astype(np.float64)
        if before.size == 0 or after.size == 0:
            continue
        if _db(float(np.mean(before**2))) >= min_level and _db(float(np.mean(after**2))) >= min_level:
            runs.append((float(start / sr), float(end / sr)))
    return runs


@dataclass(frozen=True, slots=True)
class LevelJump:
    time_s: float
    delta_db: float


VOICING_WINDOW_S = 0.04
"""Each frame's voicing is measured over 40 ms from its start: two periods of a 70 Hz voice, at frame level."""
VOICING_F0_HZ = (70.0, 400.0)


def _voicing(a: npt.NDArray[np.float32], sr: int, frame_s: float) -> npt.NDArray[np.float64]:
    """Per-frame periodicity: the peak normalised cross-correlation of a 40 ms window with itself at lags of one
    70-400 Hz pitch period (1 for a periodic signal, about 0.1 for noise). Breaths, fricatives, clicks and noise
    floors score low; voiced speech scores 0.6-1."""
    hop = frame_samples(sr, frame_s)
    count = -(-a.size // hop) if a.size else 0
    n = max(hop, round(sr * VOICING_WINDOW_S))
    lo, hi = max(1, int(sr / VOICING_F0_HZ[1])), min(n - 2, math.ceil(sr / VOICING_F0_HZ[0]))
    if count == 0 or hi <= lo:
        return np.zeros(count, dtype=np.float64)
    padded = np.zeros((count - 1) * hop + n, dtype=np.float64)
    padded[: a.size] = a
    windows = sliding_window_view(padded, n)[::hop][:count]
    windows = windows - windows.mean(axis=1, keepdims=True)
    nfft = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(windows, nfft, axis=1)
    lags = np.arange(lo, hi + 1)
    r = np.fft.irfft(np.abs(spectrum) ** 2, nfft, axis=1)[:, lags]
    energy = np.cumsum(windows**2, axis=1)
    head = energy[:, n - 1 - lags]  # sum of w[0 : n - lag] ** 2
    tail = energy[:, -1:] - energy[:, lags - 1]  # sum of w[lag : n] ** 2
    nccf = r / np.sqrt(np.maximum(head * tail, 1e-30))
    return np.asarray(np.clip(nccf.max(axis=1), 0.0, 1.0), dtype=np.float64)


def level_jumps(
    x: npt.ArrayLike,
    sr: int,
    *,
    window_s: float = 0.75,
    min_jump_db: float = 8.0,
    frame_s: float = 0.02,
    min_voicing: float = 0.5,
    voiced_range_db: float = 30.0,
) -> list[LevelJump]:
    """Steps in the level of voiced speech: the median frame level of the window_s of voiced speech before a point
    against the window_s after it, so a level change across a sentence break counts.

    Only frames the VAD calls speech, that are periodic (`_voicing` at least `min_voicing`) and that are within
    `voiced_range_db` of the clip's loud voiced frames count. Breaths, fricatives, noise and pauses are left out:
    with them in, a window that straddles a breath or a quiet sentence ending reads 20 dB or more below its
    neighbour in clean speech, which is prosody, not a gain glitch."""
    a = as_mono(x)
    levels = frame_levels_db(a, sr, frame_s)
    voiced = speech_mask(a, sr, VadConfig(frame_s=frame_s))
    if voiced.any():
        voiced &= _voicing(a, sr, frame_s)[: voiced.size] >= min_voicing
    if voiced.any():
        voiced &= levels >= float(np.percentile(levels[voiced], 95)) - voiced_range_db
    active = np.flatnonzero(voiced)
    k = max(2, round(window_s / frame_s))
    if active.size < 2 * k:
        return []
    medians = np.median(sliding_window_view(levels[active], k), axis=1)
    bounds = np.arange(k, active.size - k + 1)
    delta = medians[bounds] - medians[bounds - k]
    hop = frame_samples(sr, frame_s) / sr
    taken: list[int] = []
    for i in np.argsort(-np.abs(delta), kind="stable"):
        if abs(delta[i]) < min_jump_db:
            break
        if all(abs(int(i) - j) >= k for j in taken):
            taken.append(_plateau_centre(delta, int(i)))
    return sorted(
        (LevelJump(time_s=float(active[bounds[i]] * hop), delta_db=float(delta[i])) for i in taken),
        key=lambda jump: jump.time_s,
    )


def _plateau_centre(delta: npt.NDArray[np.float64], i: int, tol_db: float = 1.0) -> int:
    """A step gives a flat run of near-equal median differences; its middle is the step."""
    floor = abs(delta[i]) - tol_db
    lo, hi = i, i
    while lo > 0 and np.sign(delta[lo - 1]) == np.sign(delta[i]) and abs(delta[lo - 1]) >= floor:
        lo -= 1
    while hi < delta.size - 1 and np.sign(delta[hi + 1]) == np.sign(delta[i]) and abs(delta[hi + 1]) >= floor:
        hi += 1
    return (lo + hi) // 2


def estimated_snr_db(x: npt.ArrayLike, sr: int, frame_s: float = 0.02) -> float:
    """90th minus 10th percentile of frame levels: loud speech against the quietest frames (the noise floor when
    the clip has pauses). Digital silence floors at -120 dB."""
    levels = frame_levels_db(x, sr, frame_s)
    if levels.size == 0:
        return 0.0
    return float(np.percentile(levels, 90) - np.percentile(levels, 10))


@dataclass(frozen=True, slots=True)
class ActiveLevel:
    level_db: float
    """Active speech level in dB relative to full scale (a full-scale square wave is 0 dB)."""
    activity: float
    """Share of samples counted as active, hangover included."""


def active_speech_level(x: npt.ArrayLike, sr: int) -> ActiveLevel:
    """ITU-T P.56 method B: 30 ms two-stage envelope, 200 ms hangover, 15.9 dB margin, interpolated on a
    0.25 dB threshold grid."""
    a = as_mono(x).astype(np.float64)
    energy = float(np.sum(a * a))
    if a.size == 0 or energy == 0.0:
        return ActiveLevel(FLOOR_DB, 0.0)
    g = math.exp(-1.0 / (sr * P56_TIME_CONSTANT_S))
    envelope = lfilter([1.0 - g], [1.0, -g], lfilter([1.0 - g], [1.0, -g], np.abs(a)))
    hang = max(1, round(sr * P56_HANGOVER_S)) + 1
    held = np.sort(maximum_filter1d(envelope, size=hang, origin=(hang - 1) // 2))
    top_db = 20.0 * math.log10(float(held[-1]))
    thresholds_db = np.arange(FLOOR_DB, top_db, 0.25)
    counts = held.size - np.searchsorted(held, 10.0 ** (thresholds_db / 20.0), side="left")
    active_db = 10.0 * np.log10(energy / np.maximum(counts, 1))
    margin = active_db - thresholds_db
    crossed = np.flatnonzero(margin <= P56_MARGIN_DB)
    if crossed.size == 0:
        return ActiveLevel(_db(energy / a.size), 1.0)
    j = int(crossed[0])
    if j == 0:
        return ActiveLevel(float(active_db[0]), float(counts[0] / a.size))
    t = (margin[j - 1] - P56_MARGIN_DB) / (margin[j - 1] - margin[j])
    level = float(active_db[j - 1] + t * (active_db[j] - active_db[j - 1]))
    activity = float((counts[j - 1] + t * (counts[j] - counts[j - 1])) / a.size)
    return ActiveLevel(level, activity)


def edge_silence_seconds(x: npt.ArrayLike, sr: int) -> tuple[float, float]:
    """(leading, trailing) non-speech seconds by the energy VAD. A clip with no speech is all edge on both sides."""
    a = as_mono(x)
    duration = a.size / sr
    segments = speech_segments(a, sr)
    if not segments:
        return duration, duration
    return segments[0][0], max(0.0, duration - segments[-1][1])


def effective_bandwidth_hz(
    x: npt.ArrayLike,
    sr: int,
    *,
    floor_db: float = 60.0,
    smooth_hz: float = 200.0,
    gate_db: float = 40.0,
) -> float:
    """Highest frequency whose smoothed long-term spectrum (loud frames only) is within floor_db of the
    100-4000 Hz peak. Shows upsampled 16/22/24 kHz sources and codec low-passes (Opus, low-rate MP3)."""
    a = as_mono(x).astype(np.float64)
    nperseg = 2048 if sr > 32000 else 1024
    if a.size < nperseg:
        a = np.concatenate([a, np.zeros(nperseg - a.size)])
    f, _, z = stft(a, fs=sr, window="hann", nperseg=nperseg, noverlap=nperseg // 2, boundary=None, padded=False)
    power = np.abs(z) ** 2
    frame_power = power.sum(axis=0)
    if not np.any(frame_power > 0):
        return 0.0
    frame_db = 10.0 * np.log10(np.maximum(frame_power, 1e-30))
    spectrum = power[:, frame_db > frame_db.max() - gate_db].mean(axis=1)
    width = max(3, round(smooth_hz / (sr / nperseg)) | 1)
    smooth = median_filter(10.0 * np.log10(np.maximum(spectrum, 1e-30)), size=width, mode="nearest")
    body = (f >= 100.0) & (f <= 4000.0)
    reference = float(smooth[body].max()) if np.any(body) else float(smooth.max())
    return float(f[np.flatnonzero(smooth >= reference - floor_db)[-1]])


@dataclass(frozen=True, slots=True)
class SignalReport:
    duration_s: float
    sample_rate: int
    clipping_ratio: float
    dropouts: tuple[tuple[float, float], ...]
    level_jumps: tuple[LevelJump, ...]
    estimated_snr_db: float
    active_level_db: float
    activity: float
    leading_silence_s: float
    trailing_silence_s: float
    effective_bandwidth_hz: float
    pauses: tuple[tuple[float, float], ...]
    longest_pause_s: float
    whistle_peakiness_db: float | None
    whistle_hb_level_db: float | None


def analyse_signal(x: npt.ArrayLike, sr: int, min_pause_s: float = 1.0) -> SignalReport:
    a = as_mono(x)
    level = active_speech_level(a, sr)
    lead, trail = edge_silence_seconds(a, sr)
    pauses = internal_pauses(a, sr, min_pause_s)
    whistle = whistle_metrics(a, sr)
    return SignalReport(
        duration_s=a.size / sr,
        sample_rate=sr,
        clipping_ratio=clipping_ratio(a),
        dropouts=tuple(dropout_runs(a, sr)),
        level_jumps=tuple(level_jumps(a, sr)),
        estimated_snr_db=estimated_snr_db(a, sr),
        active_level_db=level.level_db,
        activity=level.activity,
        leading_silence_s=lead,
        trailing_silence_s=trail,
        effective_bandwidth_hz=effective_bandwidth_hz(a, sr),
        pauses=pauses.spans,
        longest_pause_s=pauses.longest_s,
        whistle_peakiness_db=whistle.peakiness_db,
        whistle_hb_level_db=whistle.hb_level_db,
    )
