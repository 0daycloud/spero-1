"""Energy VAD with hysteresis, and internal pauses (docs/ruler-design.md §5, timing checks).

Thresholds adapt to the clip: a frame turns speech on at `range_db` below the clip's loud frames (or `noise_margin_db`
above its quiet ones, whichever is higher) and stays on until it falls `hysteresis_db` further (but never turns off
above the on threshold). Bursts shorter than `min_speech_s` (clicks) are dropped; breaths long enough to pass the gate
count as speech.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import numpy.typing as npt

from spero_tts.audio.io import as_mono

FRAME_S = 0.01
FLOOR_DB = -120.0

BoolArray = npt.NDArray[np.bool_]
FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]


def frame_samples(sr: int, frame_s: float) -> int:
    return max(1, round(sr * frame_s))


def frame_levels_db(x: npt.ArrayLike, sr: int, frame_s: float = FRAME_S) -> FloatArray:
    """Mean-square level of each non-overlapping frame in dBFS (a full-scale sine is -3 dB), floored at -120 dB.
    A trailing partial frame is measured over the samples it has."""
    a = as_mono(x).astype(np.float64)
    n = frame_samples(sr, frame_s)
    if a.size == 0:
        return np.zeros(0, dtype=np.float64)
    count = -(-a.size // n)
    padded = np.zeros(count * n, dtype=np.float64)
    padded[: a.size] = a * a
    sizes = np.full(count, n, dtype=np.float64)
    sizes[-1] = a.size - (count - 1) * n
    power = padded.reshape(count, n).sum(axis=1) / sizes
    return np.asarray(np.maximum(10.0 * np.log10(np.maximum(power, 1e-30)), FLOOR_DB), dtype=np.float64)


def true_runs(mask: BoolArray) -> tuple[IntArray, IntArray]:
    """Start and end (exclusive) indices of each run of True values."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


@dataclass(frozen=True, slots=True)
class VadConfig:
    frame_s: float = FRAME_S
    range_db: float = 35.0
    noise_margin_db: float = 10.0
    hysteresis_db: float = 8.0
    min_speech_s: float = 0.05


def speech_mask(x: npt.ArrayLike, sr: int, config: VadConfig | None = None) -> BoolArray:
    """Per-frame speech decision with hysteresis: a run of frames above the off threshold is speech when it
    contains at least one frame above the on threshold."""
    c = config or VadConfig()
    levels = frame_levels_db(x, sr, c.frame_s)
    if levels.size == 0:
        return np.zeros(0, dtype=np.bool_)
    loud = float(np.percentile(levels, 99.5))
    quiet = float(np.percentile(levels, 10))
    if loud <= FLOOR_DB:
        return np.zeros(levels.size, dtype=np.bool_)
    on = min(max(loud - c.range_db, quiet + c.noise_margin_db), loud - 6.0)
    # The off threshold never rises above the on threshold. In a clip with almost no silence the quiet percentile is
    # itself speech, quiet + 3 dB can exceed `on`, and an uncapped off threshold then finds no speech at all.
    off = min(max(on - c.hysteresis_db, quiet + 3.0), on)
    mask = np.zeros(levels.size, dtype=np.bool_)
    min_frames = max(1, round(c.min_speech_s / c.frame_s))
    for start, end in zip(*true_runs(levels >= off), strict=True):
        if end - start >= min_frames and bool(np.any(levels[start:end] >= on)):
            mask[start:end] = True
    return mask


def speech_segments(x: npt.ArrayLike, sr: int, config: VadConfig | None = None) -> list[tuple[float, float]]:
    """Speech segments as (start, end) seconds, clamped to the clip."""
    c = config or VadConfig()
    a = as_mono(x)
    hop = frame_samples(sr, c.frame_s) / sr
    duration = a.size / sr
    starts, ends = true_runs(speech_mask(a, sr, c))
    return [(float(s * hop), float(min(e * hop, duration))) for s, e in zip(starts, ends, strict=True)]


@dataclass(frozen=True, slots=True)
class PauseReport:
    spans: tuple[tuple[float, float], ...]
    """Internal pauses of at least min_pause_s, as (start, end) seconds."""
    longest_s: float
    """Longest internal gap between speech segments, of any length; 0 when there is at most one segment."""


def internal_pauses(
    x: npt.ArrayLike,
    sr: int,
    min_pause_s: float = 1.0,
    config: VadConfig | None = None,
) -> PauseReport:
    """Silences between speech segments; leading and trailing silence is ignored."""
    segments = speech_segments(x, sr, config)
    gaps = [(prev_end, start) for (_, prev_end), (start, _) in pairwise(segments)]
    spans = tuple((s, e) for s, e in gaps if e - s >= min_pause_s)
    longest = max((e - s for s, e in gaps), default=0.0)
    return PauseReport(spans=spans, longest_s=longest)
