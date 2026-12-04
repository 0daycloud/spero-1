"""7-12 kHz whistle metrics and causal post-filters.

Ported from Antalia-2 Mini, gen/whistle.py (Apache-2.0, same authors), with types added and a dataclass in place of
the dict. The arithmetic is unchanged.

Metrics, on speech frames of an STFT (Hann, nperseg 1024, noverlap 768) of the mono signal at its native rate:
  - speech frames: 100-4000 Hz "body" power within 35 dB of the clip's loudest body frame
  - hb_level_db  : per frame 10*log10(7-12 kHz power / 100-4000 Hz power), mean over speech frames
  - peakiness_db : per frame 10*log10(max bin / median bin) inside 7-12 kHz, median over speech frames
  - flatness     : per frame geometric mean / arithmetic mean of 7-12 kHz power bins, median over speech frames
Higher peakiness and lower flatness mean a more resonant ("whistly") high band.

Post-filters (both causal):
  - shelf: RBJ high-shelf biquad, S=1.
  - resonance_suppress: STFT (512 / hop 128, sqrt-Hann analysis and synthesis); in 7-12 kHz each bin's magnitude is
    clipped to a moving-median envelope plus margin_db. Latency is one frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.ndimage import median_filter  # type: ignore[import-untyped]
from scipy.signal import lfilter, stft  # type: ignore[import-untyped]

from spero_tts.audio.io import Audio, as_mono

BAND = (7000.0, 12000.0)
BODY = (100.0, 4000.0)


@dataclass(frozen=True, slots=True)
class WhistleMetrics:
    hb_level_db: float | None
    peakiness_db: float | None
    flatness: float | None
    n_speech_frames: int


def whistle_metrics(x: npt.ArrayLike, sr: int, gate_db: float = 35.0) -> WhistleMetrics:
    """None metrics when the clip is under 4096 samples or the rate cannot represent 12 kHz."""
    a = as_mono(x).astype(np.float64)
    if a.size < 4096 or sr < 2 * BAND[1]:
        return WhistleMetrics(None, None, None, 0)
    f, _, z = stft(a, fs=sr, window="hann", nperseg=1024, noverlap=768, boundary=None, padded=False)
    power = np.abs(z) ** 2 + 1e-20
    band = (f >= BAND[0]) & (f <= BAND[1])
    body = (f >= BODY[0]) & (f <= BODY[1])
    body_power = power[body].sum(axis=0)
    body_db = 10.0 * np.log10(body_power)
    speech = body_db > body_db.max() - gate_db
    hb = power[band][:, speech]
    level = np.mean(10.0 * np.log10(hb.sum(axis=0) / body_power[speech]))
    peak = 10.0 * np.log10(hb.max(axis=0) / np.median(hb, axis=0))
    flat = np.exp(np.log(hb).mean(axis=0)) / hb.mean(axis=0)
    return WhistleMetrics(
        hb_level_db=float(level),
        peakiness_db=float(np.median(peak)),
        flatness=float(np.median(flat)),
        n_speech_frames=int(speech.sum()),
    )


def shelf(x: npt.ArrayLike, sr: int, gain_db: float = -3.0, f0: float = 8000.0) -> Audio:
    """RBJ cookbook high shelf, shelf slope S=1. Causal biquad."""
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / 2.0 * np.sqrt(2.0)
    sa = 2.0 * np.sqrt(amp) * alpha
    b0 = amp * ((amp + 1) + (amp - 1) * cw + sa)
    b1 = -2.0 * amp * ((amp - 1) + (amp + 1) * cw)
    b2 = amp * ((amp + 1) + (amp - 1) * cw - sa)
    a0 = (amp + 1) - (amp - 1) * cw + sa
    a1 = 2.0 * ((amp - 1) - (amp + 1) * cw)
    a2 = (amp + 1) - (amp - 1) * cw - sa
    y = lfilter([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0], as_mono(x).astype(np.float64))
    return np.asarray(y, dtype=np.float32)


def resonance_suppress(
    x: npt.ArrayLike,
    sr: int,
    lo: float = 7000.0,
    hi: float = 12000.0,
    n: int = 512,
    hop: int = 128,
    bw_hz: float = 750.0,
    margin_db: float = 3.0,
    fade_hz: float = 500.0,
) -> Audio:
    """Causal frame-wise spectral peak clipping; each output frame uses only its own input frame, so a streaming
    version is a plain overlap-add with n samples of latency. sqrt-Hann at 75% overlap sums to a constant."""
    a = as_mono(x).astype(np.float64)
    length = a.size
    win = np.sqrt(np.hanning(n + 1)[:n])
    norm = (win**2).sum() / hop
    pad = np.concatenate([np.zeros(n - hop), a, np.zeros(n)])
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    df = sr / n
    k = max(3, round(2 * bw_hz / df) | 1)
    w_band = np.clip(np.minimum(freqs - (lo - fade_hz), (hi + fade_hz) - freqs) / fade_hz, 0.0, 1.0)
    sel = w_band > 0
    lim = 10.0 ** (margin_db / 20.0)
    out = np.zeros(pad.size + n)
    for s in range(0, pad.size - n + 1, hop):
        spec = np.fft.rfft(pad[s : s + n] * win)
        mag = np.abs(spec)
        m = mag[sel]
        env = median_filter(m, size=k, mode="nearest")
        target = np.minimum(m, env * lim)
        gain = np.ones_like(mag)
        gs = np.where(m > 0, target / np.maximum(m, 1e-12), 1.0)
        gain[sel] = 1.0 - w_band[sel] * (1.0 - gs)
        out[s : s + n] += np.fft.irfft(spec * gain, n) * win
    return np.asarray(out[n - hop : n - hop + length] / norm, dtype=np.float32)
