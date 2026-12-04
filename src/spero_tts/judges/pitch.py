"""F0 statistics and the log-F0 envelope: the pitch half of the voice-stability covariates.

Not a preference judge (docs/ruler-preregistration.md §5). It tells the ruler and the renderer whether a take holds
the voice's register: in the Turkish self-distillation, keeping takes whose median F0 sat in the voice's band cut
the F0 spread from about +-48 Hz to +-4.6 Hz (turkish-tts `scripts/distill-voice.py`).

The tracker is WORLD's DIO refined by StoneMask (pyworld, from the `pyworld-prebuilt` wheels) over 50-500 Hz, as in
the Turkish best-of-N, with 10 ms frames as in turkish-tts `distill-voice.py` (the best-of-N used DIO's default 5 ms;
the envelope statistics barely depend on the frame rate). Without pyworld it falls back to
librosa's pYIN over the same range and frame rate; the two trackers differ slightly, so every result records which
one ran and profiles are only compared within one tracker.

The envelope is turkish-tts `scripts/select-best-of-n.py` `_envelope_features`: the mean and standard deviation of
log F0 over voiced frames and the voiced share of all frames. A clip's distance from a voice is the RMS z of those
three numbers against a reference set of that voice's clips.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from spero_tts.audio.io import as_mono

FloatArray = npt.NDArray[np.float64]
Backend = Literal["pyworld", "pyin"]

F0_FLOOR_HZ = 50.0
F0_CEIL_HZ = 500.0
FRAME_PERIOD_S = 0.01
MIN_VOICED_FRAMES = 21
"""turkish-tts distill-voice.py treats a clip with 20 or fewer voiced 10 ms frames as unvoiced."""
ENVELOPE_NAMES = ("logf0_mean", "logf0_std", "voiced_ratio")
ENVELOPE_STD_FLOORS = (0.02, 0.01, 0.02)
"""Smallest spread each envelope feature is divided by: 2% in pitch, 1% in pitch spread, 2 points of voicing.
Without a floor a reference set of near-identical takes turns tiny differences into huge z-scores."""


@cache
def has_pyworld() -> bool:
    try:
        import pyworld  # noqa: F401
    except ImportError:
        return False
    return True


def default_backend() -> Backend:
    return "pyworld" if has_pyworld() else "pyin"


def f0_track(x: npt.ArrayLike, sr: int, backend: Backend | None = None) -> FloatArray:
    """F0 in Hz every 10 ms, 0 where unvoiced."""
    a = as_mono(x)
    chosen = backend or default_backend()
    if a.size == 0:
        return np.zeros(0, dtype=np.float64)
    if chosen == "pyworld":
        import pyworld

        signal = a.astype(np.float64)
        f0, times = pyworld.dio(
            signal, sr, f0_floor=F0_FLOOR_HZ, f0_ceil=F0_CEIL_HZ, frame_period=FRAME_PERIOD_S * 1000.0
        )
        return np.asarray(pyworld.stonemask(signal, f0, times, sr), dtype=np.float64)
    if chosen == "pyin":
        import librosa

        hop = max(1, round(sr * FRAME_PERIOD_S))
        frame = 1 << max(10, math.ceil(math.log2(sr * 0.064)))
        if a.size < frame:
            return np.zeros(0, dtype=np.float64)
        f0, _, _ = librosa.pyin(a, fmin=F0_FLOOR_HZ, fmax=F0_CEIL_HZ, sr=sr, frame_length=frame, hop_length=hop)
        return np.nan_to_num(np.asarray(f0, dtype=np.float64), nan=0.0)
    raise ValueError(f"unknown F0 backend {chosen!r}")


@dataclass(frozen=True, slots=True)
class F0Stats:
    median_hz: float
    p5_hz: float
    p95_hz: float
    range_semitones: float
    """Spread of the voiced F0 between its 5th and 95th percentiles."""
    voiced_ratio: float
    """Share of all 10 ms frames, pauses and edges included, that are voiced."""
    logf0_mean: float
    logf0_std: float
    voiced_frames: int

    @property
    def envelope(self) -> FloatArray:
        return np.array([self.logf0_mean, self.logf0_std, self.voiced_ratio], dtype=np.float64)

    def as_scores(self) -> dict[str, float]:
        return {
            "f0_median_hz": self.median_hz,
            "f0_range_semitones": self.range_semitones,
            "voiced_ratio": self.voiced_ratio,
            "logf0_mean": self.logf0_mean,
            "logf0_std": self.logf0_std,
        }


def f0_stats(f0_hz: npt.ArrayLike, min_voiced_frames: int = MIN_VOICED_FRAMES) -> F0Stats | None:
    """Statistics of an F0 track; None when it has too few voiced frames to describe a register."""
    f0 = np.asarray(f0_hz, dtype=np.float64)
    voiced = f0[f0 > 0]
    if f0.size == 0 or voiced.size < min_voiced_frames:
        return None
    log_f0 = np.log(voiced)
    p5, p95 = (float(v) for v in np.percentile(voiced, [5, 95]))
    return F0Stats(
        median_hz=float(np.median(voiced)),
        p5_hz=p5,
        p95_hz=p95,
        range_semitones=12.0 * math.log2(p95 / p5),
        voiced_ratio=float(voiced.size / f0.size),
        logf0_mean=float(log_f0.mean()),
        logf0_std=float(log_f0.std()),
        voiced_frames=int(voiced.size),
    )


def analyse_pitch(x: npt.ArrayLike, sr: int, backend: Backend | None = None) -> F0Stats | None:
    return f0_stats(f0_track(x, sr, backend))


def _envelope(values: npt.ArrayLike) -> FloatArray:
    e = np.asarray(values, dtype=np.float64)
    if e.shape != (len(ENVELOPE_NAMES),):
        raise ValueError(f"expected {len(ENVELOPE_NAMES)} envelope features, got shape {e.shape}")
    return e


@dataclass(frozen=True, slots=True)
class EnvelopeProfile:
    """Mean and sample standard deviation of the envelope features over a voice's reference clips."""

    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    clips: int
    backend: Backend

    @classmethod
    def from_features(cls, envelopes: Sequence[npt.ArrayLike], backend: Backend, min_clips: int = 3) -> EnvelopeProfile:
        if len(envelopes) < max(2, min_clips):
            raise ValueError(f"need at least {max(2, min_clips)} voiced clips for a profile, got {len(envelopes)}")
        rows = np.vstack([_envelope(e) for e in envelopes])
        mean, std = rows.mean(axis=0), rows.std(axis=0, ddof=1)
        return cls(
            mean=(float(mean[0]), float(mean[1]), float(mean[2])),
            std=(float(std[0]), float(std[1]), float(std[2])),
            clips=int(rows.shape[0]),
            backend=backend,
        )

    def rms_z(self, envelope: npt.ArrayLike | None) -> float:
        """RMS z of one clip's envelope against the profile; NaN for an unvoiced clip."""
        if envelope is None:
            return math.nan
        z = (_envelope(envelope) - np.array(self.mean)) / np.maximum(np.array(self.std), ENVELOPE_STD_FLOORS)
        return float(np.sqrt(np.mean(z * z)))

    def to_json(self) -> dict[str, Any]:
        return {
            "features": list(ENVELOPE_NAMES),
            "mean": list(self.mean),
            "std": list(self.std),
            "clips": self.clips,
            "backend": self.backend,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> EnvelopeProfile:
        if tuple(data["features"]) != ENVELOPE_NAMES:
            raise ValueError(f"envelope features {data['features']} differ from {ENVELOPE_NAMES}")
        mean, std = _envelope(data["mean"]), _envelope(data["std"])
        backend = data["backend"]
        if backend not in ("pyworld", "pyin"):
            raise ValueError(f"unknown F0 backend {backend!r}")
        return cls(
            mean=(float(mean[0]), float(mean[1]), float(mean[2])),
            std=(float(std[0]), float(std[1]), float(std[2])),
            clips=int(data["clips"]),
            backend=backend,
        )


def leave_one_out_rms_z(envelopes: Sequence[npt.ArrayLike | None], backend: Backend, min_clips: int = 3) -> list[float]:
    """Each clip's envelope distance from the profile of the other clips in its set (NaN when too few remain)."""
    rows = {i: _envelope(e) for i, e in enumerate(envelopes) if e is not None}
    out = [math.nan] * len(envelopes)
    if len(rows) - 1 < max(2, min_clips):
        return out
    for i, row in rows.items():
        profile = EnvelopeProfile.from_features([other for j, other in rows.items() if j != i], backend, min_clips)
        out[i] = profile.rms_z(row)
    return out
