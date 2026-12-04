"""Voice lock v3: how a take's voiced level moves through it (docs/voice-lock-v3.md, "The level clause").

The served model fades within a long chunk (docs/v2-plan.md D1c): its voiced level is lower at the end of a 40 s take
than at its start. These measures read that from one clip, with the same voiced frames the gate's step detector reads
(`spero.audio.signal.level_jumps`: frames the VAD calls speech, periodic, within 30 dB of the clip's loud voiced
frames), so breaths, fricatives and pauses never count as a fall:

- `fall_db`: the median level of the first `EDGE_S` of voiced speech less the median of the last `EDGE_S`. Positive
  is a fall (the end is quieter), negative a rise. None when the clip has under `2 * EDGE_S` of voiced speech.
- `slope_fall_db`: the least-squares line through every voiced frame's level against time, as the total change from
  the first voiced frame to the last, signed like `fall_db` (positive: it falls). It reads the whole take, not its
  ends, so one quiet last sentence moves it less.
- `max_step_db`: the largest voiced-level step the gate's detector finds (`level_jumps` at its defaults, which report
  steps of 8 dB or more; 0 when it finds none), and `steps_16`: how many of 16 dB or more (the gate's seam step).

`pieces_of` turns the served path's join facts (where each piece begins and the pause after it,
`scripts/gate/gate_worker.py`) into each piece's span, so a passage's chunks are measured one by one. Pure numpy; the
tests run on synthetic signals.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

EDGE_S = 3.0
"""Seconds of voiced speech at each end that `fall_db` compares: about a sentence, so a single word's stress does not
decide it, and short enough that a 20 s take still has a middle."""
FRAME_S = 0.02
MIN_VOICING = 0.5
VOICED_RANGE_DB = 30.0
STEP_DB = 16.0
"""The gate's seam step (`configs/gate/rules-v6.json`, `seam_steps.step_db`)."""
VERSION = "lock3-level-1"


@dataclass(frozen=True, slots=True)
class Level:
    duration_s: float
    voiced_s: float
    fall_db: float | None
    slope_fall_db: float | None
    max_step_db: float
    steps_16: int

    def row(self) -> dict[str, Any]:
        out = asdict(self)
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


def voiced_frames(x: npt.ArrayLike, sr: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.intp], float]:
    """(each frame's level in dB, the indices of the voiced frames, the frame hop in seconds): the voiced frames of
    `spero.audio.signal.level_jumps`, read with its defaults."""
    from spero_tts.audio.io import as_mono
    from spero_tts.audio.pauses import VadConfig, frame_levels_db, frame_samples, speech_mask
    from spero_tts.audio.signal import _voicing

    a = as_mono(x)
    levels = frame_levels_db(a, sr, FRAME_S)
    voiced = speech_mask(a, sr, VadConfig(frame_s=FRAME_S))
    if voiced.any():
        voiced &= _voicing(a, sr, FRAME_S)[: voiced.size] >= MIN_VOICING
    if voiced.any():
        voiced &= levels >= float(np.percentile(levels[voiced], 95)) - VOICED_RANGE_DB
    return levels, np.flatnonzero(voiced), frame_samples(sr, FRAME_S) / sr


def fall_from_frames(
    levels: npt.NDArray[np.float64], active: npt.NDArray[np.intp], hop_s: float, edge_s: float = EDGE_S
) -> tuple[float | None, float | None]:
    """(`fall_db`, `slope_fall_db`) from the voiced frames (module docstring)."""
    k = max(2, round(edge_s / FRAME_S))
    if active.size < 2 * k:
        return None, None
    voiced = levels[active]
    fall = float(np.median(voiced[:k]) - np.median(voiced[-k:]))
    t = active.astype(np.float64) * hop_s
    span = float(t[-1] - t[0])
    if span <= 0:
        return fall, None
    slope = float(np.polyfit(t, voiced, 1)[0])
    return fall, -slope * span


def measure(x: npt.ArrayLike, sr: int) -> Level:
    """One clip's level measures (module docstring)."""
    from spero_tts.audio.signal import level_jumps

    a = np.asarray(x, dtype=np.float32)
    levels, active, hop = voiced_frames(a, sr)
    fall, slope = fall_from_frames(levels, active, hop)
    jumps = level_jumps(a, sr)
    return Level(
        duration_s=a.shape[0] / sr if a.ndim else 0.0,
        voiced_s=float(active.size * hop),
        fall_db=fall,
        slope_fall_db=slope,
        max_step_db=max((abs(j.delta_db) for j in jumps), default=0.0),
        steps_16=sum(1 for j in jumps if abs(j.delta_db) >= STEP_DB),
    )


def pieces_of(joins: Sequence[Mapping[str, Any]], duration_s: float) -> list[tuple[float, float]]:
    """Each served piece's (start, end) in seconds from the join facts: piece i begins at its `at_s` and ends where
    the pause after it (`pause_after_s`) begins, the last at the clip's end."""
    starts = [float(p["at_s"]) for p in joins]
    out: list[tuple[float, float]] = []
    for i, start in enumerate(starts):
        end = starts[i + 1] - float(joins[i]["pause_after_s"]) if i + 1 < len(starts) else duration_s
        out.append((start, max(start, end)))
    return out


def quantile(values: Sequence[float], q: float) -> float | None:
    finite = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.quantile(np.asarray(finite, dtype=np.float64), q)) if finite else None
