"""Choosing among a chunk's candidates (docs/ruler-v3.md §3 and §4.6).

A **take** is one candidate render of one piece of text with its D-sel report. The choice is lexicographic, through
`spero.ruler.selector.pick`: a hard-defective take never beats a clean one; among clean takes W-0 decides when it is
switched on, otherwise (and for ties and missing utilities) the fewest soft flags, then seed order. Seed order is the
order takes were rendered: round, then request, then slot within the batch.

When every take is hard-defective and repair has run out, `least_bad` returns a take with speech before any silent
one (`no_speech`: a silent clip is the worst output, though it raises a single flag where a garbled one raises
several correlated ASR flags), then a take the identity guard did not reject before any it rejected (a take in another
voice ranks below every take with only D-sel's hard flags; among rejected takes, the one nearest its voice first),
then the fewest of D-sel's hard flags, then the smallest summed D-sel hard severity, then the fewest soft flags, then
seed order. `badness`, which weighs a split's chosen takes against the whole chunk's, ranks the same way.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from spero_tts.judges.defects import DefectReport, Level

IDENTITY = "identity"


@dataclass(frozen=True, slots=True)
class Candidate:
    """One candidate render: its D-sel verdict, soft-flag count, seed order and optional utility."""

    hard_defect: bool
    soft_flags: int
    seed_order: int
    utility: float = math.nan


def pick(candidates: Sequence[Candidate], *, use_w: bool) -> int:
    if not candidates:
        raise ValueError("no candidates")
    pool = [i for i, c in enumerate(candidates) if not c.hard_defect] or list(range(len(candidates)))

    def fallback(i: int) -> tuple[int, int]:
        return (candidates[i].soft_flags, candidates[i].seed_order)

    if use_w:
        scored = [i for i in pool if math.isfinite(candidates[i].utility)]
        if scored:
            best = max(candidates[i].utility for i in scored)
            pool = [i for i in scored if candidates[i].utility == best]
    return min(pool, key=fallback)


Audio = npt.NDArray[np.float32]
NO_SPEECH = "no_speech"
IDENTITY_RANKING = "identity-guard-3"
"""The identity guard's ranking of its rejections this module applies, as its own literal: the worker starts with the
guard on only when it equals `spero.renderer.identity.GUARD_VERSION`."""


@dataclass(slots=True)
class Take:
    piece: str
    """Which text this renders: a chunk key ('c2') or a split part ('c2a', 'c2b')."""
    text: str
    round: int
    """0: the first N; 1: more seeds; 2: the split parts."""
    request: int
    """Index of the render call within the job; the call's seed is the job seed plus this."""
    seed: int
    slot: int
    """Position within the call's batch among this piece's copies."""
    order: int
    """Seed order across every take of the piece."""
    audio: Audio
    sample_rate: int
    report: DefectReport
    utility: float = math.nan
    prosody_score: float = math.nan
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def hard(self) -> bool:
        return self.report.defect

    @property
    def hard_flags(self) -> tuple[str, ...]:
        return self.report.hard_flags

    @property
    def soft_flags(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.report.checks if c.level is Level.SOFT)

    @property
    def silent(self) -> bool:
        """D-sel found no speech at all."""
        return NO_SPEECH in self.hard_flags

    @property
    def hard_severity(self) -> float:
        return float(sum(c.severity for c in self.report.checks if c.level is Level.HARD))

    @property
    def far(self) -> bool:
        """The identity guard rejected the take (another voice, or a cosine that is not finite)."""
        return any(c.name == IDENTITY and c.level is Level.HARD for c in self.report.checks)

    @property
    def far_by(self) -> float:
        """How far under the guard's bound (its check's severity); 0 for a take it did not reject."""
        return float(sum(c.severity for c in self.report.checks if c.name == IDENTITY and c.level is Level.HARD))

    @property
    def dsel_hard_flags(self) -> tuple[str, ...]:
        return tuple(f for f in self.report.hard_flags if f != IDENTITY)

    @property
    def dsel_hard_severity(self) -> float:
        return float(sum(c.severity for c in self.report.checks if c.level is Level.HARD and c.name != IDENTITY))

    @property
    def duration_s(self) -> float:
        return self.audio.size / self.sample_rate

    def summary(self) -> dict[str, Any]:
        r = self.report
        return {
            "round": self.round,
            "request": self.request,
            "seed": self.seed,
            "slot": self.slot,
            "hard": self.hard,
            "hard_flags": list(self.hard_flags),
            "soft_flags": list(self.soft_flags),
            "wer": round(r.wer, 4),
            "cer": round(r.cer, 4),
            "transcript": r.transcript,
            "duration_s": round(self.duration_s, 3),
            "longest_pause_s": round(r.longest_pause_s, 3),
            "opening_window": round(r.opening_score, 4),
            "worst_window": round(r.worst_window_score, 4),
            "w0_utility": None if math.isnan(self.utility) else round(self.utility, 4),
            **(
                {"prosody_score": round(self.prosody_score, 4)}
                if not math.isnan(self.prosody_score)
                else {}
            ),
        }


def unbeatable(report: DefectReport) -> bool:
    """Clean with no soft flag. Without W-0, no take later in seed order can beat it, so they need no scoring."""
    return not report.defect and not any(c.level is Level.SOFT for c in report.checks)


def choose(takes: Sequence[Take], *, use_w: bool, use_prosody: bool = False) -> int:
    """Index of the chosen take (module docstring).

    When `use_prosody=True` (and `use_w=False`), strictly preserves the defect hierarchy (zero hard defects first,
    then fewest soft flags), and breaks ties among equally clean takes by highest zero-MOS `prosody_score`
    (natural pauses, toning/intonation, conversational rhythm, energy arc) before falling back to seed order.
    """
    if use_prosody and not use_w:
        clean_indices = [i for i, t in enumerate(takes) if not t.hard]
        if clean_indices:
            return min(
                clean_indices,
                key=lambda i: (
                    len(takes[i].soft_flags),
                    0 if math.isfinite(takes[i].prosody_score) else 1,
                    -(takes[i].prosody_score if math.isfinite(takes[i].prosody_score) else 0.0),
                    takes[i].order,
                ),
            )
    candidates = [
        Candidate(hard_defect=t.hard, soft_flags=len(t.soft_flags), seed_order=t.order, utility=t.utility)
        for t in takes
    ]
    return pick(candidates, use_w=use_w)


def least_bad(takes: Sequence[Take]) -> int:
    """Index of the least-bad take when none is clean (module docstring)."""
    if not takes:
        raise ValueError("no takes")
    return min(
        range(len(takes)),
        key=lambda i: (
            takes[i].silent,
            takes[i].far,
            takes[i].far_by,
            len(takes[i].dsel_hard_flags),
            takes[i].dsel_hard_severity,
            len(takes[i].soft_flags),
            takes[i].order,
        ),
    )


def badness(takes: Sequence[Take]) -> tuple[int, int, float, int, float, int]:
    """Silent takes, takes the identity guard rejected, how far under its bound, D-sel's hard flags, their severity
    and soft flags of a set of chosen takes (to compare a split with a whole). Without the guard the second and third
    are 0 and the order is the one it always was."""
    return (
        sum(t.silent for t in takes),
        sum(t.far for t in takes),
        sum(t.far_by for t in takes),
        sum(len(t.dsel_hard_flags) for t in takes),
        sum(t.dsel_hard_severity for t in takes),
        sum(len(t.soft_flags) for t in takes),
    )
