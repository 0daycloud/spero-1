"""Zero-MOS objective prosody, toning, pause, and natural speech-pattern analyser (Odesa v2).

Strictly enforces Hard Rule #8 / #62: ZERO MOS-style preference judges enter any score here.
Every metric is computed deterministically from physical acoustic signals and forced word alignment:

1. **Punctuation-aligned pause cadence (`pause_score`)**:
   Reads `ReferenceAlignment.words` (`aw.start`, `aw.end`, `aw.after`) to distinguish natural breaths at
   sentence/clause boundaries (`.?!,;:-`) from robotic mid-phrase stalls (`> 0.22 s` with no punctuation)
   and rushed run-on boundaries (`< 0.14 s` at sentence end, `< 0.045 s` at major clause breaks).

2. **Toning & terminal intonation (`intonation_score`)**:
   Reads the 10 ms `pyworld` F0 contour (`spero.judges.pitch.f0_track`):
   - Expressive pitch modulation (`f0_iqr_st` and `f0_range_st`): penalises flat/monotone compression
     (`f0_iqr_st < 1.6 st` or `f0_range_st < 4.5 st`) and unstable shriek spikes (`> 19.0 st`).
   - Terminal intonation contour (`terminal_f0_delta_st` over the final 280 ms of voiced speech):
     rewards rising pitch on yes/no and short interrogative `?` questions and natural declarative
     resolution on `.` statements (penalising robotic uptalk `> +3.5 st` on plain periods).

3. **Conversational rhythm & micro-rubato (`rhythm_score`)**:
   Computes the linguistics normalized Pairwise Variability Index (`word_npvi`, Grabe & Low 2002) over
   aligned word durations (natural stress-timed English ~ 42-78; robotic syllable-timed metronome < 28),
   paired with conversational speaking-rate (`seconds_per_char`) and `voiced_ratio` breathing room.

4. **Energy arc (`dynamics_score`)**:
   Uses `spero.train.voicelock.level.measure` (`fall_db`, `max_step_db`) to penalise multi-sentence fade
   and jarring level steps.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
import numpy.typing as npt

from spero_tts.audio.io import as_mono, resample
from spero_tts.judges.asr import ASR_SAMPLE_RATE, ReferenceAlignment
from spero_tts.judges.level import measure as measure_level
from spero_tts.judges.pitch import FRAME_PERIOD_S, f0_track

__all__ = [
    "ProsodyReport",
    "analyse_prosody",
    "is_yes_no_question",
    "prosody_reward_delta",
    "word_npvi",
]

_SENTENCE_PUNCT = frozenset(".?!")
_CLAUSE_PUNCT = frozenset(",;:\u2014\u2013-\u2026")
_TRAIL_CLOSERS = "\"'\u201d\u2019)]"
_YES_NO_LEADS = frozenset(
    {
        "am",
        "are",
        "aren't",
        "can",
        "can't",
        "could",
        "couldn't",
        "did",
        "didn't",
        "do",
        "does",
        "doesn't",
        "don't",
        "had",
        "hadn't",
        "has",
        "hasn't",
        "have",
        "haven't",
        "is",
        "isn't",
        "may",
        "might",
        "must",
        "shall",
        "should",
        "shouldn't",
        "was",
        "wasn't",
        "were",
        "weren't",
        "will",
        "won't",
        "would",
        "wouldn't",
    }
)
_FIRST_WORD_RE = re.compile(r"[A-Za-z']+")


def is_yes_no_question(text: str) -> bool:
    """True when the final clause is a `?` question led by an auxiliary/modal (rising pitch expected)."""
    stripped = text.strip().rstrip(_TRAIL_CLOSERS)
    if not stripped.endswith("?"):
        return False
    # Inspect the last sentence or quoted/clause-led question ("Wait — did you...?", 'She asked, "Won\'t you...?"')
    body = stripped[:-1].rstrip()
    tail = re.split(r"(?:[.!?]+|[\u2014\u2013]|,\s*[\"'\u201c\u2018]?|:\s*[\"'\u201c\u2018]?)\s*", body)[-1].strip()
    m = _FIRST_WORD_RE.search(tail)
    if not m:
        return False
    return m.group(0).lower() in _YES_NO_LEADS


def word_npvi(durations_s: list[float]) -> float | None:
    """Normalized Pairwise Variability Index (Grabe & Low 2002) over positive word durations.

    Natural conversational stress-timed English typically sits in `[42, 78]`; flat robotic metronome
    cadence falls below `28`. Returns None when fewer than 4 positive word spans exist.
    """
    pos = [float(d) for d in durations_s if math.isfinite(d) and d > 0.02]
    if len(pos) < 4:
        return None
    diffs = [abs(a - b) / ((a + b) * 0.5) for a, b in pairwise(pos)]
    return float(100.0 * sum(diffs) / len(diffs))


def _band_score(value: float, lo: float, hi: float, slope: float) -> float:
    """1.0 inside `[lo, hi]`, decaying linearly outside at rate `slope`, clamped to `[0, 1]`."""
    if lo <= value <= hi:
        return 1.0
    dist = (lo - value) if value < lo else (value - hi)
    return max(0.0, 1.0 - slope * dist)


@dataclass(frozen=True, slots=True)
class ProsodyReport:
    """Objective zero-MOS toning, pause, and natural speech-pattern report for one clip."""

    naturalness_score: float
    pause_score: float
    intonation_score: float
    rhythm_score: float
    dynamics_score: float
    # Pause diagnostics
    mid_phrase_stalls: int
    max_mid_phrase_gap_s: float
    sentence_breaks: int
    rushed_sentence_breaks: int
    sentence_gap_median_s: float | None
    clause_breaks: int
    rushed_clause_breaks: int
    clause_gap_median_s: float | None
    # Toning & intonation diagnostics
    f0_range_st: float | None
    f0_iqr_st: float | None
    terminal_f0_delta_st: float | None
    terminal_punct: str
    yes_no_question: bool
    # Rhythm & speech-pattern diagnostics
    word_npvi: float | None
    voiced_ratio: float | None
    seconds_per_char: float
    # Dynamics arc diagnostics
    fall_db: float | None
    max_step_db: float

    def summary(self) -> dict[str, Any]:
        return {
            "naturalness_score": round(self.naturalness_score, 4),
            "pause_score": round(self.pause_score, 4),
            "intonation_score": round(self.intonation_score, 4),
            "rhythm_score": round(self.rhythm_score, 4),
            "dynamics_score": round(self.dynamics_score, 4),
            "mid_phrase_stalls": self.mid_phrase_stalls,
            "max_mid_phrase_gap_s": round(self.max_mid_phrase_gap_s, 3),
            "sentence_breaks": self.sentence_breaks,
            "rushed_sentence_breaks": self.rushed_sentence_breaks,
            "sentence_gap_median_s": (
                round(self.sentence_gap_median_s, 3) if self.sentence_gap_median_s is not None else None
            ),
            "clause_breaks": self.clause_breaks,
            "rushed_clause_breaks": self.rushed_clause_breaks,
            "clause_gap_median_s": round(self.clause_gap_median_s, 3) if self.clause_gap_median_s is not None else None,
            "f0_range_st": round(self.f0_range_st, 3) if self.f0_range_st is not None else None,
            "f0_iqr_st": round(self.f0_iqr_st, 3) if self.f0_iqr_st is not None else None,
            "terminal_f0_delta_st": (
                round(self.terminal_f0_delta_st, 3) if self.terminal_f0_delta_st is not None else None
            ),
            "terminal_punct": self.terminal_punct,
            "yes_no_question": self.yes_no_question,
            "word_npvi": round(self.word_npvi, 2) if self.word_npvi is not None else None,
            "voiced_ratio": round(self.voiced_ratio, 4) if self.voiced_ratio is not None else None,
            "seconds_per_char": round(self.seconds_per_char, 4),
            "fall_db": round(self.fall_db, 3) if self.fall_db is not None else None,
            "max_step_db": round(self.max_step_db, 3),
        }


def analyse_prosody(
    audio: npt.ArrayLike,
    sr: int,
    text: str,
    *,
    alignment: ReferenceAlignment | None = None,
    f0_hz: npt.NDArray[np.float64] | None = None,
) -> ProsodyReport:
    """Measure objective toning, pause cadence, rhythm naturalness, and energy arc on a single clip."""
    wav = as_mono(audio)
    dur_s = float(wav.size) / float(max(sr, 1))
    spc = dur_s / float(max(len(text.strip()), 1))

    # 1. Punctuation-aligned pause cadence from forced alignment
    mid_stalls = 0
    max_mid_gap = 0.0
    sent_gaps: list[float] = []
    clause_gaps: list[float] = []
    word_durs: list[float] = []

    if alignment is not None and alignment.complete and len(alignment.words) >= 2:
        words = alignment.words
        for idx, aw in enumerate(words):
            if aw.end > aw.start:
                word_durs.append(float(aw.end - aw.start))
            if idx + 1 >= len(words):
                continue
            nxt = words[idx + 1]
            gap = max(0.0, float(nxt.start - aw.end))
            after = aw.after or ""
            is_sent = any(ch in _SENTENCE_PUNCT for ch in after)
            is_clause = (not is_sent) and any(ch in _CLAUSE_PUNCT for ch in after)
            if is_sent:
                sent_gaps.append(gap)
            elif is_clause:
                clause_gaps.append(gap)
            else:
                if gap > max_mid_gap:
                    max_mid_gap = gap
                if gap > 0.22:
                    mid_stalls += 1
    elif alignment is not None and alignment.complete and len(alignment.words) == 1:
        aw0 = alignment.words[0]
        if aw0.end > aw0.start:
            word_durs.append(float(aw0.end - aw0.start))

    rushed_sent = sum(1 for g in sent_gaps if g < 0.14)
    overlong_sent = sum(1 for g in sent_gaps if g > 0.95)
    rushed_clause = sum(1 for g in clause_gaps if g < 0.045)
    overlong_clause = sum(1 for g in clause_gaps if g > 0.65)

    pause_pen = 0.0
    if mid_stalls > 0:
        pause_pen += min(0.55, 0.22 * mid_stalls + 0.45 * max(0.0, max_mid_gap - 0.28))
    if sent_gaps:
        sent_bad = (rushed_sent + overlong_sent) / float(len(sent_gaps))
        pause_pen += 0.35 * sent_bad
        # Soft distance from natural conversational sentence pause band [0.22, 0.70]
        s_med = float(np.median(sent_gaps))
        pause_pen += 0.20 * (1.0 - _band_score(s_med, 0.22, 0.70, slope=2.5))
    else:
        s_med = None
    if clause_gaps:
        clause_bad = (rushed_clause + overlong_clause) / float(len(clause_gaps))
        pause_pen += 0.25 * clause_bad
        c_med = float(np.median(clause_gaps))
        pause_pen += 0.15 * (1.0 - _band_score(c_med, 0.09, 0.42, slope=3.0))
    else:
        c_med = None
    pause_score = max(0.0, min(1.0, 1.0 - pause_pen))

    # 2. Toning & terminal intonation contour from F0
    if f0_hz is None:
        w16 = resample(wav, sr, ASR_SAMPLE_RATE) if sr != ASR_SAMPLE_RATE else wav
        f0 = f0_track(w16, ASR_SAMPLE_RATE)
    else:
        f0 = np.asarray(f0_hz, dtype=np.float64)

    voiced_mask = f0 > 0.0
    voiced = f0[voiced_mask]
    voiced_ratio = float(voiced.size / f0.size) if f0.size > 0 else None

    stripped = text.strip().rstrip(_TRAIL_CLOSERS)
    term_punct = stripped[-1] if stripped and stripped[-1] in ".?!" else ""
    yn_q = is_yes_no_question(text)

    f0_range_st: float | None = None
    f0_iqr_st: float | None = None
    term_delta_st: float | None = None
    if voiced.size >= 16:
        p5, p25, _p50, p75, p95 = (float(v) for v in np.percentile(voiced, [5, 25, 50, 75, 95]))
        f0_range_st = 12.0 * math.log2(max(p95, 1e-6) / max(p5, 1e-6))
        f0_iqr_st = 12.0 * math.log2(max(p75, 1e-6) / max(p25, 1e-6))

        # Terminal intonation contour: final 280 ms of voiced frames vs preceding phrase median
        voiced_idx = np.flatnonzero(voiced_mask)
        last_t = int(voiced_idx[-1])
        tail_frames = max(6, round(0.28 / FRAME_PERIOD_S))
        tail_mask = voiced_idx >= max(0, last_t - tail_frames)
        tail_vals = f0[voiced_idx[tail_mask]]
        body_vals = f0[voiced_idx[~tail_mask]] if int(np.sum(~tail_mask)) >= 8 else voiced
        if tail_vals.size >= 4 and body_vals.size >= 6:
            # Compare last half of terminal tail to body median so rise/fall registers clearly
            end_hz = float(np.median(tail_vals[len(tail_vals) // 2 :]))
            body_hz = float(np.median(body_vals))
            term_delta_st = 12.0 * math.log2(max(end_hz, 1e-6) / max(body_hz, 1e-6))

        # Score pitch expressiveness (penalise compressed monotone < 1.8 IQR / < 4.5 range, or wild > 19)
        expr_iqr = _band_score(f0_iqr_st, 1.8, 6.2, slope=0.45)
        expr_rng = _band_score(f0_range_st, 4.8, 17.5, slope=0.18)
        expr_score = 0.55 * expr_iqr + 0.45 * expr_rng

        # Score terminal contour against punctuation
        if term_delta_st is not None:
            if yn_q:
                # Yes/no questions naturally rise (+0.8 to +7.0 st); flat/falling sounds robotic
                term_score = _band_score(term_delta_st, 0.8, 7.5, slope=0.25)
            elif term_punct == "?":
                # Wh-questions can either slightly fall or slightly rise (-3.5 to +6.0 st)
                term_score = _band_score(term_delta_st, -3.5, 6.0, slope=0.20)
            elif term_punct == "!":
                # Exclamations shouldn't collapse dead flat (-2.5 to +5.5 st)
                term_score = _band_score(term_delta_st, -2.5, 5.5, slope=0.22)
            elif term_punct == ".":
                # Declarative resolution: slight drop or steady (-5.0 to +1.2 st), avoid sharp uptalk (> +3.0)
                term_score = _band_score(term_delta_st, -5.0, 1.2, slope=0.28)
            else:
                term_score = 1.0
        else:
            term_score = 0.85
        intonation_score = max(0.0, min(1.0, 0.65 * expr_score + 0.35 * term_score))
    else:
        intonation_score = 0.5

    # 3. Conversational rhythm & micro-rubato (word nPVI + speaking pace + breathing room)
    npvi = word_npvi(word_durs)
    npvi_score = _band_score(npvi, 40.0, 82.0, slope=0.03) if npvi is not None else 0.85
    pace_score = _band_score(spc, 0.055, 0.088, slope=28.0)
    breath_score = _band_score(voiced_ratio, 0.50, 0.84, slope=4.0) if voiced_ratio is not None else 0.85
    rhythm_score = max(0.0, min(1.0, 0.40 * npvi_score + 0.35 * pace_score + 0.25 * breath_score))

    # 4. Physical energy arc (fade & level jumps)
    lvl = measure_level(wav, sr)
    fall_db = float(lvl.fall_db) if lvl.fall_db is not None and math.isfinite(lvl.fall_db) else None
    max_step_db = float(lvl.max_step_db) if math.isfinite(lvl.max_step_db) else 0.0
    fall_score = _band_score(fall_db, -3.5, 2.8, slope=0.14) if fall_db is not None else 1.0
    step_score = _band_score(max_step_db, 0.0, 9.5, slope=0.10)
    dynamics_score = max(0.0, min(1.0, 0.65 * fall_score + 0.35 * step_score))

    naturalness = (
        0.30 * pause_score
        + 0.30 * intonation_score
        + 0.25 * rhythm_score
        + 0.15 * dynamics_score
    )
    return ProsodyReport(
        naturalness_score=float(naturalness),
        pause_score=float(pause_score),
        intonation_score=float(intonation_score),
        rhythm_score=float(rhythm_score),
        dynamics_score=float(dynamics_score),
        mid_phrase_stalls=mid_stalls,
        max_mid_phrase_gap_s=float(max_mid_gap),
        sentence_breaks=len(sent_gaps),
        rushed_sentence_breaks=rushed_sent,
        sentence_gap_median_s=s_med,
        clause_breaks=len(clause_gaps),
        rushed_clause_breaks=rushed_clause,
        clause_gap_median_s=c_med,
        f0_range_st=f0_range_st,
        f0_iqr_st=f0_iqr_st,
        terminal_f0_delta_st=term_delta_st,
        terminal_punct=term_punct,
        yes_no_question=yn_q,
        word_npvi=npvi,
        voiced_ratio=voiced_ratio,
        seconds_per_char=float(spc),
        fall_db=fall_db,
        max_step_db=max_step_db,
    )


def prosody_reward_delta(report: ProsodyReport, *, scale: float = 0.35) -> float:
    """Bounded zero-MOS prosody reward bonus/penalty centered at `0.75` naturalness (range `[-scale, +scale]`)."""
    raw = (report.naturalness_score - 0.75) * 2.0 * float(scale)
    return max(-float(scale), min(float(scale), raw))
