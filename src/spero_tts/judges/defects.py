"""Layer 1 of the ruler: objective defects (docs/ruler-design.md §5).

Clean-pair judges are close to chance, but a clip with an obvious defect loses most of its votes, so this layer
must be reliable before it is sensitive: a hard flag fires only on something a listener cannot miss, and everything
less certain is a soft flag that later layers may weigh. `analyse` takes the clip as the system produced it (native
rate, before standardisation, so clipping plateaus and digital-zero dropouts survive), the prompt and the Whisper
words from `spero.judges.asr`, and returns a `DefectReport`:

- **ASR checks.** Word and character error rates against the best-matching reading of the prompt
  (`spero.text.variants.score_best`), and from the word alignment: skipped content words and the longest run of
  skipped words, inserted words, repeated words (a word or phrase said twice), and whether the first word is right.
  The CTC recogniser (no language model) adds its own skips and repeats, and, from the forced alignment of the
  prompt to its posteriors (`spero.judges.asr.ReferenceAligner`), content words the audio lacks (their letters
  score near zero wherever the path puts them) and letters it heard that the prompt does not account for. These
  catch the spliced-out word and the repeated phrase that Whisper's language model writes back as the fluent text.
- **Timing checks.** The longest pause inside the speech (energy VAD and gaps between word timestamps) and how many
  pauses exceed `pause_min_s`; seconds of speech per spoken character against fixed bounds; runaway (words after
  the end of the text, or speech continuing after the last word); leading and trailing silence.
- **Signal checks.** Clipping plateaus, digital-zero dropouts (hard-gated silences at word or sentence boundaries
  are excused: they are pauses, not drop-outs), level jumps, and 7-12 kHz whistle peakiness.
- **Window scores.** Every finding is placed in time; a 3-second window's score is exp(-load), where load sums the
  findings that overlap it. The opening window (the 3 s every listener hears) and the worst window are reported.

Each check carries its value, its level (ok, soft, hard) and a severity: 0 at the soft threshold, 1 at the hard one.
`defect` is True when any check is hard. Thresholds live in `spero_tts/data/defect-thresholds.json`.

**Two copies (ruler v3, `docs/ruler-v3.md` §3).** D-sel is the layer as above, fed Whisper large-v3 words. D-gate is
the same detectors fed a second ASR family (`spero.judges.asr`'s `parakeet` engine) in place of Whisper, so the gate
does not share the selection side's blind spots; the wav2vec2 verbatim pass and forced alignment are shared. Its
thresholds (`configs/ruler/defect-thresholds-gate.json`, made by `derive_gate_thresholds`) are D-sel's except:

- each of the four WER and CER bounds (soft and hard) is the smallest value on a 0.001 grid, never below D-sel's, at
  which that check's flag rate on the calibration half of the human bank is no higher than D-sel's on the same
  clips (`gate_bound`); no TTS clip and no AA number enters;
- `low_confidence` and the low-probability window load are off: both are on Whisper's word-probability scale.

Run D-gate with `--gate` and the Parakeet transcripts in place of Whisper's.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

try:
    from enum import StrEnum
except ImportError:  # Python 3.10
    from enum import Enum

    class StrEnum(str, Enum):  # type: ignore[no-redef]
        def __str__(self) -> str:
            return str(self.value)

import numpy as np
import numpy.typing as npt
import orjson
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from spero_tts.audio.io import as_mono, load_audio, resample
from spero_tts.audio.pauses import internal_pauses, speech_segments
from spero_tts.audio.signal import clipping_ratio, dropout_runs, level_jumps
from spero_tts.audio.whistle import whistle_metrics
from spero_tts.judges.asr import AlignedWord, ReferenceAlignment, Transcript, Word, read_alignments, read_transcripts
from spero_tts.text.scoring import WordOp, align_words, normalize_for_scoring
from spero_tts.text.variants import number_words, score_best

__all__ = [
    "CHECKS",
    "DEFAULT_GATE_THRESHOLDS",
    "DEFAULT_THRESHOLDS",
    "GATE_CALIBRATED",
    "GATE_DROPPED",
    "Check",
    "DefectReport",
    "DefectThresholds",
    "Finding",
    "GateBound",
    "Level",
    "analyse",
    "analyse_manifest",
    "calibrate_gate",
    "derive_gate_thresholds",
    "gate_bound",
    "load_thresholds",
    "spoken_length",
]

DEFAULT_THRESHOLDS = Path(__file__).resolve().parents[1] / "data" / "defect-thresholds.json"
DEFAULT_GATE_THRESHOLDS = DEFAULT_THRESHOLDS
"""D-gate's thresholds: D-sel's, with WER and CER set on human speech and the Whisper-scale checks off."""
PLAYBACK_RATE = 24000
SILENT_PEAK = 1e-4
"""A clip whose peak is under -80 dBFS is silent, whatever Whisper heard in it."""
TOLERANCE = 1e-9
"""Slack on every threshold comparison: times built from 10 ms frames differ by float noise (a 1.2 s gap can come
out as 1.1999999999999997), which must not decide between levels."""

CHECKS = (
    "no_speech",
    "cer",
    "wer",
    "skipped_words",
    "skip_run",
    "inserted_words",
    "repeated_words",
    "verbatim_skipped_words",
    "verbatim_repeated_words",
    "aligned_missing_words",
    "unexplained_speech",
    "first_word",
    "pause",
    "pause_count",
    "rate_slow",
    "rate_fast",
    "runaway_words",
    "runaway_speech",
    "leading_silence",
    "trailing_silence",
    "clipping",
    "dropouts",
    "level_jump",
    "whistle",
    "low_confidence",
    "opening_window",
    "worst_window",
)
"""Every check `analyse` runs, in report order."""

# Words whose loss a listener rarely notices; a skipped word outside this list is a skipped content word.
# fmt: off
FUNCTION_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "nor", "so", "yet", "for", "of", "in", "on", "at", "to", "by", "with",
    "from", "up", "as", "into", "onto", "than", "then", "that", "this", "these", "those", "it", "its", "is", "i",
    "me", "my", "we", "us", "our", "you", "your", "he", "him", "his", "she", "her", "they", "them", "their", "there",
    "here", "am", "are", "was", "were", "be", "been", "being", "do", "does", "did", "done", "have", "has", "had",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must", "not", "no", "just", "very", "too",
    "also", "if", "when", "while", "what", "which", "who", "whom", "whose", "how", "all", "any", "some", "each",
    "such", "own", "same", "other", "only", "about", "over", "out", "off",
})
# fmt: on

_PUNCTUATED = re.compile(
    r"[.,;:!?\N{HORIZONTAL ELLIPSIS}\N{EM DASH}\N{EN DASH}-][\"'\N{RIGHT DOUBLE QUOTATION MARK})]*$"
)


class Level(StrEnum):
    OK = "ok"
    SOFT = "soft"
    HARD = "hard"


class Bound(BaseModel):
    """Soft and hard thresholds of one check. `below` checks fire when the value is at or under the threshold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    soft: float | None = None
    hard: float | None = None
    below: bool = False
    how: str = Field(min_length=1, description="How the threshold was chosen")

    @model_validator(mode="after")
    def _check(self) -> Bound:
        if self.soft is not None and self.hard is not None:
            ordered = self.hard <= self.soft if self.below else self.hard >= self.soft
            if not ordered:
                raise ValueError(f"hard threshold {self.hard} is milder than soft {self.soft}")
        return self

    def level(self, value: float) -> Level:
        def beyond(threshold: float | None) -> bool:
            if threshold is None:
                return False
            return value <= threshold + TOLERANCE if self.below else value >= threshold - TOLERANCE

        if beyond(self.hard):
            return Level.HARD
        return Level.SOFT if beyond(self.soft) else Level.OK

    def severity(self, value: float) -> float:
        """How far past the soft threshold: 0 at it and 1 at the hard one, linear and unbounded beyond. With one
        threshold only, the excess relative to that threshold (a hard-only check starts at 1). Never negative."""
        if self.soft is not None and self.hard is not None and self.soft != self.hard:
            excess = (self.soft - value) if self.below else (value - self.soft)
            return max(0.0, excess / abs(self.hard - self.soft))
        threshold = self.soft if self.soft is not None else self.hard
        if threshold is None:
            return 0.0
        excess = (threshold - value) if self.below else (value - threshold)
        if excess < 0:
            return 0.0
        return (0.0 if self.soft is not None else 1.0) + excess / max(abs(threshold), 1e-9)


class Params(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    pause_min_s: float = 1.0
    """A pause at least this long counts towards `pause_count` (design §5: pauses over 1.0 s)."""
    pause_source: Literal["vad", "words", "both"] = "both"
    """Where pauses come from: gaps between energy-VAD speech segments, gaps between Whisper word timestamps, or
    the union of both (a pause filled with breath noise is speech to the VAD but a gap to Whisper)."""
    window_s: float = 3.0
    window_hop_s: float = 0.25
    gated_min_s: float = 0.03
    """A digital-zero run at least this long, at a word or sentence boundary, is a gated pause, not a dropout."""
    boundary_tolerance_s: float = 0.15
    pause_punctuation_allowance_s: float = 0.3
    """Subtracted from a pause after a clause mark (comma, colon, semicolon, dash) before the pause check compares
    it."""
    pause_sentence_allowance_s: float = 0.3
    """Subtracted instead after a sentence end or an ellipsis (".", "?", "!", "...")."""
    weight_skip: float = 1.0
    weight_insert: float = 1.0
    weight_substitute: float = 0.5
    weight_verbatim: float = 0.5
    """Scale on the verbatim (CTC) pass's skips and insertions in the window load."""
    missing_word_score: float = -4.0
    """A literal content word of the prompt whose forced-alignment score (mean log posterior of its letters at
    their best frames) is at or below this is missing from the audio (`aligned_missing_words`)."""
    weight_aligned_missing: float = 1.0
    weight_unexplained_letter: float = 0.1
    """Window load per letter the CTC recogniser heard that the prompt does not account for."""
    weight_dropout: float = 1.0
    weight_clipping_per_ms: float = 0.05
    low_probability: float = 0.4
    """Words below this Whisper probability add (low_probability - p) / low_probability to their window's load."""


class DefectThresholds(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    status: Literal["provisional", "frozen"]
    date: str
    chosen_on: str
    notes: tuple[str, ...] = ()
    params: Params
    checks: dict[str, Bound]

    @model_validator(mode="after")
    def _check(self) -> DefectThresholds:
        missing = [name for name in CHECKS if name not in self.checks]
        unknown = [name for name in self.checks if name not in CHECKS]
        if missing or unknown:
            raise ValueError(f"defect thresholds: missing {missing}, unknown {unknown}")
        return self


@lru_cache(maxsize=4)
def load_thresholds(path: Path = DEFAULT_THRESHOLDS) -> DefectThresholds:
    return DefectThresholds.model_validate_json(path.read_bytes())


class Check(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    value: float
    level: Level
    severity: float
    detail: str = ""


class DefectReport(BaseModel):
    """Everything Layer 1 measured on one clip. Times are seconds from the start of the clip."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    _alignment: Any = PrivateAttr(default=None)

    text: str
    transcript: str
    variant: str = Field(description="The reading of the prompt the transcript matched best")
    duration_s: float
    wer: float
    cer: float
    ref_words: int
    skipped: tuple[str, ...] = Field(description="Skipped content words")
    skip_run: int = Field(description="Longest run of consecutive skipped words, function words included")
    inserted: tuple[str, ...]
    repeated: tuple[str, ...]
    substituted: tuple[tuple[str, str], ...]
    verbatim_transcript: str | None = Field(description="The CTC recogniser's transcript, when it ran")
    verbatim_skipped: tuple[str, ...]
    verbatim_repeated: tuple[str, ...]
    aligned_reading: str | None = Field(default=None, description="The reading the forced alignment placed")
    aligned_missing: tuple[str, ...] = Field(default=(), description="Content words the forced alignment misses")
    aligned_min_score: float | None = Field(default=None, description="Lowest content-word alignment score")
    unexplained_letters: int = 0
    unexplained: tuple[tuple[float, float, str], ...] = Field(
        default=(), description="Heard letters the prompt does not account for, as (start, end, letters)"
    )
    first_word_ok: bool
    longest_pause_s: float
    """Longest silence inside the speech, before any allowance for punctuation."""
    longest_pause_at_s: float | None
    vad_longest_pause_s: float
    word_gap_longest_s: float
    pause_count: int
    speech_s: float
    spoken_chars: int
    seconds_per_char: float
    runaway_words: int
    runaway_speech_s: float
    leading_silence_s: float
    trailing_silence_s: float
    clipping_ratio: float
    dropouts: tuple[tuple[float, float], ...]
    gated_silences: int
    max_level_jump_db: float
    whistle_peakiness_db: float | None
    mean_word_probability: float | None
    opening_score: float
    worst_window_score: float
    worst_window_start_s: float
    findings: tuple[Finding, ...] = Field(description="Placed findings behind the window scores, in time order")
    checks: tuple[Check, ...]
    defect: bool
    thresholds_version: str

    @property
    def flags(self) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if c.level is not Level.OK)

    @property
    def hard_flags(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.checks if c.level is Level.HARD)

    def check(self, name: str) -> Check:
        for c in self.checks:
            if c.name == name:
                return c
        raise KeyError(name)


# Spoken length: the prompt with numbers and symbols written as words, counted in letters


_CLOCK = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_SYMBOL_WORDS = {"$": " dollars ", "%": " percent ", "&": " and ", "@": " at ", "+": " plus ", "°": " degrees "}


def _number_spoken(token: str) -> str:
    whole, _, fraction = token.replace(",", "").partition(".")
    if not whole.isdigit():
        return token
    value = int(whole)
    if len(whole) > 12 or (whole.startswith("0") and len(whole) > 1):
        spoken = " ".join(number_words(int(d)) for d in whole)
    elif 1100 <= value <= 2099 and value % 100 and "," not in token and not fraction:
        spoken = f"{number_words(value // 100)} {number_words(value % 100)}"  # a year: "nineteen thirty-five"
    else:
        spoken = number_words(value)
    if fraction:
        spoken += " point " + " ".join(number_words(int(d)) for d in fraction)
    return f" {spoken} "


def spoken_length(text: str) -> int:
    """Letters in the prompt as it would be read: numbers, clock times and symbols written out as words."""
    out = _CLOCK.sub(lambda m: f" {number_words(int(m[1]))} {number_words(int(m[2])) if int(m[2]) else ''} ", text)
    out = _NUMBER.sub(lambda m: _number_spoken(m[0]), out)
    for symbol, words in _SYMBOL_WORDS.items():
        out = out.replace(symbol, words)
    return sum(1 for ch in out if ch.isalpha())


# Alignment of the transcript to the prompt


def _token_times(words: Sequence[Word], n_tokens: int) -> list[tuple[float, float]]:
    """A (start, end) time for each normalised hypothesis token, from the Whisper word it most likely came from."""
    if not words or n_tokens == 0:
        return []
    counts = [max(1, len(normalize_for_scoring(w.text).split())) for w in words]
    cumulative = np.cumsum(counts)
    total = int(cumulative[-1])
    out: list[tuple[float, float]] = []
    for k in range(n_tokens):
        position = (k + 0.5) * total / n_tokens
        index = min(int(np.searchsorted(cumulative, position, side="left")), len(words) - 1)
        out.append((words[index].start, words[index].end))
    return out


class Finding(BaseModel):
    """One thing found at a place in the clip, with the weight it adds to the load of every window it overlaps."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[
        "skip",
        "insert",
        "substitute",
        "verbatim_skip",
        "verbatim_insert",
        "aligned_missing",
        "unexplained",
        "pause",
        "dropout",
        "clipping",
        "level_jump",
        "low_probability",
        "leading",
    ]
    start: float
    end: float
    weight: float
    detail: str = ""


@dataclass(frozen=True, slots=True)
class _Alignment:
    skipped: tuple[str, ...]
    skip_run: int
    inserted: tuple[str, ...]
    repeated: tuple[str, ...]
    substituted: tuple[tuple[str, str], ...]
    first_word_ok: bool
    runaway_words: int
    last_matched_end: float | None
    events: tuple[Finding, ...]


def _repeated_flags(hyp: list[str], inserted: list[bool]) -> list[bool]:
    """Mark inserted tokens that repeat the tokens right before or after them ("the the", "on the on the")."""
    flags = [False] * len(hyp)
    i = 0
    while i < len(hyp):
        if not inserted[i]:
            i += 1
            continue
        j = i
        while j < len(hyp) and inserted[j]:
            j += 1
        length = j - i
        run = hyp[i:j]
        if hyp[max(0, i - length) : i] == run or hyp[j : j + length] == run:
            flags[i:j] = [True] * length
        else:
            for k in range(i, j):
                if (k > 0 and hyp[k - 1] == hyp[k]) or (k + 1 < len(hyp) and hyp[k + 1] == hyp[k]):
                    flags[k] = True
        i = j
    return flags


def _align(variant: str, transcript: str, words: Sequence[Word], params: Params) -> _Alignment:
    ops: list[WordOp] = align_words(variant, transcript)
    hyp_tokens = [op.hyp for op in ops if op.hyp is not None]
    times = _token_times(words, len(hyp_tokens))
    inserted_mask = [op.op == "insert" for op in ops if op.hyp is not None]
    repeated_mask = _repeated_flags([t for t in hyp_tokens if t is not None], inserted_mask)

    skipped: list[str] = []
    inserted: list[str] = []
    repeated: list[str] = []
    substituted: list[tuple[str, str]] = []
    events: list[Finding] = []
    skip_run = run = 0
    hyp_index = 0
    last_matched_hyp: int | None = None
    first_ref_seen = False
    first_word_ok = True
    trailing_inserts = 0

    def boundary_time() -> float:
        if not times:
            return 0.0
        if hyp_index < len(times):
            return times[hyp_index][0]
        return times[-1][1]

    for op in ops:
        if op.op == "delete":
            assert op.ref is not None
            run += 1
            skip_run = max(skip_run, run)
            if op.ref not in FUNCTION_WORDS:
                skipped.append(op.ref)
            t = boundary_time()
            events.append(Finding(kind="skip", start=t, end=t, weight=params.weight_skip, detail=op.ref))
            if not first_ref_seen:
                first_word_ok, first_ref_seen = False, True
            continue
        run = 0
        start, end = times[hyp_index] if hyp_index < len(times) else (0.0, 0.0)
        if op.op == "insert":
            assert op.hyp is not None
            inserted.append(op.hyp)
            if repeated_mask[hyp_index]:
                repeated.append(op.hyp)
            events.append(Finding(kind="insert", start=start, end=end, weight=params.weight_insert, detail=op.hyp))
            if not first_ref_seen and op.hyp not in FUNCTION_WORDS:
                first_word_ok = False
            trailing_inserts += 1
        else:
            if op.op == "substitute":
                assert op.ref is not None and op.hyp is not None
                substituted.append((op.ref, op.hyp))
                events.append(
                    Finding(
                        kind="substitute",
                        start=start,
                        end=end,
                        weight=params.weight_substitute,
                        detail=f"{op.ref} -> {op.hyp}",
                    )
                )
                if not first_ref_seen:
                    first_word_ok = False
            first_ref_seen = True
            last_matched_hyp = hyp_index
            trailing_inserts = 0
        hyp_index += 1

    last_end = times[last_matched_hyp][1] if last_matched_hyp is not None and times else None
    return _Alignment(
        skipped=tuple(skipped),
        skip_run=skip_run,
        inserted=tuple(inserted),
        repeated=tuple(repeated),
        substituted=tuple(substituted),
        first_word_ok=first_word_ok,
        runaway_words=trailing_inserts if last_matched_hyp is not None else 0,
        last_matched_end=last_end,
        events=tuple(events),
    )


# Signal helpers


def _pauses(spans: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """One span per pause: overlapping estimates of the same silence (a VAD gap and a word gap) are grouped, and
    the longest estimate stands for the group. Their union would be longer than any measurement of it."""
    groups: list[list[tuple[float, float]]] = []
    for span in sorted(spans):
        if groups and span[0] < max(e for _, e in groups[-1]):
            groups[-1].append(span)
        else:
            groups.append([span])
    return [max(group, key=lambda span: span[1] - span[0]) for group in groups]


_SENTENCE_MARKS = frozenset(".?!\N{HORIZONTAL ELLIPSIS}")


def _pause_allowance(
    start: float, words: Sequence[Word], alignment: ReferenceAlignment | None, params: Params
) -> float:
    """How much a pause starting at `start` is forgiven: the sentence allowance after a sentence end or an ellipsis,
    the clause allowance after other punctuation, none inside a phrase. The mark comes from the Whisper word that
    ends nearest before the pause, or from the prompt's own punctuation after the reference word the forced
    alignment ends there (Whisper often drops an ellipsis or a dash), whichever is stronger."""
    tolerance = params.boundary_tolerance_s
    marks = ""
    before = [w for w in words if w.end <= start + tolerance]
    if before and (m := _PUNCTUATED.search(before[-1].text)) is not None:
        marks += m.group()
    if alignment is not None:
        placed = [w for w in alignment.words if w.end <= start + tolerance and w.end > 0]
        if placed:
            marks += placed[-1].after
    if any(ch in _SENTENCE_MARKS for ch in marks):
        return params.pause_sentence_allowance_s
    return params.pause_punctuation_allowance_s if marks.strip("\"'\N{RIGHT DOUBLE QUOTATION MARK})") else 0.0


def _pause_spans(
    segments: Sequence[tuple[float, float]], words: Sequence[Word], source: str
) -> list[tuple[float, float]]:
    """Silences inside the speech: gaps between VAD speech segments, gaps between word timestamps, or both."""
    spans: list[tuple[float, float]] = []
    if source in {"vad", "both"}:
        spans += [(a_end, b_start) for (_, a_end), (b_start, _) in pairwise(segments)]
    if source in {"words", "both"} and segments:
        first, last = segments[0][0], segments[-1][1]
        spans += [
            (a.end, b.start) for a, b in pairwise(words) if b.start > a.end and first <= a.end and b.start <= last
        ]
    return spans


def _excused(run: tuple[float, float], words: Sequence[Word], params: Params) -> bool:
    """A digital-zero run that is a hard-gated pause, not a dropout: long enough, and either outside every word or
    at a punctuated word boundary (Whisper often stretches a sentence's last word over the pause after it)."""
    start, end = run
    if end - start < params.gated_min_s:
        return False
    tol = params.boundary_tolerance_s
    if not any(w.start + tol < end and w.end - tol > start for w in words):
        return True
    middle = (start + end) / 2
    for a, b in pairwise(words):
        if _PUNCTUATED.search(a.text) and a.start + (a.end - a.start) / 2 <= middle <= b.start + tol:
            return True
    return False


def _clipping_events(x: npt.NDArray[np.float32], sr: int, params: Params) -> list[Finding]:
    """Clipping plateaus (3+ samples at the clip's own extreme), one event per 10 ms frame that holds any, weighted
    by the milliseconds of plateau in it."""
    a = x.astype(np.float64)
    if a.size == 0:
        return []
    mask = np.zeros(a.size, dtype=np.bool_)
    for signed in (a, -a):
        peak = float(signed.max())
        if peak <= 0:
            continue
        hit = signed >= peak * (1.0 - 1e-6)
        edges = np.diff(np.concatenate([[0], hit.astype(np.int8), [0]]))
        for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
            if e - s >= 3:
                mask[s:e] = True
    if not mask.any():
        return []
    hop = max(1, sr // 100)
    counts = np.add.reduceat(mask.astype(np.int64), np.arange(0, a.size, hop))
    per_sample = params.weight_clipping_per_ms * 1000.0 / sr
    return [
        Finding(kind="clipping", start=f * hop / sr, end=(f + 1) * hop / sr, weight=float(counts[f]) * per_sample)
        for f in np.flatnonzero(counts)
    ]


def _window_scores(events: Sequence[Finding], duration: float, params: Params) -> tuple[float, float, float]:
    """(opening score, worst score, worst window start), where a window's score is exp(-load) and its load is the
    summed weight of the events that overlap it."""
    width = params.window_s

    def load(start: float) -> float:
        end = start + width
        return sum(e.weight for e in events if e.start <= end and e.end >= start)

    last = max(0.0, duration - width)
    starts = [float(s) for s in np.arange(0.0, last + 1e-9, params.window_hop_s)] or [0.0]
    if starts[-1] < last:
        starts.append(last)
    loads = [load(s) for s in starts]
    worst = int(np.argmax(loads))
    return math.exp(-loads[0]), math.exp(-loads[worst]), starts[worst]


def _check(name: str, value: float, t: DefectThresholds, detail: str = "", *, applies: bool = True) -> Check:
    bound = t.checks[name]
    if not applies:
        return Check(name=name, value=float(value), level=Level.OK, severity=0.0, detail=detail or "not applicable")
    return Check(
        name=name,
        value=float(value),
        level=bound.level(value),
        severity=round(bound.severity(value), 4),
        detail=detail,
    )


_PHANTOM_TAIL_RMS_FLOOR = 0.005
"""~-46 dBFS RMS floor below which trailing audio contains no voiced acoustic energy."""


def _has_voiced_tail(
    x: npt.NDArray[np.float32],
    sr: int,
    last_matched_end: float,
    segments: Sequence[tuple[float, float]],
) -> bool:
    """True when voiced speech energy exists after `last_matched_end` (excluding a tiny 50 ms word-end margin)."""
    margin = 0.05
    if any(seg_end > last_matched_end + margin + 0.03 for _, seg_end in segments):
        return True
    start_sample = min(x.size, max(0, round((last_matched_end + margin) * sr)))
    tail = x[start_sample:]
    if tail.size == 0:
        return False
    rms = float(np.sqrt(np.mean(tail.astype(np.float64) ** 2)))
    return rms >= _PHANTOM_TAIL_RMS_FLOOR


def _trim_trailing_runaway_words(
    words: Sequence[Word],
    runaway_tokens: int,
    last_matched_end: float | None,
) -> list[Word]:
    """Drop trailing `Word` items accounting for `runaway_tokens` phantom insertions past `last_matched_end`."""
    if runaway_tokens <= 0 or not words:
        return list(words)
    kept = list(words)
    dropped_tokens = 0
    while kept and dropped_tokens < runaway_tokens:
        if last_matched_end is not None and kept[-1].end <= last_matched_end - 0.05:
            break
        tok_count = max(1, len(normalize_for_scoring(kept[-1].text).split()))
        kept.pop()
        dropped_tokens += tok_count
    return kept


def _secondary_alignment(text: str, secondary_transcript: str, params: Params) -> _Alignment:
    _, sec_variant = score_best(text, secondary_transcript)
    return _align(sec_variant, secondary_transcript, (), params)


def analyse(
    audio: npt.ArrayLike,
    sr: int,
    text: str,
    words: Sequence[Word],
    *,
    transcript: str | None = None,
    verbatim: Sequence[Word] | None = None,
    alignment: ReferenceAlignment | None = None,
    thresholds: DefectThresholds | None = None,
    consensus_single_word_hard: bool = False,
    secondary_transcript: str | None = None,
) -> DefectReport:
    """Run every Layer 1 check on one clip, decoded at its native rate. `words` are the clip's Whisper words;
    `transcript` defaults to those words joined with spaces. `verbatim` are the CTC recogniser's words
    (`Transcriber(engine="ctc")` or `ReferenceAligner`); without them the two verbatim checks do not apply.
    `alignment` is the prompt's forced alignment from the same CTC pass; without it the two alignment checks do not
    apply.

    Optional D-sel v3 consensus rules (both off by default so `provisional-2` / `gate-1` remain byte-identical):
    - `consensus_single_word_hard=True`: escalates a 1-word content deletion confirmed by BOTH ASR and CTC forced
      alignment (`score <= params.missing_word_score`, default `-4.0`) to a hard defect.
    - When `consensus_single_word_hard=True` or `secondary_transcript` is given, trailing runaway insertions heard
      by only one ASR in a region with zero voiced acoustic energy (e.g. Whisper `"Thank you for watching."` in
      trailing silence) are filtered out before scoring.
    """
    t = thresholds or load_thresholds()
    p = t.params
    x = as_mono(audio)
    if sr <= 0:
        raise ValueError("sample rate must be positive")
    duration = x.size / sr
    active_words: Sequence[Word] = words
    hypothesis = transcript if transcript is not None else " ".join(w.text for w in active_words)

    rates, variant = score_best(text, hypothesis)
    aligned = _align(variant, hypothesis, active_words, p)
    verbatim_text = " ".join(w.text for w in verbatim) if verbatim is not None else None
    heard: _Alignment | None = None
    if verbatim is not None and verbatim_text is not None:
        _, verbatim_variant = score_best(text, verbatim_text)
        heard = _align(verbatim_variant, verbatim_text, verbatim, p)

    segments = speech_segments(x, sr)
    audible = x.size > 0 and float(np.max(np.abs(x))) >= SILENT_PEAK
    if not segments and active_words and audible:
        # A safety net for an audible clip in which the energy VAD finds no speech (before the hysteresis cap in
        # spero.audio.pauses, a clip with almost no silence did this); the words still say where the speech is.
        segments = [(active_words[0].start, min(active_words[-1].end, duration))]

    # Optional consensus/v3 filtering: drop single-ASR phantom trailing runaways in silent tails
    sec_aligned: _Alignment | None = None
    if secondary_transcript is not None:
        sec_aligned = _secondary_alignment(text, secondary_transcript, p)
    consensus_enabled = consensus_single_word_hard or secondary_transcript is not None
    if consensus_enabled and aligned.runaway_words > 0 and aligned.last_matched_end is not None:
        second_opinion = sec_aligned if sec_aligned is not None else heard
        if (
            second_opinion is not None
            and second_opinion.runaway_words == 0
            and not _has_voiced_tail(x, sr, aligned.last_matched_end, segments)
        ):
            trimmed_words = _trim_trailing_runaway_words(active_words, aligned.runaway_words, aligned.last_matched_end)
            if len(trimmed_words) < len(active_words):
                active_words = trimmed_words
                hypothesis = " ".join(w.text for w in active_words)
                rates, variant = score_best(text, hypothesis)
                aligned = _align(variant, hypothesis, active_words, p)

    no_speech = not active_words or not segments or not audible
    speech_start = segments[0][0] if segments else 0.0
    speech_end = segments[-1][1] if segments else 0.0
    speech_s = max(0.0, speech_end - speech_start)
    leading = speech_start if segments else duration
    trailing = max(0.0, duration - speech_end) if segments else duration

    pauses = _pauses(_pause_spans(segments, active_words, p.pause_source))
    longest = max(((e - s, s) for s, e in pauses), default=(0.0, 0.0))
    long_pauses = [(s, e) for s, e in pauses if e - s >= p.pause_min_s - TOLERANCE]
    # The pause check allows more at punctuation: a long breath after a full stop or an ellipsis is style, the same
    # silence inside a phrase is the voice losing its place.
    effective = [(e - s - _pause_allowance(s, active_words, alignment, p), s, e) for s, e in pauses]
    worst_pause = max(effective, default=(0.0, 0.0, 0.0))
    vad_longest = internal_pauses(x, sr, p.pause_min_s).longest_s
    word_gap_longest = max((e - s for s, e in _pause_spans(segments, active_words, "words")), default=0.0)

    chars = spoken_length(text)
    per_char = speech_s / chars if chars else 0.0
    rate_applies = chars > 0 and speech_s > 0

    runaway_speech = 0.0
    if aligned.last_matched_end is not None and segments:
        runaway_speech = max(0.0, speech_end - aligned.last_matched_end)

    clip = clipping_ratio(x)
    runs = dropout_runs(x, sr)
    excused = [r for r in runs if _excused(r, active_words, p)]
    dropouts = tuple(r for r in runs if r not in excused)
    jumps = level_jumps(x, sr)
    max_jump = max((abs(j.delta_db) for j in jumps), default=0.0)
    # Whistle at the 24 kHz playback rate (design §4): skip no-op resample when audio is already at 24 kHz.
    whistle_audio = x if sr == PLAYBACK_RATE else resample(x, sr, PLAYBACK_RATE)
    whistle = whistle_metrics(whistle_audio, PLAYBACK_RATE).peakiness_db
    probabilities = [w.probability for w in active_words]
    mean_probability = float(np.mean(probabilities)) if probabilities else None

    missing: list[AlignedWord] = []
    content_scores: list[float] = []
    placed = alignment is not None and alignment.complete  # an incomplete alignment placed nothing
    if alignment is not None and placed:
        for w in alignment.words:
            if w.literal and w.text not in FUNCTION_WORDS:
                content_scores.append(w.score)
                if w.score <= p.missing_word_score + TOLERANCE:
                    missing.append(w)
    unexplained = alignment.unexplained if alignment is not None and placed else ()
    unexplained_letters = sum(len(letters) for _, _, letters in unexplained)

    events = list(aligned.events)
    events += [
        Finding(kind="aligned_missing", start=w.start, end=w.end, weight=p.weight_aligned_missing, detail=w.text)
        for w in missing
    ]
    events += [
        Finding(kind="unexplained", start=s, end=e, weight=p.weight_unexplained_letter * len(letters), detail=letters)
        for s, e, letters in unexplained
    ]
    if heard is not None:  # the verbatim pass adds what Whisper smoothed over, at half weight
        events += [
            f.model_copy(update={"kind": f"verbatim_{f.kind}", "weight": f.weight * p.weight_verbatim})
            for f in heard.events
            if f.kind in {"skip", "insert"}
        ]
    events += [
        Finding(kind="pause", start=s, end=e, weight=t.checks["pause"].severity(value), detail=f"{e - s:.2f}s")
        for value, s, e in effective
    ]
    events += [Finding(kind="dropout", start=s, end=e, weight=p.weight_dropout) for s, e in dropouts]
    events += _clipping_events(x, sr, p)
    events += [
        Finding(
            kind="level_jump",
            start=j.time_s,
            end=j.time_s,
            weight=t.checks["level_jump"].severity(abs(j.delta_db)),
            detail=f"{j.delta_db:+.1f} dB",
        )
        for j in jumps
    ]
    events += [
        Finding(
            kind="low_probability",
            start=w.start,
            end=w.end,
            weight=(p.low_probability - w.probability) / p.low_probability,
            detail=f"{w.text} {w.probability:.2f}",
        )
        for w in active_words
        if w.probability < p.low_probability
    ]
    events.append(Finding(kind="leading", start=0.0, end=leading, weight=t.checks["leading_silence"].severity(leading)))
    events = [e for e in events if e.weight > 0]
    opening, worst, worst_at = _window_scores(events, duration, p)

    speaks = not no_speech
    aligned_missing_check = _check(
        "aligned_missing_words",
        len(missing),
        t,
        " ".join(w.text for w in missing),
        applies=speaks and placed,
    )
    if consensus_single_word_hard and speaks and placed and missing:
        ctc_missing_words = {w.text.lower() for w in missing}
        asr_deleted = {w.lower() for w in aligned.skipped}
        if sec_aligned is not None:
            asr_deleted |= {w.lower() for w in sec_aligned.skipped}
        confirmed_drops = sorted(ctc_missing_words & asr_deleted)
        if confirmed_drops and aligned_missing_check.level is not Level.HARD:
            aligned_missing_check = aligned_missing_check.model_copy(
                update={
                    "level": Level.HARD,
                    "severity": max(aligned_missing_check.severity, 1.0),
                    "detail": f"{aligned_missing_check.detail} (consensus hard: {' '.join(confirmed_drops)})".strip(),
                }
            )

    checks = [
        _check("no_speech", float(no_speech), t, "no words recognised" if not active_words else ""),
        _check("cer", rates.cer, t, applies=speaks),
        _check("wer", rates.wer, t, applies=speaks),
        _check("skipped_words", len(aligned.skipped), t, " ".join(aligned.skipped), applies=speaks),
        _check("skip_run", aligned.skip_run, t, applies=speaks),
        _check("inserted_words", len(aligned.inserted), t, " ".join(aligned.inserted), applies=speaks),
        _check("repeated_words", len(aligned.repeated), t, " ".join(aligned.repeated), applies=speaks),
        _check(
            "verbatim_skipped_words",
            len(heard.skipped) if heard else 0,
            t,
            " ".join(heard.skipped) if heard else "",
            applies=speaks and heard is not None,
        ),
        _check(
            "verbatim_repeated_words",
            len(heard.repeated) if heard else 0,
            t,
            " ".join(heard.repeated) if heard else "",
            applies=speaks and heard is not None,
        ),
        aligned_missing_check,
        _check(
            "unexplained_speech",
            unexplained_letters,
            t,
            " | ".join(f"{s:.2f}s {letters}" for s, _, letters in unexplained[:5]),
            applies=speaks and placed,
        ),
        _check("first_word", float(not aligned.first_word_ok), t, applies=speaks),
        _check("pause", max(0.0, worst_pause[0]), t, f"at {worst_pause[1]:.2f}s" if pauses else "", applies=speaks),
        _check("pause_count", len(long_pauses), t, applies=speaks),
        _check("rate_slow", per_char, t, f"{speech_s:.2f}s for {chars} letters", applies=speaks and rate_applies),
        _check("rate_fast", per_char, t, f"{speech_s:.2f}s for {chars} letters", applies=speaks and rate_applies),
        _check("runaway_words", aligned.runaway_words, t, applies=speaks),
        _check("runaway_speech", runaway_speech, t, applies=speaks),
        _check("leading_silence", leading, t, applies=speaks),
        _check("trailing_silence", trailing, t, applies=speaks),
        _check("clipping", clip, t),
        _check("dropouts", len(dropouts), t, " ".join(f"{s:.3f}-{e:.3f}" for s, e in dropouts[:5])),
        _check("level_jump", max_jump, t, applies=speaks),
        _check("whistle", whistle or 0.0, t, applies=speaks and whistle is not None),
        _check("low_confidence", mean_probability or 0.0, t, applies=mean_probability is not None),
        _check("opening_window", opening, t, applies=speaks),
        _check("worst_window", worst, t, f"from {worst_at:.2f}s", applies=speaks),
    ]

    return DefectReport(
        text=text,
        transcript=hypothesis,
        variant=variant,
        duration_s=duration,
        wer=rates.wer,
        cer=rates.cer,
        ref_words=rates.ref_words,
        skipped=aligned.skipped,
        skip_run=aligned.skip_run,
        inserted=aligned.inserted,
        repeated=aligned.repeated,
        substituted=aligned.substituted,
        verbatim_transcript=verbatim_text,
        verbatim_skipped=heard.skipped if heard else (),
        verbatim_repeated=heard.repeated if heard else (),
        aligned_reading=alignment.reading if alignment is not None else None,
        aligned_missing=tuple(w.text for w in missing),
        aligned_min_score=min(content_scores) if content_scores else None,
        unexplained_letters=unexplained_letters,
        unexplained=tuple(unexplained),
        first_word_ok=aligned.first_word_ok,
        longest_pause_s=longest[0],
        longest_pause_at_s=longest[1] if longest[0] else None,
        vad_longest_pause_s=vad_longest,
        word_gap_longest_s=word_gap_longest,
        pause_count=len(long_pauses),
        speech_s=speech_s,
        spoken_chars=chars,
        seconds_per_char=per_char,
        runaway_words=aligned.runaway_words,
        runaway_speech_s=runaway_speech,
        leading_silence_s=leading,
        trailing_silence_s=trailing,
        clipping_ratio=clip,
        dropouts=dropouts,
        gated_silences=len(excused),
        max_level_jump_db=max_jump,
        whistle_peakiness_db=whistle,
        mean_word_probability=mean_probability,
        opening_score=opening,
        worst_window_score=worst,
        worst_window_start_s=worst_at,
        findings=tuple(sorted(events, key=lambda f: (f.start, f.end))),
        checks=tuple(checks),
        defect=any(c.level is Level.HARD for c in checks),
        thresholds_version=t.version,
    )


# D-gate: the copy fed by a second ASR family (ruler v3)


GATE_CALIBRATED: tuple[str, ...] = ("wer", "cer")
"""Checks whose bounds D-gate sets on human speech, both levels each."""
GATE_DROPPED: tuple[str, ...] = ("low_confidence",)
"""Checks D-gate does not run: their bounds are on Whisper's word-probability scale."""
GATE_GRID = 0.001


@dataclass(frozen=True, slots=True)
class GateBound:
    """One of D-gate's calibrated bounds, with its evidence on the calibration clips."""

    check: str
    level: Literal["soft", "hard"]
    selection: float
    """D-sel's bound."""
    gate: float
    """D-gate's bound: the smallest grid value, never below `selection`, with gate_flags <= selection_flags."""
    clips: int
    selection_flags: int
    """Calibration clips at or beyond D-sel's bound on D-sel's values."""
    gate_flags_at_selection: int
    """Calibration clips at or beyond D-sel's bound on D-gate's values (what D-sel's bound would flag)."""
    gate_flags: int
    """Calibration clips at or beyond `gate` on D-gate's values."""

    def to_json(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "level": self.level,
            "selection": self.selection,
            "gate": self.gate,
            "clips": self.clips,
            "selection_flags": self.selection_flags,
            "gate_flags_at_selection": self.gate_flags_at_selection,
            "gate_flags": self.gate_flags,
        }


def _at_or_beyond(values: Sequence[float | None], bound: float) -> int:
    return sum(1 for v in values if v is not None and v >= bound - TOLERANCE)


def gate_bound(
    selection_values: Sequence[float | None],
    gate_values: Sequence[float | None],
    selection_bound: float,
    *,
    grid: float = GATE_GRID,
) -> tuple[float, int, int, int]:
    """The smallest bound on `grid`, never below `selection_bound`, at which no more gate values than selection
    values are at or beyond it (an upper-tail check; None means the check did not apply to that clip). Returns the
    bound and the flag counts: selection values at D-sel's bound, gate values at D-sel's bound, gate values at the
    returned bound."""
    allowed = _at_or_beyond(selection_values, selection_bound)
    at_selection = _at_or_beyond(gate_values, selection_bound)
    if at_selection <= allowed:
        return selection_bound, allowed, at_selection, at_selection
    ranked = sorted((v for v in gate_values if v is not None), reverse=True)
    must_exceed = ranked[allowed]  # the (allowed + 1)-th largest gate value may not be flagged
    bound = round((math.floor((must_exceed + TOLERANCE) / grid) + 1) * grid, 9)
    bound = max(bound, selection_bound)
    flagged = _at_or_beyond(gate_values, bound)
    if flagged > allowed:  # cannot happen on a sane grid; refuse rather than write a wrong bound
        raise ValueError(f"no bound on a {grid} grid separates {must_exceed}")
    return bound, allowed, at_selection, flagged


def _value(report: DefectReport, name: str) -> float | None:
    """The check's value, or None where it did not apply (the clip has no speech)."""
    if report.check("no_speech").value:
        return None
    return report.check(name).value


def calibrate_gate(
    selection: Sequence[DefectReport], gate: Sequence[DefectReport], thresholds: DefectThresholds
) -> list[GateBound]:
    """D-gate's WER and CER bounds from paired reports on the same calibration clips: `selection` from Whisper's
    transcripts, `gate` from the second ASR's, both against D-sel's `thresholds`."""
    if len(selection) != len(gate) or not selection:
        raise ValueError("calibration needs the same non-empty list of clips under both copies")
    for s, g in zip(selection, gate, strict=True):
        if s.text != g.text or abs(s.duration_s - g.duration_s) > 1e-6:
            raise ValueError("selection and gate reports must describe the same clips in the same order")
    out: list[GateBound] = []
    for name in GATE_CALIBRATED:
        s_values = [_value(r, name) for r in selection]
        g_values = [_value(r, name) for r in gate]
        bound = thresholds.checks[name]
        for level in ("soft", "hard"):
            limit = bound.soft if level == "soft" else bound.hard
            if limit is None or bound.below:
                raise ValueError(f"{name} needs both bounds, flagging high values")
            value, allowed, at_selection, flagged = gate_bound(s_values, g_values, limit)
            out.append(GateBound(name, level, limit, value, len(selection), allowed, at_selection, flagged))
    return out


def derive_gate_thresholds(
    selection: DefectThresholds,
    bounds: Sequence[GateBound],
    *,
    version: str,
    date: str,
    chosen_on: str,
    notes: Sequence[str] = (),
) -> DefectThresholds:
    """D-gate's thresholds: D-sel's, with the calibrated WER and CER bounds, `low_confidence` off and the
    low-probability window load off (`params.low_probability` 0: no word probability is below it)."""
    by_key = {(b.check, b.level): b for b in bounds}
    wanted = {(name, level) for name in GATE_CALIBRATED for level in ("soft", "hard")}
    if set(by_key) != wanted or len(bounds) != len(wanted):
        raise ValueError(f"need exactly one bound for each of {sorted(wanted)}")
    checks = dict(selection.checks)
    for name in GATE_CALIBRATED:
        soft, hard = by_key[(name, "soft")], by_key[(name, "hard")]
        for b in (soft, hard):
            if b.gate < b.selection - TOLERANCE:
                raise ValueError(f"D-gate's {b.level} {name} bound {b.gate} is below D-sel's {b.selection}")
        evidence = "; ".join(
            f"{b.level} {b.gate:g} (D-sel {b.selection:g}): D-sel flags {b.selection_flags} of {b.clips}, "
            f"D-gate {b.gate_flags_at_selection} at D-sel's bound and {b.gate_flags} at its own"
            for b in (soft, hard)
        )
        checks[name] = Bound(
            soft=soft.gate,
            hard=hard.gate,
            below=False,
            how=(
                f"D-gate: the smallest value on a {GATE_GRID:g} grid, never below D-sel's, whose flag rate on the "
                f"calibration half of the human bank is no higher than D-sel's there. {evidence}. D-sel: "
                f"{selection.checks[name].how}"
            ),
        )
    for name in GATE_DROPPED:
        checks[name] = Bound(
            soft=None,
            hard=None,
            below=selection.checks[name].below,
            how=(
                "Off in D-gate: its bound is on Whisper's word-probability scale, which the second ASR does not "
                f"share. D-sel: {selection.checks[name].how}"
            ),
        )
    return DefectThresholds(
        version=version,
        status=selection.status,
        date=date,
        chosen_on=chosen_on,
        notes=(
            f"D-gate copy of {selection.version}: every bound and parameter is D-sel's except the WER and CER bounds "
            "(set on human speech), low_confidence (off) and params.low_probability (0, so Whisper-scale "
            "low-probability words add no window load).",
            *notes,
            *selection.notes,
        ),
        params=selection.params.model_copy(update={"low_probability": 0.0}),
        checks=checks,
    )


# Running the layer over a manifest (on a VM: it decodes every clip)


_STATE: dict[str, Any] = {}
CARRIED = ("clip_id", "system", "provider", "voice", "gender", "prompt_id", "suite", "seed", "usage", "source_kind")
"""Manifest fields copied into each report row."""


def _init_worker(whisper: str, aligned: str | None, thresholds: str | None) -> None:
    _STATE["whisper"] = read_transcripts(whisper)
    _STATE["aligned"] = read_alignments(aligned) if aligned else {}
    _STATE["thresholds"] = load_thresholds(Path(thresholds)) if thresholds else load_thresholds()


def _analyse_record(record: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    clip_id = str(record["clip_id"])
    audio, sr = load_audio(str(record["audio"]))
    whisper: Transcript = _STATE["whisper"][clip_id]
    ctc = _STATE["aligned"].get(clip_id)
    report = analyse(
        audio,
        sr,
        str(record["text"]),
        whisper.words,
        transcript=whisper.text,
        verbatim=ctc[0].words if ctc else None,
        alignment=ctc[1] if ctc else None,
        thresholds=_STATE["thresholds"],
    )
    kept = {k: record[k] for k in CARRIED if k in record}
    return kept | {
        "sr": sr,
        "elapsed_s": round(time.perf_counter() - started, 3),
        "report": report.model_dump(mode="json"),
    }


def analyse_manifest(
    clips_path: Path | str,
    whisper_path: Path | str,
    out_path: Path | str,
    *,
    aligned_path: Path | str | None = None,
    thresholds_path: Path | str | None = None,
    processes: int | None = None,
) -> dict[str, float]:
    """Run `analyse` over a JSONL manifest of clips (`clip_id`, a local `audio` path and the prompt `text`, plus any
    of `CARRIED`), with the Whisper transcripts from `spero.judges.asr.transcribe_manifest` and, optionally, the CTC
    transcripts and alignments from `align_manifest`. Writes one row per clip (the carried fields, the native rate
    and the report) in manifest order and returns clips, defects and timing."""
    clips, out = Path(clips_path), Path(out_path)
    with clips.open("rb") as handle:
        records = [orjson.loads(line) for line in handle if line.strip()]
    args = (
        str(whisper_path),
        str(aligned_path) if aligned_path else None,
        str(thresholds_path) if thresholds_path else None,
    )
    started = time.perf_counter()
    workers = processes or max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=args) as pool:
        rows = list(pool.map(_analyse_record, records, chunksize=8))
    wall = time.perf_counter() - started
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("wb") as handle:
        for row in rows:
            handle.write(orjson.dumps(row) + b"\n")
    os.replace(tmp, out)
    return {
        "clips": float(len(rows)),
        "defects": float(sum(bool(r["report"]["defect"]) for r in rows)),
        "wall_s": wall,
        "cpu_s_per_clip": sum(float(r["elapsed_s"]) for r in rows) / len(rows) if rows else 0.0,
    }


def _main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the defect layer over a clip manifest")
    parser.add_argument("clips", type=Path, help="JSONL: clip_id, audio, text (+ system, voice, prompt_id, ...)")
    parser.add_argument(
        "--whisper",
        "--transcripts",
        dest="whisper",
        type=Path,
        required=True,
        help="transcribe_manifest output: Whisper's for D-sel, the parakeet engine's for D-gate",
    )
    parser.add_argument("--aligned", type=Path, default=None, help="align_manifest output (CTC + alignment)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, default=None)
    parser.add_argument(
        "--gate", action="store_true", help="D-gate: default thresholds are configs/ruler/defect-thresholds-gate.json"
    )
    parser.add_argument("--processes", type=int, default=None)
    args = parser.parse_args(None if argv is None else list(argv))
    thresholds = args.thresholds or (DEFAULT_GATE_THRESHOLDS if args.gate else None)
    stats = analyse_manifest(
        args.clips,
        args.whisper,
        args.out,
        aligned_path=args.aligned,
        thresholds_path=thresholds,
        processes=args.processes,
    )
    print(orjson.dumps(stats).decode())


if __name__ == "__main__":
    _main()
