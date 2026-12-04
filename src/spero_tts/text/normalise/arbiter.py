"""Selective Span Arbiter and Document Glossary (Odesa Tier-0 / Tier-1 escalation interface).

Deterministic normalisation (`spero.text.normalise.normalise`) is Tier 0: fast, zero-hallucination, and fixed-point.
Some spans remain genuinely context-ambiguous without semantic or phonetic disambiguation:

- English heteronyms (`read`, `lead`, `live`, `wind`, `tear`, `bass`, `bow`, `row`, `wound`, `close`, `present`,
  `record`, `minute`, `invalid`),
- unknown ALL-CAPS tokens that fail English pronounceability heuristics,
- high-ambiguity abbreviations (`Sr.`, `Co.`, `Ch.`, `St.`),
- ambiguous numeric pairs (`M-N` range/height/score/record; `M/N` fraction/date/rating).

`detect_ambiguous_spans` surfaces only those spans with a closed candidate set (`AmbiguousSpan`).
`SelectiveSpanArbiter` delegates each detected span to a pluggable Tier-1 scorer under a strict constrained-choice
contract: the scorer may ONLY pick an integer index into `span.candidates` (never generate free-form text), and if
its confidence falls below `tau` (or is invalid, or raises), the arbiter abstains with zero regression.
`DocumentGlossary` propagates resolved acronyms and entities consistently across paragraphs and chunks.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from spero_tts.text.normalise.lexicon import lexicon
from spero_tts.text.normalise.numbers import cardinal, fraction, ordinal
from spero_tts.text.normalise.timeparts import MONTHS, valid_date
from spero_tts.text.normalise.wordlist import is_word
from spero_tts.text.normalise.words import is_shouting, spell_letters

__all__ = [
    "HETERONYMS",
    "AmbiguousSpan",
    "ArbiterDecision",
    "ArbiterResult",
    "DocumentGlossary",
    "SelectiveSpanArbiter",
    "SpanKind",
    "SpanScorer",
    "detect_ambiguous_spans",
]

SpanKind = Literal["heteronym", "unknown_acronym", "abbreviation", "numeric_pair"]

# Closed set of high-impact English heteronyms with IPA-labelled pronunciation candidates.
HETERONYMS: dict[str, tuple[str, str]] = {
    "read": ("read [ri\u02d0d]", "read [r\u025bd]"),
    "lead": ("lead [li\u02d0d]", "lead [l\u025bd]"),
    "live": ("live [l\u026av]", "live [la\u026av]"),
    "wind": ("wind [w\u026and]", "wind [wa\u026and]"),
    "tear": ("tear [t\u026a\u0259r]", "tear [t\u025b\u0259r]"),
    "bass": ("bass [be\u026as]", "bass [b\u00e6s]"),
    "bow": ("bow [bo\u028a]", "bow [ba\u028a]"),
    "row": ("row [ro\u028a]", "row [ra\u028a]"),
    "wound": ("wound [wu\u02d0nd]", "wound [wa\u028and]"),
    "close": ("close [klo\u028az]", "close [klo\u028as]"),
    "present": ("present [\u02c8pr\u025bz\u0259nt]", "present [pr\u026a\u02c8z\u025bnt]"),
    "record": ("record [\u02c8r\u025bk\u0259rd]", "record [r\u026a\u02c8k\u0254\u02d0rd]"),
    "minute": ("minute [\u02c8m\u026an\u026at]", "minute [ma\u026a\u02c8nju\u02d0t]"),
    "invalid": ("invalid [\u026an\u02c8v\u00e6l\u026ad]", "invalid [\u02c8\u026anv\u0259l\u026ad]"),
}

_AMBIGUOUS_ABBREVS: dict[str, tuple[str, str]] = {
    "Sr.": ("Senior", "Sister"),
    "Co.": ("Company", "County"),
    "Ch.": ("Chapter", "Channel"),
    "St.": ("Street", "Saint"),
}

_HETERONYM_RE = re.compile(r"\b(" + "|".join(sorted(HETERONYMS, key=len, reverse=True)) + r")\b", re.IGNORECASE)
_ABBREV_RE = re.compile(r"(?<![\w.])(Sr\.|Co\.|Ch\.|St\.)(?![\w.])")
_ALL_CAPS_RE = re.compile(r"(?<![\w'\u2019-])([A-Z]{2,8})(?![\w-])")
_NUMERIC_HYPHEN_RE = re.compile(r"(?<![\w./$,:\-\u2013])(\d{1,2})[-\u2013](\d{1,2})(?![\w/\-\u2013:]|\.\d)")
_NUMERIC_SLASH_RE = re.compile(r"(?<![\w./$,:\-\u2013])(\d{1,2})/(\d{1,2})(?![\w/\-\u2013:]|\.\d)")
_ROMAN_NUMERAL_RE = re.compile(r"^(?:M{0,3})(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$")

_VOWELS = frozenset("AEIOUY")
_ONSETS = frozenset({
    "BL", "BR", "CH", "CL", "CR", "DR", "DW", "FL", "FR", "GH", "GL", "GR", "KL", "KN", "KR", "PH", "PL", "PR",
    "QU", "SC", "SH", "SK", "SL", "SM", "SN", "SP", "ST", "SW", "TH", "TR", "TW", "WH", "WR", "SCH", "SCR", "SHR",
    "SPL", "SPR", "STR", "THR",
})  # fmt: skip
_CODAS = frozenset({
    "CH", "CK", "CT", "FT", "GH", "LB", "LD", "LF", "LK", "LM", "LP", "LT", "MP", "NCH", "ND", "NG", "NK", "NT",
    "PH", "PT", "RB", "RC", "RD", "RF", "RG", "RK", "RL", "RM", "RN", "RP", "RT", "SH", "SK", "SP", "ST", "TH", "XT",
})  # fmt: skip


@dataclass(frozen=True, slots=True)
class AmbiguousSpan:
    """A single ambiguous span detected in `text`, together with its closed candidate readings."""

    start: int
    end: int
    text: str
    kind: SpanKind
    candidates: tuple[str, ...]
    context: str = ""


@dataclass(frozen=True, slots=True)
class ArbiterDecision:
    """The arbiter's recorded decision for one `AmbiguousSpan`."""

    span: AmbiguousSpan
    chosen_index: int | None
    chosen: str | None
    confidence: float
    abstained: bool
    source: Literal["scorer", "glossary", "abstain"]
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ArbiterResult:
    """Output of `SelectiveSpanArbiter.arbitrate`."""

    text: str
    decisions: tuple[ArbiterDecision, ...]
    pronunciations: Mapping[tuple[int, int], str] = field(default_factory=dict)

    @property
    def applied(self) -> int:
        return sum(1 for d in self.decisions if not d.abstained)

    @property
    def abstained(self) -> int:
        return sum(1 for d in self.decisions if d.abstained)


# Scorer returns either:
# - (candidate_index, confidence) where confidence is in [0.0, 1.0],
# - a Sequence[float] of scores/probabilities (one per candidate; max value is confidence), or
# - None to abstain explicitly.
ScorerOutput = tuple[int, float] | Sequence[float] | None


class SpanScorer(Protocol):
    def __call__(self, span: AmbiguousSpan, text: str) -> ScorerOutput: ...


def _context_window(text: str, start: int, end: int, radius: int = 60) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    return text[lo:hi].strip()


def _is_pronounceable(token: str) -> bool:
    """Conservative pronounceability check for unknown ALL-CAPS tokens."""
    if not token.isalpha() or len(token) < 2:
        return True
    upper = token.upper()
    if not any(ch in _VOWELS for ch in upper):
        return False
    # Check consonant clusters at start, middle, and end.
    clusters = [(m.start(), m.end(), m.group()) for m in re.finditer(r"[^AEIOUY]+", upper)]
    for start, end, cluster in clusters:
        if len(cluster) == 1:
            continue
        if start == 0:
            if cluster not in _ONSETS:
                return False
        elif end == len(upper):
            if cluster not in _CODAS:
                return False
        else:
            if len(cluster) > 3:
                return False
            if len(cluster) == 3 and not (
                cluster[:2] in _CODAS or cluster[1:] in _ONSETS or cluster in _ONSETS or cluster in _CODAS
            ):
                return False
            if len(cluster) == 2 and cluster[0] == cluster[1] and cluster[0] in "JQVWXZ":
                return False
            if len(cluster) == 2 and any(ch in "JQXZ" for ch in cluster):
                return False
    return True


def _hyphen_candidates(a: int, b: int) -> tuple[str, ...]:
    opts: list[str] = [f"{cardinal(a)} to {cardinal(b)}", f"{cardinal(a)} {cardinal(b)}"]
    if a <= 20 and b <= 20:
        opts.append(f"{cardinal(a)} and {cardinal(b)}")
    return tuple(dict.fromkeys(opts))


def _slash_candidates(a: int, b: int) -> tuple[str, ...]:
    if b == 0:
        return ()
    opts: list[str] = []
    if 0 < a < b and b <= 100:
        opts.append(fraction(a, b))
    if valid_date(a, b):
        opts.append(f"{MONTHS[a - 1]} {ordinal(b)}")
    if 0 <= a <= b and b in {4, 5, 10, 20, 100}:
        opts.append(f"{cardinal(a)} out of {cardinal(b)}")
    if len(opts) == 1:
        opts.append(f"{cardinal(a)} over {cardinal(b)}")
    dedup = tuple(dict.fromkeys(opts))
    return dedup if len(dedup) >= 2 else ()


def detect_ambiguous_spans(text: str) -> list[AmbiguousSpan]:
    """Return non-overlapping ambiguous spans in `text`, ordered by start offset."""
    raw: list[AmbiguousSpan] = []

    # 1. Ambiguous abbreviations (Sr., Co., Ch., St.)
    for m in _ABBREV_RE.finditer(text):
        tok = m[1]
        raw.append(
            AmbiguousSpan(
                start=m.start(1),
                end=m.end(1),
                text=tok,
                kind="abbreviation",
                candidates=_AMBIGUOUS_ABBREVS[tok],
                context=_context_window(text, m.start(1), m.end(1)),
            )
        )

    # 2. Ambiguous numeric pairs (M-N and M/N)
    for m in _NUMERIC_HYPHEN_RE.finditer(text):
        a, b = int(m[1]), int(m[2])
        cands = _hyphen_candidates(a, b)
        if len(cands) >= 2:
            raw.append(
                AmbiguousSpan(
                    start=m.start(),
                    end=m.end(),
                    text=m[0],
                    kind="numeric_pair",
                    candidates=cands,
                    context=_context_window(text, m.start(), m.end()),
                )
            )
    for m in _NUMERIC_SLASH_RE.finditer(text):
        a, b = int(m[1]), int(m[2])
        cands = _slash_candidates(a, b)
        if len(cands) >= 2:
            raw.append(
                AmbiguousSpan(
                    start=m.start(),
                    end=m.end(),
                    text=m[0],
                    kind="numeric_pair",
                    candidates=cands,
                    context=_context_window(text, m.start(), m.end()),
                )
            )

    # 3. Unknown ALL-CAPS tokens failing pronounceability (skip shouted prose)
    if not is_shouting(text):
        lex = lexicon()
        for m in _ALL_CAPS_RE.finditer(text):
            tok = m[1]
            if lex.acronym(tok) is not None or is_word(tok):
                continue
            if _ROMAN_NUMERAL_RE.fullmatch(tok):
                continue
            if not _is_pronounceable(tok):
                raw.append(
                    AmbiguousSpan(
                        start=m.start(1),
                        end=m.end(1),
                        text=tok,
                        kind="unknown_acronym",
                        candidates=(spell_letters(tok), tok),
                        context=_context_window(text, m.start(1), m.end(1)),
                    )
                )

    # 4. Heteronyms
    for m in _HETERONYM_RE.finditer(text):
        tok = m[1]
        raw.append(
            AmbiguousSpan(
                start=m.start(1),
                end=m.end(1),
                text=tok,
                kind="heteronym",
                candidates=HETERONYMS[tok.lower()],
                context=_context_window(text, m.start(1), m.end(1)),
            )
        )

    # Keep non-overlapping spans, prioritising earlier kinds and longer spans on exact ties.
    accepted: list[AmbiguousSpan] = []
    for span in raw:
        if all(span.end <= other.start or span.start >= other.end for other in accepted):
            accepted.append(span)
    return sorted(accepted, key=lambda s: s.start)


_INLINE_DEF_RE = re.compile(r"\b((?:[A-Z][a-z]+(?:\s+(?:of|the|and|for|in|on|to)\s+)?){2,6})\s*\(([A-Z]{2,8})\)")


class DocumentGlossary:
    """Document-level glossary propagating resolved acronyms and entities across paragraphs/chunks."""

    def __init__(self, entries: Mapping[str, str] | None = None) -> None:
        self._entries: dict[str, str] = {}
        self._ci_entries: dict[str, str] = {}
        if entries:
            for term, reading in entries.items():
                self.register(term, reading)

    def register(self, term: str, reading: str, *, case_sensitive: bool = True) -> None:
        cleaned = term.strip()
        if not cleaned or not reading.strip():
            raise ValueError("glossary term and reading must be non-empty")
        if case_sensitive:
            self._entries[cleaned] = reading
        else:
            self._ci_entries[cleaned.lower()] = reading

    def lookup(self, term: str) -> str | None:
        if term in self._entries:
            return self._entries[term]
        return self._ci_entries.get(term.lower())

    def resolve(self, term: str, default: str | None = None) -> str | None:
        found = self.lookup(term)
        return found if found is not None else default

    def learn_definitions(self, text: str, *, register_spelled: bool = False) -> dict[str, str]:
        """Find inline acronym definitions like 'World Health Organization (WHO)' in `text`.

        Returns `{acronym: expansion}` for each definition found. When `register_spelled=True`, unknown unpronounceable
        acronyms introduced this way are also registered as spelled letters if not already in the glossary.
        """
        found: dict[str, str] = {}
        for m in _INLINE_DEF_RE.finditer(text):
            expansion = " ".join(m[1].split())
            acronym = m[2]
            found[acronym] = expansion
            if register_spelled and self.lookup(acronym) is None and not _is_pronounceable(acronym):
                self.register(acronym, spell_letters(acronym))
        return found

    def apply(self, text: str) -> str:
        """Apply registered terms across `text` with word-boundary safety (preserving possessives)."""
        if not (self._entries or self._ci_entries):
            return text
        out = text
        if self._entries:
            keys = sorted(self._entries, key=len, reverse=True)
            pat = re.compile(r"(?<![\w-])(" + "|".join(re.escape(k) for k in keys) + r")(?=(?:['\u2019]s)?(?![\w-]))")
            out = pat.sub(lambda m: self._entries[m[1]], out)
        if self._ci_entries:
            keys = sorted(self._ci_entries, key=len, reverse=True)
            pat = re.compile(
                r"(?<![\w-])(" + "|".join(re.escape(k) for k in keys) + r")(?=(?:['\u2019]s)?(?![\w-]))",
                re.IGNORECASE,
            )
            out = pat.sub(lambda m: self._ci_entries[m[1].lower()], out)
        return out

    def merge(self, other: DocumentGlossary) -> None:
        self._entries.update(other._entries)
        self._ci_entries.update(other._ci_entries)

    def as_dict(self) -> dict[str, str]:
        return {**self._ci_entries, **self._entries}

    def __len__(self) -> int:
        return len(self._entries) + len(self._ci_entries)

    def __contains__(self, term: object) -> bool:
        return isinstance(term, str) and self.lookup(term) is not None


class SelectiveSpanArbiter:
    """Constrained-choice Tier-1 span arbiter with confidence threshold `tau` and zero-regression abstain fallback."""

    def __init__(
        self,
        scorer: Callable[[AmbiguousSpan, str], ScorerOutput] | None = None,
        *,
        tau: float = 0.8,
        glossary: DocumentGlossary | None = None,
        kinds: Sequence[SpanKind] | None = None,
    ) -> None:
        if not 0.0 <= tau <= 1.0:
            raise ValueError("tau must be between 0.0 and 1.0")
        self.scorer = scorer
        self.tau = tau
        self.glossary = glossary
        self.kinds: frozenset[SpanKind] | None = frozenset(kinds) if kinds is not None else None

    def _parse_scorer_output(self, span: AmbiguousSpan, raw: ScorerOutput) -> tuple[int, float] | None:
        if raw is None:
            return None
        n = len(span.candidates)
        if (
            isinstance(raw, tuple)
            and len(raw) == 2
            and isinstance(raw[0], int)
            and not isinstance(raw[0], bool)
            and isinstance(raw[1], (int, float))
            and not isinstance(raw[1], bool)
        ):
            idx, conf = raw[0], float(raw[1])
            if 0 <= idx < n and math.isfinite(conf) and 0.0 <= conf <= 1.0:
                return idx, conf
            return None
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == n:
            try:
                scores = [float(v) for v in raw]
            except (TypeError, ValueError):
                return None
            if not scores or any(not math.isfinite(v) for v in scores):
                return None
            best_idx = max(range(n), key=lambda i: scores[i])
            best_conf = scores[best_idx]
            if 0.0 <= best_conf <= 1.0:
                return best_idx, best_conf
            return None
        return None

    def decide(self, span: AmbiguousSpan, text: str) -> ArbiterDecision:
        """Choose one candidate index for `span` or abstain with zero regression."""
        if self.kinds is not None and span.kind not in self.kinds:
            return ArbiterDecision(span, None, None, 0.0, True, "abstain", "kind-filtered")

        if self.glossary is not None and span.kind == "unknown_acronym":
            known = self.glossary.lookup(span.text)
            if known is not None:
                if known in span.candidates:
                    idx = span.candidates.index(known)
                    return ArbiterDecision(span, idx, known, 1.0, False, "glossary", "glossary-hit")
                return ArbiterDecision(span, None, known, 1.0, False, "glossary", "glossary-hit")

        if self.scorer is None or not span.candidates:
            return ArbiterDecision(span, None, None, 0.0, True, "abstain", "no-scorer")

        try:
            raw = self.scorer(span, text)
        except Exception as exc:
            return ArbiterDecision(span, None, None, 0.0, True, "abstain", f"scorer-error:{type(exc).__name__}")

        parsed = self._parse_scorer_output(span, raw)
        if parsed is None:
            return ArbiterDecision(span, None, None, 0.0, True, "abstain", "invalid-or-none")

        idx, conf = parsed
        if conf < self.tau:
            return ArbiterDecision(span, None, None, conf, True, "abstain", "below-tau")

        chosen = span.candidates[idx]
        if self.glossary is not None and span.kind == "unknown_acronym":
            self.glossary.register(span.text, chosen)
        return ArbiterDecision(span, idx, chosen, conf, False, "scorer", "accepted")

    def arbitrate(
        self,
        text: str,
        *,
        spans: Sequence[AmbiguousSpan] | None = None,
        apply_heteronyms: bool = False,
    ) -> ArbiterResult:
        """Detect (or use provided) ambiguous spans, arbitrate each, and rewrite accepted surface spans."""
        detected = list(detect_ambiguous_spans(text) if spans is None else spans)
        decisions: list[ArbiterDecision] = []
        pronunciations: dict[tuple[int, int], str] = {}
        edits: list[tuple[int, int, str]] = []

        for span in detected:
            decision = self.decide(span, text)
            decisions.append(decision)
            if decision.abstained or decision.chosen is None:
                continue
            if span.kind == "heteronym":
                pronunciations[(span.start, span.end)] = decision.chosen
                if apply_heteronyms:
                    edits.append((span.start, span.end, decision.chosen))
            else:
                edits.append((span.start, span.end, decision.chosen))

        if not edits:
            return ArbiterResult(text=text, decisions=tuple(decisions), pronunciations=pronunciations)

        out_parts: list[str] = []
        cursor = 0
        for start, end, replacement in sorted(edits, key=lambda item: item[0]):
            if start < cursor:
                continue
            out_parts.append(text[cursor:start])
            out_parts.append(replacement)
            cursor = end
        out_parts.append(text[cursor:])
        return ArbiterResult(text="".join(out_parts), decisions=tuple(decisions), pronunciations=pronunciations)

    def arbitrate_chunks(
        self,
        chunks: Sequence[str],
        *,
        apply_heteronyms: bool = False,
    ) -> list[ArbiterResult]:
        """Arbitrate multiple paragraphs/chunks in order, sharing glossary resolutions across chunks."""
        if self.glossary is None:
            self.glossary = DocumentGlossary()
        results: list[ArbiterResult] = []
        for chunk in chunks:
            self.glossary.learn_definitions(chunk)
            results.append(self.arbitrate(chunk, apply_heteronyms=apply_heteronyms))
        return results
