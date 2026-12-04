"""The plain-text front end and the chunker (docs/renderer-design.md §2; docs/renderer-v0.md §2).

**Front end.** v0 sends the bases the text as written, the plain-text path every bake-off base already has: no
normaliser (the hybrid normaliser of decision #18 comes later). Only whitespace changes: runs of spaces and single
line breaks collapse to one space, and a blank line ends a paragraph.

**Chunks.** A text of at most `max_chars` characters (one paragraph) is rendered whole. A longer one is cut at
sentence ends (`spero.render.open_models.base.split_sentences`: abbreviations, initials and lower-case continuations
do not end a sentence), and consecutive sentences are packed into chunks of at most `max_chars`. A sentence longer
than that is cut at clause marks (comma, semicolon, colon, dash) and, failing those, between words. The first chunk of
a multi-chunk text is its first sentence alone, so the first audio is ready sooner (render-ahead streams the rest).
Paragraphs never share a chunk. Each chunk records what follows it (`Boundary`), which sets the pause the joiner puts
after it.

**Clause split (repair).** When every candidate of a chunk is hard-defective even after more seeds, the chunk is split
once: at the sentence end nearest its middle if it holds several sentences, otherwise at the clause mark nearest its
middle. A chunk with neither is not split.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from spero_tts.text.sentences import split_sentences

Boundary = Literal["end", "paragraph", "sentence", "clause", "word"]
"""What follows a chunk: the end of the text, a paragraph break, a sentence end, a clause mark, or a plain word gap
(a sentence with no clause mark, cut between words)."""

DEFAULT_MAX_CHARS = 200
"""The bake-off's chunk size for Spero's own chunking (`configs/bakeoff/plan.json`, `spero_chunking`)."""
SERVED_MAX_CHARS = 600
"""The served path's chunk size (decision #87): a text of up to 600 characters renders whole, so a passage carries no
seam. Rendered in sentence chunks of 200, 80 `dev-long` passages had voiced-level steps of 16 dB or more at the joins
in 21 (a sentence's quiet end against the next one's fresh start; reference TTS and baseline systems show none
on the same prompts); rendered whole, none, with 0 hard defects against 22 and 24 flagged clips against 71."""
SERVED_SPOKEN_BUDGET = 750
"""Expanded character budget for normalised text so written-to-spoken character expansion (e.g. numbers and dates) does
not force needless chunk splits on passages whose raw length fits `SERVED_MAX_CHARS`."""
MIN_BALANCED_CHUNK_CHARS = 120
"""Minimum target length for balanced chunking (`balanced=True`), preventing tiny tail orphans."""
MIN_SPLIT_CHARS = 12
"""Neither side of a repair split may be shorter than this."""

_PARAGRAPH = re.compile(r"\n\s*\n")
_SPACES = re.compile(r"\s+")
_STRONG_CLAUSE_MARK = re.compile("[;:\u2014\u2013]|\\s-\\s")
"""Strong clause breaks (semicolon, colon, em/en dash, spaced hyphen) preferred over comma lists."""
_CLAUSE_MARK = re.compile("[,;:\u2014\u2013]|\\s-\\s")
"""Comma, semicolon, colon, em or en dash, or a spaced hyphen used as a dash."""


@dataclass(frozen=True, slots=True)
class Chunk:
    index: int
    text: str
    boundary: Boundary
    """What follows this chunk."""


@dataclass(frozen=True, slots=True)
class _Piece:
    text: str
    boundary: Boundary


def paragraphs(text: str) -> list[str]:
    """The text's paragraphs (split at blank lines), each with its whitespace collapsed; empty ones dropped."""
    out = []
    for block in _PARAGRAPH.split(text.replace("\r\n", "\n").replace("\r", "\n")):
        cleaned = _SPACES.sub(" ", block).strip()
        if cleaned:
            out.append(cleaned)
    return out


def _clause_ends(text: str, *, strong_only: bool = False) -> list[int]:
    """Offsets just after each clause mark that is followed by a space (a spaced dash includes its spaces).

    With `strong_only=True`, considers only strong clause marks (`;`, `:`, em/en dash, spaced `-`), preferring those
    over comma lists.
    """
    pattern = _STRONG_CLAUSE_MARK if strong_only else _CLAUSE_MARK
    ends = []
    for match in pattern.finditer(text):
        end = match.end()
        if end >= len(text):
            continue
        if match.group().strip() == "-" or text[end].isspace():
            ends.append(end)
    return ends


def _clauses(sentence: str, *, strong_only: bool = False, final_boundary: Boundary = "sentence") -> list[_Piece]:
    """A sentence cut after each clause mark; the last piece carries `final_boundary`."""
    pieces: list[_Piece] = []
    start = 0
    for end in _clause_ends(sentence, strong_only=strong_only):
        piece = sentence[start:end].strip()
        if piece:
            pieces.append(_Piece(piece, "clause"))
            start = end
    tail = sentence[start:].strip()
    if tail:
        pieces.append(_Piece(tail, final_boundary))
    return pieces


def _words(piece: _Piece, max_chars: int) -> list[_Piece]:
    """A piece longer than `max_chars` cut between words; the last part keeps the piece's boundary."""
    parts: list[str] = []
    current = ""
    for word in piece.text.split():
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > max_chars:
            parts.append(current)
            current = word
        else:
            current = candidate
    if current:
        parts.append(current)
    return [_Piece(p, piece.boundary if i == len(parts) - 1 else "word") for i, p in enumerate(parts)]


def _sentence_pieces(sentence: str, max_chars: int) -> list[_Piece]:
    """Split an oversized sentence hierarchically: strong clause marks (`;`, `:`, em/en dash) first, commas only where a
    strong clause still exceeds `max_chars`, and word boundaries last."""
    if len(sentence) <= max_chars:
        return [_Piece(sentence, "sentence")]
    out: list[_Piece] = []
    for strong in _clauses(sentence, strong_only=True, final_boundary="sentence"):
        if len(strong.text) <= max_chars:
            out.append(strong)
            continue
        for clause in _clauses(strong.text, strong_only=False, final_boundary=strong.boundary):
            out.extend(_words(clause, max_chars) if len(clause.text) > max_chars else [clause])
    return out


_BOUNDARY_COST: dict[Boundary, float] = {
    "sentence": 0.0,
    "paragraph": 0.0,
    "end": 0.0,
    "clause": 2_000.0,
    "word": 20_000.0,
}


def _pack_balanced(pieces: list[_Piece], max_chars: int) -> list[_Piece]:
    """Exact DP chunk packing minimizing `(chunk_count, length_variance + orphan_penalty + boundary_penalty)`."""
    n = len(pieces)
    if n <= 1:
        return list(pieces)
    lens = [len(p.text) for p in pieces]
    prefix = [0] * (n + 1)
    for idx, length in enumerate(lens):
        prefix[idx + 1] = prefix[idx] + length

    def span_len(i: int, j: int) -> int:
        return prefix[j] - prefix[i] + (j - i - 1)

    total_len = span_len(0, n)
    if total_len <= max_chars:
        return [_Piece(" ".join(p.text for p in pieces), pieces[-1].boundary)]

    # First pass: minimum chunk count reachable under `max_chars`.
    min_chunks = [n + 1] * (n + 1)
    min_chunks[n] = 0
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, n + 1):
            if j > i + 1 and span_len(i, j) > max_chars:
                break
            cand = 1 + min_chunks[j]
            if cand < min_chunks[i]:
                min_chunks[i] = cand

    target = total_len / max(1, min_chunks[0])

    # Second pass: choose cut points minimizing (chunk_count, cost).
    best_count = [n + 1] * (n + 1)
    best_cost = [float("inf")] * (n + 1)
    next_cut = [-1] * n
    best_count[n] = 0
    best_cost[n] = 0.0

    for i in range(n - 1, -1, -1):
        for j in range(i + 1, n + 1):
            length = span_len(i, j)
            if j > i + 1 and length > max_chars:
                break
            orphan = (
                10.0 * (MIN_BALANCED_CHUNK_CHARS - length) ** 2 + 50_000.0
                if length < MIN_BALANCED_CHUNK_CHARS
                else 0.0
            )
            b_pen = _BOUNDARY_COST[pieces[j - 1].boundary] if j < n else 0.0
            cost = (length - target) ** 2 + orphan + b_pen + best_cost[j]
            count = 1 + best_count[j]
            if count < best_count[i] or (count == best_count[i] and cost < best_cost[i]):
                best_count[i] = count
                best_cost[i] = cost
                next_cut[i] = j

    packed: list[_Piece] = []
    at = 0
    while at < n:
        end = next_cut[at]
        assert end > at
        packed.append(_Piece(" ".join(p.text for p in pieces[at:end]), pieces[end - 1].boundary))
        at = end
    return packed


def _pack(pieces: list[_Piece], max_chars: int, *, balanced: bool = False) -> list[_Piece]:
    if balanced:
        return _pack_balanced(pieces, max_chars)
    packed: list[_Piece] = []
    current: _Piece | None = None
    for piece in pieces:
        if current is None:
            current = piece
            continue
        joined = f"{current.text} {piece.text}"
        if len(joined) > max_chars:
            packed.append(current)
            current = piece
        else:
            current = _Piece(joined, piece.boundary)
    if current is not None:
        packed.append(current)
    return packed


def chunk_text(
    text: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    *,
    first_sentence_alone: bool = True,
    balanced: bool = False,
    spoken_budget: int | None = None,
) -> list[Chunk]:
    """The chunks a text is rendered in, in order (module docstring). A text that fits in one chunk is one chunk.

    With `balanced=True`, consecutive sentences in each paragraph are packed via exact DP to equalize chunk lengths and
    avoid tiny (`<120`-char) tail orphans. With `spoken_budget`, `max(max_chars, spoken_budget)` is used as the packing
    limit so normalisation character expansion does not force needless chunk splits.
    """
    if max_chars < 40:
        raise ValueError("max_chars must be at least 40")
    if spoken_budget is not None and spoken_budget < 40:
        raise ValueError("spoken_budget must be at least 40")
    limit = max(max_chars, spoken_budget) if spoken_budget is not None else max_chars
    paras = paragraphs(text)
    if not paras:
        raise ValueError("the text is empty")
    if len(paras) == 1 and len(paras[0]) <= limit:
        return [Chunk(0, paras[0], "end")]
    pieces: list[_Piece] = []
    for p, para in enumerate(paras):
        para_pieces: list[_Piece] = []
        for sentence in split_sentences(para):
            para_pieces.extend(_sentence_pieces(sentence, limit))
        if p == 0 and first_sentence_alone:
            ends = [i for i, piece in enumerate(para_pieces) if piece.boundary == "sentence"]
            first_end = ends[0] if ends else len(para_pieces) - 1
            packed = _pack(para_pieces[: first_end + 1], limit, balanced=balanced) + _pack(
                para_pieces[first_end + 1 :], limit, balanced=balanced
            )
        else:
            packed = _pack(para_pieces, limit, balanced=balanced)
        if packed:
            last = packed[-1]
            packed[-1] = _Piece(last.text, "end" if p == len(paras) - 1 else "paragraph")
        pieces.extend(packed)
    return [Chunk(i, piece.text, piece.boundary) for i, piece in enumerate(pieces)]


def split_at_clause(text: str) -> tuple[str, str, Boundary] | None:
    """Split a chunk in two for repair: at the sentence end nearest its middle when it holds several sentences, else
    at the strong clause mark (`;`, `:`, em/en dash, spaced `-`) nearest its middle, else at the nearest comma;
    None when it has none or a side would be shorter than `MIN_SPLIT_CHARS`. Returns (first, second, boundary)."""
    text = _SPACES.sub(" ", text).strip()
    middle = len(text) / 2
    sentences = split_sentences(text)

    def pick(options: list[tuple[int, Boundary]]) -> tuple[str, str, Boundary] | None:
        valid = [
            (at, kind)
            for at, kind in options
            if len(text[:at].strip()) >= MIN_SPLIT_CHARS and len(text[at:].strip()) >= MIN_SPLIT_CHARS
        ]
        if not valid:
            return None
        at, kind = min(valid, key=lambda option: (abs(option[0] - middle), option[0]))
        return text[:at].strip(), text[at:].strip(), kind

    if len(sentences) > 1:
        options: list[tuple[int, Boundary]] = []
        cursor = 0
        for sentence in sentences[:-1]:
            cursor = text.index(sentence, cursor) + len(sentence)
            options.append((cursor, "sentence"))
        return pick(options)

    strong = pick([(end, "clause") for end in _clause_ends(text, strong_only=True)])
    if strong is not None:
        return strong
    return pick([(end, "clause") for end in _clause_ends(text, strong_only=False)])
