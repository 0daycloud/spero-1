"""Text a rule has written is final (2026-11-20): no later pass rewrites it.

The passes run on one text at a time, and beside it a mask that marks every character a rule has written (`masked`).
`Rule.sub` is `re.Pattern.sub` with these changes when it runs on the text being normalised:

- a match that overlaps marked text is left as written, so no rule rewrites what another wrote, in this round or a
  later one; only text no rule has touched is examined again;
- of a changed replacement, the start and end that are the match's own words, kept as written, stay unmarked (in
  "SKU 88213" -> "SKU eight eight two one three" the "SKU " is the source's), and the rule's own words are marked,
  except numerals (digits a rule leaves are for a later rule to read: "2x" -> "2 x") and words it writes for a later
  rule to read (`pending`, and every word of a rule made with `holds=False`:
  the abbreviations' "January", which the dates rule then reads with its day);
- a space keeps the rule's words from running into a word beside them ("dot com" + "slash" is not "comslash") or
  after a "#" or "@" that would make them a tag;
- with `firings()` active, each change is recorded with the rule's name (the abstention measure,
  `scripts/normalise/abstain.py`).

Marked text keeps its characters: patterns' lookarounds and the context helpers read it as any later call on the
output would, so a decision on untouched text is the same whether a rule or the writer wrote its neighbours. Inside a
replacement function `Rule.sub` is plain `re.sub` (it works on a piece of a match, not on the text), and on any other
string than the one being normalised it is plain too.

The mask follows the text through `Rule.sub` only: a pass that builds its text in another way loses the mask for
the rest of the round (a test checks that no pass does).
"""

from __future__ import annotations

import contextvars
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

try:
    from re import _constants as _C  # type: ignore[attr-defined]
    from re import _parser  # type: ignore[attr-defined]
except ImportError:  # Python 3.10
    import sre_constants as _C  # type: ignore[no-redef]
    import sre_parse as _parser  # type: ignore[no-redef]

_REPEAT_OPS = tuple(
    op for op in (_C.MAX_REPEAT, _C.MIN_REPEAT, getattr(_C, "POSSESSIVE_REPEAT", None)) if op is not None
)
_ATOMIC_GROUP = getattr(_C, "ATOMIC_GROUP", None)

__all__ = [
    "PENDING",
    "PENDING_END",
    "Firing",
    "Rule",
    "firings",
    "inside",
    "keep",
    "mask_of",
    "masked",
    "name_rules",
    "named",
    "pending",
    "rx",
]

PENDING = "﷐"
PENDING_END = "﷑"
_PENDING_RUN = re.compile("﷐([^﷐﷑]*)﷑")
_MARKS = re.compile("[﷐﷑]")


class Kept(str):
    """A replacement that is the match itself, kept as written but marked as a rule's (`keep`)."""


def keep(text: str) -> str:
    """A rule's decision to leave its match as written and keep later rules off it ("gr8", "Se7en")."""
    return Kept(text)


def pending(text: str) -> str:
    """Words a rule writes for a later rule to read: not marked. Only for a rule's own words that a later rule is
    meant to read ("Jan." -> "January" for the dates rule)."""
    return f"{PENDING}{text}{PENDING_END}"


def _unmark(text: str) -> str:
    return _MARKS.sub("", text) if PENDING in text or PENDING_END in text else text


@dataclass(frozen=True)
class Firing:
    rule: str
    written: str
    """The text the rule read (its match)."""
    wrote: str
    """What it wrote in its place."""
    own: str
    """The rule's own words: `wrote` without the start and end it kept as written from `written`."""


class State:
    """The text being normalised and its mask (1: a rule wrote this character)."""

    __slots__ = ("mask", "text")

    def __init__(self, text: str, mask: bytearray) -> None:
        self.text = text
        self.mask = mask


_depth: contextvars.ContextVar[int] = contextvars.ContextVar("normalise_depth", default=0)
_state: contextvars.ContextVar[State | None] = contextvars.ContextVar("normalise_state", default=None)
_record: contextvars.ContextVar[list[Firing] | None] = contextvars.ContextVar("normalise_firings", default=None)


class masked:
    """`with masked(text) as state:` makes `text` the text being normalised, with nothing marked; `state.text` is the
    text after the rules that ran in the block, `state.mask` its mask."""

    def __init__(self, text: str) -> None:
        self._initial = State(text, bytearray(len(text)))

    def __enter__(self) -> State:
        self._token = _state.set(self._initial)
        return self._initial

    def __exit__(self, *exc: object) -> None:
        _state.reset(self._token)


def mask_of(text: str) -> bytearray | None:
    """The mask of `text` when it is the text being normalised, else None."""
    state = _state.get()
    return state.mask if state is not None and state.text is text else None


class firings:
    """`with firings() as log:` records every change a rule makes in the block, as `Firing`s."""

    def __enter__(self) -> list[Firing]:
        self._log: list[Firing] = []
        self._token = _record.set(self._log)
        return self._log

    def __exit__(self, *exc: object) -> None:
        _record.reset(self._token)


def note(rule: str, written: str, wrote: str) -> None:
    """Record a change made outside a `Rule` (the emphasis marks taken out before the rules run) under `rule`'s name,
    when firings are being recorded."""
    log = _record.get()
    if log is not None:
        log.append(Firing(rule, written, wrote, wrote))


def _boundary(text: str, i: int) -> bool:
    return i <= 0 or i >= len(text) or not text[i - 1].isalnum() or not text[i].isalnum()


def kept(source: str, wrote: str) -> tuple[int, int]:
    """How many characters at the start and at the end of a replacement are the match's own, kept as written and
    ending at a word boundary in both."""
    n = min(len(source), len(wrote))
    head = 0
    while head < n and source[head] == wrote[head]:
        head += 1
    while head > 0 and not (_boundary(source, head) and _boundary(wrote, head)):
        head -= 1
    tail = 0
    while tail < n - head and source[-1 - tail] == wrote[-1 - tail]:
        tail += 1
    while tail > 0 and not (_boundary(source, len(source) - tail) and _boundary(wrote, len(wrote) - tail)):
        tail -= 1
    return head, tail


def _marks(wrote: str) -> tuple[str, bytearray]:
    """A replacement without its `pending` markers, and which of its characters are the rule's (not pending)."""
    if PENDING not in wrote and PENDING_END not in wrote:
        return wrote, bytearray(b"\x01") * len(wrote)
    text: list[str] = []
    mask = bytearray()
    cursor = 0
    for m in _PENDING_RUN.finditer(wrote):
        held = _unmark(wrote[cursor : m.start()])
        text += [held, m[1]]
        mask += bytearray(b"\x01") * len(held) + bytearray(len(m[1]))
        cursor = m.end()
    tail = _unmark(wrote[cursor:])
    text.append(tail)
    mask += bytearray(b"\x01") * len(tail)
    return "".join(text), mask


_UNMARKED = re.compile(r"\d+(?:[.,]\d+)*|\s+")


def _placed(source: str, wrote: str, before: str, after: str, holds: bool) -> tuple[str, bytearray, str]:
    """(text, mask, the rule's own words) of a replacement as it goes into the text (module docstring)."""
    if isinstance(wrote, Kept):
        return str(wrote), bytearray(b"\x01") * len(wrote), str(wrote)
    plain, mask = _marks(wrote)
    for m in _UNMARKED.finditer(plain):  # digits a rule leaves are for a later rule to read ("2x" -> "2 x"), and its
        for i in range(m.start(), m.end()):  # spaces are spacing, which a later rule may take with its match
            mask[i] = 0
    head, tail = kept(source, plain)
    if holds:
        for i in range(head):
            mask[i] = 0
        for i in range(len(plain) - tail, len(plain)):
            mask[i] = 0
    else:
        mask = bytearray(len(plain))
    own = plain[head : len(plain) - tail]
    if plain and not head and plain[0].isalnum() and (before[-1:].isalnum() or before[-1:] in {"#", "@"}):
        plain, mask = " " + plain, bytearray(1) + mask
    plural = after[:1] == "s" and not after[1:2].isalnum()
    if plain and not tail and plain[-1].isalnum() and after[:1].isalnum() and not plural:
        plain, mask = plain + " ", mask + bytearray(1)
    return plain, mask, own


Repl = str | Callable[[re.Match[str]], str]


def _requirements(items: Any, flags: int) -> tuple[bool, bool, frozenset[str]]:
    """What every match of a parsed pattern needs in the text: a digit (True or False), a letter (True or False) and
    the characters other than letters, digits and spaces it must contain; from the parsed pattern, conservative (an
    unknown construct needs nothing). Lookaheads and lookbehinds count, since they read the text too."""
    digit, letter, chars = False, False, set[str]()
    for op, av in items:
        d, a, c = _requirement(op, av, flags)
        digit = digit or d
        letter = letter or a
        chars |= c
    return digit, letter, frozenset(chars)


def _digit_item(op: Any, av: Any) -> bool:
    if op is _C.LITERAL:
        return chr(av) in "0123456789"
    if op is _C.RANGE:
        return bool(av[0] >= 48 and av[1] <= 57)
    return bool(op is _C.CATEGORY and av is _C.CATEGORY_DIGIT)


def _letter_item(op: Any, av: Any) -> bool:
    """Whether a class item can only match a letter (a case-blind match of one is a letter too)."""
    if op is _C.LITERAL:
        return chr(av).isalpha()
    if op is _C.RANGE:
        return bool((av[0] >= 65 and av[1] <= 90) or (av[0] >= 97 and av[1] <= 122))
    return False


def _requirement(op: Any, av: Any, flags: int) -> tuple[bool, bool, frozenset[str]]:
    none: tuple[bool, bool, frozenset[str]] = (False, False, frozenset())
    if op is _C.LITERAL:
        ch = chr(av)
        if ch.isalnum() or ch.isspace():
            return ch in "0123456789", ch.isalpha(), frozenset()
        return False, False, frozenset({ch})
    if op is _C.IN:
        if not av or any(o is _C.NEGATE for o, _ in av):
            return none
        digit = all(_digit_item(o, a) for o, a in av)
        letter = all(_letter_item(o, a) for o, a in av)
        single = len(av) == 1 and av[0][0] is _C.LITERAL
        ch = chr(av[0][1]) if single else ""
        return digit, letter, frozenset({ch}) if single and not (ch.isalnum() or ch.isspace()) else frozenset()
    if op in _REPEAT_OPS:
        low, _high, sub = av
        return _requirements(sub, flags) if low >= 1 else none
    if op is _C.SUBPATTERN:
        _group, add, remove, sub = av
        return _requirements(sub, (flags | add) & ~remove)
    if _ATOMIC_GROUP is not None and op is _ATOMIC_GROUP:
        return _requirements(av, flags)
    if op is _C.BRANCH:
        alternatives = [_requirements(alt, flags) for alt in av[1]]
        return (
            all(d for d, _, _ in alternatives),
            all(a for _, a, _ in alternatives),
            frozenset.intersection(*(c for _, _, c in alternatives)),
        )
    if op is _C.ASSERT:
        return _requirements(av[1], flags)
    return none


_DIGIT = re.compile(r"\d")
_LETTER = re.compile(r"[^\W\d_]")
_seen: list[Any] = [None, False]
_seen_letter: list[Any] = [None, False]


def _has_digit(string: str) -> bool:
    if _seen[0] is not string:
        _seen[0], _seen[1] = string, _DIGIT.search(string) is not None
    return bool(_seen[1])


def _has_letter(string: str) -> bool:
    if _seen_letter[0] is not string:
        _seen_letter[0], _seen_letter[1] = string, _LETTER.search(string) is not None
    return bool(_seen_letter[1])


class Rule:
    """A compiled pattern whose `sub` never rewrites marked text and marks what it writes (module docstring)."""

    __slots__ = ("_chars", "_digit", "_letter", "_p", "holds", "name")

    def __init__(self, pattern: re.Pattern[str], *, holds: bool = True) -> None:
        self._p = pattern
        self.holds = holds
        self.name = pattern.pattern[:40]
        parsed = _parser.parse(pattern.pattern, pattern.flags)
        self._digit, self._letter, self._chars = _requirements(parsed, parsed.state.flags)
        """A digit, a letter and the characters every match needs: a text without them is not scanned (2026-11-20,
        the same output in less time: most passes find nothing in a round's text of words, and the rules that look for
        words find nothing in a text of digits and signs)."""

    @property
    def pattern(self) -> str:
        return self._p.pattern

    @property
    def flags(self) -> int:
        return self._p.flags

    @property
    def compiled(self) -> re.Pattern[str]:
        return self._p

    def search(self, string: str, pos: int = 0, endpos: int = 2**63 - 1) -> re.Match[str] | None:
        return self._p.search(string, pos, endpos)

    def match(self, string: str, pos: int = 0, endpos: int = 2**63 - 1) -> re.Match[str] | None:
        return self._p.match(string, pos, endpos)

    def fullmatch(self, string: str, pos: int = 0, endpos: int = 2**63 - 1) -> re.Match[str] | None:
        return self._p.fullmatch(string, pos, endpos)

    def finditer(self, string: str, pos: int = 0, endpos: int = 2**63 - 1) -> Iterator[re.Match[str]]:
        return self._p.finditer(string, pos, endpos)

    def findall(self, string: str, pos: int = 0, endpos: int = 2**63 - 1) -> list[Any]:
        return self._p.findall(string, pos, endpos)

    def split(self, string: str, maxsplit: int = 0) -> list[str | Any]:
        return self._p.split(string, maxsplit)

    def sub(self, repl: Repl, string: str, count: int = 0) -> str:
        state = _state.get()
        if _depth.get() or state is None or state.text is not string:
            return self._p.sub(repl, string, count)
        if (
            (self._digit and not _has_digit(string))
            or (self._letter and not _has_letter(string))
            or any(c not in string for c in self._chars)
        ):
            return string  # no match can be found: what a scan finding nothing returns
        if not count:
            return self._sub_all(repl, string, state.mask)

        def edits() -> Iterator[tuple[int, int, str, str]]:
            done = 0
            for m in self._p.finditer(string):
                if callable(repl):
                    token = _depth.set(1)
                    try:
                        wrote = repl(m)
                    finally:
                        _depth.reset(token)
                else:
                    wrote = m.expand(repl)
                yield m.start(), m.end(), m[0], wrote
                done += wrote != m[0]
                if count and done >= count:
                    return

        return self.apply(string, edits())

    def _sub_all(self, repl: Repl, string: str, mask: bytearray) -> str:
        """`sub` with no count, the same output in less time (2026-11-20, a server core's timing): the matches are
        collected in one list with the replacement depth set once, a match over marked text is passed over before its
        replacement is made (`apply` would pass it over after), and one that writes its own text again is left out
        (`apply` leaves it out too); then `apply` places the rest once."""
        marked = 1 in mask
        found: list[tuple[int, int, str, str]] = []
        add = found.append
        if callable(repl):
            token = _depth.set(1)
            try:
                for m in self._p.finditer(string):
                    start, end = m.span()
                    if marked and mask.find(1, start, end) >= 0:
                        continue
                    wrote = repl(m)
                    source = m[0]
                    if wrote != source or isinstance(wrote, Kept):
                        add((start, end, source, wrote))
            finally:
                _depth.reset(token)
        else:
            for m in self._p.finditer(string):
                start, end = m.span()
                if marked and mask.find(1, start, end) >= 0:
                    continue
                wrote = m.expand(repl)
                source = m[0]
                if wrote != source:
                    add((start, end, source, wrote))
        if not found:
            return string
        return self.apply(string, found)

    def apply(self, string: str, edits: Iterator[tuple[int, int, str, str]] | list[tuple[int, int, str, str]]) -> str:
        """Replacements found by other means than this rule's pattern ((start, end, written, wrote), in order, not
        overlapping), placed as `sub` places its own: for a pass that finds its spans itself (`quantities.math`)."""
        state = _state.get()
        if state is None or state.text is not string:
            out_plain: list[str] = []
            cursor = 0
            for start, end, _source, wrote in edits:
                out_plain += [string[cursor:start], _unmark(wrote)]
                cursor = end
            return "".join(out_plain) + string[cursor:]
        mask = state.mask
        marked = 1 in mask
        log = _record.get()
        out: list[str] = []
        new_mask = bytearray()
        pos = 0
        for start, end, source, wrote in edits:
            if (wrote == source and not isinstance(wrote, Kept)) or (marked and mask.find(1, start, end) >= 0):
                continue
            out.append(string[pos:start])
            new_mask += mask[pos:start]
            before = out[-1][-1:] if out[-1] else out[-2][-1:] if len(out) > 1 else string[max(0, start - 1) : start]
            text, piece_mask, own = _placed(source, wrote, before, string[end : end + 2], self.holds)
            out.append(text)
            new_mask += piece_mask
            pos = end
            if log is not None:
                log.append(Firing(self.name, source, _unmark(wrote), own))
        if not out:
            return string
        out.append(string[pos:])
        new_mask += mask[pos:]
        result = "".join(out)
        state.text, state.mask = result, new_mask
        return result


def inside() -> _Inside:
    """`with inside():` runs a replacement function outside `Rule.sub` as `sub` runs one: its own rules plain."""
    return _Inside()


class _Inside:
    def __enter__(self) -> None:
        self._token = _depth.set(1)

    def __exit__(self, *exc: object) -> None:
        _depth.reset(self._token)


def rx(pattern: str, flags: int = 0, *, holds: bool = True) -> Rule:
    """`re.compile` for the passes' patterns: a `Rule`. With `holds=False` its words are all `pending`: for rules
    whose output is written for later rules to read (the abbreviations: "Jan." -> "January" for the dates rule)."""
    return Rule(re.compile(pattern, flags), holds=holds)


def name_rules(module: Any) -> None:
    """Name each `Rule` of a module after its variable ("quantities._VANITY"), for the abstention measure."""
    short = module.__name__.rsplit(".", 1)[-1]
    for key, value in vars(module).items():
        if isinstance(value, Rule):
            value.name = f"{short}.{key}"
        elif isinstance(value, tuple):
            for i, part in enumerate(value):
                rule = part[0] if isinstance(part, tuple) and part else part
                if isinstance(rule, Rule):
                    rule.name = f"{short}.{key}[{i}]"


def named(rule: Rule, name: str) -> Rule:
    """A rule built at run time (from the lexicon), given a name for the abstention measure."""
    rule.name = name
    return rule
