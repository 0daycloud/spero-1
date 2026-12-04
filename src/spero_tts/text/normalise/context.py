"""Small helpers the rules share: the words around a match, and whether a full stop that a rule consumes also ends
the sentence (so the rule can put it back and prosody still sees the sentence end)."""

from __future__ import annotations

import re

__all__ = [
    "STARTERS",
    "ends_sentence",
    "next_word",
    "previous_word",
    "previous_words",
    "starts_sentence",
]

# fmt: off
STARTERS = frozenset({
    "A", "About", "After", "Again", "All", "Also", "Although", "An", "And", "Another", "Any", "Are", "As", "At",
    "Be", "Because", "Before", "Both", "But", "By", "Call", "Can", "Check", "Could", "Did", "Do", "Does", "Don't",
    "Each", "Either", "Even", "Every", "For", "From", "Get", "Go", "Had", "Has", "Have", "He", "Her", "Here", "Hers",
    "His", "How", "However", "I", "I'd", "I'll", "I'm", "I've", "If", "In", "Is", "It", "It's", "Its", "Just",
    "Last", "Let", "Let's", "Many", "May", "Maybe", "Meanwhile", "Most", "My", "Never", "Next", "No", "Nobody",
    "None", "Nor", "Not", "Note", "Now", "Of", "Often", "Ok", "Okay", "On", "Once", "One", "Only", "Or", "Other", "Our",
    "Please",
    "Plus", "See", "She", "Since", "So", "Some", "Still", "Such", "Than", "Thanks", "That", "That's", "The", "Their",
    "Then", "There", "There's", "These", "They", "This", "Those", "Though", "Thus", "To", "Today", "Tomorrow",
    "Tonight", "Too", "Two", "Until", "Visit", "We", "We'll", "We're", "What", "When", "Where", "Whether", "Which",
    "While", "Who", "Why", "Will", "With", "Without", "Would", "Yes", "Yesterday", "Yet", "You", "You'll", "You're",
    "Your",
})
# fmt: on
"""Capitalised words that usually start a sentence rather than continue a name ("Main St. The ..." vs "St. Louis")."""

# fmt: off
_NOT_A_SENTENCE_START = frozenset({
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "March",
    "April", "May", "June", "July", "August", "September", "October", "November", "December", "Eastern", "Central",
    "Mountain", "Pacific", "Atlantic", "Alaska", "Hawaii", "Standard", "Daylight", "ET", "EST", "EDT", "CT", "CST",
    "CDT", "MT", "MST", "MDT", "PT", "PST", "PDT", "UTC", "GMT", "BST", "CET", "Zulu", "Jan", "Feb", "Mar", "Apr",
    "Jun", "Jul", "Aug", "Sep", "Sept", "Oct", "Nov", "Dec",
})
# fmt: on
"""Capitalised words that commonly follow "a.m." or "etc." inside a sentence."""

_FOLLOWING = re.compile(r"[ \t\ufdd2]+(?:[\"'\u201c\u2018(\[][ \t\ufdd2]*)*([A-Z][\w'\u2019]*)")
_NON_SPACE = re.compile(r"\S")
_BLANKS = re.compile(r"[ \t]*")
_WORDS_BEFORE = re.compile(r"[A-Za-z0-9][\w'\u2019.&-]*")


def ends_sentence(text: str, end: int, *, strong: bool = False) -> bool:
    """Whether a full stop at text[end - 1] (that a rule is about to consume) also ends the sentence.

    True at the end of the text or a line, or before a capitalised word that usually starts a sentence. With
    `strong` (an abbreviation that rarely precedes a name, such as "etc." or "a.m."), any capitalised word counts
    except days, months and time zones, which often follow inside a sentence ("9 a.m. Eastern")."""
    first = _NON_SPACE.search(text, end)
    if first is None:
        return True
    gap = _BLANKS.match(text, end)
    if gap is not None and gap.end() < len(text) and text[gap.end()] == "\n":
        return True
    match = _FOLLOWING.match(text, end)
    if match is None:
        return False
    word = match[1]
    if word in STARTERS:
        return True
    return strong and word not in _NOT_A_SENTENCE_START


_LOWER_WORD_NEXT = re.compile(r"[ \t\ufdd2]+[a-z]")


def starts_sentence(text: str, end: int) -> bool:
    """Whether what follows a full stop at text[end - 1] reads as a new sentence: the end of the text or a line, a
    word that usually starts one, or a capitalised word (no day, month or time zone) that has no full stop of its own
    and is followed by a lower-case word: "Elm St. Mary runs the counter", "Pl. Watch for the van"; not "Cal. Ct. App.
    1982", "Cir. Sept. 4", "Cal. Procedure (3d ed.)", "Oak St. Joe's Pizza" (2026-11-20, the regression corpus)."""
    if ends_sentence(text, end):
        return True
    match = _FOLLOWING.match(text, end)
    if match is None or match[1] in _NOT_A_SENTENCE_START:
        return False
    after = match.end()
    if text[after : after + 1] == ".":
        return False
    return _LOWER_WORD_NEXT.match(text, after) is not None


_BREAK = re.compile(r"(?:[!?;\n]|(?<=[a-z]{3})\.)\s")
"""A sentence or clause break: "!", "?" or ";", or a full stop after a word of four or more letters (so not the
stop of "No." or "Dr.")."""


def previous_words(text: str, start: int, count: int = 3) -> list[str]:
    """Up to `count` words before `start`, nearest last, stopping at a sentence or clause break.

    It looks back over a window that doubles until it holds a break or more than `count` words, so that each call
    costs about the words it returns, not the text before it (2026-11-20, `docs/normalise-rule.md`: a call per match
    over the whole text made long texts of many numbers quadratic). The answer is the same as over the whole text: a
    break is two characters and a word cut by the window's edge is only ever its first, which is not returned."""
    step = 64
    low = start
    while True:
        low = max(0, low - step)
        breaks = list(_BREAK.finditer(text, low, start))
        if breaks:
            return _WORDS_BEFORE.findall(text, breaks[-1].end(), start)[-count:]
        words = _WORDS_BEFORE.findall(text, low, start)
        if low == 0 or len(words) > count:
            return words[-count:]
        step *= 2


def previous_word(text: str, start: int) -> str:
    """The word just before `start` (as written, with any trailing full stop), or "" at a sentence start."""
    words = previous_words(text, start, 1)
    return words[-1] if words else ""


_NEXT = re.compile(r"[\s\ufdd2]*(?:[\"'\u201c\u2018(\[][\s\ufdd2]*)*([A-Za-z0-9][\w'\u2019-]*)")
"""The next word; "\ufdd2" stands where an inline tag stood (`core._ANCHOR`) and is read past."""


def next_word(text: str, end: int) -> str:
    """The word just after `end` (as written), or ""."""
    match = _NEXT.match(text, end)
    return match[1] if match else ""
