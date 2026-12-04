"""Sentence splitter for US English TTS chunking."""

from __future__ import annotations

import re
from collections.abc import Sequence

__all__ = ["split_sentences"]

_CLOSERS = "\"')]}\u201d\u2019\u00bb"
_OPENERS = "\"'([{\u201c\u2018\u00ab"
_ABBREVIATIONS = frozenset(
    [
        "mr",
        "mrs",
        "ms",
        "dr",
        "st",
        "jr",
        "sr",
        "vs",
        "etc",
        "no",
        "inc",
        "ltd",
        "co",
        "mt",
        "prof",
        "gen",
        "col",
        "lt",
        "sgt",
        "capt",
        "fig",
        "approx",
        "dept",
        "est",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    ]
)
_INITIALISM = re.compile(r"(?:[a-z]\.)+[a-z]")  # "a.m", "u.s", "e.g" once the final period is stripped
_CLAUSE = re.compile(r"(?<=[,;:\u2014\u2013])\s+")
_INITIAL_NON_SURNAMES = frozenset({
    "A", "About", "After", "Again", "Agency", "All", "Also", "Although", "An", "And", "Another", "Any", "Anyone",
    "Anything", "Are", "As", "At", "Be", "Because", "Before", "Both", "But", "By", "Call", "Can", "Check", "Could",
    "Did", "Do", "Does", "Don't", "Each", "Either", "Even", "Every", "Everybody", "Everyone", "Everything", "Few",
    "Finally", "For", "From", "Get", "Given", "Go", "Had", "Has", "Have", "He", "He's", "Her", "Here", "His", "How",
    "However", "I", "I'd", "I'll", "I'm", "I've", "If", "In", "Instead", "Is", "It", "It's", "Its", "Just", "Last",
    "Let", "Let's", "Many", "May", "Maybe", "Meanwhile", "Might", "More", "Most", "Must", "My", "Neither", "Never",
    "Next", "No", "Nobody", "None", "Nor", "Not", "Nothing", "Now", "Of", "Often", "On", "Once", "One", "Only", "Or",
    "Other", "Otherwise", "Our", "Please", "Plus", "See", "She", "She's", "Should", "Since", "So", "Some", "Somebody",
    "Someone", "Something", "Still", "Such", "Than", "Thanks", "That", "That's", "The", "Their", "Then", "There",
    "There's", "These", "They", "They're", "This", "Those", "Though", "Three", "Thus", "To", "Today", "Tomorrow",
    "Tonight", "Too", "Two", "Unless", "Until", "We", "We'll", "We're", "Were", "What", "When", "Where", "Whether",
    "Which", "While", "Who", "Whom", "Whose", "Why", "Will", "With", "Without", "Would", "Yes", "Yesterday", "Yet",
    "You", "You'd", "You'll", "You're", "You've", "Your",
})  # fmt: skip
_INITIAL_LABEL_WORDS = frozenset({
    "annex", "appendix", "block", "building", "category", "channel", "class", "exhibit", "figure", "form", "gate",
    "grade", "group", "hepatitis", "highway", "influenza", "level", "line", "model", "option", "part", "phase", "pier",
    "plan", "room", "route", "row", "schedule", "section", "series", "stage", "studio", "table", "terminal", "tier",
    "track", "type", "unit", "vitamin", "ward", "zone",
})  # fmt: skip
_INITIAL_PRE_CONTEXT = frozenset({
    "and", "as", "asked", "at", "author", "by", "called", "for", "from", "in", "like", "met", "named", "near", "of",
    "on", "or", "read", "said", "saw", "signed", "than", "thanked", "to", "told", "with", "wrote",
})  # fmt: skip


def _is_personal_initial(tokens: Sequence[str], i: int) -> bool:
    """Whether a single-letter dotted token at `tokens[i]` is a person's initial ("John F. Kennedy", "J. R. Tolkien",
    "F. Scott Fitzgerald") rather than a sentence-ending single letter ("U P C. Before", "four K. You", "part H. I",
    "vitamin C. Adults")."""
    bare = tokens[i].rstrip(_CLOSERS)
    if len(bare) != 2 or not bare[0].isalpha() or bare[1] != ".":
        return False
    following = tokens[i + 1].lstrip(_OPENERS)
    if bare[0].islower():
        return following[:1].isdigit()  # keep "c. 1900" together; split "option a. Next"
    if not following[:1].isupper():
        return False
    f_bare = following.rstrip(_CLOSERS)
    if len(f_bare) == 2 and f_bare[0].isupper() and f_bare[1] == ".":
        return True  # chained initials: "J. R. Tolkien", "C. S. Lewis"
    f_word = following.rstrip(".,;:!?" + _CLOSERS)
    if f_word in _INITIAL_NON_SURNAMES or f_word.isupper():
        return False
    if i == 0:
        return len(f_word) >= 2 and f_word[1:].islower()
    prev = tokens[i - 1]
    prev_bare = prev.rstrip(_CLOSERS)
    if prev_bare.endswith((",", ";", ":")):
        return False  # "four, C. She"
    prev_clean = prev.strip(_OPENERS + _CLOSERS + ".,;:!?")
    # Undotted single letter before it is a normalised spelled initialism ("U P C.", "ten P M.", "T L S.", "U S.").
    if len(prev_clean) == 1 and prev_clean.isalpha() and not prev_bare.endswith("."):
        return False
    # Dotted single capital before it is a chained initial ("J. R. Tolkien").
    if len(prev_bare) == 2 and prev_bare[0].isupper() and prev_bare[1] == ".":
        return True
    # Previous token ended a sentence -> leading initial of a new sentence ("... arrived. F. Scott Fitzgerald ...").
    if prev_bare.endswith((".", "!", "?", "\u2026")) and prev_clean.lower() not in _ABBREVIATIONS:
        return len(f_word) >= 2 and f_word[1:].islower()
    # Preceded by a capitalised given name or title ("John F. Kennedy", "Dwight D. Eisenhower", "Dr. J. Smith").
    if prev_clean and prev_clean[0].isupper() and prev_clean.lower() not in _INITIAL_LABEL_WORDS:
        return True
    # Preceded by a preposition/verb introducing a person ("written by F. Scott Fitzgerald").
    if prev_clean.lower() in _INITIAL_PRE_CONTEXT:
        return len(f_word) >= 2 and f_word[1:].islower()
    return False


def split_sentences(text: str) -> list[str]:
    """Sentences, split after . ! ? or an ellipsis when the next word starts in upper case or a digit, but not after
    an abbreviation ("Dr.", "a.m.", "U.S.") or a personal initial ("John F. Kennedy"). Normalised trailing single
    capitals ("U P C. Before", "four K. You", "part H. I") still split cleanly. Whitespace collapses to spaces."""
    tokens = text.split()
    sentences: list[str] = []
    current: list[str] = []
    for i, token in enumerate(tokens):
        current.append(token)
        bare = token.rstrip(_CLOSERS)
        if i + 1 == len(tokens) or not bare.endswith((".", "!", "?", "\u2026")):
            continue
        word = bare.rstrip(".!?\u2026").lower()
        following = tokens[i + 1].lstrip(_OPENERS)
        if (
            bare.endswith(".")
            and not bare.endswith("..")
            and (word in _ABBREVIATIONS or _is_personal_initial(tokens, i) or _INITIALISM.fullmatch(word))
        ):
            continue
        if following[:1].islower():
            continue
        sentences.append(" ".join(current))
        current = []
    if current:
        sentences.append(" ".join(current))
    return sentences
