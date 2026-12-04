"""The normaliser pipeline: plain written text in, speakable text out (docs/normaliser.md).

The passes run in a fixed order, each a pure function on the whole text. Earlier passes handle the spans whose
reading depends on raw characters that later passes would consume (addresses before the dots in them are read, an
abbreviation before the number it governs, a date before its slash is taken for a fraction), and each pass writes
only words, so a later pass never re-reads its output. Whitespace, paragraph breaks and sentence punctuation are kept;
a full stop that a pass consumes as part of an abbreviation is put back when it also ended the sentence.
"""

from __future__ import annotations

import re
import sys
import threading
import unicodedata
from collections.abc import Callable

from spero_tts.text.normalise import codes, frozen, markup, places, quantities, timeparts, web, words
from spero_tts.text.normalise.context import STARTERS, previous_words
from spero_tts.text.normalise.frozen import rx
from spero_tts.text.normalise.numbers import cardinal, number, ordinal, year

__all__ = ["PASSES", "failures", "normalise", "normalise_strict"]

# --- preparation -----------------------------------------------------------------------------------------------------

_VULGAR = {
    "\u00bd": "1/2",
    "\u2153": "1/3",
    "\u2154": "2/3",
    "\u00bc": "1/4",
    "\u00be": "3/4",
    "\u2155": "1/5",
    "\u2156": "2/5",
    "\u2157": "3/5",
    "\u2158": "4/5",
    "\u2159": "1/6",
    "\u215a": "5/6",
    "\u215b": "1/8",
    "\u215c": "3/8",
    "\u215d": "5/8",
    "\u215e": "7/8",
}
_VULGAR_RE = re.compile("(?:(\\d)\\s?)?([" + "".join(_VULGAR) + "])")
_SPACES = str.maketrans(
    {"\u00a0": " ", "\u202f": " ", "\u2009": " ", "\u2007": " ", "\u2044": "/"}
    | {chr(0x2080 + d): str(d) for d in range(10)}  # subscript digits ("CO\u2082") as digits
)
_DEGREE = re.compile(r"(?<=\d)\s?(?:[\u00ba\u02da]|\[deg\])|(?<=\d)\s?\u00b0\s(?=[FC]\b)")
"""Degree signs as "\u00b0": "\u00ba", "\u02da" and the Government Publishing Office's "[deg]" after a number."""


def _gap_after(match: re.Match[str]) -> str:
    """A space after a vulgar fraction that a digit or another fraction follows ("\u00bd\u00bd" is not "1/21/2")."""
    following = match.string[match.end() : match.end() + 1]
    return " " if following.isdecimal() or following in _VULGAR else ""


_EMPHASIS = (
    re.compile(r"(?<![\w*])\*\*\*(?=[^\s*])([^*\n]{1,300}?)(?<=[^\s*])\*\*\*(?![\w*])"),
    re.compile(r"(?<![\w*])\*\*(?=[^\s*])((?:[^*\n]|\*(?!\*)){1,300}?)(?<=[^\s*])\*\*(?![\w*])"),
    re.compile(r"(?<![\w_])__(?=[^\s_])([^_\n]{1,300}?)(?<=[^\s_])__(?![\w_])"),
    re.compile(r"(?<![\w*])\*(?=[^\s*])([^*\n]{1,300}?)(?<=[^\s*])\*(?![\w*])"),
    re.compile(r"(?<![\w_])_(?=[^\s_])([^_\n]{1,300}?)(?<=[^\s_])_(?![\w_])"),
    re.compile(r"(?<![\w~])~~(?=[^\s~])([^~\n]{1,300}?)(?<=[^\s~])~~(?![\w~])"),
)
"""Markdown's emphasis marks around words and numbers: bold, italics and strikethrough, each a pair on one line with
no space inside its ends ("**2024**", "*Note:*", "__total__", "~~$120~~"). Never "5 * 3", "2*3*4", "snake_case" or a
mask of four ("**** 4421")."""


def strip_emphasis(text: str) -> str:
    """The text without Markdown's emphasis marks, so that they never change how the words they wrap are read: "**2024**
    was a great year" reads as "2024 was a great year" does (the fourth review, 2026-11-20)."""
    if "*" not in text and "_" not in text and "~" not in text:
        return text
    for pattern in _EMPHASIS:
        text = pattern.sub(_unemphasised, text)
    return text


_DUNDERS = frozenset({
    "init", "main", "name", "file", "dict", "class", "doc", "all", "len", "str", "repr", "call", "enter", "exit",
    "getattr", "setattr", "slots", "version", "future", "builtins", "package", "path", "spec", "loader", "module",
    "new", "del", "eq", "hash", "iter", "next", "contains", "getitem", "setitem", "post_init", "qualname",
    "annotations",
})  # fmt: skip
_OPEN_OUTSIDE = frozenset(
    {"", " ", "\t", "\n", "(", "[", "{", '"', "'", "\u201c", "\u2018", "\u2014", "\u2013", "-", "/"}
)
_CLOSE_OUTSIDE = frozenset(
    {"", " ", "\t", "\n", ",", ";", ":", "!", "?", ")", "]", "}", '"', "'", "\u201d", "\u2019", "."}
)
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MASK_JOINERS = re.compile(r"[-.\s\u2013\u2022*]+")
"""What a mask's groups are joined by: "***-***-1234" holds "-" between its marks, never words."""


def _markers_hold(match: re.Match[str]) -> bool:
    """Whether a pair of marks is Markdown's emphasis and not code (the reviewer's fifth pass, ruled by the
    coordinator): whitespace, a line's start or an opening quote or bracket outside the first mark, whitespace, a line's
    end or closing punctuation outside the last; never inside a code span; for underscores never a known dunder
    ("__init__.py", "the __main__ guard") or an identifier touching ".", "(" or "_" ("__name__.split"). In doubt, as
    written."""
    text, start, end = match.string, match.start(), match.end()
    left = text[start - 1] if start else ""
    right = text[end] if end < len(text) else ""
    if left == "`" or right == "`":
        return False
    mark = match[0][: (len(match[0]) - len(match[1])) // 2]
    if "*" in mark and _MASK_JOINERS.fullmatch(match[1]):
        return False  # "***-***-1234": a masked number's marks, never emphasis (the reviewer's deciding pass)
    if "_" not in mark:
        return True
    if left not in _OPEN_OUTSIDE or right not in _CLOSE_OUTSIDE:
        return False
    inside = match[1]
    if mark == "__" and inside in _DUNDERS:
        return False
    after = text[end : end + 2]
    touches = (after[:1] != "" and after[:1] in "(_") or (after[:1] == "." and after[1:2].isalnum())
    return not (_IDENTIFIER.fullmatch(inside) and touches)


def _unemphasised(match: re.Match[str]) -> str:
    if not _markers_hold(match):
        return match[0]
    frozen.note("core.strip_emphasis", match[0], match[1])
    return match[1]


def prepare(text: str) -> str:
    """Entities decoded ("&amp;" as "&"), NFC, no-break spaces as spaces, Markdown's emphasis marks taken out, vulgar
    fractions as "1/2", "º", "[deg]" and "° F" as "°" and "°F"."""
    text = strip_emphasis(unicodedata.normalize("NFC", markup.decode_entities(text)).translate(_SPACES))
    text = _VULGAR_RE.sub(lambda m: (f"{m[1]} " if m[1] else "") + _VULGAR[m[2]] + _gap_after(m), text)
    return _DEGREE.sub(lambda m: " \u00b0" if m[0].startswith(" ") else "\u00b0", text)


# --- the remaining numbers -------------------------------------------------------------------------------------------

_ORDINAL = rx(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:st|nd|rd|th|ST|ND|RD|TH)\b(?:\s+(?:Fl|Flr|fl|flr)\b\.?)?")
_NUMBER = rx(r"(?<![\w.<])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?![\d])")
# fmt: off
_QUANTITY_BEFORE = frozenset({
    "about", "around", "approximately", "roughly", "nearly", "almost", "over", "under", "than", "some", "exactly",
    "only", "just", "total", "additional", "extra", "another", "page", "pages", "number", "numbers", "score",
    "scored", "plus", "minus", "times", "top", "first", "last", "next", "lose", "lost", "gain", "gained",
})
# fmt: on
_NOT_PLURAL = frozenset(
    [
        "was",
        "is",
        "has",
        "as",
        "this",
        "its",
        "his",
        "us",
        "yes",
        "plus",
        "across",
        "less",
        "thus",
        "whereas",
        "bus",
        "gas",
    ]
)
# fmt: off
_YEAR_NOUNS = frozenset({
    "levels", "prices", "figures", "numbers", "rates", "standards", "values", "terms", "models", "elections",
    "olympics", "games", "census", "estimates", "totals", "rankings", "results", "season", "seasons", "budgets",
    "taxes", "earnings", "filings", "returns", "graduates", "editions", "targets", "goals", "forecasts", "data",
    "standings", "playoffs", "winners", "nominees", "honorees", "inductees", "champions", "finals", "midterms",
})
# fmt: on
"""Plural nouns a year often modifies ("1980 levels", "2019 prices"); after these a four-digit number stays a year."""
_COUNT_WORDS = frozenset(["people", "children", "men", "women", "feet", "teeth", "geese", "mice", "data"])
# fmt: off
_PEOPLE = frozenset({
    "students", "employees", "workers", "members", "residents", "voters", "patients", "customers", "users", "fans",
    "players", "athletes", "soldiers", "troops", "volunteers", "participants", "attendees", "passengers", "families",
    "households", "children", "adults", "kids", "teachers", "nurses", "doctors", "drivers", "readers", "viewers",
})
# fmt: on


_SPACED_ORDINAL = rx(r"(?<![\w.,])(\d{1,3}) (st|nd|rd|th)\b(?!\.\w)")


def _spaced_ordinal(match: re.Match[str]) -> str:
    """ "the 3 rd quarter", "finished 1 st": an ordinal written with a space, when its suffix fits its number."""
    value = int(match[1])
    fitting = "th" if 10 <= value % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(value % 10, "th")
    return ordinal(value) if match[2] == fitting else match[0]


def _ordinals(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        words = ordinal(int(match[1].replace(",", "")))
        return words + (" floor" if match[0] != match[0].split()[0] else "")

    text = _SPACED_ORDINAL.sub(_spaced_ordinal, text)
    return _ORDINAL.sub(replace, text)


def _is_count(following: str) -> bool:
    if following in _YEAR_NOUNS:
        return False
    return following in _COUNT_WORDS or (
        following.endswith("s") and following not in _NOT_PLURAL and len(following) > 2
    )


def _numbers(text: str) -> str:
    """Every number left: a year where it reads as one, else a cardinal or decimal (digit strings digit by digit)."""

    def replace(match: re.Match[str]) -> str:
        written = match[1]
        if (
            len(written) == 4
            and written.isdecimal()
            and 1100 <= int(written) <= 2099
            and not _quantity_context(match.string, match.start(), match.end())
        ):
            return year(int(written))
        if len(written) == 4 and written.isdecimal() and 1000 < int(written) < 1100 and _early_year(match):
            return year(int(written))  # "in 1066", "1066 England" (2026-11-20)
        return number(written)

    return _NUMBER.sub(replace, text)


_FOLLOWING_LOWER = re.compile(r"[ -]([a-z]+)")
_AFTER_COMMA = re.compile(r", (when)\b")
_NUMBER_NEXT = re.compile(r" \d")
# fmt: off
_AFTER_A_YEAR = frozenset({
    "when", "and", "or", "to", "the", "a", "an", "was", "were", "is", "are", "had", "has", "have", "of", "in", "on",
    "at", "by", "for", "from", "with", "as", "but", "until", "till", "before", "after", "during", "since", "through",
    "then", "that", "which", "who", "saw", "brought", "marked", "began", "ended", "came", "it", "he", "she", "they",
    "we", "there", "this", "these", "those", "his", "her", "its", "their", "our", "my", "edition", "census",
    "season", "election", "model", "vintage", "act", "war", "treaty", "flood", "fire", "storm", "map", "law",
})
# fmt: on
"""Words that may follow a year ("in 1250 the town", "1666 was"); another word after a number from 1100 to 1899
makes it a count ("1250 square feet", 2026-11-20)."""
_MONTH_WORDS = frozenset(
    {
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    }
)
_OF_THEM = re.compile(r" of (?:them|us|you|those|these|the|our|their|its|whom|which)\b")
# fmt: off
_COUNT_VERBS = frozenset({
    "sold", "sell", "sells", "printed", "prints", "hired", "hires", "employs", "employed", "employ", "seats",
    "seated", "seat", "counted", "counts", "totaled", "totalled", "totals", "registered", "enrolled", "enrolls",
    "tallied", "numbered", "weighs", "weighed", "cost", "costs", "hit", "hits", "reached", "reaches", "topped", "tops",
    "exceeded", "exceeds", "surpassed",
})
_CHANGE_VERBS = frozenset({
    "rose", "rises", "risen", "fell", "falls", "fallen", "climbed", "climbs", "grew", "grows", "grown", "jumped",
    "jumps", "soared", "soars", "slipped", "swelled", "shrank", "dipped", "dips", "sank", "surged",
})
_COUNT_NOUNS = frozenset({
    "crowd", "total", "group", "population", "sample", "team", "staff", "force", "army", "fleet", "batch", "maximum",
    "minimum", "average", "sum", "capacity", "attendance", "audience", "tally", "count", "budget", "record", "herd",
    "flock", "pack", "cohort", "workforce", "membership", "turnout", "headcount", "set", "series", "run",
})
_TIME_NOUNS = frozenset({
    "summer", "spring", "fall", "autumn", "winter", "year", "years", "election", "war", "census", "flood", "fire",
    "campaign", "session", "season", "panic", "treaty", "battle", "revolution", "depression", "recession", "crisis",
    "act", "model", "vintage", "edition", "olympics", "expo", "fair", "festival", "convention", "class", "decade",
    "storm", "hurricane", "earthquake", "riots", "strike", "merger", "plague", "famine", "eruption", "january",
    "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december",
})
_YEAR_VERBS = frozenset({
    "born", "founded", "built", "established", "died", "published", "released", "opened", "closed", "finished",
    "completed", "started", "began", "begun", "ended", "launched", "discovered", "invented", "married", "moved",
    "formed", "incorporated", "crowned", "elected", "wrote", "written", "painted", "composed", "dated", "dates",
    "dating", "erected", "abandoned", "destroyed", "rebuilt", "restored", "retired", "graduated", "emigrated",
})
_YEAR_PREPOSITIONS = frozenset({
    "in", "since", "by", "from", "until", "till", "during", "circa", "ca", "c", "year", "around", "before", "after",
    "between", "through", "early", "late", "mid", "fiscal", "fy", "of",
})
_TAKE_IN = frozenset({
    "took", "take", "takes", "taking", "taken", "brought", "bring", "brings", "bringing", "pulled", "pull", "pulls",
    "pulling", "raked", "rake", "rakes", "raking", "reeled", "reel", "reels", "reeling", "handed", "hand", "hands",
    "handing", "turned", "turn", "turns", "turning", "sent", "send", "sends", "sending", "logged", "log", "logs",
    "logging", "checked", "check", "checks", "checking", "called", "call", "calls", "calling", "let", "lets", "letting",
})  # fmt: skip
"""Verbs whose "in" takes an object ("took in 2012 cats"): a four-digit number with a plural after it is a count."""
_HEDGE_YEAR = frozenset({"around", "circa", "ca", "c", "about"})
"""Words after which a four-digit number is a year unless a count follows or a count's words come before ("around
1503 and kept working", "circa 1350", "About 1850 the town was founded"; "around 1500 people", "the crowd was about
1500" count): the coordinator's sixth-round rulings."""
_YEAR_DETERMINERS = frozenset({
    "the", "a", "an", "this", "that", "these", "those", "his", "her", "its", "their", "our", "my", "your", "whose",
    "each", "every", "last", "next", "of", "from", "for", "since", "in", "by", "during", "until", "till",
})  # fmt: skip
"""Words before a four-digit number and a plural noun that keep it a year ("the 1987 recordings", "their 2019
games"); after any other word a plural noun makes it a count ("She planted 1980 trees", "There were 1999 entries":
the reviewer's fifth pass)."""
_HEDGES = frozenset({"about", "approximately", "roughly", "nearly", "almost", "around", "circa", "ca", "c"})
"""A hedge after a year's preposition keeps the year: "until about 1517", "in roughly 1850"."""
_MEASURE_NOUNS = frozenset({
    "miles", "feet", "meters", "metres", "kilometers", "yards", "inches", "pounds", "kilograms", "grams", "calories",
    "steps", "words", "pages", "units", "items", "copies", "tickets", "votes", "points", "seats", "rooms", "acres",
    "hours", "minutes", "seconds", "days", "dollars", "cars", "homes", "jobs", "runners", "visitors", "guests",
    "followers", "subscribers", "downloads", "views", "likes", "signatures", "applications", "applicants",
})
# fmt: on
"""Words that decide whether a four-digit number from 1100 to 2099 is a count or a year (2026-11-20, precision before
recall: a year unless the words show a count; "sold 1960 jars" and "a crowd of 1500" are counts, "the summer of 1969",
"In 1990 people believed", "With 2022 behind us" and "2023 taxes" years: words such as "with", "had", "made" and
"paid" no longer make a count)."""


_NEXT_WORD = re.compile(r"[ \t]+([A-Za-z][\w'\u2019-]*)")


def _early_year(match: re.Match[str]) -> bool:
    """Whether a number from 1001 to 1099 is a year: after a year's preposition with no counted word after it ("the
    Normans invaded in 1066"), or before a capitalised name ("1066 England"); else a count ("1050 people")."""
    text = match.string
    before = [w.lower().rstrip(",.") for w in previous_words(text, match.start(), 2)]
    following = _NEXT_WORD.match(text, match.end())
    after = following[1] if following else ""
    if after.islower() and (_is_count(after) or after in _MEASURE_NOUNS or after in _PEOPLE or after in _COUNT_WORDS):
        return False
    if before and before[-1] in {"in", "since", "until", "till", "circa", "around", "during", "by", "from", "before",
                                 "after", "year"}:  # fmt: skip
        return after == "" or after not in _NOT_AFTER_EARLY_YEAR
    if any(w in _MONTH_WORDS for w in before):
        return True  # "born 14 October 1066": a date's year (the sixth round)
    return not before and after[:1].isupper() and after not in STARTERS


_NOT_AFTER_EARLY_YEAR = frozenset({"bytes", "pixels", "points", "votes", "rpm"})


def _named_before_of(text: str, start: int) -> bool:
    """Whether the word before "of" (before a number) is a capitalised name inside its sentence: "the Louisiana
    Purchase of 1803", "the Meiji Restoration of 1868"; not a sentence's first word ("Total of 1500")."""
    words = previous_words(text, start, 3)
    if len(words) < 2 or not words[-2][:1].isupper() or not words[-2].isalpha():
        return False
    return len(words) == 3 and not words[0].endswith((".", "!", "?"))


def _quantity_context(text: str, start: int, end: int) -> bool:
    """Whether a four-digit number from 1100 to 2099 is a count rather than a year, by the words around it."""
    value = int(text[start:end])
    before = [w.lower().rstrip(",.") for w in previous_words(text, start, 4)]
    prev = before[-1] if before else ""
    following_match = _FOLLOWING_LOWER.match(text, end) or _AFTER_COMMA.match(text, end)
    following = following_match[1] if following_match else ""
    modern = 1900 <= value <= 2039
    if any(w in _YEAR_VERBS for w in before[-3:]) or following in _YEAR_NOUNS or following == "when":
        return False  # "was finished around 1250", "dropped to 1990 levels", "back to 1812, when"
    counted = following in _COUNT_WORDS or following in _MEASURE_NOUNS or following in _PEOPLE
    plural_after = bool(following) and _is_count(following)
    if any(w in _MONTH_WORDS for w in before[-3:]):
        return counted  # "January 1, 1978,", "on 14 October 1966": a date's year, even after "first" (sixth round)
    counting = any(w in _COUNT_VERBS or w in _COUNT_NOUNS for w in before[-3:])
    if prev in _HEDGE_YEAR and not counting and not _OF_THEM.match(text, end):
        return counted or plural_after  # "around 1279, the empire", "circa 1350": a year unless a count follows
    if (
        prev in _HEDGES
        and len(before) >= 2
        and before[-2] in _YEAR_PREPOSITIONS
        and not counting
        and not _OF_THEM.match(text, end)
    ):
        return counted or plural_after  # "until about 1517", "since roughly 1990": a year (the sixth round)
    if prev == "to" and len(before) >= 2 and before[-2] in {"back", "date", "dates", "dated", "dating"}:
        return False  # "records go back to 1812"
    if prev == "in" and len(before) >= 2 and before[-2] in _TAKE_IN and plural_after and following not in _YEAR_NOUNS:
        return True  # "The shelter took in 2012 cats": "took in" counts what it takes (the reviewer's deciding pass)
    if prev in _COUNT_VERBS or prev in _QUANTITY_BEFORE:
        return True  # "sold 1960 jars", "about 1500"
    if prev == "to" and len(before) >= 2 and before[-2] in _CHANGE_VERBS:
        return True  # "rose to 2040"
    if prev == "of" and len(before) >= 2 and before[-2] in _COUNT_NOUNS:
        return True  # "a crowd of 1500"
    if _OF_THEM.match(text, end):
        return True  # "1100 of them"
    named = prev == "of" and len(before) >= 2 and before[-2] not in _COUNT_NOUNS and _named_before_of(text, start)
    year_word = prev in _YEAR_PREPOSITIONS and (
        prev != "of" or (len(before) >= 2 and before[-2] in _TIME_NOUNS) or named
    )  # "the Meiji Restoration of 1868 returned power": a named event's year (the fifth round, 2026-11-20)
    if year_word or any(w in _MONTH_WORDS for w in before[-3:]):
        if following in _MEASURE_NOUNS or following in _PEOPLE:
            return True  # "in 1950 seats", "in 2000 students"
        return not modern and (counted or (bool(following) and _is_count(following)))  # "in 1500 cases" counts
    if counted:
        return True  # "1850 feet", "2015 miles", "2024 runners"
    if _NUMBER_NEXT.match(text, end) and not modern:
        return True  # "1250 3400 5600 ft": a list of numbers ("1999 2000 2001" stay years)
    # a plural noun after a four-digit number makes it a count ("1500 crates", "2000 calories"), unless the number is
    # a recent year that is not round ("Q3 2025 earnings", "1987 recordings")
    quarter = re.search(r"\d", prev) is not None or (len(before) >= 2 and before[-2] in {"q", "h", "fy"})  # "Q4"
    if plural_after and following not in _YEAR_NOUNS and prev not in _YEAR_DETERMINERS and not quarter:
        return True  # "She planted 1980 trees", "The museum holds 2010 paintings" (the sixth round)
    likely_year = modern and value % 50 != 0
    if not modern and following and following not in _AFTER_A_YEAR:
        return True  # "1250 square feet", "1320 new titles": a word after it that a year does not take
    return bool(following) and _is_count(following) and not likely_year


_LEFTOVER_DIGITS = rx(r"(?<!<)\d+|(?<=<)\d{2,}|(?<=<)\d(?=[\w.,])")
"""Digits still glued to something; "<3" alone is a heart, left as written."""


def _leftovers(text: str) -> str:
    """Digits still glued to something the rules did not recognise: read them as numbers."""
    return _LEFTOVER_DIGITS.sub(lambda m: f" {number(m[0]) if len(m[0]) < 7 else cardinal(int(m[0]))} ", text)


# --- tidy ------------------------------------------------------------------------------------------------------------

_MULTISPACE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT = re.compile(r"[ \t]+(?=[,.;:!?)\]}\u201d\u2019](?:\s|$))")
_SPACE_AFTER_OPEN = re.compile(r"(?<=[(\[{\u201c])[ \t]+")
_DOUBLE_COMMA = re.compile(r",(\s*,)+")


_NUMBER_WORDS = (
    "zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    "seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|first|second|"
    "third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|minus|plus|half|number|hashtag|oh"
)
_STOP_BEFORE = (
    r"(?<=[!?\u2026][\"'\u201d\u2019)\]]\s)|(?<=[!?\u2026]\s)|(?<=[a-z]{3}\.\s)|(?<=[a-z]{3}\.[\"'\u201d\u2019)\]]\s)|"
    r"(?<=[A-Z]{4}\.\s)"
)
"""A stop that ends a sentence: "!", "?", "…", or a full stop after a word's last three lower-case letters, so not the
stop of "Dr.", "Gen." or "U.S." (2026-11-20: "Dr. 5 times" had become "Dr. Five times", which a later call read as
"Doctor Five")."""
_SENTENCE_START_NUMBER = re.compile(r"(?:^\ufdd2*|" + _STOP_BEFORE + r"|(?<=\n))(?:" + _NUMBER_WORDS + r")\b")
_INNER_SENTENCE_START_NUMBER = re.compile(r"(?:" + _STOP_BEFORE + r"|(?<=\n))(?:" + _NUMBER_WORDS + r")\b")
"""The same, for a piece of text that follows markup inside a sentence ("for <b>4</b>"): its first word is not a
sentence start."""


def _capitalise_sentence_starts(text: str, *, at_start: bool = True) -> str:
    """A sentence that started with digits starts with a capital once they are words ("150,000 people" -> "One hundred
    fifty thousand people"), so the sentence splitter and the base still see a sentence start."""
    pattern = _SENTENCE_START_NUMBER if at_start else _INNER_SENTENCE_START_NUMBER

    def up(m: re.Match[str]) -> str:
        lead = len(m[0]) - len(m[0].lstrip(_ANCHOR))  # after an inline tag at the start ("<b>3</b> cats")
        return m[0][:lead] + m[0][lead : lead + 1].upper() + m[0][lead + 1 :]

    return pattern.sub(up, text)


_LINE_END_SPACE = re.compile(r"[ \t]+(?=\n)")


def _near_mask(pattern: re.Pattern[str], repl: str, text: str, mask: bytearray) -> tuple[str, bytearray]:
    """`pattern.sub(repl, text)` only where a match is a rule's or touches a rule's words: the writer's own spacing is
    kept as written (2026-11-20: "min ." became "min." and a later call read it as "minimum")."""
    out: list[str] = []
    new_mask = bytearray()
    pos = 0
    for m in pattern.finditer(text):
        start, end = m.span()
        if mask.find(1, max(0, start - 1), min(len(text), end + 1)) < 0:
            continue
        written = m.expand(repl)
        out.append(text[pos:start])
        new_mask += mask[pos:start]
        out.append(written)
        new_mask += bytearray(b"\x01") * len(written)
        pos = end
    if not out:
        return text, mask
    out.append(text[pos:])
    new_mask += mask[pos:]
    return "".join(out), new_mask


def tidy(text: str, original: str, *, at_start: bool = True, mask: bytearray | None = None) -> str:
    """Collapse the spaces the rules introduced, without touching line breaks, the original's edges or (given the
    mask of what rules wrote) the writer's own spacing."""
    mask = mask if mask is not None and len(mask) == len(text) else bytearray(b"\x01") * len(text)
    for pattern, repl in (
        (_MULTISPACE, " "),
        (_SPACE_BEFORE_PUNCT, ""),
        (_SPACE_AFTER_OPEN, ""),
        (_DOUBLE_COMMA, ","),
        (_LINE_END_SPACE, ""),
    ):
        text, mask = _near_mask(pattern, repl, text, mask)
    text = _capitalise_sentence_starts(text, at_start=at_start)
    if text and text[-1] in " \t" and mask[-1:] == b"\x01":
        text = text.rstrip(" \t")
    lead = original[: len(original) - len(original.lstrip())]
    trail = original[len(original.rstrip()) :]
    # the original's edges replace the output's: an edge line break was doubled before (2026-11-20)
    return lead + text.strip() + trail if text.strip() else text


# --- the pipeline ----------------------------------------------------------------------------------------------------

Pass = Callable[[str], str]

PASSES: tuple[tuple[str, Pass], ...] = (
    ("brand_names", codes.brand_names),
    ("phrases", words.phrases),
    ("keys", words.keys),
    ("emails", web.emails),
    ("urls", web.urls),
    ("files", web.files),
    ("handles", web.handles_and_hashtags),
    ("verses", timeparts.verses),
    ("places", places.places),
    ("abbreviations", words.abbreviations),
    ("phones", quantities.phones),
    ("cued_codes", codes.cued_codes),
    ("dotted_dates", timeparts.dotted_dates),
    ("ip_addresses", codes.ip_addresses),
    ("versions", codes.versions),
    ("stations_and_ratings", quantities.stations_and_ratings),
    ("dates", timeparts.dates),
    ("times", timeparts.times),
    ("comparisons", quantities.comparisons),
    ("money", quantities.money),
    ("percentages", quantities.percentages),
    ("rooms", quantities.rooms),
    ("prescriptions", quantities.prescriptions),
    ("nominal_numbers", codes.nominal_numbers),
    ("fractions", quantities.fractions),
    ("units", quantities.units),
    ("math", quantities.math),
    ("digit_groups", quantities.digit_groups),
    ("ranges", quantities.ranges),
    ("decades", timeparts.decades),
    ("ordinals", _ordinals),
    ("alphanumerics", codes.alphanumerics),
    ("chemical_words", codes.chemical_words),
    ("roman_numerals", words.roman_numerals),
    ("signs", quantities.signs),
    ("numbers", _numbers),
    ("leftovers", _leftovers),
    ("acronyms", words.acronyms),
    ("symbols", words.symbols),
)
"""The passes in order (module docstring); `normalise(trace=...)` reports what each one changed."""


for _module in (codes, places, quantities, timeparts, web, words, sys.modules[__name__]):
    frozen.name_rules(_module)

_failures = 0
_failures_lock = threading.Lock()


def failures() -> int:
    """How many calls of `normalise` in this process met an internal error and returned their input unchanged."""
    return _failures


def normalise(text: str, *, respell: bool = False, trace: list[tuple[str, str]] | None = None) -> str:
    """Speakable US English for `text`: numbers, dates, times, money, units, codes, addresses, abbreviations and
    symbols written out as words where the text shows what they are (docs/normaliser.md). Deterministic, no network,
    no model.

    `respell` also applies the lexicon's term respellings ("LaTeX" -> "Lay-tek"; off by default, see
    `spero.text.normalise.lexicon`). `trace`, when given, receives (pass name, text after it) for every pass that
    changed the text. Markup (SSML, HTML and XML tags, Markdown code and heading markers: `markup`) is kept byte for
    byte and the text between it is normalised piece by piece. Text a rule has written is final (`frozen`): no later
    pass reads it.

    It never raises: an internal error returns `text` unchanged and is counted (`failures`), since a normaliser in
    front of every request must not turn one into a failure (2026-11-20). `normalise_strict` raises instead."""
    global _failures
    try:
        return normalise_strict(text, respell=respell, trace=trace)
    except Exception:
        with _failures_lock:
            _failures += 1
        return text


def normalise_strict(text: str, *, respell: bool = False, trace: list[tuple[str, str]] | None = None) -> str:
    """`normalise`, but an internal error raises (for tests and the benchmark's error count)."""
    return _normalise_round(text, respell=respell, trace=trace)


_CURRENCY_AT_END = re.compile(r"[$\u20ac\u00a3\u00a5]$")


def _currency_across_markup(pieces: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    """A currency sign before a tag and the amount after it ("$<b>5</b>"): the sign moves to its amount, so the amount
    is read with its currency inside the tag ("<b>five dollars</b>", 2026-11-20; it was "dollar<b>five</b>")."""
    out = list(pieces)
    for i in range(len(out) - 2):
        (piece, is_markup), (_, middle), (after, after_markup) = out[i], out[i + 1], out[i + 2]
        if not is_markup and middle and not after_markup and _CURRENCY_AT_END.search(piece) and after[:1].isdecimal():
            out[i] = (piece[:-1], False)
            out[i + 2] = (piece[-1] + after, False)
    return out


_INLINE_TAG = re.compile(
    r"</?(?:b|i|em|strong|u|mark|small|big|span|emphasis|prosody|font|a|cite|ins)(?:\s[^<>]*)?>", re.IGNORECASE
)
"""Inline tags that change how text looks or sounds, not what it says: the words on both sides are one text for the
rules' context ("<b>US</b> officials", "just ask <b>US</b>."; 2026-11-20). Other markup (a break, a paragraph, code,
an interpreted element) still separates the text into pieces."""
_TOKEN = re.compile(r"\w+(?:['\u2019.]\w+)*")


_ANCHOR = "\ufdd2"
"""Where an inline tag stood in the text the rules read: a character no rule may rewrite or match across (the mask),
which the context helpers read past (`context`), so a tag never moves and the words on both sides are context."""


def _through_inline_tags(
    run: list[tuple[str, bool]], *, respell: bool, trace: list[tuple[str, str]] | None, at_start: bool
) -> str | None:
    """A run of text and inline tags normalised as one text, each tag kept where it stood; None where a tag stands
    inside a word ("un<b>believ</b>able"), so the run is read piece by piece instead."""
    plain = ""
    tags: list[list[str]] = []  # [the tag, whitespace that follows it]
    for piece, is_markup in run:
        if is_markup:
            plain += _ANCHOR
            tags.append([piece, ""])
            continue
        if _ANCHOR in piece:
            return None
        if tags and plain.endswith(_ANCHOR) and plain[-2:-1].isspace() and piece[:1].isspace():
            lead = piece[: len(piece) - len(piece.lstrip())]
            tags[-1][1] += lead  # "Ft. </b> q6h": one space for the rules, the other kept after the tag
            piece = piece[len(lead) :]
        plain += piece
    for m in re.finditer(_ANCHOR + "+", plain):
        if m.start() > 0 and m.end() < len(plain) and plain[m.start() - 1].isalnum() and plain[m.end()].isalnum():
            return None  # "un<b>believ</b>able"
    out = _normalise(plain, respell=respell, trace=trace, at_start=at_start, anchors=True)
    parts = out.split(_ANCHOR)
    if len(parts) != len(tags) + 1:
        return None
    return parts[0] + "".join(tag + after + part for (tag, after), part in zip(tags, parts[1:], strict=True))


def _normalise_round(text: str, *, respell: bool, trace: list[tuple[str, str]] | None) -> str:
    pieces = markup.split(text)
    if len(pieces) == 1:
        return _normalise(text, respell=respell, trace=trace, at_start=True)
    pieces = _currency_across_markup(pieces)
    out: list[str] = []
    last = ""  # the last visible character before the piece: a sentence starts after a stop
    i = 0
    while i < len(pieces):
        piece, is_markup = pieces[i]
        if is_markup and not _INLINE_TAG.fullmatch(piece):
            out.append(piece)
            i += 1
            continue
        j = i
        while j < len(pieces) and (not pieces[j][1] or _INLINE_TAG.fullmatch(pieces[j][0])):
            j += 1
        run = pieces[i:j]
        i = j
        at_start = not last or last in ".!?\u2026:"
        visible = "".join(p for p, m in run if not m)
        if not visible.strip():
            out.append("".join(p for p, _ in run))
            continue
        joined = None
        if any(m for _, m in run) and len([p for p, m in run if not m and p.strip()]) > 0:
            joined = _through_inline_tags(run, respell=respell, trace=trace, at_start=at_start)
        if joined is None:
            for p, m in run:
                if m or not p.strip():
                    out.append(p)
                else:
                    out.append(_normalise(p, respell=respell, trace=trace, at_start=at_start))
                    at_start = p.rstrip()[-1] in ".!?\u2026:"
        else:
            out.append(joined)
        last = visible.rstrip()[-1]
    return "".join(out)


_ROUNDS = 4
"""Rounds of the passes, while one changes something: a later round reads only text no rule has written, where the
rules written around it change what it is (in "Corp.1000" the abbreviation is read once the number is words)."""
lost: list[str] = []
"""Passes that changed the text without `Rule.sub`, losing the mask (a test keeps it empty)."""


def _normalise(
    text: str, *, respell: bool, trace: list[tuple[str, str]] | None, at_start: bool, anchors: bool = False
) -> str:
    with frozen.masked(prepare(text)) as state:
        if anchors:
            for i, c in enumerate(state.text):
                if c == _ANCHOR:
                    state.mask[i] = 1
        if respell:
            words.respell_terms(state.text)
        for round_ in range(_ROUNDS):
            start = state.text
            for name, step in PASSES:
                before = state.text
                changed = step(before)
                if changed is not state.text:
                    if changed == state.text:
                        state.text = changed  # the same text built anew: the mask still fits
                    else:
                        lost.append(name)
                        state.text, state.mask = changed, bytearray(len(changed))
                if trace is not None and changed != before:
                    trace.append((name if not round_ else f"{name} (round {round_ + 1})", changed))
            if state.text == start:
                break
        out, mask = state.text, state.mask
    return out if out == text else tidy(out, text, at_start=at_start, mask=mask)
