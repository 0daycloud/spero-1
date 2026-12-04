"""Dates, clock times, durations, decades and short years.

US conventions (docs/normaliser.md §2):
- dates are month first: "Oct. 10, 2026" and "10/10/2026" are "October tenth, twenty twenty-six"; a numeric date
  whose first part cannot be a month ("25/12/2026") is read day first, "the twenty-fifth of December";
- "10 October" is "the tenth of October";
- clock times are read in pairs: "2:17 a.m." is "two seventeen A M", "7:05" "seven oh five", "10:00" "ten o'clock";
  24-hour times stay 24-hour ("16:30" is "sixteen thirty"), except the hour after midnight ("00:15" is "twelve
  fifteen A M");
- "23:59:60" is "twenty-three fifty-nine and sixty seconds"; after "in", "finished", "time of" and similar words,
  "2:05:33" is a duration, "two hours, five minutes and thirty-three seconds".
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import cache

from spero_tts.text.normalise.context import ends_sentence, next_word, previous_word, previous_words
from spero_tts.text.normalise.frozen import rx
from spero_tts.text.normalise.numbers import cardinal, decade, decimal, ordinal, two_digit_tail, year

_WORD_AFTER = rx(r"\s+([A-Za-z]+)")

__all__ = [
    "DATE_CUES", "dates", "decades", "dotted_dates", "month_name", "numeric_date", "times", "valid_date", "verses",
]  # fmt: skip

MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_SHORT = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "Jun": 6, "Jul": 7, "Aug": 8, "Sep": 9, "Sept": 9, "Oct": 10}
_SHORT |= {"Nov": 11, "Dec": 12}
_SHORT_NAMES = ("Sept", "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_MONTH = (
    r"(?P<month>"
    + "|".join(MONTHS)
    + "|"
    + "|".join(_SHORT_NAMES)
    + "|"
    + "|".join(m.upper() for m in (*MONTHS, *_SHORT_NAMES, "May"))
    + "|"
    + "|".join(m.lower() for m in MONTHS if m not in {"May", "March"})
    + "|"
    + "|".join(rf"{m.lower()}(?=\.|\s\d)" for m in _SHORT_NAMES)
    + r")\.?"
)
"""A month as written: "October", "Oct", "OCT", "october", "oct." (2026-11-20: lower-case and capital months were left
unread, "june 30" read "june thirty"). The lower-case "may" and "march" are words more often than months, so they are
left out."""
_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_SHORT_DAYS = {"Mon": 0, "Tue": 1, "Tues": 1, "Wed": 2, "Thu": 3, "Thur": 3, "Thurs": 3, "Fri": 4, "Sat": 5, "Sun": 6}
_DAY = r"(?:" + "|".join(_DAYS) + r"|Tues|Thurs|Thur|Mon|Tue|Wed|Thu|Fri|Sat|Sun)"

# fmt: off
FRACTION_NOUNS = frozenset({
    "point", "points", "percentage", "percent", "share", "shares", "stake", "dose", "doses", "serving", "servings",
    "portion", "portions", "inch", "inches", "mile", "miles", "cup", "cups", "teaspoon", "tablespoon", "pound",
    "pounds", "ounce", "gallon", "acre", "acres", "hour", "hours", "page", "pages", "tank", "rate", "turn", "size",
})
"""Nouns a fraction measures ("by 1/2 point", "1/4 percentage point"): "1/2" before them is no date (2026-11-20)."""
DATE_CUES = frozenset({
    "on", "by", "due", "until", "till", "through", "from", "since", "before", "after", "starting", "effective",
    "expires", "expired", "dated", "date", "deadline", "born", "died", "week", "weekend", "every", "each", "between",
    "and",
})
# fmt: on
"""Words before "3/4" that make it a date ("due 3/4") rather than a fraction."""


def month_name(word: str) -> str:
    word = word.rstrip(".").capitalize()
    if word in MONTHS:
        return word
    return MONTHS[_SHORT[word] - 1]


def valid_date(month: int, day: int) -> bool:
    return 1 <= month <= 12 and 1 <= day <= (29 if month == 2 else 30 if month in {4, 6, 9, 11} else 31)


def _year_words(text: str) -> str:
    text = text.lstrip("'\u2019")
    if len(text) == 2:
        return two_digit_tail(text) or "hundred"
    return year(int(text))


def numeric_date(first: int, second: int, year_text: str | None) -> str | None:
    """A numeric date, month first unless the first part cannot be a month; None when neither order is valid."""
    if valid_date(first, second):
        words = f"{MONTHS[first - 1]} {ordinal(second)}"
    elif valid_date(second, first):
        words = f"the {ordinal(first)} of {MONTHS[second - 1]}"
    else:
        return None
    return words + (f", {_year_words(year_text)}" if year_text else "")


_MONTH_DAY = rx(
    r"\b" + _MONTH + r"\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?"
    r"(?:\s?(?:-|\u2013|to|through)\s?(?P<day2>\d{1,2})(?:st|nd|rd|th)?)?(?![\d:,.]\d|\d|\s?%)"
    r"(?:(?P<sep>,\s?|\s)(?P<year>\d{4})(?![\d,]))?"
)
_MONTH_AFTER_DAY = _MONTH.replace(
    "(?P<month>", "(?P<month>" + "|".join(m.lower() for m in _SHORT_NAMES) + r"|(?:may|march)(?=,?\s\d{4}\b)|", 1
)
"""After a day number a month may be written in lower case ("26 jul"); "may" and "march" only before a year ("17 may
2010"), since "under 12 may attend" and "Groups of 6 march" are verbs (2026-11-20)."""
_DAY_MONTH = rx(
    r"(?<![\w.,:/])(?P<the>the\s)?(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+(?P<of>of\s+)?" + _MONTH_AFTER_DAY + r"\b"
    r"(?:(?P<sep>,\s?|\s)(?P<year>\d{4})(?![\d,]))?"
)
_MONTH_YEAR = rx(r"\b" + _MONTH + r"(?P<sep>,?\s)(?P<year>\d{4})(?![\d,])")
_MONTH_HYPHEN = rx(r"\b" + _MONTH + r"-(?P<day>\d{1,2})(?:-(?P<year>\d{4}))?(?![\w-])")
"""A month, day and year joined by hyphens: "Jan-15-2020", "Jan-15"."""
_DOTTED_DATE = rx(r"(?<![\w.])(\d{1,2})\.(\d{1,2})\.((?:1[0-9]|20)\d\d)(?!\w|\.\d)")
"""A date written with full stops ("15.01.2027"), as across Europe: day first unless only month first is valid."""
_ERA = rx(r"(?<![\w.,])(\d{1,4})\s?(BCE|BC|CE|AD|B\.C\.E\.?|B\.C\.?|A\.D\.?|C\.E\.?)(?!\w)")
_CIRCA = rx(r"(?<![\w.])(?:c|ca|Ca)\.\s?(?=\d{3,4}\b(?![.,]\d))")
""""c. 2560" is circa, before a year of three or four digits; the "C." of "U.S.C. 1983", "a C. 3 students failed" and
"vitamin C. 500 mg" are not, nor "c. 12" (a chapter) (2026-11-20, precision before recall)."""
_SLASHED = rx(r"(?<![\d/.\w-])(\d{1,2})([/-])(\d{1,2})\2(\d{4}|\d{2})(?![\d/\w-])")
_ISO = rx(r"(?<![\d/.\w-])(\d{4})([-/])(\d{2})\2(\d{2})(?![\d\w/-])")
_RATIO_CUE = re.compile(r"(?i)\b(?:fertili[sz]\w*|npk|n-p-k|plant food|lawn food|feed|ratio|formula|blend|grade)\b")


def _slashed(match: re.Match[str]) -> str:
    """ "7/4/2025", "7-4-25": a date; three hyphenated numbers beside a fertilizer's or a ratio's word are its
    grades, "5-10-10" (the sixth round: it was "May tenth, ten")."""
    if match[2] == "-":
        start, end = max(0, match.start() - 80), match.end() + 60
        if _RATIO_CUE.search(match.string[start:end]):
            return "-".join(cardinal(int(g)) for g in (match[1], match[3], match[4]))
    return numeric_date(int(match[1]), int(match[3]), match[4]) or match[0]


# Month abbreviations with a full stop ("Oct.") were expanded by the abbreviations pass, so a full stop after a month
# here ends the sentence ("the 4th of July.") and is never consumed.
_DOCUMENT_CUE = re.compile(
    r"(?:\bAD|\b[Dd]irectives?|\bDocket(?: No\.)?|\bOrder No\.|\bEO|\bRelease No\.|\bFR Doc(?: No)?:?)"
    r"(?:\s*\(AD\))?\s*(?:No\.\s*)?$"
)
"""Words before a dated number that make it a document's number: "AD 2022-08-04", "Directive 2020-07-13"."""
_MONTH_SLASH_DAY = rx(r"(?<![\d/.\w])(\d{1,2})/(\d{1,2})(?![\d/\w])")
_DAY_RANGE = rx(r"\b(" + _DAY + r")\.?\s?(?:-|\u2013)\s?(" + _DAY + r")\b(\.?)")
_CAPS_DAY = r"(?:MON|TUE|TUES|WED|THU|THUR|THURS|FRI|SAT|SUN)"
_CAPS_DAY_RANGE = rx(r"\b(" + _CAPS_DAY + r")\.?\s?(?:-|\u2013)\s?(" + _CAPS_DAY + r")\b")
"""Days in capitals, "MON-SAT": Monday to Saturday (2026-11-20, the examination: "M O N-S A T")."""
_SHORT_DAY_BEFORE_DATE = rx(r"\b(Mon|Tue|Tues|Wed|Thu|Thur|Thurs|Fri|Sat|Sun)\b(?=,)")
_SHORT_DAY_AFTER_CUE = rx(
    r"\b(?P<cue>by|on|until|till|through|thru|every|next|this|from|before|after|due) "
    r"(?P<day>Mon|Tue|Tues|Wed|Thu|Thur|Thurs|Fri|Sat|Sun)\b(?![.'\u2019\w])"
    r"(?![ \t]+(?!(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b)[A-Z][a-z])"
)
"""(Not before a capitalised word that is no month: "on Sun Valley slopes", "by Sat Nav" are names (the third review,
2026-11-20).)"""
"""A day's short name without its full stop after a day word, "confirm by Fri": Friday (2026-11-20)."""


_MONTH_WORD = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)"
)
_MONTH_RANGE = rx(
    r"\b(" + _MONTH_WORD + r")\.?[ \t]?[-\u2013][ \t]?(" + _MONTH_WORD + r")\b(?![ \t]?\d(?!\d{3}\b))(\.?)"
)
"""A range of two months with no day, "(Dec\u2013Mar)", "Jun-Aug": "December to March" (the fourth review, 2026-11-20:
"Dec to Mar", "Nov-December"), and before a year; "Dec 2\u2013Jan 4" is the date range's."""
_DAY_WORD_RANGE = rx(r"\b(" + _DAY + r")\.?[ \t]+(thru|through)[ \t]+(" + _DAY + r")\b(\.?)")
"""A day range in words, "Mon thru Fri": "Monday through Friday" (the fourth review, 2026-11-20: "Mon thru Friday")."""
_DAY_SLASH_LIST = rx(r"(?<![\w/])(" + _DAY + r")(?:/(?:" + _DAY + r")){1,6}(?![\w/])")
"""Days joined by slashes, "Mon/Wed/Fri": "Monday, Wednesday and Friday" (the fourth review: "Monday/Wed/Friday")."""
_LETTER_DAY = {"M": 0, "T": 1, "Tu": 1, "W": 2, "Th": 3, "F": 4, "Sa": 5, "Su": 6}
_LETTER = r"(?:Th|Tu|Sa|Su|M|T|W|F)"
_LETTER_DAY_LIST = rx(r"(?<![\w/])(" + _LETTER + r"(?:/" + _LETTER + r"){1,6})(?![\w/])")
"""Days as letters joined by slashes, "M/W/F", "T/Th": three or more, or one of two letters, in the week's order;
never "M/F", "T/F" or "M/W", which are other pairs (the fourth review, 2026-11-20)."""
_LETTER_DAY_RANGE = rx(r"(?<![\w/-])(" + _LETTER + r")[-\u2013](" + _LETTER + r")(?![\w/-])(?=[ \t]*[,:]?[ \t]*\d)")
"""A day range as letters before a time, "M-F 9-5": "Monday to Friday" (the fourth review, 2026-11-20)."""
_WEEK = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _day_slash_list(match: re.Match[str]) -> str:
    return _listed([_day_name(day) for day in match[0].split("/")])


def _letter_day_list(match: re.Match[str]) -> str:
    letters = match[1].split("/")
    order = [_LETTER_DAY[letter] for letter in letters]
    if order != sorted(set(order)) or not (len(letters) >= 3 or any(len(letter) == 2 for letter in letters)):
        return match[0]
    return _listed([_WEEK[i] for i in order])


def _letter_day_range(match: re.Match[str]) -> str:
    first, last = _LETTER_DAY[match[1]], _LETTER_DAY[match[2]]
    return f"{_WEEK[first]} to {_WEEK[last]}" if first < last else match[0]


def _day_name(word: str) -> str:
    if word.isupper():
        word = word.capitalize()
    return word if word in _DAYS else _DAYS[_SHORT_DAYS[word]]


def _month_day(match: re.Match[str]) -> str:
    day = int(match["day"])
    month = month_name(match["month"])
    if not valid_date(MONTHS.index(month) + 1, day):
        return match[0]
    words = f"{month} {ordinal(day)}"
    if match["day2"]:
        words += f" to {ordinal(int(match['day2']))}"
    if match["year"]:
        words += (match["sep"] if match["sep"].strip() else ", ") + year(int(match["year"]))
    return words


_NO_THE_AFTER = frozenset({
    "the", "happy", "merry", "every", "each", "this", "that", "next", "last", "our", "your", "his", "her", "their",
    "its", "my",
})  # fmt: skip
"""Words after which a day of a month takes no "the" of its own: "The 3rd of May" (no "the the"), "Happy 4th of July"
(2026-11-20)."""


def _day_month(match: re.Match[str]) -> str:
    day = int(match["day"])
    month = month_name(match["month"])
    if not valid_date(MONTHS.index(month) + 1, day):
        return match[0]
    before = previous_word(match.string, match.start()).lower()
    the = "" if before in _NO_THE_AFTER and not match["the"] else "the "
    k = match.start()
    while k > 0 and match.string[k - 1] in " \t":
        k -= 1
    if the and not match["the"] and (k == 0 or match.string[k - 1] in ".!?\n"):
        the = "The "  # "4th of July is fun." starts a sentence
    words = f"{match['the'] if match['the'] else the}{ordinal(day)} of {month}"
    if match["year"]:
        words += ", " + year(int(match["year"]))
    return words


# fmt: off
_VERSION_WORDS = frozenset({
    "version", "ver", "v", "release", "build", "update", "patch", "firmware", "kernel", "rev", "revision", "edition",
})
# fmt: on


_PRODUCTS = frozenset({
    "Python", "Java", "Ruby", "Node", "Perl", "PHP", "Rust", "Swift", "Kotlin", "Ubuntu", "Debian", "Fedora", "Linux",
    "Windows", "macOS", "iOS", "iPadOS", "Android", "Chrome", "Firefox", "Safari", "Edge", "Excel", "Office",
    "Photoshop", "Django", "Rails", "React", "Angular", "Vue", "Unity", "Blender", "Git", "Docker", "Kubernetes",
    "TensorFlow", "PyTorch", "NumPy", "Postgres", "PostgreSQL", "MySQL", "Redis", "Nginx", "Apache", "kernel", "Kernel",
    "Bootstrap", "jQuery", "Electron", "Flutter", "Xcode", "Gradle", "Maven", "npm", "pip", "Go", "Golang",
})  # fmt: skip
"""Names before which a dotted number is a version, not a date ("Python 3.10.2011")."""


def dotted_dates(text: str) -> str:
    """ "15.01.2027" -> "the fifteenth of January, twenty twenty-seven"; runs before the version rules read it as
    "fifteen point oh one point ..." (2026-11-20).

    The order is decided by evidence (2026-11-20, the coordinator's ruling): a part over twelve can only be the day;
    else another dotted date in the text that shows its order; else the US order, month first ("01.10.2010" is
    "January tenth, twenty ten"). After a version word or a product's name ("Python 3.10.2011") it is a version."""
    if "." not in text:
        return text
    dates = [(int(m[1]), int(m[2])) for m in _DOTTED_DATE.finditer(text)]
    day_first = any(a > 12 >= b for a, b in dates)
    month_first = any(b > 12 >= a for a, b in dates)

    def replace(match: re.Match[str]) -> str:
        first, second = int(match[1]), int(match[2])
        before = previous_words(match.string, match.start(), 1)
        word = before[-1] if before else ""
        if word.lower().rstrip(".") in _VERSION_WORDS or word in _PRODUCTS:
            return match[0]  # "version 1.2.2026", "Python 3.10.2011": a version
        the = "" if word.lower() == "the" else "the "
        as_day_first = f"{the}{ordinal(first)} of {MONTHS[second - 1]}, {year(int(match[3]))}" if valid_date(
            second, first) else None  # fmt: skip
        as_month_first = (
            f"{MONTHS[first - 1]} {ordinal(second)}, {year(int(match[3]))}" if valid_date(first, second) else None
        )
        if as_day_first and (first > 12 or (day_first and not month_first) or not as_month_first):
            return as_day_first
        if as_month_first:
            return as_month_first
        return match[0]

    return _DOTTED_DATE.sub(replace, text)


def _era(match: re.Match[str]) -> str:
    """ "753 BC" -> "seven hundred fifty-three B C", "1066 AD" -> "ten sixty-six A D": a four-digit year in pairs, a
    shorter one as a cardinal (2026-11-20: "two forty B C" for "240 B.C." was not how it is said; the era's letters
    are written spelled here, since text a rule has written is not read again)."""
    era = " ".join(match[2].replace(".", ""))
    written = match[1]
    reading = cardinal(int(written)) if len(written) < 4 else year(int(written))
    stop = "." if match[2].endswith(".") and ends_sentence(match.string, match.end()) else ""
    return f"{reading} {era}{stop}"


_QUARTER = rx(r"\b([1-4])Q(\d{2}|\d{4})\b")
"""A quarter written number first ("2Q26"): read as "Q two twenty-six"."""


def _quarter(match: re.Match[str]) -> str:
    """ "2Q26" -> "Q two twenty-six"; only for years from 1990 to 2039 ("1Q84" is a novel's title: precision before
    recall, 2026-11-20)."""
    written = match[2]
    value = int(written) if len(written) == 4 else 2000 + int(written)
    if not 1990 <= value <= 2039 and not (len(written) == 2 and int(written) >= 90):
        return match[0]
    said = year(int(written)) if len(written) == 4 else two_digit_tail(written) or "two thousand"
    return f"Q {cardinal(int(match[1]))} {said}"


def dates(text: str) -> str:
    """Written and numeric dates, day ranges ("Mon-Fri") and weekday abbreviations before a date; a year with its era
    ("753 BC", "c. 2560 BCE": "circa twenty-five sixty B C E")."""
    text = _CIRCA.sub("circa ", text)
    text = _QUARTER.sub(_quarter, text)
    text = _ERA.sub(_era, text)
    text = _DAY_RANGE.sub(
        lambda m: (
            f"{_day_name(m[1])} to {_day_name(m[2])}" + ("." if m[3] and ends_sentence(m.string, m.end()) else "")
        ),
        text,
    )  # "open Mon-Sat." and "Friday\u2013Sunday." keep the sentence's full stop (the third review, 2026-11-20)
    text = _CAPS_DAY_RANGE.sub(lambda m: f"{_day_name(m[1])} to {_day_name(m[2])}", text)
    text = _MONTH_RANGE.sub(
        lambda m: (
            f"{month_name(m[1])} to {month_name(m[2])}" + ("." if m[3] and ends_sentence(m.string, m.end()) else "")
        ),
        text,
    )
    text = _DAY_WORD_RANGE.sub(
        lambda m: (
            f"{_day_name(m[1])} through {_day_name(m[3])}" + ("." if m[4] and ends_sentence(m.string, m.end()) else "")
        ),
        text,
    )
    text = _DAY_SLASH_LIST.sub(_day_slash_list, text)
    text = _LETTER_DAY_LIST.sub(_letter_day_list, text)
    text = _LETTER_DAY_RANGE.sub(_letter_day_range, text)
    text = _SHORT_DAY_BEFORE_DATE.sub(lambda m: _day_name(m[1]), text)
    text = _SHORT_DAY_AFTER_CUE.sub(lambda m: f"{m['cue']} {_day_name(m['day'])}", text)
    text = _ISO.sub(
        lambda m: (
            m[0]
            if _DOCUMENT_CUE.search(m.string, max(0, m.start() - 30), m.start())
            else numeric_date(int(m[3]), int(m[4]), m[1]) or m[0]
            if valid_date(int(m[3]), int(m[4]))
            else m[0]
        ),
        text,
    )  # "AD 2022-08-04" is a directive's number, read as its siblings "AD 2022-19-03" are (the fifth round)
    text = _SLASHED.sub(_slashed, text)
    text = _MONTH_DAY.sub(_month_day, text)
    text = _DAY_MONTH.sub(_day_month, text)
    text = _MONTH_YEAR.sub(lambda m: f"{month_name(m['month'])}{m['sep']}{year(int(m['year']))}", text)
    text = _MONTH_HYPHEN.sub(
        lambda m: (
            f"{month_name(m['month'])} {ordinal(int(m['day']))}" + (f", {year(int(m['year']))}" if m["year"] else "")
            if valid_date(MONTHS.index(month_name(m["month"])) + 1, int(m["day"]))
            else m[0]
        ),
        text,
    )

    def month_slash_day(match: re.Match[str]) -> str:
        head = match.string[max(0, match.start() - 8) : match.start()].rstrip()
        if head[-1:].isdecimal():
            return match[0]  # the word before ends in a digit, so it is no date cue ("1/2 1/2": the same answer, fast)
        first, second = int(match[1]), int(match[2])
        words = [w.lower() for w in previous_words(match.string, match.start(), 2)]
        cue = bool(words) and (words[-1].rstrip(",") in DATE_CUES or words[-1].rstrip(",") in _all_day_names())
        listed = (
            _LISTED_PAIR.search(match.string, max(0, match.start() - 12), match.start()) is not None
            and _LIST_GOES_ON.match(match.string, match.end()) is not None
        )  # "on 5/4, 5/6 and 5/8"; not "On 12/24, 3/4 left early"
        if (cue and words[-1] == "and") or listed:
            cue = _date_before_and(match, month_slash_day)  # "Pay 1/2 now and 1/2 later" (the fourth review)
        if len(words) == 2 and words[-1] == "by" and re.match(r"multipl|divid", words[0]):
            cue = False  # "multiply by 5/9": a fraction (2026-11-20)
        following = _WORD_AFTER.match(match.string, match.end())
        measure = following is not None and (
            following[1] == "of" or _is_unit_word(following[1]) or following[1] in FRACTION_NOUNS
        )
        if cue and not measure and valid_date(first, second):
            return f"{MONTHS[first - 1]} {ordinal(second)}"
        return match[0]

    return _MONTH_SLASH_DAY.sub(month_slash_day, text)


_SLASHED_DATE_BEFORE = re.compile(
    r"(?:(?P<pair>(?<![\d/.\w])\d{1,2}/\d{1,2})(?:[ \t]*,[ \t]*|[ \t,]+and[ \t]*)"
    r"|[A-Z][a-z]+ \d{1,2}(?:st|nd|rd|th)?[ \t,]+and[ \t]*)$"
)

_LISTED_PAIR = re.compile(r"(?<![\d/.\w])\d{1,2}/\d{1,2}[ \t]*,[ \t]*$")
_LIST_GOES_ON = re.compile(r"[ \t]*(?:,|[ \t](?:and|or)\b|[.;!?]?[ \t]*$|[.;!?][ \t])")


def _date_before_and(match: re.Match[str], read: Callable[[re.Match[str]], str]) -> bool:
    """Whether "and" or a list's comma before a slashed pair joins it to a date: a month and a day ("May 6 and 5/8"),
    or a slashed pair that is itself read as a date ("on 5/4, 5/6 and 5/8"); "Pay 1/2 now and 1/2 later" and "The
    visits are 5/6 and 5/8" join no date, so every pair of a list reads alike (the fourth review, 2026-11-20)."""
    start = max(0, match.start() - 24)
    before = _SLASHED_DATE_BEFORE.search(match.string, start, match.start())
    if before is None:
        return False
    if not before["pair"]:
        return True
    earlier = _MONTH_SLASH_DAY.match(match.string, before.start("pair"))
    return earlier is not None and read(earlier) != earlier[0]


def _is_unit_word(word: str) -> bool:
    """A unit after "5/8" makes it a fraction of that unit, not a date ("by 5/8 inch")."""
    from spero_tts.text.normalise.lexicon import lexicon

    singular = word[:-1] if word.endswith("s") else word
    return lexicon().unit(word) is not None or singular in _MEASURE_WORDS


# fmt: off
_MEASURE_WORDS = frozenset({
    "cup", "teaspoon", "tablespoon", "inch", "inche", "mile", "pound", "ounce", "hour", "gallon", "quart", "pint",
    "liter", "meter", "foot", "feet", "yard", "stick",
})
# fmt: on


@cache
def _all_day_names() -> frozenset[str]:
    return frozenset(d.lower() for d in (*_DAYS, *_SHORT_DAYS))


# --- times -----------------------------------------------------------------------------------------------------------

_MERIDIEM = r"(?:[AaPp]\.\s?[Mm]\.|[AaPp]\.?\s?[Mm]\b\.?)"
_T = r"\d{1,2}(?::[0-5]\d(?::(?:[0-5]\d|60))?)?(?:\s?" + _MERIDIEM + r")?"
_TIME = rx(
    r"(?<![\d:.$\u20ac\u00a3/,])(?P<t1>" + _T + r")(?:\s?(?:-|\u2013|to)\s?(?P<t2>" + _T + r"))?(?![\d\w]|:\d|,\d{3})"
)
"""(Not before ",000": "1:50,000" is a map scale, 2026-11-20.)"""
_PARTS = rx(r"(?P<h>\d{1,2})(?::(?P<m>[0-5]\d)(?::(?P<s>[0-5]\d|60))?)?\s?(?P<mer>" + _MERIDIEM + r")?")
# fmt: off
_DURATION_CUES = frozenset({
    "in", "of", "time", "finished", "ran", "clocked", "record", "lasted", "took", "runtime", "length", "duration",
    "timed", "after", "under",
})
# fmt: on
_AFTER_A_DURATION = frozenset({"long", "left", "remaining", "elapsed", "flat", "total", "runtime", "in"})
_SEQUENCE_NOUNS = frozenset({"Day", "Week", "Step", "Part", "Chapter", "Room", "Gate", "Stop", "Round", "Phase",
                             "Item", "Line", "Level", "Lesson", "Session", "Module", "Unit", "Stage", "Track", "Lap",
                             "Leg", "Act", "Scene", "Exhibit", "Table", "Figure", "Option", "Slot",
                             "Group"})  # fmt: skip
"""Words a number after which, then " - " and a time, is a list's entry, not a range's start ("Day 1 - 9:00 a.m.")."""


def _is_time(part: str) -> bool:
    return ":" in part or bool(re.search(r"[AaPp]\.?\s?[Mm]", part))


def _clock(part: str, *, duration: bool) -> str | None:
    match = _PARTS.fullmatch(part.strip())
    if match is None:
        return None
    hour = int(match["h"])
    minute, second, meridiem = match["m"], match["s"], match["mer"]
    if meridiem and not 1 <= hour <= 12:
        return None
    if 24 < hour < 60 and minute is not None and second is None:
        # "48:12" cannot be a clock time: it is minutes and seconds (a race or a recording), not the ratio 48 to 12
        s = int(minute)
        return f"{cardinal(hour)} minutes" + (f" and {cardinal(s)} second{'' if s == 1 else 's'}" if s else "")
    if hour > 24:
        return None
    if duration and second is not None:
        pieces = []
        for value, unit in ((hour, "hour"), (int(minute or 0), "minute")):
            if value:
                pieces.append(f"{cardinal(value)} {unit}{'' if value == 1 else 's'}")
        s = int(second)
        if s or not pieces:
            pieces.append(f"{cardinal(s)} second{'' if s == 1 else 's'}")
        return pieces[0] if len(pieces) == 1 else ", ".join(pieces[:-1]) + " and " + pieces[-1]
    suffix = ""
    if meridiem:
        suffix = " A M" if meridiem[0] in "Aa" else " P M"
    if minute is None:
        return cardinal(hour) + suffix
    if match["h"] == "0" and second is None and not meridiem:
        # "0:45" (a single zero, not the 24-hour "00:45") is minutes and seconds: a clip or a lap, not a clock time
        return f"{cardinal(int(minute))} second{'' if int(minute) == 1 else 's'}"
    if hour == 0 and not meridiem:
        head, suffix = "twelve", " A M"
    else:
        head = cardinal(hour)
    if minute == "00":
        if meridiem or hour == 0:
            words = head
        elif hour <= 12:
            words = f"{head} o'clock"
        else:
            words = f"{head} hundred"
    else:
        words = f"{head} {two_digit_tail(minute)}"
    if second is not None and int(second):
        s = int(second)
        words += f" and {cardinal(s)} second{'' if s == 1 else 's'}"
    return words + suffix


_MILITARY = rx(
    r"(?<![\w:.,/$-])(0\d|(?<=\b(?:at|by) )1\d|(?<=\b(?:at|by) )2[0-3])([0-5]\d)(?=\s?(?:hours|hrs)\b)|"
    r"(?<=\bat )(0\d)([0-5]\d)\b(?![\d:/-]|[.,]\d)"
)
"""A 24-hour time written as four digits before "hours", with a leading zero ("0800 hours") or after "at" or "by" ("at
1800 hours"), or with a leading zero after "at" ("at 0630"): "oh eight hundred", "eighteen hundred" (2026-11-20:
"1800 hours" had been a cardinal; "logged 2001 hours" is a count)."""
_AP_RANGE = rx(
    r"(?<![\w:.$])(?P<h1>1[0-2]|0?[1-9])(?::(?P<m1>[0-5]\d))?(?P<a1>[ap])(?:\s?[-\u2013]\s?|\s+to\s+)"
    r"(?P<h2>1[0-2]|0?[1-9])(?::(?P<m2>[0-5]\d))?(?P<a2>[ap])(?![\w])"
)
"""Opening hours with a bare "a" and "p", "9a-9p", "9a to 5p": "nine A M to nine P M" (2026-11-20)."""
_AP_SINGLE = rx(
    r"(?<![\w:.$\u00a3\u20ac])(?P<h>1[0-2]|0?[1-9])(?::(?P<m>[0-5]\d))?(?P<a>[ap])(?P<dot>\.)?(?![\w])"
)
"""A single clock time with short meridiem: "2:30p" -> "two thirty P M", or bare "9a" with a time cue."""
_AP_TIME_CUES_BEFORE = frozenset({
    "at", "by", "until", "till", "from", "before", "after", "around", "opens", "open", "closes", "close", "starts",
    "start", "ends", "end", "begins", "begin", "meets", "meet", "leaves", "leave", "arrives", "arrive", "departs",
    "depart", "between", "through", "thru", "every", "on", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun", "tomorrow",
    "today", "tonight", "daily", "weekdays", "weekends", "morning", "afternoon", "evening", "night", "check-in",
    "checkout", "pickup", "dropoff", "boarding", "doors", "service", "services", "class", "classes", "shift",
    "shifts", "call", "meeting", "appointment", "scheduled", "set", "due", "and", "or",
})  # fmt: skip
_AP_TIME_CUES_AFTER = frozenset({
    "et", "est", "edt", "ct", "cst", "cdt", "mt", "mst", "mdt", "pt", "pst", "pdt", "utc", "gmt", "eastern",
    "central", "mountain", "pacific", "sharp", "promptly", "daily", "tomorrow", "today", "tonight", "monday",
    "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "mon", "tue", "tues", "wed", "thu",
    "thur", "thurs", "fri", "sat", "sun", "weekdays", "weekends",
})  # fmt: skip
_AP_NOT_TIME_BEFORE = frozenset({
    "room", "rm", "apt", "apartment", "suite", "ste", "unit", "gate", "seat", "row", "section", "sec", "part",
    "step", "item", "exhibit", "figure", "fig", "table", "line", "lot", "box", "building", "bldg", "floor", "ward",
    "bay", "dock", "pier", "platform", "track", "terminal", "exit", "route", "highway", "model", "form", "schedule",
    "clause", "article", "paragraph", "question", "problem", "page", "pp", "chapter", "ch", "grade", "class",
    "group", "phase", "stage", "tier", "level", "type", "plan", "option", "slot", "lane", "block", "zone", "area",
    "code", "size", "costs", "cost", "price", "priced", "paid", "pay", "worth", "save", "only", "just", "per",
})  # fmt: skip


def _military(match: re.Match[str]) -> str:
    hours, minutes = match[1] or match[3], match[2] or match[4]
    head = "zero" if hours == "00" else f"oh {cardinal(int(hours))}" if hours[0] == "0" else cardinal(int(hours))
    return f"{head} {'hundred' if minutes == '00' else two_digit_tail(minutes)}"


def _ap_time(hours: str, minutes: str | None, half: str) -> str:
    said = cardinal(int(hours)) + (f" {two_digit_tail(minutes)}" if minutes and minutes != "00" else "")
    return f"{said} {half.upper()} M"


def _ap_single(match: re.Match[str]) -> str:
    if match["m"] is None:
        before = previous_word(match.string, match.start()).lower().rstrip(":.,")
        if before in _AP_NOT_TIME_BEFORE:
            return match[0]
        after = next_word(match.string, match.end()).lower().rstrip(":.,")
        if before not in _AP_TIME_CUES_BEFORE and after not in _AP_TIME_CUES_AFTER:
            return match[0]
        if before in {"and", "or"}:
            prev2 = [w.lower().rstrip(":.,") for w in previous_words(match.string, match.start(), 3)]
            if not any(w in _AP_TIME_CUES_BEFORE or w in {"m", "a", "p", "am", "pm"} for w in prev2[:-1]):
                return match[0]
    reading = _ap_time(match["h"], match["m"], match["a"])
    if match["dot"] and ends_sentence(match.string, match.end(), strong=True):
        reading += "."
    return reading


_SPLIT_TIME = rx(
    r"(?<![\w:.$])(?:(?P<h>\d{1,2}):(?P<m>[0-5]\d)|(?P<m1>\d{1,2})):(?P<s>[0-5]\d)\.(?P<f>\d{1,3})(?![\d:]|\.\d)"
)
"""A time with fractions of a second is a race's or a lap's ("clocking 3:59.4", "won in 1:32:18.441"): a duration,
"three minutes and fifty-nine point four seconds" (the fourth review, 2026-11-20: "three fifty-nine. Four")."""


def _split_time(match: re.Match[str]) -> str:
    seconds = decimal(f"{int(match['s'])}.{match['f']}")
    if match["h"] and (previous_word(match.string, match.start()) or "").lower() in {"at", "by", "until", "from"}:
        clock = _clock(f"{match['h']}:{match['m']}", duration=False)  # "logged at 14:03:22.5": a moment
        return f"{clock} and {seconds} seconds" if clock else match[0]
    hours, minutes = int(match["h"] or 0), int(match["m"] or match["m1"])
    pieces = [f"{cardinal(v)} {unit}{'' if v == 1 else 's'}" for v, unit in ((hours, "hour"), (minutes, "minute")) if v]
    pieces.append(f"{seconds} seconds")
    return pieces[0] if len(pieces) == 1 else ", ".join(pieces[:-1]) + " and " + pieces[-1]


def times(text: str) -> str:
    """Clock times, time ranges ("9am-5pm", "9:00-17:00") and durations (module docstring)."""
    text = _SPLIT_TIME.sub(_split_time, text)
    text = _MILITARY.sub(_military, text)
    text = _AP_RANGE.sub(
        lambda m: f"{_ap_time(m['h1'], m['m1'], m['a1'])} to {_ap_time(m['h2'], m['m2'], m['a2'])}", text
    )
    text = _AP_SINGLE.sub(_ap_single, text)

    def replace(match: re.Match[str]) -> str:
        t1, t2 = match["t1"], match["t2"]
        if not (_is_time(t1) or (t2 and _is_time(t2))):
            return match[0]
        if t2 and not _is_time(t2) and not (":" in t1 and re.fullmatch(r"(?:[1-9]|1[0-2])", t2.strip())):
            return match[0]  # "3:30-5" is a time to an hour (the fourth review, 2026-11-20)
        words = [w.lower() for w in previous_words(match.string, match.start(), 2)]
        following = next_word(match.string, match.end()).lower()
        duration = t1.count(":") == 2 and (
            (bool(words) and words[-1] in _DURATION_CUES) or following in _AFTER_A_DURATION
        )  # "is 1:32:07 long" (2026-11-20)
        first = _clock(t1, duration=duration)
        second = _clock(t2, duration=duration) if t2 else None
        if first is None or (t2 and second is None):
            return match[0]
        spaced = t2 is not None and re.search(r"\s(?:-|\u2013)\s", match[0]) is not None
        if spaced and not _is_time(t1) and words and words[-1].capitalize() in _SEQUENCE_NOUNS:
            return f"{first} - {second}"  # "Day 1 - 9:00 a.m.": a list's day, then a time (the sixth round)
        # "9-11 a.m." shares the second time's meridiem: "nine to eleven A M"
        reading = f"{first} to {second}" if t2 and second is not None else first
        consumed_stop = match[0].endswith(".") and re.search(r"[AaPp]\.?\s?[Mm]\.$", match[0])
        undotted = consumed_stop and not re.search(r"[AaPp]\.\s?[Mm]\.$", match[0])
        if consumed_stop and (undotted or ends_sentence(match.string, match.end(), strong=True)):
            reading += "."  # "8 PM. Sunday delivery": a stop after an undotted "PM" is the sentence's (fifth round)
        return reading

    return _TIME.sub(replace, text)


# --- decades and short years ------------------------------------------------------------------------------------------

_DECADE = rx(r"(?<![\w'\u2019])(1[1-9]\d0|20\d0)['\u2019]?s\b")
_SHORT_DECADE = rx(r"(?<![\w])['\u2019]?([1-9]0|00)['\u2019]?s\b")
_ROUND_PLURAL = rx(r"(?<![\w.,'\u2019$])(100|1,000|1000)s\b")
"""Round numbers in the plural ("100s of emails", "1,000s of fans"): "hundreds", "thousands"."""
_SHORT_YEAR = rx(r"(?<![\w'\u2019])['\u2019](\d{2})(?![\w'\u2019%]|\.\d)")


_DECADE_RANGE = rx(
    r"(?<![\w'\u2019])(?P<a>1[1-9]\d0|20\d0)['\u2019]?s\s?(?:-|\u2013|to)\s?"
    r"(?:(?P<b>1[1-9]\d0|20\d0)|['\u2019]?(?P<c>[1-9]0|00))['\u2019]?s\b"
)
"""A range of decades: "1960s-80s" -> "nineteen sixties to eighties"."""


def decades(text: str) -> str:
    """ "the 1990s" -> "the nineteen nineties", "'90s" -> "nineties", "the '09 season" -> "the oh nine season"."""
    text = _DECADE_RANGE.sub(
        lambda m: (
            f"{decade(int(m['a']))} to "
            + (decade(int(m["b"])) if m["b"] else "two thousands" if m["c"] == "00" else decade(int(m["c"])))
        ),
        text,
    )
    text = _DECADE.sub(lambda m: decade(int(m[1])), text)
    text = _ROUND_PLURAL.sub(lambda m: "hundreds" if m[1] == "100" else "thousands", text)
    text = _SHORT_DECADE.sub(lambda m: "two thousands" if m[1] == "00" else decade(int(m[1])), text)
    return _SHORT_YEAR.sub(lambda m: two_digit_tail(m[1]) or "two thousand", text)


# --- Bible verses ----------------------------------------------------------------------------------------------------

# fmt: off
_BOOKS = {
    "Genesis": ("Gen", "Gn"), "Exodus": ("Exod", "Ex"), "Leviticus": ("Lev",), "Numbers": ("Num",),
    "Deuteronomy": ("Deut", "Dt"), "Joshua": ("Josh",), "Judges": ("Judg",), "Ruth": (), "Samuel": ("Sam",),
    "Kings": ("Kgs",), "Chronicles": ("Chron", "Chr"), "Ezra": (), "Nehemiah": ("Neh",), "Esther": ("Esth",),
    "Job": (), "Psalm": ("Ps", "Psa", "Pss"), "Psalms": (), "Proverbs": ("Prov", "Prv"), "Ecclesiastes": ("Eccl",),
    "Isaiah": ("Isa", "Is"), "Jeremiah": ("Jer",), "Lamentations": ("Lam",), "Ezekiel": ("Ezek",), "Daniel": ("Dan",),
    "Hosea": ("Hos",), "Joel": (), "Amos": (), "Obadiah": ("Obad",), "Jonah": (), "Micah": ("Mic",),
    "Nahum": ("Nah",), "Habakkuk": ("Hab",), "Zephaniah": ("Zeph",), "Haggai": ("Hag",), "Zechariah": ("Zech",),
    "Malachi": ("Mal",), "Matthew": ("Matt", "Mt"), "Mark": ("Mk",), "Luke": ("Lk",), "John": ("Jn",),
    "Acts": (), "Romans": ("Rom",), "Corinthians": ("Cor",), "Galatians": ("Gal",), "Ephesians": ("Eph",),
    "Philippians": ("Phil",), "Colossians": ("Col",), "Thessalonians": ("Thess",), "Timothy": ("Tim",),
    "Titus": ("Tit",), "Philemon": ("Phlm",), "Hebrews": ("Heb",), "James": ("Jas",), "Peter": ("Pet",),
    "Jude": (), "Revelation": ("Rev",),
}
# fmt: on
_BOOK_NAMES = {name: name for name in _BOOKS} | {short: name for name, shorts in _BOOKS.items() for short in shorts}
_NUMBERED = {
    "1": "First", "2": "Second", "3": "Third", "I": "First", "II": "Second", "III": "Third", "1st": "First",
    "2nd": "Second", "3rd": "Third", "First": "First", "Second": "Second", "Third": "Third",
}  # fmt: skip
_VERSE = rx(
    r"\b(?:(?P<n>[123]|I{1,3}|1st|2nd|3rd|First|Second|Third)\s)?(?P<book>"
    + "|".join(sorted(_BOOK_NAMES, key=len, reverse=True))
    + r")(?P<dot>\.)?\s(?P<ch>\d{1,3}):(?P<v>\d{1,3})(?:\s?(?:-|\u2013)\s?(?P<v2>\d{1,3}))?(?![\d:])"
)
"""A Bible reference, "John 3:16", "1 Cor. 13:4", "Ps. 46:10", "Genesis 1:1-3": the book in full and the chapter and
verse as numbers ("John three sixteen", "Psalm twenty-three, one to four"), never a clock time or a duration
(2026-11-20: "Ps. 46:10" had been "forty-six minutes and ten seconds")."""


_PERSON_BOOKS = frozenset({
    "Ruth", "Job", "John", "Mark", "Luke", "Peter", "James", "Jude", "Daniel", "Dan", "Joel", "Amos", "Esther", "Ezra",
    "Timothy", "Titus", "Matthew", "Matt", "Samuel", "Sam", "Jonah", "Micah", "Nahum", "Hosea", "Joshua", "Josh",
    "Kings", "Acts", "Numbers", "Judges", "Mal", "Phil", "Col", "Gal",
})  # fmt: skip
"""Books whose names are also names or words ("Ruth 4:00 shift", "Peter 10:05", "the Kings 3:2", "Phil 5:30"): a
reference only with evidence (2026-11-20, precision before recall)."""
_BIBLE_CUES = re.compile(
    r"\b(?:Bible|bible|verses?|chapters?|scriptures?|Scriptures?|Gospel|gospel|Psalms?|psalms?|sermon|"
    r"Testament|KJV|NIV|ESV|NRSV|NKJV|Lord|God|Jesus|Christ|church|pastor|preached|reading from)\b"
)
_TIME_AFTER = re.compile(r"\s?(?:[AaPp]\.?\s?[Mm]\b\.?|o'clock|hours?\b|sharp\b|shift|start|pickup|dinner|meeting|"
                         r"call|appointment|tomorrow|today|tonight)", re.IGNORECASE)  # fmt: skip
_PSALM = rx(r"\bPs[as]?\.\s(?P<n>\d{1,3})\b(?![:\d])")
"""A psalm by number alone, "Ps. 23": "Psalm twenty-three"."""


def verses(text: str) -> str:
    text = _PSALM.sub(lambda m: f"Psalm {cardinal(int(m['n']))}", text)
    if ":" not in text:
        return text

    def replace(match: re.Match[str]) -> str:
        book = _BOOK_NAMES[match["book"]]
        if match["dot"] is None and match["book"] != book and match["book"] not in {"Ps", "Mt", "Mk", "Lk", "Jn"}:
            return match[0]  # an abbreviation without its stop ("Sam 3:15" is more likely a name and a time)
        verse = match["v"]
        whole = match.string
        if verse.startswith("0") or (not match["v2"] and _TIME_AFTER.match(whole, match.end())):
            return match[0]  # "Peter 10:05", "Luke 6:00 pickup", "Ps 3:30 pm": a time
        if previous_word(whole, match.start()).lower() == "the":
            return match[0]  # "the Kings 3:2": a team and a score
        time_like = len(verse) == 2 and int(match["ch"]) <= 23
        if match["book"] in _PERSON_BOOKS and not match["n"] and not match["v2"] and time_like:
            window = whole[max(0, match.start() - 80) : match.end() + 60]
            if not _BIBLE_CUES.search(window) and len(_VERSE.findall(whole)) < 2:
                return match[0]  # a name before a time or a score, unless the text speaks of the Bible
        prefix = f"{_NUMBERED[match['n']]} " if match["n"] else ""
        reading = f"{prefix}{book} {cardinal(int(match['ch']))}"
        if match["v2"]:
            return reading + f", {cardinal(int(verse))} to {cardinal(int(match['v2']))}"
        return reading + f" {cardinal(int(verse))}"

    return _VERSE.sub(replace, text)
