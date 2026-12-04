"""Alternative written forms of a prompt, for acceptable readings the scoring normaliser cannot unify.

`spero.text.scoring.normalize_for_scoring` makes most readings of a prompt identical ("$3.50" and "three dollars
and fifty cents"), but some readings differ in words, not in spelling: an email read with "dot", a score "2-1" read
"two one", "$18.50" read "eighteen fifty", "Main St." read "Main Street", "8 a.m." read "eight in the morning".
For those, `reference_variants` writes the prompt out each acceptable way, and `score_best` scores a transcript
against every variant and keeps the best. The variants only ever add readings a US listener would accept, so the
best-variant error rate can only fall, and only for those spans.

Each rule marks a span of the prompt with its alternatives. Variants are the combinations of span choices, fewest
changes first, with duplicates (after normalisation) removed and the count capped at `MAX_VARIANTS`. When the
combinations exceed the cap, `score_best` chooses span by span instead (exact when spans are far enough apart not
to share an alignment, which is the usual case).
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from spero_tts.text.scoring import ErrorRates, normalize_for_scoring, score

__all__ = ["MAX_VARIANTS", "number_words", "reference_variants", "score_best"]

MAX_VARIANTS = 64

_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_SCALES = ((10**9, "billion"), (10**6, "million"), (1000, "thousand"))


def number_words(n: int) -> str:
    """US cardinal words for a non-negative integer, without "and": 1215 -> "one thousand two hundred fifteen"."""
    if n < 0:
        return "minus " + number_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + (f" {_ONES[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{_ONES[hundreds]} hundred" + (f" {number_words(rest)}" if rest else "")
    for size, name in _SCALES:
        if n >= size:
            high, rest = divmod(n, size)
            return f"{number_words(high)} {name}" + (f" {number_words(rest)}" if rest else "")
    raise AssertionError("unreachable")


def _digits_spoken(digits: str, zero: str) -> str:
    return " ".join(zero if d == "0" else _ONES[int(d)] for d in digits)


def _pair_words(n: int) -> str:
    """How a 2-digit cents or minutes group is said after a whole number: 5 -> "oh five", 50 -> "fifty"."""
    return f"oh {_ONES[n]}" if 0 < n < 10 else number_words(n)


@dataclass(frozen=True, slots=True)
class _Span:
    start: int
    end: int
    options: tuple[str, ...]
    """Replacements for text[start:end]; the original is always the first choice and is not listed."""


_Rule = Callable[[str], Iterator[_Span]]

_TLD = (
    "com|org|net|edu|gov|mil|io|ai|co|us|uk|ca|app|dev|info|biz|tv|me|ly|fm|health|dental|clinic|care|test|"
    "shop|store|xyz|tech|online|site|page|link|cloud|news|blog|travel"
)
_EMAIL = re.compile(r"(?<![\w.+-])([A-Za-z0-9][\w.+-]*)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:" + _TLD + r"))\b")
_URL = re.compile(
    r"(?<![\w@./-])((?:https?://)?(?:www\.)?[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:"
    + _TLD
    + r"))\b((?:/[\w\-.~%]*[\w\-~%/])*)",
    re.IGNORECASE,
)

# Reverse-direction spoken addresses: emails, URLs, localhost:port, and dotted IPv4 read with "dot"/"at"/"slash".
_SPOKEN_DIGIT_WORD = r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|\d+)"
_SPOKEN_LABEL = r"[A-Za-z0-9]+(?:\s+dash\s+[A-Za-z0-9]+)*"
_SPOKEN_HOST = r"(?:" + _SPOKEN_LABEL + r"\s+dot\s+)+(?:" + _TLD + r")\b"
_SPOKEN_PATH_SEG = (
    r"(?:"
    + _SPOKEN_DIGIT_WORD
    + r"(?:\s+"
    + _SPOKEN_DIGIT_WORD
    + r")*(?:\s+(?:dash|underscore|dot)\s+[A-Za-z0-9]+)*"
    + r"|[A-Za-z0-9]+(?:\s+"
    + _SPOKEN_DIGIT_WORD
    + r")*(?:\s+(?:dash|underscore|dot)\s+[A-Za-z0-9]+)*"
    + r")"
)
_SPOKEN_QUERY_VAL = (
    r"(?:" + _SPOKEN_DIGIT_WORD + r"(?:\s+" + _SPOKEN_DIGIT_WORD + r")*|[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)"
)
_SPOKEN_QUERY = (
    r"\s+question\s+mark\s+[A-Za-z0-9]+\s+equals\s+"
    + _SPOKEN_QUERY_VAL
    + r"(?:\s+(?:and|ampersand)\s+[A-Za-z0-9]+\s+equals\s+"
    + _SPOKEN_QUERY_VAL
    + r")*"
)
_SPOKEN_URL = re.compile(
    r"\b((?:(?:[Ww]\s+[Ww]\s+[Ww]|www)\s+dot\s+)?"
    + _SPOKEN_HOST
    + r"(?:\s+slash\s+"
    + _SPOKEN_PATH_SEG
    + r")*(?:"
    + _SPOKEN_QUERY
    + r")?)",
    re.IGNORECASE,
)
_SPOKEN_LOCAL_EMAIL = re.compile(
    r"\b([A-Za-z0-9]+(?:\s+(?:dot|dash|underscore|plus)\s+[A-Za-z0-9]+)*)\s+at\s+("
    + _SPOKEN_HOST
    + r")(?!\s+slash\b)",
    re.IGNORECASE,
)
_SPOKEN_LOCALHOST = re.compile(
    r"\b(localhost)\s+colon\s+(" + _SPOKEN_DIGIT_WORD + r"(?:\s+" + _SPOKEN_DIGIT_WORD + r"){1,4})\b",
    re.IGNORECASE,
)
_OCTET_WORDS = (
    r"(?:\d{1,3}|(?:(?:one|two)\s+(?:hundred(?:\s+and)?\s+)?)?"
    r"(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[-\s](?:one|two|three|four|five|six|seven|eight|nine))?"
    r"|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
    r"|(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)(?:\s+(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)){0,2}))"
)
_SPOKEN_IPV4 = re.compile(
    r"\b(" + _OCTET_WORDS + r")\s+dot\s+(" + _OCTET_WORDS + r")\s+dot\s+(" + _OCTET_WORDS + r")\s+dot\s+("
    + _OCTET_WORDS
    + r")\b",
    re.IGNORECASE,
)

_OCTET_ONES = {
    "zero": 0,
    "oh": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_OCTET_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}


def _parse_octet(phrase: str) -> int | None:
    s = phrase.strip().lower()
    if s.isdigit():
        val = int(s)
        return val if 0 <= val <= 255 else None
    tokens = [t for t in re.split(r"[\s-]+", s) if t and t != "and"]
    if not tokens:
        return None
    # "one hundred [ninety two]" / "two hundred [five]"
    if len(tokens) >= 2 and tokens[1] == "hundred":
        if tokens[0] not in ("one", "two"):
            return None
        rest = _parse_octet(" ".join(tokens[2:])) if len(tokens) > 2 else 0
        if rest is None or rest >= 100:
            return None
        val = _OCTET_ONES[tokens[0]] * 100 + rest
        return val if 0 <= val <= 255 else None
    # Single token: "zero", "ten", "sixteen", "twenty"
    if len(tokens) == 1:
        if tokens[0] in _OCTET_ONES:
            return _OCTET_ONES[tokens[0]]
        if tokens[0] in _OCTET_TENS:
            return _OCTET_TENS[tokens[0]]
        return None
    # Two tokens: "fifty three" or "one thirteen" or "two fifty" or "one nine"
    if len(tokens) == 2:
        a, b = tokens
        if a in _OCTET_TENS and b in _OCTET_ONES and _OCTET_ONES[b] < 10:
            return _OCTET_TENS[a] + _OCTET_ONES[b]
        if a in ("one", "two"):
            if b in _OCTET_ONES and 10 <= _OCTET_ONES[b] <= 19:
                val = _OCTET_ONES[a] * 100 + _OCTET_ONES[b]
                return val if val <= 255 else None
            if b in _OCTET_TENS:
                val = _OCTET_ONES[a] * 100 + _OCTET_TENS[b]
                return val if val <= 255 else None
            if b in _OCTET_ONES and _OCTET_ONES[b] < 10:
                return _OCTET_ONES[a] * 10 + _OCTET_ONES[b]
        if a in _OCTET_ONES and _OCTET_ONES[a] < 10 and b in _OCTET_ONES and _OCTET_ONES[b] < 10:
            return _OCTET_ONES[a] * 10 + _OCTET_ONES[b]
        return None
    # Three tokens: "one ninety two", "two oh three", "one nine two"
    if len(tokens) == 3 and tokens[0] in ("one", "two"):
        a, b, c = tokens
        if b in _OCTET_TENS and c in _OCTET_ONES and _OCTET_ONES[c] < 10:
            val = _OCTET_ONES[a] * 100 + _OCTET_TENS[b] + _OCTET_ONES[c]
            return val if val <= 255 else None
        if b in _OCTET_ONES and _OCTET_ONES[b] < 10 and c in _OCTET_ONES and _OCTET_ONES[c] < 10:
            val = _OCTET_ONES[a] * 100 + _OCTET_ONES[b] * 10 + _OCTET_ONES[c]
            return val if val <= 255 else None
    return None


def _unwrite_spoken_url(text: str) -> str:
    out = re.sub(r"^(?:[Ww]\s+[Ww]\s+[Ww]|www)\s+dot\s+", "www.", text, flags=re.IGNORECASE)
    out = re.sub(r"\s+question\s+mark\s+", "?", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+equals\s+", "=", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+ampersand\s+", "&", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+slash\s+", "/", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+dot\s+", ".", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+dash\s+", "-", out, flags=re.IGNORECASE)
    out = re.sub(r"\s+underscore\s+", "_", out, flags=re.IGNORECASE)
    return out


def _unwrite_spoken_email(local: str, host: str) -> tuple[str, ...]:
    w_host = re.sub(r"\s+dot\s+", ".", host, flags=re.IGNORECASE)
    w_host = re.sub(r"\s+dash\s+", "-", w_host, flags=re.IGNORECASE)
    w_local = re.sub(r"\s+dot\s+", ".", local, flags=re.IGNORECASE)
    w_local = re.sub(r"\s+dash\s+", "-", w_local, flags=re.IGNORECASE)
    w_local = re.sub(r"\s+underscore\s+", "_", w_local, flags=re.IGNORECASE)
    w_local = re.sub(r"\s+plus\s+", "+", w_local, flags=re.IGNORECASE)
    opts = [f"{w_local}@{w_host}", f"{local} at {w_host}"]
    return tuple(dict.fromkeys(opts))


def _speak_address(text: str, *, dots: bool, slashes: bool) -> str:
    out = text
    out = re.sub(r"^https?://", "", out, flags=re.IGNORECASE)
    out = re.sub(r"^www\.", "w w w.", out, flags=re.IGNORECASE)
    if dots:
        out = out.replace(".", " dot ")
    if slashes:
        out = out.replace("/", " slash ")
    out = out.replace("@", " at ").replace("_", " underscore ").replace("+", " plus ")
    if dots:
        out = out.replace("-", " dash ")
    return " ".join(out.split())


def _addresses(text: str) -> Iterator[_Span]:
    for m in _EMAIL.finditer(text):
        yield _Span(m.start(), m.end(), (_speak_address(m[0], dots=True, slashes=True),))
    for m in _URL.finditer(text):
        address = m[0]
        options = {
            _speak_address(address, dots=dots, slashes=slashes)
            for dots, slashes in ((True, True), (True, False), (False, True))
        }
        if re.match(r"https?://", address, re.IGNORECASE):
            options.add(re.sub(r"^https?://", "", address, flags=re.IGNORECASE))
        yield _Span(m.start(), m.end(), tuple(sorted(options)))


def _spoken_addresses(text: str) -> Iterator[_Span]:
    """Reverse-direction variants for spoken emails, URLs, localhost ports, and dotted IPv4."""
    taken: list[tuple[int, int]] = []
    # Spoken URLs with explicit URL cues (www / slash / question mark) win over email regex.
    for m in _SPOKEN_URL.finditer(text):
        raw = m[0]
        if re.search(r"(?:^(?:[Ww]\s+[Ww]\s+[Ww]|www)\s+dot\s+|\bslash\b|\bquestion\s+mark\b)", raw, re.IGNORECASE):
            written = _unwrite_spoken_url(raw)
            if written != raw:
                taken.append((m.start(), m.end()))
                yield _Span(m.start(), m.end(), (written,))
    # Spoken emails: "<local> at <host> dot <tld>"
    for m in _SPOKEN_LOCAL_EMAIL.finditer(text):
        if any(not (m.end() <= s or m.start() >= e) for s, e in taken):
            continue
        opts = _unwrite_spoken_email(m[1], m[2])
        taken.append((m.start(), m.end()))
        yield _Span(m.start(), m.end(), opts)
    # Bare spoken domains without slash/www/at (e.g. "status dot example dot com")
    for m in _SPOKEN_URL.finditer(text):
        if any(not (m.end() <= s or m.start() >= e) for s, e in taken):
            continue
        written = _unwrite_spoken_url(m[0])
        if written != m[0]:
            taken.append((m.start(), m.end()))
            yield _Span(m.start(), m.end(), (written,))
    # Spoken localhost:port
    for m in _SPOKEN_LOCALHOST.finditer(text):
        if any(not (m.end() <= s or m.start() >= e) for s, e in taken):
            continue
        taken.append((m.start(), m.end()))
        yield _Span(m.start(), m.end(), (f"{m[1]}:{m[2]}",))
    # Spoken dotted IPv4
    for m in _SPOKEN_IPV4.finditer(text):
        if any(not (m.end() <= s or m.start() >= e) for s, e in taken):
            continue
        octets = [_parse_octet(m[i]) for i in (1, 2, 3, 4)]
        if all(o is not None for o in octets):
            written = ".".join(str(o) for o in octets)
            taken.append((m.start(), m.end()))
            yield _Span(m.start(), m.end(), (written,))


# 3 digits, dash, 4 digits: a 7-digit phone number (scoring joins the digits) or a range of two numbers.
_THREE_FOUR = re.compile(r"(?<![\w.$-])(?<![\d)][\s.-])(\d{3})-(\d{4})(?![\w-]|[.,]\d)")


def _three_four(text: str) -> Iterator[_Span]:
    for m in _THREE_FOUR.finditer(text):
        a, b = m[1], m[2]
        yield _Span(m.start(), m.end(), (f"{a} to {b}", f"{_digits_spoken(a, 'oh')} {_digits_spoken(b, 'oh')}"))


_NUMBER = r"\d+(?:\.\d+)?"
_MONEY_RANGE = re.compile(
    r"\$(" + _NUMBER + r")\s?[-\N{EN DASH}]\s?(\$?)(" + _NUMBER + r")(\s?(?:thousand|million|billion|trillion)\b)?"
)
_DECIMAL_RANGE = re.compile(
    r"(?<![\w.$-])(" + _NUMBER + r")\s?[-\N{EN DASH}]\s?(" + _NUMBER + r")(?![\w-]|[.,]\d)(?=\s?[A-Za-z%])"
)


def _ranges(text: str) -> Iterator[_Span]:
    for m in _MONEY_RANGE.finditer(text):
        low, high, scale = m[1], m[3], (m[4] or "").strip()
        scaled = f" {scale}" if scale else ""
        yield _Span(
            m.start(),
            m.end(),
            (f"${low}{scaled} to ${high}{scaled}", f"{low} to {high}{scaled} dollars", f"${low} to {high}{scaled}"),
        )
    for m in _DECIMAL_RANGE.finditer(text):
        if "." in m[1] or "." in m[2]:  # integer ranges are already read "a to b" by the normaliser
            yield _Span(m.start(), m.end(), (f"{m[1]} to {m[2]}",))


_SCORE = re.compile(r"(?<![\w.$/-])(\d{1,2})\s?[-\N{EN DASH}\N{EM DASH}]\s?(\d{1,2})(?![\w/-]|[.,]\d)")
_SPORTS_CUE = re.compile(
    r"\b(?:score[sd]?|scoreboard|scoreline|lead|leads|led|leading|win|wins|won|winning|beat|beats|victory|defeat|"
    r"tied|tie|ties|draw|final|game|match|half|halftime|inning|quarter|period|goal|goals|trail|trails|trailing|"
    r"edged?|series|set|sets|up|down|nil)\b",
    re.IGNORECASE,
)


def _score_readings(a: int, b: int) -> tuple[str, ...]:
    wa, wb = number_words(a), number_words(b)
    out = [f"{wa} {wb}", f"{wa} to {wb}"]
    if a == b:
        out += [f"{wa} all", f"{wa} apiece"]
    if a == b == 0:
        out += ["nothing nothing", "nothing to nothing", "nil nil", "zero zero", "zero to zero"]
    elif b == 0:
        out += [f"{wa} nothing", f"{wa} to nothing", f"{wa} nil", f"{wa} zero"]
    elif a == 0:
        out += [f"nothing {wb}", f"nothing to {wb}", f"zero {wb}"]
    return tuple(dict.fromkeys(out))


def _scores(text: str) -> Iterator[_Span]:
    for m in _SCORE.finditer(text):
        start = max(text.rfind(". ", 0, m.start()), text.rfind("! ", 0, m.start()), 0)
        ends = [i for i in (text.find(". ", m.end()), text.find("! ", m.end())) if i >= 0]
        if "\N{EN DASH}" in m[0] or _SPORTS_CUE.search(text[start : min(ends, default=len(text))]):
            yield _Span(m.start(), m.end(), _score_readings(int(m[1]), int(m[2])))


_ABBREVIATIONS = {
    re.compile(r"\bSt\.(?=\s|$)|\bSt\b(?=\s+[A-Z])"): ("Street", "Saint"),
    re.compile(r"\bDr\.(?=\s|$)|\bDr\b(?=\s+[A-Z])"): ("Drive", "Doctor"),
    re.compile(r"\bRd\.(?=\s|$)"): ("Road",),
    re.compile(r"\bLn\.(?=\s|$)"): ("Lane",),
    re.compile(r"\bSte\.(?=\s|$)"): ("Suite",),
}


def _abbreviations(text: str) -> Iterator[_Span]:
    for pattern, options in _ABBREVIATIONS.items():
        for m in pattern.finditer(text):
            yield _Span(m.start(), m.end(), options)


_SCALE_AFTER = re.compile(r"\s?(?:thousand|million|billion|trillion|[kKmMbB]n?)\b")
_DOLLARS_CENTS = re.compile(r"\$(\d{1,3}(?:,\d{3})*|\d+)\.(\d{2})(?!\d)")


def _money(text: str) -> Iterator[_Span]:
    for m in _DOLLARS_CENTS.finditer(text):
        if _SCALE_AFTER.match(text, m.end()) or m[2] == "00":
            continue
        dollars, cents = int(m[1].replace(",", "")), int(m[2])
        spoken = f"{number_words(dollars)} {_pair_words(cents)}"
        yield _Span(
            m.start(),
            m.end(),
            (spoken, f"{m[1].replace(',', '')}.{m[2]}", f"{number_words(dollars)} dollars {_pair_words(cents)}"),
        )


_MERIDIEM_TIME = re.compile(r"(?<![\d:.])(\d{1,2})(?::([0-5]\d))?\s?([AaPp])\.?\s?[Mm]\.?(?![A-Za-z])")


def _day_parts(hour: int, meridiem: str) -> tuple[str, ...]:
    if meridiem == "a":
        return ("at night",) if hour == 12 or hour < 4 else ("in the morning",)
    if hour == 12 or hour < 5:
        return ("in the afternoon",)
    if hour < 8:
        return ("in the evening",)
    return ("at night", "in the evening")


def _times(text: str) -> Iterator[_Span]:
    for m in _MERIDIEM_TIME.finditer(text):
        hour, minutes = int(m[1]), m[2]
        if not 1 <= hour <= 12:
            continue
        clock = f"{hour}:{minutes}" if minutes and minutes != "00" else str(hour)
        yield _Span(m.start(), m.end(), tuple(f"{clock} {part}" for part in _day_parts(hour, m[3].lower())))


_BARE_CLOCK = re.compile(r"(?<![\d:.$])(\d{1,2}):([0-5]\d)(?!\d)(?!\s?[AaPp]\.?\s?[Mm]\b)")
_AROUND_THE_CLOCK = re.compile(r"(?<![\w/])24\s?/\s?7(?![\w/])")
_DIGIT_GROUPS = re.compile(r"(?<![\w.$-])\d+(?:-\d+){2,}(?![\w-]|[.,]\d)")


def _clock_and_codes(text: str) -> Iterator[_Span]:
    for m in _BARE_CLOCK.finditer(text):  # Whisper writes a bare "five thirty" as "5.30"
        yield _Span(m.start(), m.end(), (f"{int(m[1])}.{m[2]}",))
    for m in _AROUND_THE_CLOCK.finditer(text):  # and "twenty-four seven" as "24-7"
        yield _Span(m.start(), m.end(), ("24-7", "twenty-four seven"))
    for m in _DIGIT_GROUPS.finditer(text):  # a code read digit by digit is regrouped freely: "448-2917-03"
        yield _Span(m.start(), m.end(), (m[0].replace("-", ""),))


_ZERO_GROUP = re.compile(r"(?<![\d.,:$])(0\d+)(?![\d]|[.,]\d)")


def _leading_zeros(text: str) -> Iterator[_Span]:
    for m in _ZERO_GROUP.finditer(text):
        digits = m[1]
        gap = " " if m.start() and text[m.start() - 1].isalpha() else ""  # "B04" -> "B oh four"
        yield _Span(m.start(), m.end(), tuple(gap + _digits_spoken(digits, zero) for zero in ("oh", "zero")))


_SPOKEN_FRAC_UNIT = re.compile(
    r"\b((?:(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|\d+)\s+)?"
    r"(?:half|halves|quarter|quarters|third|thirds|fourth|fourths|fifth|fifths|sixth|sixths|"
    r"eighth|eighths|tenth|tenths|twelfth|twelfths|sixteenth|sixteenths))\s+(?:of\s+)?an?\s+([A-Za-z]+)\b",
    re.IGNORECASE,
)


def _spoken_fractions(text: str) -> Iterator[_Span]:
    for m in _SPOKEN_FRAC_UNIT.finditer(text):
        yield _Span(m.start(), m.end(), (f"{m[1]} {m[2]}",))


# Earlier rules win where spans overlap: an email's digits are not a range, a URL's dots are not decimals.
_RULES: tuple[_Rule, ...] = (
    _addresses,
    _spoken_addresses,
    _ranges,
    _three_four,
    _scores,
    _money,
    _times,
    _clock_and_codes,
    _abbreviations,
    _spoken_fractions,
    _leading_zeros,
)


def _spans(text: str) -> list[_Span]:
    taken: list[_Span] = []
    for rule in _RULES:
        for span in rule(text):
            if all(span.end <= t.start or span.start >= t.end for t in taken):
                taken.append(span)
    return sorted(taken, key=lambda s: s.start)


def _render(text: str, spans: Sequence[_Span], choice: Sequence[int]) -> str:
    pieces: list[str] = []
    at = 0
    for span, pick in zip(spans, choice, strict=True):
        pieces.append(text[at : span.start])
        pieces.append(text[span.start : span.end] if pick == 0 else span.options[pick - 1])
        at = span.end
    pieces.append(text[at:])
    return "".join(pieces)


def _choices(spans: Sequence[_Span]) -> Iterator[tuple[int, ...]]:
    """Every combination of span choices, fewest changed spans first."""
    n = len(spans)
    for changed in range(n + 1):
        for which in itertools.combinations(range(n), changed):
            for picks in itertools.product(*(range(1, len(spans[i].options) + 1) for i in which)):
                choice = [0] * n
                for i, pick in zip(which, picks, strict=True):
                    choice[i] = pick
                yield tuple(choice)


def reference_variants(text: str, max_variants: int = MAX_VARIANTS) -> list[str]:
    """The prompt first, then its acceptable rewritings, distinct after normalisation, at most `max_variants`."""
    spans = _spans(text)
    seen: set[str] = set()
    out: list[str] = []
    for choice in _choices(spans):
        variant = " ".join(_render(text, spans, choice).split())
        key = normalize_for_scoring(variant)
        if key in seen:
            continue
        seen.add(key)
        out.append(text if not any(choice) else variant)
        if len(out) >= max_variants:
            break
    return out


def _rank(rates: ErrorRates) -> tuple[int, int, float]:
    return rates.word_errors, rates.char_errors, rates.wer


def _score_best_single(reference: str, hypothesis: str, max_variants: int = MAX_VARIANTS) -> tuple[ErrorRates, str]:
    spans = _spans(reference)
    combinations = math.prod(len(s.options) + 1 for s in spans)
    if combinations <= max_variants:
        candidates = reference_variants(reference, max_variants)
        scored = [(score(variant, hypothesis), variant) for variant in candidates]
        return min(scored, key=lambda item: _rank(item[0]))
    # Too many combinations: choose each span's reading in turn, holding the others, until nothing improves.
    choice = [0] * len(spans)
    best = score(reference, hypothesis)
    best_text = reference
    for _ in range(2):
        improved = False
        for i, span in enumerate(spans):
            for pick in range(1, len(span.options) + 1):
                trial = choice.copy()
                trial[i] = 0 if trial[i] == pick else pick
                text = " ".join(_render(reference, spans, trial).split())
                rates = score(text, hypothesis)
                if _rank(rates) < _rank(best):
                    best, best_text, choice, improved = rates, text, trial, True
        if not improved:
            break
    return best, best_text


def score_best(
    reference: str,
    hypothesis: str,
    max_variants: int = MAX_VARIANTS,
    written_ref: str | None = None,
) -> tuple[ErrorRates, str]:
    """Error rates of `hypothesis` against the best-matching reading of `reference`, and that reading.

    Ties go to the earlier variant, so the prompt as written wins when nothing scores better. When `written_ref` is
    supplied alongside a normalised spoken `reference`, `hypothesis` is scored against both so ASR inverse text
    normalisation can match the written source while verbatim ASR matches the normalised spoken form.
    """
    best, best_text = _score_best_single(reference, hypothesis, max_variants)
    if written_ref is None or written_ref == reference or (best.word_errors == 0 and best.char_errors == 0):
        return best, best_text
    alt, alt_text = _score_best_single(written_ref, hypothesis, max_variants)
    if _rank(alt) < _rank(best):
        return alt, alt_text
    return best, best_text
