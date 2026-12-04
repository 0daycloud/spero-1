"""Number words for US English: cardinals, ordinals, decimals, digit strings, years, decades, fractions and roman
numerals. Pure functions on strings and integers; the passes that decide which reading a number gets live in
`spero.text.normalise.core` and the modules it lists (quantities, timeparts, codes, web, words).

US conventions (docs/normaliser.md §2):
- cardinals have no "and" and hyphenate 21-99: 1,215 is "one thousand two hundred fifteen", 42 is "forty-two";
- years are read in pairs ("nineteen eighty-four", "nineteen oh five", "twenty twenty-six"), except 2000-2009
  ("two thousand seven") and round thousands;
- digit strings say "zero" for 0, except where US speech says "oh" (phone numbers, times, nominal numbers);
- nominal numbers (rooms, flights, models, addresses) are read in pairs: 204 is "two oh four", 747 "seven forty-seven",
  1523 "fifteen twenty-three".
"""

from __future__ import annotations

import re

__all__ = [
    "cardinal",
    "decade",
    "decimal",
    "digits",
    "fraction",
    "nominal",
    "number",
    "ordinal",
    "plural_word",
    "roman_value",
    "two_digit_tail",
    "year",
]

ONES = (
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
TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
SCALES = (
    (10**15, "quadrillion"),
    (10**12, "trillion"),
    (10**9, "billion"),
    (10**6, "million"),
    (10**3, "thousand"),
)
MAX_CARDINAL = 10**18 - 1
"""Above this a number is read digit by digit."""

_ORDINAL_WORDS = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}
_LAST_WORD = re.compile(r"[a-z]+$")


def cardinal(n: int) -> str:
    """US cardinal words: 1215 -> "one thousand two hundred fifteen", -7 -> "minus seven"."""
    if n < 0:
        return "minus " + cardinal(-n)
    if n > MAX_CARDINAL:
        return digits(str(n))
    if n < 20:
        return ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return TENS[tens] + (f"-{ONES[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{ONES[hundreds]} hundred" + (f" {cardinal(rest)}" if rest else "")
    for size, name in SCALES:
        if n >= size:
            high, rest = divmod(n, size)
            return f"{cardinal(high)} {name}" + (f" {cardinal(rest)}" if rest else "")
    raise AssertionError("unreachable")


def _ordinal_word(word: str) -> str:
    if word in _ORDINAL_WORDS:
        return _ORDINAL_WORDS[word]
    if word.endswith("y"):
        return word[:-1] + "ieth"
    return word + "th"


def ordinal(n: int) -> str:
    """US ordinal words: 1 -> "first", 22 -> "twenty-second", 100 -> "one hundredth"."""
    words = cardinal(n)
    match = _LAST_WORD.search(words)
    assert match is not None
    return words[: match.start()] + _ordinal_word(match[0])


def plural_word(words: str) -> str:
    """The plural of a number phrase's last word: "nineteen ninety" -> "nineteen nineties", "six" -> "sixes"."""
    match = _LAST_WORD.search(words)
    if match is None:
        return words
    word = match[0]
    if word.endswith("y"):
        plural = word[:-1] + "ies"
    elif word.endswith(("x", "s")):
        plural = word + "es"
    else:
        plural = word + "s"
    return words[: match.start()] + plural


def digits(text: str, zero: str = "zero") -> str:
    """Digit by digit: "0147" -> "zero one four seven" (or "oh one four seven" with zero="oh")."""
    return " ".join(zero if d == "0" else ONES[int(d)] for d in text if d.isdecimal())


def two_digit_tail(pair: str) -> str:
    """A two-digit group said after a leading number: "05" -> "oh five", "47" -> "forty-seven", "00" -> ""."""
    value = int(pair)
    if value == 0:
        return ""
    if pair[0] == "0":
        return f"oh {ONES[value]}"
    return cardinal(value)


def nominal(text: str) -> str:
    """A number used as a name (room, flight, model, route, street address), read the US way in pairs:
    "7" -> "seven", "07" -> "oh seven", "204" -> "two oh four", "747" -> "seven forty-seven", "300" -> "three
    hundred", "1523" -> "fifteen twenty-three", "1600" -> "sixteen hundred", "2000" -> "two thousand". Five digits
    or more, or a leading zero on three or more, are read digit by digit."""
    if not text.isdecimal():
        raise ValueError(f"not a digit string: {text!r}")
    if len(text) <= 2:
        if len(text) == 2 and text[0] == "0":
            return f"oh {ONES[int(text[1])]}"
        return cardinal(int(text))
    if text[0] == "0" or len(text) > 4:
        return digits(text, zero="oh")
    if len(text) == 3:
        head, tail = ONES[int(text[0])], text[1:]
        return f"{head} hundred" if tail == "00" else f"{head} {two_digit_tail(tail)}"
    return year(int(text))


def year(n: int) -> str:
    """A year, US style: 1984 "nineteen eighty-four", 1905 "nineteen oh five", 1900 "nineteen hundred", 2000 "two
    thousand", 2007 "two thousand seven", 2010 "twenty ten", 2026 "twenty twenty-six". Below 1000, a cardinal."""
    if n < 1000 or n > 9999:
        return cardinal(n)
    if n % 1000 == 0:
        return cardinal(n)
    if 2000 < n < 2010:
        return f"two thousand {ONES[n - 2000]}"
    high, low = divmod(n, 100)
    if low == 0:
        return f"{cardinal(high)} hundred"
    if low < 10:
        return f"{cardinal(high)} oh {ONES[low]}"
    return f"{cardinal(high)} {cardinal(low)}"


def decade(n: int) -> str:
    """A decade or century written with "s": 1990 -> "nineteen nineties", 1900 -> "nineteen hundreds", 2000 ->
    "two thousands", 90 -> "nineties"."""
    if n < 100:
        return plural_word(cardinal(n)) if n else "hundreds"
    return plural_word(year(n))


def number(text: str) -> str:
    """Words for a written number: "1,234" -> cardinal, "3.14" -> "three point one four", ".5" -> "point five". A
    run of seven or more digits without separators, or of two or more with a leading zero, is read digit by digit
    (an identifier, not a quantity)."""
    if "." in text:
        return decimal(text)
    plain = text.replace(",", "")
    if not plain.isdecimal():
        raise ValueError(f"not a number: {text!r}")
    if "," not in text and (len(plain) >= 7 or (len(plain) >= 2 and plain[0] == "0")):
        return digits(plain)
    return cardinal(int(plain))


def decimal(text: str) -> str:
    """ "3.14" -> "three point one four", "0.5" -> "zero point five", ".75" -> "point seven five"."""
    whole, _, fraction = text.partition(".")
    whole = whole.replace(",", "")
    head = cardinal(int(whole)) if whole else ""
    tail = digits(fraction)
    if not tail:
        return head
    return f"{head} point {tail}".strip()


_DENOMINATORS = {2: ("half", "halves"), 4: ("quarter", "quarters")}


def fraction(numerator: int, denominator: int) -> str:
    """ "1/2" -> "one half", "3/4" -> "three quarters", "2/3" -> "two thirds", "5/8" -> "five eighths"."""
    if denominator in _DENOMINATORS:
        singular, plural = _DENOMINATORS[denominator]
    else:
        singular = ordinal(denominator)
        plural = plural_word(singular)
    return f"{cardinal(numerator)} {singular if numerator == 1 else plural}"


_ROMAN_VALUES = (
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
)


def _to_roman(n: int) -> str:
    out = []
    for value, symbol in _ROMAN_VALUES:
        count, n = divmod(n, value)
        out.append(symbol * count)
    return "".join(out)


def roman_value(text: str) -> int | None:
    """The value of a canonical roman numeral ("XVII" -> 17), or None when the text is not one ("IIII", "IL")."""
    if not text or any(c not in "MDCLXVI" for c in text):
        return None
    total, previous = 0, 0
    for symbol in reversed(text):
        value = dict((s, v) for v, s in _ROMAN_VALUES if len(s) == 1)[symbol]
        total += -value if value < previous else value
        previous = max(previous, value)
    if total <= 0 or total >= 4000 or _to_roman(total) != text:
        return None
    return total
