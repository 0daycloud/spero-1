"""Quantities: phone numbers, money, percentages, fractions, units and temperatures, math, ranges and signs.

US conventions (docs/normaliser.md §2):
- phone numbers are read digit by digit in their groups, with "oh" for zero: "(312) 555-0147" is "three one two,
  five five five, oh one four seven";
- "$3.50" is "three dollars and fifty cents", "$1.5 million" "one point five million dollars", "£3.50" "three pounds
  and fifty pence", "$0.99" "ninety-nine cents";
- "5-10%" is "five to ten percent", "-2%" "minus two percent";
- "1/2" is "one half", "1 1/2 cups" "one and a half cups", "1/2 tsp" "half a teaspoon", "3/4 cup" "three quarters of
  a cup"; "130/80" is "one thirty over eighty"; a slash that cannot be a fraction but can be a date is a date;
- units take the plural except after exactly 1: "1 km" is "one kilometer", "1.5 km" "one point five kilometers";
  a hyphenated unit is an adjective, "a 5-km run" is "a five-kilometer run"; "-40 °F" (hyphen or minus sign) is
  "minus forty degrees Fahrenheit"; "5'11\"" is "five foot eleven";
- "2+2=4" is "two plus two equals four", "x^2" "x squared";
- "5-10" and "3-1" are "five to ten" and "three to one".
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable
from functools import cache

from spero_tts.text.normalise.codes import document_number
from spero_tts.text.normalise.context import STARTERS, ends_sentence, next_word, previous_words
from spero_tts.text.normalise.frozen import Rule, keep, named, pending, rx
from spero_tts.text.normalise.lexicon import Currency, Unit, lexicon
from spero_tts.text.normalise.numbers import ONES as ONES_WORDS
from spero_tts.text.normalise.numbers import (
    cardinal,
    digits,
    fraction,
    nominal,
    number,
    ordinal,
    two_digit_tail,
    year,
)
from spero_tts.text.normalise.timeparts import MONTHS, valid_date
from spero_tts.text.normalise.wordlist import is_word

_LOWER_WORD_AFTER = rx(r"\s+([a-z]+)")
_WORD_AFTER_ANY = re.compile(r"\s+([A-Za-z]+)")


def read_code(code: str) -> str:
    from spero_tts.text.normalise.codes import read_code as read

    return read(code)


__all__ = [
    "digit_groups",
    "fractions",
    "math",
    "money",
    "percentages",
    "phones",
    "ranges",
    "signs",
    "units",
]

NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
_DASH = r"(?:-|\u2013)"
_MINUS = "\\-\u2212"
"""A hyphen-minus or a minus sign, escaped for use inside a character class."""


def _words(text: str) -> str:
    """Words for a written number (cardinal, decimal or a digit string)."""
    return number(text)


def _money_words(text: str) -> str:
    """An amount of money is a quantity, never a digit string: "$18925000" is eighteen million and more."""
    plain = text.replace(",", "")
    return cardinal(int(plain)) if plain.isdecimal() else number(text)


# fmt: off
_NOT_A_NOUN = frozenset({
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for", "from", "by", "with", "per", "each", "more",
    "less", "than", "worth", "plus", "off", "is", "was", "are", "were", "will", "would", "could", "if", "but",
    "so", "that", "this", "it", "as", "nor", "yet", "too", "then", "now", "here", "there", "every", "apiece",
})
# fmt: on
_NEXT_WORD = rx(r"[ \t]+([a-z][a-z'-]*)\b")


_DETERMINERS = frozenset({"a", "an", "the", "this", "that", "our", "your", "his", "her", "their", "my", "its"})


def _modifies_noun(text: str, start: int, end: int) -> bool:
    """Whether an amount sits between "a"/"an" and the noun it describes ("a $20 bill", "a 3.5 mm plug"): then US
    speech says the unit in the singular ("a twenty dollar bill", "a three point five millimeter plug")."""
    before = previous_words(text, start, 1)
    if not before or before[-1].lower() not in _DETERMINERS:
        return False
    following = _NEXT_WORD.match(text, end)
    return following is not None and following[1] not in _NOT_A_NOUN


# --- phone numbers ---------------------------------------------------------------------------------------------------

_PHONE_10 = rx(
    r"(?<![\w+-])(?:(?P<plus>\+)?(?P<cc>1)[\s.-]?)?(?:\((?P<a1>\d{3})\)[\s-]?|(?P<a2>\d{3})[\s.-])"
    r"(?P<ex>\d{3})[\s.-](?P<line>\d{4})(?![\w-]|\.\d)"
    r"(?:,?\s?(?:x|ext\.?|extension)\s?(?P<ext>\d{1,5})\b)?"
)
_PHONE_7 = rx(r"(?<![\w-])(?P<ex>\d{3})-(?P<line>\d{4})(?![\w-]|\.\d)")
_INTERNATIONAL = rx(r"(?<![\w+])\+(\d{1,3})((?:[\s.-]\d{1,6}){2,5})(?![\w-]|\.\d)")
"""A number with its country code ("+44 7700 900123": a UK mobile's six-digit group read too, 2026-11-20)."""
_INTERNATIONAL_00 = rx(r"(?<![\w+.,-])00([1-9]\d{0,2})((?:[\s.-]\d{1,6}){2,5})(?![\w-]|\.\d)")
"""The same with the "00" international prefix ("0044 20 7946 0958"), read "oh oh" and the digits."""
_KEYPAD = rx(r"(?<![\w#.,$-])(\d{1,16})#(?![\w#])")
"""Digits keyed before the pound key ("enter 481907#"): read one by one, then "pound"."""
_STAR_CODE = rx(r"(?<![\w*#])\*(\d{2,3})\b(?!\*)")
"""A phone service code: "*67" is "star sixty-seven"."""
_SERVICE = rx(r"(?<![\w.,-])(911|988|411|311|211|511|811)(?![\w-]|[.,]\d)")
"""A service number, never the start of a longer token ("211th" is an ordinal, 2026-11-20)."""
_EMERGENCY_SERVICE = rx(r"(?<![\w.,$-])(112|999)(?![\w-]|[.,]\d)")
_EMERGENCY_CUE = re.compile(
    r"(?i)\b(?:dial|dialed|dialing|dialling|call|called|calling|ring|rang|ringing|phone|phoned|phoning|"
    r"emergency|emergencies|ambulance|police|fire|helpline|hotline|operator|services?|europe|european|"
    r"uk|u\.k\.|britain|british|ireland|irish|eu|e\.u\.)\b"
)
_EMERGENCY_VETO_BEFORE = frozenset({
    "room", "rm", "suite", "ste", "apt", "apartment", "unit", "route", "rte", "highway", "hwy", "flight", "gate",
    "bus", "page", "pages", "line", "box", "lot", "seat", "row", "section", "floor", "building", "chapter", "part",
    "model", "version", "code", "order", "item", "step", "day", "year", "about", "around", "over", "under", "nearly",
    "almost", "only", "just", "all", "paid", "costs", "cost", "worth", "weighs", "measures",
})  # fmt: skip
_SHORT_CODE = rx(
    r"\b(?:[Tt]ext|TEXT|[Tt]xt|TXT|SMS)\s+(?P<word>(?:[A-Z0-9]{2,}|\"[^\"\n]{1,20}\"|'[^'\n]{1,20}')\s+)?to\s+"
    r"(?P<code>\d{5,6})\b(?![.,]\d|\s+(?:[a-z]+s|people|children|men|women)\b)"
)
"""An SMS short code ("text STOP to 55501"): read digit by digit. The keyword, if any, is in capitals or quotes, and
no plural noun follows the number (2026-11-20: "send a text reminder to 10000 patients" is a count)."""
_PHONE_CUES = frozenset(
    [
        "call",
        "called",
        "calling",
        "dial",
        "dialed",
        "text",
        "texted",
        "phone",
        "number",
        "line",
        "fax",
        "reach",
        "at",
        "or",
    ]
)
# fmt: off
_COUNT_NOUNS = frozenset({
    "people", "persons", "men", "women", "children", "kids", "adults", "students", "workers", "employees", "users",
    "fans", "members", "residents", "voters", "times", "copies", "units", "items", "calls",
})
# fmt: on


_NATIONAL = rx(
    r"(?<![\w+.,/$-])(?:\((?P<p>0\d{1,4})\)|(?P<f>0\d{1,4}))(?P<rest>(?:[ \u00a0]\d{2,6}){1,4})"
    r"(?![\w-]|[.,]\d|[ \u00a0]\d)"
)
"""A number in a country's own format, a leading zero and groups split by spaces ("07700 900417", "020 7946 0321",
"0491 570 156", "(02) 5550 1234", "01 99 00 41 28"): 9 to 12 digits, read digit by digit in its groups (2026-11-20:
"07700 900417" had been "zero seven seven zero zero nine hundred thousand four hundred seventeen")."""


_NATIONAL_CUES = frozenset({
    "call", "called", "calling", "ring", "phone", "phoned", "tel", "telephone", "mobile", "cell", "fax", "number",
    "dial", "contact", "whatsapp", "landline", "helpline", "hotline", "reception", "reach", "text", "on", "at", "or",
    "line", "office", "desk",
})  # fmt: skip


def _national(match: re.Match[str]) -> str:
    groups = [match["p"] or match["f"], *match["rest"].split()]
    if not 9 <= sum(len(g) for g in groups) <= 12:
        return match[0]
    words = [w.lower().rstrip(":.,") for w in previous_words(match.string, match.start(), 4)]
    pairs = len(groups) == 5 and all(len(g) == 2 for g in groups)  # "01 99 00 41 28": the French format
    if not (match["p"] or pairs or any(w in _NATIONAL_CUES for w in words)):
        return match[0]  # "open 0800 1200 1600 daily": no word says it is a phone number (2026-11-20)
    return ", ".join(digits(g, "oh") for g in groups)


_VANITY = rx(
    r"(?<![\w-])(?:(?P<plus>\+)?1-)?(?P<area>800|888|877|866|855|844|833|900)-"
    r"(?P<rest>(?=(?:[A-Z0-9-]*[A-Z]){3})[A-Z0-9]+(?:-[A-Z0-9]+)*)(?![\w-])"
)
"""A number with letters ("1-800-GO-U-HAUL"): the area code in words, the letters left as written, digits read. Its
parts are joined by hyphens and hold three letters or more (2026-11-20: "a 900 MB file" and "800 BC" had been read
as vanity numbers)."""


def _vanity(match: re.Match[str]) -> str:
    area = match["area"]
    area_words = f"{ONES_WORDS[int(area[0])]} hundred" if area[1:] == "00" else digits(area, "oh")
    rest = " ".join(digits(p) if p.isdecimal() else pending(p) for p in match["rest"].split("-"))
    # the letters left for the acronym rules, in this pass as in any later one ("1-800-FDA-1088": "F D A"; the
    # output was no fixed point, the sixth round)
    lead = ("plus " if match["plus"] else "") + "one, " if match[0][0] in "+1" else ""
    return f"{lead}{area_words}, {rest}"


def phones(text: str) -> str:
    """Phone numbers (module docstring) and the three-digit service numbers ("911" -> "nine one one")."""

    def ten(match: re.Match[str]) -> str:
        area = match["a1"] or match["a2"]
        # toll-free and premium area codes are said "eight hundred", "nine hundred" in the US
        area_words = f"{ONES_WORDS[int(area[0])]} hundred" if area[1:] == "00" else digits(area, "oh")
        groups = [area_words, digits(match["ex"], "oh"), digits(match["line"], "oh")]
        if match["cc"]:
            groups.insert(0, ("plus " if match["plus"] else "") + "one")
        reading = ", ".join(groups)
        if match["ext"]:
            reading += ", extension " + digits(match["ext"], "oh")
        return reading

    def seven(match: re.Match[str]) -> str:
        words = [w.lower() for w in previous_words(match.string, match.start(), 3)]
        if match["ex"] == "555" or match["line"][0] == "0" or any(w in _PHONE_CUES for w in words):
            return f"{digits(match['ex'], 'oh')}, {digits(match['line'], 'oh')}"
        return match[0]

    def international(match: re.Match[str]) -> str:
        groups = [g for g in re.split(r"[\s.-]", match[2]) if g]
        if len(match[1]) + sum(len(g) for g in groups) < 8:
            return match[0]  # "+20 30 40 points": too few digits for a phone number
        return "plus " + digits(match[1]) + ", " + ", ".join(digits(g, "oh") for g in groups)

    def service(match: re.Match[str]) -> str:
        following = _LOWER_WORD_AFTER.match(match.string, match.end())
        if following and following[1] in _COUNT_NOUNS:
            return match[0]
        return digits(match[1])

    def emergency_service(match: re.Match[str]) -> str:
        following = _LOWER_WORD_AFTER.match(match.string, match.end())
        if following and (following[1] in _COUNT_NOUNS or _unit(following[1]) is not None):
            return match[0]
        prior = [w.lower().rstrip(".:,") for w in previous_words(match.string, match.start(), 2)]
        if prior and prior[-1] in _EMERGENCY_VETO_BEFORE:
            return match[0]
        if not _EMERGENCY_CUE.search(_sentence_of(match.string, match.start())):
            return match[0]
        return digits(match[1])

    text = _VANITY.sub(_vanity, text)
    text = _PHONE_10.sub(ten, text)
    text = _INTERNATIONAL.sub(international, text)
    text = _INTERNATIONAL_00.sub(lambda m: "oh oh " + international(m)[len("plus ") :], text)
    text = _PHONE_7.sub(seven, text)
    text = _SHORT_CODE.sub(lambda m: m[0][: m.start("code") - m.start()] + digits(m["code"], "oh"), text)
    text = _NATIONAL.sub(_national, text)
    text = _KEYPAD.sub(lambda m: digits(m[1]) + " pound", text)
    text = _STAR_CODE.sub(lambda m: "star " + (cardinal(int(m[1])) if len(m[1]) == 2 else digits(m[1])), text)
    text = _EMERGENCY_SERVICE.sub(emergency_service, text)
    return _SERVICE.sub(service, text)


# --- money -----------------------------------------------------------------------------------------------------------

_SCALE_WORDS = {
    "thousand": "thousand",
    "million": "million",
    "billion": "billion",
    "trillion": "trillion",
    "k": "thousand",
    "K": "thousand",
    "m": "million",
    "M": "million",
    "mn": "million",
    "MM": "million",
    "b": "billion",
    "B": "billion",
    "bn": "billion",
    "T": "trillion",
    "tn": "trillion",
    "mln": "million",
    "bln": "billion",
}
_SCALE = (
    r"(?:\s(?:thousand|million|billion|trillion)\b|\s(?:bn|mn|tn|mln|bln)\b(?!-)|"
    r"(?:MM|mn|bn|tn|k|K|m|M|b|B|T)(?!\w|-(?![\d$\u20ac\u00a3\u00a5])))"
)
"""A scale after an amount; a hyphen after it only before the next amount of a range ("$90k-$110k", 2026-11-20)."""
_PER = {
    "month": "a month",
    "mo": "a month",
    "year": "a year",
    "yr": "a year",
    "hour": "an hour",
    "hr": "an hour",
    "day": "a day",
    "week": "a week",
    "wk": "a week",
    "night": "a night",
    "person": "per person",
    "head": "per person",
    "user": "per user",
    "seat": "per seat",
    "kg": "per kilogram",
    "lb": "per pound",
    "gal": "per gallon",
    "gallon": "per gallon",
    "mile": "per mile",
    "unit": "per unit",
    "share": "a share",
    "item": "per item",
    "d": "a day",
    "h": "an hour",
    "m\u00b2": "per square meter",
    "m2": "per square meter",
    "sq m": "per square meter",
    "ft\u00b2": "per square foot",
    "sq ft": "per square foot",
}


@cache
def _currencies() -> tuple[dict[str, Currency], dict[str, Currency]]:
    symbols: dict[str, Currency] = {}
    codes: dict[str, Currency] = {}
    for currency in lexicon().currencies:
        for symbol in currency.symbols:
            symbols[symbol] = currency
        for code in currency.codes:
            codes[code] = currency
    return symbols, codes


@cache
def _money_patterns() -> tuple[Rule, Rule, Rule]:
    symbols, codes = _currencies()
    prefix = "|".join(re.escape(s) for s in sorted((s for s in symbols if s != "\u00a2"), key=len, reverse=True))
    code = "|".join(sorted(codes, key=len, reverse=True))
    amount = rf"(?P<a>{NUM})(?P<sa>{_SCALE})?"
    second = rf"(?:[ \t]?(?:{_DASH}|to)[ \t]?(?:{prefix})?[ \t]?(?P<b>{NUM})(?P<sb>{_SCALE})?)?"
    per = r"(?:[ \t]?/[ \t]?(?P<per>(?:m|ft)[\u00b2]|[A-Za-z]+\b))?"
    by_symbol = rx(rf"(?<![\w$])(?P<neg>[{_MINUS}][ \t]?|{_EN_MINUS})?(?P<sym>{prefix})\s?{amount}{second}{per}")
    by_code = rx(
        rf"(?<![\w$])(?:(?P<code1>{code})\s?{amount}|(?P<a2>{NUM})(?P<sa2>{_SCALE})?\s?(?P<code2>{code}))\b{per}"
    )
    cents = rx(rf"(?<![\w.])(?P<a>{NUM})\s?\u00a2{per}")  # "13.6\u00a2/kWh" (the fourth review, 2026-11-20)
    return (
        named(by_symbol, "quantities.money_symbol"),
        named(by_code, "quantities.money_code"),
        named(cents, "quantities.cents"),
    )


def _scale_word(scale: str | None) -> str | None:
    if not scale:
        return None
    return _SCALE_WORDS[scale.strip()]


def _amount(value: str, scale: str | None, currency: Currency, *, unit: bool = True) -> str:
    """ "3.50" in dollars -> "three dollars and fifty cents"; with unit=False just the number."""
    word = _scale_word(scale)
    if word:
        return f"{_money_words(value)} {word}" + (f" {currency.plural}" if unit else "")
    whole, _, cents = value.replace(",", "").partition(".")
    if cents and len(cents) == 1 and currency.minor_singular:
        cents += "0"  # "$5.5" is five dollars and fifty cents (2026-11-20; it was "five point five dollars")
    if cents and len(cents) == 2 and currency.minor_singular and currency.minor_plural:
        major, minor = int(whole or 0), int(cents)
        if not unit:
            return _words(value)
        if major == 0:
            return f"{cardinal(minor)} {currency.minor_singular if minor == 1 else currency.minor_plural}"
        words = f"{cardinal(major)} {currency.singular if major == 1 else currency.plural}"
        if minor:
            words += f" and {cardinal(minor)} {currency.minor_singular if minor == 1 else currency.minor_plural}"
        return words
    words = _money_words(value)
    if not unit:
        return words
    singular = not cents and int(whole or 0) == 1
    return f"{words} {currency.singular if singular else currency.plural}"


def _per(per: str | None) -> str:
    if not per:
        return ""
    reading = _PER.get(per.lower())
    if reading is None:
        unit = lexicon().unit(per)
        reading = f"per {unit.singular}" if unit else f"per {per}"
    return " " + reading


_EURO_AFTER = rx(r"(?<![\w.,\u20ac])(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d{1,2}))?\s?\u20ac(?!\w)", holds=False)
_EURO_AFTER_DOT = rx(r"(?<![\w.,\u20ac])(\d+)\.(\d{1,2})\s?\u20ac(?!\w)", holds=False)
_EURO_COMMA = rx(r"\u20ac\s?(\d+),(\d{2})(?![\d,]|\.\d)", holds=False)


def _euro_written_after(text: str) -> str:
    """ "12,50 \u20ac", "1.234,56 \u20ac" and "1.50 \u20ac" (the amount first, a decimal comma or a decimal point with
    two digits) and "\u20ac12,50" as "\u20ac12.50", so that the rules below read them as prices (2026-11-20;
    "12,50 \u20ac" had come out as "twelve,fifty \u20ac"). A point before three digits is a thousands point
    ("1.500 \u20ac")."""
    if "\u20ac" not in text:
        return text
    text = _EURO_AFTER_DOT.sub(lambda m: f"\u20ac{m[1]}.{m[2]}", text)
    text = _EURO_AFTER.sub(
        lambda m: "\u20ac" + m[1].replace(".", ",") + (f".{m[2]:0<2}" if m[2] else ""), text
    )  # "3,5 \u20ac" is 3.50
    return _EURO_COMMA.sub(lambda m: f"\u20ac{m[1]}.{m[2]}", text)


def money(text: str) -> str:
    """Amounts with a currency symbol or code, cents, ranges and rates (module docstring)."""
    text = _euro_written_after(text)
    by_symbol, by_code, cents = _money_patterns()
    symbols, codes = _currencies()

    def with_symbol(match: re.Match[str]) -> str:
        currency = symbols[match["sym"]]
        sign = "minus " if match["neg"] else ""
        if match["b"]:
            low, high = float(match["a"].replace(",", "")), float(match["b"].replace(",", ""))
            if match["sa"]:
                first = _amount(match["a"], match["sa"], currency, unit=not match["sb"])
            elif match["sb"] and low < 1000 and low <= high:
                first = _amount(match["a"], match["sb"], currency, unit=False)  # "$5-$10 million", "$1.5 to $2 billion"
            elif match["sb"]:
                first = _amount(match["a"], None, currency)  # "$100,000 to $2 million": its own amount (fifth round)
            elif "." in match["a"]:
                first = _amount(match["a"], None, currency)  # "$1.50-$2.00"
            else:
                first = _amount(match["a"], None, currency, unit=False)  # "$5-$10": "five to ten dollars"
            reading = f"{sign}{first} to {_amount(match['b'], match['sb'], currency)}"
        elif (
            not match["per"]
            and ("." not in match["a"] or match["sa"])
            and _modifies_noun(match.string, match.start(), match.end())
        ):
            # "a $20 bill", "a $5 million grant": the amount describes the noun, so the currency is singular
            reading = sign + _amount(match["a"], match["sa"], currency, unit=False) + " " + currency.singular
        else:
            reading = sign + _amount(match["a"], match["sa"], currency)
        return reading + _per(match["per"])

    def with_code(match: re.Match[str]) -> str:
        rate = re.search(r"=\s*$", match.string[max(0, match.start() - 4) : match.start()])
        if rate and match["a2"] and not match["sa2"] and "." in match["a2"]:
            currency = codes[match["code2"]]  # "1 USD = 0.92 EUR": a rate, "zero point nine two euros"
            return f"{_words(match['a2'])} {currency.plural}" + _per(match["per"])
        if match["code1"]:
            return _amount(match["a"], match["sa"], codes[match["code1"]]) + _per(match["per"])
        return _amount(match["a2"], match["sa2"], codes[match["code2"]]) + _per(match["per"])

    text = by_symbol.sub(with_symbol, text)
    text = by_code.sub(with_code, text)
    cent = symbols["\u00a2"]
    return cents.sub(lambda m: _amount(m["a"], None, cent) + _per(m["per"]), text)


# --- percentages -----------------------------------------------------------------------------------------------------

_EN_MINUS = r"(?<=[ \t(])(?<![\d%][ \t])(?<!\n[ \t])\u2013(?![\d.,]*\$?[\d.,]+[ \t]+off\b)"
"""An en dash typeset for a minus: after a space or "(" (not after a number and a space, where it is a range sign)
and glued to the number ("came in at \u20130.4%", "were \u2013$5 million": the third review, 2026-11-20); never at a
line's start, where it is a bullet, nor before an amount "off" ("Prices: \u2013$5 off": the fourth review)."""
_PERCENT = rx(
    rf"(?<![\w.])(?P<sign>[{_MINUS}+](?=\d)|{_EN_MINUS}(?=\d))?(?:(?P<a>{NUM})\s?(?P<pa>%)?\s?(?:{_DASH}|to)\s?)?"
    rf"(?P<b>{NUM})\s?%"
)


def percentages(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        sign = {"+": "plus ", "-": "minus ", "\u2212": "minus ", "\u2013": "minus "}.get(match["sign"] or "", "")
        # "6.5% to 7.25%" keeps both "percent"s; "10-15%" says it once
        first = f"{_words(match['a'])}{' percent' if match['pa'] else ''} to " if match["a"] else ""
        return f"{sign}{first}{_words(match['b'])} percent"

    return _PERCENT.sub(replace, text)


# --- radio stations and ratings ---------------------------------------------------------------------------------------

_CLOCK_WITHOUT_COLON = rx(r"(?<![\w.,$:/-])(\d{3,4})(\s?)(?=(?:AM|PM|am|pm|[AaPp]\.[Mm]\.)(?!\w))", holds=False)
"""Three or four digits before a meridiem: a clock time written without its colon ("730 a.m.", "1010 AM") or an AM
radio station ("1010 AM", "1500 AM"). Both are said in pairs, so the time is given its colon and read by the time
rules ("ten ten A M"); a station outside clock hours ("1500 AM") is read in pairs directly (2026-11-20: "1010 AM" had
been "one thousand ten A M")."""
_FM_STATION = rx(r"(?<![\w.,$:])(\d{2,3})\.(\d)(\s?)FM\b")
_RATING = rx(r"(?<![\w.,/])(\d{1,2}\.\d{1,2})/(\d{1,3})(?![\w/]|[.,]\d)")
_RATED = rx(r"(?i)\b(rated(?: it)?|rating of|scored|a score of|gave it|gives it)\s(\d{1,2})/(5|10|100)\b(?![/.]\d)")
_STARS = rx(r"(?<![\w.,/])(\d{1,2}(?:\.\d)?)/(5|10)(?=\s+stars?\b)")


_DOT_CLOCK = rx(r"(?<![\w.,$:/])(1[0-2]|0?[1-9])\.([0-5]\d)(?=\s?(?:[AaPp]\.\s?[Mm]\.|[AaPp][Mm]\b))", holds=False)
"""A clock time written with a dot before its meridiem ("1.45 p.m."): given its colon."""
_APERTURE = rx(r"(?<![\w/])([fF])/(\d{1,2}(?:\.\d)?)(?![\w/]|\.\d)")
"""A lens aperture: "f/2.8" is "f two point eight"."""
_HOUR_H = rx(r"(?<![\w.,:])([01]?\d|2[0-3])h([0-5]\d)\b", holds=False)
"""The European "15h30", "9h30": a clock time ("fifteen thirty") after "at", "from" and the like, else a duration
("The flight takes 2h30": "two hours thirty minutes"; 2026-11-20)."""
_HOURS_MINUTES = rx(
    r"(?<![\w.,:])(?P<h>\d{1,3})[ \t]?(?:h|hrs?|hours?)\.?[ \t]?(?P<m>[0-5]?\d)[ \t]?m(?:ins?)?(?P<dot>\.)?"
    r"(?:[ \t]?(?P<s>[0-5]?\d)[ \t]?s(?:ecs?)?\.?)?(?![\w])"
)
"""(Also "4hrs. 12m.", "2 hrs 5 m.": "m." after hours is minutes, not meters (2026-11-20).)"""
"""Hours and minutes written with letters, "9h 45m", "1h 30m 15s": a duration (2026-11-20: "45m" was meters)."""
_CLOCK_CUES = frozenset({
    "at", "from", "until", "till", "by", "before", "after", "since", "leaves", "arrives", "departs", "opens", "closes",
    "starts", "ends", "around",
})  # fmt: skip
_CALIBRE = rx(
    r"(?<![\w.,])\.(\d{2,3})(?=\s(?:caliber|calibre|cal\b|rifles?|pistols?|guns?|revolvers?|handguns?|rounds?|ammo|"
    r"ammunition|cartridges?|bullets?|Magnum|Special|Winchester|ACP|Remington|LR\b|hitters?|average|batters?|shooters?))"
)
"""A calibre or a batting average written with its point, "a .22 rifle", "a .300 hitter": "twenty-two", "three
hundred" (2026-11-20)."""


def _hour_h(match: re.Match[str]) -> str:
    before = previous_words(match.string, match.start(), 1)
    if before and before[-1].lower() in _CLOCK_CUES:
        return f"{match[1]}:{match[2]}"  # read by the time rules
    hours, minutes = int(match[1]), int(match[2])
    said = f"{cardinal(hours)} hour{'' if hours == 1 else 's'}"
    return said + (f" {cardinal(minutes)} minute{'' if minutes == 1 else 's'}" if minutes else "")


def _hours_minutes(match: re.Match[str]) -> str:
    parts = [(int(match["h"]), "hour"), (int(match["m"]), "minute")]
    if match["s"]:
        parts.append((int(match["s"]), "second"))
    said = [f"{cardinal(n)} {word}{'' if n == 1 else 's'}" for n, word in parts if n or word == "hour"]
    reading = " and ".join([" ".join(said[:-1]), said[-1]]) if len(said) == 3 else " ".join(said)
    if match["dot"] and not match["s"] and ends_sentence(match.string, match.end(), strong=True):
        reading += "."
    return reading


def _clock_without_colon(match: re.Match[str]) -> str:
    value = int(match[1])
    hour, minute = divmod(value, 100)
    if 1 <= hour <= 12 and minute < 60:
        return f"{hour}:{minute:02d}{match[2] or ' '}"
    if 530 <= value <= 1710:
        return f"{nominal(match[1])}{match[2] or ' '}"
    return match[0]


def stations_and_ratings(text: str) -> str:
    """ "730 a.m." and "1010 AM" -> "7:30 a.m.", "10:10 AM" (read by the time rules: the same words a station takes),
    "1500 AM" -> "fifteen hundred AM", "101.5 FM" -> "one oh one point five FM", and a rating, "4.5/5", "rated 4/5" or
    "3/5 stars", -> "four point five out of five" (2026-11-20, `docs/normalise-rule.md`)."""
    text = _CLOCK_WITHOUT_COLON.sub(_clock_without_colon, text)
    text = _HOURS_MINUTES.sub(_hours_minutes, text)
    text = _HOUR_H.sub(_hour_h, text)
    text = _CALIBRE.sub(lambda m: nominal(m[1]), text)
    text = _DOT_CLOCK.sub(lambda m: f"{m[1]}:{m[2]}", text)
    text = _APERTURE.sub(lambda m: f"{m[1]} {_words(m[2])}", text)
    text = _FM_STATION.sub(
        lambda m: f"{nominal(m[1])} point {cardinal(int(m[2]))}{m[3] or ' '}FM" if 87 <= int(m[1]) <= 108 else m[0],
        text,
    )
    text = _RATED.sub(lambda m: f"{m[1]} {cardinal(int(m[2]))} out of {cardinal(int(m[3]))}", text)
    text = _STARS.sub(lambda m: f"{_words(m[1])} out of {cardinal(int(m[2]))}", text)
    return _RATING.sub(lambda m: f"{_words(m[1])} out of {cardinal(int(m[2]))}", text)


# --- rooms -----------------------------------------------------------------------------------------------------------

_ROOM_KINDS = r"BR|Br|br|BD|Bd|bd|BDR|bdr|BDRM|Bdrm|bdrm"
_BATH_KINDS = r"BA|Ba|ba|BTH|bth"
_COUNT = r"\d{1,2}(?:\.5)?"
_ROOM_PAIR = rx(
    rf"(?<![\w.])(?P<n>{_COUNT})\s?(?:{_ROOM_KINDS})\s?(?:/|,|\+|&)\s?(?P<m>{_COUNT})\s?(?:{_BATH_KINDS})\b"
)
_BEDROOMS_WRITTEN = rx(rf"\d\s?(?:{_ROOM_KINDS})\b|\bbedroom")
_ROOM_ONE = rx(rf"(?<![\w.])(?P<n>{_COUNT})(?P<space>\s?)(?P<kind>{_ROOM_KINDS}|{_BATH_KINDS})\b")
# fmt: off
_DWELLINGS = frozenset({
    "home", "house", "apartment", "apt", "condo", "unit", "flat", "cabin", "rental", "suite", "townhouse", "ranch",
    "bungalow", "villa", "cottage", "duplex", "loft", "listing", "place", "layout", "plan", "lease", "sublet",
})
# fmt: on
"""Nouns a room count describes ("a 3BR condo", "2BR unit"): the count is then said in the singular."""


def _half(n: str) -> str:
    whole = cardinal(int(float(n)))
    return f"{whole} and a half" if n.endswith(".5") else whole


def rooms(text: str) -> str:
    """A listing's room counts: "3BR/2BA" -> "three bedroom, two bath", "a 2BR condo" -> "a two bedroom condo", "has 4
    BR" -> "has four bedrooms", "2.5 BA" -> "two and a half baths" (2026-11-20: "3BR/2BA" was "three B R/twoBA").

    A pair is a listing's shorthand and stays singular. "BA" alone counts only when it is written onto the number
    ("2BA"), with a half ("2.5 BA") or after a bedroom count, so a degree ("2 BA degrees" is rare, "a BA" common) is
    left to the initialism rules."""
    if not re.search(r"\d\s?(?:B[RDATrdat]|b[rdat])", text):
        return text
    text = _ROOM_PAIR.sub(lambda m: f"{_half(m['n'])} bedroom, {_half(m['m'])} bath", text)

    def one(match: re.Match[str]) -> str:
        bath = match["kind"].lower() in {"ba", "bth"}
        after_bedrooms = _BEDROOMS_WRITTEN.search(match.string, max(0, match.start() - 80), match.start()) is not None
        if bath and match["space"] and not match["n"].endswith(".5") and not after_bedrooms:
            return match[0]
        before = previous_words(match.string, match.start(), 1)
        following = _NEXT_WORD.match(match.string, match.end())
        singular = (
            match["n"] == "1"
            or (bool(before) and before[-1].lower() in {"a", "an"})
            or (following is not None and following[1] in _DWELLINGS)
        )
        return f"{_half(match['n'])} {'bath' if bath else 'bedroom'}{'' if singular else 's'}"

    return _ROOM_ONE.sub(one, text)


# --- prescriptions ---------------------------------------------------------------------------------------------------

_DOSE = rx(
    r"\d\s?(?:mg|mcg|\u00b5g|g|mL|ml|cc|units?|IU|tabs?|tablets?|caps?|capsules?|gtts?|drops?|puffs?|sprays?|"
    r"patch|patches)\b"
)
# fmt: off
_SIG = {
    "po": "by mouth", "p.o.": "by mouth", "bid": "twice a day", "b.i.d.": "twice a day", "tid": "three times a day",
    "t.i.d.": "three times a day", "qid": "four times a day", "q.i.d.": "four times a day", "qd": "once a day",
    "q.d.": "once a day", "qhs": "at bedtime", "q.h.s.": "at bedtime", "hs": "at bedtime", "h.s.": "at bedtime",
    "prn": "as needed", "p.r.n.": "as needed", "qod": "every other day", "qam": "every morning", "qpm": "every evening",
    "subq": "subcutaneously", "subcut": "subcutaneously",
}
_SIG_CAPS = {"OU": "in each eye", "OD": "in the right eye", "OS": "in the left eye", "SC": "subcutaneously",
             "SQ": "subcutaneously", "IM": "intramuscularly", "IV": "intravenously", "SL": "under the tongue"}
# fmt: on
_SIG_TOKEN = rx(
    r"(?<![\w.])(?:(?P<q>[qQ](?P<h>\d{1,2})(?:-(?P<h2>\d{1,2}))?\s?(?:h|hr|hrs|H)\b)|"
    r"(?P<word>(?:" + "|".join(re.escape(k) for k in sorted(_SIG, key=len, reverse=True)) + r")(?!\w|\.\w)|"
    r"(?:" + "|".join(k for k in sorted(_SIG, key=len, reverse=True) if "." not in k).upper() + r")\b)|"
    r"(?P<caps>" + "|".join(_SIG_CAPS) + r")\b|(?P<tabs>(?<=\d )(?:tabs?|caps?)\b))"
)
_STRONG_SIG = frozenset({"b.i.d.", "t.i.d.", "q.i.d.", "p.o.", "q.d.", "q.h.s.", "h.s.", "p.r.n.", "qhs", "prn", "qod",
                         "qam", "qpm", "subcut"})  # fmt: skip
"""Tokens that are a prescription's and nothing else's: read wherever the sentence holds a dose."""


def _sig(match: re.Match[str]) -> str:
    if match["q"]:
        hours = cardinal(int(match["h"]))
        if match["h2"]:
            return f"every {hours} to {cardinal(int(match['h2']))} hours"
        return f"every {hours} hour{'' if match['h'] == '1' else 's'}"
    if match["caps"]:
        return _SIG_CAPS[match["caps"]]
    if match["tabs"]:
        word = match["tabs"].rstrip("s")
        one = match.string[max(0, match.start() - 2) : match.start()].strip() == "1"
        return ("tablet" if word == "tab" else "capsule") + ("" if one else "s")
    return _SIG[match[0].lower()]


_EYE_DOSE = r"(?:gtts?|drops?)"
_ANY_DOSE = (
    r"(?:mg|mcg|\u00b5g|g|mL|ml|cc|units?|IU|tabs?|tablets?|caps?|capsules?|gtts?|drops?|puffs?|sprays?|patch|"
    r"patches|tablet|capsule|drop|puff|spray)"
)
_SIG_READINGS = "|".join(sorted({*_SIG.values(), *_SIG_CAPS.values(), "every [a-z -]+ hours?", "tablets?",
                                 "capsules?"}, key=len, reverse=True))  # fmt: skip
_BEFORE_SIG = re.compile(
    rf"(?:\d\s?(?P<dose>{_ANY_DOSE})(?:/[^\W\d_]+[\u00b2\u00b3]?)?|\b(?:{_SIG_READINGS})|(?<![\w.])(?:"
    + "|".join(re.escape(k) for k in sorted([*_SIG, *_SIG_CAPS], key=len, reverse=True))
    + r"))[ \t]*(?:,[ \t]*)?(?:(?:or|and|then)[ \t]+)?$",
    re.IGNORECASE,
)
"""What a sig token must follow (2026-11-20, precision before recall): a dose ("500 mg", "2 tabs") or another sig
token of the same chain ("b.i.d., t.i.d., or"), with nothing but commas and "or", "and", "then" between."""
_EYE_ROUTES = frozenset({"OU", "OD", "OS"})


def _sig_in_chain(match: re.Match[str]) -> str:
    if match["q"] or match["tabs"] or match[0].lower() in _STRONG_SIG:
        return _sig(match)
    before = _BEFORE_SIG.search(match.string[max(0, match.start() - 48) : match.start()])
    if before is None:
        return match[0]
    if match["caps"] in _EYE_ROUTES and not (before["dose"] and re.fullmatch(_EYE_DOSE, before["dose"], re.I)):
        return match[0]  # "OD", "OS" and "OU" name an eye only after drops: "2 units OD" is not "in the right eye"
    return _sig(match)


def prescriptions(text: str) -> str:
    """A prescription's shorthand, read in words where it follows a dose: "2 tabs PO BID" -> "two tablets by mouth
    twice a day", "5 mL q6h" -> "every six hours", "1 gtt OU" -> "one drop in each eye" (2026-11-20: "bid" and "qhs"
    were left, "bid" read as the word). A token read must follow the dose, or another token of its chain, directly
    (2026-11-20, precision before recall: a dose anywhere in the sentence had made "the PO for 200 units" "the by
    mouth"); elsewhere ("place a bid", "the OD", "ship 50 units to SC") nothing changes."""
    if not _DOSE.search(text):
        return text
    return _SIG_TOKEN.sub(_sig_in_chain, text)


# --- fractions -------------------------------------------------------------------------------------------------------

_WORD_UNITS = {
    "cup": "cup",
    "cups": "cup",
    "teaspoon": "teaspoon",
    "teaspoons": "teaspoon",
    "tablespoon": "tablespoon",
    "tablespoons": "tablespoon",
    "inch": "inch",
    "inches": "inch",
    "mile": "mile",
    "miles": "mile",
    "pound": "pound",
    "pounds": "pound",
    "ounce": "ounce",
    "ounces": "ounce",
    "hour": "hour",
    "hours": "hour",
    "gallon": "gallon",
    "gallons": "gallon",
    "stick": "stick",
    "sticks": "stick",
    "dozen": "dozen",
    "teaspoonful": "teaspoonful",
}
_FRACTION = rx(
    r"(?<![\w./,])(?:(?P<whole>\d+)(?:\s+|-))?(?P<n>\d{1,4})/(?P<d>\d{1,4})(?:st|nd|rd|th|ST|ND|RD|TH)?(?![\w/]|\.\d)"
    r"(?P<unit>\s+(?:[A-Za-z]+\.?))?"
)
_PROPER_DENOMINATORS = frozenset({2, 3, 4, 5, 6, 8, 10, 12, 16, 32, 64, 100})


def _article(word: str) -> str:
    """ "an" before a vowel sound: "an inch", "an hour", "an eighth"; "a" otherwise: "a cup", "a half", "a unit"."""
    if word.startswith(("hour", "honest", "honor", "heir")):
        return "an"
    return "an" if word[0] in "aeiou" and not word.startswith(("one", "uni", "use", "eu")) else "a"


def _unit_word(raw: str) -> tuple[str, str] | None:
    """(singular, plural) for a unit after a fraction: a word unit or a lexicon abbreviation."""
    word = raw.strip()
    if word in _WORD_UNITS:
        singular = _WORD_UNITS[word]
        plural = word if word != singular else singular + ("es" if singular.endswith("ch") else "s")
        return singular, plural
    unit = _unit(word) or _unit(word.rstrip("."))
    if unit is not None:
        return unit.singular, unit.plural
    return None


def _parts(n: int, d: int) -> str:
    """A fraction after "and" or before "of": "a half", "a quarter", "an eighth", "three quarters"."""
    if n != 1:
        return fraction(n, d)
    name = fraction(1, d).split(" ", 1)[1]
    return f"{_article(name)} {name}"


_SCORE_CUE = re.compile(
    r"(?i)\b(?:score[sd]?|scoring|graded|grades?|reviews?|reviewed|rated|ratings?|rate[sd]?|marks?|gave it|gives it|"
    r"give it|got|earned|verdict)\b(?:\s+(?:my|his|her|their|our|your|the|an?|it|this|that|essay|paper|test|exam|"
    r"work|film|movie|book|meal|soup|show|album|game|place|hotel|food|service)){0,2}[\s:,-]*$"
)
_OUT_OF_NOUNS = frozenset({
    "dentists", "doctors", "people", "americans", "adults", "voters", "respondents", "customers", "patients",
    "students", "users", "experts", "women", "men", "kids", "children", "parents", "teachers", "nurses", "physicians",
    "consumers", "homeowners", "owners", "members", "employees", "workers", "participants", "readers", "viewers",
    "players", "fans", "cats", "dogs", "households", "families", "companies", "businesses", "schools", "hospitals",
    "cases", "times", "survey", "shoppers", "buyers", "drivers", "residents", "citizens", "scientists", "economists",
    "pain", "severity", "discomfort", "rating", "scale",
})  # fmt: skip
_DATE_LAST = frozenset({"talk", "deadline", "due", "date", "expires", "expire", "starts", "start", "ends", "end",
                        "opens", "open", "closes", "close"})  # fmt: skip
_DATE_VERBS = frozenset({"is", "was", "on", "be"})
_EVENTS = frozenset({
    "deadline", "date", "due", "party", "picnic", "graduation", "wedding", "meeting", "birthday", "anniversary",
    "appointment", "concert", "recital", "reunion", "festival", "ceremony", "premiere", "dinner", "luncheon",
    "fundraiser", "gala", "parade", "surgery", "interview", "exam", "final", "move", "launch", "release", "rehearsal",
    "tournament", "game", "match", "race", "event", "class", "sale", "holiday", "house", "falls", "lands", "fair",
    "expo", "conference", "trip", "visit", "vacation", "flight", "shift", "camp", "session", "workshop", "seminar",
    "screening", "showing", "open", "closing", "checkup", "delivery", "pickup", "install", "inspection",
})  # fmt: skip
"""Words before a slashed pair that make it a date ("see you 4/5", "the deadline is 4/5", "The party is 6/8"),
read from the last words before it, not a pattern scanned at every position (2026-11-20: time on long inputs)."""


def _date_words_before(before: str) -> bool:
    words = re.findall(r"[a-z]+", before[-40:].lower())
    if not words:
        return False
    last = words[-1]
    if last == "you" and len(words) >= 2 and words[-2] in {"see", "meet"}:
        return True
    if last in _DATE_LAST:
        return True
    if last in _DATE_VERBS and len(words) >= 2:
        prev = words[-2]
        if prev == "will" or prev in _EVENTS or prev.rstrip("s") in _EVENTS:
            return True
        if prev == "be" and len(words) >= 3 and words[-3] == "will" and len(words) >= 4 and words[-4] in _EVENTS:
            return True
    return False


_MONTH_BEFORE = re.compile(r"\b(?:" + "|".join(MONTHS) + r") [\w-]+ ?(?:to|through|until|and|-|\u2013) ?$")
_AFTER_A_DATE = frozenset({
    "", "at", "in", "on", "from", "for", "this", "next", "and", "but", "so", "with", "by", "until", "through", "or",
    "starting", "beginning", "again", "instead", "now", "then", "too", "also", "sharp", "only", "is", "was", "will",
    "if", "unless", "when", "before", "after", "around", "evening", "morning", "afternoon", "night", "noon", "between",
    "to", "please",
})  # fmt: skip
"""Words after a slashed pair that let an event noun's "is" make it a date ("The party is 6/8 at my place"); a
content word after it keeps the fraction ("The exam is 2/3 multiple choice", "is 1/2 marathon distance": the fourth
review, 2026-11-20)."""
_AMOUNT_AFTER = frozenset({"off", "full", "done", "over", "finished", "complete", "completed", "empty", "gone", "sold",
                           "booked", "filled", "of", "ready", "built", "paid", "funded", "through", "way", "mile",
                           "miles", "cup", "cups", "inch", "inches", "hour", "hours", "price", "priced"})  # fmt: skip
"""Words after a slashed pair that make it an amount, not a date, even after an event noun and "is" ("The sale is 1/2
off", "The class is 2/3 full", "The house is 1/2 mile from the lake": the third review, 2026-11-20)."""


_COMMON_DENOMINATORS = frozenset({2, 3, 4, 5, 6, 8, 10, 12, 16, 32, 64, 100})
"""Denominators of the fractions people write; a slashed pair with another one that is a date is the date, "Pi Day is
3/14", "ends 6/7" (2026-11-20; they were "three fourteenths", "six sevenths")."""


_ANY_LETTER = re.compile(r"[^\W\d_]")


_EXPIRY_CUE = re.compile(
    r"(?i)\b(?:exp\.?|expires?|expiry|expiration(?: date)?|valid (?:thru|through)|good thru)[:\s]*$"
)
_SPLIT_WORDS = frozenset({"split", "splits", "ratio", "mix", "blend", "odds", "chance", "shot", "share", "deal"})
_RATIO_CUE = re.compile(r"(?i)\b(?:ratio|odds|split)\b")


def _score_or_date(match: re.Match[str], n: int, d: int) -> str | None:
    """A slashed pair that the words around it show is a score ("Score: 7/10", "graded 9/10", "9/10 dentists": "nine
    out of ten") or a date ("see you 4/5", "the deadline is 4/5", "from 6/14 to 6/16": "April fifth"), not a fraction
    (2026-11-20, precision before recall: the words decide, else the fraction rules do)."""
    before = match.string[max(0, match.start() - 40) : match.start()]
    if match["unit"]:
        after = match["unit"].strip().rstrip(".").lower()
    else:
        following = _WORD_AFTER_ANY.match(match.string, match.end())
        after = following[1].lower() if following else ""
    counted = after in _OUT_OF_NOUNS or (
        after.endswith("s")
        and len(after) > 3
        and is_word(after)
        and _unit_word(after) is None
        and after not in {"times", "this", "thus", "less", "plus", "across", "always", "perhaps", "unless", "whereas"}
    )  # "3/10 applicants" (2026-11-20); "6/14 this year" is no count (the third review)
    lettered = _ANY_LETTER.search(before) is not None  # the cues below are words: a text before with none has none
    if after in _SPLIT_WORDS and 0 < n < 100 and 0 < d < 100 and n + d in {100, 10}:
        return f"{cardinal(n)}-{cardinal(d)}{match['unit'] or ''}"  # "a 60/40 split" (the fourth review)
    if lettered and 0 < d < 13 and n < 100 and _RATIO_CUE.search(before):
        return f"{cardinal(n)} to {cardinal(d)}{match['unit'] or ''}"  # "The ratio was 3/1" (the fourth review)
    if lettered and len(match["n"]) == 2 and len(match["d"]) == 2 and 1 <= n <= 12 and _EXPIRY_CUE.search(before):
        month = f"oh {cardinal(n)}" if match["n"][0] == "0" else cardinal(n)
        tail = f"oh {cardinal(d)}" if match["d"][0] == "0" else cardinal(d)
        return f"{month} {tail}{match['unit'] or ''}"  # a card's expiry, "exp 09/27": "oh nine twenty-seven"
    if (
        d in {4, 5, 10, 20, 100}
        and 0 <= n <= d
        and after != "of"
        and ((lettered and _SCORE_CUE.search(before)) or counted)
    ):
        return f"{cardinal(n)} out of {cardinal(d)}{match['unit'] or ''}"
    if (
        valid_date(n, d)
        and lettered
        and (_date_words_before(before) or _MONTH_BEFORE.search(before))
        and (
            _MONTH_BEFORE.search(before)
            or not (_unit_word(after) is not None or counted or after in _AMOUNT_AFTER or after not in _AFTER_A_DATE)
        )
    ):
        return f"{MONTHS[n - 1]} {ordinal(d)}{match['unit'] or ''}"
    if (
        valid_date(n, d)
        and d not in _COMMON_DENOMINATORS
        and after != "of"
        and _unit_word(after) is None
        and not counted
        and not re.search(r"\d\s*$", before)
        and not re.search(r"(?i)\b(?:multipl\w*|divid\w*|times|ratio|scale)\b(?:\s+by)?\s*$", before)
    ):
        return f"{MONTHS[n - 1]} {ordinal(d)}{match['unit'] or ''}"  # "3/14", "6/7": a date (2026-11-20)
    return None


_SLASH_DATE_RANGE = rx(
    r"(?<![\w/.:$])(\d{1,2})/(\d{1,2})[ \t]?(?:-|\u2013|\u2014|to|through|thru|until)[ \t]?"
    r"(\d{1,2})/(\d{1,2})(?![\w/]|[.,]\d)"
)
"""Two slashed month-and-day pairs joined by a dash, "out 12/24\u20131/2": a range of dates when either pair cannot be
a common fraction ("December twenty-fourth to January second"; the third review, 2026-11-20)."""


def _slash_date_range(match: re.Match[str]) -> str:
    n1, d1, n2, d2 = (int(match[k]) for k in range(1, 5))
    if not (valid_date(n1, d1) and valid_date(n2, d2)):
        return match[0]
    same_month = n1 == n2 >= 2 and d1 < d2  # "auditions 2/3-2/5": one month, later days (the fourth review)
    if d1 in _COMMON_DENOMINATORS and d2 in _COMMON_DENOMINATORS and not same_month:
        if re.fullmatch(r"[-\u2013\u2014]", match[0][len(f"{match[1]}/{match[2]}") :].strip()[:1]):
            return pending(f"{match[1]}/{match[2]} to {match[3]}/{match[4]}")  # "1/4-1/2 cup": a range of fractions
        return match[0]  # "1/2-3/4": fractions
    return f"{MONTHS[n1 - 1]} {ordinal(d1)} to {MONTHS[n2 - 1]} {ordinal(d2)}"


_ARM = rx(r"(?<![\w./])(\d{1,2})/(\d{1,2})(?=[ \t-]+(?:ARMs?|adjustable|hybrid ARMs?)\b)")
"""A hybrid mortgage's name, "a 5/1 ARM", "7/6 ARMs": "five-one", never a date or a fraction (the sixth round)."""


def fractions(text: str) -> str:
    """Fractions, mixed numbers and fractions of a unit; a slash that cannot be a fraction but can be a date is a
    date ("7/4" -> "July fourth"); other slashed pairs are read "over" ("130/80")."""
    text = _ARM.sub(lambda m: f"{cardinal(int(m[1]))}-{cardinal(int(m[2]))}", text)
    text = _SLASH_DATE_RANGE.sub(_slash_date_range, text)

    def replace(match: re.Match[str]) -> str:
        n, d = int(match["n"]), int(match["d"])
        whole = match["whole"]
        unit_raw = match["unit"] or ""
        if whole is None:
            said = _score_or_date(match, n, d)
            if said is not None:
                return said
        word, stop = unit_raw.strip(), ""
        if word.endswith(".") and (word[:-1] in _WORD_UNITS or ends_sentence(match.string, match.end(), strong=True)):
            stop = "."  # "1/2 inch." or "1/2 tsp." at the end of a sentence keeps its full stop
            word = word[:-1] if word[:-1] in _WORD_UNITS else word
        unit = _unit_word(word) if word else None
        if word == "s" and match.string[match.end() : match.end() + 1] in ("'", "\u2019"):
            unit = None
        tail = stop if unit is not None else unit_raw
        proper = 0 < n < d and (d in _PROPER_DENOMINATORS or d <= 16)
        if not proper:
            if whole is None and valid_date(n, d):
                return f"{MONTHS[n - 1]} {ordinal(d)}" + unit_raw
            if (
                whole is None
                and _is_year(match["n"])
                and ((len(match["d"]) == 2 and d == (n + 1) % 100) or (len(match["d"]) == 4 and d == n + 1))
            ):
                second = year(d) if len(match["d"]) == 4 else nominal(match["d"])
                return f"{year(n)} to {second}" + unit_raw  # "the 2022/23 season" (the fourth review, 2026-11-20)
            if whole is None and d:
                reading = f"{nominal(match['n'])} over {nominal(match['d'])}"
                if unit is not None and word.rstrip(".").lower() == "mmhg":
                    return f"{reading} {unit[1]}{stop}"
                return reading + unit_raw
            return match[0]
        if whole is not None:
            reading = f"{cardinal(int(whole))} and {_parts(n, d)}"
            if unit is not None:
                reading += " " + unit[1]
            return reading + tail
        if unit is not None:
            singular = unit[0]
            if (n, d) == (1, 2):
                return f"half {_article(singular)} {singular}" + tail
            return f"{_parts(n, d)} of {_article(singular)} {singular}" + tail
        return fraction(n, d) + tail

    return _FRACTION.sub(replace, text)


# --- units -----------------------------------------------------------------------------------------------------------


# fmt: off
_UNIT_ALIASES = {
    "KG": "kg", "Kg": "kg", "KGS": "kg", "kgs": "kg", "KM": "km", "Km": "km",
    "LB": "lb", "LBS": "lbs", "Lbs": "lbs", "OZ": "oz", "MPH": "mph", "KPH": "kph", "MBPS": "Mbps", "mbps": "Mbps",
    "GBPS": "Gbps", "gbps": "Gbps", "KBPS": "Kbps", "GHZ": "GHz", "ghz": "GHz", "MHZ": "MHz",
    "mhz": "MHz", "KHZ": "kHz", "khz": "kHz", "HZ": "Hz", "hz": "Hz", "KWH": "kWh", "kwh": "kWh", "MAH": "mAh",
    "mah": "mAh", "mmhg": "mmHg", "MMHG": "mmHg",
}
# fmt: on
"""Units written in another case after a number ("23KG", "1 mbps"): read as the lexicon's unit (2026-11-20). Only where
the other case means nothing else: "mb" (millibars), "MM" (millions) and "M" are left out, and so are "ML" (machine
learning), "MG" (a car), "CM" and "FPS" (a game), which a reviewer found read as units (2026-11-20)."""
_METRE_EVENTS = frozenset({"hurdles", "relays", "races", "sprints", "dashes", "repeats", "intervals", "laps", "splits",
                           "heats", "finals", "semifinals", "lengths", "events"})  # fmt: skip
"""Plural words after "m" that name a race or a swim, so "m" is meters: "the 110 m hurdles", "400 m repeats"."""
_LENGTHS = {"mm": "millimeter", "cm": "centimeter", "m": "meter", "km": "kilometer", "in": "inch", "ft": "foot",
            "yd": "yard", "mi": "mile"}  # fmt: skip
_AREA = rx(
    rf"(?<![\w.,/])(?:(?P<r>{NUM})[ \t]?(?:{_DASH}|to)[ \t]?(?=\d))?(?:(?P<a>{NUM})\s?[x\u00d7]\s?)?(?P<b>{NUM})\s?"
    r"(?:(?P<word>sq\.?|square|cu\.?|cubic)\s)?"
    r"(?P<unit>mm|cm|km|m|in|ft|yd|mi)(?P<pow>[\u00b2\u00b3]|[23](?!\w|\.\d))?(?![\w\u00b2\u00b3])"
)
"""Square and cubic measures: "40 m2", "3 km\u00b3", "5 sq km" (2026-11-20: "40 m2" was "forty M two"); a range of
them, "300-400 sq ft" (the fourth review, 2026-11-20: "three hundred-four hundred")."""


def _length_plural(singular: str) -> str:
    return {"foot": "feet", "inch": "inches"}.get(singular, singular + "s")


@cache
def _unit_pattern() -> Rule:
    written = sorted((*(u.written for u in lexicon().units), *_UNIT_ALIASES), key=len, reverse=True)
    names = "|".join(re.escape(w) for w in written)
    return named(
        rx(
            rf"(?<![\w.,/])(?P<neg>[{_MINUS}](?=\d)|{_EN_MINUS}(?=\d))?(?:(?P<a>{NUM})\s?(?:{_DASH}|to)\s?(?=[\d.]))?"
            rf"(?P<b>{NUM})(?:\s(?P<scale>thousand|million|billion|trillion))?(?P<hyphen>-)?\s?(?P<unit>{names})"
            rf"(?:\.?/(?P<per>{names}|day|week|month|year|dose|serving|s))?(?:/(?P<per2>{names}|day|week|month|year|dose))?"
            r"(?![\w\u00b2\u00b3])"
        ),
        "quantities.units",
    )


def _unit(written: str) -> Unit | None:
    """The lexicon's unit for a written unit or its alias ("/kg" in "10 mg/kg" is read "per kilogram"; compound units in
    the lexicon, "km/h", "mg/dL", match whole first)."""
    return lexicon().unit(_UNIT_ALIASES.get(written, written))


_SCALE_SUFFIX = rx(r"(?<![\w.,$])(?P<n>\d+(?:\.\d+)?)(?P<s>k|K|M|mn|bn|B)(?=\s+(?P<next>[a-z]+))")
_UNIT_SENSES = {
    "ppm": (re.compile(r"(?i)\b(?:print\w*|pages?|copier|copies|scan\w*|duplex|laser|inkjet|toner)\b"),
            "page per minute", "pages per minute"),
    "nm": (re.compile(r"(?i)\b(?:offshore|ship|ships|boat|vessel|aircraft|flight|plane|nautical|coast\w*|sea|sail\w*|"
                      r"harbor|harbour|port|runway|airport|radius|knots|out)\b"), "nautical mile", "nautical miles"),
}  # fmt: skip
"""Units whose sense the sentence decides (the lexicon audit, 2026-11-20): pages per minute on a printer, nautical
miles at sea or in the air."""
_UNIT_VETOES = {
    "pts": re.compile(r"(?i)\b(?:seen|clinic|clinics|admitted|admissions|patients?|ward|enrolled|treated|census|beds?|"
                      r"discharged|triage|icu|er|hospital|cohort|trial|study)\b"),
}  # fmt: skip
"""Units left as written where the sentence shows another sense: "pts" for patients."""


def _sentence_of(text: str, at: int) -> str:
    start = max(text.rfind(c, max(0, at - 160), at) for c in ".!?\n") + 1
    ends = [i for i in (text.find(c, at, at + 160) for c in "!?\n") if i >= 0]
    return text[start : min(ends) if ends else at + 160]


_RECORD_WL = rx(r"(?<![\w.])(\d{1,3})[ \t]?W,?[ \t]+(\d{1,3})[ \t]?L\b(?![\w'\u2019-])")
"""A win-loss record, "10 W, 3 L": "ten wins, three losses", not watts and liters (the lexicon audit, 2026-11-20)."""


_RECORD_CUE = re.compile(
    r"(?i)\b(?:season|record|team|league|standings|went|finished|games?|wins?|losses|played|"
    r"playoffs?|conference|division|tournament|coach|squad|club)\b"
)


def _record_wl(match: re.Match[str]) -> str:
    following = next_word(match.string, match.end())
    if (following[:1].islower() and following not in {"this", "so", "in", "on", "at", "for", "and", "with", "now",
                                                       "overall", "record", "season", "last", "since"}) or not (
        _RECORD_CUE.search(_sentence_of(match.string, match.start()))
    ):  # fmt: skip
        return match[0]  # "a 100 W, 2 L kettle": watts and liters
    return (f"{cardinal(int(match[1]))} {'win' if match[1] == '1' else 'wins'}, "
            f"{cardinal(int(match[2]))} {'loss' if match[2] == '1' else 'losses'}")  # fmt: skip


_FEET_INCHES = rx(r"(?<![\w.])(\d{1,2})\s?(?:ft\.?|feet|foot)\s+(\d{1,2})\s?(?:inches|inch|in)\b(\.)?")
"""A height in feet and inches ("5 ft 10 in"): "in" without a full stop counts here, after a number of feet."""
_INITIAL_NAME_AFTER = re.compile(r"\.?[ \t]+[A-Z][a-z]")
"""A capital unit with a full stop before a capitalised word is an initial ("1 W. LaFave", "73 L. Ed. 2d")."""
_HEIGHT = rx(r"(?<![\w.])(\d{1,2})\s?['\u2019\u2032]\s?(\d{1,2})\s?(?:\"|\u201d|\u2033|'')")
_INCHES = rx(r"(?<![\w.])(\d+(?:\.\d+)?)\s?(?:\u2033|\"(?=\s|[,.;)]|$))")
_DIMENSIONS = rx(r"(?<![\w.,])(\d+(?:\.\d+)?)\s?[x\u00d7]\s?(\d+(?:\.\d+)?)(?:\s?[x\u00d7]\s?(\d+(?:\.\d+)?))?\b")
_COUNT_BY = rx(
    r"(?<![\w.,])(?<![x\u00d7] )(?<![x\u00d7])(?P<n>\d{1,3})[ \t]?[x\u00d7][ \t]?"
    r"(?=(?P<m>\d[\d.,]*)(?:[-\u2013]\d+)?(?P<sep>[ \t]|-)?(?P<u>[A-Za-z\u00b5]+)\b(?![ \t]?[x\u00d7][ \t]?\d))"
)
"""A count by a measure, "3 \u00d7 45-min walks", "3 \u00d7 20\u201330 s", "2 \u00d7 200 mg capsules": the count and
"by" (or "times" before a dose or in arithmetic), the measure left for the unit rules (the sixth round)."""
_MEASURE_TIMES = rx(r"(?<![\w.,])(?P<a>\d{1,4})[ \t]+(?P<ua>[a-z]{2,})[ \t]?\u00d7[ \t]?(?=(?P<b>\d{1,4})\b)")
"""A measure by a measure, "40 hours \u00d7 52 weeks": "times" in arithmetic (the product stated), "by" in a size's
sentence, else as written (the sixth round)."""


def _measure_times(match: re.Match[str]) -> str:
    sign = match[0][match[0].index("\u00d7") :]
    if _arithmetic(match, [match["a"], match["b"]]):
        return f"{_words(match['a'])} {match['ua']} times "
    if _window_has(_SIZE_WORDS, match.string, match.start(), match.end()):
        return f"{_words(match['a'])} {match['ua']} by "
    return f"{_words(match['a'])} {match['ua']} {sign}"


_OIL_GRADE = rx(r"(?<![\w.])(\d{1,2})W-(\d{2})\b")
"""A motor oil's grade, "5W-30": "five W thirty", never watts (the sixth round)."""
_TIRE = rx(r"(?<![\w.])(\d{3})[ \t]?[x\u00d7][ \t]?(\d{2}(?:\.\d+)?)[cC]\b")
"""A road tire's size, "700x28c": "seven hundred by twenty-eight C" (the sixth round)."""
_SETS_RANGE = rx(
    r"(?<![\w.,])(?P<n>\d{1,3})[ \t]?[x\u00d7][ \t]?(?P<a>\d{1,3})[-\u2013](?P<b>\d{1,3})"
    r"(?![\w%/-]|[.,]\d|[ \t]?[A-Za-z])"
)
"""Sets by a range of reps, "3\u00d78\u201312": "three by eight to twelve" (the sixth round)."""
_TIMES = rx(r"(?<![\w.])(\d+(?:\.\d+)?)[x\u00d7](?=[\s,.;:!?)]|$)")
_NOT_COUNTED = frozenset(
    {
        "races",
        "runs",
        "walks",
        "makes",
        "sells",
        "says",
        "does",
        "goes",
        "gets",
        "has",
        "wins",
        "plays",
        "rides",
        "swims",
        "events",
        "courses",
        "trails",
        "loops",
        "stands",
        "means",
        "takes",
        "gives",
        "leads",
        "owns",
    }
)
"""Words after "5K" or "3M" that show a name, not an amount: "5K races", "3M makes" (2026-11-20)."""
_PLURALISH = rx(
    r"(?!(?:was|has|is|as|its|his|us|yes|plus|thus|less|this|across)$)[a-z]{2,}s$|people|children|men|women"
)


def _dimension(value: str) -> str:
    return nominal(value) if value.isdecimal() and 100 <= int(value) <= 9999 else _words(value)


_COORDINATE_PAIR = rx(
    r"(?<![\w.,])(?P<a>\d{1,2}(?:\.\d+)?)\s?(?P<ca>[NS])\b,?\s+(?P<b>\d{1,3}(?:\.\d+)?)\s?(?P<cb>[EW])\b(?![.']\w)"
)
"""A latitude and longitude without degree signs, "33.9 N, 118.4 W" (2026-11-20: "W" was watts)."""
_DMS = rx(
    r"(?<![\w.])(?P<d>\d{1,3}(?:\.\d+)?)\u00b0\s?(?:(?P<m>\d{1,2}(?:\.\d+)?)\s?[\u2032']\s?"
    r"(?:(?P<s>\d{1,2}(?:\.\d+)?)\s?(?:\u2033|\"|'')\s?)?)?(?P<c>[NSEW])\b(?![.']\w)"
)
"""A coordinate in degrees, minutes and seconds with its compass point: "40\u00b044\u203254\u2033N", "35\u00b0 S"."""
_COMPASS_AFTER_DEGREES = rx(r"(?<=\bdegrees )(N|S|E|W|NE|NW|SE|SW)\b(?=[\s,.;:)]|$)(?![ \t][A-Z]\b)")
"""A compass point after "degrees", which another rule may have written: only the letters are read here."""
_COMPASS = {"N": "North", "S": "South", "E": "East", "W": "West", "NE": "Northeast", "NW": "Northwest",
            "SE": "Southeast", "SW": "Southwest"}  # fmt: skip
_LEN = r"mm|cm|km|m|in|ft|yd|mi"
_DIMS_WITH_UNITS = rx(
    rf"(?<![\w.,/])(?P<a>{NUM})\s?(?P<ua>{_LEN})?\.?\s?[x\u00d7]\s?(?P<b>{NUM})\s?(?P<ub>{_LEN})?"
    rf"(?:\.?\s?[x\u00d7]\s?(?P<c>{NUM})\s?(?P<uc>{_LEN})?)?(?![\w])"
)
"""Measures by measures with their units: "8 in x 4 in", "40 x 30 x 20 cm" (2026-11-20: "in" before "x" was left)."""
_CONTEXT_WINDOW = 160
_TEMPERATURE_WORDS = rx(
    r"(?i)\b(?:highs?|lows?|temp|temps|temperatures?|forecast|fever|oven|bake|baking|preheat\w*|freez\w*|weather|"
    r"degrees?|thermometer|thermostat|boil\w*|heat ?wave)\b"
)
"""Words that show a bare "C" or "F" after a number is a temperature. Only strong ones (2026-11-20: "a cool 100 K
bonus" and "a hot market" had made "K" kelvin); "kelvin" itself needs `_KELVIN_WORDS`."""
_IT_WAS = re.compile(r"(?i)\bit(?:'s| is| was| will be|'ll be| hit| reached)\s+$")
_KELVIN_WORDS = rx(r"(?i)\b(?:kelvin|absolute zero|cryogenic\w*|superconduct\w*|liquid (?:helium|nitrogen))\b")
_TEMPERATURE_LETTER = rx(
    rf"(?<![\w.,/])(?P<neg>[{_MINUS}](?=\d)|{_EN_MINUS}(?=\d))?(?P<n>{NUM})(?P<space>\s?)(?P<u>C|F|K)\b(?![-'\u2019])"
)
_FINANCE_WORDS = rx(
    r"(?i)\b(?:rates?|yields?|cut|cuts|hike|hikes|raised?|spreads?|fed|bonds?|treasur\w*|coupon|margins?|basis|"
    r"widen\w*|tighten\w*|points?|loans?|mortgage|bank|central)\b"
)
_BASIS_POINTS = rx(rf"(?<![\w.,/])(?P<n>{NUM})\s?(?P<u>bps|bp)\b")


_STOP_BEFORE = rx(r".*[.!?\n]\s", re.DOTALL)
_STOP_AFTER = rx(r"[.!?\n](?:\s|$)")


def _window_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Where the sentence around a match begins and ends, at most a bounded stretch either side, so that checking
    context stays linear in the text's length."""
    low = max(0, start - _CONTEXT_WINDOW)
    before = _STOP_BEFORE.match(text[low:start])
    right = text[end : end + _CONTEXT_WINDOW // 2]
    after = _STOP_AFTER.search(right)
    return low + (before.end() if before else 0), end + (after.start() if after else len(right))


def _window(text: str, start: int, end: int) -> str:
    """The sentence around a match (`_window_span`)."""
    low, high = _window_span(text, start, end)
    return text[low:high]


_WORD_CHAR = re.compile(r"\w")
_hit_cache: dict[re.Pattern[str], tuple[str, list[int], list[int]]] = {}


def _hits(pattern: re.Pattern[str], text: str) -> tuple[list[int], list[int]]:
    """Where a pattern matches in a text, from one scan that the matches of one pass share (the last text scanned is
    kept for each pattern)."""
    held = _hit_cache.get(pattern)
    if held is not None and held[0] is text:
        return held[1], held[2]
    starts: list[int] = []
    ends: list[int] = []
    for m in pattern.finditer(text):
        starts.append(m.start())
        ends.append(m.end())
    _hit_cache[pattern] = (text, starts, ends)
    return starts, ends


def _cut_in_a_word(text: str, at: int) -> bool:
    return 0 < at < len(text) and _WORD_CHAR.match(text, at - 1) is not None and _WORD_CHAR.match(text, at) is not None


def _last_words(text: str, low: int, high: int, words: int = 3) -> int:
    """Where the last `words` words of `text[low:high]` begin, words being runs between whitespace."""
    at = high
    for n in range(words):
        while at > low and not text[at - 1].isspace():
            at -= 1
        if n < words - 1:
            while at > low and text[at - 1].isspace():
                at -= 1
    return at


def _window_has(pattern: re.Pattern[str], text: str, start: int, end: int) -> bool:
    """`pattern.search(_window(text, start, end)) is not None`, without a scan of the window for every match (the
    reviewer's deciding pass: "1 x 2 " took 54 ms at 2,000 characters). For a pattern of whole words between `\\b`s
    (phrases of at most three words) or of single signs, the window's matches are the text's matches inside it, except
    one that begins where the window cuts a word at its start or ends where it cuts one at its end: one scan of the
    text answers every match's window, a match of the text across a window's end has the window searched as before,
    and a cut end is searched where such a match can lie."""
    low, high = _window_span(text, start, end)
    starts, ends = _hits(pattern, text)
    i = bisect.bisect_right(ends, low)  # the first match of the text that ends inside the window or after it
    if i < len(starts) and starts[i] < high:
        if starts[i] >= low and ends[i] <= high:
            return True
        return pattern.search(text[low:high]) is not None
    if _cut_in_a_word(text, low) and pattern.match(text[low:high]) is not None:
        return True
    if _cut_in_a_word(text, high):
        return pattern.search(text[_last_words(text, low, high) : high]) is not None
    return False


def _part(value: str) -> str:
    """ "08" in "73\u00b059\u203208\u2033" is "eight", not "zero eight"."""
    return cardinal(int(value)) if value.isdecimal() else _words(value)


def _dms(match: re.Match[str]) -> str:
    parts = [f"{_part(match['d'])} degree{'' if match['d'] == '1' else 's'}"]
    if match["m"]:
        parts.append(f"{_part(match['m'])} minute{'' if match['m'] == '1' else 's'}")
    if match["s"]:
        parts.append(f"{_part(match['s'])} second{'' if match['s'] == '1' else 's'}")
    return ", ".join(parts) + " " + _COMPASS[match["c"]]


_IN_PHRASES = frozenset({
    "class", "classes", "school", "college", "practice", "training", "stock", "person", "advance", "line", "time",
    "turn", "theory", "fact", "general", "particular", "short", "charge", "place", "use", "case", "town", "public",
    "private", "session", "groups", "pairs", "rows", "columns", "sets", "rounds", "minutes", "seconds", "hours", "days",
    "weeks", "months", "years", "sequence", "series", "parallel", "secret", "silence", "unison", "detail",
    "full", "half", "part", "progress", "action", "practise", "gym", "camp", "physics", "math", "maths",
})  # fmt: skip
"""Words after a measure's "in" that make it the preposition, "practiced 3 x 7 in class" (the reviewer's deciding
pass); any other word keeps inches ("48 x 40 x 52 in each", "12 x 9 x 4 in and fits")."""
_NOT_MEASURED = frozenset({"her", "his", "the", "a", "an", "my", "your", "our", "their", "its", "this", "that",
                           "these", "those", "which", "what", "order", "total", "all", "front"})  # fmt: skip
"""Words after "in" that make it the preposition ("8 \u00d7 9 in her head"), not inches (2026-11-20)."""


def _dims_with_units(match: re.Match[str]) -> str:
    values = [match["a"], match["b"], match["c"]]
    written = [match["ua"], match["ub"], match["uc"]]
    last_in = "in" in written and written[-1 if match["c"] else 1] == "in"
    after_in = next_word(match.string, match.end()).lower()
    if last_in and (after_in in _NOT_MEASURED or after_in in _IN_PHRASES):
        return match[0]  # read again below with "in" a word: "practiced 3 x 7 in class" (the deciding pass)
    last = next((u for u in reversed(written) if u), None)
    if last is None or (match["ua"] == "in" and not match["ub"]):
        return match[0]  # no unit, or "5 in x" where "in" is a word: the other rules read it
    final = max(k for k, v in enumerate(values) if v is not None)
    pieces = []
    for k, (value, unit) in enumerate(zip(values, written, strict=True)):
        if value is None:
            continue
        unit = unit or (last if k == final else None)
        words = _dimension(value)
        if unit:
            singular = _LENGTHS[unit]
            words += f" {singular if value == '1' else _length_plural(singular)}"
        pieces.append(words)
    return " by ".join(pieces)


def _temperature_letter(match: re.Match[str]) -> str:
    """ "30C", "38.5 C", "0 K": a temperature only when the sentence speaks of one ("Seat 30C", "4K", "a 32F battery"
    are left)."""
    unit = match["u"]
    window = _window(match.string, match.start(), match.end())
    weather = unit != "K" and _IT_WAS.search(match.string[max(0, match.start() - 16) : match.start()]) is not None
    if weather:
        window += " temperature"  # "It was 30C in Madrid": the weather
    if unit == "K" and not (match["space"] and _KELVIN_WORDS.search(window)):
        return match[0]  # "a 5 K race", "a 100 K bonus", "4K": not kelvin
    if unit != "K" and not _TEMPERATURE_WORDS.search(window):
        return match[0]
    if unit != "K" and not match["space"] and not weather:
        # glued ("4F", "30C"): the word must come before it in its clause, or be "degrees" (2026-11-20: "He lives in
        # 4F, it is freezing" is an apartment)
        before = window[: window.find(match[0])] if match[0] in window else window
        if not (_TEMPERATURE_WORDS.search(before.rsplit(",", 1)[-1]) or "degree" in window.lower()):
            return match[0]
    sign = "minus " if match["neg"] else ""
    if unit == "K":
        return f"{sign}{_words(match['n'])} kelvin"
    name = "Celsius" if unit == "C" else "Fahrenheit"
    one = match["n"] == "1"
    return f"{sign}{_words(match['n'])} degree{'' if one else 's'} {name}"


def _basis_points(match: re.Match[str]) -> str:
    if _FINANCE_WORDS.search(_window(match.string, match.start(), match.end())):
        return f"{_words(match['n'])} basis point{'' if match['n'] == '1' else 's'}"
    if match["u"] == "bps":
        return f"{_words(match['n'])} bit{'' if match['n'] == '1' else 's'} per second"
    return match[0]


_NUMBER_PER_UNIT = rx(
    rf"(?<![\w.,/$\u20ac\u00a3])(?P<n>{NUM})\s?/\s?(?P<unit>kg|g|lb|oz|L|mL|km|mi|m|ft|hr|h|day|wk)\b"
)
"""A rate with no unit before the slash: "14/kg" is "fourteen per kilogram"."""


def _number_per_unit(match: re.Match[str]) -> str:
    unit = _unit(match["unit"])
    name = unit.singular if unit else {"day": "day", "wk": "week", "h": "hour"}.get(match["unit"], match["unit"])
    return f"{_words(match['n'])} per {name}"


_DEGREE_RANGE = rx(rf"(?<![\w.,/])(?P<a>{NUM})\u00b0?\s?(?:{_DASH}|to)\s?(?P<b>{NUM})\u00b0\s?(?P<u>[CF])?\b")
"""A range of degrees, "15\u00b0\u201330\u00b0 C", "2\u2013 8\u00b0C": "fifteen to thirty degrees Celsius"."""


def _degree_range(match: re.Match[str]) -> str:
    name = {"C": " Celsius", "F": " Fahrenheit"}.get(match["u"] or "", "")
    return f"{_words(match['a'])} to {_words(match['b'])} degrees{name}"


def _area(match: re.Match[str]) -> str:
    word = (match["word"] or "").rstrip(".").lower()
    power = match["pow"]
    if word in {"sq", "square"} or power in {"\u00b2", "2"}:
        kind = "square"
    elif word in {"cu", "cubic"} or power in {"\u00b3", "3"}:
        kind = "cubic"
    else:
        return match[0]
    if word and power:
        return match[0]
    if match["unit"] == "in" and not power and not word:
        return match[0]
    singular = _LENGTHS[match["unit"]]
    one = (match["b"] == "1" and not match["a"]) or _modifies_noun(match.string, match.start(), match.end())
    measure = f"{_dimension(match['a'])} by {_dimension(match['b'])}" if match["a"] else _words(match["b"])
    if match["r"]:
        if match["a"]:
            return match[0]
        measure = f"{_words(match['r'])} to {measure}"
        one = _modifies_noun(match.string, match.start(), match.end())
    return f"{measure} {kind} {singular if one else _length_plural(singular)}"


_LUMBER_PLURAL = rx(r"(?<![\w.])(\d{1,2})[x\u00d7](\d{1,2})s\b")
"""Lumber in the plural, "two 2x4s": "two two-by-fours" (the third review, 2026-11-20)."""
_GLUED_INCHES = rx(r"(?<![\w.])(\d{1,3}(?:\.\d+)?)in\b(\.?)(?![\w'\u2019-])")
"""Inches glued to a number, "a 5in screen", "2in from the edge" (a glued "in" is never the preposition)."""
_IN_BY_IN = rx(
    r"(?<![\w.])(\d{1,3}(?:\.\d+)?)[ \t]?in\.?[ \t]?(?:by|x|\u00d7)[ \t]?(\d{1,3}(?:\.\d+)?)[ \t]?in\b(\.?)"
    r"(?=[ \t]*(?:[,;:)!?]|\.?$|\.[ \t]|\n))"
)
"""Inches on both sides of "by" at a clause's end: "8 in by 10 in." (the third review); not "8 in by 10 in the
morning" (the fourth review, 2026-11-20)."""
_QUOTE_DIMENSIONS = rx(
    r"(?<![\w.])(\d{1,4}(?:\.\d+)?)[ \t]?([\"\u201d\u2033'\u2019\u2032])"
    r"[ \t]?[x\u00d7][ \t]?(\d{1,4}(?:\.\d+)?)[ \t]?\2"
    r"(?:[ \t]?[x\u00d7][ \t]?(\d{1,4}(?:\.\d+)?)[ \t]?\2)?"
)
"""Dimensions with inch or foot marks, "18\" x 12\" x 10\"", "50' \u00d7 100'" (the third review, 2026-11-20)."""
_COURSE = rx(
    r"(?<=[ \t])[x\u00d7][ \t]?(\d{1,3})(?:[ \t]+(days?|weeks?|months?|doses?|nights?)|[ \t]?(d|wks?|mos?))\b"
)
_COURSE_UNIT = {
    "d": ("day", "days"),
    "wk": ("week", "weeks"),
    "wks": ("week", "weeks"),
    "mo": ("month", "months"),
    "mos": ("month", "months"),
}
_COURSE_CUE = re.compile(
    r"(?i)\b(?:daily|day|twice|once|times|mg|mcg|ml|tablets?|capsules?|caps?|tabs?|doses?|bid|tid|qid|q\d+h|every|"
    r"nightly|weekly|hours|puffs?|drops?|units?|week|mouth|bedtime|needed|course|regimen|therapy)\b[^.!?]{0,40}$"
)
"""A course of treatment, "twice daily x 10 days", "PO BID x 7d": "for ten days", "for seven days"."""
_TIMES_PER = rx(r"(?<![\w.])(\d{1,2})[ \t]?[x\u00d7][ \t]?/[ \t]?(day|week|wk|month|mo|year|yr|hour|hr)\b\.?")
_PER_WORDS = {"day": "day", "week": "week", "wk": "week", "month": "month", "mo": "month", "year": "year", "yr": "year",
              "hour": "hour", "hr": "hour"}  # fmt: skip


def _plural_number(word: str) -> str:
    return word + ("es" if word.endswith(("x", "s")) else "s")


def _course_or_rate(text: str) -> str:
    def course(m: re.Match[str]) -> str:
        before = m.string[max(0, m.start() - 60) : m.start()]
        if not _COURSE_CUE.search(before):
            return m[0]
        measured = re.search(r"(?i)(?:\b(every|each|q)[ \t]?)?\d+[ \t]+(?:hours?|hrs?|weeks?)[ \t]*$", before)
        if measured and not measured[1]:
            return m[0]  # "40 hours \u00d7 52 weeks" is a sum (the sixth round); "every 6 hours x 5 days" a course
        unit = m[2] if m[2] else _COURSE_UNIT[m[3]][0 if m[1] == "1" else 1]
        return f"for {cardinal(int(m[1]))} {unit}"

    text = _COURSE.sub(course, text)
    return _TIMES_PER.sub(
        lambda m: (
            f"{cardinal(int(m[1]))} {'time' if m[1] == '1' else 'times'} a {_PER_WORDS[m[2]]}"
            + ("." if m[0].endswith(".") and ends_sentence(m.string, m.end()) else "")
        ),
        text,
    )


def _quote_dimensions(match: re.Match[str]) -> str:
    unit = ("inch", "inches") if match[2] in '"\u201d\u2033' else ("foot", "feet")
    values = [v for v in (match[1], match[3], match[4]) if v]
    return " by ".join(f"{_words(v)} {unit[0] if v == '1' else unit[1]}" for v in values)


def _glued_inches(match: re.Match[str]) -> str:
    value = match[1]
    stop = "." if match[2] and ends_sentence(match.string, match.end()) else ""
    if _modifies_noun(match.string, match.start(), match.end() - len(match[2])):
        return f"{_words(value)}-inch{stop}"
    return f"{_words(value)} {'inch' if value == '1' else 'inches'}{stop}"


def units(text: str) -> str:
    """Numbers with units and temperatures, heights, inches, dimensions ("1920x1080") and multipliers ("3x")."""
    pattern = _unit_pattern()
    if "\u00b0" in text:
        text = _DMS.sub(_dms, text)
    text = _COORDINATE_PAIR.sub(lambda m: f"{m['a']} {_COMPASS[m['ca']]}, {m['b']} {_COMPASS[m['cb']]}", text)
    text = _DEGREE_RANGE.sub(_degree_range, text)
    text = _AREA.sub(_area, text)
    text = _MEASURE_TIMES.sub(_measure_times, text)
    text = _OIL_GRADE.sub(lambda m: f"{cardinal(int(m[1]))} W {cardinal(int(m[2]))}", text)
    text = _TIRE.sub(lambda m: f"{_words(m[1])} by {_words(m[2])} C", text)
    text = _DIMS_WITH_UNITS.sub(_dims_with_units, text)
    text = _SETS_RANGE.sub(lambda m: f"{_words(m['n'])} by {_words(m['a'])} to {_words(m['b'])}", text)
    text = _COUNT_BY.sub(_count_by, text)
    text = _NUMBER_PER_UNIT.sub(_number_per_unit, text)
    text = _BASIS_POINTS.sub(_basis_points, text)
    text = _TEMPERATURE_LETTER.sub(_temperature_letter, text)

    def replace(match: re.Match[str]) -> str:
        unit = _unit(match["unit"])
        assert unit is not None
        value = match["b"]
        if match["unit"] == "s":
            sep = match.string[match.end("b") : match.start("unit")]
            if match.string[match.end() : match.end() + 1] in ("'", "\u2019"):
                return match[0]
            if not sep and "." not in value and not match["per"] and not match["scale"] and not match["a"]:
                return match[0]  # "1990s", "100s", "5s", "iPhone 6s": plural/decade, not bare seconds
        bare = match["unit"].rstrip(".")
        dotted = match["unit"].endswith(".") or match.string[match.end() : match.end() + 1] == "."
        if len(bare) == 1 and bare.isupper() and dotted and _INITIAL_NAME_AFTER.match(match.string, match.end()):
            return match[0]  # "1 W. LaFave", "73 L. Ed. 2d": an initial in a name or a citation, no unit
        if match["scale"]:
            per_unit = _unit(match["per"]) if match["per"] else None
            per_scale = f" per {per_unit.singular}" if per_unit else ""
            return f"{'minus ' if match['neg'] else ''}{_words(value)} {match['scale']} {unit.plural}{per_scale}"
        if match["unit"] == "m":
            following = _LOWER_WORD_AFTER.match(match.string, match.end())
            if (
                not match["a"]
                and following
                and _PLURALISH.fullmatch(following[1])
                and following[1] not in _METRE_EVENTS
            ):
                return f"{_words(value)} million"  # "5 m users"; "110 m hurdles" is a race (the fifth round)
            if not match["a"] and not match["per"] and following and following[1] in _METRE_EVENTS:
                return f"{_words(value)} meter"  # "the 110 m hurdles": "one hundred ten meter hurdles"
            if following and following[1] == "ago" and not match["per"]:
                return f"{_words(value)} {'minute' if value == '1' else 'minutes'}"  # "posted 5m ago" (audit)
        veto = _UNIT_VETOES.get(match["unit"])
        if veto is not None and veto.search(_sentence_of(match.string, match.start())):
            return match[0]  # "12 pts seen in clinic": patients, left as written
        sense = _UNIT_SENSES.get(match["unit"])
        if sense is not None and not match["per"] and sense[0].search(_sentence_of(match.string, match.start())):
            unit = Unit(written=match["unit"], singular=sense[1], plural=sense[2])  # "30 ppm" on a printer (audit)
        sign = "minus " if match["neg"] else ""
        per = ""
        if match["per"]:
            per_unit = _unit(match["per"])
            per = f" per {per_unit.singular if per_unit else 'second' if match['per'] == 's' else match['per']}"
            if match["per2"]:
                second_unit = _unit(match["per2"])
                per += f" per {second_unit.singular if second_unit else match['per2']}"  # "mg/kg/day"
        if match["hyphen"]:
            return f"{sign}{_words(value)}-{unit.singular}{per}"
        one = value == "1" and not match["a"]
        if not match["a"] and not per and _modifies_noun(match.string, match.start(), match.end()):
            one = True  # "a 3.5 mm plug": the measure describes the noun, "a three point five millimeter plug"
        reading = f"{sign}{_words(value)} {unit.singular if one else unit.plural}{per}"
        if match["a"]:
            reading = f"{sign}{_words(match['a'])} to {_words(value)} {unit.plural}{per}"
        if not per and match["unit"].endswith(".") and ends_sentence(match.string, match.end(), strong=True):
            reading += "."
        return reading

    def scale(match: re.Match[str]) -> str:
        if not _PLURALISH.fullmatch(match["next"]) or match["next"] in _NOT_COUNTED:
            return match[0]  # "5M users" is five million; "221B on", "4K TV", "3M makes", "5K races" are names
        return f"{_words(match['n'])} {_SCALE_WORDS[match['s']]}"

    def inches(match: re.Match[str]) -> str:
        if match.string.count('"', 0, match.start()) % 2 == 1:  # the quote mark closes a quotation
            return match[0]
        if re.search(r"\d\s?['\u2019\u2032]\s?$", match.string[max(0, match.start() - 6) : match.start()]):
            return match[0]  # "46'40\"": seconds of an angle after its minutes
        words = previous_words(match.string, match.start(), 1)
        value = match[1]
        if words and words[-1].lower() in {"a", "an"}:
            return f"{_words(value)}-inch"
        return f"{_words(value)} {'inch' if value == '1' else 'inches'}"

    def feet_inches(match: re.Match[str]) -> str:
        feet, inches_ = int(match[1]), int(match[2])
        reading = f"{cardinal(feet)} {'foot' if feet == 1 else 'feet'} "
        reading += f"{cardinal(inches_)} inch{'' if inches_ == 1 else 'es'}"
        if match[3] and ends_sentence(match.string, match.end(), strong=True):
            reading += "."
        return reading

    text = _RECORD_WL.sub(_record_wl, text)
    text = _QUOTE_DIMENSIONS.sub(_quote_dimensions, text)
    text = _IN_BY_IN.sub(
        lambda m: (
            f"{_words(m[1])} inches by {_words(m[2])} inches"
            + ("." if m[3] and ends_sentence(m.string, m.end()) else "")
        ),
        text,
    )
    text = _GLUED_INCHES.sub(_glued_inches, text)
    text = _LUMBER_PLURAL.sub(lambda m: f"{cardinal(int(m[1]))}-by-{_plural_number(cardinal(int(m[2])))}", text)
    text = _course_or_rate(text)
    text = _HEIGHT.sub(
        lambda m: f"{cardinal(int(m[1]))} foot {cardinal(int(m[2]))}" if int(m[2]) <= 11 else m[0], text
    )  # "46'40\"" is minutes and seconds of an angle, not a height (the regression corpus)
    text = _FEET_INCHES.sub(feet_inches, text)
    text = pattern.sub(replace, text)
    text = _SCALE_SUFFIX.sub(scale, text)
    text = _INCHES.sub(inches, text)
    if "=" not in text:
        text = _DIMENSIONS.sub(_dimensions, text)
    text = _TIMES.sub(lambda m: m[0] if _in_equation(m) else f"{_words(m[1])} times", text)
    return _COMPASS_AFTER_DEGREES.sub(lambda m: _COMPASS[m[1]], text)


_TIMES_NEXT = frozenset({"in", "on", "to", "and", "or", "for", "is", "equals", "makes", "gives", "plus", "minus"})
_LUMBER_BEFORE = frozenset({"a", "an", "the", "one", "two", "three", "four", "five", "six", "some", "few", "spare",
                            "old", "new", "long", "short", "treated", "cedar", "pine"})  # fmt: skip
"""Words before "2\u00d74" that make it lumber, a noun ("a 2\u00d74 for the shelf": "a two by four"; the third
review)."""


_EXERCISES = frozenset({"squat", "squats", "bench", "press", "deadlift", "deadlifts", "row", "rows", "curl", "curls",
                        "lunge", "lunges", "dips", "pull-ups", "pullups", "push-ups", "pushups", "chin-ups", "sit-ups",
                        "crunches", "planks", "snatch", "clean", "jerk", "thrusters", "burpees", "swings", "raises",
                        "extensions", "flyes", "flies", "shrugs", "sets", "reps", "rounds", "intervals"})  # fmt: skip
"""Words a sets-by-reps shape follows ("squat 3x5", "Bench press 5\u00d75,"): read "by", never "times"."""


_ARITHMETIC = re.compile(
    r"(?i)\b(?:multipl\w*|times|product|calculat\w*|arithmetic|math|equals?|what(?:'s| is)|how much is|work out|"
    r"solve|in (?:her|his|my|your|their|our) head)\b|="
)
"""Words that make "8 \u00d7 9" arithmetic, "times" (the coordinator's sixth-round ruling)."""
_SIZE_WORDS = re.compile(
    r"(?i)\b(?:sizes?|dimensions?|dims|measur\w*|resolution|pixels?|px|ppi|dpi|inches|inch|feet|foot|ft|cm|mm|"
    r"meters?|metres?|wide|tall|high|deep|long|linear|sq|square|area|room|rooms|box|boxes|screen|display|monitor|"
    r"print|prints|photo|photos|poster|frame|canvas|paper|sheet|sheets|tile|tiles|rug|rugs|mat|board|boards|lumber|"
    r"plank|panel|panels|pallet|crate|carton|bag|bags|case|suitcase|luggage|carry-on|spinner|door|window|bed|"
    r"mattress|table|desk|grid|matrix|plot|lot|yard|garden|field|court|pool|tank|tarp|tent|sets?|reps?|rounds?|"
    r"intervals?|repeats?|blister|pack|layout)\b"
)
"""Words that make "N \u00d7 M" a size or a layout, "by" (the coordinator's sixth-round ruling)."""
_NUMBER_WORD = re.compile(
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|twenty|thirty|forty|fifty|sixty|"
    r"seventy|eighty|ninety|hundred|thousand|million|billion|oh|and|point|minus|plus)"
)
_SETS_CONTEXT = re.compile(
    r"(?i)\b(?:sets?|reps?|rounds?|intervals?|repeats?|walks?|runs?|swims?|hangs?|holds?|laps?|sprints?|"
    r"freestyle|push-?ups?|pull-?ups?|squats?|planks?|lunges?|burpees?|swings?|rows?|rest|workout|training|session)\b"
)
_DOSE_AFTER = re.compile(
    r"\s?(?:mg|mcg|\u00b5g|g|mL|ml|IU|units?)\b[ \t]+(?:capsules?|tablets?|caps|tabs|vials?|doses?)\b"
)


def _arithmetic(match: re.Match[str], values: list[str]) -> bool:
    """Whether "N \u00d7 M" is a sum: an arithmetic word or "=" in the sentence, a power after it ("3.00 \u00d7
    10^8"), a "?" after a sign written with spaces, or its product stated ("40 hours \u00d7 52 weeks" beside
    "2,080")."""
    text, start, end = match.string, match.start(), match.end()
    after = text[end : end + 2]
    if (
        _window_has(_ARITHMETIC, text, start, end)
        or after[:1] in {"^", "\u00b2", "\u00b3"}
        or after.strip()[:1] in _SUPERS
    ):
        return True
    glued = re.fullmatch(r"[\d.]+x[\d.]+(?:x[\d.]+)?", match[0]) is not None
    if not glued and after.strip()[:1] == "?":
        return True
    try:
        product = 1.0
        for v in values:
            product *= float(v)
    except ValueError:
        return False
    if not product > 1:
        return False
    given = {float(v) for v in values}
    sentence = _window(text, start, end)
    if product.is_integer():  # a number within 1e-6 of a whole product holds its digits, or six nines after a point
        digits = sentence.replace(",", "")
        if str(int(product)) not in digits and ".999999" not in digits:
            return False
        if product in given and _SIX_DECIMALS.search(sentence) is None:
            return False  # another number than the given ones that close to one of them has six decimals
    stated = (float(n.replace(",", "")) for n in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", sentence))
    return any(abs(n - product) < 1e-6 for n in stated if n not in given)


_SIX_DECIMALS = re.compile(r"\.\d{6}")


_SUPERS = frozenset("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")


def _count_by(match: re.Match[str]) -> str:
    if not match["sep"] and match["u"] == "s":
        return match[0]  # "two 2x4s": lumber plural, not seconds
    unit = _unit_word(match["u"])
    if not match["sep"] and unit is None:
        return match[0]  # "two 2x4s": lumber, not a count by a measure
    if unit is None and match["u"].lower() not in {"min", "mins", "sec", "secs", "s", "minute", "minutes", "second",
                                                  "seconds", "hour", "hours", "rep", "reps"}:  # fmt: skip
        return match[0]  # "2 x 3 people": not a measure after it
    if _DOSE_AFTER.match(match.string, match.end() + len(match["m"])) or _arithmetic(match, [match["n"], match["m"]]):
        return f"{_words(match['n'])} times "  # "2 \u00d7 200 mg capsules": two of them
    if not _window_has(_SETS_CONTEXT, match.string, match.start(), match.end()):
        return match[0]  # "4 x 5 oz pours": no sets, no dose; the other rules read it as before
    return f"{_words(match['n'])} by "


def _dimensions(match: re.Match[str]) -> str:
    """ "3x4", "3 \u00d7 4 tile": "three by four" with a unit or in a size's sentence; "times" in arithmetic ("8 \u00d7
    9 is 72", "8 \u00d7 9 in her head"); with neither, as written (the coordinator's sixth-round ruling)."""
    values = [v for v in match.groups() if v]
    following = next_word(match.string, match.end()).lower()
    if not match[3] and match.string[match.end() : match.end() + 5] == "-pack":
        return f"{_words(match[1])} by {_words(match[2])}"  # "12 x 24-pack": "twelve by twenty-four-pack" (judged)
    earlier = previous_words(match.string, match.start(), 1)
    lumber = all(v.isdecimal() and 1 <= int(v) <= 12 for v in values)
    if earlier and earlier[-1].lower() in _LUMBER_BEFORE and not match[3] and lumber:
        return " by ".join(_dimension(v) for v in values)  # "a 2\u00d74 for the shelf"
    if earlier and earlier[-1].lower() in _EXERCISES and not match[3]:
        return f"{_words(match[1])} by {_words(match[2])}"  # "Squat 5\u00d75,": sets by reps (fifth round)
    if _arithmetic(match, values):
        return " times ".join(_words(v) for v in values)
    noun_after = (
        following.isalpha()
        and following not in _TIMES_NEXT
        and following not in _NOT_MEASURED
        and not _NUMBER_WORD.fullmatch(following)
    )
    glued = "\u00d7" not in match[0] and " " not in match[0]  # "10x15", "16x25x1": a size's shape
    if noun_after or glued or _window_has(_SIZE_WORDS, match.string, match.start(), match.end()):
        return " by ".join(_dimension(v) for v in values)  # "a 3\u00d75 box", "a 28 \u00d7 19 \u00d7 12 spinner"
    rest = match.string[match.end() : match.end() + 2].strip()
    if "\u00d7" in match[0] and (
        following in _TIMES_NEXT
        or following in _NOT_MEASURED
        or not following
        or rest[:1] in {".", ",", ";", "!", "?", ")"}
    ):
        return " times ".join(_words(v) for v in values)  # with neither cue, the reading before the sixth round
    return " by ".join(_dimension(v) for v in values)


def _in_equation(match: re.Match[str]) -> bool:
    """Whether the sentence around a match holds an equals sign ("3x + 5 = 20": "3x" is three x, not three times)."""
    text = match.string
    start = max(text.rfind(mark, 0, match.start()) for mark in ".!?\n") + 1
    ends = [i for i in (text.find(mark, match.end()) for mark in "!?\n") if i >= 0]
    sentence = text[start : min(ends) if ends else len(text)]
    return "=" in sentence


# --- math ------------------------------------------------------------------------------------------------------------

_SUPERSCRIPTS = {"\u00b2": "2", "\u00b3": "3", "\u2074": "4", "\u2075": "5", "\u2076": "6", "\u207f": "n"}
_POWER = rx(
    r"(?<=[\w)])\s?\^\s?(?P<e>[-\u2212]?\d+|[a-z](?![\w]))|(?<=[A-Za-z0-9)])(?P<s>[\u00b2\u00b3\u2074-\u2076\u207f])"
)


def _power(exponent: str) -> str:
    if exponent == "2":
        return " squared"
    if exponent == "3":
        return " cubed"
    if exponent.isalpha():
        return f" to the {exponent}"
    value = int(exponent.replace("\u2212", "-"))
    if value < 0:
        return f" to the minus {ordinal(-value)}"
    return f" to the {ordinal(value)}"


_MATH_OP = rx(r"\s=\s|\S=\S|\^|[\u00b2\u00b3](?!\w)|\s[<>]\s|[\u00d7\u00f7]")
_STOP = rx(r"[.!?\n]")


class _MathSentences:
    """Which sentences of a text hold an equation or a power, found once before any operator is read (2026-11-20:
    reading "=" first had taken away the evidence that "9- 4" sits in an equation). A sentence is known by the number
    of stops before it, which reading an operator does not change; an operator beside a stop counts for the sentences
    on both sides."""

    def __init__(self, text: str) -> None:
        stops = [m.start() for m in _STOP.finditer(text)]
        bounds = [-1, *stops, len(text)]
        self.math: set[int] = set()
        for m in _MATH_OP.finditer(text):
            i = bisect.bisect_right(stops, m.start() - 1)
            self.math.add(i)
            if any(c in ".!?\n" for c in text[max(0, m.start() - 2) : m.end() + 2]):
                self.math |= {i - 1, i + 1}
        del bounds
        self._stops: tuple[str, list[int]] = (text, stops)

    def holds(self, text: str, at: int) -> bool:
        if self._stops[0] is not text:
            self._stops = (text, [m.start() for m in _STOP.finditer(text)])
        return bisect.bisect_right(self._stops[1], at - 1) in self.math


_current_math: list[_MathSentences] = []


def _inside_math(words: str | Callable[[re.Match[str]], str]) -> Callable[[re.Match[str]], str]:
    def replace(match: re.Match[str]) -> str:
        if not _current_math or not _current_math[-1].holds(match.string, match.start()):
            return match[0]
        return words(match) if callable(words) else match.expand(words)

    return replace


# One rule per operator, each only in a sentence that holds an equation or a power (2026-11-20: one replacement of
# the whole sentence was blocked by any word another rule had written in it, so a later call read what this one had
# left; now each operator is its own change).
_FUNCTION_OF = rx(r"\b([a-z])\(([a-z0-9])\)")
_COEFFICIENT = rx(r"(?<![\w.])(\d+)([a-z])\b")
_EQUALS = rx(r"\s*=\s*")
# An operator never reaches across a line break: "1 tbsp\n- 4 tbsp" is a bullet (the fourth review, 2026-11-20).
_PLUS = rx(r"(?<=[\w)])[ \t]*\+[ \t]*(?=[\w(])")
_TIMES_OP = rx(r"(?<=[\w)])[ \t]*[\u00d7*][ \t]*(?=[\w(])")
_DIVIDED = rx(r"(?<=[\w)])[ \t]*\u00f7[ \t]*(?=[\w(])")
_OVER = rx(r"(?<=[\d)])[ \t]*/[ \t]*(?=[\d(])")
_MINUS_SPACED = rx(r"(?<=[\w)])[ \t]+[-\u2212][ \t]+(?=[\w(])")
_MINUS_TIGHT = rx(r"(?<=\b[\da-z])[-\u2212](?=[\da-z]\b)")
_MINUS_UNEVEN = rx(r"(?<=\b\d)(?:[ \t]+[-\u2212][ \t]*|[ \t]*[-\u2212][ \t]+)(?=\d)")  # "9- 4 = 5"


_TIMES_BETWEEN_DIGITS = rx(r"(?<=\d)\s?\*\s?(?=\d)")
_LESS_THAN = rx(r"(?<![\w)])<\s?(?=[\d.$])(?!3(?![\w.,]))")
_MORE_THAN = rx(r"(?<![\w)])>\s?(?=[\d.$])")
"""A comparison outside an equation ("<5 ms", "> 90"); "<3" alone is a heart (2026-11-20)."""


_COMPARISON = rx(r"(?<=[\w)])\s*(?P<op>[<>])\s*(?=[\w(-])")
_OPERAND = rx(r"(?:\d[\d.,]*|[A-Za-z]|[A-Za-z]\d*|\)|.*\))")


_OPERAND_AFTER = re.compile(r"\s*(?:\d|[A-Za-z](?![A-Za-z])|\(|-\s?\d)")


def _comparison(match: re.Match[str]) -> str:
    """ "x < 10" -> "x is less than ten"; after a word that is not an operand ("rate of < 30") no "is" (2026-11-20).
    Something it compares must follow: a number, a variable or a bracket ("Job > degrees" stays as written)."""
    words = "less than" if match["op"] == "<" else "greater than"
    if not _OPERAND_AFTER.match(match.string, match.end() - len(match[0]) + match[0].index(match["op"]) + 1):
        return match[0]
    word = re.search(r"[\w)]+$", match.string[max(0, match.start() - 20) : match.start()])
    operand = word is not None and _OPERAND.fullmatch(word[0]) is not None
    return f" {'is ' if operand else ''}{words} "


def math(text: str) -> str:
    """Arithmetic and algebra in sentences that hold an equation or a power: operators, powers, "f(x)" and
    variables after a coefficient ("2x" -> "2 x")."""
    if _MATH_OP.search(text):
        _current_math.append(_MathSentences(text))
        try:
            text = _operators(text)
        finally:
            _current_math.pop()
    text = _TIMES_BETWEEN_DIGITS.sub(" times ", text)  # "6*9 cells"
    # a power outside an equation: "x^2 grows"
    return _POWER.sub(lambda m: _power(m["e"] or _SUPERSCRIPTS[m["s"]]), text)


def _operators(text: str) -> str:
    """The operators of the sentences `_MathSentences` found, one rule each."""
    if text:
        text = _POWER.sub(_inside_math(lambda m: _power(m["e"] or _SUPERSCRIPTS[m["s"]])), text)
        text = _FUNCTION_OF.sub(_inside_math(r"\1 of \2"), text)
        text = _COEFFICIENT.sub(_inside_math(r"\1 \2"), text)
        text = _EQUALS.sub(_inside_math(" equals "), text)
        text = _PLUS.sub(_inside_math(" plus "), text)
        text = _TIMES_OP.sub(_inside_math(" times "), text)
        text = _DIVIDED.sub(_inside_math(" divided by "), text)
        text = _OVER.sub(_inside_math(" divided by "), text)
        text = _MINUS_SPACED.sub(_inside_math(" minus "), text)
        text = _MINUS_TIGHT.sub(_inside_math(" minus "), text)
        text = _MINUS_UNEVEN.sub(_inside_math(" minus "), text)
        text = _COMPARISON.sub(_inside_math(_comparison), text)
    return text


def comparisons(text: str) -> str:
    """ "< 30 mL/min" -> "less than 30 mL/min", "> 90" -> "more than 90", before the amount after it is read (so the
    sign still sees its digits; 2026-11-20). "<3" alone is a heart and stays."""

    def read(words: str) -> Callable[[re.Match[str]], str]:
        def replace(match: re.Match[str]) -> str:
            before = match.string[max(0, match.start() - 12) : match.start()]
            if _OPERAND_BEFORE.search(before):
                return match[0]  # "x < 10", "(a+b) > 2": an equation's, read by `math` ("x is less than ten")
            return words

        return replace

    text = _LESS_THAN.sub(read("less than "), text)
    return _MORE_THAN.sub(read("more than "), text)


_OPERAND_BEFORE = re.compile(r"(?:(?<![\w.])[A-Za-z]|\d|\))\s*$")


# --- ranges and signs ------------------------------------------------------------------------------------------------

_RANGE = rx(
    rf"(?<![\w.,$\u20ac\u00a3\u00a5/:{_MINUS}])(?P<a>{NUM})(?:\s?{_DASH}\s?|\u2212)(?P<b>{NUM})"
    r"(?![\w%]|[.,]\d|[-\u2013\u2212/]|:\d)"
)
"""(A minus sign between two numbers with no space is a range sign too, "2001\u22122009", and a colon after a range is
punctuation, "groups of 1-20:" (2026-11-20, the examination).)"""
_FORMATION_WORDS = frozenset({"defense", "defence", "offense", "offence", "formation", "front", "alignment", "scheme",
                              "zone", "base", "look", "set", "shell"})  # fmt: skip
"""Words after a pair that make it a football formation, "a 4-3 defense": "four-three" (2026-11-20)."""
_HEIGHT_VERB = re.compile(r"(?i)\b(?:stands|stood|standing|measures|measured)\s+$")
_RANGE_TIME_WORDS = frozenset({"seconds", "minutes", "mins", "min", "hours", "hrs", "hr", "days", "weeks", "wks",
                               "months", "mos", "years", "yrs", "nights", "times", "miles", "blocks", "steps", "laps",
                               "reps", "sets", "pounds", "lbs", "inches", "feet", "points", "games", "innings",
                               "percent"})  # fmt: skip
"""Words after a pair that make it a range whoever the subject is: "He's 6-8 weeks from a full recovery", "I'm 5-10
minutes late" (the coordinator's ruling, fifth round)."""
_HEIGHT_PERSON = re.compile(
    r"(?i)(?:\b(?:he|she|i|you|they|we|he|son|daughter|brother|sister|husband|wife|dad|mom|father|mother|boyfriend|"
    r"girlfriend|kid|boy|girl|man|woman|guy|player|rookie|guard|center|forward|quarterback|receiver|pitcher|"
    r"lineman|linebacker)(?:['\u2019]s|\s+(?:is|was|are|were|am|now))|\bi['\u2019]m)\s+$"
)
"""A height needs a person before it or "stands" ("He's 6-2", "my son is 5-10", "stands 6-1"); never a plain "is"
after a noun: "The dose is 4-6 with food" is a range (the third review, 2026-11-20)."""
_LAW_BEFORE = re.compile(r"(?:\bPublic Law|\bPub\. ?L\.|\bP\.L\.)\s?$")
_DATE_WORDS = (
    "January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|"
    "Aug|Sep|Sept|Oct|Nov|Dec"
)
_DATE_DASH = rx(r"[ \t]?[\u2013\u2014][ \t]?(?=(?:" + _DATE_WORDS + r")\b)")
"""An en dash between two dates, "December second\u2013January fourth": "to" (2026-11-20, left unread)."""
_ORDINAL_END = re.compile(r"(?:first|second|third|th|\d(?:st|nd|rd|th)?|" + _DATE_WORDS + r")\.?$")
_TO_NOW = rx(r"(?<![\w.,])(?P<y>1[1-9]\d\d|20\d\d)\s?[-\u2013\u2014]\s?(?P<w>present|now|today|date)\b")
"""A year to the present, "2010\u2013present": "twenty ten to present" (2026-11-20)."""


def _looks_like_code(a: str, b: str) -> bool:
    """ "6620-1185", "30-55412", "0098-3371": digit groups no one would read as a range; pages "4120-4121" are one."""
    if not (a.isdecimal() and b.isdecimal()):
        return False
    if len(a) == len(b) and a[0] != "0" and b[0] != "0" and 0 < int(b) - int(a) < 1000:
        return False  # ascending and near: a range of pages or years (2026-11-20: they were merged)
    if (b[0] == "0" and len(b) > 1) or (a[0] == "0" and len(a) > 1 and len(b) >= 3):
        return True  # "000-1184": an account number (the regression corpus, 2026-11-20)
    if len(a) >= 5 or len(b) >= 5:
        return True
    return len(a) >= 4 and len(b) >= 4 and not (_is_year(a) and _is_year(b))


_GROUPS = rx(r"(?<![\w.,$/-])(\d+(?:-\d+){2,})(?![\w-]|\.\d)")


def digit_groups(text: str) -> str:
    """Three or more hyphenated digit groups: "20-20-20" (small numbers) is "twenty-twenty-twenty"; anything longer
    ("448-2917-03") is an identifier, read digit by digit with pauses."""

    def replace(match: re.Match[str]) -> str:
        groups = match[1].split("-")
        if all(len(g) <= 2 and g[0] != "0" for g in groups):
            return "-".join(cardinal(int(g)) for g in groups)
        return read_code(match[1])

    return _GROUPS.sub(replace, text)


def _is_year(text: str) -> bool:
    return len(text) == 4 and text.isdecimal() and 1100 <= int(text) <= 2099


_RATIO = rx(r"(?<![\w.:])(\d{1,3}):(\d{1,3})(?![\w:]|\.\d)")
_MAP_SCALE = rx(r"(?<![\w.:])(1):(\d{1,3}(?:,\d{3})+|\d{4,7})(?![\w:]|[.,]\d)")
"""A map scale, "1:50000": "one to fifty thousand" (2026-11-20)."""
"""A colon between numbers that the time rules left alone ("16:9", "3:1 odds") is a ratio."""


_RECORD_VERB = re.compile(
    r"(?i)\b(?:went|go|goes|going|undefeated at|winless at|"
    r"record(?: of| is| was| at| to| stands at| sits at)?:?)\s+$"
)
_RECORD_CHANGE = re.compile(
    r"(?i)\b(?:now|improved to|improves to|fell to|falls to|dropped to|drops to|moved to|moves to|"
    r"climbed to|rose to|sits? at|sitting at|stands? at|standing at)\s+$"
)
_RECORD_SUBJECT = re.compile(
    r"(?:\b(?i:team|teams|squad|club|we|they)|\b[A-Z][a-z]+s|\b\d+ers)(?:['\u2019]re|['\u2019]s|\s+(?:are|is|were|was|"
    r"now|sit|stand|remain|remained|stay|stayed))(?:\s+(?:now|still|only|currently))?\s+$"
)
_TEAM_FINISH = re.compile(
    r"(?:\b(?i:team|teams|squad|club|we|they)|\b[A-Z][a-z]+s|\b\d+ers)\s+(?:finished|ended|closed|went)\s+$"
)
_TEAM_PLURAL = re.compile(r"\b[Tt]he\s+(?:[A-Z][a-z]+s|\d+ers)(?:['\u2019]re|\s+(?:are|were))\s+$")
_PERSON_COPULA = re.compile(
    r"(?i)\b(?:who|someone|he|she|i|they|we|you)(?:['\u2019](?:s|re|m)|\s+(?:is|are|was|were|am))\s+$"
)
_RECORD_FOLLOW = frozenset({"", "on", "at", "this", "in", "so", "now", "overall", "against", "with", "after", "since",
                            "and", "but", "heading", "entering", "going", "through", "under", "over", "as",
                            "do"})  # fmt: skip
_POSITIONS = frozenset({"guard", "forward", "center", "centre", "quarterback", "receiver", "lineman", "linebacker",
                        "tackle", "pitcher", "catcher", "outfielder", "infielder", "shortstop", "defenseman", "winger",
                        "striker", "defender", "goalkeeper", "goalie", "wing", "sophomore", "freshman", "junior",
                        "senior", "rookie", "prospect", "recruit", "transfer", "point", "power", "small", "tight",
                        "defensive", "offensive", "middle", "outside", "running", "safety", "cornerback",
                        "setter", "hitter", "blocker", "swingman", "big"})  # fmt: skip
"""Words after a pair such as "6-2" that make it a player's height, "The 6-2 guard": "six two" (the reviewer's fifth
pass)."""
_RECORD_AFTER = frozenset({"record", "records", "season", "start", "finish", "mark", "campaign", "skid", "streak"})
_SCORE_AFTER = frozenset({"win", "wins", "victory", "victories", "loss", "losses", "defeat", "lead", "final", "rout",
                          "shutout", "blowout", "margin", "triumph", "upset", "decision", "thriller", "score", "vote",
                          "count", "tie", "draw", "split", "majority", "ruling"})  # fmt: skip
"""Words after a pair that make it a score or a vote, "a 110-104 win", "a 5-4 ruling": "to"."""
_SEASON_WORDS = re.compile(
    r"(?i)\b(?:season|seasons|bye|playoffs?|division|league|standings|streak|record|games?|team|wins?|losses|"
    r"conference|fantasy|softball|baseball|basketball|football|soccer|hockey|volleyball|lacrosse|undefeated|winless|"
    r"start|coach|roster|tournament|(?:first|last) place)\b"
)
_SCORE_BEFORE = re.compile(
    r"(?i)\b(?:score|scored|scores|vote|votes|voted|won|win|wins|beat|beats|lost|lose|loses|defeated|edged|topped|"
    r"lead|leads|led|trail|trails|trailed|tied|final|halftime|count|margin|tally|ruled|decision|split|passed|"
    r"approved|confirmed|failed|defeated)\b[^.!?;]{0,60}$"
)
"""A pair of small numbers is a win-loss record (said "seven and two"; the coordinator's sixth-round ruling) after a
record's verb ("went 0-16", "finished 9-8", "undefeated at 6-0"), before a record's noun ("a 12-4 record", "a 3-0
start"), or after a team as subject in a sentence about a sport ("Our softball team is 4-2 so far", "we're 7-2 now,
best start in years", "The Rangers are 7-2"); never after a score's or a vote's words ("won 3-1", "the vote was 5-2"),
which keep "to"."""


def _date_dash(match: re.Match[str]) -> str:
    before = match.string[max(0, match.start() - 20) : match.start()]
    return " to " if _ORDINAL_END.search(before) else match[0]


_SCORE_NOUNS = frozenset({"split", "splits"})
"""A bowling split, "the 7-10 split": "seven-ten"; a score before "win" or "lead" reads "to" as before ("a 5-1 win",
"21-17 at the half": the tune half of the regression corpus, 2026-11-20)."""
_COUNT_BEFORE = re.compile(r"(?i)\b(?:count|full count)\s+(?:was|is|at|of|went to|ran to)\s+$")
"""A baseball count, "the count was 3-2": "three-two"."""
_HOURS_CUE = re.compile(r"(?i)\b(?:hours?|open|shift|clinic|desk|office|between|from|daily)\b")


def _military_pair(a: str, b: str) -> bool:
    def ok(t: str) -> bool:
        return len(t) == 4 and t.isdecimal() and int(t[:2]) <= 23 and int(t[2:]) <= 59

    return ok(a) and ok(b) and a[0] in "012" and int(a) < int(b)


def _military_said(t: str) -> str:
    hours, minutes = t[:2], t[2:]
    head = f"oh {cardinal(int(hours))}" if hours[0] == "0" else cardinal(int(hours))
    return f"{head} hundred" if minutes == "00" else f"{head} {two_digit_tail(minutes)}"


def _record_pair(match: re.Match[str], before: str, following: str) -> bool:
    """Whether a pair of one- or two-digit numbers is a win-loss record (`_RECORD_VERB` and its neighbours)."""
    if _unit_word(following) is not None or following in _RANGE_TIME_WORDS or following in {"am", "pm", "a", "p"}:
        return False  # "Shifts are 7-9 and 9-11" stay times; "We're 5-10 minutes away" a range
    if _SCORE_BEFORE.search(before):
        return False
    if following in _RECORD_AFTER:
        return True
    if following in _SCORE_AFTER:
        return False
    if _RECORD_VERB.search(before) or _TEAM_FINISH.search(before):
        return True  # "Remember when they went 0-16?", "They finished 8-8."
    if _TEAM_PLURAL.search(before) and following in _RECORD_FOLLOW:
        return True  # "The Lakers are 5-6." (the reviewer's fifth pass)
    a, b = int(match["a"]), int(match["b"])
    height_like = 4 <= a <= 7 and b <= 11
    if _PERSON_COPULA.search(before) and not height_like and following in _RECORD_FOLLOW:
        return True  # "Fantasy football tip from someone who is 1-7", "he's 3-0 as a starter": never a range
    if not _window_has(_SEASON_WORDS, match.string, match.start(), match.end()):
        return False
    if _RECORD_CHANGE.search(before):
        return True  # "the Jets fell to 2-6 in the division"
    if following and following.isalpha() and following.islower() and _PLURALISH.fullmatch(following):
        return False  # "the twins are 4-6 inches", "we're 4-6 people": a noun follows the pair
    if _RECORD_SUBJECT.search(before):
        return True
    return re.search(r"(?i)\brecord\b[^.!?;]{0,24}\b(?:is|was|at|of)\s+$", before) is not None


_POSITION_SUBJECT = re.compile(
    r"(?i)\b(?:guard|forward|center|centre|quarterback|receiver|lineman|linebacker|pitcher|catcher|outfielder|"
    r"shortstop|defenseman|winger|striker|defender|goalkeeper|goalie|rookie|freshman|sophomore|recruit|prospect)"
    r"(?:['\u2019]s|\s+(?:is|was|stands|measures))\s+$"
)
_HEIGHT_WORDS = re.compile(
    r"(?i)\b(?:tall|taller|tallest|height|short|shorter|stands?|stood|towers?|feet|foot|inches|"
    r"plays|played|center|centre|guard|forward)\b"
)
"""A height's word in the sentence: a pair after a child is then a height, not an age ("The boy is 5-6 and tall for
his age": two fresh judges held the range wrong)."""
_ONE_PERSON = re.compile(
    r"(?i)\b(?:son|daughter|kid|boy|girl|child|baby|toddler|grandson|granddaughter|nephew|niece)"
    r"(?:['\u2019]s|\s+(?:is|was))\s+$"
)
"""A child as subject, "My son is", "The boy is": an age pair after it is a range (a span of at most two years, "4-5";
"5-11" is a height left as written); after "She's", "He's" or "I'm" a pair is as likely a height ("She's 5-6 and a
great swimmer": the reviewer's fifth pass) and stays as written."""
_HEIGHT_PAIR = re.compile(r"(?<![\w.,-])([4-7])-(\d|1[01])(?![\w-]|[.,]\d)")
_PLURAL_PEOPLE = re.compile(
    r"(?i)\b(?:players|athletes|guys|men|women|boys|girls|kids|brothers|sisters|twins|starters|linemen|guards|"
    r"forwards|centers|receivers|recruits|siblings|sons|daughters|they|we)(?:['\u2019]re|\s+(?:are|were|now))\b"
)


def _height_list(match: re.Match[str]) -> bool:
    """Two or more height-shaped pairs after a plural subject of people, one of them falling ("The players are 6-2
    and 6-5"): feet and inches, "six two and six five" (the reviewer's fifth pass); "The kids are 4-5 and 6-7", every
    pair rising, are ages."""
    if not _window_has(_PLURAL_PEOPLE, match.string, match.start(), match.end()):
        return False  # no plural subject in the sentence: none before its first pair either
    sentence = _window(match.string, match.start(), match.end())
    pairs = list(_HEIGHT_PAIR.finditer(sentence))
    if len(pairs) < 2 or not any(int(p[1]) > int(p[2]) for p in pairs):
        return False
    return _PLURAL_PEOPLE.search(sentence[: pairs[0].start()]) is not None


def _rising(a: str, b: str) -> bool:
    """Whether "a-b" goes up as a range does: as written, or as an abbreviated range ("1180-95", "1496-500", a span
    under a hundred)."""
    if int(b) > int(a):
        return True
    if len(b) < len(a):
        whole = int(a[: len(a) - len(b)] + b)
        return 0 < whole - int(a) < 100
    return False


_DOCUMENT_BEFORE = re.compile(
    r"\b(?:(?P<strong>Notice|Announcement|Revenue Ruling|Revenue Procedure|Rev\. Rul\.|Rev\. Proc\.|Publication|"
    r"Pub\.|Circular|Bulletin|Directive|Regulation|Docket|Ref\.|Table|Figure|Fig\.|Worksheet|Exhibit|Appendix|"
    r"Release|Advisory|Resolution|Ordinance|Opinion|Memorandum)|(?P<dated>Form|Schedule|Order|Case|No\.|Bill|Rule))"
    r"(?:[ \t]+(?:No\.|number|#))?[ \t]?$"
)
"""Words before a pair that make it a document's number, "Notice 2023-62", "Table 4-1", "Rev. Proc. 2024-40": never a
range ("twenty twenty-three dash sixty-two"; the reviewer's deciding pass); after "Form", "Order", "Case" or "No." only
a year and a number ("Order 2019-02"), since "Order 2-3 more" is a count."""
_PAGE_BEFORE = re.compile(r"(?i)\b(?:at|pp?\.|pages?|para(?:graph)?s?\.?)[ \t]*$")
"""Words before a pair that make it a range of pages, "at 2183-34" (a misprint is still pages, not a code)."""
_MODEL_BEFORE = re.compile(r"(?:\bModels?|\bmodels?)\s+$")


def ranges(text: str) -> str:
    """ "5-10" -> "five to ten", "1990-95" -> "nineteen ninety to ninety-five", "3-1" -> "three to one", and the ratio
    "16:9" -> "sixteen to nine"."""
    text = _DATE_DASH.sub(_date_dash, text)
    text = _TO_NOW.sub(lambda m: f"{year(int(m['y']))} to {m['w']}", text)
    text = _MAP_SCALE.sub(lambda m: f"{cardinal(int(m[1]))} to {_words(m[2])}", text)
    text = _RATIO.sub(lambda m: f"{cardinal(int(m[1]))} to {cardinal(int(m[2]))}", text)

    def replace(match: re.Match[str]) -> str:
        a, b = match["a"], match["b"]
        before = match.string[max(0, match.start() - 24) : match.start()]
        following = next_word(match.string, match.end()).lower()
        small = a.isdecimal() and b.isdecimal() and len(a) <= 2 and len(b) <= 2
        if small and following in _FORMATION_WORDS:
            return f"{_words(a)}-{_words(b)}"  # "a 4-3 defense"
        if small and 4 <= int(a) <= 7 and int(b) <= 11 and (_HEIGHT_VERB.search(before) or following == "tall"):
            return f"{_words(a)}-{_words(b)}"  # "stood 5-6 in her socks", "is 5-9 tall": a height
        timed = _unit_word(following) is not None or following in _RANGE_TIME_WORDS
        height_like = small and 4 <= int(a) <= 7 and int(b) <= 11
        at_first = re.search(r"(?i)(?:^|[.!?]\s|,\s)at\s+$", before) is not None
        if height_like and (
            following in _POSITIONS
            or (at_first and re.match(r",\s+(?:he|she|the)\b", match.string[match.end() :]))
            or (
                at_first
                and re.match(r"\s+(?:he|she)\s", match.string[match.end() :])
                and _window_has(_HEIGHT_WORDS, match.string, match.start(), match.end())
            )
        ):
            return f"{_words(a)} {_words(b)}"  # "The 6-2 guard", "At 6-11, he towers": a height (fifth pass)
        if small and _record_pair(match, before, following):
            return f"{_words(a)} and {_words(b)}"  # "went 0-16", "Our team is 4-2 so far": a record (sixth round)
        if small and 4 <= int(a) <= 7 and int(b) <= 11 and not timed and _height_list(match):
            return f"{_words(a)} {_words(b)}"  # "The players are 6-2 and 6-5": heights (the reviewer's fifth pass)
        if small and 4 <= int(a) <= 7 and int(b) <= 11 and _HEIGHT_PERSON.search(before) and not timed:
            if _POSITION_SUBJECT.search(before):
                return f"{_words(a)} {_words(b)}"  # "The forward is 6-9, 240": a player's height
            sized = _window_has(_HEIGHT_WORDS, match.string, match.start(), match.end())
            if int(a) < int(b) <= int(a) + 2 and _ONE_PERSON.search(before) and not sized:
                return f"{_words(a)} to {_words(b)}"  # "My son is 4-5": an age, "four to five" (the sixth round)
            return keep(match[0])  # "He's 6-2", "She's 5-11", "We were 4-7": as written (fourth review)
        if small and (following in _SCORE_NOUNS or _COUNT_BEFORE.search(before)):
            return f"{_words(a)}-{_words(b)}"  # "the 7-10 split", "the count was 3-2" (the fourth review)
        if _military_pair(a, b) and _HOURS_CUE.search(match.string):
            return f"{_military_said(a)} to {_military_said(b)}"  # "Clinic hours 0800-1630" (the fourth review)
        if a.isdecimal() and b.isdecimal() and _LAW_BEFORE.search(before):
            return f"{nominal(a)} dash {_words(b)}"  # "Pub. L. 118-42": a law's number
        document = _DOCUMENT_BEFORE.search(before)
        dated = a.isdecimal() and len(a) == 4 and 1900 <= int(a) <= 2039
        if document and a.isdecimal() and b.isdecimal() and (dated or (document["strong"] and not timed)):
            return document_number(a, b)  # "Notice 2023-62", "Table 4-1": a document's number (deciding pass)
        prior = previous_words(match.string, match.start(), 1)
        named = bool(prior) and prior[-1][:1].isupper() and prior[-1] not in STARTERS
        if _is_year(a) and len(b) == 2 and b.isdecimal() and b[0] == "0" and int(b) > int(a[2:]) and not named:
            return f"{year(int(a))} to {nominal(b)}"  # "In 1205\u201306": a span of years (the regression corpus)
        separator = match[0][len(a) : len(match[0]) - len(b)].strip()
        if _looks_like_code(a, b):
            if separator == "\u2013" and len(a) == len(b) and a.isdecimal() and b.isdecimal() and int(b) > int(a):
                return f"{read_code(a)} to {read_code(b)}"  # "PLTF 000001\u2013000846": a range of codes, en dash
            return read_code(match[0])
        if a.isdecimal() and b.isdecimal() and _MODEL_BEFORE.search(before):
            return f"{nominal(a)} dash {nominal(b)}"  # "Model 787-8": a model's number, "seven eighty-seven dash eight"
        if (
            a.isdecimal()
            and b.isdecimal()
            and len(a) >= 3
            and (len(b) >= 3 or len(a) >= 4)
            and not _rising(a, b)
            and not _SCORE_BEFORE.search(before)
            and following not in _SCORE_AFTER
            and not _is_year(a)
            and not _PAGE_BEFORE.search(before)
            and not (len(a) == len(b) == 3 and int(b) >= 0.8 * int(a))
        ):
            return read_code(match[0])  # "shipment 4410-882", "\u00a7 701-109": falling, so a code (the sixth round)
        if _is_year(a) and (_is_year(b) or (len(b) == 2 and b.isdecimal())):
            second = year(int(b)) if len(b) == 4 else (cardinal(int(b)) if b[0] != "0" else nominal(b))
            return f"{year(int(a))} to {second}"
        return f"{_words(a)} to {_words(b)}"

    return _RANGE.sub(replace, text)


_SIGN = rx(
    rf"(?<![\w.,)\]])(?P<sign>[{_MINUS}+])(?=\.?\d)|\u2212(?=\.?\d)"
    r"|(?:(?<=[\s(])|^)(?P<dash>\u2013)(?=\.?\d)"
)
"""(An en dash glued to a number after a space is a minus sign typeset as a dash, "from \u20130.3 to +1.1"
(2026-11-20).)"""


def signs(text: str) -> str:
    """A minus or plus sign before a number: "-5" -> "minus 5" (read as a number later)."""
    return _SIGN.sub(lambda m: "plus " if (m["sign"] or "") == "+" else "minus ", text)
