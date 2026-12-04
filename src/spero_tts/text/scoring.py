"""The English scoring normaliser, used on both sides of every WER/CER comparison (docs/ruler-design.md §5).

A prompt and a transcript of a correct reading must normalise to the same string, so that the error rate counts
what the voice got wrong and not how the text was written: "$3.50" and "three dollars and fifty cents", "8 a.m."
and "eight AM", "F.B.I." and "FBI". The core is OpenAI Whisper's EnglishTextNormalizer (vendored in
_whisper_english.py), which writes numbers as digits and US spellings. Around it sit the rules a TTS prompt needs
and Whisper's normaliser lacks: clock times, ranges, phone numbers, units, dotted initialisms, spoken parentheses
(Whisper deletes them), and the collapse of spelled-out letter and digit runs ("f b i", "9 1 1").

`score` also forgives word boundaries, which are not audible: a token on one side that equals two to four
adjacent tokens on the other ("email" / "e mail", "5551234" / "555 1234") is matched as one word, and CER is
computed with spaces removed.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from itertools import groupby
from typing import Literal, NamedTuple

import jiwer

from spero_tts.text._whisper_english import EnglishTextNormalizer

__all__ = ["ErrorRates", "WordOp", "align_words", "normalize_for_scoring", "pooled", "score"]

Op = Literal["equal", "substitute", "delete", "insert"]

_MARKS = re.compile("[\N{TRADE MARK SIGN}\N{SERVICE MARK}\N{REGISTERED SIGN}\N{COPYRIGHT SIGN}]")
_APOSTROPHES = str.maketrans(
    dict.fromkeys(
        "`\N{LEFT SINGLE QUOTATION MARK}\N{RIGHT SINGLE QUOTATION MARK}\N{SINGLE HIGH-REVERSED-9 QUOTATION MARK}"
        "\N{MODIFIER LETTER APOSTROPHE}\N{ACUTE ACCENT}",
        "'",
    )
)
_QUOTES = str.maketrans(
    dict.fromkeys(
        '"\N{LEFT DOUBLE QUOTATION MARK}\N{RIGHT DOUBLE QUOTATION MARK}\N{DOUBLE LOW-9 QUOTATION MARK}'
        "\N{DOUBLE HIGH-REVERSED-9 QUOTATION MARK}\N{LEFT-POINTING DOUBLE ANGLE QUOTATION MARK}"
        "\N{RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK}",
        " ",
    )
)
_DASH = "\N{EN DASH}"
_MINUS_SIGN = "\N{MINUS SIGN}"
_TAGS = re.compile(r"\[[^\]]*\]|<[^>]*>")  # non-speech tags such as "[music]" in ASR output
_GROUPING = re.compile(r"[(){}]")  # parentheses are read aloud in a prompt, so keep what they hold

_PHONE_10 = re.compile(r"(?<![\w.-])(?:(1)[\s.-])?\(?(\d{3})\)?[\s.-]?(\d{3})[\s.-](\d{4})(?![\w-]|\.\d)")
_PHONE_7 = re.compile(r"(?<![\w.-])(\d{3})-(\d{4})(?![\w-]|\.\d)")
_PHONE_INTL = re.compile(r"(?<![\w+])\+(\d{1,3})((?:[\s.-]\d{1,6}){2,5})(?![\w-]|\.\d)")
_PHONE_INTL_00 = re.compile(r"(?<![\w+.,-])(00[1-9]\d{0,2})((?:[\s.-]\d{1,6}){2,5})(?![\w-]|\.\d)")
_PHONE_NATL = re.compile(r"(?<![\w+.,/$-])(?:\((0\d{1,4})\)|(0\d{1,4}))((?:[\s.-]\d{2,6}){1,4})(?![\w-]|\.\d)")
_TIME_RANGE = re.compile(
    r"(?<![\w.$£€-])(\d{1,2}(?::[0-5]\d)?\s?[AaPp]\.?\s?[Mm]\.?)\s?[-" + _DASH + r"]\s?"
    r"(\d{1,2}(?::[0-5]\d)?\s?[AaPp]\.?\s?[Mm]\.?)(?![\w-])"
)
_CLOCK = re.compile(r"(?<![\d:.$£€])(\d{1,2})(?::([0-5]\d)(?![\d:])|\.([0-5]\d)(?=\s?[AaPp]\.?\s?[Mm]\b))")
_MERIDIEM = re.compile(r"(?<![A-Za-z])([AaPp])\.\s?[Mm]\.?(?![A-Za-z])")
_OCLOCK = re.compile(r"\s*\bo'?\s?clock\b", re.IGNORECASE)

_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), replacement)
    for pattern, replacement in (
        (r"\bvs\b\.?", "versus"),
        (r"\betc\b\.?", "et cetera"),
        (r"\be\.\s?g\.?(?!\w)", "for example"),
        (r"\bi\.\s?e\.?(?!\w)", "that is"),
        (r"\ba\.\s?k\.\s?a\.?(?!\w)|\baka\b", "also known as"),
        (r"\bapprox\b\.?", "approximately"),
        (r"\bmt\.(?=\s)", "mount"),
        (r"\bave\.(?=\s)", "avenue"),
        (r"\bblvd\b\.?", "boulevard"),
        (r"\bdept\b\.?", "department"),
        (r"\bcorp\b\.?", "corporation"),
        (r"\binc\b\.?", "incorporated"),
        (r"\bltd\b\.?", "limited"),
        (r"\b(?:o\.\s?k\.?|ok)(?![\w'])", "okay"),
        (r"\bno\.\s?(?=\d)|#\s?(?=\d)", "number "),
        (r"\bcannot\b", "can not"),
        (r"\ba (?=(?:hundred|thousand|million|billion|trillion)\b)", "one "),
        (r"(?<!\bone )\bninth\b", "nineth"),  # the spelling Whisper's ordinal table expects
        (r"\b(?:12|twelve)?\s*noon\b", " 12 pm"),
        (r"\b(?:12|twelve)?\s*midnight\b", " 12 am"),
        (r"(?<=\d) and a half\b", ".5"),
        (r"(?<=\band )an? (quarter|third|fourth|fifth|sixth|eighth|tenth|twelfth|sixteenth)\b", r"one \1"),
        (r"(?<!\band )\ba half\b|\bone[\s-]half\b", "half"),
        (r"([$£€])\s+(?=\d)", r"\1"),
        (r"\b(\d+)\s*¢", r"¢\1"),
        (r"¥\s?(\d[\d,]*(?:\.\d+)?)", r"\1 yen"),
        (r"₹\s?(\d[\d,]*(?:\.\d+)?)", r"\1 rupees"),
        (r"\b(\d+(?:\.\d+)?)\s+USD\b", r"\1 us dollars"),
        (r"(\bpounds?\s+(?:and\s+)?(?:[A-Za-z-]+(?:\s+[A-Za-z-]+)?|\d{1,2})\s+)pence\b", r"\1cents"),
    )
)
_FRAC_DENOMS: dict[int, tuple[str, str]] = {
    2: ("half", "halves"),
    3: ("third", "thirds"),
    4: ("quarter", "quarters"),
    5: ("fifth", "fifths"),
    6: ("sixth", "sixths"),
    8: ("eighth", "eighths"),
    10: ("tenth", "tenths"),
    12: ("twelfth", "twelfths"),
    16: ("sixteenth", "sixteenths"),
}
_MIXED_HALF = re.compile(r"(?<![\d/.])(\d+)\s+1\s?[/\N{FRACTION SLASH}]\s?2(?![\d/])")
_MIXED_FRACTION = re.compile(r"(?<![\d/.])(\d+)\s+(\d{1,2})\s?[/\N{FRACTION SLASH}]\s?(\d{1,2})(?![\d/])")
_FRACTION = re.compile(r"(?<![\d/.])(\d{1,2})\s?[/\N{FRACTION SLASH}]\s?(\d{1,2})(?![\d/])")
_ROMAN = re.compile(r"\b(?=[IVX]{2,}\b)(X{0,3})(IX|IV|V?I{0,3})\b")  # "World War II"; never a lone "I"
_ROMAN_ONE = re.compile(r"\b(War|Part|Phase|Type|Stage|Chapter|Title|Act|Volume|Book) I\b")  # a lone "I" only here
_MONTHS = (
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
)
_MONTH_ABBREVIATION = re.compile(r"\b(jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\.\s?(?=\d)", re.IGNORECASE)
_DOTTED_INITIALISM = re.compile(r"\b(?:[A-Za-z]\.){2,}")

_MONEY_SCALE = re.compile(r"([$£€])(\d+(?:\.\d+)?)(k|mn|m|bn|b|tn|t)\b", re.IGNORECASE)  # "$1.2M", not "$10 T-shirts"
_SCALES = {
    "k": "thousand",
    "m": "million",
    "mn": "million",
    "b": "billion",
    "bn": "billion",
    "t": "trillion",
    "tn": "trillion",
}

_UNITS: dict[str, tuple[str, str]] = {
    "km/h": ("kilometer per hour", "kilometers per hour"),
    "kph": ("kilometer per hour", "kilometers per hour"),
    "mph": ("mile per hour", "miles per hour"),
    "km": ("kilometer", "kilometers"),
    "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"),
    "kg": ("kilogram", "kilograms"),
    "mg": ("milligram", "milligrams"),
    "ml": ("milliliter", "milliliters"),
    "lb": ("pound", "pounds"),
    "lbs": ("pound", "pounds"),
    "oz": ("ounce", "ounces"),
    "ft": ("foot", "feet"),
    "mi": ("mile", "miles"),
    "yd": ("yard", "yards"),
    "yds": ("yard", "yards"),
    "kb": ("kilobyte", "kilobytes"),
    "mb": ("megabyte", "megabytes"),
    "gb": ("gigabyte", "gigabytes"),
    "tb": ("terabyte", "terabytes"),
    "hz": ("hertz", "hertz"),
    "khz": ("kilohertz", "kilohertz"),
    "mhz": ("megahertz", "megahertz"),
    "ghz": ("gigahertz", "gigahertz"),
    "kw": ("kilowatt", "kilowatts"),
    "kwh": ("kilowatt hour", "kilowatt hours"),
    "hr": ("hour", "hours"),
    "hrs": ("hour", "hours"),
    "min": ("minute", "minutes"),
    "mins": ("minute", "minutes"),
    "sec": ("second", "seconds"),
    "secs": ("second", "seconds"),
    "mbps": ("mbps", "mbps"),
    "gbps": ("gbps", "gbps"),
    "kbps": ("kbps", "kbps"),
    "mmhg": ("mmhg", "mmhg"),
    "ms": ("millisecond", "milliseconds"),
    "tsp": ("teaspoon", "teaspoons"),
    "tbsp": ("tablespoon", "tablespoons"),
    "mw": ("megawatt", "megawatts"),
    "mpg": ("mile per gallon", "miles per gallon"),
    "db": ("decibel", "decibels"),
}
_CANON_COMPOUND_UNITS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bmegabits?\s+per\s+second\b"), "mbps"),
    (re.compile(r"\bgigabits?\s+per\s+second\b"), "gbps"),
    (re.compile(r"\bkilobits?\s+per\s+second\b"), "kbps"),
    (re.compile(r"\bmillimeters?\s+of\s+mercury\b"), "mmhg"),
)
_UNIT = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s?(" + "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_DEGREES = re.compile(r"\s?°\s?([FC])\b|\s?°")

_RANGE = re.compile(r"(?<![\w.$£€-])(\d{1,4})\s?[-" + _DASH + r"]\s?(\d{1,4})(?![\w-]|[.,]\d)")
_MINUS = re.compile(r"(?<![\w.])[-" + _MINUS_SIGN + r"](?=\d)")
_PERCENT_SIGN = re.compile(r"(?<=\d)\s*%(?!\w)")
_SYMBOLS = (
    ("&", " and "),
    ("@", " at "),
    ("+", " plus "),
    ("=", " equals "),
    ("\N{PLUS-MINUS SIGN}", " plus or minus "),
    ("\N{DIVISION SIGN}", " divided by "),
)
_LETTER_PREFIX = re.compile(r"\b([A-Za-z])-(?=[A-Za-z]{2,}\b)")  # "e-mail", "T-shirt", "X-ray"

_LEADING_POINT = re.compile(r"(?<![\w.])\.(?=\d)")
_MONTH_ORDINAL = re.compile(r"\b(" + "|".join(_MONTHS) + r") (\d{1,2})(?:st|nd|rd|th)\b")
_SPOKEN_UNIT = re.compile(
    r"(?<!\S)(\d+(?:\.\d+)?|one) ("
    + "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True) if u.replace(" ", "").isalpha())
    + r")(?!\S)"
)  # a unit left abbreviated after a spelled number ("nine km")
_SINGULAR_TO_PLURAL: dict[str, str] = {
    **{singular: plural for singular, plural in _UNITS.values() if singular != plural and singular != "pound"},
    "meter": "meters",
    "liter": "liters",
    "gram": "grams",
    "watt": "watts",
    "inch": "inches",
}
_ATTRIBUTIVE_UNIT = re.compile(
    r"(?<!\S)(\d+(?:\.\d+)?) ("
    + "|".join(re.escape(u) for u in sorted(_SINGULAR_TO_PLURAL, key=len, reverse=True))
    + r")(?=\s|$)"
)
_MIZ = re.compile(r"\bmiz\b")
_DECIMAL = re.compile(r"([+-]?)(\d+)\.(\d+)(%?)")


@cache
def _whisper() -> EnglishTextNormalizer:
    return EnglishTextNormalizer()


def normalize_for_scoring(text: str) -> str:
    """Return the comparison form of `text`: lower case, numbers as digits, US spelling, no punctuation."""
    normalized = _whisper()(_prepare(text))
    normalized = _LEADING_POINT.sub("0.", normalized)
    normalized = _MONTH_ORDINAL.sub(lambda m: f"{m[1]} {'one' if m[2] == '1' else m[2]}", normalized)
    normalized = _SPOKEN_UNIT.sub(_unit, normalized)
    for pattern, replacement in _CANON_COMPOUND_UNITS:
        normalized = pattern.sub(replacement, normalized)
    normalized = _ATTRIBUTIVE_UNIT.sub(lambda m: f"{m[1]} {_SINGULAR_TO_PLURAL[m[2]]}", normalized)
    normalized = _MIZ.sub("ms", normalized)
    return " ".join(_tidy_number(token) for token in _collapse_runs(normalized.split()))


def _phone_intl(match: re.Match[str], *, plus: bool) -> str:
    groups = [g for g in re.split(r"[\s.-]", match[2]) if g]
    if len(match[1]) + sum(len(g) for g in groups) < 8:
        return match[0]
    return ("+" if plus else "") + match[1] + "".join(groups)


def _phone_natl(match: re.Match[str]) -> str:
    head = match[1] or match[2]
    groups = [g for g in re.split(r"[\s.-]", match[3]) if g]
    total = len(head) + sum(len(g) for g in groups)
    if not 9 <= total <= 12:
        return match[0]
    if not match[1] and not any(g.startswith("0") for g in groups):
        return match[0]
    return head + "".join(groups)


def _fraction_words(num: int, den: int, *, bare_half: bool = True) -> str | None:
    if not (0 < num < den) or den not in _FRAC_DENOMS:
        return None
    if (num, den) == (1, 2) and bare_half:
        return "half"
    singular, plural = _FRAC_DENOMS[den]
    return f"one {singular}" if num == 1 else f"{num} {plural}"


def _mixed_fraction(match: re.Match[str]) -> str:
    words = _fraction_words(int(match[2]), int(match[3]), bare_half=False)
    return f"{match[1]} and {words}" if words is not None else match[0]


def _fraction(match: re.Match[str]) -> str:
    words = _fraction_words(int(match[1]), int(match[2]))
    return f" {words} " if words is not None else match[0]


def _prepare(text: str) -> str:
    text = unicodedata.normalize("NFKC", _MARKS.sub(" ", text)).translate(_APOSTROPHES).translate(_QUOTES)
    text = _LEADING_POINT.sub("0.", text)
    text = _PHONE_10.sub(lambda m: "".join(group for group in m.groups() if group), text)
    text = _PHONE_7.sub(lambda m: "".join(m.groups()), text)
    text = _PHONE_INTL.sub(lambda m: _phone_intl(m, plus=True), text)
    text = _PHONE_INTL_00.sub(lambda m: _phone_intl(m, plus=False), text)
    text = _PHONE_NATL.sub(_phone_natl, text)
    text = _GROUPING.sub(" ", _TAGS.sub(" ", text))
    text = _TIME_RANGE.sub(r"\1 to \2", text)
    text = _CLOCK.sub(_clock, text)
    text = _MIXED_HALF.sub(r"\1.5", text)
    text = _MIXED_FRACTION.sub(_mixed_fraction, text)
    text = _FRACTION.sub(_fraction, text)
    text = _MERIDIEM.sub(lambda m: f" {m[1].lower()}m", text)
    text = _OCLOCK.sub("", text)
    for pattern, replacement in _REWRITES:
        text = pattern.sub(replacement, text)
    text = _MONTH_ABBREVIATION.sub(lambda m: _month(m[1]) + " ", text)
    text = _DOTTED_INITIALISM.sub(lambda m: m[0].replace(".", "") + " ", text)
    text = _ROMAN.sub(_roman, _ROMAN_ONE.sub(r"\1 1", text))
    text = _MONEY_SCALE.sub(lambda m: f"{m[1]}{m[2]} {_SCALES[m[3].lower()]}", text)
    text = _UNIT.sub(_unit, text)
    text = _DEGREES.sub(lambda m: {"F": " degrees fahrenheit", "C": " degrees celsius"}.get(m[1], " degrees"), text)
    text = _RANGE.sub(r"\1 to \2", text)
    text = _MINUS.sub("minus ", text)
    for symbol, word in _SYMBOLS:
        text = text.replace(symbol, word)
    text = _PERCENT_SIGN.sub(" percent ", text)
    return _LETTER_PREFIX.sub(r"\1", text)


def _clock(match: re.Match[str]) -> str:
    # The digits Whisper's number normaliser makes of the spoken time: "seven thirty" is 730, "seven oh five" 705.
    hour, minute = str(int(match[1])), match[2] or match[3]
    return hour if minute == "00" else hour + minute


def _roman(match: re.Match[str]) -> str:
    if not match[0]:
        return ""
    tens, ones = match.groups()
    return str(10 * len(tens) + {"IX": 9, "IV": 4}.get(ones, 5 * ones.count("V") + ones.count("I")))


def _month(abbreviation: str) -> str:
    prefix = abbreviation.lower()[:3]
    return next(month for month in _MONTHS if month.startswith(prefix))


def _unit(match: re.Match[str]) -> str:
    singular, plural = _UNITS[match[2].lower()]
    return f"{match[1]} {singular if match[1] in {'1', 'one'} else plural}"


def _tidy_number(token: str) -> str:
    """Drop the zeros Whisper keeps only for spoken digits: "oh nine" is 09 but "09" is 9; "12.50" is 12.5."""
    if token.isascii() and token.isdigit():
        token = token.lstrip("0") or "0"
        return "one" if token == "1" else token
    decimal = _DECIMAL.fullmatch(token)
    if decimal is None:
        return token
    sign, whole, fraction, percent = decimal.groups()
    whole, fraction = whole.lstrip("0") or "0", fraction.rstrip("0")
    return f"{sign}{whole}.{fraction}{percent}" if fraction else f"{sign}{whole}{percent}"


def _run_kind(token: str) -> str | None:
    if len(token) == 1 and "a" <= token <= "z":
        return "letter"
    if (len(token) == 1 and "0" <= token <= "9") or token == "one":
        return "digit"
    return None


def _collapse_runs(tokens: list[str]) -> list[str]:
    """Join runs of single letters ("f b i" -> "fbi") and of single digits ("9 one one" -> "911").

    Whisper already joins spelled digit runs ("nine one one" -> "911") and writes a lone 1 as "one", so a digit
    run counts "one" as 1. Letters and digits are never joined to each other, so "a 7 x 29 b" stays as it is.
    """
    out: list[str] = []
    for kind, group in groupby(tokens, key=_run_kind):
        run = list(group)
        if kind is None or len(run) == 1:
            out.extend(run)
        else:
            out.append("".join("1" if token == "one" else token for token in run))
    return out


@dataclass(frozen=True, slots=True)
class ErrorRates:
    """Word and character error rates of one hypothesis against one reference, after normalisation.

    `ref_words` counts the reference after word-boundary reconciliation. CER is over characters with spaces
    removed. With an empty reference, the rates are the error counts themselves (divided by 1, not 0).
    """

    wer: float
    cer: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_words: int
    hyp_words: int
    char_errors: int = 0
    ref_chars: int = 0

    @property
    def word_errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions


class WordOp(NamedTuple):
    op: Op
    ref: str | None
    hyp: str | None


def score(reference: str, hypothesis: str) -> ErrorRates:
    ref_tokens, hyp_tokens = _aligned_tokens(reference, hypothesis)
    ref_text, hyp_text = "".join(ref_tokens), "".join(hyp_tokens)
    char_errors = _char_errors(ref_text, hyp_text)
    if not ref_tokens or not hyp_tokens:
        substitutions, deletions, insertions, hits = 0, len(ref_tokens), len(hyp_tokens), 0
    else:
        words = jiwer.process_words(" ".join(ref_tokens), " ".join(hyp_tokens))
        substitutions, deletions, insertions, hits = words.substitutions, words.deletions, words.insertions, words.hits
    return ErrorRates(
        wer=(substitutions + deletions + insertions) / max(len(ref_tokens), 1),
        cer=char_errors / max(len(ref_text), 1),
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        hits=hits,
        ref_words=len(ref_tokens),
        hyp_words=len(hyp_tokens),
        char_errors=char_errors,
        ref_chars=len(ref_text),
    )


def align_words(reference: str, hypothesis: str) -> list[WordOp]:
    """Word alignment of the normalised texts, for finding skipped, inserted and replaced words."""
    ref_tokens, hyp_tokens = _aligned_tokens(reference, hypothesis)
    if not ref_tokens or not hyp_tokens:
        return [WordOp("delete", word, None) for word in ref_tokens] + [
            WordOp("insert", None, word) for word in hyp_tokens
        ]
    words = jiwer.process_words(" ".join(ref_tokens), " ".join(hyp_tokens))
    ops: list[WordOp] = []
    for chunk in words.alignments[0]:
        refs = ref_tokens[chunk.ref_start_idx : chunk.ref_end_idx]
        hyps = hyp_tokens[chunk.hyp_start_idx : chunk.hyp_end_idx]
        if chunk.type == "delete":
            ops.extend(WordOp("delete", word, None) for word in refs)
        elif chunk.type == "insert":
            ops.extend(WordOp("insert", None, word) for word in hyps)
        else:
            op: Op = "equal" if chunk.type == "equal" else "substitute"
            ops.extend(WordOp(op, ref, hyp) for ref, hyp in zip(refs, hyps, strict=True))
    return ops


def pooled(rates: Iterable[ErrorRates]) -> ErrorRates:
    """Corpus-level rates: total errors over total reference words (and characters), not a mean of ratios."""
    items = list(rates)
    word_errors = sum(r.word_errors for r in items)
    ref_words, ref_chars = sum(r.ref_words for r in items), sum(r.ref_chars for r in items)
    char_errors = sum(r.char_errors for r in items)
    return ErrorRates(
        wer=word_errors / max(ref_words, 1),
        cer=char_errors / max(ref_chars, 1),
        substitutions=sum(r.substitutions for r in items),
        deletions=sum(r.deletions for r in items),
        insertions=sum(r.insertions for r in items),
        hits=sum(r.hits for r in items),
        ref_words=ref_words,
        hyp_words=sum(r.hyp_words for r in items),
        char_errors=char_errors,
        ref_chars=ref_chars,
    )


def _aligned_tokens(reference: str, hypothesis: str) -> tuple[list[str], list[str]]:
    ref_tokens = normalize_for_scoring(reference).split()
    hyp_tokens = normalize_for_scoring(hypothesis).split()
    ref_vocabulary, hyp_vocabulary = set(ref_tokens), set(hyp_tokens)
    return _join_split_words(ref_tokens, hyp_vocabulary), _join_split_words(hyp_tokens, ref_vocabulary)


def _join_split_words(tokens: list[str], other: set[str], max_parts: int = 4) -> list[str]:
    """Join 2-4 adjacent tokens whose concatenation is a token of the other side ("e mail" against "email")."""
    out: list[str] = []
    index = 0
    while index < len(tokens):
        for width in range(min(max_parts, len(tokens) - index), 1, -1):
            joined = "".join(tokens[index : index + width])
            if joined in other:
                out.append(joined)
                index += width
                break
        else:
            out.append(tokens[index])
            index += 1
    return out


def _char_errors(reference: str, hypothesis: str) -> int:
    if not reference or not hypothesis:
        return max(len(reference), len(hypothesis))
    chars = jiwer.process_characters(reference, hypothesis)
    return chars.substitutions + chars.deletions + chars.insertions
