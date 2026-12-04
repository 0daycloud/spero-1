"""Identifiers and numbers used as names: ISBNs, VINs, order and confirmation codes, flight and room numbers, street
addresses, model numbers, IP addresses, version numbers and letter-digit tokens ("B12", "A7X-29B").

US conventions (docs/normaliser.md §2):
- codes are read character by character, digits one by one with "zero", hyphens as pauses: "order A7X-29B" is
  "order A seven X, two nine B";
- numbers used as names are read in pairs: "Room 204" is "room two oh four", "Flight 1523" "flight fifteen
  twenty-three", "742 Evergreen Terrace" "seven forty-two Evergreen Terrace", "Boeing 747" "Boeing seven
  forty-seven";
- short model names keep their numbers whole: "B12" is "B twelve", "F-150" "F one fifty", "COVID-19" "COVID
  nineteen";
- versions are read with "point": "v2.3.1" is "version two point three point one", "Web 2.0" "two point oh";
- IP addresses are read with "dot", each part in pairs: "192.168.1.1" is "one ninety-two dot one sixty-eight dot one
  dot one".
"""

from __future__ import annotations

import re

from spero_tts.text.normalise.context import STARTERS, next_word, previous_words
from spero_tts.text.normalise.frozen import keep, rx
from spero_tts.text.normalise.lexicon import lexicon
from spero_tts.text.normalise.numbers import cardinal, decimal, digits, nominal, plural_word, year
from spero_tts.text.normalise.timeparts import MONTHS
from spero_tts.text.normalise.wordlist import is_word

__all__ = ["alphanumerics", "cued_codes", "ip_addresses", "nominal_numbers", "read_code", "versions"]

_VOWELS = set("AEIOUaeiou")


_WORD_AND_NUMBER = rx(r"([A-Z]{4,})(\d{1,2})")
"""A promo-style code, a word and a small number ("HARVEST30"): the word is said and the number read whole. Only an
English word counts ("SAVE20", "WELCOME10", "FALL25"); "HLJA0", "GHTE44" are letters and digits one by one."""


def read_code(code: str) -> str:
    """Character by character: letters in capitals, digits one by one, hyphens and spaces as pauses."""
    word = _WORD_AND_NUMBER.fullmatch(code)
    if word is not None and is_word(word[1]):
        return (
            f"{word[1]} {cardinal(int(word[2]))}"  # "SAVE20"; "HLJA0" is letters (2026-11-20: any run with a vowel was)
        )
    groups = [g for g in re.split(r"[-\u2013\u2212\s/.]+", code) if g]
    out = []
    for group in groups:
        words = []
        for run in re.findall(r"[A-Za-z]+|\d+", group):
            words.append(digits(run) if run.isdecimal() else " ".join(run.upper()))
        out.append(" ".join(words))
    return ", ".join(out)


# --- codes with a cue word -------------------------------------------------------------------------------------------

_ISBN = rx(r"\bISBN(?:-(1[03]))?:?\s*((?:\d[\s-]?){9,12}[\dX])\b")
_VIN = rx(r"\bVIN:?\s*([A-HJ-NPR-Z0-9]{17})\b")
_CODE_CUES = (
    r"order|confirmation|tracking|reference|booking|account|case|ticket|claim|invoice|member|membership|policy|"
    r"serial|reservation|transaction|routing|patient|license|licence|plate|ending in|ends in|number|RMA|"
    r"voucher|coupon|promo|gift card|card|pin|PIN|passcode|pass code|access code|code|ID|ref|SKU|UPC|postcode|"
    r"postal code|zip code|ZIP code|ZIP"
)
_CUED = rx(
    r"\b(?P<cue>"
    + _CODE_CUES
    + r")(?P<mid>\.?(?:\s+(?:number|no\.?|code|ID))?(?:\s+(?:is|was|reads|read))?[:,]?\s*\(?(?:#\s?)?)"
    r"(?P<code>\d{3,4}(?: \d{3,4}){1,3}(?![\d,.]\d)|(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{2,8} \d{2,4}(?![\d,.]\d)"
    r"|(?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{2,}[A-Z0-9]|(?-i:[A-Z]{1,4}) \d{4,})(?![\w-])",
    re.IGNORECASE,
)
# fmt: off
STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "D C", "FL": "Florida", "GA": "Georgia", "HI": "Hawaii",
    "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky",
    "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota",
    "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island",
    "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
    "PR": "Puerto Rico",
}
# fmt: on
"""USPS state codes, said in full before a ZIP code ("Boise, ID 83702": "Boise, Idaho, eight three seven ...")."""
_STATE_ZIP = rx(r"\b(?P<st>" + "|".join(STATES) + r")(?P<sep>,?\s)(?P<zip>\d{5})(?:-(?P<plus>\d{4}))?\b")
_SPACED_GROUPS = rx(r"(?<![\w.,$£€¥+-])(\d{3,5}(?: \d{3,5}){2,})(?![\w%°]|[.,]\d)")
"""Three or more groups of 3 to 5 digits with single spaces between them, as a tracking or card number is written
("LH 4402 7781 9035", "4111 1111 1111 1111"): an identifier, read digit by digit with a pause between the groups
(2026-11-20, `docs/normalise-rule.md`; it had read each group as a number). At least two groups have four digits or
more, or one starts with a zero; a run of years ("1999 2000 2001") and a list of round numbers ("100 200 300") are left
to the other rules."""


_SPACED_CUES = re.compile(
    r"(?i)\b(?:card|account|acct|tracking|track|number|no|code|reference|ref|confirmation|booking|IBAN|ID|serial|"
    r"order|ticket|policy|member|membership|routing|PIN|voucher|gift)\b[^.!?\n]{0,24}$"
)
_UNIT_NEXT = re.compile(r"\s?(?:%|[a-zA-Z\u00b0\u00b5]{1,5}\b\.?)")


def _clock_like(group: str) -> bool:
    return len(group) == 4 and int(group[:2]) < 24 and int(group[2:]) < 60


def _spaced_groups(match: re.Match[str]) -> str:
    groups = match[1].split()
    following = _UNIT_NEXT.match(match.string, match.end())
    if following is not None and lexicon().unit(following[0].strip().rstrip(".")) is not None:
        return match[0]  # "1250 3400 5600 ft": measures in a list (2026-11-20)
    cue = _SPACED_CUES.search(match.string[max(0, match.start() - 40) : match.start()]) is not None
    if all(_clock_like(g) for g in groups) and not cue:
        return match[0]  # "open 0800 1200 1600 daily": times, unless a word says it is a code
    if all(len(g) == 4 and 1100 <= int(g) <= 2099 for g in groups):
        return match[0]
    if sum(len(g) >= 4 for g in groups) < 2 and not any(g.startswith("0") for g in groups):
        return match[0]  # "100 200 300": a list of numbers, not an identifier
    if all(g.endswith("00") and not g.startswith("0") for g in groups):
        return match[0]  # "12000 15000 18000": round numbers in a list
    return read_code(match[1])


_CUE_HASH = rx(r"\b([A-Za-z]{2,})[ \t]?#(?=[ \t]+(?:is|was)\b|:)", holds=False)
"""A word and "#" before "is" or ":": "claim # is", "meter # is", "prior auth #:" -> "... number is" (the third and
fourth reviews, 2026-11-20); written for the cued-code rule to read."""
_ENDING = rx(
    r"(?P<head>\b(?:account|acct\.?|card|checking|savings|Visa|Mastercard|Amex|Discover|debit|credit|number|no\.?)"
    r"(?:[ \t]+on[ \t]+file)?[ \t]+(?:ending|ending in|ending with|that ends in|ends in|ends with)[:,]?[ \t]+"
    r"(?:#[ \t]?)?)[-\u2013]?(?P<digits>\d{2,6})\b(?![\w,.]\d)",
    re.IGNORECASE,
)
"""The last digits of an account or a card: "account ending 7781", digit by digit (the third review, 2026-11-20);
"the number on file ends in \u20134471", the dash before them dropped (the fourth review)."""
_MASKED = rx(
    r"(?<![\w*\u2022])(?P<mask>(?:(?:\*{2,8}|[xX]{4,8}|\u2022{2,8}|[xX]{3}(?=[ \t.-](?:[xX*\u2022]|\d{4}\b)))"
    r"[ \t.-]?){1,4})(?P<digits>\d{4})\b(?![\w,.]\d|\*)"
)
"""A masked card or account number, "**** **** **** 4421", "XXXX XXXX XXXX 1209", "***1234", "****** 4410": the
mask said as "ending in" (not after "ending" or "last four") and the visible digits one by one (the reviewer's fifth
pass: the X marks were spelled, a bare mask's digits read as a cardinal); a mask is two or more marks of one kind
(four for X) before the last four digits, never Markdown's bold ("**2024**") or a Roman numeral ("XX 1986"; the fourth
review, 2026-11-20)."""
_ENDING_BEFORE = re.compile(r"(?i)\b(?:ending(?: in| with)?|ends (?:in|with)|last (?:four|4)(?: digits)?)[:,]?[ \t]*$")


def _masked(match: re.Match[str]) -> str:
    before = match.string[max(0, match.start() - 30) : match.start()]
    prefix = "" if _ENDING_BEFORE.search(before) else "ending in "
    return f"{prefix}{read_code(match['digits'])}"


_AIRCRAFT = rx(
    r"\b(?:(?P<maker>Boeing|Airbus)[ \t]+(?P<a>A)?(?P<n>[1-9]\d{2})(?:-(?P<v>\d{1,3}(?:[A-Z]{1,3})?|MAX[ \t]?\d{1,2}))?"
    r"|(?P<n2>7[0-9]7)[ \t]+MAX[ \t]?(?P<v2>\d{1,2}))\b"
)


def _aircraft(match: re.Match[str]) -> str:
    """ "Boeing 737-800": "Boeing seven thirty-seven eight hundred"; "Airbus A320": "Airbus A three twenty"; "737 MAX
    8": "seven thirty-seven MAX eight" (the fourth review)."""
    if match["n2"]:
        n2 = match["n2"]
        return f"{cardinal(int(n2[0]))} {nominal(n2[1:])} MAX {cardinal(int(match['v2']))}"
    n = match["n"]
    model = f"{cardinal(int(n[0]))} {nominal(n[1:]) if n[1] != '0' else 'oh ' + cardinal(int(n[2]))}"
    reading = f"{match['maker']} {'A ' if match['a'] else ''}{model}"
    if match["v"]:
        v = match["v"]
        reading += " " + (v.replace("MAX", "MAX ").replace("  ", " ") if v.startswith("MAX") else _variant(v))
    return reading


def _variant(v: str) -> str:
    digits = re.match(r"\d+", v)
    assert digits is not None
    rest = v[digits.end() :]
    return cardinal(int(digits[0])) + ("" if not rest else " " + " ".join(rest))


_CUED_LETTERS = rx(
    r"\b(?P<cue>ticker|symbol|code|codes|station|call sign|callsign|call letters|plate|plates|initials|extension|"
    r"monogram|airport|airline|abbreviation|abbreviated|tag)(?P<mid>(?:\s+(?:is|was|of|reads|read|as))?[:,]?\s+)"
    r"(?P<tok>[A-Z]{2,6})\b(?![\w'-])(?:(?<=[A-Z])(?=[ \t-]\d{2,4}(?![\w,.]\d|\d))[ \t-]\d{2,4})?",
    re.IGNORECASE,
)
# fmt: off
_NOT_IDENTIFIERS = frozenset({
    "red", "blue", "green", "black", "white", "orange", "yellow", "purple", "pink", "gray", "grey", "brown", "gold",
    "silver", "alpha", "bravo", "zero", "one", "two", "and", "the", "for", "not", "all",
})
# fmt: on
"""Capital words after "code" that are words, not identifiers ("code RED")."""


def _cued_letters(match: re.Match[str]) -> str:
    """A capital token after its own cue word is an identifier, spelled ("ticker AAPL", "airport code ORD", "station
    KQED", "the initials JRM"), whatever the acronym rules would make of it alone (2026-11-20); never an English word
    ("ticker TAPE"), and not in a clause written in capitals (precision before recall, 2026-11-20)."""
    token = match["tok"]
    if not token.isupper() or token.lower() in _NOT_IDENTIFIERS or is_word(token):
        return match[0]  # "ticker TAPE", "the tag SALE", "the code is FREE": words, left as written (2026-11-20)
    if _shouted(match.string, match.start("tok")):
        return match[0]
    tail = match.string[match.end("tok") : match.end()]
    digits = _PLATE_DIGITS.match(match.string, match.end("tok"))
    if digits and match.end() > match.end("tok") and match["cue"].lower() in {"plate", "plates", "tag"}:
        return f"{match['cue']}{match['mid']}{' '.join(token)} {read_code(digits[1])}"  # "plate is ABC 1234"
    return f"{match['cue']}{match['mid']}{' '.join(token)}{tail}"


_PLATE_DIGITS = re.compile(r"[ \t-](\d{2,4})(?![\w,.]\d|\d)")


_CAPS_WORD = re.compile(r"\b[A-Z]{2,}\b")


def _shouted(text: str, at: int) -> bool:
    """Whether the words around a capital token are capitals too ("THE CODE IS FREE"): a shouted clause."""
    window = text[max(0, at - 30) : at + 30]
    return len(_CAPS_WORD.findall(window)) >= 3


_CODE_CITATION = rx(
    r"\b(?P<title>\d{1,3})\s(?P<code>U\.S\.C\.|USC|C\.F\.R\.|CFR)\s?(?P<sign>\u00a7{1,2}\s?|section\s)?"
    r"(?P<sec>\d{1,6}(?:\.\d{1,6})?)(?P<sub>(?:\([a-zA-Z0-9]{1,4}\))*)(?![\w.]\d)"
)
"""A United States Code or Code of Federal Regulations citation, "42 U.S.C. 16091(a)(3)", "40 C.F.R. 35.6015": the title
as a number, the code spelled, the section in pairs (its part and section split by "point"), the subsections
letter by letter (2026-11-20)."""


def _section_number(written: str) -> str:
    whole, _, rest = written.partition(".")
    head = nominal(whole) if len(whole) <= 4 else digits(whole, "oh")
    return head + (f" point {digits(rest, 'oh')}" if rest else "")


def _code_citation(match: re.Match[str]) -> str:
    letters = " ".join(c for c in match["code"] if c.isalpha())
    subs = [p for p in re.findall(r"\(([a-zA-Z0-9]{1,4})\)", match["sub"])]
    sub = "".join(f" {cardinal(int(p)) if p.isdecimal() else p.upper() if len(p) == 1 else p}" for p in subs)
    section = "section " if match["sign"] else ""
    return f"{cardinal(int(match['title']))} {letters} {section}{_section_number(match['sec'])}{sub}"


_CITY_BEFORE = re.compile(r"\b[A-Z][a-z]+(?:[ -][A-Z][a-z]+){0,2},\s$")
_ZIP_CUE = re.compile(r"(?i)\b(?:zip|zip code|zipcode|postal code|address)\b")


def _state_zip(match: re.Match[str]) -> str:
    """ "Chicago, IL 60601" -> "Chicago, Illinois six oh six oh one": a state before a ZIP code when a city stands
    before it or the sentence speaks of a ZIP code or an address (2026-11-20, precision before recall: "Order ID
    48213", "Code IN 12345", "Pick 10 OR 20000" are not addresses)."""
    before = match.string[max(0, match.start() - 40) : match.start()]
    if not (_CITY_BEFORE.search(before) or _ZIP_CUE.search(match.string[max(0, match.start() - 60) : match.start()])):
        return match[0]
    reading = f"{STATES[match['st']]}{match['sep']}{read_code(match['zip'])}"
    return reading + (f", {read_code(match['plus'])}" if match["plus"] else "")


_ZIP_AFTER_CUE = rx(r"(?<![\w.,$-])(\d{5})(?![\w-]|[.,]\d)")
_SEND_VERBS = frozenset({
    "ship", "ships", "shipped", "shipping", "send", "sends", "sent", "sending", "mail", "mails", "mailed", "mailing",
    "deliver", "delivers", "delivered", "delivering", "return", "returns", "returned", "forward", "forwards",
    "forwarded", "post", "posted", "addressed", "relocate", "relocated", "relocating", "route", "routed",
})  # fmt: skip
"""Verbs that send something to an address; one of them must govern the "to" before a bare ZIP code."""
_BARE_ZIP = rx(r"(?<![\w.,$-])(\d{5})(?![\w-]|[.,]\d|\s?(?:%|percent|people|units|items|votes|copies|miles))")
"""A ZIP code with no cue (2026-11-20, the examination: "ship to 30301" was a count): after "to" or a city's name where
the sentence sends something, digit by digit."""


def _bare_zip(match: re.Match[str]) -> str:
    text = match.string
    words = previous_words(text, match.start(), 3)
    if not words:
        return match[0]
    place = words[-1][:1].isupper() and words[-1].isalpha() and words[-1] not in STARTERS and words[-1] not in MONTHS
    if _count_noun_follows(text, match.end()) or match[1].endswith("000"):
        return match[0]  # "texts to 50000 customers": a count
    if words[-1].lower() in {"and", "or"} and len(words) >= 2 and re.fullmatch(r"\d{5},?", words[-2]):
        earlier = text.rfind(words[-2].rstrip(","), 0, match.start())
        inner = _BARE_ZIP.compiled.match(text, earlier) if earlier >= 0 else None
        if inner is not None and _bare_zip(inner) != inner[0]:
            return read_code(match[1])  # "to 10001 and 10002": the second ZIP code of a list (the fourth review)
        return match[0]
    if words[-1].lower() == "to":
        head = previous_words(text, match.start(), 6)[:-1]
    elif place and len(words) >= 2 and words[-2].lower() in {"to", "in", "at"}:
        head = previous_words(text, match.start(), 7)[:-2]
    else:
        return match[0]
    # the send verb governs the "to": at most three words (its object) between them, none of them a verb of change
    # ("Shipping volume climbed to 18250", "Our delivery fleet grew to 12345" are counts: the third review)
    for k in range(len(head) - 1, max(-1, len(head) - 5), -1):
        word = head[k].lower()
        if word in _SEND_VERBS:
            between = [w.lower() for w in head[k + 1 :]]
            if not any(w in _CHANGE_WORDS or w.endswith("ed") for w in between):
                return read_code(match[1])
            return match[0]
        if word in _CHANGE_WORDS:
            return match[0]
    return match[0]


_CHANGE_WORDS = frozenset({
    "climbed", "climbs", "climb", "grew", "grows", "grow", "rose", "rises", "rise", "fell", "falls", "fall",
    "increased", "increases", "decreased", "decreases", "jumped", "jumps", "dropped", "drops", "moved", "moves",
    "went", "goes", "reached", "reaches", "hit", "hits", "totaled", "totalled", "came", "comes", "amounted", "dipped",
    "slipped", "surged", "soared", "sank", "slid", "shrank", "expanded", "swelled", "ballooned", "doubled", "tripled",
    "climbing", "growing", "rising", "falling", "up", "down", "volume", "count", "total", "number", "sales",
})  # fmt: skip


def _zips_after_cue(text: str) -> str:
    """In a sentence that speaks of ZIP codes, a five-digit number is one, read digit by digit ("not 60602")."""
    if not _ZIP_CUE.search(text):
        return text

    def replace(match: re.Match[str]) -> str:
        window = match.string[max(0, match.start() - 60) : match.start()]
        if not _ZIP_CUE.search(window) or "." in window[-30:].rstrip("."):
            return match[0]
        return read_code(match[1])

    return _ZIP_AFTER_CUE.sub(replace, text)


_GROUPED_CODE = rx(
    r"\b(?P<head>(?i:tracking|serial)(?:[ \t]+(?i:number|no\.?|#))?(?:[ \t]+(?i:is|was))?[:,]?[ \t]*(?:#[ \t]?)?)"
    r"(?P<code>[A-Z0-9]{1,6}(?:[ \t][A-Z0-9]{1,6}){3,7})(?![\w-])"
)
"""A tracking or serial number in four or more groups of capitals and digits, "Tracking: 1Z 999 AA1 01 2345 6784": every
group read as a code, with a pause between them (the fourth review, 2026-11-20: the last groups were numbers)."""


def _grouped_code(match: re.Match[str]) -> str:
    groups = match["code"].split()
    if sum(1 for g in groups if re.search(r"\d", g)) < 3 or len("".join(groups)) < 12:
        return match[0]
    return match["head"] + ", ".join(read_code(g) for g in groups)


_EU_ACT = rx(
    r"\b(?P<head>(?:Regulation|Directive|Decision|Recommendation)(?:[ \t]+\((?:EU|EC|EEC|Euratom)\))?"
    r"(?:[ \t]+No\.?)?[ \t]+)(?P<code>\d{2,4}/\d{1,4}(?:/(?:EU|EC|EEC|CE|Euratom))?)(?![\w/]|[.,]\d)"
)
"""A European act's number, "Regulation (EU) 2016/679", "Directive 2001/83/EC": an identifier, a year as a year and
other groups digit by digit, "slash" between ("twenty sixteen slash six seven nine"; the reviewer's fifth pass: it was
"twenty sixteen over six seventy-nine")."""


def _eu_act(match: re.Match[str]) -> str:
    parts = []
    for group in match["code"].split("/"):
        if group.isdecimal() and len(group) == 4 and 1950 <= int(group) <= 2099:
            parts.append(year(int(group)))
        elif group.isdecimal():
            parts.append(digits(group))
        else:
            parts.append(" ".join(group.upper()) if group.isupper() else group)
    head = re.sub(r"\bNo\.?(?=[ \t]+$)", "number", match["head"])
    return head + " slash ".join(parts)


_NIL = rx(r"(?<![\w.,\u2013-])(?P<dollar>\$)?-0-(?![\w-])")
"""A form's nil entry, "Enter -0- on line 12", "$-0-": "zero" (the reviewer's deciding pass: "minus zero-")."""
_STANDARD = rx(
    r"(?:(?<=\bEN )|(?<=\bISO )|(?<=\bIEC )|(?<=\bDIN ))(?P<n>\d{3,5})(?P<parts>(?:-\d{1,3})*)"
    r"(?:/(?P<year>(?:19|20)\d{2}))?(?![\w:/\u2013-]|[.,]\d)"
)
"""A standard's number with its part or its year, "EN 1090-2/2018": the number in pairs, "dash" before a part and
"slash" before the year ("ten ninety dash two slash twenty eighteen"; the reviewer's deciding pass: the parts were
merged into one cardinal); a number with neither is read as before."""


def _standard(match: re.Match[str]) -> str:
    if not match["parts"] and not match["year"]:
        return match[0]
    n = match["n"]
    words = nominal(n) if len(n) <= 4 else digits(n)
    for part in match["parts"].split("-")[1:]:
        words += f" dash {cardinal(int(part))}" if part[0] != "0" else f" dash {digits(part)}"
    if match["year"]:
        words += f" slash {year(int(match['year']))}"
    return words


_YEAR_NUMBER_CUES = frozenset({"Order", "Case", "Ref", "Reference", "Number", "number"})
"""Cue words of a code that, capitalised before a year and a number ("Order 2019-02", "Ref. 2021-0042"), name a
document: "twenty nineteen dash zero two" (the reviewer's deciding pass)."""


def cued_codes(text: str) -> str:
    """ISBNs, VINs, ZIP codes after a state, spaced digit groups, and codes after a cue word ("order", "PIN")."""
    text = _NIL.sub(lambda m: "zero dollars" if m["dollar"] else "zero", text)
    text = _STANDARD.sub(_standard, text)
    text = _GROUPED_CODE.sub(_grouped_code, text)
    text = _ISBN.sub(lambda m: "I S B N " + (cardinal(int(m[1])) + " " if m[1] else "") + read_code(m[2]), text)
    text = _VIN.sub(lambda m: "VIN " + read_code(m[1]), text)
    text = _CODE_CITATION.sub(_code_citation, text)
    text = _STATE_ZIP.sub(_state_zip, text)
    text = _BARE_ZIP.sub(_bare_zip, text)
    text = _SPACED_GROUPS.sub(_spaced_groups, text)

    def cued(match: re.Match[str]) -> str:
        code = match["code"]
        if code.isdecimal() and len(code) < 4:
            return match[0]
        small = re.fullmatch(r"(\d{1,3})-(\d{1,3})", code)
        if small and int(small[1]) < int(small[2]) and _count_noun_follows(match.string, match.end()):
            return match[0]  # "order 20-40 lanterns": a range of a count, read by the range rules (2026-11-20)
        if " " in code and code.replace(" ", "").isdecimal() and _count_noun_follows(match.string, match.end()):
            return match[0]  # "card 100 200 people"? numbers, not a code
        if not code.isdecimal() and not re.search(r"\d", code):
            return match[0]
        dated = re.fullmatch(r"(19\d{2}|20[0-3]\d)-(\d{1,4})", code)
        if dated and match["cue"] in _YEAR_NUMBER_CUES:
            return f"{match['cue']}{match['mid']}{document_number(dated[1], dated[2])}"  # "Order 2019-02"
        model = re.fullmatch(r"([A-Z]{1,3})-?([1-9]\d{1,3})", code)
        if model and "model" in match.string[max(0, match.start() - 12) : match.end("cue")].lower():
            return f"{match['cue']}{match['mid']}{' '.join(model[1])} {nominal(model[2])}"  # "model number KX-500"
        # pure digit codes in groups of 3-4 read better with pauses
        return f"{match['cue']}{match['mid']}{read_code(code)}"

    text = _EU_ACT.sub(_eu_act, text)
    text = _CUE_HASH.sub(lambda m: f"{m[1]} number", text)
    text = _ENDING.sub(lambda m: f"{m['head']}{read_code(m['digits'])}", text)
    text = _MASKED.sub(_masked, text)
    text = _AIRCRAFT.sub(_aircraft, text)
    text = _CUED_LETTERS.sub(_cued_letters, text)
    text = _CUED.sub(cued, text)
    return _zips_after_cue(text)


# --- numbers used as names -------------------------------------------------------------------------------------------

_NOMINAL_CUES = (
    r"Room|room|Rm\.?|Gate|gate|Suite|suite|Ste\.?|Apartment|apartment|Apt\.?|Unit|unit|Flight|flight|Bus|bus|"
    r"Route|route|Rte\.?|Highway|highway|Hwy\.?|Interstate|Pier|pier|Platform|platform|Track|track|Terminal|"
    r"terminal|Channel|channel|Exit|exit|Building|building|Bldg\.?|Floor|floor|Lot|lot|Box|box|Locker|locker|"
    r"Seat|seat|Row|row|Section|section|Model|model|Studio|Area|Hangar|Bay|Dock|Engine|Ladder|Station|Precinct|"
    r"extension|Extension|Ext\.?|Office|Train|train|Line|Car|Cabin|cabin|Court|Ward|Bed|bed|Window|Counter|Port|port"
)
_NOMINAL = rx(
    r"\b(?P<cue>"
    + _NOMINAL_CUES
    + r")(?P<comma>,?)\s+(?P<mid>#\s?|number\s+|No\.\s?|is\s+)?(?P<n>\d{1,4})(?!(?:st|nd|rd|th)\b)(?P<suffix>[A-Z])?"
    r"(?![\w,.]\d|\d|[%-]|[ \t]?[x\u00d7][ \t]?\d)"
)
_FLIGHT = rx(r"\b(?P<cue>[Ff]light)\s+(?P<airline>[A-Z]{2}|[A-Z]\d|\d[A-Z])\s?(?P<n>\d{1,4})\b")
_AIRLINE_NUMBER = rx(r"(?<![\w.-])(?P<airline>[A-Z]{2}|[A-Z]\d|\d[A-Z]) (?P<n>\d{2,4})(?![\w,.]\d|\d|[A-Za-z%-])")
"""An airline's code and a flight number with no "flight" before them, in a sentence about a flight: "New flight: BF
315", "BF 1077 now departs from Gate A21" (the fifth round, 2026-11-20: they were amounts)."""
_FLYING = re.compile(
    r"(?i)\b(?:flights?|gates?|departs?|departing|departure|arrives?|arriving|arrival|boarding|boards|terminal|"
    r"itinerary|layover|connection|connecting|airline|airport|nonstop)\b"
)
_NOT_AIRLINES = frozenset({"PO", "ID", "AM", "PM", "US", "TV", "OK", "IQ", "HR", "PR", "QA", "PC", "RV", "AD", "BC",
                           "CE", "PT", "ET", "CT", "MT", "GB", "MB", "KB", "TB", "MP", "HP", "DC", "AC"})  # fmt: skip


def _airline_number(match: re.Match[str]) -> str:
    if match["airline"] in _NOT_AIRLINES or match["airline"] in STATES:
        return match[0]
    start = max(match.string.rfind(stop, 0, match.start()) for stop in (".", "!", "?", "\n")) + 1
    ends = [i for i in (match.string.find(stop, match.end()) for stop in ("!", "?", "\n")) if i >= 0]
    if not _FLYING.search(match.string[start : min(ends) if ends else len(match.string)]):
        return match[0]
    return f"{' '.join(match['airline'])} {nominal(match['n'])}"


_STREET_WORDS = (
    r"Street|Avenue|Road|Boulevard|Drive|Lane|Court|Place|Parkway|Highway|Square|Terrace|Circle|Freeway|Way|Trail|"
    r"Expressway|Pike|Turnpike|Causeway|Walk|"
    r"Alley|Plaza|Row|Crescent|Loop"
)
_ADDRESS = rx(
    r"(?<![\w.,$])(?P<n>\d{1,5})(?P<suffix>[A-Z])?\s+(?=(?:(?:[A-Z][\w'.]*|\d+(?:st|nd|rd|th))\s+){1,3}"
    r"(?:" + _STREET_WORDS + r")\b)"
)
_STATUS = rx(r"(?<![\w.,$-])([45]\d\d)(?=\s+(?:error|page|status|response)\b)")
"""An HTTP status code is a name: "a 404 error" is "a four oh four error"."""
_MODEL = rx(r"\b(?P<word>[A-Z][A-Za-z]+) (?P<n>\d{3,4})(?![\w,.]\d|\d|[A-Za-z]|[%-]|\s?(?:/|\u00b0))")
"""A model's name and number, "Kindle 300": never a number with a suffix glued to it ("John Paul II 100th
anniversary" was "II one hundred th"; the fifth round, 2026-11-20)."""


_WORD_AFTER = rx(r"\s+([a-z]+)")
_TOKEN_AFTER = rx(r"\s?([^\s,;:!?]+)")


def _count_noun_follows(text: str, end: int) -> bool:
    following = _WORD_AFTER.match(text, end)
    if following is None:
        return False
    word = following[1]
    return word in {"people", "children", "men", "women"} or (
        word.endswith("s") and word not in {"was", "is", "has", "as", "this", "its", "his", "us", "plus", "across"}
    )


def _starts_sentence(text: str, start: int) -> bool:
    """Whether a word begins its sentence ("Add 500 mL": an imperative, not a model name)."""
    k = start
    while k > 0 and text[k - 1] in " \t\"'\u201c\u2018(":
        k -= 1
    return k == 0 or text[k - 1] in ".!?\n:;"


def _unit_follows(text: str, end: int) -> bool:
    following = _TOKEN_AFTER.match(text, end)
    return following is not None and lexicon().unit(following[1].rstrip(".")) is not None


_SUBJECTS = frozenset({
    "Psychology", "Psych", "Biology", "Bio", "Chemistry", "Chem", "Physics", "Economics", "Econ", "History", "English",
    "Math", "Mathematics", "Calculus", "Algebra", "Statistics", "Stats", "Philosophy", "Sociology", "Anthropology",
    "Spanish", "French", "German", "Italian", "Chinese", "Japanese", "Latin", "Music", "Marketing", "Accounting",
    "Finance", "Nursing", "Writing", "Composition", "Literature", "Engineering", "Programming", "Geology", "Astronomy",
    "Government", "Rhetoric", "Theater", "Theatre", "Film", "Design", "Drawing", "Painting", "Law", "Ethics", "Logic",
})  # fmt: skip
_COURSE = rx(r"\b(?P<w>[A-Z][a-z]+) (?P<n>[1-8]\d\d)\b(?![\w.,%/-]|\s?(?:%|percent))")
"""A course number, "Psychology 101", "Econ 201": in pairs, "one oh one" (2026-11-20); "101" after any name too
("Cooking 101")."""
_NOT_SUBJECTS = frozenset({*MONTHS, "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"})


def _course(match: re.Match[str]) -> str:
    word, number = match["w"], match["n"]
    if word in _SUBJECTS or (
        number == "101"
        and word not in _NOT_SUBJECTS
        and word not in STARTERS
        and not _count_noun_follows(match.string, match.end())
    ):
        return f"{word} {nominal(number)}"
    return match[0]


_BLOCK = rx(r"(?<![\w.,$])(\d{3,5}) block\b")
"""A street block, "the 1600 block": in pairs, "sixteen hundred"."""
_NAME_NUMBER = rx(r"(?<![\w-])([A-Z][a-z]+)-(\d{2,3})(?![\w-]|[.,]\d)")
"""A name with its number, "Blink-182", "Catch-22", "Boeing-747": the number in pairs ("one eighty-two")."""


_IS_CUES = frozenset({"box", "room", "rm", "suite", "ste", "apartment", "apt", "unit", "gate", "seat", "locker",
                      "platform", "terminal", "exit", "lot", "bay", "dock", "cabin", "pier", "track"})  # fmt: skip
"""Cues after which "is" may stand before the number ("Our PO Box is 1123")."""


_THE_NAME = rx(
    r"(?<=\b[Tt]he )(\d{3})(?=[ \t]+(?:north|south|east|west|northbound|southbound|eastbound|westbound|freeway|"
    r"interchange|jet|jets|airliner|airliners|fleet|series|for|to|from|and|or|is|was|are|were|again|in|at|on)\b"
    r"|[.,;:!?)]|$)"
)
"""A three-digit number after "the" with no counted noun after it is a model's or a road's name, read in pairs: "flew
the 767 for years", "take the 405 north" (2026-11-20, the examination: "seven hundred sixty-seven")."""


_THE_NAME_WORDS = frozenset(
    {
        "north",
        "south",
        "east",
        "west",
        "northbound",
        "southbound",
        "eastbound",
        "westbound",
        "freeway",
        "interchange",
        "jet",
        "jets",
        "airliner",
        "airliners",
        "fleet",
        "series",
    }
)


def _the_name(match: re.Match[str]) -> str:
    """ "the 767 jet", "the 405 north": a name only when a road or vehicle word follows it; "Of the 120 in the class",
    "I gave the 250 to charity" are counts (the third and fourth reviews, 2026-11-20)."""
    if match[1].endswith("00"):
        return match[0]
    following = next_word(match.string, match.end()).lower()
    flown = re.search(r"(?i)\b(?:flew|fly|flies|flying|flown|piloted|pilots?|boarded)\s+the\s+$",
                      match.string[max(0, match.start() - 20) : match.start()])  # fmt: skip
    if following in _THE_NAME_WORDS or flown:
        return nominal(match[1])  # "the 767 jet", "flew the 767 for years"
    return match[0]  # "Of the 120 on the flight": a count, whatever the sentence speaks of (the fourth review)


_LAW_NUMBER = rx(r"\b(?P<law>Public Law|Pub\. ?L\.|P\.L\.) (?P<a>\d{1,3})[-\u2013](?P<b>\d{1,4})\b")
"""A law's number, "Pub. L. 118-42": "Public Law one eighteen dash forty-two" (2026-11-20, the examination: "one hundred
eighteen to forty-two")."""


def document_number(head: str, tail: str) -> str:
    """A document's number "2023-62", "4-1": a year from 1900 to 2039 as a year, "dash", the number as a small cardinal,
    or digit by digit with a leading zero or four digits ("twenty twenty-three dash sixty-two"; the reviewer's deciding
    pass)."""

    def part(value: str, first: bool) -> str:
        if first and len(value) == 4 and 1900 <= int(value) <= 2039:
            return year(int(value))
        return digits(value) if value[0] == "0" or len(value) > 3 else cardinal(int(value))

    return f"{part(head, True)} dash {part(tail, False)}"


_FORM_NUMBER = rx(
    r"\b(?P<cue>Forms?)[ \t]+(?P<list>\d{3,4}(?:-[A-Z]{1,4})?(?:(?:,[ \t]+(?:and[ \t]+|or[ \t]+)?|[ \t]+(?:and|or)"
    r"[ \t]+)\d{3,4}(?:-[A-Z]{1,4})?)*)(?![\w,.]\d|[-\u2013/]\d|\w)"
)
"""A tax form's number, "Form 4868", "Forms 8853 and 8889", "Form 1099-MISC": the number in pairs, never a cardinal
("ten ninety-nine Misc", the common spoken form; other letters spelled: "ten forty S R"; the reviewer's deciding
pass)."""
_IRS_SERIES = rx(r"(?<![\w.-])(?P<n>109[5-9]|1040)-(?P<s>[A-Z]{1,4})\b(?!-)")
"""A form of the 1099 or 1040 series with no "Form" before it, "1099-MISC", "1098-T": "ten ninety-nine Misc"."""


def _form_suffix(letters: str) -> str:
    return "Misc" if letters == "MISC" else " ".join(letters)  # "Misc." before a stop is not "miscellaneous" again


def _form_item(item: str) -> str:
    number, _, letters = item.partition("-")
    return nominal(number) + (f" {_form_suffix(letters)}" if letters else "")


def _form_number(match: re.Match[str]) -> str:
    listed: str = match["list"]
    return f"{match['cue']} " + re.sub(r"\d{3,4}(?:-[A-Z]{1,4})?", lambda m: _form_item(str(m[0])), listed)


def nominal_numbers(text: str) -> str:
    """Numbers used as names, read in pairs: rooms, flights, routes, street addresses, model numbers."""
    text = _FORM_NUMBER.sub(_form_number, text)
    text = _IRS_SERIES.sub(lambda m: f"{nominal(m['n'])} {_form_suffix(m['s'])}", text)
    text = _LAW_NUMBER.sub(lambda m: f"{m['law']} {nominal(m['a'])} dash {cardinal(int(m['b']))}", text)
    text = _THE_NAME.sub(_the_name, text)
    text = _FLIGHT.sub(
        lambda m: f"{m['cue']} {' '.join(m['airline'].upper())} {nominal(m['n'])}".replace("  ", " "), text
    )
    text = _AIRLINE_NUMBER.sub(_airline_number, text)

    def cued(match: re.Match[str]) -> str:
        if (match["mid"] or "").startswith("is") and (
            match["cue"].lower().rstrip(".") not in _IS_CUES
            or not match["cue"][0].isupper()
            or _unit_follows(match.string, match.end())
            or re.match(r"\s?[x\u00d7]\s?\d", match.string[match.end() : match.end() + 4])
        ):
            return match[0]  # "The flight is 5 hrs": a measure, not a flight's number
        suffix = f" {match['suffix']}" if match["suffix"] else ""
        number = "is " if (match["mid"] or "").startswith("is") else "number " if match["mid"] else ""
        return f"{match['cue']}{match['comma']} {number}{nominal(match['n'])}{suffix}"

    text = _NOMINAL.sub(cued, text)
    text = _NAME_NUMBER.sub(lambda m: f"{m[1]} {nominal(m[2])}", text)
    text = _COURSE.sub(_course, text)
    text = _BLOCK.sub(lambda m: f"{nominal(m[1])} block", text)

    def address(match: re.Match[str]) -> str:
        suffix = f" {match['suffix']}" if match["suffix"] else ""
        return f"{nominal(match['n'])}{suffix} "

    text = _ADDRESS.sub(address, text)
    text = _STATUS.sub(lambda m: nominal(m[1]), text)

    def model(match: re.Match[str]) -> str:
        word = match["word"]
        if (
            word in STARTERS
            or word in MONTHS
            or _starts_sentence(match.string, match.start())
            or _count_noun_follows(match.string, match.end())
            or _unit_follows(match.string, match.end())
        ):
            return match[0]
        return f"{word} {nominal(match['n'])}"

    return _MODEL.sub(model, text)


# --- IP addresses and versions ---------------------------------------------------------------------------------------

_IP = rx(
    r"(?<![\w.])((?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3})(?:/(?P<cidr>\d{1,3})\b)?(?!\w|\.\d)"
)
"""An IPv4 address, with its CIDR prefix ("10.0.0.0/24": "slash twenty-four")."""
_MAC = rx(r"(?<![\w:.-])((?:[0-9A-Fa-f]{2}([:-]))(?:[0-9A-Fa-f]{2}\2){4}[0-9A-Fa-f]{2})(?![\w:-])")
"""A MAC address ("00:1A:2B:3C:4D:5E"), read character by character in its pairs."""
_VERSION_CUES = (
    r"version|Version|ver\.|release|Release|update|Update|firmware|Firmware|build|Build|patch|Patch|iOS|Android|"
    r"macOS|Python|Node|Java|Ruby|PHP|Rust|Go|Chrome|Firefox|Safari|Windows|Ubuntu|Debian|Fedora|Kubernetes|Swift|"
    r"Kotlin|Linux|kernel|API|SDK|HTTP|TLS|SSL|Bluetooth|USB|PCIe|Wi-Fi|WiFi|Unicode|UTF|Web|Gen|GPT|Claude|Llama|"
    r"Qwen|Gemini|Angular|React|Vue|Django|Rails|Node\.js|npm|pip|Xcode|Excel|Office|Photoshop|Unity|Unreal"
)
_V_VERSION = rx(r"(?<![\w.])(?:v(\d+(?:\.\d+)*)|V(\d+(?:\.\d+)+))(?!\w|\.\w)")
"""A lower-case "v2" or "v2.3.1", or a capital "V2.3"; a capital "V8" is a name, not a version."""
_CUED_VERSION = rx(r"\b(" + _VERSION_CUES + r")(\s?)(\d+(?:\.\d+)+)(?!\w|\.\w)")
_DOTTED_VERSION = rx(r"(?<![\w.])(\d+(?:\.\d+){2,})(?!\w|\.\w)")


def _version_part(part: str) -> str:
    if part == "0":
        return "oh"
    if len(part) > 1 and part[0] == "0":
        return digits(part, "oh")
    return cardinal(int(part))


def _version(text: str) -> str:
    return " point ".join(_version_part(p) for p in text.split("."))


def ip_addresses(text: str) -> str:
    """IPv4 addresses read with "dot", each part in pairs; MAC addresses character by character."""

    def ip(match: re.Match[str]) -> str:
        reading = " dot ".join(nominal(p) if p != "0" else "zero" for p in match[1].split("."))
        return reading + (f" slash {cardinal(int(match['cidr']))}" if match["cidr"] else "")

    text = _IP.sub(ip, text)
    text = _FOUR_DOTTED.sub(_four_dotted, text)
    if ":" in text or "-" in text:
        text = _MAC.sub(_mac, text)
    return text


_FOUR_DOTTED = rx(r"(?<![\w.])(\d{1,3}(?:\.\d{1,3}){3})(?!\w|\.\d)")
"""Four dotted groups that are not a valid address ("300.12.0.7"): read with "dot" as an address is, not as decimals."""


def _four_dotted(match: re.Match[str]) -> str:
    before = previous_words(match.string, match.start(), 1)
    if before and before[-1].lower() in {"version", "v", "ver", "release", "build", "update"}:
        return match[0]
    return " dot ".join(nominal(p) if p != "0" else "zero" for p in match[1].split("."))


def _mac(match: re.Match[str]) -> str:
    """A MAC address, pair by pair; with hyphens only when a pair holds a hex letter ("10-12-14-16-18-20" is a list of
    numbers, 2026-11-20)."""
    if match[2] == "-" and not re.search(r"[A-Fa-f]", match[1]):
        return match[0]
    return ", ".join(_mac_pair(p) for p in re.split(r"[:-]", match[1]))


def _mac_pair(pair: str) -> str:
    return " ".join(digits(c, "zero") if c.isdecimal() else c.upper() for c in pair)


def versions(text: str) -> str:
    """ "v2.3.1" -> "version two point three point one", "Python 3.12" -> "Python three point twelve", "26.1.2" ->
    "twenty-six point one point two"."""
    text = _V_VERSION.sub(lambda m: "version " + _version(m[1] or m[2]), text)
    text = _CUED_VERSION.sub(lambda m: f"{m[1]}{m[2] or ' '}{_version(m[3])}", text)
    return _DOTTED_VERSION.sub(lambda m: _version(m[1]), text)


# --- letter-digit tokens ---------------------------------------------------------------------------------------------

_ALNUM = rx(
    r"(?<![\w.\-/@#$])(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Za-z])([A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)(?![\w\-]|\.\w)"
)
_RUN = rx(r"[A-Za-z]+|\d+")
_DIGIT_WORD = rx(r"(?<![\w.\-/@#$])(?P<all>\d{1,2}(?P<w>[a-z]{2,}|[A-Z][a-z]+)\d{0,2})(?![\w\-]|\.\w)")
# fmt: off
_NOT_BRAND = frozenset({
    "am", "pm", "in", "th", "st", "nd", "rd", "hr", "hrs", "min", "mins", "sec", "secs", "ish", "yr", "yrs", "mo", "wk",
    "wks", "day", "days", "way", "ways", "ft", "lb", "lbs", "oz", "mi",
})
# fmt: on
"""Endings after digits that are units or ordinals, not a name ("4th", "10am", "5in", "24hrs")."""


def _is_compound(parts: list[str]) -> bool:
    """ "3-day", "10-year-old", "2-for-1", "200-Calorie", "Catch-22": numbers joined to ordinary words (lower case or
    capitalised, not all capitals), read as words."""
    return all(p.isdecimal() or (p.isalpha() and len(p) >= 2 and p[1:].islower()) for p in parts)


def _letter_run(run: str, *, code: bool) -> str:
    entry = lexicon().acronym(run.upper()) if run.isupper() else None
    if entry is not None and not code:
        if entry.say == "word":
            return run
        if entry.say != "letters":
            return entry.say
    if len(run) >= 3 and run[0].isupper() and run[1:].islower() and not code:
        return run  # "Gen2", "Max3": a word
    if len(run) >= 4 and (set(run) & _VOWELS) and not code and (not run.isupper() or is_word(run)):
        return run  # "iPhone15", "HOME-5G": a word; "ABCD1", "QZEAT4" are letters (2026-11-20)
    return " ".join(run.upper())


def _number_run(run: str, *, code: bool) -> str:
    if code or len(run) > 4:
        return digits(run)
    return nominal(run)


def _said_as_word(run: str) -> bool:
    entry = lexicon().acronym(run)
    return entry is not None and entry.say == "word"


# fmt: off
_ELEMENT_SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb "
    "Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au "
    "Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv "
    "Ts Og"
)
ELEMENTS = frozenset(_ELEMENT_SYMBOLS.split(" "))
# fmt: on
_FORMULA_GROUP = rx(r"([A-Z][a-z]?)(\d{0,2})")
_FORMULA = rx(r"(?:[A-Z][a-z]?\d{0,2}){2,8}")
_CHEMICAL_WORD = rx(r"(?<![\w-])((?=[A-Za-z]*[a-z])(?:[A-Z][a-z]?){2,6})(?![\w-])")
_NOT_FORMULAS = frozenset({"NaN", "CaN", "BaSe", "InN", "SnOw"})


def chemical(token: str) -> str | None:
    """A chemical formula read element by element, counts as numbers: "NaHCO3" -> "N A H C O three", "C6H12O6" -> "C
    six H twelve O six"; None when the token is not one (2026-11-20: "C6H12O6" had its counts read digit by digit and
    "NaCl" was left)."""
    if token in _NOT_FORMULAS or not _FORMULA.fullmatch(token):
        return None
    groups = _FORMULA_GROUP.findall(token)
    if len(groups) < 2 or any(symbol not in ELEMENTS for symbol, _ in groups):
        return None
    words = []
    for symbol, count in groups:
        words.append(" ".join(symbol.upper()))
        if count:
            words.append(cardinal(int(count)))
    return " ".join(words)


_KNOWN_FORMULAS = frozenset({
    "NaCl", "KCl", "HCl", "NaOH", "KOH", "LiOH", "CaO", "MgO", "NaF", "KBr", "NaBr", "AgCl", "HBr", "CuO", "ZnO", "FeO",
    "NaI", "KI", "CsCl", "LiCl", "BaO", "CaS", "NaHCO", "NaClO", "KMnO", "HNO", "AgNO", "KNO", "NaNO", "CaCl", "MgCl",
    "FeCl", "AlCl", "CuCl", "ZnCl", "NaH", "LiH", "CO", "NO", "HF", "HI", "KF", "LiF", "PbS", "ZnS", "FeS", "CuS",
})  # fmt: skip
"""Formulas written without digits that are read as formulas; any other mixed-case word made of element symbols
("CoCo", "NoHo", "HeLa", "LiPo", "NeMo") is a name (2026-11-20, precision before recall)."""


def chemical_words(text: str) -> str:
    """Formulas written without digits but in mixed case ("NaCl", "HCl", "NaOH"), from a list."""
    return _CHEMICAL_WORD.sub(lambda m: (chemical(m[1]) or m[0]) if m[1] in _KNOWN_FORMULAS else m[0], text)


_CHAT = frozenset({"gr8", "l8r", "b4", "2day", "2nite", "4ever", "h8", "m8", "w8", "gr8t", "str8", "2moro", "cul8r",
                   "sk8", "sk8r", "l8", "2u", "4u"})  # fmt: skip
_INNER_DIGIT = re.compile(r"[A-Za-z]{2,}\d[a-z]{2,}")
"""A digit inside a word ("Se7en"): a stylised name."""
_ISH = re.compile(r"(\d{1,2})ish")
_WORD_DIGITS = re.compile(r"([A-Za-z]{2,})(\d+)")
_NAMED = {"3M": "Three M", "U2": "U two", "B12": "B twelve", "4K": "four K", "8K": "eight K", "5G": "five G",
          "4G": "four G", "3G": "three G", "2D": "two D", "3D": "three D", "4D": "four D"}  # fmt: skip
"""Names written with a numeral, said as people say them (2026-11-20: "3M makes" had been "Three million makes")."""


_MULTIPLIER = rx(r"(?<![\w.*/\u00d7-])[x\u00d7](\d{1,3})(?![\w,/:%-]|\.\d)")
"""A multiplier after a word, "Book x2", "towels x3": "times two" (2026-11-20: "X two" read "Ten two" again)."""


def brand_names(text: str) -> str:
    """Names made of digits and a word, "9to5", "7Up": left as written, before any rule reads their digits or their
    letters as a unit (2026-11-20, the examination: "nine T O five", "seven U P")."""

    def replace(match: re.Match[str]) -> str:
        word = match["w"]
        sandwich = match["all"][-1:].isdecimal()  # "9to5"
        short_name = word[:1].isupper() and len(word) <= 2  # "7Up"
        ordinary = is_word(word) and lexicon().unit(word) is None and word.lower() not in _NOT_BRAND
        if (sandwich or short_name) and ordinary:
            return keep(match[0])
        return match[0]  # "6pack", "3kids", "8piece", "7Eleven": read by the other rules (the third review, 2026-11-20)

    return _DIGIT_WORD.sub(replace, text)


_LETTER_DECIMAL = rx(r"(?<![\w.\-/@#$])(?P<letter>[A-Za-z]{1,4})(?P<n>\d{1,2}\.\d{1,2})(?![\w\-]|\.\d)")
"""One to four letters glued to a decimal, "a M7.0 quake", "PM2.5", "the V2.1 board": the letters, then the decimal;
"M" in a sentence about earthquakes is the magnitude (the fourth review, 2026-11-20: "M seven. Zero")."""
_QUAKE = re.compile(r"(?i)\b(?:quakes?|earthquakes?|aftershocks?|temblors?|tremors?|seismic|magnitude)\b")


def _letter_decimal(match: re.Match[str]) -> str:
    letters = match["letter"]
    if letters == "M" and _QUAKE.search(match.string):
        return f"magnitude {decimal(match['n'])}"
    head = (
        letters
        if (letters.islower() and len(letters) >= 2 and is_word(letters))
        else _letter_run(letters, code=False)
    )
    return f"{head} {decimal(match['n'])}"


def alphanumerics(text: str) -> str:
    """Tokens that mix letters and digits (module docstring)."""
    text = _MULTIPLIER.sub(lambda m: f"times {cardinal(int(m[1]))}", text)
    text = _LETTER_DECIMAL.sub(_letter_decimal, text)

    def replace(match: re.Match[str]) -> str:
        token = match[1]
        if token.lower() in _CHAT or _INNER_DIGIT.fullmatch(token):
            return keep(token)  # "gr8", "l8r", "Se7en": chat and stylised names, left as written (2026-11-20)
        ish = _ISH.fullmatch(token)
        if ish:
            return f"{cardinal(int(ish[1]))}-ish"  # "6ish"
        if token in _NAMED:
            return _NAMED[token]
        formula = chemical(token)
        if formula is not None and not re.fullmatch(r"[A-Z]\d+", token):
            return formula
        if not (re.search(r"[A-Za-z]", token) and re.search(r"\d", token)):
            return token
        parts = token.split("-")
        if _is_compound(parts):
            return token
        plural = ""
        if re.search(r"\ds$", token) and not re.search(r"[A-Z]s$", token):
            token, plural = token[:-1], "s"
            parts = token.split("-")
        runs = [r for p in parts for r in _RUN.findall(p)]
        letter_runs = [r for r in runs if r.isalpha()]
        # a run of four or more letters in lower or mixed case is a word ("iPhone15", "Windows11"), not a code
        word_like = any(_said_as_word(r) or (len(r) >= 4 and set(r) & _VOWELS and not r.isupper()) for r in letter_runs)
        alnum_length = sum(len(r) for r in runs)
        code = (
            len(runs) >= 4
            or any(r.isdecimal() and len(r) >= 5 for r in runs)
            or (alnum_length >= 7 and not word_like)
            or sum(1 for p in parts if re.search(r"\d", p)) >= 2
        )
        if code:
            return read_code(token) + plural
        named_word = _WORD_DIGITS.fullmatch(token)
        if (
            named_word
            and len(named_word[2]) >= 3
            and not named_word[1].isupper()
            and (word_like or named_word[1][0].isupper())
        ):
            return f"{named_word[1]} {digits(named_word[2])}"  # "Blue7842", "jsmith2024": digit by digit, not a year
        words = []
        for part in parts:
            pieces = []
            for run in _RUN.findall(part):
                pieces.append(_number_run(run, code=False) if run.isdecimal() else _letter_run(run, code=False))
            words.append(" ".join(pieces))
        reading = " ".join(words)
        return plural_word(reading) if plural else reading

    return _ALNUM.sub(replace, text)
