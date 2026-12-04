"""Word-level rules: lexicon phrases, keyboard shortcuts, abbreviations (titles, street types, words before a
number, the context-free list), roman numerals, initialisms and acronyms, and leftover symbols.

Context decides two of the abbreviations (docs/normaliser.md §3):
- "St." is Saint before a name ("St. Louis") and Street after a street name or number ("Main St.");
- "Dr." is Doctor before a name ("Dr. Patel") and Drive after a street name ("Mulholland Dr.").
A consumed full stop that also ends the sentence is put back, so prosody still sees the sentence end.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable
from functools import cache

from spero_tts.text.normalise.context import (
    STARTERS,
    ends_sentence,
    next_word,
    previous_word,
    previous_words,
    starts_sentence,
)
from spero_tts.text.normalise.frozen import Rule, named, rx
from spero_tts.text.normalise.lexicon import lexicon
from spero_tts.text.normalise.numbers import cardinal, nominal, ordinal, roman_value, year
from spero_tts.text.normalise.places import GIVEN_NAMES
from spero_tts.text.normalise.wordlist import is_word

__all__ = [
    "abbreviations",
    "acronyms",
    "is_shouting",
    "keys",
    "phrases",
    "respell_terms",
    "roman_numerals",
    "spell_letters",
    "symbols",
]


def spell_letters(letters: str) -> str:
    """ "FBI" -> "F B I"."""
    return " ".join(letters.upper())


# --- lexicon phrases and terms ---------------------------------------------------------------------------------------


def _literal_pattern(written: list[str]) -> Rule:
    alternatives = "|".join(re.escape(w) for w in sorted(written, key=len, reverse=True))
    return rx(r"(?<![\w.])(?:" + alternatives + r")(?![\w+#&])")


@cache
def _phrase_table() -> tuple[Rule, dict[str, str]]:
    table = {entry.written: entry.say for entry in lexicon().phrases}
    return named(_literal_pattern(list(table)), "words.lexicon_phrases"), table


@cache
def _term_table() -> tuple[Rule, dict[str, str]]:
    table = {entry.written: entry.say for entry in lexicon().terms}
    return named(_literal_pattern(list(table)), "words.lexicon_terms"), table


def phrases(text: str) -> str:
    """Fixed readings from the lexicon: "24/7" -> "twenty-four seven", "C++" -> "C plus plus"."""
    pattern, table = _phrase_table()

    def replace(match: re.Match[str]) -> str:
        if match[0] == "9/11" and _NINE_ELEVEN_DATE.search(match.string[max(0, match.start() - 24) : match.start()]):
            following = match.string[match.end() : match.end() + 40]
            if not _ATTACK_WORDS.match(following):
                return match[0]  # "gathers on 9/11 at four": a date, read by the date rules (2026-11-20)
        if match[0] == "007" and not _BOND_WORDS.search(_sentence_around(match.string, match.start())):
            return match[0]  # "Your room is 007": a number, read digit by digit (lexicon audit, 2026-11-20)
        reading = table[match[0]]
        head = match.string[: match.start()].rstrip(" \t\"'\u201c\u2018(")
        if reading[:1].islower() and match[0][:1].isupper() and (not head or head[-1] in ".!?\n"):
            reading = reading[0].upper() + reading[1:]  # "ACE inhibitors were withheld": "Ace inhibitors"
        if match[0].endswith(".") and ends_sentence(match.string, match.end(), strong=True):
            reading += "."
        return reading

    return pattern.sub(replace, text)


_BOND_WORDS = re.compile(
    r"(?i)\b(?:bond|agent|spy|spies|film|films|movie|movies|novel|novels|fleming|mi6|license to kill)\b"
)
_NINE_ELEVEN_DATE = re.compile(r"(?i)\b(?:on|by|due|until|till|through|starting|effective|expires|from|before)\s+$")
_ATTACK_WORDS = re.compile(r"(?i)\s*(?:attacks?|memorial|commission|museum|victims|responders|era|anniversary|terror)")


def respell_terms(text: str) -> str:
    """Respellings of names and borrowed words ("LaTeX" -> "Lay-tek"); only with `respell=True`."""
    pattern, table = _term_table()
    return pattern.sub(lambda m: table[m[0]], text)


# --- keyboard shortcuts ----------------------------------------------------------------------------------------------


@cache
def _key_pattern() -> tuple[Rule, dict[str, str]]:
    table = {entry.written: entry.say for entry in lexicon().keys}
    names = "|".join(re.escape(k) for k in sorted(table, key=len, reverse=True))
    key = rf"(?:{names}|F\d{{1,2}}|[A-Z0-9])"
    return named(rx(rf"\b(?:{names})(?:\s?\+\s?{key})+(?![\w+])"), "words.keys"), table


def keys(text: str) -> str:
    """ "Cmd+Shift+P" -> "Command plus Shift plus P", "Alt+F4" -> "Alt plus F four"."""
    pattern, table = _key_pattern()

    def read(key: str) -> str:
        if key in table:
            return table[key]
        if key[0] == "F" and key[1:].isdecimal():
            return f"F {cardinal(int(key[1:]))}"
        return cardinal(int(key)) if key.isdecimal() else key.upper()

    return pattern.sub(lambda m: " plus ".join(read(k.strip()) for k in m[0].split("+")), text)


# --- abbreviations ---------------------------------------------------------------------------------------------------


def _is_capitalised_word(word: str) -> bool:
    bare = re.sub(r"['\u2019]s$", "", word.rstrip("."))
    if not bare or not bare[0].isupper() or bare in _SPELLED_NUMBERS:
        return False
    if bare.isalpha():
        return True
    parts = bare.split("-")
    if any(not p for p in parts):
        return False
    for part in parts:
        if "'" in part or "\u2019" in part:
            sub = re.split(r"['\u2019]", part)
            if len(sub) != 2 or not sub[0].isalpha() or not sub[1].isalpha() or not sub[1][0].isupper():
                return False
        elif not part.isalpha():
            return False
    return True


_SPELLED_NUMBERS = frozenset({
    "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve", "Twenty",
    "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety", "Hundred", "Thousand", "Zero",
})  # fmt: skip


_NUMBER_NAME = re.compile(
    r"(?i)(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|"
    r"first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|\w+teenth|\w+ieth|"
    r"hundredth|thousandth)"
)
"""A number or ordinal word: a numeral after one is not a name's ("Fifteen VIII", "First VIII")."""


def _ends_a_sentence(word: str) -> bool:
    """ "1." or "One." before "Dr.": the word ends the sentence before, so it is not the street's name (2026-11-20)."""
    return word.endswith(".") and (word[:-1].isdecimal() or word[:-1] in _SPELLED_NUMBERS or word[:-1].islower())


def _is_number_word(word: str) -> bool:
    return bool(re.fullmatch(r"\d+[A-Za-z]?|\d+(?:st|nd|rd|th)", word))


@cache
def _readings(section: str) -> dict[str, str]:
    return {entry.written: entry.say for entry in getattr(lexicon(), section)}


@cache
def _street_type_words() -> frozenset[str]:
    """Street types as written and as said ("St", "Street", "Ave", "Avenue"), capitalised."""
    out = set()
    for entry in lexicon().street_types:
        out.update({entry.written.capitalize(), entry.say.capitalize()})
    return frozenset(out)


_TITLE_OR_STREET = rx(r"\b(St|Dr)\b(\.?)(?P<dir>\s+(?:NE|NW|SE|SW|N|S|E|W)\b\.?(?!\w)(?![ \t][A-Z]\b))?", holds=False)
_TITLE = rx(
    r"\b(Mr|Mrs|Ms|Prof|Mt|Ft|Gen|Gov|Sen|Rep|Capt|Lt|Sgt|Col|Rev|Pres|Supt|Fr|Pt)\b(\.?)(?=\s+[A-Z])", holds=False
)
_NO_DOT_TITLES = frozenset({"Mr", "Mrs", "Ms", "Mt"})
_STREET = rx(
    r"(?<=[A-Za-z0-9.] )(Ave|Blvd|Rd|Ln|Ct|Pl|Plz|Pkwy|Hwy|Sq|Ter|Cir|Fwy|Expy|Trl|Aly|ave|blvd|rd|hwy|pkwy|st|ln)"
    r"\b(\.?)"
    r"(?:\s+(NE|NW|SE|SW|N|S|E|W)\b(\.?)(?![ \t][A-Z]\b))?",
    holds=False,
)
_DIRECTION_BEFORE_STREET = rx(
    r"(?<!\b[A-Z] )(?<!triple )(?<!double )\b(NE|NW|SE|SW|N|S|E|W)(\.?)\s+"
    r"(?=(?:[A-Z][a-z]+|\d+(?:st|nd|rd|th))\s+(?:[A-Z][a-z]+\s+)?"
    r"(?:St|Ave|Rd|Blvd|Dr|Ln|Ct|Pl|Pkwy|Hwy|Ter|Cir|Way|st|ave|rd|hwy|Street|Avenue|Road|Boulevard|Drive|Lane|Court|Place|"
    r"Parkway|Highway|Terrace|Circle)\b)",
    holds=False,
)
"""A compass point before a street name ("N. Main St.", "123 E 45th St"): "North Main Street"."""
_DIRECTION_AFTER_STREET = rx(r"\s+(NE|NW|SE|SW|N|S|E|W)\b(\.?)")
"""Matched at a position (`.match(text, end)`), never on a copy of the rest of the text."""


_LINKING_WORDS = frozenset({"by", "of", "and", "or", "in", "at", "for", "with", "from", "to", "on", "the", "a", "an",
                            "near", "off", "across", "behind", "beside", "between"})  # fmt: skip


_TITLE_WORDS = frozenset({"Doctor", "Saint", "Sainte", "Mister", "Missus", "Miz", "Reverend", "Professor"})


_CAPITALS_THEN_VERB = re.compile(
    r"[ \t]+(?:[A-Z][\w'\u2019]*[ \t]+){1,3}(?:is|are|was|were|has|have|will|opens|closes)\b"
)


def _first_of_sentence(text: str, start: int) -> bool:
    """Whether the word just before `start` is the first word of its sentence."""
    window = max(0, start - 80)
    head = text[window:start].rstrip()
    words = head.split()
    if not words:
        return window == 0 or text[:start].strip() == ""
    rest = head[: len(head) - len(words[-1])]
    if not rest.strip():
        return window == 0 or len(words[-1]) >= 80
    return "\n" in rest[len(rest.rstrip()) :] or rest.rstrip()[-1] in '.!?:"\u201c('


_SENTENCE_OPENERS = frozenset({
    "i", "he", "she", "it", "we", "they", "you", "the", "a", "an", "this", "that", "these", "those", "there", "then",
    "but", "so", "please", "our", "my", "your", "his", "her", "its", "their", "if", "when", "after", "before", "once",
    "turn", "take", "go", "head", "continue", "call", "park", "look", "walk", "drive", "also", "next", "from", "at",
    "bring", "come", "enter", "use", "follow", "ask", "see", "check", "stop", "keep", "meet", "visit", "text", "email",
    "pick", "drop", "leave", "bear", "stay", "exit", "merge", "parking", "entrance", "deliveries", "hours", "open",
})  # fmt: skip
"""Words that open a sentence: after a street type's full stop they show it ends one ("Main St. Then turn left")."""


_PLACE_NOUNS = frozenset({
    "Station", "Bridge", "Mall", "Promenade", "Office", "Bakery", "Market", "Plaza", "Square", "Pier", "Garage",
    "Terminal", "Tunnel", "Library", "School", "Church", "Hospital", "Clinic", "Diner", "Cafe", "Caf\u00e9", "Theater",
    "Theatre", "Bar", "Grill", "Deli", "Gym", "Center", "Centre", "Pharmacy", "Hotel", "Inn", "Shop", "Store",
    "Studio", "Gallery", "Lofts", "Apartments", "Tower", "Towers", "Building", "House", "Hall", "Pub", "Tavern",
    "Bistro", "Kitchen", "Bank", "Post", "Pizza", "Park", "Playground", "Pool", "Beach", "Ferry", "Landing", "Wharf",
    "Crossing", "Exit", "Entrance", "Gate", "Extension", "Line", "Subway", "Metro", "Cinema", "Arena", "Stadium",
    "Field", "Garden", "Gardens", "Courts", "Commons", "Village", "Corner", "Elementary", "Middle", "High", "Academy",
    "Baptist", "Methodist", "Lutheran", "Presbyterian", "Catholic", "Community", "Senior", "Fire", "Police",
    "Precinct", "Bus", "Trolley", "Merchants", "Association", "Business", "District", "Corridor", "Seaport",
})  # fmt: skip
"""Capitalised nouns that, after a street type's stop, are part of a place's name ("42nd St. Station is closed",
"Main St. Bakery sells bread"; the reviewer's fifth pass)."""


def _new_sentence_after(text: str, end: int) -> bool:
    """After a street type's full stop: a new sentence on strong evidence only (the reviewer's fifth pass, ruled by
    the coordinator): a word that opens sentences ("Turn on 5th St. The shop is ..."), or a capitalised word that is no
    place's noun with a lower-case word after it that is no linking word ("Pine St. John will sign", "Oak St. Kids can
    tour", "9th St. Estimated restoration is"), or a name of capitalised words and its verb ("5th St. Jude Hospital
    is ahead": the blind judges' reading, the fifth round's). A place's noun is part of the name ("42nd St. Station
    is closed", "Main St. Station at noon"); a name with no verb after it ("Visit 5th St. Jude Hospital today"): no
    stop."""
    first = next_word(text, end)
    if not first or first in _PLACE_NOUNS:
        return False
    second = next_word(text, end + text[end:].find(first) + len(first))
    if second[:1].isupper() and _CAPITALS_THEN_VERB.match(text, end):
        return True  # "5th St. Jude Hospital is ahead": a named place and its verb
    if not starts_sentence(text, end):
        return False
    if first.lower() in _SENTENCE_OPENERS:
        return True
    return bool(second) and second[:1].islower() and second.lower() not in _LINKING_WORDS


_STREET_PREPOSITIONS = frozenset({"on", "at", "to", "onto", "down", "along", "off", "near", "from", "up", "past",
                                  "via", "into", "toward", "towards", "across", "crossing", "corner"})  # fmt: skip
_SAINT_PLACE_WORDS = frozenset(
    {
        "Mount",
        "Mt",
        "Fort",
        "Ft",
        "Port",
        "Lake",
        "Bay",
        "Point",
        "Pt",
        "Cape",
        "Isle",
        "Sault",
        "Church",
        "Cathedral",
        "Chapel",
        "Basilica",
        "Abbey",
        "Parish",
        "Old",
        "New",
    }
)
"""Capitalised words before "St." that make it a saint in a place's or a church's name ("Mount St. Helens")."""
_FRENCH_SAINT = rx(r"\b(St|Ste)-(?=[A-Z])")
"""French place names, "St-Laurent", "Ste-Foy": "Saint-", "Sainte-" (2026-11-20)."""
# fmt: off
_SAINTS = frozenset({
    "Paul", "Louis", "John", "Mary", "Peter", "James", "Joseph", "Patrick", "Francis", "Anne", "Ann", "Mark", "Matthew",
    "Andrew", "George", "Michael", "Thomas", "Vincent", "Jude", "Elizabeth", "Catherine", "Charles", "Augustine",
    "Clair", "Cloud", "Petersburg", "Lucie", "Lucia", "Kitts", "Martin", "Lawrence", "Helena", "Helens", "Albans",
    "Anthony", "Bernard", "Croix", "Denis", "Germain", "Ives", "Jean", "Joe", "Marys", "Moritz", "Simons", "Stephen",
    "Teresa", "Tropez", "Barnabas", "Luke", "Nicholas", "Edmund", "Agnes", "Brigid", "Gregory", "Ignatius", "Jerome",
    "Leo", "Lou", "Matthias", "Pius", "Raphael", "Rita", "Sebastian", "Valentine", "Cecilia", "Clare", "Dominic",
    "Edward", "Gabriel", "Jacob", "Margaret", "Monica", "Philip", "Rose", "Theresa", "Timothy", "Benedict", "Alban",
    "Boniface", "Columba", "David", "Hilda", "Kilda", "Olaf", "Pancras", "Regis", "Xavier", "Ambrose", "Basil",
})
# fmt: on
"""Saints' names: "St." before one is Saint even after a house number ("8 St. Luke's Pl.", 2026-11-20)."""


def _title_or_street(text: str) -> str:
    text = _FRENCH_SAINT.sub(lambda m: "Saint-" if m[1] == "St" else "Sainte-", text)

    def replace(match: re.Match[str]) -> str:
        word, dot, tail = match[1], match[2], match["dir"] or ""
        whole = match.string
        stop = match.end(2)
        following = next_word(whole, stop)
        before = previous_word(whole, match.start())
        names_follow = _is_capitalised_word(following) and following not in STARTERS
        saint = re.sub(r"['\u2019]s$", "", following)
        known: dict[str, bool] = {}

        def numbered() -> bool:
            """A house number among the four words before (computed once, when asked)."""
            if "n" not in known:
                known["n"] = any(_is_number_word(w) for w in previous_words(whole, match.start(), 4))
            return known["n"]

        comma_before = whole[max(0, match.start() - 8) : match.start()].rstrip().endswith((",", ";"))  # "Dec 1, Dr. X"
        street_before = (
            (_is_capitalised_word(before) or _is_number_word(before))
            and not comma_before
            and before not in _TITLE_WORDS  # "Doctor Dr.": a title another rule wrote is no street's name
            and not _ends_a_sentence(before)
            and (
                word != "Dr"
                or not (
                    before.endswith(".")
                    or (_first_of_sentence(whole, match.start()) and _is_capitalised_word(following))
                )
                or numbered()
            )
        )  # with no house number near, a full stop before "Dr." ends a sentence ("influenza A. Dr. Ward has"), and a
        # sentence's first word before a name is no street's ("Call Dr. Ward."; the fourth review, 2026-11-20)
        two = previous_words(whole, match.start(), 2)
        street_name_before = (
            _is_capitalised_word(before)
            and not _ends_a_sentence(before)
            and before not in STARTERS
            and before.rstrip(".") not in _SAINT_PLACE_WORDS
            and before.lower() not in GIVEN_NAMES
            and not before.endswith(("'s", "\u2019s", "."))
            and before not in {"North", "South", "East", "West"}
            and (
                numbered()
                or (
                    len(two) == 2
                    and two[0].lower() in _STREET_PREPOSITIONS
                    and (not names_follow or _new_sentence_after(whole, match.end()))
                )
            )
        )  # a house number or "on", "at", "to" before the street's name ("45 Pine St.", "on Elm St."); never a
        # name ("Mrs. St. Clair", "Lord St. Simon", "South St. Paul": the regression corpus, 2026-11-20)
        ordinal_before = re.fullmatch(r"\d+(?:st|nd|rd|th)", before) is not None  # "5th St.": a street (fifth round)
        if word == "St" and dot and (street_name_before or ordinal_before):
            # "45 Pine St. John will sign", "on Elm St. Mary runs": a street's name before it, the street (third
            # review, 2026-11-20); "Mount St. Helens", "Port St. Lucie" keep the saint
            reading = _readings("street_types")[word]
            if tail:
                direction = _DIRECTION_AFTER_STREET.match(tail)
                assert direction is not None
                return (
                    reading
                    + " "
                    + _readings("directions")[direction[1]]
                    + ("." if direction[2] and ends_sentence(whole, match.end()) else "")
                )
            new = _new_sentence_after(whole, match.end()) or (
                ends_sentence(whole, match.end()) and not _is_capitalised_word(next_word(whole, match.end()))
            )
            return reading + ("." if new else "")  # "Elm St. Mary runs" ends a sentence; "42nd St. Station is" not
        if word == "St" and dot and names_follow and (saint in _SAINTS or saint != following):
            return "Saint" + tail  # "8 St. Luke's Pl.", "40 St. Mary's Rd." (2026-11-20: "Street Luke's")
        if word == "Dr" and before.lower() in _DETERMINERS and not following[:1].isupper():
            return "doctor" + ("." if dot and ends_sentence(whole, match.end()) else "") + tail  # "The Dr. ordered"
        if (
            names_follow
            and street_before
            and before.lower() not in _DETERMINERS
            and is_word(following)
            and following.lower() not in GIVEN_NAMES
        ):
            names_follow = False  # "Main St. Station", "Elm St. Bridge": the street before a common word (2026-11-20)
        if names_follow and not (street_before and numbered()):
            return _readings("titles")[word] + tail
        if street_before:
            reading = _readings("street_types")[word]
            if tail:
                direction = _DIRECTION_AFTER_STREET.match(tail)
                assert direction is not None
                reading += " " + _readings("directions")[direction[1]]
                dot = direction[2]
            if dot and (ends_sentence(whole, match.end()) or (numbered() and _new_sentence_after(whole, match.end()))):
                reading += "."  # "at 40 Oak Dr. Bring food." (the fourth review)
            return reading
        if names_follow or not dot:
            return (_readings("titles")[word] if names_follow else word + dot) + tail
        return match[0]

    return _TITLE_OR_STREET.sub(replace, text)


def _titles(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        if not match[2] and match[1] not in _NO_DOT_TITLES:
            return match[0]
        following = next_word(match.string, match.end())
        if following in STARTERS:
            return match[0]
        return _readings("titles")[match[1]]

    return _TITLE.sub(replace, text)


def _streets(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        before = previous_word(match.string, match.start())
        if not (_is_capitalised_word(before) or _is_number_word(before)):
            return match[0]
        if match[1].islower():
            # "12 Main st", "41 Brandt hwy": a lower-case street type only after a name in an address (2026-11-20:
            # "the 3 rd quarter", "finished 1 st", "Excel ln returns" are not streets)
            words = previous_words(match.string, match.start(), 4)
            name = (_is_capitalised_word(before) and before not in STARTERS) or re.fullmatch(
                r"\d+(?:st|nd|rd|th)", before
            )
            if not (name and any(_is_number_word(w) for w in words[:-1])):
                return match[0]
        reading = _readings("street_types")[match[1][0].upper() + match[1][1:]]
        dot = match[2]
        if match[3]:
            reading += " " + _readings("directions")[match[3]]
            dot = match[4]
        if dot and starts_sentence(match.string, match.end()):
            reading += "."  # "8 Oak Pl. Watch for the van"; not "Cal. Ct. App. 1982" (the regression corpus)
        return reading

    return _STREET.sub(replace, text)


@cache
def _before_number_pattern() -> tuple[Rule, dict[str, str]]:
    table = _readings("before_number")
    names = "|".join(re.escape(k) for k in sorted(table, key=len, reverse=True))
    pattern = rx(rf"(?<![\w.])({names})(?:(?<=[A-Za-z])\.)?(?:\s?)(?=[A-Z]{{0,3}}\d|(?:[IVXLC]{{1,7}})\b)", holds=False)
    return named(pattern, "words.before_number"), table


_BEFORE_ROMAN = frozenset({"article", "chapter", "volume", "section", "part", "paragraph", "book", "act", "title"})
"""Readings before which a roman numeral may stand ("Art. III", "Vol. II"); the others need a digit."""


def _before_number(text: str) -> str:
    pattern, table = _before_number_pattern()

    def replace(match: re.Match[str]) -> str:
        reading = table[match[1]]
        earlier = [w.lower() for w in previous_words(match.string, match.start(), 2)]
        before = earlier[-1] if earlier else ""
        firm = (
            before == "a" and len(earlier) == 2 and earlier[0] in _NO_AS_WORD | {"firm", "flat", "clear", "big", "hard"}
        )
        if match[1] == "no." and (before in _NO_AS_WORD or firm):
            return match[0]  # "a yes or a no. 3 people voted": the word, ending a sentence (2026-11-20)
        if match[1] in {"No.", "no.", "art."} and _COUNT_OF.match(match.string, match.end()):
            return match[0]  # "No. 4 of the boxes arrived", "modern art. 3 of us went": a count (lexicon audit)
        if match[1] in {"Ch.", "ch."} and _TV_WORDS.search(_sentence_around(match.string, match.start())):
            reading = "channel"  # "on Ch. 4 tonight" (2026-11-20: "chapter")
        if _CODE_NEXT.match(text, match.end()):
            return reading + " "  # "No. 7", "#A7X"
        if reading.lower() not in _BEFORE_ROMAN:
            return match[0]
        return reading.capitalize() + " "  # "Art. III" -> "Article III", read by the roman numeral rules

    return pattern.sub(replace, text)


_CODE_NEXT = rx(r"[A-Z]{0,3}\d")
_COUNT_OF = re.compile(r"\d{1,3}[ \t]+of[ \t]+(?:the|them|us|you|these|those|my|our|your|his|her|their|its|all)\b")
"""A count before "of" ("3 of them"): after "No." or "art." it starts a new sentence, it is no "number" (lexicon
audit, 2026-11-20)."""
# fmt: off
_NO_AS_WORD = frozenset({
    "or", "said", "say", "says", "saying", "answer", "answered", "flatly", "firmly", "just", "simply", "yes",
    "emphatic", "with",
})
# fmt: on
_TV_WORDS = re.compile(
    r"(?i)\b(?:watch\w*|tune[ds]?|tuning|air(?:s|ed|ing)?|tv|television|cable|broadcast\w*|stream\w*|station|"
    r"episode|channel)\b"
)


def _sentence_around(text: str, at: int) -> str:
    start = max(text.rfind(c, max(0, at - 160), at) for c in ".!?\n") + 1
    ends = [i for i in (text.find(c, at + 4, at + 160) for c in "!?\n") if i >= 0]
    return text[start : min(ends) if ends else at + 160]


_UNIT_LIKE = frozenset({"min.", "sec.", "hr.", "hrs.", "est."})
_STRONG_STOPS = frozenset({"etc.", "Mon.", "Tue.", "Tues.", "Wed.", "Thu.", "Thur.", "Thurs.", "Fri.", "Sat.", "Sun."})
"""Abbreviations that rarely precede a name, so a capitalised word after them starts a new sentence ("Due Wed. Bring
forms."; days, months and time zones after them do not: "Fri. Nov. 3"; the fourth review, 2026-11-20)."""


@cache
def _abbreviation_pattern() -> tuple[Rule, dict[str, str]]:
    table = _readings("abbreviations")
    names = "|".join(re.escape(k) for k in sorted(table, key=len, reverse=True))
    return named(rx(rf"(?<![\w.])({names})(?![^\W\d])", holds=False), "words.lexicon_abbreviations"), table


_DAY_MONTH_ABBREVIATIONS = frozenset({"Sun.", "Sat.", "Jan.", "Mar.", "Jun."})
"""Day and month abbreviations that are also words or names ("the Sun.", "with Jan."): at a sentence's end only after
a date word (2026-11-20); the others ("Tue.", "Dec.") are always the day or the month."""
_DATE_WORDS_BEFORE = frozenset({
    "on", "by", "due", "until", "till", "through", "from", "since", "before", "after", "starting", "effective", "in",
    "of", "this", "next", "last", "every", "each", "early", "late", "mid", "thru", "closed", "open", "opens",
    "closes", "and", "or", "to", "-",
})  # fmt: skip


_COUNTY_NEXT = frozenset({"sheriff", "sheriff's", "courthouse", "commissioners", "assessor", "assessor's", "treasurer",
                          "coroner", "recorder", "jail", "fairgrounds", "prosecutor", "registrar", "deputies",
                          "commissioner", "schools", "school", "public", "government", "residents", "voters",
                          "elections", "election", "roads", "parks", "library", "libraries", "courts", "commission",
                          "landfill", "transit", "democrats", "republicans"})  # fmt: skip
"""Words that only a county has: after a name that is no business's, "Co." before them is County ("the Orange Co.
Sheriff", "Polk Co. schools", "Fairfax Co. Public Schools")."""
_COUNTY_SHARED = frozenset({"clerk", "clerk's", "auditor", "health", "fair", "board", "officials", "office", "offices",
                            "department", "hospital", "airport", "fire", "police", "ems", "attorney", "court",
                            "jury", "planning", "zoning", "council", "line", "seat"})  # fmt: skip
"""Words a county and a company share ("the Acme Co. clerk", "Marin Co. health"): County only after a county's
name (`_COUNTY_NAMES`; the coordinator's sixth-round ruling)."""
# fmt: off
_COUNTY_NAMES = frozenset({
    "Marin", "Kern", "Fairfax", "Polk", "Maricopa", "Multnomah", "Cook", "Orange", "Dade", "Miami-Dade", "Broward",
    "Hennepin", "Cuyahoga", "Allegheny", "Westchester", "Nassau", "Suffolk", "Fresno", "Sonoma", "Napa", "Ventura",
    "Riverside", "Alameda", "Sacramento", "Placer", "Shasta", "Humboldt", "Monterey", "Tulare", "Stanislaus", "Merced",
    "Solano", "Yolo", "Pima", "Yavapai", "Coconino", "Mohave", "Pinellas", "Hillsborough", "Duval", "Volusia",
    "Brevard", "Sarasota", "Manatee", "Collier", "Osceola", "Pasco", "Alachua", "Escambia", "Okaloosa", "Bexar",
    "Travis", "Tarrant", "Collin", "Denton", "Hidalgo", "Nueces", "Lubbock", "Galveston", "Brazoria", "DuPage",
    "McHenry", "Macomb", "Oakland", "Washtenaw", "Kalamazoo", "Ingham", "Genesee", "Dane", "Waukesha", "Milwaukee",
    "Ramsey", "Anoka", "Gwinnett", "Cobb", "DeKalb", "Chatham", "Mecklenburg", "Wake", "Guilford", "Buncombe",
    "Henrico", "Chesterfield", "Loudoun", "Arlington", "Bergen", "Monmouth", "Passaic", "Onondaga", "Dutchess",
    "Ulster", "Rockland", "Bucks", "Lehigh", "Luzerne", "Lackawanna", "Dauphin", "Berks", "Westmoreland", "Hampden",
    "Barnstable", "Litchfield", "Snohomish", "Spokane", "Kitsap", "Whatcom", "Yakima", "Washoe", "Arapahoe", "Larimer",
    "Weld", "Bernalillo", "Sedgwick", "Shawnee", "Wyandotte", "Sarpy", "Rutherford", "Tuscaloosa", "Hinds", "Rankin",
    "Caddo", "Pulaski", "Horry", "Greenville", "Richland", "Spartanburg", "Honolulu", "Maui", "Kauai", "Contra Costa",
    "San Mateo", "Santa Clara", "Santa Barbara", "San Bernardino", "San Diego", "Los Angeles", "El Dorado",
    "San Joaquin", "Palm Beach", "Salt Lake", "Prince William", "Anne Arundel", "Prince George's", "Fort Bend",
    "Kings", "Queens", "Bronx", "Erie", "Kane", "Summit", "Lucas", "Kenton", "Davidson", "Mobile", "Baldwin",
})
# fmt: on
"""Names that are a county's and seldom a business's (a person's surname such as "Johnson" or "Washington" is left
out: "Johnson Co." reads Company unless a county's own word follows)."""
_BUSINESS_WORDS = frozenset({
    "Motor", "Motors", "Manufacturing", "Trading", "Oil", "Gas", "Electric", "Chemical", "Steel", "Mining", "Railroad",
    "Railway", "Insurance", "Trust", "Publishing", "Coffee", "Tea", "Candy", "Lumber", "Supply", "Hardware", "Bakery",
    "Brewing", "Tobacco", "Packing", "Shipping", "Tire", "Rubber", "Paper", "Glass", "Iron", "Power", "Telephone",
    "Telegraph", "Fruit", "Milling", "Biscuit", "Furniture", "Construction", "Engineering", "Machine", "Tool", "Book",
    "Textile", "Mills", "Pump", "Aircraft", "Shoe", "Indemnity", "Investment", "Realty", "Transfer", "Trucking",
    "Plumbing", "Roofing", "Printing", "Dairy", "Grocery", "Drug", "Pharmaceutical", "Cement", "Coal", "Water",
})  # fmt: skip


_FAIR_AS_ADJECTIVE = frozenset({"price", "prices", "value", "share", "shares", "deal", "deals", "trade", "market",
                                "wage", "wages", "play", "use", "game", "chance", "shot", "amount", "warning",
                                "treatment", "hearing", "trial", "terms", "rate", "rates"})  # fmt: skip
"""Nouns after "fair" that make it the adjective ("a Co. fair price"), not a county's fair."""


def _county(text: str, start: int, following: str) -> bool:
    """Whether "Co." at `start` is County (the coordinator's sixth-round ruling): after a name that is no business's,
    before a county's own word, or before a word a county shares with a company after a county's name."""
    before = text[max(0, start - 40) : start].rstrip()
    if before.endswith(("&", " and")):
        return False  # "Dodd, Mead & Co."
    words = re.findall(r"[A-Z][\w'\u2019-]*", before.split(".")[-1])[-3:]
    if not words or any(w in _BUSINESS_WORDS for w in words):
        return False  # "Ford Motor Co. health plan", "American Book Co."
    nxt = following.lower()
    if nxt in _COUNTY_NEXT:
        return True
    if nxt in {"fair", "fairs", "fair's"}:
        then = re.match(r"Co\.\s+fair\S*\s+([A-Za-z]+)", text[start : start + 40])
        if not then or then[1].lower() not in _FAIR_AS_ADJECTIVE:
            return True  # "The Dixon Co. fair opens Friday": a county fair (the reviewer's deciding pass)
    named = any(" ".join(words[i:]) in _COUNTY_NAMES for i in range(len(words)))
    business_next = {"inc", "employees", "shares", "stock", "products", "ceo", "president", "plant", "factory",
                     "store", "brand", "sales", "customers", "headquarters", "warehouse"}  # fmt: skip
    return named and nxt not in business_next  # "Marin Co. health", "v. Multnomah Co., 287 Or"


_BE_FORMS = frozenset({"is", "are", "was", "were", "be", "been", "not", "all", "also", "fees", "tax", "taxes"})
_TIME_WORDS_BEFORE_DAY = frozenset({"a.m", "p.m", "am", "pm", "noon", "midnight", "a", "one", "two", "three", "four",
                                    "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"})  # fmt: skip
"""Words before a sentence-final "Sat." or "Sun." that make it the day: a time or a number ("until 6 p.m. Sun.",
"open 9-1 Sat.", "on a Sat."; the third review, 2026-11-20)."""


def _sentence_final(text: str, end: int) -> bool:
    """Whether an abbreviation's full stop at text[end - 1] ends the text, a line or a sentence (a capital or nothing
    after it), with no number after it."""
    rest = text[end : end + 3]
    return not rest.strip() or rest[:1] == "\n" or (rest[:1] == " " and rest[1:2].isupper())


def before_word(text: str, start: int) -> str:
    return previous_word(text, start)


_SISTER_NAMES = frozenset({
    "abigail", "agnes", "alice", "angela", "ann", "anna", "anne", "assumpta", "audrey", "barbara", "beatrice",
    "bernadette", "bridget", "brigid", "camille", "carmel", "carol", "catherine", "cecilia", "celine", "charlotte",
    "christina", "christine", "claire", "clara", "clare", "concepta", "consuelo", "diane", "dolores", "dorothy",
    "edith", "eileen", "eleanor", "elena", "elizabeth", "ellen", "emily", "emma", "esther", "evelyn", "faith",
    "faustina", "felicity", "florence", "frances", "gemma", "genevieve", "gertrude", "gianna", "gloria", "grace",
    "guadalupe", "hannah", "helen", "helena", "hope", "immaculata", "irene", "isabel", "isabella", "jacinta", "jane",
    "janet", "jean", "jeanne", "joan", "josephine", "joy", "joyce", "judith", "julia", "julie", "june", "karen",
    "kateri", "katherine", "kathleen", "kathryn", "laura", "lillian", "linda", "louise", "lucia", "lucille", "lucy",
    "lydia", "madeline", "magdalena", "magdalene", "margaret", "maria", "marie", "marion", "martha", "mary",
    "maureen", "mercedes", "mildred", "miriam", "monica", "muriel", "nancy", "naomi", "norma", "olive", "patricia",
    "paula", "pauline", "pearl", "perpetua", "philomena", "phoebe", "phyllis", "pia", "pilar", "priscilla", "rachel",
    "rebecca", "regina", "rita", "roberta", "rosario", "rose", "rosemary", "ruth", "sandra", "sarah", "scholastica",
    "sharon", "shirley", "sofia", "sophia", "susan", "sylvia", "teresa", "theresa", "therese", "ursula", "valerie",
    "vera", "veronica", "virginia", "vivian", "winifred", "zita",
})  # fmt: skip
"""Female and religious given names after which "Sr." is Sister ("Sr. Mary Agnes", "Sr. Clare"), never a surname
("Sr. Lopez") or a title paired with "Jr." ("Jr. or Sr. Lopez")."""


def _context_free(text: str) -> str:
    pattern, table = _abbreviation_pattern()

    def replace(match: re.Match[str]) -> str:
        written = match[1]
        before = _text_before(match.string, match.start())
        if written in _UNIT_LIKE and re.search(r"(?:\d\s?|/)$", before):
            return written  # "30 min." and "mL/min." are units, read later
        if written == "Est." and not _YEAR_AFTER.match(match.string, match.end()):
            return "Estimated" + _stop(match, written)
        if written == "Sat." and next_word(match.string, match.end()).lower() == "fat":
            return "Saturated"  # a nutrition label
        final = written in _DAY_MONTH_ABBREVIATIONS and _sentence_final(match.string, match.end())
        prior = before_word(match.string, match.start())
        timed = bool(re.search(r"\d", prior)) or prior.lower().rstrip(".") in _TIME_WORDS_BEFORE_DAY
        if final and prior.lower() not in _DATE_WORDS_BEFORE and not timed:
            return written  # "orbits the Sun.", "lunch with Jan.": no date (2026-11-20); "open 9-1 Sat." is the day
        if written == "Sr.":
            following = next_word(match.string, match.end())
            prev2 = [w.lower().rstrip(".,/") for w in previous_words(match.string, match.start(), 2)]
            jr_paired = any(w in {"jr", "junior"} for w in prev2)
            named = following.lower() in _SISTER_NAMES
            if (
                named
                and not jr_paired
                and not _is_capitalised_word(prior.rstrip(","))
                and prior.lower() not in _DETERMINERS
            ):
                return "Sister"  # "Sr. Mary Agnes runs the school"; "Tom Lee Sr." and "Jr. or Sr. Lopez" stay Senior
        if written == "Co." and _county(match.string, match.start(), next_word(match.string, match.end())):
            return "County"  # "the Orange Co. Sheriff", "Polk Co. schools", "Marin Co. health" (sixth round)
        if written == "min." and prior.lower() in {"a", "one", "just"} and _sentence_final(match.string, match.end()):
            return "minute" + _stop(match, written)  # "wait a min." (lexicon audit)
        if written == "incl.":
            stop = _stop(match, written)
            return ("included" if prior.lower() in _BE_FORMS or stop else "including") + stop  # "water incl. Cats"
        if written == "ins." and match.string[match.start() - 1 : match.start()] == "-":
            return written  # "walk-ins."
        if written == "ins." and re.search(r"\d\s?$", before):
            return "inches" + _stop(match, written)
        if written in {"approx.", "approx"}:
            following = next_word(match.string, match.end())
            if following.islower() and not _NUMBER_WORD.fullmatch(following) and following not in _FUNCTION_WORDS:
                return "approximate"  # "the approx. cost": an adjective (2026-11-20)
        return table[written] + _stop(match, written)

    return pattern.sub(replace, text)


_YEAR_AFTER = rx(r"\s?\d{4}\b")
_FUNCTION_WORDS = frozenset(
    {
        "and",
        "or",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "the",
        "a",
        "an",
        "by",
        "with",
        "from",
        "as",
        "than",
        "per",
        "each",
        "is",
        "was",
        "are",
        "were",
        "be",
    }
)
_NUMBER_WORD = re.compile(
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred|a|an|half|dozen)"
)


def _text_before(text: str, start: int) -> str:
    return text[max(0, start - 12) : start]


_OBJECT_TAKING = frozenset({"incl.", "excl.", "approx.", "esp.", "Incl.", "Excl.", "Approx."})
_COMMON_CAPITAL_THEN_LOWER = re.compile(r"[ \t]+([A-Z][a-z]+)[ \t]+[a-z]")


def _stop(match: re.Match[str], written: str) -> str:
    if not written.endswith("."):
        return ""
    if written in _OBJECT_TAKING:
        new = _COMMON_CAPITAL_THEN_LOWER.match(match.string, match.end())
        if new is not None and is_word(new[1].lower()) and new[1].lower() not in GIVEN_NAMES:
            return "."  # "Heat and hot water incl. Cats are welcome": a common word and a clause start a sentence
    return "." if ends_sentence(match.string, match.end(), strong=written in _STRONG_STOPS) else ""


_HOUSE_DIRECTION = rx(r"(?<![\w.,$])(?P<n>\d{1,5}) (?P<d>[NSEW])\. (?=[A-Z][a-z]+)")
"""A direction with its full stop between a house number and a street's name, "410 W. Elm" (2026-11-20: "watts")."""


_CITATION_WORDS = frozenset({"Ct", "Ed", "App", "Supp", "Rptr", "Cir", "Dist", "Cal", "Ill", "Fed", "Reg", "Rep",
                             "Div", "Super", "Misc", "Bankr", "Cl", "Cust", "Vet", "Tax"})  # fmt: skip
"""Reporter and court words after a capital letter in a citation ("102 S. Ct. 3331", "73 L. Ed. 2d"), never a street."""
_ADDRESS_CUES = frozenset({"to", "at", "on", "from", "deliver", "delivered", "ship", "shipped", "send", "sent",
                           "mail", "mailed", "visit", "located", "address", "is", "near", "meet", "pick", "drop",
                           "park"})  # fmt: skip


def _house_direction(match: re.Match[str]) -> str:
    """ "410 W. Elm St.": a direction, when a street follows (a street type within four words, or an address cue
    before the number); not "102 S. Ct. 3331", "1 W. LaFave, Search and Seizure" in a citation (the regression
    corpus, 2026-11-20)."""
    text = match.string
    following = next_word(text, match.end())
    if following in _CITATION_WORDS:
        return match[0]
    ahead = text[match.end() : match.end() + 60].split()[1:5]
    typed = any(w.rstrip(".,").capitalize() in _street_type_words() for w in ahead)
    before = previous_word(text, match.start()).lower()
    if not (typed or before in _ADDRESS_CUES):
        return match[0]
    return f"{nominal(match['n'])} {_readings('directions')[match['d']]} "


def _direction_before_street(text: str) -> str:
    text = _HOUSE_DIRECTION.sub(_house_direction, text)

    def replace(match: re.Match[str]) -> str:
        before = previous_word(match.string, match.start())
        if _is_capitalised_word(before) and before not in STARTERS:
            return match[0]  # an initial in a name ("George W. Bush Ave.")
        return _readings("directions")[match[1]] + " "

    return _DIRECTION_BEFORE_STREET.sub(replace, text)


_ORDINAL_WORDS = ("First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth", "Tenth",
                  "Eleventh")  # fmt: skip
_CIRCUIT = rx(
    r"(?P<court>\b(?:1[01]|[1-9])(?:st|nd|rd|th|d)|\bD\.\s?C\.|\bFed\.|\b(?:"
    + "|".join(_ORDINAL_WORDS)
    + r")|\bFederal)\s?Cir\.(?:[ \t]?(?P<year>(?:1[89]|20)\d{2})(?!\d))?"
)
"""A federal court of appeals in a citation, "9th Cir.", "(2d Cir.1998)", "D.C. Cir.": "Ninth Circuit", never a
street's Circle (the fifth round, 2026-11-20); a year after it is a year."""
_SERIES = r"(?:[2-9](?:d|th))"
_REPORTERS = (
    r"U\.\s?S\.(?!\s?C)|US(?=\s\d)|S\.\s?Ct\.|S\s?Ct(?=\s\d)|L\.\s?Ed\.(?:\s?2d)?|L\s?Ed(?:\s?2d)?(?=\s\d)|"
    r"F\.\s?Supp\.(?:\s?" + _SERIES + r")?|F\.\s?App(?:'|\u2019)x|F\.(?:\s?" + _SERIES + r")?|"
    r"A\.\s?L\.\s?R\.(?:\s?" + _SERIES + r"|\s?Fed\.(?:\s?" + _SERIES + r")?)?|A\.(?:\s?" + _SERIES + r")?|"
    r"P\.(?:\s?" + _SERIES + r")?|N\.\s?[EW]\.(?:\s?" + _SERIES + r")?|S\.\s?[EW]\.(?:\s?" + _SERIES + r")?|"
    r"So\.(?:\s?" + _SERIES + r")?|Cal\.\s?Rptr\.(?:\s?" + _SERIES + r")?|Cal\.\s?App\.(?:\s?" + _SERIES + r")?|"
    r"Cal\.(?:\s?" + _SERIES + r")?|N\.\s?Y\.\s?S\.(?:\s?" + _SERIES + r")?|N\.\s?Y\.(?:\s?" + _SERIES + r")?|"
    r"B\.\s?R\.|Ill\.\s?App\.(?:\s?" + _SERIES + r")?|Ill\.(?:\s?2d)?"
)
_CASE_CITATION = rx(
    r"(?<![\w.,$])(?P<vol>\d{1,4})[ \t](?P<rep>" + _REPORTERS + r")[ \t]?(?P<page>\d{1,5})"
    r"(?=[ \t]*(?:[,;)\]]|\(|$|\.(?:\s|$)|\n))"
)
"""A case's citation, volume, reporter and first page: "347 U.S. 483" is "three forty-seven U S four eighty-three",
"410 F.3d 1131" "four ten F third eleven thirty-one", "47 A.L.R.4th 1" (the fifth round, 2026-11-20: "F. three d")."""
_COURT_YEAR = rx(r"(?<=\.)[ \t]?(?P<year>(?:1[89]|20)\d{2})(?=\))")
"""A year closing a court's parenthesis after its abbreviation, "(S.D.N.Y. 1997)": a year, not a count."""


def _court(match: re.Match[str]) -> str:
    court = match["court"]
    if court[0].isdigit():
        reading = _ORDINAL_WORDS[int(re.match(r"\d+", court)[0]) - 1]  # type: ignore[index]
    elif court.startswith("D"):
        reading = "D C"
    elif court.startswith("Fed"):
        reading = "Federal"
    else:
        reading = court
    said = f"{reading} Circuit"
    if match["year"]:
        return f"{said} {year(int(match['year']))}"
    return said + ("." if ends_sentence(match.string, match.end()) else "")


def _reporter_words(reporter: str) -> str:
    """ "S. Ct." is the Supreme Court Reporter, said "Supreme Court"; "Rptr." is "Reporter"; letters are spelled."""
    if re.fullmatch(r"S\.?\s?Ct\.?", reporter):
        return "Supreme Court"
    out = []
    for piece in re.findall(r"App(?:'|\u2019)x|\d(?:d|th)|[A-Za-z]+", reporter):
        if piece[0].isdigit():
            out.append(ordinal(int(piece[0])))
        elif piece.startswith("App") and piece.endswith("x"):
            out.append("Appendix")
        elif piece == "Rptr":
            out.append("Reporter")
        elif len(piece) == 1 or piece.isupper():
            out.append(" ".join(piece))
        else:
            out.append(piece)
    return " ".join(out)


def _case_citation(match: re.Match[str]) -> str:
    page = match["page"]
    said_page = nominal(page) if len(page) <= 4 else cardinal(int(page))
    return f"{nominal(match['vol'])} {_reporter_words(match['rep'])} {said_page}"


def court_citations(text: str) -> str:
    """Case citations and courts (`_CASE_CITATION`, `_CIRCUIT`, `_COURT_YEAR`), before the abbreviations read "Cir." as
    a street's Circle."""
    text = _CIRCUIT.sub(_court, text)
    text = _CASE_CITATION.sub(_case_citation, text)
    return _COURT_YEAR.sub(lambda m: " " + year(int(m["year"])), text)  # "(Ct.App.1980)": a space before the year


_REVENUE = rx(r"\bRev\.[ \t]+(?P<k>Proc|Rul)\.")
"""The IRS's "Rev. Proc." and "Rev. Rul.": "Revenue Procedure", "Revenue Ruling", never "Reverend" (the reviewer's
deciding pass)."""


def abbreviations(text: str) -> str:
    """Titles, street types, words before numbers and the context-free list (module docstring)."""
    text = _REVENUE.sub(lambda m: "Revenue Procedure" if m["k"] == "Proc" else "Revenue Ruling", text)
    text = court_citations(text)
    text = _direction_before_street(text)
    text = _title_or_street(text)
    text = _titles(text)
    text = _streets(text)
    text = _before_number(text)
    return _context_free(text)


# --- roman numerals --------------------------------------------------------------------------------------------------

# fmt: off
_REGNAL = frozenset({
    "Alexander", "Alfonso", "Amenhotep", "Anne", "Benedict", "Boniface", "Catherine", "Charles", "Clement",
    "Constantine", "Edward", "Elizabeth", "Ferdinand", "Francis", "Frederick", "George", "Gregory", "Gustav",
    "Gustavus", "Harold", "Henry", "Innocent", "James", "John", "Juan", "Leo", "Leopold", "Louis", "Ludwig", "Mary",
    "Napoleon", "Nicholas", "Paul", "Peter", "Philip", "Pius", "Ptolemy", "Ramesses", "Ramses", "Richard", "Robert",
    "Rudolf", "Sixtus", "Stephen", "Urban", "Victor", "Wilhelm", "William",
})
# fmt: on
"""Given names that take a regnal number: "Henry VIII" is "Henry the Eighth"."""

# fmt: off
_SEQUEL_WORDS = frozenset({
    "War", "Bowl", "Chapter", "Part", "Act", "Scene", "Book", "Volume", "Vol", "Title", "Type", "Phase", "Stage",
    "Class", "Level", "Episode", "Section", "Article", "Mark", "Mk", "Round", "Tier", "Grade", "Division", "League",
    "Series", "Season", "Apollo", "Gemini", "Vatican", "Olympiad", "Category", "Schedule", "Appendix", "Artemis",
    "WrestleMania", "Wrestlemania", "Voyager", "Pioneer", "Vostok", "Soyuz",
})
# fmt: on
"""Words after which a roman numeral is a cardinal: "World War II" is "World War Two"."""

# fmt: off
_LOWER_SEQUEL_WORDS = frozenset({
    "type", "class", "grade", "stage", "phase", "level", "category", "schedule", "article", "chapter", "section",
    "volume", "part", "book", "act", "title", "appendix", "tier", "division",
})
_AFTER_PRONOUN = frozenset({
    "am", "was", "made", "make", "saw", "see", "like", "liked", "want", "wanted", "need", "needed", "use", "used",
    "had", "have", "know", "knew", "think", "thought", "love", "loved", "prefer", "preferred", "found", "find",
    "bought", "buy", "chose", "choose", "picked", "pick", "mean", "meant", "will", "would", "can", "could", "did",
    "do", "got", "get", "wrote", "write", "read", "play", "played", "tried", "try", "said", "say", "told", "called",
    "drew", "draw", "built", "build", "and", "or", "but", "too", "also",
})
# fmt: on
_ROMAN = rx(r"\b(WrestleMania|Wrestlemania|[A-Z][a-z]+|[a-z]{3,}|[A-Z]{3,})[ \t]+([IVXLCDM]+)(?=\b|'s\b|\u2019s\b)")
_ALL_CAPS_RUN = rx(r"\b[A-Z]{2,}(?:\s+[A-Z]{2,})+\b")
_SPELLED_NEXT = re.compile(r"[ \t]+(?:[A-Z](?![\w'])|(?:triple|double)\b)")
"""A spelled letter after a numeral-looking capital ("Henry V I P"), or "triple" ("I triple E"): letters, not a
numeral."""
_WIDE_NUMERAL_WORDS = frozenset({"Bowl", "Olympiad", "Pius", "Pope", "WrestleMania", "Wrestlemania"})
"""Words after which a numeral may hold L, C, D or M ("Super Bowl LVIII"); after others only I, V and X count, so
"type MIX", "Book CD", "Type MD", "Act MI", "Volume MX" and "Louis CK" are not numerals (2026-11-20)."""
_PRONOUN_I_NEXT = frozenset({"diabetes", "error", "errors", "collagen", "fibers", "fibres", "supernova", "supernovae",
                             "and", "or", "of", "to", "in", "on", "at", "for", "with", "vs"})  # fmt: skip
"""After a lower-case cue word a lone "I" is a numeral only before these ("type I diabetes", "part I of"), else the
pronoun ("the part I enjoyed", "the type I should buy")."""
_LONE_I_NUMERAL = re.compile(
    r"(?:['\u2019]s\b|[ \t]*(?:[,.;:)!?|]|$)|[ \t]+(?:of|and|ruled|reigned|died|became|married|succeeded|founded|"
    r"built|signed|granted|crowned|abdicated)\b)"
)
"""After a name a lone "I" is a numeral only before punctuation, the end, or "of" and a few verbs only a ruler takes
("Henry I of England", "Charles I, king", "Henry I died"); else the pronoun: "Ask Maria Lopez I think she knows"
(the third review, 2026-11-20)."""
_REGNAL_CONTEXT = re.compile(
    r"\b(?:reign|reigned|reigns|reigning|monarchs?|monarchy|throne|dynast(?:y|ies)|Tudors?|Stuarts?|Plantagenets?|"
    r"coronation|crowned|kings?|queens?|centur(?:y|ies)|abdicat\w*|succeeded|empire)\b"
    r"|\b[A-Z][a-z]+ (?:II|III|IV|VI|VII|VIII|IX|XI|XII|XIII|XIV|XV|XVI)\b|(?<![\w.,])1\d{3}(?![\w,]|\.\d)"
    r"|\b(?:eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen) (?:hundred|oh|[a-z]+ty)\b"
)
"""A sentence plainly about monarchs: a reign, a throne, a century, a year before 2000 or another regnal numeral
("Henry VIII", "Edward VI"). Found once per call and looked up by sentence (the reviewer's fifth pass: a search of the
whole text for every "Name I" grew with the square of its length)."""
_PRONOUN_I_VERBS = frozenset({
    "know", "knew", "met", "meet", "need", "needed", "hope", "hoped", "can", "cannot", "could", "think", "thought",
    "am", "have", "will", "would", "shall", "should", "might", "must", "may", "want", "wanted", "love", "loved",
    "like", "liked", "saw", "see", "said", "say", "told", "tell", "remember", "remembered", "guess", "mean", "meant",
    "feel", "felt", "believe", "believed", "wish", "wished", "called", "asked", "ask", "got", "get", "did", "do",
    "just", "also", "really", "already", "still", "even", "trust", "miss", "missed", "owe", "promise", "swear", "bet",
    "agree", "understand", "doubt", "heard", "hear", "talked", "spoke", "texted", "emailed", "admire", "adore", "hate",
})  # fmt: skip
"""Words after a lone "I" that make it the pronoun whatever comes before ("The John I know", "Mary I need you here",
"Paul I hope you are well": the reviewer's fifth pass, ruled by the coordinator). A monarch's own verbs ("was",
"had", "died", "went") decide nothing: the sentence's cue does."""
_MONARCH_VERBS = frozenset({
    "founded", "ruled", "reigned", "died", "became", "married", "succeeded", "built", "signed", "granted", "crowned",
    "abdicated", "conquered", "executed", "beheaded", "invaded", "united", "issued", "commissioned", "lost", "won",
    "defeated", "fought", "led", "ordered", "established", "introduced", "declared", "inherited", "annexed", "ascended",
})  # fmt: skip
"""A monarch's verbs right after a regnal name and "I": the monarch, unless a first person follows ("John I lost my
keys"; the reviewer's fifth pass labelled "Peter I founded St. Petersburg" and "Charles I lost his head" right)."""
_FIRST_PERSON_AFTER = re.compile(r"(?i)(?:[ \t]+\S+){0,5}?[ \t]+(?:my|me|myself|mine|i|we|us|our)\b")
_I_CONTRACTION = re.compile(r"[ \t]*['\u2019](?:m|ve|ll|d)\b|[ \t]+\w+n['\u2019]t\b")
_OF_PLACE = re.compile(r"[ \t]+of[ \t]+[A-Z]")
_GOVERNED_END = re.compile(r"[ \t]*[,.;:!?)]")


class _Sentences:
    """For one call: where each sentence starts, and which sentences hold a monarch's cue (`_REGNAL_CONTEXT`)."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.stops = [m.end() for m in re.finditer(r"[.!?\n]+(?=\s|$)", text)]
        self.cued = {self.index(m.start()) for m in _REGNAL_CONTEXT.finditer(text)}

    def index(self, at: int) -> int:
        return bisect.bisect_right(self.stops, at)

    def cue(self, at: int) -> bool:
        return self.index(at) in self.cued


_REGNAL_BEFORE = frozenset({"of", "by", "under", "from", "with", "and", "to", "for", "against", "after", "before",
                            "during", "like", "than", "as", "when", "where", "while", "the"})  # fmt: skip
_REGNAL_TITLES = frozenset({"King", "Queen", "Pope", "Emperor", "Empress", "Tsar", "Czar", "Prince", "Princess",
                            "Saint", "St", "Pharaoh", "Kaiser", "Sultan", "Shah", "Duke", "Earl", "Count"})  # fmt: skip
_CODE_NUMBER_WORDS = frozenset({"zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"})
_NOT_AFTER_IV = frozenset({"fluids", "fluid", "drip", "drips", "line", "lines", "bag", "bags", "antibiotics", "pole",
                           "therapy", "push", "access", "site", "tubing", "infusion", "iron", "vitamin"})  # fmt: skip


def roman_numerals(text: str) -> str:
    """ "Henry VIII" -> "Henry the Eighth", "World War II" -> "World War Two", "Super Bowl LX" -> "Super Bowl Sixty",
    "Rocky IV" -> "Rocky Four". A lone "I", "V" or "X" counts only after a regnal name or a sequel word. Precision
    before recall (2026-11-20): a numeral holds only I, V and X but after a few words ("Super Bowl"), stays on the
    line of its word, is not one letter of a spelled run ("Henry V I P"), and a regnal number is at most forty."""

    sentences: list[_Sentences] = []

    def cued(match: re.Match[str]) -> bool:
        if not sentences or sentences[0].text is not match.string:
            sentences[:] = [_Sentences(match.string)]
        return sentences[0].cue(match.start())

    def replace(match: re.Match[str]) -> str:
        word, numeral = match[1], match[2]
        value = roman_value(numeral)
        if value is None:
            return match[0]
        joined = match.string[match.end() : match.end() + 2]
        if joined[:1] == "&" or (joined[:1] == "/" and joined[1:2].isalpha()):
            return match[0]  # "IV&V", "I/O": letters of an initialism; "Annex II/3" stays a numeral (deciding pass)
        if not set(numeral) <= set("IVX") and word not in _WIDE_NUMERAL_WORDS:
            return match[0]
        if _SPELLED_NEXT.match(match.string, match.end()) or (len(numeral) == 1 and word.isupper()):
            return match[0]  # "Henry V I P", "Louis C K": spelled letters, not a numeral
        following = next_word(match.string, match.end()).lower()
        if len(numeral) == 1 and following in _CODE_NUMBER_WORDS:
            return match[0]  # "Part X four": a code's letter and its digit, read by the code rule ("x4"; sixth round)
        if numeral == "IV" and following in _NOT_AFTER_IV:
            return match[0]  # "IV fluids": intravenous
        if word.isupper():
            # "PART XL": a capital sequel word ("XL" alone stays a size); "SCHOLAR III": two or more of I, V, X
            if word.capitalize() in _SEQUEL_WORDS or (len(numeral) >= 2 and set(numeral) <= set("IVX")):
                return f"{word} {_title_case(cardinal(value))}"
            return match[0]
        if word.islower():
            # a lower-case word takes a numeral only when it names a kind or a part ("type I diabetes", "article
            # III"), and a lone "I" only before a word that cannot follow the pronoun ("the part I enjoyed" keeps it)
            if word not in _LOWER_SEQUEL_WORDS:
                return match[0]
            if numeral == "I" and following and following not in _PRONOUN_I_NEXT:
                return match[0]
            return f"{word} {cardinal(value)}"
        ahead = previous_word(match.string, match.start()).rstrip(".")
        titled = ahead in _REGNAL_TITLES
        if word in _REGNAL or titled:
            if numeral == "I" and not _lone_i_regnal(match, following, titled, ahead, cued):
                return match[0]  # "The John I know", "Tell Paul I said hi": the pronoun (the sixth round)
            if value > 40:
                return match[0]
            return f"{word} the {_title_case(ordinal(value))}"
        before_name = match.string[max(0, match.start() - 40) : match.start()]
        given = re.search(r"([A-Z][a-z]+)\.? $", before_name)  # the name before, with nothing but a space between
        honorific = {"Mr", "Mrs", "Ms", "Dr", "Mister", "Missus", "Doctor", "Miz"}
        person = given is not None and (given[1].lower() in GIVEN_NAMES or given[1] in honorific)
        generational = len(numeral) >= 2  # a lone "V" or "X" after a name is no suffix ("Anna Lee V"; fifth round)
        if person and generational and value <= 10 and set(numeral) <= set("IVX") and word not in _SEQUEL_WORDS:
            return f"{word} the {_title_case(ordinal(value))}"  # "Carlos Ruiz IV", "Mr. Hale III" (2026-11-20)
        if word in _SEQUEL_WORDS:
            if numeral == "I" and (following in _PRONOUN_I_VERBS or _I_CONTRACTION.match(match.string, match.end())):
                return match[0]  # "the Pioneer I know": the pronoun
            return f"{word} {_title_case(cardinal(value))}"
        if (
            len(numeral) >= 2
            and set(numeral) <= set("IVX")
            and word not in STARTERS
            and not _NUMBER_NAME.fullmatch(word)
        ):
            return f"{word} {_title_case(cardinal(value))}"  # "Rocky IV"; not "Then IV fluids"
        return match[0]

    return _ROMAN.sub(replace, text)


def _lone_i_regnal(
    match: re.Match[str], following: str, titled: bool, ahead: str, cued: Callable[[re.Match[str]], bool]
) -> bool:
    """Whether "Name I" is a monarch (the coordinator's sixth-round ruling): never before a verb the pronoun takes ("The
    John I know", "Mary I need you"); else only with "of" and a place after it ("Henry I of England"), a title before
    ("King John I"), a governing word before and a stop after ("under Henry I."), or a monarch's cue in its sentence
    (a reign, a throne, a century, a year before 2000: "Mary I reigned from 1553")."""
    rest = match.string[match.end() :]
    if following in _PRONOUN_I_VERBS or _I_CONTRACTION.match(rest):
        return False
    if _OF_PLACE.match(rest) or titled:
        return True
    if following in _MONARCH_VERBS and not _FIRST_PERSON_AFTER.match(rest):
        return True  # "Peter I founded St. Petersburg", "Charles I lost his head"; "John I lost my keys" is the pronoun
    if ahead.lower() in _REGNAL_BEFORE and _GOVERNED_END.match(rest):
        return True
    return cued(match)


def _title_case(words: str) -> str:
    return " ".join("-".join(p.capitalize() for p in w.split("-")) for w in words.split(" "))


# --- initialisms and acronyms ----------------------------------------------------------------------------------------

_AMPERSAND_LETTERS = rx(r"(?<![\w&])([A-Z]{1,4})&([A-Z]{1,4})((?:'|\u2019)s)?(?![\w&])")
"""Letters joined by "&" ("FD&C", "P&G"; "AT&T" is a phrase): spelled, "F D and C" (2026-11-20: "FD" was kept)."""
_DOTTED = rx(r"(?<![\w.])((?:[A-Za-z]\.){2,})(?!\w)")
_WIFI = rx(r"\b(?:WI-FI|WIFI|wi-fi|WiFi|Wifi)\b")
"""Wi-Fi in any case: written "Wi-Fi", never spelled "W I-F I" (2026-11-20)."""
_CAPS = rx(r"(?<![\w&'\u2019])([A-Z]{2,})((?:'|\u2019)[sS]|s)?(?![\w&])")
_ALONE = re.compile(r"[\s\"'\u201c\u2018(]*[A-Z]{2,}(?:['\u2019][sS])?[.!?\u2026]*[\s\"'\u201d\u2019)]*")
"""A text that is a single capital token: an English word ("US", "IT?", "NO") stays as written, with nothing around
it to show an initialism; one that is no word ("FBI?") is spelled as anywhere (the builder's misses, 2026-11-20)."""
_VOWELS = set("AEIOUY")
_SENTENCE = rx(r"[^.!?\n]+[.!?]*")

# fmt: off
_NUMBER_WORDS = frozenset({
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "hundred",
    "thirty", "fifteen", "forty", "forty-five", "oclock", "o'clock",
})
_DETERMINERS = frozenset({
    "the", "a", "an", "our", "your", "their", "his", "her", "its", "my", "this", "that", "these", "those", "any",
    "each", "every", "no", "per",
})
_EVIDENCE_AFTER = {
    "US": frozenset({
        "dollar", "dollars", "citizen", "citizens", "government", "military", "economy", "army", "navy", "senate",
        "congress", "embassy", "president", "history", "market", "markets", "stocks", "troops", "forces", "soil",
        "border", "patent", "law", "laws", "court", "courts", "election", "elections", "census", "states", "state",
        "highway", "route", "open", "postal", "mail", "dollar-denominated",
    }),
    "IT": frozenset({
        "department", "team", "support", "staff", "manager", "managers", "services", "security", "budget", "desk",
        "director", "admin", "systems", "infrastructure", "industry", "sector", "professionals", "worker", "workers",
        "help", "consultant", "consultants", "job", "jobs", "office", "guy",
    }),
}
# fmt: on
"""Words after which an initialism that is also an English word ("US", "IT") is the initialism: "US dollars", "the
IT department". A determiner before it ("the US", "an MA in history") is evidence too."""


def _initialism_evidence(match: re.Match[str], token: str) -> bool:
    """Whether the text shows that a capital token that is also an English word ("US", "IT", "PA") is an initialism
    (precision before recall, 2026-11-20): a determiner before it, a hyphen after it ("US-based"), or, for some, a
    word after it. Otherwise "call US", "Who is IT", "PA, can you" stay as written."""
    text = match.string
    words = [w.lower() for w in previous_words(text, match.start(), 2)]
    before = words[-1] if words else ""
    contraction = before.replace("\u2019", "'") in {
        "it's", "let's", "that's", "he's", "she's", "what's", "there's", "here's", "who's", "where's", "how's",
        "when's", "why's", "everyone's", "nobody's", "somebody's", "someone's", "everybody's",
    }  # fmt: skip
    if before.endswith(("'s", "\u2019s")) and not contraction and token not in {"US", "IT"}:
        return True  # "the burglar's MO"; "It's ON SALE", "Let's GO" are not possessives
    if before in _DETERMINERS or (token == "US" and len(words) == 2 and words[0] == "the" and words[1].islower()):
        return True  # "the US", "the continental US", "an MA"
    if token in {"AM", "PM"} and (before[:1].isdecimal() or before in _NUMBER_WORDS):
        return True  # "1500 AM", "seven PM"
    if text[match.end() : match.end() + 1] == "-" and text[match.end() + 1 : match.end() + 2].isalpha():
        return True
    return next_word(text, match.end()).lower() in _EVIDENCE_AFTER.get(token, frozenset())


# fmt: off
_PREPOSITIONS = frozenset({
    "to", "for", "with", "from", "of", "at", "by", "about", "among", "behind", "before", "after", "against", "like",
    "near", "without", "toward", "towards", "around", "upon", "into", "onto", "over", "under", "beside", "between",
    "beyond", "past", "unto", "via", "than", "on", "in", "up",
})
_OBJECT_VERBS = frozenset({
    "call", "calls", "called", "calling", "join", "joins", "joined", "help", "helps", "helped", "tell", "tells",
    "told", "give", "gives", "gave", "let", "lets", "contact", "contacts", "email", "emails", "e-mail", "text", "texts",
    "visit", "visits", "ask", "asks", "asked", "show", "shows", "showed", "send", "sends", "sent", "follow", "follows",
    "trust", "trusts", "find", "finds", "found", "see", "sees", "saw", "meet", "meets", "met", "thank", "thanks", "pay",
    "pays", "paid", "hear", "hears", "heard", "ring", "message", "write", "reach", "support", "choose", "choosing",
    "chose", "pick", "picks", "love", "loves", "loved", "like", "likes", "liked", "leave", "bring", "take", "keep",
    "get", "make", "made", "watch", "try", "need", "needs", "want", "wants", "believe", "remind", "teach", "inform",
    "notify", "allow", "invite", "invites", "save", "serve", "guide", "protect", "hire", "rate", "review", "tag",
    "mention", "phone", "fax", "mail", "do", "does", "did", "done", "doing", "fix", "got", "nail", "own", "use",
    "have", "has", "had", "hate", "say", "said", "mean", "buy", "bought", "wear", "feel", "felt", "put", "beat",
    "forget", "remember", "miss", "missed", "lose", "win", "won", "earn", "deserve", "push", "pull", "carry", "drop",
    "skip", "stop", "start", "finish", "check", "grab", "open", "close", "sell", "sold", "share", "post", "read",
    "rock", "rocked", "rocks", "nailed", "fixed", "beats", "beating", "wears", "wearing", "wanted", "needed",
    "including", "includes", "include", "considered",
})
"""Verbs before an object pronoun ("call US", "do IT"): with prepositions, the slots where a pronoun in capitals is
emphasis rather than an initialism (2026-11-20)."""
_CONTACT_VERBS = frozenset({
    "call", "calls", "called", "calling", "contact", "contacts", "email", "emails", "e-mail", "ask", "asks", "asked",
    "tell", "tells", "told", "notify", "inform", "page", "ping", "message", "text", "texts", "ring", "phone", "reach",
    "alert", "cc", "loop", "involve", "involves", "escalate", "see", "visit", "thank", "thanks",
})
"""Verbs whose object is a department ("Contact IT", "ask IT"): there "IT" is the initialism, "US" still a pronoun."""
_AUXILIARIES = frozenset({
    "is", "was", "are", "were", "am", "be", "been", "being", "will", "would", "can", "could", "shall", "should", "may",
    "might", "must", "does", "did", "do", "has", "have", "had", "isn't", "wasn't", "won't", "can't", "doesn't",
})
_IT_AGENT = frozenset({
    "know", "knows", "knew", "aware", "involved", "informed", "approve", "approves", "approved", "handle", "handles",
    "handled", "fix", "fixes", "fixed", "install", "installs", "installed", "check", "checks", "checked", "look",
    "looks", "looked", "review", "reviews", "reviewed", "reset", "resets", "configure", "configures", "configured",
    "update", "updates", "updated", "upgrade", "upgrades", "upgraded", "manage", "manages", "managed", "decide",
    "decides", "decided", "say", "says", "said", "tell", "tells", "told", "recommend", "recommends", "recommended",
    "ask", "asks", "asked", "confirm", "confirms", "confirmed", "agree", "agrees", "agreed", "refuse", "refuses",
    "refused", "warn", "warns", "warned", "announce", "announces", "announced", "reply", "replies", "replied",
    "respond", "responds", "responded", "notify", "notifies", "notified", "investigate", "investigates",
    "investigated", "email", "emails", "emailed", "call", "calls", "called", "help", "helps", "helped", "send",
    "sends", "sent", "monitor", "monitors", "monitored", "patch", "patches", "patched", "replace", "replaces",
    "replaced", "wipe", "wipes", "wiped", "block", "blocks", "blocked", "sort", "sorts", "sorted", "deal", "deals",
    "dealt", "suggest", "suggests", "suggested", "provide", "provides", "provided", "issue", "issued", "escalate",
    "escalated", "support", "supports", "supported", "plan", "plans", "planned", "promise", "promised", "insist",
    "insisted", "staff", "set",
})
_IT_PREDICATES = frozenset({
    "be", "been", "ready", "worth", "true", "possible", "safe", "okay", "ok", "done", "over", "open", "closed",
    "broken", "fine", "enough", "legal", "real", "free", "normal", "necessary", "required", "allowed", "better",
    "worse", "wrong", "right", "simple", "short", "clean", "quick", "easy", "hard", "fun", "light", "clear", "quiet",
    "still", "even", "matter", "count", "hurt", "last", "fit", "seem", "sound", "feel", "cost", "hold", "wait",
    "rain", "snow", "work", "happen", "mean", "end", "stay", "belong", "exist", "break", "fail", "crash", "load",
    "come", "alone", "go", "stick", "slide", "ride", "rest", "pass", "official", "final", "worthwhile",
})
"""After "Is", "Does", "Get", "Make" and the like, a word that starts the pronoun's predicate ("Is IT ready?", "Get IT
done", "Make IT count"); the words of `_IT_AGENT` show the department instead ("Does IT know?", "Let IT know")."""
_TEAM_PREDICATES = frozenset({"ready", "available", "aware", "busy", "around", "here", "back", "prepared", "able",
                              "onboard", "involved", "informed", "reachable", "online", "staffed"})  # fmt: skip
"""After "is", a state a team is in: "Is IT ready for the launch?" is the department (the coordinator's ruling, fifth
round); a state of a thing ("Is IT true?", "Is IT over?") is the pronoun, as written."""
_MODALS = frozenset({"will", "would", "can", "could", "should", "may", "might", "must", "shall", "won't", "can't"})
_WITH_IT_VERBS = frozenset({"go", "goes", "went", "run", "ran", "roll", "live", "lived", "done", "away", "along", "on",
                            "come", "comes", "came", "stick", "stuck", "deal", "dealt"})  # fmt: skip
"""Verbs whose "with IT" or "from IT" is the shouted pronoun ("go with IT", "run with IT", "away from IT")."""
_OBJECT_START = frozenset({"the", "a", "an", "my", "your", "our", "their", "his", "her", "its", "this", "that",
                           "these", "those", "it", "them", "me", "us", "him", "all", "every", "each", "any", "some"})
_IRREGULAR_PARTICIPLES = frozenset({"set", "sent", "told", "said", "known", "dealt", "done", "shown", "made", "built"})
_BE_BEFORE = frozenset({"is", "was", "are", "were", "be", "been", "being", "isn't", "wasn't", "aren't", "weren't"})
_CAUSE_BEFORE = frozenset({"get", "gets", "got", "getting", "have", "has", "had", "having", "want", "wants", "wanted",
                           "need", "needs", "needed", "keep", "keeps", "kept", "leave", "leaves", "left", "see", "saw",
                           "make", "makes", "made", "let", "lets"})  # fmt: skip
_NOT_A_NOUN = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "some", "any", "my", "your", "our", "their", "his", "her",
    "its", "and", "or", "but", "so", "if", "when", "while", "because", "as", "until", "though", "although", "unless",
    "whether", "you", "me", "him", "them", "we", "i", "they", "he", "she", "it", "us", "today", "now", "tomorrow",
    "tonight", "soon", "later", "again", "back", "here", "there", "first", "too", "also", "anytime", "directly",
    "please", "right", "instead", "know", "out", "down", "off", "all", "both", "alone", "together", "more", "only",
    "just", "anything", "something", "everything", "nothing", "what", "how", "why", "where", "who", "which", "very",
    "really", "ever", "never", "always", "sometimes", "yourself", "yourselves", "ourselves", "itself", "once", "twice",
    "yet", "already", "anyway", "online", "anymore", "forever", "everywhere", "is", "was", "are", "will", "can",
    "would", "should", "could", "has", "had", "have", "does", "did", "means", "matters", "works", "seems", "feels",
    "looks", "sounds", "happened", "happens", "takes", "gets", "whenever", "wherever", "whatever", "anywhere",
    "everyone", "everybody", "anyone", "somebody", "someone", "every", "each", "no", "not",
    "going", "gonna",
}) | _PREPOSITIONS
"""Words that cannot start the noun phrase an initialism would lead ("call US today", "up to US now")."""
_GO_VERBS = frozenset({"go", "goes", "went", "going", "think", "thinking", "talk", "talking", "worry", "forget",
                       "care", "fight", "pray", "wait", "ask", "look", "looking", "work", "working"})  # fmt: skip
_CAUSATIVES = frozenset({"let", "lets", "help", "helps", "make", "makes", "watch", "have", "hear", "see"})
_BASE_VERBS = frozenset({
    "know", "help", "see", "do", "be", "get", "go", "find", "show", "take", "keep", "hear", "guide", "handle",
    "assist", "fix", "plan", "explain", "answer", "serve", "make", "celebrate", "welcome", "build", "grow", "win",
    "prepare", "decide", "choose", "pick", "try", "work", "focus", "learn", "improve", "bring", "share", "reach",
    "deliver", "move", "start", "finish", "succeed", "thrive",
})
_QUANTIFIERS = frozenset({"all", "most", "some", "many", "both", "each", "none", "one", "two", "three", "few",
                          "several", "any", "either", "neither", "half", "rest", "everyone"})
_SUBJECTS = frozenset({"i", "you", "we", "they", "he", "she"})
_CLAUSE = re.compile(r"[^,;:.!?()\[\]\n\u2014\u2013\"]+")
# fmt: on


def _ordinary_capitals_beside(match: re.Match[str]) -> bool:
    """Whether the clause of a capital token holds another capital token that is an ordinary word and no initialism
    ("Call US NOW", "Help US help YOU"): the capitals are emphasis (2026-11-20)."""
    text = match.string
    floor, ceiling = max(0, match.start() - 80), min(len(text), match.end() + 80)  # a clause's words nearby: linear
    lo = max(text.rfind(c, floor, match.start()) for c in ',;:.!?()[]\n\u2014\u2013"') + 1 or floor
    lo = max(lo, floor)
    ends = [i for i in (text.find(c, match.end(), ceiling) for c in ',;:.!?()[]\n\u2014\u2013"') if i >= 0]
    hi = min(ends) if ends else ceiling
    for other in re.finditer(r"(?<![\w&'\u2019])[A-Z]{2,}(?![\w&])", text[lo:hi]):
        if lo + other.start() == match.start():
            continue
        word = other[0]
        entry = lexicon().acronym(word)
        if is_word(word) and (entry is None or entry.say == "word") and word not in _STATE_CODES:
            return True
    return False


def _pronoun_slot(match: re.Match[str], token: str) -> bool:
    """Whether "US" or "IT" stands where a pronoun stands: the object of a verb or a preposition with no noun after it
    ("call US today", "up to US", "Just do IT", "Who is IT going to be"); "US officials", "Contact IT", "help US
    farmers" are the initialisms (2026-11-20)."""
    text = match.string
    words = [w.lower() for w in previous_words(text, match.start(), 2)]
    before = words[-1] if words else ""
    after = next_word(text, match.end())
    after_low = after.lower()
    ends = after == ""
    adverb = after_low.endswith("ly") and len(after_low) > 4 and after_low not in {"only", "early", "family", "daily"}
    aux = before in _AUXILIARIES or before.endswith(("'re", "\u2019re", "'s", "\u2019s"))
    if token == "US":
        if before == "of" and len(words) == 2 and words[0] in _QUANTIFIERS:
            return True  # "most of US", "all of US"
        if aux and (ends or after_low in _NOT_A_NOUN):
            return True  # "it's US who keep it safe", "the winner is US"
        if before not in _OBJECT_VERBS and before not in _PREPOSITIONS:
            return False
    else:  # "IT"
        participle = (after_low.endswith("ed") and len(after_low) > 3) or after_low in _IRREGULAR_PARTICIPLES
        at_after = match.end() + text[match.end() :].find(after) + len(after)
        object_next = next_word(text, at_after).lower() if after else ""
        perfect = before in {"has", "have", "had", "hasn't", "haven't", "hadn't"} and object_next in _OBJECT_START
        passive = (
            participle
            and not perfect
            and (before in _BE_BEFORE or before.endswith(("'s", "\u2019s")) or before in _CAUSE_BEFORE)
            and after_low not in {"involved", "informed"}
        )  # "Is IT fixed?", "Get IT approved": the pronoun's passive; "Has IT fixed the printer?": the department
        if after_low in _IT_AGENT and not passive:
            return False  # "Let IT know", "Does IT know", "IT approved the budget": the department (2026-11-20)
        if before in _BE_BEFORE and after_low in _TEAM_PREDICATES:
            return False  # "Is IT ready for the launch?", "Is IT aware?": a team's state, the department (fifth round)
        if after_low in _MODALS and object_next in _IT_AGENT:
            return False  # "IT will reset your password", "IT can help": the department as a subject (fifth round)
        if before in {"from", "with"}:
            # "go with IT", "Run with IT!": the shouted pronoun; "an email from IT", "Check with IT first": the
            # department (fifth round)
            return len(words) == 2 and words[0] in _WITH_IT_VERBS and (ends or after_low in _NOT_A_NOUN)
        if after_low in _IT_PREDICATES and (aux or before in _OBJECT_VERBS or before in _CAUSE_BEFORE):
            return True  # "Is IT ready?", "Get IT done", "Make IT count": the pronoun (the builder's misses)
        verb_before = len(words) == 2 and words[0] in _OBJECT_VERBS | _GO_VERBS
        if before in _PREPOSITIONS and verb_before and (ends or after_low in _NOT_A_NOUN or adverb):
            return True  # "go for IT", "think about IT"; "a career in IT" is the initialism
        finite = (after_low.endswith("ed") and len(after_low) > 3) or after_low in {
            "happens",
            "matters",
            "works",
            "means",
        }
        if finite and before not in _DETERMINERS and not before.endswith(("'s", "\u2019s")):
            return True  # "Then IT happened": the pronoun as a subject, in capitals for emphasis (2026-11-20)
        if aux and (ends or after_low.endswith("ing") or after_low in _NOT_A_NOUN):
            return True  # "Who is IT going to be", "You're IT!"
        if not words and after_low in {"is", "was", "will", "would", "can", "could", "does", "did", "has", "had",
                                       "works", "worked", "seems", "matters", "means", "feels", "looks", "sounds",
                                       "happened", "happens", "takes", "gets", "isn't", "wasn't"}:  # fmt: skip
            return True  # "IT is what it is"
        if before not in _OBJECT_VERBS or before in _CONTACT_VERBS:
            return False
    if ends:
        return True
    if after_low in {"and", "or"}:
        following = next_word(text, match.end() + text[match.end() :].lower().find(after_low) + len(after_low))
        return not following[:1].isupper()  # "US and EU officials" is the initialism, "call US and ask" not
    if after_low in _NOT_A_NOUN or adverb:
        return True  # "call US today", "Wear IT proudly"
    return before in _CAUSATIVES and after_low in _BASE_VERBS  # "Let US help", "help US grow"


def _emphasis(match: re.Match[str], token: str) -> bool:
    """Whether a known initialism that is also an English word ("US", "IT", "AM", "BET") shows the word's reading
    instead (2026-11-20, the coordinator: decide by the likely reading; capitals inside an ordinary-case sentence are
    the initialism unless the text shows emphasis or a pronoun slot): another ordinary word in capitals beside it, a
    pronoun's slot, or a subject pronoun before it ("I AM", "I BET")."""
    if _ordinary_capitals_beside(match):
        return True
    before = previous_word(match.string, match.start()).lower()
    if before in _SUBJECTS or (token == "AM" and next_word(match.string, match.end()) == "I"):
        return True  # "I AM so tired", "What AM I doing", "I BET you"
    if token in {"US", "IT"}:
        return _pronoun_slot(match, token)
    return False


_VOCATIVE = frozenset({"PA", "MA"})
"""Family words written in capitals that address someone at a sentence's start ("PA, can you pass the salt?")."""
_EMPHASIS_WORDS = frozenset({
    "IN", "ON", "OR", "ME", "HI", "OH", "OK", "DO", "GO", "NO", "SO", "UP", "US", "IT", "AM", "AS", "AT", "BE", "BY",
    "HE", "IF", "IS", "MY", "OF", "TO", "WE", "AN", "AH", "EH", "HA", "OW", "OX", "YO", "YE", "MO",
})  # fmt: skip
"""Two-letter words a writer puts in capitals for emphasis ("count me IN", "ME too", "MO money"); other two-letter
capital tokens that are state codes or initialisms ("PA residents", "CO is", "LA traffic") are spelled, never read as
a word (2026-11-20)."""


_WORD_LIKE_STATES = frozenset({"MO", "LA", "AL", "CO", "DE", "ID"})
"""State codes that are also words or names in capitals ("MO money", "LA traffic"): left as written where no address
shows them; the others ("TX", "NJ") are spelled, as before."""
_AIRPORT_WORDS = re.compile(
    r"(?i)\b(?:flights?|flying|fly|flew|airports?|airlines?|airfare|terminal|gate|boarding|"
    r"layover|nonstop|departs?|departing|arrives?|arriving|landed|landing|codes?)\b"
)
_STATE_CODES = frozenset({
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME",
    "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA",
    "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC",
})  # fmt: skip
_DEFINED = re.compile(r"((?:[A-Za-z][\w'-]*\s+){2,8})\([\"\u201c]?([A-Z]{2,8})[\"\u201d]?\)")


_CAPS_RUN = re.compile(r"(?:\b[A-Z]{2,}\b[ \t]+){2,}\b[A-Z]{2,}\b")


def _in_caps_run(match: re.Match[str]) -> bool:
    """Whether a capital token is one of three or more capital words in a row ("NO LIFEGUARD ON DUTY"): a shouted
    phrase inside a sentence, left as written but for initialisms that are no word."""
    window = match.string[max(0, match.start() - 40) : match.end() + 40]
    offset = max(0, match.start() - 40)
    return any(m.start() + offset <= match.start() < m.end() + offset for m in _CAPS_RUN.finditer(window)) and is_word(
        match[1]
    )


def _defined_initialisms(text: str) -> frozenset[str]:
    """Initialisms the text defines: "Treasury International Capital (TIC)" makes "TIC" letters wherever it stands,
    though "tic" is a word (the initials of the words before the brackets end with it)."""
    if "(" not in text:
        return frozenset()
    out = set()
    for m in _DEFINED.finditer(text):
        words = m[1].split()
        capitals = "".join(w[0] for w in words if w[0].isupper())
        every = "".join(w[0] for w in words).upper()
        if capitals.endswith(m[2]) or every.endswith(m[2]):
            out.add(m[2])
    return frozenset(out)


_CAPS_WORD_ANY = re.compile(r"\b[A-Z]{2,}\b")


def is_shouting(sentence: str) -> bool:
    """Whether a sentence is written in capitals (three or more capitalised words and mostly capital letters)."""
    letters = [c for c in sentence if c.isalpha()]
    caps_words = re.findall(r"\b[A-Z]{2,}\b", sentence)
    return len(caps_words) >= 3 and sum(c.isupper() for c in letters) >= 0.6 * max(len(letters), 1)


def _shouting_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _SENTENCE.finditer(text) if is_shouting(m[0])]


def _letters_reading(letters: str, suffix: str) -> str:
    reading = spell_letters(letters)
    return reading + ("'s" if suffix else "")


# fmt: off
_ONSETS = frozenset({
    "BL", "BR", "CH", "CL", "CR", "DR", "FL", "FR", "GL", "GR", "KN", "PH", "PL", "PR", "QU", "SC", "SH", "SK", "SL",
    "SM", "SN", "SP", "ST", "SW", "TH", "TR", "TW", "WH", "WR", "SCR", "SPL", "SPR", "STR", "THR", "SHR", "SCH", "SQU",
    "SPH", "CHR", "PHR", "SKR", "GN", "PS",
})
# fmt: on
_TRIPLE = rx(r"([^AEIOUY])\1\1")


def _pronounceable(token: str) -> bool:
    """Whether an unknown capital token of four or more letters can be said as a word ("NASA", "FEMA", "UNESCO"): it
    starts with one consonant or an English onset, or with a vowel and has another one, and has no letter three times
    in a row ("FCIC", "MSFIDM", "ISBN", "OBBBA" are spelled; 2026-11-20)."""
    lead = re.match(r"[^AEIOUY]*", token)
    onset = lead[0] if lead else ""
    if len(onset) > 1 and onset not in _ONSETS:
        return False
    if not onset and len(re.findall(r"[AEIOUY]", token)) < 2:
        return False  # "ISBN", "ESPN"; "HELP", "BART" are words
    return not _TRIPLE.search(token)  # "OBBBA"; inner clusters are left alone ("BIRTHDAY", "STRENGTH")


def acronyms(text: str) -> str:
    """Initialisms are spelled ("FBI" -> "F B I", "U.S." -> "U S"), acronyms said as words stay ("NASA"), by the
    lexicon; an unknown capital token is spelled when it has no vowel or at most three letters, unless it is a
    common word written in capitals for emphasis. Sentences written in capitals are left alone."""
    shouting = _shouting_spans(text)
    letters = [c for c in text if c.isalpha()]
    if letters and not any(c.islower() for c in letters) and len(_CAPS_WORD_ANY.findall(text)) >= 2:
        shouting = [(0, len(text))]  # "US? NEVER.", "WE? NO!": all of it shouted (2026-11-20, the examination)

    def in_shouting(position: int) -> bool:
        return any(start <= position < end for start, end in shouting)

    def dotted(match: re.Match[str]) -> str:
        letters = match[1].replace(".", "")
        reading = spell_letters(letters)
        strong = letters.lower() in {"am", "pm"}
        return reading + ("." if ends_sentence(match.string, match.end(), strong=strong) else "")

    defined = _defined_initialisms(text)

    def caps(match: re.Match[str]) -> str:
        token, suffix = match[1], match[2] or ""
        if in_shouting(match.start()) or _in_caps_run(match):
            return match[0]
        if suffix[-1:] == "S":
            said = lexicon().acronym(token)
            if is_word(token) or (said is not None and said.say == "word"):
                return match[0]  # "IT'S", "WHO'S", "LET'S": a contraction in capitals
            suffix = suffix[0] + "s"  # "The NFL'S new rule", "CEO'S pay": a possessive (the third review)
        if _ALONE.fullmatch(match.string) and is_word(token) and token != "OK":
            return match[0]  # "US", "IT?", "AM.": a text that is one capital word is read as written (2026-11-20)
        after = match.string[match.end() : match.end() + 2]
        if not suffix and after[:1] in "'\u2019" and after[1:2].isalpha() and token != "OK":
            return match[0]  # "WON'T", "IT'S", "DON'T": a contraction in capitals (2026-11-20, the examination)
        if token in defined:
            return _letters_reading(token, suffix)
        entry = lexicon().acronym(token)
        word = is_word(token + suffix) or is_word(token)
        if entry is not None:
            if entry.after:
                before = previous_word(match.string, match.start()).lower()
                after = next_word(match.string, match.end())
                clause_start = not before and match.string[max(0, match.start() - 2) : match.start()].strip() in {
                    "",
                    ".",
                    "!",
                    "?",
                }
                if before not in entry.after and not (
                    token == "OR" and clause_start and after.islower() and after not in _NOT_A_NOUN
                ):
                    return match[0]  # "cash OR card"; "OR nurses work long shifts" is the operating room
            if entry.say == "letters":
                if entry.after and len(token) >= 3 and re.match(r"-[A-Z]", match.string[match.end() :]):
                    return match[0]  # "the ADD-Vantage vials": a brand's name, not the initialism
                if word and _emphasis(match, token):
                    return match[0]  # "call US", "Who is IT", "I AM": the word, in capitals for emphasis
                return _letters_reading(token, suffix)
            if entry.say == "word":
                return match[0]
            reading = entry.say + suffix  # "OK" -> "okay" (after a city it was read as the state, `places`)
            head = match.string[: match.start()].rstrip(" \t\"'\u201c\u2018(")
            if not head or head[-1] in ".!?\n":
                reading = reading[:1].upper() + reading[1:]  # "OK, let's start" -> "Okay, let's start"
            return reading
        if (
            len(token) == 3
            and _AIRPORT_WORDS.search(match.string[max(0, match.start() - 120) : match.end() + 60])
            and (
                previous_word(match.string, match.start()).lower()
                in {"from", "to", "via", "into", "at", "is", "and", "or"}
            )
        ):
            return _letters_reading(
                token, suffix
            )  # "to LAX", "from SEA": an airport's code where flights are spoken of
        if word or token in _WORD_LIKE_STATES:
            # "SALE", "TAPE", "GHOST": an English word in capitals stays as written; a two-letter one is spelled after
            # a determiner ("the PA") or when it is no word a writer would stress ("PA residents", "CO is the symbol"),
            # but not when it addresses someone ("PA, can you")
            if len(token) == 2 and _initialism_evidence(match, token):
                return _letters_reading(token, suffix)
            if len(token) == 2 and token not in _EMPHASIS_WORDS and not suffix:
                at_head = not previous_word(match.string, match.start())
                vocative = token in _VOCATIVE and (
                    (at_head and match.string[match.end() : match.end() + 1] == ",")
                    or (
                        match.string[max(0, match.start() - 2) : match.start()] == ", "
                        and re.match(r"[.!?]*\s*$", match.string[match.end() : match.end() + 3]) is not None
                    )
                )  # "PA, can you", "Thanks, MA."
                if not vocative and not _ordinary_capitals_beside(match):
                    return _letters_reading(token, suffix)
            return match[0]
        if not (set(token) & _VOWELS) or len(token) <= 3 or not _pronounceable(token):
            return _letters_reading(token, suffix)
        return match[0]

    text = _WIFI.sub("Wi-Fi", text)
    text = _DOTTED.sub(dotted, text)
    text = _AMPERSAND_LETTERS.sub(lambda m: f"{spell_letters(m[1])} and {spell_letters(m[2])}{m[3] or ''}", text)
    return _CAPS.sub(caps, text)


# --- symbols ---------------------------------------------------------------------------------------------------------

_SYMBOL_WORDS: tuple[tuple[Rule, str], ...] = tuple(
    (rx(pattern), replacement)
    for pattern, replacement in (
        (r"[ \t]{0,8}[\u2122\u00ae]", ""),  # trade mark and registered signs are not read (bounded: linear)
        (r"\u00a9\s?", "copyright "),
        (r"(?<=[A-Z])&(?=[A-Z])", " and "),
        (r"\s?&\s?", " and "),
        (r"(?<=\s)@(?=\s)", "at"),
        (r"\s?\u00b1\s?", " plus or minus "),
        (r"(?<![\w+])\+/[-\u2212]\s?", "plus or minus "),  # "+/- 3 points" (2026-11-20)
        (r"\s?\u2248\s?", " approximately "),
        (
            r"~\s?(?=\d|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
            r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|a hundred|"
            r"half)\b)",
            "about ",
        ),  # before a number only (2026-11-20)
        (r"(?<=[\w)])\s?\u2260\s?(?=[\w(])", " is not equal to "),
        (r"(?<=\b[A-Za-z\d])\s?\u2264\s?|(?<=\))\s?\u2264\s?", " is less than or equal to "),
        (r"(?<=\b[A-Za-z\d])\s?\u2265\s?|(?<=\))\s?\u2265\s?", " is greater than or equal to "),
        # in prose ("patients \u226512 years"): no "is"
        (r"\s?\u2264\s?", " less than or equal to "),
        (r"\s?\u2265\s?", " greater than or equal to "),
        (r"\s?\u2260\s?", " not equal to "),
        (r"\u221e", "infinity"),
        (r"\u03c0", "pi"),
        (r"\u221a\s?", "the square root of "),
        (r"(?<=\w)\+\+(?!\w)", " plus plus"),  # "f++"
        (r"(?<=\w)\+(?=\w)", " plus "),
        (r"(?<=\w)\+(?!\w)", " plus"),
        (r"(?<!\w)\+(?=\w)", "plus "),
        (r"[ \t]\+[ \t]", " plus "),  # never across a line: "battery's +\n3. Black" (the sixth round)
        (r"[ \t]\+(?=[ \t]*(?:\n|$))", " plus"),
        (r"\s=\s", " equals "),
        (r"\u00a7\s?", "section "),
        (r"\u00b0", " degrees"),
        (r"(?<!\w)%|\s%", " percent"),
        # a "#" with no number or tag after it is the phone key: "press #" (2026-11-20); after a letter it is a sharp
        # ("C#", "F#", in the lexicon's phrases) and at a line's start a Markdown heading (`markup`), so neither here
        (r"(?<=(?<![\w#])[A-G])[#\u266f](?![\w#])", " sharp"),  # a note: "G# minor" (C# and F# are phrases)
        (r"(?<=(?<![\w#])[A-G])\u266d(?!\w)", " flat"),
        (r"(?<![\w#])#(?=\s?:\s?\w)", "number"),  # "under #: 0970-0486"
        (r"(?<![\w#])#(?=\s(?:of|in)\b)", "number"),  # "Total # of guests" (2026-11-20)
        (r"(?<=[^\w#\n])#(?![\w#])", "pound"),
        # a currency sign or "@" with no number left beside it ("a $ sign", "me@ the desk"): its name
        (r"(?<![\w$])\$(?![\w$<{\[])", "dollar"),  # not a placeholder: "$<amount>", "${price}"
        (r"(?<![\w\u20ac])\u20ac(?![\w\u20ac])", "euro"),
        (r"(?<![\w\u00a3])\u00a3(?![\w\u00a3])", "pound"),
        (r"(?<![\w\u00a5])\u00a5(?![\w\u00a5])", "yen"),
        (r"\s?@\s?", " at "),
    )
)


_SLASHED_WORDS = rx(r"(?<![\w/.:@#-])([a-z]{2,})/([a-z]{2,})(?![\w/:@-]|\.\w)")
"""Two words joined by a slash, "his/her", "yes/no", "and/or": "his or her" (2026-11-20, left as written)."""
# fmt: off
_ALTERNATIVES = frozenset({
    "and/or", "he/she", "she/he", "him/her", "his/her", "his/hers", "s/he", "yes/no", "either/or", "pickup/delivery",
    "delivery/pickup", "call/text", "text/call",
})
# fmt: on
"""The only pairs of words a slash is read "or" between ("his/her", "yes/no"; "and/or": "and or"), a closed list
(the fourth review, 2026-11-20: a slash in a compound modifier means "and" or "to": "win/loss record", "male/female
ratio", "rain/snow mix", "before/after photos"); any other pair stays as written."""


def _slashed_words(match: re.Match[str]) -> str:
    a, b = match[1], match[2]
    if f"{a}/{b}".lower() not in _ALTERNATIVES or "pronoun" in match.string.lower():
        return match[0]
    return f"{a} {b}" if a == "and" else f"{a} or {b}"


def symbols(text: str) -> str:
    """Symbols left after the other rules: "&" -> "and", "~" -> "about", "±" -> "plus or minus", "™" dropped."""
    text = _SLASHED_WORDS.sub(_slashed_words, text)
    for pattern, replacement in _SYMBOL_WORDS:
        text = pattern.sub(replacement, text)
    return text
