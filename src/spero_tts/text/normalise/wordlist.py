"""English words, for the precision rule (docs/normaliser.md §2, 2026-11-20): a capital token that is an English word
("SALE", "TAPE", "GHOST", "US") is left as written unless the text shows it is an initialism.

The words of three to nine letters are the lower-case entries of Webster's Second International Dictionary as the
BSD `web2` list ships it (public domain: its README says the 1934 copyright has lapsed), in
spero_tts/data/english-words.txt.gz. The list is generous by design (it holds rare words), since a word wrongly taken
for one only leaves a token as written. Two-letter words are listed here: `web2` holds many two-letter tokens that
are not words in use.
"""

from __future__ import annotations

import gzip
from functools import cache
from pathlib import Path

__all__ = ["WORDS_PATH", "is_word"]

# Compute repo root directly without importing `spero.settings` (`pydantic_settings`) so the normaliser works inside
# every isolated model worker environment (e.g. `the Python environment`).
WORDS_PATH = Path(__file__).resolve().parents[2] / "data" / "english-words.txt.gz"

# fmt: off
_TWO_LETTERS = frozenset({
    "ah", "am", "an", "as", "at", "aw", "be", "by", "do", "eh", "go", "ha", "he", "hi", "ho", "if", "in", "is", "it",
    "ma", "me", "my", "no", "of", "oh", "ok", "on", "or", "ow", "ox", "pa", "so", "to", "uh", "um", "up", "us", "we",
    "ya", "ye", "yo",
})
# fmt: on
"""Two-letter English words a writer may put in capitals ("call US", "Who is IT", "PA, can you")."""
# fmt: off
_MODERN = frozenset({
    "max", "min", "vlog", "blog", "blogs", "email", "emails", "online", "okay", "wifi", "app", "apps", "emoji",
    "selfie", "scuba", "schmooze", "argh", "ugh", "meh", "xray", "meme", "podcast", "website", "internet", "laptop",
    "login", "logout", "username", "password", "hashtag", "smartphone", "texting", "google", "zoom", "spam", "nope",
    "yeah", "yep", "wow", "omg", "lol", "yay", "hooray", "gonna", "wanna", "gotta", "kinda", "sorta", "pizza", "taco",
    "tacos", "sushi", "ramen", "latte", "vegan", "keto", "detox", "cardio", "combo", "promo", "promos", "demo", "demos",
    "info", "intro", "outro", "photo", "photos", "video", "videos", "radio", "stereo", "audio", "disco", "turbo",
    "robo", "nano", "mega", "giga", "ultra", "super", "mini", "maxi", "midi", "solo", "duo", "trio", "pro", "pros",
})
# fmt: on
"""Words in use that `web2` (1934) lacks."""
_SUFFIXES = (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e"), ("er", ""),
             ("ers", ""), ("ly", ""))  # fmt: skip


@cache
def _words() -> frozenset[str]:
    text = gzip.decompress(WORDS_PATH.read_bytes()).decode()
    return frozenset(line for line in text.splitlines() if line and not line.startswith("#"))


_THREE_TEXT = (
    "the and for are but not you all any can had her was one our out day get has him his how man new now old see two "
    "way who boy did its let put say she too use dad mom big end far few got run set sit sun top try why yes yet ago "
    "air ask bad bag bed bit box buy car cat cup cut dog dry eat egg eye fat fit fix fly fun god guy gun hat hit hot "
    "ice ill job key kid law lay leg lie lot low map mix net nor oil own pay pen pet pie pop pot raw red rid row sad "
    "sea sex shy six sky son tax tea ten tie tin tip toe toy war wet win won add age aid aim arm art bar bat bay bee "
    "bet bid bow bus cab cap cow cry den dig dip dot due dug ear elf fan fed fee fig fin fog fox fur gap gas gel gem "
    "gum gym ham hen hey hid hip hog hop hug hum ink inn jam jar jaw jet joy keg kit lab lap led lid lip log mad mat "
    "men met mud mug nap nod nut oak odd opt owe owl pad pal pan pat paw peg pig pin pit ply pub pun pup rag ram ran "
    "rap rat ray rib rim rip rob rod rot rub rug rum sat saw sew sin sip sir sly sob sow spa spy sub sum tab tag tan "
    "tap tar tow tub tug van vet via vow wag wax web wig wit woe wok yak yam yap zip zoo ape apt ash ate awe axe bin "
    "bog bud bug bum cod cog con cot cub cue dam dew doe dub dud dye eel ego elk emu era eve ewe fad fax fen fry gag "
    "gal gin gnu goo gut hem hue hut imp ion ivy jab jag jig jog jot jug kin lad lag lax lit lob lug mob mop nab nag "
    "nib nil nip nun oar oat ode off ohm orb ore pea pew pod pry pus rev rig roe rue rye sag sap sax sod sty sue tad "
    "tee tic ton tot tux urn vat vex vie wad wan wed wee woo yaw yen yew yip yon yuk zap zen zig ups bye hmm huh yay "
    "aha boo ugh wow yum yep nah meh omg lol max min sec mph est etc tbd "
)
_THREE_LETTERS = frozenset(_THREE_TEXT.split()) | {"div", "ace", "arc"}
"""Three-letter English words in common use. A three-letter token outside them ("BIS", "FRA", "TIG") is not taken
for a word, though `web2` holds them: rare words of three letters collide with initialisms (2026-11-20)."""


def is_word(token: str) -> bool:
    """Whether `token`, in any case, is an English word or an inflection of one ("ARMS", "SAVED")."""
    word = token.lower()
    if len(word) <= 2:
        return word in _TWO_LETTERS
    if len(word) == 3:
        return word in _THREE_LETTERS
    words = _words()
    if word in words or word in _MODERN:
        return True
    for suffix, stem_end in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and word[: -len(suffix)] + stem_end in words:
            return True
    return False
