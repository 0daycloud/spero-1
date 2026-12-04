"""Credentials after a person's name and states after a city (2026-11-20, the second review).

"Jane Smith, MD, will see you" -> "Jane Smith, M D, will see you"; "Huntsville, AL" -> "Huntsville, Alabama";
"Boise, ID 83702" -> "Boise, Idaho eight three seven oh two"; "Tulsa, OK" -> "Tulsa, Oklahoma". A state's code and a
credential can be the same letters ("MD", "PA", "MA", "MS"): a credential when the words before the comma are a
person's name (a given name and a surname, a title, a middle initial, or more credentials after it), a state when they
are a place (one word, a place word such as "City" or "Springs", a locative word before it, or a ZIP after it), and
spelled where it cannot be told, never read as a word. A word before the comma that opens a sentence ("However, CA
law", "Thanks, OK") is no city: the code is left to the acronym rules ("C A", "okay").

This medical clinics' product reads credentials every day, so they are tested well (tests/test_normaliser.py).
"""

from __future__ import annotations

import re

from spero_tts.text.normalise.codes import STATES, read_code
from spero_tts.text.normalise.context import starts_sentence
from spero_tts.text.normalise.frozen import rx
from spero_tts.text.normalise.wordlist import is_word

# fmt: off
CREDENTIALS = {
    "MD": "M D", "DO": "D O", "PA": "P A", "PA-C": "P A C", "RN": "R N", "NP": "N P", "DDS": "D D S",
    "DMD": "D M D", "PhD": "P H D", "Ph.D.": "P H D", "Esq.": "Esquire", "Esq": "Esquire", "FNP": "F N P",
    "FNP-C": "F N P C", "APRN": "A P R N", "DNP": "D N P", "LPN": "L P N", "CNA": "C N A", "CRNA": "C R N A",
    "MPH": "M P H", "MSN": "M S N", "BSN": "B S N", "FACS": "F A C S", "FACP": "F A C P", "FAAP": "F A A P",
    "FACC": "F A C C", "FACOG": "F A C O G", "FAAFP": "F A A F P", "LCSW": "L C S W", "PsyD": "Psy D",
    "PharmD": "Pharm D", "CMA": "C M A", "MA": "M A", "MS": "M S", "OD": "O D", "DPM": "D P M", "DC": "D C",
    "DPT": "D P T", "PT": "P T", "OT": "O T", "OTR": "O T R", "OTR/L": "O T R L", "MBA": "M B A", "JD": "J D",
    "DVM": "D V M", "CNM": "C N M", "MSW": "M S W", "LMFT": "L M F T", "LPC": "L P C", "RD": "R D", "CPA": "C P A",
    "CNP": "C N P", "MHA": "M H A", "EdD": "Ed D", "RPh": "R P H", "MFT": "M F T", "CDE": "C D E", "CDCES": "C D C E S",
    "IBCLC": "I B C L C", "RDN": "R D N", "ATC": "A T C", "CSCS": "C S C S", "MSPH": "M S P H", "AuD": "Au D",
    "PA-S": "P A S", "BS": "B S", "BA": "B A", "MSc": "M S C", "MPAS": "M P A S",
}
"""Credentials written after a person's name, and their readings."""

GIVEN_NAMES = frozenset({
    "aaron", "abby", "abdul", "ada", "adam", "adrian", "aisha", "akira", "alan", "albert", "alex", "alexa", "alexander",
    "alexis", "alfred", "ali", "alice", "alicia", "alison", "allison", "alma", "amanda", "amber", "amelia", "amir",
    "amy", "ana", "andre", "andrea", "andres", "andrew", "andy", "angela", "angie", "anita", "ann", "anna", "anne",
    "annie", "anthony", "antonio", "april", "ari", "ariana", "arjun", "arthur", "asha", "ashley", "austin", "ava",
    "barbara", "barry", "ben", "benjamin", "bernard", "beth", "betty", "beverly", "bill", "billy", "blake", "bob",
    "bonnie", "brad", "bradley", "brandon", "brenda", "brent", "brett", "brian", "bridget", "brittany", "brooke",
    "bruce", "bryan", "caleb", "cameron", "camila", "carl", "carla", "carlos", "carmen", "carol", "caroline", "carolyn",
    "carrie", "casey", "catherine", "cathy", "charles", "charlie", "charlotte", "chen", "cheryl", "chloe", "chris",
    "christian", "christina", "christine", "christopher", "cindy", "claire", "clara", "claudia", "clayton", "cody",
    "colin", "connie", "craig", "cristina", "crystal", "curtis", "cynthia", "daisy", "dale", "dan", "dana", "daniel",
    "danielle", "danny", "darius", "darren", "dave", "david", "dawn", "dean", "debbie", "deborah", "denise", "dennis",
    "derek", "devin", "diana", "diane", "dina", "dolores", "dominic", "don", "donald", "donna", "doris", "dorothy",
    "doug", "douglas", "dylan", "earl", "ed", "eddie", "edgar", "edith", "edward", "eileen", "elaine", "eleanor",
    "elena", "eli", "elijah", "elizabeth", "ella", "ellen", "elliot", "emily", "emma", "eric", "erica", "erik", "erin",
    "ernest", "esther", "ethan", "eugene", "eva", "evan", "evelyn", "faith", "fatima", "felix", "fernando", "fiona",
    "frances", "francis", "frank", "fred", "gabriel", "gabriela", "gail", "gary", "gavin", "gene", "george", "gerald",
    "gina", "glenn", "gloria", "grace", "graham", "grant", "greg", "gregory", "gwen", "hailey", "hannah", "harold",
    "harper", "harry", "hassan", "hazel", "heather", "hector", "heidi", "helen", "henry", "holly", "howard", "hugo",
    "ian", "imani", "irene", "iris", "isaac", "isabel", "isabella", "ivan", "jack", "jackie", "jacob", "jacqueline",
    "jake", "james", "jamie", "jan", "jane", "janet", "janice", "jared", "jason", "javier", "jay", "jean", "jeff",
    "jeffrey", "jen", "jenna", "jennifer", "jeremy", "jerome", "jerry", "jesse", "jessica", "jesus", "jill", "jim",
    "jimmy", "jin", "joan", "joanne", "joe", "joel", "john", "johnny", "jon", "jonathan", "jordan", "jorge", "jose",
    "joseph", "josh", "joshua", "joy", "joyce", "juan", "judith", "judy", "julia", "julian", "julie", "justin", "kai",
    "kara", "karen", "karl", "kate", "katherine", "kathleen", "kathryn", "kathy", "katie", "kayla", "keith", "kelly",
    "ken", "kenneth", "kevin", "kim", "kimberly", "kumar", "kyle", "lana", "lara", "larry", "laura", "lauren", "leah",
    "lee", "leo", "leon", "leonard", "leslie", "liam", "lily", "linda", "lisa", "liz", "logan", "lois", "lori", "louis",
    "lucas", "lucia", "lucy", "luis", "luke", "lydia", "lynn", "mabel", "madison", "maggie", "malik", "mara", "marc",
    "marcus", "margaret", "maria", "marie", "marilyn", "mario", "marisa", "mark", "marsha", "martha", "martin",
    "marvin", "mary", "mason", "matt", "matthew", "maureen", "max", "maya", "megan", "mei", "melanie", "melissa", "mia",
    "michael", "michelle", "miguel", "mike", "mila", "miles", "min", "mira", "miranda", "molly", "monica", "morgan",
    "nadia", "nancy", "naomi", "natalie", "nathan", "neil", "nelson", "nicholas", "nick", "nicole", "nina", "noah",
    "nora", "norma", "olga", "oliver", "olivia", "omar", "oscar", "owen", "pablo", "pam", "pamela", "patricia",
    "patrick", "paul", "paula", "pedro", "peggy", "penny", "peter", "phil", "philip", "phyllis", "priya", "rachel",
    "rafael", "rahul", "raj", "ralph", "ramon", "randy", "raul", "ray", "raymond", "rebecca", "regina", "renee",
    "rhonda", "ricardo", "richard", "rick", "rita", "rob", "robert", "roberto", "robin", "rodney", "roger", "ron",
    "ronald", "rosa", "rose", "ruby", "russell", "ruth", "ryan", "sally", "sam", "samantha", "samuel", "sandra", "sara",
    "sarah", "scott", "sean", "sergio", "seth", "shannon", "sharon", "shawn", "sheila", "shirley", "sofia", "sonia",
    "sophia", "stacy", "stanley", "stella", "stephanie", "stephen", "steve", "steven", "sue", "susan", "suzanne",
    "sylvia", "tamara", "tammy", "tanya", "tara", "taylor", "ted", "teresa", "terry", "theresa", "thomas", "tiffany",
    "tim", "timothy", "tina", "todd", "tom", "tommy", "tony", "tracy", "travis", "trevor", "troy", "tyler", "valerie",
    "vanessa", "vera", "veronica", "vicki", "victor", "victoria", "vincent", "virginia", "vivian", "walter", "wanda",
    "wayne", "wendy", "wesley", "will", "william", "willie", "xavier", "yasmin", "yolanda", "yusuf", "zachary", "zoe"
})
"""Common given names in the US (written for this rule, 2026-11-20): the first word of a person's name before a
credential that is also a state's code ("Gwen Ito, MA" against "Salem, MA")."""

_PLACE_WORDS = frozenset({
    "city", "town", "village", "springs", "beach", "falls", "heights", "harbor", "fort", "mount", "valley", "bay",
    "island", "creek", "junction", "center", "township", "county", "new", "north", "south", "east", "west", "saint",
    "st", "san", "santa", "los", "las", "el", "glen", "ocean", "college", "state", "upper", "lower", "crossing",
    "landing", "station", "shores", "harbour", "keys"
})
"""Words that make a name a place ("Kansas City, MO", "State College, PA", "Ocean City, MD"); words that are also
surnames ("Park", "Hill", "Lake", "Rock") are not among them: "Jo Park, PA" is a person."""

_OPENERS = frozenset({
    "however", "thanks", "thank", "yes", "no", "well", "so", "also", "still", "again", "instead", "meanwhile", "today",
    "now", "then", "finally", "first", "second", "third", "next", "last", "besides", "moreover", "furthermore",
    "indeed", "otherwise", "overall", "sure", "okay", "ok", "hi", "hello", "hey", "dear", "sorry", "please",
    "unfortunately", "fortunately", "sadly", "luckily", "honestly", "actually", "basically", "anyway", "plus", "note",
    "remember", "later", "earlier", "recently", "currently", "previously", "similarly", "likewise", "ultimately",
    "initially", "eventually", "clearly", "obviously", "apparently", "notably", "importantly", "interestingly",
    "surprisingly", "specifically", "generally", "typically", "usually", "normally", "often", "sometimes", "here",
    "there", "oh", "ah", "alright", "great", "perfect", "right", "fine", "cool", "wow", "look", "listen", "friends",
    "folks", "everyone", "team", "sir", "madam", "signed", "sincerely", "regards", "cheers", "best", "warmly", "love",
    "yours", "respectfully", "cordially", "attn", "attention", "re", "fwd", "fyi", "ps", "reminder", "update"
})
"""Words that open a sentence before a comma ("However, CA law"): no city stands there."""

_LOCATIVE = frozenset({"in", "from", "near", "outside", "around", "at", "to", "into", "toward", "towards", "visit",
                       "visiting", "via", "between", "and", "of", "based", "born", "raised", "moved", "live", "lives",
                       "lived", "living"})  # fmt: skip
_TITLES = frozenset({"sen", "sen.", "senator", "rep", "rep.", "representative", "gov", "gov.", "governor", "mayor",
                     "dr", "dr.", "doctor", "mr", "mr.", "mrs", "mrs.", "ms", "ms.", "prof", "prof.", "professor",
                     "nurse", "rev", "rev.", "sister", "father", "judge", "attorney"})  # fmt: skip
_KNOWN_CITIES = frozenset({
    "baltimore", "bethesda", "annapolis", "rockville", "columbia", "frederick", "gaithersburg", "towson", "hagerstown",
    "salisbury", "bowie", "laurel", "germantown", "cumberland", "philadelphia", "pittsburgh", "harrisburg", "allentown",
    "erie", "scranton", "reading", "lancaster", "bethlehem", "hershey", "york", "altoona", "johnstown", "pottstown",
    "norristown", "easton", "wilkes-barre", "williamsport", "chester", "media", "doylestown", "boston", "cambridge",
    "worcester", "springfield", "lowell", "somerville", "newton", "quincy", "salem", "brookline", "amherst", "plymouth",
    "lexington", "concord", "framingham", "waltham", "lynn", "brockton", "fitchburg", "pittsfield", "northampton",
    "gloucester", "medford", "malden", "haverhill", "taunton", "barnstable", "nantucket", "lawrence", "jackson",
    "gulfport", "biloxi", "hattiesburg", "oxford", "tupelo", "meridian", "starkville", "natchez", "vicksburg",
    "columbus", "greenville", "southaven", "washington"
})
"""Cities of the four states whose codes are also credentials (MD, PA, MA, MS) and Washington: a state there with no
other sign of a place ("Pittsburgh, PA is")."""
# fmt: on
_CALENDAR = frozenset(
    {
        "Mon",
        "Tue",
        "Tues",
        "Wed",
        "Thu",
        "Thur",
        "Thurs",
        "Fri",
        "Sat",
        "Sun",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Sept",
        "Oct",
        "Nov",
        "Dec",
        "January",
        "February",
        "March",
        "April",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    }
)  # fmt: skip
"""Days and months: "Mon., OK, then Tue." holds no city (2026-11-20)."""
_EMPHASIS_STATES = frozenset({"IN", "ME", "OR", "OK", "HI", "OH", "MO"})
"""State codes that are also words a writer stresses: after an ordinary word that opens a sentence and before more of
the clause ("Apples, OR oranges"), no city."""

_CRED = "|".join(re.escape(c) for c in sorted(CREDENTIALS, key=len, reverse=True))
_NAME_WORD = r"(?:[A-Z][a-z]+(?:['\u2019-][A-Z]?[a-z]+)*|[A-Z]\.|Mc[A-Z][a-z]+|O['\u2019][A-Z][a-z]+)"
_CREDENTIAL = rx(
    rf"(?P<name>(?:(?:Dr|Mr|Mrs|Ms|Prof)\.?[ \t]+)?{_NAME_WORD}(?:[ \t]+{_NAME_WORD}){{0,3}}"
    rf"(?:,?[ \t]+(?:Jr|Sr)\.?|[ \t]+(?:II|III|IV))?)"
    rf"(?P<creds>(?:,[ \t]+(?:{_CRED})(?=[\s,.;:!?)]|$))+)"
)
_PLACE = rx(
    r"(?P<city>(?:[A-Z][a-z]+\.?|[A-Z][a-z]*['\u2019][A-Z][a-z]+)(?:[ -](?:[A-Z][a-z]+\.?|of|de|la|du|on|upon))"
    r"{0,3}),[ \t]+(?P<st>" + "|".join(STATES) + r")(?![\w'\u2019-])"
    r"(?:(?P<sep>,?[ \t])(?P<zip>\d{5})(?:-(?P<plus>\d{4}))?(?![\w-]))?"
)


def _person(name: str, creds: list[str]) -> bool | None:
    """True for a person's name, False for a place, None where it cannot be told."""
    words = name.replace(",", " ").split()
    if words and words[0].lower().rstrip(".") + ("." if words[0].endswith(".") else "") in _TITLES:
        return True
    if any(re.fullmatch(r"[A-Z]\.", w) for w in words[1:]) or any(w.rstrip(".") in {"Jr", "Sr"} for w in words):
        return True
    if len(creds) >= 2:
        return True
    if any(w.lower().rstrip(".") in _PLACE_WORDS for w in words):
        return False
    if len(words) >= 2 and words[0].lower() in GIVEN_NAMES:
        return True
    if len(words) == 1:
        return False
    return None


def _credentials(match: re.Match[str]) -> str:
    creds = re.findall(rf",[ \t]+({_CRED})(?=[\s,.;:!?)]|$)", match["creds"])
    name = match["name"]
    words = name.split()
    while words and words[0].lower().rstrip(",") in _OPENERS | {"dear", "with", "see", "call", "ask", "and"}:
        words = words[1:]  # "Dear Paul Kerr, Esq.", "Signed, Laura Chen, MD"
    if not words or not creds:
        return match[0]
    person = _person(" ".join(words), creds)
    first = creds[0]
    if len(creds) == 1 and first in STATES:
        if person is not True:
            return match[0]  # "Bethesda, MD", "Smith, MD": a place (`_place`) or not told (the acronym rules spell it)
    elif is_word(first) and person is not True:
        return match[0]  # "Please, DO": no person's name before it
    out = match["creds"]
    for cred in creds:
        out = re.sub(
            rf"(,[ \t]+){re.escape(cred)}(?=[\s,.;:!?)]|$)", lambda m, c=cred: m[1] + CREDENTIALS[c], out, count=1
        )
    return name + out


def _place(match: re.Match[str]) -> str:
    city, st = match["city"], match["st"]
    words = city.split()
    text = match.string
    head = text[: match.start()].rstrip()
    sentence_start = not head or head[-1] in '.!?\n"“('
    if (
        words[0].lower().rstrip(".") in _OPENERS
        or words[-1].lower().rstrip(".") in _OPENERS
        or words[-1].lower().endswith("ly")
        or words[-1].rstrip(".") in _CALENDAR
    ):
        return match[0]  # "However, CA law", "Thanks, OK": no city
    if (
        st in CREDENTIALS
        and len(words) >= 2
        and words[0].lower() in GIVEN_NAMES
        and not any(w.lower() in _PLACE_WORDS for w in words)
    ):
        return match[0]  # "Gwen Ito, MA": a person (`credentials` read it, or the acronym rules spell it)
    after = text[match.end() : match.end() + 30]
    continues = re.match(r"[ \t]+[a-z]", after) is not None
    if (
        st in _EMPHASIS_STATES
        and sentence_start
        and len(words) == 1
        and is_word(words[0])
        and continues
        and not match["zip"]
    ):
        return match[0]  # "Apples, OR oranges": an ordinary word, then a stressed one
    if st in CREDENTIALS and not match["zip"]:
        before = text[max(0, match.start() - 30) : match.start()].split()
        locative = bool(before) and before[-1].lower() in _LOCATIVE
        known = words[-1].lower() in _KNOWN_CITIES or any(w.lower().rstrip(".") in _PLACE_WORDS for w in words)
        if not (locative or known):
            return match[0]  # "Smith, MD": a place or a credential, not told; the acronym rules spell it
    reading = f"{city}, {STATES[st]}"
    if match["zip"]:
        reading += f"{match['sep']}{read_code(match['zip'])}"
        if match["plus"]:
            reading += f", {read_code(match['plus'])}"
    return reading


# fmt: off
LONG_STATES = {
    "Ala.": "Alabama", "Ariz.": "Arizona", "Ark.": "Arkansas", "Calif.": "California", "Cal.": "California",
    "Colo.": "Colorado", "Conn.": "Connecticut", "Del.": "Delaware", "Fla.": "Florida", "Ga.": "Georgia",
    "Ill.": "Illinois", "Ind.": "Indiana", "Kan.": "Kansas", "Kans.": "Kansas", "Ky.": "Kentucky", "La.": "Louisiana",
    "Me.": "Maine", "Md.": "Maryland", "Mass.": "Massachusetts", "Mich.": "Michigan", "Minn.": "Minnesota",
    "Miss.": "Mississippi", "Mo.": "Missouri", "Mont.": "Montana", "Neb.": "Nebraska", "Nebr.": "Nebraska",
    "Nev.": "Nevada", "N.H.": "New Hampshire", "N.J.": "New Jersey", "N.M.": "New Mexico", "N.Mex.": "New Mexico",
    "N.Y.": "New York", "N.C.": "North Carolina", "N.D.": "North Dakota", "N.Dak.": "North Dakota",
    "Okla.": "Oklahoma", "Ore.": "Oregon", "Oreg.": "Oregon", "Pa.": "Pennsylvania", "Penn.": "Pennsylvania",
    "R.I.": "Rhode Island", "S.C.": "South Carolina", "S.D.": "South Dakota", "S.Dak.": "South Dakota",
    "Tenn.": "Tennessee", "Tex.": "Texas", "Va.": "Virginia", "Vt.": "Vermont", "Wash.": "Washington",
    "W.Va.": "West Virginia", "W. Va.": "West Virginia", "Wis.": "Wisconsin", "Wisc.": "Wisconsin", "Wyo.": "Wyoming",
    "D.C.": "D C",
}
# fmt: on
"""The AP style's state abbreviations, after a city: "Austin, Tex.", "Trenton, N.J." (2026-11-20, the examination)."""
_LONG = "|".join(re.escape(k) for k in sorted(LONG_STATES, key=len, reverse=True))
_LONG_PLACE = rx(
    r"(?P<city>(?:[A-Z][a-z]+\.?|[A-Z][a-z]*['\u2019][A-Z][a-z]+)(?:[ -](?:[A-Z][a-z]+\.?|of|de|la|du|on|upon))"
    r"{0,3}),[ \t]+(?P<st>" + _LONG + r")(?![\w'\u2019-])"
    r"(?:(?P<sep>,?[ \t])(?P<zip>\d{5})(?:-(?P<plus>\d{4}))?(?![\w-]))?"
)


_CHURCH = re.compile(
    r"(?i)\b(?:church|parish|priest|catholic|easter|christmas|vigil|chapel|cathedral|sunday|"
    r"midnight|choir|worship|holy)\b"
)
_PLACE_PREPOSITIONS = frozenset({"in", "at", "from", "to", "near", "of", "outside", "around", "into", "toward",
                                 "towards", "via", "for", "between", "and"})  # fmt: skip
_ADDRESSING = frozenset({"tell", "ask", "call", "thanks", "thank", "hi", "hey", "dear", "sorry", "okay", "ok", "yes",
                         "no", "please", "text", "remind", "help", "listen", "look", "see"})  # fmt: skip


def _long_place(match: re.Match[str]) -> str:
    words = match["city"].split()
    if match["st"].rstrip(".") == "Mass" and not match["zip"] and _CHURCH.search(match.string):
        return match[0]  # "After Christmas Eve, Mass. starts at ten": the service (the third review, 2026-11-20)
    before = re.findall(r"[A-Za-z]+", match.string[max(0, match.start() - 20) : match.start()])
    ahead = words[-2].lower() if len(words) >= 2 else before[-1].lower() if before else ""
    if ahead in _ADDRESSING:
        return match[0]  # "Tell Mike, Cal. He will know": two names (the third review)
    if words[0].lower().rstrip(".") in _OPENERS or words[-1].lower().rstrip(".") in _OPENERS:
        return match[0]
    if _person(match["city"], []) is True or any(w.lower().rstrip(".") in GIVEN_NAMES for w in words[:-1]):
        return match[0]  # "Sen. John Smith, Ind.": a person and a party, not a place
    if not match["zip"] and not (before and before[-1].lower() in _PLACE_PREPOSITIONS) and words[0] not in {"In", "At"}:
        return match[0]  # a state needs a ZIP code or a place's preposition ("in Austin, Tex."; the fourth review)
    reading = f"{match['city']}, {LONG_STATES[match['st']]}"
    if match["zip"]:
        reading += f"{match['sep']}{read_code(match['zip'])}"
        if match["plus"]:
            reading += f", {read_code(match['plus'])}"
    elif starts_sentence(match.string, match.end()):
        reading += "."  # the abbreviation's full stop also ended the sentence (not "Cal. Procedure (3d ed.)")
    return reading


def places(text: str) -> str:
    """Credentials after a person's name, then a state after its city, with or without a ZIP code."""
    text = _CREDENTIAL.sub(_credentials, text)
    text = _LONG_PLACE.sub(_long_place, text)
    return _PLACE.sub(_place, text)
