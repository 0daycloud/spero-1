"""The normaliser's lexicon (spero_tts/data/lexicon.json): every reading the rules do not compute.

Decision #18 makes the text front end rules plus a native-reviewed lexicon. The rules decide *which* reading a span
gets (a title before a name, a street type after one, a unit after a number); the lexicon holds the readings
themselves, so that a native US colleague can review every one of them in one file. Every entry carries
`reviewed_by_native`, false until a colleague signs it off (docs/normaliser.md §5); `unreviewed()` lists what is
left.

Sections:
- `acronyms`: all-capital tokens. `say` is "letters" (FBI -> F B I), "word" (NASA stays NASA) or a spoken form
  ("OK" -> "okay"). `after` limits an entry to tokens preceded by one of those words ("the WHO").
- `phrases`: literal spans with a fixed reading ("24/7", "C++", "AT&T", "Porsche 911").
- `terms`: respellings of names and borrowed words ("LaTeX" -> "Lay-tek"), applied only with `respell=True`
  because D-sel scores the transcript against the text sent to the base, where a respelling reads as an error.
- `titles` (before a capitalised name), `street_types` and `directions` (after a street name or number),
  `before_number` (before a number), `abbreviations` (anywhere), `keys` (keyboard shortcuts).
- `units`, `currencies`: singular and plural readings.
- `domain_words`: readings of host and file-name pieces that are not words ("www", "io", "js").
"""

from __future__ import annotations

import hashlib
from functools import cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

__all__ = ["LEXICON_PATH", "Lexicon", "lexicon", "lexicon_sha256", "load_lexicon", "unreviewed"]

# Compute repo root directly without importing `spero.settings` (`pydantic_settings`) so the normaliser works inside
# every isolated model worker environment (e.g. `the Python environment`).
LEXICON_PATH = Path(__file__).resolve().parents[2] / "data" / "lexicon.json"


class _Entry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    reviewed_by_native: bool = False
    reviewer: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _reviewer(self) -> _Entry:
        if self.reviewed_by_native and not self.reviewer:
            raise ValueError("a reviewed entry names its reviewer")
        return self


class Reading(_Entry):
    written: str = Field(min_length=1)
    say: str = Field(min_length=1)
    alternatives: tuple[str, ...] = ()
    """Other readings a US listener accepts; for the reviewer, never produced."""


class Acronym(Reading):
    after: tuple[str, ...] = ()
    """When set, the entry applies only after one of these words (lower case): "the WHO", "an OR nurse"."""


class Unit(_Entry):
    written: str = Field(min_length=1)
    singular: str = Field(min_length=1)
    plural: str = Field(min_length=1)


class Currency(_Entry):
    symbols: tuple[str, ...] = ()
    codes: tuple[str, ...] = ()
    singular: str
    plural: str
    minor_singular: str | None = None
    minor_plural: str | None = None


class Lexicon(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    about: str = ""
    acronyms: tuple[Acronym, ...]
    phrases: tuple[Reading, ...]
    terms: tuple[Reading, ...]
    titles: tuple[Reading, ...]
    street_types: tuple[Reading, ...]
    directions: tuple[Reading, ...]
    before_number: tuple[Reading, ...]
    abbreviations: tuple[Reading, ...]
    keys: tuple[Reading, ...]
    units: tuple[Unit, ...]
    currencies: tuple[Currency, ...]
    domain_words: tuple[Reading, ...]

    _acronyms: dict[str, Acronym] = PrivateAttr(default_factory=dict)
    _units: dict[str, Unit] = PrivateAttr(default_factory=dict)

    def model_post_init(self, context: object, /) -> None:
        self._acronyms = {entry.written: entry for entry in self.acronyms}
        self._units = {entry.written: entry for entry in self.units}

    @model_validator(mode="after")
    def _unique(self) -> Lexicon:
        for section in (
            "acronyms",
            "phrases",
            "terms",
            "titles",
            "street_types",
            "directions",
            "before_number",
            "abbreviations",
            "keys",
            "units",
            "domain_words",
        ):
            written = [entry.written for entry in getattr(self, section)]
            duplicates = sorted({w for w in written if written.count(w) > 1})
            if duplicates:
                raise ValueError(f"{section}: listed twice: {duplicates}")
        for acronym in self.acronyms:
            if not acronym.written.isupper():
                raise ValueError(f"acronyms: {acronym.written!r} is not all capitals")
        return self

    def entries(self) -> list[tuple[str, _Entry]]:
        """(section, entry) for every entry, in file order."""
        out: list[tuple[str, _Entry]] = []
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, tuple):
                out.extend((name, entry) for entry in value)
        return out

    def acronym(self, written: str) -> Acronym | None:
        return self._acronyms.get(written)

    def unit(self, written: str) -> Unit | None:
        return self._units.get(written)


def load_lexicon(path: Path = LEXICON_PATH) -> Lexicon:
    return Lexicon.model_validate_json(path.read_bytes())


@cache
def lexicon() -> Lexicon:
    """The repository's lexicon, loaded once per process."""
    return load_lexicon()


@cache
def lexicon_sha256(path: Path = LEXICON_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unreviewed(lex: Lexicon | None = None) -> list[tuple[str, str]]:
    """(section, written form) of every entry a native colleague has not signed off yet."""
    lex = lex or lexicon()
    out = []
    for section, entry in lex.entries():
        if not entry.reviewed_by_native:
            label = getattr(entry, "written", None) or ", ".join(getattr(entry, "codes", ()) or ())
            out.append((section, str(label)))
    return out
