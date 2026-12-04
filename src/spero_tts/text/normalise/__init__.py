"""Normaliser v2: US English TTS input, plain written text in, speakable text out (decision #18; docs/normaliser.md).

    from spero_tts.text.normalise import normalise
    normalise("Call (312) 555-0147 by 2:17 a.m. on Oct. 10, 2026.")
    # 'Call three one two, five five five, oh one four seven by two seventeen A M on October tenth, twenty
    #  twenty-six.'

Deterministic rules (`core.PASSES`) plus a lexicon (spero_tts/data/lexicon.json) whose every reading waits for a native
US colleague's sign-off. Text a rule has written is final (`frozen`), a token that could be an ordinary word, a name
or emphasis stays as written (precision before recall), and `normalise` never raises. No network and no model at run
time. The development set is suites/dev-pron.json; the locked pronunciation set (suites/pron.json) is a gate and is
never used to build or tune this (decision #35).
"""

from __future__ import annotations

from typing import Any

from spero_tts.text.normalise.core import PASSES, normalise
from spero_tts.text.normalise.lexicon import LEXICON_PATH, lexicon, lexicon_sha256, unreviewed

__all__ = ["LEXICON_PATH", "PASSES", "VERSION", "describe", "lexicon", "lexicon_sha256", "normalise", "unreviewed"]

VERSION = "normaliser-v2"


def describe(raw: str, spoken: str) -> dict[str, Any]:
    """The record a renderer report keeps of one normalised text: both texts and what produced the second."""
    return {
        "version": VERSION,
        "lexicon": lexicon().version,
        "lexicon_sha256": lexicon_sha256(),
        "raw_text": raw,
        "normalised_text": spoken,
        "changed": raw != spoken,
    }
