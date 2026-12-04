"""Spero-1: open-weight Apache-2.0 English text-to-speech."""

from __future__ import annotations

from spero_tts.api import VOICES, Speech, SperoTTS
from spero_tts.text.normalise import normalise

__version__ = "1.0.0"
__all__ = ["VOICES", "Speech", "SperoTTS", "__version__", "normalise"]
