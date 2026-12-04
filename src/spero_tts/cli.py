"""Command-line interface for Spero-1 TTS."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from spero_tts.api import SAMPLE_RATE, VOICES, SperoTTS
from spero_tts.model import DEFAULT_REPO_ID
from spero_tts.text.normalise import normalise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="spero-tts", description="Spero-1 English Text-to-Speech CLI")
    parser.add_argument("text", nargs="?", help="Text to synthesise")
    parser.add_argument(
        "-v", "--voice", default="spero-f1", choices=sorted(VOICES), help="Voice ID (default: spero-f1)"
    )
    parser.add_argument("-o", "--out", type=Path, default=Path("spero_out.wav"), help="Output WAV path")
    parser.add_argument(
        "--quality", default="best", choices=("best", "fast"), help="best (6-take D-sel) or fast (1-take)"
    )
    parser.add_argument("--repo", default=DEFAULT_REPO_ID, help="HF repo ID or local path to spero-1 weights")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic seed")
    parser.add_argument("--sample-rate", type=int, default=SAMPLE_RATE, help="Output sample rate in Hz")
    parser.add_argument("--normalize", action="store_true", help="Pre-normalise full input text before synthesis")
    parser.add_argument("--trim", action="store_true", help="Omit leading/trailing silence padding")
    parser.add_argument("--list-voices", action="store_true", help="List available voices and exit")
    parser.add_argument("--normalize-only", action="store_true", help="Print normalised spoken text and exit")
    args = parser.parse_args(argv)

    if args.list_voices:
        for vid, info in VOICES.items():
            print(f"{vid:10s}  {info['gender']:6s}  {info['language']}  {info['description']}")
        return 0

    if not args.text:
        parser.error("text is required unless --list-voices is set")

    if args.normalize_only:
        print(normalise(args.text))
        return 0

    with SperoTTS(args.repo, quality=args.quality) as tts:
        speech = tts.say(
            args.text,
            voice=args.voice,
            seed=args.seed,
            normalize=args.normalize,
            trim=args.trim,
            sample_rate=args.sample_rate,
            path=args.out,
        )
        print(f"Wrote {args.out} ({speech.duration:.2f}s @ {speech.sample_rate} Hz, voice={speech.voice})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
