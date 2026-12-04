#!/usr/bin/env python3
"""Minimal batch synthesis example for Spero-1."""

from __future__ import annotations

import time

from spero_tts import SperoTTS


def main() -> None:
    with SperoTTS(quality="best") as tts:
        t0 = time.perf_counter()
        f1 = tts.say(
            "Your total is $142.50, scheduled for Nov. 12th at 3:15 PM in Apt. 4B.",
            voice="spero-f1",
            path="spero_f1_sample.wav",
        )
        print(f"spero-f1: {f1.duration:.2f}s audio in {time.perf_counter() - t0:.2f}s -> spero_f1_sample.wav")

        t1 = time.perf_counter()
        m1 = tts.say(
            "No problem at all. We can move your delivery to Thursday morning instead.",
            voice="spero-m1",
            path="spero_m1_sample.wav",
        )
        print(f"spero-m1: {m1.duration:.2f}s audio in {time.perf_counter() - t1:.2f}s -> spero_m1_sample.wav")


if __name__ == "__main__":
    main()
