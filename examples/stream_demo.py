#!/usr/bin/env python3
"""Low-latency causal streaming example for Spero-1 (~152 ms TTFA on GPU)."""

from __future__ import annotations

import time

import numpy as np
import soundfile as sf

from spero_tts import SperoTTS


def main() -> None:
    text = "Thanks for calling. Let me pull up your reservation and confirm the updated time right now."
    with SperoTTS(quality="fast") as tts:
        chunks: list[np.ndarray] = []
        t0 = time.perf_counter()
        ttfa_ms: float | None = None
        for chunk in tts.stream(text, voice="spero-f1"):
            if ttfa_ms is None:
                ttfa_ms = (time.perf_counter() - t0) * 1000.0
                print(f"First audio chunk: {ttfa_ms:.1f} ms ({chunk.size} samples)")
            chunks.append(chunk)
        total_s = time.perf_counter() - t0
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        sf.write("spero_stream.wav", np.clip(audio, -1.0, 1.0), tts.sample_rate, subtype="PCM_16")
        print(f"Streamed {audio.size / tts.sample_rate:.2f}s audio in {total_s:.2f}s -> spero_stream.wav")


if __name__ == "__main__":
    main()
