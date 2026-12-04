#!/usr/bin/env python3
"""Drop-in local OpenAI-compatible `/v1/audio/speech` server for Spero-1.

Install optional server deps:
    pip install "spero-tts[server]"

Run:
    python examples/openai_server.py --host 0.0.0.0 --port 8000 --quality best

Compatible with the OpenAI Python/JS SDK, LiveKit, Pipecat, and Open WebUI.
"""

import argparse
from collections.abc import Iterator
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from spero_tts import VOICES, SperoTTS
from spero_tts.renderer.stream import pcm16

ResponseFormat = Literal["wav", "pcm", "ulaw"]


class SpeechRequest(BaseModel):
    model: str = Field(default="spero-1", description="Model identifier (spero-1 / spero-v1)")
    input: str = Field(..., min_length=1, max_length=4000, description="Text to synthesise")
    voice: str = Field(default="spero-f1", description="Voice ID: spero-f1 or spero-m1")
    response_format: ResponseFormat = Field(default="wav", description="wav, pcm (24kHz PCM16), or ulaw (8kHz)")
    sample_rate: int = Field(default=24000, ge=8000, le=48000, description="Output sample rate in Hz")
    stream: bool = Field(default=False, description="Stream raw PCM16 chunks in real time")
    normalize: bool = Field(default=False, description="Pre-normalise full input text")
    trim: bool = Field(default=False, description="Omit leading and trailing silence padding")
    seed: int = Field(default=0, ge=0, description="Deterministic seed")


def create_app(tts: SperoTTS | None = None) -> FastAPI:
    app = FastAPI(title="Spero-1 Local Speech API", version="1.0.0")
    state: dict[str, SperoTTS | None] = {"tts": tts}

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "model": "spero-1", "voices": sorted(VOICES), "loaded": state["tts"] is not None}

    @app.get("/v1/voices")
    def list_voices() -> dict[str, object]:
        return {"voices": [{"id": vid, **meta} for vid, meta in VOICES.items()]}

    @app.post("/v1/audio/speech")
    def audio_speech(req: SpeechRequest) -> Response:
        engine = state["tts"]
        if engine is None:
            raise HTTPException(status_code=503, detail="model not loaded")
        if req.voice not in VOICES:
            raise HTTPException(status_code=400, detail=f"unknown voice {req.voice!r}; choose from {sorted(VOICES)}")

        if req.stream:
            def _gen() -> Iterator[bytes]:
                for chunk in engine.stream(
                    req.input,
                    voice=req.voice,
                    seed=req.seed,
                    normalize=req.normalize,
                    sample_rate=req.sample_rate,
                ):
                    yield pcm16(chunk)

            return StreamingResponse(_gen(), media_type=f"audio/pcm;rate={req.sample_rate};channels=1")

        speech = engine.say(
            req.input,
            voice=req.voice,
            seed=req.seed,
            normalize=req.normalize,
            trim=req.trim,
            sample_rate=req.sample_rate,
        )
        headers = {
            "X-Model": "spero-1",
            "X-Audio-Seconds": f"{speech.duration:.3f}",
            "X-Sample-Rate": str(speech.sample_rate),
        }
        if req.response_format == "wav":
            return Response(content=speech.wav_bytes(), media_type="audio/wav", headers=headers)
        if req.response_format == "pcm":
            return Response(
                content=speech.pcm16_bytes(),
                media_type=f"audio/pcm;rate={speech.sample_rate}",
                headers=headers,
            )
        return Response(content=speech.ulaw_bytes(), media_type="audio/basic", headers=headers)

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Spero-1 local OpenAI-compatible speech server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--quality", default="best", choices=("best", "fast"))
    parser.add_argument("--repo", default="cloud0day3/spero-1")
    parser.add_argument("--whisper-workers", type=int, default=2)
    args = parser.parse_args()

    tts = SperoTTS(args.repo, quality=args.quality, whisper_workers=args.whisper_workers)
    app = create_app(tts)
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        tts.close()


if __name__ == "__main__":
    main()
