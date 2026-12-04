"""Fast standalone CPU tests for the `spero_tts` package, renderer, weight bank, CLI, and OpenAI server."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

import spero_tts
from spero_tts.api import VOICES, Speech, _production_join_settings
from spero_tts.cli import main as cli_main
from spero_tts.judges.defects import DefectReport, load_thresholds
from spero_tts.model import build_inplace_weight_bank, switch_inplace_weights
from spero_tts.renderer.backend import InProcessBackend
from spero_tts.renderer.engine import Engine, Options
from spero_tts.renderer.fast_loop import BatchRowSampling
from spero_tts.renderer.stream import load_voice_levels


def test_normaliser_handles_currency_dates_times_and_addresses() -> None:
    out = spero_tts.normalise("$142.50 on Nov. 12th at 3:15 PM in Apt. 4B.")
    assert "one hundred forty-two dollars and fifty cents" in out.lower()
    assert "november twelfth" in out.lower()
    assert "three fifteen" in out.lower()
    assert "apartment four b" in out.lower()


def test_dsel_thresholds_and_stream_voice_levels_load() -> None:
    dt = load_thresholds()
    assert dt.version == "provisional-2"
    assert len(dt.checks) == 27

    levels = load_voice_levels()
    assert set(levels) == {"spero-f1", "spero-m1"}
    assert levels["spero-f1"].high_db == 15.0
    assert levels["spero-m1"].high_db == 15.0


def test_cuda_graph_safe_inplace_weight_bank_preserves_pointers() -> None:
    torch.manual_seed(0)

    class _MiniTalker(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
            self.v_proj = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

    talker = _MiniTalker()
    ptr = talker.q_proj.weight.data_ptr()
    orig = talker.q_proj.weight.detach().clone()

    def _lora(val: float) -> dict[str, torch.Tensor]:
        return {
            "q_proj.adapter.lora_a": torch.full((2, 8), val, dtype=torch.float32),
            "q_proj.adapter.lora_b": torch.ones((8, 2), dtype=torch.float32),
            "v_proj.adapter.lora_a": torch.full((2, 8), -val, dtype=torch.float32),
            "v_proj.adapter.lora_b": torch.ones((8, 2), dtype=torch.float32),
        }

    targets, bank = build_inplace_weight_bank(
        talker,
        (_lora(0.10), 2, 2.0),
        {"spero-f1": (_lora(0.02), 2, 2.0, True), "spero-m1": (_lora(0.05), 2, 2.0, True)},
    )
    switch_inplace_weights(targets, bank, "spero-f1")
    assert talker.q_proj.weight.data_ptr() == ptr
    w_f1 = talker.q_proj.weight.detach().clone()

    switch_inplace_weights(targets, bank, "spero-m1")
    assert talker.q_proj.weight.data_ptr() == ptr
    w_m1 = talker.q_proj.weight.detach().clone()

    switch_inplace_weights(targets, bank, None)
    assert talker.q_proj.weight.data_ptr() == ptr
    assert torch.equal(talker.q_proj.weight, orig)
    assert not torch.equal(w_f1, w_m1)


def test_hetero_6stream_batch_sampling_valid() -> None:
    b = BatchRowSampling.from_sequences(
        (0.78, 0.84, 0.88, 0.90, 0.93, 0.95),
        (0.94, 0.96, 0.98, 1.00, 0.98, 0.98),
        (1.06, 1.05, 1.05, 1.05, 1.05, 1.04),
        top_k=None,
    )
    assert b.rows == 6


def test_inprocess_engine_and_speech_formats_end_to_end() -> None:
    class _FakeModel:
        sample_rate = 24000
        version = "spero-1.0"
        base_model = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

        def render_many(self, texts: list[str], voice: str, seed: int = 0):
            rng = np.random.default_rng(seed)
            t = np.linspace(0, 1.4, int(24000 * 1.4), dtype=np.float32)
            audios = [
                0.2 * np.sin(2 * np.pi * (180 + 12 * i) * t).astype(np.float32)
                + 0.002 * rng.standard_normal(t.size).astype(np.float32)
                for i in range(len(texts))
            ]
            return audios, 24000, {"graph_steps": 18, "eager_steps": 0}

    class _FakeScorer:
        version = "provisional-2"

        def load(self) -> None:
            pass

        def score(self, audios, sr: int, text: str) -> list[DefectReport]:
            return [
                DefectReport.model_construct(
                    text=text,
                    transcript=text,
                    wer=0.0,
                    cer=0.0,
                    longest_pause_s=0.1,
                    opening_score=1.0,
                    worst_window_score=1.0,
                    max_level_jump_db=0.0,
                    checks=(),
                    defect=False,
                    thresholds_version="provisional-2",
                )
                for _ in audios
            ]

    backend = InProcessBackend(_FakeModel())
    try:
        engine = Engine(backend, _FakeScorer())
        opts = Options(
            n=6,
            seed=0,
            stop_early=False,
            final_check=False,
            balanced_chunks=True,
            spoken_budget=750,
            prosody_rerank=True,
            join=_production_join_settings(),
        )
        res = engine.render("Hello there! Everything is ready.", "spero-f1", opts)
        speech = Speech(audio=res.audio, sample_rate=res.sample_rate, voice="spero-f1", seed=0, report=res.report)
        assert speech.duration > 1.0
        assert len(speech.wav_bytes()) > 44
        assert len(speech.pcm16_bytes()) == res.audio.size * 2
        assert len(speech.ulaw_bytes()) > 1000
    finally:
        backend.close()


def test_cli_list_voices_and_normalize() -> None:
    assert set(VOICES) == {"spero-f1", "spero-m1"}
    assert cli_main(["--list-voices"]) == 0
    assert cli_main(["--normalize-only", "$42.50 at 3:15 PM"]) == 0


def test_openai_server_endpoints_with_fake_tts() -> None:
    from fastapi.testclient import TestClient

    srv_path = Path(__file__).resolve().parents[1] / "examples" / "openai_server.py"
    spec = importlib.util.spec_from_file_location("openai_server", srv_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["openai_server"] = mod
    spec.loader.exec_module(mod)

    class _FakeTTS:
        sample_rate = 24000

        def say(self, text: str, *, voice: str, sample_rate: int = 24000, **kwargs):
            del text, kwargs
            audio = np.zeros(int(sample_rate * 0.5), dtype=np.float32)
            return Speech(audio=audio, sample_rate=sample_rate, voice=voice, seed=0)

        def stream(self, text: str, *, voice: str, sample_rate: int = 24000, **kwargs):
            del text, voice, kwargs
            yield np.zeros(int(sample_rate * 0.1), dtype=np.float32)
            yield np.zeros(int(sample_rate * 0.1), dtype=np.float32)

    client = TestClient(mod.create_app(_FakeTTS()))
    assert client.get("/health").json()["status"] == "ok"
    assert len(client.get("/v1/voices").json()["voices"]) == 2
    r_wav = client.post("/v1/audio/speech", json={"input": "Hello", "voice": "spero-f1", "response_format": "wav"})
    assert r_wav.status_code == 200 and r_wav.content[:4] == b"RIFF"
    r_stream = client.post("/v1/audio/speech", json={"input": "Hello", "voice": "spero-m1", "stream": True})
    assert r_stream.status_code == 200 and len(r_stream.content) == int(24000 * 0.2) * 2
    assert client.post("/v1/audio/speech", json={"input": "Hello", "voice": "unknown"}).status_code == 400
