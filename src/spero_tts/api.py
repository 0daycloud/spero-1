"""High-level Spero-1 Text-to-Speech API (`SperoTTS`, `Speech`)."""

from __future__ import annotations

import io
import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import soundfile as sf

from spero_tts.audio.g711 import ulaw_encode
from spero_tts.audio.io import resample
from spero_tts.model import DEFAULT_REPO_ID, SAMPLE_RATE, SperoModel
from spero_tts.renderer.backend import InProcessBackend
from spero_tts.renderer.engine import Engine, Options
from spero_tts.renderer.join import Joiner, JoinSettings
from spero_tts.renderer.scoring import DSel
from spero_tts.renderer.stream import pcm16
from spero_tts.renderer.text import SERVED_MAX_CHARS, SERVED_SPOKEN_BUDGET, chunk_text
from spero_tts.text.normalise import normalise

Audio = npt.NDArray[np.float32]
QualityMode = Literal["best", "fast"]
RIDE2_CUT_MAX_DB = 9.0

VOICES: dict[str, dict[str, str]] = {
    "spero-f1": {
        "name": "Spero F1",
        "gender": "female",
        "language": "en-US",
        "description": "Expressive US English female voice (DPO post-trained).",
    },
    "spero-m1": {
        "name": "Spero M1",
        "gender": "male",
        "language": "en-US",
        "description": "Natural US English male voice (GRPO post-trained).",
    },
}


@dataclass(frozen=True, slots=True)
class Speech:
    """Synthesised speech waveform and metadata."""

    audio: Audio
    sample_rate: int
    voice: str
    seed: int
    report: dict[str, Any] | None = None

    @property
    def duration(self) -> float:
        return float(self.audio.size) / float(self.sample_rate) if self.sample_rate > 0 else 0.0

    def wav_bytes(self) -> bytes:
        buf = io.BytesIO()
        sf.write(buf, np.clip(self.audio, -1.0, 1.0), self.sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def pcm16_bytes(self) -> bytes:
        return pcm16(self.audio)

    def ulaw_bytes(self) -> bytes:
        audio_8k = resample(self.audio, self.sample_rate, 8000) if self.sample_rate != 8000 else self.audio
        pcm = np.round(np.clip(audio_8k, -1.0, 1.0) * 32767.0).astype(np.int16)
        return ulaw_encode(pcm)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), np.clip(self.audio, -1.0, 1.0), self.sample_rate, subtype="PCM_16")
        return out


def _production_join_settings(*, trim: bool = False) -> JoinSettings:
    """Exact live Spero-1 Odesa-v2 joiner settings (followed tail, ride-3.3, true-peak limiter, natural seams)."""
    base: dict[str, Any] = {
        "peak": "limit",
        "tail": "follow",
        "ride": "trend",
        "ride_cut_max_db": RIDE2_CUT_MAX_DB,
        "punctuation_pauses": True,
        "comfort_floor": True,
    }
    if trim:
        return JoinSettings(start_s=0.0, end_s=0.0, **base)
    return JoinSettings(**base)


class SperoTTS:
    """Spero-1 open-weight English TTS engine.

    By default (`quality="best"`), runs the exact #1 Design Arena Odesa-v2 pipeline:
      - Per-voice DPO/GRPO adapters stacked on `Qwen/Qwen3-TTS-12Hz-1.7B-Base` with CUDA-graph-safe switching
      - Lossless BF16 Triton single-graph `B=6` decode + heterogeneous 6-stream sampling + content-salted PRNG
      - Zero-overhead in-batch Slot-5 written-to-spoken normalised take
      - Parallel batched Whisper large-v3 + wav2vec2 CTC D-sel defect gate
      - Zero-MOS physical prosody reranking (pauses, intonation, nPVI rhythm, energy arc)
      - DP-balanced chunking, followed tail, level rider, true-peak limiter, and punctuation-aware seam pauses

    Pass `quality="fast"` to run single-take (`B=1`) synthesis without downloading Whisper or wav2vec2 judges.
    """

    def __init__(
        self,
        repo_id_or_path: str | Path = DEFAULT_REPO_ID,
        *,
        base_model: str | Path | None = None,
        device: str | None = None,
        quality: QualityMode = "best",
        whisper_workers: int = 2,
        fast_loop: bool | None = None,
        capture_frames: int | None = None,
        token: str | None = None,
    ) -> None:
        if quality not in ("best", "fast"):
            raise ValueError(f"quality must be 'best' or 'fast', not {quality!r}")
        self.default_quality: QualityMode = quality
        self.whisper_workers = max(1, int(whisper_workers))
        self.model = SperoModel(
            repo_id_or_path,
            base_model=base_model,
            device=device,
            fast_loop=fast_loop,
            capture_frames=capture_frames,
            token=token,
        )
        self.model.load()
        self._backend: InProcessBackend | None = None
        self._scorer: DSel | None = None
        self._engine: Engine | None = None
        if quality == "best":
            self._ensure_engine()

    @property
    def sample_rate(self) -> int:
        return self.model.sample_rate

    @property
    def voices(self) -> tuple[str, ...]:
        return self.model.voices

    def _ensure_engine(self) -> Engine:
        if self._engine is None:
            dsel_device = "cuda" if self.model.device.startswith("cuda") else "cpu"
            self._scorer = DSel(workers=self.whisper_workers, device=dsel_device)
            self._scorer.load()
            self._backend = InProcessBackend(self.model)
            self._engine = Engine(self._backend, self._scorer)
        return self._engine

    @staticmethod
    def normalize(text: str) -> str:
        """Expand numbers, currencies, dates, times, abbreviations, and codes into spoken US English."""
        return normalise(text)

    def say(
        self,
        text: str,
        *,
        voice: str = "spero-f1",
        quality: QualityMode | None = None,
        seed: int = 0,
        normalize: bool = False,
        trim: bool = False,
        sample_rate: int = SAMPLE_RATE,
        path: str | Path | None = None,
    ) -> Speech:
        """Synthesise text into speech.

        Args:
            text: Input English text (plain prose, numbers, dates, multi-paragraph passages).
            voice: `"spero-f1"` (female) or `"spero-m1"` (male).
            quality: `"best"` (exact 6-take D-sel + prosody rerank) or `"fast"` (single-take).
            seed: Deterministic seed (`0` by default).
            normalize: If True, run the deterministic US English text normaliser on the whole input first.
                       Note: in `"best"` mode, Slot-5 automatically evaluates a normalised candidate whenever needed.
            trim: If True, omit leading and trailing silence padding.
            sample_rate: Output sample rate in Hz (native `24000`; resampled cleanly if another rate is requested).
            path: Optional output `.wav` path to save immediately.
        """
        mode = quality or self.default_quality
        if voice not in self.model.voices:
            raise ValueError(f"unknown voice {voice!r}; choose from {list(self.model.voices)}")
        rendered_text = normalise(text) if normalize else text
        if not rendered_text.strip():
            raise ValueError("input text is empty")

        if mode == "best":
            engine = self._ensure_engine()
            options = Options(
                n=6,
                seed=int(seed),
                max_chars=SERVED_MAX_CHARS,
                stop_early=False,
                final_check=False,
                balanced_chunks=True,
                spoken_budget=SERVED_SPOKEN_BUDGET,
                prosody_rerank=True,
                join=_production_join_settings(trim=trim),
            )
            result = engine.render(rendered_text, voice, options)
            audio = result.audio
            sr = result.sample_rate
            report: dict[str, Any] | None = result.report
        else:
            chunks = chunk_text(
                rendered_text,
                SERVED_MAX_CHARS,
                first_sentence_alone=False,
                balanced=True,
                spoken_budget=SERVED_SPOKEN_BUDGET,
            )
            joiner = Joiner(self.model.sample_rate, _production_join_settings(trim=trim))
            for idx, ch in enumerate(chunks):
                audios, sr, _ = self.model.render_many([ch.text], voice, seed=int(seed) + idx)
                joiner.add(audios[0], ch.boundary, label=f"c{idx}", text=ch.text)
            audio = joiner.finish()
            sr = self.model.sample_rate
            report = None

        if int(sample_rate) != sr:
            audio = resample(audio, sr, int(sample_rate))
            sr = int(sample_rate)

        speech = Speech(
            audio=np.asarray(audio, dtype=np.float32),
            sample_rate=sr,
            voice=voice,
            seed=int(seed),
            report=report,
        )
        if path is not None:
            speech.save(path)
        return speech

    def stream(
        self,
        text: str,
        *,
        voice: str = "spero-f1",
        seed: int = 0,
        normalize: bool = False,
        fitted_level: bool = True,
        sample_rate: int = SAMPLE_RATE,
    ) -> Iterator[Audio]:
        """Stream float32 audio chunks in real time (~150 ms time-to-first-audio on GPU)."""
        if voice not in self.model.voices:
            raise ValueError(f"unknown voice {voice!r}; choose from {list(self.model.voices)}")
        rendered_text = normalise(text) if normalize else text
        chunks = chunk_text(rendered_text, SERVED_MAX_CHARS, first_sentence_alone=True, balanced=False)
        for idx, ch in enumerate(chunks):
            q: queue.Queue[Audio | BaseException | None] = queue.Queue()
            cancel_flag = threading.Event()

            def _emit(piece: Audio, final: bool, _q: queue.Queue[Any] = q) -> None:
                if piece.size:
                    _q.put(piece)
                if final:
                    _q.put(None)

            def _worker(
                _text: str = ch.text,
                _seed: int = int(seed) + idx,
                _q: queue.Queue[Any] = q,
                _cancel: threading.Event = cancel_flag,
            ) -> None:
                try:
                    self.model.stream_take(
                        _text,
                        voice,
                        _emit,
                        seed=_seed,
                        fitted_level=fitted_level,
                        cancelled=_cancel.is_set,
                    )
                except BaseException as exc:
                    _q.put(exc)

            t = threading.Thread(target=_worker, name="spero-stream", daemon=True)
            t.start()
            try:
                while True:
                    item = q.get()
                    if item is None:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    out = (
                        resample(item, self.model.sample_rate, int(sample_rate))
                        if int(sample_rate) != self.model.sample_rate
                        else item
                    )
                    yield np.asarray(out, dtype=np.float32)
            finally:
                cancel_flag.set()
                t.join(timeout=10.0)

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None

    def __enter__(self) -> SperoTTS:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
