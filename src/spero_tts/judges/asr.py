"""Transcripts with word timestamps for the defect layer (docs/ruler-design.md §5, ASR checks).

Two recognisers, each with one fixed recipe so that a transcript is a measurement and not a sample:

- **whisper** (the scorer): faster-whisper large-v3, English, a single temperature of 0 (no fallback to sampling),
  beam 5, word timestamps, no VAD filter (a VAD would cut the very pauses, babble and runaways the defect layer
  looks for) and no conditioning on earlier text (which lets one mistake propagate). float16 on CUDA, int8 on CPU.
- **ctc** (the verbatim second opinion): wav2vec2-large-960h-lv60-self (Apache-2.0) with greedy CTC decoding and no
  language model. Whisper's language model writes the sentence it expects: measured on judge-train clips with a
  word spliced out or a phrase repeated, it restored the missing word or dropped the repeat in most cases. A CTC
  model spells out what was said, repeats and gaps included, at the cost of misspelling names. It needs the
  `judges` extra (torch, transformers); Whisper needs the `asr` extra.
- **parakeet** (D-gate's recogniser, ruler v3): a second ASR family in place of Whisper, so the gate does not share
  the selection side's blind spots (`docs/ruler-v3.md` §3). NVIDIA Parakeet-TDT 0.6B v3
  (`nvidia/parakeet-tdt-0.6b-v3` @ `541d1f99`, CC-BY-4.0 per its model card and repo licence tag, checked
  2026-10-10), a FastConformer encoder with a token-and-duration transducer, run by transformers' `ParakeetForTDT`
  with greedy decoding in float32. Words are its SentencePiece tokens grouped at word starts, timed by the decoder's
  frame pointer (80 ms frames) and the predicted durations (`tdt_words`); punctuation and casing are the model's.
  v2 (English only, the draft's proposal) ships only a `.nemo` file and would need NeMo; v3 ships transformers
  weights, is the same architecture and size, and needs nothing beyond the `judges` extra. Its probabilities are on
  its own scale: D-gate never compares them with Whisper's bounds.

**Forced alignment of the reference** (`ReferenceAligner`, defect layer version 2). A greedy CTC transcript still
loses a word that is missing when a neighbouring word is misspelt, and it scores nothing per word. So the same CTC
forward pass also aligns the prompt itself to the posteriors with a Viterbi path (`ctc_forced_path`, the CTC
topology of torchaudio's `forced_align`, written in numpy so it runs anywhere and extended with two unit kinds):

- Every word of the prompt must be placed: a word the audio lacks is squeezed into a few frames where the model
  hears something else, so its letters' posteriors are tiny (`AlignedWord.score`).
- An optional filler between words (and at both ends) takes speech the prompt does not contain at a fixed cost per
  frame; the letters it takes are `unexplained` (a repeat, an insertion, babble, a runaway).
- Tokens whose spoken form the text does not fix (digits, symbols, acronyms, titles, units) are wildcards that accept
  any letters and are never scored.
- The reading aligned is the prompt's variant (`spero.text.variants`) that best matches the greedy transcript; when
  several tie, all are aligned and the one with the highest path likelihood wins.

Audio is decoded with `spero.audio.io` and resampled to 16 kHz with its Kaiser FIR, never by the model's own loader,
so the same file gives the same features everywhere. Transcripts are cached in a JSONL file keyed by the audio's
SHA-256 and every setting that can change the output (model, device, compute type, decoding options, library
version), so re-running a manifest costs nothing and a changed recipe never reads a stale transcript. Alignments are
keyed by the prompt text as well.

Run over a manifest on the devbox:

    uv run python -m spero.judges.asr out/defects/clips.jsonl out/defects/transcripts.jsonl --workers 4
    uv run python -m spero.judges.asr out/defects/clips.jsonl out/defects/verbatim.jsonl --engine ctc
    uv run python -m spero.judges.asr out/defects/clips.jsonl out/defects/aligned.jsonl --engine align
    uv run python -m spero.judges.asr out/defects/clips.jsonl out/defects/parakeet.jsonl --engine parakeet

The `align` engine needs each manifest record's prompt under `text` and writes the CTC transcript and the alignment.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import math
import os
import re
import sys
import threading
import time
import unicodedata
import warnings
import wave
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Generic, Literal, Protocol, TypeVar

import numpy as np
import numpy.typing as npt
import orjson

from spero_tts.audio.io import Audio, as_mono, load_audio, resample
from spero_tts.text.scoring import normalize_for_scoring, score
from spero_tts.text.variants import reference_variants, score_best

__all__ = [
    "ASR_SAMPLE_RATE",
    "DEFAULT_MODEL",
    "GATE_LICENCE",
    "GATE_MODEL",
    "GATE_REVISION",
    "GRANITE_CTC_FRAME_S",
    "GRANITE_CTC_MODEL",
    "LONG_CLIP_MAX_WINDOW_S",
    "LONG_CLIP_OVERLAP_S",
    "ODESA_MINI_DTYPE",
    "ODESA_MINI_MODEL",
    "VERBATIM_MODEL",
    "AcousticPmiResult",
    "AlignedClip",
    "AlignedWord",
    "AlignmentCache",
    "GraniteCtcAligner",
    "OdesaMiniTranscriber",
    "Posteriors",
    "ReferenceAligner",
    "ReferenceAlignment",
    "Transcriber",
    "Transcript",
    "TranscriptCache",
    "Word",
    "acoustic_pmi_from_logprobs",
    "align_best_reading",
    "align_manifest",
    "align_reference",
    "audio_sha256",
    "ctc_forced_path",
    "ctc_greedy_words",
    "ctc_subword_greedy_words",
    "find_pause_split",
    "merge_window_words",
    "plan_overlap_windows",
    "read_alignments",
    "reading_tokens",
    "score_acoustic_pmi",
    "tdt_words",
    "transcribe_manifest",
    "transcribe_windowed",
]

ASR_SAMPLE_RATE = 16000
DEFAULT_MODEL = "large-v3"
DEFAULT_BEAM = 5
VERBATIM_MODEL = "facebook/wav2vec2-large-960h-lv60-self"
VERBATIM_REVISION = "54074b1c16f4de6a5ad59affb4caa8f2ea03a119"
CTC_FRAME_S = 0.02
"""wav2vec2's convolutional front end strides 320 samples at 16 kHz."""
GATE_MODEL = "nvidia/parakeet-tdt-0.6b-v3"
GATE_REVISION = "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"
GATE_LICENCE = "CC-BY-4.0"
TDT_FRAME_S = 0.08
"""Parakeet's encoder frame: a 10 ms feature hop times its 8x subsampling."""
ODESA_MINI_MODEL = "odesa-1-mini"
ODESA_MINI_DTYPE = "bfloat16"
"""Lossless BF16 is mandatory for odesa-1-mini (FP8 drifts +2.60 pp WER from premature EOS on Blackwell)."""
ODESA_MINI_URL_ENV = "ODESA_MINI_URL"
GRANITE_CTC_MODEL = "ibm-granite/granite-speech-5.0-470m-turboctc"
GRANITE_CTC_FRAME_S = 0.08
LONG_CLIP_MAX_WINDOW_S = 25.0
LONG_CLIP_OVERLAP_S = 2.0
WORD_START = "\N{LOWER ONE EIGHTH BLOCK}"
"""SentencePiece's word-start marker (U+2581)."""

Engine = Literal["whisper", "ctc", "parakeet", "odesa-mini", "granite-ctc"]
AUDIO_KEYS = ("audio", "audio_path", "audio_uri", "path")


@dataclass(frozen=True, slots=True)
class Word:
    """One recognised word with its time span in seconds and probability (Whisper: cross-attention alignment and
    token probability; CTC: first to last emitting frame and mean posterior of its characters)."""

    text: str
    start: float
    end: float
    probability: float


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    words: tuple[Word, ...]
    language: str
    duration_s: float
    audio_sha256: str
    key: str
    """Cache key: SHA-256 of the audio digest and the decoding settings."""

    def to_json(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "audio_sha256": self.audio_sha256,
            "text": self.text,
            "language": self.language,
            "duration_s": self.duration_s,
            "words": [[w.text, w.start, w.end, w.probability] for w in self.words],
        }

    @classmethod
    def from_json(cls, record: dict[str, Any]) -> Transcript:
        return cls(
            text=str(record["text"]),
            words=tuple(Word(str(t), float(s), float(e), float(p)) for t, s, e, p in record["words"]),
            language=str(record["language"]),
            duration_s=float(record["duration_s"]),
            audio_sha256=str(record["audio_sha256"]),
            key=str(record["key"]),
        )


def audio_sha256(source: Path | bytes | npt.ArrayLike, sr: int | None = None) -> str:
    """SHA-256 of a file's bytes, or of float32 mono PCM plus its sample rate for an in-memory array.

    A file and the array decoded from it have different digests; a manifest always hashes files.
    """
    if isinstance(source, Path):
        return hashlib.sha256(source.read_bytes()).hexdigest()
    if isinstance(source, bytes):
        return hashlib.sha256(source).hexdigest()
    if sr is None:
        raise ValueError("an in-memory array needs its sample rate")
    digest = hashlib.sha256(np.ascontiguousarray(as_mono(source), dtype="<f4").tobytes())
    digest.update(f"|sr={sr}".encode())
    return digest.hexdigest()


class _Keyed(Protocol):
    @property
    def key(self) -> str: ...

    def to_json(self) -> dict[str, Any]: ...


T = TypeVar("T", bound="_Keyed")


class _JsonlCache(Generic[T]):
    """Append-only JSONL of items with a `key`. Safe to share between threads of one process."""

    def __init__(self, path: Path, parse: Callable[[dict[str, Any]], T]) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._items: dict[str, T] = {}
        if path.is_file():
            with path.open("rb") as handle:
                for line in handle:
                    if line.strip():
                        try:
                            item = parse(orjson.loads(line))
                        except (orjson.JSONDecodeError, KeyError, TypeError, ValueError):
                            continue  # a line cut short by an interrupted run
                        self._items[item.key] = item

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: str) -> T | None:
        return self._items.get(key)

    def put(self, item: T) -> None:
        with self._lock:
            if item.key in self._items:
                return
            self._items[item.key] = item
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("ab") as handle:
                handle.write(orjson.dumps(item.to_json()) + b"\n")


class TranscriptCache(_JsonlCache[Transcript]):
    """Append-only JSONL of transcripts, keyed by `Transcript.key`. Safe to share between threads of one process."""

    def __init__(self, path: Path) -> None:
        super().__init__(path, Transcript.from_json)


class Backend(Protocol):
    """What the Transcriber needs from a recogniser: 16 kHz float32 mono in, (words, text, language) out."""

    def __call__(self, audio_16k: Audio) -> tuple[list[Word], str, str]: ...


def _reject_fp8(value: str | None) -> None:
    """Explicitly refuse FP8 quantization for `odesa-mini` with a warning (prevents +2.60 pp Blackwell WER drift)."""
    if value is None:
        return
    norm = value.strip().lower()
    if any(tag in norm for tag in ("fp8", "float8", "e4m3", "e5m2")):
        message = (
            f"odesa-mini refuses FP8 quantization ({value!r}): FP8 causes +2.60 pp premature-EOS WER drift on "
            "Blackwell. Use lossless bfloat16 instead."
        )
        warnings.warn(message, UserWarning, stacklevel=3)
        raise ValueError(message)


def _default_device(engine: Engine = "whisper") -> tuple[str, str]:
    """CUDA when the engine's own runtime sees a GPU: CTranslate2 for Whisper, torch for torch-backed engines."""
    try:
        if engine == "odesa-mini":
            import torch

            if torch.cuda.is_available():
                return "cuda", ODESA_MINI_DTYPE
            return "cpu", ODESA_MINI_DTYPE
        if engine in ("ctc", "parakeet", "granite-ctc"):
            import torch

            if torch.cuda.is_available():
                return "cuda", "bfloat16" if engine == "granite-ctc" else "float16"
        else:
            import ctranslate2  # type: ignore[import-untyped]

            if int(ctranslate2.get_cuda_device_count()) > 0:
                return "cuda", "float16"
    except (ImportError, RuntimeError):
        pass
    return ("cpu", ODESA_MINI_DTYPE) if engine == "odesa-mini" else ("cpu", "int8")


def _library_version(engine: Engine) -> str:
    try:
        if engine == "whisper":
            from faster_whisper.version import __version__  # type: ignore[import-untyped]
        elif engine == "odesa-mini":
            try:
                from transformers import __version__
            except ImportError:
                from httpx import __version__
        else:
            from transformers import __version__
    except ImportError:
        return "unavailable"
    return str(__version__)


# Pause-safe overlap windowing for long clips (eliminates mid-word hard chops at 30.0 s)


def find_pause_split(
    audio_16k: Audio,
    target_s: float,
    *,
    sr: int = ASR_SAMPLE_RATE,
    search_s: float = 2.0,
    frame_ms: float = 20.0,
) -> float:
    """Find the quietest energy midpoint within `[target_s - search_s, target_s + search_s]` so long-clip window
    boundaries fall inside pauses rather than mid-word."""
    duration_s = audio_16k.size / sr
    if duration_s <= 0.0:
        return 0.0
    lo_s = max(0.0, target_s - search_s)
    hi_s = min(duration_s, target_s + search_s)
    lo = round(lo_s * sr)
    hi = round(hi_s * sr)
    frame = max(1, round(frame_ms * sr / 1000.0))
    if hi - lo < frame:
        return max(0.0, min(duration_s, target_s))
    segment = audio_16k[lo:hi].astype(np.float64)
    n_frames = segment.size // frame
    if n_frames == 0:
        return max(0.0, min(duration_s, target_s))
    trimmed = segment[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(trimmed**2, axis=1))
    # Smooth over 3 frames (60 ms) to favour real pauses over single-sample zero crossings
    if n_frames >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        rms = np.convolve(rms, kernel, mode="same")
    # Small distance tie-breaker so among equally silent frames we pick the centre of the pause closest to target_s
    centers = lo_s + (np.arange(n_frames) + 0.5) * frame / sr
    min_rms = float(np.min(rms))
    near_min = np.flatnonzero(rms <= min_rms + 1e-4)
    if near_min.size > 0:
        best_idx = int(near_min[int(np.argmin(np.abs(centers[near_min] - target_s)))])
    else:
        best_idx = int(np.argmin(rms))
    return float(centers[best_idx])


def plan_overlap_windows(
    audio_16k: Audio,
    *,
    sr: int = ASR_SAMPLE_RATE,
    max_window_s: float = LONG_CLIP_MAX_WINDOW_S,
    overlap_s: float = LONG_CLIP_OVERLAP_S,
    pause_search_s: float = 2.0,
) -> list[tuple[float, float]]:
    """Plan pause-safe overlapping `(start_s, end_s)` windows covering `audio_16k`.

    Clips at or below `max_window_s` return one untouched window `[(0.0, duration_s)]`. Longer clips place each
    boundary at the quietest pause near `start + max_window_s - overlap_s / 2` with `overlap_s` seconds of overlap
    so adjacent windows share context and never chop words in half.
    """
    if max_window_s <= 0.0:
        raise ValueError("max_window_s must be positive")
    if overlap_s < 0.0 or overlap_s >= max_window_s:
        raise ValueError("overlap_s must satisfy 0 <= overlap_s < max_window_s")
    duration_s = audio_16k.size / sr
    if duration_s <= max_window_s:
        return [(0.0, duration_s)]
    half = 0.5 * overlap_s
    min_step = max(1.0, max_window_s - overlap_s - pause_search_s)
    windows: list[tuple[float, float]] = []
    start_s = 0.0
    while start_s < duration_s:
        if duration_s - start_s <= max_window_s + 1e-6:
            windows.append((round(start_s, 3), round(duration_s, 3)))
            break
        nominal_split = start_s + max_window_s - half
        search = min(pause_search_s, max(0.0, max_window_s - overlap_s - 0.5) * 0.25, max(0.5, overlap_s))
        split_s = find_pause_split(audio_16k, nominal_split, sr=sr, search_s=search)
        # Keep window <= max_window_s and guarantee forward progress
        split_s = min(split_s, start_s + max_window_s - half)
        split_s = max(split_s, start_s + min_step * 0.5 + half)
        end_s = min(duration_s, split_s + half)
        windows.append((round(start_s, 3), round(end_s, 3)))
        next_start = max(start_s + 0.5, split_s - half)
        if next_start <= start_s:
            next_start = start_s + max(1.0, max_window_s - overlap_s)
        start_s = next_start
    return windows


def _norm_word(text: str) -> str:
    return normalize_for_scoring(text).strip()


def merge_window_words(window_results: Sequence[tuple[float, float, Sequence[Word]]]) -> tuple[list[Word], str]:
    """Merge per-window `(win_start_s, win_end_s, local_words)` into one deduplicated word timeline.

    In each overlap zone `[next_start, prev_end]`, aligns matching words across adjacent windows so words repeated in
    the overlap appear once without duplication or mid-word truncation; falls back cleanly to splitting at the overlap
    midpoint when the two windows share no matching words inside the overlap.
    """
    if not window_results:
        return [], ""
    merged: list[Word] = []
    prev_end = -math.inf
    for idx, (win_start, win_end, local_words) in enumerate(window_results):
        shifted = [
            Word(w.text, round(win_start + w.start, 3), round(win_start + w.end, 3), w.probability) for w in local_words
        ]
        if idx == 0 or not merged:
            merged.extend(shifted)
            prev_end = win_end
            continue
        if win_start >= prev_end or not shifted:
            merged.extend(shifted)
            prev_end = max(prev_end, win_end)
            continue
        mid = 0.5 * (win_start + prev_end)
        # Candidate indices in the overlap region [win_start - 0.15, prev_end + 0.15]
        ov_lo, ov_hi = win_start - 0.15, prev_end + 0.15
        tail_idxs = [i for i, w in enumerate(merged) if 0.5 * (w.start + w.end) >= ov_lo]
        head_idxs = [j for j, w in enumerate(shifted) if 0.5 * (w.start + w.end) <= ov_hi]

        # Look for the best matching word anchor in the overlap (preferring longer matching run & proximity to midpoint)
        best_anchor: tuple[int, float, int, int] | None = None
        tail_norms = [_norm_word(merged[i].text) for i in tail_idxs]
        head_norms = [_norm_word(shifted[j].text) for j in head_idxs]
        for ti_pos, ti in enumerate(tail_idxs):
            tn = tail_norms[ti_pos]
            if not tn:
                continue
            t_center = 0.5 * (merged[ti].start + merged[ti].end)
            for hj_pos, hj in enumerate(head_idxs):
                if head_norms[hj_pos] != tn:
                    continue
                h_center = 0.5 * (shifted[hj].start + shifted[hj].end)
                if abs(t_center - h_center) > max(1.0, (prev_end - win_start) * 0.75):
                    continue
                run = 1
                while (
                    ti_pos + run < len(tail_idxs)
                    and hj_pos + run < len(head_idxs)
                    and tail_norms[ti_pos + run] == head_norms[hj_pos + run]
                    and tail_norms[ti_pos + run] != ""
                ):
                    run += 1
                dist_mid = abs(0.5 * (t_center + h_center) - mid)
                score_key = (run, -dist_mid, ti, hj)
                if best_anchor is None or score_key[:2] > best_anchor[:2]:
                    best_anchor = (run, -dist_mid, ti, hj)

        if best_anchor is not None:
            _, _, cut_prev, cut_next = best_anchor
            merged = merged[: cut_prev + 1] + shifted[cut_next + 1 :]
        else:
            merged = [w for w in merged if 0.5 * (w.start + w.end) < mid] + [
                w for w in shifted if 0.5 * (w.start + w.end) >= mid
            ]
        prev_end = max(prev_end, win_end)
    return merged, " ".join(w.text for w in merged if w.text)


def transcribe_windowed(
    backend: Backend,
    audio_16k: Audio,
    *,
    sr: int = ASR_SAMPLE_RATE,
    max_window_s: float = LONG_CLIP_MAX_WINDOW_S,
    overlap_s: float = LONG_CLIP_OVERLAP_S,
) -> tuple[list[Word], str, str]:
    """Run `backend` over `audio_16k`, using pause-safe overlap windowing when `duration > max_window_s`."""
    windows = plan_overlap_windows(audio_16k, sr=sr, max_window_s=max_window_s, overlap_s=overlap_s)
    if len(windows) == 1:
        return backend(audio_16k)
    collected: list[tuple[float, float, Sequence[Word]]] = []
    language = "en"
    for start_s, end_s in windows:
        lo = round(start_s * sr)
        hi = min(audio_16k.size, round(end_s * sr))
        if hi <= lo:
            continue
        words, text, lang = backend(audio_16k[lo:hi])
        if not words and text.strip():
            words = _words_from_text(text, (hi - lo) / sr)
        collected.append((start_s, end_s, words))
        if lang:
            language = lang
    merged_words, merged_text = merge_window_words(collected)
    return merged_words, merged_text, language


class Transcriber:
    """One recogniser with the defect layer's fixed recipe, an optional cache and a threaded batch helper.

    The model loads on first use. For Whisper, `workers` sets CTranslate2's `num_workers`, the number of model
    replicas that can decode at once when `transcribe_many` calls from several threads (about 3 GB of GPU memory each
    for large-v3 in float16; 4 was fastest on the A100). The CTC model is one replica; threads then overlap audio
    decoding with its forward passes. `backend` replaces the model, for tests.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        engine: Engine = "whisper",
        device: str | None = None,
        compute_type: str | None = None,
        beam_size: int = DEFAULT_BEAM,
        workers: int = 1,
        cache: TranscriptCache | Path | None = None,
        backend: Backend | None = None,
        max_window_s: float | None = None,
        overlap_s: float = LONG_CLIP_OVERLAP_S,
        endpoint: str | None = None,
        api_key: str | None = None,
        http_transport: Any = None,
    ) -> None:
        if engine == "odesa-mini":
            _reject_fp8(compute_type)
        if device is None:
            device, default_compute = _default_device(engine)
        else:
            default_compute = ODESA_MINI_DTYPE if engine == "odesa-mini" else _compute_for(device)
        self.engine: Engine = engine
        default_models: dict[Engine, str] = {
            "whisper": DEFAULT_MODEL,
            "ctc": VERBATIM_MODEL,
            "parakeet": GATE_MODEL,
            "odesa-mini": ODESA_MINI_MODEL,
            "granite-ctc": GRANITE_CTC_MODEL,
        }
        self.model = model or default_models[engine]
        self.device = device
        self.compute_type = compute_type or default_compute
        if self.engine == "odesa-mini":
            _reject_fp8(self.compute_type)
        self.beam_size = beam_size
        self.workers = max(1, workers)
        self.cache = TranscriptCache(cache) if isinstance(cache, Path) else cache
        self._is_custom_backend = backend is not None
        self._backend = backend
        self.max_window_s: float | None = (
            LONG_CLIP_MAX_WINDOW_S if (max_window_s is None and engine == "odesa-mini") else max_window_s
        )
        self.overlap_s: float = float(overlap_s)
        self.endpoint: str | None = endpoint
        self.api_key: str | None = api_key
        self._http_transport: Any = http_transport
        self._load_lock = threading.Lock()

    @property
    def settings(self) -> dict[str, Any]:
        """Everything that can change a transcript; part of the cache key.

        Stable before and after `.load()` because custom-backend status is latched in `__init__`.
        """
        library = "custom-backend" if self._is_custom_backend else _library_version(self.engine)
        if self.engine == "ctc":
            out = _ctc_settings(self.model, self.device, library)
        elif self.engine == "granite-ctc":
            out = _granite_ctc_settings(self.model, self.device, library)
        elif self.engine == "odesa-mini":
            out = {
                "engine": "odesa-mini",
                "model": self.model,
                "device": self.device,
                "dtype": self.compute_type,
                "temperature": 0.0,
                "endpoint_mode": "http" if (self.endpoint or os.environ.get(ODESA_MINI_URL_ENV)) else "hf-bf16",
                "resampler": "spero.audio.io.resample/16000",
                "library": library,
            }
        elif self.engine == "parakeet":
            out = {
                "engine": "parakeet",
                "model": self.model,
                "revision": GATE_REVISION if self.model == GATE_MODEL else None,
                "device": self.device,
                "dtype": "float32",
                "decoding": "greedy TDT (transformers ParakeetForTDT.generate), words at SentencePiece word starts",
                "frame_s": TDT_FRAME_S,
                "resampler": "spero.audio.io.resample/16000",
                "transformers": library,
            }
        else:
            out = {
                "model": self.model,
                "device": self.device,
                "compute_type": self.compute_type,
                "language": "en",
                "task": "transcribe",
                "temperature": 0.0,
                "beam_size": self.beam_size,
                "word_timestamps": True,
                "vad_filter": False,
                "condition_on_previous_text": False,
                "resampler": "spero.audio.io.resample/16000",
                "faster_whisper": library,
            }
        if self.max_window_s is not None:
            out["max_window_s"] = self.max_window_s
            out["overlap_s"] = self.overlap_s
        return out

    def key(self, digest: str) -> str:
        settings = orjson.dumps(self.settings, option=orjson.OPT_SORT_KEYS)
        return hashlib.sha256(digest.encode() + b"|" + settings).hexdigest()

    def load(self) -> None:
        """Load the model now rather than on the first clip."""
        self._get_backend()

    def _get_backend(self) -> Backend:
        with self._load_lock:
            if self._backend is None:
                if self.engine == "ctc":
                    revision = VERBATIM_REVISION if self.model == VERBATIM_MODEL else None
                    self._backend = _Wav2Vec2Ctc(self.model, revision, self.device)
                elif self.engine == "granite-ctc":
                    self._backend = _GraniteCtc(self.model, self.device)
                elif self.engine == "odesa-mini":
                    endpoint = self.endpoint or os.environ.get(ODESA_MINI_URL_ENV)
                    self._backend = _OdesaMiniBackend(
                        self.model,
                        self.device,
                        dtype=self.compute_type,
                        endpoint=endpoint,
                        api_key=self.api_key,
                        transport=self._http_transport,
                    )
                elif self.engine == "parakeet":
                    revision = GATE_REVISION if self.model == GATE_MODEL else None
                    self._backend = _ParakeetTdt(self.model, revision, self.device)
                else:
                    self._backend = _FasterWhisper(
                        self.model, self.device, self.compute_type, self.beam_size, self.workers
                    )
            return self._backend

    def transcribe(self, source: Path | str | npt.ArrayLike, sr: int | None = None) -> Transcript:
        """Transcribe a file (any format `load_audio` reads) or an array at sample rate `sr`."""
        if isinstance(source, str | Path):
            raw = Path(source).read_bytes()
            digest = audio_sha256(raw)
            cached = self._cached(digest)
            if cached is not None:
                return cached
            audio, rate = load_audio(raw)
        else:
            if sr is None:
                raise ValueError("an in-memory array needs its sample rate")
            audio, rate = as_mono(source), sr
            digest = audio_sha256(audio, rate)
            cached = self._cached(digest)
            if cached is not None:
                return cached
        audio_16k = resample(audio, rate, ASR_SAMPLE_RATE)
        backend = self._get_backend()
        if self.max_window_s is not None and (audio_16k.size / ASR_SAMPLE_RATE) > self.max_window_s:
            words, text, language = transcribe_windowed(
                backend, audio_16k, max_window_s=self.max_window_s, overlap_s=self.overlap_s
            )
        else:
            words, text, language = backend(audio_16k)
        item = Transcript(
            text=text,
            words=tuple(words),
            language=language,
            duration_s=audio.size / rate,
            audio_sha256=digest,
            key=self.key(digest),
        )
        if self.cache is not None:
            self.cache.put(item)
        return item

    def _cached(self, digest: str) -> Transcript | None:
        return None if self.cache is None else self.cache.get(self.key(digest))

    def transcribe_many(self, sources: Sequence[Path | str], *, threads: int | None = None) -> list[Transcript]:
        """Transcribe files concurrently (default: one thread per model replica), keeping the input order."""
        if not sources:
            return []
        self._get_backend()  # load once, before the threads start
        with ThreadPoolExecutor(max_workers=threads or self.workers) as pool:
            return list(pool.map(self.transcribe, sources))


def _compute_for(device: str) -> str:
    return "float16" if device == "cuda" else "int8"


class _FasterWhisper:
    _PREPEND_PUNCT = "\"'\u201c\u00bf([{-"
    _APPEND_PUNCT = "\"'.\u3002,\uff0c!\uff01?\uff1f:\uff1a\u201d)]}\u3001"

    def __init__(self, model: str, device: str, compute_type: str, beam_size: int, workers: int) -> None:
        from faster_whisper import WhisperModel  # type: ignore[import-untyped]

        self.beam_size = beam_size
        self.workers = max(1, int(workers))
        self.model = WhisperModel(model, device=device, compute_type=compute_type, num_workers=self.workers)

    def __call__(self, audio_16k: Audio) -> tuple[list[Word], str, str]:
        """Words with times, the text and the language. faster-whisper 1.2.1's word alignment raises IndexError when
        its DTW path for a segment is empty (`find_alignment`: `time_indices[jumps]` on an empty array), which happens
        to a few long renders whatever the model (2026-10-12: one of about 2,700 dev-long renders, the same render
        every time). Only then is the audio given again with `FALLBACK_PADS_S` of silence at its end, which moves the
        last window; the times stay on the original timeline, and every render that transcribed before reads the same
        (decision #72)."""
        error: IndexError | None = None
        for pad_s in (0.0, *FALLBACK_PADS_S):
            padded = audio_16k if pad_s == 0 else np.pad(audio_16k, (0, round(pad_s * ASR_SAMPLE_RATE)))
            try:
                return self._once(padded)
            except IndexError as caught:  # the alignment bug above; anything else propagates
                error = caught
                print(f"asr: faster-whisper word alignment failed with {pad_s:g} s of trailing silence: {caught}",
                      file=sys.stderr, flush=True)  # fmt: skip
        assert error is not None
        raise error

    def _once(self, audio_16k: Audio) -> tuple[list[Word], str, str]:
        segments, info = self.model.transcribe(
            audio_16k,
            language="en",
            task="transcribe",
            beam_size=self.beam_size,
            temperature=0.0,
            word_timestamps=True,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        words: list[Word] = []
        texts: list[str] = []
        for segment in segments:
            texts.append(str(segment.text).strip())
            for w in segment.words or ():
                text = str(w.word).strip()
                if text:
                    words.append(Word(text, round(float(w.start), 3), round(float(w.end), 3), float(w.probability)))
        return words, " ".join(t for t in texts if t), str(info.language)

    def _batch_sub(
        self, items: list[tuple[Audio, npt.NDArray[np.floating[Any]], int]]
    ) -> list[tuple[list[Word], str, str]]:
        """Run one batched CTranslate2 encode + beam-5 generate + DTW word alignment on single-window (<=30 s) clips."""
        import ctranslate2
        import faster_whisper.transcribe as fwt  # type: ignore[import-untyped]

        wm = self.model
        padded = [fwt.pad_or_trim(feat, wm.feature_extractor.nb_max_frames) for _, feat, _ in items]
        num_frames_list = [nb for _, _, nb in items]
        batch_feats = np.stack(padded, axis=0)
        encoder_out = wm.model.encode(ctranslate2.StorageView.from_array(batch_feats))

        tokenizer = fwt.Tokenizer(wm.hf_tokenizer, wm.model.is_multilingual, task="transcribe", language="en")
        prompt = wm.get_prompt(tokenizer, previous_tokens=[], without_timestamps=False, prefix=None)
        suppressed = fwt.get_suppressed_tokens(tokenizer, (-1,))
        max_initial_timestamp_index = round(1.0 / wm.time_precision)
        results = wm.model.generate(
            encoder_out,
            [prompt] * len(items),
            beam_size=self.beam_size,
            patience=1.0,
            length_penalty=1.0,
            max_length=wm.max_length,
            suppress_blank=True,
            suppress_tokens=suppressed,
            return_scores=True,
            return_no_speech_prob=True,
            sampling_temperature=0.0,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            max_initial_timestamp_index=max_initial_timestamp_index,
        )

        # Split timestamps per clip using faster_whisper's own splitter, respecting no_speech silence skips.
        per_clip_segs: list[list[dict[str, Any]]] = []
        per_clip_subtokens: list[list[list[int]]] = []
        flat_tokens_batch: list[list[int]] = []
        for res, nb in zip(results, num_frames_list, strict=True):
            tokens = list(res.sequences_ids[0])
            seq_len = len(tokens)
            avg_logprob = float(res.scores[0]) / (seq_len + 1) if res.scores else 0.0
            no_speech_prob = float(getattr(res, "no_speech_prob", 0.0))
            if no_speech_prob > 0.6 and avg_logprob < -1.0:
                per_clip_segs.append([])
                per_clip_subtokens.append([])
                flat_tokens_batch.append([])
                continue
            segment_duration = nb * wm.feature_extractor.time_per_frame
            segs, _, _ = wm._split_segments_by_timestamps(
                tokenizer=tokenizer,
                tokens=tokens,
                time_offset=0.0,
                segment_size=nb,
                segment_duration=segment_duration,
                seek=0,
            )
            sub_toks = [[t for t in s["tokens"] if t < tokenizer.eot] for s in segs]
            flat = [t for sub in sub_toks for t in sub]
            per_clip_segs.append(segs)
            per_clip_subtokens.append(sub_toks)
            flat_tokens_batch.append(flat)

        # Single batched CTranslate2 alignment across all clips in the sub-batch!
        try:
            align_results = wm.model.align(
                encoder_out,
                tokenizer.sot_sequence,
                flat_tokens_batch,
                num_frames_list,
                median_filter_width=7,
            )
        except IndexError:
            return [self(a) for a, _, _ in items]

        outputs: list[tuple[list[Word], str, str]] = []
        sentence_end_marks = ".\u3002!\uff01?\uff1f"
        for (audio_16k, _, _), segs, sub_toks, flat_tokens, al_res in zip(
            items, per_clip_segs, per_clip_subtokens, flat_tokens_batch, align_results, strict=True
        ):
            if not segs or not flat_tokens:
                outputs.append(([], "", "en"))
                continue
            try:
                words_raw, word_tokens = tokenizer.split_to_word_tokens([*flat_tokens, tokenizer.eot])
                if len(word_tokens) <= 1:
                    outputs.append(([], "", "en"))
                    continue
                word_boundaries = np.pad(np.cumsum([len(t) for t in word_tokens[:-1]]), (1, 0))
                if len(word_boundaries) <= 1:
                    outputs.append(([], "", "en"))
                    continue
                text_token_probs = al_res.text_token_probs
                alignments_pairs = al_res.alignments
                text_indices = np.array([pair[0] for pair in alignments_pairs])
                time_indices = np.array([pair[1] for pair in alignments_pairs])
                jumps = np.pad(np.diff(text_indices), (1, 0), constant_values=1).astype(bool)
                jump_times = time_indices[jumps] / wm.tokens_per_second
                start_times = jump_times[word_boundaries[:-1]]
                end_times = jump_times[word_boundaries[1:]]
                word_probs = [float(np.mean(text_token_probs[j:k])) for j, k in pairwise(word_boundaries)]
                alignment = [
                    dict(word=w, tokens=t, start=float(s), end=float(e), probability=p)
                    for w, t, s, e, p in zip(
                        words_raw[:-1], word_tokens[:-1], start_times, end_times, word_probs, strict=True
                    )
                ]
                word_durations = np.array([w["end"] - w["start"] for w in alignment])
                word_durations = word_durations[word_durations.nonzero()]
                median_duration = float(np.median(word_durations)) if len(word_durations) > 0 else 0.0
                median_duration = min(0.7, median_duration)
                max_duration = median_duration * 2.0
                if len(word_durations) > 0:
                    for j in range(1, len(alignment)):
                        if alignment[j]["end"] - alignment[j]["start"] > max_duration:
                            if alignment[j]["word"] in sentence_end_marks:
                                alignment[j]["end"] = alignment[j]["start"] + max_duration
                            elif alignment[j - 1]["word"] in sentence_end_marks:
                                alignment[j]["start"] = alignment[j]["end"] - max_duration
                fwt.merge_punctuations(alignment, self._PREPEND_PUNCT, self._APPEND_PUNCT)

                # Independent per-clip `last_speech_timestamp = 0.0` (exact parity with `WhisperModel.transcribe`).
                last_speech_timestamp = 0.0
                word_index = 0
                out_words: list[Word] = []
                out_texts: list[str] = []
                for subsegment, seg_toks in zip(segs, sub_toks, strict=True):
                    saved_tokens = 0
                    sub_words: list[dict[str, Any]] = []
                    while word_index < len(alignment) and saved_tokens < len(seg_toks):
                        timing = alignment[word_index]
                        if timing["word"]:
                            sub_words.append(
                                dict(
                                    word=timing["word"],
                                    start=round(float(timing["start"]), 2),
                                    end=round(float(timing["end"]), 2),
                                    probability=float(timing["probability"]),
                                )
                            )
                        saved_tokens += len(timing["tokens"])
                        word_index += 1
                    if sub_words:
                        if sub_words[0]["end"] - last_speech_timestamp > median_duration * 4 and (
                            sub_words[0]["end"] - sub_words[0]["start"] > max_duration
                            or (len(sub_words) > 1 and sub_words[1]["end"] - sub_words[0]["start"] > max_duration * 2)
                        ):
                            if len(sub_words) > 1 and sub_words[1]["end"] - sub_words[1]["start"] > max_duration:
                                boundary = max(sub_words[1]["end"] / 2, sub_words[1]["end"] - max_duration)
                                sub_words[0]["end"] = sub_words[1]["start"] = boundary
                            sub_words[0]["start"] = max(0.0, sub_words[0]["end"] - max_duration)
                        if (
                            subsegment["start"] < sub_words[0]["end"]
                            and subsegment["start"] - 0.5 > sub_words[0]["start"]
                        ):
                            sub_words[0]["start"] = max(
                                0.0, min(sub_words[0]["end"] - median_duration, subsegment["start"])
                            )
                        else:
                            subsegment["start"] = sub_words[0]["start"]
                        if (
                            subsegment["end"] > sub_words[-1]["start"]
                            and subsegment["end"] + 0.5 < sub_words[-1]["end"]
                        ):
                            sub_words[-1]["end"] = max(sub_words[-1]["start"] + median_duration, subsegment["end"])
                        else:
                            subsegment["end"] = sub_words[-1]["end"]
                        last_speech_timestamp = float(subsegment["end"])
                    txt = tokenizer.decode(subsegment["tokens"]).strip()
                    if txt:
                        out_texts.append(txt)
                    for w in sub_words:
                        wt = str(w["word"]).strip()
                        if wt:
                            out_words.append(
                                Word(
                                    wt,
                                    round(float(w["start"]), 3),
                                    round(float(w["end"]), 3),
                                    float(w["probability"]),
                                )
                            )
                outputs.append((out_words, " ".join(out_texts), "en"))
            except IndexError:
                outputs.append(self(audio_16k))
        return outputs

    def transcribe_batch(self, audios_16k: Sequence[Audio]) -> list[tuple[list[Word], str, str]]:
        """Batch-transcribe multiple 16 kHz clips with exact D-sel Whisper large-v3 beam-5 settings.

        Clips <= 30 s run through batched CTranslate2 encode/generate/align (split across `self.workers` replicas when
        > 1); longer clips or alignment edge cases fall back transparently to `self(audio_16k)`.
        """
        n = len(audios_16k)
        if n == 0:
            return []
        if n == 1 or os.environ.get("SPERO_DSEL_BATCH_WHISPER", "1").strip().lower() in ("0", "false", "off", "no"):
            return [self(a) for a in audios_16k]
        wm = self.model
        if not (hasattr(wm, "feature_extractor") and hasattr(wm, "_split_segments_by_timestamps")):
            return [self(a) for a in audios_16k]

        nb_max = int(wm.feature_extractor.nb_max_frames)
        out: list[tuple[list[Word], str, str] | None] = [None] * n
        short: list[tuple[int, Audio, npt.NDArray[np.floating[Any]], int]] = []
        long_indices: list[int] = []
        for idx, audio_16k in enumerate(audios_16k):
            feat = wm.feature_extractor(audio_16k)
            nb = int(feat.shape[-1])
            if 0 < nb <= nb_max:
                short.append((idx, audio_16k, feat, nb))
            else:
                long_indices.append(idx)

        if short:
            shards = min(self.workers, len(short))
            if shards <= 1:
                batch_res = self._batch_sub([(a, f, nb) for _, a, f, nb in short])
                for (idx, _, _, _), res in zip(short, batch_res, strict=True):
                    out[idx] = res
            else:
                # Balanced shard split across CTranslate2 worker replicas (e.g. 2x B=3 for 6 takes on workers=2)
                groups: list[list[tuple[int, Audio, npt.NDArray[np.floating[Any]], int]]] = [[] for _ in range(shards)]
                for i, entry in enumerate(short):
                    groups[i % shards].append(entry)
                with ThreadPoolExecutor(max_workers=shards, thread_name_prefix="whisper-batch") as pool:
                    futures = [pool.submit(self._batch_sub, [(a, f, nb) for _, a, f, nb in g]) for g in groups]
                    for g, fut in zip(groups, futures, strict=True):
                        for (idx, _, _, _), res in zip(g, fut.result(), strict=True):
                            out[idx] = res

        if len(long_indices) > 1 and self.workers > 1:
            with ThreadPoolExecutor(
                max_workers=min(self.workers, len(long_indices)), thread_name_prefix="whisper-long"
            ) as pool:
                long_results = list(pool.map(lambda i: self(audios_16k[i]), long_indices))
            for idx, res in zip(long_indices, long_results, strict=True):
                out[idx] = res
        else:
            for idx in long_indices:
                out[idx] = self(audios_16k[idx])

        return [item for item in out if item is not None]


FALLBACK_PADS_S = (0.5, 1.0)
"""Trailing silence for a second and third try when faster-whisper's word alignment fails (`_FasterWhisper`)."""


def ctc_greedy_words(
    posteriors: npt.NDArray[np.floating[Any]],
    labels: Sequence[str],
    *,
    blank: int,
    delimiter: int,
    frame_s: float = CTC_FRAME_S,
) -> tuple[list[Word], str]:
    """Greedy CTC decoding of per-frame posteriors (frames x labels) into words with times and probabilities.

    Repeated frames of a label collapse into one character unless a blank separates them; the delimiter ends a word;
    labels in angle brackets (<s>, <unk>) are skipped. A word spans its first to last emitting frame, and its
    probability is the mean posterior of its characters.
    """
    probs = np.asarray(posteriors, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[0] == 0:
        return [], ""
    best = probs.argmax(axis=1)
    words: list[Word] = []
    chars: list[str] = []
    scores: list[float] = []
    first = last = 0
    previous = -1

    def close() -> None:
        if chars:
            text = "".join(chars).lower()
            words.append(Word(text, round(first * frame_s, 3), round((last + 1) * frame_s, 3), float(np.mean(scores))))
        chars.clear()
        scores.clear()

    for frame, label in enumerate(int(i) for i in best):
        repeat, previous = label == previous, label
        if label == blank:
            continue
        if label == delimiter:
            if not repeat:
                close()
            continue
        token = labels[label]
        if token.startswith("<") and token.endswith(">"):
            continue
        if repeat:
            last = frame
            continue
        if not chars:
            first = frame
        chars.append(token)
        scores.append(float(probs[frame, label]))
        last = frame
    close()
    return words, " ".join(w.text for w in words)


def ctc_subword_greedy_words(
    posteriors: npt.NDArray[np.floating[Any]],
    labels: Sequence[str],
    *,
    blank: int,
    frame_s: float = GRANITE_CTC_FRAME_S,
) -> tuple[list[Word], str]:
    """Greedy CTC decoding for SentencePiece/BPE subword vocabularies (e.g. Granite-5.0-470M-TurboCTC).

    Consecutive duplicate labels collapse unless separated by `blank`; pieces starting with `WORD_START` (`▁`) or
    leading space open a new word. Returns timed `Word` spans with mean piece posterior.
    """
    probs = np.asarray(posteriors, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[0] == 0:
        return [], ""
    best = probs.argmax(axis=1)
    groups: list[tuple[list[str], int, int, list[float]]] = []
    previous = -1
    for frame, label in enumerate(int(i) for i in best):
        repeat, previous = label == previous, label
        if label == blank:
            continue
        token = labels[label]
        if (token.startswith("<") and token.endswith(">")) or (token.startswith("[") and token.endswith("]")):
            continue
        if repeat:
            if groups:
                parts, first, _, scores = groups[-1]
                groups[-1] = (parts, first, frame, scores)
            continue
        opens = token.startswith(WORD_START) or token.startswith(" ")
        piece = token.lstrip(WORD_START + " ")
        if not piece:
            if opens:
                groups.append(([], frame, frame, []))
            continue
        prob = float(probs[frame, label])
        if opens or not groups:
            groups.append(([piece], frame, frame, [prob]))
        else:
            parts, first, _, scores = groups[-1]
            parts.append(piece)
            scores.append(prob)
            groups[-1] = (parts, first, frame, scores)
    words: list[Word] = []
    for parts, first, last, scores in groups:
        if not parts:
            continue
        text = "".join(parts).strip()
        if text:
            words.append(Word(text, round(first * frame_s, 3), round((last + 1) * frame_s, 3), float(np.mean(scores))))
    return words, " ".join(w.text for w in words)


class _Wav2Vec2Ctc:
    def __init__(self, model: str, revision: str | None, device: str) -> None:
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        pinned = revision or "main"
        self.processor = Wav2Vec2Processor.from_pretrained(model, revision=pinned)
        network = Wav2Vec2ForCTC.from_pretrained(model, revision=pinned)
        self.network = network.to(device=device, dtype=self.dtype).eval()  # type: ignore[call-arg]
        vocabulary = self.processor.tokenizer.get_vocab()
        self.labels = [token for token, _ in sorted(vocabulary.items(), key=lambda item: item[1])]
        self.blank = int(self.processor.tokenizer.pad_token_id)
        self.delimiter = int(vocabulary[self.processor.tokenizer.word_delimiter_token])
        self.lock = threading.Lock()

    def posteriors(self, audio_16k: Audio) -> Posteriors:
        import torch

        values = self.processor(audio_16k, sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt").input_values
        with self.lock, torch.inference_mode():
            logits = self.network(values.to(device=self.device, dtype=self.dtype)).logits[0]
            probs = logits.float().softmax(dim=-1).cpu().numpy()
        return Posteriors(probs, tuple(self.labels), self.blank, self.delimiter)

    def posteriors_batch(self, audios_16k: Sequence[Audio], *, batch_size: int = 8) -> list[Posteriors]:
        """Batched CTC posterior extraction over variable-length 16 kHz clips (slices out padding per clip)."""
        if not audios_16k:
            return []
        import torch

        results: list[Posteriors] = []
        step = max(1, int(batch_size))
        for start in range(0, len(audios_16k), step):
            chunk = [as_mono(a) for a in audios_16k[start : start + step]]
            encoded = self.processor(
                chunk, sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt", padding=True, return_attention_mask=True
            )
            values = encoded.input_values.to(device=self.device, dtype=self.dtype)
            mask = getattr(encoded, "attention_mask", None)
            mask_dev = mask.to(device=self.device) if mask is not None else None
            with self.lock, torch.inference_mode():
                out = self.network(values, attention_mask=mask_dev) if mask_dev is not None else self.network(values)
                probs_batch = out.logits.float().softmax(dim=-1).cpu().numpy()
            if mask is not None and hasattr(self.network, "_get_feat_extract_output_lengths"):
                lengths = [int(n) for n in self.network._get_feat_extract_output_lengths(mask.sum(dim=1)).tolist()]
            else:
                max_samples = max(1, max(a.size for a in chunk))
                max_frames = int(probs_batch.shape[1])
                lengths = [max(1, min(max_frames, round(a.size / max_samples * max_frames))) for a in chunk]
            for i, out_len in enumerate(lengths):
                results.append(Posteriors(probs_batch[i, :out_len], tuple(self.labels), self.blank, self.delimiter))
        return results

    def __call__(self, audio_16k: Audio) -> tuple[list[Word], str, str]:
        p = self.posteriors(audio_16k)
        words, text = ctc_greedy_words(p.probs, p.labels, blank=p.blank, delimiter=p.delimiter)
        return words, text, "en"


class _GraniteCtc:
    """Non-AR Granite-Speech 5.0 470M TurboCTC verbatim verifier and batched posterior extractor."""

    def __init__(self, model: str, device: str) -> None:
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        self.device = device
        self.dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)  # type: ignore[no-untyped-call]
        network = AutoModelForCTC.from_pretrained(model, dtype=self.dtype, trust_remote_code=True)
        self.network = network.to(device=device).eval()
        tokenizer = self.processor.tokenizer
        vocabulary = tokenizer.get_vocab()
        self.labels = [token for token, _ in sorted(vocabulary.items(), key=lambda item: item[1])]
        blank_id = getattr(self.network.config, "ctc_blank_id", None)
        if blank_id is None:
            blank_id = getattr(tokenizer, "pad_token_id", None)
        self.blank = int(blank_id) if blank_id is not None else len(self.labels) - 1
        word_delim = getattr(tokenizer, "word_delimiter_token", None)
        self.delimiter = int(vocabulary[word_delim]) if (word_delim and word_delim in vocabulary) else -1
        hop = float(getattr(getattr(self.processor, "feature_extractor", None), "hop_length", 160))
        sr = float(getattr(getattr(self.processor, "feature_extractor", None), "sampling_rate", ASR_SAMPLE_RATE))
        sub = int(getattr(self.network.config, "subsampling_factor", 8))
        self.frame_s = (hop / sr) * sub if hop > 0 and sr > 0 else GRANITE_CTC_FRAME_S
        self.lock = threading.Lock()

    def _decode_post(self, post: Posteriors) -> tuple[list[Word], str]:
        if post.delimiter >= 0:
            return ctc_greedy_words(
                post.probs, post.labels, blank=post.blank, delimiter=post.delimiter, frame_s=post.frame_s
            )
        return ctc_subword_greedy_words(post.probs, post.labels, blank=post.blank, frame_s=post.frame_s)

    def posteriors(self, audio_16k: Audio) -> Posteriors:
        return self.posteriors_batch([audio_16k], batch_size=1)[0]

    def posteriors_batch(self, audios_16k: Sequence[Audio], *, batch_size: int = 8) -> list[Posteriors]:
        if not audios_16k:
            return []
        import torch

        results: list[Posteriors] = []
        step = max(1, int(batch_size))
        for start in range(0, len(audios_16k), step):
            chunk = [as_mono(a) for a in audios_16k[start : start + step]]
            encoded = self.processor(chunk, sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt", padding=True)
            inputs = {
                k: (v.to(device=self.device, dtype=self.dtype) if v.is_floating_point() else v.to(device=self.device))
                for k, v in encoded.items()
            }
            with self.lock, torch.inference_mode():
                out = self.network(**inputs)
                probs_batch = out.logits.float().softmax(dim=-1).cpu().numpy()
            max_samples = max(1, max(a.size for a in chunk))
            max_frames = int(probs_batch.shape[1])
            for i, wav in enumerate(chunk):
                out_len = max(1, min(max_frames, round(wav.size / max_samples * max_frames)))
                results.append(
                    Posteriors(
                        probs_batch[i, :out_len], tuple(self.labels), self.blank, self.delimiter, frame_s=self.frame_s
                    )
                )
        return results

    def __call__(self, audio_16k: Audio) -> tuple[list[Word], str, str]:
        p = self.posteriors(audio_16k)
        words, text = self._decode_post(p)
        return words, text, "en"


def _wav_bytes_pcm16(audio_16k: Audio, sr: int = ASR_SAMPLE_RATE) -> bytes:
    """Encode 16 kHz float32 mono PCM to WAV bytes in memory for local vLLM OpenAI-compatible HTTP endpoints."""
    pcm = np.clip(np.round(as_mono(audio_16k) * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sr)
        writer.writeframes(pcm.tobytes())
    return buf.getvalue()


def _words_from_text(text: str, duration_s: float) -> list[Word]:
    """Synthetic evenly-spaced `Word` spans when an endpoint returns transcript text without word timestamps."""
    tokens = [tok for tok in text.strip().split() if tok]
    if not tokens:
        return []
    span = max(0.0, float(duration_s)) / len(tokens)
    return [Word(tok, round(i * span, 3), round((i + 1) * span, 3), 1.0) for i, tok in enumerate(tokens)]


@dataclass(frozen=True, slots=True)
class AcousticPmiResult:
    """Teacher-forced Acoustic-PMI score: `log P(text | audio) - alpha * log P(text | silence)`."""

    pmi: float
    pmi_per_token: float
    logp_audio: float
    logp_silence: float
    alpha: float
    num_tokens: int


def acoustic_pmi_from_logprobs(
    logp_audio_tokens: Sequence[float],
    logp_silence_tokens: Sequence[float],
    *,
    alpha: float = 1.0,
) -> AcousticPmiResult:
    """Compute Acoustic-PMI from aligned per-token teacher-forced log-probabilities."""
    if len(logp_audio_tokens) != len(logp_silence_tokens):
        raise ValueError("audio and silence log-prob sequences must have the same token count")
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be finite and non-negative")
    n = len(logp_audio_tokens)
    lp_audio = float(sum(float(v) for v in logp_audio_tokens))
    lp_silence = float(sum(float(v) for v in logp_silence_tokens))
    pmi = lp_audio - float(alpha) * lp_silence
    return AcousticPmiResult(
        pmi=pmi,
        pmi_per_token=pmi / max(1, n),
        logp_audio=lp_audio,
        logp_silence=lp_silence,
        alpha=float(alpha),
        num_tokens=n,
    )


def score_acoustic_pmi(
    audio_16k: Audio,
    text: str,
    logprob_fn: Callable[[Audio, str], Sequence[float]],
    *,
    alpha: float = 1.0,
) -> AcousticPmiResult:
    """Evaluate `log P(text | audio) - alpha * log P(text | silence)` using a teacher-forced log-prob callable."""
    wav = as_mono(audio_16k)
    silence = np.zeros_like(wav)
    return acoustic_pmi_from_logprobs(logprob_fn(wav, text), logprob_fn(silence, text), alpha=alpha)


class _OdesaMiniBackend:
    """Lossless BF16 Qwen3ASR / odesa-1-mini backend via local vLLM OpenAI-compatible HTTP endpoint or direct HF."""

    def __init__(
        self,
        model: str,
        device: str,
        *,
        dtype: str = ODESA_MINI_DTYPE,
        endpoint: str | None = None,
        api_key: str | None = None,
        transport: Any = None,
        timeout_s: float = 120.0,
    ) -> None:
        _reject_fp8(dtype)
        self.model = model
        self.device = device
        self.dtype = dtype
        self.endpoint = endpoint
        self.api_key = api_key
        self._transport = transport
        self._timeout_s = timeout_s
        self._client: Any = None
        self._hf_model: Any = None
        self._hf_processor: Any = None
        self.lock = threading.Lock()
        if self.endpoint is not None:
            import httpx

            headers: dict[str, str] = {}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            self._client = httpx.Client(headers=headers, timeout=timeout_s, transport=transport)
        else:
            self._load_hf()

    def _load_hf(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        torch_dtype = torch.bfloat16 if self.dtype == "bfloat16" else torch.float32
        self._hf_processor = AutoProcessor.from_pretrained(self.model, trust_remote_code=True)  # type: ignore[no-untyped-call]
        network = AutoModelForImageTextToText.from_pretrained(self.model, dtype=torch_dtype, trust_remote_code=True)
        self._hf_model = network.to(self.device).eval()  # type: ignore[arg-type]

    def _call_http(self, audio_16k: Audio) -> tuple[list[Word], str, str]:
        assert self._client is not None and self.endpoint is not None
        wav_bytes = _wav_bytes_pcm16(audio_16k, ASR_SAMPLE_RATE)
        duration_s = audio_16k.size / ASR_SAMPLE_RATE
        reply = self._client.post(
            self.endpoint,
            data={
                "model": self.model,
                "language": "en",
                "temperature": "0.0",
                "response_format": "verbose_json",
                "timestamp_granularities[]": "word",
            },
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        reply.raise_for_status()
        payload = reply.json()
        text = str(payload.get("text", "")).strip()
        language = str(payload.get("language", "en") or "en")
        raw_words = payload.get("words")
        words: list[Word] = []
        if isinstance(raw_words, list) and raw_words:
            for item in raw_words:
                tok = str(item.get("word", item.get("text", ""))).strip()
                if not tok:
                    continue
                start = round(float(item.get("start", 0.0)), 3)
                end = round(float(item.get("end", start)), 3)
                prob = float(item.get("probability", item.get("confidence", 1.0)))
                words.append(Word(tok, start, end, prob))
        if not words and text:
            words = _words_from_text(text, duration_s)
        return words, text, language

    def _call_hf(self, audio_16k: Audio) -> tuple[list[Word], str, str]:
        import torch

        assert self._hf_model is not None and self._hf_processor is not None
        duration_s = audio_16k.size / ASR_SAMPLE_RATE
        inputs = self._hf_processor(
            audio=[audio_16k],
            sampling_rate=ASR_SAMPLE_RATE,
            text="Transcribe the English audio verbatim.",
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with self.lock, torch.inference_mode():
            out_ids = self._hf_model.generate(**inputs, do_sample=False, max_new_tokens=512)
        prompt_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0
        decoded = self._hf_processor.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)[0].strip()
        return _words_from_text(decoded, duration_s), decoded, "en"

    def teacher_forced_logprobs(self, audio_16k: Audio, text: str) -> list[float]:
        """Teacher-forced prefill per-token log-probabilities `log P(token_i | audio, token_<i)` for HF BF16 models."""
        if self._hf_model is None or self._hf_processor is None:
            raise RuntimeError("teacher_forced_logprobs requires a loaded HF model or an explicit logprob_fn")
        import torch
        from torch.nn import functional as F

        tokenizer = self._hf_processor.tokenizer
        target_ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
        prefix = self._hf_processor(audio=[audio_16k], sampling_rate=ASR_SAMPLE_RATE, text="", return_tensors="pt")
        prefix = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in prefix.items()}
        prefix_len = int(prefix["input_ids"].shape[1])
        full_ids = torch.cat((prefix["input_ids"], target_ids), dim=1)
        inputs = {**prefix, "input_ids": full_ids}
        if "attention_mask" in inputs:
            extra_mask = torch.ones_like(target_ids, dtype=inputs["attention_mask"].dtype)
            inputs["attention_mask"] = torch.cat((inputs["attention_mask"], extra_mask), dim=1)
        with self.lock, torch.inference_mode():
            logits = self._hf_model(**inputs).logits
        # Position (prefix_len - 1 + j) predicts target_ids[0, j]
        target_len = int(target_ids.shape[1])
        if target_len == 0:
            return []
        pred_logits = logits[0, prefix_len - 1 : prefix_len - 1 + target_len, :].float()
        log_probs = F.log_softmax(pred_logits, dim=-1)
        gathered = log_probs.gather(1, target_ids[0].unsqueeze(1)).squeeze(1)
        return [float(v) for v in gathered.cpu().tolist()]

    def __call__(self, audio_16k: Audio) -> tuple[list[Word], str, str]:
        if self.endpoint is not None:
            return self._call_http(audio_16k)
        return self._call_hf(audio_16k)


class OdesaMiniTranscriber(Transcriber):
    """Lossless BF16 `odesa-1-mini` transcriber with pause-safe overlap windowing and Acoustic-PMI scoring.

    Explicitly refuses FP8 quantization (which causes +2.60 pp premature-EOS WER drift on Blackwell).
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        device: str | None = None,
        compute_type: str = ODESA_MINI_DTYPE,
        quantization: str | None = None,
        endpoint: str | None = None,
        api_key: str | None = None,
        http_transport: Any = None,
        workers: int = 1,
        cache: TranscriptCache | Path | None = None,
        backend: Backend | None = None,
        max_window_s: float | None = LONG_CLIP_MAX_WINDOW_S,
        overlap_s: float = LONG_CLIP_OVERLAP_S,
        logprob_fn: Callable[[Audio, str], Sequence[float]] | None = None,
    ) -> None:
        _reject_fp8(quantization)
        _reject_fp8(compute_type)
        super().__init__(
            model or ODESA_MINI_MODEL,
            engine="odesa-mini",
            device=device,
            compute_type=compute_type,
            workers=workers,
            cache=cache,
            backend=backend,
            max_window_s=max_window_s,
            overlap_s=overlap_s,
            endpoint=endpoint,
            api_key=api_key,
            http_transport=http_transport,
        )
        self._logprob_fn = logprob_fn

    def acoustic_pmi(
        self,
        source: Path | str | npt.ArrayLike,
        text: str,
        *,
        sr: int | None = None,
        alpha: float = 1.0,
    ) -> AcousticPmiResult:
        """Compute teacher-forced Acoustic-PMI `log P(text | audio) - alpha * log P(text | silence)`."""
        if isinstance(source, str | Path):
            audio, rate = load_audio(Path(source))
        else:
            if sr is None:
                raise ValueError("an in-memory array needs its sample rate")
            audio, rate = as_mono(source), sr
        audio_16k = resample(audio, rate, ASR_SAMPLE_RATE)
        if self._logprob_fn is not None:
            return score_acoustic_pmi(audio_16k, text, self._logprob_fn, alpha=alpha)
        backend = self._get_backend()
        tf_fn = getattr(backend, "teacher_forced_logprobs", None)
        if callable(tf_fn):
            return score_acoustic_pmi(audio_16k, text, tf_fn, alpha=alpha)
        raise RuntimeError(
            "OdesaMiniTranscriber.acoustic_pmi requires a `logprob_fn` or a backend exposing `teacher_forced_logprobs`"
        )


def _is_punctuation(text: str) -> bool:
    return bool(text) and not any(ch.isalnum() for ch in text)


def tdt_words(
    pieces: Sequence[str],
    starts: Sequence[int],
    durations: Sequence[int],
    probabilities: Sequence[float] | None = None,
    *,
    frame_s: float = TDT_FRAME_S,
) -> tuple[list[Word], str]:
    """Group a transducer's emitted SentencePiece tokens (blanks removed) into words with times.

    A piece that starts with the word-start marker opens a word; others continue it. A piece that is only
    punctuation joins the word before it and does not move its times. A word spans the start frame of its first
    piece to the end (start + predicted duration) of its last, at `frame_s` a frame; its probability is the mean of
    its pieces' (1.0 when none are given).
    """
    if not len(pieces) == len(starts) == len(durations):
        raise ValueError("pieces, starts and durations must have the same length")
    if probabilities is not None and len(probabilities) != len(pieces):
        raise ValueError("one probability per piece")
    groups: list[tuple[list[str], list[int], list[int], list[float]]] = []
    for i, piece in enumerate(pieces):
        opens = piece.startswith(WORD_START)
        text = piece.replace(WORD_START, "")
        if not text:
            if opens:
                groups.append(([], [], [], []))
            continue
        p = 1.0 if probabilities is None else float(probabilities[i])
        if groups and _is_punctuation(text):
            groups[-1][0].append(text)
            continue
        if opens or not groups:
            groups.append(([], [], [], []))
        texts, first, last, probs = groups[-1]
        texts.append(text)
        first.append(int(starts[i]))
        last.append(int(starts[i]) + max(0, int(durations[i])))
        probs.append(p)
    words: list[Word] = []
    for texts, first, last, probs in groups:
        if not texts:
            continue
        if not first:  # punctuation alone at the very start
            continue
        start = min(first) * frame_s
        end = max(max(last), min(first)) * frame_s
        words.append(Word("".join(texts), round(start, 3), round(end, 3), float(np.mean(probs))))
    return words, " ".join(w.text for w in words)


class _ParakeetTdt:
    """Parakeet-TDT through transformers: greedy transducer decoding, then `tdt_words` on the emitted tokens."""

    def __init__(self, model: str, revision: str | None, device: str) -> None:
        import torch
        from transformers import AutoProcessor, LogitsProcessor, LogitsProcessorList, ParakeetForTDT

        pinned = revision or "main"
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model, revision=pinned)  # type: ignore[no-untyped-call]
        network = ParakeetForTDT.from_pretrained(model, revision=pinned, dtype=torch.float32)
        self.network = network.to(device).eval()  # type: ignore[arg-type]
        config = self.network.config
        self.vocab = int(config.vocab_size)
        tokenizer = self.processor.tokenizer
        self.pieces = [str(t) for t in tokenizer.convert_ids_to_tokens(list(range(self.vocab)))]
        self.skip = {int(config.blank_token_id), int(config.pad_token_id)}
        self.skip |= {int(i) for i in tokenizer.all_special_ids}
        extractor = self.processor.feature_extractor
        subsampling = int(config.encoder_config.subsampling_factor)
        self.frame_s = float(extractor.hop_length) / float(extractor.sampling_rate) * subsampling
        self.lock = threading.Lock()
        vocab = self.vocab

        class _Probabilities(LogitsProcessor):
            """Records, at each decoding step, the softmax probability of the most likely token."""

            def __init__(self) -> None:
                self.steps: list[Any] = []

            def __call__(self, input_ids: Any, scores: Any) -> Any:
                self.steps.append(scores[:, :vocab].float().softmax(dim=-1).max(dim=-1).values)
                return scores

        self._probabilities = _Probabilities
        self._processors = LogitsProcessorList

    def __call__(self, audio_16k: Audio) -> tuple[list[Word], str, str]:
        import torch

        inputs = self.processor(audio_16k, sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt")
        inputs = inputs.to(self.device)
        recorder = self._probabilities()
        with self.lock, torch.inference_mode():
            out = self.network.generate(**inputs, logits_processor=self._processors([recorder]))
        sequence = [int(t) for t in out.sequences[0].tolist()]
        durations = [int(d) for d in out.durations[0].tolist()]
        frames = np.cumsum(durations) - np.asarray(durations)
        probs = [1.0] + [float(p[0]) for p in recorder.steps]  # generate() prepends the decoder start token
        probs += [1.0] * (len(sequence) - len(probs))
        keep = [i for i, t in enumerate(sequence) if t not in self.skip and 0 <= t < self.vocab]
        words, text = tdt_words(
            [self.pieces[sequence[i]] for i in keep],
            [int(frames[i]) for i in keep],
            [durations[i] for i in keep],
            [probs[i] for i in keep],
            frame_s=self.frame_s,
        )
        return words, text, "en"


# Forced alignment of the reference (defect layer version 2)


ALIGNMENT_VERSION = "reference-ctc-viterbi-6"
"""Changes whenever the reading tokens, the path or the unexplained-letter rule change; part of the cache key."""
WILDCARD = -1
"""A unit that accepts any label at each of its frames, for a token whose spoken form the text does not fix."""
FILLER = -2
"""An optional unit between words (and at both ends) that absorbs speech the reading does not contain."""
WILDCARD_LOG_PENALTY = math.log(0.9)
"""Per-frame cost of a wildcard frame on top of the frame's best posterior: a tie-breaker, so a wildcard never
takes a neighbouring word's frames for free."""
FILLER_LOG_PENALTY = math.log(0.2)
"""Per-frame cost of a filler frame on top of the frame's best posterior. CTC posteriors are so peaky that a heard
letter costs 20-70 nats on a blank and 10-15 on a wrong letter, so without a filler a repeat or an insertion would be
forced onto the neighbouring words' letters; at 1.6 nats a frame the filler is cheaper than that for any inserted
word, and dearer than the zero cost of a word that is really there."""
SCORE_FLOOR = -20.0
"""Word scores are log posteriors floored here (a posterior of 2e-9 or less is simply absent)."""
UNEXPLAINED_PROBABILITY = 0.5
"""A letter the recogniser emits with at least this posterior is heard; it is unexplained when no frame of its run
is on a path state for that letter (or a wildcard)."""
UNEXPLAINED_GAP_S = 0.25
"""Unexplained letters closer than this belong to one span."""

_SPLIT = re.compile(r"[\s\N{EM DASH}\N{EN DASH}\N{HORIZONTAL BAR}/]+|(?<=\w)-(?=\w)")
_LITERAL = re.compile(r"[a-z]+(?:'[a-z]+)*")
_EDGE = "\"'()[]{}<>.,;:!?*_~`\N{LEFT DOUBLE QUOTATION MARK}\N{RIGHT DOUBLE QUOTATION MARK}\N{HORIZONTAL ELLIPSIS}"
_SPOKEN_SYMBOLS = frozenset("&%$@+#=\N{DEGREE SIGN}\N{EURO SIGN}\N{POUND SIGN}")
# Written forms read as other words, so their letters say nothing about the audio. Titles and street words (the
# scoring normaliser's list) count when capitalised or followed by a full stop; the rest always; short units only
# after a number.
# fmt: off
_TITLES = frozenset({
    "mr", "mrs", "ms", "dr", "st", "prof", "capt", "gov", "ald", "gen", "sen", "rep", "pres", "rev", "hon", "asst",
    "assoc", "lt", "col", "jr", "sr", "esq", "mt", "ave", "rd", "ln", "ste", "blvd", "dept", "corp", "inc", "ltd",
})
_ALWAYS_READ_OTHERWISE = frozenset({
    "vs", "etc", "approx", "ok", "okay", "kph", "mph", "km", "cm", "mm", "kg", "mg", "ml", "lb", "lbs", "oz", "yd",
    "yds", "kb", "mb", "gb", "tb", "hz", "khz", "mhz", "ghz", "kw", "kwh", "hrs", "mins", "secs", "psi", "bps", "kbps",
    "mbps", "gbps", "rpm", "mpg", "bpm",
})
_UNITS_AFTER_NUMBER = frozenset({"ft", "mi", "hr", "min", "sec", "in"})
# fmt: on
_CURRENCY = frozenset("$\N{POUND SIGN}\N{EURO SIGN}")
_DASHES = "\N{EM DASH}\N{EN DASH}\N{HORIZONTAL BAR}"
_SCALES = frozenset({"thousand", "million", "billion", "trillion"})


@dataclass(frozen=True, slots=True)
class Posteriors:
    """Per-frame label posteriors of a CTC recogniser (frames x labels), with its label set."""

    probs: npt.NDArray[np.floating[Any]]
    labels: tuple[str, ...]
    blank: int
    delimiter: int
    frame_s: float = CTC_FRAME_S


@dataclass(frozen=True, slots=True)
class AlignedWord:
    """One word of the reading, placed by the forced path."""

    text: str
    start: float
    end: float
    """First and last frame of its letters (a missing word is squeezed into a few frames)."""
    score: float
    """Mean over its letters of the log posterior at each letter's best frame on the path: near 0 when the
    recogniser hears the word, SCORE_FLOOR at worst. NaN for a wildcard."""
    literal: bool
    """False for a wildcard (digits, symbols, all-capital acronyms, abbreviations), which is never scored."""
    after: str = ""
    """The prompt's punctuation after the word (".", ",", the dash between words, an ellipsis), so a pause can be
    judged by where the text puts one even when Whisper's transcript drops the mark."""


@dataclass(frozen=True, slots=True)
class ReferenceAlignment:
    reading: str
    """The reading of the prompt that was aligned (the variant that best matches the greedy CTC transcript)."""
    words: tuple[AlignedWord, ...]
    unexplained: tuple[tuple[float, float, str], ...]
    """Spans of letters the recogniser heard that the path does not place, as (start, end, letters)."""
    frames: int
    complete: bool
    """False when the clip has too few frames to place every letter; every literal word then scores SCORE_FLOOR."""
    fit: float = math.nan
    """The path's log-likelihood per frame; among readings of one prompt, the highest fits the audio best."""

    @property
    def unexplained_letters(self) -> int:
        return sum(len(letters) for _, _, letters in self.unexplained)

    def to_json(self) -> dict[str, Any]:
        return {
            "reading": self.reading,
            "frames": self.frames,
            "complete": self.complete,
            "fit": None if math.isnan(self.fit) else round(self.fit, 4),
            "words": [
                [w.text, w.start, w.end, None if math.isnan(w.score) else w.score, w.literal, w.after]
                for w in self.words
            ],
            "unexplained": [[s, e, letters] for s, e, letters in self.unexplained],
        }

    @classmethod
    def from_json(cls, record: dict[str, Any]) -> ReferenceAlignment:
        return cls(
            reading=str(record["reading"]),
            words=tuple(
                AlignedWord(
                    str(w[0]),
                    float(w[1]),
                    float(w[2]),
                    math.nan if w[3] is None else float(w[3]),
                    bool(w[4]),
                    str(w[5]) if len(w) > 5 else "",
                )
                for w in record["words"]
            ),
            unexplained=tuple((float(s), float(e), str(letters)) for s, e, letters in record["unexplained"]),
            frames=int(record["frames"]),
            complete=bool(record["complete"]),
            fit=math.nan if record.get("fit") is None else float(record["fit"]),
        )


@dataclass(frozen=True, slots=True)
class AlignedClip:
    """One CTC pass over a clip: its greedy (verbatim) transcript and the forced alignment of its prompt."""

    transcript: Transcript
    alignment: ReferenceAlignment
    key: str
    """Cache key: SHA-256 of the audio digest, the prompt text and the settings."""

    def to_json(self) -> dict[str, Any]:
        return {"key": self.key, "transcript": self.transcript.to_json(), "alignment": self.alignment.to_json()}

    @classmethod
    def from_json(cls, record: dict[str, Any]) -> AlignedClip:
        return cls(
            transcript=Transcript.from_json(record["transcript"]),
            alignment=ReferenceAlignment.from_json(record["alignment"]),
            key=str(record["key"]),
        )


class AlignmentCache(_JsonlCache[AlignedClip]):
    def __init__(self, path: Path) -> None:
        super().__init__(path, AlignedClip.from_json)


def reading_tokens(reading: str) -> list[tuple[str, bool]]:
    """The words of a reading as (spoken form, literal). A literal word is letters with inner apostrophes, accents
    removed and lower-cased. A wildcard, kept as written, is anything with digits or symbols, an all-capital acronym
    (read as letters or as a word), a single letter other than "a" and "I" (read as its name), a title or
    abbreviation ("Dr.", "vs"), and a unit ("mph", or "ft" after a number). A scale word after an amount of money
    joins it ("$1.5 million" is said "one point five million dollars"). Punctuation-only tokens are dropped
    unless they are a spoken symbol ("&", "%"). Dashes, slashes and hyphens between words separate words."""
    return [(spoken, literal) for spoken, literal, _ in _reading_words(reading)]


def _reading_words(reading: str) -> list[tuple[str, bool, str]]:
    """`reading_tokens` with the punctuation the text puts after each word (a dash between words counts)."""
    text = reading.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'").replace("\N{LEFT SINGLE QUOTATION MARK}", "'")
    pieces: list[tuple[str, str]] = []
    position = 0
    for match in _SPLIT.finditer(text):
        pieces.append((text[position : match.start()], match.group()))
        position = match.end()
    pieces.append((text[position:], ""))
    out: list[tuple[str, bool, str]] = []
    after_number = False
    for raw, separator in pieces:
        token = raw.strip(_EDGE)
        dash = "\N{EM DASH}" if any(d in separator for d in _DASHES) else ""
        if not token:
            if any(ch in _SPOKEN_SYMBOLS for ch in raw):
                out.append((raw, False, dash))
            elif out:
                out[-1] = (out[-1][0], out[-1][1], out[-1][2] + raw.strip() + dash)
            continue
        trail = raw[len(raw.rstrip(_EDGE)) :] + dash
        plain = "".join(ch for ch in unicodedata.normalize("NFKD", token) if not unicodedata.combining(ch))
        lower = plain.lower()
        stem = plain.split("'")[0]
        read_otherwise = (
            (len(stem) >= 2 and stem.isupper())  # "NASA", "NASA's"
            or (len(lower) == 1 and lower not in {"a", "i"})
            or (lower in _TITLES and (plain[0].isupper() or raw.rstrip(_EDGE.replace(".", "")).endswith(".")))
            or lower in _ALWAYS_READ_OTHERWISE
            or (lower in _UNITS_AFTER_NUMBER and after_number)
        )
        if out and not out[-1][1] and out[-1][0][:1] in _CURRENCY and lower in _SCALES:
            out[-1] = (f"{out[-1][0]} {token}", False, trail)  # "$1.5 million" is read "one point five million dollars"
        elif _LITERAL.fullmatch(lower) and not read_otherwise:
            out.append((lower, True, trail))
        else:
            out.append((token, False, trail))
        after_number = any(ch.isdigit() for ch in token)
    return out


def ctc_forced_path(
    probs: npt.NDArray[np.floating[Any]],
    units: Sequence[int],
    *,
    blank: int,
    merge: Sequence[int] = (),
) -> npt.NDArray[np.intp] | None:
    """The most likely CTC path through `units` as one state per frame; see `_viterbi`."""
    best = _viterbi(probs, units, blank=blank, merge=merge)
    return None if best is None else best[0]


def _viterbi(
    probs: npt.NDArray[np.floating[Any]],
    units: Sequence[int],
    *,
    blank: int,
    merge: Sequence[int] = (),
) -> tuple[npt.NDArray[np.intp], float] | None:
    """The most likely CTC path through `units` (label ids, WILDCARD or FILLER), as one state per frame.

    States follow the usual CTC topology: blank, unit 0, blank, unit 1, ..., blank (state 2k + 1 is unit k). A path
    starts in the first blank or the first unit, ends in the last unit or the final blank, and at each frame stays,
    moves on one state, or skips a blank between two units that differ (or where either is a wildcard or a filler).
    A FILLER unit is optional: the path may jump over it and the blank after it. The labels in `merge` (a word
    delimiter) count as blank. Wildcard and filler states emit with the frame's highest posterior, less
    WILDCARD_LOG_PENALTY or FILLER_LOG_PENALTY per frame. Returns None when there are too few frames for every
    required unit. Also returns the path's log-likelihood.
    """
    p = np.asarray(probs, dtype=np.float64)
    frames, count = p.shape[0], len(units)
    states = 2 * count + 1
    if frames == 0:
        return None
    if count == 0:
        return np.zeros(frames, dtype=np.intp), float("nan")
    kind = np.array(units, dtype=np.intp)
    special = kind < 0
    optional = kind == FILLER
    # allowed[d, s]: may the path enter state s from state s - d?
    allowed = np.zeros((5, states), dtype=np.bool_)
    allowed[0] = allowed[1] = True
    allowed[1, 0] = False
    for k in range(1, count):
        allowed[2, 2 * k + 1] = kind[k] != kind[k - 1] or bool(special[k] or special[k - 1])
    for k in np.flatnonzero(optional):
        after = 2 * k + 2  # the blank after the filler (2 * k is the one before it)
        allowed[2, after] = True  # blank before -> blank after
        if k > 0:
            allowed[3, after] = True  # previous unit -> blank after
        if k + 1 < count:
            allowed[3, after + 1] = True  # blank before -> next unit
            if k > 0 and (kind[k + 1] != kind[k - 1] or bool(special[k + 1] or special[k - 1])):
                allowed[4, after + 1] = True  # previous unit -> next unit
    required = [k for k in range(count) if not optional[k]]
    repeats = sum(1 for a, b in pairwise(required) if units[a] == units[b] and units[a] >= 0 and b == a + 1)
    if frames < len(required) + repeats:
        return None

    def log(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.asarray(np.log(np.maximum(x, 1e-30)), dtype=np.float64)

    blank_p = p[:, blank] + (p[:, list(merge)].sum(axis=1) if merge else 0.0)
    best = log(p.max(axis=1))[:, None]
    emit = np.empty((frames, states), dtype=np.float64)
    emit[:, 0::2] = log(blank_p)[:, None]
    letters = log(p[:, np.maximum(kind, 0)])
    letters = np.where((kind == WILDCARD)[None, :], best + WILDCARD_LOG_PENALTY, letters)
    emit[:, 1::2] = np.where(optional[None, :], best + FILLER_LOG_PENALTY, letters)

    neg = -np.inf
    score = np.full(states, neg)
    starts = [0, 1]
    if optional[0]:
        starts += [2, 3]  # a leading filler may be skipped
    score[[s for s in starts if s < states]] = emit[0, [s for s in starts if s < states]]
    back = np.zeros((frames, states), dtype=np.int8)
    columns = np.arange(states)
    shifted = np.full((5, states), neg)
    for t in range(1, frames):
        for d in range(5):
            if d < states:  # a one-unit reading has only 3 states
                shifted[d, d:] = score[: states - d]
            shifted[d, : min(d, states)] = neg
        shifted[~allowed] = neg
        choice = shifted.argmax(axis=0)
        score = shifted[choice, columns] + emit[t]
        back[t] = choice
    ends = [states - 1, states - 2]
    if optional[-1] and states >= 4:
        ends += [states - 3, states - 4]  # a trailing filler may be skipped
    end = max(ends, key=lambda e: score[e])
    if not np.isfinite(score[end]):
        return None
    path = np.empty(frames, dtype=np.intp)
    state = end
    for t in range(frames - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])
    return path, float(score[end])


def _heard_runs(post: Posteriors) -> list[tuple[int, int, int]]:
    """Runs of frames where the greedy label is one letter heard with at least UNEXPLAINED_PROBABILITY, as
    (first frame, last frame + 1, label); a blank between two equal letters separates them."""
    probs = np.asarray(post.probs, dtype=np.float64)
    best = probs.argmax(axis=1)
    confident = probs[np.arange(best.size), best] >= UNEXPLAINED_PROBABILITY
    letter = np.array(
        [
            i not in (post.blank, post.delimiter) and not (s.startswith("<") and s.endswith(">"))
            for i, s in enumerate(post.labels)
        ],
        dtype=np.bool_,
    )
    runs: list[tuple[int, int, int]] = []
    for t, label in enumerate(int(b) for b in best):
        if not letter[label]:
            continue
        if runs and runs[-1][1] == t and runs[-1][2] == label:
            runs[-1] = (runs[-1][0], t + 1, label)
        else:
            runs.append((t, t + 1, label))
    return [(a, b, label) for a, b, label in runs if bool(confident[a:b].any())]


def align_reference(post: Posteriors, reading: str) -> ReferenceAlignment:
    """Force-align `reading` to the posteriors: each word's span and score, and the heard letters left over."""
    words_after = _reading_words(reading)
    tokens = [(spoken, literal) for spoken, literal, _ in words_after]
    index = {label: i for i, label in enumerate(post.labels)}
    units: list[int] = [FILLER]
    spans: list[tuple[int, int]] = []
    literal: list[bool] = []
    for spoken, is_literal in tokens:
        ids = [index.get(ch.upper(), -3) for ch in spoken] if is_literal else []
        start = len(units)
        ok = is_literal and all(i >= 0 for i in ids)
        units.extend(ids if ok else [WILDCARD])
        spans.append((start, len(units)))
        literal.append(ok)
        units.append(FILLER)

    probs = np.asarray(post.probs, dtype=np.float64)
    frames = probs.shape[0]
    fs = post.frame_s
    best_path = _viterbi(probs, units, blank=post.blank, merge=(post.delimiter,))
    if best_path is None:
        unplaced = tuple(
            AlignedWord(spoken, 0.0, 0.0, SCORE_FLOOR if ok else math.nan, ok, after)
            for (spoken, _, after), ok in zip(words_after, literal, strict=True)
        )
        return ReferenceAlignment(reading, unplaced, (), frames, complete=False)
    path, likelihood = best_path

    on_unit = path % 2 == 1
    unit_at = np.where(on_unit, (path - 1) // 2, -1)
    first = np.full(len(units), frames, dtype=np.intp)
    last = np.full(len(units), -1, dtype=np.intp)
    best = np.full(len(units), -np.inf)
    t_on = np.flatnonzero(on_unit)
    k_on = unit_at[t_on]
    np.minimum.at(first, k_on, t_on)
    np.maximum.at(last, k_on, t_on)
    unit_ids = np.maximum(np.array(units, dtype=np.intp), 0)
    np.maximum.at(best, k_on, np.log(np.maximum(probs[t_on, unit_ids[k_on]], 1e-30)))
    words: list[AlignedWord] = []
    for (spoken, _, after), (a, b), ok in zip(words_after, spans, literal, strict=True):
        score = round(float(max(SCORE_FLOOR, np.mean(best[a:b]))), 4) if ok else math.nan
        begins, ends = round(float(first[a]) * fs, 3), round(float(last[b - 1] + 1) * fs, 3)
        words.append(AlignedWord(spoken, begins, ends, score, ok, after))

    label_on_path = np.where(on_unit, np.array([*units, FILLER], dtype=np.intp)[unit_at], FILLER)
    unexplained: list[tuple[float, float, str]] = []
    gap = round(UNEXPLAINED_GAP_S / fs)
    for a, b, label in _heard_runs(post):
        placed = label_on_path[a:b]
        if bool(np.any((placed == label) | (placed == WILDCARD))):
            continue
        letter = post.labels[label].lower()
        if unexplained and a - round(unexplained[-1][1] / fs) <= gap:
            s, _, letters = unexplained[-1]
            unexplained[-1] = (s, round(b * fs, 3), letters + letter)
        else:
            unexplained.append((round(a * fs, 3), round(b * fs, 3), letter))
    fit = round(likelihood / frames, 4)
    return ReferenceAlignment(reading, tuple(words), tuple(unexplained), frames, complete=True, fit=fit)


MAX_TIED_READINGS = 12


def align_best_reading(post: Posteriors, text: str, heard: str) -> ReferenceAlignment:
    """Align the reading of `text` that fits the audio best. Readings are ranked by their error against `heard`
    (the greedy CTC transcript), as `score_best` ranks them; readings that tie (the scoring normaliser makes
    "$1.5 million" and "1.5 million dollars" the same text) are all aligned, at most MAX_TIED_READINGS of them, with
    the prompt as written, and the one with the highest path likelihood wins."""
    if not heard:
        return align_reference(post, text)
    candidates = list(dict.fromkeys([*reference_variants(text), score_best(text, heard)[1]]))
    ranked = []
    for reading in candidates:
        rates = score(reading, heard)
        ranked.append(((rates.word_errors, rates.char_errors, rates.wer), reading))
    best = min(rank for rank, _ in ranked)
    tied = [reading for rank, reading in ranked if rank == best][:MAX_TIED_READINGS]
    if text not in tied:
        # The prompt as written always competes: its wildcards take any reading of a number, so it wins when the
        # voice read a price or a date in a way no variant spells ("two hundred and twelve dollars and forty
        # cents") and a spelled variant would leave the extra words unexplained.
        tied.append(text)
    aligned = [align_reference(post, reading) for reading in tied]
    return max(aligned, key=lambda a: (a.complete, -math.inf if math.isnan(a.fit) else a.fit))


class PosteriorBackend(Protocol):
    """What the ReferenceAligner needs from a CTC recogniser: 16 kHz float32 mono in, posteriors out."""

    def posteriors(self, audio_16k: Audio) -> Posteriors: ...


def _ctc_settings(model: str, device: str, library: str) -> dict[str, Any]:
    return {
        "engine": "ctc",
        "model": model,
        "revision": VERBATIM_REVISION if model == VERBATIM_MODEL else None,
        "device": device,
        "dtype": "float16" if device == "cuda" else "float32",
        "decoding": "greedy, no language model",
        "resampler": "spero.audio.io.resample/16000",
        "transformers": library,
    }


def _granite_ctc_settings(model: str, device: str, library: str) -> dict[str, Any]:
    return {
        "engine": "granite-ctc",
        "model": model,
        "device": device,
        "dtype": "bfloat16" if device == "cuda" else "float32",
        "decoding": "greedy non-AR CTC, no language model",
        "resampler": "spero.audio.io.resample/16000",
        "transformers": library,
    }


def _decode_posteriors_greedy(post: Posteriors) -> tuple[list[Word], str]:
    if post.delimiter >= 0:
        return ctc_greedy_words(
            post.probs, post.labels, blank=post.blank, delimiter=post.delimiter, frame_s=post.frame_s
        )
    return ctc_subword_greedy_words(post.probs, post.labels, blank=post.blank, frame_s=post.frame_s)


def _align_posteriors_best(post: Posteriors, text: str, heard: str) -> ReferenceAlignment:
    """Forced alignment for character-level or subword CTC posteriors."""
    if post.delimiter >= 0:
        return align_best_reading(post, text, heard)
    # Subword vocabulary (e.g. Granite TurboCTC): align prompt words via matching subword pieces or whole-word labels
    words_after = _reading_words(text)
    index_lower: dict[str, int] = {}
    for i, label in enumerate(post.labels):
        clean = label.lstrip(WORD_START + " ").lower()
        if clean and clean not in index_lower:
            index_lower[clean] = i
    units: list[int] = [FILLER]
    spans: list[tuple[int, int]] = []
    literal: list[bool] = []
    for spoken, is_literal, _ in words_after:
        start = len(units)
        ids: list[int] = []
        if is_literal:
            # Greedy longest-piece subword match against the CTC label table
            pos = 0
            ok = True
            while pos < len(spoken):
                matched = -1
                best_end = pos
                for end in range(len(spoken), pos, -1):
                    sub = spoken[pos:end]
                    if sub in index_lower:
                        matched = index_lower[sub]
                        best_end = end
                        break
                if matched < 0:
                    ok = False
                    break
                ids.append(matched)
                pos = best_end
        else:
            ok = False
        units.extend(ids if (ok and ids) else [WILDCARD])
        spans.append((start, len(units)))
        literal.append(ok and bool(ids))
        units.append(FILLER)

    probs = np.asarray(post.probs, dtype=np.float64)
    frames = probs.shape[0]
    fs = post.frame_s
    best_path = _viterbi(probs, units, blank=post.blank, merge=())
    if best_path is None:
        unplaced = tuple(
            AlignedWord(spoken, 0.0, 0.0, SCORE_FLOOR if ok else math.nan, ok, after)
            for (spoken, _, after), ok in zip(words_after, literal, strict=True)
        )
        return ReferenceAlignment(text, unplaced, (), frames, complete=False)
    path, likelihood = best_path
    on_unit = path % 2 == 1
    unit_at = np.where(on_unit, (path - 1) // 2, -1)
    first = np.full(len(units), frames, dtype=np.intp)
    last = np.full(len(units), -1, dtype=np.intp)
    best = np.full(len(units), -np.inf)
    t_on = np.flatnonzero(on_unit)
    k_on = unit_at[t_on]
    np.minimum.at(first, k_on, t_on)
    np.maximum.at(last, k_on, t_on)
    unit_ids = np.maximum(np.array(units, dtype=np.intp), 0)
    np.maximum.at(best, k_on, np.log(np.maximum(probs[t_on, unit_ids[k_on]], 1e-30)))
    words: list[AlignedWord] = []
    for (spoken, _, after), (a, b), ok in zip(words_after, spans, literal, strict=True):
        sc = round(float(max(SCORE_FLOOR, np.mean(best[a:b]))), 4) if ok else math.nan
        begins, ends = round(float(first[a]) * fs, 3), round(float(last[b - 1] + 1) * fs, 3)
        words.append(AlignedWord(spoken, begins, ends, sc, ok, after))
    return ReferenceAlignment(text, tuple(words), (), frames, complete=True, fit=round(likelihood / frames, 4))


class ReferenceAligner:
    """The CTC recogniser run once per clip for two things: its verbatim greedy transcript (the same transcript and
    cache key as `Transcriber(engine="ctc")`) and the forced alignment of the prompt's best-matching reading.

    The model loads on first use; when the backend exposes `posteriors_batch()`, `align_many` runs batched forward
    passes for high throughput. `backend` replaces the model, for tests.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        device: str | None = None,
        workers: int = 4,
        batch_size: int = 8,
        cache: AlignmentCache | Path | None = None,
        backend: PosteriorBackend | None = None,
    ) -> None:
        self.engine: Literal["ctc", "granite-ctc"] = "ctc"
        self.model = model or VERBATIM_MODEL
        self.device = device or _default_device("ctc")[0]
        self.workers = max(1, workers)
        self.batch_size = max(1, int(batch_size))
        self.cache = AlignmentCache(cache) if isinstance(cache, Path) else cache
        self._is_custom_backend = backend is not None
        self._backend = backend
        self._load_lock = threading.Lock()

    @property
    def transcript_settings(self) -> dict[str, Any]:
        library = "custom-backend" if self._is_custom_backend else _library_version(self.engine)
        if self.engine == "granite-ctc":
            return _granite_ctc_settings(self.model, self.device, library)
        return _ctc_settings(self.model, self.device, library)

    @property
    def settings(self) -> dict[str, Any]:
        return self.transcript_settings | {
            "alignment": ALIGNMENT_VERSION,
            "unexplained_probability": UNEXPLAINED_PROBABILITY,
            "unexplained_gap_s": UNEXPLAINED_GAP_S,
        }

    def key(self, digest: str, text: str) -> str:
        settings = orjson.dumps(self.settings, option=orjson.OPT_SORT_KEYS)
        return hashlib.sha256(digest.encode() + b"|" + text.encode() + b"|" + settings).hexdigest()

    def load(self) -> None:
        self._get_backend()

    def _get_backend(self) -> PosteriorBackend:
        with self._load_lock:
            if self._backend is None:
                if self.engine == "granite-ctc":
                    self._backend = _GraniteCtc(self.model, self.device)
                else:
                    revision = VERBATIM_REVISION if self.model == VERBATIM_MODEL else None
                    self._backend = _Wav2Vec2Ctc(self.model, revision, self.device)
            return self._backend

    def posteriors_batch(self, audios_16k: Sequence[Audio], *, batch_size: int | None = None) -> list[Posteriors]:
        """Extract CTC posteriors for a batch of 16 kHz clips (uses `backend.posteriors_batch` when available)."""
        if not audios_16k:
            return []
        backend = self._get_backend()
        batched = getattr(backend, "posteriors_batch", None)
        if callable(batched):
            return list(batched(audios_16k, batch_size=batch_size or self.batch_size))
        return [backend.posteriors(as_mono(a)) for a in audios_16k]

    def _from_posteriors(self, post: Posteriors, text: str, *, duration_s: float, digest: str, key: str) -> AlignedClip:
        words, greedy = _decode_posteriors_greedy(post)
        settings = orjson.dumps(self.transcript_settings, option=orjson.OPT_SORT_KEYS)
        transcript = Transcript(
            text=greedy,
            words=tuple(words),
            language="en",
            duration_s=duration_s,
            audio_sha256=digest,
            key=hashlib.sha256(digest.encode() + b"|" + settings).hexdigest(),
        )
        return AlignedClip(transcript, _align_posteriors_best(post, text, greedy), key)

    def align(self, source: Path | str | npt.ArrayLike, text: str, sr: int | None = None) -> AlignedClip:
        """Transcribe a file or an array and align `text` (the prompt as written) to it."""
        raw = b""
        decoded: tuple[Audio, int] | None = None
        if isinstance(source, str | Path):
            raw = Path(source).read_bytes()
            digest = audio_sha256(raw)
        else:
            if sr is None:
                raise ValueError("an in-memory array needs its sample rate")
            decoded = (as_mono(source), sr)
            digest = audio_sha256(decoded[0], sr)
        key = self.key(digest, text)
        cached = None if self.cache is None else self.cache.get(key)
        if cached is not None:
            return cached
        audio, rate = decoded if decoded is not None else load_audio(raw)
        post = self._get_backend().posteriors(resample(audio, rate, ASR_SAMPLE_RATE))
        item = self._from_posteriors(post, text, duration_s=audio.size / rate, digest=digest, key=key)
        if self.cache is not None:
            self.cache.put(item)
        return item

    def align_many(self, items: Sequence[tuple[Path | str, str]], *, threads: int | None = None) -> list[AlignedClip]:
        """Align (file, prompt) pairs concurrently, keeping input order (uses batched CTC posteriors when available)."""
        if not items:
            return []
        backend = self._get_backend()
        batched = getattr(backend, "posteriors_batch", None)
        if callable(batched) and len(items) > 1:
            out: list[AlignedClip | None] = [None] * len(items)
            pending: list[tuple[int, str, str, str, Audio, float]] = []
            for idx, (src, text) in enumerate(items):
                raw = Path(src).read_bytes()
                digest = audio_sha256(raw)
                key = self.key(digest, text)
                cached = None if self.cache is None else self.cache.get(key)
                if cached is not None:
                    out[idx] = cached
                else:
                    audio, rate = load_audio(raw)
                    pending.append((idx, text, digest, key, resample(audio, rate, ASR_SAMPLE_RATE), audio.size / rate))
            if pending:
                posts = list(batched([p[4] for p in pending], batch_size=self.batch_size))
                for (idx, text, digest, key, _, dur_s), post in zip(pending, posts, strict=True):
                    clip = self._from_posteriors(post, text, duration_s=dur_s, digest=digest, key=key)
                    if self.cache is not None:
                        self.cache.put(clip)
                    out[idx] = clip
            return [item for item in out if item is not None]
        with ThreadPoolExecutor(max_workers=threads or self.workers) as pool:
            return list(pool.map(lambda item: self.align(item[0], item[1]), items))


class GraniteCtcAligner(ReferenceAligner):
    """Fast non-AR CTC verbatim verifier and forced aligner backed by `ibm-granite/granite-speech-5.0-470m-turboctc`."""

    def __init__(
        self,
        model: str | None = None,
        *,
        device: str | None = None,
        workers: int = 4,
        batch_size: int = 8,
        cache: AlignmentCache | Path | None = None,
        backend: PosteriorBackend | None = None,
    ) -> None:
        super().__init__(
            model or GRANITE_CTC_MODEL,
            device=device or _default_device("granite-ctc")[0],
            workers=workers,
            batch_size=batch_size,
            cache=cache,
            backend=backend,
        )
        self.engine = "granite-ctc"


def align_manifest(
    manifest_path: Path | str,
    out_path: Path | str,
    *,
    workers: int = 4,
    cache_path: Path | str | None = None,
    aligner: ReferenceAligner | None = None,
) -> dict[str, float]:
    """Run the CTC pass and the reference alignment over a JSONL manifest whose records carry the prompt under
    `text`; one record per clip to `out_path` (the CTC transcript's fields plus `alignment`). Resumable through the
    cache (default `<out>.cache.jsonl`). Returns clips, newly aligned clips, audio and wall seconds."""
    manifest, out = Path(manifest_path), Path(out_path)
    with manifest.open("rb") as handle:
        records = [orjson.loads(line) for line in handle if line.strip()]
    cache = AlignmentCache(Path(cache_path) if cache_path else out.with_suffix(".cache.jsonl"))
    runner = aligner or ReferenceAligner(workers=workers, cache=cache)
    if runner.cache is None:
        runner.cache = cache
    paths = [_resolve(_audio_field(r), manifest) for r in records]
    texts = [str(r["text"]) for r in records]
    before = len(runner.cache) if runner.cache is not None else 0
    started = time.perf_counter()
    runner.load()
    load_s = time.perf_counter() - started
    started = time.perf_counter()
    results = runner.align_many(list(zip(paths, texts, strict=True)))
    wall = time.perf_counter() - started
    fresh = (len(runner.cache) - before) if runner.cache is not None else len(results)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("wb") as handle:
        for record, path, item in zip(records, paths, results, strict=True):
            row = {
                "clip_id": record.get("clip_id", str(path)),
                "audio": str(path),
                **item.transcript.to_json(),
                "alignment": item.alignment.to_json(),
            }
            handle.write(orjson.dumps(row) + b"\n")
    os.replace(tmp, out)
    audio_s = sum(item.transcript.duration_s for item in results)
    return {
        "clips": float(len(results)),
        "aligned": float(fresh),
        "audio_s": audio_s,
        "load_s": load_s,
        "wall_s": wall,
        "rtf": wall / audio_s if audio_s and fresh == len(results) else float("nan"),
    }


def read_alignments(path: Path | str) -> dict[str, tuple[Transcript, ReferenceAlignment]]:
    """`align_manifest` output by clip id: the CTC transcript and the reference alignment."""
    out: dict[str, tuple[Transcript, ReferenceAlignment]] = {}
    with Path(path).open("rb") as handle:
        for line in handle:
            if line.strip():
                record = orjson.loads(line)
                out[str(record["clip_id"])] = (
                    Transcript.from_json(record),
                    ReferenceAlignment.from_json(record["alignment"]),
                )
    return out


def _audio_field(record: dict[str, Any]) -> str:
    for name in AUDIO_KEYS:
        value = record.get(name)
        if isinstance(value, str) and value:
            return value
    raise KeyError(f"manifest record has none of {AUDIO_KEYS}: {sorted(record)}")


def _resolve(path: str, manifest: Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    beside = manifest.parent / candidate
    return beside if beside.exists() else candidate


def transcribe_manifest(
    manifest_path: Path | str,
    out_path: Path | str,
    *,
    model: str | None = None,
    engine: Engine = "whisper",
    workers: int = 4,
    cache_path: Path | str | None = None,
    transcriber: Transcriber | None = None,
) -> dict[str, float]:
    """Transcribe every clip of a JSONL manifest and write one record per clip to `out_path`.

    Records need an audio path under one of `AUDIO_KEYS` (relative paths resolve against the working directory,
    then the manifest's folder) and may carry a `clip_id`. The cache (default: `<out>.cache.jsonl`) makes the run
    resumable. Returns timing: clips, newly transcribed clips, audio seconds, model load and transcription wall
    seconds, and the real-time factor (NaN when part of the run came from the cache).
    """
    manifest, out = Path(manifest_path), Path(out_path)
    with manifest.open("rb") as handle:
        records = [orjson.loads(line) for line in handle if line.strip()]
    cache = TranscriptCache(Path(cache_path) if cache_path else out.with_suffix(".cache.jsonl"))
    asr = transcriber or Transcriber(model, engine=engine, workers=workers, cache=cache)
    if asr.cache is None:
        asr.cache = cache
    paths = [_resolve(_audio_field(r), manifest) for r in records]
    before = len(asr.cache) if asr.cache is not None else 0
    started = time.perf_counter()
    asr.load()
    load_s = time.perf_counter() - started
    started = time.perf_counter()
    results = asr.transcribe_many(paths)
    wall = time.perf_counter() - started
    fresh = (len(asr.cache) - before) if asr.cache is not None else len(results)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("wb") as handle:
        for record, path, item in zip(records, paths, results, strict=True):
            row = {"clip_id": record.get("clip_id", str(path)), "audio": str(path), **item.to_json()}
            handle.write(orjson.dumps(row) + b"\n")
    os.replace(tmp, out)
    audio_s = sum(t.duration_s for t in results)
    return {
        "clips": float(len(results)),
        "transcribed": float(fresh),
        "audio_s": audio_s,
        "load_s": load_s,
        "wall_s": wall,
        "rtf": wall / audio_s if audio_s and fresh == len(results) else float("nan"),
    }


def read_transcripts(path: Path | str) -> dict[str, Transcript]:
    """`transcribe_manifest` output by clip id."""
    out: dict[str, Transcript] = {}
    with Path(path).open("rb") as handle:
        for line in handle:
            if line.strip():
                record = orjson.loads(line)
                out[str(record["clip_id"])] = Transcript.from_json(record)
    return out


def _main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Transcribe a clip manifest with the defect layer's ASR recipe")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--engine",
        choices=("whisper", "ctc", "parakeet", "odesa-mini", "granite-ctc", "align", "granite-align"),
        default="whisper",
        help="align/granite-align: the CTC transcript plus the forced alignment of each record's `text`",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Default: large-v3 for whisper, wav2vec2 for ctc/align, Parakeet-TDT v3 for parakeet, "
        "odesa-1-mini for odesa-mini, Granite-5.0-470M-TurboCTC for granite-ctc/granite-align",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args(None if argv is None else list(argv))
    if args.engine == "align":
        aligner = ReferenceAligner(args.model, workers=args.workers)
        stats = align_manifest(args.manifest, args.out, workers=args.workers, cache_path=args.cache, aligner=aligner)
    elif args.engine == "granite-align":
        aligner = GraniteCtcAligner(args.model, workers=args.workers)
        stats = align_manifest(args.manifest, args.out, workers=args.workers, cache_path=args.cache, aligner=aligner)
    else:
        stats = transcribe_manifest(
            args.manifest, args.out, model=args.model, engine=args.engine, workers=args.workers, cache_path=args.cache
        )
    print(orjson.dumps(stats).decode())


if __name__ == "__main__":
    _main()
