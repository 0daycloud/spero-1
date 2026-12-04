"""Spero-1 acoustic model loader: Qwen3-TTS 1.7B Base + verified Odesa-v2 safetensors adapters + FastLoop Triton."""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from safetensors.torch import load_file
from torch import nn

from spero_tts.renderer.fast_loop import (
    CAPTURE_FRAMES,
    COUNTERS,
    TAKES,
    BatchRowSampling,
    Stopped,
)
from spero_tts.renderer.fast_loop import (
    install as install_fast_loop,
)
from spero_tts.renderer.stream import STREAM_PROFILES, Shaper, StreamSettings, load_voice_levels
from spero_tts.renderer.stream_decode import TakeStream
from spero_tts.text.normalise import normalise

Audio = npt.NDArray[np.float32]

DEFAULT_REPO_ID = "cloud0day3/spero-1"
DEFAULT_BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DEFAULT_BASE_REVISION = "fd4b254389122332181a7c3db7f27e918eec64e3"
SAMPLE_RATE = 24000
FRAMES_PER_SECOND = 12.5
CAP_SLACK_SECONDS = 10.0

HETERO_6STREAM_TEMPS: tuple[float, ...] = (0.78, 0.84, 0.88, 0.90, 0.93, 0.95)
HETERO_6STREAM_TOP_PS: tuple[float, ...] = (0.94, 0.96, 0.98, 1.00, 0.98, 0.98)
HETERO_6STREAM_REPS: tuple[float, ...] = (1.06, 1.05, 1.05, 1.05, 1.05, 1.04)

DEFAULT_SAMPLING: dict[str, Any] = {
    "language": "English",
    "x_vector_only_mode": True,
    "non_streaming_mode": False,
    "do_sample": True,
    "temperature": 0.9,
    "top_k": 50,
    "top_p": 1.0,
    "repetition_penalty": 1.05,
    "subtalker_dosample": True,
    "subtalker_temperature": 0.9,
    "subtalker_top_k": 50,
    "subtalker_top_p": 1.0,
    "max_new_tokens": 8192,
    "length_cap_seconds_per_char": 0.2,
}
_CALL_KEYS = ("language", "x_vector_only_mode", "non_streaming_mode", "length_cap_seconds_per_char")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_lora_pairs(
    tensors: Mapping[str, torch.Tensor], lora_rank: int, lora_alpha: float
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    scale = float(lora_alpha) / int(lora_rank)
    a_suffix = ".adapter.lora_a"
    b_suffix = ".adapter.lora_b"
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in tensors.items():
        if key.endswith(a_suffix):
            pairs.setdefault(key[: -len(a_suffix)], {})["a"] = value
        elif key.endswith(b_suffix):
            pairs.setdefault(key[: -len(b_suffix)], {})["b"] = value
        else:
            raise KeyError(f"unexpected adapter tensor key: {key!r}")
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for prefix, ab in pairs.items():
        if "a" not in ab or "b" not in ab:
            raise KeyError(f"adapter module {prefix!r} missing lora_a or lora_b")
        out[prefix] = (ab["a"], ab["b"])
    return out, scale


def build_inplace_weight_bank(
    talker: nn.Module,
    anchor: tuple[Mapping[str, torch.Tensor], int, float] | None,
    voices: Mapping[str, tuple[Mapping[str, torch.Tensor] | None, int, float, bool]],
) -> tuple[dict[str, nn.Linear], dict[str | None, dict[str, torch.Tensor]]]:
    """Build a CUDA-graph-safe CPU-RAM weight bank (`base + anchor + voice_delta`) in exact FP32->model_dtype."""
    anchor_pairs, anchor_scale = _extract_lora_pairs(*anchor) if anchor is not None else ({}, 0.0)
    parsed_voices: dict[str, tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float, bool]] = {}
    all_prefixes: set[str] = set(anchor_pairs)
    for vkey, (vtensors, vrank, valpha, stack_anchor) in voices.items():
        if vtensors is not None:
            vp, vs = _extract_lora_pairs(vtensors, vrank, valpha)
            all_prefixes.update(vp)
            parsed_voices[vkey] = (vp, vs, stack_anchor)
        else:
            parsed_voices[vkey] = ({}, 0.0, stack_anchor)

    named_mods = dict(talker.named_modules())
    target_modules: dict[str, nn.Linear] = {}
    base_cpu: dict[str, torch.Tensor] = {}
    for prefix in sorted(all_prefixes):
        mod = named_mods.get(prefix)
        if mod is None or not isinstance(mod, nn.Linear):
            raise KeyError(f"adapter target {prefix!r} is not an nn.Linear on talker")
        target_modules[prefix] = mod
        base_cpu[prefix] = mod.weight.detach().cpu().clone()

    weight_bank: dict[str | None, dict[str, torch.Tensor]] = {None: base_cpu}
    with torch.no_grad():
        for vkey, (vp, vs, stack_anchor) in parsed_voices.items():
            if not vp and not stack_anchor:
                continue
            merged_v: dict[str, torch.Tensor] = {}
            for prefix, w_base in base_cpu.items():
                w_fp32 = w_base.float()
                if stack_anchor and prefix in anchor_pairs:
                    a0, b0 = anchor_pairs[prefix]
                    w_fp32 = w_fp32 + anchor_scale * (b0.float().cpu() @ a0.float().cpu())
                if prefix in vp:
                    a1, b1 = vp[prefix]
                    w_fp32 = w_fp32 + vs * (b1.float().cpu() @ a1.float().cpu())
                merged_v[prefix] = w_fp32.to(dtype=w_base.dtype).contiguous()
            weight_bank[vkey] = merged_v
    return target_modules, weight_bank


def switch_inplace_weights(
    target_modules: Mapping[str, nn.Linear],
    weight_bank: Mapping[str | None, Mapping[str, torch.Tensor]],
    route_key: str | None,
) -> None:
    """Copy pre-merged weights into fixed GPU addresses (preserving CUDA-graph weight pointers)."""
    src_map = weight_bank[route_key]
    has_cuda = False
    with torch.no_grad():
        for prefix, mod in target_modules.items():
            if mod.weight.is_cuda:
                has_cuda = True
            mod.weight.copy_(src_map[prefix], non_blocking=has_cuda)
    if has_cuda:
        torch.cuda.synchronize()


def _max_new_tokens(texts: Sequence[str], settings: Mapping[str, Any]) -> int:
    per_char = settings.get("length_cap_seconds_per_char")
    if not per_char:
        return int(settings["max_new_tokens"])
    longest = max(len(t) for t in texts)
    cap = math.ceil(FRAMES_PER_SECOND * (float(per_char) * longest + CAP_SLACK_SECONDS))
    return min(int(settings["max_new_tokens"]), cap)


def resolve_weights_dir(
    repo_id_or_path: str | Path = DEFAULT_REPO_ID,
    *,
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    """Return local directory containing `weights/manifest.json` (downloading from HF Hub if needed)."""
    p = Path(repo_id_or_path)
    if p.is_dir():
        if (p / "weights" / "manifest.json").is_file():
            return p / "weights"
        if (p / "manifest.json").is_file():
            return p
        raise FileNotFoundError(f"{p}: no weights/manifest.json found")
    from huggingface_hub import snapshot_download

    local = Path(
        snapshot_download(
            repo_id=str(repo_id_or_path),
            revision=revision,
            token=token,
            allow_patterns=["weights/*", "config.json"],
        )
    )
    return local / "weights"


def load_verified_manifest(weights_dir: Path, *, verify_sha256: bool = True) -> dict[str, Any]:
    """Read and SHA-256-verify `weights/manifest.json`."""
    mp = weights_dir / "manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"missing manifest: {mp}")
    data = json.loads(mp.read_text(encoding="utf-8"))

    def _check(filename: str, expected: str | None) -> Path:
        fp = weights_dir / filename
        if not fp.is_file():
            raise FileNotFoundError(f"missing weight file referenced by manifest: {fp}")
        if verify_sha256 and expected:
            actual = _sha256_file(fp)
            if actual != expected:
                raise ValueError(f"sha256 mismatch for {filename}: expected {expected[:12]}, got {actual[:12]}")
        return fp

    anchor = data.get("anchor")
    if isinstance(anchor, dict) and anchor.get("file"):
        _check(str(anchor["file"]), anchor.get("sha256"))
    _check(str(data["voices_file"]), data.get("voices_sha256"))
    for _vid, entry in data["voices"].items():
        if entry.get("adapter"):
            _check(str(entry["adapter"]), entry.get("sha256"))
    return data


class SperoModel:
    """In-process Spero-1 acoustic generator (Qwen3-TTS 1.7B Base + verified Odesa-v2 adapters + Triton FastLoop)."""

    def __init__(
        self,
        repo_id_or_path: str | Path = DEFAULT_REPO_ID,
        *,
        base_model: str | Path | None = None,
        base_revision: str | None = None,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        fast_loop: bool | None = None,
        capture_frames: int | None = None,
        verify_sha256: bool = True,
        token: str | None = None,
    ) -> None:
        self.weights_dir = resolve_weights_dir(repo_id_or_path, token=token)
        self.manifest = load_verified_manifest(self.weights_dir, verify_sha256=verify_sha256)
        self.version = str(self.manifest.get("version", "spero-1.0"))
        self.sample_rate = int(self.manifest.get("sample_rate", SAMPLE_RATE))
        self.base_model = str(base_model or self.manifest.get("base_model") or DEFAULT_BASE_MODEL)
        default_rev = str(self.manifest.get("base_revision") or DEFAULT_BASE_REVISION)
        self.base_revision = (
            base_revision if base_revision is not None else (None if Path(self.base_model).exists() else default_rev)
        )
        default_dev = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = device or default_dev
        if dtype is not None:
            self.dtype = dtype
        elif self.device.startswith("cuda"):
            self.dtype = torch.bfloat16
        else:
            self.dtype = torch.float32

        self.voices: tuple[str, ...] = tuple(sorted(self.manifest["voices"].keys()))
        self.normalised_slot5 = bool(self.manifest.get("normalised_slot5", True))
        self.hetero_6stream = bool(self.manifest.get("hetero_6stream", True))
        self.salt_text = bool(self.manifest.get("salt_text", True))
        self.fitted_stream_levels: dict[str, StreamSettings] = load_voice_levels()

        self._lock = threading.Lock()
        self._model: Any = None
        self._inplace_targets: dict[str, nn.Linear] = {}
        self._weight_bank: dict[str | None, dict[str, torch.Tensor]] = {}
        self._active_voice: str | None = None
        self.tags: dict[str, torch.Tensor] = {}
        self.fast_loop: Any = None
        self._hetero_sampling: Any = None
        self._want_fast_loop = self.device.startswith("cuda") if fast_loop is None else bool(fast_loop)
        self._capture_frames = capture_frames
        self._token = token

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import qwen_tts  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("qwen-tts is required to load Spero-1. Install with: pip install qwen-tts") from exc

        base_path = str(self.base_model)
        if not Path(base_path).exists() and self.base_revision:
            from huggingface_hub import snapshot_download

            base_path = snapshot_download(repo_id=self.base_model, revision=self.base_revision, token=self._token)

        self._model = qwen_tts.Qwen3TTSModel.from_pretrained(
            base_path,
            device_map=self.device,
            dtype=self.dtype,
            attn_implementation="sdpa",
        )

        # Load verified anchor + per-voice LoRA adapters into CUDA-graph-safe CPU-RAM weight bank.
        anchor_cfg = self.manifest.get("anchor")
        anchor_tuple = None
        if isinstance(anchor_cfg, dict) and anchor_cfg.get("file"):
            anchor_tensors = load_file(str(self.weights_dir / str(anchor_cfg["file"])))
            anchor_tuple = (anchor_tensors, int(anchor_cfg["lora_rank"]), float(anchor_cfg["lora_alpha"]))

        voice_tuples: dict[str, tuple[Mapping[str, torch.Tensor] | None, int, float, bool]] = {}
        for vid, vcfg in self.manifest["voices"].items():
            vtensors = load_file(str(self.weights_dir / str(vcfg["adapter"]))) if vcfg.get("adapter") else None
            voice_tuples[vid] = (
                vtensors,
                int(vcfg.get("lora_rank", 32)),
                float(vcfg.get("lora_alpha", 32.0)),
                bool(vcfg.get("stack_on_anchor", True)),
            )

        self._inplace_targets, self._weight_bank = build_inplace_weight_bank(
            self._model.model.talker, anchor_tuple, voice_tuples
        )
        self.tags = load_file(str(self.weights_dir / str(self.manifest["voices_file"])))

        initial_voice = self.voices[0]
        switch_inplace_weights(self._inplace_targets, self._weight_bank, initial_voice)
        self._active_voice = initial_voice

        if self._want_fast_loop and self.device.startswith("cuda"):
            frames = (
                int(self._capture_frames)
                if self._capture_frames is not None
                else int(os.environ.get("SPERO_FAST_CAPTURE_FRAMES", CAPTURE_FRAMES))
            )
            self.fast_loop = install_fast_loop(
                self._model.model.talker,
                DEFAULT_SAMPLING,
                capture_frames=frames,
                salt_text=self.salt_text,
                heterogeneous=self.hetero_6stream,
            )
            if self.hetero_6stream:
                self._hetero_sampling = BatchRowSampling.from_sequences(
                    HETERO_6STREAM_TEMPS,
                    HETERO_6STREAM_TOP_PS,
                    HETERO_6STREAM_REPS,
                    top_k=None,
                    device=self.fast_loop.device,
                )
                self.fast_loop.row_sampling = self._hetero_sampling

    def _switch_voice(self, voice: str) -> None:
        if voice not in self.tags:
            raise ValueError(f"unknown voice {voice!r}; available voices: {list(self.voices)}")
        if voice != self._active_voice:
            switch_inplace_weights(self._inplace_targets, self._weight_bank, voice)
            if self.fast_loop is not None:
                self.fast_loop.refresh_fused_weights()
            self._active_voice = voice

    def _voice_prompt(self, voice: str) -> list[Any]:
        from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem  # type: ignore[import-not-found]

        self._switch_voice(voice)
        model = self._model.model
        vec = self.tags[voice].to(device=model.device, dtype=model.dtype)
        return [VoiceClonePromptItem(ref_code=None, ref_spk_embedding=vec, x_vector_only_mode=True, icl_mode=False)]

    def _loop_counts(self) -> dict[str, int] | None:
        if self.fast_loop is None:
            return None
        return {name: int(getattr(self.fast_loop, name, 0)) for name in COUNTERS}

    def _seed(self, seed: int) -> None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    def render_many(
        self,
        texts: Sequence[str],
        voice: str,
        *,
        seed: int = 0,
        settings: Mapping[str, Any] | None = None,
    ) -> tuple[list[Audio], int, dict[str, int] | None]:
        """Generate a batch of takes (supports in-batch Slot-5 normalised candidate when len(texts) == 6)."""
        self.load()
        cfg = {**DEFAULT_SAMPLING, **(settings or {})}
        sampling = {k: v for k, v in cfg.items() if k not in _CALL_KEYS}
        text_list = list(texts)

        with self._lock:
            before = self._loop_counts()
            prompt = self._voice_prompt(voice)
            loop = self.fast_loop
            if loop is not None and loop.salt_text:
                loop.call_seed = int(seed)
                loop.call_text = text_list[0] if text_list else ""

            want_slot5 = (
                self.normalised_slot5
                and len(text_list) == 6
                and len(set(text_list)) == 1
                and (loop is None or loop.listener is None)
            )
            norm_text = ""
            if want_slot5:
                raw_text = text_list[0]
                candidate = normalise(raw_text)
                if candidate and candidate != raw_text:
                    norm_text = candidate

            slot5_in_batch = bool(norm_text) and not bool(cfg.get("non_streaming_mode", False))
            call_texts = [*text_list[:5], norm_text] if slot5_in_batch else text_list
            sampling["max_new_tokens"] = _max_new_tokens(call_texts, cfg)
            self._seed(seed)
            wavs, sr = self._model.generate_voice_clone(
                text=call_texts,
                language=cfg["language"],
                voice_clone_prompt=prompt,
                non_streaming_mode=cfg["non_streaming_mode"],
                **sampling,
            )
            audios = [np.asarray(w, dtype=np.float32) for w in wavs]

            if norm_text and not slot5_in_batch and len(audios) == 6:
                if loop is not None and loop.salt_text:
                    loop.call_seed = int(seed) + 5
                    loop.call_text = norm_text
                self._seed(int(seed) + 5)
                sampling_1 = {**sampling, "max_new_tokens": _max_new_tokens([norm_text], cfg)}
                norm_wavs, _ = self._model.generate_voice_clone(
                    text=[norm_text],
                    language=cfg["language"],
                    voice_clone_prompt=prompt,
                    non_streaming_mode=cfg["non_streaming_mode"],
                    **sampling_1,
                )
                if norm_wavs:
                    audios[5] = np.asarray(norm_wavs[0], dtype=np.float32)

            after = self._loop_counts()
            delta = (
                {k: after[k] - before[k] for k in COUNTERS}
                if before is not None and after is not None
                else None
            )
            return audios, int(sr), delta

    def stream_take(
        self,
        text: str,
        voice: str,
        emit: Callable[[Audio, bool], None],
        *,
        seed: int = 0,
        fitted_level: bool = True,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> None:
        """Stream a single utterance in real time with `TakeStream` + `level2` fitted gain shaping."""
        self.load()
        profile = STREAM_PROFILES["level2" if fitted_level else "v1"]
        stream_settings = profile.level_for(voice, self.fitted_stream_levels)
        shaper = Shaper(self.sample_rate, stream_settings)

        def shaped_emit(raw_piece: Audio, final: bool) -> None:
            shaped = shaper.feed(raw_piece)
            if final:
                tail = shaper.finish()
                if tail.size:
                    shaped = np.concatenate((shaped, tail)) if shaped.size else tail
            if shaped.size or final:
                emit(shaped, final)

        with self._lock:
            loop = self.fast_loop
            if loop is None:
                # Non-CUDA / no-FastLoop fallback: render single take and emit shaped output.
                audios, _, _ = self._render_unlocked([text], voice, seed=seed)
                shaped_emit(audios[0], True)
                return

            prompt = self._voice_prompt(voice)
            cfg = dict(DEFAULT_SAMPLING)
            sampling = {k: v for k, v in cfg.items() if k not in _CALL_KEYS}
            sampling["max_new_tokens"] = _max_new_tokens([text], cfg)

            decoder = self._model.model.speech_tokenizer.model.decoder
            take_stream = TakeStream(decoder, shaped_emit, cancelled=cancelled)
            emitted_any = False

            def _wrapped_emit(raw_piece: Audio, final: bool) -> None:
                nonlocal emitted_any
                emitted_any = True
                shaped_emit(raw_piece, final)

            take_stream.emit = _wrapped_emit
            loop.listener = take_stream.frame
            loop.first_row = None
            loop.listen_row = 0
            if loop.salt_text:
                loop.call_seed = int(seed)
                loop.call_text = text
            try:
                self._seed(seed)
                wavs, _ = self._model.generate_voice_clone(
                    text=[text] * TAKES,
                    language=cfg["language"],
                    voice_clone_prompt=prompt,
                    non_streaming_mode=cfg["non_streaming_mode"],
                    **sampling,
                )
            except Stopped:
                wavs = None
            finally:
                loop.listener = None
                loop.first_row = None
                loop.listen_row = 0

            if wavs is not None and not emitted_any and not take_stream.was_cancelled:
                shaped_emit(np.asarray(wavs[0], dtype=np.float32), True)

    def _render_unlocked(self, texts: list[str], voice: str, *, seed: int) -> tuple[list[Audio], int, None]:
        prompt = self._voice_prompt(voice)
        cfg = dict(DEFAULT_SAMPLING)
        sampling = {k: v for k, v in cfg.items() if k not in _CALL_KEYS}
        sampling["max_new_tokens"] = _max_new_tokens(texts, cfg)
        self._seed(seed)
        wavs, sr = self._model.generate_voice_clone(
            text=texts,
            language=cfg["language"],
            voice_clone_prompt=prompt,
            non_streaming_mode=cfg["non_streaming_mode"],
            **sampling,
        )
        return [np.asarray(w, dtype=np.float32) for w in wavs], int(sr), None
