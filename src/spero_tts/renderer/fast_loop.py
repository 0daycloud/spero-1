"""The fast generation loop for Qwen3-TTS: Hugging Face `generate`'s tokens, with far less time around the kernels.

`docs/fast-engine.md` is the goal and the rule, and clause 1 asks for exact tokens first, so this loop changes **how**
the model's steps are driven, never **what** they compute. For one call with the same seed, on the same GPU and dtype,
it runs the same GPU kernels on the same shapes in the same order and draws the same random numbers in the same order.

The old path, per audio frame (12.5 a second): one talker step (28 layers of 2048) around a nested
`code_predictor.generate` of 15 steps (5 layers of 1024). Each step goes through `generate`'s input preparation,
stopping criteria and output dataclasses, `nn.Module.__call__`, a `DynamicCache` that concatenates every key and value,
a mask function, a tensor read for the stop check and a validity check inside `torch.multinomial`. The GPU is mostly
idle: `reports/fast-engine/profile-2026-11-06.md`.

This loop:

- **Preallocates keys and values:** one tensor per layer at full length; a step writes its slot and attends over a view.
  The attention kernel sees the values and the shape it saw from `DynamicCache`.
- **Calls the weights directly:** `F.linear` and friends, with no `nn.Module.__call__`, `ModelOutput` or `generate`.
- **Computes the rotary tables once:** from the model's own rotary modules, for all positions.
- **Reads the GPU once a frame:** only the stop check waits.
- **Samples with the kernels `torch.multinomial` runs:** `multinomial(p, 1)` is `argmax(p / q)` with `q` drawn by
  `exponential_(1)` (`Distributions.cpp`). Here the draw is made directly, in the same order with the same shape,
  without the validity reads. Finished rows stay in the batch and keep drawing, as in `generate`: the numbers they
  consume are what the other rows' next draws depend on.
- **Records CUDA graphs** (`graphs=True`): the kernels of one whole frame of the code predictor and of one talker step
  at each length are recorded from the eager code and replayed, which launches the same kernels with no Python and no
  per-op dispatch. The random numbers are still drawn eagerly between replays, in the old loop's order. A talker step
  has one graph per length, recorded by `capture_ahead` when the model loads; a longer step, or another batch size, runs
  eagerly (the same tokens), because recording takes several times longer than running.

**Left to the old loop**, unchanged, so the variant can always answer: anything but the served call. `served_sampling`
is an allow-list of exactly what `Qwen3TTSForConditionalGeneration.generate` passes, with the values it passes; anything
else goes to the original `generate`, and so does a generation config that sets something the loop does not do
(`_foreign`), padding (a mask: the locked voices' prompts all have one length) and a length over the buffers' capacity
(`max_frames`).

**Failing as the old loop fails.** `multinomial` raises on an invalid distribution; this loop's draw cannot, so each
draw also notes whether the probabilities were finite (`_note_valid`), the once-a-frame read looks at it and raises the
same error, and a render fails with a 503 instead of returning noise.

**What it did** is in `counters`, and the base worker carries them in its `ready` message and in each reply. A recording
that fails at load (the GPU full, say) costs the speed, never the service: `capture_ahead` frees what it took and
carries on with fewer graphs, which give the same tokens.

`install` replaces `talker.generate` on the instance. Nothing in `qwen_tts` is edited, and `model.generate`, which
builds the prompt and truncates each take at its stop token, runs as it did; `_Output` gives it what it reads back.

**A listener** (`FastLoop.listener`, `spero.renderer.stream_decode`) is told, at each frame's one read, how many
frames of the first row are whole and whether that row is still running, so a streamed take can be decoded while the
call runs. It draws no random number and changes no buffer, so the tokens are the ones the call makes without it; it
ends the call by raising `Stopped` once it has what it wants (the other rows' remaining frames are nobody's).

**Two settings for development, both off unless set around one call** (`reports/stream/candidate-2-dev-2026-11-17.md`):

- `FastLoop.first_row` (`RowSampling`) draws the first row's first-codebook tokens (the talker's) under other
  settings: a lower temperature and a top-p, for all of its frames or its first ones. The other rows' draws, the
  predictor's and every random number are as they were, so rows 1 to 5 keep their tokens and row 0's draws use the
  same noise. Those talker steps run eagerly; the predictor's recorded frame still replays.
- `FastLoop.probe_frames` records, for every row and each of its first draws, the log-probability of the drawn token
  under the distribution it was drawn from and that distribution's entropy (`FastLoop.probed`). Those talker steps
  run eagerly too, which gives the same tokens.

With neither set, `_run` takes exactly the path it took before: no other kernel, no other draw.
"""

from __future__ import annotations

import gc
import hashlib
import math
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

DTYPE_SCORES = torch.float32
MIN_NEW_TOKENS = 2
"""What `Qwen3TTSForConditionalGeneration.generate` always passes."""
PROMPT_LENGTH = 10
"""The talker's prompt in a locked voice: 3 role tokens, 4 language tags, the speaker's slot, a pad, one text token."""
TAKES = 6
"""The renderer's takes of one text in one call, the batch size worth recording (`spero.renderer.engine.Options.n`)."""
CAPTURE_FRAMES = 640
"""Talker steps recorded when the model loads: 51 s of audio in one take, more than 600 characters usually make. A
longer take continues eagerly. Worth it where the CPU is the limit, not where the GPU is (`reports/fast-engine/`, with
six takes): on the A100's Xeon 2.20 GHz, 0.30 s per second of audio against 0.45 with none recorded, for about 170 s of
loading and 8 GB a process; on the H100's Xeon 8481C the same 0.22 either way. `SPERO_FAST_CAPTURE_FRAMES` sets it (0 on
the H100)."""
MAX_FRAMES_DEFAULT = 2100
"""Frames the buffers hold. The longest whole text is `SERVED_MAX_CHARS` (600): 12.5 x (0.2 x 600 + 10) = 1,625 frames
by the adapter's cap (`max_new_tokens`). A call that could run longer goes to the old loop."""


@dataclass(frozen=True, slots=True)
class Sampling:
    """The served settings of one talker call."""

    max_new_tokens: int
    min_new_tokens: int
    top_k: int
    temperature: float
    sub_top_k: int
    sub_temperature: float
    eos: int
    repetition_penalty: float
    suppress: tuple[int, ...]

    @property
    def recorded(self) -> tuple[int, float, int, float, int, float]:
        """What a recorded graph holds. `max_new_tokens`, `min_new_tokens` and `suppress` are read between replays."""
        return (self.top_k, self.temperature, self.sub_top_k, self.sub_temperature, self.eos, self.repetition_penalty)


SAMPLING_KEYS = frozenset(
    {
        "max_new_tokens",
        "min_new_tokens",
        "do_sample",
        "top_k",
        "top_p",
        "temperature",
        "subtalker_dosample",
        "subtalker_top_k",
        "subtalker_top_p",
        "subtalker_temperature",
        "eos_token_id",
        "repetition_penalty",
        "suppress_tokens",
        "output_hidden_states",
        "return_dict_in_generate",
    }
)
"""The settings `Qwen3TTSForConditionalGeneration.generate` passes `talker.generate`."""
INPUT_KEYS = frozenset({"inputs_embeds", "attention_mask", "trailing_text_hidden", "tts_pad_embed"})
"""And its tensors. Nothing else may reach the fast path: `generate` would act on it and this loop would not."""
TOKEN_KEYS = frozenset({"pad_token_id", "bos_token_id"})
"""What a generation config may set without changing a row's tokens up to its stop."""
PREDICTOR_KEYS = frozenset(
    {"do_sample", "top_k", "top_p", "temperature", "max_new_tokens", "output_hidden_states", "return_dict_in_generate"}
)
"""What the talker's forward passes the nested `code_predictor.generate`, which overrides that config."""
_MISSING = object()


def served_sampling(kwargs: dict[str, Any], generation_config: Any = None) -> Sampling | None:
    """The settings of a `talker.generate` call this loop reproduces, or None when the old loop must take it. An
    allow-list: an unknown name, a None, or a value `generate` would treat differently from the served one goes to the
    old loop. `top_p`, `suppress_tokens` and `min_new_tokens`, when absent, are read where `generate` reads them, from
    the talker's generation config."""

    def configured(name: str) -> Any:
        return kwargs[name] if name in kwargs else getattr(generation_config, name, _MISSING)

    if set(kwargs) - SAMPLING_KEYS - INPUT_KEYS or any(value is None for value in kwargs.values()):
        return None
    required = (
        "max_new_tokens",
        "do_sample",
        "top_k",
        "temperature",
        "subtalker_dosample",
        "subtalker_top_k",
        "subtalker_top_p",
        "subtalker_temperature",
        "eos_token_id",
        "repetition_penalty",
    )
    if any(name not in kwargs for name in required):
        return None
    if kwargs["do_sample"] is not True or kwargs["subtalker_dosample"] is not True:
        return None
    if kwargs.get("output_hidden_states", True) is not True or kwargs.get("return_dict_in_generate", True) is not True:
        return None  # `Qwen3TTSForConditionalGeneration.generate` reads the codes from there
    top_p, suppress, min_new = (configured(n) for n in ("top_p", "suppress_tokens", "min_new_tokens"))
    if top_p is _MISSING or suppress is _MISSING or min_new is _MISSING:
        return None
    if top_p is None or float(top_p) != 1.0 or float(kwargs["subtalker_top_p"]) != 1.0:
        return None
    top_k, sub_top_k = kwargs["top_k"], kwargs["subtalker_top_k"]
    temperature, sub_temperature = float(kwargs["temperature"]), float(kwargs["subtalker_temperature"])
    penalty = float(kwargs["repetition_penalty"])
    if top_k <= 0 or sub_top_k <= 0 or temperature <= 0 or sub_temperature <= 0 or penalty <= 0:
        return None
    if temperature == 1.0 or sub_temperature == 1.0 or penalty == 1.0:
        return None  # `generate` adds no such step at exactly 1; not served, so not reproduced
    eos = kwargs["eos_token_id"]
    if not isinstance(eos, int) or isinstance(eos, bool):
        return None
    suppressed = tuple(int(i) for i in suppress or ())
    if eos in suppressed:
        return None  # the loop lifts the stop token's ban at `min_new_tokens`; `generate` would keep suppressing it
    return Sampling(
        max_new_tokens=int(kwargs["max_new_tokens"]),
        min_new_tokens=int(min_new or 0),
        top_k=int(top_k),
        temperature=temperature,
        sub_top_k=int(sub_top_k),
        sub_temperature=sub_temperature,
        eos=eos,
        repetition_penalty=penalty,
        suppress=suppressed,
    )


def sampling_for(talker: Any, defaults: dict[str, Any]) -> Sampling:
    """The settings a served call will have, from the base's card defaults, for recording ahead of the first call.
    Should a call differ in what a graph holds, the graphs are dropped (`FastLoop._buffers`), never replayed."""
    config = talker.config
    sampling = served_sampling(
        {
            **{name: value for name, value in defaults.items() if name in SAMPLING_KEYS},
            "max_new_tokens": int(defaults["max_new_tokens"]),
            "min_new_tokens": MIN_NEW_TOKENS,
            "eos_token_id": int(config.codec_eos_token_id),
            "suppress_tokens": [],
        }
    )
    if sampling is None:
        raise ValueError("the base's defaults are not the served settings this loop reproduces")
    return sampling


def _foreign(generation_config: Any, allowed: frozenset[str]) -> list[str]:
    """What a model's generation config sets beyond its defaults and `allowed`: `generate` would apply it, this loop
    would not. `_from_model_config` and the version are bookkeeping."""
    set_there = generation_config.to_diff_dict()
    return sorted(set(set_there) - allowed - {"transformers_version", "_from_model_config"})


def top_k_probs(scores: Tensor, temperature: float, top_k: int) -> Tensor:
    """`TemperatureLogitsWarper`, `TopKLogitsWarper` and `softmax`, as `generate` applies them."""
    scores = scores / temperature
    kth = torch.topk(scores, min(top_k, scores.size(-1)))[0][..., -1, None]
    return F.softmax(scores.masked_fill(scores < kth, -float("inf")), dim=-1)


def nucleus_probs(scores: Tensor, temperature: float, top_k: int, top_p: float) -> Tensor:
    """`TemperatureLogitsWarper`, `TopKLogitsWarper`, `TopPLogitsWarper` (one token kept at least) and `softmax`, in
    the order `generate` applies them. At `top_p` 1 it is `top_k_probs`."""
    if top_p >= 1.0:
        return top_k_probs(scores, temperature, top_k)
    scores = scores / temperature
    kth = torch.topk(scores, min(top_k, scores.size(-1)))[0][..., -1, None]
    scores = scores.masked_fill(scores < kth, -float("inf"))
    ordered, order = torch.sort(scores, descending=False, stable=True)
    remove = ordered.softmax(dim=-1).cumsum(dim=-1) <= (1 - top_p)
    remove[..., -1:] = False
    return F.softmax(scores.masked_fill(remove.scatter(-1, order, remove), -float("inf")), dim=-1)


def content_salted_seed(seed: int, text: str, *, salt: str = "") -> int:
    """Deterministic 63-bit PRNG seed derived from `(seed, text, salt)` via SHA-256.

    Breaks cross-prompt fixed-seed slot correlation (e.g. slot-3 voice stray) while remaining 100% deterministic
    for identical `(seed, text, salt)` inputs.
    """
    digest = hashlib.sha256(f"{int(seed)}\x00{text}\x00{salt}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFF_FFFF_FFFF_FFFF


def _content_fingerprint_seed(seed: int, prompt: Tensor, trailing: Tensor) -> int:
    """Fallback content-salted seed hashed from prompt/trailing embeddings when `call_text` was not supplied."""
    h = hashlib.sha256()
    h.update(f"{int(seed)}\x00".encode())
    h.update(prompt[:1].detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
    h.update(b"\x00")
    h.update(trailing[:1].detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
    return int.from_bytes(h.digest()[:8], "big") & 0x7FFF_FFFF_FFFF_FFFF


def contrastive_pmi_logits(logits_cond: Tensor, logits_uncond: Tensor, gamma: float) -> Tensor:
    """Contrastive Prosody-PMI adjustment on talker `cb0` logits: `logits_cond - gamma * logits_uncond`.

    Returns `logits_cond` untouched when `gamma == 0.0`.
    """
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError("prosody_pmi_gamma must be finite and non-negative")
    if gamma == 0.0:
        return logits_cond
    return logits_cond.to(DTYPE_SCORES) - float(gamma) * logits_uncond.to(DTYPE_SCORES)


def row_sampling_probs(scores: Tensor, temps: Tensor, top_k: int, top_ps: Tensor) -> Tensor:
    """Vectorized per-row temperature, top-k, and top-p (nucleus) probabilities without host synchronization.

    `temps` and `top_ps` have shape `(rows, 1)` (or broadcastable to `scores`). Fully compatible with CUDA graphs:
    no host reads or data-dependent control flow. At `top_ps == 1.0`, matches `top_k_probs`.
    """
    scaled = scores / temps
    k = min(top_k, scaled.size(-1))
    kth = torch.topk(scaled, k, dim=-1)[0][..., -1, None]
    masked = scaled.masked_fill(scaled < kth, -float("inf"))
    ordered, order = torch.sort(masked, dim=-1, descending=False, stable=True)
    cum = ordered.softmax(dim=-1).cumsum(dim=-1)
    remove = (cum <= (1.0 - top_ps)) & (top_ps < 1.0)
    remove[..., -1:] = False
    scattered = remove.scatter(-1, order, remove)
    return F.softmax(masked.masked_fill(scattered, -float("inf")), dim=-1)


@dataclass(frozen=True, slots=True)
class RowSampling:
    """Other settings for a row's talker draws (module docstring): `temperature`, `top_p`, `top_k` (None: the served
    one), and optional `repetition_penalty` (None: the served one) for draws 0 to `frames` - 1, or for every draw when
    `frames` is None. Draw d gives frame d's first code: draw 0 is the prompt's, draw d the talker step after frame
    d - 1's predictor."""

    temperature: float
    top_p: float = 1.0
    top_k: int | None = None
    frames: int | None = None
    repetition_penalty: float | None = None

    def __post_init__(self) -> None:
        if not (self.temperature > 0 and math.isfinite(self.temperature)):
            raise ValueError("temperature must be positive")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k is not None and (isinstance(self.top_k, bool) or self.top_k < 1):
            raise ValueError("top_k must be at least 1")
        if self.frames is not None and (isinstance(self.frames, bool) or self.frames < 1):
            raise ValueError("frames must be at least 1")
        if self.repetition_penalty is not None and not (
            self.repetition_penalty > 0 and math.isfinite(self.repetition_penalty)
        ):
            raise ValueError("repetition_penalty must be positive")

    def applies(self, draw: int) -> bool:
        return self.frames is None or draw < self.frames

    def public(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "frames": self.frames,
        }
        if self.repetition_penalty is not None:
            out["repetition_penalty"] = self.repetition_penalty
        return out

    @classmethod
    def from_public(cls, value: dict[str, Any]) -> RowSampling:
        unknown = set(value) - {"temperature", "top_p", "top_k", "frames", "repetition_penalty"}
        if unknown:
            raise ValueError(f"unknown row sampling settings: {sorted(unknown)}")
        return cls(
            temperature=float(value["temperature"]),
            top_p=float(value.get("top_p", 1.0)),
            top_k=None if value.get("top_k") is None else int(value["top_k"]),
            frames=None if value.get("frames") is None else int(value["frames"]),
            repetition_penalty=(
                None if value.get("repetition_penalty") is None else float(value["repetition_penalty"])
            ),
        )

    @classmethod
    def vectorized(
        cls,
        rows: Sequence[RowSampling | None],
        default: Sampling,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = DTYPE_SCORES,
        top_k: int | None = None,
        frames: int | None = None,
    ) -> BatchRowSampling:
        """Build CUDA-graph-compatible vectorized per-row tensors (`temps`, `top_ps`, `rep_penalties`)."""
        return BatchRowSampling.from_rows(rows, default, device=device, dtype=dtype, top_k=top_k, frames=frames)


@dataclass(frozen=True, slots=True)
class BatchRowSampling:
    """Vectorized per-row sampling tensors (`temps`, `top_ps`, `rep_penalties`), shape `(rows, 1)`, for heterogeneous
    batch decoding compatible with CUDA graphs."""

    temps: Tensor
    top_ps: Tensor
    rep_penalties: Tensor
    top_k: int | None = None
    frames: int | None = None

    def __post_init__(self) -> None:
        for name, tensor in (
            ("temps", self.temps),
            ("top_ps", self.top_ps),
            ("rep_penalties", self.rep_penalties),
        ):
            if tensor.ndim not in (1, 2) or (tensor.ndim == 2 and tensor.shape[1] != 1):
                raise ValueError(f"{name} must have shape (rows,) or (rows, 1), got {tuple(tensor.shape)}")
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} must be finite")
        n = self.temps.shape[0]
        if n < 1 or self.top_ps.shape[0] != n or self.rep_penalties.shape[0] != n:
            raise ValueError("temps, top_ps and rep_penalties must have the same non-zero row count")
        if bool((self.temps <= 0).any()):
            raise ValueError("temps must be positive")
        if bool((self.top_ps <= 0).any()) or bool((self.top_ps > 1.0).any()):
            raise ValueError("top_ps must be in (0, 1]")
        if bool((self.rep_penalties <= 0).any()):
            raise ValueError("rep_penalties must be positive")
        if self.top_k is not None and (isinstance(self.top_k, bool) or self.top_k < 1):
            raise ValueError("top_k must be at least 1")
        if self.frames is not None and (isinstance(self.frames, bool) or self.frames < 1):
            raise ValueError("frames must be at least 1")

    @property
    def rows(self) -> int:
        return int(self.temps.shape[0])

    def applies(self, draw: int) -> bool:
        return self.frames is None or draw < self.frames

    def as_columns(
        self, device: torch.device | str, dtype: torch.dtype = DTYPE_SCORES
    ) -> tuple[Tensor, Tensor, Tensor]:
        return (
            self.temps.reshape(-1, 1).to(device=device, dtype=dtype),
            self.top_ps.reshape(-1, 1).to(device=device, dtype=dtype),
            self.rep_penalties.reshape(-1, 1).to(device=device, dtype=dtype),
        )

    @classmethod
    def from_sequences(
        cls,
        temps: Sequence[float],
        top_ps: Sequence[float],
        rep_penalties: Sequence[float],
        *,
        top_k: int | None = None,
        frames: int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = DTYPE_SCORES,
    ) -> BatchRowSampling:
        return cls(
            temps=torch.tensor(list(temps), device=device, dtype=dtype).reshape(-1, 1),
            top_ps=torch.tensor(list(top_ps), device=device, dtype=dtype).reshape(-1, 1),
            rep_penalties=torch.tensor(list(rep_penalties), device=device, dtype=dtype).reshape(-1, 1),
            top_k=top_k,
            frames=frames,
        )

    @classmethod
    def from_rows(
        cls,
        rows: Sequence[RowSampling | None],
        default: Sampling,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = DTYPE_SCORES,
        top_k: int | None = None,
        frames: int | None = None,
    ) -> BatchRowSampling:
        if not rows:
            raise ValueError("rows must be non-empty")
        temps = [default.temperature if r is None else r.temperature for r in rows]
        top_ps = [1.0 if r is None else r.top_p for r in rows]
        penalties = [
            default.repetition_penalty if (r is None or r.repetition_penalty is None) else r.repetition_penalty
            for r in rows
        ]
        chosen_k = top_k
        if chosen_k is None:
            ks = {r.top_k for r in rows if r is not None and r.top_k is not None}
            if len(ks) == 1:
                chosen_k = next(iter(ks))
            elif len(ks) > 1:
                raise ValueError("BatchRowSampling requires a shared top_k across rows")
        return cls.from_sequences(temps, top_ps, penalties, top_k=chosen_k, frames=frames, device=device, dtype=dtype)


def draw_from(probs: Tensor, noise: Tensor) -> Tensor:
    """`torch.multinomial(probs, 1).squeeze(1)` once its random numbers are drawn: `noise` is `exponential_(1)` of its
    shape."""
    return (probs / noise).argmax(dim=-1)


def _note_valid(invalid: Tensor, probs: Tensor) -> None:
    """Mark `invalid` if `multinomial` would refuse these probabilities. It checks for inf, nan and negatives; what
    comes out of a softmax can only fail by being nan or inf, and those carry into the sum. It writes a flag and reads
    nothing, so it can sit inside a recorded graph; `FastLoop._run` reads the flag once a frame."""
    invalid.logical_or_(~torch.isfinite(probs.sum()))


def penalise(scores: Tensor, seen: Tensor, penalty: float | Tensor) -> Tensor:
    """`RepetitionPenaltyLogitsProcessor`, with `seen` (rows x vocabulary) in place of the generated ids: the same value
    where a token has been generated and the unchanged value elsewhere, without the gather and scatter over a growing
    list. Accepts a scalar float or a `(rows, 1)` per-row penalty tensor."""
    return torch.where(seen, torch.where(scores < 0, scores * penalty, scores / penalty), scores)


def frame_count(steps: int) -> int:
    """How many complete frames a call of `steps` talker steps has: the first step fills the prompt and has none."""
    return max(steps - 1, 0)


@dataclass(slots=True)
class _Block:
    """One decoder layer's weights, without its modules."""

    input_norm: Tensor
    post_norm: Tensor
    q: Tensor
    k: Tensor
    v: Tensor
    o: Tensor
    q_norm: Tensor
    k_norm: Tensor
    gate: Tensor
    up: Tensor
    down: Tensor


def _say(message: str) -> None:
    """A line for the base worker's log (standard error: its standard output is the protocol). Counts only, never
    text."""
    print(f"[fast loop] {message}", file=sys.stderr, flush=True)


def _no_bias(module: Any) -> Tensor:
    if getattr(module, "bias", None) is not None:
        raise ValueError(f"{type(module).__name__} has a bias, which this loop does not expect")
    weight: Tensor = module.weight
    return weight


def _block(layer: Any) -> _Block:
    attention, mlp = layer.self_attn, layer.mlp
    return _Block(
        input_norm=layer.input_layernorm.weight,
        post_norm=layer.post_attention_layernorm.weight,
        q=_no_bias(attention.q_proj),
        k=_no_bias(attention.k_proj),
        v=_no_bias(attention.v_proj),
        o=_no_bias(attention.o_proj),
        q_norm=attention.q_norm.weight,
        k_norm=attention.k_norm.weight,
        gate=_no_bias(mlp.gate_proj),
        up=_no_bias(mlp.up_proj),
        down=_no_bias(mlp.down_proj),
    )


@dataclass(slots=True)
class _Stack:
    """A decoder: its layers, final norm and rotary tables (position x head dim, in the model's dtype)."""

    blocks: list[_Block]
    norm: Tensor
    eps: float
    head_dim: int
    kv_heads: int
    scaling: float
    cos: Tensor
    sin: Tensor


def _talker_tables(model: Any, positions: int, reference: Tensor) -> tuple[Tensor, Tensor]:
    """The talker's rotary tables. Its three position axes always hold one position here, so
    `apply_multimodal_rotary_pos_emb`'s interleaving returns its first axis unchanged."""
    ids = torch.arange(positions, device=reference.device).view(1, 1, -1).expand(3, 1, -1)
    cos, sin = model.rotary_emb(reference, ids)
    return cos[0, 0].contiguous(), sin[0, 0].contiguous()


def _predictor_tables(model: Any, positions: int, reference: Tensor) -> tuple[Tensor, Tensor]:
    ids = torch.arange(positions, device=reference.device).view(1, -1)
    cos, sin = model.rotary_emb(reference, ids)
    return cos[0].contiguous(), sin[0].contiguous()


def _stack(model: Any, cos: Tensor, sin: Tensor) -> _Stack:
    first = model.layers[0].self_attn
    config = first.config
    return _Stack(
        blocks=[_block(layer) for layer in model.layers],
        norm=model.norm.weight,
        eps=float(config.rms_norm_eps),
        head_dim=int(first.head_dim),
        kv_heads=int(config.num_key_value_heads),
        scaling=float(first.scaling),
        cos=cos,
        sin=sin,
    )


def _rms(hidden: Tensor, weight: Tensor, eps: float) -> Tensor:
    """`Qwen3TTSRMSNorm.forward`."""
    wide = hidden.to(torch.float32)
    wide = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + eps)
    return weight * wide.to(hidden.dtype)


def _rotated(x: Tensor, half: int, cos: Tensor, sin: Tensor) -> Tensor:
    """`apply_rotary_pos_emb` for one tensor (`rotate_half`, then the sum)."""
    return (x * cos) + (torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin)


def _layer(
    stack: _Stack,
    block: _Block,
    hidden: Tensor,
    cos: Tensor,
    sin: Tensor,
    keys: Tensor,
    values: Tensor,
    start: int,
    end: int,
) -> Tensor:
    """One decoder layer with the attention over `keys` and `values` up to `end`, its own slot written at `start:end`.
    No mask: `create_causal_mask` returns none for an unpadded batch, and SDPA gets `is_causal` for a square call."""
    rows, length = hidden.shape[0], hidden.shape[1]
    head_dim = stack.head_dim
    half = head_dim // 2
    x = _rms(hidden, block.input_norm, stack.eps)
    q = _rms(F.linear(x, block.q).view(rows, length, -1, head_dim), block.q_norm, stack.eps).transpose(1, 2)
    k = _rms(F.linear(x, block.k).view(rows, length, -1, head_dim), block.k_norm, stack.eps).transpose(1, 2)
    v = F.linear(x, block.v).view(rows, length, -1, head_dim).transpose(1, 2)
    keys[:, :, start:end] = _rotated(k, half, cos, sin)
    values[:, :, start:end] = v
    attended = F.scaled_dot_product_attention(
        _rotated(q, half, cos, sin),
        keys[:, :, :end],
        values[:, :, :end],
        attn_mask=None,
        dropout_p=0.0,
        scale=stack.scaling,
        is_causal=length > 1,
        enable_gqa=True,
    )
    attended = attended.transpose(1, 2).contiguous().reshape(rows, length, -1)
    hidden = hidden + F.linear(attended, block.o)
    x = _rms(hidden, block.post_norm, stack.eps)
    return hidden + F.linear(F.silu(F.linear(x, block.gate)) * F.linear(x, block.up), block.down)


def _decode(
    stack: _Stack, hidden: Tensor, keys: list[Tensor], values: list[Tensor], start: int, cos: Tensor, sin: Tensor
) -> Tensor:
    """The whole stack and its final norm, for the positions `start` to `start + hidden.shape[1]`."""
    end = start + hidden.shape[1]
    for block, k, v in zip(stack.blocks, keys, values, strict=True):
        hidden = _layer(stack, block, hidden, cos, sin, k, v, start, end)
    return _rms(hidden, stack.norm, stack.eps)


_NO_GRAPH = object()
"""`_Buffers.frame_graph` once recording the frame has failed: this batch size stays eager, without trying again."""


@dataclass(slots=True)
class _Buffers:
    """Everything one batch size needs at a fixed address: a replayed graph reads and writes only these."""

    rows: int
    sampling: Sampling
    keys: list[Tensor]
    values: list[Tensor]
    sub_keys: list[Tensor]
    sub_values: list[Tensor]
    tokens: Tensor
    """The last sampled first-codebook token, one per row (rows)."""
    past_hidden: Tensor
    text: Tensor
    """What this frame adds to the talker's input (rows x 1 x hidden): a text token's embedding or the pad's."""
    frame: Tensor
    """This frame's 16 codes (rows x 16)."""
    embeds: Tensor
    """The next talker input (rows x 1 x hidden)."""
    sub_noise: Tensor
    """Random numbers for the frame's 15 predictor draws (15 x rows x predictor vocabulary)."""
    noise: Tensor
    """Random numbers for the talker's draw (rows x vocabulary)."""
    seen: Tensor
    banned: Tensor
    unfinished: Tensor
    invalid: Tensor
    """Set when a draw's probabilities were not a distribution (`_note_valid`)."""
    codes: Tensor
    row_temps: Tensor
    """Fixed-address per-row temperatures `(rows, 1)` for CUDA-graph-compatible heterogeneous sampling."""
    row_top_ps: Tensor
    """Fixed-address per-row nucleus top-p `(rows, 1)` for CUDA-graph-compatible heterogeneous sampling."""
    row_rep_penalties: Tensor
    """Fixed-address per-row repetition penalties `(rows, 1)` for CUDA-graph-compatible heterogeneous sampling."""
    frame_graph: Any = None
    step_graphs: dict[int, Any] = field(default_factory=dict)
    hetero_step_graphs: dict[int, Any] = field(default_factory=dict)
    triton_runner: Any = None
    triton_full_graph: Any = None
    triton_hetero_graph: Any = None
    uncond_keys: list[Tensor] | None = None
    uncond_values: list[Tensor] | None = None


COUNTERS = (
    "fast",
    "old_settings",
    "old_padding",
    "old_capacity",
    "graph_captures",
    "recorded_steps",
    "eager_steps",
    "graphs_dropped",
    "capture_failures",
)
"""What `FastLoop.counters` counts: calls by the path they took, then recording and how steps ran."""


class _Output:
    """As much of `generate`'s return value as `Qwen3TTSForConditionalGeneration.generate` reads: `hidden_states`, one
    entry per step, `entry[-1]` holding that step's codes (None for the first step) and `entry[0][-1][:, -1:]` a hidden
    state that goes unused by the render. The hidden states are one row of zeros, cheaper than keeping what the talker
    made."""

    def __init__(self, codes: Tensor, steps: int) -> None:
        unused = (codes.new_zeros((codes.shape[0], 1, 1), dtype=torch.float32),)
        first: tuple[Any, Any] = (unused, None)
        self.hidden_states = [first] + [(unused, codes[:, i]) for i in range(frame_count(steps))]


class Stopped(Exception):
    """Raised by a listener to end a call it has heard enough of (module docstring)."""


Listener = Callable[[Tensor, int, bool], None]
"""(the call's codes `[rows, frames, groups]`, the first row's whole frames, whether the first row is still running)."""


class FastLoop:
    """`talker.generate` for the served settings (module docstring). One instance per loaded talker; one call at a
    time."""

    def __init__(
        self,
        talker: Any,
        *,
        graphs: bool = True,
        max_frames: int = MAX_FRAMES_DEFAULT,
        salt_text: bool = False,
        prosody_pmi_gamma: float = 0.0,
        triton: bool | None = None,
    ) -> None:
        if not math.isfinite(prosody_pmi_gamma) or prosody_pmi_gamma < 0.0:
            raise ValueError("prosody_pmi_gamma must be finite and non-negative")
        self.talker = talker
        self.original_generate = talker.generate
        self.graphs = graphs and torch.cuda.is_available() and next(talker.parameters()).is_cuda
        self.max_frames = max_frames
        self.salt_text = bool(salt_text)
        """When True, derives a per-call deterministic PRNG generator via `sha256(seed, text)`."""
        self.call_seed: int | None = None
        """Base seed for `salt_text` salting (set around a call when `salt_text=True`)."""
        self.call_text: str | None = None
        """Prompt text for `salt_text` salting (falls back to prompt/trailing tensor hash if None)."""
        self.prosody_pmi_gamma: float = float(prosody_pmi_gamma)
        """Contrastive Prosody-PMI weight `gamma` on talker cb0 logits (`logits_cond - gamma * logits_uncond`)."""
        self.uncond_prompt: Tensor | None = None
        """Optional explicit neutral/masked-text prompt tensor for Prosody-PMI decoding."""
        self.row_sampling: BatchRowSampling | Sequence[RowSampling | None] | None = None
        """Optional per-row heterogeneous sampling settings (vectorized, CUDA-graph compatible)."""
        self.counters = dict.fromkeys(COUNTERS, 0)
        predictor = talker.code_predictor
        weight = talker.codec_head.weight
        self.device = weight.device
        self.dtype = weight.dtype
        config = talker.config
        for owner in (config, predictor.config):
            if owner.hidden_act != "silu":  # `_layer` calls `F.silu`, which is what `ACT2FN["silu"]` runs
                raise ValueError(f"expected silu, not {owner.hidden_act}")
        for model in (talker, talker.model, predictor, predictor.model):
            if model.config._attn_implementation != "sdpa":  # `_layer` always calls SDPA, whose numbers are another's
                raise ValueError(f"expected sdpa attention, not {model.config._attn_implementation}")
        self.foreign = _foreign(talker.generation_config, SAMPLING_KEYS | TOKEN_KEYS) + _foreign(
            predictor.generation_config, PREDICTOR_KEYS | TOKEN_KEYS
        )
        """Generation config settings this loop does not do: while there are any, every call goes to the old loop."""
        self.num_groups = int(config.num_code_groups)
        self.sub_steps = self.num_groups - 1
        self.hidden = int(config.hidden_size)
        self.vocab = int(config.vocab_size)
        self.sub_vocab = int(predictor.config.vocab_size)
        self.codec_embedding = talker.model.codec_embedding.weight
        self.codec_head = _no_bias(talker.codec_head)
        self.sub_embedding = [e.weight for e in predictor.model.codec_embedding]
        self.sub_heads = [_no_bias(h) for h in predictor.lm_head]
        projection = predictor.small_to_mtp_projection
        self.projection: tuple[Tensor, Tensor | None] | None = None
        if isinstance(projection, torch.nn.Linear):
            self.projection = (projection.weight, projection.bias)
        reference = torch.zeros(1, 1, self.hidden, device=self.device, dtype=self.dtype)
        with torch.no_grad():
            cos, sin = _talker_tables(talker.model, self._table_size(max_frames), reference)
            self.stack = _stack(talker.model, cos, sin)
            sub_positions = self.num_groups + 1
            sub_reference = torch.zeros(1, 1, int(predictor.config.hidden_size), device=self.device, dtype=self.dtype)
            sub_cos, sub_sin = _predictor_tables(predictor.model, sub_positions, sub_reference)
            self.sub_stack = _stack(predictor.model, sub_cos, sub_sin)
        from spero_tts.renderer import fast_kernels

        if triton is None:
            self.use_triton = fast_kernels.triton_supported(self.device, self.dtype, self.stack, self.sub_stack)
        elif triton:
            self.use_triton = fast_kernels.triton_supported(
                self.device, self.dtype, self.stack, self.sub_stack, min_head_dim=16
            )
        else:
            self.use_triton = False
        self.fused_stack: Any = None
        self.fused_sub_stack: Any = None
        self._sub_emb_stack: Tensor | None = None
        self._sub_emb_proj: list[Tensor] | None = None
        if self.use_triton:
            with torch.no_grad():
                self.fused_stack = fast_kernels.FusedStack(self.stack)
                self.fused_sub_stack = fast_kernels.FusedStack(self.sub_stack)
                self._sub_emb_stack = torch.stack(self.sub_embedding, dim=0).contiguous()
                if self.projection is not None:
                    self._sub_emb_proj = [
                        F.linear(emb, self.projection[0], self.projection[1]).contiguous() for emb in self.sub_embedding
                    ]
        self.buffers: dict[int, _Buffers] = {}
        self.pool: Any = None
        self.capture_frames = 0
        self.listener: Listener | None = None
        """Set around one call by whoever streams its first row (module docstring); None otherwise."""
        self.listen_row = 0
        """The row whose state the listener is told (development: `spero.renderer.stream_decode.OpeningStream` moves
        it to the row it streams); 0, the first row, otherwise."""
        self._running: Tensor | None = None
        self.first_row: RowSampling | None = None
        """Set around one call for other settings on the first row's talker draws (module docstring); None
        otherwise."""
        self.probe_frames = 0
        """Set around one call to record its first draws (module docstring); 0 otherwise."""
        self.probed: dict[str, list[list[float]]] | None = None
        """After a call with `probe_frames`: per row, per draw, `logp` (of the drawn token) and `entropy` (nats)."""
        self._probe: list[tuple[Tensor, Tensor]] | None = None
        self._active_batch_sampling: BatchRowSampling | None = None

    @staticmethod
    def _table_size(frames: int) -> int:
        return frames + 64  # the prompt's positions

    def install(self) -> FastLoop:
        self.talker.generate = self.generate
        return self

    def refresh_fused_weights(self) -> None:
        """Refresh fixed-address fused GPU weights in place after per-voice `switch_inplace_weights`."""
        if self.fused_stack is not None:
            self.fused_stack.refresh()
        if self.fused_sub_stack is not None:
            self.fused_sub_stack.refresh()

    def apply_content_salt(self, seed: int, text: str, *, salt: str = "") -> int:
        """Seed PyTorch with `content_salted_seed(seed, text, salt=salt)` and record `(call_seed, call_text)`."""
        salted = content_salted_seed(seed, text, salt=salt)
        self.call_seed = int(seed)
        self.call_text = text
        torch.manual_seed(salted)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(salted)
        return salted

    # --- buffers ---------------------------------------------------------------------------------------------------

    def _buffers(self, rows: int, sampling: Sampling) -> _Buffers:
        b = self.buffers.get(rows)
        if b is not None:
            if b.sampling.recorded != sampling.recorded:  # a graph holds its settings: others need other graphs
                dropped = self._recorded(b)
                b.frame_graph = None
                b.step_graphs.clear()
                b.hetero_step_graphs.clear()
                b.triton_full_graph = None
                b.triton_hetero_graph = None
                b.sampling = sampling
                self.pool = None  # that pool's graphs are gone: a new capture may not name it
                self.counters["graphs_dropped"] += dropped
                _say(f"other sampling settings: dropped {dropped} recorded graphs of batch size {rows}")
            return b
        device, dtype = self.device, self.dtype
        capacity = self._table_size(self.max_frames)

        def kv(stack: _Stack, length: int) -> list[Tensor]:
            shape = (rows, stack.kv_heads, length, stack.head_dim)
            return [torch.empty(shape, device=device, dtype=dtype) for _ in stack.blocks]

        banned = torch.zeros(self.vocab, device=device, dtype=torch.bool)
        built = _Buffers(
            rows=rows,
            sampling=sampling,
            keys=kv(self.stack, capacity),
            values=kv(self.stack, capacity),
            sub_keys=kv(self.sub_stack, self.num_groups + 1),
            sub_values=kv(self.sub_stack, self.num_groups + 1),
            tokens=torch.zeros(rows, device=device, dtype=torch.long),
            past_hidden=torch.empty((rows, 1, self.hidden), device=device, dtype=dtype),
            text=torch.empty((rows, 1, self.hidden), device=device, dtype=dtype),
            frame=torch.zeros((rows, self.num_groups), device=device, dtype=torch.long),
            embeds=torch.empty((rows, 1, self.hidden), device=device, dtype=dtype),
            sub_noise=torch.empty((self.sub_steps, rows, self.sub_vocab), device=device, dtype=DTYPE_SCORES),
            noise=torch.empty((rows, self.vocab), device=device, dtype=DTYPE_SCORES),
            seen=torch.zeros((rows, self.vocab), device=device, dtype=torch.bool),
            banned=banned,
            unfinished=torch.ones(rows, device=device, dtype=torch.bool),
            invalid=torch.zeros((), device=device, dtype=torch.bool),
            codes=torch.zeros((rows, capacity, self.num_groups), device=device, dtype=torch.long),
            row_temps=torch.full((rows, 1), sampling.temperature, device=device, dtype=DTYPE_SCORES),
            row_top_ps=torch.ones((rows, 1), device=device, dtype=DTYPE_SCORES),
            row_rep_penalties=torch.full((rows, 1), sampling.repetition_penalty, device=device, dtype=DTYPE_SCORES),
        )
        if self.use_triton and self.fused_stack is not None and self.fused_sub_stack is not None:
            from spero_tts.renderer.fast_kernels import FusedStepRunner

            assert self._sub_emb_stack is not None
            built.triton_runner = FusedStepRunner(
                rows,
                self.fused_stack,
                self.fused_sub_stack,
                codec_embedding=self.codec_embedding,
                codec_head=self.codec_head,
                sub_emb_stack=self._sub_emb_stack,
                sub_emb_proj=self._sub_emb_proj,
                sub_embedding=self.sub_embedding,
                sub_heads=self.sub_heads,
                projection=self.projection,
                capacity=capacity,
                device=device,
                dtype=dtype,
            )
        self.buffers[rows] = built
        return built

    def _ensure_uncond_kv(self, b: _Buffers) -> tuple[list[Tensor], list[Tensor]]:
        """Lazily allocate the parallel neutral-text KV cache used only when `prosody_pmi_gamma > 0`."""
        if b.uncond_keys is None or b.uncond_values is None:
            capacity = self._table_size(self.max_frames)
            shape = (b.rows, self.stack.kv_heads, capacity, self.stack.head_dim)
            b.uncond_keys = [torch.empty(shape, device=self.device, dtype=self.dtype) for _ in self.stack.blocks]
            b.uncond_values = [torch.empty(shape, device=self.device, dtype=self.dtype) for _ in self.stack.blocks]
        return b.uncond_keys, b.uncond_values

    def _prepare_batch_sampling(self, b: _Buffers, sampling: Sampling) -> BatchRowSampling | None:
        spec = self.row_sampling
        if spec is None:
            return None
        batch = (
            spec
            if isinstance(spec, BatchRowSampling)
            else BatchRowSampling.from_rows(spec, sampling, device=self.device, dtype=DTYPE_SCORES)
        )
        if b.rows == 1 and batch.rows != 1:
            return None
        temps, top_ps, penalties = batch.as_columns(self.device, DTYPE_SCORES)
        if batch.rows != b.rows:
            if b.rows > batch.rows and b.rows % batch.rows == 0:
                reps = b.rows // batch.rows
                temps = temps.repeat(reps, 1)
                top_ps = top_ps.repeat(reps, 1)
                penalties = penalties.repeat(reps, 1)
            else:
                raise ValueError(f"row_sampling has {batch.rows} row(s), expected {b.rows}")
        b.row_temps.copy_(temps)
        b.row_top_ps.copy_(top_ps)
        b.row_rep_penalties.copy_(penalties)
        return batch

    # --- one frame ------------------------------------------------------------------------------------------------

    def _project(self, embeds: Tensor) -> Tensor:
        if self.projection is None:
            return embeds
        return F.linear(embeds, self.projection[0], self.projection[1])

    def _predict_frame(self, b: _Buffers, sampling: Sampling) -> None:
        """The nested `code_predictor.generate` and the sum that follows it
        (`Qwen3TTSTalkerForConditionalGeneration.forward`): reads `tokens`, `past_hidden`, `text` and `sub_noise`;
        writes `frame` and `embeds`."""
        if self.use_triton and b.triton_runner is not None:
            b.triton_runner.predict_frame(b, sampling)
            return
        stack = self.sub_stack
        tokens = b.tokens.unsqueeze(1)
        first = F.embedding(tokens, self.codec_embedding)
        hidden = self._project(torch.cat((b.past_hidden, first), dim=1))
        hidden = _decode(stack, hidden, b.sub_keys, b.sub_values, 0, stack.cos[:2], stack.sin[:2])
        logits = F.linear(hidden, self.sub_heads[0])[:, -1, :]
        codes = [tokens]
        embedded = [first]
        for step in range(self.sub_steps):
            probs = top_k_probs(logits.to(DTYPE_SCORES, copy=True), sampling.sub_temperature, sampling.sub_top_k)
            _note_valid(b.invalid, probs)
            drawn = draw_from(probs, b.sub_noise[step]).unsqueeze(1)
            codes.append(drawn)
            embedded.append(F.embedding(drawn, self.sub_embedding[step]))
            if step + 1 < self.sub_steps:
                position = step + 2
                hidden = _decode(
                    stack,
                    self._project(embedded[-1]),
                    b.sub_keys,
                    b.sub_values,
                    position,
                    stack.cos[position : position + 1],
                    stack.sin[position : position + 1],
                )
                logits = F.linear(hidden, self.sub_heads[step + 1])[:, -1, :]
        b.frame.copy_(torch.cat(codes, dim=1))
        b.embeds.copy_(torch.cat(embedded, dim=1).sum(1, keepdim=True) + b.text)

    def _sample(self, b: _Buffers, logits: Tensor, sampling: Sampling, draw: int | None = None) -> None:
        """`generate`'s processors and draw for the talker: reads `noise`, `seen`, `banned` and `unfinished`; writes
        `tokens`, `seen` and `unfinished`. A finished row writes the stop token again, which `generate` calls
        padding. `draw` is which draw this is, for `first_row`, `row_sampling` and `probe_frames` (module docstring);
        a recorded graph's call has none."""
        batch = self._active_batch_sampling
        if batch is not None and (draw is None or batch.applies(draw)):
            self._sample_heterogeneous(b, logits, sampling, draw, top_k=batch.top_k)
            return
        scores = penalise(logits.to(DTYPE_SCORES, copy=True), b.seen, sampling.repetition_penalty)
        scores = scores.masked_fill(b.banned, -float("inf"))
        probs = top_k_probs(scores, sampling.temperature, sampling.top_k)
        row = self.first_row
        if row is not None and draw is not None and row.applies(draw):
            top_k = sampling.top_k if row.top_k is None else row.top_k
            row_scores = scores[:1]
            if row.repetition_penalty is not None:
                row_scores = penalise(logits[:1].to(DTYPE_SCORES, copy=True), b.seen[:1], row.repetition_penalty)
                row_scores = row_scores.masked_fill(b.banned, -float("inf"))
            probs = torch.cat((nucleus_probs(row_scores, row.temperature, top_k, row.top_p), probs[1:]))
        _note_valid(b.invalid, probs)
        drawn = draw_from(probs, b.noise)
        if self._probe is not None and draw is not None and draw < self.probe_frames:
            chosen = probs.gather(1, drawn.unsqueeze(1)).squeeze(1)
            self._probe.append((torch.log(chosen), torch.special.entr(probs).sum(dim=-1)))
        drawn = torch.where(b.unfinished, drawn, sampling.eos)
        b.tokens.copy_(drawn)
        b.seen.scatter_(1, drawn.unsqueeze(1), True)
        b.unfinished.logical_and_(drawn != sampling.eos)

    def _sample_heterogeneous(
        self,
        b: _Buffers,
        logits: Tensor,
        sampling: Sampling,
        draw: int | None = None,
        *,
        top_k: int | None = None,
    ) -> None:
        """Vectorized per-row sampling reading fixed-address `b.row_temps`, `b.row_top_ps`, `b.row_rep_penalties`
        (CUDA-graph safe: zero host syncs)."""
        k = sampling.top_k if top_k is None else top_k
        scores = penalise(logits.to(DTYPE_SCORES, copy=True), b.seen, b.row_rep_penalties)
        scores = scores.masked_fill(b.banned, -float("inf"))
        probs = row_sampling_probs(scores, b.row_temps, k, b.row_top_ps)
        _note_valid(b.invalid, probs)
        drawn = draw_from(probs, b.noise)
        if self._probe is not None and draw is not None and draw < self.probe_frames:
            chosen = probs.gather(1, drawn.unsqueeze(1)).squeeze(1)
            self._probe.append((torch.log(chosen), torch.special.entr(probs).sum(dim=-1)))
        drawn = torch.where(b.unfinished, drawn, sampling.eos)
        b.tokens.copy_(drawn)
        b.seen.scatter_(1, drawn.unsqueeze(1), True)
        b.unfinished.logical_and_(drawn != sampling.eos)

    def _talker_step(
        self,
        b: _Buffers,
        position: int,
        sampling: Sampling,
        draw: int | None = None,
        *,
        pad: Tensor | None = None,
    ) -> None:
        """One talker step at `position`: reads `embeds`; writes the keys, values and `past_hidden`, then samples."""
        stack = self.stack
        cos = stack.cos[position : position + 1]
        sin = stack.sin[position : position + 1]
        hidden = _decode(stack, b.embeds, b.keys, b.values, position, cos, sin)
        b.past_hidden.copy_(hidden)
        logits = F.linear(hidden, self.codec_head)[:, -1, :]
        gamma = self.prosody_pmi_gamma
        if gamma > 0.0 and pad is not None:
            uncond_keys, uncond_values = self._ensure_uncond_kv(b)
            uncond_embeds = b.embeds - b.text + pad
            uncond_hidden = _decode(stack, uncond_embeds, uncond_keys, uncond_values, position, cos, sin)
            uncond_logits = F.linear(uncond_hidden, self.codec_head)[:, -1, :]
            logits = contrastive_pmi_logits(logits, uncond_logits, gamma)
        self._sample(b, logits, sampling, draw)

    def _talker_step_heterogeneous(
        self, b: _Buffers, position: int, sampling: Sampling, top_k: int | None = None
    ) -> None:
        """CUDA-graph-recordable talker step using fixed-address per-row sampling tensors."""
        stack = self.stack
        cos = stack.cos[position : position + 1]
        sin = stack.sin[position : position + 1]
        hidden = _decode(stack, b.embeds, b.keys, b.values, position, cos, sin)
        b.past_hidden.copy_(hidden)
        self._sample_heterogeneous(b, F.linear(hidden, self.codec_head)[:, -1, :], sampling, None, top_k=top_k)

    # --- graphs -------------------------------------------------------------------------------------------------

    def _replay_frame(self, b: _Buffers, sampling: Sampling) -> None:
        """A recorded frame, or the eager one. A batch size's first frame records it (a few hundred milliseconds, then
        used for all its frames); if that fails, this batch size stays eager, with the same tokens."""
        if b.frame_graph is None:
            try:
                b.frame_graph = self._capture(lambda: self._predict_frame(b, sampling))
            except Exception as error:
                self._capture_failed(b, error, "the frame")
                b.frame_graph = _NO_GRAPH
        if b.frame_graph is _NO_GRAPH:
            self._predict_frame(b, sampling)
        else:
            b.frame_graph.replay()

    def _replay_step(self, b: _Buffers, position: int, sampling: Sampling) -> None:
        """A recorded step, or the eager one: recording takes several times longer than running, and no render waits for
        it."""
        graph = b.step_graphs.get(position)
        if graph is None:
            self.counters["eager_steps"] += 1
            self._talker_step(b, position, sampling)
        else:
            self.counters["recorded_steps"] += 1
            graph.replay()

    def _replay_hetero_step(
        self, b: _Buffers, position: int, sampling: Sampling, draw: int, *, pad: Tensor | None = None
    ) -> None:
        """Replay a recorded heterogeneous talker step graph when available, else run eagerly."""
        graph = b.hetero_step_graphs.get(position) if self.prosody_pmi_gamma == 0.0 and self._probe is None else None
        if graph is None:
            self.counters["eager_steps"] += 1
            self._talker_step(b, position, sampling, draw, pad=pad)
        else:
            self.counters["recorded_steps"] += 1
            graph.replay()

    def _capture(self, work: Any) -> Any:
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            work()
        self.counters["graph_captures"] += 1
        return graph

    @staticmethod
    def _recorded(b: _Buffers) -> int:
        return (
            len(b.step_graphs)
            + len(b.hetero_step_graphs)
            + (b.frame_graph is not None and b.frame_graph is not _NO_GRAPH)
            + (b.triton_full_graph is not None and b.triton_full_graph is not _NO_GRAPH)
            + (b.triton_hetero_graph is not None and b.triton_hetero_graph is not _NO_GRAPH)
        )

    def _capture_failed(self, b: _Buffers, error: Exception, what: str) -> None:
        """Free every graph of this batch size and what the failed recording held. The GPU may be full, and a render
        needs room more than it needs graphs. Its error's type only is logged, like every failure in the served path."""
        dropped = self._recorded(b)
        b.step_graphs.clear()
        b.hetero_step_graphs.clear()
        b.frame_graph = None
        b.triton_full_graph = None
        b.triton_hetero_graph = None
        self.pool = None  # that pool's graphs are gone: a new capture may not name it
        self.counters["capture_failures"] += 1
        self.counters["graphs_dropped"] += dropped
        gc.collect()
        torch.cuda.empty_cache()
        _say(f"recording {what} failed ({type(error).__name__}): dropped {dropped} graphs of batch size {b.rows}")

    def _replay_triton_frame(self, b: _Buffers, position: int, index: int, sampling: Sampling, *, hetero: bool) -> None:
        """Replay (or lazily capture once) the single GPU-indexed combined BF16 Triton frame graph."""
        runner = b.triton_runner
        assert runner is not None
        runner.pos_t.copy_(runner.pos_arange[position])
        runner.fidx_t.copy_(runner.pos_arange[index])
        attr = "triton_hetero_graph" if hetero else "triton_full_graph"
        graph = getattr(b, attr)
        if graph is None:
            saved_tokens = b.tokens.clone()
            saved_past = b.past_hidden.clone()
            saved_seen = b.seen.clone()
            saved_unfin = b.unfinished.clone()
            saved_inv = b.invalid.clone()
            try:
                # Warm up kernels/cuBLAS, restore inputs, capture once, restore inputs, then replay for real.
                runner.full_frame_step(b, sampling, hetero=hetero)
                b.tokens.copy_(saved_tokens)
                b.past_hidden.copy_(saved_past)
                b.seen.copy_(saved_seen)
                b.unfinished.copy_(saved_unfin)
                b.invalid.copy_(saved_inv)
                torch.cuda.synchronize()
                graph = self._capture(lambda: runner.full_frame_step(b, sampling, hetero=hetero))
                setattr(b, attr, graph)
            except Exception as error:
                self._capture_failed(b, error, "the fused frame")
                setattr(b, attr, _NO_GRAPH)
                graph = _NO_GRAPH
            finally:
                b.tokens.copy_(saved_tokens)
                b.past_hidden.copy_(saved_past)
                b.seen.copy_(saved_seen)
                b.unfinished.copy_(saved_unfin)
                b.invalid.copy_(saved_inv)
        if graph is _NO_GRAPH:
            self.counters["eager_steps"] += 1
            runner.full_frame_step(b, sampling, hetero=hetero)
        else:
            self.counters["recorded_steps"] += 1
            graph.replay()

    def capture_ahead(
        self,
        rows: int,
        prompt: int,
        frames: int,
        sampling: Sampling,
        *,
        heterogeneous: bool = False,
    ) -> None:
        """Record a batch size's graphs up to `frames` frames, so that no render waits for a capture. A failure, an
        out-of-memory one included, frees what it took and leaves fewer graphs, or none: the same tokens, more
        slowly. `frames=0` records only the frame predictor graph cleanly."""
        if not self.graphs:
            return
        frames = max(0, int(frames))
        try:
            b = self._buffers(rows, sampling)
        except Exception as error:  # a render will ask for these again and answer for itself then
            self.buffers.pop(rows, None)
            self.counters["capture_failures"] += 1
            gc.collect()
            torch.cuda.empty_cache()
            _say(f"allocating the buffers failed ({type(error).__name__}): nothing recorded")
            return
        with torch.no_grad():
            if self.use_triton and b.triton_runner is not None:
                runner = b.triton_runner
                try:
                    b.sub_noise.fill_(1.0)
                    b.noise.fill_(1.0)
                    b.past_hidden.zero_()
                    b.text.zero_()
                    b.tokens.zero_()
                    b.seen.zero_()
                    b.banned.zero_()
                    b.unfinished.fill_(True)
                    b.invalid.zero_()
                    runner.pos_t.copy_(runner.pos_arange[prompt])
                    runner.fidx_t.copy_(runner.pos_arange[0])
                    if frames > 0:
                        runner.full_frame_step(b, sampling, hetero=heterogeneous)
                        torch.cuda.synchronize()
                        attr = "triton_hetero_graph" if heterogeneous else "triton_full_graph"
                        if getattr(b, attr) is None:
                            setattr(
                                b,
                                attr,
                                self._capture(lambda: runner.full_frame_step(b, sampling, hetero=heterogeneous)),
                            )
                    else:
                        runner.predict_frame(b, sampling)
                        torch.cuda.synchronize()
                        if b.frame_graph is None:
                            b.frame_graph = self._capture(lambda: runner.predict_frame(b, sampling))
                except Exception as error:
                    self._capture_failed(b, error, "the fused frame")
                    if frames > 0:
                        setattr(b, "triton_hetero_graph" if heterogeneous else "triton_full_graph", _NO_GRAPH)
                    else:
                        b.frame_graph = _NO_GRAPH
                return
            try:
                self._eager_once(b, prompt, sampling, heterogeneous=heterogeneous)
                if b.frame_graph is None:
                    b.frame_graph = self._capture(lambda: self._predict_frame(b, sampling))
                for position in range(prompt, prompt + frames):
                    if heterogeneous:
                        if position not in b.hetero_step_graphs:
                            b.hetero_step_graphs[position] = self._capture(
                                lambda p=position: self._talker_step_heterogeneous(b, p, sampling)
                            )
                    else:
                        if position not in b.step_graphs:
                            b.step_graphs[position] = self._capture(
                                lambda p=position: self._talker_step(b, p, sampling)
                            )
            except Exception as error:
                self._capture_failed(b, error, "a graph")
                try:  # the frame's graph is small and is most of the gain
                    b.frame_graph = self._capture(lambda: self._predict_frame(b, sampling))
                except Exception as again:
                    self._capture_failed(b, again, "the frame")
                    b.frame_graph = _NO_GRAPH

    def _eager_once(self, b: _Buffers, position: int, sampling: Sampling, *, heterogeneous: bool = False) -> None:
        """One frame on zeros, before any capture: cuBLAS and the kernels' lazy setup cannot start inside one."""
        b.sub_noise.fill_(1.0)
        b.noise.fill_(1.0)
        b.past_hidden.zero_()
        b.text.zero_()
        b.tokens.zero_()
        self._predict_frame(b, sampling)
        if heterogeneous:
            self._talker_step_heterogeneous(b, position, sampling)
        else:
            self._talker_step(b, position, sampling)

    # --- prefix continuation & the call ---------------------------------------------------------------------------

    def _build_uncond_prompt(self, prompt: Tensor, pad: Tensor) -> Tensor:
        """Neutral/masked-text prompt for contrastive Prosody-PMI decoding.

        Uses `self.uncond_prompt` if set; otherwise replaces the prompt's trailing text token slot with `pad`.
        """
        if self.uncond_prompt is not None:
            return self.uncond_prompt.to(device=prompt.device, dtype=prompt.dtype)
        uncond = prompt.clone()
        if uncond.shape[1] > 0:
            uncond[:, -1:, :] = pad.expand(prompt.shape[0], 1, -1)
        return uncond

    def _prefix_frame_embeds(self, codes_prefix: Tensor, trailing: Tensor, pad: Tensor) -> Tensor:
        """Compute exact talker input embeddings `[rows, P, hidden]` for teacher-forcing `codes_prefix`."""
        rows, prefix_frames, groups = codes_prefix.shape
        if groups != self.num_groups:
            raise ValueError(f"codes_prefix has {groups} code groups, expected {self.num_groups}")
        embedded = F.embedding(codes_prefix[:, :, 0], self.codec_embedding)
        for step in range(self.sub_steps):
            embedded = embedded + F.embedding(codes_prefix[:, :, step + 1], self.sub_embedding[step])
        text_frames = trailing.shape[1]
        if prefix_frames <= text_frames:
            text_part = trailing[:, :prefix_frames]
        elif text_frames == 0:
            text_part = pad.expand(rows, prefix_frames, -1)
        else:
            tail = pad.expand(rows, prefix_frames - text_frames, -1)
            text_part = torch.cat((trailing[:, :text_frames], tail), dim=1)
        return embedded + text_part

    def _make_generator(self, prompt: Tensor, trailing: Tensor) -> torch.Generator | None:
        if not self.salt_text:
            return None
        base_seed = 0 if self.call_seed is None else int(self.call_seed)
        if self.call_text is not None:
            salted = content_salted_seed(base_seed, self.call_text)
        else:
            salted = _content_fingerprint_seed(base_seed, prompt, trailing)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(salted)
        return gen

    @torch.no_grad()
    def generate(self, **kwargs: Any) -> Any:
        """`talker.generate`, as `Qwen3TTSForConditionalGeneration.generate` calls it."""
        sampling = served_sampling(kwargs, self.talker.generation_config)
        if sampling is None or self.foreign or set(INPUT_KEYS) - set(kwargs):
            self.counters["old_settings"] += 1
            return self.original_generate(**kwargs)
        if not bool(kwargs["attention_mask"].all()):
            self.counters["old_padding"] += 1
            return self.original_generate(**kwargs)
        embeds: Tensor = kwargs["inputs_embeds"]
        if embeds.shape[1] + sampling.max_new_tokens > self._table_size(self.max_frames):
            self.counters["old_capacity"] += 1
            return self.original_generate(**kwargs)
        return self._run(embeds, kwargs["trailing_text_hidden"], kwargs["tts_pad_embed"], sampling)

    @torch.no_grad()
    def generate_from_prefix(self, codes_prefix: Tensor, **kwargs: Any) -> _Output:
        """AR KV-cache prefix-continuation rewind: teacher-force an anchor take's acoustic `codes_prefix`
        (`(P, num_groups)` or `(rows, P, num_groups)`) through the talker KV cache and seamlessly continue generating
        new frames from frame `P` onward without waveform splicing."""
        sampling = served_sampling(kwargs, self.talker.generation_config)
        if sampling is None or self.foreign or set(INPUT_KEYS) - set(kwargs):
            raise ValueError("generate_from_prefix requires served sampling settings and all talker input tensors")
        if not bool(kwargs["attention_mask"].all()):
            raise ValueError("generate_from_prefix does not support padded attention masks")
        prompt: Tensor = kwargs["inputs_embeds"]
        trailing: Tensor = kwargs["trailing_text_hidden"]
        pad: Tensor = kwargs["tts_pad_embed"]
        rows = prompt.shape[0]
        if codes_prefix.ndim == 2:
            prefix = codes_prefix.unsqueeze(0).expand(rows, -1, -1).contiguous()
        elif codes_prefix.ndim == 3:
            if codes_prefix.shape[0] == 1 and rows > 1:
                prefix = codes_prefix.expand(rows, -1, -1).contiguous()
            elif codes_prefix.shape[0] != rows:
                raise ValueError(f"codes_prefix batch {codes_prefix.shape[0]} does not match prompt rows {rows}")
            else:
                prefix = codes_prefix.contiguous()
        else:
            raise ValueError(f"codes_prefix must be 2-D or 3-D, got shape {tuple(codes_prefix.shape)}")
        prefix = prefix.to(device=self.device, dtype=torch.long)
        prefix_frames = prefix.shape[1]
        if prompt.shape[1] + prefix_frames + sampling.max_new_tokens > self._table_size(self.max_frames):
            raise ValueError(
                f"prefix ({prefix_frames}) + prompt ({prompt.shape[1]}) + max_new_tokens ({sampling.max_new_tokens}) "
                f"exceeds buffer capacity ({self._table_size(self.max_frames)})"
            )
        if prefix_frames == 0:
            return self._run(prompt, trailing, pad, sampling)
        return self._run(prompt, trailing, pad, sampling, codes_prefix=prefix)

    def _run(
        self,
        prompt: Tensor,
        trailing: Tensor,
        pad: Tensor,
        sampling: Sampling,
        *,
        codes_prefix: Tensor | None = None,
    ) -> _Output:
        rows, length = prompt.shape[0], prompt.shape[1]
        prefix_frames = 0 if codes_prefix is None else int(codes_prefix.shape[1])
        steps = sampling.max_new_tokens
        graphs = self.graphs
        b = self._buffers(rows, sampling)
        self.counters["fast"] += 1
        banned = b.banned
        banned.fill_(False)
        if sampling.suppress:
            banned[list(sampling.suppress)] = True
        if sampling.min_new_tokens > prefix_frames:
            banned[sampling.eos] = True
        b.seen.fill_(False)
        b.unfinished.fill_(True)
        b.invalid.fill_(False)
        batch_sampling = self._prepare_batch_sampling(b, sampling)
        self._active_batch_sampling = batch_sampling
        gen = self._make_generator(prompt, trailing)
        gamma = self.prosody_pmi_gamma
        eager_until = self._eager_until(prefix_frames + steps)
        self.probed = None
        self._probe = [] if self.probe_frames > 0 else None

        try:
            stack = self.stack
            if codes_prefix is not None and prefix_frames > 0:
                b.codes[:, :prefix_frames].copy_(codes_prefix)
                b.seen.scatter_(1, codes_prefix[:, :, 0], True)
                b.unfinished.logical_and_(~(codes_prefix[:, :, 0] == sampling.eos).any(dim=1))
                prefix_embeds = self._prefix_frame_embeds(codes_prefix, trailing, pad)
                prefill = torch.cat((prompt, prefix_embeds), dim=1)
                prefill_len = length + prefix_frames
            else:
                prefill = prompt
                prefill_len = length

            # The prompt (and optional acoustic prefix): one causal call of the whole stack.
            hidden = _decode(stack, prefill, b.keys, b.values, 0, stack.cos[:prefill_len], stack.sin[:prefill_len])
            b.past_hidden.copy_(hidden[:, -1:, :])
            logits = F.linear(hidden, self.codec_head)[:, -1, :]
            if gamma > 0.0:
                uncond_keys, uncond_values = self._ensure_uncond_kv(b)
                uncond_prompt = self._build_uncond_prompt(prompt, pad)
                if codes_prefix is not None and prefix_frames > 0:
                    uncond_prefix = self._prefix_frame_embeds(
                        codes_prefix, trailing[:, :0], pad
                    )  # same acoustic codes, neutral pad text
                    uncond_prefill = torch.cat((uncond_prompt, uncond_prefix), dim=1)
                else:
                    uncond_prefill = uncond_prompt
                uncond_hidden = _decode(
                    stack,
                    uncond_prefill,
                    uncond_keys,
                    uncond_values,
                    0,
                    stack.cos[:prefill_len],
                    stack.sin[:prefill_len],
                )
                uncond_logits = F.linear(uncond_hidden, self.codec_head)[:, -1, :]
                logits = contrastive_pmi_logits(logits, uncond_logits, gamma)

            if gen is None:
                b.noise.exponential_(1)
            else:
                b.noise.exponential_(1, generator=gen)
            self._sample(b, logits, sampling, prefix_frames)

            text_frames = trailing.shape[1]
            listener = self.listener
            done = 1
            while True:
                total_done = prefix_frames + done
                if listener is None:
                    running, invalid = torch.stack((b.unfinished.any(), b.invalid)).tolist()  # the frame's one read
                else:  # the same read, with the first row's state beside it
                    self._running = b.unfinished
                    state = b.unfinished[self.listen_row]
                    running, invalid, first = torch.stack((b.unfinished.any(), b.invalid, state)).tolist()
                if invalid:  # `torch.multinomial`'s error, which the old loop would have raised at this draw
                    raise RuntimeError("probability tensor contains either `inf`, `nan` or element < 0")
                if listener is not None:
                    listener(b.codes, total_done - 1, bool(first) and done < steps)
                if not running or done >= steps:
                    break
                # One frame: the old loop draws the predictor's 15 first and the talker's after them.
                if total_done == sampling.min_new_tokens:
                    banned[sampling.eos] = False
                index = total_done - 1
                b.text.copy_(trailing[:, index].unsqueeze(1) if index < text_frames else pad)
                if gen is None:
                    for row in b.sub_noise:
                        row.exponential_(1)
                    b.noise.exponential_(1)
                else:
                    for row in b.sub_noise:
                        row.exponential_(1, generator=gen)
                    b.noise.exponential_(1, generator=gen)
                position = length + index
                draw_idx = total_done
                use_hetero = batch_sampling is not None and batch_sampling.applies(draw_idx)
                can_triton_combined = (
                    graphs
                    and self.use_triton
                    and b.triton_runner is not None
                    and draw_idx >= eager_until
                    and gamma == 0.0
                    and self._probe is None
                    and (not use_hetero or (batch_sampling is not None and batch_sampling.top_k is None))
                )
                if can_triton_combined:
                    self._replay_triton_frame(b, position, index, sampling, hetero=use_hetero)
                elif graphs:
                    self._replay_frame(b, sampling)
                    b.codes[:, index].copy_(b.frame)
                    if draw_idx < eager_until or gamma > 0.0:
                        self.counters["eager_steps"] += 1
                        self._talker_step(b, position, sampling, draw_idx, pad=pad if gamma > 0.0 else None)
                    elif use_hetero and batch_sampling is not None and batch_sampling.top_k is None:
                        self._replay_hetero_step(b, position, sampling, draw_idx, pad=None)
                    elif use_hetero:
                        self.counters["eager_steps"] += 1
                        self._talker_step(b, position, sampling, draw_idx, pad=None)
                    else:
                        self._replay_step(b, position, sampling)
                else:
                    self._predict_frame(b, sampling)
                    b.codes[:, index].copy_(b.frame)
                    self._talker_step(b, position, sampling, draw_idx, pad=pad if gamma > 0.0 else None)
                done += 1
            if self._probe is not None:
                self.probed = self._probed(self._probe)
                self._probe = None
            return _Output(b.codes, prefix_frames + done)
        finally:
            self._active_batch_sampling = None

    def row_running(self, row: int) -> bool:
        """Whether `row` of the call a listener is hearing has not drawn its stop token (one read; development)."""
        if self._running is None:
            raise RuntimeError("no call is being listened to")
        return bool(self._running[row].item())

    def _eager_until(self, steps: int) -> int:
        """The first draw a recorded talker step may make (`_run`): 0 when no eager development setting is set."""
        row, probe = self.first_row, self.probe_frames
        until = probe if row is None else max(steps if row.frames is None else row.frames, probe)
        if getattr(self, "prosody_pmi_gamma", 0.0) > 0.0:
            until = max(until, steps)
        return until

    @staticmethod
    def _probed(noted: list[tuple[Tensor, Tensor]]) -> dict[str, list[list[float]]]:
        """Per row, per draw (`probed`), read once at the end of the call."""
        logp = torch.stack([p for p, _ in noted], dim=1).to(torch.float64).cpu()
        entropy = torch.stack([e for _, e in noted], dim=1).to(torch.float64).cpu()
        return {"logp": logp.tolist(), "entropy": entropy.tolist()}


def install(
    talker: Any,
    defaults: dict[str, Any],
    *,
    graphs: bool = True,
    max_frames: int = MAX_FRAMES_DEFAULT,
    capture_frames: int | None = None,
    capture_rows: int = TAKES,
    salt_text: bool = False,
    prosody_pmi_gamma: float = 0.0,
    heterogeneous: bool = False,
) -> FastLoop:
    """Replace `talker.generate` on this instance with the fast loop, and record its graphs for the served batch;
    returns the loop. `defaults` is the base's card (`ModelSpec.defaults`), the settings the served calls have.
    When `capture_frames` is None, reads `SPERO_FAST_CAPTURE_FRAMES` (defaulting to `CAPTURE_FRAMES`)."""
    resolved_frames = (
        int(os.environ.get("SPERO_FAST_CAPTURE_FRAMES", CAPTURE_FRAMES))
        if capture_frames is None
        else max(0, int(capture_frames))
    )
    loop = FastLoop(
        talker,
        graphs=graphs,
        max_frames=max_frames,
        salt_text=salt_text,
        prosody_pmi_gamma=prosody_pmi_gamma,
    ).install()
    loop.capture_frames = resolved_frames
    sampling = sampling_for(talker, defaults)
    loop.capture_ahead(
        capture_rows,
        PROMPT_LENGTH,
        resolved_frames,
        sampling,
        heterogeneous=heterogeneous,
    )
    if loop.use_triton and resolved_frames > 0 and capture_rows != 1:
        # Single-graph B=1 capture costs ~150 ms and <40 MB VRAM, eliminating eager fallback on 1-row calls.
        loop.capture_ahead(1, PROMPT_LENGTH, 1, sampling, heterogeneous=False)
    return loop
