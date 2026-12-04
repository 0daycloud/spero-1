"""A streamed take: the first row of a fast-loop call, decoded while the call runs (`docs/stream.md`).

`TakeStream.frame` is a `spero.renderer.fast_loop.Listener`. Every few frames it decodes the first row with the
codec's own decoder and hands the new audio to `emit`, and it ends the call (`Stopped`) when that row has stopped: the
other five rows are the takes a whole-file render would have chosen among, and a stream has already sent this one.

**Why the pieces are the take.** The 12 Hz codec's decoder only looks backwards: its convolutions are causal and its
transformer attends over a sliding causal window (`Qwen3TTSTokenizerV2Decoder`). The samples of a frame therefore do
not depend on the frames after it. Each decode here runs over the take from its first frame to the newest one, and
only the samples of the new frames are kept, so a piece is the audio one decode of the whole take holds at that place.
What remains is the rounding of bfloat16 on another shape: 34 to 41 dB below the take, the same as the whole-file
path's own decode differs from a one-pass decode (`reports/stream/`). Keeping only a window of frames
before the new ones does not do: eight layers of attention reach back several windows, and with 72 frames of context
the difference past the first 72 frames was 13 to 28 dB below the take.

**How big the pieces are.** The first comes after `first` frames. The second comes one frame later and the third two
after that: what a caller gets of the first piece is only the part from the take's first sound on, often under
100 ms, and a caller that plays from its first byte would run dry if it then had to wait for three more frames and
their decode. After those, a piece every `every` frames; once a take is long, a piece is a `1 / stretch` share of
what has been sent. One decode of n frames costs about 22 ms up to 100 frames and grows with n after that
(`reports/stream/`), so pieces that grow with the take keep the decoding bounded per frame, and by then the caller
holds seconds of audio it has not played.

The first row is the take a whole-file render calls slot 0, with the same tokens: the call is the same six rows with
the same seed, and a listener draws nothing (`fast_loop`'s docstring).

Runs in the base's environment, beside the model.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import os
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from spero_tts.renderer.fast_loop import Stopped

Audio = npt.NDArray[np.float32]

SAMPLES_PER_FRAME = 1920
"""The codec's 12.5 frames a second at 24 kHz."""
FIRST_FRAMES = 2
"""Frames before the first piece: 160 ms of audio, which leaves the model's short lead-in and reaches the first sound
in most takes."""
EVERY_FRAMES = 3
"""Frames per later piece, 240 ms: the call runs several times faster than the audio plays, so nothing waits on it."""
STRETCH = 50
"""Past 200 frames sent (16 s), a piece is a fiftieth of what has been sent: 6 frames at 24 s, 12 at 48 s."""
STATEFUL_DECODE_ENV = "SPERO_STATEFUL_STREAM_DECODE"
"""Opt-in env toggle for `StatefulCausalDecoder` inside `TakeStream` (off by default until H100 < -35 dB gate)."""


def _env_stateful_default() -> bool:
    return os.environ.get(STATEFUL_DECODE_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


# --- stateful causal streaming decoder primitives -------------------------------------------------------------------


class CausalConv1dState:
    """Exact $O(1)$-per-frame overlap buffer for a causal 1-D convolution (`stride >= 1`, `dilation >= 1`)."""

    def __init__(self, conv: nn.Conv1d) -> None:
        self.conv = conv
        self.kernel_size = int(conv.kernel_size[0])
        self.stride = int(conv.stride[0])
        self.dilation = int(conv.dilation[0])
        self.groups = int(conv.groups)
        self.context = (self.kernel_size - 1) * self.dilation
        self.history: Tensor | None = None

    def reset(self) -> None:
        self.history = None

    def step(self, x: Tensor) -> Tensor:
        if x.shape[-1] == 0:
            return x.new_empty((x.shape[0], self.conv.out_channels, 0))
        if self.context == 0:
            return F.conv1d(
                x,
                self.conv.weight,
                self.conv.bias,
                stride=self.stride,
                padding=0,
                dilation=self.dilation,
                groups=self.groups,
            )
        if self.history is None:
            pad = x.new_zeros((x.shape[0], x.shape[1], self.context))
            buf = torch.cat((pad, x), dim=-1)
        else:
            buf = torch.cat((self.history, x), dim=-1)
        out = F.conv1d(
            buf,
            self.conv.weight,
            self.conv.bias,
            stride=self.stride,
            padding=0,
            dilation=self.dilation,
            groups=self.groups,
        )
        self.history = buf[..., -self.context :].detach().clone()
        return out


class CausalConvTranspose1dState:
    """Exact $O(1)$-per-frame overlap-add state for a causal 1-D transposed convolution (`trim_right_ratio == 1.0`).

    A causal transposed conv of kernel size `K` and stride `S` (`K >= S`) trims `overlap = K - S` samples from the
    right of the full output so `T` input frames produce exactly `T * S` output samples. For any chunk size `L >= 1`,
    running `conv_transpose1d` without bias produces `L * S + overlap` samples; adding the saved `overlap`-sample tail
    into `y[..., :overlap]` and carrying `y[..., L * S:]` into the next step reproduces full-sequence output exactly.
    """

    def __init__(self, conv_t: nn.ConvTranspose1d) -> None:
        self.conv_t = conv_t
        self.kernel_size = int(conv_t.kernel_size[0])
        self.stride = int(conv_t.stride[0])
        self.dilation = int(conv_t.dilation[0])
        self.groups = int(conv_t.groups)
        if self.dilation != 1 or self.kernel_size < self.stride:
            raise ValueError(
                f"causal ConvTranspose1d streaming requires dilation=1 and kernel_size >= stride "
                f"(got K={self.kernel_size}, S={self.stride}, D={self.dilation})"
            )
        self.overlap = self.kernel_size - self.stride
        self.tail: Tensor | None = None

    def reset(self) -> None:
        self.tail = None

    def step(self, x: Tensor) -> Tensor:
        frames = int(x.shape[-1])
        if frames == 0:
            return x.new_empty((x.shape[0], self.conv_t.out_channels, 0))
        y = F.conv_transpose1d(
            x,
            self.conv_t.weight,
            bias=None,
            stride=self.stride,
            padding=0,
            output_padding=0,
            groups=self.groups,
            dilation=1,
        )
        emit_len = frames * self.stride
        if self.overlap > 0:
            if self.tail is not None:
                y[..., : self.overlap] = y[..., : self.overlap] + self.tail
            self.tail = y[..., emit_len:].detach().clone()
        out = y[..., :emit_len]
        if self.conv_t.bias is not None:
            out = out + self.conv_t.bias.view(1, -1, 1)
        return out


class SlidingWindowKVState:
    """Bounded per-layer KV cache for causal sliding-window attention (`O(window_size)` per step)."""

    def __init__(self, window_size: int | None = None) -> None:
        self.window_size = window_size
        self.keys: Tensor | None = None
        self.values: Tensor | None = None
        self.seen: int = 0

    def reset(self) -> None:
        self.keys = None
        self.values = None
        self.seen = 0

    def update(self, new_k: Tensor, new_v: Tensor) -> tuple[Tensor, Tensor, int]:
        """Append `(new_k, new_v)` (`[B, H, L, D]`), crop to `window_size`, and return `(k, v, offset_before)`."""
        offset = self.seen
        if self.keys is None or self.values is None:
            k, v = new_k, new_v
        else:
            k = torch.cat((self.keys, new_k), dim=-2)
            v = torch.cat((self.values, new_v), dim=-2)
        if self.window_size is not None and k.shape[-2] > self.window_size:
            k = k[:, :, -self.window_size :, :].contiguous()
            v = v[:, :, -self.window_size :, :].contiguous()
        self.keys = k.detach()
        self.values = v.detach()
        self.seen += int(new_k.shape[-2])
        return k, v, offset


def sliding_window_causal_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    window_size: int | None = None,
    q_offset: int = 0,
    k_offset: int = 0,
    scale: float | None = None,
) -> Tensor:
    """Exact causal sliding-window scaled dot-product attention for chunked or full-sequence decoding.

    `q` has shape `[B, H, L_q, D]` covering absolute positions `[q_offset, q_offset + L_q)`;
    `k`, `v` have shape `[B, H, L_k, D]` covering absolute positions `[k_offset, k_offset + L_k)`.
    """
    lq, lk = int(q.shape[-2]), int(k.shape[-2])
    q_pos = torch.arange(q_offset, q_offset + lq, device=q.device)[:, None]
    k_pos = torch.arange(k_offset, k_offset + lk, device=q.device)[None, :]
    diff = q_pos - k_pos
    allowed = diff >= 0
    if window_size is not None:
        allowed = allowed & (diff < window_size)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0, scale=scale)


def _is_causal_conv1d_wrapper(mod: nn.Module) -> nn.Conv1d | None:
    """Detect HF/Mimi/Qwen3-TTS causal Conv1d wrappers (e.g. `Qwen3TTSTokenizerV2CausalConvNet`)."""
    inner = getattr(mod, "conv", None)
    if not isinstance(inner, nn.Conv1d):
        return None
    name = type(mod).__name__.lower()
    if "trans" in name:
        return None
    if ("causal" in name or getattr(mod, "causal", False)) and int(inner.stride[0]) == 1:
        return inner
    return None


def _is_causal_conv_transpose1d_wrapper(mod: nn.Module) -> nn.ConvTranspose1d | None:
    """Detect HF/Mimi/Qwen3-TTS causal ConvTranspose1d wrappers (e.g. `Qwen3TTSTokenizerV2CausalTransConvNet`)."""
    inner = getattr(mod, "conv", None)
    if not isinstance(inner, nn.ConvTranspose1d):
        return None
    name = type(mod).__name__.lower()
    if "causal" in name or getattr(mod, "causal", False):
        trim_ratio = getattr(mod, "trim_right_ratio", 1.0)
        if (
            float(trim_ratio) == 1.0
            and int(inner.dilation[0]) == 1
            and int(inner.kernel_size[0]) >= int(inner.stride[0])
        ):
            return inner
    return None


def _crop_hf_past_key_values(past_key_values: Any, window_size: int | None) -> Any:
    """Bound HF `DynamicCache` or legacy tuple KV cache to the last `window_size` tokens for $O(1)$ step cost."""
    if past_key_values is None or window_size is None or window_size <= 0:
        return past_key_values
    # transformers >= 4.45 DynamicCache (key_cache/value_cache or layers list)
    key_cache = getattr(past_key_values, "key_cache", None)
    value_cache = getattr(past_key_values, "value_cache", None)
    if isinstance(key_cache, list) and isinstance(value_cache, list):
        for i in range(len(key_cache)):
            if isinstance(key_cache[i], Tensor) and key_cache[i].shape[-2] > window_size:
                key_cache[i] = key_cache[i][..., -window_size:, :].contiguous()
                value_cache[i] = value_cache[i][..., -window_size:, :].contiguous()
        return past_key_values
    layers = getattr(past_key_values, "layers", None)
    if isinstance(layers, list):
        for layer in layers:
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            if isinstance(keys, Tensor) and isinstance(values, Tensor) and keys.shape[-2] > window_size:
                layer.keys = keys[..., -window_size:, :].contiguous()
                layer.values = values[..., -window_size:, :].contiguous()
        return past_key_values
    if isinstance(past_key_values, tuple):
        cropped = []
        for entry in past_key_values:
            if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], Tensor):
                k, v = entry
                if k.shape[-2] > window_size:
                    k = k[..., -window_size:, :].contiguous()
                    v = v[..., -window_size:, :].contiguous()
                cropped.append((k, v))
            else:
                cropped.append(entry)
        return tuple(cropped)
    return past_key_values


def _is_qwen3_v2_decoder(decoder: Any) -> bool:
    """True when `decoder` exposes `Qwen3TTSTokenizerV2Decoder`'s causal stage structure."""
    if not isinstance(decoder, nn.Module):
        return False
    required = ("quantizer", "pre_conv", "pre_transformer", "upsample", "decoder")
    return all(hasattr(decoder, attr) for attr in required) and callable(getattr(decoder.quantizer, "decode", None))


class StatefulCausalDecoder:
    """$O(1)$-per-frame incremental streaming wrapper for causal 12 Hz speech codec decoders.

    Inspects the decoder at initialization:
    - If `decoder` exposes a native `decode_step` / `reset_state` protocol, delegates directly (`mode="native"`).
    - If `decoder` matches `Qwen3TTSTokenizerV2Decoder` (`quantizer`, `pre_conv`, `pre_transformer`, `upsample`,
      `decoder`), caches per-layer causal Conv1d left-context buffers, causal ConvTranspose1d overlap-add tails,
      and `pre_transformer` sliding-window KV caches (`mode="qwen3_v2"`).
    - If `decoder` is a causal `nn.Module` built from causal conv / conv-transpose / stateful sliding-window layers
      with no uncached non-causal convolutions, patches those layers transiently during each step
      (`mode="causal_module"`).
    - Otherwise gracefully falls back to full-prefix decoding (`mode="fallback"`), guaranteeing zero crashes on
      mocked callables or unfamiliar decoder architectures.
    """

    def __init__(self, decoder: Any, *, samples_per_frame: int = SAMPLES_PER_FRAME) -> None:
        self.decoder = decoder
        self.samples_per_frame = int(samples_per_frame)
        self.frames_decoded: int = 0
        self._row: int | None = None
        self._conv_states: list[tuple[nn.Module, CausalConv1dState | CausalConvTranspose1dState]] = []
        self._kv_modules: list[Any] = []
        self._past_key_values: Any = None
        self._transformer_window: int | None = None
        self.mode: str = "fallback"
        self.fallback: bool = True
        self._inspect()

    def _inspect(self) -> None:
        dec = self.decoder
        if callable(getattr(dec, "decode_step", None)) and callable(getattr(dec, "reset_state", None)):
            self.mode = "native"
            self.fallback = False
            return
        if not isinstance(dec, nn.Module):
            self.mode = "fallback"
            self.fallback = True
            return
        if _is_qwen3_v2_decoder(dec):
            pre_conv = getattr(dec, "pre_conv", None)
            upsample = getattr(dec, "upsample", None)
            inner_dec = getattr(dec, "decoder", None)
            if (
                isinstance(pre_conv, nn.Module)
                and isinstance(upsample, nn.Module)
                and isinstance(inner_dec, nn.Module)
                and self._collect_conv_states(pre_conv)
                and self._collect_conv_states(upsample)
                and self._collect_conv_states(inner_dec)
            ):
                cfg = getattr(dec.pre_transformer, "config", None)
                win = getattr(cfg, "sliding_window", None)
                self._transformer_window = int(win) if isinstance(win, int) and win > 0 else None
                self.mode = "qwen3_v2"
                self.fallback = False
                return
            self._conv_states.clear()
            self.mode = "fallback"
            self.fallback = True
            return
        if self._collect_conv_states(dec, allow_kv_blocks=True) and (self._conv_states or self._kv_modules):
            self.mode = "causal_module"
            self.fallback = False
            return
        self._conv_states.clear()
        self._kv_modules.clear()
        self.mode = "fallback"
        self.fallback = True

    def _collect_conv_states(self, root: nn.Module, *, allow_kv_blocks: bool = False) -> bool:
        """Walk `root` and register streaming states for causal Conv1d / ConvTranspose1d wrappers.

        Returns False if any uncached temporal convolution with kernel > 1 is encountered.
        """
        wrapped_inner: set[int] = set()
        for mod in root.modules():
            if id(mod) in wrapped_inner:
                continue
            conv1d = _is_causal_conv1d_wrapper(mod)
            if conv1d is not None:
                self._conv_states.append((mod, CausalConv1dState(conv1d)))
                wrapped_inner.add(id(conv1d))
                continue
            conv_t = _is_causal_conv_transpose1d_wrapper(mod)
            if conv_t is not None:
                self._conv_states.append((mod, CausalConvTranspose1dState(conv_t)))
                wrapped_inner.add(id(conv_t))
                continue
            if (
                allow_kv_blocks
                and callable(getattr(mod, "forward_step", None))
                and callable(getattr(mod, "reset_state", None))
            ):
                self._kv_modules.append(mod)
                continue
        # Reject modules that contain bare non-causal temporal convolutions with kernel_size > 1
        for mod in root.modules():
            if id(mod) in wrapped_inner:
                continue
            if isinstance(mod, nn.Conv1d) and int(mod.kernel_size[0]) > 1:
                return False
            if isinstance(mod, nn.ConvTranspose1d) and int(mod.kernel_size[0]) > int(mod.stride[0]):
                return False
        return True

    def reset(self) -> None:
        self.frames_decoded = 0
        self._row = None
        self._past_key_values = None
        if self.mode == "native":
            self.decoder.reset_state()
        for _, state in self._conv_states:
            state.reset()
        for mod in self._kv_modules:
            mod.reset_state()

    @contextlib.contextmanager
    def _stateful_conv_context(self) -> Iterator[None]:
        """Temporarily redirect inspected causal conv wrappers (and optional stateful attention blocks) to their
        cached step methods, always restoring original forwards on exit."""
        saved: list[tuple[nn.Module, Any]] = []
        try:
            for mod, state in self._conv_states:
                saved.append((mod, mod.forward))
                mod.forward = state.step
            for mod in self._kv_modules:
                saved.append((mod, mod.forward))
                mod.forward = mod.forward_step
            yield
        finally:
            for mod, orig in saved:
                mod.forward = orig

    def _step_qwen3_v2(self, new_codes: Tensor) -> Tensor:
        dec = self.decoder
        n_new = int(new_codes.shape[-1])
        pos_start = self.frames_decoded
        with self._stateful_conv_context():
            hidden = dec.quantizer.decode(new_codes)
            hidden = dec.pre_conv(hidden).transpose(1, 2)
            # Incremental sliding-window transformer pass with KV cache
            tf_kwargs: dict[str, Any] = {"inputs_embeds": hidden, "use_cache": True}
            sig = inspect.signature(dec.pre_transformer.forward)
            if "past_key_values" in sig.parameters:
                tf_kwargs["past_key_values"] = self._past_key_values
            if "cache_position" in sig.parameters:
                tf_kwargs["cache_position"] = torch.arange(
                    pos_start, pos_start + n_new, device=hidden.device, dtype=torch.long
                )
            tf_out = dec.pre_transformer(**tf_kwargs)
            hidden = tf_out.last_hidden_state if hasattr(tf_out, "last_hidden_state") else tf_out[0]
            past = getattr(tf_out, "past_key_values", None)
            if past is None and isinstance(tf_out, tuple) and len(tf_out) > 1:
                past = tf_out[1]
            self._past_key_values = _crop_hf_past_key_values(past, self._transformer_window)
            hidden = hidden.permute(0, 2, 1)
            for blocks in dec.upsample:
                for block in blocks:
                    hidden = block(hidden)
            wav = hidden
            for block in dec.decoder:
                wav = block(wav)
            clamped: Tensor = wav.clamp(min=-1.0, max=1.0)
            return clamped

    def step(self, new_codes: Tensor) -> Tensor:
        """Decode incremental codec frames `[B, groups, L]` -> waveform `[B, 1, L * samples_per_frame]`."""
        if self.fallback:
            raise RuntimeError("StatefulCausalDecoder is in fallback mode; use decode_incremental()")
        n_new = int(new_codes.shape[-1])
        if n_new == 0:
            return new_codes.new_empty((new_codes.shape[0], 1, 0), dtype=torch.float32)
        with torch.no_grad():
            if self.mode == "native":
                wav = self.decoder.decode_step(new_codes)
            elif self.mode == "qwen3_v2":
                wav = self._step_qwen3_v2(new_codes)
            else:
                with self._stateful_conv_context():
                    wav = self.decoder(new_codes)
        self.frames_decoded += n_new
        out_wav: Tensor = wav
        return out_wav

    def decode_incremental(self, row_codes: Tensor, sent: int, whole: int, *, row: int = 0) -> Audio:
        """Decode frames `[sent, whole)` of a single take (`row_codes`: `[frames, groups]`).

        Uses $O(1)$-per-frame stateful incremental decoding when supported and contiguous (`sent == frames_decoded`);
        automatically falls back to full-prefix decoding otherwise.
        """
        if whole <= sent:
            return np.zeros(0, dtype=np.float32)
        if not self.fallback:
            if self._row is not None and self._row != row:
                self.reset()
            if sent == 0 and self.frames_decoded != 0:
                self.reset()
            self._row = row
            if sent == self.frames_decoded:
                try:
                    chunk = row_codes[sent:whole].transpose(0, 1).unsqueeze(0)
                    wav = self.step(chunk)
                    return wav[0, 0].to(torch.float32).cpu().numpy()
                except Exception:
                    # Graceful fallback: never break a live stream if an unexpected layer fails stateful stepping
                    self.fallback = True
                    self.mode = "fallback"
        window = row_codes[:whole].transpose(0, 1).unsqueeze(0)
        with torch.no_grad():
            wav = self.decoder(window)
        fresh = wav[0, 0, sent * self.samples_per_frame :]
        return np.asarray(fresh.to(torch.float32).cpu().numpy(), dtype=np.float32)


def measure_streaming_error_db(
    decoder: Any,
    codes: Tensor,
    chunk_sizes: Sequence[int],
    *,
    samples_per_frame: int = SAMPLES_PER_FRAME,
) -> tuple[float, float]:
    """Compare one-pass full decode against `StatefulCausalDecoder` chunked decode.

    `codes` has shape `[frames, groups]`. Returns `(rms_error_db, max_abs_error)` where more negative `rms_error_db`
    means closer agreement (`-inf` for bit-exact equality; H100 verification target is `< -35 dB`).
    """
    total = int(codes.shape[0])
    with torch.no_grad():
        ref = decoder(codes.transpose(0, 1).unsqueeze(0))[0, 0].to(torch.float32).cpu().numpy()
    stateful = StatefulCausalDecoder(decoder, samples_per_frame=samples_per_frame)
    pieces: list[Audio] = []
    sent = 0
    for size in chunk_sizes:
        if sent >= total:
            break
        whole = min(total, sent + int(size))
        pieces.append(stateful.decode_incremental(codes, sent, whole))
        sent = whole
    if sent < total:
        pieces.append(stateful.decode_incremental(codes, sent, total))
    streamed = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    if streamed.shape != ref.shape:
        raise ValueError(f"streamed shape {streamed.shape} differs from reference {ref.shape}")
    diff = streamed.astype(np.float64) - ref.astype(np.float64)
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    err_rms = float(np.sqrt(np.mean(diff**2))) if diff.size else 0.0
    ref_rms = float(np.sqrt(np.mean(ref.astype(np.float64) ** 2))) if ref.size else 0.0
    if err_rms == 0.0:
        return -math.inf, 0.0
    denom = max(ref_rms, 1e-12)
    return 20.0 * math.log10(err_rms / denom), max_abs


def piece_frames(sent: int, first: int = FIRST_FRAMES, every: int = EVERY_FRAMES, stretch: int = STRETCH) -> int:
    """How many new frames make the next piece, when `sent` frames have gone out (module docstring)."""
    if sent == 0:
        return first
    if sent == first:
        return 1
    if sent == first + 1:
        return min(2, every)
    return max(every, sent // stretch)


class TakeStream:
    """The listener of one streamed call (module docstring). `emit(audio, final)` gets each piece as float32 at the
    codec's rate, the last one with `final` true (it may be empty); `cancelled` is asked at every frame and ends the
    call without a last piece."""

    def __init__(
        self,
        decoder: Any,
        emit: Callable[[Audio, bool], None],
        *,
        first: int = FIRST_FRAMES,
        every: int = EVERY_FRAMES,
        stretch: int = STRETCH,
        cancelled: Callable[[], bool] = lambda: False,
        stateful: bool | None = None,
    ) -> None:
        if first < 1 or every < 1 or stretch < 1:
            raise ValueError("first, every and stretch must be at least 1")
        self.decoder = decoder
        self.emit = emit
        self.first = first
        self.every = every
        self.stretch = stretch
        self.cancelled = cancelled
        self.stateful = _env_stateful_default() if stateful is None else bool(stateful)
        self._stateful_decoder: StatefulCausalDecoder | None = (
            StatefulCausalDecoder(decoder, samples_per_frame=SAMPLES_PER_FRAME) if self.stateful else None
        )
        self.sent = 0
        """Frames decoded and handed on."""
        self.frames: int | None = None
        """The take's length once it has ended; None while it runs or when it was cancelled."""
        self.was_cancelled = False
        self.row = 0
        """The call's row this streams: the first, but for `OpeningStream`'s choice (development)."""

    @property
    def using_stateful_cache(self) -> bool:
        """True when stateful $O(1)$ incremental decoding is active (and did not fall back to full-prefix)."""
        return self._stateful_decoder is not None and not self._stateful_decoder.fallback

    def frame(self, codes: Tensor, whole: int, running: bool) -> None:
        if self.cancelled():
            self.was_cancelled = True
            raise Stopped
        if running and whole - self.sent < piece_frames(self.sent, self.first, self.every, self.stretch):
            return
        if whole > self.sent:
            self.emit(self._decode(codes, whole), not running)
            self.sent = whole
        elif not running:
            self.emit(np.zeros(0, dtype=np.float32), True)
        if not running:
            self.frames = whole
            raise Stopped

    def _decode(self, codes: Tensor, whole: int) -> Audio:
        """The audio of frames `sent` to `whole`, incrementally when `stateful=True`, else from a prefix decode."""
        if self._stateful_decoder is not None:
            return self._stateful_decoder.decode_incremental(codes[self.row], self.sent, whole, row=self.row)
        window = codes[self.row, :whole].transpose(0, 1).unsqueeze(0)  # [1, groups, frames], as the decoder reads them
        with torch.no_grad():
            wav = self.decoder(window)
        fresh = wav[0, 0, self.sent * SAMPLES_PER_FRAME :]
        return np.asarray(fresh.to(torch.float32).cpu().numpy(), dtype=np.float32)


class OpeningStream:
    """Development (`spero.renderer.opening`, `reports/stream/candidate-2-dev-2026-11-17.md`): the take to stream is
    chosen by its opening. Once `frames` frames of every row are whole, each row's opening (its frames up to then, or
    to its end) is decoded in one call of the decoder and handed to `openings`; the call runs on while they are checked
    elsewhere. `chosen` is asked at every frame after that; once it names a row, that row is streamed from its first
    frame as `TakeStream` streams the first (`loop.listen_row` is moved to it, so the loop tells this listener that
    row's state), and the call ends when that row does. Nothing is sent before the choice: the opening is held back.

    A call that ends before the choice (every row shorter than `frames`, or a check slower than the take) returns
    normally; the worker then sends the chosen row's audio whole (`spero.renderer.worker`)."""

    def __init__(
        self,
        decoder: Any,
        emit: Callable[[Audio, bool], None],
        openings: Callable[[list[Audio]], None],
        chosen: Callable[[], int | None],
        loop: Any,
        *,
        frames: int,
        eos: int,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> None:
        if frames < 1:
            raise ValueError("frames must be at least 1")
        self.take = TakeStream(decoder, emit, cancelled=cancelled)
        self.openings = openings
        self.chosen = chosen
        self.loop = loop
        self.frames = frames
        self.eos = eos
        self.cancelled = cancelled
        self.row: int | None = None
        self.held = False
        """Whether the openings have been handed over."""
        self.lengths: list[int | None] = []
        """Each row's frames at the hand-over, None for a row still running."""

    def _length(self, codes: Tensor, row: int, whole: int) -> int | None:
        """`row`'s frames if it has ended by `whole` frames, else None. A stop drawn at the last draw is not in
        `codes` yet: the loop's own state says so."""
        stops = (codes[row, :whole, 0] == self.eos).nonzero()
        if len(stops):
            return int(stops[0])
        return None if self.loop.row_running(row) else whole

    def hand_over(self, codes: Tensor, whole: int) -> None:
        rows = codes.shape[0]
        self.lengths = [self._length(codes, row, whole) for row in range(rows)]
        window = codes[:, :whole].clone()
        for row, length in enumerate(self.lengths):
            if length is not None:  # past its end a row holds the stop token, which is no code the decoder knows; the
                window[row, length:] = 0  # decoder looks backwards only, so what is there changes nothing kept
        with torch.no_grad():
            wav = self.take.decoder(window.transpose(1, 2))  # [rows, groups, frames]: one decode for all of them
        cut = [(n if n is not None else whole) * SAMPLES_PER_FRAME for n in self.lengths]
        self.openings([wav[row, 0, : cut[row]].to(torch.float32).cpu().numpy() for row in range(rows)])
        self.held = True

    def frame(self, codes: Tensor, whole: int, running: bool) -> None:
        if self.cancelled():
            self.take.was_cancelled = True
            raise Stopped
        if self.row is not None:
            self.take.frame(codes, whole, running)
            return
        if not self.held:
            if whole < self.frames:
                return
            self.hand_over(codes, whole)
        row = self.chosen()
        if row is None:
            return
        self.row = row
        self.loop.listen_row = row
        self.take.row = row
        length = self._length(codes, row, whole)
        if length is not None:  # it has ended: all of it now, and the call is over
            self.take.frame(codes, length, False)
        else:
            self.take.frame(codes, whole, True)
