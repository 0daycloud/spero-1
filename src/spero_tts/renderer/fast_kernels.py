"""Lossless BF16 Triton decode kernels for `spero.renderer.fast_loop`.

Preserves exact BF16 weights and FP32 accumulation (RMSNorm, RoPE, online-softmax GQA attention, logit scoring, and
sampling) while eliminating Python dispatch overhead, fusing QKV / Gate-Up projections and cross-layer Add+RMSNorm,
pre-projecting immutable code-predictor embeddings, and indexing KV cache positions through a GPU-resident `int32`
pointer so ONE single CUDA graph serves every frame position `0 .. max_frames` (replacing 640 length-indexed graphs:
<2 s cold start instead of ~86 s, ~8 GB less VRAM per worker, and zero eager fallback past frame 640).

In-place per-voice adapter switching (`spero.train.voicelock.locked.switch_inplace_weights`) stays 100% CUDA-graph
safe: `FusedStack.refresh()` copies updated `q`/`k`/`v`/`gate`/`up` rows into fixed-address GPU buffers (`w_qkv`,
`w_gu`), while `o` and `down` directly alias the model's `nn.Linear.weight` tensors.

Set `SPERO_FAST_TRITON=0` to disable this backend and fall back to the legacy PyTorch `FastLoop` kernels.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

TRITON_ENV = "SPERO_FAST_TRITON"

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU / Mac dev environments without Triton
    triton = None
    tl = None
    TRITON_AVAILABLE = False


def triton_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """True unless `SPERO_FAST_TRITON` is explicitly set to `"0"`, `"false"`, `"off"`, or `"no"`."""
    raw = (os.environ if environ is None else environ).get(TRITON_ENV)
    if raw is None or not raw.strip():
        return True
    val = raw.strip().lower()
    if val in ("1", "true", "on", "yes"):
        return True
    if val in ("0", "false", "off", "no"):
        return False
    raise ValueError(f"{TRITON_ENV} must be 1/0 (or true/false), not {raw!r}")


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _next_power_of_two(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


def triton_supported(
    device: torch.device,
    dtype: torch.dtype,
    talker_stack: Any,
    sub_stack: Any,
    *,
    min_head_dim: int = 64,
) -> bool:
    """Whether the BF16 Triton single-graph backend can run this talker + code_predictor pair."""
    if not TRITON_AVAILABLE or not triton_enabled():
        return False
    if device.type != "cuda" or dtype != torch.bfloat16:
        return False
    for st in (talker_stack, sub_stack):
        if not st.blocks:
            return False
        hd = int(st.head_dim)
        if hd < min_head_dim or not _is_power_of_two(hd):
            return False
        nq = int(st.blocks[0].q.shape[0]) // hd
        nkv = int(st.kv_heads)
        if nkv <= 0 or nq <= 0 or nq % nkv != 0:
            return False
    return True


if TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _rms_norm_kernel(  # type: ignore[no-untyped-def]
        X, W, Y, stride_x, stride_y, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        x = tl.load(X + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.bfloat16)
        mean_sq = tl.sum(x * x, axis=0) / D
        rstd = tl.math.rsqrt(mean_sq + EPS)
        y = (x * rstd).to(tl.bfloat16) * w
        tl.store(Y + row * stride_y + offs, y, mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _add_rms_norm_kernel(  # type: ignore[no-untyped-def]
        H, D_IN, W, H_OUT, Y_OUT, stride_h, stride_d, stride_y, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        h = tl.load(H + row * stride_h + offs, mask=mask, other=0.0).to(tl.bfloat16)
        d = tl.load(D_IN + row * stride_d + offs, mask=mask, other=0.0).to(tl.bfloat16)
        h_new = (h.to(tl.float32) + d.to(tl.float32)).to(tl.bfloat16)
        tl.store(H_OUT + row * stride_h + offs, h_new, mask=mask)
        x = h_new.to(tl.float32)
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.bfloat16)
        mean_sq = tl.sum(x * x, axis=0) / D
        rstd = tl.math.rsqrt(mean_sq + EPS)
        y = (x * rstd).to(tl.bfloat16) * w
        tl.store(Y_OUT + row * stride_y + offs, y, mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _qkv_norm_rope_kv_write_kernel(  # type: ignore[no-untyped-def]
        QKV,
        Q_NORM,
        K_NORM,
        COS,
        SIN,
        POS_PTR,
        Q_OUT,
        K_CACHE,
        V_CACHE,
        stride_qkv_b,
        stride_qo_b,
        stride_qo_h,
        stride_kc_b,
        stride_kc_h,
        stride_kc_t,
        stride_cos_t,
        NQ: tl.constexpr,
        NKV: tl.constexpr,
        HD: tl.constexpr,
        HALF: tl.constexpr,
        EPS: tl.constexpr,
    ):
        b = tl.program_id(0)
        h = tl.program_id(1)
        pos = tl.load(POS_PTR)
        offs0 = tl.arange(0, HALF)
        offs1 = offs0 + HALF
        cos0 = tl.load(COS + pos * stride_cos_t + offs0).to(tl.bfloat16)
        cos1 = tl.load(COS + pos * stride_cos_t + offs1).to(tl.bfloat16)
        sin0 = tl.load(SIN + pos * stride_cos_t + offs0).to(tl.bfloat16)
        sin1 = tl.load(SIN + pos * stride_cos_t + offs1).to(tl.bfloat16)

        q_dim = NQ * HD
        k_dim = NKV * HD
        if h < NQ:
            base = QKV + b * stride_qkv_b + h * HD
            x0 = tl.load(base + offs0).to(tl.float32)
            x1 = tl.load(base + offs1).to(tl.float32)
            mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / HD
            rstd = tl.math.rsqrt(mean_sq + EPS)
            w0 = tl.load(Q_NORM + offs0).to(tl.bfloat16)
            w1 = tl.load(Q_NORM + offs1).to(tl.bfloat16)
            n0 = (x0 * rstd).to(tl.bfloat16) * w0
            n1 = (x1 * rstd).to(tl.bfloat16) * w1
            r0 = (n0 * cos0) + ((-n1) * sin0)
            r1 = (n1 * cos1) + (n0 * sin1)
            out_base = Q_OUT + b * stride_qo_b + h * stride_qo_h
            tl.store(out_base + offs0, r0)
            tl.store(out_base + offs1, r1)
        else:
            kh = h - NQ
            k_base = QKV + b * stride_qkv_b + q_dim + kh * HD
            x0 = tl.load(k_base + offs0).to(tl.float32)
            x1 = tl.load(k_base + offs1).to(tl.float32)
            mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / HD
            rstd = tl.math.rsqrt(mean_sq + EPS)
            w0 = tl.load(K_NORM + offs0).to(tl.bfloat16)
            w1 = tl.load(K_NORM + offs1).to(tl.bfloat16)
            n0 = (x0 * rstd).to(tl.bfloat16) * w0
            n1 = (x1 * rstd).to(tl.bfloat16) * w1
            r0 = (n0 * cos0) + ((-n1) * sin0)
            r1 = (n1 * cos1) + (n0 * sin1)
            kc_base = K_CACHE + b * stride_kc_b + kh * stride_kc_h + pos * stride_kc_t
            tl.store(kc_base + offs0, r0)
            tl.store(kc_base + offs1, r1)
            v_base = QKV + b * stride_qkv_b + q_dim + k_dim + kh * HD
            v0 = tl.load(v_base + offs0).to(tl.bfloat16)
            v1 = tl.load(v_base + offs1).to(tl.bfloat16)
            vc_base = V_CACHE + b * stride_kc_b + kh * stride_kc_h + pos * stride_kc_t
            tl.store(vc_base + offs0, v0)
            tl.store(vc_base + offs1, v1)

    @triton.jit  # type: ignore[untyped-decorator]
    def _qkv_norm_rope_kv_write_2tok_kernel(  # type: ignore[no-untyped-def]
        QKV,
        Q_NORM,
        K_NORM,
        COS,
        SIN,
        Q_OUT,
        K_CACHE,
        V_CACHE,
        stride_qkv_r,
        stride_qo_b,
        stride_qo_h,
        stride_qo_t,
        stride_kc_b,
        stride_kc_h,
        stride_kc_t,
        stride_cos_t,
        NQ: tl.constexpr,
        NKV: tl.constexpr,
        HD: tl.constexpr,
        HALF: tl.constexpr,
        EPS: tl.constexpr,
    ):
        # grid = (2 * B, NQ + NKV), row r = b * 2 + t where t in {0, 1}
        r = tl.program_id(0)
        h = tl.program_id(1)
        b = r // 2
        t = r % 2
        offs0 = tl.arange(0, HALF)
        offs1 = offs0 + HALF
        cos0 = tl.load(COS + t * stride_cos_t + offs0).to(tl.bfloat16)
        cos1 = tl.load(COS + t * stride_cos_t + offs1).to(tl.bfloat16)
        sin0 = tl.load(SIN + t * stride_cos_t + offs0).to(tl.bfloat16)
        sin1 = tl.load(SIN + t * stride_cos_t + offs1).to(tl.bfloat16)

        q_dim = NQ * HD
        k_dim = NKV * HD
        if h < NQ:
            base = QKV + r * stride_qkv_r + h * HD
            x0 = tl.load(base + offs0).to(tl.float32)
            x1 = tl.load(base + offs1).to(tl.float32)
            mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / HD
            rstd = tl.math.rsqrt(mean_sq + EPS)
            w0 = tl.load(Q_NORM + offs0).to(tl.bfloat16)
            w1 = tl.load(Q_NORM + offs1).to(tl.bfloat16)
            n0 = (x0 * rstd).to(tl.bfloat16) * w0
            n1 = (x1 * rstd).to(tl.bfloat16) * w1
            r0 = (n0 * cos0) + ((-n1) * sin0)
            r1 = (n1 * cos1) + (n0 * sin1)
            out_base = Q_OUT + b * stride_qo_b + h * stride_qo_h + t * stride_qo_t
            tl.store(out_base + offs0, r0)
            tl.store(out_base + offs1, r1)
        else:
            kh = h - NQ
            k_base = QKV + r * stride_qkv_r + q_dim + kh * HD
            x0 = tl.load(k_base + offs0).to(tl.float32)
            x1 = tl.load(k_base + offs1).to(tl.float32)
            mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / HD
            rstd = tl.math.rsqrt(mean_sq + EPS)
            w0 = tl.load(K_NORM + offs0).to(tl.bfloat16)
            w1 = tl.load(K_NORM + offs1).to(tl.bfloat16)
            n0 = (x0 * rstd).to(tl.bfloat16) * w0
            n1 = (x1 * rstd).to(tl.bfloat16) * w1
            r0 = (n0 * cos0) + ((-n1) * sin0)
            r1 = (n1 * cos1) + (n0 * sin1)
            kc_base = K_CACHE + b * stride_kc_b + kh * stride_kc_h + t * stride_kc_t
            tl.store(kc_base + offs0, r0)
            tl.store(kc_base + offs1, r1)
            v_base = QKV + r * stride_qkv_r + q_dim + k_dim + kh * HD
            v0 = tl.load(v_base + offs0).to(tl.bfloat16)
            v1 = tl.load(v_base + offs1).to(tl.bfloat16)
            vc_base = V_CACHE + b * stride_kc_b + kh * stride_kc_h + t * stride_kc_t
            tl.store(vc_base + offs0, v0)
            tl.store(vc_base + offs1, v1)

    @triton.jit  # type: ignore[untyped-decorator]
    def _decode_attn_kernel(  # type: ignore[no-untyped-def]
        Q,
        K_CACHE,
        V_CACHE,
        POS_PTR,
        OUT,
        stride_q_b,
        stride_q_h,
        stride_k_b,
        stride_k_h,
        stride_k_t,
        stride_o_b,
        stride_o_h,
        SCALE: tl.constexpr,
        GQA_RATIO: tl.constexpr,
        HD: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        b = tl.program_id(0)
        hq = tl.program_id(1)
        hkv = hq // GQA_RATIO
        end = tl.load(POS_PTR) + 1
        offs_d = tl.arange(0, HD)
        q = tl.load(Q + b * stride_q_b + hq * stride_q_h + offs_d).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HD], dtype=tl.float32)
        k_base = K_CACHE + b * stride_k_b + hkv * stride_k_h
        v_base = V_CACHE + b * stride_k_b + hkv * stride_k_h

        t = 0
        while t < end:
            offs_t = t + tl.arange(0, BLOCK_T)
            mask_t = offs_t < end
            k = tl.load(
                k_base + offs_t[:, None] * stride_k_t + offs_d[None, :],
                mask=mask_t[:, None],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(k * q[None, :], axis=1) * SCALE
            qk = tl.where(mask_t, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
            p = tl.exp(qk - m_ij)
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v = tl.load(
                v_base + offs_t[:, None] * stride_k_t + offs_d[None, :],
                mask=mask_t[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_ij
            t += BLOCK_T

        out = (acc / l_i).to(tl.bfloat16)
        tl.store(OUT + b * stride_o_b + hq * stride_o_h + offs_d, out)

    @triton.jit  # type: ignore[untyped-decorator]
    def _decode_attn_short_kernel(  # type: ignore[no-untyped-def]
        Q,
        K_CACHE,
        V_CACHE,
        POS_PTR,
        OUT,
        stride_q_b,
        stride_q_h,
        stride_k_b,
        stride_k_h,
        stride_k_t,
        stride_o_b,
        stride_o_h,
        SCALE: tl.constexpr,
        GQA_RATIO: tl.constexpr,
        HD: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        # Single-pass unlooped attention for short code_predictor context (end <= BLOCK_T).
        b = tl.program_id(0)
        hq = tl.program_id(1)
        hkv = hq // GQA_RATIO
        end = tl.load(POS_PTR) + 1
        offs_d = tl.arange(0, HD)
        offs_t = tl.arange(0, BLOCK_T)
        mask_t = offs_t < end
        q = tl.load(Q + b * stride_q_b + hq * stride_q_h + offs_d).to(tl.float32)
        k = tl.load(
            K_CACHE + b * stride_k_b + hkv * stride_k_h + offs_t[:, None] * stride_k_t + offs_d[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.float32)
        qk = tl.sum(k * q[None, :], axis=1) * SCALE
        qk = tl.where(mask_t, qk, -float("inf"))
        m = tl.max(qk, axis=0)
        p = tl.exp(qk - m)
        denom = tl.sum(p, axis=0)
        v = tl.load(
            V_CACHE + b * stride_k_b + hkv * stride_k_h + offs_t[:, None] * stride_k_t + offs_d[None, :],
            mask=mask_t[:, None],
            other=0.0,
        ).to(tl.float32)
        out = (tl.sum(p[:, None] * v, axis=0) / denom).to(tl.bfloat16)
        tl.store(OUT + b * stride_o_b + hq * stride_o_h + offs_d, out)

    @triton.jit  # type: ignore[untyped-decorator]
    def _decode_attn_2tok_causal_kernel(  # type: ignore[no-untyped-def]
        Q,
        K_CACHE,
        V_CACHE,
        OUT,
        stride_q_b,
        stride_q_h,
        stride_q_t,
        stride_k_b,
        stride_k_h,
        stride_k_t,
        stride_o_r,
        stride_o_h,
        SCALE: tl.constexpr,
        GQA_RATIO: tl.constexpr,
        HD: tl.constexpr,
    ):
        # Exact 2-token causal attention for code_predictor prefill (t=0 attends to {0}; t=1 attends to {0, 1}).
        b = tl.program_id(0)
        hq = tl.program_id(1)
        hkv = hq // GQA_RATIO
        offs_d = tl.arange(0, HD)
        v0 = tl.load(V_CACHE + b * stride_k_b + hkv * stride_k_h + offs_d).to(tl.float32)
        tl.store(OUT + (b * 2) * stride_o_r + hq * stride_o_h + offs_d, v0.to(tl.bfloat16))
        q1 = tl.load(Q + b * stride_q_b + hq * stride_q_h + stride_q_t + offs_d).to(tl.float32)
        k0 = tl.load(K_CACHE + b * stride_k_b + hkv * stride_k_h + offs_d).to(tl.float32)
        k1 = tl.load(K_CACHE + b * stride_k_b + hkv * stride_k_h + stride_k_t + offs_d).to(tl.float32)
        v1 = tl.load(V_CACHE + b * stride_k_b + hkv * stride_k_h + stride_k_t + offs_d).to(tl.float32)
        s0 = tl.sum(q1 * k0, axis=0) * SCALE
        s1 = tl.sum(q1 * k1, axis=0) * SCALE
        m = tl.maximum(s0, s1)
        p0 = tl.exp(s0 - m)
        p1 = tl.exp(s1 - m)
        denom = p0 + p1
        out1 = ((p0 * v0 + p1 * v1) / denom).to(tl.bfloat16)
        tl.store(OUT + (b * 2 + 1) * stride_o_r + hq * stride_o_h + offs_d, out1)

    @triton.jit  # type: ignore[untyped-decorator]
    def _silu_mul_kernel(  # type: ignore[no-untyped-def]
        GU, OUT, stride_gu, stride_out, INTER: tl.constexpr, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        offs = col_blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < INTER
        g = tl.load(GU + row * stride_gu + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU + row * stride_gu + INTER + offs, mask=mask, other=0.0).to(tl.bfloat16)
        sg = (g * tl.sigmoid(g)).to(tl.bfloat16)
        tl.store(OUT + row * stride_out + offs, sg * u, mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _embed_sum_add_text_kernel(  # type: ignore[no-untyped-def]
        FRAME,
        CODEC_EMB,
        SUB_EMB_STACK,
        TEXT,
        OUT,
        stride_frame_b,
        stride_emb_v,
        stride_sub_s,
        stride_sub_v,
        stride_text_b,
        stride_out_b,
        SUB_STEPS: tl.constexpr,
        H: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0)
        col_blk = tl.program_id(1)
        offs = col_blk * BLOCK + tl.arange(0, BLOCK)
        mask = offs < H
        tok0 = tl.load(FRAME + b * stride_frame_b).to(tl.int64)
        acc = tl.load(CODEC_EMB + tok0 * stride_emb_v + offs, mask=mask, other=0.0).to(tl.float32)
        for s in tl.static_range(0, SUB_STEPS):
            tok = tl.load(FRAME + b * stride_frame_b + (s + 1)).to(tl.int64)
            e = tl.load(SUB_EMB_STACK + s * stride_sub_s + tok * stride_sub_v + offs, mask=mask, other=0.0).to(
                tl.float32
            )
            acc = acc.to(tl.bfloat16).to(tl.float32) + e
        txt = tl.load(TEXT + b * stride_text_b + offs, mask=mask, other=0.0).to(tl.float32)
        out = (acc.to(tl.bfloat16).to(tl.float32) + txt).to(tl.bfloat16)
        tl.store(OUT + b * stride_out_b + offs, out, mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _write_codes_slot_kernel(  # type: ignore[no-untyped-def]
        FRAME, CODES, IDX_PTR, stride_f_b, stride_c_b, stride_c_t, G: tl.constexpr, BLOCK_G: tl.constexpr
    ):
        b = tl.program_id(0)
        idx = tl.load(IDX_PTR)
        offs = tl.arange(0, BLOCK_G)
        mask = offs < G
        vals = tl.load(FRAME + b * stride_f_b + offs, mask=mask, other=0)
        tl.store(CODES + b * stride_c_b + idx * stride_c_t + offs, vals, mask=mask)


@dataclass(slots=True)
class FusedBlock:
    """Fixed-address row-major fused weight buffers for one transformer layer (`w_o`/`w_down` alias `block`)."""

    block: Any
    w_qkv: Tensor
    w_gu: Tensor
    q_dim: int
    k_dim: int
    v_dim: int
    inter: int

    def refresh(self) -> None:
        """In-place copy from `block.q/k/v/gate/up` into fixed-address `w_qkv` and `w_gu` (CUDA-graph safe)."""
        q_end = self.q_dim
        k_end = q_end + self.k_dim
        with torch.no_grad():
            self.w_qkv[:q_end].copy_(self.block.q)
            self.w_qkv[q_end:k_end].copy_(self.block.k)
            self.w_qkv[k_end:].copy_(self.block.v)
            self.w_gu[: self.inter].copy_(self.block.gate)
            self.w_gu[self.inter :].copy_(self.block.up)


class FusedStack:
    """Fused row-major weight views of a `_Stack`, supporting CUDA-graph-safe in-place weight refresh."""

    def __init__(self, stack: Any) -> None:
        self.stack = stack
        self.eps = float(stack.eps)
        self.head_dim = int(stack.head_dim)
        self.kv_heads = int(stack.kv_heads)
        self.scaling = float(stack.scaling)
        self.hidden = int(stack.blocks[0].input_norm.shape[0])
        self.q_heads = int(stack.blocks[0].q.shape[0]) // self.head_dim
        self.gqa_ratio = self.q_heads // self.kv_heads
        self.inter = int(stack.blocks[0].gate.shape[0])
        self.block_h = _next_power_of_two(self.hidden)
        self.blocks: list[FusedBlock] = []
        with torch.no_grad():
            for blk in stack.blocks:
                q_dim = int(blk.q.shape[0])
                k_dim = int(blk.k.shape[0])
                v_dim = int(blk.v.shape[0])
                inter = int(blk.gate.shape[0])
                w_qkv = torch.cat((blk.q, blk.k, blk.v), dim=0).contiguous()
                w_gu = torch.cat((blk.gate, blk.up), dim=0).contiguous()
                self.blocks.append(FusedBlock(blk, w_qkv, w_gu, q_dim, k_dim, v_dim, inter))

    def refresh(self) -> None:
        """Update fused GPU buffers in place after `switch_inplace_weights` (preserves all CUDA-graph addresses)."""
        for fb in self.blocks:
            fb.refresh()


class FusedStepRunner:
    """Fixed-address scratch buffers and lossless BF16 Triton execution for one batch size `rows`."""

    def __init__(
        self,
        rows: int,
        talker_fused: FusedStack,
        sub_fused: FusedStack,
        *,
        codec_embedding: Tensor,
        codec_head: Tensor,
        sub_emb_stack: Tensor,
        sub_emb_proj: list[Tensor] | None,
        sub_embedding: list[Tensor],
        sub_heads: list[Tensor],
        projection: tuple[Tensor, Tensor | None] | None,
        capacity: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.rows = rows
        self.talker = talker_fused
        self.sub = sub_fused
        self.codec_embedding = codec_embedding
        self.codec_head = codec_head
        self.sub_emb_stack = sub_emb_stack
        self.sub_emb_proj = sub_emb_proj
        self.sub_embedding = sub_embedding
        self.sub_heads = sub_heads
        self.projection = projection
        self.sub_steps = len(sub_heads)
        self.num_groups = self.sub_steps + 1
        self.block_g = _next_power_of_two(self.num_groups)
        self.sub_block_t = _next_power_of_two(self.num_groups + 2)

        # GPU-resident position/index cursors + immutable lookup table for zero-H2D cursor updates inside CUDA graphs
        self.pos_arange = torch.arange(capacity, device=device, dtype=torch.int32)
        self.pos_t = torch.zeros((), device=device, dtype=torch.int32)
        self.fidx_t = torch.zeros((), device=device, dtype=torch.int32)
        self.sub_pos = [torch.tensor(i, device=device, dtype=torch.int32) for i in range(self.num_groups + 2)]

        # Subtalker (code_predictor) scratch — 2-token prefill (2*B) + single-token decode (B)
        sH = sub_fused.hidden
        sNQ, sNKV, sHD, sINTER = sub_fused.q_heads, sub_fused.kv_heads, sub_fused.head_dim, sub_fused.inter
        s_qkv_dim = (sNQ + 2 * sNKV) * sHD
        self.s_h2 = torch.empty((2 * rows, sH), device=device, dtype=dtype)
        self.s_norm2 = torch.empty((2 * rows, sH), device=device, dtype=dtype)
        self.s_qkv2 = torch.empty((2 * rows, s_qkv_dim), device=device, dtype=dtype)
        self.s_q2 = torch.empty((rows, sNQ, 2, sHD), device=device, dtype=dtype)
        self.s_att2 = torch.empty((2 * rows, sNQ, sHD), device=device, dtype=dtype)
        self.s_o2 = torch.empty((2 * rows, sH), device=device, dtype=dtype)
        self.s_gu2 = torch.empty((2 * rows, 2 * sINTER), device=device, dtype=dtype)
        self.s_mlp2 = torch.empty((2 * rows, sINTER), device=device, dtype=dtype)
        self.s_down2 = torch.empty((2 * rows, sH), device=device, dtype=dtype)

        self.s_h = torch.empty((rows, sH), device=device, dtype=dtype)
        self.s_norm = torch.empty((rows, sH), device=device, dtype=dtype)
        self.s_qkv = torch.empty((rows, s_qkv_dim), device=device, dtype=dtype)
        self.s_q = torch.empty((rows, sNQ, sHD), device=device, dtype=dtype)
        self.s_att = torch.empty((rows, sNQ, sHD), device=device, dtype=dtype)
        self.s_o = torch.empty((rows, sH), device=device, dtype=dtype)
        self.s_gu = torch.empty((rows, 2 * sINTER), device=device, dtype=dtype)
        self.s_mlp = torch.empty((rows, sINTER), device=device, dtype=dtype)
        self.s_down = torch.empty((rows, sH), device=device, dtype=dtype)
        self.s_logits = torch.empty((rows, int(sub_heads[0].shape[0])), device=device, dtype=dtype)

        # Talker scratch (single-token decode, batch = rows)
        tH, tNQ, tNKV, tHD, tINTER = (
            talker_fused.hidden,
            talker_fused.q_heads,
            talker_fused.kv_heads,
            talker_fused.head_dim,
            talker_fused.inter,
        )
        t_qkv_dim = (tNQ + 2 * tNKV) * tHD
        self.t_h = torch.empty((rows, tH), device=device, dtype=dtype)
        self.t_norm = torch.empty((rows, tH), device=device, dtype=dtype)
        self.t_qkv = torch.empty((rows, t_qkv_dim), device=device, dtype=dtype)
        self.t_q = torch.empty((rows, tNQ, tHD), device=device, dtype=dtype)
        self.t_att = torch.empty((rows, tNQ, tHD), device=device, dtype=dtype)
        self.t_o = torch.empty((rows, tH), device=device, dtype=dtype)
        self.t_gu = torch.empty((rows, 2 * tINTER), device=device, dtype=dtype)
        self.t_mlp = torch.empty((rows, tINTER), device=device, dtype=dtype)
        self.t_down = torch.empty((rows, tH), device=device, dtype=dtype)
        self.t_logits = torch.empty((rows, int(codec_head.shape[0])), device=device, dtype=dtype)

    def _project_2d(self, x: Tensor) -> Tensor:
        if self.projection is None:
            return x
        return F.linear(x, self.projection[0], self.projection[1])

    def _sub_prefill_2tok(self, b: Any) -> Tensor:
        """2-token causal prefill `[past_hidden, codec_emb(tokens)]` through the 5-layer code predictor."""
        B = self.rows
        st = self.sub
        first = F.embedding(b.tokens, self.codec_embedding)  # [B, tH]
        b.frame[:, 0].copy_(b.tokens)
        p0 = self._project_2d(b.past_hidden.squeeze(1))
        p1 = self._project_2d(first)
        # Interleave per row: s_h2[2*i] = p0[i], s_h2[2*i+1] = p1[i]
        self.s_h2[0::2].copy_(p0)
        self.s_h2[1::2].copy_(p1)

        _rms_norm_kernel[(2 * B,)](
            self.s_h2,
            st.blocks[0].block.input_norm,
            self.s_norm2,
            self.s_h2.stride(0),
            self.s_norm2.stride(0),
            D=st.hidden,
            EPS=st.eps,
            BLOCK=st.block_h,
            num_warps=4,
        )
        silu_grid = (2 * B, triton.cdiv(st.inter, 512))
        for li, fb in enumerate(st.blocks):
            blk = fb.block
            kt, vt = b.sub_keys[li], b.sub_values[li]
            torch.mm(self.s_norm2, fb.w_qkv.t(), out=self.s_qkv2)
            _qkv_norm_rope_kv_write_2tok_kernel[(2 * B, st.q_heads + st.kv_heads)](
                self.s_qkv2,
                blk.q_norm,
                blk.k_norm,
                st.stack.cos,
                st.stack.sin,
                self.s_q2,
                kt,
                vt,
                self.s_qkv2.stride(0),
                self.s_q2.stride(0),
                self.s_q2.stride(1),
                self.s_q2.stride(2),
                kt.stride(0),
                kt.stride(1),
                kt.stride(2),
                st.stack.cos.stride(0),
                NQ=st.q_heads,
                NKV=st.kv_heads,
                HD=st.head_dim,
                HALF=st.head_dim // 2,
                EPS=st.eps,
                num_warps=2,
            )
            _decode_attn_2tok_causal_kernel[(B, st.q_heads)](
                self.s_q2,
                kt,
                vt,
                self.s_att2,
                self.s_q2.stride(0),
                self.s_q2.stride(1),
                self.s_q2.stride(2),
                kt.stride(0),
                kt.stride(1),
                kt.stride(2),
                self.s_att2.stride(0),
                self.s_att2.stride(1),
                SCALE=st.scaling,
                GQA_RATIO=st.gqa_ratio,
                HD=st.head_dim,
                num_warps=2,
            )
            torch.mm(self.s_att2.view(2 * B, st.q_heads * st.head_dim), blk.o.t(), out=self.s_o2)
            _add_rms_norm_kernel[(2 * B,)](
                self.s_h2,
                self.s_o2,
                blk.post_norm,
                self.s_h2,
                self.s_norm2,
                self.s_h2.stride(0),
                self.s_o2.stride(0),
                self.s_norm2.stride(0),
                D=st.hidden,
                EPS=st.eps,
                BLOCK=st.block_h,
                num_warps=4,
            )
            torch.mm(self.s_norm2, fb.w_gu.t(), out=self.s_gu2)
            _silu_mul_kernel[silu_grid](
                self.s_gu2,
                self.s_mlp2,
                self.s_gu2.stride(0),
                self.s_mlp2.stride(0),
                INTER=st.inter,
                BLOCK=512,
                num_warps=4,
            )
            torch.mm(self.s_mlp2, blk.down.t(), out=self.s_down2)
            next_norm = st.blocks[li + 1].block.input_norm if li + 1 < len(st.blocks) else st.stack.norm
            _add_rms_norm_kernel[(2 * B,)](
                self.s_h2,
                self.s_down2,
                next_norm,
                self.s_h2,
                self.s_norm2,
                self.s_h2.stride(0),
                self.s_down2.stride(0),
                self.s_norm2.stride(0),
                D=st.hidden,
                EPS=st.eps,
                BLOCK=st.block_h,
                num_warps=4,
            )
        # Token 1's final normalized hidden state (strided slice -> contiguous copy into s_norm for TN mm)
        self.s_norm.copy_(self.s_norm2[1::2])
        return self.s_norm

    def _sub_decode_step(self, b: Any, pos_ptr: Tensor) -> Tensor:
        """Single-token decode step at `pos_ptr` through the 5-layer code predictor (reads `self.s_h`)."""
        B = self.rows
        st = self.sub
        _rms_norm_kernel[(B,)](
            self.s_h,
            st.blocks[0].block.input_norm,
            self.s_norm,
            self.s_h.stride(0),
            self.s_norm.stride(0),
            D=st.hidden,
            EPS=st.eps,
            BLOCK=st.block_h,
            num_warps=4,
        )
        silu_grid = (B, triton.cdiv(st.inter, 512))
        for li, fb in enumerate(st.blocks):
            blk = fb.block
            kt, vt = b.sub_keys[li], b.sub_values[li]
            torch.mm(self.s_norm, fb.w_qkv.t(), out=self.s_qkv)
            _qkv_norm_rope_kv_write_kernel[(B, st.q_heads + st.kv_heads)](
                self.s_qkv,
                blk.q_norm,
                blk.k_norm,
                st.stack.cos,
                st.stack.sin,
                pos_ptr,
                self.s_q,
                kt,
                vt,
                self.s_qkv.stride(0),
                self.s_q.stride(0),
                self.s_q.stride(1),
                kt.stride(0),
                kt.stride(1),
                kt.stride(2),
                st.stack.cos.stride(0),
                NQ=st.q_heads,
                NKV=st.kv_heads,
                HD=st.head_dim,
                HALF=st.head_dim // 2,
                EPS=st.eps,
                num_warps=2,
            )
            _decode_attn_short_kernel[(B, st.q_heads)](
                self.s_q,
                kt,
                vt,
                pos_ptr,
                self.s_att,
                self.s_q.stride(0),
                self.s_q.stride(1),
                kt.stride(0),
                kt.stride(1),
                kt.stride(2),
                self.s_att.stride(0),
                self.s_att.stride(1),
                SCALE=st.scaling,
                GQA_RATIO=st.gqa_ratio,
                HD=st.head_dim,
                BLOCK_T=self.sub_block_t,
                num_warps=2,
            )
            torch.mm(self.s_att.view(B, st.q_heads * st.head_dim), blk.o.t(), out=self.s_o)
            _add_rms_norm_kernel[(B,)](
                self.s_h,
                self.s_o,
                blk.post_norm,
                self.s_h,
                self.s_norm,
                self.s_h.stride(0),
                self.s_o.stride(0),
                self.s_norm.stride(0),
                D=st.hidden,
                EPS=st.eps,
                BLOCK=st.block_h,
                num_warps=4,
            )
            torch.mm(self.s_norm, fb.w_gu.t(), out=self.s_gu)
            _silu_mul_kernel[silu_grid](
                self.s_gu,
                self.s_mlp,
                self.s_gu.stride(0),
                self.s_mlp.stride(0),
                INTER=st.inter,
                BLOCK=512,
                num_warps=4,
            )
            torch.mm(self.s_mlp, blk.down.t(), out=self.s_down)
            next_norm = st.blocks[li + 1].block.input_norm if li + 1 < len(st.blocks) else st.stack.norm
            _add_rms_norm_kernel[(B,)](
                self.s_h,
                self.s_down,
                next_norm,
                self.s_h,
                self.s_norm,
                self.s_h.stride(0),
                self.s_down.stride(0),
                self.s_norm.stride(0),
                D=st.hidden,
                EPS=st.eps,
                BLOCK=st.block_h,
                num_warps=4,
            )
        return self.s_norm

    @staticmethod
    def _topk_sample_sub(logits_bf16: Tensor, noise_row: Tensor, inv_flag: Tensor, temp: float, top_k: int) -> Tensor:
        """Exact top-k temperature sampling reading the caller's pre-drawn `noise_row` + full-vocab NaN/Inf guard."""
        sc = logits_bf16.to(torch.float32)
        inv_flag.logical_or_(~torch.isfinite(sc.sum()))
        k = min(top_k, sc.size(-1))
        vals, idx = torch.topk(sc, k, dim=-1)
        probs = F.softmax(vals / temp, dim=-1)
        inv_flag.logical_or_(~torch.isfinite(probs.sum()))
        n_k = noise_row.gather(1, idx)
        best = (probs / n_k).argmax(dim=-1, keepdim=True)
        return idx.gather(1, best).squeeze(1)

    def predict_frame(self, b: Any, sampling: Any) -> None:
        """Run the full 15-step code predictor and write `b.frame` and `b.embeds`."""
        h_last = self._sub_prefill_2tok(b)
        torch.mm(h_last, self.sub_heads[0].t(), out=self.s_logits)
        for step in range(self.sub_steps):
            drawn = self._topk_sample_sub(
                self.s_logits, b.sub_noise[step], b.invalid, sampling.sub_temperature, sampling.sub_top_k
            )
            b.frame[:, step + 1].copy_(drawn)
            if step + 1 < self.sub_steps:
                if self.sub_emb_proj is not None:
                    self.s_h.copy_(F.embedding(drawn, self.sub_emb_proj[step]))
                else:
                    self.s_h.copy_(F.embedding(drawn, self.sub_embedding[step]))
                h_last = self._sub_decode_step(b, self.sub_pos[step + 2])
                torch.mm(h_last, self.sub_heads[step + 1].t(), out=self.s_logits)

        tH = self.talker.hidden
        txt_2d = b.text.squeeze(1)
        emb_2d = b.embeds.squeeze(1)
        _embed_sum_add_text_kernel[(self.rows, triton.cdiv(tH, 512))](
            b.frame,
            self.codec_embedding,
            self.sub_emb_stack,
            txt_2d,
            emb_2d,
            b.frame.stride(0),
            self.codec_embedding.stride(0),
            self.sub_emb_stack.stride(0),
            self.sub_emb_stack.stride(1),
            txt_2d.stride(0),
            emb_2d.stride(0),
            SUB_STEPS=self.sub_steps,
            H=tH,
            BLOCK=512,
            num_warps=4,
        )

    def _talker_forward(self, b: Any, pos_ptr: Tensor, h_in_2d: Tensor) -> Tensor:
        """Run all 28 talker layers at GPU `pos_ptr` reading `h_in_2d`, returning normalized logits `[B, vocab]`."""
        B = self.rows
        st = self.talker
        self.t_h.copy_(h_in_2d)
        _rms_norm_kernel[(B,)](
            self.t_h,
            st.blocks[0].block.input_norm,
            self.t_norm,
            self.t_h.stride(0),
            self.t_norm.stride(0),
            D=st.hidden,
            EPS=st.eps,
            BLOCK=st.block_h,
            num_warps=4,
        )
        silu_grid = (B, triton.cdiv(st.inter, 512))
        for li, fb in enumerate(st.blocks):
            blk = fb.block
            kt, vt = b.keys[li], b.values[li]
            torch.mm(self.t_norm, fb.w_qkv.t(), out=self.t_qkv)
            _qkv_norm_rope_kv_write_kernel[(B, st.q_heads + st.kv_heads)](
                self.t_qkv,
                blk.q_norm,
                blk.k_norm,
                st.stack.cos,
                st.stack.sin,
                pos_ptr,
                self.t_q,
                kt,
                vt,
                self.t_qkv.stride(0),
                self.t_q.stride(0),
                self.t_q.stride(1),
                kt.stride(0),
                kt.stride(1),
                kt.stride(2),
                st.stack.cos.stride(0),
                NQ=st.q_heads,
                NKV=st.kv_heads,
                HD=st.head_dim,
                HALF=st.head_dim // 2,
                EPS=st.eps,
                num_warps=2,
            )
            _decode_attn_kernel[(B, st.q_heads)](
                self.t_q,
                kt,
                vt,
                pos_ptr,
                self.t_att,
                self.t_q.stride(0),
                self.t_q.stride(1),
                kt.stride(0),
                kt.stride(1),
                kt.stride(2),
                self.t_att.stride(0),
                self.t_att.stride(1),
                SCALE=st.scaling,
                GQA_RATIO=st.gqa_ratio,
                HD=st.head_dim,
                BLOCK_T=64,
                num_warps=2,
            )
            torch.mm(self.t_att.view(B, st.q_heads * st.head_dim), blk.o.t(), out=self.t_o)
            _add_rms_norm_kernel[(B,)](
                self.t_h,
                self.t_o,
                blk.post_norm,
                self.t_h,
                self.t_norm,
                self.t_h.stride(0),
                self.t_o.stride(0),
                self.t_norm.stride(0),
                D=st.hidden,
                EPS=st.eps,
                BLOCK=st.block_h,
                num_warps=4,
            )
            torch.mm(self.t_norm, fb.w_gu.t(), out=self.t_gu)
            _silu_mul_kernel[silu_grid](
                self.t_gu,
                self.t_mlp,
                self.t_gu.stride(0),
                self.t_mlp.stride(0),
                INTER=st.inter,
                BLOCK=512,
                num_warps=4,
            )
            torch.mm(self.t_mlp, blk.down.t(), out=self.t_down)
            next_norm = st.blocks[li + 1].block.input_norm if li + 1 < len(st.blocks) else st.stack.norm
            _add_rms_norm_kernel[(B,)](
                self.t_h,
                self.t_down,
                next_norm,
                self.t_h,
                self.t_norm,
                self.t_h.stride(0),
                self.t_down.stride(0),
                self.t_norm.stride(0),
                D=st.hidden,
                EPS=st.eps,
                BLOCK=st.block_h,
                num_warps=4,
            )
        b.past_hidden.copy_(self.t_norm.unsqueeze(1))
        torch.mm(self.t_norm, self.codec_head.t(), out=self.t_logits)
        return self.t_logits

    @staticmethod
    def _sample_talker(b: Any, logits_bf16: Tensor, sampling: Any, *, hetero: bool, top_k: int | None = None) -> None:
        """CUDA-graph-safe top-k / top-p talker draw (sorts only `k`, checks full-vocab NaN/Inf)."""
        raw = logits_bf16.to(torch.float32)
        b.invalid.logical_or_(~torch.isfinite(raw.masked_fill(b.banned, 0.0).sum()))
        penalty: float | Tensor = b.row_rep_penalties if hetero else sampling.repetition_penalty
        sc = torch.where(b.seen, torch.where(raw < 0, raw * penalty, raw / penalty), raw)
        sc = sc.masked_fill(b.banned, -float("inf"))
        k = min(sampling.top_k if top_k is None else top_k, sc.size(-1))
        if hetero:
            scaled = sc / b.row_temps
            vals, idx = torch.topk(scaled, k, dim=-1)
            ordered, order = torch.sort(vals, dim=-1, descending=False, stable=True)
            cum = ordered.softmax(dim=-1).cumsum(dim=-1)
            remove = (cum <= (1.0 - b.row_top_ps)) & (b.row_top_ps < 1.0)
            remove[..., -1:] = False
            rem_k = remove.scatter(-1, order, remove)
            probs_k = F.softmax(vals.masked_fill(rem_k, -float("inf")), dim=-1)
        else:
            scaled = sc / sampling.temperature
            vals, idx = torch.topk(scaled, k, dim=-1)
            probs_k = F.softmax(vals, dim=-1)
        b.invalid.logical_or_(~torch.isfinite(probs_k.sum()))
        n_k = b.noise.gather(1, idx)
        best = (probs_k / n_k).argmax(dim=-1, keepdim=True)
        drawn = idx.gather(1, best).squeeze(1)
        drawn = torch.where(b.unfinished, drawn, sampling.eos)
        b.tokens.copy_(drawn)
        b.seen.scatter_(1, drawn.unsqueeze(1), True)
        b.unfinished.logical_and_(drawn != sampling.eos)

    def talker_step(self, b: Any, sampling: Any, *, hetero: bool, top_k: int | None = None) -> None:
        """Single talker step at GPU `self.pos_t` reading `b.embeds`."""
        logits = self._talker_forward(b, self.pos_t, b.embeds.squeeze(1))
        self._sample_talker(b, logits, sampling, hetero=hetero, top_k=top_k)

    def full_frame_step(self, b: Any, sampling: Any, *, hetero: bool) -> None:
        """Combined 1-graph frame: code predictor (15 steps) -> write `b.codes[:, fidx_t]` -> talker (28L) -> sample."""
        self.predict_frame(b, sampling)
        _write_codes_slot_kernel[(self.rows,)](
            b.frame,
            b.codes,
            self.fidx_t,
            b.frame.stride(0),
            b.codes.stride(0),
            b.codes.stride(1),
            G=self.num_groups,
            BLOCK_G=self.block_g,
            num_warps=1,
        )
        logits = self._talker_forward(b, self.pos_t, b.embeds.squeeze(1))
        self._sample_talker(b, logits, sampling, hetero=hetero, top_k=None)
