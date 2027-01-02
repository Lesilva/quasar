# SPDX-License-Identifier: Apache-2.0
"""SM120 Prefill FP8 Quantization & Activation/Gated-Norm Fusion Kernels (Quasar v0.31.0 Wave 1C).

Eliminates three major prefill dense-FP8 bottlenecks on RTX PRO 6000 (SM120):

1. ``per_token_fp8_quant_1pass``:
   Single-pass register-resident dynamic per-token FP8 E4M3 quantization.
   Replaces upstream ``sglang_per_token_quant_fp8`` (whose ``dynamicSmemSz >= 48``
   bytes-vs-KB bug disables shared memory and forces 2-pass HBM reads on 100% of
   prefill quantizations). Uses exact 1-tile (pow2 ``K``) or 2-tile (non-pow2 ``K``
   such as ``640 = 512+128``, ``2560 = 2048+512``, ``3072 = 2048+1024``,
   ``6144 = 4096+2048``) unmasked register-resident layouts up to ``K <= 8192``
   with a streaming 2-pass fallback for ``K > 8192``.

2. ``fused_silu_mul_per_token_fp8_quant``:
   Fuses ``SiluAndMul`` (``silu(x[:, :I]) * x[:, I:]``) with single-pass
   per-token FP8 quantization in registers — eliminating the BF16 ``[M, I]``
   round-trip to HBM before shared-expert ``down_proj`` (48L ``I=640`` on
   Qwen3.8 Flash-Next; 40L ``I=512`` on Qwen4-35B).

3. ``fused_rms_norm_gated_per_token_fp8_quant``:
   Fuses GDN group-wise ``RMSNormGated`` with single-pass per-token FP8
   quantization across all ``G = K // group_size`` heads/groups in one CTA per
   token — eliminating the BF16 ``[M, K]`` + FP32 ``rstd`` HBM round-trips
   before ``out_proj`` (36L ``K=6144 = 48x128`` on Qwen3.8 Flash-Next; 30L
   ``K=4096 = 32x128`` on Qwen4-35B).
   Supports:
   - Both ``norm_before_gate=True`` (verified upstream ``qwen3_5.py:494`` and
     ``RMSNormGated`` default) and ``norm_before_gate=False``.
   - Both ``activation="swish"``/``"silu"`` (Qwen3.5 / Qwen4-35B) and
     ``activation="sigmoid"`` (Qwen3.8 Flash-Next).
   - Both per-group shared weights ``weight.shape == (group_size,)`` (verified
     ``Qwen3_5GatedDeltaNet.norm.weight``) and full weights ``(K,)``.
   - Both contiguous and strided ``z`` (matching ``use_strided_prefill_z=True``
     from ``qwen3_5_gdn_prefill_projection_views``, where ``z`` is a
     ``(M, G, D)`` view into ``mixed_qkvz`` with ``stride(0) == N_qkvz``).

All three entrypoints are CUDA-Graph-safe (no host-device syncs, no data-
dependent control flow, optional preallocated ``out_q`` / ``out_s`` buffers).
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import triton
import triton.language as tl

from quasar.kernels._pdl import _HAS_GDC, PDL, pdl_trigger, pdl_wait

_FP8_E4M3_MAX: float = 448.0
_DEFAULT_SCALE_EPS: float = 1e-12
_ONE_PASS_MAX_K: int = 8192


def prefill_fp8_v2_enabled() -> bool:
    """1-flag killswitch for Quasar v0.36.0 SM120 prefill FP8 V2 polish (default ON)."""
    return os.environ.get("QUASAR_PREFILL_FP8_V2", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _resolve_pdl(use_pdl: Optional[bool] = None) -> bool:
    if not _HAS_GDC:
        return False
    if use_pdl is not None:
        return bool(use_pdl)
    raw = os.environ.get("SGLANG_TRITON_PDL", os.environ.get("QUASAR_TRITON_PDL", ""))
    if raw:
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(PDL)


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _highest_pow2_lt(n: int) -> int:
    """Largest power of 2 strictly less than ``n`` (requires ``n > 1``)."""
    return 1 << (n.bit_length() - 1)


def _pdl_launch_kwargs(use_pdl: bool) -> dict:
    return {"launch_pdl": True} if use_pdl else {}


# =============================================================================
# 1. Single-pass register-resident per-token FP8 quantization
# =============================================================================


@triton.jit
def _per_token_fp8_quant_1pass_1tile_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    K: tl.constexpr,
    stride_xm,
    stride_qm,
    scale_eps,
    BLOCK_K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    EVICT_OUT: tl.constexpr = False,
):
    m = tl.program_id(0)
    if m >= M:
        return
    row_x = m.to(tl.int64) * stride_xm
    row_q = m.to(tl.int64) * stride_qm
    offs = tl.arange(0, BLOCK_K)
    pdl_wait(USE_PDL)
    if HAS_MASK:
        mask = offs < K
        v = tl.load(x_ptr + row_x + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    else:
        v = tl.load(x_ptr + row_x + offs, eviction_policy="evict_first").to(tl.float32)
    amax = tl.max(tl.abs(v), axis=0)
    scale = tl.maximum(amax / 448.0, scale_eps)
    inv_s = 1.0 / scale
    q = tl.clamp(v * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    pdl_trigger(USE_PDL)
    tl.store(s_ptr + m, scale)
    if EVICT_OUT:
        if HAS_MASK:
            tl.store(q_ptr + row_q + offs, q, mask=mask, eviction_policy="evict_last")
        else:
            tl.store(q_ptr + row_q + offs, q, eviction_policy="evict_last")
    else:
        if HAS_MASK:
            tl.store(q_ptr + row_q + offs, q, mask=mask)
        else:
            tl.store(q_ptr + row_q + offs, q)


@triton.jit
def _per_token_fp8_quant_1pass_2tile_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    K: tl.constexpr,
    stride_xm,
    stride_qm,
    scale_eps,
    T0: tl.constexpr,
    T1: tl.constexpr,
    HAS_MASK1: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    EVICT_OUT: tl.constexpr = False,
):
    """Exact 2-tile register-resident 1-pass quant for non-pow2 K <= 8192.

    For K = T0 + T1 (e.g. 640=512+128, 2560=2048+512, 3072=2048+1024,
    6144=4096+2048), HAS_MASK1 is False: zero predication masks and zero
    wasted registers compared to padding to next_power_of_2(K).
    """
    m = tl.program_id(0)
    if m >= M:
        return
    row_x = m.to(tl.int64) * stride_xm
    row_q = m.to(tl.int64) * stride_qm
    offs0 = tl.arange(0, T0)
    offs1 = T0 + tl.arange(0, T1)
    pdl_wait(USE_PDL)

    v0 = tl.load(x_ptr + row_x + offs0, eviction_policy="evict_first").to(tl.float32)
    amax0 = tl.max(tl.abs(v0), axis=0)

    if HAS_MASK1:
        mask1 = offs1 < K
        v1 = tl.load(x_ptr + row_x + offs1, mask=mask1, other=0.0, eviction_policy="evict_first").to(tl.float32)
    else:
        v1 = tl.load(x_ptr + row_x + offs1, eviction_policy="evict_first").to(tl.float32)
    amax1 = tl.max(tl.abs(v1), axis=0)

    amax = tl.maximum(amax0, amax1)
    scale = tl.maximum(amax / 448.0, scale_eps)
    inv_s = 1.0 / scale
    q0 = tl.clamp(v0 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    q1 = tl.clamp(v1 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    pdl_trigger(USE_PDL)
    tl.store(s_ptr + m, scale)
    if EVICT_OUT:
        tl.store(q_ptr + row_q + offs0, q0, eviction_policy="evict_last")
        if HAS_MASK1:
            tl.store(q_ptr + row_q + offs1, q1, mask=mask1, eviction_policy="evict_last")
        else:
            tl.store(q_ptr + row_q + offs1, q1, eviction_policy="evict_last")
    else:
        tl.store(q_ptr + row_q + offs0, q0)
        if HAS_MASK1:
            tl.store(q_ptr + row_q + offs1, q1, mask=mask1)
        else:
            tl.store(q_ptr + row_q + offs1, q1)


@triton.jit
def _per_token_fp8_quant_streaming_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    K,
    stride_xm,
    stride_qm,
    scale_eps,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Streaming 2-pass fallback for very wide hidden dims (K > 8192)."""
    m = tl.program_id(0)
    if m >= M:
        return
    pdl_wait(USE_PDL)
    row_x = m.to(tl.int64) * stride_xm
    row_q = m.to(tl.int64) * stride_qm
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        v = tl.load(x_ptr + row_x + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    scale = tl.maximum(amax / 448.0, scale_eps)
    inv_s = 1.0 / scale
    tl.store(s_ptr + m, scale)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        mask = offs < K
        v = tl.load(x_ptr + row_x + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(v * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + row_q + offs, q, mask=mask)
    pdl_trigger(USE_PDL)


def _quant_1pass_warps(K: int, M: int, v2: bool) -> int:
    if K <= 128 or _is_pow2(K):
        bk = max(16, triton.next_power_of_2(K))
        if v2:
            return (
                (4 if M <= 1024 else 2)
                if bk <= 1024
                else (8 if (bk >= 4096 or (bk >= 2048 and M <= 1024)) else 4)
            )
        return 2 if bk <= 1024 else (4 if bk <= 3072 else 8)
    if v2:
        return (
            (4 if M <= 1024 else 2)
            if K <= 1024
            else (8 if (K > 3072 or (K >= 2560 and M <= 1024)) else 4)
        )
    return 2 if K <= 1024 else (4 if K <= 3072 else 8)


def _silu_mul_fp8_warps(I: int, M: int, v2: bool) -> int:
    if I <= 128 or _is_pow2(I):
        bi = max(16, triton.next_power_of_2(I))
        if v2:
            return (4 if M <= 1024 else 2) if bi <= 1024 else (4 if bi <= 2048 else 8)
        return 2 if bi <= 1024 else (4 if bi <= 2048 else 8)
    if v2:
        return (4 if M <= 1024 else 2) if I <= 1024 else (4 if I <= 2048 else 8)
    return 2 if I <= 1024 else (4 if I <= 2048 else 8)


def _rms_norm_gated_warps(padded: int, M: int, v2: bool) -> int:
    if v2:
        warps = (
            (4 if M <= 1024 else 2)
            if padded <= 1024
            else (8 if (padded > 2048 or (padded == 2048 and M <= 1024)) else 4)
        )
        if padded > 6144:
            warps = 16
        return warps
    return 2 if padded <= 1024 else (4 if padded <= 3072 else (8 if padded <= 6144 else 16))


def _launch_per_token_fp8_quant_1pass(
    x: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    *,
    scale_eps: float,
    eff_pdl: bool,
    pdl_kw: dict,
    v2: bool,
    warps_override: Optional[int] = None,
) -> None:
    M, K = x.shape
    if K <= _ONE_PASS_MAX_K:
        warps = (
            int(warps_override)
            if warps_override is not None
            else _quant_1pass_warps(K, M, v2)
        )
        if K <= 128 or _is_pow2(K):
            bk = max(16, triton.next_power_of_2(K))
            _per_token_fp8_quant_1pass_1tile_kernel[(M,)](
                x,
                q,
                s,
                M,
                K,
                x.stride(0),
                q.stride(0),
                float(scale_eps),
                BLOCK_K=bk,
                HAS_MASK=(bk != K),
                USE_PDL=eff_pdl,
                EVICT_OUT=v2,
                num_warps=warps,
                **pdl_kw,
            )
        else:
            t0 = _highest_pow2_lt(K)
            rem = K - t0
            t1 = triton.next_power_of_2(rem)
            _per_token_fp8_quant_1pass_2tile_kernel[(M,)](
                x,
                q,
                s,
                M,
                K,
                x.stride(0),
                q.stride(0),
                float(scale_eps),
                T0=t0,
                T1=t1,
                HAS_MASK1=(t1 != rem),
                USE_PDL=eff_pdl,
                EVICT_OUT=v2,
                num_warps=warps,
                **pdl_kw,
            )
    else:
        _per_token_fp8_quant_streaming_kernel[(M,)](
            x,
            q,
            s,
            M,
            K,
            x.stride(0),
            q.stride(0),
            float(scale_eps),
            BLOCK_K=2048,
            USE_PDL=eff_pdl,
            num_warps=8,
            **pdl_kw,
        )


def per_token_fp8_quant_1pass(
    x: torch.Tensor,
    *,
    out_q: Optional[torch.Tensor] = None,
    out_s: Optional[torch.Tensor] = None,
    scale_eps: float = _DEFAULT_SCALE_EPS,
    use_pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass register-resident dynamic per-token FP8 E4M3 quantization.

    Args:
        x: 2D CUDA tensor ``[M, K]`` (BF16/FP16/FP32). Arbitrary ``stride(0)`` is
            supported with zero copy when ``x.stride(1) == 1``.
        out_q: Optional preallocated ``[M, K]`` ``torch.float8_e4m3fn`` buffer.
        out_s: Optional preallocated ``[M, 1]`` ``torch.float32`` scale buffer.
        scale_eps: Minimum scale floor (default ``1e-12``; bit-identical to
            ``amax / 448.0`` for all rows with ``amax >= 4.48e-10``, and
            NaN-safe for all-zero rows).

    Returns:
        ``(q_fp8, scale)`` with shapes ``([M, K], [M, 1])``.
    """
    if x.ndim != 2:
        raise ValueError(f"per_token_fp8_quant_1pass expects 2D tensor, got {x.shape}")
    if x.stride(1) != 1:
        x = x.contiguous()
    M, K = x.shape

    if out_q is None:
        q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    else:
        if out_q.shape != (M, K) or out_q.dtype != torch.float8_e4m3fn or out_q.stride(1) != 1:
            raise ValueError(f"Invalid out_q: shape={out_q.shape}, dtype={out_q.dtype}, stride={out_q.stride()}")
        q = out_q

    if out_s is None:
        s = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    else:
        if out_s.numel() != M or out_s.dtype != torch.float32 or not out_s.is_contiguous():
            raise ValueError(f"Invalid out_s: shape={out_s.shape}, dtype={out_s.dtype}")
        s = out_s

    if M == 0 or K == 0:
        return q, s

    eff_pdl = _resolve_pdl(use_pdl)
    pdl_kw = _pdl_launch_kwargs(eff_pdl)
    v2 = prefill_fp8_v2_enabled()
    _launch_per_token_fp8_quant_1pass(
        x, q, s, scale_eps=scale_eps, eff_pdl=eff_pdl, pdl_kw=pdl_kw, v2=v2
    )
    return q, s


# =============================================================================
# 2. Fused SiluAndMul -> Single-pass Per-Token FP8 Quantization
# =============================================================================


@triton.jit
def _fused_silu_mul_fp8_1tile_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    I: tl.constexpr,
    stride_xm,
    stride_qm,
    scale_eps,
    BLOCK_I: tl.constexpr,
    HAS_MASK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    V2: tl.constexpr = False,
):
    """Fused silu(x[:, :I]) * x[:, I:] -> per-token FP8 E4M3 (1-tile, 1-pass)."""
    m = tl.program_id(0)
    if m >= M:
        return
    if V2:
        row_x = m.to(tl.int64) * stride_xm
        row_q = m.to(tl.int64) * stride_qm
        offs = tl.arange(0, BLOCK_I)
        pdl_wait(USE_PDL)
        if HAS_MASK:
            mask = offs < I
            gate = tl.load(x_ptr + row_x + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            up = tl.load(x_ptr + row_x + I + offs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            y = tl.where(mask, (gate * tl.sigmoid(gate)) * up, 0.0)
        else:
            gate = tl.load(x_ptr + row_x + offs, eviction_policy="evict_first").to(tl.float32)
            up = tl.load(x_ptr + row_x + I + offs, eviction_policy="evict_first").to(tl.float32)
            y = (gate * tl.sigmoid(gate)) * up
        amax = tl.max(tl.abs(y), axis=0)
        scale = tl.maximum(amax / 448.0, scale_eps)
        inv_s = 1.0 / scale
        q = tl.clamp(y * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        pdl_trigger(USE_PDL)
        tl.store(s_ptr + m, scale)
        if HAS_MASK:
            tl.store(q_ptr + row_q + offs, q, mask=mask, eviction_policy="evict_last")
        else:
            tl.store(q_ptr + row_q + offs, q, eviction_policy="evict_last")
    else:
        pdl_wait(USE_PDL)
        row_x = m.to(tl.int64) * stride_xm
        row_q = m.to(tl.int64) * stride_qm
        offs = tl.arange(0, BLOCK_I)
        if HAS_MASK:
            mask = offs < I
            gate = tl.load(x_ptr + row_x + offs, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(x_ptr + row_x + I + offs, mask=mask, other=0.0).to(tl.float32)
            y = tl.where(mask, (gate * tl.sigmoid(gate)) * up, 0.0)
        else:
            gate = tl.load(x_ptr + row_x + offs).to(tl.float32)
            up = tl.load(x_ptr + row_x + I + offs).to(tl.float32)
            y = (gate * tl.sigmoid(gate)) * up
        amax = tl.max(tl.abs(y), axis=0)
        scale = tl.maximum(amax / 448.0, scale_eps)
        inv_s = 1.0 / scale
        tl.store(s_ptr + m, scale)
        q = tl.clamp(y * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        if HAS_MASK:
            tl.store(q_ptr + row_q + offs, q, mask=mask)
        else:
            tl.store(q_ptr + row_q + offs, q)
        pdl_trigger(USE_PDL)


@triton.jit
def _fused_silu_mul_fp8_2tile_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    I: tl.constexpr,
    stride_xm,
    stride_qm,
    scale_eps,
    T0: tl.constexpr,
    T1: tl.constexpr,
    HAS_MASK1: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    EVICT_OUT: tl.constexpr = False,
):
    """Fused silu(x[:, :I]) * x[:, I:] -> per-token FP8 E4M3 (exact 2-tile, 1-pass).

    Handles non-pow2 I <= 8192 (e.g. I=640=512+128 on Qwen3.8 Flash-Next,
    I=768=512+256, I=1536=1024+512) with zero masking and minimal peak
    registers (gate0/up0 die before gate1/up1 are loaded).
    """
    m = tl.program_id(0)
    if m >= M:
        return
    row_x = m.to(tl.int64) * stride_xm
    row_q = m.to(tl.int64) * stride_qm
    offs0 = tl.arange(0, T0)
    offs1 = T0 + tl.arange(0, T1)
    pdl_wait(USE_PDL)

    gate0 = tl.load(x_ptr + row_x + offs0, eviction_policy="evict_first").to(tl.float32)
    up0 = tl.load(x_ptr + row_x + I + offs0, eviction_policy="evict_first").to(tl.float32)
    y0 = (gate0 * tl.sigmoid(gate0)) * up0
    amax0 = tl.max(tl.abs(y0), axis=0)

    if HAS_MASK1:
        mask1 = offs1 < I
        gate1 = tl.load(x_ptr + row_x + offs1, mask=mask1, other=0.0, eviction_policy="evict_first").to(tl.float32)
        up1 = tl.load(x_ptr + row_x + I + offs1, mask=mask1, other=0.0, eviction_policy="evict_first").to(tl.float32)
        y1 = tl.where(mask1, (gate1 * tl.sigmoid(gate1)) * up1, 0.0)
    else:
        gate1 = tl.load(x_ptr + row_x + offs1, eviction_policy="evict_first").to(tl.float32)
        up1 = tl.load(x_ptr + row_x + I + offs1, eviction_policy="evict_first").to(tl.float32)
        y1 = (gate1 * tl.sigmoid(gate1)) * up1
    amax1 = tl.max(tl.abs(y1), axis=0)

    amax = tl.maximum(amax0, amax1)
    scale = tl.maximum(amax / 448.0, scale_eps)
    inv_s = 1.0 / scale
    q0 = tl.clamp(y0 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    q1 = tl.clamp(y1 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    pdl_trigger(USE_PDL)
    tl.store(s_ptr + m, scale)
    if EVICT_OUT:
        tl.store(q_ptr + row_q + offs0, q0, eviction_policy="evict_last")
        if HAS_MASK1:
            tl.store(q_ptr + row_q + offs1, q1, mask=mask1, eviction_policy="evict_last")
        else:
            tl.store(q_ptr + row_q + offs1, q1, eviction_policy="evict_last")
    else:
        tl.store(q_ptr + row_q + offs0, q0)
        if HAS_MASK1:
            tl.store(q_ptr + row_q + offs1, q1, mask=mask1)
        else:
            tl.store(q_ptr + row_q + offs1, q1)


@triton.jit
def _fused_silu_mul_fp8_streaming_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    M,
    I,
    stride_xm,
    stride_qm,
    scale_eps,
    BLOCK_I: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Streaming 2-pass fallback for very wide intermediates (I > 8192)."""
    m = tl.program_id(0)
    if m >= M:
        return
    pdl_wait(USE_PDL)
    row_x = m.to(tl.int64) * stride_xm
    row_q = m.to(tl.int64) * stride_qm
    amax = 0.0
    for i0 in range(0, I, BLOCK_I):
        offs = i0 + tl.arange(0, BLOCK_I)
        mask = offs < I
        gate = tl.load(x_ptr + row_x + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(x_ptr + row_x + I + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.where(mask, (gate * tl.sigmoid(gate)) * up, 0.0)
        amax = tl.maximum(amax, tl.max(tl.abs(y), axis=0))
    scale = tl.maximum(amax / 448.0, scale_eps)
    inv_s = 1.0 / scale
    tl.store(s_ptr + m, scale)
    for i0 in range(0, I, BLOCK_I):
        offs = i0 + tl.arange(0, BLOCK_I)
        mask = offs < I
        gate = tl.load(x_ptr + row_x + offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(x_ptr + row_x + I + offs, mask=mask, other=0.0).to(tl.float32)
        y = (gate * tl.sigmoid(gate)) * up
        q = tl.clamp(y * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + row_q + offs, q, mask=mask)
    pdl_trigger(USE_PDL)


def _launch_fused_silu_mul_fp8(
    x: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    *,
    scale_eps: float,
    eff_pdl: bool,
    pdl_kw: dict,
    v2: bool,
    warps_override: Optional[int] = None,
) -> None:
    M = x.shape[0]
    I = x.shape[1] // 2
    if I <= _ONE_PASS_MAX_K:
        warps = (
            int(warps_override)
            if warps_override is not None
            else _silu_mul_fp8_warps(I, M, v2)
        )
        if I <= 128 or _is_pow2(I):
            bi = max(16, triton.next_power_of_2(I))
            _fused_silu_mul_fp8_1tile_kernel[(M,)](
                x,
                q,
                s,
                M,
                I,
                x.stride(0),
                q.stride(0),
                float(scale_eps),
                BLOCK_I=bi,
                HAS_MASK=(bi != I),
                USE_PDL=eff_pdl,
                V2=v2,
                num_warps=warps,
                **pdl_kw,
            )
        else:
            t0 = _highest_pow2_lt(I)
            rem = I - t0
            t1 = triton.next_power_of_2(rem)
            _fused_silu_mul_fp8_2tile_kernel[(M,)](
                x,
                q,
                s,
                M,
                I,
                x.stride(0),
                q.stride(0),
                float(scale_eps),
                T0=t0,
                T1=t1,
                HAS_MASK1=(t1 != rem),
                USE_PDL=eff_pdl,
                EVICT_OUT=v2,
                num_warps=warps,
                **pdl_kw,
            )
    else:
        _fused_silu_mul_fp8_streaming_kernel[(M,)](
            x,
            q,
            s,
            M,
            I,
            x.stride(0),
            q.stride(0),
            float(scale_eps),
            BLOCK_I=2048,
            USE_PDL=eff_pdl,
            num_warps=8,
            **pdl_kw,
        )


def fused_silu_mul_per_token_fp8_quant(
    x: torch.Tensor,
    *,
    out_q: Optional[torch.Tensor] = None,
    out_s: Optional[torch.Tensor] = None,
    scale_eps: float = _DEFAULT_SCALE_EPS,
    use_pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``SiluAndMul`` + 1-pass dynamic per-token FP8 E4M3 quantization.

    Computes ``y = silu(x[:, :I]) * x[:, I:]`` in FP32 and quantizes each row
    to ``(q_fp8 [M, I], scale [M, 1])`` in registers with zero intermediate HBM
    traffic.

    Args:
        x: 2D CUDA tensor ``[M, 2 * I]`` (BF16/FP16/FP32).
        out_q: Optional preallocated ``[M, I]`` ``torch.float8_e4m3fn`` buffer.
        out_s: Optional preallocated ``[M, 1]`` ``torch.float32`` scale buffer.
        scale_eps: Minimum scale floor (default ``1e-12``).

    Returns:
        ``(q_fp8, scale)`` ready for ``Fp8LinearMethod.apply(..., (q_fp8, scale, x.dtype))``.
    """
    if x.ndim != 2 or (x.shape[1] % 2 != 0):
        raise ValueError(
            f"fused_silu_mul_per_token_fp8_quant expects 2D [M, 2*I], got {x.shape}"
        )
    if x.stride(1) != 1:
        x = x.contiguous()
    M = x.shape[0]
    I = x.shape[1] // 2

    if out_q is None:
        q = torch.empty((M, I), dtype=torch.float8_e4m3fn, device=x.device)
    else:
        if out_q.shape != (M, I) or out_q.dtype != torch.float8_e4m3fn or out_q.stride(1) != 1:
            raise ValueError(f"Invalid out_q: shape={out_q.shape}, dtype={out_q.dtype}, stride={out_q.stride()}")
        q = out_q

    if out_s is None:
        s = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    else:
        if out_s.numel() != M or out_s.dtype != torch.float32 or not out_s.is_contiguous():
            raise ValueError(f"Invalid out_s: shape={out_s.shape}, dtype={out_s.dtype}")
        s = out_s

    if M == 0 or I == 0:
        return q, s

    eff_pdl = _resolve_pdl(use_pdl)
    pdl_kw = _pdl_launch_kwargs(eff_pdl)
    v2 = prefill_fp8_v2_enabled()
    _launch_fused_silu_mul_fp8(
        x, q, s, scale_eps=scale_eps, eff_pdl=eff_pdl, pdl_kw=pdl_kw, v2=v2
    )
    return q, s


# =============================================================================
# 3. Fused Group-wise RMSNormGated -> Single-pass Per-Token FP8 Quantization
# =============================================================================


@triton.jit
def _fused_rms_norm_gated_fp8_1tile_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    q_ptr,
    s_ptr,
    M,
    G: tl.constexpr,
    D: tl.constexpr,
    stride_xm,
    stride_xg,
    stride_zm,
    stride_zg,
    stride_qm,
    eps,
    scale_eps,
    BLOCK_G: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_G_MASK: tl.constexpr,
    HAS_D_MASK: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_SIGMOID: tl.constexpr,
    WEIGHT_SHARED: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    V2: tl.constexpr = False,
):
    """1-tile register-resident group-wise RMSNormGated -> per-token FP8 quant.

    One CTA owns one token ``m`` across all ``G`` groups of size ``D``
    (e.g. Qwen4-35B ``K=4096 = 32x128`` with ``BLOCK_G=32, BLOCK_D=128`` and
    zero masks). Computes group RMSNorm + gate in FP32, reduces rowwise amax
    across all ``G * D`` elements in registers, and stores ``(q_fp8, scale)``
    with zero HBM round-trip.
    """
    m = tl.program_id(0)
    if m >= M:
        return

    m64 = m.to(tl.int64)
    base_x = m64 * stride_xm
    base_z = m64 * stride_zm
    base_q = m64 * stride_qm

    g_offs = tl.arange(0, BLOCK_G)
    d_offs = tl.arange(0, BLOCK_D)
    x_ptrs = x_ptr + base_x + g_offs[:, None] * stride_xg + d_offs[None, :]
    z_ptrs = z_ptr + base_z + g_offs[:, None] * stride_zg + d_offs[None, :]
    q_ptrs = q_ptr + base_q + g_offs[:, None] * D + d_offs[None, :]

    if HAS_G_MASK and HAS_D_MASK:
        mask = (g_offs[:, None] < G) & (d_offs[None, :] < D)
    elif HAS_G_MASK:
        mask = g_offs[:, None] < G
    elif HAS_D_MASK:
        mask = d_offs[None, :] < D

    # Pre-wait PDL: load static RMSNorm weight before waiting for upstream GDN output.
    if WEIGHT_SHARED:
        if HAS_D_MASK:
            w = tl.load(
                w_ptr + d_offs,
                mask=d_offs < D,
                other=0.0,
                eviction_policy="evict_last" if V2 else "",
            ).to(tl.float32)[None, :]
        else:
            w = tl.load(
                w_ptr + d_offs,
                eviction_policy="evict_last" if V2 else "",
            ).to(tl.float32)[None, :]
    else:
        w_ptrs = w_ptr + g_offs[:, None] * D + d_offs[None, :]
        if HAS_G_MASK or HAS_D_MASK:
            w = tl.load(
                w_ptrs,
                mask=mask,
                other=0.0,
                eviction_policy="evict_last" if V2 else "",
            ).to(tl.float32)
        else:
            w = tl.load(
                w_ptrs,
                eviction_policy="evict_last" if V2 else "",
            ).to(tl.float32)

    pdl_wait(USE_PDL)

    if HAS_G_MASK or HAS_D_MASK:
        x = tl.load(x_ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        z = tl.load(z_ptrs, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    else:
        x = tl.load(x_ptrs, eviction_policy="evict_first").to(tl.float32)
        z = tl.load(z_ptrs, eviction_policy="evict_first").to(tl.float32)

    if IS_SIGMOID:
        gate = tl.sigmoid(z)
    else:
        gate = z * tl.sigmoid(z)

    if NORM_BEFORE_GATE:
        var = tl.sum(x * x, axis=1) / D
        rstd = tl.rsqrt(var + eps)
        y = (x * rstd[:, None]) * w * gate
    else:
        gx = x * gate
        var = tl.sum(gx * gx, axis=1) / D
        rstd = tl.rsqrt(var + eps)
        y = (gx * rstd[:, None]) * w

    if HAS_G_MASK or HAS_D_MASK:
        y = tl.where(mask, y, 0.0)

    amax = tl.max(tl.abs(y))
    scale = tl.maximum(amax / 448.0, scale_eps)
    inv_s = 1.0 / scale
    q = tl.clamp(y * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    pdl_trigger(USE_PDL)
    tl.store(s_ptr + m, scale)
    if V2:
        if HAS_G_MASK or HAS_D_MASK:
            tl.store(q_ptrs, q, mask=mask, eviction_policy="evict_last")
        else:
            tl.store(q_ptrs, q, eviction_policy="evict_last")
    else:
        if HAS_G_MASK or HAS_D_MASK:
            tl.store(q_ptrs, q, mask=mask)
        else:
            tl.store(q_ptrs, q)


@triton.jit
def _fused_rms_norm_gated_fp8_2tile_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    q_ptr,
    s_ptr,
    M,
    G: tl.constexpr,
    D: tl.constexpr,
    stride_xm,
    stride_xg,
    stride_zm,
    stride_zg,
    stride_qm,
    eps,
    scale_eps,
    G0: tl.constexpr,
    G1: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_G1_MASK: tl.constexpr,
    HAS_D_MASK: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_SIGMOID: tl.constexpr,
    WEIGHT_SHARED: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    V2: tl.constexpr = False,
):
    """2-tile register-resident group-wise RMSNormGated -> per-token FP8 quant.

    Splits non-pow2 group counts ``G`` into ``G0 + G1`` (e.g. Qwen3.8 Flash-Next
    ``K=6144 = 48x128`` -> ``G0=32, G1=16``, ``HAS_G1_MASK=False``).
    Computes ``y0`` before loading ``x1, z1``, keeping peak live registers at
    32 FP32 values/thread (8 warps, ~83% occupancy on SM120) with zero HBM
    round-trip and zero group masking.
    """
    m = tl.program_id(0)
    if m >= M:
        return

    m64 = m.to(tl.int64)
    base_x = m64 * stride_xm
    base_z = m64 * stride_zm
    base_q = m64 * stride_qm

    d_offs = tl.arange(0, BLOCK_D)
    # Pre-wait PDL: load static shared RMSNorm weight before waiting for upstream GDN output.
    if WEIGHT_SHARED:
        if HAS_D_MASK:
            w_shared = tl.load(
                w_ptr + d_offs,
                mask=d_offs < D,
                other=0.0,
                eviction_policy="evict_last" if V2 else "",
            ).to(tl.float32)[None, :]
        else:
            w_shared = tl.load(
                w_ptr + d_offs,
                eviction_policy="evict_last" if V2 else "",
            ).to(tl.float32)[None, :]

    g0_offs = tl.arange(0, G0)
    x0_ptrs = x_ptr + base_x + g0_offs[:, None] * stride_xg + d_offs[None, :]
    z0_ptrs = z_ptr + base_z + g0_offs[:, None] * stride_zg + d_offs[None, :]
    q0_ptrs = q_ptr + base_q + g0_offs[:, None] * D + d_offs[None, :]

    pdl_wait(USE_PDL)

    # --- Tile 0: groups [0, G0) (always in-bounds in G) ---
    if HAS_D_MASK:
        d_mask = d_offs[None, :] < D
        x0 = tl.load(x0_ptrs, mask=d_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
        z0 = tl.load(z0_ptrs, mask=d_mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    else:
        x0 = tl.load(x0_ptrs, eviction_policy="evict_first").to(tl.float32)
        z0 = tl.load(z0_ptrs, eviction_policy="evict_first").to(tl.float32)

    if WEIGHT_SHARED:
        w0 = w_shared
    else:
        w0_ptrs = w_ptr + g0_offs[:, None] * D + d_offs[None, :]
        if HAS_D_MASK:
            w0 = tl.load(w0_ptrs, mask=d_mask, other=0.0).to(tl.float32)
        else:
            w0 = tl.load(w0_ptrs).to(tl.float32)

    if IS_SIGMOID:
        gate0 = tl.sigmoid(z0)
    else:
        gate0 = z0 * tl.sigmoid(z0)
    if NORM_BEFORE_GATE:
        var0 = tl.sum(x0 * x0, axis=1) / D
        rstd0 = tl.rsqrt(var0 + eps)
        y0 = (x0 * rstd0[:, None]) * w0 * gate0
    else:
        gx0 = x0 * gate0
        var0 = tl.sum(gx0 * gx0, axis=1) / D
        rstd0 = tl.rsqrt(var0 + eps)
        y0 = (gx0 * rstd0[:, None]) * w0
    if HAS_D_MASK:
        y0 = tl.where(d_mask, y0, 0.0)
    amax0 = tl.max(tl.abs(y0))

    # --- Tile 1: groups [G0, G) ---
    g1_offs = G0 + tl.arange(0, G1)
    x1_ptrs = x_ptr + base_x + g1_offs[:, None] * stride_xg + d_offs[None, :]
    z1_ptrs = z_ptr + base_z + g1_offs[:, None] * stride_zg + d_offs[None, :]
    q1_ptrs = q_ptr + base_q + g1_offs[:, None] * D + d_offs[None, :]

    if HAS_G1_MASK and HAS_D_MASK:
        mask1 = (g1_offs[:, None] < G) & (d_offs[None, :] < D)
        x1 = tl.load(x1_ptrs, mask=mask1, other=0.0, eviction_policy="evict_first").to(tl.float32)
        z1 = tl.load(z1_ptrs, mask=mask1, other=0.0, eviction_policy="evict_first").to(tl.float32)
    elif HAS_G1_MASK:
        mask1 = g1_offs[:, None] < G
        x1 = tl.load(x1_ptrs, mask=mask1, other=0.0, eviction_policy="evict_first").to(tl.float32)
        z1 = tl.load(z1_ptrs, mask=mask1, other=0.0, eviction_policy="evict_first").to(tl.float32)
    elif HAS_D_MASK:
        mask1 = d_offs[None, :] < D
        x1 = tl.load(x1_ptrs, mask=mask1, other=0.0, eviction_policy="evict_first").to(tl.float32)
        z1 = tl.load(z1_ptrs, mask=mask1, other=0.0, eviction_policy="evict_first").to(tl.float32)
    else:
        x1 = tl.load(x1_ptrs, eviction_policy="evict_first").to(tl.float32)
        z1 = tl.load(z1_ptrs, eviction_policy="evict_first").to(tl.float32)

    if WEIGHT_SHARED:
        w1 = w_shared
    else:
        w1_ptrs = w_ptr + g1_offs[:, None] * D + d_offs[None, :]
        if HAS_G1_MASK or HAS_D_MASK:
            w1 = tl.load(w1_ptrs, mask=mask1, other=0.0).to(tl.float32)
        else:
            w1 = tl.load(w1_ptrs).to(tl.float32)

    if IS_SIGMOID:
        gate1 = tl.sigmoid(z1)
    else:
        gate1 = z1 * tl.sigmoid(z1)
    if NORM_BEFORE_GATE:
        var1 = tl.sum(x1 * x1, axis=1) / D
        rstd1 = tl.rsqrt(var1 + eps)
        y1 = (x1 * rstd1[:, None]) * w1 * gate1
    else:
        gx1 = x1 * gate1
        var1 = tl.sum(gx1 * gx1, axis=1) / D
        rstd1 = tl.rsqrt(var1 + eps)
        y1 = (gx1 * rstd1[:, None]) * w1
    if HAS_G1_MASK or HAS_D_MASK:
        y1 = tl.where(mask1, y1, 0.0)
    amax1 = tl.max(tl.abs(y1))

    # --- Token-wide FP8 scale & writeback ---
    amax = tl.maximum(amax0, amax1)
    scale = tl.maximum(amax / 448.0, scale_eps)
    inv_s = 1.0 / scale
    q0 = tl.clamp(y0 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    q1 = tl.clamp(y1 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    pdl_trigger(USE_PDL)
    tl.store(s_ptr + m, scale)

    if V2:
        if HAS_D_MASK:
            tl.store(q0_ptrs, q0, mask=d_mask, eviction_policy="evict_last")
        else:
            tl.store(q0_ptrs, q0, eviction_policy="evict_last")

        if HAS_G1_MASK or HAS_D_MASK:
            tl.store(q1_ptrs, q1, mask=mask1, eviction_policy="evict_last")
        else:
            tl.store(q1_ptrs, q1, eviction_policy="evict_last")
    else:
        if HAS_D_MASK:
            tl.store(q0_ptrs, q0, mask=d_mask)
        else:
            tl.store(q0_ptrs, q0)

        if HAS_G1_MASK or HAS_D_MASK:
            tl.store(q1_ptrs, q1, mask=mask1)
        else:
            tl.store(q1_ptrs, q1)


@triton.jit
def _fused_rms_norm_gated_fp8_streaming_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    q_ptr,
    s_ptr,
    M,
    G,
    D: tl.constexpr,
    stride_xm,
    stride_xg,
    stride_zm,
    stride_zg,
    stride_qm,
    eps,
    scale_eps,
    TILE_G: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_D_MASK: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_SIGMOID: tl.constexpr,
    WEIGHT_SHARED: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Streaming 2-pass fallback for very wide hidden dims (K > 8192)."""
    m = tl.program_id(0)
    if m >= M:
        return

    m64 = m.to(tl.int64)
    base_x = m64 * stride_xm
    base_z = m64 * stride_zm
    base_q = m64 * stride_qm
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs[None, :] < D

    if WEIGHT_SHARED:
        if HAS_D_MASK:
            w_shared = tl.load(w_ptr + d_offs, mask=d_offs < D, other=0.0).to(tl.float32)[None, :]
        else:
            w_shared = tl.load(w_ptr + d_offs).to(tl.float32)[None, :]

    pdl_wait(USE_PDL)

    amax = 0.0
    for g0 in range(0, G, TILE_G):
        g_offs = g0 + tl.arange(0, TILE_G)
        if HAS_D_MASK:
            mask = (g_offs[:, None] < G) & d_mask
        else:
            mask = g_offs[:, None] < G
        x = tl.load(x_ptr + base_x + g_offs[:, None] * stride_xg + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        z = tl.load(z_ptr + base_z + g_offs[:, None] * stride_zg + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        if WEIGHT_SHARED:
            w = w_shared
        else:
            w = tl.load(
                w_ptr + g_offs[:, None] * D + d_offs[None, :], mask=mask, other=0.0
            ).to(tl.float32)
        if IS_SIGMOID:
            gate = tl.sigmoid(z)
        else:
            gate = z * tl.sigmoid(z)
        if NORM_BEFORE_GATE:
            rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
            y = (x * rstd[:, None]) * w * gate
        else:
            gx = x * gate
            rstd = tl.rsqrt(tl.sum(gx * gx, axis=1) / D + eps)
            y = (gx * rstd[:, None]) * w
        y = tl.where(mask, y, 0.0)
        amax = tl.maximum(amax, tl.max(tl.abs(y)))

    scale = tl.maximum(amax / 448.0, scale_eps)
    inv_s = 1.0 / scale
    tl.store(s_ptr + m, scale)

    for g0 in range(0, G, TILE_G):
        g_offs = g0 + tl.arange(0, TILE_G)
        if HAS_D_MASK:
            mask = (g_offs[:, None] < G) & d_mask
        else:
            mask = g_offs[:, None] < G
        x = tl.load(x_ptr + base_x + g_offs[:, None] * stride_xg + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        z = tl.load(z_ptr + base_z + g_offs[:, None] * stride_zg + d_offs[None, :], mask=mask, other=0.0).to(tl.float32)
        if WEIGHT_SHARED:
            w = w_shared
        else:
            w = tl.load(
                w_ptr + g_offs[:, None] * D + d_offs[None, :], mask=mask, other=0.0
            ).to(tl.float32)
        if IS_SIGMOID:
            gate = tl.sigmoid(z)
        else:
            gate = z * tl.sigmoid(z)
        if NORM_BEFORE_GATE:
            rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
            y = (x * rstd[:, None]) * w * gate
        else:
            gx = x * gate
            rstd = tl.rsqrt(tl.sum(gx * gx, axis=1) / D + eps)
            y = (gx * rstd[:, None]) * w
        q = tl.clamp(y * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(q_ptr + base_q + g_offs[:, None] * D + d_offs[None, :], q, mask=mask)
    pdl_trigger(USE_PDL)


def _normalize_norm_gated_layout(
    x: torch.Tensor,
    z: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int, int, int, int]:
    """Resolve 2D/3D contiguous or strided (x, z) layouts into (M, G, D) strides."""
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    if x.stride(-1) != 1:
        x = x.contiguous()
    if z.stride(-1) != 1:
        z = z.contiguous()

    D = int(group_size)
    # Case 1: qwen3_5.py strided prefill call pattern:
    #   x is flattened 2D (M * G, D), z is 3D (M, G, D) (possibly strided along dim 0/1)
    if x.ndim == 2 and z.ndim == 3 and x.shape[1] == D and z.shape[2] == D:
        M, G, _ = z.shape
        if x.shape[0] != M * G:
            raise ValueError(f"Shape mismatch: x={x.shape}, z={z.shape}, group_size={D}")
        if x.stride(0) != D:
            x = x.contiguous()
        return (
            x,
            z,
            M,
            G,
            D,
            G * x.stride(0),
            x.stride(0),
            z.stride(0),
            z.stride(1),
        )

    # Extract (M, G, stride_xm, stride_xg) from x
    if x.ndim == 2:
        M, K = x.shape
        if K % D != 0:
            raise ValueError(f"x.shape[1]={K} must be divisible by group_size={D}")
        G = K // D
        stride_xm, stride_xg = x.stride(0), D
    elif x.ndim == 3:
        M, G, dx = x.shape
        if dx != D:
            raise ValueError(f"x.shape[2]={dx} != group_size={D}")
        K = G * D
        stride_xm, stride_xg = x.stride(0), x.stride(1)
    else:
        raise ValueError(f"x must be 2D or 3D, got shape {x.shape}")

    # Extract (stride_zm, stride_zg) from z
    if z.ndim == 2:
        if z.shape != (M, K):
            raise ValueError(f"z.shape={z.shape} != expected ({M}, {K})")
        stride_zm, stride_zg = z.stride(0), D
    elif z.ndim == 3:
        if z.shape != (M, G, D):
            raise ValueError(f"z.shape={z.shape} != expected ({M}, {G}, {D})")
        stride_zm, stride_zg = z.stride(0), z.stride(1)
    else:
        raise ValueError(f"z must be 2D or 3D, got shape {z.shape}")

    return x, z, M, G, D, stride_xm, stride_xg, stride_zm, stride_zg


def fused_rms_norm_gated_per_token_fp8_quant(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    group_size: int = 128,
    norm_before_gate: bool = True,
    activation: str = "swish",
    *,
    out_q: Optional[torch.Tensor] = None,
    out_s: Optional[torch.Tensor] = None,
    scale_eps: float = _DEFAULT_SCALE_EPS,
    use_pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused group-wise ``RMSNormGated`` + 1-pass per-token FP8 quantization.

    Computes for each token ``m`` and group ``g in [0, G)`` (with ``K = G * group_size``):
    - ``norm_before_gate=True`` (verified upstream ``qwen3_5.py:494`` default):
      ``y[m, g] = (x[m, g] * rsqrt(mean(x[m, g]^2) + eps) * w[g]) * gate(z[m, g])``
    - ``norm_before_gate=False``:
      ``gx = x[m, g] * gate(z[m, g]); y[m, g] = gx * rsqrt(mean(gx^2) + eps) * w[g]``
    where ``gate(z) = z * sigmoid(z)`` for ``activation in ("swish", "silu")`` and
    ``gate(z) = sigmoid(z)`` for ``activation == "sigmoid"`` (Qwen3.8 Flash-Next).

    Then computes the token-wide FP8 E4M3 scale across all ``K`` elements in
    registers and stores ``(q_fp8 [M, K], scale [M, 1])`` directly with zero
    HBM round-trip.

    Supports both contiguous and strided ``z`` (including 3D ``(M, G, D)`` views
    into ``mixed_qkvz`` from ``use_strided_prefill_z=True``) and both shared
    ``weight [group_size]`` and per-channel ``weight [K]``.
    """
    if activation in ("swish", "silu"):
        is_sigmoid = False
    elif activation == "sigmoid":
        is_sigmoid = True
    else:
        raise ValueError(
            f"Unsupported activation {activation!r}; expected 'swish', 'silu', or 'sigmoid'"
        )

    x, z, M, G, D, stride_xm, stride_xg, stride_zm, stride_zg = (
        _normalize_norm_gated_layout(x, z, group_size)
    )
    K = G * D

    if not weight.is_contiguous():
        weight = weight.contiguous()
    if weight.ndim != 1 or weight.numel() not in (D, K):
        raise ValueError(
            f"weight must be 1D with numel {D} (shared) or {K} (full), got {weight.shape}"
        )
    weight_shared = weight.numel() == D

    if out_q is None:
        q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    else:
        if out_q.shape != (M, K) or out_q.dtype != torch.float8_e4m3fn or out_q.stride(1) != 1:
            raise ValueError(f"Invalid out_q: shape={out_q.shape}, dtype={out_q.dtype}, stride={out_q.stride()}")
        q = out_q

    if out_s is None:
        s = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    else:
        if out_s.numel() != M or out_s.dtype != torch.float32 or not out_s.is_contiguous():
            raise ValueError(f"Invalid out_s: shape={out_s.shape}, dtype={out_s.dtype}")
        s = out_s

    if M == 0 or K == 0:
        return q, s

    block_d = max(16, triton.next_power_of_2(D))
    has_d_mask = block_d != D
    eff_pdl = _resolve_pdl(use_pdl)
    pdl_kw = _pdl_launch_kwargs(eff_pdl)
    v2 = prefill_fp8_v2_enabled()

    # Check if single-pass register-resident fits within 8192 padded elements/token
    if _is_pow2(G) and (G * block_d) <= _ONE_PASS_MAX_K:
        padded = G * block_d
        warps = _rms_norm_gated_warps(padded, M, v2)
        _fused_rms_norm_gated_fp8_1tile_kernel[(M,)](
            x,
            z,
            weight,
            q,
            s,
            M,
            G,
            D,
            stride_xm,
            stride_xg,
            stride_zm,
            stride_zg,
            q.stride(0),
            float(eps),
            float(scale_eps),
            BLOCK_G=G,
            BLOCK_D=block_d,
            HAS_G_MASK=False,
            HAS_D_MASK=has_d_mask,
            NORM_BEFORE_GATE=bool(norm_before_gate),
            IS_SIGMOID=is_sigmoid,
            WEIGHT_SHARED=weight_shared,
            USE_PDL=eff_pdl,
            V2=v2,
            num_warps=warps,
            **pdl_kw,
        )
    elif G > 1:
        g0 = _highest_pow2_lt(G)
        rem_g = G - g0
        g1 = triton.next_power_of_2(rem_g)
        padded = (g0 + g1) * block_d
        if padded <= _ONE_PASS_MAX_K:
            warps = _rms_norm_gated_warps(padded, M, v2)
            _fused_rms_norm_gated_fp8_2tile_kernel[(M,)](
                x,
                z,
                weight,
                q,
                s,
                M,
                G,
                D,
                stride_xm,
                stride_xg,
                stride_zm,
                stride_zg,
                q.stride(0),
                float(eps),
                float(scale_eps),
                G0=g0,
                G1=g1,
                BLOCK_D=block_d,
                HAS_G1_MASK=(g1 != rem_g),
                HAS_D_MASK=has_d_mask,
                NORM_BEFORE_GATE=bool(norm_before_gate),
                IS_SIGMOID=is_sigmoid,
                WEIGHT_SHARED=weight_shared,
                USE_PDL=eff_pdl,
                V2=v2,
                num_warps=warps,
                **pdl_kw,
            )
        else:
            tile_g = max(1, min(triton.next_power_of_2(G), max(1, 2048 // block_d)))
            _fused_rms_norm_gated_fp8_streaming_kernel[(M,)](
                x,
                z,
                weight,
                q,
                s,
                M,
                G,
                D,
                stride_xm,
                stride_xg,
                stride_zm,
                stride_zg,
                q.stride(0),
                float(eps),
                float(scale_eps),
                TILE_G=tile_g,
                BLOCK_D=block_d,
                HAS_D_MASK=has_d_mask,
                NORM_BEFORE_GATE=bool(norm_before_gate),
                IS_SIGMOID=is_sigmoid,
                WEIGHT_SHARED=weight_shared,
                USE_PDL=eff_pdl,
                num_warps=8,
                **pdl_kw,
            )
    else:
        # G == 1 and block_d > _ONE_PASS_MAX_K
        _fused_rms_norm_gated_fp8_streaming_kernel[(M,)](
            x,
            z,
            weight,
            q,
            s,
            M,
            G,
            D,
            stride_xm,
            stride_xg,
            stride_zm,
            stride_zg,
            q.stride(0),
            float(eps),
            float(scale_eps),
            TILE_G=1,
            BLOCK_D=block_d,
            HAS_D_MASK=has_d_mask,
            NORM_BEFORE_GATE=bool(norm_before_gate),
            IS_SIGMOID=is_sigmoid,
            WEIGHT_SHARED=weight_shared,
            USE_PDL=eff_pdl,
            num_warps=8,
            **pdl_kw,
        )

    return q, s


# =============================================================================
# 4. Startup Prewarm (eliminates first-request Triton JIT spikes on SM120)
# =============================================================================

_PREWARMED: set[tuple] = set()


def prewarm_enabled() -> bool:
    """Return True when SM120 startup prewarm for prefill FP8 fusion is enabled."""
    if os.environ.get("QUASAR_PREFILL_FP8_FUSION", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    return os.environ.get("QUASAR_PREFILL_FP8_PREWARM", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _prewarm_m_pair(m: int, max_bytes_per_row: int, max_budget_bytes: int = 8 << 20) -> tuple[int, ...]:
    """Choose a low-VRAM pair of M values covering both M % 16 == 0 and M % 16 != 0."""
    m = max(1, int(m))
    if max_bytes_per_row > 0:
        cap = max(16, (max_budget_bytes // max_bytes_per_row // 16) * 16)
        m = min(m, cap)
    if m < 16:
        return (m,)
    if m % 16 == 0:
        return (m, m - 1)
    return (m, (m // 16) * 16)


def prewarm(
    device: Optional[torch.device | str | int] = None,
    *,
    hidden_size: int = 0,
    num_v_heads: int = 0,
    head_v_dim: int = 128,
    shared_inter: int = 0,
    activation: str = "swish",
    norm_before_gate: bool = True,
    weight_shared: bool = True,
    weight_dtype: torch.dtype = torch.bfloat16,
    dtype: torch.dtype = torch.bfloat16,
    m: int = 256,
    extra_quant_ks: tuple[int, ...] = (),
    force: bool = False,
) -> list[str]:
    """Prewarm the active model's SM120 Triton prefill FP8 fusion specializations.

    Allocates only lightweight dummy tensors (<8 MiB peak, immediately freed)
    and compiles both ``M % 16 == 0`` (graph buckets) and ``M % 16 != 0``
    (eager multi-turn deltas) Triton specializations so the first live request
    after cold boot incurs zero JIT stalls.

    Safe no-op on CPU, non-SM120 GPUs, active CUDA graph capture streams, or
    when ``QUASAR_PREFILL_FP8_PREWARM=0``. Idempotent per specialization tuple.
    """
    if not force and not prewarm_enabled():
        return []
    if not torch.cuda.is_available():
        return []
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.type != "cuda":
        return []
    if torch.cuda.get_device_capability(dev) != (12, 0):
        return []
    if torch.cuda.is_current_stream_capturing():
        return []

    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    hs = int(hidden_size or 0)
    nv = int(num_v_heads or 0)
    hd = int(head_v_dim or 0)
    si = int(shared_inter or 0)
    act = str(activation or "swish")
    extra_ks = tuple(sorted({int(k) for k in extra_quant_ks if int(k) > 0}))
    key = (
        dev_idx,
        hs,
        hd,
        nv,
        si,
        act,
        bool(norm_before_gate),
        bool(weight_shared),
        weight_dtype,
        dtype,
        extra_ks,
        bool(_resolve_pdl()),
        bool(prefill_fp8_v2_enabled()),
    )
    if not force and key in _PREWARMED:
        return []

    warmed: list[str] = []
    v_dim = nv * hd if (nv > 0 and hd > 0) else 0
    eff_pdl = _resolve_pdl()
    pdl_kw = _pdl_launch_kwargs(eff_pdl)
    v2 = prefill_fp8_v2_enabled()
    # Cover all Triton M-specialization classes: div16 (16), non-div16 (17), and eq1 (1)
    # using tiny 17-row buffers (<0.5 MiB peak) and zero per-variant sync so both cold
    # compilation and warm disk-cache `.cubin` GPU device-load complete in <30 ms.
    m_vals = (16, 17, 1)
    m_alloc = 17

    with torch.no_grad():
        # 1. Fused GDN RMSNormGated -> per-token FP8 (strided 3D z + contiguous 2D z)
        if v_dim > 0 and act in ("swish", "silu", "sigmoid"):
            x_buf = torch.empty((m_alloc, v_dim), dtype=dtype, device=dev)
            z_parent = torch.empty((m_alloc, v_dim + hd), dtype=dtype, device=dev)
            w_buf = torch.ones(
                (hd if weight_shared else v_dim,), dtype=weight_dtype, device=dev
            )
            out_q = torch.empty((m_alloc, v_dim), dtype=torch.float8_e4m3fn, device=dev)
            out_s = torch.empty((m_alloc, 1), dtype=torch.float32, device=dev)
            for mi in m_vals:
                # Strided 3D z layout (qwen3_5.py use_strided_prefill_z=True)
                x_flat = x_buf[:mi].reshape(mi * nv, hd)
                z_strided = z_parent[:mi, :v_dim].view(mi, nv, hd)
                fused_rms_norm_gated_per_token_fp8_quant(
                    x_flat,
                    z_strided,
                    w_buf,
                    group_size=hd,
                    norm_before_gate=norm_before_gate,
                    activation=act,
                    out_q=out_q[:mi],
                    out_s=out_s[:mi],
                )
                # Contiguous 2D z layout (zero extra allocation via flat slice of z_parent)
                z_contig = z_parent.reshape(-1)[: mi * v_dim].view(mi, v_dim)
                fused_rms_norm_gated_per_token_fp8_quant(
                    x_buf[:mi],
                    z_contig,
                    w_buf,
                    group_size=hd,
                    norm_before_gate=norm_before_gate,
                    activation=act,
                    out_q=out_q[:mi],
                    out_s=out_s[:mi],
                )
            del x_buf, z_parent, w_buf, out_q, out_s
            warmed.append(f"rms_norm_gated_fp8({nv}x{hd},{act})")

        # 2. Fused SiluAndMul -> per-token FP8 (shared-expert down_proj)
        # Warm BOTH M<=1024 and M>1024 num_warps specializations (e.g. I=640: warps=4 & 2).
        if si > 0:
            gu_buf = torch.empty((m_alloc, 2 * si), dtype=dtype, device=dev)
            out_q = torch.empty((m_alloc, si), dtype=torch.float8_e4m3fn, device=dev)
            out_s = torch.empty((m_alloc, 1), dtype=torch.float32, device=dev)
            warps_set = tuple(
                dict.fromkeys(
                    (
                        _silu_mul_fp8_warps(si, 16, v2),
                        _silu_mul_fp8_warps(si, 2048, v2),
                    )
                )
            )
            for w_cnt in warps_set:
                for mi in m_vals:
                    _launch_fused_silu_mul_fp8(
                        gu_buf[:mi],
                        out_q[:mi],
                        out_s[:mi],
                        scale_eps=_DEFAULT_SCALE_EPS,
                        eff_pdl=eff_pdl,
                        pdl_kw=pdl_kw,
                        v2=v2,
                        warps_override=w_cnt,
                    )
            del gu_buf, out_q, out_s
            warmed.append(f"silu_mul_fp8({si})")

        # 3. Single-pass per-token FP8 quant (non-pow2 K in [2560, 8192])
        # Warm BOTH M<=1024 and M>1024 num_warps specializations (e.g. K=2560: warps=8 & 4).
        quant_ks = sorted(
            {
                k
                for k in (hs, v_dim, *extra_ks)
                if 2560 <= k <= _ONE_PASS_MAX_K and not _is_pow2(k)
            }
        )
        for k in quant_ks:
            x_q = torch.empty((m_alloc, k), dtype=dtype, device=dev)
            out_q = torch.empty((m_alloc, k), dtype=torch.float8_e4m3fn, device=dev)
            out_s = torch.empty((m_alloc, 1), dtype=torch.float32, device=dev)
            warps_set = tuple(
                dict.fromkeys(
                    (
                        _quant_1pass_warps(k, 16, v2),
                        _quant_1pass_warps(k, 2048, v2),
                    )
                )
            )
            for w_cnt in warps_set:
                for mi in m_vals:
                    _launch_per_token_fp8_quant_1pass(
                        x_q[:mi],
                        out_q[:mi],
                        out_s[:mi],
                        scale_eps=_DEFAULT_SCALE_EPS,
                        eff_pdl=eff_pdl,
                        pdl_kw=pdl_kw,
                        v2=v2,
                        warps_override=w_cnt,
                    )
            del x_q, out_q, out_s
            warmed.append(f"quant_1pass({k})")

    _PREWARMED.add(key)
    return warmed


def preload_for_model(
    model: torch.nn.Module,
    device: Optional[torch.device | str | int] = None,
) -> list[str]:
    """Ensure cached SM120 prefill FP8 Triton `.cubin`s are GPU-resident before serving.

    When ``QUASAR_FAST_PREWARM=1`` skips startup compilation on a valid disk cache,
    Triton's `.cubin` binaries are already on disk (zero compilation) but have not
    yet been loaded into the CUDA context (`cuModuleLoadData`). Running a tiny
    17-row launch pass here loads every hot specialization (`_per_token_fp8_quant_1pass_2tile_kernel`,
    `_fused_silu_mul_fp8_2tile_kernel`, `_fused_rms_norm_gated_fp8_*`) into GPU memory
    in <30 ms before KV pool allocation, eliminating post-startup Triton device-load
    warnings and live C2 TTFT spikes. Idempotent via ``_PREWARMED``.
    """
    if not prewarm_enabled() or not torch.cuda.is_available():
        return []
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev) != (12, 0):
        return []
    if torch.cuda.is_current_stream_capturing():
        return []

    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    hidden_size = int(getattr(text_cfg, "hidden_size", 0) or 0)

    num_v_heads = 0
    head_v_dim = 128
    gdn_activation = "swish"
    norm_before_gate = True
    weight_shared = True
    weight_dtype = torch.bfloat16
    shared_inter = 0
    has_gdn_fp8 = False
    has_shared_fp8 = False
    has_any_fp8_linear = False
    extra_ks: set[int] = set()

    try:
        from sglang.srt.layers.quantization.fp8_utils import (
            is_sm120_dynamic_rowwise_fp8_row_linear,
        )
    except Exception:
        is_sm120_dynamic_rowwise_fp8_row_linear = None

    for mod in model.modules():
        w = getattr(mod, "weight", None)
        if (
            w is not None
            and getattr(w, "dtype", None) is torch.float8_e4m3fn
            and getattr(mod, "weight_scale", None) is not None
        ):
            has_any_fp8_linear = True
            if w.ndim == 2:
                k_in = int(w.shape[0]) if getattr(mod, "weight_scale").numel() == int(w.shape[1]) else int(w.shape[1])
                if 2560 <= k_in <= _ONE_PASS_MAX_K and not _is_pow2(k_in):
                    extra_ks.add(k_in)
        if (
            not has_gdn_fp8
            and is_sm120_dynamic_rowwise_fp8_row_linear is not None
            and hasattr(mod, "head_v_dim")
            and hasattr(mod, "num_v_heads")
            and hasattr(mod, "norm")
            and hasattr(mod, "out_proj")
        ):
            try:
                if is_sm120_dynamic_rowwise_fp8_row_linear(mod.out_proj):
                    attn_tp = max(1, int(getattr(mod, "attn_tp_size", 1)))
                    num_v_heads = int(mod.num_v_heads) // attn_tp
                    head_v_dim = int(mod.head_v_dim)
                    norm = mod.norm
                    gdn_activation = str(getattr(norm, "activation", "swish"))
                    norm_before_gate = bool(getattr(norm, "norm_before_gate", True))
                    nw = getattr(norm, "weight", None)
                    if nw is not None:
                        weight_shared = nw.numel() == head_v_dim
                        weight_dtype = nw.dtype
                    has_gdn_fp8 = True
            except Exception:
                pass
        if (
            not has_shared_fp8
            and is_sm120_dynamic_rowwise_fp8_row_linear is not None
            and hasattr(mod, "down_proj")
            and hasattr(mod, "gate_up_proj")
            and hasattr(mod, "act_fn")
        ):
            try:
                if is_sm120_dynamic_rowwise_fp8_row_linear(mod.down_proj):
                    shared_inter = int(mod.down_proj.weight.shape[0])
                    has_shared_fp8 = True
            except Exception:
                pass

    if not (has_any_fp8_linear or has_gdn_fp8 or has_shared_fp8):
        return []

    v_dim = num_v_heads * head_v_dim if has_gdn_fp8 else 0
    extra_ks.discard(hidden_size)
    extra_ks.discard(v_dim)

    return prewarm(
        dev,
        hidden_size=hidden_size if has_any_fp8_linear else 0,
        num_v_heads=num_v_heads if has_gdn_fp8 else 0,
        head_v_dim=head_v_dim,
        shared_inter=shared_inter if has_shared_fp8 else 0,
        activation=gdn_activation,
        norm_before_gate=norm_before_gate,
        weight_shared=weight_shared,
        weight_dtype=weight_dtype,
        extra_quant_ks=tuple(sorted(extra_ks)),
    )


__all__ = [
    "per_token_fp8_quant_1pass",
    "fused_silu_mul_per_token_fp8_quant",
    "fused_rms_norm_gated_per_token_fp8_quant",
    "prefill_fp8_v2_enabled",
    "preload_for_model",
    "prewarm",
    "prewarm_enabled",
]
