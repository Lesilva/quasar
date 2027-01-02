"""SM120 Prefill Fused HyperConnection Mix v3 (Branch-Major Split-K FP8-TC + Zero-Rescale 128B Up-Combine).

Env gates:
  - QUASAR_PREFILL_HC_FP8=1 / QWEN_PREFILL_HC_FP8=1 (default off; enabled by Quasar SM120 runtime).
  - QUASAR_HC_PREFILL_V3=1 (default on; set "0" to force legacy v2 path for A/B comparison).
Targets prefill M >= 256 (decode M <= 64 continues using exact W8A16 hc_mix2_triton / hc_mix_wide).

v3 architecture (4 ultra-tight kernels — zero intermediate `normed`, zero `cj` gather, zero k3 rescales):
  1. k1 (`_fused_gemma_rmsnorm_fp8_kernel`, grid=(M * HC,), num_warps=4):
     - Single-pass per-branch Combine + GemmaRMSNorm + Per-Branch FP8 Quant + Exact FP32 Inject Dots.
     - Writes branch-major contiguous FP8 `xq[HC, M, H]` (`stride_fc = M * H, stride_fm = H`) so k2a
       reads dense `[M, H]` branch slabs with zero 4*H outer stride.
     - Marks dead `x` (and legacy `normed`) `evict_first`, pins tiny `norm_w`/`w_inject` `evict_last`,
       and keeps shared `y` L2-warm across the 4 branches of each row.
  2. k2a (`_hc_down_fp8tc_splitk_kernel`, grid=(cdiv(M, BM) * cdiv(R, BN), SPLIT_K)):
     - Branch-aligned Split-K (`SPLIT_K = 4 * SUB_SPLITS`): every CTA processes one single branch `c`,
       giving ONE uninterrupted `tl.range` FP8-TC K-loop with ZERO mid-loop `xs0/xs1` rescales and
       ZERO pipeline drains.
     - Uses wide `BM=128, BN=128` tiles with 2D GROUP_M L2 swizzling (1.5-2.0x less L2 traffic than
       v2's `BN=64`) while Split-K saturates all 188 SM120 SMs even at M=512..2048.
  3. k2b (`_hc_down_reduce_silu_fp8_kernel`, grid=(cdiv(M, 4),)):
     - L2-resident Split-K FP32 reduction (`evict_first` on dead `t_part`) + SiLU + single exact
       per-row FP8 scale `ts[M]` + `tq[M, R]`.
  4. k3 (`_hc_up_fp8tc_v3_kernel`, grid=(cdiv(M, BM) * cdiv(HS, BJ),)):
     - 2D GROUP_M L2-swizzled, `BM=128, BJ=64` (exact 128-byte cache-line coalesced `combined_x`
       loads with `evict_first` and `out` stores; 1.60x less L2 traffic than v2's `BM=64, BJ=32`).
     - Zero `acc *= (prev_ts / cur_ts)` rescales inside the K-loop (`PER_ROW_TS=True`) -> full
       uninterrupted FP8 Tensor Core MMA pipelining with exact `BLOCK_R=64` (zero pad on R=320!).
     - Paired-branch loop (`PAIR_BRANCHES=True`: branches `(0,1)` then `(2,3)`) loads `tq` only 2x,
       loads `w_up` as 100% contiguous 2D blocks (zero `cj` gather), cuts peak register pressure in
       half (~128 regs/thr, 2 CTAs/SM, zero spills), and overlaps `combined_x` HBM loads with SFU
       `sigmoid` while reconstructing exact FP32 normalized activations (`cos >= 0.999995`).
"""
from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

from quasar.kernels._pdl import PDL, pdl_trigger, pdl_wait

_MIN_PREFILL_M = 256


def prefill_hc_fp8_enabled() -> bool:
    return (
        os.environ.get("QUASAR_PREFILL_HC_FP8", "0").lower() in ("1", "true", "yes", "on")
        or os.environ.get("QWEN_PREFILL_HC_FP8", "0").lower() in ("1", "true", "yes", "on")
    )


def prefill_hc_v3_enabled() -> bool:
    return os.environ.get("QUASAR_HC_PREFILL_V3", "1").lower() not in ("0", "false", "no", "off")


def prefill_hc_dflash_aux_enabled() -> bool:
    return os.environ.get("QUASAR_PREFILL_HC_DFLASH_AUX", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _validate_aux_out(
    aux_out: torch.Tensor | None,
    M: int,
    hs: int,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    if aux_out is None:
        return
    if not (
        aux_out.is_cuda
        and aux_out.device == device
        and aux_out.dtype == dtype
        and aux_out.ndim == 2
        and aux_out.shape == (M, hs)
        and aux_out.stride(1) == 1
        and (M <= 1 or aux_out.stride(0) >= hs)
    ):
        raise ValueError(
            f"hc_norm_mix_prefill: aux_out must be CUDA {dtype} [{M}, {hs}] with stride(1)==1, "
            f"got shape={tuple(aux_out.shape)} stride={aux_out.stride()} dtype={aux_out.dtype}"
        )


def _validate_shared_combine(
    shared_combine: tuple[torch.Tensor, torch.Tensor] | None,
    has_combine: bool,
    M: int,
    hs: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if shared_combine is None:
        return None
    if not has_combine:
        raise ValueError("hc_norm_mix_prefill: shared_combine requires combine=(block_out, gate_in)")
    shared_out, shared_g = shared_combine
    if not (
        shared_out.is_cuda
        and shared_out.device == device
        and shared_out.dtype == dtype
        and shared_out.ndim == 2
        and shared_out.shape == (M, hs)
        and shared_out.stride(1) == 1
        and (M <= 1 or shared_out.stride(0) >= hs)
    ):
        raise ValueError(
            f"hc_norm_mix_prefill: shared_out must be CUDA {dtype} [{M}, {hs}] with stride(1)==1, "
            f"got shape={tuple(shared_out.shape)} stride={shared_out.stride()} dtype={shared_out.dtype}"
        )
    if not (
        shared_g.is_cuda
        and shared_g.device == device
        and shared_g.dtype == torch.float32
        and shared_g.ndim == 1
        and shared_g.shape == (M,)
        and shared_g.is_contiguous()
    ):
        raise ValueError(
            f"hc_norm_mix_prefill: shared_g must be contiguous CUDA float32 [{M}], "
            f"got shape={tuple(shared_g.shape)} stride={shared_g.stride()} dtype={shared_g.dtype}"
        )
    return shared_out, shared_g


@triton.jit
def _fused_gemma_rmsnorm_fp8_kernel(
    x_ptr, w_ptr, out_bf16_ptr, out_fp8_ptr, xs_ptr, rstd_ptr,
    y_ptr, gate_in_ptr, x_out_ptr, w_inject_ptr, gate_part_ptr,
    shared_out_ptr, shared_g_ptr,
    M, K, HS, eps,
    stride_xm, stride_bm, stride_fm, stride_fc, stride_ym, stride_xom, stride_shm,
    HC: tl.constexpr,
    BLOCK_HS: tl.constexpr,
    EVEN_HS: tl.constexpr = False,
    COMBINE: tl.constexpr = False,
    HAS_INJECT: tl.constexpr = False,
    WRITE_NORMED: tl.constexpr = False,
    EVICT_Y: tl.constexpr = False,
    EVICT_XOUT: tl.constexpr = False,
    PIN_XQ: tl.constexpr = False,
    HAS_SHARED: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
):
    pid = tl.program_id(0)
    m = pid // HC
    c = pid % HC
    if m >= M:
        return
    m64 = m.to(tl.int64)
    c64 = c.to(tl.int64)
    offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_HS), BLOCK_HS), BLOCK_HS)
    if not EVEN_HS:
        mask = offs < HS
    c_off = c * HS + offs

    pdl_wait(USE_PDL)
    if COMBINE:
        if EVEN_HS:
            xv = tl.load(
                x_ptr + m64 * stride_xm + c_off,
                eviction_policy="evict_first",
            ).to(tl.float32)
        else:
            xv = tl.load(
                x_ptr + m64 * stride_xm + c_off,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
    else:
        if EVEN_HS:
            xv = tl.load(x_ptr + m64 * stride_xm + c_off).to(tl.float32)
        else:
            xv = tl.load(x_ptr + m64 * stride_xm + c_off, mask=mask, other=0.0).to(tl.float32)

    if EVEN_HS:
        wv = tl.load(w_ptr + c_off, eviction_policy="evict_last").to(tl.float32)
    else:
        wv = tl.load(w_ptr + c_off, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

    if COMBINE:
        if EVICT_Y:
            if EVEN_HS:
                y = tl.load(y_ptr + m64 * stride_ym + offs, eviction_policy="evict_first").to(tl.float32)
            else:
                y = tl.load(
                    y_ptr + m64 * stride_ym + offs,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
        else:
            if EVEN_HS:
                y = tl.load(y_ptr + m64 * stride_ym + offs).to(tl.float32)
            else:
                y = tl.load(y_ptr + m64 * stride_ym + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SHARED:
            sg = tl.load(shared_g_ptr + m64)
            if EVICT_Y:
                if EVEN_HS:
                    sh = tl.load(shared_out_ptr + m64 * stride_shm + offs, eviction_policy="evict_first").to(tl.float32)
                else:
                    sh = tl.load(
                        shared_out_ptr + m64 * stride_shm + offs,
                        mask=mask,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
            else:
                if EVEN_HS:
                    sh = tl.load(shared_out_ptr + m64 * stride_shm + offs).to(tl.float32)
                else:
                    sh = tl.load(shared_out_ptr + m64 * stride_shm + offs, mask=mask, other=0.0).to(tl.float32)
            y = (y + sg * sh).to(y_ptr.dtype.element_ty).to(tl.float32)
        g_base = m64 * (HC * HC) + c
        g_dot = (
            tl.load(gate_in_ptr + g_base)
            + tl.load(gate_in_ptr + g_base + HC)
            + tl.load(gate_in_ptr + g_base + 2 * HC)
            + tl.load(gate_in_ptr + g_base + 3 * HC)
        )
        a = 2.0 * tl.sigmoid(g_dot / HC)
        x_bf = (xv + a * y).to(x_out_ptr.dtype.element_ty)
        if EVICT_XOUT:
            if EVEN_HS:
                tl.store(x_out_ptr + m64 * stride_xom + c_off, x_bf, eviction_policy="evict_first")
            else:
                tl.store(x_out_ptr + m64 * stride_xom + c_off, x_bf, mask=mask, eviction_policy="evict_first")
        else:
            if EVEN_HS:
                tl.store(x_out_ptr + m64 * stride_xom + c_off, x_bf)
            else:
                tl.store(x_out_ptr + m64 * stride_xom + c_off, x_bf, mask=mask)
        xv = x_bf.to(tl.float32)

    var = tl.sum(xv * xv, axis=0) / HS
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + m64 * HC + c, rstd)

    yv_f = xv * rstd * (1.0 + wv)
    if not EVEN_HS:
        yv_f = tl.where(mask, yv_f, 0.0)
    if WRITE_NORMED:
        yv_bf = yv_f.to(tl.bfloat16)
        if EVEN_HS:
            tl.store(out_bf16_ptr + m64 * stride_bm + c_off, yv_bf, eviction_policy="evict_first")
        else:
            tl.store(
                out_bf16_ptr + m64 * stride_bm + c_off,
                yv_bf,
                mask=mask,
                eviction_policy="evict_first",
            )

    b_amax = tl.max(tl.abs(yv_f), axis=0)
    scale = tl.maximum(b_amax / 448.0, 1e-12)
    tl.store(xs_ptr + m64 * HC + c, scale)
    qv = tl.clamp(yv_f * (1.0 / scale), -448.0, 448.0).to(tl.float8e4nv)
    fp8_dst = out_fp8_ptr + c64 * stride_fc + m64 * stride_fm + offs
    if PIN_XQ:
        if EVEN_HS:
            tl.store(fp8_dst, qv, eviction_policy="evict_last")
        else:
            tl.store(fp8_dst, qv, mask=mask, eviction_policy="evict_last")
    else:
        if EVEN_HS:
            tl.store(fp8_dst, qv)
        else:
            tl.store(fp8_dst, qv, mask=mask)

    if HAS_INJECT:
        yv_inj = yv_f.to(tl.bfloat16).to(tl.float32)
        gp_base = (m64 * HC + c) * HC
        for o in tl.static_range(HC):
            if EVEN_HS:
                wo = tl.load(w_inject_ptr + o * K + c_off, eviction_policy="evict_last").to(tl.float32)
            else:
                wo = tl.load(
                    w_inject_ptr + o * K + c_off,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
            tl.store(gate_part_ptr + gp_base + o, tl.sum(yv_inj * wo, axis=0))
    pdl_trigger(USE_PDL)


@triton.jit
def _fused_gemma_rmsnorm_fp8_row_kernel(
    x_ptr, w_ptr, out_bf16_ptr, out_fp8_ptr, xs_ptr, rstd_ptr,
    y_ptr, gate_in_ptr, x_out_ptr, w_inject_ptr, gate_part_ptr, aux_out_ptr,
    shared_out_ptr, shared_g_ptr,
    M, K, HS, eps,
    stride_xm, stride_bm, stride_fm, stride_fc, stride_ym, stride_xom, stride_am, stride_shm,
    HC: tl.constexpr,
    BLOCK_HS: tl.constexpr,
    EVEN_HS: tl.constexpr = False,
    COMBINE: tl.constexpr = False,
    HAS_INJECT: tl.constexpr = False,
    WRITE_NORMED: tl.constexpr = False,
    EVICT_XOUT: tl.constexpr = False,
    PIN_XQ: tl.constexpr = False,
    GATE_PARTIAL: tl.constexpr = True,
    WRITE_AUX: tl.constexpr = False,
    HAS_SHARED: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
):
    """Single-pass per-branch row-loop k1 (loads shared `y` ONCE in BF16 across all 4 branches; optional zero-atomic aux mean & deferred shared_out)."""
    m = tl.program_id(0)
    if m >= M:
        return
    m64 = m.to(tl.int64)
    offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_HS), BLOCK_HS), BLOCK_HS)
    if not EVEN_HS:
        mask = offs < HS
    x_row = x_ptr + m64 * stride_xm
    xo_row = x_out_ptr + m64 * stride_xom
    b_row = out_bf16_ptr + m64 * stride_bm

    pdl_wait(USE_PDL)
    if COMBINE:
        if EVEN_HS:
            y_bf = tl.load(y_ptr + m64 * stride_ym + offs, eviction_policy="evict_first")
        else:
            y_bf = tl.load(
                y_ptr + m64 * stride_ym + offs,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            )
        if HAS_SHARED:
            sg = tl.load(shared_g_ptr + m64)
            if EVEN_HS:
                sh_bf = tl.load(shared_out_ptr + m64 * stride_shm + offs, eviction_policy="evict_first")
            else:
                sh_bf = tl.load(
                    shared_out_ptr + m64 * stride_shm + offs,
                    mask=mask,
                    other=0.0,
                    eviction_policy="evict_first",
                )
            y_bf = (y_bf.to(tl.float32) + sg * sh_bf.to(tl.float32)).to(y_ptr.dtype.element_ty)
    if WRITE_AUX:
        aux_sum = tl.zeros((BLOCK_HS,), dtype=tl.float32)

    for c in tl.static_range(HC):
        c_off = c * HS + offs
        if COMBINE:
            if EVEN_HS:
                xv = tl.load(x_row + c_off, eviction_policy="evict_first").to(tl.float32)
            else:
                xv = tl.load(x_row + c_off, mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if GATE_PARTIAL:
                g_base = m64 * (HC * HC) + c
                g_dot = (
                    tl.load(gate_in_ptr + g_base)
                    + tl.load(gate_in_ptr + g_base + HC)
                    + tl.load(gate_in_ptr + g_base + 2 * HC)
                    + tl.load(gate_in_ptr + g_base + 3 * HC)
                )
            else:
                g_dot = tl.load(gate_in_ptr + m64 * HC + c)
            a = 2.0 * tl.sigmoid(g_dot / HC)
            x_bf = (xv + a * y_bf.to(tl.float32)).to(x_out_ptr.dtype.element_ty)
            if EVICT_XOUT:
                if EVEN_HS:
                    tl.store(xo_row + c_off, x_bf, eviction_policy="evict_first")
                else:
                    tl.store(xo_row + c_off, x_bf, mask=mask, eviction_policy="evict_first")
            else:
                if EVEN_HS:
                    tl.store(xo_row + c_off, x_bf)
                else:
                    tl.store(xo_row + c_off, x_bf, mask=mask)
            xv = x_bf.to(tl.float32)
        else:
            if EVEN_HS:
                xv = tl.load(x_row + c_off).to(tl.float32)
            else:
                xv = tl.load(x_row + c_off, mask=mask, other=0.0).to(tl.float32)

        if WRITE_AUX:
            aux_sum = aux_sum + xv

        if EVEN_HS:
            wv = tl.load(w_ptr + c_off, eviction_policy="evict_last").to(tl.float32)
        else:
            wv = tl.load(w_ptr + c_off, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

        var = tl.sum(xv * xv, axis=0) / HS
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + m64 * HC + c, rstd)

        yv_f = xv * rstd * (1.0 + wv)
        if not EVEN_HS:
            yv_f = tl.where(mask, yv_f, 0.0)
        if WRITE_NORMED:
            yv_bf = yv_f.to(tl.bfloat16)
            if EVEN_HS:
                tl.store(b_row + c_off, yv_bf, eviction_policy="evict_first")
            else:
                tl.store(b_row + c_off, yv_bf, mask=mask, eviction_policy="evict_first")

        b_amax = tl.max(tl.abs(yv_f), axis=0)
        scale = tl.maximum(b_amax / 448.0, 1e-12)
        tl.store(xs_ptr + m64 * HC + c, scale)
        qv = tl.clamp(yv_f * (1.0 / scale), -448.0, 448.0).to(tl.float8e4nv)
        fp8_dst = out_fp8_ptr + tl.full((), c, tl.int64) * stride_fc + m64 * stride_fm + offs
        if PIN_XQ:
            if EVEN_HS:
                tl.store(fp8_dst, qv, eviction_policy="evict_last")
            else:
                tl.store(fp8_dst, qv, mask=mask, eviction_policy="evict_last")
        else:
            if EVEN_HS:
                tl.store(fp8_dst, qv)
            else:
                tl.store(fp8_dst, qv, mask=mask)

        if HAS_INJECT:
            yv_inj = yv_f.to(tl.bfloat16).to(tl.float32)
            gp_base = (m64 * HC + c) * HC
            for o in tl.static_range(HC):
                if EVEN_HS:
                    wo = tl.load(w_inject_ptr + o * K + c_off, eviction_policy="evict_last").to(tl.float32)
                else:
                    wo = tl.load(
                        w_inject_ptr + o * K + c_off,
                        mask=mask,
                        other=0.0,
                        eviction_policy="evict_last",
                    ).to(tl.float32)
                tl.store(gate_part_ptr + gp_base + o, tl.sum(yv_inj * wo, axis=0))
    if WRITE_AUX:
        aux_mean = (aux_sum * (1.0 / HC)).to(aux_out_ptr.dtype.element_ty)
        aux_dst = aux_out_ptr + m64 * stride_am + offs
        if EVEN_HS:
            tl.store(aux_dst, aux_mean, eviction_policy="evict_first")
        else:
            tl.store(aux_dst, aux_mean, mask=mask, eviction_policy="evict_first")
    pdl_trigger(USE_PDL)


@triton.jit
def _fused_gemma_rmsnorm_fp8_split2_kernel(
    x_ptr, w_ptr, out_bf16_ptr, out_fp8_ptr, xs_ptr, rstd_ptr,
    y_ptr, gate_in_ptr, x_out_ptr, w_inject_ptr, gate_part_ptr,
    shared_out_ptr, shared_g_ptr,
    M, K, HS, eps,
    stride_xm, stride_bm, stride_fm, stride_fc, stride_ym, stride_xom, stride_shm,
    HC: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
    COMBINE: tl.constexpr = False,
    HAS_INJECT: tl.constexpr = False,
    WRITE_NORMED: tl.constexpr = False,
    EVICT_Y: tl.constexpr = False,
    EVICT_XOUT: tl.constexpr = False,
    PIN_XQ: tl.constexpr = False,
    HAS_SHARED: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
):
    """Unmasked exact split-power-of-2 k1 for non-pow2 H (e.g. H=2560=2048+512, H=3072=2048+1024)."""
    pid = tl.program_id(0)
    m = pid // HC
    c = pid % HC
    if m >= M:
        return
    m64 = m.to(tl.int64)
    c64 = c.to(tl.int64)
    offs0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_A), BLOCK_A), BLOCK_A)
    offs1 = BLOCK_A + tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_B), BLOCK_B), BLOCK_B)
    c_off0 = c * HS + offs0
    c_off1 = c * HS + offs1

    pdl_wait(USE_PDL)
    if COMBINE:
        xv0 = tl.load(x_ptr + m64 * stride_xm + c_off0, eviction_policy="evict_first").to(tl.float32)
        xv1 = tl.load(x_ptr + m64 * stride_xm + c_off1, eviction_policy="evict_first").to(tl.float32)
    else:
        xv0 = tl.load(x_ptr + m64 * stride_xm + c_off0).to(tl.float32)
        xv1 = tl.load(x_ptr + m64 * stride_xm + c_off1).to(tl.float32)

    wv0 = tl.load(w_ptr + c_off0, eviction_policy="evict_last").to(tl.float32)
    wv1 = tl.load(w_ptr + c_off1, eviction_policy="evict_last").to(tl.float32)

    if COMBINE:
        if EVICT_Y:
            y0 = tl.load(y_ptr + m64 * stride_ym + offs0, eviction_policy="evict_first").to(tl.float32)
            y1 = tl.load(y_ptr + m64 * stride_ym + offs1, eviction_policy="evict_first").to(tl.float32)
        else:
            y0 = tl.load(y_ptr + m64 * stride_ym + offs0).to(tl.float32)
            y1 = tl.load(y_ptr + m64 * stride_ym + offs1).to(tl.float32)
        if HAS_SHARED:
            sg = tl.load(shared_g_ptr + m64)
            if EVICT_Y:
                sh0 = tl.load(shared_out_ptr + m64 * stride_shm + offs0, eviction_policy="evict_first").to(tl.float32)
                sh1 = tl.load(shared_out_ptr + m64 * stride_shm + offs1, eviction_policy="evict_first").to(tl.float32)
            else:
                sh0 = tl.load(shared_out_ptr + m64 * stride_shm + offs0).to(tl.float32)
                sh1 = tl.load(shared_out_ptr + m64 * stride_shm + offs1).to(tl.float32)
            y0 = (y0 + sg * sh0).to(y_ptr.dtype.element_ty).to(tl.float32)
            y1 = (y1 + sg * sh1).to(y_ptr.dtype.element_ty).to(tl.float32)
        g_base = m64 * (HC * HC) + c
        g_dot = (
            tl.load(gate_in_ptr + g_base)
            + tl.load(gate_in_ptr + g_base + HC)
            + tl.load(gate_in_ptr + g_base + 2 * HC)
            + tl.load(gate_in_ptr + g_base + 3 * HC)
        )
        a = 2.0 * tl.sigmoid(g_dot / HC)
        x_bf0 = (xv0 + a * y0).to(x_out_ptr.dtype.element_ty)
        x_bf1 = (xv1 + a * y1).to(x_out_ptr.dtype.element_ty)
        if EVICT_XOUT:
            tl.store(x_out_ptr + m64 * stride_xom + c_off0, x_bf0, eviction_policy="evict_first")
            tl.store(x_out_ptr + m64 * stride_xom + c_off1, x_bf1, eviction_policy="evict_first")
        else:
            tl.store(x_out_ptr + m64 * stride_xom + c_off0, x_bf0)
            tl.store(x_out_ptr + m64 * stride_xom + c_off1, x_bf1)
        xv0 = x_bf0.to(tl.float32)
        xv1 = x_bf1.to(tl.float32)

    var = (tl.sum(xv0 * xv0, axis=0) + tl.sum(xv1 * xv1, axis=0)) / HS
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + m64 * HC + c, rstd)

    yv0 = xv0 * rstd * (1.0 + wv0)
    yv1 = xv1 * rstd * (1.0 + wv1)
    if WRITE_NORMED:
        tl.store(out_bf16_ptr + m64 * stride_bm + c_off0, yv0.to(tl.bfloat16), eviction_policy="evict_first")
        tl.store(out_bf16_ptr + m64 * stride_bm + c_off1, yv1.to(tl.bfloat16), eviction_policy="evict_first")

    b_amax = tl.maximum(tl.max(tl.abs(yv0), axis=0), tl.max(tl.abs(yv1), axis=0))
    scale = tl.maximum(b_amax / 448.0, 1e-12)
    tl.store(xs_ptr + m64 * HC + c, scale)
    inv_s = 1.0 / scale
    qv0 = tl.clamp(yv0 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    qv1 = tl.clamp(yv1 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    fp8_base = out_fp8_ptr + c64 * stride_fc + m64 * stride_fm
    if PIN_XQ:
        tl.store(fp8_base + offs0, qv0, eviction_policy="evict_last")
        tl.store(fp8_base + offs1, qv1, eviction_policy="evict_last")
    else:
        tl.store(fp8_base + offs0, qv0)
        tl.store(fp8_base + offs1, qv1)

    if HAS_INJECT:
        yv0_inj = yv0.to(tl.bfloat16).to(tl.float32)
        yv1_inj = yv1.to(tl.bfloat16).to(tl.float32)
        gp_base = (m64 * HC + c) * HC
        for o in tl.static_range(HC):
            wo0 = tl.load(w_inject_ptr + o * K + c_off0, eviction_policy="evict_last").to(tl.float32)
            wo1 = tl.load(w_inject_ptr + o * K + c_off1, eviction_policy="evict_last").to(tl.float32)
            dot = tl.sum(yv0_inj * wo0, axis=0) + tl.sum(yv1_inj * wo1, axis=0)
            tl.store(gate_part_ptr + gp_base + o, dot)
    pdl_trigger(USE_PDL)


@triton.jit
def _fused_gemma_rmsnorm_fp8_row_split2_kernel(
    x_ptr, w_ptr, out_bf16_ptr, out_fp8_ptr, xs_ptr, rstd_ptr,
    y_ptr, gate_in_ptr, x_out_ptr, w_inject_ptr, gate_part_ptr, aux_out_ptr,
    shared_out_ptr, shared_g_ptr,
    M, K, HS, eps,
    stride_xm, stride_bm, stride_fm, stride_fc, stride_ym, stride_xom, stride_am, stride_shm,
    HC: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
    COMBINE: tl.constexpr = False,
    HAS_INJECT: tl.constexpr = False,
    WRITE_NORMED: tl.constexpr = False,
    EVICT_XOUT: tl.constexpr = False,
    PIN_XQ: tl.constexpr = False,
    GATE_PARTIAL: tl.constexpr = True,
    WRITE_AUX: tl.constexpr = False,
    HAS_SHARED: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
):
    """Unmasked split-power-of-2 row-loop k1: loads shared `y` ONCE in BF16 across all 4 branches; optional zero-atomic aux mean & deferred shared_out."""
    m = tl.program_id(0)
    if m >= M:
        return
    m64 = m.to(tl.int64)
    offs0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_A), BLOCK_A), BLOCK_A)
    offs1 = BLOCK_A + tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_B), BLOCK_B), BLOCK_B)
    x_row = x_ptr + m64 * stride_xm
    xo_row = x_out_ptr + m64 * stride_xom
    b_row = out_bf16_ptr + m64 * stride_bm

    pdl_wait(USE_PDL)
    if COMBINE:
        y0_bf = tl.load(y_ptr + m64 * stride_ym + offs0, eviction_policy="evict_first")
        y1_bf = tl.load(y_ptr + m64 * stride_ym + offs1, eviction_policy="evict_first")
        if HAS_SHARED:
            sg = tl.load(shared_g_ptr + m64)
            sh0_bf = tl.load(shared_out_ptr + m64 * stride_shm + offs0, eviction_policy="evict_first")
            sh1_bf = tl.load(shared_out_ptr + m64 * stride_shm + offs1, eviction_policy="evict_first")
            y0_bf = (y0_bf.to(tl.float32) + sg * sh0_bf.to(tl.float32)).to(y_ptr.dtype.element_ty)
            y1_bf = (y1_bf.to(tl.float32) + sg * sh1_bf.to(tl.float32)).to(y_ptr.dtype.element_ty)
    if WRITE_AUX:
        aux0 = tl.zeros((BLOCK_A,), dtype=tl.float32)
        aux1 = tl.zeros((BLOCK_B,), dtype=tl.float32)

    for c in tl.static_range(HC):
        c_off0 = c * HS + offs0
        c_off1 = c * HS + offs1
        if COMBINE:
            xv0 = tl.load(x_row + c_off0, eviction_policy="evict_first").to(tl.float32)
            xv1 = tl.load(x_row + c_off1, eviction_policy="evict_first").to(tl.float32)
            if GATE_PARTIAL:
                g_base = m64 * (HC * HC) + c
                g_dot = (
                    tl.load(gate_in_ptr + g_base)
                    + tl.load(gate_in_ptr + g_base + HC)
                    + tl.load(gate_in_ptr + g_base + 2 * HC)
                    + tl.load(gate_in_ptr + g_base + 3 * HC)
                )
            else:
                g_dot = tl.load(gate_in_ptr + m64 * HC + c)
            a = 2.0 * tl.sigmoid(g_dot / HC)
            x_bf0 = (xv0 + a * y0_bf.to(tl.float32)).to(x_out_ptr.dtype.element_ty)
            x_bf1 = (xv1 + a * y1_bf.to(tl.float32)).to(x_out_ptr.dtype.element_ty)
            if EVICT_XOUT:
                tl.store(xo_row + c_off0, x_bf0, eviction_policy="evict_first")
                tl.store(xo_row + c_off1, x_bf1, eviction_policy="evict_first")
            else:
                tl.store(xo_row + c_off0, x_bf0)
                tl.store(xo_row + c_off1, x_bf1)
            xv0 = x_bf0.to(tl.float32)
            xv1 = x_bf1.to(tl.float32)
        else:
            xv0 = tl.load(x_row + c_off0).to(tl.float32)
            xv1 = tl.load(x_row + c_off1).to(tl.float32)

        if WRITE_AUX:
            aux0 = aux0 + xv0
            aux1 = aux1 + xv1

        wv0 = tl.load(w_ptr + c_off0, eviction_policy="evict_last").to(tl.float32)
        wv1 = tl.load(w_ptr + c_off1, eviction_policy="evict_last").to(tl.float32)

        var = (tl.sum(xv0 * xv0, axis=0) + tl.sum(xv1 * xv1, axis=0)) / HS
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + m64 * HC + c, rstd)

        yv0 = xv0 * rstd * (1.0 + wv0)
        yv1 = xv1 * rstd * (1.0 + wv1)
        if WRITE_NORMED:
            tl.store(b_row + c_off0, yv0.to(tl.bfloat16), eviction_policy="evict_first")
            tl.store(b_row + c_off1, yv1.to(tl.bfloat16), eviction_policy="evict_first")

        b_amax = tl.maximum(tl.max(tl.abs(yv0), axis=0), tl.max(tl.abs(yv1), axis=0))
        scale = tl.maximum(b_amax / 448.0, 1e-12)
        tl.store(xs_ptr + m64 * HC + c, scale)
        inv_s = 1.0 / scale
        qv0 = tl.clamp(yv0 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        qv1 = tl.clamp(yv1 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        fp8_base = out_fp8_ptr + tl.full((), c, tl.int64) * stride_fc + m64 * stride_fm
        if PIN_XQ:
            tl.store(fp8_base + offs0, qv0, eviction_policy="evict_last")
            tl.store(fp8_base + offs1, qv1, eviction_policy="evict_last")
        else:
            tl.store(fp8_base + offs0, qv0)
            tl.store(fp8_base + offs1, qv1)

        if HAS_INJECT:
            yv0_inj = yv0.to(tl.bfloat16).to(tl.float32)
            yv1_inj = yv1.to(tl.bfloat16).to(tl.float32)
            gp_base = (m64 * HC + c) * HC
            for o in tl.static_range(HC):
                wo0 = tl.load(w_inject_ptr + o * K + c_off0, eviction_policy="evict_last").to(tl.float32)
                wo1 = tl.load(w_inject_ptr + o * K + c_off1, eviction_policy="evict_last").to(tl.float32)
                dot = tl.sum(yv0_inj * wo0, axis=0) + tl.sum(yv1_inj * wo1, axis=0)
                tl.store(gate_part_ptr + gp_base + o, dot)
    if WRITE_AUX:
        inv_hc = 1.0 / HC
        aux_row = aux_out_ptr + m64 * stride_am
        tl.store(
            aux_row + offs0,
            (aux0 * inv_hc).to(aux_out_ptr.dtype.element_ty),
            eviction_policy="evict_first",
        )
        tl.store(
            aux_row + offs1,
            (aux1 * inv_hc).to(aux_out_ptr.dtype.element_ty),
            eviction_policy="evict_first",
        )
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_down_fp8tc_fused_quant_kernel(
    xq_ptr, xs_ptr, w_ptr, ws_ptr, tq_ptr, ts_ptr,
    M, HS, R, stride_xm, stride_wn, stride_tm, stride_tsm, inv_hc,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
    SWIZZLE_N: tl.constexpr = False,
    EVEN_M: tl.constexpr = False,
    EVEN_N: tl.constexpr = False,
    WRITE_RAW_ACC: tl.constexpr = False,
    REVERSE_M: tl.constexpr = False,
    EVICT_X: tl.constexpr = False,
    PIN_W: tl.constexpr = False,
):
    if SWIZZLE_N:
        pid_n = tl.program_id(0)
        raw_pid_m = tl.program_id(1)
    else:
        raw_pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
    pid_m = (tl.cdiv(M, BLOCK_M) - 1 - raw_pid_m) if REVERSE_M else raw_pid_m
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)
    if not EVEN_M:
        m_mask = offs_m < M
    if not EVEN_N:
        n_mask = offs_n < R
    m64 = offs_m.to(tl.int64)
    x_rows = xq_ptr + m64[:, None] * stride_xm
    w_rows = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn

    pdl_wait(USE_PDL)
    if EVEN_M:
        xs0 = tl.load(xs_ptr + m64 * HC + 0)
        xs1 = tl.load(xs_ptr + m64 * HC + 1)
        xs2 = tl.load(xs_ptr + m64 * HC + 2)
        xs3 = tl.load(xs_ptr + m64 * HC + 3)
    else:
        xs0 = tl.load(xs_ptr + m64 * HC + 0, mask=m_mask, other=1.0)
        xs1 = tl.load(xs_ptr + m64 * HC + 1, mask=m_mask, other=1.0)
        xs2 = tl.load(xs_ptr + m64 * HC + 2, mask=m_mask, other=1.0)
        xs3 = tl.load(xs_ptr + m64 * HC + 3, mask=m_mask, other=1.0)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for b in tl.static_range(4):
        base_k = b * HS
        for k_sub in range(0, HS, BLOCK_K):
            kk = base_k + k_sub + offs_k
            if EVICT_X:
                x = (
                    tl.load(x_rows + kk[None, :], eviction_policy="evict_first")
                    if EVEN_M
                    else tl.load(x_rows + kk[None, :], mask=m_mask[:, None], other=0.0, eviction_policy="evict_first")
                )
            else:
                x = tl.load(x_rows + kk[None, :]) if EVEN_M else tl.load(x_rows + kk[None, :], mask=m_mask[:, None], other=0.0)
            if PIN_W:
                w = (
                    tl.load(w_rows + kk[None, :], eviction_policy="evict_last")
                    if EVEN_N
                    else tl.load(w_rows + kk[None, :], mask=n_mask[:, None], other=0.0, eviction_policy="evict_last")
                )
            else:
                w = tl.load(w_rows + kk[None, :]) if EVEN_N else tl.load(w_rows + kk[None, :], mask=n_mask[:, None], other=0.0)
            acc = tl.dot(x, tl.trans(w), acc)
        if b == 0:
            acc = acc * (xs0 / xs1)[:, None]
        elif b == 1:
            acc = acc * (xs1 / xs2)[:, None]
        elif b == 2:
            acc = acc * (xs2 / xs3)[:, None]

    if WRITE_RAW_ACC:
        raw = acc * xs3[:, None]
        if EVEN_M and EVEN_N:
            tl.store(tq_ptr + m64[:, None] * stride_tm + offs_n[None, :], raw)
        elif EVEN_M:
            tl.store(tq_ptr + m64[:, None] * stride_tm + offs_n[None, :], raw, mask=n_mask[None, :])
        elif EVEN_N:
            tl.store(tq_ptr + m64[:, None] * stride_tm + offs_n[None, :], raw, mask=m_mask[:, None])
        else:
            tl.store(
                tq_ptr + m64[:, None] * stride_tm + offs_n[None, :],
                raw,
                mask=m_mask[:, None] & n_mask[None, :],
            )
    else:
        w_sc = tl.load(ws_ptr + offs_n) if EVEN_N else tl.load(ws_ptr + offs_n, mask=n_mask, other=0.0)
        a = acc * (xs3[:, None] * w_sc[None, :] * inv_hc)
        t = a * tl.sigmoid(a)
        if not EVEN_N:
            t = tl.where(n_mask[None, :], t, 0.0)

        amax = tl.max(tl.abs(t), axis=1)
        ts = tl.maximum(amax / 448.0, 1e-12)
        if EVEN_M:
            tl.store(ts_ptr + m64 * stride_tsm + pid_n, ts)
        else:
            tl.store(ts_ptr + m64 * stride_tsm + pid_n, ts, mask=m_mask)
        tq = tl.clamp(t * (1.0 / ts)[:, None], -448.0, 448.0).to(tl.float8e4nv)
        if EVEN_M and EVEN_N:
            tl.store(tq_ptr + m64[:, None] * stride_tm + offs_n[None, :], tq)
        elif EVEN_M:
            tl.store(tq_ptr + m64[:, None] * stride_tm + offs_n[None, :], tq, mask=n_mask[None, :])
        elif EVEN_N:
            tl.store(tq_ptr + m64[:, None] * stride_tm + offs_n[None, :], tq, mask=m_mask[:, None])
        else:
            tl.store(
                tq_ptr + m64[:, None] * stride_tm + offs_n[None, :],
                tq,
                mask=m_mask[:, None] & n_mask[None, :],
            )
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_down_fp8tc_splitk_kernel(
    xq_ptr, xs_ptr, w_ptr, t_part_ptr,
    M, HS, R,
    stride_xc, stride_xm, stride_wn, stride_pk, stride_pm,
    HC: tl.constexpr,
    SUB_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """v3 k2a: Branch-aligned Split-K FP8-TC down projection (1 uninterrupted K-loop, 0 mid-loop rescales)."""
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)

    num_pid_n = tl.cdiv(R, BLOCK_N)
    # Vary pid_n fastest (only 2-3 N-tiles) so concurrent CTAs for the same (pid_m, pid_k) share xq in L2,
    # while consecutive pid_m tiles reuse w_down in L2!
    pid_n = pid % num_pid_n
    pid_m = pid // num_pid_n

    c = pid_k // SUB_SPLITS
    sub = pid_k % SUB_SPLITS
    k_per_split = HS // SUB_SPLITS
    k_start = sub * k_per_split

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)
    if not EVEN_M:
        m_mask = offs_m < M
    if not EVEN_N:
        n_mask = offs_n < R
    m64 = offs_m.to(tl.int64)
    c64 = c.to(tl.int64)
    pk64 = pid_k.to(tl.int64)

    x_rows = xq_ptr + c64 * stride_xc + m64[:, None] * stride_xm + k_start
    w_rows = w_ptr + offs_n.to(tl.int64)[:, None] * stride_wn + (c * HS + k_start)

    pdl_wait(USE_PDL)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_sub in tl.range(0, k_per_split, BLOCK_K, num_stages=STAGES):
        kk = k_sub + offs_k
        if EVEN_M:
            x = tl.load(x_rows + kk[None, :])
        else:
            x = tl.load(x_rows + kk[None, :], mask=m_mask[:, None], other=0.0)
        if EVEN_N:
            w = tl.load(w_rows + kk[None, :])
        else:
            w = tl.load(w_rows + kk[None, :], mask=n_mask[:, None], other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)

    if EVEN_M:
        xs_c = tl.load(xs_ptr + m64 * HC + c)
    else:
        xs_c = tl.load(xs_ptr + m64 * HC + c, mask=m_mask, other=0.0)
    acc = acc * xs_c[:, None]

    dst = t_part_ptr + pk64 * stride_pk + m64[:, None] * stride_pm + offs_n[None, :]
    if EVEN_M and EVEN_N:
        tl.store(dst, acc)
    elif EVEN_M:
        tl.store(dst, acc, mask=n_mask[None, :])
    elif EVEN_N:
        tl.store(dst, acc, mask=m_mask[:, None])
    else:
        tl.store(dst, acc, mask=m_mask[:, None] & n_mask[None, :])
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_down_reduce_silu_fp8_kernel(
    t_part_ptr, ws_ptr, tq_ptr, ts_ptr,
    M, R, stride_pk, stride_pm, stride_tm, inv_hc,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R_PAD: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_R: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """v3 k2b: L2-resident Split-K FP32 reduce + SiLU + exact per-row FP8 quant (`ts[M]`)."""
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_r = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_R_PAD), BLOCK_R_PAD), BLOCK_R_PAD)
    if not EVEN_M:
        m_mask = offs_m < M
    if not EVEN_R:
        r_mask = offs_r < R
    m64 = offs_m.to(tl.int64)

    pdl_wait(USE_PDL)
    if EVEN_R:
        w_sc = tl.load(ws_ptr + offs_r, eviction_policy="evict_last")
    else:
        w_sc = tl.load(ws_ptr + offs_r, mask=r_mask, other=0.0, eviction_policy="evict_last")

    base_off = m64[:, None] * stride_pm + offs_r[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_R_PAD), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        p_ptr = t_part_ptr + tl.full((), sk, tl.int64) * stride_pk + base_off
        if EVEN_M and EVEN_R:
            acc += tl.load(p_ptr, eviction_policy="evict_first")
        elif EVEN_M:
            acc += tl.load(p_ptr, mask=r_mask[None, :], other=0.0, eviction_policy="evict_first")
        elif EVEN_R:
            acc += tl.load(p_ptr, mask=m_mask[:, None], other=0.0, eviction_policy="evict_first")
        else:
            acc += tl.load(p_ptr, mask=m_mask[:, None] & r_mask[None, :], other=0.0, eviction_policy="evict_first")

    a = acc * (w_sc[None, :] * inv_hc)
    t = a * tl.sigmoid(a)
    if not EVEN_R:
        t = tl.where(r_mask[None, :], t, 0.0)

    amax = tl.max(tl.abs(t), axis=1)
    ts = tl.maximum(amax / 448.0, 1e-12)
    if EVEN_M:
        tl.store(ts_ptr + m64, ts)
    else:
        tl.store(ts_ptr + m64, ts, mask=m_mask)
    tq = tl.clamp(t * (1.0 / ts)[:, None], -448.0, 448.0).to(tl.float8e4nv)
    dst = tq_ptr + m64[:, None] * stride_tm + offs_r[None, :]
    if EVEN_M and EVEN_R:
        tl.store(dst, tq)
    elif EVEN_M:
        tl.store(dst, tq, mask=r_mask[None, :])
    elif EVEN_R:
        tl.store(dst, tq, mask=m_mask[:, None])
    else:
        tl.store(dst, tq, mask=m_mask[:, None] & r_mask[None, :])
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_up_fp8tc_4x_kernel(
    tq_ptr, ts_ptr, w_up_ptr, s_up_ptr, x_src_ptr, rstd_ptr, norm_w_ptr, out_ptr,
    M, HS, R, stride_tm, stride_tsm, stride_wn, stride_xm, stride_om, inv_hc,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NUM_R_TILES: tl.constexpr,
    R_DIVISIBLE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_j = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_c = tl.arange(0, HC)
    offs_r = tl.arange(0, BLOCK_R)
    m_mask = offs_m < M
    j_mask = offs_j < HS
    m64 = offs_m.to(tl.int64)
    cj = tl.reshape(offs_c[:, None] * HS + offs_j[None, :], (HC * BLOCK_J,))
    cj_mask = tl.reshape(tl.broadcast_to(j_mask[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,))
    t_rows = tq_ptr + m64[:, None] * stride_tm
    w_rows = w_up_ptr + cj.to(tl.int64)[:, None] * stride_wn
    ts_base = ts_ptr + m64 * stride_tsm

    pdl_wait(USE_PDL)
    acc = tl.zeros((BLOCK_M, HC * BLOCK_J), dtype=tl.float32)
    prev_ts = tl.load(ts_base + 0, mask=m_mask, other=1.0)
    for r_idx in range(NUM_R_TILES):
        rr = r_idx * BLOCK_R + offs_r
        cur_ts = tl.load(ts_base + r_idx, mask=m_mask, other=1.0)
        acc = acc * (prev_ts / cur_ts)[:, None]
        prev_ts = cur_ts
        if R_DIVISIBLE:
            t = tl.load(t_rows + rr[None, :], mask=m_mask[:, None], other=0.0)
            w = tl.load(w_rows + rr[None, :], mask=cj_mask[:, None], other=0.0)
        else:
            r_mask = rr < R
            t = tl.load(t_rows + rr[None, :], mask=m_mask[:, None] & r_mask[None, :], other=0.0)
            w = tl.load(w_rows + rr[None, :], mask=cj_mask[:, None] & r_mask[None, :], other=0.0)
        acc = tl.dot(t, tl.trans(w), acc)

    w_sc = tl.load(s_up_ptr + cj, mask=cj_mask, other=0.0)
    gate = tl.sigmoid(tl.reshape(acc * (prev_ts[:, None] * w_sc[None, :]), (BLOCK_M, HC, BLOCK_J)))
    x_raw = tl.load(
        x_src_ptr
        + m64[:, None, None] * stride_xm
        + offs_c[None, :, None] * HS
        + offs_j[None, None, :],
        mask=m_mask[:, None, None] & j_mask[None, None, :],
        other=0.0,
    ).to(tl.float32)
    rstd_mc = tl.load(rstd_ptr + m64[:, None] * HC + offs_c[None, :], mask=m_mask[:, None], other=0.0)
    nw_cj = tl.load(
        norm_w_ptr + offs_c[:, None] * HS + offs_j[None, :],
        mask=j_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    xg = x_raw * rstd_mc[:, :, None] * (1.0 + nw_cj[None, :, :])
    out = (tl.sum(gate * xg, axis=1) * inv_hc).to(tl.bfloat16)
    tl.store(
        out_ptr + m64[:, None] * stride_om + offs_j[None, :],
        out,
        mask=m_mask[:, None] & j_mask[None, :],
    )
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_up_fp8tc_v3_kernel(
    tq_ptr, ts_ptr, w_up_ptr, s_up_ptr, x_src_ptr, rstd_ptr, norm_w_ptr, out_ptr,
    M, HS, R, stride_tm, stride_tsm, stride_wn, stride_xm, stride_om, inv_hc,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NUM_R_TILES: tl.constexpr,
    R_DIVISIBLE: tl.constexpr,
    PER_ROW_TS: tl.constexpr,
    PAIR_BRANCHES: tl.constexpr,
    PREFETCH_X: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_J: tl.constexpr,
    GROUP_M: tl.constexpr,
    STAGES: tl.constexpr,
    USE_PDL: tl.constexpr,
    PIN_TW: tl.constexpr = False,
):
    """v3 k3: 2D L2-swizzled, zero-rescale, 128B-coalesced contiguous-branch FP8-TC up-combine."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_j = tl.cdiv(HS, BLOCK_J)
    num_pid_in_group = GROUP_M * num_pid_j
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_in_group = pid % num_pid_in_group
    pid_m = first_pid_m + (pid_in_group % group_size_m)
    pid_j = pid_in_group // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = tl.max_contiguous(tl.multiple_of(pid_j * BLOCK_J + tl.arange(0, BLOCK_J), BLOCK_J), BLOCK_J)
    offs_r = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_R), BLOCK_R), BLOCK_R)
    if not EVEN_M:
        m_mask = offs_m < M
    if not EVEN_J:
        j_mask = offs_j < HS
    m64 = offs_m.to(tl.int64)

    t_rows = tq_ptr + m64[:, None] * stride_tm
    x_rows = x_src_ptr + m64[:, None] * stride_xm

    pdl_wait(USE_PDL)
    if PER_ROW_TS:
        if EVEN_M:
            ts_row = tl.load(ts_ptr + m64)
        else:
            ts_row = tl.load(ts_ptr + m64, mask=m_mask, other=1.0)
    else:
        ts_base = ts_ptr + m64 * stride_tsm

    out_acc = tl.zeros((BLOCK_M, BLOCK_J), dtype=tl.float32)

    if PAIR_BRANCHES:
        # Process branches in pairs (0,1) and (2,3): loads `tq` only 2x, contiguous 2D `w_up`, ~128 regs/thr!
        for p in tl.static_range(2):
            c0 = 2 * p
            c1 = 2 * p + 1
            c0_off = c0 * HS + offs_j
            c1_off = c1 * HS + offs_j
            w_rows0 = w_up_ptr + c0_off.to(tl.int64)[:, None] * stride_wn
            w_rows1 = w_up_ptr + c1_off.to(tl.int64)[:, None] * stride_wn
            if PREFETCH_X:
                if EVEN_M and EVEN_J:
                    x0_bf = tl.load(x_rows + c0_off[None, :], eviction_policy="evict_first")
                elif EVEN_M:
                    x0_bf = tl.load(x_rows + c0_off[None, :], mask=j_mask[None, :], other=0.0, eviction_policy="evict_first")
                elif EVEN_J:
                    x0_bf = tl.load(x_rows + c0_off[None, :], mask=m_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    x0_bf = tl.load(x_rows + c0_off[None, :], mask=m_mask[:, None] & j_mask[None, :], other=0.0, eviction_policy="evict_first")
            acc0 = tl.zeros((BLOCK_M, BLOCK_J), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_M, BLOCK_J), dtype=tl.float32)

            if PER_ROW_TS:
                for r_base in tl.range(0, R, BLOCK_R, num_stages=STAGES):
                    rr = r_base + offs_r
                    if R_DIVISIBLE:
                        if PIN_TW:
                            t = tl.load(t_rows + rr[None, :], eviction_policy="evict_last") if EVEN_M else tl.load(t_rows + rr[None, :], mask=m_mask[:, None], other=0.0, eviction_policy="evict_last")
                            w0 = tl.load(w_rows0 + rr[None, :], eviction_policy="evict_last") if EVEN_J else tl.load(w_rows0 + rr[None, :], mask=j_mask[:, None], other=0.0, eviction_policy="evict_last")
                            w1 = tl.load(w_rows1 + rr[None, :], eviction_policy="evict_last") if EVEN_J else tl.load(w_rows1 + rr[None, :], mask=j_mask[:, None], other=0.0, eviction_policy="evict_last")
                        else:
                            t = tl.load(t_rows + rr[None, :]) if EVEN_M else tl.load(t_rows + rr[None, :], mask=m_mask[:, None], other=0.0)
                            w0 = tl.load(w_rows0 + rr[None, :]) if EVEN_J else tl.load(w_rows0 + rr[None, :], mask=j_mask[:, None], other=0.0)
                            w1 = tl.load(w_rows1 + rr[None, :]) if EVEN_J else tl.load(w_rows1 + rr[None, :], mask=j_mask[:, None], other=0.0)
                    else:
                        r_mask = rr < R
                        t = (
                            tl.load(t_rows + rr[None, :], mask=r_mask[None, :], other=0.0)
                            if EVEN_M
                            else tl.load(t_rows + rr[None, :], mask=m_mask[:, None] & r_mask[None, :], other=0.0)
                        )
                        w0 = (
                            tl.load(w_rows0 + rr[None, :], mask=r_mask[None, :], other=0.0)
                            if EVEN_J
                            else tl.load(w_rows0 + rr[None, :], mask=j_mask[:, None] & r_mask[None, :], other=0.0)
                        )
                        w1 = (
                            tl.load(w_rows1 + rr[None, :], mask=r_mask[None, :], other=0.0)
                            if EVEN_J
                            else tl.load(w_rows1 + rr[None, :], mask=j_mask[:, None] & r_mask[None, :], other=0.0)
                        )
                    acc0 = tl.dot(t, tl.trans(w0), acc0)
                    acc1 = tl.dot(t, tl.trans(w1), acc1)
                final_ts = ts_row
            else:
                prev_ts = tl.load(ts_base + 0) if EVEN_M else tl.load(ts_base + 0, mask=m_mask, other=1.0)
                for r_idx in tl.static_range(NUM_R_TILES):
                    rr = r_idx * BLOCK_R + offs_r
                    if r_idx > 0:
                        cur_ts = tl.load(ts_base + r_idx) if EVEN_M else tl.load(ts_base + r_idx, mask=m_mask, other=1.0)
                        ratio = (prev_ts / cur_ts)[:, None]
                        acc0 = acc0 * ratio
                        acc1 = acc1 * ratio
                        prev_ts = cur_ts
                    if R_DIVISIBLE:
                        if PIN_TW:
                            t = tl.load(t_rows + rr[None, :], eviction_policy="evict_last") if EVEN_M else tl.load(t_rows + rr[None, :], mask=m_mask[:, None], other=0.0, eviction_policy="evict_last")
                            w0 = tl.load(w_rows0 + rr[None, :], eviction_policy="evict_last") if EVEN_J else tl.load(w_rows0 + rr[None, :], mask=j_mask[:, None], other=0.0, eviction_policy="evict_last")
                            w1 = tl.load(w_rows1 + rr[None, :], eviction_policy="evict_last") if EVEN_J else tl.load(w_rows1 + rr[None, :], mask=j_mask[:, None], other=0.0, eviction_policy="evict_last")
                        else:
                            t = tl.load(t_rows + rr[None, :]) if EVEN_M else tl.load(t_rows + rr[None, :], mask=m_mask[:, None], other=0.0)
                            w0 = tl.load(w_rows0 + rr[None, :]) if EVEN_J else tl.load(w_rows0 + rr[None, :], mask=j_mask[:, None], other=0.0)
                            w1 = tl.load(w_rows1 + rr[None, :]) if EVEN_J else tl.load(w_rows1 + rr[None, :], mask=j_mask[:, None], other=0.0)
                    else:
                        r_mask = rr < R
                        t = (
                            tl.load(t_rows + rr[None, :], mask=r_mask[None, :], other=0.0)
                            if EVEN_M
                            else tl.load(t_rows + rr[None, :], mask=m_mask[:, None] & r_mask[None, :], other=0.0)
                        )
                        w0 = (
                            tl.load(w_rows0 + rr[None, :], mask=r_mask[None, :], other=0.0)
                            if EVEN_J
                            else tl.load(w_rows0 + rr[None, :], mask=j_mask[:, None] & r_mask[None, :], other=0.0)
                        )
                        w1 = (
                            tl.load(w_rows1 + rr[None, :], mask=r_mask[None, :], other=0.0)
                            if EVEN_J
                            else tl.load(w_rows1 + rr[None, :], mask=j_mask[:, None] & r_mask[None, :], other=0.0)
                        )
                    acc0 = tl.dot(t, tl.trans(w0), acc0)
                    acc1 = tl.dot(t, tl.trans(w1), acc1)
                final_ts = prev_ts

            # Epilogue branch c0: issue HBM3 x0_bf (and x1_bf if PREFETCH_X) BEFORE sigmoid to overlap memory & SFU
            if not PREFETCH_X:
                if EVEN_M and EVEN_J:
                    x0_bf = tl.load(x_rows + c0_off[None, :], eviction_policy="evict_first")
                elif EVEN_M:
                    x0_bf = tl.load(x_rows + c0_off[None, :], mask=j_mask[None, :], other=0.0, eviction_policy="evict_first")
                elif EVEN_J:
                    x0_bf = tl.load(x_rows + c0_off[None, :], mask=m_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    x0_bf = tl.load(x_rows + c0_off[None, :], mask=m_mask[:, None] & j_mask[None, :], other=0.0, eviction_policy="evict_first")
            else:
                if EVEN_M and EVEN_J:
                    x1_bf = tl.load(x_rows + c1_off[None, :], eviction_policy="evict_first")
                elif EVEN_M:
                    x1_bf = tl.load(x_rows + c1_off[None, :], mask=j_mask[None, :], other=0.0, eviction_policy="evict_first")
                elif EVEN_J:
                    x1_bf = tl.load(x_rows + c1_off[None, :], mask=m_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    x1_bf = tl.load(x_rows + c1_off[None, :], mask=m_mask[:, None] & j_mask[None, :], other=0.0, eviction_policy="evict_first")
            w_sc0 = tl.load(s_up_ptr + c0_off) if EVEN_J else tl.load(s_up_ptr + c0_off, mask=j_mask, other=0.0)
            nw0 = (tl.load(norm_w_ptr + c0_off) if EVEN_J else tl.load(norm_w_ptr + c0_off, mask=j_mask, other=0.0)).to(tl.float32)
            rstd0 = tl.load(rstd_ptr + m64 * HC + c0) if EVEN_M else tl.load(rstd_ptr + m64 * HC + c0, mask=m_mask, other=0.0)
            gate0 = tl.sigmoid(acc0 * (final_ts[:, None] * w_sc0[None, :]))
            out_acc += gate0 * (x0_bf.to(tl.float32) * (rstd0[:, None] * (1.0 + nw0[None, :])))

            # Epilogue branch c1
            if not PREFETCH_X:
                if EVEN_M and EVEN_J:
                    x1_bf = tl.load(x_rows + c1_off[None, :], eviction_policy="evict_first")
                elif EVEN_M:
                    x1_bf = tl.load(x_rows + c1_off[None, :], mask=j_mask[None, :], other=0.0, eviction_policy="evict_first")
                elif EVEN_J:
                    x1_bf = tl.load(x_rows + c1_off[None, :], mask=m_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    x1_bf = tl.load(x_rows + c1_off[None, :], mask=m_mask[:, None] & j_mask[None, :], other=0.0, eviction_policy="evict_first")
            w_sc1 = tl.load(s_up_ptr + c1_off) if EVEN_J else tl.load(s_up_ptr + c1_off, mask=j_mask, other=0.0)
            nw1 = (tl.load(norm_w_ptr + c1_off) if EVEN_J else tl.load(norm_w_ptr + c1_off, mask=j_mask, other=0.0)).to(tl.float32)
            rstd1 = tl.load(rstd_ptr + m64 * HC + c1) if EVEN_M else tl.load(rstd_ptr + m64 * HC + c1, mask=m_mask, other=0.0)
            gate1 = tl.sigmoid(acc1 * (final_ts[:, None] * w_sc1[None, :]))
            out_acc += gate1 * (x1_bf.to(tl.float32) * (rstd1[:, None] * (1.0 + nw1[None, :])))
    else:
        # 1 branch at a time: minimum register pressure (~96 regs/thr), optional HBM prefetch over dot loop
        for c in tl.static_range(HC):
            c_off = c * HS + offs_j
            w_rows = w_up_ptr + c_off.to(tl.int64)[:, None] * stride_wn
            if PREFETCH_X:
                if EVEN_M and EVEN_J:
                    x_bf = tl.load(x_rows + c_off[None, :], eviction_policy="evict_first")
                elif EVEN_M:
                    x_bf = tl.load(x_rows + c_off[None, :], mask=j_mask[None, :], other=0.0, eviction_policy="evict_first")
                elif EVEN_J:
                    x_bf = tl.load(x_rows + c_off[None, :], mask=m_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    x_bf = tl.load(x_rows + c_off[None, :], mask=m_mask[:, None] & j_mask[None, :], other=0.0, eviction_policy="evict_first")

            acc = tl.zeros((BLOCK_M, BLOCK_J), dtype=tl.float32)
            if PER_ROW_TS:
                for r_base in tl.range(0, R, BLOCK_R, num_stages=STAGES):
                    rr = r_base + offs_r
                    if R_DIVISIBLE:
                        t = tl.load(t_rows + rr[None, :]) if EVEN_M else tl.load(t_rows + rr[None, :], mask=m_mask[:, None], other=0.0)
                        w = tl.load(w_rows + rr[None, :]) if EVEN_J else tl.load(w_rows + rr[None, :], mask=j_mask[:, None], other=0.0)
                    else:
                        r_mask = rr < R
                        t = (
                            tl.load(t_rows + rr[None, :], mask=r_mask[None, :], other=0.0)
                            if EVEN_M
                            else tl.load(t_rows + rr[None, :], mask=m_mask[:, None] & r_mask[None, :], other=0.0)
                        )
                        w = (
                            tl.load(w_rows + rr[None, :], mask=r_mask[None, :], other=0.0)
                            if EVEN_J
                            else tl.load(w_rows + rr[None, :], mask=j_mask[:, None] & r_mask[None, :], other=0.0)
                        )
                    acc = tl.dot(t, tl.trans(w), acc)
                final_ts = ts_row
            else:
                prev_ts = tl.load(ts_base + 0) if EVEN_M else tl.load(ts_base + 0, mask=m_mask, other=1.0)
                for r_idx in tl.static_range(NUM_R_TILES):
                    rr = r_idx * BLOCK_R + offs_r
                    if r_idx > 0:
                        cur_ts = tl.load(ts_base + r_idx) if EVEN_M else tl.load(ts_base + r_idx, mask=m_mask, other=1.0)
                        acc = acc * (prev_ts / cur_ts)[:, None]
                        prev_ts = cur_ts
                    if R_DIVISIBLE:
                        t = tl.load(t_rows + rr[None, :]) if EVEN_M else tl.load(t_rows + rr[None, :], mask=m_mask[:, None], other=0.0)
                        w = tl.load(w_rows + rr[None, :]) if EVEN_J else tl.load(w_rows + rr[None, :], mask=j_mask[:, None], other=0.0)
                    else:
                        r_mask = rr < R
                        t = (
                            tl.load(t_rows + rr[None, :], mask=r_mask[None, :], other=0.0)
                            if EVEN_M
                            else tl.load(t_rows + rr[None, :], mask=m_mask[:, None] & r_mask[None, :], other=0.0)
                        )
                        w = (
                            tl.load(w_rows + rr[None, :], mask=r_mask[None, :], other=0.0)
                            if EVEN_J
                            else tl.load(w_rows + rr[None, :], mask=j_mask[:, None] & r_mask[None, :], other=0.0)
                        )
                    acc = tl.dot(t, tl.trans(w), acc)
                final_ts = prev_ts

            if not PREFETCH_X:
                if EVEN_M and EVEN_J:
                    x_bf = tl.load(x_rows + c_off[None, :], eviction_policy="evict_first")
                elif EVEN_M:
                    x_bf = tl.load(x_rows + c_off[None, :], mask=j_mask[None, :], other=0.0, eviction_policy="evict_first")
                elif EVEN_J:
                    x_bf = tl.load(x_rows + c_off[None, :], mask=m_mask[:, None], other=0.0, eviction_policy="evict_first")
                else:
                    x_bf = tl.load(x_rows + c_off[None, :], mask=m_mask[:, None] & j_mask[None, :], other=0.0, eviction_policy="evict_first")

            w_sc = tl.load(s_up_ptr + c_off) if EVEN_J else tl.load(s_up_ptr + c_off, mask=j_mask, other=0.0)
            nw = (tl.load(norm_w_ptr + c_off) if EVEN_J else tl.load(norm_w_ptr + c_off, mask=j_mask, other=0.0)).to(tl.float32)
            rstd_c = tl.load(rstd_ptr + m64 * HC + c) if EVEN_M else tl.load(rstd_ptr + m64 * HC + c, mask=m_mask, other=0.0)
            gate = tl.sigmoid(acc * (final_ts[:, None] * w_sc[None, :]))
            out_acc += gate * (x_bf.to(tl.float32) * (rstd_c[:, None] * (1.0 + nw[None, :])))

    out = (out_acc * inv_hc).to(tl.bfloat16)
    dst = out_ptr + m64[:, None] * stride_om + offs_j[None, :]
    if EVEN_M and EVEN_J:
        tl.store(dst, out)
    elif EVEN_M:
        tl.store(dst, out, mask=j_mask[None, :])
    elif EVEN_J:
        tl.store(dst, out, mask=m_mask[:, None])
    else:
        tl.store(dst, out, mask=m_mask[:, None] & j_mask[None, :])
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_up_fp8tc_quad_kernel(
    tq_ptr, ts_ptr, w_up_ptr, s_up_ptr, x_src_ptr, rstd_ptr, norm_w_ptr, out_ptr,
    M, HS, R, stride_tm, stride_tsm, stride_wn, stride_xm, stride_om, inv_hc,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NUM_R_TILES: tl.constexpr,
    R_DIVISIBLE: tl.constexpr,
    PER_ROW_TS: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_J: tl.constexpr,
    GROUP_M: tl.constexpr,
    STAGES: tl.constexpr,
    REVERSE_M: tl.constexpr,
    PREFETCH_X: tl.constexpr,
    PIN_TW: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """SM120 zero-spill single-dot 4-branch up-combine (`BM=64, BJ=32` -> 168 regs, 0 spills, 24 KB SMEM).

    Reads `tq` once per CTA via a single `[BM, 4*BJ]` FP8-TC dot, overlaps `combined_x` DRAM loads
    (`evict_first`) with the MMA loop via `PREFETCH_X`, and supports LIFO `REVERSE_M` L2 reuse.
    """
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_j = tl.cdiv(HS, BLOCK_J)
    num_pid_in_group = GROUP_M * num_pid_j
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_in_group = pid % num_pid_in_group
    raw_pid_m = first_pid_m + (pid_in_group % group_size_m)
    pid_m = (num_pid_m - 1 - raw_pid_m) if REVERSE_M else raw_pid_m
    pid_j = pid_in_group // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_c = tl.arange(0, HC)
    offs_r = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_R), BLOCK_R), BLOCK_R)
    if not EVEN_M:
        m_mask = offs_m < M
    if not EVEN_J:
        j_mask = offs_j < HS
    m64 = offs_m.to(tl.int64)
    cj = tl.reshape(offs_c[:, None] * HS + offs_j[None, :], (HC * BLOCK_J,))
    if not EVEN_J:
        cj_mask = tl.reshape(tl.broadcast_to(j_mask[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,))

    t_rows = tq_ptr + m64[:, None] * stride_tm
    w_rows = w_up_ptr + cj.to(tl.int64)[:, None] * stride_wn
    x_ptrs = x_src_ptr + m64[:, None, None] * stride_xm + offs_c[None, :, None] * HS + offs_j[None, None, :]

    pdl_wait(USE_PDL)
    if PREFETCH_X:
        if EVEN_M and EVEN_J:
            x_bf = tl.load(x_ptrs, eviction_policy="evict_first")
        elif EVEN_M:
            x_bf = tl.load(x_ptrs, mask=j_mask[None, None, :], other=0.0, eviction_policy="evict_first")
        elif EVEN_J:
            x_bf = tl.load(x_ptrs, mask=m_mask[:, None, None], other=0.0, eviction_policy="evict_first")
        else:
            x_bf = tl.load(x_ptrs, mask=m_mask[:, None, None] & j_mask[None, None, :], other=0.0, eviction_policy="evict_first")

    acc = tl.zeros((BLOCK_M, HC * BLOCK_J), dtype=tl.float32)
    if PER_ROW_TS:
        final_ts = tl.load(ts_ptr + m64) if EVEN_M else tl.load(ts_ptr + m64, mask=m_mask, other=1.0)
        for r_base in tl.range(0, R, BLOCK_R, num_stages=STAGES):
            rr = r_base + offs_r
            if R_DIVISIBLE:
                if PIN_TW:
                    t = tl.load(t_rows + rr[None, :], eviction_policy="evict_last") if EVEN_M else tl.load(t_rows + rr[None, :], mask=m_mask[:, None], other=0.0, eviction_policy="evict_last")
                    w = tl.load(w_rows + rr[None, :], eviction_policy="evict_last") if EVEN_J else tl.load(w_rows + rr[None, :], mask=cj_mask[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    t = tl.load(t_rows + rr[None, :]) if EVEN_M else tl.load(t_rows + rr[None, :], mask=m_mask[:, None], other=0.0)
                    w = tl.load(w_rows + rr[None, :]) if EVEN_J else tl.load(w_rows + rr[None, :], mask=cj_mask[:, None], other=0.0)
            else:
                r_mask = rr < R
                t = tl.load(t_rows + rr[None, :], mask=r_mask[None, :], other=0.0) if EVEN_M else tl.load(t_rows + rr[None, :], mask=m_mask[:, None] & r_mask[None, :], other=0.0)
                w = tl.load(w_rows + rr[None, :], mask=r_mask[None, :], other=0.0) if EVEN_J else tl.load(w_rows + rr[None, :], mask=cj_mask[:, None] & r_mask[None, :], other=0.0)
            acc = tl.dot(t, tl.trans(w), acc)
    else:
        ts_base = ts_ptr + m64 * stride_tsm
        prev_ts = tl.load(ts_base + 0) if EVEN_M else tl.load(ts_base + 0, mask=m_mask, other=1.0)
        for r_idx in tl.static_range(NUM_R_TILES):
            rr = r_idx * BLOCK_R + offs_r
            if r_idx > 0:
                cur_ts = tl.load(ts_base + r_idx) if EVEN_M else tl.load(ts_base + r_idx, mask=m_mask, other=1.0)
                acc = acc * (prev_ts / cur_ts)[:, None]
                prev_ts = cur_ts
            if R_DIVISIBLE:
                if PIN_TW:
                    t = tl.load(t_rows + rr[None, :], eviction_policy="evict_last") if EVEN_M else tl.load(t_rows + rr[None, :], mask=m_mask[:, None], other=0.0, eviction_policy="evict_last")
                    w = tl.load(w_rows + rr[None, :], eviction_policy="evict_last") if EVEN_J else tl.load(w_rows + rr[None, :], mask=cj_mask[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    t = tl.load(t_rows + rr[None, :]) if EVEN_M else tl.load(t_rows + rr[None, :], mask=m_mask[:, None], other=0.0)
                    w = tl.load(w_rows + rr[None, :]) if EVEN_J else tl.load(w_rows + rr[None, :], mask=cj_mask[:, None], other=0.0)
            else:
                r_mask = rr < R
                t = tl.load(t_rows + rr[None, :], mask=r_mask[None, :], other=0.0) if EVEN_M else tl.load(t_rows + rr[None, :], mask=m_mask[:, None] & r_mask[None, :], other=0.0)
                w = tl.load(w_rows + rr[None, :], mask=r_mask[None, :], other=0.0) if EVEN_J else tl.load(w_rows + rr[None, :], mask=cj_mask[:, None] & r_mask[None, :], other=0.0)
            acc = tl.dot(t, tl.trans(w), acc)
        final_ts = prev_ts

    if not PREFETCH_X:
        if EVEN_M and EVEN_J:
            x_bf = tl.load(x_ptrs, eviction_policy="evict_first")
        elif EVEN_M:
            x_bf = tl.load(x_ptrs, mask=j_mask[None, None, :], other=0.0, eviction_policy="evict_first")
        elif EVEN_J:
            x_bf = tl.load(x_ptrs, mask=m_mask[:, None, None], other=0.0, eviction_policy="evict_first")
        else:
            x_bf = tl.load(x_ptrs, mask=m_mask[:, None, None] & j_mask[None, None, :], other=0.0, eviction_policy="evict_first")

    w_sc = tl.load(s_up_ptr + cj) if EVEN_J else tl.load(s_up_ptr + cj, mask=cj_mask, other=0.0)
    gate = tl.sigmoid(tl.reshape(acc * (final_ts[:, None] * w_sc[None, :]), (BLOCK_M, HC, BLOCK_J)))
    rstd_mc = (
        tl.load(rstd_ptr + m64[:, None] * HC + offs_c[None, :])
        if EVEN_M
        else tl.load(rstd_ptr + m64[:, None] * HC + offs_c[None, :], mask=m_mask[:, None], other=0.0)
    )
    nw_cj = (
        tl.load(norm_w_ptr + offs_c[:, None] * HS + offs_j[None, :])
        if EVEN_J
        else tl.load(norm_w_ptr + offs_c[:, None] * HS + offs_j[None, :], mask=j_mask[None, :], other=0.0)
    ).to(tl.float32)
    xg = x_bf.to(tl.float32) * rstd_mc[:, :, None] * (1.0 + nw_cj[None, :, :])
    out = (tl.sum(gate * xg, axis=1) * inv_hc).to(tl.bfloat16)
    dst = out_ptr + m64[:, None] * stride_om + offs_j[None, :]
    if EVEN_M and EVEN_J:
        tl.store(dst, out)
    elif EVEN_M:
        tl.store(dst, out, mask=j_mask[None, :])
    elif EVEN_J:
        tl.store(dst, out, mask=m_mask[:, None])
    else:
        tl.store(dst, out, mask=m_mask[:, None] & j_mask[None, :])
    pdl_trigger(USE_PDL)


def hc_norm_mix_prefill_supported(
    hyper_input: torch.Tensor,
    norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> bool:
    if not prefill_hc_fp8_enabled():
        return False
    R = int(w_down.shape[0]) if w_down.dim() == 2 else -1
    return (
        hyper_input.is_cuda
        and hyper_input.dim() == 2
        and hyper_input.dtype == torch.bfloat16
        and hyper_input.shape[0] >= _MIN_PREFILL_M
        and hyper_input.is_contiguous()
        and hc == 4
        and 128 <= hs <= 4096
        and hs % 128 == 0
        and 16 <= R <= 512
        and hyper_input.shape[1] == hc * hs
        and norm_w.is_cuda
        and norm_w.dtype == torch.bfloat16
        and norm_w.numel() == hc * hs
        and norm_w.is_contiguous()
        and w_down.dtype == torch.float8_e4m3fn
        and w_up.dtype == torch.float8_e4m3fn
        and w_down.shape == (R, hc * hs)
        and w_up.shape == (hc * hs, R)
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def _split2_hs_parts(hs: int) -> tuple[int, int] | None:
    """Return exact (BLOCK_A, BLOCK_B) power-of-2 split for non-pow2 H (e.g. 2560->2048+512, 3072->2048+1024)."""
    if hs <= 256 or (hs & (hs - 1)) == 0:
        return None
    block_a = 1 << (hs.bit_length() - 1)
    block_b = hs - block_a
    if block_b >= 128 and (block_b & (block_b - 1)) == 0:
        return block_a, block_b
    return None


def _default_v3_cfg(M: int, hs: int, R: int, has_combine: bool = False) -> dict:
    """Default SM120 (188-SM, 96 MiB L2, 99 KB SMEM) tile schedule for HC Prefill v3c.

    Key SM120 architecture insights:
    - For M >= 3072 with `has_combine=True`, `row_split2`/`row` k1 reads dead `y` (21 MB) and
      `shared_out` (21 MB) ONCE with `evict_first`, preventing 21-42 MB of dead-tensor L2 pollution
      so `xq` and `combined_x` stay warm in the 96 MiB L2 for k2 & k3.
    - For k2 at M >= 3072, single-wave `BM=128, BN=64, BK=128, STAGES=5` (96 KB SMEM, 0 spills)
      when `cdiv(R, 64) * cdiv(M, 128) <= 188` (H=2048/2560, 128-160 CTAs in 1 wave), else
      `BM=64, STAGES=3` (2 CTAs/SM for R=384) to avoid a 4-CTA second wave tail, paired with LIFO
      `rev_m=True`, `evict_xq=True`, and `pin_wd=True`.
    - For M <= 1536, branch-aligned Split-K (`BM=64, BN=64, BK=128, STAGES=4`) saturates 188 SMs.
    - For k3, `_hc_up_fp8tc_quad_kernel` (`BM=64, BJ=32, w_u=4, STAGES=3, PREFETCH_X=True`) uses
      a single `[64, 128]` FP8-TC dot (168 regs, 0 spills, 24 KB SMEM, 3 CTAs/SM), eliminating the
      32-byte/thread register spill of `pair 64x64` while overlapping `combined_x` DRAM loads with MMA.
    """
    has_split2 = _split2_hs_parts(hs) is not None
    branch_k1 = "split2" if has_split2 else "branch"
    row_k1 = "row_split2" if has_split2 else "row"
    k2b_bm = 8 if (M % 8 == 0) else 4

    if M >= 3072:
        single_wave_128 = (triton.cdiv(R, 64) * triton.cdiv(M, 128)) <= 188
        bm_d = 128 if single_wave_128 else 64
        st_d = 5 if single_wave_128 else 3
        return {
            "k1_mode": row_k1 if has_combine else branch_k1,
            "k1_warps": 2 if (has_combine and hs <= 2560) else 4,
            "evict_xout": False,
            "pin_xq": False,
            "k2_mode": "fused_raw",
            "bm_d": bm_d,
            "bn_d": 64,
            "bk_d": 128,
            "sub_splits": 1,
            "w_d": 4,
            "st_d": st_d,
            "rev_m": True,
            "evict_xq": True,
            "pin_wd": True,
            "k2b_bm": k2b_bm,
            "k2b_warps": 4,
            "k3_mode": "quad",
            "bm_u": 64,
            "bj_u": 32,
            "br_u": 64,
            "w_u": 4,
            "st_u": 3,
            "group_m_u": 8,
            "pair_branches": True,
            "prefetch_x": True,
            "pin_tw": False,
        }

    if M >= 1536:
        single_wave_64 = (triton.cdiv(R, 64) * triton.cdiv(M, 64)) <= 188
        return {
            "k1_mode": branch_k1,
            "k1_warps": 4,
            "evict_xout": False,
            "pin_xq": False,
            "k2_mode": "fused_raw",
            "bm_d": 64,
            "bn_d": 64,
            "bk_d": 128,
            "sub_splits": 1,
            "w_d": 4,
            "st_d": 5 if single_wave_64 else 3,
            "rev_m": False,
            "evict_xq": True,
            "pin_wd": True,
            "k2b_bm": k2b_bm,
            "k2b_warps": 4,
            "k3_mode": "quad",
            "bm_u": 64,
            "bj_u": 32,
            "br_u": 64,
            "w_u": 4,
            "st_u": 3,
            "group_m_u": 8,
            "pair_branches": True,
            "prefetch_x": True,
            "pin_tw": False,
        }

    # M < 1536 (e.g. M=256..1024): Branch-aligned Split-K saturates 188 SMs + zero-spill quad k3
    sub_splits = 2 if (M <= 512 and (hs // 2) % 128 == 0) else 1
    return {
        "k1_mode": branch_k1,
        "k1_warps": 4,
        "evict_xout": False,
        "pin_xq": False,
        "k2_mode": "splitk",
        "bm_d": 64,
        "bn_d": 64,
        "bk_d": 128,
        "sub_splits": sub_splits,
        "w_d": 4,
        "st_d": 4,
        "rev_m": False,
        "evict_xq": False,
        "pin_wd": False,
        "k2b_bm": 4,
        "k2b_warps": 4,
        "k3_mode": "quad",
        "bm_u": 64,
        "bj_u": 32,
        "br_u": 64,
        "w_u": 4,
        "st_u": 3,
        "group_m_u": 8,
        "pair_branches": True,
        "prefetch_x": True,
        "pin_tw": False,
    }


def _hc_norm_mix_prefill_v2(
    hyper_input: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    w_down: torch.Tensor,
    s_down: torch.Tensor,
    w_up: torch.Tensor,
    s_up: torch.Tensor,
    hc: int,
    hs: int,
    has_combine: bool,
    has_inject: bool,
    need_normed: bool,
    y_comb: torch.Tensor,
    gate_in: torch.Tensor,
    combined_x: torch.Tensor,
    stride_ym: int,
    stride_xom: int,
    w_inj: torch.Tensor,
    gate_part: torch.Tensor | None,
    normed: torch.Tensor | None,
    normed_arg: torch.Tensor,
    stride_bm: int,
    aux_out: torch.Tensor | None = None,
    shared_combine: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    M, K = hyper_input.shape
    R = w_down.shape[0]
    dev = hyper_input.device
    inv_hc = 1.0 / hc

    num_r_tiles = triton.cdiv(R, 64)
    xq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
    xs = torch.empty((M, hc), dtype=torch.float32, device=dev)
    rstd = torch.empty((M, hc), dtype=torch.float32, device=dev)
    tq = torch.empty((M, R), dtype=torch.float8_e4m3fn, device=dev)
    ts = torch.empty((M, num_r_tiles), dtype=torch.float32, device=dev)
    out = torch.empty((M, hs), dtype=torch.bfloat16, device=dev)

    has_shared = shared_combine is not None
    sh_arg = shared_combine[0] if has_shared else y_comb
    sg_arg = shared_combine[1] if has_shared else xs
    stride_shm = shared_combine[0].stride(0) if has_shared else 0

    block_hs = 2048 if hs <= 2048 else 4096
    # v1 row-loop used: norm_warps = 4 if (has_combine and M >= 4096) else 8
    # v2 per-branch CTA grid=(M * hc,) wins with num_warps=4 across all M=256..4096 on SM120.
    k1_warps = 4
    if aux_out is not None:
        gate_is_partial = (gate_in.numel() == M * hc * hc) if has_combine else True
        split2 = _split2_hs_parts(hs)
        row_warps = 8 if hs >= 3072 else k1_warps
        if split2 is not None:
            block_a, block_b = split2
            _fused_gemma_rmsnorm_fp8_row_split2_kernel[(M,)](
                hyper_input, norm_w, normed_arg, xq, xs, rstd,
                y_comb, gate_in, combined_x, w_inj,
                gate_part if gate_part is not None else xs,
                aux_out,
                sh_arg, sg_arg,
                M, K, hs, eps,
                hyper_input.stride(0), stride_bm, xq.stride(0), hs, stride_ym, stride_xom, aux_out.stride(0), stride_shm,
                HC=hc, BLOCK_A=block_a, BLOCK_B=block_b, COMBINE=has_combine,
                HAS_INJECT=has_inject, WRITE_NORMED=need_normed,
                GATE_PARTIAL=gate_is_partial, WRITE_AUX=True, HAS_SHARED=has_shared,
                USE_PDL=PDL, launch_pdl=PDL, num_warps=row_warps,
            )
        else:
            _fused_gemma_rmsnorm_fp8_row_kernel[(M,)](
                hyper_input, norm_w, normed_arg, xq, xs, rstd,
                y_comb, gate_in, combined_x, w_inj,
                gate_part if gate_part is not None else xs,
                aux_out,
                sh_arg, sg_arg,
                M, K, hs, eps,
                hyper_input.stride(0), stride_bm, xq.stride(0), hs, stride_ym, stride_xom, aux_out.stride(0), stride_shm,
                HC=hc, BLOCK_HS=block_hs, EVEN_HS=(hs == block_hs), COMBINE=has_combine,
                HAS_INJECT=has_inject, WRITE_NORMED=need_normed,
                GATE_PARTIAL=gate_is_partial, WRITE_AUX=True, HAS_SHARED=has_shared,
                USE_PDL=PDL, launch_pdl=PDL, num_warps=row_warps,
            )
    else:
        _fused_gemma_rmsnorm_fp8_kernel[(M * hc,)](
            hyper_input, norm_w, normed_arg, xq, xs, rstd,
            y_comb, gate_in, combined_x, w_inj,
            gate_part if gate_part is not None else xs,
            sh_arg, sg_arg,
            M, K, hs, eps,
            hyper_input.stride(0), stride_bm, xq.stride(0), hs, stride_ym, stride_xom, stride_shm,
            HC=hc, BLOCK_HS=block_hs, EVEN_HS=(hs == block_hs), COMBINE=has_combine,
            HAS_INJECT=has_inject, WRITE_NORMED=need_normed, EVICT_Y=(not has_shared),
            HAS_SHARED=has_shared,
            USE_PDL=PDL, launch_pdl=PDL, num_warps=k1_warps,
        )

    if M <= 512:
        bm_d, bk_d, st_d = 32, (256 if hs % 256 == 0 else 128), 3
    elif M <= 2048:
        bm_d, bk_d, st_d = 64, 128, 3
    else:
        bm_d, bk_d, st_d = 128, 128, 4

    _hc_down_fp8tc_fused_quant_kernel[(triton.cdiv(M, bm_d), num_r_tiles)](
        xq, xs, w_down, s_down, tq, ts,
        M, hs, R, xq.stride(0), w_down.stride(0), tq.stride(0), ts.stride(0), inv_hc,
        HC=hc, BLOCK_M=bm_d, BLOCK_N=64, BLOCK_K=bk_d,
        USE_PDL=PDL, launch_pdl=PDL, num_warps=4, num_stages=st_d,
    )

    bm_u = 64
    _hc_up_fp8tc_4x_kernel[(triton.cdiv(M, bm_u), triton.cdiv(hs, 32))](
        tq, ts, w_up, s_up, combined_x, rstd, norm_w, out,
        M, hs, R, tq.stride(0), ts.stride(0), w_up.stride(0), combined_x.stride(0), out.stride(0), inv_hc,
        HC=hc, BLOCK_M=bm_u, BLOCK_J=32, BLOCK_R=64,
        NUM_R_TILES=num_r_tiles, R_DIVISIBLE=(R % 64 == 0),
        USE_PDL=PDL, launch_pdl=PDL, num_warps=4, num_stages=3,
    )
    return out, combined_x, normed, gate_part


def hc_norm_mix_prefill_v3_run(
    hyper_input: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    w_down: torch.Tensor,
    s_down: torch.Tensor,
    w_up: torch.Tensor,
    s_up: torch.Tensor,
    hc: int = 4,
    hs: int = 2560,
    inject_w: torch.Tensor | None = None,
    combine: tuple[torch.Tensor, torch.Tensor] | None = None,
    x_out: torch.Tensor | None = None,
    return_normed: bool | None = None,
    cfg: dict | None = None,
    aux_out: torch.Tensor | None = None,
    shared_combine: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    """Configurable v3 runner (used both as the v3 default and by Cold-L2 tile benchmarks)."""
    M, K = hyper_input.shape
    R = w_down.shape[0]
    dev = hyper_input.device
    inv_hc = 1.0 / hc
    _validate_aux_out(aux_out, M, hs, dev, hyper_input.dtype)

    has_combine = combine is not None
    shared_combine = _validate_shared_combine(shared_combine, has_combine, M, hs, dev, hyper_input.dtype)
    has_shared = shared_combine is not None
    has_inject = inject_w is not None
    has_aux = aux_out is not None
    need_normed = (not (has_inject or has_combine)) if return_normed is None else return_normed

    if has_combine:
        block_out, gate_in = combine
        y_comb = block_out.contiguous()
        gate_in = gate_in.contiguous()
        gate_is_partial = gate_in.numel() == M * hc * hc
        combined_x = x_out if x_out is not None else torch.empty_like(hyper_input)
        stride_ym = y_comb.stride(0)
        stride_xom = combined_x.stride(0)
    else:
        y_comb = hyper_input
        gate_in = hyper_input
        gate_is_partial = True
        combined_x = hyper_input
        stride_ym = 0
        stride_xom = 0

    if has_inject:
        gate_part = torch.empty((M, hc, hc), dtype=torch.float32, device=dev)
        w_inj = inject_w
    else:
        gate_part = None
        w_inj = hyper_input

    if need_normed:
        normed = torch.empty_like(hyper_input)
        normed_arg = normed
        stride_bm = normed.stride(0)
    else:
        normed = None
        normed_arg = hyper_input
        stride_bm = 0

    base_c = _default_v3_cfg(M, hs, R, has_combine=has_combine)
    c = base_c if cfg is None else {**base_c, **cfg}
    k2_mode = c["k2_mode"]
    branch_major_xq = (k2_mode == "splitk")

    if branch_major_xq:
        xq = torch.empty((hc, M, hs), dtype=torch.float8_e4m3fn, device=dev)
        stride_fm = xq.stride(1)
        stride_fc = xq.stride(0)
    else:
        xq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
        stride_fm = xq.stride(0)
        stride_fc = hs

    xs = torch.empty((M, hc), dtype=torch.float32, device=dev)
    rstd = torch.empty((M, hc), dtype=torch.float32, device=dev)
    tq = torch.empty((M, R), dtype=torch.float8_e4m3fn, device=dev)
    out = torch.empty((M, hs), dtype=torch.bfloat16, device=dev)

    block_hs = max(256, triton.next_power_of_2(hs))
    even_hs = (hs == block_hs)
    split2 = _split2_hs_parts(hs)
    need_row_k1 = has_aux or (has_combine and not gate_is_partial)
    k1_mode = ("row_split2" if split2 is not None else "row") if need_row_k1 else c["k1_mode"]
    k1_warps = (
        c["k1_warps"]
        if (cfg is not None and "k1_warps" in cfg)
        else (8 if (has_aux and hs >= 3072) else c["k1_warps"])
    )
    evict_xout = bool(c.get("evict_xout", False))
    pin_xq = bool(c.get("pin_xq", False))
    aux_arg = aux_out if has_aux else hyper_input
    stride_am = aux_out.stride(0) if has_aux else 0
    sh_arg = shared_combine[0] if has_shared else y_comb
    sg_arg = shared_combine[1] if has_shared else xs
    stride_shm = shared_combine[0].stride(0) if has_shared else 0

    if k1_mode == "row_split2" and split2 is not None:
        block_a, block_b = split2
        _fused_gemma_rmsnorm_fp8_row_split2_kernel[(M,)](
            hyper_input, norm_w, normed_arg, xq, xs, rstd,
            y_comb, gate_in, combined_x, w_inj,
            gate_part if gate_part is not None else xs,
            aux_arg,
            sh_arg, sg_arg,
            M, K, hs, eps,
            hyper_input.stride(0), stride_bm, stride_fm, stride_fc, stride_ym, stride_xom, stride_am, stride_shm,
            HC=hc, BLOCK_A=block_a, BLOCK_B=block_b, COMBINE=has_combine,
            HAS_INJECT=has_inject, WRITE_NORMED=need_normed,
            EVICT_XOUT=evict_xout, PIN_XQ=pin_xq,
            GATE_PARTIAL=gate_is_partial, WRITE_AUX=has_aux, HAS_SHARED=has_shared,
            USE_PDL=PDL, launch_pdl=PDL, num_warps=k1_warps,
        )
    elif k1_mode == "split2" and split2 is not None:
        block_a, block_b = split2
        _fused_gemma_rmsnorm_fp8_split2_kernel[(M * hc,)](
            hyper_input, norm_w, normed_arg, xq, xs, rstd,
            y_comb, gate_in, combined_x, w_inj,
            gate_part if gate_part is not None else xs,
            sh_arg, sg_arg,
            M, K, hs, eps,
            hyper_input.stride(0), stride_bm, stride_fm, stride_fc, stride_ym, stride_xom, stride_shm,
            HC=hc, BLOCK_A=block_a, BLOCK_B=block_b, COMBINE=has_combine,
            HAS_INJECT=has_inject, WRITE_NORMED=need_normed, EVICT_Y=False,
            EVICT_XOUT=evict_xout, PIN_XQ=pin_xq, HAS_SHARED=has_shared,
            USE_PDL=PDL, launch_pdl=PDL, num_warps=k1_warps,
        )
    elif k1_mode == "row":
        _fused_gemma_rmsnorm_fp8_row_kernel[(M,)](
            hyper_input, norm_w, normed_arg, xq, xs, rstd,
            y_comb, gate_in, combined_x, w_inj,
            gate_part if gate_part is not None else xs,
            aux_arg,
            sh_arg, sg_arg,
            M, K, hs, eps,
            hyper_input.stride(0), stride_bm, stride_fm, stride_fc, stride_ym, stride_xom, stride_am, stride_shm,
            HC=hc, BLOCK_HS=block_hs, EVEN_HS=even_hs, COMBINE=has_combine,
            HAS_INJECT=has_inject, WRITE_NORMED=need_normed,
            EVICT_XOUT=evict_xout, PIN_XQ=pin_xq,
            GATE_PARTIAL=gate_is_partial, WRITE_AUX=has_aux, HAS_SHARED=has_shared,
            USE_PDL=PDL, launch_pdl=PDL, num_warps=k1_warps,
        )
    else:
        _fused_gemma_rmsnorm_fp8_kernel[(M * hc,)](
            hyper_input, norm_w, normed_arg, xq, xs, rstd,
            y_comb, gate_in, combined_x, w_inj,
            gate_part if gate_part is not None else xs,
            sh_arg, sg_arg,
            M, K, hs, eps,
            hyper_input.stride(0), stride_bm, stride_fm, stride_fc, stride_ym, stride_xom, stride_shm,
            HC=hc, BLOCK_HS=block_hs, EVEN_HS=even_hs, COMBINE=has_combine,
            HAS_INJECT=has_inject, WRITE_NORMED=need_normed, EVICT_Y=False,
            EVICT_XOUT=evict_xout, PIN_XQ=pin_xq, HAS_SHARED=has_shared,
            USE_PDL=PDL, launch_pdl=PDL, num_warps=k1_warps,
        )

    bm_d = c["bm_d"]
    bn_d = c["bn_d"]
    bk_d = c["bk_d"]
    if hs % bk_d != 0:
        bk_d = 64

    if k2_mode == "splitk":
        sub_splits = c["sub_splits"]
        if (hs // sub_splits) % bk_d != 0:
            sub_splits = 1
        split_k = hc * sub_splits
        t_part = torch.empty((split_k, M, R), dtype=torch.float32, device=dev)
        ts = torch.empty((M,), dtype=torch.float32, device=dev)
        grid_d = (triton.cdiv(M, bm_d) * triton.cdiv(R, bn_d), split_k)
        _hc_down_fp8tc_splitk_kernel[grid_d](
            xq, xs, w_down, t_part,
            M, hs, R,
            xq.stride(0), xq.stride(1), w_down.stride(0), t_part.stride(0), t_part.stride(1),
            HC=hc, SUB_SPLITS=sub_splits,
            BLOCK_M=bm_d, BLOCK_N=bn_d, BLOCK_K=bk_d,
            EVEN_M=(M % bm_d == 0), EVEN_N=(R % bn_d == 0),
            STAGES=c["st_d"], USE_PDL=PDL, launch_pdl=PDL, num_warps=c["w_d"],
        )
        block_r_pad = max(16, triton.next_power_of_2(R))
        k2b_bm = c["k2b_bm"]
        _hc_down_reduce_silu_fp8_kernel[(triton.cdiv(M, k2b_bm),)](
            t_part, s_down, tq, ts,
            M, R, t_part.stride(0), t_part.stride(1), tq.stride(0), inv_hc,
            SPLIT_K=split_k, BLOCK_M=k2b_bm, BLOCK_R_PAD=block_r_pad,
            EVEN_M=(M % k2b_bm == 0), EVEN_R=(R == block_r_pad),
            USE_PDL=PDL, launch_pdl=PDL, num_warps=c["k2b_warps"],
        )
        per_row_ts = True
        stride_tsm = 1
        br_u = c["br_u"]
        num_r_tiles = triton.cdiv(R, br_u)
    elif k2_mode == "fused_raw":
        num_n_tiles = triton.cdiv(R, bn_d)
        t_raw = torch.empty((1, M, R), dtype=torch.float32, device=dev)
        ts = torch.empty((M,), dtype=torch.float32, device=dev)
        _hc_down_fp8tc_fused_quant_kernel[(num_n_tiles, triton.cdiv(M, bm_d))](
            xq, xs, w_down, s_down, t_raw, ts,
            M, hs, R, xq.stride(0), w_down.stride(0), t_raw.stride(1), 1, inv_hc,
            HC=hc, BLOCK_M=bm_d, BLOCK_N=bn_d, BLOCK_K=bk_d,
            USE_PDL=PDL, SWIZZLE_N=True, EVEN_M=(M % bm_d == 0), EVEN_N=(R % bn_d == 0),
            WRITE_RAW_ACC=True,
            REVERSE_M=bool(c.get("rev_m", False)),
            EVICT_X=bool(c.get("evict_xq", False)),
            PIN_W=bool(c.get("pin_wd", False)),
            launch_pdl=PDL, num_warps=c["w_d"], num_stages=c["st_d"],
        )
        block_r_pad = max(16, triton.next_power_of_2(R))
        k2b_bm = c["k2b_bm"]
        _hc_down_reduce_silu_fp8_kernel[(triton.cdiv(M, k2b_bm),)](
            t_raw, s_down, tq, ts,
            M, R, t_raw.stride(0), t_raw.stride(1), tq.stride(0), inv_hc,
            SPLIT_K=1, BLOCK_M=k2b_bm, BLOCK_R_PAD=block_r_pad,
            EVEN_M=(M % k2b_bm == 0), EVEN_R=(R == block_r_pad),
            USE_PDL=PDL, launch_pdl=PDL, num_warps=c["k2b_warps"],
        )
        per_row_ts = True
        stride_tsm = 1
        br_u = c["br_u"]
        num_r_tiles = triton.cdiv(R, br_u)
    else:
        num_r_tiles = triton.cdiv(R, bn_d)
        ts = torch.empty((M, num_r_tiles), dtype=torch.float32, device=dev)
        _hc_down_fp8tc_fused_quant_kernel[(num_r_tiles, triton.cdiv(M, bm_d))](
            xq, xs, w_down, s_down, tq, ts,
            M, hs, R, xq.stride(0), w_down.stride(0), tq.stride(0), ts.stride(0), inv_hc,
            HC=hc, BLOCK_M=bm_d, BLOCK_N=bn_d, BLOCK_K=bk_d,
            USE_PDL=PDL, SWIZZLE_N=True, EVEN_M=(M % bm_d == 0), EVEN_N=(R % bn_d == 0),
            WRITE_RAW_ACC=False,
            REVERSE_M=bool(c.get("rev_m", False)),
            EVICT_X=bool(c.get("evict_xq", False)),
            PIN_W=bool(c.get("pin_wd", False)),
            launch_pdl=PDL, num_warps=c["w_d"], num_stages=c["st_d"],
        )
        per_row_ts = False
        stride_tsm = ts.stride(0)
        br_u = bn_d

    bm_u = c["bm_u"]
    bj_u = c["bj_u"]
    st_u = min(c["st_u"], max(1, num_r_tiles))
    grid_u = (triton.cdiv(M, bm_u) * triton.cdiv(hs, bj_u),)
    if c.get("k3_mode", "quad") == "quad":
        _hc_up_fp8tc_quad_kernel[grid_u](
            tq, ts, w_up, s_up, combined_x, rstd, norm_w, out,
            M, hs, R, tq.stride(0), stride_tsm, w_up.stride(0), combined_x.stride(0), out.stride(0), inv_hc,
            HC=hc, BLOCK_M=bm_u, BLOCK_J=bj_u, BLOCK_R=br_u,
            NUM_R_TILES=num_r_tiles, R_DIVISIBLE=(R % br_u == 0),
            PER_ROW_TS=per_row_ts,
            EVEN_M=(M % bm_u == 0), EVEN_J=(hs % bj_u == 0),
            GROUP_M=c["group_m_u"], STAGES=st_u,
            REVERSE_M=bool(c.get("rev_m", False)),
            PREFETCH_X=bool(c.get("prefetch_x", True)),
            PIN_TW=bool(c.get("pin_tw", False)),
            USE_PDL=PDL, launch_pdl=PDL, num_warps=c["w_u"],
        )
    else:
        _hc_up_fp8tc_v3_kernel[grid_u](
            tq, ts, w_up, s_up, combined_x, rstd, norm_w, out,
            M, hs, R, tq.stride(0), stride_tsm, w_up.stride(0), combined_x.stride(0), out.stride(0), inv_hc,
            HC=hc, BLOCK_M=bm_u, BLOCK_J=bj_u, BLOCK_R=br_u,
            NUM_R_TILES=num_r_tiles, R_DIVISIBLE=(R % br_u == 0),
            PER_ROW_TS=per_row_ts, PAIR_BRANCHES=c["pair_branches"], PREFETCH_X=c["prefetch_x"],
            EVEN_M=(M % bm_u == 0), EVEN_J=(hs % bj_u == 0),
            GROUP_M=c["group_m_u"], STAGES=st_u,
            USE_PDL=PDL, PIN_TW=bool(c.get("pin_tw", False)),
            launch_pdl=PDL, num_warps=c["w_u"],
        )
    if has_combine or has_inject:
        return out, combined_x, normed, gate_part
    return out, normed


def hc_norm_mix_prefill(
    hyper_input: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    w_down: torch.Tensor,
    s_down: torch.Tensor,
    w_up: torch.Tensor,
    s_up: torch.Tensor,
    hc: int = 4,
    hs: int = 2560,
    inject_w: torch.Tensor | None = None,
    combine: tuple[torch.Tensor, torch.Tensor] | None = None,
    x_out: torch.Tensor | None = None,
    return_normed: bool | None = None,
    aux_out: torch.Tensor | None = None,
    shared_combine: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    M, K = hyper_input.shape
    _validate_aux_out(aux_out, M, hs, hyper_input.device, hyper_input.dtype)
    shared_combine = _validate_shared_combine(
        shared_combine, combine is not None, M, hs, hyper_input.device, hyper_input.dtype
    )
    v3_raw = os.environ.get("QUASAR_HC_PREFILL_V3", "1").strip().lower()
    use_v3 = False
    if v3_raw in ("force", "all"):
        use_v3 = True
    elif prefill_hc_v3_enabled():
        # Empirically validated on 208 MiB Cold-L2 RTX PRO 6000 SM120 sweep across M=512..4096
        # and H=2048/2560/3072 (comb0, comb1, comb1_sh): v3c (L2-clean k1 + single-wave/Split-K
        # k2 + zero-spill quad k3) wins across all prefill buckets M >= 256.
        use_v3 = (M >= 3072 and hs >= 2560) or (M >= _MIN_PREFILL_M)
    if use_v3:
        return hc_norm_mix_prefill_v3_run(
            hyper_input,
            norm_w,
            eps,
            w_down,
            s_down,
            w_up,
            s_up,
            hc=hc,
            hs=hs,
            inject_w=inject_w,
            combine=combine,
            x_out=x_out,
            return_normed=return_normed,
            aux_out=aux_out,
            shared_combine=shared_combine,
        )

    dev = hyper_input.device
    has_combine = combine is not None
    has_inject = inject_w is not None
    # On the 0077 boundary-fusion path (has_inject or has_combine), GatedResidual.combine never
    # reads `hyper_input_normed`, so skip the 80 MB BF16 allocation and HBM write completely.
    # On legacy non-boundary fallback (has_inject=False, has_combine=False), keep `normed`
    # populated unless the caller explicitly opts out via return_normed=False.
    need_normed = (not (has_inject or has_combine)) if return_normed is None else return_normed

    if has_combine:
        block_out, gate_in = combine
        y_comb = block_out.contiguous()
        gate_in = gate_in.contiguous()
        combined_x = x_out if x_out is not None else torch.empty_like(hyper_input)
        stride_ym = y_comb.stride(0)
        stride_xom = combined_x.stride(0)
    else:
        y_comb = hyper_input
        gate_in = hyper_input
        combined_x = hyper_input
        stride_ym = 0
        stride_xom = 0

    if has_inject:
        gate_part = torch.empty((M, hc, hc), dtype=torch.float32, device=dev)
        w_inj = inject_w
    else:
        gate_part = None
        w_inj = hyper_input

    if need_normed:
        normed = torch.empty_like(hyper_input)
        normed_arg = normed
        stride_bm = normed.stride(0)
    else:
        normed = None
        normed_arg = hyper_input
        stride_bm = 0

    out, combined_x, normed, gate_part = _hc_norm_mix_prefill_v2(
        hyper_input,
        norm_w,
        eps,
        w_down,
        s_down,
        w_up,
        s_up,
        hc,
        hs,
        has_combine,
        has_inject,
        need_normed,
        y_comb,
        gate_in,
        combined_x,
        stride_ym,
        stride_xom,
        w_inj,
        gate_part,
        normed,
        normed_arg,
        stride_bm,
        aux_out=aux_out,
        shared_combine=shared_combine,
    )
    if has_combine or has_inject:
        return out, combined_x, normed, gate_part
    return out, normed


_PREWARMED_HC_KEYS: set[tuple[int, int, int, int]] = set()


def _fast_prewarm_enabled() -> bool:
    return os.environ.get("QUASAR_FAST_PREWARM", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def prewarm(
    device: torch.device,
    *,
    hidden_size: int,
    hc_count: int = 4,
    hc_lowrank: int = 0,
    with_aux: bool = False,
) -> list[str]:
    """Prewarm eager M < 1536 Triton specializations of HC Prefill v3 at startup.

    Covers both Split-K sub_splits=2 (M<=512) and sub_splits=1 (513..1535) with
    combine=False/True, inject=True, and optional DFlash2 aux_out so cold-Triton
    first-hit C4/C8 eager prefills never stall mid-serving (<4 MiB transient).
    """
    if (
        not prefill_hc_fp8_enabled()
        or not prefill_hc_v3_enabled()
        or not torch.cuda.is_available()
        or device.type != "cuda"
        or torch.cuda.is_current_stream_capturing()
    ):
        return []
    if torch.cuda.get_device_capability(device) != (12, 0):
        return []
    hs = int(hidden_size or 0)
    hc = int(hc_count or 4)
    R = int(hc_lowrank or 0)
    if hs <= 0 or hc != 4 or R <= 0 or (hs % 128 != 0) or (R % 64 != 0):
        return []
    aux_active = bool(with_aux and prefill_hc_dflash_aux_enabled())
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, hs, R, int(aux_active))
    if key in _PREWARMED_HC_KEYS:
        return []

    cache_tag = f"hc_mix_prefill_hs{hs}_r{R}_aux{int(aux_active)}"
    cache_fp = f"v=1|hs={hs}|hc={hc}|r={R}|aux={int(aux_active)}|pdl={int(bool(PDL))}"
    fast_prewarm = _fast_prewarm_enabled()
    _wg_cache = None
    cache_hit = False
    if fast_prewarm:
        try:
            from quasar.kernels import wide_gemm as _wg_cache

            cache_hit = _wg_cache.is_prewarm_cache_valid(
                device, cache_tag, fingerprint=cache_fp
            )
            if not cache_hit and not aux_active:
                # aux=1 compiles a strict superset of aux=0 specializations.
                sup_tag = f"hc_mix_prefill_hs{hs}_r{R}_aux1"
                sup_fp = f"v=1|hs={hs}|hc={hc}|r={R}|aux=1|pdl={int(bool(PDL))}"
                cache_hit = _wg_cache.is_prewarm_cache_valid(
                    device, sup_tag, fingerprint=sup_fp
                )
        except Exception:
            _wg_cache = None
            cache_hit = False

    # Even when QUASAR_FAST_PREWARM=1 hits a valid disk cache, still execute the
    # tiny M=65/128 dummy launches (ZERO Triton compilation — disk cache hit!) so
    # Triton calls cuModuleLoadData to make all `.cubin`s GPU-resident BEFORE KV
    # pool allocation and serving start (eliminating post-startup low-VRAM Triton
    # warnings and live C2 TTFT spikes).
    import time

    t0 = time.perf_counter()
    warmed: list[str] = []
    K = hc * hs
    norm_w = torch.zeros((K,), dtype=torch.bfloat16, device=device)
    w_down = torch.zeros((R, K), dtype=torch.float8_e4m3fn, device=device)
    s_down = torch.ones((R,), dtype=torch.float32, device=device)
    w_up = torch.zeros((K, R), dtype=torch.float8_e4m3fn, device=device)
    s_up = torch.ones((K,), dtype=torch.float32, device=device)
    inject_w = torch.zeros((hc, K), dtype=torch.bfloat16, device=device)
    try:
        # Warm ALL reachable HC Prefill v3 Triton constexpr specializations using tiny
        # transient tensors (< 4 MiB peak) so neither eager C4/C8 chunks nor 16K Agent
        # Turn-1 prefills (including M>=1536/3072 fused_raw, non-div-64 EVEN_M=False,
        # and ZenMoE deferred shared_combine HAS_SHARED=True) incur mid-serving JIT stalls.
        prewarm_plans = [
            # (m_val, ref_m_for_cfg, label)
            (128, 128, "sk2_even"),
            (65, 128, "sk2_odd"),
            (128, 640, "sk1_even"),
            (65, 640, "sk1_odd"),
            (128, 2048, "raw1536_even"),
            (65, 2048, "raw1536_odd"),
            (128, 4096, "raw3072_even"),
            (65, 4096, "raw3072_odd"),
        ]
        for m_val, ref_m, label in prewarm_plans:
            hi = torch.zeros((m_val, K), dtype=torch.bfloat16, device=device)
            blk = torch.zeros((m_val, hs), dtype=torch.bfloat16, device=device)
            gate = torch.zeros((m_val, hc, hc), dtype=torch.float32, device=device)
            shared_g = torch.ones((m_val,), dtype=torch.float32, device=device)
            cfg_no_comb = _default_v3_cfg(ref_m, hs, R, has_combine=False)
            cfg_comb = _default_v3_cfg(ref_m, hs, R, has_combine=True)
            # combine=False, inject=True
            hc_norm_mix_prefill_v3_run(
                hi, norm_w, 1e-6, w_down, s_down, w_up, s_up,
                hc=hc, hs=hs, inject_w=inject_w, combine=None, cfg=cfg_no_comb,
            )
            # combine=True, inject=True, HAS_SHARED=False
            hc_norm_mix_prefill_v3_run(
                hi, norm_w, 1e-6, w_down, s_down, w_up, s_up,
                hc=hc, hs=hs, inject_w=inject_w, combine=(blk, gate), cfg=cfg_comb,
            )
            # combine=True, inject=True, HAS_SHARED=True (ZenMoE deferred shared_g_out)
            hc_norm_mix_prefill_v3_run(
                hi, norm_w, 1e-6, w_down, s_down, w_up, s_up,
                hc=hc, hs=hs, inject_w=inject_w, combine=(blk, gate),
                shared_combine=(blk, shared_g), cfg=cfg_comb,
            )
            if with_aux and prefill_hc_dflash_aux_enabled():
                aux = torch.empty((m_val, hs), dtype=torch.bfloat16, device=device)
                hc_norm_mix_prefill_v3_run(
                    hi, norm_w, 1e-6, w_down, s_down, w_up, s_up,
                    hc=hc, hs=hs, inject_w=inject_w, combine=(blk, gate),
                    aux_out=aux, cfg=cfg_comb,
                )
                hc_norm_mix_prefill_v3_run(
                    hi, norm_w, 1e-6, w_down, s_down, w_up, s_up,
                    hc=hc, hs=hs, inject_w=inject_w, combine=(blk, gate),
                    aux_out=aux, shared_combine=(blk, shared_g), cfg=cfg_comb,
                )
            warmed.append(label)
        torch.cuda.synchronize(device)
        _PREWARMED_HC_KEYS.add(key)
        if cache_hit:
            import logging

            logging.getLogger(__name__).info(
                "Quasar: preloaded cached hc_mix_prefill Triton cubins in %.0f ms "
                "(QUASAR_FAST_PREWARM=1, hs=%d, R=%d, aux=%s, plans=%d)",
                (time.perf_counter() - t0) * 1e3,
                hs,
                R,
                aux_active,
                len(warmed),
            )
        elif fast_prewarm and warmed:
            if _wg_cache is None:
                try:
                    from quasar.kernels import wide_gemm as _wg_cache
                except Exception:
                    _wg_cache = None
            if _wg_cache is not None:
                _wg_cache.mark_prewarm_cache_valid(
                    device, cache_tag, fingerprint=cache_fp
                )
    finally:
        del norm_w, w_down, s_down, w_up, s_up, inject_w
    return warmed
