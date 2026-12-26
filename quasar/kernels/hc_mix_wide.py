"""Zero-Dead-Zone SM120 HC MIX2 with FP8 (E4M3, fp32 per-output-row scale) mix weights for 1..255 rows.

Eliminates the M=65..255 dead zone between decode HC MIX2 (1..64) and prefill FP8-TC (>=256),
and upgrades M=1..255 (especially C4/C8/C16 verify M=17..255) with SM120 FP16-MMA + Zero-Atomic
Split-K:
  * Hardware 1-op FP8->FP16 unpack (`w.to(tl.float16)` -> `cvt.rn.f16x2.e4m3x2`) + native FP16
    Tensor Core MMA (with FP32 `[-65504, 65504]` outlier clamping on BF16/FP32 activations),
    eliminating the 4-op `e4m3->f16->f32->bf16` dequant bottleneck (`QUASAR_HC_WIDE_FP16_MMA=1`).
  * Zero-atomic L2-resident Split-K down projection + fused Reduce-Scale-SiLU kernel writing
    compact FP16 activations `t_act[M, R]` (`QUASAR_HC_WIDE_ZERO_ATOMIC=1`):
      - Eliminates 16..48-way global `tl.atomic_add` contention on `t_raw` (100% deterministic).
      - Skips K0 `t_raw` zeroing (`zero_span=0`).
      - Computes `s_down * inv_hc` + `silu` ONCE instead of 64..192x redundantly across K2 J-blocks,
        and cuts K2 `t` load bandwidth in half (FP16 vs FP32) with zero SFU ops in K2's R-loop.
  * Preserves full K0 boundary fusion (`combine` + `inject`, both partial `[M, HC, HC]` and
    reduced `[M, HC]` gates) and 100% CUDA Graph capture safety (zero persistent global scratch
    allocations inside capture).
  * Legacy BF16-MMA + atomic baseline remains cleanly selectable via
    `QUASAR_HC_WIDE_FP16_MMA=0 QUASAR_HC_WIDE_ZERO_ATOMIC=0` (or per-call kwargs) for A/B testing.

Cold-L2 RTX PRO 6000 (SM120, 208 MiB flush) previous BF16-MMA atomic baseline latency:
  * Qwen3.8 (4, 2560, 320):
      M=96:  98.3 -> 22.5 us (4.36x vs fallback, 1.96x vs FP8-TC prefill)
      M=128: 102.4 -> 23.6 us (4.35x vs fallback, 2.00x vs FP8-TC prefill)
      M=192: 110.6 -> 33.8 us (3.27x vs fallback, 1.49x vs FP8-TC prefill)
      M=255: 120.8 -> 41.0 us (2.95x vs fallback, 1.25x vs FP8-TC prefill)
  * Qwen4-35B (4, 2048, 256):
      M=96:  81.9 -> 20.5 us (4.00x vs fallback, 1.80x vs FP8-TC prefill)
      M=128: 84.0 -> 21.5 us (3.90x vs fallback, 1.81x vs FP8-TC prefill)
"""
from __future__ import annotations

import os

import triton
import triton.language as tl
import torch

from quasar.kernels._pdl import _HAS_GDC, pdl_trigger, pdl_wait
from quasar.kernels.hc_mix2_triton import (
    _hc_branch_stats_kernel,
    _hc_branch_stats_row_aux_kernel,
    _hc_down_kernel,
    _hc_up_kernel,
    _try_hc_boundary_cuda,
    _STATS_BLOCK,
    _STATS_WARPS,
)

MAX_ROWS = 255
_SINGLE_TILE_MAX_ROWS = 64
_CUDA_WIDE_MAX_ROWS = 128


def hc_cuda_wide_enabled(rows: int = 0, hs: int = 0, has_aux: bool = False) -> bool:
    """Route empirically winning M=17..128 HC boundaries to SM120 AOT CUDA PDL kernels.

    RTX PRO 6000 (SM120) 208 MiB Cold-L2 Graph-PDL A/B gating (zero regressions):
      - Aux=Y (5L DFlash2 capture): ALL 4 architectures x M=1..128 win 1.125x-1.556x (24/24).
      - Aux=N:
          * H=2560 (Qwen3.8):   M <= 96 (M=24 1.208x, M=32 1.125x, M=64 1.100x; M=128 -> Triton)
          * H=2048 (Qwen4-35B): M <= 32 (M=24 1.333x, M=32 1.143x; M>=48 -> Triton)
          * H=3072 (Day-0):     M <= 32 (M=24 1.250x, M=32 1.111x; M>=48 -> Triton)
          * H=4096 (Day-0):     M <= 24 (M=24 1.091x; M>=32 -> Triton)
      - Set QUASAR_HC_CUDA_WIDE=force to bypass the empirical cutoff for full-range A/B.
    """
    raw = os.environ.get("QUASAR_HC_CUDA_WIDE", "1").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw == "force" or rows <= 0 or hs <= 0:
        return True
    if has_aux:
        return rows <= _CUDA_WIDE_MAX_ROWS
    if hs == 2560:
        return rows <= 96
    if hs in (2048, 3072):
        return rows <= 32
    if hs == 4096:
        return rows <= 24
    return rows <= 16


def fp16_mma_enabled() -> bool:
    return os.environ.get("QUASAR_HC_WIDE_FP16_MMA", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def hc_wide_v2_enabled() -> bool:
    """SM120 188-SM wave-aligned V2 geometry + early PDL overlap (1-flag A/B vs v0.33.0)."""
    return os.environ.get("QUASAR_HC_WIDE_V2", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def hc_wide_pdl_enabled(use_pdl: bool) -> bool:
    """Resolve Triton PDL for hc_mix_wide; QUASAR_HC_WIDE_PDL overrides caller when set."""
    if not _HAS_GDC:
        return False
    raw = os.environ.get("QUASAR_HC_WIDE_PDL", "").strip().lower()
    if raw:
        return raw not in ("0", "false", "no", "off")
    return bool(use_pdl)


def zero_atomic_enabled(rows: int = 0, hs: int = 0) -> bool:
    raw = os.environ.get("QUASAR_HC_WIDE_ZERO_ATOMIC", "").strip().lower()
    if raw:
        return raw not in ("0", "false", "no", "off")
    # Empirical SM120 Cold-L2 Graph A/B (RTX PRO 6000, 208 MiB flush):
    # Zero-atomic Split-K + pre-activated FP16 t_act beats fp16_atomic at large M>=192
    # on H>=2560 (Qwen3.8 M=255: 1.10x/-0.39ms; Qwen4-Next M=192..255: 1.10x..1.14x/-0.42..-0.79ms),
    # whereas at M<192 or H<=2048 the 3rd launch costs ~2-4 us so fp16_atomic wins (1.06x..1.32x).
    return rows >= 192 and hs >= 2560


# Geometry per row bucket for legacy 1..64 rows (single M-tile, padded ROWS = 16/32/64).
GEOM = {
    16: dict(down=(64, 128, 4, 8, 4), up=(16, 64, 4, 4)),
    32: dict(down=(64, 128, 4, 4, 4), up=(16, 64, 4, 4)),
    64: dict(down=(32, 128, 2, 8, 2), up=(16, 32, 8, 4)),
}
PENNY_GEOM = dict(down=(64, 128, 4, 8, 4), up=(16, 64, 4, 4))

# Geometry for M-tiled atomic W8A16 (used when zero_atomic=False):
# down = (BLOCK_M, BLOCK_N, BLOCK_K, BLOCK_G, warps, stages)
# up   = (BLOCK_M, BLOCK_J, BLOCK_R, warps, stages)
MTILE_GEOM_DEFAULT = dict(
    down=(32, 64, 128, 4, 4, 3),
    up=(32, 32, 64, 4, 3),
)
MTILE_GEOM_WIDE_LARGE = dict(
    down=(64, 64, 128, 4, 4, 3),
    up=(64, 32, 64, 8, 3),
)
MTILE_GEOM_ATOMIC_SMALL = dict(
    down=(32, 64, 128, 4, 4, 3),
    up=(32, 16, 64, 4, 3),
)

# Empirically pruned on RTX PRO 6000 (SM120) 208 MiB Cold-L2 A/B (V1 vs V2):
# Retain ONLY proven winners; all other (hs, row_bucket) pairs stay on V1 (zero regressions).
#   - (2560, 32): 1.111x @ M=24 (-0.197 ms/96L on Qwen3.8 C4!), 1.002x @ M=32
#   - (4096, 32): 1.014x @ M=32 (-0.035 ms/96L on Day-0 H=4096)
#   - (4096, 128): 1.035x @ M=128 (-0.174 ms/96L on Day-0 H=4096)
MTILE_GEOM_V2 = {
    (2560, 32): dict(down=(32, 32, 128, 5, 4, 4), up=(32, 16, 64, 4, 4)),
    (4096, 32): dict(down=(32, 64, 128, 8, 4, 4), up=(32, 32, 64, 4, 4)),
    (4096, 128): dict(down=(64, 64, 128, 16, 4, 3), up=(64, 32, 64, 8, 3)),
}

# Geometry for Zero-Atomic Split-K + Fused Reduce-SiLU across M=1..255 (188-SM SM120 wave-aligned):
# down = (BLOCK_M, BLOCK_N, BLOCK_K, SPLIT_K, warps, stages)
# red  = (RED_BM, RED_BN, warps)
# up   = (BLOCK_M, BLOCK_J, BLOCK_R, warps, stages)
ZERO_ATOMIC_GEOM = {
    32: dict(
        down=(32, 32, 128, 16, 4, 3),
        red=(4, 64, 4),
        up=(32, 16, 64, 4, 3),
    ),
    48: dict(
        down=(16, 64, 128, 8, 4, 3),
        red=(4, 64, 4),
        up=(16, 32, 64, 4, 3),
    ),
    64: dict(
        down=(32, 64, 128, 16, 4, 3),
        red=(4, 64, 4),
        up=(32, 32, 64, 4, 3),
    ),
    128: dict(
        down=(32, 64, 128, 8, 4, 3),
        red=(4, 64, 4),
        up=(32, 32, 64, 4, 3),
    ),
    255: dict(
        down=(64, 64, 128, 8, 4, 3),
        red=(8, 64, 4),
        up=(64, 32, 64, 8, 3),
    ),
}


@triton.jit
def _hc_down_mtile_kernel(
    w_down_ptr,
    normed_ptr,
    t_out_ptr,
    s_down_ptr,
    num_rows,
    K,
    LOWRANK,
    stride_pk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_G: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    FP16_MMA: tl.constexpr = False,
    USE_ATOMIC: tl.constexpr = True,
    SPLIT_K: tl.constexpr = 1,
    EVEN_M: tl.constexpr = False,
    EVEN_N: tl.constexpr = False,
    EVEN_K: tl.constexpr = True,
    EVICT_W: tl.constexpr = False,
):
    mb = tl.program_id(0)
    if USE_ATOMIC:
        kg = tl.program_id(1)
        nb = tl.program_id(2)
        k_start = kg * (BLOCK_K * BLOCK_G)
        my_tiles = BLOCK_G
    else:
        nb = tl.program_id(1)
        pid_k = tl.program_id(2)
        k_tiles = tl.cdiv(K, BLOCK_K)
        base_tiles = k_tiles // SPLIT_K
        rem_tiles = k_tiles % SPLIT_K
        my_tiles = base_tiles + tl.where(pid_k < rem_tiles, 1, 0)
        start_tile = pid_k * base_tiles + tl.minimum(pid_k, rem_tiles)
        k_start = start_tile * BLOCK_K

    offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    m64 = offs_m.to(tl.int64)
    if not EVEN_M:
        mask_m = offs_m < num_rows
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)
    n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    n64 = n.to(tl.int64)
    if not EVEN_N:
        mask_n = n < LOWRANK

    normed_rows = normed_ptr + m64[:, None] * K
    w_rows = w_down_ptr + n64[:, None] * K

    # Preload static per-output-row weight scale before waiting on K0 via PDL.
    if USE_PDL and USE_ATOMIC:
        if EVEN_N:
            s_dn = tl.load(s_down_ptr + n, eviction_policy="evict_last")
        else:
            s_dn = tl.load(s_down_ptr + n, mask=mask_n, other=0.0, eviction_policy="evict_last")

    pdl_wait(USE_PDL)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for step in tl.range(0, my_tiles, num_stages=NUM_STAGES):
        kk = k_start + step * BLOCK_K + offs_k
        if EVEN_K:
            if EVEN_M:
                normed = tl.load(normed_rows + kk[None, :], eviction_policy="evict_last")
            else:
                normed = tl.load(
                    normed_rows + kk[None, :],
                    mask=mask_m[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                )
            if EVICT_W:
                if EVEN_N:
                    w_down = tl.load(w_rows + kk[None, :], eviction_policy="evict_first")
                else:
                    w_down = tl.load(
                        w_rows + kk[None, :],
                        mask=mask_n[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
            else:
                if EVEN_N:
                    w_down = tl.load(w_rows + kk[None, :])
                else:
                    w_down = tl.load(w_rows + kk[None, :], mask=mask_n[:, None], other=0.0)
        else:
            mask_k = kk < K
            if EVEN_M:
                normed = tl.load(
                    normed_rows + kk[None, :],
                    mask=mask_k[None, :],
                    other=0.0,
                    eviction_policy="evict_last",
                )
            else:
                normed = tl.load(
                    normed_rows + kk[None, :],
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                    eviction_policy="evict_last",
                )
            if EVICT_W:
                if EVEN_N:
                    w_down = tl.load(
                        w_rows + kk[None, :],
                        mask=mask_k[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                else:
                    w_down = tl.load(
                        w_rows + kk[None, :],
                        mask=mask_n[:, None] & mask_k[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
            else:
                if EVEN_N:
                    w_down = tl.load(w_rows + kk[None, :], mask=mask_k[None, :], other=0.0)
                else:
                    w_down = tl.load(
                        w_rows + kk[None, :],
                        mask=mask_n[:, None] & mask_k[None, :],
                        other=0.0,
                    )
        if FP16_MMA:
            # SM120: fp8e4nv -> fp16 lowers to hardware 1-op cvt.rn.f16x2.e4m3x2,
            # whereas fp8e4nv -> bf16 lowers to a 4-op e4m3->f16->f32->bf16 sequence.
            # Clamp BF16 activations in FP32 to [-65504, 65504] before FP16 cast so
            # outlier activations never produce Inf/NaN.
            x_f16 = tl.clamp(normed.to(tl.float32), -65504.0, 65504.0).to(tl.float16)
            w_f16 = w_down.to(tl.float16)
            acc = tl.dot(x_f16, tl.trans(w_f16), acc, out_dtype=tl.float32)
        else:
            acc = tl.dot(normed, tl.trans(w_down.to(tl.bfloat16)), acc, out_dtype=tl.float32)

    # K-loop reads are complete; trigger dependent grid early so K2 / reduce starts
    # scheduling onto idle SMs & preloading static scales while we drain global writes.
    # Dependent kernel's gdc_wait blocks until all K1 CTAs finish and commit writes.
    pdl_trigger(USE_PDL)
    if USE_ATOMIC:
        if not USE_PDL:
            if EVEN_N:
                s_dn = tl.load(s_down_ptr + n, eviction_policy="evict_last")
            else:
                s_dn = tl.load(s_down_ptr + n, mask=mask_n, other=0.0, eviction_policy="evict_last")
        acc = acc * s_dn[None, :]
        dst = t_out_ptr + m64[:, None] * LOWRANK + n[None, :]
        if EVEN_M and EVEN_N:
            tl.atomic_add(dst, acc, sem="relaxed", scope="gpu")
        elif EVEN_M:
            tl.atomic_add(dst, acc, mask=mask_n[None, :], sem="relaxed", scope="gpu")
        elif EVEN_N:
            tl.atomic_add(dst, acc, mask=mask_m[:, None], sem="relaxed", scope="gpu")
        else:
            tl.atomic_add(dst, acc, mask=mask_m[:, None] & mask_n[None, :], sem="relaxed", scope="gpu")
    else:
        pk64 = tl.program_id(2).to(tl.int64)
        dst = t_out_ptr + pk64 * stride_pk + m64[:, None] * LOWRANK + n[None, :]
        if EVEN_M and EVEN_N:
            tl.store(dst, acc)
        elif EVEN_M:
            tl.store(dst, acc, mask=mask_n[None, :])
        elif EVEN_N:
            tl.store(dst, acc, mask=mask_m[:, None])
        else:
            tl.store(dst, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _hc_down_reduce_silu_kernel(
    t_part_ptr,
    s_down_ptr,
    t_act_ptr,
    num_rows,
    LOWRANK,
    stride_pk,
    inv_hc,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_R: tl.constexpr,
    OUT_FP16: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Zero-atomic L2-resident Split-K FP32 reduce + s_down scale + SiLU + FP16/BF16 store."""
    pid_m = tl.program_id(0)
    pid_r = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_r = pid_r * BLOCK_R + tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_R), BLOCK_R), BLOCK_R)
    if not EVEN_M:
        mask_m = offs_m < num_rows
    if not EVEN_R:
        mask_r = offs_r < LOWRANK

    # Preload static per-channel scale before waiting on producer split-K down GEMM via PDL.
    if EVEN_R:
        s_dn = tl.load(s_down_ptr + offs_r, eviction_policy="evict_last")
    else:
        s_dn = tl.load(s_down_ptr + offs_r, mask=mask_r, other=0.0, eviction_policy="evict_last")

    pdl_wait(USE_PDL)
    m64 = offs_m.to(tl.int64)
    base_off = m64[:, None] * LOWRANK + offs_r[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        p_ptr = t_part_ptr + tl.full((), sk, tl.int64) * stride_pk + base_off
        if EVEN_M and EVEN_R:
            acc += tl.load(p_ptr, eviction_policy="evict_first")
        elif EVEN_M:
            acc += tl.load(p_ptr, mask=mask_r[None, :], other=0.0, eviction_policy="evict_first")
        elif EVEN_R:
            acc += tl.load(p_ptr, mask=mask_m[:, None], other=0.0, eviction_policy="evict_first")
        else:
            acc += tl.load(p_ptr, mask=mask_m[:, None] & mask_r[None, :], other=0.0, eviction_policy="evict_first")

    a = (acc * s_dn[None, :]) * inv_hc
    t = a * tl.sigmoid(a)
    if OUT_FP16:
        t_out = tl.clamp(t, -65504.0, 65504.0).to(tl.float16)
    else:
        t_out = t.to(t_act_ptr.dtype.element_ty)

    pdl_trigger(USE_PDL)
    dst = t_act_ptr + base_off
    if EVEN_M and EVEN_R:
        tl.store(dst, t_out, eviction_policy="evict_last")
    elif EVEN_M:
        tl.store(dst, t_out, mask=mask_r[None, :], eviction_policy="evict_last")
    elif EVEN_R:
        tl.store(dst, t_out, mask=mask_m[:, None], eviction_policy="evict_last")
    else:
        tl.store(dst, t_out, mask=mask_m[:, None] & mask_r[None, :], eviction_policy="evict_last")


@triton.jit
def _hc_up_mtile_kernel(
    normed_ptr,
    w_up_ptr,
    t_raw_ptr,
    out_ptr,
    s_up_ptr,
    num_rows,
    K,
    HS,
    LOWRANK,
    inv_hc,
    BLOCK_M: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    FP16_MMA: tl.constexpr = False,
    PREACT_T: tl.constexpr = False,
    EVEN_M: tl.constexpr = False,
    EVEN_J: tl.constexpr = False,
    EVEN_R: tl.constexpr = False,
    EVICT_W: tl.constexpr = False,
):
    mb = tl.program_id(0)
    jb = tl.program_id(1)
    offs_m = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    m64 = offs_m.to(tl.int64)
    if not EVEN_M:
        mask_m = offs_m < num_rows
    offs_j = tl.arange(0, BLOCK_J)
    offs_c = tl.arange(0, HC)
    j = jb * BLOCK_J + offs_j
    if not EVEN_J:
        mask_j = j < HS
    cj = tl.reshape(offs_c[:, None] * HS + j[None, :], (HC * BLOCK_J,))
    cj64 = cj.to(tl.int64)
    if not EVEN_J:
        mask_cj = tl.reshape(
            tl.broadcast_to(mask_j[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,)
        )

    t_rows = t_raw_ptr + m64[:, None] * LOWRANK
    w_rows = w_up_ptr + cj64[:, None] * LOWRANK
    offs_r = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_R), BLOCK_R), BLOCK_R)

    # Preload static per-output-row scale before waiting on K1 / K_red via PDL.
    if USE_PDL:
        if EVEN_J:
            s_up = tl.load(s_up_ptr + cj64, eviction_policy="evict_last")
        else:
            s_up = tl.load(s_up_ptr + cj64, mask=mask_cj, other=0.0, eviction_policy="evict_last")

    pdl_wait(USE_PDL)
    acc = tl.zeros((BLOCK_M, HC * BLOCK_J), dtype=tl.float32)
    for r0 in tl.range(0, LOWRANK, BLOCK_R, num_stages=NUM_STAGES):
        r = r0 + offs_r
        if EVEN_R:
            if EVEN_M:
                t_in = tl.load(t_rows + r[None, :], eviction_policy="evict_last")
            else:
                t_in = tl.load(
                    t_rows + r[None, :],
                    mask=mask_m[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                )
            if EVICT_W:
                if EVEN_J:
                    w = tl.load(w_rows + r[None, :], eviction_policy="evict_first")
                else:
                    w = tl.load(
                        w_rows + r[None, :],
                        mask=mask_cj[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
            else:
                if EVEN_J:
                    w = tl.load(w_rows + r[None, :])
                else:
                    w = tl.load(w_rows + r[None, :], mask=mask_cj[:, None], other=0.0)
        else:
            mask_r = r < LOWRANK
            if EVEN_M:
                t_in = tl.load(
                    t_rows + r[None, :],
                    mask=mask_r[None, :],
                    other=0.0,
                    eviction_policy="evict_last",
                )
            else:
                t_in = tl.load(
                    t_rows + r[None, :],
                    mask=mask_m[:, None] & mask_r[None, :],
                    other=0.0,
                    eviction_policy="evict_last",
                )
            if EVICT_W:
                if EVEN_J:
                    w = tl.load(
                        w_rows + r[None, :],
                        mask=mask_r[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                else:
                    w = tl.load(
                        w_rows + r[None, :],
                        mask=mask_cj[:, None] & mask_r[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
            else:
                if EVEN_J:
                    w = tl.load(w_rows + r[None, :], mask=mask_r[None, :], other=0.0)
                else:
                    w = tl.load(
                        w_rows + r[None, :],
                        mask=mask_cj[:, None] & mask_r[None, :],
                        other=0.0,
                    )
        if PREACT_T:
            t = t_in
        else:
            a = t_in * inv_hc
            t_f = a * tl.sigmoid(a)
            if FP16_MMA:
                t = tl.clamp(t_f, -65504.0, 65504.0).to(tl.float16)
            else:
                t = t_f.to(out_ptr.dtype.element_ty)
        if FP16_MMA:
            acc = tl.dot(t, tl.trans(w.to(tl.float16)), acc, out_dtype=tl.float32)
        else:
            acc = tl.dot(t, tl.trans(w.to(tl.bfloat16)), acc, out_dtype=tl.float32)

    # Trigger downstream projection (e.g. qkv_proj / gate_up_proj) early so it starts
    # streaming weights onto idle SMs while K2 finishes sigmoid-gate + final store.
    pdl_trigger(USE_PDL)
    if not USE_PDL:
        if EVEN_J:
            s_up = tl.load(s_up_ptr + cj64, eviction_policy="evict_last")
        else:
            s_up = tl.load(s_up_ptr + cj64, mask=mask_cj, other=0.0, eviction_policy="evict_last")
    acc = acc * s_up[None, :]
    gate = tl.sigmoid(tl.reshape(acc, (BLOCK_M, HC, BLOCK_J)))
    xg_ptrs = (
        normed_ptr
        + m64[:, None, None] * K
        + offs_c[None, :, None] * HS
        + j[None, None, :]
    )
    if EVEN_M and EVEN_J:
        xg = tl.load(xg_ptrs).to(tl.float32)
    elif EVEN_M:
        xg = tl.load(xg_ptrs, mask=mask_j[None, None, :], other=0.0).to(tl.float32)
    elif EVEN_J:
        xg = tl.load(xg_ptrs, mask=mask_m[:, None, None], other=0.0).to(tl.float32)
    else:
        xg = tl.load(
            xg_ptrs,
            mask=mask_m[:, None, None] & mask_j[None, None, :],
            other=0.0,
        ).to(tl.float32)
    out = tl.sum(gate * xg, axis=1) * inv_hc
    out_ptrs = out_ptr + m64[:, None] * HS + j[None, :]
    if EVEN_M and EVEN_J:
        tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty))
    elif EVEN_M:
        tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=mask_j[None, :])
    elif EVEN_J:
        tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=mask_m[:, None])
    else:
        tl.store(
            out_ptrs,
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_j[None, :],
        )


def rows_bucket(rows: int) -> int:
    if rows <= 16:
        return 16
    if rows <= 32:
        return 32
    if rows <= 64:
        return 64
    if rows <= 128:
        return 128
    if rows <= 192:
        return 192
    return 255


def _mtile_geom(rows: int, hs: int) -> dict:
    if rows <= 32:
        return MTILE_GEOM_ATOMIC_SMALL
    if rows > 192 and hs > 2048:
        return MTILE_GEOM_WIDE_LARGE
    return MTILE_GEOM_DEFAULT


def _mtile_geom_v2(rows: int, hs: int, lowrank: int, k: int) -> dict:
    if rows <= 32:
        bucket = 32
    elif rows <= 64:
        bucket = 64
    elif rows <= 128:
        bucket = 128
    else:
        return MTILE_GEOM_WIDE_LARGE
    cand = MTILE_GEOM_V2.get((hs, bucket))
    if cand is not None:
        _, bn, bk, bg, _, _ = cand["down"]
        _, bj, _, _, _ = cand["up"]
        if k % (bk * bg) == 0 and lowrank % bn == 0 and hs % bj == 0:
            return cand
    return _mtile_geom(rows, hs)


def _zero_atomic_geom(rows: int, hs: int, v2: bool = False) -> dict:
    if rows <= 32:
        return ZERO_ATOMIC_GEOM[32]
    if rows <= 48:
        return ZERO_ATOMIC_GEOM[48]
    if rows <= 64:
        return ZERO_ATOMIC_GEOM[64]
    if rows <= 128:
        return ZERO_ATOMIC_GEOM[128]
    if v2 and hs == 3072:
        return dict(down=(64, 64, 128, 6, 4, 3), red=(8, 64, 4), up=(64, 32, 64, 8, 3))
    if v2 and hs == 4096:
        return dict(down=(64, 64, 128, 4, 4, 3), red=(8, 64, 4), up=(64, 32, 64, 8, 3))
    return ZERO_ATOMIC_GEOM[255]


_SEEN = set()


def hc_norm_mix2_wide(
    x,
    norm_w,
    eps,
    w_down,
    w_up,
    s_down,
    s_up,
    hc=4,
    hs=2560,
    geom=None,
    use_pdl=False,
    inject_w=None,
    combine=None,
    x_out=None,
    aux_out=None,
    *,
    fp16_mma=None,
    zero_atomic=None,
    use_cuda=None,
):
    boundary_mode = inject_w is not None or combine is not None
    rows, k = x.shape
    lowrank = w_down.shape[0]
    raw_pdl_env = os.environ.get("QUASAR_HC_WIDE_PDL", "").strip().lower()
    cuda_pdl = (
        raw_pdl_env not in ("0", "false", "no", "off") if raw_pdl_env else bool(use_pdl)
    )
    want_cuda = (
        (
            hc_cuda_wide_enabled(rows=rows, hs=hs, has_aux=(aux_out is not None))
            and geom is None
            and fp16_mma is None
            and zero_atomic is None
        )
        if use_cuda is None
        else bool(use_cuda)
    )
    if want_cuda and 1 <= rows <= _CUDA_WIDE_MAX_ROWS and k == hc * hs:
        cuda_res = _try_hc_boundary_cuda(
            x,
            norm_w,
            eps,
            w_down,
            w_up,
            s_down,
            s_up,
            hc,
            hs,
            lowrank,
            inject_w,
            combine,
            x_out,
            boundary_mode,
            aux_out=aux_out,
            max_rows=_CUDA_WIDE_MAX_ROWS,
            use_pdl_override=cuda_pdl,
        )
        if cuda_res is not None:
            if (rows, hs, "cuda_wide", cuda_pdl) not in _SEEN:
                _SEEN.add((rows, hs, "cuda_wide", cuda_pdl))
                import logging

                logging.getLogger(__name__).info(
                    "Quasar HC MIX2 wide: rows=%d hs=%d mode=cuda_wide pdl=%s",
                    rows,
                    hs,
                    cuda_pdl,
                )
            return cuda_res
    use_fp16_mma = fp16_mma_enabled() if fp16_mma is None else bool(fp16_mma)
    use_zero_atomic = (
        zero_atomic_enabled(rows, hs) if zero_atomic is None else bool(zero_atomic)
    )
    use_v2 = hc_wide_v2_enabled()
    use_pdl = hc_wide_pdl_enabled(use_pdl)
    use_mtile = rows > _SINGLE_TILE_MAX_ROWS or use_zero_atomic or use_fp16_mma
    if (rows, hs, use_fp16_mma, use_zero_atomic, use_v2, use_pdl) not in _SEEN:
        _SEEN.add((rows, hs, use_fp16_mma, use_zero_atomic, use_v2, use_pdl))
        import logging

        logging.getLogger(__name__).info(
            "Quasar HC MIX2 wide: rows=%d hs=%d bucket=%d mode=%s fp16_mma=%s zero_atomic=%s v2=%s pdl=%s",
            rows,
            hs,
            rows_bucket(rows),
            "mtile_za" if use_zero_atomic else ("mtile" if use_mtile else "single"),
            use_fp16_mma,
            use_zero_atomic,
            use_v2,
            use_pdl,
        )
    assert 1 <= rows <= MAX_ROWS and k == hc * hs
    lowrank = w_down.shape[0]
    mixed = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
    normed = torch.empty_like(x)
    if use_zero_atomic:
        t_raw = None
    elif use_mtile:
        t_raw = torch.empty((rows, lowrank), dtype=torch.float32, device=x.device)
    else:
        bucket = rows_bucket(rows)
        rp = max(16, bucket)
        t_raw = torch.empty((rp, lowrank), dtype=torch.float32, device=x.device)

    has_combine = combine is not None
    has_inject = inject_w is not None
    if has_combine:
        y_in, gate_in = combine
        y_in = y_in.contiguous()
        gate_in = gate_in.contiguous()
        gate_is_partial = gate_in.numel() == rows * hc * hc
        if x_out is None:
            x_out = torch.empty_like(x)
        combined_x = x_out
    else:
        y_in, gate_in, x_out = x, s_down, x
        gate_is_partial = True
        combined_x = x
    if has_inject:
        gate_part = torch.empty((rows, hc, hc), dtype=torch.float32, device=x.device)
        w_inj_arg = inject_w
    else:
        gate_part = None
        w_inj_arg = norm_w

    num_tasks = rows * hc
    zero_span = 0 if use_zero_atomic else rows * lowrank
    t_raw_k0 = s_down if use_zero_atomic else t_raw
    if aux_out is not None:
        zero_block = 64 if use_zero_atomic else max(64, triton.next_power_of_2(max(1, zero_span // rows)))
        _hc_branch_stats_row_aux_kernel[(rows,)](
            x,
            norm_w,
            normed,
            t_raw_k0,
            y_in,
            gate_in,
            x_out,
            w_inj_arg,
            gate_part if has_inject else s_down,
            aux_out,
            aux_out.stride(0),
            rows,
            zero_span,
            k,
            hs,
            eps,
            HC=hc,
            BLOCK_S=2048 if hs <= 2048 else _STATS_BLOCK,
            ZERO_BLOCK=zero_block,
            COMBINE=has_combine,
            HAS_INJECT=has_inject,
            GATE_PARTIAL=gate_is_partial,
            USE_PDL=use_pdl,
            launch_pdl=use_pdl,
            num_warps=_STATS_WARPS,
        )
    else:
        zero_block = 64 if use_zero_atomic else max(64, triton.next_power_of_2(max(1, zero_span // num_tasks)))
        _hc_branch_stats_kernel[(num_tasks,)](
            x,
            norm_w,
            normed,
            t_raw_k0,
            y_in,
            gate_in,
            x_out,
            w_inj_arg,
            gate_part if has_inject else s_down,
            num_tasks,
            zero_span,
            k,
            hs,
            eps,
            HC=hc,
            BLOCK_S=2048 if hs <= 2048 else _STATS_BLOCK,
            ZERO_BLOCK=zero_block,
            COMBINE=has_combine,
            HAS_INJECT=has_inject,
            GATE_PARTIAL=gate_is_partial,
            USE_PDL=use_pdl,
            launch_pdl=use_pdl,
            num_warps=_STATS_WARPS,
        )

    if use_zero_atomic:
        g = geom or _zero_atomic_geom(rows, hs, v2=use_v2)
        bm_d, bn, bk, split_k, dw, ds = g["down"]
        red_bm, red_bn, rw = g.get("red", (4 if rows <= 128 else 8, 64, 4))
        bm_u, bj, br, uw, us = g["up"]
        eff_split_k = min(max(1, int(split_k)), max(1, triton.cdiv(k, bk)))
        t_part = torch.empty((eff_split_k, rows, lowrank), dtype=torch.float32, device=x.device)
        t_act = torch.empty(
            (rows, lowrank),
            dtype=torch.float16 if use_fp16_mma else x.dtype,
            device=x.device,
        )
        grid_d = (triton.cdiv(rows, bm_d), triton.cdiv(lowrank, bn), eff_split_k)
        evict_w_d = bool(g.get("evict_w_d", grid_d[0] == 1))
        _hc_down_mtile_kernel[grid_d](
            w_down,
            normed,
            t_part,
            s_down,
            rows,
            k,
            lowrank,
            t_part.stride(0),
            BLOCK_M=bm_d,
            BLOCK_N=bn,
            BLOCK_K=bk,
            BLOCK_G=0,
            NUM_STAGES=ds,
            USE_PDL=use_pdl,
            FP16_MMA=use_fp16_mma,
            USE_ATOMIC=False,
            SPLIT_K=eff_split_k,
            EVEN_M=(rows % bm_d == 0),
            EVEN_N=(lowrank % bn == 0),
            EVEN_K=(k % bk == 0),
            EVICT_W=evict_w_d,
            launch_pdl=use_pdl,
            num_warps=dw,
        )
        _hc_down_reduce_silu_kernel[(triton.cdiv(rows, red_bm), triton.cdiv(lowrank, red_bn))](
            t_part,
            s_down,
            t_act,
            rows,
            lowrank,
            t_part.stride(0),
            1.0 / hc,
            SPLIT_K=eff_split_k,
            BLOCK_M=red_bm,
            BLOCK_R=red_bn,
            EVEN_M=(rows % red_bm == 0),
            EVEN_R=(lowrank % red_bn == 0),
            OUT_FP16=use_fp16_mma,
            USE_PDL=use_pdl,
            launch_pdl=use_pdl,
            num_warps=rw,
            num_stages=2,
        )
        grid_u = (triton.cdiv(rows, bm_u), triton.cdiv(hs, bj))
        evict_w_u = bool(g.get("evict_w_u", grid_u[0] == 1))
        _hc_up_mtile_kernel[grid_u](
            normed,
            w_up,
            t_act,
            mixed,
            s_up,
            rows,
            k,
            hs,
            lowrank,
            1.0 / hc,
            BLOCK_M=bm_u,
            HC=hc,
            BLOCK_J=bj,
            BLOCK_R=br,
            NUM_STAGES=us,
            USE_PDL=use_pdl,
            FP16_MMA=use_fp16_mma,
            PREACT_T=True,
            EVEN_M=(rows % bm_u == 0),
            EVEN_J=(hs % bj == 0),
            EVEN_R=(lowrank % br == 0),
            EVICT_W=evict_w_u,
            launch_pdl=use_pdl,
            num_warps=uw,
        )
    elif use_mtile:
        g = geom or (_mtile_geom_v2(rows, hs, lowrank, k) if use_v2 else _mtile_geom(rows, hs))
        bm_d, bn, bk, bg, dw, ds = g["down"]
        bm_u, bj, br, uw, us = g["up"]
        assert k % (bk * bg) == 0 and lowrank % bn == 0
        grid_d = (triton.cdiv(rows, bm_d), k // (bk * bg), triton.cdiv(lowrank, bn))
        evict_w_d = bool(g.get("evict_w_d", grid_d[0] == 1))
        _hc_down_mtile_kernel[grid_d](
            w_down,
            normed,
            t_raw,
            s_down,
            rows,
            k,
            lowrank,
            0,
            BLOCK_M=bm_d,
            BLOCK_N=bn,
            BLOCK_K=bk,
            BLOCK_G=bg,
            NUM_STAGES=ds,
            USE_PDL=use_pdl,
            FP16_MMA=use_fp16_mma,
            USE_ATOMIC=True,
            SPLIT_K=1,
            EVEN_M=(rows % bm_d == 0),
            EVEN_N=(lowrank % bn == 0),
            EVEN_K=(k % bk == 0),
            EVICT_W=evict_w_d,
            launch_pdl=use_pdl,
            num_warps=dw,
        )
        grid_u = (triton.cdiv(rows, bm_u), triton.cdiv(hs, bj))
        evict_w_u = bool(g.get("evict_w_u", grid_u[0] == 1))
        _hc_up_mtile_kernel[grid_u](
            normed,
            w_up,
            t_raw,
            mixed,
            s_up,
            rows,
            k,
            hs,
            lowrank,
            1.0 / hc,
            BLOCK_M=bm_u,
            HC=hc,
            BLOCK_J=bj,
            BLOCK_R=br,
            NUM_STAGES=us,
            USE_PDL=use_pdl,
            FP16_MMA=use_fp16_mma,
            PREACT_T=False,
            EVEN_M=(rows % bm_u == 0),
            EVEN_J=(hs % bj == 0),
            EVEN_R=(lowrank % br == 0),
            EVICT_W=evict_w_u,
            launch_pdl=use_pdl,
            num_warps=uw,
        )
    else:
        g = geom or GEOM[bucket]
        bn, bk, bg, dw, ds = g["down"]
        bj, br, uw, us = g["up"]
        assert hs % (bk * bg) == 0 and lowrank % bn == 0
        _hc_down_kernel[(k // (bk * bg), triton.cdiv(lowrank, bn))](
            w_down,
            normed,
            t_raw,
            s_down,
            rows,
            k,
            lowrank,
            ROWS=rp,
            BLOCK_N=bn,
            BLOCK_K=bk,
            BLOCK_G=bg,
            NUM_STAGES=ds,
            USE_PDL=use_pdl,
            launch_pdl=use_pdl,
            num_warps=dw,
        )
        _hc_up_kernel[(triton.cdiv(hs, bj),)](
            normed,
            w_up,
            t_raw,
            mixed,
            s_up,
            rows,
            k,
            hs,
            lowrank,
            1.0 / hc,
            ROWS=rp,
            HC=hc,
            BLOCK_J=bj,
            BLOCK_R=br,
            NUM_STAGES=us,
            USE_PDL=use_pdl,
            launch_pdl=use_pdl,
            num_warps=uw,
        )
    if boundary_mode:
        return mixed, combined_x, normed, gate_part
    return mixed, normed
