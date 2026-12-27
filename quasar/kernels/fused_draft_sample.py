"""Track D3 / v0.36.0 V2: 2-kernel Adaptive Split-V PDL CUDA-Graph-safe fused draft proposal sampler.

Replaces the 14-kernel PyTorch `sample_draft_proposal` sequence on [B, V] (V=98,304) with
2 Triton kernels (Pass 1: online max/sum_exp + Gumbel-max or greedy-only argmax in registers
using Philox PRNG; Pass 2: normalize probs + write exact 1-hot for greedy rows + emit
topk_p/topk_index).

v0.36.0 V2 upgrades (`QUASAR_FUSED_DRAFT_SAMPLE_V2=0|1`, default `1`):
  * SM120/SM90 PDL (`QUASAR_FUSED_DRAFT_SAMPLE_PDL=0|1`, default `1` on SM90+) overlapping
    producer lm_head -> Pass 1 -> Pass 2 -> downstream consumer.
  * Adaptive Split-V (`128/64/32/16` splits for `B=1/2/3..4/5+`, `_MAX_SPLITS=128`) so small
    batches saturate all 188 SM120 SMs instead of running 16..64 CTAs.
  * Greedy fast-path in Pass 1 + Pass 2 when `top_k == 1`, skipping `tl.exp`, 10-round Philox
    `tl.rand`, `2x tl.log`, and softmax partition reductions completely.
  * `-inf - (-inf)` NaN guard in online softmax rescale & Pass 2 normalization + streaming
    `evict_first` stores on `probs`.

Zero host syncs, zero temporary [B, V] exponential buffers, CUDA-Graph safe via a persistent
1-element GPU RNG counter incremented on every replay.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from quasar.kernels._pdl import _HAS_GDC, pdl_trigger, pdl_wait

_NUM_SPLITS = 16
_MAX_SPLITS = 128
_SCRATCH: dict = {}
_SM_GE90_CACHE: dict[int, bool] = {}


def v2_enabled() -> bool:
    """1-flag killswitch for V2 (PDL + Adaptive Split-V + Greedy Fast-Path + NaN Guard)."""
    return os.environ.get("QUASAR_FUSED_DRAFT_SAMPLE_V2", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _device_sm_ge90(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _SM_GE90_CACHE.get(idx)
    if cached is None:
        major, _minor = torch.cuda.get_device_capability(idx)
        cached = major >= 9
        _SM_GE90_CACHE[idx] = cached
    return cached


def pdl_enabled(device: torch.device) -> bool:
    """Resolve Triton PDL for fused_draft_sample (default 1 on SM90+ when GDC is available)."""
    if not _HAS_GDC or device.type != "cuda":
        return False
    raw = os.environ.get("QUASAR_FUSED_DRAFT_SAMPLE_PDL", "").strip().lower()
    if raw:
        return raw not in ("0", "false", "no", "off")
    return _device_sm_ge90(device)


def select_num_splits(batch_size: int) -> int:
    """Adaptive Split-V targeting ~128 CTAs on SM120 (188 SMs) for B=1..4."""
    if batch_size <= 1:
        return 128
    if batch_size == 2:
        return 64
    if batch_size <= 4:
        return 32
    return 16


def _get_scratch(device: torch.device, max_bs: int = 32):
    key = (device, max_bs)
    buf = _SCRATCH.get(key)
    if buf is None:
        buf = (
            torch.empty((max_bs, _MAX_SPLITS), dtype=torch.float32, device=device),  # part_max
            torch.empty((max_bs, _MAX_SPLITS), dtype=torch.float32, device=device),  # part_sum
            torch.empty((max_bs, _MAX_SPLITS), dtype=torch.float32, device=device),  # part_gumbel_max
            torch.empty((max_bs, _MAX_SPLITS), dtype=torch.int32, device=device),    # part_gumbel_idx
            torch.empty((max_bs, _MAX_SPLITS), dtype=torch.float32, device=device),  # part_raw_max
            torch.empty((max_bs, _MAX_SPLITS), dtype=torch.int32, device=device),    # part_raw_idx
            torch.zeros((1,), dtype=torch.int64, device=device),                     # rng_counter
        )
        _SCRATCH[key] = buf
    return buf


# ----------------------------------------------------------------------------------------------
# Legacy V1 kernels (preserved behind QUASAR_FUSED_DRAFT_SAMPLE_V2=0 for 1-flag A/B killswitch)
# ----------------------------------------------------------------------------------------------
@triton.jit
def _fused_draft_sample_pass1(
    logits_ptr,
    temps_ptr,
    part_max_ptr,
    part_sum_ptr,
    part_gmax_ptr,
    part_gidx_ptr,
    part_rmax_ptr,
    part_ridx_ptr,
    rng_ctr_ptr,
    stride_lb,
    stride_sb,
    V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    b64 = b.to(tl.int64)

    chunk = tl.cdiv(V, NUM_SPLITS)
    v_start = s * chunk
    v_end = tl.minimum(v_start + chunk, V)

    temp = tl.load(temps_ptr + b).to(tl.float32)
    inv_t = tl.where(temp > 0.0, 1.0 / temp, 1.0)
    seed_base = tl.load(rng_ctr_ptr).to(tl.uint32)
    seed = seed_base * 1000003 + b.to(tl.uint32) * 97 + 17

    m_scaled = -float("inf")
    d_sum = 0.0
    best_g = -float("inf")
    best_gi = 0
    best_r = -float("inf")
    best_ri = 0

    for off in range(v_start, v_end, BLOCK_V):
        cols = off + tl.arange(0, BLOCK_V)
        mask = cols < v_end
        raw = tl.load(logits_ptr + b64 * stride_lb + cols, mask=mask, other=-float("inf")).to(tl.float32)
        scaled = tl.where(mask, raw * inv_t, -float("inf"))

        # Online softmax stats
        blk_m = tl.max(scaled, axis=0)
        new_m = tl.maximum(m_scaled, blk_m)
        d_sum = d_sum * tl.exp(m_scaled - new_m) + tl.sum(tl.where(mask, tl.exp(scaled - new_m), 0.0), axis=0)
        m_scaled = new_m

        # Exact greedy argmax on raw logits
        blk_rm = tl.max(raw, axis=0)
        if blk_rm > best_r:
            best_r = blk_rm
            # Lowest index achieving blk_rm
            is_best = mask & (raw == blk_rm)
            best_ri = tl.min(tl.where(is_best, cols, V), axis=0)

        # Gumbel-max trick in log-space: scaled - log(-log(u)) is identical to argmax(probs / Exp(1))
        # Clamp u strictly inside (1e-7, 1 - 1e-7) so -log(-log(u)) is finite.
        u = tl.rand(seed, cols.to(tl.uint32))
        u = tl.maximum(tl.minimum(u, 1.0 - 1e-7), 1e-7)
        g_score = tl.where(mask, scaled - tl.log(-tl.log(u)), -float("inf"))
        blk_gm = tl.max(g_score, axis=0)
        if blk_gm > best_g:
            best_g = blk_gm
            is_gb = mask & (g_score == blk_gm)
            best_gi = tl.min(tl.where(is_gb, cols, V), axis=0)

    out_off = b * stride_sb + s
    tl.store(part_max_ptr + out_off, m_scaled)
    tl.store(part_sum_ptr + out_off, d_sum)
    tl.store(part_gmax_ptr + out_off, best_g)
    tl.store(part_gidx_ptr + out_off, best_gi)
    tl.store(part_rmax_ptr + out_off, best_r)
    tl.store(part_ridx_ptr + out_off, best_ri)


@triton.jit
def _fused_draft_sample_pass2(
    logits_ptr,
    temps_ptr,
    top_ks_ptr,
    part_max_ptr,
    part_sum_ptr,
    part_gmax_ptr,
    part_gidx_ptr,
    part_rmax_ptr,
    part_ridx_ptr,
    rng_ctr_ptr,
    probs_ptr,
    topk_p_ptr,
    topk_idx_ptr,
    stride_lb,
    stride_pb,
    stride_sb,
    HAS_TOP_KS: tl.constexpr,
    V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    b64 = b.to(tl.int64)

    sp = tl.arange(0, NUM_SPLITS)
    base = b * stride_sb + sp

    p_max = tl.load(part_max_ptr + base)
    p_sum = tl.load(part_sum_ptr + base)
    g_max = tl.max(p_max, axis=0)
    g_sum = tl.sum(p_sum * tl.exp(p_max - g_max), axis=0)
    inv_z = tl.where(g_sum > 0.0, 1.0 / g_sum, 0.0)

    is_greedy = False
    if HAS_TOP_KS:
        tk = tl.load(top_ks_ptr + b)
        is_greedy = tk == 1

    # Reduce global greedy idx and global sampled idx
    p_rmax = tl.load(part_rmax_ptr + base)
    p_ridx = tl.load(part_ridx_ptr + base)
    r_best = tl.max(p_rmax, axis=0)
    greedy_idx = tl.min(tl.where(p_rmax == r_best, p_ridx, V), axis=0)

    p_gmax = tl.load(part_gmax_ptr + base)
    p_gidx = tl.load(part_gidx_ptr + base)
    g_best = tl.max(p_gmax, axis=0)
    samp_idx = tl.min(tl.where(p_gmax == g_best, p_gidx, V), axis=0)

    chosen_idx = tl.where(is_greedy, greedy_idx, samp_idx)

    temp = tl.load(temps_ptr + b).to(tl.float32)
    inv_t = tl.where(temp > 0.0, 1.0 / temp, 1.0)

    chunk = tl.cdiv(V, NUM_SPLITS)
    v_start = s * chunk
    v_end = tl.minimum(v_start + chunk, V)

    if is_greedy:
        for off in range(v_start, v_end, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < v_end
            val = tl.where(cols == greedy_idx, 1.0, 0.0)
            tl.store(probs_ptr + b64 * stride_pb + cols, val, mask=mask)
    else:
        for off in range(v_start, v_end, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < v_end
            raw = tl.load(logits_ptr + b64 * stride_lb + cols, mask=mask, other=-float("inf")).to(tl.float32)
            p = tl.exp(raw * inv_t - g_max) * inv_z
            tl.store(probs_ptr + b64 * stride_pb + cols, p, mask=mask)

    if s == 0:
        if is_greedy:
            chosen_p = 1.0
        else:
            raw_c = tl.load(logits_ptr + b64 * stride_lb + chosen_idx).to(tl.float32)
            chosen_p = tl.exp(raw_c * inv_t - g_max) * inv_z
        tl.store(topk_p_ptr + b, chosen_p)
        tl.store(topk_idx_ptr + b, chosen_idx.to(tl.int64))
        if b == 0:
            tl.atomic_add(rng_ctr_ptr, 1)


# ----------------------------------------------------------------------------------------------
# V2 kernels (PDL + Adaptive Split-V + Greedy Fast-Path + -inf NaN Guard + evict_first)
# ----------------------------------------------------------------------------------------------
@triton.jit
def _fused_draft_sample_pass1_v2(
    logits_ptr,
    temps_ptr,
    top_ks_ptr,
    part_max_ptr,
    part_sum_ptr,
    part_gmax_ptr,
    part_gidx_ptr,
    part_rmax_ptr,
    part_ridx_ptr,
    rng_ctr_ptr,
    stride_lb,
    stride_sb,
    HAS_TOP_KS: tl.constexpr,
    V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    b64 = b.to(tl.int64)

    chunk = tl.cdiv(V, NUM_SPLITS)
    v_start = s * chunk
    v_end = tl.minimum(v_start + chunk, V)
    out_off = b * stride_sb + s

    is_greedy = False
    if HAS_TOP_KS:
        tk = tl.load(top_ks_ptr + b)
        is_greedy = tk == 1

    # Overlap static control loads & split math with upstream lm_head drain via PDL.
    pdl_wait(USE_PDL)

    if is_greedy:
        # Greedy fast-path: skip tl.exp, 10-round Philox tl.rand, and 2x tl.log entirely.
        # Pass 2 will not re-read logits for greedy rows, so stream logits with evict_first.
        best_r = -float("inf")
        best_ri = 0
        for off in range(v_start, v_end, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < v_end
            raw = tl.load(
                logits_ptr + b64 * stride_lb + cols,
                mask=mask,
                other=-float("inf"),
                eviction_policy="evict_first",
            ).to(tl.float32)
            blk_rm = tl.max(raw, axis=0)
            if blk_rm > best_r:
                best_r = blk_rm
                is_best = mask & (raw == blk_rm)
                best_ri = tl.min(tl.where(is_best, cols, V), axis=0)
        pdl_trigger(USE_PDL)
        tl.store(part_rmax_ptr + out_off, best_r)
        tl.store(part_ridx_ptr + out_off, best_ri)
    else:
        temp = tl.load(temps_ptr + b).to(tl.float32)
        inv_t = tl.where(temp > 0.0, 1.0 / temp, 1.0)
        seed_base = tl.load(rng_ctr_ptr).to(tl.uint32)
        seed = seed_base * 1000003 + b.to(tl.uint32) * 97 + 17

        m_scaled = -float("inf")
        d_sum = 0.0
        best_g = -float("inf")
        best_gi = 0

        for off in range(v_start, v_end, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < v_end
            raw = tl.load(
                logits_ptr + b64 * stride_lb + cols,
                mask=mask,
                other=-float("inf"),
            ).to(tl.float32)
            scaled = tl.where(mask, raw * inv_t, -float("inf"))

            # Online softmax stats with -inf - (-inf) NaN guard
            blk_m = tl.max(scaled, axis=0)
            new_m = tl.maximum(m_scaled, blk_m)
            diff_prev = tl.where(m_scaled > -float("inf"), m_scaled - new_m, -float("inf"))
            valid = mask & (scaled > -float("inf"))
            diff_cur = tl.where(valid, scaled - new_m, -float("inf"))
            d_sum = d_sum * tl.exp(diff_prev) + tl.sum(
                tl.where(valid, tl.exp(diff_cur), 0.0), axis=0
            )
            m_scaled = new_m

            # Gumbel-max trick in log-space: scaled - log(-log(u))
            u = tl.rand(seed, cols.to(tl.uint32))
            u = tl.maximum(tl.minimum(u, 1.0 - 1e-7), 1e-7)
            g_score = tl.where(valid, scaled - tl.log(-tl.log(u)), -float("inf"))
            blk_gm = tl.max(g_score, axis=0)
            if blk_gm > best_g:
                best_g = blk_gm
                is_gb = valid & (g_score == blk_gm)
                best_gi = tl.min(tl.where(is_gb, cols, V), axis=0)

        pdl_trigger(USE_PDL)
        tl.store(part_max_ptr + out_off, m_scaled)
        tl.store(part_sum_ptr + out_off, d_sum)
        tl.store(part_gmax_ptr + out_off, best_g)
        tl.store(part_gidx_ptr + out_off, best_gi)


@triton.jit
def _fused_draft_sample_pass2_v2(
    logits_ptr,
    temps_ptr,
    top_ks_ptr,
    part_max_ptr,
    part_sum_ptr,
    part_gmax_ptr,
    part_gidx_ptr,
    part_rmax_ptr,
    part_ridx_ptr,
    rng_ctr_ptr,
    probs_ptr,
    topk_p_ptr,
    topk_idx_ptr,
    stride_lb,
    stride_pb,
    stride_sb,
    HAS_TOP_KS: tl.constexpr,
    V: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    b = tl.program_id(0)
    s = tl.program_id(1)
    b64 = b.to(tl.int64)

    sp = tl.arange(0, NUM_SPLITS)
    base = b * stride_sb + sp
    chunk = tl.cdiv(V, NUM_SPLITS)
    v_start = s * chunk
    v_end = tl.minimum(v_start + chunk, V)

    is_greedy = False
    if HAS_TOP_KS:
        tk = tl.load(top_ks_ptr + b)
        is_greedy = tk == 1

    # Overlap static control loads with Pass 1 partial writes via PDL.
    pdl_wait(USE_PDL)

    if is_greedy:
        p_rmax = tl.load(part_rmax_ptr + base)
        p_ridx = tl.load(part_ridx_ptr + base)
        r_best = tl.max(p_rmax, axis=0)
        raw_idx = tl.min(tl.where(p_rmax == r_best, p_ridx, V), axis=0)
        greedy_idx = tl.where(r_best > -float("inf"), raw_idx, 0)

        for off in range(v_start, v_end, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < v_end
            val = tl.where(cols == greedy_idx, 1.0, 0.0)
            tl.store(
                probs_ptr + b64 * stride_pb + cols,
                val,
                mask=mask,
                eviction_policy="evict_first",
            )

        pdl_trigger(USE_PDL)
        if s == 0:
            tl.store(topk_p_ptr + b, 1.0)
            tl.store(topk_idx_ptr + b, greedy_idx.to(tl.int64))
            if b == 0:
                tl.atomic_add(rng_ctr_ptr, 1)
    else:
        p_max = tl.load(part_max_ptr + base)
        p_sum = tl.load(part_sum_ptr + base)
        g_max = tl.max(p_max, axis=0)
        p_valid = p_max > -float("inf")
        p_diff = tl.where(p_valid, p_max - g_max, -float("inf"))
        g_sum = tl.sum(tl.where(p_valid, p_sum * tl.exp(p_diff), 0.0), axis=0)
        inv_z = tl.where(g_sum > 0.0, 1.0 / g_sum, 0.0)

        p_gmax = tl.load(part_gmax_ptr + base)
        p_gidx = tl.load(part_gidx_ptr + base)
        g_best = tl.max(p_gmax, axis=0)
        raw_gidx = tl.min(tl.where(p_gmax == g_best, p_gidx, V), axis=0)
        samp_idx = tl.where(g_best > -float("inf"), raw_gidx, 0)

        temp = tl.load(temps_ptr + b).to(tl.float32)
        inv_t = tl.where(temp > 0.0, 1.0 / temp, 1.0)
        g_ok = g_max > -float("inf")

        for off in range(v_start, v_end, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < v_end
            raw = tl.load(
                logits_ptr + b64 * stride_lb + cols,
                mask=mask,
                other=-float("inf"),
                eviction_policy="evict_first",
            ).to(tl.float32)
            ok = mask & (raw > -float("inf")) & g_ok
            p_arg = tl.where(ok, raw * inv_t - g_max, -float("inf"))
            p = tl.where(ok, tl.exp(p_arg) * inv_z, 0.0)
            tl.store(
                probs_ptr + b64 * stride_pb + cols,
                p,
                mask=mask,
                eviction_policy="evict_first",
            )

        pdl_trigger(USE_PDL)
        if s == 0:
            raw_c = tl.load(logits_ptr + b64 * stride_lb + samp_idx).to(tl.float32)
            c_ok = (raw_c > -float("inf")) & g_ok
            c_arg = tl.where(c_ok, raw_c * inv_t - g_max, -float("inf"))
            chosen_p = tl.where(c_ok, tl.exp(c_arg) * inv_z, 0.0)
            tl.store(topk_p_ptr + b, chosen_p)
            tl.store(topk_idx_ptr + b, samp_idx.to(tl.int64))
            if b == 0:
                tl.atomic_add(rng_ctr_ptr, 1)


def prealloc(device: torch.device, max_bs: int = 32) -> None:
    """Materialize split-V scratch and GPU RNG counter outside CUDA graph capture."""
    _get_scratch(device, max_bs)


def fused_sample_draft_proposal(
    next_token_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, V = next_token_logits.shape
    max_bs = max(32, B)
    p_max, p_sum, p_gmax, p_gidx, p_rmax, p_ridx, rng_ctr = _get_scratch(next_token_logits.device, max_bs)
    probs = torch.empty((B, V), dtype=torch.float32, device=next_token_logits.device)
    topk_p = torch.empty((B, 1), dtype=torch.float32, device=next_token_logits.device)
    topk_index = torch.empty((B, 1), dtype=torch.int64, device=next_token_logits.device)
    temps_1d = temperatures.reshape(-1)
    top_ks_1d = top_ks.reshape(-1) if top_ks is not None else temps_1d
    stride_sb = p_max.stride(0)

    if v2_enabled():
        num_splits = select_num_splits(B)
        use_pdl = pdl_enabled(next_token_logits.device)
        grid = (B, num_splits)
        _fused_draft_sample_pass1_v2[grid](
            next_token_logits,
            temps_1d,
            top_ks_1d,
            p_max,
            p_sum,
            p_gmax,
            p_gidx,
            p_rmax,
            p_ridx,
            rng_ctr,
            next_token_logits.stride(0),
            stride_sb,
            HAS_TOP_KS=(top_ks is not None),
            V=V,
            NUM_SPLITS=num_splits,
            BLOCK_V=1024,
            USE_PDL=use_pdl,
            launch_pdl=use_pdl,
            num_warps=8,
        )
        _fused_draft_sample_pass2_v2[grid](
            next_token_logits,
            temps_1d,
            top_ks_1d,
            p_max,
            p_sum,
            p_gmax,
            p_gidx,
            p_rmax,
            p_ridx,
            rng_ctr,
            probs,
            topk_p,
            topk_index,
            next_token_logits.stride(0),
            probs.stride(0),
            stride_sb,
            HAS_TOP_KS=(top_ks is not None),
            V=V,
            NUM_SPLITS=num_splits,
            BLOCK_V=1024,
            USE_PDL=use_pdl,
            launch_pdl=use_pdl,
            num_warps=8,
        )
        return probs, topk_p, topk_index

    grid = (B, _NUM_SPLITS)
    _fused_draft_sample_pass1[grid](
        next_token_logits,
        temps_1d,
        p_max,
        p_sum,
        p_gmax,
        p_gidx,
        p_rmax,
        p_ridx,
        rng_ctr,
        next_token_logits.stride(0),
        stride_sb,
        V=V,
        NUM_SPLITS=_NUM_SPLITS,
        BLOCK_V=1024,
        num_warps=4,
    )
    _fused_draft_sample_pass2[grid](
        next_token_logits,
        temps_1d,
        top_ks_1d,
        p_max,
        p_sum,
        p_gmax,
        p_gidx,
        p_rmax,
        p_ridx,
        rng_ctr,
        probs,
        topk_p,
        topk_index,
        next_token_logits.stride(0),
        probs.stride(0),
        stride_sb,
        HAS_TOP_KS=(top_ks is not None),
        V=V,
        NUM_SPLITS=_NUM_SPLITS,
        BLOCK_V=1024,
        num_warps=4,
    )
    return probs, topk_p, topk_index
