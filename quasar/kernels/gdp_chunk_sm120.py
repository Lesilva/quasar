# SPDX-License-Identifier: Apache-2.0
"""Quasar SM120 Exact Chunked Tensor-Core WY-GDP Prefill.

Fixes a subtle floating-point bug in upstream SGLang's ``gdp_prefill_fla``:
when expanding an ``n``-Householder Gated DeltaProduct (GDP) step into ``n``
consecutive Gated Delta Rule (GDN) steps with ``g = [log(alpha), 0, ..., 0]``,
Triton's parallel ``tl.cumsum`` in ``chunk_local_cumsum`` introduces 1-ULP
non-monotonicity (``g_cs[i] > g_cs[j]`` for ``i > j`` where ``g == 0``),
causing FLA's ``safe_exp(x <= 0)`` to zero out valid Householder terms
(~879 dropped terms per 256 tokens on Mistral 5 Nano ``n=3``, degrading cosine
similarity from ``0.99999`` to ``0.986``).

This module fuses:
  1. Strict monotonic per-64-step-chunk ``g_cumsum`` (bit-identical across
     every token's ``n`` Householder slots inside a chunk -> ``0`` ULP drops).
  2. Single-pass L2-normalization + expansion of ``Q`` (skipping ``n-1`` zero
     slots) and ``K`` (eliminating separate ``l2norm_fwd`` + ``contiguous()``).
  3. Direct dispatch into FLA's Tensor-Core WY-representation kernels
     (``chunk_gated_delta_rule_fwd_intra`` -> ``chunk_gated_delta_rule_fwd_h``
     -> ``chunk_fwd_o``), with automatic short-sequence fallback to
     ``gdp_prefill_triton`` where sequential registers beat chunked launch
     overhead (``T <= 64`` single-sequence).
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import triton
import triton.language as tl

_CHUNK_SIZE = 64


def gdp_chunk_sm120_enabled() -> bool:
    return os.environ.get("QUASAR_GDP_CHUNK_SM120", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


@triton.jit
def _gdp_monotonic_chunk_cumsum_kernel(
    alpha_ptr,
    g_out_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    al_s0,
    al_s1,
    H: tl.constexpr,
    N_H: tl.constexpr,
    BT: tl.constexpr,
):
    """Exact sequential FP32 per-chunk cumsum over N_H-interleaved log(alpha).

    Within each 64-step chunk, every step ``s`` belonging to token ``t = s // N_H``
    gets the exact same running sum when ``s % N_H != 0``, guaranteeing
    ``g_cs[i] - g_cs[j] <= 0.0`` bit-for-bit for all ``i >= j`` in the chunk.
    """
    i_t = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)

    i_n = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
    c_idx = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)

    bos_tok = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos_tok = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    total_steps = (eos_tok - bos_tok) * N_H
    base_step = c_idx * BT
    if base_step >= total_steps:
        return

    out_base = g_out_ptr + (bos_tok * N_H + base_step) * H + i_h
    acc = 0.0
    for s in tl.static_range(BT):
        step = base_step + s
        if step < total_steps:
            if (step % N_H) == 0:
                tok = bos_tok + (step // N_H)
                a = tl.load(alpha_ptr + tok * al_s0 + i_h * al_s1).to(tl.float32)
                # Guard log(0) identically to clamp_min(1e-38) and force <= 0.0
                a_clamped = tl.maximum(a, 1e-38)
                lg = tl.minimum(tl.log(a_clamped), 0.0)
                acc = acc + lg
            tl.store(out_base + s * H, acc)


@triton.jit
def _gdp_fused_expand_l2norm_qk_kernel(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    q_s0,
    q_s1,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    k_s3,
    H: tl.constexpr,
    N_H: tl.constexpr,
    K_DIM: tl.constexpr,
    BK: tl.constexpr,
):
    """Fused L2-norm + N_H-expansion of Q (last slot only) and K (all N_H slots)."""
    row = tl.program_id(0).to(tl.int64)  # 0 .. T*H - 1
    tok = row // H
    i_h = row % H

    o_k = tl.arange(0, BK)
    m_k = o_k < K_DIM
    zeros = tl.zeros([BK], dtype=q_out_ptr.dtype.element_ty)

    # Expand & L2-normalize K for all N_H Householder slots, and zero Q for 0..N_H-2
    for j in tl.static_range(N_H):
        dst_step = tok * N_H + j
        dst_off = (dst_step * H + i_h) * K_DIM + o_k
        kv = tl.load(
            k_ptr + tok * k_s0 + j * k_s1 + i_h * k_s2 + o_k * k_s3,
            mask=m_k,
            other=0.0,
        ).to(tl.float32)
        kn = kv * tl.rsqrt(tl.sum(kv * kv, axis=0) + 1e-6)
        tl.store(k_out_ptr + dst_off, kn.to(k_out_ptr.dtype.element_ty), mask=m_k)
        if j < N_H - 1:
            tl.store(q_out_ptr + dst_off, zeros, mask=m_k)

    # L2-normalize Q into slot N_H - 1
    qv = tl.load(
        q_ptr + tok * q_s0 + i_h * q_s1 + o_k * q_s2,
        mask=m_k,
        other=0.0,
    ).to(tl.float32)
    qn = qv * tl.rsqrt(tl.sum(qv * qv, axis=0) + 1e-6)
    dst_q = ((tok * N_H + (N_H - 1)) * H + i_h) * K_DIM + o_k
    tl.store(q_out_ptr + dst_q, qn.to(q_out_ptr.dtype.element_ty), mask=m_k)


def gdp_prefill_chunked_sm120(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Exact SM120 Chunked Tensor-Core WY-GDP prefill (0 ULP drops, fused Q/K L2-norm)."""
    num_tokens, n, num_heads, head_k_dim = key.shape
    head_v_dim = value.shape[-1]
    if num_tokens == 0:
        return value.new_empty((0, num_heads, head_v_dim))

    # Very short sequences (e.g. T <= 64, single batch) are faster on the single-launch
    # register-resident Triton kernel than 4 chunked FLA launches.
    batch = int(cu_seqlens.shape[0]) - 1
    if batch == 1 and num_tokens <= 64:
        from sglang.srt.layers.attention.linear.kernels.gdp_triton import (
            gdp_prefill_triton,
        )

        return gdp_prefill_triton(
            query=query,
            key=key,
            value=value,
            alpha=alpha,
            beta=beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=cu_seqlens,
        )

    from sglang.kernels.ops.attention.fla.chunk_delta_h import (
        chunk_gated_delta_rule_fwd_h,
    )
    from sglang.kernels.ops.attention.fla.chunk_fwd import (
        chunk_gated_delta_rule_fwd_intra,
    )
    from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_o
    from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices

    total_steps = num_tokens * n
    cu_i64 = cu_seqlens.to(torch.int64)
    cu_exp = cu_i64 * n
    chunk_indices = prepare_chunk_indices(cu_exp, _CHUNK_SIZE)
    num_chunks = int(chunk_indices.shape[0])

    # 1. Exact monotonic per-chunk g_cumsum (zero 1-ULP safe_exp drops!)
    g_cs = torch.empty(
        (1, total_steps, num_heads), dtype=torch.float32, device=query.device
    )
    _gdp_monotonic_chunk_cumsum_kernel[(num_chunks, num_heads)](
        alpha,
        g_cs,
        cu_i64,
        chunk_indices,
        alpha.stride(0),
        alpha.stride(1),
        H=num_heads,
        N_H=n,
        BT=_CHUNK_SIZE,
        num_warps=1,
    )

    # 2. Fused Q/K L2-norm + N_H expansion in one kernel launch
    q_exp = torch.empty(
        (1, total_steps, num_heads, head_k_dim), dtype=query.dtype, device=query.device
    )
    k_exp = torch.empty(
        (1, total_steps, num_heads, head_k_dim), dtype=key.dtype, device=key.device
    )
    BK = triton.next_power_of_2(head_k_dim)
    _gdp_fused_expand_l2norm_qk_kernel[(num_tokens * num_heads,)](
        query,
        key,
        q_exp,
        k_exp,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        key.stride(3),
        H=num_heads,
        N_H=n,
        K_DIM=head_k_dim,
        BK=BK,
        num_warps=4 if BK >= 128 else 2,
    )

    v_exp = value.reshape(1, total_steps, num_heads, head_v_dim).contiguous()
    b_exp = beta.float().reshape(1, total_steps, num_heads).contiguous()
    slots = cache_indices.to(torch.int32).contiguous()

    # 3. FLA Tensor-Core WY-representation pipeline (skipping redundant cumsum & l2norm)
    w, u, _ = chunk_gated_delta_rule_fwd_intra(
        k=k_exp,
        v=v_exp,
        g=g_cs,
        beta=b_exp,
        cu_seqlens=cu_exp,
        chunk_size=_CHUNK_SIZE,
        chunk_indices=chunk_indices,
    )
    h, v_new = chunk_gated_delta_rule_fwd_h(
        k=k_exp,
        w=w,
        u=u,
        g=g_cs,
        initial_state=ssm_states,
        initial_state_indices=slots,
        cu_seqlens=cu_exp,
        chunk_indices=chunk_indices,
        inplace_update=True,
        inplace_v_new=True,
    )
    del w, u
    o_exp = chunk_fwd_o(
        q=q_exp,
        k=k_exp,
        v=v_new,
        h=h,
        g=g_cs,
        scale=head_k_dim**-0.5,
        cu_seqlens=cu_exp,
        chunk_size=_CHUNK_SIZE,
        chunk_indices=chunk_indices,
    )
    return o_exp[0, n - 1 :: n].contiguous()
