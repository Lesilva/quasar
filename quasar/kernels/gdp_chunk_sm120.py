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

import functools
import logging
import os
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 64
_LOGGED_CUDA_ACTIVE = False


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def gdp_chunk_sm120_enabled() -> bool:
    return _env_flag("QUASAR_GDP_CHUNK_SM120", "1")


def gdp_prefill_cuda_sm120_enabled() -> bool:
    return _env_flag("QUASAR_GDP_PREFILL_CUDA_SM120", "1")


@functools.lru_cache(maxsize=1)
def _is_sm12x_device() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _get_cuda_prefill_op():
    if not gdp_prefill_cuda_sm120_enabled() or not _is_sm12x_device():
        return None
    try:
        from quasar.runtime.moe import _load_ext

        ext = _load_ext()
    except Exception:
        return None
    if ext is None:
        return None
    return getattr(ext, "gdp_prefill_sm120", None)


def _can_use_cuda_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> bool:
    if torch.compiler.is_compiling():
        return False
    if key.ndim != 4 or value.ndim != 4 or query.ndim != 3:
        return False
    if key.shape[1] != 3 or key.shape[3] != 128 or value.shape[3] != 64:
        return False
    if (
        not query.is_cuda
        or query.dtype != torch.bfloat16
        or key.dtype != torch.bfloat16
        or value.dtype != torch.bfloat16
    ):
        return False
    if (
        not ssm_states.is_cuda
        or ssm_states.dtype != torch.float32
        or ssm_states.ndim != 4
        or ssm_states.stride(3) != 1
        or (ssm_states.data_ptr() & 15) != 0
        or (ssm_states.stride(2) & 3) != 0
    ):
        return False
    if (
        not cache_indices.is_cuda
        or cache_indices.dtype not in (torch.int32, torch.int64)
        or not cu_seqlens.is_cuda
        or cu_seqlens.ndim != 1
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if not alpha.is_cuda or alpha.ndim != 2 or not beta.is_cuda or beta.ndim not in (2, 3):
        return False
    return True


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
    """Exact SM120 Chunked Tensor-Core WY-GDP prefill (AOT CUDA fast path + Triton fallback)."""
    global _LOGGED_CUDA_ACTIVE
    num_tokens, n, num_heads, head_k_dim = key.shape
    head_v_dim = value.shape[-1]
    if num_tokens == 0:
        return value.new_empty((0, num_heads, head_v_dim))

    cuda_op = _get_cuda_prefill_op()
    if cuda_op is not None and _can_use_cuda_prefill(
        query, key, value, alpha, beta, ssm_states, cache_indices, cu_seqlens
    ):
        use_pdl = _env_flag("QUASAR_GDP_PREFILL_CUDA_PDL", "1")
        if not _LOGGED_CUDA_ACTIVE:
            _LOGGED_CUDA_ACTIVE = True
            logger.info(
                "Quasar: SM120/SM121 AOT 2-Stage BF16 TC WY-GDP Prefill active "
                "(first=(T=%d, H=%d, K=128, V=64, N=3, B=%d), pdl=%s)",
                num_tokens,
                num_heads,
                int(cu_seqlens.shape[0]) - 1,
                use_pdl,
            )
        return cuda_op(
            query,
            key,
            value,
            alpha,
            beta,
            ssm_states,
            cache_indices.contiguous(),
            cu_seqlens.contiguous(),
            use_pdl,
        )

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
