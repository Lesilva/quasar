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
_LOGGED_FUSED_CONV_ACTIVE = False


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


def gdp_prefill_fused_conv_enabled() -> bool:
    return _env_flag("QUASAR_GDP_PREFILL_FUSED_CONV", "1")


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


def _get_cuda_fused_conv_prefill_op():
    if (
        not gdp_chunk_sm120_enabled()
        or not gdp_prefill_cuda_sm120_enabled()
        or not gdp_prefill_fused_conv_enabled()
        or not _is_sm12x_device()
    ):
        return None
    try:
        from quasar.runtime.moe import _load_ext

        ext = _load_ext()
    except Exception:
        return None
    if ext is None:
        return None
    return getattr(ext, "gdp_prefill_fused_conv_sm120", None)


def can_use_gdp_prefill_fused_conv_sm120(
    *,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_weights: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int = 3,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    decay_upper: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
) -> bool:
    if torch.compiler.is_compiling():
        return False
    if _get_cuda_fused_conv_prefill_op() is None:
        return False
    if num_householder != 3 or bias is not None or activation != "silu":
        return False
    if (
        not mixed_qkv.is_cuda
        or mixed_qkv.ndim != 2
        or mixed_qkv.dtype != torch.bfloat16
        or mixed_qkv.stride(1) != 1
    ):
        return False
    if (
        not ssm_states.is_cuda
        or ssm_states.dtype != torch.float32
        or ssm_states.ndim != 4
        or ssm_states.shape[2] != 64
        or ssm_states.shape[3] != 128
        or ssm_states.stride(3) != 1
        or (ssm_states.data_ptr() & 15) != 0
        or (ssm_states.stride(2) & 3) != 0
    ):
        return False
    num_tokens = int(mixed_qkv.shape[0])
    num_heads = int(ssm_states.shape[1])
    conv_dim = num_heads * (3 * 64 + 3 * 128 + 128)
    if int(mixed_qkv.shape[1]) != conv_dim:
        return False
    if (
        not a.is_cuda
        or a.ndim != 2
        or a.dtype not in (torch.bfloat16, torch.float32)
        or a.shape != (num_tokens, num_heads)
    ):
        return False
    if (
        not b.is_cuda
        or b.dtype not in (torch.bfloat16, torch.float32)
        or b.ndim not in (2, 3)
    ):
        return False
    if b.ndim == 2 and b.shape != (num_tokens, 3 * num_heads):
        return False
    if b.ndim == 3 and b.shape != (num_tokens, 3, num_heads):
        return False
    cw = (
        conv_weights.squeeze(1)
        if conv_weights.ndim == 3 and conv_weights.shape[1] == 1
        else conv_weights
    )
    if (
        not cw.is_cuda
        or cw.ndim != 2
        or cw.shape != (conv_dim, 4)
        or cw.dtype not in (torch.bfloat16, torch.float32)
    ):
        return False
    if (
        not A_log.is_cuda
        or A_log.dtype != torch.float32
        or A_log.ndim != 1
        or int(A_log.shape[0]) != num_heads
        or not dt_bias.is_cuda
        or dt_bias.dtype != torch.float32
        or dt_bias.ndim != 1
        or int(dt_bias.shape[0]) != num_heads
    ):
        return False
    if decay_upper is not None and (
        not decay_upper.is_cuda
        or decay_upper.dtype != torch.float32
        or decay_upper.ndim != 1
        or int(decay_upper.shape[0]) != num_heads
    ):
        return False
    if (
        not conv_states.is_cuda
        or conv_states.ndim != 3
        or int(conv_states.shape[1]) != conv_dim
        or int(conv_states.shape[2]) < 3
        or conv_states.dtype not in (torch.bfloat16, torch.float32)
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
    if has_initial_state is not None and (
        not has_initial_state.is_cuda
        or has_initial_state.ndim != 1
        or has_initial_state.dtype not in (torch.bool, torch.uint8)
    ):
        return False
    return True


def gdp_prefill_fused_conv_sm120(
    *,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_weights: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    decay_upper: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-extra-SMEM SM120 AOT Fused W=4 Causal Short-Conv + SiLU + Gates + WY-GDP Prefill.

    Eliminates standalone ``causal_conv1d_fn`` and ``prepare_gdp`` (and their intermediate
    ``[T, 16896]`` BF16 HBM round-trips), reading directly from strided ``in_proj`` output
    and updating both ``conv_states`` and ``ssm_states`` in place without races.
    """
    global _LOGGED_FUSED_CONV_ACTIVE
    num_tokens = int(mixed_qkv.shape[0])
    num_heads = int(ssm_states.shape[1])
    head_v_dim = int(ssm_states.shape[2])
    if num_tokens == 0:
        return mixed_qkv.new_empty((0, num_heads, head_v_dim))

    cuda_op = _get_cuda_fused_conv_prefill_op()
    if cuda_op is None:
        raise RuntimeError(
            "gdp_prefill_fused_conv_sm120 is not available in qfuse_ext on this device"
        )
    cw = (
        conv_weights.squeeze(1)
        if conv_weights.ndim == 3 and conv_weights.shape[1] == 1
        else conv_weights
    )
    use_pdl = _env_flag("QUASAR_GDP_PREFILL_CUDA_PDL", "1")
    if not _LOGGED_FUSED_CONV_ACTIVE:
        _LOGGED_FUSED_CONV_ACTIVE = True
        logger.info(
            "Quasar: SM120/SM121 Zero-SMEM Fused Short-Conv + WY-GDP Prefill active "
            "(first=(T=%d, H=%d, K=128, V=64, N=3, W=4, B=%d), stride0=%d, pdl=%s)",
            num_tokens,
            num_heads,
            int(cu_seqlens.shape[0]) - 1,
            int(mixed_qkv.stride(0)),
            use_pdl,
        )
    return cuda_op(
        mixed_qkv,
        a,
        b,
        cw,
        A_log,
        dt_bias,
        decay_upper,
        conv_states,
        ssm_states,
        cache_indices.contiguous(),
        cu_seqlens.contiguous(),
        has_initial_state.contiguous() if has_initial_state is not None else None,
        use_pdl,
    )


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


# ============================================================================
# Standalone Synthetic Accuracy & 256 MiB Cold-L2 Benchmark Verification
# ============================================================================


def _ref_causal_conv1d_silu_and_gates(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_weights: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    decay_upper: Optional[torch.Tensor],
    conv_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    has_initial_state: Optional[torch.Tensor],
    num_heads: int = 24,
    num_householder: int = 3,
    head_k_dim: int = 128,
    head_v_dim: int = 64,
):
    """Exact reference for W=4 causal conv1d + SiLU + conv_state update + GDP gates."""
    import torch.nn.functional as F

    num_tokens, conv_dim = mixed_qkv.shape
    batch = int(cu_seqlens.shape[0]) - 1
    out_mixed = torch.zeros_like(mixed_qkv)
    w = conv_weights
    w_is_fp32 = w.dtype == torch.float32

    for seq in range(batch):
        bos = int(cu_seqlens[seq].item())
        eos = int(cu_seqlens[seq + 1].item())
        slot = int(cache_indices[seq].item())
        if slot < 0 or eos <= bos:
            continue
        hi = bool(has_initial_state[seq].item()) if has_initial_state is not None else False
        if hi:
            init_s = conv_states[slot, :, :3].to(mixed_qkv.dtype)  # [C, 3]
        else:
            init_s = torch.zeros((conv_dim, 3), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
        seq_x = mixed_qkv[bos:eos].t()  # [C, L]
        padded = torch.cat([init_s, seq_x], dim=1)  # [C, L+3]
        # Update conv_states with last 3 raw inputs
        conv_states[slot, :, :3] = padded[:, -3:].to(conv_states.dtype)
        # 4-tap depthwise conv matching causal_conv1d_fn tap rounding
        seq_len = eos - bos
        if w_is_fp32:
            pf = padded.float()
            acc = (
                pf[:, 0:seq_len] * w[:, 0:1]
                + pf[:, 1 : seq_len + 1] * w[:, 1:2]
                + pf[:, 2 : seq_len + 2] * w[:, 2:3]
                + pf[:, 3 : seq_len + 3] * w[:, 3:4]
            )
        else:
            acc = (
                (padded[:, 0:seq_len] * w[:, 0:1]).float()
                + (padded[:, 1 : seq_len + 1] * w[:, 1:2]).float()
                + (padded[:, 2 : seq_len + 2] * w[:, 2:3]).float()
                + (padded[:, 3 : seq_len + 3] * w[:, 3:4]).float()
            )
        y = (acc / (1.0 + torch.exp(-acc))).to(torch.bfloat16)
        out_mixed[bos:eos] = y.t()

    v_dim = num_householder * num_heads * head_v_dim
    k_dim = num_householder * num_heads * head_k_dim
    v = out_mixed[:, :v_dim].reshape(num_tokens, num_householder, num_heads, head_v_dim).contiguous()
    k = out_mixed[:, v_dim : v_dim + k_dim].reshape(num_tokens, num_householder, num_heads, head_k_dim).contiguous()
    q = out_mixed[:, v_dim + k_dim :].reshape(num_tokens, num_heads, head_k_dim).contiguous()

    a_f = a.float()
    if decay_upper is not None:
        a_f = torch.minimum(a_f, decay_upper.float())
        if a.dtype == torch.bfloat16:
            a_f = a_f.to(torch.bfloat16).float()
    log_alpha = -A_log.float().exp() * F.softplus(a_f + dt_bias.float())
    alpha = log_alpha.exp()
    beta = b.float().sigmoid().reshape(num_tokens, num_householder, num_heads)
    return q, k, v, alpha, beta


@torch.no_grad()
def verify_and_benchmark_fused_conv(
    *,
    num_heads: int = 24,
    bench_lens: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192),
    warmup: int = 5,
    iters: int = 20,
    seed: int = 42,
) -> dict:
    """Verify exactness & 256 MiB Cold-L2 speedup of `gdp_prefill_fused_conv_sm120`."""
    if not torch.cuda.is_available():
        raise RuntimeError("verify_and_benchmark_fused_conv requires a CUDA GPU")
    fused_op = _get_cuda_fused_conv_prefill_op()
    unfused_op = _get_cuda_prefill_op()
    if fused_op is None or unfused_op is None:
        raise RuntimeError("qf_gdp_prefill_sm120 ops are not compiled in qfuse_ext on this device")

    torch.manual_seed(seed)
    device = torch.device("cuda")
    n_h, k_dim, v_dim = 3, 128, 64
    conv_dim = num_heads * (n_h * v_dim + n_h * k_dim + k_dim)
    z_dim = num_heads * v_dim
    proj_dim = z_dim + conv_dim + n_h * num_heads + num_heads  # 18528 for H=24

    def _run_case(name, lens, has_init_list, slots_list, *, strided=True, transposed_cs=False, use_upper=True, w_dtype=torch.bfloat16):
        total_t = sum(lens)
        cu = [0]
        for l in lens:
            cu.append(cu[-1] + l)
        cu_t = torch.tensor(cu, dtype=torch.int32, device=device)
        slots_t = torch.tensor(slots_list, dtype=torch.int32, device=device)
        has_init_t = torch.tensor(has_init_list, dtype=torch.bool, device=device)
        pool = max(max(slots_list, default=0) + 2, 4)

        if strided:
            proj = torch.randn((total_t, proj_dim), dtype=torch.bfloat16, device=device) * 0.5
            _, mixed_qkv, b_in, a_in = proj.split([z_dim, conv_dim, n_h * num_heads, num_heads], dim=-1)
        else:
            mixed_qkv = torch.randn((total_t, conv_dim), dtype=torch.bfloat16, device=device) * 0.5
            b_in = torch.randn((total_t, n_h * num_heads), dtype=torch.bfloat16, device=device) * 0.5
            a_in = torch.randn((total_t, num_heads), dtype=torch.bfloat16, device=device) * 0.5

        conv_w = torch.randn((conv_dim, 4), dtype=w_dtype, device=device) * 0.25
        A_log = torch.randn((num_heads,), dtype=torch.float32, device=device) * 0.3 - 1.0
        dt_bias = torch.randn((num_heads,), dtype=torch.float32, device=device) * 0.5
        decay_upper = (torch.randn((num_heads,), dtype=torch.float32, device=device) * 0.5 + 1.0) if use_upper else None

        if transposed_cs:
            cs_ref = torch.randn((pool, 3, conv_dim), dtype=torch.bfloat16, device=device).transpose(1, 2)
            cs_f = cs_ref.transpose(1, 2).clone().transpose(1, 2)
        else:
            cs_ref = torch.randn((pool, conv_dim, 3), dtype=torch.bfloat16, device=device)
            cs_f = cs_ref.clone()
        ssm_ref = torch.randn((pool, num_heads, v_dim, k_dim), dtype=torch.float32, device=device) * 0.1
        ssm_f = ssm_ref.clone()

        q_r, k_r, v_r, alpha_r, beta_r = _ref_causal_conv1d_silu_and_gates(
            mixed_qkv, a_in, b_in, conv_w, A_log, dt_bias, decay_upper,
            cs_ref, slots_t, cu_t, has_init_t,
            num_heads=num_heads, num_householder=n_h, head_k_dim=k_dim, head_v_dim=v_dim,
        )
        out_ref = unfused_op(q_r, k_r, v_r, alpha_r, beta_r, ssm_ref, slots_t, cu_t, True)
        out_f = gdp_prefill_fused_conv_sm120(
            mixed_qkv=mixed_qkv, a=a_in, b=b_in, conv_weights=conv_w,
            A_log=A_log, dt_bias=dt_bias, decay_upper=decay_upper,
            conv_states=cs_f, ssm_states=ssm_f, cache_indices=slots_t,
            cu_seqlens=cu_t, has_initial_state=has_init_t,
        )
        torch.cuda.synchronize()

        out_diff = (out_f.float() - out_ref.float()).abs().max().item()
        out_cos = torch.nn.functional.cosine_similarity(
            out_f.float().flatten(), out_ref.float().flatten(), dim=0
        ).item()
        ssm_diff = (ssm_f - ssm_ref).abs().max().item()
        cs_diff = (cs_f.float() - cs_ref.float()).abs().max().item()
        assert cs_diff == 0.0, f"{name}: conv_states mismatch {cs_diff}"
        assert out_cos > 0.9999 and out_diff < 5e-2, f"{name}: out_diff={out_diff}, cos={out_cos}"
        assert ssm_diff < 5e-2, f"{name}: ssm_diff={ssm_diff}"
        return {"name": name, "out_cos": out_cos, "out_diff": out_diff, "ssm_diff": ssm_diff, "cs_diff": cs_diff}

    accuracy = [
        _run_case("b1_t1_init", [1], [True], [0]),
        _run_case("b1_t2_init", [2], [True], [1]),
        _run_case("b1_t3_noinit", [3], [False], [0]),
        _run_case("b1_t15_transposed_cs", [15], [True], [0], transposed_cs=True),
        _run_case("b1_t16_fp32w", [16], [True], [0], w_dtype=torch.float32),
        _run_case("b1_t17_init", [17], [True], [2], use_upper=False),
        _run_case("b1_t512_init", [512], [True], [0]),
        _run_case("b1_t4096_multistrip", [4096], [True], [0]),
        _run_case(
            "varlen_mixed_pad",
            [1, 2, 16, 17, 63, 0, 128, 3, 19],
            [True, False, True, True, False, False, True, True, False],
            [0, 1, 2, 3, 4, 5, 6, 7, -1],
            transposed_cs=True,
        ),
    ]

    # 256 MiB Cold-L2 benchmark: Fused vs Unfused (gdp_prefill_sm120 alone, lower-bounding gain)
    flush_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=device)
    benchmarks = []
    for t in bench_lens:
        proj = torch.randn((t, proj_dim), dtype=torch.bfloat16, device=device) * 0.5
        _, mixed_qkv, b_in, a_in = proj.split([z_dim, conv_dim, n_h * num_heads, num_heads], dim=-1)
        conv_w = torch.randn((conv_dim, 4), dtype=torch.bfloat16, device=device) * 0.25
        A_log = torch.randn((num_heads,), dtype=torch.float32, device=device) * 0.3 - 1.0
        dt_bias = torch.randn((num_heads,), dtype=torch.float32, device=device) * 0.5
        decay_upper = torch.randn((num_heads,), dtype=torch.float32, device=device) * 0.5 + 1.0
        cs = torch.zeros((2, conv_dim, 3), dtype=torch.bfloat16, device=device)
        ssm = torch.zeros((2, num_heads, v_dim, k_dim), dtype=torch.float32, device=device)
        slots_t = torch.tensor([0], dtype=torch.int32, device=device)
        cu_t = torch.tensor([0, t], dtype=torch.int32, device=device)
        has_init_t = torch.tensor([False], dtype=torch.bool, device=device)

        q_u = torch.randn((t, num_heads, k_dim), dtype=torch.bfloat16, device=device)
        k_u = torch.randn((t, n_h, num_heads, k_dim), dtype=torch.bfloat16, device=device)
        v_u = torch.randn((t, n_h, num_heads, v_dim), dtype=torch.bfloat16, device=device)
        al_u = torch.full((t, num_heads), 0.95, dtype=torch.float32, device=device)
        bt_u = torch.full((t, n_h, num_heads), 0.5, dtype=torch.float32, device=device)

        for _ in range(warmup):
            gdp_prefill_fused_conv_sm120(
                mixed_qkv=mixed_qkv, a=a_in, b=b_in, conv_weights=conv_w,
                A_log=A_log, dt_bias=dt_bias, decay_upper=decay_upper,
                conv_states=cs, ssm_states=ssm, cache_indices=slots_t,
                cu_seqlens=cu_t, has_initial_state=has_init_t,
            )
            unfused_op(q_u, k_u, v_u, al_u, bt_u, ssm, slots_t, cu_t, True)
        torch.cuda.synchronize()

        def _time_cold(fn):
            times = []
            for _ in range(iters):
                flush_buf.zero_()
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                fn()
                e_ev.record()
                torch.cuda.synchronize()
                times.append(s_ev.elapsed_time(e_ev) * 1000.0)
            times.sort()
            return times[len(times) // 2]

        fused_us = _time_cold(
            lambda: gdp_prefill_fused_conv_sm120(
                mixed_qkv=mixed_qkv, a=a_in, b=b_in, conv_weights=conv_w,
                A_log=A_log, dt_bias=dt_bias, decay_upper=decay_upper,
                conv_states=cs, ssm_states=ssm, cache_indices=slots_t,
                cu_seqlens=cu_t, has_initial_state=has_init_t,
            )
        )
        core_only_us = _time_cold(
            lambda: unfused_op(q_u, k_u, v_u, al_u, bt_u, ssm, slots_t, cu_t, True)
        )
        benchmarks.append(
            {
                "T": t,
                "fused_conv_gdp_us": round(fused_us, 2),
                "core_gdp_only_us": round(core_only_us, 2),
                "delta_vs_core_us": round(fused_us - core_only_us, 2),
            }
        )
    return {"accuracy": accuracy, "benchmarks": benchmarks}


if __name__ == "__main__":
    import json

    print(json.dumps(verify_and_benchmark_fused_conv(), indent=2))
