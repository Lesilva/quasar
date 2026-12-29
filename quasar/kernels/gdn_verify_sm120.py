# SPDX-License-Identifier: Apache-2.0
"""Quasar SM120/SM121 AOT CUDA PDL Fused GDN Target-Verify Kernels.

Replaces SGLang's slow Triton GDN target-verify fallbacks across:
  - Qwen4-35B-A3B (30 GDN layers, HK=16, HV=32, K=128, V=128, DFlash2 steps=4,6,8, L=32)
  - Agent-Venus-125B (36 GDN layers, HK=16, HV=48, K=128, V=128, NEXTN steps=4, L=16)
  - Future GDN models (arbitrary HV % HK == 0, K=128, V=128, steps=1..16, B=1..64)

Supports BOTH SGLang target-verify modes cleanly with zero spills and 100% CUDA-Graph safety:
  1. `try_gdn_replayssm_verify_sm120`:
     Drop-in replacement for `gdn_replayssm_spec_circular_kernel` (live production path when
     `--enable-linear-replayssm-spec` is active). Supports BF16/FP32 checkpoints, BF16/FP32
     rings (`L in {16, 32, 64}`), compact residual & exact-raw modes, and strided `q/k/v`.
  2. `try_gdn_recurrent_verify_sm120`:
     Drop-in replacement for `fused_sigmoid_gating_delta_rule_update` (standard non-ReplaySSM
     verify: dense `intermediate_states_buffer`, lossless `(u, k, g)` tuples, or state update).
     Runs the entire `steps`-token recurrence 100% in FP32 warp registers (`S[4][4]`).

Environment controls:
  - ``QUASAR_GDN_VERIFY_SM120`` (default ``"1"``): set ``"0"`` to fall back to Triton.
  - ``QUASAR_GDN_VERIFY_PDL`` (default ``"1"``): enable SM120/SM121 PDL stream overlap.
  - ``QUASAR_GDN_VERIFY_MAX_B`` (default ``"64"``): max batch size for the AOT CUDA path.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_LOGGED_REPLAYSSM = False
_LOGGED_RECURRENT = False
_INDEX_DTYPES = (torch.int32, torch.int64)
_STATE_DTYPES = (torch.bfloat16, torch.float32)


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _default_pdl() -> bool:
    return _env_flag("QUASAR_GDN_VERIFY_PDL", "1")


def _max_batch() -> int:
    try:
        return int(os.environ.get("QUASAR_GDN_VERIFY_MAX_B", "64"))
    except ValueError:
        return 64


@functools.lru_cache(maxsize=1)
def _is_sm12x_device() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _get_ext():
    from quasar.runtime.moe import _load_ext

    return _load_ext()


def enabled() -> bool:
    # Cold-L2 SM120 sweep + live Qwen4-35B verification showed Triton GDN verify is faster
    # across ReplaySSM (10.2-26.6 us vs 16.4-75.8 us) and ties/beats recurrent verify at B=1 & B>=4;
    # keep AOT CUDA GDN verify opt-in until warp-parallel ReplaySSM + adaptive cache_steps tuning lands.
    if not _env_flag("QUASAR_GDN_VERIFY_SM120", "0"):
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "gdn_replayssm_verify_sm120")


def _inner_contiguous_1d_or_more(t: torch.Tensor) -> bool:
    return t.numel() == 0 or t[:1].is_contiguous()


def _aligned_bytes(t: torch.Tensor, align_bytes: int) -> bool:
    elem = t.element_size()
    if (t.data_ptr() % align_bytes) != 0:
        return False
    if t.ndim >= 2 and ((t.stride(0) * elem) % align_bytes) != 0:
        return False
    return True


def can_use_gdn_replayssm_verify_sm120(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    checkpoint_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    rawv_cache: Optional[torch.Tensor],
    rawk_cache: Optional[torch.Tensor],
    beta_cache: Optional[torch.Tensor],
    out: torch.Tensor,
    query_start_loc: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    replay_indices: torch.Tensor,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    max_cache_len: int,
    max_spec_len: int,
) -> bool:
    if not enabled() or torch.compiler.is_compiling():
        return False
    # Cold-L2 SM120 sweep showed Triton ReplaySSM is faster (10.2-26.6 us vs 16.4-75.8 us);
    # keep AOT CUDA ReplaySSM opt-in until warp-parallel ring replay is tuned.
    if not _env_flag("QUASAR_GDN_VERIFY_REPLAYSSM_SM120", "0"):
        return False
    if not q.is_cuda or q.ndim != 3 or k.ndim != 3 or v.ndim != 3 or out.ndim != 3:
        return False
    if a.ndim != 2 or b.ndim != 2:
        return False
    if (
        q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
        or a.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
    ):
        return False
    if q.shape[-1] != 128 or k.shape[-1] != 128 or v.shape[-1] != 128 or out.shape[-1] != 128:
        return False
    H = q.shape[1]
    HV = v.shape[1]
    if H <= 0 or HV <= 0 or (HV % H) != 0 or k.shape[1] != H or out.shape[1] != HV:
        return False
    B = query_start_loc.shape[0] - 1
    if B <= 0 or B > _max_batch():
        return False
    if max_spec_len < 1 or max_spec_len > 16:
        return False
    if max_cache_len <= 0 or (max_cache_len & (max_cache_len - 1)) != 0 or max_cache_len > 64:
        return False
    if checkpoint_state.dtype not in _STATE_DTYPES or checkpoint_state.ndim != 4:
        return False
    if tuple(checkpoint_state.shape[1:]) != (HV, 128, 128):
        return False
    if d_cache.dtype not in _STATE_DTYPES or d_cache.dtype != k_cache.dtype:
        return False
    if d_cache.ndim != 4 or k_cache.ndim != 4 or g_cache.ndim != 3:
        return False
    if tuple(d_cache.shape[1:]) != (HV, max_cache_len, 128):
        return False
    if tuple(k_cache.shape[1:]) != (H, max_cache_len, 128):
        return False
    if tuple(g_cache.shape[1:]) != (HV, max_cache_len) or g_cache.dtype != torch.float32:
        return False
    if A_log.dtype not in _STATE_DTYPES or dt_bias.dtype not in _STATE_DTYPES:
        return False
    if not A_log.is_contiguous() or not dt_bias.is_contiguous():
        return False
    if (
        query_start_loc.dtype not in _INDEX_DTYPES
        or ssm_state_indices.dtype not in _INDEX_DTYPES
        or replay_indices.dtype not in _INDEX_DTYPES
        or write_pos.dtype != torch.int32
        or cache_base.dtype != torch.int32
        or is_flush.dtype != torch.int8
    ):
        return False
    if ssm_state_indices.shape[0] < B or replay_indices.shape[0] < B:
        return False

    # Validate optional residual / exact-raw caches
    has_raw = rawv_cache is not None and rawk_cache is not None
    if (rawv_cache is None) != (rawk_cache is None):
        return False
    if beta_cache is not None and not has_raw:
        return False
    if has_raw:
        if rawv_cache.dtype != torch.bfloat16 or rawk_cache.dtype != torch.bfloat16:
            return False
        if rawv_cache.shape != d_cache.shape or rawk_cache.shape != k_cache.shape:
            return False
        if not (_inner_contiguous_1d_or_more(rawv_cache) and _inner_contiguous_1d_or_more(rawk_cache)):
            return False
        if not _aligned_bytes(rawk_cache, 8):
            return False
    if beta_cache is not None:
        if beta_cache.dtype != torch.float32 or beta_cache.shape != g_cache.shape:
            return False
        if not _inner_contiguous_1d_or_more(beta_cache):
            return False

    # Inner contiguity & vectorized alignment checks (8B for uint2 BF16x4, 16B for uint4/float4)
    for t in (q, k, v, a, b, out, checkpoint_state, d_cache, k_cache, g_cache):
        if not _inner_contiguous_1d_or_more(t):
            return False
    if not (_aligned_bytes(q, 8) and _aligned_bytes(k, 8)):
        return False
    if not _aligned_bytes(checkpoint_state, 16):
        return False
    if not _aligned_bytes(k_cache, 16 if k_cache.dtype == torch.float32 else 8):
        return False
    return True


def try_gdn_replayssm_verify_sm120(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    checkpoint_state: torch.Tensor,
    d_cache: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    rawv_cache: Optional[torch.Tensor],
    rawk_cache: Optional[torch.Tensor],
    beta_cache: Optional[torch.Tensor],
    out: torch.Tensor,
    query_start_loc: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    replay_indices: torch.Tensor,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    max_cache_len: int,
    max_spec_len: int,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = -1,
    pdl: Optional[bool] = None,
) -> bool:
    """Run SM120/SM121 AOT PDL ReplaySSM GDN verify in-place into ``out``.

    Returns True if executed, False if caller should fall back to Triton.
    """
    if not enabled() or not _env_flag("QUASAR_GDN_VERIFY_REPLAYSSM_SM120", "0"):
        return False
    if is_flush.dtype != torch.int8:
        is_flush = is_flush.to(torch.int8)
    if not can_use_gdn_replayssm_verify_sm120(
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        checkpoint_state=checkpoint_state,
        d_cache=d_cache,
        k_cache=k_cache,
        g_cache=g_cache,
        rawv_cache=rawv_cache,
        rawk_cache=rawk_cache,
        beta_cache=beta_cache,
        out=out,
        query_start_loc=query_start_loc,
        ssm_state_indices=ssm_state_indices,
        replay_indices=replay_indices,
        write_pos=write_pos,
        cache_base=cache_base,
        is_flush=is_flush,
        max_cache_len=max_cache_len,
        max_spec_len=max_spec_len,
    ):
        return False

    ext = _get_ext()
    if ext is None or not hasattr(ext, "gdn_replayssm_verify_sm120"):
        return False

    global _LOGGED_REPLAYSSM
    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    if not _LOGGED_REPLAYSSM:
        _LOGGED_REPLAYSSM = True
        logger.info(
            "Quasar: SM120/SM121 AOT PDL GDN ReplaySSM Verify active "
            "(first=(B=%d, H=%d, HV=%d, L=%d, steps<=%d, state=%s), pdl=%s)",
            int(query_start_loc.shape[0] - 1),
            int(q.shape[1]),
            int(v.shape[1]),
            int(max_cache_len),
            int(max_spec_len),
            str(checkpoint_state.dtype).replace("torch.", ""),
            use_pdl,
        )

    eff_scale = float(scale if scale is not None else (q.shape[-1] ** -0.5))
    ext.gdn_replayssm_verify_sm120(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        checkpoint_state,
        d_cache,
        k_cache,
        g_cache,
        rawv_cache,
        rawk_cache,
        beta_cache,
        out,
        query_start_loc,
        ssm_state_indices,
        replay_indices,
        write_pos,
        cache_base,
        is_flush,
        eff_scale,
        int(max_spec_len),
        bool(use_qk_l2norm_in_kernel),
        int(null_block_id),
        use_pdl,
    )
    return True


def can_use_gdn_recurrent_verify_sm120(
    *,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: Optional[torch.Tensor],
    initial_state_indices: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.Tensor],
    intermediate_states_buffer: Optional[torch.Tensor],
    intermediate_state_indices: Optional[torch.Tensor],
    retrieve_parent_token: Optional[torch.Tensor],
    u_states_buffer: Optional[torch.Tensor],
    k_states_buffer: Optional[torch.Tensor],
    g_states_buffer: Optional[torch.Tensor],
    cache_steps: Optional[int] = None,
    is_kda: bool = False,
    cache_ring: bool = False,
) -> bool:
    if not enabled() or torch.compiler.is_compiling():
        return False
    if is_kda or cache_ring or retrieve_parent_token is not None:
        return False
    if not q.is_cuda or q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return False
    if (
        q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
        or a.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
    ):
        return False
    if q.shape[-1] != 128 or k.shape[-1] != 128 or v.shape[-1] != 128:
        return False
    H = k.shape[2]
    HV = v.shape[2]
    if H <= 0 or HV <= 0 or (HV % H) != 0 or q.shape[2] != H:
        return False
    N = (cu_seqlens.shape[0] - 1) if cu_seqlens is not None else k.shape[0]
    if N <= 0 or N > _max_batch():
        return False
    # Cold-L2 SM120 gating: dense recurrent verify wins 1.11x-1.17x at B=2 (all S) and B=4 (HV<=32, S<=4);
    # lossless tuples and larger batches (B>=8) stay on Triton unless QUASAR_GDN_VERIFY_RECURRENT_ALL=1.
    if not _env_flag("QUASAR_GDN_VERIFY_RECURRENT_ALL", "0"):
        if u_states_buffer is not None:
            return False
        t_steps = int(k.shape[1]) if cu_seqlens is None else max(1, int(k.shape[1]) // max(1, N))
        if not (N <= 2 or (N <= 4 and HV <= 32 and t_steps <= 4)):
            return False
    if A_log.dtype not in _STATE_DTYPES or dt_bias.dtype not in _STATE_DTYPES:
        return False
    if not A_log.is_contiguous() or not dt_bias.is_contiguous():
        return False
    if q.stride(3) != 1 or q.stride(2) != 128 or k.stride(3) != 1 or k.stride(2) != 128:
        return False
    if v.stride(3) != 1 or v.stride(2) != 128:
        return False
    if a.stride(-1) != 1 or b.stride(-1) != 1:
        return False
    # 8-byte alignment for vectorized uint2 BF16x4 loads on q, k, v
    if (
        (q.data_ptr() & 7) != 0
        or ((q.stride(1) * 2) & 7) != 0
        or (k.data_ptr() & 7) != 0
        or ((k.stride(1) * 2) & 7) != 0
        or (v.data_ptr() & 7) != 0
        or ((v.stride(1) * 2) & 7) != 0
    ):
        return False
    if cu_seqlens is not None:
        if not cu_seqlens.is_contiguous() or cu_seqlens.dtype not in _INDEX_DTYPES:
            return False
    if initial_state_source is not None:
        if initial_state_indices is None:
            return False
        if initial_state_source.dtype not in _STATE_DTYPES or initial_state_source.ndim != 4:
            return False
        if tuple(initial_state_source.shape[1:]) != (HV, 128, 128):
            return False
        if not _inner_contiguous_1d_or_more(initial_state_source):
            return False
        align_h0 = 16 if initial_state_source.dtype == torch.float32 else 8
        if not _aligned_bytes(initial_state_source, align_h0):
            return False
        if (
            not initial_state_indices.is_contiguous()
            or initial_state_indices.dtype not in _INDEX_DTYPES
            or initial_state_indices.shape[0] < N
        ):
            return False
    if intermediate_states_buffer is not None:
        if intermediate_state_indices is None:
            return False
        if intermediate_states_buffer.dtype not in _STATE_DTYPES or intermediate_states_buffer.ndim != 5:
            return False
        if tuple(intermediate_states_buffer.shape[2:]) != (HV, 128, 128):
            return False
        # Triton indexes dense intermediate snapshots as `cache_idx * cache_steps * HV * K * V + step * HV * K * V`;
        # under adaptive verify (`cache_steps < buffer.shape[1]`) or BF16 per-step rounding, fall back to Triton.
        step_elems = HV * 128 * 128
        if intermediate_states_buffer.stride(1) != step_elems:
            return False
        if cache_steps is not None and intermediate_states_buffer.stride(0) != int(cache_steps) * step_elems:
            return False
        if initial_state_source is not None and initial_state_source.dtype == torch.bfloat16:
            return False
        if not _inner_contiguous_1d_or_more(intermediate_states_buffer):
            return False
        align_i = 16 if intermediate_states_buffer.dtype == torch.float32 else 8
        if not _aligned_bytes(intermediate_states_buffer, align_i):
            return False
        if (
            not intermediate_state_indices.is_contiguous()
            or intermediate_state_indices.dtype not in _INDEX_DTYPES
            or intermediate_state_indices.shape[0] < N
        ):
            return False
    if u_states_buffer is not None:
        if (
            k_states_buffer is None
            or g_states_buffer is None
            or intermediate_state_indices is None
            or intermediate_states_buffer is not None
        ):
            return False
        if (
            u_states_buffer.dtype != torch.float32
            or k_states_buffer.dtype != torch.float32
            or g_states_buffer.dtype != torch.float32
        ):
            return False
        if (
            not _inner_contiguous_1d_or_more(u_states_buffer)
            or not _inner_contiguous_1d_or_more(k_states_buffer)
            or not _inner_contiguous_1d_or_more(g_states_buffer)
        ):
            return False
        if not (_aligned_bytes(u_states_buffer, 16) and _aligned_bytes(k_states_buffer, 16)):
            return False
        if (
            not intermediate_state_indices.is_contiguous()
            or intermediate_state_indices.dtype not in _INDEX_DTYPES
            or intermediate_state_indices.shape[0] < N
        ):
            return False
    return True


def try_gdn_recurrent_verify_sm120(
    *,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: Optional[torch.Tensor],
    initial_state_indices: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = True,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    disable_state_update: bool = True,
    intermediate_states_buffer: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
    cache_steps: Optional[int] = None,
    retrieve_parent_token: Optional[torch.Tensor] = None,
    round_beta_to_input_dtype: bool = False,
    u_states_buffer: Optional[torch.Tensor] = None,
    k_states_buffer: Optional[torch.Tensor] = None,
    g_states_buffer: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    """Run SM120/SM121 AOT PDL Recurrent GDN verify (dense snapshots or lossless tuples).

    Returns output tensor of shape ``v.shape``, or None if caller should fall back to Triton.
    """
    if not can_use_gdn_recurrent_verify_sm120(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        intermediate_states_buffer=intermediate_states_buffer,
        intermediate_state_indices=intermediate_state_indices,
        retrieve_parent_token=retrieve_parent_token,
        u_states_buffer=u_states_buffer,
        k_states_buffer=k_states_buffer,
        g_states_buffer=g_states_buffer,
        cache_steps=cache_steps,
    ):
        return None

    ext = _get_ext()
    if ext is None or not hasattr(ext, "gdn_recurrent_verify_sm120"):
        return None

    global _LOGGED_RECURRENT
    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    if not _LOGGED_RECURRENT:
        _LOGGED_RECURRENT = True
        mode = (
            "dense_inter"
            if intermediate_states_buffer is not None
            else ("lossless_tuples" if u_states_buffer is not None else "update")
        )
        N = int((cu_seqlens.shape[0] - 1) if cu_seqlens is not None else k.shape[0])
        logger.info(
            "Quasar: SM120/SM121 AOT PDL GDN Recurrent Verify active "
            "(first=(N=%d, T=%d, H=%d, HV=%d, mode=%s), pdl=%s)",
            N,
            int(k.shape[1]),
            int(k.shape[2]),
            int(v.shape[2]),
            mode,
            use_pdl,
        )

    eff_scale = float(scale if scale is not None else (k.shape[-1] ** -0.5))
    return ext.gdn_recurrent_verify_sm120(
        A_log,
        dt_bias,
        q,
        k,
        v,
        a,
        b,
        initial_state_source,
        initial_state_indices,
        cu_seqlens,
        intermediate_states_buffer,
        intermediate_state_indices,
        u_states_buffer,
        k_states_buffer,
        g_states_buffer,
        eff_scale,
        float(softplus_beta),
        float(softplus_threshold),
        bool(use_qk_l2norm_in_kernel),
        bool(disable_state_update),
        bool(round_beta_to_input_dtype),
        use_pdl,
    )
