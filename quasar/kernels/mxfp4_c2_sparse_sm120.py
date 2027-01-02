# SPDX-License-Identifier: Apache-2.0
"""Quasar SM120/SM121 AOT CUDA PDL Compact-Sparse C2 Dynamic Clamped-ReLU^2 MoE.

Inspired by Hyperflare ``b12x #786``, exploits the 80-90% exact zero sparsity of
``clamped_relu2`` intermediate activations in NemoChonk-Nano-95B MoE
(``H=768, I=4096, K=10, E=512``) in ZERO extra weight VRAM:

- Repacks Marlin ``w2 [E, 256, 1536] int32`` -> K-major ``w2_km [E, 4096, 384] uint8``
  (exact same ``1,572,864 B/expert``) and ``w2_scale [E, 128, 768]`` -> canonical
  ``w2_sf_km [E, 128, 768] uint8`` (exact same ``98,304 B/expert``) — in-place with
  0 B extra VRAM or out-of-place.
- Stage A compacts non-zero BF16 activations per route into strictly ascending
  ``(k_idx, bf16_val)`` pairs.
- Stage B executes dynamic sparse FC2 across both Decode (``M=1..128``) and Prefill
  (``M=129..4096+``), skipping 100% of zero channels and keeping hot expert ``W2``
  slices resident in SM120's L2.

Environment controls:
  - ``QUASAR_MXFP4_C2_SPARSE`` (default ``"auto"``): ``"auto"`` / ``"1"`` enables on
    SM120/SM121 when compiled; ``"0"`` disables.
  - ``QUASAR_MXFP4_C2_SPARSE_MIN_M`` (default ``"1"``): min batch tokens routed to C2 sparse.
  - ``QUASAR_MXFP4_C2_SPARSE_MAX_M`` (default ``"4096"``): max batch tokens routed to C2 sparse.
  - ``QUASAR_MXFP4_C2_SPARSE_PDL`` (default follows ``QUASAR_MXFP4_MOE_PDL``, ``"1"``).
  - ``QUASAR_MXFP4_PREFILL_SPARSE_MASK`` (default ``"0"``): enables Resident-Marlin
    Block-Sparse W4A8 TC Prefill mask skipping when set to ``"1"``.
  - ``QUASAR_MXFP4_C2_UNIONK_DECODE`` (default ``"1"``): live NemoChonk decode
    dispatch to zero-extra-VRAM Resident-Marlin Union-K BF16-TC (`M in [32, 128]`).
  - ``QUASAR_MXFP4_C2_UNIONK_DECODE_MIN_M`` (or alias ``QUASAR_MXFP4_C2_UNIONK_MIN_M``,
    default ``"32"``) & ``QUASAR_MXFP4_C2_UNIONK_DECODE_MAX_M`` (default ``"128"``): decode token window.
  - ``QUASAR_MXFP4_LOG_SPARSITY`` (default ``"0"``): one-shot real prefill block-sparsity
    profiler on the first prefill chunk ``T >= 2048``.
"""

from __future__ import annotations

import argparse
import functools
import logging
import os
from typing import Optional, Sequence

import torch

logger = logging.getLogger(__name__)

SUPPORTED_HIDDEN = 768
SUPPORTED_INTER = 4096
SUPPORTED_TOPK = 10
DEFAULT_MIN_M = 1
DEFAULT_MAX_M = 4096
DECODE_MAX_M = 128
UNIONK_DECODE_DEFAULT_MIN_M = 32
UNIONK_DECODE_DEFAULT_MAX_M = 128

_PREALLOC_DEVICES: set[int] = set()
_LOGGED_ACTIVE = False

_UE8M0_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt
    for dt in (getattr(torch, "float8_e8m0fnu", None), torch.uint8)
    if dt is not None
)

_E2M1_LUT_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def min_m() -> int:
    return max(1, _env_int("QUASAR_MXFP4_C2_SPARSE_MIN_M", DEFAULT_MIN_M))


def max_m() -> int:
    return max(0, _env_int("QUASAR_MXFP4_C2_SPARSE_MAX_M", DEFAULT_MAX_M))


def _default_pdl() -> bool:
    if "QUASAR_MXFP4_C2_SPARSE_PDL" in os.environ:
        return _env_flag("QUASAR_MXFP4_C2_SPARSE_PDL", "1")
    return _env_flag("QUASAR_MXFP4_MOE_PDL", "1")


@functools.lru_cache(maxsize=1)
def _is_sm12x_device() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _get_ext():
    from quasar.runtime.moe import _load_ext

    return _load_ext()


def enabled() -> bool:
    """Return True iff Compact-Sparse C2 MXFP4 kernels are enabled and compiled."""
    raw = os.environ.get("QUASAR_MXFP4_C2_SPARSE", "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if max_m() < min_m():
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return (
        ext is not None
        and hasattr(ext, "qf_repack_marlin_w2_to_kmajor")
        and hasattr(ext, "qf_moe_mxfp4_c2_sparse_down")
    )


def fused_enabled() -> bool:
    if not enabled():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_moe_mxfp4_c2_sparse_fused")


def unionk_enabled() -> bool:
    """Return True iff Regime 1 Union-K BF16-TC FC2 kernel is enabled and compiled."""
    if not enabled():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_moe_mxfp4_c2_unionk_down_tc")


def unionk_marlin_enabled() -> bool:
    """Return True iff Resident-Marlin Union-K BF16-TC FC2 kernel is enabled and compiled."""
    if not enabled():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_moe_mxfp4_c2_unionk_down_marlin_tc")


def unionk_fused_marlin_enabled() -> bool:
    """Return True iff end-to-end Resident-Marlin Union-K BF16-TC fused MoE is compiled."""
    if not enabled():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_moe_mxfp4_c2_unionk_fused_marlin")


def unionk_decode_m_range() -> tuple[int, int]:
    """Return configured ``(min_m, max_m)`` token window for live NemoChonk Union-K decode."""
    if os.environ.get("QUASAR_MXFP4_C2_UNIONK_DECODE_MIN_M", "").strip():
        raw_lo = _env_int("QUASAR_MXFP4_C2_UNIONK_DECODE_MIN_M", UNIONK_DECODE_DEFAULT_MIN_M)
    else:
        raw_lo = _env_int("QUASAR_MXFP4_C2_UNIONK_MIN_M", UNIONK_DECODE_DEFAULT_MIN_M)
    lo = max(1, min(DECODE_MAX_M, raw_lo))
    hi = max(0, min(DECODE_MAX_M, _env_int("QUASAR_MXFP4_C2_UNIONK_DECODE_MAX_M", UNIONK_DECODE_DEFAULT_MAX_M)))
    return lo, hi


def unionk_decode_enabled() -> bool:
    """Return True iff ``QUASAR_MXFP4_C2_UNIONK_DECODE`` (default ``1``) live decode dispatch is active."""
    if not _env_flag("QUASAR_MXFP4_C2_UNIONK_DECODE", "1"):
        return False
    lo, hi = unionk_decode_m_range()
    if hi < lo:
        return False
    return unionk_fused_marlin_enabled()


def prefill_sparse_mask_default() -> bool:
    """Runtime default for Regime 2 block-sparse prefill mask (default False until benchmarked)."""
    return _env_flag("QUASAR_MXFP4_PREFILL_SPARSE_MASK", "0")


def prefill_sparse_enabled() -> bool:
    """Return True iff Regime 2 Resident-Marlin Block-Sparse W4A8 TC Prefill is compiled."""
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_moe_mxfp4_prefill_w4a8_sparse")


def prealloc(like: torch.Tensor, *, max_m_cap: int = DECODE_MAX_M) -> bool:
    """Preallocate grow-only CUDA-Graph-safe decode workspace (<= 128 tokens)."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_moe_mxfp4_c2_sparse_prealloc"):
        return False
    ok = bool(ext.qf_moe_mxfp4_c2_sparse_prealloc(like, max(int(max_m_cap), DECODE_MAX_M)))
    if ok:
        _PREALLOC_DEVICES.add(like.device.index or 0)
    return ok


def _log_active_once(mode: str, m: int, num_experts: int) -> None:
    global _LOGGED_ACTIVE
    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.info(
            "Quasar: SM120/SM121 AOT PDL Compact-Sparse C2 MXFP4 MoE active "
            "(mode=%s, first=(M=%d, E=%d, H=%d, I=%d, top_k=%d), range=[%d..%d], pdl=%s)",
            mode,
            m,
            num_experts,
            SUPPORTED_HIDDEN,
            SUPPORTED_INTER,
            SUPPORTED_TOPK,
            min_m(),
            max_m(),
            _default_pdl(),
        )


def repack_marlin_w2_to_kmajor(
    w2_marlin: torch.Tensor,
    w2_scale_marlin: torch.Tensor,
    *,
    in_place: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack Marlin MXFP4 ``w2`` & ``w2_scale`` into canonical K-major layout.

    - ``w2_marlin``: ``[E, 256, 1536] int32`` -> ``w2_km``: ``[E, 4096, 384] uint8``
    - ``w2_scale_marlin``: ``[E, 128, 768] uint8/float8_e8m0fnu`` -> ``w2_sf_km``: ``[E, 128, 768] uint8``

    When ``in_place=True``, overwrites ``w2_marlin`` and ``w2_scale_marlin`` in-place
    with ZERO extra VRAM and returns zero-copy uint8 views aliasing their storage.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_repack_marlin_w2_to_kmajor"):
        raise RuntimeError(
            "qfuse_ext.qf_repack_marlin_w2_to_kmajor is not compiled in this Quasar build"
        )
    if not w2_marlin.is_contiguous():
        if in_place:
            raise ValueError("in_place=True requires contiguous w2_marlin")
        w2_marlin = w2_marlin.contiguous()
    if not w2_scale_marlin.is_contiguous():
        if in_place:
            raise ValueError("in_place=True requires contiguous w2_scale_marlin")
        w2_scale_marlin = w2_scale_marlin.contiguous()
    return ext.qf_repack_marlin_w2_to_kmajor(
        w2_marlin,
        w2_scale_marlin.view(torch.uint8),
        bool(in_place),
    )


def can_use_c2_sparse_down(
    act_bf16: torch.Tensor,
    w2_km: torch.Tensor,
    w2_sf_km: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> bool:
    """Fast eligibility guard for ``mxfp4_c2_sparse_down``."""
    if not enabled() or torch.compiler.is_compiling():
        return False
    if (
        not act_bf16.is_cuda
        or act_bf16.dtype != torch.bfloat16
        or topk_ids.ndim != 2
        or topk_ids.shape[1] != SUPPORTED_TOPK
        or topk_weights.shape != topk_ids.shape
    ):
        return False
    m = int(topk_ids.shape[0])
    if m < min_m() or m > max_m():
        return False
    valid_act = (
        (act_bf16.ndim == 2 and act_bf16.shape == (m * SUPPORTED_TOPK, SUPPORTED_INTER))
        or (act_bf16.ndim == 3 and act_bf16.shape == (m, SUPPORTED_TOPK, SUPPORTED_INTER))
    )
    if not valid_act:
        return False
    if (
        not w2_km.is_cuda
        or not w2_sf_km.is_cuda
        or w2_km.device != act_bf16.device
        or w2_sf_km.device != act_bf16.device
        or not w2_km.is_contiguous()
        or not w2_sf_km.is_contiguous()
        or w2_km.ndim != 3
        or w2_sf_km.ndim != 3
        or w2_km.dtype != torch.uint8
        or w2_sf_km.dtype not in _UE8M0_DTYPES
        or w2_km.shape[0] != w2_sf_km.shape[0]
        or w2_km.shape[1:] != (SUPPORTED_INTER, SUPPORTED_HIDDEN // 2)
        or w2_sf_km.shape[1:] != (SUPPORTED_INTER // 32, SUPPORTED_HIDDEN)
    ):
        return False
    return True


def can_use_c2_sparse_fused(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_km: torch.Tensor,
    w2_sf_km: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> bool:
    """Fast eligibility guard for end-to-end ``mxfp4_c2_sparse_fused``."""
    if not fused_enabled() or torch.compiler.is_compiling():
        return False
    if (
        not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim != 2
        or hidden_states.shape[1] != SUPPORTED_HIDDEN
    ):
        return False
    m = int(hidden_states.shape[0])
    if m < min_m() or m > max_m():
        return False
    if (
        topk_ids.ndim != 2
        or topk_ids.shape != (m, SUPPORTED_TOPK)
        or topk_weights.shape != (m, SUPPORTED_TOPK)
        or not w1.is_cuda
        or not w1.is_contiguous()
        or w1.dtype != torch.int32
        or w1.ndim != 3
        or w1.shape[1] * 16 != SUPPORTED_HIDDEN
        or int(w1.shape[0]) > 2048
        or not w1_scale.is_cuda
        or not w1_scale.is_contiguous()
        or w1_scale.dtype not in _UE8M0_DTYPES
        or w1_scale.shape[0] != w1.shape[0]
        or not w2_km.is_cuda
        or not w2_km.is_contiguous()
        or w2_km.dtype != torch.uint8
        or w2_km.shape != (int(w1.shape[0]), SUPPORTED_INTER, SUPPORTED_HIDDEN // 2)
        or not w2_sf_km.is_cuda
        or not w2_sf_km.is_contiguous()
        or w2_sf_km.dtype not in _UE8M0_DTYPES
        or w2_sf_km.shape != (int(w1.shape[0]), SUPPORTED_INTER // 32, SUPPORTED_HIDDEN)
    ):
        return False
    return True


def mxfp4_c2_sparse_down(
    act_bf16: torch.Tensor,
    w2_km: torch.Tensor,
    w2_sf_km: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
    expert_offsets: Optional[torch.Tensor] = None,
    sorted_route_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compact-Sparse C2 dynamic sparse FC2 (Stage A compaction + Stage B sparse GEMM2 + top-k sum)."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_moe_mxfp4_c2_sparse_down"):
        raise RuntimeError(
            "qfuse_ext.qf_moe_mxfp4_c2_sparse_down is not compiled in this Quasar build"
        )

    if not act_bf16.is_contiguous():
        act_bf16 = act_bf16.contiguous()
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(dtype=torch.int32)
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(dtype=torch.float32)
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()
    if expert_offsets is not None:
        if expert_offsets.dtype != torch.int32:
            expert_offsets = expert_offsets.to(dtype=torch.int32)
        if not expert_offsets.is_contiguous():
            expert_offsets = expert_offsets.contiguous()
    if sorted_route_ids is not None:
        if sorted_route_ids.dtype != torch.int32:
            sorted_route_ids = sorted_route_ids.to(dtype=torch.int32)
        if not sorted_route_ids.is_contiguous():
            sorted_route_ids = sorted_route_ids.contiguous()

    dev_idx = act_bf16.device.index or 0
    if dev_idx not in _PREALLOC_DEVICES and not torch.cuda.is_current_stream_capturing():
        prealloc(act_bf16)

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    _log_active_once("down", int(topk_ids.shape[0]), int(w2_km.shape[0]))
    return ext.qf_moe_mxfp4_c2_sparse_down(
        act_bf16,
        w2_km,
        w2_sf_km.view(torch.uint8),
        topk_ids,
        topk_weights,
        out,
        use_pdl,
        expert_offsets,
        sorted_route_ids,
    )


def mxfp4_c2_sparse_fused(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_km: torch.Tensor,
    w2_sf_km: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    clamp_limit: Optional[float] = 16.0,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
    fc2_norm_weight: Optional[torch.Tensor] = None,
    fc2_norm_eps: float = 0.0,
) -> torch.Tensor:
    """End-to-end SM120 PDL MXFP4 MoE: Marlin GEMM1 + clamped_relu2 -> Compact-Sparse C2 FC2."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_moe_mxfp4_c2_sparse_fused"):
        raise RuntimeError(
            "qfuse_ext.qf_moe_mxfp4_c2_sparse_fused is not compiled in this Quasar build"
        )

    if not hidden_states.is_contiguous():
        hidden_states = hidden_states.contiguous()
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(dtype=torch.int32)
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(dtype=torch.float32)
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    dev_idx = hidden_states.device.index or 0
    if dev_idx not in _PREALLOC_DEVICES and not torch.cuda.is_current_stream_capturing():
        prealloc(hidden_states)

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    clim = float(clamp_limit) if clamp_limit is not None else 0.0
    _log_active_once("fused", int(hidden_states.shape[0]), int(w2_km.shape[0]))
    return ext.qf_moe_mxfp4_c2_sparse_fused(
        hidden_states,
        w1,
        w1_scale.view(torch.uint8),
        w2_km,
        w2_sf_km.view(torch.uint8),
        topk_ids,
        topk_weights,
        clim,
        out,
        use_pdl,
        fc2_norm_weight,
        float(fc2_norm_eps) if fc2_norm_weight is not None else 0.0,
    )


def can_use_c2_unionk_down_tc(
    act_bf16: torch.Tensor,
    w2_km: torch.Tensor,
    w2_sf_km: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> bool:
    """Fast eligibility guard for Regime 1 ``mxfp4_c2_unionk_down_tc`` (M = 16..128 target)."""
    if not unionk_enabled():
        return False
    if int(w2_km.shape[0]) > 2048:
        return False
    return can_use_c2_sparse_down(act_bf16, w2_km, w2_sf_km, topk_ids, topk_weights)


def mxfp4_c2_unionk_down_tc(
    act_bf16: torch.Tensor,
    w2_km: torch.Tensor,
    w2_sf_km: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
    expert_offsets: Optional[torch.Tensor] = None,
    sorted_route_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Regime 1: Union-K Compacted BF16 Tensor-Core FC2 (``mma.m16n8k16``) for ``M = 16..128``.

    Compacts the union of active ``k``-channels across each expert slot's ``<= 16`` grouped rows,
    reusing dequantized ``w2_km x w2_sf_km`` rows across all tokens in the slot via native SM120
    BF16 Tensor Cores (0 B extra weight VRAM).
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_moe_mxfp4_c2_unionk_down_tc"):
        raise RuntimeError(
            "qfuse_ext.qf_moe_mxfp4_c2_unionk_down_tc is not compiled in this Quasar build"
        )

    if not act_bf16.is_contiguous():
        act_bf16 = act_bf16.contiguous()
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(dtype=torch.int32)
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(dtype=torch.float32)
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()
    if expert_offsets is not None:
        if expert_offsets.dtype != torch.int32:
            expert_offsets = expert_offsets.to(dtype=torch.int32)
        if not expert_offsets.is_contiguous():
            expert_offsets = expert_offsets.contiguous()
    if sorted_route_ids is not None:
        if sorted_route_ids.dtype != torch.int32:
            sorted_route_ids = sorted_route_ids.to(dtype=torch.int32)
        if not sorted_route_ids.is_contiguous():
            sorted_route_ids = sorted_route_ids.contiguous()

    dev_idx = act_bf16.device.index or 0
    if dev_idx not in _PREALLOC_DEVICES and not torch.cuda.is_current_stream_capturing():
        prealloc(act_bf16)

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    _log_active_once("unionk_down_tc", int(topk_ids.shape[0]), int(w2_km.shape[0]))
    return ext.qf_moe_mxfp4_c2_unionk_down_tc(
        act_bf16,
        w2_km,
        w2_sf_km.view(torch.uint8),
        topk_ids,
        topk_weights,
        out,
        use_pdl,
        expert_offsets,
        sorted_route_ids,
    )


def can_use_c2_unionk_down_marlin_tc(
    act_bf16: torch.Tensor,
    w2_marlin: torch.Tensor,
    w2_scale_marlin: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> bool:
    """Fast eligibility guard for Resident-Marlin ``mxfp4_c2_unionk_down_marlin_tc`` (0 B extra VRAM)."""
    if not unionk_marlin_enabled() or torch.compiler.is_compiling():
        return False
    if (
        not act_bf16.is_cuda
        or act_bf16.dtype != torch.bfloat16
        or topk_ids.ndim != 2
        or topk_ids.shape[1] != SUPPORTED_TOPK
        or topk_weights.shape != topk_ids.shape
    ):
        return False
    m = int(topk_ids.shape[0])
    if m < min_m() or m > max_m():
        return False
    valid_act = (
        (act_bf16.ndim == 2 and act_bf16.shape == (m * SUPPORTED_TOPK, SUPPORTED_INTER))
        or (act_bf16.ndim == 3 and act_bf16.shape == (m, SUPPORTED_TOPK, SUPPORTED_INTER))
    )
    if not valid_act:
        return False
    if (
        not w2_marlin.is_cuda
        or not w2_scale_marlin.is_cuda
        or w2_marlin.device != act_bf16.device
        or w2_scale_marlin.device != act_bf16.device
        or not w2_marlin.is_contiguous()
        or not w2_scale_marlin.is_contiguous()
        or w2_marlin.ndim != 3
        or w2_scale_marlin.ndim != 3
        or w2_marlin.dtype != torch.int32
        or w2_scale_marlin.dtype not in _UE8M0_DTYPES
        or w2_marlin.shape[0] != w2_scale_marlin.shape[0]
        or int(w2_marlin.shape[0]) > 2048
        or int(w2_marlin.shape[1]) * int(w2_marlin.shape[2]) != 256 * 1536
        or int(w2_scale_marlin.shape[1]) * int(w2_scale_marlin.shape[2]) != 128 * 768
    ):
        return False
    return True


def mxfp4_c2_unionk_down_marlin_tc(
    act_bf16: torch.Tensor,
    w2_marlin: torch.Tensor,
    w2_scale_marlin: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
    expert_offsets: Optional[torch.Tensor] = None,
    sorted_route_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Resident-Marlin Direct-Read Union-K BF16 Tensor-Core FC2 (0 B extra weight VRAM).

    Directly consumes resident Marlin ``w2 [E, 256, 1536] int32`` & ``w2_scale [E, 128, 768]``
    shared with prefill via Marlin-Quad Union-K compaction and zero-SMEM mainloop BF16 TC MMA.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_moe_mxfp4_c2_unionk_down_marlin_tc"):
        raise RuntimeError(
            "qfuse_ext.qf_moe_mxfp4_c2_unionk_down_marlin_tc is not compiled in this Quasar build"
        )

    if not act_bf16.is_contiguous():
        act_bf16 = act_bf16.contiguous()
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(dtype=torch.int32)
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(dtype=torch.float32)
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()
    if expert_offsets is not None:
        if expert_offsets.dtype != torch.int32:
            expert_offsets = expert_offsets.to(dtype=torch.int32)
        if not expert_offsets.is_contiguous():
            expert_offsets = expert_offsets.contiguous()
    if sorted_route_ids is not None:
        if sorted_route_ids.dtype != torch.int32:
            sorted_route_ids = sorted_route_ids.to(dtype=torch.int32)
        if not sorted_route_ids.is_contiguous():
            sorted_route_ids = sorted_route_ids.contiguous()

    dev_idx = act_bf16.device.index or 0
    if dev_idx not in _PREALLOC_DEVICES and not torch.cuda.is_current_stream_capturing():
        prealloc(act_bf16)

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    _log_active_once("unionk_down_marlin_tc", int(topk_ids.shape[0]), int(w2_marlin.shape[0]))
    return ext.qf_moe_mxfp4_c2_unionk_down_marlin_tc(
        act_bf16,
        w2_marlin,
        w2_scale_marlin.view(torch.uint8),
        topk_ids,
        topk_weights,
        out,
        use_pdl,
        expert_offsets,
        sorted_route_ids,
    )


def can_use_c2_unionk_fused_marlin(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_marlin: torch.Tensor,
    w2_scale_marlin: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    decode_gated: bool = False,
) -> bool:
    """Fast eligibility guard for end-to-end Resident-Marlin ``mxfp4_c2_unionk_fused_marlin``."""
    if decode_gated:
        if not unionk_decode_enabled():
            return False
    elif not unionk_fused_marlin_enabled():
        return False
    if torch.compiler.is_compiling():
        return False
    if (
        not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim != 2
        or hidden_states.shape[1] != SUPPORTED_HIDDEN
    ):
        return False
    m = int(hidden_states.shape[0])
    if decode_gated:
        lo, hi = unionk_decode_m_range()
        if m < lo or m > hi:
            return False
    elif m < min_m() or m > max_m():
        return False
    if (
        topk_ids.ndim != 2
        or topk_ids.shape != (m, SUPPORTED_TOPK)
        or topk_weights.shape != (m, SUPPORTED_TOPK)
        or not w1.is_cuda
        or not w1.is_contiguous()
        or w1.dtype != torch.int32
        or w1.ndim != 3
        or int(w1.shape[0]) > 2048
        or int(w1.shape[1]) * int(w1.shape[2]) != 48 * 8192
        or not w1_scale.is_cuda
        or not w1_scale.is_contiguous()
        or w1_scale.dtype not in _UE8M0_DTYPES
        or w1_scale.shape[0] != w1.shape[0]
        or int(w1_scale.shape[1]) * int(w1_scale.shape[2]) != 24 * 4096
        or not w2_marlin.is_cuda
        or not w2_marlin.is_contiguous()
        or w2_marlin.dtype != torch.int32
        or w2_marlin.ndim != 3
        or w2_marlin.shape[0] != w1.shape[0]
        or int(w2_marlin.shape[1]) * int(w2_marlin.shape[2]) != 256 * 1536
        or not w2_scale_marlin.is_cuda
        or not w2_scale_marlin.is_contiguous()
        or w2_scale_marlin.dtype not in _UE8M0_DTYPES
        or w2_scale_marlin.shape[0] != w1.shape[0]
        or int(w2_scale_marlin.shape[1]) * int(w2_scale_marlin.shape[2]) != 128 * 768
    ):
        return False
    return True


def mxfp4_c2_unionk_fused_marlin(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_marlin: torch.Tensor,
    w2_scale_marlin: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    clamp_limit: Optional[float] = 16.0,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
    fc2_norm_weight: Optional[torch.Tensor] = None,
    fc2_norm_eps: float = 0.0,
) -> torch.Tensor:
    """End-to-end zero-extra-VRAM Resident-Marlin Union-K BF16-TC MoE (for live NemoChonk C8/C16).

    Executes Marlin GEMM1 + clamped_relu2 -> Marlin-Quad Union-K Compaction -> Direct-Read
    Resident-Marlin Union-K BF16-TC FC2 -> Deterministic Top-K Sum (+ optional fused RMSNorm).
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_moe_mxfp4_c2_unionk_fused_marlin"):
        raise RuntimeError(
            "qfuse_ext.qf_moe_mxfp4_c2_unionk_fused_marlin is not compiled in this Quasar build"
        )

    if not hidden_states.is_contiguous():
        hidden_states = hidden_states.contiguous()
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(dtype=torch.int32)
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(dtype=torch.float32)
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    dev_idx = hidden_states.device.index or 0
    if dev_idx not in _PREALLOC_DEVICES and not torch.cuda.is_current_stream_capturing():
        prealloc(hidden_states)

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    clim = float(clamp_limit) if clamp_limit is not None else 0.0
    _log_active_once("unionk_fused_marlin", int(hidden_states.shape[0]), int(w2_marlin.shape[0]))
    return ext.qf_moe_mxfp4_c2_unionk_fused_marlin(
        hidden_states,
        w1,
        w1_scale.view(torch.uint8),
        w2_marlin,
        w2_scale_marlin.view(torch.uint8),
        topk_ids,
        topk_weights,
        clim,
        out,
        use_pdl,
        fc2_norm_weight,
        float(fc2_norm_eps) if fc2_norm_weight is not None else 0.0,
    )


def can_use_prefill_w4a8_sparse(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> bool:
    """Fast eligibility guard for Regime 2 ``mxfp4_prefill_w4a8_sparse``."""
    if not prefill_sparse_enabled() or torch.compiler.is_compiling():
        return False
    if (
        not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim != 2
        or hidden_states.shape[1] != SUPPORTED_HIDDEN
        or int(hidden_states.shape[0]) < 1
    ):
        return False
    m = int(hidden_states.shape[0])
    if (
        topk_ids.ndim != 2
        or topk_ids.shape != (m, SUPPORTED_TOPK)
        or topk_weights.shape != (m, SUPPORTED_TOPK)
        or not w1.is_cuda
        or not w1.is_contiguous()
        or w1.dtype != torch.int32
        or w1.ndim != 3
        or int(w1.shape[0]) > 2048
        or w1.shape[1] * w1.shape[2] != 48 * 8192
        or not w1_scale.is_cuda
        or not w1_scale.is_contiguous()
        or w1_scale.dtype not in _UE8M0_DTYPES
        or w1_scale.shape[0] != w1.shape[0]
        or not w2.is_cuda
        or not w2.is_contiguous()
        or w2.dtype != torch.int32
        or w2.ndim != 3
        or w2.shape[0] != w1.shape[0]
        or w2.shape[1] * w2.shape[2] != 256 * 1536
        or not w2_scale.is_cuda
        or not w2_scale.is_contiguous()
        or w2_scale.dtype not in _UE8M0_DTYPES
        or w2_scale.shape[0] != w1.shape[0]
    ):
        return False
    return True


def mxfp4_prefill_w4a8_sparse(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    clamp_limit: Optional[float] = 16.0,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
    variant: int = 0,
    use_sparse_mask: Optional[bool] = None,
) -> torch.Tensor:
    """Regime 2: Resident-Marlin Block-Sparse W4A8 TC Prefill MoE (``mxf8f6f4``).

    Consumes existing resident Marlin ``w1/w1_scale`` and ``w2/w2_scale`` directly (0 B extra
    weight VRAM). When ``use_sparse_mask=True`` (or ``QUASAR_MXFP4_PREFILL_SPARSE_MASK=1`` when
    ``use_sparse_mask=None``), GEMM1 emits per-tile ``(kg, m_group)`` activity bitmasks and
    GEMM2 skips all-zero ``k_stage``s and inactive ``m_group`` MMAs.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_moe_mxfp4_prefill_w4a8_sparse"):
        raise RuntimeError(
            "qfuse_ext.qf_moe_mxfp4_prefill_w4a8_sparse is not compiled in this Quasar build"
        )

    if not hidden_states.is_contiguous():
        hidden_states = hidden_states.contiguous()
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(dtype=torch.int32)
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(dtype=torch.float32)
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    use_mask = prefill_sparse_mask_default() if use_sparse_mask is None else bool(use_sparse_mask)
    clim = float(clamp_limit) if clamp_limit is not None else 0.0
    return ext.qf_moe_mxfp4_prefill_w4a8_sparse(
        hidden_states,
        topk_ids,
        topk_weights,
        w1,
        w1_scale.view(torch.uint8),
        w2,
        w2_scale.view(torch.uint8),
        clim,
        out,
        use_pdl,
        int(variant),
        use_mask,
    )


# ============================================================================
# Exact Reference Dequant & Bit-Exact Repack Verification Utilities
# ============================================================================

def _ue8m0_bytes_to_fp32(sf_u8: torch.Tensor) -> torch.Tensor:
    """Decode UE8M0 bytes exactly matching Marlin/SM120 (0 -> 0.0, s -> 2^(s-127))."""
    return (sf_u8.to(torch.int32) << 23).view(torch.float32)


def dequant_marlin_mxfp4_w2(
    w2_marlin: torch.Tensor,
    w2_scale_marlin: torch.Tensor,
) -> torch.Tensor:
    """Exact reference dequantization of Marlin ``w2 [E, 256, 1536]`` + ``w2_scale [E, 128, 768]``.

    Returns ``[E, 4096, 768]`` BF16 matching Marlin's exact ``e2m1_pair * 2^126 * e8m0_scale``.
    """
    device = w2_marlin.device
    num_experts = int(w2_marlin.shape[0])
    lut = torch.tensor(_E2M1_LUT_VALUES, dtype=torch.bfloat16, device=device)

    # [E, 256(kt), 12(n_tile), 8(g), 4(t), 4(w)]
    q = w2_marlin.view(num_experts, 256, 12, 8, 4, 4)
    out = torch.empty((num_experts, 256, 16, 12, 4, 2, 8), dtype=torch.bfloat16, device=device)

    # Shift mapping: (k_local_offset, hi_half) for each of the 8 nibbles in q
    nibble_specs = (
        (0, 0, 0),   # nib0: k=2*t+0, half=0
        (4, 8, 0),   # nib1: k=2*t+8, half=0
        (8, 0, 1),   # nib2: k=2*t+0, half=1
        (12, 8, 1),  # nib3: k=2*t+8, half=1
        (16, 1, 0),  # nib4: k=2*t+1, half=0
        (20, 9, 0),  # nib5: k=2*t+9, half=0
        (24, 1, 1),  # nib6: k=2*t+1, half=1
        (28, 9, 1),  # nib7: k=2*t+9, half=1
    )
    t_idx = torch.arange(4, device=device)
    for shift, k_off, half in nibble_specs:
        nib = ((q >> shift) & 0xF).to(torch.long)  # [E, 256, 12, 8(g), 4(t), 4(w)]
        vals = lut[nib].permute(0, 1, 4, 2, 5, 3)  # [E, 256, 4(t), 12, 4(w), 8(g)]
        out[:, :, 2 * t_idx + k_off, :, :, half, :] = vals

    w_bf16 = out.reshape(num_experts, SUPPORTED_INTER, SUPPORTED_HIDDEN)

    # Unpermute Marlin w2_scale: [E, 128, 12, 8(g), 8(byte_idx)] -> [E, 128, 768]
    sf_perm = torch.tensor([0, 2, 1, 3, 4, 6, 5, 7], dtype=torch.long, device=device)
    sf_u8 = w2_scale_marlin.view(torch.uint8).reshape(num_experts, 128, 12, 8, 8)
    sf_canon = sf_u8.index_select(-1, sf_perm).permute(0, 1, 2, 4, 3).reshape(num_experts, 128, 768)
    sf_bf16 = _ue8m0_bytes_to_fp32(sf_canon).to(torch.bfloat16)

    return (w_bf16.view(num_experts, 128, 32, 768) * sf_bf16.unsqueeze(2)).reshape(
        num_experts, SUPPORTED_INTER, SUPPORTED_HIDDEN
    )


def dequant_kmajor_mxfp4_w2(
    w2_km: torch.Tensor,
    w2_sf_km: torch.Tensor,
) -> torch.Tensor:
    """Exact reference dequantization of K-major ``w2_km [E, 4096, 384]`` + ``w2_sf_km [E, 128, 768]``."""
    device = w2_km.device
    num_experts = int(w2_km.shape[0])
    lut = torch.tensor(_E2M1_LUT_VALUES, dtype=torch.bfloat16, device=device)

    raw = w2_km.view(torch.uint8)
    lo = lut[(raw & 0x0F).to(torch.long)]
    hi = lut[((raw >> 4) & 0x0F).to(torch.long)]
    w_bf16 = torch.stack((lo, hi), dim=-1).reshape(num_experts, SUPPORTED_INTER, SUPPORTED_HIDDEN)
    sf_bf16 = _ue8m0_bytes_to_fp32(w2_sf_km.view(torch.uint8)).to(torch.bfloat16)

    return (w_bf16.view(num_experts, 128, 32, 768) * sf_bf16.unsqueeze(2)).reshape(
        num_experts, SUPPORTED_INTER, SUPPORTED_HIDDEN
    )


def verify_repack_bit_exact(
    w2_marlin: torch.Tensor,
    w2_scale_marlin: torch.Tensor,
    *,
    in_place: bool = False,
) -> dict[str, float | bool]:
    """Verify bit-exact roundtrip (``max_abs_err == 0.0``) vs Marlin reference dequant."""
    ref = dequant_marlin_mxfp4_w2(w2_marlin, w2_scale_marlin)
    w2_in = w2_marlin.clone() if in_place else w2_marlin
    sf_in = w2_scale_marlin.clone() if in_place else w2_scale_marlin
    w2_km, w2_sf_km = repack_marlin_w2_to_kmajor(w2_in, sf_in, in_place=in_place)
    got = dequant_kmajor_mxfp4_w2(w2_km, w2_sf_km)
    max_abs_err = float((ref.float() - got.float()).abs().max().item())
    exact_bits = bool(torch.equal(ref.view(torch.uint16), got.view(torch.uint16)))
    return {
        "max_abs_err": max_abs_err,
        "exact_bits": exact_bits,
        "in_place_aliased": bool(w2_km.data_ptr() == w2_in.data_ptr()) if in_place else False,
    }


def reference_c2_sparse_down(
    act_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Exact BF16/FP32 reference for FC2 + topk_weights + top-k sum."""
    m, top_k = topk_ids.shape
    num_experts = int(w2_bf16.shape[0])
    act_2d = act_bf16.reshape(m * top_k, SUPPORTED_INTER)
    ids_flat = topk_ids.reshape(-1)
    w_flat = topk_weights.float().reshape(-1)

    out_f32 = torch.zeros((m, SUPPORTED_HIDDEN), dtype=torch.float32, device=act_bf16.device)
    for r in range(m * top_k):
        e = int(ids_flat[r].item())
        if e < 0 or e >= num_experts:
            continue
        proj = torch.matmul(act_2d[r].float(), w2_bf16[e].float())
        proj_bf16 = proj.to(torch.bfloat16).float()
        weighted = (proj_bf16 * w_flat[r]).to(torch.bfloat16).float()
        out_f32[r // top_k] += weighted
    return out_f32.to(torch.bfloat16)


# ============================================================================
# Cold-L2 Microbenchmark & Accuracy Verification Suite
# ============================================================================

def _make_sparse_relu2_act(
    routes: int,
    sparsity: float,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Synthesize realistic post-clamped_relu2 BF16 activations with exact target sparsity."""
    raw = torch.randn((routes, SUPPORTED_INTER), dtype=torch.float32, device=device, generator=generator)
    mask = torch.rand((routes, SUPPORTED_INTER), dtype=torch.float32, device=device, generator=generator) >= sparsity
    pos = torch.clamp(raw.abs() * 0.5, min=0.05, max=4.0)
    vals = torch.where(mask, pos * pos, torch.zeros_like(pos))
    return vals.to(torch.bfloat16)


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float(torch.dot(af, bf).item() / denom)


def benchmark_c2_sparse(
    *,
    num_experts: int = 512,
    m_values: Sequence[int] = (1, 4, 8, 16, 32, 64, 128, 512, 2048, 4096),
    sparsities: Sequence[float] = (0.80, 0.85, 0.90),
    warmup: int = 5,
    iters: int = 20,
    cold_l2_mb: int = 256,
    compare_dense: bool = True,
    pdl: bool = True,
) -> list[dict]:
    """Cold-L2 microbenchmark & accuracy verification for Compact-Sparse C2 MXFP4 FC2.

    1. Verifies bit-exact Marlin -> K-major repack (``max_abs_err == 0.0``) both out-of-place
       and in-place.
    2. Verifies ``cos >= 0.99999`` and ``max_abs_err`` vs exact BF16 dequantized reference.
    3. Measures Cold-L2 latency across ``m_values`` and ``sparsities`` (80%, 85%, 90%) and
       optionally compares end-to-end fused C2 Sparse vs dense ``mxfp4_moe_relu2_decode`` /
       ``mxfp4_moe_relu2_prefill``.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_c2_sparse requires a CUDA GPU")

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(42)

    # 1. Bit-exact repack verification on a small expert subset (exact zero error check)
    verify_e = min(num_experts, 8)
    w2_small = torch.randint(
        -2**31, 2**31 - 1, (verify_e, 256, 1536), dtype=torch.int32, device=device, generator=gen
    )
    # Realistic UE8M0 scales in [115..135] (2^-12 .. 2^+8) plus occasional exact 0
    s2_small = torch.randint(
        115, 136, (verify_e, 128, 768), dtype=torch.uint8, device=device, generator=gen
    )
    s2_small[0, 0, :16] = 0
    rep_oop = verify_repack_bit_exact(w2_small, s2_small, in_place=False)
    rep_ip = verify_repack_bit_exact(w2_small, s2_small, in_place=True)
    assert rep_oop["max_abs_err"] == 0.0 and rep_oop["exact_bits"], f"OOP repack mismatch: {rep_oop}"
    assert rep_ip["max_abs_err"] == 0.0 and rep_ip["exact_bits"], f"In-place repack mismatch: {rep_ip}"

    # 2. Accuracy check of sparse down across decode split-K, direct, expert-batched, and prefill
    w2_km_v, w2_sf_v = repack_marlin_w2_to_kmajor(w2_small, s2_small, in_place=False)
    w2_ref_bf16 = dequant_kmajor_mxfp4_w2(w2_km_v, w2_sf_v)
    accuracy_summary: list[dict] = []
    for test_m in (1, 4, 16, 32, 160):
        t_ids = torch.randint(0, verify_e, (test_m, SUPPORTED_TOPK), dtype=torch.int32, device=device, generator=gen)
        t_w = torch.softmax(
            torch.randn((test_m, SUPPORTED_TOPK), dtype=torch.float32, device=device, generator=gen),
            dim=-1,
        )
        act_v = _make_sparse_relu2_act(test_m * SUPPORTED_TOPK, 0.85, device, generator=gen)
        out_got = mxfp4_c2_sparse_down(act_v, w2_km_v, w2_sf_v, t_ids, t_w, pdl=pdl)
        out_ref = reference_c2_sparse_down(act_v, w2_ref_bf16, t_ids, t_w)
        cos = _cosine_sim(out_got, out_ref)
        max_err = float((out_got.float() - out_ref.float()).abs().max().item())
        accuracy_summary.append({"M": test_m, "cos": cos, "max_abs_err": max_err})
        assert cos >= 0.99999, f"Accuracy check failed at M={test_m}: cos={cos}, max_abs_err={max_err}"

    del w2_small, s2_small, w2_km_v, w2_sf_v, w2_ref_bf16
    torch.cuda.empty_cache()

    # 3. Full E=512 Cold-L2 benchmark
    w2_marlin = torch.randint(
        -2**31, 2**31 - 1, (num_experts, 256, 1536), dtype=torch.int32, device=device, generator=gen
    )
    w2_scale = torch.randint(
        118, 132, (num_experts, 128, 768), dtype=torch.uint8, device=device, generator=gen
    )
    w2_km, w2_sf_km = repack_marlin_w2_to_kmajor(w2_marlin, w2_scale, in_place=False)

    w1_marlin = None
    w1_scale = None
    ext = _get_ext()
    has_dense = (
        compare_dense
        and ext is not None
        and hasattr(ext, "mxfp4_moe_relu2_decode")
        and hasattr(ext, "mxfp4_moe_relu2_prefill")
        and fused_enabled()
    )
    if has_dense:
        w1_marlin = torch.randint(
            -2**31, 2**31 - 1, (num_experts, 48, 8192), dtype=torch.int32, device=device, generator=gen
        )
        w1_scale = torch.randint(
            118, 132, (num_experts, 24, 4096), dtype=torch.uint8, device=device, generator=gen
        )

    l2_flush = torch.empty((cold_l2_mb * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
    prealloc(torch.empty((1,), dtype=torch.bfloat16, device=device))

    def _time_cold_l2(fn) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times_ms: list[float] = []
        for _ in range(iters):
            l2_flush.zero_()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize()
            times_ms.append(ev0.elapsed_time(ev1))
        times_ms.sort()
        return times_ms[len(times_ms) // 2] * 1000.0  # median us

    results: list[dict] = []
    print(
        f"[C2-Sparse Repack] OOP max_abs_err={rep_oop['max_abs_err']:.1f} (bit_exact={rep_oop['exact_bits']}), "
        f"InPlace max_abs_err={rep_ip['max_abs_err']:.1f} (bit_exact={rep_ip['exact_bits']}, aliased={rep_ip['in_place_aliased']})"
    )
    for acc_row in accuracy_summary:
        print(
            f"[C2-Sparse Accuracy] M={acc_row['M']:>4d}  cos={acc_row['cos']:.7f}  "
            f"max_abs_err={acc_row['max_abs_err']:.5f}"
        )

    header = (
        f"{'M':>5s} | {'Sparsity':>8s} | {'C2 Down (us)':>12s} | "
        f"{'C2 Fused (us)':>13s} | {'Dense MoE (us)':>14s} | {'Speedup':>8s}"
    )
    print("\n" + header)
    print("-" * len(header))

    for m in m_values:
        topk_ids = torch.randint(0, num_experts, (m, SUPPORTED_TOPK), dtype=torch.int32, device=device, generator=gen)
        topk_weights = torch.softmax(
            torch.randn((m, SUPPORTED_TOPK), dtype=torch.float32, device=device, generator=gen),
            dim=-1,
        )
        out_buf = torch.empty((m, SUPPORTED_HIDDEN), dtype=torch.bfloat16, device=device)

        dense_us = float("nan")
        fused_us = float("nan")
        if has_dense and w1_marlin is not None and w1_scale is not None:
            x = torch.randn((m, SUPPORTED_HIDDEN), dtype=torch.bfloat16, device=device, generator=gen)
            if m <= DECODE_MAX_M:
                dense_us = _time_cold_l2(
                    lambda: ext.mxfp4_moe_relu2_decode(
                        x, topk_ids, topk_weights, w1_marlin, w1_scale, w2_marlin, w2_scale,
                        16.0, out_buf, pdl, None, 0.0, 1,
                    )
                )
            else:
                dense_us = _time_cold_l2(
                    lambda: ext.mxfp4_moe_relu2_prefill(
                        x, topk_ids, topk_weights, w1_marlin, w1_scale, w2_marlin, w2_scale,
                        16.0, out_buf, pdl, 0,
                    )
                )
            fused_us = _time_cold_l2(
                lambda: mxfp4_c2_sparse_fused(
                    x, w1_marlin, w1_scale, w2_km, w2_sf_km, topk_ids, topk_weights,
                    clamp_limit=16.0, out=out_buf, pdl=pdl,
                )
            )

        for sp in sparsities:
            act = _make_sparse_relu2_act(m * SUPPORTED_TOPK, sp, device, generator=gen)
            down_us = _time_cold_l2(
                lambda: mxfp4_c2_sparse_down(
                    act, w2_km, w2_sf_km, topk_ids, topk_weights, out=out_buf, pdl=pdl
                )
            )
            speedup = (dense_us / fused_us) if (fused_us > 0 and dense_us == dense_us) else float("nan")
            row = {
                "M": m,
                "sparsity": sp,
                "c2_down_us": down_us,
                "c2_fused_us": fused_us,
                "dense_moe_us": dense_us,
                "fused_speedup": speedup,
            }
            results.append(row)
            fused_s = f"{fused_us:13.1f}" if fused_us == fused_us else f"{'n/a':>13s}"
            dense_s = f"{dense_us:14.1f}" if dense_us == dense_us else f"{'n/a':>14s}"
            spd_s = f"{speedup:7.2f}x" if speedup == speedup else f"{'n/a':>8s}"
            print(f"{m:5d} | {sp * 100:7.1f}% | {down_us:12.1f} | {fused_s} | {dense_s} | {spd_s}")

    return results


def _time_cold_l2_us(
    fn,
    l2_flush: torch.Tensor,
    *,
    warmup: int = 5,
    iters: int = 20,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        l2_flush.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times_ms.append(ev0.elapsed_time(ev1))
    times_ms.sort()
    return times_ms[len(times_ms) // 2] * 1000.0


def _build_pregrouped_csr(
    topk_ids: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact CSR (expert_offsets [E+1], sorted_route_ids [R]) for pre-grouped testing."""
    flat = topk_ids.reshape(-1)
    order = torch.argsort(flat, stable=True).to(torch.int32)
    counts = torch.bincount(flat.to(torch.long), minlength=num_experts).to(torch.int32)
    offsets = torch.zeros((num_experts + 1,), dtype=torch.int32, device=topk_ids.device)
    offsets[1:] = torch.cumsum(counts, dim=0)
    return offsets, order


def _make_marlin_w1_block_sparse(
    num_experts: int,
    zero_kstage_frac: float,
    device: torch.device,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create Marlin-packed w1/w1_scale where ``zero_kstage_frac`` of the 64 k_stages
    have strictly negative E2M1 weights (-1.0 = 0xAAAAAAAA), so positive x -> clamped_relu2
    produces exact structured block sparsity at k_stage granularity (64 channels/stage).
    """
    w1 = torch.randint(
        -2**31, 2**31 - 1, (num_experts, 48, 8192), dtype=torch.int32, device=device, generator=generator
    )
    w1_scale = torch.randint(
        118, 130, (num_experts, 24, 4096), dtype=torch.uint8, device=device, generator=generator
    )
    if zero_kstage_frac > 0.0:
        n_zero = min(64, max(0, int(round(64 * zero_kstage_frac))))
        if n_zero > 0:
            # Marlin w1 layout: [E, 48(kt), 64(n_tile == k_stage), 128(words)]
            # E2M1 nibble 0xA (1010b) = -1.0; 8 nibbles packed = 0xAAAAAAAA = -1431655766 (int32).
            w1_view = w1.view(num_experts, 48, 64, 128)
            w1_view[:, :, :n_zero, :] = -1431655766
    return w1, w1_scale


def benchmark_c2_unionk_tc(
    *,
    num_experts: int = 512,
    m_values: Sequence[int] = (16, 32, 64, 96, 128),
    sparsities: Sequence[float] = (0.85, 0.90, 0.95),
    warmup: int = 5,
    iters: int = 20,
    cold_l2_mb: int = 256,
    pdl: bool = True,
) -> list[dict]:
    """Regime 1 parity check (cos >= 0.99999) + Cold-L2 benchmark for ``c2_unionk_down_tc``."""
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_c2_unionk_tc requires a CUDA GPU")

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(123)

    # 1. Exact parity check across both split-K (E=8) and split_k=1 (E=64) + pre-grouped CSR
    for verify_e, test_ms in ((8, (1, 16, 32, 64)), (64, (16, 32, 64, 96, 128))):
        w2_m = torch.randint(
            -2**31, 2**31 - 1, (verify_e, 256, 1536), dtype=torch.int32, device=device, generator=gen
        )
        s2_m = torch.randint(
            115, 136, (verify_e, 128, 768), dtype=torch.uint8, device=device, generator=gen
        )
        s2_m[0, 0, :16] = 0
        w2_km_v, w2_sf_v = repack_marlin_w2_to_kmajor(w2_m, s2_m, in_place=True)
        w2_ref_bf16 = dequant_kmajor_mxfp4_w2(w2_km_v, w2_sf_v)

        for tm in test_ms:
            t_ids = torch.randint(0, verify_e, (tm, SUPPORTED_TOPK), dtype=torch.int32, device=device, generator=gen)
            t_w = torch.softmax(
                torch.randn((tm, SUPPORTED_TOPK), dtype=torch.float32, device=device, generator=gen),
                dim=-1,
            )
            act_v = _make_sparse_relu2_act(tm * SUPPORTED_TOPK, 0.90, device, generator=gen)
            out_tc = mxfp4_c2_unionk_down_tc(act_v, w2_km_v, w2_sf_v, t_ids, t_w, pdl=pdl)
            out_ref = reference_c2_sparse_down(act_v, w2_ref_bf16, t_ids, t_w)
            cos = _cosine_sim(out_tc, out_ref)
            max_err = float((out_tc.float() - out_ref.float()).abs().max().item())
            print(f"[Regime1 Union-K Parity] E={verify_e:>3d} M={tm:>3d}  cos={cos:.7f}  max_abs_err={max_err:.5f}")
            assert cos >= 0.9999, f"Union-K TC parity failed (E={verify_e}, M={tm}): cos={cos}, max_err={max_err}"

            if verify_e == 8 and tm == 32:
                eo, sr = _build_pregrouped_csr(t_ids, verify_e)
                out_csr = mxfp4_c2_unionk_down_tc(
                    act_v, w2_km_v, w2_sf_v, t_ids, t_w, pdl=pdl,
                    expert_offsets=eo, sorted_route_ids=sr,
                )
                cos_csr = _cosine_sim(out_csr, out_ref)
                print(f"[Regime1 Union-K CSR   ] E={verify_e:>3d} M={tm:>3d}  cos={cos_csr:.7f}")
                assert cos_csr >= 0.9999, f"Union-K TC CSR parity failed: cos={cos_csr}"

        del w2_m, s2_m, w2_km_v, w2_sf_v, w2_ref_bf16
    torch.cuda.empty_cache()

    # 2. Full E=512 Cold-L2 benchmark: Union-K BF16-TC vs scalar C2 Sparse Down
    w2_marlin = torch.randint(
        -2**31, 2**31 - 1, (num_experts, 256, 1536), dtype=torch.int32, device=device, generator=gen
    )
    w2_scale = torch.randint(
        118, 132, (num_experts, 128, 768), dtype=torch.uint8, device=device, generator=gen
    )
    w2_km, w2_sf_km = repack_marlin_w2_to_kmajor(w2_marlin, w2_scale, in_place=True)
    l2_flush = torch.empty((cold_l2_mb * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
    prealloc(torch.empty((1,), dtype=torch.bfloat16, device=device))

    header = (
        f"{'M':>5s} | {'Sparsity':>8s} | {'UnionK-TC (us)':>14s} | "
        f"{'C2-Down (us)':>12s} | {'TC Speedup':>10s}"
    )
    print("\n" + header)
    print("-" * len(header))

    results: list[dict] = []
    for m in m_values:
        topk_ids = torch.randint(0, num_experts, (m, SUPPORTED_TOPK), dtype=torch.int32, device=device, generator=gen)
        topk_weights = torch.softmax(
            torch.randn((m, SUPPORTED_TOPK), dtype=torch.float32, device=device, generator=gen),
            dim=-1,
        )
        out_buf = torch.empty((m, SUPPORTED_HIDDEN), dtype=torch.bfloat16, device=device)
        for sp in sparsities:
            act = _make_sparse_relu2_act(m * SUPPORTED_TOPK, sp, device, generator=gen)
            tc_us = _time_cold_l2_us(
                lambda: mxfp4_c2_unionk_down_tc(
                    act, w2_km, w2_sf_km, topk_ids, topk_weights, out=out_buf, pdl=pdl
                ),
                l2_flush,
                warmup=warmup,
                iters=iters,
            )
            c2_us = _time_cold_l2_us(
                lambda: mxfp4_c2_sparse_down(
                    act, w2_km, w2_sf_km, topk_ids, topk_weights, out=out_buf, pdl=pdl
                ),
                l2_flush,
                warmup=warmup,
                iters=iters,
            )
            speedup = c2_us / tc_us if tc_us > 0 else float("nan")
            results.append(
                {
                    "M": m,
                    "sparsity": sp,
                    "unionk_tc_us": tc_us,
                    "c2_down_us": c2_us,
                    "speedup": speedup,
                }
            )
            print(f"{m:5d} | {sp * 100:7.1f}% | {tc_us:14.1f} | {c2_us:12.1f} | {speedup:9.2f}x")

    return results


def benchmark_prefill_w4a8_sparse(
    *,
    num_experts: int = 512,
    tokens: int = 4096,
    structured_zero_fracs: Sequence[float] = (0.50, 0.75, 0.875),
    warmup: int = 3,
    iters: int = 10,
    cold_l2_mb: int = 256,
    pdl: bool = True,
) -> list[dict]:
    """Regime 2 parity check (cos >= 0.9999) + Cold-L2 benchmark for ``prefill_w4a8_sparse``."""
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_prefill_w4a8_sparse requires a CUDA GPU")

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(456)

    # 1. Exact parity across standard W4A8 variants (11, 12, 13, 14, 18) on structured + uniform sparsity
    w2_small = torch.randint(
        -2**31, 2**31 - 1, (32, 256, 1536), dtype=torch.int32, device=device, generator=gen
    )
    s2_small = torch.randint(
        118, 130, (32, 128, 768), dtype=torch.uint8, device=device, generator=gen
    )
    for label, zfrac, pos_x in (("uniform", 0.0, False), ("struct75", 0.75, True)):
        w1_s, s1_s = _make_marlin_w1_block_sparse(32, zfrac, device, gen)
        for var, tm in ((11, 256), (12, 512), (13, 512), (14, 512), (18, 512)):
            x_v = torch.randn((tm, SUPPORTED_HIDDEN), dtype=torch.bfloat16, device=device, generator=gen)
            if pos_x:
                x_v = x_v.abs() + 0.1
            ids_v = torch.randint(0, 32, (tm, SUPPORTED_TOPK), dtype=torch.int32, device=device, generator=gen)
            w_v = torch.softmax(
                torch.randn((tm, SUPPORTED_TOPK), dtype=torch.float32, device=device, generator=gen),
                dim=-1,
            )
            out_dense = mxfp4_prefill_w4a8_sparse(
                x_v, ids_v, w_v, w1_s, s1_s, w2_small, s2_small,
                clamp_limit=16.0, pdl=pdl, variant=var, use_sparse_mask=False,
            )
            out_sparse = mxfp4_prefill_w4a8_sparse(
                x_v, ids_v, w_v, w1_s, s1_s, w2_small, s2_small,
                clamp_limit=16.0, pdl=pdl, variant=var, use_sparse_mask=True,
            )
            cos = _cosine_sim(out_sparse, out_dense)
            max_err = float((out_sparse.float() - out_dense.float()).abs().max().item())
            print(
                f"[Regime2 Prefill Parity] mode={label:<8s} v={var:>2d} T={tm:>4d}  "
                f"cos={cos:.7f}  max_abs_err={max_err:.6f}"
            )
            assert cos >= 0.9999, f"Prefill sparse parity failed (mode={label}, v={var}): cos={cos}, max_err={max_err}"
        del w1_s, s1_s
    del w2_small, s2_small
    torch.cuda.empty_cache()

    # 2. Full E=512, T=4096 Cold-L2 benchmark (uniform + structured block sparsity)
    w2 = torch.randint(
        -2**31, 2**31 - 1, (num_experts, 256, 1536), dtype=torch.int32, device=device, generator=gen
    )
    w2_scale = torch.randint(
        118, 130, (num_experts, 128, 768), dtype=torch.uint8, device=device, generator=gen
    )
    topk_ids = torch.randint(0, num_experts, (tokens, SUPPORTED_TOPK), dtype=torch.int32, device=device, generator=gen)
    topk_weights = torch.softmax(
        torch.randn((tokens, SUPPORTED_TOPK), dtype=torch.float32, device=device, generator=gen),
        dim=-1,
    )
    out_buf = torch.empty((tokens, SUPPORTED_HIDDEN), dtype=torch.bfloat16, device=device)
    l2_flush = torch.empty((cold_l2_mb * 1024 * 1024 // 4,), dtype=torch.int32, device=device)

    header = (
        f"{'T':>5s} | {'Pattern':>16s} | {'Sparse (us)':>12s} | "
        f"{'Dense (us)':>12s} | {'Speedup':>8s} | {'cos':>9s}"
    )
    print("\n" + header)
    print("-" * len(header))

    cases: list[tuple[str, float, bool]] = [("uniform", 0.0, False)]
    for frac in structured_zero_fracs:
        cases.append((f"struct_{frac * 100:.1f}%", frac, True))

    results: list[dict] = []
    for label, zfrac, pos_x in cases:
        w1, w1_scale = _make_marlin_w1_block_sparse(num_experts, zfrac, device, gen)
        x = torch.randn((tokens, SUPPORTED_HIDDEN), dtype=torch.bfloat16, device=device, generator=gen)
        if pos_x:
            x = x.abs() + 0.1

        out_d = mxfp4_prefill_w4a8_sparse(
            x, topk_ids, topk_weights, w1, w1_scale, w2, w2_scale,
            clamp_limit=16.0, pdl=pdl, variant=0, use_sparse_mask=False,
        )
        out_s = mxfp4_prefill_w4a8_sparse(
            x, topk_ids, topk_weights, w1, w1_scale, w2, w2_scale,
            clamp_limit=16.0, pdl=pdl, variant=0, use_sparse_mask=True,
        )
        cos = _cosine_sim(out_s, out_d)
        assert cos >= 0.9999, f"T={tokens} {label} parity failed: cos={cos}"

        dense_us = _time_cold_l2_us(
            lambda: mxfp4_prefill_w4a8_sparse(
                x, topk_ids, topk_weights, w1, w1_scale, w2, w2_scale,
                clamp_limit=16.0, out=out_buf, pdl=pdl, variant=0, use_sparse_mask=False,
            ),
            l2_flush,
            warmup=warmup,
            iters=iters,
        )
        sparse_us = _time_cold_l2_us(
            lambda: mxfp4_prefill_w4a8_sparse(
                x, topk_ids, topk_weights, w1, w1_scale, w2, w2_scale,
                clamp_limit=16.0, out=out_buf, pdl=pdl, variant=0, use_sparse_mask=True,
            ),
            l2_flush,
            warmup=warmup,
            iters=iters,
        )
        speedup = dense_us / sparse_us if sparse_us > 0 else float("nan")
        results.append(
            {
                "T": tokens,
                "pattern": label,
                "sparse_us": sparse_us,
                "dense_us": dense_us,
                "speedup": speedup,
                "cos": cos,
            }
        )
        print(f"{tokens:5d} | {label:>16s} | {sparse_us:12.1f} | {dense_us:12.1f} | {speedup:7.2f}x | {cos:9.7f}")
        del w1, w1_scale, out_d, out_s

    return results


def benchmark_c2_unionk_marlin(
    *,
    num_experts: int = 512,
    m_values: Sequence[int] = (8, 16, 24, 32, 64, 96, 128),
    structured_zero_fracs: Sequence[float] = (0.0, 0.75, 0.875),
    warmup: int = 5,
    iters: int = 20,
    cold_l2_mb: int = 256,
    pdl: bool = True,
) -> list[dict]:
    """Parity check (cos >= 0.99999) + Cold-L2 benchmark for Resident-Marlin
    ``qf_moe_mxfp4_c2_unionk_fused_marlin`` vs ``mxfp4_moe_relu2_decode`` (0 B extra weight VRAM).
    """
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_c2_unionk_marlin requires a CUDA GPU")

    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(789)
    ext = _get_ext()
    assert ext is not None and hasattr(ext, "mxfp4_moe_relu2_decode"), "mxfp4_moe_relu2_decode required"

    # 1. Exact parity check: standalone down_marlin_tc (vs reference) AND fused_marlin (vs dense decode + fc2_norm)
    for verify_e, test_ms in ((8, (1, 4, 16, 32, 64)), (64, (16, 32, 64, 96, 128))):
        w1_m, s1_m = _make_marlin_w1_block_sparse(verify_e, 0.50, device, gen)
        w2_m = torch.randint(
            -2**31, 2**31 - 1, (verify_e, 256, 1536), dtype=torch.int32, device=device, generator=gen
        )
        s2_m = torch.randint(
            115, 136, (verify_e, 128, 768), dtype=torch.uint8, device=device, generator=gen
        )
        s2_m[0, 0, :16] = 0
        w2_ref_bf16 = dequant_marlin_mxfp4_w2(w2_m, s2_m)
        norm_w = torch.randn((SUPPORTED_HIDDEN,), dtype=torch.bfloat16, device=device, generator=gen)

        for tm in test_ms:
            t_ids = torch.randint(0, verify_e, (tm, SUPPORTED_TOPK), dtype=torch.int32, device=device, generator=gen)
            t_w = torch.softmax(
                torch.randn((tm, SUPPORTED_TOPK), dtype=torch.float32, device=device, generator=gen),
                dim=-1,
            )
            act_v = _make_sparse_relu2_act(tm * SUPPORTED_TOPK, 0.90, device, generator=gen)
            out_down = mxfp4_c2_unionk_down_marlin_tc(act_v, w2_m, s2_m, t_ids, t_w, pdl=pdl)
            out_ref = reference_c2_sparse_down(act_v, w2_ref_bf16, t_ids, t_w)
            cos_d = _cosine_sim(out_down, out_ref)
            err_d = float((out_down.float() - out_ref.float()).abs().max().item())
            print(f"[Marlin Union-K Down Parity ] E={verify_e:>3d} M={tm:>3d}  cos={cos_d:.7f}  max_abs_err={err_d:.5f}")
            assert cos_d >= 0.99999, f"Marlin Union-K down parity failed (E={verify_e}, M={tm}): cos={cos_d}"

            x_v = torch.randn((tm, SUPPORTED_HIDDEN), dtype=torch.bfloat16, device=device, generator=gen).abs() + 0.1
            out_fused = mxfp4_c2_unionk_fused_marlin(
                x_v, w1_m, s1_m, w2_m, s2_m, t_ids, t_w,
                clamp_limit=16.0, pdl=pdl, fc2_norm_weight=norm_w, fc2_norm_eps=1e-6,
            )
            out_dense = ext.mxfp4_moe_relu2_decode(
                x_v, t_ids, t_w, w1_m, s1_m, w2_m, s2_m,
                16.0, None, pdl, norm_w, 1e-6, 1,
            )
            cos_f = _cosine_sim(out_fused, out_dense)
            err_f = float((out_fused.float() - out_dense.float()).abs().max().item())
            print(f"[Marlin Union-K Fused Parity] E={verify_e:>3d} M={tm:>3d}  cos={cos_f:.7f}  max_abs_err={err_f:.5f}")
            assert cos_f >= 0.99999, f"Marlin Union-K fused parity failed (E={verify_e}, M={tm}): cos={cos_f}"

            if verify_e == 8 and tm == 32:
                eo, sr = _build_pregrouped_csr(t_ids, verify_e)
                out_csr = mxfp4_c2_unionk_down_marlin_tc(
                    act_v, w2_m, s2_m, t_ids, t_w, pdl=pdl,
                    expert_offsets=eo, sorted_route_ids=sr,
                )
                cos_csr = _cosine_sim(out_csr, out_ref)
                print(f"[Marlin Union-K Down CSR    ] E={verify_e:>3d} M={tm:>3d}  cos={cos_csr:.7f}")
                assert cos_csr >= 0.99999, f"Marlin Union-K CSR parity failed: cos={cos_csr}"

        del w1_m, s1_m, w2_m, s2_m, w2_ref_bf16, norm_w
    torch.cuda.empty_cache()

    # 2. Full E=512 Cold-L2 benchmark: qf_moe_mxfp4_c2_unionk_fused_marlin vs mxfp4_moe_relu2_decode
    w2_marlin = torch.randint(
        -2**31, 2**31 - 1, (num_experts, 256, 1536), dtype=torch.int32, device=device, generator=gen
    )
    w2_scale = torch.randint(
        118, 132, (num_experts, 128, 768), dtype=torch.uint8, device=device, generator=gen
    )
    l2_flush = torch.empty((cold_l2_mb * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
    prealloc(torch.empty((1,), dtype=torch.bfloat16, device=device))

    header = (
        f"{'M':>5s} | {'Pattern':>12s} | {'FusedMarlin(us)':>15s} | "
        f"{'DenseBF16(us)':>13s} | {'DenseW4A8(us)':>13s} | {'vs BF16':>8s} | {'vs W4A8':>8s}"
    )
    print("\n" + header)
    print("-" * len(header))

    results: list[dict] = []
    for zfrac in structured_zero_fracs:
        label = "rand_relu2" if zfrac == 0.0 else f"struct_{zfrac * 100:.1f}%"
        w1_marlin, w1_scale = _make_marlin_w1_block_sparse(num_experts, zfrac, device, gen)
        for m in m_values:
            x = torch.randn((m, SUPPORTED_HIDDEN), dtype=torch.bfloat16, device=device, generator=gen)
            if zfrac > 0.0:
                x = x.abs() + 0.1
            topk_ids = torch.randint(0, num_experts, (m, SUPPORTED_TOPK), dtype=torch.int32, device=device, generator=gen)
            topk_weights = torch.softmax(
                torch.randn((m, SUPPORTED_TOPK), dtype=torch.float32, device=device, generator=gen),
                dim=-1,
            )
            out_buf = torch.empty((m, SUPPORTED_HIDDEN), dtype=torch.bfloat16, device=device)

            fused_us = _time_cold_l2_us(
                lambda: mxfp4_c2_unionk_fused_marlin(
                    x, w1_marlin, w1_scale, w2_marlin, w2_scale, topk_ids, topk_weights,
                    clamp_limit=16.0, out=out_buf, pdl=pdl,
                ),
                l2_flush,
                warmup=warmup,
                iters=iters,
            )
            dense_bf16_us = _time_cold_l2_us(
                lambda: ext.mxfp4_moe_relu2_decode(
                    x, topk_ids, topk_weights, w1_marlin, w1_scale, w2_marlin, w2_scale,
                    16.0, out_buf, pdl, None, 0.0, 1,
                ),
                l2_flush,
                warmup=warmup,
                iters=iters,
            )
            dense_w4a8_us = _time_cold_l2_us(
                lambda: ext.mxfp4_moe_relu2_decode(
                    x, topk_ids, topk_weights, w1_marlin, w1_scale, w2_marlin, w2_scale,
                    16.0, out_buf, pdl, None, 0.0, 0,
                ),
                l2_flush,
                warmup=warmup,
                iters=iters,
            )
            sp_bf16 = dense_bf16_us / fused_us if fused_us > 0 else float("nan")
            sp_w4a8 = dense_w4a8_us / fused_us if fused_us > 0 else float("nan")
            results.append(
                {
                    "M": m,
                    "pattern": label,
                    "fused_marlin_us": fused_us,
                    "dense_bf16_us": dense_bf16_us,
                    "dense_w4a8_us": dense_w4a8_us,
                    "speedup_vs_bf16": sp_bf16,
                    "speedup_vs_w4a8": sp_w4a8,
                }
            )
            print(
                f"{m:5d} | {label:>12s} | {fused_us:15.1f} | "
                f"{dense_bf16_us:13.1f} | {dense_w4a8_us:13.1f} | "
                f"{sp_bf16:7.2f}x | {sp_w4a8:7.2f}x"
            )
        del w1_marlin, w1_scale

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Quasar SM120 Compact-Sparse C2 / Union-K TC / Block-Sparse W4A8 Prefill Benchmark"
    )
    parser.add_argument(
        "--mode",
        choices=("workstream_c", "unionk_marlin", "unionk", "prefill", "c2", "all"),
        default="workstream_c",
        help="Benchmark suite to run (default: workstream_c = Regime 1 + Marlin Union-K + Regime 2).",
    )
    parser.add_argument("--num-experts", type=int, default=512)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--no-pdl", action="store_true")
    args = parser.parse_args()
    use_pdl = not args.no_pdl

    if args.mode in ("workstream_c", "unionk_marlin", "all"):
        benchmark_c2_unionk_marlin(num_experts=args.num_experts, pdl=use_pdl)
    if args.mode in ("workstream_c", "unionk", "all"):
        benchmark_c2_unionk_tc(num_experts=args.num_experts, pdl=use_pdl)
    if args.mode in ("workstream_c", "prefill", "all"):
        benchmark_prefill_w4a8_sparse(num_experts=args.num_experts, tokens=args.tokens, pdl=use_pdl)
    if args.mode in ("c2", "all"):
        benchmark_c2_sparse(num_experts=args.num_experts, pdl=use_pdl)
