# SPDX-License-Identifier: Apache-2.0
"""Quasar SM120/SM121 AOT CUDA PDL Fused Block-FP8 (128x128) SwiGLU MoE.

Directly consumes SGLang's exact resident block-quantized FP8 MoE weights & FP32
128x128 block scales (``w13: [E, 2*I, H] float8_e4m3fn``,
``w13_scale: [E, 2*I/128, H/128] float32``, ``w2: [E, H, I] float8_e4m3fn``,
``w2_scale: [E, H/128, I/128] float32``) with ZERO extra weight VRAM, replacing
Triton's 6-7 launch W8A8 block-FP8 pipeline (align, per-token-group FP8 quant,
GEMM1, unfused ``silu_and_mul``, second FP8 quant, GEMM2, ``moe_sum_reduce``) with
native SM120 hardware FP8 Tensor-Core MMA (``m16n8k32.e4m3.e4m3``) for ``M = 2..16``
and 32B ``v8.b32`` double-buffered warp-GEMV for ``M = 1`` at decode batch sizes
``1 <= M <= QUASAR_BLOCK_FP8_MOE_MAX_M`` (default ``1``; raise up to ``16`` via
``QUASAR_BLOCK_FP8_MOE_MAX_M``).

Environment controls:
  - ``QUASAR_BLOCK_FP8_MOE_SM120`` (default ``"1"``): set ``"0"`` to fall back to Triton.
  - ``QUASAR_BLOCK_FP8_MOE_MAX_M`` (default ``"1"``): max tokens routed to this kernel
    (clamped to ``[0, 16]``).
  - ``QUASAR_BLOCK_FP8_MOE_PDL`` (default ``"1"``): enable SM120 Programmatic Dependent Launch.
  - ``QUASAR_BLOCK_FP8_MOE_BN`` (default ``"0"`` = auto): force ``"32"``, ``"64"``, or ``"128"``
    N-tile regime in Stage-2 FP8-TC Up+SwiGLU for ``M = 2..16``.
  - ``QUASAR_BLOCK_FP8_MOE_DN_BN`` (default ``"0"`` = auto ``128``): force ``"64"`` (1-pass) or
    ``"128"`` (2-pass 8x activation reuse) N-tile regime in Stage-3 FP8-TC Down for ``M = 2..16``.
  - ``QUASAR_BLOCK_FP8_MOE_TILEM`` (default ``"0"`` = auto ``8``): force ``"8"`` (`kMaxNb=1`,
    half regs/SMEM) or ``"16"`` (`kMaxNb=2`) work-tile M cap for ``M = 9..16``.
  - ``QUASAR_BLOCK_FP8_MOE_ROUTED_FP32`` (default ``"0"``): set ``"1"`` to force FP32 Stage-3/4
    `routed` scratch instead of pre-weighted BF16 `routed_bf16` (diagnostic/A-B killswitch).
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Optional, Sequence

import torch

logger = logging.getLogger(__name__)

MAX_SUPPORTED_M = 16
DEFAULT_MAX_M = 1
MAX_SUPPORTED_TOPK = 16
MAX_SUPPORTED_EXPERTS = 2048

_LOGGED_ACTIVE = False
_PREALLOC_CAPS: dict[int, tuple[int, int, int]] = {}


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def max_m() -> int:
    raw = os.environ.get("QUASAR_BLOCK_FP8_MOE_MAX_M", str(DEFAULT_MAX_M)).strip()
    try:
        val = int(raw)
    except ValueError:
        val = DEFAULT_MAX_M
    return max(0, min(MAX_SUPPORTED_M, val))


def _default_pdl() -> bool:
    return _env_flag("QUASAR_BLOCK_FP8_MOE_PDL", "1")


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
    if not _env_flag("QUASAR_BLOCK_FP8_MOE_SM120", "1"):
        return False
    if max_m() <= 0:
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "block_fp8_moe_decode")


def prealloc(
    like: torch.Tensor,
    *,
    max_m_cap: int = MAX_SUPPORTED_M,
    hidden: int = 2560,
    inter: int = 640,
    top_k: int = 10,
) -> bool:
    ext = _get_ext()
    if ext is None or not hasattr(ext, "block_fp8_moe_prealloc"):
        return False
    eff_m = max(1, min(MAX_SUPPORTED_M, int(max_m_cap)))
    eff_k = max(1, min(MAX_SUPPORTED_TOPK, int(top_k)))
    eff_h = int(hidden)
    eff_i = int(inter)
    ok = bool(ext.block_fp8_moe_prealloc(like, eff_m, eff_h, eff_i, eff_k))
    if ok:
        dev_idx = like.device.index if like.device.index is not None else 0
        prev = _PREALLOC_CAPS.get(dev_idx, (0, 0, 0))
        _PREALLOC_CAPS[dev_idx] = (
            max(prev[0], eff_m * eff_k),
            max(prev[1], eff_h),
            max(prev[2], eff_i),
        )
    return ok


def can_use_block_fp8_moe_sm120(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: Optional[torch.Tensor],
    w2_scale: Optional[torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    block_shape: Optional[Sequence[int]],
    w2_block_shape: Optional[Sequence[int]] = None,
    activation: str = "silu",
    is_gated: bool = True,
    b13: Optional[torch.Tensor] = None,
    b2: Optional[torch.Tensor] = None,
    no_combine: bool = False,
    apply_router_weight_on_input: bool = False,
    fuse_swiglu_interleaved: bool = False,
    gemm1_alpha: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
    swiglu_limit: Optional[float] = None,
    paged_expert_info: Optional[object] = None,
    use_mxfp8: bool = False,
) -> bool:
    if not enabled():
        return False
    if (
        activation != "silu"
        or not is_gated
        or b13 is not None
        or b2 is not None
        or no_combine
        or apply_router_weight_on_input
        or fuse_swiglu_interleaved
        or gemm1_alpha is not None
        or gemm1_clamp_limit is not None
        or swiglu_limit is not None
        or paged_expert_info is not None
        or use_mxfp8
    ):
        return False
    if block_shape is None or len(block_shape) != 2 or int(block_shape[0]) != 128 or int(block_shape[1]) != 128:
        return False
    if w2_block_shape is not None and (
        len(w2_block_shape) != 2 or int(w2_block_shape[0]) != 128 or int(w2_block_shape[1]) != 128
    ):
        return False
    if w13_scale is None or w2_scale is None:
        return False
    if torch.compiler.is_compiling():
        return False
    if (
        not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or hidden_states.ndim != 2
    ):
        return False

    m, hidden = hidden_states.shape
    if m < 1 or m > max_m() or hidden < 128 or (hidden % 128) != 0:
        return False
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != m
        or topk_ids.shape[1] < 1
        or topk_ids.shape[1] > MAX_SUPPORTED_TOPK
        or topk_ids.dtype != torch.int32
        or not topk_ids.is_contiguous()
    ):
        return False
    top_k = int(topk_ids.shape[1])
    if (
        topk_weights.ndim != 2
        or topk_weights.shape != (m, top_k)
        or topk_weights.dtype != torch.float32
        or not topk_weights.is_contiguous()
    ):
        return False
    if (
        w13.ndim != 3
        or w2.ndim != 3
        or w13.dtype != torch.float8_e4m3fn
        or w2.dtype != torch.float8_e4m3fn
        or not w13.is_contiguous()
        or not w2.is_contiguous()
    ):
        return False

    num_experts, inter2, w13_h = w13.shape
    if (
        num_experts < 1
        or num_experts > MAX_SUPPORTED_EXPERTS
        or w13_h != hidden
        or (inter2 % 2) != 0
    ):
        return False
    inter = inter2 // 2
    if inter < 128 or (inter % 128) != 0:
        return False
    if w2.shape != (num_experts, hidden, inter):
        return False
    if (
        w13_scale.dtype != torch.float32
        or w2_scale.dtype != torch.float32
        or not w13_scale.is_contiguous()
        or not w2_scale.is_contiguous()
        or w13_scale.shape != (num_experts, inter2 // 128, hidden // 128)
        or w2_scale.shape != (num_experts, hidden // 128, inter // 128)
    ):
        return False

    return True


def _log_active_once(m: int, num_experts: int, hidden: int, inter: int, top_k: int) -> None:
    global _LOGGED_ACTIVE
    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.info(
            "Quasar: SM120/SM121 AOT PDL Block-FP8 SwiGLU MoE active "
            "(first=(M=%d, E=%d, H=%d, I=%d, top_k=%d), max_m=%d, pdl=%s)",
            m,
            num_experts,
            hidden,
            inter,
            top_k,
            max_m(),
            _default_pdl(),
        )


def block_fp8_moe_sm120(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    routed_scaling_factor: Optional[float] = None,
    inplace: bool = False,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Fused SM120/SM121 AOT PDL Block-FP8 (128x128) SwiGLU MoE."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "block_fp8_moe_decode"):
        raise RuntimeError(
            "qfuse_ext.block_fp8_moe_decode is not compiled in this Quasar build"
        )

    m, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    num_experts = int(w13.shape[0])
    inter = int(w13.shape[1]) // 2
    top_k = int(topk_ids.shape[1])
    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    rsf = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)

    _log_active_once(m, num_experts, hidden, inter, top_k)

    dev_idx = hidden_states.device.index if hidden_states.device.index is not None else 0
    cap_routes, cap_h, cap_i = _PREALLOC_CAPS.get(dev_idx, (0, 0, 0))
    need_routes = max_m() * top_k
    if (
        (cap_routes < need_routes or cap_h < hidden or cap_i < inter)
        and not torch.cuda.is_current_stream_capturing()
    ):
        prealloc(
            hidden_states,
            max_m_cap=max_m(),
            hidden=max(cap_h, hidden),
            inter=max(cap_i, inter),
            top_k=top_k,
        )

    eff_out = hidden_states if (inplace and out is None) else out
    return ext.block_fp8_moe_decode(
        hidden_states,
        topk_ids,
        topk_weights,
        w13,
        w13_scale,
        w2,
        w2_scale,
        rsf,
        eff_out,
        use_pdl,
    )
