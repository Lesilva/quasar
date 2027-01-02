# SPDX-License-Identifier: Apache-2.0
"""Quasar GB202 (SM120/SM121) 3-CTA/SM x 128-Thread Persistent Post-Attention Decode Megakernels.

Provides Python wrappers, eligibility guards, preallocation helpers, and a standalone
accuracy + CUDA-Graph replay stability + Cold-L2 speedup benchmark suite for:

  1. ``persistent_shortcut_moe_sm120`` & ``persistent_shortcut_moe_with_shared_sm120``
     (``NemoChonk-Nano-95B``):
     Single-launch persistent megakernel fusing Router GEMV + Sigmoid + bias + Top-10
     || ``fc1_latent_proj`` (BF16 or MXFP8) -> Marlin-repacked MXFP4 W4A8 FC1+ClampedReLU^2
     -> zero-barrier per-expert FC2 -> tile-fused ``fc2_norm`` (RMSNorm H=768)
     -> ``fc2_latent_proj`` (BF16 or MXFP8) + optional fused dense Shared Expert
     (``shared_up + ClampedReLU^2 + shared_down``, BF16 or MXFP8) + optional residual add.

  2. ``persistent_hc_moe_sm120`` & ``persistent_hc_moe_with_shared_sm120``
     (``Qwen4-35B`` & ``Agent-Venus-125B``):
     Single-launch dual-regime persistent megakernel (fast DP4A for ``M <= 4``, transposed
     SM120 ``m16n8k64`` TC for ``M = 5..16``) fusing Router GEMV + Softmax/Sigmoid + Top-K
     || activation quant || optional Shared Expert Gate dot || optional fused BF16 or
     Rowwise-FP8 Shared Expert (``gate_up + SwiGLU + down``) -> NVFP4 FC1+SwiGLU+Quant
     -> zero-barrier per-expert FC2 -> zero-Barrier-2 per-tile ``s_last`` canonical Top-K
     sum + ``sigmoid(shared_gate) * shared_out`` fused add.

Environment controls:
  - ``QUASAR_PERSISTENT_SHORTCUT_MOE`` (default ``"0"``): opt-in Shortcut persistent kernel (S=4096 verified cos>=0.99999; multi-kernel PDL TC baseline currently faster at 82–144 us).
  - ``QUASAR_PERSISTENT_SHORTCUT_MOE_MIN_M`` (default ``"1"``) & ``QUASAR_PERSISTENT_SHORTCUT_MOE_MAX_M`` (default ``"16"``): token-count dispatch window ``[min_m, max_m]`` (e.g. ``MIN_M=4, MAX_M=16`` for NemoChonk ``C1/C2/C4`` verify steps without regressing ``M=1`` draft steps).
  - ``QUASAR_PERSISTENT_SHORTCUT_V2`` (default ``"1"``): 4-CTA/SM (752-CTA) Shortcut v2 megakernel (set ``"0"`` for v1 3-CTA/SM).
  - ``QUASAR_PERSISTENT_SHORTCUT_V3`` (default ``"1"``): 576-CTA single-wave Phase-3B Shortcut v3 megakernel with single-pass L2-materialized ``y_normed`` (eliminates 192x redundant ``fc2_norm`` recomputation).
  - ``QUASAR_PERSISTENT_HC_MOE`` (default ``"1"``): toggle Qwen4/Venus persistent kernel.
  - ``QUASAR_PERSISTENT_HC_MOE_WITH_SHARED`` (default ``"1"``): toggle fused Shared Expert variant.
  - ``QUASAR_PERSISTENT_HC_BOUNDARY_FUSE`` (default ``"1"``): Phase -1 HC_boundary_2 fusion (gated to ``M <= 16`` via ``QUASAR_PERSISTENT_HC_BOUNDARY_FUSE_MAX_M`` and per-shape persistent window).
  - ``QUASAR_PERSISTENT_DECODE_PDL`` (default ``"1"``): toggle SM120 PDL chaining.
"""

from __future__ import annotations

import argparse
import functools
import logging
import os
import statistics
from typing import Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

MAX_PERSISTENT_M = 16
MAX_PERSISTENT_HC_M_CAP = 128
SHORTCUT_MODEL_H = 3072
SHORTCUT_LATENT_H = 768
SHORTCUT_INTER = 4096
SHORTCUT_SHARED_INTERS = (3072, 4096)
SHORTCUT_EXPERTS = 512
SHORTCUT_TOPK = 10

_HC_SUPPORTED_SHAPES = {
    (2048, 512, 256, 8),   # Qwen4-35B-A3B-NVFP4
    (2560, 640, 512, 10),  # Agent-Venus-125B-NVFP4
}

_SCORE_FUNC_MAP = {
    "softmax": 0,
    "sigmoid": 1,
}

_UE8M0_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt
    for dt in (getattr(torch, "float8_e8m0fnu", None), torch.uint8)
    if dt is not None
)

_FP8_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt
    for dt in (getattr(torch, "float8_e4m3fn", None), torch.uint8)
    if dt is not None
)

_LOGGED_SHORTCUT = False
_LOGGED_SHORTCUT_SHARED = False
_LOGGED_HC = False
_SHORTCUT_PREALLOC_DEVS: set[int] = set()
_HC_PREALLOC_DEVS: set[int] = set()


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _default_pdl() -> bool:
    return _env_flag("QUASAR_PERSISTENT_DECODE_PDL", "1")


@functools.lru_cache(maxsize=1)
def _is_sm12x_device() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


def _get_ext():
    from quasar.runtime.moe import _load_ext

    return _load_ext()


# ============================================================================
# 1. NemoChonk-Nano-95B Persistent Shortcut MoE Wrappers
# ============================================================================
def persistent_shortcut_v2_enabled() -> bool:
    return _env_flag("QUASAR_PERSISTENT_SHORTCUT_V2", "1")


def persistent_shortcut_v3_enabled() -> bool:
    return _env_flag("QUASAR_PERSISTENT_SHORTCUT_V3", "1")


def resolve_persistent_shortcut_moe_m_range() -> tuple[int, int]:
    """Return configured ``(min_m, max_m)`` token-count range for Persistent Shortcut MoE.

    Controlled by ``QUASAR_PERSISTENT_SHORTCUT_MOE_MIN_M`` (default ``1``) and
    ``QUASAR_PERSISTENT_SHORTCUT_MOE_MAX_M`` (default ``16``). Allows gating
    dispatch to e.g. ``MIN_M=4, MAX_M=16`` for NemoChonk verify steps without
    regressing ``M=1`` draft steps.
    """
    raw_min = os.environ.get("QUASAR_PERSISTENT_SHORTCUT_MOE_MIN_M", "").strip().lower()
    if not raw_min or raw_min == "auto":
        min_m = 1
    else:
        try:
            min_m = int(raw_min)
        except ValueError:
            min_m = 1
        min_m = max(1, min(MAX_PERSISTENT_M, min_m))

    raw_max = os.environ.get("QUASAR_PERSISTENT_SHORTCUT_MOE_MAX_M", "").strip().lower()
    if not raw_max or raw_max == "auto":
        max_m = MAX_PERSISTENT_M
    else:
        try:
            max_m = int(raw_max)
        except ValueError:
            max_m = MAX_PERSISTENT_M
        max_m = max(0, min(MAX_PERSISTENT_M, max_m))

    return min_m, max_m


def persistent_shortcut_moe_enabled() -> bool:
    if not _env_flag("QUASAR_PERSISTENT_SHORTCUT_MOE", "0"):
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_persistent_shortcut_moe")


def persistent_shortcut_moe_with_shared_enabled() -> bool:
    if not persistent_shortcut_moe_enabled():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_persistent_shortcut_moe_with_shared")


def persistent_shortcut_moe_prealloc(
    like: torch.Tensor,
    *,
    max_m: int = MAX_PERSISTENT_M,
) -> bool:
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_persistent_shortcut_moe_prealloc"):
        return False
    ok = bool(ext.qf_persistent_shortcut_moe_prealloc(like, min(int(max_m), MAX_PERSISTENT_M)))
    if ok:
        _SHORTCUT_PREALLOC_DEVS.add(like.device.index or 0)
    return ok


def _extract_mxfp8_linear(
    linear,
    *,
    expected_out: Optional[int | tuple[int, ...]] = None,
    expected_in: Optional[int | tuple[int, ...]] = None,
    device: Optional[torch.device] = None,
) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Extract canonical BF16 or row-major MXFP8 ``(weight, weight_scale_inv)`` from a linear module."""
    if (
        linear is None
        or getattr(linear, "bias", None) is not None
        or getattr(linear, "gather_output", False)
    ):
        return None
    weight = getattr(linear, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or getattr(weight, "is_shuffled", False)
        or not weight.is_cuda
        or not weight.is_contiguous()
        or weight.ndim != 2
        or (weight.data_ptr() & 31) != 0
    ):
        return None
    if device is not None and weight.device != device:
        return None
    out_dim, in_dim = int(weight.shape[0]), int(weight.shape[1])
    if expected_out is not None:
        allowed_out = (expected_out,) if isinstance(expected_out, int) else expected_out
        if out_dim not in allowed_out:
            return None
    if expected_in is not None:
        allowed_in = (expected_in,) if isinstance(expected_in, int) else expected_in
        if in_dim not in allowed_in:
            return None

    scale = getattr(linear, "weight_scale_inv", None)
    if scale is not None:
        qmethod = getattr(linear, "quant_method", None)
        backend = getattr(qmethod, "mxfp8_dense_backend", None)
        if backend is not None and backend.is_flashinfer_trtllm():
            return None
        qcfg = getattr(qmethod, "quant_config", None)
        if qcfg is not None and hasattr(qcfg, "use_mxfp8") and not qcfg.use_mxfp8:
            return None
        if (
            not isinstance(scale, torch.Tensor)
            or not scale.is_cuda
            or scale.device != weight.device
            or not scale.is_contiguous()
            or scale.ndim != 2
            or weight.dtype not in _FP8_DTYPES
            or scale.dtype not in _UE8M0_DTYPES
            or (in_dim % 32) != 0
            or tuple(scale.shape) != (out_dim, in_dim // 32)
        ):
            return None
        return weight, scale

    if weight.dtype != torch.bfloat16:
        return None
    return weight, None


def can_use_persistent_shortcut_moe(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    fc1_latent_w: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    fc2_latent_w: torch.Tensor,
    *,
    fc1_latent_scale: Optional[torch.Tensor] = None,
    fc2_latent_scale: Optional[torch.Tensor] = None,
) -> bool:
    if not persistent_shortcut_moe_enabled() or torch.compiler.is_compiling():
        return False
    if (
        not x.is_cuda
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or int(x.shape[1]) != SHORTCUT_MODEL_H
        or (x.data_ptr() & 31) != 0
    ):
        return False
    m = int(x.shape[0])
    min_m, max_m = resolve_persistent_shortcut_moe_m_range()
    if m < min_m or m > max_m:
        return False
    dev = x.device
    if (
        not gate_w.is_cuda
        or gate_w.device != dev
        or not gate_w.is_contiguous()
        or gate_w.dtype != torch.bfloat16
        or tuple(gate_w.shape) != (SHORTCUT_EXPERTS, SHORTCUT_MODEL_H)
        or (gate_w.data_ptr() & 31) != 0
    ):
        return False
    if fc1_latent_scale is not None:
        if (
            not fc1_latent_w.is_cuda
            or fc1_latent_w.device != dev
            or not fc1_latent_w.is_contiguous()
            or (fc1_latent_w.data_ptr() & 31) != 0
            or not fc1_latent_scale.is_cuda
            or fc1_latent_scale.device != dev
            or not fc1_latent_scale.is_contiguous()
            or fc1_latent_w.dtype not in _FP8_DTYPES
            or fc1_latent_scale.dtype not in _UE8M0_DTYPES
            or tuple(fc1_latent_w.shape) != (SHORTCUT_LATENT_H, SHORTCUT_MODEL_H)
            or tuple(fc1_latent_scale.shape) != (SHORTCUT_LATENT_H, SHORTCUT_MODEL_H // 32)
        ):
            return False
    elif (
        not fc1_latent_w.is_cuda
        or fc1_latent_w.device != dev
        or not fc1_latent_w.is_contiguous()
        or (fc1_latent_w.data_ptr() & 31) != 0
        or fc1_latent_w.dtype != torch.bfloat16
        or tuple(fc1_latent_w.shape) != (SHORTCUT_LATENT_H, SHORTCUT_MODEL_H)
    ):
        return False
    if fc2_latent_scale is not None:
        if (
            not fc2_latent_w.is_cuda
            or fc2_latent_w.device != dev
            or not fc2_latent_w.is_contiguous()
            or (fc2_latent_w.data_ptr() & 31) != 0
            or not fc2_latent_scale.is_cuda
            or fc2_latent_scale.device != dev
            or not fc2_latent_scale.is_contiguous()
            or fc2_latent_w.dtype not in _FP8_DTYPES
            or fc2_latent_scale.dtype not in _UE8M0_DTYPES
            or tuple(fc2_latent_w.shape) != (SHORTCUT_MODEL_H, SHORTCUT_LATENT_H)
            or tuple(fc2_latent_scale.shape) != (SHORTCUT_MODEL_H, SHORTCUT_LATENT_H // 32)
        ):
            return False
    elif (
        not fc2_latent_w.is_cuda
        or fc2_latent_w.device != dev
        or not fc2_latent_w.is_contiguous()
        or (fc2_latent_w.data_ptr() & 31) != 0
        or fc2_latent_w.dtype != torch.bfloat16
        or tuple(fc2_latent_w.shape) != (SHORTCUT_MODEL_H, SHORTCUT_LATENT_H)
    ):
        return False
    if (
        not w1.is_cuda
        or w1.device != dev
        or not w1.is_contiguous()
        or not w2.is_cuda
        or w2.device != dev
        or not w2.is_contiguous()
        or not w1_scale.is_cuda
        or w1_scale.device != dev
        or not w1_scale.is_contiguous()
        or not w2_scale.is_cuda
        or w2_scale.device != dev
        or not w2_scale.is_contiguous()
        or w1.dtype != torch.int32
        or w2.dtype != torch.int32
        or w1.ndim != 3
        or w2.ndim != 3
        or w1_scale.ndim != 3
        or w2_scale.ndim != 3
        or int(w1.shape[0]) != SHORTCUT_EXPERTS
        or int(w2.shape[0]) != SHORTCUT_EXPERTS
        or int(w1_scale.shape[0]) != SHORTCUT_EXPERTS
        or int(w2_scale.shape[0]) != SHORTCUT_EXPERTS
        or int(w1.shape[1]) * int(w1.shape[2]) != (SHORTCUT_LATENT_H // 16) * (SHORTCUT_INTER * 2)
        or int(w2.shape[1]) * int(w2.shape[2]) != (SHORTCUT_INTER // 16) * (SHORTCUT_LATENT_H * 2)
        or int(w1_scale.shape[1]) * int(w1_scale.shape[2]) != (SHORTCUT_LATENT_H // 32) * SHORTCUT_INTER
        or int(w2_scale.shape[1]) * int(w2_scale.shape[2]) != (SHORTCUT_INTER // 32) * SHORTCUT_LATENT_H
        or w1_scale.dtype not in _UE8M0_DTYPES
        or w2_scale.dtype not in _UE8M0_DTYPES
    ):
        return False
    return True


def can_use_persistent_shortcut_moe_with_shared(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    fc1_latent_w: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    fc2_latent_w: torch.Tensor,
    shared_up_w: torch.Tensor,
    shared_down_w: torch.Tensor,
    *,
    fc1_latent_scale: Optional[torch.Tensor] = None,
    fc2_latent_scale: Optional[torch.Tensor] = None,
    shared_x: Optional[torch.Tensor] = None,
    shared_up_scale: Optional[torch.Tensor] = None,
    shared_down_scale: Optional[torch.Tensor] = None,
) -> bool:
    if not persistent_shortcut_moe_with_shared_enabled():
        return False
    if not can_use_persistent_shortcut_moe(
        x, gate_w, fc1_latent_w, w1, w1_scale, w2, w2_scale, fc2_latent_w,
        fc1_latent_scale=fc1_latent_scale, fc2_latent_scale=fc2_latent_scale,
    ):
        return False
    dev = x.device
    if shared_x is not None and (
        not shared_x.is_cuda
        or shared_x.device != dev
        or not shared_x.is_contiguous()
        or shared_x.dtype != torch.bfloat16
        or tuple(shared_x.shape) != tuple(x.shape)
        or (shared_x.data_ptr() & 31) != 0
    ):
        return False
    if (
        not shared_up_w.is_cuda
        or shared_up_w.device != dev
        or not shared_up_w.is_contiguous()
        or shared_up_w.ndim != 2
        or (shared_up_w.data_ptr() & 31) != 0
        or not shared_down_w.is_cuda
        or shared_down_w.device != dev
        or not shared_down_w.is_contiguous()
        or shared_down_w.ndim != 2
        or (shared_down_w.data_ptr() & 31) != 0
    ):
        return False
    shared_inter = int(shared_up_w.shape[0])
    if (
        shared_inter not in SHORTCUT_SHARED_INTERS
        or int(shared_up_w.shape[1]) != SHORTCUT_MODEL_H
        or tuple(shared_down_w.shape) != (SHORTCUT_MODEL_H, shared_inter)
    ):
        return False
    if shared_up_scale is not None:
        if (
            shared_up_w.dtype not in _FP8_DTYPES
            or not shared_up_scale.is_cuda
            or shared_up_scale.device != dev
            or not shared_up_scale.is_contiguous()
            or shared_up_scale.dtype not in _UE8M0_DTYPES
            or tuple(shared_up_scale.shape) != (shared_inter, SHORTCUT_MODEL_H // 32)
        ):
            return False
    elif shared_up_w.dtype != torch.bfloat16:
        return False
    if shared_down_scale is not None:
        if (
            shared_down_w.dtype not in _FP8_DTYPES
            or not shared_down_scale.is_cuda
            or shared_down_scale.device != dev
            or not shared_down_scale.is_contiguous()
            or shared_down_scale.dtype not in _UE8M0_DTYPES
            or tuple(shared_down_scale.shape) != (SHORTCUT_MODEL_H, shared_inter // 32)
        ):
            return False
    elif shared_down_w.dtype != torch.bfloat16:
        return False
    return True


def persistent_shortcut_moe_sm120(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    fc1_latent_w: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    fc2_latent_w: torch.Tensor,
    *,
    correction_bias: Optional[torch.Tensor] = None,
    fc1_latent_scale: Optional[torch.Tensor] = None,
    fc2_norm_w: Optional[torch.Tensor] = None,
    fc2_latent_scale: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    clamp_limit: float = 16.0,
    fc2_norm_eps: float = 1e-6,
    renormalize: bool = True,
    bias_on_logits: bool = False,
    routed_scale: float = 1.0,
    pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Execute single-launch GB202 persistent Shortcut MoE megakernel (NemoChonk-Nano)."""
    global _LOGGED_SHORTCUT
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_persistent_shortcut_moe"):
        raise RuntimeError(
            "qfuse_ext.qf_persistent_shortcut_moe is not compiled in this Quasar build"
        )

    x_c = x.contiguous()
    dev_idx = x_c.device.index or 0
    if dev_idx not in _SHORTCUT_PREALLOC_DEVS and not torch.cuda.is_current_stream_capturing():
        persistent_shortcut_moe_prealloc(x_c)

    if not _LOGGED_SHORTCUT:
        _LOGGED_SHORTCUT = True
        logger.info(
            "Quasar: GB202 Persistent Shortcut MoE active (v2=%s, v3=%s, M=%d, fc1_mxfp8=%s, fc2_mxfp8=%s, pdl=%s)",
            persistent_shortcut_v2_enabled(),
            persistent_shortcut_v3_enabled(),
            int(x_c.shape[0]),
            fc1_latent_scale is not None,
            fc2_latent_scale is not None,
            _default_pdl() if pdl is None else bool(pdl),
        )

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    return ext.qf_persistent_shortcut_moe(
        x_c,
        gate_w.contiguous(),
        correction_bias.contiguous() if correction_bias is not None else None,
        fc1_latent_w.contiguous(),
        fc1_latent_scale.view(torch.uint8).contiguous() if fc1_latent_scale is not None else None,
        w1.contiguous(),
        w1_scale.view(torch.uint8).contiguous(),
        w2.contiguous(),
        w2_scale.view(torch.uint8).contiguous(),
        fc2_norm_w.contiguous() if fc2_norm_w is not None else None,
        fc2_latent_w.contiguous(),
        fc2_latent_scale.view(torch.uint8).contiguous() if fc2_latent_scale is not None else None,
        residual.contiguous() if residual is not None else None,
        out,
        float(clamp_limit),
        float(fc2_norm_eps),
        bool(renormalize),
        bool(bias_on_logits),
        float(routed_scale),
        use_pdl,
    )


def persistent_shortcut_moe_with_shared_sm120(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    fc1_latent_w: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    fc2_latent_w: torch.Tensor,
    shared_up_w: torch.Tensor,
    shared_down_w: torch.Tensor,
    *,
    correction_bias: Optional[torch.Tensor] = None,
    fc1_latent_scale: Optional[torch.Tensor] = None,
    fc2_norm_w: Optional[torch.Tensor] = None,
    fc2_latent_scale: Optional[torch.Tensor] = None,
    shared_x: Optional[torch.Tensor] = None,
    shared_up_scale: Optional[torch.Tensor] = None,
    shared_down_scale: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    clamp_limit: float = 16.0,
    shared_clamp_limit: float = 16.0,
    fc2_norm_eps: float = 1e-6,
    renormalize: bool = True,
    bias_on_logits: bool = False,
    routed_scale: float = 1.0,
    pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Execute single-launch GB202 persistent Shortcut MoE + Fused Dense Shared Expert."""
    global _LOGGED_SHORTCUT_SHARED
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_persistent_shortcut_moe_with_shared"):
        raise RuntimeError(
            "qfuse_ext.qf_persistent_shortcut_moe_with_shared is not compiled in this Quasar build"
        )

    x_c = x.contiguous()
    dev_idx = x_c.device.index or 0
    if dev_idx not in _SHORTCUT_PREALLOC_DEVS and not torch.cuda.is_current_stream_capturing():
        persistent_shortcut_moe_prealloc(x_c)

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    if not _LOGGED_SHORTCUT_SHARED:
        _LOGGED_SHORTCUT_SHARED = True
        logger.info(
            "Quasar: GB202 Persistent Shortcut MoE + Fused Shared active "
            "(v2=%s, v3=%s, M=%d, shared_inter=%d, fc1_mxfp8=%s, fc2_mxfp8=%s, "
            "shared_up_mxfp8=%s, shared_down_mxfp8=%s, pdl=%s)",
            persistent_shortcut_v2_enabled(),
            persistent_shortcut_v3_enabled(),
            int(x_c.shape[0]),
            int(shared_up_w.shape[0]),
            fc1_latent_scale is not None,
            fc2_latent_scale is not None,
            shared_up_scale is not None,
            shared_down_scale is not None,
            use_pdl,
        )

    return ext.qf_persistent_shortcut_moe_with_shared(
        x_c,
        gate_w.contiguous(),
        correction_bias.contiguous() if correction_bias is not None else None,
        fc1_latent_w.contiguous(),
        fc1_latent_scale.view(torch.uint8).contiguous() if fc1_latent_scale is not None else None,
        w1.contiguous(),
        w1_scale.view(torch.uint8).contiguous(),
        w2.contiguous(),
        w2_scale.view(torch.uint8).contiguous(),
        fc2_norm_w.contiguous() if fc2_norm_w is not None else None,
        fc2_latent_w.contiguous(),
        fc2_latent_scale.view(torch.uint8).contiguous() if fc2_latent_scale is not None else None,
        shared_x.contiguous() if shared_x is not None else None,
        shared_up_w.contiguous(),
        shared_up_scale.view(torch.uint8).contiguous() if shared_up_scale is not None else None,
        shared_down_w.contiguous(),
        shared_down_scale.view(torch.uint8).contiguous() if shared_down_scale is not None else None,
        residual.contiguous() if residual is not None else None,
        out,
        float(clamp_limit),
        float(shared_clamp_limit),
        float(fc2_norm_eps),
        bool(renormalize),
        bool(bias_on_logits),
        float(routed_scale),
        use_pdl,
    )


def try_persistent_shortcut_moe_with_shared(
    moe,
    routed_input: torch.Tensor,
    shared_input: torch.Tensor,
) -> Optional[torch.Tensor]:
    """High-level SGLang helper for NemoChonk-Nano Persistent Shortcut MoE v2 (752 CTAs)."""
    if (
        not persistent_shortcut_moe_with_shared_enabled()
        or torch.compiler.is_compiling()
        or getattr(moe, "reduce_routed", False)
        or getattr(moe, "gather_tokens", False)
        or not routed_input.is_cuda
        or routed_input.ndim != 2
        or routed_input.dtype != torch.bfloat16
    ):
        return None

    m = int(routed_input.shape[0])
    min_m, max_m = resolve_persistent_shortcut_moe_m_range()
    if m < min_m or m > max_m:
        dev_idx = routed_input.device.index or 0
        if dev_idx not in _SHORTCUT_PREALLOC_DEVS and not torch.cuda.is_current_stream_capturing():
            persistent_shortcut_moe_prealloc(routed_input)
        return None

    experts = getattr(moe, "experts", None)
    shared = getattr(moe, "shared_experts", None)
    gate = getattr(moe, "gate", None)
    fc1_proj = getattr(moe, "fc1_latent_proj", None)
    fc2_proj = getattr(moe, "fc2_latent_proj", None)
    fc2_norm = getattr(moe, "fc2_norm", None)
    if (
        experts is None
        or shared is None
        or gate is None
        or fc1_proj is None
        or fc2_proj is None
        or getattr(gate, "bias", None) is not None
        or getattr(experts, "_quasar_inline_csf_w1_payload", None) is not None
        or getattr(experts, "_quasar_csf_w13_sf", None) is not None
        or getattr(getattr(experts, "dispatcher", None), "local_expert_mapping", None) is not None
        or getattr(experts, "w13_weight_bias", None) is not None
        or getattr(experts, "w2_weight_bias", None) is not None
    ):
        return None

    cfg = getattr(experts, "moe_runner_config", None)
    if cfg is not None and (
        getattr(cfg, "activation", "relu2") != "relu2"
        or getattr(cfg, "is_gated", False)
        or getattr(cfg, "gemm1_alpha", None) is not None
        or getattr(cfg, "no_combine", False)
        or getattr(cfg, "apply_router_weight_on_input", False)
        or getattr(cfg, "paged_expert_info", None) is not None
    ):
        return None

    w1 = getattr(experts, "w13_weight", None)
    w1_s = getattr(experts, "w13_weight_scale", None)
    w2 = getattr(experts, "w2_weight", None)
    w2_s = getattr(experts, "w2_weight_scale", None)
    sh_up = getattr(shared, "up_proj", None)
    sh_dn = getattr(shared, "down_proj", None)
    if (
        w1 is None
        or w1_s is None
        or w2 is None
        or w2_s is None
        or sh_up is None
        or sh_dn is None
    ):
        return None

    dev = routed_input.device
    fc1_res = _extract_mxfp8_linear(
        fc1_proj, expected_out=SHORTCUT_LATENT_H, expected_in=SHORTCUT_MODEL_H, device=dev
    )
    fc2_res = _extract_mxfp8_linear(
        fc2_proj, expected_out=SHORTCUT_MODEL_H, expected_in=SHORTCUT_LATENT_H, device=dev
    )
    sh_up_res = _extract_mxfp8_linear(
        sh_up, expected_out=SHORTCUT_SHARED_INTERS, expected_in=SHORTCUT_MODEL_H, device=dev
    )
    if fc1_res is None or fc2_res is None or sh_up_res is None:
        return None
    fc1_w, fc1_s = fc1_res
    fc2_w, fc2_s = fc2_res
    sh_up_w, sh_up_s = sh_up_res
    shared_inter = int(sh_up_w.shape[0])
    sh_dn_res = _extract_mxfp8_linear(
        sh_dn, expected_out=SHORTCUT_MODEL_H, expected_in=shared_inter, device=dev
    )
    if sh_dn_res is None:
        return None
    sh_dn_w, sh_dn_s = sh_dn_res

    gate_w = getattr(gate, "weight", None)
    if gate_w is None:
        return None

    correction_bias = getattr(gate, "e_score_correction_bias", None)
    if correction_bias is not None and (
        not correction_bias.is_cuda
        or correction_bias.device != dev
        or not correction_bias.is_contiguous()
        or correction_bias.dtype not in (torch.float32, torch.bfloat16)
        or correction_bias.numel() != SHORTCUT_EXPERTS
    ):
        return None

    fc2_norm_w = getattr(fc2_norm, "weight", None) if fc2_norm is not None else None
    if fc2_norm_w is not None and (
        not fc2_norm_w.is_cuda
        or fc2_norm_w.device != dev
        or not fc2_norm_w.is_contiguous()
        or fc2_norm_w.dtype != torch.bfloat16
        or fc2_norm_w.numel() != SHORTCUT_LATENT_H
    ):
        return None

    if not can_use_persistent_shortcut_moe_with_shared(
        routed_input,
        gate_w,
        fc1_w,
        w1,
        w1_s,
        w2,
        w2_s,
        fc2_w,
        sh_up_w,
        sh_dn_w,
        fc1_latent_scale=fc1_s,
        fc2_latent_scale=fc2_s,
        shared_x=shared_input,
        shared_up_scale=sh_up_s,
        shared_down_scale=sh_dn_s,
    ):
        return None

    raw_clamp = getattr(cfg, "gemm1_clamp_limit", None) if cfg is not None else None
    clamp_limit = float(16.0 if raw_clamp is None else raw_clamp)
    raw_shared_clamp = getattr(shared, "clamp_value", None)
    shared_clamp = float(clamp_limit if raw_shared_clamp is None else raw_shared_clamp)
    fc2_norm_eps = float(getattr(fc2_norm, "variance_epsilon", 1e-6)) if fc2_norm is not None else 1e-6
    bias_on_logits = getattr(moe, "_router_bias_space", "score") == "logit"

    return persistent_shortcut_moe_with_shared_sm120(
        routed_input,
        gate_w,
        fc1_w,
        w1,
        w1_s,
        w2,
        w2_s,
        fc2_w,
        sh_up_w,
        sh_dn_w,
        correction_bias=correction_bias,
        fc1_latent_scale=fc1_s,
        fc2_norm_w=fc2_norm_w,
        fc2_latent_scale=fc2_s,
        shared_x=shared_input,
        shared_up_scale=sh_up_s,
        shared_down_scale=sh_dn_s,
        clamp_limit=clamp_limit,
        shared_clamp_limit=shared_clamp,
        fc2_norm_eps=fc2_norm_eps,
        renormalize=bool(getattr(moe, "_router_renormalize", True)),
        bias_on_logits=bias_on_logits,
        routed_scale=float(getattr(moe, "_router_routed_scale", 1.0)),
    )


# ============================================================================
# 2. Qwen4-35B & Agent-Venus-125B Persistent Post-Attn NVFP4 MoE Wrappers
# ============================================================================
def persistent_hc_moe_enabled() -> bool:
    if not _env_flag("QUASAR_PERSISTENT_HC_MOE", "1"):
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_persistent_hc_moe")


def persistent_hc_moe_with_shared_enabled() -> bool:
    if not persistent_hc_moe_enabled():
        return False
    if not _env_flag("QUASAR_PERSISTENT_HC_MOE_WITH_SHARED", "1"):
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_persistent_hc_moe_with_shared")


def persistent_hc_boundary_fuse_enabled() -> bool:
    if not persistent_hc_moe_with_shared_enabled():
        return False
    if not _env_flag("QUASAR_PERSISTENT_HC_BOUNDARY_FUSE", "1"):
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_persistent_hc_moe_with_shared_boundary")


def persistent_hc_boundary_fuse_max_m() -> int:
    """Return configured max M for Phase -1 HC_boundary_2 fusion (default 16, cap 128).

    Phase -1 uses 1-wave scalar FP8 down/up projection (eliminates 2-3 boundary launches
    across M=1..16 on Qwen4 and Agent-Venus, including CSF-FW4); for M > 16, standalone
    TC hc_boundary_fp8_sm120 plus persistent/TC MoE is faster.
    """
    raw = os.environ.get("QUASAR_PERSISTENT_HC_BOUNDARY_FUSE_MAX_M", "").strip().lower()
    if not raw or raw == "auto":
        return MAX_PERSISTENT_M
    try:
        val = int(raw)
    except ValueError:
        val = MAX_PERSISTENT_M
    return max(0, min(MAX_PERSISTENT_HC_M_CAP, val))


def persistent_hc_moe_max_m() -> int:
    """Return configured max M for GB202 Persistent HC MoE (default 128, cap 128)."""
    raw = os.environ.get("QUASAR_PERSISTENT_HC_MOE_MAX_M", "").strip().lower()
    if not raw or raw == "auto":
        return MAX_PERSISTENT_HC_M_CAP
    try:
        val = int(raw)
    except ValueError:
        val = MAX_PERSISTENT_HC_M_CAP
    return max(1, min(MAX_PERSISTENT_HC_M_CAP, val))


def persistent_hc_moe_prealloc(
    like: torch.Tensor,
    *,
    max_m: int = MAX_PERSISTENT_HC_M_CAP,
    max_h: int = 2560,
    max_i: int = 640,
    max_e: int = 512,
    max_topk: int = 10,
) -> bool:
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_persistent_hc_moe_prealloc"):
        return False
    ok = bool(
        ext.qf_persistent_hc_moe_prealloc(
            like,
            min(int(max_m), MAX_PERSISTENT_HC_M_CAP),
            int(max_h),
            int(max_i),
            int(max_e),
            int(max_topk),
        )
    )
    if ok:
        _HC_PREALLOC_DEVS.add(like.device.index or 0)
    return ok


def can_use_persistent_hc_moe(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    top_k: int,
    *,
    score_func: str = "softmax",
    max_m: Optional[int] = None,
) -> bool:
    if not persistent_hc_moe_enabled() or torch.compiler.is_compiling():
        return False
    if score_func not in _SCORE_FUNC_MAP:
        return False
    if (
        not x.is_cuda
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or x.ndim != 2
    ):
        return False
    m, hidden = int(x.shape[0]), int(x.shape[1])
    eff_max_m = (
        min(MAX_PERSISTENT_HC_M_CAP, int(max_m))
        if max_m is not None
        else persistent_hc_moe_max_m()
    )
    if m < 1 or m > eff_max_m:
        return False
    if (
        w13.ndim != 3
        or w2.ndim != 3
        or not w13.is_cuda
        or not w2.is_cuda
        or w13.device != x.device
        or w2.device != x.device
        or w13.dtype != torch.uint8
        or w2.dtype != torch.uint8
        or not w13.is_contiguous()
        or not w2.is_contiguous()
        or not w13_sf.is_cuda
        or not w2_sf.is_cuda
        or w13_sf.device != x.device
        or w2_sf.device != x.device
        or not w13_sf.is_contiguous()
        or not w2_sf.is_contiguous()
        or w13_sf.element_size() != 1
        or w2_sf.element_size() != 1
    ):
        return False
    e = int(w13.shape[0])
    inter = int(w2.shape[2]) * 2
    if (hidden, inter, e, int(top_k)) not in _HC_SUPPORTED_SHAPES:
        return False
    if (
        not gate_w.is_cuda
        or gate_w.device != x.device
        or not gate_w.is_contiguous()
        or gate_w.dtype != torch.bfloat16
        or tuple(gate_w.shape) != (e, hidden)
    ):
        return False
    return True


def can_use_persistent_hc_moe_with_shared(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    shared_gate_up_w: torch.Tensor,
    shared_down_w: torch.Tensor,
    top_k: int,
    *,
    shared_gate_up_scale: Optional[torch.Tensor] = None,
    shared_down_scale: Optional[torch.Tensor] = None,
    shared_gate_w: Optional[torch.Tensor] = None,
    score_func: str = "softmax",
    max_m: Optional[int] = None,
) -> bool:
    if not persistent_hc_moe_with_shared_enabled():
        return False
    if not can_use_persistent_hc_moe(
        x, gate_w, w13, w13_sf, w2, w2_sf, top_k, score_func=score_func, max_m=max_m
    ):
        return False
    hidden = int(x.shape[1])
    inter = int(w2.shape[2]) * 2
    if (
        not shared_gate_up_w.is_cuda
        or not shared_down_w.is_cuda
        or shared_gate_up_w.device != x.device
        or shared_down_w.device != x.device
        or not shared_gate_up_w.is_contiguous()
        or not shared_down_w.is_contiguous()
    ):
        return False
    is_fp8 = shared_gate_up_scale is not None
    if (shared_down_scale is not None) != is_fp8:
        return False
    if is_fp8:
        if (
            shared_gate_up_w.dtype not in _FP8_DTYPES
            or shared_down_w.dtype not in _FP8_DTYPES
            or not shared_gate_up_scale.is_cuda
            or not shared_down_scale.is_cuda
            or shared_gate_up_scale.device != x.device
            or shared_down_scale.device != x.device
            or not shared_gate_up_scale.is_contiguous()
            or not shared_down_scale.is_contiguous()
            or shared_gate_up_scale.dtype != torch.float32
            or shared_down_scale.dtype != torch.float32
            or tuple(shared_gate_up_w.shape) != (2 * inter, hidden)
            or tuple(shared_down_w.shape) != (hidden, inter)
            or shared_gate_up_scale.numel() not in (1, 2 * inter)
            or shared_down_scale.numel() not in (1, hidden)
        ):
            return False
    else:
        if (
            shared_gate_up_w.dtype != torch.bfloat16
            or shared_down_w.dtype != torch.bfloat16
            or tuple(shared_gate_up_w.shape) != (2 * inter, hidden)
            or tuple(shared_down_w.shape) != (hidden, inter)
        ):
            return False
    if shared_gate_w is not None and (
        not shared_gate_w.is_cuda
        or shared_gate_w.device != x.device
        or not shared_gate_w.is_contiguous()
        or shared_gate_w.dtype != torch.bfloat16
        or shared_gate_w.numel() != hidden
    ):
        return False
    return True


def persistent_hc_moe_sm120(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    g1_alpha: torch.Tensor,
    a1_gscale: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    g2_alpha: torch.Tensor,
    a2_gscale: torch.Tensor,
    *,
    top_k: int,
    correction_bias: Optional[torch.Tensor] = None,
    shared_out: Optional[torch.Tensor] = None,
    shared_gate_w: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    score_func: str = "softmax",
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    pdl: Optional[bool] = None,
    shared_event: int = 0,
) -> torch.Tensor:
    """Execute single-launch GB202 persistent Post-Attn NVFP4 MoE (Qwen4-35B / Venus-125B)."""
    global _LOGGED_HC
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_persistent_hc_moe"):
        raise RuntimeError(
            "qfuse_ext.qf_persistent_hc_moe is not compiled in this Quasar build"
        )
    if score_func not in _SCORE_FUNC_MAP:
        raise ValueError(f"Unsupported score_func={score_func!r}; expected 'softmax' or 'sigmoid'")

    x_c = x.contiguous()
    dev_idx = x_c.device.index or 0
    if dev_idx not in _HC_PREALLOC_DEVS and not torch.cuda.is_current_stream_capturing():
        persistent_hc_moe_prealloc(x_c)

    if not _LOGGED_HC:
        _LOGGED_HC = True
        logger.info(
            "Quasar: GB202 Persistent HC NVFP4 MoE active (M=%d, H=%d, I=%d, E=%d, K=%d, pdl=%s)",
            int(x_c.shape[0]),
            int(x_c.shape[1]),
            int(w2.shape[2]) * 2,
            int(w13.shape[0]),
            int(top_k),
            _default_pdl() if pdl is None else bool(pdl),
        )

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    return ext.qf_persistent_hc_moe(
        x_c,
        gate_w.contiguous(),
        correction_bias.contiguous() if correction_bias is not None else None,
        w13.contiguous(),
        w13_sf.view(torch.uint8).contiguous(),
        g1_alpha.contiguous(),
        a1_gscale.contiguous(),
        w2.contiguous(),
        w2_sf.view(torch.uint8).contiguous(),
        g2_alpha.contiguous(),
        a2_gscale.contiguous(),
        shared_out.contiguous() if shared_out is not None else None,
        shared_gate_w.contiguous() if shared_gate_w is not None else None,
        out,
        int(top_k),
        _SCORE_FUNC_MAP[score_func],
        bool(renormalize),
        float(routed_scaling_factor),
        use_pdl,
        int(shared_event),
    )


def persistent_hc_moe_with_shared_sm120(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    g1_alpha: torch.Tensor,
    a1_gscale: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    g2_alpha: torch.Tensor,
    a2_gscale: torch.Tensor,
    shared_gate_up_w: torch.Tensor,
    shared_down_w: torch.Tensor,
    *,
    top_k: int,
    correction_bias: Optional[torch.Tensor] = None,
    shared_gate_up_scale: Optional[torch.Tensor] = None,
    shared_down_scale: Optional[torch.Tensor] = None,
    shared_gate_w: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    score_func: str = "softmax",
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Execute single-launch GB202 persistent Post-Attn NVFP4 MoE + Fused Shared Expert."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_persistent_hc_moe_with_shared"):
        raise RuntimeError(
            "qfuse_ext.qf_persistent_hc_moe_with_shared is not compiled in this Quasar build"
        )
    if score_func not in _SCORE_FUNC_MAP:
        raise ValueError(f"Unsupported score_func={score_func!r}; expected 'softmax' or 'sigmoid'")

    x_c = x.contiguous()
    dev_idx = x_c.device.index or 0
    if dev_idx not in _HC_PREALLOC_DEVS and not torch.cuda.is_current_stream_capturing():
        persistent_hc_moe_prealloc(
            x_c,
            max_m=MAX_PERSISTENT_HC_M_CAP,
            max_h=int(x_c.shape[1]),
            max_i=int(w2.shape[2]) * 2,
            max_e=int(w13.shape[0]),
            max_topk=int(top_k),
        )

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    return ext.qf_persistent_hc_moe_with_shared(
        x_c,
        gate_w.contiguous(),
        correction_bias.contiguous() if correction_bias is not None else None,
        w13.contiguous(),
        w13_sf.view(torch.uint8).contiguous(),
        g1_alpha.contiguous(),
        a1_gscale.contiguous(),
        w2.contiguous(),
        w2_sf.view(torch.uint8).contiguous(),
        g2_alpha.contiguous(),
        a2_gscale.contiguous(),
        shared_gate_up_w.contiguous(),
        shared_gate_up_scale.reshape(-1).contiguous() if shared_gate_up_scale is not None else None,
        shared_down_w.contiguous(),
        shared_down_scale.reshape(-1).contiguous() if shared_down_scale is not None else None,
        shared_gate_w.contiguous() if shared_gate_w is not None else None,
        out,
        int(top_k),
        _SCORE_FUNC_MAP[score_func],
        bool(renormalize),
        float(routed_scaling_factor),
        use_pdl,
    )


def can_use_persistent_hc_moe_with_shared_boundary(
    hc_x: torch.Tensor,
    hc_norm_w: torch.Tensor,
    hc_down_fp8: torch.Tensor,
    hc_s_down: torch.Tensor,
    hc_up_fp8: torch.Tensor,
    hc_s_up: torch.Tensor,
    gate_w: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    shared_gate_up_w: torch.Tensor,
    shared_down_w: torch.Tensor,
    top_k: int,
    *,
    w13_sf: Optional[torch.Tensor] = None,
    w2_sf: Optional[torch.Tensor] = None,
    w13_sf_payload: Optional[torch.Tensor] = None,
    w13_sf_offsets: Optional[torch.Tensor] = None,
    w2_sf_payload: Optional[torch.Tensor] = None,
    w2_sf_offsets: Optional[torch.Tensor] = None,
    csf_mode: Optional[str] = None,
    shared_gate_up_scale: Optional[torch.Tensor] = None,
    shared_down_scale: Optional[torch.Tensor] = None,
    shared_gate_w: Optional[torch.Tensor] = None,
    hc_y: Optional[torch.Tensor] = None,
    hc_gate_in: Optional[torch.Tensor] = None,
    hc_inject_bf16: Optional[torch.Tensor] = None,
    score_func: str = "softmax",
    max_m: Optional[int] = None,
) -> bool:
    if not persistent_hc_boundary_fuse_enabled() or torch.compiler.is_compiling():
        return False
    if score_func not in _SCORE_FUNC_MAP:
        return False
    if (
        not hc_x.is_cuda
        or not hc_x.is_contiguous()
        or hc_x.dtype != torch.bfloat16
        or hc_x.ndim != 2
    ):
        return False
    m, width = int(hc_x.shape[0]), int(hc_x.shape[1])
    eff_max_m = (
        min(MAX_PERSISTENT_HC_M_CAP, int(max_m))
        if max_m is not None
        else min(persistent_hc_moe_max_m(), persistent_hc_boundary_fuse_max_m())
    )
    if m < 1 or m > eff_max_m or (width % 4) != 0:
        return False
    hidden = width // 4
    rank = hidden // 8
    dev = hc_x.device
    if (
        w13.ndim != 3
        or w2.ndim != 3
        or not w13.is_cuda
        or not w2.is_cuda
        or w13.device != dev
        or w2.device != dev
        or w13.dtype != torch.uint8
        or w2.dtype != torch.uint8
        or not w13.is_contiguous()
        or not w2.is_contiguous()
    ):
        return False
    e = int(w13.shape[0])
    inter = int(w2.shape[2]) * 2
    if (hidden, inter, e, int(top_k)) not in _HC_SUPPORTED_SHAPES:
        return False
    if (
        not hc_norm_w.is_cuda
        or hc_norm_w.device != dev
        or not hc_norm_w.is_contiguous()
        or hc_norm_w.dtype != torch.bfloat16
        or hc_norm_w.numel() != width
        or not hc_down_fp8.is_cuda
        or hc_down_fp8.device != dev
        or not hc_down_fp8.is_contiguous()
        or hc_down_fp8.element_size() != 1
        or tuple(hc_down_fp8.shape) != (rank, width)
        or not hc_s_down.is_cuda
        or hc_s_down.device != dev
        or not hc_s_down.is_contiguous()
        or hc_s_down.dtype != torch.float32
        or hc_s_down.numel() != rank
        or not hc_up_fp8.is_cuda
        or hc_up_fp8.device != dev
        or not hc_up_fp8.is_contiguous()
        or hc_up_fp8.element_size() != 1
        or tuple(hc_up_fp8.shape) != (width, rank)
        or not hc_s_up.is_cuda
        or hc_s_up.device != dev
        or not hc_s_up.is_contiguous()
        or hc_s_up.dtype != torch.float32
        or hc_s_up.numel() != width
    ):
        return False
    if hc_y is not None:
        if (
            hc_gate_in is None
            or not hc_y.is_cuda
            or hc_y.device != dev
            or not hc_y.is_contiguous()
            or hc_y.dtype != torch.bfloat16
            or tuple(hc_y.shape) != (m, hidden)
            or not hc_gate_in.is_cuda
            or hc_gate_in.device != dev
            or not hc_gate_in.is_contiguous()
            or hc_gate_in.dtype != torch.float32
            or hc_gate_in.numel() not in (m * 4, m * 16)
        ):
            return False
    if hc_inject_bf16 is not None and (
        not hc_inject_bf16.is_cuda
        or hc_inject_bf16.device != dev
        or not hc_inject_bf16.is_contiguous()
        or hc_inject_bf16.dtype != torch.bfloat16
        or tuple(hc_inject_bf16.shape) != (4, width)
    ):
        return False
    use_csf = w13_sf_payload is not None
    if use_csf:
        ext = _get_ext()
        req_fn = (
            "qf_persistent_hc_moe_with_shared_boundary_csf_fw4"
            if csf_mode == "fw4"
            else "qf_persistent_hc_moe_with_shared_boundary_csf"
        )
        if ext is None or not hasattr(ext, req_fn):
            return False
        if (
            w13_sf_offsets is None
            or w2_sf_payload is None
            or w2_sf_offsets is None
            or not w13_sf_payload.is_cuda
            or not w2_sf_payload.is_cuda
            or not w13_sf_offsets.is_cuda
            or not w2_sf_offsets.is_cuda
            or w13_sf_payload.device != dev
            or w2_sf_payload.device != dev
            or w13_sf_offsets.device != dev
            or w2_sf_offsets.device != dev
        ):
            return False
    else:
        if (
            w13_sf is None
            or w2_sf is None
            or not w13_sf.is_cuda
            or not w2_sf.is_cuda
            or w13_sf.device != dev
            or w2_sf.device != dev
            or not w13_sf.is_contiguous()
            or not w2_sf.is_contiguous()
            or w13_sf.element_size() != 1
            or w2_sf.element_size() != 1
        ):
            return False
    if (
        not gate_w.is_cuda
        or gate_w.device != dev
        or not gate_w.is_contiguous()
        or gate_w.dtype != torch.bfloat16
        or tuple(gate_w.shape) != (e, hidden)
        or not shared_gate_up_w.is_cuda
        or not shared_down_w.is_cuda
        or shared_gate_up_w.device != dev
        or shared_down_w.device != dev
        or not shared_gate_up_w.is_contiguous()
        or not shared_down_w.is_contiguous()
    ):
        return False
    is_fp8 = shared_gate_up_scale is not None
    if (shared_down_scale is not None) != is_fp8:
        return False
    if is_fp8:
        if (
            shared_gate_up_w.dtype not in _FP8_DTYPES
            or shared_down_w.dtype not in _FP8_DTYPES
            or not shared_gate_up_scale.is_cuda
            or not shared_down_scale.is_cuda
            or shared_gate_up_scale.device != dev
            or shared_down_scale.device != dev
            or tuple(shared_gate_up_w.shape) != (2 * inter, hidden)
            or tuple(shared_down_w.shape) != (hidden, inter)
            or shared_gate_up_scale.dtype != torch.float32
            or shared_down_scale.dtype != torch.float32
        ):
            return False
    else:
        if (
            shared_gate_up_w.dtype != torch.bfloat16
            or shared_down_w.dtype != torch.bfloat16
            or tuple(shared_gate_up_w.shape) != (2 * inter, hidden)
            or tuple(shared_down_w.shape) != (hidden, inter)
        ):
            return False
    if shared_gate_w is not None and (
        not shared_gate_w.is_cuda
        or shared_gate_w.device != dev
        or not shared_gate_w.is_contiguous()
        or shared_gate_w.dtype != torch.bfloat16
        or shared_gate_w.numel() != hidden
    ):
        return False
    return True


def persistent_hc_moe_with_shared_boundary_sm120(
    hc_x: torch.Tensor,
    hc_norm_w: torch.Tensor,
    hc_down_fp8: torch.Tensor,
    hc_s_down: torch.Tensor,
    hc_up_fp8: torch.Tensor,
    hc_s_up: torch.Tensor,
    hc_eps: float,
    gate_w: torch.Tensor,
    w13: torch.Tensor,
    g1_alpha: torch.Tensor,
    a1_gscale: torch.Tensor,
    w2: torch.Tensor,
    g2_alpha: torch.Tensor,
    a2_gscale: torch.Tensor,
    shared_gate_up_w: torch.Tensor,
    shared_down_w: torch.Tensor,
    *,
    top_k: int,
    hc_y: Optional[torch.Tensor] = None,
    hc_gate_in: Optional[torch.Tensor] = None,
    hc_x_out: Optional[torch.Tensor] = None,
    hc_inject_bf16: Optional[torch.Tensor] = None,
    hc_gate_out: Optional[torch.Tensor] = None,
    w13_sf: Optional[torch.Tensor] = None,
    w2_sf: Optional[torch.Tensor] = None,
    w13_sf_payload: Optional[torch.Tensor] = None,
    w13_sf_offsets: Optional[torch.Tensor] = None,
    w2_sf_payload: Optional[torch.Tensor] = None,
    w2_sf_offsets: Optional[torch.Tensor] = None,
    csf_mode: Optional[str] = None,
    correction_bias: Optional[torch.Tensor] = None,
    shared_gate_up_scale: Optional[torch.Tensor] = None,
    shared_down_scale: Optional[torch.Tensor] = None,
    shared_gate_w: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    score_func: str = "softmax",
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Execute single-launch GB202 Phase -1 HC_boundary_2 + Persistent NVFP4 MoE + Shared Expert.

    Returns ``(moe_out [M, H], combined_x [M, 4*H], gate_out [M, 4] or None)``.
    """
    ext = _get_ext()
    use_csf = w13_sf_payload is not None
    use_fw4 = use_csf and csf_mode == "fw4"
    fn_name = (
        "qf_persistent_hc_moe_with_shared_boundary_csf_fw4"
        if use_fw4
        else (
            "qf_persistent_hc_moe_with_shared_boundary_csf"
            if use_csf
            else "qf_persistent_hc_moe_with_shared_boundary"
        )
    )
    if ext is None or not hasattr(ext, fn_name):
        raise RuntimeError(f"qfuse_ext.{fn_name} is not compiled in this Quasar build")
    if score_func not in _SCORE_FUNC_MAP:
        raise ValueError(f"Unsupported score_func={score_func!r}")

    hc_x_c = hc_x.contiguous()
    m = int(hc_x_c.shape[0])
    hidden = int(hc_x_c.shape[1]) // 4
    dev_idx = hc_x_c.device.index or 0
    if dev_idx not in _HC_PREALLOC_DEVS and not torch.cuda.is_current_stream_capturing():
        persistent_hc_moe_prealloc(
            hc_x_c,
            max_m=MAX_PERSISTENT_HC_M_CAP,
            max_h=hidden,
            max_i=int(w2.shape[2]) * 2,
            max_e=int(w13.shape[0]),
            max_topk=int(top_k),
        )

    if hc_y is not None:
        combined_x = (
            hc_x_out.contiguous()
            if (hc_x_out is not None and hc_x_out.is_contiguous())
            else torch.empty_like(hc_x_c)
        )
    else:
        combined_x = hc_x_c

    gate_out_t = None
    if hc_inject_bf16 is not None:
        gate_out_t = (
            hc_gate_out.contiguous()
            if (hc_gate_out is not None and hc_gate_out.is_contiguous())
            else torch.empty((m, 4), dtype=torch.float32, device=hc_x_c.device)
        )

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    if use_csf:
        fn = getattr(ext, fn_name)
        moe_out = fn(
            hc_x_c,
            hc_y.contiguous() if hc_y is not None else None,
            hc_gate_in.contiguous() if hc_gate_in is not None else None,
            combined_x if hc_y is not None else None,
            hc_norm_w.contiguous(),
            hc_down_fp8.view(torch.uint8).contiguous(),
            hc_s_down.contiguous(),
            hc_up_fp8.view(torch.uint8).contiguous(),
            hc_s_up.contiguous(),
            hc_inject_bf16.contiguous() if hc_inject_bf16 is not None else None,
            gate_out_t,
            float(hc_eps),
            gate_w.contiguous(),
            correction_bias.contiguous() if correction_bias is not None else None,
            w13.contiguous(),
            w13_sf_payload.contiguous(),
            w13_sf_offsets.contiguous(),
            g1_alpha.contiguous(),
            a1_gscale.contiguous(),
            w2.contiguous(),
            w2_sf_payload.contiguous(),
            w2_sf_offsets.contiguous(),
            g2_alpha.contiguous(),
            a2_gscale.contiguous(),
            shared_gate_up_w.contiguous(),
            shared_gate_up_scale.reshape(-1).contiguous() if shared_gate_up_scale is not None else None,
            shared_down_w.contiguous(),
            shared_down_scale.reshape(-1).contiguous() if shared_down_scale is not None else None,
            shared_gate_w.contiguous() if shared_gate_w is not None else None,
            out,
            int(top_k),
            _SCORE_FUNC_MAP[score_func],
            bool(renormalize),
            float(routed_scaling_factor),
            use_pdl,
        )
    else:
        moe_out = ext.qf_persistent_hc_moe_with_shared_boundary(
            hc_x_c,
            hc_y.contiguous() if hc_y is not None else None,
            hc_gate_in.contiguous() if hc_gate_in is not None else None,
            combined_x if hc_y is not None else None,
            hc_norm_w.contiguous(),
            hc_down_fp8.view(torch.uint8).contiguous(),
            hc_s_down.contiguous(),
            hc_up_fp8.view(torch.uint8).contiguous(),
            hc_s_up.contiguous(),
            hc_inject_bf16.contiguous() if hc_inject_bf16 is not None else None,
            gate_out_t,
            float(hc_eps),
            gate_w.contiguous(),
            correction_bias.contiguous() if correction_bias is not None else None,
            w13.contiguous(),
            w13_sf.view(torch.uint8).contiguous(),
            g1_alpha.contiguous(),
            a1_gscale.contiguous(),
            w2.contiguous(),
            w2_sf.view(torch.uint8).contiguous(),
            g2_alpha.contiguous(),
            a2_gscale.contiguous(),
            shared_gate_up_w.contiguous(),
            shared_gate_up_scale.reshape(-1).contiguous() if shared_gate_up_scale is not None else None,
            shared_down_w.contiguous(),
            shared_down_scale.reshape(-1).contiguous() if shared_down_scale is not None else None,
            shared_gate_w.contiguous() if shared_gate_w is not None else None,
            out,
            int(top_k),
            _SCORE_FUNC_MAP[score_func],
            bool(renormalize),
            float(routed_scaling_factor),
            use_pdl,
        )
    return moe_out, combined_x, gate_out_t


def try_persistent_hc_moe_with_shared_boundary(
    *,
    mlp_hc,
    mlp_block,
    hidden_states: torch.Tensor,
    pending_combine=None,
) -> Optional[tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
    """High-level SGLang helper fusing Phase -1 ``HC_boundary_2`` + Persistent NVFP4 MoE + Shared.

    Returns ``(moe_out [M, H], combined_x [M, 4*H], gate_out [M, 4] or None)`` or ``None`` to
    fall back cleanly to the separate boundary + MoE path.
    """
    if (
        not persistent_hc_boundary_fuse_enabled()
        or torch.compiler.is_compiling()
        or mlp_hc is None
        or mlp_block is None
        or getattr(mlp_block, "shared_expert", None) is None
        or getattr(mlp_block, "enable_shared_expert_fusion", False)
        or getattr(mlp_block, "is_nextn", False)
        or not hidden_states.is_cuda
        or hidden_states.ndim != 2
        or hidden_states.dtype != torch.bfloat16
    ):
        return None

    m = int(hidden_states.shape[0])
    boundary_cap = persistent_hc_boundary_fuse_max_m()
    if m < 1 or m > min(persistent_hc_moe_max_m(), boundary_cap):
        return None

    if not getattr(getattr(mlp_hc, "config", None), "hc_per_branch_norm", False):
        return None
    hc_count = int(getattr(mlp_hc, "hc_count", 0))
    hidden = int(getattr(mlp_hc, "hidden_size", 0))
    if hc_count != 4 or int(hidden_states.shape[1]) != 4 * hidden:
        return None

    # Extract HC_boundary_2 FP8 mix weights and optional pending combine / inject tensors.
    w_down = getattr(getattr(mlp_hc, "input_mix_weight_down", None), "weight", None)
    w_up = getattr(getattr(mlp_hc, "input_mix_weight_up", None), "weight", None)
    norm_mod = getattr(mlp_hc, "hc_norm", None)
    norm_w = getattr(norm_mod, "weight", None)
    eps = getattr(norm_mod, "variance_epsilon", None)
    if (
        w_down is None
        or w_up is None
        or norm_w is None
        or eps is None
        or w_down.dtype != torch.float8_e4m3fn
        or w_up.dtype != torch.float8_e4m3fn
    ):
        return None

    try:
        from quasar.kernels.sm120_online_fp8 import rowwise_scale_of
        from quasar.runtime import moe as rt_moe
    except ImportError:
        return None

    s_down = rowwise_scale_of(w_down)
    s_up = rowwise_scale_of(w_up)
    if s_down is None or s_up is None:
        return None

    hc_x = hidden_states
    hc_y = None
    hc_gate_in = None
    hc_x_out = None
    if pending_combine is not None:
        if getattr(pending_combine, "aux_mean_out", None) is not None:
            return None
        hc_x = getattr(pending_combine, "residual", None)
        hc_y = getattr(pending_combine, "block_output", None)
        gate_obj = getattr(pending_combine, "gate", None)
        hc_gate_in = getattr(gate_obj, "parts", None)
        if hc_gate_in is None:
            hc_gate_in = getattr(gate_obj, "dots", None)
        if hc_x is None or hc_y is None or hc_gate_in is None:
            return None
        hc_x_out = hidden_states

    hc_inject_bf16 = None
    inj_mod = getattr(mlp_hc, "block_inject_weight", None)
    if inj_mod is not None:
        iw = getattr(inj_mod, "weight", None)
        if (
            isinstance(iw, torch.Tensor)
            and iw.dtype == torch.bfloat16
            and iw.is_contiguous()
            and tuple(iw.shape) == (4, 4 * hidden)
        ):
            hc_inject_bf16 = iw

    # Extract MoE + Shared Expert tensors via Quasar runtime/moe helpers.
    experts = getattr(mlp_block, "experts", None)
    shared_expert = getattr(mlp_block, "shared_expert", None)
    shared_gate = getattr(mlp_block, "shared_expert_gate", None)
    gate_mod = getattr(mlp_block, "gate", None)
    gate_w = getattr(gate_mod, "weight", None)
    topk_mod = getattr(mlp_block, "topk", None)
    topk_cfg = getattr(topk_mod, "topk_config", None)
    if (
        experts is None
        or gate_mod is None
        or gate_w is None
        or topk_cfg is None
        or type(gate_w.data) is not torch.Tensor
        or getattr(gate_mod, "bias", None) is not None
        or hasattr(gate_mod, "apply_lora")
        or hasattr(experts, "apply_lora")
    ):
        return None
    gate_qm = getattr(gate_mod, "quant_method", None)
    if gate_qm is not None and type(gate_qm).__name__ != "UnquantizedLinearMethod":
        return None
    score_func = getattr(topk_cfg, "scoring_func", None)
    if not (
        (score_func == "softmax" and getattr(topk_cfg, "correction_bias", None) is None)
        or score_func == "sigmoid"
    ):
        return None
    out_fmt = getattr(topk_cfg, "output_format", None)
    if out_fmt is not None and getattr(out_fmt, "name", None) != "STANDARD":
        return None
    if (
        getattr(topk_cfg, "use_grouped_topk", False)
        or getattr(topk_cfg, "custom_routing_function", None) is not None
        or getattr(topk_cfg, "num_shared_topk_slots", 0) != 0
        or getattr(topk_mod, "enable_waterfill", False)
    ):
        return None
    if hasattr(topk_mod, "routing_inputs"):
        num_token_non_padded, dispatch_info = topk_mod.routing_inputs()
        if num_token_non_padded is not None or dispatch_info is not None:
            return None
    try:
        from sglang.srt.layers.moe.topk import (
            can_postprocess_precomputed_topk,
            is_expert_remapping_enabled,
        )
        from sglang.srt.layers.moe.ep_moe.token_dispatcher import (
            get_global_expert_distribution_recorder,
        )
        from sglang.srt.model_executor.forward_context import (
            get_forward_context,
            has_forward_context,
        )
        from sglang.srt.state_capturer.routed_experts import (
            get_global_experts_capturer,
        )

        if (
            not can_postprocess_precomputed_topk(topk_cfg)
            or is_expert_remapping_enabled()
            or (
                getattr(topk_cfg, "allow_routed_experts_capture", False)
                and get_global_experts_capturer() is not None
            )
            or getattr(get_global_expert_distribution_recorder(), "recording", False)
        ):
            return None
        if has_forward_context():
            get_dp_rows = get_forward_context().moe_dp_real_rows
            if get_dp_rows is not None and get_dp_rows() is not None:
                return None
    except ImportError:
        pass
    if getattr(shared_expert, "_enable_silu_fp4_quant_fusion", False):
        return None
    act_fn = getattr(shared_expert, "act_fn", None)
    if act_fn is None or type(act_fn).__name__ != "SiluAndMul":
        return None
    gu_proj = getattr(shared_expert, "gate_up_proj", None)
    dn_proj = getattr(shared_expert, "down_proj", None)
    if gu_proj is None or dn_proj is None:
        return None

    csf_w13 = csf_w2 = None
    csf_mode = None
    ext_tensors = rt_moe._extract_nvfp4_experts_tensors(experts, hc_x.device)
    if ext_tensors is not None:
        w13, w13_sf, g1_alpha, a1_gscale, w2, w2_sf, g2_alpha, a2_gscale = ext_tensors
    else:
        csf_tensors = rt_moe._extract_nvfp4_experts_csf_tensors(experts, hc_x.device)
        if csf_tensors is None:
            return None
        w13, csf_w13, g1_alpha, a1_gscale, w2, csf_w2, g2_alpha, a2_gscale, csf_mode = csf_tensors
        if csf_mode != "fw4" and not _env_flag("QUASAR_PERSISTENT_HC_MOE_INLINE_CSF_V1", "0"):
            return None
        w13_sf = w2_sf = None

    e = int(w13.shape[0])
    inter = int(w2.shape[2]) * 2
    top_k = int(topk_cfg.top_k)
    if (hidden, inter, e, top_k) not in _HC_SUPPORTED_SHAPES:
        return None

    min_m, shape_max_m = rt_moe.resolve_persistent_hc_moe_with_shared_m_range(
        hidden, inter, e, top_k
    )
    eff_max_m = min(shape_max_m, boundary_cap)
    if eff_max_m < min_m or m < min_m or m > eff_max_m:
        return None

    if not rt_moe.persistent_hc_moe_is_preallocated(hc_x.device):
        if not rt_moe.maybe_prealloc_persistent_hc_moe(
            hc_x, H=hidden, I=inter, E=e, topk=top_k
        ):
            return None

    gu_res = rt_moe._extract_shared_linear_weight(gu_proj, 2 * inter, hidden, hc_x.device)
    dn_res = rt_moe._extract_shared_linear_weight(dn_proj, hidden, inter, hc_x.device)
    if gu_res is None or dn_res is None:
        return None
    sh_gu_w, sh_gu_s = gu_res
    sh_dn_w, sh_dn_s = dn_res
    if (sh_gu_s is not None) != (sh_dn_s is not None):
        return None

    sgw = None
    if shared_gate is not None:
        sg_qm = getattr(shared_gate, "quant_method", None)
        sgw_raw = getattr(shared_gate, "weight", None)
        if (
            getattr(shared_gate, "bias", None) is not None
            or hasattr(shared_gate, "apply_lora")
            or (sg_qm is not None and type(sg_qm).__name__ != "UnquantizedLinearMethod")
            or not isinstance(sgw_raw, torch.Tensor)
            or type(sgw_raw.data) is not torch.Tensor
            or sgw_raw.dtype != torch.bfloat16
            or sgw_raw.numel() != hidden
            or not sgw_raw.is_contiguous()
        ):
            return None
        sgw = sgw_raw.reshape(hidden)

    experts_cfg = getattr(experts, "moe_runner_config", None)
    if topk_cfg.apply_routed_scaling_factor_on_output and topk_cfg.routed_scaling_factor is not None:
        eff_scale = float(topk_cfg.routed_scaling_factor)
    elif experts_cfg is not None and getattr(experts_cfg, "routed_scaling_factor", None) is not None:
        eff_scale = float(experts_cfg.routed_scaling_factor)
    elif topk_cfg.routed_scaling_factor is not None and float(topk_cfg.routed_scaling_factor) != 1.0:
        return None
    else:
        eff_scale = 1.0

    if csf_w13 is not None and csf_mode == "fw4":
        w13_sf_p = csf_w13.slots
        w13_sf_o = csf_w13.overflow_raw
        w2_sf_p = csf_w2.slots
        w2_sf_o = csf_w2.overflow_raw
    else:
        w13_sf_p = csf_w13.payload if csf_w13 is not None else None
        w13_sf_o = csf_w13.group_offsets if csf_w13 is not None else None
        w2_sf_p = csf_w2.payload if csf_w2 is not None else None
        w2_sf_o = csf_w2.group_offsets if csf_w2 is not None else None

    if not can_use_persistent_hc_moe_with_shared_boundary(
        hc_x,
        norm_w,
        w_down,
        s_down,
        w_up,
        s_up,
        gate_w,
        w13,
        w2,
        sh_gu_w,
        sh_dn_w,
        top_k,
        w13_sf=w13_sf,
        w2_sf=w2_sf,
        w13_sf_payload=w13_sf_p,
        w13_sf_offsets=w13_sf_o,
        w2_sf_payload=w2_sf_p,
        w2_sf_offsets=w2_sf_o,
        csf_mode=csf_mode,
        shared_gate_up_scale=sh_gu_s,
        shared_down_scale=sh_dn_s,
        shared_gate_w=sgw,
        hc_y=hc_y,
        hc_gate_in=hc_gate_in,
        hc_inject_bf16=hc_inject_bf16,
        score_func=topk_cfg.scoring_func,
        max_m=eff_max_m,
    ):
        return None

    return persistent_hc_moe_with_shared_boundary_sm120(
        hc_x,
        norm_w,
        w_down,
        s_down,
        w_up,
        s_up,
        float(eps),
        gate_w,
        w13,
        g1_alpha,
        a1_gscale,
        w2,
        g2_alpha,
        a2_gscale,
        sh_gu_w,
        sh_dn_w,
        top_k=top_k,
        hc_y=hc_y,
        hc_gate_in=hc_gate_in,
        hc_x_out=hc_x_out,
        hc_inject_bf16=hc_inject_bf16,
        w13_sf=w13_sf,
        w2_sf=w2_sf,
        w13_sf_payload=w13_sf_p,
        w13_sf_offsets=w13_sf_o,
        w2_sf_payload=w2_sf_p,
        w2_sf_offsets=w2_sf_o,
        csf_mode=csf_mode,
        correction_bias=topk_cfg.correction_bias,
        shared_gate_up_scale=sh_gu_s,
        shared_down_scale=sh_dn_s,
        shared_gate_w=sgw,
        score_func=topk_cfg.scoring_func,
        renormalize=bool(topk_cfg.renormalize),
        routed_scaling_factor=eff_scale,
    )


# ============================================================================
# Standalone Verification, CUDA-Graph Replay Stability & Cold-L2 Benchmark
# ============================================================================
def _swizzle_sf_128x4(sf_rowmajor: torch.Tensor) -> torch.Tensor:
    e, n, sf_k = sf_rowmajor.shape
    sf_n = ((n + 127) // 128) * 128
    sf_k_div4 = sf_k // 4
    padded = torch.zeros((e, sf_n, sf_k), dtype=torch.uint8, device=sf_rowmajor.device)
    padded[:, :n, :] = sf_rowmajor.view(torch.uint8)
    t = padded.view(e, sf_n // 128, 4, 32, sf_k_div4, 4)
    return t.permute(0, 1, 4, 3, 2, 5).contiguous().view(e, sf_n, sf_k)


def _make_synthetic_nvfp4_bundle(
    *, num_experts: int, hidden: int, inter: int, device: torch.device, seed: int = 42
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    w13 = torch.randint(0, 256, (num_experts, 2 * inter, hidden // 2), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8, device=device, generator=gen)
    w13_sf_rm = (
        torch.empty((num_experts, 2 * inter, hidden // 16), dtype=torch.float32, device=device)
        .uniform_(0.125, 0.75, generator=gen)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    w2_sf_rm = (
        torch.empty((num_experts, hidden, inter // 16), dtype=torch.float32, device=device)
        .uniform_(0.125, 0.75, generator=gen)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    w13_sf = _swizzle_sf_128x4(w13_sf_rm)
    w2_sf = _swizzle_sf_128x4(w2_sf_rm)
    w13_gs = torch.full((num_experts,), 16.0, dtype=torch.float32, device=device)
    w2_gs = torch.full((num_experts,), 16.0, dtype=torch.float32, device=device)
    a1_gs = torch.tensor([4.0], dtype=torch.float32, device=device)
    a2_gs = torch.tensor([4.0], dtype=torch.float32, device=device)

    # Shared expert weights (both BF16 and Rowwise-FP8)
    sh_gu_bf16 = (torch.randn((2 * inter, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
    sh_dn_bf16 = (torch.randn((hidden, inter), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
    sh_gu_fp8 = (torch.randn((2 * inter, hidden), dtype=torch.float32, device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn).contiguous()
    sh_gu_scale = torch.empty((2 * inter,), dtype=torch.float32, device=device).uniform_(0.02, 0.08, generator=gen).contiguous()
    sh_dn_fp8 = (torch.randn((hidden, inter), dtype=torch.float32, device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn).contiguous()
    sh_dn_scale = torch.empty((hidden,), dtype=torch.float32, device=device).uniform_(0.02, 0.08, generator=gen).contiguous()

    return {
        "gate_w": (torch.randn((num_experts, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous(),
        "w13": w13,
        "w13_sf": w13_sf,
        "g1_alpha": 1.0 / (a1_gs.expand(num_experts) * w13_gs),
        "a1_gscale": a1_gs,
        "w2": w2,
        "w2_sf": w2_sf,
        "g2_alpha": 1.0 / (a2_gs.expand(num_experts) * w2_gs),
        "a2_gscale": a2_gs,
        "shared_gate_w": (torch.randn((hidden,), dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous(),
        "sh_gu_bf16": sh_gu_bf16,
        "sh_dn_bf16": sh_dn_bf16,
        "sh_gu_fp8": sh_gu_fp8,
        "sh_gu_scale": sh_gu_scale,
        "sh_dn_fp8": sh_dn_fp8,
        "sh_dn_scale": sh_dn_scale,
    }


def _make_synthetic_shortcut_bundle(
    *,
    device: torch.device,
    seed: int = 101,
    mxfp8_latent: bool = False,
    mxfp8_shared: Optional[bool] = None,
    shared_inter: int = 4096,
) -> dict[str, Optional[torch.Tensor]]:
    if mxfp8_shared is None:
        mxfp8_shared = mxfp8_latent
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    gate_w = (torch.randn((SHORTCUT_EXPERTS, SHORTCUT_MODEL_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous()
    bias = (torch.randn((SHORTCUT_EXPERTS,), dtype=torch.float32, device=device, generator=gen) * 0.02).contiguous()
    w1 = torch.randint(-2**31, 2**31 - 1, (SHORTCUT_EXPERTS, SHORTCUT_LATENT_H // 16, SHORTCUT_INTER * 2), dtype=torch.int32, device=device, generator=gen)
    w2 = torch.randint(-2**31, 2**31 - 1, (SHORTCUT_EXPERTS, SHORTCUT_INTER // 16, SHORTCUT_LATENT_H * 2), dtype=torch.int32, device=device, generator=gen)
    w1_scale = torch.randint(120, 127, (SHORTCUT_EXPERTS, SHORTCUT_LATENT_H // 32, SHORTCUT_INTER), dtype=torch.uint8, device=device, generator=gen)
    w2_scale = torch.randint(120, 127, (SHORTCUT_EXPERTS, SHORTCUT_INTER // 32, SHORTCUT_LATENT_H), dtype=torch.uint8, device=device, generator=gen)
    fc2_norm_w = (torch.ones((SHORTCUT_LATENT_H,), dtype=torch.bfloat16, device=device) + 0.05 * torch.randn((SHORTCUT_LATENT_H,), dtype=torch.bfloat16, device=device, generator=gen)).contiguous()

    if mxfp8_latent:
        fc1_w = (torch.randn((SHORTCUT_LATENT_H, SHORTCUT_MODEL_H), dtype=torch.float32, device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn).contiguous()
        fc1_s = torch.randint(120, 125, (SHORTCUT_LATENT_H, SHORTCUT_MODEL_H // 32), dtype=torch.uint8, device=device, generator=gen)
        fc2_w = (torch.randn((SHORTCUT_MODEL_H, SHORTCUT_LATENT_H), dtype=torch.float32, device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn).contiguous()
        fc2_s = torch.randint(120, 125, (SHORTCUT_MODEL_H, SHORTCUT_LATENT_H // 32), dtype=torch.uint8, device=device, generator=gen)
    else:
        fc1_w = (torch.randn((SHORTCUT_LATENT_H, SHORTCUT_MODEL_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
        fc1_s = None
        fc2_w = (torch.randn((SHORTCUT_MODEL_H, SHORTCUT_LATENT_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
        fc2_s = None

    if mxfp8_shared:
        sh_up_w = (torch.randn((shared_inter, SHORTCUT_MODEL_H), dtype=torch.float32, device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn).contiguous()
        sh_up_s = torch.randint(120, 125, (shared_inter, SHORTCUT_MODEL_H // 32), dtype=torch.uint8, device=device, generator=gen)
        sh_dn_w = (torch.randn((SHORTCUT_MODEL_H, shared_inter), dtype=torch.float32, device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn).contiguous()
        sh_dn_s = torch.randint(120, 125, (SHORTCUT_MODEL_H, shared_inter // 32), dtype=torch.uint8, device=device, generator=gen)
    else:
        sh_up_w = (torch.randn((shared_inter, SHORTCUT_MODEL_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
        sh_up_s = None
        sh_dn_w = (torch.randn((SHORTCUT_MODEL_H, shared_inter), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
        sh_dn_s = None

    return {
        "gate_w": gate_w,
        "bias": bias,
        "fc1_w": fc1_w,
        "fc1_s": fc1_s,
        "w1": w1,
        "w1_scale": w1_scale,
        "w2": w2,
        "w2_scale": w2_scale,
        "fc2_norm_w": fc2_norm_w,
        "fc2_w": fc2_w,
        "fc2_s": fc2_s,
        "sh_up_w": sh_up_w,
        "sh_up_s": sh_up_s,
        "sh_dn_w": sh_dn_w,
        "sh_dn_s": sh_dn_s,
    }


def _check_cuda_graph_replays(fn, out_buf: torch.Tensor, *, replays: int = 5) -> tuple[bool, int]:
    """Capture fn() writing into out_buf and verify bit-exact stability across `replays` replays."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    ref = None
    passed = 0
    for _ in range(replays):
        out_buf.zero_()
        g.replay()
        torch.cuda.synchronize()
        snap = out_buf.clone()
        if ref is None:
            ref = snap
            passed += 1
        elif torch.equal(ref, snap):
            passed += 1
    return (passed == replays), passed


def _measure_cold_l2_us(
    fn,
    *,
    l2_flush_buf: torch.Tensor,
    warmup: int = 10,
    iters: int = 50,
) -> tuple[float, float, float]:
    for _ in range(warmup):
        l2_flush_buf.zero_()
        fn()
    torch.cuda.synchronize()

    times_us: list[float] = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        l2_flush_buf.zero_()
        start_ev.record()
        fn()
        end_ev.record()
        torch.cuda.synchronize()
        times_us.append(start_ev.elapsed_time(end_ev) * 1000.0)
    times_us.sort()
    n = len(times_us)
    return (
        statistics.median(times_us),
        times_us[max(0, int(0.1 * n))],
        times_us[min(n - 1, int(0.9 * n))],
    )


def verify_and_benchmark(
    *,
    m_values: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 96, 128),
    warmup: int = 10,
    iters: int = 50,
    graph_replays: int = 5,
    suite: str = "all",
) -> dict[str, list[dict[str, float | int | str | bool]]]:
    """Verify numerical accuracy, 5/5 CUDA-Graph replay stability, and Cold-L2 speedup.

    Tests BOTH base MoE and MoE+FusedSharedExpert across M=1..16 (Shortcut) and M=1..128 (HC).
    """
    device = torch.device("cuda")
    ext = _get_ext()
    if ext is None:
        raise RuntimeError("qfuse_ext is not compiled in this environment")

    l2_flush = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=device)  # 256 MiB
    all_results: dict[str, list[dict[str, float | int | str | bool]]] = {
        "shortcut": [],
        "shortcut_shared": [],
        "hc_moe": [],
        "hc_moe_shared": [],
    }

    run_base = suite in ("all", "base", "shortcut", "hc")
    run_shared = suite in ("all", "shared", "shortcut", "hc")
    run_shortcut = suite in ("all", "base", "shared", "shortcut")
    run_hc = suite in ("all", "base", "shared", "hc")

    # ------------------------------------------------------------------
    # A. NemoChonk-Nano-95B Persistent Shortcut MoE (Base + Fused Shared)
    # ------------------------------------------------------------------
    if run_shortcut and hasattr(ext, "qf_persistent_shortcut_moe"):
        for latent_mode, is_mxfp8 in (("BF16-latent", False), ("MXFP8-latent", True)):
            b = _make_synthetic_shortcut_bundle(
                device=device, seed=101, mxfp8_latent=is_mxfp8, shared_inter=4096
            )
            persistent_shortcut_moe_prealloc(b["gate_w"])
            if hasattr(ext, "mxfp4_moe_relu2_prealloc"):
                ext.mxfp4_moe_relu2_prealloc(b["gate_w"], 16, SHORTCUT_LATENT_H, SHORTCUT_INTER, SHORTCUT_TOPK)
            if hasattr(ext, "mxfp8_w8a16_prealloc"):
                ext.mxfp8_w8a16_prealloc(b["gate_w"], 16, max(SHORTCUT_MODEL_H, 4096), 4)

            if run_base:
                print(f"\n=== NemoChonk-Nano-95B Persistent Shortcut MoE ({latent_mode}) ===")
                for m in m_values:
                    if m > MAX_PERSISTENT_M:
                        continue
                    gen = torch.Generator(device=device)
                    gen.manual_seed(500 + m)
                    x = (torch.randn((m, SHORTCUT_MODEL_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
                    res = (torch.randn((m, SHORTCUT_MODEL_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.1).contiguous()
                    out_p = torch.empty_like(x)

                    def _run_persistent():
                        persistent_shortcut_moe_sm120(
                            x,
                            b["gate_w"],
                            b["fc1_w"],
                            b["w1"],
                            b["w1_scale"],
                            b["w2"],
                            b["w2_scale"],
                            b["fc2_w"],
                            correction_bias=b["bias"],
                            fc1_latent_scale=b["fc1_s"],
                            fc2_norm_w=b["fc2_norm_w"],
                            fc2_latent_scale=b["fc2_s"],
                            residual=res,
                            out=out_p,
                            clamp_limit=16.0,
                            fc2_norm_eps=1e-6,
                            renormalize=True,
                            bias_on_logits=False,
                            routed_scale=1.0,
                            pdl=True,
                        )

                    def _run_baseline() -> torch.Tensor:
                        logits = ext.qf_pdl_bf16_gemv(x, b["gate_w"], None, True, 0).float()
                        tw, tids = ext.route_mistral5_sm120(logits, b["bias"], 10, True, False, 1.0, True)
                        if is_mxfp8:
                            lat = ext.mxfp8_w8a16_gemv(x, b["fc1_w"], b["fc1_s"], None, None, True, 0, 0.0)
                        else:
                            lat = ext.qf_pdl_bf16_gemv(x, b["fc1_w"], None, True, 0)
                        y_norm = ext.mxfp4_moe_relu2_decode(
                            lat, tids, tw, b["w1"], b["w1_scale"], b["w2"], b["w2_scale"],
                            16.0, None, True, b["fc2_norm_w"], 1e-6, 0,
                        )
                        if is_mxfp8:
                            y_up = ext.mxfp8_w8a16_gemv(y_norm, b["fc2_w"], b["fc2_s"], None, None, True, 0, 0.0)
                        else:
                            y_up = ext.qf_pdl_bf16_gemv(y_norm, b["fc2_w"], None, True, 0)
                        return (y_up + res).to(torch.bfloat16)

                    _run_persistent()
                    torch.cuda.synchronize()
                    y_base = _run_baseline()
                    torch.cuda.synchronize()

                    cos = F.cosine_similarity(out_p.float().flatten(), y_base.float().flatten(), dim=0).item()
                    max_err = (out_p.float() - y_base.float()).abs().max().item()
                    cg_ok, cg_pass = _check_cuda_graph_replays(_run_persistent, out_p, replays=graph_replays)

                    p_us, p_p10, p_p90 = _measure_cold_l2_us(_run_persistent, l2_flush_buf=l2_flush, warmup=warmup, iters=iters)
                    b_us, _, _ = _measure_cold_l2_us(_run_baseline, l2_flush_buf=l2_flush, warmup=warmup, iters=iters)
                    speedup = b_us / max(p_us, 1e-6)

                    print(
                        f"  M={m:3d} | persistent={p_us:6.1f} us (p10={p_p10:5.1f}, p90={p_p90:5.1f}) "
                        f"| baseline={b_us:6.1f} us | speedup={speedup:5.2f}x "
                        f"| cos={cos:.6f} maxErr={max_err:.4e} | CUDAGraph={cg_pass}/{graph_replays}"
                    )
                    all_results["shortcut"].append(
                        {
                            "mode": latent_mode,
                            "M": m,
                            "persistent_us": p_us,
                            "baseline_us": b_us,
                            "speedup": speedup,
                            "cos": cos,
                            "max_err": max_err,
                            "graph_ok": cg_ok,
                        }
                    )

            if run_shared and hasattr(ext, "qf_persistent_shortcut_moe_with_shared"):
                shared_cases = (
                    [(4096, True, "S=4096/MXFP8-shared"), (4096, False, "S=4096/BF16-shared"), (3072, False, "S=3072/BF16-shared")]
                    if not is_mxfp8
                    else [(4096, True, "S=4096/MXFP8-shared"), (3072, True, "S=3072/MXFP8-shared")]
                )
                for shared_inter, sh_is_mxfp8, sh_label in shared_cases:
                    bs = _make_synthetic_shortcut_bundle(
                        device=device,
                        seed=101 + shared_inter + (1 if sh_is_mxfp8 else 0),
                        mxfp8_latent=is_mxfp8,
                        mxfp8_shared=sh_is_mxfp8,
                        shared_inter=shared_inter,
                    )
                    print(
                        f"\n=== NemoChonk-Nano-95B Persistent Shortcut MoE + Fused Shared "
                        f"({latent_mode}, {sh_label}) ==="
                    )
                    for m in m_values:
                        if m > MAX_PERSISTENT_M:
                            continue
                        gen = torch.Generator(device=device)
                        gen.manual_seed(600 + m)
                        x = (torch.randn((m, SHORTCUT_MODEL_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
                        sh_x = (torch.randn((m, SHORTCUT_MODEL_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
                        res = (torch.randn((m, SHORTCUT_MODEL_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.1).contiguous()
                        out_p = torch.empty_like(x)

                        def _run_persistent_sh():
                            persistent_shortcut_moe_with_shared_sm120(
                                x,
                                bs["gate_w"],
                                bs["fc1_w"],
                                bs["w1"],
                                bs["w1_scale"],
                                bs["w2"],
                                bs["w2_scale"],
                                bs["fc2_w"],
                                bs["sh_up_w"],
                                bs["sh_dn_w"],
                                correction_bias=bs["bias"],
                                fc1_latent_scale=bs["fc1_s"],
                                fc2_norm_w=bs["fc2_norm_w"],
                                fc2_latent_scale=bs["fc2_s"],
                                shared_x=sh_x,
                                shared_up_scale=bs["sh_up_s"],
                                shared_down_scale=bs["sh_dn_s"],
                                residual=res,
                                out=out_p,
                                clamp_limit=16.0,
                                shared_clamp_limit=16.0,
                                fc2_norm_eps=1e-6,
                                renormalize=True,
                                bias_on_logits=False,
                                routed_scale=1.0,
                                pdl=True,
                            )

                        def _run_baseline_sh() -> torch.Tensor:
                            logits = ext.qf_pdl_bf16_gemv(x, bs["gate_w"], None, True, 0).float()
                            tw, tids = ext.route_mistral5_sm120(logits, bs["bias"], 10, True, False, 1.0, True)
                            if is_mxfp8:
                                lat = ext.mxfp8_w8a16_gemv(x, bs["fc1_w"], bs["fc1_s"], None, None, True, 0, 0.0)
                            else:
                                lat = ext.qf_pdl_bf16_gemv(x, bs["fc1_w"], None, True, 0)
                            y_norm = ext.mxfp4_moe_relu2_decode(
                                lat, tids, tw, bs["w1"], bs["w1_scale"], bs["w2"], bs["w2_scale"],
                                16.0, None, True, bs["fc2_norm_w"], 1e-6, 0,
                            )
                            if is_mxfp8:
                                y_up = ext.mxfp8_w8a16_gemv(y_norm, bs["fc2_w"], bs["fc2_s"], None, None, True, 0, 0.0)
                            else:
                                y_up = ext.qf_pdl_bf16_gemv(y_norm, bs["fc2_w"], None, True, 0)
                            if sh_is_mxfp8:
                                sh_mid = ext.mxfp8_w8a16_gemv(sh_x, bs["sh_up_w"], bs["sh_up_s"], None, None, True, 0, 16.0)
                                sh_out = ext.mxfp8_w8a16_gemv(sh_mid, bs["sh_dn_w"], bs["sh_dn_s"], None, None, True, 0, 0.0)
                            else:
                                sh_raw = ext.qf_pdl_bf16_gemv(sh_x, bs["sh_up_w"], None, True, 0)
                                sh_mid = ext.clamped_relu2_sm120(sh_raw, 16.0, False, True)
                                sh_out = ext.qf_pdl_bf16_gemv(sh_mid, bs["sh_dn_w"], None, True, 0)
                            return (((y_up + sh_out).to(torch.bfloat16)) + res).to(torch.bfloat16)

                        _run_persistent_sh()
                        torch.cuda.synchronize()
                        y_base = _run_baseline_sh()
                        torch.cuda.synchronize()

                        cos = F.cosine_similarity(out_p.float().flatten(), y_base.float().flatten(), dim=0).item()
                        max_err = (out_p.float() - y_base.float()).abs().max().item()
                        cg_ok, cg_pass = _check_cuda_graph_replays(_run_persistent_sh, out_p, replays=graph_replays)

                        p_us, p_p10, p_p90 = _measure_cold_l2_us(_run_persistent_sh, l2_flush_buf=l2_flush, warmup=warmup, iters=iters)
                        b_us, _, _ = _measure_cold_l2_us(_run_baseline_sh, l2_flush_buf=l2_flush, warmup=warmup, iters=iters)
                        speedup = b_us / max(p_us, 1e-6)

                        print(
                            f"  M={m:3d} | persistent={p_us:6.1f} us (p10={p_p10:5.1f}, p90={p_p90:5.1f}) "
                            f"| baseline={b_us:6.1f} us | speedup={speedup:5.2f}x "
                            f"| cos={cos:.6f} maxErr={max_err:.4e} | CUDAGraph={cg_pass}/{graph_replays}"
                        )
                        all_results["shortcut_shared"].append(
                            {
                                "mode": f"{latent_mode}+{sh_label}",
                                "shared_inter": shared_inter,
                                "M": m,
                                "persistent_us": p_us,
                                "baseline_us": b_us,
                                "speedup": speedup,
                                "cos": cos,
                                "max_err": max_err,
                                "graph_ok": cg_ok,
                            }
                        )

    # ------------------------------------------------------------------
    # B. Qwen4-35B & Agent-Venus-125B Persistent HC NVFP4 MoE (Base + Fused Shared)
    # ------------------------------------------------------------------
    if run_hc and hasattr(ext, "qf_persistent_hc_moe"):
        hc_shapes = (
            ("Qwen4-35B", 2048, 512, 256, 8),
            ("Agent-Venus-125B", 2560, 640, 512, 10),
        )
        hc_max_m = min(MAX_PERSISTENT_HC_M_CAP, max(m_values, default=16))
        for name, hidden, inter, num_experts, top_k in hc_shapes:
            b = _make_synthetic_nvfp4_bundle(
                num_experts=num_experts, hidden=hidden, inter=inter, device=device, seed=2026
            )
            persistent_hc_moe_prealloc(b["w13"], max_m=hc_max_m, max_h=hidden, max_i=inter, max_e=num_experts, max_topk=top_k)
            if hasattr(ext, "qf_fused_router_topk_prealloc"):
                ext.qf_fused_router_topk_prealloc(b["gate_w"], min(hc_max_m, 32), num_experts, 4)
            if hasattr(ext, "nvfp4_moe_prealloc"):
                ext.nvfp4_moe_prealloc(b["w13"], min(hc_max_m, 64))
            if hasattr(ext, "qf_moe_nvfp4_transposed_prealloc"):
                ext.qf_moe_nvfp4_transposed_prealloc(b["w13"], min(hc_max_m, 32), hidden, inter, top_k, num_experts)

            if run_base:
                print(f"\n=== {name} Persistent HC NVFP4 MoE (H={hidden}, I={inter}, E={num_experts}, K={top_k}) ===")
                for m in m_values:
                    if m > MAX_PERSISTENT_HC_M_CAP:
                        continue
                    gen = torch.Generator(device=device)
                    gen.manual_seed(900 + m)
                    x = (torch.randn((m, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
                    shared_out = (torch.randn((m, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.1).contiguous()
                    out_p = torch.empty_like(x)

                    def _run_persistent():
                        persistent_hc_moe_sm120(
                            x,
                            b["gate_w"],
                            b["w13"],
                            b["w13_sf"],
                            b["g1_alpha"],
                            b["a1_gscale"],
                            b["w2"],
                            b["w2_sf"],
                            b["g2_alpha"],
                            b["a2_gscale"],
                            top_k=top_k,
                            shared_out=shared_out,
                            shared_gate_w=b["shared_gate_w"],
                            out=out_p,
                            score_func="softmax",
                            renormalize=True,
                            routed_scaling_factor=1.0,
                            pdl=True,
                        )

                    def _run_baseline() -> torch.Tensor:
                        if m <= 16:
                            tw, tids, _ = ext.qf_fused_router_topk(
                                x, b["gate_w"], None, top_k, 0, True, 1.0, True, 0
                            )
                            return ext.nvfp4_moe_decode(
                                x,
                                tids,
                                tw,
                                b["w13"],
                                b["w13_sf"],
                                b["g1_alpha"],
                                b["a1_gscale"],
                                b["w2"],
                                b["w2_sf"],
                                b["g2_alpha"],
                                b["a2_gscale"],
                                True,
                                shared_out,
                                b["shared_gate_w"],
                                0,
                            )
                        parts = []
                        for s0 in range(0, m, 16):
                            s1 = min(m, s0 + 16)
                            xs = x[s0:s1].contiguous()
                            shs = shared_out[s0:s1].contiguous()
                            tw, tids, _ = ext.qf_fused_router_topk(
                                xs, b["gate_w"], None, top_k, 0, True, 1.0, True, 0
                            )
                            parts.append(
                                ext.nvfp4_moe_decode(
                                    xs,
                                    tids,
                                    tw,
                                    b["w13"],
                                    b["w13_sf"],
                                    b["g1_alpha"],
                                    b["a1_gscale"],
                                    b["w2"],
                                    b["w2_sf"],
                                    b["g2_alpha"],
                                    b["a2_gscale"],
                                    True,
                                    shs,
                                    b["shared_gate_w"],
                                    0,
                                )
                            )
                        return torch.cat(parts, dim=0)

                    _run_persistent()
                    torch.cuda.synchronize()
                    y_base = _run_baseline()
                    torch.cuda.synchronize()

                    cos = F.cosine_similarity(out_p.float().flatten(), y_base.float().flatten(), dim=0).item()
                    max_err = (out_p.float() - y_base.float()).abs().max().item()
                    cg_ok, cg_pass = _check_cuda_graph_replays(_run_persistent, out_p, replays=graph_replays)

                    p_us, p_p10, p_p90 = _measure_cold_l2_us(_run_persistent, l2_flush_buf=l2_flush, warmup=warmup, iters=iters)
                    b_us, _, _ = _measure_cold_l2_us(_run_baseline, l2_flush_buf=l2_flush, warmup=warmup, iters=iters)
                    speedup = b_us / max(p_us, 1e-6)

                    print(
                        f"  M={m:3d} | persistent={p_us:6.1f} us (p10={p_p10:5.1f}, p90={p_p90:5.1f}) "
                        f"| baseline={b_us:6.1f} us | speedup={speedup:5.2f}x "
                        f"| cos={cos:.6f} maxErr={max_err:.4e} | CUDAGraph={cg_pass}/{graph_replays}"
                    )
                    all_results["hc_moe"].append(
                        {
                            "model": name,
                            "M": m,
                            "persistent_us": p_us,
                            "baseline_us": b_us,
                            "speedup": speedup,
                            "cos": cos,
                            "max_err": max_err,
                            "graph_ok": cg_ok,
                        }
                    )

            if run_shared and hasattr(ext, "qf_persistent_hc_moe_with_shared"):
                for sh_mode, is_fp8 in (("FP8-Shared", True), ("BF16-Shared", False)):
                    gu_w = b["sh_gu_fp8"] if is_fp8 else b["sh_gu_bf16"]
                    gu_s = b["sh_gu_scale"] if is_fp8 else None
                    dn_w = b["sh_dn_fp8"] if is_fp8 else b["sh_dn_bf16"]
                    dn_s = b["sh_dn_scale"] if is_fp8 else None
                    print(f"\n=== {name} Persistent HC NVFP4 MoE + Fused {sh_mode} (H={hidden}, I={inter}) ===")
                    for m in m_values:
                        if m > MAX_PERSISTENT_HC_M_CAP:
                            continue
                        gen = torch.Generator(device=device)
                        gen.manual_seed(1100 + m)
                        x = (torch.randn((m, hidden), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
                        out_p = torch.empty_like(x)

                        def _run_persistent_sh():
                            persistent_hc_moe_with_shared_sm120(
                                x,
                                b["gate_w"],
                                b["w13"],
                                b["w13_sf"],
                                b["g1_alpha"],
                                b["a1_gscale"],
                                b["w2"],
                                b["w2_sf"],
                                b["g2_alpha"],
                                b["a2_gscale"],
                                gu_w,
                                dn_w,
                                top_k=top_k,
                                shared_gate_up_scale=gu_s,
                                shared_down_scale=dn_s,
                                shared_gate_w=b["shared_gate_w"],
                                out=out_p,
                                score_func="softmax",
                                renormalize=True,
                                routed_scaling_factor=1.0,
                                pdl=True,
                            )

                        def _run_baseline_sh() -> torch.Tensor:
                            if is_fp8:
                                if m <= 16:
                                    gu = ext.qf_pdl_fp8_gemv(x, gu_w, gu_s, None, True, 0)
                                else:
                                    gu = (x.float() @ (gu_w.float() * gu_s.float().unsqueeze(-1)).t()).to(torch.bfloat16)
                            else:
                                if m <= 16:
                                    gu = ext.qf_pdl_bf16_gemv(x, gu_w, None, True, 0)
                                else:
                                    gu = F.linear(x, gu_w)
                            g_part, u_part = gu.split(inter, dim=-1)
                            sh_mid = (F.silu(g_part.float()) * u_part.float()).to(torch.bfloat16).contiguous()
                            if is_fp8:
                                if m <= 16:
                                    sh_out = ext.qf_pdl_fp8_gemv(sh_mid, dn_w, dn_s, None, True, 0)
                                else:
                                    sh_out = (sh_mid.float() @ (dn_w.float() * dn_s.float().unsqueeze(-1)).t()).to(torch.bfloat16)
                            else:
                                if m <= 16:
                                    sh_out = ext.qf_pdl_bf16_gemv(sh_mid, dn_w, None, True, 0)
                                else:
                                    sh_out = F.linear(sh_mid, dn_w)
                            if m <= 16:
                                tw, tids, _ = ext.qf_fused_router_topk(
                                    x, b["gate_w"], None, top_k, 0, True, 1.0, True, 0
                                )
                                return ext.nvfp4_moe_decode(
                                    x,
                                    tids,
                                    tw,
                                    b["w13"],
                                    b["w13_sf"],
                                    b["g1_alpha"],
                                    b["a1_gscale"],
                                    b["w2"],
                                    b["w2_sf"],
                                    b["g2_alpha"],
                                    b["a2_gscale"],
                                    True,
                                    sh_out,
                                    b["shared_gate_w"],
                                    0,
                                )
                            parts = []
                            for s0 in range(0, m, 16):
                                s1 = min(m, s0 + 16)
                                xs = x[s0:s1].contiguous()
                                shs = sh_out[s0:s1].contiguous()
                                tw, tids, _ = ext.qf_fused_router_topk(
                                    xs, b["gate_w"], None, top_k, 0, True, 1.0, True, 0
                                )
                                parts.append(
                                    ext.nvfp4_moe_decode(
                                        xs,
                                        tids,
                                        tw,
                                        b["w13"],
                                        b["w13_sf"],
                                        b["g1_alpha"],
                                        b["a1_gscale"],
                                        b["w2"],
                                        b["w2_sf"],
                                        b["g2_alpha"],
                                        b["a2_gscale"],
                                        True,
                                        shs,
                                        b["shared_gate_w"],
                                        0,
                                    )
                                )
                            return torch.cat(parts, dim=0)

                        _run_persistent_sh()
                        torch.cuda.synchronize()
                        y_base = _run_baseline_sh()
                        torch.cuda.synchronize()

                        cos = F.cosine_similarity(out_p.float().flatten(), y_base.float().flatten(), dim=0).item()
                        max_err = (out_p.float() - y_base.float()).abs().max().item()
                        cg_ok, cg_pass = _check_cuda_graph_replays(_run_persistent_sh, out_p, replays=graph_replays)

                        p_us, p_p10, p_p90 = _measure_cold_l2_us(_run_persistent_sh, l2_flush_buf=l2_flush, warmup=warmup, iters=iters)
                        b_us, _, _ = _measure_cold_l2_us(_run_baseline_sh, l2_flush_buf=l2_flush, warmup=warmup, iters=iters)
                        speedup = b_us / max(p_us, 1e-6)

                        print(
                            f"  M={m:3d} | persistent={p_us:6.1f} us (p10={p_p10:5.1f}, p90={p_p90:5.1f}) "
                            f"| baseline={b_us:6.1f} us | speedup={speedup:5.2f}x "
                            f"| cos={cos:.6f} maxErr={max_err:.4e} | CUDAGraph={cg_pass}/{graph_replays}"
                        )
                        all_results["hc_moe_shared"].append(
                            {
                                "model": f"{name}+{sh_mode}",
                                "M": m,
                                "persistent_us": p_us,
                                "baseline_us": b_us,
                                "speedup": speedup,
                                "cos": cos,
                                "max_err": max_err,
                                "graph_ok": cg_ok,
                            }
                        )

    return all_results


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify & Cold-L2 benchmark GB202 Persistent Decode Megakernels"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--replays", type=int, default=5)
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=("all", "base", "shared", "hc", "shortcut"),
    )
    parser.add_argument("--m", type=str, default="1,2,4,8,16,32,64,96,128")
    args = parser.parse_args()
    m_vals = tuple(int(x.strip()) for x in args.m.split(",") if x.strip())
    verify_and_benchmark(
        m_values=m_vals,
        warmup=args.warmup,
        iters=args.iters,
        graph_replays=args.replays,
        suite=args.suite,
    )


if __name__ == "__main__":
    _main()
