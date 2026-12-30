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
  - ``QUASAR_PERSISTENT_SHORTCUT_MOE`` (default ``"1"``): toggle Shortcut persistent kernel.
  - ``QUASAR_PERSISTENT_HC_MOE`` (default ``"1"``): toggle Qwen4/Venus persistent kernel.
  - ``QUASAR_PERSISTENT_HC_MOE_WITH_SHARED`` (default ``"1"``): toggle fused Shared Expert variant.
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
SHORTCUT_MODEL_H = 3072
SHORTCUT_LATENT_H = 768
SHORTCUT_INTER = 4096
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
def persistent_shortcut_moe_enabled() -> bool:
    if not _env_flag("QUASAR_PERSISTENT_SHORTCUT_MOE", "1"):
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
    ):
        return False
    m = int(x.shape[0])
    if m < 1 or m > MAX_PERSISTENT_M:
        return False
    if (
        not gate_w.is_cuda
        or not gate_w.is_contiguous()
        or gate_w.dtype != torch.bfloat16
        or tuple(gate_w.shape) != (SHORTCUT_EXPERTS, SHORTCUT_MODEL_H)
    ):
        return False
    if fc1_latent_scale is not None:
        if (
            fc1_latent_w.dtype not in _FP8_DTYPES
            or fc1_latent_scale.dtype not in _UE8M0_DTYPES
            or tuple(fc1_latent_w.shape) != (SHORTCUT_LATENT_H, SHORTCUT_MODEL_H)
            or tuple(fc1_latent_scale.shape) != (SHORTCUT_LATENT_H, SHORTCUT_MODEL_H // 32)
        ):
            return False
    elif (
        fc1_latent_w.dtype != torch.bfloat16
        or tuple(fc1_latent_w.shape) != (SHORTCUT_LATENT_H, SHORTCUT_MODEL_H)
    ):
        return False
    if fc2_latent_scale is not None:
        if (
            fc2_latent_w.dtype not in _FP8_DTYPES
            or fc2_latent_scale.dtype not in _UE8M0_DTYPES
            or tuple(fc2_latent_w.shape) != (SHORTCUT_MODEL_H, SHORTCUT_LATENT_H)
            or tuple(fc2_latent_scale.shape) != (SHORTCUT_MODEL_H, SHORTCUT_LATENT_H // 32)
        ):
            return False
    elif (
        fc2_latent_w.dtype != torch.bfloat16
        or tuple(fc2_latent_w.shape) != (SHORTCUT_MODEL_H, SHORTCUT_LATENT_H)
    ):
        return False
    if (
        w1.dtype != torch.int32
        or w2.dtype != torch.int32
        or w1.shape[0] != SHORTCUT_EXPERTS
        or w2.shape[0] != SHORTCUT_EXPERTS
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
    if shared_x is not None and (
        not shared_x.is_cuda
        or not shared_x.is_contiguous()
        or shared_x.dtype != torch.bfloat16
        or tuple(shared_x.shape) != tuple(x.shape)
    ):
        return False
    for w, s in ((shared_up_w, shared_up_scale), (shared_down_w, shared_down_scale)):
        if s is not None:
            if (
                w.dtype not in _FP8_DTYPES
                or s.dtype not in _UE8M0_DTYPES
                or tuple(w.shape) != (SHORTCUT_MODEL_H, SHORTCUT_MODEL_H)
                or tuple(s.shape) != (SHORTCUT_MODEL_H, SHORTCUT_MODEL_H // 32)
            ):
                return False
        elif (
            w.dtype != torch.bfloat16
            or tuple(w.shape) != (SHORTCUT_MODEL_H, SHORTCUT_MODEL_H)
        ):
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
            "Quasar: GB202 Persistent Shortcut MoE active (M=%d, fc1_mxfp8=%s, fc2_mxfp8=%s, pdl=%s)",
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


def persistent_hc_moe_prealloc(
    like: torch.Tensor,
    *,
    max_m: int = MAX_PERSISTENT_M,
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
            min(int(max_m), MAX_PERSISTENT_M),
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
    if m < 1 or m > MAX_PERSISTENT_M:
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
) -> bool:
    if not persistent_hc_moe_with_shared_enabled():
        return False
    if not can_use_persistent_hc_moe(
        x, gate_w, w13, w13_sf, w2, w2_sf, top_k, score_func=score_func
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
            max_m=MAX_PERSISTENT_M,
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
    *, device: torch.device, seed: int = 101, mxfp8_latent: bool = False
) -> dict[str, Optional[torch.Tensor]]:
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
        sh_up_w = (torch.randn((SHORTCUT_MODEL_H, SHORTCUT_MODEL_H), dtype=torch.float32, device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn).contiguous()
        sh_up_s = torch.randint(120, 125, (SHORTCUT_MODEL_H, SHORTCUT_MODEL_H // 32), dtype=torch.uint8, device=device, generator=gen)
        sh_dn_w = (torch.randn((SHORTCUT_MODEL_H, SHORTCUT_MODEL_H), dtype=torch.float32, device=device, generator=gen) * 0.5).to(torch.float8_e4m3fn).contiguous()
        sh_dn_s = torch.randint(120, 125, (SHORTCUT_MODEL_H, SHORTCUT_MODEL_H // 32), dtype=torch.uint8, device=device, generator=gen)
    else:
        fc1_w = (torch.randn((SHORTCUT_LATENT_H, SHORTCUT_MODEL_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
        fc1_s = None
        fc2_w = (torch.randn((SHORTCUT_MODEL_H, SHORTCUT_LATENT_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
        fc2_s = None
        sh_up_w = (torch.randn((SHORTCUT_MODEL_H, SHORTCUT_MODEL_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
        sh_up_s = None
        sh_dn_w = (torch.randn((SHORTCUT_MODEL_H, SHORTCUT_MODEL_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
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
    m_values: tuple[int, ...] = (1, 2, 4, 8, 16),
    warmup: int = 10,
    iters: int = 50,
    graph_replays: int = 5,
    suite: str = "all",
) -> dict[str, list[dict[str, float | int | str | bool]]]:
    """Verify numerical accuracy, 5/5 CUDA-Graph replay stability, and Cold-L2 speedup.

    Tests BOTH base MoE and MoE+FusedSharedExpert across M=1, 2, 4, 8, 16.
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
            b = _make_synthetic_shortcut_bundle(device=device, seed=101, mxfp8_latent=is_mxfp8)
            persistent_shortcut_moe_prealloc(b["gate_w"])
            if hasattr(ext, "mxfp4_moe_relu2_prealloc"):
                ext.mxfp4_moe_relu2_prealloc(b["gate_w"], 16, SHORTCUT_LATENT_H, SHORTCUT_INTER, SHORTCUT_TOPK)
            if is_mxfp8 and hasattr(ext, "mxfp8_w8a16_prealloc"):
                ext.mxfp8_w8a16_prealloc(b["gate_w"], 16, SHORTCUT_MODEL_H, 4)

            if run_base:
                print(f"\n=== NemoChonk-Nano-95B Persistent Shortcut MoE ({latent_mode}) ===")
                for m in m_values:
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
                        f"  M={m:2d} | persistent={p_us:6.1f} us (p10={p_p10:5.1f}, p90={p_p90:5.1f}) "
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
                print(f"\n=== NemoChonk-Nano-95B Persistent Shortcut MoE + Fused Shared ({latent_mode}) ===")
                for m in m_values:
                    gen = torch.Generator(device=device)
                    gen.manual_seed(600 + m)
                    x = (torch.randn((m, SHORTCUT_MODEL_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
                    sh_x = (torch.randn((m, SHORTCUT_MODEL_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
                    res = (torch.randn((m, SHORTCUT_MODEL_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.1).contiguous()
                    out_p = torch.empty_like(x)

                    def _run_persistent_sh():
                        persistent_shortcut_moe_with_shared_sm120(
                            x,
                            b["gate_w"],
                            b["fc1_w"],
                            b["w1"],
                            b["w1_scale"],
                            b["w2"],
                            b["w2_scale"],
                            b["fc2_w"],
                            b["sh_up_w"],
                            b["sh_dn_w"],
                            correction_bias=b["bias"],
                            fc1_latent_scale=b["fc1_s"],
                            fc2_norm_w=b["fc2_norm_w"],
                            fc2_latent_scale=b["fc2_s"],
                            shared_x=sh_x,
                            shared_up_scale=b["sh_up_s"],
                            shared_down_scale=b["sh_dn_s"],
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
                            sh_mid = ext.mxfp8_w8a16_gemv(sh_x, b["sh_up_w"], b["sh_up_s"], None, None, True, 0, 16.0)
                            sh_out = ext.mxfp8_w8a16_gemv(sh_mid, b["sh_dn_w"], b["sh_dn_s"], None, None, True, 0, 0.0)
                        else:
                            y_up = ext.qf_pdl_bf16_gemv(y_norm, b["fc2_w"], None, True, 0)
                            sh_raw = ext.qf_pdl_bf16_gemv(sh_x, b["sh_up_w"], None, True, 0)
                            sh_mid = ext.clamped_relu2_sm120(sh_raw, 16.0, False, True)
                            sh_out = ext.qf_pdl_bf16_gemv(sh_mid, b["sh_dn_w"], None, True, 0)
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
                        f"  M={m:2d} | persistent={p_us:6.1f} us (p10={p_p10:5.1f}, p90={p_p90:5.1f}) "
                        f"| baseline={b_us:6.1f} us | speedup={speedup:5.2f}x "
                        f"| cos={cos:.6f} maxErr={max_err:.4e} | CUDAGraph={cg_pass}/{graph_replays}"
                    )
                    all_results["shortcut_shared"].append(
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

    # ------------------------------------------------------------------
    # B. Qwen4-35B & Agent-Venus-125B Persistent HC NVFP4 MoE (Base + Fused Shared)
    # ------------------------------------------------------------------
    if run_hc and hasattr(ext, "qf_persistent_hc_moe"):
        hc_shapes = (
            ("Qwen4-35B", 2048, 512, 256, 8),
            ("Agent-Venus-125B", 2560, 640, 512, 10),
        )
        for name, hidden, inter, num_experts, top_k in hc_shapes:
            b = _make_synthetic_nvfp4_bundle(
                num_experts=num_experts, hidden=hidden, inter=inter, device=device, seed=2026
            )
            persistent_hc_moe_prealloc(b["w13"], max_m=16, max_h=hidden, max_i=inter, max_e=num_experts, max_topk=top_k)
            if hasattr(ext, "qf_fused_router_topk_prealloc"):
                ext.qf_fused_router_topk_prealloc(b["gate_w"], 16, num_experts, 4)
            if hasattr(ext, "nvfp4_moe_prealloc"):
                ext.nvfp4_moe_prealloc(b["w13"], 16)
            if hasattr(ext, "qf_moe_nvfp4_transposed_prealloc"):
                ext.qf_moe_nvfp4_transposed_prealloc(b["w13"], 16, hidden, inter, top_k, num_experts)

            if run_base:
                print(f"\n=== {name} Persistent HC NVFP4 MoE (H={hidden}, I={inter}, E={num_experts}, K={top_k}) ===")
                for m in m_values:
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
                        f"  M={m:2d} | persistent={p_us:6.1f} us (p10={p_p10:5.1f}, p90={p_p90:5.1f}) "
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
                                gu = ext.qf_pdl_fp8_gemv(x, gu_w, gu_s, None, True, 0)
                            else:
                                gu = ext.qf_pdl_bf16_gemv(x, gu_w, None, True, 0)
                            g_part, u_part = gu.split(inter, dim=-1)
                            sh_mid = (F.silu(g_part.float()) * u_part.float()).to(torch.bfloat16).contiguous()
                            if is_fp8:
                                sh_out = ext.qf_pdl_fp8_gemv(sh_mid, dn_w, dn_s, None, True, 0)
                            else:
                                sh_out = ext.qf_pdl_bf16_gemv(sh_mid, dn_w, None, True, 0)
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
                            f"  M={m:2d} | persistent={p_us:6.1f} us (p10={p_p10:5.1f}, p90={p_p90:5.1f}) "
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
    parser.add_argument("--m", type=str, default="1,2,4,8,16")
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
