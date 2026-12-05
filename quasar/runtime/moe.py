"""Quasar SM120 native gated NVFP4 MoE dispatch (qf_moe<8> + qf_moe_tc).

First-class direct hook called from SGLang's `flashinfer_cutlass.py` right beside
upstream `sm120_nvfp4_moe` (which handles non-gated ReLU^2 models only):
  - T = 1..8   -> nvfp4_moe_decode    (qf_moe<8>: single-kernel W4A4 decode, fastest C1/C2)
  - T = 9..64  -> nvfp4_moe_tc_decode (qf_moe_tc: SM120 mxf4nvf4.block_scale Tensor Core,
                                       100.0% bit-exact to FlashInfer CUTLASS, fastest C3..C16)
  - T > 64     -> returns None (falls through to FlashInfer CUTLASS for prefill)
"""
from __future__ import annotations

import glob
import importlib.util
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_EXT = None
_EXT_TRIED = False
_PREALLOC_DONE = False
_SM12X_CACHE: dict[int, bool] = {}


def _is_sm12x(device: torch.device) -> bool:
    idx = device.index if device.index is not None else 0
    cached = _SM12X_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        maj, mn = torch.cuda.get_device_capability(device)
        ok = (maj == 12) and (mn in (0, 1))
    except Exception:
        ok = False
    _SM12X_CACHE[idx] = ok
    return ok


def enabled() -> bool:
    val = os.environ.get("QUASAR_MOE", os.environ.get("QFUSE_MOE_TC", "1"))
    return val.lower() in ("1", "true", "yes", "on")


def _load_ext():
    global _EXT, _EXT_TRIED
    if _EXT_TRIED:
        return _EXT
    _EXT_TRIED = True
    build_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "build"))
    candidates = sorted(glob.glob(os.path.join(build_dir, "qfuse_ext*.so")))
    if not candidates:
        logger.warning(
            "Quasar SM120 MoE extension not found under %s (run `quasar build-kernels`); using CUTLASS.",
            build_dir,
        )
        return None
    so_path = candidates[-1]
    try:
        spec = importlib.util.spec_from_file_location("qfuse_ext", so_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
        logger.info("Quasar SM120 gated NVFP4 MoE extension loaded from %s", so_path)
    except Exception as exc:
        logger.warning("Failed to load Quasar SM120 MoE extension %s: %s", so_path, exc)
        _EXT = None
    return _EXT


def try_quasar_gated_fp4_moe(
    *,
    x: torch.Tensor,
    quant_info,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output_dtype: torch.dtype,
    output: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Attempt Quasar SM12x native gated SiLU NVFP4 MoE; return None to fall back."""
    global _PREALLOC_DONE
    if (
        not enabled()
        or output is not None
        or torch.compiler.is_compiling()
        or not x.is_cuda
        or not _is_sm12x(x.device)
        or getattr(quant_info, "moe_tp_size", 1) != 1
        or getattr(quant_info, "moe_ep_size", 1) != 1
    ):
        return None
    if (
        x.dim() != 2
        or x.dtype != torch.bfloat16
        or output_dtype != torch.bfloat16
        or topk_ids.dim() != 2
        or quant_info.w13_weight.dtype != torch.uint8
        or quant_info.w2_weight.dtype != torch.uint8
        or not (1 <= quant_info.w13_weight.shape[0] <= 512)
        or (int(x.shape[1]), int(quant_info.w2_weight.shape[2]) * 2, int(topk_ids.shape[-1]))
        not in ((2560, 640, 10), (2048, 512, 8))
        or quant_info.quant_scales is None
        or len(quant_info.quant_scales) != 6
    ):
        return None

    T = int(x.shape[0])
    max_t = int(os.environ.get("QUASAR_MOE_MAX_T", os.environ.get("QFUSE_MOE_MAX_T", "8")))
    tc_min_t = int(os.environ.get("QUASAR_MOE_TC_MIN_T", os.environ.get("QFUSE_MOE_TC_MIN_T", "9")))
    tc_max_t = int(os.environ.get("QUASAR_MOE_TC_MAX_T", os.environ.get("QFUSE_MOE_TC_MAX_T", "64")))
    eff_max = max(max_t, tc_max_t)
    if T <= 0 or T > eff_max:
        return None

    ext = _load_ext()
    if ext is None:
        return None

    if not _PREALLOC_DONE:
        if not torch.cuda.is_current_stream_capturing():
            ext.nvfp4_moe_prealloc(x, max_t)
            ext.nvfp4_moe_tc_prealloc(x)
            _PREALLOC_DONE = True
        else:
            return None

    qs = quant_info.quant_scales
    x_c = x.contiguous()
    ids_i32 = topk_ids.to(torch.int32).contiguous()
    w_f32 = topk_weights.to(torch.float32).contiguous()

    if T <= max_t:
        return ext.nvfp4_moe_decode(
            x_c, ids_i32, w_f32,
            quant_info.w13_weight, qs[1], qs[2], qs[0],
            quant_info.w2_weight, qs[4], qs[5], qs[3],
        )
    if tc_min_t <= T <= tc_max_t:
        return ext.nvfp4_moe_tc_decode(
            x_c, ids_i32, w_f32,
            quant_info.w13_weight, qs[1].view(torch.uint8), qs[2], qs[0],
            quant_info.w2_weight, qs[4].view(torch.uint8), qs[5], qs[3],
        )
    return None
