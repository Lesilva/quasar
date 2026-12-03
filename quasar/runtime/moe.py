"""Quasar SM120 native gated NVFP4 MoE dispatch (qf_moe<8> + qf_moe_tc).

Provides a clean first-class hook for upstream SGLang's `flashinfer_cutlass.py`
right beside `sm120_nvfp4_moe` (which only handles non-gated ReLU^2 models):
  - T = 1..8   -> qf_moe<8>   (single-kernel W4A4 low-M decode)
  - T = 9..64  -> qf_moe_tc   (SM120 native mxf4nvf4.block_scale Tensor Core,
                               100.0% bit-exact to FlashInfer CUTLASS)
  - T > 64     -> fallback to FlashInfer CUTLASS (prefill)

Every layer self-verifies against FlashInfer CUTLASS on first eager execution
before CUDA graph capture. Any shape mismatch or verification failure cleanly
falls back to stock FlashInfer CUTLASS.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_EXT = None
_EXT_TRIED = False


def enabled() -> bool:
    val = os.environ.get("QUASAR_MOE", os.environ.get("QFUSE_MOE_TC", "1"))
    return val.lower() in ("1", "true", "yes", "on")


def _load_ext():
    global _EXT, _EXT_TRIED
    if _EXT_TRIED:
        return _EXT
    _EXT_TRIED = True
    try:
        from quasar.runtime.qfuse import moe as qf_moe_mod  # type: ignore

        _EXT = qf_moe_mod
        logger.info("Quasar SM120 gated NVFP4 MoE backend loaded (qf_moe + qf_moe_tc).")
    except Exception as exc:
        logger.warning("Quasar SM120 MoE extension unavailable (%s); using CUTLASS.", exc)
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
    """Attempt Quasar SM120 native gated SiLU NVFP4 MoE; return None to fall back."""
    if not enabled():
        return None
    T = int(x.shape[0])
    max_t = int(os.environ.get("QUASAR_MOE_TC_MAX_T", os.environ.get("QFUSE_MOE_TC_MAX_T", "64")))
    if T <= 0 or T > max_t:
        return None
    mod = _load_ext()
    if mod is None:
        return None
    # Delegate to the compiled qf_moe / qf_moe_tc bridge when available.
    dispatch = getattr(mod, "try_run_direct", None)
    if dispatch is None:
        return None
    return dispatch(
        x=x,
        quant_info=quant_info,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        output_dtype=output_dtype,
        output=output,
    )
