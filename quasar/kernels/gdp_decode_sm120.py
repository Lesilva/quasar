# SPDX-License-Identifier: Apache-2.0
"""Quasar SM120/SM121 AOT CUDA Fused GDP Decode & Verify.

Replaces the 2-kernel Triton path (``prepare_gdp`` + ``gdp_decode_triton`` /
``gdp_verify_triton``) across all 32 GDP linear-attention layers of Mistral 5 /
NemoChonk-Nano-95B with a two-regime, zero-spill, CUDA-Graph-safe AOT CUDA
pipeline:
  1. Single-kernel SMEM-fused ``(H, B)`` CTA (all ``V=64`` decode batches and
     ``V=64`` verify ``B>=3``): fuses packed ``bf162`` width-4 causal conv1d +
     SiLU + warp-shuffle L2-norm(Q, K) + FP32 gates + vectorized ``uint4``
     dedup window stores into ~2.8-11.3 KiB SMEM (eliminating all global/L2
     q/k/v workspace traffic and a full kernel launch), then updates 8 V-rows
     per warp in FP32 registers (<=80 regs, 0 spills -> 3 CTAs/SM = 564
     concurrent CTAs on SM120, eliminating wave-tail stalls at B=16).
  2. 2-stage PDL 8-way prep + 1-warp/4-row state update (low-batch verify
     ``B<=2`` and generic ``V!=64``): saturates all 188 SMs at B=1..2 and
     overlaps HBM ``ssm_states`` reads with conv1d + L2-norm via SM120 PDL.

Environment controls:
  - ``QUASAR_GDP_DECODE_SM120`` (default ``"1"``): set ``"0"`` to fall back to Triton.
  - ``QUASAR_GDP_DECODE_PDL`` (default ``"1"``): enable SM120 PDL overlap (2-stage path).
  - ``QUASAR_GDP_DECODE_MAX_B`` (default ``"32"``): max batch size for decode fast path.
  - ``QUASAR_GDP_VERIFY_MAX_B`` (default ``"16"``): max batch size for verify fast path.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

_LOGGED_ACTIVE = False
_PREALLOC_DEVICES: set[int] = set()


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _default_pdl() -> bool:
    return _env_flag("QUASAR_GDP_DECODE_PDL", "1")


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
    if not _env_flag("QUASAR_GDP_DECODE_SM120", "1"):
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "gdp_decode_verify_sm120")


def prealloc(
    like: torch.Tensor,
    *,
    max_tokens: int = 128,
    num_heads: int = 24,
    head_k_dim: int = 128,
    head_v_dim: int = 64,
    num_householder: int = 3,
) -> bool:
    ext = _get_ext()
    if ext is None or not hasattr(ext, "gdp_sm120_prealloc"):
        return False
    ok = bool(
        ext.gdp_sm120_prealloc(
            like,
            int(max_tokens),
            int(num_heads),
            int(head_k_dim),
            int(head_v_dim),
            int(num_householder),
        )
    )
    if ok:
        _PREALLOC_DEVICES.add(like.device.index or 0)
    return ok


def can_use_gdp_decode_sm120(
    layer: Any,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    num_householder: int,
    steps: int = 1,
    *,
    window: Optional[torch.Tensor] = None,
    window_rows: Optional[torch.Tensor] = None,
    scratch: Optional[torch.Tensor] = None,
    scratch_rows: Optional[torch.Tensor] = None,
) -> bool:
    if not enabled():
        return False
    if torch.compiler.is_compiling():
        return False
    if num_householder < 1 or num_householder > 3 or steps < 1 or steps > 8:
        return False
    # 208 MiB Cold-L2 calibrated batch gates on RTX PRO 6000 (SM120):
    #   - decode (steps==1): SMEM-fused wins across B=1..32 (1.06x-1.32x clean Cold-L2).
    #   - verify (steps>1): 2-stage PDL (B<=2) + 3-CTA/SM SMEM-fused (B>=3) wins across
    #     B=1..16 on both clean (1.05x-1.26x, B=16 1.13x) and dirty (1.08x-1.27x, B=16 1.11x) Cold-L2.
    batch = mixed_qkv.shape[0] // steps
    max_b_dec = int(os.environ.get("QUASAR_GDP_DECODE_MAX_B", "32"))
    max_b_ver = int(os.environ.get("QUASAR_GDP_VERIFY_MAX_B", "16"))
    if (steps == 1 and batch > max_b_dec) or (steps > 1 and batch > max_b_ver):
        return False
    if getattr(layer, "bias", None) is not None:
        return False
    if getattr(layer, "activation", "silu") not in ("silu", "swish"):
        return False
    if layer.head_k_dim != 128:
        return False
    if (
        not mixed_qkv.is_cuda
        or mixed_qkv.dtype != torch.bfloat16
        or mixed_qkv.ndim != 2
        or mixed_qkv.stride(1) != 1
        or (mixed_qkv.data_ptr() & 7) != 0
        or (mixed_qkv.stride(0) & 3) != 0
        or (mixed_qkv.shape[0] % steps) != 0
    ):
        return False
    if (
        a.dtype != torch.bfloat16
        or a.ndim != 2
        or a.stride(1) != 1
        or b.dtype != torch.bfloat16
        or b.ndim != 2
        or b.stride(1) != 1
    ):
        return False
    cw = layer.conv_weights
    if cw.dtype != torch.bfloat16 or cw.ndim != 2 or cw.shape[1] != 4:
        return False
    if (
        conv_states.dtype != torch.bfloat16
        or conv_states.ndim != 3
        or ssm_states.dtype != torch.float32
        or ssm_states.ndim != 4
        or ssm_states.stride(3) != 1
        or (ssm_states.data_ptr() & 15) != 0
        or (ssm_states.stride(2) & 3) != 0
    ):
        return False
    if (
        not cache_indices.is_contiguous()
        or cache_indices.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if layer.A_log.dtype != torch.float32 or layer.dt_bias.dtype != torch.float32:
        return False
    if window is not None:
        if (
            window.dtype != torch.bfloat16
            or window.ndim != 4
            or window_rows is None
            or not window_rows.is_contiguous()
            or window_rows.dtype not in (torch.int32, torch.int64)
        ):
            return False
    if scratch is not None:
        if (
            scratch.dtype != torch.float32
            or scratch.ndim != 5
            or scratch.stride(4) != 1
            or (scratch.data_ptr() & 15) != 0
            or (scratch.stride(3) & 3) != 0
            or scratch_rows is None
            or not scratch_rows.is_contiguous()
            or scratch_rows.dtype not in (torch.int32, torch.int64)
        ):
            return False
    return True


def _log_active_once(
    tokens: int, num_heads: int, head_v_dim: int, num_householder: int, steps: int
) -> None:
    global _LOGGED_ACTIVE
    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.info(
            "Quasar: SM120/SM121 AOT PDL Fused GDP Decode/Verify active "
            "(first=(T=%d, H=%d, V=%d, K=128, N=%d, steps=%d), pdl=%s)",
            tokens,
            num_heads,
            head_v_dim,
            num_householder,
            steps,
            _default_pdl(),
        )


def gdp_decode_verify_sm120(
    *,
    layer: Any,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    num_householder: int,
    steps: int = 1,
    window: Optional[torch.Tensor] = None,
    window_rows: Optional[torch.Tensor] = None,
    scratch: Optional[torch.Tensor] = None,
    scratch_rows: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Run fused SM120 PDL conv1d + L2-norm + gates + GDP state update."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "gdp_decode_verify_sm120"):
        raise RuntimeError(
            "qfuse_ext.gdp_decode_verify_sm120 is not compiled in this Quasar build"
        )

    tokens = int(mixed_qkv.shape[0])
    num_heads = int(ssm_states.shape[1])
    head_v_dim = int(ssm_states.shape[2])
    _log_active_once(tokens, num_heads, head_v_dim, num_householder, steps)

    dev_idx = mixed_qkv.device.index or 0
    if dev_idx not in _PREALLOC_DEVICES and not torch.cuda.is_current_stream_capturing():
        prealloc(
            mixed_qkv,
            max_tokens=max(128, tokens),
            num_heads=num_heads,
            head_k_dim=128,
            head_v_dim=head_v_dim,
            num_householder=num_householder,
        )

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    decay_upper = getattr(layer, "decay_upper", None)
    return ext.gdp_decode_verify_sm120(
        mixed_qkv,
        a,
        b,
        layer.conv_weights,
        layer.A_log.contiguous(),
        layer.dt_bias.contiguous(),
        decay_upper,
        conv_states,
        ssm_states,
        cache_indices,
        window,
        window_rows,
        scratch,
        scratch_rows,
        int(num_householder),
        int(steps),
        use_pdl,
    )
