"""Quasar v0.32.0 SM120 1-pass fused GDN prefill conv1d + SiLU + QKV split + Q/K L2Norm wrapper.

Wraps the AOT CUDA kernel ``qfuse_ext.qf_gdn_prefill_conv_qkv`` compiled from
``quasar/csrc/qf_gdn_prefill_conv_qkv.cu``. Replaces SGLang's 2-kernel GDN prefill
frontend (``causal_conv1d_fn`` + ``0102`` ``gdn_prefill_qkv_prepare_kernel``) with
a single SM120/SM121 CUDA launch, eliminating all intermediate ``conv_out`` HBM traffic.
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
_SM12X_CACHE: dict[int, bool] = {}
_SUPPORTED_HEAD_DIMS = frozenset((64, 128, 256))
_SUPPORTED_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)
_SUPPORTED_INDEX_DTYPES = (torch.int32, torch.int64)
_SUPPORTED_BOOL_DTYPES = (torch.bool, torch.uint8)
_FALSE_STRINGS = frozenset(("0", "false", "no", "off"))


def enabled() -> bool:
    """Return True when Quasar 1-pass GDN prefill conv+QKV+L2Norm fusion is enabled."""
    for env_name in ("QUASAR_GDN_1PASS_CONV_QKV", "QUASAR_GDN_FUSED_CONV_QKV"):
        val = os.environ.get(env_name)
        if val is not None:
            return val.strip().lower() not in _FALSE_STRINGS
    return True


def pdl_enabled() -> bool:
    """Return True when SM120 PDL is enabled for qf_gdn_prefill_conv_qkv."""
    for env_name in ("QUASAR_GDN_1PASS_CONV_QKV_PDL", "QUASAR_GDN_FUSED_CONV_QKV_PDL"):
        val = os.environ.get(env_name)
        if val is not None:
            return val.strip().lower() not in _FALSE_STRINGS
    return True


def min_tokens(d_total: int) -> int:
    """Return the empirical minimum token count T for SM120 1-pass GDN conv+QKV+L2Norm.

    Verified Cold-L2 RTX PRO 6000 (208 MiB flush) A/B crossover:
      - ``D >= 12288`` (Qwen4-Next): wins across ``T >= 512`` (1.27x @ 512 .. 1.67x @ 4096)
      - ``D <  12288`` (Qwen3.8 D=10240, Qwen4-35B D=8192): wins across ``T >= 768``
        (1.11x-1.42x @ 1024 .. 1.59x @ 4096; falls back to 0102 at T=512)

    Overrideable via ``QUASAR_GDN_1PASS_CONV_QKV_MIN_T``.
    """
    raw = os.environ.get("QUASAR_GDN_1PASS_CONV_QKV_MIN_T")
    if raw is not None and raw.strip() != "":
        try:
            return max(1, int(raw.strip()))
        except ValueError:
            pass
    return 512 if d_total >= 12288 else 768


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


def _load_ext():
    global _EXT, _EXT_TRIED
    if _EXT_TRIED:
        return _EXT
    _EXT_TRIED = True
    try:
        from quasar.runtime import moe as _moe

        if getattr(_moe, "_EXT", None) is not None:
            _EXT = _moe._EXT
            return _EXT
    except Exception:
        pass

    build_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "build"))
    candidates = sorted(glob.glob(os.path.join(build_dir, "qfuse_ext*.so")))
    if not candidates:
        return None
    so_path = candidates[-1]
    try:
        spec = importlib.util.spec_from_file_location("qfuse_ext", so_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
    except Exception as exc:
        logger.warning("Failed to load qfuse_ext from %s: %s", so_path, exc)
        _EXT = None
    return _EXT


def available(device: Optional[torch.device] = None) -> bool:
    """Return True if the AOT qf_gdn_prefill_conv_qkv kernel is available on device."""
    if not enabled() or not torch.cuda.is_available():
        return False
    dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda" or not _is_sm12x(dev):
        return False
    ext = _load_ext()
    return ext is not None and hasattr(ext, "qf_gdn_prefill_conv_qkv")


def can_use_fused_conv_qkv(
    x: torch.Tensor,
    weight: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    *,
    bias: Optional[torch.Tensor] = None,
    conv_states: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    activation: Optional[str | bool] = "silu",
    check_min_tokens: bool = False,
) -> bool:
    """Validate tensor shapes/dtypes/strides before dispatching to qf_gdn_prefill_conv_qkv."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.stride(1) != 1:
        return False
    if head_dim not in _SUPPORTED_HEAD_DIMS or num_k_heads <= 0 or num_v_heads <= 0:
        return False
    d_total = (2 * num_k_heads + num_v_heads) * head_dim
    if x.shape[1] != d_total:
        return False
    if check_min_tokens and x.shape[0] < min_tokens(d_total):
        return False
    if not available(x.device):
        return False
    if (
        weight.device != x.device
        or weight.ndim != 2
        or tuple(weight.shape) != (d_total, 4)
        or weight.dtype not in _SUPPORTED_WEIGHT_DTYPES
    ):
        return False
    if bias is not None and (
        bias.device != x.device
        or bias.ndim != 1
        or bias.shape[0] != d_total
        or bias.dtype not in _SUPPORTED_WEIGHT_DTYPES
    ):
        return False
    if conv_states is not None and (
        conv_states.device != x.device
        or conv_states.ndim != 3
        or conv_states.shape[1] != d_total
        or conv_states.shape[2] < 3
        or conv_states.dtype not in _SUPPORTED_WEIGHT_DTYPES
    ):
        return False
    num_seqs: Optional[int] = None
    if query_start_loc is not None:
        if (
            query_start_loc.device != x.device
            or query_start_loc.ndim != 1
            or not query_start_loc.is_contiguous()
            or query_start_loc.shape[0] < 2
            or query_start_loc.dtype not in _SUPPORTED_INDEX_DTYPES
        ):
            return False
        num_seqs = int(query_start_loc.shape[0]) - 1
    if cache_indices is not None and (
        cache_indices.device != x.device
        or cache_indices.ndim != 1
        or not cache_indices.is_contiguous()
        or cache_indices.dtype not in _SUPPORTED_INDEX_DTYPES
        or (num_seqs is not None and cache_indices.shape[0] < num_seqs)
    ):
        return False
    if has_initial_state is not None and (
        has_initial_state.device != x.device
        or has_initial_state.ndim != 1
        or not has_initial_state.is_contiguous()
        or has_initial_state.dtype not in _SUPPORTED_BOOL_DTYPES
        or (num_seqs is not None and has_initial_state.shape[0] < num_seqs)
    ):
        return False
    if activation not in ("silu", "swish", True, None, False):
        return False
    return True


def gdn_prefill_conv_qkv(
    x: torch.Tensor,
    weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    *,
    bias: Optional[torch.Tensor] = None,
    conv_states: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    activation: Optional[str | bool] = "silu",
    eps: float = 1e-6,
    pad_slot_id: int = -1,
    pdl: Optional[bool] = None,
    variant: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run 1-pass SM120 fused causal_conv1d (W=4) + SiLU + conv_state + QKV split + Q/K L2Norm.

    Args:
        x: Row-major ``[T, D_total]`` BF16 tensor (``stride(1) == 1``, arbitrary ``stride(0)``).
        weight: ``[D_total, 4]`` BF16 or FP32 depthwise conv1d weights.
        query_start_loc: Contiguous ``[B + 1]`` int32/int64 cumulative sequence offsets.
        num_k_heads: Number of Q/K heads (Q and K share head count).
        num_v_heads: Number of V heads.
        head_dim: Per-head dimension (64, 128, or 256).
        bias: Optional ``[D_total]`` BF16/FP32 bias.
        conv_states: Optional ``[num_slots, D_total, >=3]`` BF16/FP32 cache (updated in-place,
            supports packed, slot-pitched, or transposed strides).
        cache_indices: Optional ``[B]`` int32/int64 slot indices.
        has_initial_state: Optional ``[B]`` bool/uint8 initial-state flags.
        activation: ``"silu"`` / ``"swish"`` / ``True`` or ``None`` / ``False``.
        eps: L2-norm epsilon (default ``1e-6`` matching FLA/0102).
        pad_slot_id: Slot sentinel to skip padded sequences (default ``-1``).
        pdl: Enable SM120 Programmatic Dependent Launch (default from env).
        variant: Kernel tile/warp override (``0`` = auto).

    Returns:
        ``(q_out, k_out, v_out)`` contiguous BF16 tensors with shapes
        ``[T, num_k_heads, head_dim]``, ``[T, num_k_heads, head_dim]``,
        and ``[T, num_v_heads, head_dim]``.
    """
    ext = _load_ext()
    if ext is None or not hasattr(ext, "qf_gdn_prefill_conv_qkv"):
        raise RuntimeError("qfuse_ext.qf_gdn_prefill_conv_qkv is not available (run `quasar build-kernels`)")
    use_silu = activation in ("silu", "swish", True)
    use_pdl = pdl_enabled() if pdl is None else bool(pdl)
    return ext.qf_gdn_prefill_conv_qkv(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        int(num_k_heads),
        int(num_v_heads),
        int(head_dim),
        float(eps),
        int(pad_slot_id),
        bool(use_silu),
        bool(use_pdl),
        int(variant),
    )


def try_gdn_prefill_conv_qkv(
    x: torch.Tensor,
    weight: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    *,
    bias: Optional[torch.Tensor] = None,
    conv_states: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    activation: Optional[str | bool] = "silu",
    eps: float = 1e-6,
    pad_slot_id: int = -1,
    pdl: Optional[bool] = None,
    variant: int = 0,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Run SM120 1-pass GDN prefill conv1d + SiLU + QKV split + Q/K L2Norm when eligible.

    Returns ``(q_out, k_out, v_out)`` on success, or ``None`` to fall back cleanly to
    SGLang's standard ``causal_conv1d_fn`` + ``gdn_prefill_qkv_prepare_fwd`` path.
    """
    if not enabled() or x.ndim != 2:
        return None
    if head_dim not in _SUPPORTED_HEAD_DIMS or num_k_heads <= 0 or num_v_heads <= 0:
        return None
    d_total = (2 * num_k_heads + num_v_heads) * head_dim
    if x.shape[0] < min_tokens(d_total):
        return None
    if not can_use_fused_conv_qkv(
        x,
        weight,
        num_k_heads,
        num_v_heads,
        head_dim,
        bias=bias,
        conv_states=conv_states,
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        activation=activation,
        check_min_tokens=False,
    ):
        return None
    return gdn_prefill_conv_qkv(
        x,
        weight,
        query_start_loc,
        num_k_heads,
        num_v_heads,
        head_dim,
        bias=bias,
        conv_states=conv_states,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        activation=activation,
        eps=eps,
        pad_slot_id=pad_slot_id,
        pdl=pdl,
        variant=variant,
    )
