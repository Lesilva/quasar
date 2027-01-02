# SPDX-License-Identifier: Apache-2.0
"""Quasar SM120/SM121 AOT CUDA PDL Fused MXFP4 Non-Gated Clamped-ReLU^2 MoE.

Directly consumes Marlin's exact resident in-place repacked weights & E8M0 group-32
scales (``w1: [E, 48, 8192] int32``, ``w1_scale: [E, 24, 4096] float8_e8m0fnu``,
``w2: [E, 256, 1536] int32``, ``w2_scale: [E, 128, 768] float8_e8m0fnu``) with ZERO
extra weight VRAM, replacing 6-7 upstream Marlin launches (align, memset, GEMM1,
unfused ``fused_clamped_relu2``, GEMM2, ``moe_topk_sum``) at decode/verify batch
sizes ``1 <= M <= QUASAR_MXFP4_MOE_MAX_M`` (default ``128``, covering C1..C32
NEXTN target-verify).

Environment controls:
  - ``QUASAR_MXFP4_MOE_SM120`` (default ``"1"``): set ``"0"`` to fall back to Marlin.
  - ``QUASAR_MXFP4_MOE_MAX_M`` (default ``"128"``): max tokens routed to this kernel
    (clamped to ``[0, 128]``).
  - ``QUASAR_MXFP4_MOE_PDL`` (default ``"1"``): enable SM120 Programmatic Dependent Launch.
  - ``QUASAR_MXFP4_INLINE_CSF`` (default ``"0"`` on >=90 GB GPUs; set ``"1"`` or ``"auto"``): enable inline Marlin
    ``G=64`` CSF scale decompression for both decode and prefill (``0 B`` scratch, ``0-ULP``).
  - ``QUASAR_MXFP4_C2_UNIONK_DECODE`` (default ``"1"``): Resident-Marlin Union-K
    BF16-TC sparse FC2 dispatch for decode ``M in [32, 128]`` (0 B extra weight VRAM;
    tunable via ``QUASAR_MXFP4_C2_UNIONK_MIN_M`` / ``QUASAR_MXFP4_C2_UNIONK_DECODE_MIN_M``).
  - ``QUASAR_MXFP4_PREFILL_HYBRID_BM`` (default ``"1"``): Hybrid Dual-BM prefill
    (``BM=96`` for hot experts ``cnt > 48`` + ``BM=48`` for cold experts ``cnt <= 48``)
    at ``M >= 2048``, cleanly falling back to ``BM=48`` when set to ``"0"``.
"""

from __future__ import annotations

import functools
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

SUPPORTED_HIDDEN = 768
SUPPORTED_INTER = 4096
SUPPORTED_TOPK = 10
MAX_SUPPORTED_M = 128

_LOGGED_ACTIVE = False
_PREALLOC_DEVICES: set[int] = set()
_PREFILL_CSF_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_PREFILL_CSF_STREAMS: dict[int, torch.cuda.Stream] = {}

_UE8M0_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt
    for dt in (getattr(torch, "float8_e8m0fnu", None), torch.uint8)
    if dt is not None
)


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def max_m() -> int:
    raw = os.environ.get("QUASAR_MXFP4_MOE_MAX_M", str(MAX_SUPPORTED_M)).strip()
    try:
        val = int(raw)
    except ValueError:
        val = MAX_SUPPORTED_M
    return max(0, min(MAX_SUPPORTED_M, val))


def _default_pdl() -> bool:
    return _env_flag("QUASAR_MXFP4_MOE_PDL", "1")


def _decode_variant() -> int:
    raw = os.environ.get("QUASAR_MXFP4_MOE_DECODE_VARIANT", "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    if not _env_flag("QUASAR_MXFP4_MOE_DECODE_W4A8", "0"):
        return 1
    return 0


def _decode_supports_variant(ext) -> bool:
    return "variant" in (getattr(ext.mxfp4_moe_relu2_decode, "__doc__", "") or "")


def _prefill_variant() -> int:
    raw = os.environ.get("QUASAR_MXFP4_MOE_PREFILL_VARIANT", "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    if not _env_flag("QUASAR_MXFP4_MOE_PREFILL_W4A8", "1"):
        return -1
    return 0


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
    if not _env_flag("QUASAR_MXFP4_MOE_SM120", "1"):
        return False
    if max_m() <= 0:
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "mxfp4_moe_relu2_decode")


def supports_fused_fc2_norm() -> bool:
    """Return True iff compiled `mxfp4_moe_relu2_decode` supports fused `fc2_norm_weight`."""
    if not enabled():
        return False
    ext = _get_ext()
    if ext is None or not hasattr(ext, "mxfp4_moe_relu2_decode"):
        return False
    return "fc2_norm_weight" in (getattr(ext.mxfp4_moe_relu2_decode, "__doc__", "") or "")


def route_mistral5_enabled() -> bool:
    """Return True iff SM120 AOT PDL `route_mistral5_sm120` is enabled and compiled."""
    if not _env_flag("QUASAR_MISTRAL5_CUDA_ROUTE", "1"):
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "route_mistral5_sm120")


def can_use_route_mistral5_sm120(
    gating_output: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    *,
    max_tokens: int = MAX_SUPPORTED_M,
) -> bool:
    """Fast eligibility guard for SM120 PDL `route_mistral5_sm120` (E=512, top_k=10)."""
    if not route_mistral5_enabled():
        return False
    if torch.compiler.is_compiling():
        return False
    if topk != SUPPORTED_TOPK:
        return False
    if (
        not gating_output.is_cuda
        or not bias.is_cuda
        or gating_output.device != bias.device
        or gating_output.ndim != 2
        or gating_output.shape[1] != 512
        or gating_output.stride(1) != 1
        or (gating_output.stride(0) & 3) != 0
        or bias.ndim != 1
        or bias.shape[0] != 512
        or not bias.is_contiguous()
    ):
        return False
    m = int(gating_output.shape[0])
    if m < 1 or m > max_tokens:
        return False
    if gating_output.dtype not in (torch.float32, torch.bfloat16):
        return False
    if bias.dtype not in (torch.float32, torch.bfloat16):
        return False
    l_mask = 7 if gating_output.dtype == torch.bfloat16 else 15
    b_mask = 7 if bias.dtype == torch.bfloat16 else 15
    if (gating_output.data_ptr() & l_mask) != 0 or (bias.data_ptr() & b_mask) != 0:
        return False
    return True


def route_mistral5_sm120(
    gating_output: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias_on_logits: bool,
    routed_scale: float,
    *,
    pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """AOT SM120 PDL top-10 router for E=512 (exact match to `route_mistral5`)."""
    ext = _get_ext()
    if ext is None or not hasattr(ext, "route_mistral5_sm120"):
        raise RuntimeError(
            "qfuse_ext.route_mistral5_sm120 is not compiled in this Quasar build"
        )
    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    return ext.route_mistral5_sm120(
        gating_output,
        bias,
        int(topk),
        bool(renormalize),
        bool(bias_on_logits),
        float(routed_scale),
        use_pdl,
    )


def prefill_enabled() -> bool:
    if not _env_flag("QUASAR_MXFP4_MOE_PREFILL_SM120", "1"):
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "mxfp4_moe_relu2_prefill")


def _prefill_csf_mode() -> str:
    """Resolve Marlin MXFP4 prefill CSF strategy: 'hybrid' (default, <1% delta) or 'inline'."""
    raw = os.environ.get("QUASAR_MXFP4_PREFILL_CSF_MODE", "hybrid").strip().lower()
    if raw in ("inline", "inlined", "v1"):
        return "inline"
    return "hybrid"


def _prefill_csf_use_side_stream() -> bool:
    """Optional side-stream overlap for eager hybrid prefill CSF decode (default off; PDL main stream)."""
    return _env_flag("QUASAR_MXFP4_PREFILL_CSF_STREAM", "0")


def prealloc_prefill_csf_scratch(
    like: torch.Tensor,
    num_experts: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Optional pre-capture 1-layer dense scale scratch for captured prefill CUDA graphs."""
    dev = like.device
    dev_idx = dev.index if dev.index is not None else 0
    w1_bytes = int(num_experts) * (SUPPORTED_HIDDEN // 32) * SUPPORTED_INTER
    w2_bytes = int(num_experts) * (SUPPORTED_INTER // 32) * SUPPORTED_HIDDEN
    pair = _PREFILL_CSF_SCRATCH.get(dev_idx)
    if pair is not None and pair[0].numel() >= w1_bytes and pair[1].numel() >= w2_bytes:
        return pair
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "prealloc_prefill_csf_scratch() must be called before CUDA graph capture"
        )
    req1 = max(w1_bytes, int(pair[0].numel()) if pair is not None else 0)
    req2 = max(w2_bytes, int(pair[1].numel()) if pair is not None else 0)
    b1 = torch.empty((req1,), dtype=torch.uint8, device=dev)
    b2 = torch.empty((req2,), dtype=torch.uint8, device=dev)
    _PREFILL_CSF_SCRATCH[dev_idx] = (b1, b2)
    return b1, b2


def inline_csf_enabled() -> bool:
    """Return True iff SM120 Hybrid Marlin G=64 CSF MoE (inline decode + hybrid prefill) is enabled.

    Policy:
      - ``QUASAR_CSF_SCALES=0``: master kill-switch.
      - ``QUASAR_MXFP4_INLINE_CSF``: explicit ``"1"``/``"0"``/``"auto"``. When unset,
        automatically follows ``QUASAR_CSF_MOE_SCALES`` so enabling CSF on NemoChonk uses
        zero-scratch Hybrid Decode-Inline / Overlapped-Prefill CSF automatically.
    """
    if not _env_flag("QUASAR_CSF_SCALES", "1"):
        return False
    raw = os.environ.get("QUASAR_MXFP4_INLINE_CSF", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw == "":
        try:
            from quasar.kernels.csf_scales_sm120 import csf_moe_compression_enabled

            if not csf_moe_compression_enabled():
                return False
        except Exception:
            return False
    elif raw == "auto":
        try:
            from quasar.kernels.csf_scales_sm120 import csf_moe_compression_enabled

            if not csf_moe_compression_enabled():
                props = torch.cuda.get_device_properties(torch.cuda.current_device())
                if props.total_memory >= 90 * (1024**3):
                    return False
        except Exception:
            return False
    if not enabled() or not prefill_enabled():
        return False
    ext = _get_ext()
    if ext is None:
        return False
    has_base = (
        hasattr(ext, "qf_csf_encode_scales")
        and hasattr(ext, "mxfp4_moe_relu2_decode_csf")
    )
    if not has_base:
        return False
    if _prefill_csf_mode() == "inline":
        return hasattr(ext, "mxfp4_moe_relu2_prefill_csf")
    return hasattr(ext, "qf_csf_decode_scales") and hasattr(ext, "mxfp4_moe_relu2_prefill")


def prealloc(
    like: torch.Tensor,
    *,
    max_m_cap: int = MAX_SUPPORTED_M,
    hidden: int = SUPPORTED_HIDDEN,
    inter: int = SUPPORTED_INTER,
    top_k: int = SUPPORTED_TOPK,
) -> bool:
    ext = _get_ext()
    if ext is None or not hasattr(ext, "mxfp4_moe_relu2_prealloc"):
        return False
    ok = bool(
        ext.mxfp4_moe_relu2_prealloc(
            like, max(int(max_m_cap), MAX_SUPPORTED_M), int(hidden), int(inter), int(top_k)
        )
    )
    if ok:
        _PREALLOC_DEVICES.add(like.device.index or 0)
    if _env_flag("QUASAR_MXFP4_C2_UNIONK_DECODE", "1") and hasattr(
        ext, "qf_moe_mxfp4_c2_sparse_prealloc"
    ):
        ext.qf_moe_mxfp4_c2_sparse_prealloc(like, max(int(max_m_cap), MAX_SUPPORTED_M))
    return ok


def can_use_mxfp4_moe_relu2_sm120(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: Optional[torch.Tensor],
    w2_scale: Optional[torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    activation: str,
    is_gated: bool,
    expert_map: Optional[torch.Tensor] = None,
    w1_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
    g_idx1: Optional[torch.Tensor] = None,
    g_idx2: Optional[torch.Tensor] = None,
    no_combine: bool = False,
    apply_router_weight_on_input: bool = False,
    paged_expert_info: Optional[object] = None,
    w1_sf_payload: Optional[torch.Tensor] = None,
    w1_sf_offsets: Optional[torch.Tensor] = None,
    w2_sf_payload: Optional[torch.Tensor] = None,
    w2_sf_offsets: Optional[torch.Tensor] = None,
) -> bool:
    if not enabled():
        return False
    if (
        activation != "relu2"
        or is_gated
        or expert_map is not None
        or w1_bias is not None
        or w2_bias is not None
        or g_idx1 is not None
        or g_idx2 is not None
        or no_combine
        or apply_router_weight_on_input
        or paged_expert_info is not None
    ):
        return False
    if torch.compiler.is_compiling():
        return False
    if (
        not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.ndim != 2
    ):
        return False

    m, k = hidden_states.shape
    if m < 1 or k != SUPPORTED_HIDDEN:
        return False
    is_prefill = m > max_m()
    if is_prefill:
        if not prefill_enabled() or int(w1.shape[0]) > 2048:
            return False
    if (
        not topk_ids.is_cuda
        or topk_ids.device != hidden_states.device
        or topk_ids.ndim != 2
        or topk_ids.shape != (m, SUPPORTED_TOPK)
        or topk_ids.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if (
        not topk_weights.is_cuda
        or topk_weights.device != hidden_states.device
        or topk_weights.ndim != 2
        or topk_weights.shape != (m, SUPPORTED_TOPK)
        or topk_weights.dtype not in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return False
    if (
        w1.dtype != torch.int32
        or w2.dtype != torch.int32
        or not w1.is_contiguous()
        or not w2.is_contiguous()
        or w1.ndim != 3
        or w2.ndim != 3
        or w1.shape[0] != w2.shape[0]
        or w2.shape[1] * 16 != SUPPORTED_INTER
        or w1.shape[1] * 16 != SUPPORTED_HIDDEN
    ):
        return False

    use_csf = (
        w1_sf_payload is not None
        or w1_sf_offsets is not None
        or w2_sf_payload is not None
        or w2_sf_offsets is not None
    )
    if use_csf:
        ext = _get_ext()
        if ext is None:
            return False
        if is_prefill:
            if _prefill_csf_mode() == "inline":
                if not hasattr(ext, "mxfp4_moe_relu2_prefill_csf"):
                    return False
            else:
                if not (
                    hasattr(ext, "mxfp4_moe_relu2_prefill")
                    and hasattr(ext, "qf_csf_decode_scales")
                ):
                    return False
        else:
            if not hasattr(ext, "mxfp4_moe_relu2_decode_csf"):
                return False
        num_experts = int(w1.shape[0])
        w1_groups = num_experts * (SUPPORTED_HIDDEN // 32) * (SUPPORTED_INTER // 64)
        w2_groups = num_experts * (SUPPORTED_INTER // 32) * (SUPPORTED_HIDDEN // 64)
        if (
            w1_sf_payload is None
            or w1_sf_offsets is None
            or w2_sf_payload is None
            or w2_sf_offsets is None
            or not w1_sf_payload.is_cuda
            or not w1_sf_offsets.is_cuda
            or not w2_sf_payload.is_cuda
            or not w2_sf_offsets.is_cuda
            or w1_sf_payload.device != hidden_states.device
            or w1_sf_offsets.device != hidden_states.device
            or w2_sf_payload.device != hidden_states.device
            or w2_sf_offsets.device != hidden_states.device
            or not w1_sf_payload.is_contiguous()
            or not w1_sf_offsets.is_contiguous()
            or not w2_sf_payload.is_contiguous()
            or not w2_sf_offsets.is_contiguous()
            or w1_sf_payload.ndim != 1
            or w1_sf_offsets.ndim != 1
            or w2_sf_payload.ndim != 1
            or w2_sf_offsets.ndim != 1
            or w1_sf_payload.dtype != torch.uint8
            or w2_sf_payload.dtype != torch.uint8
            or w1_sf_offsets.dtype != torch.int32
            or w2_sf_offsets.dtype != torch.int32
            or int(w1_sf_offsets.shape[0]) != w1_groups + 1
            or int(w2_sf_offsets.shape[0]) != w2_groups + 1
        ):
            return False
        return True

    if (
        w1_scale is None
        or w2_scale is None
        or w1_scale.numel() == 0
        or w2_scale.numel() == 0
        or w1_scale.dtype not in _UE8M0_DTYPES
        or w2_scale.dtype not in _UE8M0_DTYPES
        or not w1_scale.is_contiguous()
        or not w2_scale.is_contiguous()
    ):
        return False

    return True


def _log_active_once(m: int, num_experts: int, *, use_csf: bool = False) -> None:
    global _LOGGED_ACTIVE
    if use_csf:
        try:
            from quasar.kernels.csf_scales_sm120 import log_inline_mxfp4_csf_summary

            log_inline_mxfp4_csf_summary()
        except Exception:
            pass
    if not _LOGGED_ACTIVE:
        _LOGGED_ACTIVE = True
        logger.info(
            "Quasar: SM120/SM121 AOT PDL MXFP4 Clamped-ReLU^2 MoE active "
            "(first=(M=%d, E=%d, H=%d, I=%d, top_k=%d), max_m=%d, pdl=%s, inline_csf=%s)",
            m,
            num_experts,
            SUPPORTED_HIDDEN,
            SUPPORTED_INTER,
            SUPPORTED_TOPK,
            max_m(),
            _default_pdl(),
            use_csf,
        )


def mxfp4_moe_relu2_sm120(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: Optional[torch.Tensor],
    w2: torch.Tensor,
    w2_scale: Optional[torch.Tensor],
    *,
    clamp_limit: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
    fc2_norm_weight: Optional[torch.Tensor] = None,
    fc2_norm_eps: float = 0.0,
    w1_sf_payload: Optional[torch.Tensor] = None,
    w1_sf_offsets: Optional[torch.Tensor] = None,
    w2_sf_payload: Optional[torch.Tensor] = None,
    w2_sf_offsets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused SM120 PDL MXFP4 non-gated clamped-ReLU^2 MoE over Marlin-repacked weights.

    Supports both resident uncompressed UE8M0 scales and zero-overhead inline G=64 CSF
    compressed scales (``w1_sf_payload/offsets``, ``w2_sf_payload/offsets``) for BOTH
    decode (``M <= max_m()``) and prefill (``M > max_m()``).

    When ``fc2_norm_weight`` (``[768]`` BF16) is provided for decode ``M <= 128``,
    fuses exact FP32 RMSNorm (``eps = fc2_norm_eps``) directly into the Stage-4
    top-k reduction kernel with zero extra launch and zero global atomics.
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "mxfp4_moe_relu2_decode"):
        raise RuntimeError(
            "qfuse_ext.mxfp4_moe_relu2_decode is not compiled in this Quasar build"
        )

    use_csf = w1_sf_payload is not None
    m = int(hidden_states.shape[0])
    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    clim = float(clamp_limit) if clamp_limit is not None else 0.0

    # Zero-copy no-ops on the fast path; prevents unexpected fallback if a caller passes
    # sliced views or int64/bf16 router tensors during capture or eager execution.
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

    # Preallocate the M <= 128 decode workspace BEFORE any branch (even on prefill warmup)
    # so subsequent CUDA-graph capture of M = 1..128 decode never allocates!
    dev_idx = hidden_states.device.index or 0
    if dev_idx not in _PREALLOC_DEVICES and not torch.cuda.is_current_stream_capturing():
        prealloc(hidden_states)

    if m > max_m():
        if fc2_norm_weight is not None:
            raise ValueError(
                "mxfp4_moe_relu2_sm120: fused fc2_norm_weight is only supported for M <= max_m()"
            )
        if use_csf:
            if _prefill_csf_mode() == "inline" and hasattr(ext, "mxfp4_moe_relu2_prefill_csf"):
                _log_active_once(m, int(w1.shape[0]), use_csf=True)
                return ext.mxfp4_moe_relu2_prefill_csf(
                    hidden_states,
                    topk_ids,
                    topk_weights,
                    w1,
                    w1_sf_payload,
                    w1_sf_offsets,
                    w2,
                    w2_sf_payload,
                    w2_sf_offsets,
                    clim,
                    out,
                    use_pdl,
                    _prefill_variant(),
                )
            if not hasattr(ext, "mxfp4_moe_relu2_prefill") or not hasattr(
                ext, "qf_csf_decode_scales"
            ):
                raise RuntimeError(
                    "Hybrid prefill CSF requires qfuse_ext.mxfp4_moe_relu2_prefill and qf_csf_decode_scales"
                )
            _log_active_once(m, int(w1.shape[0]), use_csf=True)
            num_experts = int(w1.shape[0])
            w1_rows = num_experts * (SUPPORTED_HIDDEN // 32)
            w1_cols = SUPPORTED_INTER
            w2_rows = num_experts * (SUPPORTED_INTER // 32)
            w2_cols = SUPPORTED_HIDDEN
            w1_total = w1_rows * w1_cols
            w2_total = w2_rows * w2_cols

            # Reuse preallocated 1-layer scratch if configured for captured prefill;
            # otherwise allocate transient caching-allocator / graph-pool buffers (0 B persistent!).
            scratch = _PREFILL_CSF_SCRATCH.get(dev_idx)
            use_scratch = (
                scratch is not None
                and scratch[0].numel() >= w1_total
                and scratch[1].numel() >= w2_total
            )
            w1_out_buf = scratch[0][:w1_total] if use_scratch else None
            w2_out_buf = scratch[1][:w2_total] if use_scratch else None

            if hasattr(ext, "qf_csf_decode_scales_pair"):
                w1_flat, w2_flat = ext.qf_csf_decode_scales_pair(
                    w1_sf_payload,
                    w1_sf_offsets,
                    w1_total,
                    w2_sf_payload,
                    w2_sf_offsets,
                    w2_total,
                    64,
                    w1_out_buf,
                    w2_out_buf,
                    use_pdl,
                )
                w1_scale_u8 = w1_flat.view(num_experts, SUPPORTED_HIDDEN // 32, SUPPORTED_INTER)
                w2_scale_u8 = w2_flat.view(num_experts, SUPPORTED_INTER // 32, SUPPORTED_HIDDEN)
            elif (
                _prefill_csf_use_side_stream()
                and not torch.cuda.is_current_stream_capturing()
            ):
                side = _PREFILL_CSF_STREAMS.get(dev_idx)
                if side is None:
                    side = torch.cuda.Stream(device=hidden_states.device)
                    _PREFILL_CSF_STREAMS[dev_idx] = side
                main_stream = torch.cuda.current_stream(hidden_states.device)
                side.wait_stream(main_stream)
                w1_scale_u8 = ext.qf_csf_decode_scales(
                    w1_sf_payload,
                    w1_sf_offsets,
                    w1_rows,
                    w1_cols,
                    64,
                    w1_out_buf.view(w1_rows, w1_cols) if w1_out_buf is not None else None,
                    use_pdl,
                ).view(num_experts, SUPPORTED_HIDDEN // 32, SUPPORTED_INTER)
                with torch.cuda.stream(side):
                    w2_scale_u8 = ext.qf_csf_decode_scales(
                        w2_sf_payload,
                        w2_sf_offsets,
                        w2_rows,
                        w2_cols,
                        64,
                        w2_out_buf.view(w2_rows, w2_cols) if w2_out_buf is not None else None,
                        False,
                    ).view(num_experts, SUPPORTED_INTER // 32, SUPPORTED_HIDDEN)
                main_stream.wait_stream(side)
                w2_scale_u8.record_stream(main_stream)
            else:
                w1_scale_u8 = ext.qf_csf_decode_scales(
                    w1_sf_payload,
                    w1_sf_offsets,
                    w1_rows,
                    w1_cols,
                    64,
                    w1_out_buf.view(w1_rows, w1_cols) if w1_out_buf is not None else None,
                    use_pdl,
                ).view(num_experts, SUPPORTED_HIDDEN // 32, SUPPORTED_INTER)
                w2_scale_u8 = ext.qf_csf_decode_scales(
                    w2_sf_payload,
                    w2_sf_offsets,
                    w2_rows,
                    w2_cols,
                    64,
                    w2_out_buf.view(w2_rows, w2_cols) if w2_out_buf is not None else None,
                    use_pdl,
                ).view(num_experts, SUPPORTED_INTER // 32, SUPPORTED_HIDDEN)

            res = ext.mxfp4_moe_relu2_prefill(
                hidden_states,
                topk_ids,
                topk_weights,
                w1,
                w1_scale_u8,
                w2,
                w2_scale_u8,
                clim,
                out,
                use_pdl,
                _prefill_variant(),
            )
            # Release transient decoded scale buffers immediately (0 B persistent VRAM across layers).
            del w1_scale_u8, w2_scale_u8
            return res
        if not hasattr(ext, "mxfp4_moe_relu2_prefill"):
            raise RuntimeError(
                "qfuse_ext.mxfp4_moe_relu2_prefill is not compiled in this Quasar build"
            )
        _log_active_once(m, int(w1.shape[0]), use_csf=False)
        return ext.mxfp4_moe_relu2_prefill(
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
            _prefill_variant(),
        )

    _log_active_once(m, int(w1.shape[0]), use_csf=use_csf)

    if (
        not use_csf
        and _env_flag("QUASAR_MXFP4_C2_UNIONK_DECODE", "1")
        and int(w1.shape[0]) <= 2048
        and hasattr(ext, "qf_moe_mxfp4_c2_unionk_fused_marlin")
    ):
        from quasar.kernels.mxfp4_c2_sparse_sm120 import (
            mxfp4_c2_unionk_fused_marlin,
            unionk_decode_m_range,
        )

        uk_min_m, uk_max_m = unionk_decode_m_range()
        if uk_min_m <= m <= uk_max_m:
            return mxfp4_c2_unionk_fused_marlin(
                hidden_states,
                w1,
                w1_scale,
                w2,
                w2_scale,
                topk_ids,
                topk_weights,
                clamp_limit=clim,
                out=out,
                pdl=use_pdl,
                fc2_norm_weight=fc2_norm_weight,
                fc2_norm_eps=float(fc2_norm_eps) if fc2_norm_weight is not None else 0.0,
            )

    dec_variant = _decode_variant()
    if use_csf:
        if not hasattr(ext, "mxfp4_moe_relu2_decode_csf"):
            raise RuntimeError(
                "qfuse_ext.mxfp4_moe_relu2_decode_csf is not compiled in this Quasar build"
            )
        return ext.mxfp4_moe_relu2_decode_csf(
            hidden_states,
            topk_ids,
            topk_weights,
            w1,
            w1_sf_payload,
            w1_sf_offsets,
            w2,
            w2_sf_payload,
            w2_sf_offsets,
            clim,
            out,
            use_pdl,
            fc2_norm_weight,
            float(fc2_norm_eps) if fc2_norm_weight is not None else 0.0,
            dec_variant,
        )

    has_variant = _decode_supports_variant(ext)

    if fc2_norm_weight is not None:
        if has_variant:
            return ext.mxfp4_moe_relu2_decode(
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
                fc2_norm_weight,
                float(fc2_norm_eps),
                dec_variant,
            )
        return ext.mxfp4_moe_relu2_decode(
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
            fc2_norm_weight,
            float(fc2_norm_eps),
        )

    if has_variant:
        return ext.mxfp4_moe_relu2_decode(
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
            None,
            0.0,
            dec_variant,
        )

    return ext.mxfp4_moe_relu2_decode(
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
    )
