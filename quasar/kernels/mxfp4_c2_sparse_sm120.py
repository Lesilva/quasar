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
"""

from __future__ import annotations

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


if __name__ == "__main__":
    benchmark_c2_sparse()
