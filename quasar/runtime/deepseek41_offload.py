# SPDX-License-Identifier: Apache-2.0
"""Single-GPU 96 GB architecture planner, Direct-NVMe Engram streamer, and
2-slot forecast prefetch ring for DeepSeek-V4.1-Flash (``41f``, 552B total / 16B active, 1M ctx).

Key components:
  1. :func:`plan_deepseek41_single_gpu` / :class:`DeepSeek41PlacementPlan`:
     Exact VRAM + Host-RAM placement planner for 1x RTX PRO 6000 Blackwell (96 GB)
     and 64–256 GB Host RAM with Direct-NVMe Engram streaming (``ple_io="direct"``),
     GPU-resident MLA/DSA trunk + ``Q8_0`` DSpark drafter + ``63 MiB`` GPU-resident
     DSpark Markov transition table (Hyperflare ``#695``) + 2-slot temporary shadow
     prefetch ring (Hyperflare ``#934``), plus an explicit ``>= 2.0 GiB`` free VRAM
     safety floor.
  2. :class:`DirectNvmeEngramReader`:
     Thread-safe row-gathering reader for flat ``.engram.bin`` / ``.ple.bin`` tables
     backed by ``qfuse_ext.qf_pread_ranges_parallel`` or ``os.pread`` with optional
     ``O_DIRECT`` aligned-buffer reads, contiguous extent coalescing, batch row
     deduplication, and a bounded LRU hot-row cache returning contiguous pinned/CPU
     tensors ready for async H2D transfer.
  3. :class:`DirectOneShadowSlotManager`:
     Hyperflare ``#934`` 2-slot temporary forecast prefetch ring for cold routed
     experts that never evicts hot resident/shared experts, crosses PCIe at most
     once per cold expert hit, tracks promotion-to-shared-slot decisions, and
     performs zero GPU-host synchronization in the hot path.
"""

from __future__ import annotations

import collections
import concurrent.futures
import ctypes
import ctypes.util
import dataclasses
import logging
import mmap
import os
import tempfile
import threading
from collections.abc import Iterable, Sequence
from typing import Any, Optional

try:
    import torch
except ImportError:  # pragma: no cover - lightweight CLI / offline CI without torch
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DeepSeek-V4.1-Flash (41f) architecture sizing constants
# ---------------------------------------------------------------------------

DEEPSEEK41_MODEL_NAME = "DeepSeek-V4.1-Flash (41f, 552B total / 16B active)"
DEEPSEEK41_TOTAL_PARAMS_B = 552.0
DEEPSEEK41_ACTIVE_PARAMS_B = 16.0
DEEPSEEK41_MAX_CONTEXT_TOKENS = 1_048_576

# Parameter / storage partition:
#   - ~145B Engram / PLE lookup table stored on NVMe as 150.2 GiB flat table
#   - ~12B GPU-resident trunk (MLA/DSA attn + shared experts + norms + lm_head) + Q8_0 DSpark drafter
#   - ~395B routed MoE experts quantized at 1.75–2.75 bpw (TrellisMX / PRQ / BVT v4)
DEEPSEEK41_ENGRAM_DISK_GIB = 150.2
DEEPSEEK41_ROUTED_MOE_PARAMS_B = 395.0
DEEPSEEK41_NUM_MOE_LAYERS = 60
DEEPSEEK41_EXPERTS_PER_LAYER = 256
DEEPSEEK41_TOTAL_ROUTED_EXPERTS = DEEPSEEK41_NUM_MOE_LAYERS * DEEPSEEK41_EXPERTS_PER_LAYER

# GPU-resident non-expert fixed footprints (GiB)
DEEPSEEK41_TRUNK_VRAM_GIB = 14.50        # MXFP8/BF16 MLA/DSA attn + shared experts + norms + lm_head
DEEPSEEK41_DSPARK_DRAFTER_VRAM_GIB = 1.80  # Q8_0 DSpark speculative drafter
DEEPSEEK41_DEFAULT_MARKOV_MB = 63.0      # Hyperflare #695 GPU-resident DSpark Markov table
DEEPSEEK41_SHADOW_SLOTS_PER_LAYER = 2    # Hyperflare #934 2-slot forecast prefetch ring
DEEPSEEK41_RUNTIME_OVERHEAD_VRAM_GIB = 4.20  # CUDA context + decode/prefill graphs + activations
DEEPSEEK41_MIN_SAFETY_FLOOR_VRAM_GIB = 2.00  # Mandatory free VRAM safety floor

# MLA compressed KV cache footprint (NVFP4 latent 512d + FP8 RoPE 64d + FP8 DSA indexer 64d) * 60 layers
# (512 * 0.5625 + 64 * 1.0 + 64 * 1.0) * 60 = 24,960 bytes/token (24.375 KiB/token)
DEEPSEEK41_KV_BYTES_PER_TOKEN = 24_960
DEEPSEEK41_DEFAULT_KV_POOL_FLOOR_GIB = 10.00  # ~430K NVFP4 MLA tokens (~3.3x 128K concurrent pool)

# Host RAM constants
DEEPSEEK41_HOST_OS_RESERVE_GIB = 12.0    # OS + Python + SGLang process + staging buffers
DEEPSEEK41_DEFAULT_ENGRAM_HOT_CACHE_GIB = 4.0
DEEPSEEK41_FILE_MMAP_WORKING_SET_GIB = 2.0

SUPPORTED_BPW_TIERS: tuple[float, ...] = (1.75, 2.25, 2.65)
VALID_PLE_IO_MODES: tuple[str, ...] = ("auto", "direct", "file", "pinned")

_GIB = float(1024 ** 3)
_MIB = float(1024 ** 2)

# Lazy optional C++ parallel pread/pinned-alloc hooks from qfuse_ext
_EXT_TRIED = False
_QF_PREAD_RANGES_FN = None
_QF_ALLOC_PINNED_U8_FN = None
_QF_PREAD_ENGRAM_DIRECT_FN = None
_LIBC_PREAD_TRIED = False
_LIBC_PREAD_FN = None


def _load_libc_pread():
    """Return a ctypes binding to POSIX ``pread(fd, buf, count, offset)`` for page-aligned ``O_DIRECT`` reads."""
    global _LIBC_PREAD_TRIED, _LIBC_PREAD_FN
    if _LIBC_PREAD_TRIED:
        return _LIBC_PREAD_FN
    _LIBC_PREAD_TRIED = True
    try:
        libc_name = ctypes.util.find_library("c")
        libc = ctypes.CDLL(libc_name, use_errno=True) if libc_name else ctypes.CDLL(None, use_errno=True)
        fn = getattr(libc, "pread64", None) or getattr(libc, "pread", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
            fn.restype = ctypes.c_ssize_t
            _LIBC_PREAD_FN = fn
    except Exception:
        _LIBC_PREAD_FN = None
    return _LIBC_PREAD_FN


def _load_qf_io_ops():
    """Load optional ``qf_pread_ranges_parallel`` / ``qf_alloc_pinned_u8`` from ``qfuse_ext``."""
    global _EXT_TRIED, _QF_PREAD_RANGES_FN, _QF_ALLOC_PINNED_U8_FN, _QF_PREAD_ENGRAM_DIRECT_FN
    if _EXT_TRIED:
        return _QF_PREAD_RANGES_FN, _QF_ALLOC_PINNED_U8_FN
    _EXT_TRIED = True
    if torch is None:
        return None, None
    try:
        from quasar.runtime.moe import _load_ext

        ext = _load_ext()
        if ext is not None:
            _QF_PREAD_RANGES_FN = getattr(ext, "qf_pread_ranges_parallel", None)
            _QF_ALLOC_PINNED_U8_FN = getattr(ext, "qf_alloc_pinned_u8", None)
            _QF_PREAD_ENGRAM_DIRECT_FN = getattr(ext, "qf_pread_engram_direct_into_pinned", None)
    except Exception:
        _QF_PREAD_RANGES_FN = None
        _QF_ALLOC_PINNED_U8_FN = None
        _QF_PREAD_ENGRAM_DIRECT_FN = None
    return _QF_PREAD_RANGES_FN, _QF_ALLOC_PINNED_U8_FN


def _load_qf_engram_direct_op():
    """Load optional ``qf_pread_engram_direct_into_pinned`` zero-copy C++ direct gather op."""
    _load_qf_io_ops()
    return _QF_PREAD_ENGRAM_DIRECT_FN


def _routed_experts_total_gib(expert_bpw: float) -> float:
    """Return total quantized footprint (GiB) of all 395B routed MoE experts at ``expert_bpw``."""
    return (DEEPSEEK41_ROUTED_MOE_PARAMS_B * 1e9 * (expert_bpw / 8.0)) / _GIB


def _shadow_ring_vram_gib(expert_bpw: float, num_slots: int = DEEPSEEK41_SHADOW_SLOTS_PER_LAYER) -> float:
    """Return VRAM (GiB) for the 2-slot temporary forecast prefetch ring across MoE layers."""
    single_expert_gib = _routed_experts_total_gib(expert_bpw) / float(DEEPSEEK41_TOTAL_ROUTED_EXPERTS)
    return single_expert_gib * float(num_slots * DEEPSEEK41_NUM_MOE_LAYERS)


def _kv_pool_vram_gib(context_tokens: int, vram_gb: float) -> float:
    """Size MLA compressed KV pool (GiB) for ``context_tokens`` with concurrent headroom."""
    ctx = max(4096, int(context_tokens))
    raw_ctx_gib = (ctx * DEEPSEEK41_KV_BYTES_PER_TOKEN) / _GIB
    if ctx <= 262_144:
        target = max(DEEPSEEK41_DEFAULT_KV_POOL_FLOOR_GIB, raw_ctx_gib * 1.50)
    else:
        target = max(DEEPSEEK41_DEFAULT_KV_POOL_FLOOR_GIB, raw_ctx_gib * 1.10)
    # Keep KV pool sensible on smaller simulated GPUs without breaking feasibility reporting
    if vram_gb < 48.0:
        return round(min(target, max(raw_ctx_gib, 4.0)), 3)
    return round(target, 3)


def _quant_codec_hint(expert_bpw: float) -> str:
    if expert_bpw <= 1.85:
        return f"TrellisMX / BVT v4 ultra-compact ({expert_bpw:.2f} bpw)"
    if expert_bpw <= 2.40:
        return f"TrellisMX / PRQ / BVT v4 balanced ({expert_bpw:.2f} bpw)"
    return f"PRQ / BVT v4 high-fidelity ({expert_bpw:.2f} bpw)"


def _recommend_bpw_for_budget(
    vram_gb: float,
    host_ram_gb: float,
    context_tokens: int,
    ple_io: str,
    dspark_gpu_markov_mb: float,
    safety_floor_vram_gb: float,
) -> float:
    """Pick the highest-quality supported bpw tier (2.65 -> 2.25 -> 1.75) that fits comfortably."""
    for candidate in (2.65, 2.25, 1.75):
        trial = _compute_plan_internal(
            vram_gb=vram_gb,
            host_ram_gb=host_ram_gb,
            expert_bpw=candidate,
            context_tokens=context_tokens,
            ple_io=ple_io,
            dspark_gpu_markov_mb=dspark_gpu_markov_mb,
            engram_hot_cache_gb=None,
            safety_floor_vram_gb=safety_floor_vram_gb,
            compute_recommendation=False,
        )
        # Prefer a tier with >= 4 GiB free host RAM headroom so the OS & hot cache breathe cleanly
        if trial.feasible and trial.free_host_ram_gib >= 4.0:
            return candidate
    for candidate in (2.25, 1.75):
        trial = _compute_plan_internal(
            vram_gb=vram_gb,
            host_ram_gb=host_ram_gb,
            expert_bpw=candidate,
            context_tokens=context_tokens,
            ple_io=ple_io,
            dspark_gpu_markov_mb=dspark_gpu_markov_mb,
            engram_hot_cache_gb=0.0,
            safety_floor_vram_gb=safety_floor_vram_gb,
            compute_recommendation=False,
        )
        if trial.feasible:
            return candidate
    return 1.75


@dataclasses.dataclass(frozen=True)
class DeepSeek41PlacementPlan:
    """Exact single-GPU VRAM, Host-RAM, and Direct-NVMe placement plan for DeepSeek-V4.1-Flash."""

    model_name: str
    vram_gb: float
    host_ram_gb: float
    expert_bpw: float
    context_tokens: int
    ple_io: str
    dspark_gpu_markov_mb: float

    # VRAM breakdown (GiB)
    engram_vram_gib: float
    trunk_vram_gib: float
    dspark_drafter_vram_gib: float
    dspark_markov_vram_gib: float
    shadow_slots_vram_gib: float
    kv_cache_vram_gib: float
    runtime_overhead_vram_gib: float
    safety_floor_vram_gib: float
    resident_experts_vram_gib: float
    total_allocated_vram_gib: float
    free_vram_gib: float

    # Routed MoE expert placement
    total_experts_gib: float
    resident_ratio: float
    resident_expert_count: int
    total_expert_count: int
    spilled_experts_ram_gib: float

    # Host RAM & NVMe Engram breakdown (GiB)
    engram_table_disk_gib: float
    engram_mandatory_ram_gib: float
    engram_hot_cache_gib: float
    host_os_reserve_gib: float
    total_mandatory_ram_gib: float
    total_planned_ram_gib: float
    free_host_ram_gib: float

    # Feasibility & recommendations
    feasible: bool
    vram_feasible: bool
    ram_feasible: bool
    recommended_bpw: float
    quant_codec_hint: str
    warnings: tuple[str, ...] = ()

    @property
    def kv_pool_tokens_est(self) -> int:
        """Estimated NVFP4-latent MLA KV token capacity in the allocated KV pool."""
        return int((self.kv_cache_vram_gib * _GIB) // DEEPSEEK41_KV_BYTES_PER_TOKEN)


def _compute_plan_internal(
    *,
    vram_gb: float,
    host_ram_gb: float,
    expert_bpw: float,
    context_tokens: int,
    ple_io: str,
    dspark_gpu_markov_mb: float,
    engram_hot_cache_gb: Optional[float],
    safety_floor_vram_gb: float,
    compute_recommendation: bool,
) -> DeepSeek41PlacementPlan:
    ple_io_norm = (ple_io or "direct").strip().lower()
    if ple_io_norm not in VALID_PLE_IO_MODES:
        raise ValueError(
            f"Unsupported ple_io={ple_io!r}; expected one of {VALID_PLE_IO_MODES}"
        )
    resolved_ple_io = "direct" if ple_io_norm == "auto" else ple_io_norm

    bpw = float(expert_bpw)
    if not (1.0 <= bpw <= 8.0):
        raise ValueError(f"expert_bpw must be within [1.0, 8.0], got {bpw}")

    vram_total = float(vram_gb)
    ram_total = float(host_ram_gb)
    ctx = max(4096, int(context_tokens))
    markov_mb = max(0.0, float(dspark_gpu_markov_mb))
    safety_floor = max(DEEPSEEK41_MIN_SAFETY_FLOOR_VRAM_GIB, float(safety_floor_vram_gb))

    warnings: list[str] = []
    if ctx > DEEPSEEK41_MAX_CONTEXT_TOKENS:
        warnings.append(
            f"Requested context_tokens={ctx} exceeds native 1M ({DEEPSEEK41_MAX_CONTEXT_TOKENS}); "
            "requires YaRN/long-RoPE scaling."
        )

    # 1. Fixed GPU-resident components (Engram stays off-GPU at 0.0 GiB VRAM)
    engram_vram = 0.0
    trunk_vram = DEEPSEEK41_TRUNK_VRAM_GIB
    drafter_vram = DEEPSEEK41_DSPARK_DRAFTER_VRAM_GIB
    markov_vram = round(markov_mb / 1024.0, 4)
    shadow_vram = round(_shadow_ring_vram_gib(bpw), 3)
    kv_vram = _kv_pool_vram_gib(ctx, vram_total)
    runtime_vram = DEEPSEEK41_RUNTIME_OVERHEAD_VRAM_GIB

    fixed_non_expert_vram = (
        engram_vram
        + trunk_vram
        + drafter_vram
        + markov_vram
        + shadow_vram
        + kv_vram
        + runtime_vram
    )

    # 2. Partition remaining VRAM to Hot Resident Routed Experts while preserving safety_floor
    total_experts_gib = round(_routed_experts_total_gib(bpw), 2)
    available_for_experts = vram_total - fixed_non_expert_vram - safety_floor
    if available_for_experts <= 0.0:
        resident_experts_vram = 0.0
        vram_feasible = False
        warnings.append(
            f"VRAM {vram_total:.1f} GiB cannot host the GPU-resident trunk + KV pool + "
            f"{safety_floor:.1f} GiB safety floor ({fixed_non_expert_vram + safety_floor:.2f} GiB required)."
        )
    else:
        resident_experts_vram = round(min(total_experts_gib, available_for_experts), 2)
        vram_feasible = True

    total_allocated_vram = round(fixed_non_expert_vram + resident_experts_vram, 2)
    free_vram = round(max(0.0, vram_total - total_allocated_vram), 2)
    if vram_feasible and free_vram < safety_floor - 0.02:
        vram_feasible = False
        warnings.append(
            f"Free VRAM {free_vram:.2f} GiB fell below mandatory {safety_floor:.2f} GiB safety floor."
        )

    resident_ratio = (
        min(1.0, max(0.0, resident_experts_vram / total_experts_gib))
        if total_experts_gib > 0.0
        else 0.0
    )
    resident_expert_count = int(round(resident_ratio * DEEPSEEK41_TOTAL_ROUTED_EXPERTS))
    spilled_experts_ram = round(max(0.0, total_experts_gib - resident_experts_vram), 2)

    if vram_feasible and resident_ratio < 0.25:
        vram_feasible = False
        warnings.append(
            f"Only {resident_ratio * 100.0:.1f}% of routed experts fit in VRAM ({resident_experts_vram:.1f} GiB); "
            "PCIe cold-expert thrashing will dominate decode latency (needs >= 80–96 GB VRAM or lower bpw)."
        )
    elif vram_feasible and resident_ratio < 0.45:
        warnings.append(
            f"Moderate GPU expert residency ({resident_ratio * 100.0:.1f}%); consider lower bpw or smaller context for higher decode speed."
        )

    # 3. Host RAM placement (cold experts + Engram I/O mode + optional hot-row LRU cache)
    if resolved_ple_io == "direct":
        engram_mandatory_ram = 0.0
    elif resolved_ple_io == "file":
        engram_mandatory_ram = DEEPSEEK41_FILE_MMAP_WORKING_SET_GIB
    else:  # pinned
        engram_mandatory_ram = DEEPSEEK41_ENGRAM_DISK_GIB

    host_os_reserve = DEEPSEEK41_HOST_OS_RESERVE_GIB
    total_mandatory_ram = round(host_os_reserve + spilled_experts_ram + engram_mandatory_ram, 2)
    ram_headroom_after_mandatory = ram_total - total_mandatory_ram

    if engram_hot_cache_gb is not None:
        hot_cache_gib = max(0.0, float(engram_hot_cache_gb))
    elif resolved_ple_io == "direct":
        # Auto-size optional LRU hot-row cache without turning a feasible 64 GB host infeasible
        if ram_headroom_after_mandatory >= 36.0:
            hot_cache_gib = min(16.0, round(ram_headroom_after_mandatory * 0.15, 1))
        elif ram_headroom_after_mandatory >= DEEPSEEK41_DEFAULT_ENGRAM_HOT_CACHE_GIB + 4.0:
            hot_cache_gib = DEEPSEEK41_DEFAULT_ENGRAM_HOT_CACHE_GIB
        elif ram_headroom_after_mandatory >= 3.0:
            hot_cache_gib = round(min(2.0, ram_headroom_after_mandatory - 2.0), 1)
        else:
            hot_cache_gib = 0.0
    else:
        hot_cache_gib = 0.0

    total_planned_ram = round(total_mandatory_ram + hot_cache_gib, 2)
    free_host_ram = round(ram_total - total_planned_ram, 2)
    ram_feasible = total_mandatory_ram <= ram_total and free_host_ram >= 0.0

    if not ram_feasible:
        shortfall = round(total_planned_ram - ram_total, 1)
        if resolved_ple_io == "pinned":
            warnings.append(
                f"ple_io='pinned' pins the {DEEPSEEK41_ENGRAM_DISK_GIB:.1f} GiB Engram table in RAM "
                f"(short by {shortfall:.1f} GiB on {ram_total:.0f} GiB host); switch to --ple-io direct."
            )
        else:
            warnings.append(
                f"Host RAM {ram_total:.1f} GiB is short by {shortfall:.1f} GiB for {bpw:.2f} bpw "
                f"(cold experts={spilled_experts_ram:.1f} GiB + OS reserve={host_os_reserve:.1f} GiB); "
                "use a lower bpw tier (e.g. 1.75 bpw) or upgrade host RAM."
            )
    elif free_host_ram < 8.0:
        warnings.append(
            f"Tight Host RAM margin ({free_host_ram:.1f} GiB free after {total_planned_ram:.1f} GiB planned); "
            "keep Engram hot-row cache <= 2 GiB and avoid concurrent host workloads."
        )

    feasible = vram_feasible and ram_feasible

    if compute_recommendation:
        rec_bpw = _recommend_bpw_for_budget(
            vram_gb=vram_total,
            host_ram_gb=ram_total,
            context_tokens=ctx,
            ple_io=resolved_ple_io,
            dspark_gpu_markov_mb=markov_mb,
            safety_floor_vram_gb=safety_floor,
        )
    else:
        rec_bpw = bpw

    return DeepSeek41PlacementPlan(
        model_name=DEEPSEEK41_MODEL_NAME,
        vram_gb=vram_total,
        host_ram_gb=ram_total,
        expert_bpw=bpw,
        context_tokens=ctx,
        ple_io=resolved_ple_io,
        dspark_gpu_markov_mb=markov_mb,
        engram_vram_gib=engram_vram,
        trunk_vram_gib=trunk_vram,
        dspark_drafter_vram_gib=drafter_vram,
        dspark_markov_vram_gib=markov_vram,
        shadow_slots_vram_gib=shadow_vram,
        kv_cache_vram_gib=kv_vram,
        runtime_overhead_vram_gib=runtime_vram,
        safety_floor_vram_gib=safety_floor,
        resident_experts_vram_gib=resident_experts_vram,
        total_allocated_vram_gib=total_allocated_vram,
        free_vram_gib=free_vram,
        total_experts_gib=total_experts_gib,
        resident_ratio=round(resident_ratio, 4),
        resident_expert_count=resident_expert_count,
        total_expert_count=DEEPSEEK41_TOTAL_ROUTED_EXPERTS,
        spilled_experts_ram_gib=spilled_experts_ram,
        engram_table_disk_gib=DEEPSEEK41_ENGRAM_DISK_GIB,
        engram_mandatory_ram_gib=engram_mandatory_ram,
        engram_hot_cache_gib=round(hot_cache_gib, 2),
        host_os_reserve_gib=host_os_reserve,
        total_mandatory_ram_gib=total_mandatory_ram,
        total_planned_ram_gib=total_planned_ram,
        free_host_ram_gib=free_host_ram,
        feasible=feasible,
        vram_feasible=vram_feasible,
        ram_feasible=ram_feasible,
        recommended_bpw=rec_bpw,
        quant_codec_hint=_quant_codec_hint(bpw),
        warnings=tuple(warnings),
    )


def plan_deepseek41_single_gpu(
    vram_gb: float = 96.0,
    host_ram_gb: float = 128.0,
    expert_bpw: float = 2.25,
    context_tokens: int = 131072,
    ple_io: str = "direct",
    dspark_gpu_markov_mb: float = 63.0,
    *,
    engram_hot_cache_gb: Optional[float] = None,
    safety_floor_vram_gb: float = DEEPSEEK41_MIN_SAFETY_FLOOR_VRAM_GIB,
) -> DeepSeek41PlacementPlan:
    """Compute exact 1x GPU VRAM + Host-RAM + Direct-NVMe Engram placement for DeepSeek-V4.1-Flash.

    Args:
        vram_gb: Effective GPU VRAM in GiB (default ``96.0`` for 1x RTX PRO 6000 Blackwell).
        host_ram_gb: System Host RAM in GiB (e.g. ``64.0``, ``128.0``, ``192.0``, ``256.0``).
        expert_bpw: Average bits-per-weight for routed MoE experts (e.g. ``1.75``, ``2.25``, ``2.65``).
        context_tokens: Target single-sequence context length (e.g. ``131072`` or ``1048576``).
        ple_io: Engram/PLE I/O backend (``"direct"``, ``"file"``, ``"pinned"``, or ``"auto"``).
        dspark_gpu_markov_mb: GPU-resident DSpark Markov table size in MiB (default ``63.0``).
        engram_hot_cache_gb: Optional override for Host-RAM LRU hot-row cache in GiB.
        safety_floor_vram_gb: Minimum reserved free VRAM safety floor in GiB (clamped ``>= 2.0``).

    Returns:
        Frozen :class:`DeepSeek41PlacementPlan` with exact GiB breakdown and feasibility verdict.
    """
    return _compute_plan_internal(
        vram_gb=vram_gb,
        host_ram_gb=host_ram_gb,
        expert_bpw=expert_bpw,
        context_tokens=context_tokens,
        ple_io=ple_io,
        dspark_gpu_markov_mb=dspark_gpu_markov_mb,
        engram_hot_cache_gb=engram_hot_cache_gb,
        safety_floor_vram_gb=safety_floor_vram_gb,
        compute_recommendation=True,
    )


def format_deepseek41_doctor_section(
    vram_gb: float = 96.0,
    host_ram_gb: float = 128.0,
    expert_bpw: Optional[float] = None,
    context_tokens: int = 131072,
    ple_io: str = "direct",
) -> str:
    """Format a compact 4-6 line feasibility summary for ``quasar doctor --plan-41f``."""
    probe = plan_deepseek41_single_gpu(
        vram_gb=vram_gb,
        host_ram_gb=host_ram_gb,
        expert_bpw=expert_bpw if expert_bpw is not None else 2.25,
        context_tokens=context_tokens,
        ple_io=ple_io,
    )
    plan = (
        probe
        if expert_bpw is not None
        else plan_deepseek41_single_gpu(
            vram_gb=vram_gb,
            host_ram_gb=host_ram_gb,
            expert_bpw=probe.recommended_bpw,
            context_tokens=context_tokens,
            ple_io=ple_io,
        )
    )
    badge = "FIT " if plan.feasible else "NO  "
    tier_summaries: list[str] = []
    for bpw in SUPPORTED_BPW_TIERS:
        t = plan_deepseek41_single_gpu(
            vram_gb=vram_gb,
            host_ram_gb=host_ram_gb,
            expert_bpw=bpw,
            context_tokens=context_tokens,
            ple_io=ple_io,
        )
        mark = "OK" if t.feasible else "NO"
        tier_summaries.append(
            f"{bpw:.2f}bpw={mark}({t.resident_ratio * 100.0:.0f}% GPU, {t.spilled_experts_ram_gib:.1f}G cold)"
        )
    lines = [
        f"\nDeepSeek-V4.1-Flash (552B/16B) 1x {vram_gb:.0f} GB Feasibility (ple_io={plan.ple_io}, ctx={plan.context_tokens // 1024}K):",
        (
            f"  [{badge}] Selected {plan.expert_bpw:.2f} bpw ({plan.quant_codec_hint}) | "
            f"VRAM={plan.total_allocated_vram_gib:.1f}/{plan.vram_gb:.1f} GiB (free={plan.free_vram_gib:.1f} GiB >= {plan.safety_floor_vram_gib:.1f} GiB floor)"
        ),
        (
            f"         VRAM split: trunk={plan.trunk_vram_gib:.1f}G + drafter={plan.dspark_drafter_vram_gib:.1f}G "
            f"+ markov={plan.dspark_gpu_markov_mb:.0f}M + 2-slot={plan.shadow_slots_vram_gib:.2f}G "
            f"+ KV={plan.kv_cache_vram_gib:.1f}G (~{plan.kv_pool_tokens_est // 1000}K tok) "
            f"+ hot_experts={plan.resident_experts_vram_gib:.1f}G ({plan.resident_ratio * 100.0:.1f}%)"
        ),
        (
            f"         Host RAM  : {plan.total_planned_ram_gib:.1f}/{plan.host_ram_gb:.1f} GiB "
            f"(cold_experts={plan.spilled_experts_ram_gib:.1f}G + engram_mandatory={plan.engram_mandatory_ram_gib:.1f}G "
            f"+ hot_cache={plan.engram_hot_cache_gib:.1f}G + OS={plan.host_os_reserve_gib:.0f}G; "
            f"NVMe Engram={plan.engram_table_disk_gib:.1f}G)"
        ),
        f"         Tiers     : {' | '.join(tier_summaries)} (recommended={plan.recommended_bpw:.2f} bpw)",
    ]
    for w in plan.warnings:
        lines.append(f"         !  {w}")
    return "\n".join(lines)


def format_deepseek41_placement_matrix(
    vram_gb: float = 96.0,
    bpw_tiers: Sequence[float] = SUPPORTED_BPW_TIERS,
    host_ram_tiers: Sequence[float] = (64.0, 128.0, 192.0, 256.0),
    context_tokens: int = 131072,
    ple_io: str = "direct",
) -> str:
    """Render an ASCII placement matrix across ``bpw_tiers`` x ``host_ram_tiers``."""
    lines = [
        f"DeepSeek-V4.1-Flash (41f, 552B/16B) Placement Matrix — 1x {vram_gb:.0f} GB GPU, ctx={context_tokens // 1024}K, ple_io={ple_io}",
        f"  Engram/PLE table: {DEEPSEEK41_ENGRAM_DISK_GIB:.1f} GiB on NVMe (0.0 GiB VRAM, 0.0 GiB mandatory RAM in direct mode)",
        f"  GPU-resident fixed: trunk={DEEPSEEK41_TRUNK_VRAM_GIB:.1f} GiB + Q8_0 drafter={DEEPSEEK41_DSPARK_DRAFTER_VRAM_GIB:.1f} GiB + Markov={DEEPSEEK41_DEFAULT_MARKOV_MB:.0f} MiB + 2-slot ring + KV + >=2.0 GiB free floor",
        "",
        "  BPW  | Host RAM | Status | GPU Hot Experts      | Cold RAM | Hot Cache | Mandatory RAM | Free VRAM | Rec BPW",
        "  -----+----------+--------+----------------------+----------+-----------+---------------+-----------+--------",
    ]
    for bpw in bpw_tiers:
        for ram in host_ram_tiers:
            p = plan_deepseek41_single_gpu(
                vram_gb=vram_gb,
                host_ram_gb=ram,
                expert_bpw=bpw,
                context_tokens=context_tokens,
                ple_io=ple_io,
            )
            status = "FIT" if p.feasible else "NO "
            lines.append(
                f"  {bpw:4.2f} | {ram:5.0f} GB |  {status}   | "
                f"{p.resident_experts_vram_gib:5.1f}G ({p.resident_ratio * 100.0:5.1f}% res) | "
                f"{p.spilled_experts_ram_gib:6.1f} G | {p.engram_hot_cache_gib:7.1f} G | "
                f"{p.total_mandatory_ram_gib:11.1f} G | {p.free_vram_gib:7.1f} G |  {p.recommended_bpw:4.2f}"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Direct-NVMe Engram / PLE Row-Gathering Reader
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class EngramReaderStats:
    """Telemetry counters for :class:`DirectNvmeEngramReader`."""

    total_rows_requested: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    dedup_hits: int = 0
    disk_reads: int = 0
    bytes_read_from_disk: int = 0
    direct_io_active: bool = False
    used_cpp_pread: bool = False


class DirectNvmeEngramReader:
    """Direct-NVMe row-gathering reader for flat ``.engram.bin`` / ``.ple.bin`` tables.

    Features:
      - ``os.O_RDONLY`` with optional ``os.O_DIRECT`` aligned-buffer fallback (transparently
        falls back to buffered ``os.pread`` on platforms/filesystems without ``O_DIRECT``).
      - Uses ``qfuse_ext.qf_pread_ranges_parallel`` when compiled and ``torch`` is available
        for GIL-free C++ multi-threaded ``pread()`` gathers directly into pinned RAM.
      - Deduplicates repeated row IDs within a batch and coalesces contiguous missed rows
        into sequential disk extents before reading.
      - Thread-safe bounded LRU hot-row cache in host RAM (e.g. 4 GiB optional) so high-
        frequency vocabulary / Engram entries stay zero-I/O while cold rows stream from NVMe.
      - Returns a contiguous pinned/CPU ``torch.Tensor`` (or ``bytearray`` when ``torch`` is
        unavailable) ready for ``non_blocking=True`` H2D transfer.
    """

    def __init__(
        self,
        path: str,
        *,
        row_bytes: int,
        num_rows: Optional[int] = None,
        header_bytes: int = 0,
        max_cache_bytes: int = 0,
        use_direct_io: bool = False,
        block_size: int = 4096,
        num_threads: int = 8,
        merge_gap_bytes: int = 4096,
    ) -> None:
        if row_bytes <= 0:
            raise ValueError(f"row_bytes must be positive, got {row_bytes}")
        if header_bytes < 0:
            raise ValueError(f"header_bytes must be >= 0, got {header_bytes}")
        if block_size <= 0 or (block_size & (block_size - 1)) != 0:
            raise ValueError(f"block_size must be a power of 2, got {block_size}")

        self.path = os.path.abspath(path)
        self.row_bytes = int(row_bytes)
        self.header_bytes = int(header_bytes)
        self.block_size = int(block_size)
        self.num_threads = max(1, int(num_threads))
        self.merge_gap_bytes = max(0, int(merge_gap_bytes))
        self.max_cache_bytes = max(0, int(max_cache_bytes))
        self.max_cache_rows = self.max_cache_bytes // self.row_bytes if self.max_cache_bytes > 0 else 0

        self._lock = threading.RLock()
        self._closed = False
        self._cache: collections.OrderedDict[int, bytes] = collections.OrderedDict()
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=self.num_threads, thread_name_prefix="quasar-engram-io"
            )
            if self.num_threads > 1
            else None
        )

        # Open descriptor (attempt O_DIRECT if requested & supported by OS/FS)
        o_direct = getattr(os, "O_DIRECT", 0)
        direct_active = False
        fd = -1
        if use_direct_io and o_direct:
            try:
                fd = os.open(self.path, os.O_RDONLY | o_direct)
                direct_active = True
            except OSError:
                fd = -1
                direct_active = False
        if fd < 0:
            fd = os.open(self.path, os.O_RDONLY)
            direct_active = False

        self._fd = fd
        self._direct_io_active = direct_active
        self.file_size = os.fstat(self._fd).st_size
        if self.file_size < self.header_bytes:
            self.close()
            raise ValueError(
                f"File {self.path!r} size {self.file_size} is smaller than header_bytes={self.header_bytes}"
            )
        inferred_rows = (self.file_size - self.header_bytes) // self.row_bytes
        if num_rows is None:
            self.num_rows = inferred_rows
        else:
            if num_rows < 0 or num_rows > inferred_rows:
                self.close()
                raise ValueError(
                    f"num_rows={num_rows} exceeds file capacity ({inferred_rows} rows of {self.row_bytes} B)"
                )
            self.num_rows = int(num_rows)

        self.stats = EngramReaderStats(direct_io_active=self._direct_io_active)

    def __enter__(self) -> DirectNvmeEngramReader:
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None
            if self._fd >= 0:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = -1

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    @property
    def cached_rows(self) -> int:
        with self._lock:
            return len(self._cache)

    @property
    def cached_bytes(self) -> int:
        with self._lock:
            return len(self._cache) * self.row_bytes

    def _pread_aligned_direct(self, file_off: int, length: int) -> bytes:
        """Read ``[file_off, file_off + length)`` using a page-aligned ``mmap`` buffer for ``O_DIRECT``."""
        bs = self.block_size
        aligned_start = (file_off // bs) * bs
        head_pad = file_off - aligned_start
        aligned_end = ((file_off + length + bs - 1) // bs) * bs
        aligned_len = aligned_end - aligned_start
        libc_pread = _load_libc_pread()
        buf = mmap.mmap(-1, aligned_len)
        try:
            if libc_pread is not None:
                c_buf = (ctypes.c_char * aligned_len).from_buffer(buf)
                try:
                    total = 0
                    base_addr = ctypes.addressof(c_buf)
                    while total < aligned_len:
                        nread = libc_pread(
                            self._fd,
                            ctypes.c_void_p(base_addr + total),
                            aligned_len - total,
                            aligned_start + total,
                        )
                        if nread < 0:
                            err = ctypes.get_errno()
                            raise OSError(err, os.strerror(err))
                        if nread == 0:
                            break
                        total += int(nread)
                finally:
                    del c_buf
                if total < head_pad + length:
                    raise EOFError(
                        f"Short direct read at offset={file_off}, len={length}: got {total} bytes"
                    )
                return bytes(buf[head_pad : head_pad + length])
            data = os.pread(self._fd, aligned_len, aligned_start)
            if len(data) < head_pad + length:
                raise EOFError(
                    f"Short direct read at offset={file_off}, len={length}: got {len(data)} bytes"
                )
            return data[head_pad : head_pad + length]
        except OSError:
            # Re-open without O_DIRECT if filesystem/kernel rejects direct I/O
            with self._lock:
                if self._direct_io_active and not self._closed:
                    old_fd = self._fd
                    self._fd = os.open(self.path, os.O_RDONLY)
                    self._direct_io_active = False
                    self.stats.direct_io_active = False
                    try:
                        os.close(old_fd)
                    except OSError:
                        pass
            return self._pread_exact(file_off, length)
        finally:
            buf.close()

    def _pread_exact(self, file_off: int, length: int) -> bytes:
        chunks: list[bytes] = []
        remaining = length
        pos = file_off
        while remaining > 0:
            chunk = os.pread(self._fd, remaining, pos)
            if not chunk:
                raise EOFError(
                    f"Unexpected EOF reading {self.path!r} at offset={pos} (needed {remaining} more bytes)"
                )
            chunks.append(chunk)
            pos += len(chunk)
            remaining -= len(chunk)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def _read_extent(self, file_off: int, length: int) -> bytes:
        if self._direct_io_active:
            return self._pread_aligned_direct(file_off, length)
        return self._pread_exact(file_off, length)

    def _coalesce_rows(self, sorted_unique_rows: list[int]) -> list[tuple[int, int, list[int]]]:
        """Coalesce contiguous row IDs into ``(file_offset, byte_length, row_id_list)`` extents."""
        extents: list[tuple[int, int, list[int]]] = []
        if not sorted_unique_rows:
            return extents
        run_start = sorted_unique_rows[0]
        run_rows = [run_start]
        prev = run_start
        for rid in sorted_unique_rows[1:]:
            if rid == prev + 1:
                run_rows.append(rid)
            else:
                extents.append(
                    (
                        self.header_bytes + run_start * self.row_bytes,
                        len(run_rows) * self.row_bytes,
                        run_rows,
                    )
                )
                run_start = rid
                run_rows = [rid]
            prev = rid
        extents.append(
            (
                self.header_bytes + run_start * self.row_bytes,
                len(run_rows) * self.row_bytes,
                run_rows,
            )
        )
        return extents

    def _fetch_missed_rows(self, missed_sorted: list[int]) -> dict[int, bytes]:
        """Fetch sorted unique missed row IDs using C++ parallel pread or threaded os.pread."""
        if not missed_sorted:
            return {}
        extents = self._coalesce_rows(missed_sorted)
        total_bytes = sum(ext_len for _, ext_len, _ in extents)

        # Fast path: C++ GIL-free parallel pread via qfuse_ext when available & not O_DIRECT
        pread_fn, alloc_pinned_fn = _load_qf_io_ops()
        if pread_fn is not None and torch is not None and not self._direct_io_active:
            try:
                staging = (
                    alloc_pinned_fn(total_bytes)
                    if alloc_pinned_fn is not None
                    else torch.empty(total_bytes, dtype=torch.uint8)
                )
                file_offsets: list[int] = []
                dst_offsets: list[int] = []
                lengths: list[int] = []
                cur = 0
                for foff, flen, _ in extents:
                    file_offsets.append(foff)
                    dst_offsets.append(cur)
                    lengths.append(flen)
                    cur += flen
                pread_fn(self.path, staging, file_offsets, dst_offsets, lengths, self.num_threads)
                raw = staging.numpy().tobytes()
                fetched: dict[int, bytes] = {}
                cur = 0
                rb = self.row_bytes
                for _, _, rids in extents:
                    for rid in rids:
                        fetched[rid] = raw[cur : cur + rb]
                        cur += rb
                with self._lock:
                    self.stats.disk_reads += len(extents)
                    self.stats.bytes_read_from_disk += total_bytes
                    self.stats.used_cpp_pread = True
                return fetched
            except Exception as exc:
                logger.debug("qf_pread_ranges_parallel fallback to os.pread: %s", exc)

        # Portable multi-threaded os.pread path
        fetched_rows: dict[int, bytes] = {}
        rb = self.row_bytes
        if len(extents) == 1 or self._pool is None:
            blobs = [self._read_extent(foff, flen) for foff, flen, _ in extents]
        else:
            futures = [
                self._pool.submit(self._read_extent, foff, flen)
                for foff, flen, _ in extents
            ]
            blobs = [f.result() for f in futures]

        for (_, _, rids), blob in zip(extents, blobs):
            for idx, rid in enumerate(rids):
                start = idx * rb
                fetched_rows[rid] = blob[start : start + rb]

        with self._lock:
            self.stats.disk_reads += len(extents)
            self.stats.bytes_read_from_disk += total_bytes
        return fetched_rows

    def _alloc_output_buffer(self, num_out_rows: int, *, pin_memory: bool) -> Any:
        total_bytes = num_out_rows * self.row_bytes
        if torch is None:
            return bytearray(total_bytes)
        if total_bytes == 0:
            return torch.empty((0, self.row_bytes), dtype=torch.uint8)
        if pin_memory:
            _, alloc_pinned_fn = _load_qf_io_ops()
            if alloc_pinned_fn is not None:
                try:
                    return alloc_pinned_fn(total_bytes).view(num_out_rows, self.row_bytes)
                except Exception:
                    pass
            try:
                return torch.empty((num_out_rows, self.row_bytes), dtype=torch.uint8, pin_memory=True)
            except Exception:
                pass
        return torch.empty((num_out_rows, self.row_bytes), dtype=torch.uint8)

    def gather_rows_bytes(self, row_ids: Sequence[int]) -> bytearray:
        """Thread-safe batch row gather returning a contiguous ``bytearray`` of ``len(row_ids) * row_bytes``."""
        if self._closed:
            raise RuntimeError("DirectNvmeEngramReader is closed")
        n = len(row_ids)
        if n == 0:
            return bytearray()

        ids = [int(r) for r in row_ids]
        for rid in ids:
            if rid < 0 or rid >= self.num_rows:
                raise IndexError(f"Engram row_id {rid} out of bounds [0, {self.num_rows})")

        resolved: dict[int, bytes] = {}
        missed_set: set[int] = set()
        hits = 0
        dedup = 0

        with self._lock:
            self.stats.total_rows_requested += n
            for rid in ids:
                if rid in resolved:
                    dedup += 1
                    continue
                cached = self._cache.get(rid)
                if cached is not None:
                    self._cache.move_to_end(rid)
                    resolved[rid] = cached
                    hits += 1
                else:
                    if rid in missed_set:
                        dedup += 1
                    else:
                        missed_set.add(rid)
            self.stats.cache_hits += hits
            self.stats.cache_misses += len(missed_set)
            self.stats.dedup_hits += dedup

        if missed_set:
            fetched = self._fetch_missed_rows(sorted(missed_set))
            resolved.update(fetched)
            if self.max_cache_rows > 0:
                with self._lock:
                    for rid, blob in fetched.items():
                        self._cache[rid] = blob
                        self._cache.move_to_end(rid)
                    while len(self._cache) > self.max_cache_rows:
                        self._cache.popitem(last=False)

        rb = self.row_bytes
        out = bytearray(n * rb)
        for i, rid in enumerate(ids):
            start = i * rb
            out[start : start + rb] = resolved[rid]
        return out

    def _view_output_dtype(self, buf: Any, n: int, dtype: Any) -> Any:
        if dtype is not None and torch is not None:
            elem_size = torch.tensor([], dtype=dtype).element_size()
            if self.row_bytes % elem_size != 0:
                raise ValueError(
                    f"row_bytes={self.row_bytes} is not divisible by dtype {dtype} element_size={elem_size}"
                )
            return buf.view(dtype).view(n, self.row_bytes // elem_size)
        return buf

    def _gather_rows_cpp_direct(
        self,
        row_ids: Sequence[int],
        *,
        pin_memory: bool,
        dtype: Any,
        direct_fn: Any,
    ) -> Any:
        """Zero-copy C++ multi-threaded O_DIRECT gather directly into pinned ``[N, row_bytes]``."""
        if self._closed:
            raise RuntimeError("DirectNvmeEngramReader is closed")
        n = len(row_ids)
        buf = self._alloc_output_buffer(n, pin_memory=pin_memory)
        if n == 0:
            return self._view_output_dtype(buf, 0, dtype)

        ids = [int(r) for r in row_ids]
        for rid in ids:
            if rid < 0 or rid >= self.num_rows:
                raise IndexError(f"Engram row_id {rid} out of bounds [0, {self.num_rows})")

        # Fast path when LRU cache is disabled: zero intermediate buffers or Python copies.
        if self.max_cache_rows == 0:
            idx_t = torch.tensor(ids, dtype=torch.int64)
            bytes_read = int(
                direct_fn(
                    self._fd,
                    idx_t,
                    self.row_bytes,
                    self.header_bytes,
                    buf,
                    self._direct_io_active,
                    self.num_threads,
                    self.merge_gap_bytes,
                )
            )
            unique_count = len(set(ids))
            with self._lock:
                self.stats.total_rows_requested += n
                self.stats.cache_misses += unique_count
                self.stats.dedup_hits += n - unique_count
                self.stats.disk_reads += 1
                self.stats.bytes_read_from_disk += bytes_read
                self.stats.used_cpp_pread = True
            return self._view_output_dtype(buf, n, dtype)

        # Bounded LRU cache enabled: partition hits vs unique misses before C++ direct gather.
        resolved_hits: dict[int, bytes] = {}
        missed_unique: list[int] = []
        missed_first_pos: dict[int, int] = {}
        hits = 0
        dedup = 0
        with self._lock:
            for pos, rid in enumerate(ids):
                if rid in resolved_hits:
                    dedup += 1
                    continue
                cached = self._cache.get(rid)
                if cached is not None:
                    self._cache.move_to_end(rid)
                    resolved_hits[rid] = cached
                    hits += 1
                elif rid in missed_first_pos:
                    dedup += 1
                else:
                    missed_first_pos[rid] = pos
                    missed_unique.append(rid)

        bytes_read = 0
        if not missed_unique:
            # 100% LRU cache hit: zero disk I/O
            for i, rid in enumerate(ids):
                src = torch.frombuffer(bytearray(resolved_hits[rid]), dtype=torch.uint8)
                buf[i].copy_(src, non_blocking=False)
            with self._lock:
                self.stats.total_rows_requested += n
                self.stats.cache_hits += hits
                self.stats.dedup_hits += dedup
                self.stats.used_cpp_pread = True
            return self._view_output_dtype(buf, n, dtype)

        if hits == 0:
            # 100% cache miss: gather directly into final pinned output buffer with 0 extra copies!
            idx_t = torch.tensor(ids, dtype=torch.int64)
            bytes_read = int(
                direct_fn(
                    self._fd,
                    idx_t,
                    self.row_bytes,
                    self.header_bytes,
                    buf,
                    self._direct_io_active,
                    self.num_threads,
                    self.merge_gap_bytes,
                )
            )
            with self._lock:
                for rid in missed_unique:
                    pos = missed_first_pos[rid]
                    self._cache[rid] = buf[pos].numpy().tobytes()
                    self._cache.move_to_end(rid)
                while len(self._cache) > self.max_cache_rows:
                    self._cache.popitem(last=False)
                self.stats.total_rows_requested += n
                self.stats.cache_misses += len(missed_unique)
                self.stats.dedup_hits += dedup
                self.stats.disk_reads += 1
                self.stats.bytes_read_from_disk += bytes_read
                self.stats.used_cpp_pread = True
            return self._view_output_dtype(buf, n, dtype)

        # Mixed cache hits + misses: gather all unique misses via C++ direct pread into compact staging
        miss_idx_t = torch.tensor(missed_unique, dtype=torch.int64)
        miss_buf = torch.empty((len(missed_unique), self.row_bytes), dtype=torch.uint8)
        bytes_read = int(
            direct_fn(
                self._fd,
                miss_idx_t,
                self.row_bytes,
                self.header_bytes,
                miss_buf,
                self._direct_io_active,
                self.num_threads,
                self.merge_gap_bytes,
            )
        )
        miss_pos_map = {rid: idx for idx, rid in enumerate(missed_unique)}
        for i, rid in enumerate(ids):
            m_idx = miss_pos_map.get(rid)
            if m_idx is not None:
                buf[i].copy_(miss_buf[m_idx], non_blocking=False)
            else:
                src = torch.frombuffer(bytearray(resolved_hits[rid]), dtype=torch.uint8)
                buf[i].copy_(src, non_blocking=False)
        with self._lock:
            for m_idx, rid in enumerate(missed_unique):
                self._cache[rid] = miss_buf[m_idx].numpy().tobytes()
                self._cache.move_to_end(rid)
            while len(self._cache) > self.max_cache_rows:
                self._cache.popitem(last=False)
            self.stats.total_rows_requested += n
            self.stats.cache_hits += hits
            self.stats.cache_misses += len(missed_unique)
            self.stats.dedup_hits += dedup
            self.stats.disk_reads += 1
            self.stats.bytes_read_from_disk += bytes_read
            self.stats.used_cpp_pread = True
        return self._view_output_dtype(buf, n, dtype)

    def gather_rows(
        self,
        row_ids: Sequence[int],
        *,
        pin_memory: bool = True,
        dtype: Any = None,
    ) -> Any:
        """Gather ``row_ids`` into a contiguous pinned/CPU tensor ready for async H2D.

        Uses ``qfuse_ext.qf_pread_engram_direct_into_pinned`` automatically when
        compiled for GIL-free zero-copy multi-threaded ``O_DIRECT`` gathering directly
        into pinned memory, with transparent fallback to the pure-Python ``pread`` path.

        When ``torch`` is installed, returns a contiguous ``torch.Tensor`` of shape
        ``(len(row_ids), row_bytes)`` (dtype ``torch.uint8``, or viewed as ``dtype``
        when provided). When ``torch`` is absent (offline CLI), returns a contiguous
        ``bytearray``.
        """
        if torch is not None:
            direct_fn = _load_qf_engram_direct_op()
            if direct_fn is not None:
                if self._closed:
                    raise RuntimeError("DirectNvmeEngramReader is closed")
                for rid in row_ids:
                    r_int = int(rid)
                    if r_int < 0 or r_int >= self.num_rows:
                        raise IndexError(
                            f"Engram row_id {r_int} out of bounds [0, {self.num_rows})"
                        )
                try:
                    return self._gather_rows_cpp_direct(
                        row_ids,
                        pin_memory=pin_memory,
                        dtype=dtype,
                        direct_fn=direct_fn,
                    )
                except ValueError:
                    raise
                except Exception as exc:
                    logger.debug(
                        "qf_pread_engram_direct_into_pinned fallback to pure-Python path: %s",
                        exc,
                    )

        raw = self.gather_rows_bytes(row_ids)
        if torch is None:
            return raw
        n = len(row_ids)
        buf = self._alloc_output_buffer(n, pin_memory=pin_memory)
        if n > 0:
            src = torch.frombuffer(raw, dtype=torch.uint8).view(n, self.row_bytes)
            buf.copy_(src, non_blocking=False)
        return self._view_output_dtype(buf, n, dtype)


# ---------------------------------------------------------------------------
# Hyperflare #934: 2-Slot Temporary Forecast Prefetch Ring
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ShadowSlotDecision:
    """Outcome of a single forecast prefetch or decode access on the 2-slot shadow ring."""

    expert_id: int
    action: str  # "resident_hit" | "shadow_hit" | "shadow_load"
    slot_index: Optional[int]  # 0 or 1 for shadow ring; None if GPU-resident
    pcie_transfer_required: bool
    evicted_expert_id: int = -1
    promote_to_shared: bool = False


@dataclasses.dataclass
class ShadowSlotStats:
    """Telemetry counters for :class:`DirectOneShadowSlotManager`."""

    resident_hits: int = 0
    shadow_hits: int = 0
    shadow_misses: int = 0
    pcie_transfers: int = 0
    evictions: int = 0
    promotions: int = 0
    forecast_calls: int = 0
    execute_calls: int = 0


class DirectOneShadowSlotManager:
    """Hyperflare ``#934`` 2-slot temporary forecast prefetch ring for cold routed experts.

    Design invariants:
      - Maintains exactly ``2`` temporary shadow slots (``slot_expert_id[2]``) plus
        monotonic ``slot_generation[2]`` LRU counters.
      - **Never evicts** hot resident or shared experts (tracked in ``resident_experts``).
      - **PCIe crossed at most once per cold expert hit**: if the router/drafter forecasts
        cold expert ``e``, ``prefetch_forecast(e)`` loads ``e`` into the LRU shadow slot
        (1 PCIe transfer); when the layer immediately executes ``resolve_for_execute(e)``,
        it hits the shadow slot with **0 additional PCIe transfers**.
      - **Promotion-to-shared-slot decision**: tracks per-expert shadow reuse hits and
        flags cold experts reaching ``promotion_threshold`` for asynchronous promotion into
        the hot shared/resident expert cache.
      - **Zero GPU-host sync in hot path**: all slot selection, LRU tracking, and promotion
        bookkeeping are O(1) host metadata operations.
    """

    NUM_SLOTS = 2

    def __init__(
        self,
        resident_experts: Iterable[int] = (),
        *,
        shared_experts: Iterable[int] = (),
        promotion_threshold: int = 3,
        layer_id: int = 0,
    ) -> None:
        if promotion_threshold < 1:
            raise ValueError(f"promotion_threshold must be >= 1, got {promotion_threshold}")
        self.layer_id = int(layer_id)
        self.promotion_threshold = int(promotion_threshold)
        self._shared_experts: frozenset[int] = frozenset(int(e) for e in shared_experts)
        self._resident_experts: set[int] = {int(e) for e in resident_experts} | set(self._shared_experts)

        # Fixed 2-slot shadow ring state (Hyperflare #934)
        self.slot_expert_id: list[int] = [-1, -1]
        self.slot_generation: list[int] = [0, 0]
        self.slot_hit_count: list[int] = [0, 0]
        self._generation: int = 0
        self._cold_hit_counts: dict[int, int] = {}
        self._promotion_queue: list[int] = []
        self.stats = ShadowSlotStats()

    @property
    def resident_experts(self) -> frozenset[int]:
        """Immutable snapshot of GPU-resident + hot shared expert IDs (never evicted by ring)."""
        return frozenset(self._resident_experts)

    def is_resident(self, expert_id: int) -> bool:
        return int(expert_id) in self._resident_experts

    def _find_shadow_slot(self, expert_id: int) -> int:
        if self.slot_expert_id[0] == expert_id:
            return 0
        if self.slot_expert_id[1] == expert_id:
            return 1
        return -1

    def _select_victim_slot(self, protected_slot: int = -1) -> int:
        """Choose an empty slot first, otherwise the strictly older LRU slot."""
        for idx in (0, 1):
            if idx != protected_slot and self.slot_expert_id[idx] == -1:
                return idx
        if protected_slot == 0:
            return 1
        if protected_slot == 1:
            return 0
        return 0 if self.slot_generation[0] <= self.slot_generation[1] else 1

    def _touch_slot(self, slot_idx: int, *, increment_hit: bool) -> None:
        self._generation += 1
        self.slot_generation[slot_idx] = self._generation
        if increment_hit:
            self.slot_hit_count[slot_idx] += 1

    def _record_cold_hit_and_check_promotion(self, expert_id: int) -> bool:
        count = self._cold_hit_counts.get(expert_id, 0) + 1
        self._cold_hit_counts[expert_id] = count
        if count >= self.promotion_threshold and expert_id not in self._resident_experts:
            if expert_id not in self._promotion_queue:
                self._promotion_queue.append(expert_id)
            return True
        return False

    def prefetch_forecast(
        self,
        expert_id: int,
        *,
        active_slot: int = -1,
    ) -> ShadowSlotDecision:
        """Forecast-prefetch ``expert_id`` into the 2-slot shadow ring prior to layer execution.

        Never evicts hot resident or shared experts. If ``expert_id`` is already GPU-resident
        or already cached in one of the 2 shadow slots, requires zero PCIe transfer.
        """
        eid = int(expert_id)
        self.stats.forecast_calls += 1

        if eid in self._resident_experts:
            self.stats.resident_hits += 1
            return ShadowSlotDecision(
                expert_id=eid,
                action="resident_hit",
                slot_index=None,
                pcie_transfer_required=False,
            )

        existing = self._find_shadow_slot(eid)
        if existing >= 0:
            self._touch_slot(existing, increment_hit=False)
            self.stats.shadow_hits += 1
            return ShadowSlotDecision(
                expert_id=eid,
                action="shadow_hit",
                slot_index=existing,
                pcie_transfer_required=False,
            )

        victim = self._select_victim_slot(protected_slot=active_slot)
        evicted = self.slot_expert_id[victim]
        if evicted != -1:
            self.stats.evictions += 1

        self.slot_expert_id[victim] = eid
        self.slot_hit_count[victim] = 0
        self._touch_slot(victim, increment_hit=False)
        self.stats.shadow_misses += 1
        self.stats.pcie_transfers += 1

        return ShadowSlotDecision(
            expert_id=eid,
            action="shadow_load",
            slot_index=victim,
            pcie_transfer_required=True,
            evicted_expert_id=evicted,
        )

    def resolve_for_execute(
        self,
        expert_id: int,
        *,
        protected_slot: int = -1,
    ) -> ShadowSlotDecision:
        """Resolve ``expert_id`` at layer execution time with zero GPU-host sync.

        If ``prefetch_forecast(expert_id)`` already staged the expert in a shadow slot,
        returns ``action="shadow_hit"`` with ``pcie_transfer_required=False`` so PCIe is
        crossed at most once per cold expert hit.
        """
        eid = int(expert_id)
        self.stats.execute_calls += 1

        if eid in self._resident_experts:
            self.stats.resident_hits += 1
            return ShadowSlotDecision(
                expert_id=eid,
                action="resident_hit",
                slot_index=None,
                pcie_transfer_required=False,
            )

        existing = self._find_shadow_slot(eid)
        if existing >= 0:
            self._touch_slot(existing, increment_hit=True)
            self.stats.shadow_hits += 1
            promote = self._record_cold_hit_and_check_promotion(eid)
            return ShadowSlotDecision(
                expert_id=eid,
                action="shadow_hit",
                slot_index=existing,
                pcie_transfer_required=False,
                promote_to_shared=promote,
            )

        # Unpredicted cold miss: load once into LRU shadow slot
        victim = self._select_victim_slot(protected_slot=protected_slot)
        evicted = self.slot_expert_id[victim]
        if evicted != -1:
            self.stats.evictions += 1

        self.slot_expert_id[victim] = eid
        self.slot_hit_count[victim] = 1
        self._touch_slot(victim, increment_hit=False)
        self.stats.shadow_misses += 1
        self.stats.pcie_transfers += 1
        promote = self._record_cold_hit_and_check_promotion(eid)

        return ShadowSlotDecision(
            expert_id=eid,
            action="shadow_load",
            slot_index=victim,
            pcie_transfer_required=True,
            evicted_expert_id=evicted,
            promote_to_shared=promote,
        )

    def pending_promotions(self) -> tuple[int, ...]:
        """Return cold expert IDs that crossed ``promotion_threshold`` and await shared-slot promotion."""
        return tuple(self._promotion_queue)

    def commit_promotion(self, expert_id: int) -> bool:
        """Promote ``expert_id`` from a shadow slot into the GPU-resident pool (zero extra PCIe copy)."""
        eid = int(expert_id)
        if eid in self._resident_experts:
            return False
        self._resident_experts.add(eid)
        if eid in self._promotion_queue:
            self._promotion_queue.remove(eid)
        # Clear any shadow slot holding the promoted expert so the ring immediately reclaims it
        for idx in (0, 1):
            if self.slot_expert_id[idx] == eid:
                self.slot_expert_id[idx] = -1
                self.slot_generation[idx] = 0
                self.slot_hit_count[idx] = 0
        self._cold_hit_counts.pop(eid, None)
        self.stats.promotions += 1
        return True


# ---------------------------------------------------------------------------
# Built-in Self-Test & Placement Matrix CLI
# ---------------------------------------------------------------------------


def _run_self_tests() -> None:
    """Run unit tests for planner, DirectNvmeEngramReader, and DirectOneShadowSlotManager."""
    # 1. Placement planner invariants
    p175_64 = plan_deepseek41_single_gpu(vram_gb=96.0, host_ram_gb=64.0, expert_bpw=1.75)
    p225_128 = plan_deepseek41_single_gpu(vram_gb=96.0, host_ram_gb=128.0, expert_bpw=2.25)
    p265_64 = plan_deepseek41_single_gpu(vram_gb=96.0, host_ram_gb=64.0, expert_bpw=2.65)
    p265_128 = plan_deepseek41_single_gpu(vram_gb=96.0, host_ram_gb=128.0, expert_bpw=2.65)
    p225_pin_128 = plan_deepseek41_single_gpu(vram_gb=96.0, host_ram_gb=128.0, expert_bpw=2.25, ple_io="pinned")
    p225_1m = plan_deepseek41_single_gpu(vram_gb=96.0, host_ram_gb=128.0, expert_bpw=2.25, context_tokens=1_048_576)

    assert p175_64.feasible and p175_64.engram_vram_gib == 0.0 and p175_64.engram_mandatory_ram_gib == 0.0
    assert p175_64.free_vram_gib >= 2.0 and p225_128.free_vram_gib >= 2.0 and p265_128.free_vram_gib >= 2.0
    assert p175_64.resident_ratio > p225_128.resident_ratio > p265_128.resident_ratio
    assert 0.72 <= p175_64.resident_ratio <= 0.84, p175_64
    assert 0.55 <= p225_128.resident_ratio <= 0.66, p225_128
    assert 0.45 <= p265_128.resident_ratio <= 0.56, p265_128
    assert p225_128.feasible and p265_128.feasible
    assert not p265_64.feasible and not p265_64.ram_feasible and p265_64.recommended_bpw in (1.75, 2.25)
    assert not p225_pin_128.feasible and p225_pin_128.engram_mandatory_ram_gib == DEEPSEEK41_ENGRAM_DISK_GIB
    assert p225_1m.feasible and p225_1m.kv_cache_vram_gib >= 24.0
    print("[PASS] DeepSeek41PlacementPlan invariants (1.75/2.25/2.65 bpw, 64–256 GB RAM, 128K & 1M ctx, pinned vs direct)")

    # 2. DirectNvmeEngramReader unit test on temporary binary table
    row_bytes = 256
    num_rows = 512
    header_bytes = 64
    with tempfile.TemporaryDirectory(prefix="quasar_engram_test_") as td:
        table_path = os.path.join(td, "test.engram.bin")
        payload = bytearray(header_bytes + num_rows * row_bytes)
        payload[:header_bytes] = b"ENGRAMV1" + b"\x00" * (header_bytes - 8)
        for r in range(num_rows):
            row_start = header_bytes + r * row_bytes
            tag = f"ROW:{r:05d}:".encode("ascii")
            fill = bytes([(r * 31 + j) & 0xFF for j in range(row_bytes - len(tag))])
            payload[row_start : row_start + row_bytes] = tag + fill
        with open(table_path, "wb") as fh:
            fh.write(payload)

        with DirectNvmeEngramReader(
            table_path,
            row_bytes=row_bytes,
            header_bytes=header_bytes,
            max_cache_bytes=16 * row_bytes,  # bounded 16-row LRU cache
            use_direct_io=True,  # verifies O_DIRECT or transparent fallback
            num_threads=4,
        ) as reader:
            assert reader.num_rows == num_rows
            # Batch with contiguous run (10,11,12), non-contiguous (300), and duplicate (11)
            batch = [10, 11, 12, 300, 11, 0, 511]
            out = reader.gather_rows(batch, pin_memory=False)
            raw_out = out.numpy().tobytes() if torch is not None else bytes(out)
            assert len(raw_out) == len(batch) * row_bytes
            for i, rid in enumerate(batch):
                exp_start = header_bytes + rid * row_bytes
                expected = bytes(payload[exp_start : exp_start + row_bytes])
                actual = raw_out[i * row_bytes : (i + 1) * row_bytes]
                assert actual == expected, f"Row mismatch at batch idx {i} (row {rid})"
            assert reader.stats.cache_misses == 6  # 6 unique rows
            assert reader.stats.dedup_hits == 1    # duplicate row 11 deduplicated
            assert reader.stats.disk_reads <= 4    # (0), (10..12 coalesced), (300), (511)

            # Second gather of same rows should be 100% LRU cache hits with 0 new disk reads
            prev_disk_reads = reader.stats.disk_reads
            out2 = reader.gather_rows(batch, pin_memory=False)
            raw_out2 = out2.numpy().tobytes() if torch is not None else bytes(out2)
            assert raw_out2 == raw_out
            assert reader.stats.disk_reads == prev_disk_reads
            assert reader.stats.cache_hits >= 6

            # Exceed 16-row LRU cap to verify bounded eviction & thread safety
            errors: list[BaseException] = []

            def _worker(offset: int) -> None:
                try:
                    rids = [((offset * 17 + k) % num_rows) for k in range(24)]
                    res = reader.gather_rows_bytes(rids)
                    for k, rid in enumerate(rids):
                        es = header_bytes + rid * row_bytes
                        assert res[k * row_bytes : (k + 1) * row_bytes] == payload[es : es + row_bytes]
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_worker, args=(t,)) for t in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert not errors, f"Threaded reader errors: {errors}"
            assert reader.cached_rows <= 16
    print("[PASS] DirectNvmeEngramReader (coalesced pread, dedup, bounded LRU cache, thread safety, O_DIRECT fallback)")

    # 3. DirectOneShadowSlotManager (Hyperflare #934) unit test
    hot_resident = set(range(0, 150))
    shared = {0, 1}
    mgr = DirectOneShadowSlotManager(
        resident_experts=hot_resident,
        shared_experts=shared,
        promotion_threshold=3,
        layer_id=12,
    )
    # Resident / shared expert never triggers PCIe or touches shadow slots
    d_res = mgr.prefetch_forecast(0)
    assert d_res.action == "resident_hit" and not d_res.pcie_transfer_required and d_res.slot_index is None
    assert mgr.slot_expert_id == [-1, -1]

    # Cold expert 200: forecast loads once (1 PCIe transfer), immediate execute hits shadow slot (0 extra PCIe!)
    d_f200 = mgr.prefetch_forecast(200)
    assert d_f200.action == "shadow_load" and d_f200.pcie_transfer_required and d_f200.slot_index == 0
    assert mgr.stats.pcie_transfers == 1
    d_e200 = mgr.resolve_for_execute(200)
    assert d_e200.action == "shadow_hit" and not d_e200.pcie_transfer_required and d_e200.slot_index == 0
    assert mgr.stats.pcie_transfers == 1  # PCIe crossed at most once!

    # Second cold expert 201 occupies slot 1 (no eviction yet)
    d_f201 = mgr.prefetch_forecast(201, active_slot=0)
    assert d_f201.action == "shadow_load" and d_f201.slot_index == 1 and d_f201.evicted_expert_id == -1
    d_e201 = mgr.resolve_for_execute(201)
    assert d_e201.action == "shadow_hit" and not d_e201.pcie_transfer_required

    # Third cold expert 202 evicts LRU slot 0 (expert 200), keeping more-recent 201 in slot 1
    d_f202 = mgr.prefetch_forecast(202)
    assert d_f202.slot_index == 0 and d_f202.evicted_expert_id == 200
    assert mgr.slot_expert_id == [202, 201]

    # Repeated hits on 201 trigger promotion-to-shared-slot decision at threshold=3
    d_e201_2 = mgr.resolve_for_execute(201)
    assert not d_e201_2.promote_to_shared
    d_e201_3 = mgr.resolve_for_execute(201)
    assert d_e201_3.promote_to_shared and 201 in mgr.pending_promotions()
    assert mgr.commit_promotion(201)
    assert mgr.is_resident(201) and mgr.slot_expert_id[1] == -1
    assert mgr.stats.promotions == 1
    # Hot shared experts 0 and 1 were NEVER evicted
    assert mgr.is_resident(0) and mgr.is_resident(1)
    print("[PASS] DirectOneShadowSlotManager (2-slot LRU ring, single PCIe crossing, never evicts hot experts, promotion)")


def main() -> int:
    print(format_deepseek41_placement_matrix())
    print()
    _run_self_tests()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
