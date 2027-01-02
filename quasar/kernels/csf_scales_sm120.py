# SPDX-License-Identifier: Apache-2.0
"""Quasar: SM120/SM121 0-ULP Bit-Exact Lossless CSF Expert Scale Compression (`csf_32x2_v1`).

Compresses MoE expert quantization scale tensors (`uint8`) with **100% bit-exact lossless
reconstruction (`0-ULP`)** for BOTH:
  - **MXFP4 `UE8M0` block-32 scales** (e.g. `NemoChonk-Nano-95B` `E=512, H=768, I=4096`):
    exponents cluster tightly within 1..2 consecutive values -> **~72-80% total VRAM reduction**
    (reclaiming **~2.0-2.3 GiB** VRAM across MoE layers).
  - **NVFP4 `UE4M3` block-16 scales** (e.g. `Agent-Venus-125B` `E=512, H=2560, I=640`,
    `Qwen4-35B` `E=256, H=2048, I=512`): adaptive 0/1/2/3/4-bit delta masks + sparse
    exception patches -> **~40-55% total VRAM reduction** (reclaiming **~2.8-3.5 GiB** on
    `Agent-Venus-125B` and **~0.8-1.0 GiB** on `Qwen4-35B`).
  - **Adversarial / uniform-random scales**: automatic `RAW` fallback caps worst-case
    payload overhead at `+2 bytes / group` (`+3.1%` for `group_size=64`).

Compact CSF binary format (`group_size` G in {32, 64}, 2-byte aligned):
  - `payload`: `uint8 [payload_bytes]`
  - `group_offsets`: `int32 [num_groups + 1]` (O(1) direct CTA jump to any `(expert, tile)`)
  - `meta`: CPU `int64 [8]` = `[version, group_size, total_elems, num_groups,
    payload_bytes, offsets_bytes, num_rows, num_cols]`

Integration paths:
  1. **Zero-invasive active-expert bridge (`decode_active_experts`)**: expands ONLY the
     active routed experts (e.g. `10/512` at `M=1` or `~80/512` at `M=16`) into a tiny
     L2-resident scratch buffer (`~1-2 MiB`), feeding existing `qf_moe`, `qf_moe_tc`,
     `qf_moe_mxfp4_relu2`, `qf_moe_nvfp4_transposed`, and `qf_moe_zen_prefill` kernels
     unchanged while reclaiming full GiBs of persistent VRAM!
  2. **Inline device reader (`quasar/csrc/qf_csf_scales_sm120.cuh`)**: `CsfScaleReader`
     decodes 32/64-byte scale groups or 4-byte MMA quads directly in registers with
     `L2::evict_first` loads, zero shared memory, and zero register spills.

Environment controls:
  - ``QUASAR_CSF_SCALES`` (default ``"1"``): enable SM120 AOT CSF CUDA kernels.
  - ``QUASAR_CSF_SCALES_PDL`` (default ``"1"``): enable SM120 PDL overlap on decoders.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import functools
import logging
import math
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

CSF_FORMAT_VERSION = 1  # csf_32x2_v1
CSF_FW4_FORMAT_VERSION = 2  # csf_fw4_v1 (fixed 36-byte 4-bit delta + overflow escape)
CSF_FW4_GROUP_SIZE = 64
CSF_FW4_SLOT_WORDS = 9
CSF_FW4_SLOT_BYTES = 36
CSF_FW4_OVERFLOW_FLAG = 0x100
CSF_FW4_MAX_OVERFLOW_GROUPS = 0x7FFFFF
CSF_META_FIELDS = 8

CSF_MODE_CONST = 0
CSF_MODE_1BIT = 1
CSF_MODE_2BIT = 2
CSF_MODE_3BIT = 3
CSF_MODE_4BIT = 4
CSF_MODE_RAW = 5

_MODE_NAMES = {
    CSF_MODE_CONST: "CONST",
    CSF_MODE_1BIT: "1BIT",
    CSF_MODE_2BIT: "2BIT",
    CSF_MODE_3BIT: "3BIT",
    CSF_MODE_4BIT: "4BIT",
    CSF_MODE_RAW: "RAW",
}


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _default_pdl() -> bool:
    return _env_flag("QUASAR_CSF_SCALES_PDL", "1")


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
    """Return True iff SM120/SM121 AOT CSF CUDA kernels are enabled and compiled."""
    if not _env_flag("QUASAR_CSF_SCALES", "1"):
        return False
    if not torch.cuda.is_available():
        return False
    ext = _get_ext()
    return (
        ext is not None
        and hasattr(ext, "qf_csf_encode_scales")
        and hasattr(ext, "qf_csf_decode_scales")
        and hasattr(ext, "qf_csf_decode_experts_subset")
    )


def scatter_enabled() -> bool:
    """Return True iff the CUDA-Graph-safe direct-scatter topk pair kernel is compiled."""
    if not enabled():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_csf_scatter_topk_experts_pair")


def nvfp4_16x4_enabled() -> bool:
    """Return True iff the 16x4 MMA-tile-aligned NVFP4 CSF GPU codec is compiled."""
    if not enabled():
        return False
    ext = _get_ext()
    return (
        ext is not None
        and hasattr(ext, "qf_csf_encode_nvfp4_16x4")
        and hasattr(ext, "qf_csf_decode_nvfp4_16x4_to_128x4")
    )


def inline_hc_moe_csf_enabled() -> bool:
    """Return True iff inline 16x4 CSF persistent HC NVFP4 MoE entrypoints are compiled."""
    if not nvfp4_16x4_enabled():
        return False
    ext = _get_ext()
    return (
        ext is not None
        and hasattr(ext, "qf_persistent_hc_moe_with_shared_csf")
        and hasattr(ext, "qf_persistent_hc_moe_csf")
    )


def inline_mxfp4_moe_csf_enabled() -> bool:
    """Return True iff inline Marlin G=64 CSF MXFP4 MoE decode entrypoint is compiled."""
    if not enabled():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "mxfp4_moe_relu2_decode_csf")


def inline_mxfp4_moe_prefill_csf_enabled() -> bool:
    """Return True iff inline Marlin G=64 CSF MXFP4 MoE prefill entrypoint is compiled."""
    if not enabled():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "mxfp4_moe_relu2_prefill_csf")


def fw4_enabled() -> bool:
    """Return True iff SM120 AOT CSF-FW4 fixed-36B CUDA kernels are compiled."""
    if not enabled():
        return False
    ext = _get_ext()
    return (
        ext is not None
        and hasattr(ext, "qf_csf_fw4_encode_scales")
        and hasattr(ext, "qf_csf_fw4_decode_scales")
    )


def fw4_nvfp4_16x4_enabled() -> bool:
    """Return True iff SM120 AOT 16x4 MMA-tile CSF-FW4 NVFP4 GPU codec is compiled."""
    if not fw4_enabled():
        return False
    ext = _get_ext()
    return (
        ext is not None
        and hasattr(ext, "qf_csf_fw4_encode_nvfp4_16x4")
        and hasattr(ext, "qf_csf_fw4_decode_nvfp4_16x4_to_128x4")
    )


def fw4_scatter_enabled() -> bool:
    """Return True iff CUDA-Graph-safe CSF-FW4 topk scatter pair kernel is compiled."""
    if not fw4_enabled():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_csf_fw4_scatter_topk_experts_pair")


def fw4_scatter_nvfp4_16x4_enabled() -> bool:
    """Return True iff CUDA-Graph-safe 16x4->128x4 CSF-FW4 topk scatter pair kernel is compiled."""
    if not fw4_nvfp4_16x4_enabled():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_csf_fw4_scatter_topk_nvfp4_16x4_pair")


def inline_hc_moe_csf_fw4_enabled() -> bool:
    """Return True iff inline CSF-FW4 persistent HC NVFP4 MoE entrypoints are compiled."""
    if not fw4_nvfp4_16x4_enabled():
        return False
    ext = _get_ext()
    return (
        ext is not None
        and hasattr(ext, "qf_persistent_hc_moe_with_shared_csf_fw4")
        and hasattr(ext, "qf_persistent_hc_moe_csf_fw4")
    )


def decode_pair_enabled() -> bool:
    """Return True iff single-launch fused pair full-layer CSF decoder is compiled."""
    if not enabled():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_csf_decode_scales_pair")


def csf_codec(kind: str = "nvfp4") -> str:
    """Resolve active CSF codec ('fw4' or 'v1') controlled by ``QUASAR_CSF_CODEC``.

    Defaults to ``'fw4'`` (fixed-width 36-byte 0-ULP 4-bit delta + overflow) for NVFP4
    scales when compiled, and ``'v1'`` (6-mode adaptive) for MXFP4 UE8M0 scales (where
    1-bit delta achieves ~78% compression vs 43.75% for FW4).
    """
    raw = os.environ.get("QUASAR_CSF_CODEC", "").strip().lower()
    if raw in ("fw4", "fixed4", "fw4_v1", "v2"):
        return "fw4"
    if raw in ("v1", "6mode", "csf1", "csf_32x2_v1"):
        return "v1"
    if kind.lower().startswith("nvfp4"):
        return "fw4" if (not torch.cuda.is_available() or fw4_enabled()) else "v1"
    return "v1"


def mxfp4_inline_csf_enabled() -> bool:
    """Return True iff zero-overhead inline Marlin G=64 CSF MoE (decode + prefill) is active."""
    from quasar.kernels.mxfp4_moe_sm120 import inline_csf_enabled

    return inline_csf_enabled()


def csf_moe_compression_enabled(device: Optional[torch.device] = None) -> bool:
    """Return True iff live SGLang NVFP4/MXFP4 MoE weight loaders should compress scales with CSF.

    Policy (controlled by ``QUASAR_CSF_MOE_SCALES``, master kill-switch ``QUASAR_CSF_SCALES=0``):
      - ``"0"`` (default on >=90 GiB GPUs): keep resident uncompressed scales for max C1/C16
        decode throughput and to allow single-launch ``qf_persistent_hc_moe`` (M=8..16).
      - ``"1"`` / ``"true"`` / ``"yes"`` / ``"on"``: compress all eligible NVFP4 & MXFP4 MoE
        expert scale tensors at load time with 0-ULP bit-exact lossless CSF (reclaiming
        ~2.02 GiB net on Agent-Venus-125B and ~1.91 GiB net on NemoChonk-Nano-95B!).
      - ``"auto"``: enable automatically when total GPU VRAM < 90 GiB (e.g. RTX PRO 6000D 84 GB,
        RTX PRO 5000 72 GB / 48 GB) where +2.0 GiB unlocks larger KV pools or single-GPU fit.
    """
    if not _env_flag("QUASAR_CSF_SCALES", "1"):
        return False
    if not scatter_enabled():
        return False
    raw = os.environ.get("QUASAR_CSF_MOE_SCALES", "0").strip().lower()
    if raw in ("0", "false", "no", "off", ""):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw == "auto":
        try:
            dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
            total_bytes = int(torch.cuda.get_device_properties(dev).total_memory)
            return total_bytes < int(90 * (1024**3))
        except Exception:
            return False
    return False


def csf_decode_scatter_max_m() -> int:
    """Max token batch size M for active-expert topk scatter vs full-layer decode (default 32)."""
    raw = os.environ.get("QUASAR_CSF_SCATTER_MAX_M", "32").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 32


# Shared per-device [E, ...] expanded-scale scratch pool (reused across all MoE layers!).
# Keeps peak scratch at ONE layer's scales (~150 MiB on Venus, ~96 MiB on NemoChonk) while
# reclaiming all 48 / 31 layers' compressed scale savings (~2.02 GiB / ~1.91 GiB net!).
_CSF_SHARED_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_CSF_SUMMARY_STATS: dict[str, list[int]] = {}  # kind -> [layers, raw_bytes, csf_bytes]
_CSF_INLINE_SUMMARY_STATS: list[int] = [0, 0, 0]  # [layers, raw_bytes, csf_bytes]
_CSF_INLINE_SUMMARY_LOGGED: bool = False
_CSF_PENDING_EMPTY_CACHE: bool = False
_CSF_EMPTY_CACHE_STRIDE: int = 16


def flush_csf_vram_cache() -> None:
    """Flush batched CUDA caching-allocator blocks freed by CSF scale compression."""
    global _CSF_PENDING_EMPTY_CACHE
    if not _CSF_PENDING_EMPTY_CACHE:
        return
    _CSF_PENDING_EMPTY_CACHE = False
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def log_inline_mxfp4_csf_summary(*, force: bool = False) -> None:
    """Emit a single clean summary across all inline Marlin G=64 CSF MoE layers."""
    global _CSF_INLINE_SUMMARY_LOGGED
    flush_csf_vram_cache()
    layers, raw_bytes, csf_bytes = _CSF_INLINE_SUMMARY_STATS
    if layers <= 0 or (_CSF_INLINE_SUMMARY_LOGGED and not force):
        return
    _CSF_INLINE_SUMMARY_LOGGED = True
    saved_bytes = raw_bytes - csf_bytes
    logger.info(
        "Quasar: SM120 0-ULP inline Marlin CSF MoE scales active: %d layer(s) "
        "(raw=%.1f MiB -> csf=%.1f MiB, net saved=+%.1f MiB, -%.1f%%, 0 B scratch)",
        layers,
        raw_bytes / (1024 * 1024),
        csf_bytes / (1024 * 1024),
        saved_bytes / (1024 * 1024),
        (1.0 - csf_bytes / max(1, raw_bytes)) * 100.0,
    )


def ensure_csf_layer_scratch(
    device: torch.device,
    w13_bytes: int,
    w2_bytes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure a per-device shared 1D uint8 scratch pair of at least (w13_bytes, w2_bytes)."""
    dev_idx = device.index if device.index is not None else 0
    pair = _CSF_SHARED_SCRATCH.get(dev_idx)
    if pair is not None and pair[0].numel() >= w13_bytes and pair[1].numel() >= w2_bytes:
        return pair
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "ensure_csf_layer_scratch() must be called before CUDA graph capture"
        )
    req13 = max(int(w13_bytes), int(pair[0].numel()) if pair is not None else 0)
    req2 = max(int(w2_bytes), int(pair[1].numel()) if pair is not None else 0)
    buf13 = torch.empty((req13,), dtype=torch.uint8, device=device)
    buf2 = torch.empty((req2,), dtype=torch.uint8, device=device)
    _CSF_SHARED_SCRATCH[dev_idx] = (buf13, buf2)
    return buf13, buf2


def _mask_bytes(mode: int, group_size: int) -> int:
    if mode == CSF_MODE_CONST:
        return 0
    if mode == CSF_MODE_1BIT:
        return group_size >> 3
    if mode == CSF_MODE_2BIT:
        return group_size >> 2
    if mode == CSF_MODE_3BIT:
        return (group_size * 3) >> 3
    if mode == CSF_MODE_4BIT:
        return group_size >> 1
    return 0


def _mode_width(mode: int) -> int:
    if mode == CSF_MODE_CONST:
        return 1
    if mode == CSF_MODE_1BIT:
        return 2
    if mode == CSF_MODE_2BIT:
        return 4
    if mode == CSF_MODE_3BIT:
        return 8
    if mode == CSF_MODE_4BIT:
        return 16
    return 256


@dataclass(frozen=True)
class CsfCompressedScales:
    """Lossless CSF compressed expert scale container (`csf_32x2_v1`).

    Supports attribute access and 3-tuple unpacking::

        payload, group_offsets, meta = encode_csf_scales(scales_u8, group_size=64)
    """

    payload: torch.Tensor
    group_offsets: torch.Tensor
    meta: torch.Tensor  # CPU int64 [8] (never forces CUDA sync during graph capture)
    orig_shape: tuple[int, ...]
    group_size: int
    layout: str = "linear"  # "linear" or "nvfp4_16x4"

    def __iter__(self) -> Iterator[torch.Tensor]:
        yield self.payload
        yield self.group_offsets
        yield self.meta

    def __len__(self) -> int:
        return 3

    def __getitem__(self, idx: int) -> torch.Tensor:
        return (self.payload, self.group_offsets, self.meta)[idx]

    @property
    def num_rows(self) -> int:
        return int(self.meta[6].item())

    @property
    def num_cols(self) -> int:
        return int(self.meta[7].item())

    @property
    def num_groups(self) -> int:
        return int(self.meta[3].item())

    @property
    def num_experts(self) -> int:
        return int(self.orig_shape[0]) if len(self.orig_shape) >= 1 else 0

    @property
    def expert_bytes(self) -> int:
        if len(self.orig_shape) <= 1:
            return 1 if len(self.orig_shape) == 1 else 0
        prod = 1
        for d in self.orig_shape[1:]:
            prod *= int(d)
        return prod

    @property
    def raw_bytes(self) -> int:
        return int(self.meta[2].item())

    @property
    def payload_bytes(self) -> int:
        return int(self.payload.numel())

    @property
    def offsets_bytes(self) -> int:
        return int(self.group_offsets.numel() * self.group_offsets.element_size())

    @property
    def total_bytes(self) -> int:
        return self.payload_bytes + self.offsets_bytes

    @property
    def vram_saved_bytes(self) -> int:
        return self.raw_bytes - self.total_bytes

    @property
    def compression_ratio(self) -> float:
        return (self.total_bytes / self.raw_bytes) if self.raw_bytes > 0 else 1.0

    @property
    def payload_ratio(self) -> float:
        return (self.payload_bytes / self.raw_bytes) if self.raw_bytes > 0 else 1.0

    @property
    def reduction_pct(self) -> float:
        return (1.0 - self.compression_ratio) * 100.0

    @property
    def device(self) -> torch.device:
        return self.payload.device

    def to(self, device: torch.device | str) -> CsfCompressedScales:
        return CsfCompressedScales(
            payload=self.payload.to(device=device),
            group_offsets=self.group_offsets.to(device=device),
            meta=self.meta,
            orig_shape=self.orig_shape,
            group_size=self.group_size,
            layout=self.layout,
        )


@dataclass(frozen=True)
class CsfFw4CompressedScales:
    """Lossless Fixed-Width 36-Byte CSF-FW4 expert scale container (`csf_fw4_v1`, G=64).

    Every 64-scale group occupies an exact 36-byte slot (`9 x uint32_t`, stored as `int32`
    tensor `[num_groups, 9]`) with zero `group_offsets` array and a compact 0-ULP overflow
    table `overflow_raw [num_overflow_groups, 64]` (`uint8`) for `<0.5%` wide-span groups.

    Supports attribute access and 3-tuple unpacking::

        slots, overflow_raw, meta = encode_csf_fw4_scales(scales_u8)
    """

    slots: torch.Tensor  # int32 [num_groups, 9] (36 bytes/group, 4B-aligned)
    overflow_raw: torch.Tensor  # uint8 [num_overflow, 64]
    meta: torch.Tensor  # CPU int64 [8] (never forces CUDA sync during graph capture)
    orig_shape: tuple[int, ...]
    layout: str = "linear"  # "linear" or "nvfp4_16x4"

    def __iter__(self) -> Iterator[torch.Tensor]:
        yield self.slots
        yield self.overflow_raw
        yield self.meta

    def __len__(self) -> int:
        return 3

    def __getitem__(self, idx: int) -> torch.Tensor:
        return (self.slots, self.overflow_raw, self.meta)[idx]

    @property
    def group_size(self) -> int:
        return CSF_FW4_GROUP_SIZE

    @property
    def num_rows(self) -> int:
        return int(self.meta[6].item())

    @property
    def num_cols(self) -> int:
        return int(self.meta[7].item())

    @property
    def num_groups(self) -> int:
        return int(self.meta[3].item())

    @property
    def num_experts(self) -> int:
        return int(self.orig_shape[0]) if len(self.orig_shape) >= 1 else 0

    @property
    def expert_bytes(self) -> int:
        if len(self.orig_shape) <= 1:
            return 1 if len(self.orig_shape) == 1 else 0
        prod = 1
        for d in self.orig_shape[1:]:
            prod *= int(d)
        return prod

    @property
    def raw_bytes(self) -> int:
        return int(self.meta[2].item())

    @property
    def slots_bytes(self) -> int:
        return int(self.slots.numel() * self.slots.element_size())

    @property
    def overflow_bytes(self) -> int:
        return int(self.overflow_raw.numel())

    @property
    def overflow_groups(self) -> int:
        return int(self.overflow_raw.shape[0]) if self.overflow_raw.ndim >= 1 else 0

    @property
    def overflow_ratio(self) -> float:
        return (self.overflow_groups / self.num_groups) if self.num_groups > 0 else 0.0

    @property
    def total_bytes(self) -> int:
        return self.slots_bytes + self.overflow_bytes

    @property
    def vram_saved_bytes(self) -> int:
        return self.raw_bytes - self.total_bytes

    @property
    def compression_ratio(self) -> float:
        return (self.total_bytes / self.raw_bytes) if self.raw_bytes > 0 else 1.0

    @property
    def reduction_pct(self) -> float:
        return (1.0 - self.compression_ratio) * 100.0

    @property
    def device(self) -> torch.device:
        return self.slots.device

    def to(self, device: torch.device | str) -> CsfFw4CompressedScales:
        return CsfFw4CompressedScales(
            slots=self.slots.to(device=device),
            overflow_raw=self.overflow_raw.to(device=device),
            meta=self.meta,
            orig_shape=self.orig_shape,
            layout=self.layout,
        )


# ============================================================================
# Bit-Compatible Pure-PyTorch Reference Fallback (CPU / Non-AOT Testing)
# ============================================================================


def _encode_csf_reference(
    scales_u8: torch.Tensor,
    group_size: int,
) -> CsfCompressedScales:
    orig_shape = tuple(int(d) for d in scales_u8.shape)
    device = scales_u8.device
    contig = scales_u8.contiguous()
    num_cols = int(contig.shape[-1])
    total_elems = int(contig.numel())
    num_rows = (total_elems // num_cols) if num_cols > 0 else 0
    num_groups = (total_elems + group_size - 1) // group_size if total_elems > 0 else 0

    if total_elems == 0:
        payload = torch.empty((0,), dtype=torch.uint8, device=device)
        offsets = torch.zeros((1,), dtype=torch.int32, device=device)
        meta = torch.tensor(
            [CSF_FORMAT_VERSION, group_size, 0, 0, 0, 4, num_rows, num_cols],
            dtype=torch.int64,
        )
        return CsfCompressedScales(payload, offsets, meta, orig_shape, group_size)

    flat = contig.view(-1).to(device="cpu", dtype=torch.uint8).tolist()
    out_bytes = bytearray()
    offsets_list = [0]

    for g in range(num_groups):
        start = g * group_size
        grp = flat[start : min(start + group_size, total_elems)]
        n = len(grp)

        raw_cost = 2 + ((n + 1) & ~1)
        best_cost = raw_cost
        best_mode = CSF_MODE_RAW
        best_base = 0
        best_key = (best_cost << 16) | (best_mode << 8) | best_base

        for cand in set(grp):
            c1 = c2 = c4 = c8 = c16 = 0
            for x in grp:
                d = (x - cand) & 0xFF
                if d == 0:
                    c1 += 1
                if d < 2:
                    c2 += 1
                if d < 4:
                    c4 += 1
                if d < 8:
                    c8 += 1
                if d < 16:
                    c16 += 1
            for mode, hits in (
                (CSF_MODE_CONST, c1),
                (CSF_MODE_1BIT, c2),
                (CSF_MODE_2BIT, c4),
                (CSF_MODE_3BIT, c8),
                (CSF_MODE_4BIT, c16),
            ):
                exc = n - hits
                if exc <= 31:
                    cost = 2 + _mask_bytes(mode, group_size) + 2 * exc
                    if cost < raw_cost:
                        key = (cost << 16) | (mode << 8) | cand
                        if key < best_key:
                            best_key = key
                            best_cost = cost
                            best_mode = mode
                            best_base = cand

        if best_mode == CSF_MODE_RAW:
            hdr = (CSF_MODE_RAW << 13)
            out_bytes.extend((hdr & 0xFF, (hdr >> 8) & 0xFF))
            out_bytes.extend(grp)
            if n & 1:
                out_bytes.append(0)
        else:
            width = _mode_width(best_mode)
            codes = [0] * group_size
            excs: list[tuple[int, int]] = []
            for pos, x in enumerate(grp):
                d = (x - best_base) & 0xFF
                if d < width:
                    codes[pos] = d
                else:
                    excs.append((pos, x))
            hdr = (best_base & 0xFF) | ((len(excs) & 0x1F) << 8) | ((best_mode & 0x07) << 13)
            out_bytes.extend((hdr & 0xFF, (hdr >> 8) & 0xFF))

            mbytes = _mask_bytes(best_mode, group_size)
            if mbytes > 0:
                bits = {
                    CSF_MODE_1BIT: 1,
                    CSF_MODE_2BIT: 2,
                    CSF_MODE_3BIT: 3,
                    CSF_MODE_4BIT: 4,
                }[best_mode]
                acc = 0
                for pos, c in enumerate(codes):
                    acc |= (c & ((1 << bits) - 1)) << (pos * bits)
                out_bytes.extend(acc.to_bytes(mbytes, "little"))

            for pos, val in excs:
                out_bytes.append(pos & 0xFF)
                out_bytes.append(val & 0xFF)

        offsets_list.append(len(out_bytes))

    payload = torch.tensor(list(out_bytes), dtype=torch.uint8, device=device)
    offsets = torch.tensor(offsets_list, dtype=torch.int32, device=device)
    meta = torch.tensor(
        [
            CSF_FORMAT_VERSION,
            group_size,
            total_elems,
            num_groups,
            len(out_bytes),
            len(offsets_list) * 4,
            num_rows,
            num_cols,
        ],
        dtype=torch.int64,
    )
    return CsfCompressedScales(payload, offsets, meta, orig_shape, group_size)


def _decode_one_group_ref(
    payload_bytes: bytes,
    off: int,
    nbytes: int,
    group_size: int,
    length: int,
) -> bytearray:
    hdr = payload_bytes[off] | (payload_bytes[off + 1] << 8)
    base = hdr & 0xFF
    exc_count = (hdr >> 8) & 0x1F
    mode = (hdr >> 13) & 0x07
    body = off + 2

    if mode == CSF_MODE_RAW:
        return bytearray(payload_bytes[body : body + length])

    out = bytearray([base] * length)
    mbytes = _mask_bytes(mode, group_size)
    if mbytes > 0:
        bits = {
            CSF_MODE_1BIT: 1,
            CSF_MODE_2BIT: 2,
            CSF_MODE_3BIT: 3,
            CSF_MODE_4BIT: 4,
        }[mode]
        mask_int = int.from_bytes(payload_bytes[body : body + mbytes], "little")
        bmask = (1 << bits) - 1
        for i in range(length):
            d = (mask_int >> (i * bits)) & bmask
            out[i] = (base + d) & 0xFF

    exc_off = body + mbytes
    for k in range(exc_count):
        pos = payload_bytes[exc_off + 2 * k]
        val = payload_bytes[exc_off + 2 * k + 1]
        if pos < length:
            out[pos] = val
    return out


def _decode_csf_reference(
    csf: CsfCompressedScales,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    total_elems = csf.raw_bytes
    if total_elems == 0:
        if out is not None:
            return out
        return torch.empty(csf.orig_shape, dtype=torch.uint8, device=csf.device)

    payload_b = bytes(csf.payload.detach().to(device="cpu", dtype=torch.uint8).tolist())
    offsets = csf.group_offsets.detach().to(device="cpu", dtype=torch.int32).tolist()
    G = csf.group_size
    decoded = bytearray()
    for g in range(csf.num_groups):
        length = min(G, total_elems - g * G)
        off = offsets[g]
        decoded.extend(_decode_one_group_ref(payload_b, off, offsets[g + 1] - off, G, length))

    res = torch.tensor(list(decoded), dtype=torch.uint8, device=csf.device).view(csf.orig_shape)
    if out is not None:
        out.copy_(res.view_as(out))
        return out
    return res


def _decode_active_experts_reference(
    csf: CsfCompressedScales,
    expert_ids: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    eids = expert_ids.detach().to(device="cpu", dtype=torch.int32).view(-1).tolist()
    num_active = len(eids)
    expert_bytes = csf.expert_bytes
    num_experts = csf.num_experts
    out_shape = (num_active, *csf.orig_shape[1:])

    if num_active == 0 or expert_bytes == 0:
        if out is not None:
            return out
        return torch.empty(out_shape, dtype=torch.uint8, device=csf.device)

    payload_b = bytes(csf.payload.detach().to(device="cpu", dtype=torch.uint8).tolist())
    offsets = csf.group_offsets.detach().to(device="cpu", dtype=torch.int32).tolist()
    G = csf.group_size
    total_elems = csf.raw_bytes
    result = bytearray()

    for eid in eids:
        if eid < 0 or eid >= num_experts:
            result.extend(bytes(expert_bytes))
            continue
        exp_start = eid * expert_bytes
        exp_end = exp_start + expert_bytes
        first_g = exp_start // G
        last_g = (exp_end - 1) // G
        for g in range(first_g, last_g + 1):
            g_start = g * G
            g_len = min(G, total_elems - g_start)
            grp = _decode_one_group_ref(
                payload_b, offsets[g], offsets[g + 1] - offsets[g], G, g_len
            )
            lo = max(exp_start, g_start) - g_start
            hi = min(exp_end, g_start + g_len) - g_start
            result.extend(grp[lo:hi])

    res = torch.tensor(list(result), dtype=torch.uint8, device=csf.device).view(out_shape)
    if out is not None:
        out.copy_(res.view_as(out))
        return out
    return res


# ============================================================================
# Public Python API
# ============================================================================


def encode_csf_scales(
    scales_u8: torch.Tensor,
    group_size: int = 64,
) -> CsfCompressedScales:
    """Losslessly compress a ``uint8`` expert scale tensor into CSF (`csf_32x2_v1`).

    Uses the AOT SM120 parallel GPU encoder when available (`< 5 ms` per 100 MiB layer),
    falling back to a bit-compatible reference encoder on CPU or non-AOT builds.
    """
    if scales_u8.dtype != torch.uint8:
        raise ValueError(f"scales_u8 must have dtype torch.uint8, got {scales_u8.dtype}")
    if scales_u8.ndim < 1:
        raise ValueError(f"scales_u8 must have ndim >= 1, got shape {tuple(scales_u8.shape)}")
    if group_size not in (32, 64):
        raise ValueError(f"group_size must be 32 or 64, got {group_size}")

    orig_shape = tuple(int(d) for d in scales_u8.shape)
    if scales_u8.is_cuda and enabled():
        ext = _get_ext()
        payload_u8, group_offsets_i32, meta_i64 = ext.qf_csf_encode_scales(
            scales_u8.contiguous(), int(group_size)
        )
        return CsfCompressedScales(
            payload=payload_u8,
            group_offsets=group_offsets_i32,
            meta=meta_i64,
            orig_shape=orig_shape,
            group_size=int(group_size),
        )
    return _encode_csf_reference(scales_u8, int(group_size))


def decode_csf_scales(
    csf: CsfCompressedScales,
    *,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Losslessly decode a full `CsfCompressedScales` container back to `uint8`."""
    if csf.payload.is_cuda and enabled():
        ext = _get_ext()
        use_pdl = _default_pdl() if pdl is None else bool(pdl)
        out_2d = out.view(csf.num_rows, csf.num_cols) if out is not None else None
        decoded = ext.qf_csf_decode_scales(
            csf.payload,
            csf.group_offsets,
            csf.num_rows,
            csf.num_cols,
            csf.group_size,
            out_2d,
            use_pdl,
        )
        if out is not None:
            return out
        return decoded.view(csf.orig_shape)
    return _decode_csf_reference(csf, out=out)


def decode_csf_scales_pair(
    csf1: CsfCompressedScales,
    csf2: CsfCompressedScales,
    *,
    out1: Optional[torch.Tensor] = None,
    out2: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused full decode of BOTH `(csf1, csf2)` scale containers (0-ULP, PDL)."""
    if (
        csf1.payload.is_cuda
        and csf2.payload.is_cuda
        and csf1.group_size == csf2.group_size
        and decode_pair_enabled()
    ):
        ext = _get_ext()
        use_pdl = _default_pdl() if pdl is None else bool(pdl)
        o1 = out1.view(torch.uint8).reshape(-1) if out1 is not None else None
        o2 = out2.view(torch.uint8).reshape(-1) if out2 is not None else None
        y1, y2 = ext.qf_csf_decode_scales_pair(
            csf1.payload,
            csf1.group_offsets,
            csf1.raw_bytes,
            csf2.payload,
            csf2.group_offsets,
            csf2.raw_bytes,
            csf1.group_size,
            o1,
            o2,
            use_pdl,
        )
        r1 = out1 if out1 is not None else y1.view(csf1.orig_shape)
        r2 = out2 if out2 is not None else y2.view(csf2.orig_shape)
        return r1, r2
    r1 = decode_csf_scales(csf1, out=out1, pdl=pdl)
    r2 = decode_csf_scales(csf2, out=out2, pdl=pdl)
    return r1, r2


def decode_active_experts(
    csf: CsfCompressedScales,
    expert_ids: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Expand ONLY the active routed experts into an L2-resident scratch tensor.

    Args:
        csf: Compressed scale tensor whose leading dimension is `num_experts`.
        expert_ids: 1D `int32` tensor `[num_active]` of expert IDs to expand
            (negative sentinel IDs are zero-filled safely for fixed-size CUDA graphs).
        out: Optional pre-allocated contiguous `uint8` scratch buffer of shape
            `[num_active, *csf.orig_shape[1:]]` (or `[num_active, expert_bytes]`).
        pdl: Enable SM120 Programmatic Dependent Launch overlap.

    Returns:
        Contiguous `uint8` tensor of shape `[num_active, *csf.orig_shape[1:]]` (or `out`).
    """
    if expert_ids.ndim != 1:
        expert_ids = expert_ids.reshape(-1)
    if expert_ids.dtype != torch.int32:
        expert_ids = expert_ids.to(dtype=torch.int32)
    expert_ids = expert_ids.contiguous()

    num_active = int(expert_ids.shape[0])
    out_shape = (num_active, *csf.orig_shape[1:])

    if csf.payload.is_cuda and expert_ids.is_cuda and enabled():
        ext = _get_ext()
        use_pdl = _default_pdl() if pdl is None else bool(pdl)
        out_2d = out.view(num_active, csf.expert_bytes) if out is not None else None
        decoded = ext.qf_csf_decode_experts_subset(
            csf.payload,
            csf.group_offsets,
            expert_ids,
            csf.num_experts,
            csf.expert_bytes,
            csf.group_size,
            out_2d,
            use_pdl,
        )
        if out is not None:
            return out
        return decoded.view(out_shape)
    return _decode_active_experts_reference(csf, expert_ids, out=out)


def _scatter_topk_experts_reference(
    csf: CsfCompressedScales,
    topk_ids: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    eids = sorted(
        {
            int(e)
            for e in topk_ids.detach().to(device="cpu", dtype=torch.int32).reshape(-1).tolist()
            if 0 <= int(e) < csf.num_experts
        }
    )
    if not eids or csf.expert_bytes == 0:
        return out
    eids_t = torch.tensor(eids, dtype=torch.int32, device=csf.device)
    sub = _decode_active_experts_reference(csf, eids_t)
    out_view = out.view(torch.uint8).reshape(-1)[: csf.raw_bytes].view(csf.num_experts, csf.expert_bytes)
    sub_2d = sub.view(len(eids), csf.expert_bytes)
    for idx, eid in enumerate(eids):
        out_view[eid].copy_(sub_2d[idx])
    return out


def scatter_topk_experts(
    csf: CsfCompressedScales,
    topk_ids: torch.Tensor,
    out: torch.Tensor,
    *,
    pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Scatter ONLY unique active routed experts into `out[eid]` (0-ULP, CUDA-Graph safe)."""
    ids_i32 = topk_ids.reshape(-1)
    if ids_i32.dtype != torch.int32:
        ids_i32 = ids_i32.to(dtype=torch.int32)
    ids_i32 = ids_i32.contiguous()

    if csf.payload.is_cuda and ids_i32.is_cuda and scatter_enabled():
        ext = _get_ext()
        use_pdl = _default_pdl() if pdl is None else bool(pdl)
        out_u8 = out.view(torch.uint8)
        ext.qf_csf_scatter_topk_experts(
            csf.payload,
            csf.group_offsets,
            ids_i32,
            csf.num_experts,
            csf.expert_bytes,
            csf.group_size,
            out_u8,
            use_pdl,
        )
        return out
    return _scatter_topk_experts_reference(csf, ids_i32, out)


def scatter_topk_experts_pair(
    csf_w13: CsfCompressedScales,
    csf_w2: CsfCompressedScales,
    topk_ids: torch.Tensor,
    w13_out: torch.Tensor,
    w2_out: torch.Tensor,
    *,
    pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused scatter of BOTH active `(w13, w2)` expert scales into shared `[E, ...]` scratch."""
    if csf_w13.num_experts != csf_w2.num_experts:
        raise ValueError(
            f"num_experts mismatch: w13={csf_w13.num_experts} vs w2={csf_w2.num_experts}"
        )
    if csf_w13.group_size != csf_w2.group_size:
        raise ValueError(
            f"group_size mismatch: w13={csf_w13.group_size} vs w2={csf_w2.group_size}"
        )
    ids_i32 = topk_ids.reshape(-1)
    if ids_i32.dtype != torch.int32:
        ids_i32 = ids_i32.to(dtype=torch.int32)
    ids_i32 = ids_i32.contiguous()

    if (
        csf_w13.payload.is_cuda
        and csf_w2.payload.is_cuda
        and ids_i32.is_cuda
        and scatter_enabled()
    ):
        ext = _get_ext()
        use_pdl = _default_pdl() if pdl is None else bool(pdl)
        ext.qf_csf_scatter_topk_experts_pair(
            csf_w13.payload,
            csf_w13.group_offsets,
            csf_w13.expert_bytes,
            csf_w2.payload,
            csf_w2.group_offsets,
            csf_w2.expert_bytes,
            ids_i32,
            csf_w13.num_experts,
            csf_w13.group_size,
            w13_out.view(torch.uint8),
            w2_out.view(torch.uint8),
            use_pdl,
        )
        return w13_out, w2_out

    _scatter_topk_experts_reference(csf_w13, ids_i32, w13_out)
    _scatter_topk_experts_reference(csf_w2, ids_i32, w2_out)
    return w13_out, w2_out


def maybe_compress_mxfp4_inline_csf_scales(
    layer: torch.nn.Module,
    *,
    w13_attr: str = "w13_weight_scale",
    w2_attr: str = "w2_weight_scale",
    runner_config: Optional[object] = None,
    min_experts: int = 64,
) -> bool:
    """Compress eligible Marlin MXFP4 MoE scales into zero-scratch inline G=64 CSF.

    Targets SM120/SM121 NemoChonk-Nano-95B Marlin MXFP4 non-gated ``relu2`` MoE layers
    (``E >= 64``, ``H=768``, ``I=4096``, ``top_k=10``) where BOTH decode
    (``mxfp4_moe_relu2_decode_csf``) and prefill (``mxfp4_moe_relu2_prefill_csf``) decode
    Marlin scales inline in warp registers with **0 B shared scratch** and **0-ULP**.

    Returns True iff the layer's scales were compressed and released.
    """
    if getattr(layer, "_quasar_inline_csf_w1_payload", None) is not None:
        return True
    if not mxfp4_inline_csf_enabled():
        return False
    if getattr(layer, "moe_ep_size", 1) != 1:
        return False
    dispatcher = getattr(layer, "dispatcher", None)
    if getattr(dispatcher, "local_expert_mapping", None) is not None:
        return False
    if (
        getattr(layer, "w13_weight_bias", None) is not None
        or getattr(layer, "w2_weight_bias", None) is not None
    ):
        return False

    cfg = runner_config if runner_config is not None else getattr(layer, "moe_runner_config", None)
    if (
        cfg is None
        or getattr(cfg, "activation", None) != "relu2"
        or getattr(cfg, "is_gated", True)
        or getattr(cfg, "gemm1_alpha", None) is not None
        or getattr(cfg, "no_combine", False)
        or getattr(cfg, "apply_router_weight_on_input", False)
        or getattr(cfg, "paged_expert_info", None) is not None
    ):
        return False
    if getattr(layer, "top_k", 10) != 10:
        return False

    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    s13 = getattr(layer, w13_attr, None)
    s2 = getattr(layer, w2_attr, None)
    if (
        not isinstance(w13, torch.Tensor)
        or not isinstance(w2, torch.Tensor)
        or not isinstance(s13, torch.Tensor)
        or not isinstance(s2, torch.Tensor)
        or not w13.is_cuda
        or not w2.is_cuda
        or not s13.is_cuda
        or not s2.is_cuda
        or w13.device != s13.device
        or w2.device != s13.device
        or s2.device != s13.device
        or w13.dtype != torch.int32
        or w2.dtype != torch.int32
        or not w13.is_contiguous()
        or not w2.is_contiguous()
        or w13.ndim != 3
        or w2.ndim != 3
        or s13.ndim != 3
        or s2.ndim != 3
        or s13.element_size() != 1
        or s2.element_size() != 1
    ):
        return False

    num_experts = int(w13.shape[0])
    if (
        num_experts < min_experts
        or num_experts > 2048
        or int(w2.shape[0]) != num_experts
        or int(s13.shape[0]) != num_experts
        or int(s2.shape[0]) != num_experts
        or int(w13.shape[1]) * 16 != 768
        or int(w13.shape[1]) * int(w13.shape[2]) != 48 * 8192
        or int(w2.shape[1]) * 16 != 4096
        or int(w2.shape[1]) * int(w2.shape[2]) != 256 * 1536
        or int(s13.shape[1]) * int(s13.shape[2]) != 24 * 4096
        or int(s2.shape[1]) * int(s2.shape[2]) != 128 * 768
    ):
        return False

    orig13_shape = tuple(int(d) for d in s13.shape)
    orig2_shape = tuple(int(d) for d in s2.shape)
    orig13_dtype = s13.dtype
    orig2_dtype = s2.dtype
    dev = s13.device

    try:
        csf1 = encode_csf_scales(s13.detach().contiguous().view(torch.uint8), group_size=64)
        csf2 = encode_csf_scales(s2.detach().contiguous().view(torch.uint8), group_size=64)
    except Exception as exc:
        logger.warning(
            "Quasar inline Marlin CSF MXFP4 scale compression failed; keeping raw scales: %s",
            exc,
        )
        return False

    w1_groups = num_experts * 24 * 64
    w2_groups = num_experts * 128 * 12
    if (
        int(csf1.group_offsets.numel()) != w1_groups + 1
        or int(csf2.group_offsets.numel()) != w2_groups + 1
        or (csf1.vram_saved_bytes + csf2.vram_saved_bytes) <= 0
    ):
        return False

    # Zero persistent scratch: decode uses inline warp-register CSF (M<=128) and
    # hybrid transient decode + spill-free prefill (M>128). Preallocate the M<=128
    # decode workspace now (outside capture) so CUDA-graph capture never allocates!
    try:
        from quasar.kernels.mxfp4_moe_sm120 import prealloc as _mxfp4_prealloc

        _mxfp4_prealloc(w13)
    except Exception:
        pass

    layer._quasar_inline_csf_w1_payload = csf1.payload
    layer._quasar_inline_csf_w1_offsets = csf1.group_offsets
    layer._quasar_inline_csf_w2_payload = csf2.payload
    layer._quasar_inline_csf_w2_offsets = csf2.group_offsets

    # Preserve metadata + CSF containers so any fallback path (e.g. batch-invariant mode)
    # can materialize uncompressed scales on-the-fly without ever hitting a 0-byte sentinel.
    layer._quasar_csf_w13_sf = csf1
    layer._quasar_csf_w2_sf = csf2
    layer._quasar_csf_w13_shape = orig13_shape
    layer._quasar_csf_w2_shape = orig2_shape
    layer._quasar_csf_w13_dtype = orig13_dtype
    layer._quasar_csf_w2_dtype = orig2_dtype
    layer._quasar_csf_kind = "mxfp4_inline"
    layer._derived_weight_cache_error = (
        "Online weight updates are not supported after Quasar inline Marlin CSF MoE scale compression."
    )

    sentinel13 = torch.nn.Parameter(
        torch.empty((0,), dtype=orig13_dtype, device=dev), requires_grad=False
    )
    sentinel2 = torch.nn.Parameter(
        torch.empty((0,), dtype=orig2_dtype, device=dev), requires_grad=False
    )

    def _clear_attr(attr_name: str, sentinel: torch.nn.Parameter) -> None:
        if attr_name in layer._parameters:
            layer.register_parameter(attr_name, sentinel)
        elif attr_name in layer._buffers:
            layer.register_buffer(attr_name, sentinel.data, persistent=False)
        elif hasattr(layer, attr_name):
            setattr(layer, attr_name, sentinel)

    _clear_attr(w13_attr, sentinel13)
    _clear_attr(w2_attr, sentinel2)

    global _CSF_PENDING_EMPTY_CACHE
    for old_t in (s13, s2):
        try:
            if old_t.is_cuda and old_t.untyped_storage().nbytes() > 0:
                old_t.untyped_storage().resize_(0)
        except Exception:
            pass
    del s13, s2

    _CSF_INLINE_SUMMARY_STATS[0] += 1
    _CSF_INLINE_SUMMARY_STATS[1] += csf1.raw_bytes + csf2.raw_bytes
    _CSF_INLINE_SUMMARY_STATS[2] += csf1.total_bytes + csf2.total_bytes
    # untyped_storage().resize_(0) already returns GPU memory to PyTorch's caching allocator
    # immediately for the next layer; skip per-layer gc.collect() and batch empty_cache().
    if (_CSF_INLINE_SUMMARY_STATS[0] % _CSF_EMPTY_CACHE_STRIDE) == 0:
        _CSF_PENDING_EMPTY_CACHE = False
        torch.cuda.empty_cache()
    else:
        _CSF_PENDING_EMPTY_CACHE = True
    return True


def maybe_compress_moe_layer_scales(
    layer: torch.nn.Module,
    *,
    w13_attr: str,
    w2_attr: str,
    alias_attrs: tuple[tuple[str, str], ...] = (),
    kind: str = "nvfp4",
    min_experts: int = 64,
    min_layer_scale_bytes: int = 16 * 1024 * 1024,
    group_size: int = 64,
) -> bool:
    """Losslessly compress a MoE layer's resident `(w13, w2)` scale tensors into CSF at load time.

    Replaces the layer's original scale parameters with 0-byte sentinel tensors (so no bypass
    path can ever accidentally read stale scratch) and preallocates one per-device shared
    `[E, ...]` scratch buffer pair reused across all layers.

    Returns True iff the layer was compressed and its original scale tensors were released.
    """
    if getattr(layer, "_quasar_csf_w13_sf", None) is not None:
        return True
    if getattr(layer, "moe_ep_size", 1) != 1:
        return False

    s13 = getattr(layer, w13_attr, None)
    s2 = getattr(layer, w2_attr, None)
    if (
        not isinstance(s13, torch.Tensor)
        or not isinstance(s2, torch.Tensor)
        or not s13.is_cuda
        or not s2.is_cuda
        or s13.device != s2.device
        or s13.element_size() != 1
        or s2.element_size() != 1
        or s13.ndim < 2
        or s2.ndim < 2
        or int(s13.shape[0]) != int(s2.shape[0])
        or int(s13.shape[0]) < min_experts
    ):
        return False

    if not csf_moe_compression_enabled(s13.device):
        return False

    raw_bytes = int(s13.numel()) + int(s2.numel())
    if raw_bytes < min_layer_scale_bytes:
        return False

    orig13_shape = tuple(int(d) for d in s13.shape)
    orig2_shape = tuple(int(d) for d in s2.shape)
    orig13_dtype = s13.dtype
    orig2_dtype = s2.dtype
    dev = s13.device
    codec = csf_codec(kind)
    use_fw4 = codec == "fw4" and (dev.type != "cuda" or fw4_enabled())
    use_fw4_16x4 = (
        use_fw4
        and kind.lower().startswith("nvfp4")
        and len(orig13_shape) == 3
        and len(orig2_shape) == 3
        and (orig13_shape[1] % 128) == 0
        and (orig13_shape[2] % 4) == 0
        and (orig2_shape[1] % 128) == 0
        and (orig2_shape[2] % 4) == 0
        and (dev.type != "cuda" or fw4_nvfp4_16x4_enabled())
    )

    try:
        if use_fw4_16x4:
            csf13: CsfCompressedScales | CsfFw4CompressedScales = encode_csf_fw4_nvfp4_16x4(
                s13.detach().contiguous().view(torch.uint8)
            )
            csf2: CsfCompressedScales | CsfFw4CompressedScales = encode_csf_fw4_nvfp4_16x4(
                s2.detach().contiguous().view(torch.uint8)
            )
            # Safety guard (when QUASAR_CSF_CODEC is not explicitly forced to "fw4"):
            # if wide inter-row scale variance causes >10% overflow in 16x4 tiles, fall
            # back to 6-mode adaptive CSF so VRAM savings & latency never regress.
            if (
                not os.environ.get("QUASAR_CSF_CODEC", "").strip()
                and max(csf13.overflow_ratio, csf2.overflow_ratio) > 0.10
            ):
                csf13 = encode_csf_scales(
                    s13.detach().contiguous().view(torch.uint8), group_size=group_size
                )
                csf2 = encode_csf_scales(
                    s2.detach().contiguous().view(torch.uint8), group_size=group_size
                )
        elif use_fw4:
            csf13 = encode_csf_fw4_scales(s13.detach().contiguous().view(torch.uint8))
            csf2 = encode_csf_fw4_scales(s2.detach().contiguous().view(torch.uint8))
        else:
            csf13 = encode_csf_scales(
                s13.detach().contiguous().view(torch.uint8), group_size=group_size
            )
            csf2 = encode_csf_scales(
                s2.detach().contiguous().view(torch.uint8), group_size=group_size
            )
    except Exception as exc:
        logger.warning("Quasar CSF %s scale compression failed; keeping raw scales: %s", kind, exc)
        return False

    saved = csf13.vram_saved_bytes + csf2.vram_saved_bytes
    if saved <= 0:
        return False

    # Preallocate per-device shared [E, ...] scratch buffer ONCE before CUDA graph capture.
    ensure_csf_layer_scratch(dev, csf13.raw_bytes, csf2.raw_bytes)

    layer._quasar_csf_w13_sf = csf13
    layer._quasar_csf_w2_sf = csf2
    layer._quasar_csf_w13_shape = orig13_shape
    layer._quasar_csf_w2_shape = orig2_shape
    layer._quasar_csf_w13_dtype = orig13_dtype
    layer._quasar_csf_w2_dtype = orig2_dtype
    layer._quasar_csf_kind = kind
    layer._quasar_csf_codec = "fw4" if isinstance(csf13, CsfFw4CompressedScales) else "v1"
    layer._derived_weight_cache_error = (
        "Online weight updates are not supported after Quasar CSF MoE scale compression."
    )

    # Release original per-layer scale tensors via 0-byte typed sentinel parameters.
    sentinel13 = torch.nn.Parameter(
        torch.empty((0,), dtype=orig13_dtype, device=dev), requires_grad=False
    )
    sentinel2 = torch.nn.Parameter(
        torch.empty((0,), dtype=orig2_dtype, device=dev), requires_grad=False
    )

    def _clear_attr(attr_name: str, sentinel: torch.nn.Parameter) -> None:
        if attr_name in layer._parameters:
            layer.register_parameter(attr_name, sentinel)
        elif attr_name in layer._buffers:
            layer.register_buffer(attr_name, sentinel.data, persistent=False)
        elif hasattr(layer, attr_name):
            setattr(layer, attr_name, sentinel)

    old_tensors: list[torch.Tensor] = [s13, s2]
    for a13, a2 in alias_attrs:
        for attr_name in (a13, a2):
            if attr_name:
                old_alias = getattr(layer, attr_name, None)
                if isinstance(old_alias, torch.Tensor):
                    old_tensors.append(old_alias)

    _clear_attr(w13_attr, sentinel13)
    _clear_attr(w2_attr, sentinel2)
    for a13, a2 in alias_attrs:
        if a13:
            _clear_attr(a13, sentinel13)
        if a2:
            _clear_attr(a2, sentinel2)

    global _CSF_PENDING_EMPTY_CACHE
    for old_t in old_tensors:
        try:
            if old_t.is_cuda and old_t.untyped_storage().nbytes() > 0:
                old_t.untyped_storage().resize_(0)
        except Exception:
            pass
    del s13, s2, old_tensors

    stats = _CSF_SUMMARY_STATS.setdefault(kind, [0, 0, 0])
    stats[0] += 1
    stats[1] += raw_bytes
    stats[2] += csf13.total_bytes + csf2.total_bytes
    # untyped_storage().resize_(0) returns VRAM to PyTorch's caching allocator immediately;
    # avoid 48x synchronous full-heap gc.collect() and throttle empty_cache() to every 16 layers.
    if (stats[0] % _CSF_EMPTY_CACHE_STRIDE) == 0:
        _CSF_PENDING_EMPTY_CACHE = False
        torch.cuda.empty_cache()
    else:
        _CSF_PENDING_EMPTY_CACHE = True
    if stats[0] == 1 or (stats[0] % 16) == 0:
        scratch_bytes = csf13.raw_bytes + csf2.raw_bytes
        net_saved_mib = (stats[1] - stats[2] - scratch_bytes) / (1024 * 1024)
        logger.info(
            "Quasar CSF 0-ULP %s MoE scales active: %d layer(s) compressed "
            "(raw=%.1f MiB -> csf=%.1f MiB + %.1f MiB shared scratch, net saved=%+.1f MiB, -%.1f%%)",
            kind.upper(),
            stats[0],
            stats[1] / (1024 * 1024),
            stats[2] / (1024 * 1024),
            scratch_bytes / (1024 * 1024),
            net_saved_mib,
            (1.0 - stats[2] / max(1, stats[1])) * 100.0,
        )
    return True


def materialize_csf_moe_scales(
    layer: torch.nn.Module,
    topk_ids: Optional[torch.Tensor] = None,
    *,
    num_tokens: Optional[int] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Expand a CSF-compressed MoE layer's scales into the per-device shared `[E, ...]` scratch.

    - Decode / verify (`1 <= M <= csf_decode_scatter_max_m()` with 2D GPU `topk_ids`):
      1 single PDL-overlapped `qf_csf_scatter_topk_experts_pair` launch scattering ONLY unique
      active experts directly into `scratch[eid]` (0 CPU sync, 100% CUDA-Graph safe!).
    - Prefill (`M > csf_decode_scatter_max_m()` or `topk_ids is None`):
      full-layer parallel `decode_csf_scales` into the exact same shared scratch buffers.

    Returns `(w13_scale_view, w2_scale_view)` matching the layer's original shapes & dtypes,
    or `None` if this layer is not CSF-compressed.
    """
    csf13: Optional[CsfCompressedScales | CsfFw4CompressedScales] = getattr(
        layer, "_quasar_csf_w13_sf", None
    )
    csf2: Optional[CsfCompressedScales | CsfFw4CompressedScales] = getattr(
        layer, "_quasar_csf_w2_sf", None
    )
    if csf13 is None or csf2 is None:
        return None

    # For zero-scratch inline Marlin CSF layers, NEVER call ensure_csf_layer_scratch()
    # during CUDA-graph capture (fixes dev-v062 capture crash!). If a shared scratch is
    # already preallocated on this device, reuse it; otherwise decode transiently using
    # PyTorch's caching allocator (which uses the CUDA graph's private memory pool during
    # capture, with 0 B persistent scratch and 100% capture safety!).
    if getattr(layer, "_quasar_csf_kind", None) == "mxfp4_inline":
        dev_idx = csf13.device.index if csf13.device.index is not None else 0
        existing = _CSF_SHARED_SCRATCH.get(dev_idx)
        if (
            existing is not None
            and existing[0].numel() >= csf13.raw_bytes
            and existing[1].numel() >= csf2.raw_bytes
        ):
            w13_u8 = existing[0][: csf13.raw_bytes]
            w2_u8 = existing[1][: csf2.raw_bytes]
            decode_csf_scales_pair(csf13, csf2, out1=w13_u8, out2=w2_u8)
        else:
            w13_u8, w2_u8 = decode_csf_scales_pair(csf13, csf2)
            w13_u8 = w13_u8.reshape(-1)
            w2_u8 = w2_u8.reshape(-1)
        w13_view = w13_u8.view(layer._quasar_csf_w13_dtype).view(layer._quasar_csf_w13_shape)
        w2_view = w2_u8.view(layer._quasar_csf_w2_dtype).view(layer._quasar_csf_w2_shape)
        return w13_view, w2_view

    # Reuse preallocated shared scratch when available; if capturing without preallocated
    # scratch, fall back cleanly to transient graph-pool decode instead of crashing.
    dev_idx = csf13.device.index if csf13.device.index is not None else 0
    existing = _CSF_SHARED_SCRATCH.get(dev_idx)
    if (
        existing is not None
        and existing[0].numel() >= csf13.raw_bytes
        and existing[1].numel() >= csf2.raw_bytes
    ):
        buf13, buf2 = existing
    elif not torch.cuda.is_current_stream_capturing():
        buf13, buf2 = ensure_csf_layer_scratch(csf13.device, csf13.raw_bytes, csf2.raw_bytes)
    else:
        buf13 = torch.empty((csf13.raw_bytes,), dtype=torch.uint8, device=csf13.device)
        buf2 = torch.empty((csf2.raw_bytes,), dtype=torch.uint8, device=csf2.device)

    w13_u8 = buf13[: csf13.raw_bytes]
    w2_u8 = buf2[: csf2.raw_bytes]

    m_eff = num_tokens
    if m_eff is None and isinstance(topk_ids, torch.Tensor) and topk_ids.ndim >= 1:
        m_eff = int(topk_ids.shape[0])

    max_scatter_m = csf_decode_scatter_max_m()
    use_scatter = (
        isinstance(topk_ids, torch.Tensor)
        and topk_ids.is_cuda
        and topk_ids.numel() > 0
        and m_eff is not None
        and 1 <= m_eff <= max_scatter_m
        and topk_ids.numel() <= 65535
    )

    if isinstance(csf13, CsfFw4CompressedScales) and isinstance(csf2, CsfFw4CompressedScales):
        if use_scatter:
            scatter_topk_experts_fw4_pair(csf13, csf2, topk_ids, w13_u8, w2_u8)
        elif csf13.layout == "nvfp4_16x4" and csf2.layout == "nvfp4_16x4":
            decode_csf_fw4_nvfp4_16x4_to_128x4(csf13, out=w13_u8)
            decode_csf_fw4_nvfp4_16x4_to_128x4(csf2, out=w2_u8)
        else:
            decode_csf_fw4_scales(csf13, out=w13_u8)
            decode_csf_fw4_scales(csf2, out=w2_u8)
    else:
        if use_scatter and csf13.layout == "linear" and csf2.layout == "linear":
            scatter_topk_experts_pair(csf13, csf2, topk_ids, w13_u8, w2_u8)
        elif csf13.layout == "nvfp4_16x4" and csf2.layout == "nvfp4_16x4":
            decode_nvfp4_16x4_to_128x4(csf13, out=w13_u8)
            decode_nvfp4_16x4_to_128x4(csf2, out=w2_u8)
        else:
            decode_csf_scales_pair(csf13, csf2, out1=w13_u8, out2=w2_u8)

    w13_view = w13_u8.view(layer._quasar_csf_w13_dtype).view(layer._quasar_csf_w13_shape)
    w2_view = w2_u8.view(layer._quasar_csf_w2_dtype).view(layer._quasar_csf_w2_shape)
    return w13_view, w2_view


def verify_bit_exact(
    scales_u8: torch.Tensor,
    csf: CsfCompressedScales,
) -> bool:
    """Return True iff full CSF decode matches `scales_u8` bit-for-bit (`0-ULP`)."""
    decoded = decode_csf_scales(csf)
    return bool(torch.equal(scales_u8.contiguous(), decoded))


# ============================================================================
# 16x4 MMA-Tile-Aligned NVFP4 G=64 CSF Codec (Zero-Overhead Inline MoE Format)
# ============================================================================


def _swizzle_nvfp4_linear_to_128x4(
    scales_linear_u8: torch.Tensor,
) -> torch.Tensor:
    """Swizzle row-major `[E, N, K_sf]` NVFP4 scales into CUTLASS/FlashInfer `128x4` layout."""
    if scales_linear_u8.ndim != 3:
        raise ValueError(f"expected 3D [E, N, K_sf] tensor, got {tuple(scales_linear_u8.shape)}")
    E, N, K_sf = (int(d) for d in scales_linear_u8.shape)
    if (N % 128) != 0 or (K_sf % 4) != 0:
        raise ValueError(f"N ({N}) must be multiple of 128 and K_sf ({K_sf}) multiple of 4")
    return (
        scales_linear_u8.contiguous()
        .view(E, N // 128, 4, 32, K_sf // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .view(E, N, K_sf)
    )


def _reorder_nvfp4_128x4_to_16x4_ref(
    scales_128x4_u8: torch.Tensor,
    num_experts: int,
    n_rows: int,
    k_sf_cols: int,
) -> torch.Tensor:
    """Bit-exact reference reorder: `128x4` swizzled `[E, N, K_sf]` -> `[E, N/16, K/64, 16, 4]`."""
    kq = k_sf_cols // 4
    return (
        scales_128x4_u8.contiguous()
        .view(torch.uint8)
        .view(num_experts, n_rows // 128, kq, 2, 16, 4, 4)
        .permute(0, 1, 5, 3, 2, 4, 6)
        .contiguous()
        .view(num_experts, n_rows // 16, kq, 16, 4)
    )


def _reorder_nvfp4_16x4_to_128x4_ref(
    scales_16x4_u8: torch.Tensor,
    num_experts: int,
    n_rows: int,
    k_sf_cols: int,
) -> torch.Tensor:
    """Bit-exact reference reorder: `[E, N/16, K/64, 16, 4]` -> `128x4` swizzled `[E, N, K_sf]`."""
    kq = k_sf_cols // 4
    return (
        scales_16x4_u8.contiguous()
        .view(torch.uint8)
        .view(num_experts, n_rows // 128, 4, 2, kq, 16, 4)
        .permute(0, 1, 4, 3, 5, 2, 6)
        .contiguous()
        .view(num_experts, n_rows, k_sf_cols)
    )


def encode_nvfp4_16x4(
    scales_128x4_u8: torch.Tensor,
    *,
    num_experts: Optional[int] = None,
    n_rows: Optional[int] = None,
    k_sf_cols: Optional[int] = None,
) -> CsfCompressedScales:
    """Reorder CUTLASS `128x4` NVFP4 scales into `16x4` MMA-tile order and encode as `G=64` CSF.

    Each CSF group `g = ((eid * (N/16) + n16) * (K/64) + ks)` holds the exact 64 bytes
    (`16 adjacent rows x 4 consecutive K-scales`) consumed by one `nvfp4_mma_m16n8k64` warp.
    """
    if scales_128x4_u8.element_size() != 1:
        raise ValueError(
            f"scales_128x4_u8 must be a 1-byte dtype (uint8 or float8_e4m3fn), got {scales_128x4_u8.dtype}"
        )
    if num_experts is None or n_rows is None or k_sf_cols is None:
        if scales_128x4_u8.ndim != 3:
            raise ValueError(
                "Pass a 3D [E, N, K_sf] tensor or explicit (num_experts, n_rows, k_sf_cols)"
            )
        num_experts = int(scales_128x4_u8.shape[0])
        n_rows = int(scales_128x4_u8.shape[1])
        k_sf_cols = int(scales_128x4_u8.shape[2])
    else:
        num_experts = int(num_experts)
        n_rows = int(n_rows)
        k_sf_cols = int(k_sf_cols)

    if (n_rows % 128) != 0 or (k_sf_cols % 4) != 0:
        raise ValueError(
            f"n_rows ({n_rows}) must be multiple of 128 and k_sf_cols ({k_sf_cols}) multiple of 4"
        )
    if int(scales_128x4_u8.numel()) != num_experts * n_rows * k_sf_cols:
        raise ValueError(
            f"numel mismatch: got {scales_128x4_u8.numel()}, expected {num_experts * n_rows * k_sf_cols}"
        )

    orig_shape = (num_experts, n_rows, k_sf_cols)
    contig_u8 = scales_128x4_u8.contiguous().view(torch.uint8)
    if contig_u8.is_cuda and nvfp4_16x4_enabled():
        ext = _get_ext()
        payload_u8, group_offsets_i32, meta_i64 = ext.qf_csf_encode_nvfp4_16x4(
            contig_u8, num_experts, n_rows, k_sf_cols
        )
        return CsfCompressedScales(
            payload=payload_u8,
            group_offsets=group_offsets_i32,
            meta=meta_i64,
            orig_shape=orig_shape,
            group_size=64,
            layout="nvfp4_16x4",
        )

    reordered = _reorder_nvfp4_128x4_to_16x4_ref(contig_u8, num_experts, n_rows, k_sf_cols)
    csf_lin = _encode_csf_reference(reordered, group_size=64)
    meta = csf_lin.meta.clone()
    meta[6] = num_experts * n_rows
    meta[7] = k_sf_cols
    return CsfCompressedScales(
        payload=csf_lin.payload,
        group_offsets=csf_lin.group_offsets,
        meta=meta,
        orig_shape=orig_shape,
        group_size=64,
        layout="nvfp4_16x4",
    )


def decode_nvfp4_16x4_to_128x4(
    csf: CsfCompressedScales,
    *,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Decode a `16x4` NVFP4 CSF container back to standard CUTLASS `128x4` swizzled layout (0-ULP)."""
    if len(csf.orig_shape) != 3:
        raise ValueError(f"expected 3D orig_shape [E, N, K_sf], got {csf.orig_shape}")
    num_experts, n_rows, k_sf_cols = (int(d) for d in csf.orig_shape)

    if csf.payload.is_cuda and nvfp4_16x4_enabled():
        ext = _get_ext()
        use_pdl = _default_pdl() if pdl is None else bool(pdl)
        out_arg = out.view(torch.uint8) if out is not None else None
        decoded = ext.qf_csf_decode_nvfp4_16x4_to_128x4(
            csf.payload,
            csf.group_offsets,
            num_experts,
            n_rows,
            k_sf_cols,
            out_arg,
            use_pdl,
        )
        return out if out is not None else decoded.view(csf.orig_shape)

    csf_16x4 = CsfCompressedScales(
        payload=csf.payload,
        group_offsets=csf.group_offsets,
        meta=csf.meta,
        orig_shape=(num_experts, n_rows // 16, k_sf_cols // 4, 16, 4),
        group_size=64,
        layout="linear",
    )
    decoded_16x4 = _decode_csf_reference(csf_16x4)
    res = _reorder_nvfp4_16x4_to_128x4_ref(decoded_16x4, num_experts, n_rows, k_sf_cols)
    if out is not None:
        out.view(torch.uint8).copy_(res.view_as(out.view(torch.uint8)))
        return out
    return res


def verify_nvfp4_16x4_bit_exact(
    scales_128x4_u8: torch.Tensor,
    csf: CsfCompressedScales,
) -> bool:
    """Return True iff `16x4` CSF decode back to `128x4` matches `scales_128x4_u8` bit-for-bit."""
    decoded = decode_nvfp4_16x4_to_128x4(csf)
    return bool(torch.equal(scales_128x4_u8.contiguous().view(torch.uint8), decoded))


# ============================================================================
# CSF-FW4 Fixed-36B 0-ULP Lossless Codec (Reference + AOT SM120 GPU API)
# ============================================================================


def _encode_csf_fw4_reference(
    scales_u8: torch.Tensor,
    *,
    layout: str = "linear",
    orig_shape_override: Optional[tuple[int, ...]] = None,
    meta_rows_cols: Optional[tuple[int, int]] = None,
) -> CsfFw4CompressedScales:
    orig_shape = (
        orig_shape_override
        if orig_shape_override is not None
        else tuple(int(d) for d in scales_u8.shape)
    )
    device = scales_u8.device
    contig = scales_u8.contiguous().view(torch.uint8)
    total_elems = int(contig.numel())
    if meta_rows_cols is not None:
        num_rows, num_cols = meta_rows_cols
    else:
        num_cols = int(contig.shape[-1])
        num_rows = (total_elems // num_cols) if num_cols > 0 else 0
    num_groups = (
        (total_elems + CSF_FW4_GROUP_SIZE - 1) // CSF_FW4_GROUP_SIZE if total_elems > 0 else 0
    )

    if total_elems == 0:
        slots = torch.empty((0, CSF_FW4_SLOT_WORDS), dtype=torch.int32, device=device)
        ov = torch.empty((0, CSF_FW4_GROUP_SIZE), dtype=torch.uint8, device=device)
        meta = torch.tensor(
            [CSF_FW4_FORMAT_VERSION, CSF_FW4_GROUP_SIZE, 0, 0, 0, 0, num_rows, num_cols],
            dtype=torch.int64,
        )
        return CsfFw4CompressedScales(slots, ov, meta, orig_shape, layout=layout)

    flat = contig.reshape(-1)
    pad = num_groups * CSF_FW4_GROUP_SIZE - total_elems
    if pad > 0:
        # Pad tail with the first element of the last group so min/max is unaffected.
        tail_fill = flat[(num_groups - 1) * CSF_FW4_GROUP_SIZE].expand(pad)
        padded_for_mm = torch.cat([flat, tail_fill], dim=0).view(num_groups, CSF_FW4_GROUP_SIZE)
        padded_zero = torch.cat(
            [flat, torch.zeros((pad,), dtype=torch.uint8, device=device)], dim=0
        ).view(num_groups, CSF_FW4_GROUP_SIZE)
    else:
        padded_for_mm = flat.view(num_groups, CSF_FW4_GROUP_SIZE)
        padded_zero = padded_for_mm

    gmin = padded_for_mm.min(dim=1).values.to(torch.int64)
    gmax = padded_for_mm.max(dim=1).values.to(torch.int64)
    is_ov = (gmax - gmin) > 15
    ov_indices = torch.nonzero(is_ov, as_tuple=False).reshape(-1)
    num_ov = int(ov_indices.numel())
    if num_ov > CSF_FW4_MAX_OVERFLOW_GROUPS:
        raise ValueError(
            f"CSF-FW4 overflow group count ({num_ov}) exceeds 23-bit capacity ({CSF_FW4_MAX_OVERFLOW_GROUPS})"
        )

    slots_i64 = torch.zeros((num_groups, CSF_FW4_SLOT_WORDS), dtype=torch.int64, device=device)
    if num_ov > 0:
        overflow_raw = padded_zero[ov_indices].contiguous()
        ov_seq = torch.arange(num_ov, dtype=torch.int64, device=device)
        slots_i64[ov_indices, 0] = CSF_FW4_OVERFLOW_FLAG | (ov_seq << 9)
    else:
        overflow_raw = torch.empty((0, CSF_FW4_GROUP_SIZE), dtype=torch.uint8, device=device)

    fast_mask = ~is_ov
    if bool(fast_mask.any().item()):
        fast_idx = torch.nonzero(fast_mask, as_tuple=False).reshape(-1)
        f_vals = padded_for_mm[fast_idx].to(torch.int64)
        f_base = gmin[fast_idx]
        deltas = f_vals - f_base.unsqueeze(1)
        if pad > 0 and bool(fast_mask[-1].item()):
            deltas[-1, CSF_FW4_GROUP_SIZE - pad :] = 0
        # Pack 8 nibbles per uint32 word (little-endian).
        deltas_8 = deltas.view(-1, 8, 8)
        shifts = torch.arange(8, dtype=torch.int64, device=device) * 4
        packed_words = (deltas_8 << shifts.view(1, 1, 8)).sum(dim=2)
        slots_i64[fast_idx, 0] = f_base
        slots_i64[fast_idx, 1:] = packed_words

    # Reinterpret low 32 bits as signed int32 (bit-exact uint32 storage).
    slots_i32 = slots_i64.to(torch.int32).contiguous()
    meta = torch.tensor(
        [
            CSF_FW4_FORMAT_VERSION,
            CSF_FW4_GROUP_SIZE,
            total_elems,
            num_groups,
            num_groups * CSF_FW4_SLOT_BYTES,
            num_ov * CSF_FW4_GROUP_SIZE,
            num_rows,
            num_cols,
        ],
        dtype=torch.int64,
    )
    return CsfFw4CompressedScales(slots_i32, overflow_raw, meta, orig_shape, layout=layout)


def _decode_csf_fw4_reference(
    fw4: CsfFw4CompressedScales,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    total_elems = fw4.raw_bytes
    if total_elems == 0:
        if out is not None:
            return out
        return torch.empty(fw4.orig_shape, dtype=torch.uint8, device=fw4.device)

    slots_u64 = fw4.slots.to(torch.int64) & 0xFFFFFFFF
    hdr = slots_u64[:, 0]
    base = (hdr & 0xFF).unsqueeze(1)
    is_ov = (hdr & CSF_FW4_OVERFLOW_FLAG) != 0

    words = slots_u64[:, 1:]  # [num_groups, 8]
    shifts = torch.arange(8, dtype=torch.int64, device=fw4.device) * 4
    nibbles = ((words.unsqueeze(2) >> shifts.view(1, 1, 8)) & 0xF).reshape(
        fw4.num_groups, CSF_FW4_GROUP_SIZE
    )
    decoded = (base + nibbles).to(torch.uint8)

    if bool(is_ov.any().item()):
        ov_pos = torch.nonzero(is_ov, as_tuple=False).reshape(-1)
        ov_idx = (hdr[ov_pos] >> 9).to(torch.long)
        decoded[ov_pos] = fw4.overflow_raw[ov_idx]

    res = decoded.reshape(-1)[:total_elems].contiguous().view(fw4.orig_shape)
    if out is not None:
        out.view(torch.uint8).reshape(-1).copy_(res.reshape(-1))
        return out
    return res


def encode_csf_fw4_scales(scales_u8: torch.Tensor) -> CsfFw4CompressedScales:
    """Losslessly compress a 1-byte scale tensor into fixed-36B CSF-FW4 (`csf_fw4_v1`, G=64)."""
    if scales_u8.element_size() != 1:
        raise ValueError(f"scales_u8 must be a 1-byte dtype, got {scales_u8.dtype}")
    if scales_u8.ndim < 1:
        raise ValueError(f"scales_u8 must have ndim >= 1, got shape {tuple(scales_u8.shape)}")

    orig_shape = tuple(int(d) for d in scales_u8.shape)
    contig_u8 = scales_u8.contiguous().view(torch.uint8)
    if contig_u8.is_cuda and fw4_enabled():
        ext = _get_ext()
        slots_i32, ov_u8, meta_i64 = ext.qf_csf_fw4_encode_scales(contig_u8)
        return CsfFw4CompressedScales(
            slots=slots_i32,
            overflow_raw=ov_u8,
            meta=meta_i64,
            orig_shape=orig_shape,
            layout="linear",
        )
    return _encode_csf_fw4_reference(contig_u8, layout="linear")


def decode_csf_fw4_scales(
    fw4: CsfFw4CompressedScales,
    *,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Losslessly decode a linear `CsfFw4CompressedScales` container back to `uint8` (0-ULP)."""
    if fw4.slots.is_cuda and fw4_enabled():
        ext = _get_ext()
        use_pdl = _default_pdl() if pdl is None else bool(pdl)
        out_arg = (
            out.view(torch.uint8).reshape(fw4.num_rows, fw4.num_cols)
            if out is not None
            else None
        )
        decoded = ext.qf_csf_fw4_decode_scales(
            fw4.slots,
            fw4.overflow_raw,
            fw4.num_rows,
            fw4.num_cols,
            out_arg,
            use_pdl,
        )
        return out if out is not None else decoded.view(fw4.orig_shape)
    return _decode_csf_fw4_reference(fw4, out=out)


def encode_csf_fw4_nvfp4_16x4(
    scales_128x4_u8: torch.Tensor,
    *,
    num_experts: Optional[int] = None,
    n_rows: Optional[int] = None,
    k_sf_cols: Optional[int] = None,
) -> CsfFw4CompressedScales:
    """Reorder CUTLASS `128x4` NVFP4 scales into `16x4` MMA-tile order and encode as CSF-FW4."""
    if scales_128x4_u8.element_size() != 1:
        raise ValueError(
            f"scales_128x4_u8 must be a 1-byte dtype, got {scales_128x4_u8.dtype}"
        )
    if num_experts is None or n_rows is None or k_sf_cols is None:
        if scales_128x4_u8.ndim != 3:
            raise ValueError(
                "Pass a 3D [E, N, K_sf] tensor or explicit (num_experts, n_rows, k_sf_cols)"
            )
        num_experts = int(scales_128x4_u8.shape[0])
        n_rows = int(scales_128x4_u8.shape[1])
        k_sf_cols = int(scales_128x4_u8.shape[2])
    else:
        num_experts = int(num_experts)
        n_rows = int(n_rows)
        k_sf_cols = int(k_sf_cols)

    if (n_rows % 128) != 0 or (k_sf_cols % 4) != 0:
        raise ValueError(
            f"n_rows ({n_rows}) must be multiple of 128 and k_sf_cols ({k_sf_cols}) multiple of 4"
        )
    if int(scales_128x4_u8.numel()) != num_experts * n_rows * k_sf_cols:
        raise ValueError(
            f"numel mismatch: got {scales_128x4_u8.numel()}, expected {num_experts * n_rows * k_sf_cols}"
        )

    orig_shape = (num_experts, n_rows, k_sf_cols)
    contig_u8 = scales_128x4_u8.contiguous().view(torch.uint8)
    if contig_u8.is_cuda and fw4_nvfp4_16x4_enabled():
        ext = _get_ext()
        slots_i32, ov_u8, meta_i64 = ext.qf_csf_fw4_encode_nvfp4_16x4(
            contig_u8, num_experts, n_rows, k_sf_cols
        )
        return CsfFw4CompressedScales(
            slots=slots_i32,
            overflow_raw=ov_u8,
            meta=meta_i64,
            orig_shape=orig_shape,
            layout="nvfp4_16x4",
        )

    reordered = _reorder_nvfp4_128x4_to_16x4_ref(contig_u8, num_experts, n_rows, k_sf_cols)
    return _encode_csf_fw4_reference(
        reordered,
        layout="nvfp4_16x4",
        orig_shape_override=orig_shape,
        meta_rows_cols=(num_experts * n_rows, k_sf_cols),
    )


def decode_csf_fw4_nvfp4_16x4_to_128x4(
    fw4: CsfFw4CompressedScales,
    *,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Decode a `16x4` CSF-FW4 container back to CUTLASS `128x4` swizzled layout (0-ULP)."""
    if len(fw4.orig_shape) != 3:
        raise ValueError(f"expected 3D orig_shape [E, N, K_sf], got {fw4.orig_shape}")
    num_experts, n_rows, k_sf_cols = (int(d) for d in fw4.orig_shape)

    if fw4.slots.is_cuda and fw4_nvfp4_16x4_enabled():
        ext = _get_ext()
        use_pdl = _default_pdl() if pdl is None else bool(pdl)
        out_arg = out.view(torch.uint8) if out is not None else None
        decoded = ext.qf_csf_fw4_decode_nvfp4_16x4_to_128x4(
            fw4.slots,
            fw4.overflow_raw,
            num_experts,
            n_rows,
            k_sf_cols,
            out_arg,
            use_pdl,
        )
        return out if out is not None else decoded.view(fw4.orig_shape)

    fw4_16x4 = CsfFw4CompressedScales(
        slots=fw4.slots,
        overflow_raw=fw4.overflow_raw,
        meta=fw4.meta,
        orig_shape=(num_experts, n_rows // 16, k_sf_cols // 4, 16, 4),
        layout="linear",
    )
    decoded_16x4 = _decode_csf_fw4_reference(fw4_16x4)
    res = _reorder_nvfp4_16x4_to_128x4_ref(decoded_16x4, num_experts, n_rows, k_sf_cols)
    if out is not None:
        out.view(torch.uint8).reshape(-1).copy_(res.reshape(-1))
        return out
    return res


def scatter_topk_experts_fw4_pair(
    fw4_w13: CsfFw4CompressedScales,
    fw4_w2: CsfFw4CompressedScales,
    topk_ids: torch.Tensor,
    w13_out: torch.Tensor,
    w2_out: torch.Tensor,
    *,
    pdl: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused scatter of BOTH active `(w13, w2)` CSF-FW4 scales into `[E, ...]` scratch."""
    if fw4_w13.num_experts != fw4_w2.num_experts:
        raise ValueError(
            f"num_experts mismatch: w13={fw4_w13.num_experts} vs w2={fw4_w2.num_experts}"
        )
    ids_i32 = topk_ids.reshape(-1)
    if ids_i32.dtype != torch.int32:
        ids_i32 = ids_i32.to(dtype=torch.int32)
    ids_i32 = ids_i32.contiguous()

    is_16x4 = fw4_w13.layout == "nvfp4_16x4" and fw4_w2.layout == "nvfp4_16x4"
    if fw4_w13.slots.is_cuda and fw4_w2.slots.is_cuda and ids_i32.is_cuda:
        ext = _get_ext()
        use_pdl = _default_pdl() if pdl is None else bool(pdl)
        if is_16x4 and fw4_scatter_nvfp4_16x4_enabled():
            ext.qf_csf_fw4_scatter_topk_nvfp4_16x4_pair(
                fw4_w13.slots,
                fw4_w13.overflow_raw,
                int(fw4_w13.orig_shape[1]),
                int(fw4_w13.orig_shape[2]),
                fw4_w2.slots,
                fw4_w2.overflow_raw,
                int(fw4_w2.orig_shape[1]),
                int(fw4_w2.orig_shape[2]),
                ids_i32,
                fw4_w13.num_experts,
                w13_out.view(torch.uint8),
                w2_out.view(torch.uint8),
                use_pdl,
            )
            return w13_out, w2_out
        if not is_16x4 and fw4_scatter_enabled():
            ext.qf_csf_fw4_scatter_topk_experts_pair(
                fw4_w13.slots,
                fw4_w13.overflow_raw,
                fw4_w13.expert_bytes,
                fw4_w2.slots,
                fw4_w2.overflow_raw,
                fw4_w2.expert_bytes,
                ids_i32,
                fw4_w13.num_experts,
                w13_out.view(torch.uint8),
                w2_out.view(torch.uint8),
                use_pdl,
            )
            return w13_out, w2_out

    # Reference fallback
    full13 = (
        decode_csf_fw4_nvfp4_16x4_to_128x4(fw4_w13)
        if is_16x4
        else decode_csf_fw4_scales(fw4_w13)
    ).view(fw4_w13.num_experts, fw4_w13.expert_bytes)
    full2 = (
        decode_csf_fw4_nvfp4_16x4_to_128x4(fw4_w2)
        if is_16x4
        else decode_csf_fw4_scales(fw4_w2)
    ).view(fw4_w2.num_experts, fw4_w2.expert_bytes)
    out13_v = w13_out.view(torch.uint8).reshape(-1)[: fw4_w13.raw_bytes].view(
        fw4_w13.num_experts, fw4_w13.expert_bytes
    )
    out2_v = w2_out.view(torch.uint8).reshape(-1)[: fw4_w2.raw_bytes].view(
        fw4_w2.num_experts, fw4_w2.expert_bytes
    )
    for eid in sorted(
        {
            int(e)
            for e in ids_i32.detach().cpu().tolist()
            if 0 <= int(e) < fw4_w13.num_experts
        }
    ):
        out13_v[eid].copy_(full13[eid])
        out2_v[eid].copy_(full2[eid])
    return w13_out, w2_out


def verify_fw4_bit_exact(
    scales_u8: torch.Tensor,
    fw4: CsfFw4CompressedScales,
) -> bool:
    """Return True iff full linear CSF-FW4 decode matches `scales_u8` bit-for-bit (0-ULP)."""
    decoded = decode_csf_fw4_scales(fw4)
    return bool(torch.equal(scales_u8.contiguous().view(torch.uint8), decoded))


def verify_fw4_nvfp4_16x4_bit_exact(
    scales_128x4_u8: torch.Tensor,
    fw4: CsfFw4CompressedScales,
) -> bool:
    """Return True iff `16x4` CSF-FW4 decode back to `128x4` matches `scales_128x4_u8` bit-for-bit."""
    decoded = decode_csf_fw4_nvfp4_16x4_to_128x4(fw4)
    return bool(torch.equal(scales_128x4_u8.contiguous().view(torch.uint8), decoded))


# ============================================================================
# Realistic Synthetic Scale Generators & Standalone Verification + Benchmark
# ============================================================================


def _make_realistic_mxfp4_ue8m0_scales(
    shape: tuple[int, ...],
    device: torch.device,
    *,
    block_size: int = 32,
    outlier_prob: float = 0.015,
) -> torch.Tensor:
    """Generate realistic MXFP4 block-32 UE8M0 scales matching NemoChonk-Nano-95B.

    Trained LLM weight blocks of 32 elements have tightly clustered max exponents
    (95%+ within `{base, base+1}` per neuron/tile plus rare channel outliers).
    """
    n_rows = int(math.prod(shape[:-1])) if len(shape) > 1 else 1
    n_cols = int(shape[-1])
    # Per-row base exponent in [119..123]
    row_base = torch.randint(119, 124, (n_rows, 1), device=device, dtype=torch.int16)
    # Tightly clustered binary exponent offset (+0 or +1) with realistic ~70/30 split
    u = torch.rand((n_rows, n_cols), device=device)
    delta = (u > 0.65).to(torch.int16)
    # Inject rare +-2/+3 exponent outliers
    out_mask = u > (1.0 - outlier_prob)
    out_delta = torch.randint(-2, 4, (n_rows, n_cols), device=device, dtype=torch.int16)
    vals = torch.where(out_mask, row_base + out_delta, row_base + delta)
    return vals.clamp(1, 253).to(torch.uint8).view(shape)


def _make_realistic_nvfp4_ue4m3_scales(
    shape: tuple[int, ...],
    device: torch.device,
    *,
    clustered: bool = False,
) -> torch.Tensor:
    """Generate realistic NVFP4 block-16 UE4M3 scales matching Agent-Venus-125B & Qwen4-35B.

    Non-negative FP8 E4M3 codes (`0..126`): standard Gaussian weight blocks span
    ~10-14 consecutive codes (~1.5 octaves); calibrated/clustered blocks span ~6-8 codes.
    """
    n_rows = int(math.prod(shape[:-1])) if len(shape) > 1 else 1
    n_cols = int(shape[-1])
    row_base = torch.randint(44, 68, (n_rows, 1), device=device, dtype=torch.float32)
    sigma = 1.6 if clustered else 2.8
    # Skewed log-normal-like spread around row_base (models max_16(|N(0, sigma)|) in E4M3)
    noise = torch.randn((n_rows, n_cols), device=device) * sigma
    vals = (row_base + noise).round().clamp(1, 126).to(torch.uint8)
    # Inject rare heavy-tail outliers (~0.5%)
    out_mask = torch.rand((n_rows, n_cols), device=device) < 0.005
    outliers = torch.randint(80, 126, (n_rows, n_cols), device=device, dtype=torch.uint8)
    return torch.where(out_mask, outliers, vals).view(shape)


def _bench_cold_l2(
    fn,
    flush_buf: torch.Tensor,
    *,
    warmup: int = 8,
    iters: int = 40,
) -> float:
    """Measure median latency in microseconds with Cold-L2 cache flush before each iter."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times_us: list[float] = []
    for _ in range(iters):
        flush_buf.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_us.append(start.elapsed_time(end) * 1e3)
    times_us.sort()
    return times_us[len(times_us) // 2]


def _bench_ms(fn, *, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    times_ms.sort()
    return times_ms[len(times_ms) // 2]


def verify_and_benchmark(
    flush_mib: int = 208,
) -> None:
    """Standalone bit-exactness verification + Cold-L2 benchmark across flagship models."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    print(
        f"=== Quasar CSF Scale Compression (`csf_32x2_v1`) Verification & Benchmark "
        f"[device={device}, aot_cuda={enabled()}] ==="
    )

    # 1. Exhaustive edge-case & stress bit-exactness suite (both G=32 and G=64)
    print("\n[1] 0-ULP Bit-Exactness Stress Suite (group_size in {32, 64}):")
    stress_cases: list[tuple[str, torch.Tensor]] = [
        ("tiny_1x1", torch.tensor([[127]], dtype=torch.uint8, device=device)),
        ("odd_tail_17x53", torch.randint(118, 123, (17, 53), dtype=torch.uint8, device=device)),
        ("near64_5x63", torch.randint(48, 64, (5, 63), dtype=torch.uint8, device=device)),
        ("over64_5x65", torch.randint(48, 64, (5, 65), dtype=torch.uint8, device=device)),
        ("constant_zero", torch.zeros((32, 128), dtype=torch.uint8, device=device)),
        ("constant_0xFF", torch.full((32, 128), 255, dtype=torch.uint8, device=device)),
        (
            "wraparound_254_255_0_1",
            torch.tensor([254, 255, 0, 1], dtype=torch.uint8, device=device)
            .repeat(64, 32),
        ),
        (
            "alternating_0x00_0xFF",
            torch.tensor([0, 255], dtype=torch.uint8, device=device).repeat(64, 64),
        ),
        (
            "uniform_random_all_outliers",
            torch.randint(0, 256, (64, 256), dtype=torch.uint8, device=device),
        ),
        (
            "mxfp4_ue8m0_clustered",
            _make_realistic_mxfp4_ue8m0_scales((64, 256), device),
        ),
        (
            "nvfp4_ue4m3_normal",
            _make_realistic_nvfp4_ue4m3_scales((64, 256), device, clustered=False),
        ),
        (
            "nvfp4_ue4m3_clustered",
            _make_realistic_nvfp4_ue4m3_scales((64, 256), device, clustered=True),
        ),
    ]

    for gsize in (32, 64):
        for name, tensor in stress_cases:
            csf = encode_csf_scales(tensor, group_size=gsize)
            ok_full = verify_bit_exact(tensor, csf)
            assert ok_full, f"Full decode mismatch on {name} (G={gsize})"

            # Verify active-expert subset decode (including out-of-range sentinel -1)
            e_count = tensor.shape[0]
            active_ids = torch.tensor(
                [0, e_count - 1, min(3, e_count - 1), -1],
                dtype=torch.int32,
                device=device,
            )
            sub = decode_active_experts(csf, active_ids)
            for idx, eid in enumerate(active_ids.tolist()):
                expected = (
                    torch.zeros_like(tensor[0]) if eid < 0 else tensor[eid]
                )
                assert torch.equal(sub[idx], expected), (
                    f"Subset decode mismatch on {name} (G={gsize}, eid={eid})"
                )

            if gsize == 64:
                print(
                    f"  PASS [G={gsize}] {name:<28} | raw={csf.raw_bytes:>7,} B -> "
                    f"payload={csf.payload_bytes:>7,} B ({csf.payload_ratio * 100:5.1f}%) | "
                    f"total={csf.total_bytes:>7,} B (saved {csf.reduction_pct:+5.1f}%)"
                )

    print("  All 24 stress configurations (G=32 & G=64, full + subset) passed 100% bit-exact!")

    if device.type != "cuda" or not enabled():
        print(
            "\nAOT SM120 CUDA extension not active on this host; skipping GPU Cold-L2 benchmarks."
        )
        return

    # 2. Flagship model compression & Cold-L2 performance benchmarks
    print("\n[2] Flagship Model Compression, VRAM Savings & Cold-L2 Benchmarks (G=64):")
    flush_buf = torch.empty(flush_mib * 1024 * 1024 // 4, dtype=torch.int32, device=device)

    flagship_specs = [
        # (name, layers, kind, w1_shape, w2_shape)
        (
            "Agent-Venus-125B (48L, NVFP4 UE4M3)",
            48,
            "nvfp4",
            (512, 1280, 160),  # 100 MiB/layer
            (512, 2560, 40),   # 50 MiB/layer
        ),
        (
            "NemoChonk-Nano-95B (31L, MXFP4 UE8M0)",
            31,
            "mxfp4",
            (512, 4096, 24),   # 48 MiB/layer
            (512, 768, 128),   # 48 MiB/layer
        ),
        (
            "Qwen4-35B (40L, NVFP4 UE4M3)",
            40,
            "nvfp4",
            (256, 1024, 128),  # 32 MiB/layer
            (256, 2048, 32),   # 16 MiB/layer
        ),
    ]

    for model_name, num_layers, kind, s1, s2 in flagship_specs:
        if kind == "mxfp4":
            t1 = _make_realistic_mxfp4_ue8m0_scales(s1, device)
            t2 = _make_realistic_mxfp4_ue8m0_scales(s2, device)
        else:
            t1 = _make_realistic_nvfp4_ue4m3_scales(s1, device, clustered=False)
            t2 = _make_realistic_nvfp4_ue4m3_scales(s2, device, clustered=False)

        c1 = encode_csf_scales(t1, group_size=64)
        c2 = encode_csf_scales(t2, group_size=64)
        assert verify_bit_exact(t1, c1), f"{model_name} w1 decode mismatch!"
        assert verify_bit_exact(t2, c2), f"{model_name} w2 decode mismatch!"

        layer_raw = c1.raw_bytes + c2.raw_bytes
        layer_tot = c1.total_bytes + c2.total_bytes
        layer_saved = layer_raw - layer_tot
        model_raw_gib = (layer_raw * num_layers) / (1024**3)
        model_csf_gib = (layer_tot * num_layers) / (1024**3)
        model_saved_gib = (layer_saved * num_layers) / (1024**3)
        red_pct = (1.0 - layer_tot / layer_raw) * 100.0

        # Encode latency (1 layer w1 + w2, projected to full model)
        enc_ms = _bench_ms(
            lambda: (encode_csf_scales(t1, 64), encode_csf_scales(t2, 64)),
            warmup=2,
            iters=6,
        )

        # Full decode Cold-L2 bandwidth on w1
        out_full = torch.empty_like(t1)
        dec_full_us = _bench_cold_l2(
            lambda: decode_csf_scales(c1, out=out_full), flush_buf
        )
        dec_bw_gbs = (c1.raw_bytes / (dec_full_us * 1e-6)) / 1e9

        # Active-expert subset expansion (K=10 for M=1, K=80 for M=16)
        e_total = s1[0]
        ids_k10 = torch.randperm(e_total, device=device, dtype=torch.int32)[:10].contiguous()
        ids_k80 = torch.randperm(e_total, device=device, dtype=torch.int32)[
            : min(80, e_total)
        ].contiguous()
        scratch_k10 = torch.empty((10, *s1[1:]), dtype=torch.uint8, device=device)
        scratch_k80 = torch.empty(
            (ids_k80.numel(), *s1[1:]), dtype=torch.uint8, device=device
        )

        sub10 = decode_active_experts(c1, ids_k10, out=scratch_k10)
        assert torch.equal(sub10, t1[ids_k10.long()]), f"{model_name} K=10 subset mismatch!"

        k10_us = _bench_cold_l2(
            lambda: decode_active_experts(c1, ids_k10, out=scratch_k10), flush_buf
        )
        k80_us = _bench_cold_l2(
            lambda: decode_active_experts(c1, ids_k80, out=scratch_k80), flush_buf
        )

        scatter_msg = ""
        if scatter_enabled():
            out_s1 = torch.zeros_like(t1)
            out_s2 = torch.zeros_like(t2)
            topk_m1 = ids_k10.view(1, 10)
            topk_m16 = torch.randint(0, e_total, (16, 10), device=device, dtype=torch.int32)
            scatter_topk_experts_pair(c1, c2, topk_m1, out_s1, out_s2)
            for eid in ids_k10.tolist():
                assert torch.equal(out_s1[eid], t1[eid]), f"{model_name} scatter w1 mismatch!"
                assert torch.equal(out_s2[eid], t2[eid]), f"{model_name} scatter w2 mismatch!"
            out_s1.zero_()
            out_s2.zero_()
            scatter_topk_experts_pair(c1, c2, topk_m16, out_s1, out_s2)
            for eid in torch.unique(topk_m16).tolist():
                assert torch.equal(out_s1[eid], t1[eid]), f"{model_name} M=16 scatter w1 mismatch!"
                assert torch.equal(out_s2[eid], t2[eid]), f"{model_name} M=16 scatter w2 mismatch!"
            sc_m1_us = _bench_cold_l2(
                lambda: scatter_topk_experts_pair(c1, c2, topk_m1, out_s1, out_s2), flush_buf
            )
            sc_m16_us = _bench_cold_l2(
                lambda: scatter_topk_experts_pair(c1, c2, topk_m16, out_s1, out_s2), flush_buf
            )
            scatter_msg = (
                f"\n    Fused w1+w2 topk scatter (Cold-L2, 1 launch): "
                f"M=1 (K=10) -> {sc_m1_us:.1f} us ({sc_m1_us * num_layers / 1000.0:.2f} ms/{num_layers}L) | "
                f"M=16 (16x10) -> {sc_m16_us:.1f} us ({sc_m16_us * num_layers / 1000.0:.2f} ms/{num_layers}L)"
            )

        print(f"\n  {model_name}")
        print(
            f"    Scales ({num_layers}L): {model_raw_gib:.2f} GiB -> {model_csf_gib:.2f} GiB "
            f"(saved {model_saved_gib:.2f} GiB / {model_saved_gib * 1024:.0f} MiB, "
            f"-{red_pct:.1f}%, ratio={layer_tot / layer_raw:.3f})"
        )
        print(
            f"    Encode: {enc_ms:.2f} ms/layer (~{enc_ms * num_layers:.1f} ms full model) | "
            f"Full decode (w1): {dec_full_us:.1f} us ({dec_bw_gbs:.1f} GB/s eff out)"
        )
        print(
            f"    Active-expert subset (w1, Cold-L2): "
            f"K=10/{e_total} -> {k10_us:.1f} us ({scratch_k10.numel() / (1024**2):.2f} MiB L2 scratch) | "
            f"K={ids_k80.numel()}/{e_total} -> {k80_us:.1f} us ({scratch_k80.numel() / (1024**2):.2f} MiB)"
            f"{scatter_msg}"
        )


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = float(af.norm().item() * bf.norm().item())
    if denom == 0.0:
        return 1.0 if torch.equal(a, b) else 0.0
    return float(torch.dot(af, bf).item() / denom)


def _verify_cuda_graph_5x(fn, ref_out: torch.Tensor, out_buf: torch.Tensor, label: str) -> None:
    """Capture `fn()` writing into `out_buf` in a CUDA Graph and verify 5/5 bit-exact replays."""
    # Warmup on side stream before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for rep in range(5):
        out_buf.zero_()
        g.replay()
        torch.cuda.synchronize()
        max_err = float((out_buf.float() - ref_out.float()).abs().max().item())
        assert torch.equal(out_buf, ref_out), (
            f"CUDA-Graph replay {rep + 1}/5 mismatch on {label}: max_abs_err={max_err}"
        )


def verify_and_benchmark_inline_csf(
    flush_mib: int = 208,
) -> None:
    """End-to-end verification + Cold-L2 benchmark for Zero-Overhead Inline CSF Decompression.

    Covers:
      1. 0-ULP bit-exactness & compression ratio of 16x4 NVFP4 CSF vs flat 128x4 CSF.
      2. Agent-Venus-125B (H=2560, I=640, E=512, K=10) & Qwen4-35B (H=2048, I=512, E=256, K=8):
         `qf_persistent_hc_moe_with_shared_csf` vs uncompressed across M=1,2,4,8,16
         (0-ULP parity, 5/5 CUDA-Graph replay, Cold-L2 us speedup/overhead).
      3. NemoChonk-Nano-95B (E=512, K=10, H=768, I=4096):
         `mxfp4_moe_relu2_decode_csf` vs uncompressed across M=1,2,4,8,16 (W4A8 + BF16 + fc2_norm)
         (0-ULP parity, 5/5 CUDA-Graph replay, Cold-L2 us speedup/overhead).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    print(
        f"=== Quasar Zero-Overhead Inline CSF Scale Decompression Verification & Benchmark "
        f"[device={device}, nvfp4_16x4={nvfp4_16x4_enabled()}, "
        f"inline_hc={inline_hc_moe_csf_enabled()}, "
        f"inline_mxfp4_decode={inline_mxfp4_moe_csf_enabled()}, "
        f"inline_mxfp4_prefill={inline_mxfp4_moe_prefill_csf_enabled()}] ==="
    )

    # ------------------------------------------------------------------
    # [1] 16x4 NVFP4 CSF Codec: 0-ULP Bit-Exactness & Compression Ratio
    # ------------------------------------------------------------------
    print("\n[1] 16x4 MMA-Tile-Aligned NVFP4 CSF Codec (0-ULP & Compression vs Flat 128x4):")
    codec_cases: list[tuple[str, torch.Tensor]] = [
        ("edge_const_zero_2x128x16", torch.zeros((2, 128, 16), dtype=torch.uint8, device=device)),
        ("edge_const_0x7E_2x128x16", torch.full((2, 128, 16), 0x7E, dtype=torch.uint8, device=device)),
        ("edge_random_raw_4x256x32", torch.randint(0, 256, (4, 256, 32), dtype=torch.uint8, device=device)),
        (
            "qwen4_w13_swizzled_16x1024x128",
            _swizzle_nvfp4_linear_to_128x4(
                _make_realistic_nvfp4_ue4m3_scales((16, 1024, 128), device, clustered=False)
            ),
        ),
        (
            "venus_w13_swizzled_16x1280x160",
            _swizzle_nvfp4_linear_to_128x4(
                _make_realistic_nvfp4_ue4m3_scales((16, 1280, 160), device, clustered=False)
            ),
        ),
        (
            "venus_w2_swizzled_16x2560x40",
            _swizzle_nvfp4_linear_to_128x4(
                _make_realistic_nvfp4_ue4m3_scales((16, 2560, 40), device, clustered=False)
            ),
        ),
    ]
    for name, s128 in codec_cases:
        csf_16x4 = encode_nvfp4_16x4(s128)
        assert verify_nvfp4_16x4_bit_exact(s128, csf_16x4), f"16x4 decode mismatch on {name}"
        csf_flat = encode_csf_scales(s128, group_size=64)
        assert verify_bit_exact(s128, csf_flat), f"flat decode mismatch on {name}"
        print(
            f"  PASS {name:<32} | raw={csf_16x4.raw_bytes:>9,} B | "
            f"flat128x4 saved={csf_flat.reduction_pct:+5.1f}% | "
            f"16x4 saved={csf_16x4.reduction_pct:+5.1f}% "
            f"(delta={csf_16x4.reduction_pct - csf_flat.reduction_pct:+4.1f} pp)"
        )

    if device.type != "cuda" or not enabled():
        print("\nCUDA AOT extension not active on this host; skipping live GPU MoE benchmarks.")
        return

    ext = _get_ext()
    flush_buf = torch.empty(flush_mib * 1024 * 1024 // 4, dtype=torch.int32, device=device)

    # ------------------------------------------------------------------
    # [2] Persistent HC NVFP4 MoE: Agent-Venus-125B & Qwen4-35B (M=1..16)
    # ------------------------------------------------------------------
    if inline_hc_moe_csf_enabled():
        print("\n[2] Persistent HC NVFP4 MoE Inline 16x4 CSF (0 extra launch, 0 B shared scratch):")
        hc_specs = [
            ("Agent-Venus-125B", 48, 2560, 640, 512, 10, 1, True),
            ("Qwen4-35B", 40, 2048, 512, 256, 8, 0, False),
        ]
        for model_name, num_layers, H, I, E, K, score_func, use_bias in hc_specs:
            torch.manual_seed(123)
            gate_w = (torch.randn((E, H), device=device, dtype=torch.bfloat16) * 0.05).contiguous()
            corr_bias = (
                torch.randn((E,), device=device, dtype=torch.float32) * 0.01 if use_bias else None
            )
            w13 = torch.randint(0, 256, (E, 2 * I, H // 2), device=device, dtype=torch.uint8)
            w2 = torch.randint(0, 256, (E, H, I // 2), device=device, dtype=torch.uint8)
            w13_sf_raw = _swizzle_nvfp4_linear_to_128x4(
                _make_realistic_nvfp4_ue4m3_scales((E, 2 * I, H // 16), device, clustered=False)
            )
            w2_sf_raw = _swizzle_nvfp4_linear_to_128x4(
                _make_realistic_nvfp4_ue4m3_scales((E, H, I // 16), device, clustered=False)
            )
            g1_alpha = torch.full((E,), 1.0 / 64.0, device=device, dtype=torch.float32)
            a1_gscale = torch.tensor([1.0], device=device, dtype=torch.float32)
            g2_alpha = torch.full((E,), 1.0 / 64.0, device=device, dtype=torch.float32)
            a2_gscale = torch.tensor([1.0], device=device, dtype=torch.float32)

            sh_gu_w = (torch.randn((2 * I, H), device=device, dtype=torch.bfloat16) * 0.05).contiguous()
            sh_dn_w = (torch.randn((H, I), device=device, dtype=torch.bfloat16) * 0.05).contiguous()
            sh_gw = (torch.randn((H,), device=device, dtype=torch.bfloat16) * 0.05).contiguous()

            csf_w13 = encode_nvfp4_16x4(w13_sf_raw)
            csf_w2 = encode_nvfp4_16x4(w2_sf_raw)
            assert verify_nvfp4_16x4_bit_exact(w13_sf_raw, csf_w13)
            assert verify_nvfp4_16x4_bit_exact(w2_sf_raw, csf_w2)

            layer_raw = csf_w13.raw_bytes + csf_w2.raw_bytes
            layer_csf = csf_w13.total_bytes + csf_w2.total_bytes
            net_saved_gib = ((layer_raw - layer_csf) * num_layers) / (1024**3)
            red_pct = (1.0 - layer_csf / layer_raw) * 100.0
            print(
                f"\n  {model_name} (H={H}, I={I}, E={E}, K={K}, {num_layers}L) | "
                f"16x4 CSF scales: -{red_pct:.1f}% -> +{net_saved_gib:.2f} GiB net VRAM (0 B scratch!)"
            )

            assert ext.qf_persistent_hc_moe_prealloc(gate_w, 16, H, I, E, K)

            for M in (1, 2, 4, 8, 16):
                x = (torch.randn((M, H), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
                out_raw = torch.empty_like(x)
                out_csf = torch.empty_like(x)

                def run_raw(x=x, out_raw=out_raw):
                    return ext.qf_persistent_hc_moe_with_shared(
                        x, gate_w, corr_bias,
                        w13, w13_sf_raw, g1_alpha, a1_gscale,
                        w2, w2_sf_raw, g2_alpha, a2_gscale,
                        sh_gu_w, None, sh_dn_w, None, sh_gw,
                        out_raw, K, score_func, True, 1.0, True,
                    )

                def run_csf(x=x, out_csf=out_csf):
                    return ext.qf_persistent_hc_moe_with_shared_csf(
                        x, gate_w, corr_bias,
                        w13, csf_w13.payload, csf_w13.group_offsets, g1_alpha, a1_gscale,
                        w2, csf_w2.payload, csf_w2.group_offsets, g2_alpha, a2_gscale,
                        sh_gu_w, None, sh_dn_w, None, sh_gw,
                        out_csf, K, score_func, True, 1.0, True,
                    )

                run_raw()
                run_csf()
                torch.cuda.synchronize()
                max_err = float((out_raw.float() - out_csf.float()).abs().max().item())
                cos = _cosine_sim(out_raw, out_csf)
                assert max_err == 0.0, (
                    f"{model_name} M={M} inline CSF parity error: max_abs_err={max_err}, cos={cos}"
                )

                # Also verify no-shared entrypoint at M=1 and M=8
                if M in (1, 8):
                    y_raw_ns = ext.qf_persistent_hc_moe(
                        x, gate_w, corr_bias,
                        w13, w13_sf_raw, g1_alpha, a1_gscale,
                        w2, w2_sf_raw, g2_alpha, a2_gscale,
                        None, None, None, K, score_func, True, 1.0, True, 0,
                    )
                    y_csf_ns = ext.qf_persistent_hc_moe_csf(
                        x, gate_w, corr_bias,
                        w13, csf_w13.payload, csf_w13.group_offsets, g1_alpha, a1_gscale,
                        w2, csf_w2.payload, csf_w2.group_offsets, g2_alpha, a2_gscale,
                        None, None, None, K, score_func, True, 1.0, True, 0,
                    )
                    torch.cuda.synchronize()
                    assert torch.equal(y_raw_ns, y_csf_ns), (
                        f"{model_name} M={M} qf_persistent_hc_moe_csf mismatch!"
                    )

                # Verify 5/5 CUDA-Graph replay safety
                ref_snap = out_csf.clone()
                _verify_cuda_graph_5x(run_csf, ref_snap, out_csf, f"{model_name} M={M}")

                raw_us = _bench_cold_l2(run_raw, flush_buf, warmup=6, iters=30)
                csf_us = _bench_cold_l2(run_csf, flush_buf, warmup=6, iters=30)
                delta_us = csf_us - raw_us
                delta_pct = (delta_us / raw_us) * 100.0 if raw_us > 0 else 0.0
                print(
                    f"    M={M:>2} | max_err={max_err:.1f} cos={cos:.6f} CG=5/5 | "
                    f"raw={raw_us:7.1f} us -> csf={csf_us:7.1f} us "
                    f"({delta_us:+6.1f} us, {delta_pct:+5.2f}%)"
                )

            del gate_w, corr_bias, w13, w2, w13_sf_raw, w2_sf_raw, csf_w13, csf_w2
            torch.cuda.empty_cache()
    else:
        print("\n[2] Skipping Persistent HC NVFP4 MoE inline CSF (extension symbol not compiled).")

    # ------------------------------------------------------------------
    # [3] Marlin MXFP4 MoE: NemoChonk-Nano-95B (E=512, K=10, H=768, I=4096)
    # ------------------------------------------------------------------
    if inline_mxfp4_moe_csf_enabled():
        print("\n[3] NemoChonk-Nano-95B Marlin MXFP4 Inline G=64 CSF (0 extra launch, 0 B scratch):")
        E, K, H, I, num_layers = 512, 10, 768, 4096, 31
        torch.manual_seed(456)
        w1 = torch.randint(-2**31, 2**31 - 1, (E, 48, 8192), device=device, dtype=torch.int32)
        w2 = torch.randint(-2**31, 2**31 - 1, (E, 256, 1536), device=device, dtype=torch.int32)
        w1_scale_raw = _make_realistic_mxfp4_ue8m0_scales((E, 24, 4096), device)
        w2_scale_raw = _make_realistic_mxfp4_ue8m0_scales((E, 128, 768), device)
        fc2_norm_w = (torch.randn((H,), device=device, dtype=torch.bfloat16) * 0.2 + 1.0).contiguous()

        csf_w1 = encode_csf_scales(w1_scale_raw, group_size=64)
        csf_w2 = encode_csf_scales(w2_scale_raw, group_size=64)
        assert verify_bit_exact(w1_scale_raw, csf_w1)
        assert verify_bit_exact(w2_scale_raw, csf_w2)

        layer_raw = csf_w1.raw_bytes + csf_w2.raw_bytes
        layer_csf = csf_w1.total_bytes + csf_w2.total_bytes
        net_saved_gib = ((layer_raw - layer_csf) * num_layers) / (1024**3)
        red_pct = (1.0 - layer_csf / layer_raw) * 100.0
        print(
            f"  NemoChonk-Nano-95B (E={E}, K={K}, H={H}, I={I}, {num_layers}L) | "
            f"G=64 CSF scales: -{red_pct:.1f}% -> +{net_saved_gib:.2f} GiB net VRAM (0 B scratch!)"
        )

        assert ext.mxfp4_moe_relu2_prealloc(fc2_norm_w, 128, H, I, K)

        for variant, vname in ((0, "W4A8"), (1, "BF16")):
            print(f"  Variant={vname}:")
            for M in (1, 2, 4, 8, 16):
                x = (torch.randn((M, H), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
                topk_ids = torch.stack(
                    [torch.randperm(E, device=device, dtype=torch.int32)[:K] for _ in range(M)]
                ).contiguous()
                topk_w = torch.softmax(
                    torch.randn((M, K), device=device, dtype=torch.float32), dim=-1
                ).contiguous()
                out_raw = torch.empty_like(x)
                out_csf = torch.empty_like(x)

                def run_raw(x=x, topk_ids=topk_ids, topk_w=topk_w, out_raw=out_raw, variant=variant):
                    return ext.mxfp4_moe_relu2_decode(
                        x, topk_ids, topk_w,
                        w1, w1_scale_raw, w2, w2_scale_raw,
                        16.0, out_raw, True, fc2_norm_w, 1e-6, variant,
                    )

                def run_csf(x=x, topk_ids=topk_ids, topk_w=topk_w, out_csf=out_csf, variant=variant):
                    return ext.mxfp4_moe_relu2_decode_csf(
                        x, topk_ids, topk_w,
                        w1, csf_w1.payload, csf_w1.group_offsets,
                        w2, csf_w2.payload, csf_w2.group_offsets,
                        16.0, out_csf, True, fc2_norm_w, 1e-6, variant,
                    )

                run_raw()
                run_csf()
                torch.cuda.synchronize()
                max_err = float((out_raw.float() - out_csf.float()).abs().max().item())
                cos = _cosine_sim(out_raw, out_csf)
                assert max_err == 0.0, (
                    f"NemoChonk {vname} M={M} inline CSF parity error: max_abs_err={max_err}, cos={cos}"
                )

                # Verify 5/5 CUDA-Graph replay safety
                ref_snap = out_csf.clone()
                _verify_cuda_graph_5x(run_csf, ref_snap, out_csf, f"NemoChonk {vname} M={M}")

                raw_us = _bench_cold_l2(run_raw, flush_buf, warmup=6, iters=30)
                csf_us = _bench_cold_l2(run_csf, flush_buf, warmup=6, iters=30)
                delta_us = csf_us - raw_us
                delta_pct = (delta_us / raw_us) * 100.0 if raw_us > 0 else 0.0
                print(
                    f"    M={M:>2} | max_err={max_err:.1f} cos={cos:.6f} CG=5/5 | "
                    f"raw={raw_us:7.1f} us -> csf={csf_us:7.1f} us "
                    f"({delta_us:+6.1f} us, {delta_pct:+5.2f}%)"
                )

        if inline_mxfp4_moe_prefill_csf_enabled():
            print("  Prefill Inline G=64 CSF (0 B scratch, 0-ULP vs uncompressed):")
            for M, v_id, v_label in ((4096, 13, "v13"), (8192, 14, "v14")):
                x_p = (torch.randn((M, H), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
                # Fast vectorized top-10 routing (distinct per token via random scores)
                scores = torch.randn((M, E), device=device, dtype=torch.float32)
                _, topk_ids_p = torch.topk(scores, K, dim=-1)
                topk_ids_p = topk_ids_p.to(torch.int32).contiguous()
                topk_w_p = torch.softmax(
                    torch.randn((M, K), device=device, dtype=torch.float32), dim=-1
                ).contiguous()
                out_raw_p = torch.empty_like(x_p)
                out_csf_p = torch.empty_like(x_p)

                def run_raw_p(x_p=x_p, topk_ids_p=topk_ids_p, topk_w_p=topk_w_p, out_raw_p=out_raw_p, v_id=v_id):
                    return ext.mxfp4_moe_relu2_prefill(
                        x_p, topk_ids_p, topk_w_p,
                        w1, w1_scale_raw, w2, w2_scale_raw,
                        16.0, out_raw_p, True, v_id,
                    )

                def run_csf_p(x_p=x_p, topk_ids_p=topk_ids_p, topk_w_p=topk_w_p, out_csf_p=out_csf_p, v_id=v_id):
                    return ext.mxfp4_moe_relu2_prefill_csf(
                        x_p, topk_ids_p, topk_w_p,
                        w1, csf_w1.payload, csf_w1.group_offsets,
                        w2, csf_w2.payload, csf_w2.group_offsets,
                        16.0, out_csf_p, True, v_id,
                    )

                run_raw_p()
                run_csf_p()
                torch.cuda.synchronize()
                max_err = float((out_raw_p.float() - out_csf_p.float()).abs().max().item())
                cos = _cosine_sim(out_raw_p, out_csf_p)
                assert max_err == 0.0, (
                    f"NemoChonk prefill {v_label} M={M} inline CSF parity error: "
                    f"max_abs_err={max_err}, cos={cos}"
                )

                # Also verify variant=0 auto-dispatch matches the expected variant bit-for-bit.
                out_auto = ext.mxfp4_moe_relu2_prefill_csf(
                    x_p, topk_ids_p, topk_w_p,
                    w1, csf_w1.payload, csf_w1.group_offsets,
                    w2, csf_w2.payload, csf_w2.group_offsets,
                    16.0, None, True, 0,
                )
                torch.cuda.synchronize()
                assert torch.equal(out_auto, out_csf_p), (
                    f"NemoChonk prefill M={M} auto-dispatch (variant=0) != {v_label}"
                )

                raw_us = _bench_cold_l2(run_raw_p, flush_buf, warmup=3, iters=12)
                csf_us = _bench_cold_l2(run_csf_p, flush_buf, warmup=3, iters=12)
                delta_us = csf_us - raw_us
                delta_pct = (delta_us / raw_us) * 100.0 if raw_us > 0 else 0.0
                print(
                    f"    M={M:>4} ({v_label}) | max_err={max_err:.1f} cos={cos:.6f} | "
                    f"raw={raw_us:8.1f} us -> csf={csf_us:8.1f} us "
                    f"({delta_us:+7.1f} us, {delta_pct:+5.2f}%)"
                )
                del x_p, scores, topk_ids_p, topk_w_p, out_raw_p, out_csf_p, out_auto
                torch.cuda.empty_cache()

            # Verify BF16 prefill fallback (variant=-1) bit-exactness at M=256
            x_bf = (torch.randn((256, H), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
            _, topk_ids_bf = torch.topk(
                torch.randn((256, E), device=device, dtype=torch.float32), K, dim=-1
            )
            topk_ids_bf = topk_ids_bf.to(torch.int32).contiguous()
            topk_w_bf = torch.softmax(
                torch.randn((256, K), device=device, dtype=torch.float32), dim=-1
            ).contiguous()
            y_bf_raw = ext.mxfp4_moe_relu2_prefill(
                x_bf, topk_ids_bf, topk_w_bf,
                w1, w1_scale_raw, w2, w2_scale_raw,
                16.0, None, True, -1,
            )
            y_bf_csf = ext.mxfp4_moe_relu2_prefill_csf(
                x_bf, topk_ids_bf, topk_w_bf,
                w1, csf_w1.payload, csf_w1.group_offsets,
                w2, csf_w2.payload, csf_w2.group_offsets,
                16.0, None, True, -1,
            )
            torch.cuda.synchronize()
            assert torch.equal(y_bf_raw, y_bf_csf), "NemoChonk BF16 prefill fallback inline CSF mismatch!"
            print("    M= 256 (BF16 fallback) | max_err=0.0 cos=1.000000 | PASS")
            del x_bf, topk_ids_bf, topk_w_bf, y_bf_raw, y_bf_csf
            torch.cuda.empty_cache()
        else:
            print("  Skipping Prefill Inline G=64 CSF (mxfp4_moe_relu2_prefill_csf not compiled).")

        del w1, w2, w1_scale_raw, w2_scale_raw, csf_w1, csf_w2, fc2_norm_w
        torch.cuda.empty_cache()
    else:
        print("\n[3] Skipping Marlin MXFP4 MoE inline CSF (extension symbol not compiled).")


__all__ = [
    "CSF_FORMAT_VERSION",
    "CSF_FW4_FORMAT_VERSION",
    "CSF_FW4_GROUP_SIZE",
    "CSF_FW4_MAX_OVERFLOW_GROUPS",
    "CSF_FW4_OVERFLOW_FLAG",
    "CSF_FW4_SLOT_BYTES",
    "CSF_FW4_SLOT_WORDS",
    "CSF_META_FIELDS",
    "CSF_MODE_1BIT",
    "CSF_MODE_2BIT",
    "CSF_MODE_3BIT",
    "CSF_MODE_4BIT",
    "CSF_MODE_CONST",
    "CSF_MODE_RAW",
    "CsfCompressedScales",
    "CsfFw4CompressedScales",
    "csf_codec",
    "csf_decode_scatter_max_m",
    "csf_moe_compression_enabled",
    "decode_active_experts",
    "decode_csf_fw4_nvfp4_16x4_to_128x4",
    "decode_csf_fw4_scales",
    "decode_csf_scales",
    "decode_csf_scales_pair",
    "decode_nvfp4_16x4_to_128x4",
    "decode_pair_enabled",
    "enabled",
    "encode_csf_fw4_nvfp4_16x4",
    "encode_csf_fw4_scales",
    "encode_csf_scales",
    "encode_nvfp4_16x4",
    "ensure_csf_layer_scratch",
    "flush_csf_vram_cache",
    "fw4_enabled",
    "fw4_nvfp4_16x4_enabled",
    "fw4_scatter_enabled",
    "fw4_scatter_nvfp4_16x4_enabled",
    "inline_hc_moe_csf_enabled",
    "inline_hc_moe_csf_fw4_enabled",
    "inline_mxfp4_moe_csf_enabled",
    "inline_mxfp4_moe_prefill_csf_enabled",
    "log_inline_mxfp4_csf_summary",
    "materialize_csf_moe_scales",
    "maybe_compress_moe_layer_scales",
    "maybe_compress_mxfp4_inline_csf_scales",
    "mxfp4_inline_csf_enabled",
    "nvfp4_16x4_enabled",
    "scatter_enabled",
    "scatter_topk_experts",
    "scatter_topk_experts_fw4_pair",
    "scatter_topk_experts_pair",
    "verify_and_benchmark",
    "verify_and_benchmark_inline_csf",
    "verify_bit_exact",
    "verify_fw4_bit_exact",
    "verify_fw4_nvfp4_16x4_bit_exact",
    "verify_nvfp4_16x4_bit_exact",
]


if __name__ == "__main__":
    import sys

    if "--inline" in sys.argv[1:]:
        verify_and_benchmark_inline_csf()
    else:
        verify_and_benchmark()
