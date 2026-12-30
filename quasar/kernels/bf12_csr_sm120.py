# SPDX-License-Identifier: Apache-2.0
"""Quasar: SM120/SM121 Bit-Exact Lossless BF12 + CSR lm_head GEMV.

Compresses large-vocab BF16 ``lm_head`` weight matrices (e.g. NemoChonk-Nano-95B
``262144 x 4096``: 2.15 GB -> ~1.62 GB, saving ~500 MiB VRAM and ~25% HBM
bandwidth; Agent-Venus-125B ``248320 x 2560``; Qwen4-35B ``248320 x 2048``)
with **0-ULP bit-exact lossless BF16 weight reconstruction** (preserving every
16-bit BF16 pattern bit-for-bit, including ``+0.0``, ``-0.0``, subnormals,
normals, infinities, and NaN payloads).

Tile format (``16 x 128`` = ``3,072`` bytes per tile):
  - ``packed_dense``: ``uint8 [N // 16, K // 128, 3072]`` (32B aligned)
      * bytes ``[0, 1024)``: ``sm_lo`` (rows ``0..7``, 8 groups x 4 quads x 32 B)
      * bytes ``[1024, 2048)``: ``sm_hi`` (rows ``8..15``, 8 groups x 4 quads x 32 B)
      * bytes ``[2048, 3072)``: ``exp_lh`` (packed 4-bit exponent codes, 8 groups x
        4 quads x (16 B lo | 16 B hi))
  - ``csr_row_ptr``: ``int32 [N + 1]``
  - ``csr_col_val``: ``uint32 [nnz]`` packed as ``(bf16_u16 << 16) | col_idx``
  - ``exp_lut``: 16-entry ``uint8`` exponent LUT with ``exp_lut[15] == 0``
    (outlier / ``+0.0`` slot).

Environment controls:
  - ``QUASAR_BF12_CSR_GEMV`` (default ``"1"``): enable SM120 AOT BF12+CSR GEMV.
  - ``QUASAR_BF12_CSR_PDL`` (default ``"1"``): enable SM120 PDL overlap.
  - ``QUASAR_BF12_CSR_VARIANT`` (default ``"0"``): kernel schedule override
    (``0`` = auto, ``1`` = WPN=8 NG=1, ``2`` = WPN=16 NG=1, ``3`` = WPN=4 NG=2,
    ``4`` = WPN=24 NG=1, ``5`` = WPN=1 NG=4).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import functools
import logging
import os
from typing import Optional, Union

import torch

logger = logging.getLogger(__name__)

BF12_TILE_N = 16
BF12_CHUNK_K = 128
BF12_CHUNK_BYTES = 3072
BF12_MAX_K = 65535
BF12_LUT_SIZE = 16
BF12_OUTLIER_CODE = 15
MAX_SINGLE_LAUNCH_M = 64

_PACK_CHUNK_TARGET_ELEMENTS = 4 * 1024 * 1024
_MAX_INT32 = (1 << 31) - 1


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _default_pdl() -> bool:
    return _env_flag("QUASAR_BF12_CSR_PDL", "1")


def _default_variant() -> int:
    raw = os.environ.get("QUASAR_BF12_CSR_VARIANT", "0").strip()
    try:
        return int(raw)
    except ValueError:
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
    """Return True iff SM120/SM121 AOT BF12+CSR GEMV is enabled and compiled."""
    if not _env_flag("QUASAR_BF12_CSR_GEMV", "1"):
        return False
    if not _is_sm12x_device():
        return False
    ext = _get_ext()
    return ext is not None and hasattr(ext, "qf_bf12_csr_gemv")


def _normalize_exp_lut(exp_lut: Sequence[int] | torch.Tensor) -> tuple[int, ...]:
    if isinstance(exp_lut, torch.Tensor):
        if exp_lut.ndim != 1 or exp_lut.numel() != BF12_LUT_SIZE:
            raise ValueError(
                f"exp_lut tensor must have shape ({BF12_LUT_SIZE},), got {tuple(exp_lut.shape)}"
            )
        if exp_lut.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "exp_lut CUDA tensor cannot be synchronized during CUDA graph capture; "
                "pass a BF12CSRWeight or CPU tensor/sequence"
            )
        vals = tuple(int(v) for v in exp_lut.detach().cpu().tolist())
    else:
        vals = tuple(int(v) for v in exp_lut)
    if len(vals) != BF12_LUT_SIZE:
        raise ValueError(f"exp_lut must have length {BF12_LUT_SIZE}, got {len(vals)}")
    for i, v in enumerate(vals):
        if not 0 <= v <= 255:
            raise ValueError(f"exp_lut[{i}] must be in [0, 255], got {v}")
    if vals[BF12_OUTLIER_CODE] != 0:
        raise ValueError(
            f"exp_lut[{BF12_OUTLIER_CODE}] must be 0 for zero/outlier slot, got {vals[BF12_OUTLIER_CODE]}"
        )
    return vals


def pack_exp_lut_u32(
    exp_lut: Sequence[int] | torch.Tensor,
) -> tuple[int, int, int, int]:
    """Pack a 16-byte exponent LUT into four little-endian uint32 words."""
    v = _normalize_exp_lut(exp_lut)
    return (
        v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24),
        v[4] | (v[5] << 8) | (v[6] << 16) | (v[7] << 24),
        v[8] | (v[9] << 8) | (v[10] << 16) | (v[11] << 24),
        v[12] | (v[13] << 8) | (v[14] << 16) | (v[15] << 24),
    )


def _pack_chunk_rows(n: int, k: int) -> int:
    target_tiles = max(1, _PACK_CHUNK_TARGET_ELEMENTS // (int(k) * BF12_TILE_N))
    return min(int(n), target_tiles * BF12_TILE_N)


@dataclass(frozen=True)
class BF12CSRWeight:
    """Lossless packed BF12 dense + CSR outlier weight container.

    Supports both attribute access (``w.packed_dense``, ``w.csr_row_ptr``,
    ``w.csr_col_val``, ``w.exp_lut``, ``w.lut_u32``) and 4-tuple unpacking::

        packed_dense, csr_row_ptr, csr_col_val, exp_lut = pack_bf12_csr(weight_bf16)
    """

    packed_dense: torch.Tensor
    csr_row_ptr: torch.Tensor
    csr_col_val: torch.Tensor
    exp_lut: torch.Tensor  # CPU uint8 [16] (never forces CUDA sync on graph capture)
    lut_u32: tuple[int, int, int, int]
    out_features: int
    in_features: int

    def __iter__(self) -> Iterator[torch.Tensor]:
        yield self.packed_dense
        yield self.csr_row_ptr
        yield self.csr_col_val
        yield self.exp_lut

    def __len__(self) -> int:
        return 4

    def __getitem__(self, idx: int) -> torch.Tensor:
        return (
            self.packed_dense,
            self.csr_row_ptr,
            self.csr_col_val,
            self.exp_lut,
        )[idx]

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def device(self) -> torch.device:
        return self.packed_dense.device

    @property
    def nnz(self) -> int:
        return int(self.csr_col_val.numel())

    @property
    def outlier_fraction(self) -> float:
        total = self.out_features * self.in_features
        return (self.nnz / total) if total > 0 else 0.0

    @property
    def total_bytes(self) -> int:
        return (
            int(self.packed_dense.numel())
            + int(self.csr_row_ptr.numel()) * 4
            + int(self.csr_col_val.numel()) * 4
        )

    @property
    def bf16_bytes(self) -> int:
        return self.out_features * self.in_features * 2

    @property
    def vram_saved_bytes(self) -> int:
        return self.bf16_bytes - self.total_bytes

    @property
    def compression_ratio(self) -> float:
        return self.total_bytes / max(1, self.bf16_bytes)

    def to(self, device: torch.device | str) -> "BF12CSRWeight":
        target = torch.device(device)
        with torch.no_grad():
            return BF12CSRWeight(
                packed_dense=self.packed_dense.to(target).contiguous(),
                csr_row_ptr=self.csr_row_ptr.to(target).contiguous(),
                csr_col_val=self.csr_col_val.to(target).contiguous(),
                exp_lut=self.exp_lut,
                lut_u32=self.lut_u32,
                out_features=self.out_features,
                in_features=self.in_features,
            )


BF12WeightLike = Union[
    BF12CSRWeight,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, Union[torch.Tensor, Sequence[int]]],
]


@torch.no_grad()
def pack_bf12_csr(
    weight_bf16: torch.Tensor,
    *,
    exp_lut: Optional[Sequence[int] | torch.Tensor] = None,
) -> BF12CSRWeight:
    """Losslessly pack a contiguous ``[N, K]`` BF16 weight into BF12 + CSR format.

    Streams in ``BF12_TILE_N``-aligned row chunks so peak temporary GPU/CPU
    memory stays bounded even for ``262144 x 4096`` (2.15 GB) ``lm_head``
    weights. Returns a :class:`BF12CSRWeight` that also unpacks cleanly as
    ``(packed_dense, csr_row_ptr, csr_col_val, exp_lut)``.
    """
    if not isinstance(weight_bf16, torch.Tensor):
        raise TypeError("weight_bf16 must be a torch.Tensor")
    if weight_bf16.dtype != torch.bfloat16:
        raise ValueError(f"weight_bf16 must be bfloat16, got {weight_bf16.dtype}")
    if weight_bf16.ndim != 2:
        raise ValueError(
            f"weight_bf16 must be 2D [N, K], got shape {tuple(weight_bf16.shape)}"
        )
    if not weight_bf16.is_contiguous():
        weight_bf16 = weight_bf16.contiguous()

    n, k = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
    if n <= 0 or (n % BF12_TILE_N) != 0:
        raise ValueError(f"N must be positive and divisible by {BF12_TILE_N}, got {n}")
    if k <= 0 or (k % BF12_CHUNK_K) != 0 or k > BF12_MAX_K:
        raise ValueError(
            f"K must be positive, divisible by {BF12_CHUNK_K}, and <= {BF12_MAX_K}, got {k}"
        )

    device = weight_bf16.device
    chunk_rows = _pack_chunk_rows(n, k)

    # Pass 1: exact exponent histogram across row chunks.
    # +0.0 (u16 == 0x0000) maps directly to dense (code=15, sm=0) since exp_lut[15] == 0.
    # -0.0 (0x8000) and subnormals (exp==0, mant!=0) stay counted in counts[0].
    counts = torch.zeros(256, dtype=torch.int64, device=device)
    pos_zero_count = torch.zeros((), dtype=torch.int64, device=device)
    for row_start in range(0, n, chunk_rows):
        row_end = min(row_start + chunk_rows, n)
        u16_chunk = weight_bf16[row_start:row_end].view(torch.uint16).to(torch.int32)
        pos_zero_count += (u16_chunk == 0).sum()
        u16_chunk.bitwise_right_shift_(7).bitwise_and_(0xFF)
        counts += torch.bincount(u16_chunk.reshape(-1), minlength=256)
        del u16_chunk

    counts[0] = counts[0] - pos_zero_count

    if exp_lut is not None:
        lut_tuple = _normalize_exp_lut(exp_lut)
        lut_cpu = torch.tensor(lut_tuple, dtype=torch.uint8, device="cpu")
        unique_exps = torch.tensor(
            sorted(set(lut_tuple[:15])), dtype=torch.int64, device=device
        )
        inv_host = [BF12_OUTLIER_CODE] * 256
        for code, exp_val in enumerate(lut_tuple[:15]):
            inv_host[exp_val] = code
        inv = torch.tensor(inv_host, dtype=torch.uint8, device=device)
    else:
        _, top_idx = torch.sort(counts, descending=True, stable=True)
        top15 = torch.sort(top_idx[:15]).values.to(torch.uint8)
        lut_dev = torch.zeros(BF12_LUT_SIZE, dtype=torch.uint8, device=device)
        lut_dev[:15] = top15
        lut_dev[BF12_OUTLIER_CODE] = 0
        lut_cpu = lut_dev.cpu()
        lut_tuple = tuple(int(v) for v in lut_cpu.tolist())
        unique_exps = torch.unique(top15).to(torch.int64)
        inv = torch.full((256,), BF12_OUTLIER_CODE, dtype=torch.uint8, device=device)
        inv[top15.to(torch.int64)] = torch.arange(15, dtype=torch.uint8, device=device)

    exact_nnz = int((counts.sum() - counts[unique_exps].sum()).item())
    if exact_nnz > _MAX_INT32:
        raise ValueError(f"outlier count {exact_nnz} exceeds int32 CSR capacity")

    # Pass 2: stream dense tile packing + CSR outlier extraction into preallocated tensors.
    nt = n // BF12_TILE_N
    kc = k // BF12_CHUNK_K
    packed_dense = torch.empty(
        (nt, kc, BF12_CHUNK_BYTES), dtype=torch.uint8, device=device
    )
    row_ptr = torch.zeros(n + 1, dtype=torch.int32, device=device)
    col_val_dtype = getattr(torch, "uint32", torch.int32)
    col_val = torch.empty((exact_nnz,), dtype=col_val_dtype, device=device)
    outlier_code = torch.tensor(BF12_OUTLIER_CODE, dtype=torch.uint8, device=device)
    total_nnz = 0

    for row_start in range(0, n, chunk_rows):
        row_end = min(row_start + chunk_rows, n)
        chunk_n = row_end - row_start
        chunk_nt = chunk_n // BF12_TILE_N
        tile_start = row_start // BF12_TILE_N
        tile_end = row_end // BF12_TILE_N

        u16 = weight_bf16[row_start:row_end].view(torch.uint16).to(torch.int32)
        exps = (u16 >> 7) & 0xFF
        pos_zero = u16 == 0

        codes = inv[exps]
        del exps
        codes = torch.where(pos_zero, outlier_code, codes)
        is_outlier = (codes == BF12_OUTLIER_CODE) & (~pos_zero)
        del pos_zero

        sign = ((u16 >> 15) & 1).to(torch.uint8)
        mant = (u16 & 0x7F).to(torch.uint8)
        sm = torch.where(is_outlier, torch.zeros_like(mant), (sign << 7) | mant)
        del sign, mant

        sm_t = sm.view(chunk_nt, 2, 8, kc, 4, 32).permute(0, 3, 1, 2, 4, 5)
        packed_dense[tile_start:tile_end, :, :1024].view(
            chunk_nt, kc, 8, 4, 32
        ).copy_(sm_t[:, :, 0])
        packed_dense[tile_start:tile_end, :, 1024:2048].view(
            chunk_nt, kc, 8, 4, 32
        ).copy_(sm_t[:, :, 1])
        del sm, sm_t

        exp_packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
        del codes
        packed_dense[tile_start:tile_end, :, 2048:].view(
            chunk_nt, kc, 8, 4, 2, 16
        ).copy_(
            exp_packed.view(chunk_nt, 2, 8, kc, 4, 16).permute(0, 3, 2, 4, 1, 5)
        )
        del exp_packed

        out_rows, out_cols = torch.nonzero(is_outlier, as_tuple=True)
        del is_outlier
        chunk_nnz = int(out_rows.numel())
        if chunk_nnz > 0:
            out_vals = u16[out_rows, out_cols].to(torch.int64)
            packed_cv = (out_vals << 16) | out_cols.to(torch.int64)
            col_val[total_nnz : total_nnz + chunk_nnz] = packed_cv.to(col_val_dtype)
            row_counts = torch.bincount(out_rows, minlength=chunk_n)
            row_ptr[row_start + 1 : row_end + 1] = (
                torch.cumsum(row_counts, dim=0) + total_nnz
            ).to(torch.int32)
            total_nnz += chunk_nnz
            del out_vals, packed_cv, row_counts
        elif total_nnz > 0:
            row_ptr[row_start + 1 : row_end + 1].fill_(total_nnz)
        del u16, out_rows, out_cols

    return BF12CSRWeight(
        packed_dense=packed_dense,
        csr_row_ptr=row_ptr,
        csr_col_val=col_val,
        exp_lut=lut_cpu,
        lut_u32=pack_exp_lut_u32(lut_tuple),
        out_features=n,
        in_features=k,
    )


@torch.no_grad()
def unpack_bf12_csr(
    bf12_weight_or_packed: BF12WeightLike | torch.Tensor,
    csr_row_ptr: Optional[torch.Tensor] = None,
    csr_col_val: Optional[torch.Tensor] = None,
    exp_lut: Optional[Sequence[int] | torch.Tensor] = None,
) -> torch.Tensor:
    """Reconstruct the bit-exact ``[N, K]`` BF16 weight matrix from BF12 + CSR.

    Accepts either a :class:`BF12CSRWeight` (or 4-tuple) or the four tensors
    ``(packed_dense, csr_row_ptr, csr_col_val, exp_lut)`` directly.
    """
    if isinstance(bf12_weight_or_packed, BF12CSRWeight):
        packed_dense = bf12_weight_or_packed.packed_dense
        csr_row_ptr = bf12_weight_or_packed.csr_row_ptr
        csr_col_val = bf12_weight_or_packed.csr_col_val
        exp_lut = bf12_weight_or_packed.exp_lut
    elif isinstance(bf12_weight_or_packed, tuple) and csr_row_ptr is None:
        packed_dense, csr_row_ptr, csr_col_val, exp_lut = bf12_weight_or_packed
    else:
        packed_dense = bf12_weight_or_packed
        if csr_row_ptr is None or csr_col_val is None or exp_lut is None:
            raise ValueError(
                "unpack_bf12_csr requires a BF12CSRWeight or (packed_dense, csr_row_ptr, csr_col_val, exp_lut)"
            )

    nt, kc, chunk_bytes = (
        int(packed_dense.shape[0]),
        int(packed_dense.shape[1]),
        int(packed_dense.shape[2]),
    )
    if chunk_bytes != BF12_CHUNK_BYTES:
        raise ValueError(f"packed_dense.shape[2] must be {BF12_CHUNK_BYTES}, got {chunk_bytes}")
    n = nt * BF12_TILE_N
    k = kc * BF12_CHUNK_K
    device = packed_dense.device

    sm_lo = packed_dense[:, :, :1024].reshape(nt, kc, 1, 8, 4, 32)
    sm_hi = packed_dense[:, :, 1024:2048].reshape(nt, kc, 1, 8, 4, 32)
    sm = (
        torch.cat([sm_lo, sm_hi], dim=2)
        .permute(0, 2, 3, 1, 4, 5)
        .contiguous()
        .reshape(n, k)
    )

    exp_lh = (
        packed_dense[:, :, 2048:]
        .reshape(nt, kc, 8, 4, 2, 16)
        .permute(0, 4, 2, 1, 3, 5)
        .contiguous()
        .reshape(n, k // 2)
    )

    codes = torch.empty((n, k), dtype=torch.uint8, device=device)
    codes[:, 0::2] = exp_lh & 0x0F
    codes[:, 1::2] = (exp_lh >> 4) & 0x0F

    lut_tuple = _normalize_exp_lut(exp_lut)
    lut_tensor = torch.tensor(lut_tuple, dtype=torch.uint8, device=device)
    exps = lut_tensor[codes.to(torch.int64)].to(torch.int32)
    sm_i = sm.to(torch.int32)
    u16 = (((sm_i & 0x80) << 8) | (exps << 7) | (sm_i & 0x7F)).to(torch.uint16)

    nnz = int(csr_row_ptr[-1].item())
    if nnz > 0:
        row_counts = csr_row_ptr[1:].to(torch.int64) - csr_row_ptr[:-1].to(torch.int64)
        out_rows = torch.repeat_interleave(
            torch.arange(n, device=device, dtype=torch.int64), row_counts
        )
        cv = csr_col_val[:nnz].to(torch.int64) & 0xFFFFFFFF
        out_cols = cv & 0xFFFF
        out_vals = ((cv >> 16) & 0xFFFF).to(torch.uint16)
        u16.view(torch.int16)[out_rows, out_cols] = out_vals.view(torch.int16)

    return u16.view(torch.bfloat16)


def verify_bit_exact(weight_bf16: torch.Tensor, bf12_weight: BF12WeightLike) -> bool:
    """Confirm 100% 0-ULP bit-exact round-trip of all BF16 bit patterns."""
    unpacked = unpack_bf12_csr(bf12_weight)
    return bool(
        torch.equal(unpacked.view(torch.uint16), weight_bf16.contiguous().view(torch.uint16))
    )


def bf12_csr_gemv(
    x_bf16: torch.Tensor,
    bf12_weight: BF12WeightLike,
    *,
    out_dtype: torch.dtype = torch.float32,
    out: Optional[torch.Tensor] = None,
    pdl: Optional[bool] = None,
    variant: Optional[int] = None,
) -> torch.Tensor:
    """Compute ``x_bf16 @ unpack(bf12_weight)^T`` via SM120 AOT BF12 + CSR GEMV.

    Single-launch and 100% CUDA-Graph-safe for ``M in 1..64`` (automatically
    chunks ``M > 64`` in 64-row slices if called at larger batch sizes).

    Args:
        x_bf16: ``[..., K]`` ``bfloat16`` activations.
        bf12_weight: :class:`BF12CSRWeight` or ``(packed_dense, csr_row_ptr, csr_col_val, exp_lut)``.
        out_dtype: ``torch.float32`` (default, matches lm_head logit precision) or ``torch.bfloat16``.
        out: optional preallocated ``[..., N]`` output tensor.
        pdl: enable SM120 Programmatic Dependent Launch (defaults to env flag).
        variant: explicit kernel schedule override (``0`` = auto).
    """
    ext = _get_ext()
    if ext is None or not hasattr(ext, "qf_bf12_csr_gemv"):
        raise RuntimeError(
            "qfuse_ext.qf_bf12_csr_gemv is not compiled in this Quasar build"
        )

    if isinstance(bf12_weight, BF12CSRWeight):
        packed_dense = bf12_weight.packed_dense
        csr_row_ptr = bf12_weight.csr_row_ptr
        csr_col_val = bf12_weight.csr_col_val
        lut0, lut1, lut2, lut3 = bf12_weight.lut_u32
        n = bf12_weight.out_features
    else:
        packed_dense, csr_row_ptr, csr_col_val, exp_lut = bf12_weight
        lut0, lut1, lut2, lut3 = pack_exp_lut_u32(exp_lut)
        n = int(packed_dense.shape[0]) * BF12_TILE_N

    if out is not None:
        if out.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"out dtype must be float32 or bfloat16, got {out.dtype}")
        out_fp32 = out.dtype == torch.float32
    else:
        if out_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(
                f"out_dtype must be torch.float32 or torch.bfloat16, got {out_dtype}"
            )
        out_fp32 = out_dtype == torch.float32

    orig_shape = x_bf16.shape
    x_2d = x_bf16 if x_bf16.ndim == 2 else x_bf16.reshape(-1, orig_shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m = int(x_2d.shape[0])

    use_pdl = _default_pdl() if pdl is None else bool(pdl)
    var = _default_variant() if variant is None else int(variant)

    if m <= MAX_SINGLE_LAUNCH_M:
        out_2d = None
        if out is not None:
            out_2d = out if out.ndim == 2 else out.reshape(m, n)
        y = ext.qf_bf12_csr_gemv(
            x_2d,
            packed_dense,
            csr_row_ptr,
            csr_col_val,
            lut0,
            lut1,
            lut2,
            lut3,
            out_2d,
            out_fp32,
            use_pdl,
            var,
        )
    else:
        if out is not None:
            y = out if out.ndim == 2 else out.reshape(m, n)
        else:
            y = torch.empty(
                (m, n),
                dtype=torch.float32 if out_fp32 else torch.bfloat16,
                device=x_2d.device,
            )
        for m0 in range(0, m, MAX_SINGLE_LAUNCH_M):
            m1 = min(m0 + MAX_SINGLE_LAUNCH_M, m)
            ext.qf_bf12_csr_gemv(
                x_2d[m0:m1],
                packed_dense,
                csr_row_ptr,
                csr_col_val,
                lut0,
                lut1,
                lut2,
                lut3,
                y[m0:m1],
                out_fp32,
                use_pdl,
                var,
            )

    if len(orig_shape) != 2:
        return y.view(*orig_shape[:-1], n)
    return y


def _bench_cold_l2(
    fn,
    flush_buf: torch.Tensor,
    *,
    warmup: int = 10,
    iters: int = 50,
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


def run_verification_and_benchmark(
    n: int = 262144,
    k: int = 4096,
    m_list: Sequence[int] = (1, 2, 4, 8, 16, 32),
    out_dtype: torch.dtype = torch.float32,
    flush_mib: int = 208,
) -> None:
    """Standalone bit-exactness verification + Cold-L2 benchmark vs cuBLAS linear."""
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    torch.manual_seed(0)

    print(f"=== BF12 + CSR lm_head Verification & Cold-L2 Benchmark ({n} x {k}) ===")
    # Realistic LLM lm_head weight distribution (std ~ 0.02 + rare outliers + edge bit patterns)
    w = (torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    # Inject edge BF16 bit patterns (+0.0, -0.0, subnormals, large outliers) into row 0
    edge_u16 = torch.tensor(
        [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x3F80, 0xBF80, 0x5555],
        dtype=torch.uint16,
        device=device,
    )
    w[0, :8].view(torch.uint16).copy_(edge_u16)

    bf12_w = pack_bf12_csr(w)
    is_exact = verify_bit_exact(w, bf12_w)
    print(
        f"Bit-exact unpack: {is_exact} | "
        f"BF16={bf12_w.bf16_bytes / 1e6:.1f} MB -> BF12+CSR={bf12_w.total_bytes / 1e6:.1f} MB "
        f"(saved {bf12_w.vram_saved_bytes / (1024 * 1024):.1f} MiB, "
        f"ratio={bf12_w.compression_ratio:.4f}, nnz={bf12_w.nnz:,} "
        f"[{bf12_w.outlier_fraction * 100:.3f}%])"
    )
    assert is_exact, "BF12 + CSR round-trip was NOT bit-exact!"

    if not enabled():
        print("qfuse_ext.qf_bf12_csr_gemv not available on this host; skipping kernel benchmark.")
        return

    flush_buf = torch.empty(flush_mib * 1024 * 1024 // 4, dtype=torch.int32, device=device)

    print(
        f"{'M':>4} | {'BF12+CSR (us)':>13} | {'cuBLAS (us)':>11} | {'Speedup':>8} | "
        f"{'Eff BW (GB/s)':>13} | {'MaxAbsErr':>10} | {'CosSim':>9}"
    )
    print("-" * 82)
    for m in m_list:
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        ref = torch.nn.functional.linear(x, w).to(out_dtype)
        y = bf12_csr_gemv(x, bf12_w, out_dtype=out_dtype)

        max_err = (y.float() - ref.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(
            y.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()

        t_bf12 = _bench_cold_l2(
            lambda: bf12_csr_gemv(x, bf12_w, out_dtype=out_dtype), flush_buf
        )
        t_cublas = _bench_cold_l2(
            lambda: torch.nn.functional.linear(x, w), flush_buf
        )
        speedup = t_cublas / t_bf12
        # Effective BF16-equivalent bandwidth (bytes of equivalent BF16 weights + x + y)
        eq_bytes = bf12_w.bf16_bytes + x.numel() * 2 + y.numel() * y.element_size()
        eff_bw = eq_bytes / (t_bf12 * 1e-6) / 1e9
        print(
            f"{m:>4} | {t_bf12:>13.1f} | {t_cublas:>11.1f} | {speedup:>7.2f}x | "
            f"{eff_bw:>13.1f} | {max_err:>10.2e} | {cos:>9.7f}"
        )


__all__ = [
    "BF12CSRWeight",
    "BF12_CHUNK_BYTES",
    "BF12_CHUNK_K",
    "BF12_LUT_SIZE",
    "BF12_MAX_K",
    "BF12_OUTLIER_CODE",
    "BF12_TILE_N",
    "MAX_SINGLE_LAUNCH_M",
    "bf12_csr_gemv",
    "enabled",
    "pack_bf12_csr",
    "pack_exp_lut_u32",
    "run_verification_and_benchmark",
    "unpack_bf12_csr",
    "verify_bit_exact",
]


if __name__ == "__main__":
    run_verification_and_benchmark()
