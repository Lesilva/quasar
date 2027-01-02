# SPDX-License-Identifier: Apache-2.0
"""Quasar SM120 fast multi-threaded parallel safetensors loader.

Replaces single-threaded mmap/page-fault safetensors reads with a bounded pinned
staging ring (default ``2 x 512 MiB = 1.0 GiB``) fed asynchronously by parallel
``pread()`` workers (``qfuse_ext.qf_pread_ranges_parallel`` with a pure-Python
``os.pread`` ThreadPoolExecutor fallback).

Key properties:
  - Parses each shard's 8-byte header + JSON metadata (< 1 ms) and filters out
    skipped keys (such as already-warm-loaded PLE slices in mixed shards)
    **before reading a single tensor byte from disk**.
  - Coalesces adjacent kept slices into sequential extents and reads them in
    parallel 4 MiB stripes with the GIL released directly into pinned memory.
  - Yields zero-copy ``torch.Tensor`` views in the streaming hot path while
    tracking view liveness via ``weakref`` (and recording a CUDA stream event
    on pinned slots before reuse) so neither retained tensor references nor
    ``non_blocking=True`` H2D DMA transfers can ever race with slot reuse.
  - Falls back cleanly per-shard to stock ``safetensors.safe_open`` for any
    unrecognized safetensors dtype or malformed/unexpected header.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import logging
import math
import os
import queue
import struct
import threading
import time
import weakref
from collections.abc import Callable, Generator, Sequence
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

_DEFAULT_RING_SLOTS = 2
_DEFAULT_SLOT_BYTES = 512 * 1024 * 1024
_DEFAULT_NUM_THREADS = 24
_DEFAULT_PLE_OVERLAP_THREADS = 14
_DEFAULT_RING_IDLE_SEC = 10.0
_PY_PREAD_CHUNK_BYTES = 4 * 1024 * 1024
_MAX_HEADER_BYTES = 100 * 1024 * 1024
_MAX_FALLBACK_WARNINGS = 5

_EXT_TRIED = False
_QF_PREAD_RANGES_FN = None
_QF_ALLOC_PINNED_U8_FN = None

# Module-level reusable pinned staging ring shared across consecutive loads
# (e.g. target model + MTP/DFlash draft model) and auto-freed after an idle timeout
# so 1 GiB pinned host RAM is never leaked post-boot.
_RING_CACHE_LOCK = threading.Lock()
_RING_CACHE_KEY: Optional[tuple[bool, Optional[int], int]] = None
_RING_CACHE_BUFS: list[tuple[torch.Tensor, Any]] = []
_RING_CACHE_IDLE_TIMER: Optional[threading.Timer] = None
_RING_CACHE_ACTIVE_LOADERS: int = 0


def _is_rank0() -> bool:
    try:
        return (
            not torch.distributed.is_initialized()
            or torch.distributed.get_rank() == 0
        )
    except Exception:
        return True


def fast_weight_loader_enabled() -> bool:
    """Return True when ``QUASAR_FAST_WEIGHT_LOADER`` is enabled (default ``1`` on CUDA)."""
    raw = os.environ.get("QUASAR_FAST_WEIGHT_LOADER")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return bool(torch.cuda.is_available())


def _resolve_env_int(name: str, default: int, *, min_val: int, max_val: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    return max(min_val, min(max_val, val))


def _resolve_env_float(name: str, default: float, *, min_val: float, max_val: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        return default
    return max(min_val, min(max_val, val))


def _is_ple_async_warm_load_active() -> bool:
    try:
        from sglang.srt.layers.ple_host_table import has_active_ple_warm_load

        return bool(has_active_ple_warm_load())
    except Exception:
        return False


def release_fast_loader_ring() -> int:
    """Release any idle cached pinned staging ring buffers back to the OS.

    Returns the number of bytes released. Safe to call repeatedly or while
    another loader is active (only idle cached buffers are released).
    """
    global _RING_CACHE_KEY, _RING_CACHE_IDLE_TIMER
    with _RING_CACHE_LOCK:
        if _RING_CACHE_IDLE_TIMER is not None:
            _RING_CACHE_IDLE_TIMER.cancel()
            _RING_CACHE_IDLE_TIMER = None
        if not _RING_CACHE_BUFS:
            if _RING_CACHE_ACTIVE_LOADERS == 0:
                _RING_CACHE_KEY = None
            return 0
        to_drop = list(_RING_CACHE_BUFS)
        _RING_CACHE_BUFS.clear()
        if _RING_CACHE_ACTIVE_LOADERS == 0:
            _RING_CACHE_KEY = None

    freed_bytes = 0
    for buf, ev in to_drop:
        if ev is not None:
            try:
                ev.synchronize()
            except Exception:
                pass
        freed_bytes += int(buf.numel()) * int(buf.element_size())
    del to_drop

    if freed_bytes > 0 and _is_rank0():
        logger.info(
            "Quasar: released %.0f MiB idle fast-safetensors pinned ring buffer",
            freed_bytes / (1024 * 1024),
        )
    return freed_bytes


def _acquire_ring_slots(
    ring_slots: int,
    slot_bytes: int,
    use_pinned: bool,
    cuda_device: Optional[int],
) -> tuple[list[_RingSlot], int]:
    global _RING_CACHE_KEY, _RING_CACHE_IDLE_TIMER, _RING_CACHE_ACTIVE_LOADERS
    key = (use_pinned, cuda_device, slot_bytes)
    slots = [_RingSlot(i) for i in range(ring_slots)]
    reused = 0
    stale: list[tuple[torch.Tensor, Any]] = []

    with _RING_CACHE_LOCK:
        _RING_CACHE_ACTIVE_LOADERS += 1
        if _RING_CACHE_IDLE_TIMER is not None:
            _RING_CACHE_IDLE_TIMER.cancel()
            _RING_CACHE_IDLE_TIMER = None
        if use_pinned and _RING_CACHE_KEY == key and _RING_CACHE_BUFS:
            for s in slots:
                if not _RING_CACHE_BUFS:
                    break
                buf, ev = _RING_CACHE_BUFS.pop()
                s.buf = buf
                s.cuda_event = ev
                reused += 1
        elif _RING_CACHE_BUFS and _RING_CACHE_KEY != key:
            stale = list(_RING_CACHE_BUFS)
            _RING_CACHE_BUFS.clear()
            _RING_CACHE_KEY = None

    for _, ev in stale:
        if ev is not None:
            try:
                ev.synchronize()
            except Exception:
                pass
    del stale
    return slots, reused


def _return_ring_slots(
    all_slots: list[_RingSlot],
    slot_bytes: int,
    use_pinned: bool,
    cuda_device: Optional[int],
    *,
    allow_cache: bool,
) -> None:
    global _RING_CACHE_KEY, _RING_CACHE_IDLE_TIMER, _RING_CACHE_ACTIVE_LOADERS
    idle_sec = _resolve_env_float(
        "QUASAR_FAST_WEIGHT_LOADER_RING_IDLE_SEC",
        _DEFAULT_RING_IDLE_SEC,
        min_val=0.0,
        max_val=300.0,
    )
    can_cache = bool(allow_cache and use_pinned and idle_sec > 0.0)
    reusable: list[tuple[torch.Tensor, Any]] = []
    discarded: list[tuple[torch.Tensor, Any]] = []
    for s in all_slots:
        buf, ev = s.buf, s.cuda_event
        s.buf = None
        s.cuda_event = None
        if buf is None:
            continue
        if can_cache and int(buf.numel()) == slot_bytes:
            reusable.append((buf, ev))
        else:
            discarded.append((buf, ev))

    max_cached = max(len(all_slots), _DEFAULT_RING_SLOTS)
    key = (use_pinned, cuda_device, slot_bytes)
    with _RING_CACHE_LOCK:
        _RING_CACHE_ACTIVE_LOADERS = max(0, _RING_CACHE_ACTIVE_LOADERS - 1)
        if can_cache and reusable:
            if _RING_CACHE_KEY != key:
                discarded.extend(_RING_CACHE_BUFS)
                _RING_CACHE_BUFS.clear()
                _RING_CACHE_KEY = key
            for item in reusable:
                if len(_RING_CACHE_BUFS) < max_cached:
                    _RING_CACHE_BUFS.append(item)
                else:
                    discarded.append(item)
            if _RING_CACHE_ACTIVE_LOADERS == 0:
                if _RING_CACHE_IDLE_TIMER is not None:
                    _RING_CACHE_IDLE_TIMER.cancel()
                timer = threading.Timer(idle_sec, release_fast_loader_ring)
                timer.daemon = True
                timer.name = "quasar-fast-loader-ring-reaper"
                _RING_CACHE_IDLE_TIMER = timer
                timer.start()
        elif not can_cache:
            discarded.extend(reusable)
            if _RING_CACHE_ACTIVE_LOADERS == 0 and idle_sec <= 0.0 and _RING_CACHE_BUFS:
                discarded.extend(_RING_CACHE_BUFS)
                _RING_CACHE_BUFS.clear()
                _RING_CACHE_KEY = None

    for _, ev in discarded:
        if ev is not None:
            try:
                ev.synchronize()
            except Exception:
                pass
    del discarded


def _load_fast_loader_ops():
    """Return ``(qf_pread_ranges_parallel, qf_alloc_pinned_u8)`` if compiled in ``qfuse_ext``."""
    global _EXT_TRIED, _QF_PREAD_RANGES_FN, _QF_ALLOC_PINNED_U8_FN
    if _EXT_TRIED:
        return _QF_PREAD_RANGES_FN, _QF_ALLOC_PINNED_U8_FN
    _EXT_TRIED = True
    try:
        from quasar.runtime.moe import _load_ext

        ext = _load_ext()
        if ext is not None:
            _QF_PREAD_RANGES_FN = getattr(ext, "qf_pread_ranges_parallel", None)
            _QF_ALLOC_PINNED_U8_FN = getattr(ext, "qf_alloc_pinned_u8", None)
    except Exception:
        _QF_PREAD_RANGES_FN = None
        _QF_ALLOC_PINNED_U8_FN = None
    return _QF_PREAD_RANGES_FN, _QF_ALLOC_PINNED_U8_FN


def _build_dtype_map() -> dict[str, torch.dtype]:
    mapping: dict[str, torch.dtype] = {
        "BOOL": torch.bool,
        "U8": torch.uint8,
        "I8": torch.int8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
    }
    optional_dtypes = (
        ("U16", "uint16"),
        ("U32", "uint32"),
        ("U64", "uint64"),
        ("F8_E4M3", "float8_e4m3fn"),
        ("F8_E5M2", "float8_e5m2"),
        ("F8_E8M0", "float8_e8m0fnu"),
        ("F4", "float4_e2m1fn_x2"),
        ("C64", "complex64"),
    )
    for st_name, torch_attr in optional_dtypes:
        dt = getattr(torch, torch_attr, None)
        if dt is not None:
            mapping[st_name] = dt
    # Map F8_E8M0 / F4 cleanly to uint8 if PyTorch build lacks dedicated dtypes
    # (byte-length validation below falls back to safe_open if packed shape differs).
    mapping.setdefault("F8_E8M0", torch.uint8)
    mapping.setdefault("F4", torch.uint8)
    return mapping


_SAFETENSORS_DTYPE_MAP: dict[str, torch.dtype] = _build_dtype_map()


@dataclasses.dataclass(frozen=True)
class _TensorSpec:
    key: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    file_off: int
    nbytes: int


@dataclasses.dataclass(frozen=True)
class _ReadBatch:
    entries: tuple[tuple[_TensorSpec, int], ...]
    file_offsets: list[int]
    dst_offsets: list[int]
    lengths: list[int]
    total_bytes: int


class _RingSlot:
    __slots__ = ("idx", "buf", "cuda_event")

    def __init__(self, idx: int) -> None:
        self.idx = idx
        self.buf: Optional[torch.Tensor] = None
        self.cuda_event: Any = None


@dataclasses.dataclass(frozen=True)
class _LoadedBatch:
    slot: _RingSlot
    batch: _ReadBatch
    path: str
    is_last_of_shard: bool


@dataclasses.dataclass(frozen=True)
class _FallbackShard:
    path: str
    already_yielded: frozenset[str] = frozenset()


@dataclasses.dataclass(frozen=True)
class _SkippedShard:
    path: str


@dataclasses.dataclass(frozen=True)
class _ProducerError:
    exc: BaseException


_DONE = object()


def _alloc_staging_u8(nbytes: int, use_pinned: bool) -> torch.Tensor:
    if nbytes <= 0:
        return torch.empty(0, dtype=torch.uint8)
    if use_pinned:
        _, alloc_fn = _load_fast_loader_ops()
        if alloc_fn is not None:
            try:
                return alloc_fn(int(nbytes))
            except Exception:
                pass
        try:
            return torch.empty(int(nbytes), dtype=torch.uint8, pin_memory=True)
        except Exception:
            pass
    return torch.empty(int(nbytes), dtype=torch.uint8)


def _pread_ranges_python(
    path: str,
    dst_u8: torch.Tensor,
    file_offsets: list[int],
    dst_offsets: list[int],
    lengths: list[int],
    num_threads: int,
) -> int:
    """Pure-Python multi-threaded ``os.pread`` fallback when C++ op is unavailable."""
    n_ranges = len(file_offsets)
    if n_ranges == 0:
        return 0

    ranges: list[tuple[int, int, int]] = []
    expected_bytes = 0
    for foff, doff, length in zip(file_offsets, dst_offsets, lengths):
        if length <= 0:
            continue
        ranges.append((foff, doff, length))
        expected_bytes += length
    if expected_bytes == 0:
        return 0

    ranges.sort(key=lambda item: item[0])

    # Coalesce adjacent contiguous ranges and split into 4 MiB stripes.
    coalesced: list[list[int]] = []
    for foff, doff, length in ranges:
        if (
            coalesced
            and coalesced[-1][0] + coalesced[-1][2] == foff
            and coalesced[-1][1] + coalesced[-1][2] == doff
        ):
            coalesced[-1][2] += length
        else:
            coalesced.append([foff, doff, length])

    tasks: list[tuple[int, int, int]] = []
    for foff, doff, length in coalesced:
        pos = 0
        while pos < length:
            chunk = min(_PY_PREAD_CHUNK_BYTES, length - pos)
            tasks.append((foff + pos, doff + pos, chunk))
            pos += chunk

    mv: Optional[memoryview]
    try:
        mv = memoryview(dst_u8.numpy())
    except Exception:
        mv = None

    fd = os.open(path, os.O_RDONLY)
    try:
        posix_fadvise = getattr(os, "posix_fadvise", None)
        if posix_fadvise is not None:
            for flag_name in ("POSIX_FADV_SEQUENTIAL", "POSIX_FADV_WILLNEED"):
                flag = getattr(os, flag_name, None)
                if flag is not None:
                    try:
                        posix_fadvise(fd, 0, 0, flag)
                    except OSError:
                        pass

        def _read_one(task: tuple[int, int, int]) -> int:
            foff, doff, length = task
            done = 0
            while done < length:
                chunk = os.pread(fd, length - done, foff + done)
                if not chunk:
                    raise OSError(
                        f"unexpected EOF reading {path!r} at offset {foff + done}"
                    )
                n = len(chunk)
                if mv is not None:
                    mv[doff + done : doff + done + n] = chunk
                else:
                    src = torch.frombuffer(bytearray(chunk), dtype=torch.uint8)
                    dst_u8[doff + done : doff + done + n].copy_(src)
                done += n
            return done

        workers = max(1, min(32, int(num_threads), len(tasks)))
        if workers <= 1:
            total = sum(_read_one(t) for t in tasks)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                total = sum(pool.map(_read_one, tasks))
        if total != expected_bytes:
            raise OSError(
                f"short read on {path!r}: {total} != {expected_bytes}"
            )
        return total
    finally:
        os.close(fd)


def _pread_ranges(
    path: str,
    dst_u8: torch.Tensor,
    file_offsets: list[int],
    dst_offsets: list[int],
    lengths: list[int],
    num_threads: int,
) -> int:
    pread_fn, _ = _load_fast_loader_ops()
    if pread_fn is not None:
        return int(
            pread_fn(path, dst_u8, file_offsets, dst_offsets, lengths, int(num_threads))
        )
    return _pread_ranges_python(
        path, dst_u8, file_offsets, dst_offsets, lengths, num_threads
    )


def _drop_file_cache(path: str) -> None:
    posix_fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if posix_fadvise is None or dontneed is None:
        return
    fd = None
    try:
        fd = os.open(path, os.O_RDONLY)
        posix_fadvise(fd, 0, 0, dontneed)
    except OSError:
        pass
    finally:
        if fd is not None:
            os.close(fd)


def _parse_shard_specs(
    path: str,
    skip_key_pred: Optional[Callable[[str], bool]],
) -> tuple[Optional[list[_TensorSpec]], int, int, Optional[str]]:
    """Parse one safetensors header into sorted kept ``_TensorSpec``s.

    Returns ``(None, 0, 0, reason)`` if the shard contains an unrecognized dtype
    or unexpected header layout so the caller can cleanly fall back to
    ``safetensors.safe_open`` with an explicit diagnostic reason.
    """
    try:
        with open(path, "rb") as fh:
            file_size = os.fstat(fh.fileno()).st_size
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                return None, 0, 0, "short header length prefix"
            (header_len,) = struct.unpack("<Q", raw_len)
            if (
                header_len == 0
                or header_len > _MAX_HEADER_BYTES
                or 8 + header_len > file_size
            ):
                return None, 0, 0, f"invalid header_len={header_len} (file_size={file_size})"
            header = json.loads(fh.read(header_len).decode("utf-8"))
    except Exception as exc:
        return None, 0, 0, f"header read/parse error: {exc}"

    if not isinstance(header, dict):
        return None, 0, 0, "header JSON is not a dict"

    data_base = 8 + header_len
    specs: list[_TensorSpec] = []
    skipped_keys = 0
    skipped_bytes = 0

    for key, meta in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(meta, dict):
            return None, 0, 0, f"non-dict metadata for key {key!r}"
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not isinstance(offsets[0], int)
            or not isinstance(offsets[1], int)
        ):
            return None, 0, 0, f"invalid data_offsets for key {key!r}"
        start, end = offsets
        if start < 0 or end < start or data_base + end > file_size:
            return None, 0, 0, f"out-of-bounds data_offsets [{start}, {end}) for key {key!r}"
        nbytes = end - start

        if skip_key_pred is not None and skip_key_pred(key):
            skipped_keys += 1
            skipped_bytes += nbytes
            continue

        dtype_str = meta.get("dtype")
        torch_dtype = _SAFETENSORS_DTYPE_MAP.get(dtype_str) if isinstance(dtype_str, str) else None
        if torch_dtype is None:
            return None, 0, 0, f"unsupported safetensors dtype {dtype_str!r} for key {key!r}"

        raw_shape = meta.get("shape")
        if not isinstance(raw_shape, list) or any(
            not isinstance(d, int) or d < 0 for d in raw_shape
        ):
            return None, 0, 0, f"invalid shape {raw_shape!r} for key {key!r}"
        shape = tuple(raw_shape)
        numel = math.prod(shape) if shape else 1
        elem_size = getattr(torch_dtype, "itemsize", None)
        if elem_size is None:
            elem_size = torch.empty((), dtype=torch_dtype).element_size()
        if numel * elem_size != nbytes:
            return (
                None,
                0,
                0,
                f"byte-length mismatch for key {key!r} (dtype={dtype_str}, shape={shape}, nbytes={nbytes})",
            )

        specs.append(
            _TensorSpec(
                key=key,
                dtype=torch_dtype,
                shape=shape,
                file_off=data_base + start,
                nbytes=nbytes,
            )
        )

    # Sort by file_off to ensure strictly sequential I/O and maximal range coalescing.
    specs.sort(key=lambda s: s.file_off)
    return specs, skipped_keys, skipped_bytes, None


def _pack_specs_into_batches(
    specs: list[_TensorSpec],
    slot_bytes: int,
) -> list[_ReadBatch]:
    """Pack sorted ``_TensorSpec``s into staging-ring batches <= ``slot_bytes``."""
    if not specs:
        return []

    batches: list[_ReadBatch] = []
    cur_entries: list[tuple[_TensorSpec, int]] = []
    cur_foffs: list[int] = []
    cur_doffs: list[int] = []
    cur_lens: list[int] = []
    cur_pos = 0

    def _flush() -> None:
        nonlocal cur_entries, cur_foffs, cur_doffs, cur_lens, cur_pos
        if not cur_entries:
            return
        batches.append(
            _ReadBatch(
                entries=tuple(cur_entries),
                file_offsets=cur_foffs,
                dst_offsets=cur_doffs,
                lengths=cur_lens,
                total_bytes=cur_pos,
            )
        )
        cur_entries = []
        cur_foffs = []
        cur_doffs = []
        cur_lens = []
        cur_pos = 0

    for spec in specs:
        if spec.nbytes == 0:
            cur_entries.append((spec, 0))
            continue

        align = spec.dtype.itemsize
        aligned_pos = cur_pos
        if align > 1 and (aligned_pos % align) != 0:
            aligned_pos = ((aligned_pos + align - 1) // align) * align

        # Start a new batch if adding this tensor would exceed slot_bytes.
        # (An individual tensor > slot_bytes gets its own batch and grows the slot.)
        if cur_entries and aligned_pos + spec.nbytes > slot_bytes:
            _flush()
            aligned_pos = 0

        cur_entries.append((spec, aligned_pos))
        cur_foffs.append(spec.file_off)
        cur_doffs.append(aligned_pos)
        cur_lens.append(spec.nbytes)
        cur_pos = aligned_pos + spec.nbytes

        if cur_pos >= slot_bytes:
            _flush()

    _flush()
    return batches


def _safe_open_fallback(
    path: str,
    skip_key_pred: Optional[Callable[[str], bool]],
    already_yielded: frozenset[str] = frozenset(),
) -> Generator[tuple[str, torch.Tensor], None, None]:
    import safetensors

    with safetensors.safe_open(path, framework="pt", device="cpu") as fh:
        for name in fh.keys():
            if name in already_yielded:
                continue
            if skip_key_pred is not None and skip_key_pred(name):
                continue
            yield name, fh.get_tensor(name)


def fast_safetensors_weights_iterator(
    hf_weights_files: Sequence[str],
    *,
    skip_key_pred: Optional[Callable[[str], bool]] = None,
    ring_slots: int = _DEFAULT_RING_SLOTS,
    slot_bytes: int = _DEFAULT_SLOT_BYTES,
    num_threads: int = _DEFAULT_NUM_THREADS,
    drop_cache_after_load: bool = False,
    enable_tqdm: bool = False,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Stream safetensors weights via parallel ``pread()`` into a bounded pinned ring.

    Args:
        hf_weights_files: Ordered sequence of ``.safetensors`` shard paths.
        skip_key_pred: Optional predicate ``(key: str) -> bool``. Matching keys
            are skipped during header parsing before reading a single byte.
        ring_slots: Number of staging ring slots (default ``2``).
        slot_bytes: Target capacity per staging slot in bytes (default ``512 MiB``).
            Individual tensors larger than ``slot_bytes`` temporarily expand one
            slot and release it immediately after yielding.
        num_threads: Parallel ``pread()`` worker threads per batch (clamped ``1..32``).
        drop_cache_after_load: If True, call ``POSIX_FADV_DONTNEED`` after each shard.
        enable_tqdm: If True and ``tqdm`` is available, display a shard progress bar.
    """
    files = list(hf_weights_files)
    if not files:
        return

    ring_slots = max(1, int(ring_slots))
    slot_bytes = max(1, int(slot_bytes))
    num_threads = max(1, min(32, int(num_threads)))
    use_pinned = bool(torch.cuda.is_available())

    # Allow runtime environment overrides when callers pass the default values.
    if num_threads == _DEFAULT_NUM_THREADS:
        raw_threads = os.environ.get("QUASAR_FAST_WEIGHT_LOADER_THREADS", "").strip()
        if raw_threads:
            num_threads = _resolve_env_int(
                "QUASAR_FAST_WEIGHT_LOADER_THREADS",
                num_threads,
                min_val=1,
                max_val=32,
            )
        elif _is_ple_async_warm_load_active():
            # Balance I/O threads with concurrent async PLE warm-load (10 + 14 = 24).
            num_threads = _DEFAULT_PLE_OVERLAP_THREADS
    if slot_bytes == _DEFAULT_SLOT_BYTES:
        slot_mb = _resolve_env_int(
            "QUASAR_FAST_WEIGHT_LOADER_SLOT_MB",
            _DEFAULT_SLOT_BYTES // (1024 * 1024),
            min_val=16,
            max_val=4096,
        )
        slot_bytes = slot_mb * 1024 * 1024
    if ring_slots == _DEFAULT_RING_SLOTS:
        ring_slots = _resolve_env_int(
            "QUASAR_FAST_WEIGHT_LOADER_SLOTS",
            ring_slots,
            min_val=1,
            max_val=8,
        )

    # Preload native C++ pread/pinned-alloc ops on the main thread before spawning
    # the background prefetch thread (avoids import-lock contention on qfuse_ext).
    _load_fast_loader_ops()
    cuda_device: Optional[int] = None
    if use_pinned and torch.cuda.is_initialized():
        try:
            cuda_device = int(torch.cuda.current_device())
        except Exception:
            cuda_device = None

    all_slots, reused_slots = _acquire_ring_slots(
        ring_slots, slot_bytes, use_pinned, cuda_device
    )
    is_rank0 = _is_rank0()
    if is_rank0:
        reuse_suffix = f", reused {reused_slots}/{ring_slots} pinned slots" if reused_slots > 0 else ""
        logger.info(
            "Quasar: fast parallel safetensors loader active (%d shards, %d threads, ring=%dx%d MiB%s)",
            len(files),
            num_threads,
            ring_slots,
            slot_bytes // (1024 * 1024),
            reuse_suffix,
        )

    pbar = None
    if enable_tqdm:
        try:
            from tqdm.auto import tqdm

            pbar = tqdm(
                total=len(files),
                desc="Loading safetensors checkpoint shards (Quasar fast)",
            )
        except Exception:
            pbar = None

    free_slots: queue.Queue[_RingSlot] = queue.Queue()
    for s in all_slots:
        free_slots.put(s)
    ready_queue: queue.Queue[Any] = queue.Queue(maxsize=ring_slots)
    stop_event = threading.Event()

    stats_lock = threading.Lock()
    stats = {
        "bytes_read": 0,
        "tensors_loaded": 0,
        "skipped_keys": 0,
        "skipped_bytes": 0,
        "fallback_shards": 0,
        "shards": len(files),
    }

    def _put_ready(item: Any) -> bool:
        while not stop_event.is_set():
            try:
                ready_queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _get_free_slot() -> Optional[_RingSlot]:
        while not stop_event.is_set():
            try:
                return free_slots.get(timeout=0.1)
            except queue.Empty:
                continue
        return None

    def _producer() -> None:
        if cuda_device is not None:
            try:
                torch.cuda.set_device(cuda_device)
            except Exception:
                pass
        fallback_warnings = 0
        try:
            for st_file in files:
                if stop_event.is_set():
                    break
                specs, skipped_keys, skipped_bytes, fallback_reason = _parse_shard_specs(
                    st_file, skip_key_pred
                )
                if specs is None:
                    with stats_lock:
                        stats["fallback_shards"] += 1
                    if is_rank0 and fallback_warnings < _MAX_FALLBACK_WARNINGS:
                        fallback_warnings += 1
                        logger.warning(
                            "Quasar: fast parallel safetensors falling back to safe_open on %s (%s)",
                            st_file,
                            fallback_reason or "unknown",
                        )
                    if not _put_ready(_FallbackShard(path=st_file)):
                        break
                    continue

                if skipped_keys:
                    with stats_lock:
                        stats["skipped_keys"] += skipped_keys
                        stats["skipped_bytes"] += skipped_bytes

                batches = _pack_specs_into_batches(specs, slot_bytes)
                if not batches:
                    # Shard had 0 kept tensors (all skipped or empty).
                    if not _put_ready(_SkippedShard(path=st_file)):
                        break
                    continue

                emitted_keys: set[str] = set()
                n_batches = len(batches)
                for b_idx, batch in enumerate(batches):
                    if stop_event.is_set():
                        break
                    slot = _get_free_slot()
                    if slot is None:
                        break
                    try:
                        if slot.cuda_event is not None:
                            slot.cuda_event.synchronize()
                            slot.cuda_event = None
                        need_bytes = batch.total_bytes
                        if need_bytes > 0:
                            if slot.buf is None or slot.buf.numel() < need_bytes:
                                slot.buf = None
                                alloc_bytes = max(slot_bytes, need_bytes)
                                slot.buf = _alloc_staging_u8(alloc_bytes, use_pinned)
                            nread = _pread_ranges(
                                st_file,
                                slot.buf,
                                batch.file_offsets,
                                batch.dst_offsets,
                                batch.lengths,
                                num_threads,
                            )
                            with stats_lock:
                                stats["bytes_read"] += nread
                    except Exception as exc:
                        logger.warning(
                            "Quasar fast safetensors loader failed on %s (%s); "
                            "falling back to safetensors.safe_open for remaining keys",
                            st_file,
                            exc,
                        )
                        free_slots.put(slot)
                        with stats_lock:
                            stats["fallback_shards"] += 1
                        if not _put_ready(
                            _FallbackShard(
                                path=st_file,
                                already_yielded=frozenset(emitted_keys),
                            )
                        ):
                            return
                        break

                    for spec, _ in batch.entries:
                        emitted_keys.add(spec.key)
                    if not _put_ready(
                        _LoadedBatch(
                            slot=slot,
                            batch=batch,
                            path=st_file,
                            is_last_of_shard=(b_idx == n_batches - 1),
                        )
                    ):
                        free_slots.put(slot)
                        return
        except BaseException as exc:
            _put_ready(_ProducerError(exc))
        finally:
            while True:
                try:
                    ready_queue.put(_DONE, timeout=0.1)
                    break
                except queue.Full:
                    if stop_event.is_set():
                        break

    t_start = time.perf_counter()
    producer = threading.Thread(
        target=_producer,
        name="quasar-fast-safetensors-prefetch",
        daemon=True,
    )
    producer_started = False

    # Delay releasing a finished slot by one yield so Python's `for k, v in it:`
    # loop variable drops its reference to the previous batch's last tensor
    # before we check weakref liveness.
    pending_release: Optional[tuple[_RingSlot, list[weakref.ReferenceType[torch.Tensor]]]] = None

    def _release_slot(
        slot: _RingSlot,
        view_refs: list[weakref.ReferenceType[torch.Tensor]],
    ) -> None:
        still_referenced = any(r() is not None for r in view_refs)
        oversized = slot.buf is not None and slot.buf.numel() > slot_bytes
        if still_referenced or oversized:
            # Detach buffer: retained views keep storage alive safely; oversized
            # temporary slots return pinned memory immediately once unreferenced.
            slot.buf = None
            slot.cuda_event = None
        elif use_pinned and torch.cuda.is_initialized():
            try:
                ev = torch.cuda.Event()
                ev.record()
                slot.cuda_event = ev
            except Exception:
                slot.cuda_event = None
        free_slots.put(slot)

    try:
        producer.start()
        producer_started = True
        while True:
            if pending_release is not None and ring_slots == 1:
                _release_slot(*pending_release)
                pending_release = None

            item = ready_queue.get()
            if item is _DONE:
                break
            if isinstance(item, _ProducerError):
                raise item.exc
            if isinstance(item, _SkippedShard):
                if pbar is not None:
                    pbar.update(1)
                continue
            if isinstance(item, _FallbackShard):
                if pending_release is not None:
                    _release_slot(*pending_release)
                    pending_release = None
                for name, tensor in _safe_open_fallback(
                    item.path, skip_key_pred, item.already_yielded
                ):
                    with stats_lock:
                        stats["tensors_loaded"] += 1
                        stats["bytes_read"] += int(tensor.numel()) * int(tensor.element_size())
                    yield name, tensor
                    del tensor
                if drop_cache_after_load:
                    _drop_file_cache(item.path)
                if pbar is not None:
                    pbar.update(1)
                continue

            assert isinstance(item, _LoadedBatch)
            slot = item.slot
            buf = slot.buf
            view_refs: list[weakref.ReferenceType[torch.Tensor]] = []
            try:
                for spec, dst_off in item.batch.entries:
                    if spec.nbytes == 0:
                        tensor = torch.empty(spec.shape, dtype=spec.dtype)
                    else:
                        assert buf is not None
                        tensor = (
                            buf[dst_off : dst_off + spec.nbytes]
                            .view(spec.dtype)
                            .view(spec.shape)
                        )
                        view_refs.append(weakref.ref(tensor))
                    with stats_lock:
                        stats["tensors_loaded"] += 1
                    yield spec.key, tensor
                    del tensor
                    if pending_release is not None:
                        _release_slot(*pending_release)
                        pending_release = None
            except BaseException:
                _release_slot(slot, view_refs)
                raise

            if item.is_last_of_shard:
                if drop_cache_after_load:
                    _drop_file_cache(item.path)
                if pbar is not None:
                    pbar.update(1)

            if pending_release is not None:
                _release_slot(*pending_release)
            pending_release = (slot, view_refs)
    finally:
        stop_event.set()
        if pending_release is not None:
            _release_slot(*pending_release)
            pending_release = None
        # Drain ready_queue so the producer thread can never block on put().
        while True:
            try:
                leftover = ready_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(leftover, _LoadedBatch):
                leftover.slot.buf = None
                leftover.slot.cuda_event = None
                free_slots.put(leftover.slot)
        if producer_started:
            producer.join(timeout=10.0)
        _return_ring_slots(
            all_slots,
            slot_bytes,
            use_pinned,
            cuda_device,
            allow_cache=(not producer_started) or (not producer.is_alive()),
        )
        if pbar is not None:
            pbar.close()

        elapsed = max(time.perf_counter() - t_start, 1e-6)
        with stats_lock:
            bytes_read = stats["bytes_read"]
            tensors_loaded = stats["tensors_loaded"]
            skipped_keys = stats["skipped_keys"]
            fallback_shards = stats["fallback_shards"]
            total_shards = stats["shards"]
        if is_rank0:
            gib_read = bytes_read / (1024**3)
            logger.info(
                "Quasar: fast parallel safetensors loaded %.2f GiB (%d tensors, skipped %d reused PLE tensors) in %.2f s (%.2f GiB/s)",
                gib_read,
                tensors_loaded,
                skipped_keys,
                elapsed,
                gib_read / elapsed,
            )
            if fallback_shards > 0:
                logger.warning(
                    "Quasar: fast parallel safetensors fell back to safetensors.safe_open on %d/%d shards",
                    fallback_shards,
                    total_shards,
                )
