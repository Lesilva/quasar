"""Graceful Linux ``mlock`` / ``munlock`` page-locking for parked host KV & PLE buffers.

Inspired by Basalt's parked-conversation page-locking (#2115): on Linux hosts with
large CPU-resident KV/Mamba pools or file-backed PLE tables, kernel memory reclaim
can silently evict unpinned host pages and trigger bursts of major page faults when
a parked agent session is restored.

This helper locks resident host tensors in physical RAM via ``libc.mlock`` while
strictly honoring:
  - ``QUASAR_HOST_MLOCK=1`` (opt-in via ``--host-mlock`` or env; ``0`` disables)
  - ``QUASAR_HOST_MLOCK_MAX_MB`` (optional explicit MiB cap)
  - ``RLIMIT_MEMLOCK`` soft limit and a 70% ``/proc/meminfo`` ``MemAvailable`` ceiling

If the container lacks ``CAP_IPC_LOCK`` or ``ulimit -l`` is below the requested
range, locking degrades gracefully (partial lock or clean no-op with a single warning)
and NEVER crashes startup. Following Basalt #2641, a zero-byte kernel refusal
(``ENOMEM`` / ``EPERM`` / ``EAGAIN`` on a non-empty ``mlock`` attempt) latches a
process-wide ``_REFUSED`` circuit breaker so subsequent ``mlock_tensor()`` /
``mlock_range()`` calls short-circuit immediately with ``reason="refused"`` without
spamming failed syscalls. Locked ranges are automatically unlocked on process exit.
"""

from __future__ import annotations

import atexit
import ctypes
import errno
import logging
import os
import resource
import sys
import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
_LOCK = threading.Lock()
_LOCKED_RANGES: List[Tuple[int, int, str]] = []
_TOTAL_LOCKED_BYTES: int = 0
_LIBC_INITIALIZED: bool = False
_LIBC: Optional[ctypes.CDLL] = None
_ATEXIT_REGISTERED: bool = False
_WARNED_ONCE: bool = False
_REFUSED: bool = False
_REFUSAL_ERRNOS = frozenset({errno.ENOMEM, errno.EPERM, errno.EAGAIN})


@dataclass(frozen=True)
class MlockResult:
    locked_bytes: int
    requested_bytes: int
    reason: str = "ok"


def host_mlock_enabled() -> bool:
    raw = os.environ.get("QUASAR_HOST_MLOCK", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _get_libc() -> Optional[ctypes.CDLL]:
    global _LIBC_INITIALIZED, _LIBC
    if _LIBC_INITIALIZED:
        return _LIBC
    _LIBC_INITIALIZED = True
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mlock.restype = ctypes.c_int
        libc.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.munlock.restype = ctypes.c_int
        _LIBC = libc
    except Exception:
        _LIBC = None
    return _LIBC


def _read_mem_available_bytes() -> Optional[int]:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        return None
    return None


def compute_mlock_budget_bytes(already_locked: int = 0) -> int:
    """Return remaining safe byte budget for ``mlock`` calls."""
    candidates: List[int] = []

    raw_cap = os.environ.get("QUASAR_HOST_MLOCK_MAX_MB", "").strip()
    if raw_cap:
        try:
            cap_mb = int(raw_cap)
            if cap_mb <= 0:
                return 0
            candidates.append(cap_mb * 1024 * 1024)
        except ValueError:
            pass

    if hasattr(resource, "RLIMIT_MEMLOCK"):
        try:
            soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
            if soft != resource.RLIM_INFINITY and soft >= 0:
                # Leave a small 16 MiB cushion for libc/runtime locks.
                candidates.append(max(0, int(soft) - 16 * 1024 * 1024))
        except (OSError, ValueError):
            pass

    mem_avail = _read_mem_available_bytes()
    if mem_avail is not None:
        candidates.append(int(mem_avail * 0.70))

    if not candidates:
        return 0
    total_ceiling = min(candidates)
    remaining = max(0, total_ceiling - max(0, int(already_locked)))
    return (remaining // _PAGE_SIZE) * _PAGE_SIZE


def mlock_range(addr: int, nbytes: int, *, label: str = "host_buffer") -> MlockResult:
    """Page-lock up to ``nbytes`` starting at ``addr`` within safe RAM/rlimit ceilings."""
    global _TOTAL_LOCKED_BYTES, _ATEXIT_REGISTERED, _WARNED_ONCE, _REFUSED

    req_bytes = max(0, int(nbytes))
    if req_bytes == 0 or addr <= 0:
        return MlockResult(0, req_bytes, "empty")
    if not host_mlock_enabled():
        return MlockResult(0, req_bytes, "disabled")
    if _REFUSED:
        return MlockResult(0, req_bytes, "refused")

    libc = _get_libc()
    if libc is None:
        return MlockResult(0, req_bytes, "unsupported_platform")

    with _LOCK:
        if _REFUSED:
            return MlockResult(0, req_bytes, "refused")

        budget = compute_mlock_budget_bytes(_TOTAL_LOCKED_BYTES)
        if budget < _PAGE_SIZE:
            if not _WARNED_ONCE:
                _WARNED_ONCE = True
                logger.warning(
                    "Quasar host mlock skipped for %s (requested %.1f MiB): "
                    "RLIMIT_MEMLOCK or MemAvailable budget exhausted.",
                    label,
                    req_bytes / (1024 * 1024),
                )
            return MlockResult(0, req_bytes, "budget_exhausted")

        # Align start address down to page boundary and clamp length to budget.
        aligned_addr = (addr // _PAGE_SIZE) * _PAGE_SIZE
        lead = addr - aligned_addr
        want_aligned = ((req_bytes + lead + _PAGE_SIZE - 1) // _PAGE_SIZE) * _PAGE_SIZE
        lock_len = min(want_aligned, budget)
        lock_len = (lock_len // _PAGE_SIZE) * _PAGE_SIZE
        if lock_len < _PAGE_SIZE:
            return MlockResult(0, req_bytes, "budget_too_small")

        ctypes.set_errno(0)
        rc = libc.mlock(ctypes.c_void_p(aligned_addr), ctypes.c_size_t(lock_len))
        if rc != 0:
            err = ctypes.get_errno()
            err_name = errno.errorcode.get(err, str(err))
            if err in _REFUSAL_ERRNOS:
                _REFUSED = True
            if not _WARNED_ONCE:
                _WARNED_ONCE = True
                logger.warning(
                    "Quasar host mlock declined for %s (%.1f MiB, errno=%s); "
                    "continuing with pageable host RAM.",
                    label,
                    lock_len / (1024 * 1024),
                    err_name,
                )
            return MlockResult(0, req_bytes, f"mlock_failed:{err_name}")

        _LOCKED_RANGES.append((aligned_addr, lock_len, label))
        _TOTAL_LOCKED_BYTES += lock_len
        if not _ATEXIT_REGISTERED:
            atexit.register(munlock_all)
            _ATEXIT_REGISTERED = True

        logger.info(
            "Quasar host mlock: pinned %.1f / %.1f MiB for %s (total locked %.1f MiB).",
            lock_len / (1024 * 1024),
            req_bytes / (1024 * 1024),
            label,
            _TOTAL_LOCKED_BYTES / (1024 * 1024),
        )
        return MlockResult(lock_len, req_bytes, "ok")


def mlock_tensor(tensor, *, label: str = "host_tensor") -> MlockResult:
    """Page-lock a CPU PyTorch tensor if host mlock is enabled and not CUDA-pinned."""
    if tensor is None or not host_mlock_enabled():
        return MlockResult(0, 0, "disabled")
    if _REFUSED:
        return MlockResult(0, 0, "refused")
    try:
        if getattr(tensor, "is_cuda", False):
            return MlockResult(0, 0, "not_cpu")
        if callable(getattr(tensor, "is_pinned", None)) and tensor.is_pinned():
            # CUDA host-pinned allocations are already page-locked by the driver.
            nbytes = int(tensor.numel()) * int(tensor.element_size())
            return MlockResult(nbytes, nbytes, "already_cuda_pinned")
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        if nbytes <= 0:
            return MlockResult(0, 0, "empty")
        return mlock_range(int(tensor.data_ptr()), nbytes, label=label)
    except Exception as exc:
        logger.debug("Quasar mlock_tensor skipped for %s: %s", label, exc)
        return MlockResult(0, 0, "error")


def munlock_all() -> int:
    """Unlock all ranges locked by Quasar and return total unlocked bytes."""
    global _TOTAL_LOCKED_BYTES
    libc = _get_libc()
    unlocked = 0
    with _LOCK:
        for addr, length, _label in reversed(_LOCKED_RANGES):
            if libc is not None:
                try:
                    libc.munlock(ctypes.c_void_p(addr), ctypes.c_size_t(length))
                except Exception:
                    pass
            unlocked += length
        _LOCKED_RANGES.clear()
        _TOTAL_LOCKED_BYTES = 0
    return unlocked


def total_locked_bytes() -> int:
    with _LOCK:
        return _TOTAL_LOCKED_BYTES


def is_mlock_refused() -> bool:
    with _LOCK:
        return _REFUSED


def _reset_state_for_tests() -> None:
    """Reset module-level mlock tracking and refusal circuit-breaker for unit tests."""
    global _TOTAL_LOCKED_BYTES, _WARNED_ONCE, _REFUSED, _LIBC_INITIALIZED, _LIBC
    with _LOCK:
        _LOCKED_RANGES.clear()
        _TOTAL_LOCKED_BYTES = 0
        _WARNED_ONCE = False
        _REFUSED = False
        _LIBC_INITIALIZED = False
        _LIBC = None
