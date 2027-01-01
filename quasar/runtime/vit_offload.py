"""Dynamic zero-idle-VRAM Vision Tower (ViT) CPU pinned offload and block streaming.

When ``QUASAR_VIT_DYNAMIC_OFFLOAD=1`` is active, the vision tower's parameters and
non-scalar buffers are moved to pinned host RAM after checkpoint load and replaced
on GPU with 0-byte CUDA sentinels (preserving ``.device`` / ``.dtype`` properties
while holding **0 B idle GPU VRAM**):

- **Zero-overhead text path**: pure-text requests never invoke ``visual.forward``
  and incur zero VRAM or latency overhead.
- **2-slot double-buffered block-streaming mode** (``QUASAR_VIT_STREAM_BLOCKS=1``,
  default): when a multimodal request arrives and the vision tower exposes a
  block list (e.g. ``visual.blocks`` on Qwen3-VL / Qwen4-Exp), lightweight shell
  modules (``patch_embed``, ``pos_embed``, ``rotary_pos_emb``, ``merger``,
  ``deepstack_merger_list``) are transferred to GPU once per call while
  transformer blocks stream through two reusable GPU slot buffers on an async
  H2D ``copy_stream`` overlapped with ``compute_stream``. Peak ViT weight VRAM
  is capped to ``shell + 2 * max_block`` (< 180 MiB on Qwen4-Exp / Agent-Venus),
  preventing OOM even with a 2.3M+ NVFP4 KV pool.
- **Bulk mode fallback** (``QUASAR_VIT_STREAM_BLOCKS=0`` or towers without a
  block list): async pinned H2D of the full tower into one transient GPU buffer,
  run forward, and release all GPU storage immediately in ``finally:``.
"""
from __future__ import annotations

import dataclasses
import functools
import gc
import logging
import os
import threading
import time
from typing import TYPE_CHECKING, Any, Iterable, Optional

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - lightweight CLI / offline CI without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

logger = logging.getLogger(__name__)

_ALIGNMENT_BYTES = 256
_VISION_TOWER_ATTRS = ("visual", "vision_tower", "vision_encoder", "vision")


def _env_truthy(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name, default)
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def vit_dynamic_offload_enabled() -> bool:
    """Return True iff dynamic zero-idle-VRAM ViT offload is enabled via env."""
    return _env_truthy("QUASAR_VIT_DYNAMIC_OFFLOAD", "0")


def vit_stream_blocks_enabled() -> bool:
    """Return True iff 2-slot double-buffered per-block ViT streaming is enabled."""
    return _env_truthy("QUASAR_VIT_STREAM_BLOCKS", "1")


def vit_per_image_enabled() -> bool:
    """Return True iff multi-image vision encoding should run one image at a time."""
    return _env_truthy("QUASAR_VIT_PER_IMAGE", "1")


def _align_up(nbytes: int, align: int = _ALIGNMENT_BYTES) -> int:
    if nbytes <= 0:
        return 0
    return (nbytes + align - 1) & ~(align - 1)


def _is_cuda_graph_capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _copy_to_pinned_cpu(tensor: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Copy a tensor to pinned host memory with a safe unpinned fallback."""
    t_contig = tensor.detach().contiguous()
    try:
        cpu_t = torch.empty(
            t_contig.shape,
            dtype=t_contig.dtype,
            device="cpu",
            pin_memory=True,
        )
        cpu_t.copy_(t_contig, non_blocking=False)
        return cpu_t, True
    except Exception:
        return t_contig.to(device="cpu", copy=True), False


def _free_cuda_tensors(tensors: Iterable[Optional[torch.Tensor]]) -> None:
    for t in tensors:
        if t is None:
            continue
        try:
            if t.is_cuda and t.untyped_storage().nbytes() > 0:
                t.untyped_storage().resize_(0)
        except Exception:
            pass


@dataclasses.dataclass
class _OffloadedEntry:
    module: nn.Module
    attr_name: str
    is_param: bool
    cpu_tensor: torch.Tensor
    device: torch.device
    dtype: torch.dtype
    shape: tuple[int, ...]
    nbytes: int
    sentinel: torch.Tensor
    block_idx: int = -1


@dataclasses.dataclass
class _TowerOffloadState:
    tower: nn.Module
    device: torch.device
    entries: list[_OffloadedEntry]
    shell_entries: list[_OffloadedEntry]
    block_entries: list[list[_OffloadedEntry]]
    blocks_module_list: Optional[nn.ModuleList]
    stream_blocks: bool
    bytes_offloaded: int
    pinned_count: int
    shell_aligned_bytes: int
    max_block_aligned_bytes: int
    total_aligned_bytes: int
    lock: threading.RLock = dataclasses.field(default_factory=threading.RLock)
    active_depth: int = 0
    forward_calls: int = 0
    blocks_streamed_this_call: int = 0
    copy_stream: Optional[Any] = None
    orig_tower_forward: Any = None
    orig_block_forwards: list[Any] = dataclasses.field(default_factory=list)
    # Transient per-forward streaming state (always cleared in `finally:`)
    active_compute_stream: Optional[Any] = None
    active_slot_bufs: list[torch.Tensor] = dataclasses.field(default_factory=list)
    active_slot_ready_events: list[Optional[Any]] = dataclasses.field(default_factory=list)
    active_slot_free_events: list[Optional[Any]] = dataclasses.field(default_factory=list)
    active_slot_views: dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]] = dataclasses.field(
        default_factory=dict
    )
    active_block_extras: list[torch.Tensor] = dataclasses.field(default_factory=list)


def _bind_entry(entry: _OffloadedEntry, tensor: torch.Tensor) -> None:
    if entry.is_param:
        param = entry.module._parameters.get(entry.attr_name)
        if param is not None:
            param.data = tensor
        else:
            setattr(entry.module, entry.attr_name, nn.Parameter(tensor, requires_grad=False))
    else:
        entry.module._buffers[entry.attr_name] = tensor


def _restore_entries(entries: Iterable[_OffloadedEntry]) -> None:
    for entry in entries:
        _bind_entry(entry, entry.sentinel)


def _aligned_total_bytes(entries: Iterable[_OffloadedEntry]) -> int:
    total = 0
    for entry in entries:
        total += _align_up(entry.nbytes)
    return total


def _materialize_entries(
    entries: list[_OffloadedEntry],
    flat_buf: Optional[torch.Tensor],
    device: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Copy pinned CPU entries onto GPU via 256B-aligned views inside ``flat_buf``."""
    views: list[torch.Tensor] = []
    extras: list[torch.Tensor] = []
    offset = 0
    for entry in entries:
        gpu_view: Optional[torch.Tensor] = None
        if flat_buf is not None and entry.nbytes > 0:
            aligned_end = offset + entry.nbytes
            if aligned_end <= flat_buf.numel():
                try:
                    gpu_view = (
                        flat_buf[offset:aligned_end]
                        .view(entry.dtype)
                        .view(entry.shape)
                    )
                    offset += _align_up(entry.nbytes)
                except Exception:
                    gpu_view = None
        if gpu_view is None:
            gpu_view = torch.empty(entry.shape, dtype=entry.dtype, device=device)
            extras.append(gpu_view)
        gpu_view.copy_(entry.cpu_tensor, non_blocking=True)
        views.append(gpu_view)
    return views, extras


def _find_streamable_blocks(tower: nn.Module) -> Optional[nn.ModuleList]:
    """Locate the primary transformer block ModuleList on a vision tower."""
    candidates = [
        getattr(tower, "blocks", None),
        getattr(getattr(tower, "transformer", None), "layers", None),
        getattr(
            getattr(getattr(tower, "vision_encoder", None), "transformer", None),
            "layers",
            None,
        ),
        getattr(getattr(tower, "encoder", None), "layers", None),
    ]
    for cand in candidates:
        if isinstance(cand, nn.ModuleList) and len(cand) > 0:
            return cand
    return None


def _discover_vision_towers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Find vision tower submodule(s) on a VLM (or accept a tower directly)."""
    found: list[tuple[str, nn.Module]] = []
    seen: set[int] = set()
    for attr in _VISION_TOWER_ATTRS:
        sub = getattr(model, attr, None)
        if isinstance(sub, nn.Module) and id(sub) not in seen:
            seen.add(id(sub))
            found.append((attr, sub))
    if not found and isinstance(model, nn.Module):
        if (
            _find_streamable_blocks(model) is not None
            or hasattr(model, "patch_embed")
            or hasattr(model, "patch_conv")
        ):
            found.append(("self", model))
    return found


def _disable_tower_cuda_graphs(tower: nn.Module) -> None:
    """Disable any persistent ViT CUDA graph runners / cached GPU geometry."""
    for attr in ("graph_runners", "cuda_graph_runner"):
        if hasattr(tower, attr):
            try:
                setattr(tower, attr, None)
            except Exception:
                pass
    clear_fn = getattr(tower, "clear_geometry_cache", None)
    if callable(clear_fn):
        try:
            clear_fn()
        except Exception:
            pass


def _ensure_copy_stream(state: _TowerOffloadState) -> Any:
    if state.copy_stream is None:
        state.copy_stream = torch.cuda.Stream(device=state.device)
    return state.copy_stream


def _preload_block(state: _TowerOffloadState, block_idx: int) -> None:
    """Launch async H2D copy of ``blocks[block_idx]`` into double-buffer slot."""
    if block_idx in state.active_slot_views:
        return
    entries = state.block_entries[block_idx]
    num_slots = len(state.active_slot_bufs)
    if not entries or num_slots == 0:
        state.active_slot_views[block_idx] = ([], [])
        return
    slot = block_idx % num_slots
    copy_stream = _ensure_copy_stream(state)
    free_ev = state.active_slot_free_events[slot]
    if free_ev is not None:
        copy_stream.wait_event(free_ev)
    with torch.cuda.stream(copy_stream):
        views, extras = _materialize_entries(entries, state.active_slot_bufs[slot], state.device)
        ready_ev = torch.cuda.Event()
        ready_ev.record(copy_stream)
    state.active_slot_ready_events[slot] = ready_ev
    state.active_slot_views[block_idx] = (views, extras)
    if extras:
        state.active_block_extras.extend(extras)


def _install_tower_wrappers(state: _TowerOffloadState) -> None:
    tower = state.tower
    orig_tower_forward = tower.forward
    state.orig_tower_forward = orig_tower_forward

    if state.stream_blocks and state.blocks_module_list is not None:
        state.orig_block_forwards = []
        for idx, blk in enumerate(state.blocks_module_list):
            orig_blk_forward = blk.forward
            state.orig_block_forwards.append(orig_blk_forward)

            def _make_blk_wrapper(block_idx: int, orig_fn: Any):
                @functools.wraps(orig_fn)
                def _wrapped_blk_forward(*b_args: Any, **b_kwargs: Any) -> Any:
                    with state.lock:
                        if state.active_depth <= 0 or not state.active_slot_bufs:
                            # Block invoked directly outside `tower.forward`: load transiently.
                            if _is_cuda_graph_capturing():
                                raise RuntimeError(
                                    "Quasar dynamic ViT offload cannot execute inside CUDA graph capture."
                                )
                            entries = state.block_entries[block_idx]
                            if not entries:
                                return orig_fn(*b_args, **b_kwargs)
                            blk_bytes = _aligned_total_bytes(entries)
                            tmp_buf = (
                                torch.empty(blk_bytes, dtype=torch.uint8, device=state.device)
                                if blk_bytes > 0
                                else None
                            )
                            views: list[torch.Tensor] = []
                            extras: list[torch.Tensor] = []
                            try:
                                views, extras = _materialize_entries(entries, tmp_buf, state.device)
                                for entry, view in zip(entries, views):
                                    _bind_entry(entry, view)
                                return orig_fn(*b_args, **b_kwargs)
                            finally:
                                try:
                                    torch.cuda.current_stream(state.device).synchronize()
                                except Exception:
                                    pass
                                _restore_entries(entries)
                                views.clear()
                                _free_cuda_tensors([tmp_buf, *extras])
                                del tmp_buf, views, extras

                        compute_stream = (
                            state.active_compute_stream
                            or torch.cuda.current_stream(state.device)
                        )
                        num_slots = len(state.active_slot_bufs)
                        slot = block_idx % num_slots
                        entries = state.block_entries[block_idx]

                        if block_idx not in state.active_slot_views:
                            _preload_block(state, block_idx)

                        ready_ev = state.active_slot_ready_events[slot]
                        if ready_ev is not None:
                            compute_stream.wait_event(ready_ev)

                        views, _extras = state.active_slot_views.get(block_idx, ([], []))
                        for entry, view in zip(entries, views):
                            _bind_entry(entry, view)

                        # Double-buffer: kick off async H2D for next block into the OTHER slot
                        # while `compute_stream` runs `blocks[block_idx]`.
                        next_idx = block_idx + 1
                        if next_idx < len(state.block_entries) and num_slots >= 2:
                            _preload_block(state, next_idx)

                        state.blocks_streamed_this_call += 1
                        try:
                            return orig_fn(*b_args, **b_kwargs)
                        finally:
                            done_ev = torch.cuda.Event()
                            done_ev.record(compute_stream)
                            state.active_slot_free_events[slot] = done_ev
                            _restore_entries(entries)
                            state.active_slot_views.pop(block_idx, None)

                return _wrapped_blk_forward

            blk.forward = _make_blk_wrapper(idx, orig_blk_forward)

    @functools.wraps(orig_tower_forward)
    def _wrapped_tower_forward(*args: Any, **kwargs: Any) -> Any:
        if _is_cuda_graph_capturing():
            raise RuntimeError(
                "Quasar dynamic ViT offload cannot execute inside CUDA graph capture."
            )
        with state.lock:
            if state.active_depth > 0:
                return orig_tower_forward(*args, **kwargs)

            state.active_depth = 1
            state.blocks_streamed_this_call = 0
            t0 = time.perf_counter()
            forward_ok = False
            used_streaming = False
            compute_stream = torch.cuda.current_stream(state.device)
            copy_stream = _ensure_copy_stream(state)
            state.active_compute_stream = compute_stream

            shell_buf: Optional[torch.Tensor] = None
            shell_views: list[torch.Tensor] = []
            shell_extras: list[torch.Tensor] = []
            bulk_buf: Optional[torch.Tensor] = None
            bulk_views: list[torch.Tensor] = []
            bulk_extras: list[torch.Tensor] = []

            try:
                if state.stream_blocks and state.block_entries:
                    used_streaming = True
                    num_slots = min(2, len(state.block_entries))
                    if state.shell_aligned_bytes > 0:
                        shell_buf = torch.empty(
                            state.shell_aligned_bytes,
                            dtype=torch.uint8,
                            device=state.device,
                        )
                    if state.max_block_aligned_bytes > 0:
                        state.active_slot_bufs = [
                            torch.empty(
                                state.max_block_aligned_bytes,
                                dtype=torch.uint8,
                                device=state.device,
                            )
                            for _ in range(num_slots)
                        ]
                    else:
                        state.active_slot_bufs = []
                    state.active_slot_ready_events = [None] * num_slots
                    state.active_slot_free_events = [None] * num_slots
                    state.active_slot_views = {}
                    state.active_block_extras = []

                    if state.shell_entries:
                        with torch.cuda.stream(copy_stream):
                            shell_views, shell_extras = _materialize_entries(
                                state.shell_entries, shell_buf, state.device
                            )
                            shell_ready = torch.cuda.Event()
                            shell_ready.record(copy_stream)
                        compute_stream.wait_event(shell_ready)
                        for entry, view in zip(state.shell_entries, shell_views):
                            _bind_entry(entry, view)

                    # Preload block 0 asynchronously while patch_embed / pos_embed run.
                    if state.active_slot_bufs:
                        _preload_block(state, 0)

                    out = orig_tower_forward(*args, **kwargs)
                    forward_ok = True
                    return out

                # Bulk mode fallback: async pinned H2D of the whole tower.
                if state.total_aligned_bytes > 0:
                    bulk_buf = torch.empty(
                        state.total_aligned_bytes,
                        dtype=torch.uint8,
                        device=state.device,
                    )
                with torch.cuda.stream(copy_stream):
                    bulk_views, bulk_extras = _materialize_entries(
                        state.entries, bulk_buf, state.device
                    )
                    bulk_ready = torch.cuda.Event()
                    bulk_ready.record(copy_stream)
                compute_stream.wait_event(bulk_ready)
                for entry, view in zip(state.entries, bulk_views):
                    _bind_entry(entry, view)
                out = orig_tower_forward(*args, **kwargs)
                forward_ok = True
                return out
            finally:
                try:
                    compute_stream.synchronize()
                except Exception:
                    pass
                try:
                    copy_stream.synchronize()
                except Exception:
                    pass
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                blocks_streamed = state.blocks_streamed_this_call
                slot_bufs = state.active_slot_bufs
                blk_extras = state.active_block_extras
                if used_streaming:
                    peak_bytes = (
                        (shell_buf.numel() if shell_buf is not None else 0)
                        + sum(b.numel() for b in slot_bufs)
                        + sum(t.numel() * t.element_size() for t in shell_extras)
                        + sum(t.numel() * t.element_size() for t in blk_extras)
                    )
                else:
                    peak_bytes = (
                        (bulk_buf.numel() if bulk_buf is not None else 0)
                        + sum(t.numel() * t.element_size() for t in bulk_extras)
                    )

                _restore_entries(state.entries)
                state.active_slot_bufs = []
                state.active_slot_ready_events = []
                state.active_slot_free_events = []
                state.active_slot_views.clear()
                state.active_block_extras = []
                state.active_compute_stream = None
                state.blocks_streamed_this_call = 0
                state.active_depth = 0

                shell_views.clear()
                bulk_views.clear()
                _free_cuda_tensors([shell_buf, *shell_extras, bulk_buf, *bulk_extras, *slot_bufs, *blk_extras])
                del shell_buf, shell_views, shell_extras, bulk_buf, bulk_views, bulk_extras, slot_bufs, blk_extras

                clear_fn = getattr(tower, "clear_geometry_cache", None)
                if callable(clear_fn):
                    try:
                        clear_fn()
                    except Exception:
                        pass
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

                if forward_ok:
                    state.forward_calls += 1
                    call_idx = state.forward_calls
                    peak_mib = peak_bytes / (1024**2)
                    if call_idx == 1:
                        logger.info(
                            "Quasar dynamic ViT forward: %d blocks streamed in %.1f ms (peak ~%.1f MiB, idle=0 B)",
                            blocks_streamed,
                            elapsed_ms,
                            peak_mib,
                        )
                    else:
                        logger.debug(
                            "Quasar dynamic ViT forward #%d: %d blocks streamed in %.1f ms (peak ~%.1f MiB, idle=0 B)",
                            call_idx,
                            blocks_streamed,
                            elapsed_ms,
                            peak_mib,
                        )

    tower.forward = _wrapped_tower_forward


def _offload_single_tower(tower: nn.Module, *, stream_blocks: bool) -> dict[str, Any]:
    existing: Optional[_TowerOffloadState] = getattr(tower, "_quasar_vit_offload_state", None)
    if existing is not None:
        return {
            "offloaded": True,
            "already_offloaded": True,
            "bytes_offloaded": existing.bytes_offloaded,
            "num_tensors": len(existing.entries),
            "pinned_tensors": existing.pinned_count,
            "stream_blocks": existing.stream_blocks,
            "num_blocks": len(existing.block_entries),
            "peak_budget_bytes": (
                existing.shell_aligned_bytes + min(2, len(existing.block_entries)) * existing.max_block_aligned_bytes
                if existing.stream_blocks and existing.block_entries
                else existing.total_aligned_bytes
            ),
        }

    blocks_list = _find_streamable_blocks(tower) if stream_blocks else None
    block_mod_to_idx: dict[int, int] = {}
    if blocks_list is not None:
        for b_idx, blk in enumerate(blocks_list):
            for sub in blk.modules():
                block_mod_to_idx[id(sub)] = b_idx

    # Pass 1: copy ALL CUDA parameters & non-scalar buffers to pinned host CPU
    # BEFORE freeing any CUDA storage (safe even if two tensors share storage).
    entries: list[_OffloadedEntry] = []
    old_cuda_tensors: list[torch.Tensor] = []
    pinned_count = 0
    primary_device: Optional[torch.device] = None

    for mod in tower.modules():
        b_idx = block_mod_to_idx.get(id(mod), -1)

        for p_name, param in list(mod._parameters.items()):
            if param is None:
                continue
            data = param.data
            if not isinstance(data, torch.Tensor) or not data.is_cuda or data.numel() == 0:
                continue
            if primary_device is None:
                primary_device = data.device
            cpu_t, is_pinned = _copy_to_pinned_cpu(data)
            if is_pinned:
                pinned_count += 1
            sentinel = torch.empty((0,), dtype=data.dtype, device=data.device)
            entries.append(
                _OffloadedEntry(
                    module=mod,
                    attr_name=p_name,
                    is_param=True,
                    cpu_tensor=cpu_t,
                    device=data.device,
                    dtype=data.dtype,
                    shape=tuple(data.shape),
                    nbytes=int(data.numel()) * int(data.element_size()),
                    sentinel=sentinel,
                    block_idx=b_idx,
                )
            )
            old_cuda_tensors.append(data)

        for b_name, buf in list(mod._buffers.items()):
            if buf is None:
                continue
            # Keep 0-element and scalar buffers (<=1 element) resident on GPU.
            if not isinstance(buf, torch.Tensor) or not buf.is_cuda or buf.numel() <= 1:
                continue
            if primary_device is None:
                primary_device = buf.device
            cpu_t, is_pinned = _copy_to_pinned_cpu(buf)
            if is_pinned:
                pinned_count += 1
            sentinel = torch.empty((0,), dtype=buf.dtype, device=buf.device)
            entries.append(
                _OffloadedEntry(
                    module=mod,
                    attr_name=b_name,
                    is_param=False,
                    cpu_tensor=cpu_t,
                    device=buf.device,
                    dtype=buf.dtype,
                    shape=tuple(buf.shape),
                    nbytes=int(buf.numel()) * int(buf.element_size()),
                    sentinel=sentinel,
                    block_idx=b_idx,
                )
            )
            old_cuda_tensors.append(buf)

    if not entries or primary_device is None:
        return {
            "offloaded": False,
            "already_offloaded": False,
            "reason": "no_cuda_tensors",
            "bytes_offloaded": 0,
            "num_tensors": 0,
            "pinned_tensors": 0,
            "stream_blocks": False,
            "num_blocks": 0,
            "peak_budget_bytes": 0,
        }

    # Ensure all D2H copies finished before releasing original CUDA storages.
    try:
        torch.cuda.synchronize(primary_device)
    except Exception:
        pass

    # Pass 2: replace parameters/buffers with 0-byte CUDA sentinels and free storage.
    _restore_entries(entries)
    _disable_tower_cuda_graphs(tower)
    _free_cuda_tensors(old_cuda_tensors)
    del old_cuda_tensors
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass

    shell_entries: list[_OffloadedEntry] = []
    block_entries: list[list[_OffloadedEntry]] = (
        [[] for _ in range(len(blocks_list))] if blocks_list is not None else []
    )
    for entry in entries:
        if blocks_list is not None and 0 <= entry.block_idx < len(block_entries):
            block_entries[entry.block_idx].append(entry)
        else:
            shell_entries.append(entry)

    use_streaming = bool(
        stream_blocks
        and blocks_list is not None
        and any(len(be) > 0 for be in block_entries)
    )
    shell_aligned = _aligned_total_bytes(shell_entries) if use_streaming else 0
    max_blk_aligned = (
        max((_aligned_total_bytes(be) for be in block_entries), default=0)
        if use_streaming
        else 0
    )
    total_aligned = _aligned_total_bytes(entries)
    bytes_offloaded = sum(e.nbytes for e in entries)

    state = _TowerOffloadState(
        tower=tower,
        device=primary_device,
        entries=entries,
        shell_entries=shell_entries if use_streaming else entries,
        block_entries=block_entries if use_streaming else [],
        blocks_module_list=blocks_list if use_streaming else None,
        stream_blocks=use_streaming,
        bytes_offloaded=bytes_offloaded,
        pinned_count=pinned_count,
        shell_aligned_bytes=shell_aligned,
        max_block_aligned_bytes=max_blk_aligned,
        total_aligned_bytes=total_aligned,
    )
    _install_tower_wrappers(state)
    tower._quasar_vit_offload_state = state

    peak_budget = (
        shell_aligned + min(2, len(block_entries)) * max_blk_aligned
        if use_streaming
        else total_aligned
    )
    return {
        "offloaded": True,
        "already_offloaded": False,
        "bytes_offloaded": bytes_offloaded,
        "num_tensors": len(entries),
        "pinned_tensors": pinned_count,
        "stream_blocks": use_streaming,
        "num_blocks": len(block_entries) if use_streaming else 0,
        "peak_budget_bytes": peak_budget,
    }


def offload_vision_tower_to_pinned_cpu(
    model: nn.Module,
    *,
    force: bool = False,
    stream_blocks: Optional[bool] = None,
) -> dict[str, Any]:
    """Offload ``model``'s vision tower(s) to pinned host RAM for 0 B idle VRAM.

    Idempotent and CUDA-graph safe (never runs during CUDA graph capture). When
    ``force=False`` (default), returns a no-op summary unless
    ``QUASAR_VIT_DYNAMIC_OFFLOAD=1``.
    """
    enabled = force or vit_dynamic_offload_enabled()
    if not enabled:
        return {
            "enabled": False,
            "offloaded": False,
            "bytes_offloaded": 0,
            "towers": {},
        }
    if _is_cuda_graph_capturing():
        logger.warning(
            "Quasar ViT offload skipped: cannot offload vision tower inside CUDA graph capture."
        )
        return {
            "enabled": True,
            "offloaded": False,
            "reason": "cuda_graph_capturing",
            "bytes_offloaded": 0,
            "towers": {},
        }

    towers = _discover_vision_towers(model)
    if not towers:
        return {
            "enabled": True,
            "offloaded": False,
            "reason": "no_vision_tower",
            "bytes_offloaded": 0,
            "towers": {},
        }

    use_stream = vit_stream_blocks_enabled() if stream_blocks is None else bool(stream_blocks)
    tower_reports: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    any_offloaded = False

    for attr_name, tower in towers:
        rep = _offload_single_tower(tower, stream_blocks=use_stream)
        tower_reports[attr_name] = rep
        if rep.get("offloaded"):
            any_offloaded = True
            total_bytes += int(rep.get("bytes_offloaded", 0))
            if not rep.get("already_offloaded"):
                mode = (
                    f"block-stream ({rep['num_blocks']} blocks, 2-slot peak ~{rep['peak_budget_bytes'] / (1024**2):.1f} MiB)"
                    if rep.get("stream_blocks")
                    else f"bulk (peak ~{rep['peak_budget_bytes'] / (1024**2):.1f} MiB)"
                )
                logger.info(
                    "Quasar dynamic ViT offload active on %s: %.1f MiB -> pinned CPU "
                    "(%d/%d pinned tensors, 0 B idle GPU VRAM, mode=%s)",
                    attr_name,
                    rep["bytes_offloaded"] / (1024**2),
                    rep["pinned_tensors"],
                    rep["num_tensors"],
                    mode,
                )

    return {
        "enabled": True,
        "offloaded": any_offloaded,
        "bytes_offloaded": total_bytes,
        "towers": tower_reports,
    }
