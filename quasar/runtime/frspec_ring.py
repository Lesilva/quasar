"""Dynamic Context-Union FR-Spec Draft Vocabulary Ring (`96K + 1,024` GPU Ring).

Eliminates static 96K token-map chain breaks on unseen domain/code/JSON tokens
(e.g., `' TTL'`, `'expires'`, `'rack'`, `'_bw'`) while keeping the DFlash2 draft
head at a fixed CUDA-graph-safe static shape (`N_base + N_dyn`, e.g. `99,328` rows,
exact multiple of 128) and zero GPU-to-CPU synchronization:

  - At startup (`set_hot_vocab`), appends `N_dyn` (default 1024, via
    `QUASAR_FRSPEC_DYN_SLOTS`, 0 to disable) unique valid non-hot filler token IDs
    to the base hot vocabulary so `top_k` never sees duplicate candidate IDs.
  - On every prefill (`is_extend=True`), scans each request's CPU `origin_input_ids`
    tail (`-2048:`) in ~50 us against Python sets; on decode steps, scans only
    `output_ids[-8:]` in ~2 us.
  - Any unseen token IDs are scattered into the fixed `N_dyn`-slot FIFO tail ring
    of `hot_token_ids` and `hot_head_weight` (+ `_sm120_rowwise_scale` if FP8)
    in-place via async GPU `index_copy_`, preserving CUDA graph addresses.
"""
from __future__ import annotations

import logging
import os
from typing import Iterable, Sequence

import torch

logger = logging.getLogger(__name__)


def resolve_dyn_slots(*, base_len: int, vocab_size: int) -> int:
    raw = os.environ.get("QUASAR_FRSPEC_DYN_SLOTS", "1024").strip()
    try:
        req = int(raw) if raw else 0
    except ValueError:
        req = 1024
    if req <= 0:
        return 0
    avail = max(0, int(vocab_size) - int(base_len))
    slots = min(req, avail)
    # Keep total rows aligned to 128 for SM120 wide_gemm / w8a16_gemv tiles.
    slots = (slots // 128) * 128
    return max(0, slots)


class DynamicFRSpecRing:
    """In-place FIFO tail ring extending a static FR-Spec hot vocabulary."""

    def __init__(
        self,
        *,
        base_ids: torch.Tensor,
        full_weight: torch.Tensor,
        vocab_size: int,
        dyn_slots: int | None = None,
    ) -> None:
        base_list = [int(x) for x in base_ids.detach().to("cpu").tolist()]
        self.vocab_size = int(vocab_size)
        self.base_len = len(base_list)
        self.base_set: set[int] = set(base_list)

        n_dyn = (
            resolve_dyn_slots(base_len=self.base_len, vocab_size=self.vocab_size)
            if dyn_slots is None
            else min(max(0, int(dyn_slots)), max(0, self.vocab_size - self.base_len))
        )
        self.dyn_slots = n_dyn
        self.dyn_ring: list[int] = []
        if n_dyn > 0:
            # Pick n_dyn unique valid non-hot filler token IDs (guaranteed disjoint from base).
            for tid in range(self.vocab_size - 1, -1, -1):
                if tid not in self.base_set:
                    self.dyn_ring.append(tid)
                    if len(self.dyn_ring) == n_dyn:
                        break
            self.dyn_slots = len(self.dyn_ring)
        self.dyn_set: set[int] = set(self.dyn_ring)
        self.cursor: int = 0
        self.total_updates: int = 0

        dev = full_weight.device
        all_ids = torch.tensor(base_list + self.dyn_ring, dtype=torch.long, device=dev)
        self.hot_token_ids = all_ids
        if hasattr(full_weight, "_sm120_rowwise_scale"):
            from quasar.kernels.sm120_online_fp8 import select_rowwise_weight_rows

            self.hot_head_weight = select_rowwise_weight_rows(full_weight, all_ids)
        else:
            self.hot_head_weight = full_weight[all_ids].contiguous()
        if self.dyn_slots > 0:
            logger.info(
                "Quasar: Dynamic Context-Union FR-Spec ring enabled "
                "(%d base + %d dynamic = %d static draft head rows)",
                self.base_len,
                self.dyn_slots,
                self.total_rows,
            )

    @property
    def total_rows(self) -> int:
        return self.base_len + self.dyn_slots

    def update_from_token_lists(
        self,
        token_lists: Iterable[Sequence[int]],
        *,
        full_weight: torch.Tensor,
    ) -> int:
        """Scatter any unseen valid token IDs into the dynamic tail ring in-place."""
        if self.dyn_slots <= 0:
            return 0
        new_ids: list[int] = []
        seen_new: set[int] = set()
        base_set = self.base_set
        dyn_set = self.dyn_set
        vocab_size = self.vocab_size
        cap = self.dyn_slots

        for seq in token_lists:
            for raw_tid in seq:
                tid = int(raw_tid)
                if 0 <= tid < vocab_size and tid not in base_set and tid not in dyn_set and tid not in seen_new:
                    seen_new.add(tid)
                    new_ids.append(tid)
                    if len(new_ids) >= cap:
                        break
            if len(new_ids) >= cap:
                break

        if not new_ids:
            return 0

        slots: list[int] = []
        for tid in new_ids:
            pos = self.cursor
            old_tid = self.dyn_ring[pos]
            dyn_set.discard(old_tid)
            self.dyn_ring[pos] = tid
            dyn_set.add(tid)
            slots.append(self.base_len + pos)
            self.cursor = (pos + 1) % self.dyn_slots

        dev = self.hot_token_ids.device
        with torch.no_grad():
            slot_t = torch.tensor(slots, dtype=torch.long, device=dev)
            id_t = torch.tensor(new_ids, dtype=torch.long, device=dev)
            self.hot_token_ids.index_copy_(0, slot_t, id_t)
            if self.hot_head_weight.element_size() == 1 and self.hot_head_weight.dtype != torch.uint8:
                self.hot_head_weight.view(torch.uint8).index_copy_(
                    0, slot_t, full_weight.view(torch.uint8).index_select(0, id_t)
                )
            else:
                self.hot_head_weight.index_copy_(0, slot_t, full_weight.index_select(0, id_t))
            full_scale = getattr(full_weight, "_sm120_rowwise_scale", None)
            hot_scale = getattr(self.hot_head_weight, "_sm120_rowwise_scale", None)
            if full_scale is not None and hot_scale is not None:
                hot_scale.index_copy_(0, slot_t, full_scale.index_select(0, id_t))

        self.total_updates += len(new_ids)
        return len(new_ids)

    def update_from_reqs(
        self,
        reqs: Sequence[object],
        *,
        full_weight: torch.Tensor,
        is_extend: bool,
        max_prompt_scan: int = 2048,
        max_output_scan: int = 8,
    ) -> int:
        if self.dyn_slots <= 0 or not reqs:
            return 0
        seqs: list[Sequence[int]] = []
        half = max_prompt_scan // 2
        for req in reqs:
            if is_extend:
                inp = getattr(req, "origin_input_ids", None)
                if inp:
                    if len(inp) > max_prompt_scan:
                        seqs.append(inp[:half])
                        seqs.append(inp[-half:])
                    else:
                        seqs.append(inp)
            out = getattr(req, "output_ids", None)
            if out:
                seqs.append(out[-max_output_scan:] if len(out) > max_output_scan else out)
        if not seqs:
            return 0
        return self.update_from_token_lists(seqs, full_weight=full_weight)
