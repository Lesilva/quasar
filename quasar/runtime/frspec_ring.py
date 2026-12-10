"""Dynamic Context-Union FR-Spec Draft Vocabulary Ring (`96K + 1,024` GPU Ring).

Eliminates static 96K token-map chain breaks on unseen domain/code/JSON tokens
(e.g., `' TTL'`, `'expires'`, `'rack'`, `'_bw'`) while keeping the DFlash2 draft
head at a fixed CUDA-graph-safe static shape (`N_base + N_dyn`, e.g. `99,328` rows,
exact multiple of 128) and zero GPU-to-CPU synchronization:

  - At startup (`set_hot_vocab`), appends `N_dyn` (default 1024, via
    `QUASAR_FRSPEC_DYN_SLOTS`, 0 to disable) unique valid non-hot filler token IDs
    to the base hot vocabulary so `top_k` never sees duplicate candidate IDs.
  - Uses a scan-resistant 2-bit Second-Chance Clock (`CLOCK-2`) replacement policy:
    active decode output tokens pin `ref=3` so concurrent 2048-token prefill scans
    (which insert at `ref=1`) cannot thrash hot generation tokens out of the ring.
  - Any unseen token IDs are scattered into the fixed `N_dyn`-slot tail ring of
    `hot_token_ids` and `hot_head_weight` (+ `_sm120_rowwise_scale` if FP8)
    in-place via async GPU `index_copy_` from preallocated pinned staging buffers,
    preserving CUDA graph addresses with `< 3 us` steady-state decode overhead.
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
    """In-place scan-resistant CLOCK-2 tail ring extending a static FR-Spec vocab."""

    def __init__(
        self,
        *,
        base_ids: torch.Tensor,
        full_weight: torch.Tensor,
        vocab_size: int,
        dyn_slots: int | None = None,
        split_base_weight: bool = False,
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

        # CLOCK-2 metadata: tid -> ring slot index; filler slots start with ref=0
        # so real prompt/decode tokens claim them immediately on the first pass.
        self.tid_to_slot: dict[int, int] = {tid: pos for pos, tid in enumerate(self.dyn_ring)}
        self.ref_bits: bytearray = bytearray(self.dyn_slots)
        self.hand: int = 0
        self.total_updates: int = 0

        dev = full_weight.device
        all_ids = torch.tensor(base_list + self.dyn_ring, dtype=torch.long, device=dev)
        self.hot_token_ids = all_ids
        self.split_base_weight = bool(split_base_weight)
        self.hot_head_weight: torch.Tensor | None = None
        self.dyn_head_weight: torch.Tensor | None = None
        if self.split_base_weight:
            # Base rows are owned by an external quantized head (e.g. NVFP4 Marlin),
            # so allocate only the tiny [dyn_slots, K] dynamic tail buffer.
            if self.dyn_slots > 0:
                dyn_ids = all_ids[self.base_len :]
                if hasattr(full_weight, "_sm120_rowwise_scale"):
                    from quasar.kernels.sm120_online_fp8 import select_rowwise_weight_rows

                    self.dyn_head_weight = select_rowwise_weight_rows(full_weight, dyn_ids)
                else:
                    self.dyn_head_weight = full_weight[dyn_ids].contiguous()
        else:
            if hasattr(full_weight, "_sm120_rowwise_scale"):
                from quasar.kernels.sm120_online_fp8 import select_rowwise_weight_rows

                self.hot_head_weight = select_rowwise_weight_rows(full_weight, all_ids)
            else:
                self.hot_head_weight = full_weight[all_ids].contiguous()

        # Preallocated CPU staging buffers (pinned when targeting CUDA) avoid
        # per-update pageable allocations on the decode critical path.
        self._slot_cpu: torch.Tensor | None = None
        self._id_cpu: torch.Tensor | None = None
        if self.dyn_slots > 0:
            pin = dev.type == "cuda"
            try:
                self._slot_cpu = torch.empty(self.dyn_slots, dtype=torch.long, pin_memory=pin)
                self._id_cpu = torch.empty(self.dyn_slots, dtype=torch.long, pin_memory=pin)
            except Exception:
                self._slot_cpu = torch.empty(self.dyn_slots, dtype=torch.long)
                self._id_cpu = torch.empty(self.dyn_slots, dtype=torch.long)
            logger.info(
                "Quasar: Dynamic Context-Union FR-Spec CLOCK-2 ring enabled "
                "(%d base + %d dynamic = %d static draft head rows)",
                self.base_len,
                self.dyn_slots,
                self.total_rows,
            )

    @property
    def dyn_set(self) -> set[int]:
        return set(self.tid_to_slot.keys())

    @property
    def cursor(self) -> int:
        return self.hand

    @property
    def total_rows(self) -> int:
        return self.base_len + self.dyn_slots

    def update_from_token_lists(
        self,
        token_lists: Iterable[Sequence[int]],
        *,
        full_weight: torch.Tensor,
        is_decode: bool = False,
    ) -> int:
        """Scatter unseen valid token IDs into the CLOCK-2 dynamic tail ring in-place."""
        n_dyn = self.dyn_slots
        if n_dyn <= 0:
            return 0
        new_ids: list[int] = []
        seen_new: set[int] = set()
        base_set = self.base_set
        tid_to_slot = self.tid_to_slot
        ref_bits = self.ref_bits
        vocab_size = self.vocab_size

        for seq in token_lists:
            for tid in seq:
                if tid in base_set:
                    continue
                pos = tid_to_slot.get(tid)
                if pos is not None:
                    # Refresh hit weight: decode tokens pin at max (3), prefill hits bump +1.
                    if is_decode:
                        ref_bits[pos] = 3
                    elif ref_bits[pos] < 3:
                        ref_bits[pos] += 1
                    continue
                if 0 <= tid < vocab_size and tid not in seen_new:
                    seen_new.add(tid)
                    new_ids.append(tid)
                    if len(new_ids) >= n_dyn:
                        break
            if len(new_ids) >= n_dyn:
                break

        if not new_ids:
            return 0

        hand = self.hand
        dyn_ring = self.dyn_ring
        base_len = self.base_len
        init_ref = 3 if is_decode else 1
        slots: list[int] = []
        for tid in new_ids:
            while ref_bits[hand] > 0:
                ref_bits[hand] -= 1
                hand = (hand + 1) % n_dyn
            pos = hand
            hand = (hand + 1) % n_dyn
            old_tid = dyn_ring[pos]
            tid_to_slot.pop(old_tid, None)
            dyn_ring[pos] = tid
            tid_to_slot[tid] = pos
            ref_bits[pos] = init_ref
            slots.append(base_len + pos)
        self.hand = hand

        k = len(new_ids)
        dev = self.hot_token_ids.device
        with torch.no_grad():
            if self._slot_cpu is not None and self._id_cpu is not None and k <= n_dyn:
                slot_host = self._slot_cpu[:k]
                id_host = self._id_cpu[:k]
                slot_host.copy_(torch.tensor(slots, dtype=torch.long))
                id_host.copy_(torch.tensor(new_ids, dtype=torch.long))
                slot_t = slot_host.to(dev, non_blocking=True)
                id_t = id_host.to(dev, non_blocking=True)
            else:
                slot_t = torch.tensor(slots, dtype=torch.long, device=dev)
                id_t = torch.tensor(new_ids, dtype=torch.long, device=dev)
            self.hot_token_ids.index_copy_(0, slot_t, id_t)
            target_weight = (
                self.dyn_head_weight if self.split_base_weight else self.hot_head_weight
            )
            if target_weight is not None:
                weight_slot_t = slot_t - base_len if self.split_base_weight else slot_t
                if (
                    target_weight.element_size() == 1
                    and target_weight.dtype != torch.uint8
                ):
                    target_weight.view(torch.uint8).index_copy_(
                        0,
                        weight_slot_t,
                        full_weight.view(torch.uint8).index_select(0, id_t),
                    )
                else:
                    target_weight.index_copy_(
                        0, weight_slot_t, full_weight.index_select(0, id_t)
                    )
                full_scale = getattr(full_weight, "_sm120_rowwise_scale", None)
                hot_scale = getattr(target_weight, "_sm120_rowwise_scale", None)
                if full_scale is not None and hot_scale is not None:
                    hot_scale.index_copy_(
                        0, weight_slot_t, full_scale.index_select(0, id_t)
                    )

        self.total_updates += k
        return k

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
        prefill_seqs: list[Sequence[int]] = []
        decode_seqs: list[Sequence[int]] = []
        half = max_prompt_scan // 2
        for req in reqs:
            if is_extend:
                inp = getattr(req, "origin_input_ids", None)
                if inp:
                    if len(inp) > max_prompt_scan:
                        prefill_seqs.append(inp[:half])
                        prefill_seqs.append(inp[-half:])
                    else:
                        prefill_seqs.append(inp)
            out = getattr(req, "output_ids", None)
            if out:
                decode_seqs.append(out[-max_output_scan:] if len(out) > max_output_scan else out)
        updated = 0
        if prefill_seqs:
            updated += self.update_from_token_lists(
                prefill_seqs, full_weight=full_weight, is_decode=False
            )
        if decode_seqs:
            updated += self.update_from_token_lists(
                decode_seqs, full_weight=full_weight, is_decode=True
            )
        return updated
