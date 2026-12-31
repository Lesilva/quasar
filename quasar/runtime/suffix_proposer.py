# SPDX-License-Identifier: Apache-2.0
"""Quasar Lossless Unanimous 3-Gram Suffix Proposer (Solo DIV / Basalt-Style C1 Augmentation).

Zero-GPU-cost, 100% lossless CPU suffix matcher for single-stream (`bs=1`) code,
JSON, and agentic tool-call decoding.

How it works:
  - Maintains a bounded per-request token ring buffer + O(1) dict index mapping every
    3-gram `(t[i-3], t[i-2], t[i-1])` to the recent positions where it occurred.
  - At draft time, looks up the current 3-gram suffix `(t[-3], t[-2], t[-1])` (and
    prefers longer exact suffix matches up to `max_n=16` when available).
  - In **unanimous mode** (default, inspired by Basalt `#4057`), emits draft tokens
    ONLY when all occurrences of the longest matched suffix agree on the exact next
    continuation token (guaranteeing ultra-high acceptance on repetitive code/JSON
    spans without polluting speculative verify trees on ambiguous natural text).
  - When **recency fallback** is enabled (opt-in ``QUASAR_SUFFIX_PROPOSER_RECENCY=1``, default ``"0"``)
    and a longest match has ``best_len >= 5`` whose unanimous continuation stops short
    of ``max_draft``, extends from the most recent longest-matched occurrence
    (``best_cands[-1]``) rather than returning empty, boosting hit rate on repeated
    JSON/code structures while remaining 100% lossless under target verification.
  - Because proposals are still verified by the target model's exact verify pass,
    generation remains **100% mathematically lossless** (`0.000000` KLD).

Environment controls:
  - ``QUASAR_SUFFIX_PROPOSER`` (default ``"auto"``; set ``"0"`` to disable).
  - ``QUASAR_SUFFIX_MIN_N`` (default ``"3"``): minimum suffix n-gram order.
  - ``QUASAR_SUFFIX_MAX_DRAFT`` (default ``"16"``): max draft tokens per proposal.
  - ``QUASAR_SUFFIX_MIN_DRAFT`` (default ``"0"`` = full draft width): minimum unanimous match length to skip neural draft.
  - ``QUASAR_SUFFIX_UNANIMOUS`` (default ``"1"``): require unanimous next-token match.
  - ``QUASAR_SUFFIX_PROPOSER_RECENCY`` (default ``"0"``): opt-in recency-weighted longest-match fallback when ``best_len >= 5``.
"""

from __future__ import annotations

import os
from collections import OrderedDict, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def suffix_proposer_enabled() -> bool:
    return _env_flag("QUASAR_SUFFIX_PROPOSER", "auto")


def suffix_proposer_recency_enabled() -> bool:
    return _env_flag("QUASAR_SUFFIX_PROPOSER_RECENCY", "0")


class _RequestSuffixState:
    """Bounded O(1)-indexed 3-gram suffix ring buffer for one active request."""

    __slots__ = (
        "tokens",
        "index",
        "max_history",
        "max_postings",
        "min_n",
        "max_n",
        "unanimous_only",
        "recency_fallback",
        "recency_min_n",
        "_base_offset",
        "prompt_seen",
        "output_seen",
    )

    def __init__(
        self,
        *,
        max_history: int = 32768,
        max_postings: int = 16,
        min_n: int = 3,
        max_n: int = 16,
        unanimous_only: bool = True,
        recency_fallback: bool = True,
        recency_min_n: int = 5,
    ) -> None:
        self.tokens: List[int] = []
        self.index: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
        self.max_history = max(64, int(max_history))
        self.max_postings = max(2, int(max_postings))
        self.min_n = max(3, int(min_n))
        self.max_n = max(self.min_n, int(max_n))
        self.unanimous_only = bool(unanimous_only)
        self.recency_fallback = bool(recency_fallback)
        self.recency_min_n = max(self.min_n, int(recency_min_n))
        self._base_offset = 0
        self.prompt_seen = 0
        self.output_seen = 0

    def reset(self) -> None:
        self.tokens.clear()
        self.index.clear()
        self._base_offset = 0
        self.prompt_seen = 0
        self.output_seen = 0

    def sync_tokens(
        self,
        prompt_tokens: Sequence[int],
        output_tokens: Sequence[int],
    ) -> None:
        """Incrementally ingest unseen prompt and output tokens in O(delta) time."""
        p_len = len(prompt_tokens)
        o_len = len(output_tokens)
        if p_len < self.prompt_seen or o_len < self.output_seen:
            self.reset()
        if self.prompt_seen == 0 and p_len > 0:
            # Cap initial prompt ingest to the recent max_history window so
            # 100K-1M prompts never stall CPU prefill latency.
            if p_len > self.max_history:
                self.append_tokens(prompt_tokens[-self.max_history :])
            else:
                self.append_tokens(prompt_tokens)
            self.prompt_seen = p_len
        elif p_len > self.prompt_seen and self.output_seen == 0:
            delta_p = p_len - self.prompt_seen
            if delta_p > self.max_history:
                self.append_tokens(prompt_tokens[-self.max_history :])
            else:
                self.append_tokens(prompt_tokens[self.prompt_seen : p_len])
            self.prompt_seen = p_len
        if o_len > self.output_seen:
            delta_o = o_len - self.output_seen
            if delta_o > self.max_history:
                self.append_tokens(output_tokens[-self.max_history :])
            else:
                self.append_tokens(output_tokens[self.output_seen : o_len])
            self.output_seen = o_len

    def _compact_if_needed(self) -> None:
        if len(self.tokens) <= self.max_history:
            return
        keep = self.max_history // 2
        drop = len(self.tokens) - keep
        self.tokens = self.tokens[drop:]
        self._base_offset += drop
        new_index: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
        toks = self.tokens
        max_p = self.max_postings
        base = self._base_offset
        for pos in range(2, len(toks)):
            key = (toks[pos - 2], toks[pos - 1], toks[pos])
            lst = new_index[key]
            lst.append(base + pos)
            if len(lst) > max_p:
                del lst[0]
        self.index = new_index

    def append_tokens(self, new_tokens: Sequence[int]) -> None:
        if not new_tokens:
            return
        toks = self.tokens
        idx = self.index
        max_p = self.max_postings
        base = self._base_offset
        start_len = len(toks)
        toks.extend(int(t) for t in new_tokens)
        end_len = len(toks)
        first_pos = max(2, start_len)
        for pos in range(first_pos, end_len):
            key = (toks[pos - 2], toks[pos - 1], toks[pos])
            lst = idx[key]
            lst.append(base + pos)
            if len(lst) > max_p:
                del lst[0]
        if end_len > self.max_history:
            self._compact_if_needed()

    def propose(self, max_draft: int = 16) -> List[int]:
        """Return lossless unanimous suffix continuation tokens (up to ``max_draft``)."""
        if max_draft <= 0:
            return []
        toks = self.tokens
        n_toks = len(toks)
        if n_toks < self.min_n + 1:
            return []

        key = (toks[-3], toks[-2], toks[-1])
        postings = self.index.get(key)
        if not postings:
            return []

        base = self._base_offset
        cur_end_local = n_toks - 1
        # Gather valid historical end indices strictly before current suffix and having >=1 next token.
        candidates: List[int] = []
        for abs_pos in postings:
            local_pos = abs_pos - base
            if 2 <= local_pos < cur_end_local:
                candidates.append(local_pos)
        if not candidates:
            return []

        # Refine to the longest matching suffix up to max_n (reduces false matches cleanly).
        best_len = 3
        best_cands = candidates
        max_check = min(self.max_n, n_toks - 1)
        for depth in range(4, max_check + 1):
            target_tok = toks[-depth]
            narrowed = [
                p for p in best_cands if p - (depth - 1) >= 0 and toks[p - (depth - 1)] == target_tok
            ]
            if not narrowed:
                break
            best_len = depth
            best_cands = narrowed

        if best_len < self.min_n:
            return []

        # Unanimous continuation check across all occurrences of the longest matched suffix!
        draft: List[int] = []
        for step in range(1, max_draft + 1):
            next_tok: Optional[int] = None
            unanimous = True
            valid_any = False
            for p in best_cands:
                nxt_idx = p + step
                if nxt_idx >= cur_end_local:
                    continue
                t = toks[nxt_idx]
                if not valid_any:
                    next_tok = t
                    valid_any = True
                elif t != next_tok:
                    unanimous = False
                    break
            if not valid_any:
                break
            if self.unanimous_only and not unanimous:
                break
            assert next_tok is not None
            draft.append(next_tok)

        # Recency-weighted longest-match fallback: when unanimous continuation
        # stops short on a strong suffix match (best_len >= 5), extend from the
        # most recent longest-matched occurrence. Target verification checks
        # every proposed token against exact target logits (0.000000 KLD).
        if (
            self.unanimous_only
            and self.recency_fallback
            and len(draft) < max_draft
            and best_len >= self.recency_min_n
        ):
            recent_p = best_cands[-1]
            if recent_p + max_draft >= cur_end_local:
                for cand_p in reversed(best_cands[:-1]):
                    if cand_p + max_draft < cur_end_local:
                        recent_p = cand_p
                        break
            for step in range(len(draft) + 1, max_draft + 1):
                nxt_idx = recent_p + step
                if nxt_idx >= cur_end_local:
                    break
                draft.append(toks[nxt_idx])

        return draft


class UnanimousSuffixProposer:
    """Multi-request manager for O(1) lossless unanimous 3-gram suffix proposals."""

    def __init__(
        self,
        *,
        max_history: int = 32768,
        max_postings: int = 16,
        max_requests: int = 64,
        min_n: Optional[int] = None,
        max_n: int = 16,
        max_draft: Optional[int] = None,
        unanimous_only: Optional[bool] = None,
        recency_fallback: Optional[bool] = None,
    ) -> None:
        self.max_history = max_history
        self.max_postings = max_postings
        self.max_requests = max(4, int(max_requests))
        self.min_n = _env_int("QUASAR_SUFFIX_MIN_N", 3) if min_n is None else int(min_n)
        self.max_n = max(self.min_n, int(max_n))
        self.max_draft = (
            _env_int("QUASAR_SUFFIX_MAX_DRAFT", 16) if max_draft is None else int(max_draft)
        )
        self.unanimous_only = (
            _env_flag("QUASAR_SUFFIX_UNANIMOUS", "1")
            if unanimous_only is None
            else bool(unanimous_only)
        )
        self.recency_fallback = (
            suffix_proposer_recency_enabled()
            if recency_fallback is None
            else bool(recency_fallback)
        )
        self._states: "OrderedDict[str, _RequestSuffixState]" = OrderedDict()

    def _get_or_create(self, req_id: str) -> _RequestSuffixState:
        st = self._states.get(req_id)
        if st is None:
            while len(self._states) >= self.max_requests:
                self._states.popitem(last=False)
            st = _RequestSuffixState(
                max_history=self.max_history,
                max_postings=self.max_postings,
                min_n=self.min_n,
                max_n=self.max_n,
                unanimous_only=self.unanimous_only,
                recency_fallback=self.recency_fallback,
            )
            self._states[req_id] = st
        else:
            self._states.move_to_end(req_id)
        return st

    def observe(self, req_id: str, tokens: Sequence[int]) -> None:
        """Ingest prompt or newly verified/accepted tokens for ``req_id``."""
        if not tokens:
            return
        self._get_or_create(req_id).append_tokens(tokens)

    def sync_request(
        self,
        req_id: str,
        prompt_tokens: Sequence[int],
        output_tokens: Sequence[int] = (),
    ) -> None:
        """Idempotently observe prompt and newly accepted output tokens for ``req_id``."""
        if not prompt_tokens and not output_tokens:
            return
        self._get_or_create(req_id).sync_tokens(prompt_tokens, output_tokens)

    def propose(self, req_id: str, *, max_draft: Optional[int] = None) -> List[int]:
        """Propose up to ``max_draft`` unanimous suffix continuation tokens for ``req_id``."""
        st = self._states.get(req_id)
        if st is None:
            return []
        limit = self.max_draft if max_draft is None else int(max_draft)
        return st.propose(limit)

    def augment_draft(
        self,
        req_id: str,
        draft_tokens: Sequence[int],
        *,
        target_len: Optional[int] = None,
        prefer_suffix_if_longer: bool = False,
    ) -> List[int]:
        """Augment or override a single-stream (`bs=1`) draft proposal with unanimous suffix tokens.

        - If ``draft_tokens`` is empty (Solo DIV / no neural drafter), returns suffix tokens directly.
        - If ``prefer_suffix_if_longer`` is True and the unanimous suffix produces a full
          continuation matching the requested ``target_len``, uses the zero-cost suffix tokens.
        - Otherwise appends suffix continuation if ``len(draft_tokens) < target_len``.
        """
        lim = target_len if target_len is not None else self.max_draft
        suffix = self.propose(req_id, max_draft=lim)
        if not draft_tokens:
            return suffix[:lim]
        if prefer_suffix_if_longer and len(suffix) >= lim:
            return suffix[:lim]
        out = list(draft_tokens)
        if len(out) < lim and suffix:
            # Only splice if suffix starts with the existing draft prefix to preserve coherence.
            if len(suffix) > len(out) and suffix[: len(out)] == out:
                out.extend(suffix[len(out) : lim])
        return out[:lim]

    def evict(self, req_id: str) -> None:
        """Release suffix state when a request finishes."""
        self._states.pop(req_id, None)

    free = evict

    def evict_missing(self, active_req_ids: Iterable[str]) -> None:
        active = set(active_req_ids)
        for rid in list(self._states.keys()):
            if rid not in active:
                del self._states[rid]

    def clear(self) -> None:
        self._states.clear()


class SuffixOverlapTracker:
    """Zero-GPU-sync overlap-safe adapter wiring ``UnanimousSuffixProposer`` into
    SGLang speculative workers (DFlash2 & NEXTN/Eagle).

    Strictly limited to single-stream (``bs == 1``) greedy decoding where target
    verification checks every drafted token against exact target logits, guaranteeing
    0.000000 KLD while skipping the neural draft forward pass on unanimous suffix hits.

    Under SGLang 1-step overlap scheduling (``req.inflight_steps == 2``), avoids any
    blocking GPU->CPU sync by uploading the candidate suffix span (``needed + max_accept``)
    and indexing it on-device using the previous step's GPU ``accept_lens`` scalar.
    """

    _BUF_CAP = 64

    def __init__(self, proposer: Optional[UnanimousSuffixProposer] = None) -> None:
        self.proposer = proposer if proposer is not None else UnanimousSuffixProposer()
        self._prev_rid: Optional[str] = None
        self._prev_output_len: int = -1
        self._prev_is_prefill: bool = False
        self._prev_max_accept: int = 0
        self._prev_accept_lens: Any = None
        self._cand_cpu: Any = None
        self._cand_gpu: Any = None
        self._offsets_gpu: Any = None
        self._buf_device: Any = None
        self.hits: int = 0
        self.misses: int = 0

    def reset_prev(self) -> None:
        self._prev_rid = None
        self._prev_output_len = -1
        self._prev_is_prefill = False
        self._prev_max_accept = 0
        self._prev_accept_lens = None

    def free(self, req_id: str) -> None:
        self.proposer.free(req_id)
        if self._prev_rid == req_id:
            self.reset_prev()

    @staticmethod
    def _req_prompt_ids(req: Any) -> Optional[Sequence[int]]:
        if getattr(req, "multimodal_inputs", None):
            return None
        ids = getattr(req, "origin_input_ids_unpadded", None)
        if ids is None:
            ids = getattr(req, "origin_input_ids", None)
        return ids

    def observe_prefill(self, reqs: Sequence[Any]) -> None:
        if not suffix_proposer_enabled() or not reqs:
            self.reset_prev()
            return
        for req in reqs:
            rid = getattr(req, "rid", None)
            if rid is None:
                continue
            prompt = self._req_prompt_ids(req)
            if prompt is None:
                self.proposer.free(rid)
                continue
            out_ids = getattr(req, "output_ids", ())
            self.proposer.sync_request(rid, prompt, out_ids)
        if len(reqs) == 1:
            req0 = reqs[0]
            rid0 = getattr(req0, "rid", None)
            if rid0 is not None and self._req_prompt_ids(req0) is not None:
                self._prev_rid = rid0
                self._prev_output_len = len(getattr(req0, "output_ids", ()))
                self._prev_is_prefill = True
                self._prev_max_accept = 1
                self._prev_accept_lens = None
                return
        self.reset_prev()

    def record_decode_step(
        self,
        reqs: Sequence[Any],
        accept_lens: Any,
        verify_width: int,
    ) -> None:
        if not suffix_proposer_enabled():
            self.reset_prev()
            return
        for req in reqs:
            if callable(getattr(req, "finished", None)) and req.finished():
                rid = getattr(req, "rid", None)
                if rid is not None:
                    self.proposer.free(rid)
        if len(reqs) == 1:
            req0 = reqs[0]
            rid0 = getattr(req0, "rid", None)
            if rid0 is not None and not (
                callable(getattr(req0, "finished", None)) and req0.finished()
            ):
                self._prev_rid = rid0
                self._prev_output_len = len(getattr(req0, "output_ids", ()))
                self._prev_is_prefill = False
                self._prev_max_accept = max(1, int(verify_width))
                self._prev_accept_lens = accept_lens
                return
        self.reset_prev()

    def _ensure_buffers(self, device: Any, min_cap: int) -> None:
        import torch

        need = max(self._BUF_CAP, int(min_cap))
        if (
            self._cand_gpu is not None
            and self._buf_device == device
            and self._cand_gpu.numel() >= need
        ):
            return
        try:
            self._cand_cpu = torch.empty((need,), dtype=torch.int64, pin_memory=True)
        except Exception:
            self._cand_cpu = torch.empty((need,), dtype=torch.int64)
        self._cand_gpu = torch.empty((need,), dtype=torch.int64, device=device)
        self._offsets_gpu = torch.arange(need, dtype=torch.int64, device=device)
        self._buf_device = device

    def try_propose_cuda(
        self,
        req: Any,
        *,
        needed: int,
        vocab_size: int,
        device: Any,
        min_draft: Optional[int] = None,
    ) -> Any:
        """Attempt a zero-GPU-sync unanimous suffix proposal for one greedy request.

        Returns a ``[1, needed]`` ``torch.int64`` tensor on ``device`` when the
        unanimous suffix covers all ``needed`` slots (or ``min_draft`` if set);
        returns ``None`` to fall through to the normal neural draft forward.
        """
        if not suffix_proposer_enabled() or needed <= 0:
            return None
        rid = getattr(req, "rid", None)
        if rid is None:
            return None
        prompt = self._req_prompt_ids(req)
        if prompt is None:
            return None
        out_ids = getattr(req, "output_ids", ())
        self.proposer.sync_request(rid, prompt, out_ids)

        inflight = int(getattr(req, "inflight_steps", 1))
        need_offset_gpu = False
        const_offset = 0
        max_extra = 0
        if inflight <= 1:
            pass
        elif inflight == 2 and self._prev_rid == rid:
            if len(out_ids) > self._prev_output_len:
                # Early-emit already appended the previous step's tokens to req.output_ids.
                pass
            elif self._prev_is_prefill:
                const_offset = 1
                max_extra = 1
            elif self._prev_accept_lens is not None and self._prev_max_accept > 0:
                need_offset_gpu = True
                max_extra = self._prev_max_accept
            else:
                self.misses += 1
                return None
        else:
            self.misses += 1
            return None

        env_min = _env_int("QUASAR_SUFFIX_MIN_DRAFT", 0)
        eff_min = needed if (min_draft is None and env_min <= 0) else max(
            1, min(needed, int(min_draft if min_draft is not None else env_min))
        )
        req_total = max(needed, eff_min) + max_extra
        cand = self.proposer.propose(rid, max_draft=req_total)
        if len(cand) < req_total:
            self.misses += 1
            return None
        if vocab_size > 0 and any(t < 0 or t >= vocab_size for t in cand):
            self.misses += 1
            return None

        import torch

        self._ensure_buffers(device, len(cand))
        if not need_offset_gpu:
            picked = cand[const_offset : const_offset + needed]
            cpu_slice = self._cand_cpu[:needed]
            for i, tok in enumerate(picked):
                cpu_slice[i] = tok
            out = torch.empty((1, needed), dtype=torch.int64, device=device)
            out[0].copy_(cpu_slice, non_blocking=True)
            self.hits += 1
            return out

        n_cand = len(cand)
        cpu_slice = self._cand_cpu[:n_cand]
        for i, tok in enumerate(cand):
            cpu_slice[i] = tok
        gpu_slice = self._cand_gpu[:n_cand]
        gpu_slice.copy_(cpu_slice, non_blocking=True)
        off = (
            self._prev_accept_lens.reshape(-1)[0]
            .to(torch.int64)
            .clamp(min=0, max=n_cand - needed)
        )
        idx = off + self._offsets_gpu[:needed]
        out = gpu_slice.index_select(0, idx).view(1, needed)
        self.hits += 1
        return out


_GLOBAL_PROPOSER: Optional[UnanimousSuffixProposer] = None


def get_global_suffix_proposer() -> UnanimousSuffixProposer:
    global _GLOBAL_PROPOSER
    if _GLOBAL_PROPOSER is None:
        _GLOBAL_PROPOSER = UnanimousSuffixProposer()
    return _GLOBAL_PROPOSER


def _run_self_tests() -> None:
    """Offline unit checks for unanimous matching and recency longest-match fallback."""
    # 1. Repeated JSON/code pattern: two occurrences share a 6-token prefix
    #    [10, 11, 12, 13, 14, 15] then diverge at step 3 (unanimous prefix = [20, 21]).
    #    Recency fallback (best_len=6 >= 5) must extend from the most recent occurrence.
    prefix = [10, 11, 12, 13, 14, 15]
    occ_old = [901] + prefix + [20, 21, 100, 101, 102, 103, 104, 105]
    occ_new = [902] + prefix + [20, 21, 200, 201, 202, 203, 204, 205]
    seq = occ_old + occ_new + [903] + prefix

    prop_recency = UnanimousSuffixProposer(unanimous_only=True, recency_fallback=True)
    prop_recency.observe("r1", seq)
    assert prop_recency.max_n == 16
    got = prop_recency.propose("r1", max_draft=7)
    assert got == [20, 21, 200, 201, 202, 203, 204], f"Expected recency extension, got {got}"

    # 2. With recency_fallback=False (or QUASAR_SUFFIX_PROPOSER_RECENCY=0), stops at unanimous prefix.
    prop_strict = UnanimousSuffixProposer(unanimous_only=True, recency_fallback=False)
    prop_strict.observe("r1", seq)
    got_strict = prop_strict.propose("r1", max_draft=7)
    assert got_strict == [20, 21], f"Expected strict unanimous prefix, got {got_strict}"

    # 3. Short ambiguous match (best_len=4 < 5) must NOT trigger recency fallback.
    short_prefix = [30, 31, 32, 33]
    short_seq = (
        [801] + short_prefix + [401, 402, 403, 404]
        + [802] + short_prefix + [501, 502, 503, 504]
        + [803] + short_prefix
    )
    prop_recency.observe("r2", short_seq)
    got_short = prop_recency.propose("r2", max_draft=4)
    assert got_short == [], f"Short best_len=4 should not trigger recency fallback, got {got_short}"

    # 4. Env flag QUASAR_SUFFIX_PROPOSER_RECENCY controls default behavior.
    old_env = os.environ.get("QUASAR_SUFFIX_PROPOSER_RECENCY")
    try:
        os.environ["QUASAR_SUFFIX_PROPOSER_RECENCY"] = "0"
        p_off = UnanimousSuffixProposer()
        assert p_off.recency_fallback is False
        os.environ["QUASAR_SUFFIX_PROPOSER_RECENCY"] = "1"
        p_on = UnanimousSuffixProposer()
        assert p_on.recency_fallback is True
    finally:
        if old_env is None:
            os.environ.pop("QUASAR_SUFFIX_PROPOSER_RECENCY", None)
        else:
            os.environ["QUASAR_SUFFIX_PROPOSER_RECENCY"] = old_env

    # 5. Immediate divergence at step 1 on a 10-token code signature still hits recency fallback.
    code_sig = [700, 701, 702, 703, 704, 705, 706, 707, 708, 709]
    code_seq = (
        code_sig + [1, 2, 3, 4, 5, 6, 7]
        + [999]
        + code_sig + [11, 12, 13, 14, 15, 16, 17]
        + [998]
        + code_sig
    )
    prop_recency.observe("r3", code_seq)
    got_code = prop_recency.propose("r3", max_draft=7)
    assert got_code == [11, 12, 13, 14, 15, 16, 17], f"Expected full recency fallback on code sig, got {got_code}"


if __name__ == "__main__":
    _run_self_tests()
    print("[PASS] suffix_proposer.py recency-weighted longest-match self-tests passed!")
