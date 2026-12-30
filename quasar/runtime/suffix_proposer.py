# SPDX-License-Identifier: Apache-2.0
"""Quasar Lossless Unanimous 3-Gram Suffix Proposer (Solo DIV / Basalt-Style C1 Augmentation).

Zero-GPU-cost, 100% lossless CPU suffix matcher for single-stream (`bs=1`) code,
JSON, and agentic tool-call decoding.

How it works:
  - Maintains a bounded per-request token ring buffer + O(1) dict index mapping every
    3-gram `(t[i-3], t[i-2], t[i-1])` to the recent positions where it occurred.
  - At draft time, looks up the current 3-gram suffix `(t[-3], t[-2], t[-1])` (and
    prefers longer exact suffix matches up to `max_n=8` when available).
  - In **unanimous mode** (default, inspired by Basalt `#4057`), emits draft tokens
    ONLY when all occurrences of the longest matched suffix agree on the exact next
    continuation token (guaranteeing ultra-high acceptance on repetitive code/JSON
    spans without polluting speculative verify trees on ambiguous natural text).
  - Because proposals are still verified by the target model's exact verify pass,
    generation remains **100% mathematically lossless** (`0.000000` KLD).

Environment controls:
  - ``QUASAR_SUFFIX_PROPOSER`` (default ``"0"``; set ``"1"`` to enable).
  - ``QUASAR_SUFFIX_MIN_N`` (default ``"3"``): minimum suffix n-gram order.
  - ``QUASAR_SUFFIX_MAX_DRAFT`` (default ``"16"``): max draft tokens per proposal.
  - ``QUASAR_SUFFIX_UNANIMOUS`` (default ``"1"``): require unanimous next-token match.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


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
    return _env_flag("QUASAR_SUFFIX_PROPOSER", "0")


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
        "_base_offset",
    )

    def __init__(
        self,
        *,
        max_history: int = 32768,
        max_postings: int = 16,
        min_n: int = 3,
        max_n: int = 8,
        unanimous_only: bool = True,
    ) -> None:
        self.tokens: List[int] = []
        self.index: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
        self.max_history = max(64, int(max_history))
        self.max_postings = max(2, int(max_postings))
        self.min_n = max(3, int(min_n))
        self.max_n = max(self.min_n, int(max_n))
        self.unanimous_only = bool(unanimous_only)
        self._base_offset = 0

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

        return draft


class UnanimousSuffixProposer:
    """Multi-request manager for O(1) lossless unanimous 3-gram suffix proposals."""

    def __init__(
        self,
        *,
        max_history: int = 32768,
        max_postings: int = 16,
        min_n: Optional[int] = None,
        max_n: int = 8,
        max_draft: Optional[int] = None,
        unanimous_only: Optional[bool] = None,
    ) -> None:
        self.max_history = max_history
        self.max_postings = max_postings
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
        self._states: Dict[str, _RequestSuffixState] = {}

    def _get_or_create(self, req_id: str) -> _RequestSuffixState:
        st = self._states.get(req_id)
        if st is None:
            st = _RequestSuffixState(
                max_history=self.max_history,
                max_postings=self.max_postings,
                min_n=self.min_n,
                max_n=self.max_n,
                unanimous_only=self.unanimous_only,
            )
            self._states[req_id] = st
        return st

    def observe(self, req_id: str, tokens: Sequence[int]) -> None:
        """Ingest prompt or newly verified/accepted tokens for ``req_id``."""
        if not tokens:
            return
        self._get_or_create(req_id).append_tokens(tokens)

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

    def evict_missing(self, active_req_ids: Iterable[str]) -> None:
        active = set(active_req_ids)
        for rid in list(self._states.keys()):
            if rid not in active:
                del self._states[rid]

    def clear(self) -> None:
        self._states.clear()


_GLOBAL_PROPOSER: Optional[UnanimousSuffixProposer] = None


def get_global_suffix_proposer() -> UnanimousSuffixProposer:
    global _GLOBAL_PROPOSER
    if _GLOBAL_PROPOSER is None:
        _GLOBAL_PROPOSER = UnanimousSuffixProposer()
    return _GLOBAL_PROPOSER
