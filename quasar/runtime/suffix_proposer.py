# SPDX-License-Identifier: Apache-2.0
"""Quasar Lossless Unanimous 3-Gram Suffix Proposer (Solo DIV / Basalt-Style C1 Augmentation).

Zero-GPU-cost, 100% lossless CPU suffix matcher for code, JSON, refactoring, and
agentic tool-call decoding.

How it works:
  - Maintains a bounded per-request token ring buffer + O(1) dict index mapping every
    3-gram ``(t[i-3], t[i-2], t[i-1])`` to the recent positions where it occurred.
  - At draft time, looks up the current 3-gram suffix ``(t[-3], t[-2], t[-1])`` (and
    prefers longer exact suffix matches up to ``max_n=16`` when available).
  - In **unanimous mode** (default, inspired by Basalt ``#4057``), emits draft tokens
    ONLY when all occurrences of the longest matched suffix agree on the exact next
    continuation token (guaranteeing ultra-high acceptance on repetitive code/JSON
    spans without polluting speculative verify trees on ambiguous natural text).
  - When **recency fallback** is enabled (opt-in ``QUASAR_SUFFIX_PROPOSER_RECENCY=1``,
    default ``"0"``) and a longest match has ``best_len >= 5`` whose unanimous
    continuation stops short of ``max_draft``, extends from the most recent
    longest-matched occurrence (``best_cands[-1]``) rather than returning empty,
    boosting hit rate on repeated JSON/code structures while remaining 100% lossless
    under target verification.
  - With **rename-aware lossless copy speculation** (``QUASAR_SUFFIX_RENAME_COPY``,
    default ``"1"``), tracks a tiny bounded per-request rename map
    (``old_tok_seq -> new_tok_seq``, max 16 active entries, 1–2 token spans) learned
    online in O(1) whenever output diverges from history on a 1–2 token span and
    immediately resumes matching ``>= 2`` anchor tokens. Both tail lookup (reverse
    canonicalization) and forward continuation rewrite apply the learned mapping so
    refactoring edits (``old_var -> new_var``) keep accepting full multi-token chunks.
  - Because proposals are still verified by the target model's exact verify pass,
    generation remains **100% mathematically lossless** (``0.000000`` KLD).

Environment controls:
  - ``QUASAR_SUFFIX_PROPOSER`` (default ``"auto"``; set ``"0"`` to disable).
  - ``QUASAR_SUFFIX_MIN_N`` (default ``"3"``): minimum suffix n-gram order.
  - ``QUASAR_SUFFIX_MAX_DRAFT`` (default ``"16"``): max draft tokens per proposal.
  - ``QUASAR_SUFFIX_MIN_DRAFT`` (default ``"0"`` = full draft width): minimum unanimous match length to skip neural draft.
  - ``QUASAR_SUFFIX_UNANIMOUS`` (default ``"1"``): require unanimous next-token match.
  - ``QUASAR_SUFFIX_PROPOSER_RECENCY`` (default ``"0"``): opt-in recency-weighted longest-match fallback when ``best_len >= 5``.
  - ``QUASAR_SUFFIX_RENAME_COPY`` (default ``"1"``): online identifier-rename tracking and lossless continuation substitution.
  - ``QUASAR_SUFFIX_SKIP_REDUNDANT_DRAFT`` (default ``"1"``): skip redundant neural draft forward when all active requests hit a full-window lossless suffix match.
  - ``QUASAR_SUFFIX_SKIP_MIN_CONTEXT`` (default ``"4"``): minimum matched suffix context length required to skip redundant neural draft forward.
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


def suffix_rename_copy_enabled() -> bool:
    return _env_flag("QUASAR_SUFFIX_RENAME_COPY", "1")


def suffix_skip_redundant_draft_enabled() -> bool:
    return _env_flag("QUASAR_SUFFIX_SKIP_REDUNDANT_DRAFT", "1")


def suffix_skip_min_context() -> int:
    return max(3, _env_int("QUASAR_SUFFIX_SKIP_MIN_CONTEXT", 4))


_RENAME_SPAN_PAIRS: Tuple[Tuple[int, int], ...] = ((1, 1), (1, 2), (2, 1), (2, 2))


class _RequestSuffixState:
    """Bounded O(1)-indexed 3-gram suffix ring buffer + rename table for one request."""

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
        "rename_copy",
        "max_renames",
        "rename_fwd",
        "rename_rev",
        "_rename_1",
        "_rename_2",
        "_rev_1",
        "_rev_2",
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
        rename_copy: bool = True,
        max_renames: int = 16,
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
        self.rename_copy = bool(rename_copy)
        self.max_renames = max(1, min(16, int(max_renames)))
        self.rename_fwd: "OrderedDict[Tuple[int, ...], Tuple[int, ...]]" = OrderedDict()
        self.rename_rev: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        self._rename_1: Dict[int, Tuple[int, ...]] = {}
        self._rename_2: Dict[Tuple[int, int], Tuple[int, ...]] = {}
        self._rev_1: Dict[int, Tuple[int, ...]] = {}
        self._rev_2: Dict[Tuple[int, int], Tuple[int, ...]] = {}
        self._base_offset = 0
        self.prompt_seen = 0
        self.output_seen = 0

    def reset(self) -> None:
        self.tokens.clear()
        self.index.clear()
        self.rename_fwd.clear()
        self.rename_rev.clear()
        self._rename_1.clear()
        self._rename_2.clear()
        self._rev_1.clear()
        self._rev_2.clear()
        self._base_offset = 0
        self.prompt_seen = 0
        self.output_seen = 0

    def _drop_rename(self, old_span: Tuple[int, ...]) -> None:
        old_new = self.rename_fwd.pop(old_span, None)
        if old_new is None:
            return
        if len(old_span) == 1:
            self._rename_1.pop(old_span[0], None)
        elif len(old_span) == 2:
            self._rename_2.pop((old_span[0], old_span[1]), None)
        if self.rename_rev.get(old_new) == old_span:
            self.rename_rev.pop(old_new, None)
            if len(old_new) == 1:
                self._rev_1.pop(old_new[0], None)
            elif len(old_new) == 2:
                self._rev_2.pop((old_new[0], old_new[1]), None)

    def _record_rename(
        self, old_span: Tuple[int, ...], new_span: Tuple[int, ...]
    ) -> None:
        if old_span == new_span or not (1 <= len(old_span) <= 2) or not (1 <= len(new_span) <= 2):
            return
        # Keep bijection clean: evict any conflicting reverse mapping first.
        prev_old = self.rename_rev.get(new_span)
        if prev_old is not None and prev_old != old_span:
            self._drop_rename(prev_old)
        if old_span in self.rename_fwd:
            if self.rename_fwd[old_span] == new_span:
                self.rename_fwd.move_to_end(old_span)
                return
            self._drop_rename(old_span)
        while len(self.rename_fwd) >= self.max_renames:
            evicted_old, _ = next(iter(self.rename_fwd.items()))
            self._drop_rename(evicted_old)
        self.rename_fwd[old_span] = new_span
        self.rename_rev[new_span] = old_span
        if len(old_span) == 1:
            self._rename_1[old_span[0]] = new_span
        else:
            self._rename_2[(old_span[0], old_span[1])] = new_span
        if len(new_span) == 1:
            self._rev_1[new_span[0]] = old_span
        else:
            self._rev_2[(new_span[0], new_span[1])] = old_span

    def _learn_renames_at(self, pos: int) -> None:
        """O(1) online identifier-rename detector at anchor end index ``pos``.

        Pattern:
          history: ... [L0, L1, L2] [OLD_SPAN (1..2 tok)] [A0, A1]
          current: ... [L0, L1, L2] [NEW_SPAN (1..2 tok)] [A0, A1]  (A1 at ``pos``)
        """
        toks = self.tokens
        if pos < 6:
            return
        a0 = toks[pos - 1]
        a1 = toks[pos]
        idx = self.index
        base = self._base_offset
        rev1 = self._rev_1

        for new_len, old_len in _RENAME_SPAN_PAIRS:
            left_end = pos - 2 - new_len
            if left_end < 2:
                continue
            l0 = toks[left_end - 2]
            l1 = toks[left_end - 1]
            l2 = toks[left_end]
            left_key = (l0, l1, l2)
            postings = idx.get(left_key)
            # If the left 3-gram itself contains an already-renamed 1-tok identifier,
            # also check the reverse-mapped canonical 3-gram (still O(1)).
            if (not postings or (postings[0] - base) >= left_end) and rev1:
                c0 = rev1[l0][0] if (l0 in rev1 and len(rev1[l0]) == 1) else l0
                c1 = rev1[l1][0] if (l1 in rev1 and len(rev1[l1]) == 1) else l1
                c2 = rev1[l2][0] if (l2 in rev1 and len(rev1[l2]) == 1) else l2
                canon_key = (c0, c1, c2)
                if canon_key != left_key:
                    postings = idx.get(canon_key)
            if not postings:
                continue

            checked = 0
            for abs_p in reversed(postings):
                p_left = abs_p - base
                if p_left >= left_end:
                    continue
                if p_left < 2:
                    break
                p_anchor = p_left + 1 + old_len
                if p_anchor + 1 >= left_end:
                    continue
                checked += 1
                if checked > 8:
                    break
                if toks[p_anchor] == a0 and toks[p_anchor + 1] == a1:
                    old_span = tuple(toks[p_left + 1 : p_anchor])
                    new_span = tuple(toks[left_end + 1 : pos - 1])
                    if old_span == new_span:
                        # Unmodified copy in matching context cancels stale rename.
                        if old_span in self.rename_fwd:
                            self._drop_rename(old_span)
                        return
                    if (
                        old_len == 2
                        and new_len == 2
                        and (old_span[0] == new_span[0] or old_span[1] == new_span[1])
                    ):
                        continue
                    self._record_rename(old_span, new_span)
                    return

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
                self.append_tokens(prompt_tokens[-self.max_history :], learn_renames=False)
            else:
                self.append_tokens(prompt_tokens, learn_renames=False)
            self.prompt_seen = p_len
        elif p_len > self.prompt_seen and self.output_seen == 0:
            delta_p = p_len - self.prompt_seen
            if delta_p > self.max_history:
                self.append_tokens(prompt_tokens[-self.max_history :], learn_renames=False)
            else:
                self.append_tokens(prompt_tokens[self.prompt_seen : p_len], learn_renames=False)
            self.prompt_seen = p_len
        if o_len > self.output_seen:
            delta_o = o_len - self.output_seen
            if delta_o > self.max_history:
                self.append_tokens(output_tokens[-self.max_history :], learn_renames=True)
            else:
                self.append_tokens(output_tokens[self.output_seen : o_len], learn_renames=True)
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

    def append_tokens(
        self,
        new_tokens: Sequence[int],
        *,
        learn_renames: bool = True,
    ) -> None:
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
        if self.rename_copy and learn_renames and end_len >= 7:
            # Cap per-append rename scan to the last 32 new tokens so bulk observe()
            # stays strictly within microsecond CPU budget.
            scan_start = max(6, start_len, end_len - 32)
            for pos in range(scan_start, end_len):
                self._learn_renames_at(pos)
        if end_len > self.max_history:
            self._compact_if_needed()

    def _canonicalize_tail(self, tail: Sequence[int]) -> List[int]:
        """Reverse-map known renamed spans (new -> old) on a short tail slice."""
        rev1 = self._rev_1
        rev2 = self._rev_2
        has2 = bool(rev2)
        out: List[int] = []
        i = 0
        n = len(tail)
        while i < n:
            if has2 and i + 1 < n:
                rep2 = rev2.get((tail[i], tail[i + 1]))
                if rep2 is not None:
                    out.extend(rep2)
                    i += 2
                    continue
            rep1 = rev1.get(tail[i])
            if rep1 is not None:
                out.extend(rep1)
                i += 1
                continue
            out.append(tail[i])
            i += 1
        return out

    def _rewrite_continuation_from(
        self, start_p: int, cur_end_local: int, max_draft: int
    ) -> List[int]:
        """Read history tokens after ``start_p`` and apply ``old -> new`` renames."""
        toks = self.tokens
        r1 = self._rename_1
        r2 = self._rename_2
        has2 = bool(r2)
        out: List[int] = []
        idx = start_p + 1
        while idx < cur_end_local and len(out) < max_draft:
            if has2 and idx + 1 < cur_end_local:
                rep2 = r2.get((toks[idx], toks[idx + 1]))
                if rep2 is not None:
                    out.extend(rep2)
                    idx += 2
                    continue
            rep1 = r1.get(toks[idx])
            if rep1 is not None:
                out.extend(rep1)
                idx += 1
                continue
            out.append(toks[idx])
            idx += 1
        if len(out) > max_draft:
            del out[max_draft:]
        return out

    def _match_candidates_for_tail(
        self, tail: Sequence[int], cur_end_local: int
    ) -> Tuple[int, List[int]]:
        """Find longest historical suffix matches for ``tail`` (up to ``max_n``)."""
        t_len = len(tail)
        if t_len < self.min_n:
            return 0, []
        key = (tail[-3], tail[-2], tail[-1])
        postings = self.index.get(key)
        if not postings:
            return 0, []
        base = self._base_offset
        candidates: List[int] = []
        for abs_pos in postings:
            local_pos = abs_pos - base
            if 2 <= local_pos < cur_end_local:
                candidates.append(local_pos)
        if not candidates:
            return 0, []

        toks = self.tokens
        best_len = 3
        best_cands = candidates
        max_check = min(self.max_n, t_len)
        for depth in range(4, max_check + 1):
            target_tok = tail[-depth]
            narrowed = [
                p
                for p in best_cands
                if p - (depth - 1) >= 0 and toks[p - (depth - 1)] == target_tok
            ]
            if not narrowed:
                break
            best_len = depth
            best_cands = narrowed
        if best_len < self.min_n:
            return 0, []
        return best_len, best_cands

    def _extract_exact_continuation(
        self,
        best_len: int,
        best_cands: List[int],
        cur_end_local: int,
        max_draft: int,
    ) -> List[int]:
        toks = self.tokens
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

    def _extract_renamed_continuation(
        self,
        best_len: int,
        best_cands: List[int],
        cur_end_local: int,
        max_draft: int,
    ) -> List[int]:
        streams: List[List[int]] = []
        for p in best_cands:
            s = self._rewrite_continuation_from(p, cur_end_local, max_draft)
            if s:
                streams.append(s)
        if not streams:
            return []
        if len(streams) == 1 or not self.unanimous_only:
            return streams[-1]

        draft: List[int] = []
        max_s = max(len(s) for s in streams)
        for step in range(min(max_draft, max_s)):
            tok0: Optional[int] = None
            unanimous = True
            for s in streams:
                if step >= len(s):
                    continue
                t = s[step]
                if tok0 is None:
                    tok0 = t
                elif t != tok0:
                    unanimous = False
                    break
            if tok0 is None or not unanimous:
                break
            draft.append(tok0)

        if (
            self.recency_fallback
            and len(draft) < max_draft
            and best_len >= self.recency_min_n
        ):
            chosen = streams[-1]
            if len(chosen) < max_draft:
                for s in reversed(streams[:-1]):
                    if len(s) >= max_draft:
                        chosen = s
                        break
            if len(chosen) > len(draft):
                draft.extend(chosen[len(draft) : max_draft])
        return draft

    def propose_with_meta(self, max_draft: int = 16) -> Tuple[List[int], int]:
        """Return ``(draft_tokens, match_context_len)`` for lossless verification."""
        if max_draft <= 0:
            return [], 0
        toks = self.tokens
        n_toks = len(toks)
        if n_toks < self.min_n + 1:
            return [], 0

        cur_end_local = n_toks - 1
        tail_window = min(self.max_n, n_toks - 1)
        raw_tail = toks[n_toks - tail_window :]
        exact_len, exact_cands = self._match_candidates_for_tail(raw_tail, cur_end_local)
        exact_draft = (
            self._extract_exact_continuation(exact_len, exact_cands, cur_end_local, max_draft)
            if exact_cands
            else []
        )

        # Fast path: zero extra work when rename-copy is off or no renames learned.
        if not self.rename_copy or not self.rename_fwd:
            return exact_draft, exact_len

        # Reverse-map tail (new -> old) to bridge across recently-emitted renamed tokens.
        ren_tail_window = min(self.max_n + 4, n_toks - 1)
        canon_tail = self._canonicalize_tail(toks[n_toks - ren_tail_window :])
        tail_changed = canon_tail != toks[n_toks - ren_tail_window :]

        ren_len = 0
        ren_cands: List[int] = []
        if tail_changed and len(canon_tail) >= self.min_n:
            ren_len, ren_cands = self._match_candidates_for_tail(
                canon_tail, cur_end_local
            )

        # Choose candidate set: prefer rename-canonicalized match when it extends context
        # or recovers a match after a renamed token; otherwise rewrite exact candidates
        # if their continuation hits an active rename entry.
        if ren_cands and (ren_len > exact_len or not exact_draft):
            ren_draft = self._extract_renamed_continuation(
                ren_len, ren_cands, cur_end_local, max_draft
            )
            if ren_draft:
                return ren_draft, ren_len

        if exact_cands:
            ren_draft = self._extract_renamed_continuation(
                exact_len, exact_cands, cur_end_local, max_draft
            )
            if ren_draft and ren_draft != exact_draft:
                return ren_draft, exact_len

        return exact_draft, exact_len

    def propose(self, max_draft: int = 16) -> List[int]:
        """Return lossless unanimous suffix continuation tokens (up to ``max_draft``)."""
        draft, _ = self.propose_with_meta(max_draft)
        return draft


class UnanimousSuffixProposer:
    """Multi-request manager for O(1) lossless unanimous + rename-aware suffix proposals."""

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
        rename_copy: Optional[bool] = None,
        max_renames: int = 16,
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
        self.rename_copy = (
            suffix_rename_copy_enabled()
            if rename_copy is None
            else bool(rename_copy)
        )
        self.max_renames = max(1, min(16, int(max_renames)))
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
                rename_copy=self.rename_copy,
                max_renames=self.max_renames,
            )
            self._states[req_id] = st
        else:
            self._states.move_to_end(req_id)
        return st

    def observe(self, req_id: str, tokens: Sequence[int]) -> None:
        """Ingest prompt or newly verified/accepted tokens for ``req_id``."""
        if not tokens:
            return
        self._get_or_create(req_id).append_tokens(tokens, learn_renames=True)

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

    def propose_with_meta(
        self, req_id: str, *, max_draft: Optional[int] = None
    ) -> Tuple[List[int], int]:
        """Propose continuation tokens and return ``(tokens, match_context_len)``."""
        st = self._states.get(req_id)
        if st is None:
            return [], 0
        limit = self.max_draft if max_draft is None else int(max_draft)
        return st.propose_with_meta(limit)

    def propose(self, req_id: str, *, max_draft: Optional[int] = None) -> List[int]:
        """Propose up to ``max_draft`` unanimous/rename-aware suffix tokens for ``req_id``."""
        draft, _ = self.propose_with_meta(req_id, max_draft=max_draft)
        return draft

    def get_renames(self, req_id: str) -> Dict[Tuple[int, ...], Tuple[int, ...]]:
        """Return a snapshot of active ``old_span -> new_span`` renames for ``req_id``."""
        st = self._states.get(req_id)
        if st is None:
            return {}
        return dict(st.rename_fwd)

    def augment_draft(
        self,
        req_id: str,
        draft_tokens: Sequence[int],
        *,
        target_len: Optional[int] = None,
        prefer_suffix_if_longer: bool = False,
    ) -> List[int]:
        """Augment or override a single-stream (``bs=1``) draft proposal with suffix tokens.

        - If ``draft_tokens`` is empty (Solo DIV / no neural drafter), returns suffix tokens directly.
        - If ``prefer_suffix_if_longer`` is True and the suffix produces a full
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
        """Release suffix and rename state when a request finishes."""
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

    Strictly limited to greedy decoding where target verification checks every
    drafted token against exact target logits, guaranteeing 0.000000 KLD while
    skipping redundant neural draft forwards on full-window lossless suffix hits.

    Under SGLang 1-step overlap scheduling (``req.inflight_steps == 2``), avoids any
    blocking GPU->CPU sync by uploading the candidate suffix span (``needed + max_extra``)
    and indexing it on-device using the previous step's GPU ``accept_lens`` tensor.
    """

    _BUF_CAP = 64
    _MAX_SKIP_BATCH = 16

    def __init__(self, proposer: Optional[UnanimousSuffixProposer] = None) -> None:
        self.proposer = proposer if proposer is not None else UnanimousSuffixProposer()
        self._prev_rid: Optional[str] = None
        self._prev_output_len: int = -1
        self._prev_is_prefill: bool = False
        self._prev_max_accept: int = 0
        self._prev_accept_lens: Any = None
        # Multi-request overlap map: rid -> (slot_idx, prev_output_len, is_prefill, max_accept)
        self._prev_batch_map: Dict[str, Tuple[int, int, bool, int]] = {}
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
        self._prev_batch_map.clear()

    def free(self, req_id: str) -> None:
        self.proposer.free(req_id)
        self._prev_batch_map.pop(req_id, None)
        if self._prev_rid == req_id:
            self._prev_rid = None
            self._prev_output_len = -1
            self._prev_is_prefill = False
            self._prev_max_accept = 0
            if not self._prev_batch_map:
                self._prev_accept_lens = None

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
        self._prev_batch_map.clear()
        self._prev_accept_lens = None
        for idx, req in enumerate(reqs):
            rid = getattr(req, "rid", None)
            if rid is None:
                continue
            prompt = self._req_prompt_ids(req)
            if prompt is None:
                self.proposer.free(rid)
                continue
            out_ids = getattr(req, "output_ids", ())
            self.proposer.sync_request(rid, prompt, out_ids)
            if idx < 64:
                self._prev_batch_map[rid] = (idx, len(out_ids), True, 1)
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
        self._prev_rid = None
        self._prev_output_len = -1
        self._prev_is_prefill = False
        self._prev_max_accept = 0

    def record_decode_step(
        self,
        reqs: Sequence[Any],
        accept_lens: Any,
        verify_width: int,
    ) -> None:
        if not suffix_proposer_enabled():
            self.reset_prev()
            return
        self._prev_batch_map.clear()
        eff_w = max(1, int(verify_width))
        for idx, req in enumerate(reqs):
            rid = getattr(req, "rid", None)
            if rid is None:
                continue
            if callable(getattr(req, "finished", None)) and req.finished():
                self.proposer.free(rid)
                continue
            if idx < 64:
                self._prev_batch_map[rid] = (
                    idx,
                    len(getattr(req, "output_ids", ())),
                    False,
                    eff_w,
                )
        self._prev_accept_lens = accept_lens if self._prev_batch_map else None
        if len(reqs) == 1:
            req0 = reqs[0]
            rid0 = getattr(req0, "rid", None)
            if rid0 is not None and rid0 in self._prev_batch_map:
                self._prev_rid = rid0
                self._prev_output_len = len(getattr(req0, "output_ids", ()))
                self._prev_is_prefill = False
                self._prev_max_accept = eff_w
                self._prev_accept_lens = accept_lens
                return
        self._prev_rid = None
        self._prev_output_len = -1
        self._prev_is_prefill = False
        self._prev_max_accept = 0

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

    def _resolve_req_overlap(
        self, req: Any, rid: str, out_len: int
    ) -> Tuple[bool, int, int, int]:
        """Return ``(ok, need_gpu_slot, const_offset, max_extra)`` for ``req``.

        ``need_gpu_slot >= 0`` means index ``self._prev_accept_lens[need_gpu_slot]``
        on-device without any CPU-GPU sync.
        """
        inflight = int(getattr(req, "inflight_steps", 1))
        if inflight <= 1:
            return True, -1, 0, 0
        if inflight != 2:
            return False, -1, 0, 0

        entry = self._prev_batch_map.get(rid)
        if entry is not None:
            slot_idx, prev_out_len, prev_is_prefill, prev_max_accept = entry
            if out_len > prev_out_len:
                return True, -1, 0, 0
            if prev_is_prefill:
                return True, -1, 1, 1
            if self._prev_accept_lens is not None and prev_max_accept > 0:
                return True, slot_idx, 0, prev_max_accept
            return False, -1, 0, 0

        if self._prev_rid == rid:
            if out_len > self._prev_output_len:
                return True, -1, 0, 0
            if self._prev_is_prefill:
                return True, -1, 1, 1
            if self._prev_accept_lens is not None and self._prev_max_accept > 0:
                return True, 0, 0, self._prev_max_accept
        return False, -1, 0, 0

    def probe_request(
        self,
        req: Any,
        *,
        max_needed: int,
        min_match_context: int = 0,
    ) -> Tuple[int, int, int]:
        """Zero-GPU-sync probe returning ``(avail_len, match_context_len, max_extra)``."""
        if not suffix_proposer_enabled() or max_needed <= 0:
            return -1, 0, -1
        rid = getattr(req, "rid", None)
        if rid is None:
            return -1, 0, -1
        prompt = self._req_prompt_ids(req)
        if prompt is None:
            return -1, 0, -1
        out_ids = getattr(req, "output_ids", ())
        self.proposer.sync_request(rid, prompt, out_ids)
        ok, _, _, max_extra = self._resolve_req_overlap(req, rid, len(out_ids))
        if not ok:
            return -1, 0, -1
        cand, match_ctx = self.proposer.propose_with_meta(
            rid, max_draft=int(max_needed) + max_extra
        )
        if min_match_context > 0 and match_ctx < min_match_context:
            return 0, match_ctx, max_extra
        return max(0, len(cand) - max_extra), match_ctx, max_extra

    def try_propose_cuda(
        self,
        req: Any,
        *,
        needed: int,
        vocab_size: int,
        device: Any,
        min_draft: Optional[int] = None,
        min_match_context: int = 0,
    ) -> Any:
        """Attempt a zero-GPU-sync lossless suffix proposal for one greedy request.

        Returns a ``[1, needed]`` ``torch.int64`` tensor on ``device`` when the
        suffix covers all ``needed`` slots (or ``min_draft`` if set); returns
        ``None`` to fall through to the normal neural draft forward.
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

        ok, gpu_slot, const_offset, max_extra = self._resolve_req_overlap(
            req, rid, len(out_ids)
        )
        if not ok:
            self.misses += 1
            return None

        env_min = _env_int("QUASAR_SUFFIX_MIN_DRAFT", 0)
        eff_min = needed if (min_draft is None and env_min <= 0) else max(
            1, min(needed, int(min_draft if min_draft is not None else env_min))
        )
        req_total = max(needed, eff_min) + max_extra
        cand, match_ctx = self.proposer.propose_with_meta(rid, max_draft=req_total)
        if (min_match_context > 0 and match_ctx < min_match_context) or len(cand) < req_total:
            self.misses += 1
            return None
        if vocab_size > 0 and any(t < 0 or t >= vocab_size for t in cand):
            self.misses += 1
            return None

        import torch

        self._ensure_buffers(device, len(cand))
        if gpu_slot < 0:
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
            self._prev_accept_lens.reshape(-1)[gpu_slot]
            .to(torch.int64)
            .clamp(min=0, max=n_cand - needed)
        )
        idx = off + self._offsets_gpu[:needed]
        out = gpu_slice.index_select(0, idx).view(1, needed)
        self.hits += 1
        return out

    def try_propose_batch_cuda(
        self,
        reqs: Sequence[Any],
        *,
        needed: int,
        vocab_size: int,
        device: Any,
        min_match_context: Optional[int] = None,
    ) -> Any:
        """Zero-GPU-sync full-batch suffix proposal for Redundant-Draft Skip.

        Returns a ``[bs, needed]`` ``torch.int64`` tensor on ``device`` ONLY when
        EVERY active request in ``reqs`` achieves a high-confidence lossless suffix
        match (``match_context_len >= min_match_context``) covering all ``needed``
        draft slots; otherwise returns ``None`` with early exit and zero GPU work.
        """
        bs = len(reqs)
        if (
            not suffix_proposer_enabled()
            or not suffix_skip_redundant_draft_enabled()
            or bs <= 0
            or bs > self._MAX_SKIP_BATCH
            or needed <= 0
        ):
            return None
        min_ctx = (
            suffix_skip_min_context()
            if min_match_context is None
            else max(0, int(min_match_context))
        )
        if bs == 1:
            return self.try_propose_cuda(
                reqs[0],
                needed=needed,
                vocab_size=vocab_size,
                device=device,
                min_match_context=min_ctx,
            )

        rows: List[Tuple[List[int], int, int]] = []
        total_upload = 0
        any_gpu_slot = False
        for req in reqs:
            rid = getattr(req, "rid", None)
            if rid is None:
                self.misses += 1
                return None
            prompt = self._req_prompt_ids(req)
            if prompt is None:
                self.misses += 1
                return None
            out_ids = getattr(req, "output_ids", ())
            self.proposer.sync_request(rid, prompt, out_ids)
            ok, gpu_slot, const_offset, max_extra = self._resolve_req_overlap(
                req, rid, len(out_ids)
            )
            if not ok:
                self.misses += 1
                return None
            req_total = needed + max_extra
            cand, match_ctx = self.proposer.propose_with_meta(rid, max_draft=req_total)
            if match_ctx < min_ctx or len(cand) < req_total:
                self.misses += 1
                return None
            if vocab_size > 0 and any(t < 0 or t >= vocab_size for t in cand):
                self.misses += 1
                return None
            if gpu_slot >= 0:
                any_gpu_slot = True
                rows.append((cand, gpu_slot, 0))
                total_upload += len(cand)
            else:
                picked = cand[const_offset : const_offset + needed]
                rows.append((picked, -1, 0))
                total_upload += needed

        import torch

        self._ensure_buffers(device, total_upload)
        if not any_gpu_slot:
            cpu_flat = self._cand_cpu[: bs * needed]
            pos = 0
            for picked, _, _ in rows:
                for tok in picked:
                    cpu_flat[pos] = tok
                    pos += 1
            out = torch.empty((bs, needed), dtype=torch.int64, device=device)
            out.view(-1).copy_(cpu_flat, non_blocking=True)
            self.hits += 1
            return out

        cpu_flat = self._cand_cpu[:total_upload]
        pos = 0
        row_spans: List[Tuple[int, int, int]] = []
        for cand_list, gpu_slot, _ in rows:
            n_c = len(cand_list)
            row_spans.append((pos, n_c, gpu_slot))
            for tok in cand_list:
                cpu_flat[pos] = tok
                pos += 1
        gpu_flat = self._cand_gpu[:total_upload]
        gpu_flat.copy_(cpu_flat, non_blocking=True)
        prev_accept_1d = self._prev_accept_lens.reshape(-1)
        out = torch.empty((bs, needed), dtype=torch.int64, device=device)
        offs = self._offsets_gpu[:needed]
        for row_idx, (start, n_c, gpu_slot) in enumerate(row_spans):
            if gpu_slot < 0:
                out[row_idx].copy_(gpu_flat[start : start + needed])
            else:
                off = (
                    prev_accept_1d[gpu_slot]
                    .to(torch.int64)
                    .clamp(min=0, max=n_c - needed)
                )
                out[row_idx].copy_(gpu_flat.index_select(0, start + off + offs))
        self.hits += 1
        return out


_GLOBAL_PROPOSER: Optional[UnanimousSuffixProposer] = None


def get_global_suffix_proposer() -> UnanimousSuffixProposer:
    global _GLOBAL_PROPOSER
    if _GLOBAL_PROPOSER is None:
        _GLOBAL_PROPOSER = UnanimousSuffixProposer()
    return _GLOBAL_PROPOSER


def _run_self_tests() -> None:
    """Offline unit checks for unanimous matching, recency fallback, and rename-copy."""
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

    # 6. Rename-aware copy speculation: old_var (500) -> new_var (600).
    prompt_ren = [10, 11, 12, 500, 20, 21, 22, 500, 23, 24, 25, 500, 26, 27, 28, 29]
    out_ren = [10, 11, 12, 600, 20, 21]
    prop_ren = UnanimousSuffixProposer(rename_copy=True)
    prop_ren.sync_request("ren1", prompt_ren, out_ren)
    assert prop_ren.get_renames("ren1") == {(500,): (600,)}, f"Bad rename map: {prop_ren.get_renames('ren1')}"
    got_ren, ctx_ren = prop_ren.propose_with_meta("ren1", max_draft=10)
    assert ctx_ren == 6, f"Expected match_context_len=6, got {ctx_ren}"
    assert got_ren == [22, 600, 23, 24, 25, 600, 26, 27, 28, 29], f"Bad rename continuation: {got_ren}"

    # 7. Multi-token (2->2) rename: (500, 501) -> (600, 601).
    prompt_ren2 = [10, 11, 12, 500, 501, 20, 21, 22, 500, 501, 23, 24, 25]
    out_ren2 = [10, 11, 12, 600, 601, 20, 21]
    prop_ren.sync_request("ren2", prompt_ren2, out_ren2)
    assert prop_ren.get_renames("ren2") == {(500, 501): (600, 601)}
    got_ren2, ctx_ren2 = prop_ren.propose_with_meta("ren2", max_draft=6)
    assert ctx_ren2 == 7 and got_ren2 == [22, 600, 601, 23, 24, 25], f"Bad 2->2 rename: {got_ren2}, ctx={ctx_ren2}"

    # 8. Bounded rename state (max 16 entries) & clean eviction.
    prop_bound = UnanimousSuffixProposer(rename_copy=True, max_renames=16)
    base_p: List[int] = []
    for k in range(25):
        base_p.extend([1000 + k * 10, 1001 + k * 10, 1002 + k * 10, 2000 + k, 3000 + k * 10, 3001 + k * 10])
    out_b: List[int] = []
    for k in range(25):
        out_b.extend([1000 + k * 10, 1001 + k * 10, 1002 + k * 10, 4000 + k, 3000 + k * 10, 3001 + k * 10])
    prop_bound.sync_request("bound", base_p, [])
    for k in range(25):
        prop_bound.sync_request("bound", base_p, out_b[: (k + 1) * 6])
    assert len(prop_bound.get_renames("bound")) == 16
    prop_bound.free("bound")
    assert prop_bound.get_renames("bound") == {}


if __name__ == "__main__":
    _run_self_tests()
    print("[PASS] suffix_proposer.py unanimous, recency, and rename-copy self-tests passed!")
