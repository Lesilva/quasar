"""Agent KV Quota Protection (`--reasoning-effort-kv-budget`).

Zero-dependency policy module shared by Quasar CLI validation, SGLang scheduler
prefill admission (`0053-quasar-reasoning-effort-kv-budget.patch`), and unit tests.

Format:
  `QUASAR_REASONING_EFFORT_KV_BUDGET="high=0.35,medium=0.65"` (or `--reasoning-effort-kv-budget`)
  Each value is the maximum fraction `(0, 1]` of total KV cache capacity that
  concurrent running requests in that reasoning-effort tier may occupy before
  new requests of that tier are deferred in the waiting queue (protecting
  pinned `low`/`medium` interactive coding sessions from eviction).

Anti-starvation invariant:
  When no lower-priority/other requests are running or waiting (`can_starve=False`),
  a deferred request is ALWAYS admitted so deadlock or starvation cannot occur.
"""
from __future__ import annotations

import os
from typing import Dict, Mapping, Optional, Sequence

VALID_EFFORT_TIERS = ("none", "low", "medium", "high")
_EFFORT_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}


def normalize_effort_tier(raw: Optional[object]) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s:
        return None
    if s in ("off", "false", "disabled", "none", "0"):
        return "none"
    if s in ("minimal", "low", "fast"):
        return "low"
    if s in ("medium", "med", "default", "normal"):
        return "medium"
    if s in ("high", "max", "deep", "xhigh"):
        return "high"
    return None


def classify_reasoning_effort(
    *,
    reasoning_effort: Optional[object] = None,
    chat_template_kwargs: Optional[Mapping[str, object]] = None,
    thinking_budget_tokens: Optional[int] = None,
    require_reasoning: Optional[bool] = None,
) -> Optional[str]:
    """Resolve canonical reasoning effort tier (`none|low|medium|high`) from request fields."""
    tier = normalize_effort_tier(reasoning_effort)
    if tier is not None:
        return tier
    if isinstance(chat_template_kwargs, Mapping):
        tier = normalize_effort_tier(chat_template_kwargs.get("reasoning_effort"))
        if tier is not None:
            return tier
        enable_thinking = chat_template_kwargs.get("enable_thinking")
        if enable_thinking is False:
            return "none"
    if thinking_budget_tokens is not None:
        try:
            bt = int(thinking_budget_tokens)
        except (TypeError, ValueError):
            bt = -1
        if bt == 0:
            return "none"
        if bt > 0:
            if bt >= 8192:
                return "high"
            if bt >= 2048:
                return "medium"
            return "low"
    if require_reasoning is False:
        return "none"
    return None


def parse_reasoning_effort_kv_budget(raw: Optional[str]) -> Dict[str, float]:
    """Parse `'high=0.35,medium=0.65'` into validated `{tier: fraction}`."""
    text = (raw or "").strip()
    if not text:
        return {}
    out: Dict[str, float] = {}
    for item in text.split(","):
        part = item.strip()
        if not part:
            continue
        if "=" not in part and ":" not in part:
            raise ValueError(
                f"Invalid reasoning-effort KV budget entry {part!r}; expected tier=fraction (e.g. high=0.35)"
            )
        sep = "=" if "=" in part else ":"
        k_raw, v_raw = part.split(sep, 1)
        tier = normalize_effort_tier(k_raw)
        if tier is None:
            raise ValueError(
                f"Unknown reasoning effort tier {k_raw!r}; expected one of {VALID_EFFORT_TIERS}"
            )
        try:
            frac = float(v_raw.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid budget fraction {v_raw!r} for tier {tier!r}") from exc
        if not (0.0 < frac <= 1.0):
            raise ValueError(
                f"KV budget fraction for tier {tier!r} must be in (0.0, 1.0], got {frac}"
            )
        out[tier] = frac
    return out


_CACHED_ENV_RAW: Optional[str] = None
_CACHED_BUDGET: Dict[str, float] = {}


def get_reasoning_effort_kv_budget() -> Dict[str, float]:
    """Return active `{tier: max_kv_fraction}` from `QUASAR_REASONING_EFFORT_KV_BUDGET`."""
    global _CACHED_ENV_RAW, _CACHED_BUDGET
    raw = os.environ.get("QUASAR_REASONING_EFFORT_KV_BUDGET", "").strip()
    if raw != _CACHED_ENV_RAW:
        _CACHED_ENV_RAW = raw
        _CACHED_BUDGET = parse_reasoning_effort_kv_budget(raw) if raw else {}
    return _CACHED_BUDGET


def estimate_req_kv_tokens(req) -> int:
    """Estimate active + planned KV tokens for a request."""
    origin = len(getattr(req, "origin_input_ids", None) or ())
    out_ids = len(getattr(req, "output_ids", None) or ())
    fill_ids = len(getattr(req, "fill_ids", None) or ())
    return max(origin + out_ids, fill_ids + out_ids, 1)


def should_defer_for_reasoning_budget(
    candidate_req,
    *,
    running_reqs: Sequence,
    admitted_reqs: Sequence,
    waiting_reqs: Sequence,
    total_kv_tokens: int,
    budgets: Optional[Mapping[str, float]] = None,
) -> bool:
    """Return True iff `candidate_req` should be deferred to protect KV quota for other tiers.

    Anti-starvation rule:
      - If no requests are currently running or already admitted in this pass, AND no
        strictly lower-effort request is waiting behind `candidate_req`, NEVER defer.
    """
    active_budgets = budgets if budgets is not None else get_reasoning_effort_kv_budget()
    if not active_budgets or total_kv_tokens <= 0:
        return False
    tier = getattr(candidate_req, "reasoning_effort_tier", None)
    if not tier or tier not in active_budgets:
        return False

    limit_tokens = int(total_kv_tokens * float(active_budgets[tier]))
    if limit_tokens <= 0:
        return False

    active = list(running_reqs) + list(admitted_reqs)
    tier_used = sum(
        estimate_req_kv_tokens(r)
        for r in active
        if getattr(r, "reasoning_effort_tier", None) == tier
    )
    cand_tokens = estimate_req_kv_tokens(candidate_req)
    if tier_used + cand_tokens <= limit_tokens:
        return False

    # Anti-starvation: never deadlock an idle GPU if nothing of lower effort is competing.
    if len(active) == 0:
        cand_rank = _EFFORT_RANK.get(tier, 2)
        has_lower_waiting = any(
            r is not candidate_req
            and _EFFORT_RANK.get(getattr(r, "reasoning_effort_tier", None) or "low", 1) < cand_rank
            for r in waiting_reqs
        )
        if not has_lower_waiting:
            return False
    return True
