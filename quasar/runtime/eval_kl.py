"""Logprobs KL-Divergence & Top-1 Agreement Quality Gate (`quasar eval-kl`).

Zero external dependencies (Python stdlib only) so it runs identically inside
Docker containers and from any macOS/Linux host against Quasar, stock SGLang,
vLLM, or any OpenAI-compatible `/v1/chat/completions` server supporting
`logprobs: true` and `top_logprobs`.

Modes:
  - `--save-baseline <path.json>`: record greedy token trajectories + top-5
    logprobs from a reference server (e.g., BF16 / upstream SGLang / baseline).
  - `--baseline <path.json>` or `--baseline-url <url>`: compare a candidate
    server against a saved baseline or live baseline server, computing:
      * Top-1 token agreement rate (%) on aligned shared positions
      * Mean & Max symmetric KL divergence over overlapping top-K logprob
        distributions (with smooth probability floor for non-overlapping mass)
      * Automated PASS/FAIL gate (`--max-kl`, `--min-top1-agree`).
  - `--dry-run`: print the deterministic 6-prompt battery and gate thresholds
    without sending any HTTP requests.
"""
from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from typing import Any

# Fixed deterministic 6-prompt battery covering core coding, structured output,
# SQL, systems/GPU kernels, arithmetic reasoning, and Chinese technical prose.
PROMPT_BATTERY: tuple[dict[str, str], ...] = (
    {
        "id": "python_algo",
        "category": "Python Algorithm",
        "prompt": (
            "Write a clean Python 3 function `lru_cache_ops(capacity: int, ops: list[tuple]) -> list[int]` "
            "implementing an O(1) LRU cache using `collections.OrderedDict` supporting ('get', k) and ('put', k, v). "
            "Output concise code only."
        ),
        "reference": (
            "from collections import OrderedDict\n\n"
            "def lru_cache_ops(capacity: int, ops: list[tuple]) -> list[int]:\n"
            "    cache: OrderedDict[int, int] = OrderedDict()\n"
            "    out: list[int] = []\n"
            "    for op in ops:\n"
            "        if op[0] == 'get':\n"
            "            k = op[1]\n"
            "            if k in cache:\n"
            "                cache.move_to_end(k)\n"
            "                out.append(cache[k])\n"
            "            else:\n"
            "                out.append(-1)\n"
            "        else:\n"
            "            _, k, v = op\n"
            "            cache[k] = v\n"
            "            cache.move_to_end(k)\n"
            "            if len(cache) > capacity:\n"
            "                cache.popitem(last=False)\n"
            "    return out"
        ),
    },
    {
        "id": "json_schema",
        "category": "JSON Schema",
        "prompt": (
            "Output a valid JSON Schema (draft-07) object for an inference deployment spec with required fields "
            "`model_id` (string), `gpu_count` (integer >= 1), `quantization` (enum: nvfp4, fp8, bf16), "
            "and optional `context_length` (integer >= 1024). Output raw JSON only."
        ),
        "reference": (
            '{"$schema":"http://json-schema.org/draft-07/schema#","type":"object",'
            '"required":["model_id","gpu_count","quantization"],'
            '"properties":{"model_id":{"type":"string"},'
            '"gpu_count":{"type":"integer","minimum":1},'
            '"quantization":{"type":"string","enum":["nvfp4","fp8","bf16"]},'
            '"context_length":{"type":"integer","minimum":1024}}}'
        ),
    },
    {
        "id": "sql_query",
        "category": "SQL Query",
        "prompt": (
            "Write a PostgreSQL query on table `orders(order_id, region, product_id, created_at, amount_cents)` "
            "that computes each product's 7-day rolling revenue per region and returns the top 3 products per region "
            "for the latest date. Output SQL only."
        ),
        "reference": (
            "WITH daily AS (\n"
            "  SELECT region, product_id, created_at::date AS dt, SUM(amount_cents) AS rev\n"
            "  FROM orders GROUP BY 1, 2, 3\n"
            "), rolling AS (\n"
            "  SELECT region, product_id, dt,\n"
            "    SUM(rev) OVER (PARTITION BY region, product_id ORDER BY dt RANGE BETWEEN INTERVAL '6 days' PRECEDING AND CURRENT ROW) AS rev_7d\n"
            "  FROM daily\n"
            "), ranked AS (\n"
            "  SELECT *, DENSE_RANK() OVER (PARTITION BY region ORDER BY rev_7d DESC) AS rnk\n"
            "  FROM rolling WHERE dt = (SELECT MAX(dt) FROM daily)\n"
            ")\n"
            "SELECT region, product_id, rev_7d FROM ranked WHERE rnk <= 3;"
        ),
    },
    {
        "id": "cpp_cuda",
        "category": "C++/CUDA Kernel",
        "prompt": (
            "Write a concise C++/CUDA `__device__ __forceinline__ float warp_reduce_sum(float val)` function "
            "using `__shfl_down_sync(0xffffffff, ...)` for a 32-thread warp, followed by a brief 1-line complexity note."
        ),
        "reference": (
            "__device__ __forceinline__ float warp_reduce_sum(float val) {\n"
            "    for (int offset = 16; offset > 0; offset >>= 1) {\n"
            "        val += __shfl_down_sync(0xffffffffu, val, offset);\n"
            "    }\n"
            "    return val;\n"
            "}\n"
            "// Complexity: O(log W) = 5 warp shuffle steps, zero shared memory."
        ),
    },
    {
        "id": "arithmetic_reasoning",
        "category": "Arithmetic Reasoning",
        "prompt": (
            "A GPU cluster processes 18 requests per second per node across 6 nodes for 45 seconds, "
            "and 12.5% of requests are dropped due to timeout. How many requests complete successfully? "
            "Show brief steps and end with `Answer: <integer>`."
        ),
        "reference": (
            "Total requests = 18 * 6 * 45 = 4860.\n"
            "Completion rate = 1 - 0.125 = 0.875 = 7/8.\n"
            "Completed = 4860 * 7 / 8 = 4252.5 -> 4252.\n"
            "Answer: 4252"
        ),
    },
    {
        "id": "zh_tech",
        "category": "Chinese Technical Explanation",
        "prompt": (
            "用简洁准确的技术语言解释 FlashAttention 如何通过分块计算（tiling）和在线 Softmax "
            "将注意力算子的 HBM 访存开销从 O(N^2) 降低到 O(N)。"
        ),
        "reference": (
            "FlashAttention 将 Q、K、V 按块加载至高速片上 SRAM，在块内直接完成 QK^T 矩阵乘并利用在线 Softmax "
            "维护局部最大值与归一化因子，逐块累加输出 O，避免将完整的 N×N 注意力矩阵写回 HBM，"
            "从而将 HBM 读写复杂度从 O(N^2) 降低至 O(N)。"
        ),
    },
)


def _headers(api_key: str | None = None) -> dict[str, str]:
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
        hdrs["x-api-key"] = api_key
    return hdrs


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    api_key: str | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers=_headers(api_key),
        method="POST" if data is not None else "GET",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            body = json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}
            return resp.status, body, time.perf_counter() - t0
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"error": raw}
        return exc.code, body, time.perf_counter() - t0


def _discover_model(base_url: str, requested: str, *, api_key: str | None = None) -> str:
    if requested != "auto":
        return requested
    status, body, _ = _http_json(f"{base_url}/v1/models", api_key=api_key, timeout=15.0)
    if status != 200 or not body.get("data"):
        raise RuntimeError(f"Failed to auto-detect model from {base_url}/v1/models: HTTP {status} {body}")
    return str(body["data"][0]["id"])


def _normalize_top_logprobs(raw_top: Any, chosen_token: str | None, chosen_lp: float | None) -> dict[str, float]:
    """Normalize top_logprobs from list-of-dicts or dict-of-floats into `{token: logprob}`."""
    out: dict[str, float] = {}
    if isinstance(raw_top, list):
        for item in raw_top:
            if not isinstance(item, dict):
                continue
            tok = item.get("token")
            lp = item.get("logprob")
            if tok is not None and lp is not None:
                try:
                    val = float(lp)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(val):
                    out[str(tok)] = val
    elif isinstance(raw_top, dict):
        for tok, lp in raw_top.items():
            if lp is None:
                continue
            try:
                val = float(lp)
            except (TypeError, ValueError):
                continue
            if math.isfinite(val):
                out[str(tok)] = val
    if chosen_token is not None and chosen_lp is not None and math.isfinite(chosen_lp):
        out.setdefault(chosen_token, chosen_lp)
    return out


def extract_token_logprobs(choice: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract canonical per-token logprobs from an OpenAI-compatible choice dict.

    Supports:
      1. Standard Chat Completions: `choice["logprobs"]["content"]`
      2. Fallback `completion_tokens`: `choice["logprobs"]["completion_tokens"]`
      3. Legacy Completions parallel arrays: `tokens` + `token_logprobs` + `top_logprobs`
    """
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, dict):
        return []

    entries = lp_obj.get("content")
    if not isinstance(entries, list) or not entries:
        entries = lp_obj.get("completion_tokens")

    steps: list[dict[str, Any]] = []
    if isinstance(entries, list) and entries:
        for item in entries:
            if not isinstance(item, dict):
                continue
            tok = item.get("token")
            if tok is None:
                continue
            tok_s = str(tok)
            lp_raw = item.get("logprob")
            try:
                lp_val = float(lp_raw) if lp_raw is not None else 0.0
            except (TypeError, ValueError):
                lp_val = 0.0
            if not math.isfinite(lp_val):
                lp_val = -20.0
            top_map = _normalize_top_logprobs(item.get("top_logprobs"), tok_s, lp_val)
            steps.append({
                "token": tok_s,
                "logprob": lp_val,
                "top_logprobs": top_map,
            })
        return steps

    # Legacy parallel-array completions fallback
    tokens = lp_obj.get("tokens")
    token_lps = lp_obj.get("token_logprobs")
    top_lps = lp_obj.get("top_logprobs")
    if isinstance(tokens, list) and tokens:
        for idx, tok in enumerate(tokens):
            tok_s = str(tok)
            lp_val = 0.0
            if isinstance(token_lps, list) and idx < len(token_lps) and token_lps[idx] is not None:
                try:
                    lp_val = float(token_lps[idx])
                except (TypeError, ValueError):
                    lp_val = 0.0
            if not math.isfinite(lp_val):
                lp_val = -20.0
            raw_top = top_lps[idx] if isinstance(top_lps, list) and idx < len(top_lps) else None
            top_map = _normalize_top_logprobs(raw_top, tok_s, lp_val)
            steps.append({
                "token": tok_s,
                "logprob": lp_val,
                "top_logprobs": top_map,
            })
    return steps


def compute_step_symmetric_kl(
    base_top_lp: dict[str, float],
    cand_top_lp: dict[str, float],
    *,
    floor_eps: float = 1e-7,
) -> float:
    """Compute symmetric KL divergence 0.5 * (KL(P||Q) + KL(Q||P)) over two top-K logprob maps.

    Properties:
      - Exact 0.0 when `base_top_lp == cand_top_lp`.
      - Strictly >= 0.0 and finite for all valid inputs (via Gibbs' inequality on
        normalized union support + residual tail bucket).
      - Uses a smooth, tail-aware probability floor for non-overlapping tokens
        so rank-5 noise does not explode while genuine top-1/top-2 shifts yield
        large, clear KL divergence.
    """
    if not base_top_lp and not cand_top_lp:
        return 0.0

    # Fast exact-equality check for identical distributions.
    if base_top_lp.keys() == cand_top_lp.keys():
        if all(base_top_lp[k] == cand_top_lp[k] for k in base_top_lp):
            return 0.0

    union_keys = sorted(set(base_top_lp.keys()) | set(cand_top_lp.keys()))

    def _build_dist(lp_map: dict[str, float]) -> tuple[dict[str, float], float]:
        obs: dict[str, float] = {}
        for k, lp in lp_map.items():
            # Clamp logprob <= 0 to guard against tiny float rounding (+1e-7).
            clamped = min(float(lp), 0.0)
            obs[k] = max(math.exp(clamped), floor_eps)
        obs_sum = sum(obs.values())
        rem = max(1.0 - obs_sum, 0.0)
        missing = [k for k in union_keys if k not in obs]
        n_miss = len(missing)
        if obs:
            min_obs = min(obs.values())
        else:
            min_obs = floor_eps

        if n_miss > 0:
            # Smooth floor bounded by remaining unobserved probability mass and
            # smallest observed top-K probability, floored at `floor_eps`.
            tail_share = rem / max(n_miss + 1, 1)
            smooth_floor = max(min(tail_share, min_obs), floor_eps)
        else:
            smooth_floor = floor_eps

        dist: dict[str, float] = {}
        for k in union_keys:
            dist[k] = obs[k] if k in obs else smooth_floor

        tail_mass = max(rem - n_miss * smooth_floor, 0.0)
        return dist, tail_mass

    p_map, p_tail = _build_dist(base_top_lp)
    q_map, q_tail = _build_dist(cand_top_lp)

    # Include residual tail bucket if either side has non-trivial remaining mass.
    include_tail = (p_tail > floor_eps) or (q_tail > floor_eps)
    p_vals = [p_map[k] for k in union_keys]
    q_vals = [q_map[k] for k in union_keys]
    if include_tail:
        p_vals.append(max(p_tail, floor_eps))
        q_vals.append(max(q_tail, floor_eps))

    p_sum = sum(p_vals)
    q_sum = sum(q_vals)
    p_norm = [v / p_sum for v in p_vals]
    q_norm = [v / q_sum for v in q_vals]

    kl_pq = 0.0
    kl_qp = 0.0
    for p, q in zip(p_norm, q_norm):
        kl_pq += p * math.log(p / q)
        kl_qp += q * math.log(q / p)

    skl = 0.5 * (kl_pq + kl_qp)
    return 0.0 if skl < 1e-15 else skl


def compare_eval_runs(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_kl: float = 0.05,
    min_top1_agree: float = 0.90,
) -> dict[str, Any]:
    """Compare baseline and candidate eval-kl captures and apply quality gates."""
    base_by_id = {p["id"]: p for p in baseline.get("prompts", []) if isinstance(p, dict) and "id" in p}
    cand_by_id = {p["id"]: p for p in candidate.get("prompts", []) if isinstance(p, dict) and "id" in p}

    prompt_rows: list[dict[str, Any]] = []
    all_kls: list[float] = []
    total_positions = 0
    total_top1_matches = 0
    errors: list[str] = []

    ordered_ids = [p["id"] for p in baseline.get("prompts", []) if isinstance(p, dict) and p.get("id") in cand_by_id]
    if not ordered_ids:
        errors.append("No overlapping prompt IDs between baseline and candidate.")

    for pid in ordered_ids:
        bp = base_by_id[pid]
        cp = cand_by_id[pid]
        b_steps = bp.get("steps") or []
        c_steps = cp.get("steps") or []
        n_aligned = min(len(b_steps), len(c_steps))
        if n_aligned == 0:
            errors.append(f"Prompt {pid!r} has 0 aligned logprob tokens (base={len(b_steps)}, cand={len(c_steps)}).")
            prompt_rows.append({
                "id": pid,
                "category": cp.get("category") or bp.get("category") or "",
                "base_tokens": len(b_steps),
                "cand_tokens": len(c_steps),
                "aligned_tokens": 0,
                "prefix_match_tokens": 0,
                "top1_matches": 0,
                "top1_agreement": 0.0,
                "mean_kl": 0.0,
                "max_kl": 0.0,
                "ok": False,
            })
            continue

        top1_matches = 0
        prefix_match = 0
        in_prefix = True
        step_kls: list[float] = []
        for idx in range(n_aligned):
            bt = b_steps[idx]
            ct = c_steps[idx]
            same_top1 = bt.get("token") == ct.get("token")
            if same_top1:
                top1_matches += 1
                if in_prefix:
                    prefix_match += 1
            else:
                in_prefix = False
            b_top = bt.get("top_logprobs") or {str(bt.get("token", "")): float(bt.get("logprob", 0.0))}
            c_top = ct.get("top_logprobs") or {str(ct.get("token", "")): float(ct.get("logprob", 0.0))}
            step_kls.append(compute_step_symmetric_kl(b_top, c_top))

        total_positions += n_aligned
        total_top1_matches += top1_matches
        all_kls.extend(step_kls)
        p_agree = top1_matches / n_aligned
        p_mean_kl = sum(step_kls) / len(step_kls)
        p_max_kl = max(step_kls)
        prompt_rows.append({
            "id": pid,
            "category": cp.get("category") or bp.get("category") or "",
            "base_tokens": len(b_steps),
            "cand_tokens": len(c_steps),
            "aligned_tokens": n_aligned,
            "prefix_match_tokens": prefix_match,
            "top1_matches": top1_matches,
            "top1_agreement": round(p_agree, 6),
            "mean_kl": round(p_mean_kl, 6),
            "max_kl": round(p_max_kl, 6),
            "ok": (p_mean_kl <= max_kl) and (p_agree >= min_top1_agree),
        })

    overall_top1 = (total_top1_matches / total_positions) if total_positions > 0 else 0.0
    overall_mean_kl = (sum(all_kls) / len(all_kls)) if all_kls else 0.0
    overall_max_kl = max(all_kls) if all_kls else 0.0
    passed = (
        not errors
        and total_positions > 0
        and overall_mean_kl <= max_kl
        and overall_top1 >= min_top1_agree
    )

    return {
        "baseline_model": baseline.get("model"),
        "candidate_model": candidate.get("model"),
        "prompts_compared": len(prompt_rows),
        "total_aligned_tokens": total_positions,
        "total_top1_matches": total_top1_matches,
        "top1_agreement": round(overall_top1, 6),
        "mean_kl": round(overall_mean_kl, 6),
        "max_kl": round(overall_max_kl, 6),
        "max_kl_threshold": max_kl,
        "min_top1_agree_threshold": min_top1_agree,
        "errors": errors,
        "prompts": prompt_rows,
        "passed": passed,
    }


def capture_logprob_run(
    base_url: str,
    model: str = "auto",
    *,
    api_key: str | None = None,
    max_tokens: int = 64,
    top_logprobs: int = 5,
    prompts: tuple[dict[str, str], ...] = PROMPT_BATTERY,
    teacher_forced: bool = True,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Query an OpenAI-compatible server across the prompt battery and record logprobs.

    When `teacher_forced=True` (default), evaluates fixed reference trajectories via
    `/v1/completions` (`echo=True, logprobs=top_logprobs, max_tokens=1`) so baseline
    and candidate distributions are compared on the exact same token positions without
    autoregressive trajectory drift. Automatically falls back to `/v1/chat/completions`
    if `/v1/completions` echo logprobs are unavailable.
    """
    clean_url = base_url.rstrip("/")
    resolved_model = _discover_model(clean_url, model, api_key=api_key)
    captured: list[dict[str, Any]] = []
    all_ok = True
    eval_mode = "teacher-forced" if teacher_forced else "generate"

    for item in prompts:
        steps: list[dict[str, Any]] = []
        status = 0
        latency_s = 0.0
        text = ""

        if teacher_forced and item.get("reference"):
            full_text = f"{item['prompt']}\n\n{item['reference']}"
            tf_payload: dict[str, Any] = {
                "model": resolved_model,
                "prompt": full_text,
                "max_tokens": 1,
                "temperature": 0.0,
                "echo": True,
                "logprobs": top_logprobs,
            }
            try:
                status, body, latency_s = _http_json(
                    f"{clean_url}/v1/completions",
                    payload=tf_payload,
                    api_key=api_key,
                    timeout=timeout,
                )
            except Exception:
                status, body, latency_s = 0, {}, 0.0
            if status == 200:
                choice = (body.get("choices") or [{}])[0]
                raw_steps = extract_token_logprobs(choice)
                # Drop BOS (position 0 has no predictive top_logprobs) and normalize
                # each step's `token` to the model's predicted argmax Top-1 token.
                tf_steps: list[dict[str, Any]] = []
                for idx, st in enumerate(raw_steps):
                    if idx == 0:
                        continue
                    top_map = st.get("top_logprobs") or {}
                    if not top_map:
                        continue
                    pred_tok, pred_lp = max(top_map.items(), key=lambda kv: kv[1])
                    tf_steps.append({
                        "token": pred_tok,
                        "logprob": float(pred_lp),
                        "top_logprobs": top_map,
                    })
                if tf_steps:
                    steps = tf_steps[-max_tokens:] if max_tokens > 0 else tf_steps
                    text = item["reference"]

        if not steps:
            eval_mode = "generate"
            payload: dict[str, Any] = {
                "model": resolved_model,
                "messages": [{"role": "user", "content": item["prompt"]}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "logprobs": True,
                "top_logprobs": top_logprobs,
            }
            status, body, latency_s = _http_json(
                f"{clean_url}/v1/chat/completions",
                payload=payload,
                api_key=api_key,
                timeout=timeout,
            )
            choice = ((body.get("choices") or [{}])[0]) if status == 200 else {}
            msg = choice.get("message") or {}
            text = str(msg.get("content") or choice.get("text") or "")
            steps = extract_token_logprobs(choice) if status == 200 else []

        ok = status == 200 and len(steps) > 0
        if not ok:
            all_ok = False
        captured.append({
            "id": item["id"],
            "category": item["category"],
            "prompt": item["prompt"],
            "status": status,
            "latency_s": round(latency_s, 3),
            "text": text,
            "num_tokens": len(steps),
            "steps": steps,
            "ok": ok,
        })

    return {
        "schema_version": 1,
        "eval_mode": eval_mode,
        "url": clean_url,
        "model": resolved_model,
        "max_tokens": max_tokens,
        "top_logprobs": top_logprobs,
        "temperature": 0.0,
        "prompts": captured,
        "ok": all_ok,
    }


def _print_capture_summary(run: dict[str, Any]) -> None:
    print(f"\n## Logprobs Capture ({run['model']} @ {run['url']})")
    print("| Prompt ID            | Category                      | Status | Tokens | Latency (s) |")
    print("|----------------------|-------------------------------|--------|-------:|------------:|")
    for p in run["prompts"]:
        st = "OK" if p["ok"] else f"FAIL({p['status']})"
        print(
            f"| {p['id']:<20s} | {p['category']:<29s} | {st:<6s} | "
            f"{p['num_tokens']:6d} | {p['latency_s']:11.3f} |"
        )


def _print_eval_comparison(comp: dict[str, Any]) -> None:
    print(
        f"\n## Logprobs Quality Gate ({comp.get('candidate_model')} vs {comp.get('baseline_model')})"
    )
    print("| Prompt ID | Aligned | Prefix | Top-1 Agree | Mean Sym-KL | Max Sym-KL | Status |")
    print("|-----------|--------:|-------:|------------:|------------:|-----------:|--------|")
    for r in comp["prompts"]:
        print(
            f"| {r['id']:<20s} | {r['aligned_tokens']:7d} | {r['prefix_match_tokens']:6d} | "
            f"{r['top1_agreement'] * 100.0:10.2f}% | {r['mean_kl']:11.6f} | "
            f"{r['max_kl']:10.6f} | {'PASS' if r['ok'] else 'WARN':<6s} |"
        )
    print(
        f"\n  Overall Top-1 Agreement : {comp['top1_agreement'] * 100.0:.2f}% "
        f"({comp['total_top1_matches']}/{comp['total_aligned_tokens']} tokens, "
        f"gate >= {comp['min_top1_agree_threshold'] * 100.0:.1f}%)"
    )
    print(
        f"  Overall Symmetric KL    : mean={comp['mean_kl']:.6f} "
        f"(gate <= {comp['max_kl_threshold']:.4f}) | max={comp['max_kl']:.6f}"
    )
    if comp["errors"]:
        for err in comp["errors"]:
            print(f"  ERROR: {err}")
    print(f"  Quality Gate Verdict    : {'PASS' if comp['passed'] else 'FAIL'}")


def run_eval_kl(
    url: str = "http://127.0.0.1:30000",
    model: str = "auto",
    *,
    api_key: str | None = None,
    save_baseline: str | None = None,
    baseline_path: str | None = None,
    baseline_url: str | None = None,
    baseline_model: str = "auto",
    baseline_api_key: str | None = None,
    max_tokens: int = 64,
    top_logprobs: int = 5,
    max_kl: float = 0.05,
    min_top1_agree: float = 0.90,
    out_path: str | None = None,
    dry_run: bool = False,
) -> int:
    """Entry point for `quasar eval-kl`."""
    if dry_run:
        mode = "save-baseline" if save_baseline else ("compare" if (baseline_path or baseline_url) else "dry-run")
        print(
            f"[quasar eval-kl] dry-run: mode={mode} url={url.rstrip('/')} model={model} "
            f"prompts={len(PROMPT_BATTERY)} max_tokens={max_tokens} top_logprobs={top_logprobs} "
            f"temperature=0.0 max_kl={max_kl} min_top1_agree={min_top1_agree:.2f}"
            + (f" save_baseline={save_baseline}" if save_baseline else "")
            + (f" baseline={baseline_path}" if baseline_path else "")
            + (f" baseline_url={baseline_url}" if baseline_url else "")
        )
        print("\nPrompt Battery:")
        for idx, p in enumerate(PROMPT_BATTERY, 1):
            preview = p["prompt"][:84] + ("..." if len(p["prompt"]) > 84 else "")
            print(f"  {idx}. [{p['id']}] ({p['category']}) {preview}")
        return 0

    if not save_baseline and not baseline_path and not baseline_url:
        raise SystemExit(
            "ERROR: Specify --save-baseline <path.json>, --baseline <path.json>, "
            "--baseline-url <url>, or --dry-run."
        )

    if save_baseline and not baseline_path and not baseline_url:
        run = capture_logprob_run(
            url,
            model,
            api_key=api_key,
            max_tokens=max_tokens,
            top_logprobs=top_logprobs,
        )
        _print_capture_summary(run)
        with open(save_baseline, "w", encoding="utf-8") as fh:
            json.dump(run, fh, indent=2, ensure_ascii=False)
        print(f"\n[quasar eval-kl] Saved baseline logprobs -> {save_baseline}")
        return 0 if run["ok"] else 1

    if baseline_path:
        with open(baseline_path, encoding="utf-8") as fh:
            base_run = json.load(fh)
    else:
        assert baseline_url is not None
        base_run = capture_logprob_run(
            baseline_url,
            baseline_model,
            api_key=baseline_api_key or api_key,
            max_tokens=max_tokens,
            top_logprobs=top_logprobs,
        )
        _print_capture_summary(base_run)
        if save_baseline:
            with open(save_baseline, "w", encoding="utf-8") as fh:
                json.dump(base_run, fh, indent=2, ensure_ascii=False)
            print(f"\n[quasar eval-kl] Saved baseline logprobs -> {save_baseline}")

    cand_run = capture_logprob_run(
        url,
        model,
        api_key=api_key,
        max_tokens=max_tokens,
        top_logprobs=top_logprobs,
    )
    _print_capture_summary(cand_run)

    comp = compare_eval_runs(
        base_run,
        cand_run,
        max_kl=max_kl,
        min_top1_agree=min_top1_agree,
    )
    _print_eval_comparison(comp)

    if out_path:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(comp, fh, indent=2, ensure_ascii=False)
        print(f"\n[quasar eval-kl] Wrote comparison report -> {out_path}")

    return 0 if (cand_run["ok"] and comp["passed"]) else 1
