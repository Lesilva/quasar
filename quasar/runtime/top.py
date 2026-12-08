"""Zero-dependency live terminal telemetry dashboard (`quasar top`).

Polls SGLang Prometheus `/metrics`, `/v1/models`, `/health`, and optional local `nvidia-smi`
to display real-time decode throughput, speculative accept length, KV pool / HiCache usage,
and Blackwell GPU power/temperature/VRAM in a clean ANSI dashboard.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime
import json
import re
import subprocess
import sys
import time
import urllib.request
from typing import Any

from quasar import __version__

_METRIC_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$")
_SPARK_CHARS = "▁▂▃▄▅▆▇█"


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse key SGLang Prometheus metrics from /metrics exposition text."""
    out: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _METRIC_RE.match(line)
        if not m:
            continue
        name, _labels, val_s = m.groups()
        try:
            val = float(val_s)
        except ValueError:
            continue
        # Keep first or sum across TP/dp labels for aggregate counters/gauges.
        if name in out and name.endswith((
            "num_running_reqs",
            "num_waiting_reqs",
            "num_used_tokens",
            "mamba_used_tokens",
            "mamba_available_tokens",
        )):
            out[name] += val
        else:
            out.setdefault(name, val)
    return out


def _http_get_text(url: str, api_key: str | None = None, timeout: float = 2.5) -> tuple[bool, str]:
    hdrs = {}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
        hdrs["x-api-key"] = api_key
    req = urllib.request.Request(url, headers=hdrs, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200, resp.read().decode("utf-8", errors="replace")
    except Exception:
        return False, ""


def _probe_gpus_smi() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
    except Exception:
        return []
    gpus: list[dict[str, Any]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        def _f(s: str) -> float:
            try:
                return float(s)
            except ValueError:
                return 0.0
        gpus.append({
            "index": int(_f(parts[0])),
            "name": parts[1],
            "util": _f(parts[2]),
            "mem_used_mib": _f(parts[3]),
            "mem_total_mib": _f(parts[4]),
            "power_w": _f(parts[5]),
            "power_cap_w": _f(parts[6]),
            "temp_c": _f(parts[7]),
        })
    return gpus


def _bar(pct: float, width: int = 24) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    return "[" + ("█" * filled) + ("░" * (width - filled)) + f"] {clamped:5.1f}%"


def _sparkline(values: deque[float], width: int = 28) -> str:
    if not values:
        return "·" * width
    vals = list(values)[-width:]
    hi = max(vals)
    lo = min(vals)
    span = max(hi - lo, 1e-6)
    chars = []
    for v in vals:
        idx = 0 if hi <= 0 else int(round(((v - lo) / span) * (len(_SPARK_CHARS) - 1)))
        chars.append(_SPARK_CHARS[max(0, min(len(_SPARK_CHARS) - 1, idx))])
    return "".join(chars).rjust(width, "·")


def _first_metric(metrics: dict[str, float], *keys: str) -> float | None:
    for k in keys:
        if k in metrics:
            return metrics[k]
    return None


def render_top_frame(
    *,
    url: str,
    model_id: str,
    healthy: bool,
    metrics: dict[str, float],
    gpus: list[dict[str, Any]],
    tps_history: deque[float],
    ansi: bool = True,
) -> str:
    c_reset = "\033[0m" if ansi else ""
    c_bold = "\033[1m" if ansi else ""
    c_cyan = "\033[36m" if ansi else ""
    c_green = "\033[32m" if ansi else ""
    c_yellow = "\033[33m" if ansi else ""
    c_red = "\033[31m" if ansi else ""
    c_dim = "\033[2m" if ansi else ""

    now = datetime.now().strftime("%H:%M:%S")
    status_badge = f"{c_green}● ONLINE{c_reset}" if healthy else f"{c_red}● OFFLINE{c_reset}"

    gen_tps = _first_metric(metrics, "sglang:gen_throughput", "sglang_gen_throughput")
    running = _first_metric(metrics, "sglang:num_running_reqs", "sglang_num_running_reqs")
    waiting = _first_metric(metrics, "sglang:num_waiting_reqs", "sglang_num_waiting_reqs")
    kv_usage = _first_metric(metrics, "sglang:token_usage", "sglang_token_usage")
    cache_hit = _first_metric(metrics, "sglang:cache_hit_rate", "sglang_cache_hit_rate")
    accept_len = _first_metric(metrics, "sglang:spec_accept_length", "sglang_spec_accept_length")
    accept_rate = _first_metric(metrics, "sglang:spec_accept_rate", "sglang_spec_accept_rate")
    used_toks = _first_metric(metrics, "sglang:num_used_tokens", "sglang_num_used_tokens")
    mamba_used = _first_metric(metrics, "sglang:mamba_used_tokens", "sglang_mamba_used_tokens")
    mamba_avail = _first_metric(metrics, "sglang:mamba_available_tokens", "sglang_mamba_available_tokens")
    mamba_usage = _first_metric(metrics, "sglang:mamba_usage", "sglang_mamba_usage")

    lines = [
        f"{c_bold}{c_cyan}╭──────────────────────────────────────────────────────────────────────────────╮{c_reset}",
        f"{c_bold}{c_cyan}│{c_reset} {c_bold}QUASAR TOP v{__version__}{c_reset}   {status_badge}   "
        f"Model: {c_bold}{model_id}{c_reset}   {c_dim}{now}{c_reset}",
        f"{c_bold}{c_cyan}│{c_reset} Endpoint: {url}",
        f"{c_bold}{c_cyan}╰──────────────────────────────────────────────────────────────────────────────╯{c_reset}",
        "",
        f"{c_bold}  INFERENCE ENGINE{c_reset}",
    ]

    if metrics:
        tps_str = f"{gen_tps:7.1f} tok/s" if gen_tps is not None else "    — tok/s"
        al_str = f"{accept_len:.2f}" if accept_len is not None else "—"
        ar_str = f" ({accept_rate * 100.0:.1f}%)" if accept_rate is not None else ""
        lines.append(
            f"  Decode Throughput : {c_bold}{c_green}{tps_str}{c_reset}   "
            f"{c_cyan}{_sparkline(tps_history)}{c_reset}"
        )
        lines.append(
            f"  Queue & Spec      : running={int(running or 0)}  waiting={int(waiting or 0)}  "
            f"spec_accept_len={c_bold}{al_str}{c_reset}{ar_str}"
        )
        kv_pct = (kv_usage * 100.0) if kv_usage is not None else 0.0
        tok_note = f" ({int(used_toks):,} tok)" if used_toks is not None else ""
        lines.append(f"  NVFP4 KV Pool     : {_bar(kv_pct)}{tok_note}")
        if mamba_usage is not None or mamba_used is not None:
            m_used = int(round(mamba_used)) if mamba_used is not None else None
            m_total = (
                int(round((mamba_used or 0.0) + mamba_avail))
                if (mamba_used is not None and mamba_avail is not None)
                else (int(round(mamba_used / mamba_usage)) if (mamba_used is not None and mamba_usage and mamba_usage > 0) else None)
            )
            m_pct = (
                (mamba_usage * 100.0)
                if mamba_usage is not None
                else ((100.0 * m_used / max(m_total or 1, 1)) if m_used is not None else 0.0)
            )
            if m_used is not None and m_total is not None and m_total > 0:
                m_note = f" ({m_used} / {m_total} slots)"
            elif m_used is not None:
                m_note = f" ({m_used} slots)"
            else:
                m_note = ""
            lines.append(f"  Mamba Slots       : {_bar(m_pct)}{m_note}")
        if cache_hit is not None:
            lines.append(f"  Prefix Cache Hit  : {_bar(cache_hit * 100.0)}")
    else:
        lines.append(
            f"  {c_yellow}Prometheus /metrics unavailable (start server with --enable-metrics to stream live stats).{c_reset}"
        )

    lines.append("")
    lines.append(f"{c_bold}  GPU TELEMETRY{c_reset}")
    if gpus:
        for g in gpus:
            vram_pct = (g["mem_used_mib"] / max(g["mem_total_mib"], 1.0)) * 100.0
            lines.append(
                f"  GPU {g['index']} · {g['name']}   "
                f"Util {g['util']:4.0f}%  |  Power {g['power_w']:5.1f}/{g['power_cap_w']:.0f} W  |  Temp {g['temp_c']:3.0f}°C"
            )
            lines.append(
                f"         VRAM : {_bar(vram_pct)} "
                f"({g['mem_used_mib'] / 1024.0:5.1f} / {g['mem_total_mib'] / 1024.0:5.1f} GiB)"
            )
    else:
        lines.append(f"  {c_dim}(No local nvidia-smi detected — pass --no-gpu for remote Colab/tunnel servers){c_reset}")

    lines.append("")
    lines.append(f"  {c_dim}Press Ctrl-C to exit  ·  github.com/Lesilva/quasar{c_reset}")
    return "\n".join(lines) + "\n"


def run_top(
    url: str = "http://127.0.0.1:30000",
    api_key: str | None = None,
    interval: float = 1.0,
    once: bool = False,
    no_gpu: bool = False,
) -> int:
    base = url.rstrip("/")
    history: deque[float] = deque(maxlen=40)
    ansi = sys.stdout.isatty() and not once

    try:
        while True:
            ok_health, _ = _http_get_text(f"{base}/health", api_key=api_key)
            ok_models, models_txt = _http_get_text(f"{base}/v1/models", api_key=api_key)
            model_id = "unknown"
            if ok_models:
                try:
                    items = json.loads(models_txt).get("data") or []
                    if items:
                        model_id = str(items[0].get("id") or "unknown")
                except Exception:
                    pass
            ok_metrics, metrics_txt = _http_get_text(f"{base}/metrics", api_key=api_key)
            metrics = parse_prometheus_metrics(metrics_txt) if ok_metrics else {}
            gen_tps = _first_metric(metrics, "sglang:gen_throughput", "sglang_gen_throughput")
            if gen_tps is not None:
                history.append(gen_tps)
            gpus = [] if no_gpu else _probe_gpus_smi()
            frame = render_top_frame(
                url=base,
                model_id=model_id,
                healthy=ok_health or ok_models,
                metrics=metrics,
                gpus=gpus,
                tps_history=history,
                ansi=ansi,
            )
            if ansi:
                sys.stdout.write("\033[2J\033[H" + frame)
                sys.stdout.flush()
            else:
                sys.stdout.write(frame)
                sys.stdout.flush()
            if once:
                return 0
            time.sleep(max(0.2, float(interval)))
    except KeyboardInterrupt:
        return 0
