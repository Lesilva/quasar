"""1-command Docker live model switcher (`quasar switch <preset>`).

Cleanly swaps the active Quasar Docker container between Qwen3.8, Qwen4-35B (NEXTN /
Adaptive DFlash2 / DMTP / 8M-12M KV), Day-0 Qwen4 Flash-Next, Gemma-4-26B, GLM-5-Flash,
DeepSeek-Flash, or custom checkpoints, waits for /health, and prints the ready-to-use
`quasar connect` command.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import time
import urllib.request
from typing import Any

from quasar.runtime.hardware import normalize_kv_cache_dtype

SWITCH_PRESETS: dict[str, dict[str, Any]] = {
    "qwen38": {
        "profile": "qwen38-512k",
        "served_name": "qwen38-flash-next",
        "spec_algo": "nextn",
        "adaptive_verify_widths": None,
        "mem_fraction_static": None,
    },
    "qwen38-flash-next": {
        "profile": "qwen38-512k",
        "served_name": "qwen38-flash-next",
        "spec_algo": "nextn",
        "adaptive_verify_widths": None,
        "mem_fraction_static": None,
    },
    "qwen38-dflash": {
        "profile": "qwen38-512k",
        "served_name": "qwen38-flash-next",
        "spec_algo": "dflash",
        "dflash_block_size": 8,
        "adaptive_verify_widths": "4,6,8",
        "mem_fraction_static": 0.940,
        "max_total_tokens": 1700000,
        "max_mamba_cache_size": 64,
        "max_running_requests": 16,
        "chunked_prefill_size": 4096,
    },
    "agent-venus-125b": {
        "profile": "agent-venus-125b",
        "served_name": "agent-venus-125b",
        "spec_algo": "nextn",
        "adaptive_verify_widths": None,
        "mem_fraction_static": None,
        "chunked_prefill_size": 4096,
        "prefill_cuda_graph_bs": "512,1024,2048,4096",
    },
    "agent-venus-125b-512k": {
        "profile": "agent-venus-125b-512k",
        "served_name": "agent-venus-125b",
        "spec_algo": "nextn",
        "adaptive_verify_widths": None,
        "mem_fraction_static": None,
        "chunked_prefill_size": 4096,
        "prefill_cuda_graph_bs": "512,1024,2048,4096",
    },
    "agent-venus-125b-dflash": {
        "profile": "agent-venus-125b",
        "served_name": "agent-venus-125b",
        "spec_algo": "dflash",
        "dflash_block_size": 8,
        "adaptive_verify_widths": "4,6,8",
        "mem_fraction_static": 0.940,
        "max_total_tokens": 1700000,
        "max_mamba_cache_size": 64,
        "max_running_requests": 16,
        "chunked_prefill_size": 4096,
        "prefill_cuda_graph_bs": "512,1024,2048,4096",
    },
    "agent-venus-35b": {
        "profile": "agent-venus-35b",
        "served_name": "agent-venus-35b",
        "spec_algo": "nextn",
        "adaptive_verify_widths": None,
        "mem_fraction_static": None,
    },
    "agent-venus-35b-8m": {
        "profile": "agent-venus-35b-8m",
        "served_name": "agent-venus-35b",
        "spec_algo": "nextn",
        "adaptive_verify_widths": None,
        "mem_fraction_static": None,
    },
    "qwen4-35b": {
        "profile": "qwen4-35b-1m",
        "served_name": "qwen4-35b-a3b",
        "spec_algo": "nextn",
        "adaptive_verify_widths": None,
        "mem_fraction_static": None,
    },
    "qwen4-35b-dflash": {
        "profile": "qwen4-35b-1m",
        "served_name": "qwen4-35b-a3b",
        "spec_algo": "dflash",
        "adaptive_verify_widths": "4,6,8",
        "mem_fraction_static": None,
    },
    "qwen4-35b-8m-dflash": {
        "profile": "qwen4-35b-8m",
        "served_name": "qwen4-35b-a3b",
        "spec_algo": "dflash",
        "adaptive_verify_widths": "4,6,8",
        "mem_fraction_static": None,
    },
    "qwen4-35b-12m-dflash": {
        "profile": "qwen4-35b-12m",
        "served_name": "qwen4-35b-a3b",
        "spec_algo": "dflash",
        "adaptive_verify_widths": "4,6,8",
        "mem_fraction_static": None,
    },
    "qwen4-35b-dmtp": {
        "profile": "qwen4-35b-1m",
        "served_name": "qwen4-35b-a3b",
        "spec_algo": "dflash",
        "adaptive_verify_widths": None,
        "mem_fraction_static": 0.85,
    },
    "qwen4-35b-8m": {
        "profile": "qwen4-35b-8m",
        "served_name": "qwen4-35b-a3b",
        "spec_algo": "nextn",
        "adaptive_verify_widths": None,
        "mem_fraction_static": None,
    },
    "qwen4-flash-next": {
        "profile": "qwen4-flash-next",
        "served_name": "qwen4-flash-next",
        "spec_algo": "nextn",
        "adaptive_verify_widths": None,
        "mem_fraction_static": None,
        "chunked_prefill_size": 4096,
    },
    "qwen4-flash-next-dflash": {
        "profile": "qwen4-flash-next",
        "served_name": "qwen4-flash-next",
        "spec_algo": "dflash",
        "dflash_block_size": 8,
        "adaptive_verify_widths": "4,6,8",
        "mem_fraction_static": None,
        "chunked_prefill_size": 4096,
    },
    "gemma4-26b": {
        "profile": "gemma4-26b",
        "served_name": "gemma4-26b-a4b",
        "spec_algo": "none",
        "adaptive_verify_widths": None,
        "mem_fraction_static": None,
    },
    "glm5-flash": {
        "profile": "glm5-flash",
        "served_name": "glm5-flash",
        "spec_algo": "none",
        "adaptive_verify_widths": None,
        "mem_fraction_static": None,
    },
    "deepseek-flash": {
        "profile": "deepseek-flash",
        "served_name": "deepseek-flash",
        "spec_algo": "none",
        "adaptive_verify_widths": None,
        "mem_fraction_static": None,
    },
    "mistral5-nano": {
        "profile": "mistral5-nano",
        "served_name": "nemochonk-nano",
        "spec_algo": "nextn",
        "adaptive_verify_widths": None,
        "mem_fraction_static": None,
        "chunked_prefill_size": 4096,
    },
    "nemochonk-nano": {
        "profile": "mistral5-nano",
        "served_name": "nemochonk-nano",
        "spec_algo": "nextn",
        "adaptive_verify_widths": None,
        "mem_fraction_static": None,
        "chunked_prefill_size": 4096,
    },
}


def build_switch_docker_cmd(
    *,
    preset: str,
    model_dir: str,
    image: str,
    container: str,
    port: int,
    cache_dir: str,
    draft_dir: str | None = None,
    token_map: str | None = None,
    gpu_tier: str = "auto",
    tp: int = 1,
    gpus: str | None = None,
    hicache_size: int | None = None,
    hicache_nvme: str | None = None,
    kv_cache_dtype: str | None = None,
    served_model_name: str | None = None,
    api_key: str | None = None,
    adaptive_verify_widths: str | None = None,
    mem_fraction_static: float | None = None,
    restart_policy: str = "unless-stopped",
    extra: list[str] | None = None,
) -> tuple[list[str], str]:
    if preset not in SWITCH_PRESETS:
        raise ValueError(f"Unknown switch preset {preset!r}; expected one of {tuple(SWITCH_PRESETS)}")
    cfg = SWITCH_PRESETS[preset]
    spec_algo = str(cfg["spec_algo"])
    if spec_algo == "dflash" and not draft_dir:
        raise ValueError(f"Preset {preset!r} requires --draft-dir <path-to-draft-checkpoint>.")

    served = served_model_name or str(cfg["served_name"])
    eff_gpus = gpus or ("all" if tp > 1 else "device=0")
    eff_widths = adaptive_verify_widths if adaptive_verify_widths is not None else cfg["adaptive_verify_widths"]
    eff_hicache_size = int(hicache_size or 0)
    if hicache_nvme and eff_hicache_size <= 0:
        eff_hicache_size = 20
    is_dmtp = preset == "qwen4-35b-dmtp" or (bool(draft_dir) and "dmtp" in str(draft_dir).lower())
    resolved_kv, _ = normalize_kv_cache_dtype(
        kv_cache_dtype,
        str(cfg["profile"]),
        hicache_size=eff_hicache_size,
        is_dmtp=is_dmtp,
    )
    skip_nvfp4_sizing = resolved_kv in ("fp8_e4m3", "fp8_e5m2", "bfloat16") and bool(cfg.get("max_total_tokens"))
    if mem_fraction_static is not None:
        eff_mem = mem_fraction_static
    elif skip_nvfp4_sizing:
        eff_mem = None
    else:
        eff_mem = cfg["mem_fraction_static"]

    docker_cmd = [
        "docker", "run", "-d",
        "--name", container,
        "--restart", restart_policy,
        "--gpus", eff_gpus,
        "--ipc=host",
        "-p", f"{port}:{port}",
        "-v", f"{os.path.abspath(model_dir)}:/models/nvfp4:ro",
        "-v", f"{os.path.abspath(cache_dir)}:/cache",
        "-e", "XDG_CACHE_HOME=/cache",
        "-e", "SGLANG_CACHE_DIR=/cache/sglang",
        "-e", "FLASHINFER_WORKSPACE_BASE=/cache/flashinfer",
        "-e", "TRITON_CACHE_DIR=/cache/triton",
        "-e", "TILELANG_CACHE_DIR=/cache/tilelang",
        "-e", "TORCH_EXTENSIONS_DIR=/cache/torch_extensions",
        "-e", "SGLANG_DG_CACHE_DIR=/cache/deepgemm",
    ]
    if draft_dir:
        docker_cmd += ["-v", f"{os.path.abspath(draft_dir)}:/models/draft:ro"]
    if token_map:
        docker_cmd += ["-v", f"{os.path.abspath(token_map)}:/experiment-maps/token-map.pt:ro"]
    if hicache_nvme:
        docker_cmd += ["-v", f"{os.path.abspath(hicache_nvme)}:/hicache-nvme"]

    docker_cmd += [
        image,
        "serve",
        "--profile", str(cfg["profile"]),
        "--gpu-tier", gpu_tier,
        "--tp", str(max(1, int(tp))),
        "--model-path", "/models/nvfp4",
        "--spec-algo", spec_algo,
        "--served-model-name", served,
        "--port", str(port),
    ]
    if draft_dir:
        docker_cmd += ["--draft-model-path", "/models/draft"]
    if token_map:
        docker_cmd += ["--token-map", "/experiment-maps/token-map.pt"]
    if hicache_size and hicache_size > 0:
        docker_cmd += ["--hicache-size", str(hicache_size)]
    if hicache_nvme:
        docker_cmd += ["--hicache-nvme", "/hicache-nvme"]
    if kv_cache_dtype is not None and kv_cache_dtype.strip():
        docker_cmd += ["--kv-cache-dtype", kv_cache_dtype.strip()]
    if cfg.get("dflash_block_size"):
        docker_cmd += ["--dflash-block-size", str(cfg["dflash_block_size"])]
    if cfg.get("max_total_tokens") and not skip_nvfp4_sizing:
        docker_cmd += ["--max-total-tokens", str(cfg["max_total_tokens"])]
    if cfg.get("max_mamba_cache_size"):
        docker_cmd += ["--max-mamba-cache-size", str(cfg["max_mamba_cache_size"])]
    if cfg.get("max_running_requests"):
        docker_cmd += ["--max-running-requests", str(cfg["max_running_requests"])]
    if cfg.get("chunked_prefill_size"):
        cps = str(cfg["chunked_prefill_size"])
        pgb = str(cfg.get("prefill_cuda_graph_bs") or cps)
        docker_cmd += ["--chunked-prefill-size", cps, "--prefill-cuda-graph-bs", pgb]
    if api_key:
        docker_cmd += ["--api-key", api_key]
    if eff_widths:
        docker_cmd += ["--adaptive-verify-widths", str(eff_widths)]
    if eff_mem is not None:
        docker_cmd += ["--mem-fraction-static", str(eff_mem)]
    if extra:
        clean_extra = extra[1:] if extra and extra[0] == "--" else extra
        if clean_extra:
            docker_cmd += ["--", *clean_extra]
    return docker_cmd, served


def run_switch(
    *,
    preset: str,
    model_dir: str,
    image: str = "ghcr.io/lesilva/quasar:latest",
    container: str = "quasar-active",
    port: int = 30000,
    cache_dir: str = "/var/cache/quasar",
    draft_dir: str | None = None,
    token_map: str | None = None,
    gpu_tier: str = "auto",
    tp: int = 1,
    gpus: str | None = None,
    hicache_size: int | None = None,
    hicache_nvme: str | None = None,
    kv_cache_dtype: str | None = None,
    served_model_name: str | None = None,
    api_key: str | None = None,
    adaptive_verify_widths: str | None = None,
    mem_fraction_static: float | None = None,
    restart_policy: str = "unless-stopped",
    wait_timeout: int = 300,
    no_wait: bool = False,
    dry_run: bool = False,
    extra: list[str] | None = None,
) -> int:
    try:
        docker_cmd, served = build_switch_docker_cmd(
            preset=preset,
            model_dir=model_dir,
            image=image,
            container=container,
            port=port,
            cache_dir=cache_dir,
            draft_dir=draft_dir,
            token_map=token_map,
            gpu_tier=gpu_tier,
            tp=tp,
            gpus=gpus,
            hicache_size=hicache_size,
            hicache_nvme=hicache_nvme,
            kv_cache_dtype=kv_cache_dtype,
            served_model_name=served_model_name,
            api_key=api_key,
            adaptive_verify_widths=adaptive_verify_widths,
            mem_fraction_static=mem_fraction_static,
            restart_policy=restart_policy,
            extra=extra,
        )
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    print(f"[quasar switch] Preset: {preset} -> container={container} model={served} port={port}")
    print("[quasar switch] Stop/replace command: docker rm -f", shlex.quote(container))
    print("[quasar switch] Launch command:", " ".join(shlex.quote(x) for x in docker_cmd))
    if dry_run:
        return 0

    subprocess.run(["docker", "rm", "-f", container], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rc = subprocess.call(docker_cmd)
    if rc != 0:
        print(f"[quasar switch] ERROR: docker run failed with exit code {rc}")
        return rc

    if no_wait:
        print(f"[quasar switch] Started {container} (skipping /health wait).")
        return 0

    url = f"http://127.0.0.1:{port}"
    print(f"[quasar switch] Waiting up to {wait_timeout}s for {url}/health ...")
    t0 = time.monotonic()
    hdrs = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    while time.monotonic() - t0 < wait_timeout:
        st = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Status}}", container],
            text=True,
            capture_output=True,
        ).stdout.strip()
        if st not in ("running", "created", "restarting"):
            print(f"[quasar switch] ERROR: container {container} exited early (status={st}). Run `docker logs {container}`.")
            return 1
        try:
            req = urllib.request.Request(f"{url}/health", headers=hdrs)
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    dt = int(time.monotonic() - t0)
                    print(f"[quasar switch] READY in {dt}s! Active model: {served} @ {url}")
                    print(f"[quasar switch] Connect Claude Code: quasar connect claude-code --url {url} --model {served}")
                    return 0
        except Exception:
            pass
        time.sleep(2)

    print(f"[quasar switch] TIMEOUT after {wait_timeout}s waiting for {url}/health.")
    return 1
