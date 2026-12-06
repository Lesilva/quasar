"""Quasar CLI (`quasar info | doctor | build-kernels | serve | bench`)."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys

from quasar import TARGET_ARCH, UPSTREAM_SGLANG_REF, __version__
from quasar.runtime.hardware import (
    GPU_TIER_CHOICES,
    detect_hardware,
    recommend_profile_plan,
    run_doctor,
)

_QWEN38_YARN_OVERRIDE = (
    '{"text_config":{"rope_parameters":{"mrope_interleaved":true,'
    '"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,'
    '"partial_rotary_factor":0.25,"factor":2.0,"original_max_position_embeddings":262144}}}'
)

_PROFILE_ALIASES = {
    "auto": "auto",
    "qwen38": "qwen38-512k",
    "qwen38-512k": "qwen38-512k",
    "qwen4": "qwen4-35b-1m",
    "qwen4-35b": "qwen4-35b-1m",
    "qwen4-35b-1m": "qwen4-35b-1m",
    "qwen4-8m": "qwen4-35b-8m",
    "qwen4-35b-8m": "qwen4-35b-8m",
}


def detect_profile(model_path: str) -> str:
    """Auto-detect Quasar model profile from <model_path>/config.json."""
    cfg_path = os.path.join(model_path, "config.json")
    try:
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        return "qwen38-512k"
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    model_types = {
        str(cfg.get("model_type") or "").lower(),
        str(text_cfg.get("model_type") or "").lower(),
    }
    archs = {str(a).lower() for a in (cfg.get("architectures") or ())}
    if (
        model_types & {"qwen4_moe", "qwen4_moe_text", "qwen4"}
        or archs & {"qwen4moeforconditionalgeneration", "qwen4forconditionalgeneration"}
        or text_cfg.get("hidden_size") == 2048
        or int(text_cfg.get("max_position_embeddings") or 0) >= 1048576
    ):
        return "qwen4-35b-1m"
    return "qwen38-512k"


def cmd_info(_args: argparse.Namespace) -> int:
    hw = detect_hardware()
    print(f"Quasar v{__version__}")
    print(f"  Target GPU arch     : {TARGET_ARCH} (Blackwell SM12x: PRO 6000/6000D/5000, RTX 5090, GB10)")
    if hw.primary is not None:
        mode = "simulated" if hw.simulated else "live"
        print(
            f"  Detected GPU ({mode:9s}): {len(hw.gpus)}x {hw.primary.name} "
            f"({hw.primary.vram_gib:.1f} GiB, {hw.primary.cc_str}, tier={hw.tier})"
        )
    print(f"  Upstream SGLang ref : {UPSTREAM_SGLANG_REF}")
    for mod_name in ("torch", "triton", "flashinfer", "tilelang", "sglang"):
        try:
            m = __import__(mod_name)
            extra = ""
            if mod_name == "torch" and getattr(m, "version", None):
                extra = f" (cuda={m.version.cuda})"
            print(f"  {mod_name:19s} : {getattr(m, '__version__', 'installed')}{extra}")
        except Exception:
            print(f"  {mod_name:19s} : not installed")
    active = {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith(("QUASAR_", "QWEN_", "QFUSE_", "SGLANG_QSA_", "SGLANG_CHUNKED_"))
    }
    if active:
        print("  Active feature flags:")
        for k, v in active.items():
            print(f"    {k}={v}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    return run_doctor(gpu_tier=args.gpu_tier, tp_size=args.tp)


def cmd_build_kernels(_args: argparse.Namespace) -> int:
    csrc_build = os.path.join(os.path.dirname(__file__), "..", "csrc", "build.py")
    csrc_build = os.path.abspath(csrc_build)
    print(f"[quasar] Building SM120 native CUDA kernels via {csrc_build} ...")
    return subprocess.call([sys.executable, csrc_build])


def _has_nvcc_ge_128() -> bool:
    """Return True if nvcc >= 12.8 is available for SM120 JIT CUDA kernels."""
    try:
        out = subprocess.check_output(["nvcc", "--version"], text=True, stderr=subprocess.DEVNULL, timeout=5)
        m = re.search(r"release\s+(\d+)\.(\d+)", out)
        if m:
            return (int(m.group(1)), int(m.group(2))) >= (12, 8)
    except Exception:
        pass
    return False


def _build_native_runtime_env(hw) -> dict[str, str]:
    """Populate Quasar SM12x production defaults for native (Colab / bare-metal) launches.

    Every variable uses setdefault so explicit user environment overrides always win.
    """
    env = dict(os.environ)
    defaults = {
        "QUASAR_MOE": "1",
        "QUASAR_MOE_MAX_T": "8",
        "QUASAR_MOE_TC_MIN_T": "9",
        "QUASAR_MOE_TC_MAX_T": "64",
        "QUASAR_PREFILL_HC_FP8": "1",
        "QUASAR_REASONING_EOS_GUARD": "1",
        "QUASAR_ONLINE_FP8": "1",
        "QUASAR_WIDE_LMHEAD": "1",
        "QUASAR_WIDE_FP8LIN": "1",
        "QUASAR_HC_WIDE": "1",
        "QUASAR_HC_BOUNDARY": "1",
        "QUASAR_MC_TOPK": "1",
        "QUASAR_FUSED_DRAFT_SAMPLE": "0",
        "QUASAR_QSA_NVFP4_KV": "1",
        "QUASAR_QSA_INPLACE_FP4_DECODE": "1",
        "QUASAR_TINY_ROUTER": "1",
        "SGLANG_QSA_NVFP4_KV": "1",
        "SGLANG_FP8_W8A16_GEMV": "1",
        "SGLANG_SM120_ONLINE_MXFP8": "true",
        "SGLANG_TRITON_PDL": "1",
        "FLASHINFER_GDN_FP16_ACCUM_MMA": "1",
        "FLASHINFER_GDN_WY_STRIDED_QKV": "1",
        "SGLANG_QSA_META_PAGE_PARALLEL": "1",
        "SGLANG_OPT_GDN_FLASHINFER_PREFILL_FUSION": "0",
        "SGLANG_OPT_GDN_REPLAYSSM_TILED_COMMIT": "1",
        "SGLANG_OPT_GDN_REPLAYSSM_COMMIT_ROWS": "1",
        "SGLANG_OPT_SPEC_VERIFY_FUSION": "1",
        "SGLANG_OPT_DFLASH_AUX_GRAPH": "1",
        "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    # JIT CUDA kernels (sparse_gqa_prefill_sm120, gdn_verify_conv) need nvcc >= 12.8 on SM12x.
    jit_ok = "1" if (hw.is_sm12x and _has_nvcc_ge_128()) else "0"
    defaults["QUASAR_SM120_SPARSE_PREFILL"] = jit_ok
    defaults["SGLANG_OPT_GDN_VERIFY_CONV_CUDA"] = jit_ok
    for k, v in defaults.items():
        env.setdefault(k, v)

    # Ensure bundled PyTorch cu13 libcudart.so.13 is discoverable on hosts without /usr/local/cuda 13.
    venv_cu13 = glob.glob(os.path.join(sys.prefix, "lib", "python*", "site-packages", "nvidia", "cu13", "lib"))
    if venv_cu13:
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        if venv_cu13[0] not in cur_ld.split(":"):
            env["LD_LIBRARY_PATH"] = f"{venv_cu13[0]}:{cur_ld}" if cur_ld else venv_cu13[0]
    return env


def cmd_serve(args: argparse.Namespace) -> int:
    requested = _PROFILE_ALIASES[args.profile]
    profile = detect_profile(args.model_path) if requested == "auto" else requested
    tp_size = max(1, int(args.tp))
    hw = detect_hardware(gpu_tier=args.gpu_tier, tp_size=tp_size)
    plan = recommend_profile_plan(profile, hw)
    for w in plan.warnings:
        print(f"[quasar] WARN: {w}", file=sys.stderr)

    context_length = args.context_length if args.context_length is not None else plan.context_length
    max_total_tokens = args.max_total_tokens if args.max_total_tokens is not None else plan.max_total_tokens
    mem_fraction_static = (
        args.mem_fraction_static if args.mem_fraction_static is not None else plan.mem_fraction_static
    )
    max_mamba_cache_size = (
        args.max_mamba_cache_size if args.max_mamba_cache_size is not None else plan.max_mamba_cache_size
    )
    max_running_requests = (
        args.max_running_requests if args.max_running_requests is not None else plan.max_running_requests
    )
    mamba_max_states_per_path = None
    ple_offload = plan.ple_offload if args.ple_resident is None else (not args.ple_resident)
    ple_offload_token_embedding = (
        plan.ple_offload_token_embedding
        if args.ple_offload_token_embedding is None
        else args.ple_offload_token_embedding
    )
    hicache_size = args.hicache_size
    trust_remote_code = args.trust_remote_code or (profile in ("qwen4-35b-1m", "qwen4-35b-8m"))
    spec_algo = args.spec_algo
    dflash_block_size = args.dflash_block_size if args.dflash_block_size is not None else plan.dflash_block_size
    extra = list(args.extra[1:] if args.extra and args.extra[0] == "--" else args.extra)
    if args.served_model_name and "--served-model-name" not in extra:
        extra.extend(["--served-model-name", args.served_model_name])
    if args.api_key and "--api-key" not in extra:
        extra.extend(["--api-key", args.api_key])
    if args.token_map and "--speculative-token-map" not in extra:
        extra.extend(["--speculative-token-map", args.token_map])
    if profile == "qwen38-512k" and context_length > 262144 and "--json-model-override-args" not in extra:
        extra.extend(["--json-model-override-args", _QWEN38_YARN_OVERRIDE])

    if spec_algo == "dflash":
        if not args.draft_model_path:
            raise SystemExit("ERROR: --spec-algo dflash requires --draft-model-path")
        draft_kv_dtype = args.draft_kv_cache_dtype or "bf16"
        spec_flags = [
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            args.draft_model_path,
            "--speculative-num-draft-tokens",
            str(dflash_block_size),
            "--speculative-dflash-block-size",
            str(dflash_block_size),
            "--speculative-draft-model-quantization",
            "unquant",
            "--speculative-draft-kv-cache-dtype",
            draft_kv_dtype,
            "--speculative-use-block-verification",
        ]
    elif spec_algo == "none":
        spec_flags = []
    else:
        draft_kv_dtype = args.draft_kv_cache_dtype
        if draft_kv_dtype is None:
            draft_kv_dtype = "inherit" if (args.kv_cache_dtype == "nvfp4" or (hicache_size and hicache_size > 0)) else "fp8_e4m3"
        draft_kv_flags = (
            []
            if draft_kv_dtype == "inherit"
            else ["--speculative-draft-kv-cache-dtype", draft_kv_dtype]
        )
        spec_flags = [
            "--speculative-algorithm",
            "NEXTN",
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
            "--speculative-draft-model-quantization",
            "unquant",
            *draft_kv_flags,
            "--speculative-use-rejection-sampling",
        ]

    hicache_flags: list[str] = []
    if hicache_size and hicache_size > 0 and "--enable-hierarchical-cache" not in extra:
        hicache_flags = [
            "--enable-hierarchical-cache",
            "--hicache-size",
            str(hicache_size),
            "--hicache-write-policy",
            "write_through",
        ]

    print(
        f"[quasar] Resolved profile: {profile} (requested={args.profile}, "
        f"gpu_tier={hw.tier}, tp={tp_size}, eff_vram={hw.total_vram_gib:.1f}GiB, "
        f"spec={spec_algo}{f':{dflash_block_size}' if spec_algo == 'dflash' else ''}, "
        f"ctx={context_length}, max_tokens={max_total_tokens}, "
        f"mem={mem_fraction_static}, mamba={max_mamba_cache_size}, max_req={max_running_requests}, "
        f"ple_offload={ple_offload}, token_embed_offload={ple_offload_token_embedding}, "
        f"hicache_gb={hicache_size or 0})"
    )
    decode_bs = [str(b) for b in (1, 2, 3, 4, 5, 6, 8, 12, 16) if b <= max_running_requests]
    if str(max_running_requests) not in decode_bs:
        decode_bs.append(str(max_running_requests))
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        args.model_path,
        "--host",
        args.host,
        "--port",
        str(args.port),
        *(["--tp", str(tp_size)] if tp_size > 1 else []),
        *(["--trust-remote-code"] if trust_remote_code else []),
        "--quantization",
        "modelopt_fp4",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        args.kv_cache_dtype,
        "--qsa-indexer-dtype",
        args.qsa_indexer_dtype,
        "--max-total-tokens",
        str(max_total_tokens),
        "--mem-fraction-static",
        str(mem_fraction_static),
        "--context-length",
        str(context_length),
        "--page-size",
        "64",
        "--max-running-requests",
        str(max_running_requests),
        "--chunked-prefill-size",
        str(args.chunked_prefill_size),
        "--schedule-policy",
        "shortest-prefill-first",
        "--prefill-decode-interval",
        "1",
        "--mamba-radix-cache-strategy",
        "extra_buffer_lazy",
        "--mamba-ssm-dtype",
        "bfloat16",
        "--max-mamba-cache-size",
        str(max_mamba_cache_size),
        *(
            ["--mamba-max-states-per-path", str(mamba_max_states_per_path)]
            if mamba_max_states_per_path is not None and "--mamba-max-states-per-path" not in extra
            else []
        ),
        "--hybrid-cache-checkpoints-level",
        "3",
        "--mamba-track-interval",
        "64",
        "--enable-linear-replayssm-spec",
        "--linear-attn-decode-backend",
        "flashinfer",
        "--linear-attn-prefill-backend",
        "flashinfer",
        *(["--ple-offload-embedding"] if ple_offload else []),
        *(["--ple-offload-token-embedding"] if ple_offload_token_embedding else []),
        *hicache_flags,
        *spec_flags,
        "--cuda-graph-bs-decode",
        *decode_bs,
        *(
            ["--cuda-graph-bs-prefill", *[str(b) for b in args.prefill_cuda_graph_bs]]
            if args.prefill_cuda_graph_bs
            else ["--disable-prefill-cuda-graph"]
        ),
        "--reasoning-parser",
        "qwen3",
        "--tool-call-parser",
        "qwen3_coder",
        *extra,
    ]
    runtime_env = _build_native_runtime_env(hw)
    print("[quasar] Launching:", " ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.call(cmd, env=runtime_env)


def cmd_bench(args: argparse.Namespace) -> int:
    from quasar.runtime.bench import run_bench_suite

    return run_bench_suite(
        url=args.url,
        model=args.model,
        suite=args.suite,
        max_tokens=args.max_tokens,
        needle_tokens=args.needle_tokens,
        out_path=args.out,
        compare_path=args.compare,
        candidate_path=args.candidate,
        max_regression_pct=args.max_regression_pct,
        min_gain_pct=args.min_gain_pct,
        api_key=args.api_key,
        dry_run=args.dry_run,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quasar", description="Quasar SM120 LLM Runtime CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Print Quasar build and environment info")
    p_info.set_defaults(func=cmd_info)

    p_doc = sub.add_parser("doctor", help="Inspect GPU hardware/SM12x readiness and recommend serving profiles")
    p_doc.add_argument(
        "--gpu-tier",
        choices=GPU_TIER_CHOICES,
        default="auto",
        help="GPU tier to inspect or simulate (default: auto live probe).",
    )
    p_doc.add_argument("--tp", type=int, default=1, help="Tensor-parallel GPU count to plan for (default: 1)")
    p_doc.set_defaults(func=cmd_doctor)

    p_build = sub.add_parser("build-kernels", help="AOT-compile SM12x CUDA kernels (qf_moe + qf_moe_tc)")
    p_build.set_defaults(func=cmd_build_kernels)

    p_serve = sub.add_parser("serve", help="Launch Quasar server with hardware-aware SM12x defaults")
    p_serve.add_argument(
        "--profile",
        choices=tuple(_PROFILE_ALIASES.keys()),
        default="auto",
        help="Model profile: auto (inspect config.json), qwen38 / qwen38-512k, qwen4 / qwen4-35b / qwen4-35b-1m, or qwen4-8m / qwen4-35b-8m.",
    )
    p_serve.add_argument(
        "--gpu-tier",
        choices=GPU_TIER_CHOICES,
        default="auto",
        help="Auto-size memory/PLE/Mamba defaults for detected GPU or explicit tier (96g=PRO 6000, 84g=PRO 6000D, 72g/48g=PRO 5000, 32g=RTX 5090, uma128g=GB10).",
    )
    p_serve.add_argument("--tp", type=int, default=1, help="Tensor-parallel GPU count (default: 1)")
    p_serve.add_argument("--model-path", required=True)
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=30000)
    p_serve.add_argument("--kv-cache-dtype", default="nvfp4")
    p_serve.add_argument(
        "--qsa-indexer-dtype",
        choices=("auto", "bfloat16", "fp8_e4m3"),
        default="fp8_e4m3",
        help="QSA compressed indexer dtype (SM120 defaults to fp8_e4m3 in Quasar v0.4.0+).",
    )
    p_serve.add_argument("--max-total-tokens", type=int, default=None)
    p_serve.add_argument("--mem-fraction-static", type=float, default=None)
    p_serve.add_argument("--max-mamba-cache-size", type=int, default=None)
    p_serve.add_argument("--context-length", type=int, default=None)
    p_serve.add_argument(
        "--ple-resident",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep PLE embedding resident on GPU (default: off for qwen38-512k, on for qwen4-35b-1m).",
    )
    p_serve.add_argument(
        "--ple-offload-token-embedding",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Offload Qwen4-Exp BF16 embed_tokens (1.184 GiB) to pinned host RAM (default: on for qwen38-512k, off for qwen4-35b).",
    )
    p_serve.add_argument(
        "--hicache-size",
        type=int,
        default=None,
        help="Optional L2 Host-RAM HiCache size in GB for NVFP4 KV cache offload (e.g. 16 or 48).",
    )
    p_serve.add_argument(
        "--draft-kv-cache-dtype",
        default=None,
        help="Optional override for speculative draft KV cache dtype (default: fp8_e4m3 for nextn, bf16 for dflash).",
    )
    p_serve.add_argument("--trust-remote-code", action="store_true", default=False)
    p_serve.add_argument(
        "--spec-algo",
        choices=("nextn", "dflash", "none"),
        default="nextn",
        help="Speculative decoding algorithm: nextn (built-in 3-step MTP), dflash (DFlash2 parallel block diffusion), or none.",
    )
    p_serve.add_argument("--draft-model-path", default=None, help="Draft checkpoint path when --spec-algo dflash")
    p_serve.add_argument("--dflash-block-size", type=int, default=None, help="DFlash2 block size (default: 8 for qwen4-35b, 4 for qwen38)")
    p_serve.add_argument("--max-running-requests", type=int, default=None)
    p_serve.add_argument("--chunked-prefill-size", type=int, default=2048)
    p_serve.add_argument(
        "--prefill-cuda-graph-bs",
        type=int,
        nargs="+",
        default=[2048],
        help="Prefill CUDA graph batch sizes (default: [2048]); pass empty / --disable-prefill-cuda-graph in extra to disable.",
    )
    p_serve.add_argument("--served-model-name", default=None, help="Exposed OpenAI/Anthropic model ID (e.g. qwen4-35b-a3b or qwen38-flash-next)")
    p_serve.add_argument("--api-key", default=None, help="Optional Bearer API key required for HTTP endpoints (recommended for Colab tunnels)")
    p_serve.add_argument("--token-map", default=None, help="Optional FR-Spec 96K hot-vocab .pt token map path")
    p_serve.add_argument("--dry-run", action="store_true")
    p_serve.add_argument("extra", nargs=argparse.REMAINDER)
    p_serve.set_defaults(func=cmd_serve)

    p_bench = sub.add_parser("bench", help="Run built-in Quasar functional + throughput + needle benchmark suite")
    p_bench.add_argument("--url", default="http://127.0.0.1:30000", help="Server base URL")
    p_bench.add_argument("--model", default="auto", help="Model ID or 'auto' to query /v1/models")
    p_bench.add_argument("--suite", choices=("quick", "full", "long"), default="quick", help="Benchmark suite depth")
    p_bench.add_argument("--max-tokens", type=int, default=256, help="Max completion tokens for concurrency sweeps")
    p_bench.add_argument("--needle-tokens", type=int, default=None, help="Optional extra long-context needle length (e.g. 845000)")
    p_bench.add_argument("--out", default=None, help="Optional output JSON report path")
    p_bench.add_argument("--compare", default=None, help="Baseline JSON report path for automated A/B diff & regression gating")
    p_bench.add_argument("--candidate", default=None, help="Optional existing candidate JSON report path (offline diff with --compare)")
    p_bench.add_argument("--max-regression-pct", type=float, default=5.0, help="Fail A/B gate if any single throughput metric regresses more than this percent (default: 5.0)")
    p_bench.add_argument("--min-gain-pct", type=float, default=0.0, help="Fail A/B gate if geometric-mean gain is below this percent (default: 0.0; use 3.0 for feature adoption bar)")
    p_bench.add_argument("--api-key", default=None, help="Optional Bearer / x-api-key token for authenticated servers")
    p_bench.add_argument("--dry-run", action="store_true", help="Print planned suite without sending HTTP requests")
    p_bench.set_defaults(func=cmd_bench)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
