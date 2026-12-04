"""Quasar CLI (`quasar info | build-kernels | verify | serve`)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from quasar import TARGET_ARCH, UPSTREAM_SGLANG_REF, __version__


def cmd_info(_args: argparse.Namespace) -> int:
    print(f"Quasar v{__version__}")
    print(f"  Target GPU arch     : {TARGET_ARCH} (RTX PRO 6000 Blackwell 96 GB)")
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


def cmd_build_kernels(_args: argparse.Namespace) -> int:
    csrc_build = os.path.join(os.path.dirname(__file__), "..", "csrc", "build.py")
    csrc_build = os.path.abspath(csrc_build)
    print(f"[quasar] Building SM120 native CUDA kernels via {csrc_build} ...")
    return subprocess.call([sys.executable, csrc_build])


def cmd_serve(args: argparse.Namespace) -> int:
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
        "--quantization",
        "modelopt_fp4",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        args.kv_cache_dtype,
        "--qsa-indexer-dtype",
        args.qsa_indexer_dtype,
        "--speculative-draft-kv-cache-dtype",
        "fp8_e4m3",
        "--max-total-tokens",
        str(args.max_total_tokens),
        "--mem-fraction-static",
        str(args.mem_fraction_static),
        "--context-length",
        str(args.context_length),
        "--page-size",
        "64",
        "--max-running-requests",
        str(args.max_running_requests),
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
        "64",
        "--hybrid-cache-checkpoints-level",
        "3",
        "--mamba-track-interval",
        "64",
        "--enable-linear-replayssm-spec",
        "--linear-attn-decode-backend",
        "flashinfer",
        "--linear-attn-prefill-backend",
        "flashinfer",
        "--ple-offload-embedding",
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
        "--speculative-use-rejection-sampling",
        "--cuda-graph-bs-decode",
        "1", "2", "3", "4", "5", "6", "8", "12", "16",
        *(
            ["--cuda-graph-bs-prefill", *[str(b) for b in args.prefill_cuda_graph_bs]]
            if args.prefill_cuda_graph_bs
            else ["--disable-prefill-cuda-graph"]
        ),
        "--reasoning-parser",
        "qwen3",
        "--tool-call-parser",
        "qwen3_coder",
        *args.extra,
    ]
    print("[quasar] Launching:", " ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.call(cmd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quasar", description="Quasar SM120 LLM Runtime CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Print Quasar build and environment info")
    p_info.set_defaults(func=cmd_info)

    p_build = sub.add_parser("build-kernels", help="AOT-compile SM120 CUDA kernels (qf_moe + qf_moe_tc)")
    p_build.set_defaults(func=cmd_build_kernels)

    p_serve = sub.add_parser("serve", help="Launch Quasar server with RTX PRO 6000 96 GB defaults")
    p_serve.add_argument("--model-path", required=True)
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=30000)
    p_serve.add_argument("--kv-cache-dtype", default="nvfp4")
    p_serve.add_argument(
        "--qsa-indexer-dtype",
        choices=("auto", "bfloat16", "fp8_e4m3"),
        default="auto",
        help="QSA compressed indexer dtype (SM120 supports bfloat16 and fp8_e4m3 in Quasar v0.4.0+).",
    )
    p_serve.add_argument("--max-total-tokens", type=int, default=1650000)
    p_serve.add_argument("--mem-fraction-static", type=float, default=0.95)
    p_serve.add_argument("--context-length", type=int, default=524288)
    p_serve.add_argument("--max-running-requests", type=int, default=16)
    p_serve.add_argument("--chunked-prefill-size", type=int, default=2048)
    p_serve.add_argument(
        "--prefill-cuda-graph-bs",
        type=int,
        nargs="+",
        default=[2048],
        help="Prefill CUDA graph batch sizes (default: [2048]); pass empty / --disable-prefill-cuda-graph in extra to disable.",
    )
    p_serve.add_argument("--dry-run", action="store_true")
    p_serve.add_argument("extra", nargs=argparse.REMAINDER)
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
