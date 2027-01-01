"""Quasar CLI (`quasar info | doctor | run | serve | switch | connect | top | bench | eval-kl | regress | card | build-kernels`)."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys

from quasar import TARGET_ARCH, UPSTREAM_SGLANG_REF, __version__
from quasar.runtime.connect import CLIENT_CHOICES
from quasar.runtime.hardware import (
    GPU_TIER_CHOICES,
    detect_hardware,
    detect_model_family,
    normalize_kv_cache_dtype,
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
    "generic": "generic",
    "qwen4-generic": "qwen4-generic",
    "qwen38": "qwen38-512k",
    "qwen38-512k": "qwen38-512k",
    "agent-venus": "agent-venus-125b",
    "agent-venus-125b": "agent-venus-125b",
    "agent-venus-125b-256k": "agent-venus-125b",
    "agent-venus-125b-512k": "agent-venus-125b-512k",
    "agent-venus-125b-high-kv": "agent-venus-125b-high-kv",
    "venus-125b": "agent-venus-125b",
    "venus-125b-high-kv": "agent-venus-125b-high-kv",
    "agent-venus-35b": "agent-venus-35b",
    "agent-venus-35b-1m": "agent-venus-35b",
    "agent-venus-35b-8m": "agent-venus-35b-8m",
    "venus-35b": "agent-venus-35b",
    "qwen4-flash-next": "qwen4-flash-next",
    "qwen4": "qwen4-35b-1m",
    "qwen4-35b": "qwen4-35b-1m",
    "qwen4-35b-1m": "qwen4-35b-1m",
    "qwen4-8m": "qwen4-35b-8m",
    "qwen4-35b-8m": "qwen4-35b-8m",
    "qwen4-12m": "qwen4-35b-12m",
    "qwen4-35b-12m": "qwen4-35b-12m",
    "mistral5": "mistral5-nano",
    "mistral5-nano": "mistral5-nano",
    "nemochonk": "mistral5-nano",
    "nemochonk-nano": "mistral5-nano",
    "gemma4": "gemma4-26b",
    "gemma4-26b": "gemma4-26b",
    "glm5": "glm5-flash",
    "glm5-flash": "glm5-flash",
    "deepseek": "deepseek-flash",
    "deepseek-flash": "deepseek-flash",
}

_RUN_CATALOG: dict[str, dict[str, object]] = {
    "qwen4-35b": {
        "repo": "RadixArk/Qwen4-35B-A3B-NVFP4",
        "profile": "qwen4-35b-1m",
        "served_name": "qwen4-35b-a3b",
        "spec_algo": "nextn",
        "draft_repo": None,
        "dflash_block_size": None,
    },
    "qwen4-35b-dflash": {
        "repo": "RadixArk/Qwen4-35B-A3B-NVFP4",
        "profile": "qwen4-35b-1m",
        "served_name": "qwen4-35b-a3b",
        "spec_algo": "dflash",
        "draft_repo": "RadixArk/Qwen4-35B-A3B-Dflash2",
        "dflash_block_size": 8,
        "adaptive_verify_widths": "4,6,8",
        "mem_fraction_static": None,
    },
    "qwen4-35b-8m-dflash": {
        "repo": "RadixArk/Qwen4-35B-A3B-NVFP4",
        "profile": "qwen4-35b-8m",
        "served_name": "qwen4-35b-a3b",
        "spec_algo": "dflash",
        "draft_repo": "RadixArk/Qwen4-35B-A3B-Dflash2",
        "dflash_block_size": 8,
        "adaptive_verify_widths": "4,6,8",
        "mem_fraction_static": None,
    },
    "qwen4-35b-dmtp": {
        "repo": "RadixArk/Qwen4-35B-A3B-NVFP4",
        "profile": "qwen4-35b-1m",
        "served_name": "qwen4-35b-a3b",
        "spec_algo": "dflash",
        "draft_repo": "Piggy12/Qwen4-35B-A3B-dmtp",
        "dflash_block_size": 8,
        "adaptive_verify_widths": None,
        "mem_fraction_static": 0.85,
    },
    "qwen4-35b-8m": {
        "repo": "RadixArk/Qwen4-35B-A3B-NVFP4",
        "profile": "qwen4-35b-8m",
        "served_name": "qwen4-35b-a3b",
        "spec_algo": "nextn",
        "draft_repo": None,
        "dflash_block_size": None,
    },
    "qwen38": {
        "repo": "nvidia/Qwen3.8-Flash-Next-NVFP4",
        "profile": "qwen38-512k",
        "served_name": "qwen38-flash-next",
        "spec_algo": "nextn",
        "draft_repo": None,
        "dflash_block_size": None,
    },
    "qwen38-flash-next": {
        "repo": "nvidia/Qwen3.8-Flash-Next-NVFP4",
        "profile": "qwen38-512k",
        "served_name": "qwen38-flash-next",
        "spec_algo": "nextn",
        "draft_repo": None,
        "dflash_block_size": None,
    },
    "agent-venus-125b": {
        "repo": "wzy2786/Agent-Venus-125BA6B-NVFP4",
        "profile": "agent-venus-125b",
        "served_name": "agent-venus-125b",
        "spec_algo": "nextn",
        "draft_repo": None,
        "dflash_block_size": None,
    },
    "agent-venus-125b-512k": {
        "repo": "wzy2786/Agent-Venus-125BA6B-NVFP4",
        "profile": "agent-venus-125b-512k",
        "served_name": "agent-venus-125b",
        "spec_algo": "nextn",
        "draft_repo": None,
        "dflash_block_size": None,
    },
    "agent-venus-125b-high-kv": {
        "repo": "wzy2786/Agent-Venus-125BA6B-NVFP4",
        "profile": "agent-venus-125b-high-kv",
        "served_name": "agent-venus-125b",
        "spec_algo": "nextn",
        "draft_repo": None,
        "dflash_block_size": None,
    },
    "agent-venus-35b": {
        "repo": "IteraCompute/Agent-Venus-35BA3B-NVFP4",
        "profile": "agent-venus-35b",
        "served_name": "agent-venus-35b",
        "spec_algo": "nextn",
        "draft_repo": None,
        "dflash_block_size": None,
    },
    "agent-venus-35b-8m": {
        "repo": "IteraCompute/Agent-Venus-35BA3B-NVFP4",
        "profile": "agent-venus-35b-8m",
        "served_name": "agent-venus-35b",
        "spec_algo": "nextn",
        "draft_repo": None,
        "dflash_block_size": None,
    },
    "mistral5-nano": {
        "repo": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "profile": "mistral5-nano",
        "served_name": "nemochonk-nano",
        "spec_algo": "nextn",
        "draft_repo": None,
        "dflash_block_size": None,
    },
    "nemochonk-nano": {
        "repo": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "profile": "mistral5-nano",
        "served_name": "nemochonk-nano",
        "spec_algo": "nextn",
        "draft_repo": None,
        "dflash_block_size": None,
    },
}


def _parse_prefill_cuda_graph_bs(raw) -> list[int]:
    """Parse ``--prefill-cuda-graph-bs`` accepting space- or comma-separated ints.

    Supports ``4096``, ``[512, 1024, 4096]``, ``["512,1024,4096"]``, mixed forms,
    or ``0``/``none``/``off`` to disable prefill CUDA graphs. Returns a
    deduplicated, ascending-sorted list of positive token bucket sizes.
    """
    if raw is None:
        return []
    items = [raw] if isinstance(raw, (int, str)) else list(raw)
    buckets: set[int] = set()
    disabled = False
    for item in items:
        if isinstance(item, int):
            if item == 0:
                disabled = True
                continue
            if item < 0:
                raise SystemExit(
                    f"ERROR: --prefill-cuda-graph-bs values must be positive integers, got {item}"
                )
            buckets.add(item)
            continue
        for tok in str(item).split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok.lower() in ("0", "none", "off", "disabled", "false"):
                disabled = True
                continue
            try:
                val = int(tok)
            except ValueError as exc:
                raise SystemExit(
                    f"ERROR: invalid --prefill-cuda-graph-bs token {tok!r}; expected positive int(s) like '512,1024,4096'"
                ) from exc
            if val <= 0:
                raise SystemExit(
                    f"ERROR: --prefill-cuda-graph-bs values must be positive integers, got {val}"
                )
            buckets.add(val)
    if disabled and not buckets:
        return []
    return sorted(buckets)


def _is_sliding_window_dflash_draft(draft_model_path: str | None) -> bool:
    """Return True if draft_model_path/config.json describes an all-sliding-window DFlash2 draft."""
    if not draft_model_path:
        return False
    cfg_path = os.path.join(draft_model_path, "config.json")
    try:
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        return False
    layer_types = cfg.get("layer_types")
    num_layers = cfg.get("num_hidden_layers")
    if isinstance(layer_types, list) and layer_types and len(layer_types) == num_layers:
        return set(layer_types) == {"sliding_attention"}
    return bool(cfg.get("use_sliding_window") and cfg.get("sliding_window"))


def detect_profile(model_path: str) -> str:
    """Auto-detect Quasar model profile from <model_path>/config.json.

    Recognizes Qwen3.8 Flash-Next (`qwen38-512k`), future Qwen4 Flash-Next
    (`qwen4-flash-next`), Qwen4-35B-A3B (`qwen4-35b-1m`), Gemma-4 (`gemma4-26b`),
    GLM-4.7/5 (`glm5-flash`), DeepSeek-V3/V4 (`deepseek-flash`), arbitrary Qwen4
    variants (`qwen4-generic`), and standard HF models (`generic`).
    """
    return detect_model_family(model_path)


def detect_quantization(model_path: str, profile: str) -> str | None:
    """Auto-detect SGLang `--quantization` from checkpoint metadata (returns None for BF16/FP16)."""
    cfg_path = os.path.join(model_path, "config.json")
    try:
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        qcfg = cfg.get("quantization_config")
        if isinstance(qcfg, dict):
            qm = str(qcfg.get("quant_method") or "").lower()
            algo = str(qcfg.get("quant_algo") or "").upper()
            qcfg_blob = json.dumps(qcfg).upper()
            if qm == "modelopt":
                if algo == "MIXED_PRECISION":
                    return "modelopt_mixed"
                if "FP4" in algo or "NVFP4" in qcfg_blob or '"NUM_BITS": 4' in qcfg_blob:
                    return "modelopt_fp4"
                hf_q = os.path.join(model_path, "hf_quant_config.json")
                if os.path.isfile(hf_q):
                    with open(hf_q, encoding="utf-8") as fh:
                        hq_text = fh.read().upper()
                    if "MIXED_PRECISION" in hq_text:
                        return "modelopt_mixed"
                    if "FP4" in hq_text:
                        return "modelopt_fp4"
                return "modelopt_fp8"
            if qm in ("modelopt_fp4", "modelopt_fp8", "modelopt_mixed", "fp8", "compressed-tensors", "awq", "gptq", "w8a8_int8"):
                return qm
        # Checkpoint exists with no quantization_config -> check hf_quant_config.json before assuming BF16.
        hf_q = os.path.join(model_path, "hf_quant_config.json")
        if os.path.isfile(hf_q):
            with open(hf_q, encoding="utf-8") as fh:
                hq = json.load(fh)
            q_algo = str((hq.get("quantization") or {}).get("quant_algo") or "").upper()
            if q_algo == "MIXED_PRECISION":
                return "modelopt_mixed"
            if "FP4" in q_algo:
                return "modelopt_fp4"
            if "FP8" in q_algo:
                return "fp8"
        return None
    except (OSError, ValueError):
        # Missing config.json (e.g. offline --dry-run): preserve NVFP4 default only for named Qwen NVFP4 profiles.
        if profile in ("agent-venus-125b", "agent-venus-125b-512k", "agent-venus-125b-high-kv"):
            return "modelopt_mixed"
        if profile in (
            "qwen38-512k",
            "qwen4-35b-1m",
            "qwen4-35b-8m",
            "qwen4-35b-12m",
        ):
            return "modelopt_fp4"
        if profile in ("agent-venus-35b", "agent-venus-35b-8m"):
            return "compressed-tensors"
        if profile == "mistral5-nano":
            return "mistral5_mx"
        params_path = os.path.join(model_path, "params.json")
        if os.path.isfile(params_path):
            try:
                with open(params_path, encoding="utf-8") as fh:
                    p = json.load(fh)
                if isinstance(p, dict) and p.get("nope") == "nope" and isinstance(p.get("dsa"), dict):
                    return "mistral5_mx"
            except (OSError, ValueError):
                pass
        return None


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
    rc = run_doctor(gpu_tier=args.gpu_tier, tp_size=args.tp, share=args.share)
    if getattr(args, "plan_41f", False):
        from quasar.runtime.deepseek41_offload import format_deepseek41_doctor_section

        hw = detect_hardware(gpu_tier=args.gpu_tier, tp_size=args.tp)
        host_ram_gb = (
            float(args.host_ram_gb)
            if getattr(args, "host_ram_gb", None) is not None
            else (hw.host_ram_gib if hw.host_ram_gib > 0.0 else 128.0)
        )
        print(
            format_deepseek41_doctor_section(
                vram_gb=hw.total_vram_gib,
                host_ram_gb=host_ram_gb,
                expert_bpw=getattr(args, "bpw", None),
            )
        )
    return rc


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


def _has_aot_qfuse_ext() -> bool:
    """Return True if the SM12x AOT MoE extension (`qfuse_ext*.so`) is built."""
    build_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "build"))
    return bool(glob.glob(os.path.join(build_dir, "qfuse_ext*.so")))


def _build_native_runtime_env(hw) -> dict[str, str]:
    """Populate hardware-safe Quasar runtime defaults for Docker and native launches.

    Strictly gates SM120-only kernels (`online_fp8`, `w8a16_gemv`, `hc_boundary`,
    `sparse_prefill_sm120`) on `hw.is_sm120` (cc 12.0) and SM12x kernels (`qf_moe`,
    `b12x_moe`, `inplace_fp4_decode`) on `hw.is_sm12x` (cc 12.0/12.1), preventing
    cross-architecture startup crashes on DGX Spark (SM121), B200 (SM100), and H100 (SM90).
    Explicit user env overrides (other than `"auto"` or empty) are preserved.
    """
    env = dict(os.environ)
    is_sm120 = bool(getattr(hw, "is_sm120", False))
    is_sm12x = bool(getattr(hw, "is_sm12x", False))
    is_uma = bool(getattr(hw, "is_uma", False))
    existing_sparse = env.get("QUASAR_SM120_SPARSE_PREFILL", "").strip().lower()
    if existing_sparse and existing_sparse != "auto":
        jit_ok = env["QUASAR_SM120_SPARSE_PREFILL"]
    else:
        jit_ok = "1" if (is_sm120 and _has_nvcc_ge_128()) else "0"
    defaults = {
        "QUASAR_MOE": "1" if is_sm12x else "0",
        "QUASAR_MOE_MAX_T": "auto",
        "QUASAR_MOE_TC_MIN_T": "auto",
        "QUASAR_MOE_TC_MAX_T": "128",
        "QUASAR_ZEN_PREFILL_MIN_T": "129",
        "QUASAR_PREFILL_HC_FP8": "1" if is_sm120 else "0",
        "QUASAR_REASONING_EOS_GUARD": "1",
        "QUASAR_ONLINE_FP8": "1" if is_sm120 else "0",
        "QUASAR_DRAFT_LM_HEAD_DTYPE": "auto",
        "QUASAR_PLE_FILE_REUSE": "1",
        "QUASAR_SUFFIX_PROPOSER": "auto",
        "QUASAR_SKIP_CACHED_PREWARM": "1",
        "QUASAR_FAST_PREWARM": "1",
        "QUASAR_WIDE_LMHEAD": "1" if is_sm120 else "0",
        "QUASAR_WIDE_FP8LIN": "1" if is_sm120 else "0",
        "QUASAR_HC_WIDE": "1" if is_sm120 else "0",
        "QUASAR_HC_BOUNDARY": "1" if is_sm120 else "0",
        "QUASAR_MC_TOPK": "0",
        "QUASAR_FUSED_DRAFT_SAMPLE": "1" if is_sm12x else "0",
        "QUASAR_NVFP4_KV_FUSED_STORE": "1" if is_sm12x else "0",
        "QUASAR_QSA_NVFP4_KV": "1",
        "QUASAR_QSA_INPLACE_FP4_DECODE": "1" if is_sm12x else "0",
        "QUASAR_QSA_PTX_VERIFY": "1" if is_sm12x else "0",
        "QUASAR_SM120_SPARSE_PREFILL": jit_ok,
        "QUASAR_TINY_ROUTER": "1" if is_sm120 else "0",
        "QUASAR_SPARSE_MQA_NVFP4": "1" if is_sm12x else "0",
        "QUASAR_SPARSE_MQA_INDEXER_SM120": "1" if is_sm12x else "0",
        "QUASAR_GDP_CHUNK_SM120": "1" if is_sm12x else "0",
        "QUASAR_MXFP8_PIN_TACTIC": "1" if is_sm12x else "0",
        "QUASAR_MXFP8_GEMV": "1" if is_sm12x else "0",
        "QUASAR_MXFP4_MOE_SM120": "1" if is_sm12x else "0",
        "QUASAR_GDP_DECODE_SM120": "1" if is_sm12x else "0",
        "QUASAR_MISTRAL5_PREWARM": "1",
        "TRITON_DEFAULT_FP_FUSION": "1",
        "SGLANG_QSA_NVFP4_KV": "1",
        "SGLANG_FP8_W8A16_GEMV": "1" if is_sm120 else "0",
        "SGLANG_SM120_ONLINE_MXFP8": "true" if is_sm120 else "false",
        "SGLANG_TRITON_PDL": "1" if is_sm12x else "0",
        "FLASHINFER_GDN_FP16_ACCUM_MMA": "1" if is_sm12x else "0",
        "FLASHINFER_GDN_WY_STRIDED_QKV": "1",
        "SGLANG_QSA_META_PAGE_PARALLEL": "1",
        "SGLANG_OPT_GDN_FLASHINFER_PREFILL_FUSION": "0",
        "SGLANG_OPT_GDN_REPLAYSSM_LAZY_FOLD": "1",
        "SGLANG_OPT_GDN_VERIFY_CONV_CUDA": jit_ok,
        "SGLANG_OPT_SPEC_VERIFY_FUSION": "1",
        "SGLANG_OPT_DFLASH_AUX_GRAPH": "1",
        "SGLANG_OPT_FREEZE_ENV_READS": "1",
        "SGLANG_HICACHE_JIT_PREWARM": "1",
        "SGLANG_ENABLE_WEIGHT_PAGE_CACHE_PREFETCH": "0" if is_uma else "1",
        "SGLANG_FLASHINFER_B12X_MOE_MIN_TOKENS": "256" if is_sm12x else "0",
        "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_CACHE_MAXSIZE": "2147483648",
    }
    for k, v in defaults.items():
        cur = env.get(k, "")
        if not cur or cur.strip().lower() == "auto":
            env[k] = v

    # Auto-wire persistent JIT / autotune cache directories under XDG_CACHE_HOME when set
    # so warm container restarts reuse Triton, FlashInfer autotune, TileLang, TorchInductor, and CUDA PTX caches.
    xdg_cache = env.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        cache_defaults = {
            "SGLANG_CACHE_DIR": os.path.join(xdg_cache, "sglang"),
            "TRITON_CACHE_DIR": os.path.join(xdg_cache, "triton"),
            "TILELANG_CACHE_DIR": os.path.join(xdg_cache, "tilelang"),
            "FLASHINFER_WORKSPACE_BASE": os.path.join(xdg_cache, "flashinfer"),
            "TORCH_EXTENSIONS_DIR": os.path.join(xdg_cache, "torch_extensions"),
            "TORCHINDUCTOR_CACHE_DIR": os.path.join(xdg_cache, "inductor"),
            "CUDA_CACHE_PATH": os.path.join(xdg_cache, "nv_compute"),
        }
        for ck, cv in cache_defaults.items():
            if not env.get(ck):
                env[ck] = cv

    # Ensure bundled PyTorch cu13 libcudart.so.13 is discoverable on hosts without /usr/local/cuda 13.
    venv_cu13 = glob.glob(os.path.join(sys.prefix, "lib", "python*", "site-packages", "nvidia", "cu13", "lib"))
    if venv_cu13:
        cur_ld = env.get("LD_LIBRARY_PATH", "")
        if venv_cu13[0] not in cur_ld.split(":"):
            env["LD_LIBRARY_PATH"] = f"{venv_cu13[0]}:{cur_ld}" if cur_ld else venv_cu13[0]
    return env


def _is_dir_writable(path: str) -> bool:
    """Return True if ``path`` (or its nearest existing ancestor) is writable without mutating disk."""
    if not path:
        return False
    cur = os.path.abspath(os.path.expanduser(path))
    while True:
        if os.path.exists(cur):
            return os.path.isdir(cur) and os.access(cur, os.W_OK)
        parent = os.path.dirname(cur)
        if parent == cur:
            return False
        cur = parent


def _resolve_writable_ple_cache_dir(
    runtime_env: dict[str, str], explicit_dir: str | None = None
) -> str | None:
    """Locate a writable persistent cache directory for ``--ple-offload-backend file``."""
    candidates: list[str] = []
    if explicit_dir:
        candidates.append(explicit_dir)
    if runtime_env.get("SGLANG_QWEN4_PLE_FILE_DIR", "").strip():
        candidates.append(runtime_env["SGLANG_QWEN4_PLE_FILE_DIR"].strip())
    if runtime_env.get("SGLANG_CACHE_DIR", "").strip():
        candidates.append(os.path.join(runtime_env["SGLANG_CACHE_DIR"].strip(), "ple"))
    if runtime_env.get("XDG_CACHE_HOME", "").strip():
        candidates.append(
            os.path.join(runtime_env["XDG_CACHE_HOME"].strip(), "sglang", "ple")
        )
    if os.path.isdir("/cache") and os.access("/cache", os.W_OK):
        candidates.append("/cache/sglang/ple")
    candidates.append(os.path.expanduser("~/.cache/sglang/ple"))
    for cand in candidates:
        if _is_dir_writable(cand):
            return os.path.abspath(os.path.expanduser(cand))
    return None


def cmd_serve(args: argparse.Namespace) -> int:
    requested = _PROFILE_ALIASES[args.profile]
    profile = detect_profile(args.model_path) if requested == "auto" else requested
    tp_size = max(1, int(args.tp))
    hw = detect_hardware(gpu_tier=args.gpu_tier, tp_size=tp_size)
    hicache_nvme = getattr(args, "hicache_nvme", None)
    hicache_nvme_workers = getattr(args, "hicache_nvme_workers", 8) or 8
    hicache_size = getattr(args, "hicache_size", None)
    if hicache_nvme and not (hicache_size and hicache_size > 0):
        hicache_size = 20
    eff_hicache_size = int(hicache_size or 0)
    draft_model_path = getattr(args, "draft_model_path", None)
    is_dmtp = bool(getattr(args, "is_dmtp", False)) or (
        bool(draft_model_path) and "dmtp" in str(draft_model_path).lower()
    )
    try:
        resolved_kv_dtype, _ = normalize_kv_cache_dtype(
            args.kv_cache_dtype,
            profile,
            hicache_size=eff_hicache_size,
            is_dmtp=is_dmtp,
        )
        plan = recommend_profile_plan(
            profile,
            hw,
            model_path=args.model_path,
            kv_cache_dtype=args.kv_cache_dtype,
            hicache_size=eff_hicache_size,
            is_dmtp=is_dmtp,
        )
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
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
    is_mistral5 = profile == "mistral5-nano"
    is_generic = not getattr(plan, "is_hybrid_qwen", profile != "generic")
    quant_arg = getattr(args, "quantization", "auto") or "auto"
    resolved_quant = (
        None
        if quant_arg == "none"
        else (detect_quantization(args.model_path, profile) if quant_arg == "auto" else quant_arg)
    )
    kv_cache_dtype = resolved_kv_dtype or getattr(plan, "kv_cache_dtype", "auto" if is_generic else "fp4_e4m3_block16")
    trust_remote_code = args.trust_remote_code or (
        profile
        in (
            "qwen4-35b-1m",
            "qwen4-35b-8m",
            "qwen4-35b-12m",
            "agent-venus-35b",
            "agent-venus-35b-8m",
            "qwen4-generic",
            "qwen4-flash-next",
        )
    )
    spec_algo = args.spec_algo
    if spec_algo is None:
        spec_algo = getattr(plan, "spec_algo_default", "none" if is_generic else "nextn")
        if spec_algo == "dflash" and not getattr(args, "draft_model_path", None):
            spec_algo = "nextn"
    dflash_block_size = args.dflash_block_size if args.dflash_block_size is not None else plan.dflash_block_size
    extra = list(args.extra[1:] if args.extra and args.extra[0] == "--" else args.extra)
    if args.served_model_name and "--served-model-name" not in extra:
        extra.extend(["--served-model-name", args.served_model_name])
    if args.api_key and "--api-key" not in extra:
        extra.extend(["--api-key", args.api_key])
    if args.token_map and "--speculative-token-map" not in extra:
        extra.extend(["--speculative-token-map", args.token_map])
    # Auto-wire Qwen4 multimodal Jinja chat template shipped under tokenizer-compat/ when root chat_template.jinja is absent.
    if "--chat-template" not in extra:
        root_jinja = os.path.join(args.model_path, "chat_template.jinja")
        compat_jinja = os.path.join(args.model_path, "tokenizer-compat", "chat_template.jinja")
        if not os.path.isfile(root_jinja) and os.path.isfile(compat_jinja):
            extra.extend(["--chat-template", compat_jinja])
    if (
        profile in ("qwen38-512k", "agent-venus-125b", "agent-venus-125b-512k", "agent-venus-125b-high-kv")
        and context_length > 262144
        and "--json-model-override-args" not in extra
    ):
        extra.extend(["--json-model-override-args", _QWEN38_YARN_OVERRIDE])

    use_dflash_ring = False
    draft_kv_dtype: str | None = None
    if spec_algo == "dflash":
        if not args.draft_model_path:
            raise SystemExit("ERROR: --spec-algo dflash requires --draft-model-path")
        ring_req = getattr(args, "dflash_draft_kv_ring", None)
        if ring_req is True:
            use_dflash_ring = True
        elif (
            ring_req is None
            and hw.is_sm12x
            and "--speculative-draft-attention-backend" not in extra
            and os.environ.get("SGLANG_ENABLE_DFLASH_DRAFT_KV_RING") != "0"
            and _is_sliding_window_dflash_draft(args.draft_model_path)
        ):
            use_dflash_ring = True
        draft_kv_dtype = (
            args.draft_kv_cache_dtype
            or ("fp8_e4m3" if (use_dflash_ring and hw.is_sm120) else "bf16")
        )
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
            *(
                ["--speculative-draft-attention-backend", "trtllm_mha"]
                if use_dflash_ring and "--speculative-draft-attention-backend" not in extra
                else []
            ),
            *(
                ["--min-free-slots-delay", "1"]
                if "--min-free-slots-delay" not in extra
                else []
            ),
            "--speculative-use-block-verification",
        ]
    elif spec_algo == "none":
        spec_flags = []
    else:
        draft_kv_dtype = args.draft_kv_cache_dtype
        if draft_kv_dtype is None:
            if is_mistral5:
                # Live-verified on RTX PRO 6000: fp8_e4m3 draft KV frees +1.70 GB (+471K KV -> 4.77M pool)
                # with zero acceptance loss (1.871 vs 1.888); match bfloat16 when full-precision KV is requested.
                draft_kv_dtype = "bfloat16" if kv_cache_dtype == "bfloat16" else "fp8_e4m3"
            elif kv_cache_dtype == "fp4_e4m3_block16":
                draft_kv_dtype = "inherit"
            elif kv_cache_dtype in ("fp8_e4m3", "fp8_e5m2"):
                draft_kv_dtype = kv_cache_dtype
            elif kv_cache_dtype == "bfloat16":
                draft_kv_dtype = "bfloat16"
            elif kv_cache_dtype == "nvfp4":
                draft_kv_dtype = "inherit"
            else:
                draft_kv_dtype = "fp8_e4m3"
        draft_kv_flags = (
            []
            if draft_kv_dtype == "inherit"
            else ["--speculative-draft-kv-cache-dtype", draft_kv_dtype]
        )
        draft_quant_flags: list[str] = []
        if "--speculative-draft-model-quantization" not in extra and not is_mistral5:
            if resolved_quant == "modelopt_mixed":
                # ModelOpt MIXED_PRECISION exports (e.g. Agent-Venus-125BA6B-NVFP4) ship block-FP8 MTP experts:
                # passing `unquant` crashes, while online `modelopt_fp4` cuts acceptance from 2.94 -> 2.05 (-30%).
                # Preserve native `modelopt_mixed` FP8 MTP experts (64.8% accept rate, 283 tok/s C1 / 1012 tok/s C16).
                draft_quant_flags = ["--speculative-draft-model-quantization", "modelopt_mixed"]
            else:
                draft_quant_flags = ["--speculative-draft-model-quantization", "unquant"]
        spec_flags = [
            "--speculative-algorithm",
            "NEXTN",
            *([] if "--speculative-num-steps" in extra else ["--speculative-num-steps", "3"]),
            *([] if "--speculative-eagle-topk" in extra else ["--speculative-eagle-topk", "1"]),
            *([] if "--speculative-num-draft-tokens" in extra else ["--speculative-num-draft-tokens", "4"]),
            *draft_quant_flags,
            *draft_kv_flags,
            *(
                ["--speculative-moe-runner-backend", "marlin"]
                if is_mistral5 and hw.is_sm12x and "--speculative-moe-runner-backend" not in extra
                else []
            ),
            *([] if is_mistral5 else ["--speculative-use-rejection-sampling"]),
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
    if hicache_nvme and "--hicache-storage-backend" not in extra:
        nvme_cfg = json.dumps(
            {
                "file_storage_path": hicache_nvme,
                "read_workers": int(hicache_nvme_workers),
                "enable_metadata_cache": True,
            },
            separators=(",", ":"),
        )
        hicache_flags.extend(
            [
                "--hicache-storage-backend",
                "fast_file",
                "--hicache-storage-backend-extra-config",
                nvme_cfg,
            ]
        )

    draft_kv_banner = f", draft_kv={draft_kv_dtype}" if (spec_algo != "none" and draft_kv_dtype) else ""
    print(
        f"[quasar] Resolved profile: {profile} (requested={args.profile}, "
        f"gpu_tier={hw.tier}, tp={tp_size}, eff_vram={hw.total_vram_gib:.1f}GiB, "
        f"spec={spec_algo}{f':{dflash_block_size}' if spec_algo == 'dflash' else ''}, "
        f"kv={kv_cache_dtype}{draft_kv_banner}, "
        f"ctx={context_length}, max_tokens={max_total_tokens}, "
        f"mem={mem_fraction_static}, mamba={max_mamba_cache_size}, max_req={max_running_requests}, "
        f"ple_offload={ple_offload}, token_embed_offload={ple_offload_token_embedding}, "
        f"hicache_gb={hicache_size or 0}{f', hicache_nvme={hicache_nvme}' if hicache_nvme else ''})"
    )
    decode_bs = [str(b) for b in (1, 2, 4, 8, 16) if b <= max_running_requests]
    if str(max_running_requests) not in decode_bs:
        decode_bs.append(str(max_running_requests))
    runtime_env = _build_native_runtime_env(hw)
    profile_env_defaults = getattr(plan, "env_defaults", ())
    for _ek, _ev in profile_env_defaults:
        runtime_env.setdefault(_ek, _ev)
    auto_disable_fi_autotune = (
        (
            hw.is_sm120
            and profile
            in (
                "qwen38-512k",
                "agent-venus-125b",
                "agent-venus-125b-512k",
                "agent-venus-125b-high-kv",
                "agent-venus-35b",
                "agent-venus-35b-8m",
                "qwen4-35b-1m",
                "qwen4-35b-8m",
                "qwen4-35b-12m",
            )
            and resolved_quant in ("modelopt_fp4", "modelopt_mixed")
            and runtime_env.get("QUASAR_MOE", "0") != "0"
            and _has_aot_qfuse_ext()
        )
        or (is_mistral5 and hw.is_sm12x)
    ) and (
        runtime_env.get("QUASAR_ENABLE_FLASHINFER_AUTOTUNE", "0") != "1"
        and "--disable-flashinfer-autotune" not in extra
    )
    auto_drop_cache = (
        profile
        in (
            "qwen38-512k",
            "agent-venus-125b",
            "agent-venus-125b-512k",
            "agent-venus-125b-high-kv",
            "mistral5-nano",
        )
        and "--weight-loader-drop-cache-after-load" not in extra
    )
    _high_vram_4k_profiles = (
        "qwen38-512k",
        "qwen4-flash-next",
        "agent-venus-125b",
        "agent-venus-125b-512k",
        "agent-venus-125b-high-kv",
        "mistral5-nano",
    )
    _qwen4_35b_4k_profiles = (
        "qwen4-35b-1m",
        "qwen4-35b-8m",
        "qwen4-35b-12m",
        "agent-venus-35b",
        "agent-venus-35b-8m",
    )
    _use_qwen4_35b_4k = (
        profile in _qwen4_35b_4k_profiles
        and hw.total_vram_gib >= 70.0
    )
    resolved_chunked_prefill = (
        int(args.chunked_prefill_size)
        if getattr(args, "chunked_prefill_size", None) is not None
        else (
            4096
            if (profile in _high_vram_4k_profiles or _use_qwen4_35b_4k)
            else 2048
        )
    )
    explicit_prefill_graph = getattr(args, "prefill_cuda_graph_bs", None)
    env_prefill_graph = runtime_env.get("QUASAR_PREFILL_CUDA_GRAPH_BS", "").strip()
    if explicit_prefill_graph is None:
        if env_prefill_graph and env_prefill_graph.lower() != "auto":
            resolved_prefill_graph_bs = _parse_prefill_cuda_graph_bs(env_prefill_graph)
        elif (
            profile in ("agent-venus-125b", "agent-venus-125b-512k", "agent-venus-125b-high-kv", "mistral5-nano")
            and resolved_chunked_prefill == 4096
        ):
            # Cover 1..256 cold prompts (<=64 -> 64, 65..256 -> 256) plus full 4096 chunks
            # in 3 buckets (dropping redundant 128 cuts prefill graph capture time & VRAM by 25%).
            resolved_prefill_graph_bs = [64, 256, 4096]
        elif (
            profile in _qwen4_35b_4k_profiles
            and resolved_chunked_prefill == 4096
            and runtime_env.get("QUASAR_QWEN4_SHORT_PREFILL_GRAPH", "0").strip().lower()
            in ("1", "true", "yes", "on")
        ):
            resolved_prefill_graph_bs = [64, 4096]
        else:
            resolved_prefill_graph_bs = [resolved_chunked_prefill]
    else:
        resolved_prefill_graph_bs = _parse_prefill_cuda_graph_bs(explicit_prefill_graph)
    extra_overrides_prefill_graph = any(
        tok in ("--cuda-graph-bs-prefill", "--disable-prefill-cuda-graph")
        or tok.startswith(("--cuda-graph-bs-prefill=", "--cuda-graph-backend-prefill="))
        for tok in extra
    )

    explicit_ple_io_raw = (getattr(args, "ple_io", None) or "").strip().lower()
    explicit_ple_io = explicit_ple_io_raw if explicit_ple_io_raw in ("pinned", "file", "direct") else ""
    env_ple_io = runtime_env.get("QUASAR_PLE_IO", "").strip().lower()
    if env_ple_io not in ("pinned", "file", "direct"):
        env_ple_io = ""
    resolved_ple_io = explicit_ple_io or env_ple_io
    if resolved_ple_io:
        runtime_env["QUASAR_PLE_IO"] = resolved_ple_io

    explicit_ple_backend = getattr(args, "ple_offload_backend", None)
    env_ple_backend = runtime_env.get("QUASAR_PLE_OFFLOAD_BACKEND", "").strip().lower()
    if env_ple_backend not in ("pinned", "file"):
        env_ple_backend = ""
    ple_io_backend = (
        "file"
        if resolved_ple_io == "direct"
        else (resolved_ple_io if resolved_ple_io in ("pinned", "file") else None)
    )
    resolved_ple_backend = (
        explicit_ple_backend
        or env_ple_backend
        or ple_io_backend
        or getattr(plan, "ple_offload_backend", None)
    )
    if (
        ple_offload
        and not is_generic
        and resolved_ple_backend == "file"
        and "--ple-offload-backend" not in extra
    ):
        writable_ple_dir = _resolve_writable_ple_cache_dir(
            runtime_env, explicit_dir=getattr(args, "ple_offload_dir", None)
        )
        if writable_ple_dir is None:
            if not explicit_ple_backend and not env_ple_backend and not ple_io_backend:
                print(
                    "[quasar] WARN: auto-selected `--ple-offload-backend file` has no writable cache dir; "
                    "falling back to `pinned`.",
                    file=sys.stderr,
                )
                resolved_ple_backend = "pinned"
        elif not getattr(args, "ple_offload_dir", None) and not runtime_env.get(
            "SGLANG_QWEN4_PLE_FILE_DIR", ""
        ).strip():
            runtime_env["SGLANG_QWEN4_PLE_FILE_DIR"] = writable_ple_dir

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
        *(["--quantization", resolved_quant] if resolved_quant else []),
        "--dtype",
        "bfloat16",
        *(["--kv-cache-dtype", kv_cache_dtype] if kv_cache_dtype and kv_cache_dtype != "auto" else []),
        *(["--qsa-indexer-dtype", args.qsa_indexer_dtype] if not is_generic else []),
        *(["--max-total-tokens", str(max_total_tokens)] if max_total_tokens and max_total_tokens > 0 else []),
        "--mem-fraction-static",
        str(mem_fraction_static),
        *(["--context-length", str(context_length)] if context_length and context_length > 0 else []),
        "--page-size",
        "64" if (not is_generic or is_mistral5) else "16",
        "--max-running-requests",
        str(max_running_requests),
        "--chunked-prefill-size",
        str(resolved_chunked_prefill),
        *(
            [
                *(
                    ["--moe-runner-backend", "marlin"]
                    if hw.is_sm12x and "--moe-runner-backend" not in extra
                    else []
                ),
                *(
                    ["--max-mamba-cache-size", str(max_mamba_cache_size)]
                    if max_mamba_cache_size and max_mamba_cache_size > 0 and "--max-mamba-cache-size" not in extra
                    else []
                ),
                *(
                    ["--mamba-ssm-dtype", "float32"]
                    if "--mamba-ssm-dtype" not in extra
                    else []
                ),
                *(
                    ["--mamba-radix-cache-strategy", "extra_buffer"]
                    if "--mamba-radix-cache-strategy" not in extra
                    else []
                ),
                *(
                    ["--mamba-track-interval", "256"]
                    if "--mamba-track-interval" not in extra
                    else []
                ),
                *(
                    ["--hybrid-cache-checkpoints-level", "3"]
                    if "--hybrid-cache-checkpoints-level" not in extra
                    else []
                ),
            ]
            if is_mistral5
            else []
        ),
        *(
            ["--enable-mixed-chunk"]
            if getattr(args, "enable_mixed_chunk", False) and "--enable-mixed-chunk" not in extra
            else []
        ),
        *(
            [
                "--schedule-policy",
                "shortest-prefill-first",
                "--prefill-decode-interval",
                "1",
                *(
                    ["--prefill-decode-interval-min-bs", "4"]
                    if "--prefill-decode-interval-min-bs" not in extra
                    else []
                ),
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
                *(
                    [
                        "--hybrid-cache-checkpoints-level",
                        "2",
                        "--enable-hybrid-cache-prompt-end-checkpoint",
                    ]
                    if getattr(args, "mamba_prompt_end_checkpoint", False)
                    else ["--hybrid-cache-checkpoints-level", "3"]
                ),
                "--mamba-track-interval",
                "64",
                "--enable-linear-replayssm-spec",
                *(
                    [
                        "--linear-replayssm-cache-len",
                        "16"
                        if (
                            profile in ("agent-venus-125b", "agent-venus-125b-512k", "agent-venus-125b-high-kv")
                            and spec_algo != "dflash"
                        )
                        else "32",
                    ]
                    if "--linear-replayssm-cache-len" not in extra
                    else []
                ),
                "--linear-attn-decode-backend",
                "flashinfer",
                "--linear-attn-prefill-backend",
                "flashinfer",
                *(["--ple-offload-embedding"] if ple_offload else []),
                *(
                    [
                        "--ple-offload-backend",
                        resolved_ple_backend,
                    ]
                    if (
                        ple_offload
                        and (
                            explicit_ple_backend
                            or env_ple_backend
                            or ple_io_backend
                            or resolved_ple_backend == "file"
                        )
                        and resolved_ple_backend in ("pinned", "file")
                        and "--ple-offload-backend" not in extra
                    )
                    else []
                ),
                *(
                    ["--ple-offload-dir", args.ple_offload_dir]
                    if (
                        ple_offload
                        and getattr(args, "ple_offload_dir", None)
                        and "--ple-offload-dir" not in extra
                    )
                    else []
                ),
                *(["--weight-loader-drop-cache-after-load"] if auto_drop_cache else []),
                *(["--disable-flashinfer-autotune"] if auto_disable_fi_autotune else []),
            ]
            if not is_generic
            else (
                [
                    *(["--weight-loader-drop-cache-after-load"] if auto_drop_cache else []),
                    *(["--disable-flashinfer-autotune"] if auto_disable_fi_autotune else []),
                ]
                if is_mistral5
                else []
            )
        ),
        *hicache_flags,
        *spec_flags,
        "--cuda-graph-bs-decode",
        *decode_bs,
        *(
            []
            if extra_overrides_prefill_graph
            else (
                ["--cuda-graph-bs-prefill", *[str(b) for b in resolved_prefill_graph_bs]]
                if ((not is_generic or is_mistral5) and resolved_prefill_graph_bs)
                else (["--disable-prefill-cuda-graph"] if not is_generic else [])
            )
        ),
        *(
            [
                *(
                    ["--reasoning-parser", plan.reasoning_parser]
                    if getattr(plan, "reasoning_parser", None) and "--reasoning-parser" not in extra
                    else []
                ),
                *(
                    ["--tool-call-parser", plan.tool_call_parser]
                    if getattr(plan, "tool_call_parser", None) and "--tool-call-parser" not in extra
                    else []
                ),
            ]
        ),
        *(["--enable-metrics"] if "--enable-metrics" not in extra and "--disable-metrics" not in extra else []),
        *extra,
    ]
    resolved_adaptive_widths = getattr(args, "adaptive_verify_widths", None)
    if (
        resolved_adaptive_widths is None
        and spec_algo == "dflash"
        and dflash_block_size == 8
        and profile in ("qwen4-35b-1m", "qwen4-35b-8m", "qwen4-35b-12m", "agent-venus-35b", "agent-venus-35b-8m")
        and "SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS" not in runtime_env
    ):
        resolved_adaptive_widths = "4,6,8"
    if resolved_adaptive_widths and str(resolved_adaptive_widths).strip().lower() not in ("0", "none", "off", "false"):
        runtime_env["SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS"] = str(resolved_adaptive_widths)
    if getattr(args, "adaptive_verify_bs_caps", None):
        runtime_env["SGLANG_DFLASH_ADAPTIVE_VERIFY_BS_CAPS"] = str(args.adaptive_verify_bs_caps)
    if getattr(args, "adaptive_verify_min_survival", None) is not None:
        min_surv = float(args.adaptive_verify_min_survival)
        if not (0.0 <= min_surv <= 1.0):
            raise SystemExit(
                f"ERROR: --adaptive-verify-min-survival must be in [0.0, 1.0], got {min_surv}"
            )
        runtime_env["SGLANG_DFLASH_ADAPTIVE_VERIFY_MIN_SURVIVAL"] = str(min_surv)
    elif (
        resolved_adaptive_widths
        and str(resolved_adaptive_widths).strip().lower() not in ("0", "none", "off", "false")
        and "SGLANG_DFLASH_ADAPTIVE_VERIFY_MIN_SURVIVAL" not in runtime_env
    ):
        # Live-verified SM120 sweet spot on both Qwen3.8 (85B) and Qwen4-35B (+6%..+28%
        # throughput & -13%..-25% ITL95 across C1..C16, bit-exact target output).
        runtime_env["SGLANG_DFLASH_ADAPTIVE_VERIFY_MIN_SURVIVAL"] = "0.25"
    if getattr(args, "host_mlock", False):
        runtime_env["QUASAR_HOST_MLOCK"] = "1"
    if getattr(args, "host_mlock_max_mb", None) is not None:
        runtime_env["QUASAR_HOST_MLOCK_MAX_MB"] = str(int(args.host_mlock_max_mb))
        runtime_env.setdefault("QUASAR_HOST_MLOCK", "1")
    if getattr(args, "reasoning_effort_kv_budget", None):
        from quasar.runtime.kv_budget import parse_reasoning_effort_kv_budget

        parse_reasoning_effort_kv_budget(str(args.reasoning_effort_kv_budget))
        runtime_env["QUASAR_REASONING_EFFORT_KV_BUDGET"] = str(args.reasoning_effort_kv_budget)
        print(
            "[quasar] WARN: --reasoning-effort-kv-budget is currently a no-op on upstream SGLang bc47ea1a (kept for CLI compatibility).",
            file=sys.stderr,
        )
    if getattr(args, "draft_lm_head_dtype", None):
        runtime_env["QUASAR_DRAFT_LM_HEAD_DTYPE"] = str(args.draft_lm_head_dtype)
    if getattr(args, "session_pin_ttl", None) is not None:
        runtime_env["QUASAR_SESSION_PIN_TTL_S"] = str(args.session_pin_ttl)
        print(
            "[quasar] WARN: --session-pin-ttl is currently a no-op on upstream SGLang bc47ea1a (kept for CLI compatibility).",
            file=sys.stderr,
        )
    if getattr(args, "b12x_moe_min_tokens", None) is not None:
        runtime_env["SGLANG_FLASHINFER_B12X_MOE_MIN_TOKENS"] = str(args.b12x_moe_min_tokens)
    if use_dflash_ring:
        runtime_env["SGLANG_ENABLE_DFLASH_DRAFT_KV_RING"] = "1"
    elif getattr(args, "dflash_draft_kv_ring", None) is False:
        runtime_env["SGLANG_ENABLE_DFLASH_DRAFT_KV_RING"] = "0"
    if resolved_ple_io:
        print(f"[quasar] PLE I/O mode: {resolved_ple_io} (QUASAR_PLE_IO={resolved_ple_io})", flush=True)
    if profile_env_defaults:
        env_summary = " ".join(f"{k}={runtime_env.get(k, v)}" for k, v in profile_env_defaults)
        print(f"[quasar] Profile env: {env_summary}", flush=True)
    print("[quasar] Launching:", " ".join(_redact_launch_cmd(cmd)), flush=True)
    if args.dry_run:
        return 0
    os.execvpe(cmd[0], cmd, runtime_env)


def _redact_launch_cmd(argv: list[str]) -> list[str]:
    """Mask sensitive API keys before logging the resolved SGLang launch command."""
    out: list[str] = []
    mask_next = False
    for tok in argv:
        if mask_next:
            out.append("<redacted>")
            mask_next = False
        elif tok in ("--api-key", "--admin-api-key"):
            out.append(tok)
            mask_next = True
        elif tok.startswith(("--api-key=", "--admin-api-key=")):
            out.append(tok.split("=", 1)[0] + "=<redacted>")
        else:
            out.append(tok)
    return out


def _download_hf_repo(repo_id: str, local_dir: str, dry_run: bool = False) -> str:
    cfg = os.path.join(local_dir, "config.json")
    if os.path.isfile(cfg):
        print(f"[quasar run] Using cached checkpoint: {local_dir}")
        return local_dir
    if dry_run:
        print(f"[quasar run] [dry-run] Would download {repo_id} -> {local_dir}")
        return local_dir
    os.makedirs(local_dir, exist_ok=True)
    hf_cli = shutil.which("hf") or shutil.which("huggingface-cli")
    if hf_cli:
        print(f"[quasar run] Downloading {repo_id} -> {local_dir} via {os.path.basename(hf_cli)} ...")
        cmd = [hf_cli, "download", repo_id, "--local-dir", local_dir]
        rc = subprocess.call(cmd)
        if rc != 0:
            raise SystemExit(f"ERROR: Failed to download {repo_id} (exit {rc})")
        return local_dir
    try:
        from huggingface_hub import snapshot_download

        print(f"[quasar run] Downloading {repo_id} -> {local_dir} via huggingface_hub ...")
        snapshot_download(repo_id=repo_id, local_dir=local_dir)
        return local_dir
    except Exception as exc:
        raise SystemExit(
            f"ERROR: Could not download {repo_id} ({exc}). Install `huggingface_hub` or pass a local model directory."
        ) from exc


def cmd_run(args: argparse.Namespace) -> int:
    target = args.target
    models_root = os.path.expanduser(args.models_dir)
    if target in _RUN_CATALOG:
        entry = _RUN_CATALOG[target]
        repo_id = str(entry["repo"])
        local_name = repo_id.split("/")[-1].lower()
        model_path = _download_hf_repo(repo_id, os.path.join(models_root, local_name), dry_run=args.dry_run)
        profile = args.profile if args.profile != "auto" else str(entry["profile"])
        served_name = args.served_model_name or str(entry["served_name"])
        spec_algo = args.spec_algo or str(entry["spec_algo"])
        draft_repo = entry["draft_repo"]
        draft_path = args.draft_model_path
        if spec_algo == "dflash" and not draft_path and draft_repo:
            draft_local = str(draft_repo).split("/")[-1].lower()
            draft_path = _download_hf_repo(str(draft_repo), os.path.join(models_root, draft_local), dry_run=args.dry_run)
        dflash_block_size = args.dflash_block_size or entry["dflash_block_size"]
        adaptive_verify_widths = args.adaptive_verify_widths or entry.get("adaptive_verify_widths")
        mem_fraction_static = entry.get("mem_fraction_static")
    elif os.path.isdir(target):
        model_path = os.path.abspath(target)
        profile = args.profile
        served_name = args.served_model_name or os.path.basename(model_path.rstrip("/"))
        spec_algo = args.spec_algo or "nextn"
        draft_path = args.draft_model_path
        dflash_block_size = args.dflash_block_size
        adaptive_verify_widths = args.adaptive_verify_widths
        mem_fraction_static = None
    elif "/" in target and not target.startswith(("/", ".")):
        local_name = target.split("/")[-1].lower()
        model_path = _download_hf_repo(target, os.path.join(models_root, local_name), dry_run=args.dry_run)
        profile = args.profile
        served_name = args.served_model_name or local_name
        spec_algo = args.spec_algo or "nextn"
        draft_path = args.draft_model_path
        dflash_block_size = args.dflash_block_size
        adaptive_verify_widths = args.adaptive_verify_widths
        mem_fraction_static = None
    else:
        known = ", ".join(sorted(_RUN_CATALOG.keys()))
        raise SystemExit(
            f"ERROR: Unknown preset or missing local path {target!r}.\n"
            f"Built-in presets: {known}\n"
            f"Or pass a HuggingFace repo ID (org/repo) or local checkpoint directory."
        )

    url_hint = f"http://127.0.0.1:{args.port}"
    print(f"[quasar run] Ready to serve `{served_name}` on {url_hint}")
    print(f"[quasar run] Tip: connect Claude Code -> `quasar connect claude-code --url {url_hint} --model {served_name}`")
    serve_ns = argparse.Namespace(
        profile=profile,
        gpu_tier=args.gpu_tier,
        tp=args.tp,
        model_path=model_path,
        host=args.host,
        port=args.port,
        kv_cache_dtype=getattr(args, "kv_cache_dtype", None),
        is_dmtp=(target == "qwen4-35b-dmtp"),
        quantization="auto",
        qsa_indexer_dtype="fp8_e4m3",
        max_total_tokens=None,
        mem_fraction_static=mem_fraction_static,
        max_mamba_cache_size=None,
        context_length=None,
        ple_resident=None,
        ple_io=getattr(args, "ple_io", "auto"),
        ple_offload_token_embedding=None,
        hicache_size=args.hicache_size,
        hicache_nvme=args.hicache_nvme,
        hicache_nvme_workers=args.hicache_nvme_workers,
        draft_kv_cache_dtype=None,
        trust_remote_code=False,
        spec_algo=spec_algo,
        draft_model_path=draft_path,
        dflash_block_size=dflash_block_size,
        adaptive_verify_widths=adaptive_verify_widths,
        max_running_requests=None,
        chunked_prefill_size=None,
        prefill_cuda_graph_bs=None,
        served_model_name=served_name,
        api_key=args.api_key,
        token_map=args.token_map,
        dry_run=args.dry_run,
        extra=args.extra,
    )
    return cmd_serve(serve_ns)


def cmd_switch(args: argparse.Namespace) -> int:
    from quasar.runtime.switch import run_switch

    return run_switch(
        preset=args.preset,
        model_dir=args.model_dir,
        image=args.image,
        container=args.container,
        port=args.port,
        cache_dir=args.cache_dir,
        draft_dir=args.draft_dir,
        token_map=args.token_map,
        gpu_tier=args.gpu_tier,
        tp=args.tp,
        gpus=args.gpus,
        hicache_size=args.hicache_size,
        hicache_nvme=args.hicache_nvme,
        kv_cache_dtype=args.kv_cache_dtype,
        served_model_name=args.served_model_name,
        api_key=args.api_key,
        adaptive_verify_widths=args.adaptive_verify_widths,
        mem_fraction_static=args.mem_fraction_static,
        restart_policy=args.restart,
        wait_timeout=args.wait_timeout,
        no_wait=args.no_wait,
        dry_run=args.dry_run,
        extra=args.extra,
    )


def cmd_connect(args: argparse.Namespace) -> int:
    from quasar.runtime.connect import run_connect

    return run_connect(
        client=args.client,
        url=args.url,
        model=args.model,
        api_key=args.api_key,
        exec_client=args.exec_client,
    )


def cmd_top(args: argparse.Namespace) -> int:
    from quasar.runtime.top import run_top

    return run_top(
        url=args.url,
        api_key=args.api_key,
        interval=args.interval,
        once=args.once,
        no_gpu=args.no_gpu,
    )


def cmd_card(args: argparse.Namespace) -> int:
    from quasar.runtime.card import generate_benchmark_card

    svg_out = args.svg
    md_out = args.md
    if not svg_out and not md_out:
        base, _ = os.path.splitext(args.report)
        svg_out = f"{base}.svg"
    generate_benchmark_card(
        args.report,
        svg_out=svg_out,
        md_out=md_out,
        gpu_label=args.gpu_label,
        power_w=args.power_w,
        kv_pool=args.kv_pool,
        spec_label=args.spec_label,
        title=args.title,
    )
    if svg_out:
        print(f"[quasar card] Wrote SVG scorecard -> {svg_out}")
    if md_out:
        print(f"[quasar card] Wrote Markdown scorecard -> {md_out}")
    return 0


def cmd_tune_gemm(args: argparse.Namespace) -> int:
    from quasar.runtime.tune_gemm import (
        DEFAULT_M_BUCKETS,
        extract_model_shapes,
        run_cold_l2_sweep,
    )

    shapes = extract_model_shapes(
        args.model_path,
        args.draft_model_path,
        hot_vocab_rows=args.hot_vocab_rows,
    )
    m_buckets = tuple(int(x.strip()) for x in args.m_buckets.split(",") if x.strip()) or DEFAULT_M_BUCKETS
    print(
        f"[quasar tune-gemm] Extracted {len(shapes)} unique (N, K) shapes "
        f"for M buckets {list(m_buckets)} (L2 flush {args.l2_flush_mb} MB):"
    )
    for label, n, k in shapes:
        print(f"  - {label:20s}: N={n:<6d} K={k:<5d}")
    if args.dry_run:
        return 0
    results = run_cold_l2_sweep(
        shapes,
        m_buckets=m_buckets,
        l2_flush_mb=args.l2_flush_mb,
        iters=args.iters,
    )
    if args.out:
        serializable = {f"{n},{k},{m}": v for (n, k, m), v in results.items()}
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(serializable, fh, indent=2)
        print(f"[quasar tune-gemm] Wrote sweep JSON -> {args.out}")
    return 0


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
        card_svg=args.card,
        card_md=args.card_md,
        gpu_label=args.gpu_label,
        power_w=args.power_w,
        kv_pool=args.kv_pool,
        spec_label=args.spec_label,
        dry_run=args.dry_run,
        skip_functional=args.skip_functional,
        needle_depth=args.needle_depth,
        agent_prefix_tokens=args.agent_prefix_tokens,
        unique_prompt=args.unique_prompt,
        unique_prompt_tokens=args.unique_prompt_tokens,
        mixed_effort=args.mixed_effort,
    )


def cmd_eval_kl(args: argparse.Namespace) -> int:
    from quasar.runtime.eval_kl import run_eval_kl

    return run_eval_kl(
        url=args.url,
        model=args.model,
        api_key=args.api_key,
        save_baseline=args.save_baseline,
        baseline_path=args.baseline,
        baseline_url=args.baseline_url,
        baseline_model=args.baseline_model,
        baseline_api_key=args.baseline_api_key,
        max_tokens=args.max_tokens,
        top_logprobs=args.top_logprobs,
        max_kl=args.max_kl,
        min_top1_agree=args.min_top1_agree,
        out_path=args.out,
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
    p_doc.add_argument(
        "--share",
        action="store_true",
        help="Print an anonymized Markdown diagnostic bundle safe to paste into GitHub Issues.",
    )
    p_doc.add_argument(
        "--plan-41f",
        action="store_true",
        default=False,
        help="Print single-GPU DeepSeek-V4.1-Flash (552B/16B active) VRAM + Host-RAM + Direct-NVMe Engram feasibility plan.",
    )
    p_doc.add_argument(
        "--bpw",
        type=float,
        default=None,
        help="Optional routed-expert quantization bpw for --plan-41f (e.g. 1.75, 2.25, 2.65; default: auto-recommend).",
    )
    p_doc.add_argument(
        "--host-ram-gb",
        type=float,
        default=None,
        help="Optional host RAM override in GiB for --plan-41f what-if sizing (default: detected host RAM).",
    )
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
    p_serve.add_argument(
        "--kv-cache-dtype",
        default=None,
        help="KV cache dtype: auto, nvfp4 (fp4), fp8 (fp8_e4m3), or bf16 (default: profile auto).",
    )
    p_serve.add_argument(
        "--quantization",
        default="auto",
        help="Weight quantization method (default: auto-detect from config.json; pass 'none' for BF16/FP16 or 'modelopt_fp4'/'fp8'/'compressed-tensors').",
    )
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
        "--ple-io",
        choices=("auto", "pinned", "file", "direct"),
        default="auto",
        help="Engram / PLE I/O mode: auto (default), pinned (host RAM), file (sparse mmap), or direct (Direct-NVMe pread/O_DIRECT streaming; sets QUASAR_PLE_IO=direct).",
    )
    p_serve.add_argument(
        "--ple-offload-backend",
        choices=("pinned", "file"),
        default=None,
        help="Host backend for --ple-offload-embedding: 'pinned' (default) or 'file' (persistent sparse mmap with verified restart reuse; ideal for GB10/Spark or HMM hosts).",
    )
    p_serve.add_argument(
        "--ple-offload-dir",
        default=None,
        help="Persistent directory for --ple-offload-backend file (defaults to $SGLANG_QWEN4_PLE_FILE_DIR/<model>).",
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
        "--hicache-nvme",
        default=None,
        help="Optional L3 NVMe fast_file HiCache persistence directory (auto-enables L2 DRAM + zero-copy fast_file NVMe).",
    )
    p_serve.add_argument(
        "--hicache-nvme-workers",
        type=int,
        default=8,
        help="Concurrent NVMe read workers for --hicache-nvme fast_file storage (default: 8).",
    )
    p_serve.add_argument(
        "--host-mlock",
        action="store_true",
        default=False,
        help="Page-lock unpinned host KV/Mamba/file-PLE buffers in physical RAM via Linux mlock (Basalt #2115 pattern; graceful fallback on low ulimit -l).",
    )
    p_serve.add_argument(
        "--host-mlock-max-mb",
        type=int,
        default=None,
        help="Optional explicit MiB ceiling for --host-mlock (sets QUASAR_HOST_MLOCK_MAX_MB and enables --host-mlock).",
    )
    p_serve.add_argument(
        "--draft-kv-cache-dtype",
        default=None,
        help="Optional override for speculative draft KV cache dtype (default: fp8_e4m3 for nextn, bf16 for dflash).",
    )
    p_serve.add_argument(
        "--draft-lm-head-dtype",
        choices=("auto", "nvfp4", "fp8", "bf16"),
        default=None,
        help="Draft candidate lm_head precision (auto: NVFP4 Marlin on SM121/GB10, SM120 rowwise-FP8 on PRO 6000/5090; pass 'nvfp4' to opt in on SM120).",
    )
    p_serve.add_argument(
        "--session-pin-ttl",
        type=float,
        default=None,
        help="(Currently a no-op on upstream SGLang bc47ea1a; kept for CLI compatibility) TTL in seconds for agent session-affinity pinning.",
    )
    p_serve.add_argument("--trust-remote-code", action="store_true", default=False)
    p_serve.add_argument(
        "--spec-algo",
        choices=("nextn", "dflash", "none"),
        default=None,
        help="Speculative decoding algorithm: nextn (default for Qwen hybrid profiles), dflash, or none (default for generic models).",
    )
    p_serve.add_argument("--draft-model-path", default=None, help="Draft checkpoint path when --spec-algo dflash")
    p_serve.add_argument("--dflash-block-size", type=int, default=None, help="DFlash2 block size (default: 8 for qwen4-35b, 4 for qwen38)")
    p_serve.add_argument(
        "--adaptive-verify-widths",
        default=None,
        help="Optional opt-in DFlash2 uniform adaptive verify widths (D-cut), e.g. '4,6,8' (sets SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS).",
    )
    p_serve.add_argument(
        "--adaptive-verify-bs-caps",
        default=None,
        help="Optional per-concurrency max verify width caps, e.g. '1:12,2:8,4:8,8:6,16:6' (sets SGLANG_DFLASH_ADAPTIVE_VERIFY_BS_CAPS; enables B=12 C1 turbo without C4-C16 regression).",
    )
    p_serve.add_argument(
        "--adaptive-verify-min-survival",
        type=float,
        default=None,
        help="Optional DFlash2 cumulative-survival cutoff in [0.0, 1.0] to prune low-probability tail verify slots (sets SGLANG_DFLASH_ADAPTIVE_VERIFY_MIN_SURVIVAL).",
    )
    p_serve.add_argument(
        "--reasoning-effort-kv-budget",
        default=None,
        help="(Currently a no-op on upstream SGLang bc47ea1a; kept for CLI compatibility) Optional per-tier KV quota caps, e.g. 'high=0.35,medium=0.65'.",
    )
    p_serve.add_argument(
        "--b12x-moe-min-tokens",
        type=int,
        default=None,
        help="SM12x FlashInfer B12x NVFP4 W4A4 prefill MoE threshold (default: 256 on SM12x; pass 0 to disable).",
    )
    p_serve.add_argument(
        "--dflash-draft-kv-ring",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable fixed-size DFlash2 Draft KV ring with trtllm_mha (~0.18-0.38 GB vs 12-38 GB; auto-enabled on SM12x sliding-window DFlash2, including alongside --hicache-nvme).",
    )
    p_serve.add_argument(
        "--mamba-prompt-end-checkpoint",
        action="store_true",
        default=False,
        help="Use hybrid-cache checkpoint level 2 + prompt-end checkpoint (SGLang PR #55555 backport) to prevent intermediate prefill chunks from thrashing Mamba slots while keeping exact multi-turn prompt-end reuse.",
    )
    p_serve.add_argument("--max-running-requests", type=int, default=None)
    p_serve.add_argument("--chunked-prefill-size", type=int, default=None, help="Chunked prefill size (default: auto per profile — 4096 for qwen38/qwen4-flash-next, 2048 otherwise)")
    p_serve.add_argument(
        "--enable-mixed-chunk",
        action="store_true",
        default=False,
        help="Fold incoming prefill chunks into active decode steps (safe on QSA via patch 0061 straddled extend compression; lowers mixed-load TTFT).",
    )
    p_serve.add_argument(
        "--prefill-cuda-graph-bs",
        nargs="+",
        default=None,
        help="Prefill CUDA graph token bucket(s), space- or comma-separated (e.g. '512 1024 4096' or '512,1024,4096'; default: [chunked_prefill_size]; pass '0' or '--disable-prefill-cuda-graph' in extra to disable).",
    )
    p_serve.add_argument("--served-model-name", default=None, help="Exposed OpenAI/Anthropic model ID (e.g. qwen4-35b-a3b or qwen38-flash-next)")
    p_serve.add_argument("--api-key", default=None, help="Optional Bearer API key required for HTTP endpoints (recommended for Colab tunnels)")
    p_serve.add_argument("--token-map", default=None, help="Optional FR-Spec 96K hot-vocab .pt token map path")
    p_serve.add_argument("--dry-run", action="store_true")
    p_serve.add_argument("extra", nargs=argparse.REMAINDER)
    p_serve.set_defaults(func=cmd_serve)

    p_run = sub.add_parser(
        "run",
        help="Ollama-style 1-command launcher: download preset/HF model + auto-size GPU + serve",
    )
    p_run.add_argument(
        "target",
        help="Preset (qwen4-35b, qwen4-35b-dflash, qwen4-35b-8m-dflash, qwen4-35b-8m, qwen38), HuggingFace org/repo, or local directory.",
    )
    p_run.add_argument("--models-dir", default="~/.cache/quasar/models", help="Local cache directory for downloaded checkpoints")
    p_run.add_argument("--profile", choices=tuple(_PROFILE_ALIASES.keys()), default="auto")
    p_run.add_argument("--gpu-tier", choices=GPU_TIER_CHOICES, default="auto")
    p_run.add_argument("--tp", type=int, default=1)
    p_run.add_argument("--host", default="0.0.0.0")
    p_run.add_argument("--port", type=int, default=30000)
    p_run.add_argument(
        "--kv-cache-dtype",
        default=None,
        help="KV cache dtype: auto, nvfp4 (fp4), fp8 (fp8_e4m3), or bf16",
    )
    p_run.add_argument("--spec-algo", choices=("nextn", "dflash", "none"), default=None)
    p_run.add_argument("--draft-model-path", default=None)
    p_run.add_argument("--dflash-block-size", type=int, default=None)
    p_run.add_argument("--adaptive-verify-widths", default=None, help="Optional DFlash2 adaptive verify widths (e.g. '4,6,8')")
    p_run.add_argument(
        "--ple-io",
        choices=("auto", "pinned", "file", "direct"),
        default="auto",
        help="Engram / PLE I/O mode: auto (default), pinned, file, or direct (sets QUASAR_PLE_IO=direct).",
    )
    p_run.add_argument("--hicache-size", type=int, default=None)
    p_run.add_argument("--hicache-nvme", default=None, help="Optional L3 NVMe fast_file HiCache directory")
    p_run.add_argument("--hicache-nvme-workers", type=int, default=8)
    p_run.add_argument("--served-model-name", default=None)
    p_run.add_argument("--api-key", default=None)
    p_run.add_argument("--token-map", default=None)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("extra", nargs="*", help="Extra SGLang args (pass after `--`)")
    p_run.set_defaults(func=cmd_run)

    p_switch = sub.add_parser(
        "switch",
        help="Hot-switch the active Quasar Docker container between presets (qwen38, qwen4-35b-dflash, qwen4-35b-dmtp, qwen4-35b-8m)",
    )
    from quasar.runtime.switch import SWITCH_PRESETS

    p_switch.add_argument("preset", choices=tuple(SWITCH_PRESETS.keys()), help="Target model/speculative preset")
    p_switch.add_argument("--model-dir", required=True, help="Host path to target NVFP4 checkpoint directory")
    p_switch.add_argument("--draft-dir", default=None, help="Host path to DFlash2 / DMTP draft checkpoint directory")
    p_switch.add_argument("--token-map", default=None, help="Optional host path to 96K FR-Spec .pt token map")
    p_switch.add_argument("--image", default="ghcr.io/lesilva/quasar:latest", help="Docker image tag (default: ghcr.io/lesilva/quasar:latest)")
    p_switch.add_argument("--container", default="quasar-active", help="Docker container name to replace (default: quasar-active)")
    p_switch.add_argument("--port", type=int, default=30000, help="Host/container HTTP port (default: 30000)")
    p_switch.add_argument("--cache-dir", default="/var/cache/quasar", help="Host cache dir for FlashInfer/Triton/DeepGEMM")
    p_switch.add_argument("--gpu-tier", choices=GPU_TIER_CHOICES, default="auto")
    p_switch.add_argument("--tp", type=int, default=1)
    p_switch.add_argument("--gpus", default=None, help="Docker --gpus value (default: device=0 for tp=1, all for tp>1)")
    p_switch.add_argument("--hicache-size", type=int, default=None, help="Optional L2 Host-RAM HiCache size in GB")
    p_switch.add_argument("--hicache-nvme", default=None, help="Optional host L3 NVMe fast_file HiCache directory (mounted at /hicache-nvme)")
    p_switch.add_argument(
        "--kv-cache-dtype",
        default=None,
        help="KV cache dtype: auto, nvfp4 (fp4), fp8 (fp8_e4m3), or bf16",
    )
    p_switch.add_argument("--served-model-name", default=None)
    p_switch.add_argument("--api-key", default=None)
    p_switch.add_argument("--adaptive-verify-widths", default=None)
    p_switch.add_argument("--mem-fraction-static", type=float, default=None)
    p_switch.add_argument(
        "--restart",
        choices=("unless-stopped", "always", "on-failure", "no"),
        default="unless-stopped",
        help="Docker --restart policy for the switched container (default: unless-stopped)",
    )
    p_switch.add_argument("--wait-timeout", type=int, default=300, help="Seconds to wait for /health (default: 300)")
    p_switch.add_argument("--no-wait", action="store_true", help="Return immediately after starting container")
    p_switch.add_argument("--dry-run", action="store_true")
    p_switch.add_argument("extra", nargs="*", help="Extra SGLang args (pass after `--`)")
    p_switch.set_defaults(func=cmd_switch)

    p_conn = sub.add_parser(
        "connect",
        help="Print or launch ready-to-use client configs (claude-code, cursor, cline, open-webui, openai, anthropic)",
    )
    p_conn.add_argument("client", choices=CLIENT_CHOICES, help="Target coding agent, UI, or SDK")
    p_conn.add_argument("--url", default="http://127.0.0.1:30000", help="Quasar server or Colab tunnel URL")
    p_conn.add_argument("--model", default="auto", help="Model ID or 'auto' to query /v1/models")
    p_conn.add_argument("--api-key", default=None, help="Optional Bearer / x-api-key token")
    p_conn.add_argument("--exec", dest="exec_client", action="store_true", help="Launch client directly (claude-code)")
    p_conn.set_defaults(func=cmd_connect)

    p_top = sub.add_parser("top", help="Live terminal telemetry dashboard (tok/s, KV pool, spec accept, GPU W/VRAM)")
    p_top.add_argument("--url", default="http://127.0.0.1:30000", help="Server base URL")
    p_top.add_argument("--api-key", default=None, help="Optional Bearer / x-api-key token")
    p_top.add_argument("--interval", type=float, default=1.0, help="Refresh interval in seconds (default: 1.0)")
    p_top.add_argument("--once", action="store_true", help="Render a single non-interactive snapshot and exit")
    p_top.add_argument("--no-gpu", action="store_true", help="Skip local nvidia-smi polling (useful for remote Colab tunnels)")
    p_top.set_defaults(func=cmd_top)

    p_card = sub.add_parser("card", help="Render a shareable dark-mode SVG/Markdown scorecard from a `quasar bench` JSON report")
    p_card.add_argument("report", help="Path to `quasar bench --out report.json`")
    p_card.add_argument("-o", "--svg", default=None, help="Output SVG file path (default: <report>.svg)")
    p_card.add_argument("--md", default=None, help="Optional output Markdown scorecard path")
    p_card.add_argument("--gpu-label", default=None, help="Custom GPU label (e.g. '1x RTX PRO 6000D 84GB')")
    p_card.add_argument("--power-w", type=int, default=None, help="Optional GPU power cap in Watts (e.g. 350)")
    p_card.add_argument("--kv-pool", default=None, help="Optional KV pool note (e.g. '1.71M NVFP4' or '8.0M NVFP4')")
    p_card.add_argument("--spec-label", default=None, help="Optional spec decoding note (e.g. 'DFlash2 bs=8' or 'NEXTN')")
    p_card.add_argument("--title", default=None, help="Optional custom card title")
    p_card.set_defaults(func=cmd_card)

    p_bench = sub.add_parser("bench", help="Run built-in Quasar functional + throughput + needle benchmark suite")
    p_bench.add_argument("--url", default="http://127.0.0.1:30000", help="Server base URL")
    p_bench.add_argument("--model", default="auto", help="Model ID or 'auto' to query /v1/models")
    p_bench.add_argument("--suite", choices=("quick", "full", "long", "agent"), default="quick", help="Benchmark suite depth (quick, full, long, or multi-turn coding agent)")
    p_bench.add_argument("--max-tokens", type=int, default=256, help="Max completion tokens for concurrency sweeps")
    p_bench.add_argument(
        "--unique-prompt",
        action="store_true",
        default=False,
        help="Use distinct zero-shared-prefix system+user prompts (>=256 tok) per concurrent slot so RadixCache hits are guaranteed 0%%",
    )
    p_bench.add_argument(
        "--unique-prompt-tokens",
        type=int,
        default=256,
        help="Target unique context tokens per slot when --unique-prompt is enabled (default: 256)",
    )
    p_bench.add_argument("--agent-prefix-tokens", type=int, default=16000, help="Target shared synthetic repo prefix tokens for --suite agent (default: 16000)")
    p_bench.add_argument(
        "--mixed-effort",
        action="store_true",
        default=False,
        help="In --suite agent, alternate reasoning_effort='high' and 'low' across concurrent slots (with per-slot x-session-id) to test --reasoning-effort-kv-budget fairness",
    )
    p_bench.add_argument("--needle-tokens", type=int, default=None, help="Optional extra long-context needle length (e.g. 845000)")
    p_bench.add_argument("--out", default=None, help="Optional output JSON report path")
    p_bench.add_argument("--card", default=None, help="Optional output shareable SVG scorecard path (e.g. bench.svg)")
    p_bench.add_argument("--card-md", default=None, help="Optional output Markdown scorecard path (e.g. bench.md)")
    p_bench.add_argument("--gpu-label", default=None, help="Custom GPU label on generated scorecard")
    p_bench.add_argument("--power-w", type=int, default=None, help="GPU power cap in Watts on generated scorecard")
    p_bench.add_argument("--kv-pool", default=None, help="KV pool label on generated scorecard")
    p_bench.add_argument("--spec-label", default=None, help="Speculative decoding label on generated scorecard")
    p_bench.add_argument("--compare", default=None, help="Baseline JSON report path for automated A/B diff & regression gating")
    p_bench.add_argument("--candidate", default=None, help="Optional existing candidate JSON report path (offline diff with --compare or --card)")
    p_bench.add_argument("--max-regression-pct", type=float, default=5.0, help="Fail A/B gate if any single throughput metric regresses more than this percent (default: 5.0)")
    p_bench.add_argument("--min-gain-pct", type=float, default=0.0, help="Fail A/B gate if geometric-mean gain is below this percent (default: 0.0; use 3.0 for feature adoption bar)")
    p_bench.add_argument("--api-key", default=None, help="Optional Bearer / x-api-key token for authenticated servers")
    p_bench.add_argument("--skip-functional", action="store_true", help="Skip functional/VL/Anthropic gates (for cross-engine text throughput benchmarks)")
    p_bench.add_argument("--needle-depth", type=float, default=0.50, help="Relative depth (0.05..0.95) for needle insertion in diverse haystack (default: 0.50)")
    p_bench.add_argument("--dry-run", action="store_true", help="Print planned suite without sending HTTP requests")
    p_bench.set_defaults(func=cmd_bench)

    p_eval = sub.add_parser(
        "eval-kl",
        help="Logprobs KL-divergence & top-1 agreement quality gate against a baseline capture or server",
    )
    p_eval.add_argument("--url", default="http://127.0.0.1:30000", help="Candidate OpenAI-compatible server base URL")
    p_eval.add_argument("--model", default="auto", help="Candidate model ID or 'auto' to query /v1/models")
    p_eval.add_argument("--api-key", default=None, help="Optional Bearer / x-api-key token for candidate server")
    p_eval.add_argument("--save-baseline", default=None, help="Save baseline prompt tokens + top-5 logprobs to JSON path")
    p_eval.add_argument("--baseline", default=None, help="Saved baseline JSON path to compare candidate against")
    p_eval.add_argument("--baseline-url", default=None, help="Live baseline server URL to query and compare against")
    p_eval.add_argument("--baseline-model", default="auto", help="Model ID for --baseline-url (default: auto)")
    p_eval.add_argument("--baseline-api-key", default=None, help="Optional API key for --baseline-url")
    p_eval.add_argument("--max-tokens", type=int, default=64, help="Max completion tokens per prompt (default: 64)")
    p_eval.add_argument("--top-logprobs", type=int, default=5, help="Top-K logprobs per token (default: 5)")
    p_eval.add_argument("--max-kl", type=float, default=0.05, help="Maximum allowed mean symmetric KL divergence (default: 0.05)")
    p_eval.add_argument("--min-top1-agree", type=float, default=0.90, help="Minimum allowed top-1 token agreement rate (default: 0.90)")
    p_eval.add_argument("--out", default=None, help="Optional output JSON path for comparison report")
    p_eval.add_argument("--dry-run", action="store_true", help="Print prompt battery and gate thresholds without HTTP calls")
    p_eval.set_defaults(func=cmd_eval_kl)

    p_tune = sub.add_parser(
        "tune-gemm",
        help="Day-0 SM120 cold-L2 wide_gemm autotuner from any model/draft config.json",
    )
    p_tune.add_argument("--model-path", required=True, help="Target model directory or config.json")
    p_tune.add_argument("--draft-model-path", default=None, help="Optional DFlash2 draft model directory or config.json")
    p_tune.add_argument("--m-buckets", default="32,48,64,96,128", help="Comma-separated M buckets (default: 32,48,64,96,128)")
    p_tune.add_argument("--hot-vocab-rows", type=int, default=99328, help="Dynamic FR-Spec hot vocab rows (default: 99328; 0 to skip)")
    p_tune.add_argument("--l2-flush-mb", type=int, default=200, help="Cold-L2 flush buffer size in MB (default: 200)")
    p_tune.add_argument("--iters", type=int, default=10, help="Timed iterations per candidate (default: 10)")
    p_tune.add_argument("--out", default=None, help="Optional JSON output path")
    p_tune.add_argument("--dry-run", action="store_true", help="Extract and print shapes without running CUDA kernels")
    p_tune.set_defaults(func=cmd_tune_gemm)

    from quasar.runtime.regression import register_regression_subparser

    register_regression_subparser(sub)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
