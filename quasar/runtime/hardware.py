"""Hardware discovery, GPU-tier auto-sizing, and `quasar doctor` diagnostics.

Supports single- and multi-GPU deployments across NVIDIA Blackwell SM12x GPUs
(RTX PRO 6000 96 GB, RTX PRO 6000D 84 GB, RTX PRO 5000 72/48 GB, RTX 5090/5090D 32 GB,
DGX Spark / GB10 128 GB UMA) as well as graceful fallback on SM90/SM100 GPUs.
"""
from __future__ import annotations

import dataclasses
import glob
import json
import os
import subprocess
from typing import Any, Optional, Tuple


@dataclasses.dataclass(frozen=True)
class GpuDevice:
    index: int
    name: str
    vram_gib: float
    cc_major: int
    cc_minor: int
    sm_count: int
    is_uma: bool = False

    @property
    def cc_str(self) -> str:
        return f"sm_{self.cc_major}{self.cc_minor}"

    @property
    def is_sm120(self) -> bool:
        return self.cc_major == 12 and self.cc_minor == 0

    @property
    def is_sm12x(self) -> bool:
        return self.cc_major == 12 and self.cc_minor in (0, 1)


@dataclasses.dataclass(frozen=True)
class HardwareSnapshot:
    gpus: tuple[GpuDevice, ...]
    host_ram_gib: float
    tier: str
    tp_size: int
    simulated: bool = False

    @property
    def primary(self) -> Optional[GpuDevice]:
        return self.gpus[0] if self.gpus else None

    @property
    def per_gpu_vram_gib(self) -> float:
        return self.gpus[0].vram_gib if self.gpus else 96.0

    @property
    def total_vram_gib(self) -> float:
        return self.per_gpu_vram_gib * max(1, self.tp_size)

    @property
    def is_uma(self) -> bool:
        return bool(self.gpus and self.gpus[0].is_uma)

    @property
    def is_sm120(self) -> bool:
        return bool(self.gpus and self.gpus[0].is_sm120)

    @property
    def is_sm12x(self) -> bool:
        return bool(self.gpus and self.gpus[0].is_sm12x)


@dataclasses.dataclass(frozen=True)
class ProfilePlan:
    profile: str
    context_length: int
    max_total_tokens: int
    mem_fraction_static: float
    max_mamba_cache_size: int
    max_running_requests: int
    ple_offload: bool
    ple_offload_token_embedding: bool
    dflash_block_size: int
    tp_size: int
    fits: bool
    estimated_kv_note: str
    warnings: tuple[str, ...] = ()
    ple_offload_backend: Optional[str] = None
    kv_cache_dtype: str = "auto"
    qsa_indexer_dtype: Optional[str] = None
    chunked_prefill_size: int = 2048
    spec_algo_default: str = "none"
    tool_call_parser: Optional[str] = None
    reasoning_parser: Optional[str] = None
    is_hybrid_qwen: bool = False
    preserve_multimodal: bool = False
    env_defaults: tuple[tuple[str, str], ...] = ()


# Audited SM12x Day-0 model architecture matrix backed by sglang@3f85a4d3.
SGLANG_SM12X_MODEL_MATRIX: dict[str, dict[str, Any]] = {
    "qwen4-flash-next": {
        "display_name": "Qwen4 Flash-Next (Qwen4Exp GDN + QSA + PLE)",
        "sglang_classes": ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLMMTP"),
        "model_types": ("qwen4_exp", "qwen4_exp_text", "qwen4_flash_next", "qwen4_flash", "qwen4_next"),
        "kv_cache_dtype": "nvfp4",
        "qsa_indexer_dtype": "fp8_e4m3",
        "tool_call_parser": "qwen4",
        "reasoning_parser": "qwen3",
        "multimodal": True,
        "mla": False,
        "hybrid_qwen": True,
    },
    "qwen38-512k": {
        "display_name": "Qwen3.8 Flash-Next 85B-A10B (Qwen4Exp)",
        "sglang_classes": ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLMMTP"),
        "model_types": ("qwen4_exp", "qwen4_exp_text"),
        "kv_cache_dtype": "nvfp4",
        "qsa_indexer_dtype": "fp8_e4m3",
        "tool_call_parser": "qwen3_coder",
        "reasoning_parser": "qwen3",
        "multimodal": True,
        "mla": False,
        "hybrid_qwen": True,
    },
    "agent-venus-125b": {
        "display_name": "Agent-Venus-125BA6B (Qwen4Exp 256K Native + MTP)",
        "sglang_classes": ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLMMTP"),
        "model_types": ("qwen4_exp", "qwen4_exp_text"),
        "kv_cache_dtype": "nvfp4",
        "qsa_indexer_dtype": "fp8_e4m3",
        "tool_call_parser": "qwen3_coder",
        "reasoning_parser": "qwen3",
        "multimodal": True,
        "mla": False,
        "hybrid_qwen": True,
    },
    "agent-venus-35b": {
        "display_name": "Agent-Venus-35BA3B (Qwen4Moe 1M Native + MTP)",
        "sglang_classes": ("Qwen4MoeForConditionalGeneration", "Qwen4ForConditionalGeneration"),
        "model_types": ("qwen4_moe", "qwen4_moe_text", "qwen4"),
        "kv_cache_dtype": "nvfp4",
        "qsa_indexer_dtype": "fp8_e4m3",
        "tool_call_parser": "qwen4",
        "reasoning_parser": "qwen3",
        "multimodal": True,
        "mla": False,
        "hybrid_qwen": True,
    },
    "qwen4-35b-1m": {
        "display_name": "Qwen4-35B-A3B (1M-12M NVFP4 KV)",
        "sglang_classes": ("Qwen4MoeForConditionalGeneration", "Qwen4ForConditionalGeneration"),
        "model_types": ("qwen4_moe", "qwen4_moe_text", "qwen4"),
        "kv_cache_dtype": "nvfp4",
        "qsa_indexer_dtype": "fp8_e4m3",
        "tool_call_parser": "qwen4",
        "reasoning_parser": "qwen3",
        "multimodal": True,
        "mla": False,
        "hybrid_qwen": True,
    },
    "gemma4-26b": {
        "display_name": "Gemma-4-26B-A4B MoE / Multimodal",
        "sglang_classes": (
            "Gemma4ForCausalLM",
            "Gemma4ForConditionalGeneration",
            "Gemma4UnifiedForConditionalGeneration",
        ),
        "model_types": ("gemma4", "gemma4_text", "gemma4_moe", "gemma4_unified"),
        "kv_cache_dtype": "auto",
        "qsa_indexer_dtype": None,
        "tool_call_parser": "gemma4",
        "reasoning_parser": "gemma4",
        "multimodal": True,
        "mla": False,
        "hybrid_qwen": False,
    },
    "glm5-flash": {
        "display_name": "GLM-4.7 / GLM-5-Flash (MLA / MoE)",
        "sglang_classes": (
            "Glm4MoeForCausalLM",
            "GlmMoeDsaForCausalLM",
            "Glm4MoeLiteForCausalLM",
            "Glm4vMoeForConditionalGeneration",
            "Glm5NextForConditionalGeneration",
        ),
        "model_types": (
            "glm4_moe",
            "glm4_moe_lite",
            "glm_moe_dsa",
            "glm4v_moe",
            "glm47_moe",
            "glm5",
            "glm5_moe",
            "glm5_next",
            "glm5_next_text",
        ),
        "kv_cache_dtype": "auto",
        "qsa_indexer_dtype": None,
        "tool_call_parser": "glm47",
        "tool_call_parser_aliases": ("glm45", "glm47", "glm", "qwen"),
        "reasoning_parser": "glm45",
        "multimodal": True,
        "mla": True,
        "hybrid_qwen": False,
    },
    "deepseek-flash": {
        "display_name": "DeepSeek-V3 / V4-Flash (MLA / MoE)",
        "sglang_classes": (
            "DeepseekV2ForCausalLM",
            "DeepseekV3ForCausalLM",
            "DeepseekV32ForCausalLM",
            "DeepseekV4ForCausalLM",
        ),
        "model_types": (
            "deepseek_v2",
            "deepseek_v3",
            "deepseek_v32",
            "deepseek_v4",
            "deepseek_v41",
            "deepseek_vl_v2",
        ),
        "kv_cache_dtype": "auto",
        "qsa_indexer_dtype": None,
        "tool_call_parser": "deepseekv32",
        "reasoning_parser": "deepseek-v3",
        "multimodal": False,
        "mla": True,
        "hybrid_qwen": False,
    },
    "mistral5-nano": {
        "display_name": "Mistral 5 Nano / NemoChonk-Nano-95B-A7B (GDP + Sparse MQA + MXFP4 MoE)",
        "sglang_classes": (
            "MistralLarge5ForConditionalGeneration",
            "MistralLarge5MTP",
        ),
        "model_types": (
            "mistral_large_5",
            "mistral_large_5_text",
        ),
        "kv_cache_dtype": "fp4_e4m3_block16",
        "qsa_indexer_dtype": None,
        "tool_call_parser": "auto",
        "reasoning_parser": "auto",
        "multimodal": True,
        "mla": False,
        "hybrid_qwen": False,
    },
}

DAY0_PROFILE_CHOICES = (
    "qwen38-512k",
    "agent-venus-125b",
    "agent-venus-125b-512k",
    "agent-venus-125b-high-kv",
    "agent-venus-35b",
    "agent-venus-35b-8m",
    "qwen4-35b-1m",
    "qwen4-35b-8m",
    "qwen4-35b-12m",
    "qwen4-flash-next",
    "qwen4-generic",
    "mistral5-nano",
    "gemma4-26b",
    "glm5-flash",
    "deepseek-flash",
    "generic",
)


_TIER_SPECS: dict[str, tuple[str, float, int, int, int, bool]] = {
    # alias -> (display_name, vram_gib, cc_major, cc_minor, sm_count, is_uma)
    "96g": ("NVIDIA RTX PRO 6000 Blackwell (96 GB)", 95.6, 12, 0, 188, False),
    "pro6000": ("NVIDIA RTX PRO 6000 Blackwell (96 GB)", 95.6, 12, 0, 188, False),
    "84g": ("NVIDIA RTX PRO 6000D Blackwell (84 GB)", 83.6, 12, 0, 156, False),
    "pro6000d": ("NVIDIA RTX PRO 6000D Blackwell (84 GB)", 83.6, 12, 0, 156, False),
    "72g": ("NVIDIA RTX PRO 5000 Blackwell (72 GB)", 71.6, 12, 0, 110, False),
    "pro5000-72g": ("NVIDIA RTX PRO 5000 Blackwell (72 GB)", 71.6, 12, 0, 110, False),
    "48g": ("NVIDIA RTX PRO 5000 Blackwell (48 GB)", 47.6, 12, 0, 110, False),
    "pro5000-48g": ("NVIDIA RTX PRO 5000 Blackwell (48 GB)", 47.6, 12, 0, 110, False),
    "32g": ("NVIDIA GeForce RTX 5090 / 5090D (32 GB)", 31.8, 12, 0, 170, False),
    "rtx5090": ("NVIDIA GeForce RTX 5090 / 5090D (32 GB)", 31.8, 12, 0, 170, False),
    "uma128g": ("NVIDIA GB10 / DGX Spark (128 GB UMA)", 128.0, 12, 1, 48, True),
    "gb10": ("NVIDIA GB10 / DGX Spark (128 GB UMA)", 128.0, 12, 1, 48, True),
    "sm100": ("NVIDIA Blackwell B200/B300 (180 GB)", 180.0, 10, 0, 148, False),
    "sm90": ("NVIDIA Hopper H100/H200 (80 GB)", 80.0, 9, 0, 132, False),
}

GPU_TIER_CHOICES = ("auto", "96g", "84g", "72g", "48g", "32g", "uma128g", "sm100", "sm90")


def _canonical_tier(vram_gib: float, cc_major: int, cc_minor: int, is_uma: bool) -> str:
    if is_uma or (cc_major == 12 and cc_minor == 1):
        return "uma128g"
    if cc_major == 10:
        return "sm100"
    if cc_major == 9:
        return "sm90"
    if vram_gib >= 90.0:
        return "96g"
    if vram_gib >= 78.0:
        return "84g"
    if vram_gib >= 64.0:
        return "72g"
    if vram_gib >= 42.0:
        return "48g"
    return "32g"


def _detect_host_ram_gib() -> float:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024.0 * 1024.0), 1)
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and psize > 0:
            return round((pages * psize) / (1024.0**3), 1)
    except (AttributeError, ValueError, OSError):
        pass
    return 0.0


def _estimate_sm_count(name: str) -> int:
    upper = name.upper()
    if "6000D" in upper:
        return 156
    if "PRO 6000" in upper:
        return 188
    if "5090" in upper:
        return 170
    if "PRO 5000" in upper:
        return 110
    if "GB10" in upper:
        return 48
    if "B200" in upper or "B300" in upper:
        return 148
    if "H100" in upper or "H200" in upper:
        return 132
    return 0


def _probe_gpus_nvml() -> tuple[GpuDevice, ...]:
    """Fast (~15 ms) zero-torch, zero-CUDA-context GPU probe via libnvidia-ml."""
    import ctypes

    visible_raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible_indices: Optional[list[int]] = None
    if visible_raw is not None:
        raw = visible_raw.strip()
        if raw in ("", "-1"):
            return ()
        try:
            visible_indices = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
        except ValueError:
            # UUID / MIG string: defer to nvidia-smi or torch fallback.
            return ()

    lib = None
    for soname in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
        try:
            lib = ctypes.CDLL(soname)
            break
        except OSError:
            continue
    if lib is None:
        return ()

    class _NvmlMemory(ctypes.Structure):
        _fields_ = [
            ("total", ctypes.c_ulonglong),
            ("free", ctypes.c_ulonglong),
            ("used", ctypes.c_ulonglong),
        ]

    if lib.nvmlInit_v2() != 0:
        return ()
    try:
        count = ctypes.c_uint(0)
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0 or count.value == 0:
            return ()
        indices = visible_indices if visible_indices is not None else list(range(count.value))
        devs: list[GpuDevice] = []
        for out_idx, dev_idx in enumerate(indices):
            if dev_idx < 0 or dev_idx >= count.value:
                continue
            handle = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(dev_idx), ctypes.byref(handle)) != 0:
                continue
            name_buf = ctypes.create_string_buffer(128)
            if lib.nvmlDeviceGetName(handle, name_buf, ctypes.c_uint(128)) != 0:
                continue
            name = name_buf.value.decode("utf-8", errors="replace").strip()
            mem = _NvmlMemory()
            if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) != 0:
                continue
            major = ctypes.c_int(0)
            minor = ctypes.c_int(0)
            if (
                lib.nvmlDeviceGetCudaComputeCapability(
                    handle, ctypes.byref(major), ctypes.byref(minor)
                )
                != 0
            ):
                continue
            vram_gib = round(mem.total / (1024.0**3), 1)
            is_uma = (major.value == 12 and minor.value == 1) or ("GB10" in name.upper())
            devs.append(
                GpuDevice(
                    index=out_idx,
                    name=name,
                    vram_gib=vram_gib,
                    cc_major=int(major.value),
                    cc_minor=int(minor.value),
                    sm_count=_estimate_sm_count(name),
                    is_uma=is_uma,
                )
            )
        return tuple(devs)
    except Exception:
        return ()
    finally:
        try:
            lib.nvmlShutdown()
        except Exception:
            pass


def _probe_live_gpus() -> tuple[GpuDevice, ...]:
    # 1. Prefer zero-import ctypes NVML (~15 ms, avoids importing torch + creating a
    #    throwaway CUDA context in the `quasar serve` wrapper before exec'ing SGLang).
    nvml_devs = _probe_gpus_nvml()
    if nvml_devs:
        return nvml_devs

    # 2. Fallback to nvidia-smi CLI (~40 ms, also zero-torch / zero-CUDA-context).
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        devs = []
        for line in out.strip().splitlines():
            parts = [s.strip() for s in line.split(",")]
            if len(parts) < 4:
                continue
            idx = int(parts[0])
            name = parts[1]
            vram_gib = round(float(parts[2]) / 1024.0, 1)
            cc_parts = parts[3].split(".")
            major = int(cc_parts[0])
            minor = int(cc_parts[1]) if len(cc_parts) > 1 else 0
            is_uma = (major == 12 and minor == 1) or ("GB10" in name.upper())
            devs.append(GpuDevice(idx, name, vram_gib, major, minor, _estimate_sm_count(name), is_uma))
        if devs:
            return tuple(devs)
    except Exception:
        pass

    # 3. Final fallback: torch.cuda (when NVML/nvidia-smi unavailable or UUID mask active).
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            devs = []
            for idx in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(idx)
                name = str(p.name)
                is_uma = (p.major == 12 and p.minor == 1) or ("GB10" in name.upper())
                devs.append(
                    GpuDevice(
                        index=idx,
                        name=name,
                        vram_gib=round(p.total_memory / (1024.0**3), 1),
                        cc_major=int(p.major),
                        cc_minor=int(p.minor),
                        sm_count=int(p.multi_processor_count),
                        is_uma=is_uma,
                    )
                )
            return tuple(devs)
    except Exception:
        pass

    return ()


def detect_hardware(
    gpu_tier: str = "auto",
    tp_size: Optional[int] = None,
) -> HardwareSnapshot:
    """Probe live GPU hardware or construct a deterministic virtual GPU tier."""
    host_ram = _detect_host_ram_gib()
    tier_key = (gpu_tier or "auto").lower()

    if tier_key != "auto":
        if tier_key not in _TIER_SPECS:
            raise ValueError(
                f"Unknown --gpu-tier {gpu_tier!r} (expected one of {GPU_TIER_CHOICES})"
            )
        name, vram, maj, mn, sms, is_uma = _TIER_SPECS[tier_key]
        tp = max(1, int(tp_size or 1))
        gpus = tuple(GpuDevice(i, name, vram, maj, mn, sms, is_uma) for i in range(tp))
        return HardwareSnapshot(
            gpus=gpus,
            host_ram_gib=host_ram,
            tier=_canonical_tier(vram, maj, mn, is_uma),
            tp_size=tp,
            simulated=True,
        )

    live = _probe_live_gpus()
    if live:
        tp = max(1, int(tp_size or 1))
        g0 = live[0]
        return HardwareSnapshot(
            gpus=live,
            host_ram_gib=host_ram,
            tier=_canonical_tier(g0.vram_gib, g0.cc_major, g0.cc_minor, g0.is_uma),
            tp_size=tp,
            simulated=False,
        )

    # No CUDA device detected (e.g. macOS/CPU CI dry-run): default to 96G reference tier.
    name, vram, maj, mn, sms, is_uma = _TIER_SPECS["96g"]
    tp = max(1, int(tp_size or 1))
    gpus = tuple(GpuDevice(i, name, vram, maj, mn, sms, is_uma) for i in range(tp))
    return HardwareSnapshot(
        gpus=gpus,
        host_ram_gib=host_ram,
        tier="96g",
        tp_size=tp,
        simulated=True,
    )


def _detect_config_quantization(raw: dict[str, Any], model_dir: Optional[str] = None) -> Optional[str]:
    """Detect weight quantization method from config.json / hf_quant_config.json."""
    qcfg = raw.get("quantization_config")
    if isinstance(qcfg, dict):
        qm = str(qcfg.get("quant_method") or "").lower()
        algo = str(qcfg.get("quant_algo") or "").upper()
        qcfg_blob = json.dumps(qcfg).upper()
        if qm == "modelopt":
            if algo == "MIXED_PRECISION":
                return "modelopt_mixed"
            if "FP4" in algo or "NVFP4" in qcfg_blob or '"NUM_BITS": 4' in qcfg_blob:
                return "modelopt_fp4"
            if model_dir:
                hf_q = os.path.join(model_dir, "hf_quant_config.json")
                if os.path.isfile(hf_q):
                    try:
                        with open(hf_q, encoding="utf-8") as fh:
                            hq_text = fh.read().upper()
                        if "MIXED_PRECISION" in hq_text:
                            return "modelopt_mixed"
                        if "FP4" in hq_text:
                            return "modelopt_fp4"
                    except OSError:
                        pass
            return "modelopt_fp8"
        if qm in ("modelopt_fp4", "modelopt_fp8", "modelopt_mixed", "fp8", "compressed-tensors", "awq", "gptq", "w8a8_int8"):
            return qm
    if model_dir:
        hf_q = os.path.join(model_dir, "hf_quant_config.json")
        if os.path.isfile(hf_q):
            try:
                with open(hf_q, encoding="utf-8") as fh:
                    hq = json.load(fh)
                q_algo = str((hq.get("quantization") or {}).get("quant_algo") or "").upper()
                if q_algo == "MIXED_PRECISION":
                    return "modelopt_mixed"
                if "FP4" in q_algo:
                    return "modelopt_fp4"
                if "FP8" in q_algo:
                    return "fp8"
            except (OSError, ValueError):
                pass
    return None


def _is_mistral5_params_dict(raw: dict[str, Any]) -> bool:
    """Return True if a Mistral-native `params.json` dict describes Mistral 5 (NemoChonk)."""
    if not isinstance(raw, dict):
        return False
    if raw.get("nope") == "nope" and isinstance(raw.get("dsa"), dict) and isinstance(raw.get("moe"), dict):
        return True
    if "hybrid_layer_pattern" in raw and isinstance(raw.get("dsa"), dict):
        return True
    return False


def inspect_model_config(model_path: Optional[str]) -> dict[str, Any]:
    """Read key architecture/sizing metadata from a model directory (`config.json` or Mistral `params.json`)."""
    if not model_path:
        return {}
    cfg_path = os.path.join(model_path, "config.json") if os.path.isdir(model_path) else model_path
    model_dir = model_path if os.path.isdir(model_path) else os.path.dirname(cfg_path)
    raw = None
    is_params_json = False
    try:
        with open(cfg_path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        params_path = os.path.join(model_dir, "params.json")
        if os.path.isfile(params_path):
            try:
                with open(params_path, encoding="utf-8") as fh:
                    raw = json.load(fh)
                is_params_json = True
            except (OSError, ValueError):
                return {}
        else:
            return {}
    if not isinstance(raw, dict):
        return {}

    if is_params_json and _is_mistral5_params_dict(raw):
        moe_cfg = raw.get("moe") if isinstance(raw.get("moe"), dict) else {}
        quant_cfg = raw.get("quantization")
        quant_name = "mistral5_mx" if (quant_cfg is not None or raw.get("dim") == 3072) else None
        return {
            "raw": raw,
            "text_config": raw,
            "architectures": ["MistralLarge5ForConditionalGeneration"],
            "model_types": ["mistral_large_5", "mistral_large_5_text"],
            "hidden_size": raw.get("dim"),
            "num_hidden_layers": raw.get("n_layers"),
            "ple_embed_dim": None,
            "ple_layer_ids": None,
            "num_experts": moe_cfg.get("num_experts"),
            "moe_intermediate_size": moe_cfg.get("intermediate_size") or moe_cfg.get("latent_size"),
            "intermediate_size": raw.get("hidden_dim"),
            "vocab_size": raw.get("vocab_size"),
            "max_position_embeddings": raw.get("max_position_embeddings") or 1048576,
            "quantization": quant_name,
            "has_vision": bool(raw.get("vision_encoder")),
            "is_mla": False,
            "is_mistral_params": True,
            "name_hint": os.path.basename(os.path.normpath(model_dir)) or "",
        }
    text_cfg = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
    archs = [str(a) for a in (raw.get("architectures") or ())]
    model_types = [
        mt
        for mt in (
            str(raw.get("model_type") or "").strip(),
            str(text_cfg.get("model_type") or "").strip(),
        )
        if mt
    ]
    num_experts = text_cfg.get("num_experts")
    if num_experts is None:
        num_experts = text_cfg.get("n_routed_experts")
    has_vision = bool(
        raw.get("vision_config")
        or raw.get("vision_tower")
        or any("conditionalgeneration" in a.lower() or "vl" in a.lower() for a in archs)
    )
    is_mla = bool(
        text_cfg.get("kv_lora_rank")
        or text_cfg.get("q_lora_rank")
        or text_cfg.get("mla")
    )
    return {
        "raw": raw,
        "text_config": text_cfg,
        "architectures": archs,
        "model_types": model_types,
        "hidden_size": text_cfg.get("hidden_size"),
        "num_hidden_layers": text_cfg.get("num_hidden_layers"),
        "ple_embed_dim": text_cfg.get("ple_embed_dim") if "ple_embed_dim" in text_cfg else raw.get("ple_embed_dim"),
        "ple_layer_ids": text_cfg.get("ple_layer_ids") if "ple_layer_ids" in text_cfg else raw.get("ple_layer_ids"),
        "num_experts": num_experts,
        "moe_intermediate_size": text_cfg.get("moe_intermediate_size"),
        "intermediate_size": text_cfg.get("intermediate_size"),
        "vocab_size": text_cfg.get("vocab_size") or raw.get("vocab_size"),
        "max_position_embeddings": text_cfg.get("max_position_embeddings") or raw.get("max_position_embeddings"),
        "quantization": _detect_config_quantization(raw, model_dir=model_dir),
        "has_vision": has_vision,
        "is_mla": is_mla,
        "name_hint": str(raw.get("_name_or_path") or os.path.basename(os.path.normpath(model_dir)) or ""),
    }


def detect_model_family(model_path: str) -> str:
    """Auto-detect the best Quasar SM12x profile from `<model_path>/config.json`.

    Returns one of:
      - `qwen4-35b-1m`
      - `qwen38-512k`
      - `qwen4-flash-next`
      - `qwen4-generic`
      - `gemma4-26b`
      - `glm5-flash`
      - `deepseek-flash`
      - `generic`
    """
    meta = inspect_model_config(model_path)
    if not meta:
        return "generic"

    model_types = {mt.lower() for mt in meta.get("model_types") or ()}
    archs = {a.lower() for a in meta.get("architectures") or ()}
    hs = meta.get("hidden_size")
    num_layers = meta.get("num_hidden_layers")
    num_exp = meta.get("num_experts")
    moe_i = meta.get("moe_intermediate_size")
    ple_dim = meta.get("ple_embed_dim")
    ple_layers = meta.get("ple_layer_ids")
    max_pos = meta.get("max_position_embeddings")
    name_hint = str(meta.get("name_hint") or "").lower()

    # 1. Explicit Qwen4 Flash-Next identifiers
    if (
        model_types & {"qwen4_flash_next", "qwen4_flash", "qwen4_next"}
        or any(a.startswith(("qwen4flash", "qwen4next")) for a in archs)
    ):
        return "qwen4-flash-next"

    # 2. Qwen4Exp family: Agent-Venus-125BA6B vs Qwen3.8 Flash-Next (H=2560, <=256K base) vs Day-0 Qwen4 Flash-Next
    if model_types & {"qwen4_exp", "qwen4_exp_text"} or any(a.startswith("qwen4exp") for a in archs):
        is_agent_venus = any(
            tok in name_hint for tok in ("agent-venus", "agent_venus", "venus-125b", "venus_125b")
        )
        if is_agent_venus:
            return "agent-venus-125b"
        is_explicit_qwen4_flash = any(
            tok in name_hint for tok in ("qwen4-flash", "qwen4_flash", "qwen4-next", "qwen4_next")
        )
        if (
            is_explicit_qwen4_flash
            or (hs is not None and int(hs) != 2560)
            or (max_pos is not None and int(max_pos) >= 524288)
            or (num_layers is not None and int(num_layers) > 64)
        ):
            return "qwen4-flash-next"
        return "qwen38-512k"

    # 3. Qwen4 MoE family: Agent-Venus-35BA3B / Qwen4-35B-A3B (H=2048, L=40, E=256, I=512 — including PLE checkpoints!)
    #    vs larger PLE Qwen4 Flash-Next vs qwen4-generic.
    if (
        model_types & {"qwen4_moe", "qwen4_moe_text", "qwen4"}
        or any(a.startswith("qwen4") for a in archs)
    ):
        if (
            hs == 2048
            and (num_layers in (None, 40))
            and (num_exp in (None, 256))
            and (moe_i in (None, 512))
        ):
            is_agent_venus = any(
                tok in name_hint for tok in ("agent-venus", "agent_venus", "venus-35b", "venus_35b")
            )
            return "agent-venus-35b" if is_agent_venus else "qwen4-35b-1m"
        if ple_dim or ple_layers:
            return "qwen4-flash-next"
        return "qwen4-generic"

    # 4. Mistral 5 (NemoChonk-Nano-95B-A7B: params.json / MistralLarge5ForConditionalGeneration)
    if (
        model_types & {"mistral_large_5", "mistral_large_5_text"}
        or any(a.startswith("mistrallarge5") for a in archs)
    ):
        return "mistral5-nano"

    # 5. Gemma-4 MoE / Multimodal (Gemma4ForCausalLM / ConditionalGeneration / Unified)
    if any(mt.startswith("gemma4") for mt in model_types) or any(a.startswith("gemma4") for a in archs):
        return "gemma4-26b"

    # 5. GLM-4.7 / GLM-5-Flash MLA/MoE (sglang@3f85a4d3: Glm4Moe / Glm4MoeLite / GlmMoeDsa / Glm5Next)
    if (
        any(mt.startswith(("glm4_moe", "glm_moe", "glm4v_moe", "glm47", "glm5")) for mt in model_types)
        or any(a.startswith(("glm4moe", "glmmoedsa", "glm4vmoe", "glm5")) for a in archs)
    ):
        return "glm5-flash"

    # 6. DeepSeek-V3 / V4-Flash MLA/MoE (sglang@3f85a4d3: DeepseekV2/V3/V32/V4ForCausalLM)
    if (
        any(mt.startswith(("deepseek_v2", "deepseek_v3", "deepseek_v4")) for mt in model_types)
        or any(a.startswith(("deepseekv2", "deepseekv3", "deepseekv4")) for a in archs)
    ):
        return "deepseek-flash"

    return "generic"


def _select_ple_offload_backend(hw: HardwareSnapshot) -> tuple[str, Optional[str]]:
    """Select PLE host-offload backend: pinned on discrete GPUs with >=60 GiB RAM, file on SM121/GB10 or <60 GiB RAM.

    Note: On discrete PCIe GPUs with Open Kernel Modules, `file` triggers HMM
    page faults during decode (~5x slower decode despite -62s restart & -48 GiB
    RAM), whereas 64/96/128 GiB hosts (e.g. 89 GiB usable on 96 GB systems) run
    47.7 GiB `pinned` PLE at full speed. Only SM121/GB10 UMA (ATS host page
    tables, zero HMM faults) or <60 GiB hosts auto-select `file`.
    """
    is_sm121 = bool(hw.is_uma or (hw.primary and hw.primary.cc_major == 12 and hw.primary.cc_minor == 1))
    if is_sm121:
        return (
            "file",
            "SM121/GB10 UMA detected: auto-selected `file` sparse-mmap PLE offload backend to preserve unified memory headroom.",
        )
    if hw.host_ram_gib > 0.0 and hw.host_ram_gib < 60.0:
        return (
            "file",
            f"Host RAM is {hw.host_ram_gib:.1f} GiB (< 60 GiB needed for 47.7 GiB pinned PLE): auto-selected `file` sparse-mmap PLE offload backend.",
        )
    return ("pinned", None)


def _is_qsa_profile(profile: str) -> bool:
    p = (profile or "").strip().lower()
    return p.startswith(("qwen4", "agent-venus", "venus-", "qwen38"))


def _is_mistral5_profile(profile: str) -> bool:
    p = (profile or "").strip().lower()
    return p in ("mistral5", "mistral5-nano") or p.startswith(("mistral5-", "nemochonk"))


def _is_nvfp4_kv_unsupported_profile(profile: str) -> bool:
    p = (profile or "").strip().lower()
    return p.startswith(("gemma4", "glm5", "deepseek"))


def normalize_kv_cache_dtype(
    raw: Optional[str],
    profile: str,
    *,
    hicache_size: int = 0,
    is_dmtp: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """Normalize user-facing `--kv-cache-dtype` aliases for a target Quasar profile.

    Returns ``(resolved_dtype, optional_warning_or_note)`` and raises ``ValueError``
    early when an incompatible KV dtype is explicitly requested.
    """
    token = (raw or "").strip().lower()
    is_qsa = _is_qsa_profile(profile)
    is_m5 = _is_mistral5_profile(profile)
    has_hicache = bool(hicache_size and int(hicache_size) > 0)
    dmtp = bool(is_dmtp)

    if token in ("", "auto"):
        if is_qsa or is_m5:
            if has_hicache or dmtp:
                reasons = []
                if has_hicache:
                    reasons.append(f"HiCache (--hicache-size={int(hicache_size)})")
                if dmtp:
                    reasons.append("DMTP speculative decoding")
                reason_str = " and ".join(reasons)
                return (
                    "fp8_e4m3",
                    f"Auto-selected kv_cache_dtype='fp8_e4m3' for profile {profile!r} because {reason_str} "
                    "is incompatible with fp4_e4m3_block16 NVFP4 KV cache.",
                )
            return ("fp4_e4m3_block16", None)
        return ("auto", None)

    if token in ("nvfp4", "fp4", "fp4_e4m3_block16"):
        if _is_nvfp4_kv_unsupported_profile(profile):
            raise ValueError(
                f"--kv-cache-dtype={raw!r} is unsupported for profile {profile!r} on SM120 "
                "(Triton/MLA attention backends do not support NVFP4 KV cache). "
                "Use --kv-cache-dtype fp8 (or auto / bf16) instead."
            )
        if is_qsa and (has_hicache or dmtp):
            reasons = []
            if has_hicache:
                reasons.append(f"HiCache (--hicache-size={int(hicache_size)})")
            if dmtp:
                reasons.append("DMTP speculative decoding")
            reason_str = " and ".join(reasons)
            raise ValueError(
                f"--kv-cache-dtype={raw!r} (fp4_e4m3_block16) is incompatible with {reason_str} "
                f"on QSA profile {profile!r}. Use --kv-cache-dtype fp8 instead."
            )
        if is_qsa or is_m5:
            return ("fp4_e4m3_block16", None)
        return ("nvfp4", None)

    if token in ("fp8", "fp8_e4m3"):
        return ("fp8_e4m3", None)

    if token == "fp8_e5m2":
        return ("fp8_e5m2", None)

    if token in ("bf16", "bfloat16"):
        return ("bfloat16", None)

    return ((raw or "").strip(), None)


def _round_kv_tokens(val: float, step: int = 50000) -> int:
    return max(step, int(round(val / float(step))) * step)


def _apply_kv_cache_plan_adjustments(
    plan: ProfilePlan,
    hw: HardwareSnapshot,
    resolved_kv: Optional[str],
    kv_note: Optional[str],
) -> ProfilePlan:
    """Scale KV token budget, VRAM cap, notes, and warnings for the resolved KV dtype."""
    eff_kv = resolved_kv or plan.kv_cache_dtype
    new_warnings = list(plan.warnings)
    if kv_note:
        new_warnings.append(kv_note)

    new_max_tot = plan.max_total_tokens
    new_mem = plan.mem_fraction_static
    new_note = plan.estimated_kv_note

    is_qsa = _is_qsa_profile(plan.profile)
    is_m5 = _is_mistral5_profile(plan.profile)
    is_fp8 = eff_kv in ("fp8_e4m3", "fp8_e5m2")
    is_bf16 = eff_kv == "bfloat16"
    eff_vram = hw.total_vram_gib
    prof_l = (plan.profile or "").strip().lower()

    if is_qsa and is_fp8:
        if new_max_tot > 0:
            if eff_vram >= 90.0 and prof_l in ("qwen4-35b-1m", "agent-venus-35b") and new_max_tot == 4000000:
                new_max_tot = 2500000
                new_mem = min(new_mem, 0.93)
            elif eff_vram >= 90.0 and prof_l in ("qwen4-35b-8m", "agent-venus-35b-8m") and new_max_tot == 8000000:
                new_max_tot = 4500000
                new_mem = min(new_mem, 0.935)
            elif eff_vram >= 90.0 and prof_l == "qwen4-35b-12m" and new_max_tot == 12000000:
                new_max_tot = 5000000
                new_mem = min(new_mem, 0.945)
            elif eff_vram >= 90.0 and eff_vram < 140.0 and prof_l == "agent-venus-125b-high-kv" and new_max_tot == 2300000:
                new_max_tot = 1300000
                new_mem = min(new_mem, 0.950)
            elif eff_vram >= 90.0 and eff_vram < 140.0 and prof_l.startswith(("agent-venus-125b", "venus-125b")) and new_max_tot == 1480000:
                new_max_tot = 850000
                new_mem = min(new_mem, 0.955)
            elif eff_vram >= 90.0 and eff_vram < 140.0 and prof_l.startswith("qwen38") and new_max_tot == 2000000:
                new_max_tot = 1100000
                new_mem = min(new_mem, 0.950)
            else:
                new_max_tot = _round_kv_tokens(new_max_tot * 0.57, step=50000)
                if eff_vram < 90.0 and prof_l in ("qwen4-35b-8m", "agent-venus-35b-8m", "qwen4-35b-12m"):
                    new_max_tot = min(new_max_tot, 4500000)
                new_mem = min(new_mem, max(0.88, round(new_mem - 0.01, 4)))
            new_note = new_note.replace("NVFP4 KV", f"FP8 ({eff_kv}) KV")
            if new_max_tot != plan.max_total_tokens:
                new_note = f"{new_note} [auto-scaled for {eff_kv}: max_total_tokens={new_max_tot:,}, mem<={new_mem}]"
            new_warnings.append(
                f"KV cache dtype={eff_kv} on {plan.profile}: higher 8-bit KV fidelity with a smaller KV pool "
                f"(auto-scaled max_total_tokens {plan.max_total_tokens:,} -> {new_max_tot:,}, mem={new_mem}); "
                "using SM120 AOT PTX FP8 Tensor-Core fast path for QSA decode/verify and Triton FP8 for paged prefill."
            )
        else:
            new_note = new_note.replace("NVFP4/BF16", f"{eff_kv}/BF16").replace("NVFP4 KV", f"FP8 ({eff_kv}) KV")
            new_warnings.append(
                f"KV cache dtype={eff_kv} on {plan.profile}: higher 8-bit KV fidelity with a smaller KV pool; "
                "using SM120 AOT PTX FP8 Tensor-Core fast path for QSA decode/verify and Triton FP8 for paged prefill."
            )
    elif is_qsa and is_bf16:
        if new_max_tot > 0:
            new_max_tot = _round_kv_tokens(new_max_tot * 0.30, step=50000)
            new_mem = min(new_mem, 0.93)
            new_note = new_note.replace("NVFP4 KV", "BF16 KV")
            new_note = f"{new_note} [auto-scaled for bfloat16: max_total_tokens={new_max_tot:,}, mem<={new_mem}]"
            new_warnings.append(
                f"KV cache dtype=bfloat16 on {plan.profile}: full 16-bit KV precision with ~0.30x KV pool "
                f"(auto-scaled max_total_tokens {plan.max_total_tokens:,} -> {new_max_tot:,}, mem={new_mem})."
            )
        else:
            new_note = new_note.replace("NVFP4 KV", "BF16 KV")
    elif is_m5:
        new_max_tot = 0
        if eff_vram >= 140.0:
            if is_fp8:
                new_note = (
                    "Mistral 5 Nano (63.3 GB MXFP4/MXFP8, GPU-resident): auto-sized multi-GPU FP8 Sparse-MQA KV "
                    "+ 64 GDP slots + Marlin SM12x MoE + SM120 WY-GDP + NEXTN"
                )
            elif is_bf16:
                new_note = (
                    "Mistral 5 Nano (63.3 GB MXFP4/MXFP8, GPU-resident): auto-sized multi-GPU BF16 Sparse-MQA KV "
                    "+ 64 GDP slots + Marlin SM12x MoE + SM120 WY-GDP + NEXTN"
                )
        elif eff_vram >= 90.0:
            if is_fp8:
                new_note = (
                    "Mistral 5 Nano (63.3 GB MXFP4/MXFP8, GPU-resident): ~4.71M FP8 Sparse-MQA KV "
                    "(8-bit KV fidelity, SM120 AOT PTX FP8 TC) on 96 GB PRO 6000 / 128 GB UMA + 80 GDP slots (full C16) "
                    "+ Marlin SM12x MoE + SM120 exact WY-GDP + NEXTN (FP8 draft KV)"
                )
            elif is_bf16:
                new_note = (
                    "Mistral 5 Nano (63.3 GB MXFP4/MXFP8, GPU-resident): ~2.2M BF16 Sparse-MQA KV "
                    "(full 16-bit KV precision) on 96 GB PRO 6000 / 128 GB UMA + 80 GDP slots (full C16) "
                    "+ Marlin SM12x MoE + SM120 exact WY-GDP + NEXTN (BF16 draft KV)"
                )
            else:
                new_note = (
                    "Mistral 5 Nano (63.3 GB MXFP4/MXFP8, GPU-resident): ~6.50M NVFP4 288B Sparse-MQA KV "
                    "(Sym-KL=0.0034 vs FP8, SM120 PTX TC) on 96 GB PRO 6000 / 128 GB UMA + 80 GDP slots (full C16) "
                    "+ Marlin SM12x MoE + SM120 exact WY-GDP + NEXTN (FP8 draft KV)"
                )
        elif eff_vram >= 78.0:
            if is_fp8:
                new_note = (
                    "Mistral 5 Nano (63.3 GB MXFP4/MXFP8, GPU-resident): ~1.7M–2.6M FP8 Sparse-MQA KV "
                    "on 84 GB PRO 6000D + 32 GDP slots + Marlin SM12x MoE + NEXTN"
                )
            elif is_bf16:
                new_note = (
                    "Mistral 5 Nano (63.3 GB MXFP4/MXFP8, GPU-resident): ~0.8M–1.3M BF16 Sparse-MQA KV "
                    "on 84 GB PRO 6000D + 32 GDP slots + Marlin SM12x MoE + NEXTN"
                )
        if is_fp8:
            new_warnings.append(
                f"KV cache dtype={eff_kv} on mistral5-nano: higher 8-bit KV fidelity (~4.71M FP8 vs ~6.96M NVFP4 on 96 GB), "
                "using the native SM120 AOT PTX FP8 Tensor-Core Sparse-MQA fast path (528B/tok, 4 CTAs/SM)."
            )

    return dataclasses.replace(
        plan,
        max_total_tokens=new_max_tot,
        mem_fraction_static=new_mem,
        estimated_kv_note=new_note,
        warnings=tuple(new_warnings),
        kv_cache_dtype=eff_kv,
    )


def recommend_profile_plan(
    profile: str,
    hw: HardwareSnapshot,
    *,
    model_path: Optional[str] = None,
    model_config: Optional[dict[str, Any]] = None,
    kv_cache_dtype: Optional[str] = None,
    hicache_size: int = 0,
    is_dmtp: bool = False,
) -> ProfilePlan:
    """Compute hardware-aware serving defaults across the SM12x Day-0 model matrix."""
    resolved_kv, kv_note = normalize_kv_cache_dtype(
        kv_cache_dtype,
        profile,
        hicache_size=hicache_size,
        is_dmtp=is_dmtp,
    )
    base_plan = _recommend_base_profile_plan(
        profile,
        hw,
        model_path=model_path,
        model_config=model_config,
    )
    return _apply_kv_cache_plan_adjustments(base_plan, hw, resolved_kv, kv_note)


def _recommend_base_profile_plan(
    profile: str,
    hw: HardwareSnapshot,
    *,
    model_path: Optional[str] = None,
    model_config: Optional[dict[str, Any]] = None,
) -> ProfilePlan:
    """Compute base NVFP4/auto serving defaults prior to KV-cache dtype adjustments."""
    eff_vram = hw.total_vram_gib
    tp = max(1, hw.tp_size)
    warnings: list[str] = []

    cfg_meta: dict[str, Any] = {}
    if model_config is not None:
        text_cfg = model_config.get("text_config") if isinstance(model_config.get("text_config"), dict) else model_config
        num_exp = text_cfg.get("num_experts")
        if num_exp is None:
            num_exp = text_cfg.get("n_routed_experts")
        archs = [str(a) for a in (model_config.get("architectures") or ())]
        cfg_meta = {
            "raw": model_config,
            "text_config": text_cfg,
            "architectures": archs,
            "model_types": [
                mt
                for mt in (
                    str(model_config.get("model_type") or "").strip(),
                    str(text_cfg.get("model_type") or "").strip(),
                )
                if mt
            ],
            "hidden_size": text_cfg.get("hidden_size"),
            "num_hidden_layers": text_cfg.get("num_hidden_layers"),
            "ple_embed_dim": text_cfg.get("ple_embed_dim") if "ple_embed_dim" in text_cfg else model_config.get("ple_embed_dim"),
            "ple_layer_ids": text_cfg.get("ple_layer_ids") if "ple_layer_ids" in text_cfg else model_config.get("ple_layer_ids"),
            "num_experts": num_exp,
            "moe_intermediate_size": text_cfg.get("moe_intermediate_size"),
            "intermediate_size": text_cfg.get("intermediate_size"),
            "vocab_size": text_cfg.get("vocab_size") or model_config.get("vocab_size"),
            "max_position_embeddings": text_cfg.get("max_position_embeddings") or model_config.get("max_position_embeddings"),
            "quantization": _detect_config_quantization(model_config),
            "has_vision": bool(
                model_config.get("vision_config")
                or model_config.get("vision_tower")
                or any("conditionalgeneration" in a.lower() for a in archs)
            ),
            "is_mla": bool(text_cfg.get("kv_lora_rank") or text_cfg.get("q_lora_rank") or text_cfg.get("mla")),
        }
    elif model_path:
        cfg_meta = inspect_model_config(model_path)

    if hw.gpus and not hw.is_sm12x:
        warnings.append(
            f"GPU is {hw.gpus[0].cc_str} (non-SM12x): Quasar SM12x native CUDA MoE/HC/FP8 fast paths "
            "are auto-disabled and fall back cleanly to upstream SGLang/FlashInfer backends."
        )
    elif hw.gpus and not hw.is_sm120:
        warnings.append(
            f"GPU is {hw.gpus[0].cc_str} (SM121): SM120-only online rowwise-FP8/W8A16 paths are "
            "auto-disabled while SM12x fatbin MoE & B12x NVFP4 remain active."
        )

    if profile == "generic":
        return ProfilePlan(
            profile="generic",
            context_length=0,  # inherit from model config.json
            max_total_tokens=0,  # let SGLang auto-size KV pool from mem_fraction_static
            mem_fraction_static=0.85 if hw.is_uma else 0.90,
            max_mamba_cache_size=0,
            max_running_requests=32 if eff_vram >= 48.0 else 16,
            ple_offload=False,
            ple_offload_token_embedding=False,
            dflash_block_size=0,
            tp_size=tp,
            fits=True,
            estimated_kv_note="Auto-sized by SGLang (generic Llama / DeepSeek / Gemma / Qwen3 / BF16 / FP8)",
            warnings=tuple(warnings),
            kv_cache_dtype="auto",
            qsa_indexer_dtype=None,
            chunked_prefill_size=2048,
            spec_algo_default="none",
            is_hybrid_qwen=False,
            preserve_multimodal=bool(cfg_meta.get("has_vision")),
        )

    if profile == "qwen4-flash-next":
        hs = int(cfg_meta.get("hidden_size") or 3072)
        num_layers = int(cfg_meta.get("num_hidden_layers") or 60)
        ple_dim_raw = cfg_meta.get("ple_embed_dim")
        has_ple = True if ple_dim_raw is None else (int(ple_dim_raw) > 0)
        ple_dim = int(ple_dim_raw) if ple_dim_raw is not None else 1024
        quant = cfg_meta.get("quantization") or "modelopt_fp4"
        max_pos = int(cfg_meta.get("max_position_embeddings") or 0)
        default_ctx = max_pos if max_pos >= 262144 else (1048576 if eff_vram >= 90.0 else 524288)

        # Estimate active GPU weight footprint (post-PLE offload) for fit & KV sizing.
        quant_l = str(quant).lower()
        is_fp4_like = "fp4" in quant_l or quant_l == "modelopt_mixed"
        quant_factor = 0.58 if is_fp4_like else (1.05 if "fp8" in quant_l else 2.05)
        num_exp = cfg_meta.get("num_experts")
        moe_i = cfg_meta.get("moe_intermediate_size")
        if num_exp is not None and moe_i is not None and int(num_exp) > 0 and int(moe_i) > 0:
            # Direct parameter-derived estimate (post-PLE offload) when config.json supplies E & I:
            # NVFP4 MoE = 0.5625 B/param (4-bit + 1B/16 scale); dense attn/GDN/shared/head stay FP8/BF16.
            moe_bpp = 0.5625 if is_fp4_like else quant_factor
            dense_bpp = 1.05 if (is_fp4_like or "fp8" in quant_l) else 2.05
            vocab = int(cfg_meta.get("vocab_size") or 248320)
            moe_bytes = num_layers * int(num_exp) * 3 * hs * int(moe_i) * moe_bpp
            dense_bytes = (num_layers * 12 * hs * hs + vocab * hs) * dense_bpp
            est_weights_gib = (moe_bytes + dense_bytes) / float(1024 ** 3)
        elif hs <= 2048:
            est_weights_gib = 24.0 * (num_layers / 48.0) * (quant_factor / 0.58)
        else:
            # Reference: Qwen3.8-85B NVFP4 post-PLE is ~69.5 GiB; allow scaling up to 2.5x for H=4096+.
            scale_ratio = (hs / 2560.0) * (num_layers / 52.0)
            est_weights_gib = 64.0 * min(scale_ratio, 2.5) * (quant_factor / 0.58)

        # PLE offload: enable whenever PLE exists and GPU VRAM isn't comfortably multi-GPU / B200.
        ple_offload = bool(has_ple and (eff_vram < 140.0 or hw.is_uma))
        ple_backend: Optional[str] = None
        if ple_offload:
            ple_backend, ple_warn = _select_ple_offload_backend(hw)
            if ple_warn:
                warnings.append(ple_warn)
        ple_offload_embed = bool(ple_offload and not hw.is_uma and eff_vram < 140.0)

        min_fit_vram = max(28.0, est_weights_gib + 6.0)
        fits = eff_vram >= min_fit_vram
        if not fits:
            if hw.per_gpu_vram_gib * 2.0 >= min_fit_vram:
                needed_tp = 2
            elif hw.per_gpu_vram_gib * 4.0 >= min_fit_vram:
                needed_tp = 4
            else:
                needed_tp = 8
            warnings.append(
                f"Qwen4 Flash-Next (H={hs}, L={num_layers}, quant={quant}, est. {est_weights_gib:.1f} GiB post-PLE) "
                f"needs >= {min_fit_vram:.0f} GiB effective VRAM (have {eff_vram:.1f} GiB at tp={tp}); "
                f"use --tp {needed_tp} or NVFP4 quantization."
            )

        if eff_vram >= 140.0:
            max_tot, mem_frac, mamba, max_req = 4000000, 0.93, 64, 16
        elif eff_vram >= 90.0:
            max_tot = 2000000 if hs >= 2560 else 4000000
            mem_frac = 0.88 if hw.is_uma else 0.955
            mamba, max_req = 64, 16
        elif eff_vram >= 78.0:
            max_tot, mem_frac, mamba, max_req = 1100000, 0.950, 32, 12
        elif eff_vram >= 44.0:
            max_tot, mem_frac, mamba, max_req = 1500000, 0.93, 32, 12
        else:
            max_tot, mem_frac, mamba, max_req = 512000, 0.91, 16, 8

        ple_desc = f"PLE={ple_backend}" if ple_offload else ("PLE=resident" if has_ple else "PLE=none")
        note = (
            f"Auto-scaled (H={hs}, L={num_layers}, ple_dim={ple_dim if has_ple else 0}, quant={quant}): "
            f"NVFP4 KV + FP8 QSA indexer + chunk=4096 + 0.38 GB DFlash2 Ring ({ple_desc})"
        )
        return ProfilePlan(
            profile="qwen4-flash-next",
            context_length=default_ctx,
            max_total_tokens=max_tot,
            mem_fraction_static=mem_frac,
            max_mamba_cache_size=mamba,
            max_running_requests=max_req,
            ple_offload=ple_offload,
            ple_offload_token_embedding=ple_offload_embed,
            dflash_block_size=8,
            tp_size=tp,
            fits=fits,
            estimated_kv_note=note,
            warnings=tuple(warnings),
            ple_offload_backend=ple_backend,
            kv_cache_dtype="nvfp4",
            qsa_indexer_dtype="fp8_e4m3",
            chunked_prefill_size=4096,
            spec_algo_default="dflash",
            tool_call_parser="qwen4",
            reasoning_parser="qwen3",
            is_hybrid_qwen=True,
            preserve_multimodal=True,
        )

    if profile == "mistral5-nano":
        max_pos = int(cfg_meta.get("max_position_embeddings") or 1048576)
        ctx = max_pos if max_pos > 0 else 1048576
        if eff_vram >= 140.0:
            max_tot, mem_frac, mamba, max_req, fits = 0, 0.92, 64, 16, True
            note = (
                "Mistral 5 Nano (63.3 GB MXFP4/MXFP8, GPU-resident): auto-sized multi-GPU NVFP4 288B Sparse-MQA KV "
                "+ 64 GDP slots + Marlin SM12x MoE + SM120 WY-GDP + NEXTN"
            )
        elif eff_vram >= 90.0:
            max_tot = 0
            mem_frac = 0.88 if hw.is_uma else 0.935
            mamba, max_req, fits = 80, 16, True
            note = (
                "Mistral 5 Nano (63.3 GB MXFP4/MXFP8, GPU-resident): ~6.50M NVFP4 288B Sparse-MQA KV "
                "(Sym-KL=0.0034 vs FP8, SM120 PTX TC) on 96 GB PRO 6000 / 128 GB UMA + 80 GDP slots (full C16) "
                "+ Marlin SM12x MoE + SM120 exact WY-GDP + NEXTN (FP8 draft KV)"
            )
        elif eff_vram >= 78.0:
            max_tot, mem_frac, mamba, max_req, fits = 0, 0.90, 32, 8, True
            note = (
                "Mistral 5 Nano (63.3 GB MXFP4/MXFP8, GPU-resident): ~3.9M–4.0M NVFP4 288B Sparse-MQA KV "
                "on 84 GB PRO 6000D (mem=0.90, ~6 GiB long-context + vision headroom) + 32 GDP slots + Marlin SM12x MoE + NEXTN"
            )
        else:
            max_tot, mem_frac, mamba, max_req, fits = 0, 0.90, 16, 4, False
            needed_tp = 2 if hw.per_gpu_vram_gib * 2.0 >= 84.0 else 4
            warnings.append(
                f"Mistral 5 Nano native MXFP4/MXFP8 weights (~63.3 GB) require >= 84 GiB effective VRAM "
                f"(have {eff_vram:.1f} GiB at tp={tp}); use --tp {needed_tp}."
            )
            note = f"Insufficient VRAM (~63.3 GB weights; needs >= 84 GB single GPU or --tp {needed_tp})"
        return ProfilePlan(
            profile="mistral5-nano",
            context_length=ctx,
            max_total_tokens=max_tot,
            mem_fraction_static=mem_frac,
            max_mamba_cache_size=mamba,
            max_running_requests=max_req,
            ple_offload=False,
            ple_offload_token_embedding=False,
            dflash_block_size=0,
            tp_size=tp,
            fits=fits,
            estimated_kv_note=note,
            warnings=tuple(warnings),
            kv_cache_dtype="fp4_e4m3_block16",
            qsa_indexer_dtype=None,
            chunked_prefill_size=4096,
            spec_algo_default="nextn",
            tool_call_parser="auto",
            reasoning_parser="auto",
            is_hybrid_qwen=False,
            preserve_multimodal=True,
        )

    if profile == "gemma4-26b":
        quant = cfg_meta.get("quantization")
        is_bf16 = quant is None and bool(cfg_meta)
        max_pos = int(cfg_meta.get("max_position_embeddings") or 0)
        base_ctx = max_pos if max_pos > 0 else 262144
        if eff_vram >= 120.0:
            ctx, max_tot, mem_frac, max_req, fits = base_ctx, 2097152, (0.86 if hw.is_uma else 0.90), 32, True
            note = "Gemma-4-26B-A4B MoE + native vision (~2M KV pool on 128 GB UMA / multi-GPU, auto-quant)"
        elif eff_vram >= 90.0:
            ctx, max_tot, mem_frac, max_req, fits = base_ctx, 1572864, 0.90, 32, True
            note = "Gemma-4-26B-A4B MoE + native vision (~1.5M KV pool on 96 GB PRO 6000, auto-quant)"
        elif eff_vram >= 78.0:
            ctx, max_tot, mem_frac, max_req, fits = base_ctx, 1048576, 0.90, 24, True
            note = "Gemma-4-26B-A4B MoE + native vision (~1.0M KV pool on 84 GB PRO 6000D, auto-quant)"
        elif eff_vram >= 62.0:
            ctx, max_tot, mem_frac, max_req, fits = base_ctx, 1048576, 0.90, 24, True
            note = "Gemma-4-26B-A4B MoE + native vision (~1.0M KV pool on 72 GB PRO 5000, auto-quant)"
        elif eff_vram >= 44.0:
            ctx, max_tot, mem_frac, max_req = base_ctx, 524288, 0.88, 16
            fits = not is_bf16
            if is_bf16:
                warnings.append(
                    "Gemma-4-26B BF16 (~52 GB weights) exceeds 48 GB VRAM; use FP8/NVFP4 quantization or --tp 2."
                )
            note = "Gemma-4-26B-A4B MoE + native vision (~512K KV pool on 48 GB PRO 5000, FP8/NVFP4)"
        elif eff_vram >= 28.0:
            ctx, max_tot, mem_frac, max_req = min(base_ctx, 131072), 262144, 0.86, 8
            fits = not is_bf16
            if is_bf16:
                warnings.append(
                    "Gemma-4-26B BF16 (~52 GB weights) does not fit on 32 GB RTX 5090; use NVFP4/FP8 quantization or --tp 2."
                )
            note = "Gemma-4-26B-A4B MoE + native vision (~256K KV pool on 32 GB RTX 5090, NVFP4/FP8 recommended)"
        else:
            ctx, max_tot, mem_frac, max_req, fits = min(base_ctx, 65536), 131072, 0.85, 4, False
            warnings.append(f"Effective VRAM {eff_vram:.1f} GiB is below the 32 GB minimum for Gemma-4-26B-A4B.")
            note = "Insufficient VRAM (needs >= 32 GB NVFP4 or --tp 2)"
        return ProfilePlan(
            profile="gemma4-26b",
            context_length=ctx,
            max_total_tokens=max_tot,
            mem_fraction_static=mem_frac,
            max_mamba_cache_size=0,
            max_running_requests=max_req,
            ple_offload=False,
            ple_offload_token_embedding=False,
            dflash_block_size=0,
            tp_size=tp,
            fits=fits,
            estimated_kv_note=note,
            warnings=tuple(warnings),
            kv_cache_dtype="auto",
            qsa_indexer_dtype=None,
            chunked_prefill_size=2048,
            spec_algo_default="none",
            tool_call_parser="gemma4",
            reasoning_parser="gemma4",
            is_hybrid_qwen=False,
            preserve_multimodal=True,
        )

    if profile == "glm5-flash":
        quant = cfg_meta.get("quantization")
        is_bf16 = quant is None and bool(cfg_meta)
        max_pos = int(cfg_meta.get("max_position_embeddings") or 0)
        base_ctx = max_pos if max_pos > 0 else 202752
        if eff_vram >= 90.0:
            ctx, max_tot, mem_frac, max_req, fits = base_ctx, 2097152, (0.86 if hw.is_uma else 0.90), 32, True
            note = "GLM-4.7/5-Flash MLA/MoE (~2M MLA-compressed KV pool, auto-quant, parsers: glm47/glm45/qwen)"
        elif eff_vram >= 78.0:
            ctx, max_tot, mem_frac, max_req, fits = base_ctx, 1572864, 0.90, 24, True
            note = "GLM-4.7/5-Flash MLA/MoE (~1.5M MLA-compressed KV pool on 84 GB, auto-quant, parsers: glm47/glm45/qwen)"
        elif eff_vram >= 62.0:
            ctx, max_tot, mem_frac, max_req, fits = base_ctx, 1048576, 0.90, 24, True
            note = "GLM-4.7/5-Flash MLA/MoE (~1.0M MLA-compressed KV pool on 72 GB, auto-quant)"
        elif eff_vram >= 44.0:
            ctx, max_tot, mem_frac, max_req = min(base_ctx, 131072), 524288, 0.88, 16
            fits = not is_bf16
            if is_bf16:
                warnings.append(
                    "GLM-4.7/5-Flash BF16 weights exceed 48 GB VRAM; use NVFP4/FP8 quantization or --tp 2."
                )
            note = "GLM-4.7/5-Flash MLA/MoE (~512K MLA-compressed KV pool on 48 GB, NVFP4/FP8)"
        elif eff_vram >= 28.0:
            ctx, max_tot, mem_frac, max_req = min(base_ctx, 131072), 262144, 0.86, 8
            fits = not is_bf16
            if is_bf16:
                warnings.append(
                    "GLM-4.7/5-Flash BF16 weights do not fit on 32 GB RTX 5090; use NVFP4/FP8 quantization or --tp 2."
                )
            note = "GLM-4.7/5-Flash MLA/MoE (~256K MLA-compressed KV pool on 32 GB RTX 5090, NVFP4)"
        else:
            ctx, max_tot, mem_frac, max_req, fits = min(base_ctx, 65536), 131072, 0.85, 4, False
            warnings.append(f"Effective VRAM {eff_vram:.1f} GiB is below the 32 GB minimum for GLM-4.7/5-Flash.")
            note = "Insufficient VRAM (needs >= 32 GB NVFP4 or --tp 2)"
        return ProfilePlan(
            profile="glm5-flash",
            context_length=ctx,
            max_total_tokens=max_tot,
            mem_fraction_static=mem_frac,
            max_mamba_cache_size=0,
            max_running_requests=max_req,
            ple_offload=False,
            ple_offload_token_embedding=False,
            dflash_block_size=0,
            tp_size=tp,
            fits=fits,
            estimated_kv_note=note,
            warnings=tuple(warnings),
            kv_cache_dtype="auto",
            qsa_indexer_dtype=None,
            chunked_prefill_size=2048,
            spec_algo_default="none",
            tool_call_parser="glm47",
            reasoning_parser="glm45",
            is_hybrid_qwen=False,
            preserve_multimodal=bool(cfg_meta.get("has_vision")),
        )

    if profile == "deepseek-flash":
        archs_lower = {a.lower() for a in (cfg_meta.get("architectures") or ())}
        mts_lower = {m.lower() for m in (cfg_meta.get("model_types") or ())}
        is_v4 = any("v4" in a for a in archs_lower) or any("v4" in m for m in mts_lower)
        num_layers = int(cfg_meta.get("num_hidden_layers") or 0)
        num_exp = int(cfg_meta.get("num_experts") or 0)
        quant = cfg_meta.get("quantization")
        max_pos = int(cfg_meta.get("max_position_embeddings") or 0)
        base_ctx = max_pos if max_pos > 0 else 163840
        is_full_flagship = num_layers >= 60 and num_exp >= 256

        if eff_vram >= 140.0:
            ctx, max_tot, mem_frac, max_req, fits = base_ctx, 2097152, 0.90, 32, True
            note = "DeepSeek-V3/V4-Flash MLA/MoE (~2M MLA KV pool on multi-GPU / high-VRAM, auto-quant)"
        elif eff_vram >= 90.0:
            ctx, max_tot, mem_frac, max_req, fits = base_ctx, 1572864, (0.86 if hw.is_uma else 0.90), 24, True
            note = "DeepSeek-V3/V4-Flash MLA/MoE (~1.5M MLA KV pool on 96 GB / 128 GB UMA, auto-quant)"
        elif eff_vram >= 78.0:
            ctx, max_tot, mem_frac, max_req, fits = min(base_ctx, 131072), 1048576, 0.90, 16, True
            note = "DeepSeek-V3/V4-Flash MLA/MoE (~1.0M MLA KV pool on 84 GB PRO 6000D, auto-quant)"
        elif eff_vram >= 62.0:
            ctx, max_tot, mem_frac, max_req, fits = min(base_ctx, 131072), 786432, 0.89, 16, True
            note = "DeepSeek-V3/V4-Flash MLA/MoE (~768K MLA KV pool on 72 GB PRO 5000, auto-quant)"
        elif eff_vram >= 44.0:
            ctx, max_tot, mem_frac, max_req, fits = min(base_ctx, 131072), 524288, 0.88, 12, True
            note = "DeepSeek-V3/V4-Flash MLA/MoE (~512K MLA KV pool on 48 GB PRO 5000, NVFP4/FP8)"
        elif eff_vram >= 28.0:
            ctx, max_tot, mem_frac, max_req, fits = min(base_ctx, 65536), 196608, 0.86, 8, True
            note = "DeepSeek-V3/V4-Flash MLA/MoE (~192K MLA KV pool on 32 GB RTX 5090, NVFP4)"
        else:
            ctx, max_tot, mem_frac, max_req, fits = min(base_ctx, 65536), 131072, 0.85, 4, False
            warnings.append(f"Effective VRAM {eff_vram:.1f} GiB is below the 32 GB minimum for DeepSeek-Flash.")
            note = "Insufficient VRAM (needs >= 32 GB NVFP4 or --tp 2)"

        if is_full_flagship:
            min_full_vram = 340.0 if (quant and "fp4" in str(quant).lower()) else 640.0
            if eff_vram < min_full_vram:
                fits = False
                warnings.append(
                    f"Full-scale DeepSeek-V3/V4 checkpoint (L={num_layers}, E={num_exp}) needs >= {min_full_vram:.0f} GiB "
                    f"total VRAM across --tp (have {eff_vram:.1f} GiB)."
                )

        return ProfilePlan(
            profile="deepseek-flash",
            context_length=ctx,
            max_total_tokens=max_tot,
            mem_fraction_static=mem_frac,
            max_mamba_cache_size=0,
            max_running_requests=max_req,
            ple_offload=False,
            ple_offload_token_embedding=False,
            dflash_block_size=0,
            tp_size=tp,
            fits=fits,
            estimated_kv_note=note,
            warnings=tuple(warnings),
            kv_cache_dtype="auto",
            qsa_indexer_dtype=None,
            chunked_prefill_size=2048,
            spec_algo_default="none",
            tool_call_parser="deepseekv4" if is_v4 else "deepseekv32",
            reasoning_parser="deepseek-v4" if is_v4 else "deepseek-v3",
            is_hybrid_qwen=False,
            preserve_multimodal=bool(cfg_meta.get("has_vision")),
        )

    if profile == "qwen4-generic":
        ple_offload = eff_vram < 64.0
        ple_backend = _select_ple_offload_backend(hw)[0] if ple_offload else None
        return ProfilePlan(
            profile="qwen4-generic",
            context_length=0,  # inherit from model config.json
            max_total_tokens=0,  # auto-size KV pool for new/custom Qwen4 dimensions
            mem_fraction_static=0.86 if hw.is_uma else 0.92,
            max_mamba_cache_size=32 if eff_vram < 80.0 else 64,
            max_running_requests=8 if eff_vram < 48.0 else 16,
            ple_offload=ple_offload,
            ple_offload_token_embedding=eff_vram < 40.0 and not hw.is_uma,
            dflash_block_size=8,
            tp_size=tp,
            fits=True,
            estimated_kv_note="Auto-sized NVFP4/BF16 Qwen4 (non-hardcoded dimensions; CUTLASS/B12x MoE fallback)",
            warnings=tuple(warnings),
            ple_offload_backend=ple_backend,
            kv_cache_dtype="nvfp4",
            qsa_indexer_dtype="fp8_e4m3",
            chunked_prefill_size=2048,
            spec_algo_default="nextn",
            tool_call_parser="qwen4",
            reasoning_parser="qwen3",
            is_hybrid_qwen=True,
            preserve_multimodal=True,
        )

    if profile in ("qwen4-35b-1m", "qwen4-35b-8m", "qwen4-35b-12m", "agent-venus-35b", "agent-venus-35b-8m"):
        is_12m = profile == "qwen4-35b-12m"
        is_8m = profile in ("qwen4-35b-8m", "agent-venus-35b-8m")
        q4_meta = {
            "kv_cache_dtype": "nvfp4",
            "qsa_indexer_dtype": "fp8_e4m3",
            "chunked_prefill_size": 2048,
            "spec_algo_default": "nextn",
            "tool_call_parser": "qwen4",
            "reasoning_parser": "qwen3",
            "is_hybrid_qwen": True,
            "preserve_multimodal": True,
        }
        ple_bk = _select_ple_offload_backend(hw)[0]
        if eff_vram >= 90.0:
            # RTX PRO 6000 96G (1x), GB10 128G UMA, or multi-GPU >= 96G total.
            return ProfilePlan(
                profile=profile,
                context_length=1048576,
                max_total_tokens=12000000 if is_12m else (8000000 if is_8m else 4000000),
                mem_fraction_static=(0.88 if hw.is_uma else (0.96 if is_12m else (0.95 if is_8m else 0.93))),
                max_mamba_cache_size=64,
                max_running_requests=16,
                ple_offload=False,
                ple_offload_token_embedding=False,
                dflash_block_size=8,
                tp_size=tp,
                fits=True,
                estimated_kv_note=(
                    "12M NVFP4 KV (GPU-resident FP8 PLE + 0.18 GB DFlash2 Ring)"
                    if is_12m
                    else "4M–8M NVFP4 KV (GPU-resident FP8 PLE + 0.18 GB DFlash2 Ring)"
                ),
                warnings=tuple(warnings),
                **q4_meta,
            )
        if eff_vram >= 82.0:
            # RTX PRO 6000D 84 GB (1x, 83.6-85.6 GiB usable):
            # Verified 8M NVFP4 KV + FP8 QSA indexer + 64 Mamba + 0.18 GB DFlash2 Ring + CUDA graphs
            # uses ~76.3 GiB total (leaving ~7.3-9.1 GiB free runtime headroom).
            if is_12m:
                warnings.append(
                    "qwen4-35b-12m needs >= 96 GiB VRAM for 12M NVFP4 KV; capping at 8M KV on 84 GB tier "
                    "(use --profile qwen4-35b-8m, or pass --max-total-tokens to override)."
                )
            return ProfilePlan(
                profile=profile,
                context_length=1048576,
                max_total_tokens=8000000 if (is_8m or is_12m) else 4000000,
                mem_fraction_static=0.95 if (is_8m or is_12m) else 0.93,
                max_mamba_cache_size=64,
                max_running_requests=16,
                ple_offload=False,
                ple_offload_token_embedding=False,
                dflash_block_size=8,
                tp_size=tp,
                fits=not is_12m,
                estimated_kv_note=(
                    "8M NVFP4 KV on 84 GB PRO 6000D (~76.3 GiB total, ~7.3–9.1 GiB headroom + 0.18 GB DFlash2 Ring)"
                    if (is_8m or is_12m)
                    else "4M NVFP4 KV on 84 GB PRO 6000D (+ 0.18 GB DFlash2 Ring; use qwen4-35b-8m for 8M KV)"
                ),
                warnings=tuple(warnings),
                **q4_meta,
            )
        if eff_vram >= 78.0:
            # H100 80 GB (79.2-80.0 GiB usable): keep 6M default on qwen4-35b-8m for ~14 GiB headroom.
            return ProfilePlan(
                profile=profile,
                context_length=1048576,
                max_total_tokens=8000000 if is_12m else (6000000 if is_8m else 4000000),
                mem_fraction_static=0.95 if (is_8m or is_12m) else 0.93,
                max_mamba_cache_size=64,
                max_running_requests=16,
                ple_offload=is_12m,
                ple_offload_token_embedding=False,
                dflash_block_size=8,
                tp_size=tp,
                fits=True,
                estimated_kv_note="~4M–6M NVFP4 KV on 80 GB H100 (+ 0.18 GB DFlash2 Ring)",
                warnings=tuple(warnings),
                ple_offload_backend=ple_bk if is_12m else None,
                **q4_meta,
            )
        if eff_vram >= 62.0:
            # RTX PRO 5000 72 GB (1x) or 2x RTX 5090 (64 GB).
            return ProfilePlan(
                profile=profile,
                context_length=1048576,
                max_total_tokens=3000000,
                mem_fraction_static=0.93,
                max_mamba_cache_size=64,
                max_running_requests=16,
                ple_offload=False,
                ple_offload_token_embedding=False,
                dflash_block_size=8,
                tp_size=tp,
                fits=True,
                estimated_kv_note="~2.5M–3.5M NVFP4 KV (GPU-resident FP8 PLE + 0.18 GB DFlash2 Ring)",
                warnings=tuple(warnings),
                **q4_meta,
            )
        if eff_vram >= 44.0:
            # RTX PRO 5000 48 GB (1x): offload FP8 PLE to host RAM (~22 GB GPU weights).
            return ProfilePlan(
                profile=profile,
                context_length=1048576,
                max_total_tokens=2500000,
                mem_fraction_static=0.93,
                max_mamba_cache_size=64,
                max_running_requests=16,
                ple_offload=True,
                ple_offload_token_embedding=False,
                dflash_block_size=8,
                tp_size=tp,
                fits=True,
                estimated_kv_note="~2.0M–3.0M NVFP4 KV (host-offloaded PLE + 0.18 GB DFlash2 Ring)",
                warnings=tuple(warnings),
                ple_offload_backend=ple_bk,
                **q4_meta,
            )
        if eff_vram >= 28.0:
            # RTX 5090 / 5090D 32 GB (1x): offload both PLE + BF16 embed_tokens.
            return ProfilePlan(
                profile=profile,
                context_length=1048576,
                max_total_tokens=1000000,
                mem_fraction_static=0.92,
                max_mamba_cache_size=32,
                max_running_requests=8,
                ple_offload=True,
                ple_offload_token_embedding=not hw.is_uma,
                dflash_block_size=8,
                tp_size=tp,
                fits=True,
                estimated_kv_note="~500K–1.0M NVFP4 KV (host PLE + embed offload + 0.18 GB DFlash2 Ring, mamba=32)",
                warnings=tuple(warnings),
                ple_offload_backend=ple_bk,
                **q4_meta,
            )
        warnings.append(
            f"Effective VRAM {eff_vram:.1f} GiB is below the 32 GB minimum for Qwen4-35B-A3B-NVFP4."
        )
        return ProfilePlan(
            profile=profile,
            context_length=262144,
            max_total_tokens=512000,
            mem_fraction_static=0.90,
            max_mamba_cache_size=16,
            max_running_requests=4,
            ple_offload=True,
            ple_offload_token_embedding=not hw.is_uma,
            dflash_block_size=4,
            tp_size=tp,
            fits=False,
            estimated_kv_note="Insufficient VRAM (needs >= 32 GB or --tp 2)",
            warnings=tuple(warnings),
            ple_offload_backend=ple_bk,
            **q4_meta,
        )

    # qwen38-512k / agent-venus-125b / agent-venus-125b-512k / agent-venus-125b-high-kv
    # (Qwen4Exp H=2560, 48L, E=512, top_k=10, 51B FP8 PLE: ~69.5 GiB target + ~1.35 GiB MTP w/ PLE & embed offload)
    is_agent_venus_125b_high_kv = profile == "agent-venus-125b-high-kv"
    is_agent_venus_125b = profile in ("agent-venus-125b", "agent-venus-125b-512k", "agent-venus-125b-high-kv")
    q38_ctx = 262144 if profile == "agent-venus-125b" else 524288
    q38_env_defaults: tuple[tuple[str, str], ...] = (
        (
            ("QUASAR_CSF_MOE_SCALES", "1"),
            ("QUASAR_CSF_CODEC", "fw4"),
            ("QUASAR_VIT_DYNAMIC_OFFLOAD", "1"),
            ("QUASAR_PERSISTENT_HC_MOE_WITH_SHARED_MAX_M", "64"),
            ("QUASAR_PERSISTENT_HC_MOE_MAX_M", "64"),
        )
        if is_agent_venus_125b_high_kv
        else ()
    )
    q38_meta = {
        "ple_offload_backend": _select_ple_offload_backend(hw)[0],
        "kv_cache_dtype": "nvfp4",
        "qsa_indexer_dtype": "fp8_e4m3",
        "chunked_prefill_size": 4096 if is_agent_venus_125b else 2048,
        "spec_algo_default": "nextn",
        "tool_call_parser": "qwen3_coder",
        "reasoning_parser": "qwen3",
        "is_hybrid_qwen": True,
        "preserve_multimodal": True,
        "env_defaults": q38_env_defaults,
    }
    if eff_vram >= 140.0:
        # 2x PRO 6000D (168G), 2x PRO 5000 72G (144G), 2x PRO 6000 (192G), B200 (180G).
        return ProfilePlan(
            profile=profile,
            context_length=q38_ctx,
            max_total_tokens=4000000,
            mem_fraction_static=0.93,
            max_mamba_cache_size=64,
            max_running_requests=16,
            ple_offload=True,
            ple_offload_token_embedding=False,
            dflash_block_size=8 if is_agent_venus_125b else 4,
            tp_size=tp,
            fits=True,
            estimated_kv_note="4M+ NVFP4 KV (multi-GPU / high-VRAM headroom)",
            warnings=tuple(warnings),
            **q38_meta,
        )
    if eff_vram >= 90.0:
        # 1x RTX PRO 6000 96G (verified 1.48M KV w/ native FP8 MTP, 2.30M KV w/ csf_fw4 + dynamic ViT offload,
        # or 1.70M w/ DFlash2), 2x PRO 5000 48G (96G), 4x 5090 (128G), GB10 UMA.
        if is_agent_venus_125b_high_kv:
            kv_tokens_96g = 2300000
            mem_frac_96g = 0.88 if hw.is_uma else 0.960
            kv_note_96g = (
                "~1.77M NVFP4 KV on 1x 96 GB (512K YaRN + csf_fw4 inline M=1..64 + zero-idle-VRAM dynamic ViT offload; >=1.1 GiB post-bench headroom)"
                if not hw.is_uma
                else "2.30M NVFP4 KV (128 GB UMA, 512K YaRN + csf_fw4 inline M=1..64 + dynamic ViT offload)"
            )
        else:
            kv_tokens_96g = 1480000 if is_agent_venus_125b else 2000000
            mem_frac_96g = 0.88 if hw.is_uma else (0.968 if is_agent_venus_125b else 0.962)
            kv_note_96g = (
                "1.48M NVFP4 KV on 1x 96 GB (256K native / 512K YaRN + tuned block-FP8 MTP + 0072 NVFP4 head + 4-bucket; >=1.5 GiB headroom)"
                if (is_agent_venus_125b and not hw.is_uma)
                else (
                    "1.70M–2.15M NVFP4 KV (verified on 1x 96 GB: full C16 DFlash2 Ring or NEXTN)"
                    if not hw.is_uma
                    else "1.5M+ NVFP4 KV (128 GB UMA)"
                )
            )
        return ProfilePlan(
            profile=profile,
            context_length=q38_ctx,
            max_total_tokens=kv_tokens_96g,
            mem_fraction_static=mem_frac_96g,
            max_mamba_cache_size=64,
            max_running_requests=16,
            ple_offload=True,
            ple_offload_token_embedding=not hw.is_uma,
            dflash_block_size=8,
            tp_size=tp,
            fits=True,
            estimated_kv_note=kv_note_96g,
            warnings=tuple(warnings),
            **q38_meta,
        )
    if eff_vram >= 78.0:
        # 1x RTX PRO 6000D 84 GB (or H100 80 GB): trim Mamba slots 64->32 (+1.81 GiB!)
        # 69.51 target + 2.74 native FP8 MTP (post-share) + 1.81 mamba(32) + 0.30 replay + 1.37 graphs = ~75.7 GiB
        # -> ~5.5-7.0 GiB left for NVFP4 KV (~750K-850K tokens) with >= 1.5 GiB headroom!
        # With csf_fw4 (~7.03 GiB freed) + dynamic ViT offload (~1.2-1.5 GiB freed), high-kv unlocks ~1.55M KV on 84G.
        return ProfilePlan(
            profile=profile,
            context_length=q38_ctx,
            max_total_tokens=(
                1550000
                if is_agent_venus_125b_high_kv
                else (850000 if is_agent_venus_125b else 1100000)
            ),
            mem_fraction_static=0.945 if is_agent_venus_125b else 0.955,
            max_mamba_cache_size=32,
            max_running_requests=12,
            ple_offload=True,
            ple_offload_token_embedding=not hw.is_uma,
            dflash_block_size=4,
            tp_size=tp,
            fits=True,
            estimated_kv_note=(
                "~1.55M NVFP4 KV on 1x 84 GB PRO 6000D (csf_fw4 + dynamic ViT offload, mamba=32, max_req=12)"
                if is_agent_venus_125b_high_kv
                else "~750K–850K NVFP4 KV on 1x 84 GB PRO 6000D (mamba=32, max_req=12)"
            ),
            warnings=tuple(warnings),
            **q38_meta,
        )

    needed_tp = 2 if hw.per_gpu_vram_gib >= 44.0 else 4
    model_label = "Agent-Venus-125BA6B" if is_agent_venus_125b else "Qwen3.8-524K"
    alt_profile = "agent-venus-35b" if is_agent_venus_125b else "qwen4-35b-1m"
    warnings.append(
        f"{model_label} (~70 GB base weights after PLE offload) does not fit in {eff_vram:.1f} GiB "
        f"(tp={tp}). Use --tp {needed_tp} on {hw.per_gpu_vram_gib:.0f} GB GPUs, or run --profile {alt_profile}."
    )
    return ProfilePlan(
        profile=profile,
        context_length=q38_ctx,
        max_total_tokens=1000000,
        mem_fraction_static=0.94,
        max_mamba_cache_size=32,
        max_running_requests=8,
        ple_offload=True,
        ple_offload_token_embedding=not hw.is_uma,
        dflash_block_size=4,
        tp_size=tp,
        fits=False,
        estimated_kv_note=f"Needs >= 84 GB single-GPU or --tp {needed_tp}",
        warnings=tuple(warnings),
        **q38_meta,
    )


def _probe_driver_version() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.strip().splitlines()[0].strip() if out.strip() else "unavailable"
    except Exception:
        return "unavailable"


def _dist_version(dist_name: str) -> Optional[str]:
    """Read installed distribution version via importlib.metadata (~1 ms, zero torch import)."""
    try:
        import importlib.metadata as _im

        return _im.version(dist_name)
    except Exception:
        return None


def _parse_ver_tuple(ver: Optional[str]) -> tuple[int, ...]:
    if not ver:
        return ()
    parts: list[int] = []
    for tok in ver.replace("-", ".").split("."):
        digits = ""
        for ch in tok:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits:
            parts.append(int(digits))
        else:
            break
    return tuple(parts)


def _stack_health_warnings(hw: HardwareSnapshot, so_files: list[str]) -> list[str]:
    warns: list[str] = []
    fi_ver = _dist_version("flashinfer-python")
    fi_jit = _dist_version("flashinfer-jit-cache")
    if fi_ver is not None:
        vt = _parse_ver_tuple(fi_ver)
        if vt and vt < (0, 7, 6):
            warns.append(
                f"flashinfer-python=={fi_ver} is below recommended >=0.7.6.post1 "
                "(likely downgraded by SGLang pyproject); re-pin with "
                "`uv pip install --no-deps --extra-index-url https://flashinfer.ai/whl/cu130 "
                "flashinfer-python==0.7.6.post1 flashinfer-jit-cache==0.7.6.post1`."
            )
        if fi_jit is None:
            warns.append(
                "flashinfer-jit-cache is not installed (cold JIT compilation will add several minutes on startup)."
            )
        elif fi_jit.split("+")[0] != fi_ver.split("+")[0]:
            warns.append(
                f"flashinfer-jit-cache=={fi_jit} does not match flashinfer-python=={fi_ver}; kernels will fall back to slow JIT."
            )
    if hw.is_sm12x and not hw.simulated and not so_files:
        warns.append(
            "AOT qfuse_ext.so is NOT BUILT; SM12x FP4 TC MoE fast path will fall back to FlashInfer CUTLASS "
            "(run `quasar build-kernels` or download matching release .so)."
        )
    return warns


def format_doctor_share_markdown(gpu_tier: str = "auto", tp_size: Optional[int] = None) -> str:
    """Build an anonymized Markdown diagnostic bundle safe to paste into GitHub Issues."""
    import platform
    import sys
    from quasar import TARGET_ARCH, UPSTREAM_SGLANG_REF, __version__

    hw = detect_hardware(gpu_tier=gpu_tier, tp_size=tp_size)
    build_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "build"))
    so_files = sorted(glob.glob(os.path.join(build_dir, "qfuse_ext*.so")))
    pkgs: list[str] = []
    for label, dist in (
        ("torch", "torch"),
        ("triton", "triton"),
        ("flashinfer", "flashinfer-python"),
        ("flashinfer-jit-cache", "flashinfer-jit-cache"),
        ("tilelang", "tilelang"),
        ("sglang", "sglang"),
    ):
        v = _dist_version(dist)
        pkgs.append(f"`{label}={v or 'not-installed'}`")

    lines = [
        "### Quasar Anonymized Diagnostic Report",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Quasar Version | `v{__version__}` (`{TARGET_ARCH}`) |",
        f"| Upstream SGLang Ref | `{UPSTREAM_SGLANG_REF[:12]}` |",
        f"| Platform / Python | `{platform.system()} {platform.machine()}` · Python `{sys.version.split()[0]}` |",
        f"| NVIDIA Driver | `{_probe_driver_version()}` |",
        f"| Host RAM | `{hw.host_ram_gib:.1f} GiB` |",
        f"| GPU Tier / TP | `{hw.tier}` (`tp={hw.tp_size}`, effective VRAM `{hw.total_vram_gib:.1f} GiB`, mode `{'simulated' if hw.simulated else 'live'}`) |",
        f"| AOT `qfuse_ext.so` | `{'READY (' + os.path.basename(so_files[-1]) + ')' if so_files else 'NOT BUILT'}` |",
        f"| Stack Packages | {' · '.join(pkgs)} |",
        "",
        "#### Detected GPUs",
    ]
    for g in hw.gpus:
        sm_txt = f", {g.sm_count} SMs" if g.sm_count else ""
        uma_txt = ", UMA" if g.is_uma else ""
        lines.append(f"- `GPU {g.index}`: {g.name} (`{g.vram_gib:.1f} GiB`, `{g.cc_str}`{sm_txt}{uma_txt})")
    lines.extend(["", "#### Profile Fit Summary"])
    for prof in (
        "qwen38-512k",
        "agent-venus-125b",
        "agent-venus-35b",
        "qwen4-35b-1m",
        "qwen4-35b-8m",
        "qwen4-flash-next",
        "mistral5-nano",
        "gemma4-26b",
        "glm5-flash",
        "deepseek-flash",
    ):
        plan = recommend_profile_plan(prof, hw)
        badge = "FIT" if plan.fits else "NO"
        lines.append(
            f"- `[{badge}] {prof}`: ctx=`{plan.context_length}`, kv_cap=`{plan.max_total_tokens}`, "
            f"mem=`{plan.mem_fraction_static}`, mamba=`{plan.max_mamba_cache_size}`, "
            f"ple_offload=`{plan.ple_offload}`, embed_offload=`{plan.ple_offload_token_embedding}` — {plan.estimated_kv_note}"
        )
    lines.append("")
    lines.append("*Generated by `quasar doctor --share` (hostnames, IPs, paths & API keys excluded).*")
    return "\n".join(lines) + "\n"


def run_doctor(gpu_tier: str = "auto", tp_size: Optional[int] = None, share: bool = False) -> int:
    """Print hardware diagnostics, SM12x kernel status, and recommended launch commands."""
    if share:
        print(format_doctor_share_markdown(gpu_tier=gpu_tier, tp_size=tp_size), end="")
        return 0
    from quasar import TARGET_ARCH, UPSTREAM_SGLANG_REF, __version__

    hw = detect_hardware(gpu_tier=gpu_tier, tp_size=tp_size)
    build_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "build"))
    so_files = sorted(glob.glob(os.path.join(build_dir, "qfuse_ext*.so")))
    fi_ver = _dist_version("flashinfer-python")
    fi_jit = _dist_version("flashinfer-jit-cache")
    torch_ver = _dist_version("torch")

    print(f"Quasar Doctor v{__version__}")
    print(f"  Upstream SGLang ref : {UPSTREAM_SGLANG_REF}")
    print(f"  Build target arch   : {TARGET_ARCH}")
    print(
        f"  Hardware mode       : {'simulated (' + gpu_tier + ')' if hw.simulated else 'live NVML/CUDA probe'}"
    )
    print(f"  Host RAM            : {hw.host_ram_gib:.1f} GiB")
    print(f"  Resolved GPU tier   : {hw.tier} (tp={hw.tp_size}, effective VRAM={hw.total_vram_gib:.1f} GiB)")
    for g in hw.gpus:
        sm_txt = f", {g.sm_count} SMs" if g.sm_count else ""
        uma_txt = ", UMA" if g.is_uma else ""
        print(f"    GPU {g.index}: {g.name} | {g.vram_gib:.1f} GiB | {g.cc_str}{sm_txt}{uma_txt}")

    if torch_ver or fi_ver:
        print(
            f"  Stack packages      : torch={torch_ver or 'n/a'} | flashinfer={fi_ver or 'n/a'} | jit-cache={fi_jit or 'missing'}"
        )
    print(
        f"  SM12x AOT qfuse_ext : {'READY (' + os.path.basename(so_files[-1]) + ')' if so_files else 'NOT BUILT (run `quasar build-kernels`)'}"
    )
    if hw.is_sm12x:
        moe_label = "MoE FP4 TC + " if so_files else "CUTLASS MoE (build qfuse_ext for FP4 TC) + "
        print(f"  SM12x fast kernels  : ENABLED ({moe_label}Rowwise-FP8 HC + In-Place NVFP4 QSA)")
    else:
        print("  SM12x fast kernels  : FALLBACK (upstream SGLang/FlashInfer)")
    if hw.tp_size > 1:
        print(
            "  Multi-GPU TP note   : TP > 1 active; single-rank SM120 MoE/HC hooks auto-fallback cleanly to TP-safe SGLang kernels."
        )

    print("\nRecommended Profiles on This Hardware:")
    for prof in (
        "qwen38-512k",
        "agent-venus-125b",
        "agent-venus-35b",
        "qwen4-35b-1m",
        "qwen4-35b-8m",
        "qwen4-flash-next",
        "mistral5-nano",
        "gemma4-26b",
        "glm5-flash",
        "deepseek-flash",
    ):
        plan = recommend_profile_plan(prof, hw)
        badge = "FIT " if plan.fits else "NO  "
        print(
            f"  [{badge}] {prof:16s} | ctx={plan.context_length:<7d} | kv_cap={plan.max_total_tokens:<7d} "
            f"| mem={plan.mem_fraction_static:<5.3f} | mamba={plan.max_mamba_cache_size:<2d} | req={plan.max_running_requests:<2d} "
            f"| ple_offload={str(plan.ple_offload):<5s} | embed_offload={str(plan.ple_offload_token_embedding):<5s}"
        )
        print(f"         -> {plan.estimated_kv_note}")
        for w in plan.warnings:
            print(f"         !  {w}")

    for warn in _stack_health_warnings(hw, so_files):
        print(f"\n  [WARN] {warn}")
    if hw.host_ram_gib and hw.host_ram_gib < 64.0:
        print(
            f"\n  [WARN] Host RAM is {hw.host_ram_gib:.1f} GiB; Qwen3.8 PLE host offload needs ~50 GiB free RAM."
        )
    return 0
