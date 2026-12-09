"""Hardware discovery, GPU-tier auto-sizing, and `quasar doctor` diagnostics.

Supports single- and multi-GPU deployments across NVIDIA Blackwell SM12x GPUs
(RTX PRO 6000 96 GB, RTX PRO 6000D 84 GB, RTX PRO 5000 72/48 GB, RTX 5090/5090D 32 GB,
DGX Spark / GB10 128 GB UMA) as well as graceful fallback on SM90/SM100 GPUs.
"""
from __future__ import annotations

import dataclasses
import glob
import os
import subprocess
from typing import Optional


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


def recommend_profile_plan(profile: str, hw: HardwareSnapshot) -> ProfilePlan:
    """Compute hardware-aware serving defaults for Qwen3.8 or Qwen4-35B."""
    eff_vram = hw.total_vram_gib
    tp = max(1, hw.tp_size)
    warnings: list[str] = []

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
        )

    if profile == "qwen4-generic":
        return ProfilePlan(
            profile="qwen4-generic",
            context_length=0,  # inherit from model config.json
            max_total_tokens=0,  # auto-size KV pool for new/custom Qwen4 dimensions
            mem_fraction_static=0.86 if hw.is_uma else 0.92,
            max_mamba_cache_size=32 if eff_vram < 80.0 else 64,
            max_running_requests=8 if eff_vram < 48.0 else 16,
            ple_offload=eff_vram < 64.0,
            ple_offload_token_embedding=eff_vram < 40.0 and not hw.is_uma,
            dflash_block_size=8,
            tp_size=tp,
            fits=True,
            estimated_kv_note="Auto-sized NVFP4/BF16 Qwen4 (non-hardcoded dimensions; CUTLASS/B12x MoE fallback)",
            warnings=tuple(warnings),
        )

    if profile in ("qwen4-35b-1m", "qwen4-35b-8m", "qwen4-35b-12m"):
        is_12m = profile == "qwen4-35b-12m"
        is_8m = profile == "qwen4-35b-8m"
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
            )
        if eff_vram >= 78.0:
            # RTX PRO 6000D 84 GB (1x) or H100 80 GB.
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
                estimated_kv_note="~4M–8M NVFP4 KV (+ 0.18 GB DFlash2 Ring)",
                warnings=tuple(warnings),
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
        )

    # qwen38-512k (85B-A10B: ~69.51 GB target + ~1.35 GB MTP w/ PLE & embed offload)
    if eff_vram >= 140.0:
        # 2x PRO 6000D (168G), 2x PRO 5000 72G (144G), 2x PRO 6000 (192G), B200 (180G).
        return ProfilePlan(
            profile="qwen38-512k",
            context_length=524288,
            max_total_tokens=4000000,
            mem_fraction_static=0.93,
            max_mamba_cache_size=64,
            max_running_requests=16,
            ple_offload=True,
            ple_offload_token_embedding=False,
            dflash_block_size=4,
            tp_size=tp,
            fits=True,
            estimated_kv_note="4M+ NVFP4 KV (multi-GPU / high-VRAM headroom)",
            warnings=tuple(warnings),
        )
    if eff_vram >= 90.0:
        # 1x RTX PRO 6000 96G (verified 1,714,240 KV), 2x PRO 5000 48G (96G), 4x 5090 (128G), GB10 UMA.
        return ProfilePlan(
            profile="qwen38-512k",
            context_length=524288,
            max_total_tokens=2000000,
            mem_fraction_static=0.88 if hw.is_uma else 0.962,
            max_mamba_cache_size=64,
            max_running_requests=16,
            ple_offload=True,
            ple_offload_token_embedding=not hw.is_uma,
            dflash_block_size=8,
            tp_size=tp,
            fits=True,
            estimated_kv_note=(
                "1.70M–2.15M NVFP4 KV (verified on 1x 96 GB: full C16 DFlash2 Ring or NEXTN)"
                if not hw.is_uma
                else "1.5M+ NVFP4 KV (128 GB UMA)"
            ),
            warnings=tuple(warnings),
        )
    if eff_vram >= 78.0:
        # 1x RTX PRO 6000D 84 GB (or H100 80 GB): trim Mamba slots 64->32 (+1.81 GiB!)
        # 69.51 target + 1.35 MTP + 1.81 mamba(32) + 0.30 replay + 1.37 graphs = ~74.3 GiB
        # -> ~6.5-7.5 GiB left for NVFP4 KV (~750K-1.0M tokens) with >= 1.8 GiB headroom!
        return ProfilePlan(
            profile="qwen38-512k",
            context_length=524288,
            max_total_tokens=1100000,
            mem_fraction_static=0.955,
            max_mamba_cache_size=32,
            max_running_requests=12,
            ple_offload=True,
            ple_offload_token_embedding=not hw.is_uma,
            dflash_block_size=4,
            tp_size=tp,
            fits=True,
            estimated_kv_note="~750K–1.0M NVFP4 KV on 1x 84 GB PRO 6000D (mamba=32, max_req=12)",
            warnings=tuple(warnings),
        )

    needed_tp = 2 if hw.per_gpu_vram_gib >= 44.0 else 4
    warnings.append(
        f"Qwen3.8-524K (~70 GB base weights after PLE offload) does not fit in {eff_vram:.1f} GiB "
        f"(tp={tp}). Use --tp {needed_tp} on {hw.per_gpu_vram_gib:.0f} GB GPUs, or run --profile qwen4-35b-1m."
    )
    return ProfilePlan(
        profile="qwen38-512k",
        context_length=524288,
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
    for prof in ("qwen38-512k", "qwen4-35b-1m", "qwen4-35b-8m"):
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
    for prof in ("qwen38-512k", "qwen4-35b-1m", "qwen4-35b-8m"):
        plan = recommend_profile_plan(prof, hw)
        badge = "FIT " if plan.fits else "NO  "
        print(
            f"  [{badge}] {prof:13s} | ctx={plan.context_length:<7d} | kv_cap={plan.max_total_tokens:<7d} "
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
