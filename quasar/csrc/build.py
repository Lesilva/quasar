# AOT build of qfuse_ext (no live GPU required).
# Supports QUASAR_CUDA_ARCHS="12.0a" (default: RTX PRO 6000 / 6000D / 5000 / RTX 5090)
# or multi-arch fatbin e.g. QUASAR_CUDA_ARCHS="12.0a;12.1a" (adds DGX Spark / GB10).
import glob
import os
import time

archs_raw = os.environ.get("QUASAR_CUDA_ARCHS", "12.0a")
archs = [a.strip() for a in archs_raw.replace(",", ";").split(";") if a.strip()]
gencodes = []
for a in archs:
    code = a.replace(".", "").replace("+PTX", "")
    # SM12x FP4 block-scaled MMA instructions require the arch-specific 'a' suffix (sm_120a / sm_121a).
    if code in ("120", "121"):
        code += "a"
    gencodes.append(f"-gencode=arch=compute_{code},code=sm_{code}")
os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(archs)

from torch.utils.cpp_extension import load

d = os.path.dirname(os.path.abspath(__file__))
bd = os.path.join(os.path.dirname(d), "build")
os.makedirs(bd, exist_ok=True)
t = time.time()
load(
    name="qfuse_ext",
    sources=[
        d + "/bind.cpp",
        d + "/qf_moe.cu",
        d + "/qf_moe_tc.cu",
        d + "/qf_moe_zen_prefill.cu",
        d + "/qf_moe_nvfp4_transposed.cu",
        d + "/qf_fused_router_sm120.cu",
        d + "/qf_bf12_csr_gemv.cu",
        d + "/qf_screened_lm_head_sm120.cu",
        d + "/qf_persistent_shortcut_moe_sm120.cu",
        d + "/qf_persistent_hc_moe_sm120.cu",
        d + "/qf_csf_scales_sm120.cu",
        d + "/qsa_sm120_fp4_verify.cu",
        d + "/hc_boundary_fp8_sm120.cu",
        d + "/qf_pdl_gemv.cu",
        d + "/qf_gdn_prefill_conv_qkv.cu",
        d + "/qf_gdn_verify_sm120.cu",
        d + "/sparse_mqa_sm120.cu",
        d + "/sparse_mqa_indexer_sm120.cu",
        d + "/qf_mxfp8_gemv.cu",
        d + "/qf_mxfp8_prefill_sm120.cu",
        d + "/qf_moe_mxfp4_relu2.cu",
        d + "/qf_moe_mxfp4_prefill.cu",
        d + "/qf_moe_mxfp4_c2_sparse.cu",
        d + "/qf_moe_block_fp8.cu",
        d + "/qf_gdp_sm120.cu",
        d + "/qf_gdp_prefill_sm120.cu",
        d + "/qf_rowwise_fp8_gemv.cu",
        d + "/qf_shortcut_sm120.cu",
        d + "/qf_ple_fast_loader.cpp",
        d + "/qf_safetensors_fast_loader.cpp",
        d + "/qf_engram_nvme.cpp",
        d + "/qf_moe_trellis2b_sm120.cu",
    ],
    build_directory=bd,
    verbose=True,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", *gencodes, "--use_fast_math", "-lineinfo"],
)
print("built in", round(time.time() - t, 1), "s:", glob.glob(bd + "/*.so"))
