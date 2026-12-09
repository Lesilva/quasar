// qfuse extension bindings (DP4A qf_moe + SM120 TC qf_moe_tc + SM120 ZenMoE prefill).
#include <torch/extension.h>

at::Tensor nvfp4_moe_decode(const at::Tensor & x, const at::Tensor & topk_ids, const at::Tensor & topk_w,
                            const at::Tensor & w13, const at::Tensor & w13_sf, const at::Tensor & g1_alpha,
                            const at::Tensor & a1_gs, const at::Tensor & w2, const at::Tensor & w2_sf,
                            const at::Tensor & g2_alpha, const at::Tensor & a2_gs, bool pdl);
bool nvfp4_moe_prealloc(const at::Tensor & like, int max_t);

at::Tensor nvfp4_moe_tc_decode(const at::Tensor & x, const at::Tensor & topk_ids, const at::Tensor & topk_w,
                               const at::Tensor & w13, const at::Tensor & w13_sf, const at::Tensor & g1_alpha,
                               const at::Tensor & a1_gs, const at::Tensor & w2, const at::Tensor & w2_sf,
                               const at::Tensor & g2_alpha, const at::Tensor & a2_gs, bool pdl);
bool nvfp4_moe_tc_prealloc(const at::Tensor & like, int64_t max_h, int64_t max_i, int64_t max_topk, int64_t max_e);

at::Tensor nvfp4_moe_zen_prefill(const at::Tensor & x, const at::Tensor & topk_ids, const at::Tensor & topk_w,
                                 const at::Tensor & w13, const at::Tensor & w13_sf, const at::Tensor & g1_alpha,
                                 const at::Tensor & a1_gs, const at::Tensor & w2, const at::Tensor & w2_sf,
                                 const at::Tensor & g2_alpha, const at::Tensor & a2_gs, int64_t variant);
bool nvfp4_moe_zen_prealloc(const at::Tensor & like, int64_t max_t, int64_t max_e, int64_t max_topk,
                            int64_t max_h, int64_t max_i, bool two_limb);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nvfp4_moe_decode", &nvfp4_moe_decode, "decode-size NVFP4 W4A4 MoE (1..16 tokens, top-10)",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_w"), py::arg("w13"), py::arg("w13_sf"), py::arg("g1_alpha"),
          py::arg("a1_gs"), py::arg("w2"), py::arg("w2_sf"), py::arg("g2_alpha"), py::arg("a2_gs"), py::arg("pdl") = true);
    m.def("nvfp4_moe_prealloc", &nvfp4_moe_prealloc, "allocate persistent qf_moe scratch on like.device",
          py::arg("like"), py::arg("max_t") = 8);
    m.def("nvfp4_moe_tc_decode", &nvfp4_moe_tc_decode, "SM120 TC NVFP4 W4A4 MoE (1..64 tokens, generic H%128==0, I%64==0, topk<=32, E<=1024)",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_w"), py::arg("w13"), py::arg("w13_sf"), py::arg("g1_alpha"),
          py::arg("a1_gs"), py::arg("w2"), py::arg("w2_sf"), py::arg("g2_alpha"), py::arg("a2_gs"), py::arg("pdl") = true);
    m.def("nvfp4_moe_tc_prealloc", &nvfp4_moe_tc_prealloc, "allocate persistent qf_moe_tc workspace on like.device",
          py::arg("like"), py::arg("max_h") = 2560, py::arg("max_i") = 640, py::arg("max_topk") = 10, py::arg("max_e") = 512);
    m.def("nvfp4_moe_zen_prefill", &nvfp4_moe_zen_prefill, "SM120 ZenMoE in-place fused NVFP4 SwiGLU prefill MoE",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_w"), py::arg("w13"), py::arg("w13_sf"), py::arg("g1_alpha"),
          py::arg("a1_gs"), py::arg("w2"), py::arg("w2_sf"), py::arg("g2_alpha"), py::arg("a2_gs"), py::arg("variant") = -1);
    m.def("nvfp4_moe_zen_prealloc", &nvfp4_moe_zen_prealloc, "allocate persistent ZenMoE prefill workspace on like.device",
          py::arg("like"), py::arg("max_t") = 8192, py::arg("max_e") = 512, py::arg("max_topk") = 10,
          py::arg("max_h") = 2560, py::arg("max_i") = 640, py::arg("two_limb") = false);
}
