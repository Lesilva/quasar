// qfuse extension bindings (DP4A qf_moe + SM120 TC qf_moe_tc + SM120 ZenMoE prefill + SM120 PTX QSA verify).
#include <torch/extension.h>

at::Tensor nvfp4_moe_decode(const at::Tensor & x, const at::Tensor & topk_ids, const at::Tensor & topk_w,
                            const at::Tensor & w13, const at::Tensor & w13_sf, const at::Tensor & g1_alpha,
                            const at::Tensor & a1_gs, const at::Tensor & w2, const at::Tensor & w2_sf,
                            const at::Tensor & g2_alpha, const at::Tensor & a2_gs, bool pdl,
                            const c10::optional<at::Tensor> & shared_out,
                            const c10::optional<at::Tensor> & shared_gate_w,
                            int64_t shared_event_handle);
bool nvfp4_moe_prealloc(const at::Tensor & like, int max_t);

at::Tensor nvfp4_moe_tc_decode(const at::Tensor & x, const at::Tensor & topk_ids, const at::Tensor & topk_w,
                               const at::Tensor & w13, const at::Tensor & w13_sf, const at::Tensor & g1_alpha,
                               const at::Tensor & a1_gs, const at::Tensor & w2, const at::Tensor & w2_sf,
                               const at::Tensor & g2_alpha, const at::Tensor & a2_gs, bool pdl,
                               const c10::optional<at::Tensor> & shared_out,
                               const c10::optional<at::Tensor> & shared_gate_w,
                               int64_t shared_event_handle);
bool nvfp4_moe_tc_prealloc(const at::Tensor & like, int64_t max_h, int64_t max_i, int64_t max_topk, int64_t max_e);

at::Tensor nvfp4_moe_zen_prefill(const at::Tensor & x, const at::Tensor & topk_ids, const at::Tensor & topk_w,
                                 const at::Tensor & w13, const at::Tensor & w13_sf, const at::Tensor & g1_alpha,
                                 const at::Tensor & a1_gs, const at::Tensor & w2, const at::Tensor & w2_sf,
                                 const at::Tensor & g2_alpha, const at::Tensor & a2_gs, int64_t variant);
bool nvfp4_moe_zen_prealloc(const at::Tensor & like, int64_t max_t, int64_t max_e, int64_t max_topk,
                            int64_t max_h, int64_t max_i, bool two_limb);

bool qsa_sm120_fp4_verify_prealloc(
    const at::Tensor& like, int64_t max_rows, int64_t max_heads_q, int64_t max_splits);
at::Tensor qsa_sm120_fp4_verify(
    const at::Tensor& q,
    const at::Tensor& k_codes,
    const at::Tensor& v_codes,
    const at::Tensor& k_scales,
    const at::Tensor& v_scales,
    const at::Tensor& k_global_scale,
    const at::Tensor& v_global_scale,
    const at::Tensor& req_to_token,
    const at::Tensor& row_requests,
    const at::Tensor& topk_indices,
    const at::Tensor& seq_lens,
    double scale,
    const c10::optional<at::Tensor>& output_gate,
    int64_t num_splits_override,
    bool is_block_indices,
    bool pdl);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nvfp4_moe_decode", &nvfp4_moe_decode, "decode-size NVFP4 W4A4 MoE (1..16 tokens, optional fused shared-expert gate-add)",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_w"), py::arg("w13"), py::arg("w13_sf"), py::arg("g1_alpha"),
          py::arg("a1_gs"), py::arg("w2"), py::arg("w2_sf"), py::arg("g2_alpha"), py::arg("a2_gs"), py::arg("pdl") = true,
          py::arg("shared_out") = c10::nullopt, py::arg("shared_gate_w") = c10::nullopt, py::arg("shared_event") = 0);
    m.def("nvfp4_moe_prealloc", &nvfp4_moe_prealloc, "allocate persistent qf_moe scratch on like.device",
          py::arg("like"), py::arg("max_t") = 8);
    m.def("nvfp4_moe_tc_decode", &nvfp4_moe_tc_decode, "SM120 TC NVFP4 W4A4 MoE (1..128 tokens, generic H%128==0, I%64==0, topk<=32, E<=1024, optional fused shared-expert gate-add)",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_w"), py::arg("w13"), py::arg("w13_sf"), py::arg("g1_alpha"),
          py::arg("a1_gs"), py::arg("w2"), py::arg("w2_sf"), py::arg("g2_alpha"), py::arg("a2_gs"), py::arg("pdl") = true,
          py::arg("shared_out") = c10::nullopt, py::arg("shared_gate_w") = c10::nullopt, py::arg("shared_event") = 0);
    m.def("nvfp4_moe_tc_prealloc", &nvfp4_moe_tc_prealloc, "allocate persistent qf_moe_tc workspace on like.device",
          py::arg("like"), py::arg("max_h") = 2560, py::arg("max_i") = 640, py::arg("max_topk") = 10, py::arg("max_e") = 512);
    m.def("nvfp4_moe_zen_prefill", &nvfp4_moe_zen_prefill, "SM120 ZenMoE in-place fused NVFP4 SwiGLU prefill MoE",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_w"), py::arg("w13"), py::arg("w13_sf"), py::arg("g1_alpha"),
          py::arg("a1_gs"), py::arg("w2"), py::arg("w2_sf"), py::arg("g2_alpha"), py::arg("a2_gs"), py::arg("variant") = -1);
    m.def("nvfp4_moe_zen_prealloc", &nvfp4_moe_zen_prealloc, "allocate persistent ZenMoE prefill workspace on like.device",
          py::arg("like"), py::arg("max_t") = 8192, py::arg("max_e") = 512, py::arg("max_topk") = 10,
          py::arg("max_h") = 2560, py::arg("max_i") = 640, py::arg("two_limb") = false);
    m.def("qsa_sm120_fp4_verify_prealloc", &qsa_sm120_fp4_verify_prealloc,
          "Preallocate persistent workspace for SM120 PTX NVFP4 verify attention",
          py::arg("like"), py::arg("max_rows") = 256, py::arg("max_heads_q") = 24,
          py::arg("max_splits") = 32);
    m.def("qsa_sm120_fp4_verify", &qsa_sm120_fp4_verify,
          "SM120 PTX NVFP4 Tensor-Core sparse decode/verify attention + optional fused output gate",
          py::arg("q"), py::arg("k_codes"), py::arg("v_codes"),
          py::arg("k_scales"), py::arg("v_scales"),
          py::arg("k_global_scale"), py::arg("v_global_scale"),
          py::arg("req_to_token"), py::arg("row_requests"),
          py::arg("topk_indices"), py::arg("seq_lens"),
          py::arg("scale"),
          py::arg("output_gate") = c10::nullopt,
          py::arg("num_splits") = 0,
          py::arg("is_block_indices") = false,
          py::arg("pdl") = true);
}
