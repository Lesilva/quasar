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

at::Tensor mxfp4_moe_relu2_prefill(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w1,
    const at::Tensor& w1_scale,
    const at::Tensor& w2,
    const at::Tensor& w2_scale,
    double clamp_limit,
    const c10::optional<at::Tensor>& out,
    bool pdl,
    int64_t variant);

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
                                 const at::Tensor & g2_alpha, const at::Tensor & a2_gs, int64_t variant,
                                 const c10::optional<at::Tensor> & shared_out,
                                 const c10::optional<at::Tensor> & shared_gate_w,
                                 int64_t shared_event_handle,
                                 const c10::optional<at::Tensor> & shared_g_out);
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

void hc_boundary_fp8_sm120(
    const at::Tensor& x,
    const at::Tensor& y,
    const at::Tensor& gate_in,
    const at::Tensor& x_out,
    const at::Tensor& norm_w,
    const at::Tensor& down_fp8,
    const at::Tensor& s_down,
    const at::Tensor& up_fp8,
    const at::Tensor& s_up,
    const at::Tensor& inject_bf16,
    const at::Tensor& normed,
    const at::Tensor& t_buf,
    const at::Tensor& gate_out,
    const at::Tensor& out,
    double eps,
    bool combine,
    bool has_inject,
    bool use_pdl,
    bool prefetch,
    const c10::optional<at::Tensor>& aux_out);

void hc_boundary_apply_sm120(
    const at::Tensor& y,
    const at::Tensor& r,
    const at::Tensor& gate,
    const at::Tensor& out,
    bool use_pdl);

at::Tensor qf_pdl_bf16_gemv(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& out,
    bool pdl,
    int64_t variant);

at::Tensor qf_pdl_fp8_gemv(
    const at::Tensor& x,
    const at::Tensor& w,
    const at::Tensor& scale,
    const c10::optional<at::Tensor>& out,
    bool pdl,
    int64_t variant);

at::Tensor qf_pdl_fp8_gemv_norm_gated(
    const at::Tensor& x,
    const at::Tensor& z,
    const at::Tensor& norm_weight,
    const at::Tensor& w,
    const at::Tensor& scale,
    double eps,
    bool sigmoid_gate,
    const c10::optional<at::Tensor>& out,
    const c10::optional<at::Tensor>& workspace,
    bool pdl,
    int64_t variant);

std::tuple<at::Tensor, at::Tensor, at::Tensor> qf_gdn_prefill_conv_qkv(
    const at::Tensor& x,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& conv_states,
    const at::Tensor& query_start_loc,
    const c10::optional<at::Tensor>& cache_indices,
    const c10::optional<at::Tensor>& has_initial_state,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_dim,
    double eps,
    int64_t pad_slot_id,
    bool silu,
    bool pdl,
    int64_t variant);

bool sparse_mqa_sm120_nvfp4_prealloc(
    const at::Tensor& like, int64_t max_rows, int64_t max_heads_q, int64_t max_splits);
at::Tensor sparse_mqa_sm120_nvfp4_fwd(
    const at::Tensor& q,
    const at::Tensor& kv_rows,
    const at::Tensor& indices,
    const c10::optional<at::Tensor>& topk_length,
    double scale,
    const c10::optional<at::Tensor>& out_opt,
    int64_t num_splits_override,
    bool pdl);

at::Tensor sparse_mqa_indexer_paged_sm120(
    const at::Tensor& q,
    const at::Tensor& weights,
    const at::Tensor& k_cache,
    const at::Tensor& block_table,
    const at::Tensor& context_lens,
    int64_t score_width,
    int64_t num_heads,
    int64_t group_rows,
    const c10::optional<at::Tensor>& row_to_req,
    const c10::optional<at::Tensor>& out_opt,
    bool clean_logits,
    bool pdl);
at::Tensor sparse_mqa_indexer_ragged_sm120(
    const at::Tensor& q,
    const at::Tensor& weights,
    const at::Tensor& k,
    const at::Tensor& k_scales,
    const at::Tensor& starts,
    const at::Tensor& ends,
    int64_t num_heads,
    const c10::optional<at::Tensor>& out_opt,
    bool clean_logits,
    bool pdl);

bool mxfp8_w8a16_prealloc(
    const at::Tensor& like,
    int64_t max_m,
    int64_t max_n,
    int64_t max_splits);
at::Tensor mxfp8_w8a16_gemv(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale_inv,
    const c10::optional<at::Tensor>& out,
    const c10::optional<at::Tensor>& bias,
    bool pdl,
    int64_t variant,
    double clamp_limit);

bool mxfp4_moe_relu2_prealloc(
    const at::Tensor& like,
    int64_t max_m,
    int64_t hidden,
    int64_t inter,
    int64_t top_k);
at::Tensor mxfp4_moe_relu2_decode(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w1,
    const at::Tensor& w1_scale,
    const at::Tensor& w2,
    const at::Tensor& w2_scale,
    double clamp_limit,
    const c10::optional<at::Tensor>& out,
    bool pdl,
    const c10::optional<at::Tensor>& fc2_norm_weight,
    double fc2_norm_eps,
    int64_t variant);
std::tuple<at::Tensor, at::Tensor> route_mistral5_sm120(
    const at::Tensor& gating_output,
    const at::Tensor& bias,
    int64_t topk,
    bool renormalize,
    bool bias_on_logits,
    double routed_scale,
    bool pdl);

bool block_fp8_moe_prealloc(
    const at::Tensor& like,
    int64_t max_m,
    int64_t hidden,
    int64_t inter,
    int64_t top_k);
at::Tensor block_fp8_moe_decode(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w13,
    const at::Tensor& w13_scale,
    const at::Tensor& w2,
    const at::Tensor& w2_scale,
    double routed_scaling_factor,
    const c10::optional<at::Tensor>& out,
    bool pdl);

bool gdp_sm120_prealloc(
    const at::Tensor& like,
    int64_t max_tokens,
    int64_t num_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t num_householder);
at::Tensor gdp_decode_verify_sm120(
    const at::Tensor& mixed_qkv,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& conv_weights,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const c10::optional<at::Tensor>& decay_upper,
    const at::Tensor& conv_states,
    const at::Tensor& ssm_states,
    const at::Tensor& cache_indices,
    const c10::optional<at::Tensor>& window,
    const c10::optional<at::Tensor>& window_rows,
    const c10::optional<at::Tensor>& scratch,
    const c10::optional<at::Tensor>& scratch_rows,
    int64_t num_householder,
    int64_t steps,
    bool pdl);

std::tuple<at::Tensor, c10::optional<at::Tensor>> wide_residual_norm_sm120(
    const at::Tensor& streams,
    const at::Tensor& read1,
    const at::Tensor& norm1,
    double eps1,
    const c10::optional<at::Tensor>& update,
    const c10::optional<at::Tensor>& extra,
    const c10::optional<at::Tensor>& write_scale,
    const c10::optional<at::Tensor>& retain,
    const c10::optional<at::Tensor>& read2,
    const c10::optional<at::Tensor>& norm2,
    double eps2,
    bool pdl);

at::Tensor clamped_relu2_sm120(
    const at::Tensor& x,
    double limit,
    bool inplace,
    bool pdl);

at::Tensor gdp_prefill_sm120(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& alpha,
    const at::Tensor& beta,
    const at::Tensor& ssm_states,
    const at::Tensor& cache_indices,
    const at::Tensor& cu_seqlens,
    bool pdl);

at::Tensor rowwise_fp8_w8a16_gemv(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& scale,
    const c10::optional<at::Tensor>& out,
    const c10::optional<at::Tensor>& bias,
    bool pdl,
    int64_t variant);

at::Tensor gdn_replayssm_verify_sm120(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& checkpoint_state,
    const at::Tensor& d_cache,
    const at::Tensor& k_cache,
    const at::Tensor& g_cache,
    const c10::optional<at::Tensor>& rawv_cache,
    const c10::optional<at::Tensor>& rawk_cache,
    const c10::optional<at::Tensor>& beta_cache,
    const at::Tensor& out,
    const at::Tensor& query_start_loc,
    const at::Tensor& ssm_state_indices,
    const at::Tensor& replay_indices,
    const at::Tensor& write_pos,
    const at::Tensor& cache_base,
    const at::Tensor& is_flush,
    double scale,
    int64_t max_spec_len,
    bool use_qk_l2norm,
    int64_t null_block_id,
    bool pdl);

at::Tensor gdn_recurrent_verify_sm120(
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& a,
    const at::Tensor& b,
    const c10::optional<at::Tensor>& initial_state_source,
    const c10::optional<at::Tensor>& initial_state_indices,
    const c10::optional<at::Tensor>& cu_seqlens,
    const c10::optional<at::Tensor>& intermediate_states_buffer,
    const c10::optional<at::Tensor>& intermediate_state_indices,
    const c10::optional<at::Tensor>& u_states_buffer,
    const c10::optional<at::Tensor>& k_states_buffer,
    const c10::optional<at::Tensor>& g_states_buffer,
    double scale,
    double softplus_beta,
    double softplus_threshold,
    bool use_qk_l2norm,
    bool disable_state_update,
    bool round_beta_bf16,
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
    m.def("nvfp4_moe_zen_prefill", &nvfp4_moe_zen_prefill, "SM120 ZenMoE in-place fused NVFP4 SwiGLU prefill MoE (optional fused or deferred-downstream shared-expert gate-add)",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_w"), py::arg("w13"), py::arg("w13_sf"), py::arg("g1_alpha"),
          py::arg("a1_gs"), py::arg("w2"), py::arg("w2_sf"), py::arg("g2_alpha"), py::arg("a2_gs"), py::arg("variant") = -1,
          py::arg("shared_out") = c10::nullopt, py::arg("shared_gate_w") = c10::nullopt, py::arg("shared_event") = 0,
          py::arg("shared_g_out") = c10::nullopt);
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
    m.def("hc_boundary_fp8_sm120", &hc_boundary_fp8_sm120,
          "SM120 AOT CUDA PDL Rowwise-FP8 HyperConnection boundary fusion (M=1..128, HC=4, H in {2048,2560,3072,4096})",
          py::arg("x"), py::arg("y"), py::arg("gate_in"), py::arg("x_out"),
          py::arg("norm_w"), py::arg("down_fp8"), py::arg("s_down"),
          py::arg("up_fp8"), py::arg("s_up"), py::arg("inject_bf16"),
          py::arg("normed"), py::arg("t_buf"), py::arg("gate_out"), py::arg("out"),
          py::arg("eps"), py::arg("combine") = true, py::arg("has_inject") = true,
          py::arg("use_pdl") = true, py::arg("prefetch") = true,
          py::arg("aux_out") = c10::nullopt);
    m.def("hc_boundary_apply_sm120", &hc_boundary_apply_sm120,
          "SM120 AOT CUDA PDL deferred HyperConnection combine apply (HC=4, [M,4] or [M,4,4] gate)",
          py::arg("y"), py::arg("r"), py::arg("gate"), py::arg("out"),
          py::arg("use_pdl") = true);
    m.def("qf_pdl_bf16_gemv", &qf_pdl_bf16_gemv,
          "SM120 AOT CUDA PDL BF16 GEMV (M=1..16, any K%64==0, zero global atomics)",
          py::arg("x"), py::arg("w"),
          py::arg("out") = c10::nullopt,
          py::arg("pdl") = true,
          py::arg("variant") = 0);
    m.def("qf_pdl_fp8_gemv", &qf_pdl_fp8_gemv,
          "SM120 AOT CUDA PDL Rowwise-FP8 W8A16 GEMV (M=1..16, any K%64==0, zero global atomics)",
          py::arg("x"), py::arg("w"), py::arg("scale"),
          py::arg("out") = c10::nullopt,
          py::arg("pdl") = true,
          py::arg("variant") = 0);
    m.def("qf_pdl_fp8_gemv_norm_gated", &qf_pdl_fp8_gemv_norm_gated,
          "SM120 AOT CUDA PDL Fused RMSNormGated (G=128) + Rowwise-FP8 W8A16 GEMV (M=1..16, K%128==0)",
          py::arg("x"), py::arg("z"), py::arg("norm_weight"),
          py::arg("w"), py::arg("scale"),
          py::arg("eps") = 1e-6,
          py::arg("sigmoid_gate") = false,
          py::arg("out") = c10::nullopt,
          py::arg("workspace") = c10::nullopt,
          py::arg("pdl") = true,
          py::arg("variant") = 0);
    m.def("qf_gdn_prefill_conv_qkv", &qf_gdn_prefill_conv_qkv,
          "SM120 AOT CUDA 1-pass fused GDN prefill causal_conv1d (W=4) + SiLU + conv_state + QKV split + Q/K L2Norm",
          py::arg("x"), py::arg("weight"),
          py::arg("bias") = c10::nullopt,
          py::arg("conv_states") = c10::nullopt,
          py::arg("query_start_loc"),
          py::arg("cache_indices") = c10::nullopt,
          py::arg("has_initial_state") = c10::nullopt,
          py::arg("num_k_heads"), py::arg("num_v_heads"), py::arg("head_dim"),
          py::arg("eps") = 1e-6,
          py::arg("pad_slot_id") = -1,
          py::arg("silu") = true,
          py::arg("pdl") = true,
          py::arg("variant") = 0);
    m.def("sparse_mqa_sm120_nvfp4_prealloc", &sparse_mqa_sm120_nvfp4_prealloc,
          "Preallocate persistent workspace for SM120 PTX NVFP4 Sparse-MQA attention",
          py::arg("like"), py::arg("max_rows") = 256, py::arg("max_heads_q") = 16,
          py::arg("max_splits") = 64);
    m.def("sparse_mqa_sm120_nvfp4_fwd", &sparse_mqa_sm120_nvfp4_fwd,
          "SM120 PTX NVFP4 Tensor-Core Sparse-MQA attention over 288B/tok [K|V] rows",
          py::arg("q"), py::arg("kv_rows"), py::arg("indices"),
          py::arg("topk_length") = c10::nullopt,
          py::arg("scale") = 0.0625,
          py::arg("out") = c10::nullopt,
          py::arg("num_splits") = 0,
          py::arg("pdl") = true);
    m.def("sparse_mqa_indexer_paged_sm120", &sparse_mqa_indexer_paged_sm120,
          "SM120/SM121 AOT FP8 Tensor-Core Paged Sparse-MQA Indexer (H in {4,8,16}, D=128, PAGE=64, 0 head-padding)",
          py::arg("q"), py::arg("weights"), py::arg("k_cache"),
          py::arg("block_table"), py::arg("context_lens"),
          py::arg("score_width") = 0,
          py::arg("num_heads") = 0,
          py::arg("group_rows") = 0,
          py::arg("row_to_req") = c10::nullopt,
          py::arg("out") = c10::nullopt,
          py::arg("clean_logits") = false,
          py::arg("pdl") = true);
    m.def("sparse_mqa_indexer_ragged_sm120", &sparse_mqa_indexer_ragged_sm120,
          "SM120/SM121 AOT FP8 Tensor-Core Ragged Sparse-MQA Indexer (H in {4,8,16}, D=128, 0 head-padding)",
          py::arg("q"), py::arg("weights"), py::arg("k"), py::arg("k_scales"),
          py::arg("starts"), py::arg("ends"),
          py::arg("num_heads") = 0,
          py::arg("out") = c10::nullopt,
          py::arg("clean_logits") = false,
          py::arg("pdl") = true);
    m.def("mxfp8_w8a16_prealloc", &mxfp8_w8a16_prealloc,
          "Preallocate persistent split-K workspace for SM120/SM121 AOT PDL MXFP8 W8A16 GEMV",
          py::arg("like"), py::arg("max_m") = 32, py::arg("max_n") = 16384,
          py::arg("max_splits") = 4);
    m.def("mxfp8_w8a16_gemv", &mxfp8_w8a16_gemv,
          "SM120/SM121 AOT CUDA PDL MXFP8 W8A16 GEMV (M=1..16, any K%128==0, canonical UE8M0 scales, optional fused clamped_relu2)",
          py::arg("x"), py::arg("weight"), py::arg("weight_scale_inv"),
          py::arg("out") = c10::nullopt,
          py::arg("bias") = c10::nullopt,
          py::arg("pdl") = true,
          py::arg("variant") = 0,
          py::arg("clamp_limit") = 0.0);
    m.def("mxfp4_moe_relu2_prealloc", &mxfp4_moe_relu2_prealloc,
          "Preallocate persistent workspace for SM120/SM121 AOT PDL MXFP4 Clamped-ReLU^2 MoE",
          py::arg("like"), py::arg("max_m") = 16, py::arg("hidden") = 768,
          py::arg("inter") = 4096, py::arg("top_k") = 10);
    m.def("mxfp4_moe_relu2_decode", &mxfp4_moe_relu2_decode,
          "SM120/SM121 AOT PDL MXFP4 non-gated clamped-ReLU^2 MoE over Marlin-repacked weights (M=1..128, W4A8 mxf8f6f4 + BF16 fallback, optional fused fc2_norm RMSNorm)",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("w1"), py::arg("w1_scale"), py::arg("w2"), py::arg("w2_scale"),
          py::arg("clamp_limit") = 16.0, py::arg("out") = c10::nullopt, py::arg("pdl") = true,
          py::arg("fc2_norm_weight") = c10::nullopt, py::arg("fc2_norm_eps") = 0.0,
          py::arg("variant") = 0);
    m.def("route_mistral5_sm120", &route_mistral5_sm120,
          "SM120/SM121 AOT CUDA PDL Mistral-5 / NemoChonk TopK-10 router (E=512, pre-wait bias prefetch, 0 SMEM)",
          py::arg("gating_output"), py::arg("bias"),
          py::arg("topk") = 10, py::arg("renormalize") = true,
          py::arg("bias_on_logits") = false, py::arg("routed_scale") = 1.0,
          py::arg("pdl") = true);
    m.def("block_fp8_moe_prealloc", &block_fp8_moe_prealloc,
          "Preallocate persistent workspace for SM120/SM121 AOT PDL Block-FP8 (128x128) SwiGLU MoE",
          py::arg("like"), py::arg("max_m") = 16, py::arg("hidden") = 2560,
          py::arg("inter") = 640, py::arg("top_k") = 10);
    m.def("block_fp8_moe_decode", &block_fp8_moe_decode,
          "SM120/SM121 AOT PDL Block-FP8 (128x128) SwiGLU MoE (M=1..16, H%128==0, I%128==0, E<=2048, top_k<=16)",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("w13"), py::arg("w13_scale"), py::arg("w2"), py::arg("w2_scale"),
          py::arg("routed_scaling_factor") = 1.0,
          py::arg("out") = c10::nullopt, py::arg("pdl") = true);
    m.def("mxfp4_moe_relu2_prefill", &mxfp4_moe_relu2_prefill,
          "SM120/SM121 AOT PDL MXFP4 non-gated clamped-ReLU^2 Prefill MoE over Marlin-repacked weights (M>=129, 0 persistent VRAM)",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("w1"), py::arg("w1_scale"), py::arg("w2"), py::arg("w2_scale"),
          py::arg("clamp_limit") = 16.0, py::arg("out") = c10::nullopt,
          py::arg("pdl") = true, py::arg("variant") = 0);
    m.def("gdp_sm120_prealloc", &gdp_sm120_prealloc,
          "Preallocate persistent L2 workspace for SM120/SM121 AOT PDL Fused GDP Decode/Verify",
          py::arg("like"), py::arg("max_tokens") = 128, py::arg("num_heads") = 24,
          py::arg("head_k_dim") = 128, py::arg("head_v_dim") = 64, py::arg("num_householder") = 3);
    m.def("gdp_decode_verify_sm120", &gdp_decode_verify_sm120,
          "SM120/SM121 AOT PDL Fused conv1d + L2-norm + gates + GDP decode/verify",
          py::arg("mixed_qkv"), py::arg("a"), py::arg("b"),
          py::arg("conv_weights"), py::arg("A_log"), py::arg("dt_bias"),
          py::arg("decay_upper") = c10::nullopt,
          py::arg("conv_states"), py::arg("ssm_states"), py::arg("cache_indices"),
          py::arg("window") = c10::nullopt, py::arg("window_rows") = c10::nullopt,
          py::arg("scratch") = c10::nullopt, py::arg("scratch_rows") = c10::nullopt,
          py::arg("num_householder") = 3, py::arg("steps") = 1, py::arg("pdl") = true);
    m.def("wide_residual_norm_sm120", &wide_residual_norm_sm120,
          "SM120/SM121 AOT PDL single-pass 3-stream wide_residual_norm (fast-pathed H=3072, generic H<=4096, H%16==0)",
          py::arg("streams"), py::arg("read1"), py::arg("norm1"), py::arg("eps1"),
          py::arg("update") = c10::nullopt, py::arg("extra") = c10::nullopt,
          py::arg("write_scale") = c10::nullopt, py::arg("retain") = c10::nullopt,
          py::arg("read2") = c10::nullopt, py::arg("norm2") = c10::nullopt,
          py::arg("eps2") = 0.0, py::arg("pdl") = true);
    m.def("clamped_relu2_sm120", &clamped_relu2_sm120,
          "SM120/SM121 AOT PDL vectorized BF16 clamped ReLU^2 (in-place or out-of-place, NaN-safe <=0 fast-path)",
          py::arg("x"), py::arg("limit"), py::arg("inplace") = false, py::arg("pdl") = true);
    m.def("gdp_prefill_sm120", &gdp_prefill_sm120,
          "SM120/SM121 AOT 2-Stage BF16 TC Chunk-16 WY-GDP Prefill (N=3, K=128, V=64, 0 spills, CUDA-Graph safe)",
          py::arg("query"), py::arg("key"), py::arg("value"),
          py::arg("alpha"), py::arg("beta"), py::arg("ssm_states"),
          py::arg("cache_indices"), py::arg("cu_seqlens"),
          py::arg("pdl") = true);
    m.def("rowwise_fp8_w8a16_gemv", &rowwise_fp8_w8a16_gemv,
          "SM120/SM121 AOT PDL Rowwise-FP8 W8A16 GEMV (batched FMA M=1..4 + exact-K=1536/3072 FP16-TC, BF16 & direct FP32 out)",
          py::arg("x"), py::arg("weight"), py::arg("scale"),
          py::arg("out") = c10::nullopt,
          py::arg("bias") = c10::nullopt,
          py::arg("pdl") = true,
          py::arg("variant") = 0);
    m.def("gdn_replayssm_verify_sm120", &gdn_replayssm_verify_sm120,
          "SM120/SM121 AOT CUDA PDL Fused GDN ReplaySSM Circular Target-Verify (K=V=128, L<=64, steps<=16, 0 spills)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("a"), py::arg("b"),
          py::arg("A_log"), py::arg("dt_bias"), py::arg("checkpoint_state"),
          py::arg("d_cache"), py::arg("k_cache"), py::arg("g_cache"),
          py::arg("rawv_cache") = c10::nullopt, py::arg("rawk_cache") = c10::nullopt,
          py::arg("beta_cache") = c10::nullopt, py::arg("out"),
          py::arg("query_start_loc"), py::arg("ssm_state_indices"), py::arg("replay_indices"),
          py::arg("write_pos"), py::arg("cache_base"), py::arg("is_flush"),
          py::arg("scale") = 0.08838834764831845, py::arg("max_spec_len") = 8,
          py::arg("use_qk_l2norm") = true, py::arg("null_block_id") = -1, py::arg("pdl") = true);
    m.def("gdn_recurrent_verify_sm120", &gdn_recurrent_verify_sm120,
          "SM120/SM121 AOT CUDA PDL Fused GDN Recurrent Target-Verify (in-register S[4][4], dense snapshots & lossless tuples, 0 spills)",
          py::arg("A_log"), py::arg("dt_bias"), py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("a"), py::arg("b"),
          py::arg("initial_state_source") = c10::nullopt,
          py::arg("initial_state_indices") = c10::nullopt,
          py::arg("cu_seqlens") = c10::nullopt,
          py::arg("intermediate_states_buffer") = c10::nullopt,
          py::arg("intermediate_state_indices") = c10::nullopt,
          py::arg("u_states_buffer") = c10::nullopt,
          py::arg("k_states_buffer") = c10::nullopt,
          py::arg("g_states_buffer") = c10::nullopt,
          py::arg("scale") = 0.08838834764831845,
          py::arg("softplus_beta") = 1.0, py::arg("softplus_threshold") = 20.0,
          py::arg("use_qk_l2norm") = true, py::arg("disable_state_update") = true,
          py::arg("round_beta_bf16") = false, py::arg("pdl") = true);
}
