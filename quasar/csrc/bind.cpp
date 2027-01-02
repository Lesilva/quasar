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
at::Tensor qf_moe_tc_decode_csf_fw4(const at::Tensor & x, const at::Tensor & topk_ids, const at::Tensor & topk_w,
                                    const at::Tensor & w13, const at::Tensor & w13_fw4_slots,
                                    const at::Tensor & w13_overflow_raw, const at::Tensor & g1_alpha,
                                    const at::Tensor & a1_gs, const at::Tensor & w2, const at::Tensor & w2_fw4_slots,
                                    const at::Tensor & w2_overflow_raw, const at::Tensor & g2_alpha,
                                    const at::Tensor & a2_gs, bool pdl,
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

at::Tensor gdp_prefill_fused_conv_sm120(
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
    const at::Tensor& cu_seqlens,
    const c10::optional<at::Tensor>& has_initial_state,
    bool pdl);

at::Tensor rowwise_fp8_w8a16_gemv(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& scale,
    const c10::optional<at::Tensor>& out,
    const c10::optional<at::Tensor>& bias,
    bool pdl,
    int64_t variant);

std::tuple<at::Tensor, at::Tensor> qf_quantize_rowwise_fp8_sm120(
    const at::Tensor& w);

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

bool qf_moe_nvfp4_transposed_prealloc(
    const at::Tensor& like,
    int64_t max_m,
    int64_t max_h,
    int64_t max_i,
    int64_t max_topk,
    int64_t max_e);

at::Tensor qf_moe_nvfp4_transposed(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w13,
    const at::Tensor& w13_sf,
    const at::Tensor& g1_alpha,
    const at::Tensor& a1_gscale,
    const at::Tensor& w2,
    const at::Tensor& w2_sf,
    const at::Tensor& g2_alpha,
    const at::Tensor& a2_gscale,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl);

bool qf_fused_router_topk_prealloc(
    const at::Tensor& like,
    int64_t max_m,
    int64_t max_experts,
    int64_t max_split_k);

std::tuple<at::Tensor, at::Tensor, at::Tensor> qf_fused_router_topk(
    const at::Tensor& x,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& correction_bias,
    int64_t top_k,
    int64_t score_func,
    bool renormalize,
    double routed_scaling_factor,
    bool pdl,
    int64_t cluster_size_override);

at::Tensor qf_bf12_csr_gemv(
    const at::Tensor& x,
    const at::Tensor& packed_dense,
    const at::Tensor& csr_row_ptr,
    const at::Tensor& csr_col_val,
    int64_t lut0,
    int64_t lut1,
    int64_t lut2,
    int64_t lut3,
    const c10::optional<at::Tensor>& out,
    bool out_fp32,
    bool pdl,
    int64_t variant);

std::tuple<at::Tensor, at::Tensor> qf_rmsnorm_to_mxfp8(
    const at::Tensor& x,
    const at::Tensor& weight,
    double eps,
    const c10::optional<at::Tensor>& residual,
    const c10::optional<at::Tensor>& xq_out,
    const c10::optional<at::Tensor>& xsf_out,
    const c10::optional<at::Tensor>& residual_out,
    bool pdl);

std::tuple<at::Tensor, at::Tensor> qf_gated_rmsnorm_to_mxfp8(
    const at::Tensor& x,
    const at::Tensor& z,
    const at::Tensor& weight,
    double eps,
    int64_t group_size,
    bool sigmoid_gate,
    const c10::optional<at::Tensor>& xq_out,
    const c10::optional<at::Tensor>& xsf_out,
    bool pdl);

at::Tensor mxfp8_gemm_preq(
    const at::Tensor& xq,
    const at::Tensor& xsf,
    const at::Tensor& weight,
    const at::Tensor& weight_scale_inv,
    const c10::optional<at::Tensor>& out,
    const c10::optional<at::Tensor>& bias,
    bool pdl,
    int64_t variant,
    double clamp_limit);

at::Tensor sparse_mqa_indexer_ragged_topk_sm120(
    const at::Tensor& q,
    const at::Tensor& weights,
    const at::Tensor& k,
    const at::Tensor& k_scales,
    const at::Tensor& starts,
    const at::Tensor& ends,
    int64_t topk,
    int64_t num_heads,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl);

at::Tensor sparse_mqa_indexer_paged_topk_sm120(
    const at::Tensor& q,
    const at::Tensor& weights,
    const at::Tensor& k_cache,
    const at::Tensor& block_table,
    const at::Tensor& context_lens,
    int64_t topk,
    int64_t num_heads,
    const c10::optional<at::Tensor>& row_to_req,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl);

bool qf_persistent_shortcut_moe_prealloc(
    const at::Tensor& like,
    int64_t max_m);

at::Tensor qf_persistent_shortcut_moe(
    const at::Tensor& x,
    const at::Tensor& gate_w,
    const c10::optional<at::Tensor>& correction_bias,
    const at::Tensor& fc1_latent_w,
    const c10::optional<at::Tensor>& fc1_latent_scale,
    const at::Tensor& w1,
    const at::Tensor& w1_scale,
    const at::Tensor& w2,
    const at::Tensor& w2_scale,
    const c10::optional<at::Tensor>& fc2_norm_w,
    const at::Tensor& fc2_latent_w,
    const c10::optional<at::Tensor>& fc2_latent_scale,
    const c10::optional<at::Tensor>& residual,
    const c10::optional<at::Tensor>& out,
    double clamp_limit,
    double fc2_norm_eps,
    bool renormalize,
    bool bias_on_logits,
    double routed_scale,
    bool pdl);

bool qf_persistent_hc_moe_prealloc(
    const at::Tensor& like,
    int64_t max_m,
    int64_t max_h,
    int64_t max_i,
    int64_t max_e,
    int64_t max_topk);

at::Tensor qf_persistent_hc_moe(
    const at::Tensor& x,
    const at::Tensor& gate_w,
    const c10::optional<at::Tensor>& correction_bias,
    const at::Tensor& w13,
    const at::Tensor& w13_sf,
    const at::Tensor& g1_alpha,
    const at::Tensor& a1_gscale,
    const at::Tensor& w2,
    const at::Tensor& w2_sf,
    const at::Tensor& g2_alpha,
    const at::Tensor& a2_gscale,
    const c10::optional<at::Tensor>& shared_out,
    const c10::optional<at::Tensor>& shared_gate_w,
    const c10::optional<at::Tensor>& out,
    int64_t top_k,
    int64_t score_func,
    bool renormalize,
    double routed_scaling_factor,
    bool pdl,
    int64_t shared_event_handle);

std::tuple<at::Tensor, at::Tensor, at::Tensor> qf_csf_encode_scales(
    const at::Tensor& scales_u8,
    int64_t group_size);

at::Tensor qf_csf_decode_scales(
    const at::Tensor& payload_u8,
    const at::Tensor& group_offsets_i32,
    int64_t num_rows,
    int64_t num_cols,
    int64_t group_size,
    const c10::optional<at::Tensor>& out,
    bool pdl);

at::Tensor qf_csf_decode_experts_subset(
    const at::Tensor& payload_u8,
    const at::Tensor& group_offsets_i32,
    const at::Tensor& expert_ids_i32,
    int64_t num_experts,
    int64_t expert_bytes,
    int64_t group_size,
    const c10::optional<at::Tensor>& out,
    bool pdl);

void qf_csf_scatter_topk_experts_pair(
    const at::Tensor& w13_payload_u8,
    const at::Tensor& w13_group_offsets_i32,
    int64_t w13_expert_bytes,
    const at::Tensor& w2_payload_u8,
    const at::Tensor& w2_group_offsets_i32,
    int64_t w2_expert_bytes,
    const at::Tensor& topk_ids_i32,
    int64_t num_experts,
    int64_t group_size,
    const at::Tensor& w13_out_u8,
    const at::Tensor& w2_out_u8,
    bool pdl);

void qf_csf_scatter_topk_experts(
    const at::Tensor& payload_u8,
    const at::Tensor& group_offsets_i32,
    const at::Tensor& topk_ids_i32,
    int64_t num_experts,
    int64_t expert_bytes,
    int64_t group_size,
    const at::Tensor& out_u8,
    bool pdl);

bool qf_mxfp8_prefill_prealloc(
    const at::Tensor& like,
    int64_t max_m,
    int64_t max_k);

std::tuple<at::Tensor, at::Tensor> qf_mxfp8_quantize_bf16_sm120(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& xq_out_opt,
    const c10::optional<at::Tensor>& xsf_out_opt,
    bool pdl);

at::Tensor qf_mxfp8_prefill_gemm_preq_sm120(
    const at::Tensor& a_fp8,
    const at::Tensor& a_sf,
    const at::Tensor& w_fp8,
    const at::Tensor& w_sf,
    const c10::optional<at::Tensor>& out_opt,
    const c10::optional<at::Tensor>& bias_opt,
    bool pdl,
    int64_t variant,
    double clamp_limit);

at::Tensor qf_mxfp8_prefill_gemm_sm120(
    const at::Tensor& x,
    const at::Tensor& w_fp8,
    const at::Tensor& w_sf,
    const c10::optional<at::Tensor>& out_opt,
    const c10::optional<at::Tensor>& bias_opt,
    bool pdl,
    int64_t variant,
    double clamp_limit);

at::Tensor qf_persistent_hc_moe_with_shared(
    const at::Tensor& x,
    const at::Tensor& gate_w,
    const c10::optional<at::Tensor>& correction_bias,
    const at::Tensor& w13,
    const at::Tensor& w13_sf,
    const at::Tensor& g1_alpha,
    const at::Tensor& a1_gscale,
    const at::Tensor& w2,
    const at::Tensor& w2_sf,
    const at::Tensor& g2_alpha,
    const at::Tensor& a2_gscale,
    const at::Tensor& shared_gate_up_w,
    const c10::optional<at::Tensor>& shared_gate_up_scale,
    const at::Tensor& shared_down_w,
    const c10::optional<at::Tensor>& shared_down_scale,
    const c10::optional<at::Tensor>& shared_gate_w,
    const c10::optional<at::Tensor>& out_opt,
    int64_t top_k,
    int64_t score_func,
    bool renormalize,
    double routed_scaling_factor,
    bool pdl);

at::Tensor qf_persistent_shortcut_moe_with_shared(
    const at::Tensor& x,
    const at::Tensor& gate_w,
    const c10::optional<at::Tensor>& correction_bias,
    const at::Tensor& fc1_latent_w,
    const c10::optional<at::Tensor>& fc1_latent_scale,
    const at::Tensor& w1,
    const at::Tensor& w1_scale,
    const at::Tensor& w2,
    const at::Tensor& w2_scale,
    const c10::optional<at::Tensor>& fc2_norm_w,
    const at::Tensor& fc2_latent_w,
    const c10::optional<at::Tensor>& fc2_latent_scale,
    const c10::optional<at::Tensor>& shared_x,
    const at::Tensor& shared_up_w,
    const c10::optional<at::Tensor>& shared_up_scale,
    const at::Tensor& shared_down_w,
    const c10::optional<at::Tensor>& shared_down_scale,
    const c10::optional<at::Tensor>& residual,
    const c10::optional<at::Tensor>& out_opt,
    double clamp_limit,
    double shared_clamp_limit,
    double fc2_norm_eps,
    bool renormalize,
    bool bias_on_logits,
    double routed_scale,
    bool pdl);

void qf_pack_sparse_mqa_nvfp4_kv_sm120(
    const at::Tensor& rows,
    const at::Tensor& loc,
    const at::Tensor& k,
    const at::Tensor& v,
    bool pdl);

std::tuple<at::Tensor, at::Tensor, at::Tensor> qf_csf_encode_nvfp4_16x4(
    const at::Tensor& scales_128x4_u8,
    int64_t num_experts,
    int64_t n_rows,
    int64_t k_sf_cols);

at::Tensor qf_csf_decode_nvfp4_16x4_to_128x4(
    const at::Tensor& payload_u8,
    const at::Tensor& group_offsets_i32,
    int64_t num_experts,
    int64_t n_rows,
    int64_t k_sf_cols,
    const c10::optional<at::Tensor>& out,
    bool pdl);

at::Tensor qf_persistent_hc_moe_csf(
    const at::Tensor& x,
    const at::Tensor& gate_w,
    const c10::optional<at::Tensor>& correction_bias,
    const at::Tensor& w13,
    const at::Tensor& w13_sf_payload,
    const at::Tensor& w13_sf_offsets,
    const at::Tensor& g1_alpha,
    const at::Tensor& a1_gscale,
    const at::Tensor& w2,
    const at::Tensor& w2_sf_payload,
    const at::Tensor& w2_sf_offsets,
    const at::Tensor& g2_alpha,
    const at::Tensor& a2_gscale,
    const c10::optional<at::Tensor>& shared_out,
    const c10::optional<at::Tensor>& shared_gate_w,
    const c10::optional<at::Tensor>& out_opt,
    int64_t top_k,
    int64_t score_func,
    bool renormalize,
    double routed_scaling_factor,
    bool pdl,
    int64_t shared_event_handle);

at::Tensor qf_persistent_hc_moe_with_shared_csf(
    const at::Tensor& x,
    const at::Tensor& gate_w,
    const c10::optional<at::Tensor>& correction_bias,
    const at::Tensor& w13,
    const at::Tensor& w13_sf_payload,
    const at::Tensor& w13_sf_offsets,
    const at::Tensor& g1_alpha,
    const at::Tensor& a1_gscale,
    const at::Tensor& w2,
    const at::Tensor& w2_sf_payload,
    const at::Tensor& w2_sf_offsets,
    const at::Tensor& g2_alpha,
    const at::Tensor& a2_gscale,
    const at::Tensor& shared_gate_up_w,
    const c10::optional<at::Tensor>& shared_gate_up_scale,
    const at::Tensor& shared_down_w,
    const c10::optional<at::Tensor>& shared_down_scale,
    const c10::optional<at::Tensor>& shared_gate_w,
    const c10::optional<at::Tensor>& out_opt,
    int64_t top_k,
    int64_t score_func,
    bool renormalize,
    double routed_scaling_factor,
    bool pdl);

at::Tensor mxfp4_moe_relu2_decode_csf(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w1,
    const at::Tensor& w1_sf_payload,
    const at::Tensor& w1_sf_offsets,
    const at::Tensor& w2,
    const at::Tensor& w2_sf_payload,
    const at::Tensor& w2_sf_offsets,
    double clamp_limit,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl,
    const c10::optional<at::Tensor>& fc2_norm_weight_opt,
    double fc2_norm_eps,
    int64_t variant);

at::Tensor mxfp4_moe_relu2_prefill_csf(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w1,
    const at::Tensor& w1_sf_payload,
    const at::Tensor& w1_sf_offsets,
    const at::Tensor& w2,
    const at::Tensor& w2_sf_payload,
    const at::Tensor& w2_sf_offsets,
    double clamp_limit,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl,
    int64_t variant);

std::tuple<at::Tensor, at::Tensor> qf_clamped_relu2_to_mxfp8_swizzled_sm120(
    const at::Tensor& x,
    double limit,
    bool pdl);

// v0.48.0 Track 2: BF16-Score Indexer + 8+8-Bit Radix Top-K + Fused Wide Residual Norm -> MXFP8
at::Tensor sparse_mqa_indexer_ragged_bf16_sm120(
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

at::Tensor sparse_mqa_bf16_radix_topk_slots_sm120(
    const at::Tensor& scores,
    const c10::optional<at::Tensor>& starts_opt,
    const at::Tensor& ends,
    const c10::optional<at::Tensor>& page_table_opt,
    const c10::optional<at::Tensor>& row_to_batch_opt,
    int64_t topk,
    int64_t page_size,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl);

at::Tensor sparse_mqa_indexer_ragged_bf16_topk_slots_sm120(
    const at::Tensor& q,
    const at::Tensor& weights,
    const at::Tensor& k,
    const at::Tensor& k_scales,
    const at::Tensor& starts,
    const at::Tensor& ends,
    const c10::optional<at::Tensor>& page_table_opt,
    const c10::optional<at::Tensor>& row_to_batch_opt,
    int64_t topk,
    int64_t num_heads,
    int64_t page_size,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl);

at::Tensor sparse_mqa_indexer_paged_splitk_bf16_topk_slots_sm120(
    const at::Tensor& q, const at::Tensor& weights, const at::Tensor& k_cache,
    const at::Tensor& block_table, const at::Tensor& context_lens,
    int64_t topk, int64_t num_heads, int64_t group_rows,
    const c10::optional<at::Tensor>& row_to_req, const c10::optional<at::Tensor>& out_opt,
    bool emit_slots, bool pdl);

std::tuple<at::Tensor, at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
qf_wide_residual_norm_mxfp8_swizzled_sm120(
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
    bool return_bf16,
    bool pdl);

std::tuple<at::Tensor, at::Tensor, c10::optional<at::Tensor>, c10::optional<at::Tensor>>
qf_wide_residual_norm_rowwise_fp8_sm120(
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
    bool return_bf16,
    bool pdl);

at::Tensor qsa_sm120_fp8_verify_fwd(
    const at::Tensor& q,
    const at::Tensor& k_buffer,
    const at::Tensor& v_buffer,
    const c10::optional<at::Tensor>& k_scale,
    const c10::optional<at::Tensor>& v_scale,
    const at::Tensor& req_to_token,
    const at::Tensor& row_requests,
    const at::Tensor& topk_indices,
    const at::Tensor& seq_lens,
    double scale,
    const c10::optional<at::Tensor>& output_gate,
    int64_t num_splits_override,
    bool is_block_indices,
    bool pdl);

at::Tensor qsa_sm120_fp8_union_prefill_fwd(
    const at::Tensor& q, const at::Tensor& k_buffer, const at::Tensor& v_buffer,
    const c10::optional<at::Tensor>& k_scale, const c10::optional<at::Tensor>& v_scale,
    const at::Tensor& topk_indices, const at::Tensor& cu_seqlens_q, const at::Tensor& kv_lens,
    const at::Tensor& req_to_token, const c10::optional<at::Tensor>& req_indices,
    double scale, const c10::optional<at::Tensor>& output_gate,
    int64_t max_kv_len, int64_t n_tiles_hint, int64_t nsplit_override, bool pdl);

at::Tensor sparse_mqa_sm120_fp8_fwd(
    const at::Tensor& q,
    const at::Tensor& kv_rows,
    const at::Tensor& indices,
    const c10::optional<at::Tensor>& topk_length,
    double scale,
    const c10::optional<at::Tensor>& out_opt,
    int64_t num_splits_override,
    bool pdl);

void qf_pack_sparse_mqa_fp8_kv_sm120(
    const at::Tensor& rows,
    const at::Tensor& loc,
    const at::Tensor& k,
    const at::Tensor& v,
    bool pdl);

void qf_pack_sparse_mqa_kv_and_index_sm120(
    const at::Tensor& rows,
    const at::Tensor& loc,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& index_buf,
    const at::Tensor& index_k,
    const at::Tensor& norm_weight,
    const c10::optional<at::Tensor>& norm_bias,
    double norm_eps,
    bool pdl);

// v0.48.0 Track 3 & Track 4: Persistent HC Boundary Fusion, CSF-FW4, & Lossless Screened Verify lm_head
at::Tensor qf_persistent_hc_moe_csf_fw4(
    const at::Tensor& x,
    const at::Tensor& gate_w,
    const c10::optional<at::Tensor>& correction_bias,
    const at::Tensor& w13,
    const at::Tensor& w13_fw4_slots,
    const at::Tensor& w13_overflow_raw,
    const at::Tensor& g1_alpha,
    const at::Tensor& a1_gscale,
    const at::Tensor& w2,
    const at::Tensor& w2_fw4_slots,
    const at::Tensor& w2_overflow_raw,
    const at::Tensor& g2_alpha,
    const at::Tensor& a2_gscale,
    const c10::optional<at::Tensor>& shared_out,
    const c10::optional<at::Tensor>& shared_gate_w,
    const c10::optional<at::Tensor>& out_opt,
    int64_t top_k,
    int64_t score_func,
    bool renormalize,
    double routed_scaling_factor,
    bool pdl,
    int64_t shared_event_handle);

at::Tensor qf_persistent_hc_moe_with_shared_csf_fw4(
    const at::Tensor& x,
    const at::Tensor& gate_w,
    const c10::optional<at::Tensor>& correction_bias,
    const at::Tensor& w13,
    const at::Tensor& w13_fw4_slots,
    const at::Tensor& w13_overflow_raw,
    const at::Tensor& g1_alpha,
    const at::Tensor& a1_gscale,
    const at::Tensor& w2,
    const at::Tensor& w2_fw4_slots,
    const at::Tensor& w2_overflow_raw,
    const at::Tensor& g2_alpha,
    const at::Tensor& a2_gscale,
    const at::Tensor& shared_gate_up_w,
    const c10::optional<at::Tensor>& shared_gate_up_scale,
    const at::Tensor& shared_down_w,
    const c10::optional<at::Tensor>& shared_down_scale,
    const c10::optional<at::Tensor>& shared_gate_w,
    const c10::optional<at::Tensor>& out_opt,
    int64_t top_k,
    int64_t score_func,
    bool renormalize,
    double routed_scaling_factor,
    bool pdl);

at::Tensor qf_persistent_hc_moe_with_shared_boundary(
    const at::Tensor& hc_x,
    const c10::optional<at::Tensor>& hc_y,
    const c10::optional<at::Tensor>& hc_gate_in,
    const c10::optional<at::Tensor>& hc_x_out,
    const at::Tensor& hc_norm_w,
    const at::Tensor& hc_down_fp8,
    const at::Tensor& hc_s_down,
    const at::Tensor& hc_up_fp8,
    const at::Tensor& hc_s_up,
    const c10::optional<at::Tensor>& hc_inject_bf16,
    const c10::optional<at::Tensor>& hc_gate_out,
    double hc_eps,
    const at::Tensor& gate_w,
    const c10::optional<at::Tensor>& correction_bias,
    const at::Tensor& w13,
    const at::Tensor& w13_sf,
    const at::Tensor& g1_alpha,
    const at::Tensor& a1_gscale,
    const at::Tensor& w2,
    const at::Tensor& w2_sf,
    const at::Tensor& g2_alpha,
    const at::Tensor& a2_gscale,
    const at::Tensor& shared_gate_up_w,
    const c10::optional<at::Tensor>& shared_gate_up_scale,
    const at::Tensor& shared_down_w,
    const c10::optional<at::Tensor>& shared_down_scale,
    const c10::optional<at::Tensor>& shared_gate_w,
    const c10::optional<at::Tensor>& out_opt,
    int64_t top_k,
    int64_t score_func,
    bool renormalize,
    double routed_scaling_factor,
    bool pdl);

at::Tensor qf_persistent_hc_moe_with_shared_boundary_csf(
    const at::Tensor& hc_x,
    const c10::optional<at::Tensor>& hc_y,
    const c10::optional<at::Tensor>& hc_gate_in,
    const c10::optional<at::Tensor>& hc_x_out,
    const at::Tensor& hc_norm_w,
    const at::Tensor& hc_down_fp8,
    const at::Tensor& hc_s_down,
    const at::Tensor& hc_up_fp8,
    const at::Tensor& hc_s_up,
    const c10::optional<at::Tensor>& hc_inject_bf16,
    const c10::optional<at::Tensor>& hc_gate_out,
    double hc_eps,
    const at::Tensor& gate_w,
    const c10::optional<at::Tensor>& correction_bias,
    const at::Tensor& w13,
    const at::Tensor& w13_sf_payload,
    const at::Tensor& w13_sf_offsets,
    const at::Tensor& g1_alpha,
    const at::Tensor& a1_gscale,
    const at::Tensor& w2,
    const at::Tensor& w2_sf_payload,
    const at::Tensor& w2_sf_offsets,
    const at::Tensor& g2_alpha,
    const at::Tensor& a2_gscale,
    const at::Tensor& shared_gate_up_w,
    const c10::optional<at::Tensor>& shared_gate_up_scale,
    const at::Tensor& shared_down_w,
    const c10::optional<at::Tensor>& shared_down_scale,
    const c10::optional<at::Tensor>& shared_gate_w,
    const c10::optional<at::Tensor>& out_opt,
    int64_t top_k,
    int64_t score_func,
    bool renormalize,
    double routed_scaling_factor,
    bool pdl);

at::Tensor qf_persistent_hc_moe_with_shared_boundary_csf_fw4(
    const at::Tensor& hc_x,
    const c10::optional<at::Tensor>& hc_y,
    const c10::optional<at::Tensor>& hc_gate_in,
    const c10::optional<at::Tensor>& hc_x_out,
    const at::Tensor& hc_norm_w,
    const at::Tensor& hc_down_fp8,
    const at::Tensor& hc_s_down,
    const at::Tensor& hc_up_fp8,
    const at::Tensor& hc_s_up,
    const c10::optional<at::Tensor>& hc_inject_bf16,
    const c10::optional<at::Tensor>& hc_gate_out,
    double hc_eps,
    const at::Tensor& gate_w,
    const c10::optional<at::Tensor>& correction_bias,
    const at::Tensor& w13,
    const at::Tensor& w13_fw4_slots,
    const at::Tensor& w13_overflow_raw,
    const at::Tensor& g1_alpha,
    const at::Tensor& a1_gscale,
    const at::Tensor& w2,
    const at::Tensor& w2_fw4_slots,
    const at::Tensor& w2_overflow_raw,
    const at::Tensor& g2_alpha,
    const at::Tensor& a2_gscale,
    const at::Tensor& shared_gate_up_w,
    const c10::optional<at::Tensor>& shared_gate_up_scale,
    const at::Tensor& shared_down_w,
    const c10::optional<at::Tensor>& shared_down_scale,
    const c10::optional<at::Tensor>& shared_gate_w,
    const c10::optional<at::Tensor>& out_opt,
    int64_t top_k,
    int64_t score_func,
    bool renormalize,
    double routed_scaling_factor,
    bool pdl);

bool qf_screened_lm_head_prealloc(
    const at::Tensor& like,
    int64_t max_m);

std::tuple<at::Tensor, at::Tensor, at::Tensor> qf_screened_lm_head_pack(
    const at::Tensor& w_exact,
    const c10::optional<at::Tensor>& w_scale_opt);

std::tuple<at::Tensor, at::Tensor, at::Tensor> qf_screened_lm_head_greedy(
    const at::Tensor& x,
    const at::Tensor& w_exact,
    const c10::optional<at::Tensor>& w_scale_opt,
    const at::Tensor& w_q4,
    const at::Tensor& w_q4_scale,
    const at::Tensor& row_err,
    bool pdl);

at::Tensor qf_screened_lm_head_logits(
    const at::Tensor& x,
    const at::Tensor& w_exact,
    const c10::optional<at::Tensor>& w_scale_opt,
    const at::Tensor& w_q4,
    const at::Tensor& w_q4_scale,
    const at::Tensor& row_err,
    const c10::optional<at::Tensor>& out_opt,
    bool out_fp32,
    bool pdl);

std::tuple<at::Tensor, at::Tensor> qf_csf_decode_scales_pair(
    const at::Tensor& w1_payload_u8,
    const at::Tensor& w1_group_offsets_i32,
    int64_t w1_total_elems,
    const at::Tensor& w2_payload_u8,
    const at::Tensor& w2_group_offsets_i32,
    int64_t w2_total_elems,
    int64_t group_size,
    const c10::optional<at::Tensor>& w1_out,
    const c10::optional<at::Tensor>& w2_out,
    bool pdl);

std::tuple<at::Tensor, at::Tensor, at::Tensor> qf_csf_fw4_encode_scales(
    const at::Tensor& scales_u8);

at::Tensor qf_csf_fw4_decode_scales(
    const at::Tensor& fw4_slots,
    const at::Tensor& overflow_raw,
    int64_t num_rows,
    int64_t num_cols,
    const c10::optional<at::Tensor>& out,
    bool pdl);

std::tuple<at::Tensor, at::Tensor, at::Tensor> qf_csf_fw4_encode_nvfp4_16x4(
    const at::Tensor& scales_128x4_u8,
    int64_t num_experts,
    int64_t n_rows,
    int64_t k_sf_cols);

at::Tensor qf_csf_fw4_decode_nvfp4_16x4_to_128x4(
    const at::Tensor& fw4_slots,
    const at::Tensor& overflow_raw,
    int64_t num_experts,
    int64_t n_rows,
    int64_t k_sf_cols,
    const c10::optional<at::Tensor>& out,
    bool pdl);

void qf_csf_fw4_scatter_topk_experts_pair(
    const at::Tensor& w13_slots,
    const at::Tensor& w13_overflow,
    int64_t w13_expert_bytes,
    const at::Tensor& w2_slots,
    const at::Tensor& w2_overflow,
    int64_t w2_expert_bytes,
    const at::Tensor& topk_ids_i32,
    int64_t num_experts,
    const at::Tensor& w13_out_u8,
    const at::Tensor& w2_out_u8,
    bool pdl);

void qf_csf_fw4_scatter_topk_nvfp4_16x4_pair(
    const at::Tensor& w13_slots,
    const at::Tensor& w13_overflow,
    int64_t w13_n_rows,
    int64_t w13_k_sf_cols,
    const at::Tensor& w2_slots,
    const at::Tensor& w2_overflow,
    int64_t w2_n_rows,
    int64_t w2_k_sf_cols,
    const at::Tensor& topk_ids_i32,
    int64_t num_experts,
    const at::Tensor& w13_out_u8,
    const at::Tensor& w2_out_u8,
    bool pdl);

at::Tensor qf_ple_alloc_hugepage_pinned(
    const std::vector<int64_t>& shape,
    at::ScalarType dtype);
int64_t qf_ple_pread_parallel(
    const std::string& path,
    const at::Tensor& dst,
    int64_t num_threads);
int64_t qf_ple_pwrite_parallel(
    const std::string& path,
    const at::Tensor& src,
    int64_t num_threads);

at::Tensor qf_alloc_pinned_u8(int64_t nbytes);
int64_t qf_pread_ranges_parallel(
    const std::string& path,
    const at::Tensor& dst_u8,
    const std::vector<int64_t>& file_offsets,
    const std::vector<int64_t>& dst_offsets,
    const std::vector<int64_t>& lengths,
    int64_t num_threads);

bool qf_moe_mxfp4_c2_sparse_prealloc(
    const at::Tensor& like,
    int64_t max_m);

std::tuple<at::Tensor, at::Tensor> qf_repack_marlin_w2_to_kmajor(
    const at::Tensor& w2_marlin,
    const at::Tensor& w2_scale_marlin,
    bool in_place);

at::Tensor qf_moe_mxfp4_c2_sparse_down(
    const at::Tensor& act_bf16,
    const at::Tensor& w2_km,
    const at::Tensor& w2_sf_km,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const c10::optional<at::Tensor>& out_bf16,
    bool pdl,
    const c10::optional<at::Tensor>& expert_offsets,
    const c10::optional<at::Tensor>& sorted_route_ids);

at::Tensor qf_moe_mxfp4_c2_sparse_fused(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& w1_scale,
    const at::Tensor& w2_km,
    const at::Tensor& w2_sf_km,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    double clamp_limit,
    const c10::optional<at::Tensor>& out_bf16,
    bool pdl,
    const c10::optional<at::Tensor>& fc2_norm_weight,
    double fc2_norm_eps);

at::Tensor qf_moe_mxfp4_c2_unionk_down_tc(
    const at::Tensor& act_bf16,
    const at::Tensor& w2_km,
    const at::Tensor& w2_sf_km,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const c10::optional<at::Tensor>& out_bf16,
    bool pdl,
    const c10::optional<at::Tensor>& expert_offsets,
    const c10::optional<at::Tensor>& sorted_route_ids);

at::Tensor qf_moe_mxfp4_c2_unionk_down_marlin_tc(
    const at::Tensor& act_bf16,
    const at::Tensor& w2_marlin,
    const at::Tensor& w2_scale_marlin,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const c10::optional<at::Tensor>& out_bf16,
    bool pdl,
    const c10::optional<at::Tensor>& expert_offsets,
    const c10::optional<at::Tensor>& sorted_route_ids);

at::Tensor qf_moe_mxfp4_c2_unionk_fused_marlin(
    const at::Tensor& x,
    const at::Tensor& w1,
    const at::Tensor& w1_scale,
    const at::Tensor& w2_marlin,
    const at::Tensor& w2_scale_marlin,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    double clamp_limit,
    const c10::optional<at::Tensor>& out_bf16,
    bool pdl,
    const c10::optional<at::Tensor>& fc2_norm_weight,
    double fc2_norm_eps);

at::Tensor qf_moe_mxfp4_prefill_w4a8_sparse(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w1,
    const at::Tensor& w1_scale,
    const at::Tensor& w2,
    const at::Tensor& w2_scale,
    double clamp_limit,
    const c10::optional<at::Tensor>& out_opt,
    bool pdl,
    int64_t variant,
    bool use_sparse_mask);

int64_t qf_pread_engram_direct_into_pinned(
    int fd,
    const at::Tensor& row_indices,
    int64_t row_bytes,
    int64_t base_offset,
    const at::Tensor& out_u8,
    bool use_direct,
    int64_t num_threads,
    int64_t merge_gap_bytes);

at::Tensor qf_moe_trellis2b_decode_sm120(
    const at::Tensor& x_bf16,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& w_packed_u8,
    const at::Tensor& codebook_fp16x2,
    const at::Tensor& group_scales_bf16,
    int64_t H,
    int64_t N,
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
    m.def("qf_moe_tc_decode_csf_fw4", &qf_moe_tc_decode_csf_fw4,
          "SM120 TC NVFP4 W4A4 MoE (1..128 tokens) with zero-SMEM inline 16x4 CSF-FW4 scale decompression (0-ULP exact, 0 B decode scratch)",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_w"),
          py::arg("w13"), py::arg("w13_fw4_slots"), py::arg("w13_overflow_raw"),
          py::arg("g1_alpha"), py::arg("a1_gs"),
          py::arg("w2"), py::arg("w2_fw4_slots"), py::arg("w2_overflow_raw"),
          py::arg("g2_alpha"), py::arg("a2_gs"),
          py::arg("pdl") = true,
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
    m.def("gdp_prefill_fused_conv_sm120", &gdp_prefill_fused_conv_sm120,
          "SM120/SM121 AOT Zero-Extra-SMEM Fused W=4 Causal Short-Conv + SiLU + Gates + 2-Stage WY-GDP Prefill (N=3, K=128, V=64)",
          py::arg("mixed_qkv"), py::arg("a"), py::arg("b"),
          py::arg("conv_weights"), py::arg("A_log"), py::arg("dt_bias"),
          py::arg("decay_upper") = c10::nullopt,
          py::arg("conv_states"), py::arg("ssm_states"),
          py::arg("cache_indices"), py::arg("cu_seqlens"),
          py::arg("has_initial_state") = c10::nullopt,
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
    m.def("qf_moe_nvfp4_transposed_prealloc", &qf_moe_nvfp4_transposed_prealloc,
          "Preallocate persistent workspace for SM120 transposed m16n8k64 NVFP4 decode MoE",
          py::arg("like"), py::arg("max_m") = 32, py::arg("max_h") = 2560,
          py::arg("max_i") = 640, py::arg("max_topk") = 10, py::arg("max_e") = 512);
    m.def("qf_moe_nvfp4_transposed", &qf_moe_nvfp4_transposed,
          "SM120 transposed m16n8k64 NVFP4 direct decode MoE (A=weight[16,64], B=act[8,64], 4-kernel PDL, BF16x2 scatter-add)",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("w13"), py::arg("w13_sf"), py::arg("g1_alpha"), py::arg("a1_gscale"),
          py::arg("w2"), py::arg("w2_sf"), py::arg("g2_alpha"), py::arg("a2_gscale"),
          py::arg("out") = c10::nullopt, py::arg("pdl") = true);
    m.def("qf_fused_router_topk_prealloc", &qf_fused_router_topk_prealloc,
          "Preallocate persistent workspace for SM120 single-launch PDL+DSMEM fused Router GEMV + Top-K",
          py::arg("like"), py::arg("max_m") = 32, py::arg("max_experts") = 512,
          py::arg("max_split_k") = 4);
    m.def("qf_fused_router_topk", &qf_fused_router_topk,
          "SM120 single-launch PDL+DSMEM cluster fused BF16 Router GEMV + Top-K (M<=32, E<=512, K<=16)",
          py::arg("x"), py::arg("weight"),
          py::arg("correction_bias") = c10::nullopt,
          py::arg("top_k") = 8, py::arg("score_func") = 0,
          py::arg("renormalize") = true, py::arg("routed_scaling_factor") = 1.0,
          py::arg("pdl") = true, py::arg("cluster_size_override") = 0);
    m.def("qf_bf12_csr_gemv", &qf_bf12_csr_gemv,
          "SM120/SM121 AOT CUDA bit-exact lossless BF12 + CSR Tensor-Core GEMV (M=1..64, 256-bit evict_first, PDL)",
          py::arg("x"), py::arg("packed_dense"), py::arg("csr_row_ptr"), py::arg("csr_col_val"),
          py::arg("lut0"), py::arg("lut1"), py::arg("lut2"), py::arg("lut3"),
          py::arg("out") = c10::nullopt, py::arg("out_fp32") = true,
          py::arg("pdl") = true, py::arg("variant") = 0);
    m.def("qf_rmsnorm_to_mxfp8", &qf_rmsnorm_to_mxfp8,
          "SM120/SM121 Zero-BF16-intermediate fused RMSNorm (+ optional residual) -> MXFP8 (xq, xsf)",
          py::arg("x"), py::arg("weight"), py::arg("eps") = 1e-6,
          py::arg("residual") = c10::nullopt,
          py::arg("xq_out") = c10::nullopt, py::arg("xsf_out") = c10::nullopt,
          py::arg("residual_out") = c10::nullopt, py::arg("pdl") = true);
    m.def("qf_gated_rmsnorm_to_mxfp8", &qf_gated_rmsnorm_to_mxfp8,
          "SM120/SM121 Zero-BF16-intermediate fused Gated RMSNorm (SiLU/Sigmoid, full or G in {64,128,256}) -> MXFP8 (xq, xsf)",
          py::arg("x"), py::arg("z"), py::arg("weight"), py::arg("eps") = 1e-6,
          py::arg("group_size") = 0, py::arg("sigmoid_gate") = false,
          py::arg("xq_out") = c10::nullopt, py::arg("xsf_out") = c10::nullopt,
          py::arg("pdl") = true);
    m.def("mxfp8_gemm_preq", &mxfp8_gemm_preq,
          "SM120/SM121 pre-quantized hardware mxf8f6f4 TC GEMM consuming (xq, xsf) directly",
          py::arg("xq"), py::arg("xsf"), py::arg("weight"), py::arg("weight_scale_inv"),
          py::arg("out") = c10::nullopt, py::arg("bias") = c10::nullopt,
          py::arg("pdl") = true, py::arg("variant") = 0, py::arg("clamp_limit") = 0.0);
    m.def("sparse_mqa_indexer_ragged_topk_sm120", &sparse_mqa_indexer_ragged_topk_sm120,
          "SM120/SM121 AOT FP8 TC Ragged Sparse-MQA Indexer with fused in-SMEM 10+10+6+6 exact Radix-TopK (zero dense HBM logits)",
          py::arg("q"), py::arg("weights"), py::arg("k"), py::arg("k_scales"),
          py::arg("starts"), py::arg("ends"),
          py::arg("topk") = 2048, py::arg("num_heads") = 0,
          py::arg("out") = c10::nullopt, py::arg("pdl") = true);
    m.def("sparse_mqa_indexer_paged_topk_sm120", &sparse_mqa_indexer_paged_topk_sm120,
          "SM120/SM121 AOT FP8 TC Paged Sparse-MQA Indexer with fused in-SMEM 10+10+6+6 exact Radix-TopK (zero dense HBM logits)",
          py::arg("q"), py::arg("weights"), py::arg("k_cache"),
          py::arg("block_table"), py::arg("context_lens"),
          py::arg("topk") = 2048, py::arg("num_heads") = 0,
          py::arg("row_to_req") = c10::nullopt,
          py::arg("out") = c10::nullopt, py::arg("pdl") = true);
    m.def("qf_persistent_shortcut_moe_prealloc", &qf_persistent_shortcut_moe_prealloc,
          "Preallocate isolated sync header and L2-pinned workspace for GB202 persistent Shortcut MoE",
          py::arg("like"), py::arg("max_m") = 16);
    m.def("qf_persistent_shortcut_moe", &qf_persistent_shortcut_moe,
          "GB202 3-CTA/SM persistent single-launch Shortcut MoE megakernel (NemoChonk-Nano, M=1..16, BF16/MXFP8 latent, Marlin MXFP4)",
          py::arg("x"), py::arg("gate_w"),
          py::arg("correction_bias") = c10::nullopt,
          py::arg("fc1_latent_w"), py::arg("fc1_latent_scale") = c10::nullopt,
          py::arg("w1"), py::arg("w1_scale"), py::arg("w2"), py::arg("w2_scale"),
          py::arg("fc2_norm_w") = c10::nullopt,
          py::arg("fc2_latent_w"), py::arg("fc2_latent_scale") = c10::nullopt,
          py::arg("residual") = c10::nullopt, py::arg("out") = c10::nullopt,
          py::arg("clamp_limit") = 16.0, py::arg("fc2_norm_eps") = 1e-6,
          py::arg("renormalize") = true, py::arg("bias_on_logits") = false,
          py::arg("routed_scale") = 1.0, py::arg("pdl") = true);
    m.def("qf_persistent_hc_moe_prealloc", &qf_persistent_hc_moe_prealloc,
          "Preallocate isolated sync header and L2-pinned workspace for GB202 persistent HC NVFP4 MoE",
          py::arg("like"), py::arg("max_m") = 16, py::arg("max_h") = 2560,
          py::arg("max_i") = 640, py::arg("max_e") = 512, py::arg("max_topk") = 10);
    m.def("qf_persistent_hc_moe", &qf_persistent_hc_moe,
          "GB202 3-CTA/SM persistent single-launch Post-Attn NVFP4 MoE megakernel (Qwen4-35B & Agent-Venus-125B, M=1..16)",
          py::arg("x"), py::arg("gate_w"),
          py::arg("correction_bias") = c10::nullopt,
          py::arg("w13"), py::arg("w13_sf"), py::arg("g1_alpha"), py::arg("a1_gscale"),
          py::arg("w2"), py::arg("w2_sf"), py::arg("g2_alpha"), py::arg("a2_gscale"),
          py::arg("shared_out") = c10::nullopt, py::arg("shared_gate_w") = c10::nullopt,
          py::arg("out") = c10::nullopt,
          py::arg("top_k") = 8, py::arg("score_func") = 0,
          py::arg("renormalize") = true, py::arg("routed_scaling_factor") = 1.0,
          py::arg("pdl") = true, py::arg("shared_event") = 0);
    m.def("qf_csf_encode_scales", &qf_csf_encode_scales,
          "SM120/SM121 AOT GPU parallel 0-ULP lossless CSF expert scale encoder (csf_32x2_v1, group_size in {32, 64})",
          py::arg("scales_u8"), py::arg("group_size") = 64);
    m.def("qf_csf_decode_scales", &qf_csf_decode_scales,
          "SM120/SM121 AOT GPU 0-ULP bit-exact CSF full scale decoder (zero-SMEM, CUDA-Graph safe, PDL)",
          py::arg("payload_u8"), py::arg("group_offsets_i32"),
          py::arg("num_rows"), py::arg("num_cols"),
          py::arg("group_size") = 64,
          py::arg("out") = c10::nullopt,
          py::arg("pdl") = true);
    m.def("qf_csf_decode_experts_subset", &qf_csf_decode_experts_subset,
          "SM120/SM121 AOT GPU 0-ULP bit-exact CSF active-expert subset decoder into L2-resident scratch (CUDA-Graph safe, PDL)",
          py::arg("payload_u8"), py::arg("group_offsets_i32"),
          py::arg("expert_ids_i32"), py::arg("num_experts"),
          py::arg("expert_bytes"), py::arg("group_size") = 64,
          py::arg("out") = c10::nullopt,
          py::arg("pdl") = true);
    m.def("qf_csf_scatter_topk_experts_pair", &qf_csf_scatter_topk_experts_pair,
          "SM120 0-ULP CSF direct GPU scatter-decode of (w13, w2) scales for topk_ids[M, K] into shared [E, ...] scratch",
          py::arg("w13_payload_u8"), py::arg("w13_group_offsets_i32"), py::arg("w13_expert_bytes"),
          py::arg("w2_payload_u8"), py::arg("w2_group_offsets_i32"), py::arg("w2_expert_bytes"),
          py::arg("topk_ids_i32"), py::arg("num_experts"), py::arg("group_size"),
          py::arg("w13_out_u8"), py::arg("w2_out_u8"), py::arg("pdl") = true);
    m.def("qf_csf_scatter_topk_experts", &qf_csf_scatter_topk_experts,
          "SM120 0-ULP CSF direct GPU scatter-decode of a single scale tensor for topk_ids[M, K] into [E, ...] scratch",
          py::arg("payload_u8"), py::arg("group_offsets_i32"), py::arg("topk_ids_i32"),
          py::arg("num_experts"), py::arg("expert_bytes"), py::arg("group_size"),
          py::arg("out_u8"), py::arg("pdl") = true);
    m.def("qf_mxfp8_prefill_prealloc", &qf_mxfp8_prefill_prealloc,
          "Preallocate SM120 MXFP8 prefill Stream-K & quant scratch",
          py::arg("like"), py::arg("max_m") = 8192, py::arg("max_k") = 9216);
    m.def("qf_mxfp8_quantize_bf16_sm120", &qf_mxfp8_quantize_bf16_sm120,
          "SM120 vectorized BF16 -> canonical MXFP8 (E4M3 + UE8M0 block-32)",
          py::arg("x"), py::arg("xq_out") = c10::nullopt,
          py::arg("xsf_out") = c10::nullopt, py::arg("pdl") = true);
    m.def("qf_mxfp8_prefill_gemm_preq_sm120", &qf_mxfp8_prefill_gemm_preq_sm120,
          "SM120 mxf8f6f4 128x256/128x128 Hybrid DP+Stream-K prefill GEMM (pre-quantized input)",
          py::arg("a_fp8"), py::arg("a_sf"), py::arg("w_fp8"), py::arg("w_sf"),
          py::arg("out") = c10::nullopt, py::arg("bias") = c10::nullopt,
          py::arg("pdl") = true, py::arg("variant") = 0, py::arg("clamp_limit") = 0.0);
    m.def("qf_mxfp8_prefill_gemm_sm120", &qf_mxfp8_prefill_gemm_sm120,
          "SM120 mxf8f6f4 128x256/128x128 Hybrid DP+Stream-K prefill GEMM (BF16 input)",
          py::arg("x"), py::arg("w_fp8"), py::arg("w_sf"),
          py::arg("out") = c10::nullopt, py::arg("bias") = c10::nullopt,
          py::arg("pdl") = true, py::arg("variant") = 0, py::arg("clamp_limit") = 0.0);
    m.def("qf_persistent_hc_moe_with_shared", &qf_persistent_hc_moe_with_shared,
          "SM120/SM121 persistent decode megakernel for high-cardinality NVFP4 MoE + fused BF16/FP8 gated shared expert",
          py::arg("x"), py::arg("gate_w"),
          py::arg("correction_bias") = c10::nullopt,
          py::arg("w13"), py::arg("w13_sf"), py::arg("g1_alpha"), py::arg("a1_gscale"),
          py::arg("w2"), py::arg("w2_sf"), py::arg("g2_alpha"), py::arg("a2_gscale"),
          py::arg("shared_gate_up_w"), py::arg("shared_gate_up_scale") = c10::nullopt,
          py::arg("shared_down_w"), py::arg("shared_down_scale") = c10::nullopt,
          py::arg("shared_gate_w") = c10::nullopt,
          py::arg("out_opt") = c10::nullopt,
          py::arg("top_k") = 8, py::arg("score_func") = 0,
          py::arg("renormalize") = true, py::arg("routed_scaling_factor") = 1.0,
          py::arg("pdl") = true);
    m.def("qf_persistent_shortcut_moe_with_shared", &qf_persistent_shortcut_moe_with_shared,
          "SM120/SM121 persistent decode megakernel for NemoChonk-Nano Shortcut MoE + fused BF16/MXFP8 shared expert",
          py::arg("x"), py::arg("gate_w"),
          py::arg("correction_bias") = c10::nullopt,
          py::arg("fc1_latent_w"), py::arg("fc1_latent_scale") = c10::nullopt,
          py::arg("w1"), py::arg("w1_scale"), py::arg("w2"), py::arg("w2_scale"),
          py::arg("fc2_norm_w") = c10::nullopt,
          py::arg("fc2_latent_w"), py::arg("fc2_latent_scale") = c10::nullopt,
          py::arg("shared_x") = c10::nullopt,
          py::arg("shared_up_w"), py::arg("shared_up_scale") = c10::nullopt,
          py::arg("shared_down_w"), py::arg("shared_down_scale") = c10::nullopt,
          py::arg("residual") = c10::nullopt, py::arg("out_opt") = c10::nullopt,
          py::arg("clamp_limit") = 16.0, py::arg("shared_clamp_limit") = 16.0,
          py::arg("fc2_norm_eps") = 1e-6, py::arg("renormalize") = true,
          py::arg("bias_on_logits") = false, py::arg("routed_scale") = 1.0,
          py::arg("pdl") = true);
    m.def("qf_pack_sparse_mqa_nvfp4_kv_sm120", &qf_pack_sparse_mqa_nvfp4_kv_sm120,
          "SM120 AOT PTX cvt.rn.satfinite.e2m1x2.f32 NVFP4 Sparse-MQA KV writer (288B/tok)",
          py::arg("rows"), py::arg("loc"), py::arg("k"), py::arg("v"), py::arg("pdl") = true);
    m.def("qf_csf_encode_nvfp4_16x4", &qf_csf_encode_nvfp4_16x4,
          "SM120/SM121 AOT GPU fused 128x4 -> 16x4 MMA-tile NVFP4 G=64 CSF encoder (0-ULP lossless)",
          py::arg("scales_128x4_u8"), py::arg("num_experts"), py::arg("n_rows"), py::arg("k_sf_cols"));
    m.def("qf_csf_decode_nvfp4_16x4_to_128x4", &qf_csf_decode_nvfp4_16x4_to_128x4,
          "SM120/SM121 AOT GPU 0-ULP decoder from 16x4 NVFP4 CSF back to 128x4 swizzled layout (PDL, CUDA-Graph safe)",
          py::arg("payload_u8"), py::arg("group_offsets_i32"),
          py::arg("num_experts"), py::arg("n_rows"), py::arg("k_sf_cols"),
          py::arg("out") = c10::nullopt, py::arg("pdl") = true);
    m.def("qf_persistent_hc_moe_csf", &qf_persistent_hc_moe_csf,
          "GB202 3-CTA/SM persistent NVFP4 MoE megakernel with zero-overhead inline 16x4 CSF scale decompression",
          py::arg("x"), py::arg("gate_w"),
          py::arg("correction_bias") = c10::nullopt,
          py::arg("w13"), py::arg("w13_sf_payload"), py::arg("w13_sf_offsets"),
          py::arg("g1_alpha"), py::arg("a1_gscale"),
          py::arg("w2"), py::arg("w2_sf_payload"), py::arg("w2_sf_offsets"),
          py::arg("g2_alpha"), py::arg("a2_gscale"),
          py::arg("shared_out") = c10::nullopt, py::arg("shared_gate_w") = c10::nullopt,
          py::arg("out_opt") = c10::nullopt,
          py::arg("top_k") = 8, py::arg("score_func") = 0,
          py::arg("renormalize") = true, py::arg("routed_scaling_factor") = 1.0,
          py::arg("pdl") = true, py::arg("shared_event") = 0);
    m.def("qf_persistent_hc_moe_with_shared_csf", &qf_persistent_hc_moe_with_shared_csf,
          "GB202 3-CTA/SM persistent NVFP4 MoE + fused shared expert with zero-overhead inline 16x4 CSF scale decompression",
          py::arg("x"), py::arg("gate_w"),
          py::arg("correction_bias") = c10::nullopt,
          py::arg("w13"), py::arg("w13_sf_payload"), py::arg("w13_sf_offsets"),
          py::arg("g1_alpha"), py::arg("a1_gscale"),
          py::arg("w2"), py::arg("w2_sf_payload"), py::arg("w2_sf_offsets"),
          py::arg("g2_alpha"), py::arg("a2_gscale"),
          py::arg("shared_gate_up_w"), py::arg("shared_gate_up_scale") = c10::nullopt,
          py::arg("shared_down_w"), py::arg("shared_down_scale") = c10::nullopt,
          py::arg("shared_gate_w") = c10::nullopt,
          py::arg("out_opt") = c10::nullopt,
          py::arg("top_k") = 8, py::arg("score_func") = 0,
          py::arg("renormalize") = true, py::arg("routed_scaling_factor") = 1.0,
          py::arg("pdl") = true);
    m.def("mxfp4_moe_relu2_decode_csf", &mxfp4_moe_relu2_decode_csf,
          "SM120/SM121 AOT PDL MXFP4 Clamped-ReLU^2 MoE (M=1..128, W4A8 + BF16) with zero-overhead inline G=64 CSF scale decompression",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("w1"), py::arg("w1_sf_payload"), py::arg("w1_sf_offsets"),
          py::arg("w2"), py::arg("w2_sf_payload"), py::arg("w2_sf_offsets"),
          py::arg("clamp_limit") = 16.0, py::arg("out") = c10::nullopt, py::arg("pdl") = true,
          py::arg("fc2_norm_weight") = c10::nullopt, py::arg("fc2_norm_eps") = 0.0,
          py::arg("variant") = 0);
    m.def("mxfp4_moe_relu2_prefill_csf", &mxfp4_moe_relu2_prefill_csf,
          "SM120/SM121 AOT PDL MXFP4 Clamped-ReLU^2 Prefill MoE (M>=129, W4A8 + BF16) with zero-overhead inline G=64 CSF scale decompression",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("w1"), py::arg("w1_sf_payload"), py::arg("w1_sf_offsets"),
          py::arg("w2"), py::arg("w2_sf_payload"), py::arg("w2_sf_offsets"),
          py::arg("clamp_limit") = 16.0, py::arg("out") = c10::nullopt,
          py::arg("pdl") = true, py::arg("variant") = 0);
    m.def("qf_clamped_relu2_to_mxfp8_swizzled_sm120", &qf_clamped_relu2_to_mxfp8_swizzled_sm120,
          "SM120 AOT CUDA PDL fused clamped_relu2 -> FlashInfer 128x4 swizzled MXFP8 (a_fp8, a_sf)",
          py::arg("x"), py::arg("limit"), py::arg("pdl") = true);
    m.def("sparse_mqa_indexer_ragged_bf16_sm120", &sparse_mqa_indexer_ragged_bf16_sm120,
          "SM120/SM121 AOT FP8 TC Ragged Sparse-MQA Indexer emitting BF16 logits (2x lower score HBM BW)",
          py::arg("q"), py::arg("weights"), py::arg("k"), py::arg("k_scales"),
          py::arg("starts"), py::arg("ends"),
          py::arg("num_heads") = 0, py::arg("out") = c10::nullopt,
          py::arg("clean_logits") = false, py::arg("pdl") = true);
    m.def("sparse_mqa_bf16_radix_topk_slots_sm120", &sparse_mqa_bf16_radix_topk_slots_sm120,
          "SM120/SM121 2-pass 8+8-bit Radix Top-K over BF16 scores with inline page_table gather",
          py::arg("scores"), py::arg("starts") = c10::nullopt, py::arg("ends"),
          py::arg("page_table") = c10::nullopt, py::arg("row_to_batch") = c10::nullopt,
          py::arg("topk") = 2048, py::arg("page_size") = 64,
          py::arg("out") = c10::nullopt, py::arg("pdl") = true);
    m.def("sparse_mqa_indexer_ragged_bf16_topk_slots_sm120", &sparse_mqa_indexer_ragged_bf16_topk_slots_sm120,
          "SM120/SM121 2-Kernel L2-chunked BF16-score Indexer + 8+8-bit Radix Top-K with inline page_table gather",
          py::arg("q"), py::arg("weights"), py::arg("k"), py::arg("k_scales"),
          py::arg("starts"), py::arg("ends"),
          py::arg("page_table") = c10::nullopt, py::arg("row_to_batch") = c10::nullopt,
          py::arg("topk") = 2048, py::arg("num_heads") = 0, py::arg("page_size") = 64,
          py::arg("out") = c10::nullopt, py::arg("pdl") = true);
    m.def("sparse_mqa_indexer_paged_splitk_bf16_topk_slots_sm120", &sparse_mqa_indexer_paged_splitk_bf16_topk_slots_sm120,
          "SM120/SM121 CUDA-Graph-safe 188-SM Split-K Paged Decode/Verify Indexer + Top-K with inline slot gather",
          py::arg("q"), py::arg("weights"), py::arg("k_cache"), py::arg("block_table"), py::arg("context_lens"),
          py::arg("topk") = 2048, py::arg("num_heads") = 0, py::arg("group_rows") = 0,
          py::arg("row_to_req") = c10::nullopt, py::arg("out") = c10::nullopt,
          py::arg("emit_slots") = true, py::arg("pdl") = true);
    m.def("qf_quantize_rowwise_fp8_sm120", &qf_quantize_rowwise_fp8_sm120,
          "SM120/SM121 single-pass AOT CUDA rowwise-FP8 weight quantizer (BF16/FP16 -> fp8_e4m3fn + fp32 row scale)",
          py::arg("w"));
    m.def("qf_wide_residual_norm_mxfp8_swizzled_sm120", &qf_wide_residual_norm_mxfp8_swizzled_sm120,
          "SM120/SM121 AOT PDL fused wide_residual_norm -> FlashInfer 128x4 swizzled MXFP8 (+ optional BF16 & read2)",
          py::arg("streams"), py::arg("read1"), py::arg("norm1"), py::arg("eps1"),
          py::arg("update") = c10::nullopt, py::arg("extra") = c10::nullopt,
          py::arg("write_scale") = c10::nullopt, py::arg("retain") = c10::nullopt,
          py::arg("read2") = c10::nullopt, py::arg("norm2") = c10::nullopt,
          py::arg("eps2") = 0.0, py::arg("return_bf16") = false, py::arg("pdl") = true);
    m.def("qf_wide_residual_norm_rowwise_fp8_sm120", &qf_wide_residual_norm_rowwise_fp8_sm120,
          "SM120/SM121 AOT PDL fused wide_residual_norm -> per-token Rowwise-FP8 (+ optional BF16 & read2)",
          py::arg("streams"), py::arg("read1"), py::arg("norm1"), py::arg("eps1"),
          py::arg("update") = c10::nullopt, py::arg("extra") = c10::nullopt,
          py::arg("write_scale") = c10::nullopt, py::arg("retain") = c10::nullopt,
          py::arg("read2") = c10::nullopt, py::arg("norm2") = c10::nullopt,
          py::arg("eps2") = 0.0, py::arg("return_bf16") = false, py::arg("pdl") = true);
    m.def("qsa_sm120_fp8_verify_fwd", &qsa_sm120_fp8_verify_fwd,
          "SM120 PTX FP8-KV Tensor-Core QSA sparse decode/verify attention + optional fused output gate",
          py::arg("q"), py::arg("k_buffer"), py::arg("v_buffer"),
          py::arg("k_scale") = c10::nullopt,
          py::arg("v_scale") = c10::nullopt,
          py::arg("req_to_token"), py::arg("row_requests"),
          py::arg("topk_indices"), py::arg("seq_lens"),
          py::arg("scale"),
          py::arg("output_gate") = c10::nullopt,
          py::arg("num_splits") = 0,
          py::arg("is_block_indices") = false,
          py::arg("pdl") = true);
    m.def("qsa_sm120_fp8_union_prefill_fwd", &qsa_sm120_fp8_union_prefill_fwd,
          "SM120 PTX FP8-KV Tile-Union QSA prefill with L2-aware dim3(tiles,stripes) + ldmatrix.x4 + optional gate",
          py::arg("q"), py::arg("k_buffer"), py::arg("v_buffer"),
          py::arg("k_scale") = c10::nullopt, py::arg("v_scale") = c10::nullopt,
          py::arg("topk_indices"), py::arg("cu_seqlens_q"), py::arg("kv_lens"),
          py::arg("req_to_token"), py::arg("req_indices") = c10::nullopt,
          py::arg("scale"), py::arg("output_gate") = c10::nullopt,
          py::arg("max_kv_len") = 0, py::arg("n_tiles_hint") = 0,
          py::arg("nsplit") = 0, py::arg("pdl") = true);
    m.def("sparse_mqa_sm120_fp8_fwd", &sparse_mqa_sm120_fp8_fwd,
          "SM120 PTX FP8 Tensor-Core Sparse-MQA attention over 528B/tok [K|V|scales] rows",
          py::arg("q"), py::arg("kv_rows"), py::arg("indices"),
          py::arg("topk_length") = c10::nullopt,
          py::arg("scale") = 0.0625,
          py::arg("out") = c10::nullopt,
          py::arg("num_splits") = 0,
          py::arg("pdl") = true);
    m.def("qf_pack_sparse_mqa_fp8_kv_sm120", &qf_pack_sparse_mqa_fp8_kv_sm120,
          "SM120 AOT PTX cvt.rn.satfinite.e4m3x2.f32 FP8 Sparse-MQA KV writer (528B/tok, 0-ULP vs Triton)",
          py::arg("rows"), py::arg("loc"), py::arg("k"), py::arg("v"), py::arg("pdl") = true);
    m.def("qf_pack_sparse_mqa_kv_and_index_sm120", &qf_pack_sparse_mqa_kv_and_index_sm120,
          "SM120 single-launch fused Sparse-MQA KV (288B NVFP4 or 528B FP8) + Indexer K (LayerNorm+FP8+scale) writer",
          py::arg("rows"), py::arg("loc"), py::arg("k"), py::arg("v"),
          py::arg("index_buf"), py::arg("index_k"),
          py::arg("norm_weight"), py::arg("norm_bias") = c10::nullopt,
          py::arg("norm_eps") = 1e-6, py::arg("pdl") = true);
    m.def("qf_persistent_hc_moe_csf_fw4", &qf_persistent_hc_moe_csf_fw4,
          "GB202 3-CTA/SM persistent NVFP4 MoE with zero-SMEM inline fixed-36B CSF-FW4 scale decompression",
          py::arg("x"), py::arg("gate_w"),
          py::arg("correction_bias") = c10::nullopt,
          py::arg("w13"), py::arg("w13_fw4_slots"), py::arg("w13_overflow_raw"),
          py::arg("g1_alpha"), py::arg("a1_gscale"),
          py::arg("w2"), py::arg("w2_fw4_slots"), py::arg("w2_overflow_raw"),
          py::arg("g2_alpha"), py::arg("a2_gscale"),
          py::arg("shared_out") = c10::nullopt, py::arg("shared_gate_w") = c10::nullopt,
          py::arg("out_opt") = c10::nullopt,
          py::arg("top_k") = 8, py::arg("score_func") = 0,
          py::arg("renormalize") = true, py::arg("routed_scaling_factor") = 1.0,
          py::arg("pdl") = true, py::arg("shared_event") = 0);
    m.def("qf_persistent_hc_moe_with_shared_csf_fw4", &qf_persistent_hc_moe_with_shared_csf_fw4,
          "GB202 3-CTA/SM persistent NVFP4 MoE + fused shared expert with zero-SMEM inline fixed-36B CSF-FW4",
          py::arg("x"), py::arg("gate_w"),
          py::arg("correction_bias") = c10::nullopt,
          py::arg("w13"), py::arg("w13_fw4_slots"), py::arg("w13_overflow_raw"),
          py::arg("g1_alpha"), py::arg("a1_gscale"),
          py::arg("w2"), py::arg("w2_fw4_slots"), py::arg("w2_overflow_raw"),
          py::arg("g2_alpha"), py::arg("a2_gscale"),
          py::arg("shared_gate_up_w"), py::arg("shared_gate_up_scale") = c10::nullopt,
          py::arg("shared_down_w"), py::arg("shared_down_scale") = c10::nullopt,
          py::arg("shared_gate_w") = c10::nullopt,
          py::arg("out_opt") = c10::nullopt,
          py::arg("top_k") = 8, py::arg("score_func") = 0,
          py::arg("renormalize") = true, py::arg("routed_scaling_factor") = 1.0,
          py::arg("pdl") = true);
    m.def("qf_persistent_hc_moe_with_shared_boundary", &qf_persistent_hc_moe_with_shared_boundary,
          "GB202 3-CTA/SM persistent Phase -1 HC_boundary_2 + NVFP4 MoE + fused shared expert",
          py::arg("hc_x"), py::arg("hc_y") = c10::nullopt, py::arg("hc_gate_in") = c10::nullopt,
          py::arg("hc_x_out") = c10::nullopt, py::arg("hc_norm_w"),
          py::arg("hc_down_fp8"), py::arg("hc_s_down"),
          py::arg("hc_up_fp8"), py::arg("hc_s_up"),
          py::arg("hc_inject_bf16") = c10::nullopt, py::arg("hc_gate_out") = c10::nullopt,
          py::arg("hc_eps") = 1e-6,
          py::arg("gate_w"), py::arg("correction_bias") = c10::nullopt,
          py::arg("w13"), py::arg("w13_sf"), py::arg("g1_alpha"), py::arg("a1_gscale"),
          py::arg("w2"), py::arg("w2_sf"), py::arg("g2_alpha"), py::arg("a2_gscale"),
          py::arg("shared_gate_up_w"), py::arg("shared_gate_up_scale") = c10::nullopt,
          py::arg("shared_down_w"), py::arg("shared_down_scale") = c10::nullopt,
          py::arg("shared_gate_w") = c10::nullopt, py::arg("out_opt") = c10::nullopt,
          py::arg("top_k") = 8, py::arg("score_func") = 0,
          py::arg("renormalize") = true, py::arg("routed_scaling_factor") = 1.0,
          py::arg("pdl") = true);
    m.def("qf_persistent_hc_moe_with_shared_boundary_csf", &qf_persistent_hc_moe_with_shared_boundary_csf,
          "GB202 3-CTA/SM persistent Phase -1 HC_boundary_2 + NVFP4 MoE + fused shared expert (inline 16x4 CSF)",
          py::arg("hc_x"), py::arg("hc_y") = c10::nullopt, py::arg("hc_gate_in") = c10::nullopt,
          py::arg("hc_x_out") = c10::nullopt, py::arg("hc_norm_w"),
          py::arg("hc_down_fp8"), py::arg("hc_s_down"),
          py::arg("hc_up_fp8"), py::arg("hc_s_up"),
          py::arg("hc_inject_bf16") = c10::nullopt, py::arg("hc_gate_out") = c10::nullopt,
          py::arg("hc_eps") = 1e-6,
          py::arg("gate_w"), py::arg("correction_bias") = c10::nullopt,
          py::arg("w13"), py::arg("w13_sf_payload"), py::arg("w13_sf_offsets"),
          py::arg("g1_alpha"), py::arg("a1_gscale"),
          py::arg("w2"), py::arg("w2_sf_payload"), py::arg("w2_sf_offsets"),
          py::arg("g2_alpha"), py::arg("a2_gscale"),
          py::arg("shared_gate_up_w"), py::arg("shared_gate_up_scale") = c10::nullopt,
          py::arg("shared_down_w"), py::arg("shared_down_scale") = c10::nullopt,
          py::arg("shared_gate_w") = c10::nullopt, py::arg("out_opt") = c10::nullopt,
          py::arg("top_k") = 8, py::arg("score_func") = 0,
          py::arg("renormalize") = true, py::arg("routed_scaling_factor") = 1.0,
          py::arg("pdl") = true);
    m.def("qf_persistent_hc_moe_with_shared_boundary_csf_fw4", &qf_persistent_hc_moe_with_shared_boundary_csf_fw4,
          "GB202 3-CTA/SM persistent Phase -1 HC_boundary_2 + NVFP4 MoE + fused shared expert (inline 16x4 CSF-FW4)",
          py::arg("hc_x"), py::arg("hc_y") = c10::nullopt, py::arg("hc_gate_in") = c10::nullopt,
          py::arg("hc_x_out") = c10::nullopt, py::arg("hc_norm_w"),
          py::arg("hc_down_fp8"), py::arg("hc_s_down"),
          py::arg("hc_up_fp8"), py::arg("hc_s_up"),
          py::arg("hc_inject_bf16") = c10::nullopt, py::arg("hc_gate_out") = c10::nullopt,
          py::arg("hc_eps") = 1e-6,
          py::arg("gate_w"), py::arg("correction_bias") = c10::nullopt,
          py::arg("w13"), py::arg("w13_fw4_slots"), py::arg("w13_overflow_raw"),
          py::arg("g1_alpha"), py::arg("a1_gscale"),
          py::arg("w2"), py::arg("w2_fw4_slots"), py::arg("w2_overflow_raw"),
          py::arg("g2_alpha"), py::arg("a2_gscale"),
          py::arg("shared_gate_up_w"), py::arg("shared_gate_up_scale") = c10::nullopt,
          py::arg("shared_down_w"), py::arg("shared_down_scale") = c10::nullopt,
          py::arg("shared_gate_w") = c10::nullopt, py::arg("out_opt") = c10::nullopt,
          py::arg("top_k") = 8, py::arg("score_func") = 0,
          py::arg("renormalize") = true, py::arg("routed_scaling_factor") = 1.0,
          py::arg("pdl") = true);
    m.def("qf_screened_lm_head_prealloc", &qf_screened_lm_head_prealloc,
          "Preallocate CUDA-Graph-safe workspace for SM120 lossless Screened Verify lm_head",
          py::arg("like"), py::arg("max_m") = 16);
    m.def("qf_screened_lm_head_pack", &qf_screened_lm_head_pack,
          "Pack BF16 or Rowwise-FP8 lm_head into 4-bit Block-32 screen weights + exact Cauchy-Schwarz row_err",
          py::arg("w_exact"), py::arg("w_scale") = c10::nullopt);
    m.def("qf_screened_lm_head_greedy", &qf_screened_lm_head_greedy,
          "SM120 100% lossless (0.000000 KLD) Cauchy-Schwarz Screened Verify greedy argmax lm_head (M=1..16)",
          py::arg("x"), py::arg("w_exact"), py::arg("w_scale") = c10::nullopt,
          py::arg("w_q4"), py::arg("w_q4_scale"), py::arg("row_err"), py::arg("pdl") = true);
    m.def("qf_screened_lm_head_logits", &qf_screened_lm_head_logits,
          "SM120 100% lossless greedy-exact Cauchy-Schwarz Screened Verify lm_head logits scatter (M=1..16)",
          py::arg("x"), py::arg("w_exact"), py::arg("w_scale") = c10::nullopt,
          py::arg("w_q4"), py::arg("w_q4_scale"), py::arg("row_err"),
          py::arg("out") = c10::nullopt, py::arg("out_fp32") = true, py::arg("pdl") = true);
    m.def("qf_csf_decode_scales_pair", &qf_csf_decode_scales_pair,
          "SM120/SM121 single-launch fused full-layer 6-mode CSF decode of (w1, w2) pair (PDL, CUDA-Graph safe)",
          py::arg("w1_payload_u8"), py::arg("w1_group_offsets_i32"), py::arg("w1_total_elems"),
          py::arg("w2_payload_u8"), py::arg("w2_group_offsets_i32"), py::arg("w2_total_elems"),
          py::arg("group_size") = 64,
          py::arg("w1_out") = c10::nullopt, py::arg("w2_out") = c10::nullopt,
          py::arg("pdl") = true);
    m.def("qf_csf_fw4_encode_scales", &qf_csf_fw4_encode_scales,
          "SM120/SM121 AOT GPU fixed-36B 0-ULP lossless CSF-FW4 encoder (G=64, zero group_offsets)",
          py::arg("scales_u8"));
    m.def("qf_csf_fw4_decode_scales", &qf_csf_fw4_decode_scales,
          "SM120/SM121 AOT GPU 0-ULP CSF-FW4 full scale decoder (zero-SMEM, CUDA-Graph safe, PDL)",
          py::arg("fw4_slots"), py::arg("overflow_raw"),
          py::arg("num_rows"), py::arg("num_cols"),
          py::arg("out") = c10::nullopt, py::arg("pdl") = true);
    m.def("qf_csf_fw4_encode_nvfp4_16x4", &qf_csf_fw4_encode_nvfp4_16x4,
          "SM120/SM121 AOT GPU fused 128x4 -> 16x4 MMA-tile NVFP4 CSF-FW4 encoder (36B/group, 0-ULP)",
          py::arg("scales_128x4_u8"), py::arg("num_experts"), py::arg("n_rows"), py::arg("k_sf_cols"));
    m.def("qf_csf_fw4_decode_nvfp4_16x4_to_128x4", &qf_csf_fw4_decode_nvfp4_16x4_to_128x4,
          "SM120/SM121 AOT GPU 0-ULP decoder from 16x4 NVFP4 CSF-FW4 back to 128x4 swizzled layout (PDL, CUDA-Graph safe)",
          py::arg("fw4_slots"), py::arg("overflow_raw"),
          py::arg("num_experts"), py::arg("n_rows"), py::arg("k_sf_cols"),
          py::arg("out") = c10::nullopt, py::arg("pdl") = true);
    m.def("qf_csf_fw4_scatter_topk_experts_pair", &qf_csf_fw4_scatter_topk_experts_pair,
          "SM120 0-ULP CSF-FW4 direct GPU scatter-decode of linear (w13, w2) scales for topk_ids into shared [E, ...] scratch",
          py::arg("w13_slots"), py::arg("w13_overflow"), py::arg("w13_expert_bytes"),
          py::arg("w2_slots"), py::arg("w2_overflow"), py::arg("w2_expert_bytes"),
          py::arg("topk_ids_i32"), py::arg("num_experts"),
          py::arg("w13_out_u8"), py::arg("w2_out_u8"), py::arg("pdl") = true);
    m.def("qf_csf_fw4_scatter_topk_nvfp4_16x4_pair", &qf_csf_fw4_scatter_topk_nvfp4_16x4_pair,
          "SM120 0-ULP CSF-FW4 direct GPU scatter-decode of 16x4 (w13, w2) scales into 128x4 shared [E, ...] scratch",
          py::arg("w13_slots"), py::arg("w13_overflow"), py::arg("w13_n_rows"), py::arg("w13_k_sf_cols"),
          py::arg("w2_slots"), py::arg("w2_overflow"), py::arg("w2_n_rows"), py::arg("w2_k_sf_cols"),
          py::arg("topk_ids_i32"), py::arg("num_experts"),
          py::arg("w13_out_u8"), py::arg("w2_out_u8"), py::arg("pdl") = true);
    m.def("qf_ple_alloc_hugepage_pinned", &qf_ple_alloc_hugepage_pinned,
          "Allocate 2 MiB THP + cudaHostRegister pinned host tensor for fast PLE boot",
          py::arg("shape"), py::arg("dtype"));
    m.def("qf_ple_pread_parallel", &qf_ple_pread_parallel,
          "Multi-threaded 64 MiB chunked pread() directly into a contiguous CPU/pinned tensor",
          py::arg("path"), py::arg("dst"), py::arg("num_threads") = 24);
    m.def("qf_ple_pwrite_parallel", &qf_ple_pwrite_parallel,
          "Multi-threaded 64 MiB chunked pwrite() + fsync from a contiguous CPU/pinned tensor",
          py::arg("path"), py::arg("src"), py::arg("num_threads") = 16);
    m.def("qf_moe_mxfp4_c2_sparse_prealloc", &qf_moe_mxfp4_c2_sparse_prealloc,
          "Preallocate CUDA-Graph-safe decode workspace for SM120 Compact-Sparse C2 MXFP4 MoE",
          py::arg("like"), py::arg("max_m") = 128);
    m.def("qf_repack_marlin_w2_to_kmajor", &qf_repack_marlin_w2_to_kmajor,
          "Zero-extra-VRAM in-place/OOP repacker from Marlin MXFP4 w2 [E,256,1536]+scale [E,128,768] to K-major [E,4096,384]+[E,128,768]",
          py::arg("w2_marlin"), py::arg("w2_scale_marlin"), py::arg("in_place") = false);
    m.def("qf_moe_mxfp4_c2_sparse_down", &qf_moe_mxfp4_c2_sparse_down,
          "SM120/SM121 AOT PDL Compact-Sparse C2 dynamic sparse FC2 (Decode M=1..128 + Expert-Batched Prefill M=129..4096+)",
          py::arg("act_bf16"), py::arg("w2_km"), py::arg("w2_sf_km"),
          py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("out_bf16") = c10::nullopt, py::arg("pdl") = true,
          py::arg("expert_offsets") = c10::nullopt, py::arg("sorted_route_ids") = c10::nullopt);
    m.def("qf_moe_mxfp4_c2_sparse_fused", &qf_moe_mxfp4_c2_sparse_fused,
          "SM120/SM121 AOT PDL end-to-end Marlin GEMM1 + clamped_relu2 -> Compact-Sparse C2 FC2 + TopK sum (+ optional RMSNorm)",
          py::arg("x"), py::arg("w1"), py::arg("w1_scale"),
          py::arg("w2_km"), py::arg("w2_sf_km"),
          py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("clamp_limit") = 16.0, py::arg("out_bf16") = c10::nullopt,
          py::arg("pdl") = true, py::arg("fc2_norm_weight") = c10::nullopt,
          py::arg("fc2_norm_eps") = 0.0);
    m.def("qf_alloc_pinned_u8", &qf_alloc_pinned_u8,
          "Allocate a 1D uint8 CUDA host-pinned staging tensor via cudaHostAlloc",
          py::arg("nbytes"));
    m.def("qf_pread_ranges_parallel", &qf_pread_ranges_parallel,
          "Coalesced multi-threaded 4 MiB chunked pread() of byte ranges directly into a contiguous CPU/pinned uint8 tensor",
          py::arg("path"), py::arg("dst_u8"),
          py::arg("file_offsets"), py::arg("dst_offsets"), py::arg("lengths"),
          py::arg("num_threads") = 16);
    m.def("qf_moe_mxfp4_c2_unionk_down_tc", &qf_moe_mxfp4_c2_unionk_down_tc,
          "SM120/SM121 AOT PDL Union-K Compacted BF16 Tensor-Core FC2 (mma.m16n8k16, M=16..128)",
          py::arg("act_bf16"), py::arg("w2_km"), py::arg("w2_sf_km"),
          py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("out_bf16") = c10::nullopt, py::arg("pdl") = true,
          py::arg("expert_offsets") = c10::nullopt, py::arg("sorted_route_ids") = c10::nullopt);
    m.def("qf_moe_mxfp4_c2_unionk_down_marlin_tc", &qf_moe_mxfp4_c2_unionk_down_marlin_tc,
          "SM120/SM121 AOT PDL Resident-Marlin Direct-Read Union-K BF16 Tensor-Core FC2 (0 B extra weight VRAM)",
          py::arg("act_bf16"), py::arg("w2_marlin"), py::arg("w2_scale_marlin"),
          py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("out_bf16") = c10::nullopt, py::arg("pdl") = true,
          py::arg("expert_offsets") = c10::nullopt, py::arg("sorted_route_ids") = c10::nullopt);
    m.def("qf_moe_mxfp4_c2_unionk_fused_marlin", &qf_moe_mxfp4_c2_unionk_fused_marlin,
          "SM120/SM121 AOT PDL end-to-end Resident-Marlin GEMM1 + clamped_relu2 -> Union-K BF16-TC FC2 + TopK sum (+ optional RMSNorm, 0 B extra weight VRAM)",
          py::arg("x"), py::arg("w1"), py::arg("w1_scale"),
          py::arg("w2_marlin"), py::arg("w2_scale_marlin"),
          py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("clamp_limit") = 16.0, py::arg("out_bf16") = c10::nullopt,
          py::arg("pdl") = true, py::arg("fc2_norm_weight") = c10::nullopt,
          py::arg("fc2_norm_eps") = 0.0);
    m.def("qf_moe_mxfp4_prefill_w4a8_sparse", &qf_moe_mxfp4_prefill_w4a8_sparse,
          "SM120/SM121 AOT PDL Resident-Marlin Block-Sparse W4A8 TC Prefill MoE (mxf8f6f4)",
          py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("w1"), py::arg("w1_scale"), py::arg("w2"), py::arg("w2_scale"),
          py::arg("clamp_limit") = 16.0, py::arg("out_opt") = c10::nullopt,
          py::arg("pdl") = true, py::arg("variant") = 0, py::arg("use_sparse_mask") = true);
    m.def("qf_pread_engram_direct_into_pinned", &qf_pread_engram_direct_into_pinned,
          "GIL-free multi-threaded O_DIRECT coalesced Engram/PLE row gather directly into pinned uint8 tensor",
          py::arg("fd"), py::arg("row_indices"), py::arg("row_bytes"),
          py::arg("base_offset"), py::arg("out_u8"),
          py::arg("use_direct") = true, py::arg("num_threads") = 8,
          py::arg("merge_gap_bytes") = 4096);
    m.def("qf_moe_trellis2b_decode_sm120", &qf_moe_trellis2b_decode_sm120,
          "SM120/SM121 prototype 2.25 bpw block-128 codebook/trellis fused MoE decode kernel (M=1..16, L2::evict_first + SMEM LUT + FP16 TC MMA)",
          py::arg("x_bf16"), py::arg("topk_ids"), py::arg("topk_weights"),
          py::arg("w_packed_u8"), py::arg("codebook_fp16x2"), py::arg("group_scales_bf16"),
          py::arg("H"), py::arg("N"), py::arg("pdl") = true);
}
