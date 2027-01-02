// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

#include "felsic_kernels/quant_pack.hpp"

namespace felsic::kernels {

// ============================================================================
// MiniCPM-o 5.5 (qwen35moe) Native Custom CUDA Kernels & FP32 Golden Oracles
// Zero GGML / zero cuBLAS / zero external inference runtime dependencies.
// ============================================================================

// Returns byte size of 1 row of length `cols` for MiniCPM MoE / embedding formats, or 0 if unsupported.
uint64_t minicpm_quant_row_bytes(uint32_t ggml_type, uint32_t cols) noexcept;

// Returns true if `ggml_type` is supported by the MiniCPM routed-MoE Q8_1 __dp4a kernels
// (Q8_0=8, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23).
bool minicpm_moe_type_supported(uint32_t ggml_type) noexcept;

// 1. CPU FP32 Golden Oracle: Token embedding lookup + dequantization.
//    Supported ggml_type: 0(F32), 1(F16), 8(Q8_0), 10(Q2_K), 11(Q3_K), 12(Q4_K),
//                         13(Q5_K), 14(Q6_K), 23(IQ4_XS), 30(BF16).
int minicpm_embed_lookup_ref_f32(uint32_t ggml_type,
                                 const void* table,
                                 const int32_t* token_ids,
                                 float* out,
                                 uint32_t m_tokens,
                                 uint32_t vocab_size,
                                 uint32_t hidden_dim) noexcept;

// 2. CPU FP32 Golden Oracle: MiniCPM-o 5.5 (qwen35moe) GDN linear attention
//    (Causal Conv1D K=4 + SiLU, modulo head map kh = vh % 16, L2 norm, delta-rule recurrence,
//     and Gated RMSNorm with SiLU(z)).
//    Inputs:
//      qkv [m_tokens, 8192]: Q[0..2047], K[2048..4095], V[4096..8191]
//      z [m_tokens, 4096]:   SiLU output gate
//      alpha [m_tokens, 32], beta [m_tokens, 32]
//      conv_w [8192, 4]:     oldest tap 0 .. newest tap 3
//      ssm_a [32]:           pre-negated -exp(A_log) stored in GGUF
//      ssm_dt [32], ssm_norm [128]
//    In/Out States:
//      conv_state [4, 8192], state [32, 128, 128] (row-major [vh, v_dim, k_dim])
//    Output:
//      out [m_tokens, 4096]
void minicpm_gdn_prefill_ref_f32(const float* qkv,
                                 const float* z,
                                 const float* alpha,
                                 const float* beta,
                                 const float* conv_w,
                                 const float* ssm_a,
                                 const float* ssm_dt,
                                 const float* ssm_norm,
                                 float* conv_state,
                                 float* state,
                                 float* out,
                                 uint32_t m_tokens,
                                 float rms_eps = 1e-6f) noexcept;

// 3. CPU FP32 Golden Oracle: Q8_1-quantized grouped MoE Gate+Up+SwiGLU -> Q8_1.
int minicpm_moe_gate_up_swiglu_q8_1_ref(uint32_t gate_type,
                                        const uint8_t* const* gate_ptrs,
                                        uint32_t up_type,
                                        const uint8_t* const* up_ptrs,
                                        const BlockQ8_1* x_q8_1,
                                        BlockQ8_1* act_q8_1,
                                        uint32_t top_k,
                                        uint32_t hidden,
                                        uint32_t inter) noexcept;

// 4. CPU FP32 Golden Oracle: Q8_1-quantized grouped MoE Down + Weighted Sum (+ optional residual & gated shexp).
int minicpm_moe_down_sum_q8_1_ref(uint32_t down_type,
                                  const uint8_t* const* down_ptrs,
                                  const float* topk_w,
                                  const BlockQ8_1* act_q8_1,
                                  float* out,
                                  uint32_t top_k,
                                  uint32_t hidden,
                                  uint32_t inter,
                                  const float* residual = nullptr,
                                  const float* shexp_out = nullptr,
                                  const float* shexp_gate = nullptr) noexcept;

#ifdef FELSIC_KERNELS_CUDA

// 1. GPU Token Embedding Lookup + Dequantization (CUDA-Graph-capturable via d_token_ids).
int launch_minicpm_embed_lookup_f32(uint32_t ggml_type,
                                    const void* d_table,
                                    const int32_t* d_token_ids,
                                    float* d_out,
                                    uint32_t m_tokens,
                                    uint32_t vocab_size,
                                    uint32_t hidden_dim,
                                    void* stream = nullptr) noexcept;

// 2a. Exact single-token MiniCPM-o 5.5 GDN step (register-resident single-pass state update + SiLU gate).
int launch_minicpm_gdn_step_f32(const float* d_qkv,
                                const float* d_z,
                                const float* d_alpha,
                                const float* d_beta,
                                const float* d_conv_w,
                                const float* d_ssm_a,
                                const float* d_ssm_dt,
                                const float* d_ssm_norm,
                                float* d_conv_state,
                                float* d_state,
                                float* d_qkv_scratch,
                                float* d_out,
                                float rms_eps = 1e-6f,
                                void* stream = nullptr) noexcept;

// 2b. Chunked multi-token MiniCPM-o 5.5 GDN prefill (1 conv1d launch + 1 register-resident recurrence launch).
int launch_minicpm_gdn_prefill_f32(const float* d_qkv,
                                   const float* d_z,
                                   const float* d_alpha,
                                   const float* d_beta,
                                   const float* d_conv_w,
                                   const float* d_ssm_a,
                                   const float* d_ssm_dt,
                                   const float* d_ssm_norm,
                                   float* d_conv_state,
                                   float* d_state,
                                   float* d_qkv_scratch_m,
                                   float* d_out,
                                   uint32_t m_tokens,
                                   float rms_eps = 1e-6f,
                                   void* stream = nullptr) noexcept;

// 3a. Decode (T=1) Q8_1 __dp4a Indirect Grouped MoE Gate+Up+SwiGLU -> BlockQ8_1.
//     Supports Q4_K(12), Q6_K(14), Q8_0(8), Q5_K(13), Q3_K(11), IQ4_XS(23).
//     Optional LES 2.0 hit/miss filtering: filter_mode = 0(all), 1(hits only), 2(misses only).
int launch_minicpm_moe_gate_up_swiglu_q8_1(uint32_t gate_type,
                                           const uint8_t* const* d_gate_ptrs,
                                           uint32_t up_type,
                                           const uint8_t* const* d_up_ptrs,
                                           const BlockQ8_1* d_x_q8_1,
                                           BlockQ8_1* d_act_q8_1,
                                           uint32_t top_k,
                                           uint32_t hidden,
                                           uint32_t inter,
                                           void* stream = nullptr,
                                           const uint8_t* const* d_miss_mask = nullptr,
                                           const uint8_t* const* d_up_miss_mask = nullptr,
                                           int32_t filter_mode = 0) noexcept;

// 3b. Decode (T=1) Q8_1 __dp4a Indirect Grouped MoE Down + Weighted Sum (+ optional fused residual & gated shexp).
//     Supports Q6_K(14), Q4_K(12), Q8_0(8), Q5_K(13), Q3_K(11), IQ4_XS(23).
int launch_minicpm_moe_down_sum_q8_1(uint32_t down_type,
                                     const uint8_t* const* d_down_ptrs,
                                     const float* d_topk_w,
                                     const BlockQ8_1* d_act_q8_1,
                                     float* d_out,
                                     uint32_t top_k,
                                     uint32_t hidden,
                                     uint32_t inter,
                                     const float* d_residual = nullptr,
                                     const float* d_shexp_out = nullptr,
                                     const float* d_shexp_gate = nullptr,
                                     void* stream = nullptr) noexcept;

// 3c. Multi-token Prefill CSR-grouped Gate+Up+SwiGLU -> BlockQ8_1 (reads each active expert ONCE per <=8 tokens).
int launch_minicpm_moe_gate_up_swiglu_csr_q8_1(uint32_t gate_type,
                                               const uint8_t* const* d_gate_ptrs_e,
                                               uint32_t up_type,
                                               const uint8_t* const* d_up_ptrs_e,
                                               const uint32_t* d_offsets,
                                               const uint32_t* d_tokens,
                                               uint32_t num_experts,
                                               const BlockQ8_1* d_x_q8_1,
                                               BlockQ8_1* d_act_csr_q8_1,
                                               uint32_t hidden,
                                               uint32_t inter,
                                               void* stream = nullptr) noexcept;

// 3d. Multi-token Prefill CSR-grouped Down + Weighted atomicAdd (reads each active expert ONCE per <=8 tokens).
int launch_minicpm_moe_down_sum_csr_q8_1(uint32_t down_type,
                                         const uint8_t* const* d_down_ptrs_e,
                                         const uint32_t* d_offsets,
                                         const uint32_t* d_tokens,
                                         const float* d_weights,
                                         uint32_t num_experts,
                                         uint32_t m_tokens,
                                         const BlockQ8_1* d_act_csr_q8_1,
                                         float* d_out,
                                         uint32_t hidden,
                                         uint32_t inter,
                                         void* stream = nullptr) noexcept;

// 4. Batched residual + MoE + gated shared-expert combine:
//    d_h[t, d] += d_moe[t, d] + d_shexp_gate[t] * d_shexp[t, d].
int launch_minicpm_residual_shexp_combine_f32(float* d_h,
                                              const float* d_moe,
                                              const float* d_shexp,
                                              const float* d_shexp_gate,
                                              uint32_t m_tokens,
                                              uint32_t hidden,
                                              void* stream = nullptr) noexcept;

// 5. In-place FP32 SwiGLU: d_gate_inout[i] = silu(d_gate_inout[i]) * d_up[i].
//    Used when shared-expert down projection uses an FP32-input linear type (BF16/F16/F32/etc.).
int launch_minicpm_swiglu_inplace_f32(float* d_gate_inout,
                                      const float* d_up,
                                      uint32_t m_tokens,
                                      uint32_t dim,
                                      void* stream = nullptr) noexcept;

#endif // FELSIC_KERNELS_CUDA

} // namespace felsic::kernels
