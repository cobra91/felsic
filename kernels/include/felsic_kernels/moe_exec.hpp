// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

#include "felsic_kernels/quant_pack.hpp"

namespace felsic::kernels {

// CPU FP32 golden references for MoE routers & grouped SwiGLU FFN.
// Sigmoid + bias router (DeepSeek-V4.1 / Inkling / HY4):
//   score[e] = sigmoid(logits[e]) + (bias ? bias[e] : 0)
//   Selects top_k experts by score (deterministic lowest-index tie break),
//   outputs normalized weights = sigmoid(logits[e]) / sum(sigmoid) * weight_scale.
void moe_router_sigmoid_bias_topk_ref(const float* logits,
                                      const float* bias,
                                      uint32_t num_tokens,
                                      uint32_t num_experts,
                                      uint32_t top_k,
                                      float weight_scale,
                                      int32_t* out_indices,
                                      float* out_weights) noexcept;

// Fast parallel Softmax Top-K router reference (MiniCPM-o 5.5 256E -> top-8).
void moe_router_softmax_topk_ref(const float* logits,
                                 uint32_t num_tokens,
                                 uint32_t num_experts,
                                 uint32_t top_k,
                                 int32_t* out_indices,
                                 float* out_weights) noexcept;

// Grouped MoE FFN reference for SplitQ8_0 experts:
// For each token t and its top_k picks (expert e = indices[t,k], w = weights[t,k]):
//   g = W_gate[e] * x_q8_1[t], u = W_up[e] * x_q8_1[t]
//   h = quantize_q8_1(clamped_swiglu(g, u))
//   y[t] += w * (W_down[e] * h)
void moe_grouped_split_q8_0_ref(const int8_t* const* w_gate_q,
                                const uint16_t* const* w_gate_d,
                                const int8_t* const* w_up_q,
                                const uint16_t* const* w_up_d,
                                const int8_t* const* w_down_q,
                                const uint16_t* const* w_down_d,
                                const BlockQ8_1* x_q8_1,
                                const int32_t* indices,
                                const float* weights,
                                float* out_y,
                                uint32_t num_tokens,
                                uint32_t top_k,
                                uint32_t num_experts,
                                uint32_t hidden_dim,
                                uint32_t ffn_dim,
                                float clamp_limit = 0.0f) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// Parallel warp-accelerated Sigmoid + Bias Top-K router (supports up to 512 experts, top_k <= 32).
int launch_moe_router_sigmoid_bias_topk(const float* d_logits,
                                        const float* d_bias,
                                        uint32_t num_tokens,
                                        uint32_t num_experts,
                                        uint32_t top_k,
                                        float weight_scale,
                                        int32_t* d_out_indices,
                                        float* d_out_weights,
                                        void* stream = nullptr) noexcept;

// Parallel warp-accelerated Softmax Top-K router (supports up to 512 experts, top_k <= 32).
// Replaces serial thread-0 scan with parallel warp-level argmax selection.
int launch_moe_router_softmax_topk_fast(const float* d_logits,
                                        uint32_t num_tokens,
                                        uint32_t num_experts,
                                        uint32_t top_k,
                                        int32_t* d_out_indices,
                                        float* d_out_weights,
                                        void* stream = nullptr) noexcept;

// Device-side MoE expert group builder (zero CPU sync):
// Counts picks per expert, builds prefix offsets [num_experts+1], compacts pick slots [num_tokens*top_k].
int launch_moe_build_groups(const int32_t* d_indices,
                            uint32_t num_tokens,
                            uint32_t top_k,
                            uint32_t num_experts,
                            int32_t* d_expert_counts,
                            int32_t* d_expert_offsets,
                            int32_t* d_sorted_picks,
                            void* stream = nullptr) noexcept;

// Fused Grouped SplitQ8_0 MoE Gate+Up+SwiGLU->Q8_1 + Down + Weighted Residual Accumulate.
// Step 1: Fused Gate+Up + ClampedSwiGLU -> Q8_1 (zero FP32 gate/up intermediate round-trip!).
// Step 2: Down projection + weighted combine directly into d_out_y (deterministic zero-atomic combine).
// Workspace d_mid_q8_1: [num_tokens * top_k * (ffn_dim / 32)] BlockQ8_1.
int launch_moe_grouped_split_q8_0(const int8_t* const* d_w_gate_q,
                                  const uint16_t* const* d_w_gate_d,
                                  const int8_t* const* d_w_up_q,
                                  const uint16_t* const* d_w_up_d,
                                  const int8_t* const* d_w_down_q,
                                  const uint16_t* const* d_w_down_d,
                                  const BlockQ8_1* d_x_q8_1,
                                  const int32_t* d_indices,
                                  const float* d_weights,
                                  BlockQ8_1* d_mid_q8_1,
                                  float* d_out_y,
                                  uint32_t num_tokens,
                                  uint32_t top_k,
                                  uint32_t num_experts,
                                  uint32_t hidden_dim,
                                  uint32_t ffn_dim,
                                  float clamp_limit = 0.0f,
                                  void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
