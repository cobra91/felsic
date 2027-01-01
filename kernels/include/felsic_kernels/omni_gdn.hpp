// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

namespace felsic::kernels {

// ============================================================================
// MiniCPM-o 5.5 (qwen3_5_moe_text) - Gated DeltaNet (GDN) Linear Attention
// Verified contract (openbmb/MiniCPM-o-5_5/config.json):
//   - 30 of 40 layers (linear_attention)
//   - linear_num_key_heads   = 16 (H_k)
//   - linear_num_value_heads = 32 (H_v, repeat_interleave group ratio = 2)
//   - linear_key_head_dim    = 128 (d_k)
//   - linear_value_head_dim  = 128 (d_v)
//   - linear_conv_kernel_dim = 4 (K)
//   - conv_dim = 2 * H_k * d_k + H_v * d_v = 8192
//   - recurrent state S layout: [H_v, d_k, d_v] in FP32 (2.0 MiB / layer)
// ============================================================================

// Depthwise causal Conv1D + SiLU (single-token decode).
// Shifts conv_state [channels, kernel_size] left by 1, writes x [channels] at index K-1,
// computes dot(conv_state[c, 0..K-1], weight[c, 0..K-1]) + optional bias, and applies SiLU.
void gdn_causal_conv1d_silu_decode_ref_f32(const float* x,
                                           float* conv_state,
                                           const float* weight,
                                           const float* bias,
                                           float* y,
                                           uint32_t channels,
                                           uint32_t kernel_size = 4) noexcept;

// Depthwise causal Conv1D + SiLU (prefill over seq_len tokens).
// x, y: [seq_len, channels] row-major; conv_state: [channels, kernel_size] (updated in-place).
void gdn_causal_conv1d_silu_prefill_ref_f32(const float* x,
                                            float* conv_state,
                                            const float* weight,
                                            const float* bias,
                                            float* y,
                                            uint32_t seq_len,
                                            uint32_t channels,
                                            uint32_t kernel_size = 4) noexcept;

// Single-token GDN gated delta-rule recurrence step (FP32 golden reference).
// q, k: [H_k, d_k] (post-conv+silu; L2-normalized inside kernel when use_qk_l2norm=true)
// v:    [H_v, d_v]
// a, b, A_log, dt_bias: [H_v] -> beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias)
// state: [H_v, d_k, d_v] FP32 updated in-place
// out:   [H_v, d_v]
void gdn_decode_step_ref_f32(const float* q,
                             const float* k,
                             const float* v,
                             const float* a,
                             const float* b,
                             const float* a_log,
                             const float* dt_bias,
                             float* state,
                             float* out,
                             uint32_t num_k_heads,
                             uint32_t num_v_heads,
                             uint32_t head_k_dim,
                             uint32_t head_v_dim,
                             bool use_qk_l2norm = true,
                             float l2_eps = 1e-6f) noexcept;

// Multi-token GDN gated delta-rule recurrence (prefill over seq_len tokens, FP32 golden reference).
// q, k: [seq_len, H_k, d_k]; v, out: [seq_len, H_v, d_v]; a, b: [seq_len, H_v].
void gdn_prefill_ref_f32(const float* q,
                         const float* k,
                         const float* v,
                         const float* a,
                         const float* b,
                         const float* a_log,
                         const float* dt_bias,
                         float* state,
                         float* out,
                         uint32_t seq_len,
                         uint32_t num_k_heads,
                         uint32_t num_v_heads,
                         uint32_t head_k_dim,
                         uint32_t head_v_dim,
                         bool use_qk_l2norm = true,
                         float l2_eps = 1e-6f) noexcept;

// Gated RMSNorm (Qwen3_5MoeRMSNormGated):
// y[r, i] = (x[r, i] * rsqrt(mean(x[r]^2) + eps)) * weight[i] * silu(z[r, i])
// rows = seq_len * num_v_heads, dim = head_v_dim (128).
void gdn_rms_norm_gated_ref_f32(const float* x,
                                const float* z,
                                const float* weight,
                                float* y,
                                uint32_t rows,
                                uint32_t dim,
                                float eps = 1e-6f) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// Note: output buffers (d_y, d_out) must not alias input buffers (d_x, d_q, d_k, d_v, d_z);
// recurrent buffers (d_conv_state, d_state) are updated in-place.
int launch_gdn_causal_conv1d_silu_decode_f32(const float* d_x,
                                             float* d_conv_state,
                                             const float* d_weight,
                                             const float* d_bias,
                                             float* d_y,
                                             uint32_t channels,
                                             uint32_t kernel_size = 4,
                                             void* stream = nullptr) noexcept;

int launch_gdn_causal_conv1d_silu_prefill_f32(const float* d_x,
                                              float* d_conv_state,
                                              const float* d_weight,
                                              const float* d_bias,
                                              float* d_y,
                                              uint32_t seq_len,
                                              uint32_t channels,
                                              uint32_t kernel_size = 4,
                                              void* stream = nullptr) noexcept;

// Zero-smem warp-vectorized recurrence path for decode (128 active warps for 32x128x128).
int launch_gdn_decode_step_f32(const float* d_q,
                               const float* d_k,
                               const float* d_v,
                               const float* d_a,
                               const float* d_b,
                               const float* d_a_log,
                               const float* d_dt_bias,
                               float* d_state,
                               float* d_out,
                               uint32_t num_k_heads,
                               uint32_t num_v_heads,
                               uint32_t head_k_dim,
                               uint32_t head_v_dim,
                               bool use_qk_l2norm = true,
                               float l2_eps = 1e-6f,
                               void* stream = nullptr) noexcept;

// Zero-smem warp-vectorized L1-resident recurrence path for multi-token prefill.
int launch_gdn_prefill_f32(const float* d_q,
                           const float* d_k,
                           const float* d_v,
                           const float* d_a,
                           const float* d_b,
                           const float* d_a_log,
                           const float* d_dt_bias,
                           float* d_state,
                           float* d_out,
                           uint32_t seq_len,
                           uint32_t num_k_heads,
                           uint32_t num_v_heads,
                           uint32_t head_k_dim,
                           uint32_t head_v_dim,
                           bool use_qk_l2norm = true,
                           float l2_eps = 1e-6f,
                           void* stream = nullptr) noexcept;

// Zero-smem warp-vectorized Gated RMSNorm (x * rsqrt(mean(x^2)+eps) * w * silu(z)).
int launch_gdn_rms_norm_gated_f32(const float* d_x,
                                  const float* d_z,
                                  const float* d_weight,
                                  float* d_y,
                                  uint32_t rows,
                                  uint32_t dim,
                                  float eps = 1e-6f,
                                  void* stream = nullptr) noexcept;

// Ampere sm_80+ TF32 Tensor-Core WY-Chunked GDN Prefill (C = 16 chunkwise WY-representation,
// mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32, resident SMEM state across chunks; d_k == 128).
int launch_gdn_prefill_wy_tf32(const float* d_q,
                               const float* d_k,
                               const float* d_v,
                               const float* d_a,
                               const float* d_b,
                               const float* d_a_log,
                               const float* d_dt_bias,
                               float* d_state,
                               float* d_out,
                               uint32_t seq_len,
                               uint32_t num_k_heads,
                               uint32_t num_v_heads,
                               uint32_t head_k_dim,
                               uint32_t head_v_dim,
                               bool use_qk_l2norm = true,
                               float l2_eps = 1e-6f,
                               void* stream = nullptr) noexcept;

// Speculative multi-token GDN decode (T = 1..16): runs all seq_len tokens for output verification,
// committing recurrent d_state ONLY at token index (n_keep - 1) so rejected draft tails require zero rollback!
int launch_gdn_decode_spec_f32(const float* d_q,
                               const float* d_k,
                               const float* d_v,
                               const float* d_a,
                               const float* d_b,
                               const float* d_a_log,
                               const float* d_dt_bias,
                               float* d_state,
                               float* d_out,
                               uint32_t seq_len,
                               uint32_t n_keep,
                               uint32_t num_k_heads,
                               uint32_t num_v_heads,
                               uint32_t head_k_dim,
                               uint32_t head_v_dim,
                               bool use_qk_l2norm = true,
                               float l2_eps = 1e-6f,
                               void* stream = nullptr) noexcept;

// Kimi Delta Attention (KDA) per-channel exponential decay step (GLM-5.3).
// decay_log: [H, d_k] (<= 0 per K-channel), beta: [H], state: [H, d_k, d_v].
int launch_kda_step_f32(const float* d_q,
                        const float* d_k,
                        const float* d_v,
                        const float* d_decay_log,
                        const float* d_beta,
                        float* d_state,
                        float* d_out,
                        uint32_t num_heads,
                        uint32_t head_k_dim,
                        uint32_t head_v_dim,
                        void* stream = nullptr) noexcept;
#endif

// CPU FP32 golden reference for Kimi Delta Attention (per-channel decay).
void kda_step_ref_f32(const float* q,
                      const float* k,
                      const float* v,
                      const float* decay_log,
                      const float* beta,
                      float* state,
                      float* out,
                      uint32_t num_heads,
                      uint32_t head_k_dim,
                      uint32_t head_v_dim) noexcept;

#endif

} // namespace felsic::kernels
