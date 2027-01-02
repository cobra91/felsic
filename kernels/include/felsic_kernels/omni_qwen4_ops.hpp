// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

namespace felsic::kernels {

// Dynamic selectable KV cache storage precision for Qwen4 / Agnes 3.1 Flash full-attention layers.
// Per token, per layer (2 KV heads x 256 head_dim = 512 elements, 16 groups of 32):
//   FP32: 2048 B | FP16: 1024 B | Q8_0: 576 B | Q5_0: 384 B | Q4_0: 320 B
enum class Qwen4KvType : uint8_t {
  FP32 = 0,
  FP16 = 1,
  Q8_0 = 2,
  Q5_0 = 3,
  Q4_0 = 4,
};

constexpr uint64_t qwen4_kv_bytes_per_token(Qwen4KvType kv_type) noexcept {
  switch (kv_type) {
    case Qwen4KvType::FP32: return 512ULL * 4ULL;  // 2048 B
    case Qwen4KvType::FP16: return 512ULL * 2ULL;  // 1024 B
    case Qwen4KvType::Q8_0: return 16ULL * 36ULL;  //  576 B (2B f16 scale + 2B pad + 32B int8)
    case Qwen4KvType::Q5_0: return 16ULL * 24ULL;  //  384 B (2B f16 scale + 2B pad + 4B qh + 16B qs)
    case Qwen4KvType::Q4_0: return 16ULL * 20ULL;  //  320 B (2B f16 scale + 2B pad + 16B qs)
    default:                return 512ULL * 4ULL;
  }
}

// Qwen4 / Agnes 3.1 Flash Hyper-Connections & hybrid attention CUDA primitives (LICENSE-KERNELS).
#ifdef FELSIC_KERNELS_CUDA

// Quantized / dynamic-precision full-attention step (scalar pos & device-pointer dpos).
// attn_budget: 0 = exact full attention; > 0 (e.g. 2048) = exact full attention up to attn_budget,
// then content-aware sparse page indexer (sinks + top-scored 64-tok pages + local window).
int launch_qwen4_attn_step_kv(const float* d_q_gate,
                              const float* d_k,
                              const float* d_v,
                              const float* d_q_norm,
                              const float* d_k_norm,
                              void* d_k_cache,
                              void* d_v_cache,
                              float* d_out,
                              uint32_t pos,
                              uint32_t max_seq,
                              Qwen4KvType kv_type,
                              float rope_freq_base = 10000000.0f,
                              float rms_eps = 1e-6f,
                              void* stream = nullptr,
                              uint32_t attn_budget = 0u) noexcept;

int launch_qwen4_attn_step_dpos_kv(const float* d_q_gate,
                                   const float* d_k,
                                   const float* d_v,
                                   const float* d_q_norm,
                                   const float* d_k_norm,
                                   void* d_k_cache,
                                   void* d_v_cache,
                                   float* d_out,
                                   const uint32_t* d_pos,
                                   uint32_t max_seq,
                                   Qwen4KvType kv_type,
                                   float rope_freq_base = 10000000.0f,
                                   float rms_eps = 1e-6f,
                                   void* stream = nullptr,
                                   uint32_t attn_budget = 0u) noexcept;

// Batched causal full-attention prefill for m_tokens contiguous positions (d_pos[0..m_tokens-1]).
// Replaces m_tokens sequential launch_qwen4_attn_step_dpos_kv calls with 2 parallel grid launches!
int launch_qwen4_attn_prefill_kv(const float* d_q_gate,
                                 const float* d_k,
                                 const float* d_v,
                                 const float* d_q_norm,
                                 const float* d_k_norm,
                                 void* d_k_cache,
                                 void* d_v_cache,
                                 float* d_out,
                                 const uint32_t* d_pos,
                                 uint32_t m_tokens,
                                 uint32_t max_seq,
                                 Qwen4KvType kv_type,
                                 float rope_freq_base = 10000000.0f,
                                 float rms_eps = 1e-6f,
                                 void* stream = nullptr,
                                 uint32_t attn_budget = 0u) noexcept;

// Per-stream RMSNorm on H[4, D]: N[s, d] = w[s, d] * H[s, d] / sqrt(mean(H[s, :]^2) + eps).
// NOTE: GGUF weights already encode (1 + w), so multiply directly by w.
int launch_hc_norm_streams_f32(const float* d_H, const float* d_w, float* d_N,
                               uint32_t streams, uint32_t dim, float eps = 1e-6f,
                               void* stream = nullptr) noexcept;

// Residual inject: H[s, d] += inject[s] * y[d] (optional + y2_gate * y2[d]).
int launch_hc_inject_add_f32(float* d_H, const float* d_inject,
                             const float* d_y, const float* d_y2, const float* d_y2_gate,
                             uint32_t streams, uint32_t dim, void* stream = nullptr) noexcept;

// low[i] = silu(down_out[i] * 0.25f) for i in [0, rank);
// if d_inject != nullptr: inject[s] = 2.0f * sigmoid(down_out[rank + s] * 0.25f) for s in [0, streams).
int launch_hc_low_and_inject_f32(const float* d_down_out, float* d_low, float* d_inject,
                                 uint32_t rank, uint32_t streams, void* stream = nullptr) noexcept;

// x[d] = (1/streams) * sum_{s=0..streams-1} sigmoid(up_out[s, d]) * N[s, d].
int launch_hc_mix_f32(const float* d_up_out, const float* d_N, float* d_x,
                      uint32_t streams, uint32_t dim, void* stream = nullptr) noexcept;

// Vector add scaled: dst[i] += scale * src[i] (if d_scale != nullptr uses *d_scale, else scalar scale).
int launch_vec_add_scaled_f32(float* d_dst, const float* d_src, float scale, const float* d_scale,
                              uint32_t n, void* stream = nullptr) noexcept;

// Exact single-token GDN step (Qwen4 / Agnes 3.1 Flash):
//   qkv_gate [12288]: q[0..2047], k[2048..4095], v[4096..8191], z[8192..12287]
//   beta_alpha [64]:  beta[0..31], alpha[32..63]
//   conv_state [4, 8192]: ring/shift buffer updated in-place (oldest at 0, newest at 3)
//   conv_w [8192, 4]: oldest tap at 0, newest at 3
//   state [32, 128, 128]: row-major [v_head, v_dim, k_dim] updated in-place
//   Value head vh uses key head kh = vh % 16.
int launch_gdn_qwen4_step_f32(const float* d_qkv_gate,
                              const float* d_beta_alpha,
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

// Chunked parallel GDN prefill (1 launch conv1d+SiLU for all M tokens + 1 persistent recurrence launch
// keeping the [128x128] state hot in GPU L2/SMEM with zero per-token launch overhead).
int launch_gdn_qwen4_prefill_chunked_f32(const float* d_qkv_gate,
                                         const float* d_beta_alpha,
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

// Exact single-token Qwen4 / Agnes 3.1 Flash Full Attention (GQA 16:2, head_dim=256, NEOX partial RoPE 64/256).
//   q_gate [8192]: per head h (0..15): q[h*512 .. h*512+255], gate[h*512+256 .. h*512+511]
//   k [512], v [512]: 2 KV heads x 256
//   k_cache, v_cache: [max_seq, 512]
//   out [4096]: gated attention output (16 * 256)
int launch_qwen4_attn_step_f32(const float* d_q_gate,
                               const float* d_k,
                               const float* d_v,
                               const float* d_q_norm,
                               const float* d_k_norm,
                               float* d_k_cache,
                               float* d_v_cache,
                               float* d_out,
                               uint32_t pos,
                               uint32_t max_seq,
                               float rope_freq_base = 10000000.0f,
                               float rms_eps = 1e-6f,
                               void* stream = nullptr) noexcept;

// Device-pointer position variants (CUDA Graph-capturable: zero re-capture per token!).
int launch_qwen4_attn_step_dpos_f32(const float* d_q_gate,
                                    const float* d_k,
                                    const float* d_v,
                                    const float* d_q_norm,
                                    const float* d_k_norm,
                                    float* d_k_cache,
                                    float* d_v_cache,
                                    float* d_out,
                                    const uint32_t* d_pos,
                                    uint32_t max_seq,
                                    float rope_freq_base = 10000000.0f,
                                    float rms_eps = 1e-6f,
                                    void* stream = nullptr) noexcept;

int launch_ple_mix_dpos_f32(float* d_H,
                            const float* d_ple_key,
                            const float* d_ple_val,
                            const float* d_norm_key,
                            const float* d_norm_query,
                            const float* d_norm_conv,
                            const float* d_conv_w,
                            float* d_b_hist,
                            const uint32_t* d_pos,
                            float rms_eps = 1e-6f,
                            void* stream = nullptr) noexcept;

// Exact PLE N-gram fusion at blk.1:
//   d_ple_key [8192], d_ple_val [2048], d_H [8192] (updated in-place),
//   d_norm_key [8192], d_norm_query [8192], d_norm_conv [8192], d_conv_w [8192, 4] (t-9, t-6, t-3, t),
//   d_b_hist [10, 8192] (ring buffer of last 10 B vectors; reads t-9, t-6, t-3, t).
int launch_ple_mix_f32(float* d_H,
                       const float* d_ple_key,
                       const float* d_ple_val,
                       const float* d_norm_key,
                       const float* d_norm_query,
                       const float* d_norm_conv,
                       const float* d_conv_w,
                       float* d_b_hist,
                       uint32_t pos,
                       float rms_eps = 1e-6f,
                       void* stream = nullptr) noexcept;

// GPU greedy argmax over FP32 logits[n]. Writes winning index to *d_out_idx.
// When caller-owned d_work_vals / d_work_idxs (work_cap >= 128) are provided, uses a fast
// 2-stage 128-block -> 1-block reduction; otherwise falls back to a race-free 1-block kernel.
int launch_argmax_f32(const float* d_logits, uint32_t n, int32_t* d_out_idx,
                      void* stream = nullptr,
                      float* d_work_vals = nullptr,
                      int32_t* d_work_idxs = nullptr,
                      uint32_t work_cap = 0) noexcept;

// Applies sigmoid in-place: x[i] = 1 / (1 + exp(-x[i])).
int launch_sigmoid_scalar_f32(float* d_x, void* stream = nullptr) noexcept;

// Batched M-token Hyper-Connections helpers (eliminates (M-1)*5*2*48 serial CUDA Graph nodes!).
int launch_hc_norm_streams_batch_f32(const float* d_H, const float* d_w, float* d_N,
                                     uint32_t m_tokens, uint32_t streams, uint32_t dim,
                                     float eps = 1e-6f, void* stream = nullptr) noexcept;
int launch_hc_low_and_inject_batch_f32(const float* d_down_out, float* d_low, float* d_inject,
                                       uint32_t m_tokens, uint32_t rank, uint32_t streams,
                                       void* stream = nullptr) noexcept;
int launch_hc_mix_batch_f32(const float* d_up_out, const float* d_N, float* d_x,
                            uint32_t m_tokens, uint32_t streams, uint32_t dim,
                            void* stream = nullptr) noexcept;
int launch_hc_inject_add_batch_f32(float* d_H, const float* d_inject,
                                   const float* d_y, const float* d_y2, const float* d_y2_gate,
                                   uint32_t m_tokens, uint32_t streams, uint32_t dim,
                                   void* stream = nullptr) noexcept;
int launch_hc_inject_add_and_norm_batch_f32(float* d_H, const float* d_inject,
                                            const float* d_y, const float* d_norm_w, float* d_N,
                                            uint32_t m_tokens, uint32_t streams, uint32_t dim,
                                            float eps = 1e-6f, void* stream = nullptr) noexcept;
// Batched F32 router [num_experts, hidden] + shexp_gate_inp [1, hidden] + sigmoid in ONE launch!
int launch_qwen4_router_shexp_gate_batch_f32(const float* d_router_f32,
                                             const float* d_shexp_gate_inp_f32,
                                             const float* d_x,
                                             float* d_router_logits,
                                             float* d_shexp_gate_out,
                                             uint32_t m_tokens,
                                             uint32_t num_experts,
                                             uint32_t hidden,
                                             void* stream = nullptr) noexcept;

#endif

} // namespace felsic::kernels
