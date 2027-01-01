// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

namespace felsic::kernels {

// ============================================================================
// MiniCPM-o 5.5 (qwen3_5_moe_text) - Full Attention + Partial Interleaved MRoPE
// Verified contract (openbmb/MiniCPM-o-5_5/config.json):
//   - 10 of 40 layers (period 4: layers 3, 7, 11, ..., 39)
//   - num_attention_heads   = 16 (H_q)
//   - num_key_value_heads   = 2  (H_kv, GQA ratio = 8:1)
//   - head_dim              = 256 (D)
//   - partial_rotary_factor = 0.25 -> rotary_dim = 64 (32 NeoX half-split pairs)
//   - mrope_interleaved     = true
//   - mrope_section         = [11, 11, 10] (T=11, H=11, W=10 -> 32 pairs)
//   - rope_theta            = 10,000,000.0
//   - attn_output_gate      = true -> out = attn_out * sigmoid(gate)
// ============================================================================

struct MRoPEConfig {
  uint32_t head_dim = 256;
  uint32_t rotary_dim = 64;   // head_dim * partial_rotary_factor (0.25 * 256 = 64)
  uint32_t section_t = 11;    // mrope_section[0] (informational; axis 0 T takes all non-H/W remainder pairs)
  uint32_t section_h = 11;    // mrope_section[1]
  uint32_t section_w = 10;    // mrope_section[2]
  float rope_theta = 10000000.0f;
  float rms_norm_eps = 1e-6f;
  // Use 1.0f for raw HF Qwen3_5MoeRMSNorm weights (output * (1 + w)),
  // or 0.0f for GGUF checkpoints where 1.0 has already been baked into weight.
  float norm_weight_offset = 1.0f;
};

// Fused per-head RMSNorm + Partial Interleaved MRoPE [11, 11, 10] on Q [T, H_q, D] and K [T, H_kv, D].
// pos_t, pos_h, pos_w: arrays of length T (if pos_h or pos_w is null, defaults to pos_t).
// Applies in-place or out-of-place cleanly (q_out may alias q_in, k_out may alias k_in).
void full_attn_qknorm_mrope_ref_f32(const float* q_in,
                                    const float* k_in,
                                    const float* q_norm_w,
                                    const float* k_norm_w,
                                    const int32_t* pos_t,
                                    const int32_t* pos_h,
                                    const int32_t* pos_w,
                                    float* q_out,
                                    float* k_out,
                                    uint32_t seq_len,
                                    uint32_t num_q_heads,
                                    uint32_t num_kv_heads,
                                    const MRoPEConfig& cfg = {}) noexcept;

// Single-token GQA decode attention (16 Q / 2 KV, head_dim=256) + optional sigmoid output gate.
// q:       [H_q, D]
// k_cache: [kv_len, H_kv, D]
// v_cache: [kv_len, H_kv, D]
// gate:    optional [H_q, D] (nullable; if non-null, out = attn_out * sigmoid(gate))
// out:     [H_q, D]
void full_attn_decode_gqa_ref_f32(const float* q,
                                  const float* k_cache,
                                  const float* v_cache,
                                  const float* gate,
                                  float* out,
                                  uint32_t kv_len,
                                  uint32_t num_q_heads,
                                  uint32_t num_kv_heads,
                                  uint32_t head_dim) noexcept;

// Multi-token causal GQA prefill attention + optional sigmoid output gate.
// q:       [seq_len, H_q, D]
// k_cache: [past_len + seq_len, H_kv, D]
// v_cache: [past_len + seq_len, H_kv, D]
// gate:    optional [seq_len, H_q, D] (nullable)
// out:     [seq_len, H_q, D]
void full_attn_prefill_gqa_ref_f32(const float* q,
                                   const float* k_cache,
                                   const float* v_cache,
                                   const float* gate,
                                   float* out,
                                   uint32_t seq_len,
                                   uint32_t past_len,
                                   uint32_t num_q_heads,
                                   uint32_t num_kv_heads,
                                   uint32_t head_dim) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// Zero-smem warp-vectorized per-head RMSNorm + Partial Interleaved MRoPE [11, 11, 10].
int launch_full_attn_qknorm_mrope_f32(const float* d_q_in,
                                      const float* d_k_in,
                                      const float* d_q_norm_w,
                                      const float* d_k_norm_w,
                                      const int32_t* d_pos_t,
                                      const int32_t* d_pos_h,
                                      const int32_t* d_pos_w,
                                      float* d_q_out,
                                      float* d_k_out,
                                      uint32_t seq_len,
                                      uint32_t num_q_heads,
                                      uint32_t num_kv_heads,
                                      const MRoPEConfig& cfg = {},
                                      void* stream = nullptr) noexcept;

// Workspace-free zero-smem warp-vectorized GQA decode (1 warp per Q-head, online softmax + gate).
// Note: d_out must not alias d_q, d_k_cache, d_v_cache, or d_gate.
int launch_full_attn_decode_gqa_f32(const float* d_q,
                                    const float* d_k_cache,
                                    const float* d_v_cache,
                                    const float* d_gate,
                                    float* d_out,
                                    uint32_t kv_len,
                                    uint32_t num_q_heads,
                                    uint32_t num_kv_heads,
                                    uint32_t head_dim,
                                    void* stream = nullptr) noexcept;

// Helper to size the scratch buffer (in floats) for Split-KV FlashDecoding:
// layout: num_q_heads * num_splits * (2 + head_dim) floats.
inline uint64_t full_attn_splitkv_scratch_floats(uint32_t num_q_heads,
                                                 uint32_t num_splits,
                                                 uint32_t head_dim) noexcept {
  return static_cast<uint64_t>(num_q_heads) * num_splits * (2ULL + head_dim);
}

// Zero-smem Split-KV FlashDecoding (saturates all SMs for long KV contexts).
// d_scratch must hold at least full_attn_splitkv_scratch_floats(H_q, num_splits, head_dim) floats.
// Fallback contract: if num_splits <= 1, d_scratch == nullptr, pointers are unaligned, or
// shape is outside the d256 GQA<=16 fast path, automatically dispatches to
// launch_full_attn_decode_gqa_f32. d_out must not alias inputs or d_scratch.
int launch_full_attn_decode_gqa_splitkv_f32(const float* d_q,
                                            const float* d_k_cache,
                                            const float* d_v_cache,
                                            const float* d_gate,
                                            float* d_scratch,
                                            float* d_out,
                                            uint32_t kv_len,
                                            uint32_t num_q_heads,
                                            uint32_t num_kv_heads,
                                            uint32_t head_dim,
                                            uint32_t num_splits = 4,
                                            void* stream = nullptr) noexcept;

// Zero-smem warp-vectorized causal GQA prefill (online softmax + optional sigmoid output gate).
// Note: d_out must not alias d_q, d_k_cache, d_v_cache, or d_gate.
int launch_full_attn_prefill_gqa_f32(const float* d_q,
                                     const float* d_k_cache,
                                     const float* d_v_cache,
                                     const float* d_gate,
                                     float* d_out,
                                     uint32_t seq_len,
                                     uint32_t past_len,
                                     uint32_t num_q_heads,
                                     uint32_t num_kv_heads,
                                     uint32_t head_dim,
                                     void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
