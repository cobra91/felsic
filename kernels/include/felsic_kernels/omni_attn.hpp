// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

namespace felsic::kernels {

// MiniCPM-o 5.5 Full Attention (10L): MRoPE partial rotary apply.
// x, y: [tokens, heads, head_dim] row-major (y may alias x).
// inv_freq: [rotary_pairs] where rotary_pairs = s0 + s1 + s2 (32 for [11, 11, 10], rotary_dim = 64).
// pos_t, pos_h, pos_w: [tokens] position indices for temporal / height / width axes.
// Elements in [2 * rotary_pairs, head_dim) are copied unchanged.
struct MropeDesc {
  uint32_t tokens = 0;
  uint32_t heads = 0;
  uint32_t head_dim = 0;     // 256 for MiniCPM-o 5.5
  uint32_t s0 = 11;          // temporal pairs
  uint32_t s1 = 11;          // height pairs
  uint32_t s2 = 10;          // width pairs
};

int mrope_partial_apply_ref_f32(const MropeDesc& desc,
                                const float* x,
                                const float* inv_freq,
                                const int32_t* pos_t,
                                const int32_t* pos_h,
                                const int32_t* pos_w,
                                float* y) noexcept;

// MiniCPM-o 5.5 Linear Attention (30L): Gated DeltaNet (GDN) single-step decode recurrence.
// State layout: S [num_v_heads, v_dim, k_dim] row-major (updated in-place).
// q, k: [num_k_heads, k_dim] (mapped to value heads via vh / (num_v_heads / num_k_heads)).
// v:    [num_v_heads, v_dim]
// decay, beta: [num_v_heads] (scalar per value head: S = decay * S + (beta * (v - S @ k)) * k^T)
// out:  [num_v_heads, v_dim] (out = S @ q)
struct GdnStepDesc {
  uint32_t num_k_heads = 16;
  uint32_t num_v_heads = 32; // must be a positive multiple of num_k_heads
  uint32_t k_dim = 128;      // must be a positive multiple of 32 for warp-vectorized decode
  uint32_t v_dim = 128;
};

int gdn_recurrence_step_ref_f32(const GdnStepDesc& desc,
                                float* state,
                                const float* q,
                                const float* k,
                                const float* v,
                                const float* decay,
                                const float* beta,
                                float* out) noexcept;

#ifdef FELSIC_KERNELS_CUDA
int launch_mrope_partial_apply_f32(const MropeDesc& desc,
                                   const float* d_x,
                                   const float* d_inv_freq,
                                   const int32_t* d_pos_t,
                                   const int32_t* d_pos_h,
                                   const int32_t* d_pos_w,
                                   float* d_y,
                                   void* stream = nullptr) noexcept;

// Zero-smem warp-vectorized GDN decode recurrence step (1 warp per (v_head, v_row)).
int launch_gdn_recurrence_step_f32(const GdnStepDesc& desc,
                                   float* d_state,
                                   const float* d_q,
                                   const float* d_k,
                                   const float* d_v,
                                   const float* d_decay,
                                   const float* d_beta,
                                   float* d_out,
                                   void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
