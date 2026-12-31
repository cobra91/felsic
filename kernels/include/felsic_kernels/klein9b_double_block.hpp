// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include "felsic_kernels/klein9b_ops.hpp"

#include <cstdint>

namespace felsic::kernels {

// Flux.2 Klein 9B dual-stream (image + text) transformer block descriptor.
struct Klein9BDoubleBlockDesc {
  uint32_t img_len = 0;    // Image token count (> 0)
  uint32_t txt_len = 0;    // Text token count (> 0; img_len + txt_len <= 65535)
  uint32_t hidden = 0;     // Model hidden dim (multiple of 32, equals heads * head_dim)
  uint32_t heads = 0;      // Attention heads (> 0)
  uint32_t head_dim = 0;   // Head dim (even, 2 <= head_dim <= 128)
  uint32_t mlp_hidden = 0; // SwiGLU intermediate dim (multiple of 32)
  float eps = 1e-6f;
  float attn_scale = 0.0f; // If <= 0, defaults to 1.0f / sqrtf(head_dim)
};

// Dual-stream weights (separate AdaLN, QKV, proj, and SwiGLU MLP for image & text streams).
struct Klein9BDoubleBlockWeights {
  // Image stream
  const float* img_shift = nullptr;      // [hidden]
  const float* img_scale = nullptr;      // [hidden]
  const float* img_gate = nullptr;       // [hidden]
  const BlockQ4_0* img_w_qkv = nullptr;  // [3 * hidden, hidden]
  const uint16_t* img_q_norm_bf16 = nullptr; // [head_dim]
  const uint16_t* img_k_norm_bf16 = nullptr; // [head_dim]
  const BlockQ4_0* img_w_proj = nullptr; // [hidden, hidden]
  const BlockQ4_0* img_w_gate = nullptr; // [mlp_hidden, hidden]
  const BlockQ4_0* img_w_up = nullptr;   // [mlp_hidden, hidden]
  const BlockQ4_0* img_w_down = nullptr; // [hidden, mlp_hidden]

  // Text stream
  const float* txt_shift = nullptr;      // [hidden]
  const float* txt_scale = nullptr;      // [hidden]
  const float* txt_gate = nullptr;       // [hidden]
  const BlockQ4_0* txt_w_qkv = nullptr;  // [3 * hidden, hidden]
  const uint16_t* txt_q_norm_bf16 = nullptr; // [head_dim]
  const uint16_t* txt_k_norm_bf16 = nullptr; // [head_dim]
  const BlockQ4_0* txt_w_proj = nullptr; // [hidden, hidden]
  const BlockQ4_0* txt_w_gate = nullptr; // [mlp_hidden, hidden]
  const BlockQ4_0* txt_w_up = nullptr;   // [mlp_hidden, hidden]
  const BlockQ4_0* txt_w_down = nullptr; // [hidden, mlp_hidden]

  // Joint RoPE tables for [txt_len + img_len] tokens
  const float* rope_cos = nullptr;       // [(txt_len + img_len), head_dim / 2]
  const float* rope_sin = nullptr;       // [(txt_len + img_len), head_dim / 2]
};

// Caller-supplied scratch workspace (zero internal allocations on hot path).
// Let S = img_len + txt_len.
struct Klein9BDoubleBlockWorkspace {
  float* img_norm = nullptr;     // [img_len * hidden]
  float* txt_norm = nullptr;     // [txt_len * hidden]
  float* img_qkv = nullptr;      // [img_len * 3 * hidden]
  float* txt_qkv = nullptr;      // [txt_len * 3 * hidden]
  float* joint_q = nullptr;      // [S * hidden]
  float* joint_k = nullptr;      // [S * hidden]
  float* joint_v = nullptr;      // [S * hidden]
  float* joint_qr = nullptr;     // [S * hidden]
  float* joint_kr = nullptr;     // [S * hidden]
  float* joint_attn = nullptr;   // [S * hidden]
  float* img_proj = nullptr;     // [img_len * hidden]
  float* txt_proj = nullptr;     // [txt_len * hidden]
  float* img_mlp_g = nullptr;    // [img_len * mlp_hidden]
  float* img_mlp_u = nullptr;    // [img_len * mlp_hidden]
  float* txt_mlp_g = nullptr;    // [txt_len * mlp_hidden]
  float* txt_mlp_u = nullptr;    // [txt_len * mlp_hidden]
};

// CPU FP32 golden reference for a full Klein 9B double block.
int klein9b_double_block_ref_f32(const Klein9BDoubleBlockDesc& desc,
                                 const Klein9BDoubleBlockWeights& w,
                                 const float* img_in,
                                 const float* txt_in,
                                 float* img_out,
                                 float* txt_out,
                                 const Klein9BDoubleBlockWorkspace& ws) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// Custom CUDA orchestrator for a full Klein 9B double block (LICENSE-KERNELS).
// img_out may alias img_in; txt_out may alias txt_in.
int launch_klein9b_double_block_f32(const Klein9BDoubleBlockDesc& desc,
                                    const Klein9BDoubleBlockWeights& d_w,
                                    const float* d_img_in,
                                    const float* d_txt_in,
                                    float* d_img_out,
                                    float* d_txt_out,
                                    const Klein9BDoubleBlockWorkspace& d_ws,
                                    void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
