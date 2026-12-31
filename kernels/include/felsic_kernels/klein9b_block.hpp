// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include "felsic_kernels/klein9b_ops.hpp"

#include <cstdint>

namespace felsic::kernels {

struct Klein9BSingleBlockDesc {
  uint32_t seq_len = 0;    // Number of tokens (1 <= seq_len <= 65535)
  uint32_t hidden = 0;     // Model hidden dim (must be multiple of 32 for Q4_0 and equal heads * head_dim)
  uint32_t heads = 0;      // Attention heads (> 0)
  uint32_t head_dim = 0;   // Head dim (even, 1 <= head_dim <= 128)
  uint32_t mlp_hidden = 0; // SwiGLU intermediate dim (multiple of 32 for Q4_0)
  float eps = 1e-6f;
  float attn_scale = 0.0f; // If <= 0, defaults to 1.0f / sqrtf(head_dim)
};

// Parallel single-block weights (FLux.2 Klein 9B style):
//   y = x + gate * proj_out( concat(SDPA(QK-Norm+RoPE(Q,K), V), SwiGLU(gate_up(h))) )
// where h = AdaLN(x, shift, scale).
struct Klein9BSingleBlockWeights {
  const float* adaln_shift = nullptr;   // [hidden]
  const float* adaln_scale = nullptr;   // [hidden]
  const float* adaln_gate = nullptr;    // [hidden]

  const BlockQ4_0* w_qkv = nullptr;     // [3 * hidden, hidden]
  const BlockQ4_0* w_gate = nullptr;    // [mlp_hidden, hidden]
  const BlockQ4_0* w_up = nullptr;      // [mlp_hidden, hidden]
  const BlockQ4_0* w_out = nullptr;     // [hidden, hidden + mlp_hidden]

  const uint16_t* q_norm_bf16 = nullptr; // [head_dim]
  const uint16_t* k_norm_bf16 = nullptr; // [head_dim]

  const float* rope_cos = nullptr;       // [seq_len, head_dim / 2]
  const float* rope_sin = nullptr;       // [seq_len, head_dim / 2]
};

// Caller-supplied scratch workspace (zero internal allocations on the hot path).
struct Klein9BSingleBlockWorkspace {
  float* h_norm = nullptr;      // [seq_len * hidden]
  float* qkv = nullptr;         // [seq_len * 3 * hidden]
  float* q_buf = nullptr;       // [seq_len * hidden]
  float* k_buf = nullptr;       // [seq_len * hidden]
  float* q_rope = nullptr;      // [seq_len * hidden]
  float* k_rope = nullptr;      // [seq_len * hidden]
  float* v_buf = nullptr;       // [seq_len * hidden]
  float* attn_out = nullptr;    // [seq_len * hidden]
  float* mlp_gate = nullptr;    // [seq_len * mlp_hidden]
  float* mlp_up = nullptr;      // [seq_len * mlp_hidden]
  float* concat_buf = nullptr;  // [seq_len * (hidden + mlp_hidden)]
  float* proj_out = nullptr;    // [seq_len * hidden]
};

// CPU FP32 golden reference for a full Klein 9B single transformer block.
int klein9b_single_block_ref_f32(const Klein9BSingleBlockDesc& desc,
                                 const Klein9BSingleBlockWeights& w,
                                 const float* x_in,
                                 float* y_out,
                                 const Klein9BSingleBlockWorkspace& ws) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// Custom CUDA orchestrator for a full Klein 9B single transformer block (LICENSE-KERNELS).
// All pointers must be valid device pointers; d_y_out may alias d_x_in.
int launch_klein9b_single_block_f32(const Klein9BSingleBlockDesc& desc,
                                    const Klein9BSingleBlockWeights& d_w,
                                    const float* d_x_in,
                                    float* d_y_out,
                                    const Klein9BSingleBlockWorkspace& d_ws,
                                    void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
