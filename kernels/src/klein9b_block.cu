// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/klein9b_block.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

namespace felsic::kernels {

namespace {

bool validate_desc(const Klein9BSingleBlockDesc& d) noexcept {
  if (d.seq_len == 0 || d.seq_len > 65535u) return false;
  if (d.hidden == 0 || (d.hidden % kQk40) != 0) return false;
  if (d.heads == 0 || d.head_dim == 0 || d.head_dim > 128u || (d.head_dim % 2u) != 0) return false;
  if (static_cast<uint64_t>(d.heads) * d.head_dim != d.hidden) return false;
  constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
  if (static_cast<uint64_t>(d.hidden) * 3ULL > kMaxU32) return false;
  if (static_cast<uint64_t>(d.seq_len) * d.heads > kMaxU32) return false;
  if (d.mlp_hidden == 0 || (d.mlp_hidden % kQk40) != 0) return false;
  const uint64_t concat_dim = static_cast<uint64_t>(d.hidden) + d.mlp_hidden;
  if (concat_dim > kMaxU32 || (concat_dim % kQk40) != 0) return false;
  return true;
}

bool validate_ptrs(const Klein9BSingleBlockWeights& w,
                   const float* x_in,
                   float* y_out,
                   const Klein9BSingleBlockWorkspace& ws) noexcept {
  if (!x_in || !y_out) return false;
  if (!w.adaln_shift || !w.adaln_scale || !w.adaln_gate) return false;
  if (!w.w_qkv || !w.w_gate || !w.w_up || !w.w_out) return false;
  if (!w.q_norm_bf16 || !w.k_norm_bf16 || !w.rope_cos || !w.rope_sin) return false;
  if (!ws.h_norm || !ws.qkv || !ws.q_buf || !ws.k_buf || !ws.q_rope || !ws.k_rope ||
      !ws.v_buf || !ws.attn_out || !ws.mlp_gate || !ws.mlp_up || !ws.concat_buf || !ws.proj_out) {
    return false;
  }
  return true;
}

} // namespace

int klein9b_single_block_ref_f32(const Klein9BSingleBlockDesc& desc,
                                 const Klein9BSingleBlockWeights& w,
                                 const float* x_in,
                                 float* y_out,
                                 const Klein9BSingleBlockWorkspace& ws) noexcept {
  if (!validate_desc(desc) || !validate_ptrs(w, x_in, y_out, ws)) return -1;

  const uint32_t s = desc.seq_len;
  const uint32_t h = desc.hidden;
  const uint32_t m = desc.mlp_hidden;
  const uint32_t qkv_dim = 3u * h;
  const uint32_t concat_dim = h + m;
  const float scale = (desc.attn_scale > 0.0f) ? desc.attn_scale : (1.0f / std::sqrt(static_cast<float>(desc.head_dim)));

  adaln_modulate_ref_f32(x_in, w.adaln_shift, w.adaln_scale, ws.h_norm, s, h, desc.eps);
  q4_0_gemm_ref_f32(w.w_qkv, ws.h_norm, ws.qkv, s, qkv_dim, h);

  // Split interleaved QKV [s, 3*h] into contiguous [s, h] buffers
  for (uint32_t t = 0; t < s; ++t) {
    const float* src = ws.qkv + static_cast<size_t>(t) * qkv_dim;
    std::memcpy(ws.q_buf + static_cast<size_t>(t) * h, src, h * sizeof(float));
    std::memcpy(ws.k_buf + static_cast<size_t>(t) * h, src + h, h * sizeof(float));
    std::memcpy(ws.v_buf + static_cast<size_t>(t) * h, src + 2u * h, h * sizeof(float));
  }

  const uint32_t heads_total = s * desc.heads;
  qk_rmsnorm_bf16scale_ref_f32(ws.q_buf, w.q_norm_bf16, ws.q_buf, heads_total, desc.head_dim, desc.eps);
  qk_rmsnorm_bf16scale_ref_f32(ws.k_buf, w.k_norm_bf16, ws.k_buf, heads_total, desc.head_dim, desc.eps);

  rope_apply_ref_f32(ws.q_buf, w.rope_cos, w.rope_sin, ws.q_rope, s, desc.heads, desc.head_dim);
  rope_apply_ref_f32(ws.k_buf, w.rope_cos, w.rope_sin, ws.k_rope, s, desc.heads, desc.head_dim);

  sdpa_noncausal_ref_f32(ws.q_rope, ws.k_rope, ws.v_buf, ws.attn_out, s, desc.heads, desc.head_dim, scale);

  q4_0_gemm_ref_f32(w.w_gate, ws.h_norm, ws.mlp_gate, s, m, h);
  q4_0_gemm_ref_f32(w.w_up, ws.h_norm, ws.mlp_up, s, m, h);
  swiglu_fused_ref_f32(ws.mlp_gate, ws.mlp_up, ws.mlp_gate, static_cast<uint64_t>(s) * m);

  for (uint32_t t = 0; t < s; ++t) {
    float* dst = ws.concat_buf + static_cast<size_t>(t) * concat_dim;
    std::memcpy(dst, ws.attn_out + static_cast<size_t>(t) * h, h * sizeof(float));
    std::memcpy(dst + h, ws.mlp_gate + static_cast<size_t>(t) * m, m * sizeof(float));
  }

  q4_0_gemm_ref_f32(w.w_out, ws.concat_buf, ws.proj_out, s, h, concat_dim);

  for (uint32_t t = 0; t < s; ++t) {
    const size_t off = static_cast<size_t>(t) * h;
    for (uint32_t c = 0; c < h; ++c) {
      y_out[off + c] = x_in[off + c] + w.adaln_gate[c] * ws.proj_out[off + c];
    }
  }
  return 0;
}

#ifdef FELSIC_KERNELS_CUDA
namespace {

__global__ void split_qkv_kernel_f32(const float* __restrict__ qkv,
                                     float* __restrict__ q_out,
                                     float* __restrict__ k_out,
                                     float* __restrict__ v_out,
                                     uint32_t seq_len,
                                     uint32_t hidden) {
  const uint64_t total = static_cast<uint64_t>(seq_len) * hidden;
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const uint32_t t = static_cast<uint32_t>(idx / hidden);
  const uint32_t c = static_cast<uint32_t>(idx - static_cast<uint64_t>(t) * hidden);
  const uint64_t src_base = static_cast<uint64_t>(t) * (3ULL * hidden);
  q_out[idx] = qkv[src_base + c];
  k_out[idx] = qkv[src_base + hidden + c];
  v_out[idx] = qkv[src_base + 2ULL * hidden + c];
}

__global__ void concat_attn_mlp_kernel_f32(const float* __restrict__ attn,
                                           const float* __restrict__ mlp,
                                           float* __restrict__ out,
                                           uint32_t seq_len,
                                           uint32_t hidden,
                                           uint32_t mlp_hidden) {
  const uint32_t concat_dim = hidden + mlp_hidden;
  const uint64_t total = static_cast<uint64_t>(seq_len) * concat_dim;
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const uint32_t t = static_cast<uint32_t>(idx / concat_dim);
  const uint32_t c = static_cast<uint32_t>(idx - static_cast<uint64_t>(t) * concat_dim);
  if (c < hidden) {
    out[idx] = attn[static_cast<uint64_t>(t) * hidden + c];
  } else {
    out[idx] = mlp[static_cast<uint64_t>(t) * mlp_hidden + (c - hidden)];
  }
}

__global__ void gated_residual_add_kernel_f32(const float* x_in,
                                              const float* __restrict__ proj,
                                              const float* __restrict__ gate,
                                              float* y_out,
                                              uint32_t seq_len,
                                              uint32_t hidden) {
  const uint64_t total = static_cast<uint64_t>(seq_len) * hidden;
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const uint32_t c = static_cast<uint32_t>(idx % hidden);
  y_out[idx] = x_in[idx] + gate[c] * proj[idx];
}

} // namespace

int launch_klein9b_single_block_f32(const Klein9BSingleBlockDesc& desc,
                                    const Klein9BSingleBlockWeights& d_w,
                                    const float* d_x_in,
                                    float* d_y_out,
                                    const Klein9BSingleBlockWorkspace& d_ws,
                                    void* stream) noexcept {
  if (!validate_desc(desc) || !validate_ptrs(d_w, d_x_in, d_y_out, d_ws)) return -1;

  const uint32_t s = desc.seq_len;
  const uint32_t h = desc.hidden;
  const uint32_t m = desc.mlp_hidden;
  const uint32_t qkv_dim = 3u * h;
  const uint32_t concat_dim = h + m;
  const float scale = (desc.attn_scale > 0.0f) ? desc.attn_scale : (1.0f / std::sqrt(static_cast<float>(desc.head_dim)));
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

  if (launch_adaln_modulate_f32(d_x_in, d_w.adaln_shift, d_w.adaln_scale, d_ws.h_norm, s, h, desc.eps, stream) != 0) return -2;
  if (launch_q4_0_gemm_f32(d_w.w_qkv, d_ws.h_norm, d_ws.qkv, s, qkv_dim, h, stream) != 0) return -3;

  constexpr uint32_t kBlock = 256;
  const uint64_t sh_total = static_cast<uint64_t>(s) * h;
  const uint32_t sh_grid = static_cast<uint32_t>((sh_total + kBlock - 1) / kBlock);
  split_qkv_kernel_f32<<<sh_grid, kBlock, 0, cu_stream>>>(d_ws.qkv, d_ws.q_buf, d_ws.k_buf, d_ws.v_buf, s, h);
  if (cudaGetLastError() != cudaSuccess) return -4;

  const uint32_t heads_total = s * desc.heads;
  if (launch_qk_rmsnorm_bf16scale_f32(d_ws.q_buf, d_w.q_norm_bf16, d_ws.q_buf, heads_total, desc.head_dim, desc.eps, stream) != 0) return -5;
  if (launch_qk_rmsnorm_bf16scale_f32(d_ws.k_buf, d_w.k_norm_bf16, d_ws.k_buf, heads_total, desc.head_dim, desc.eps, stream) != 0) return -6;

  if (launch_rope_apply_f32(d_ws.q_buf, d_w.rope_cos, d_w.rope_sin, d_ws.q_rope, s, desc.heads, desc.head_dim, stream) != 0) return -7;
  if (launch_rope_apply_f32(d_ws.k_buf, d_w.rope_cos, d_w.rope_sin, d_ws.k_rope, s, desc.heads, desc.head_dim, stream) != 0) return -8;

  if (launch_sdpa_noncausal_f32(d_ws.q_rope, d_ws.k_rope, d_ws.v_buf, d_ws.attn_out, s, desc.heads, desc.head_dim, scale, stream) != 0) return -9;

  if (launch_q4_0_gemm_f32(d_w.w_gate, d_ws.h_norm, d_ws.mlp_gate, s, m, h, stream) != 0) return -10;
  if (launch_q4_0_gemm_f32(d_w.w_up, d_ws.h_norm, d_ws.mlp_up, s, m, h, stream) != 0) return -11;
  if (launch_swiglu_fused_f32(d_ws.mlp_gate, d_ws.mlp_up, d_ws.mlp_gate, static_cast<uint64_t>(s) * m, stream) != 0) return -12;

  const uint64_t concat_total = static_cast<uint64_t>(s) * concat_dim;
  const uint32_t concat_grid = static_cast<uint32_t>((concat_total + kBlock - 1) / kBlock);
  concat_attn_mlp_kernel_f32<<<concat_grid, kBlock, 0, cu_stream>>>(d_ws.attn_out, d_ws.mlp_gate, d_ws.concat_buf, s, h, m);
  if (cudaGetLastError() != cudaSuccess) return -13;

  if (launch_q4_0_gemm_f32(d_w.w_out, d_ws.concat_buf, d_ws.proj_out, s, h, concat_dim, stream) != 0) return -14;

  gated_residual_add_kernel_f32<<<sh_grid, kBlock, 0, cu_stream>>>(d_x_in, d_ws.proj_out, d_w.adaln_gate, d_y_out, s, h);
  if (cudaGetLastError() != cudaSuccess) return -15;

  return 0;
}
#endif

} // namespace felsic::kernels
