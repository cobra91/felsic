// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/klein9b_double_block.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

namespace felsic::kernels {

namespace {

bool validate_desc(const Klein9BDoubleBlockDesc& d) noexcept {
  if (d.img_len == 0 || d.txt_len == 0) return false;
  const uint64_t total_len = static_cast<uint64_t>(d.img_len) + d.txt_len;
  if (total_len > 65535ULL) return false;
  if (d.hidden == 0 || (d.hidden % kQk40) != 0) return false;
  if (d.heads == 0 || d.head_dim == 0 || d.head_dim > 128u || (d.head_dim % 2u) != 0) return false;
  if (static_cast<uint64_t>(d.heads) * d.head_dim != d.hidden) return false;
  constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
  if (static_cast<uint64_t>(d.hidden) * 3ULL > kMaxU32) return false;
  if (total_len * d.heads > kMaxU32) return false;
  if (d.mlp_hidden == 0 || (d.mlp_hidden % kQk40) != 0) return false;
  return true;
}

bool validate_ptrs(const Klein9BDoubleBlockWeights& w,
                   const float* img_in,
                   const float* txt_in,
                   float* img_out,
                   float* txt_out,
                   const Klein9BDoubleBlockWorkspace& ws) noexcept {
  if (!img_in || !txt_in || !img_out || !txt_out) return false;
  if (!w.img_shift || !w.img_scale || !w.img_gate || !w.img_w_qkv ||
      !w.img_q_norm_bf16 || !w.img_k_norm_bf16 || !w.img_w_proj ||
      !w.img_w_gate || !w.img_w_up || !w.img_w_down) return false;
  if (!w.txt_shift || !w.txt_scale || !w.txt_gate || !w.txt_w_qkv ||
      !w.txt_q_norm_bf16 || !w.txt_k_norm_bf16 || !w.txt_w_proj ||
      !w.txt_w_gate || !w.txt_w_up || !w.txt_w_down) return false;
  if (!w.rope_cos || !w.rope_sin) return false;
  if (!ws.img_norm || !ws.txt_norm || !ws.img_qkv || !ws.txt_qkv ||
      !ws.joint_q || !ws.joint_k || !ws.joint_v || !ws.joint_qr || !ws.joint_kr ||
      !ws.joint_attn || !ws.img_proj || !ws.txt_proj ||
      !ws.img_mlp_g || !ws.img_mlp_u || !ws.txt_mlp_g || !ws.txt_mlp_u) return false;
  return true;
}

} // namespace

int klein9b_double_block_ref_f32(const Klein9BDoubleBlockDesc& desc,
                                 const Klein9BDoubleBlockWeights& w,
                                 const float* img_in,
                                 const float* txt_in,
                                 float* img_out,
                                 float* txt_out,
                                 const Klein9BDoubleBlockWorkspace& ws) noexcept {
  if (!validate_desc(desc) || !validate_ptrs(w, img_in, txt_in, img_out, txt_out, ws)) return -1;

  const uint32_t il = desc.img_len;
  const uint32_t tl = desc.txt_len;
  const uint32_t s = il + tl;
  const uint32_t h = desc.hidden;
  const uint32_t m = desc.mlp_hidden;
  const uint32_t qkv_dim = 3u * h;
  const float scale = (desc.attn_scale > 0.0f) ? desc.attn_scale : (1.0f / std::sqrt(static_cast<float>(desc.head_dim)));

  adaln_modulate_ref_f32(img_in, w.img_shift, w.img_scale, ws.img_norm, il, h, desc.eps);
  adaln_modulate_ref_f32(txt_in, w.txt_shift, w.txt_scale, ws.txt_norm, tl, h, desc.eps);

  q4_0_gemm_ref_f32(w.img_w_qkv, ws.img_norm, ws.img_qkv, il, qkv_dim, h);
  q4_0_gemm_ref_f32(w.txt_w_qkv, ws.txt_norm, ws.txt_qkv, tl, qkv_dim, h);

  // Concatenate [txt, img] into joint Q, K, V buffers
  for (uint32_t t = 0; t < tl; ++t) {
    const float* src = ws.txt_qkv + static_cast<size_t>(t) * qkv_dim;
    std::memcpy(ws.joint_q + static_cast<size_t>(t) * h, src, h * sizeof(float));
    std::memcpy(ws.joint_k + static_cast<size_t>(t) * h, src + h, h * sizeof(float));
    std::memcpy(ws.joint_v + static_cast<size_t>(t) * h, src + 2ULL * h, h * sizeof(float));
  }
  for (uint32_t t = 0; t < il; ++t) {
    const float* src = ws.img_qkv + static_cast<size_t>(t) * qkv_dim;
    std::memcpy(ws.joint_q + static_cast<size_t>(tl + t) * h, src, h * sizeof(float));
    std::memcpy(ws.joint_k + static_cast<size_t>(tl + t) * h, src + h, h * sizeof(float));
    std::memcpy(ws.joint_v + static_cast<size_t>(tl + t) * h, src + 2ULL * h, h * sizeof(float));
  }

  // Per-stream QK-RMSNorm (in-place on each slice of joint Q/K)
  qk_rmsnorm_bf16scale_ref_f32(ws.joint_q, w.txt_q_norm_bf16, ws.joint_q, tl * desc.heads, desc.head_dim, desc.eps);
  qk_rmsnorm_bf16scale_ref_f32(ws.joint_k, w.txt_k_norm_bf16, ws.joint_k, tl * desc.heads, desc.head_dim, desc.eps);
  const size_t img_off = static_cast<size_t>(tl) * h;
  qk_rmsnorm_bf16scale_ref_f32(ws.joint_q + img_off, w.img_q_norm_bf16, ws.joint_q + img_off, il * desc.heads, desc.head_dim, desc.eps);
  qk_rmsnorm_bf16scale_ref_f32(ws.joint_k + img_off, w.img_k_norm_bf16, ws.joint_k + img_off, il * desc.heads, desc.head_dim, desc.eps);

  rope_apply_ref_f32(ws.joint_q, w.rope_cos, w.rope_sin, ws.joint_qr, s, desc.heads, desc.head_dim);
  rope_apply_ref_f32(ws.joint_k, w.rope_cos, w.rope_sin, ws.joint_kr, s, desc.heads, desc.head_dim);

  sdpa_noncausal_ref_f32(ws.joint_qr, ws.joint_kr, ws.joint_v, ws.joint_attn, s, desc.heads, desc.head_dim, scale);

  // Per-stream output projection + SwiGLU MLP + gated residual
  q4_0_gemm_ref_f32(w.txt_w_proj, ws.joint_attn, ws.txt_proj, tl, h, h);
  q4_0_gemm_ref_f32(w.img_w_proj, ws.joint_attn + img_off, ws.img_proj, il, h, h);

  q4_0_gemm_ref_f32(w.txt_w_gate, ws.txt_norm, ws.txt_mlp_g, tl, m, h);
  q4_0_gemm_ref_f32(w.txt_w_up, ws.txt_norm, ws.txt_mlp_u, tl, m, h);
  swiglu_fused_ref_f32(ws.txt_mlp_g, ws.txt_mlp_u, ws.txt_mlp_g, static_cast<uint64_t>(tl) * m);
  q4_0_gemm_ref_f32(w.txt_w_down, ws.txt_mlp_g, ws.txt_norm, tl, h, m);

  q4_0_gemm_ref_f32(w.img_w_gate, ws.img_norm, ws.img_mlp_g, il, m, h);
  q4_0_gemm_ref_f32(w.img_w_up, ws.img_norm, ws.img_mlp_u, il, m, h);
  swiglu_fused_ref_f32(ws.img_mlp_g, ws.img_mlp_u, ws.img_mlp_g, static_cast<uint64_t>(il) * m);
  q4_0_gemm_ref_f32(w.img_w_down, ws.img_mlp_g, ws.img_norm, il, h, m);

  for (uint32_t t = 0; t < tl; ++t) {
    const size_t off = static_cast<size_t>(t) * h;
    for (uint32_t c = 0; c < h; ++c) {
      txt_out[off + c] = txt_in[off + c] + w.txt_gate[c] * (ws.txt_proj[off + c] + ws.txt_norm[off + c]);
    }
  }
  for (uint32_t t = 0; t < il; ++t) {
    const size_t off = static_cast<size_t>(t) * h;
    for (uint32_t c = 0; c < h; ++c) {
      img_out[off + c] = img_in[off + c] + w.img_gate[c] * (ws.img_proj[off + c] + ws.img_norm[off + c]);
    }
  }
  return 0;
}

#ifdef FELSIC_KERNELS_CUDA
namespace {

__global__ void split_qkv_to_joint_kernel_f32(const float* __restrict__ qkv,
                                              float* __restrict__ joint_q,
                                              float* __restrict__ joint_k,
                                              float* __restrict__ joint_v,
                                              uint32_t tokens,
                                              uint32_t dst_offset_tokens,
                                              uint32_t hidden) {
  const uint64_t total = static_cast<uint64_t>(tokens) * hidden;
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const uint32_t t = static_cast<uint32_t>(idx / hidden);
  const uint32_t c = static_cast<uint32_t>(idx - static_cast<uint64_t>(t) * hidden);
  const uint64_t src_base = static_cast<uint64_t>(t) * (3ULL * hidden);
  const uint64_t dst_idx = static_cast<uint64_t>(dst_offset_tokens + t) * hidden + c;
  joint_q[dst_idx] = qkv[src_base + c];
  joint_k[dst_idx] = qkv[src_base + hidden + c];
  joint_v[dst_idx] = qkv[src_base + 2ULL * hidden + c];
}

__global__ void dual_gated_residual_kernel_f32(const float* x_in,
                                               const float* __restrict__ proj,
                                               const float* __restrict__ mlp_out,
                                               const float* __restrict__ gate,
                                               float* y_out,
                                               uint32_t tokens,
                                               uint32_t hidden) {
  const uint64_t total = static_cast<uint64_t>(tokens) * hidden;
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const uint32_t c = static_cast<uint32_t>(idx % hidden);
  y_out[idx] = x_in[idx] + gate[c] * (proj[idx] + mlp_out[idx]);
}

} // namespace

int launch_klein9b_double_block_f32(const Klein9BDoubleBlockDesc& desc,
                                    const Klein9BDoubleBlockWeights& d_w,
                                    const float* d_img_in,
                                    const float* d_txt_in,
                                    float* d_img_out,
                                    float* d_txt_out,
                                    const Klein9BDoubleBlockWorkspace& d_ws,
                                    void* stream) noexcept {
  if (!validate_desc(desc) || !validate_ptrs(d_w, d_img_in, d_txt_in, d_img_out, d_txt_out, d_ws)) return -1;

  const uint32_t il = desc.img_len;
  const uint32_t tl = desc.txt_len;
  const uint32_t s = il + tl;
  const uint32_t h = desc.hidden;
  const uint32_t m = desc.mlp_hidden;
  const uint32_t qkv_dim = 3u * h;
  const float scale = (desc.attn_scale > 0.0f) ? desc.attn_scale : (1.0f / std::sqrt(static_cast<float>(desc.head_dim)));
  cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
  constexpr uint32_t kBlock = 256;

  if (launch_adaln_modulate_f32(d_img_in, d_w.img_shift, d_w.img_scale, d_ws.img_norm, il, h, desc.eps, stream) != 0) return -2;
  if (launch_adaln_modulate_f32(d_txt_in, d_w.txt_shift, d_w.txt_scale, d_ws.txt_norm, tl, h, desc.eps, stream) != 0) return -3;

  if (launch_q4_0_gemm_f32(d_w.img_w_qkv, d_ws.img_norm, d_ws.img_qkv, il, qkv_dim, h, stream) != 0) return -4;
  if (launch_q4_0_gemm_f32(d_w.txt_w_qkv, d_ws.txt_norm, d_ws.txt_qkv, tl, qkv_dim, h, stream) != 0) return -5;

  const uint32_t txt_grid = static_cast<uint32_t>((static_cast<uint64_t>(tl) * h + kBlock - 1) / kBlock);
  const uint32_t img_grid = static_cast<uint32_t>((static_cast<uint64_t>(il) * h + kBlock - 1) / kBlock);
  split_qkv_to_joint_kernel_f32<<<txt_grid, kBlock, 0, cu_stream>>>(d_ws.txt_qkv, d_ws.joint_q, d_ws.joint_k, d_ws.joint_v, tl, 0, h);
  if (cudaGetLastError() != cudaSuccess) return -6;
  split_qkv_to_joint_kernel_f32<<<img_grid, kBlock, 0, cu_stream>>>(d_ws.img_qkv, d_ws.joint_q, d_ws.joint_k, d_ws.joint_v, il, tl, h);
  if (cudaGetLastError() != cudaSuccess) return -7;

  const size_t img_off = static_cast<size_t>(tl) * h;
  if (launch_qk_rmsnorm_bf16scale_f32(d_ws.joint_q, d_w.txt_q_norm_bf16, d_ws.joint_q, tl * desc.heads, desc.head_dim, desc.eps, stream) != 0) return -8;
  if (launch_qk_rmsnorm_bf16scale_f32(d_ws.joint_k, d_w.txt_k_norm_bf16, d_ws.joint_k, tl * desc.heads, desc.head_dim, desc.eps, stream) != 0) return -9;
  if (launch_qk_rmsnorm_bf16scale_f32(d_ws.joint_q + img_off, d_w.img_q_norm_bf16, d_ws.joint_q + img_off, il * desc.heads, desc.head_dim, desc.eps, stream) != 0) return -10;
  if (launch_qk_rmsnorm_bf16scale_f32(d_ws.joint_k + img_off, d_w.img_k_norm_bf16, d_ws.joint_k + img_off, il * desc.heads, desc.head_dim, desc.eps, stream) != 0) return -11;

  if (launch_rope_apply_f32(d_ws.joint_q, d_w.rope_cos, d_w.rope_sin, d_ws.joint_qr, s, desc.heads, desc.head_dim, stream) != 0) return -12;
  if (launch_rope_apply_f32(d_ws.joint_k, d_w.rope_cos, d_w.rope_sin, d_ws.joint_kr, s, desc.heads, desc.head_dim, stream) != 0) return -13;

  if (launch_sdpa_noncausal_f32(d_ws.joint_qr, d_ws.joint_kr, d_ws.joint_v, d_ws.joint_attn, s, desc.heads, desc.head_dim, scale, stream) != 0) return -14;

  if (launch_q4_0_gemm_f32(d_w.txt_w_proj, d_ws.joint_attn, d_ws.txt_proj, tl, h, h, stream) != 0) return -15;
  if (launch_q4_0_gemm_f32(d_w.img_w_proj, d_ws.joint_attn + img_off, d_ws.img_proj, il, h, h, stream) != 0) return -16;

  if (launch_q4_0_gemm_f32(d_w.txt_w_gate, d_ws.txt_norm, d_ws.txt_mlp_g, tl, m, h, stream) != 0) return -17;
  if (launch_q4_0_gemm_f32(d_w.txt_w_up, d_ws.txt_norm, d_ws.txt_mlp_u, tl, m, h, stream) != 0) return -18;
  if (launch_swiglu_fused_f32(d_ws.txt_mlp_g, d_ws.txt_mlp_u, d_ws.txt_mlp_g, static_cast<uint64_t>(tl) * m, stream) != 0) return -19;
  if (launch_q4_0_gemm_f32(d_w.txt_w_down, d_ws.txt_mlp_g, d_ws.txt_norm, tl, h, m, stream) != 0) return -20;

  if (launch_q4_0_gemm_f32(d_w.img_w_gate, d_ws.img_norm, d_ws.img_mlp_g, il, m, h, stream) != 0) return -21;
  if (launch_q4_0_gemm_f32(d_w.img_w_up, d_ws.img_norm, d_ws.img_mlp_u, il, m, h, stream) != 0) return -22;
  if (launch_swiglu_fused_f32(d_ws.img_mlp_g, d_ws.img_mlp_u, d_ws.img_mlp_g, static_cast<uint64_t>(il) * m, stream) != 0) return -23;
  if (launch_q4_0_gemm_f32(d_w.img_w_down, d_ws.img_mlp_g, d_ws.img_norm, il, h, m, stream) != 0) return -24;

  dual_gated_residual_kernel_f32<<<txt_grid, kBlock, 0, cu_stream>>>(d_txt_in, d_ws.txt_proj, d_ws.txt_norm, d_w.txt_gate, d_txt_out, tl, h);
  if (cudaGetLastError() != cudaSuccess) return -25;
  dual_gated_residual_kernel_f32<<<img_grid, kBlock, 0, cu_stream>>>(d_img_in, d_ws.img_proj, d_ws.img_norm, d_w.img_gate, d_img_out, il, h);
  if (cudaGetLastError() != cudaSuccess) return -26;

  return 0;
}
#endif

} // namespace felsic::kernels
