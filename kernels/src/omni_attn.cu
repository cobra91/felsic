// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_attn.hpp"

#include <cmath>
#include <cstdint>
#include <limits>

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

namespace felsic::kernels {

namespace {

bool validate_mrope(const MropeDesc& d) noexcept {
  if (d.tokens == 0 || d.heads == 0 || d.head_dim == 0) return false;
  const uint64_t pairs = static_cast<uint64_t>(d.s0) + d.s1 + d.s2;
  if (pairs == 0 || pairs * 2ULL > d.head_dim) return false;
  constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
  if (static_cast<uint64_t>(d.tokens) * d.heads > kMaxU32) return false;
  return true;
}

bool validate_gdn(const GdnStepDesc& d) noexcept {
  if (d.num_k_heads == 0 || d.num_v_heads == 0) return false;
  if ((d.num_v_heads % d.num_k_heads) != 0) return false;
  if (d.k_dim == 0 || (d.k_dim % 32u) != 0) return false;
  if (d.v_dim == 0) return false;
  constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
  if (static_cast<uint64_t>(d.num_v_heads) * d.v_dim > kMaxU32) return false;
  return true;
}

} // namespace

int mrope_partial_apply_ref_f32(const MropeDesc& desc,
                                const float* x,
                                const float* inv_freq,
                                const int32_t* pos_t,
                                const int32_t* pos_h,
                                const int32_t* pos_w,
                                float* y) noexcept {
  if (!validate_mrope(desc) || !x || !inv_freq || !pos_t || !pos_h || !pos_w || !y) return -1;

  const uint32_t rotary_pairs = desc.s0 + desc.s1 + desc.s2;
  const uint32_t rotary_dim = rotary_pairs * 2u;
  const uint32_t s01 = desc.s0 + desc.s1;

  for (uint32_t t = 0; t < desc.tokens; ++t) {
    const int32_t pt = pos_t[t];
    const int32_t ph = pos_h[t];
    const int32_t pw = pos_w[t];
    for (uint32_t h = 0; h < desc.heads; ++h) {
      const size_t base = (static_cast<size_t>(t) * desc.heads + h) * desc.head_dim;
      for (uint32_t p = 0; p < rotary_pairs; ++p) {
        const int32_t pos = (p < desc.s0) ? pt : ((p < s01) ? ph : pw);
        const float angle = static_cast<float>(pos) * inv_freq[p];
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x0 = x[base + 2u * p];
        const float x1 = x[base + 2u * p + 1u];
        y[base + 2u * p] = x0 * c - x1 * s;
        y[base + 2u * p + 1u] = x0 * s + x1 * c;
      }
      for (uint32_t d = rotary_dim; d < desc.head_dim; ++d) {
        y[base + d] = x[base + d];
      }
    }
  }
  return 0;
}

int gdn_recurrence_step_ref_f32(const GdnStepDesc& desc,
                                float* state,
                                const float* q,
                                const float* k,
                                const float* v,
                                const float* decay,
                                const float* beta,
                                float* out) noexcept {
  if (!validate_gdn(desc) || !state || !q || !k || !v || !decay || !beta || !out) return -1;

  const uint32_t group = desc.num_v_heads / desc.num_k_heads;
  for (uint32_t vh = 0; vh < desc.num_v_heads; ++vh) {
    const uint32_t kh = vh / group;
    const float g = decay[vh];
    const float b = beta[vh];
    const float* k_ptr = k + static_cast<size_t>(kh) * desc.k_dim;
    const float* q_ptr = q + static_cast<size_t>(kh) * desc.k_dim;

    for (uint32_t vr = 0; vr < desc.v_dim; ++vr) {
      float* s_row = state + (static_cast<size_t>(vh) * desc.v_dim + vr) * desc.k_dim;
      float kv_dot = 0.0f;
      for (uint32_t kd = 0; kd < desc.k_dim; ++kd) {
        const float s_decayed = s_row[kd] * g;
        s_row[kd] = s_decayed;
        kv_dot += s_decayed * k_ptr[kd];
      }
      const float delta = (v[static_cast<size_t>(vh) * desc.v_dim + vr] - kv_dot) * b;
      float q_dot = 0.0f;
      for (uint32_t kd = 0; kd < desc.k_dim; ++kd) {
        const float s_new = s_row[kd] + delta * k_ptr[kd];
        s_row[kd] = s_new;
        q_dot += s_new * q_ptr[kd];
      }
      out[static_cast<size_t>(vh) * desc.v_dim + vr] = q_dot;
    }
  }
  return 0;
}

#ifdef FELSIC_KERNELS_CUDA
namespace {

__global__ void mrope_partial_apply_kernel_f32(const float* x,
                                               const float* __restrict__ inv_freq,
                                               const int32_t* __restrict__ pos_t,
                                               const int32_t* __restrict__ pos_h,
                                               const int32_t* __restrict__ pos_w,
                                               float* y,
                                               uint32_t tokens,
                                               uint32_t heads,
                                               uint32_t head_dim,
                                               uint32_t s0,
                                               uint32_t s01,
                                               uint32_t rotary_pairs) {
  const uint32_t row = blockIdx.x;
  const uint32_t total_rows = tokens * heads;
  if (row >= total_rows) return;
  const uint32_t t = row / heads;
  const uint64_t base = static_cast<uint64_t>(row) * head_dim;
  const uint32_t rotary_dim = rotary_pairs * 2u;

  for (uint32_t p = threadIdx.x; p < rotary_pairs; p += blockDim.x) {
    const int32_t pos = (p < s0) ? pos_t[t] : ((p < s01) ? pos_h[t] : pos_w[t]);
    const float angle = static_cast<float>(pos) * inv_freq[p];
    float s = 0.0f;
    float c = 0.0f;
    sincosf(angle, &s, &c);
    const float x0 = x[base + 2u * p];
    const float x1 = x[base + 2u * p + 1u];
    y[base + 2u * p] = x0 * c - x1 * s;
    y[base + 2u * p + 1u] = x0 * s + x1 * c;
  }
  for (uint32_t d = rotary_dim + threadIdx.x; d < head_dim; d += blockDim.x) {
    y[base + d] = x[base + d];
  }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

// Zero-smem warp-vectorized GDN decode recurrence: 1 warp per (v_head, v_row).
__global__ void gdn_recurrence_step_warp_kernel_f32(float* __restrict__ state,
                                                    const float* __restrict__ q,
                                                    const float* __restrict__ k,
                                                    const float* __restrict__ v,
                                                    const float* __restrict__ decay,
                                                    const float* __restrict__ beta,
                                                    float* __restrict__ out,
                                                    uint32_t num_v_heads,
                                                    uint32_t group,
                                                    uint32_t k_dim,
                                                    uint32_t v_dim) {
  const uint32_t warps_per_block = blockDim.x / 32u;
  const uint32_t warp_in_block = threadIdx.x / 32u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * warps_per_block + warp_in_block;
  const uint32_t total_rows = num_v_heads * v_dim;
  if (row >= total_rows) return;

  const uint32_t vh = row / v_dim;
  const uint32_t kh = vh / group;
  const float g = decay[vh];
  const float b = beta[vh];

  float* s_row = state + static_cast<uint64_t>(row) * k_dim;
  const float* k_ptr = k + static_cast<uint64_t>(kh) * k_dim;
  const float* q_ptr = q + static_cast<uint64_t>(kh) * k_dim;

  // Phase 1: decay state & compute dot(S_decayed, k)
  float kv_acc = 0.0f;
  for (uint32_t kd = lane; kd < k_dim; kd += 32u) {
    const float s_dec = s_row[kd] * g;
    kv_acc += s_dec * k_ptr[kd];
  }
  const float kv_dot = __shfl_sync(0xFFFFFFFFu, warp_reduce_sum(kv_acc), 0);
  const float delta = (v[row] - kv_dot) * b;

  // Phase 2: rank-1 delta update & compute out = dot(S_new, q)
  float q_acc = 0.0f;
  for (uint32_t kd = lane; kd < k_dim; kd += 32u) {
    const float k_val = k_ptr[kd];
    const float s_new = s_row[kd] * g + delta * k_val;
    s_row[kd] = s_new;
    q_acc += s_new * q_ptr[kd];
  }
  const float q_dot = warp_reduce_sum(q_acc);
  if (lane == 0u) {
    out[row] = q_dot;
  }
}

} // namespace

int launch_mrope_partial_apply_f32(const MropeDesc& desc,
                                   const float* d_x,
                                   const float* d_inv_freq,
                                   const int32_t* d_pos_t,
                                   const int32_t* d_pos_h,
                                   const int32_t* d_pos_w,
                                   float* d_y,
                                   void* stream) noexcept {
  if (!validate_mrope(desc) || !d_x || !d_inv_freq || !d_pos_t || !d_pos_h || !d_pos_w || !d_y) return -1;
  const uint32_t total_rows = desc.tokens * desc.heads;
  const uint32_t rotary_pairs = desc.s0 + desc.s1 + desc.s2;
  const uint32_t s01 = desc.s0 + desc.s1;
  constexpr uint32_t kThreads = 128;
  mrope_partial_apply_kernel_f32<<<total_rows, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      d_x, d_inv_freq, d_pos_t, d_pos_h, d_pos_w, d_y,
      desc.tokens, desc.heads, desc.head_dim, desc.s0, s01, rotary_pairs);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int launch_gdn_recurrence_step_f32(const GdnStepDesc& desc,
                                   float* d_state,
                                   const float* d_q,
                                   const float* d_k,
                                   const float* d_v,
                                   const float* d_decay,
                                   const float* d_beta,
                                   float* d_out,
                                   void* stream) noexcept {
  if (!validate_gdn(desc) || !d_state || !d_q || !d_k || !d_v || !d_decay || !d_beta || !d_out) return -1;
  const uint32_t total_rows = desc.num_v_heads * desc.v_dim;
  const uint32_t group = desc.num_v_heads / desc.num_k_heads;
  constexpr uint32_t kWarpsPerBlock = 8;
  constexpr uint32_t kThreads = kWarpsPerBlock * 32u;
  const uint32_t grid = (total_rows + kWarpsPerBlock - 1u) / kWarpsPerBlock;
  gdn_recurrence_step_warp_kernel_f32<<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      d_state, d_q, d_k, d_v, d_decay, d_beta, d_out,
      desc.num_v_heads, group, desc.k_dim, desc.v_dim);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
#endif

} // namespace felsic::kernels
