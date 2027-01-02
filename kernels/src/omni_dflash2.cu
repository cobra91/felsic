// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_dflash2.hpp"

#if defined(FELSIC_KERNELS_CUDA)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace felsic::kernels {
namespace {

__device__ __forceinline__ float warp_sum_df(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ void df_reduce_sincos(double raw_angle, float& s, float& c) {
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
  const double reduced = raw_angle - kTwoPi * rint(raw_angle * kInvTwoPi);
  __sincosf(static_cast<float>(reduced), &s, &c);
}

// 2-tap group-16 dynamic depthwise conv (matches DFlash2 o=0 current, o=1 previous):
//   y[r, d] = w0[r, d] * x[r, d] + w1[r, d] * x_prev[r, d]
//   w_t[r, d] = conv_base[side, t, d] + conv_proj[r, side, t, d / 16]
__global__ void dflash2_conv2_kernel(const float* __restrict__ x,
                                     const float* __restrict__ prev,
                                     const float* __restrict__ conv_base,
                                     const float* __restrict__ conv_proj,
                                     float* __restrict__ out,
                                     uint32_t m,
                                     uint32_t dim,
                                     uint32_t side) {
  const uint32_t r = blockIdx.y;
  const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= m || d >= dim) return;

  const uint32_t groups = dim >> 4; // group size = 16
  const uint32_t g = d >> 4;
  const size_t base_off = static_cast<size_t>(side * 2u) * dim;
  const size_t proj_off = static_cast<size_t>(r) * (4u * groups) + static_cast<size_t>(side * 2u) * groups;

  const float w0 = conv_base[base_off + d] + conv_proj[proj_off + g];
  const float w1 = conv_base[base_off + dim + d] + conv_proj[proj_off + groups + g];

  const float x_cur = x[static_cast<size_t>(r) * dim + d];
  const float x_prv = (r == 0u)
      ? (prev ? prev[d] : 0.0f)
      : x[static_cast<size_t>(r - 1u) * dim + d];

  out[static_cast<size_t>(r) * dim + d] = fmaf(w0, x_cur, w1 * x_prv);
}

// Per-head RMSNorm + full 128D NEOX RoPE for Q [M, 16, 128] and K [M, 2, 128], optional ring write.
__global__ void dflash2_qk_norm_rope_kernel(float* __restrict__ q,
                                            float* __restrict__ k,
                                            const float* __restrict__ v,
                                            const float* __restrict__ q_norm,
                                            const float* __restrict__ k_norm,
                                            __half* __restrict__ k_ring,
                                            __half* __restrict__ v_ring,
                                            uint32_t start_pos,
                                            uint32_t ring_mask,
                                            float rope_freq_base,
                                            float rms_eps,
                                            bool write_ring) {
  constexpr uint32_t kHeadDim = 128u;
  constexpr uint32_t kHalf = 64u;
  constexpr uint32_t kQHeads = 16u;
  constexpr uint32_t kKvHeads = 2u;

  __shared__ float s_x[kHeadDim];
  __shared__ float s_red[4];

  const uint32_t r = blockIdx.y;
  const uint32_t h_all = blockIdx.x; // 0..15 = Q, 16..17 = K
  const uint32_t tid = threadIdx.x;  // 0..127
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const bool is_q = (h_all < kQHeads);
  const uint32_t h = is_q ? h_all : (h_all - kQHeads);

  float* head_ptr = is_q
      ? (q + (static_cast<size_t>(r) * kQHeads + h) * kHeadDim)
      : (k + (static_cast<size_t>(r) * kKvHeads + h) * kHeadDim);
  const float* norm_w = is_q ? q_norm : k_norm;

  const float val = head_ptr[tid];
  float ss = warp_sum_df(val * val);
  if (lane == 0u) s_red[warp] = ss;
  __syncthreads();
  float total = (lane < 4u) ? s_red[lane] : 0.0f;
  total = warp_sum_df(total);
  const float inv = rsqrtf(total / static_cast<float>(kHeadDim) + rms_eps);
  s_x[tid] = val * inv * norm_w[tid];
  __syncthreads();

  const uint32_t i = (tid < kHalf) ? tid : (tid - kHalf);
  const double inv_freq = pow(static_cast<double>(rope_freq_base), -2.0 * static_cast<double>(i) / 128.0);
  float sn = 0.0f, cs = 1.0f;
  df_reduce_sincos(static_cast<double>(start_pos + r) * inv_freq, sn, cs);
  const float rot = (tid < kHalf)
      ? fmaf(s_x[i], cs, -s_x[i + kHalf] * sn)
      : fmaf(s_x[i], sn, s_x[tid] * cs);
  head_ptr[tid] = rot;

  if (!is_q && write_ring && k_ring != nullptr && v_ring != nullptr && v != nullptr) {
    const uint32_t slot = (start_pos + r) & ring_mask;
    const size_t ring_idx = (static_cast<size_t>(slot) * kKvHeads + h) * kHeadDim + tid;
    k_ring[ring_idx] = __float2half(rot);
    v_ring[ring_idx] = __float2half(v[(static_cast<size_t>(r) * kKvHeads + h) * kHeadDim + tid]);
  }
}

// Causal sliding-window GQA attention for DFlash2 (16 Q / 2 KV, head_dim = 128).
// Grid: (16 Q heads, m rows), Block: 128 threads.
__global__ void dflash2_attn_kernel(const float* __restrict__ q_block,
                                    const float* __restrict__ k_block,
                                    const float* __restrict__ v_block,
                                    const __half* __restrict__ k_ring,
                                    const __half* __restrict__ v_ring,
                                    float* __restrict__ out,
                                    uint32_t start_pos,
                                    uint32_t ring_mask,
                                    uint32_t window) {
  constexpr uint32_t kHeadDim = 128u;
  constexpr uint32_t kQHeads = 16u;
  constexpr uint32_t kKvHeads = 2u;
  constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)

  __shared__ float s_red[4];

  const uint32_t qh = blockIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t kh = qh >> 3; // 8 Q heads per KV head
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  const float q_val = q_block[(static_cast<size_t>(r) * kQHeads + qh) * kHeadDim + tid];
  float m_stat = -1e30f;
  float l_stat = 0.0f;
  float acc = 0.0f;

  const uint32_t cur_pos = start_pos + r;
  const uint32_t win_start = (cur_pos + 1u > window) ? (cur_pos + 1u - window) : 0u;

  // 1. Context positions [win_start, start_pos - 1] in FP16 ring cache.
  if (k_ring != nullptr && v_ring != nullptr) {
    for (uint32_t p = win_start; p < start_pos; ++p) {
      const size_t base = (static_cast<size_t>(p & ring_mask) * kKvHeads + kh) * kHeadDim + tid;
      const float kv = __half2float(k_ring[base]);
      float dot = warp_sum_df(q_val * kv);
      if (lane == 0u) s_red[warp] = dot;
      __syncthreads();
      float sc = (lane < 4u) ? s_red[lane] : 0.0f;
      sc = __shfl_sync(0xFFFFFFFFu, warp_sum_df(sc), 0) * kScale;
      const float m_new = fmaxf(m_stat, sc);
      const float alpha = __expf(m_stat - m_new);
      const float pr = __expf(sc - m_new);
      acc = fmaf(acc, alpha, pr * __half2float(v_ring[base]));
      l_stat = fmaf(l_stat, alpha, pr);
      m_stat = m_new;
      __syncthreads();
    }
  }

  // 2. Block-local causal positions [0..r] in FP32.
  for (uint32_t j = 0u; j <= r; ++j) {
    const size_t base = (static_cast<size_t>(j) * kKvHeads + kh) * kHeadDim + tid;
    const float kv = k_block[base];
    float dot = warp_sum_df(q_val * kv);
    if (lane == 0u) s_red[warp] = dot;
    __syncthreads();
    float sc = (lane < 4u) ? s_red[lane] : 0.0f;
    sc = __shfl_sync(0xFFFFFFFFu, warp_sum_df(sc), 0) * kScale;
    const float m_new = fmaxf(m_stat, sc);
    const float alpha = __expf(m_stat - m_new);
    const float pr = __expf(sc - m_new);
    acc = fmaf(acc, alpha, pr * v_block[base]);
    l_stat = fmaf(l_stat, alpha, pr);
    m_stat = m_new;
    __syncthreads();
  }

  out[(static_cast<size_t>(r) * kQHeads + qh) * kHeadDim + tid] = acc / fmaxf(l_stat, 1e-12f);
}

// Deterministic top-16 extraction over logits[slots, vocab_listed] (1 block per slot, 256 threads).
__global__ void dflash2_topk16_kernel(const float* __restrict__ logits,
                                      uint32_t vocab_listed,
                                      int32_t* __restrict__ out_ids,
                                      float* __restrict__ out_scores) {
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  __shared__ int32_t s_picked[16];
  const uint32_t slot = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const float* row = logits + static_cast<size_t>(slot) * vocab_listed;

  for (int k = 0; k < 16; ++k) {
    float bv = -INFINITY;
    int32_t bi = 0x7FFFFFFF;
    for (uint32_t i = tid; i < vocab_listed; i += 256u) {
      bool skip = false;
      for (int p = 0; p < k; ++p) {
        if (s_picked[p] == static_cast<int32_t>(i)) {
          skip = true;
          break;
        }
      }
      if (skip) continue;
      const float v = row[i];
      if (v > bv || (v == bv && static_cast<int32_t>(i) < bi)) {
        bv = v;
        bi = static_cast<int32_t>(i);
      }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
      if (tid < stride) {
        if (s_val[tid + stride] > s_val[tid] ||
            (s_val[tid + stride] == s_val[tid] && s_idx[tid + stride] < s_idx[tid])) {
          s_val[tid] = s_val[tid + stride];
          s_idx[tid] = s_idx[tid + stride];
        }
      }
      __syncthreads();
    }
    const int32_t win_i = (s_idx[0] == 0x7FFFFFFF) ? 0 : s_idx[0];
    if (tid == 0u) {
      s_picked[k] = win_i;
      out_ids[slot * 16u + k] = win_i;
      out_scores[slot * 16u + k] = s_val[0];
    }
    __syncthreads();
  }
}

__global__ void dflash2_qk_norm_rope_dpos_kernel(float* __restrict__ q,
                                                 float* __restrict__ k,
                                                 const float* __restrict__ v,
                                                 const float* __restrict__ q_norm,
                                                 const float* __restrict__ k_norm,
                                                 __half* __restrict__ k_ring,
                                                 __half* __restrict__ v_ring,
                                                 const uint32_t* __restrict__ d_start_pos,
                                                 uint32_t ring_mask,
                                                 float rope_freq_base,
                                                 float rms_eps,
                                                 bool write_ring) {
  constexpr uint32_t kHeadDim = 128u;
  constexpr uint32_t kHalf = 64u;
  constexpr uint32_t kQHeads = 16u;
  constexpr uint32_t kKvHeads = 2u;

  __shared__ float s_x[kHeadDim];
  __shared__ float s_red[4];

  const uint32_t start_pos = *d_start_pos;
  const uint32_t r = blockIdx.y;
  const uint32_t h_all = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const bool is_q = (h_all < kQHeads);
  const uint32_t h = is_q ? h_all : (h_all - kQHeads);

  float* head_ptr = is_q
      ? (q + (static_cast<size_t>(r) * kQHeads + h) * kHeadDim)
      : (k + (static_cast<size_t>(r) * kKvHeads + h) * kHeadDim);
  const float* norm_w = is_q ? q_norm : k_norm;

  const float val = head_ptr[tid];
  float ss = warp_sum_df(val * val);
  if (lane == 0u) s_red[warp] = ss;
  __syncthreads();
  float total = (lane < 4u) ? s_red[lane] : 0.0f;
  total = warp_sum_df(total);
  const float inv = rsqrtf(total / static_cast<float>(kHeadDim) + rms_eps);
  s_x[tid] = val * inv * norm_w[tid];
  __syncthreads();

  const uint32_t i = (tid < kHalf) ? tid : (tid - kHalf);
  const double inv_freq = pow(static_cast<double>(rope_freq_base), -2.0 * static_cast<double>(i) / 128.0);
  float sn = 0.0f, cs = 1.0f;
  df_reduce_sincos(static_cast<double>(start_pos + r) * inv_freq, sn, cs);
  const float rot = (tid < kHalf)
      ? fmaf(s_x[i], cs, -s_x[i + kHalf] * sn)
      : fmaf(s_x[i], sn, s_x[tid] * cs);
  head_ptr[tid] = rot;

  if (!is_q && write_ring && k_ring != nullptr && v_ring != nullptr && v != nullptr) {
    const uint32_t slot = (start_pos + r) & ring_mask;
    const size_t ring_idx = (static_cast<size_t>(slot) * kKvHeads + h) * kHeadDim + tid;
    k_ring[ring_idx] = __float2half(rot);
    v_ring[ring_idx] = __float2half(v[(static_cast<size_t>(r) * kKvHeads + h) * kHeadDim + tid]);
  }
}

__global__ void dflash2_attn_dpos_kernel(const float* __restrict__ q_block,
                                         const float* __restrict__ k_block,
                                         const float* __restrict__ v_block,
                                         const __half* __restrict__ k_ring,
                                         const __half* __restrict__ v_ring,
                                         float* __restrict__ out,
                                         const uint32_t* __restrict__ d_start_pos,
                                         uint32_t ring_mask,
                                         uint32_t window) {
  constexpr uint32_t kHeadDim = 128u;
  constexpr uint32_t kQHeads = 16u;
  constexpr uint32_t kKvHeads = 2u;
  constexpr float kScale = 0.08838834764831845f;

  __shared__ float s_red[4];

  const uint32_t start_pos = *d_start_pos;
  const uint32_t qh = blockIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t kh = qh >> 3;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  const float q_val = q_block[(static_cast<size_t>(r) * kQHeads + qh) * kHeadDim + tid];
  float m_stat = -1e30f;
  float l_stat = 0.0f;
  float acc = 0.0f;

  const uint32_t cur_pos = start_pos + r;
  const uint32_t win_start = (cur_pos + 1u > window) ? (cur_pos + 1u - window) : 0u;

  if (k_ring != nullptr && v_ring != nullptr) {
    for (uint32_t p = win_start; p < start_pos; ++p) {
      const size_t base = (static_cast<size_t>(p & ring_mask) * kKvHeads + kh) * kHeadDim + tid;
      const float kv = __half2float(k_ring[base]);
      float dot = warp_sum_df(q_val * kv);
      if (lane == 0u) s_red[warp] = dot;
      __syncthreads();
      float sc = (lane < 4u) ? s_red[lane] : 0.0f;
      sc = __shfl_sync(0xFFFFFFFFu, warp_sum_df(sc), 0) * kScale;
      const float m_new = fmaxf(m_stat, sc);
      const float alpha = __expf(m_stat - m_new);
      const float pr = __expf(sc - m_new);
      acc = fmaf(acc, alpha, pr * __half2float(v_ring[base]));
      l_stat = fmaf(l_stat, alpha, pr);
      m_stat = m_new;
      __syncthreads();
    }
  }

  for (uint32_t j = 0u; j <= r; ++j) {
    const size_t base = (static_cast<size_t>(j) * kKvHeads + kh) * kHeadDim + tid;
    const float kv = k_block[base];
    float dot = warp_sum_df(q_val * kv);
    if (lane == 0u) s_red[warp] = dot;
    __syncthreads();
    float sc = (lane < 4u) ? s_red[lane] : 0.0f;
    sc = __shfl_sync(0xFFFFFFFFu, warp_sum_df(sc), 0) * kScale;
    const float m_new = fmaxf(m_stat, sc);
    const float alpha = __expf(m_stat - m_new);
    const float pr = __expf(sc - m_new);
    acc = fmaf(acc, alpha, pr * v_block[base]);
    l_stat = fmaf(l_stat, alpha, pr);
    m_stat = m_new;
    __syncthreads();
  }

  out[(static_cast<size_t>(r) * kQHeads + qh) * kHeadDim + tid] = acc / fmaxf(l_stat, 1e-12f);
}

} // namespace

int launch_dflash2_conv2_f32(const float* d_x,
                             const float* d_prev,
                             const float* d_conv_base,
                             const float* d_conv_proj,
                             float* d_out,
                             uint32_t m,
                             uint32_t dim,
                             uint32_t side,
                             void* stream) noexcept {
  if (!d_x || !d_conv_base || !d_conv_proj || !d_out || m == 0u || dim == 0u ||
      (dim & 15u) != 0u || side > 1u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 block(256u);
  const dim3 grid((dim + 255u) / 256u, m);
  dflash2_conv2_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
      d_x, d_prev, d_conv_base, d_conv_proj, d_out, m, dim, side);
  return static_cast<int>(cudaGetLastError());
}

int launch_dflash2_qk_norm_rope_f32(float* d_q,
                                    float* d_k,
                                    const float* d_v,
                                    const float* d_q_norm,
                                    const float* d_k_norm,
                                    uint16_t* d_k_ring_f16,
                                    uint16_t* d_v_ring_f16,
                                    uint32_t start_pos,
                                    uint32_t m,
                                    uint32_t ring_size,
                                    float rope_freq_base,
                                    float rms_eps,
                                    bool write_ring,
                                    void* stream) noexcept {
  if (!d_q || !d_k || !d_q_norm || !d_k_norm || m == 0u || ring_size == 0u ||
      (ring_size & (ring_size - 1u)) != 0u || !std::isfinite(rope_freq_base) ||
      rope_freq_base <= 0.0f) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid(18u, m);
  const dim3 block(128u);
  dflash2_qk_norm_rope_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
      d_q, d_k, d_v, d_q_norm, d_k_norm,
      reinterpret_cast<__half*>(d_k_ring_f16),
      reinterpret_cast<__half*>(d_v_ring_f16),
      start_pos, ring_size - 1u, rope_freq_base, rms_eps, write_ring);
  return static_cast<int>(cudaGetLastError());
}

int launch_dflash2_attn_f32(const float* d_q_block,
                            const float* d_k_block,
                            const float* d_v_block,
                            const uint16_t* d_k_ring_f16,
                            const uint16_t* d_v_ring_f16,
                            float* d_out,
                            uint32_t start_pos,
                            uint32_t m,
                            uint32_t ring_size,
                            uint32_t window,
                            void* stream) noexcept {
  if (!d_q_block || !d_k_block || !d_v_block || !d_out || m == 0u || ring_size == 0u ||
      (ring_size & (ring_size - 1u)) != 0u || window == 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid(16u, m);
  const dim3 block(128u);
  dflash2_attn_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
      d_q_block, d_k_block, d_v_block,
      reinterpret_cast<const __half*>(d_k_ring_f16),
      reinterpret_cast<const __half*>(d_v_ring_f16),
      d_out, start_pos, ring_size - 1u, window);
  return static_cast<int>(cudaGetLastError());
}

int launch_dflash2_qk_norm_rope_dpos_f32(float* d_q,
                                         float* d_k,
                                         const float* d_v,
                                         const float* d_q_norm,
                                         const float* d_k_norm,
                                         uint16_t* d_k_ring_f16,
                                         uint16_t* d_v_ring_f16,
                                         const uint32_t* d_start_pos,
                                         uint32_t m,
                                         uint32_t ring_size,
                                         float rope_freq_base,
                                         float rms_eps,
                                         bool write_ring,
                                         void* stream) noexcept {
  if (!d_q || !d_k || !d_q_norm || !d_k_norm || !d_start_pos || m == 0u || ring_size == 0u ||
      (ring_size & (ring_size - 1u)) != 0u || !std::isfinite(rope_freq_base) ||
      rope_freq_base <= 0.0f) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid(18u, m);
  const dim3 block(128u);
  dflash2_qk_norm_rope_dpos_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
      d_q, d_k, d_v, d_q_norm, d_k_norm,
      reinterpret_cast<__half*>(d_k_ring_f16),
      reinterpret_cast<__half*>(d_v_ring_f16),
      d_start_pos, ring_size - 1u, rope_freq_base, rms_eps, write_ring);
  return static_cast<int>(cudaGetLastError());
}

int launch_dflash2_attn_dpos_f32(const float* d_q_block,
                                 const float* d_k_block,
                                 const float* d_v_block,
                                 const uint16_t* d_k_ring_f16,
                                 const uint16_t* d_v_ring_f16,
                                 float* d_out,
                                 const uint32_t* d_start_pos,
                                 uint32_t m,
                                 uint32_t ring_size,
                                 uint32_t window,
                                 void* stream) noexcept {
  if (!d_q_block || !d_k_block || !d_v_block || !d_out || !d_start_pos || m == 0u || ring_size == 0u ||
      (ring_size & (ring_size - 1u)) != 0u || window == 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid(16u, m);
  const dim3 block(128u);
  dflash2_attn_dpos_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
      d_q_block, d_k_block, d_v_block,
      reinterpret_cast<const __half*>(d_k_ring_f16),
      reinterpret_cast<const __half*>(d_v_ring_f16),
      d_out, d_start_pos, ring_size - 1u, window);
  return static_cast<int>(cudaGetLastError());
}

int launch_dflash2_topk16_f32(const float* d_logits,
                              uint32_t slots,
                              uint32_t vocab_listed,
                              int32_t* d_out_ids,
                              float* d_out_scores,
                              void* stream) noexcept {
  if (!d_logits || !d_out_ids || !d_out_scores || slots == 0u || vocab_listed < 16u ||
      vocab_listed > 0x7FFFFFFFu) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  dflash2_topk16_kernel<<<slots, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
      d_logits, vocab_listed, d_out_ids, d_out_scores);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels

#endif // FELSIC_KERNELS_CUDA
