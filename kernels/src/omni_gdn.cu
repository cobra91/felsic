// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_gdn.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

inline bool is_aligned_16(const void* p) noexcept {
  return (reinterpret_cast<std::uintptr_t>(p) & 15ULL) == 0ULL;
}

inline float host_silu(float x) noexcept {
  return x / (1.0f + std::exp(-x));
}

inline float host_softplus(float x) noexcept {
  return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

__device__ __forceinline__ float dev_silu(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float dev_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float dev_softplus(float x) {
  return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

// ============================================================================
// CUDA Kernels - Zero-Spill Warp/Block-Vectorized GDN Path
// ============================================================================

__global__ void gdn_causal_conv1d_silu_decode_k4_kernel(const float* __restrict__ x,
                                                        float* __restrict__ conv_state,
                                                        const float* __restrict__ weight,
                                                        const float* __restrict__ bias,
                                                        float* __restrict__ y,
                                                        uint32_t channels) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;

  float4 st = *reinterpret_cast<const float4*>(conv_state + static_cast<size_t>(c) * 4ULL);
  const float4 w = *reinterpret_cast<const float4*>(weight + static_cast<size_t>(c) * 4ULL);

  // Shift left by 1 and append current input x[c]
  float4 next_st;
  next_st.x = st.y;
  next_st.y = st.z;
  next_st.z = st.w;
  next_st.w = x[c];
  *reinterpret_cast<float4*>(conv_state + static_cast<size_t>(c) * 4ULL) = next_st;

  float acc = bias ? bias[c] : 0.0f;
  acc = fmaf(next_st.x, w.x, acc);
  acc = fmaf(next_st.y, w.y, acc);
  acc = fmaf(next_st.z, w.z, acc);
  acc = fmaf(next_st.w, w.w, acc);
  y[c] = dev_silu(acc);
}

__global__ void gdn_causal_conv1d_silu_decode_generic_kernel(const float* __restrict__ x,
                                                             float* __restrict__ conv_state,
                                                             const float* __restrict__ weight,
                                                             const float* __restrict__ bias,
                                                             float* __restrict__ y,
                                                             uint32_t channels,
                                                             uint32_t kernel_size) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;

  float* st = conv_state + static_cast<size_t>(c) * kernel_size;
  const float* w = weight + static_cast<size_t>(c) * kernel_size;

  for (uint32_t k = 0; k + 1 < kernel_size; ++k) {
    st[k] = st[k + 1];
  }
  st[kernel_size - 1] = x[c];

  float acc = bias ? bias[c] : 0.0f;
  for (uint32_t k = 0; k < kernel_size; ++k) {
    acc = fmaf(st[k], w[k], acc);
  }
  y[c] = dev_silu(acc);
}

// 2D-tiled Causal Conv1D+SiLU Prefill (K=4, read-only conv_state) for 82-SM saturation.
// Grid: (ceil(C/128), ceil(T/8)), Block: 128 threads. Each thread computes 8 consecutive tokens.
__global__ void __launch_bounds__(128) gdn_causal_conv1d_silu_prefill_k4_tiled_kernel(
    const float* __restrict__ x,
    const float* __restrict__ conv_state,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t seq_len,
    uint32_t channels) {
  const uint32_t c = blockIdx.x * 128u + threadIdx.x;
  if (c >= channels) return;
  const uint32_t t0 = blockIdx.y * 8u;
  if (t0 >= seq_len) return;

  const float4 w = __ldg(reinterpret_cast<const float4*>(weight + static_cast<size_t>(c) * 4ULL));
  const float b = bias ? __ldg(bias + c) : 0.0f;

  // Prime the 3-element shift history [x(t0-3), x(t0-2), x(t0-1)] from x or initial conv_state.
  // Because t0 = blockIdx.y * 8u, t0 is always 0 or >= 8 (>= 3).
  float s0, s1, s2;
  if (t0 == 0u) {
    const float4 init_st = __ldg(reinterpret_cast<const float4*>(conv_state + static_cast<size_t>(c) * 4ULL));
    s0 = init_st.y;
    s1 = init_st.z;
    s2 = init_st.w;
  } else {
    s0 = __ldg(x + static_cast<size_t>(t0 - 3u) * channels + c);
    s1 = __ldg(x + static_cast<size_t>(t0 - 2u) * channels + c);
    s2 = __ldg(x + static_cast<size_t>(t0 - 1u) * channels + c);
  }

  const uint32_t t_end = (t0 + 8u < seq_len) ? (t0 + 8u) : seq_len;
  for (uint32_t t = t0; t < t_end; ++t) {
    const size_t idx = static_cast<size_t>(t) * channels + c;
    const float s3 = __ldg(x + idx);
    const float acc = fmaf(s3, w.w, fmaf(s2, w.z, fmaf(s1, w.y, fmaf(s0, w.x, b))));
    y[idx] = dev_silu(acc);
    s0 = s1;
    s1 = s2;
    s2 = s3;
  }
}

// Race-free epilogue updating K=4 conv_state to the final 4 input tokens after tiled prefill.
__global__ void __launch_bounds__(256) gdn_causal_conv1d_update_state_k4_kernel(
    const float* __restrict__ x,
    float* __restrict__ conv_state,
    uint32_t seq_len,
    uint32_t channels) {
  const uint32_t c = blockIdx.x * 256u + threadIdx.x;
  if (c >= channels) return;
  float4 st;
  if (seq_len >= 4u) {
    const size_t base = static_cast<size_t>(seq_len - 4u) * channels + c;
    st.x = __ldg(x + base);
    st.y = __ldg(x + base + channels);
    st.z = __ldg(x + base + 2ULL * channels);
    st.w = __ldg(x + base + 3ULL * channels);
  } else {
    float4 prev = *reinterpret_cast<const float4*>(conv_state + static_cast<size_t>(c) * 4ULL);
    for (uint32_t t = 0; t < seq_len; ++t) {
      prev.x = prev.y;
      prev.y = prev.z;
      prev.z = prev.w;
      prev.w = __ldg(x + static_cast<size_t>(t) * channels + c);
    }
    st = prev;
  }
  *reinterpret_cast<float4*>(conv_state + static_cast<size_t>(c) * 4ULL) = st;
}

// One thread per channel streams across seq_len tokens keeping the K=4 shift register in registers (small T or alias fallback; no __restrict__ on x/y).
__global__ void gdn_causal_conv1d_silu_prefill_k4_kernel(const float* x,
                                                         float* __restrict__ conv_state,
                                                         const float* __restrict__ weight,
                                                         const float* __restrict__ bias,
                                                         float* y,
                                                         uint32_t seq_len,
                                                         uint32_t channels) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;

  float4 st = *reinterpret_cast<const float4*>(conv_state + static_cast<size_t>(c) * 4ULL);
  const float4 w = __ldg(reinterpret_cast<const float4*>(weight + static_cast<size_t>(c) * 4ULL));
  const float b = bias ? __ldg(bias + c) : 0.0f;

  for (uint32_t t = 0; t < seq_len; ++t) {
    const size_t idx = static_cast<size_t>(t) * channels + c;
    st.x = st.y;
    st.y = st.z;
    st.z = st.w;
    st.w = x[idx];

    float acc = b;
    acc = fmaf(st.x, w.x, acc);
    acc = fmaf(st.y, w.y, acc);
    acc = fmaf(st.z, w.z, acc);
    acc = fmaf(st.w, w.w, acc);
    y[idx] = dev_silu(acc);
  }
  *reinterpret_cast<float4*>(conv_state + static_cast<size_t>(c) * 4ULL) = st;
}

__global__ void gdn_causal_conv1d_silu_prefill_generic_kernel(const float* x,
                                                              float* __restrict__ conv_state,
                                                              const float* __restrict__ weight,
                                                              const float* __restrict__ bias,
                                                              float* y,
                                                              uint32_t seq_len,
                                                              uint32_t channels,
                                                              uint32_t kernel_size) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;

  float* st = conv_state + static_cast<size_t>(c) * kernel_size;
  const float* w = weight + static_cast<size_t>(c) * kernel_size;
  const float b = bias ? bias[c] : 0.0f;

  for (uint32_t t = 0; t < seq_len; ++t) {
    const size_t idx = static_cast<size_t>(t) * channels + c;
    for (uint32_t k = 0; k + 1 < kernel_size; ++k) {
      st[k] = st[k + 1];
    }
    st[kernel_size - 1] = x[idx];

    float acc = b;
    for (uint32_t k = 0; k < kernel_size; ++k) {
      acc = fmaf(st[k], w[k], acc);
    }
    y[idx] = dev_silu(acc);
  }
}

// ============================================================================
// Register-Resident 4-Warp GDN Recurrence (d_k = 128 specialized fast path)
//
// Grid:  (num_v_heads, (head_v_dim + 31) / 32)  -> 32 x 4 = 128 blocks = 512 warps on RTX 3090
// Block: 128 threads (4 warps; each warp owns 32 k-rows x 32 v-cols in registers s_reg[32])
// Shared memory: 2 KiB (s_q[128], s_k[128], s_kv[4][32], s_out[4][32]), zero bank conflicts!
//
// State S is read ONCE from GMEM into registers before the token loop and written ONCE
// after the token loop: cuts Decode GMEM state traffic by 33% (2 vs 3 passes) and Prefill
// (T=64) GMEM state traffic by 96x (2 vs 192 passes)!
// ============================================================================
template <bool kPrefill>
__global__ void __launch_bounds__(128) gdn_recurrence_dk128_warp_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    float* __restrict__ out,
    uint32_t seq_len,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t head_v_dim,
    bool use_qk_l2norm,
    float l2_eps) {
  __shared__ float4 s_q4[32];
  __shared__ float4 s_k4[32];
  __shared__ float s_kv[4][32];
  __shared__ float s_out[4][32];

  const uint32_t vh = blockIdx.x;
  const uint32_t v_tile = blockIdx.y;
  const uint32_t warp = threadIdx.x >> 5;  // 0..3 (owns k rows [warp*32 .. warp*32+31])
  const uint32_t lane = threadIdx.x & 31u; // 0..31 (owns column iv = v_tile*32 + lane)
  const uint32_t iv = v_tile * 32u + lane;
  const bool active_v = (iv < head_v_dim);

  const uint32_t group_ratio = num_v_heads / num_k_heads;
  const uint32_t kh = vh / group_ratio;

  const float a_exp = __expf(__ldg(a_log + vh));
  const float dt_b = __ldg(dt_bias + vh);
  constexpr float kQScale = 0.08838834764831844f; // 1.0 / sqrt(128.0)

  const uint32_t k_base = warp * 32u;
  const uint32_t k4_base = warp * 8u;
  float* __restrict__ s_col =
      state + (static_cast<size_t>(vh) * 128ULL + k_base) * head_v_dim + iv;

  // Load this warp's 32x32 slice of S ONCE into registers (coalesced 128B transactions across lanes).
  float s_reg[32];
  if (active_v) {
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
      s_reg[r] = s_col[static_cast<size_t>(r) * head_v_dim];
    }
  } else {
    #pragma unroll
    for (int r = 0; r < 32; ++r) s_reg[r] = 0.0f;
  }

  const uint32_t steps = kPrefill ? seq_len : 1u;
  const size_t qk_token_stride = static_cast<size_t>(num_k_heads) * 128ULL;
  const size_t v_token_stride = static_cast<size_t>(num_v_heads) * head_v_dim;

  for (uint32_t t = 0; t < steps; ++t) {
    const float* q_ptr = q + static_cast<size_t>(t) * qk_token_stride + static_cast<size_t>(kh) * 128ULL;
    const float* k_ptr = k + static_cast<size_t>(t) * qk_token_stride + static_cast<size_t>(kh) * 128ULL;
    const float* v_ptr = v + static_cast<size_t>(t) * v_token_stride + static_cast<size_t>(vh) * head_v_dim;
    float* out_ptr = out + static_cast<size_t>(t) * v_token_stride + static_cast<size_t>(vh) * head_v_dim;

    // Overlap beta/decay/v loads across all warps with Warp 0's Q/K L2-norm!
    const size_t ab_idx = static_cast<size_t>(t) * num_v_heads + vh;
    const float beta = dev_sigmoid(__ldg(b + ab_idx));
    const float decay = __expf(-a_exp * dev_softplus(__ldg(a + ab_idx) + dt_b));
    const float v_val = active_v ? __ldg(v_ptr + iv) : 0.0f;

    // 1. Warp 0 loads & L2-normalizes Q, K into shared memory (32 float4s each).
    if (warp == 0u) {
      float4 q4 = __ldg(reinterpret_cast<const float4*>(q_ptr + lane * 4u));
      float4 k4 = __ldg(reinterpret_cast<const float4*>(k_ptr + lane * 4u));
      if (use_qk_l2norm) {
        float q_ss = fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
        float k_ss = fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
        q_ss = warp_allreduce_sum(q_ss);
        k_ss = warp_allreduce_sum(k_ss);
        const float q_inv = rsqrtf(q_ss + l2_eps) * kQScale;
        const float k_inv = rsqrtf(k_ss + l2_eps);
        q4.x *= q_inv; q4.y *= q_inv; q4.z *= q_inv; q4.w *= q_inv;
        k4.x *= k_inv; k4.y *= k_inv; k4.z *= k_inv; k4.w *= k_inv;
      } else {
        q4.x *= kQScale; q4.y *= kQScale; q4.z *= kQScale; q4.w *= kQScale;
      }
      s_q4[lane] = q4;
      s_k4[lane] = k4;
    }
    __syncthreads();

    // 2. Pass 1 (100% in registers, 8x LDS.128 broadcast instead of 32x scalar LDS).
    float kv_part = 0.0f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      const float4 kv = s_k4[k4_base + static_cast<uint32_t>(g)];
      kv_part = fmaf(s_reg[g * 4 + 0], kv.x, kv_part);
      kv_part = fmaf(s_reg[g * 4 + 1], kv.y, kv_part);
      kv_part = fmaf(s_reg[g * 4 + 2], kv.z, kv_part);
      kv_part = fmaf(s_reg[g * 4 + 3], kv.w, kv_part);
    }
    s_kv[warp][lane] = kv_part;
    __syncthreads();

    const float kv_raw = (s_kv[0][lane] + s_kv[1][lane]) + (s_kv[2][lane] + s_kv[3][lane]);
    const float delta = (v_val - kv_raw * decay) * beta;

    // 3. Pass 2 (100% in registers, 16x LDS.128 broadcast instead of 64x scalar LDS).
    float out_part = 0.0f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      const float4 kv = s_k4[k4_base + static_cast<uint32_t>(g)];
      const float4 qv = s_q4[k4_base + static_cast<uint32_t>(g)];
      const float s0 = fmaf(s_reg[g * 4 + 0], decay, kv.x * delta);
      const float s1 = fmaf(s_reg[g * 4 + 1], decay, kv.y * delta);
      const float s2 = fmaf(s_reg[g * 4 + 2], decay, kv.z * delta);
      const float s3 = fmaf(s_reg[g * 4 + 3], decay, kv.w * delta);
      s_reg[g * 4 + 0] = s0;
      s_reg[g * 4 + 1] = s1;
      s_reg[g * 4 + 2] = s2;
      s_reg[g * 4 + 3] = s3;
      out_part = fmaf(s0, qv.x, fmaf(s1, qv.y, fmaf(s2, qv.z, fmaf(s3, qv.w, out_part))));
    }
    s_out[warp][lane] = out_part;
    __syncthreads();

    if (warp == 0u && active_v) {
      out_ptr[iv] = (s_out[0][lane] + s_out[1][lane]) + (s_out[2][lane] + s_out[3][lane]);
    }
  }

  // Write final updated S ONCE back to global memory.
  if (active_v) {
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
      s_col[static_cast<size_t>(r) * head_v_dim] = s_reg[r];
    }
  }
}

// Generic zero-smem fallback for arbitrary head_k_dim (when head_k_dim != 128).
__global__ void gdn_recurrence_generic_warp_kernel(const float* __restrict__ q,
                                                   const float* __restrict__ k,
                                                   const float* __restrict__ v,
                                                   const float* __restrict__ a,
                                                   const float* __restrict__ b,
                                                   const float* __restrict__ a_log,
                                                   const float* __restrict__ dt_bias,
                                                   float* __restrict__ state,
                                                   float* __restrict__ out,
                                                   uint32_t seq_len,
                                                   uint32_t num_k_heads,
                                                   uint32_t num_v_heads,
                                                   uint32_t head_k_dim,
                                                   uint32_t head_v_dim,
                                                   bool use_qk_l2norm,
                                                   float l2_eps) {
  const uint32_t vh = blockIdx.x;
  const uint32_t v_tile = blockIdx.y;
  const uint32_t lane = threadIdx.x;
  const uint32_t iv = v_tile * 32u + lane;
  const bool active_v = (iv < head_v_dim);

  const uint32_t kh = vh / (num_v_heads / num_k_heads);
  const float a_exp = __expf(a_log[vh]);
  const float dt_b = dt_bias[vh];
  const float q_scale = rsqrtf(static_cast<float>(head_k_dim));

  float* __restrict__ s_col =
      state + (static_cast<size_t>(vh) * head_k_dim * head_v_dim) + iv;
  const size_t qk_stride = static_cast<size_t>(num_k_heads) * head_k_dim;
  const size_t v_stride = static_cast<size_t>(num_v_heads) * head_v_dim;

  for (uint32_t t = 0; t < seq_len; ++t) {
    const float* q_ptr = q + static_cast<size_t>(t) * qk_stride + static_cast<size_t>(kh) * head_k_dim;
    const float* k_ptr = k + static_cast<size_t>(t) * qk_stride + static_cast<size_t>(kh) * head_k_dim;
    const float* v_ptr = v + static_cast<size_t>(t) * v_stride + static_cast<size_t>(vh) * head_v_dim;
    float* out_ptr = out + static_cast<size_t>(t) * v_stride + static_cast<size_t>(vh) * head_v_dim;

    float q_inv = q_scale;
    float k_inv = 1.0f;
    if (use_qk_l2norm) {
      float q_ss = 0.0f;
      float k_ss = 0.0f;
      for (uint32_t ik = lane; ik < head_k_dim; ik += 32u) {
        const float qv = q_ptr[ik];
        const float kv = k_ptr[ik];
        q_ss = fmaf(qv, qv, q_ss);
        k_ss = fmaf(kv, kv, k_ss);
      }
      q_inv = rsqrtf(warp_allreduce_sum(q_ss) + l2_eps) * q_scale;
      k_inv = rsqrtf(warp_allreduce_sum(k_ss) + l2_eps);
    }

    const size_t ab_idx = static_cast<size_t>(t) * num_v_heads + vh;
    const float beta = dev_sigmoid(b[ab_idx]);
    const float decay = __expf(-a_exp * dev_softplus(a[ab_idx] + dt_b));
    const float v_val = active_v ? v_ptr[iv] : 0.0f;

    float kv_raw = 0.0f;
    if (active_v) {
      for (uint32_t ik = 0; ik < head_k_dim; ++ik) {
        kv_raw = fmaf(s_col[static_cast<size_t>(ik) * head_v_dim], k_ptr[ik] * k_inv, kv_raw);
      }
    }
    const float delta = (v_val - kv_raw * decay) * beta;

    float out_acc = 0.0f;
    if (active_v) {
      for (uint32_t ik = 0; ik < head_k_dim; ++ik) {
        const size_t off = static_cast<size_t>(ik) * head_v_dim;
        const float s_new = fmaf(s_col[off], decay, (k_ptr[ik] * k_inv) * delta);
        s_col[off] = s_new;
        out_acc = fmaf(s_new, q_ptr[ik] * q_inv, out_acc);
      }
      out_ptr[iv] = out_acc;
    }
  }
}

// Zero-smem 4-warp/block vectorized Gated RMSNorm (dim = 128 fast path: 100% occupancy on sm_86).
__global__ void __launch_bounds__(128) gdn_rms_norm_gated_d128_warp_kernel(const float* x,
                                                                           const float* z,
                                                                           const float* __restrict__ weight,
                                                                           float* y,
                                                                           uint32_t rows,
                                                                           float eps) {
  const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (row >= rows) return;
  const uint32_t lane = threadIdx.x & 31u;
  const size_t off = static_cast<size_t>(row) * 128ULL + lane * 4u;

  const float4 x4 = *reinterpret_cast<const float4*>(x + off);
  const float4 z4 = *reinterpret_cast<const float4*>(z + off);
  const float4 w4 = __ldg(reinterpret_cast<const float4*>(weight + lane * 4u));

  float ss = fmaf(x4.x, x4.x, fmaf(x4.y, x4.y, fmaf(x4.z, x4.z, x4.w * x4.w)));
  ss = warp_allreduce_sum(ss);
  const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

  float4 o4;
  o4.x = (x4.x * inv_rms) * w4.x * dev_silu(z4.x);
  o4.y = (x4.y * inv_rms) * w4.y * dev_silu(z4.y);
  o4.z = (x4.z * inv_rms) * w4.z * dev_silu(z4.z);
  o4.w = (x4.w * inv_rms) * w4.w * dev_silu(z4.w);
  *reinterpret_cast<float4*>(y + off) = o4;
}

__global__ void gdn_rms_norm_gated_generic_warp_kernel(const float* __restrict__ x,
                                                       const float* __restrict__ z,
                                                       const float* __restrict__ weight,
                                                       float* __restrict__ y,
                                                       uint32_t dim,
                                                       float eps) {
  const uint32_t row = blockIdx.x;
  const uint32_t lane = threadIdx.x;
  const float* xr = x + static_cast<size_t>(row) * dim;
  const float* zr = z + static_cast<size_t>(row) * dim;
  float* yr = y + static_cast<size_t>(row) * dim;

  float ss = 0.0f;
  for (uint32_t i = lane; i < dim; i += 32u) {
    const float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  const float inv_rms = rsqrtf(warp_allreduce_sum(ss) / static_cast<float>(dim) + eps);

  for (uint32_t i = lane; i < dim; i += 32u) {
    yr[i] = (xr[i] * inv_rms) * weight[i] * dev_silu(zr[i]);
  }
}

} // namespace

// ============================================================================
// CPU FP32 Golden References
// ============================================================================

void gdn_causal_conv1d_silu_decode_ref_f32(const float* x,
                                           float* conv_state,
                                           const float* weight,
                                           const float* bias,
                                           float* y,
                                           uint32_t channels,
                                           uint32_t kernel_size) noexcept {
  if (!x || !conv_state || !weight || !y || channels == 0 || kernel_size == 0) return;
  for (uint32_t c = 0; c < channels; ++c) {
    float* st = conv_state + static_cast<size_t>(c) * kernel_size;
    const float* w = weight + static_cast<size_t>(c) * kernel_size;
    for (uint32_t k = 0; k + 1 < kernel_size; ++k) {
      st[k] = st[k + 1];
    }
    st[kernel_size - 1] = x[c];
    double acc = bias ? static_cast<double>(bias[c]) : 0.0;
    for (uint32_t k = 0; k < kernel_size; ++k) {
      acc += static_cast<double>(st[k]) * static_cast<double>(w[k]);
    }
    y[c] = host_silu(static_cast<float>(acc));
  }
}

void gdn_causal_conv1d_silu_prefill_ref_f32(const float* x,
                                            float* conv_state,
                                            const float* weight,
                                            const float* bias,
                                            float* y,
                                            uint32_t seq_len,
                                            uint32_t channels,
                                            uint32_t kernel_size) noexcept {
  if (!x || !conv_state || !weight || !y || seq_len == 0 || channels == 0 || kernel_size == 0) return;
  for (uint32_t t = 0; t < seq_len; ++t) {
    gdn_causal_conv1d_silu_decode_ref_f32(
        x + static_cast<size_t>(t) * channels,
        conv_state,
        weight,
        bias,
        y + static_cast<size_t>(t) * channels,
        channels,
        kernel_size);
  }
}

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
                             bool use_qk_l2norm,
                             float l2_eps) noexcept {
  if (!q || !k || !v || !a || !b || !a_log || !dt_bias || !state || !out) return;
  if (num_k_heads == 0 || num_v_heads == 0 || (num_v_heads % num_k_heads) != 0 ||
      head_k_dim == 0 || head_v_dim == 0 || !std::isfinite(l2_eps) || l2_eps < 0.0f) return;
  const uint32_t group_ratio = num_v_heads / num_k_heads;
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_k_dim));

  std::vector<float> qn(head_k_dim);
  std::vector<float> kn(head_k_dim);
  std::vector<float> kv_mem(head_v_dim);

  for (uint32_t vh = 0; vh < num_v_heads; ++vh) {
    const uint32_t kh = vh / group_ratio;
    const float* q_ptr = q + static_cast<size_t>(kh) * head_k_dim;
    const float* k_ptr = k + static_cast<size_t>(kh) * head_k_dim;
    const float* v_ptr = v + static_cast<size_t>(vh) * head_v_dim;
    float* out_ptr = out + static_cast<size_t>(vh) * head_v_dim;
    float* s_ptr = state + static_cast<size_t>(vh) * head_k_dim * head_v_dim;

    double q_ss = 0.0;
    double k_ss = 0.0;
    for (uint32_t ik = 0; ik < head_k_dim; ++ik) {
      q_ss += static_cast<double>(q_ptr[ik]) * static_cast<double>(q_ptr[ik]);
      k_ss += static_cast<double>(k_ptr[ik]) * static_cast<double>(k_ptr[ik]);
    }
    const float q_inv = use_qk_l2norm
                            ? (1.0f / std::sqrt(static_cast<float>(q_ss) + l2_eps)) * q_scale
                            : q_scale;
    const float k_inv = use_qk_l2norm
                            ? (1.0f / std::sqrt(static_cast<float>(k_ss) + l2_eps))
                            : 1.0f;
    for (uint32_t ik = 0; ik < head_k_dim; ++ik) {
      qn[ik] = q_ptr[ik] * q_inv;
      kn[ik] = k_ptr[ik] * k_inv;
    }

    const float beta = 1.0f / (1.0f + std::exp(-b[vh]));
    const float g = -std::exp(a_log[vh]) * host_softplus(a[vh] + dt_bias[vh]);
    const float decay = std::exp(g);

    // 1. Decay state
    for (size_t idx = 0; idx < static_cast<size_t>(head_k_dim) * head_v_dim; ++idx) {
      s_ptr[idx] *= decay;
    }

    // 2. kv_mem = sum_ik S[ik, iv] * k[ik]
    for (uint32_t iv = 0; iv < head_v_dim; ++iv) {
      double acc = 0.0;
      for (uint32_t ik = 0; ik < head_k_dim; ++ik) {
        acc += static_cast<double>(s_ptr[static_cast<size_t>(ik) * head_v_dim + iv]) *
               static_cast<double>(kn[ik]);
      }
      kv_mem[iv] = static_cast<float>(acc);
    }

    // 3. Delta rule state update: S[ik, iv] += k[ik] * (v[iv] - kv_mem[iv]) * beta
    for (uint32_t ik = 0; ik < head_k_dim; ++ik) {
      const float ki = kn[ik];
      float* s_row = s_ptr + static_cast<size_t>(ik) * head_v_dim;
      for (uint32_t iv = 0; iv < head_v_dim; ++iv) {
        const float delta = (v_ptr[iv] - kv_mem[iv]) * beta;
        s_row[iv] += ki * delta;
      }
    }

    // 4. Output: out[iv] = sum_ik S[ik, iv] * q[ik]
    for (uint32_t iv = 0; iv < head_v_dim; ++iv) {
      double acc = 0.0;
      for (uint32_t ik = 0; ik < head_k_dim; ++ik) {
        acc += static_cast<double>(s_ptr[static_cast<size_t>(ik) * head_v_dim + iv]) *
               static_cast<double>(qn[ik]);
      }
      out_ptr[iv] = static_cast<float>(acc);
    }
  }
}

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
                         bool use_qk_l2norm,
                         float l2_eps) noexcept {
  if (!q || !k || !v || !a || !b || !a_log || !dt_bias || !state || !out) return;
  if (seq_len == 0 || num_k_heads == 0 || num_v_heads == 0 || (num_v_heads % num_k_heads) != 0 ||
      head_k_dim == 0 || head_v_dim == 0 || !std::isfinite(l2_eps) || l2_eps < 0.0f) return;
  const size_t qk_stride = static_cast<size_t>(num_k_heads) * head_k_dim;
  const size_t v_stride = static_cast<size_t>(num_v_heads) * head_v_dim;
  for (uint32_t t = 0; t < seq_len; ++t) {
    gdn_decode_step_ref_f32(
        q + static_cast<size_t>(t) * qk_stride,
        k + static_cast<size_t>(t) * qk_stride,
        v + static_cast<size_t>(t) * v_stride,
        a + static_cast<size_t>(t) * num_v_heads,
        b + static_cast<size_t>(t) * num_v_heads,
        a_log,
        dt_bias,
        state,
        out + static_cast<size_t>(t) * v_stride,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        use_qk_l2norm,
        l2_eps);
  }
}

void gdn_rms_norm_gated_ref_f32(const float* x,
                                const float* z,
                                const float* weight,
                                float* y,
                                uint32_t rows,
                                uint32_t dim,
                                float eps) noexcept {
  if (!x || !z || !weight || !y || rows == 0 || dim == 0 || !std::isfinite(eps) || eps < 0.0f) return;
  for (uint32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * dim;
    const float* zr = z + static_cast<size_t>(r) * dim;
    float* yr = y + static_cast<size_t>(r) * dim;
    double ss = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
      ss += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
    for (uint32_t i = 0; i < dim; ++i) {
      yr[i] = (xr[i] * inv_rms) * weight[i] * host_silu(zr[i]);
    }
  }
}

// ============================================================================
// CUDA Launchers
// ============================================================================

int launch_gdn_causal_conv1d_silu_decode_f32(const float* d_x,
                                             float* d_conv_state,
                                             const float* d_weight,
                                             const float* d_bias,
                                             float* d_y,
                                             uint32_t channels,
                                             uint32_t kernel_size,
                                             void* stream) noexcept {
  if (!d_x || !d_conv_state || !d_weight || !d_y || channels == 0 || kernel_size == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  constexpr uint32_t threads = 256u;
  const uint32_t blocks = (channels - 1u) / threads + 1u;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (kernel_size == 4u && is_aligned_16(d_conv_state) && is_aligned_16(d_weight)) {
    gdn_causal_conv1d_silu_decode_k4_kernel<<<blocks, threads, 0, s>>>(
        d_x, d_conv_state, d_weight, d_bias, d_y, channels);
  } else {
    gdn_causal_conv1d_silu_decode_generic_kernel<<<blocks, threads, 0, s>>>(
        d_x, d_conv_state, d_weight, d_bias, d_y, channels, kernel_size);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_gdn_causal_conv1d_silu_prefill_f32(const float* d_x,
                                              float* d_conv_state,
                                              const float* d_weight,
                                              const float* d_bias,
                                              float* d_y,
                                              uint32_t seq_len,
                                              uint32_t channels,
                                              uint32_t kernel_size,
                                              void* stream) noexcept {
  if (!d_x || !d_conv_state || !d_weight || !d_y || seq_len == 0 || channels == 0 || kernel_size == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (kernel_size == 4u && is_aligned_16(d_conv_state) && is_aligned_16(d_weight)) {
    const uint32_t t_tiles = (seq_len - 1u) / 8u + 1u;
    if (d_x != d_y && seq_len >= 16u && t_tiles <= 65535u) {
      const uint32_t c_blocks = (channels - 1u) / 128u + 1u;
      gdn_causal_conv1d_silu_prefill_k4_tiled_kernel<<<dim3(c_blocks, t_tiles), 128u, 0, s>>>(
          d_x, d_conv_state, d_weight, d_bias, d_y, seq_len, channels);
      cudaError_t err = cudaGetLastError();
      if (err != cudaSuccess) return static_cast<int>(err);
      const uint32_t upd_blocks = (channels - 1u) / 256u + 1u;
      gdn_causal_conv1d_update_state_k4_kernel<<<upd_blocks, 256u, 0, s>>>(
          d_x, d_conv_state, seq_len, channels);
    } else {
      constexpr uint32_t threads = 256u;
      const uint32_t blocks = (channels - 1u) / threads + 1u;
      gdn_causal_conv1d_silu_prefill_k4_kernel<<<blocks, threads, 0, s>>>(
          d_x, d_conv_state, d_weight, d_bias, d_y, seq_len, channels);
    }
  } else {
    constexpr uint32_t threads = 256u;
    const uint32_t blocks = (channels - 1u) / threads + 1u;
    gdn_causal_conv1d_silu_prefill_generic_kernel<<<blocks, threads, 0, s>>>(
        d_x, d_conv_state, d_weight, d_bias, d_y, seq_len, channels, kernel_size);
  }
  return static_cast<int>(cudaGetLastError());
}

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
                               bool use_qk_l2norm,
                               float l2_eps,
                               void* stream) noexcept {
  if (!d_q || !d_k || !d_v || !d_a || !d_b || !d_a_log || !d_dt_bias || !d_state || !d_out) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (num_k_heads == 0 || num_v_heads == 0 || (num_v_heads % num_k_heads) != 0 ||
      head_k_dim == 0 || head_v_dim == 0 || !std::isfinite(l2_eps) || l2_eps < 0.0f) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t v_tiles = (head_v_dim - 1u) / 32u + 1u;
  if (v_tiles > 65535u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }

  const dim3 grid(num_v_heads, v_tiles);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (head_k_dim == 128u && is_aligned_16(d_q) && is_aligned_16(d_k)) {
    gdn_recurrence_dk128_warp_kernel<false><<<grid, dim3(128u), 0, s>>>(
        d_q, d_k, d_v, d_a, d_b, d_a_log, d_dt_bias, d_state, d_out,
        1u, num_k_heads, num_v_heads, head_v_dim, use_qk_l2norm, l2_eps);
  } else {
    gdn_recurrence_generic_warp_kernel<<<grid, dim3(32u), 0, s>>>(
        d_q, d_k, d_v, d_a, d_b, d_a_log, d_dt_bias, d_state, d_out,
        1u, num_k_heads, num_v_heads, head_k_dim, head_v_dim, use_qk_l2norm, l2_eps);
  }
  return static_cast<int>(cudaGetLastError());
}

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
                           bool use_qk_l2norm,
                           float l2_eps,
                           void* stream) noexcept {
  if (!d_q || !d_k || !d_v || !d_a || !d_b || !d_a_log || !d_dt_bias || !d_state || !d_out) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (seq_len == 0 || num_k_heads == 0 || num_v_heads == 0 || (num_v_heads % num_k_heads) != 0 ||
      head_k_dim == 0 || head_v_dim == 0 || !std::isfinite(l2_eps) || l2_eps < 0.0f) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t v_tiles = (head_v_dim - 1u) / 32u + 1u;
  if (v_tiles > 65535u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }

  const dim3 grid(num_v_heads, v_tiles);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (head_k_dim == 128u && is_aligned_16(d_q) && is_aligned_16(d_k)) {
    gdn_recurrence_dk128_warp_kernel<true><<<grid, dim3(128u), 0, s>>>(
        d_q, d_k, d_v, d_a, d_b, d_a_log, d_dt_bias, d_state, d_out,
        seq_len, num_k_heads, num_v_heads, head_v_dim, use_qk_l2norm, l2_eps);
  } else {
    gdn_recurrence_generic_warp_kernel<<<grid, dim3(32u), 0, s>>>(
        d_q, d_k, d_v, d_a, d_b, d_a_log, d_dt_bias, d_state, d_out,
        seq_len, num_k_heads, num_v_heads, head_k_dim, head_v_dim, use_qk_l2norm, l2_eps);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_gdn_rms_norm_gated_f32(const float* d_x,
                                  const float* d_z,
                                  const float* d_weight,
                                  float* d_y,
                                  uint32_t rows,
                                  uint32_t dim,
                                  float eps,
                                  void* stream) noexcept {
  if (!d_x || !d_z || !d_weight || !d_y || rows == 0 || dim == 0 || !std::isfinite(eps) || eps < 0.0f) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (dim == 128u && is_aligned_16(d_x) && is_aligned_16(d_z) && is_aligned_16(d_weight) && is_aligned_16(d_y)) {
    const uint32_t grid = (rows - 1u) / 4u + 1u;
    gdn_rms_norm_gated_d128_warp_kernel<<<grid, 128u, 0, s>>>(d_x, d_z, d_weight, d_y, rows, eps);
  } else {
    gdn_rms_norm_gated_generic_warp_kernel<<<rows, 32u, 0, s>>>(d_x, d_z, d_weight, d_y, dim, eps);
  }
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
