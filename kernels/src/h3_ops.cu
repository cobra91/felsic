// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/h3_ops.hpp"
#include "internal/sm86_primitives.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace felsic::kernels {

namespace {

inline bool is_aligned_16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool is_aligned_8(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}

inline bool is_aligned_4(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}

inline bool is_aligned_2(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 1u) == 0u;
}

inline bool ranges_overlap(const void* a, size_t na, const void* b, size_t nb) noexcept {
  if (!a || !b || na == 0u || nb == 0u) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  return (pa < pb) ? ((pb - pa) < na) : ((pa - pb) < nb);
}

template <auto KernelFn>
bool h3_kernel_has_sm80() noexcept {
  static std::atomic<int8_t> cache[64]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64) {
    return false;
  }
  const int8_t cached = cache[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  int sm_major = 0;
  if (cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (sm_major < 8) {
    cache[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  cudaFuncAttributes attr{};
  const cudaError_t err = cudaFuncGetAttributes(&attr, KernelFn);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();  // Clear sticky runtime error before scalar/warp fallback.
    if (err == cudaErrorNoKernelImageForDevice || err == cudaErrorInvalidDeviceFunction) {
      cache[dev].store(-1, std::memory_order_relaxed);
    }
    return false;
  }
  // Require both loaded binary arch >= 80 and PTX virtual arch (compute_XX) >= 80 when present
  // (guards against sub-80 PTX JIT-compiled on sm_86 where binaryVersion=86 but body compiled #else __trap()).
  const bool ok = (attr.binaryVersion >= 80) && (attr.ptxVersion == 0 || attr.ptxVersion >= 80);
  cache[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

// Zero-stack-frame 3-part Cody-Waite range reduction + hardware SFU sincos
// (validated <= ~1e-6 max error for |angle| <= ~1e4 / coords <= 4007, degrading for very large angles).
__device__ __forceinline__ void h3_fast_sincosf(float angle, float& s, float& c) {
  constexpr float kInvTwoPi = 0.15915494309189533577f;
  constexpr float kTwoPi0 = 6.28125f;             // 0x1.920000p+2 (8 significant bits)
  constexpr float kTwoPi1 = 0x1.fb4000p-10f;      // 11 significant bits
  constexpr float kTwoPi2 = 0x1.4442d2p-22f;      // 24-bit residual
  const float k = rintf(angle * kInvTwoPi);
  float r = __fmaf_rn(-k, kTwoPi0, angle);
  r = __fmaf_rn(-k, kTwoPi1, r);
  r = __fmaf_rn(-k, kTwoPi2, r);
  __sincosf(r, &s, &c);
}

__device__ __forceinline__ double h3_warp_sum_f64(double v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
  }
  return v;
}

__device__ __forceinline__ uint32_t h3_swz4(uint32_t row, uint32_t c4) {
  return c4 ^ ((row >> 1) & 3u);
}

__device__ __forceinline__ uint32_t h3_swz8(uint32_t row, uint32_t c8) {
  return c8 ^ (row & 7u);
}

__device__ __forceinline__ uint2 h3_pack4_bf16(float f0, float f1, float f2, float f3) {
  const __nv_bfloat162 p0 = __floats2bfloat162_rn(f0, f1);
  const __nv_bfloat162 p1 = __floats2bfloat162_rn(f2, f3);
  uint32_t u0, u1;
  memcpy(&u0, &p0, sizeof(u0));
  memcpy(&u1, &p1, sizeof(u1));
  return make_uint2(u0, u1);
}

__device__ __forceinline__ uint4 h3_pack8_bf16(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7) {
  const __nv_bfloat162 p0 = __floats2bfloat162_rn(f0, f1);
  const __nv_bfloat162 p1 = __floats2bfloat162_rn(f2, f3);
  const __nv_bfloat162 p2 = __floats2bfloat162_rn(f4, f5);
  const __nv_bfloat162 p3 = __floats2bfloat162_rn(f6, f7);
  uint32_t u0, u1, u2, u3;
  memcpy(&u0, &p0, sizeof(u0));
  memcpy(&u1, &p1, sizeof(u1));
  memcpy(&u2, &p2, sizeof(u2));
  memcpy(&u3, &p3, sizeof(u3));
  return make_uint4(u0, u1, u2, u3);
}

__device__ __forceinline__ float2 h3_u32_half2_to_float2(uint32_t bits) {
  __half2 h;
  memcpy(&h, &bits, sizeof(h));
  return __half22float2(h);
}

__device__ __forceinline__ float4 h3_unpack_f16x4(uint2 packed) {
  const float2 f0 = h3_u32_half2_to_float2(packed.x);
  const float2 f1 = h3_u32_half2_to_float2(packed.y);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ uint16_t h3_load_u16_a1(const uint8_t* p) {
  return static_cast<uint16_t>(static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8));
}

__device__ __forceinline__ uint32_t h3_load_u32_a1(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float4 h3_load_f16x4(const uint16_t* p, bool aligned8) {
  if (aligned8) {
    return h3_unpack_f16x4(*reinterpret_cast<const uint2*>(p));
  }
  const uint32_t lo = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
  const uint32_t hi = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
  return h3_unpack_f16x4(make_uint2(lo, hi));
}

inline float f16_bits_to_f32_host(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x3FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline void get_scale_min_q4k_host(uint32_t j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
  if (j < 4u) {
    d = q[j] & 63u;
    m = q[j + 4u] & 63u;
  } else {
    d = static_cast<uint8_t>((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4));
    m = static_cast<uint8_t>((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
  }
}

__device__ __forceinline__ float f16_bits_to_f32_dev(uint16_t h) {
  return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ void get_scale_min_q4k_dev(uint32_t j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4u) {
    d = q[j] & 63u;
    m = q[j + 4u] & 63u;
  } else {
    d = static_cast<uint8_t>((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4));
    m = static_cast<uint8_t>((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
  }
}

__global__ void h3_adaln_table_interp_kernel(const float* __restrict__ table,
                                             uint32_t num_curves,
                                             uint32_t table_len,
                                             float t_norm,
                                             float* __restrict__ out) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= num_curves) return;
  const float* row = table + static_cast<size_t>(c) * table_len;
  if (table_len == 1u) {
    out[c] = row[0];
    return;
  }
  const float tc = fminf(fmaxf(t_norm, 0.0f), 1.0f);
  const float pos = tc * static_cast<float>(table_len - 1u);
  const uint32_t i0 = static_cast<uint32_t>(floorf(pos));
  const uint32_t i1 = (i0 + 1u < table_len) ? (i0 + 1u) : (table_len - 1u);
  const float frac = pos - static_cast<float>(i0);
  out[c] = row[i0] + (row[i1] - row[i0]) * frac;
}

__global__ void h3_rmsnorm_f16_vec4_cached_kernel(const float4* __restrict__ x4,
                                                  const uint16_t* __restrict__ scale_f16,
                                                  float4* __restrict__ y4,
                                                  uint32_t dim4,
                                                  uint32_t dim,
                                                  float eps,
                                                  bool scale_aligned8) {
  constexpr uint32_t kMaxCache = 6u;  // Up to dim = 6 * 256 * 4 = 6144 floats cached in registers!
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const float4* xr = x4 + static_cast<size_t>(row) * dim4;
  float4* yr = y4 + static_cast<size_t>(row) * dim4;

  float4 cache[kMaxCache];
  float sum_sq = 0.0f;
  #pragma unroll
  for (uint32_t c = 0u; c < kMaxCache; ++c) {
    const uint32_t i = tid + c * 256u;
    if (i < dim4) {
      const float4 v = xr[i];
      cache[c] = v;
      sum_sq = __fmaf_rn(v.x, v.x, sum_sq);
      sum_sq = __fmaf_rn(v.y, v.y, sum_sq);
      sum_sq = __fmaf_rn(v.z, v.z, sum_sq);
      sum_sq = __fmaf_rn(v.w, v.w, sum_sq);
    }
  }

  double wsum = h3_warp_sum_f64(static_cast<double>(sum_sq));
  __shared__ double smem_sum[8];
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  if (lane == 0u) smem_sum[warp] = wsum;
  __syncthreads();

  __shared__ float s_inv_rms;
  if (warp == 0u) {
    double s = (lane < 8u) ? smem_sum[lane] : 0.0;
    s = h3_warp_sum_f64(s);
    if (lane == 0u) {
      s_inv_rms = rsqrtf(static_cast<float>(s / static_cast<double>(dim)) + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  #pragma unroll
  for (uint32_t c = 0u; c < kMaxCache; ++c) {
    const uint32_t i = tid + c * 256u;
    if (i < dim4) {
      const float4 v = cache[c];
      const float4 sc = h3_load_f16x4(scale_f16 + i * 4u, scale_aligned8);
      yr[i] = make_float4(v.x * inv_rms * sc.x,
                          v.y * inv_rms * sc.y,
                          v.z * inv_rms * sc.z,
                          v.w * inv_rms * sc.w);
    }
  }
}

__global__ void h3_rmsnorm_f16_kernel(const float* __restrict__ x,
                                      const uint16_t* __restrict__ scale_f16,
                                      float* __restrict__ y,
                                      uint32_t dim,
                                      float eps) {
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const float* xr = x + static_cast<size_t>(row) * dim;
  float* yr = y + static_cast<size_t>(row) * dim;

  float sum_sq = 0.0f;
  for (uint32_t i = tid; i < dim; i += blockDim.x) {
    const float v = xr[i];
    sum_sq = __fmaf_rn(v, v, sum_sq);
  }

  double wsum = h3_warp_sum_f64(static_cast<double>(sum_sq));
  __shared__ double smem_sum[8];
  __shared__ float s_inv_rms;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  if (lane == 0u) smem_sum[warp] = wsum;
  __syncthreads();

  if (warp == 0u) {
    const uint32_t num_warps = (blockDim.x + 31u) >> 5;
    double s = (lane < num_warps) ? smem_sum[lane] : 0.0;
    s = h3_warp_sum_f64(s);
    if (lane == 0u) {
      s_inv_rms = rsqrtf(static_cast<float>(s / static_cast<double>(dim)) + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  for (uint32_t i = tid; i < dim; i += blockDim.x) {
    yr[i] = xr[i] * inv_rms * f16_bits_to_f32_dev(scale_f16[i]);
  }
}

// Exact FP32 error-free TwoSum accumulation (double-float, ~48-bit mantissa, 100% full-rate FP32).
__device__ __forceinline__ void h3_df_add(float& hi, float& lo, float x) {
  const float t = __fadd_rn(hi, x);
  const float z = __fsub_rn(t, hi);
  const float e = __fadd_rn(__fsub_rn(hi, __fsub_rn(t, z)), __fsub_rn(x, z));
  hi = t;
  lo = __fadd_rn(lo, e);
}

__global__ void h3_layernorm_f16_vec4_cached_kernel(const float4* __restrict__ x4,
                                                    const uint16_t* __restrict__ scale_f16,
                                                    const uint16_t* __restrict__ bias_f16,
                                                    float4* __restrict__ y4,
                                                    uint32_t dim4,
                                                    uint32_t dim,
                                                    float eps,
                                                    bool scale_aligned8,
                                                    bool bias_aligned8) {
  constexpr uint32_t kMaxCache = 6u;  // Up to dim = 6144 cached in registers (single DRAM read!).
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const float4* xr = x4 + static_cast<size_t>(row) * dim4;
  float4* yr = y4 + static_cast<size_t>(row) * dim4;

  // Single DRAM read into register cache, then zero-division 2-pass exact centered variance
  // (double-float TwoSum per-thread at full FP32 rate + FP64 warp/block merge, immune to offset=1000 & spikes).
  float4 cache[kMaxCache];
  float s_hi = 0.0f, s_lo = 0.0f;
  #pragma unroll
  for (uint32_t c = 0u; c < kMaxCache; ++c) {
    const uint32_t i = tid + c * 256u;
    if (i < dim4) {
      const float4 v = xr[i];
      cache[c] = v;
      h3_df_add(s_hi, s_lo, v.x);
      h3_df_add(s_hi, s_lo, v.y);
      h3_df_add(s_hi, s_lo, v.z);
      h3_df_add(s_hi, s_lo, v.w);
    }
  }

  __shared__ double smem_sum[8];
  __shared__ double smem_var[8];
  __shared__ float s_mean;
  __shared__ float s_inv_std;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  const double wsum = h3_warp_sum_f64(static_cast<double>(s_hi) + static_cast<double>(s_lo));
  if (lane == 0u) smem_sum[warp] = wsum;
  __syncthreads();
  if (warp == 0u) {
    double s = (lane < 8u) ? smem_sum[lane] : 0.0;
    s = h3_warp_sum_f64(s);
    if (lane == 0u) s_mean = static_cast<float>(s / static_cast<double>(dim));
  }
  __syncthreads();
  const float mean = s_mean;

  float v_hi = 0.0f, v_lo = 0.0f;
  #pragma unroll
  for (uint32_t c = 0u; c < kMaxCache; ++c) {
    const uint32_t i = tid + c * 256u;
    if (i < dim4) {
      const float4 v = cache[c];
      const float d0 = v.x - mean;
      const float d1 = v.y - mean;
      const float d2 = v.z - mean;
      const float d3 = v.w - mean;
      h3_df_add(v_hi, v_lo, __fmul_rn(d0, d0));
      h3_df_add(v_hi, v_lo, __fmul_rn(d1, d1));
      h3_df_add(v_hi, v_lo, __fmul_rn(d2, d2));
      h3_df_add(v_hi, v_lo, __fmul_rn(d3, d3));
    }
  }

  const double wvar = h3_warp_sum_f64(static_cast<double>(v_hi) + static_cast<double>(v_lo));
  if (lane == 0u) smem_var[warp] = wvar;
  __syncthreads();
  if (warp == 0u) {
    double sq = (lane < 8u) ? smem_var[lane] : 0.0;
    sq = h3_warp_sum_f64(sq);
    if (lane == 0u) s_inv_std = rsqrtf(static_cast<float>(sq / static_cast<double>(dim)) + eps);
  }
  __syncthreads();
  const float inv_std = s_inv_std;

  #pragma unroll
  for (uint32_t c = 0u; c < kMaxCache; ++c) {
    const uint32_t i = tid + c * 256u;
    if (i < dim4) {
      const float4 v = cache[c];
      const float4 sc = h3_load_f16x4(scale_f16 + i * 4u, scale_aligned8);
      if (bias_f16) {
        const float4 bi = h3_load_f16x4(bias_f16 + i * 4u, bias_aligned8);
        yr[i] = make_float4((v.x - mean) * inv_std * sc.x + bi.x,
                            (v.y - mean) * inv_std * sc.y + bi.y,
                            (v.z - mean) * inv_std * sc.z + bi.z,
                            (v.w - mean) * inv_std * sc.w + bi.w);
      } else {
        yr[i] = make_float4((v.x - mean) * inv_std * sc.x,
                            (v.y - mean) * inv_std * sc.y,
                            (v.z - mean) * inv_std * sc.z,
                            (v.w - mean) * inv_std * sc.w);
      }
    }
  }
}

__global__ void h3_layernorm_f16_kernel(const float* __restrict__ x,
                                        const uint16_t* __restrict__ scale_f16,
                                        const uint16_t* __restrict__ bias_f16,
                                        float* __restrict__ y,
                                        uint32_t dim,
                                        float eps) {
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const float* xr = x + static_cast<size_t>(row) * dim;
  float* yr = y + static_cast<size_t>(row) * dim;
  // Separate shared arrays for pass 1 & pass 2 to eliminate WAR race between warps.
  __shared__ double smem_sum[8];
  __shared__ double smem_var[8];
  __shared__ float s_mean;
  __shared__ float s_inv_std;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t num_warps = (blockDim.x + 31u) >> 5;

  // Pass 1: stable mean reduction (double-float TwoSum at full FP32 rate + FP64 warp/block merge).
  float s_hi = 0.0f, s_lo = 0.0f;
  for (uint32_t i = tid; i < dim; i += blockDim.x) h3_df_add(s_hi, s_lo, xr[i]);
  const double wsum = h3_warp_sum_f64(static_cast<double>(s_hi) + static_cast<double>(s_lo));
  if (lane == 0u) smem_sum[warp] = wsum;
  __syncthreads();
  if (warp == 0u) {
    double s = (lane < num_warps) ? smem_sum[lane] : 0.0;
    s = h3_warp_sum_f64(s);
    if (lane == 0u) s_mean = static_cast<float>(s / static_cast<double>(dim));
  }
  __syncthreads();
  const float mean = s_mean;

  // Pass 2: centered variance reduction (double-float TwoSum, immune to cancellation & outliers).
  float v_hi = 0.0f, v_lo = 0.0f;
  for (uint32_t i = tid; i < dim; i += blockDim.x) {
    const float d = xr[i] - mean;
    h3_df_add(v_hi, v_lo, __fmul_rn(d, d));
  }
  const double wvar = h3_warp_sum_f64(static_cast<double>(v_hi) + static_cast<double>(v_lo));
  if (lane == 0u) smem_var[warp] = wvar;
  __syncthreads();
  if (warp == 0u) {
    double sq = (lane < num_warps) ? smem_var[lane] : 0.0;
    sq = h3_warp_sum_f64(sq);
    if (lane == 0u) s_inv_std = rsqrtf(static_cast<float>(sq / static_cast<double>(dim)) + eps);
  }
  __syncthreads();
  const float inv_std = s_inv_std;

  for (uint32_t i = tid; i < dim; i += blockDim.x) {
    const float sc = f16_bits_to_f32_dev(scale_f16[i]);
    const float bi = bias_f16 ? f16_bits_to_f32_dev(bias_f16[i]) : 0.0f;
    yr[i] = (xr[i] - mean) * inv_std * sc + bi;
  }
}

__global__ void h3_residual_scale_add_f16_kernel(const float* x,
                                                 const float* __restrict__ delta,
                                                 const uint16_t* __restrict__ scale_f16,
                                                 float* y,
                                                 uint32_t rows,
                                                 uint32_t dim) {
  const uint32_t row = blockIdx.y;
  const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || col >= dim) return;
  const size_t idx = static_cast<size_t>(row) * dim + col;
  y[idx] = __fmaf_rn(f16_bits_to_f32_dev(scale_f16[col]), delta[idx], x[idx]);
}

__global__ void h3_rope_3d_apply_kernel(const float* __restrict__ x,
                                        const float* __restrict__ coords,
                                        const float* __restrict__ inv_freq_t,
                                        const float* __restrict__ inv_freq_h,
                                        const float* __restrict__ inv_freq_w,
                                        float* __restrict__ y,
                                        uint32_t heads,
                                        uint32_t dim_t,
                                        uint32_t dim_h,
                                        uint32_t dim_w) {
  const uint32_t tok = blockIdx.y;
  const uint32_t h = blockIdx.x;
  if (h >= heads) return;

  const uint32_t head_dim = dim_t + dim_h + dim_w;
  const uint32_t half_dim = head_dim >> 1;
  const uint32_t half_t = dim_t >> 1;
  const uint32_t half_h = dim_h >> 1;

  const float ct = coords[static_cast<size_t>(tok) * 3u + 0u];
  const float ch = coords[static_cast<size_t>(tok) * 3u + 1u];
  const float cw = coords[static_cast<size_t>(tok) * 3u + 2u];

  const size_t base = (static_cast<size_t>(tok) * heads + h) * head_dim;
  const float* xh = x + base;
  float* yh = y + base;

  for (uint32_t p = threadIdx.x; p < half_dim; p += blockDim.x) {
    float angle = 0.0f;
    if (p < half_t) {
      angle = ct * inv_freq_t[p];
    } else if (p < half_t + half_h) {
      angle = ch * inv_freq_h[p - half_t];
    } else {
      angle = cw * inv_freq_w[p - half_t - half_h];
    }
    float s = 0.0f, c = 1.0f;
    h3_fast_sincosf(angle, s, c);
    const float x0 = xh[p * 2u];
    const float x1 = xh[p * 2u + 1u];
    yh[p * 2u] = x0 * c - x1 * s;
    yh[p * 2u + 1u] = x0 * s + x1 * c;
  }
}

inline float bf16_bits_to_f32_host(uint16_t b) noexcept {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

__device__ __forceinline__ float bf16_bits_to_f32_dev(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// Warp-per-output (token, row) batched F16 GEMM (covers H3 ViT-VAE, adaln_proj, patch_proj).
// Warp-per-(row, tile of 8 tokens) batched F16 GEMM: loads each weight once per 8 tokens.
__global__ void h3_f16_gemm_kernel(const uint16_t* __restrict__ w_f16,
                                   const uint16_t* __restrict__ bias_f16,
                                   const float* __restrict__ x,
                                   float* __restrict__ y,
                                   uint32_t m_tokens,
                                   uint32_t n_rows,
                                   uint32_t k_cols) {
  constexpr uint32_t kTm = 8u;
  const uint32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t tok_base = blockIdx.y * kTm;
  if (row >= n_rows || tok_base >= m_tokens) return;
  const uint32_t t_cnt = min(kTm, m_tokens - tok_base);

  const uint16_t* wrow = w_f16 + static_cast<size_t>(row) * k_cols;
  float acc[kTm] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t k = lane; k < k_cols; k += 32u) {
    const float wv = f16_bits_to_f32_dev(wrow[k]);
    #pragma unroll
    for (uint32_t tm = 0; tm < kTm; ++tm) {
      if (tm < t_cnt) acc[tm] += wv * x[static_cast<size_t>(tok_base + tm) * k_cols + k];
    }
  }
  const float bias = bias_f16 ? f16_bits_to_f32_dev(bias_f16[row]) : 0.0f;
  #pragma unroll
  for (uint32_t tm = 0; tm < kTm; ++tm) {
    if (tm < t_cnt) {
      float a = acc[tm];
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_down_sync(0xFFFFFFFFu, a, offset);
      }
      if (lane == 0u) y[static_cast<size_t>(tok_base + tm) * n_rows + row] = a + bias;
    }
  }
}

// Warp-per-(row, tile of 8 tokens) batched BF16 GEMM (small-M fallback, loads each weight once per 8 tokens).
__global__ void h3_bf16_gemm_kernel(const uint16_t* __restrict__ w_bf16,
                                    const uint16_t* __restrict__ bias_bf16,
                                    const float* __restrict__ x,
                                    float* __restrict__ y,
                                    uint32_t m_tokens,
                                    uint32_t n_rows,
                                    uint32_t k_cols) {
  constexpr uint32_t kTm = 8u;
  const uint32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t tok_base = blockIdx.y * kTm;
  if (row >= n_rows || tok_base >= m_tokens) return;
  const uint32_t t_cnt = min(kTm, m_tokens - tok_base);

  const uint16_t* wrow = w_bf16 + static_cast<size_t>(row) * k_cols;
  float acc[kTm] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t k = lane; k < k_cols; k += 32u) {
    const float wv = bf16_bits_to_f32_dev(wrow[k]);
    #pragma unroll
    for (uint32_t tm = 0; tm < kTm; ++tm) {
      if (tm < t_cnt) acc[tm] = __fmaf_rn(wv, x[static_cast<size_t>(tok_base + tm) * k_cols + k], acc[tm]);
    }
  }
  const float bias = bias_bf16 ? bf16_bits_to_f32_dev(bias_bf16[row]) : 0.0f;
  #pragma unroll
  for (uint32_t tm = 0; tm < kTm; ++tm) {
    if (tm < t_cnt) {
      float a = acc[tm];
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_down_sync(0xFFFFFFFFu, a, offset);
      }
      if (lane == 0u) y[static_cast<size_t>(tok_base + tm) * n_rows + row] = a + bias;
    }
  }
}

__host__ __device__ __forceinline__ int8_t unpack_q3k_scale_h3(const uint8_t scales[12], int idx) {
  uint32_t lo4 = 0;
  uint32_t hi2 = 0;
  if (idx < 8) {
    lo4 = scales[idx] & 0x0Fu;
    hi2 = (scales[8 + (idx & 3)] >> (2 * (idx >> 2))) & 0x03u;
  } else {
    const int k = idx - 8;
    lo4 = scales[k] >> 4;
    hi2 = (scales[8 + (k & 3)] >> (4 + 2 * (k >> 2))) & 0x03u;
  }
  return static_cast<int8_t>(static_cast<int>(lo4 | (hi2 << 4)) - 32);
}

// Standard GGML IQ2_XXS 8-magnitude codebook (256 entries, 2 KiB, verified against Strata format spec).
static constexpr uint64_t kIq2XxsGridHost[256] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x08080808082b0808ULL,
    0x08080808082b082bULL, 0x08080808082b2b08ULL, 0x08080808082b2b2bULL, 0x0808080819080819ULL,
    0x0808080819081908ULL, 0x0808080819190808ULL, 0x0808080819192b08ULL, 0x08080808192b0819ULL,
    0x08080808192b1908ULL, 0x080808082b080808ULL, 0x080808082b08082bULL, 0x080808082b082b2bULL,
    0x080808082b2b082bULL, 0x0808081908080819ULL, 0x0808081908081908ULL, 0x0808081908190808ULL,
    0x0808081908191919ULL, 0x0808081919080808ULL, 0x080808192b081908ULL, 0x080808192b192b08ULL,
    0x0808082b08080808ULL, 0x0808082b0808082bULL, 0x0808082b082b082bULL, 0x0808082b2b08082bULL,
    0x0808190808080819ULL, 0x0808190808081908ULL, 0x0808190808190808ULL, 0x08081908082b0819ULL,
    0x08081908082b1908ULL, 0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819082b08ULL,
    0x08081908192b0808ULL, 0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b190808ULL,
    0x080819082b2b1908ULL, 0x0808191908080808ULL, 0x080819190808082bULL, 0x0808191908082b08ULL,
    0x08081919082b0808ULL, 0x080819191908192bULL, 0x08081919192b2b19ULL, 0x080819192b080808ULL,
    0x080819192b190819ULL, 0x0808192b08082b19ULL, 0x0808192b08190808ULL, 0x0808192b19080808ULL,
    0x0808192b2b081908ULL, 0x0808192b2b2b1908ULL, 0x08082b0808080808ULL, 0x08082b0808081919ULL,
    0x08082b0808082b08ULL, 0x08082b0808191908ULL, 0x08082b08082b2b08ULL, 0x08082b0819080819ULL,
    0x08082b0819081908ULL, 0x08082b0819190808ULL, 0x08082b081919082bULL, 0x08082b082b082b08ULL,
    0x08082b1908081908ULL, 0x08082b1919080808ULL, 0x08082b2b0808082bULL, 0x08082b2b08191908ULL,
    0x0819080808080819ULL, 0x0819080808081908ULL, 0x0819080808190808ULL, 0x08190808082b0819ULL,
    0x0819080819080808ULL, 0x08190808192b0808ULL, 0x081908082b081908ULL, 0x081908082b190808ULL,
    0x081908082b191919ULL, 0x0819081908080808ULL, 0x0819081908082b08ULL, 0x08190819082b0808ULL,
    0x0819081919190808ULL, 0x0819081919192b2bULL, 0x081908192b080808ULL, 0x0819082b082b1908ULL,
    0x0819082b19081919ULL, 0x0819190808080808ULL, 0x0819190808082b08ULL, 0x08191908082b0808ULL,
    0x08191908082b1919ULL, 0x0819190819082b19ULL, 0x081919082b080808ULL, 0x0819191908192b08ULL,
    0x08191919192b082bULL, 0x0819192b08080808ULL, 0x0819192b0819192bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b0808190808ULL, 0x08192b0819080808ULL, 0x08192b082b080819ULL,
    0x08192b1908080808ULL, 0x08192b1908081919ULL, 0x08192b192b2b0808ULL, 0x08192b2b19190819ULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808082b2bULL, 0x082b080819081908ULL,
    0x082b0808192b0819ULL, 0x082b08082b080808ULL, 0x082b08082b08082bULL, 0x082b0819082b2b19ULL,
    0x082b081919082b08ULL, 0x082b082b08080808ULL, 0x082b082b0808082bULL, 0x082b190808080819ULL,
    0x082b190808081908ULL, 0x082b190808190808ULL, 0x082b190819080808ULL, 0x082b19081919192bULL,
    0x082b191908080808ULL, 0x082b191919080819ULL, 0x082b1919192b1908ULL, 0x082b192b2b190808ULL,
    0x082b2b0808082b08ULL, 0x082b2b08082b0808ULL, 0x082b2b082b191908ULL, 0x082b2b2b19081908ULL,
    0x1908080808080819ULL, 0x1908080808081908ULL, 0x1908080808190808ULL, 0x1908080808192b08ULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x1908080819080808ULL, 0x1908080819082b08ULL,
    0x190808081919192bULL, 0x19080808192b0808ULL, 0x190808082b080819ULL, 0x190808082b081908ULL,
    0x190808082b190808ULL, 0x1908081908080808ULL, 0x19080819082b0808ULL, 0x19080819192b0819ULL,
    0x190808192b080808ULL, 0x190808192b081919ULL, 0x1908082b08080819ULL, 0x1908082b08190808ULL,
    0x1908082b19082b08ULL, 0x1908082b1919192bULL, 0x1908082b192b2b08ULL, 0x1908190808080808ULL,
    0x1908190808082b08ULL, 0x19081908082b0808ULL, 0x190819082b080808ULL, 0x190819082b192b19ULL,
    0x190819190819082bULL, 0x19081919082b1908ULL, 0x1908192b08080808ULL, 0x19082b0808080819ULL,
    0x19082b0808081908ULL, 0x19082b0808190808ULL, 0x19082b0819080808ULL, 0x19082b0819081919ULL,
    0x19082b1908080808ULL, 0x19082b1919192b08ULL, 0x19082b19192b0819ULL, 0x19082b192b08082bULL,
    0x19082b2b19081919ULL, 0x19082b2b2b190808ULL, 0x1919080808080808ULL, 0x1919080808082b08ULL,
    0x1919080808190819ULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x191908082b080808ULL,
    0x191908082b082b08ULL, 0x1919081908081908ULL, 0x191908191908082bULL, 0x191908192b2b1908ULL,
    0x1919082b2b190819ULL, 0x191919082b190808ULL, 0x191919082b19082bULL, 0x1919191908082b2bULL,
    0x1919192b08080819ULL, 0x1919192b19191908ULL, 0x19192b0808080808ULL, 0x19192b0808190819ULL,
    0x19192b0808192b19ULL, 0x19192b08192b1908ULL, 0x19192b1919080808ULL, 0x19192b2b08082b08ULL,
    0x192b080808081908ULL, 0x192b080808190808ULL, 0x192b080819080808ULL, 0x192b0808192b2b08ULL,
    0x192b081908080808ULL, 0x192b081919191919ULL, 0x192b082b08192b08ULL, 0x192b082b192b0808ULL,
    0x192b190808080808ULL, 0x192b190808081919ULL, 0x192b191908190808ULL, 0x192b19190819082bULL,
    0x192b19192b081908ULL, 0x192b2b081908082bULL, 0x2b08080808080808ULL, 0x2b0808080808082bULL,
    0x2b08080808082b2bULL, 0x2b08080819080819ULL, 0x2b0808082b08082bULL, 0x2b08081908081908ULL,
    0x2b08081908192b08ULL, 0x2b08081919080808ULL, 0x2b08082b08190819ULL, 0x2b08190808080819ULL,
    0x2b08190808081908ULL, 0x2b08190808190808ULL, 0x2b08190808191919ULL, 0x2b08190819080808ULL,
    0x2b081908192b0808ULL, 0x2b08191908080808ULL, 0x2b0819191908192bULL, 0x2b0819192b191908ULL,
    0x2b08192b08082b19ULL, 0x2b08192b19080808ULL, 0x2b08192b192b0808ULL, 0x2b082b080808082bULL,
    0x2b082b1908081908ULL, 0x2b082b2b08190819ULL, 0x2b19080808081908ULL, 0x2b19080808190808ULL,
    0x2b190808082b1908ULL, 0x2b19080819080808ULL, 0x2b1908082b2b0819ULL, 0x2b1908190819192bULL,
    0x2b1908192b080808ULL, 0x2b19082b19081919ULL, 0x2b19190808080808ULL, 0x2b191908082b082bULL,
    0x2b19190819081908ULL, 0x2b19191919190819ULL, 0x2b192b082b080819ULL, 0x2b192b19082b0808ULL,
    0x2b2b08080808082bULL, 0x2b2b080819190808ULL, 0x2b2b08082b081919ULL, 0x2b2b081908082b19ULL,
    0x2b2b082b08080808ULL, 0x2b2b190808192b08ULL, 0x2b2b2b0819190808ULL, 0x2b2b2b1908081908ULL,
};

__constant__ uint64_t c_iq2xxs_grid[256] = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x08080808082b0808ULL,
    0x08080808082b082bULL, 0x08080808082b2b08ULL, 0x08080808082b2b2bULL, 0x0808080819080819ULL,
    0x0808080819081908ULL, 0x0808080819190808ULL, 0x0808080819192b08ULL, 0x08080808192b0819ULL,
    0x08080808192b1908ULL, 0x080808082b080808ULL, 0x080808082b08082bULL, 0x080808082b082b2bULL,
    0x080808082b2b082bULL, 0x0808081908080819ULL, 0x0808081908081908ULL, 0x0808081908190808ULL,
    0x0808081908191919ULL, 0x0808081919080808ULL, 0x080808192b081908ULL, 0x080808192b192b08ULL,
    0x0808082b08080808ULL, 0x0808082b0808082bULL, 0x0808082b082b082bULL, 0x0808082b2b08082bULL,
    0x0808190808080819ULL, 0x0808190808081908ULL, 0x0808190808190808ULL, 0x08081908082b0819ULL,
    0x08081908082b1908ULL, 0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819082b08ULL,
    0x08081908192b0808ULL, 0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b190808ULL,
    0x080819082b2b1908ULL, 0x0808191908080808ULL, 0x080819190808082bULL, 0x0808191908082b08ULL,
    0x08081919082b0808ULL, 0x080819191908192bULL, 0x08081919192b2b19ULL, 0x080819192b080808ULL,
    0x080819192b190819ULL, 0x0808192b08082b19ULL, 0x0808192b08190808ULL, 0x0808192b19080808ULL,
    0x0808192b2b081908ULL, 0x0808192b2b2b1908ULL, 0x08082b0808080808ULL, 0x08082b0808081919ULL,
    0x08082b0808082b08ULL, 0x08082b0808191908ULL, 0x08082b08082b2b08ULL, 0x08082b0819080819ULL,
    0x08082b0819081908ULL, 0x08082b0819190808ULL, 0x08082b081919082bULL, 0x08082b082b082b08ULL,
    0x08082b1908081908ULL, 0x08082b1919080808ULL, 0x08082b2b0808082bULL, 0x08082b2b08191908ULL,
    0x0819080808080819ULL, 0x0819080808081908ULL, 0x0819080808190808ULL, 0x08190808082b0819ULL,
    0x0819080819080808ULL, 0x08190808192b0808ULL, 0x081908082b081908ULL, 0x081908082b190808ULL,
    0x081908082b191919ULL, 0x0819081908080808ULL, 0x0819081908082b08ULL, 0x08190819082b0808ULL,
    0x0819081919190808ULL, 0x0819081919192b2bULL, 0x081908192b080808ULL, 0x0819082b082b1908ULL,
    0x0819082b19081919ULL, 0x0819190808080808ULL, 0x0819190808082b08ULL, 0x08191908082b0808ULL,
    0x08191908082b1919ULL, 0x0819190819082b19ULL, 0x081919082b080808ULL, 0x0819191908192b08ULL,
    0x08191919192b082bULL, 0x0819192b08080808ULL, 0x0819192b0819192bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b0808190808ULL, 0x08192b0819080808ULL, 0x08192b082b080819ULL,
    0x08192b1908080808ULL, 0x08192b1908081919ULL, 0x08192b192b2b0808ULL, 0x08192b2b19190819ULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808082b2bULL, 0x082b080819081908ULL,
    0x082b0808192b0819ULL, 0x082b08082b080808ULL, 0x082b08082b08082bULL, 0x082b0819082b2b19ULL,
    0x082b081919082b08ULL, 0x082b082b08080808ULL, 0x082b082b0808082bULL, 0x082b190808080819ULL,
    0x082b190808081908ULL, 0x082b190808190808ULL, 0x082b190819080808ULL, 0x082b19081919192bULL,
    0x082b191908080808ULL, 0x082b191919080819ULL, 0x082b1919192b1908ULL, 0x082b192b2b190808ULL,
    0x082b2b0808082b08ULL, 0x082b2b08082b0808ULL, 0x082b2b082b191908ULL, 0x082b2b2b19081908ULL,
    0x1908080808080819ULL, 0x1908080808081908ULL, 0x1908080808190808ULL, 0x1908080808192b08ULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x1908080819080808ULL, 0x1908080819082b08ULL,
    0x190808081919192bULL, 0x19080808192b0808ULL, 0x190808082b080819ULL, 0x190808082b081908ULL,
    0x190808082b190808ULL, 0x1908081908080808ULL, 0x19080819082b0808ULL, 0x19080819192b0819ULL,
    0x190808192b080808ULL, 0x190808192b081919ULL, 0x1908082b08080819ULL, 0x1908082b08190808ULL,
    0x1908082b19082b08ULL, 0x1908082b1919192bULL, 0x1908082b192b2b08ULL, 0x1908190808080808ULL,
    0x1908190808082b08ULL, 0x19081908082b0808ULL, 0x190819082b080808ULL, 0x190819082b192b19ULL,
    0x190819190819082bULL, 0x19081919082b1908ULL, 0x1908192b08080808ULL, 0x19082b0808080819ULL,
    0x19082b0808081908ULL, 0x19082b0808190808ULL, 0x19082b0819080808ULL, 0x19082b0819081919ULL,
    0x19082b1908080808ULL, 0x19082b1919192b08ULL, 0x19082b19192b0819ULL, 0x19082b192b08082bULL,
    0x19082b2b19081919ULL, 0x19082b2b2b190808ULL, 0x1919080808080808ULL, 0x1919080808082b08ULL,
    0x1919080808190819ULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x191908082b080808ULL,
    0x191908082b082b08ULL, 0x1919081908081908ULL, 0x191908191908082bULL, 0x191908192b2b1908ULL,
    0x1919082b2b190819ULL, 0x191919082b190808ULL, 0x191919082b19082bULL, 0x1919191908082b2bULL,
    0x1919192b08080819ULL, 0x1919192b19191908ULL, 0x19192b0808080808ULL, 0x19192b0808190819ULL,
    0x19192b0808192b19ULL, 0x19192b08192b1908ULL, 0x19192b1919080808ULL, 0x19192b2b08082b08ULL,
    0x192b080808081908ULL, 0x192b080808190808ULL, 0x192b080819080808ULL, 0x192b0808192b2b08ULL,
    0x192b081908080808ULL, 0x192b081919191919ULL, 0x192b082b08192b08ULL, 0x192b082b192b0808ULL,
    0x192b190808080808ULL, 0x192b190808081919ULL, 0x192b191908190808ULL, 0x192b19190819082bULL,
    0x192b19192b081908ULL, 0x192b2b081908082bULL, 0x2b08080808080808ULL, 0x2b0808080808082bULL,
    0x2b08080808082b2bULL, 0x2b08080819080819ULL, 0x2b0808082b08082bULL, 0x2b08081908081908ULL,
    0x2b08081908192b08ULL, 0x2b08081919080808ULL, 0x2b08082b08190819ULL, 0x2b08190808080819ULL,
    0x2b08190808081908ULL, 0x2b08190808190808ULL, 0x2b08190808191919ULL, 0x2b08190819080808ULL,
    0x2b081908192b0808ULL, 0x2b08191908080808ULL, 0x2b0819191908192bULL, 0x2b0819192b191908ULL,
    0x2b08192b08082b19ULL, 0x2b08192b19080808ULL, 0x2b08192b192b0808ULL, 0x2b082b080808082bULL,
    0x2b082b1908081908ULL, 0x2b082b2b08190819ULL, 0x2b19080808081908ULL, 0x2b19080808190808ULL,
    0x2b190808082b1908ULL, 0x2b19080819080808ULL, 0x2b1908082b2b0819ULL, 0x2b1908190819192bULL,
    0x2b1908192b080808ULL, 0x2b19082b19081919ULL, 0x2b19190808080808ULL, 0x2b191908082b082bULL,
    0x2b19190819081908ULL, 0x2b19191919190819ULL, 0x2b192b082b080819ULL, 0x2b192b19082b0808ULL,
    0x2b2b08080808082bULL, 0x2b2b080819190808ULL, 0x2b2b08082b081919ULL, 0x2b2b081908082b19ULL,
    0x2b2b082b08080808ULL, 0x2b2b190808192b08ULL, 0x2b2b2b0819190808ULL, 0x2b2b2b1908081908ULL,
};

// Parity sign reconstruction (matches GGML ksigns_iq2xs without a lookup table).
__host__ __device__ __forceinline__ uint8_t iq2_parity_signs(uint32_t s7) noexcept {
  uint32_t v = s7 & 127u;
  uint32_t p = v;
  p ^= p >> 4;
  p ^= p >> 2;
  p ^= p >> 1;
  return static_cast<uint8_t>(v | ((p & 1u) << 7));
}

// Fast M=1 IQ2_XXS GEMV: 8 warps/block (2 rows/warp = 16 rows/block), split 32-bit SMEM codebook,
// branchless IEEE-754 sign flip, 32 lanes = 1 full 256-weight superblock per pass.
template <bool XAligned16>
__global__ void h3_iq2xxs_gemv_m1_kernel(const BlockIQ2XXS* __restrict__ w,
                                         const float* __restrict__ x,
                                         float* __restrict__ y,
                                         uint32_t n_rows,
                                         uint32_t k_cols) {
  __shared__ uint32_t s_grid_lo[256];
  __shared__ uint32_t s_grid_hi[256];
  const uint32_t tid = threadIdx.x;
  const uint64_t g_init = c_iq2xxs_grid[tid];
  s_grid_lo[tid] = static_cast<uint32_t>(g_init);
  s_grid_hi[tid] = static_cast<uint32_t>(g_init >> 32);
  __syncthreads();

  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t row0 = (blockIdx.x * 8u + warp_id) * 2u;
  const uint32_t row1 = row0 + 1u;
  if (row0 >= n_rows) return;
  const bool has_row1 = (row1 < n_rows);

  const uint32_t nb = k_cols / kQkK;
  const BlockIQ2XXS* wrow0 = w + static_cast<size_t>(row0) * nb;
  const BlockIQ2XXS* wrow1 = has_row1 ? (w + static_cast<size_t>(row1) * nb) : nullptr;

  const uint32_t g = lane >> 2;
  const uint32_t sub = lane & 3u;
  const uint32_t x_off = lane * 8u;

  auto signed_mag = [](uint32_t byte_val, uint32_t sgn_bit) -> float {
    const float m = sm86::i2f_exact(static_cast<int>(byte_val));
    return __uint_as_float(__float_as_uint(m) ^ (sgn_bit << 31));
  };

  auto dot8_iq2 = [&](const BlockIQ2XXS& blk, float4 xv0, float4 xv1) -> float {
    const float d = f16_bits_to_f32_dev(blk.d);
    const uint16_t* qg = blk.qs + g * 4u;
    const uint32_t aux0 = static_cast<uint32_t>(qg[0]) | (static_cast<uint32_t>(qg[1]) << 16);
    const uint32_t aux1 = static_cast<uint32_t>(qg[2]) | (static_cast<uint32_t>(qg[3]) << 16);
    const float db = d * sm86::i2f_exact(static_cast<int>(2u * (aux1 >> 28) + 1u)) * 0.125f;
    const uint32_t idx = (aux0 >> (8u * sub)) & 0xFFu;
    const uint32_t glo = s_grid_lo[idx];
    const uint32_t ghi = s_grid_hi[idx];
    const uint32_t sgn = iq2_parity_signs(aux1 >> (7u * sub));
    float dot = signed_mag(glo & 0xFFu, sgn & 1u) * xv0.x;
    dot = __fmaf_rn(signed_mag((glo >> 8) & 0xFFu, (sgn >> 1) & 1u), xv0.y, dot);
    dot = __fmaf_rn(signed_mag((glo >> 16) & 0xFFu, (sgn >> 2) & 1u), xv0.z, dot);
    dot = __fmaf_rn(signed_mag((glo >> 24) & 0xFFu, (sgn >> 3) & 1u), xv0.w, dot);
    dot = __fmaf_rn(signed_mag(ghi & 0xFFu, (sgn >> 4) & 1u), xv1.x, dot);
    dot = __fmaf_rn(signed_mag((ghi >> 8) & 0xFFu, (sgn >> 5) & 1u), xv1.y, dot);
    dot = __fmaf_rn(signed_mag((ghi >> 16) & 0xFFu, (sgn >> 6) & 1u), xv1.z, dot);
    dot = __fmaf_rn(signed_mag((ghi >> 24) & 0xFFu, (sgn >> 7) & 1u), xv1.w, dot);
    return db * dot;
  };

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint32_t b = 0; b < nb; ++b) {
    const float* xp = x + static_cast<size_t>(b) * kQkK + x_off;
    float4 xv0, xv1;
    if constexpr (XAligned16) {
      xv0 = __ldg(reinterpret_cast<const float4*>(xp));
      xv1 = __ldg(reinterpret_cast<const float4*>(xp + 4u));
    } else {
      xv0 = make_float4(xp[0], xp[1], xp[2], xp[3]);
      xv1 = make_float4(xp[4], xp[5], xp[6], xp[7]);
    }
    acc0 += dot8_iq2(wrow0[b], xv0, xv1);
    if (has_row1) acc1 += dot8_iq2(wrow1[b], xv0, xv1);
  }

  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
  }
  if (lane == 0u) {
    y[row0] = acc0;
    if (has_row1) y[row1] = acc1;
  }
}

// Warp-per-(row, tile of 8 tokens) batched IQ2_XXS GEMM with SMEM-cached codebook (small-M fallback).
__global__ void h3_iq2xxs_gemm_kernel(const BlockIQ2XXS* __restrict__ w,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t m_tokens,
                                      uint32_t n_rows,
                                      uint32_t k_cols) {
  constexpr uint32_t kTm = 8u;
  __shared__ uint64_t s_grid[256];
  for (uint32_t i = threadIdx.x; i < 256u; i += blockDim.x) {
    s_grid[i] = c_iq2xxs_grid[i];
  }
  __syncthreads();

  const uint32_t row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t tok_base = blockIdx.y * kTm;
  if (row >= n_rows || tok_base >= m_tokens) return;
  const uint32_t t_cnt = min(kTm, m_tokens - tok_base);

  const uint32_t nb = k_cols / kQkK;
  const BlockIQ2XXS* wrow = w + static_cast<size_t>(row) * nb;

  const uint32_t sub = lane >> 3;   // 0..3 (which of the 4 8-weight grid entries in a group)
  const uint32_t elem = lane & 7u;  // 0..7 (which byte inside the uint64_t grid entry)

  float acc[kTm] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t b = 0; b < nb; ++b) {
    const BlockIQ2XXS& blk = wrow[b];
    const float d = f16_bits_to_f32_dev(h3_load_u16_a1(reinterpret_cast<const uint8_t*>(&blk.d)));
    const uint32_t k_base = b * kQkK;

    for (uint32_t g = 0; g < 8u; ++g) {
      const uint8_t* qb = reinterpret_cast<const uint8_t*>(blk.qs + g * 4u);
      const uint32_t aux0 = h3_load_u32_a1(qb);
      const uint32_t aux1 = h3_load_u32_a1(qb + 4u);
      const float db = d * sm86::i2f_exact(static_cast<int>(2u * (aux1 >> 28) + 1u)) * 0.125f;
      const uint32_t g_idx = (aux0 >> (8u * sub)) & 0xFFu;
      const uint8_t sgn = iq2_parity_signs(aux1 >> (7u * sub));
      const float mag = sm86::i2f_exact(static_cast<int>((s_grid[g_idx] >> (8u * elem)) & 0xFFu));
      const float wv = ((sgn >> elem) & 1u) ? (-db * mag) : (db * mag);
      const uint32_t k_col = k_base + g * 32u + lane;
      #pragma unroll
      for (uint32_t tm = 0; tm < kTm; ++tm) {
        if (tm < t_cnt) acc[tm] = __fmaf_rn(wv, x[static_cast<size_t>(tok_base + tm) * k_cols + k_col], acc[tm]);
      }
    }
  }
  #pragma unroll
  for (uint32_t tm = 0; tm < kTm; ++tm) {
    if (tm < t_cnt) {
      float a = acc[tm];
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_down_sync(0xFFFFFFFFu, a, offset);
      }
      if (lane == 0u) y[static_cast<size_t>(tok_base + tm) * n_rows + row] = a;
    }
  }
}

// Fast M=1 Q2_K GEMV: 4 warps/block (2 rows/warp = 8 rows/block -> 512 blocks at N=4096),
// 16 lanes = 1 full 64B BlockQ2K::qs (2 superblocks in parallel per warp pass, templated
// alignment + 32-bit packed {d, dmin} and 2x32-bit packed scales loads, zero inner branches).
template <bool WAligned4, bool XAligned16>
__global__ void h3_q2k_gemv_m1_kernel(const BlockQ2K* __restrict__ w,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t n_rows,
                                      uint32_t k_cols) {
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row0 = (blockIdx.x * 4u + warp_id) * 2u;
  const uint32_t row1 = row0 + 1u;
  if (row0 >= n_rows) return;
  const bool has_row1 = (row1 < n_rows);

  const uint32_t nb = k_cols / kQkK;
  const BlockQ2K* wrow0 = w + static_cast<size_t>(row0) * nb;
  const BlockQ2K* wrow1 = has_row1 ? (w + static_cast<size_t>(row1) * nb) : nullptr;

  const uint32_t sb_off = lane >> 4;          // 0..1 (2 superblocks per warp pass)
  const uint32_t l16 = lane & 15u;            // 0..15 -> 1 uint32 (4 bytes) of blk.qs[0..63]
  const uint32_t h = l16 >> 3;                // 0..1
  const uint32_t l0 = (l16 & 7u) * 4u;        // 0, 4, 8, ..., 28
  const uint32_t sub = l0 >> 4;               // 0..1
  const uint32_t q_off = h * 32u + l0;

  auto dot16_q2k = [&](const BlockQ2K& blk,
                       float4 xv0, float4 xv1, float4 xv2, float4 xv3,
                       float xs0, float xs1, float xs2, float xs3) -> float {
    float d, dmin;
    uint32_t qw;
    uint32_t sw0, sw1;
    if constexpr (WAligned4) {
      static_assert(offsetof(BlockQ2K, d) % 4 == 0 && offsetof(BlockQ2K, dmin) == offsetof(BlockQ2K, d) + 2,
                    "BlockQ2K {d, dmin} must be contiguous and 4-byte aligned for packed uint32 load");
      const float2 dd = h3_u32_half2_to_float2(__ldg(reinterpret_cast<const uint32_t*>(&blk.d)));
      d = dd.x;
      dmin = dd.y;
      qw = __ldg(reinterpret_cast<const uint32_t*>(blk.qs + q_off));
      const uint32_t* sp = reinterpret_cast<const uint32_t*>(blk.scales + h * 8u);
      sw0 = __ldg(sp + 0u);
      sw1 = __ldg(sp + 1u);
    } else {
      d = f16_bits_to_f32_dev(blk.d);
      dmin = f16_bits_to_f32_dev(blk.dmin);
      qw = sm86::load_u32_a2(blk.qs + q_off);
      sw0 = sm86::load_u32_a2(blk.scales + h * 8u);
      sw1 = sm86::load_u32_a2(blk.scales + h * 8u + 4u);
    }
    const uint32_t sh_sub = sub * 8u;
    const uint32_t sc0 = (sw0 >> sh_sub) & 0xFFu;
    const uint32_t sc1 = (sw0 >> (16u + sh_sub)) & 0xFFu;
    const uint32_t sc2 = (sw1 >> sh_sub) & 0xFFu;
    const uint32_t sc3 = (sw1 >> (16u + sh_sub)) & 0xFFu;

    float sum_d = 0.0f;
    float sum_m = 0.0f;
    {
      const uint32_t q = qw & 0x03030303u;
      float qx = sm86::i2f_exact(static_cast<int>(q & 3u)) * xv0.x;
      qx = __fmaf_rn(sm86::i2f_exact(static_cast<int>((q >> 8) & 3u)), xv0.y, qx);
      qx = __fmaf_rn(sm86::i2f_exact(static_cast<int>((q >> 16) & 3u)), xv0.z, qx);
      qx = __fmaf_rn(sm86::i2f_exact(static_cast<int>((q >> 24) & 3u)), xv0.w, qx);
      sum_d = __fmaf_rn(sm86::i2f_exact(static_cast<int>(sc0 & 0x0Fu)), qx, sum_d);
      sum_m = __fmaf_rn(sm86::i2f_exact(static_cast<int>(sc0 >> 4)), xs0, sum_m);
    }
    {
      const uint32_t q = (qw >> 2) & 0x03030303u;
      float qx = sm86::i2f_exact(static_cast<int>(q & 3u)) * xv1.x;
      qx = __fmaf_rn(sm86::i2f_exact(static_cast<int>((q >> 8) & 3u)), xv1.y, qx);
      qx = __fmaf_rn(sm86::i2f_exact(static_cast<int>((q >> 16) & 3u)), xv1.z, qx);
      qx = __fmaf_rn(sm86::i2f_exact(static_cast<int>((q >> 24) & 3u)), xv1.w, qx);
      sum_d = __fmaf_rn(sm86::i2f_exact(static_cast<int>(sc1 & 0x0Fu)), qx, sum_d);
      sum_m = __fmaf_rn(sm86::i2f_exact(static_cast<int>(sc1 >> 4)), xs1, sum_m);
    }
    {
      const uint32_t q = (qw >> 4) & 0x03030303u;
      float qx = sm86::i2f_exact(static_cast<int>(q & 3u)) * xv2.x;
      qx = __fmaf_rn(sm86::i2f_exact(static_cast<int>((q >> 8) & 3u)), xv2.y, qx);
      qx = __fmaf_rn(sm86::i2f_exact(static_cast<int>((q >> 16) & 3u)), xv2.z, qx);
      qx = __fmaf_rn(sm86::i2f_exact(static_cast<int>((q >> 24) & 3u)), xv2.w, qx);
      sum_d = __fmaf_rn(sm86::i2f_exact(static_cast<int>(sc2 & 0x0Fu)), qx, sum_d);
      sum_m = __fmaf_rn(sm86::i2f_exact(static_cast<int>(sc2 >> 4)), xs2, sum_m);
    }
    {
      const uint32_t q = (qw >> 6) & 0x03030303u;
      float qx = sm86::i2f_exact(static_cast<int>(q & 3u)) * xv3.x;
      qx = __fmaf_rn(sm86::i2f_exact(static_cast<int>((q >> 8) & 3u)), xv3.y, qx);
      qx = __fmaf_rn(sm86::i2f_exact(static_cast<int>((q >> 16) & 3u)), xv3.z, qx);
      qx = __fmaf_rn(sm86::i2f_exact(static_cast<int>((q >> 24) & 3u)), xv3.w, qx);
      sum_d = __fmaf_rn(sm86::i2f_exact(static_cast<int>(sc3 & 0x0Fu)), qx, sum_d);
      sum_m = __fmaf_rn(sm86::i2f_exact(static_cast<int>(sc3 >> 4)), xs3, sum_m);
    }
    return __fmaf_rn(d, sum_d, -dmin * sum_m);
  };

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint32_t b = sb_off; b < nb; b += 2u) {
    const float* xb = x + static_cast<size_t>(b) * kQkK + h * 128u + l0;
    float4 xv0, xv1, xv2, xv3;
    if constexpr (XAligned16) {
      xv0 = __ldg(reinterpret_cast<const float4*>(xb + 0u));
      xv1 = __ldg(reinterpret_cast<const float4*>(xb + 32u));
      xv2 = __ldg(reinterpret_cast<const float4*>(xb + 64u));
      xv3 = __ldg(reinterpret_cast<const float4*>(xb + 96u));
    } else {
      xv0 = make_float4(xb[0], xb[1], xb[2], xb[3]);
      xv1 = make_float4(xb[32], xb[33], xb[34], xb[35]);
      xv2 = make_float4(xb[64], xb[65], xb[66], xb[67]);
      xv3 = make_float4(xb[96], xb[97], xb[98], xb[99]);
    }
    const float xs0 = (xv0.x + xv0.y) + (xv0.z + xv0.w);
    const float xs1 = (xv1.x + xv1.y) + (xv1.z + xv1.w);
    const float xs2 = (xv2.x + xv2.y) + (xv2.z + xv2.w);
    const float xs3 = (xv3.x + xv3.y) + (xv3.z + xv3.w);

    acc0 += dot16_q2k(wrow0[b], xv0, xv1, xv2, xv3, xs0, xs1, xs2, xs3);
    if (has_row1) acc1 += dot16_q2k(wrow1[b], xv0, xv1, xv2, xv3, xs0, xs1, xs2, xs3);
  }

  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, offset);
    acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, offset);
  }
  if (lane == 0u) {
    y[row0] = acc0;
    if (has_row1) y[row1] = acc1;
  }
}

// Warp-per-(row, tile of 8 tokens) batched Q2_K GEMM with on-the-fly register dequantization.
__global__ void h3_q2k_gemm_kernel(const BlockQ2K* __restrict__ w,
                                   const float* __restrict__ x,
                                   float* __restrict__ y,
                                   uint32_t m_tokens,
                                   uint32_t n_rows,
                                   uint32_t k_cols) {
  constexpr uint32_t kTm = 8u;
  const uint32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t tok_base = blockIdx.y * kTm;
  if (row >= n_rows || tok_base >= m_tokens) return;
  const uint32_t t_cnt = min(kTm, m_tokens - tok_base);

  const uint32_t nb = k_cols / kQkK;
  const BlockQ2K* wrow = w + static_cast<size_t>(row) * nb;
  float acc[kTm] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t b = 0; b < nb; ++b) {
    const BlockQ2K& blk = wrow[b];
    const float d = f16_bits_to_f32_dev(h3_load_u16_a1(reinterpret_cast<const uint8_t*>(&blk.d)));
    const float dmin = f16_bits_to_f32_dev(h3_load_u16_a1(reinterpret_cast<const uint8_t*>(&blk.dmin)));
    const uint32_t k_base = b * kQkK;

    for (uint32_t h = 0; h < 2u; ++h) {
      const uint32_t q_base = h * 32u;
      const uint32_t s_base = h * 8u;
      const uint8_t qbyte = blk.qs[q_base + lane];
      const uint32_t sub = lane >> 4;
      for (uint32_t sh = 0; sh < 4u; ++sh) {
        const uint8_t sc_byte = blk.scales[s_base + sh * 2u + sub];
        const float dl = d * static_cast<float>(sc_byte & 0x0Fu);
        const float ml = dmin * static_cast<float>(sc_byte >> 4);
        const uint8_t qv = (qbyte >> (sh * 2u)) & 0x03u;
        const float wv = dl * static_cast<float>(qv) - ml;
        const uint32_t k_col = k_base + h * 128u + sh * 32u + lane;
        #pragma unroll
        for (uint32_t tm = 0; tm < kTm; ++tm) {
          if (tm < t_cnt) acc[tm] += wv * x[static_cast<size_t>(tok_base + tm) * k_cols + k_col];
        }
      }
    }
  }
  #pragma unroll
  for (uint32_t tm = 0; tm < kTm; ++tm) {
    if (tm < t_cnt) {
      float a = acc[tm];
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_down_sync(0xFFFFFFFFu, a, offset);
      }
      if (lane == 0u) y[static_cast<size_t>(tok_base + tm) * n_rows + row] = a;
    }
  }
}

// Warp-per-(row, tile of 8 tokens) batched Q3_K GEMM with on-the-fly register dequantization.
__global__ void h3_q3k_gemm_kernel(const BlockQ3K* __restrict__ w,
                                   const float* __restrict__ x,
                                   float* __restrict__ y,
                                   uint32_t m_tokens,
                                   uint32_t n_rows,
                                   uint32_t k_cols) {
  constexpr uint32_t kTm = 8u;
  const uint32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t tok_base = blockIdx.y * kTm;
  if (row >= n_rows || tok_base >= m_tokens) return;
  const uint32_t t_cnt = min(kTm, m_tokens - tok_base);

  const uint32_t nb = k_cols / kQkK;
  const BlockQ3K* wrow = w + static_cast<size_t>(row) * nb;
  float acc[kTm] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t b = 0; b < nb; ++b) {
    const BlockQ3K& blk = wrow[b];
    const float d = f16_bits_to_f32_dev(h3_load_u16_a1(reinterpret_cast<const uint8_t*>(&blk.d)));
    const uint32_t k_base = b * kQkK;
    const uint8_t hm = blk.hmask[lane];
    const uint32_t sub = lane >> 4;
    for (uint32_t h = 0; h < 2u; ++h) {
      const uint8_t qbyte = blk.qs[h * 32u + lane];
      for (uint32_t sh = 0; sh < 4u; ++sh) {
        const uint32_t bit = h * 4u + sh;
        const int8_t sc = unpack_q3k_scale_h3(blk.scales, static_cast<int>(bit * 2u + sub));
        const int8_t q2 = static_cast<int8_t>((qbyte >> (sh * 2u)) & 0x03u);
        const int8_t q3 = static_cast<int8_t>(q2 - ((hm & (1u << bit)) ? 0 : 4));
        const float wv = d * static_cast<float>(sc) * static_cast<float>(q3);
        const uint32_t k_col = k_base + h * 128u + sh * 32u + lane;
        #pragma unroll
        for (uint32_t tm = 0; tm < kTm; ++tm) {
          if (tm < t_cnt) acc[tm] += wv * x[static_cast<size_t>(tok_base + tm) * k_cols + k_col];
        }
      }
    }
  }
  #pragma unroll
  for (uint32_t tm = 0; tm < kTm; ++tm) {
    if (tm < t_cnt) {
      float a = acc[tm];
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_down_sync(0xFFFFFFFFu, a, offset);
      }
      if (lane == 0u) y[static_cast<size_t>(tok_base + tm) * n_rows + row] = a;
    }
  }
}

// Warp-per-(row, tile of 8 tokens) batched Q4_K GEMM with on-the-fly register dequantization.
__global__ void h3_q4k_gemm_kernel(const BlockQ4K* __restrict__ w,
                                   const float* __restrict__ x,
                                   float* __restrict__ y,
                                   uint32_t m_tokens,
                                   uint32_t n_rows,
                                   uint32_t k_cols) {
  constexpr uint32_t kTm = 8u;
  const uint32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t tok_base = blockIdx.y * kTm;
  if (row >= n_rows || tok_base >= m_tokens) return;
  const uint32_t t_cnt = min(kTm, m_tokens - tok_base);

  const uint32_t nb = k_cols / kQkK;
  const BlockQ4K* wrow = w + static_cast<size_t>(row) * nb;
  float acc[kTm] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t b = 0; b < nb; ++b) {
    const BlockQ4K& blk = wrow[b];
    const float d = f16_bits_to_f32_dev(h3_load_u16_a1(reinterpret_cast<const uint8_t*>(&blk.d)));
    const float dmin = f16_bits_to_f32_dev(h3_load_u16_a1(reinterpret_cast<const uint8_t*>(&blk.dmin)));
    const uint32_t k_base = b * kQkK;

    for (uint32_t g = 0; g < 8u; ++g) {
      uint8_t sc = 0, mn = 0;
      get_scale_min_q4k_dev(g, blk.scales, sc, mn);
      const float d1 = d * static_cast<float>(sc);
      const float m1 = dmin * static_cast<float>(mn);
      const uint32_t byte_idx = (g >> 1) * 32u + lane;
      const uint8_t qbyte = blk.qs[byte_idx];
      const uint8_t qval = ((g & 1u) == 0u) ? (qbyte & 0x0Fu) : (qbyte >> 4);
      const float wv = d1 * static_cast<float>(qval) - m1;
      const uint32_t k_col = k_base + g * 32u + lane;
      #pragma unroll
      for (uint32_t tm = 0; tm < kTm; ++tm) {
        if (tm < t_cnt) acc[tm] += wv * x[static_cast<size_t>(tok_base + tm) * k_cols + k_col];
      }
    }
  }
  #pragma unroll
  for (uint32_t tm = 0; tm < kTm; ++tm) {
    if (tm < t_cnt) {
      float a = acc[tm];
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_down_sync(0xFFFFFFFFu, a, offset);
      }
      if (lane == 0u) y[static_cast<size_t>(tok_base + tm) * n_rows + row] = a;
    }
  }
}

} // namespace

void h3_adaln_table_interp_ref_f32(const float* table,
                                   uint32_t num_curves,
                                   uint32_t table_len,
                                   float t_norm,
                                   float* out) noexcept {
  if (!table || !out || num_curves == 0u || table_len == 0u) return;
  const float tc = std::clamp(t_norm, 0.0f, 1.0f);
  for (uint32_t c = 0; c < num_curves; ++c) {
    const float* row = table + static_cast<size_t>(c) * table_len;
    if (table_len == 1u) {
      out[c] = row[0];
      continue;
    }
    const float pos = tc * static_cast<float>(table_len - 1u);
    const uint32_t i0 = static_cast<uint32_t>(std::floor(pos));
    const uint32_t i1 = (i0 + 1u < table_len) ? (i0 + 1u) : (table_len - 1u);
    const float frac = pos - static_cast<float>(i0);
    out[c] = row[i0] + (row[i1] - row[i0]) * frac;
  }
}

void h3_rmsnorm_f16_ref_f32(const float* x,
                            const uint16_t* scale_f16,
                            float* y,
                            uint32_t rows,
                            uint32_t dim,
                            float eps) noexcept {
  if (!x || !scale_f16 || !y || rows == 0u || dim == 0u) return;
  for (uint32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* yr = y + static_cast<size_t>(r) * dim;
    double sum_sq = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
      sum_sq += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(dim)) + eps);
    for (uint32_t i = 0; i < dim; ++i) {
      yr[i] = xr[i] * inv_rms * f16_bits_to_f32_host(scale_f16[i]);
    }
  }
}

void h3_layernorm_f16_ref_f32(const float* x,
                              const uint16_t* scale_f16,
                              const uint16_t* bias_f16,
                              float* y,
                              uint32_t rows,
                              uint32_t dim,
                              float eps) noexcept {
  if (!x || !scale_f16 || !y || rows == 0u || dim == 0u) return;
  for (uint32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* yr = y + static_cast<size_t>(r) * dim;
    double mean = 0.0;
    for (uint32_t i = 0; i < dim; ++i) mean += static_cast<double>(xr[i]);
    mean /= static_cast<double>(dim);
    double var = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
      const double d = static_cast<double>(xr[i]) - mean;
      var += d * d;
    }
    var /= static_cast<double>(dim);
    const float inv_std = 1.0f / std::sqrt(static_cast<float>(var) + eps);
    for (uint32_t i = 0; i < dim; ++i) {
      const float sc = f16_bits_to_f32_host(scale_f16[i]);
      const float bi = bias_f16 ? f16_bits_to_f32_host(bias_f16[i]) : 0.0f;
      yr[i] = (xr[i] - static_cast<float>(mean)) * inv_std * sc + bi;
    }
  }
}

void h3_residual_scale_add_f16_ref_f32(const float* x,
                                       const float* delta,
                                       const uint16_t* scale_f16,
                                       float* y,
                                       uint32_t rows,
                                       uint32_t dim) noexcept {
  if (!x || !delta || !scale_f16 || !y || rows == 0u || dim == 0u) return;
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t c = 0; c < dim; ++c) {
      const size_t idx = static_cast<size_t>(r) * dim + c;
      y[idx] = std::fmaf(f16_bits_to_f32_host(scale_f16[c]), delta[idx], x[idx]);
    }
  }
}

void h3_rope_3d_apply_ref_f32(const float* x,
                              const float* coords,
                              const float* inv_freq_t,
                              const float* inv_freq_h,
                              const float* inv_freq_w,
                              float* y,
                              uint32_t tokens,
                              uint32_t heads,
                              uint32_t dim_t,
                              uint32_t dim_h,
                              uint32_t dim_w) noexcept {
  if (!x || !coords || !y || tokens == 0u || heads == 0u) return;
  if ((dim_t & 1u) != 0u || (dim_h & 1u) != 0u || (dim_w & 1u) != 0u) return;
  if ((dim_t > 0u && !inv_freq_t) || (dim_h > 0u && !inv_freq_h) || (dim_w > 0u && !inv_freq_w)) return;
  const uint32_t head_dim = dim_t + dim_h + dim_w;
  if (head_dim == 0u) return;
  const uint32_t half_dim = head_dim >> 1;
  const uint32_t half_t = dim_t >> 1;
  const uint32_t half_h = dim_h >> 1;
  for (uint32_t tok = 0; tok < tokens; ++tok) {
    const float ct = coords[static_cast<size_t>(tok) * 3u + 0u];
    const float ch = coords[static_cast<size_t>(tok) * 3u + 1u];
    const float cw = coords[static_cast<size_t>(tok) * 3u + 2u];
    for (uint32_t h = 0; h < heads; ++h) {
      const size_t base = (static_cast<size_t>(tok) * heads + h) * head_dim;
      for (uint32_t p = 0; p < half_dim; ++p) {
        float angle = 0.0f;
        if (p < half_t) {
          angle = ct * inv_freq_t[p];
        } else if (p < half_t + half_h) {
          angle = ch * inv_freq_h[p - half_t];
        } else {
          angle = cw * inv_freq_w[p - half_t - half_h];
        }
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x0 = x[base + p * 2u];
        const float x1 = x[base + p * 2u + 1u];
        y[base + p * 2u] = x0 * c - x1 * s;
        y[base + p * 2u + 1u] = x0 * s + x1 * c;
      }
    }
  }
}

void h3_f16_gemm_ref_f32(const uint16_t* w_f16,
                         const uint16_t* bias_f16,
                         const float* x,
                         float* y,
                         uint32_t m_tokens,
                         uint32_t n_rows,
                         uint32_t k_cols) noexcept {
  if (!w_f16 || !x || !y || m_tokens == 0u || n_rows == 0u || k_cols == 0u) return;
  for (uint32_t tok = 0; tok < m_tokens; ++tok) {
    const float* xtok = x + static_cast<size_t>(tok) * k_cols;
    for (uint32_t row = 0; row < n_rows; ++row) {
      const uint16_t* wrow = w_f16 + static_cast<size_t>(row) * k_cols;
      double acc = 0.0;
      for (uint32_t k = 0; k < k_cols; ++k) {
        acc += static_cast<double>(f16_bits_to_f32_host(wrow[k])) * static_cast<double>(xtok[k]);
      }
      if (bias_f16) acc += static_cast<double>(f16_bits_to_f32_host(bias_f16[row]));
      y[static_cast<size_t>(tok) * n_rows + row] = static_cast<float>(acc);
    }
  }
}

void h3_bf16_gemm_ref_f32(const uint16_t* w_bf16,
                          const uint16_t* bias_bf16,
                          const float* x,
                          float* y,
                          uint32_t m_tokens,
                          uint32_t n_rows,
                          uint32_t k_cols) noexcept {
  if (!w_bf16 || !x || !y || m_tokens == 0u || n_rows == 0u || k_cols == 0u) return;
  for (uint32_t tok = 0; tok < m_tokens; ++tok) {
    const float* xtok = x + static_cast<size_t>(tok) * k_cols;
    for (uint32_t row = 0; row < n_rows; ++row) {
      const uint16_t* wrow = w_bf16 + static_cast<size_t>(row) * k_cols;
      double acc = 0.0;
      for (uint32_t k = 0; k < k_cols; ++k) {
        acc += static_cast<double>(bf16_bits_to_f32_host(wrow[k])) * static_cast<double>(xtok[k]);
      }
      if (bias_bf16) acc += static_cast<double>(bf16_bits_to_f32_host(bias_bf16[row]));
      y[static_cast<size_t>(tok) * n_rows + row] = static_cast<float>(acc);
    }
  }
}

void h3_iq2xxs_gemm_ref_f32(const BlockIQ2XXS* w,
                            const float* x,
                            float* y,
                            uint32_t m_tokens,
                            uint32_t n_rows,
                            uint32_t k_cols) noexcept {
  if (!w || !x || !y || m_tokens == 0u || n_rows == 0u || k_cols == 0u || (k_cols % kQkK) != 0u) return;
  const uint32_t nb = k_cols / kQkK;
  for (uint32_t tok = 0; tok < m_tokens; ++tok) {
    const float* xtok = x + static_cast<size_t>(tok) * k_cols;
    for (uint32_t row = 0; row < n_rows; ++row) {
      const BlockIQ2XXS* wrow = w + static_cast<size_t>(row) * nb;
      double acc = 0.0;
      for (uint32_t b = 0; b < nb; ++b) {
        const BlockIQ2XXS& blk = wrow[b];
        const float d = f16_bits_to_f32_host(blk.d);
        const float* xb = xtok + static_cast<size_t>(b) * kQkK;
        for (uint32_t g = 0; g < 8u; ++g) {
          const uint16_t* qg = blk.qs + g * 4u;
          const uint32_t aux0 = static_cast<uint32_t>(qg[0]) | (static_cast<uint32_t>(qg[1]) << 16);
          const uint32_t aux1 = static_cast<uint32_t>(qg[2]) | (static_cast<uint32_t>(qg[3]) << 16);
          const float db = d * static_cast<float>(2u * (aux1 >> 28) + 1u) * 0.125f;
          for (uint32_t sub = 0; sub < 4u; ++sub) {
            const uint64_t grid_v = kIq2XxsGridHost[(aux0 >> (8u * sub)) & 0xFFu];
            const uint8_t sgn = iq2_parity_signs(aux1 >> (7u * sub));
            for (uint32_t elem = 0; elem < 8u; ++elem) {
              const float mag = static_cast<float>((grid_v >> (8u * elem)) & 0xFFu);
              const float wv = ((sgn >> elem) & 1u) ? (-db * mag) : (db * mag);
              acc += static_cast<double>(wv) * static_cast<double>(xb[g * 32u + sub * 8u + elem]);
            }
          }
        }
      }
      y[static_cast<size_t>(tok) * n_rows + row] = static_cast<float>(acc);
    }
  }
}

void h3_q2k_gemm_ref_f32(const BlockQ2K* w,
                         const float* x,
                         float* y,
                         uint32_t m_tokens,
                         uint32_t n_rows,
                         uint32_t k_cols) noexcept {
  if (!w || !x || !y || m_tokens == 0u || n_rows == 0u || k_cols == 0u || (k_cols % kQkK) != 0u) return;
  const uint32_t nb = k_cols / kQkK;
  for (uint32_t tok = 0; tok < m_tokens; ++tok) {
    const float* xtok = x + static_cast<size_t>(tok) * k_cols;
    for (uint32_t row = 0; row < n_rows; ++row) {
      const BlockQ2K* wrow = w + static_cast<size_t>(row) * nb;
      double acc = 0.0;
      for (uint32_t b = 0; b < nb; ++b) {
        const BlockQ2K& blk = wrow[b];
        const float d = f16_bits_to_f32_host(blk.d);
        const float dmin = f16_bits_to_f32_host(blk.dmin);
        const float* xb = xtok + static_cast<size_t>(b) * kQkK;
        for (uint32_t h = 0; h < 2u; ++h) {
          for (uint32_t sh = 0; sh < 4u; ++sh) {
            for (uint32_t l = 0; l < 32u; ++l) {
              const uint32_t sub = l >> 4;
              const uint8_t sc_byte = blk.scales[h * 8u + sh * 2u + sub];
              const float dl = d * static_cast<float>(sc_byte & 0x0Fu);
              const float ml = dmin * static_cast<float>(sc_byte >> 4);
              const uint8_t qv = (blk.qs[h * 32u + l] >> (sh * 2u)) & 0x03u;
              acc += static_cast<double>(dl * static_cast<float>(qv) - ml) *
                     static_cast<double>(xb[h * 128u + sh * 32u + l]);
            }
          }
        }
      }
      y[static_cast<size_t>(tok) * n_rows + row] = static_cast<float>(acc);
    }
  }
}

void h3_q3k_gemm_ref_f32(const BlockQ3K* w,
                         const float* x,
                         float* y,
                         uint32_t m_tokens,
                         uint32_t n_rows,
                         uint32_t k_cols) noexcept {
  if (!w || !x || !y || m_tokens == 0u || n_rows == 0u || k_cols == 0u || (k_cols % kQkK) != 0u) return;
  const uint32_t nb = k_cols / kQkK;
  for (uint32_t tok = 0; tok < m_tokens; ++tok) {
    const float* xtok = x + static_cast<size_t>(tok) * k_cols;
    for (uint32_t row = 0; row < n_rows; ++row) {
      const BlockQ3K* wrow = w + static_cast<size_t>(row) * nb;
      double acc = 0.0;
      for (uint32_t b = 0; b < nb; ++b) {
        const BlockQ3K& blk = wrow[b];
        const float d = f16_bits_to_f32_host(blk.d);
        const float* xb = xtok + static_cast<size_t>(b) * kQkK;
        for (uint32_t h = 0; h < 2u; ++h) {
          for (uint32_t sh = 0; sh < 4u; ++sh) {
            const uint32_t bit = h * 4u + sh;
            for (uint32_t l = 0; l < 32u; ++l) {
              const uint32_t sub = l >> 4;
              const int8_t sc = unpack_q3k_scale_h3(blk.scales, static_cast<int>(bit * 2u + sub));
              const int8_t q2 = static_cast<int8_t>((blk.qs[h * 32u + l] >> (sh * 2u)) & 0x03u);
              const int8_t q3 = static_cast<int8_t>(q2 - ((blk.hmask[l] & (1u << bit)) ? 0 : 4));
              acc += static_cast<double>(d * static_cast<float>(sc) * static_cast<float>(q3)) *
                     static_cast<double>(xb[h * 128u + sh * 32u + l]);
            }
          }
        }
      }
      y[static_cast<size_t>(tok) * n_rows + row] = static_cast<float>(acc);
    }
  }
}

void h3_q4k_gemm_ref_f32(const BlockQ4K* w,
                         const float* x,
                         float* y,
                         uint32_t m_tokens,
                         uint32_t n_rows,
                         uint32_t k_cols) noexcept {
  if (!w || !x || !y || m_tokens == 0u || n_rows == 0u || k_cols == 0u || (k_cols % kQkK) != 0u) return;
  const uint32_t nb = k_cols / kQkK;
  for (uint32_t tok = 0; tok < m_tokens; ++tok) {
    const float* xtok = x + static_cast<size_t>(tok) * k_cols;
    for (uint32_t row = 0; row < n_rows; ++row) {
      const BlockQ4K* wrow = w + static_cast<size_t>(row) * nb;
      double acc = 0.0;
      for (uint32_t b = 0; b < nb; ++b) {
        const BlockQ4K& blk = wrow[b];
        const float d = f16_bits_to_f32_host(blk.d);
        const float dmin = f16_bits_to_f32_host(blk.dmin);
        const float* xb = xtok + static_cast<size_t>(b) * kQkK;
        for (uint32_t g = 0; g < 8u; ++g) {
          uint8_t sc = 0, mn = 0;
          get_scale_min_q4k_host(g, blk.scales, sc, mn);
          const float d1 = d * static_cast<float>(sc);
          const float m1 = dmin * static_cast<float>(mn);
          for (uint32_t l = 0; l < 32u; ++l) {
            const uint8_t qbyte = blk.qs[(g >> 1) * 32u + l];
            const uint8_t qval = ((g & 1u) == 0u) ? (qbyte & 0x0Fu) : (qbyte >> 4);
            const float wv = d1 * static_cast<float>(qval) - m1;
            acc += static_cast<double>(wv) * static_cast<double>(xb[g * 32u + l]);
          }
        }
      }
      y[static_cast<size_t>(tok) * n_rows + row] = static_cast<float>(acc);
    }
  }
}

int launch_h3_adaln_table_interp_f32(const float* d_table,
                                     uint32_t num_curves,
                                     uint32_t table_len,
                                     float t_norm,
                                     float* d_out,
                                     void* stream) noexcept {
  if (!d_table || !d_out || num_curves == 0u || table_len == 0u) return -1;
  const uint32_t threads = 64u;
  const uint32_t blocks = (num_curves + threads - 1u) / threads;
  h3_adaln_table_interp_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      d_table, num_curves, table_len, t_norm, d_out);
  return static_cast<int>(cudaGetLastError());
}

int launch_h3_rmsnorm_f16_f32(const float* d_x,
                              const uint16_t* d_scale_f16,
                              float* d_y,
                              uint32_t rows,
                              uint32_t dim,
                              float eps,
                              void* stream) noexcept {
  if (!d_x || !d_scale_f16 || !d_y || rows == 0u || dim == 0u || eps < 0.0f) return -1;
  if ((dim & 3u) == 0u && dim <= 6144u && is_aligned_16(d_x) && is_aligned_16(d_y)) {
    h3_rmsnorm_f16_vec4_cached_kernel<<<rows, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(d_x), d_scale_f16, reinterpret_cast<float4*>(d_y),
        dim >> 2, dim, eps, is_aligned_8(d_scale_f16));
    return static_cast<int>(cudaGetLastError());
  }
  const uint32_t threads = 256u;
  h3_rmsnorm_f16_kernel<<<rows, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      d_x, d_scale_f16, d_y, dim, eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_h3_layernorm_f16_f32(const float* d_x,
                                const uint16_t* d_scale_f16,
                                const uint16_t* d_bias_f16,
                                float* d_y,
                                uint32_t rows,
                                uint32_t dim,
                                float eps,
                                void* stream) noexcept {
  if (!d_x || !d_scale_f16 || !d_y || rows == 0u || dim == 0u || eps < 0.0f) return -1;
  if ((dim & 3u) == 0u && dim <= 6144u && is_aligned_16(d_x) && is_aligned_16(d_y)) {
    h3_layernorm_f16_vec4_cached_kernel<<<rows, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(d_x), d_scale_f16, d_bias_f16, reinterpret_cast<float4*>(d_y),
        dim >> 2, dim, eps, is_aligned_8(d_scale_f16), !d_bias_f16 || is_aligned_8(d_bias_f16));
    return static_cast<int>(cudaGetLastError());
  }
  const uint32_t threads = 256u;
  h3_layernorm_f16_kernel<<<rows, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      d_x, d_scale_f16, d_bias_f16, d_y, dim, eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_h3_residual_scale_add_f16_f32(const float* d_x,
                                         const float* d_delta,
                                         const uint16_t* d_scale_f16,
                                         float* d_y,
                                         uint32_t rows,
                                         uint32_t dim,
                                         void* stream) noexcept {
  if (!d_x || !d_delta || !d_scale_f16 || !d_y || rows == 0u || rows > 65535u || dim == 0u) return -1;
  const uint32_t threads = 256u;
  const dim3 grid(1u + (dim - 1u) / threads, rows, 1u);
  h3_residual_scale_add_f16_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      d_x, d_delta, d_scale_f16, d_y, rows, dim);
  return static_cast<int>(cudaGetLastError());
}

int launch_h3_rope_3d_apply_f32(const float* d_x,
                                const float* d_coords,
                                const float* d_inv_freq_t,
                                const float* d_inv_freq_h,
                                const float* d_inv_freq_w,
                                float* d_y,
                                uint32_t tokens,
                                uint32_t heads,
                                uint32_t dim_t,
                                uint32_t dim_h,
                                uint32_t dim_w,
                                void* stream) noexcept {
  if (!d_x || !d_coords || !d_y || tokens == 0u || tokens > 65535u || heads == 0u) return -1;
  if ((dim_t & 1u) != 0u || (dim_h & 1u) != 0u || (dim_w & 1u) != 0u) return -1;
  if ((dim_t > 0u && !d_inv_freq_t) || (dim_h > 0u && !d_inv_freq_h) || (dim_w > 0u && !d_inv_freq_w)) return -1;
  const uint32_t head_dim = dim_t + dim_h + dim_w;
  if (head_dim == 0u) return -1;
  const dim3 grid(heads, tokens, 1u);
  const uint32_t threads = (head_dim >> 1) < 128u ? (head_dim >> 1) : 128u;
  h3_rope_3d_apply_kernel<<<grid, threads > 0u ? threads : 1u, 0, static_cast<cudaStream_t>(stream)>>>(
      d_x, d_coords, d_inv_freq_t, d_inv_freq_h, d_inv_freq_w, d_y, heads, dim_t, dim_h, dim_w);
  return static_cast<int>(cudaGetLastError());
}

// ---- Ampere+ PTX MMA (m16n8k16 BF16->FP32) tiled F16 / BF16 / IQ2_XXS GEMMs ----
// F16/BF16:
//   M <= 64        -> BM=64,  BN=32, BK=64, 8 warps (256 threads), 24 KiB SMEM (swz8), optional Split-K=2/4
//   64 < M <= 256  -> BM=64,  BN=64, BK=32, 4 warps (128 threads), 3-stage cp.async W for BF16
//   M > 256        -> BM=128, BN=64, BK=32, 8 warps (256 threads), 24 KiB SMEM (swz4), 2x W reuse
// Quantized IQ2_XXS / Q2_K / Q3_K / Q4_K (M >= 16):
//   BM=64, BN=32, BK=32, 8 warps (256 threads), 12-14 KiB SMEM (swz4), 4 weights/thread.
namespace {

__device__ __forceinline__ void h3_swizzle_grid_m8(
    uint32_t& tile_m, uint32_t& tile_n) {
  constexpr uint32_t kGroupM = 8u;
  const uint32_t tiles_n = gridDim.x;
  const uint32_t tiles_m = gridDim.y;
  const uint32_t bid = blockIdx.y * tiles_n + blockIdx.x;
  const uint32_t tiles_per_group = kGroupM * tiles_n;
  const uint32_t group_id = bid / tiles_per_group;
  const uint32_t first_m = group_id * kGroupM;
  const uint32_t group_m = min(kGroupM, tiles_m - first_m);
  const uint32_t in_group = bid - group_id * tiles_per_group;
  tile_m = first_m + (in_group % group_m);
  tile_n = in_group / group_m;
}

template <uint32_t kBM, uint32_t kThreads>
__device__ __forceinline__ void h3_load_x_tile_bf16_k32(
    __nv_bfloat16 s_x_stage[kBM][32],
    const float* __restrict__ x,
    uint32_t tok_base,
    uint32_t k_tile,
    uint32_t m_tokens,
    uint32_t k_cols,
    uint32_t tid,
    bool x_fast4) {
  constexpr uint32_t kSteps = (kBM * 4u) / kThreads;
  #pragma unroll
  for (uint32_t step = 0u; step < kSteps; ++step) {
    const uint32_t idx = tid + step * kThreads;
    const uint32_t tm = idx >> 2;
    const uint32_t c4 = idx & 3u;
    const uint32_t gt = tok_base + tm;
    const uint32_t gk = k_tile + c4 * 8u;
    uint4 packed;
    if (gt < m_tokens) {
      const float* xp = x + static_cast<size_t>(gt) * k_cols + gk;
      if (x_fast4 && gk + 8u <= k_cols) {
        const float4 a = *reinterpret_cast<const float4*>(xp);
        const float4 b = *reinterpret_cast<const float4*>(xp + 4u);
        packed = h3_pack8_bf16(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
      } else {
        float v[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
          v[j] = (gk + j < k_cols) ? xp[j] : 0.0f;
        }
        packed = h3_pack8_bf16(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
      }
    } else {
      packed = make_uint4(0u, 0u, 0u, 0u);
    }
    *reinterpret_cast<uint4*>(&s_x_stage[tm][h3_swz4(tm, c4) * 8u]) = packed;
  }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
template <uint32_t kBM, uint32_t kWarpNPairs>
__device__ __forceinline__ void h3_mma_step_bf16_k32(
    float acc[2][kWarpNPairs * 2u][4],
    const __nv_bfloat16 s_x_stage[kBM][32],
    const __nv_bfloat16 s_w_stage[kWarpNPairs * 32u][32],
    uint32_t wm,
    uint32_t wn,
    uint32_t lane) {
  const uint32_t a_row_off = lane & 15u;
  const uint32_t a_c_off = lane >> 4;
  const uint32_t b_row_off = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t b_c_off = (lane >> 3) & 1u;

  #pragma unroll
  for (uint32_t ks = 0u; ks < 2u; ++ks) {
    const uint32_t k_chunk0 = ks * 2u;
    uint32_t ra[2][4];
    #pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
      const uint32_t r = wm * 32u + mi * 16u + a_row_off;
      const uint32_t c = h3_swz4(r, k_chunk0 + a_c_off);
      sm86::ldmatrix_x4(ra[mi], &s_x_stage[r][c * 8u]);
    }
    #pragma unroll
    for (uint32_t np = 0u; np < kWarpNPairs; ++np) {
      uint32_t rb[4];
      const uint32_t r = wn * (kWarpNPairs * 16u) + np * 16u + b_row_off;
      const uint32_t c = h3_swz4(r, k_chunk0 + b_c_off);
      sm86::ldmatrix_x4(rb, &s_w_stage[r][c * 8u]);
      #pragma unroll
      for (uint32_t mi = 0u; mi < 2u; ++mi) {
        sm86::mma_bf16_m16n8k16(acc[mi][np * 2u + 0u], ra[mi], &rb[0], acc[mi][np * 2u + 0u]);
        sm86::mma_bf16_m16n8k16(acc[mi][np * 2u + 1u], ra[mi], &rb[2], acc[mi][np * 2u + 1u]);
      }
    }
  }
}
#endif

template <uint32_t kWarpNPairs, bool UseSplitK = false>
__device__ __forceinline__ void h3_epilogue_direct(
    const float acc[2][kWarpNPairs * 2u][4],
    float* __restrict__ y,
    const uint16_t* __restrict__ bias_16,
    bool bias_is_bf16,
    uint32_t tok_base,
    uint32_t row_base,
    uint32_t m_tokens,
    uint32_t n_rows,
    uint32_t wm,
    uint32_t wn,
    uint32_t lane) {
  constexpr uint32_t kWarpNTiles = kWarpNPairs * 2u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid_g = lane & 3u;
  const bool apply_bias = (!UseSplitK) || (blockIdx.z == 0u);
  #pragma unroll
  for (uint32_t ni = 0u; ni < kWarpNTiles; ++ni) {
    const uint32_t c0 = row_base + wn * (kWarpNPairs * 16u) + ni * 8u + tid_g * 2u;
    const uint32_t c1 = c0 + 1u;
    float b0 = 0.0f, b1 = 0.0f;
    if (bias_16 && apply_bias) {
      if (c0 < n_rows) b0 = bias_is_bf16 ? bf16_bits_to_f32_dev(bias_16[c0]) : f16_bits_to_f32_dev(bias_16[c0]);
      if (c1 < n_rows) b1 = bias_is_bf16 ? bf16_bits_to_f32_dev(bias_16[c1]) : f16_bits_to_f32_dev(bias_16[c1]);
    }
    #pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
      const uint32_t r0 = tok_base + wm * 32u + mi * 16u + gid;
      const uint32_t r1 = r0 + 8u;
      if (r0 < m_tokens) {
        if constexpr (UseSplitK) {
          if (c0 < n_rows) atomicAdd(&y[static_cast<size_t>(r0) * n_rows + c0], acc[mi][ni][0] + b0);
          if (c1 < n_rows) atomicAdd(&y[static_cast<size_t>(r0) * n_rows + c1], acc[mi][ni][1] + b1);
        } else {
          if (c0 < n_rows) y[static_cast<size_t>(r0) * n_rows + c0] = acc[mi][ni][0] + b0;
          if (c1 < n_rows) y[static_cast<size_t>(r0) * n_rows + c1] = acc[mi][ni][1] + b1;
        }
      }
      if (r1 < m_tokens) {
        if constexpr (UseSplitK) {
          if (c0 < n_rows) atomicAdd(&y[static_cast<size_t>(r1) * n_rows + c0], acc[mi][ni][2] + b0);
          if (c1 < n_rows) atomicAdd(&y[static_cast<size_t>(r1) * n_rows + c1], acc[mi][ni][3] + b1);
        } else {
          if (c0 < n_rows) y[static_cast<size_t>(r1) * n_rows + c0] = acc[mi][ni][2] + b0;
          if (c1 < n_rows) y[static_cast<size_t>(r1) * n_rows + c1] = acc[mi][ni][3] + b1;
        }
      }
    }
  }
}

template <uint32_t kBM, uint32_t kWarpNPairs, uint32_t kThreads, bool UseSplitK = false>
__global__ void h3_f16_gemm_tc_kernel(const uint16_t* __restrict__ w_f16,
                                      const uint16_t* __restrict__ bias_f16,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t m_tokens,
                                      uint32_t n_rows,
                                      uint32_t k_cols,
                                      bool x_fast4,
                                      bool w_fast8) {
  static_assert((kBM % 32u) == 0u && kThreads == (kBM / 32u) * 64u, "kThreads must match 2-col warp layout");
  static_assert((kBM * 4u) % kThreads == 0u && (kWarpNPairs * 32u * 4u) % kThreads == 0u,
                "X/W tile chunk counts must be divisible by kThreads");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr uint32_t kBN = kWarpNPairs * 32u;
  constexpr uint32_t kWSteps = (kBN * 4u) / kThreads;
  __shared__ alignas(16) __nv_bfloat16 s_x[2][kBM][32];
  __shared__ alignas(16) __nv_bfloat16 s_w[2][kBN][32];

  uint32_t tile_m = 0u, tile_n = 0u;
  h3_swizzle_grid_m8(tile_m, tile_n);
  const uint32_t tok_base = tile_m * kBM;
  const uint32_t row_base = tile_n * kBN;
  if (tok_base >= m_tokens || row_base >= n_rows) return;

  const uint32_t total_tiles = (k_cols + 31u) >> 5;
  uint32_t t_start = 0u;
  uint32_t t_end = total_tiles;
  if constexpr (UseSplitK) {
    const uint32_t t_per = (total_tiles + gridDim.z - 1u) / gridDim.z;
    t_start = blockIdx.z * t_per;
    t_end = (t_start + t_per < total_tiles) ? (t_start + t_per) : total_tiles;
    if (t_start >= t_end) return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp_id >> 1;
  const uint32_t wn = warp_id & 1u;

  float acc[2][kWarpNPairs * 2u][4];
  #pragma unroll
  for (uint32_t mi = 0u; mi < 2u; ++mi)
    #pragma unroll
    for (uint32_t ni = 0u; ni < kWarpNPairs * 2u; ++ni)
      #pragma unroll
      for (uint32_t e = 0u; e < 4u; ++e) acc[mi][ni][e] = 0.0f;

  auto load_w_tile = [&](uint32_t stage, uint32_t k_tile) {
    #pragma unroll
    for (uint32_t step = 0u; step < kWSteps; ++step) {
      const uint32_t idx = tid + step * kThreads;
      const uint32_t rn = idx >> 2;
      const uint32_t c4 = idx & 3u;
      const uint32_t gr = row_base + rn;
      const uint32_t gk = k_tile + c4 * 8u;
      uint4 packed;
      if (gr < n_rows) {
        const uint16_t* wp = w_f16 + static_cast<size_t>(gr) * k_cols + gk;
        if (w_fast8 && gk + 8u <= k_cols) {
          const uint4 raw = __ldg(reinterpret_cast<const uint4*>(wp));
          const float2 f0 = h3_u32_half2_to_float2(raw.x);
          const float2 f1 = h3_u32_half2_to_float2(raw.y);
          const float2 f2 = h3_u32_half2_to_float2(raw.z);
          const float2 f3 = h3_u32_half2_to_float2(raw.w);
          packed = h3_pack8_bf16(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y);
        } else {
          float v[8];
          #pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) {
            v[j] = (gk + j < k_cols) ? f16_bits_to_f32_dev(wp[j]) : 0.0f;
          }
          packed = h3_pack8_bf16(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
        }
      } else {
        packed = make_uint4(0u, 0u, 0u, 0u);
      }
      *reinterpret_cast<uint4*>(&s_w[stage][rn][h3_swz4(rn, c4) * 8u]) = packed;
    }
  };

  h3_load_x_tile_bf16_k32<kBM, kThreads>(s_x[0], x, tok_base, t_start * 32u, m_tokens, k_cols, tid, x_fast4);
  load_w_tile(0u, t_start * 32u);
  __syncthreads();

  for (uint32_t t = t_start; t < t_end; ++t) {
    const uint32_t cur = (t - t_start) & 1u;
    const uint32_t next = cur ^ 1u;
    h3_mma_step_bf16_k32<kBM, kWarpNPairs>(acc, s_x[cur], s_w[cur], wm, wn, lane);
    if (t + 1u < t_end) {
      const uint32_t k_next = (t + 1u) * 32u;
      h3_load_x_tile_bf16_k32<kBM, kThreads>(s_x[next], x, tok_base, k_next, m_tokens, k_cols, tid, x_fast4);
      load_w_tile(next, k_next);
      __syncthreads();
    }
  }

  h3_epilogue_direct<kWarpNPairs, UseSplitK>(acc, y, bias_f16, false, tok_base, row_base, m_tokens, n_rows, wm, wn, lane);
#else
  (void)w_f16; (void)bias_f16; (void)x; (void)y; (void)m_tokens; (void)n_rows; (void)k_cols;
  (void)x_fast4; (void)w_fast8;
  __trap();
#endif
}

template <bool WFastCpAsync, uint32_t kBM, uint32_t kWarpNPairs, uint32_t kThreads, bool UseSplitK = false>
__global__ void h3_bf16_gemm_tc_kernel(const uint16_t* __restrict__ w_bf16,
                                       const uint16_t* __restrict__ bias_bf16,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       uint32_t m_tokens,
                                       uint32_t n_rows,
                                       uint32_t k_cols,
                                       bool x_fast4) {
  static_assert((kBM % 32u) == 0u && kThreads == (kBM / 32u) * 64u, "kThreads must match 2-col warp layout");
  static_assert((kBM * 4u) % kThreads == 0u && (kWarpNPairs * 32u * 4u) % kThreads == 0u,
                "X/W tile chunk counts must be divisible by kThreads");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr uint32_t kBN = kWarpNPairs * 32u;
  constexpr uint32_t kWSteps = (kBN * 4u) / kThreads;
  constexpr uint32_t kWStages = (WFastCpAsync && kBM == 64u) ? 3u : 2u;
  __shared__ alignas(16) __nv_bfloat16 s_x[2][kBM][32];
  __shared__ alignas(16) __nv_bfloat16 s_w[kWStages][kBN][32];

  uint32_t tile_m = 0u, tile_n = 0u;
  h3_swizzle_grid_m8(tile_m, tile_n);
  const uint32_t tok_base = tile_m * kBM;
  const uint32_t row_base = tile_n * kBN;
  if (tok_base >= m_tokens || row_base >= n_rows) return;

  const uint32_t total_tiles = (k_cols + 31u) >> 5;
  uint32_t t_start = 0u;
  uint32_t t_end = total_tiles;
  if constexpr (UseSplitK) {
    const uint32_t t_per = (total_tiles + gridDim.z - 1u) / gridDim.z;
    t_start = blockIdx.z * t_per;
    t_end = (t_start + t_per < total_tiles) ? (t_start + t_per) : total_tiles;
    if (t_start >= t_end) return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp_id >> 1;
  const uint32_t wn = warp_id & 1u;

  float acc[2][kWarpNPairs * 2u][4];
  #pragma unroll
  for (uint32_t mi = 0u; mi < 2u; ++mi)
    #pragma unroll
    for (uint32_t ni = 0u; ni < kWarpNPairs * 2u; ++ni)
      #pragma unroll
      for (uint32_t e = 0u; e < 4u; ++e) acc[mi][ni][e] = 0.0f;

  auto issue_w_tile = [&](uint32_t w_stage, uint32_t k_tile) {
    #pragma unroll
    for (uint32_t step = 0u; step < kWSteps; ++step) {
      const uint32_t idx = tid + step * kThreads;
      const uint32_t rn = idx >> 2;
      const uint32_t c4 = idx & 3u;
      const uint32_t gr = row_base + rn;
      const uint32_t gk = k_tile + c4 * 8u;
      void* dst = &s_w[w_stage][rn][h3_swz4(rn, c4) * 8u];
      if constexpr (WFastCpAsync) {
        const bool pred = (gr < n_rows) && (gk < k_cols);
        const void* src = pred ? static_cast<const void*>(w_bf16 + static_cast<size_t>(gr) * k_cols + gk)
                               : static_cast<const void*>(w_bf16);
        sm86::cp_async16z(dst, src, pred);
      } else {
        uint16_t tmp[8];
        if (gr < n_rows) {
          const uint16_t* wp = w_bf16 + static_cast<size_t>(gr) * k_cols + gk;
          #pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) {
            tmp[j] = (gk + j < k_cols) ? wp[j] : 0u;
          }
        } else {
          #pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) tmp[j] = 0u;
        }
        uint4 packed;
        memcpy(&packed, tmp, sizeof(packed));
        *reinterpret_cast<uint4*>(dst) = packed;
      }
    }
    if constexpr (WFastCpAsync) sm86::cp_async_commit();
  };

  const uint32_t n_iters = t_end - t_start;
  if constexpr (kWStages == 3u) {
    issue_w_tile(0u, t_start * 32u);
    if (n_iters > 1u) issue_w_tile(1u, (t_start + 1u) * 32u);
    h3_load_x_tile_bf16_k32<kBM, kThreads>(s_x[0], x, tok_base, t_start * 32u, m_tokens, k_cols, tid, x_fast4);
    if (n_iters > 1u) {
      sm86::cp_async_wait<1>();
    } else {
      sm86::cp_async_wait<0>();
    }
    __syncthreads();
    uint32_t w_cur = 0u;
    for (uint32_t it = 0u; it < n_iters; ++it) {
      const uint32_t x_cur = it & 1u;
      const uint32_t x_next = x_cur ^ 1u;
      const uint32_t w_next = (w_cur + 1u == 3u) ? 0u : (w_cur + 1u);
      const uint32_t w_pref = (w_next + 1u == 3u) ? 0u : (w_next + 1u);
      if (it + 2u < n_iters) {
        issue_w_tile(w_pref, (t_start + it + 2u) * 32u);
      }
      h3_mma_step_bf16_k32<kBM, kWarpNPairs>(acc, s_x[x_cur], s_w[w_cur], wm, wn, lane);
      if (it + 1u < n_iters) {
        h3_load_x_tile_bf16_k32<kBM, kThreads>(s_x[x_next], x, tok_base, (t_start + it + 1u) * 32u, m_tokens, k_cols, tid, x_fast4);
        if (it + 2u < n_iters) {
          sm86::cp_async_wait<1>();
        } else {
          sm86::cp_async_wait<0>();
        }
        __syncthreads();
      }
      w_cur = w_next;
    }
  } else {
    issue_w_tile(0u, t_start * 32u);
    h3_load_x_tile_bf16_k32<kBM, kThreads>(s_x[0], x, tok_base, t_start * 32u, m_tokens, k_cols, tid, x_fast4);
    if constexpr (WFastCpAsync) sm86::cp_async_wait<0>();
    __syncthreads();

    for (uint32_t it = 0u; it < n_iters; ++it) {
      const uint32_t cur = it & 1u;
      const uint32_t next = cur ^ 1u;
      if constexpr (WFastCpAsync) {
        if (it + 1u < n_iters) issue_w_tile(next, (t_start + it + 1u) * 32u);
      }
      h3_mma_step_bf16_k32<kBM, kWarpNPairs>(acc, s_x[cur], s_w[cur], wm, wn, lane);
      if (it + 1u < n_iters) {
        const uint32_t k_next = (t_start + it + 1u) * 32u;
        if constexpr (!WFastCpAsync) issue_w_tile(next, k_next);
        h3_load_x_tile_bf16_k32<kBM, kThreads>(s_x[next], x, tok_base, k_next, m_tokens, k_cols, tid, x_fast4);
        if constexpr (WFastCpAsync) sm86::cp_async_wait<0>();
        __syncthreads();
      }
    }
  }

  h3_epilogue_direct<kWarpNPairs, UseSplitK>(acc, y, bias_bf16, true, tok_base, row_base, m_tokens, n_rows, wm, wn, lane);
#else
  (void)w_bf16; (void)bias_bf16; (void)x; (void)y; (void)m_tokens; (void)n_rows; (void)k_cols; (void)x_fast4;
  __trap();
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// 8-warp (4x2 warps: 16x16 per warp = 8 acc regs/thread) MMA helper for BM=64, BN=32, BK=32 quantized GEMMs!
__device__ __forceinline__ void h3_mma_step_bf16_8w_64x32x32(
    float acc[2][4],
    const __nv_bfloat16 s_x_stage[64][32],
    const __nv_bfloat16 s_w_stage[32][32],
    uint32_t wm,
    uint32_t wn,
    uint32_t lane) {
  const uint32_t a_row = wm * 16u + (lane & 15u);
  const uint32_t a_c_off = lane >> 4;
  const uint32_t b_row = wn * 16u + ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t b_c_off = (lane >> 3) & 1u;
  #pragma unroll
  for (uint32_t ks = 0u; ks < 2u; ++ks) {
    const uint32_t kc = ks * 2u;
    uint32_t ra[4], rb[4];
    sm86::ldmatrix_x4(ra, &s_x_stage[a_row][h3_swz4(a_row, kc + a_c_off) * 8u]);
    sm86::ldmatrix_x4(rb, &s_w_stage[b_row][h3_swz4(b_row, kc + b_c_off) * 8u]);
    sm86::mma_bf16_m16n8k16(acc[0], ra, &rb[0], acc[0]);
    sm86::mma_bf16_m16n8k16(acc[1], ra, &rb[2], acc[1]);
  }
}

template <bool UseSplitK>
__device__ __forceinline__ void h3_epilogue_8w_64x32_nobias(
    const float acc[2][4],
    float* __restrict__ y,
    uint32_t tok_base,
    uint32_t row_base,
    uint32_t m_tokens,
    uint32_t n_rows,
    uint32_t wm,
    uint32_t wn,
    uint32_t lane) {
  const uint32_t gid = lane >> 2;
  const uint32_t tid_g = lane & 3u;
  const uint32_t r0 = tok_base + wm * 16u + gid;
  const uint32_t r1 = r0 + 8u;
  #pragma unroll
  for (uint32_t ni = 0u; ni < 2u; ++ni) {
    const uint32_t c0 = row_base + wn * 16u + ni * 8u + tid_g * 2u;
    const uint32_t c1 = c0 + 1u;
    if (r0 < m_tokens) {
      if constexpr (UseSplitK) {
        if (c0 < n_rows) atomicAdd(&y[static_cast<size_t>(r0) * n_rows + c0], acc[ni][0]);
        if (c1 < n_rows) atomicAdd(&y[static_cast<size_t>(r0) * n_rows + c1], acc[ni][1]);
      } else {
        if (c0 < n_rows) y[static_cast<size_t>(r0) * n_rows + c0] = acc[ni][0];
        if (c1 < n_rows) y[static_cast<size_t>(r0) * n_rows + c1] = acc[ni][1];
      }
    }
    if (r1 < m_tokens) {
      if constexpr (UseSplitK) {
        if (c0 < n_rows) atomicAdd(&y[static_cast<size_t>(r1) * n_rows + c0], acc[ni][2]);
        if (c1 < n_rows) atomicAdd(&y[static_cast<size_t>(r1) * n_rows + c1], acc[ni][3]);
      } else {
        if (c0 < n_rows) y[static_cast<size_t>(r1) * n_rows + c0] = acc[ni][2];
        if (c1 < n_rows) y[static_cast<size_t>(r1) * n_rows + c1] = acc[ni][3];
      }
    }
  }
}
#endif

// BM=64, BN=32, BK=32, 8 warps (256 threads) + optional Split-K along superblocks:
// 1 X chunk/thread, 8 threads/row = 4 weights/thread, Split-K saturates 82 SMs without extra X/W traffic!
template <bool UseSplitK>
__global__ void h3_iq2xxs_gemm_tc_kernel(const BlockIQ2XXS* __restrict__ w,
                                         const float* __restrict__ x,
                                         float* __restrict__ y,
                                         uint32_t m_tokens,
                                         uint32_t n_rows,
                                         uint32_t k_cols,
                                         bool x_fast4) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ uint32_t s_grid_lo[256];
  __shared__ uint32_t s_grid_hi[256];
  __shared__ alignas(16) __nv_bfloat16 s_x[2][64][32];
  __shared__ alignas(16) __nv_bfloat16 s_w[2][32][32];

  const uint32_t tid = threadIdx.x;
  const uint64_t g_init = c_iq2xxs_grid[tid];
  s_grid_lo[tid] = static_cast<uint32_t>(g_init);
  s_grid_hi[tid] = static_cast<uint32_t>(g_init >> 32);

  uint32_t tile_m = 0u, tile_n = 0u;
  h3_swizzle_grid_m8(tile_m, tile_n);
  const uint32_t tok_base = tile_m * 64u;
  const uint32_t row_base = tile_n * 32u;
  if (tok_base >= m_tokens || row_base >= n_rows) return;

  const uint32_t nb = k_cols / kQkK;
  uint32_t b_start = 0u;
  uint32_t b_end = nb;
  if constexpr (UseSplitK) {
    const uint32_t b_per = (nb + gridDim.z - 1u) / gridDim.z;
    b_start = blockIdx.z * b_per;
    b_end = (b_start + b_per < nb) ? (b_start + b_per) : nb;
    if (b_start >= b_end) return;
  }
  __syncthreads();

  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp_id >> 1;
  const uint32_t wn = warp_id & 1u;

  float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

  const uint32_t w_rn = tid >> 3;          // 0..31
  const uint32_t w_eigth = tid & 7u;       // 0..7
  const uint32_t sub = w_eigth >> 1;       // 0..3
  const uint32_t half4 = w_eigth & 1u;     // 0 -> elems 0..3, 1 -> elems 4..7
  const uint32_t w_gr = row_base + w_rn;
  const BlockIQ2XXS* w_row_ptr = (w_gr < n_rows) ? (w + static_cast<size_t>(w_gr) * nb) : nullptr;

  auto dequant_w_tile = [&](uint32_t stage, uint32_t b, uint32_t g, float d_cur) {
    uint2 packed;
    if (w_row_ptr) {
      const uint16_t* qg = w_row_ptr[b].qs + g * 4u;
      const uint32_t aux0 = static_cast<uint32_t>(qg[0]) | (static_cast<uint32_t>(qg[1]) << 16);
      const uint32_t aux1 = static_cast<uint32_t>(qg[2]) | (static_cast<uint32_t>(qg[3]) << 16);
      const float db = d_cur * sm86::i2f_exact(static_cast<int>(2u * (aux1 >> 28) + 1u)) * 0.125f;
      const uint32_t idx = (aux0 >> (8u * sub)) & 0xFFu;
      const uint32_t gw = half4 ? s_grid_hi[idx] : s_grid_lo[idx];
      const uint32_t sgn = static_cast<uint32_t>(iq2_parity_signs(aux1 >> (7u * sub))) >> (half4 * 4u);
      float w0 = db * sm86::i2f_exact(static_cast<int>(gw & 0xFFu));
      float w1 = db * sm86::i2f_exact(static_cast<int>((gw >> 8) & 0xFFu));
      float w2 = db * sm86::i2f_exact(static_cast<int>((gw >> 16) & 0xFFu));
      float w3 = db * sm86::i2f_exact(static_cast<int>((gw >> 24) & 0xFFu));
      w0 = __uint_as_float(__float_as_uint(w0) ^ ((sgn & 1u) << 31));
      w1 = __uint_as_float(__float_as_uint(w1) ^ (((sgn >> 1) & 1u) << 31));
      w2 = __uint_as_float(__float_as_uint(w2) ^ (((sgn >> 2) & 1u) << 31));
      w3 = __uint_as_float(__float_as_uint(w3) ^ (((sgn >> 3) & 1u) << 31));
      packed = h3_pack4_bf16(w0, w1, w2, w3);
    } else {
      packed = make_uint2(0u, 0u);
    }
    *reinterpret_cast<uint2*>(&s_w[stage][w_rn][h3_swz4(w_rn, sub) * 8u + half4 * 4u]) = packed;
  };

  const uint32_t t_start = b_start * 8u;
  const uint32_t t_end = b_end * 8u;
  float d_cur = w_row_ptr ? f16_bits_to_f32_dev(w_row_ptr[b_start].d) : 0.0f;
  h3_load_x_tile_bf16_k32<64u, 256u>(s_x[0], x, tok_base, t_start * 32u, m_tokens, k_cols, tid, x_fast4);
  dequant_w_tile(0u, b_start, 0u, d_cur);
  __syncthreads();

  for (uint32_t t = t_start; t < t_end; ++t) {
    const uint32_t cur = (t - t_start) & 1u;
    const uint32_t next = cur ^ 1u;
    h3_mma_step_bf16_8w_64x32x32(acc, s_x[cur], s_w[cur], wm, wn, lane);
    if (t + 1u < t_end) {
      const uint32_t tn = t + 1u;
      const uint32_t b_next = tn >> 3;
      const uint32_t g_next = tn & 7u;
      if (g_next == 0u && w_row_ptr) d_cur = f16_bits_to_f32_dev(w_row_ptr[b_next].d);
      h3_load_x_tile_bf16_k32<64u, 256u>(s_x[next], x, tok_base, tn * 32u, m_tokens, k_cols, tid, x_fast4);
      dequant_w_tile(next, b_next, g_next, d_cur);
      __syncthreads();
    }
  }

  h3_epilogue_8w_64x32_nobias<UseSplitK>(acc, y, tok_base, row_base, m_tokens, n_rows, wm, wn, lane);
#else
  (void)w; (void)x; (void)y; (void)m_tokens; (void)n_rows; (void)k_cols; (void)x_fast4;
  __trap();
#endif
}

// High-BW M<=64 dense F16/BF16 kernels: BM=64, BN=32, BK=64, 8 warps (256 threads) + optional Split-K.
// At 64x4096x4096 with Split-K=2 -> 256 blocks saturate all 82 SMs on RTX 3090 with zero extra X/W traffic!
template <bool UseSplitK>
__global__ void h3_f16_gemm_tc_m64_k64_kernel(const uint16_t* __restrict__ w_f16,
                                              const uint16_t* __restrict__ bias_f16,
                                              const float* __restrict__ x,
                                              float* __restrict__ y,
                                              uint32_t m_tokens,
                                              uint32_t n_rows,
                                              uint32_t k_cols,
                                              bool x_fast4,
                                              bool w_fast8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(16) __nv_bfloat16 s_x[2][64][64];
  __shared__ alignas(16) __nv_bfloat16 s_w[2][32][64];

  uint32_t tile_m = 0u, tile_n = 0u;
  h3_swizzle_grid_m8(tile_m, tile_n);
  const uint32_t tok_base = tile_m * 64u;
  const uint32_t row_base = tile_n * 32u;
  if (tok_base >= m_tokens || row_base >= n_rows) return;

  const uint32_t total_tiles = (k_cols + 63u) >> 6;
  uint32_t t_start = 0u;
  uint32_t t_end = total_tiles;
  if constexpr (UseSplitK) {
    const uint32_t t_per = (total_tiles + gridDim.z - 1u) / gridDim.z;
    t_start = blockIdx.z * t_per;
    t_end = (t_start + t_per < total_tiles) ? (t_start + t_per) : total_tiles;
    if (t_start >= t_end) return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp_id >> 1;
  const uint32_t wn = warp_id & 1u;

  float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

  auto load_x = [&](uint32_t stage, uint32_t k_tile) {
    #pragma unroll
    for (uint32_t step = 0u; step < 2u; ++step) {
      const uint32_t idx = tid + step * 256u;
      const uint32_t tm = idx >> 3;
      const uint32_t c8 = idx & 7u;
      const uint32_t gt = tok_base + tm;
      const uint32_t gk = k_tile + c8 * 8u;
      uint4 packed;
      if (gt < m_tokens) {
        const float* xp = x + static_cast<size_t>(gt) * k_cols + gk;
        if (x_fast4 && gk + 8u <= k_cols) {
          const float4 a = __ldg(reinterpret_cast<const float4*>(xp));
          const float4 b = __ldg(reinterpret_cast<const float4*>(xp + 4u));
          packed = h3_pack8_bf16(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
        } else {
          float v[8];
          #pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) v[j] = (gk + j < k_cols) ? xp[j] : 0.0f;
          packed = h3_pack8_bf16(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
        }
      } else {
        packed = make_uint4(0u, 0u, 0u, 0u);
      }
      *reinterpret_cast<uint4*>(&s_x[stage][tm][h3_swz8(tm, c8) * 8u]) = packed;
    }
  };

  auto load_w = [&](uint32_t stage, uint32_t k_tile) {
    const uint32_t rn = tid >> 3;
    const uint32_t c8 = tid & 7u;
    const uint32_t gr = row_base + rn;
    const uint32_t gk = k_tile + c8 * 8u;
    uint4 packed;
    if (gr < n_rows) {
      const uint16_t* wp = w_f16 + static_cast<size_t>(gr) * k_cols + gk;
      if (w_fast8 && gk + 8u <= k_cols) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(wp));
        const float2 f0 = h3_u32_half2_to_float2(raw.x);
        const float2 f1 = h3_u32_half2_to_float2(raw.y);
        const float2 f2 = h3_u32_half2_to_float2(raw.z);
        const float2 f3 = h3_u32_half2_to_float2(raw.w);
        packed = h3_pack8_bf16(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y);
      } else {
        float v[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) v[j] = (gk + j < k_cols) ? f16_bits_to_f32_dev(wp[j]) : 0.0f;
        packed = h3_pack8_bf16(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
      }
    } else {
      packed = make_uint4(0u, 0u, 0u, 0u);
    }
    *reinterpret_cast<uint4*>(&s_w[stage][rn][h3_swz8(rn, c8) * 8u]) = packed;
  };

  const uint32_t a_row = wm * 16u + (lane & 15u);
  const uint32_t a_c_off = lane >> 4;
  const uint32_t b_row = wn * 16u + ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t b_c_off = (lane >> 3) & 1u;

  load_x(0u, t_start * 64u);
  load_w(0u, t_start * 64u);
  __syncthreads();

  for (uint32_t t = t_start; t < t_end; ++t) {
    const uint32_t cur = (t - t_start) & 1u;
    const uint32_t next = cur ^ 1u;
    #pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
      const uint32_t kc = ks * 2u;
      uint32_t ra[4], rb[4];
      sm86::ldmatrix_x4(ra, &s_x[cur][a_row][h3_swz8(a_row, kc + a_c_off) * 8u]);
      sm86::ldmatrix_x4(rb, &s_w[cur][b_row][h3_swz8(b_row, kc + b_c_off) * 8u]);
      sm86::mma_bf16_m16n8k16(acc[0], ra, &rb[0], acc[0]);
      sm86::mma_bf16_m16n8k16(acc[1], ra, &rb[2], acc[1]);
    }
    if (t + 1u < t_end) {
      const uint32_t k_next = (t + 1u) * 64u;
      load_x(next, k_next);
      load_w(next, k_next);
      __syncthreads();
    }
  }

  const uint32_t gid = lane >> 2;
  const uint32_t tid_g = lane & 3u;
  const uint32_t r0 = tok_base + wm * 16u + gid;
  const uint32_t r1 = r0 + 8u;
  const bool apply_bias = (!UseSplitK) || (blockIdx.z == 0u);
  #pragma unroll
  for (uint32_t ni = 0u; ni < 2u; ++ni) {
    const uint32_t c0 = row_base + wn * 16u + ni * 8u + tid_g * 2u;
    const uint32_t c1 = c0 + 1u;
    const float b0 = (bias_f16 && apply_bias && c0 < n_rows) ? f16_bits_to_f32_dev(bias_f16[c0]) : 0.0f;
    const float b1 = (bias_f16 && apply_bias && c1 < n_rows) ? f16_bits_to_f32_dev(bias_f16[c1]) : 0.0f;
    if (r0 < m_tokens) {
      if constexpr (UseSplitK) {
        if (c0 < n_rows) atomicAdd(&y[static_cast<size_t>(r0) * n_rows + c0], acc[ni][0] + b0);
        if (c1 < n_rows) atomicAdd(&y[static_cast<size_t>(r0) * n_rows + c1], acc[ni][1] + b1);
      } else {
        if (c0 < n_rows) y[static_cast<size_t>(r0) * n_rows + c0] = acc[ni][0] + b0;
        if (c1 < n_rows) y[static_cast<size_t>(r0) * n_rows + c1] = acc[ni][1] + b1;
      }
    }
    if (r1 < m_tokens) {
      if constexpr (UseSplitK) {
        if (c0 < n_rows) atomicAdd(&y[static_cast<size_t>(r1) * n_rows + c0], acc[ni][2] + b0);
        if (c1 < n_rows) atomicAdd(&y[static_cast<size_t>(r1) * n_rows + c1], acc[ni][3] + b1);
      } else {
        if (c0 < n_rows) y[static_cast<size_t>(r1) * n_rows + c0] = acc[ni][2] + b0;
        if (c1 < n_rows) y[static_cast<size_t>(r1) * n_rows + c1] = acc[ni][3] + b1;
      }
    }
  }
#else
  (void)w_f16; (void)bias_f16; (void)x; (void)y; (void)m_tokens; (void)n_rows; (void)k_cols;
  (void)x_fast4; (void)w_fast8;
  __trap();
#endif
}

template <bool WFastCpAsync, bool UseSplitK>
__global__ void h3_bf16_gemm_tc_m64_k64_kernel(const uint16_t* __restrict__ w_bf16,
                                               const uint16_t* __restrict__ bias_bf16,
                                               const float* __restrict__ x,
                                               float* __restrict__ y,
                                               uint32_t m_tokens,
                                               uint32_t n_rows,
                                               uint32_t k_cols,
                                               bool x_fast4) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(16) __nv_bfloat16 s_x[2][64][64];
  __shared__ alignas(16) __nv_bfloat16 s_w[2][32][64];

  uint32_t tile_m = 0u, tile_n = 0u;
  h3_swizzle_grid_m8(tile_m, tile_n);
  const uint32_t tok_base = tile_m * 64u;
  const uint32_t row_base = tile_n * 32u;
  if (tok_base >= m_tokens || row_base >= n_rows) return;

  const uint32_t total_tiles = (k_cols + 63u) >> 6;
  uint32_t t_start = 0u;
  uint32_t t_end = total_tiles;
  if constexpr (UseSplitK) {
    const uint32_t t_per = (total_tiles + gridDim.z - 1u) / gridDim.z;
    t_start = blockIdx.z * t_per;
    t_end = (t_start + t_per < total_tiles) ? (t_start + t_per) : total_tiles;
    if (t_start >= t_end) return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp_id >> 1;
  const uint32_t wn = warp_id & 1u;

  float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

  auto load_x = [&](uint32_t stage, uint32_t k_tile) {
    #pragma unroll
    for (uint32_t step = 0u; step < 2u; ++step) {
      const uint32_t idx = tid + step * 256u;
      const uint32_t tm = idx >> 3;
      const uint32_t c8 = idx & 7u;
      const uint32_t gt = tok_base + tm;
      const uint32_t gk = k_tile + c8 * 8u;
      uint4 packed;
      if (gt < m_tokens) {
        const float* xp = x + static_cast<size_t>(gt) * k_cols + gk;
        if (x_fast4 && gk + 8u <= k_cols) {
          const float4 a = __ldg(reinterpret_cast<const float4*>(xp));
          const float4 b = __ldg(reinterpret_cast<const float4*>(xp + 4u));
          packed = h3_pack8_bf16(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
        } else {
          float v[8];
          #pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) v[j] = (gk + j < k_cols) ? xp[j] : 0.0f;
          packed = h3_pack8_bf16(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
        }
      } else {
        packed = make_uint4(0u, 0u, 0u, 0u);
      }
      *reinterpret_cast<uint4*>(&s_x[stage][tm][h3_swz8(tm, c8) * 8u]) = packed;
    }
  };

  auto issue_w = [&](uint32_t stage, uint32_t k_tile) {
    const uint32_t rn = tid >> 3;
    const uint32_t c8 = tid & 7u;
    const uint32_t gr = row_base + rn;
    const uint32_t gk = k_tile + c8 * 8u;
    void* dst = &s_w[stage][rn][h3_swz8(rn, c8) * 8u];
    if constexpr (WFastCpAsync) {
      const bool pred = (gr < n_rows) && (gk < k_cols);
      const void* src = pred ? static_cast<const void*>(w_bf16 + static_cast<size_t>(gr) * k_cols + gk)
                             : static_cast<const void*>(w_bf16);
      sm86::cp_async16z(dst, src, pred);
      sm86::cp_async_commit();
    } else {
      uint16_t tmp[8];
      if (gr < n_rows) {
        const uint16_t* wp = w_bf16 + static_cast<size_t>(gr) * k_cols + gk;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) tmp[j] = (gk + j < k_cols) ? wp[j] : 0u;
      } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) tmp[j] = 0u;
      }
      uint4 packed;
      memcpy(&packed, tmp, sizeof(packed));
      *reinterpret_cast<uint4*>(dst) = packed;
    }
  };

  const uint32_t a_row = wm * 16u + (lane & 15u);
  const uint32_t a_c_off = lane >> 4;
  const uint32_t b_row = wn * 16u + ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t b_c_off = (lane >> 3) & 1u;

  issue_w(0u, t_start * 64u);
  load_x(0u, t_start * 64u);
  if constexpr (WFastCpAsync) sm86::cp_async_wait<0>();
  __syncthreads();

  for (uint32_t t = t_start; t < t_end; ++t) {
    const uint32_t cur = (t - t_start) & 1u;
    const uint32_t next = cur ^ 1u;
    if constexpr (WFastCpAsync) {
      if (t + 1u < t_end) issue_w(next, (t + 1u) * 64u);
    }
    #pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
      const uint32_t kc = ks * 2u;
      uint32_t ra[4], rb[4];
      sm86::ldmatrix_x4(ra, &s_x[cur][a_row][h3_swz8(a_row, kc + a_c_off) * 8u]);
      sm86::ldmatrix_x4(rb, &s_w[cur][b_row][h3_swz8(b_row, kc + b_c_off) * 8u]);
      sm86::mma_bf16_m16n8k16(acc[0], ra, &rb[0], acc[0]);
      sm86::mma_bf16_m16n8k16(acc[1], ra, &rb[2], acc[1]);
    }
    if (t + 1u < t_end) {
      const uint32_t k_next = (t + 1u) * 64u;
      if constexpr (!WFastCpAsync) issue_w(next, k_next);
      load_x(next, k_next);
      if constexpr (WFastCpAsync) sm86::cp_async_wait<0>();
      __syncthreads();
    }
  }

  const uint32_t gid = lane >> 2;
  const uint32_t tid_g = lane & 3u;
  const uint32_t r0 = tok_base + wm * 16u + gid;
  const uint32_t r1 = r0 + 8u;
  const bool apply_bias = (!UseSplitK) || (blockIdx.z == 0u);
  #pragma unroll
  for (uint32_t ni = 0u; ni < 2u; ++ni) {
    const uint32_t c0 = row_base + wn * 16u + ni * 8u + tid_g * 2u;
    const uint32_t c1 = c0 + 1u;
    const float b0 = (bias_bf16 && apply_bias && c0 < n_rows) ? bf16_bits_to_f32_dev(bias_bf16[c0]) : 0.0f;
    const float b1 = (bias_bf16 && apply_bias && c1 < n_rows) ? bf16_bits_to_f32_dev(bias_bf16[c1]) : 0.0f;
    if (r0 < m_tokens) {
      if constexpr (UseSplitK) {
        if (c0 < n_rows) atomicAdd(&y[static_cast<size_t>(r0) * n_rows + c0], acc[ni][0] + b0);
        if (c1 < n_rows) atomicAdd(&y[static_cast<size_t>(r0) * n_rows + c1], acc[ni][1] + b1);
      } else {
        if (c0 < n_rows) y[static_cast<size_t>(r0) * n_rows + c0] = acc[ni][0] + b0;
        if (c1 < n_rows) y[static_cast<size_t>(r0) * n_rows + c1] = acc[ni][1] + b1;
      }
    }
    if (r1 < m_tokens) {
      if constexpr (UseSplitK) {
        if (c0 < n_rows) atomicAdd(&y[static_cast<size_t>(r1) * n_rows + c0], acc[ni][2] + b0);
        if (c1 < n_rows) atomicAdd(&y[static_cast<size_t>(r1) * n_rows + c1], acc[ni][3] + b1);
      } else {
        if (c0 < n_rows) y[static_cast<size_t>(r1) * n_rows + c0] = acc[ni][2] + b0;
        if (c1 < n_rows) y[static_cast<size_t>(r1) * n_rows + c1] = acc[ni][3] + b1;
      }
    }
  }
#else
  (void)w_bf16; (void)bias_bf16; (void)x; (void)y; (void)m_tokens; (void)n_rows; (void)k_cols; (void)x_fast4;
  __trap();
#endif
}

} // namespace

int launch_h3_f16_gemm_f32(const uint16_t* d_w_f16,
                           const uint16_t* d_bias_f16,
                           const float* d_x,
                           float* d_y,
                           uint32_t m_tokens,
                           uint32_t n_rows,
                           uint32_t k_cols,
                           void* stream) noexcept {
  if (!d_w_f16 || !d_x || !d_y || m_tokens == 0u || m_tokens > 65535u || n_rows == 0u || k_cols == 0u) return -1;
  cudaStream_t cu_s = static_cast<cudaStream_t>(stream);
  if (m_tokens >= 16u && k_cols >= 32u) {
    const bool x_fast4 = is_aligned_16(d_x) && ((k_cols & 3u) == 0u);
    const bool w_fast8 = is_aligned_16(d_w_f16) && ((k_cols & 7u) == 0u);
    if (m_tokens <= 64u) {
      const uint32_t tiles_n32 = 1u + (n_rows - 1u) / 32u;
      const size_t y_bytes = static_cast<size_t>(m_tokens) * n_rows * sizeof(float);
      const size_t x_bytes = static_cast<size_t>(m_tokens) * k_cols * sizeof(float);
      const size_t w_bytes = static_cast<size_t>(n_rows) * k_cols * sizeof(uint16_t);
      const size_t b_bytes = d_bias_f16 ? static_cast<size_t>(n_rows) * sizeof(uint16_t) : 0u;
      const bool no_alias = !ranges_overlap(d_y, y_bytes, d_x, x_bytes) &&
                            !ranges_overlap(d_y, y_bytes, d_w_f16, w_bytes) &&
                            !ranges_overlap(d_y, y_bytes, d_bias_f16, b_bytes);
      const uint32_t sk = (no_alias && tiles_n32 <= 160u && k_cols >= 1024u) ? 4u
                        : ((no_alias && tiles_n32 <= 160u && k_cols >= 256u) ? 2u : 1u);
      if (sk > 1u && h3_kernel_has_sm80<h3_f16_gemm_tc_m64_k64_kernel<true>>()) {
        const cudaError_t me = cudaMemsetAsync(d_y, 0, y_bytes, cu_s);
        if (me != cudaSuccess) return static_cast<int>(me);
        const dim3 grid(tiles_n32, 1u, sk);
        h3_f16_gemm_tc_m64_k64_kernel<true><<<grid, 256u, 0, cu_s>>>(
            d_w_f16, d_bias_f16, d_x, d_y, m_tokens, n_rows, k_cols, x_fast4, w_fast8);
        return static_cast<int>(cudaGetLastError());
      }
      if (h3_kernel_has_sm80<h3_f16_gemm_tc_m64_k64_kernel<false>>()) {
        const dim3 grid(tiles_n32, 1u, 1u);
        h3_f16_gemm_tc_m64_k64_kernel<false><<<grid, 256u, 0, cu_s>>>(
            d_w_f16, d_bias_f16, d_x, d_y, m_tokens, n_rows, k_cols, x_fast4, w_fast8);
        return static_cast<int>(cudaGetLastError());
      }
    } else if (m_tokens <= 256u && h3_kernel_has_sm80<h3_f16_gemm_tc_kernel<64u, 2u, 128u, false>>()) {
      const dim3 grid(1u + (n_rows - 1u) / 64u, 1u + (m_tokens - 1u) / 64u, 1u);
      h3_f16_gemm_tc_kernel<64u, 2u, 128u, false><<<grid, 128u, 0, cu_s>>>(
          d_w_f16, d_bias_f16, d_x, d_y, m_tokens, n_rows, k_cols, x_fast4, w_fast8);
      return static_cast<int>(cudaGetLastError());
    } else if (m_tokens > 256u && h3_kernel_has_sm80<h3_f16_gemm_tc_kernel<128u, 2u, 256u, false>>()) {
      const dim3 grid(1u + (n_rows - 1u) / 64u, 1u + (m_tokens - 1u) / 128u, 1u);
      h3_f16_gemm_tc_kernel<128u, 2u, 256u, false><<<grid, 256u, 0, cu_s>>>(
          d_w_f16, d_bias_f16, d_x, d_y, m_tokens, n_rows, k_cols, x_fast4, w_fast8);
      return static_cast<int>(cudaGetLastError());
    }
  }
  const uint32_t warps_per_block = 4u;
  const uint32_t threads = warps_per_block * 32u;
  const dim3 grid(1u + (n_rows - 1u) / warps_per_block, (m_tokens + 7u) / 8u, 1u);
  h3_f16_gemm_kernel<<<grid, threads, 0, cu_s>>>(
      d_w_f16, d_bias_f16, d_x, d_y, m_tokens, n_rows, k_cols);
  return static_cast<int>(cudaGetLastError());
}

int launch_h3_bf16_gemm_f32(const uint16_t* d_w_bf16,
                            const uint16_t* d_bias_bf16,
                            const float* d_x,
                            float* d_y,
                            uint32_t m_tokens,
                            uint32_t n_rows,
                            uint32_t k_cols,
                            void* stream) noexcept {
  if (!d_w_bf16 || !d_x || !d_y || m_tokens == 0u || m_tokens > 65535u || n_rows == 0u || k_cols == 0u) return -1;
  cudaStream_t cu_s = static_cast<cudaStream_t>(stream);
  const bool w_cp_async = is_aligned_16(d_w_bf16) && ((k_cols & 7u) == 0u);
  if (m_tokens >= 16u && k_cols >= 32u) {
    const bool x_fast4 = is_aligned_16(d_x) && ((k_cols & 3u) == 0u);
    if (m_tokens <= 64u) {
      const uint32_t tiles_n32 = 1u + (n_rows - 1u) / 32u;
      const size_t y_bytes = static_cast<size_t>(m_tokens) * n_rows * sizeof(float);
      const size_t x_bytes = static_cast<size_t>(m_tokens) * k_cols * sizeof(float);
      const size_t w_bytes = static_cast<size_t>(n_rows) * k_cols * sizeof(uint16_t);
      const size_t b_bytes = d_bias_bf16 ? static_cast<size_t>(n_rows) * sizeof(uint16_t) : 0u;
      const bool no_alias = !ranges_overlap(d_y, y_bytes, d_x, x_bytes) &&
                            !ranges_overlap(d_y, y_bytes, d_w_bf16, w_bytes) &&
                            !ranges_overlap(d_y, y_bytes, d_bias_bf16, b_bytes);
      const uint32_t sk = (no_alias && tiles_n32 <= 160u && k_cols >= 1024u) ? 4u
                        : ((no_alias && tiles_n32 <= 160u && k_cols >= 256u) ? 2u : 1u);
      if (sk > 1u) {
        const dim3 grid(tiles_n32, 1u, sk);
        if (w_cp_async && h3_kernel_has_sm80<h3_bf16_gemm_tc_m64_k64_kernel<true, true>>()) {
          const cudaError_t me = cudaMemsetAsync(d_y, 0, y_bytes, cu_s);
          if (me != cudaSuccess) return static_cast<int>(me);
          h3_bf16_gemm_tc_m64_k64_kernel<true, true><<<grid, 256u, 0, cu_s>>>(
              d_w_bf16, d_bias_bf16, d_x, d_y, m_tokens, n_rows, k_cols, x_fast4);
          return static_cast<int>(cudaGetLastError());
        }
        if (!w_cp_async && h3_kernel_has_sm80<h3_bf16_gemm_tc_m64_k64_kernel<false, true>>()) {
          const cudaError_t me = cudaMemsetAsync(d_y, 0, y_bytes, cu_s);
          if (me != cudaSuccess) return static_cast<int>(me);
          h3_bf16_gemm_tc_m64_k64_kernel<false, true><<<grid, 256u, 0, cu_s>>>(
              d_w_bf16, d_bias_bf16, d_x, d_y, m_tokens, n_rows, k_cols, x_fast4);
          return static_cast<int>(cudaGetLastError());
        }
      }
      const dim3 grid(tiles_n32, 1u, 1u);
      if (w_cp_async && h3_kernel_has_sm80<h3_bf16_gemm_tc_m64_k64_kernel<true, false>>()) {
        h3_bf16_gemm_tc_m64_k64_kernel<true, false><<<grid, 256u, 0, cu_s>>>(
            d_w_bf16, d_bias_bf16, d_x, d_y, m_tokens, n_rows, k_cols, x_fast4);
        return static_cast<int>(cudaGetLastError());
      }
      if (!w_cp_async && h3_kernel_has_sm80<h3_bf16_gemm_tc_m64_k64_kernel<false, false>>()) {
        h3_bf16_gemm_tc_m64_k64_kernel<false, false><<<grid, 256u, 0, cu_s>>>(
            d_w_bf16, d_bias_bf16, d_x, d_y, m_tokens, n_rows, k_cols, x_fast4);
        return static_cast<int>(cudaGetLastError());
      }
    } else if (m_tokens <= 256u) {
      const dim3 grid(1u + (n_rows - 1u) / 64u, 1u + (m_tokens - 1u) / 64u, 1u);
      if (w_cp_async && h3_kernel_has_sm80<h3_bf16_gemm_tc_kernel<true, 64u, 2u, 128u, false>>()) {
        h3_bf16_gemm_tc_kernel<true, 64u, 2u, 128u, false><<<grid, 128u, 0, cu_s>>>(
            d_w_bf16, d_bias_bf16, d_x, d_y, m_tokens, n_rows, k_cols, x_fast4);
        return static_cast<int>(cudaGetLastError());
      }
      if (!w_cp_async && h3_kernel_has_sm80<h3_bf16_gemm_tc_kernel<false, 64u, 2u, 128u, false>>()) {
        h3_bf16_gemm_tc_kernel<false, 64u, 2u, 128u, false><<<grid, 128u, 0, cu_s>>>(
            d_w_bf16, d_bias_bf16, d_x, d_y, m_tokens, n_rows, k_cols, x_fast4);
        return static_cast<int>(cudaGetLastError());
      }
    } else {
      const dim3 grid(1u + (n_rows - 1u) / 64u, 1u + (m_tokens - 1u) / 128u, 1u);
      if (w_cp_async && h3_kernel_has_sm80<h3_bf16_gemm_tc_kernel<true, 128u, 2u, 256u, false>>()) {
        h3_bf16_gemm_tc_kernel<true, 128u, 2u, 256u, false><<<grid, 256u, 0, cu_s>>>(
            d_w_bf16, d_bias_bf16, d_x, d_y, m_tokens, n_rows, k_cols, x_fast4);
        return static_cast<int>(cudaGetLastError());
      }
      if (!w_cp_async && h3_kernel_has_sm80<h3_bf16_gemm_tc_kernel<false, 128u, 2u, 256u, false>>()) {
        h3_bf16_gemm_tc_kernel<false, 128u, 2u, 256u, false><<<grid, 256u, 0, cu_s>>>(
            d_w_bf16, d_bias_bf16, d_x, d_y, m_tokens, n_rows, k_cols, x_fast4);
        return static_cast<int>(cudaGetLastError());
      }
    }
  }
  const uint32_t warps_per_block = 4u;
  const uint32_t threads = warps_per_block * 32u;
  const dim3 grid(1u + (n_rows - 1u) / warps_per_block, (m_tokens + 7u) / 8u, 1u);
  h3_bf16_gemm_kernel<<<grid, threads, 0, cu_s>>>(
      d_w_bf16, d_bias_bf16, d_x, d_y, m_tokens, n_rows, k_cols);
  return static_cast<int>(cudaGetLastError());
}

int launch_h3_iq2xxs_gemm_f32(const BlockIQ2XXS* d_w,
                              const float* d_x,
                              float* d_y,
                              uint32_t m_tokens,
                              uint32_t n_rows,
                              uint32_t k_cols,
                              void* stream) noexcept {
  if (!d_w || !d_x || !d_y || m_tokens == 0u || m_tokens > 65535u || n_rows == 0u ||
      k_cols == 0u || (k_cols % kQkK) != 0u) return -1;
  cudaStream_t cu_s = static_cast<cudaStream_t>(stream);
  const bool w_a2 = is_aligned_2(d_w);
  if (m_tokens == 1u && w_a2) {
    const uint32_t rows_per_block = 16u;  // 8 warps * 2 rows/warp
    const uint32_t blocks = 1u + (n_rows - 1u) / rows_per_block;
    if (is_aligned_16(d_x)) {
      h3_iq2xxs_gemv_m1_kernel<true><<<blocks, 256u, 0, cu_s>>>(d_w, d_x, d_y, n_rows, k_cols);
    } else {
      h3_iq2xxs_gemv_m1_kernel<false><<<blocks, 256u, 0, cu_s>>>(d_w, d_x, d_y, n_rows, k_cols);
    }
    return static_cast<int>(cudaGetLastError());
  }
  if (m_tokens >= 16u && w_a2) {
    const uint32_t tiles_n = 1u + (n_rows - 1u) / 32u;
    const uint32_t tiles_m = 1u + (m_tokens - 1u) / 64u;
    const uint32_t nb = k_cols / kQkK;
    const size_t y_bytes = static_cast<size_t>(m_tokens) * n_rows * sizeof(float);
    const size_t x_bytes = static_cast<size_t>(m_tokens) * k_cols * sizeof(float);
    const size_t w_bytes = static_cast<size_t>(n_rows) * nb * sizeof(BlockIQ2XXS);
    const bool no_alias = !ranges_overlap(d_y, y_bytes, d_x, x_bytes) &&
                          !ranges_overlap(d_y, y_bytes, d_w, w_bytes);
    const bool small_grid = static_cast<uint64_t>(tiles_n) * tiles_m <= 160ULL;
    const uint32_t sk = (no_alias && small_grid && nb >= 8u) ? 4u
                      : ((no_alias && small_grid && nb >= 4u) ? 2u : 1u);
    if (sk > 1u && h3_kernel_has_sm80<h3_iq2xxs_gemm_tc_kernel<true>>()) {
      const cudaError_t me = cudaMemsetAsync(d_y, 0, y_bytes, cu_s);
      if (me != cudaSuccess) return static_cast<int>(me);
      const dim3 grid(tiles_n, tiles_m, sk);
      h3_iq2xxs_gemm_tc_kernel<true><<<grid, 256u, 0, cu_s>>>(d_w, d_x, d_y, m_tokens, n_rows, k_cols, is_aligned_16(d_x));
      return static_cast<int>(cudaGetLastError());
    }
    if (h3_kernel_has_sm80<h3_iq2xxs_gemm_tc_kernel<false>>()) {
      const dim3 grid(tiles_n, tiles_m, 1u);
      h3_iq2xxs_gemm_tc_kernel<false><<<grid, 256u, 0, cu_s>>>(d_w, d_x, d_y, m_tokens, n_rows, k_cols, is_aligned_16(d_x));
      return static_cast<int>(cudaGetLastError());
    }
  }
  const uint32_t warps_per_block = 4u;
  const uint32_t threads = warps_per_block * 32u;
  const dim3 grid(1u + (n_rows - 1u) / warps_per_block, 1u + (m_tokens - 1u) / 8u, 1u);
  h3_iq2xxs_gemm_kernel<<<grid, threads, 0, cu_s>>>(
      d_w, d_x, d_y, m_tokens, n_rows, k_cols);
  return static_cast<int>(cudaGetLastError());
}

// ---- Ampere+ PTX MMA (m16n8k16 BF16->FP32) tiled K-quant GEMMs (BM=64, BN=32, BK=32, 8 warps + Split-K) ----
namespace {

template <bool UseSplitK>
__global__ void h3_q2k_gemm_tc_kernel(const BlockQ2K* __restrict__ w,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t m_tokens,
                                      uint32_t n_rows,
                                      uint32_t k_cols,
                                      bool x_fast4,
                                      bool w_aligned4) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(16) __nv_bfloat16 s_x[2][64][32];
  __shared__ alignas(16) __nv_bfloat16 s_w[2][32][32];

  uint32_t tile_m = 0u, tile_n = 0u;
  h3_swizzle_grid_m8(tile_m, tile_n);
  const uint32_t tok_base = tile_m * 64u;
  const uint32_t row_base = tile_n * 32u;
  if (tok_base >= m_tokens || row_base >= n_rows) return;

  const uint32_t nb = k_cols / kQkK;
  uint32_t b_start = 0u;
  uint32_t b_end = nb;
  if constexpr (UseSplitK) {
    const uint32_t b_per = (nb + gridDim.z - 1u) / gridDim.z;
    b_start = blockIdx.z * b_per;
    b_end = (b_start + b_per < nb) ? (b_start + b_per) : nb;
    if (b_start >= b_end) return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp_id >> 1;
  const uint32_t wn = warp_id & 1u;

  float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

  const uint32_t w_rn = tid >> 3;          // 0..31
  const uint32_t w_eigth = tid & 7u;       // 0..7 -> 4 weights/thread!
  const uint32_t w_qtr = w_eigth >> 1;     // 0..3
  const uint32_t half4 = w_eigth & 1u;     // 0..1
  const uint32_t w_half = w_eigth >> 2;    // 0..1 (scale sub-group)
  const uint32_t w_gr = row_base + w_rn;
  const BlockQ2K* w_row_ptr = (w_gr < n_rows) ? (w + static_cast<size_t>(w_gr) * nb) : nullptr;
  const uint32_t tk0 = w_eigth * 4u;

  auto dequant_w_tile = [&](uint32_t stage, uint32_t b, uint32_t sub8, float d_cur, float dmin_cur) {
    uint2 packed;
    if (w_row_ptr) {
      const BlockQ2K& blk = w_row_ptr[b];
      const uint32_t h = sub8 >> 2;
      const uint32_t sh = sub8 & 3u;
      const uint8_t sc_byte = blk.scales[h * 8u + sh * 2u + w_half];
      const float dl = d_cur * sm86::i2f_exact(static_cast<int>(sc_byte & 0x0Fu));
      const float ml = -dmin_cur * sm86::i2f_exact(static_cast<int>(sc_byte >> 4));
      const uint32_t shift = sh * 2u;
      const uint8_t* qp = blk.qs + h * 32u + tk0;
      const uint32_t q0 = ((w_aligned4 ? __ldg(reinterpret_cast<const uint32_t*>(qp)) : sm86::load_u32_a2(qp)) >> shift) & 0x03030303u;
      const float w0 = __fmaf_rn(dl, sm86::i2f_exact(static_cast<int>(q0 & 3u)), ml);
      const float w1 = __fmaf_rn(dl, sm86::i2f_exact(static_cast<int>((q0 >> 8) & 3u)), ml);
      const float w2 = __fmaf_rn(dl, sm86::i2f_exact(static_cast<int>((q0 >> 16) & 3u)), ml);
      const float w3 = __fmaf_rn(dl, sm86::i2f_exact(static_cast<int>((q0 >> 24) & 3u)), ml);
      packed = h3_pack4_bf16(w0, w1, w2, w3);
    } else {
      packed = make_uint2(0u, 0u);
    }
    *reinterpret_cast<uint2*>(&s_w[stage][w_rn][h3_swz4(w_rn, w_qtr) * 8u + half4 * 4u]) = packed;
  };

  const uint32_t t_start = b_start * 8u;
  const uint32_t t_end = b_end * 8u;
  float d_cur = w_row_ptr ? f16_bits_to_f32_dev(w_row_ptr[b_start].d) : 0.0f;
  float dmin_cur = w_row_ptr ? f16_bits_to_f32_dev(w_row_ptr[b_start].dmin) : 0.0f;
  h3_load_x_tile_bf16_k32<64u, 256u>(s_x[0], x, tok_base, t_start * 32u, m_tokens, k_cols, tid, x_fast4);
  dequant_w_tile(0u, b_start, 0u, d_cur, dmin_cur);
  __syncthreads();

  for (uint32_t t = t_start; t < t_end; ++t) {
    const uint32_t cur = (t - t_start) & 1u;
    const uint32_t next = cur ^ 1u;
    h3_mma_step_bf16_8w_64x32x32(acc, s_x[cur], s_w[cur], wm, wn, lane);
    if (t + 1u < t_end) {
      const uint32_t tn = t + 1u;
      const uint32_t b_next = tn >> 3;
      const uint32_t s_next = tn & 7u;
      if (s_next == 0u && w_row_ptr) {
        d_cur = f16_bits_to_f32_dev(w_row_ptr[b_next].d);
        dmin_cur = f16_bits_to_f32_dev(w_row_ptr[b_next].dmin);
      }
      h3_load_x_tile_bf16_k32<64u, 256u>(s_x[next], x, tok_base, tn * 32u, m_tokens, k_cols, tid, x_fast4);
      dequant_w_tile(next, b_next, s_next, d_cur, dmin_cur);
      __syncthreads();
    }
  }

  h3_epilogue_8w_64x32_nobias<UseSplitK>(acc, y, tok_base, row_base, m_tokens, n_rows, wm, wn, lane);
#else
  (void)w; (void)x; (void)y; (void)m_tokens; (void)n_rows; (void)k_cols; (void)x_fast4; (void)w_aligned4;
  __trap();
#endif
}

template <bool UseSplitK>
__global__ void h3_q3k_gemm_tc_kernel(const BlockQ3K* __restrict__ w,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t m_tokens,
                                      uint32_t n_rows,
                                      uint32_t k_cols,
                                      bool x_fast4) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(16) __nv_bfloat16 s_x[2][64][32];
  __shared__ alignas(16) __nv_bfloat16 s_w[2][32][32];

  uint32_t tile_m = 0u, tile_n = 0u;
  h3_swizzle_grid_m8(tile_m, tile_n);
  const uint32_t tok_base = tile_m * 64u;
  const uint32_t row_base = tile_n * 32u;
  if (tok_base >= m_tokens || row_base >= n_rows) return;

  const uint32_t nb = k_cols / kQkK;
  uint32_t b_start = 0u;
  uint32_t b_end = nb;
  if constexpr (UseSplitK) {
    const uint32_t b_per = (nb + gridDim.z - 1u) / gridDim.z;
    b_start = blockIdx.z * b_per;
    b_end = (b_start + b_per < nb) ? (b_start + b_per) : nb;
    if (b_start >= b_end) return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp_id >> 1;
  const uint32_t wn = warp_id & 1u;

  float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

  const uint32_t w_rn = tid >> 3;
  const uint32_t w_eigth = tid & 7u;
  const uint32_t w_qtr = w_eigth >> 1;
  const uint32_t half4 = w_eigth & 1u;
  const uint32_t w_half = w_eigth >> 2;
  const uint32_t w_gr = row_base + w_rn;
  const BlockQ3K* w_row_ptr = (w_gr < n_rows) ? (w + static_cast<size_t>(w_gr) * nb) : nullptr;
  const uint32_t tk0 = w_eigth * 4u;

  auto dequant_w_tile = [&](uint32_t stage, uint32_t b, uint32_t bit, float d_cur) {
    uint2 packed;
    if (w_row_ptr) {
      const BlockQ3K& blk = w_row_ptr[b];
      const uint32_t h = bit >> 2;
      const uint32_t sh = bit & 3u;
      const int8_t sc = unpack_q3k_scale_h3(blk.scales, static_cast<int>(bit * 2u + w_half));
      const float ds = d_cur * sm86::i2f_exact(static_cast<int>(sc));
      const uint32_t shift = sh * 2u;
      const uint32_t q0 = (sm86::load_u32_a2(blk.qs + h * 32u + tk0) >> shift) & 0x03030303u;
      const uint32_t h0 = ((sm86::load_u32_a2(blk.hmask + tk0) >> bit) & 0x01010101u) << 2;
      const uint32_t s0 = q0 | h0;
      const float w0 = ds * sm86::i2f_exact(static_cast<int>(s0 & 7u) - 4);
      const float w1 = ds * sm86::i2f_exact(static_cast<int>((s0 >> 8) & 7u) - 4);
      const float w2 = ds * sm86::i2f_exact(static_cast<int>((s0 >> 16) & 7u) - 4);
      const float w3 = ds * sm86::i2f_exact(static_cast<int>((s0 >> 24) & 7u) - 4);
      packed = h3_pack4_bf16(w0, w1, w2, w3);
    } else {
      packed = make_uint2(0u, 0u);
    }
    *reinterpret_cast<uint2*>(&s_w[stage][w_rn][h3_swz4(w_rn, w_qtr) * 8u + half4 * 4u]) = packed;
  };

  const uint32_t t_start = b_start * 8u;
  const uint32_t t_end = b_end * 8u;
  float d_cur = w_row_ptr ? f16_bits_to_f32_dev(w_row_ptr[b_start].d) : 0.0f;
  h3_load_x_tile_bf16_k32<64u, 256u>(s_x[0], x, tok_base, t_start * 32u, m_tokens, k_cols, tid, x_fast4);
  dequant_w_tile(0u, b_start, 0u, d_cur);
  __syncthreads();

  for (uint32_t t = t_start; t < t_end; ++t) {
    const uint32_t cur = (t - t_start) & 1u;
    const uint32_t next = cur ^ 1u;
    h3_mma_step_bf16_8w_64x32x32(acc, s_x[cur], s_w[cur], wm, wn, lane);
    if (t + 1u < t_end) {
      const uint32_t tn = t + 1u;
      const uint32_t b_next = tn >> 3;
      const uint32_t bit_next = tn & 7u;
      if (bit_next == 0u && w_row_ptr) d_cur = f16_bits_to_f32_dev(w_row_ptr[b_next].d);
      h3_load_x_tile_bf16_k32<64u, 256u>(s_x[next], x, tok_base, tn * 32u, m_tokens, k_cols, tid, x_fast4);
      dequant_w_tile(next, b_next, bit_next, d_cur);
      __syncthreads();
    }
  }

  h3_epilogue_8w_64x32_nobias<UseSplitK>(acc, y, tok_base, row_base, m_tokens, n_rows, wm, wn, lane);
#else
  (void)w; (void)x; (void)y; (void)m_tokens; (void)n_rows; (void)k_cols; (void)x_fast4;
  __trap();
#endif
}

template <bool UseSplitK>
__global__ void h3_q4k_gemm_tc_kernel(const BlockQ4K* __restrict__ w,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t m_tokens,
                                      uint32_t n_rows,
                                      uint32_t k_cols,
                                      bool x_fast4,
                                      bool w_aligned4) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ alignas(16) __nv_bfloat16 s_x[2][64][32];
  __shared__ alignas(16) __nv_bfloat16 s_w[2][32][32];

  uint32_t tile_m = 0u, tile_n = 0u;
  h3_swizzle_grid_m8(tile_m, tile_n);
  const uint32_t tok_base = tile_m * 64u;
  const uint32_t row_base = tile_n * 32u;
  if (tok_base >= m_tokens || row_base >= n_rows) return;

  const uint32_t nb = k_cols / kQkK;
  uint32_t b_start = 0u;
  uint32_t b_end = nb;
  if constexpr (UseSplitK) {
    const uint32_t b_per = (nb + gridDim.z - 1u) / gridDim.z;
    b_start = blockIdx.z * b_per;
    b_end = (b_start + b_per < nb) ? (b_start + b_per) : nb;
    if (b_start >= b_end) return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp_id >> 1;
  const uint32_t wn = warp_id & 1u;

  float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

  const uint32_t w_rn = tid >> 3;
  const uint32_t w_eigth = tid & 7u;
  const uint32_t w_qtr = w_eigth >> 1;
  const uint32_t half4 = w_eigth & 1u;
  const uint32_t w_gr = row_base + w_rn;
  const BlockQ4K* w_row_ptr = (w_gr < n_rows) ? (w + static_cast<size_t>(w_gr) * nb) : nullptr;
  const uint32_t tk0 = w_eigth * 4u;

  auto dequant_w_tile = [&](uint32_t stage, uint32_t b, uint32_t g, float d_cur, float dmin_cur) {
    uint2 packed;
    if (w_row_ptr) {
      const BlockQ4K& blk = w_row_ptr[b];
      uint8_t sc = 0u, mn = 0u;
      get_scale_min_q4k_dev(g, blk.scales, sc, mn);
      const float d1 = d_cur * sm86::i2f_exact(static_cast<int>(sc));
      const float m1 = -dmin_cur * sm86::i2f_exact(static_cast<int>(mn));
      const uint32_t shift = (g & 1u) * 4u;
      const uint8_t* qp = blk.qs + (g >> 1) * 32u + tk0;
      const uint32_t r0 = w_aligned4 ? __ldg(reinterpret_cast<const uint32_t*>(qp)) : sm86::load_u32_a2(qp);
      const uint32_t q0 = (r0 >> shift) & 0x0F0F0F0Fu;
      const float w0 = __fmaf_rn(d1, sm86::i2f_exact(static_cast<int>(q0 & 0xFu)), m1);
      const float w1 = __fmaf_rn(d1, sm86::i2f_exact(static_cast<int>((q0 >> 8) & 0xFu)), m1);
      const float w2 = __fmaf_rn(d1, sm86::i2f_exact(static_cast<int>((q0 >> 16) & 0xFu)), m1);
      const float w3 = __fmaf_rn(d1, sm86::i2f_exact(static_cast<int>((q0 >> 24) & 0xFu)), m1);
      packed = h3_pack4_bf16(w0, w1, w2, w3);
    } else {
      packed = make_uint2(0u, 0u);
    }
    *reinterpret_cast<uint2*>(&s_w[stage][w_rn][h3_swz4(w_rn, w_qtr) * 8u + half4 * 4u]) = packed;
  };

  const uint32_t t_start = b_start * 8u;
  const uint32_t t_end = b_end * 8u;
  float d_cur = w_row_ptr ? f16_bits_to_f32_dev(w_row_ptr[b_start].d) : 0.0f;
  float dmin_cur = w_row_ptr ? f16_bits_to_f32_dev(w_row_ptr[b_start].dmin) : 0.0f;
  h3_load_x_tile_bf16_k32<64u, 256u>(s_x[0], x, tok_base, t_start * 32u, m_tokens, k_cols, tid, x_fast4);
  dequant_w_tile(0u, b_start, 0u, d_cur, dmin_cur);
  __syncthreads();

  for (uint32_t t = t_start; t < t_end; ++t) {
    const uint32_t cur = (t - t_start) & 1u;
    const uint32_t next = cur ^ 1u;
    h3_mma_step_bf16_8w_64x32x32(acc, s_x[cur], s_w[cur], wm, wn, lane);
    if (t + 1u < t_end) {
      const uint32_t tn = t + 1u;
      const uint32_t b_next = tn >> 3;
      const uint32_t g_next = tn & 7u;
      if (g_next == 0u && w_row_ptr) {
        d_cur = f16_bits_to_f32_dev(w_row_ptr[b_next].d);
        dmin_cur = f16_bits_to_f32_dev(w_row_ptr[b_next].dmin);
      }
      h3_load_x_tile_bf16_k32<64u, 256u>(s_x[next], x, tok_base, tn * 32u, m_tokens, k_cols, tid, x_fast4);
      dequant_w_tile(next, b_next, g_next, d_cur, dmin_cur);
      __syncthreads();
    }
  }

  h3_epilogue_8w_64x32_nobias<UseSplitK>(acc, y, tok_base, row_base, m_tokens, n_rows, wm, wn, lane);
#else
  (void)w; (void)x; (void)y; (void)m_tokens; (void)n_rows; (void)k_cols; (void)x_fast4; (void)w_aligned4;
  __trap();
#endif
}

} // namespace

int launch_h3_q2k_gemm_f32(const BlockQ2K* d_w,
                           const float* d_x,
                           float* d_y,
                           uint32_t m_tokens,
                           uint32_t n_rows,
                           uint32_t k_cols,
                           void* stream) noexcept {
  if (!d_w || !d_x || !d_y || m_tokens == 0u || m_tokens > 65535u || n_rows == 0u ||
      k_cols == 0u || (k_cols % kQkK) != 0u) return -1;
  cudaStream_t cu_s = static_cast<cudaStream_t>(stream);
  const bool w_a2 = is_aligned_2(d_w);
  if (m_tokens == 1u && w_a2) {
    const uint32_t rows_per_block = 8u;  // 4 warps * 2 rows/warp -> 512 blocks at N=4096
    const uint32_t blocks = 1u + (n_rows - 1u) / rows_per_block;
    const bool wa4 = is_aligned_4(d_w);
    const bool xa16 = is_aligned_16(d_x);
    if (wa4 && xa16) {
      h3_q2k_gemv_m1_kernel<true, true><<<blocks, 128u, 0, cu_s>>>(d_w, d_x, d_y, n_rows, k_cols);
    } else if (wa4) {
      h3_q2k_gemv_m1_kernel<true, false><<<blocks, 128u, 0, cu_s>>>(d_w, d_x, d_y, n_rows, k_cols);
    } else if (xa16) {
      h3_q2k_gemv_m1_kernel<false, true><<<blocks, 128u, 0, cu_s>>>(d_w, d_x, d_y, n_rows, k_cols);
    } else {
      h3_q2k_gemv_m1_kernel<false, false><<<blocks, 128u, 0, cu_s>>>(d_w, d_x, d_y, n_rows, k_cols);
    }
    return static_cast<int>(cudaGetLastError());
  }
  if (m_tokens >= 16u && w_a2) {
    const uint32_t tiles_n = 1u + (n_rows - 1u) / 32u;
    const uint32_t tiles_m = 1u + (m_tokens - 1u) / 64u;
    const uint32_t nb = k_cols / kQkK;
    const size_t y_bytes = static_cast<size_t>(m_tokens) * n_rows * sizeof(float);
    const size_t x_bytes = static_cast<size_t>(m_tokens) * k_cols * sizeof(float);
    const size_t w_bytes = static_cast<size_t>(n_rows) * nb * sizeof(BlockQ2K);
    const bool no_alias = !ranges_overlap(d_y, y_bytes, d_x, x_bytes) &&
                          !ranges_overlap(d_y, y_bytes, d_w, w_bytes);
    const bool small_grid = static_cast<uint64_t>(tiles_n) * tiles_m <= 160ULL;
    const uint32_t sk = (no_alias && small_grid && nb >= 8u) ? 4u
                      : ((no_alias && small_grid && nb >= 4u) ? 2u : 1u);
    if (sk > 1u && h3_kernel_has_sm80<h3_q2k_gemm_tc_kernel<true>>()) {
      const cudaError_t me = cudaMemsetAsync(d_y, 0, y_bytes, cu_s);
      if (me != cudaSuccess) return static_cast<int>(me);
      const dim3 grid(tiles_n, tiles_m, sk);
      h3_q2k_gemm_tc_kernel<true><<<grid, 256u, 0, cu_s>>>(
          d_w, d_x, d_y, m_tokens, n_rows, k_cols, is_aligned_16(d_x), is_aligned_4(d_w));
      return static_cast<int>(cudaGetLastError());
    }
    if (h3_kernel_has_sm80<h3_q2k_gemm_tc_kernel<false>>()) {
      const dim3 grid(tiles_n, tiles_m, 1u);
      h3_q2k_gemm_tc_kernel<false><<<grid, 256u, 0, cu_s>>>(
          d_w, d_x, d_y, m_tokens, n_rows, k_cols, is_aligned_16(d_x), is_aligned_4(d_w));
      return static_cast<int>(cudaGetLastError());
    }
  }
  const uint32_t warps_per_block = 4u;
  const uint32_t threads = warps_per_block * 32u;
  const dim3 grid(1u + (n_rows - 1u) / warps_per_block, 1u + (m_tokens - 1u) / 8u, 1u);
  h3_q2k_gemm_kernel<<<grid, threads, 0, cu_s>>>(
      d_w, d_x, d_y, m_tokens, n_rows, k_cols);
  return static_cast<int>(cudaGetLastError());
}

int launch_h3_q3k_gemm_f32(const BlockQ3K* d_w,
                           const float* d_x,
                           float* d_y,
                           uint32_t m_tokens,
                           uint32_t n_rows,
                           uint32_t k_cols,
                           void* stream) noexcept {
  if (!d_w || !d_x || !d_y || m_tokens == 0u || m_tokens > 65535u || n_rows == 0u ||
      k_cols == 0u || (k_cols % kQkK) != 0u) return -1;
  cudaStream_t cu_s = static_cast<cudaStream_t>(stream);
  if (m_tokens >= 16u && is_aligned_2(d_w)) {
    const uint32_t tiles_n = 1u + (n_rows - 1u) / 32u;
    const uint32_t tiles_m = 1u + (m_tokens - 1u) / 64u;
    const uint32_t nb = k_cols / kQkK;
    const size_t y_bytes = static_cast<size_t>(m_tokens) * n_rows * sizeof(float);
    const size_t x_bytes = static_cast<size_t>(m_tokens) * k_cols * sizeof(float);
    const size_t w_bytes = static_cast<size_t>(n_rows) * nb * sizeof(BlockQ3K);
    const bool no_alias = !ranges_overlap(d_y, y_bytes, d_x, x_bytes) &&
                          !ranges_overlap(d_y, y_bytes, d_w, w_bytes);
    const bool small_grid = static_cast<uint64_t>(tiles_n) * tiles_m <= 160ULL;
    const uint32_t sk = (no_alias && small_grid && nb >= 8u) ? 4u
                      : ((no_alias && small_grid && nb >= 4u) ? 2u : 1u);
    if (sk > 1u && h3_kernel_has_sm80<h3_q3k_gemm_tc_kernel<true>>()) {
      const cudaError_t me = cudaMemsetAsync(d_y, 0, y_bytes, cu_s);
      if (me != cudaSuccess) return static_cast<int>(me);
      const dim3 grid(tiles_n, tiles_m, sk);
      h3_q3k_gemm_tc_kernel<true><<<grid, 256u, 0, cu_s>>>(
          d_w, d_x, d_y, m_tokens, n_rows, k_cols, is_aligned_16(d_x));
      return static_cast<int>(cudaGetLastError());
    }
    if (h3_kernel_has_sm80<h3_q3k_gemm_tc_kernel<false>>()) {
      const dim3 grid(tiles_n, tiles_m, 1u);
      h3_q3k_gemm_tc_kernel<false><<<grid, 256u, 0, cu_s>>>(
          d_w, d_x, d_y, m_tokens, n_rows, k_cols, is_aligned_16(d_x));
      return static_cast<int>(cudaGetLastError());
    }
  }
  const uint32_t warps_per_block = 4u;
  const uint32_t threads = warps_per_block * 32u;
  const dim3 grid(1u + (n_rows - 1u) / warps_per_block, 1u + (m_tokens - 1u) / 8u, 1u);
  h3_q3k_gemm_kernel<<<grid, threads, 0, cu_s>>>(
      d_w, d_x, d_y, m_tokens, n_rows, k_cols);
  return static_cast<int>(cudaGetLastError());
}

int launch_h3_q4k_gemm_f32(const BlockQ4K* d_w,
                           const float* d_x,
                           float* d_y,
                           uint32_t m_tokens,
                           uint32_t n_rows,
                           uint32_t k_cols,
                           void* stream) noexcept {
  if (!d_w || !d_x || !d_y || m_tokens == 0u || m_tokens > 65535u || n_rows == 0u ||
      k_cols == 0u || (k_cols % kQkK) != 0u) return -1;
  cudaStream_t cu_s = static_cast<cudaStream_t>(stream);
  if (m_tokens >= 16u && is_aligned_2(d_w)) {
    const uint32_t tiles_n = 1u + (n_rows - 1u) / 32u;
    const uint32_t tiles_m = 1u + (m_tokens - 1u) / 64u;
    const uint32_t nb = k_cols / kQkK;
    const size_t y_bytes = static_cast<size_t>(m_tokens) * n_rows * sizeof(float);
    const size_t x_bytes = static_cast<size_t>(m_tokens) * k_cols * sizeof(float);
    const size_t w_bytes = static_cast<size_t>(n_rows) * nb * sizeof(BlockQ4K);
    const bool no_alias = !ranges_overlap(d_y, y_bytes, d_x, x_bytes) &&
                          !ranges_overlap(d_y, y_bytes, d_w, w_bytes);
    const bool small_grid = static_cast<uint64_t>(tiles_n) * tiles_m <= 160ULL;
    const uint32_t sk = (no_alias && small_grid && nb >= 8u) ? 4u
                      : ((no_alias && small_grid && nb >= 4u) ? 2u : 1u);
    if (sk > 1u && h3_kernel_has_sm80<h3_q4k_gemm_tc_kernel<true>>()) {
      const cudaError_t me = cudaMemsetAsync(d_y, 0, y_bytes, cu_s);
      if (me != cudaSuccess) return static_cast<int>(me);
      const dim3 grid(tiles_n, tiles_m, sk);
      h3_q4k_gemm_tc_kernel<true><<<grid, 256u, 0, cu_s>>>(
          d_w, d_x, d_y, m_tokens, n_rows, k_cols, is_aligned_16(d_x), is_aligned_4(d_w));
      return static_cast<int>(cudaGetLastError());
    }
    if (h3_kernel_has_sm80<h3_q4k_gemm_tc_kernel<false>>()) {
      const dim3 grid(tiles_n, tiles_m, 1u);
      h3_q4k_gemm_tc_kernel<false><<<grid, 256u, 0, cu_s>>>(
          d_w, d_x, d_y, m_tokens, n_rows, k_cols, is_aligned_16(d_x), is_aligned_4(d_w));
      return static_cast<int>(cudaGetLastError());
    }
  }
  const uint32_t warps_per_block = 4u;
  const uint32_t threads = warps_per_block * 32u;
  const dim3 grid(1u + (n_rows - 1u) / warps_per_block, 1u + (m_tokens - 1u) / 8u, 1u);
  h3_q4k_gemm_kernel<<<grid, threads, 0, cu_s>>>(
      d_w, d_x, d_y, m_tokens, n_rows, k_cols);
  return static_cast<int>(cudaGetLastError());
}

namespace {

__device__ __forceinline__ uint32_t h3_seg_mod_idx(uint32_t t, uint32_t aud_start, uint32_t txt_start, bool use_aud) {
  if (t < aud_start) return 0u;
  if (use_aud && t < txt_start) return 2u;
  return 1u;
}

__global__ void h3_rmsnorm_modulate_vec4_cached_kernel(const float4* __restrict__ x4,
                                                       const float4* __restrict__ norm_w4,
                                                       const float4* __restrict__ mod4,
                                                       float4* __restrict__ y4,
                                                       uint32_t dim4,
                                                       uint32_t dim,
                                                       uint32_t aud_start,
                                                       uint32_t txt_start,
                                                       uint32_t use_aud,
                                                       uint32_t shift_slot,
                                                       uint32_t scale_slot,
                                                       float eps) {
  constexpr uint32_t kMaxCache = 6u;
  const uint32_t tok = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const float4* xr = x4 + static_cast<size_t>(tok) * dim4;
  float4* yr = y4 + static_cast<size_t>(tok) * dim4;

  float4 cache[kMaxCache];
  float ss = 0.0f;
  #pragma unroll
  for (uint32_t c = 0u; c < kMaxCache; ++c) {
    const uint32_t i = tid + c * 256u;
    if (i < dim4) {
      const float4 v = xr[i];
      cache[c] = v;
      ss = __fmaf_rn(v.x, v.x, ss);
      ss = __fmaf_rn(v.y, v.y, ss);
      ss = __fmaf_rn(v.z, v.z, ss);
      ss = __fmaf_rn(v.w, v.w, ss);
    }
  }
  const double ws = h3_warp_sum_f64(static_cast<double>(ss));
  __shared__ double smem_sum[8];
  __shared__ float s_inv;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  if (lane == 0u) smem_sum[warp] = ws;
  __syncthreads();
  if (warp == 0u) {
    double s = (lane < 8u) ? smem_sum[lane] : 0.0;
    s = h3_warp_sum_f64(s);
    if (lane == 0u) s_inv = rsqrtf(static_cast<float>(s / static_cast<double>(dim)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;

  if (mod4) {
    const size_t mb = static_cast<size_t>(h3_seg_mod_idx(tok, aud_start, txt_start, use_aud != 0u)) * 6u * dim4;
    const float4* sh = mod4 + mb + static_cast<size_t>(shift_slot) * dim4;
    const float4* sc = mod4 + mb + static_cast<size_t>(scale_slot) * dim4;
    #pragma unroll
    for (uint32_t c = 0u; c < kMaxCache; ++c) {
      const uint32_t i = tid + c * 256u;
      if (i < dim4) {
        const float4 v = cache[c];
        const float4 nw = norm_w4[i];
        const float4 sv = sc[i];
        const float4 hv = sh[i];
        yr[i] = make_float4((v.x * inv * nw.x) * (1.0f + sv.x) + hv.x,
                            (v.y * inv * nw.y) * (1.0f + sv.y) + hv.y,
                            (v.z * inv * nw.z) * (1.0f + sv.z) + hv.z,
                            (v.w * inv * nw.w) * (1.0f + sv.w) + hv.w);
      }
    }
  } else {
    #pragma unroll
    for (uint32_t c = 0u; c < kMaxCache; ++c) {
      const uint32_t i = tid + c * 256u;
      if (i < dim4) {
        const float4 v = cache[c];
        const float4 nw = norm_w4[i];
        yr[i] = make_float4(v.x * inv * nw.x, v.y * inv * nw.y, v.z * inv * nw.z, v.w * inv * nw.w);
      }
    }
  }
}

__global__ void h3_rmsnorm_modulate_kernel(const float* __restrict__ x,
                                           const float* __restrict__ norm_w,
                                           const float* __restrict__ mod,
                                           float* __restrict__ y,
                                           uint32_t dim,
                                           uint32_t aud_start,
                                           uint32_t txt_start,
                                           uint32_t use_aud,
                                           uint32_t shift_slot,
                                           uint32_t scale_slot,
                                           float eps) {
  const uint32_t tok = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const float* xr = x + static_cast<size_t>(tok) * dim;
  float* yr = y + static_cast<size_t>(tok) * dim;
  float ss = 0.0f;
  for (uint32_t i = tid; i < dim; i += blockDim.x) {
    const float v = xr[i];
    ss = __fmaf_rn(v, v, ss);
  }
  const double ws = h3_warp_sum_f64(static_cast<double>(ss));
  __shared__ double smem_sum[8];
  __shared__ float s_inv;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  if (lane == 0u) smem_sum[warp] = ws;
  __syncthreads();
  if (warp == 0u) {
    const uint32_t nw = (blockDim.x + 31u) >> 5;
    double s = (lane < nw) ? smem_sum[lane] : 0.0;
    s = h3_warp_sum_f64(s);
    if (lane == 0u) s_inv = rsqrtf(static_cast<float>(s / static_cast<double>(dim)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  if (mod) {
    const size_t mb = static_cast<size_t>(h3_seg_mod_idx(tok, aud_start, txt_start, use_aud != 0u)) * 6u * dim;
    const float* sh = mod + mb + static_cast<size_t>(shift_slot) * dim;
    const float* sc = mod + mb + static_cast<size_t>(scale_slot) * dim;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
      yr[i] = (xr[i] * inv * norm_w[i]) * (1.0f + sc[i]) + sh[i];
    }
  } else {
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
      yr[i] = xr[i] * inv * norm_w[i];
    }
  }
}

__global__ void h3_gate_add_kernel(float* __restrict__ x,
                                   const float* __restrict__ delta,
                                   const float* __restrict__ mod,
                                   uint32_t dim,
                                   uint32_t aud_start,
                                   uint32_t txt_start,
                                   uint32_t use_aud,
                                   uint32_t gate_slot) {
  const uint32_t tok = blockIdx.y;
  const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= dim) return;
  const size_t idx = static_cast<size_t>(tok) * dim + col;
  if (mod) {
    const size_t mb = static_cast<size_t>(h3_seg_mod_idx(tok, aud_start, txt_start, use_aud != 0u)) * 6u * dim;
    x[idx] += mod[mb + static_cast<size_t>(gate_slot) * dim + col] * delta[idx];
  } else {
    x[idx] += delta[idx];
  }
}

// One warp per (token, head); requires head_dim == 128 (4 floats per lane).
__global__ void h3_qkv_split_rope_3d_kernel(const float* __restrict__ qkv,
                                            const float* __restrict__ qn,
                                            const float* __restrict__ kn,
                                            const float* __restrict__ coords,
                                            const float* __restrict__ inv_freq,
                                            float* __restrict__ q_out,
                                            float* __restrict__ k_out,
                                            float* __restrict__ v_out,
                                            uint32_t heads,
                                            uint32_t head_dim,
                                            float eps) {
  const uint32_t tok = blockIdx.y;
  const uint32_t h = blockIdx.x;
  const uint32_t lane = threadIdx.x; // 0..31
  const uint32_t qdim = heads * head_dim;
  const size_t qkv_base = static_cast<size_t>(tok) * qdim * 3u + static_cast<size_t>(h) * head_dim;
  const size_t dst_base = (static_cast<size_t>(tok) * heads + h) * head_dim;

  // Load 4 elements per lane for Q, K, V (head_dim == 128).
  float qv[4], kv[4];
  float qss = 0.0f, kss = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t d = lane + static_cast<uint32_t>(i) * 32u;
    const float q0 = qkv[qkv_base + d];
    const float k0 = qkv[qkv_base + qdim + d];
    qv[i] = q0;
    kv[i] = k0;
    qss += q0 * q0;
    kss += k0 * k0;
    v_out[dst_base + d] = qkv[qkv_base + 2u * qdim + d];
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    qss += __shfl_down_sync(0xFFFFFFFFu, qss, offset);
    kss += __shfl_down_sync(0xFFFFFFFFu, kss, offset);
  }
  const float qinv = __shfl_sync(0xFFFFFFFFu, rsqrtf(qss / 128.0f + eps), 0);
  const float kinv = __shfl_sync(0xFFFFFFFFu, rsqrtf(kss / 128.0f + eps), 0);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t d = lane + static_cast<uint32_t>(i) * 32u;
    qv[i] = qv[i] * qinv * qn[d];
    kv[i] = kv[i] * kinv * kn[d];
  }
  // Write normalized Q/K to shared memory for split-half 3D MM-RoPE (kHalf = 48 -> dims 0..95).
  __shared__ float sq[128];
  __shared__ float sk[128];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t d = lane + static_cast<uint32_t>(i) * 32u;
    sq[d] = qv[i];
    sk[d] = kv[i];
  }
  __syncwarp();
  if (coords && inv_freq) {
    const float ct = coords[static_cast<size_t>(tok) * 3u + 0u];
    const float ch = coords[static_cast<size_t>(tok) * 3u + 1u];
    const float cw = coords[static_cast<size_t>(tok) * 3u + 2u];
    for (uint32_t p = lane; p < 48u; p += 32u) {
      const uint32_t axis = p / 16u;
      const uint32_t k = p % 16u;
      const float pos_a = (axis == 0u) ? ct : ((axis == 1u) ? ch : cw);
      const float ang = pos_a * inv_freq[k];
      float s = 0.0f, c = 1.0f;
      h3_fast_sincosf(ang, s, c);
      const float q0 = sq[p], q1 = sq[p + 48u];
      sq[p] = q0 * c - q1 * s;
      sq[p + 48u] = q0 * s + q1 * c;
      const float k0 = sk[p], k1 = sk[p + 48u];
      sk[p] = k0 * c - k1 * s;
      sk[p + 48u] = k0 * s + k1 * c;
    }
    __syncwarp();
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t d = lane + static_cast<uint32_t>(i) * 32u;
    q_out[dst_base + d] = sq[d];
    k_out[dst_base + d] = sk[d];
  }
}

__global__ void h3_swiglu_split_kernel(const float* __restrict__ fc1,
                                       float* __restrict__ act,
                                       uint32_t mid) {
  const uint32_t tok = blockIdx.y;
  const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= mid) return;
  const float* row = fc1 + static_cast<size_t>(tok) * (mid * 2u);
  const float g = row[col];
  const float silu = g / (1.0f + __expf(-g));
  act[static_cast<size_t>(tok) * mid + col] = silu * row[mid + col];
}

} // namespace

int launch_h3_rmsnorm_modulate_f32(const float* d_x,
                                   const float* d_norm_w,
                                   const float* d_mod,
                                   float* d_y,
                                   uint32_t tokens,
                                   uint32_t dim,
                                   uint32_t aud_start,
                                   uint32_t txt_start,
                                   bool use_aud,
                                   uint32_t shift_slot,
                                   uint32_t scale_slot,
                                   float eps,
                                   void* stream) noexcept {
  if (!d_x || !d_norm_w || !d_y || tokens == 0u || dim == 0u || eps < 0.0f ||
      (d_mod && (shift_slot >= 6u || scale_slot >= 6u))) return -1;
  if ((dim & 3u) == 0u && dim <= 6144u && is_aligned_16(d_x) && is_aligned_16(d_norm_w) &&
      is_aligned_16(d_y) && (!d_mod || is_aligned_16(d_mod))) {
    h3_rmsnorm_modulate_vec4_cached_kernel<<<tokens, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(d_x), reinterpret_cast<const float4*>(d_norm_w),
        reinterpret_cast<const float4*>(d_mod), reinterpret_cast<float4*>(d_y),
        dim >> 2, dim, aud_start, txt_start, use_aud ? 1u : 0u, shift_slot, scale_slot, eps);
    return static_cast<int>(cudaGetLastError());
  }
  h3_rmsnorm_modulate_kernel<<<tokens, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
      d_x, d_norm_w, d_mod, d_y, dim, aud_start, txt_start, use_aud ? 1u : 0u, shift_slot, scale_slot, eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_h3_gate_add_f32(float* d_x,
                           const float* d_delta,
                           const float* d_mod,
                           uint32_t tokens,
                           uint32_t dim,
                           uint32_t aud_start,
                           uint32_t txt_start,
                           bool use_aud,
                           uint32_t gate_slot,
                           void* stream) noexcept {
  if (!d_x || !d_delta || tokens == 0u || dim == 0u || tokens > 65535u ||
      (d_mod && gate_slot >= 6u)) return -1;
  const dim3 grid((dim + 255u) / 256u, tokens, 1u);
  h3_gate_add_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
      d_x, d_delta, d_mod, dim, aud_start, txt_start, use_aud ? 1u : 0u, gate_slot);
  return static_cast<int>(cudaGetLastError());
}

int launch_h3_qkv_split_rope_3d_f32(const float* d_qkv,
                                    const float* d_qn,
                                    const float* d_kn,
                                    const float* d_coords,
                                    const float* d_inv_freq,
                                    float* d_q,
                                    float* d_k,
                                    float* d_v,
                                    uint32_t tokens,
                                    uint32_t heads,
                                    uint32_t head_dim,
                                    float eps,
                                    void* stream) noexcept {
  if (!d_qkv || !d_qn || !d_kn || !d_q || !d_k || !d_v ||
      tokens == 0u || heads == 0u || head_dim != 128u || tokens > 65535u) return -1;
  const dim3 grid(heads, tokens, 1u);
  h3_qkv_split_rope_3d_kernel<<<grid, 32u, 0, static_cast<cudaStream_t>(stream)>>>(
      d_qkv, d_qn, d_kn, d_coords, d_inv_freq, d_q, d_k, d_v, heads, head_dim, eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_h3_swiglu_split_f32(const float* d_fc1,
                               float* d_act,
                               uint32_t tokens,
                               uint32_t mid,
                               void* stream) noexcept {
  if (!d_fc1 || !d_act || tokens == 0u || mid == 0u || tokens > 65535u) return -1;
  const dim3 grid((mid + 255u) / 256u, tokens, 1u);
  h3_swiglu_split_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(d_fc1, d_act, mid);
  return static_cast<int>(cudaGetLastError());
}

namespace {

// One warp per (token, head) for H3 ViT-VAE (head_dim == 64, 2 floats/lane).
__global__ void h3_vae_qkv_rope_kernel(const float* __restrict__ qkv,
                                       const float* __restrict__ coords,
                                       const float* __restrict__ inv_freq,
                                       float* __restrict__ q_out,
                                       float* __restrict__ k_out,
                                       float* __restrict__ v_out,
                                       uint32_t heads,
                                       uint32_t n_rope_dims,
                                       uint32_t rope_pairs,
                                       uint32_t pairs_per_axis,
                                       float eps) {
  constexpr float kTwoPi = 6.28318530717958647692f;
  const uint32_t tok = blockIdx.y;
  const uint32_t h = blockIdx.x;
  const uint32_t lane = threadIdx.x; // 0..31
  const size_t hsrc = (static_cast<size_t>(tok) * heads + h) * 192u;
  const size_t hdst = (static_cast<size_t>(tok) * heads + h) * 64u;

  float q0 = qkv[hsrc + lane];
  float q1 = qkv[hsrc + lane + 32u];
  float k0 = qkv[hsrc + 64u + lane];
  float k1 = qkv[hsrc + 64u + lane + 32u];
  v_out[hdst + lane] = qkv[hsrc + 128u + lane];
  v_out[hdst + lane + 32u] = qkv[hsrc + 128u + lane + 32u];

  float qss = q0 * q0 + q1 * q1;
  float kss = k0 * k0 + k1 * k1;
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    qss += __shfl_down_sync(0xFFFFFFFFu, qss, offset);
    kss += __shfl_down_sync(0xFFFFFFFFu, kss, offset);
  }
  const float qinv = __shfl_sync(0xFFFFFFFFu, rsqrtf(qss / 64.0f + eps), 0);
  const float kinv = __shfl_sync(0xFFFFFFFFu, rsqrtf(kss / 64.0f + eps), 0);

  __shared__ float sq[64];
  __shared__ float sk[64];
  sq[lane] = q0 * qinv;
  sq[lane + 32u] = q1 * qinv;
  sk[lane] = k0 * kinv;
  sk[lane + 32u] = k1 * kinv;
  __syncwarp();

  if (coords && inv_freq && lane < rope_pairs) {
    const uint32_t axis = lane / pairs_per_axis;
    const uint32_t k = lane % pairs_per_axis;
    const float ang = kTwoPi * coords[static_cast<size_t>(tok) * n_rope_dims + axis] * inv_freq[k];
    float s = 0.0f, c = 1.0f;
    h3_fast_sincosf(ang, s, c);
    const float a0 = sq[lane], a1 = sq[lane + rope_pairs];
    sq[lane] = a0 * c - a1 * s;
    sq[lane + rope_pairs] = a0 * s + a1 * c;
    const float b0 = sk[lane], b1 = sk[lane + rope_pairs];
    sk[lane] = b0 * c - b1 * s;
    sk[lane + rope_pairs] = b0 * s + b1 * c;
  }
  __syncwarp();
  q_out[hdst + lane] = sq[lane];
  q_out[hdst + lane + 32u] = sq[lane + 32u];
  k_out[hdst + lane] = sk[lane];
  k_out[hdst + lane + 32u] = sk[lane + 32u];
}

} // namespace

int launch_h3_vae_qkv_rope_f32(const float* d_qkv,
                               const float* d_coords,
                               const float* d_inv_freq,
                               float* d_q,
                               float* d_k,
                               float* d_v,
                               uint32_t tokens,
                               uint32_t heads,
                               uint32_t n_rope_dims,
                               uint32_t rope_pairs,
                               uint32_t pairs_per_axis,
                               float eps,
                               void* stream) noexcept {
  if (!d_qkv || !d_q || !d_k || !d_v || tokens == 0u || heads == 0u || tokens > 65535u ||
      pairs_per_axis == 0u || rope_pairs > 32u) return -1;
  if (d_coords && d_inv_freq && rope_pairs > 0u &&
      (n_rope_dims == 0u || rope_pairs > static_cast<uint64_t>(n_rope_dims) * pairs_per_axis)) return -1;
  const dim3 grid(heads, tokens, 1u);
  h3_vae_qkv_rope_kernel<<<grid, 32u, 0, static_cast<cudaStream_t>(stream)>>>(
      d_qkv, d_coords, d_inv_freq, d_q, d_k, d_v, heads, n_rope_dims, rope_pairs, pairs_per_axis, eps);
  return static_cast<int>(cudaGetLastError());
}

namespace {

// Ampere+ 3-term Split-TF32 Tensor Core FP32 GEMM (BM=64, BN=32 for M<=64 with optional Split-K, or BN=64 for M>64; BK=16, 4 warps).
// Computes a_hi*b_hi + a_hi*b_lo + a_lo*b_hi (~20-21 bit mantissa, ~1e-5 relative error vs FP64 ref).
// Assumes finite operands (documented in h3_ops.hpp).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void h3_split_tf32(float v, uint32_t& hi, uint32_t& lo) {
  hi = sm86::f32_to_tf32(v);
  lo = sm86::f32_to_tf32(v - __uint_as_float(hi & 0xFFFFE000u));
}
#endif

template <bool FastCpAsync, uint32_t kWarpNTiles, bool UseSplitK = false>
__global__ void h3_f32_gemm_tf32_tc_kernel(const float* __restrict__ w,
                                           const float* __restrict__ bias,
                                           const float* __restrict__ x,
                                           float* __restrict__ y,
                                           uint32_t m_tokens,
                                           uint32_t n_rows,
                                           uint32_t k_cols) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr uint32_t kBN = kWarpNTiles * 16u;  // 2 -> 32, 4 -> 64
  constexpr uint32_t kWSteps = (kBN * 4u) / 128u;
  __shared__ alignas(16) float s_x[2][64][16];
  __shared__ alignas(16) float s_w[2][kBN][16];

  uint32_t tile_m = 0u, tile_n = 0u;
  h3_swizzle_grid_m8(tile_m, tile_n);
  const uint32_t tok_base = tile_m * 64u;
  const uint32_t row_base = tile_n * kBN;
  if (tok_base >= m_tokens || row_base >= n_rows) return;

  const uint32_t total_tiles = (k_cols + 15u) >> 4;
  uint32_t t_start = 0u;
  uint32_t t_end = total_tiles;
  if constexpr (UseSplitK) {
    const uint32_t t_per = (total_tiles + gridDim.z - 1u) / gridDim.z;
    t_start = blockIdx.z * t_per;
    t_end = (t_start + t_per < total_tiles) ? (t_start + t_per) : total_tiles;
    if (t_start >= t_end) return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp_id >> 1;
  const uint32_t wn = warp_id & 1u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid_g = lane & 3u;

  float acc[2][kWarpNTiles][4];
  #pragma unroll
  for (uint32_t mi = 0u; mi < 2u; ++mi)
    #pragma unroll
    for (uint32_t ni = 0u; ni < kWarpNTiles; ++ni)
      #pragma unroll
      for (uint32_t e = 0u; e < 4u; ++e) acc[mi][ni][e] = 0.0f;

  auto issue_tile = [&](uint32_t stage, uint32_t k_tile) {
    #pragma unroll
    for (uint32_t step = 0u; step < 2u; ++step) {
      const uint32_t idx = tid + step * 128u;
      const uint32_t r_loc = idx >> 2;
      const uint32_t c4 = idx & 3u;
      const uint32_t gk = k_tile + c4 * 4u;
      const uint32_t swz_c = h3_swz4(r_loc, c4) * 4u;
      const uint32_t gt = tok_base + r_loc;
      if constexpr (FastCpAsync) {
        const bool px = (gt < m_tokens) && (gk < k_cols);
        const void* sx = px ? static_cast<const void*>(x + static_cast<size_t>(gt) * k_cols + gk)
                            : static_cast<const void*>(x);
        sm86::cp_async16z(&s_x[stage][r_loc][swz_c], sx, px);
      } else {
        float4 vx = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gt < m_tokens) {
          const float* xp = x + static_cast<size_t>(gt) * k_cols + gk;
          if (gk + 0u < k_cols) vx.x = xp[0];
          if (gk + 1u < k_cols) vx.y = xp[1];
          if (gk + 2u < k_cols) vx.z = xp[2];
          if (gk + 3u < k_cols) vx.w = xp[3];
        }
        *reinterpret_cast<float4*>(&s_x[stage][r_loc][swz_c]) = vx;
      }
    }
    #pragma unroll
    for (uint32_t step = 0u; step < kWSteps; ++step) {
      const uint32_t idx = tid + step * 128u;
      const uint32_t r_loc = idx >> 2;
      const uint32_t c4 = idx & 3u;
      const uint32_t gk = k_tile + c4 * 4u;
      const uint32_t swz_c = h3_swz4(r_loc, c4) * 4u;
      const uint32_t gr = row_base + r_loc;
      if constexpr (FastCpAsync) {
        const bool pw = (gr < n_rows) && (gk < k_cols);
        const void* sw = pw ? static_cast<const void*>(w + static_cast<size_t>(gr) * k_cols + gk)
                            : static_cast<const void*>(w);
        sm86::cp_async16z(&s_w[stage][r_loc][swz_c], sw, pw);
      } else {
        float4 vw = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gr < n_rows) {
          const float* wp = w + static_cast<size_t>(gr) * k_cols + gk;
          if (gk + 0u < k_cols) vw.x = wp[0];
          if (gk + 1u < k_cols) vw.y = wp[1];
          if (gk + 2u < k_cols) vw.z = wp[2];
          if (gk + 3u < k_cols) vw.w = wp[3];
        }
        *reinterpret_cast<float4*>(&s_w[stage][r_loc][swz_c]) = vw;
      }
    }
    if constexpr (FastCpAsync) sm86::cp_async_commit();
  };

  issue_tile(0u, t_start * 16u);
  if constexpr (FastCpAsync) sm86::cp_async_wait<0>();
  __syncthreads();

  for (uint32_t t = t_start; t < t_end; ++t) {
    const uint32_t cur = (t - t_start) & 1u;
    const uint32_t next = cur ^ 1u;
    if constexpr (FastCpAsync) {
      if (t + 1u < t_end) issue_tile(next, (t + 1u) * 16u);
    }

    #pragma unroll
    for (uint32_t ks = 0u; ks < 2u; ++ks) {
      const uint32_t c_lo = ks * 2u;
      const uint32_t c_hi = c_lo + 1u;
      uint32_t a_hi[2][4];
      uint32_t a_lo[2][4];
      #pragma unroll
      for (uint32_t mi = 0u; mi < 2u; ++mi) {
        const uint32_t r0 = wm * 32u + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        h3_split_tf32(s_x[cur][r0][h3_swz4(r0, c_lo) * 4u + tid_g], a_hi[mi][0], a_lo[mi][0]);
        h3_split_tf32(s_x[cur][r1][h3_swz4(r1, c_lo) * 4u + tid_g], a_hi[mi][1], a_lo[mi][1]);
        h3_split_tf32(s_x[cur][r0][h3_swz4(r0, c_hi) * 4u + tid_g], a_hi[mi][2], a_lo[mi][2]);
        h3_split_tf32(s_x[cur][r1][h3_swz4(r1, c_hi) * 4u + tid_g], a_hi[mi][3], a_lo[mi][3]);
      }
      #pragma unroll
      for (uint32_t ni = 0u; ni < kWarpNTiles; ++ni) {
        const uint32_t nr = wn * (kWarpNTiles * 8u) + ni * 8u + gid;
        uint32_t b_hi[2], b_lo[2];
        h3_split_tf32(s_w[cur][nr][h3_swz4(nr, c_lo) * 4u + tid_g], b_hi[0], b_lo[0]);
        h3_split_tf32(s_w[cur][nr][h3_swz4(nr, c_hi) * 4u + tid_g], b_hi[1], b_lo[1]);
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
          sm86::mma_tf32_m16n8k8(acc[mi][ni], a_hi[mi], b_hi, acc[mi][ni]);
          sm86::mma_tf32_m16n8k8(acc[mi][ni], a_hi[mi], b_lo, acc[mi][ni]);
          sm86::mma_tf32_m16n8k8(acc[mi][ni], a_lo[mi], b_hi, acc[mi][ni]);
        }
      }
    }

    if (t + 1u < t_end) {
      if constexpr (!FastCpAsync) issue_tile(next, (t + 1u) * 16u);
      if constexpr (FastCpAsync) sm86::cp_async_wait<0>();
      __syncthreads();
    }
  }

  const bool apply_bias = (!UseSplitK) || (blockIdx.z == 0u);
  #pragma unroll
  for (uint32_t ni = 0u; ni < kWarpNTiles; ++ni) {
    const uint32_t c0 = row_base + wn * (kWarpNTiles * 8u) + ni * 8u + tid_g * 2u;
    const uint32_t c1 = c0 + 1u;
    const float b0 = (bias && apply_bias && c0 < n_rows) ? bias[c0] : 0.0f;
    const float b1 = (bias && apply_bias && c1 < n_rows) ? bias[c1] : 0.0f;
    #pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
      const uint32_t r0 = tok_base + wm * 32u + mi * 16u + gid;
      const uint32_t r1 = r0 + 8u;
      if (r0 < m_tokens) {
        if constexpr (UseSplitK) {
          if (c0 < n_rows) atomicAdd(&y[static_cast<size_t>(r0) * n_rows + c0], acc[mi][ni][0] + b0);
          if (c1 < n_rows) atomicAdd(&y[static_cast<size_t>(r0) * n_rows + c1], acc[mi][ni][1] + b1);
        } else {
          if (c0 < n_rows) y[static_cast<size_t>(r0) * n_rows + c0] = acc[mi][ni][0] + b0;
          if (c1 < n_rows) y[static_cast<size_t>(r0) * n_rows + c1] = acc[mi][ni][1] + b1;
        }
      }
      if (r1 < m_tokens) {
        if constexpr (UseSplitK) {
          if (c0 < n_rows) atomicAdd(&y[static_cast<size_t>(r1) * n_rows + c0], acc[mi][ni][2] + b0);
          if (c1 < n_rows) atomicAdd(&y[static_cast<size_t>(r1) * n_rows + c1], acc[mi][ni][3] + b1);
        } else {
          if (c0 < n_rows) y[static_cast<size_t>(r1) * n_rows + c0] = acc[mi][ni][2] + b0;
          if (c1 < n_rows) y[static_cast<size_t>(r1) * n_rows + c1] = acc[mi][ni][3] + b1;
        }
      }
    }
  }
#else
  (void)w; (void)bias; (void)x; (void)y; (void)m_tokens; (void)n_rows; (void)k_cols;
  __trap();
#endif
}

// Register-batched exact FP32 GEMM (up to 8 tokens per warp pass, weight loaded once per k-step).
__global__ void h3_f32_gemm_kernel(const float* __restrict__ w,
                                   const float* __restrict__ bias,
                                   const float* __restrict__ x,
                                   float* __restrict__ y,
                                   uint32_t m_tokens,
                                   uint32_t n_rows,
                                   uint32_t k_cols) {
  constexpr uint32_t kTm = 8u;
  const uint32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t tok_base = blockIdx.y * kTm;
  if (row >= n_rows || tok_base >= m_tokens) return;

  const uint32_t tok_n = (m_tokens - tok_base < kTm) ? (m_tokens - tok_base) : kTm;
  const float* wrow = w + static_cast<size_t>(row) * k_cols;
  float acc[kTm];
  #pragma unroll
  for (uint32_t t = 0; t < kTm; ++t) acc[t] = 0.0f;

  for (uint32_t k = lane; k < k_cols; k += 32u) {
    const float wv = wrow[k];
    for (uint32_t t = 0; t < tok_n; ++t) {
      acc[t] = __fmaf_rn(wv, x[static_cast<size_t>(tok_base + t) * k_cols + k], acc[t]);
    }
  }
  const float b = bias ? bias[row] : 0.0f;
  for (uint32_t t = 0; t < tok_n; ++t) {
    float v = acc[t];
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    if (lane == 0u) {
      y[static_cast<size_t>(tok_base + t) * n_rows + row] = v + b;
    }
  }
}

__global__ void h3_add_bias_vec4_kernel(float4* __restrict__ y4,
                                        const float4* __restrict__ bias4,
                                        uint32_t m_tokens,
                                        uint32_t n4) {
  const uint32_t col4 = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t tok = blockIdx.y;
  if (tok >= m_tokens || col4 >= n4) return;
  const size_t idx = static_cast<size_t>(tok) * n4 + col4;
  const float4 v = y4[idx];
  const float4 b = bias4[col4];
  y4[idx] = make_float4(v.x + b.x, v.y + b.y, v.z + b.z, v.w + b.w);
}

__global__ void h3_add_bias_kernel(float* __restrict__ y,
                                   const float* __restrict__ bias,
                                   uint32_t m_tokens,
                                   uint32_t n_rows) {
  const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t tok = blockIdx.y;
  if (tok >= m_tokens || col >= n_rows) return;
  y[static_cast<size_t>(tok) * n_rows + col] += bias[col];
}

__global__ void h3_add_bias_1d_kernel(float* __restrict__ y,
                                      const float* __restrict__ bias,
                                      uint32_t m_tokens,
                                      uint32_t n_rows) {
  const uint64_t total = static_cast<uint64_t>(m_tokens) * n_rows;
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  y[idx] += bias[idx % n_rows];
}

} // namespace

int launch_h3_f32_gemm_f32(const float* d_w,
                           const float* d_bias,
                           const float* d_x,
                           float* d_y,
                           uint32_t m_tokens,
                           uint32_t n_rows,
                           uint32_t k_cols,
                           void* stream) noexcept {
  if (!d_w || !d_x || !d_y || m_tokens == 0u || n_rows == 0u || k_cols == 0u) return -1;
  if (m_tokens >= 16u && k_cols >= 16u) {
    const uint32_t tiles_m = 1u + (m_tokens - 1u) / 64u;
    if (tiles_m <= 65535u) {
      const bool fast_cp = is_aligned_16(d_w) && is_aligned_16(d_x) && ((k_cols & 3u) == 0u);
      cudaStream_t cu_s = static_cast<cudaStream_t>(stream);
      if (m_tokens <= 64u) {
        const uint32_t tiles_n32 = 1u + (n_rows - 1u) / 32u;
        const size_t y_bytes = static_cast<size_t>(m_tokens) * n_rows * sizeof(float);
        const size_t x_bytes = static_cast<size_t>(m_tokens) * k_cols * sizeof(float);
        const size_t w_bytes = static_cast<size_t>(n_rows) * k_cols * sizeof(float);
        const size_t b_bytes = d_bias ? static_cast<size_t>(n_rows) * sizeof(float) : 0u;
        const bool no_alias = !ranges_overlap(d_y, y_bytes, d_x, x_bytes) &&
                              !ranges_overlap(d_y, y_bytes, d_w, w_bytes) &&
                              !ranges_overlap(d_y, y_bytes, d_bias, b_bytes);
        const uint32_t sk = (no_alias && tiles_n32 <= 160u && k_cols >= 512u) ? 4u
                          : ((no_alias && tiles_n32 <= 160u && k_cols >= 128u) ? 2u : 1u);
        if (sk > 1u) {
          const dim3 grid(tiles_n32, tiles_m, sk);
          if (fast_cp && h3_kernel_has_sm80<h3_f32_gemm_tf32_tc_kernel<true, 2u, true>>()) {
            const cudaError_t me = cudaMemsetAsync(d_y, 0, y_bytes, cu_s);
            if (me != cudaSuccess) return static_cast<int>(me);
            h3_f32_gemm_tf32_tc_kernel<true, 2u, true><<<grid, 128u, 0, cu_s>>>(d_w, d_bias, d_x, d_y, m_tokens, n_rows, k_cols);
            return static_cast<int>(cudaGetLastError());
          }
          if (!fast_cp && h3_kernel_has_sm80<h3_f32_gemm_tf32_tc_kernel<false, 2u, true>>()) {
            const cudaError_t me = cudaMemsetAsync(d_y, 0, y_bytes, cu_s);
            if (me != cudaSuccess) return static_cast<int>(me);
            h3_f32_gemm_tf32_tc_kernel<false, 2u, true><<<grid, 128u, 0, cu_s>>>(d_w, d_bias, d_x, d_y, m_tokens, n_rows, k_cols);
            return static_cast<int>(cudaGetLastError());
          }
        }
        const dim3 grid(tiles_n32, tiles_m, 1u);
        if (fast_cp && h3_kernel_has_sm80<h3_f32_gemm_tf32_tc_kernel<true, 2u, false>>()) {
          h3_f32_gemm_tf32_tc_kernel<true, 2u, false><<<grid, 128u, 0, cu_s>>>(
              d_w, d_bias, d_x, d_y, m_tokens, n_rows, k_cols);
          return static_cast<int>(cudaGetLastError());
        }
        if (!fast_cp && h3_kernel_has_sm80<h3_f32_gemm_tf32_tc_kernel<false, 2u, false>>()) {
          h3_f32_gemm_tf32_tc_kernel<false, 2u, false><<<grid, 128u, 0, cu_s>>>(
              d_w, d_bias, d_x, d_y, m_tokens, n_rows, k_cols);
          return static_cast<int>(cudaGetLastError());
        }
      } else {
        const dim3 grid(1u + (n_rows - 1u) / 64u, tiles_m, 1u);
        if (fast_cp && h3_kernel_has_sm80<h3_f32_gemm_tf32_tc_kernel<true, 4u, false>>()) {
          h3_f32_gemm_tf32_tc_kernel<true, 4u, false><<<grid, 128u, 0, cu_s>>>(
              d_w, d_bias, d_x, d_y, m_tokens, n_rows, k_cols);
          return static_cast<int>(cudaGetLastError());
        }
        if (!fast_cp && h3_kernel_has_sm80<h3_f32_gemm_tf32_tc_kernel<false, 4u, false>>()) {
          h3_f32_gemm_tf32_tc_kernel<false, 4u, false><<<grid, 128u, 0, cu_s>>>(
              d_w, d_bias, d_x, d_y, m_tokens, n_rows, k_cols);
          return static_cast<int>(cudaGetLastError());
        }
      }
    }
  }
  const uint32_t warps_per_block = 4u;
  const uint32_t threads = warps_per_block * 32u;
  const uint32_t gy = 1u + (m_tokens - 1u) / 8u;
  if (gy > 65535u) return -1;
  const dim3 grid(1u + (n_rows - 1u) / warps_per_block, gy, 1u);
  h3_f32_gemm_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      d_w, d_bias, d_x, d_y, m_tokens, n_rows, k_cols);
  return static_cast<int>(cudaGetLastError());
}

int launch_h3_add_bias_f32(float* d_y,
                           const float* d_bias,
                           uint32_t m_tokens,
                           uint32_t n_rows,
                           void* stream) noexcept {
  if (!d_y || !d_bias || m_tokens == 0u || n_rows == 0u) return -1;
  if (m_tokens <= 65535u) {
    if ((n_rows & 3u) == 0u && is_aligned_16(d_y) && is_aligned_16(d_bias)) {
      const uint32_t n4 = n_rows >> 2;
      const dim3 grid(1u + (n4 - 1u) / 256u, m_tokens, 1u);
      h3_add_bias_vec4_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
          reinterpret_cast<float4*>(d_y), reinterpret_cast<const float4*>(d_bias), m_tokens, n4);
      return static_cast<int>(cudaGetLastError());
    }
    const dim3 grid(1u + (n_rows - 1u) / 256u, m_tokens, 1u);
    h3_add_bias_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        d_y, d_bias, m_tokens, n_rows);
    return static_cast<int>(cudaGetLastError());
  }
  const uint64_t total = static_cast<uint64_t>(m_tokens) * n_rows;
  const uint64_t blocks = 1ULL + (total - 1ULL) / 256ULL;
  if (blocks > 2147483647ULL) return -1;
  h3_add_bias_1d_kernel<<<static_cast<uint32_t>(blocks), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
      d_y, d_bias, m_tokens, n_rows);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
