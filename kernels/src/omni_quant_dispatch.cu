// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_quant_dispatch.hpp"

#include "felsic_kernels/h3_ops.hpp"
#include "felsic_kernels/klein9b_ops.hpp"
#include "felsic_kernels/omni_iq3s_grid.hpp"
#include "felsic_kernels/omni_kquant.hpp"

#include <cstring>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

inline float fp16_to_f32_host(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
  uint32_t f_bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      f_bits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      f_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    f_bits = sign | 0x7F800000u | (mant << 13);
  } else {
    f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f_bits, sizeof(out));
  return out;
}

inline float bf16_to_f32_host(uint16_t b) noexcept {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

__device__ __forceinline__ float fp16_to_f32_dev(uint16_t h) {
  __half_raw raw;
  raw.x = h;
  return __half2float(__half(raw));
}

__device__ __forceinline__ float2 u32_to_half2_f2(uint32_t bits) {
  __half2 h2;
  std::memcpy(&h2, &bits, sizeof(h2));
  return __half22float2(h2);
}

__device__ __forceinline__ float2 u32_to_bf162_f2(uint32_t bits) {
  __nv_bfloat162 b2;
  std::memcpy(&b2, &bits, sizeof(b2));
  return __bfloat1622float2(b2);
}

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__host__ __device__ __forceinline__ uint32_t load_u32_le(const uint8_t b[4]) {
  return static_cast<uint32_t>(b[0]) |
         (static_cast<uint32_t>(b[1]) << 8) |
         (static_cast<uint32_t>(b[2]) << 16) |
         (static_cast<uint32_t>(b[3]) << 24);
}

template <bool ALIGNED>
__device__ __forceinline__ float4 load_f4(const float* p) {
  if constexpr (ALIGNED) {
    return __ldg(reinterpret_cast<const float4*>(p));
  } else {
    return make_float4(__ldg(p), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
  }
}

template <bool ALIGNED>
__device__ __forceinline__ uint16_t load_u16_safe(const void* p) {
  if constexpr (ALIGNED) {
    return __ldg(static_cast<const uint16_t*>(p));
  } else {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    return static_cast<uint16_t>(static_cast<uint32_t>(__ldg(b)) | (static_cast<uint32_t>(__ldg(b + 1)) << 8));
  }
}

template <bool ALIGNED>
__device__ __forceinline__ uint32_t load_u32_a2(const void* p) {
  if constexpr (ALIGNED) {
    const uint16_t* q = static_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(__ldg(q)) | (static_cast<uint32_t>(__ldg(q + 1)) << 16);
  } else {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    return static_cast<uint32_t>(__ldg(b)) |
           (static_cast<uint32_t>(__ldg(b + 1)) << 8) |
           (static_cast<uint32_t>(__ldg(b + 2)) << 16) |
           (static_cast<uint32_t>(__ldg(b + 3)) << 24);
  }
}

template <bool ALIGNED>
__device__ __forceinline__ uint32_t load_u32_a4(const void* p) {
  if constexpr (ALIGNED) {
    return __ldg(static_cast<const uint32_t*>(p));
  } else {
    return load_u32_a2<false>(p);
  }
}

__device__ __forceinline__ float u8_to_f32_fast(uint32_t u) {
  return __fsub_rn(__uint_as_float(0x4B000000u | (u & 0xFFu)), 8388608.0f);
}

__device__ __forceinline__ float i8_to_f32_fast(uint32_t b) {
  return __fsub_rn(__uint_as_float(0x4B000000u | ((b & 0xFFu) ^ 0x80u)), 8388736.0f);
}

__device__ __forceinline__ float dot_u8x4_f4(uint32_t q4, float4 xv) {
  return fmaf(u8_to_f32_fast(q4), xv.x,
              fmaf(u8_to_f32_fast(q4 >> 8), xv.y,
                   fmaf(u8_to_f32_fast(q4 >> 16), xv.z, u8_to_f32_fast(q4 >> 24) * xv.w)));
}

__device__ __forceinline__ float dot_i8x4_f4(uint32_t q4, float4 xv) {
  return fmaf(i8_to_f32_fast(q4), xv.x,
              fmaf(i8_to_f32_fast(q4 >> 8), xv.y,
                   fmaf(i8_to_f32_fast(q4 >> 16), xv.z, i8_to_f32_fast(q4 >> 24) * xv.w)));
}

__device__ __forceinline__ float iq3s_signed_dot4(uint32_t g, uint32_t sgn4, float4 xv) {
  const float m0 = __uint_as_float(__float_as_uint(u8_to_f32_fast(g)) ^ ((sgn4 & 1u) << 31));
  const float m1 = __uint_as_float(__float_as_uint(u8_to_f32_fast(g >> 8)) ^ ((sgn4 & 2u) << 30));
  const float m2 = __uint_as_float(__float_as_uint(u8_to_f32_fast(g >> 16)) ^ ((sgn4 & 4u) << 29));
  const float m3 = __uint_as_float(__float_as_uint(u8_to_f32_fast(g >> 24)) ^ ((sgn4 & 8u) << 28));
  return fmaf(m0, xv.x, fmaf(m1, xv.y, fmaf(m2, xv.z, m3 * xv.w)));
}

// ---------------------------------------------------------------------------
// Ampere-Vectorized Warp-per-Row GEMV Kernels (0 B smem, 0 B stack/spills)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128) f32_gemv_kernel(const float* __restrict__ w,
                                                       const float* __restrict__ x,
                                                       float* __restrict__ y,
                                                       uint32_t rows,
                                                       uint32_t cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;
  const float* wr = w + static_cast<size_t>(row) * cols;
  float acc = 0.0f;
  const bool vec4_ok = ((cols & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
  if (vec4_ok) {
    const uint32_t n4 = cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(wr);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    #pragma unroll 2
    for (uint32_t i = lane; i < n4; i += 32u) {
      const float4 wv = __ldg(w4 + i);
      const float4 xv = __ldg(x4 + i);
      acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
    }
  } else {
    for (uint32_t c = lane; c < cols; c += 32u) acc = fmaf(__ldg(wr + c), __ldg(x + c), acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

__global__ void __launch_bounds__(128) f16_gemv_kernel(const uint16_t* __restrict__ w,
                                                       const float* __restrict__ x,
                                                       float* __restrict__ y,
                                                       uint32_t rows,
                                                       uint32_t cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;
  const uint16_t* wr = w + static_cast<size_t>(row) * cols;
  float acc = 0.0f;
  const bool vec8_ok = ((cols & 7u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
  if (vec8_ok) {
    const uint32_t n8 = cols >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(wr);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    #pragma unroll 2
    for (uint32_t i = lane; i < n8; i += 32u) {
      const uint4 v = __ldg(w8 + i);
      const float4 xlo = __ldg(x4 + (i << 1));
      const float4 xhi = __ldg(x4 + (i << 1) + 1u);
      const float2 f0 = u32_to_half2_f2(v.x);
      const float2 f1 = u32_to_half2_f2(v.y);
      const float2 f2 = u32_to_half2_f2(v.z);
      const float2 f3 = u32_to_half2_f2(v.w);
      acc = fmaf(f0.x, xlo.x, fmaf(f0.y, xlo.y, fmaf(f1.x, xlo.z, fmaf(f1.y, xlo.w, acc))));
      acc = fmaf(f2.x, xhi.x, fmaf(f2.y, xhi.y, fmaf(f3.x, xhi.z, fmaf(f3.y, xhi.w, acc))));
    }
  } else {
    for (uint32_t c = lane; c < cols; c += 32u) acc = fmaf(fp16_to_f32_dev(__ldg(wr + c)), __ldg(x + c), acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

__global__ void __launch_bounds__(128) bf16_gemv_kernel(const uint16_t* __restrict__ w,
                                                        const float* __restrict__ x,
                                                        float* __restrict__ y,
                                                        uint32_t rows,
                                                        uint32_t cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;
  const uint16_t* wr = w + static_cast<size_t>(row) * cols;
  float acc = 0.0f;
  const bool vec8_ok = ((cols & 7u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
  if (vec8_ok) {
    const uint32_t n8 = cols >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(wr);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    #pragma unroll 2
    for (uint32_t i = lane; i < n8; i += 32u) {
      const uint4 v = __ldg(w8 + i);
      const float4 xlo = __ldg(x4 + (i << 1));
      const float4 xhi = __ldg(x4 + (i << 1) + 1u);
      const float2 f0 = u32_to_bf162_f2(v.x);
      const float2 f1 = u32_to_bf162_f2(v.y);
      const float2 f2 = u32_to_bf162_f2(v.z);
      const float2 f3 = u32_to_bf162_f2(v.w);
      acc = fmaf(f0.x, xlo.x, fmaf(f0.y, xlo.y, fmaf(f1.x, xlo.z, fmaf(f1.y, xlo.w, acc))));
      acc = fmaf(f2.x, xhi.x, fmaf(f2.y, xhi.y, fmaf(f3.x, xhi.z, fmaf(f3.y, xhi.w, acc))));
    }
  } else {
    for (uint32_t c = lane; c < cols; c += 32u) acc = fmaf(bf16_to_f32_dev(__ldg(wr + c)), __ldg(x + c), acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// Q4_1 (20B/32, 4B aligned): 4 lanes/block (8 blocks/warp step), 32-bit loads + 2x float4 x + factored d/m!
template <bool W_A4, bool X_A16>
__global__ void __launch_bounds__(128) q4_1_gemv_f32_kernel(const BlockQ4_1* __restrict__ w,
                                                            const float* __restrict__ x,
                                                            float* __restrict__ y,
                                                            uint32_t rows,
                                                            uint32_t bpr) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;
  const uint32_t b_lane = lane >> 2;        // 0..7 (8 blocks/warp step)
  const uint32_t sub = (lane & 3u) * 4u;    // 0, 4, 8, 12
  const BlockQ4_1* rp = w + static_cast<size_t>(row) * bpr;

  float acc = 0.0f;
  #pragma unroll 2
  for (uint32_t b = b_lane; b < bpr; b += 8u) {
    const BlockQ4_1* blk = rp + b;
    const float2 dm = u32_to_half2_f2(load_u32_a4<W_A4>(blk));
    const uint32_t qw = load_u32_a4<W_A4>(blk->qs + sub);
    const float* xb = x + static_cast<size_t>(b) * kQk32 + sub;
    const float4 xlo = load_f4<X_A16>(xb);
    const float4 xhi = load_f4<X_A16>(xb + 16u);
    const float dot = dot_u8x4_f4(qw & 0x0F0F0F0Fu, xlo) + dot_u8x4_f4((qw >> 4) & 0x0F0F0F0Fu, xhi);
    const float sx = (xlo.x + xlo.y + xlo.z + xlo.w) + (xhi.x + xhi.y + xhi.z + xhi.w);
    acc = fmaf(dm.x, dot, fmaf(dm.y, sx, acc));
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// Q5_0 (22B/32, 2B aligned): 4 lanes/block (8 blocks/warp step), 2B-safe 32-bit loads + 2x float4 x!
template <bool W_A2, bool X_A16>
__global__ void __launch_bounds__(128) q5_0_gemv_f32_kernel(const BlockQ5_0* __restrict__ w,
                                                            const float* __restrict__ x,
                                                            float* __restrict__ y,
                                                            uint32_t rows,
                                                            uint32_t bpr) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;
  const uint32_t b_lane = lane >> 2;
  const uint32_t sub = (lane & 3u) * 4u;    // 0, 4, 8, 12
  const BlockQ5_0* rp = w + static_cast<size_t>(row) * bpr;

  float acc = 0.0f;
  #pragma unroll 2
  for (uint32_t b = b_lane; b < bpr; b += 8u) {
    const BlockQ5_0* blk = rp + b;
    const float d = fp16_to_f32_dev(load_u16_safe<W_A2>(&blk->d));
    const uint32_t qh = load_u32_a2<W_A2>(blk->qh);
    const uint32_t qw = load_u32_a2<W_A2>(blk->qs + sub);
    const uint32_t h_lo = (qh >> sub) & 0x0Fu;
    const uint32_t h_hi = (qh >> (sub + 16u)) & 0x0Fu;
    // Spread 4 bits of h_lo/h_hi into bit 4 of each of the 4 bytes!
    const uint32_t hb_lo = ((h_lo & 1u) << 4) | ((h_lo & 2u) << 11) | ((h_lo & 4u) << 18) | ((h_lo & 8u) << 25);
    const uint32_t hb_hi = ((h_hi & 1u) << 4) | ((h_hi & 2u) << 11) | ((h_hi & 4u) << 18) | ((h_hi & 8u) << 25);
    const uint32_t u_lo = (qw & 0x0F0F0F0Fu) | hb_lo;
    const uint32_t u_hi = ((qw >> 4) & 0x0F0F0F0Fu) | hb_hi;
    // Subtract 16 per byte: u in [0..31] -> q in [-16..15] as signed int8x4!
    const uint32_t q_lo = (u_lo & 0x0F0F0F0Fu) | (((~u_lo) & 0x10101010u) * 0x0Fu);
    const uint32_t q_hi = (u_hi & 0x0F0F0F0Fu) | (((~u_hi) & 0x10101010u) * 0x0Fu);
    const float* xb = x + static_cast<size_t>(b) * kQk32 + sub;
    const float dot = dot_i8x4_f4(q_lo, load_f4<X_A16>(xb)) + dot_i8x4_f4(q_hi, load_f4<X_A16>(xb + 16u));
    acc = fmaf(d, dot, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// Q5_1 (24B/32, 4B aligned): 4 lanes/block (8 blocks/warp step), 32-bit loads + 2x float4 x + factored d/m!
template <bool W_A4, bool X_A16>
__global__ void __launch_bounds__(128) q5_1_gemv_f32_kernel(const BlockQ5_1* __restrict__ w,
                                                            const float* __restrict__ x,
                                                            float* __restrict__ y,
                                                            uint32_t rows,
                                                            uint32_t bpr) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;
  const uint32_t b_lane = lane >> 2;
  const uint32_t sub = (lane & 3u) * 4u;
  const BlockQ5_1* rp = w + static_cast<size_t>(row) * bpr;

  float acc = 0.0f;
  #pragma unroll 2
  for (uint32_t b = b_lane; b < bpr; b += 8u) {
    const BlockQ5_1* blk = rp + b;
    const float2 dm = u32_to_half2_f2(load_u32_a4<W_A4>(blk));
    const uint32_t qh = load_u32_a4<W_A4>(blk->qh);
    const uint32_t qw = load_u32_a4<W_A4>(blk->qs + sub);
    const uint32_t h_lo = (qh >> sub) & 0x0Fu;
    const uint32_t h_hi = (qh >> (sub + 16u)) & 0x0Fu;
    const uint32_t hb_lo = ((h_lo & 1u) << 4) | ((h_lo & 2u) << 11) | ((h_lo & 4u) << 18) | ((h_lo & 8u) << 25);
    const uint32_t hb_hi = ((h_hi & 1u) << 4) | ((h_hi & 2u) << 11) | ((h_hi & 4u) << 18) | ((h_hi & 8u) << 25);
    const uint32_t u_lo = (qw & 0x0F0F0F0Fu) | hb_lo;
    const uint32_t u_hi = ((qw >> 4) & 0x0F0F0F0Fu) | hb_hi;
    const float* xb = x + static_cast<size_t>(b) * kQk32 + sub;
    const float4 xlo = load_f4<X_A16>(xb);
    const float4 xhi = load_f4<X_A16>(xb + 16u);
    const float dot = dot_u8x4_f4(u_lo, xlo) + dot_u8x4_f4(u_hi, xhi);
    const float sx = (xlo.x + xlo.y + xlo.z + xlo.w) + (xhi.x + xhi.y + xhi.z + xhi.w);
    acc = fmaf(dm.x, dot, fmaf(dm.y, sx, acc));
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// Q8_1 (36B/32, 4B aligned): 4 lanes/block (8 blocks/warp step), 2x 32-bit loads + 2x float4 x!
template <bool W_A4, bool X_A16>
__global__ void __launch_bounds__(128) q8_1_gemv_f32_kernel(const BlockQ8_1* __restrict__ w,
                                                            const float* __restrict__ x,
                                                            float* __restrict__ y,
                                                            uint32_t rows,
                                                            uint32_t bpr) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;
  const uint32_t b_lane = lane >> 2;
  const uint32_t sub = (lane & 3u) * 8u;    // 0, 8, 16, 24
  const BlockQ8_1* rp = w + static_cast<size_t>(row) * bpr;

  float acc = 0.0f;
  #pragma unroll 2
  for (uint32_t b = b_lane; b < bpr; b += 8u) {
    const BlockQ8_1* blk = rp + b;
    const float d = fp16_to_f32_dev(load_u16_safe<W_A4>(&blk->d));
    const uint32_t q0 = load_u32_a4<W_A4>(blk->qs + sub);
    const uint32_t q1 = load_u32_a4<W_A4>(blk->qs + sub + 4u);
    const float* xb = x + static_cast<size_t>(b) * kQk32 + sub;
    const float dot = dot_i8x4_f4(q0, load_f4<X_A16>(xb)) + dot_i8x4_f4(q1, load_f4<X_A16>(xb + 4u));
    acc = fmaf(d, dot, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// IQ3_S (110B/256, 2B aligned): 16 lanes/superblock (2 superblocks/warp step), contiguous x[0..127] float4 loads!
template <bool W_A2, bool X_A16>
__global__ void __launch_bounds__(128) iq3_s_gemv_f32_kernel(const BlockIQ3S* __restrict__ w,
                                                             const float* __restrict__ x,
                                                             float* __restrict__ y,
                                                             uint32_t rows,
                                                             uint32_t bpr) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;

  const uint32_t sb_lane = lane >> 4;          // 0..1 (2 superblocks/warp step)
  const uint32_t l16 = lane & 15u;             // 0..15 (128 consecutive x elements per half!)
  const uint32_t ib_half = l16 >> 2;           // 0..3
  const uint32_t q = l16 & 3u;                 // 0..3 (8 weights per half)
  const uint32_t qh_sh = q * 2u;
  const uint32_t nib_shift = 4u * (ib_half & 1u);
  const BlockIQ3S* rp = w + static_cast<size_t>(row) * bpr;

  float acc = 0.0f;
  for (uint32_t b = sb_lane; b < bpr; b += 2u) {
    const BlockIQ3S* blk = rp + b;
    const float d = fp16_to_f32_dev(load_u16_safe<W_A2>(&blk->d));
    const float* xb = x + static_cast<size_t>(b) * 256u + l16 * 8u;

    float block_acc = 0.0f;
    #pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
      const uint32_t ib32 = h * 4u + ib_half;
      const uint32_t sc_u = 1u + 2u * ((static_cast<uint32_t>(__ldg(blk->scales + (ib32 >> 1))) >> nib_shift) & 0x0Fu);
      const uint32_t qh = static_cast<uint32_t>(__ldg(blk->qh + ib32));
      const uint32_t sgn = static_cast<uint32_t>(__ldg(blk->signs + ib32 * 4u + q));
      const uint32_t qs2 = static_cast<uint32_t>(load_u16_safe<W_A2>(blk->qs + ib32 * 8u + q * 2u));
      const uint32_t idx0 = (qs2 & 0xFFu) | (((qh >> qh_sh) & 1u) << 8);
      const uint32_t idx1 = (qs2 >> 8) | (((qh >> (qh_sh + 1u)) & 1u) << 8);
      const uint32_t g0 = __ldg(&kIq3SGridDev[idx0]);
      const uint32_t g1 = __ldg(&kIq3SGridDev[idx1]);
      const float local = iq3s_signed_dot4(g0, sgn & 0x0Fu, load_f4<X_A16>(xb + h * 128u)) +
                          iq3s_signed_dot4(g1, sgn >> 4, load_f4<X_A16>(xb + h * 128u + 4u));
      block_acc = fmaf(u8_to_f32_fast(sc_u), local, block_acc);
    }
    acc = fmaf(d, block_acc, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

void iq3_s_gemv_ref_f32(const BlockIQ3S* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept {
  const uint32_t bpr = cols / 256u;
  for (uint32_t r = 0; r < rows; ++r) {
    const BlockIQ3S* rp = w + static_cast<size_t>(r) * bpr;
    double acc = 0.0;
    for (uint32_t b = 0; b < bpr; ++b) {
      const BlockIQ3S& blk = rp[b];
      const float d = fp16_to_f32_host(blk.d);
      const float* xb = x + static_cast<size_t>(b) * 256u;
      for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
        const float dl = d * static_cast<float>(1u + 2u * ((blk.scales[ib32 >> 1] >> (4u * (ib32 & 1u))) & 0x0Fu));
        const uint8_t qh = blk.qh[ib32];
        for (uint32_t q = 0; q < 4u; ++q) {
          const uint32_t s_idx = ib32 * 4u + q;
          const uint8_t sgn = blk.signs[s_idx];
          const uint32_t idx0 = static_cast<uint32_t>(blk.qs[ib32 * 8u + q * 2u]) | (((qh >> (q * 2u)) & 1u) << 8);
          const uint32_t idx1 = static_cast<uint32_t>(blk.qs[ib32 * 8u + q * 2u + 1u]) | (((qh >> (q * 2u + 1u)) & 1u) << 8);
          const uint32_t g0 = kIq3SGridHost[idx0];
          const uint32_t g1 = kIq3SGridHost[idx1];
          for (uint32_t j = 0; j < 4u; ++j) {
            const float v0 = dl * ((sgn & (1u << j)) ? -1.0f : 1.0f) * static_cast<float>((g0 >> (8u * j)) & 0xFFu);
            const float v1 = dl * ((sgn & (1u << (j + 4u))) ? -1.0f : 1.0f) * static_cast<float>((g1 >> (8u * j)) & 0xFFu);
            acc += static_cast<double>(v0) * xb[s_idx * 8u + j];
            acc += static_cast<double>(v1) * xb[s_idx * 8u + j + 4u];
          }
        }
      }
    }
    y[r] = static_cast<float>(acc);
  }
}

// ---- CPU FP32 Oracle Helpers ----

void q4_1_gemv_ref_f32(const BlockQ4_1* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept {
  const uint32_t bpr = cols / kQk32;
  for (uint32_t r = 0; r < rows; ++r) {
    const BlockQ4_1* rp = w + static_cast<size_t>(r) * bpr;
    double acc = 0.0;
    for (uint32_t b = 0; b < bpr; ++b) {
      const float d = fp16_to_f32_host(rp[b].d);
      const float m = fp16_to_f32_host(rp[b].m);
      const float* xb = x + static_cast<size_t>(b) * kQk32;
      for (uint32_t j = 0; j < 16u; ++j) {
        const uint8_t qb = rp[b].qs[j];
        acc += static_cast<double>(d * static_cast<float>(qb & 0x0Fu) + m) * xb[j];
        acc += static_cast<double>(d * static_cast<float>(qb >> 4) + m) * xb[j + 16u];
      }
    }
    y[r] = static_cast<float>(acc);
  }
}

void q5_0_gemv_ref_f32(const BlockQ5_0* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept {
  const uint32_t bpr = cols / kQk32;
  for (uint32_t r = 0; r < rows; ++r) {
    const BlockQ5_0* rp = w + static_cast<size_t>(r) * bpr;
    double acc = 0.0;
    for (uint32_t b = 0; b < bpr; ++b) {
      const float d = fp16_to_f32_host(rp[b].d);
      const uint32_t qh = load_u32_le(rp[b].qh);
      const float* xb = x + static_cast<size_t>(b) * kQk32;
      for (uint32_t j = 0; j < 16u; ++j) {
        const uint8_t qb = rp[b].qs[j];
        const int q0 = static_cast<int>((qb & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16;
        const int q1 = static_cast<int>((qb >> 4) | (((qh >> (j + 16u)) & 1u) << 4)) - 16;
        acc += static_cast<double>(d * static_cast<float>(q0)) * xb[j];
        acc += static_cast<double>(d * static_cast<float>(q1)) * xb[j + 16u];
      }
    }
    y[r] = static_cast<float>(acc);
  }
}

void q5_1_gemv_ref_f32(const BlockQ5_1* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept {
  const uint32_t bpr = cols / kQk32;
  for (uint32_t r = 0; r < rows; ++r) {
    const BlockQ5_1* rp = w + static_cast<size_t>(r) * bpr;
    double acc = 0.0;
    for (uint32_t b = 0; b < bpr; ++b) {
      const float d = fp16_to_f32_host(rp[b].d);
      const float m = fp16_to_f32_host(rp[b].m);
      const uint32_t qh = load_u32_le(rp[b].qh);
      const float* xb = x + static_cast<size_t>(b) * kQk32;
      for (uint32_t j = 0; j < 16u; ++j) {
        const uint8_t qb = rp[b].qs[j];
        const uint32_t q0 = (qb & 0x0Fu) | (((qh >> j) & 1u) << 4);
        const uint32_t q1 = (qb >> 4) | (((qh >> (j + 16u)) & 1u) << 4);
        acc += static_cast<double>(d * static_cast<float>(q0) + m) * xb[j];
        acc += static_cast<double>(d * static_cast<float>(q1) + m) * xb[j + 16u];
      }
    }
    y[r] = static_cast<float>(acc);
  }
}

void q8_1_gemv_ref_f32(const BlockQ8_1* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept {
  const uint32_t bpr = cols / kQk32;
  for (uint32_t r = 0; r < rows; ++r) {
    const BlockQ8_1* rp = w + static_cast<size_t>(r) * bpr;
    double acc = 0.0;
    for (uint32_t b = 0; b < bpr; ++b) {
      const float d = fp16_to_f32_host(rp[b].d);
      const float* xb = x + static_cast<size_t>(b) * kQk32;
      for (uint32_t i = 0; i < kQk32; ++i) {
        acc += static_cast<double>(d * static_cast<float>(rp[b].qs[i])) * xb[i];
      }
    }
    y[r] = static_cast<float>(acc);
  }
}

} // namespace

bool quant_type_supported(uint32_t ggml_type) noexcept {
  switch (ggml_type) {
    case 0u:  // F32
    case 1u:  // F16
    case 2u:  // Q4_0
    case 3u:  // Q4_1
    case 6u:  // Q5_0
    case 7u:  // Q5_1
    case 8u:  // Q8_0
    case 9u:  // Q8_1
    case 10u: // Q2_K
    case 11u: // Q3_K
    case 12u: // Q4_K
    case 13u: // Q5_K
    case 14u: // Q6_K
    case 16u: // IQ2_XXS
    case 21u: // IQ3_S
    case 23u: // IQ4_XS
    case 30u: // BF16
      return true;
    default:
      return false;
  }
}

uint64_t quant_row_bytes(uint32_t ggml_type, uint32_t cols) noexcept {
  if (cols == 0u) return 0ULL;
  switch (ggml_type) {
    case 0u: return static_cast<uint64_t>(cols) * 4ULL;
    case 1u:
    case 30u: return static_cast<uint64_t>(cols) * 2ULL;
    case 2u: return (cols % 32u == 0u) ? static_cast<uint64_t>(cols / 32u) * sizeof(BlockQ4_0) : 0ULL;
    case 3u: return (cols % 32u == 0u) ? static_cast<uint64_t>(cols / 32u) * sizeof(BlockQ4_1) : 0ULL;
    case 6u: return (cols % 32u == 0u) ? static_cast<uint64_t>(cols / 32u) * sizeof(BlockQ5_0) : 0ULL;
    case 7u: return (cols % 32u == 0u) ? static_cast<uint64_t>(cols / 32u) * sizeof(BlockQ5_1) : 0ULL;
    case 8u: return (cols % 32u == 0u) ? static_cast<uint64_t>(cols / 32u) * sizeof(BlockQ8_0) : 0ULL;
    case 9u: return (cols % 32u == 0u) ? static_cast<uint64_t>(cols / 32u) * sizeof(BlockQ8_1) : 0ULL;
    case 10u: return (cols % 256u == 0u) ? static_cast<uint64_t>(cols / 256u) * sizeof(BlockQ2K) : 0ULL;
    case 11u: return (cols % 256u == 0u) ? static_cast<uint64_t>(cols / 256u) * sizeof(BlockQ3K) : 0ULL;
    case 12u: return (cols % 256u == 0u) ? static_cast<uint64_t>(cols / 256u) * sizeof(BlockQ4K) : 0ULL;
    case 13u: return (cols % 256u == 0u) ? static_cast<uint64_t>(cols / 256u) * sizeof(BlockQ5K) : 0ULL;
    case 14u: return (cols % 256u == 0u) ? static_cast<uint64_t>(cols / 256u) * sizeof(BlockQ6K) : 0ULL;
    case 16u: return (cols % 256u == 0u) ? static_cast<uint64_t>(cols / 256u) * sizeof(BlockIQ2XXS) : 0ULL;
    case 21u: return (cols % 256u == 0u) ? static_cast<uint64_t>(cols / 256u) * sizeof(BlockIQ3S) : 0ULL;
    case 23u: return (cols % 256u == 0u) ? static_cast<uint64_t>(cols / 256u) * sizeof(BlockIQ4XS) : 0ULL;
    default: return 0ULL;
  }
}

int quant_gemv_ref_f32(uint32_t ggml_type,
                       const void* w,
                       const float* x,
                       float* y,
                       uint32_t rows,
                       uint32_t cols) noexcept {
  if (!w || !x || !y || rows == 0u || quant_row_bytes(ggml_type, cols) == 0ULL) return -1;
  switch (ggml_type) {
    case 0u: {
      const float* wf = static_cast<const float*>(w);
      for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        const float* wr = wf + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) acc += static_cast<double>(wr[c]) * x[c];
        y[r] = static_cast<float>(acc);
      }
      return 0;
    }
    case 1u: {
      const uint16_t* wh = static_cast<const uint16_t*>(w);
      for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        const uint16_t* wr = wh + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) acc += static_cast<double>(fp16_to_f32_host(wr[c])) * x[c];
        y[r] = static_cast<float>(acc);
      }
      return 0;
    }
    case 30u: {
      const uint16_t* wb = static_cast<const uint16_t*>(w);
      for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        const uint16_t* wr = wb + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) acc += static_cast<double>(bf16_to_f32_host(wr[c])) * x[c];
        y[r] = static_cast<float>(acc);
      }
      return 0;
    }
    case 2u: q4_0_gemv_ref_f32(static_cast<const BlockQ4_0*>(w), x, y, rows, cols); return 0;
    case 3u: q4_1_gemv_ref_f32(static_cast<const BlockQ4_1*>(w), x, y, rows, cols); return 0;
    case 6u: q5_0_gemv_ref_f32(static_cast<const BlockQ5_0*>(w), x, y, rows, cols); return 0;
    case 7u: q5_1_gemv_ref_f32(static_cast<const BlockQ5_1*>(w), x, y, rows, cols); return 0;
    case 8u: q8_0_gemv_ref_f32(static_cast<const BlockQ8_0*>(w), x, y, rows, cols); return 0;
    case 9u: q8_1_gemv_ref_f32(static_cast<const BlockQ8_1*>(w), x, y, rows, cols); return 0;
    case 10u: h3_q2k_gemm_ref_f32(static_cast<const BlockQ2K*>(w), x, y, 1u, rows, cols); return 0;
    case 11u: q3k_gemv_ref_f32(static_cast<const BlockQ3K*>(w), x, y, rows, cols); return 0;
    case 12u: q4k_gemv_ref_f32(static_cast<const BlockQ4K*>(w), x, y, rows, cols); return 0;
    case 13u: q5k_gemv_ref_f32(static_cast<const BlockQ5K*>(w), x, y, rows, cols); return 0;
    case 14u: q6k_gemv_ref_f32(static_cast<const BlockQ6K*>(w), x, y, rows, cols); return 0;
    case 16u: h3_iq2xxs_gemm_ref_f32(static_cast<const BlockIQ2XXS*>(w), x, y, 1u, rows, cols); return 0;
    case 21u: iq3_s_gemv_ref_f32(static_cast<const BlockIQ3S*>(w), x, y, rows, cols); return 0;
    case 23u: iq4xs_gemv_ref_f32(static_cast<const BlockIQ4XS*>(w), x, y, rows, cols); return 0;
    default: return -2;
  }
}

int launch_quant_gemv_f32(uint32_t ggml_type,
                          const void* d_w,
                          const float* d_x,
                          float* d_y,
                          uint32_t rows,
                          uint32_t cols,
                          void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0u || quant_row_bytes(ggml_type, cols) == 0ULL) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = 1u + (rows - 1u) / 4u;
  auto st = static_cast<cudaStream_t>(stream);
  const uintptr_t w_addr = reinterpret_cast<uintptr_t>(d_w);
  const bool x_a16 = ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u);
  switch (ggml_type) {
    case 0u:
      f32_gemv_kernel<<<grid, 128, 0, st>>>(static_cast<const float*>(d_w), d_x, d_y, rows, cols);
      return static_cast<int>(cudaGetLastError());
    case 1u:
      f16_gemv_kernel<<<grid, 128, 0, st>>>(static_cast<const uint16_t*>(d_w), d_x, d_y, rows, cols);
      return static_cast<int>(cudaGetLastError());
    case 30u:
      bf16_gemv_kernel<<<grid, 128, 0, st>>>(static_cast<const uint16_t*>(d_w), d_x, d_y, rows, cols);
      return static_cast<int>(cudaGetLastError());
    case 2u:
      return launch_q4_0_gemv_coalesced_f32(static_cast<const BlockQ4_0*>(d_w), d_x, d_y, rows, cols, stream);
    case 3u:
      if (((w_addr & 3u) == 0u) && x_a16) {
        q4_1_gemv_f32_kernel<true, true><<<grid, 128, 0, st>>>(static_cast<const BlockQ4_1*>(d_w), d_x, d_y, rows, cols / kQk32);
      } else {
        q4_1_gemv_f32_kernel<false, false><<<grid, 128, 0, st>>>(static_cast<const BlockQ4_1*>(d_w), d_x, d_y, rows, cols / kQk32);
      }
      return static_cast<int>(cudaGetLastError());
    case 6u:
      if (((w_addr & 1u) == 0u) && x_a16) {
        q5_0_gemv_f32_kernel<true, true><<<grid, 128, 0, st>>>(static_cast<const BlockQ5_0*>(d_w), d_x, d_y, rows, cols / kQk32);
      } else {
        q5_0_gemv_f32_kernel<false, false><<<grid, 128, 0, st>>>(static_cast<const BlockQ5_0*>(d_w), d_x, d_y, rows, cols / kQk32);
      }
      return static_cast<int>(cudaGetLastError());
    case 7u:
      if (((w_addr & 3u) == 0u) && x_a16) {
        q5_1_gemv_f32_kernel<true, true><<<grid, 128, 0, st>>>(static_cast<const BlockQ5_1*>(d_w), d_x, d_y, rows, cols / kQk32);
      } else {
        q5_1_gemv_f32_kernel<false, false><<<grid, 128, 0, st>>>(static_cast<const BlockQ5_1*>(d_w), d_x, d_y, rows, cols / kQk32);
      }
      return static_cast<int>(cudaGetLastError());
    case 8u:
      return launch_q8_0_gemv_f32(static_cast<const BlockQ8_0*>(d_w), d_x, d_y, rows, cols, stream);
    case 9u:
      if (((w_addr & 3u) == 0u) && x_a16) {
        q8_1_gemv_f32_kernel<true, true><<<grid, 128, 0, st>>>(static_cast<const BlockQ8_1*>(d_w), d_x, d_y, rows, cols / kQk32);
      } else {
        q8_1_gemv_f32_kernel<false, false><<<grid, 128, 0, st>>>(static_cast<const BlockQ8_1*>(d_w), d_x, d_y, rows, cols / kQk32);
      }
      return static_cast<int>(cudaGetLastError());
    case 10u:
      return launch_h3_q2k_gemm_f32(static_cast<const BlockQ2K*>(d_w), d_x, d_y, 1u, rows, cols, stream);
    case 11u:
      return launch_q3k_gemv_f32(static_cast<const BlockQ3K*>(d_w), d_x, d_y, rows, cols, stream);
    case 12u:
      return launch_q4k_gemv_f32(static_cast<const BlockQ4K*>(d_w), d_x, d_y, rows, cols, stream);
    case 13u:
      return launch_q5k_gemv_f32(static_cast<const BlockQ5K*>(d_w), d_x, d_y, rows, cols, stream);
    case 14u:
      return launch_q6k_gemv_f32(static_cast<const BlockQ6K*>(d_w), d_x, d_y, rows, cols, stream);
    case 16u:
      return launch_h3_iq2xxs_gemm_f32(static_cast<const BlockIQ2XXS*>(d_w), d_x, d_y, 1u, rows, cols, stream);
    case 21u:
      if (((w_addr & 1u) == 0u) && x_a16) {
        iq3_s_gemv_f32_kernel<true, true><<<grid, 128, 0, st>>>(static_cast<const BlockIQ3S*>(d_w), d_x, d_y, rows, cols / 256u);
      } else {
        iq3_s_gemv_f32_kernel<false, false><<<grid, 128, 0, st>>>(static_cast<const BlockIQ3S*>(d_w), d_x, d_y, rows, cols / 256u);
      }
      return static_cast<int>(cudaGetLastError());
    case 23u:
      return launch_iq4xs_gemv_f32(static_cast<const BlockIQ4XS*>(d_w), d_x, d_y, rows, cols, stream);
    default:
      return static_cast<int>(cudaErrorInvalidValue);
  }
}

} // namespace felsic::kernels
