// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include "sm86_primitives.cuh"

#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace felsic::kernels::kq {

// Host-side FP16 / BF16 bit conversions (delegating to shared sm86 primitives).
inline float fp16_bits_to_f32_host(uint16_t h) noexcept {
  return sm86::fp16_bits_to_f32(h);
}

inline float bf16_bits_to_f32_host(uint16_t b) noexcept {
  return sm86::bf16_bits_to_f32(b);
}

FELSIC_HD uint32_t load_u32_le(const uint8_t b[4]) noexcept {
  return static_cast<uint32_t>(b[0]) |
         (static_cast<uint32_t>(b[1]) << 8) |
         (static_cast<uint32_t>(b[2]) << 16) |
         (static_cast<uint32_t>(b[3]) << 24);
}

#ifdef __CUDACC__

__device__ __forceinline__ float fp16_bits_to_f32_dev(uint16_t h) {
  return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float bf16_bits_to_f32_dev(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
  return sm86::warp_sum(v);
}

// Alignment-parameterized read-only cache loaders (zero runtime branch on aligned cudaMalloc pointers).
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
    return static_cast<uint16_t>(static_cast<uint32_t>(__ldg(b)) |
                                 (static_cast<uint32_t>(__ldg(b + 1)) << 8));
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

template <bool ALIGNED>
__device__ __forceinline__ uint2 load_u2_a8(const void* p) {
  if constexpr (ALIGNED) {
    return __ldg(static_cast<const uint2*>(p));
  } else {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    return make_uint2(load_u32_a2<false>(b), load_u32_a2<false>(b + 4));
  }
}

// 3-tier alignment loader for 16-byte words:
//   W_MODE == 2: 16B-aligned single LDG.E.128
//   W_MODE == 1: 4B-aligned 4x LDG.E.32
//   W_MODE == 0: byte-safe unaligned fallback
template <int W_MODE>
__device__ __forceinline__ uint4 load_u4_mode(const void* p) {
  if constexpr (W_MODE == 2) {
    return __ldg(static_cast<const uint4*>(p));
  } else if constexpr (W_MODE == 1) {
    const uint32_t* w = static_cast<const uint32_t*>(p);
    return make_uint4(__ldg(w), __ldg(w + 1), __ldg(w + 2), __ldg(w + 3));
  } else {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    return make_uint4(load_u32_a2<false>(b),
                      load_u32_a2<false>(b + 4),
                      load_u32_a2<false>(b + 8),
                      load_u32_a2<false>(b + 12));
  }
}

// Aligned 32-bit word pair with +2B offset via hardware funnel shift (reads 8 bytes: p[0] and p[1]).
__device__ __forceinline__ uint32_t load_u32_off2_a4(const uint32_t* p) {
  return __funnelshift_r(__ldg(p), __ldg(p + 1), 16u);
}

// Bit-exact full-rate FP32 conversion for uint8 [0..255] and int8 [-128..127] (zero quarter-rate I2F on sm_86).
__device__ __forceinline__ float u8_to_f32_fast(uint32_t u) {
  return __fsub_rn(__uint_as_float(0x4B000000u | (u & 0xFFu)), 8388608.0f);
}

__device__ __forceinline__ float i8_to_f32_fast(uint32_t b) {
  return __fsub_rn(__uint_as_float(0x4B000000u | ((b & 0xFFu) ^ 0x80u)), 8388736.0f);
}

// Hardware PRMT (__byte_perm) packed byte-to-FP32 dot products (exact 24-bit mantissa, zero shift/mask chains).
template <int BIAS>
__device__ __forceinline__ float dot_u8x4_bias_f4(uint32_t q4, float4 xv) {
  static_assert(BIAS >= -8388608 && BIAS <= 8388608, "BIAS must stay exact in 24-bit FP32 mantissa");
  constexpr float kSub = 8388608.0f + static_cast<float>(BIAS);
  const float f0 = __fsub_rn(__uint_as_float(__byte_perm(q4, 0x4B000000u, 0x7650u)), kSub);
  const float f1 = __fsub_rn(__uint_as_float(__byte_perm(q4, 0x4B000000u, 0x7651u)), kSub);
  const float f2 = __fsub_rn(__uint_as_float(__byte_perm(q4, 0x4B000000u, 0x7652u)), kSub);
  const float f3 = __fsub_rn(__uint_as_float(__byte_perm(q4, 0x4B000000u, 0x7653u)), kSub);
  return fmaf(f0, xv.x, fmaf(f1, xv.y, fmaf(f2, xv.z, f3 * xv.w)));
}

__device__ __forceinline__ float dot_u8x4_f4(uint32_t q4, float4 xv) {
  return dot_u8x4_bias_f4<0>(q4, xv);
}

__device__ __forceinline__ float dot_i8x4_f4(uint32_t q4, float4 xv) {
  return dot_u8x4_bias_f4<128>(q4 ^ 0x80808080u, xv);
}

// 4-way alignment dispatch macro (avoids penalizing aligned weights when only x is unaligned, or vice versa).
#define FELSIC_KQ_DISPATCH_2X2(KERNEL, W_OK, X_OK, GRID, BLOCK, ST, ...) \
  do {                                                                   \
    const bool felsic_kq_w_ok_ = static_cast<bool>(W_OK);                \
    const bool felsic_kq_x_ok_ = static_cast<bool>(X_OK);                \
    if (felsic_kq_w_ok_) {                                               \
      if (felsic_kq_x_ok_) {                                             \
        KERNEL<true, true><<<(GRID), (BLOCK), 0, (ST)>>>(__VA_ARGS__);   \
      } else {                                                           \
        KERNEL<true, false><<<(GRID), (BLOCK), 0, (ST)>>>(__VA_ARGS__);  \
      }                                                                  \
    } else {                                                             \
      if (felsic_kq_x_ok_) {                                             \
        KERNEL<false, true><<<(GRID), (BLOCK), 0, (ST)>>>(__VA_ARGS__);  \
      } else {                                                           \
        KERNEL<false, false><<<(GRID), (BLOCK), 0, (ST)>>>(__VA_ARGS__); \
      }                                                                  \
    }                                                                    \
  } while (0)

// 6-way (W_MODE in {2, 1, 0} x X_A16 in {true, false}) dispatch macro.
#define FELSIC_KQ_DISPATCH_3X2(KERNEL, W_MODE, X_OK, GRID, BLOCK, ST, ...) \
  do {                                                                     \
    const int felsic_kq_wm_ = static_cast<int>(W_MODE);                    \
    const bool felsic_kq_x_ok_ = static_cast<bool>(X_OK);                  \
    if (felsic_kq_wm_ == 2) {                                              \
      if (felsic_kq_x_ok_) {                                               \
        KERNEL<2, true><<<(GRID), (BLOCK), 0, (ST)>>>(__VA_ARGS__);        \
      } else {                                                             \
        KERNEL<2, false><<<(GRID), (BLOCK), 0, (ST)>>>(__VA_ARGS__);       \
      }                                                                    \
    } else if (felsic_kq_wm_ == 1) {                                       \
      if (felsic_kq_x_ok_) {                                               \
        KERNEL<1, true><<<(GRID), (BLOCK), 0, (ST)>>>(__VA_ARGS__);        \
      } else {                                                             \
        KERNEL<1, false><<<(GRID), (BLOCK), 0, (ST)>>>(__VA_ARGS__);       \
      }                                                                    \
    } else {                                                               \
      if (felsic_kq_x_ok_) {                                               \
        KERNEL<0, true><<<(GRID), (BLOCK), 0, (ST)>>>(__VA_ARGS__);        \
      } else {                                                             \
        KERNEL<0, false><<<(GRID), (BLOCK), 0, (ST)>>>(__VA_ARGS__);       \
      }                                                                    \
    }                                                                      \
  } while (0)
#endif

} // namespace felsic::kernels::kq
