// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_kquant.hpp"

#include <cmath>
#include <cstring>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

inline float fp16_bits_to_f32_host(uint16_t h) noexcept {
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

__device__ __forceinline__ float fp16_bits_to_f32_dev(uint16_t h) {
  __half_raw raw;
  raw.x = h;
  return __half2float(__half(raw));
}

__device__ __forceinline__ float2 u32_to_half2_f2(uint32_t bits) {
  __half2 h2;
  std::memcpy(&h2, &bits, sizeof(h2));
  return __half22float2(h2);
}

__device__ __forceinline__ uint32_t pack_q6_s8x4(uint32_t u) {
  return (u & 0x1F1F1F1Fu) | (((~u) & 0x20202020u) * 7u);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

// Safe alignment-parameterized loaders (zero runtime branch on aligned cudaMalloc pointers!).
template <bool ALIGNED>
__device__ __forceinline__ float4 load_f4(const float* p) {
  if constexpr (ALIGNED) {
    return __ldg(reinterpret_cast<const float4*>(p));
  } else {
    return make_float4(__ldg(p), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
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
__device__ __forceinline__ uint16_t load_u16_safe(const void* p) {
  if constexpr (ALIGNED) {
    return __ldg(static_cast<const uint16_t*>(p));
  } else {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    return static_cast<uint16_t>(static_cast<uint32_t>(__ldg(b)) | (static_cast<uint32_t>(__ldg(b + 1)) << 8));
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

// Bit-exact full-rate FP32 conversion for uint8 [0..255] and int8 [-128..127] (avoids quarter-rate I2F on sm_86!).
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

// Zero-memory pure-register IQ4_NL 8-nibble codebook decoder via hardware __byte_perm (0 constant-cache stalls!).
// Exact GGML IQ4_NL codebook: {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113}.
__device__ __forceinline__ uint32_t iq4nl_unpack4_reg(uint32_t nibs4) {
  constexpr uint32_t kLut0 = 0xBFAD9881u;  // -127, -104, -83, -65
  constexpr uint32_t kLut1 = 0xF6EADDCFu;  // -49,  -35,  -22, -10
  constexpr uint32_t kLut2 = 0x26190D01u;  //  1,    13,   25,  38
  constexpr uint32_t kLut3 = 0x71594535u;  //  53,   69,   89,  113
  const uint32_t s = (nibs4 | (nibs4 >> 4)) & 0x00FF00FFu;
  const uint32_t sel = (s | (s >> 8)) & 0x7777u;
  const uint32_t lo_v = __byte_perm(kLut0, kLut1, sel);
  const uint32_t hi_v = __byte_perm(kLut2, kLut3, sel);
  const uint32_t mask = ((nibs4 & 0x08080808u) >> 3) * 0xFFu;
  return (lo_v & ~mask) | (hi_v & mask);
}

__device__ __forceinline__ void iq4nl_unpack8_reg(uint32_t packed_4bytes, uint32_t& lo_s8x4, uint32_t& hi_s8x4) {
  lo_s8x4 = iq4nl_unpack4_reg(packed_4bytes & 0x0F0F0F0Fu);
  hi_s8x4 = iq4nl_unpack4_reg((packed_4bytes >> 4) & 0x0F0F0F0Fu);
}

// Exact GGML Q3_K 6-bit scale unpacking (16 signed scales with -32 bias).
__host__ __device__ __forceinline__ int8_t unpack_q3k_scale(const uint8_t scales[12], int idx) {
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

__device__ __forceinline__ float unpack_q3k_scale_words(uint32_t sw0, uint32_t sw1, uint32_t sw2, int idx) {
  const int k = idx & 7;
  const uint32_t w = (k < 4) ? sw0 : sw1;
  const uint32_t byte_v = (w >> (8 * (k & 3))) & 0xFFu;
  const uint32_t lo4 = (idx < 8) ? (byte_v & 0x0Fu) : (byte_v >> 4);
  const uint32_t hi_byte = (sw2 >> (8 * (k & 3))) & 0xFFu;
  const int hi_sh = (idx < 8 ? 0 : 4) + 2 * (k >> 2);
  const uint32_t hi2 = (hi_byte >> hi_sh) & 0x03u;
  const uint32_t u6 = lo4 | (hi2 << 4);
  return __fsub_rn(__uint_as_float(0x4B000000u | u6), 8388640.0f);  // exact float(int(u6) - 32)!
}

// Exact GGML Q4_K / Q5_K 6-bit scale & min unpacking (8 pairs).
__host__ __device__ __forceinline__ void unpack_q4k_scale_min(const uint8_t scales[12], int j,
                                                              uint8_t& sc, uint8_t& m) {
  if (j < 4) {
    sc = scales[j] & 63u;
    m = scales[j + 4] & 63u;
  } else {
    sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
    m = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
  }
}

__device__ __forceinline__ void unpack_q4k_pair_words(uint32_t sw0, uint32_t sw1, uint32_t sw2, int grp,
                                                      float& sc0, float& m0, float& sc1, float& m1) {
  uint32_t u_sc0, u_m0, u_sc1, u_m1;
  if (grp < 2) {
    const int sh0 = grp * 16;
    u_sc0 = (sw0 >> sh0) & 63u;
    u_sc1 = (sw0 >> (sh0 + 8)) & 63u;
    u_m0 = (sw1 >> sh0) & 63u;
    u_m1 = (sw1 >> (sh0 + 8)) & 63u;
  } else {
    const int sh0 = (grp - 2) * 16;
    const uint32_t b0 = (sw2 >> sh0) & 0xFFu;
    const uint32_t b1 = (sw2 >> (sh0 + 8)) & 0xFFu;
    u_sc0 = (b0 & 0x0Fu) | (((sw0 >> (sh0 + 6)) & 3u) << 4);
    u_m0 = (b0 >> 4) | (((sw1 >> (sh0 + 6)) & 3u) << 4);
    u_sc1 = (b1 & 0x0Fu) | (((sw0 >> (sh0 + 14)) & 3u) << 4);
    u_m1 = (b1 >> 4) | (((sw1 >> (sh0 + 14)) & 3u) << 4);
  }
  sc0 = u8_to_f32_fast(u_sc0);
  m0 = u8_to_f32_fast(u_m0);
  sc1 = u8_to_f32_fast(u_sc1);
  m1 = u8_to_f32_fast(u_m1);
}

// ---------------------------------------------------------------------------
// Ampere-Vectorized Multi-Block Warp-per-Row GEMV Kernels (0B SMEM, 0B spills)
// ---------------------------------------------------------------------------

// 1. Q3_K (110B/256): 8 lanes/superblock (4 superblocks/warp step), 32-bit word loads + float4 x
template <bool W_A2, bool X_A16>
__global__ void __launch_bounds__(128) q3k_gemv_f32_kernel(const BlockQ3K* __restrict__ w,
                                                           const float* __restrict__ x,
                                                           float* __restrict__ y,
                                                           uint32_t rows,
                                                           uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  if (row >= rows) return;

  const uint32_t sb_lane = lane >> 3;      // 0..3 (4 superblocks per warp step)
  const uint32_t l8 = lane & 7u;           // 0..7
  const uint32_t off = l8 * 4u;            // 0, 4, ..., 28 (4-float aligned!)
  const int is_hi = static_cast<int>(l8 >> 2);
  const BlockQ3K* row_ptr = w + static_cast<size_t>(row) * blocks_per_row;

  float acc = 0.0f;
  #pragma unroll 2
  for (uint32_t b = sb_lane; b < blocks_per_row; b += 4u) {
    const BlockQ3K* blk = row_ptr + b;
    const float d = fp16_bits_to_f32_dev(load_u16_safe<W_A2>(&blk->d));
    const uint32_t hm = load_u32_a2<W_A2>(blk->hmask + off);
    const uint32_t qs0 = load_u32_a2<W_A2>(blk->qs + off);
    const uint32_t qs1 = load_u32_a2<W_A2>(blk->qs + 32u + off);
    const uint32_t sw0 = load_u32_a2<W_A2>(blk->scales);
    const uint32_t sw1 = load_u32_a2<W_A2>(blk->scales + 4);
    const uint32_t sw2 = load_u32_a2<W_A2>(blk->scales + 8);
    const float* xb = x + static_cast<size_t>(b) * kQkK + off;

    float block_acc = 0.0f;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
      const uint32_t qw = (n == 0) ? qs0 : qs1;
      const float* xn = xb + n * 128;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t lo2 = (qw >> (2 * j)) & 0x03030303u;
        const uint32_t hb = (hm >> (n * 4 + j)) & 0x01010101u;
        const uint32_t q_s8 = lo2 | (((~hb) & 0x01010101u) * 0xFCu);
        const float sc = unpack_q3k_scale_words(sw0, sw1, sw2, n * 8 + 2 * j + is_hi);
        block_acc = fmaf(sc, dot_i8x4_f4(q_s8, load_f4<X_A16>(xn + j * 32)), block_acc);
      }
    }
    acc = fmaf(d, block_acc, acc);
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// 2. Q4_K (144B/256): 8 lanes/superblock (4 superblocks/warp step), contiguous off = l8*4 -> 100% coalesced L1 x & qs!
template <bool W_A16, bool X_A16>
__global__ void __launch_bounds__(128) q4k_gemv_f32_kernel(const BlockQ4K* __restrict__ w,
                                                           const float* __restrict__ x,
                                                           float* __restrict__ y,
                                                           uint32_t rows,
                                                           uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  if (row >= rows) return;

  const uint32_t sb_lane = lane >> 3;        // 0..3 (4 superblocks = 576B/warp step!)
  const uint32_t l8 = lane & 7u;             // 0..7
  const uint32_t off = l8 * 4u;              // 0, 4, ..., 28 -> 8 contiguous float4 = 1 L1 cache line!
  const BlockQ4K* row_ptr = w + static_cast<size_t>(row) * blocks_per_row;

  float acc = 0.0f;
  for (uint32_t b = sb_lane; b < blocks_per_row; b += 4u) {
    const BlockQ4K* blk = row_ptr + b;
    const float2 dm = u32_to_half2_f2(load_u32_a4<W_A16>(blk));
    const uint32_t sw0 = load_u32_a4<W_A16>(blk->scales);
    const uint32_t sw1 = load_u32_a4<W_A16>(blk->scales + 4);
    const uint32_t sw2 = load_u32_a4<W_A16>(blk->scales + 8);
    const float* xb = x + static_cast<size_t>(b) * kQkK + off;

    float d_acc = 0.0f;
    float m_acc = 0.0f;
    #pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
      float sc0, m0, sc1, m1;
      unpack_q4k_pair_words(sw0, sw1, sw2, grp, sc0, m0, sc1, m1);
      const uint32_t qw = load_u32_a4<W_A16>(blk->qs + static_cast<uint32_t>(grp) * 32u + off);
      const float4 xlo = load_f4<X_A16>(xb + static_cast<uint32_t>(grp) * 64u);
      const float4 xhi = load_f4<X_A16>(xb + static_cast<uint32_t>(grp) * 64u + 32u);
      const float sum_lo = (xlo.x + xlo.y) + (xlo.z + xlo.w);
      const float sum_hi = (xhi.x + xhi.y) + (xhi.z + xhi.w);
      d_acc = fmaf(sc0, dot_u8x4_f4(qw & 0x0F0F0F0Fu, xlo),
                   fmaf(sc1, dot_u8x4_f4((qw >> 4) & 0x0F0F0F0Fu, xhi), d_acc));
      m_acc = fmaf(m0, sum_lo, fmaf(m1, sum_hi, m_acc));
    }
    acc = fmaf(dm.x, d_acc, fmaf(-dm.y, m_acc, acc));
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// 3. Q6_K (210B/256): 8 lanes/superblock (4 superblocks/warp step = 840B/step!), 32-bit loads + float4 x
template <bool W_A2, bool X_A16>
__global__ void __launch_bounds__(128) q6k_gemv_f32_kernel(const BlockQ6K* __restrict__ w,
                                                           const float* __restrict__ x,
                                                           float* __restrict__ y,
                                                           uint32_t rows,
                                                           uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  if (row >= rows) return;

  const uint32_t sb_lane = lane >> 3;        // 0..3
  const uint32_t l8 = lane & 7u;
  const uint32_t off = l8 * 4u;              // 0, 4, ..., 28
  const uint32_t is = l8 >> 2;               // 0 or 1
  const BlockQ6K* row_ptr = w + static_cast<size_t>(row) * blocks_per_row;

  float acc = 0.0f;
  #pragma unroll 2
  for (uint32_t b = sb_lane; b < blocks_per_row; b += 4u) {
    const BlockQ6K* blk = row_ptr + b;
    const float d = fp16_bits_to_f32_dev(load_u16_safe<W_A2>(&blk->d));
    const float* xb = x + static_cast<size_t>(b) * kQkK + off;

    float block_acc = 0.0f;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
      const uint32_t ql0 = load_u32_a2<W_A2>(blk->ql + n * 64 + off);
      const uint32_t ql1 = load_u32_a2<W_A2>(blk->ql + n * 64 + 32 + off);
      const uint32_t qh = load_u32_a2<W_A2>(blk->qh + n * 32 + off);
      const uint32_t sc_w0 = load_u32_a2<W_A2>(blk->scales + n * 8);
      const uint32_t sc_w1 = load_u32_a2<W_A2>(blk->scales + n * 8 + 4);
      const int sh_is = static_cast<int>(is) * 8;
      const float s0 = i8_to_f32_fast(sc_w0 >> sh_is);
      const float s2 = i8_to_f32_fast(sc_w0 >> (16 + sh_is));
      const float s4 = i8_to_f32_fast(sc_w1 >> sh_is);
      const float s6 = i8_to_f32_fast(sc_w1 >> (16 + sh_is));

      const uint32_t q1 = pack_q6_s8x4((ql0 & 0x0F0F0F0Fu) | (((qh >> 0) & 0x03030303u) << 4));
      const uint32_t q2 = pack_q6_s8x4((ql1 & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
      const uint32_t q3 = pack_q6_s8x4(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
      const uint32_t q4 = pack_q6_s8x4(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));

      const float* xn = xb + n * 128;
      block_acc = fmaf(s0, dot_i8x4_f4(q1, load_f4<X_A16>(xn + 0)), block_acc);
      block_acc = fmaf(s2, dot_i8x4_f4(q2, load_f4<X_A16>(xn + 32)), block_acc);
      block_acc = fmaf(s4, dot_i8x4_f4(q3, load_f4<X_A16>(xn + 64)), block_acc);
      block_acc = fmaf(s6, dot_i8x4_f4(q4, load_f4<X_A16>(xn + 96)), block_acc);
    }
    acc = fmaf(d, block_acc, acc);
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// 4. Q8_0 (34B/32): 4 lanes/block (8 blocks/warp step = 272B/step!), 2x 32-bit loads + 2x float4 x!
template <bool W_A2, bool X_A16>
__global__ void __launch_bounds__(128) q8_0_gemv_f32_kernel(const BlockQ8_0* __restrict__ w,
                                                            const float* __restrict__ x,
                                                            float* __restrict__ y,
                                                            uint32_t rows,
                                                            uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  if (row >= rows) return;

  const uint32_t b_lane = lane >> 2;        // 0..7 (8 blocks/warp step)
  const uint32_t sub = (lane & 3u) * 8u;    // 0, 8, 16, 24
  const BlockQ8_0* row_ptr = w + static_cast<size_t>(row) * blocks_per_row;

  float acc = 0.0f;
  #pragma unroll 2
  for (uint32_t b = b_lane; b < blocks_per_row; b += 8u) {
    const BlockQ8_0* blk = row_ptr + b;
    const float d = fp16_bits_to_f32_dev(load_u16_safe<W_A2>(&blk->d));
    const uint32_t q0 = load_u32_a2<W_A2>(blk->qs + sub);
    const uint32_t q1 = load_u32_a2<W_A2>(blk->qs + sub + 4u);
    const float* xb = x + static_cast<size_t>(b) * kQk80 + sub;
    const float dot = dot_i8x4_f4(q0, load_f4<X_A16>(xb)) + dot_i8x4_f4(q1, load_f4<X_A16>(xb + 4u));
    acc = fmaf(d, dot, acc);
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// 5. Q5_K (176B/256): 8 lanes/superblock (4 superblocks/warp step), contiguous off = l8*4 -> 100% coalesced L1 x, qh & qs!
template <bool W_A16, bool X_A16>
__global__ void __launch_bounds__(128) q5k_gemv_f32_kernel(const BlockQ5K* __restrict__ w,
                                                           const float* __restrict__ x,
                                                           float* __restrict__ y,
                                                           uint32_t rows,
                                                           uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  if (row >= rows) return;

  const uint32_t sb_lane = lane >> 3;        // 0..3
  const uint32_t l8 = lane & 7u;             // 0..7
  const uint32_t off = l8 * 4u;              // 0, 4, ..., 28 -> 100% contiguous 32B qs/qh & 128B L1 x!
  const BlockQ5K* row_ptr = w + static_cast<size_t>(row) * blocks_per_row;

  float acc = 0.0f;
  for (uint32_t b = sb_lane; b < blocks_per_row; b += 4u) {
    const BlockQ5K* blk = row_ptr + b;
    const float2 dm = u32_to_half2_f2(load_u32_a4<W_A16>(blk));
    const uint32_t sw0 = load_u32_a4<W_A16>(blk->scales);
    const uint32_t sw1 = load_u32_a4<W_A16>(blk->scales + 4);
    const uint32_t sw2 = load_u32_a4<W_A16>(blk->scales + 8);
    const uint32_t qh = load_u32_a4<W_A16>(blk->qh + off);
    const float* xb = x + static_cast<size_t>(b) * kQkK + off;

    float d_acc = 0.0f;
    float m_acc = 0.0f;
    #pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
      float sc0, m0, sc1, m1;
      unpack_q4k_pair_words(sw0, sw1, sw2, grp, sc0, m0, sc1, m1);
      const uint32_t qs = load_u32_a4<W_A16>(blk->qs + static_cast<uint32_t>(grp) * 32u + off);
      const uint32_t q_lo = (qs & 0x0F0F0F0Fu) | (((qh >> (2 * grp)) & 0x01010101u) << 4);
      const uint32_t q_hi = ((qs >> 4) & 0x0F0F0F0Fu) | (((qh >> (2 * grp + 1)) & 0x01010101u) << 4);
      const float4 xlo = load_f4<X_A16>(xb + static_cast<uint32_t>(grp) * 64u);
      const float4 xhi = load_f4<X_A16>(xb + static_cast<uint32_t>(grp) * 64u + 32u);
      const float sum_lo = (xlo.x + xlo.y) + (xlo.z + xlo.w);
      const float sum_hi = (xhi.x + xhi.y) + (xhi.z + xhi.w);
      d_acc = fmaf(sc0, dot_u8x4_f4(q_lo, xlo), fmaf(sc1, dot_u8x4_f4(q_hi, xhi), d_acc));
      m_acc = fmaf(m0, sum_lo, fmaf(m1, sum_hi, m_acc));
    }
    acc = fmaf(dm.x, d_acc, fmaf(-dm.y, m_acc, acc));
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// 6. IQ4_XS (136B/256): 16 lanes/superblock (2 superblocks/warp step), 4 contiguous lanes/sub-block!
//    16 lanes read 64 contiguous bytes of qs in 1 transaction + coalesced float4 x + pure-register __byte_perm codebook!
template <bool W_A8, bool X_A16>
__global__ void __launch_bounds__(128) iq4xs_gemv_f32_kernel(const BlockIQ4XS* __restrict__ w,
                                                             const float* __restrict__ x,
                                                             float* __restrict__ y,
                                                             uint32_t rows,
                                                             uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  if (row >= rows) return;

  const uint32_t sb_lane = lane >> 4;          // 0..1 (2 superblocks/warp step)
  const uint32_t l16 = lane & 15u;             // 0..15
  const uint32_t ib_half = l16 >> 2;           // 0..3 (covers sub-blocks ib_half and ib_half + 4)
  const uint32_t sub = (l16 & 3u) * 4u;        // 0, 4, 8, 12 -> 4 contiguous float4s per sub-block!
  const BlockIQ4XS* row_ptr = w + static_cast<size_t>(row) * blocks_per_row;

  float acc = 0.0f;
  for (uint32_t b = sb_lane; b < blocks_per_row; b += 2u) {
    const BlockIQ4XS* blk = row_ptr + b;
    const uint2 hdr = load_u2_a8<W_A8>(blk);
    const float d = fp16_bits_to_f32_dev(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    const uint32_t sh = hdr.x >> 16;
    const uint32_t sl = hdr.y;
    const float* xb = x + static_cast<size_t>(b) * kQkK + sub;

    float block_acc = 0.0f;
    #pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
      const uint32_t ib = h * 4u + ib_half;
      const uint32_t ls_lo = (sl >> (4u * ib)) & 0x0Fu;
      const uint32_t ls_hi = (sh >> (2u * ib)) & 0x03u;
      const float sc = __fsub_rn(__uint_as_float(0x4B000000u | (ls_lo | (ls_hi << 4))), 8388640.0f);
      const uint32_t qw = load_u32_a4<W_A8>(blk->qs + ib * 16u + sub);
      uint32_t qlo, qhi;
      iq4nl_unpack8_reg(qw, qlo, qhi);
      const float dot = dot_i8x4_f4(qlo, load_f4<X_A16>(xb + ib * 32u)) +
                        dot_i8x4_f4(qhi, load_f4<X_A16>(xb + ib * 32u + 16u));
      block_acc = fmaf(sc, dot, block_acc);
    }
    acc = fmaf(d, block_acc, acc);
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

static constexpr int8_t kIq4NlTableHost[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

} // namespace

// ---- CPU FP32 Golden Reference Oracles ----

void q3k_gemv_ref_f32(const BlockQ3K* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept {
  const uint32_t bpr = cols / kQkK;
  for (uint32_t r = 0; r < rows; ++r) {
    double acc = 0.0;
    const BlockQ3K* row_ptr = w + static_cast<size_t>(r) * bpr;
    for (uint32_t b = 0; b < bpr; ++b) {
      const BlockQ3K& blk = row_ptr[b];
      const float d = fp16_bits_to_f32_host(blk.d);
      const float* xb = x + static_cast<size_t>(b) * kQkK;
      for (int n = 0; n < 2; ++n) {
        for (int j = 0; j < 4; ++j) {
          for (int l = 0; l < 32; ++l) {
            const int q_low = (blk.qs[n * 32 + l] >> (2 * j)) & 3;
            const int q = q_low - ((blk.hmask[l] & (1u << (n * 4 + j))) ? 0 : 4);
            const int sc = unpack_q3k_scale(blk.scales, n * 8 + 2 * j + (l >> 4));
            acc += static_cast<double>(d * static_cast<float>(sc * q)) * static_cast<double>(xb[n * 128 + j * 32 + l]);
          }
        }
      }
    }
    y[r] = static_cast<float>(acc);
  }
}

void q4k_gemv_ref_f32(const BlockQ4K* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept {
  const uint32_t bpr = cols / kQkK;
  for (uint32_t r = 0; r < rows; ++r) {
    double acc = 0.0;
    const BlockQ4K* row_ptr = w + static_cast<size_t>(r) * bpr;
    for (uint32_t b = 0; b < bpr; ++b) {
      const BlockQ4K& blk = row_ptr[b];
      const float d = fp16_bits_to_f32_host(blk.d);
      const float dmin = fp16_bits_to_f32_host(blk.dmin);
      const float* xb = x + static_cast<size_t>(b) * kQkK;
      for (int g = 0; g < 4; ++g) {
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        unpack_q4k_scale_min(blk.scales, 2 * g, sc0, m0);
        unpack_q4k_scale_min(blk.scales, 2 * g + 1, sc1, m1);
        for (int l = 0; l < 32; ++l) {
          const uint8_t qbyte = blk.qs[g * 32 + l];
          const float v0 = d * static_cast<float>(sc0) * static_cast<float>(qbyte & 0x0Fu) - dmin * static_cast<float>(m0);
          const float v1 = d * static_cast<float>(sc1) * static_cast<float>(qbyte >> 4) - dmin * static_cast<float>(m1);
          acc += static_cast<double>(v0) * static_cast<double>(xb[g * 64 + l]);
          acc += static_cast<double>(v1) * static_cast<double>(xb[g * 64 + 32 + l]);
        }
      }
    }
    y[r] = static_cast<float>(acc);
  }
}

void q6k_gemv_ref_f32(const BlockQ6K* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept {
  const uint32_t bpr = cols / kQkK;
  for (uint32_t r = 0; r < rows; ++r) {
    double acc = 0.0;
    const BlockQ6K* row_ptr = w + static_cast<size_t>(r) * bpr;
    for (uint32_t b = 0; b < bpr; ++b) {
      const BlockQ6K& blk = row_ptr[b];
      const float d = fp16_bits_to_f32_host(blk.d);
      const float* xb = x + static_cast<size_t>(b) * kQkK;
      for (int n = 0; n < 2; ++n) {
        const int8_t* sc = blk.scales + n * 8;
        const float* xn = xb + n * 128;
        for (int l = 0; l < 32; ++l) {
          const int is = l >> 4;
          const uint8_t ql0 = blk.ql[n * 64 + l];
          const uint8_t ql1 = blk.ql[n * 64 + l + 32];
          const uint8_t qh = blk.qh[n * 32 + l];
          const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32;
          const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32;
          const int q3 = static_cast<int>((ql0 >> 4) | (((qh >> 4) & 3u) << 4)) - 32;
          const int q4 = static_cast<int>((ql1 >> 4) | (((qh >> 6) & 3u) << 4)) - 32;
          acc += static_cast<double>(d * static_cast<float>(sc[is + 0] * q1)) * static_cast<double>(xn[l + 0]);
          acc += static_cast<double>(d * static_cast<float>(sc[is + 2] * q2)) * static_cast<double>(xn[l + 32]);
          acc += static_cast<double>(d * static_cast<float>(sc[is + 4] * q3)) * static_cast<double>(xn[l + 64]);
          acc += static_cast<double>(d * static_cast<float>(sc[is + 6] * q4)) * static_cast<double>(xn[l + 96]);
        }
      }
    }
    y[r] = static_cast<float>(acc);
  }
}

void q8_0_gemv_ref_f32(const BlockQ8_0* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept {
  const uint32_t bpr = cols / kQk80;
  for (uint32_t r = 0; r < rows; ++r) {
    const BlockQ8_0* row_ptr = w + static_cast<size_t>(r) * bpr;
    double acc = 0.0;
    for (uint32_t b = 0; b < bpr; ++b) {
      const float d = fp16_bits_to_f32_host(row_ptr[b].d);
      const float* xb = x + static_cast<size_t>(b) * kQk80;
      for (uint32_t i = 0; i < kQk80; ++i) {
        acc += static_cast<double>(d * static_cast<float>(row_ptr[b].qs[i])) * static_cast<double>(xb[i]);
      }
    }
    y[r] = static_cast<float>(acc);
  }
}

void q5k_gemv_ref_f32(const BlockQ5K* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept {
  const uint32_t bpr = cols / kQkK;
  for (uint32_t r = 0; r < rows; ++r) {
    const BlockQ5K* row_ptr = w + static_cast<size_t>(r) * bpr;
    double acc = 0.0;
    for (uint32_t b = 0; b < bpr; ++b) {
      const BlockQ5K& blk = row_ptr[b];
      const float d = fp16_bits_to_f32_host(blk.d);
      const float dmin = fp16_bits_to_f32_host(blk.dmin);
      const float* xb = x + static_cast<size_t>(b) * kQkK;
      for (int j = 0; j < 4; ++j) {
        uint8_t sc_lo = 0, m_lo = 0, sc_hi = 0, m_hi = 0;
        unpack_q4k_scale_min(blk.scales, 2 * j, sc_lo, m_lo);
        unpack_q4k_scale_min(blk.scales, 2 * j + 1, sc_hi, m_hi);
        const uint8_t u1 = static_cast<uint8_t>(1u << (2 * j));
        const uint8_t u2 = static_cast<uint8_t>(1u << (2 * j + 1));
        for (int l = 0; l < 32; ++l) {
          const uint8_t qh = blk.qh[l];
          const uint8_t qbyte = blk.qs[j * 32 + l];
          const float q_lo = static_cast<float>((qbyte & 0x0Fu) | ((qh & u1) ? 16u : 0u));
          const float q_hi = static_cast<float>((qbyte >> 4) | ((qh & u2) ? 16u : 0u));
          const float w_lo = d * static_cast<float>(sc_lo) * q_lo - dmin * static_cast<float>(m_lo);
          const float w_hi = d * static_cast<float>(sc_hi) * q_hi - dmin * static_cast<float>(m_hi);
          acc += static_cast<double>(w_lo) * static_cast<double>(xb[j * 64 + l]);
          acc += static_cast<double>(w_hi) * static_cast<double>(xb[j * 64 + 32 + l]);
        }
      }
    }
    y[r] = static_cast<float>(acc);
  }
}

void iq4xs_gemv_ref_f32(const BlockIQ4XS* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept {
  const uint32_t bpr = cols / kQkK;
  for (uint32_t r = 0; r < rows; ++r) {
    const BlockIQ4XS* row_ptr = w + static_cast<size_t>(r) * bpr;
    double acc = 0.0;
    for (uint32_t b = 0; b < bpr; ++b) {
      const BlockIQ4XS& blk = row_ptr[b];
      const float d = fp16_bits_to_f32_host(blk.d);
      const uint16_t sh = blk.scales_h;
      const float* xb = x + static_cast<size_t>(b) * kQkK;
      for (uint32_t ib = 0; ib < 8u; ++ib) {
        const uint32_t ls_lo = (blk.scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu;
        const uint32_t ls_hi = (sh >> (2u * ib)) & 0x03u;
        const float dl = d * static_cast<float>(static_cast<int>(ls_lo | (ls_hi << 4)) - 32);
        for (uint32_t j = 0; j < 16u; ++j) {
          const uint8_t qbyte = blk.qs[ib * 16u + j];
          const float w0 = dl * static_cast<float>(kIq4NlTableHost[qbyte & 0x0Fu]);
          const float w1 = dl * static_cast<float>(kIq4NlTableHost[qbyte >> 4]);
          acc += static_cast<double>(w0) * static_cast<double>(xb[ib * 32u + j]);
          acc += static_cast<double>(w1) * static_cast<double>(xb[ib * 32u + j + 16u]);
        }
      }
    }
    y[r] = static_cast<float>(acc);
  }
}

// ---- CUDA Launchers (fast aligned dispatch + safe unaligned fallback) ----

int launch_q8_0_gemv_f32(const BlockQ8_0* d_w, const float* d_x, float* d_y,
                         uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % kQk80) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = 1u + (rows - 1u) / 4u;
  auto st = static_cast<cudaStream_t>(stream);
  const bool w_ok = ((reinterpret_cast<uintptr_t>(d_w) & 1u) == 0u);
  const bool x_ok = ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u);
  if (w_ok && x_ok) {
    q8_0_gemv_f32_kernel<true, true><<<grid, 128, 0, st>>>(d_w, d_x, d_y, rows, cols / kQk80);
  } else {
    q8_0_gemv_f32_kernel<false, false><<<grid, 128, 0, st>>>(d_w, d_x, d_y, rows, cols / kQk80);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_q5k_gemv_f32(const BlockQ5K* d_w, const float* d_x, float* d_y,
                        uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % kQkK) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = 1u + (rows - 1u) / 4u;
  auto st = static_cast<cudaStream_t>(stream);
  const bool w_ok = ((reinterpret_cast<uintptr_t>(d_w) & 3u) == 0u);
  const bool x_ok = ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u);
  if (w_ok && x_ok) {
    q5k_gemv_f32_kernel<true, true><<<grid, 128, 0, st>>>(d_w, d_x, d_y, rows, cols / kQkK);
  } else {
    q5k_gemv_f32_kernel<false, false><<<grid, 128, 0, st>>>(d_w, d_x, d_y, rows, cols / kQkK);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_iq4xs_gemv_f32(const BlockIQ4XS* d_w, const float* d_x, float* d_y,
                          uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % kQkK) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = 1u + (rows - 1u) / 4u;
  auto st = static_cast<cudaStream_t>(stream);
  const bool w_ok = ((reinterpret_cast<uintptr_t>(d_w) & 7u) == 0u);
  const bool x_ok = ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u);
  if (w_ok && x_ok) {
    iq4xs_gemv_f32_kernel<true, true><<<grid, 128, 0, st>>>(d_w, d_x, d_y, rows, cols / kQkK);
  } else {
    iq4xs_gemv_f32_kernel<false, false><<<grid, 128, 0, st>>>(d_w, d_x, d_y, rows, cols / kQkK);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_q3k_gemv_f32(const BlockQ3K* d_w, const float* d_x, float* d_y,
                        uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % kQkK) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = 1u + (rows - 1u) / 4u;
  auto st = static_cast<cudaStream_t>(stream);
  const bool w_ok = ((reinterpret_cast<uintptr_t>(d_w) & 1u) == 0u);
  const bool x_ok = ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u);
  if (w_ok && x_ok) {
    q3k_gemv_f32_kernel<true, true><<<grid, 128, 0, st>>>(d_w, d_x, d_y, rows, cols / kQkK);
  } else {
    q3k_gemv_f32_kernel<false, false><<<grid, 128, 0, st>>>(d_w, d_x, d_y, rows, cols / kQkK);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_q4k_gemv_f32(const BlockQ4K* d_w, const float* d_x, float* d_y,
                        uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % kQkK) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = 1u + (rows - 1u) / 4u;
  auto st = static_cast<cudaStream_t>(stream);
  const bool w_ok = ((reinterpret_cast<uintptr_t>(d_w) & 3u) == 0u);
  const bool x_ok = ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u);
  if (w_ok && x_ok) {
    q4k_gemv_f32_kernel<true, true><<<grid, 128, 0, st>>>(d_w, d_x, d_y, rows, cols / kQkK);
  } else {
    q4k_gemv_f32_kernel<false, false><<<grid, 128, 0, st>>>(d_w, d_x, d_y, rows, cols / kQkK);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_q6k_gemv_f32(const BlockQ6K* d_w, const float* d_x, float* d_y,
                        uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % kQkK) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = 1u + (rows - 1u) / 4u;
  auto st = static_cast<cudaStream_t>(stream);
  const bool w_ok = ((reinterpret_cast<uintptr_t>(d_w) & 1u) == 0u);
  const bool x_ok = ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u);
  if (w_ok && x_ok) {
    q6k_gemv_f32_kernel<true, true><<<grid, 128, 0, st>>>(d_w, d_x, d_y, rows, cols / kQkK);
  } else {
    q6k_gemv_f32_kernel<false, false><<<grid, 128, 0, st>>>(d_w, d_x, d_y, rows, cols / kQkK);
  }
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
