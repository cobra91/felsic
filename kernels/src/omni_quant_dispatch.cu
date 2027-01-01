// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_quant_dispatch.hpp"

#include "felsic_kernels/h3_ops.hpp"
#include "felsic_kernels/klein9b_ops.hpp"
#include "felsic_kernels/omni_iq3s_grid.hpp"
#include "felsic_kernels/omni_kquant.hpp"
#include "internal/kquant_helpers.cuh"

#include <cstring>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

using namespace kq;

__device__ __forceinline__ float iq3s_signed_dot4(uint32_t g, uint32_t sgn4, float4 xv) {
  const float u0 = __fsub_rn(__uint_as_float(__byte_perm(g, 0x4B000000u, 0x7650u)), 8388608.0f);
  const float u1 = __fsub_rn(__uint_as_float(__byte_perm(g, 0x4B000000u, 0x7651u)), 8388608.0f);
  const float u2 = __fsub_rn(__uint_as_float(__byte_perm(g, 0x4B000000u, 0x7652u)), 8388608.0f);
  const float u3 = __fsub_rn(__uint_as_float(__byte_perm(g, 0x4B000000u, 0x7653u)), 8388608.0f);
  const float m0 = __uint_as_float(__float_as_uint(u0) ^ ((sgn4 & 1u) << 31));
  const float m1 = __uint_as_float(__float_as_uint(u1) ^ ((sgn4 & 2u) << 30));
  const float m2 = __uint_as_float(__float_as_uint(u2) ^ ((sgn4 & 4u) << 29));
  const float m3 = __uint_as_float(__float_as_uint(u3) ^ ((sgn4 & 8u) << 28));
  return fmaf(m0, xv.x, fmaf(m1, xv.y, fmaf(m2, xv.z, m3 * xv.w)));
}

__device__ __forceinline__ float q5_0_eval_sub(uint32_t qh, uint32_t qw, uint32_t sub,
                                               float4 xlo, float4 xhi) {
  const uint32_t h_lo = (qh >> sub) & 0x0Fu;
  const uint32_t h_hi = (qh >> (sub + 16u)) & 0x0Fu;
  // Carry-free single-IMAD bit-spread: maps 4 bits [b3..b0] into bit 4 of bytes [3..0].
  const uint32_t hb_lo = (h_lo * 0x02040810u) & 0x10101010u;
  const uint32_t hb_hi = (h_hi * 0x02040810u) & 0x10101010u;
  const uint32_t u_lo = (qw & 0x0F0F0F0Fu) | hb_lo;
  const uint32_t u_hi = ((qw >> 4) & 0x0F0F0F0Fu) | hb_hi;
  return dot_u8x4_bias_f4<16>(u_lo, xlo) + dot_u8x4_bias_f4<16>(u_hi, xhi);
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
    #pragma unroll 4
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
    #pragma unroll 4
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
    for (uint32_t c = lane; c < cols; c += 32u) acc = fmaf(fp16_bits_to_f32_dev(__ldg(wr + c)), __ldg(x + c), acc);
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
    #pragma unroll 4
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
    for (uint32_t c = lane; c < cols; c += 32u) acc = fmaf(bf16_bits_to_f32_dev(__ldg(wr + c)), __ldg(x + c), acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// Q4_1 (20B/32, 4B aligned): 4 lanes/block (8 blocks/warp step), 32-bit loads + 2x float4 x + factored d/m.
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

// Q5_0 (22B/32):
//   W_MODE=2: 4B-aligned d_w + even bpr -> zero-divergence 44B pair-aligned 32-bit __ldg + __funnelshift_r!
//   W_MODE=1: 2B-aligned fallback.
//   W_MODE=0: byte-safe unaligned fallback.
template <int W_MODE, bool X_A16>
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
  const uint32_t l4 = lane & 3u;
  const uint32_t sub = l4 * 4u; // 0, 4, 8, 12
  const BlockQ5_0* rp = w + static_cast<size_t>(row) * bpr;

  float acc = 0.0f;
  uint32_t b_base = 0u;
  if constexpr (W_MODE == 2) {
    // 2 contiguous BlockQ5_0 = 44B = 11 uint32_t words (p[0..10]):
    //   p[0]=[d0|qh0_lo], p[1]=[qh0_hi|qs0[0..1]], p[2..4]=qs0[2..13],
    //   p[5]=[qs0[14..15]|d1], p[6]=qh1, p[7..10]=qs1[0..15].
    const int base_lane = static_cast<int>(lane & ~3u);
    for (; b_base + 16u <= bpr; b_base += 16u) {
      const uint32_t b0 = b_base + b_lane * 2u;
      const uint32_t* p = reinterpret_cast<const uint32_t*>(rp + b0);
      const uint32_t w0 = __ldg(p + 0u);
      const uint32_t a0 = __ldg(p + 1u + l4);
      const uint32_t a1 = __ldg(p + 2u + l4);
      const uint32_t qh1 = __ldg(p + 6u);
      const uint32_t qw1 = __ldg(p + 7u + l4);

      const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, a0, base_lane);
      const uint32_t w5 = __shfl_sync(0xFFFFFFFFu, a1, base_lane + 3);
      const float d0 = fp16_bits_to_f32_dev(static_cast<uint16_t>(w0 & 0xFFFFu));
      const float d1 = fp16_bits_to_f32_dev(static_cast<uint16_t>(w5 >> 16));
      const uint32_t qh0 = __funnelshift_r(w0, w1, 16u);
      const uint32_t qw0 = __funnelshift_r(a0, a1, 16u);

      const float* xb0 = x + static_cast<size_t>(b0) * kQk32 + sub;
      const float* xb1 = xb0 + kQk32;
      const float dot0 = q5_0_eval_sub(qh0, qw0, sub, load_f4<X_A16>(xb0), load_f4<X_A16>(xb0 + 16u));
      const float dot1 = q5_0_eval_sub(qh1, qw1, sub, load_f4<X_A16>(xb1), load_f4<X_A16>(xb1 + 16u));
      acc = fmaf(d0, dot0, fmaf(d1, dot1, acc));
    }
  }

  constexpr bool kA2 = (W_MODE >= 1);
  #pragma unroll 2
  for (uint32_t b = b_base + b_lane; b < bpr; b += 8u) {
    const BlockQ5_0* blk = rp + b;
    const float d = fp16_bits_to_f32_dev(load_u16_safe<kA2>(&blk->d));
    const uint32_t qh = load_u32_a2<kA2>(blk->qh);
    const uint32_t qw = load_u32_a2<kA2>(blk->qs + sub);
    const float* xb = x + static_cast<size_t>(b) * kQk32 + sub;
    const float dot = q5_0_eval_sub(qh, qw, sub, load_f4<X_A16>(xb), load_f4<X_A16>(xb + 16u));
    acc = fmaf(d, dot, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// Q5_1 (24B/32, 4B aligned): 4 lanes/block (8 blocks/warp step), 32-bit loads + 2x float4 x + factored d/m.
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
    const uint32_t hb_lo = (h_lo * 0x02040810u) & 0x10101010u;
    const uint32_t hb_hi = (h_hi * 0x02040810u) & 0x10101010u;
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

// Q8_1 (36B/32, 4B aligned): 4 lanes/block (8 blocks/warp step), 2x 32-bit loads + 2x float4 x.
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
  const uint32_t sub = (lane & 3u) * 8u; // 0, 8, 16, 24
  const BlockQ8_1* rp = w + static_cast<size_t>(row) * bpr;

  float acc = 0.0f;
  #pragma unroll 2
  for (uint32_t b = b_lane; b < bpr; b += 8u) {
    const BlockQ8_1* blk = rp + b;
    const float d = fp16_bits_to_f32_dev(load_u16_safe<W_A4>(&blk->d));
    const uint32_t q0 = load_u32_a4<W_A4>(blk->qs + sub);
    const uint32_t q1 = load_u32_a4<W_A4>(blk->qs + sub + 4u);
    const float* xb = x + static_cast<size_t>(b) * kQk32 + sub;
    const float dot = dot_i8x4_f4(q0, load_f4<X_A16>(xb)) + dot_i8x4_f4(q1, load_f4<X_A16>(xb + 4u));
    acc = fmaf(d, dot, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// IQ3_S (110B/256): 16 lanes/superblock, 100% coalesced x[0..127] float4 loads + L1-cached codebook (__ldg)!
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
  const uint32_t sc_shift0 = 4u * ib_half;
  const BlockIQ3S* rp = w + static_cast<size_t>(row) * bpr;

  float acc = 0.0f;
  for (uint32_t b = sb_lane; b < bpr; b += 2u) {
    const BlockIQ3S* blk = rp + b;
    const float d = fp16_bits_to_f32_dev(load_u16_safe<W_A2>(&blk->d));
    const uint32_t sc_all = load_u32_a2<W_A2>(blk->scales);
    const float* xb = x + static_cast<size_t>(b) * 256u + l16 * 8u;

    float block_acc = 0.0f;
    #pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
      const uint32_t ib32 = h * 4u + ib_half;
      const uint32_t sc_u = 1u + 2u * ((sc_all >> (sc_shift0 + h * 16u)) & 0x0Fu);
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
      const float d = fp16_bits_to_f32_host(blk.d);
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
      const float d = fp16_bits_to_f32_host(rp[b].d);
      const float m = fp16_bits_to_f32_host(rp[b].m);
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
      const float d = fp16_bits_to_f32_host(rp[b].d);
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
      const float d = fp16_bits_to_f32_host(rp[b].d);
      const float m = fp16_bits_to_f32_host(rp[b].m);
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
      const float d = fp16_bits_to_f32_host(rp[b].d);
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
        for (uint32_t c = 0; c < cols; ++c) acc += static_cast<double>(fp16_bits_to_f32_host(wr[c])) * x[c];
        y[r] = static_cast<float>(acc);
      }
      return 0;
    }
    case 30u: {
      const uint16_t* wb = static_cast<const uint16_t*>(w);
      for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        const uint16_t* wr = wb + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) acc += static_cast<double>(bf16_bits_to_f32_host(wr[c])) * x[c];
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
      FELSIC_KQ_DISPATCH_2X2(q4_1_gemv_f32_kernel, (w_addr & 3u) == 0u, x_a16, grid, 128, st,
                             static_cast<const BlockQ4_1*>(d_w), d_x, d_y, rows, cols / kQk32);
      return static_cast<int>(cudaGetLastError());
    case 6u: {
      const uint32_t bpr = cols / kQk32;
      const int w_mode = (((w_addr & 3u) == 0u) && ((bpr & 1u) == 0u)) ? 2 : (((w_addr & 1u) == 0u) ? 1 : 0);
      FELSIC_KQ_DISPATCH_3X2(q5_0_gemv_f32_kernel, w_mode, x_a16, grid, 128, st,
                             static_cast<const BlockQ5_0*>(d_w), d_x, d_y, rows, bpr);
      return static_cast<int>(cudaGetLastError());
    }
    case 7u:
      FELSIC_KQ_DISPATCH_2X2(q5_1_gemv_f32_kernel, (w_addr & 3u) == 0u, x_a16, grid, 128, st,
                             static_cast<const BlockQ5_1*>(d_w), d_x, d_y, rows, cols / kQk32);
      return static_cast<int>(cudaGetLastError());
    case 8u:
      return launch_q8_0_gemv_f32(static_cast<const BlockQ8_0*>(d_w), d_x, d_y, rows, cols, stream);
    case 9u:
      FELSIC_KQ_DISPATCH_2X2(q8_1_gemv_f32_kernel, (w_addr & 3u) == 0u, x_a16, grid, 128, st,
                             static_cast<const BlockQ8_1*>(d_w), d_x, d_y, rows, cols / kQk32);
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
      FELSIC_KQ_DISPATCH_2X2(iq3_s_gemv_f32_kernel, (w_addr & 1u) == 0u, x_a16, grid, 128, st,
                             static_cast<const BlockIQ3S*>(d_w), d_x, d_y, rows, cols / 256u);
      return static_cast<int>(cudaGetLastError());
    case 23u:
      return launch_iq4xs_gemv_f32(static_cast<const BlockIQ4XS*>(d_w), d_x, d_y, rows, cols, stream);
    default:
      return static_cast<int>(cudaErrorInvalidValue);
  }
}

} // namespace felsic::kernels
