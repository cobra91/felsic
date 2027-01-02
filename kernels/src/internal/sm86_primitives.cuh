// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace felsic::kernels::sm86 {

// ---------------------------------------------------------------------------
// Portable Host/Device Scalar & FP16/BF16/UE4M3/UE8M0/FP8 Conversions
// ---------------------------------------------------------------------------

#ifdef __CUDACC__
#define FELSIC_HD __host__ __device__ __forceinline__
#else
#define FELSIC_HD inline
#endif

FELSIC_HD uint32_t f32_to_bits(float x) noexcept {
#ifdef __CUDA_ARCH__
  return __float_as_uint(x);
#else
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
#endif
}

FELSIC_HD float bits_to_f32(uint32_t u) noexcept {
#ifdef __CUDA_ARCH__
  return __uint_as_float(u);
#else
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
#endif
}

FELSIC_HD float fp16_bits_to_f32(uint16_t h) noexcept {
#ifdef __CUDA_ARCH__
  return __half2float(__ushort_as_half(h));
#else
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
  if (exp == 0) {
    if (mant == 0) return bits_to_f32(sign);
    const float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
    return sign ? -v : v;
  }
  if (exp == 31) return bits_to_f32(sign | 0x7F800000u | (mant << 13));
  return bits_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

FELSIC_HD uint16_t f32_to_fp16_bits_rn(float x) noexcept {
#ifdef __CUDA_ARCH__
  return __half_as_ushort(__float2half_rn(x));
#else
  const uint32_t b = f32_to_bits(x);
  const uint32_t s = (b >> 16) & 0x8000u;
  const uint32_t a = b & 0x7FFFFFFFu;
  if (a >= 0x477FF000u) return static_cast<uint16_t>(s | 0x7BFFu);
  if (a < 0x38800000u) {
    const float f = bits_to_f32(a) * 16777216.0f;
    const uint32_t m = static_cast<uint32_t>(f + 0.5f);
    return static_cast<uint16_t>(s | (m > 1024u ? 1024u : m));
  }
  const uint32_t r = a + 0x0FFFu + ((a >> 13) & 1u);
  return static_cast<uint16_t>(s | ((r - (112u << 23)) >> 13));
#endif
}

FELSIC_HD uint16_t f32_to_fp16_bits_ru(float x) noexcept {
#ifdef __CUDA_ARCH__
  return __half_as_ushort(__float2half_ru(x));
#else
  if (x <= 0.0f) return 0u;
  const uint32_t b = f32_to_bits(x);
  const int e = static_cast<int>(b >> 23) - 127;
  if (e > 15) return 0x7BFFu;
  if (e >= -14) {
    const uint32_t mant = b & 0x7FFFFFu;
    uint32_t h = (static_cast<uint32_t>(e + 15) << 10) | (mant >> 13);
    if (mant & 0x1FFFu) ++h;
    return static_cast<uint16_t>(h > 0x7BFFu ? 0x7BFFu : h);
  }
  const float scaled = x * 16777216.0f;
  uint32_t m = static_cast<uint32_t>(scaled);
  if (static_cast<float>(m) < scaled) ++m;
  return static_cast<uint16_t>(m > 1024u ? 1024u : m);
#endif
}

FELSIC_HD float bf16_bits_to_f32(uint16_t b) noexcept {
  return bits_to_f32(static_cast<uint32_t>(b) << 16);
}

FELSIC_HD uint16_t f32_to_bf16_bits_rn(float x) noexcept {
#ifdef __CUDA_ARCH__
  return __bfloat16_as_ushort(__float2bfloat16_rn(x));
#else
  const uint32_t u = f32_to_bits(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  const uint32_t round = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + round) >> 16);
#endif
}

// UE4M3 scale with 1/2 factor folded in for doubled E2M1 table {0,1,2,3,4,6,8,12}.
FELSIC_HD float ue4m3_half_to_f32(uint32_t code) noexcept {
  const uint32_t c = code & 0xFFu;
  if ((c & 0x7Fu) == 0x7Fu) return 0.0f;
#ifdef __CUDA_ARCH__
  return __fmul_rn(__uint_as_float((c & 0x7Fu) << 20), 0x1p119f);
#else
  const uint32_t e = (c >> 3) & 15u;
  const uint32_t m = c & 7u;
  if (e == 0) return static_cast<float>(m) * (1.0f / 1024.0f);
  return bits_to_f32(((e + 119u) << 23) | (m << 20));
#endif
}

// OCP UE8M0 exponent scale with 1/2 factor folded in for doubled E2M1 table.
// Value = 2^(e - 128) for e in [0..254], 0 for e == 255 (NaN guard).
FELSIC_HD float ue8m0_half_to_f32(uint8_t e) noexcept {
  if (e == 0xFFu) return 0.0f;
  if (e == 0u) return bits_to_f32(0x00200000u);  // 2^-128 (subnormal FP32)
  if (e == 1u) return bits_to_f32(0x00400000u);  // 2^-127 (subnormal FP32)
  return bits_to_f32(static_cast<uint32_t>(e - 1u) << 23);
}

// OCP FP8 E4M3fn encode / decode (max finite 448.0, no infinities).
FELSIC_HD uint8_t f32_to_fp8_e4m3(float x) noexcept {
  const uint32_t b = f32_to_bits(x);
  const uint32_t sgn = (b >> 24) & 0x80u;
  const uint32_t a = b & 0x7FFFFFFFu;
  uint32_t code = 0u;
  if (a >= 0x43E00000u) {
    code = 0x7Eu;
  } else if (a < 0x3C800000u) {
    const float sc = bits_to_f32(a) * 512.0f;
#ifdef __CUDA_ARCH__
    code = static_cast<uint32_t>(__float2int_rn(sc));
#else
    code = static_cast<uint32_t>(static_cast<int>(sc + 0.5f));
#endif
  } else {
    const uint32_t r = a + 0x7FFFFu + ((a >> 20) & 1u);
    code = (r >> 20) - (120u << 3);
    if (code > 0x7Eu) code = 0x7Eu;
  }
  return static_cast<uint8_t>(sgn | code);
}

FELSIC_HD float fp8_e4m3_to_f32(uint8_t c) noexcept {
  const uint32_t e = (static_cast<uint32_t>(c) >> 3) & 15u;
  const uint32_t m = static_cast<uint32_t>(c) & 7u;
  const float v = e ? bits_to_f32(((e + 120u) << 23) | (m << 20))
                    : static_cast<float>(m) * (1.0f / 512.0f);
  return (c & 0x80u) ? -v : v;
}

// Doubled E2M1 table: {0, 1, 2, 3, 4, 6, 8, 12, -0, -1, -2, -3, -4, -6, -8, -12}.
FELSIC_HD int8_t e2m1_doubled(int idx) noexcept {
  static constexpr int8_t kTab[16] = {
      0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  return kTab[idx & 15];
}

// Standard 16-entry non-linear IQ4_NL codebook packed in 4 immediate uint32 words.
static constexpr uint32_t kIq4NlW0 = 0xBFAD9881u;
static constexpr uint32_t kIq4NlW1 = 0xF6EADDCFu;
static constexpr uint32_t kIq4NlW2 = 0x26190D01u;
static constexpr uint32_t kIq4NlW3 = 0x71594535u;

FELSIC_HD int8_t iq4nl_val(int idx) noexcept {
  const int grp = (idx >> 2) & 3;
  const uint32_t w = (grp == 0) ? kIq4NlW0 : (grp == 1) ? kIq4NlW1 : (grp == 2) ? kIq4NlW2 : kIq4NlW3;
  return static_cast<int8_t>((w >> (8 * (idx & 3))) & 0xFFu);
}

FELSIC_HD int iq4nl_nearest_code(float x) noexcept {
  if (x <= -127.0f) return 0;
  if (x >= 113.0f) return 15;
  int lo = 0, hi = 15;
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (x < static_cast<float>(iq4nl_val(mid))) hi = mid;
    else lo = mid;
  }
  return (x - static_cast<float>(iq4nl_val(hi - 1)) < static_cast<float>(iq4nl_val(hi)) - x) ? (hi - 1) : hi;
}

// ---------------------------------------------------------------------------
// Ampere (sm_80 / sm_86+) Device-Only PTX & Register Bit-Op Primitives
// ---------------------------------------------------------------------------

#ifdef __CUDACC__

// Exact int32 -> float for |i| < 2^22 without quarter-rate I2F on sm_86.
__device__ __forceinline__ float i2f_exact(int i) {
  return __fsub_rn(__int_as_float(0x4B400000 + i), 12582912.0f);
}

// Exact 2B-aligned 32-bit load (never touches bytes outside [p, p+3], safe at allocation boundaries).
__device__ __forceinline__ uint32_t load_u32_a2(const uint8_t* p) {
  const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
  return static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
}

// 4B-aligned 16-byte vector load (safe for 36-byte BlockQ8_1::qs, which is 4B-aligned, not 16B-aligned).
__device__ __forceinline__ uint4 load_u32x4_a4(const void* p) {
  const uint32_t* w = reinterpret_cast<const uint32_t*>(p);
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// 4 signed int8 bytes -> 2 half2 via biased FP16 magic (0x64646464 - 1152.0f), zero I2F.
__device__ __forceinline__ void i8x4_to_h2(uint32_t q, __half2& h0, __half2& h1) {
  const uint32_t biased = q ^ 0x80808080u;
  const uint32_t p0 = __byte_perm(biased, 0x64646464u, 0x5140u);
  const uint32_t p1 = __byte_perm(biased, 0x64646464u, 0x7362u);
  const __half2 bias = __float2half2_rn(1152.0f);
  h0 = __hsub2(*reinterpret_cast<const __half2*>(&p0), bias);
  h1 = __hsub2(*reinterpret_cast<const __half2*>(&p1), bias);
}

// 4 unsigned uint8 bytes -> 2 half2 via biased FP16 magic (0x64646464 - 1024.0f), zero I2F.
__device__ __forceinline__ void u8x4_to_h2(uint32_t q, __half2& h0, __half2& h1) {
  const uint32_t p0 = __byte_perm(q, 0x64646464u, 0x5140u);
  const uint32_t p1 = __byte_perm(q, 0x64646464u, 0x7362u);
  const __half2 bias = __float2half2_rn(1024.0f);
  h0 = __hsub2(*reinterpret_cast<const __half2*>(&p0), bias);
  h1 = __hsub2(*reinterpret_cast<const __half2*>(&p1), bias);
}

// 4 OCP FP8 E4M3 codes -> 2 half2 holding exact (e4m3 * 2^-8); fold 256.0f into scale.
__device__ __forceinline__ void fp8_e4m3_dec4_h2(uint32_t w, __half2& lo, __half2& hi) {
  const uint32_t x0 = __byte_perm(w, 0u, 0x1404u);
  const uint32_t x1 = __byte_perm(w, 0u, 0x3424u);
  const uint32_t h0 = (x0 & 0x80008000u) | ((x0 >> 1) & 0x3F803F80u);
  const uint32_t h1 = (x1 & 0x80008000u) | ((x1 >> 1) & 0x3F803F80u);
  lo = *reinterpret_cast<const __half2*>(&h0);
  hi = *reinterpret_cast<const __half2*>(&h1);
}

// 8 E2M1 nibbles packed in one uint32 -> lo (low nibbles of bytes 0..3), hi (high nibbles).
// Pure register __byte_perm decode (12 instructions, zero LUT memory traffic).
// Explicit & 0x7777u masks inner selectors to copy mode (matches NVCC's modulo-8 __byte_perm contract).
__device__ __forceinline__ void fp4_e2m1_dec8(uint32_t q, int& lo, int& hi) {
  const uint32_t m = ((q >> 1) & 0x44444444u) | 0x32103210u;
  const uint32_t q0 = q & 0x7777u;
  const uint32_t q1 = (q >> 16) & 0x7777u;
  const uint32_t m1 = m >> 16;
  const uint32_t t0 = __byte_perm(
      __byte_perm(0x03020100u, 0x0C080604u, q0),
      __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, q0),
      m);
  const uint32_t t1 = __byte_perm(
      __byte_perm(0x03020100u, 0x0C080604u, q1),
      __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, q1),
      m1);
  lo = static_cast<int>(__byte_perm(t0, t1, 0x6420u));
  hi = static_cast<int>(__byte_perm(t0, t1, 0x7531u));
}

// 8 IQ4_NL nibbles packed in one uint32 -> lo (low nibbles), hi (high nibbles) as int8x4.
__device__ __forceinline__ void iq4nl_unpack8(uint32_t w, int& lo, int& hi) {
  const uint32_t sel = 0x32103210u | ((w & 0x88888888u) >> 1);
  const uint32_t w0 = w & 0x7777u;
  const uint32_t w1 = (w >> 16) & 0x7777u;
  const uint32_t s0 = sel;
  const uint32_t s1 = sel >> 16;
  const uint32_t t0 = __byte_perm(
      __byte_perm(kIq4NlW0, kIq4NlW1, w0),
      __byte_perm(kIq4NlW2, kIq4NlW3, w0),
      s0);
  const uint32_t t1 = __byte_perm(
      __byte_perm(kIq4NlW0, kIq4NlW1, w1),
      __byte_perm(kIq4NlW2, kIq4NlW3, w1),
      s1);
  lo = static_cast<int>(__byte_perm(t0, t1, 0x6420u));
  hi = static_cast<int>(__byte_perm(t0, t1, 0x7531u));
}

// 8 linear Q4_0 nibbles (n - 8 as signed int8) packed in one uint32 -> lo, hi as int8x4.
__device__ __forceinline__ void q4_0_unpack8(uint32_t w, int& lo, int& hi) {
  const uint32_t a = w & 0x0F0F0F0Fu;
  const uint32_t b = (w >> 4) & 0x0F0F0F0Fu;
  lo = static_cast<int>((a & 0x07070707u) | (((~a) & 0x08080808u) * 0x1Fu));
  hi = static_cast<int>((b & 0x07070707u) | (((~b) & 0x08080808u) * 0x1Fu));
}

__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
  return __dp4a(a, b, c);
#else
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    c += static_cast<int>(static_cast<int8_t>(a >> (8 * k))) *
         static_cast<int>(static_cast<int8_t>(b >> (8 * k)));
  }
  return c;
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  return v;
}

// Exact orthonormal FWHT-128 (4 values per lane across 32 lanes, * 1/sqrt(128)).
__device__ __forceinline__ void fwht128_ortho_warp(float v[4]) {
  float a0 = v[0] + v[1], a1 = v[0] - v[1];
  float a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;
  const unsigned lane = threadIdx.x & 31u;
  #pragma unroll
  for (int stride = 1; stride < 32; stride <<= 1) {
    const bool hi = (lane & static_cast<unsigned>(stride)) != 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float other = __shfl_xor_sync(0xFFFFFFFFu, v[k], stride);
      v[k] = hi ? (other - v[k]) : (v[k] + other);
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  #pragma unroll
  for (int k = 0; k < 4; ++k) v[k] *= kInvSqrt128;
}

// Exact orthonormal FWHT-64 (2 values per lane across 32 lanes, * 1/8).
__device__ __forceinline__ void fwht64_ortho_warp(float v[2]) {
  const float s = v[0] + v[1];
  const float d = v[0] - v[1];
  v[0] = s;
  v[1] = d;
  const unsigned lane = threadIdx.x & 31u;
  #pragma unroll
  for (int stride = 1; stride < 32; stride <<= 1) {
    const bool hi = (lane & static_cast<unsigned>(stride)) != 0u;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const float other = __shfl_xor_sync(0xFFFFFFFFu, v[k], stride);
      v[k] = hi ? (other - v[k]) : (v[k] + other);
    }
  }
  constexpr float kInvSqrt64 = 0.125f;
  v[0] *= kInvSqrt64;
  v[1] *= kInvSqrt64;
}

// ---------------------------------------------------------------------------
// Ampere Async Copy (cp.async) & L2 Prefetch Primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32_addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void prefetch_l2(const void* ptr) {
#if __CUDA_ARCH__ >= 700
  asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
#else
  (void)ptr;
#endif
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src) {
#if __CUDA_ARCH__ >= 800
  const uint32_t dst = smem_u32_addr(smem_dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src) : "memory");
#else
  *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async16z(void* smem_dst, const void* gmem_src, bool pred) {
#if __CUDA_ARCH__ >= 800
  const uint32_t dst = smem_u32_addr(smem_dst);
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
  if (pred) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
  else *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async4z(void* smem_dst, const void* gmem_src, bool pred) {
#if __CUDA_ARCH__ >= 800
  const uint32_t dst = smem_u32_addr(smem_dst);
  const int src_bytes = pred ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
               :: "r"(dst), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
  if (pred) *reinterpret_cast<uint32_t*>(smem_dst) = *reinterpret_cast<const uint32_t*>(gmem_src);
  else *reinterpret_cast<uint32_t*>(smem_dst) = 0u;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// ---------------------------------------------------------------------------
// Ampere Tensor Core MMA & ldmatrix PTX Wrappers (sm_80 / sm_86+)
// ---------------------------------------------------------------------------

#if __CUDA_ARCH__ >= 800

__device__ __forceinline__ void mma_s8_m16n8k32(
    int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ uint32_t f32_to_tf32(float x) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void mma_tf32_m16n8k8(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* smem_ptr) {
  const uint32_t addr = smem_u32_addr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t r[4], const void* smem_ptr) {
  const uint32_t addr = smem_u32_addr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t r[2], const void* smem_ptr) {
  const uint32_t addr = smem_u32_addr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(addr) : "memory");
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t r[2], const void* smem_ptr) {
  const uint32_t addr = smem_u32_addr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(addr) : "memory");
}

#endif  // __CUDA_ARCH__ >= 800

#endif  // __CUDACC__

} // namespace felsic::kernels::sm86
