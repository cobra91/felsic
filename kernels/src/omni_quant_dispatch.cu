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
  return __half2float(*reinterpret_cast<const __half*>(&raw));
}

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__host__ __device__ __forceinline__ uint32_t load_u32_le(const uint8_t b[4]) {
  return static_cast<uint32_t>(b[0]) |
         (static_cast<uint32_t>(b[1]) << 8) |
         (static_cast<uint32_t>(b[2]) << 16) |
         (static_cast<uint32_t>(b[3]) << 24);
}

// ---- CUDA Warp-per-Row GEMV Kernels (0 B smem, 0 B stack/spills) ----

__global__ void f32_gemv_kernel(const float* __restrict__ w,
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
  for (uint32_t c = lane; c < cols; c += 32u) acc += wr[c] * x[c];
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

__global__ void f16_gemv_kernel(const uint16_t* __restrict__ w,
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
  for (uint32_t c = lane; c < cols; c += 32u) acc += fp16_to_f32_dev(wr[c]) * x[c];
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

__global__ void bf16_gemv_kernel(const uint16_t* __restrict__ w,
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
  for (uint32_t c = lane; c < cols; c += 32u) acc += bf16_to_f32_dev(wr[c]) * x[c];
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

__global__ void q4_1_gemv_f32_kernel(const BlockQ4_1* __restrict__ w,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     uint32_t rows,
                                     uint32_t bpr) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;
  const BlockQ4_1* rp = w + static_cast<size_t>(row) * bpr;
  const uint32_t sub = lane & 15u;
  const uint32_t half = lane >> 4;
  float acc = 0.0f;
  for (uint32_t b = 0; b < bpr; ++b) {
    const BlockQ4_1* blk = rp + b;
    const float d = fp16_to_f32_dev(blk->d);
    const float m = fp16_to_f32_dev(blk->m);
    const uint8_t qb = blk->qs[sub];
    const float q = static_cast<float>(half ? (qb >> 4) : (qb & 0x0Fu));
    acc += (d * q + m) * x[static_cast<size_t>(b) * kQk32 + lane];
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

__global__ void q5_0_gemv_f32_kernel(const BlockQ5_0* __restrict__ w,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     uint32_t rows,
                                     uint32_t bpr) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;
  const BlockQ5_0* rp = w + static_cast<size_t>(row) * bpr;
  const uint32_t sub = lane & 15u;
  const uint32_t half = lane >> 4;
  float acc = 0.0f;
  for (uint32_t b = 0; b < bpr; ++b) {
    const BlockQ5_0* blk = rp + b;
    const float d = fp16_to_f32_dev(blk->d);
    const uint32_t qh = load_u32_le(blk->qh);
    const uint8_t qb = blk->qs[sub];
    const uint32_t lo4 = half ? (qb >> 4) : (qb & 0x0Fu);
    const uint32_t hi1 = ((qh >> lane) & 1u) << 4;
    const float q = static_cast<float>(static_cast<int>(lo4 | hi1) - 16);
    acc += (d * q) * x[static_cast<size_t>(b) * kQk32 + lane];
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

__global__ void q5_1_gemv_f32_kernel(const BlockQ5_1* __restrict__ w,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     uint32_t rows,
                                     uint32_t bpr) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;
  const BlockQ5_1* rp = w + static_cast<size_t>(row) * bpr;
  const uint32_t sub = lane & 15u;
  const uint32_t half = lane >> 4;
  float acc = 0.0f;
  for (uint32_t b = 0; b < bpr; ++b) {
    const BlockQ5_1* blk = rp + b;
    const float d = fp16_to_f32_dev(blk->d);
    const float m = fp16_to_f32_dev(blk->m);
    const uint32_t qh = load_u32_le(blk->qh);
    const uint8_t qb = blk->qs[sub];
    const uint32_t lo4 = half ? (qb >> 4) : (qb & 0x0Fu);
    const uint32_t hi1 = ((qh >> lane) & 1u) << 4;
    const float q = static_cast<float>(lo4 | hi1);
    acc += (d * q + m) * x[static_cast<size_t>(b) * kQk32 + lane];
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

__global__ void q8_1_gemv_f32_kernel(const BlockQ8_1* __restrict__ w,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     uint32_t rows,
                                     uint32_t bpr) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;
  const BlockQ8_1* rp = w + static_cast<size_t>(row) * bpr;
  float acc = 0.0f;
  for (uint32_t b = 0; b < bpr; ++b) {
    const BlockQ8_1* blk = rp + b;
    const float d = fp16_to_f32_dev(blk->d);
    acc += (d * static_cast<float>(blk->qs[lane])) * x[static_cast<size_t>(b) * kQk32 + lane];
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

__global__ void iq3_s_gemv_f32_kernel(const BlockIQ3S* __restrict__ w,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t rows,
                                      uint32_t bpr) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;
  const BlockIQ3S* rp = w + static_cast<size_t>(row) * bpr;
  // Each lane handles 1 byte of signs (8 weights) -> 32 lanes = 256 weights = 1 super-block!
  const uint32_t ib32 = lane >> 2;        // 0..7
  const uint32_t q = lane & 3u;           // 0..3 (8 weights per lane)
  const uint32_t nib_shift = 4u * (ib32 & 1u);
  const uint32_t qs_base = ib32 * 8u + q * 2u;
  const uint32_t qh_bit_base = q * 2u;
  float acc = 0.0f;
  for (uint32_t b = 0; b < bpr; ++b) {
    const BlockIQ3S* blk = rp + b;
    const float d = fp16_to_f32_dev(blk->d);
    const float dl = d * static_cast<float>(1u + 2u * ((blk->scales[ib32 >> 1] >> nib_shift) & 0x0Fu));
    const uint8_t qh = blk->qh[ib32];
    const uint8_t sgn = blk->signs[lane];
    const uint32_t idx0 = static_cast<uint32_t>(blk->qs[qs_base + 0u]) | (((qh >> qh_bit_base) & 1u) << 8);
    const uint32_t idx1 = static_cast<uint32_t>(blk->qs[qs_base + 1u]) | (((qh >> (qh_bit_base + 1u)) & 1u) << 8);
    const uint32_t g0 = kIq3SGridDev[idx0];
    const uint32_t g1 = kIq3SGridDev[idx1];
    const float* xb = x + static_cast<size_t>(b) * 256u + lane * 8u;
    float local = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
      const float m0 = static_cast<float>((g0 >> (8u * j)) & 0xFFu);
      const float m1 = static_cast<float>((g1 >> (8u * j)) & 0xFFu);
      const float s0 = (sgn & (1u << j)) ? -1.0f : 1.0f;
      const float s1 = (sgn & (1u << (j + 4u))) ? -1.0f : 1.0f;
      local += s0 * m0 * xb[j] + s1 * m1 * xb[j + 4u];
    }
    acc += dl * local;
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
      q4_1_gemv_f32_kernel<<<grid, 128, 0, st>>>(static_cast<const BlockQ4_1*>(d_w), d_x, d_y, rows, cols / kQk32);
      return static_cast<int>(cudaGetLastError());
    case 6u:
      q5_0_gemv_f32_kernel<<<grid, 128, 0, st>>>(static_cast<const BlockQ5_0*>(d_w), d_x, d_y, rows, cols / kQk32);
      return static_cast<int>(cudaGetLastError());
    case 7u:
      q5_1_gemv_f32_kernel<<<grid, 128, 0, st>>>(static_cast<const BlockQ5_1*>(d_w), d_x, d_y, rows, cols / kQk32);
      return static_cast<int>(cudaGetLastError());
    case 8u:
      return launch_q8_0_gemv_f32(static_cast<const BlockQ8_0*>(d_w), d_x, d_y, rows, cols, stream);
    case 9u:
      q8_1_gemv_f32_kernel<<<grid, 128, 0, st>>>(static_cast<const BlockQ8_1*>(d_w), d_x, d_y, rows, cols / kQk32);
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
      iq3_s_gemv_f32_kernel<<<grid, 128, 0, st>>>(static_cast<const BlockIQ3S*>(d_w), d_x, d_y, rows, cols / 256u);
      return static_cast<int>(cudaGetLastError());
    case 23u:
      return launch_iq4xs_gemv_f32(static_cast<const BlockIQ4XS*>(d_w), d_x, d_y, rows, cols, stream);
    default:
      return static_cast<int>(cudaErrorInvalidValue);
  }
}

} // namespace felsic::kernels
