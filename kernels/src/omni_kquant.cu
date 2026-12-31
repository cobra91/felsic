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
  return __half2float(*reinterpret_cast<const __half*>(&raw));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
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

// Exact GGML Q4_K 6-bit scale & min unpacking (8 pairs).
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

// ---- CUDA Kernels (1 warp = 1 output row, 4 warps = 128 threads/block, 0B shared memory) ----

__global__ void q3k_gemv_f32_kernel(const BlockQ3K* __restrict__ w,
                                    const float* __restrict__ x,
                                    float* __restrict__ y,
                                    uint32_t rows,
                                    uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  if (row >= rows) return;

  const BlockQ3K* row_ptr = w + static_cast<size_t>(row) * blocks_per_row;
  float acc = 0.0f;

  for (uint32_t b = 0; b < blocks_per_row; ++b) {
    const BlockQ3K& blk = row_ptr[b];
    const float d = fp16_bits_to_f32_dev(blk.d);
    const uint8_t hm = blk.hmask[lane];
    const float* xb = x + static_cast<size_t>(b) * kQkK;
    const int is_hi = lane >> 4; // 0 for lane 0..15, 1 for lane 16..31

    float block_acc = 0.0f;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
      const uint8_t qbyte = blk.qs[n * 32 + lane];
      const int hm_shift_base = n * 4;
      const int sc_base = n * 8;
      const int x_base = n * 128;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int q_low = (qbyte >> (2 * j)) & 3;
        const int q = q_low - ((hm & (1u << (hm_shift_base + j))) ? 0 : 4);
        const float sc = static_cast<float>(unpack_q3k_scale(blk.scales, sc_base + 2 * j + is_hi));
        block_acc += (sc * static_cast<float>(q)) * xb[x_base + j * 32 + lane];
      }
    }
    acc += d * block_acc;
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0) y[row] = acc;
}

__global__ void q4k_gemv_f32_kernel(const BlockQ4K* __restrict__ w,
                                    const float* __restrict__ x,
                                    float* __restrict__ y,
                                    uint32_t rows,
                                    uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  if (row >= rows) return;

  const BlockQ4K* row_ptr = w + static_cast<size_t>(row) * blocks_per_row;
  float acc = 0.0f;

  for (uint32_t b = 0; b < blocks_per_row; ++b) {
    const BlockQ4K& blk = row_ptr[b];
    const float d = fp16_bits_to_f32_dev(blk.d);
    const float dmin = fp16_bits_to_f32_dev(blk.dmin);
    const float* xb = x + static_cast<size_t>(b) * kQkK;

    float block_acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
      unpack_q4k_scale_min(blk.scales, 2 * g, sc0, m0);
      unpack_q4k_scale_min(blk.scales, 2 * g + 1, sc1, m1);
      const uint8_t qbyte = blk.qs[g * 32 + lane];
      const float v0 = d * static_cast<float>(sc0) * static_cast<float>(qbyte & 0x0Fu) - dmin * static_cast<float>(m0);
      const float v1 = d * static_cast<float>(sc1) * static_cast<float>(qbyte >> 4) - dmin * static_cast<float>(m1);
      block_acc += v0 * xb[g * 64 + lane] + v1 * xb[g * 64 + 32 + lane];
    }
    acc += block_acc;
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0) y[row] = acc;
}

__global__ void q6k_gemv_f32_kernel(const BlockQ6K* __restrict__ w,
                                    const float* __restrict__ x,
                                    float* __restrict__ y,
                                    uint32_t rows,
                                    uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  if (row >= rows) return;

  const BlockQ6K* row_ptr = w + static_cast<size_t>(row) * blocks_per_row;
  float acc = 0.0f;

  for (uint32_t b = 0; b < blocks_per_row; ++b) {
    const BlockQ6K& blk = row_ptr[b];
    const float d = fp16_bits_to_f32_dev(blk.d);
    const float* xb = x + static_cast<size_t>(b) * kQkK;
    const int is = lane >> 4; // 0 for lane 0..15, 1 for lane 16..31

    float block_acc = 0.0f;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
      const uint8_t ql0 = blk.ql[n * 64 + lane];
      const uint8_t ql1 = blk.ql[n * 64 + lane + 32];
      const uint8_t qh = blk.qh[n * 32 + lane];
      const int8_t* sc = blk.scales + n * 8;
      const float* xn = xb + n * 128;

      const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32;
      const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32;
      const int q3 = static_cast<int>((ql0 >> 4) | (((qh >> 4) & 3u) << 4)) - 32;
      const int q4 = static_cast<int>((ql1 >> 4) | (((qh >> 6) & 3u) << 4)) - 32;

      block_acc += static_cast<float>(sc[is + 0] * q1) * xn[lane + 0];
      block_acc += static_cast<float>(sc[is + 2] * q2) * xn[lane + 32];
      block_acc += static_cast<float>(sc[is + 4] * q3) * xn[lane + 64];
      block_acc += static_cast<float>(sc[is + 6] * q4) * xn[lane + 96];
    }
    acc += d * block_acc;
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0) y[row] = acc;
}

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

// ---- CUDA Launchers ----

int launch_q3k_gemv_f32(const BlockQ3K* d_w, const float* d_x, float* d_y,
                        uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % kQkK) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = (rows + 3u) / 4u;
  q3k_gemv_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(d_w, d_x, d_y, rows, cols / kQkK);
  return static_cast<int>(cudaGetLastError());
}

int launch_q4k_gemv_f32(const BlockQ4K* d_w, const float* d_x, float* d_y,
                        uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % kQkK) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = (rows + 3u) / 4u;
  q4k_gemv_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(d_w, d_x, d_y, rows, cols / kQkK);
  return static_cast<int>(cudaGetLastError());
}

int launch_q6k_gemv_f32(const BlockQ6K* d_w, const float* d_x, float* d_y,
                        uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % kQkK) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = (rows + 3u) / 4u;
  q6k_gemv_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(d_w, d_x, d_y, rows, cols / kQkK);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
