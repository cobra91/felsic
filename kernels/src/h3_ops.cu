// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/h3_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace felsic::kernels {

namespace {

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
    sum_sq += v * v;
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, offset);
  }
  __shared__ float warp_sums[8];
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  if (lane == 0u) warp_sums[warp] = sum_sq;
  __syncthreads();

  if (warp == 0u) {
    const uint32_t num_warps = (blockDim.x + 31u) >> 5;
    float s = (lane < num_warps) ? warp_sums[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      s += __shfl_down_sync(0xFFFFFFFFu, s, offset);
    }
    if (lane == 0u) {
      warp_sums[0] = rsqrtf(s / static_cast<float>(dim) + eps);
    }
  }
  __syncthreads();
  const float inv_rms = warp_sums[0];

  for (uint32_t i = tid; i < dim; i += blockDim.x) {
    yr[i] = xr[i] * inv_rms * f16_bits_to_f32_dev(scale_f16[i]);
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
  __shared__ float warp_buf[8];
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t num_warps = (blockDim.x + 31u) >> 5;

  // Pass 1: stable mean reduction.
  float sum = 0.0f;
  for (uint32_t i = tid; i < dim; i += blockDim.x) sum += xr[i];
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
  }
  if (lane == 0u) warp_buf[warp] = sum;
  __syncthreads();
  if (warp == 0u) {
    float s = (lane < num_warps) ? warp_buf[lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      s += __shfl_down_sync(0xFFFFFFFFu, s, offset);
    }
    if (lane == 0u) warp_buf[0] = s / static_cast<float>(dim);
  }
  __syncthreads();
  const float mean = warp_buf[0];

  // Pass 2: centered variance reduction (immune to E[X^2] - E[X]^2 cancellation).
  float sum_sq = 0.0f;
  for (uint32_t i = tid; i < dim; i += blockDim.x) {
    const float d = xr[i] - mean;
    sum_sq += d * d;
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, offset);
  }
  if (lane == 0u) warp_buf[warp] = sum_sq;
  __syncthreads();
  if (warp == 0u) {
    float sq = (lane < num_warps) ? warp_buf[lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sq += __shfl_down_sync(0xFFFFFFFFu, sq, offset);
    }
    if (lane == 0u) warp_buf[0] = rsqrtf(sq / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv_std = warp_buf[0];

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
  y[idx] = x[idx] + f16_bits_to_f32_dev(scale_f16[col]) * delta[idx];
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
    const float c = cosf(angle);
    const float s = sinf(angle);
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

// Warp-per-output (token, row) batched BF16 GEMM (covers H3 image DiT condition_proj & norms).
__global__ void h3_bf16_gemm_kernel(const uint16_t* __restrict__ w_bf16,
                                    const uint16_t* __restrict__ bias_bf16,
                                    const float* __restrict__ x,
                                    float* __restrict__ y,
                                    uint32_t m_tokens,
                                    uint32_t n_rows,
                                    uint32_t k_cols) {
  const uint32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t tok = blockIdx.y;
  if (row >= n_rows || tok >= m_tokens) return;

  const uint16_t* wrow = w_bf16 + static_cast<size_t>(row) * k_cols;
  const float* xtok = x + static_cast<size_t>(tok) * k_cols;
  float acc = 0.0f;
  for (uint32_t k = lane; k < k_cols; k += 32u) {
    acc += bf16_bits_to_f32_dev(wrow[k]) * xtok[k];
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
  }
  if (lane == 0u) {
    if (bias_bf16) acc += bf16_bits_to_f32_dev(bias_bf16[row]);
    y[static_cast<size_t>(tok) * n_rows + row] = acc;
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

// Warp-per-output (token, row) batched IQ2_XXS GEMM with constant-memory codebook (0 B smem).
__global__ void h3_iq2xxs_gemm_kernel(const BlockIQ2XXS* __restrict__ w,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t m_tokens,
                                      uint32_t n_rows,
                                      uint32_t k_cols) {
  const uint32_t row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t tok = blockIdx.y;
  if (row >= n_rows || tok >= m_tokens) return;

  const uint32_t nb = k_cols / kQkK;
  const BlockIQ2XXS* wrow = w + static_cast<size_t>(row) * nb;
  const float* xtok = x + static_cast<size_t>(tok) * k_cols;

  const uint32_t sub = lane >> 3;   // 0..3 (which of the 4 8-weight grid entries in a group)
  const uint32_t elem = lane & 7u;  // 0..7 (which byte inside the uint64_t grid entry)

  float acc = 0.0f;
  for (uint32_t b = 0; b < nb; ++b) {
    const BlockIQ2XXS& blk = wrow[b];
    const float d = f16_bits_to_f32_dev(blk.d);
    const float* xb = xtok + static_cast<size_t>(b) * kQkK;

    for (uint32_t g = 0; g < 8u; ++g) {
      const uint16_t* qg = blk.qs + g * 4u;
      const uint32_t aux0 = static_cast<uint32_t>(qg[0]) | (static_cast<uint32_t>(qg[1]) << 16);
      const uint32_t aux1 = static_cast<uint32_t>(qg[2]) | (static_cast<uint32_t>(qg[3]) << 16);
      const float db = d * static_cast<float>(2u * (aux1 >> 28) + 1u) * 0.125f;
      const uint32_t g_idx = (aux0 >> (8u * sub)) & 0xFFu;
      const uint8_t sgn = iq2_parity_signs(aux1 >> (7u * sub));
      const float mag = static_cast<float>((c_iq2xxs_grid[g_idx] >> (8u * elem)) & 0xFFu);
      const float wv = ((sgn >> elem) & 1u) ? (-db * mag) : (db * mag);
      acc += wv * xb[g * 32u + lane];
    }
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
  }
  if (lane == 0u) {
    y[static_cast<size_t>(tok) * n_rows + row] = acc;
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
    const float d = f16_bits_to_f32_dev(blk.d);
    const float dmin = f16_bits_to_f32_dev(blk.dmin);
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
    const float d = f16_bits_to_f32_dev(blk.d);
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
    const float d = f16_bits_to_f32_dev(blk.d);
    const float dmin = f16_bits_to_f32_dev(blk.dmin);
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
      y[idx] = x[idx] + f16_bits_to_f32_host(scale_f16[c]) * delta[idx];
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

// ---- Tensor Core WMMA (16x16x16 BF16->FP32) tiled F16 GEMM (BM=32, BN=64, BK=32) ----
namespace {

__global__ void h3_f16_gemm_wmma_kernel(const uint16_t* __restrict__ w_f16,
                                        const uint16_t* __restrict__ bias_f16,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        uint32_t m_tokens,
                                        uint32_t n_rows,
                                        uint32_t k_cols) {
  constexpr uint32_t kBM = 32u;
  constexpr uint32_t kBN = 64u;
  constexpr uint32_t kBK = 32u;
  constexpr uint32_t kStride = 40u;

  __shared__ alignas(16) __nv_bfloat16 s_x[kBM][kStride];
  __shared__ alignas(16) __nv_bfloat16 s_w[kBN][kStride];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t wm = warp_id >> 2;
  const uint32_t wn = warp_id & 3u;
  const uint32_t tok_base = blockIdx.y * kBM;
  const uint32_t row_base = blockIdx.x * kBN;
  if (tok_base >= m_tokens || row_base >= n_rows) return;

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc;
  nvcuda::wmma::fill_fragment(acc, 0.0f);

  for (uint32_t k_tile = 0; k_tile < k_cols; k_tile += kBK) {
    for (uint32_t idx = tid; idx < kBM * kBK; idx += 256u) {
      const uint32_t tm = idx >> 5;
      const uint32_t tk = idx & 31u;
      const uint32_t gt = tok_base + tm;
      const uint32_t gk = k_tile + tk;
      s_x[tm][tk] = (gt < m_tokens && gk < k_cols) ? __float2bfloat16(x[static_cast<size_t>(gt) * k_cols + gk])
                                                   : __float2bfloat16(0.0f);
    }
    for (uint32_t idx = tid; idx < kBN * kBK; idx += 256u) {
      const uint32_t rn = idx >> 5;
      const uint32_t tk = idx & 31u;
      const uint32_t gr = row_base + rn;
      const uint32_t gk = k_tile + tk;
      s_w[rn][tk] = (gr < n_rows && gk < k_cols)
                        ? __float2bfloat16(f16_bits_to_f32_dev(w_f16[static_cast<size_t>(gr) * k_cols + gk]))
                        : __float2bfloat16(0.0f);
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t ks = 0; ks < kBK; ks += 16u) {
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> fb;
      nvcuda::wmma::load_matrix_sync(fa, &s_x[wm * 16u][ks], kStride);
      nvcuda::wmma::load_matrix_sync(fb, &s_w[wn * 16u][ks], kStride);
      nvcuda::wmma::mma_sync(acc, fa, fb, acc);
    }
    __syncthreads();
  }

  __shared__ float s_out[8][256];
  nvcuda::wmma::store_matrix_sync(s_out[warp_id], acc, 16u, nvcuda::wmma::mem_row_major);
  __syncwarp();
  const uint32_t lane = tid & 31u;
  for (uint32_t idx = lane; idx < 256u; idx += 32u) {
    const uint32_t tm = wm * 16u + (idx >> 4);
    const uint32_t rn = wn * 16u + (idx & 15u);
    const uint32_t gt = tok_base + tm;
    const uint32_t gr = row_base + rn;
    if (gt < m_tokens && gr < n_rows) {
      const float bias = bias_f16 ? f16_bits_to_f32_dev(bias_f16[gr]) : 0.0f;
      y[static_cast<size_t>(gt) * n_rows + gr] = s_out[warp_id][idx] + bias;
    }
  }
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
  if (m_tokens >= 16u && k_cols >= 32u) {
    const dim3 grid(1u + (n_rows - 1u) / 64u, 1u + (m_tokens - 1u) / 32u, 1u);
    h3_f16_gemm_wmma_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        d_w_f16, d_bias_f16, d_x, d_y, m_tokens, n_rows, k_cols);
    return static_cast<int>(cudaGetLastError());
  }
  const uint32_t warps_per_block = 4u;
  const uint32_t threads = warps_per_block * 32u;
  const dim3 grid(1u + (n_rows - 1u) / warps_per_block, (m_tokens + 7u) / 8u, 1u);
  h3_f16_gemm_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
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
  const uint32_t warps_per_block = 4u;
  const uint32_t threads = warps_per_block * 32u;
  const dim3 grid(1u + (n_rows - 1u) / warps_per_block, m_tokens, 1u);
  h3_bf16_gemm_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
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
  const uint32_t warps_per_block = 4u;
  const uint32_t threads = warps_per_block * 32u;
  const dim3 grid(1u + (n_rows - 1u) / warps_per_block, m_tokens, 1u);
  h3_iq2xxs_gemm_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      d_w, d_x, d_y, m_tokens, n_rows, k_cols);
  return static_cast<int>(cudaGetLastError());
}

// ---- Tensor Core WMMA (16x16x16 BF16->FP32) tiled K-quant GEMMs (BM=64, BN=128, BK=32) ----
// Dequantizes each weight block ONCE per 64 tokens into smem (23 KiB total) and uses Tensor Cores.
namespace {

__global__ void h3_q2k_gemm_wmma_kernel(const BlockQ2K* __restrict__ w,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        uint32_t m_tokens,
                                        uint32_t n_rows,
                                        uint32_t k_cols) {
  // 8 warps (256 threads): 2 warp-rows (BM=64) x 4 warp-cols (BN=128), 2x2 WMMA tiles/warp.
  constexpr uint32_t kBM = 64u;
  constexpr uint32_t kBN = 128u;
  constexpr uint32_t kBK = 32u;
  constexpr uint32_t kStride = 40u;

  __shared__ alignas(16) __nv_bfloat16 s_x[kBM][kStride];
  __shared__ alignas(16) __nv_bfloat16 s_w[kBN][kStride];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t wm = warp_id >> 2;   // 0..1
  const uint32_t wn = warp_id & 3u;   // 0..3
  const uint32_t tok_base = blockIdx.y * kBM;
  const uint32_t row_base = blockIdx.x * kBN;
  if (tok_base >= m_tokens || row_base >= n_rows) return;

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[2][2];
  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 2; ++j)
      nvcuda::wmma::fill_fragment(acc[i][j], 0.0f);

  const uint32_t nb = k_cols / kQkK;
  // 256 threads: 2 threads per weight row across 128 rows (16 weights each).
  const uint32_t w_rn = tid >> 1;          // 0..127
  const uint32_t w_half = tid & 1u;        // 0 -> tk 0..15, 1 -> tk 16..31
  const uint32_t w_gr = row_base + w_rn;
  const bool w_valid = (w_gr < n_rows);
  const BlockQ2K* w_row_ptr = w_valid ? (w + static_cast<size_t>(w_gr) * nb) : nullptr;

  for (uint32_t b = 0; b < nb; ++b) {
    float d = 0.0f, dmin = 0.0f;
    const BlockQ2K* blk = w_valid ? (w_row_ptr + b) : nullptr;
    if (blk) {
      d = f16_bits_to_f32_dev(blk->d);
      dmin = f16_bits_to_f32_dev(blk->dmin);
    }
    const uint32_t k_super = b * kQkK;
    #pragma unroll
    for (uint32_t h = 0; h < 2u; ++h) {
      #pragma unroll
      for (uint32_t sh = 0; sh < 4u; ++sh) {
        const uint32_t k_tile = k_super + h * 128u + sh * 32u;

        // Cooperative load X [64, 32] F32 -> BF16 into s_x (8 elements/thread).
        #pragma unroll
        for (uint32_t idx = tid; idx < kBM * kBK; idx += 256u) {
          const uint32_t tm = idx >> 5;
          const uint32_t tk = idx & 31u;
          const uint32_t gt = tok_base + tm;
          s_x[tm][tk] = (gt < m_tokens) ? __float2bfloat16(x[static_cast<size_t>(gt) * k_cols + k_tile + tk])
                                        : __float2bfloat16(0.0f);
        }

        // Fast dequant W [128, 32]: 1 scale byte covers all 16 weights of this thread!
        if (blk) {
          const uint8_t sc_byte = blk->scales[h * 8u + sh * 2u + w_half];
          const float dl = d * static_cast<float>(sc_byte & 0x0Fu);
          const float ml = dmin * static_cast<float>(sc_byte >> 4);
          const uint32_t tk0 = w_half * 16u;
          const uint32_t shift = sh * 2u;
          #pragma unroll
          for (uint32_t t = 0; t < 16u; ++t) {
            const uint8_t qv = (blk->qs[h * 32u + tk0 + t] >> shift) & 0x03u;
            s_w[w_rn][tk0 + t] = __float2bfloat16(dl * static_cast<float>(qv) - ml);
          }
        } else {
          const uint32_t tk0 = w_half * 16u;
          #pragma unroll
          for (uint32_t t = 0; t < 16u; ++t) s_w[w_rn][tk0 + t] = __float2bfloat16(0.0f);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0; ks < kBK; ks += 16u) {
          nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa[2];
          nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> fb[2];
          nvcuda::wmma::load_matrix_sync(fa[0], &s_x[wm * 32u][ks], kStride);
          nvcuda::wmma::load_matrix_sync(fa[1], &s_x[wm * 32u + 16u][ks], kStride);
          nvcuda::wmma::load_matrix_sync(fb[0], &s_w[wn * 32u][ks], kStride);
          nvcuda::wmma::load_matrix_sync(fb[1], &s_w[wn * 32u + 16u][ks], kStride);
          nvcuda::wmma::mma_sync(acc[0][0], fa[0], fb[0], acc[0][0]);
          nvcuda::wmma::mma_sync(acc[0][1], fa[0], fb[1], acc[0][1]);
          nvcuda::wmma::mma_sync(acc[1][0], fa[1], fb[0], acc[1][0]);
          nvcuda::wmma::mma_sync(acc[1][1], fa[1], fb[1], acc[1][1]);
        }
        __syncthreads();
      }
    }
  }

  __shared__ float s_out[8][256];
  const uint32_t lane = tid & 31u;
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      nvcuda::wmma::store_matrix_sync(s_out[warp_id], acc[i][j], 16u, nvcuda::wmma::mem_row_major);
      __syncwarp();
      for (uint32_t idx = lane; idx < 256u; idx += 32u) {
        const uint32_t tm = wm * 32u + i * 16u + (idx >> 4);
        const uint32_t rn = wn * 32u + j * 16u + (idx & 15u);
        const uint32_t gt = tok_base + tm;
        const uint32_t gr = row_base + rn;
        if (gt < m_tokens && gr < n_rows) {
          y[static_cast<size_t>(gt) * n_rows + gr] = s_out[warp_id][idx];
        }
      }
      __syncwarp();
    }
  }
}

__global__ void h3_q3k_gemm_wmma_kernel(const BlockQ3K* __restrict__ w,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        uint32_t m_tokens,
                                        uint32_t n_rows,
                                        uint32_t k_cols) {
  constexpr uint32_t kBM = 64u;
  constexpr uint32_t kBN = 128u;
  constexpr uint32_t kBK = 32u;
  constexpr uint32_t kStride = 40u;

  __shared__ alignas(16) __nv_bfloat16 s_x[kBM][kStride];
  __shared__ alignas(16) __nv_bfloat16 s_w[kBN][kStride];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t wm = warp_id >> 2;
  const uint32_t wn = warp_id & 3u;
  const uint32_t tok_base = blockIdx.y * kBM;
  const uint32_t row_base = blockIdx.x * kBN;
  if (tok_base >= m_tokens || row_base >= n_rows) return;

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[2][2];
  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 2; ++j)
      nvcuda::wmma::fill_fragment(acc[i][j], 0.0f);

  const uint32_t nb = k_cols / kQkK;
  const uint32_t w_rn = tid >> 1;
  const uint32_t w_half = tid & 1u;
  const uint32_t w_gr = row_base + w_rn;
  const bool w_valid = (w_gr < n_rows);
  const BlockQ3K* w_row_ptr = w_valid ? (w + static_cast<size_t>(w_gr) * nb) : nullptr;

  for (uint32_t b = 0; b < nb; ++b) {
    float d = 0.0f;
    const BlockQ3K* blk = w_valid ? (w_row_ptr + b) : nullptr;
    if (blk) d = f16_bits_to_f32_dev(blk->d);
    const uint32_t k_super = b * kQkK;
    #pragma unroll
    for (uint32_t h = 0; h < 2u; ++h) {
      #pragma unroll
      for (uint32_t sh = 0; sh < 4u; ++sh) {
        const uint32_t k_tile = k_super + h * 128u + sh * 32u;

        #pragma unroll
        for (uint32_t idx = tid; idx < kBM * kBK; idx += 256u) {
          const uint32_t tm = idx >> 5;
          const uint32_t tk = idx & 31u;
          const uint32_t gt = tok_base + tm;
          s_x[tm][tk] = (gt < m_tokens) ? __float2bfloat16(x[static_cast<size_t>(gt) * k_cols + k_tile + tk])
                                        : __float2bfloat16(0.0f);
        }

        if (blk) {
          const uint32_t bit = h * 4u + sh;
          const uint8_t hbit = static_cast<uint8_t>(1u << bit);
          const int8_t sc = unpack_q3k_scale_h3(blk->scales, static_cast<int>(bit * 2u + w_half));
          const float ds = d * static_cast<float>(sc);
          const uint32_t tk0 = w_half * 16u;
          const uint32_t shift = sh * 2u;
          #pragma unroll
          for (uint32_t t = 0; t < 16u; ++t) {
            const uint8_t q2 = (blk->qs[h * 32u + tk0 + t] >> shift) & 0x03u;
            const int8_t q3 = static_cast<int8_t>(q2) - ((blk->hmask[tk0 + t] & hbit) ? 0 : 4);
            s_w[w_rn][tk0 + t] = __float2bfloat16(ds * static_cast<float>(q3));
          }
        } else {
          const uint32_t tk0 = w_half * 16u;
          #pragma unroll
          for (uint32_t t = 0; t < 16u; ++t) s_w[w_rn][tk0 + t] = __float2bfloat16(0.0f);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0; ks < kBK; ks += 16u) {
          nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa[2];
          nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> fb[2];
          nvcuda::wmma::load_matrix_sync(fa[0], &s_x[wm * 32u][ks], kStride);
          nvcuda::wmma::load_matrix_sync(fa[1], &s_x[wm * 32u + 16u][ks], kStride);
          nvcuda::wmma::load_matrix_sync(fb[0], &s_w[wn * 32u][ks], kStride);
          nvcuda::wmma::load_matrix_sync(fb[1], &s_w[wn * 32u + 16u][ks], kStride);
          nvcuda::wmma::mma_sync(acc[0][0], fa[0], fb[0], acc[0][0]);
          nvcuda::wmma::mma_sync(acc[0][1], fa[0], fb[1], acc[0][1]);
          nvcuda::wmma::mma_sync(acc[1][0], fa[1], fb[0], acc[1][0]);
          nvcuda::wmma::mma_sync(acc[1][1], fa[1], fb[1], acc[1][1]);
        }
        __syncthreads();
      }
    }
  }

  __shared__ float s_out[8][256];
  const uint32_t lane = tid & 31u;
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      nvcuda::wmma::store_matrix_sync(s_out[warp_id], acc[i][j], 16u, nvcuda::wmma::mem_row_major);
      __syncwarp();
      for (uint32_t idx = lane; idx < 256u; idx += 32u) {
        const uint32_t tm = wm * 32u + i * 16u + (idx >> 4);
        const uint32_t rn = wn * 32u + j * 16u + (idx & 15u);
        const uint32_t gt = tok_base + tm;
        const uint32_t gr = row_base + rn;
        if (gt < m_tokens && gr < n_rows) {
          y[static_cast<size_t>(gt) * n_rows + gr] = s_out[warp_id][idx];
        }
      }
      __syncwarp();
    }
  }
}

__global__ void h3_q4k_gemm_wmma_kernel(const BlockQ4K* __restrict__ w,
                                        const float* __restrict__ x,
                                        float* __restrict__ y,
                                        uint32_t m_tokens,
                                        uint32_t n_rows,
                                        uint32_t k_cols) {
  constexpr uint32_t kBM = 64u;
  constexpr uint32_t kBN = 128u;
  constexpr uint32_t kBK = 32u;
  constexpr uint32_t kStride = 40u;

  __shared__ alignas(16) __nv_bfloat16 s_x[kBM][kStride];
  __shared__ alignas(16) __nv_bfloat16 s_w[kBN][kStride];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t wm = warp_id >> 2;
  const uint32_t wn = warp_id & 3u;
  const uint32_t tok_base = blockIdx.y * kBM;
  const uint32_t row_base = blockIdx.x * kBN;
  if (tok_base >= m_tokens || row_base >= n_rows) return;

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc[2][2];
  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 2; ++j)
      nvcuda::wmma::fill_fragment(acc[i][j], 0.0f);

  const uint32_t nb = k_cols / kQkK;
  const uint32_t w_rn = tid >> 1;
  const uint32_t w_half = tid & 1u;
  const uint32_t w_gr = row_base + w_rn;
  const bool w_valid = (w_gr < n_rows);
  const BlockQ4K* w_row_ptr = w_valid ? (w + static_cast<size_t>(w_gr) * nb) : nullptr;

  for (uint32_t b = 0; b < nb; ++b) {
    float d = 0.0f, dmin = 0.0f;
    const BlockQ4K* blk = w_valid ? (w_row_ptr + b) : nullptr;
    if (blk) {
      d = f16_bits_to_f32_dev(blk->d);
      dmin = f16_bits_to_f32_dev(blk->dmin);
    }
    const uint32_t k_super = b * kQkK;
    #pragma unroll
    for (uint32_t g = 0; g < 8u; ++g) {
      const uint32_t k_tile = k_super + g * 32u;

      #pragma unroll
      for (uint32_t idx = tid; idx < kBM * kBK; idx += 256u) {
        const uint32_t tm = idx >> 5;
        const uint32_t tk = idx & 31u;
        const uint32_t gt = tok_base + tm;
        s_x[tm][tk] = (gt < m_tokens) ? __float2bfloat16(x[static_cast<size_t>(gt) * k_cols + k_tile + tk])
                                      : __float2bfloat16(0.0f);
      }

      if (blk) {
        uint8_t sc = 0, mn = 0;
        get_scale_min_q4k_dev(g, blk->scales, sc, mn);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(mn);
        const uint32_t tk0 = w_half * 16u;
        const uint32_t qb_base = (g >> 1) * 32u + tk0;
        const bool lo = ((g & 1u) == 0u);
        #pragma unroll
        for (uint32_t t = 0; t < 16u; ++t) {
          const uint8_t qbyte = blk->qs[qb_base + t];
          const uint8_t qval = lo ? (qbyte & 0x0Fu) : (qbyte >> 4);
          s_w[w_rn][tk0 + t] = __float2bfloat16(d1 * static_cast<float>(qval) - m1);
        }
      } else {
        const uint32_t tk0 = w_half * 16u;
        #pragma unroll
        for (uint32_t t = 0; t < 16u; ++t) s_w[w_rn][tk0 + t] = __float2bfloat16(0.0f);
      }
      __syncthreads();

      #pragma unroll
      for (uint32_t ks = 0; ks < kBK; ks += 16u) {
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa[2];
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> fb[2];
        nvcuda::wmma::load_matrix_sync(fa[0], &s_x[wm * 32u][ks], kStride);
        nvcuda::wmma::load_matrix_sync(fa[1], &s_x[wm * 32u + 16u][ks], kStride);
        nvcuda::wmma::load_matrix_sync(fb[0], &s_w[wn * 32u][ks], kStride);
        nvcuda::wmma::load_matrix_sync(fb[1], &s_w[wn * 32u + 16u][ks], kStride);
        nvcuda::wmma::mma_sync(acc[0][0], fa[0], fb[0], acc[0][0]);
        nvcuda::wmma::mma_sync(acc[0][1], fa[0], fb[1], acc[0][1]);
        nvcuda::wmma::mma_sync(acc[1][0], fa[1], fb[0], acc[1][0]);
        nvcuda::wmma::mma_sync(acc[1][1], fa[1], fb[1], acc[1][1]);
      }
      __syncthreads();
    }
  }

  __shared__ float s_out[8][256];
  const uint32_t lane = tid & 31u;
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      nvcuda::wmma::store_matrix_sync(s_out[warp_id], acc[i][j], 16u, nvcuda::wmma::mem_row_major);
      __syncwarp();
      for (uint32_t idx = lane; idx < 256u; idx += 32u) {
        const uint32_t tm = wm * 32u + i * 16u + (idx >> 4);
        const uint32_t rn = wn * 32u + j * 16u + (idx & 15u);
        const uint32_t gt = tok_base + tm;
        const uint32_t gr = row_base + rn;
        if (gt < m_tokens && gr < n_rows) {
          y[static_cast<size_t>(gt) * n_rows + gr] = s_out[warp_id][idx];
        }
      }
      __syncwarp();
    }
  }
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
  if (m_tokens >= 16u) {
    const dim3 grid(1u + (n_rows - 1u) / 128u, 1u + (m_tokens - 1u) / 64u, 1u);
    h3_q2k_gemm_wmma_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        d_w, d_x, d_y, m_tokens, n_rows, k_cols);
    return static_cast<int>(cudaGetLastError());
  }
  const uint32_t warps_per_block = 4u;
  const uint32_t threads = warps_per_block * 32u;
  const dim3 grid(1u + (n_rows - 1u) / warps_per_block, (m_tokens + 7u) / 8u, 1u);
  h3_q2k_gemm_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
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
  if (m_tokens >= 16u) {
    const dim3 grid(1u + (n_rows - 1u) / 128u, 1u + (m_tokens - 1u) / 64u, 1u);
    h3_q3k_gemm_wmma_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        d_w, d_x, d_y, m_tokens, n_rows, k_cols);
    return static_cast<int>(cudaGetLastError());
  }
  const uint32_t warps_per_block = 4u;
  const uint32_t threads = warps_per_block * 32u;
  const dim3 grid(1u + (n_rows - 1u) / warps_per_block, (m_tokens + 7u) / 8u, 1u);
  h3_q3k_gemm_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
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
  if (m_tokens >= 16u) {
    const dim3 grid(1u + (n_rows - 1u) / 128u, 1u + (m_tokens - 1u) / 64u, 1u);
    h3_q4k_gemm_wmma_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        d_w, d_x, d_y, m_tokens, n_rows, k_cols);
    return static_cast<int>(cudaGetLastError());
  }
  const uint32_t warps_per_block = 4u;
  const uint32_t threads = warps_per_block * 32u;
  const dim3 grid(1u + (n_rows - 1u) / warps_per_block, (m_tokens + 7u) / 8u, 1u);
  h3_q4k_gemm_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      d_w, d_x, d_y, m_tokens, n_rows, k_cols);
  return static_cast<int>(cudaGetLastError());
}

namespace {

__device__ __forceinline__ uint32_t h3_seg_mod_idx(uint32_t t, uint32_t aud_start, uint32_t txt_start, bool use_aud) {
  if (t < aud_start) return 0u;
  if (use_aud && t < txt_start) return 2u;
  return 1u;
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
    ss += v * v;
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, offset);
  __shared__ float warp_sums[8];
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  if (lane == 0u) warp_sums[warp] = ss;
  __syncthreads();
  if (warp == 0u) {
    const uint32_t nw = (blockDim.x + 31u) >> 5;
    float s = (lane < nw) ? warp_sums[lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, offset);
    if (lane == 0u) warp_sums[0] = rsqrtf(s / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = warp_sums[0];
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
      const float c = cosf(ang);
      const float s = sinf(ang);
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
  if (!d_x || !d_norm_w || !d_y || tokens == 0u || dim == 0u ||
      (d_mod && (shift_slot >= 6u || scale_slot >= 6u))) return -1;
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
    const float c = cosf(ang);
    const float s = sinf(ang);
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
      acc[t] += wv * x[static_cast<size_t>(tok_base + t) * k_cols + k];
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

__global__ void h3_add_bias_kernel(float* __restrict__ y,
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
  const uint64_t total = static_cast<uint64_t>(m_tokens) * n_rows;
  const uint64_t blocks = (total + 255ULL) / 256ULL;
  if (blocks > 2147483647ULL) return -1;
  h3_add_bias_kernel<<<static_cast<uint32_t>(blocks), 256u, 0, static_cast<cudaStream_t>(stream)>>>(
      d_y, d_bias, m_tokens, n_rows);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
