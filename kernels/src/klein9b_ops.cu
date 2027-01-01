// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/klein9b_ops.hpp"

#include <cmath>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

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

__host__ __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

__device__ __forceinline__ float fp16_to_f32_dev(uint16_t h) {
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

// ---- Q4_0 Warp-per-Row GEMV (1 block = 4 warps = 4 output rows, 0B shared mem) ----
__global__ void q4_0_gemv_f32_kernel(const BlockQ4_0* __restrict__ w,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     uint32_t rows,
                                     uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  if (row >= rows) return;

  const BlockQ4_0* row_ptr = w + static_cast<size_t>(row) * blocks_per_row;
  float acc = 0.0f;

  // Each lane handles 2 blocks per step (lane < 16 handles byte lane in block b,
  // lane >= 16 handles byte lane-16 in block b+1, or straightforward stride).
  for (uint32_t b = lane; b < blocks_per_row; b += 32u) {
    const BlockQ4_0& blk = row_ptr[b];
    const float d = fp16_to_f32_dev(blk.d);
    const float* xb = x + static_cast<size_t>(b) * kQk40;
    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint8_t qbyte = blk.qs[i];
      const float q0 = static_cast<float>(static_cast<int>(qbyte & 0x0Fu) - 8);
      const float q1 = static_cast<float>(static_cast<int>(qbyte >> 4) - 8);
      local_sum += q0 * xb[i] + q1 * xb[i + 16];
    }
    acc += d * local_sum;
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0) y[row] = acc;
}

// ---- Q4_0 Coalesced GEMV v2 (8 lanes/block -> 4 contiguous blocks/warp step, 0B smem) ----
__global__ void q4_0_gemv_coalesced_f32_kernel(const BlockQ4_0* __restrict__ w,
                                               const float* __restrict__ x,
                                               float* __restrict__ y,
                                               uint32_t rows,
                                               uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  if (row >= rows) return;

  const uint32_t sub = lane & 7u;     // 0..7 (each lane handles 2 packed bytes = 4 nibbles)
  const uint32_t b_off = lane >> 3;   // 0..3 (4 contiguous blocks per warp iteration)
  const BlockQ4_0* row_ptr = w + static_cast<size_t>(row) * blocks_per_row;
  float acc = 0.0f;

  for (uint32_t b_base = 0; b_base < blocks_per_row; b_base += 4u) {
    const uint32_t b = b_base + b_off;
    if (b < blocks_per_row) {
      const BlockQ4_0& blk = row_ptr[b];
      const float d = fp16_to_f32_dev(blk.d);
      const float* xb = x + static_cast<size_t>(b) * kQk40;
      const uint8_t qbyte0 = blk.qs[sub * 2u];
      const uint8_t qbyte1 = blk.qs[sub * 2u + 1u];

      const float w0_lo = static_cast<float>(static_cast<int>(qbyte0 & 0x0Fu) - 8);
      const float w1_lo = static_cast<float>(static_cast<int>(qbyte1 & 0x0Fu) - 8);
      const float w0_hi = static_cast<float>(static_cast<int>(qbyte0 >> 4) - 8);
      const float w1_hi = static_cast<float>(static_cast<int>(qbyte1 >> 4) - 8);

      const float s = w0_lo * xb[sub * 2u] +
                      w1_lo * xb[sub * 2u + 1u] +
                      w0_hi * xb[sub * 2u + 16u] +
                      w1_hi * xb[sub * 2u + 17u];
      acc += d * s;
    }
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0) y[row] = acc;
}

// ---- Q4_0 Batched DiT GEMM (y[M, N] = x[M, K] * W[N, K]^T) ----
// 1 warp computes 1 output row x 8 tokens (weights loaded & dequantized once per 8 tokens).
__global__ void q4_0_gemm_f32_kernel(const BlockQ4_0* __restrict__ w,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     uint32_t m_tokens,
                                     uint32_t n_rows,
                                     uint32_t k_cols,
                                     uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  const uint32_t m_base = blockIdx.y * 8u;
  if (row >= n_rows || m_base >= m_tokens) return;

  const uint32_t sub = lane & 7u;
  const uint32_t b_off = lane >> 3;
  const BlockQ4_0* row_ptr = w + static_cast<size_t>(row) * blocks_per_row;
  const uint32_t valid_m = (m_tokens - m_base < 8u) ? (m_tokens - m_base) : 8u;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (uint32_t b_base = 0; b_base < blocks_per_row; b_base += 4u) {
    const uint32_t b = b_base + b_off;
    if (b < blocks_per_row) {
      const BlockQ4_0& blk = row_ptr[b];
      const float d = fp16_to_f32_dev(blk.d);
      const uint8_t qbyte0 = blk.qs[sub * 2u];
      const uint8_t qbyte1 = blk.qs[sub * 2u + 1u];

      const float w0_lo = d * static_cast<float>(static_cast<int>(qbyte0 & 0x0Fu) - 8);
      const float w1_lo = d * static_cast<float>(static_cast<int>(qbyte1 & 0x0Fu) - 8);
      const float w0_hi = d * static_cast<float>(static_cast<int>(qbyte0 >> 4) - 8);
      const float w1_hi = d * static_cast<float>(static_cast<int>(qbyte1 >> 4) - 8);

      const uint32_t k_off = b * kQk40 + sub * 2u;
      if (valid_m == 8u) {
        #pragma unroll
        for (int tm = 0; tm < 8; ++tm) {
          const float* xm = x + static_cast<size_t>(m_base + tm) * k_cols + k_off;
          acc[tm] += w0_lo * xm[0] + w1_lo * xm[1] + w0_hi * xm[16] + w1_hi * xm[17];
        }
      } else {
        #pragma unroll
        for (int tm = 0; tm < 8; ++tm) {
          if (static_cast<uint32_t>(tm) < valid_m) {
            const float* xm = x + static_cast<size_t>(m_base + tm) * k_cols + k_off;
            acc[tm] += w0_lo * xm[0] + w1_lo * xm[1] + w0_hi * xm[16] + w1_hi * xm[17];
          }
        }
      }
    }
  }

  #pragma unroll
  for (int tm = 0; tm < 8; ++tm) {
    const float sum = warp_reduce_sum(acc[tm]);
    if (lane == 0 && static_cast<uint32_t>(tm) < valid_m) {
      y[static_cast<size_t>(m_base + tm) * n_rows + row] = sum;
    }
  }
}

// ---- Fused AdaLN Modulation: y = (x - mean) / sqrt(var + eps) * (1 + scale) + shift ----
__global__ void adaln_modulate_f32_kernel(const float* __restrict__ x,
                                          const float* __restrict__ shift,
                                          const float* __restrict__ scale,
                                          float* __restrict__ y,
                                          uint32_t dim,
                                          float eps) {
  const uint32_t row = blockIdx.x;
  const float* xr = x + static_cast<size_t>(row) * dim;
  float* yr = y + static_cast<size_t>(row) * dim;

  float local_sum = 0.0f;
  for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    local_sum += xr[c];
  }

  local_sum = warp_reduce_sum(local_sum);
  __shared__ float smem_sum[32];
  __shared__ float smem_var[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) smem_sum[warp] = local_sum;
  __syncthreads();

  const int num_warps = (blockDim.x + 31) >> 5;
  if (warp == 0) {
    float total_sum = (threadIdx.x < num_warps) ? smem_sum[threadIdx.x] : 0.0f;
    total_sum = warp_reduce_sum(total_sum);
    if (lane == 0) smem_sum[0] = total_sum / static_cast<float>(dim);
  }
  __syncthreads();

  const float mean = smem_sum[0];
  float local_sq = 0.0f;
  for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    const float diff = xr[c] - mean;
    local_sq += diff * diff;
  }
  local_sq = warp_reduce_sum(local_sq);
  if (lane == 0) smem_var[warp] = local_sq;
  __syncthreads();

  if (warp == 0) {
    float total_sq = (threadIdx.x < num_warps) ? smem_var[threadIdx.x] : 0.0f;
    total_sq = warp_reduce_sum(total_sq);
    if (lane == 0) smem_var[0] = rsqrtf(total_sq / static_cast<float>(dim) + eps);
  }
  __syncthreads();

  const float inv_std = smem_var[0];
  for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    const float norm = (xr[c] - mean) * inv_std;
    yr[c] = norm * (1.0f + scale[c]) + shift[c];
  }
}

// ---- QK-RMSNorm with BF16 scale (head_dim=128, 1 warp per head vector, 8 warps/block) ----
__global__ void qk_rmsnorm_bf16scale_f32_kernel(const float* __restrict__ x,
                                                const uint16_t* __restrict__ bf16_scale,
                                                float* __restrict__ y,
                                                uint32_t heads_total,
                                                uint32_t head_dim,
                                                float eps) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t h = blockIdx.x * 8u + warp_in_block;
  if (h >= heads_total) return;

  const float* xh = x + static_cast<size_t>(h) * head_dim;
  float* yh = y + static_cast<size_t>(h) * head_dim;

  float ss = 0.0f;
  for (uint32_t c = lane; c < head_dim; c += 32u) {
    const float v = xh[c];
    ss += v * v;
  }
  ss = warp_reduce_sum(ss);
  const float inv_rms = rsqrtf(__shfl_sync(0xffffffffu, ss, 0) / static_cast<float>(head_dim) + eps);

  for (uint32_t c = lane; c < head_dim; c += 32u) {
    yh[c] = xh[c] * inv_rms * bf16_to_f32(bf16_scale[c]);
  }
}

// ---- RoPE Apply (interleaved pairs [2i, 2i+1], cos/sin table [tokens, head_dim/2]) ----
// 2D grid: blockIdx.y = token, blockIdx.x covers (heads * half_dim) pairs (no 64-bit div).
__global__ void rope_apply_f32_kernel(const float* __restrict__ x,
                                      const float* __restrict__ cos_tab,
                                      const float* __restrict__ sin_tab,
                                      float* __restrict__ y,
                                      uint32_t heads,
                                      uint32_t half_dim,
                                      uint32_t head_dim) {
  const uint32_t tok = blockIdx.y;
  const uint32_t hp = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total_hp = heads * half_dim;
  if (hp >= total_hp) return;

  const uint32_t head = hp / half_dim;
  const uint32_t pair = hp - head * half_dim;

  const float c = cos_tab[static_cast<size_t>(tok) * half_dim + pair];
  const float s = sin_tab[static_cast<size_t>(tok) * half_dim + pair];

  const size_t base = (static_cast<size_t>(tok) * heads + head) * head_dim + static_cast<size_t>(pair) * 2u;
  const float x0 = x[base];
  const float x1 = x[base + 1];
  y[base] = x0 * c - x1 * s;
  y[base + 1] = x0 * s + x1 * c;
}

// ---- Fused SwiGLU (silu(gate) * up), float4 vectorized when aligned ----
__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

__global__ void swiglu_fused_f32_vec4_kernel(const float4* __restrict__ gate,
                                             const float4* __restrict__ up,
                                             float4* __restrict__ y,
                                             uint64_t count4) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count4) return;
  const float4 g = gate[idx];
  const float4 u = up[idx];
  y[idx] = make_float4(silu_f32(g.x) * u.x,
                       silu_f32(g.y) * u.y,
                       silu_f32(g.z) * u.z,
                       silu_f32(g.w) * u.w);
}

__global__ void swiglu_fused_f32_scalar_kernel(const float* __restrict__ gate,
                                               const float* __restrict__ up,
                                               float* __restrict__ y,
                                               uint64_t count) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  y[idx] = silu_f32(gate[idx]) * up[idx];
}

// ---- Non-causal online-softmax SDPA (layout [seq_len, heads, head_dim]) ----
// 4 warps per block share the same head (blockIdx.y) and collaboratively tile K/V in smem (4x fewer L2 reads).
__global__ void sdpa_noncausal_f32_kernel(const float* __restrict__ q,
                                          const float* __restrict__ k,
                                          const float* __restrict__ v,
                                          float* __restrict__ out,
                                          uint32_t seq_len,
                                          uint32_t heads,
                                          uint32_t head_dim,
                                          float scale) {
  constexpr uint32_t kWarps = 4u;
  constexpr uint32_t kTile = 16u;
  __shared__ float s_k[kTile][128];
  __shared__ float s_v[kTile][128];

  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t head = blockIdx.y;
  const uint32_t q_tok = blockIdx.x * kWarps + warp_in_block;
  const bool valid_q = (q_tok < seq_len);
  const size_t q_base = (static_cast<size_t>(q_tok) * heads + head) * head_dim;

  float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (valid_q) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t d = lane + static_cast<uint32_t>(i) * 32u;
      if (d < head_dim) q_reg[i] = q[q_base + d] * scale;
    }
  }

  float m_i = -1e30f;
  float l_i = 0.0f;

  for (uint32_t tile_start = 0; tile_start < seq_len; tile_start += kTile) {
    const uint32_t tile_len = min(kTile, seq_len - tile_start);
    // All 128 threads cooperate to load K/V tile for this head into shared memory.
    for (uint32_t idx = threadIdx.x; idx < tile_len * 128u; idx += blockDim.x) {
      const uint32_t kt_local = idx >> 7;
      const uint32_t d = idx & 127u;
      if (d < head_dim) {
        const size_t kv_base = (static_cast<size_t>(tile_start + kt_local) * heads + head) * head_dim;
        s_k[kt_local][d] = k[kv_base + d];
        s_v[kt_local][d] = v[kv_base + d];
      }
    }
    __syncthreads();

    if (valid_q) {
      for (uint32_t kt_local = 0; kt_local < tile_len; ++kt_local) {
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t d = lane + static_cast<uint32_t>(i) * 32u;
          if (d < head_dim) dot += q_reg[i] * s_k[kt_local][d];
        }
        dot = warp_reduce_sum(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0);

        const float m_new = fmaxf(m_i, dot);
        const float alpha = __expf(m_i - m_new);
        const float beta = __expf(dot - m_new);
        l_i = l_i * alpha + beta;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t d = lane + static_cast<uint32_t>(i) * 32u;
          if (d < head_dim) {
            o_reg[i] = o_reg[i] * alpha + beta * s_v[kt_local][d];
          }
        }
        m_i = m_new;
      }
    }
    __syncthreads();
  }

  if (valid_q) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t d = lane + static_cast<uint32_t>(i) * 32u;
      if (d < head_dim) {
        out[q_base + d] = o_reg[i] * inv_l;
      }
    }
  }
}

} // namespace

// ---- CPU FP32 Golden References ----

void q4_0_gemv_ref_f32(const BlockQ4_0* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept {
  const uint32_t bpr = cols / kQk40;
  for (uint32_t r = 0; r < rows; ++r) {
    double acc = 0.0;
    const BlockQ4_0* row_ptr = w + static_cast<size_t>(r) * bpr;
    for (uint32_t b = 0; b < bpr; ++b) {
      const float d = fp16_to_f32_host(row_ptr[b].d);
      const float* xb = x + static_cast<size_t>(b) * kQk40;
      for (int i = 0; i < 16; ++i) {
        const uint8_t qbyte = row_ptr[b].qs[i];
        const float q0 = static_cast<float>(static_cast<int>(qbyte & 0x0Fu) - 8);
        const float q1 = static_cast<float>(static_cast<int>(qbyte >> 4) - 8);
        acc += static_cast<double>(d * q0) * static_cast<double>(xb[i]);
        acc += static_cast<double>(d * q1) * static_cast<double>(xb[i + 16]);
      }
    }
    y[r] = static_cast<float>(acc);
  }
}

void q4_0_gemm_ref_f32(const BlockQ4_0* w, const float* x, float* y,
                       uint32_t m_tokens, uint32_t n_rows, uint32_t k_cols) noexcept {
  for (uint32_t m = 0; m < m_tokens; ++m) {
    q4_0_gemv_ref_f32(w, x + static_cast<size_t>(m) * k_cols,
                      y + static_cast<size_t>(m) * n_rows, n_rows, k_cols);
  }
}

void adaln_modulate_ref_f32(const float* x, const float* shift, const float* scale, float* y,
                            uint32_t rows, uint32_t dim, float eps) noexcept {
  for (uint32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* yr = y + static_cast<size_t>(r) * dim;
    double sum = 0.0;
    for (uint32_t c = 0; c < dim; ++c) sum += static_cast<double>(xr[c]);
    const double mean = sum / static_cast<double>(dim);
    double var_sum = 0.0;
    for (uint32_t c = 0; c < dim; ++c) {
      const double diff = static_cast<double>(xr[c]) - mean;
      var_sum += diff * diff;
    }
    const float inv_std = 1.0f / std::sqrt(static_cast<float>(var_sum / static_cast<double>(dim)) + eps);
    for (uint32_t c = 0; c < dim; ++c) {
      const float norm = (xr[c] - static_cast<float>(mean)) * inv_std;
      yr[c] = norm * (1.0f + scale[c]) + shift[c];
    }
  }
}

void qk_rmsnorm_bf16scale_ref_f32(const float* x, const uint16_t* bf16_scale, float* y,
                                  uint32_t heads_total, uint32_t head_dim, float eps) noexcept {
  for (uint32_t h = 0; h < heads_total; ++h) {
    const float* xh = x + static_cast<size_t>(h) * head_dim;
    float* yh = y + static_cast<size_t>(h) * head_dim;
    double ss = 0.0;
    for (uint32_t c = 0; c < head_dim; ++c) ss += static_cast<double>(xh[c]) * static_cast<double>(xh[c]);
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / head_dim) + eps);
    for (uint32_t c = 0; c < head_dim; ++c) {
      yh[c] = xh[c] * inv_rms * bf16_to_f32(bf16_scale[c]);
    }
  }
}

void rope_apply_ref_f32(const float* x, const float* cos_tab, const float* sin_tab, float* y,
                        uint32_t tokens, uint32_t heads, uint32_t head_dim) noexcept {
  const uint32_t half_dim = head_dim >> 1;
  for (uint32_t t = 0; t < tokens; ++t) {
    for (uint32_t h = 0; h < heads; ++h) {
      const size_t base = (static_cast<size_t>(t) * heads + h) * head_dim;
      const size_t tab_base = static_cast<size_t>(t) * half_dim;
      for (uint32_t p = 0; p < half_dim; ++p) {
        const float x0 = x[base + 2 * p];
        const float x1 = x[base + 2 * p + 1];
        const float c = cos_tab[tab_base + p];
        const float s = sin_tab[tab_base + p];
        y[base + 2 * p] = x0 * c - x1 * s;
        y[base + 2 * p + 1] = x0 * s + x1 * c;
      }
    }
  }
}

void swiglu_fused_ref_f32(const float* gate, const float* up, float* y, uint64_t count) noexcept {
  for (uint64_t i = 0; i < count; ++i) {
    const float g = gate[i];
    const float s = g / (1.0f + std::exp(-g));
    y[i] = s * up[i];
  }
}

void sdpa_noncausal_ref_f32(const float* q, const float* k, const float* v, float* out,
                            uint32_t seq_len, uint32_t heads, uint32_t head_dim,
                            float scale) noexcept {
  for (uint32_t qt = 0; qt < seq_len; ++qt) {
    for (uint32_t h = 0; h < heads; ++h) {
      const size_t q_base = (static_cast<size_t>(qt) * heads + h) * head_dim;
      double m_i = -1e30;
      double l_i = 0.0;
      for (uint32_t d = 0; d < head_dim; ++d) out[q_base + d] = 0.0f;
      for (uint32_t kt = 0; kt < seq_len; ++kt) {
        const size_t kv_base = (static_cast<size_t>(kt) * heads + h) * head_dim;
        double dot = 0.0;
        for (uint32_t d = 0; d < head_dim; ++d) {
          dot += static_cast<double>(q[q_base + d]) * static_cast<double>(k[kv_base + d]);
        }
        dot *= static_cast<double>(scale);
        const double m_new = (dot > m_i) ? dot : m_i;
        const double alpha = std::exp(m_i - m_new);
        const double beta = std::exp(dot - m_new);
        l_i = l_i * alpha + beta;
        for (uint32_t d = 0; d < head_dim; ++d) {
          out[q_base + d] = static_cast<float>(static_cast<double>(out[q_base + d]) * alpha +
                                               beta * static_cast<double>(v[kv_base + d]));
        }
        m_i = m_new;
      }
      const double inv_l = (l_i > 0.0) ? (1.0 / l_i) : 0.0;
      for (uint32_t d = 0; d < head_dim; ++d) {
        out[q_base + d] = static_cast<float>(static_cast<double>(out[q_base + d]) * inv_l);
      }
    }
  }
}

// ---- CUDA Launchers ----

int launch_q4_0_gemv_f32(const BlockQ4_0* d_w, const float* d_x, float* d_y,
                         uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % kQk40) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = (rows + 3u) / 4u;
  q4_0_gemv_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(d_w, d_x, d_y, rows, cols / kQk40);
  return static_cast<int>(cudaGetLastError());
}

int launch_q4_0_gemv_coalesced_f32(const BlockQ4_0* d_w, const float* d_x, float* d_y,
                                   uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % kQk40) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = (rows + 3u) / 4u;
  q4_0_gemv_coalesced_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      d_w, d_x, d_y, rows, cols / kQk40);
  return static_cast<int>(cudaGetLastError());
}

// ---- Q4_0 BF16 WMMA Tensor Core GEMM (y[M, N] = x[M, K] * W[N, K]^T) ----
// Tile: BM=64, BN=128, BK=32 (matches kQk40=32 exactly -> 1 BlockQ4_0 per row per K-tile).
// 8 warps (256 threads), 2x4 warp layout, each warp computes 2x2 WMMA 16x16x16 tiles.
__global__ void q4_0_gemm_wmma_bf16_kernel(const BlockQ4_0* __restrict__ w,
                                           const float* __restrict__ x,
                                           float* __restrict__ y,
                                           uint32_t m_tokens,
                                           uint32_t n_rows,
                                           uint32_t k_cols,
                                           uint32_t blocks_per_row) {
#if __CUDA_ARCH__ >= 800
  constexpr uint32_t kBM = 64u;
  constexpr uint32_t kBN = 128u;
  constexpr uint32_t kBK = 32u;
  constexpr uint32_t kStride = 40u; // +8 BF16 padding for 16B alignment & reduced bank conflicts

  __shared__ alignas(16) __nv_bfloat16 s_x[kBM][kStride];
  __shared__ alignas(16) __nv_bfloat16 s_w[kBN][kStride];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t wm = warp_id >> 2; // 0..1 (32 rows each)
  const uint32_t wn = warp_id & 3u; // 0..3 (32 cols each)

  const uint32_t m_base = blockIdx.y * kBM;
  const uint32_t n_base = blockIdx.x * kBN;

  using namespace nvcuda::wmma;
  fragment<accumulator, 16, 16, 16, float> c_frag[2][2];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      fill_fragment(c_frag[mi][ni], 0.0f);
    }
  }

  // Thread mapping for s_w: 256 threads / 128 rows = 2 threads per Q4_0 block.
  const uint32_t w_n_local = tid >> 1;
  const uint32_t w_half = tid & 1u;
  const uint32_t w_n_global = n_base + w_n_local;
  const BlockQ4_0* w_row_ptr = (w_n_global < n_rows)
                                   ? (w + static_cast<size_t>(w_n_global) * blocks_per_row)
                                   : nullptr;

  for (uint32_t b = 0; b < blocks_per_row; ++b) {
    const uint32_t k_base = b * kBK;

    // Cooperative load of x[m_base..m_base+63, k_base..k_base+31] -> s_x (8 elems/thread)
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
      const uint32_t idx = tid + i * 256u;
      const uint32_t ml = idx >> 5;   // 0..63
      const uint32_t kl = idx & 31u;  // 0..31
      const uint32_t mg = m_base + ml;
      const float val = (mg < m_tokens) ? x[static_cast<size_t>(mg) * k_cols + k_base + kl] : 0.0f;
      s_x[ml][kl] = __float2bfloat16(val);
    }

    // Cooperative dequant of W[n_base..n_base+127, b] -> s_w (16 nibbles/thread via pointer)
    if (w_row_ptr) {
      const BlockQ4_0* blk = w_row_ptr + b;
      const float d = fp16_to_f32_dev(blk->d);
      const uint32_t byte_base = w_half * 8u;
      #pragma unroll
      for (uint32_t i = 0; i < 8u; ++i) {
        const uint8_t qbyte = blk->qs[byte_base + i];
        const float q0 = static_cast<float>(static_cast<int>(qbyte & 0x0Fu) - 8) * d;
        const float q1 = static_cast<float>(static_cast<int>(qbyte >> 4) - 8) * d;
        s_w[w_n_local][byte_base + i] = __float2bfloat16(q0);
        s_w[w_n_local][byte_base + i + 16u] = __float2bfloat16(q1);
      }
    } else {
      const uint32_t byte_base = w_half * 8u;
      const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
      #pragma unroll
      for (uint32_t i = 0; i < 8u; ++i) {
        s_w[w_n_local][byte_base + i] = zero_bf16;
        s_w[w_n_local][byte_base + i + 16u] = zero_bf16;
      }
    }

    __syncthreads();

    // Two K-steps of 16 across BK=32
    #pragma unroll
    for (uint32_t ks = 0; ks < 2u; ++ks) {
      const uint32_t k_off = ks * 16u;
      fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> a_frag[2];
      fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> b_frag[2];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        load_matrix_sync(a_frag[mi], &s_x[wm * 32u + mi * 16u][k_off], kStride);
      }
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        load_matrix_sync(b_frag[ni], &s_w[wn * 32u + ni * 16u][k_off], kStride);
      }
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          mma_sync(c_frag[mi][ni], a_frag[mi], b_frag[ni], c_frag[mi][ni]);
        }
      }
    }

    __syncthreads();
  }

  // Reuse s_w (10240 B >= 8 * 256 * 4 B = 8192 B) for coalesced, bounds-checked FP32 store.
  float* s_out = reinterpret_cast<float*>(s_w);
  float* my_out = s_out + warp_id * 256u;
  const uint32_t lane = tid & 31u;

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      store_matrix_sync(my_out, c_frag[mi][ni], 16u, mem_row_major);
      __syncwarp();
      const uint32_t gm0 = m_base + wm * 32u + mi * 16u;
      const uint32_t gn0 = n_base + wn * 32u + ni * 16u;
      #pragma unroll
      for (uint32_t e = lane; e < 256u; e += 32u) {
        const uint32_t rm = e >> 4;
        const uint32_t rn = e & 15u;
        const uint32_t gm = gm0 + rm;
        const uint32_t gn = gn0 + rn;
        if (gm < m_tokens && gn < n_rows) {
          y[static_cast<size_t>(gm) * n_rows + gn] = my_out[e];
        }
      }
      __syncwarp();
    }
  }
#endif
}

int launch_q4_0_gemm_f32(const BlockQ4_0* d_w, const float* d_x, float* d_y,
                         uint32_t m_tokens, uint32_t n_rows, uint32_t k_cols,
                         void* stream) noexcept {
  if (!d_w || !d_x || !d_y || m_tokens == 0 || n_rows == 0 || k_cols == 0 || (k_cols % kQk40) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (m_tokens >= 16u) {
    int dev = 0;
    int major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        major >= 8) {
      const dim3 grid(1u + (n_rows - 1u) / 128u, 1u + (m_tokens - 1u) / 64u);
      q4_0_gemm_wmma_bf16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
          d_w, d_x, d_y, m_tokens, n_rows, k_cols, k_cols / kQk40);
      return static_cast<int>(cudaGetLastError());
    }
  }
  const dim3 grid((n_rows + 3u) / 4u, (m_tokens + 7u) / 8u);
  q4_0_gemm_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      d_w, d_x, d_y, m_tokens, n_rows, k_cols, k_cols / kQk40);
  return static_cast<int>(cudaGetLastError());
}

int launch_adaln_modulate_f32(const float* d_x, const float* d_shift, const float* d_scale, float* d_y,
                              uint32_t rows, uint32_t dim, float eps, void* stream) noexcept {
  if (!d_x || !d_shift || !d_scale || !d_y || rows == 0 || dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  adaln_modulate_f32_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_x, d_shift, d_scale, d_y, dim, eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_qk_rmsnorm_bf16scale_f32(const float* d_x, const uint16_t* d_bf16_scale, float* d_y,
                                    uint32_t heads_total, uint32_t head_dim, float eps,
                                    void* stream) noexcept {
  if (!d_x || !d_bf16_scale || !d_y || heads_total == 0 || head_dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = (heads_total + 7u) / 8u;
  qk_rmsnorm_bf16scale_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_x, d_bf16_scale, d_y, heads_total, head_dim, eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_rope_apply_f32(const float* d_x, const float* d_cos_tab, const float* d_sin_tab, float* d_y,
                          uint32_t tokens, uint32_t heads, uint32_t head_dim, void* stream) noexcept {
  if (!d_x || !d_cos_tab || !d_sin_tab || !d_y || tokens == 0 || tokens > 65535u || heads == 0 ||
      head_dim == 0 || (head_dim & 1u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t half_dim = head_dim >> 1;
  const uint32_t total_hp = heads * half_dim;
  const dim3 grid((total_hp + 255u) / 256u, tokens);
  rope_apply_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_x, d_cos_tab, d_sin_tab, d_y, heads, half_dim, head_dim);
  return static_cast<int>(cudaGetLastError());
}

int launch_swiglu_fused_f32(const float* d_gate, const float* d_up, float* d_y,
                            uint64_t count, void* stream) noexcept {
  if (!d_gate || !d_up || !d_y || count == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uintptr_t align_mask = 15u;
  const bool aligned = ((reinterpret_cast<uintptr_t>(d_gate) & align_mask) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(d_up) & align_mask) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(d_y) & align_mask) == 0u);
  if (aligned && (count % 4ULL) == 0ULL) {
    const uint64_t count4 = count >> 2;
    const uint32_t blocks = static_cast<uint32_t>((count4 + 255ULL) / 256ULL);
    swiglu_fused_f32_vec4_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(d_gate),
        reinterpret_cast<const float4*>(d_up),
        reinterpret_cast<float4*>(d_y),
        count4);
  } else {
    const uint32_t blocks = static_cast<uint32_t>((count + 255ULL) / 256ULL);
    swiglu_fused_f32_scalar_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_gate, d_up, d_y, count);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_sdpa_noncausal_f32(const float* d_q, const float* d_k, const float* d_v, float* d_out,
                              uint32_t seq_len, uint32_t heads, uint32_t head_dim,
                              float scale, void* stream) noexcept {
  if (!d_q || !d_k || !d_v || !d_out || seq_len == 0 || heads == 0 ||
      head_dim == 0 || head_dim > 128u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid((seq_len + 3u) / 4u, heads);
  sdpa_noncausal_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      d_q, d_k, d_v, d_out, seq_len, heads, head_dim, scale);
  return static_cast<int>(cudaGetLastError());
}

// ---- BF16 Weight Linear (GEMV/GEMM) ----
__global__ void bf16_gemm_scalar_f32_kernel(const uint16_t* __restrict__ w_bf16,
                                            const float* __restrict__ x,
                                            float* __restrict__ y,
                                            uint32_t m_tokens,
                                            uint32_t n_rows,
                                            uint32_t k_cols) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  const uint32_t tok = blockIdx.y;
  if (row >= n_rows || tok >= m_tokens) return;

  const uint16_t* w_row = w_bf16 + static_cast<size_t>(row) * k_cols;
  const float* x_row = x + static_cast<size_t>(tok) * k_cols;
  float acc = 0.0f;
  for (uint32_t k = lane; k < k_cols; k += 32u) {
    acc += bf16_to_f32(w_row[k]) * x_row[k];
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) {
    y[static_cast<size_t>(tok) * n_rows + row] = acc;
  }
}

__global__ void bf16_gemm_wmma_f32_kernel(const uint16_t* __restrict__ w_bf16,
                                          const float* __restrict__ x,
                                          float* __restrict__ y,
                                          uint32_t m_tokens,
                                          uint32_t n_rows,
                                          uint32_t k_cols) {
#if __CUDA_ARCH__ >= 800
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
  const uint32_t m_base = blockIdx.y * kBM;
  const uint32_t n_base = blockIdx.x * kBN;

  using namespace nvcuda::wmma;
  fragment<accumulator, 16, 16, 16, float> c_frag[2][2];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      fill_fragment(c_frag[mi][ni], 0.0f);
    }
  }

  const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
  for (uint32_t k_base = 0; k_base < k_cols; k_base += kBK) {
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
      const uint32_t idx = tid + i * 256u;
      const uint32_t ml = idx >> 5;
      const uint32_t kl = idx & 31u;
      const uint32_t mg = m_base + ml;
      const uint32_t kg = k_base + kl;
      s_x[ml][kl] = (mg < m_tokens && kg < k_cols)
                        ? __float2bfloat16(x[static_cast<size_t>(mg) * k_cols + kg])
                        : zero_bf16;
    }
    #pragma unroll
    for (uint32_t i = 0; i < 16u; ++i) {
      const uint32_t idx = tid + i * 256u;
      const uint32_t nl = idx >> 5;
      const uint32_t kl = idx & 31u;
      const uint32_t ng = n_base + nl;
      const uint32_t kg = k_base + kl;
      if (ng < n_rows && kg < k_cols) {
        s_w[nl][kl] = __ushort_as_bfloat16(w_bf16[static_cast<size_t>(ng) * k_cols + kg]);
      } else {
        s_w[nl][kl] = zero_bf16;
      }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t ks = 0; ks < 2u; ++ks) {
      const uint32_t k_off = ks * 16u;
      fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> a_frag[2];
      fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> b_frag[2];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) load_matrix_sync(a_frag[mi], &s_x[wm * 32u + mi * 16u][k_off], kStride);
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) load_matrix_sync(b_frag[ni], &s_w[wn * 32u + ni * 16u][k_off], kStride);
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          mma_sync(c_frag[mi][ni], a_frag[mi], b_frag[ni], c_frag[mi][ni]);
        }
      }
    }
    __syncthreads();
  }

  float* s_out = reinterpret_cast<float*>(s_w);
  float* my_out = s_out + warp_id * 256u;
  const uint32_t lane = tid & 31u;
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      store_matrix_sync(my_out, c_frag[mi][ni], 16u, mem_row_major);
      __syncwarp();
      const uint32_t gm0 = m_base + wm * 32u + mi * 16u;
      const uint32_t gn0 = n_base + wn * 32u + ni * 16u;
      #pragma unroll
      for (uint32_t e = lane; e < 256u; e += 32u) {
        const uint32_t gm = gm0 + (e >> 4);
        const uint32_t gn = gn0 + (e & 15u);
        if (gm < m_tokens && gn < n_rows) {
          y[static_cast<size_t>(gm) * n_rows + gn] = my_out[e];
        }
      }
      __syncwarp();
    }
  }
#endif
}

__global__ void gated_residual_add_f32_kernel(float* __restrict__ dst,
                                              const float* __restrict__ src,
                                              const float* __restrict__ gate,
                                              uint64_t total,
                                              uint32_t dim) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  dst[idx] += gate[idx % dim] * src[idx];
}

__global__ void qkv_unpack_f32_kernel(const float* __restrict__ src,
                                      float* __restrict__ q_dst,
                                      float* __restrict__ k_dst,
                                      float* __restrict__ v_dst,
                                      uint64_t total,
                                      uint32_t dim,
                                      uint32_t src_stride) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const uint64_t t = idx / dim;
  const uint32_t c = static_cast<uint32_t>(idx - t * dim);
  const float* sr = src + t * src_stride;
  q_dst[idx] = sr[c];
  k_dst[idx] = sr[c + dim];
  v_dst[idx] = sr[c + 2u * dim];
}

__global__ void strided_swiglu_f32_kernel(const float* __restrict__ in,
                                          float* __restrict__ out,
                                          uint64_t total,
                                          uint32_t mlp_dim,
                                          uint32_t in_stride,
                                          uint32_t in_off,
                                          uint32_t out_stride,
                                          uint32_t out_off) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const uint64_t t = idx / mlp_dim;
  const uint32_t c = static_cast<uint32_t>(idx - t * mlp_dim);
  const float g = in[t * in_stride + in_off + c];
  const float u = in[t * in_stride + in_off + mlp_dim + c];
  out[t * out_stride + out_off + c] = (g / (1.0f + expf(-g))) * u;
}

__global__ void strided_copy_2d_f32_kernel(const float* __restrict__ src,
                                           float* __restrict__ dst,
                                           uint64_t total,
                                           uint32_t cols,
                                           uint32_t src_stride,
                                           uint32_t src_off,
                                           uint32_t dst_stride,
                                           uint32_t dst_off) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const uint64_t t = idx / cols;
  const uint32_t c = static_cast<uint32_t>(idx - t * cols);
  dst[t * dst_stride + dst_off + c] = src[t * src_stride + src_off + c];
}

__global__ void silu_inplace_f32_kernel(float* x, uint64_t count) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float v = x[idx];
  x[idx] = v / (1.0f + expf(-v));
}

int launch_bf16_gemm_f32(const uint16_t* d_w_bf16, const float* d_x, float* d_y,
                         uint32_t m_tokens, uint32_t n_rows, uint32_t k_cols,
                         void* stream) noexcept {
  if (!d_w_bf16 || !d_x || !d_y || m_tokens == 0 || n_rows == 0 || k_cols == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (m_tokens >= 16u && m_tokens <= 65535u) {
    int dev = 0;
    int major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        major >= 8) {
      const dim3 grid(1u + (n_rows - 1u) / 128u, 1u + (m_tokens - 1u) / 64u);
      bf16_gemm_wmma_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
          d_w_bf16, d_x, d_y, m_tokens, n_rows, k_cols);
      return static_cast<int>(cudaGetLastError());
    }
  }
  if (m_tokens > 65535u) return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid(1u + (n_rows - 1u) / 4u, m_tokens);
  bf16_gemm_scalar_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      d_w_bf16, d_x, d_y, m_tokens, n_rows, k_cols);
  return static_cast<int>(cudaGetLastError());
}

int launch_gated_residual_add_f32(float* d_dst, const float* d_src, const float* d_gate,
                                  uint32_t tokens, uint32_t dim, void* stream) noexcept {
  if (!d_dst || !d_src || !d_gate || tokens == 0 || dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t total = static_cast<uint64_t>(tokens) * dim;
  const uint32_t blocks = static_cast<uint32_t>((total + 255ULL) / 256ULL);
  gated_residual_add_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_dst, d_src, d_gate, total, dim);
  return static_cast<int>(cudaGetLastError());
}

int launch_qkv_unpack_f32(const float* d_src, float* d_q, float* d_k, float* d_v,
                          uint32_t tokens, uint32_t dim, uint32_t src_stride,
                          void* stream) noexcept {
  if (!d_src || !d_q || !d_k || !d_v || tokens == 0 || dim == 0 ||
      static_cast<uint64_t>(src_stride) < 3ULL * dim) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t total = static_cast<uint64_t>(tokens) * dim;
  const uint32_t blocks = static_cast<uint32_t>((total + 255ULL) / 256ULL);
  qkv_unpack_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_src, d_q, d_k, d_v, total, dim, src_stride);
  return static_cast<int>(cudaGetLastError());
}

int launch_strided_swiglu_f32(const float* d_in, float* d_out,
                              uint32_t tokens, uint32_t mlp_dim,
                              uint32_t in_stride, uint32_t in_off,
                              uint32_t out_stride, uint32_t out_off,
                              void* stream) noexcept {
  if (!d_in || !d_out || tokens == 0 || mlp_dim == 0 ||
      static_cast<uint64_t>(in_off) + 2ULL * mlp_dim > in_stride ||
      static_cast<uint64_t>(out_off) + mlp_dim > out_stride) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t total = static_cast<uint64_t>(tokens) * mlp_dim;
  const uint32_t blocks = static_cast<uint32_t>((total + 255ULL) / 256ULL);
  strided_swiglu_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_in, d_out, total, mlp_dim, in_stride, in_off, out_stride, out_off);
  return static_cast<int>(cudaGetLastError());
}

int launch_strided_copy_2d_f32(const float* d_src, float* d_dst,
                               uint32_t tokens, uint32_t cols,
                               uint32_t src_stride, uint32_t src_off,
                               uint32_t dst_stride, uint32_t dst_off,
                               void* stream) noexcept {
  if (!d_src || !d_dst || tokens == 0 || cols == 0 ||
      static_cast<uint64_t>(src_off) + cols > src_stride ||
      static_cast<uint64_t>(dst_off) + cols > dst_stride) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t total = static_cast<uint64_t>(tokens) * cols;
  const uint32_t blocks = static_cast<uint32_t>((total + 255ULL) / 256ULL);
  strided_copy_2d_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_src, d_dst, total, cols, src_stride, src_off, dst_stride, dst_off);
  return static_cast<int>(cudaGetLastError());
}

int launch_silu_inplace_f32(float* d_x, uint64_t count, void* stream) noexcept {
  if (!d_x || count == 0) return static_cast<int>(cudaErrorInvalidValue);
  const uint64_t grid64 = (count - 1ULL) / 256ULL + 1ULL;
  if (grid64 > 2147483647ULL) return static_cast<int>(cudaErrorInvalidConfiguration);
  silu_inplace_f32_kernel<<<static_cast<uint32_t>(grid64), 256, 0, static_cast<cudaStream_t>(stream)>>>(d_x, count);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
