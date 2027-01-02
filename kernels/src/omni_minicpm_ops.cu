// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_minicpm_ops.hpp"
#include "felsic_kernels/quant_mmvq.hpp"
#include "internal/sm86_primitives.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

using namespace sm86;

// Unpack Q4_K / Q5_K 6-bit scale & min for sub-block j in [0..7].
__host__ __device__ __forceinline__ void unpack_qk_sc_min_mc(const uint8_t scales[12],
                                                             int j,
                                                             uint8_t& sc,
                                                             uint8_t& m) {
  if (j < 4) {
    sc = scales[j] & 63u;
    m = scales[j + 4] & 63u;
  } else {
    sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
    m = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
  }
}

// Unpack Q3_K 6-bit signed scale (-32 bias) for sub-block idx in [0..15].
__host__ __device__ __forceinline__ int8_t unpack_q3k_sc_mc(const uint8_t scales[12], int idx) {
  uint32_t lo4 = 0u, hi2 = 0u;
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

// Branchless IQ4_NL register codebook (zero constant-bank serialization).
__host__ __device__ __forceinline__ int8_t iq4nl_val_mc(uint32_t n) {
  const uint32_t w = (n & 8u)
      ? ((n & 4u) ? 0x71594535u : 0x26190D01u)
      : ((n & 4u) ? 0xF6EADDCFu : 0xBFAD9881u);
  return static_cast<int8_t>((w >> ((n & 3u) * 8u)) & 0xFFu);
}

__device__ __forceinline__ float silu_d(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_d(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_d(float x) {
  return fmaxf(x, 0.0f) + log1pf(__expf(-fabsf(x)));
}

__device__ __forceinline__ int warp_sum_i32_mc(int v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float block_sum_mc(float v, float* smem) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t nwarps = blockDim.x >> 5;
  v = warp_sum(v);
  if (lane == 0u) smem[warp] = v;
  __syncthreads();
  float acc = (tid < nwarps) ? smem[tid] : 0.0f;
  if (warp == 0u) {
    acc = warp_sum(acc);
    if (lane == 0u) smem[32] = acc;
  }
  __syncthreads();
  return smem[32];
}

__device__ __forceinline__ void warp_emit_q8_1_mc(float v, BlockQ8_1* dst, uint32_t lane) {
  const float amax = warp_max(fabsf(v));
  const float d = amax * (1.0f / 127.0f);
  const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int qi = __float2int_rn(v * id);
  qi = max(-127, min(127, qi));
  const int sum_q = warp_sum_i32_mc(qi);
  dst->qs[lane] = static_cast<int8_t>(qi);
  if (lane == 0u) {
    dst->d = f32_to_fp16_bits_rn(d);
    dst->s = f32_to_fp16_bits_rn(d * i2f_exact(sum_q));
  }
}

__device__ __forceinline__ void pdl_wait_mc() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents_mc() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// ============================================================================
// 1. GPU Token Embedding Lookup + Dequantization (0 B stack / 0 B spills)
// ============================================================================

__global__ void __launch_bounds__(256) minicpm_embed_lookup_kernel(
    uint32_t ggml_type,
    const uint8_t* __restrict__ table,
    uint64_t row_bytes,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    uint32_t vocab_size,
    uint32_t hidden_dim) {
  const uint32_t t = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const int32_t tok = token_ids[t];
  float* dst = out + static_cast<size_t>(t) * hidden_dim;

  if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) {
    for (uint32_t d = tid; d < hidden_dim; d += 256u) dst[d] = 0.0f;
    return;
  }
  const uint8_t* row = table + static_cast<size_t>(tok) * row_bytes;

  if (ggml_type == 0u) {
    const float* src = reinterpret_cast<const float*>(row);
    for (uint32_t d = tid; d < hidden_dim; d += 256u) dst[d] = src[d];
  } else if (ggml_type == 1u) {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(row);
    for (uint32_t d = tid; d < hidden_dim; d += 256u) dst[d] = fp16_bits_to_f32(src[d]);
  } else if (ggml_type == 30u) {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(row);
    for (uint32_t d = tid; d < hidden_dim; d += 256u) dst[d] = bf16_bits_to_f32(src[d]);
  } else if (ggml_type == 8u) {
    const BlockQ8_0* blks = reinterpret_cast<const BlockQ8_0*>(row);
    for (uint32_t d = tid; d < hidden_dim; d += 256u) {
      const BlockQ8_0* b = blks + (d >> 5);
      dst[d] = fp16_bits_to_f32(b->d) * static_cast<float>(b->qs[d & 31u]);
    }
  } else if (ggml_type == 12u) {
    const BlockQ4K* blks = reinterpret_cast<const BlockQ4K*>(row);
    const uint32_t nsb = hidden_dim >> 8;
    const uint32_t g = tid >> 6;         // 0..3
    const uint32_t in_g = tid & 63u;     // 0..63
    const bool is_hi = (in_g >= 32u);
    const uint32_t l = in_g & 31u;
    for (uint32_t sb = 0u; sb < nsb; ++sb) {
      const BlockQ4K* b = blks + sb;
      const float d = fp16_bits_to_f32(b->d);
      const float dmin = fp16_bits_to_f32(b->dmin);
      uint8_t sc = 0u, m = 0u;
      unpack_qk_sc_min_mc(b->scales, static_cast<int>(2u * g + (is_hi ? 1u : 0u)), sc, m);
      const uint8_t qb = b->qs[g * 32u + l];
      const uint32_t q = is_hi ? (qb >> 4) : (qb & 0x0Fu);
      dst[sb * 256u + tid] = d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(m);
    }
  } else if (ggml_type == 14u) {
    const BlockQ6K* blks = reinterpret_cast<const BlockQ6K*>(row);
    const uint32_t nsb = hidden_dim >> 8;
    const uint32_t n = tid >> 7;         // 0..1
    const uint32_t rem = tid & 127u;     // 0..127
    const uint32_t qpart = rem >> 5;     // 0..3
    const uint32_t l = rem & 31u;        // 0..31
    const uint32_t is = l >> 4;          // 0..1
    for (uint32_t sb = 0u; sb < nsb; ++sb) {
      const BlockQ6K* b = blks + sb;
      const float d = fp16_bits_to_f32(b->d);
      const uint8_t ql_byte = b->ql[n * 64u + ((qpart & 1u) * 32u) + l];
      const uint8_t qh_byte = b->qh[n * 32u + l];
      const uint32_t lo4 = (qpart < 2u) ? (ql_byte & 0x0Fu) : (ql_byte >> 4);
      const uint32_t hi2 = (qh_byte >> (qpart * 2u)) & 3u;
      const int q = static_cast<int>(lo4 | (hi2 << 4)) - 32;
      const int sc = static_cast<int>(b->scales[n * 8u + qpart * 2u + is]);
      dst[sb * 256u + tid] = d * static_cast<float>(sc * q);
    }
  } else if (ggml_type == 13u) {
    const BlockQ5K* blks = reinterpret_cast<const BlockQ5K*>(row);
    const uint32_t nsb = hidden_dim >> 8;
    const uint32_t g = tid >> 6;
    const uint32_t in_g = tid & 63u;
    const bool is_hi = (in_g >= 32u);
    const uint32_t l = in_g & 31u;
    for (uint32_t sb = 0u; sb < nsb; ++sb) {
      const BlockQ5K* b = blks + sb;
      const float d = fp16_bits_to_f32(b->d);
      const float dmin = fp16_bits_to_f32(b->dmin);
      uint8_t sc = 0u, m = 0u;
      unpack_qk_sc_min_mc(b->scales, static_cast<int>(2u * g + (is_hi ? 1u : 0u)), sc, m);
      const uint8_t qb = b->qs[g * 32u + l];
      const uint8_t hb = b->qh[l];
      const uint32_t lo4 = is_hi ? (qb >> 4) : (qb & 0x0Fu);
      const uint32_t hi1 = (hb >> (2u * g + (is_hi ? 1u : 0u))) & 1u;
      const uint32_t q = lo4 | (hi1 << 4);
      dst[sb * 256u + tid] = d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(m);
    }
  } else if (ggml_type == 11u) {
    const BlockQ3K* blks = reinterpret_cast<const BlockQ3K*>(row);
    const uint32_t nsb = hidden_dim >> 8;
    const uint32_t n = tid >> 7;
    const uint32_t j = (tid >> 5) & 3u;
    const uint32_t l = tid & 31u;
    const uint32_t is = l >> 4;
    for (uint32_t sb = 0u; sb < nsb; ++sb) {
      const BlockQ3K* b = blks + sb;
      const float d = fp16_bits_to_f32(b->d);
      const int q_low = static_cast<int>((b->qs[n * 32u + l] >> (2u * j)) & 3u);
      const int q = q_low - ((b->hmask[l] & (1u << (n * 4u + j))) ? 0 : 4);
      const int sc = static_cast<int>(unpack_q3k_sc_mc(b->scales, static_cast<int>(n * 8u + 2u * j + is)));
      dst[sb * 256u + tid] = d * static_cast<float>(sc * q);
    }
  } else if (ggml_type == 10u) {
    const BlockQ2K* blks = reinterpret_cast<const BlockQ2K*>(row);
    const uint32_t nsb = hidden_dim >> 8;
    const uint32_t n = tid >> 7;
    const uint32_t j = (tid >> 5) & 3u;
    const uint32_t l = tid & 31u;
    const uint32_t is = l >> 4;
    for (uint32_t sb = 0u; sb < nsb; ++sb) {
      const BlockQ2K* b = blks + sb;
      const float d = fp16_bits_to_f32(b->d);
      const float dmin = fp16_bits_to_f32(b->dmin);
      const uint8_t scb = b->scales[n * 8u + 2u * j + is];
      const uint32_t q = (b->qs[n * 32u + l] >> (2u * j)) & 3u;
      dst[sb * 256u + tid] = d * static_cast<float>(scb & 0x0Fu) * static_cast<float>(q) -
                             dmin * static_cast<float>(scb >> 4);
    }
  } else if (ggml_type == 23u) {
    const BlockIQ4XS* blks = reinterpret_cast<const BlockIQ4XS*>(row);
    const uint32_t nsb = hidden_dim >> 8;
    const uint32_t ib = tid >> 5;
    const uint32_t in32 = tid & 31u;
    const bool is_hi = (in32 >= 16u);
    const uint32_t l = in32 & 15u;
    for (uint32_t sb = 0u; sb < nsb; ++sb) {
      const BlockIQ4XS* b = blks + sb;
      const float d = fp16_bits_to_f32(b->d);
      const int ls = static_cast<int>(((b->scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) |
                                      (((b->scales_h >> (2u * ib)) & 3u) << 4));
      const uint8_t qb = b->qs[ib * 16u + l];
      const uint32_t nib = is_hi ? (qb >> 4) : (qb & 0x0Fu);
      dst[sb * 256u + tid] = d * static_cast<float>(ls - 32) * static_cast<float>(iq4nl_val_mc(nib));
    }
  }
}

// ============================================================================
// 2. MiniCPM-o 5.5 (qwen35moe) Exact GDN Conv1D + Register-Resident Recurrence
//    - Separate qkv [T, 8192], z [T, 4096], alpha [T, 32], beta [T, 32]
//    - Modulo head map kh = vh % 16, exact L2 norm, SiLU(z) gated RMSNorm!
// ============================================================================

__global__ void __launch_bounds__(256) minicpm_gdn_conv1d_silu_kernel(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ qkv_out,
    uint32_t m_tokens,
    uint32_t channels) {
  const uint32_t c = blockIdx.x * 256u + threadIdx.x;
  if (c >= channels) return;

  float h0 = conv_state[0u * channels + c];
  float h1 = conv_state[1u * channels + c];
  float h2 = conv_state[2u * channels + c];
  float h3 = conv_state[3u * channels + c];
  const float* w = conv_w + static_cast<size_t>(c) * 4u;
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

  for (uint32_t t = 0u; t < m_tokens; ++t) {
    h0 = h1;
    h1 = h2;
    h2 = h3;
    h3 = qkv_in[static_cast<size_t>(t) * channels + c];
    const float acc = fmaf(w3, h3, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
    qkv_out[static_cast<size_t>(t) * channels + c] = silu_d(acc);
  }
  conv_state[0u * channels + c] = h0;
  conv_state[1u * channels + c] = h1;
  conv_state[2u * channels + c] = h2;
  conv_state[3u * channels + c] = h3;
}

// 1 CTA = 1 value head (32 CTAs, 256 threads/CTA: 2 lanes per v-row -> each thread owns 64 k-elems = 16 float4).
// 100% register-resident across all m_tokens with ZERO stack / ZERO spills (~80 regs/thread, 2+ CTAs/SM)!
template <bool kMultiToken>
__global__ void __launch_bounds__(256, 1) minicpm_gdn_recurrence_kernel(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z_gate,
    const float* __restrict__ alpha_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_norm,
    float* __restrict__ state,
    float* __restrict__ out,
    uint32_t m_tokens,
    float rms_eps) {
  constexpr uint32_t kDim = 128u;
  constexpr uint32_t kHalfVec4 = 16u; // 64 floats per thread (2 threads per v-row)
  constexpr float kQScale = 0.08838834764831845f; // 1 / sqrt(128)
  __shared__ float smem[33];
  __shared__ alignas(16) float s_q[kDim];
  __shared__ alignas(16) float s_k[kDim];
  __shared__ float s_o[kDim];

  const uint32_t vh = blockIdx.x;
  const uint32_t kh = vh & 15u; // exact qwen35moe modulo mapping (kh = vh % 16)
  const uint32_t tid = threadIdx.x;      // 0..255
  const uint32_t iv = tid >> 1;          // 0..127 (v-row)
  const uint32_t khalf = tid & 1u;       // 0: k[0..63], 1: k[64..127]

  const float a_val = __ldg(ssm_a + vh);
  const float dt_val = __ldg(ssm_dt + vh);
  const float nw = __ldg(ssm_norm + iv);

  float4* s_half4 = reinterpret_cast<float4*>(
      state + (static_cast<size_t>(vh) * kDim + iv) * kDim + khalf * 64u);
  const float4* k4 = reinterpret_cast<const float4*>(s_k + khalf * 64u);
  const float4* q4 = reinterpret_cast<const float4*>(s_q + khalf * 64u);

  float4 sr[kHalfVec4];
#pragma unroll
  for (uint32_t j = 0u; j < kHalfVec4; ++j) {
    sr[j] = s_half4[j];
  }

  const uint32_t steps = kMultiToken ? m_tokens : 1u;
  for (uint32_t t = 0u; t < steps; ++t) {
    const float* qkv = qkv_conv + static_cast<size_t>(t) * 8192u;
    const float q_raw = (khalf == 0u) ? qkv[kh * kDim + iv] : 0.0f;
    const float k_raw = (khalf == 0u) ? qkv[2048u + kh * kDim + iv] : 0.0f;
    const float q_inv = rsqrtf(block_sum_mc(q_raw * q_raw, smem) + rms_eps);
    const float k_inv = rsqrtf(block_sum_mc(k_raw * k_raw, smem) + rms_eps);
    if (khalf == 0u) {
      s_q[iv] = (q_raw * q_inv) * kQScale;
      s_k[iv] = k_raw * k_inv;
    }
    __syncthreads();

    const float beta = sigmoid_d(__ldg(beta_in + static_cast<size_t>(t) * 32u + vh));
    const float g = expf(a_val * softplus_d(__ldg(alpha_in + static_cast<size_t>(t) * 32u + vh) + dt_val));

    float sk_part = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < kHalfVec4; ++j) {
      float4 sv = sr[j];
      sv.x *= g;
      sv.y *= g;
      sv.z *= g;
      sv.w *= g;
      sr[j] = sv;
      const float4 kv = k4[j];
      sk_part = fmaf(sv.x, kv.x, fmaf(sv.y, kv.y, fmaf(sv.z, kv.z, fmaf(sv.w, kv.w, sk_part))));
    }
    // Combine the 2 halves of row `iv` via 1-cycle neighbor warp shuffle!
    const float sk = sk_part + __shfl_xor_sync(0xFFFFFFFFu, sk_part, 1);

    const float v_val = qkv[4096u + vh * kDim + iv];
    const float delta = beta * (v_val - sk);

    float o_part = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < kHalfVec4; ++j) {
      float4 sv = sr[j];
      const float4 kv = k4[j];
      const float4 qv = q4[j];
      sv.x = fmaf(delta, kv.x, sv.x);
      sv.y = fmaf(delta, kv.y, sv.y);
      sv.z = fmaf(delta, kv.z, sv.z);
      sv.w = fmaf(delta, kv.w, sv.w);
      sr[j] = sv;
      o_part = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, fmaf(sv.w, qv.w, o_part))));
    }
    const float o_val = o_part + __shfl_xor_sync(0xFFFFFFFFu, o_part, 1);
    if (khalf == 0u) s_o[iv] = o_val;
    const float o_sq = (khalf == 0u) ? (o_val * o_val) : 0.0f;
    const float o_inv = rsqrtf(block_sum_mc(o_sq, smem) / static_cast<float>(kDim) + rms_eps);
    if (khalf == 0u) {
      const float z = z_gate[static_cast<size_t>(t) * 4096u + vh * kDim + iv];
      // MiniCPM-o 5.5 (qwen35moe) uses SiLU(z) gated RMSNorm (unlike qwen4exp's sigmoid(z))!
      out[static_cast<size_t>(t) * 4096u + vh * kDim + iv] = (s_o[iv] * o_inv * nw) * silu_d(z);
    }
    if constexpr (kMultiToken) {
      __syncthreads();
    }
  }

#pragma unroll
  for (uint32_t j = 0u; j < kHalfVec4; ++j) {
    s_half4[j] = sr[j];
  }
}

// ============================================================================
// 3. Blazing-Fast Q8_1 __dp4a Warp Dot Helpers (Q4_K, Q6_K, Q8_0, Q5_K, Q3_K, IQ4_XS)
// ============================================================================

__device__ __forceinline__ float dot_q4k_q8_1_smem_warp(const uint8_t* __restrict__ row_ptr,
                                                        const BlockQ8_1* __restrict__ s_x,
                                                        uint32_t cols,
                                                        uint32_t lane) {
  const uint32_t nsb = cols >> 8;
  const BlockQ4K* row = reinterpret_cast<const BlockQ4K*>(row_ptr);
  const uint32_t sb_lane = lane >> 3;      // 0..3 (4 superblocks in parallel per warp step)
  const uint32_t l8 = lane & 7u;
  const uint32_t grp = l8 >> 1;            // 0..3
  const uint32_t off = (l8 & 1u) * 16u;    // 0 or 16
  const bool emit_min = (l8 & 1u) == 0u;
  const bool align16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);

  float acc = 0.0f;
  for (uint32_t sb = sb_lane; sb < nsb; sb += 4u) {
    const BlockQ4K* blk = row + sb;
    uint4 hdr, qw4;
    if (align16) {
      hdr = __ldg(reinterpret_cast<const uint4*>(blk));
      qw4 = __ldg(reinterpret_cast<const uint4*>(blk->qs + grp * 32u + off));
    } else {
      const uint8_t* bp = reinterpret_cast<const uint8_t*>(blk);
      hdr.x = load_u32_a2(bp + 0);
      hdr.y = load_u32_a2(bp + 4);
      hdr.z = load_u32_a2(bp + 8);
      hdr.w = load_u32_a2(bp + 12);
      const uint8_t* qp = blk->qs + grp * 32u + off;
      qw4.x = load_u32_a2(qp + 0);
      qw4.y = load_u32_a2(qp + 4);
      qw4.z = load_u32_a2(qp + 8);
      qw4.w = load_u32_a2(qp + 12);
    }

    const float2 fdm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
    const uint32_t sw0 = hdr.y;
    const uint32_t sw1 = hdr.z;
    const uint32_t sw2 = hdr.w;

    int sc0, m0, sc1, m1;
    if (grp < 2u) {
      const uint32_t sh0 = grp * 16u;
      sc0 = static_cast<int>((sw0 >> sh0) & 63u);
      sc1 = static_cast<int>((sw0 >> (sh0 + 8u)) & 63u);
      m0 = static_cast<int>((sw1 >> sh0) & 63u);
      m1 = static_cast<int>((sw1 >> (sh0 + 8u)) & 63u);
    } else {
      const uint32_t sh0 = (grp - 2u) * 16u;
      const uint32_t b0 = (sw2 >> sh0) & 0xFFu;
      const uint32_t b1 = (sw2 >> (sh0 + 8u)) & 0xFFu;
      sc0 = static_cast<int>((b0 & 0x0Fu) | (((sw0 >> (sh0 + 6u)) & 3u) << 4));
      m0 = static_cast<int>((b0 >> 4) | (((sw1 >> (sh0 + 6u)) & 3u) << 4));
      sc1 = static_cast<int>((b1 & 0x0Fu) | (((sw0 >> (sh0 + 14u)) & 3u) << 4));
      m1 = static_cast<int>((b1 >> 4) | (((sw1 >> (sh0 + 14u)) & 3u) << 4));
    }

    const BlockQ8_1* xb0 = s_x + sb * 8u + 2u * grp;
    const BlockQ8_1* xb1 = xb0 + 1;
    const uint4 a0 = load_u32x4_a4(xb0->qs + off);
    const uint4 a1 = load_u32x4_a4(xb1->qs + off);
    const float2 fds0 = __half22float2(*reinterpret_cast<const __half2*>(&xb0->d));
    const float2 fds1 = __half22float2(*reinterpret_cast<const __half2*>(&xb1->d));

    int s0 = dp4a_s8(static_cast<int>(qw4.x & 0x0F0F0F0Fu), static_cast<int>(a0.x), 0);
    s0 = dp4a_s8(static_cast<int>(qw4.y & 0x0F0F0F0Fu), static_cast<int>(a0.y), s0);
    s0 = dp4a_s8(static_cast<int>(qw4.z & 0x0F0F0F0Fu), static_cast<int>(a0.z), s0);
    s0 = dp4a_s8(static_cast<int>(qw4.w & 0x0F0F0F0Fu), static_cast<int>(a0.w), s0);

    int s1 = dp4a_s8(static_cast<int>((qw4.x >> 4) & 0x0F0F0F0Fu), static_cast<int>(a1.x), 0);
    s1 = dp4a_s8(static_cast<int>((qw4.y >> 4) & 0x0F0F0F0Fu), static_cast<int>(a1.y), s1);
    s1 = dp4a_s8(static_cast<int>((qw4.z >> 4) & 0x0F0F0F0Fu), static_cast<int>(a1.z), s1);
    s1 = dp4a_s8(static_cast<int>((qw4.w >> 4) & 0x0F0F0F0Fu), static_cast<int>(a1.w), s1);

    float term = fmaf(fdm.x * i2f_exact(sc0) * fds0.x, i2f_exact(s0),
                      (fdm.x * i2f_exact(sc1) * fds1.x) * i2f_exact(s1));
    if (emit_min) {
      term -= fmaf(fdm.y * i2f_exact(m0), fds0.y, (fdm.y * i2f_exact(m1)) * fds1.y);
    }
    acc += term;
  }
  return warp_sum(acc);
}

__device__ __forceinline__ float dot_q6k_q8_1_smem_warp(const uint8_t* __restrict__ row_ptr,
                                                        const BlockQ8_1* __restrict__ s_x,
                                                        uint32_t cols,
                                                        uint32_t lane) {
  const uint32_t nsb = cols >> 8;
  const BlockQ6K* row = reinterpret_cast<const BlockQ6K*>(row_ptr);
  const uint32_t h_idx = lane >> 4;        // 0 or 1
  const uint32_t q_sub = (lane >> 3) & 1u; // 0 or 1
  const uint32_t off = (lane & 7u) * 4u;   // 0..28
  const uint32_t is = off >> 4;            // 0 or 1
  const uint32_t sh_lo = q_sub * 2u;
  const uint32_t sh_hi = 4u + q_sub * 2u;

  float acc = 0.0f;
  for (uint32_t sb = 0u; sb < nsb; ++sb) {
    const BlockQ6K* blk = row + sb;
    const float d = fp16_bits_to_f32(__ldg(&blk->d));
    const uint32_t ql = load_u32_a2(blk->ql + h_idx * 64u + q_sub * 32u + off);
    const uint32_t qh = load_u32_a2(blk->qh + h_idx * 32u + off);

    const uint32_t u_lo = (ql & 0x0F0F0F0Fu) | (((qh >> sh_lo) & 0x03030303u) << 4);
    const uint32_t u_hi = ((ql >> 4) & 0x0F0F0F0Fu) | (((qh >> sh_hi) & 0x03030303u) << 4);
    const uint32_t neg_lo = (~u_lo) & 0x20202020u;
    const uint32_t neg_hi = (~u_hi) & 0x20202020u;
    const int w_lo = static_cast<int>((u_lo & 0x1F1F1F1Fu) | (neg_lo * 7u));
    const int w_hi = static_cast<int>((u_hi & 0x1F1F1F1Fu) | (neg_hi * 7u));

    const float d_sc_lo = d * static_cast<float>(__ldg(&blk->scales[h_idx * 8u + q_sub * 2u + is]));
    const float d_sc_hi = d * static_cast<float>(__ldg(&blk->scales[h_idx * 8u + 4u + q_sub * 2u + is]));

    const uint32_t xb_lo_idx = sb * 8u + h_idx * 4u + q_sub;
    const BlockQ8_1* xb0 = s_x + xb_lo_idx;
    const BlockQ8_1* xb1 = xb0 + 2u;
    const int a0 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb0->qs + off));
    const int a1 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb1->qs + off));

    acc = fmaf(d_sc_lo * fp16_bits_to_f32(xb0->d), i2f_exact(dp4a_s8(w_lo, a0, 0)),
               fmaf(d_sc_hi * fp16_bits_to_f32(xb1->d), i2f_exact(dp4a_s8(w_hi, a1, 0)), acc));
  }
  return warp_sum(acc);
}

__device__ __forceinline__ float dot_q8_0_q8_1_smem_warp(const uint8_t* __restrict__ row_ptr,
                                                         const BlockQ8_1* __restrict__ s_x,
                                                         uint32_t cols,
                                                         uint32_t lane) {
  const uint32_t nb = cols >> 5;
  const BlockQ8_0* row = reinterpret_cast<const BlockQ8_0*>(row_ptr);
  const uint32_t b_lane = lane >> 2;
  const uint32_t q_lane = (lane & 3u) * 8u;
  float acc = 0.0f;
  for (uint32_t b = b_lane; b < nb; b += 8u) {
    const BlockQ8_0* wb = row + b;
    const BlockQ8_1* xb = s_x + b;
    const float wd = fp16_bits_to_f32(__ldg(&wb->d));
    const float xd = fp16_bits_to_f32(xb->d);
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(wb->qs) + q_lane;
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(xb->qs) + q_lane;
    const int w0 = static_cast<int>(load_u32_a2(wp));
    const int w1 = static_cast<int>(load_u32_a2(wp + 4));
    const int a0 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xp));
    const int a1 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xp + 4));
    const int s = dp4a_s8(w1, a1, dp4a_s8(w0, a0, 0));
    acc = fmaf(wd * xd, i2f_exact(s), acc);
  }
  return warp_sum(acc);
}

__device__ __forceinline__ float dot_q5k_q8_1_smem_warp(const uint8_t* __restrict__ row_ptr,
                                                        const BlockQ8_1* __restrict__ s_x,
                                                        uint32_t cols,
                                                        uint32_t lane) {
  const uint32_t nsb = cols >> 8;
  const BlockQ5K* row = reinterpret_cast<const BlockQ5K*>(row_ptr);
  const uint32_t grp = lane >> 3;
  const uint32_t off = (lane & 7u) * 4u;
  float acc = 0.0f;
  for (uint32_t sb = 0u; sb < nsb; ++sb) {
    const BlockQ5K* blk = row + sb;
    const float d = fp16_bits_to_f32(__ldg(&blk->d));
    const float dmin = fp16_bits_to_f32(__ldg(&blk->dmin));
    uint8_t sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
    unpack_qk_sc_min_mc(blk->scales, static_cast<int>(2u * grp), sc0, m0);
    unpack_qk_sc_min_mc(blk->scales, static_cast<int>(2u * grp + 1u), sc1, m1);
    const uint32_t qw = load_u32_a2(blk->qs + grp * 32u + off);
    const uint32_t hw = load_u32_a2(blk->qh + off);
    const int qlo = static_cast<int>((qw & 0x0F0F0F0Fu) | (((hw >> (2u * grp)) & 0x01010101u) << 4));
    const int qhi = static_cast<int>(((qw >> 4) & 0x0F0F0F0Fu) | (((hw >> (2u * grp + 1u)) & 0x01010101u) << 4));
    const BlockQ8_1* xb0 = s_x + sb * 8u + 2u * grp;
    const BlockQ8_1* xb1 = xb0 + 1u;
    const int a0 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb0->qs + off));
    const int a1 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb1->qs + off));
    float term = d * (static_cast<float>(sc0) * fp16_bits_to_f32(xb0->d) * i2f_exact(dp4a_s8(qlo, a0, 0)) +
                      static_cast<float>(sc1) * fp16_bits_to_f32(xb1->d) * i2f_exact(dp4a_s8(qhi, a1, 0)));
    if ((lane & 7u) == 0u) {
      term -= dmin * (static_cast<float>(m0) * fp16_bits_to_f32(xb0->s) +
                      static_cast<float>(m1) * fp16_bits_to_f32(xb1->s));
    }
    acc += term;
  }
  return warp_sum(acc);
}

__device__ __forceinline__ float dot_q3k_q8_1_smem_warp(const uint8_t* __restrict__ row_ptr,
                                                        const BlockQ8_1* __restrict__ s_x,
                                                        uint32_t cols,
                                                        uint32_t lane) {
  const uint32_t nsb = cols >> 8;
  const BlockQ3K* row = reinterpret_cast<const BlockQ3K*>(row_ptr);
  const uint32_t grp = lane >> 3;
  const uint32_t n_half = grp >> 1;
  const uint32_t j0 = (grp & 1u) * 2u;
  const uint32_t off = (lane & 7u) * 4u;
  const uint32_t is = off >> 4;
  float acc = 0.0f;
  for (uint32_t sb = 0u; sb < nsb; ++sb) {
    const BlockQ3K* blk = row + sb;
    const float d = fp16_bits_to_f32(__ldg(&blk->d));
    const uint32_t qw = load_u32_a2(blk->qs + n_half * 32u + off);
    const uint32_t hm = load_u32_a2(blk->hmask + off);
    auto pack_q3 = [&](uint32_t j) -> int {
      const uint32_t lo2 = (qw >> (2u * j)) & 0x03030303u;
      const uint32_t hbit = (hm >> (n_half * 4u + j)) & 0x01010101u;
      const uint32_t neg = (~hbit) & 0x01010101u;
      return static_cast<int>(lo2 | (neg * 0xFCu));
    };
    const int w0 = pack_q3(j0);
    const int w1 = pack_q3(j0 + 1u);
    const float d_sc0 = d * i2f_exact(static_cast<int>(unpack_q3k_sc_mc(blk->scales, static_cast<int>(n_half * 8u + 2u * j0 + is))));
    const float d_sc1 = d * i2f_exact(static_cast<int>(unpack_q3k_sc_mc(blk->scales, static_cast<int>(n_half * 8u + 2u * (j0 + 1u) + is))));
    const BlockQ8_1* xb0 = s_x + sb * 8u + n_half * 4u + j0;
    const BlockQ8_1* xb1 = xb0 + 1u;
    const int a0 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb0->qs + off));
    const int a1 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb1->qs + off));
    acc = fmaf(d_sc0 * fp16_bits_to_f32(xb0->d), i2f_exact(dp4a_s8(w0, a0, 0)),
               fmaf(d_sc1 * fp16_bits_to_f32(xb1->d), i2f_exact(dp4a_s8(w1, a1, 0)), acc));
  }
  return warp_sum(acc);
}

__device__ __forceinline__ float dot_iq4xs_q8_1_smem_warp(const uint8_t* __restrict__ row_ptr,
                                                          const BlockQ8_1* __restrict__ s_x,
                                                          uint32_t cols,
                                                          uint32_t lane) {
  const uint32_t nsb = cols >> 8;
  const BlockIQ4XS* row = reinterpret_cast<const BlockIQ4XS*>(row_ptr);
  const uint32_t ib = lane >> 2;
  const uint32_t sub = lane & 3u;
  float acc = 0.0f;
  for (uint32_t sb = 0u; sb < nsb; ++sb) {
    const BlockIQ4XS* blk = row + sb;
    const float d = fp16_bits_to_f32(__ldg(&blk->d));
    const int ls = static_cast<int>(((blk->scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) |
                                    (((blk->scales_h >> (2u * ib)) & 3u) << 4));
    const uint32_t q4 = load_u32_a2(blk->qs + ib * 16u + sub * 4u);
    auto b8 = [](uint32_t nib) -> uint32_t {
      return static_cast<uint32_t>(static_cast<uint8_t>(iq4nl_val_mc(nib)));
    };
    const int w_lo = static_cast<int>(b8(q4 & 0x0Fu) | (b8((q4 >> 8) & 0x0Fu) << 8) |
                                      (b8((q4 >> 16) & 0x0Fu) << 16) | (b8((q4 >> 24) & 0x0Fu) << 24));
    const int w_hi = static_cast<int>(b8((q4 >> 4) & 0x0Fu) | (b8((q4 >> 12) & 0x0Fu) << 8) |
                                      (b8((q4 >> 20) & 0x0Fu) << 16) | (b8((q4 >> 28) & 0x0Fu) << 24));
    const BlockQ8_1* xb = s_x + sb * 8u + ib;
    const int a_lo = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb->qs + sub * 4u));
    const int a_hi = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb->qs + 16u + sub * 4u));
    const int s = dp4a_s8(w_hi, a_hi, dp4a_s8(w_lo, a_lo, 0));
    acc = fmaf(d * i2f_exact(ls - 32) * fp16_bits_to_f32(xb->d), i2f_exact(s), acc);
  }
  return warp_sum(acc);
}

__device__ __forceinline__ float dot_q2k_q8_1_smem_warp(const uint8_t* __restrict__ row_ptr,
                                                        const BlockQ8_1* __restrict__ s_x,
                                                        uint32_t cols,
                                                        uint32_t lane) {
  const uint32_t nsb = cols >> 8;
  const BlockQ2K* row = reinterpret_cast<const BlockQ2K*>(row_ptr);
  const uint32_t grp = lane >> 3;
  const uint32_t n_half = grp >> 1;
  const uint32_t j0 = (grp & 1u) * 2u;
  const uint32_t off = (lane & 7u) * 4u;
  const uint32_t is = off >> 4;
  float acc = 0.0f;
  for (uint32_t sb = 0u; sb < nsb; ++sb) {
    const BlockQ2K* blk = row + sb;
    const float d = fp16_bits_to_f32(__ldg(&blk->d));
    const float dmin = fp16_bits_to_f32(__ldg(&blk->dmin));
    const uint32_t qw = load_u32_a2(blk->qs + n_half * 32u + off);
    const int q0 = static_cast<int>((qw >> (2u * j0)) & 0x03030303u);
    const int q1 = static_cast<int>((qw >> (2u * (j0 + 1u))) & 0x03030303u);
    const uint8_t scb0 = __ldg(&blk->scales[n_half * 8u + 2u * j0 + is]);
    const uint8_t scb1 = __ldg(&blk->scales[n_half * 8u + 2u * (j0 + 1u) + is]);
    const BlockQ8_1* xb0 = s_x + sb * 8u + n_half * 4u + j0;
    const BlockQ8_1* xb1 = xb0 + 1u;
    const int a0 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb0->qs + off));
    const int a1 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb1->qs + off));
    const float xd0 = fp16_bits_to_f32(xb0->d);
    const float xd1 = fp16_bits_to_f32(xb1->d);
    const float t0 = xd0 * fmaf(d * static_cast<float>(scb0 & 0x0Fu), i2f_exact(dp4a_s8(q0, a0, 0)),
                                -dmin * static_cast<float>(scb0 >> 4) * i2f_exact(dp4a_s8(0x01010101, a0, 0)));
    const float t1 = xd1 * fmaf(d * static_cast<float>(scb1 & 0x0Fu), i2f_exact(dp4a_s8(q1, a1, 0)),
                                -dmin * static_cast<float>(scb1 >> 4) * i2f_exact(dp4a_s8(0x01010101, a1, 0)));
    acc += t0 + t1;
  }
  return warp_sum(acc);
}

__device__ __forceinline__ float dot_dispatch_q8_1_smem_warp(uint32_t ggml_type,
                                                             const uint8_t* __restrict__ row_ptr,
                                                             const BlockQ8_1* __restrict__ s_x,
                                                             uint32_t cols,
                                                             uint32_t lane) {
  switch (ggml_type) {
    case 12u: return dot_q4k_q8_1_smem_warp(row_ptr, s_x, cols, lane);
    case 14u: return dot_q6k_q8_1_smem_warp(row_ptr, s_x, cols, lane);
    case 8u:  return dot_q8_0_q8_1_smem_warp(row_ptr, s_x, cols, lane);
    case 13u: return dot_q5k_q8_1_smem_warp(row_ptr, s_x, cols, lane);
    case 11u: return dot_q3k_q8_1_smem_warp(row_ptr, s_x, cols, lane);
    case 10u: return dot_q2k_q8_1_smem_warp(row_ptr, s_x, cols, lane);
    case 23u: return dot_iq4xs_q8_1_smem_warp(row_ptr, s_x, cols, lane);
    default:  return 0.0f;
  }
}

// ============================================================================
// 3a. Decode (T=1) Indirect Grouped MoE Gate+Up+SwiGLU -> BlockQ8_1
//     1 CTA = 32 output rows (= 1 exact BlockQ8_1), 8 warps x 4 rows/warp!
//     Loads d_x_q8_1 ONCE into SMEM (2.3 KiB for hidden=2048), emits BlockQ8_1
//     directly with ZERO FP32 intermediate round-trip!
// ============================================================================

__global__ void __launch_bounds__(256) minicpm_moe_gate_up_swiglu_q8_1_kernel(
    uint32_t gate_type,
    const uint8_t* const* __restrict__ gate_ptrs,
    uint64_t gate_row_bytes,
    uint32_t up_type,
    const uint8_t* const* __restrict__ up_ptrs,
    uint64_t up_row_bytes,
    const BlockQ8_1* __restrict__ x_q8_1,
    BlockQ8_1* __restrict__ act_q8_1,
    uint32_t hidden,
    uint32_t inter,
    const uint8_t* const* __restrict__ miss_mask,
    const uint8_t* const* __restrict__ up_miss_mask,
    int32_t filter_mode) {
  const uint32_t k = blockIdx.y;
  if (miss_mask != nullptr && filter_mode != 0) {
    const bool is_miss = (miss_mask[k] != nullptr) ||
                         (up_miss_mask != nullptr && up_miss_mask[k] != nullptr);
    if ((filter_mode == 1 && is_miss) || (filter_mode == 2 && !is_miss)) {
      pdl_launch_dependents_mc();
      return;
    }
  }

  extern __shared__ uint32_t s_raw32[];
  const uint32_t nb_h = hidden >> 5;
  const uint32_t x_words = (nb_h * static_cast<uint32_t>(sizeof(BlockQ8_1))) >> 2;
  const uint32_t* x_src32 = reinterpret_cast<const uint32_t*>(x_q8_1);
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  pdl_wait_mc();
  for (uint32_t i = tid; i < x_words; i += 256u) {
    s_raw32[i] = x_src32[i];
  }
  __shared__ float s_act[32];
  __syncthreads();
  pdl_launch_dependents_mc();

  const uint8_t* g_base = gate_ptrs[k];
  const uint8_t* u_base = up_ptrs[k];
  const uint32_t out_blk = blockIdx.x;
  const uint32_t row_base = out_blk * 32u;
  const BlockQ8_1* s_x = reinterpret_cast<const BlockQ8_1*>(s_raw32);

#pragma unroll
  for (uint32_t r = 0u; r < 4u; ++r) {
    const uint32_t local_row = warp * 4u + r;
    const uint32_t row = row_base + local_row;
    float out_v = 0.0f;
    if (row < inter && g_base != nullptr && u_base != nullptr) {
      const float gv = dot_dispatch_q8_1_smem_warp(
          gate_type, g_base + static_cast<size_t>(row) * gate_row_bytes, s_x, hidden, lane);
      const float uv = dot_dispatch_q8_1_smem_warp(
          up_type, u_base + static_cast<size_t>(row) * up_row_bytes, s_x, hidden, lane);
      out_v = silu_d(gv) * uv;
    }
    if (lane == 0u) {
      s_act[local_row] = out_v;
    }
  }
  __syncthreads();

  if (warp == 0u) {
    const uint32_t nb_i = inter >> 5;
    warp_emit_q8_1_mc(s_act[lane], act_q8_1 + static_cast<size_t>(k) * nb_i + out_blk, lane);
  }
}

// ============================================================================
// 3b. Decode (T=1) Indirect Grouped MoE Down + Weighted Sum (+ Optional Fused Residual & Shexp)
//     Loads ALL top_k BlockQ8_1 activations ONCE into SMEM (4.5 KiB for top_k=8, inter=512).
// ============================================================================

__global__ void __launch_bounds__(256) minicpm_moe_down_sum_q8_1_kernel(
    uint32_t down_type,
    const uint8_t* const* __restrict__ down_ptrs,
    uint64_t down_row_bytes,
    const float* __restrict__ topk_w,
    uint32_t top_k,
    const BlockQ8_1* __restrict__ act_q8_1,
    float* __restrict__ out,
    uint32_t hidden,
    uint32_t inter,
    const float* __restrict__ residual,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_gate) {
  extern __shared__ uint32_t s_raw32[];
  const uint32_t nb_i = inter >> 5;
  const uint32_t total_words = (top_k * nb_i * static_cast<uint32_t>(sizeof(BlockQ8_1))) >> 2;
  const uint32_t* a_src32 = reinterpret_cast<const uint32_t*>(act_q8_1);
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  pdl_wait_mc();
  for (uint32_t i = tid; i < total_words; i += 256u) {
    s_raw32[i] = a_src32[i];
  }
  __syncthreads();
  pdl_launch_dependents_mc();

  const uint32_t row = blockIdx.x * 8u + warp;
  if (row >= hidden) return;

  const BlockQ8_1* s_act = reinterpret_cast<const BlockQ8_1*>(s_raw32);
  float total = 0.0f;
  for (uint32_t k = 0u; k < top_k; ++k) {
    const uint8_t* d_base = down_ptrs[k];
    if (!d_base) continue;
    const float dv = dot_dispatch_q8_1_smem_warp(
        down_type, d_base + static_cast<size_t>(row) * down_row_bytes,
        s_act + static_cast<size_t>(k) * nb_i, inter, lane);
    if (lane == 0u) {
      total = fmaf(__ldg(topk_w + k), dv, total);
    }
  }
  if (lane == 0u) {
    if (shexp_out != nullptr) {
      const float g = (shexp_gate != nullptr) ? __ldg(shexp_gate) : 1.0f;
      total = fmaf(g, shexp_out[row], total);
    }
    if (residual != nullptr) {
      total += residual[row];
    }
    out[row] = total;
  }
}

// ============================================================================
// 3c & 3d. Multi-Token Prefill CSR-Grouped Q8_1 MoE (reads each active expert ONCE per <=8 tokens)
// ============================================================================

__global__ void __launch_bounds__(256) minicpm_moe_gate_up_swiglu_csr_q8_1_kernel(
    uint32_t gate_type,
    const uint8_t* const* __restrict__ gate_ptrs_e,
    uint64_t gate_row_bytes,
    uint32_t up_type,
    const uint8_t* const* __restrict__ up_ptrs_e,
    uint64_t up_row_bytes,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ tokens,
    const BlockQ8_1* __restrict__ x_q8_1,
    BlockQ8_1* __restrict__ act_csr_q8_1,
    uint32_t hidden,
    uint32_t inter) {
  const uint32_t e = blockIdx.y;
  const uint32_t start = offsets[e];
  const uint32_t end = offsets[e + 1u];
  if (start >= end) return;
  const uint8_t* g_base = gate_ptrs_e[e];
  const uint8_t* u_base = up_ptrs_e[e];
  if (!g_base || !u_base) return;

  extern __shared__ uint32_t s_raw32[];
  __shared__ float s_act[8][32];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t out_blk = blockIdx.x;
  const uint32_t row_base = out_blk * 32u;
  const uint32_t nb_h = hidden >> 5;
  const uint32_t nb_i = inter >> 5;
  const uint32_t x_words = (nb_h * static_cast<uint32_t>(sizeof(BlockQ8_1))) >> 2;
  BlockQ8_1* s_x_all = reinterpret_cast<BlockQ8_1*>(s_raw32);

  for (uint32_t c_start = start; c_start < end; c_start += 8u) {
    const uint32_t cnt = (end - c_start > 8u) ? 8u : (end - c_start);
    for (uint32_t slot = 0u; slot < cnt; ++slot) {
      const uint32_t t = tokens[c_start + slot];
      const uint32_t* src32 = reinterpret_cast<const uint32_t*>(x_q8_1 + static_cast<size_t>(t) * nb_h);
      uint32_t* dst32 = s_raw32 + static_cast<size_t>(slot) * x_words;
      for (uint32_t i = tid; i < x_words; i += 256u) dst32[i] = src32[i];
    }
    __syncthreads();

    // Compute 4 rows per warp across all `cnt` tokens (L1/L2 caches each expert row across all `cnt` tokens!).
#pragma unroll 1
    for (uint32_t r = 0u; r < 4u; ++r) {
      const uint32_t local_row = warp * 4u + r;
      const uint32_t row = row_base + local_row;
      if (row < inter) {
        const uint8_t* g_row = g_base + static_cast<size_t>(row) * gate_row_bytes;
        const uint8_t* u_row = u_base + static_cast<size_t>(row) * up_row_bytes;
        for (uint32_t slot = 0u; slot < cnt; ++slot) {
          const BlockQ8_1* sx = s_x_all + static_cast<size_t>(slot) * nb_h;
          const float gv = dot_dispatch_q8_1_smem_warp(gate_type, g_row, sx, hidden, lane);
          const float uv = dot_dispatch_q8_1_smem_warp(up_type, u_row, sx, hidden, lane);
          if (lane == 0u) s_act[slot][local_row] = silu_d(gv) * uv;
        }
      } else if (lane == 0u) {
        for (uint32_t slot = 0u; slot < cnt; ++slot) s_act[slot][local_row] = 0.0f;
      }
    }
    __syncthreads();

    // Each warp emits one token slot's BlockQ8_1 in parallel (up to 8 warps = 8 slots!).
    if (warp < cnt) {
      warp_emit_q8_1_mc(s_act[warp][lane],
                        act_csr_q8_1 + static_cast<size_t>(c_start + warp) * nb_i + out_blk,
                        lane);
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) minicpm_moe_down_sum_csr_q8_1_kernel(
    uint32_t down_type,
    const uint8_t* const* __restrict__ down_ptrs_e,
    uint64_t down_row_bytes,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ tokens,
    const float* __restrict__ weights,
    const BlockQ8_1* __restrict__ act_csr_q8_1,
    float* __restrict__ out,
    uint32_t hidden,
    uint32_t inter) {
  const uint32_t e = blockIdx.y;
  const uint32_t start = offsets[e];
  const uint32_t end = offsets[e + 1u];
  if (start >= end) return;
  const uint8_t* d_base = down_ptrs_e[e];
  if (!d_base) return;

  extern __shared__ uint32_t s_raw32[];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t row = blockIdx.x * 8u + warp;
  const uint32_t nb_i = inter >> 5;
  const uint32_t a_words = (nb_i * static_cast<uint32_t>(sizeof(BlockQ8_1))) >> 2;
  BlockQ8_1* s_a_all = reinterpret_cast<BlockQ8_1*>(s_raw32);

  for (uint32_t c_start = start; c_start < end; c_start += 8u) {
    const uint32_t cnt = (end - c_start > 8u) ? 8u : (end - c_start);
    const uint32_t copy_words = cnt * a_words;
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(act_csr_q8_1 + static_cast<size_t>(c_start) * nb_i);
    for (uint32_t i = tid; i < copy_words; i += 256u) s_raw32[i] = src32[i];
    __syncthreads();

    if (row < hidden) {
      const uint8_t* d_row = d_base + static_cast<size_t>(row) * down_row_bytes;
      for (uint32_t slot = 0u; slot < cnt; ++slot) {
        const float dv = dot_dispatch_q8_1_smem_warp(
            down_type, d_row, s_a_all + static_cast<size_t>(slot) * nb_i, inter, lane);
        if (lane == 0u) {
          const uint32_t t = tokens[c_start + slot];
          const float w = weights[c_start + slot];
          atomicAdd(&out[static_cast<size_t>(t) * hidden + row], w * dv);
        }
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// 4. Batched Residual + MoE + Gated Shared Expert Combine
// ============================================================================

__global__ void __launch_bounds__(256) minicpm_residual_shexp_combine_kernel(
    float* __restrict__ h,
    const float* __restrict__ moe,
    const float* __restrict__ shexp,
    const float* __restrict__ shexp_gate,
    uint32_t hidden) {
  const uint32_t t = blockIdx.y;
  const uint32_t d = blockIdx.x * 256u + threadIdx.x;
  if (d >= hidden) return;
  const size_t idx = static_cast<size_t>(t) * hidden + d;
  float v = moe[idx];
  if (shexp != nullptr) {
    const float g = (shexp_gate != nullptr) ? shexp_gate[t] : 1.0f;
    v = fmaf(g, shexp[idx], v);
  }
  h[idx] += v;
}

__global__ void __launch_bounds__(256) minicpm_swiglu_inplace_f32_kernel(
    float* __restrict__ gate_inout,
    const float* __restrict__ up,
    uint32_t total) {
  const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx >= total) return;
  gate_inout[idx] = silu_d(gate_inout[idx]) * up[idx];
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
inline bool minicpm_device_supports_pdl() noexcept {
  static std::atomic<int> cached[16] = {
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
  int v = cached[dev].load(std::memory_order_relaxed);
  if (v < 0) {
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
      v = (major >= 9) ? 1 : 0;
    } else {
      cudaGetLastError();
      v = 0;
    }
    cached[dev].store(v, std::memory_order_relaxed);
  }
  return v == 1;
}
#endif

} // namespace

// ============================================================================
// Public Host Utilities & CPU FP32 Golden Reference Oracles
// ============================================================================

uint64_t minicpm_quant_row_bytes(uint32_t ggml_type, uint32_t cols) noexcept {
  switch (ggml_type) {
    case 0u:  return static_cast<uint64_t>(cols) * 4ULL;
    case 1u:  return static_cast<uint64_t>(cols) * 2ULL;
    case 30u: return static_cast<uint64_t>(cols) * 2ULL;
    case 8u:  return (cols % 32u == 0u) ? (static_cast<uint64_t>(cols / 32u) * 34ULL) : 0ULL;
    case 10u: return (cols % 256u == 0u) ? (static_cast<uint64_t>(cols / 256u) * sizeof(BlockQ2K)) : 0ULL;
    case 11u: return (cols % 256u == 0u) ? (static_cast<uint64_t>(cols / 256u) * sizeof(BlockQ3K)) : 0ULL;
    case 12u: return (cols % 256u == 0u) ? (static_cast<uint64_t>(cols / 256u) * sizeof(BlockQ4K)) : 0ULL;
    case 13u: return (cols % 256u == 0u) ? (static_cast<uint64_t>(cols / 256u) * sizeof(BlockQ5K)) : 0ULL;
    case 14u: return (cols % 256u == 0u) ? (static_cast<uint64_t>(cols / 256u) * sizeof(BlockQ6K)) : 0ULL;
    case 23u: return (cols % 256u == 0u) ? (static_cast<uint64_t>(cols / 256u) * sizeof(BlockIQ4XS)) : 0ULL;
    default:  return 0ULL;
  }
}

bool minicpm_moe_type_supported(uint32_t ggml_type) noexcept {
  return ggml_type == 8u || ggml_type == 10u || ggml_type == 11u ||
         ggml_type == 12u || ggml_type == 13u || ggml_type == 14u || ggml_type == 23u;
}

int minicpm_embed_lookup_ref_f32(uint32_t ggml_type,
                                 const void* table,
                                 const int32_t* token_ids,
                                 float* out,
                                 uint32_t m_tokens,
                                 uint32_t vocab_size,
                                 uint32_t hidden_dim) noexcept {
  if (!table || !token_ids || !out || m_tokens == 0u || vocab_size == 0u || hidden_dim == 0u) {
    return -1;
  }
  const uint64_t rb = minicpm_quant_row_bytes(ggml_type, hidden_dim);
  if (rb == 0ULL) return -2;
  const uint8_t* base = static_cast<const uint8_t*>(table);

  for (uint32_t t = 0u; t < m_tokens; ++t) {
    float* dst = out + static_cast<size_t>(t) * hidden_dim;
    const int32_t tok = token_ids[t];
    if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) {
      std::memset(dst, 0, static_cast<size_t>(hidden_dim) * sizeof(float));
      continue;
    }
    const uint8_t* row = base + static_cast<size_t>(tok) * rb;
    if (ggml_type == 0u) {
      std::memcpy(dst, row, static_cast<size_t>(hidden_dim) * sizeof(float));
    } else if (ggml_type == 1u) {
      const uint16_t* s = reinterpret_cast<const uint16_t*>(row);
      for (uint32_t d = 0u; d < hidden_dim; ++d) dst[d] = fp16_bits_to_f32(s[d]);
    } else if (ggml_type == 30u) {
      const uint16_t* s = reinterpret_cast<const uint16_t*>(row);
      for (uint32_t d = 0u; d < hidden_dim; ++d) dst[d] = bf16_bits_to_f32(s[d]);
    } else if (ggml_type == 8u) {
      const BlockQ8_0* blks = reinterpret_cast<const BlockQ8_0*>(row);
      for (uint32_t b = 0u; b < hidden_dim / 32u; ++b) {
        const float d = fp16_bits_to_f32(blks[b].d);
        for (uint32_t l = 0u; l < 32u; ++l) dst[b * 32u + l] = d * static_cast<float>(blks[b].qs[l]);
      }
    } else if (ggml_type == 12u) {
      const BlockQ4K* blks = reinterpret_cast<const BlockQ4K*>(row);
      for (uint32_t sb = 0u; sb < hidden_dim / 256u; ++sb) {
        const float d = fp16_bits_to_f32(blks[sb].d);
        const float dm = fp16_bits_to_f32(blks[sb].dmin);
        for (int g = 0; g < 4; ++g) {
          uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
          unpack_qk_sc_min_mc(blks[sb].scales, 2 * g, sc0, m0);
          unpack_qk_sc_min_mc(blks[sb].scales, 2 * g + 1, sc1, m1);
          for (int l = 0; l < 32; ++l) {
            const uint8_t qb = blks[sb].qs[g * 32 + l];
            dst[sb * 256u + g * 64 + l] = d * static_cast<float>(sc0) * static_cast<float>(qb & 0x0Fu) - dm * static_cast<float>(m0);
            dst[sb * 256u + g * 64 + 32 + l] = d * static_cast<float>(sc1) * static_cast<float>(qb >> 4) - dm * static_cast<float>(m1);
          }
        }
      }
    } else if (ggml_type == 14u) {
      const BlockQ6K* blks = reinterpret_cast<const BlockQ6K*>(row);
      for (uint32_t sb = 0u; sb < hidden_dim / 256u; ++sb) {
        const float d = fp16_bits_to_f32(blks[sb].d);
        for (int n = 0; n < 2; ++n) {
          const int8_t* sc = blks[sb].scales + n * 8;
          for (int l = 0; l < 32; ++l) {
            const int is = l >> 4;
            const uint8_t ql0 = blks[sb].ql[n * 64 + l];
            const uint8_t ql1 = blks[sb].ql[n * 64 + l + 32];
            const uint8_t qh = blks[sb].qh[n * 32 + l];
            const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql0 >> 4) | (((qh >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql1 >> 4) | (((qh >> 6) & 3u) << 4)) - 32;
            dst[sb * 256u + n * 128 + l + 0] = d * static_cast<float>(sc[is + 0] * q1);
            dst[sb * 256u + n * 128 + l + 32] = d * static_cast<float>(sc[is + 2] * q2);
            dst[sb * 256u + n * 128 + l + 64] = d * static_cast<float>(sc[is + 4] * q3);
            dst[sb * 256u + n * 128 + l + 96] = d * static_cast<float>(sc[is + 6] * q4);
          }
        }
      }
    } else if (ggml_type == 13u) {
      const BlockQ5K* blks = reinterpret_cast<const BlockQ5K*>(row);
      for (uint32_t sb = 0u; sb < hidden_dim / 256u; ++sb) {
        const float d = fp16_bits_to_f32(blks[sb].d);
        const float dm = fp16_bits_to_f32(blks[sb].dmin);
        for (int g = 0; g < 4; ++g) {
          uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
          unpack_qk_sc_min_mc(blks[sb].scales, 2 * g, sc0, m0);
          unpack_qk_sc_min_mc(blks[sb].scales, 2 * g + 1, sc1, m1);
          for (int l = 0; l < 32; ++l) {
            const uint8_t qb = blks[sb].qs[g * 32 + l];
            const uint8_t hb = blks[sb].qh[l];
            const int q0 = static_cast<int>(qb & 0x0Fu) | (((hb >> (2 * g)) & 1u) << 4);
            const int q1 = static_cast<int>(qb >> 4) | (((hb >> (2 * g + 1)) & 1u) << 4);
            dst[sb * 256u + g * 64 + l] = d * static_cast<float>(sc0 * q0) - dm * static_cast<float>(m0);
            dst[sb * 256u + g * 64 + 32 + l] = d * static_cast<float>(sc1 * q1) - dm * static_cast<float>(m1);
          }
        }
      }
    } else if (ggml_type == 11u) {
      const BlockQ3K* blks = reinterpret_cast<const BlockQ3K*>(row);
      for (uint32_t sb = 0u; sb < hidden_dim / 256u; ++sb) {
        const float d = fp16_bits_to_f32(blks[sb].d);
        for (int n = 0; n < 2; ++n) {
          for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < 32; ++l) {
              const int q_low = (blks[sb].qs[n * 32 + l] >> (2 * j)) & 3;
              const int q = q_low - ((blks[sb].hmask[l] & (1u << (n * 4 + j))) ? 0 : 4);
              const int sc = unpack_q3k_sc_mc(blks[sb].scales, n * 8 + 2 * j + (l >> 4));
              dst[sb * 256u + n * 128 + j * 32 + l] = d * static_cast<float>(sc * q);
            }
          }
        }
      }
    } else if (ggml_type == 10u) {
      const BlockQ2K* blks = reinterpret_cast<const BlockQ2K*>(row);
      for (uint32_t sb = 0u; sb < hidden_dim / 256u; ++sb) {
        const float d = fp16_bits_to_f32(blks[sb].d);
        const float dm = fp16_bits_to_f32(blks[sb].dmin);
        for (int n = 0; n < 2; ++n) {
          for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < 32; ++l) {
              const uint8_t scb = blks[sb].scales[n * 8 + 2 * j + (l >> 4)];
              const int q = (blks[sb].qs[n * 32 + l] >> (2 * j)) & 3;
              dst[sb * 256u + n * 128 + j * 32 + l] =
                  d * static_cast<float>((scb & 0x0Fu) * q) - dm * static_cast<float>(scb >> 4);
            }
          }
        }
      }
    } else if (ggml_type == 23u) {
      const BlockIQ4XS* blks = reinterpret_cast<const BlockIQ4XS*>(row);
      for (uint32_t sb = 0u; sb < hidden_dim / 256u; ++sb) {
        const float d = fp16_bits_to_f32(blks[sb].d);
        for (int ib = 0; ib < 8; ++ib) {
          const int ls = static_cast<int>(((blks[sb].scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                          (((blks[sb].scales_h >> (2 * ib)) & 3u) << 4));
          const float dl = d * static_cast<float>(ls - 32);
          for (int l = 0; l < 16; ++l) {
            const uint8_t qb = blks[sb].qs[ib * 16 + l];
            dst[sb * 256u + ib * 32 + l] = dl * static_cast<float>(iq4nl_val_mc(qb & 0x0Fu));
            dst[sb * 256u + ib * 32 + 16 + l] = dl * static_cast<float>(iq4nl_val_mc(qb >> 4));
          }
        }
      }
    }
  }
  return 0;
}

void minicpm_gdn_prefill_ref_f32(const float* qkv,
                                 const float* z,
                                 const float* alpha,
                                 const float* beta,
                                 const float* conv_w,
                                 const float* ssm_a,
                                 const float* ssm_dt,
                                 const float* ssm_norm,
                                 float* conv_state,
                                 float* state,
                                 float* out,
                                 uint32_t m_tokens,
                                 float rms_eps) noexcept {
  if (!qkv || !z || !alpha || !beta || !conv_w || !ssm_a || !ssm_dt || !ssm_norm ||
      !conv_state || !state || !out || m_tokens == 0u) {
    return;
  }
  constexpr uint32_t kChannels = 8192u;
  constexpr uint32_t kDim = 128u;
  constexpr uint32_t kKeyHeads = 16u;
  constexpr uint32_t kValHeads = 32u;
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(kDim));
  auto silu_h = [](float x) -> float { return x / (1.0f + std::exp(-x)); };
  auto sig_h = [](float x) -> float { return 1.0f / (1.0f + std::exp(-x)); };
  auto sp_h = [](float x) -> float { return (x > 20.0f) ? x : std::log1p(std::exp(x)); };

  std::vector<float> conv_out(kChannels);
  std::vector<float> qn(kDim), kn(kDim), o_head(kDim);

  for (uint32_t t = 0u; t < m_tokens; ++t) {
    const float* in_t = qkv + static_cast<size_t>(t) * kChannels;
    for (uint32_t c = 0u; c < kChannels; ++c) {
      const float s0 = conv_state[1u * kChannels + c];
      const float s1 = conv_state[2u * kChannels + c];
      const float s2 = conv_state[3u * kChannels + c];
      const float s3 = in_t[c];
      conv_state[0u * kChannels + c] = s0;
      conv_state[1u * kChannels + c] = s1;
      conv_state[2u * kChannels + c] = s2;
      conv_state[3u * kChannels + c] = s3;
      const float* w = conv_w + static_cast<size_t>(c) * 4u;
      const double acc = static_cast<double>(s0) * w[0] + static_cast<double>(s1) * w[1] +
                         static_cast<double>(s2) * w[2] + static_cast<double>(s3) * w[3];
      conv_out[c] = silu_h(static_cast<float>(acc));
    }

    for (uint32_t vh = 0u; vh < kValHeads; ++vh) {
      const uint32_t kh = vh % kKeyHeads;
      double q_ss = 0.0, k_ss = 0.0;
      for (uint32_t d = 0u; d < kDim; ++d) {
        const float qv = conv_out[kh * kDim + d];
        const float kv = conv_out[2048u + kh * kDim + d];
        q_ss += static_cast<double>(qv) * qv;
        k_ss += static_cast<double>(kv) * kv;
      }
      const float q_inv = (1.0f / std::sqrt(static_cast<float>(q_ss) + rms_eps)) * q_scale;
      const float k_inv = 1.0f / std::sqrt(static_cast<float>(k_ss) + rms_eps);
      for (uint32_t d = 0u; d < kDim; ++d) {
        qn[d] = conv_out[kh * kDim + d] * q_inv;
        kn[d] = conv_out[2048u + kh * kDim + d] * k_inv;
      }

      const float b_val = sig_h(beta[static_cast<size_t>(t) * kValHeads + vh]);
      const float g = std::exp(ssm_a[vh] * sp_h(alpha[static_cast<size_t>(t) * kValHeads + vh] + ssm_dt[vh]));
      float* st = state + static_cast<size_t>(vh) * kDim * kDim;

      double o_ss = 0.0;
      for (uint32_t iv = 0u; iv < kDim; ++iv) {
        float* srow = st + static_cast<size_t>(iv) * kDim;
        double sk = 0.0;
        for (uint32_t ik = 0u; ik < kDim; ++ik) {
          srow[ik] *= g;
          sk += static_cast<double>(srow[ik]) * kn[ik];
        }
        const float delta = b_val * (conv_out[4096u + vh * kDim + iv] - static_cast<float>(sk));
        double o = 0.0;
        for (uint32_t ik = 0u; ik < kDim; ++ik) {
          srow[ik] += delta * kn[ik];
          o += static_cast<double>(srow[ik]) * qn[ik];
        }
        o_head[iv] = static_cast<float>(o);
        o_ss += o * o;
      }

      const float o_inv = 1.0f / std::sqrt(static_cast<float>(o_ss / kDim) + rms_eps);
      for (uint32_t iv = 0u; iv < kDim; ++iv) {
        const float zv = z[static_cast<size_t>(t) * 4096u + vh * kDim + iv];
        out[static_cast<size_t>(t) * 4096u + vh * kDim + iv] = (o_head[iv] * o_inv * ssm_norm[iv]) * silu_h(zv);
      }
    }
  }
}

namespace {

int ref_mmvq_dispatch_1col(uint32_t ggml_type,
                           const uint8_t* w,
                           const BlockQ8_1* x,
                           float* y,
                           uint32_t rows,
                           uint32_t cols) noexcept {
  switch (ggml_type) {
    case 8u:  mmvq_q8_0_q8_1_ref(reinterpret_cast<const BlockQ8_0*>(w), x, y, rows, cols, 1u); return 0;
    case 10u: mmvq_q2_k_q8_1_ref(reinterpret_cast<const BlockQ2K*>(w), x, y, rows, cols, 1u); return 0;
    case 11u: mmvq_q3_k_q8_1_ref(reinterpret_cast<const BlockQ3K*>(w), x, y, rows, cols, 1u); return 0;
    case 12u: mmvq_q4_k_q8_1_ref(reinterpret_cast<const BlockQ4K*>(w), x, y, rows, cols, 1u); return 0;
    case 13u: mmvq_q5_k_q8_1_ref(reinterpret_cast<const BlockQ5K*>(w), x, y, rows, cols, 1u); return 0;
    case 14u: mmvq_q6_k_q8_1_ref(reinterpret_cast<const BlockQ6K*>(w), x, y, rows, cols, 1u); return 0;
    case 23u: mmvq_iq4_xs_q8_1_ref(reinterpret_cast<const BlockIQ4XS*>(w), x, y, rows, cols, 1u); return 0;
    default:  return -2;
  }
}

} // namespace

int minicpm_moe_gate_up_swiglu_q8_1_ref(uint32_t gate_type,
                                        const uint8_t* const* gate_ptrs,
                                        uint32_t up_type,
                                        const uint8_t* const* up_ptrs,
                                        const BlockQ8_1* x_q8_1,
                                        BlockQ8_1* act_q8_1,
                                        uint32_t top_k,
                                        uint32_t hidden,
                                        uint32_t inter) noexcept {
  if (!gate_ptrs || !up_ptrs || !x_q8_1 || !act_q8_1 || top_k == 0u || hidden == 0u ||
      inter == 0u || (inter % 32u) != 0u) {
    return -1;
  }
  const uint32_t nb_i = inter / 32u;
  std::vector<float> g(inter), u(inter), act(inter);
  for (uint32_t k = 0u; k < top_k; ++k) {
    if (!gate_ptrs[k] || !up_ptrs[k]) {
      std::memset(act_q8_1 + static_cast<size_t>(k) * nb_i, 0, static_cast<size_t>(nb_i) * sizeof(BlockQ8_1));
      continue;
    }
    if (ref_mmvq_dispatch_1col(gate_type, gate_ptrs[k], x_q8_1, g.data(), inter, hidden) != 0) return -2;
    if (ref_mmvq_dispatch_1col(up_type, up_ptrs[k], x_q8_1, u.data(), inter, hidden) != 0) return -2;
    for (uint32_t i = 0u; i < inter; ++i) {
      act[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
    }
    quantize_f32_to_q8_1_ref(act.data(), act_q8_1 + static_cast<size_t>(k) * nb_i, 1u, inter);
  }
  return 0;
}

int minicpm_moe_down_sum_q8_1_ref(uint32_t down_type,
                                  const uint8_t* const* down_ptrs,
                                  const float* topk_w,
                                  const BlockQ8_1* act_q8_1,
                                  float* out,
                                  uint32_t top_k,
                                  uint32_t hidden,
                                  uint32_t inter,
                                  const float* residual,
                                  const float* shexp_out,
                                  const float* shexp_gate) noexcept {
  if (!down_ptrs || !topk_w || !act_q8_1 || !out || top_k == 0u || hidden == 0u || inter == 0u) {
    return -1;
  }
  const uint32_t nb_i = inter / 32u;
  std::vector<double> acc(hidden, 0.0);
  std::vector<float> tmp(hidden, 0.0f);
  for (uint32_t k = 0u; k < top_k; ++k) {
    if (!down_ptrs[k]) continue;
    if (ref_mmvq_dispatch_1col(down_type, down_ptrs[k], act_q8_1 + static_cast<size_t>(k) * nb_i,
                               tmp.data(), hidden, inter) != 0) {
      return -2;
    }
    for (uint32_t r = 0u; r < hidden; ++r) {
      acc[r] += static_cast<double>(topk_w[k]) * static_cast<double>(tmp[r]);
    }
  }
  const float sg = (shexp_gate != nullptr) ? *shexp_gate : 1.0f;
  for (uint32_t r = 0u; r < hidden; ++r) {
    double v = acc[r];
    if (shexp_out != nullptr) v += static_cast<double>(sg) * static_cast<double>(shexp_out[r]);
    if (residual != nullptr) v += static_cast<double>(residual[r]);
    out[r] = static_cast<float>(v);
  }
  return 0;
}

// ============================================================================
// CUDA Launchers
// ============================================================================

int launch_minicpm_embed_lookup_f32(uint32_t ggml_type,
                                    const void* d_table,
                                    const int32_t* d_token_ids,
                                    float* d_out,
                                    uint32_t m_tokens,
                                    uint32_t vocab_size,
                                    uint32_t hidden_dim,
                                    void* stream) noexcept {
  if (!d_table || !d_token_ids || !d_out || m_tokens == 0u || vocab_size == 0u || hidden_dim == 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t rb = minicpm_quant_row_bytes(ggml_type, hidden_dim);
  if (rb == 0ULL) return static_cast<int>(cudaErrorInvalidValue);
  minicpm_embed_lookup_kernel<<<m_tokens, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
      ggml_type, static_cast<const uint8_t*>(d_table), rb, d_token_ids, d_out, vocab_size, hidden_dim);
  return static_cast<int>(cudaGetLastError());
}

int launch_minicpm_gdn_step_f32(const float* d_qkv,
                                const float* d_z,
                                const float* d_alpha,
                                const float* d_beta,
                                const float* d_conv_w,
                                const float* d_ssm_a,
                                const float* d_ssm_dt,
                                const float* d_ssm_norm,
                                float* d_conv_state,
                                float* d_state,
                                float* d_qkv_scratch,
                                float* d_out,
                                float rms_eps,
                                void* stream) noexcept {
  if (!d_qkv || !d_z || !d_alpha || !d_beta || !d_conv_w || !d_ssm_a || !d_ssm_dt ||
      !d_ssm_norm || !d_conv_state || !d_state || !d_qkv_scratch || !d_out ||
      !std::isfinite(rms_eps) || rms_eps < 0.0f) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t cs = static_cast<cudaStream_t>(stream);
  minicpm_gdn_conv1d_silu_kernel<<<32u, 256u, 0, cs>>>(
      d_qkv, d_conv_w, d_conv_state, d_qkv_scratch, 1u, 8192u);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return static_cast<int>(err);
  minicpm_gdn_recurrence_kernel<false><<<32u, 256u, 0, cs>>>(
      d_qkv_scratch, d_z, d_alpha, d_beta, d_ssm_a, d_ssm_dt, d_ssm_norm,
      d_state, d_out, 1u, rms_eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_minicpm_gdn_prefill_f32(const float* d_qkv,
                                   const float* d_z,
                                   const float* d_alpha,
                                   const float* d_beta,
                                   const float* d_conv_w,
                                   const float* d_ssm_a,
                                   const float* d_ssm_dt,
                                   const float* d_ssm_norm,
                                   float* d_conv_state,
                                   float* d_state,
                                   float* d_qkv_scratch_m,
                                   float* d_out,
                                   uint32_t m_tokens,
                                   float rms_eps,
                                   void* stream) noexcept {
  if (!d_qkv || !d_z || !d_alpha || !d_beta || !d_conv_w || !d_ssm_a || !d_ssm_dt ||
      !d_ssm_norm || !d_conv_state || !d_state || !d_qkv_scratch_m || !d_out ||
      m_tokens == 0u || !std::isfinite(rms_eps) || rms_eps < 0.0f) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t cs = static_cast<cudaStream_t>(stream);
  minicpm_gdn_conv1d_silu_kernel<<<32u, 256u, 0, cs>>>(
      d_qkv, d_conv_w, d_conv_state, d_qkv_scratch_m, m_tokens, 8192u);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return static_cast<int>(err);
  minicpm_gdn_recurrence_kernel<true><<<32u, 256u, 0, cs>>>(
      d_qkv_scratch_m, d_z, d_alpha, d_beta, d_ssm_a, d_ssm_dt, d_ssm_norm,
      d_state, d_out, m_tokens, rms_eps);
  return static_cast<int>(cudaGetLastError());
}

namespace {
inline bool is_moe_dp4a_type(uint32_t t) noexcept {
  return minicpm_moe_type_supported(t);
}
} // namespace

int launch_minicpm_moe_gate_up_swiglu_q8_1(uint32_t gate_type,
                                           const uint8_t* const* d_gate_ptrs,
                                           uint32_t up_type,
                                           const uint8_t* const* d_up_ptrs,
                                           const BlockQ8_1* d_x_q8_1,
                                           BlockQ8_1* d_act_q8_1,
                                           uint32_t top_k,
                                           uint32_t hidden,
                                           uint32_t inter,
                                           void* stream,
                                           const uint8_t* const* d_miss_mask,
                                           const uint8_t* const* d_up_miss_mask,
                                           int32_t filter_mode) noexcept {
  if (!d_gate_ptrs || !d_up_ptrs || !d_x_q8_1 || !d_act_q8_1 ||
      !is_moe_dp4a_type(gate_type) || !is_moe_dp4a_type(up_type) ||
      top_k == 0u || hidden == 0u || inter == 0u || (inter % 32u) != 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t grb = minicpm_quant_row_bytes(gate_type, hidden);
  const uint64_t urb = minicpm_quant_row_bytes(up_type, hidden);
  if (grb == 0ULL || urb == 0ULL) return static_cast<int>(cudaErrorInvalidValue);

  const size_t smem = static_cast<size_t>(hidden >> 5) * sizeof(BlockQ8_1);
  if (smem > 44u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid(inter >> 5, top_k);
  const dim3 block(256u);
  const cudaStream_t cs = static_cast<cudaStream_t>(stream);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  if (minicpm_device_supports_pdl() && filter_mode == 0) {
    cudaLaunchAttribute attrs[1]{};
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = cs;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    return static_cast<int>(cudaLaunchKernelEx(
        &cfg, minicpm_moe_gate_up_swiglu_q8_1_kernel,
        gate_type, d_gate_ptrs, grb, up_type, d_up_ptrs, urb,
        d_x_q8_1, d_act_q8_1, hidden, inter, d_miss_mask, d_up_miss_mask, filter_mode));
  }
#endif
  minicpm_moe_gate_up_swiglu_q8_1_kernel<<<grid, block, smem, cs>>>(
      gate_type, d_gate_ptrs, grb, up_type, d_up_ptrs, urb,
      d_x_q8_1, d_act_q8_1, hidden, inter, d_miss_mask, d_up_miss_mask, filter_mode);
  return static_cast<int>(cudaGetLastError());
}

int launch_minicpm_moe_down_sum_q8_1(uint32_t down_type,
                                     const uint8_t* const* d_down_ptrs,
                                     const float* d_topk_w,
                                     const BlockQ8_1* d_act_q8_1,
                                     float* d_out,
                                     uint32_t top_k,
                                     uint32_t hidden,
                                     uint32_t inter,
                                     const float* d_residual,
                                     const float* d_shexp_out,
                                     const float* d_shexp_gate,
                                     void* stream) noexcept {
  if (!d_down_ptrs || !d_topk_w || !d_act_q8_1 || !d_out ||
      !is_moe_dp4a_type(down_type) || top_k == 0u || hidden == 0u || inter == 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t drb = minicpm_quant_row_bytes(down_type, inter);
  if (drb == 0ULL) return static_cast<int>(cudaErrorInvalidValue);
  const size_t smem = static_cast<size_t>(top_k) * static_cast<size_t>(inter >> 5) * sizeof(BlockQ8_1);
  if (smem > 44u * 1024u) return static_cast<int>(cudaErrorInvalidValue);

  const dim3 grid((hidden + 7u) / 8u);
  const dim3 block(256u);
  const cudaStream_t cs = static_cast<cudaStream_t>(stream);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  if (minicpm_device_supports_pdl()) {
    cudaLaunchAttribute attrs[1]{};
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = cs;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    return static_cast<int>(cudaLaunchKernelEx(
        &cfg, minicpm_moe_down_sum_q8_1_kernel,
        down_type, d_down_ptrs, drb, d_topk_w, top_k, d_act_q8_1, d_out,
        hidden, inter, d_residual, d_shexp_out, d_shexp_gate));
  }
#endif
  minicpm_moe_down_sum_q8_1_kernel<<<grid, block, smem, cs>>>(
      down_type, d_down_ptrs, drb, d_topk_w, top_k, d_act_q8_1, d_out,
      hidden, inter, d_residual, d_shexp_out, d_shexp_gate);
  return static_cast<int>(cudaGetLastError());
}

int launch_minicpm_moe_gate_up_swiglu_csr_q8_1(uint32_t gate_type,
                                               const uint8_t* const* d_gate_ptrs_e,
                                               uint32_t up_type,
                                               const uint8_t* const* d_up_ptrs_e,
                                               const uint32_t* d_offsets,
                                               const uint32_t* d_tokens,
                                               uint32_t num_experts,
                                               const BlockQ8_1* d_x_q8_1,
                                               BlockQ8_1* d_act_csr_q8_1,
                                               uint32_t hidden,
                                               uint32_t inter,
                                               void* stream) noexcept {
  if (!d_gate_ptrs_e || !d_up_ptrs_e || !d_offsets || !d_tokens || !d_x_q8_1 || !d_act_csr_q8_1 ||
      !is_moe_dp4a_type(gate_type) || !is_moe_dp4a_type(up_type) ||
      num_experts == 0u || hidden == 0u || inter == 0u || (inter % 32u) != 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t grb = minicpm_quant_row_bytes(gate_type, hidden);
  const uint64_t urb = minicpm_quant_row_bytes(up_type, hidden);
  if (grb == 0ULL || urb == 0ULL) return static_cast<int>(cudaErrorInvalidValue);

  const size_t smem = 8u * static_cast<size_t>(hidden >> 5) * sizeof(BlockQ8_1);
  if (smem > 44u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid(inter >> 5, num_experts);
  minicpm_moe_gate_up_swiglu_csr_q8_1_kernel<<<grid, 256u, smem, static_cast<cudaStream_t>(stream)>>>(
      gate_type, d_gate_ptrs_e, grb, up_type, d_up_ptrs_e, urb,
      d_offsets, d_tokens, d_x_q8_1, d_act_csr_q8_1, hidden, inter);
  return static_cast<int>(cudaGetLastError());
}

int launch_minicpm_moe_down_sum_csr_q8_1(uint32_t down_type,
                                         const uint8_t* const* d_down_ptrs_e,
                                         const uint32_t* d_offsets,
                                         const uint32_t* d_tokens,
                                         const float* d_weights,
                                         uint32_t num_experts,
                                         uint32_t m_tokens,
                                         const BlockQ8_1* d_act_csr_q8_1,
                                         float* d_out,
                                         uint32_t hidden,
                                         uint32_t inter,
                                         void* stream) noexcept {
  if (!d_down_ptrs_e || !d_offsets || !d_tokens || !d_weights || !d_act_csr_q8_1 || !d_out ||
      !is_moe_dp4a_type(down_type) || num_experts == 0u || m_tokens == 0u || hidden == 0u || inter == 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t drb = minicpm_quant_row_bytes(down_type, inter);
  if (drb == 0ULL) return static_cast<int>(cudaErrorInvalidValue);

  const size_t smem = 8u * static_cast<size_t>(inter >> 5) * sizeof(BlockQ8_1);
  if (smem > 44u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  cudaStream_t cs = static_cast<cudaStream_t>(stream);
  cudaError_t err = cudaMemsetAsync(d_out, 0, static_cast<size_t>(m_tokens) * hidden * sizeof(float), cs);
  if (err != cudaSuccess) return static_cast<int>(err);
  const dim3 grid((hidden + 7u) / 8u, num_experts);
  minicpm_moe_down_sum_csr_q8_1_kernel<<<grid, 256u, smem, cs>>>(
      down_type, d_down_ptrs_e, drb, d_offsets, d_tokens, d_weights, d_act_csr_q8_1, d_out, hidden, inter);
  return static_cast<int>(cudaGetLastError());
}

int launch_minicpm_residual_shexp_combine_f32(float* d_h,
                                              const float* d_moe,
                                              const float* d_shexp,
                                              const float* d_shexp_gate,
                                              uint32_t m_tokens,
                                              uint32_t hidden,
                                              void* stream) noexcept {
  if (!d_h || !d_moe || m_tokens == 0u || hidden == 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid((hidden + 255u) / 256u, m_tokens);
  minicpm_residual_shexp_combine_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
      d_h, d_moe, d_shexp, d_shexp_gate, hidden);
  return static_cast<int>(cudaGetLastError());
}

int launch_minicpm_swiglu_inplace_f32(float* d_gate_inout,
                                      const float* d_up,
                                      uint32_t m_tokens,
                                      uint32_t dim,
                                      void* stream) noexcept {
  if (!d_gate_inout || !d_up || m_tokens == 0u || dim == 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t total64 = static_cast<uint64_t>(m_tokens) * dim;
  if (total64 > 0xFFFFFFFFULL) return static_cast<int>(cudaErrorInvalidValue);
  const uint32_t total = static_cast<uint32_t>(total64);
  minicpm_swiglu_inplace_f32_kernel<<<(total + 255u) / 256u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
      d_gate_inout, d_up, total);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
