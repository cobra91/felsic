// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_qwen4_moe.hpp"

#include "felsic_kernels/omni_iq3s_grid.hpp"
#include "felsic_kernels/omni_kquant.hpp"
#include "felsic_kernels/omni_quant_dispatch.hpp"
#include "internal/sm86_primitives.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace felsic::kernels {

namespace {

__device__ __forceinline__ float fp16_to_f32_d(uint16_t h) {
  __half_raw raw;
  raw.x = h;
  return __half2float(*reinterpret_cast<const __half*>(&raw));
}

__device__ __forceinline__ float silu_d(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ void pdl_wait_d() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents_d() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ float warp_sum_d(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ void get_q4k_scale_min(int j, const uint8_t* q, uint8_t& sc, uint8_t& mn) {
  if (j < 4) {
    sc = q[j] & 63u;
    mn = q[j + 4] & 63u;
  } else {
    sc = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
    mn = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

// Fast branchless Q8_0 4-weight decode via IEEE-754 mantissa insertion (32768 + byte - 32896 = signed int8).
__device__ __forceinline__ float q8_0_dot4_d(uint32_t q_u32, float s, float back, float4 xv) {
  const uint32_t qu = q_u32 ^ 0x80808080u;
  const float w0 = fmaf(__uint_as_float(__byte_perm(qu, 0x47000000u, 0x7504)), s, back);
  const float w1 = fmaf(__uint_as_float(__byte_perm(qu, 0x47000000u, 0x7514)), s, back);
  const float w2 = fmaf(__uint_as_float(__byte_perm(qu, 0x47000000u, 0x7524)), s, back);
  const float w3 = fmaf(__uint_as_float(__byte_perm(qu, 0x47000000u, 0x7534)), s, back);
  return fmaf(w3, xv.w, fmaf(w2, xv.z, fmaf(w1, xv.y, w0 * xv.x)));
}

// Warp-cooperative dot product between 1 quantized row and SMEM vector s_x[0..cols-1].
__device__ __forceinline__ float dot_quant_row_smem(uint32_t ggml_type,
                                                    const uint8_t* __restrict__ row_ptr,
                                                    const float* __restrict__ s_x,
                                                    uint32_t cols,
                                                    uint32_t lane) {
  float acc = 0.0f;

  if (ggml_type == 8u) { // Q8_0 (32 weights / 34 B) — 2-byte aligned uint32 loads + __funnelshift_r!
    const uint32_t bpr = cols >> 5;
    const float4* x4 = reinterpret_cast<const float4*>(s_x);
    for (uint32_t b = lane; b < bpr; b += 32u) {
      const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34u;
      const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(blk);
      const float s = fp16_to_f32_d(d_bits);
      const float back = -32896.0f * s;
      const uint32_t odd = reinterpret_cast<uintptr_t>(blk + 2) & 2u;
      const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk + 2 - odd);
      float bacc = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t lo = p32[j];
        const uint32_t hi = odd
            ? ((j < 7 || b + 1u < bpr)
                   ? p32[j + 1]
                   : static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk + 32)))
            : 0u;
        const uint32_t q = odd ? __funnelshift_r(lo, hi, 16) : lo;
        bacc += q8_0_dot4_d(q, s, back, x4[b * 8u + j]);
      }
      acc += bacc;
    }
  } else if (ggml_type == 12u) { // Q4_K (256 weights / 144 B)
    const uint32_t bpr = cols >> 8;
    const BlockQ4K* row = reinterpret_cast<const BlockQ4K*>(row_ptr);
    for (uint32_t b = 0; b < bpr; ++b) {
      const BlockQ4K* blk = row + b;
      const float d = fp16_to_f32_d(blk->d);
      const float dmin = fp16_to_f32_d(blk->dmin);
      const uint32_t chunk = lane >> 3;   // 0..3 (each chunk = 64 weights)
      const uint32_t sub = lane & 7u;     // 0..7 (4 elements low + 4 elements high)
      uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
      get_q4k_scale_min(static_cast<int>(chunk * 2u), blk->scales, sc0, mn0);
      get_q4k_scale_min(static_cast<int>(chunk * 2u + 1u), blk->scales, sc1, mn1);
      const float d1 = d * static_cast<float>(sc0);
      const float m1 = dmin * static_cast<float>(mn0);
      const float d2 = d * static_cast<float>(sc1);
      const float m2 = dmin * static_cast<float>(mn1);
      const float* xb = s_x + b * 256u + chunk * 64u + sub * 4u;
      const uint8_t* qp = blk->qs + chunk * 32u + sub * 4u;
      float bacc = 0.0f;
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const uint8_t qbyte = qp[l];
        bacc = fmaf(d1 * static_cast<float>(qbyte & 0x0Fu) - m1, xb[l], bacc);
        bacc = fmaf(d2 * static_cast<float>(qbyte >> 4) - m2, xb[32u + l], bacc);
      }
      acc += bacc;
    }
  } else if (ggml_type == 23u) { // IQ4_XS (256 weights / 136 B) — branchless register LUT (zero const serialization!)
    const uint32_t bpr = cols >> 8;
    const BlockIQ4XS* row = reinterpret_cast<const BlockIQ4XS*>(row_ptr);
    for (uint32_t b = 0; b < bpr; ++b) {
      const BlockIQ4XS* blk = row + b;
      const float d = fp16_to_f32_d(blk->d);
      const uint16_t sh = blk->scales_h;
      const uint32_t ib = lane >> 2;      // 0..7 (each ib = 32 weights)
      const uint32_t sub = lane & 3u;     // 0..3 (4 pairs)
      const int ls = static_cast<int>(((blk->scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) |
                                      (((sh >> (2u * ib)) & 3u) << 4));
      const float dl = d * static_cast<float>(ls - 32);
      const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + ib * 16u + sub * 4u);
      const float* xb = s_x + b * 256u + ib * 32u + sub * 4u;
      const float4 x_lo = *reinterpret_cast<const float4*>(xb);
      const float4 x_hi = *reinterpret_cast<const float4*>(xb + 16u);
      auto iq4nl_reg = [](uint32_t n) -> float {
        const uint32_t w = (n & 8u)
            ? ((n & 4u) ? 0x71594535u : 0x26190D01u)
            : ((n & 4u) ? 0xF6EADDCFu : 0xBFAD9881u);
        return static_cast<float>(static_cast<int8_t>((w >> ((n & 3u) * 8u)) & 0xFFu));
      };
      float bacc = 0.0f;
      bacc = fmaf(iq4nl_reg(q4 & 0x0Fu), x_lo.x, bacc);
      bacc = fmaf(iq4nl_reg((q4 >> 4) & 0x0Fu), x_hi.x, bacc);
      bacc = fmaf(iq4nl_reg((q4 >> 8) & 0x0Fu), x_lo.y, bacc);
      bacc = fmaf(iq4nl_reg((q4 >> 12) & 0x0Fu), x_hi.y, bacc);
      bacc = fmaf(iq4nl_reg((q4 >> 16) & 0x0Fu), x_lo.z, bacc);
      bacc = fmaf(iq4nl_reg((q4 >> 20) & 0x0Fu), x_hi.z, bacc);
      bacc = fmaf(iq4nl_reg((q4 >> 24) & 0x0Fu), x_lo.w, bacc);
      bacc = fmaf(iq4nl_reg((q4 >> 28) & 0x0Fu), x_hi.w, bacc);
      acc += dl * bacc;
    }
  } else if (ggml_type == 21u) { // IQ3_S (256 weights / 110 B)
    const uint32_t bpr = cols >> 8;
    const BlockIQ3S* row = reinterpret_cast<const BlockIQ3S*>(row_ptr);
    for (uint32_t b = 0; b < bpr; ++b) {
      const BlockIQ3S* blk = row + b;
      const float d = fp16_to_f32_d(blk->d);
      const uint32_t ib32 = lane >> 2;    // 0..7
      const uint32_t q = lane & 3u;       // 0..3 (8 weights per lane)
      const uint32_t sc_byte = blk->scales[ib32 >> 1];
      const uint32_t sc_nib = (ib32 & 1u) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
      const float db = d * static_cast<float>(1u + 2u * sc_nib);
      const uint8_t qh = blk->qh[ib32];
      const uint32_t g_idx0 = static_cast<uint32_t>(blk->qs[ib32 * 8u + q * 2u]) |
                              ((static_cast<uint32_t>(qh) << (8u - q * 2u)) & 256u);
      const uint32_t g_idx1 = static_cast<uint32_t>(blk->qs[ib32 * 8u + q * 2u + 1u]) |
                              ((static_cast<uint32_t>(qh) << (7u - q * 2u)) & 256u);
      const uint32_t g0 = kIq3SGridDev[g_idx0];
      const uint32_t g1 = kIq3SGridDev[g_idx1];
      const uint8_t sgn = blk->signs[ib32 * 4u + q];
      const float* xb = s_x + b * 256u + lane * 8u;
      float bacc = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float v0 = static_cast<float>((g0 >> (j * 8)) & 0xFFu);
        const float v1 = static_cast<float>((g1 >> (j * 8)) & 0xFFu);
        bacc = fmaf((sgn & (1u << j)) ? -v0 : v0, xb[j], bacc);
        bacc = fmaf((sgn & (1u << (j + 4))) ? -v1 : v1, xb[j + 4], bacc);
      }
      acc += db * bacc;
    }
  }
  return warp_sum_d(acc);
}

// Grid: (ceil(inter / warps_per_blk), top_k)
// Loads x[0..hidden-1] ONCE into SMEM per block (shared across all warps in the block!).
template <int kWarpsPerBlock>
__global__ void qwen4_grouped_moe_gate_up_swiglu_kernel(uint32_t gate_type,
                                                        const uint8_t* __restrict__ gate_base,
                                                        uint64_t gate_exp_bytes,
                                                        uint64_t gate_row_bytes,
                                                        uint32_t up_type,
                                                        const uint8_t* __restrict__ up_base,
                                                        uint64_t up_exp_bytes,
                                                        uint64_t up_row_bytes,
                                                        const int32_t* __restrict__ topk_idx,
                                                        uint32_t num_experts,
                                                        const float* __restrict__ x,
                                                        float* __restrict__ act,
                                                        uint32_t hidden,
                                                        uint32_t inter) {
  extern __shared__ float s_x[];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t nthreads = kWarpsPerBlock * 32u;

  const uint32_t h4 = hidden >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float4* sx4 = reinterpret_cast<float4*>(s_x);
  pdl_wait_d();
  for (uint32_t i = tid; i < h4; i += nthreads) {
    sx4[i] = x4[i];
  }
  __syncthreads();
  pdl_launch_dependents_d();

  const uint32_t k = blockIdx.y;
  const int32_t raw_eid = topk_idx[k];
  const uint32_t eid = (raw_eid < 0) ? 0u : (static_cast<uint32_t>(raw_eid) >= num_experts ? (num_experts - 1u) : static_cast<uint32_t>(raw_eid));
  const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
  if (row >= inter) return;

  const uint8_t* g_row = gate_base + static_cast<size_t>(eid) * gate_exp_bytes + static_cast<size_t>(row) * gate_row_bytes;
  const uint8_t* u_row = up_base + static_cast<size_t>(eid) * up_exp_bytes + static_cast<size_t>(row) * up_row_bytes;

  const float gv = dot_quant_row_smem(gate_type, g_row, s_x, hidden, lane);
  const float uv = dot_quant_row_smem(up_type, u_row, s_x, hidden, lane);
  if (lane == 0) {
    act[static_cast<size_t>(k) * inter + row] = silu_d(gv) * uv;
  }
}

// Grid: (ceil(hidden / warps_per_blk))
// Loads ALL top_k act[k][0..inter-1] into SMEM ONCE (1 __syncthreads instead of 2*top_k!).
template <int kWarpsPerBlock>
__global__ void qwen4_grouped_moe_down_sum_kernel(uint32_t down_type,
                                                  const uint8_t* __restrict__ down_base,
                                                  uint64_t down_exp_bytes,
                                                  uint64_t down_row_bytes,
                                                  const int32_t* __restrict__ topk_idx,
                                                  const float* __restrict__ topk_w,
                                                  uint32_t num_experts,
                                                  uint32_t top_k,
                                                  const float* __restrict__ act,
                                                  float* __restrict__ out,
                                                  uint32_t hidden,
                                                  uint32_t inter) {
  extern __shared__ float s_act[];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t nthreads = kWarpsPerBlock * 32u;

  const uint32_t total4 = (top_k * inter) >> 2;
  const float4* a4 = reinterpret_cast<const float4*>(act);
  float4* sa4 = reinterpret_cast<float4*>(s_act);
  pdl_wait_d();
  for (uint32_t i = tid; i < total4; i += nthreads) {
    sa4[i] = a4[i];
  }
  __syncthreads();
  pdl_launch_dependents_d();

  const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
  if (row >= hidden) return;

  float total = 0.0f;
  for (uint32_t k = 0; k < top_k; ++k) {
    const int32_t raw_eid = topk_idx[k];
    const uint32_t eid = (raw_eid < 0) ? 0u : (static_cast<uint32_t>(raw_eid) >= num_experts ? (num_experts - 1u) : static_cast<uint32_t>(raw_eid));
    const uint8_t* d_row = down_base + static_cast<size_t>(eid) * down_exp_bytes + static_cast<size_t>(row) * down_row_bytes;
    const float dv = dot_quant_row_smem(down_type, d_row, s_act + static_cast<size_t>(k) * inter, inter, lane);
    if (lane == 0) {
      total = fmaf(topk_w[k], dv, total);
    }
  }
  if (lane == 0) {
    out[row] = total;
  }
}

__device__ __forceinline__ uint32_t iq4nl_byte_reg(uint32_t n) {
  const uint32_t w = (n & 8u)
      ? ((n & 4u) ? 0x71594535u : 0x26190D01u)
      : ((n & 4u) ? 0xF6EADDCFu : 0xBFAD9881u);
  return (w >> ((n & 3u) * 8u)) & 0xFFu;
}

template <int kWarpsPerBlock>
__global__ void qwen4_grouped_moe_gate_up_swiglu_iq4xs_dp4a_indirect_kernel(
    const uint8_t* const* __restrict__ gate_ptrs,
    uint64_t gate_row_bytes,
    const uint8_t* const* __restrict__ up_ptrs,
    uint64_t up_row_bytes,
    const float* __restrict__ x,
    float* __restrict__ act,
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
      pdl_launch_dependents_d();
      return;
    }
  }
  extern __shared__ uint8_t s_raw[];
  int8_t* s_xq = reinterpret_cast<int8_t*>(s_raw);
  float* s_xs = reinterpret_cast<float*>(s_raw + ((hidden + 15u) & ~15u));

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t ngroups = hidden >> 5;

  pdl_wait_d();
  for (uint32_t g = warp; g < ngroups; g += kWarpsPerBlock) {
    const float v = x[g * 32u + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
    s_xq[g * 32u + lane] = static_cast<int8_t>(qi);
    if (lane == 0) s_xs[g] = d;
  }
  __syncthreads();
  pdl_launch_dependents_d();

  const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
  if (row >= inter) return;

  const uint8_t* g_base = gate_ptrs[k];
  const uint8_t* u_base = up_ptrs[k];
  if (!g_base || !u_base) return;

  const uint32_t bpr = hidden >> 8;
  const BlockIQ4XS* g_row = reinterpret_cast<const BlockIQ4XS*>(g_base + static_cast<size_t>(row) * gate_row_bytes);
  const BlockIQ4XS* u_row = reinterpret_cast<const BlockIQ4XS*>(u_base + static_cast<size_t>(row) * up_row_bytes);
  const uint32_t ib = lane >> 2;
  const uint32_t sub = lane & 3u;

  float g_acc = 0.0f;
  float u_acc = 0.0f;
  for (uint32_t b = 0; b < bpr; ++b) {
    const int32_t x_lo4 = *reinterpret_cast<const int32_t*>(s_xq + b * 256u + ib * 32u + sub * 4u);
    const int32_t x_hi4 = *reinterpret_cast<const int32_t*>(s_xq + b * 256u + ib * 32u + 16u + sub * 4u);
    const float xs = s_xs[b * 8u + ib];

    {
      const BlockIQ4XS* blk = g_row + b;
      const float d = fp16_to_f32_d(blk->d);
      const int ls = static_cast<int>(((blk->scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) |
                                      (((blk->scales_h >> (2u * ib)) & 3u) << 4));
      const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + ib * 16u + sub * 4u);
      const uint32_t w_lo =
          iq4nl_byte_reg(q4 & 0x0Fu) |
          (iq4nl_byte_reg((q4 >> 8) & 0x0Fu) << 8) |
          (iq4nl_byte_reg((q4 >> 16) & 0x0Fu) << 16) |
          (iq4nl_byte_reg((q4 >> 24) & 0x0Fu) << 24);
      const uint32_t w_hi =
          iq4nl_byte_reg((q4 >> 4) & 0x0Fu) |
          (iq4nl_byte_reg((q4 >> 12) & 0x0Fu) << 8) |
          (iq4nl_byte_reg((q4 >> 20) & 0x0Fu) << 16) |
          (iq4nl_byte_reg((q4 >> 28) & 0x0Fu) << 24);
      int32_t idot = __dp4a(static_cast<int32_t>(w_lo), x_lo4, 0);
      idot = __dp4a(static_cast<int32_t>(w_hi), x_hi4, idot);
      g_acc = fmaf(d * static_cast<float>(ls - 32) * xs, static_cast<float>(idot), g_acc);
    }

    {
      const BlockIQ4XS* blk = u_row + b;
      const float d = fp16_to_f32_d(blk->d);
      const int ls = static_cast<int>(((blk->scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) |
                                      (((blk->scales_h >> (2u * ib)) & 3u) << 4));
      const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + ib * 16u + sub * 4u);
      const uint32_t w_lo =
          iq4nl_byte_reg(q4 & 0x0Fu) |
          (iq4nl_byte_reg((q4 >> 8) & 0x0Fu) << 8) |
          (iq4nl_byte_reg((q4 >> 16) & 0x0Fu) << 16) |
          (iq4nl_byte_reg((q4 >> 24) & 0x0Fu) << 24);
      const uint32_t w_hi =
          iq4nl_byte_reg((q4 >> 4) & 0x0Fu) |
          (iq4nl_byte_reg((q4 >> 12) & 0x0Fu) << 8) |
          (iq4nl_byte_reg((q4 >> 20) & 0x0Fu) << 16) |
          (iq4nl_byte_reg((q4 >> 28) & 0x0Fu) << 24);
      int32_t idot = __dp4a(static_cast<int32_t>(w_lo), x_lo4, 0);
      idot = __dp4a(static_cast<int32_t>(w_hi), x_hi4, idot);
      u_acc = fmaf(d * static_cast<float>(ls - 32) * xs, static_cast<float>(idot), u_acc);
    }
  }
  const float gv = warp_sum_d(g_acc);
  const float uv = warp_sum_d(u_acc);
  if (lane == 0) {
    act[static_cast<size_t>(k) * inter + row] = silu_d(gv) * uv;
  }
}

template <int kWarpsPerBlock>
__global__ void qwen4_grouped_moe_gate_up_swiglu_indirect_kernel(uint32_t gate_type,
                                                                 const uint8_t* const* __restrict__ gate_ptrs,
                                                                 uint64_t gate_row_bytes,
                                                                 uint32_t up_type,
                                                                 const uint8_t* const* __restrict__ up_ptrs,
                                                                 uint64_t up_row_bytes,
                                                                 const float* __restrict__ x,
                                                                 float* __restrict__ act,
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
      pdl_launch_dependents_d();
      return;
    }
  }
  extern __shared__ float s_x[];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t nthreads = kWarpsPerBlock * 32u;

  const uint32_t h4 = hidden >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float4* sx4 = reinterpret_cast<float4*>(s_x);
  pdl_wait_d();
  for (uint32_t i = tid; i < h4; i += nthreads) {
    sx4[i] = x4[i];
  }
  __syncthreads();
  pdl_launch_dependents_d();

  const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
  if (row >= inter) return;

  const uint8_t* g_base = gate_ptrs[k];
  const uint8_t* u_base = up_ptrs[k];
  if (!g_base || !u_base) return;
  const uint8_t* g_row = g_base + static_cast<size_t>(row) * gate_row_bytes;
  const uint8_t* u_row = u_base + static_cast<size_t>(row) * up_row_bytes;

  const float gv = dot_quant_row_smem(gate_type, g_row, s_x, hidden, lane);
  const float uv = dot_quant_row_smem(up_type, u_row, s_x, hidden, lane);
  if (lane == 0) {
    act[static_cast<size_t>(k) * inter + row] = silu_d(gv) * uv;
  }
}

template <int kWarpsPerBlock>
__global__ void qwen4_grouped_moe_down_sum_indirect_kernel(uint32_t down_type,
                                                           const uint8_t* const* __restrict__ down_ptrs,
                                                           uint64_t down_row_bytes,
                                                           const float* __restrict__ topk_w,
                                                           uint32_t top_k,
                                                           const float* __restrict__ act,
                                                           float* __restrict__ out,
                                                           uint32_t hidden,
                                                           uint32_t inter) {
  extern __shared__ float s_act[];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t nthreads = kWarpsPerBlock * 32u;

  const uint32_t total4 = (top_k * inter) >> 2;
  const float4* a4 = reinterpret_cast<const float4*>(act);
  float4* sa4 = reinterpret_cast<float4*>(s_act);
  pdl_wait_d();
  for (uint32_t i = tid; i < total4; i += nthreads) {
    sa4[i] = a4[i];
  }
  __syncthreads();
  pdl_launch_dependents_d();

  const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
  if (row >= hidden) return;

  float total = 0.0f;
  for (uint32_t k = 0; k < top_k; ++k) {
    const uint8_t* d_base = down_ptrs[k];
    if (!d_base) continue;
    const uint8_t* d_row = d_base + static_cast<size_t>(row) * down_row_bytes;
    const float dv = dot_quant_row_smem(down_type, d_row, s_act + static_cast<size_t>(k) * inter, inter, lane);
    if (lane == 0) {
      total = fmaf(topk_w[k], dv, total);
    }
  }
  if (lane == 0) {
    out[row] = total;
  }
}

__device__ __forceinline__ float dot_q8_0_row_q8_dp4a(const uint8_t* __restrict__ row_ptr,
                                                     const int8_t* __restrict__ s_xq,
                                                     const float* __restrict__ s_xs,
                                                     uint32_t cols,
                                                     uint32_t lane) {
  const uint32_t bpr = cols >> 5;
  const int32_t* xq32 = reinterpret_cast<const int32_t*>(s_xq);
  float acc = 0.0f;
  for (uint32_t b = lane; b < bpr; b += 32u) {
    const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34u;
    const float s = fp16_to_f32_d(*reinterpret_cast<const uint16_t*>(blk));
    const uint32_t odd = reinterpret_cast<uintptr_t>(blk + 2) & 2u;
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk + 2 - odd);
    int32_t idot = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t lo = p32[j];
      const uint32_t hi = odd
          ? ((j < 7 || b + 1u < bpr)
                 ? p32[j + 1]
                 : static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk + 32)))
          : 0u;
      const uint32_t q = odd ? __funnelshift_r(lo, hi, 16) : lo;
      idot = __dp4a(static_cast<int32_t>(q), xq32[b * 8u + j], idot);
    }
    acc = fmaf(s * s_xs[b], static_cast<float>(idot), acc);
  }
  return warp_sum_d(acc);
}

__device__ __forceinline__ void cp_async_16_d(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
  *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit_d() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kGroups>
__device__ __forceinline__ void cp_async_wait_d() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(kGroups) : "memory");
#endif
}

// Double-buffered cp.async 16 B Q8_0 row dot product (zero register hop, 32 blocks/stage = 100% lanes active!).
// Requires 16-byte aligned row_ptr and s_buf[2][1088] (32 blocks = 1088 B = 68 * 16 B per stage).
__device__ __forceinline__ float dot_q8_0_row_q8_dp4a_cpasync(const uint8_t* __restrict__ row_ptr,
                                                              const int8_t* __restrict__ s_xq,
                                                              const float* __restrict__ s_xs,
                                                              uint8_t* __restrict__ s_buf2,
                                                              uint32_t cols,
                                                              uint32_t lane) {
  const uint32_t bpr = cols >> 5;
  const int32_t* xq32 = reinterpret_cast<const int32_t*>(s_xq);
  float acc = 0.0f;
  const uint32_t nstages = (bpr + 31u) >> 5;
  constexpr uint32_t kStageBytes = 32u * 34u; // 1088 B = 68 x 16 B

  auto issue_stage = [&](uint32_t stg) {
    uint8_t* dst = s_buf2 + (stg & 1u) * kStageBytes;
    const uint8_t* src = row_ptr + static_cast<size_t>(stg * 32u) * 34u;
    const uint32_t nb = (bpr - stg * 32u < 32u) ? (bpr - stg * 32u) : 32u;
    const uint32_t nvec = (nb * 34u) >> 4;
    for (uint32_t i = lane; i < nvec; i += 32u) {
      cp_async_16_d(dst + i * 16u, src + i * 16u);
    }
    cp_async_commit_d();
  };

  if (nstages == 0u) return 0.0f;
  issue_stage(0u);
  for (uint32_t stg = 0u; stg < nstages; ++stg) {
    if (stg + 1u < nstages) {
      issue_stage(stg + 1u);
      cp_async_wait_d<1>();
    } else {
      cp_async_wait_d<0>();
    }
    __syncwarp();
    const uint8_t* cur = s_buf2 + (stg & 1u) * kStageBytes;
    const uint32_t b0 = stg * 32u;
    const uint32_t nb = (bpr - b0 < 32u) ? (bpr - b0) : 32u;
    if (lane < nb) {
      const uint32_t b = b0 + lane;
      const uint8_t* blk = cur + static_cast<size_t>(lane) * 34u;
      const float s = fp16_to_f32_d(*reinterpret_cast<const uint16_t*>(blk));
      const uint32_t odd = reinterpret_cast<uintptr_t>(blk + 2) & 2u;
      const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk + 2 - odd);
      int32_t idot = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t lo = p32[j];
        const uint32_t hi = odd
            ? ((j < 7 || lane + 1u < nb)
                   ? p32[j + 1]
                   : static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk + 32)))
            : 0u;
        const uint32_t q = odd ? __funnelshift_r(lo, hi, 16) : lo;
        idot = __dp4a(static_cast<int32_t>(q), xq32[b * 8u + j], idot);
      }
      acc = fmaf(s * s_xs[b], static_cast<float>(idot), acc);
    }
    __syncwarp();
  }
  return warp_sum_d(acc);
}

// Fast SMEM-cached Q8_0 GEMV (8 warps / block, 2 rows / warp = 16 rows / block, Q8_1 + __dp4a!).
template <int kWarpsPerBlock>
__global__ void q8_0_gemv_fast_kernel(const uint8_t* __restrict__ w,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t rows,
                                      uint32_t cols) {
  extern __shared__ uint8_t s_raw[];
  int8_t* s_xq = reinterpret_cast<int8_t*>(s_raw);
  float* s_xs = reinterpret_cast<float*>(s_raw + ((cols + 15u) & ~15u));
  const uint32_t xs_end = ((cols + 15u) & ~15u) + ((cols >> 5) * static_cast<uint32_t>(sizeof(float)));
  uint8_t* s_buf2 = s_raw + ((xs_end + 15u) & ~15u) + (threadIdx.x >> 5) * 2176u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t ngroups = cols >> 5;

  for (uint32_t g = warp; g < ngroups; g += kWarpsPerBlock) {
    const float v = x[g * 32u + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    s_xq[g * 32u + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv_d))));
    if (lane == 0) s_xs[g] = d;
  }
  __syncthreads();

  const uint64_t rb = static_cast<uint64_t>(cols >> 5) * 34u;
  const uint32_t r0 = blockIdx.x * (kWarpsPerBlock * 2u) + warp * 2u;
  const bool can_cpasync = ((cols & 1023u) == 0u) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
  if (r0 < rows) {
    const uint8_t* rp0 = w + static_cast<size_t>(r0) * rb;
    const float v0 = can_cpasync
        ? dot_q8_0_row_q8_dp4a_cpasync(rp0, s_xq, s_xs, s_buf2, cols, lane)
        : dot_q8_0_row_q8_dp4a(rp0, s_xq, s_xs, cols, lane);
    if (lane == 0) y[r0] = v0;
  }
  const uint32_t r1 = r0 + 1u;
  if (r1 < rows) {
    const uint8_t* rp1 = w + static_cast<size_t>(r1) * rb;
    const float v1 = can_cpasync
        ? dot_q8_0_row_q8_dp4a_cpasync(rp1, s_xq, s_xs, s_buf2, cols, lane)
        : dot_q8_0_row_q8_dp4a(rp1, s_xq, s_xs, cols, lane);
    if (lane == 0) y[r1] = v1;
  }
}

// Fast SMEM-cached BF16 GEMV (uint4 8-weight coalesced loads, branchless bit-shift decode).
template <int kWarpsPerBlock>
__global__ void bf16_gemv_fast_kernel(const uint16_t* __restrict__ w,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      uint32_t rows,
                                      uint32_t cols) {
  extern __shared__ float s_x[];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t nthreads = kWarpsPerBlock * 32u;

  const uint32_t c4 = cols >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float4* sx4 = reinterpret_cast<float4*>(s_x);
  for (uint32_t i = tid; i < c4; i += nthreads) {
    sx4[i] = x4[i];
  }
  __syncthreads();

  const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
  if (row >= rows) return;

  const uint4* w4 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols);
  const uint32_t n8 = cols >> 3;
  float acc = 0.0f;
  for (uint32_t i = lane; i < n8; i += 32u) {
    const uint4 v = w4[i];
    const float4 a = sx4[i * 2u];
    const float4 b = sx4[i * 2u + 1u];
    acc = fmaf(__uint_as_float(v.x << 16), a.x, acc);
    acc = fmaf(__uint_as_float(v.x & 0xFFFF0000u), a.y, acc);
    acc = fmaf(__uint_as_float(v.y << 16), a.z, acc);
    acc = fmaf(__uint_as_float(v.y & 0xFFFF0000u), a.w, acc);
    acc = fmaf(__uint_as_float(v.z << 16), b.x, acc);
    acc = fmaf(__uint_as_float(v.z & 0xFFFF0000u), b.y, acc);
    acc = fmaf(__uint_as_float(v.w << 16), b.z, acc);
    acc = fmaf(__uint_as_float(v.w & 0xFFFF0000u), b.w, acc);
  }
  acc = warp_sum_d(acc);
  if (lane == 0) y[row] = acc;
}

// Fast SMEM-cached Q6_K GEMV (2 rows / warp = 16 rows / block, x in SMEM — accelerates LM head [248320 x 2048]!).
template <int kWarpsPerBlock>
__global__ void q6k_gemv_fast_kernel(const BlockQ6K* __restrict__ w,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     uint32_t rows,
                                     uint32_t cols) {
  extern __shared__ float s_x[];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t nthreads = kWarpsPerBlock * 32u;

  const uint32_t c4 = cols >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float4* sx4 = reinterpret_cast<float4*>(s_x);
  for (uint32_t i = tid; i < c4; i += nthreads) {
    sx4[i] = x4[i];
  }
  __syncthreads();

  const uint32_t bpr = cols >> 8;
  const uint32_t l = lane;
  const uint32_t is = l >> 4;
  const uint32_t r_base = blockIdx.x * (kWarpsPerBlock * 4u) + warp * 4u;

#pragma unroll
  for (uint32_t rr = 0; rr < 4u; ++rr) {
    const uint32_t row = r_base + rr;
    if (row >= rows) break;
    const BlockQ6K* row_ptr = w + static_cast<size_t>(row) * bpr;
    float acc = 0.0f;
    for (uint32_t b = 0; b < bpr; ++b) {
      const BlockQ6K* blk = row_ptr + b;
      const float d = fp16_to_f32_d(blk->d);
      const float* xb = s_x + b * 256u;
      const uint8_t ql0 = blk->ql[l];
      const uint8_t ql1 = blk->ql[l + 32u];
      const uint8_t qh0 = blk->qh[l];
      const int8_t q1 = static_cast<int8_t>((ql0 & 0x0Fu) | (((qh0 >> 0) & 3u) << 4)) - 32;
      const int8_t q2 = static_cast<int8_t>((ql1 & 0x0Fu) | (((qh0 >> 2) & 3u) << 4)) - 32;
      const int8_t q3 = static_cast<int8_t>((ql0 >> 4)    | (((qh0 >> 4) & 3u) << 4)) - 32;
      const int8_t q4 = static_cast<int8_t>((ql1 >> 4)    | (((qh0 >> 6) & 3u) << 4)) - 32;
      float bacc = 0.0f;
      bacc = fmaf(static_cast<float>(blk->scales[is + 0]) * static_cast<float>(q1), xb[l + 0u], bacc);
      bacc = fmaf(static_cast<float>(blk->scales[is + 2]) * static_cast<float>(q2), xb[l + 32u], bacc);
      bacc = fmaf(static_cast<float>(blk->scales[is + 4]) * static_cast<float>(q3), xb[l + 64u], bacc);
      bacc = fmaf(static_cast<float>(blk->scales[is + 6]) * static_cast<float>(q4), xb[l + 96u], bacc);

      const uint8_t ql2 = blk->ql[l + 64u];
      const uint8_t ql3 = blk->ql[l + 96u];
      const uint8_t qh1 = blk->qh[l + 32u];
      const int8_t q5 = static_cast<int8_t>((ql2 & 0x0Fu) | (((qh1 >> 0) & 3u) << 4)) - 32;
      const int8_t q6 = static_cast<int8_t>((ql3 & 0x0Fu) | (((qh1 >> 2) & 3u) << 4)) - 32;
      const int8_t q7 = static_cast<int8_t>((ql2 >> 4)    | (((qh1 >> 4) & 3u) << 4)) - 32;
      const int8_t q8 = static_cast<int8_t>((ql3 >> 4)    | (((qh1 >> 6) & 3u) << 4)) - 32;
      bacc = fmaf(static_cast<float>(blk->scales[is + 8])  * static_cast<float>(q5), xb[l + 128u], bacc);
      bacc = fmaf(static_cast<float>(blk->scales[is + 10]) * static_cast<float>(q6), xb[l + 160u], bacc);
      bacc = fmaf(static_cast<float>(blk->scales[is + 12]) * static_cast<float>(q7), xb[l + 192u], bacc);
      bacc = fmaf(static_cast<float>(blk->scales[is + 14]) * static_cast<float>(q8), xb[l + 224u], bacc);
      acc += d * bacc;
    }
    acc = warp_sum_d(acc);
    if (lane == 0) y[row] = acc;
  }
}

// Track A Fusion 1: router + shexp_gate_inp(sigmoid) + shexp_gate + shexp_up in ONE launch.
template <int kWarpsPerBlock>
__global__ void qwen4_moe_front_fused_kernel(const float* __restrict__ router_f32,
                                             const float* __restrict__ shexp_gate_inp_f32,
                                             const uint8_t* __restrict__ shexp_gate_q8,
                                             const uint8_t* __restrict__ shexp_up_q8,
                                             const float* __restrict__ x,
                                             float* __restrict__ router_logits,
                                             float* __restrict__ shexp_gate_out,
                                             float* __restrict__ ffn_gate,
                                             float* __restrict__ ffn_up,
                                             uint32_t router_blocks,
                                             uint32_t shexp_blocks,
                                             uint32_t num_experts,
                                             uint32_t hidden,
                                             uint32_t inter) {
  extern __shared__ float s_x[];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t nthreads = kWarpsPerBlock * 32u;

  const uint32_t h4 = hidden >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float4* sx4 = reinterpret_cast<float4*>(s_x);
  pdl_wait_d();
  for (uint32_t i = tid; i < h4; i += nthreads) {
    sx4[i] = x4[i];
  }
  __syncthreads();
  pdl_launch_dependents_d();

  const uint32_t b = blockIdx.x;
  if (b < router_blocks) {
    const uint32_t row = b * kWarpsPerBlock + warp;
    if (row >= num_experts) return;
    const float4* w4 = reinterpret_cast<const float4*>(router_f32 + static_cast<size_t>(row) * hidden);
    float acc = 0.0f;
    for (uint32_t i = lane; i < h4; i += 32u) {
      const float4 wv = w4[i];
      const float4 xv = sx4[i];
      acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
    }
    acc = warp_sum_d(acc);
    if (lane == 0) router_logits[row] = acc;
  } else if (b == router_blocks) {
    if (warp != 0) return;
    const float4* w4 = reinterpret_cast<const float4*>(shexp_gate_inp_f32);
    float acc = 0.0f;
    for (uint32_t i = lane; i < h4; i += 32u) {
      const float4 wv = w4[i];
      const float4 xv = sx4[i];
      acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
    }
    acc = warp_sum_d(acc);
    if (lane == 0) *shexp_gate_out = 1.0f / (1.0f + __expf(-acc));
  } else {
    const uint32_t rel = b - (router_blocks + 1u);
    const bool is_up = (rel >= shexp_blocks);
    const uint32_t row = (is_up ? (rel - shexp_blocks) : rel) * kWarpsPerBlock + warp;
    if (row >= inter) return;
    const uint64_t rb = static_cast<uint64_t>(hidden >> 5) * 34u;
    const uint8_t* wptr = (is_up ? shexp_up_q8 : shexp_gate_q8) + static_cast<size_t>(row) * rb;
    const float v = dot_quant_row_smem(8u, wptr, s_x, hidden, lane);
    if (lane == 0) (is_up ? ffn_up : ffn_gate)[row] = v;
  }
}

// Track A Fusion 2: shared-expert SwiGLU + down projection (Q8_0) in ONE launch.
template <int kWarpsPerBlock>
__global__ void qwen4_shexp_swiglu_down_kernel(const uint8_t* __restrict__ shexp_down_q8,
                                               const float* __restrict__ ffn_gate,
                                               const float* __restrict__ ffn_up,
                                               float* __restrict__ y,
                                               uint32_t hidden,
                                               uint32_t inter) {
  extern __shared__ float s_act[];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t nthreads = kWarpsPerBlock * 32u;

  for (uint32_t i = tid; i < inter; i += nthreads) {
    s_act[i] = silu_d(ffn_gate[i]) * ffn_up[i];
  }
  __syncthreads();

  const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
  if (row >= hidden) return;
  const uint64_t rb = static_cast<uint64_t>(inter >> 5) * 34u;
  const float v = dot_quant_row_smem(8u, shexp_down_q8 + static_cast<size_t>(row) * rb, s_act, inter, lane);
  if (lane == 0) y[row] = v;
}

// Track A Fusion 3: residual inject_add + per-stream RMSNorm in ONE launch (1 block per stream).
__global__ void hc_inject_add_and_norm_kernel(float* __restrict__ H,
                                              const float* __restrict__ inject,
                                              const float* __restrict__ y,
                                              const float* __restrict__ y2,
                                              const float* __restrict__ y2_gate,
                                              const float* __restrict__ norm_w,
                                              float* __restrict__ N,
                                              uint32_t dim,
                                              float eps) {
  __shared__ float smem[32];
  const uint32_t s = blockIdx.x;
  const size_t base = static_cast<size_t>(s) * static_cast<size_t>(dim);
  const float inj = inject[s];
  const bool has_y2 = (y2 != nullptr);
  const float g2 = (has_y2 && y2_gate != nullptr) ? *y2_gate : 1.0f;

  float ss = 0.0f;
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    float add_v = y[d];
    if (has_y2) add_v = fmaf(g2, y2[d], add_v);
    const float h = fmaf(inj, add_v, H[base + d]);
    H[base + d] = h;
    ss = fmaf(h, h, ss);
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  ss = warp_sum_d(ss);
  if (lane == 0) smem[warp] = ss;
  __syncthreads();
  float acc = (threadIdx.x < static_cast<uint32_t>(nwarps)) ? smem[threadIdx.x] : 0.0f;
  if (warp == 0) {
    acc = warp_sum_d(acc);
    if (lane == 0) smem[0] = acc;
  }
  __syncthreads();
  const float inv = rsqrtf(smem[0] / static_cast<float>(dim) + eps);
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    N[base + d] = H[base + d] * inv * norm_w[base + d];
  }
}

uint64_t moe_row_bytes(uint32_t ggml_type, uint32_t cols) noexcept {
  switch (ggml_type) {
    case 8u:  return (cols % 32u == 0) ? (static_cast<uint64_t>(cols / 32u) * 34ULL) : 0;
    case 12u: return (cols % 256u == 0) ? (static_cast<uint64_t>(cols / 256u) * 144ULL) : 0;
    case 21u: return (cols % 256u == 0) ? (static_cast<uint64_t>(cols / 256u) * 110ULL) : 0;
    case 23u: return (cols % 256u == 0) ? (static_cast<uint64_t>(cols / 256u) * 136ULL) : 0;
    default:  return 0;
  }
}

template <int kWarpsPerBlock>
__global__ void qwen4_grouped_moe_gate_up_swiglu_iq4xs_dedup_batch_kernel(
    const uint8_t* const* __restrict__ gate_ptrs,
    uint64_t gate_row_bytes,
    const uint8_t* const* __restrict__ up_ptrs,
    uint64_t up_row_bytes,
    uint32_t m_tokens,
    uint32_t top_k,
    const float* __restrict__ x,
    float* __restrict__ act,
    uint32_t hidden,
    uint32_t inter) {
  const uint32_t pick = blockIdx.y;
  const uint32_t total_picks = m_tokens * top_k;
  const uint8_t* g_base = gate_ptrs[pick];
  const uint8_t* u_base = up_ptrs[pick];
  if (!g_base || !u_base) return;

  __shared__ uint32_t s_skip;
  __shared__ uint32_t s_tok_cnt;
  __shared__ uint8_t s_tok_list[8];
  __shared__ int8_t s_tok_to_slot[8];
  __shared__ uint8_t s_pick_list[64];
  __shared__ uint8_t s_pick_tok_slot[64];
  __shared__ uint32_t s_pick_cnt;

  const uint32_t tid = threadIdx.x;
  if (tid == 0u) {
    uint32_t skip = 0u;
    for (uint32_t j = 0u; j < pick; ++j) {
      if (gate_ptrs[j] == g_base && up_ptrs[j] == u_base) {
        skip = 1u;
        break;
      }
    }
    s_skip = skip;
    if (skip == 0u) {
      uint32_t tcnt = 0u;
      uint32_t pcnt = 0u;
#pragma unroll
      for (uint32_t tt = 0u; tt < 8u; ++tt) s_tok_to_slot[tt] = -1;
      for (uint32_t j = pick; j < total_picks; ++j) {
        if (gate_ptrs[j] == g_base && up_ptrs[j] == u_base) {
          const uint32_t t = j / top_k;
          int8_t slot = s_tok_to_slot[t];
          if (slot < 0) {
            slot = static_cast<int8_t>(tcnt);
            s_tok_to_slot[t] = slot;
            s_tok_list[tcnt++] = static_cast<uint8_t>(t);
          }
          s_pick_list[pcnt] = static_cast<uint8_t>(j);
          s_pick_tok_slot[pcnt] = static_cast<uint8_t>(slot);
          ++pcnt;
        }
      }
      s_tok_cnt = tcnt;
      s_pick_cnt = pcnt;
    }
  }
  __syncthreads();
  if (s_skip != 0u) return;

  extern __shared__ uint8_t s_raw[];
  const uint32_t tok_cnt = s_tok_cnt;
  const uint32_t ngroups = hidden >> 5;
  const size_t xq_stride = static_cast<size_t>((hidden + 15u) & ~15u);
  int8_t* s_xq = reinterpret_cast<int8_t*>(s_raw);
  float* s_xs = reinterpret_cast<float*>(s_raw + static_cast<size_t>(tok_cnt) * xq_stride);

  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t total_groups = tok_cnt * ngroups;
  for (uint32_t tg = warp; tg < total_groups; tg += kWarpsPerBlock) {
    const uint32_t slot = tg / ngroups;
    const uint32_t g = tg - slot * ngroups;
    const uint32_t t = s_tok_list[slot];
    const float v = x[static_cast<size_t>(t) * hidden + g * 32u + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
    s_xq[static_cast<size_t>(slot) * xq_stride + g * 32u + lane] = static_cast<int8_t>(qi);
    if (lane == 0u) s_xs[static_cast<size_t>(slot) * ngroups + g] = d;
  }
  __syncthreads();

  const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
  if (row >= inter) return;

  const uint32_t bpr = hidden >> 8;
  const BlockIQ4XS* g_row = reinterpret_cast<const BlockIQ4XS*>(g_base + static_cast<size_t>(row) * gate_row_bytes);
  const BlockIQ4XS* u_row = reinterpret_cast<const BlockIQ4XS*>(u_base + static_cast<size_t>(row) * up_row_bytes);
  const uint32_t ib = lane >> 2;
  const uint32_t sub = lane & 3u;

  float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (uint32_t b = 0u; b < bpr; ++b) {
    const uint32_t x_off = b * 256u + ib * 32u + sub * 4u;
    const uint32_t s_off = b * 8u + ib;

    {
      const BlockIQ4XS* blk = g_row + b;
      const float d = fp16_to_f32_d(blk->d);
      const int ls = static_cast<int>(((blk->scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) |
                                      (((blk->scales_h >> (2u * ib)) & 3u) << 4));
      const float d_ls = d * static_cast<float>(ls - 32);
      const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + ib * 16u + sub * 4u);
      const int32_t w_lo = static_cast<int32_t>(
          iq4nl_byte_reg(q4 & 0x0Fu) |
          (iq4nl_byte_reg((q4 >> 8) & 0x0Fu) << 8) |
          (iq4nl_byte_reg((q4 >> 16) & 0x0Fu) << 16) |
          (iq4nl_byte_reg((q4 >> 24) & 0x0Fu) << 24));
      const int32_t w_hi = static_cast<int32_t>(
          iq4nl_byte_reg((q4 >> 4) & 0x0Fu) |
          (iq4nl_byte_reg((q4 >> 12) & 0x0Fu) << 8) |
          (iq4nl_byte_reg((q4 >> 20) & 0x0Fu) << 16) |
          (iq4nl_byte_reg((q4 >> 28) & 0x0Fu) << 24));
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        if (i < tok_cnt) {
          const int8_t* xqi = s_xq + static_cast<size_t>(i) * xq_stride + x_off;
          const int32_t x_lo4 = *reinterpret_cast<const int32_t*>(xqi);
          const int32_t x_hi4 = *reinterpret_cast<const int32_t*>(xqi + 16u);
          const float xs = s_xs[static_cast<size_t>(i) * ngroups + s_off];
          int32_t idot = __dp4a(w_lo, x_lo4, 0);
          idot = __dp4a(w_hi, x_hi4, idot);
          g_acc[i] = fmaf(d_ls * xs, static_cast<float>(idot), g_acc[i]);
        }
      }
    }

    {
      const BlockIQ4XS* blk = u_row + b;
      const float d = fp16_to_f32_d(blk->d);
      const int ls = static_cast<int>(((blk->scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) |
                                      (((blk->scales_h >> (2u * ib)) & 3u) << 4));
      const float d_ls = d * static_cast<float>(ls - 32);
      const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + ib * 16u + sub * 4u);
      const int32_t w_lo = static_cast<int32_t>(
          iq4nl_byte_reg(q4 & 0x0Fu) |
          (iq4nl_byte_reg((q4 >> 8) & 0x0Fu) << 8) |
          (iq4nl_byte_reg((q4 >> 16) & 0x0Fu) << 16) |
          (iq4nl_byte_reg((q4 >> 24) & 0x0Fu) << 24));
      const int32_t w_hi = static_cast<int32_t>(
          iq4nl_byte_reg((q4 >> 4) & 0x0Fu) |
          (iq4nl_byte_reg((q4 >> 12) & 0x0Fu) << 8) |
          (iq4nl_byte_reg((q4 >> 20) & 0x0Fu) << 16) |
          (iq4nl_byte_reg((q4 >> 28) & 0x0Fu) << 24));
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        if (i < tok_cnt) {
          const int8_t* xqi = s_xq + static_cast<size_t>(i) * xq_stride + x_off;
          const int32_t x_lo4 = *reinterpret_cast<const int32_t*>(xqi);
          const int32_t x_hi4 = *reinterpret_cast<const int32_t*>(xqi + 16u);
          const float xs = s_xs[static_cast<size_t>(i) * ngroups + s_off];
          int32_t idot = __dp4a(w_lo, x_lo4, 0);
          idot = __dp4a(w_hi, x_hi4, idot);
          u_acc[i] = fmaf(d_ls * xs, static_cast<float>(idot), u_acc[i]);
        }
      }
    }
  }

  const uint32_t pcnt = s_pick_cnt;
#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) {
    if (i < tok_cnt) {
      const float gv = warp_sum_d(g_acc[i]);
      const float uv = warp_sum_d(u_acc[i]);
      if (lane == 0u) {
        const float ov = silu_d(gv) * uv;
        for (uint32_t p = 0u; p < pcnt; ++p) {
          if (s_pick_tok_slot[p] == i) {
            act[static_cast<size_t>(s_pick_list[p]) * inter + row] = ov;
          }
        }
      }
    }
  }
}

template <int kWarpsPerBlock>
__global__ void qwen4_grouped_moe_gate_up_swiglu_indirect_batch_kernel(uint32_t gate_type,
                                                                       const uint8_t* const* __restrict__ gate_ptrs,
                                                                       uint64_t gate_row_bytes,
                                                                       uint32_t up_type,
                                                                       const uint8_t* const* __restrict__ up_ptrs,
                                                                       uint64_t up_row_bytes,
                                                                       uint32_t top_k,
                                                                       const float* __restrict__ x,
                                                                       float* __restrict__ act,
                                                                       uint32_t hidden,
                                                                       uint32_t inter) {
  extern __shared__ float s_x[];
  const uint32_t k = blockIdx.y;
  const uint32_t t = blockIdx.z;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t nthreads = kWarpsPerBlock * 32u;

  const uint32_t h4 = hidden >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * hidden);
  float4* sx4 = reinterpret_cast<float4*>(s_x);
  for (uint32_t i = tid; i < h4; i += nthreads) {
    sx4[i] = x4[i];
  }
  __syncthreads();

  const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
  if (row >= inter) return;
  const uint32_t pick = t * top_k + k;
  const uint8_t* g_base = gate_ptrs[pick];
  const uint8_t* u_base = up_ptrs[pick];
  if (!g_base || !u_base) return;

  const float gv = dot_quant_row_smem(gate_type, g_base + static_cast<size_t>(row) * gate_row_bytes, s_x, hidden, lane);
  const float uv = dot_quant_row_smem(up_type, u_base + static_cast<size_t>(row) * up_row_bytes, s_x, hidden, lane);
  if (lane == 0) {
    act[static_cast<size_t>(pick) * inter + row] = silu_d(gv) * uv;
  }
}

template <int kWarpsPerBlock>
__global__ void qwen4_grouped_moe_down_sum_indirect_batch_kernel(uint32_t down_type,
                                                                 const uint8_t* const* __restrict__ down_ptrs,
                                                                 uint64_t down_row_bytes,
                                                                 const float* __restrict__ topk_w,
                                                                 uint32_t top_k,
                                                                 const float* __restrict__ act,
                                                                 float* __restrict__ out,
                                                                 uint32_t hidden,
                                                                 uint32_t inter) {
  extern __shared__ float s_act[];
  const uint32_t t = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t nthreads = kWarpsPerBlock * 32u;

  const float* act_t = act + static_cast<size_t>(t) * top_k * inter;
  const uint32_t total4 = (top_k * inter) >> 2;
  const float4* a4 = reinterpret_cast<const float4*>(act_t);
  float4* sa4 = reinterpret_cast<float4*>(s_act);
  for (uint32_t i = tid; i < total4; i += nthreads) {
    sa4[i] = a4[i];
  }
  __syncthreads();

  const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
  if (row >= hidden) return;
  const uint32_t base_pick = t * top_k;
  float sum = 0.0f;
  for (uint32_t k = 0; k < top_k; ++k) {
    const uint8_t* d_base = down_ptrs[base_pick + k];
    if (!d_base) continue;
    const float w = topk_w[base_pick + k];
    const float v = dot_quant_row_smem(down_type, d_base + static_cast<size_t>(row) * down_row_bytes,
                                       s_act + static_cast<size_t>(k) * inter, inter, lane);
    if (lane == 0) sum = fmaf(w, v, sum);
  }
  if (lane == 0) {
    out[static_cast<size_t>(t) * hidden + row] = sum;
  }
}

} // namespace

int launch_qwen4_grouped_moe_gate_up_swiglu_indirect_batch_f32(uint32_t gate_type,
                                                               const uint8_t* const* d_gate_ptrs,
                                                               uint32_t up_type,
                                                               const uint8_t* const* d_up_ptrs,
                                                               uint32_t m_tokens,
                                                               uint32_t top_k,
                                                               const float* d_x,
                                                               float* d_act,
                                                               uint32_t hidden,
                                                               uint32_t inter,
                                                               void* stream) noexcept {
  if (!d_gate_ptrs || !d_up_ptrs || !d_x || !d_act || m_tokens == 0u || top_k == 0u ||
      hidden == 0u || inter == 0u || (hidden & 3u) != 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t g_rb = moe_row_bytes(gate_type, hidden);
  const uint64_t u_rb = moe_row_bytes(up_type, hidden);
  if (g_rb == 0ULL || u_rb == 0ULL) return static_cast<int>(cudaErrorInvalidValue);
  constexpr int kWarps = 8;
  const dim3 block(kWarps * 32u);
  if (gate_type == 23u && up_type == 23u && m_tokens >= 2u && m_tokens <= 8u &&
      (hidden & 255u) == 0u && m_tokens * top_k <= 64u) {
    const size_t xq_stride = static_cast<size_t>((hidden + 15u) & ~15u);
    const size_t smem_dedup = static_cast<size_t>(m_tokens) *
                              (xq_stride + static_cast<size_t>(hidden >> 5) * sizeof(float));
    if (smem_dedup <= 44u * 1024u) {
      const dim3 grid((inter + kWarps - 1u) / kWarps, m_tokens * top_k);
      qwen4_grouped_moe_gate_up_swiglu_iq4xs_dedup_batch_kernel<kWarps>
          <<<grid, block, smem_dedup, static_cast<cudaStream_t>(stream)>>>(
              d_gate_ptrs, g_rb, d_up_ptrs, u_rb, m_tokens, top_k, d_x, d_act, hidden, inter);
      return static_cast<int>(cudaGetLastError());
    }
  }
  const dim3 grid((inter + kWarps - 1u) / kWarps, top_k, m_tokens);
  const size_t smem = static_cast<size_t>(hidden) * sizeof(float);
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  qwen4_grouped_moe_gate_up_swiglu_indirect_batch_kernel<kWarps><<<grid, block, smem, static_cast<cudaStream_t>(stream)>>>(
      gate_type, d_gate_ptrs, g_rb, up_type, d_up_ptrs, u_rb, top_k, d_x, d_act, hidden, inter);
  return static_cast<int>(cudaGetLastError());
}

int launch_qwen4_grouped_moe_down_sum_indirect_batch_f32(uint32_t down_type,
                                                         const uint8_t* const* d_down_ptrs,
                                                         const float* d_topk_w,
                                                         uint32_t m_tokens,
                                                         uint32_t top_k,
                                                         const float* d_act,
                                                         float* d_out,
                                                         uint32_t hidden,
                                                         uint32_t inter,
                                                         void* stream) noexcept {
  if (!d_down_ptrs || !d_topk_w || !d_act || !d_out || m_tokens == 0u || top_k == 0u ||
      hidden == 0u || inter == 0u || ((top_k * inter) & 3u) != 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t d_rb = moe_row_bytes(down_type, inter);
  if (d_rb == 0ULL) return static_cast<int>(cudaErrorInvalidValue);
  constexpr int kWarps = 8;
  const dim3 block(kWarps * 32u);
  const dim3 grid((hidden + kWarps - 1u) / kWarps, m_tokens);
  const size_t smem = static_cast<size_t>(top_k) * inter * sizeof(float);
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  qwen4_grouped_moe_down_sum_indirect_batch_kernel<kWarps><<<grid, block, smem, static_cast<cudaStream_t>(stream)>>>(
      down_type, d_down_ptrs, d_rb, d_topk_w, top_k, d_act, d_out, hidden, inter);
  return static_cast<int>(cudaGetLastError());
}

int launch_qwen4_grouped_moe_gate_up_swiglu_f32(uint32_t gate_type,
                                                const uint8_t* d_gate_base,
                                                uint64_t gate_expert_bytes,
                                                uint32_t up_type,
                                                const uint8_t* d_up_base,
                                                uint64_t up_expert_bytes,
                                                const int32_t* d_topk_idx,
                                                uint32_t num_experts,
                                                uint32_t top_k,
                                                const float* d_x,
                                                float* d_act,
                                                uint32_t hidden,
                                                uint32_t inter,
                                                void* stream) noexcept {
  if (!d_gate_base || !d_up_base || !d_topk_idx || !d_x || !d_act ||
      num_experts == 0 || top_k == 0 || hidden == 0 || inter == 0 || (hidden & 3u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t grb = moe_row_bytes(gate_type, hidden);
  const uint64_t urb = moe_row_bytes(up_type, hidden);
  if (grb == 0 || urb == 0) return static_cast<int>(cudaErrorInvalidValue);

  constexpr int kWarps = 8;
  const size_t smem = static_cast<size_t>(hidden) * sizeof(float);
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid((inter + kWarps - 1u) / kWarps, top_k);
  const dim3 block(kWarps * 32u);
  qwen4_grouped_moe_gate_up_swiglu_kernel<kWarps><<<grid, block, smem, static_cast<cudaStream_t>(stream)>>>(
      gate_type, d_gate_base, gate_expert_bytes, grb,
      up_type, d_up_base, up_expert_bytes, urb,
      d_topk_idx, num_experts, d_x, d_act, hidden, inter);
  return static_cast<int>(cudaGetLastError());
}

int launch_qwen4_grouped_moe_down_sum_f32(uint32_t down_type,
                                          const uint8_t* d_down_base,
                                          uint64_t down_expert_bytes,
                                          const int32_t* d_topk_idx,
                                          const float* d_topk_w,
                                          uint32_t num_experts,
                                          uint32_t top_k,
                                          const float* d_act,
                                          float* d_out,
                                          uint32_t hidden,
                                          uint32_t inter,
                                          void* stream) noexcept {
  if (!d_down_base || !d_topk_idx || !d_topk_w || !d_act || !d_out ||
      num_experts == 0 || top_k == 0 || hidden == 0 || inter == 0 || (inter & 3u) != 0 ||
      (reinterpret_cast<uintptr_t>(d_act) & 15u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t drb = moe_row_bytes(down_type, inter);
  if (drb == 0) return static_cast<int>(cudaErrorInvalidValue);

  constexpr int kWarps = 8;
  const size_t smem = static_cast<size_t>(top_k) * static_cast<size_t>(inter) * sizeof(float);
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid((hidden + kWarps - 1u) / kWarps);
  const dim3 block(kWarps * 32u);
  qwen4_grouped_moe_down_sum_kernel<kWarps><<<grid, block, smem, static_cast<cudaStream_t>(stream)>>>(
      down_type, d_down_base, down_expert_bytes, drb,
      d_topk_idx, d_topk_w, num_experts, top_k, d_act, d_out, hidden, inter);
  return static_cast<int>(cudaGetLastError());
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
inline bool device_supports_pdl() noexcept {
  static int cached[16] = {
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
  if (cached[dev] < 0) {
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
      cached[dev] = (major >= 9) ? 1 : 0;
    } else {
      cudaGetLastError();
      cached[dev] = 0;
    }
  }
  return cached[dev] == 1;
}
#endif

int launch_qwen4_grouped_moe_gate_up_swiglu_indirect_f32(uint32_t gate_type,
                                                         const uint8_t* const* d_gate_ptrs,
                                                         uint32_t up_type,
                                                         const uint8_t* const* d_up_ptrs,
                                                         uint32_t top_k,
                                                         const float* d_x,
                                                         float* d_act,
                                                         uint32_t hidden,
                                                         uint32_t inter,
                                                         void* stream,
                                                         const uint8_t* const* d_miss_mask,
                                                         const uint8_t* const* d_up_miss_mask,
                                                         int32_t filter_mode) noexcept {
  if (!d_gate_ptrs || !d_up_ptrs || !d_x || !d_act ||
      top_k == 0 || hidden == 0 || inter == 0 || (hidden & 3u) != 0 ||
      (reinterpret_cast<uintptr_t>(d_x) & 15u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t grb = moe_row_bytes(gate_type, hidden);
  const uint64_t urb = moe_row_bytes(up_type, hidden);
  if (grb == 0 || urb == 0) return static_cast<int>(cudaErrorInvalidValue);

  constexpr int kWarps = 8;
  const dim3 grid((inter + kWarps - 1u) / kWarps, top_k);
  const dim3 block(kWarps * 32u);
  const cudaStream_t cs = static_cast<cudaStream_t>(stream);
  if (gate_type == 23u && up_type == 23u && (hidden & 255u) == 0u) {
    const size_t smem_q = static_cast<size_t>((hidden + 15u) & ~15u) +
                          static_cast<size_t>(hidden >> 5) * sizeof(float);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (device_supports_pdl() && filter_mode == 0) {
      cudaLaunchAttribute attrs[1]{};
      attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attrs[0].val.programmaticStreamSerializationAllowed = 1;
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = grid;
      cfg.blockDim = block;
      cfg.dynamicSmemBytes = smem_q;
      cfg.stream = cs;
      cfg.attrs = attrs;
      cfg.numAttrs = 1;
      return static_cast<int>(cudaLaunchKernelEx(
          &cfg, qwen4_grouped_moe_gate_up_swiglu_iq4xs_dp4a_indirect_kernel<kWarps>,
          d_gate_ptrs, grb, d_up_ptrs, urb, d_x, d_act, hidden, inter, d_miss_mask, d_up_miss_mask, filter_mode));
    }
#endif
    qwen4_grouped_moe_gate_up_swiglu_iq4xs_dp4a_indirect_kernel<kWarps><<<grid, block, smem_q, cs>>>(
        d_gate_ptrs, grb, d_up_ptrs, urb, d_x, d_act, hidden, inter, d_miss_mask, d_up_miss_mask, filter_mode);
    return static_cast<int>(cudaGetLastError());
  }
  const size_t smem = static_cast<size_t>(hidden) * sizeof(float);
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  if (device_supports_pdl() && filter_mode == 0) {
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
        &cfg, qwen4_grouped_moe_gate_up_swiglu_indirect_kernel<kWarps>,
        gate_type, d_gate_ptrs, grb, up_type, d_up_ptrs, urb, d_x, d_act, hidden, inter, d_miss_mask, d_up_miss_mask, filter_mode));
  }
#endif
  qwen4_grouped_moe_gate_up_swiglu_indirect_kernel<kWarps><<<grid, block, smem, cs>>>(
      gate_type, d_gate_ptrs, grb, up_type, d_up_ptrs, urb, d_x, d_act, hidden, inter, d_miss_mask, d_up_miss_mask, filter_mode);
  return static_cast<int>(cudaGetLastError());
}

int launch_qwen4_grouped_moe_down_sum_indirect_f32(uint32_t down_type,
                                                   const uint8_t* const* d_down_ptrs,
                                                   const float* d_topk_w,
                                                   uint32_t top_k,
                                                   const float* d_act,
                                                   float* d_out,
                                                   uint32_t hidden,
                                                   uint32_t inter,
                                                   void* stream) noexcept {
  if (!d_down_ptrs || !d_topk_w || !d_act || !d_out ||
      top_k == 0 || hidden == 0 || inter == 0 || (inter & 3u) != 0 ||
      (reinterpret_cast<uintptr_t>(d_act) & 15u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t drb = moe_row_bytes(down_type, inter);
  if (drb == 0) return static_cast<int>(cudaErrorInvalidValue);

  constexpr int kWarps = 8;
  const size_t smem = static_cast<size_t>(top_k) * static_cast<size_t>(inter) * sizeof(float);
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid((hidden + kWarps - 1u) / kWarps);
  const dim3 block(kWarps * 32u);
  const cudaStream_t cs = static_cast<cudaStream_t>(stream);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  if (device_supports_pdl()) {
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
        &cfg, qwen4_grouped_moe_down_sum_indirect_kernel<kWarps>,
        down_type, d_down_ptrs, drb, d_topk_w, top_k, d_act, d_out, hidden, inter));
  }
#endif
  qwen4_grouped_moe_down_sum_indirect_kernel<kWarps><<<grid, block, smem, cs>>>(
      down_type, d_down_ptrs, drb, d_topk_w, top_k, d_act, d_out, hidden, inter);
  return static_cast<int>(cudaGetLastError());
}

__global__ void qwen4_moe_count_kernel(const int32_t* __restrict__ topk_idx,
                                       uint32_t total_picks,
                                       uint32_t num_experts,
                                       uint32_t* __restrict__ counts) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total_picks) return;
  const int32_t eid = topk_idx[i];
  if (eid >= 0 && static_cast<uint32_t>(eid) < num_experts) {
    atomicAdd(&counts[eid], 1u);
  }
}

__global__ void qwen4_moe_prefix_sum_kernel(const uint32_t* __restrict__ counts,
                                            uint32_t num_experts,
                                            uint32_t* __restrict__ offsets,
                                            uint32_t* __restrict__ cursors) {
  if (blockIdx.x != 0u || threadIdx.x != 0u) return;
  uint32_t acc = 0u;
  for (uint32_t e = 0u; e < num_experts; ++e) {
    offsets[e] = acc;
    cursors[e] = acc;
    acc += counts[e];
  }
  offsets[num_experts] = acc;
}

__global__ void qwen4_moe_scatter_kernel(const int32_t* __restrict__ topk_idx,
                                         const float* __restrict__ topk_w,
                                         uint32_t total_picks,
                                         uint32_t num_experts,
                                         uint32_t top_k,
                                         uint32_t* __restrict__ cursors,
                                         uint32_t* __restrict__ out_tokens,
                                         float* __restrict__ out_weights) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total_picks) return;
  const int32_t eid = topk_idx[i];
  if (eid >= 0 && static_cast<uint32_t>(eid) < num_experts) {
    const uint32_t dst = atomicAdd(&cursors[eid], 1u);
    out_tokens[dst] = i / top_k;
    out_weights[dst] = topk_w[i];
  }
}

int launch_qwen4_moe_block_list_build(const int32_t* d_topk_idx,
                                      const float* d_topk_w,
                                      uint32_t num_experts,
                                      uint32_t m_tokens,
                                      uint32_t top_k,
                                      uint32_t* d_counts,
                                      uint32_t* d_offsets,
                                      uint32_t* d_cursors,
                                      uint32_t* d_tokens,
                                      float* d_weights,
                                      void* stream) noexcept {
  if (!d_topk_idx || !d_topk_w || !d_counts || !d_offsets || !d_cursors ||
      !d_tokens || !d_weights || num_experts == 0u || m_tokens == 0u || top_k == 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t total_picks = m_tokens * top_k;
  cudaStream_t cs = static_cast<cudaStream_t>(stream);
  cudaMemsetAsync(d_counts, 0, static_cast<size_t>(num_experts) * sizeof(uint32_t), cs);
  const uint32_t blocks = (total_picks + 255u) / 256u;
  qwen4_moe_count_kernel<<<blocks, 256u, 0, cs>>>(d_topk_idx, total_picks, num_experts, d_counts);
  qwen4_moe_prefix_sum_kernel<<<1u, 1u, 0, cs>>>(d_counts, num_experts, d_offsets, d_cursors);
  qwen4_moe_scatter_kernel<<<blocks, 256u, 0, cs>>>(
      d_topk_idx, d_topk_w, total_picks, num_experts, top_k, d_cursors, d_tokens, d_weights);
  return static_cast<int>(cudaGetLastError());
}

// CSR-grouped gate+up+SwiGLU (IQ4_XS __dp4a fast path): reads each expert row ONCE per <=8 tokens.
template <int kWarpsPerBlock>
__global__ void qwen4_grouped_moe_gate_up_swiglu_csr_iq4xs_kernel(
    const uint8_t* const* __restrict__ gate_ptrs_e,
    uint64_t gate_row_bytes,
    const uint8_t* const* __restrict__ up_ptrs_e,
    uint64_t up_row_bytes,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ tokens,
    const float* __restrict__ x,
    float* __restrict__ act_csr,
    uint32_t hidden,
    uint32_t inter) {
  const uint32_t e = blockIdx.y;
  const uint32_t start = offsets[e];
  const uint32_t end = offsets[e + 1u];
  if (start >= end) return;
  const uint8_t* g_base = gate_ptrs_e[e];
  const uint8_t* u_base = up_ptrs_e[e];
  if (!g_base || !u_base) return;

  extern __shared__ uint8_t s_raw[];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
  const uint32_t ngroups = hidden >> 5;
  const size_t xq_stride = static_cast<size_t>((hidden + 15u) & ~15u);
  int8_t* s_xq = reinterpret_cast<int8_t*>(s_raw);
  float* s_xs = reinterpret_cast<float*>(s_raw + 8u * xq_stride);

  const uint32_t bpr = hidden >> 8;
  const uint32_t ib = lane >> 2;
  const uint32_t sub = lane & 3u;

  for (uint32_t c_start = start; c_start < end; c_start += 8u) {
    const uint32_t cnt = (end - c_start > 8u) ? 8u : (end - c_start);
    const uint32_t total_groups = cnt * ngroups;
    for (uint32_t tg = warp; tg < total_groups; tg += kWarpsPerBlock) {
      const uint32_t slot = tg / ngroups;
      const uint32_t g = tg - slot * ngroups;
      const uint32_t t = tokens[c_start + slot];
      const float v = x[static_cast<size_t>(t) * hidden + g * 32u + lane];
      float amax = fabsf(v);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
      }
      const float d = amax / 127.0f;
      const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
      s_xq[static_cast<size_t>(slot) * xq_stride + g * 32u + lane] = static_cast<int8_t>(qi);
      if (lane == 0u) s_xs[static_cast<size_t>(slot) * ngroups + g] = d;
    }
    __syncthreads();

    if (row < inter) {
      const BlockIQ4XS* g_row = reinterpret_cast<const BlockIQ4XS*>(g_base + static_cast<size_t>(row) * gate_row_bytes);
      const BlockIQ4XS* u_row = reinterpret_cast<const BlockIQ4XS*>(u_base + static_cast<size_t>(row) * up_row_bytes);
      float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      float u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

      for (uint32_t b = 0u; b < bpr; ++b) {
        const uint32_t x_off = b * 256u + ib * 32u + sub * 4u;
        const uint32_t s_off = b * 8u + ib;
        {
          const BlockIQ4XS* blk = g_row + b;
          const float d = fp16_to_f32_d(blk->d);
          const int ls = static_cast<int>(((blk->scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) |
                                          (((blk->scales_h >> (2u * ib)) & 3u) << 4));
          const float d_ls = d * static_cast<float>(ls - 32);
          const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + ib * 16u + sub * 4u);
          const int32_t w_lo = static_cast<int32_t>(
              iq4nl_byte_reg(q4 & 0x0Fu) | (iq4nl_byte_reg((q4 >> 8) & 0x0Fu) << 8) |
              (iq4nl_byte_reg((q4 >> 16) & 0x0Fu) << 16) | (iq4nl_byte_reg((q4 >> 24) & 0x0Fu) << 24));
          const int32_t w_hi = static_cast<int32_t>(
              iq4nl_byte_reg((q4 >> 4) & 0x0Fu) | (iq4nl_byte_reg((q4 >> 12) & 0x0Fu) << 8) |
              (iq4nl_byte_reg((q4 >> 20) & 0x0Fu) << 16) | (iq4nl_byte_reg((q4 >> 28) & 0x0Fu) << 24));
#pragma unroll
          for (uint32_t i = 0u; i < 8u; ++i) {
            if (i < cnt) {
              const int8_t* xqi = s_xq + static_cast<size_t>(i) * xq_stride + x_off;
              const int32_t x_lo4 = *reinterpret_cast<const int32_t*>(xqi);
              const int32_t x_hi4 = *reinterpret_cast<const int32_t*>(xqi + 16u);
              const float xs = s_xs[static_cast<size_t>(i) * ngroups + s_off];
              int32_t idot = __dp4a(w_lo, x_lo4, 0);
              idot = __dp4a(w_hi, x_hi4, idot);
              g_acc[i] = fmaf(d_ls * xs, static_cast<float>(idot), g_acc[i]);
            }
          }
        }
        {
          const BlockIQ4XS* blk = u_row + b;
          const float d = fp16_to_f32_d(blk->d);
          const int ls = static_cast<int>(((blk->scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) |
                                          (((blk->scales_h >> (2u * ib)) & 3u) << 4));
          const float d_ls = d * static_cast<float>(ls - 32);
          const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + ib * 16u + sub * 4u);
          const int32_t w_lo = static_cast<int32_t>(
              iq4nl_byte_reg(q4 & 0x0Fu) | (iq4nl_byte_reg((q4 >> 8) & 0x0Fu) << 8) |
              (iq4nl_byte_reg((q4 >> 16) & 0x0Fu) << 16) | (iq4nl_byte_reg((q4 >> 24) & 0x0Fu) << 24));
          const int32_t w_hi = static_cast<int32_t>(
              iq4nl_byte_reg((q4 >> 4) & 0x0Fu) | (iq4nl_byte_reg((q4 >> 12) & 0x0Fu) << 8) |
              (iq4nl_byte_reg((q4 >> 20) & 0x0Fu) << 16) | (iq4nl_byte_reg((q4 >> 28) & 0x0Fu) << 24));
#pragma unroll
          for (uint32_t i = 0u; i < 8u; ++i) {
            if (i < cnt) {
              const int8_t* xqi = s_xq + static_cast<size_t>(i) * xq_stride + x_off;
              const int32_t x_lo4 = *reinterpret_cast<const int32_t*>(xqi);
              const int32_t x_hi4 = *reinterpret_cast<const int32_t*>(xqi + 16u);
              const float xs = s_xs[static_cast<size_t>(i) * ngroups + s_off];
              int32_t idot = __dp4a(w_lo, x_lo4, 0);
              idot = __dp4a(w_hi, x_hi4, idot);
              u_acc[i] = fmaf(d_ls * xs, static_cast<float>(idot), u_acc[i]);
            }
          }
        }
      }
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        if (i < cnt) {
          const float gv = warp_sum_d(g_acc[i]);
          const float uv = warp_sum_d(u_acc[i]);
          if (lane == 0u) {
            act_csr[static_cast<size_t>(c_start + i) * inter + row] = silu_d(gv) * uv;
          }
        }
      }
    }
    __syncthreads();
  }
}

// Generic CSR-grouped gate+up+SwiGLU for Q8_0 / Q4_K / IQ3_S / IQ4_XS.
template <int kWarpsPerBlock>
__global__ void qwen4_grouped_moe_gate_up_swiglu_csr_generic_kernel(
    uint32_t gate_type,
    const uint8_t* const* __restrict__ gate_ptrs_e,
    uint64_t gate_row_bytes,
    uint32_t up_type,
    const uint8_t* const* __restrict__ up_ptrs_e,
    uint64_t up_row_bytes,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ tokens,
    const float* __restrict__ x,
    float* __restrict__ act_csr,
    uint32_t hidden,
    uint32_t inter) {
  const uint32_t e = blockIdx.y;
  const uint32_t start = offsets[e];
  const uint32_t end = offsets[e + 1u];
  if (start >= end) return;
  const uint8_t* g_base = gate_ptrs_e[e];
  const uint8_t* u_base = up_ptrs_e[e];
  if (!g_base || !u_base) return;

  extern __shared__ float s_x[];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
  const uint32_t h4 = hidden >> 2;
  const uint32_t nthreads = kWarpsPerBlock * 32u;

  for (uint32_t idx = start; idx < end; ++idx) {
    const uint32_t t = tokens[idx];
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * hidden);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    for (uint32_t i = tid; i < h4; i += nthreads) sx4[i] = x4[i];
    __syncthreads();
    if (row < inter) {
      const float gv = dot_quant_row_smem(gate_type, g_base + static_cast<size_t>(row) * gate_row_bytes, s_x, hidden, lane);
      const float uv = dot_quant_row_smem(up_type, u_base + static_cast<size_t>(row) * up_row_bytes, s_x, hidden, lane);
      if (lane == 0u) act_csr[static_cast<size_t>(idx) * inter + row] = silu_d(gv) * uv;
    }
    __syncthreads();
  }
}

// CSR-grouped down+weighted sum (IQ4_XS __dp4a fast path): reads each expert row ONCE per <=8 tokens.
template <int kWarpsPerBlock>
__global__ void qwen4_grouped_moe_down_sum_csr_iq4xs_kernel(
    const uint8_t* const* __restrict__ down_ptrs_e,
    uint64_t down_row_bytes,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ tokens,
    const float* __restrict__ weights,
    const float* __restrict__ act_csr,
    float* __restrict__ out,
    uint32_t hidden,
    uint32_t inter) {
  const uint32_t e = blockIdx.y;
  const uint32_t start = offsets[e];
  const uint32_t end = offsets[e + 1u];
  if (start >= end) return;
  const uint8_t* d_base = down_ptrs_e[e];
  if (!d_base) return;

  extern __shared__ uint8_t s_raw[];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
  const uint32_t ngroups = inter >> 5;
  const size_t xq_stride = static_cast<size_t>((inter + 15u) & ~15u);
  int8_t* s_xq = reinterpret_cast<int8_t*>(s_raw);
  float* s_xs = reinterpret_cast<float*>(s_raw + 8u * xq_stride);

  const uint32_t bpr = inter >> 8;
  const uint32_t ib = lane >> 2;
  const uint32_t sub = lane & 3u;

  for (uint32_t c_start = start; c_start < end; c_start += 8u) {
    const uint32_t cnt = (end - c_start > 8u) ? 8u : (end - c_start);
    const uint32_t total_groups = cnt * ngroups;
    for (uint32_t tg = warp; tg < total_groups; tg += kWarpsPerBlock) {
      const uint32_t slot = tg / ngroups;
      const uint32_t g = tg - slot * ngroups;
      const float v = act_csr[static_cast<size_t>(c_start + slot) * inter + g * 32u + lane];
      float amax = fabsf(v);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
      }
      const float d = amax / 127.0f;
      const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      const int qi = max(-127, min(127, __float2int_rn(v * inv_d)));
      s_xq[static_cast<size_t>(slot) * xq_stride + g * 32u + lane] = static_cast<int8_t>(qi);
      if (lane == 0u) s_xs[static_cast<size_t>(slot) * ngroups + g] = d;
    }
    __syncthreads();

    if (row < hidden) {
      const BlockIQ4XS* d_row = reinterpret_cast<const BlockIQ4XS*>(d_base + static_cast<size_t>(row) * down_row_bytes);
      float d_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (uint32_t b = 0u; b < bpr; ++b) {
        const uint32_t x_off = b * 256u + ib * 32u + sub * 4u;
        const uint32_t s_off = b * 8u + ib;
        const BlockIQ4XS* blk = d_row + b;
        const float d = fp16_to_f32_d(blk->d);
        const int ls = static_cast<int>(((blk->scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) |
                                        (((blk->scales_h >> (2u * ib)) & 3u) << 4));
        const float d_ls = d * static_cast<float>(ls - 32);
        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(blk->qs + ib * 16u + sub * 4u);
        const int32_t w_lo = static_cast<int32_t>(
            iq4nl_byte_reg(q4 & 0x0Fu) | (iq4nl_byte_reg((q4 >> 8) & 0x0Fu) << 8) |
            (iq4nl_byte_reg((q4 >> 16) & 0x0Fu) << 16) | (iq4nl_byte_reg((q4 >> 24) & 0x0Fu) << 24));
        const int32_t w_hi = static_cast<int32_t>(
            iq4nl_byte_reg((q4 >> 4) & 0x0Fu) | (iq4nl_byte_reg((q4 >> 12) & 0x0Fu) << 8) |
            (iq4nl_byte_reg((q4 >> 20) & 0x0Fu) << 16) | (iq4nl_byte_reg((q4 >> 28) & 0x0Fu) << 24));
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
          if (i < cnt) {
            const int8_t* xqi = s_xq + static_cast<size_t>(i) * xq_stride + x_off;
            const int32_t x_lo4 = *reinterpret_cast<const int32_t*>(xqi);
            const int32_t x_hi4 = *reinterpret_cast<const int32_t*>(xqi + 16u);
            const float xs = s_xs[static_cast<size_t>(i) * ngroups + s_off];
            int32_t idot = __dp4a(w_lo, x_lo4, 0);
            idot = __dp4a(w_hi, x_hi4, idot);
            d_acc[i] = fmaf(d_ls * xs, static_cast<float>(idot), d_acc[i]);
          }
        }
      }
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        if (i < cnt) {
          const float dv = warp_sum_d(d_acc[i]);
          if (lane == 0u) {
            const uint32_t t = tokens[c_start + i];
            const float w = weights[c_start + i];
            atomicAdd(&out[static_cast<size_t>(t) * hidden + row], w * dv);
          }
        }
      }
    }
    __syncthreads();
  }
}

template <int kWarpsPerBlock>
__global__ void qwen4_grouped_moe_down_sum_csr_generic_kernel(
    uint32_t down_type,
    const uint8_t* const* __restrict__ down_ptrs_e,
    uint64_t down_row_bytes,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ tokens,
    const float* __restrict__ weights,
    const float* __restrict__ act_csr,
    float* __restrict__ out,
    uint32_t hidden,
    uint32_t inter) {
  const uint32_t e = blockIdx.y;
  const uint32_t start = offsets[e];
  const uint32_t end = offsets[e + 1u];
  if (start >= end) return;
  const uint8_t* d_base = down_ptrs_e[e];
  if (!d_base) return;

  extern __shared__ float s_a[];
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t row = blockIdx.x * kWarpsPerBlock + warp;
  const uint32_t i4 = inter >> 2;
  const uint32_t nthreads = kWarpsPerBlock * 32u;

  for (uint32_t idx = start; idx < end; ++idx) {
    const float4* a4 = reinterpret_cast<const float4*>(act_csr + static_cast<size_t>(idx) * inter);
    float4* sa4 = reinterpret_cast<float4*>(s_a);
    for (uint32_t i = tid; i < i4; i += nthreads) sa4[i] = a4[i];
    __syncthreads();
    if (row < hidden) {
      const float dv = dot_quant_row_smem(down_type, d_base + static_cast<size_t>(row) * down_row_bytes, s_a, inter, lane);
      if (lane == 0u) {
        const uint32_t t = tokens[idx];
        const float w = weights[idx];
        atomicAdd(&out[static_cast<size_t>(t) * hidden + row], w * dv);
      }
    }
    __syncthreads();
  }
}

// IMMA.16832 Tensor Core CSR-grouped down+weighted sum for IQ4_XS (BM=64 rows/CTA, BN=16 tok/tile, BK=32).
__global__ void __launch_bounds__(128) qwen4_grouped_moe_down_sum_csr_iq4xs_imma_kernel(
    const uint8_t* const* __restrict__ down_ptrs_e,
    uint64_t down_row_bytes,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ tokens,
    const float* __restrict__ weights,
    const float* __restrict__ act_csr,
    float* __restrict__ out,
    uint32_t hidden,
    uint32_t inter) {
#if __CUDA_ARCH__ >= 800
  const uint32_t e = blockIdx.y;
  const uint32_t start = offsets[e];
  const uint32_t end = offsets[e + 1u];
  if (start >= end) return;
  const uint8_t* d_base = down_ptrs_e[e];
  if (!d_base) return;

  constexpr uint32_t kStride = 48u;
  __shared__ alignas(16) int8_t s_x[16][kStride];
  __shared__ alignas(16) float s_xd[16];
  __shared__ alignas(16) int8_t s_w[4][16][kStride];
  __shared__ alignas(16) float s_wd[4][16];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t r_base = blockIdx.x * 64u + warp * 16u;
  const uint32_t bpr = inter >> 8;
  const int zero[4] = {0, 0, 0, 0};

  for (uint32_t c_start = start; c_start < end; c_start += 16u) {
    const uint32_t cnt = (end - c_start > 16u) ? 16u : (end - c_start);
    float d_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (uint32_t b = 0u; b < bpr; ++b) {
#pragma unroll
      for (uint32_t ib = 0u; ib < 8u; ++ib) {
        const uint32_t col_off = b * 256u + ib * 32u;
        for (uint32_t tk = warp; tk < 16u; tk += 4u) {
          if (tk < cnt) {
            const float v = act_csr[static_cast<size_t>(c_start + tk) * inter + col_off + lane];
            float amax = fabsf(v);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            const float d = amax / 127.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            s_x[tk][lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv_d))));
            if (lane == 0u) s_xd[tk] = d;
          } else {
            s_x[tk][lane] = 0;
            if (lane == 0u) s_xd[tk] = 0.0f;
          }
        }
        __syncthreads();

        if (lane < 16u) {
          const uint32_t row = r_base + lane;
          int8_t* dst = s_w[warp][lane];
          if (row >= hidden) {
            for (uint32_t i = 0u; i < 32u; ++i) dst[i] = 0;
            s_wd[warp][lane] = 0.0f;
          } else {
            const BlockIQ4XS* blk = reinterpret_cast<const BlockIQ4XS*>(d_base + static_cast<size_t>(row) * down_row_bytes) + b;
            const float d = fp16_to_f32_d(blk->d);
            const int ls = static_cast<int>(((blk->scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) |
                                            (((blk->scales_h >> (2u * ib)) & 3u) << 4));
            s_wd[warp][lane] = d * static_cast<float>(ls - 32);
            const uint8_t* qs = blk->qs + ib * 16u;
#pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
              const uint8_t q = qs[i];
              dst[i] = static_cast<int8_t>(iq4nl_byte_reg(q & 0x0Fu));
              dst[i + 16u] = static_cast<int8_t>(iq4nl_byte_reg(q >> 4));
            }
          }
        }
        __syncwarp();

        uint32_t a[4];
        sm86::ldmatrix_x4(a, &s_w[warp][lane & 15u][((lane >> 4) & 1u) * 16u]);
        const float wd0 = s_wd[warp][g];
        const float wd1 = s_wd[warp][g + 8u];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          const uint32_t cn = static_cast<uint32_t>(ni) * 8u;
          uint32_t bv[2];
          sm86::ldmatrix_x2(bv, &s_x[cn + (lane & 7u)][((lane >> 3) & 1u) * 16u]);
          const float xs0 = s_xd[cn + 2u * t];
          const float xs1 = s_xd[cn + 2u * t + 1u];
          int dv[4];
          sm86::mma_s8_m16n8k32(dv, a, bv, zero);
          d_acc[ni][0] = fmaf(wd0 * xs0, static_cast<float>(dv[0]), d_acc[ni][0]);
          d_acc[ni][1] = fmaf(wd0 * xs1, static_cast<float>(dv[1]), d_acc[ni][1]);
          d_acc[ni][2] = fmaf(wd1 * xs0, static_cast<float>(dv[2]), d_acc[ni][2]);
          d_acc[ni][3] = fmaf(wd1 * xs1, static_cast<float>(dv[3]), d_acc[ni][3]);
        }
        __syncthreads();
      }
    }

    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const uint32_t c0 = static_cast<uint32_t>(ni) * 8u + 2u * t;
      const uint32_t c1 = c0 + 1u;
      if (c0 < cnt) {
        const uint32_t tk0 = tokens[c_start + c0];
        const float w0 = weights[c_start + c0];
        if (r0 < hidden) atomicAdd(&out[static_cast<size_t>(tk0) * hidden + r0], w0 * d_acc[ni][0]);
        if (r1 < hidden) atomicAdd(&out[static_cast<size_t>(tk0) * hidden + r1], w0 * d_acc[ni][2]);
      }
      if (c1 < cnt) {
        const uint32_t tk1 = tokens[c_start + c1];
        const float w1 = weights[c_start + c1];
        if (r0 < hidden) atomicAdd(&out[static_cast<size_t>(tk1) * hidden + r0], w1 * d_acc[ni][1]);
        if (r1 < hidden) atomicAdd(&out[static_cast<size_t>(tk1) * hidden + r1], w1 * d_acc[ni][3]);
      }
    }
  }
#else
  (void)down_ptrs_e; (void)down_row_bytes; (void)offsets; (void)tokens;
  (void)weights; (void)act_csr; (void)out; (void)hidden; (void)inter;
#endif
}

int launch_qwen4_grouped_moe_gate_up_swiglu_csr_f32(uint32_t gate_type,
                                                    const uint8_t* const* d_gate_ptrs_e,
                                                    uint32_t up_type,
                                                    const uint8_t* const* d_up_ptrs_e,
                                                    const uint32_t* d_offsets,
                                                    const uint32_t* d_tokens,
                                                    uint32_t num_experts,
                                                    const float* d_x,
                                                    float* d_act_csr,
                                                    uint32_t hidden,
                                                    uint32_t inter,
                                                    void* stream) noexcept {
  if (!d_gate_ptrs_e || !d_up_ptrs_e || !d_offsets || !d_tokens || !d_x || !d_act_csr ||
      num_experts == 0u || hidden == 0u || inter == 0u || (hidden & 3u) != 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t g_rb = moe_row_bytes(gate_type, hidden);
  const uint64_t u_rb = moe_row_bytes(up_type, hidden);
  if (g_rb == 0ULL || u_rb == 0ULL) return static_cast<int>(cudaErrorInvalidValue);
  constexpr int kWarps = 8;
  const dim3 block(kWarps * 32u);
  const dim3 grid((inter + kWarps - 1u) / kWarps, num_experts);
  cudaStream_t cs = static_cast<cudaStream_t>(stream);
  if (gate_type == 23u && up_type == 23u && (hidden & 255u) == 0u) {
    const size_t xq_stride = static_cast<size_t>((hidden + 15u) & ~15u);
    const size_t smem = 8u * (xq_stride + static_cast<size_t>(hidden >> 5) * sizeof(float));
    if (smem <= 44u * 1024u) {
      qwen4_grouped_moe_gate_up_swiglu_csr_iq4xs_kernel<kWarps><<<grid, block, smem, cs>>>(
          d_gate_ptrs_e, g_rb, d_up_ptrs_e, u_rb, d_offsets, d_tokens, d_x, d_act_csr, hidden, inter);
      return static_cast<int>(cudaGetLastError());
    }
  }
  const size_t smem = static_cast<size_t>(hidden) * sizeof(float);
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  qwen4_grouped_moe_gate_up_swiglu_csr_generic_kernel<kWarps><<<grid, block, smem, cs>>>(
      gate_type, d_gate_ptrs_e, g_rb, up_type, d_up_ptrs_e, u_rb, d_offsets, d_tokens, d_x, d_act_csr, hidden, inter);
  return static_cast<int>(cudaGetLastError());
}

int launch_qwen4_grouped_moe_down_sum_csr_f32(uint32_t down_type,
                                              const uint8_t* const* d_down_ptrs_e,
                                              const uint32_t* d_offsets,
                                              const uint32_t* d_tokens,
                                              const float* d_weights,
                                              uint32_t num_experts,
                                              uint32_t m_tokens,
                                              const float* d_act_csr,
                                              float* d_out,
                                              uint32_t hidden,
                                              uint32_t inter,
                                              void* stream) noexcept {
  if (!d_down_ptrs_e || !d_offsets || !d_tokens || !d_weights || !d_act_csr || !d_out ||
      num_experts == 0u || m_tokens == 0u || hidden == 0u || inter == 0u || (inter & 3u) != 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t d_rb = moe_row_bytes(down_type, inter);
  if (d_rb == 0ULL) return static_cast<int>(cudaErrorInvalidValue);
  cudaStream_t cs = static_cast<cudaStream_t>(stream);
  cudaMemsetAsync(d_out, 0, static_cast<size_t>(m_tokens) * hidden * sizeof(float), cs);
  constexpr int kWarps = 8;
  const dim3 block(kWarps * 32u);
  const dim3 grid((hidden + kWarps - 1u) / kWarps, num_experts);
  if (down_type == 23u && (inter & 255u) == 0u) {
    const dim3 imma_grid((hidden + 63u) / 64u, num_experts);
    const dim3 imma_block(128u);
    qwen4_grouped_moe_down_sum_csr_iq4xs_imma_kernel<<<imma_grid, imma_block, 0, cs>>>(
        d_down_ptrs_e, d_rb, d_offsets, d_tokens, d_weights, d_act_csr, d_out, hidden, inter);
    return static_cast<int>(cudaGetLastError());
  }
  const size_t smem = static_cast<size_t>(inter) * sizeof(float);
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  qwen4_grouped_moe_down_sum_csr_generic_kernel<kWarps><<<grid, block, smem, cs>>>(
      down_type, d_down_ptrs_e, d_rb, d_offsets, d_tokens, d_weights, d_act_csr, d_out, hidden, inter);
  return static_cast<int>(cudaGetLastError());
}

int launch_q8_0_gemv_fast_f32(const uint8_t* d_w,
                              const float* d_x,
                              float* d_y,
                              uint32_t rows,
                              uint32_t cols,
                              void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 32u) != 0 ||
      (reinterpret_cast<uintptr_t>(d_x) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(d_w) & 1u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const size_t xs_end = static_cast<size_t>((cols + 15u) & ~15u) +
                        static_cast<size_t>(cols >> 5) * sizeof(float);
  constexpr int kWarps = 8;
  const size_t smem = ((xs_end + 15u) & ~15u) + static_cast<size_t>(kWarps) * 2176u;
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid((rows + (kWarps * 2u) - 1u) / (kWarps * 2u));
  const dim3 block(kWarps * 32u);
  q8_0_gemv_fast_kernel<kWarps><<<grid, block, smem, static_cast<cudaStream_t>(stream)>>>(
      d_w, d_x, d_y, rows, cols);
  return static_cast<int>(cudaGetLastError());
}

int launch_bf16_gemv_fast_f32(const uint8_t* d_w,
                              const float* d_x,
                              float* d_y,
                              uint32_t rows,
                              uint32_t cols,
                              void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols & 7u) != 0 ||
      (reinterpret_cast<uintptr_t>(d_w) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(d_x) & 15u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const size_t smem = static_cast<size_t>(cols) * sizeof(float);
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  constexpr int kWarps = 8;
  const dim3 grid((rows + kWarps - 1u) / kWarps);
  const dim3 block(kWarps * 32u);
  bf16_gemv_fast_kernel<kWarps><<<grid, block, smem, static_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const uint16_t*>(d_w), d_x, d_y, rows, cols);
  return static_cast<int>(cudaGetLastError());
}

int launch_q6k_gemv_fast_f32(const uint8_t* d_w,
                             const float* d_x,
                             float* d_y,
                             uint32_t rows,
                             uint32_t cols,
                             void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 256u) != 0 ||
      (reinterpret_cast<uintptr_t>(d_x) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(d_w) & 1u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const size_t smem = static_cast<size_t>(cols) * sizeof(float);
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  constexpr int kWarps = 8;
  const dim3 grid((rows + (kWarps * 4u) - 1u) / (kWarps * 4u));
  const dim3 block(kWarps * 32u);
  q6k_gemv_fast_kernel<kWarps><<<grid, block, smem, static_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const BlockQ6K*>(d_w), d_x, d_y, rows, cols);
  return static_cast<int>(cudaGetLastError());
}

int launch_qwen4_moe_front_fused_f32(const float* d_router_f32,
                                     const float* d_shexp_gate_inp_f32,
                                     const uint8_t* d_shexp_gate_q8,
                                     const uint8_t* d_shexp_up_q8,
                                     const float* d_x,
                                     float* d_router_logits,
                                     float* d_shexp_gate_out,
                                     float* d_ffn_gate,
                                     float* d_ffn_up,
                                     uint32_t num_experts,
                                     uint32_t hidden,
                                     uint32_t inter,
                                     void* stream) noexcept {
  if (!d_router_f32 || !d_shexp_gate_inp_f32 || !d_shexp_gate_q8 || !d_shexp_up_q8 ||
      !d_x || !d_router_logits || !d_shexp_gate_out || !d_ffn_gate || !d_ffn_up ||
      hidden == 0 || (hidden % 32u) != 0 || num_experts == 0 || inter == 0 ||
      ((reinterpret_cast<uintptr_t>(d_x) | reinterpret_cast<uintptr_t>(d_router_f32) |
        reinterpret_cast<uintptr_t>(d_shexp_gate_inp_f32)) & 15u) != 0 ||
      ((reinterpret_cast<uintptr_t>(d_shexp_gate_q8) | reinterpret_cast<uintptr_t>(d_shexp_up_q8)) & 1u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const size_t smem = static_cast<size_t>(hidden) * sizeof(float);
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  constexpr int kWarps = 8;
  const uint32_t r_blks = (num_experts + kWarps - 1u) / kWarps;
  const uint32_t s_blks = (inter + kWarps - 1u) / kWarps;
  const dim3 grid(r_blks + 1u + 2u * s_blks);
  const dim3 block(kWarps * 32u);
  qwen4_moe_front_fused_kernel<kWarps><<<grid, block, smem, static_cast<cudaStream_t>(stream)>>>(
      d_router_f32, d_shexp_gate_inp_f32, d_shexp_gate_q8, d_shexp_up_q8,
      d_x, d_router_logits, d_shexp_gate_out, d_ffn_gate, d_ffn_up,
      r_blks, s_blks, num_experts, hidden, inter);
  return static_cast<int>(cudaGetLastError());
}

int launch_qwen4_shexp_swiglu_down_f32(const uint8_t* d_shexp_down_q8,
                                       const float* d_ffn_gate,
                                       const float* d_ffn_up,
                                       float* d_y,
                                       uint32_t hidden,
                                       uint32_t inter,
                                       void* stream) noexcept {
  if (!d_shexp_down_q8 || !d_ffn_gate || !d_ffn_up || !d_y ||
      hidden == 0 || inter == 0 || (inter % 32u) != 0 ||
      (reinterpret_cast<uintptr_t>(d_shexp_down_q8) & 1u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const size_t smem = static_cast<size_t>(inter) * sizeof(float);
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  constexpr int kWarps = 8;
  const dim3 grid((hidden + kWarps - 1u) / kWarps);
  const dim3 block(kWarps * 32u);
  qwen4_shexp_swiglu_down_kernel<kWarps><<<grid, block, smem, static_cast<cudaStream_t>(stream)>>>(
      d_shexp_down_q8, d_ffn_gate, d_ffn_up, d_y, hidden, inter);
  return static_cast<int>(cudaGetLastError());
}

// Fused HC down projection (Q8_0, Q8_1 __dp4a) + SiLU(0.25*v) low / 2*sigmoid(0.25*v) inject.
template <int kWarpsPerBlock>
__global__ void qwen4_hc_down_low_inject_q8_kernel(const uint8_t* __restrict__ w,
                                                   const float* __restrict__ x,
                                                   float* __restrict__ low,
                                                   float* __restrict__ inject,
                                                   uint32_t rank,
                                                   uint32_t total_rows,
                                                   uint32_t cols) {
  extern __shared__ uint8_t s_raw[];
  int8_t* s_xq = reinterpret_cast<int8_t*>(s_raw);
  float* s_xs = reinterpret_cast<float*>(s_raw + ((cols + 15u) & ~15u));
  const uint32_t xs_end = ((cols + 15u) & ~15u) + ((cols >> 5) * static_cast<uint32_t>(sizeof(float)));
  uint8_t* s_buf2 = s_raw + ((xs_end + 15u) & ~15u) + (threadIdx.x >> 5) * 2176u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t ngroups = cols >> 5;

  for (uint32_t g = warp; g < ngroups; g += kWarpsPerBlock) {
    const float v = x[g * 32u + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    s_xq[g * 32u + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv_d))));
    if (lane == 0) s_xs[g] = d;
  }
  __syncthreads();

  const uint64_t rb = static_cast<uint64_t>(ngroups) * 34u;
  const uint32_t r0 = blockIdx.x * (kWarpsPerBlock * 2u) + warp * 2u;
  const bool can_cpasync = ((cols & 1023u) == 0u) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
#pragma unroll
  for (uint32_t rr = 0; rr < 2u; ++rr) {
    const uint32_t r = r0 + rr;
    if (r >= total_rows) break;
    const uint8_t* rp = w + static_cast<size_t>(r) * rb;
    const float v = can_cpasync
        ? dot_q8_0_row_q8_dp4a_cpasync(rp, s_xq, s_xs, s_buf2, cols, lane)
        : dot_q8_0_row_q8_dp4a(rp, s_xq, s_xs, cols, lane);
    if (lane == 0) {
      const float sv = v * 0.25f;
      if (r < rank) {
        low[r] = silu_d(sv);
      } else if (inject != nullptr) {
        inject[r - rank] = 2.0f / (1.0f + __expf(-sv));
      }
    }
  }
}

// Fused HC up projection (Q8_0, Q8_1 __dp4a) + multi-stream sigmoid mix.
// 1 warp computes all `streams` rows for one output dim d (reuses s_xq/s_xs across all streams!).
template <int kWarpsPerBlock>
__global__ void qwen4_hc_up_mix_q8_kernel(const uint8_t* __restrict__ w,
                                          const float* __restrict__ low,
                                          const float* __restrict__ N,
                                          float* __restrict__ x,
                                          uint32_t streams,
                                          uint32_t dim,
                                          uint32_t rank) {
  extern __shared__ uint8_t s_raw[];
  int8_t* s_xq = reinterpret_cast<int8_t*>(s_raw);
  float* s_xs = reinterpret_cast<float*>(s_raw + ((rank + 15u) & ~15u));
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t ngroups = rank >> 5;

  for (uint32_t g = warp; g < ngroups; g += kWarpsPerBlock) {
    const float v = low[g * 32u + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    s_xq[g * 32u + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv_d))));
    if (lane == 0) s_xs[g] = d;
  }
  __syncthreads();

  const uint32_t d = blockIdx.x * kWarpsPerBlock + warp;
  if (d >= dim) return;
  const uint64_t rb = static_cast<uint64_t>(ngroups) * 34u;
  float acc = 0.0f;
  for (uint32_t s = 0; s < streams; ++s) {
    const uint32_t row = s * dim + d;
    const float v = dot_q8_0_row_q8_dp4a(w + static_cast<size_t>(row) * rb, s_xq, s_xs, rank, lane);
    if (lane == 0) {
      acc = fmaf(1.0f / (1.0f + __expf(-v)), N[row], acc);
    }
  }
  if (lane == 0) {
    x[d] = acc / static_cast<float>(streams);
  }
}

int launch_hc_inject_add_and_norm_f32(float* d_H,
                                      const float* d_inject,
                                      const float* d_y,
                                      const float* d_y2,
                                      const float* d_y2_gate,
                                      const float* d_norm_w,
                                      float* d_N,
                                      uint32_t streams,
                                      uint32_t dim,
                                      float eps,
                                      void* stream) noexcept {
  if (!d_H || !d_inject || !d_y || !d_norm_w || !d_N || streams == 0 || dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  hc_inject_add_and_norm_kernel<<<streams, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_H, d_inject, d_y, d_y2, d_y2_gate, d_norm_w, d_N, dim, eps);
  return static_cast<int>(cudaGetLastError());
}

// Fused Q8_0 pair GEMV (e.g. GDN qkv_gate + beta_alpha): quantizes x ONCE per block in SMEM.
template <int kWarpsPerBlock>
__global__ void q8_0_gemv_pair_kernel(const uint8_t* __restrict__ w0, uint32_t rows0, float* __restrict__ y0,
                                      const uint8_t* __restrict__ w1, uint32_t rows1, float* __restrict__ y1,
                                      const float* __restrict__ x, uint32_t cols) {
  extern __shared__ uint8_t s_raw[];
  int8_t* s_xq = reinterpret_cast<int8_t*>(s_raw);
  float* s_xs = reinterpret_cast<float*>(s_raw + ((cols + 15u) & ~15u));
  const uint32_t xs_end = ((cols + 15u) & ~15u) + ((cols >> 5) * static_cast<uint32_t>(sizeof(float)));
  uint8_t* s_buf2 = s_raw + ((xs_end + 15u) & ~15u) + (threadIdx.x >> 5) * 2176u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t ngroups = cols >> 5;

  for (uint32_t g = warp; g < ngroups; g += kWarpsPerBlock) {
    const float v = x[g * 32u + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    s_xq[g * 32u + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv_d))));
    if (lane == 0) s_xs[g] = d;
  }
  __syncthreads();

  const uint64_t rb = static_cast<uint64_t>(ngroups) * 34u;
  const uint32_t r0 = blockIdx.x * (kWarpsPerBlock * 2u) + warp * 2u;
  const uint32_t total = rows0 + rows1;
  const bool can_cpasync = ((cols & 1023u) == 0u) &&
                           (((reinterpret_cast<uintptr_t>(w0) | reinterpret_cast<uintptr_t>(w1)) & 15u) == 0u);
#pragma unroll
  for (uint32_t rr = 0; rr < 2u; ++rr) {
    const uint32_t r = r0 + rr;
    if (r >= total) break;
    const uint8_t* row_ptr = (r < rows0)
        ? (w0 + static_cast<size_t>(r) * rb)
        : (w1 + static_cast<size_t>(r - rows0) * rb);
    const float v = can_cpasync
        ? dot_q8_0_row_q8_dp4a_cpasync(row_ptr, s_xq, s_xs, s_buf2, cols, lane)
        : dot_q8_0_row_q8_dp4a(row_ptr, s_xq, s_xs, cols, lane);
    if (lane == 0) {
      if (r < rows0) y0[r] = v;
      else y1[r - rows0] = v;
    }
  }
}

// Fused Q8_0 triple GEMV (e.g. Full-Attn Q + K + V): quantizes x ONCE per block in SMEM.
template <int kWarpsPerBlock>
__global__ void q8_0_gemv_triple_kernel(const uint8_t* __restrict__ w0, uint32_t rows0, float* __restrict__ y0,
                                        const uint8_t* __restrict__ w1, uint32_t rows1, float* __restrict__ y1,
                                        const uint8_t* __restrict__ w2, uint32_t rows2, float* __restrict__ y2,
                                        const float* __restrict__ x, uint32_t cols) {
  extern __shared__ uint8_t s_raw[];
  int8_t* s_xq = reinterpret_cast<int8_t*>(s_raw);
  float* s_xs = reinterpret_cast<float*>(s_raw + ((cols + 15u) & ~15u));
  const uint32_t xs_end = ((cols + 15u) & ~15u) + ((cols >> 5) * static_cast<uint32_t>(sizeof(float)));
  uint8_t* s_buf2 = s_raw + ((xs_end + 15u) & ~15u) + (threadIdx.x >> 5) * 2176u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t ngroups = cols >> 5;

  for (uint32_t g = warp; g < ngroups; g += kWarpsPerBlock) {
    const float v = x[g * 32u + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    s_xq[g * 32u + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v * inv_d))));
    if (lane == 0) s_xs[g] = d;
  }
  __syncthreads();

  const uint64_t rb = static_cast<uint64_t>(ngroups) * 34u;
  const uint32_t r0 = blockIdx.x * (kWarpsPerBlock * 2u) + warp * 2u;
  const uint32_t r01 = rows0 + rows1;
  const uint32_t total = r01 + rows2;
  const bool can_cpasync = ((cols & 1023u) == 0u) &&
                           (((reinterpret_cast<uintptr_t>(w0) | reinterpret_cast<uintptr_t>(w1) |
                              reinterpret_cast<uintptr_t>(w2)) & 15u) == 0u);
#pragma unroll
  for (uint32_t rr = 0; rr < 2u; ++rr) {
    const uint32_t r = r0 + rr;
    if (r >= total) break;
    const uint8_t* row_ptr = (r < rows0)
        ? (w0 + static_cast<size_t>(r) * rb)
        : ((r < r01)
               ? (w1 + static_cast<size_t>(r - rows0) * rb)
               : (w2 + static_cast<size_t>(r - r01) * rb));
    const float v = can_cpasync
        ? dot_q8_0_row_q8_dp4a_cpasync(row_ptr, s_xq, s_xs, s_buf2, cols, lane)
        : dot_q8_0_row_q8_dp4a(row_ptr, s_xq, s_xs, cols, lane);
    if (lane == 0) {
      if (r < rows0) y0[r] = v;
      else if (r < r01) y1[r - rows0] = v;
      else y2[r - r01] = v;
    }
  }
}

int launch_qwen4_hc_down_low_inject_q8_f32(const uint8_t* d_w_q8,
                                           const float* d_N,
                                           float* d_low,
                                           float* d_inject,
                                           uint32_t rank,
                                           uint32_t streams,
                                           uint32_t cols,
                                           void* stream) noexcept {
  if (!d_w_q8 || !d_N || !d_low || rank == 0 || cols == 0 || (cols % 32u) != 0 ||
      (reinterpret_cast<uintptr_t>(d_w_q8) & 1u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t total_rows = rank + (d_inject ? streams : 0u);
  const size_t xs_end = static_cast<size_t>((cols + 15u) & ~15u) +
                        static_cast<size_t>(cols >> 5) * sizeof(float);
  constexpr int kWarps = 8;
  const size_t smem = ((xs_end + 15u) & ~15u) + static_cast<size_t>(kWarps) * 2176u;
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid((total_rows + (kWarps * 2u) - 1u) / (kWarps * 2u));
  const dim3 block(kWarps * 32u);
  qwen4_hc_down_low_inject_q8_kernel<kWarps><<<grid, block, smem, static_cast<cudaStream_t>(stream)>>>(
      d_w_q8, d_N, d_low, d_inject, rank, total_rows, cols);
  return static_cast<int>(cudaGetLastError());
}

int launch_qwen4_hc_up_mix_q8_f32(const uint8_t* d_w_q8,
                                  const float* d_low,
                                  const float* d_N,
                                  float* d_x,
                                  uint32_t streams,
                                  uint32_t dim,
                                  uint32_t rank,
                                  void* stream) noexcept {
  if (!d_w_q8 || !d_low || !d_N || !d_x || streams == 0 || dim == 0 || rank == 0 ||
      (rank % 32u) != 0 || (reinterpret_cast<uintptr_t>(d_w_q8) & 1u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const size_t smem = static_cast<size_t>((rank + 15u) & ~15u) +
                      static_cast<size_t>(rank >> 5) * sizeof(float);
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  constexpr int kWarps = 8;
  const dim3 grid((dim + kWarps - 1u) / kWarps);
  const dim3 block(kWarps * 32u);
  qwen4_hc_up_mix_q8_kernel<kWarps><<<grid, block, smem, static_cast<cudaStream_t>(stream)>>>(
      d_w_q8, d_low, d_N, d_x, streams, dim, rank);
  return static_cast<int>(cudaGetLastError());
}

int launch_q8_0_gemv_pair_f32(const uint8_t* d_w0, uint32_t rows0, float* d_y0,
                              const uint8_t* d_w1, uint32_t rows1, float* d_y1,
                              const float* d_x, uint32_t cols,
                              void* stream) noexcept {
  if (!d_w0 || !d_y0 || !d_w1 || !d_y1 || !d_x || cols == 0 || (cols % 32u) != 0 ||
      cols > 40u * 1024u || rows0 == 0 || rows1 > 0xFFFFFFFFu - rows0 ||
      (((reinterpret_cast<uintptr_t>(d_w0) | reinterpret_cast<uintptr_t>(d_w1)) & 1u) != 0)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const size_t xs_end = static_cast<size_t>((cols + 15u) & ~15u) +
                        static_cast<size_t>(cols >> 5) * sizeof(float);
  constexpr int kWarps = 8;
  const size_t smem = ((xs_end + 15u) & ~15u) + static_cast<size_t>(kWarps) * 2176u;
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  const uint32_t total = rows0 + rows1;
  const dim3 grid((total + (kWarps * 2u) - 1u) / (kWarps * 2u));
  const dim3 block(kWarps * 32u);
  q8_0_gemv_pair_kernel<kWarps><<<grid, block, smem, static_cast<cudaStream_t>(stream)>>>(
      d_w0, rows0, d_y0, d_w1, rows1, d_y1, d_x, cols);
  return static_cast<int>(cudaGetLastError());
}

int launch_q8_0_gemv_triple_f32(const uint8_t* d_w0, uint32_t rows0, float* d_y0,
                                const uint8_t* d_w1, uint32_t rows1, float* d_y1,
                                const uint8_t* d_w2, uint32_t rows2, float* d_y2,
                                const float* d_x, uint32_t cols,
                                void* stream) noexcept {
  if (!d_w0 || !d_y0 || !d_w1 || !d_y1 || !d_w2 || !d_y2 || !d_x || cols == 0 ||
      (cols % 32u) != 0 || cols > 40u * 1024u || rows0 == 0 ||
      rows1 > 0xFFFFFFFFu - rows0 || rows2 > 0xFFFFFFFFu - (rows0 + rows1) ||
      (((reinterpret_cast<uintptr_t>(d_w0) | reinterpret_cast<uintptr_t>(d_w1) |
         reinterpret_cast<uintptr_t>(d_w2)) & 1u) != 0)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const size_t xs_end = static_cast<size_t>((cols + 15u) & ~15u) +
                        static_cast<size_t>(cols >> 5) * sizeof(float);
  constexpr int kWarps = 8;
  const size_t smem = ((xs_end + 15u) & ~15u) + static_cast<size_t>(kWarps) * 2176u;
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  const uint32_t total = rows0 + rows1 + rows2;
  const dim3 grid((total + (kWarps * 2u) - 1u) / (kWarps * 2u));
  const dim3 block(kWarps * 32u);
  q8_0_gemv_triple_kernel<kWarps><<<grid, block, smem, static_cast<cudaStream_t>(stream)>>>(
      d_w0, rows0, d_y0, d_w1, rows1, d_y1, d_w2, rows2, d_y2, d_x, cols);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
