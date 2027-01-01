// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/quant_pack.hpp"
#include "internal/sm86_primitives.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

using namespace sm86;

inline void fwht128_ortho_host(float* x) noexcept {
  for (int len = 1; len < 128; len <<= 1) {
    for (int i = 0; i < 128; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const float u = x[i + j];
        const float v = x[i + j + len];
        x[i + j] = u + v;
        x[i + j + len] = u - v;
      }
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  for (int i = 0; i < 128; ++i) x[i] *= kInvSqrt128;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  return v;
}

// Emit one 32-element BlockQ8_1 from 1 float per lane across a warp.
__device__ __forceinline__ void warp_emit_q8_1(float v, BlockQ8_1* dst, int lane) {
  const float amax = warp_max(fabsf(v));
  const float d = amax * (1.0f / 127.0f);
  const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int qi = __float2int_rn(v * id);
  qi = max(-127, min(127, qi));
  const int sum_q = warp_sum_i32(qi);
  dst->qs[lane] = static_cast<int8_t>(qi);
  if (lane == 0) {
    dst->d = f32_to_fp16_bits_rn(d);
    dst->s = f32_to_fp16_bits_rn(d * i2f_exact(sum_q));
  }
}

// ---------------------------------------------------------------------------
// 1. Vectorized FP32 / FP16 -> Q8_1 Quantizers (0B smem, 1 warp = 1 block32)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128) quantize_f32_to_q8_1_kernel(
    const float* __restrict__ x, BlockQ8_1* __restrict__ out,
    uint32_t total_blocks) {
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (blk >= total_blocks) return;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const float v = x[static_cast<size_t>(blk) * 32u + lane];
  warp_emit_q8_1(v, out + blk, lane);
}

__global__ void __launch_bounds__(128) quantize_f16_to_q8_1_kernel(
    const uint16_t* __restrict__ x, BlockQ8_1* __restrict__ out,
    uint32_t total_blocks) {
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (blk >= total_blocks) return;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const float v = fp16_bits_to_f32(x[static_cast<size_t>(blk) * 32u + lane]);
  warp_emit_q8_1(v, out + blk, lane);
}

// ---------------------------------------------------------------------------
// 2. Fused (Optional Residual Add) + RMSNorm + Q8_1 (with small-T multi-CTA split)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) fused_rmsnorm_q8_1_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ out_residual,
    float* __restrict__ out_norm,
    BlockQ8_1* __restrict__ out_q8_1,
    uint32_t dim,
    float eps,
    uint32_t blocks_per_row) {
  const uint32_t row = blockIdx.x;
  const uint32_t split_id = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const int lane = static_cast<int>(tid & 31u);
  const int warp = static_cast<int>(tid >> 5);

  const float* xr = x + static_cast<size_t>(row) * dim;
  const float* rr = residual ? (residual + static_cast<size_t>(row) * dim) : nullptr;
  float* orr = out_residual ? (out_residual + static_cast<size_t>(row) * dim) : nullptr;
  float* onr = out_norm ? (out_norm + static_cast<size_t>(row) * dim) : nullptr;
  const uint32_t nb = dim >> 5;
  BlockQ8_1* ob = out_q8_1 + static_cast<size_t>(row) * nb;

  // Step 1: Coalesced float4 sum-of-squares across the full row (exact across all split CTAs).
  float local_ss = 0.0f;
  const uint32_t n4 = dim >> 2;
  const bool aligned4 = ((dim & 3u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) &&
                        (!rr || (reinterpret_cast<uintptr_t>(rr) & 15u) == 0u);
  if (aligned4) {
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const float4* r4 = rr ? reinterpret_cast<const float4*>(rr) : nullptr;
    for (uint32_t i = tid; i < n4; i += 256u) {
      float4 vx = x4[i];
      if (r4) {
        const float4 vr = r4[i];
        vx.x += vr.x; vx.y += vr.y; vx.z += vr.z; vx.w += vr.w;
      }
      local_ss += vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
    }
  } else {
    for (uint32_t c = tid; c < dim; c += 256u) {
      float v = xr[c];
      if (rr) v += rr[c];
      local_ss += v * v;
    }
  }

  local_ss = warp_sum(local_ss);
  __shared__ float smem[8];
  if (lane == 0) smem[warp] = local_ss;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < 8) ? smem[lane] : 0.0f;
    s = warp_sum(s);
    if (lane == 0) smem[0] = rsqrtf(s / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv_rms = smem[0];

  // Step 2: Slice Q8_1 blocks evenly across split CTAs (8 warps per CTA, 1 warp = 1 block32).
  const uint32_t blk_per_cta = (nb + blocks_per_row - 1u) / blocks_per_row;
  const uint32_t b_begin = split_id * blk_per_cta;
  const uint32_t b_end = (b_begin + blk_per_cta < nb) ? (b_begin + blk_per_cta) : nb;

  for (uint32_t b = b_begin + static_cast<uint32_t>(warp); b < b_end; b += 8u) {
    const uint32_t c = (b << 5) + static_cast<uint32_t>(lane);
    float v = xr[c];
    if (rr) v += rr[c];
    if (orr) orr[c] = v;
    const float y = v * inv_rms * weight[c];
    if (onr) onr[c] = y;
    warp_emit_q8_1(y, ob + b, lane);
  }
}

// ---------------------------------------------------------------------------
// 3. Fused SwiGLU (optional clamping) -> Q8_1 (0B smem, zero FP32 round-trip)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128) fused_swiglu_q8_1_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    BlockQ8_1* __restrict__ out_q8_1,
    uint32_t total_blocks,
    float clamp_limit) {
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (blk >= total_blocks) return;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const size_t idx = static_cast<size_t>(blk) * 32u + lane;
  float g = gate[idx];
  float u = up[idx];
  if (clamp_limit > 0.0f) {
    g = fminf(g, clamp_limit);
    u = fmaxf(-clamp_limit, fminf(clamp_limit, u));
  }
  const float val = (g / (1.0f + __expf(-g))) * u;
  warp_emit_q8_1(val, out_q8_1 + blk, lane);
}

// ---------------------------------------------------------------------------
// 4. Load-Time GPU VRAM Split-Repackers (16B-aligned Q + contiguous scales)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128) split_repack_q8_0_kernel(
    const BlockQ8_0* __restrict__ src,
    int8_t* __restrict__ dst_q,
    uint16_t* __restrict__ dst_d,
    uint32_t total_blocks) {
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (blk >= total_blocks) return;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const BlockQ8_0* s = src + blk;
  dst_q[static_cast<size_t>(blk) * 32u + lane] = s->qs[lane];
  if (lane == 0) dst_d[blk] = s->d;
}

__global__ void __launch_bounds__(128) split_repack_nvfp4_kernel(
    const BlockNVFP4* __restrict__ src,
    uint8_t* __restrict__ dst_qs,
    uint8_t* __restrict__ dst_scales,
    uint32_t total_blocks) {
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (blk >= total_blocks) return;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const BlockNVFP4* s = src + blk;
  dst_qs[static_cast<size_t>(blk) * 32u + lane] = s->qs[lane];
  if (lane < 4) dst_scales[static_cast<size_t>(blk) * 4u + lane] = s->scales[lane];
}

// ---------------------------------------------------------------------------
// 5. Quantized KV Cache Packers (FP8 E4M3fn & IQ4_NL WLS) + Optional FWHT-128
// ---------------------------------------------------------------------------

// 1 warp = 128 channels (4 floats/lane) when block_size == 128 or FWHT-128 enabled.
__global__ void __launch_bounds__(128) kv_pack_fp8_128_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_codes,
    uint16_t* __restrict__ dst_scales,
    uint32_t rows,
    uint32_t dim,
    uint32_t block_size,
    bool apply_fwht128) {
  const uint32_t groups_per_row = dim >> 7;
  const uint32_t g_idx = blockIdx.x * 4u + (threadIdx.x >> 5);
  const uint32_t total_groups = rows * groups_per_row;
  if (g_idx >= total_groups) return;

  const uint32_t row = g_idx / groups_per_row;
  const uint32_t grp = g_idx - row * groups_per_row;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const float* sr = src + static_cast<size_t>(row) * dim + static_cast<size_t>(grp) * 128u;
  uint8_t* dc = dst_codes + static_cast<size_t>(row) * dim + static_cast<size_t>(grp) * 128u;
  const uint32_t scales_per_row = dim / block_size;
  uint16_t* ds = dst_scales + static_cast<size_t>(row) * scales_per_row;

  float v[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) v[k] = sr[lane * 4 + k];
  if (apply_fwht128) fwht128_ortho_warp(v);

  if (block_size == 128u) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = warp_max(amax);
    const uint16_t sbits = (amax > 0.0f) ? f32_to_fp16_bits_ru(amax * (1.0f / 448.0f)) : 0x3C00u;
    const float inv_s = 1.0f / fp16_bits_to_f32(sbits);
    uint8_t c[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) c[k] = f32_to_fp8_e4m3(v[k] * inv_s);
    const uint32_t packed = static_cast<uint32_t>(c[0]) | (static_cast<uint32_t>(c[1]) << 8) |
                            (static_cast<uint32_t>(c[2]) << 16) | (static_cast<uint32_t>(c[3]) << 24);
    reinterpret_cast<uint32_t*>(dc)[lane] = packed;
    if (lane == 0) ds[grp] = sbits;
  } else {
    // block_size == 32: 4 sub-blocks of 32 within 128 (8 lanes per sub-block).
    const int sb = lane >> 3;
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    const uint16_t sbits = (amax > 0.0f) ? f32_to_fp16_bits_ru(amax * (1.0f / 448.0f)) : 0x3C00u;
    const float inv_s = 1.0f / fp16_bits_to_f32(sbits);
    uint8_t c[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) c[k] = f32_to_fp8_e4m3(v[k] * inv_s);
    const uint32_t packed = static_cast<uint32_t>(c[0]) | (static_cast<uint32_t>(c[1]) << 8) |
                            (static_cast<uint32_t>(c[2]) << 16) | (static_cast<uint32_t>(c[3]) << 24);
    reinterpret_cast<uint32_t*>(dc)[lane] = packed;
    if ((lane & 7) == 0) ds[grp * 4u + sb] = sbits;
  }
}

__global__ void __launch_bounds__(128) kv_pack_fp8_32_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_codes,
    uint16_t* __restrict__ dst_scales,
    uint32_t total_blocks) {
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (blk >= total_blocks) return;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const float v = src[static_cast<size_t>(blk) * 32u + lane];
  const float amax = warp_max(fabsf(v));
  const uint16_t sbits = (amax > 0.0f) ? f32_to_fp16_bits_ru(amax * (1.0f / 448.0f)) : 0x3C00u;
  const float inv_s = 1.0f / fp16_bits_to_f32(sbits);
  dst_codes[static_cast<size_t>(blk) * 32u + lane] = f32_to_fp8_e4m3(v * inv_s);
  if (lane == 0) dst_scales[blk] = sbits;
}

// IQ4_NL KV packer with weighted-least-squares scale refinement (32 elems per block).
__global__ void __launch_bounds__(128) kv_pack_iq4_nl_32_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_codes,
    uint16_t* __restrict__ dst_scales,
    uint32_t total_blocks) {
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (blk >= total_blocks) return;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const float x = src[static_cast<size_t>(blk) * 32u + lane];

  // Signed vmax by magnitude (deterministic tie-break via lowest lane index).
  float ax = fabsf(x);
  float max_a = ax;
  float vmax = x;
  int max_lane = lane;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float oa = __shfl_xor_sync(0xFFFFFFFFu, max_a, o);
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, vmax, o);
    const int ol = __shfl_xor_sync(0xFFFFFFFFu, max_lane, o);
    if (oa > max_a || (oa == max_a && ol < max_lane)) {
      max_a = oa; vmax = ov; max_lane = ol;
    }
  }

  float d = vmax * (-1.0f / 127.0f);
  const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
  const int code = iq4nl_nearest_code(__fmul_rn(x, id));
  const float q = static_cast<float>(iq4nl_val(code));
  const float wq = __fmul_rn(__fmul_rn(x, x), q);
  const float sqx = warp_sum(__fmul_rn(wq, x));
  const float sq2 = warp_sum(__fmul_rn(wq, q));
  if (sq2 > 0.0f) d = sqx / sq2;

  const int hi_code = __shfl_down_sync(0xFFFFFFFFu, code, 16);
  if (lane < 16) {
    dst_codes[static_cast<size_t>(blk) * 16u + lane] =
        static_cast<uint8_t>((code & 15) | ((hi_code & 15) << 4));
  }
  if (lane == 0) dst_scales[blk] = f32_to_fp16_bits_rn(d);
}

// IQ4_NL KV packer with FWHT-128 rotation fused in registers (1 warp = 128 elems -> 4 blocks of 32).
__global__ void __launch_bounds__(128) kv_pack_iq4_nl_fwht128_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_codes,
    uint16_t* __restrict__ dst_scales,
    uint32_t rows,
    uint32_t dim) {
  const uint32_t groups_per_row = dim >> 7;
  const uint32_t g_idx = blockIdx.x * 4u + (threadIdx.x >> 5);
  const uint32_t total_groups = rows * groups_per_row;
  if (g_idx >= total_groups) return;

  const uint32_t row = g_idx / groups_per_row;
  const uint32_t grp = g_idx - row * groups_per_row;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);

  const float* sr = src + static_cast<size_t>(row) * dim + static_cast<size_t>(grp) * 128u;
  float v[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) v[k] = sr[lane * 4 + k];
  fwht128_ortho_warp(v);

  // Stage rotated 128 values per warp in tiny smem (4 warps x 128 floats = 2 KiB) to pack 4 blocks of 32 cleanly.
  __shared__ float s_rot[4][128];
  #pragma unroll
  for (int k = 0; k < 4; ++k) s_rot[warp][lane * 4 + k] = v[k];
  __syncwarp();

  const uint32_t blk_base = (row * (dim >> 5)) + grp * 4u;
  #pragma unroll
  for (int sb = 0; sb < 4; ++sb) {
    const float x = s_rot[warp][sb * 32 + lane];
    float max_a = fabsf(x), vmax = x;
    int max_lane = lane;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float oa = __shfl_xor_sync(0xFFFFFFFFu, max_a, o);
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, vmax, o);
      const int ol = __shfl_xor_sync(0xFFFFFFFFu, max_lane, o);
      if (oa > max_a || (oa == max_a && ol < max_lane)) {
        max_a = oa; vmax = ov; max_lane = ol;
      }
    }
    float d = vmax * (-1.0f / 127.0f);
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const int code = iq4nl_nearest_code(__fmul_rn(x, id));
    const float q = static_cast<float>(iq4nl_val(code));
    const float wq = __fmul_rn(__fmul_rn(x, x), q);
    const float sqx = warp_sum(__fmul_rn(wq, x));
    const float sq2 = warp_sum(__fmul_rn(wq, q));
    if (sq2 > 0.0f) d = sqx / sq2;
    const int hi_code = __shfl_down_sync(0xFFFFFFFFu, code, 16);
    const uint32_t blk = blk_base + static_cast<uint32_t>(sb);
    if (lane < 16) {
      dst_codes[static_cast<size_t>(blk) * 16u + lane] =
          static_cast<uint8_t>((code & 15) | ((hi_code & 15) << 4));
    }
    if (lane == 0) dst_scales[blk] = f32_to_fp16_bits_rn(d);
  }
}

} // namespace

// ---------------------------------------------------------------------------
// CPU FP32 Golden Reference Oracles
// ---------------------------------------------------------------------------

void quantize_f32_to_q8_1_ref(const float* x, BlockQ8_1* out, uint32_t rows, uint32_t cols) noexcept {
  const uint32_t nb = cols / 32u;
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t b = 0; b < nb; ++b) {
      const float* xb = x + (static_cast<size_t>(r) * nb + b) * 32u;
      BlockQ8_1& dst = out[static_cast<size_t>(r) * nb + b];
      float amax = 0.0f;
      for (int i = 0; i < 32; ++i) amax = (std::max)(amax, std::fabs(xb[i]));
      const float d = amax / 127.0f;
      const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      int sum_q = 0;
      for (int i = 0; i < 32; ++i) {
        int qi = static_cast<int>(std::nearbyint(xb[i] * id));
        qi = (std::max)(-127, (std::min)(127, qi));
        dst.qs[i] = static_cast<int8_t>(qi);
        sum_q += qi;
      }
      dst.d = f32_to_fp16_bits_rn(d);
      dst.s = f32_to_fp16_bits_rn(d * static_cast<float>(sum_q));
    }
  }
}

void fused_rmsnorm_q8_1_ref_f32(const float* x, const float* residual, const float* weight,
                                float* out_residual, float* out_norm, BlockQ8_1* out_q8_1,
                                uint32_t rows, uint32_t dim, float eps) noexcept {
  std::vector<float> tmp(dim);
  for (uint32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * dim;
    const float* rr = residual ? (residual + static_cast<size_t>(r) * dim) : nullptr;
    float* orr = out_residual ? (out_residual + static_cast<size_t>(r) * dim) : nullptr;
    float* onr = out_norm ? (out_norm + static_cast<size_t>(r) * dim) : nullptr;
    double ss = 0.0;
    for (uint32_t c = 0; c < dim; ++c) {
      const float v = xr[c] + (rr ? rr[c] : 0.0f);
      if (orr) orr[c] = v;
      tmp[c] = v;
      ss += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
    for (uint32_t c = 0; c < dim; ++c) {
      tmp[c] = tmp[c] * inv_rms * weight[c];
      if (onr) onr[c] = tmp[c];
    }
    quantize_f32_to_q8_1_ref(tmp.data(), out_q8_1 + static_cast<size_t>(r) * (dim / 32u), 1u, dim);
  }
}

void fused_swiglu_q8_1_ref_f32(const float* gate, const float* up, BlockQ8_1* out_q8_1,
                               uint32_t rows, uint32_t dim, float clamp_limit) noexcept {
  std::vector<float> tmp(dim);
  for (uint32_t r = 0; r < rows; ++r) {
    const float* gr = gate + static_cast<size_t>(r) * dim;
    const float* ur = up + static_cast<size_t>(r) * dim;
    for (uint32_t c = 0; c < dim; ++c) {
      float g = gr[c];
      float u = ur[c];
      if (clamp_limit > 0.0f) {
        g = (std::min)(g, clamp_limit);
        u = (std::max)(-clamp_limit, (std::min)(clamp_limit, u));
      }
      tmp[c] = (g / (1.0f + std::exp(-g))) * u;
    }
    quantize_f32_to_q8_1_ref(tmp.data(), out_q8_1 + static_cast<size_t>(r) * (dim / 32u), 1u, dim);
  }
}

void split_repack_q8_0_ref(const BlockQ8_0* src, int8_t* dst_q, uint16_t* dst_d,
                           uint32_t rows, uint32_t cols) noexcept {
  const size_t total = static_cast<size_t>(rows) * (cols / 32u);
  for (size_t i = 0; i < total; ++i) {
    dst_d[i] = src[i].d;
    std::memcpy(dst_q + i * 32u, src[i].qs, 32u);
  }
}

void split_repack_nvfp4_ref(const BlockNVFP4* src, uint8_t* dst_qs, uint8_t* dst_scales,
                            uint32_t rows, uint32_t cols) noexcept {
  const size_t total = static_cast<size_t>(rows) * (cols / 64u);
  for (size_t i = 0; i < total; ++i) {
    std::memcpy(dst_scales + i * 4u, src[i].scales, 4u);
    std::memcpy(dst_qs + i * 32u, src[i].qs, 32u);
  }
}

void kv_pack_fp8_e4m3_ref_f32(const float* src, uint8_t* dst_codes, uint16_t* dst_scales,
                              uint32_t rows, uint32_t dim, uint32_t block_size,
                              bool apply_fwht128) noexcept {
  std::vector<float> buf(dim);
  const uint32_t nb = dim / block_size;
  for (uint32_t r = 0; r < rows; ++r) {
    std::memcpy(buf.data(), src + static_cast<size_t>(r) * dim, dim * sizeof(float));
    if (apply_fwht128) {
      for (uint32_t g = 0; g < dim; g += 128u) fwht128_ortho_host(buf.data() + g);
    }
    uint8_t* dc = dst_codes + static_cast<size_t>(r) * dim;
    uint16_t* ds = dst_scales + static_cast<size_t>(r) * nb;
    for (uint32_t b = 0; b < nb; ++b) {
      const float* xb = buf.data() + b * block_size;
      float amax = 0.0f;
      for (uint32_t i = 0; i < block_size; ++i) amax = (std::max)(amax, std::fabs(xb[i]));
      const uint16_t sbits = (amax > 0.0f) ? f32_to_fp16_bits_ru(amax / 448.0f) : 0x3C00u;
      const float inv_s = 1.0f / fp16_bits_to_f32(sbits);
      ds[b] = sbits;
      for (uint32_t i = 0; i < block_size; ++i) {
        dc[b * block_size + i] = f32_to_fp8_e4m3(xb[i] * inv_s);
      }
    }
  }
}

void kv_pack_iq4_nl_ref_f32(const float* src, uint8_t* dst_codes, uint16_t* dst_scales,
                            uint32_t rows, uint32_t dim, bool apply_fwht128) noexcept {
  std::vector<float> buf(dim);
  const uint32_t nb = dim / 32u;
  for (uint32_t r = 0; r < rows; ++r) {
    std::memcpy(buf.data(), src + static_cast<size_t>(r) * dim, dim * sizeof(float));
    if (apply_fwht128) {
      for (uint32_t g = 0; g < dim; g += 128u) fwht128_ortho_host(buf.data() + g);
    }
    uint8_t* dc = dst_codes + static_cast<size_t>(r) * (dim / 2u);
    uint16_t* ds = dst_scales + static_cast<size_t>(r) * nb;
    for (uint32_t b = 0; b < nb; ++b) {
      const float* xb = buf.data() + b * 32u;
      float amax = 0.0f, vmax = 0.0f;
      for (int i = 0; i < 32; ++i) {
        if (std::fabs(xb[i]) > amax) { amax = std::fabs(xb[i]); vmax = xb[i]; }
      }
      float d = vmax / -127.0f;
      const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
      int codes[32];
      double sqx = 0.0, sq2 = 0.0;
      for (int i = 0; i < 32; ++i) {
        codes[i] = iq4nl_nearest_code(xb[i] * id);
        const double q = static_cast<double>(iq4nl_val(codes[i]));
        const double x = static_cast<double>(xb[i]);
        const double wq = x * x * q;
        sqx += wq * x;
        sq2 += wq * q;
      }
      if (sq2 > 0.0) d = static_cast<float>(sqx / sq2);
      ds[b] = f32_to_fp16_bits_rn(d);
      for (int i = 0; i < 16; ++i) {
        dc[b * 16u + i] = static_cast<uint8_t>((codes[i] & 15) | ((codes[i + 16] & 15) << 4));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA Launchers
// ---------------------------------------------------------------------------

int launch_quantize_f32_to_q8_1(const float* d_x, BlockQ8_1* d_out,
                                uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_x || !d_out || rows == 0 || cols == 0 || (cols % 32u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t total = rows * (cols / 32u);
  const uint32_t grid = (total + 3u) / 4u;
  quantize_f32_to_q8_1_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(d_x, d_out, total);
  return static_cast<int>(cudaGetLastError());
}

int launch_quantize_f16_to_q8_1(const uint16_t* d_x_f16, BlockQ8_1* d_out,
                                uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_x_f16 || !d_out || rows == 0 || cols == 0 || (cols % 32u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t total = rows * (cols / 32u);
  const uint32_t grid = (total + 3u) / 4u;
  quantize_f16_to_q8_1_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(d_x_f16, d_out, total);
  return static_cast<int>(cudaGetLastError());
}

int launch_fused_rmsnorm_q8_1_f32(const float* d_x, const float* d_residual, const float* d_weight,
                                  float* d_out_residual, float* d_out_norm, BlockQ8_1* d_out_q8_1,
                                  uint32_t rows, uint32_t dim, float eps, void* stream) noexcept {
  if (!d_x || !d_weight || !d_out_q8_1 || rows == 0 || dim == 0 || (dim % 32u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  // Small-T multi-CTA split mode on Ampere: fills SMs even at T=1..8.
  // Force single-CTA (bpr=1) whenever outputs alias inputs (in-place residual/norm) so Step 1 & Step 2 never race!
  const bool in_place_alias =
      (d_out_residual && (d_out_residual == d_x || d_out_residual == d_residual)) ||
      (d_out_norm && (d_out_norm == d_x || d_out_norm == d_residual));
  uint32_t bpr = 1u;
  if (!in_place_alias && rows <= 16u && dim >= 1024u) {
    bpr = (dim / 256u);
    if (bpr > 8u) bpr = 8u;
    if (bpr < 1u) bpr = 1u;
  }
  const dim3 grid(rows, bpr);
  fused_rmsnorm_q8_1_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_x, d_residual, d_weight, d_out_residual, d_out_norm, d_out_q8_1, dim, eps, bpr);
  return static_cast<int>(cudaGetLastError());
}

int launch_fused_swiglu_q8_1_f32(const float* d_gate, const float* d_up, BlockQ8_1* d_out_q8_1,
                                 uint32_t rows, uint32_t dim, float clamp_limit, void* stream) noexcept {
  if (!d_gate || !d_up || !d_out_q8_1 || rows == 0 || dim == 0 || (dim % 32u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t total = rows * (dim / 32u);
  const uint32_t grid = (total + 3u) / 4u;
  fused_swiglu_q8_1_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      d_gate, d_up, d_out_q8_1, total, clamp_limit);
  return static_cast<int>(cudaGetLastError());
}

int launch_split_repack_q8_0(const BlockQ8_0* d_src, int8_t* d_dst_q, uint16_t* d_dst_d,
                             uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_src || !d_dst_q || !d_dst_d || rows == 0 || cols == 0 || (cols % 32u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t total = rows * (cols / 32u);
  const uint32_t grid = (total + 3u) / 4u;
  split_repack_q8_0_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(d_src, d_dst_q, d_dst_d, total);
  return static_cast<int>(cudaGetLastError());
}

int launch_split_repack_nvfp4(const BlockNVFP4* d_src, uint8_t* d_dst_qs, uint8_t* d_dst_scales,
                              uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_src || !d_dst_qs || !d_dst_scales || rows == 0 || cols == 0 || (cols % 64u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t total = rows * (cols / 64u);
  const uint32_t grid = (total + 3u) / 4u;
  split_repack_nvfp4_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(d_src, d_dst_qs, d_dst_scales, total);
  return static_cast<int>(cudaGetLastError());
}

int launch_kv_pack_fp8_e4m3_f32(const float* d_src, uint8_t* d_dst_codes, uint16_t* d_dst_scales,
                                uint32_t rows, uint32_t dim, uint32_t block_size,
                                bool apply_fwht128, void* stream) noexcept {
  if (!d_src || !d_dst_codes || !d_dst_scales || rows == 0 || dim == 0 ||
      (block_size != 32u && block_size != 128u) || (dim % block_size) != 0 ||
      (apply_fwht128 && (dim % 128u) != 0) ||
      ((reinterpret_cast<uintptr_t>(d_dst_codes) & 3u) != 0u)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (block_size == 128u || apply_fwht128) {
    const uint32_t total = rows * (dim / 128u);
    const uint32_t grid = (total + 3u) / 4u;
    kv_pack_fp8_128_kernel<<<grid, 128, 0, s>>>(d_src, d_dst_codes, d_dst_scales, rows, dim, block_size, apply_fwht128);
  } else {
    const uint32_t total = rows * (dim / 32u);
    const uint32_t grid = (total + 3u) / 4u;
    kv_pack_fp8_32_kernel<<<grid, 128, 0, s>>>(d_src, d_dst_codes, d_dst_scales, total);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_kv_pack_iq4_nl_f32(const float* d_src, uint8_t* d_dst_codes, uint16_t* d_dst_scales,
                              uint32_t rows, uint32_t dim, bool apply_fwht128, void* stream) noexcept {
  if (!d_src || !d_dst_codes || !d_dst_scales || rows == 0 || dim == 0 || (dim % 32u) != 0 ||
      (apply_fwht128 && (dim % 128u) != 0)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (apply_fwht128) {
    const uint32_t total = rows * (dim / 128u);
    const uint32_t grid = (total + 3u) / 4u;
    kv_pack_iq4_nl_fwht128_kernel<<<grid, 128, 0, s>>>(d_src, d_dst_codes, d_dst_scales, rows, dim);
  } else {
    const uint32_t total = rows * (dim / 32u);
    const uint32_t grid = (total + 3u) / 4u;
    kv_pack_iq4_nl_32_kernel<<<grid, 128, 0, s>>>(d_src, d_dst_codes, d_dst_scales, total);
  }
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
