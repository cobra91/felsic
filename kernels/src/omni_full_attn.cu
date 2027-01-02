// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_full_attn.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

inline bool is_aligned_16(const void* p) noexcept {
  return (reinterpret_cast<std::uintptr_t>(p) & 15ULL) == 0ULL;
}

inline bool is_aligned_8(const void* p) noexcept {
  return (reinterpret_cast<std::uintptr_t>(p) & 7ULL) == 0ULL;
}

// Passed by value in cmem[0] (256 bytes) -> exact IEEE-754 FP64 inv_freq with ZERO device pow() / ZERO stack frame.
struct InvFreqTable32 {
  double inv_freq[32];
};

inline float host_sigmoid(float x) noexcept {
  return 1.0f / (1.0f + std::exp(-x));
}

__device__ __forceinline__ float dev_sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
  return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ void reduce_angle_sincos(double raw_angle, float& s, float& c) {
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
  const double reduced = raw_angle - kTwoPi * rint(raw_angle * kInvTwoPi);
  __sincosf(static_cast<float>(reduced), &s, &c);
}

__device__ __forceinline__ void fa_cp_async16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src) : "memory");
#else
  *reinterpret_cast<float4*>(smem_dst) = __ldg(reinterpret_cast<const float4*>(gmem_src));
#endif
}

__device__ __forceinline__ void fa_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void fa_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Shared 8-token double-buffered cp.async.cg GQA D=256 attention inner loop.
// All warps in the block cooperatively load 8 KV tokens once per tile (8x fewer global KV loads
// for 16Q/2KV GQA), interleave 4-way warp reductions for SHFL ILP, and rescale once per 8 tokens!
__device__ __forceinline__ void full_attn_d256_gqa_scan(
    float4 q0,
    float4 q1,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    uint32_t start,
    uint32_t end,
    size_t kv_tok_stride,
    size_t kv_head_off,
    uint32_t lane,
    float4 (&s_k)[2][8][64],
    float4 (&s_v)[2][8][64],
    float& m,
    float& l,
    float4& a0,
    float4& a1) {
  auto load_kv_tile = [&](int stage, uint32_t tile_start, uint32_t tile_len) {
    const uint32_t total_f4 = tile_len * 64u;
    for (uint32_t idx = threadIdx.x; idx < total_f4; idx += blockDim.x) {
      const uint32_t dt = idx >> 6;
      const uint32_t f4 = idx & 63u;
      const size_t g_off = static_cast<size_t>(tile_start + dt) * kv_tok_stride + kv_head_off + f4 * 4u;
      fa_cp_async16(&s_k[stage][dt][f4], k_cache + g_off);
      fa_cp_async16(&s_v[stage][dt][f4], v_cache + g_off);
    }
    fa_cp_async_commit();
  };

  const uint32_t n_tiles = (end > start) ? ((end - start - 1u) / 8u + 1u) : 0u;
  if (n_tiles == 0u) return;

  {
    const uint32_t len0 = (end - start >= 8u) ? 8u : (end - start);
    load_kv_tile(0, start, len0);
  }

  for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
    const int cur = static_cast<int>(tile & 1u);
    const int nxt = cur ^ 1;
    const uint32_t t_cur = start + tile * 8u;
    const uint32_t cur_len = (end - t_cur >= 8u) ? 8u : (end - t_cur);

    if (tile + 1u < n_tiles) {
      const uint32_t t_nxt = t_cur + 8u;
      const uint32_t nxt_len = (end - t_nxt >= 8u) ? 8u : (end - t_nxt);
      load_kv_tile(nxt, t_nxt, nxt_len);
      fa_cp_async_wait<1>();
    } else {
      fa_cp_async_wait<0>();
    }
    __syncthreads();

    if (cur_len == 8u) {
      float sc[8];
      #pragma unroll
      for (int g = 0; g < 2; ++g) {
        const int b = g * 4;
        float d0 = dot4(q0, s_k[cur][b + 0][lane]) + dot4(q1, s_k[cur][b + 0][32u + lane]);
        float d1 = dot4(q0, s_k[cur][b + 1][lane]) + dot4(q1, s_k[cur][b + 1][32u + lane]);
        float d2 = dot4(q0, s_k[cur][b + 2][lane]) + dot4(q1, s_k[cur][b + 2][32u + lane]);
        float d3 = dot4(q0, s_k[cur][b + 3][lane]) + dot4(q1, s_k[cur][b + 3][32u + lane]);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          d0 += __shfl_xor_sync(0xffffffffu, d0, offset);
          d1 += __shfl_xor_sync(0xffffffffu, d1, offset);
          d2 += __shfl_xor_sync(0xffffffffu, d2, offset);
          d3 += __shfl_xor_sync(0xffffffffu, d3, offset);
        }
        sc[b + 0] = d0;
        sc[b + 1] = d1;
        sc[b + 2] = d2;
        sc[b + 3] = d3;
      }

      const float m03 = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
      const float m47 = fmaxf(fmaxf(sc[4], sc[5]), fmaxf(sc[6], sc[7]));
      const float m_new = fmaxf(m, fmaxf(m03, m47));
      const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
      float p_sum = 0.0f;
      float pv[8];
      #pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        pv[dt] = __expf(sc[dt] - m_new);
        p_sum += pv[dt];
      }
      l = fmaf(l, alpha, p_sum);
      m = m_new;

      a0.x *= alpha; a0.y *= alpha; a0.z *= alpha; a0.w *= alpha;
      a1.x *= alpha; a1.y *= alpha; a1.z *= alpha; a1.w *= alpha;

      #pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        const float4 v0 = s_v[cur][dt][lane];
        const float4 v1 = s_v[cur][dt][32u + lane];
        const float w = pv[dt];
        a0.x = fmaf(w, v0.x, a0.x); a0.y = fmaf(w, v0.y, a0.y);
        a0.z = fmaf(w, v0.z, a0.z); a0.w = fmaf(w, v0.w, a0.w);
        a1.x = fmaf(w, v1.x, a1.x); a1.y = fmaf(w, v1.y, a1.y);
        a1.z = fmaf(w, v1.z, a1.z); a1.w = fmaf(w, v1.w, a1.w);
      }
    } else {
      for (uint32_t dt = 0u; dt < cur_len; ++dt) {
        const float sc = warp_allreduce_sum(
            dot4(q0, s_k[cur][dt][lane]) + dot4(q1, s_k[cur][dt][32u + lane]));
        const float m_new = fmaxf(m, sc);
        const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
        const float p = __expf(sc - m_new);
        l = fmaf(l, alpha, p);
        m = m_new;
        const float4 v0 = s_v[cur][dt][lane];
        const float4 v1 = s_v[cur][dt][32u + lane];
        a0.x = fmaf(a0.x, alpha, p * v0.x); a0.y = fmaf(a0.y, alpha, p * v0.y);
        a0.z = fmaf(a0.z, alpha, p * v0.z); a0.w = fmaf(a0.w, alpha, p * v0.w);
        a1.x = fmaf(a1.x, alpha, p * v1.x); a1.y = fmaf(a1.y, alpha, p * v1.y);
        a1.z = fmaf(a1.z, alpha, p * v1.z); a1.w = fmaf(a1.w, alpha, p * v1.w);
      }
    }
    __syncthreads();
  }
}

// Interleaved MRoPE axis selector matching Qwen3_5MoeTextRotaryEmbedding::recomposition_frequencies:
//   Default axis = 0 (T)
//   If (pair % 3 == 1) && (pair < section_h * 3) -> axis = 1 (H)
//   If (pair % 3 == 2) && (pair < section_w * 3) -> axis = 2 (W)
// For section = [11, 11, 10] and half_rot = 32:
//   H = {1,4,7,10,13,16,19,22,25,28,31} (11)
//   W = {2,5,8,11,14,17,20,23,26,29}    (10)
//   T = {0,3,6,9,12,15,18,21,24,27,30}  (11)
__host__ __device__ __forceinline__ int mrope_interleaved_axis(uint32_t pair_idx,
                                                               uint32_t section_h,
                                                               uint32_t section_w) {
  const uint32_t mod3 = pair_idx % 3u;
  if (mod3 == 1u && (pair_idx / 3u) < section_h) return 1;
  if (mod3 == 2u && (pair_idx / 3u) < section_w) return 2;
  return 0;
}

// ============================================================================
// CUDA Kernel 1: Fused Per-Head RMSNorm + Partial Interleaved MRoPE [11,11,10]
//
// Specialized zero-smem, zero-stack 4-warp/block fast path for MiniCPM-o 5.5
// (head_dim=256, rotary_dim=64): 128 threads/block -> 100% occupancy on sm_86.
// ============================================================================
__global__ void __launch_bounds__(128) qknorm_mrope_d256_r64_warp_kernel(
    const float* q_in,
    const float* k_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    float* q_out,
    float* k_out,
    uint32_t seq_len,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t section_h,
    uint32_t section_w,
    InvFreqTable32 freq_tab,
    float rms_norm_eps,
    float norm_weight_offset) {
  const uint32_t total_heads = num_q_heads + num_kv_heads;
  const uint64_t total_items = static_cast<uint64_t>(seq_len) * total_heads;
  const uint64_t item = static_cast<uint64_t>(blockIdx.x) * 4ULL + (threadIdx.x >> 5);
  if (item >= total_items) return;

  const uint32_t t = static_cast<uint32_t>(item / total_heads);
  const uint32_t h_global = static_cast<uint32_t>(item % total_heads);
  const uint32_t lane = threadIdx.x & 31u;

  const bool is_q = (h_global < num_q_heads);
  const uint32_t h = is_q ? h_global : (h_global - num_q_heads);
  const uint32_t h_stride = is_q ? num_q_heads : num_kv_heads;
  const size_t base = (static_cast<size_t>(t) * h_stride + h) * 256ULL;

  const float* x_in = (is_q ? q_in : k_in) + base;
  float* x_out = (is_q ? q_out : k_out) + base;
  const float* __restrict__ w = is_q ? q_norm_w : k_norm_w;

  float v0 = x_in[lane + 0u];
  float v1 = x_in[lane + 32u];
  float v2 = x_in[lane + 64u];
  float v3 = x_in[lane + 96u];
  float v4 = x_in[lane + 128u];
  float v5 = x_in[lane + 160u];
  float v6 = x_in[lane + 192u];
  float v7 = x_in[lane + 224u];

  float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
             fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
  ss = warp_allreduce_sum(ss);
  const float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + rms_norm_eps);

  v0 = (v0 * inv_rms) * (norm_weight_offset + __ldg(w + lane + 0u));
  v1 = (v1 * inv_rms) * (norm_weight_offset + __ldg(w + lane + 32u));
  v2 = (v2 * inv_rms) * (norm_weight_offset + __ldg(w + lane + 64u));
  v3 = (v3 * inv_rms) * (norm_weight_offset + __ldg(w + lane + 96u));
  v4 = (v4 * inv_rms) * (norm_weight_offset + __ldg(w + lane + 128u));
  v5 = (v5 * inv_rms) * (norm_weight_offset + __ldg(w + lane + 160u));
  v6 = (v6 * inv_rms) * (norm_weight_offset + __ldg(w + lane + 192u));
  v7 = (v7 * inv_rms) * (norm_weight_offset + __ldg(w + lane + 224u));

  const int axis = mrope_interleaved_axis(lane, section_h, section_w);
  int32_t pos = __ldg(pos_t + t);
  if (axis == 1 && pos_h != nullptr) pos = __ldg(pos_h + t);
  else if (axis == 2 && pos_w != nullptr) pos = __ldg(pos_w + t);

  float s = 0.0f, c = 1.0f;
  reduce_angle_sincos(static_cast<double>(pos) * freq_tab.inv_freq[lane], s, c);

  x_out[lane + 0u]   = fmaf(v0, c, -v1 * s);
  x_out[lane + 32u]  = fmaf(v1, c, v0 * s);
  x_out[lane + 64u]  = v2;
  x_out[lane + 96u]  = v3;
  x_out[lane + 128u] = v4;
  x_out[lane + 160u] = v5;
  x_out[lane + 192u] = v6;
  x_out[lane + 224u] = v7;
}

__global__ void qknorm_mrope_generic_warp_kernel(const float* q_in,
                                                 const float* k_in,
                                                 const float* __restrict__ q_norm_w,
                                                 const float* __restrict__ k_norm_w,
                                                 const int32_t* __restrict__ pos_t,
                                                 const int32_t* __restrict__ pos_h,
                                                 const int32_t* __restrict__ pos_w,
                                                 float* q_out,
                                                 float* k_out,
                                                 uint32_t num_q_heads,
                                                 uint32_t num_kv_heads,
                                                 uint32_t head_dim,
                                                 uint32_t rotary_dim,
                                                 uint32_t section_h,
                                                 uint32_t section_w,
                                                 double neg_2_log_theta_over_r,
                                                 float rms_norm_eps,
                                                 float norm_weight_offset) {
  const uint32_t t = blockIdx.x;
  const uint32_t h_global = blockIdx.y;
  const uint32_t lane = threadIdx.x;

  const bool is_q = (h_global < num_q_heads);
  const uint32_t h = is_q ? h_global : (h_global - num_q_heads);
  const uint32_t h_stride = is_q ? num_q_heads : num_kv_heads;
  const size_t base = (static_cast<size_t>(t) * h_stride + h) * head_dim;

  const float* x_in = (is_q ? q_in : k_in) + base;
  float* x_out = (is_q ? q_out : k_out) + base;
  const float* __restrict__ w = is_q ? q_norm_w : k_norm_w;

  float ss = 0.0f;
  for (uint32_t d = lane; d < head_dim; d += 32u) {
    const float v = x_in[d];
    ss = fmaf(v, v, ss);
  }
  const float inv_rms = rsqrtf(warp_allreduce_sum(ss) / static_cast<float>(head_dim) + rms_norm_eps);

  const uint32_t half_rot = rotary_dim / 2u;
  for (uint32_t j = lane; j < half_rot; j += 32u) {
    const float x0 = (x_in[j] * inv_rms) * (norm_weight_offset + w[j]);
    const float x1 = (x_in[j + half_rot] * inv_rms) * (norm_weight_offset + w[j + half_rot]);
    const int axis = mrope_interleaved_axis(j, section_h, section_w);
    int32_t pos = pos_t[t];
    if (axis == 1 && pos_h != nullptr) pos = pos_h[t];
    else if (axis == 2 && pos_w != nullptr) pos = pos_w[t];
    const double inv_freq = exp(static_cast<double>(j) * neg_2_log_theta_over_r);
    float s = 0.0f, c = 1.0f;
    reduce_angle_sincos(static_cast<double>(pos) * inv_freq, s, c);
    x_out[j] = fmaf(x0, c, -x1 * s);
    x_out[j + half_rot] = fmaf(x1, c, x0 * s);
  }
  for (uint32_t d = rotary_dim + lane; d < head_dim; d += 32u) {
    x_out[d] = (x_in[d] * inv_rms) * (norm_weight_offset + w[d]);
  }
}

// ============================================================================
// CUDA Kernel 2: Cooperative cp.async.cg GQA Decode (head_dim = 256)
//
// Grid:  (num_kv_heads)
// Block: group_ratio * 32 threads (8 warps = 256 threads for 16Q/2KV)
// Shared memory: 32 KiB (double-buffered 8-token K/V tiles, up to 3 blocks/SM on sm_86).
// ============================================================================
__global__ void full_attn_decode_d256_gqa_float4_kernel(const float* __restrict__ q,
                                                        const float* __restrict__ k_cache,
                                                        const float* __restrict__ v_cache,
                                                        const float* __restrict__ gate,
                                                        float* __restrict__ out,
                                                        uint32_t kv_len,
                                                        uint32_t num_kv_heads,
                                                        uint32_t group_ratio) {
  __shared__ float4 s_k[2][8][64];
  __shared__ float4 s_v[2][8][64];

  const uint32_t kvh = blockIdx.x;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  if (warp >= group_ratio) return;

  const uint32_t qh = kvh * group_ratio + warp;
  constexpr float kScale = 0.0625f; // 1.0 / sqrt(256.0)

  const float* __restrict__ q_ptr = q + static_cast<size_t>(qh) * 256ULL;
  float4 q0 = __ldg(reinterpret_cast<const float4*>(q_ptr + lane * 4u));
  float4 q1 = __ldg(reinterpret_cast<const float4*>(q_ptr + 128u + lane * 4u));
  q0.x *= kScale; q0.y *= kScale; q0.z *= kScale; q0.w *= kScale;
  q1.x *= kScale; q1.y *= kScale; q1.z *= kScale; q1.w *= kScale;

  float m = -FLT_MAX;
  float l = 0.0f;
  float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  const size_t kv_tok_stride = static_cast<size_t>(num_kv_heads) * 256ULL;
  const size_t kv_head_off = static_cast<size_t>(kvh) * 256ULL;

  full_attn_d256_gqa_scan(
      q0, q1, k_cache, v_cache, 0u, kv_len, kv_tok_stride, kv_head_off, lane, s_k, s_v, m, l, a0, a1);

  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  a0.x *= inv_l; a0.y *= inv_l; a0.z *= inv_l; a0.w *= inv_l;
  a1.x *= inv_l; a1.y *= inv_l; a1.z *= inv_l; a1.w *= inv_l;

  if (gate != nullptr) {
    const float* __restrict__ g_ptr = gate + static_cast<size_t>(qh) * 256ULL;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_ptr + lane * 4u));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_ptr + 128u + lane * 4u));
    a0.x *= dev_sigmoid(g0.x); a0.y *= dev_sigmoid(g0.y);
    a0.z *= dev_sigmoid(g0.z); a0.w *= dev_sigmoid(g0.w);
    a1.x *= dev_sigmoid(g1.x); a1.y *= dev_sigmoid(g1.y);
    a1.z *= dev_sigmoid(g1.z); a1.w *= dev_sigmoid(g1.w);
  }

  float* __restrict__ o_ptr = out + static_cast<size_t>(qh) * 256ULL;
  *reinterpret_cast<float4*>(o_ptr + lane * 4u) = a0;
  *reinterpret_cast<float4*>(o_ptr + 128u + lane * 4u) = a1;
}

// ============================================================================
// CUDA Kernel 3: Cooperative cp.async.cg GQA Split-KV FlashDecoding
//
// Stage 1: Grid (num_kv_heads, eff_splits), Block (group_ratio * 32) = 8 warps!
//          Shared memory: 32 KiB (double-buffered 8-token K/V tiles), 8x fewer global KV loads!
// Stage 2: Grid (ceil(num_q_heads/4)), Block 128 (4 warps/block), 0 bytes smem.
//          Log-sum-exp reduction across splits + fused float4 sigmoid(gate).
// Scratch layout per (qh, split): [m, l, acc[0..255]] = 258 floats (1032 bytes).
// Both offset +0 and offset +2 are 8-byte aligned (when d_scratch is 8B-aligned) for float2 I/O.
// ============================================================================
__global__ void full_attn_splitkv_stage1_d256_gqa_kernel(const float* __restrict__ q,
                                                         const float* __restrict__ k_cache,
                                                         const float* __restrict__ v_cache,
                                                         float* __restrict__ scratch,
                                                         uint32_t kv_len,
                                                         uint32_t num_kv_heads,
                                                         uint32_t group_ratio,
                                                         uint32_t num_splits) {
  __shared__ float4 s_k[2][8][64];
  __shared__ float4 s_v[2][8][64];

  const uint32_t kvh = blockIdx.x;
  const uint32_t sp = blockIdx.y;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  if (warp >= group_ratio) return;

  const uint32_t qh = kvh * group_ratio + warp;
  constexpr float kScale = 0.0625f;

  const uint32_t chunk = (kv_len - 1u) / num_splits + 1u;
  const uint64_t start64 = static_cast<uint64_t>(sp) * chunk;
  const uint64_t kv64 = static_cast<uint64_t>(kv_len);
  const uint32_t start = (start64 < kv64) ? static_cast<uint32_t>(start64) : kv_len;
  const uint64_t end64 = start64 + chunk;
  const uint32_t end = (end64 < kv64) ? static_cast<uint32_t>(end64) : kv_len;

  float* __restrict__ sp_out =
      scratch + (static_cast<size_t>(qh) * num_splits + sp) * 258ULL;

  if (start >= end) {
    if (lane == 0u) {
      sp_out[0] = -FLT_MAX;
      sp_out[1] = 0.0f;
    }
    return;
  }

  const float* __restrict__ q_ptr = q + static_cast<size_t>(qh) * 256ULL;
  float4 q0 = __ldg(reinterpret_cast<const float4*>(q_ptr + lane * 4u));
  float4 q1 = __ldg(reinterpret_cast<const float4*>(q_ptr + 128u + lane * 4u));
  q0.x *= kScale; q0.y *= kScale; q0.z *= kScale; q0.w *= kScale;
  q1.x *= kScale; q1.y *= kScale; q1.z *= kScale; q1.w *= kScale;

  float m = -FLT_MAX;
  float l = 0.0f;
  float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  const size_t kv_tok_stride = static_cast<size_t>(num_kv_heads) * 256ULL;
  const size_t kv_head_off = static_cast<size_t>(kvh) * 256ULL;

  full_attn_d256_gqa_scan(
      q0, q1, k_cache, v_cache, start, end, kv_tok_stride, kv_head_off, lane, s_k, s_v, m, l, a0, a1);

  if (lane == 0u) {
    sp_out[0] = m;
    sp_out[1] = l;
  }
  // 258 * 4 = 1032 bytes -> offset +2 is always 8-byte aligned (safe for float2 stores).
  float* __restrict__ acc_out = sp_out + 2;
  *reinterpret_cast<float2*>(acc_out + lane * 4u) = make_float2(a0.x, a0.y);
  *reinterpret_cast<float2*>(acc_out + lane * 4u + 2u) = make_float2(a0.z, a0.w);
  *reinterpret_cast<float2*>(acc_out + 128u + lane * 4u) = make_float2(a1.x, a1.y);
  *reinterpret_cast<float2*>(acc_out + 128u + lane * 4u + 2u) = make_float2(a1.z, a1.w);
}

__global__ void __launch_bounds__(128) full_attn_splitkv_stage2_d256_kernel(
    const float* __restrict__ scratch,
    const float* __restrict__ gate,
    float* __restrict__ out,
    uint32_t num_q_heads,
    uint32_t num_splits) {
  const uint32_t qh = blockIdx.x * 4u + (threadIdx.x >> 5);
  if (qh >= num_q_heads) return;
  const uint32_t lane = threadIdx.x & 31u;

  float m_tot = -FLT_MAX;
  float l_tot = 0.0f;
  float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  #pragma unroll 4
  for (uint32_t sp = 0; sp < num_splits; ++sp) {
    const float* __restrict__ sp_in =
        scratch + (static_cast<size_t>(qh) * num_splits + sp) * 258ULL;
    const float m_sp = __ldg(sp_in + 0);
    const float l_sp = __ldg(sp_in + 1);
    if (l_sp <= 0.0f) continue;

    const float m_new = fmaxf(m_tot, m_sp);
    const float scale_old = (l_tot > 0.0f) ? __expf(m_tot - m_new) : 0.0f;
    const float scale_sp = __expf(m_sp - m_new);
    l_tot = fmaf(l_tot, scale_old, l_sp * scale_sp);
    m_tot = m_new;

    const float* __restrict__ acc_in = sp_in + 2;
    const float2 s0a = __ldg(reinterpret_cast<const float2*>(acc_in + lane * 4u));
    const float2 s0b = __ldg(reinterpret_cast<const float2*>(acc_in + lane * 4u + 2u));
    const float2 s1a = __ldg(reinterpret_cast<const float2*>(acc_in + 128u + lane * 4u));
    const float2 s1b = __ldg(reinterpret_cast<const float2*>(acc_in + 128u + lane * 4u + 2u));
    a0.x = fmaf(a0.x, scale_old, scale_sp * s0a.x);
    a0.y = fmaf(a0.y, scale_old, scale_sp * s0a.y);
    a0.z = fmaf(a0.z, scale_old, scale_sp * s0b.x);
    a0.w = fmaf(a0.w, scale_old, scale_sp * s0b.y);
    a1.x = fmaf(a1.x, scale_old, scale_sp * s1a.x);
    a1.y = fmaf(a1.y, scale_old, scale_sp * s1a.y);
    a1.z = fmaf(a1.z, scale_old, scale_sp * s1b.x);
    a1.w = fmaf(a1.w, scale_old, scale_sp * s1b.y);
  }

  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  a0.x *= inv_l; a0.y *= inv_l; a0.z *= inv_l; a0.w *= inv_l;
  a1.x *= inv_l; a1.y *= inv_l; a1.z *= inv_l; a1.w *= inv_l;

  if (gate != nullptr) {
    const float* __restrict__ g_ptr = gate + static_cast<size_t>(qh) * 256ULL;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_ptr + lane * 4u));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_ptr + 128u + lane * 4u));
    a0.x *= dev_sigmoid(g0.x); a0.y *= dev_sigmoid(g0.y);
    a0.z *= dev_sigmoid(g0.z); a0.w *= dev_sigmoid(g0.w);
    a1.x *= dev_sigmoid(g1.x); a1.y *= dev_sigmoid(g1.y);
    a1.z *= dev_sigmoid(g1.z); a1.w *= dev_sigmoid(g1.w);
  }

  float* __restrict__ o_ptr = out + static_cast<size_t>(qh) * 256ULL;
  *reinterpret_cast<float4*>(o_ptr + lane * 4u) = a0;
  *reinterpret_cast<float4*>(o_ptr + 128u + lane * 4u) = a1;
}

// ============================================================================
// CUDA Kernel 4: Cooperative cp.async.cg GQA Causal Prefill (head_dim = 256)
// Grid: (seq_len, num_kv_heads), Block: group_ratio * 32 (8 warps sharing 32 KiB cp.async KV)
// ============================================================================
__global__ void full_attn_prefill_d256_gqa_float4_kernel(const float* __restrict__ q,
                                                         const float* __restrict__ k_cache,
                                                         const float* __restrict__ v_cache,
                                                         const float* __restrict__ gate,
                                                         float* __restrict__ out,
                                                         uint32_t past_len,
                                                         uint32_t num_q_heads,
                                                         uint32_t num_kv_heads,
                                                         uint32_t group_ratio) {
  __shared__ float4 s_k[2][8][64];
  __shared__ float4 s_v[2][8][64];

  const uint32_t t = blockIdx.x;
  const uint32_t kvh = blockIdx.y;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  if (warp >= group_ratio) return;

  const uint32_t qh = kvh * group_ratio + warp;
  const uint32_t kv_end = past_len + t + 1u;
  constexpr float kScale = 0.0625f;

  const size_t q_off = (static_cast<size_t>(t) * num_q_heads + qh) * 256ULL;
  const float* __restrict__ q_ptr = q + q_off;
  float4 q0 = __ldg(reinterpret_cast<const float4*>(q_ptr + lane * 4u));
  float4 q1 = __ldg(reinterpret_cast<const float4*>(q_ptr + 128u + lane * 4u));
  q0.x *= kScale; q0.y *= kScale; q0.z *= kScale; q0.w *= kScale;
  q1.x *= kScale; q1.y *= kScale; q1.z *= kScale; q1.w *= kScale;

  float m = -FLT_MAX;
  float l = 0.0f;
  float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  const size_t kv_tok_stride = static_cast<size_t>(num_kv_heads) * 256ULL;
  const size_t kv_head_off = static_cast<size_t>(kvh) * 256ULL;

  full_attn_d256_gqa_scan(
      q0, q1, k_cache, v_cache, 0u, kv_end, kv_tok_stride, kv_head_off, lane, s_k, s_v, m, l, a0, a1);

  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  a0.x *= inv_l; a0.y *= inv_l; a0.z *= inv_l; a0.w *= inv_l;
  a1.x *= inv_l; a1.y *= inv_l; a1.z *= inv_l; a1.w *= inv_l;

  if (gate != nullptr) {
    const float* __restrict__ g_ptr = gate + q_off;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_ptr + lane * 4u));
    const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_ptr + 128u + lane * 4u));
    a0.x *= dev_sigmoid(g0.x); a0.y *= dev_sigmoid(g0.y);
    a0.z *= dev_sigmoid(g0.z); a0.w *= dev_sigmoid(g0.w);
    a1.x *= dev_sigmoid(g1.x); a1.y *= dev_sigmoid(g1.y);
    a1.z *= dev_sigmoid(g1.z); a1.w *= dev_sigmoid(g1.w);
  }

  float* __restrict__ o_ptr = out + q_off;
  *reinterpret_cast<float4*>(o_ptr + lane * 4u) = a0;
  *reinterpret_cast<float4*>(o_ptr + 128u + lane * 4u) = a1;
}

// Generic fallback for non-256 head_dim (or group_ratio > 32)
__global__ void full_attn_generic_warp_kernel(const float* __restrict__ q,
                                              const float* __restrict__ k_cache,
                                              const float* __restrict__ v_cache,
                                              const float* __restrict__ gate,
                                              float* __restrict__ out,
                                              uint32_t past_len,
                                              uint32_t num_q_heads,
                                              uint32_t num_kv_heads,
                                              uint32_t head_dim) {
  const uint32_t t = blockIdx.x;
  const uint32_t qh = blockIdx.y;
  const uint32_t lane = threadIdx.x;
  const uint32_t kvh = qh / (num_q_heads / num_kv_heads);
  const uint32_t kv_end = past_len + t + 1u;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  const size_t q_off = (static_cast<size_t>(t) * num_q_heads + qh) * head_dim;
  const float* __restrict__ q_ptr = q + q_off;
  float* __restrict__ o_ptr = out + q_off;
  const float* __restrict__ g_ptr = gate ? (gate + q_off) : nullptr;
  const size_t kv_tok_stride = static_cast<size_t>(num_kv_heads) * head_dim;
  const size_t kv_head_off = static_cast<size_t>(kvh) * head_dim;

  float m = -FLT_MAX;
  float l = 0.0f;
  for (uint32_t pos = 0; pos < kv_end; ++pos) {
    const float* __restrict__ kp = k_cache + static_cast<size_t>(pos) * kv_tok_stride + kv_head_off;
    float dot = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
      dot = fmaf(q_ptr[d], kp[d], dot);
    }
    const float score = warp_allreduce_sum(dot) * scale;
    const float m_new = fmaxf(m, score);
    l = l * ((l > 0.0f) ? __expf(m - m_new) : 0.0f) + __expf(score - m_new);
    m = m_new;
  }

  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  for (uint32_t d = lane; d < head_dim; d += 32u) {
    o_ptr[d] = 0.0f;
  }
  for (uint32_t pos = 0; pos < kv_end; ++pos) {
    const size_t base = static_cast<size_t>(pos) * kv_tok_stride + kv_head_off;
    const float* __restrict__ kp = k_cache + base;
    const float* __restrict__ vp = v_cache + base;
    float dot = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
      dot = fmaf(q_ptr[d], kp[d], dot);
    }
    const float p = __expf(warp_allreduce_sum(dot) * scale - m) * inv_l;
    for (uint32_t d = lane; d < head_dim; d += 32u) {
      o_ptr[d] = fmaf(p, vp[d], o_ptr[d]);
    }
  }
  if (g_ptr != nullptr) {
    for (uint32_t d = lane; d < head_dim; d += 32u) {
      o_ptr[d] *= dev_sigmoid(g_ptr[d]);
    }
  }
}

} // namespace

// ============================================================================
// CPU FP32 Golden References
// ============================================================================

void full_attn_qknorm_mrope_ref_f32(const float* q_in,
                                    const float* k_in,
                                    const float* q_norm_w,
                                    const float* k_norm_w,
                                    const int32_t* pos_t,
                                    const int32_t* pos_h,
                                    const int32_t* pos_w,
                                    float* q_out,
                                    float* k_out,
                                    uint32_t seq_len,
                                    uint32_t num_q_heads,
                                    uint32_t num_kv_heads,
                                    const MRoPEConfig& cfg) noexcept {
  if (!q_in || !k_in || !q_norm_w || !k_norm_w || !pos_t || !q_out || !k_out) return;
  const uint32_t D = cfg.head_dim;
  const uint32_t R = cfg.rotary_dim;
  const uint32_t half_rot = R / 2u;
  if (seq_len == 0 || num_q_heads == 0 || num_kv_heads == 0 ||
      D == 0 || R > D || (R % 2u) != 0 ||
      !std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 0.0f ||
      !std::isfinite(cfg.rms_norm_eps) || cfg.rms_norm_eps < 0.0f ||
      !std::isfinite(cfg.norm_weight_offset)) return;

  std::vector<double> inv_freq(half_rot);
  for (uint32_t j = 0; j < half_rot; ++j) {
    inv_freq[j] = std::pow(static_cast<double>(cfg.rope_theta),
                           -2.0 * static_cast<double>(j) / static_cast<double>(R));
  }

  auto apply_one = [&](const float* in_ptr, const float* norm_w, float* out_ptr,
                       uint32_t heads, uint32_t t) {
    std::vector<float> tmp(D);
    for (uint32_t h = 0; h < heads; ++h) {
      const float* x = in_ptr + (static_cast<size_t>(t) * heads + h) * D;
      float* y = out_ptr + (static_cast<size_t>(t) * heads + h) * D;
      double ss = 0.0;
      for (uint32_t d = 0; d < D; ++d) {
        ss += static_cast<double>(x[d]) * static_cast<double>(x[d]);
      }
      const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / D) + cfg.rms_norm_eps);
      for (uint32_t d = 0; d < D; ++d) {
        tmp[d] = (x[d] * inv_rms) * (cfg.norm_weight_offset + norm_w[d]);
      }
      for (uint32_t j = 0; j < half_rot; ++j) {
        const int axis = mrope_interleaved_axis(j, cfg.section_h, cfg.section_w);
        int32_t pos = pos_t[t];
        if (axis == 1 && pos_h != nullptr) pos = pos_h[t];
        else if (axis == 2 && pos_w != nullptr) pos = pos_w[t];
        const double angle = static_cast<double>(pos) * inv_freq[j];
        const float c = static_cast<float>(std::cos(angle));
        const float s = static_cast<float>(std::sin(angle));
        const float x0 = tmp[j];
        const float x1 = tmp[j + half_rot];
        y[j] = x0 * c - x1 * s;
        y[j + half_rot] = x1 * c + x0 * s;
      }
      for (uint32_t d = R; d < D; ++d) {
        y[d] = tmp[d];
      }
    }
  };

  for (uint32_t t = 0; t < seq_len; ++t) {
    apply_one(q_in, q_norm_w, q_out, num_q_heads, t);
    apply_one(k_in, k_norm_w, k_out, num_kv_heads, t);
  }
}

void full_attn_decode_gqa_ref_f32(const float* q,
                                  const float* k_cache,
                                  const float* v_cache,
                                  const float* gate,
                                  float* out,
                                  uint32_t kv_len,
                                  uint32_t num_q_heads,
                                  uint32_t num_kv_heads,
                                  uint32_t head_dim) noexcept {
  if (!q || !k_cache || !v_cache || !out || kv_len == 0 ||
      num_q_heads == 0 || num_kv_heads == 0 || (num_q_heads % num_kv_heads) != 0 || head_dim == 0) {
    return;
  }
  const uint32_t group_ratio = num_q_heads / num_kv_heads;
  const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
  std::vector<double> scores(kv_len);

  for (uint32_t qh = 0; qh < num_q_heads; ++qh) {
    const uint32_t kvh = qh / group_ratio;
    const float* q_ptr = q + static_cast<size_t>(qh) * head_dim;
    float* o_ptr = out + static_cast<size_t>(qh) * head_dim;
    const float* g_ptr = gate ? (gate + static_cast<size_t>(qh) * head_dim) : nullptr;

    double max_s = -1e300;
    for (uint32_t pos = 0; pos < kv_len; ++pos) {
      const float* kp = k_cache + (static_cast<size_t>(pos) * num_kv_heads + kvh) * head_dim;
      double dot = 0.0;
      for (uint32_t d = 0; d < head_dim; ++d) {
        dot += static_cast<double>(q_ptr[d]) * static_cast<double>(kp[d]);
      }
      const double sc = dot * scale;
      scores[pos] = sc;
      if (sc > max_s) max_s = sc;
    }

    double sum_e = 0.0;
    for (uint32_t pos = 0; pos < kv_len; ++pos) {
      scores[pos] = std::exp(scores[pos] - max_s);
      sum_e += scores[pos];
    }
    const double inv_sum = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;

    std::vector<double> acc(head_dim, 0.0);
    for (uint32_t pos = 0; pos < kv_len; ++pos) {
      const double w = scores[pos] * inv_sum;
      const float* vp = v_cache + (static_cast<size_t>(pos) * num_kv_heads + kvh) * head_dim;
      for (uint32_t d = 0; d < head_dim; ++d) {
        acc[d] += w * static_cast<double>(vp[d]);
      }
    }
    for (uint32_t d = 0; d < head_dim; ++d) {
      float val = static_cast<float>(acc[d]);
      if (g_ptr != nullptr) val *= host_sigmoid(g_ptr[d]);
      o_ptr[d] = val;
    }
  }
}

void full_attn_prefill_gqa_ref_f32(const float* q,
                                   const float* k_cache,
                                   const float* v_cache,
                                   const float* gate,
                                   float* out,
                                   uint32_t seq_len,
                                   uint32_t past_len,
                                   uint32_t num_q_heads,
                                   uint32_t num_kv_heads,
                                   uint32_t head_dim) noexcept {
  if (!q || !k_cache || !v_cache || !out || seq_len == 0 ||
      num_q_heads == 0 || num_kv_heads == 0 || (num_q_heads % num_kv_heads) != 0 || head_dim == 0) {
    return;
  }
  for (uint32_t t = 0; t < seq_len; ++t) {
    const size_t q_off = static_cast<size_t>(t) * num_q_heads * head_dim;
    full_attn_decode_gqa_ref_f32(
        q + q_off,
        k_cache,
        v_cache,
        gate ? (gate + q_off) : nullptr,
        out + q_off,
        past_len + t + 1u,
        num_q_heads,
        num_kv_heads,
        head_dim);
  }
}

// ============================================================================
// CUDA Launchers
// ============================================================================

int launch_full_attn_qknorm_mrope_f32(const float* d_q_in,
                                      const float* d_k_in,
                                      const float* d_q_norm_w,
                                      const float* d_k_norm_w,
                                      const int32_t* d_pos_t,
                                      const int32_t* d_pos_h,
                                      const int32_t* d_pos_w,
                                      float* d_q_out,
                                      float* d_k_out,
                                      uint32_t seq_len,
                                      uint32_t num_q_heads,
                                      uint32_t num_kv_heads,
                                      const MRoPEConfig& cfg,
                                      void* stream) noexcept {
  if (!d_q_in || !d_k_in || !d_q_norm_w || !d_k_norm_w || !d_pos_t || !d_q_out || !d_k_out) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t total_heads = static_cast<uint64_t>(num_q_heads) + num_kv_heads;
  if (seq_len == 0 || num_q_heads == 0 || num_kv_heads == 0 || total_heads > 65535ULL ||
      cfg.head_dim == 0 || cfg.rotary_dim > cfg.head_dim || (cfg.rotary_dim % 2u) != 0 ||
      !std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 0.0f ||
      !std::isfinite(cfg.rms_norm_eps) || cfg.rms_norm_eps < 0.0f ||
      !std::isfinite(cfg.norm_weight_offset)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const uint64_t total_items = static_cast<uint64_t>(seq_len) * total_heads;
  const uint64_t grid_blocks = (total_items + 3ULL) / 4ULL;
  if (cfg.head_dim == 256u && cfg.rotary_dim == 64u && grid_blocks <= 2147483647ULL) {
    InvFreqTable32 tab{};
    for (uint32_t j = 0; j < 32u; ++j) {
      tab.inv_freq[j] = std::pow(static_cast<double>(cfg.rope_theta),
                                 -2.0 * static_cast<double>(j) / 64.0);
    }
    qknorm_mrope_d256_r64_warp_kernel<<<static_cast<uint32_t>(grid_blocks), 128u, 0, s>>>(
        d_q_in, d_k_in, d_q_norm_w, d_k_norm_w, d_pos_t, d_pos_h, d_pos_w,
        d_q_out, d_k_out, seq_len, num_q_heads, num_kv_heads,
        cfg.section_h, cfg.section_w, tab, cfg.rms_norm_eps, cfg.norm_weight_offset);
  } else {
    const dim3 grid(seq_len, static_cast<uint32_t>(total_heads));
    const dim3 block(32u);
    const double neg_2_log_theta_over_r =
        (cfg.rotary_dim > 0u)
            ? (-2.0 * std::log(static_cast<double>(cfg.rope_theta)) / static_cast<double>(cfg.rotary_dim))
            : 0.0;
    qknorm_mrope_generic_warp_kernel<<<grid, block, 0, s>>>(
        d_q_in, d_k_in, d_q_norm_w, d_k_norm_w, d_pos_t, d_pos_h, d_pos_w,
        d_q_out, d_k_out, num_q_heads, num_kv_heads, cfg.head_dim, cfg.rotary_dim,
        cfg.section_h, cfg.section_w, neg_2_log_theta_over_r, cfg.rms_norm_eps, cfg.norm_weight_offset);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_full_attn_decode_gqa_f32(const float* d_q,
                                    const float* d_k_cache,
                                    const float* d_v_cache,
                                    const float* d_gate,
                                    float* d_out,
                                    uint32_t kv_len,
                                    uint32_t num_q_heads,
                                    uint32_t num_kv_heads,
                                    uint32_t head_dim,
                                    void* stream) noexcept {
  if (!d_q || !d_k_cache || !d_v_cache || !d_out || kv_len == 0 ||
      num_q_heads == 0 || num_kv_heads == 0 || (num_q_heads % num_kv_heads) != 0 || head_dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t group_ratio = num_q_heads / num_kv_heads;
  const bool aligned = is_aligned_16(d_q) && is_aligned_16(d_k_cache) &&
                       is_aligned_16(d_v_cache) && is_aligned_16(d_out) &&
                       (!d_gate || is_aligned_16(d_gate));
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (head_dim == 256u && group_ratio <= 16u && aligned) {
    full_attn_decode_d256_gqa_float4_kernel<<<num_kv_heads, group_ratio * 32u, 0, s>>>(
        d_q, d_k_cache, d_v_cache, d_gate, d_out, kv_len, num_kv_heads, group_ratio);
  } else {
    if (num_q_heads > 65535u) return static_cast<int>(cudaErrorInvalidValue);
    full_attn_generic_warp_kernel<<<dim3(1u, num_q_heads), 32u, 0, s>>>(
        d_q, d_k_cache, d_v_cache, d_gate, d_out, kv_len - 1u, num_q_heads, num_kv_heads, head_dim);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_full_attn_decode_gqa_splitkv_f32(const float* d_q,
                                            const float* d_k_cache,
                                            const float* d_v_cache,
                                            const float* d_gate,
                                            float* d_scratch,
                                            float* d_out,
                                            uint32_t kv_len,
                                            uint32_t num_q_heads,
                                            uint32_t num_kv_heads,
                                            uint32_t head_dim,
                                            uint32_t num_splits,
                                            void* stream) noexcept {
  if (!d_q || !d_k_cache || !d_v_cache || !d_out || kv_len == 0 ||
      num_q_heads == 0 || num_kv_heads == 0 || (num_q_heads % num_kv_heads) != 0 || head_dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t group_ratio = num_q_heads / num_kv_heads;
  const uint32_t eff_splits =
      (num_splits == 0u) ? 1u : (std::min)((std::min)(num_splits, kv_len), 65535u);
  const bool aligned = is_aligned_16(d_q) && is_aligned_16(d_k_cache) &&
                       is_aligned_16(d_v_cache) && is_aligned_16(d_out) &&
                       (!d_gate || is_aligned_16(d_gate)) && is_aligned_8(d_scratch);
  if (eff_splits <= 1u || head_dim != 256u || group_ratio > 16u || !d_scratch || !aligned) {
    return launch_full_attn_decode_gqa_f32(
        d_q, d_k_cache, d_v_cache, d_gate, d_out, kv_len, num_q_heads, num_kv_heads, head_dim, stream);
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  full_attn_splitkv_stage1_d256_gqa_kernel<<<dim3(num_kv_heads, eff_splits), group_ratio * 32u, 0, s>>>(
      d_q, d_k_cache, d_v_cache, d_scratch, kv_len, num_kv_heads, group_ratio, eff_splits);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return static_cast<int>(err);

  const uint32_t s2_blocks = (num_q_heads - 1u) / 4u + 1u;
  full_attn_splitkv_stage2_d256_kernel<<<s2_blocks, 128u, 0, s>>>(
      d_scratch, d_gate, d_out, num_q_heads, eff_splits);
  return static_cast<int>(cudaGetLastError());
}

int launch_full_attn_prefill_gqa_f32(const float* d_q,
                                     const float* d_k_cache,
                                     const float* d_v_cache,
                                     const float* d_gate,
                                     float* d_out,
                                     uint32_t seq_len,
                                     uint32_t past_len,
                                     uint32_t num_q_heads,
                                     uint32_t num_kv_heads,
                                     uint32_t head_dim,
                                     void* stream) noexcept {
  if (!d_q || !d_k_cache || !d_v_cache || !d_out || seq_len == 0 ||
      num_q_heads == 0 || num_kv_heads == 0 || (num_q_heads % num_kv_heads) != 0 || head_dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t group_ratio = num_q_heads / num_kv_heads;
  const bool aligned = is_aligned_16(d_q) && is_aligned_16(d_k_cache) &&
                       is_aligned_16(d_v_cache) && is_aligned_16(d_out) &&
                       (!d_gate || is_aligned_16(d_gate));
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (head_dim == 256u && group_ratio <= 16u && aligned) {
    if (num_kv_heads > 65535u) return static_cast<int>(cudaErrorInvalidValue);
    full_attn_prefill_d256_gqa_float4_kernel<<<dim3(seq_len, num_kv_heads), group_ratio * 32u, 0, s>>>(
        d_q, d_k_cache, d_v_cache, d_gate, d_out, past_len, num_q_heads, num_kv_heads, group_ratio);
  } else {
    if (num_q_heads > 65535u) return static_cast<int>(cudaErrorInvalidValue);
    full_attn_generic_warp_kernel<<<dim3(seq_len, num_q_heads), 32u, 0, s>>>(
        d_q, d_k_cache, d_v_cache, d_gate, d_out, past_len, num_q_heads, num_kv_heads, head_dim);
  }
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
