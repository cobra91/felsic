// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/mla_hyper.hpp"
#include "internal/sm86_primitives.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

using namespace sm86;

// ---------------------------------------------------------------------------
// 1. Absorbed MLA Split-KV Decode (Stage 1 + Stage 2)
//    Supports d_latent=512 + d_rope=64, learned attention sinks, sparse positions[]!
//    1 block = (head h, split s), 128 threads (4 warps) cooperate across d_latent + d_rope.
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128) mla_decode_splitkv_stage1_kernel(
    const float* __restrict__ q_nope,
    const float* __restrict__ q_rope,
    const float* __restrict__ kv_cache,
    const float* __restrict__ sinks,
    const int32_t* __restrict__ positions,
    float* __restrict__ partial_out,
    float* __restrict__ partial_ml,
    uint32_t num_heads,
    uint32_t n_active,
    uint32_t kv_capacity,
    uint32_t d_latent,
    uint32_t d_rope,
    float scale,
    uint32_t num_splits) {
  const uint32_t h = blockIdx.x;
  const uint32_t sp = blockIdx.y;
  if (h >= num_heads || sp >= num_splits) return;

  const uint32_t tid = threadIdx.x;
  const int lane = static_cast<int>(tid & 31u);
  const int warp = static_cast<int>(tid >> 5);
  const uint32_t kv_stride = d_latent + d_rope;

  const uint32_t chunk = (n_active + num_splits - 1u) / num_splits;
  const uint32_t j_begin = sp * chunk;
  const uint32_t j_end = (j_begin + chunk < n_active) ? (j_begin + chunk) : n_active;

  // Stage q_nope (up to 512) and q_rope (up to 64) into SMEM once per CTA.
  extern __shared__ float s_mem[];
  float* s_qn = s_mem;                          // [d_latent]
  float* s_qr = s_qn + d_latent;                // [d_rope]
  float* s_o = s_qr + d_rope;                   // [d_latent]
  float* s_red = s_o + d_latent;                // [8]

  const float* qn_g = q_nope + static_cast<size_t>(h) * d_latent;
  const float* qr_g = q_rope + static_cast<size_t>(h) * d_rope;
  for (uint32_t d = tid; d < d_latent; d += 128u) {
    s_qn[d] = qn_g[d];
    s_o[d] = 0.0f;
  }
  for (uint32_t d = tid; d < d_rope; d += 128u) s_qr[d] = qr_g[d];
  __syncthreads();

  float m_val = (sp == 0u && sinks) ? sinks[h] : -FLT_MAX;
  float l_val = (sp == 0u && sinks) ? 1.0f : 0.0f;

  for (uint32_t j = j_begin; j < j_end; ++j) {
    const int32_t raw_pos = positions ? positions[j] : static_cast<int32_t>(j);
    if (raw_pos < 0 || static_cast<uint32_t>(raw_pos) >= kv_capacity) continue;
    const uint32_t pos = static_cast<uint32_t>(raw_pos);
    const float* kv_row = kv_cache + static_cast<size_t>(pos) * kv_stride;

    float local_dot = 0.0f;
    for (uint32_t d = tid; d < d_latent; d += 128u) {
      local_dot = fmaf(s_qn[d], kv_row[d], local_dot);
    }
    for (uint32_t d = tid; d < d_rope; d += 128u) {
      local_dot = fmaf(s_qr[d], kv_row[d_latent + d], local_dot);
    }
    local_dot = warp_sum(local_dot);
    if (lane == 0) s_red[warp] = local_dot;
    __syncthreads();
    if (warp == 0) {
      float sum = (lane < 4) ? s_red[lane] : 0.0f;
      sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
      sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
      // Broadcast via s_red[4] (distinct from s_red[0..3]) -> zero WAR race across j iterations!
      if (lane == 0) s_red[4] = sum * scale;
    }
    __syncthreads();

    const float sc = s_red[4];
    const float new_m = fmaxf(m_val, sc);
    const float alpha = (m_val > -1e30f) ? __expf(m_val - new_m) : 0.0f;
    const float p = __expf(sc - new_m);

    for (uint32_t d = tid; d < d_latent; d += 128u) {
      s_o[d] = fmaf(p, kv_row[d], s_o[d] * alpha);
    }
    l_val = l_val * alpha + p;
    m_val = new_m;
  }

  const size_t out_idx = (static_cast<size_t>(h) * num_splits + sp) * d_latent;
  for (uint32_t d = tid; d < d_latent; d += 128u) {
    partial_out[out_idx + d] = s_o[d];
  }
  if (tid == 0u) {
    const size_t ml_idx = (static_cast<size_t>(h) * num_splits + sp) * 2u;
    partial_ml[ml_idx + 0u] = m_val;
    partial_ml[ml_idx + 1u] = l_val;
  }
}

__global__ void __launch_bounds__(128) mla_decode_splitkv_stage2_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_ml,
    float* __restrict__ out,
    uint32_t num_heads,
    uint32_t d_latent,
    uint32_t num_splits) {
  const uint32_t h = blockIdx.x;
  if (h >= num_heads) return;
  const uint32_t tid = threadIdx.x;

  float g_max = -FLT_MAX;
  for (uint32_t sp = 0u; sp < num_splits; ++sp) {
    g_max = fmaxf(g_max, partial_ml[(static_cast<size_t>(h) * num_splits + sp) * 2u]);
  }
  float g_sum = 0.0f;
  for (uint32_t sp = 0u; sp < num_splits; ++sp) {
    const size_t ml_idx = (static_cast<size_t>(h) * num_splits + sp) * 2u;
    const float m = partial_ml[ml_idx + 0u];
    const float l = partial_ml[ml_idx + 1u];
    if (l > 0.0f && m > -1e30f) g_sum += l * __expf(m - g_max);
  }
  const float inv_l = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

  float* oh = out + static_cast<size_t>(h) * d_latent;
  for (uint32_t d = tid; d < d_latent; d += 128u) {
    float acc = 0.0f;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
      const size_t ml_idx = (static_cast<size_t>(h) * num_splits + sp) * 2u;
      const float m = partial_ml[ml_idx + 0u];
      const float l = partial_ml[ml_idx + 1u];
      if (l > 0.0f && m > -1e30f) {
        const float w = __expf(m - g_max);
        acc = fmaf(w, partial_out[(static_cast<size_t>(h) * num_splits + sp) * d_latent + d], acc);
      }
    }
    oh[d] = acc * inv_l;
  }
}

// ---------------------------------------------------------------------------
// 2. Ampere sm_80+ Tensor-Core Lightning / DSA Sparse Indexer (D = 128, mma.m16n8k16.f16)
//    score[t, j] = sum_{h=0..H_idx-1} head_weights[t, h] * ReLU(dot(Q[t, h, :], K[j, :]))
//    1 CTA = 1 query token t x 32 keys j0..j0+31 (4 warps x 8 keys each, iterating over H_idx in 16-head tiles!)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128) sparse_indexer_tc_f16_d128_kernel(
    const uint16_t* __restrict__ q_f16,
    const uint16_t* __restrict__ k_f16,
    const float* __restrict__ head_weights,
    float* __restrict__ out_scores,
    uint32_t seq_len,
    uint32_t kv_len,
    uint32_t num_idx_heads) {
#if __CUDA_ARCH__ >= 800
  const uint32_t t_idx = blockIdx.x;
  const uint32_t j0 = blockIdx.y * 32u;
  if (t_idx >= seq_len || j0 >= kv_len) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;   // 0..3 -> 8 keys each (j0 + warp*8 .. j0 + warp*8 + 7)
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;     // 0..7
  const uint32_t tl = lane & 3u;    // 0..3

  constexpr uint32_t kStride = 136u;  // 128 + 8 halfs padding (conflict-free + 16B aligned)
  __shared__ alignas(16) uint16_t s_K[32][kStride];
  __shared__ alignas(16) uint16_t s_Q[16][kStride];
  __shared__ float s_W[16];

  // Stage 32 K rows [32 x 128] once via 16B cp.async.cg.
  for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
    const uint32_t r = idx >> 4;
    const uint32_t c8 = idx & 15u;
    const uint32_t gj = j0 + r;
    const bool ok = gj < kv_len;
    cp_async16z(&s_K[r][c8 * 8u], k_f16 + static_cast<size_t>(ok ? gj : 0u) * 128u + c8 * 8u, ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  // Accumulate weighted ReLU across 16-head tiles for our warp's 8 keys!
  // In mma.m16n8k16 (A = Q[16 heads x 128], B = K[8 keys x 128]^T):
  //   d[0]: (head g,   key 2*tl),     d[1]: (head g,   key 2*tl+1)
  //   d[2]: (head g+8, key 2*tl),     d[3]: (head g+8, key 2*tl+1)
  float key_sum0 = 0.0f;  // key (warp*8 + 2*tl) partial across heads (g, g+8)
  float key_sum1 = 0.0f;  // key (warp*8 + 2*tl + 1)

  for (uint32_t h0 = 0u; h0 < num_idx_heads; h0 += 16u) {
    for (uint32_t idx = tid; idx < 16u * 16u; idx += 128u) {
      const uint32_t r = idx >> 4;
      const uint32_t c8 = idx & 15u;
      const uint32_t gh = h0 + r;
      const bool ok = gh < num_idx_heads;
      cp_async16z(&s_Q[r][c8 * 8u],
                  q_f16 + (static_cast<size_t>(t_idx) * num_idx_heads + (ok ? gh : 0u)) * 128u + c8 * 8u,
                  ok);
    }
    if (tid < 16u) {
      const uint32_t gh = h0 + tid;
      s_W[tid] = (gh < num_idx_heads) ? head_weights[static_cast<size_t>(t_idx) * num_idx_heads + gh] : 0.0f;
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float dot_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t k_row_base = warp * 8u;
    #pragma unroll
    for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
      uint32_t a[4];
      a[0] = *reinterpret_cast<const uint32_t*>(&s_Q[g][kk + tl * 2u]);
      a[1] = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8u][kk + tl * 2u]);
      a[2] = *reinterpret_cast<const uint32_t*>(&s_Q[g][kk + 8u + tl * 2u]);
      a[3] = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8u][kk + 8u + tl * 2u]);

      uint32_t b[2];
      b[0] = *reinterpret_cast<const uint32_t*>(&s_K[k_row_base + g][kk + tl * 2u]);
      b[1] = *reinterpret_cast<const uint32_t*>(&s_K[k_row_base + g][kk + 8u + tl * 2u]);
      mma_f16_m16n8k16(dot_acc, a, b, dot_acc);
    }

    const float w0 = s_W[g];
    const float w1 = s_W[g + 8u];
    key_sum0 = fmaf(w0, fmaxf(dot_acc[0], 0.0f), fmaf(w1, fmaxf(dot_acc[2], 0.0f), key_sum0));
    key_sum1 = fmaf(w0, fmaxf(dot_acc[1], 0.0f), fmaf(w1, fmaxf(dot_acc[3], 0.0f), key_sum1));
    __syncthreads();
  }

  // Sum across the 8 g-groups (xor 4, 8, 16 -> lanes with same tl hold same pair of keys!).
  #pragma unroll
  for (int o = 16; o >= 4; o >>= 1) {
    key_sum0 += __shfl_xor_sync(0xFFFFFFFFu, key_sum0, o);
    key_sum1 += __shfl_xor_sync(0xFFFFFFFFu, key_sum1, o);
  }

  if (g == 0u) {
    const uint32_t k0 = j0 + warp * 8u + 2u * tl;
    const uint32_t k1 = k0 + 1u;
    if (k0 < kv_len) out_scores[static_cast<size_t>(t_idx) * kv_len + k0] = key_sum0;
    if (k1 < kv_len) out_scores[static_cast<size_t>(t_idx) * kv_len + k1] = key_sum1;
  }
#else
  (void)q_f16; (void)k_f16; (void)head_weights; (void)out_scores; (void)seq_len; (void)kv_len; (void)num_idx_heads;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// 3. 4-Stream Hyper-Connections (mHC / iHC) & Inkling Depth-Mix -> Q8_1
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) hc4_pre_mix_f32_vec4_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ h_pre,
    float* __restrict__ out_x,
    uint32_t num_tokens,
    uint32_t dim) {
  const uint32_t tok = blockIdx.x;
  const uint32_t d4 = blockIdx.y * 256u + threadIdx.x;
  const uint32_t dim4 = dim >> 2;
  if (tok >= num_tokens || d4 >= dim4) return;

  const float4 hp = *reinterpret_cast<const float4*>(h_pre + static_cast<size_t>(tok) * 4u);
  const float4* st = reinterpret_cast<const float4*>(streams + static_cast<size_t>(tok) * 4u * dim);
  const float4 v0 = st[0u * dim4 + d4];
  const float4 v1 = st[1u * dim4 + d4];
  const float4 v2 = st[2u * dim4 + d4];
  const float4 v3 = st[3u * dim4 + d4];
  float4 out;
  out.x = fmaf(hp.x, v0.x, fmaf(hp.y, v1.x, fmaf(hp.z, v2.x, hp.w * v3.x)));
  out.y = fmaf(hp.x, v0.y, fmaf(hp.y, v1.y, fmaf(hp.z, v2.y, hp.w * v3.y)));
  out.z = fmaf(hp.x, v0.z, fmaf(hp.y, v1.z, fmaf(hp.z, v2.z, hp.w * v3.z)));
  out.w = fmaf(hp.x, v0.w, fmaf(hp.y, v1.w, fmaf(hp.z, v2.w, hp.w * v3.w)));
  reinterpret_cast<float4*>(out_x + static_cast<size_t>(tok) * dim)[d4] = out;
}

__global__ void __launch_bounds__(256) hc4_pre_mix_f32_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ h_pre,
    float* __restrict__ out_x,
    uint32_t num_tokens,
    uint32_t dim) {
  const uint32_t tok = blockIdx.x;
  const uint32_t d = blockIdx.y * 256u + threadIdx.x;
  if (tok >= num_tokens || d >= dim) return;

  const float* hp = h_pre + static_cast<size_t>(tok) * 4u;
  const float* st = streams + static_cast<size_t>(tok) * 4u * dim;
  const float acc = hp[0] * st[0u * dim + d] + hp[1] * st[1u * dim + d] +
                    hp[2] * st[2u * dim + d] + hp[3] * st[3u * dim + d];
  out_x[static_cast<size_t>(tok) * dim + d] = acc;
}

__global__ void __launch_bounds__(256) hc4_post_residual_f32_vec4_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ branch,
    const float* __restrict__ h_res,
    const float* __restrict__ h_post,
    float* __restrict__ out_streams,
    uint32_t num_tokens,
    uint32_t dim) {
  const uint32_t tok = blockIdx.x;
  const uint32_t d4 = blockIdx.y * 256u + threadIdx.x;
  const uint32_t dim4 = dim >> 2;
  if (tok >= num_tokens || d4 >= dim4) return;

  const float4* st = reinterpret_cast<const float4*>(streams + static_cast<size_t>(tok) * 4u * dim);
  const float4 s0 = st[0u * dim4 + d4];
  const float4 s1 = st[1u * dim4 + d4];
  const float4 s2 = st[2u * dim4 + d4];
  const float4 s3 = st[3u * dim4 + d4];
  const float4 br = reinterpret_cast<const float4*>(branch + static_cast<size_t>(tok) * dim)[d4];
  const float* hr = h_res + static_cast<size_t>(tok) * 16u;
  const float* hp = h_post + static_cast<size_t>(tok) * 4u;
  float4* dst = reinterpret_cast<float4*>(out_streams + static_cast<size_t>(tok) * 4u * dim);

  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float r0 = hr[s * 4 + 0], r1 = hr[s * 4 + 1], r2 = hr[s * 4 + 2], r3 = hr[s * 4 + 3];
    const float ps = hp[s];
    float4 o;
    o.x = fmaf(r0, s0.x, fmaf(r1, s1.x, fmaf(r2, s2.x, fmaf(r3, s3.x, ps * br.x))));
    o.y = fmaf(r0, s0.y, fmaf(r1, s1.y, fmaf(r2, s2.y, fmaf(r3, s3.y, ps * br.y))));
    o.z = fmaf(r0, s0.z, fmaf(r1, s1.z, fmaf(r2, s2.z, fmaf(r3, s3.z, ps * br.z))));
    o.w = fmaf(r0, s0.w, fmaf(r1, s1.w, fmaf(r2, s2.w, fmaf(r3, s3.w, ps * br.w))));
    dst[static_cast<size_t>(s) * dim4 + d4] = o;
  }
}

__global__ void __launch_bounds__(256) hc4_post_residual_f32_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ branch,
    const float* __restrict__ h_res,
    const float* __restrict__ h_post,
    float* __restrict__ out_streams,
    uint32_t num_tokens,
    uint32_t dim) {
  const uint32_t tok = blockIdx.x;
  const uint32_t d = blockIdx.y * 256u + threadIdx.x;
  if (tok >= num_tokens || d >= dim) return;

  const float* st = streams + static_cast<size_t>(tok) * 4u * dim;
  const float s0 = st[0u * dim + d];
  const float s1 = st[1u * dim + d];
  const float s2 = st[2u * dim + d];
  const float s3 = st[3u * dim + d];
  const float br = branch[static_cast<size_t>(tok) * dim + d];
  const float* hr = h_res + static_cast<size_t>(tok) * 16u;
  const float* hp = h_post + static_cast<size_t>(tok) * 4u;
  float* dst = out_streams + static_cast<size_t>(tok) * 4u * dim;

  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float* hrr = hr + s * 4;
    dst[static_cast<size_t>(s) * dim + d] =
        hrr[0] * s0 + hrr[1] * s1 + hrr[2] * s2 + hrr[3] * s3 + hp[s] * br;
  }
}

__global__ void __launch_bounds__(128) depth_mix_q8_1_f32_kernel(
    const float* const* __restrict__ layer_ptrs,
    const float* __restrict__ mix_logits,
    float* __restrict__ out_f32,
    BlockQ8_1* __restrict__ out_q8_1,
    uint32_t num_tokens,
    uint32_t n_depth,
    uint32_t dim) {
  const uint32_t nb = dim >> 5;
  const uint32_t blk = blockIdx.x * 4u + (threadIdx.x >> 5);
  const uint32_t total = num_tokens * nb;
  if (blk >= total) return;

  const uint32_t tok = blk / nb;
  const uint32_t b_in_row = blk - tok * nb;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t d = b_in_row * 32u + static_cast<uint32_t>(lane);

  // Softmax over mix_logits[tok, 0..n_depth-1] in SMEM (zero local stack array, n_depth <= 16).
  const uint32_t warp = threadIdx.x >> 5;
  __shared__ float s_w[4][16];
  const float* lg = mix_logits + static_cast<size_t>(tok) * n_depth;
  if (lane == 0) {
    float mx = -FLT_MAX;
    for (uint32_t l = 0u; l < n_depth; ++l) mx = fmaxf(mx, lg[l]);
    float sum = 0.0f;
    for (uint32_t l = 0u; l < n_depth; ++l) {
      const float e = __expf(lg[l] - mx);
      s_w[warp][l] = e;
      sum += e;
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    for (uint32_t l = 0u; l < n_depth; ++l) s_w[warp][l] *= inv;
  }
  __syncwarp();

  float val = 0.0f;
  for (uint32_t l = 0u; l < n_depth; ++l) {
    val = fmaf(s_w[warp][l], layer_ptrs[l][static_cast<size_t>(tok) * dim + d], val);
  }
  if (out_f32) out_f32[static_cast<size_t>(tok) * dim + d] = val;

  // Emit BlockQ8_1 directly from registers!
  const float amax = warp_max(fabsf(val));
  const float sc = amax * (1.0f / 127.0f);
  const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int qi = max(-127, min(127, __float2int_rn(val * id)));
  int sq = qi;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);
  BlockQ8_1* dst = out_q8_1 + blk;
  dst->qs[lane] = static_cast<int8_t>(qi);
  if (lane == 0) {
    dst->d = f32_to_fp16_bits_rn(sc);
    dst->s = f32_to_fp16_bits_rn(sc * i2f_exact(sq));
  }
}

} // namespace

// ---------------------------------------------------------------------------
// CPU FP32 Golden Reference Oracles
// ---------------------------------------------------------------------------

void mla_decode_ref_f32(const float* q_nope, const float* q_rope, const float* kv_cache,
                        const float* sinks, const int32_t* positions, float* out,
                        uint32_t num_heads, uint32_t n_active, uint32_t kv_capacity,
                        uint32_t d_latent, uint32_t d_rope, float scale) noexcept {
  const uint32_t kv_stride = d_latent + d_rope;
  std::vector<float> scores(n_active, -FLT_MAX);
  std::vector<uint8_t> valid(n_active, 0u);
  for (uint32_t h = 0; h < num_heads; ++h) {
    const float* qn = q_nope + static_cast<size_t>(h) * d_latent;
    const float* qr = q_rope + static_cast<size_t>(h) * d_rope;
    float* oh = out + static_cast<size_t>(h) * d_latent;

    float max_s = sinks ? sinks[h] : -FLT_MAX;
    for (uint32_t j = 0; j < n_active; ++j) {
      const int32_t raw_pos = positions ? positions[j] : static_cast<int32_t>(j);
      if (raw_pos < 0 || static_cast<uint32_t>(raw_pos) >= kv_capacity) {
        valid[j] = 0u;
        scores[j] = -FLT_MAX;
        continue;
      }
      valid[j] = 1u;
      const uint32_t pos = static_cast<uint32_t>(raw_pos);
      const float* kv = kv_cache + static_cast<size_t>(pos) * kv_stride;
      double dot = 0.0;
      for (uint32_t d = 0; d < d_latent; ++d) dot += static_cast<double>(qn[d]) * static_cast<double>(kv[d]);
      for (uint32_t d = 0; d < d_rope; ++d) dot += static_cast<double>(qr[d]) * static_cast<double>(kv[d_latent + d]);
      scores[j] = static_cast<float>(dot) * scale;
      max_s = (std::max)(max_s, scores[j]);
    }
    double sum = (sinks && max_s > -1e30f) ? std::exp(static_cast<double>(sinks[h] - max_s)) : 0.0;
    for (uint32_t j = 0; j < n_active; ++j) {
      if (!valid[j] || max_s <= -1e30f) { scores[j] = 0.0f; continue; }
      scores[j] = std::exp(scores[j] - max_s);
      sum += static_cast<double>(scores[j]);
    }
    const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    for (uint32_t d = 0; d < d_latent; ++d) {
      double acc = 0.0;
      for (uint32_t j = 0; j < n_active; ++j) {
        if (!valid[j]) continue;
        const uint32_t pos = positions ? static_cast<uint32_t>(positions[j]) : j;
        acc += static_cast<double>(scores[j]) * static_cast<double>(kv_cache[static_cast<size_t>(pos) * kv_stride + d]);
      }
      oh[d] = static_cast<float>(acc) * inv;
    }
  }
}

void sparse_indexer_f16_ref(const uint16_t* q_f16, const uint16_t* k_f16, const float* head_weights,
                            float* out_scores, uint32_t seq_len, uint32_t kv_len,
                            uint32_t num_idx_heads, uint32_t head_dim) noexcept {
  for (uint32_t t = 0; t < seq_len; ++t) {
    for (uint32_t j = 0; j < kv_len; ++j) {
      const uint16_t* kj = k_f16 + static_cast<size_t>(j) * head_dim;
      double total = 0.0;
      for (uint32_t h = 0; h < num_idx_heads; ++h) {
        const uint16_t* qh = q_f16 + (static_cast<size_t>(t) * num_idx_heads + h) * head_dim;
        double dot = 0.0;
        for (uint32_t d = 0; d < head_dim; ++d) {
          dot += static_cast<double>(fp16_bits_to_f32(qh[d])) * static_cast<double>(fp16_bits_to_f32(kj[d]));
        }
        const double r = (dot > 0.0) ? dot : 0.0;
        total += static_cast<double>(head_weights[static_cast<size_t>(t) * num_idx_heads + h]) * r;
      }
      out_scores[static_cast<size_t>(t) * kv_len + j] = static_cast<float>(total);
    }
  }
}

void hc4_pre_mix_ref_f32(const float* streams, const float* h_pre, float* out_x,
                         uint32_t num_tokens, uint32_t dim) noexcept {
  for (uint32_t t = 0; t < num_tokens; ++t) {
    const float* st = streams + static_cast<size_t>(t) * 4u * dim;
    const float* hp = h_pre + static_cast<size_t>(t) * 4u;
    float* ox = out_x + static_cast<size_t>(t) * dim;
    for (uint32_t d = 0; d < dim; ++d) {
      ox[d] = hp[0] * st[0u * dim + d] + hp[1] * st[1u * dim + d] +
              hp[2] * st[2u * dim + d] + hp[3] * st[3u * dim + d];
    }
  }
}

void hc4_post_residual_ref_f32(const float* streams, const float* branch,
                               const float* h_res, const float* h_post,
                               float* out_streams, uint32_t num_tokens, uint32_t dim) noexcept {
  for (uint32_t t = 0; t < num_tokens; ++t) {
    const float* st = streams + static_cast<size_t>(t) * 4u * dim;
    const float* br = branch + static_cast<size_t>(t) * dim;
    const float* hr = h_res + static_cast<size_t>(t) * 16u;
    const float* hp = h_post + static_cast<size_t>(t) * 4u;
    float* dst = out_streams + static_cast<size_t>(t) * 4u * dim;
    for (uint32_t s = 0; s < 4u; ++s) {
      for (uint32_t d = 0; d < dim; ++d) {
        dst[s * dim + d] = hr[s * 4 + 0] * st[0u * dim + d] + hr[s * 4 + 1] * st[1u * dim + d] +
                           hr[s * 4 + 2] * st[2u * dim + d] + hr[s * 4 + 3] * st[3u * dim + d] +
                           hp[s] * br[d];
      }
    }
  }
}

void depth_mix_q8_1_ref_f32(const float* const* layer_ptrs, const float* mix_logits,
                            float* out_f32, BlockQ8_1* out_q8_1,
                            uint32_t num_tokens, uint32_t n_depth, uint32_t dim) noexcept {
  std::vector<float> row(dim);
  for (uint32_t t = 0; t < num_tokens; ++t) {
    const float* lg = mix_logits + static_cast<size_t>(t) * n_depth;
    float mx = -FLT_MAX;
    for (uint32_t l = 0; l < n_depth; ++l) mx = (std::max)(mx, lg[l]);
    std::vector<float> w(n_depth);
    double sum = 0.0;
    for (uint32_t l = 0; l < n_depth; ++l) { w[l] = std::exp(lg[l] - mx); sum += w[l]; }
    const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 1.0f;
    for (uint32_t d = 0; d < dim; ++d) {
      double acc = 0.0;
      for (uint32_t l = 0; l < n_depth; ++l) acc += static_cast<double>(w[l] * inv) * static_cast<double>(layer_ptrs[l][static_cast<size_t>(t) * dim + d]);
      row[d] = static_cast<float>(acc);
      if (out_f32) out_f32[static_cast<size_t>(t) * dim + d] = row[d];
    }
    quantize_f32_to_q8_1_ref(row.data(), out_q8_1 + static_cast<size_t>(t) * (dim / 32u), 1u, dim);
  }
}

// ---------------------------------------------------------------------------
// CUDA Launchers
// ---------------------------------------------------------------------------

int launch_mla_decode_splitkv_f32(const float* d_q_nope, const float* d_q_rope,
                                  const float* d_kv_cache, const float* d_sinks,
                                  const int32_t* d_positions, float* d_partial_out,
                                  float* d_partial_ml, float* d_out,
                                  uint32_t num_heads, uint32_t n_active,
                                  uint32_t kv_capacity, uint32_t d_latent, uint32_t d_rope,
                                  float scale, uint32_t num_splits, void* stream) noexcept {
  if (!d_q_nope || !d_q_rope || !d_kv_cache || !d_partial_out || !d_partial_ml || !d_out ||
      num_heads == 0 || n_active == 0 || kv_capacity == 0 || d_latent == 0 || num_splits == 0 ||
      (!d_positions && n_active > kv_capacity)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const size_t smem = (2u * static_cast<size_t>(d_latent) + static_cast<size_t>(d_rope) + 8u) * sizeof(float);
  if (smem > 48u * 1024u) return static_cast<int>(cudaErrorInvalidValue);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  mla_decode_splitkv_stage1_kernel<<<dim3(num_heads, num_splits), 128, smem, s>>>(
      d_q_nope, d_q_rope, d_kv_cache, d_sinks, d_positions, d_partial_out, d_partial_ml,
      num_heads, n_active, kv_capacity, d_latent, d_rope, scale, num_splits);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return static_cast<int>(err);
  mla_decode_splitkv_stage2_kernel<<<num_heads, 128, 0, s>>>(
      d_partial_out, d_partial_ml, d_out, num_heads, d_latent, num_splits);
  return static_cast<int>(cudaGetLastError());
}

int launch_sparse_indexer_tc_f16(const uint16_t* d_q_f16, const uint16_t* d_k_f16,
                                 const float* d_head_weights, float* d_out_scores,
                                 uint32_t seq_len, uint32_t kv_len,
                                 uint32_t num_idx_heads, uint32_t head_dim,
                                 void* stream) noexcept {
  if (!d_q_f16 || !d_k_f16 || !d_head_weights || !d_out_scores ||
      seq_len == 0 || kv_len == 0 || num_idx_heads == 0 || head_dim != 128u ||
      ((reinterpret_cast<uintptr_t>(d_q_f16) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_k_f16) & 15u) != 0u)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid(seq_len, (kv_len + 31u) / 32u);
  sparse_indexer_tc_f16_d128_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      d_q_f16, d_k_f16, d_head_weights, d_out_scores, seq_len, kv_len, num_idx_heads);
  return static_cast<int>(cudaGetLastError());
}

int launch_hc4_pre_mix_f32(const float* d_streams, const float* d_h_pre, float* d_out_x,
                           uint32_t num_tokens, uint32_t dim, void* stream) noexcept {
  if (!d_streams || !d_h_pre || !d_out_x || num_tokens == 0 || dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const bool vec4_ok = ((dim & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(d_streams) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(d_h_pre) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(d_out_x) & 15u) == 0u);
  if (vec4_ok) {
    const dim3 grid(num_tokens, ((dim >> 2) + 255u) / 256u);
    hc4_pre_mix_f32_vec4_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_streams, d_h_pre, d_out_x, num_tokens, dim);
    return static_cast<int>(cudaGetLastError());
  }
  const dim3 grid(num_tokens, (dim + 255u) / 256u);
  hc4_pre_mix_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_streams, d_h_pre, d_out_x, num_tokens, dim);
  return static_cast<int>(cudaGetLastError());
}

int launch_hc4_post_residual_f32(const float* d_streams, const float* d_branch,
                                 const float* d_h_res, const float* d_h_post,
                                 float* d_out_streams, uint32_t num_tokens, uint32_t dim,
                                 void* stream) noexcept {
  if (!d_streams || !d_branch || !d_h_res || !d_h_post || !d_out_streams || num_tokens == 0 || dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const bool vec4_ok = ((dim & 3u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(d_streams) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(d_branch) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(d_out_streams) & 15u) == 0u);
  if (vec4_ok) {
    const dim3 grid(num_tokens, ((dim >> 2) + 255u) / 256u);
    hc4_post_residual_f32_vec4_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_streams, d_branch, d_h_res, d_h_post, d_out_streams, num_tokens, dim);
    return static_cast<int>(cudaGetLastError());
  }
  const dim3 grid(num_tokens, (dim + 255u) / 256u);
  hc4_post_residual_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_streams, d_branch, d_h_res, d_h_post, d_out_streams, num_tokens, dim);
  return static_cast<int>(cudaGetLastError());
}

int launch_depth_mix_q8_1_f32(const float* const* d_layer_ptrs, const float* d_mix_logits,
                              float* d_out_f32, BlockQ8_1* d_out_q8_1,
                              uint32_t num_tokens, uint32_t n_depth, uint32_t dim,
                              void* stream) noexcept {
  if (!d_layer_ptrs || !d_mix_logits || !d_out_q8_1 || num_tokens == 0 ||
      n_depth == 0 || n_depth > 16u || dim == 0 || (dim % 32u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t total = num_tokens * (dim / 32u);
  const uint32_t grid = (total + 3u) / 4u;
  depth_mix_q8_1_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      d_layer_ptrs, d_mix_logits, d_out_f32, d_out_q8_1, num_tokens, n_depth, dim);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
