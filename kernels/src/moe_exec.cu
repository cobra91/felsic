// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/moe_exec.hpp"
#include "felsic_kernels/quant_mmvq.hpp"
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

// Parallel block-level (val, idx) argmax with deterministic lowest-index tie break (256 threads).
__device__ __forceinline__ void block_argmax_256(
    float my_val, int32_t my_idx, float* s_val, int32_t* s_idx,
    float& out_val, int32_t& out_idx) {
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int warp = static_cast<int>(threadIdx.x >> 5);

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, my_val, o);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, my_idx, o);
    if (ov > my_val || (ov == my_val && oi < my_idx)) {
      my_val = ov; my_idx = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = my_val;
    s_idx[warp] = my_idx;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t id = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, o);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, o);
      if (ov > v || (ov == v && oi < id)) {
        v = ov; id = oi;
      }
    }
    if (lane == 0) { s_val[0] = v; s_idx[0] = id; }
  }
  __syncthreads();
  out_val = s_val[0];
  out_idx = s_idx[0];
}

// ---------------------------------------------------------------------------
// 1. Parallel Warp-Accelerated Sigmoid + Bias Top-K Router (up to 512 experts)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) moe_router_sigmoid_bias_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    uint32_t num_experts,
    uint32_t top_k,
    float weight_scale,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_weights) {
  const uint32_t tok = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const float* row = logits + static_cast<size_t>(tok) * num_experts;

  __shared__ float s_score[512];
  __shared__ float s_prob[512];
  __shared__ uint8_t s_used[512];
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ float s_picked_w[32];

  for (uint32_t e = tid; e < num_experts; e += 256u) {
    const float lv = row[e];
    const float p = isfinite(lv) ? (1.0f / (1.0f + __expf(-lv))) : 0.0f;
    const float b = (bias && isfinite(bias[e])) ? bias[e] : 0.0f;
    s_prob[e] = p;
    s_score[e] = p + b;
    s_used[e] = 0u;
  }
  __syncthreads();

  int32_t* idx_row = out_indices + static_cast<size_t>(tok) * top_k;
  float* w_row = out_weights + static_cast<size_t>(tok) * top_k;

  for (uint32_t k = 0u; k < top_k; ++k) {
    float best_v = -INFINITY;
    int32_t best_i = 0x7FFFFFFF;
    for (uint32_t e = tid; e < num_experts; e += 256u) {
      if (s_used[e] != 0u) continue;
      const float sv = s_score[e];
      if (sv > best_v || (sv == best_v && static_cast<int32_t>(e) < best_i)) {
        best_v = sv; best_i = static_cast<int32_t>(e);
      }
    }
    float win_v = -INFINITY;
    int32_t win_i = 0x7FFFFFFF;
    block_argmax_256(best_v, best_i, s_val, s_idx, win_v, win_i);
    if (tid == 0u) {
      if (win_i < 0 || static_cast<uint32_t>(win_i) >= num_experts) {
        win_i = 0;
        for (uint32_t e = 0u; e < num_experts; ++e) {
          if (s_used[e] == 0u) { win_i = static_cast<int32_t>(e); break; }
        }
      }
      idx_row[k] = win_i;
      s_picked_w[k] = s_prob[win_i];
      s_used[win_i] = 1u;
    }
    __syncthreads();
  }

  if (tid < top_k) {
    float sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) sum += s_picked_w[k];
    const float inv = (sum > 0.0f) ? (weight_scale / sum) : weight_scale;
    w_row[tid] = s_picked_w[tid] * inv;
  }
}

// ---------------------------------------------------------------------------
// 2. Parallel Warp-Accelerated Softmax Top-K Router (up to 512 experts)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) moe_router_softmax_topk_fast_kernel(
    const float* __restrict__ logits,
    uint32_t num_experts,
    uint32_t top_k,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_weights) {
  const uint32_t tok = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const int lane = static_cast<int>(tid & 31u);
  const int warp = static_cast<int>(tid >> 5);
  const float* row = logits + static_cast<size_t>(tok) * num_experts;

  __shared__ float s_prob[512];
  __shared__ uint8_t s_used[512];
  __shared__ float s_red[8];
  __shared__ int32_t s_idx[8];
  __shared__ float s_picked_w[32];
  __shared__ float s_max_v;
  __shared__ float s_inv_sum;

  float local_max = -INFINITY;
  for (uint32_t e = tid; e < num_experts; e += 256u) {
    const float v = row[e];
    if (isfinite(v)) local_max = fmaxf(local_max, v);
  }
  local_max = warp_max(local_max);
  if (lane == 0) s_red[warp] = local_max;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_red[lane] : -INFINITY;
    v = warp_max(v);
    if (lane == 0) s_max_v = isfinite(v) ? v : 0.0f;
  }
  __syncthreads();
  const float max_v = s_max_v;

  float local_sum = 0.0f;
  for (uint32_t e = tid; e < num_experts; e += 256u) {
    const float v = row[e];
    const float p = isfinite(v) ? __expf(v - max_v) : 0.0f;
    s_prob[e] = p;
    s_used[e] = 0u;
    local_sum += p;
  }
  local_sum = warp_sum(local_sum);
  if (lane == 0) s_red[warp] = local_sum;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < 8) ? s_red[lane] : 0.0f;
    s = warp_sum(s);
    if (lane == 0) s_inv_sum = (s > 0.0f && isfinite(s)) ? (1.0f / s) : 1.0f;
  }
  __syncthreads();
  const float inv_sum = s_inv_sum;
  for (uint32_t e = tid; e < num_experts; e += 256u) s_prob[e] *= inv_sum;
  __syncthreads();

  int32_t* idx_row = out_indices + static_cast<size_t>(tok) * top_k;
  float* w_row = out_weights + static_cast<size_t>(tok) * top_k;

  for (uint32_t k = 0u; k < top_k; ++k) {
    float best_v = -INFINITY;
    int32_t best_i = 0x7FFFFFFF;
    for (uint32_t e = tid; e < num_experts; e += 256u) {
      if (s_used[e] != 0u) continue;
      const float pv = s_prob[e];
      if (pv > best_v || (pv == best_v && static_cast<int32_t>(e) < best_i)) {
        best_v = pv; best_i = static_cast<int32_t>(e);
      }
    }
    float win_v = -INFINITY;
    int32_t win_i = 0x7FFFFFFF;
    block_argmax_256(best_v, best_i, s_red, s_idx, win_v, win_i);
    if (tid == 0u) {
      if (win_i < 0 || static_cast<uint32_t>(win_i) >= num_experts) {
        win_i = 0;
        for (uint32_t e = 0u; e < num_experts; ++e) {
          if (s_used[e] == 0u) { win_i = static_cast<int32_t>(e); break; }
        }
      }
      idx_row[k] = win_i;
      s_picked_w[k] = s_prob[win_i];
      s_used[win_i] = 1u;
    }
    __syncthreads();
  }

  if (tid < top_k) {
    float sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) sum += s_picked_w[k];
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    w_row[tid] = s_picked_w[tid] * inv;
  }
}

// ---------------------------------------------------------------------------
// 3. Device-Side Expert Group Builder (zero CPU sync)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) moe_build_groups_kernel(
    const int32_t* __restrict__ indices,
    uint32_t total_picks,
    uint32_t num_experts,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_picks) {
  const uint32_t tid = threadIdx.x;
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_off[512];

  for (uint32_t e = tid; e < num_experts; e += 256u) s_cnt[e] = 0;
  __syncthreads();

  for (uint32_t p = tid; p < total_picks; p += 256u) {
    const int32_t e = indices[p];
    if (e >= 0 && static_cast<uint32_t>(e) < num_experts) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  // Exclusive prefix sum over num_experts (single CTA <= 512 experts, sub-microsecond!).
  if (tid == 0u) {
    int32_t acc = 0;
    for (uint32_t e = 0u; e < num_experts; ++e) {
      expert_counts[e] = s_cnt[e];
      expert_offsets[e] = acc;
      s_off[e] = acc;
      acc += s_cnt[e];
    }
    expert_offsets[num_experts] = acc;
  }
  __syncthreads();

  for (uint32_t p = tid; p < total_picks; p += 256u) {
    const int32_t e = indices[p];
    if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
      const int32_t dst = atomicAdd(&s_off[e], 1);
      sorted_picks[dst] = static_cast<int32_t>(p);
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Fused Grouped SplitQ8_0 MoE:
//    Stage A: Fused Gate + Up (uint4 coalesced dp4a) + ClampedSwiGLU -> Q8_1 directly!
//             1 CTA handles 1 pick x 1 Q8_1 block of 32 FFN rows (4 warps = 128 threads -> 8 rows/warp,
//             or 32 rows / block -> 32 warps? Cleaner: 1 block = 32 FFN rows using 8 warps = 256 threads
//             where each warp computes 4 FFN rows of Gate & Up simultaneously, then all 32 values are
//             quantized straight into 1 BlockQ8_1 in SMEM with ZERO FP32 global intermediate!)
//    Stage B: Down projection + deterministic weighted sum across all top_k picks for each (token, hidden_row)!
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) moe_fused_gate_up_swiglu_q8_1_kernel(
    const int8_t* const* __restrict__ w_gate_q,
    const uint16_t* const* __restrict__ w_gate_d,
    const int8_t* const* __restrict__ w_up_q,
    const uint16_t* const* __restrict__ w_up_d,
    const BlockQ8_1* __restrict__ x_q8_1,
    const int32_t* __restrict__ indices,
    BlockQ8_1* __restrict__ mid_q8_1,
    uint32_t top_k,
    uint32_t num_experts,
    uint32_t nb_h,
    uint32_t nb_ff,
    float clamp_limit) {
  const uint32_t pick = blockIdx.x;        // 0 .. num_tokens * top_k - 1 (X axis avoids 65535 gridDim.y limit!)
  const uint32_t ff_blk = blockIdx.y;      // 0 .. ffn_dim/32 - 1 (32 output rows -> 1 BlockQ8_1!)
  const uint32_t tok = pick / top_k;
  const int32_t expert = indices[pick];
  if (expert < 0 || static_cast<uint32_t>(expert) >= num_experts) return;
  const uint32_t warp = threadIdx.x >> 5;  // 0..7 (each warp handles 4 consecutive FFN rows!)
  const int lane = static_cast<int>(threadIdx.x & 31u);

  const int8_t* wg_q = w_gate_q[expert];
  const uint16_t* wg_d = w_gate_d[expert];
  const int8_t* wu_q = w_up_q[expert];
  const uint16_t* wu_d = w_up_d[expert];
  const BlockQ8_1* xt = x_q8_1 + static_cast<size_t>(tok) * nb_h;

  const uint32_t r0 = ff_blk * 32u + warp * 4u;
  const uint32_t nchunks = nb_h << 1;  // 16B chunks = 16 weights/lane
  const int half_b = lane & 1;

  float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (uint32_t ch = static_cast<uint32_t>(lane); ch < nchunks; ch += 32u) {
    const uint32_t b = ch >> 1;
    const BlockQ8_1* xb = xt + b;
    const uint4 av = load_u32x4_a4(xb->qs + half_b * 16);
    const float xd = fp16_bits_to_f32(xb->d);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const size_t row = static_cast<size_t>(r0 + r);
      const uint4 wgv = __ldg(reinterpret_cast<const uint4*>(wg_q + row * (nb_h * 32u)) + ch);
      const uint4 wuv = __ldg(reinterpret_cast<const uint4*>(wu_q + row * (nb_h * 32u)) + ch);
      const float gd = fp16_bits_to_f32(__ldg(wg_d + row * nb_h + b));
      const float ud = fp16_bits_to_f32(__ldg(wu_d + row * nb_h + b));

      int sg = dp4a_s8(static_cast<int>(wgv.x), static_cast<int>(av.x), 0);
      sg = dp4a_s8(static_cast<int>(wgv.y), static_cast<int>(av.y), sg);
      sg = dp4a_s8(static_cast<int>(wgv.z), static_cast<int>(av.z), sg);
      sg = dp4a_s8(static_cast<int>(wgv.w), static_cast<int>(av.w), sg);

      int su = dp4a_s8(static_cast<int>(wuv.x), static_cast<int>(av.x), 0);
      su = dp4a_s8(static_cast<int>(wuv.y), static_cast<int>(av.y), su);
      su = dp4a_s8(static_cast<int>(wuv.z), static_cast<int>(av.z), su);
      su = dp4a_s8(static_cast<int>(wuv.w), static_cast<int>(av.w), su);

      g_acc[r] += gd * xd * i2f_exact(sg);
      u_acc[r] += ud * xd * i2f_exact(su);
    }
  }

  __shared__ float s_act[32];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    float g = warp_sum(g_acc[r]);
    float u = warp_sum(u_acc[r]);
    if (lane == 0) {
      if (clamp_limit > 0.0f) {
        g = fminf(g, clamp_limit);
        u = fmaxf(-clamp_limit, fminf(clamp_limit, u));
      }
      s_act[warp * 4u + r] = (g / (1.0f + __expf(-g))) * u;
    }
  }
  __syncthreads();

  // Warp 0 quantizes all 32 SwiGLU activations straight into 1 BlockQ8_1!
  if (warp == 0u) {
    const float v = s_act[lane];
    const float amax = warp_max(fabsf(v));
    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * id);
    qi = max(-127, min(127, qi));
    int sum_q = qi;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
    BlockQ8_1* dst = mid_q8_1 + static_cast<size_t>(pick) * nb_ff + ff_blk;
    dst->qs[lane] = static_cast<int8_t>(qi);
    if (lane == 0) {
      dst->d = f32_to_fp16_bits_rn(d);
      dst->s = f32_to_fp16_bits_rn(d * i2f_exact(sum_q));
    }
  }
}

// Deterministic zero-atomic Down + Weighted Combine across all top_k experts for each (token, hidden_row)!
__global__ void __launch_bounds__(128) moe_down_weighted_combine_kernel(
    const int8_t* const* __restrict__ w_down_q,
    const uint16_t* const* __restrict__ w_down_d,
    const BlockQ8_1* __restrict__ mid_q8_1,
    const int32_t* __restrict__ indices,
    const float* __restrict__ weights,
    float* __restrict__ out_y,
    uint32_t num_tokens,
    uint32_t top_k,
    uint32_t num_experts,
    uint32_t hidden_dim,
    uint32_t nb_ff) {
  const uint32_t tok = blockIdx.x;
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row = blockIdx.y * 4u + warp;
  if (tok >= num_tokens || row >= hidden_dim) return;

  const uint32_t nchunks = nb_ff << 1;
  const int half_b = lane & 1;
  float total = 0.0f;

  for (uint32_t k = 0u; k < top_k; ++k) {
    const uint32_t pick = tok * top_k + k;
    const int32_t expert = indices[pick];
    if (expert < 0 || static_cast<uint32_t>(expert) >= num_experts) continue;
    const float w_pick = weights[pick];
    const int8_t* wd_q = w_down_q[expert] + static_cast<size_t>(row) * (nb_ff * 32u);
    const uint16_t* wd_d = w_down_d[expert] + static_cast<size_t>(row) * nb_ff;
    const BlockQ8_1* mp = mid_q8_1 + static_cast<size_t>(pick) * nb_ff;

    float acc = 0.0f;
    for (uint32_t ch = static_cast<uint32_t>(lane); ch < nchunks; ch += 32u) {
      const uint32_t b = ch >> 1;
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(wd_q) + ch);
      const uint4 av = load_u32x4_a4(mp[b].qs + half_b * 16);
      int s = dp4a_s8(static_cast<int>(wv.x), static_cast<int>(av.x), 0);
      s = dp4a_s8(static_cast<int>(wv.y), static_cast<int>(av.y), s);
      s = dp4a_s8(static_cast<int>(wv.z), static_cast<int>(av.z), s);
      s = dp4a_s8(static_cast<int>(wv.w), static_cast<int>(av.w), s);
      acc += fp16_bits_to_f32(__ldg(wd_d + b)) * fp16_bits_to_f32(mp[b].d) * i2f_exact(s);
    }
    total += w_pick * warp_sum(acc);
  }

  if (lane == 0) {
    out_y[static_cast<size_t>(tok) * hidden_dim + row] = total;
  }
}

} // namespace

// ---------------------------------------------------------------------------
// CPU FP32 Golden Reference Oracles
// ---------------------------------------------------------------------------

void moe_router_sigmoid_bias_topk_ref(const float* logits, const float* bias,
                                      uint32_t num_tokens, uint32_t num_experts,
                                      uint32_t top_k, float weight_scale,
                                      int32_t* out_indices, float* out_weights) noexcept {
  for (uint32_t t = 0; t < num_tokens; ++t) {
    const float* row = logits + static_cast<size_t>(t) * num_experts;
    std::vector<float> probs(num_experts), scores(num_experts);
    std::vector<uint32_t> order(num_experts);
    for (uint32_t e = 0; e < num_experts; ++e) {
      probs[e] = 1.0f / (1.0f + std::exp(-row[e]));
      scores[e] = bias ? (probs[e] + bias[e]) : probs[e];
      order[e] = e;
    }
    const uint32_t k = (std::min)(top_k, num_experts);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&scores](uint32_t a, uint32_t b) {
                        if (scores[a] != scores[b]) return scores[a] > scores[b];
                        return a < b;
                      });
    double sum = 0.0;
    for (uint32_t i = 0; i < k; ++i) sum += static_cast<double>(probs[order[i]]);
    const float inv = (sum > 0.0) ? static_cast<float>(static_cast<double>(weight_scale) / sum) : weight_scale;
    for (uint32_t i = 0; i < k; ++i) {
      out_indices[static_cast<size_t>(t) * top_k + i] = static_cast<int32_t>(order[i]);
      out_weights[static_cast<size_t>(t) * top_k + i] = probs[order[i]] * inv;
    }
  }
}

void moe_router_softmax_topk_ref(const float* logits, uint32_t num_tokens, uint32_t num_experts,
                                 uint32_t top_k, int32_t* out_indices, float* out_weights) noexcept {
  for (uint32_t t = 0; t < num_tokens; ++t) {
    const float* row = logits + static_cast<size_t>(t) * num_experts;
    float max_v = -FLT_MAX;
    for (uint32_t e = 0; e < num_experts; ++e) max_v = (std::max)(max_v, row[e]);
    std::vector<float> probs(num_experts);
    double sum = 0.0;
    for (uint32_t e = 0; e < num_experts; ++e) {
      probs[e] = std::exp(row[e] - max_v);
      sum += static_cast<double>(probs[e]);
    }
    const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 1.0f;
    std::vector<uint32_t> order(num_experts);
    for (uint32_t e = 0; e < num_experts; ++e) {
      probs[e] *= inv_sum;
      order[e] = e;
    }
    const uint32_t k = (std::min)(top_k, num_experts);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&probs](uint32_t a, uint32_t b) {
                        if (probs[a] != probs[b]) return probs[a] > probs[b];
                        return a < b;
                      });
    double renorm = 0.0;
    for (uint32_t i = 0; i < k; ++i) renorm += static_cast<double>(probs[order[i]]);
    const float inv_r = (renorm > 0.0) ? static_cast<float>(1.0 / renorm) : 1.0f;
    for (uint32_t i = 0; i < k; ++i) {
      out_indices[static_cast<size_t>(t) * top_k + i] = static_cast<int32_t>(order[i]);
      out_weights[static_cast<size_t>(t) * top_k + i] = probs[order[i]] * inv_r;
    }
  }
}

void moe_grouped_split_q8_0_ref(const int8_t* const* w_gate_q, const uint16_t* const* w_gate_d,
                                const int8_t* const* w_up_q, const uint16_t* const* w_up_d,
                                const int8_t* const* w_down_q, const uint16_t* const* w_down_d,
                                const BlockQ8_1* x_q8_1, const int32_t* indices, const float* weights,
                                float* out_y, uint32_t num_tokens, uint32_t top_k, uint32_t num_experts,
                                uint32_t hidden_dim, uint32_t ffn_dim, float clamp_limit) noexcept {
  const uint32_t nb_h = hidden_dim / 32u;
  std::vector<float> g(ffn_dim), u(ffn_dim), act(ffn_dim), down(hidden_dim);
  std::vector<BlockQ8_1> mid(ffn_dim / 32u);
  for (uint32_t t = 0; t < num_tokens; ++t) {
    float* yt = out_y + static_cast<size_t>(t) * hidden_dim;
    for (uint32_t d = 0; d < hidden_dim; ++d) yt[d] = 0.0f;
    const BlockQ8_1* xt = x_q8_1 + static_cast<size_t>(t) * nb_h;
    for (uint32_t k = 0; k < top_k; ++k) {
      const int32_t e = indices[static_cast<size_t>(t) * top_k + k];
      if (e < 0 || static_cast<uint32_t>(e) >= num_experts) continue;
      const float w = weights[static_cast<size_t>(t) * top_k + k];
      mmvq_split_q8_0_q8_1_ref(w_gate_q[e], w_gate_d[e], xt, g.data(), ffn_dim, hidden_dim, 1u);
      mmvq_split_q8_0_q8_1_ref(w_up_q[e], w_up_d[e], xt, u.data(), ffn_dim, hidden_dim, 1u);
      for (uint32_t i = 0; i < ffn_dim; ++i) {
        float gv = g[i], uv = u[i];
        if (clamp_limit > 0.0f) {
          gv = (std::min)(gv, clamp_limit);
          uv = (std::max)(-clamp_limit, (std::min)(clamp_limit, uv));
        }
        act[i] = (gv / (1.0f + std::exp(-gv))) * uv;
      }
      quantize_f32_to_q8_1_ref(act.data(), mid.data(), 1u, ffn_dim);
      mmvq_split_q8_0_q8_1_ref(w_down_q[e], w_down_d[e], mid.data(), down.data(), hidden_dim, ffn_dim, 1u);
      for (uint32_t d = 0; d < hidden_dim; ++d) yt[d] += w * down[d];
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA Launchers
// ---------------------------------------------------------------------------

int launch_moe_router_sigmoid_bias_topk(const float* d_logits, const float* d_bias,
                                        uint32_t num_tokens, uint32_t num_experts,
                                        uint32_t top_k, float weight_scale,
                                        int32_t* d_out_indices, float* d_out_weights,
                                        void* stream) noexcept {
  if (!d_logits || !d_out_indices || !d_out_weights || num_tokens == 0 ||
      num_experts == 0 || num_experts > 512u || top_k == 0 || top_k > 32u || top_k > num_experts) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  moe_router_sigmoid_bias_topk_kernel<<<num_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_logits, d_bias, num_experts, top_k, weight_scale, d_out_indices, d_out_weights);
  return static_cast<int>(cudaGetLastError());
}

int launch_moe_router_softmax_topk_fast(const float* d_logits, uint32_t num_tokens,
                                        uint32_t num_experts, uint32_t top_k,
                                        int32_t* d_out_indices, float* d_out_weights,
                                        void* stream) noexcept {
  if (!d_logits || !d_out_indices || !d_out_weights || num_tokens == 0 ||
      num_experts == 0 || num_experts > 512u || top_k == 0 || top_k > 32u || top_k > num_experts) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  moe_router_softmax_topk_fast_kernel<<<num_tokens, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_logits, num_experts, top_k, d_out_indices, d_out_weights);
  return static_cast<int>(cudaGetLastError());
}

int launch_moe_build_groups(const int32_t* d_indices, uint32_t num_tokens, uint32_t top_k,
                            uint32_t num_experts, int32_t* d_expert_counts,
                            int32_t* d_expert_offsets, int32_t* d_sorted_picks,
                            void* stream) noexcept {
  if (!d_indices || !d_expert_counts || !d_expert_offsets || !d_sorted_picks ||
      num_tokens == 0 || top_k == 0 || num_experts == 0 || num_experts > 512u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  moe_build_groups_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_indices, num_tokens * top_k, num_experts, d_expert_counts, d_expert_offsets, d_sorted_picks);
  return static_cast<int>(cudaGetLastError());
}

int launch_moe_grouped_split_q8_0(const int8_t* const* d_w_gate_q, const uint16_t* const* d_w_gate_d,
                                  const int8_t* const* d_w_up_q, const uint16_t* const* d_w_up_d,
                                  const int8_t* const* d_w_down_q, const uint16_t* const* d_w_down_d,
                                  const BlockQ8_1* d_x_q8_1, const int32_t* d_indices, const float* d_weights,
                                  BlockQ8_1* d_mid_q8_1, float* d_out_y,
                                  uint32_t num_tokens, uint32_t top_k, uint32_t num_experts,
                                  uint32_t hidden_dim, uint32_t ffn_dim, float clamp_limit,
                                  void* stream) noexcept {
  if (!d_w_gate_q || !d_w_gate_d || !d_w_up_q || !d_w_up_d || !d_w_down_q || !d_w_down_d ||
      !d_x_q8_1 || !d_indices || !d_weights || !d_mid_q8_1 || !d_out_y ||
      num_tokens == 0 || top_k == 0 || num_experts == 0 || hidden_dim == 0 || ffn_dim == 0 ||
      (hidden_dim % 32u) != 0 || (ffn_dim % 32u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const uint32_t nb_h = hidden_dim / 32u;
  const uint32_t nb_ff = ffn_dim / 32u;
  const dim3 grid_gu(num_tokens * top_k, nb_ff);
  moe_fused_gate_up_swiglu_q8_1_kernel<<<grid_gu, 256, 0, s>>>(
      d_w_gate_q, d_w_gate_d, d_w_up_q, d_w_up_d, d_x_q8_1, d_indices, d_mid_q8_1,
      top_k, num_experts, nb_h, nb_ff, clamp_limit);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return static_cast<int>(err);

  const dim3 grid_dn(num_tokens, (hidden_dim + 3u) / 4u);
  moe_down_weighted_combine_kernel<<<grid_dn, 128, 0, s>>>(
      d_w_down_q, d_w_down_d, d_mid_q8_1, d_indices, d_weights, d_out_y,
      num_tokens, top_k, num_experts, hidden_dim, nb_ff);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
