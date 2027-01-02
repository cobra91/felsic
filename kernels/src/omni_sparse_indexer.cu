// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_sparse_indexer.hpp"

#include <algorithm>
#include <cmath>

#if defined(FELSIC_KERNELS_CUDA)
#include <cuda_runtime.h>
#endif

namespace felsic::kernels {

void sparse_indexer_score_ref_f32(const float* q,
                                  const float* keys,
                                  const float* head_weights,
                                  const float* key_scales,
                                  float* out_scores,
                                  uint32_t entries,
                                  uint32_t num_heads,
                                  uint32_t key_dim,
                                  bool relu) noexcept {
  if (!q || !keys || !out_scores) return;
  for (uint32_t i = 0; i < entries; ++i) {
    const float* k_row = keys + static_cast<size_t>(i) * key_dim;
    float sum = 0.0f;
    for (uint32_t h = 0; h < num_heads; ++h) {
      const float* q_row = q + static_cast<size_t>(h) * key_dim;
      float dot = 0.0f;
      for (uint32_t d = 0; d < key_dim; ++d) {
        dot += q_row[d] * k_row[d];
      }
      if (relu && dot < 0.0f) dot = 0.0f;
      const float w = head_weights ? head_weights[h] : 1.0f;
      sum += w * dot;
    }
    const float sc = key_scales ? key_scales[i] : 1.0f;
    out_scores[i] = sc * sum;
  }
}

#if defined(FELSIC_KERNELS_CUDA)

namespace {

__device__ __forceinline__ float warp_sum_idx(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

template <int kWarpsPerBlock>
__global__ void sparse_indexer_score_kernel(const float* __restrict__ q,
                                            const float* __restrict__ keys,
                                            const float* __restrict__ head_weights,
                                            const float* __restrict__ key_scales,
                                            float* __restrict__ out_scores,
                                            uint32_t entries,
                                            uint32_t num_heads,
                                            uint32_t key_dim,
                                            bool relu) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t i = blockIdx.x * kWarpsPerBlock + warp;
  if (i >= entries) return;

  const float* k_row = keys + static_cast<size_t>(i) * key_dim;
  const uint32_t d4 = key_dim >> 2;
  const bool use_vec4 = ((key_dim & 3u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(keys)) & 15u) == 0u;

  float total = 0.0f;
  for (uint32_t h = 0; h < num_heads; ++h) {
    const float* q_row = q + static_cast<size_t>(h) * key_dim;
    float acc = 0.0f;
    if (use_vec4) {
      const float4* q4 = reinterpret_cast<const float4*>(q_row);
      const float4* k4 = reinterpret_cast<const float4*>(k_row);
      for (uint32_t d = lane; d < d4; d += 32u) {
        const float4 qv = q4[d];
        const float4 kv = k4[d];
        acc = fmaf(qv.x, kv.x, acc);
        acc = fmaf(qv.y, kv.y, acc);
        acc = fmaf(qv.z, kv.z, acc);
        acc = fmaf(qv.w, kv.w, acc);
      }
    } else {
      for (uint32_t d = lane; d < key_dim; d += 32u) {
        acc = fmaf(q_row[d], k_row[d], acc);
      }
    }
    const float dot = warp_sum_idx(acc);
    if (lane == 0u) {
      const float activated = (relu && dot < 0.0f) ? 0.0f : dot;
      const float w = head_weights ? head_weights[h] : 1.0f;
      total = fmaf(w, activated, total);
    }
  }
  if (lane == 0u) {
    const float sc = key_scales ? key_scales[i] : 1.0f;
    out_scores[i] = sc * total;
  }
}

// Fast exact single-block iterative argmax top-k selector for small/medium budgets.
// Guarantees deterministic tie-breaking (higher score first; lower index wins ties).
__global__ void sparse_indexer_topk_kernel(const float* __restrict__ scores,
                                           uint32_t entries,
                                           uint32_t top_k,
                                           uint32_t* __restrict__ out_idx,
                                           uint32_t* __restrict__ out_count) {
  const uint32_t tid = threadIdx.x;
  const uint32_t keep = (entries < top_k) ? entries : top_k;
  if (tid == 0u && out_count != nullptr) {
    *out_count = keep;
  }
  if (entries <= top_k) {
    for (uint32_t i = tid; i < entries; i += blockDim.x) {
      out_idx[i] = i;
    }
    for (uint32_t i = entries + tid; i < top_k; i += blockDim.x) {
      out_idx[i] = 0xFFFFFFFFu;
    }
    return;
  }

  // Iterative exact selection with in-register tracking of the previous cutoff (score, idx)
  // so d_scores is never mutated.
  __shared__ float s_val[256];
  __shared__ uint32_t s_idx[256];
  __shared__ float s_prev_score;
  __shared__ uint32_t s_prev_idx;
  __shared__ bool s_has_prev;

  if (tid == 0u) {
    s_has_prev = false;
    s_prev_score = 0.0f;
    s_prev_idx = 0u;
  }
  __syncthreads();

  for (uint32_t sel = 0u; sel < keep; ++sel) {
    float best_v = -3.402823466e+38f;
    uint32_t best_i = 0xFFFFFFFFu;
    const bool has_prev = s_has_prev;
    const float prev_v = s_prev_score;
    const uint32_t prev_i = s_prev_idx;

    for (uint32_t i = tid; i < entries; i += blockDim.x) {
      const float v = scores[i];
      if (has_prev && (v > prev_v || (v == prev_v && i <= prev_i))) continue;
      if (v > best_v || (v == best_v && i < best_i)) {
        best_v = v;
        best_i = i;
      }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (uint32_t s = 128u; s > 0u; s >>= 1) {
      if (tid < s) {
        const float ov = s_val[tid + s];
        const uint32_t oi = s_idx[tid + s];
        const float cv = s_val[tid];
        const uint32_t ci = s_idx[tid];
        if (ov > cv || (ov == cv && oi < ci)) {
          s_val[tid] = ov;
          s_idx[tid] = oi;
        }
      }
      __syncthreads();
    }
    if (tid == 0u) {
      out_idx[sel] = s_idx[0];
      s_prev_score = s_val[0];
      s_prev_idx = s_idx[0];
      s_has_prev = true;
    }
    __syncthreads();
  }
}

} // namespace

bool launch_sparse_indexer_score_f32(const float* d_q,
                                     const float* d_keys,
                                     const float* d_head_weights,
                                     const float* d_key_scales,
                                     float* d_scores,
                                     uint32_t entries,
                                     uint32_t num_heads,
                                     uint32_t key_dim,
                                     bool relu,
                                     void* stream) noexcept {
  if (!d_q || !d_keys || !d_scores || entries == 0u || num_heads == 0u || key_dim == 0u) {
    return false;
  }
  constexpr int kWarps = 8;
  const dim3 grid((entries + kWarps - 1u) / kWarps);
  const dim3 block(kWarps * 32u);
  sparse_indexer_score_kernel<kWarps><<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
      d_q, d_keys, d_head_weights, d_key_scales, d_scores, entries, num_heads, key_dim, relu);
  return (cudaGetLastError() == cudaSuccess);
}

bool launch_sparse_indexer_topk_f32(const float* d_scores,
                                    uint32_t entries,
                                    uint32_t top_k,
                                    uint32_t* d_out_idx,
                                    uint32_t* d_out_count,
                                    void* stream) noexcept {
  if (!d_scores || !d_out_idx || entries == 0u || top_k == 0u) {
    return false;
  }
  sparse_indexer_topk_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_scores, entries, top_k, d_out_idx, d_out_count);
  return (cudaGetLastError() == cudaSuccess);
}

#endif // FELSIC_KERNELS_CUDA

} // namespace felsic::kernels
