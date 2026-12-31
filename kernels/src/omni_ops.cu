// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_ops.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

#include <cuda_runtime.h>

namespace felsic::kernels {

void rmsnorm_ref_f32(const float* x, const float* weight, float* y,
                     uint32_t rows, uint32_t dim, float eps) noexcept {
  for (uint32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* yr = y + static_cast<size_t>(r) * dim;
    double ss = 0.0;
    for (uint32_t c = 0; c < dim; ++c) {
      ss += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
    for (uint32_t c = 0; c < dim; ++c) {
      yr[c] = xr[c] * inv_rms * weight[c];
    }
  }
}

void swiglu_ref_f32(const float* gate, const float* up, float* y,
                    uint64_t n) noexcept {
  for (uint64_t i = 0; i < n; ++i) {
    const float g = gate[i];
    const float silu = g / (1.0f + std::exp(-g));
    y[i] = silu * up[i];
  }
}

void moe_topk_softmax_ref_f32(const float* logits, uint32_t num_tokens, uint32_t num_experts,
                              uint32_t top_k, int32_t* out_indices, float* out_weights) noexcept {
  for (uint32_t t = 0; t < num_tokens; ++t) {
    const float* row = logits + static_cast<size_t>(t) * num_experts;
    float max_v = -FLT_MAX;
    for (uint32_t e = 0; e < num_experts; ++e) {
      if (row[e] > max_v) max_v = row[e];
    }
    std::vector<float> probs(num_experts, 0.0f);
    double sum = 0.0;
    for (uint32_t e = 0; e < num_experts; ++e) {
      probs[e] = std::exp(row[e] - max_v);
      sum += static_cast<double>(probs[e]);
    }
    const float inv_sum = 1.0f / static_cast<float>(sum);
    for (uint32_t e = 0; e < num_experts; ++e) {
      probs[e] *= inv_sum;
    }

    std::vector<uint32_t> order(num_experts);
    for (uint32_t e = 0; e < num_experts; ++e) order[e] = e;
    std::partial_sort(order.begin(), order.begin() + std::min(top_k, num_experts), order.end(),
                      [&probs](uint32_t a, uint32_t b) {
                        if (probs[a] != probs[b]) return probs[a] > probs[b];
                        return a < b;
                      });

    const uint32_t k = std::min(top_k, num_experts);
    double renorm = 0.0;
    for (uint32_t i = 0; i < k; ++i) renorm += static_cast<double>(probs[order[i]]);
    const float inv_renorm = (renorm > 0.0) ? (1.0f / static_cast<float>(renorm)) : 1.0f;

    int32_t* idx_row = out_indices + static_cast<size_t>(t) * top_k;
    float* w_row = out_weights + static_cast<size_t>(t) * top_k;
    for (uint32_t i = 0; i < k; ++i) {
      idx_row[i] = static_cast<int32_t>(order[i]);
      w_row[i] = probs[order[i]] * inv_renorm;
    }
  }
}

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
  }
  return v;
}

// Block-per-row RMSNorm (handles hidden_size=2048 cleanly with warp + smem reduction).
__global__ void rmsnorm_f32_kernel(const float* __restrict__ x,
                                   const float* __restrict__ weight,
                                   float* __restrict__ y,
                                   uint32_t dim,
                                   float eps) {
  const uint32_t row = blockIdx.x;
  const float* xr = x + static_cast<size_t>(row) * dim;
  float* yr = y + static_cast<size_t>(row) * dim;

  float local_ss = 0.0f;
  for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    const float v = xr[c];
    local_ss += v * v;
  }

  local_ss = warp_reduce_sum(local_ss);
  __shared__ float smem[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = local_ss;
  __syncthreads();

  const int num_warps = (blockDim.x + 31) >> 5;
  float total_ss = (threadIdx.x < num_warps) ? smem[threadIdx.x] : 0.0f;
  if (warp == 0) {
    total_ss = warp_reduce_sum(total_ss);
    if (lane == 0) smem[0] = rsqrtf(total_ss / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv_rms = smem[0];

  for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    yr[c] = xr[c] * inv_rms * weight[c];
  }
}

// Vectorized SwiGLU (silu(gate) * up), 4 floats per thread when aligned.
__global__ void swiglu_f32_kernel(const float* __restrict__ gate,
                                  const float* __restrict__ up,
                                  float* __restrict__ y,
                                  uint64_t n) {
  const uint64_t idx4 = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4ULL;
  if (idx4 + 3ULL < n) {
    const float4 g = *reinterpret_cast<const float4*>(gate + idx4);
    const float4 u = *reinterpret_cast<const float4*>(up + idx4);
    float4 o;
    o.x = (g.x / (1.0f + __expf(-g.x))) * u.x;
    o.y = (g.y / (1.0f + __expf(-g.y))) * u.y;
    o.z = (g.z / (1.0f + __expf(-g.z))) * u.z;
    o.w = (g.w / (1.0f + __expf(-g.w))) * u.w;
    *reinterpret_cast<float4*>(y + idx4) = o;
  } else {
    for (uint64_t i = idx4; i < n && i < idx4 + 4ULL; ++i) {
      const float g = gate[i];
      y[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
  }
}

// Fused MoE Softmax + Top-K router for MiniCPM-o 5.5 (256 experts -> top-8, 1 block per token, 256 threads).
__global__ void moe_topk_softmax_256_kernel(const float* __restrict__ logits,
                                            uint32_t num_experts,
                                            uint32_t top_k,
                                            int32_t* __restrict__ out_indices,
                                            float* __restrict__ out_weights) {
  const uint32_t tok = blockIdx.x;
  const float* row = logits + static_cast<size_t>(tok) * num_experts;
  const uint32_t tid = threadIdx.x;

  // Step 1: Max across experts
  float local_max = (tid < num_experts) ? row[tid] : -FLT_MAX;
  local_max = warp_reduce_max(local_max);
  __shared__ float smem[32];
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) smem[warp] = local_max;
  __syncthreads();

  float max_v = (tid < 8) ? smem[tid] : -FLT_MAX;
  if (warp == 0) {
    max_v = warp_reduce_max(max_v);
    if (lane == 0) smem[0] = max_v;
  }
  __syncthreads();
  max_v = smem[0];

  // Step 2: Exp + sum
  __shared__ float probs[256];
  float p = (tid < num_experts) ? __expf(row[tid] - max_v) : 0.0f;
  float sum = warp_reduce_sum(p);
  if (lane == 0) smem[warp] = sum;
  __syncthreads();

  float total_sum = (tid < 8) ? smem[tid] : 0.0f;
  if (warp == 0) {
    total_sum = warp_reduce_sum(total_sum);
    if (lane == 0) smem[0] = 1.0f / total_sum;
  }
  __syncthreads();
  const float norm_p = p * smem[0];
  if (tid < 256) probs[tid] = (tid < num_experts) ? norm_p : -1.0f;
  __syncthreads();

  // Step 3: Exact iterative top-K selection (thread 0 for deterministic tie-breaking, K=8 is tiny)
  if (tid == 0) {
    int32_t* idx_row = out_indices + static_cast<size_t>(tok) * top_k;
    float* w_row = out_weights + static_cast<size_t>(tok) * top_k;
    float picked_sum = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
      float best_v = -2.0f;
      int32_t best_i = 0;
      for (uint32_t e = 0; e < num_experts; ++e) {
        if (probs[e] > best_v) {
          best_v = probs[e];
          best_i = static_cast<int32_t>(e);
        }
      }
      idx_row[k] = best_i;
      w_row[k] = best_v;
      picked_sum += best_v;
      probs[best_i] = -2.0f;
    }
    const float inv_picked = (picked_sum > 0.0f) ? (1.0f / picked_sum) : 1.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
      w_row[k] *= inv_picked;
    }
  }
}

} // namespace

int launch_rmsnorm_f32(const float* d_x, const float* d_weight, float* d_y,
                       uint32_t rows, uint32_t dim, float eps, void* stream) noexcept {
  if (!d_x || !d_weight || !d_y || rows == 0 || dim == 0) return static_cast<int>(cudaErrorInvalidValue);
  const int threads = 256;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  rmsnorm_f32_kernel<<<rows, threads, 0, s>>>(d_x, d_weight, d_y, dim, eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_swiglu_f32(const float* d_gate, const float* d_up, float* d_y,
                      uint64_t n, void* stream) noexcept {
  if (!d_gate || !d_up || !d_y || n == 0) return static_cast<int>(cudaErrorInvalidValue);
  const int threads = 256;
  const uint64_t blocks = ((n + 3ULL) / 4ULL + threads - 1ULL) / threads;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  swiglu_f32_kernel<<<static_cast<unsigned int>(blocks), threads, 0, s>>>(d_gate, d_up, d_y, n);
  return static_cast<int>(cudaGetLastError());
}

int launch_moe_topk_softmax_f32(const float* d_logits, uint32_t num_tokens, uint32_t num_experts,
                                uint32_t top_k, int32_t* d_out_indices, float* d_out_weights,
                                void* stream) noexcept {
  if (!d_logits || !d_out_indices || !d_out_weights || num_tokens == 0 ||
      num_experts == 0 || num_experts > 256 || top_k == 0 || top_k > num_experts) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  moe_topk_softmax_256_kernel<<<num_tokens, 256, 0, s>>>(d_logits, num_experts, top_k, d_out_indices, d_out_weights);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
