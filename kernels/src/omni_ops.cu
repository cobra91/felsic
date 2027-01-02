// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_ops.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

inline bool is_aligned_16(const void* p) noexcept {
  return (reinterpret_cast<std::uintptr_t>(p) & 15ULL) == 0ULL;
}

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

__device__ __forceinline__ void warp_argmax_det(float& v, int32_t& idx) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, v, offset);
    const int32_t oi = __shfl_down_sync(0xffffffffu, idx, offset);
    if (ov > v || (ov == v && oi < idx)) {
      v = ov;
      idx = oi;
    }
  }
}

// Single-pass register-cached float4 RMSNorm for 16B-aligned dim % 4 == 0 && dim <= 4096.
// Eliminates the second global read of x (alias-safe for d_x == d_y: no __ldg on x).
template <int MAX_V4>
__global__ void __launch_bounds__(256) rmsnorm_f32_vec4_cached_kernel(const float* x,
                                                                      const float* __restrict__ weight,
                                                                      float* y,
                                                                      uint32_t dim,
                                                                      float eps) {
  const uint32_t row = blockIdx.x;
  const uint32_t n4 = dim >> 2;
  const float4* xr4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * dim);
  const float4* w4 = reinterpret_cast<const float4*>(weight);
  float4* yr4 = reinterpret_cast<float4*>(y + static_cast<size_t>(row) * dim);

  float4 reg[MAX_V4];
  float local_ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < MAX_V4; ++k) {
    const uint32_t idx = static_cast<uint32_t>(k) * 256u + threadIdx.x;
    if (idx < n4) {
      const float4 v = xr4[idx];
      reg[k] = v;
      local_ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, local_ss))));
    }
  }

  local_ss = warp_reduce_sum(local_ss);
  __shared__ float smem[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) smem[warp] = local_ss;
  __syncthreads();

  if (warp == 0) {
    float total_ss = (lane < 8) ? smem[lane] : 0.0f;
    total_ss = warp_reduce_sum(total_ss);
    if (lane == 0) smem[0] = rsqrtf(total_ss / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv_rms = smem[0];

  #pragma unroll
  for (int k = 0; k < MAX_V4; ++k) {
    const uint32_t idx = static_cast<uint32_t>(k) * 256u + threadIdx.x;
    if (idx < n4) {
      const float4 w = __ldg(w4 + idx);
      const float4 v = reg[k];
      yr4[idx] = make_float4((v.x * inv_rms) * w.x,
                             (v.y * inv_rms) * w.y,
                             (v.z * inv_rms) * w.z,
                             (v.w * inv_rms) * w.w);
    }
  }
}

// Block-per-row generic RMSNorm fallback (arbitrary dim or unaligned pointers).
__global__ void rmsnorm_f32_kernel(const float* x,
                                   const float* __restrict__ weight,
                                   float* y,
                                   uint32_t dim,
                                   float eps) {
  const uint32_t row = blockIdx.x;
  const float* xr = x + static_cast<size_t>(row) * dim;
  float* yr = y + static_cast<size_t>(row) * dim;

  float local_ss = 0.0f;
  for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    const float v = xr[c];
    local_ss = fmaf(v, v, local_ss);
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
    yr[c] = xr[c] * inv_rms * __ldg(weight + c);
  }
}

// Vectorized SwiGLU (silu(gate) * up), 4 floats per thread when 16B-aligned.
template <bool ALIGNED16>
__global__ void __launch_bounds__(256) swiglu_f32_kernel(const float* gate,
                                                         const float* up,
                                                         float* y,
                                                         uint64_t n) {
  const uint64_t idx4 = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4ULL;
  if constexpr (ALIGNED16) {
    if (idx4 + 3ULL < n) {
      const float4 g = *reinterpret_cast<const float4*>(gate + idx4);
      const float4 u = *reinterpret_cast<const float4*>(up + idx4);
      float4 o;
      o.x = (g.x / (1.0f + __expf(-g.x))) * u.x;
      o.y = (g.y / (1.0f + __expf(-g.y))) * u.y;
      o.z = (g.z / (1.0f + __expf(-g.z))) * u.z;
      o.w = (g.w / (1.0f + __expf(-g.w))) * u.w;
      *reinterpret_cast<float4*>(y + idx4) = o;
      return;
    }
  }
  for (uint64_t i = idx4; i < n && i < idx4 + 4ULL; ++i) {
    const float g = gate[i];
    y[i] = (g / (1.0f + __expf(-g))) * up[i];
  }
}

// Fused MoE Softmax + Parallel Warp-Reduced Top-K Router (<= 256 experts, exact deterministic tie-break).
__global__ void __launch_bounds__(256) moe_topk_softmax_256_kernel(const float* __restrict__ logits,
                                                                   uint32_t num_experts,
                                                                   uint32_t top_k,
                                                                   int32_t* __restrict__ out_indices,
                                                                   float* __restrict__ out_weights) {
  const uint32_t tok = blockIdx.x;
  const float* row = logits + static_cast<size_t>(tok) * num_experts;
  const uint32_t tid = threadIdx.x;
  const int lane = static_cast<int>(tid & 31u);
  const int warp = static_cast<int>(tid >> 5);

  __shared__ float smem_v[8];
  __shared__ int32_t smem_i[8];
  __shared__ float s_max_v;
  __shared__ float s_inv_sum;
  __shared__ float s_inv_picked;
  __shared__ int32_t s_best_i;
  __shared__ float s_picked_w[32];
  __shared__ int32_t s_picked_i[32];

  // Step 1: Max across experts (keep logit in register; guard non-finite/-inf logits cleanly)
  const float raw_logit = (tid < num_experts) ? __ldg(row + tid) : -INFINITY;
  const float logit = isfinite(raw_logit) ? raw_logit : -INFINITY;
  float local_max = warp_reduce_max(logit);
  if (lane == 0) smem_v[warp] = local_max;
  __syncthreads();

  if (warp == 0) {
    float max_v = (lane < 8) ? smem_v[lane] : -INFINITY;
    max_v = warp_reduce_max(max_v);
    if (lane == 0) s_max_v = max_v;
  }
  __syncthreads();
  const float max_v = s_max_v;

  // Step 2: Exp + sum
  const float p = (tid < num_experts && isfinite(logit) && isfinite(max_v)) ? __expf(logit - max_v) : 0.0f;
  float sum = warp_reduce_sum(p);
  if (lane == 0) smem_v[warp] = sum;
  __syncthreads();

  if (warp == 0) {
    float total_sum = (lane < 8) ? smem_v[lane] : 0.0f;
    total_sum = warp_reduce_sum(total_sum);
    if (lane == 0) s_inv_sum = (total_sum > 0.0f && isfinite(total_sum)) ? (1.0f / total_sum) : 0.0f;
  }
  __syncthreads();

  // Step 3: Parallel block argmax across all 256 threads (register-resident my_p, exact lowest-idx tie-break!)
  const float scaled_p = p * s_inv_sum;
  float my_p = (tid < num_experts) ? (isfinite(scaled_p) ? scaled_p : 0.0f) : -2.0f;
  int32_t* idx_row = out_indices + static_cast<size_t>(tok) * top_k;
  float* w_row = out_weights + static_cast<size_t>(tok) * top_k;

  float picked_sum = 0.0f;
  const bool cache_in_smem = (top_k <= 32u);
  for (uint32_t k = 0; k < top_k; ++k) {
    float wv = my_p;
    int32_t wi = static_cast<int32_t>(tid);
    warp_argmax_det(wv, wi);
    if (lane == 0) {
      smem_v[warp] = wv;
      smem_i[warp] = wi;
    }
    __syncthreads();
    if (warp == 0) {
      float bv = (lane < 8) ? smem_v[lane] : -2.0f;
      int32_t bi = (lane < 8) ? smem_i[lane] : 0x7FFFFFFF;
      warp_argmax_det(bv, bi);
      if (lane == 0) {
        s_best_i = bi;
        if (cache_in_smem) {
          s_picked_w[k] = bv;
          s_picked_i[k] = bi;
        } else {
          idx_row[k] = bi;
          w_row[k] = bv;
        }
        picked_sum += bv;
      }
    }
    __syncthreads();
    if (static_cast<int32_t>(tid) == s_best_i) {
      my_p = -2.0f;
    }
  }

  if (tid == 0) {
    s_inv_picked = (picked_sum > 0.0f && isfinite(picked_sum)) ? (1.0f / picked_sum) : 1.0f;
  }
  __syncthreads();
  const float inv_picked = s_inv_picked;
  if (cache_in_smem) {
    if (tid < top_k) {
      idx_row[tid] = s_picked_i[tid];
      w_row[tid] = s_picked_w[tid] * inv_picked;
    }
  } else {
    for (uint32_t k = tid; k < top_k; k += 256u) {
      w_row[k] *= inv_picked;
    }
  }
}

} // namespace

int launch_rmsnorm_f32(const float* d_x, const float* d_weight, float* d_y,
                       uint32_t rows, uint32_t dim, float eps, void* stream) noexcept {
  if (!d_x || !d_weight || !d_y || rows == 0 || dim == 0) return static_cast<int>(cudaErrorInvalidValue);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const bool vec4_ok = ((dim & 3u) == 0u) && is_aligned_16(d_x) && is_aligned_16(d_weight) && is_aligned_16(d_y);
  if (vec4_ok && dim <= 1024u) {
    rmsnorm_f32_vec4_cached_kernel<1><<<rows, 256, 0, s>>>(d_x, d_weight, d_y, dim, eps);
  } else if (vec4_ok && dim <= 2048u) {
    rmsnorm_f32_vec4_cached_kernel<2><<<rows, 256, 0, s>>>(d_x, d_weight, d_y, dim, eps);
  } else if (vec4_ok && dim <= 4096u) {
    rmsnorm_f32_vec4_cached_kernel<4><<<rows, 256, 0, s>>>(d_x, d_weight, d_y, dim, eps);
  } else {
    rmsnorm_f32_kernel<<<rows, 256, 0, s>>>(d_x, d_weight, d_y, dim, eps);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_swiglu_f32(const float* d_gate, const float* d_up, float* d_y,
                      uint64_t n, void* stream) noexcept {
  if (!d_gate || !d_up || !d_y || n == 0) return static_cast<int>(cudaErrorInvalidValue);
  const int threads = 256;
  const uint64_t blocks = ((n + 3ULL) / 4ULL + threads - 1ULL) / threads;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (is_aligned_16(d_gate) && is_aligned_16(d_up) && is_aligned_16(d_y)) {
    swiglu_f32_kernel<true><<<static_cast<unsigned int>(blocks), threads, 0, s>>>(d_gate, d_up, d_y, n);
  } else {
    swiglu_f32_kernel<false><<<static_cast<unsigned int>(blocks), threads, 0, s>>>(d_gate, d_up, d_y, n);
  }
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
