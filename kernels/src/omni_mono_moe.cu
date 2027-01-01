// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_mono_moe.hpp"

#if defined(FELSIC_KERNELS_CUDA)

#include <cuda_runtime.h>

namespace felsic::kernels {
namespace {

__global__ void mono_moe_route_split_kernel(const int32_t* __restrict__ topk_idx,
                                            const uint8_t* const* __restrict__ res_table,
                                            const uint8_t* __restrict__ host_base,
                                            uint8_t* __restrict__ stage_base,
                                            uint64_t expert_bytes,
                                            uint32_t num_experts,
                                            uint32_t top_k,
                                            const uint8_t** __restrict__ out_ptrs,
                                            const uint8_t** __restrict__ miss_src) {
  const uint32_t k = threadIdx.x;
  if (k >= top_k) return;
  int32_t eid = topk_idx[k];
  if (eid < 0) eid = 0;
  if (static_cast<uint32_t>(eid) >= num_experts) eid = static_cast<int32_t>(num_experts - 1u);

  const uint8_t* rp = res_table[eid];
  if (rp != nullptr) {
    out_ptrs[k] = rp;
    miss_src[k] = nullptr;
  } else {
    out_ptrs[k] = stage_base + static_cast<uint64_t>(k) * expert_bytes;
    miss_src[k] = host_base + static_cast<uint64_t>(eid) * expert_bytes;
  }
}

__global__ void mono_moe_pull_zero_copy_kernel(const uint8_t* const* __restrict__ miss_src,
                                               uint8_t* __restrict__ stage_base,
                                               uint64_t expert_bytes,
                                               uint32_t top_k) {
  const uint32_t k = blockIdx.y;
  if (k >= top_k) return;
  const uint8_t* src = miss_src[k];
  if (src == nullptr) return;

  uint8_t* dst = stage_base + static_cast<uint64_t>(k) * expert_bytes;
  const uint64_t vec_count = expert_bytes / 16ULL;
  const uint4* src4 = reinterpret_cast<const uint4*>(src);
  uint4* dst4 = reinterpret_cast<uint4*>(dst);

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t i = tid; i < vec_count; i += stride) {
    dst4[i] = src4[i];
  }
  const uint64_t rem_start = vec_count * 16ULL;
  for (uint64_t i = rem_start + tid; i < expert_bytes; i += stride) {
    dst[i] = src[i];
  }
}

} // namespace

bool launch_mono_moe_route_split(const int32_t* d_topk_idx,
                                 const uint8_t* const* d_res_table,
                                 const uint8_t* d_host_base,
                                 uint8_t* d_stage_base,
                                 uint64_t expert_bytes,
                                 uint32_t num_experts,
                                 uint32_t top_k,
                                 const uint8_t** d_out_ptrs,
                                 const uint8_t** d_miss_src,
                                 void* stream) noexcept {
  if (!d_topk_idx || !d_res_table || !d_host_base || !d_stage_base || !d_out_ptrs || !d_miss_src ||
      top_k == 0u || top_k > 64u || num_experts == 0u) {
    return false;
  }
  const cudaStream_t cs = static_cast<cudaStream_t>(stream);
  mono_moe_route_split_kernel<<<1, 32, 0, cs>>>(
      d_topk_idx, d_res_table, d_host_base, d_stage_base,
      expert_bytes, num_experts, top_k, d_out_ptrs, d_miss_src);
  return (cudaGetLastError() == cudaSuccess);
}

bool launch_mono_moe_pull_zero_copy(const uint8_t* const* d_miss_src,
                                    uint8_t* d_stage_base,
                                    uint64_t expert_bytes,
                                    uint32_t top_k,
                                    void* stream) noexcept {
  if (!d_miss_src || !d_stage_base || expert_bytes == 0ULL || top_k == 0u) {
    return false;
  }
  const cudaStream_t cs = static_cast<cudaStream_t>(stream);
  const dim3 block(256u);
  const uint32_t bx = static_cast<uint32_t>(
      ((expert_bytes / 16ULL) + 1023ULL) / 1024ULL);
  const uint32_t grid_x = (bx == 0u) ? 1u : (bx > 32u ? 32u : bx);
  const dim3 grid(grid_x, top_k);
  mono_moe_pull_zero_copy_kernel<<<grid, block, 0, cs>>>(
      d_miss_src, d_stage_base, expert_bytes, top_k);
  return (cudaGetLastError() == cudaSuccess);
}

} // namespace felsic::kernels

#endif // FELSIC_KERNELS_CUDA
