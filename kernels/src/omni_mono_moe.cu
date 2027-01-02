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

__global__ void mono_moe_route_split_3_kernel(const int32_t* __restrict__ topk_idx,
                                              const uint8_t* const* __restrict__ res_g,
                                              const uint8_t* const* __restrict__ res_u,
                                              const uint8_t* const* __restrict__ res_d,
                                              const uint8_t* __restrict__ host_g,
                                              const uint8_t* __restrict__ host_u,
                                              const uint8_t* __restrict__ host_d,
                                              uint8_t* __restrict__ stage_g,
                                              uint8_t* __restrict__ stage_u,
                                              uint8_t* __restrict__ stage_d,
                                              uint64_t bytes_g,
                                              uint64_t bytes_u,
                                              uint64_t bytes_d,
                                              uint32_t num_experts,
                                              uint32_t top_k,
                                              const uint8_t** __restrict__ out_ptrs24,
                                              const uint8_t** __restrict__ miss_g,
                                              const uint8_t** __restrict__ miss_u,
                                              const uint8_t** __restrict__ miss_d) {
  const uint32_t m = threadIdx.x >> 5;   // 0=gate, 1=up, 2=down
  const uint32_t k = threadIdx.x & 31u;
  if (m >= 3u || k >= top_k) return;
  int32_t eid = topk_idx[k];
  if (eid < 0) eid = 0;
  if (static_cast<uint32_t>(eid) >= num_experts) eid = static_cast<int32_t>(num_experts - 1u);

  const uint8_t* const* res = (m == 0u) ? res_g : (m == 1u ? res_u : res_d);
  const uint8_t* host = (m == 0u) ? host_g : (m == 1u ? host_u : host_d);
  uint8_t* stage = (m == 0u) ? stage_g : (m == 1u ? stage_u : stage_d);
  const uint64_t ebytes = (m == 0u) ? bytes_g : (m == 1u ? bytes_u : bytes_d);
  const uint8_t** miss = (m == 0u) ? miss_g : (m == 1u ? miss_u : miss_d);

  const uint8_t* rp = res[eid];
  if (rp != nullptr) {
    out_ptrs24[m * top_k + k] = rp;
    miss[k] = nullptr;
  } else {
    out_ptrs24[m * top_k + k] = stage + static_cast<uint64_t>(k) * ebytes;
    miss[k] = host + static_cast<uint64_t>(eid) * ebytes;
  }
}

__global__ void mono_moe_pull_zero_copy_3_kernel(const uint8_t* const* __restrict__ miss_g,
                                                 const uint8_t* const* __restrict__ miss_u,
                                                 const uint8_t* const* __restrict__ miss_d,
                                                 uint8_t* __restrict__ stage_g,
                                                 uint8_t* __restrict__ stage_u,
                                                 uint8_t* __restrict__ stage_d,
                                                 uint64_t bytes_g,
                                                 uint64_t bytes_u,
                                                 uint64_t bytes_d,
                                                 uint32_t top_k) {
  const uint32_t m = blockIdx.z;
  const uint32_t k = blockIdx.y;
  if (m >= 3u || k >= top_k) return;

  const uint8_t* const* miss = (m == 0u) ? miss_g : (m == 1u ? miss_u : miss_d);
  const uint8_t* src = miss[k];
  if (src == nullptr) return;

  uint8_t* stage = (m == 0u) ? stage_g : (m == 1u ? stage_u : stage_d);
  const uint64_t ebytes = (m == 0u) ? bytes_g : (m == 1u ? bytes_u : bytes_d);
  uint8_t* dst = stage + static_cast<uint64_t>(k) * ebytes;
  const uint64_t vec_count = ebytes / 16ULL;
  const uint4* src4 = reinterpret_cast<const uint4*>(src);
  uint4* dst4 = reinterpret_cast<uint4*>(dst);

  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  for (uint64_t i = tid; i < vec_count; i += stride) {
    dst4[i] = src4[i];
  }
  const uint64_t rem_start = vec_count * 16ULL;
  for (uint64_t i = rem_start + tid; i < ebytes; i += stride) {
    dst[i] = src[i];
  }
}

__global__ void mono_moe_route_dedup_3_kernel(const int32_t* __restrict__ topk_idx,
                                              const uint8_t* const* __restrict__ res_g,
                                              const uint8_t* const* __restrict__ res_u,
                                              const uint8_t* const* __restrict__ res_d,
                                              const uint8_t* __restrict__ host_g,
                                              const uint8_t* __restrict__ host_u,
                                              const uint8_t* __restrict__ host_d,
                                              uint8_t* __restrict__ stage_g,
                                              uint8_t* __restrict__ stage_u,
                                              uint8_t* __restrict__ stage_d,
                                              uint64_t bytes_g,
                                              uint64_t bytes_u,
                                              uint64_t bytes_d,
                                              uint32_t num_experts,
                                              uint32_t total_picks,
                                              const uint8_t** __restrict__ out_g,
                                              const uint8_t** __restrict__ out_u,
                                              const uint8_t** __restrict__ out_d,
                                              const uint8_t** __restrict__ miss_g,
                                              const uint8_t** __restrict__ miss_u,
                                              const uint8_t** __restrict__ miss_d) {
  __shared__ int32_t s_eids[64];
  const uint32_t m = blockIdx.x; // 0=gate, 1=up, 2=down
  const uint32_t p = threadIdx.x;
  if (p < total_picks) {
    int32_t eid = topk_idx[p];
    if (eid < 0) eid = 0;
    if (static_cast<uint32_t>(eid) >= num_experts) eid = static_cast<int32_t>(num_experts - 1u);
    s_eids[p] = eid;
  }
  __syncthreads();
  if (p >= total_picks) return;

  const int32_t eid = s_eids[p];
  uint32_t first = p;
  for (uint32_t q = 0u; q < p; ++q) {
    if (s_eids[q] == eid) {
      first = q;
      break;
    }
  }

  const uint8_t* const* res = (m == 0u) ? res_g : (m == 1u ? res_u : res_d);
  const uint8_t* host = (m == 0u) ? host_g : (m == 1u ? host_u : host_d);
  uint8_t* stage = (m == 0u) ? stage_g : (m == 1u ? stage_u : stage_d);
  const uint64_t ebytes = (m == 0u) ? bytes_g : (m == 1u ? bytes_u : bytes_d);
  const uint8_t** out = (m == 0u) ? out_g : (m == 1u ? out_u : out_d);
  const uint8_t** miss = (m == 0u) ? miss_g : (m == 1u ? miss_u : miss_d);

  const uint8_t* rp = res[eid];
  if (rp != nullptr) {
    out[p] = rp;
    miss[p] = nullptr;
  } else if (first < p) {
    out[p] = stage + static_cast<uint64_t>(first) * ebytes;
    miss[p] = nullptr;
  } else {
    out[p] = stage + static_cast<uint64_t>(p) * ebytes;
    miss[p] = host + static_cast<uint64_t>(eid) * ebytes;
  }
}

__global__ void mono_moe_route_by_eid_3_kernel(const uint32_t* __restrict__ offsets,
                                               const uint8_t* const* __restrict__ res_g,
                                               const uint8_t* const* __restrict__ res_u,
                                               const uint8_t* const* __restrict__ res_d,
                                               const uint8_t* __restrict__ host_g,
                                               const uint8_t* __restrict__ host_u,
                                               const uint8_t* __restrict__ host_d,
                                               uint8_t* __restrict__ stage_g,
                                               uint8_t* __restrict__ stage_u,
                                               uint8_t* __restrict__ stage_d,
                                               uint64_t bytes_g,
                                               uint64_t bytes_u,
                                               uint64_t bytes_d,
                                               uint32_t num_experts,
                                               uint32_t stage_slots,
                                               uint32_t* __restrict__ miss_counter,
                                               const uint8_t** __restrict__ out_g,
                                               const uint8_t** __restrict__ out_u,
                                               const uint8_t** __restrict__ out_d,
                                               const uint8_t** __restrict__ miss_g,
                                               const uint8_t** __restrict__ miss_u,
                                               const uint8_t** __restrict__ miss_d) {
  const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= num_experts) return;

  if (offsets[e] == offsets[e + 1u]) {
    out_g[e] = nullptr;
    out_u[e] = nullptr;
    out_d[e] = nullptr;
    return;
  }

  const uint8_t* rg = res_g[e];
  const uint8_t* ru = res_u[e];
  const uint8_t* rd = res_d[e];
  const uint8_t* hg = host_g + static_cast<uint64_t>(e) * bytes_g;
  const uint8_t* hu = host_u + static_cast<uint64_t>(e) * bytes_u;
  const uint8_t* hd = host_d + static_cast<uint64_t>(e) * bytes_d;

  if (rg != nullptr && ru != nullptr && rd != nullptr) {
    out_g[e] = rg;
    out_u[e] = ru;
    out_d[e] = rd;
    return;
  }

  const uint32_t slot = atomicAdd(miss_counter, 1u);
  if (slot < stage_slots) {
    if (rg != nullptr) {
      out_g[e] = rg;
      miss_g[slot] = nullptr;
    } else {
      out_g[e] = stage_g + static_cast<uint64_t>(slot) * bytes_g;
      miss_g[slot] = hg;
    }
    if (ru != nullptr) {
      out_u[e] = ru;
      miss_u[slot] = nullptr;
    } else {
      out_u[e] = stage_u + static_cast<uint64_t>(slot) * bytes_u;
      miss_u[slot] = hu;
    }
    if (rd != nullptr) {
      out_d[e] = rd;
      miss_d[slot] = nullptr;
    } else {
      out_d[e] = stage_d + static_cast<uint64_t>(slot) * bytes_d;
      miss_d[slot] = hd;
    }
  } else {
    // Stage full: read missing matrices directly over mapped zero-copy PCIe (zero overflow!).
    out_g[e] = (rg != nullptr) ? rg : hg;
    out_u[e] = (ru != nullptr) ? ru : hu;
    out_d[e] = (rd != nullptr) ? rd : hd;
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

bool launch_mono_moe_route_split_3(const int32_t* d_topk_idx,
                                   const uint8_t* const* d_res_g,
                                   const uint8_t* const* d_res_u,
                                   const uint8_t* const* d_res_d,
                                   const uint8_t* d_host_g,
                                   const uint8_t* d_host_u,
                                   const uint8_t* d_host_d,
                                   uint8_t* d_stage_g,
                                   uint8_t* d_stage_u,
                                   uint8_t* d_stage_d,
                                   uint64_t bytes_g,
                                   uint64_t bytes_u,
                                   uint64_t bytes_d,
                                   uint32_t num_experts,
                                   uint32_t top_k,
                                   const uint8_t** d_out_ptrs24,
                                   const uint8_t** d_miss_src_g,
                                   const uint8_t** d_miss_src_u,
                                   const uint8_t** d_miss_src_d,
                                   void* stream) noexcept {
  if (!d_topk_idx || !d_res_g || !d_res_u || !d_res_d ||
      !d_host_g || !d_host_u || !d_host_d ||
      !d_stage_g || !d_stage_u || !d_stage_d ||
      !d_out_ptrs24 || !d_miss_src_g || !d_miss_src_u || !d_miss_src_d ||
      top_k == 0u || top_k > 32u || num_experts == 0u) {
    return false;
  }
  const cudaStream_t cs = static_cast<cudaStream_t>(stream);
  mono_moe_route_split_3_kernel<<<1, 96, 0, cs>>>(
      d_topk_idx, d_res_g, d_res_u, d_res_d,
      d_host_g, d_host_u, d_host_d,
      d_stage_g, d_stage_u, d_stage_d,
      bytes_g, bytes_u, bytes_d,
      num_experts, top_k, d_out_ptrs24,
      d_miss_src_g, d_miss_src_u, d_miss_src_d);
  return (cudaGetLastError() == cudaSuccess);
}

bool launch_mono_moe_pull_zero_copy_3(const uint8_t* const* d_miss_src_g,
                                      const uint8_t* const* d_miss_src_u,
                                      const uint8_t* const* d_miss_src_d,
                                      uint8_t* d_stage_g,
                                      uint8_t* d_stage_u,
                                      uint8_t* d_stage_d,
                                      uint64_t bytes_g,
                                      uint64_t bytes_u,
                                      uint64_t bytes_d,
                                      uint32_t top_k,
                                      void* stream) noexcept {
  if (!d_miss_src_g || !d_miss_src_u || !d_miss_src_d ||
      !d_stage_g || !d_stage_u || !d_stage_d ||
      top_k == 0u) {
    return false;
  }
  const uint64_t max_b = (bytes_g > bytes_u ? (bytes_g > bytes_d ? bytes_g : bytes_d) : (bytes_u > bytes_d ? bytes_u : bytes_d));
  if (max_b == 0ULL) return false;
  const cudaStream_t cs = static_cast<cudaStream_t>(stream);
  const dim3 block(256u);
  const uint32_t bx = static_cast<uint32_t>(((max_b / 16ULL) + 1023ULL) / 1024ULL);
  const uint32_t grid_x = (bx == 0u) ? 1u : (bx > 32u ? 32u : bx);
  const dim3 grid(grid_x, top_k, 3u);
  mono_moe_pull_zero_copy_3_kernel<<<grid, block, 0, cs>>>(
      d_miss_src_g, d_miss_src_u, d_miss_src_d,
      d_stage_g, d_stage_u, d_stage_d,
      bytes_g, bytes_u, bytes_d, top_k);
  return (cudaGetLastError() == cudaSuccess);
}

bool launch_mono_moe_route_dedup_3(const int32_t* d_topk_idx,
                                   const uint8_t* const* d_res_g,
                                   const uint8_t* const* d_res_u,
                                   const uint8_t* const* d_res_d,
                                   const uint8_t* d_host_g,
                                   const uint8_t* d_host_u,
                                   const uint8_t* d_host_d,
                                   uint8_t* d_stage_g,
                                   uint8_t* d_stage_u,
                                   uint8_t* d_stage_d,
                                   uint64_t bytes_g,
                                   uint64_t bytes_u,
                                   uint64_t bytes_d,
                                   uint32_t num_experts,
                                   uint32_t total_picks,
                                   const uint8_t** d_out_ptrs_g,
                                   const uint8_t** d_out_ptrs_u,
                                   const uint8_t** d_out_ptrs_d,
                                   const uint8_t** d_miss_src_g,
                                   const uint8_t** d_miss_src_u,
                                   const uint8_t** d_miss_src_d,
                                   void* stream) noexcept {
  if (!d_topk_idx || !d_res_g || !d_res_u || !d_res_d ||
      !d_host_g || !d_host_u || !d_host_d ||
      !d_stage_g || !d_stage_u || !d_stage_d ||
      !d_out_ptrs_g || !d_out_ptrs_u || !d_out_ptrs_d ||
      !d_miss_src_g || !d_miss_src_u || !d_miss_src_d ||
      total_picks == 0u || total_picks > 64u || num_experts == 0u) {
    return false;
  }
  const cudaStream_t cs = static_cast<cudaStream_t>(stream);
  mono_moe_route_dedup_3_kernel<<<3u, 64u, 0, cs>>>(
      d_topk_idx, d_res_g, d_res_u, d_res_d,
      d_host_g, d_host_u, d_host_d,
      d_stage_g, d_stage_u, d_stage_d,
      bytes_g, bytes_u, bytes_d,
      num_experts, total_picks,
      d_out_ptrs_g, d_out_ptrs_u, d_out_ptrs_d,
      d_miss_src_g, d_miss_src_u, d_miss_src_d);
  return (cudaGetLastError() == cudaSuccess);
}

bool launch_mono_moe_route_by_eid_3(const uint32_t* d_offsets,
                                    const uint8_t* const* d_res_g,
                                    const uint8_t* const* d_res_u,
                                    const uint8_t* const* d_res_d,
                                    const uint8_t* d_host_g,
                                    const uint8_t* d_host_u,
                                    const uint8_t* d_host_d,
                                    uint8_t* d_stage_g,
                                    uint8_t* d_stage_u,
                                    uint8_t* d_stage_d,
                                    uint64_t bytes_g,
                                    uint64_t bytes_u,
                                    uint64_t bytes_d,
                                    uint32_t num_experts,
                                    uint32_t stage_slots,
                                    uint32_t* d_miss_counter,
                                    const uint8_t** d_out_ptrs_g,
                                    const uint8_t** d_out_ptrs_u,
                                    const uint8_t** d_out_ptrs_d,
                                    const uint8_t** d_miss_src_g,
                                    const uint8_t** d_miss_src_u,
                                    const uint8_t** d_miss_src_d,
                                    void* stream) noexcept {
  if (!d_offsets || !d_res_g || !d_res_u || !d_res_d ||
      !d_host_g || !d_host_u || !d_host_d ||
      !d_stage_g || !d_stage_u || !d_stage_d ||
      !d_miss_counter ||
      !d_out_ptrs_g || !d_out_ptrs_u || !d_out_ptrs_d ||
      !d_miss_src_g || !d_miss_src_u || !d_miss_src_d ||
      num_experts == 0u || stage_slots == 0u) {
    return false;
  }
  const cudaStream_t cs = static_cast<cudaStream_t>(stream);
  cudaMemsetAsync(d_miss_counter, 0, sizeof(uint32_t), cs);
  const size_t miss_bytes = static_cast<size_t>(stage_slots) * sizeof(const uint8_t*);
  cudaMemsetAsync(d_miss_src_g, 0, miss_bytes, cs);
  cudaMemsetAsync(d_miss_src_u, 0, miss_bytes, cs);
  cudaMemsetAsync(d_miss_src_d, 0, miss_bytes, cs);
  const uint32_t blocks = (num_experts + 255u) / 256u;
  mono_moe_route_by_eid_3_kernel<<<blocks, 256u, 0, cs>>>(
      d_offsets, d_res_g, d_res_u, d_res_d,
      d_host_g, d_host_u, d_host_d,
      d_stage_g, d_stage_u, d_stage_d,
      bytes_g, bytes_u, bytes_d,
      num_experts, stage_slots, d_miss_counter,
      d_out_ptrs_g, d_out_ptrs_u, d_out_ptrs_d,
      d_miss_src_g, d_miss_src_u, d_miss_src_d);
  return (cudaGetLastError() == cudaSuccess);
}

__global__ void mono_moe_apply_ptr_patches_kernel(const uint8_t*** __restrict__ dsts,
                                                  const uint8_t* const* __restrict__ vals,
                                                  uint32_t count) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  *dsts[i] = vals[i];
}

bool launch_mono_moe_apply_ptr_patches(const uint8_t*** d_dsts,
                                       const uint8_t* const* d_vals,
                                       uint32_t count,
                                       void* stream) noexcept {
  if (!d_dsts || !d_vals || count == 0u) return false;
  const uint32_t blocks = (count + 255u) / 256u;
  mono_moe_apply_ptr_patches_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
      d_dsts, d_vals, count);
  return (cudaGetLastError() == cudaSuccess);
}

} // namespace felsic::kernels

#endif // FELSIC_KERNELS_CUDA
