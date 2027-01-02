// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).
#pragma once

#include <cstdint>

namespace felsic::kernels {

#if defined(FELSIC_KERNELS_CUDA)

// GPU-side router split for mono-GPU zero-copy MoE execution (100% CUDA-Graph capturable).
// Reads `d_topk_idx[top_k]` and resolves each pick against `d_res_table[num_experts]`:
//   - hit  -> d_out_ptrs[k] = d_res_table[eid], d_miss_src[k] = nullptr
//   - miss -> d_out_ptrs[k] = d_stage_base + k * expert_bytes, d_miss_src[k] = d_host_base + eid * expert_bytes
bool launch_mono_moe_route_split(const int32_t* d_topk_idx,
                                 const uint8_t* const* d_res_table,
                                 const uint8_t* d_host_base,
                                 uint8_t* d_stage_base,
                                 uint64_t expert_bytes,
                                 uint32_t num_experts,
                                 uint32_t top_k,
                                 const uint8_t** d_out_ptrs,
                                 const uint8_t** d_miss_src,
                                 void* stream = nullptr) noexcept;

// Vectorized 16-byte (uint4) zero-copy pull kernel from mapped pinned host memory into VRAM staging slots.
// Skips any rank k where d_miss_src[k] == nullptr (cache hit).
bool launch_mono_moe_pull_zero_copy(const uint8_t* const* d_miss_src,
                                    uint8_t* d_stage_base,
                                    uint64_t expert_bytes,
                                    uint32_t top_k,
                                    void* stream = nullptr) noexcept;

// Fused 3-matrix (gate, up, down) route_split in ONE launch (96 threads = 3 warps).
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
                                   void* stream = nullptr) noexcept;

// Fused 3-matrix (gate, up, down) vectorized uint4 zero-copy pull in ONE launch.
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
                                      void* stream = nullptr) noexcept;

// Cross-token deduplicated 3-matrix (gate, up, down) route_split for batched-M verify (total_picks = m * top_k <= 64).
// Reuses the first occurrence's VRAM or staging pointer for duplicate expert IDs and sets duplicate miss_src = nullptr,
// eliminating redundant zero-copy PCIe transfers across tokens in the same verify batch.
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
                                   void* stream = nullptr) noexcept;

#endif // FELSIC_KERNELS_CUDA

} // namespace felsic::kernels
