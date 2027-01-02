// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).
#pragma once

#include <cstdint>

namespace felsic::kernels {

// CPU FP32 golden reference for sparse attention indexer scoring:
//   score[i] = scale[i] * sum_{h=0..H-1} w[h] * max(0, q[h] . k[i])   (or without max(0,.) when !relu)
void sparse_indexer_score_ref_f32(const float* q,
                                  const float* keys,
                                  const float* head_weights,
                                  const float* key_scales,
                                  float* out_scores,
                                  uint32_t entries,
                                  uint32_t num_heads,
                                  uint32_t key_dim,
                                  bool relu) noexcept;

#if defined(FELSIC_KERNELS_CUDA)

// GPU sparse indexer scoring kernel (one warp per key entry, float4 vectorized when key_dim % 4 == 0).
// head_weights and key_scales may be nullptr (defaults to 1.0f).
bool launch_sparse_indexer_score_f32(const float* d_q,
                                     const float* d_keys,
                                     const float* d_head_weights,
                                     const float* d_key_scales,
                                     float* d_scores,
                                     uint32_t entries,
                                     uint32_t num_heads,
                                     uint32_t key_dim,
                                     bool relu,
                                     void* stream = nullptr) noexcept;

// Exact top-k index selector over d_scores[entries] (higher score first; ties broken by lower index).
// Writes min(top_k, entries) selected indices to d_out_idx; pads remaining slots with 0xFFFFFFFFu.
bool launch_sparse_indexer_topk_f32(const float* d_scores,
                                    uint32_t entries,
                                    uint32_t top_k,
                                    uint32_t* d_out_idx,
                                    uint32_t* d_out_count,
                                    void* stream = nullptr) noexcept;

#endif // FELSIC_KERNELS_CUDA

} // namespace felsic::kernels
