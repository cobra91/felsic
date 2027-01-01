// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

#include "felsic_kernels/quant_pack.hpp"

namespace felsic::kernels {

// CPU FP32 golden references for MLA decode, Sparse Indexer, and 4-stream Hyper-Connections.
// Absorbed MLA decode:
//   q_nope: [H, d_latent], q_rope: [H, d_rope]
//   kv_cache: [kv_capacity, d_latent + d_rope] (first d_latent = compressed latent, tail d_rope = RoPE key)
//   sinks (optional): [H] learned attention sink logits (initialized as log-mass sink)
//   positions (optional): [n_active] sparse token indices into kv_cache (if null, 0..n_active-1)
//   out: [H, d_latent]
void mla_decode_ref_f32(const float* q_nope,
                        const float* q_rope,
                        const float* kv_cache,
                        const float* sinks,
                        const int32_t* positions,
                        float* out,
                        uint32_t num_heads,
                        uint32_t n_active,
                        uint32_t kv_capacity,
                        uint32_t d_latent,
                        uint32_t d_rope,
                        float scale) noexcept;

// Lightning / DSA Sparse Indexer:
//   score[t, j] = sum_{h=0..H_idx-1} w[t, h] * ReLU(dot(q[t, h, :], k[j, :]))
void sparse_indexer_f16_ref(const uint16_t* q_f16,
                            const uint16_t* k_f16,
                            const float* head_weights,
                            float* out_scores,
                            uint32_t seq_len,
                            uint32_t kv_len,
                            uint32_t num_idx_heads,
                            uint32_t head_dim) noexcept;

// 4-stream Hyper-Connections (mHC / iHC) pre-mix & post-residual update:
//   Pre-mix:  x_in[t, d] = sum_{s=0..3} h_pre[t, s] * streams[t, s, d]
//   Post-mix: streams_out[t, s, d] = sum_{r=0..3} h_res[t, s, r] * streams[t, r, d] + h_post[t, s] * branch[t, d]
void hc4_pre_mix_ref_f32(const float* streams,
                         const float* h_pre,
                         float* out_x,
                         uint32_t num_tokens,
                         uint32_t dim) noexcept;

void hc4_post_residual_ref_f32(const float* streams,
                               const float* branch,
                               const float* h_res,
                               const float* h_post,
                               float* out_streams,
                               uint32_t num_tokens,
                               uint32_t dim) noexcept;

// Depth-Mix over N_depth layer outputs -> fused Q8_1 emission (Inkling):
//   y[t, d] = sum_{l=0..n_depth-1} softmax(logits[t])[l] * layers[l][t, d]  -> quantized to Q8_1
void depth_mix_q8_1_ref_f32(const float* const* layer_ptrs,
                            const float* mix_logits,
                            float* out_f32,
                            BlockQ8_1* out_q8_1,
                            uint32_t num_tokens,
                            uint32_t n_depth,
                            uint32_t dim) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// Absorbed MLA Split-KV Decode (supports d_latent=512 + d_rope=64, learned sinks, sparse positions[]).
// Scratch d_partial_out: [num_heads * num_splits * d_latent], d_partial_ml: [num_heads * num_splits * 2].
int launch_mla_decode_splitkv_f32(const float* d_q_nope,
                                  const float* d_q_rope,
                                  const float* d_kv_cache,
                                  const float* d_sinks,
                                  const int32_t* d_positions,
                                  float* d_partial_out,
                                  float* d_partial_ml,
                                  float* d_out,
                                  uint32_t num_heads,
                                  uint32_t n_active,
                                  uint32_t kv_capacity,
                                  uint32_t d_latent,
                                  uint32_t d_rope,
                                  float scale,
                                  uint32_t num_splits = 16,
                                  void* stream = nullptr) noexcept;

// Ampere sm_80+ Tensor-Core Lightning / DSA Sparse Indexer (mma.m16n8k16.f16, D = 128).
int launch_sparse_indexer_tc_f16(const uint16_t* d_q_f16,
                                 const uint16_t* d_k_f16,
                                 const float* d_head_weights,
                                 float* d_out_scores,
                                 uint32_t seq_len,
                                 uint32_t kv_len,
                                 uint32_t num_idx_heads,
                                 uint32_t head_dim,
                                 void* stream = nullptr) noexcept;

// 4-stream Hyper-Connections pre-mix & post-residual kernels (vectorized float4, 0B smem).
int launch_hc4_pre_mix_f32(const float* d_streams,
                           const float* d_h_pre,
                           float* d_out_x,
                           uint32_t num_tokens,
                           uint32_t dim,
                           void* stream = nullptr) noexcept;

int launch_hc4_post_residual_f32(const float* d_streams,
                                 const float* d_branch,
                                 const float* d_h_res,
                                 const float* d_h_post,
                                 float* d_out_streams,
                                 uint32_t num_tokens,
                                 uint32_t dim,
                                 void* stream = nullptr) noexcept;

// Fused Softmax Depth-Mix (up to 16 layers) -> optional FP32 + Q8_1 quant in one launch.
int launch_depth_mix_q8_1_f32(const float* const* d_layer_ptrs,
                              const float* d_mix_logits,
                              float* d_out_f32,
                              BlockQ8_1* d_out_q8_1,
                              uint32_t num_tokens,
                              uint32_t n_depth,
                              uint32_t dim,
                              void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
