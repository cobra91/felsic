// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

namespace felsic::kernels {

// Speculative decoding tree descriptor (up to 64 draft nodes).
struct SpecTreeDesc {
  uint32_t num_nodes;          // <= 64 (node 0 = root)
  int32_t draft_tokens[64];    // proposed token id for each node
  int32_t parent[64];          // parent node index (-1 for root)
  int32_t depth[64];           // 0 for root, depth[parent]+1 otherwise
};

// CPU golden references.
int32_t sample_radix_gumbel_ref_f32(const float* logits,
                                    uint32_t vocab_size,
                                    float temperature,
                                    uint32_t top_k,
                                    float top_p,
                                    uint64_t seed,
                                    uint64_t step_pos) noexcept;

void apply_penalties_ref_f32(float* logits,
                             uint32_t vocab_size,
                             const int32_t* history_tokens,
                             uint32_t history_len,
                             float repeat_penalty,
                             float freq_penalty,
                             float presence_penalty) noexcept;

// Greedy root-to-leaf speculative tree acceptance reference.
// target_tokens[node]: target model's argmax token predicted FROM node `node`.
// Returns accepted path length (1..num_nodes) and writes accepted node indices & bonus token.
uint32_t spec_tree_accept_ref(const SpecTreeDesc& tree,
                              const int32_t* target_tokens,
                              int32_t* out_accepted_nodes,
                              int32_t* out_emitted_tokens) noexcept;

// Suffix n-gram lookup drafter reference (finds longest suffix match in token history).
uint32_t spec_suffix_lookup_ref(const int32_t* history,
                                uint32_t history_len,
                                uint32_t max_ngram,
                                uint32_t max_draft,
                                int32_t* out_draft) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// 3-Pass Radix Top-K / Top-P + Gumbel-Max Batch-Invariant GPU Sampler (CUDA-Graph safe, arbitrary V).
// Guarantees identical draw independent of block/thread scheduling via pure splitmix64(seed, step_pos, tok).
int launch_sample_radix_gumbel_f32(const float* d_logits,
                                   uint32_t vocab_size,
                                   float temperature,
                                   uint32_t top_k,
                                   float top_p,
                                   uint64_t seed,
                                   uint64_t step_pos,
                                   int32_t* d_out_token,
                                   void* stream = nullptr) noexcept;

// Fast GPU repeat / frequency / presence penalty application (in-place on d_logits).
int launch_apply_penalties_f32(float* d_logits,
                               uint32_t vocab_size,
                               const int32_t* d_history_tokens,
                               uint32_t history_len,
                               float repeat_penalty,
                               float freq_penalty,
                               float presence_penalty,
                               void* stream = nullptr) noexcept;

// Device-side speculative tree acceptance (single-CTA CUDA-Graph safe, zero CPU sync).
int launch_spec_tree_accept(const SpecTreeDesc* d_tree,
                            const int32_t* d_target_tokens,
                            int32_t* d_out_accepted_nodes,
                            int32_t* d_out_emitted_tokens,
                            uint32_t* d_out_accepted_len,
                            void* stream = nullptr) noexcept;

// In-place depth-ordered KV cache compaction for accepted speculative tree path (zero scratch!).
// kv_buf: [kv_capacity, row_elems] uint16; compacts tree slots [past_len + accepted_nodes[i]] -> [past_len + i].
int launch_spec_tree_compact_kv_f16(uint16_t* d_kv_buf,
                                    const int32_t* d_accepted_nodes,
                                    const uint32_t* d_accepted_len,
                                    uint32_t past_len,
                                    uint32_t row_elems,
                                    void* stream = nullptr) noexcept;

// GPU parallel n-gram suffix lookup drafter (scans history in parallel, picks most recent longest match).
int launch_spec_suffix_lookup(const int32_t* d_history,
                              uint32_t history_len,
                              uint32_t max_ngram,
                              uint32_t max_draft,
                              int32_t* d_out_draft,
                              uint32_t* d_out_draft_len,
                              void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
