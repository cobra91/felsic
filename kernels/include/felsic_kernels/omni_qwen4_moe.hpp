// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

namespace felsic::kernels {

#ifdef FELSIC_KERNELS_CUDA

// Fused grouped MoE gate + up + SwiGLU for Qwen4 / Agnes 3.1 Flash (ZERO CPU sync!).
// Reads top_k active expert IDs directly from d_topk_idx on GPU, caches x[0..hidden-1] in SMEM,
// computes silu(gate[e, row] . x) * (up[e, row] . x) in ONE kernel launch.
// Supported ggml_types: 8 (Q8_0), 12 (Q4_K), 21 (IQ3_S), 23 (IQ4_XS).
int launch_qwen4_grouped_moe_gate_up_swiglu_f32(uint32_t gate_type,
                                                const uint8_t* d_gate_base,
                                                uint64_t gate_expert_bytes,
                                                uint32_t up_type,
                                                const uint8_t* d_up_base,
                                                uint64_t up_expert_bytes,
                                                const int32_t* d_topk_idx,
                                                uint32_t num_experts,
                                                uint32_t top_k,
                                                const float* d_x,
                                                float* d_act,
                                                uint32_t hidden,
                                                uint32_t inter,
                                                void* stream = nullptr) noexcept;

// Fused grouped MoE down + weighted sum for Qwen4 / Agnes 3.1 Flash (ZERO CPU sync!).
// Reads top_k active expert IDs and weights directly from d_topk_idx / d_topk_w on GPU,
// writes final sum_{k=0..top_k-1} w[k] * (down[eid[k], row] . act[k]) directly to d_out[row].
// Supported ggml_types: 8 (Q8_0), 12 (Q4_K), 21 (IQ3_S), 23 (IQ4_XS).
int launch_qwen4_grouped_moe_down_sum_f32(uint32_t down_type,
                                          const uint8_t* d_down_base,
                                          uint64_t down_expert_bytes,
                                          const int32_t* d_topk_idx,
                                          const float* d_topk_w,
                                          uint32_t num_experts,
                                          uint32_t top_k,
                                          const float* d_act,
                                          float* d_out,
                                          uint32_t hidden,
                                          uint32_t inter,
                                          void* stream = nullptr) noexcept;

// Indirect-pointer variants for mono-GPU zero-copy MoE (reads per-expert device pointers from
// d_gate_ptrs[k] / d_up_ptrs[k] / d_down_ptrs[k] produced by mono_moe_route_split_kernel).
// 100% CUDA-Graph capturable, zero host sync, supports Q8_0 / Q4_K / IQ3_S / IQ4_XS.
// Optional miss_mask/up_miss_mask/filter_mode enables true hits // misses overlap across streams:
//   filter_mode == 0: process all experts (default)
//   filter_mode == 1: process hits only   (miss_mask[k] == nullptr && up_miss_mask[k] == nullptr)
//   filter_mode == 2: process misses only (miss_mask[k] != nullptr || up_miss_mask[k] != nullptr)
int launch_qwen4_grouped_moe_gate_up_swiglu_indirect_f32(uint32_t gate_type,
                                                         const uint8_t* const* d_gate_ptrs,
                                                         uint32_t up_type,
                                                         const uint8_t* const* d_up_ptrs,
                                                         uint32_t top_k,
                                                         const float* d_x,
                                                         float* d_act,
                                                         uint32_t hidden,
                                                         uint32_t inter,
                                                         void* stream = nullptr,
                                                         const uint8_t* const* d_miss_mask = nullptr,
                                                         const uint8_t* const* d_up_miss_mask = nullptr,
                                                         int32_t filter_mode = 0) noexcept;

int launch_qwen4_grouped_moe_down_sum_indirect_f32(uint32_t down_type,
                                                   const uint8_t* const* d_down_ptrs,
                                                   const float* d_topk_w,
                                                   uint32_t top_k,
                                                   const float* d_act,
                                                   float* d_out,
                                                   uint32_t hidden,
                                                   uint32_t inter,
                                                   void* stream = nullptr) noexcept;

// Batched M-token indirect MoE kernels (ONE launch for all M tokens x top_k experts!).
// Used by DFlash2 speculative verify to saturate all SMs and eliminate (M-1)*2*48 kernel launches.
int launch_qwen4_grouped_moe_gate_up_swiglu_indirect_batch_f32(uint32_t gate_type,
                                                               const uint8_t* const* d_gate_ptrs,
                                                               uint32_t up_type,
                                                               const uint8_t* const* d_up_ptrs,
                                                               uint32_t m_tokens,
                                                               uint32_t top_k,
                                                               const float* d_x,
                                                               float* d_act,
                                                               uint32_t hidden,
                                                               uint32_t inter,
                                                               void* stream = nullptr) noexcept;

int launch_qwen4_grouped_moe_down_sum_indirect_batch_f32(uint32_t down_type,
                                                         const uint8_t* const* d_down_ptrs,
                                                         const float* d_topk_w,
                                                         uint32_t m_tokens,
                                                         uint32_t top_k,
                                                         const float* d_act,
                                                         float* d_out,
                                                         uint32_t hidden,
                                                         uint32_t inter,
                                                         void* stream = nullptr) noexcept;

// Builds a CSR expert block list on GPU for up to 512+ tokens:
//   d_offsets[0..num_experts]: start/end index per expert
//   d_tokens[0..m_tokens*top_k-1]: token index for each grouped entry
//   d_weights[0..m_tokens*top_k-1]: routing weight for each grouped entry
int launch_qwen4_moe_block_list_build(const int32_t* d_topk_idx,
                                      const float* d_topk_w,
                                      uint32_t num_experts,
                                      uint32_t m_tokens,
                                      uint32_t top_k,
                                      uint32_t* d_counts,
                                      uint32_t* d_offsets,
                                      uint32_t* d_cursors,
                                      uint32_t* d_tokens,
                                      float* d_weights,
                                      void* stream = nullptr) noexcept;

// CSR-grouped indirect MoE for arbitrary batch sizes (e.g. M=64 IMMA prefill).
// Reads each active expert's weight matrix ONCE per chunk of up to 8 tokens sharing that expert.
// d_gate_ptrs_e / d_up_ptrs_e / d_down_ptrs_e are indexed by expert ID [0..num_experts-1] (nullptr = inactive).
int launch_qwen4_grouped_moe_gate_up_swiglu_csr_f32(uint32_t gate_type,
                                                    const uint8_t* const* d_gate_ptrs_e,
                                                    uint32_t up_type,
                                                    const uint8_t* const* d_up_ptrs_e,
                                                    const uint32_t* d_offsets,
                                                    const uint32_t* d_tokens,
                                                    uint32_t num_experts,
                                                    const float* d_x,
                                                    float* d_act_csr,
                                                    uint32_t hidden,
                                                    uint32_t inter,
                                                    void* stream = nullptr) noexcept;

int launch_qwen4_grouped_moe_down_sum_csr_f32(uint32_t down_type,
                                              const uint8_t* const* d_down_ptrs_e,
                                              const uint32_t* d_offsets,
                                              const uint32_t* d_tokens,
                                              const float* d_weights,
                                              uint32_t num_experts,
                                              uint32_t m_tokens,
                                              const float* d_act_csr,
                                              float* d_out,
                                              uint32_t hidden,
                                              uint32_t inter,
                                              void* stream = nullptr) noexcept;

// Fast SMEM-cached multi-row Q8_0 GEMV using Strata-inspired __byte_perm IEEE-754 decoding.
int launch_q8_0_gemv_fast_f32(const uint8_t* d_w,
                              const float* d_x,
                              float* d_y,
                              uint32_t rows,
                              uint32_t cols,
                              void* stream = nullptr) noexcept;

// Fast SMEM-cached BF16 GEMV (uint4 8-weight coalesced loads, branchless bit-shift decode).
int launch_bf16_gemv_fast_f32(const uint8_t* d_w,
                              const float* d_x,
                              float* d_y,
                              uint32_t rows,
                              uint32_t cols,
                              void* stream = nullptr) noexcept;

// Fast SMEM-cached Q6_K GEMV (for output.weight LM head [248320 x 2048]).
int launch_q6k_gemv_fast_f32(const uint8_t* d_w,
                             const float* d_x,
                             float* d_y,
                             uint32_t rows,
                             uint32_t cols,
                             void* stream = nullptr) noexcept;

// Track A Fusion 1: Fused MoE front (router [256, H] F32 + shexp_gate_inp [1, H] F32 + sigmoid
// + shexp_gate [I, H] Q8_0 + shexp_up [I, H] Q8_0) in ONE kernel launch sharing x in SMEM.
int launch_qwen4_moe_front_fused_f32(const float* d_router_f32,
                                     const float* d_shexp_gate_inp_f32,
                                     const uint8_t* d_shexp_gate_q8,
                                     const uint8_t* d_shexp_up_q8,
                                     const float* d_x,
                                     float* d_router_logits,
                                     float* d_shexp_gate_out,
                                     float* d_ffn_gate,
                                     float* d_ffn_up,
                                     uint32_t num_experts,
                                     uint32_t hidden,
                                     uint32_t inter,
                                     void* stream = nullptr) noexcept;

// Track A Fusion 2: Fused shared-expert SwiGLU + down projection (Q8_0) in ONE launch.
int launch_qwen4_shexp_swiglu_down_f32(const uint8_t* d_shexp_down_q8,
                                       const float* d_ffn_gate,
                                       const float* d_ffn_up,
                                       float* d_y,
                                       uint32_t hidden,
                                       uint32_t inter,
                                       void* stream = nullptr) noexcept;

// Track A Fusion 3: Fused residual inject_add + per-stream RMSNorm in ONE launch (eliminates H round-trip).
int launch_hc_inject_add_and_norm_f32(float* d_H,
                                      const float* d_inject,
                                      const float* d_y,
                                      const float* d_y2,
                                      const float* d_y2_gate,
                                      const float* d_norm_w,
                                      float* d_N,
                                      uint32_t streams,
                                      uint32_t dim,
                                      float eps = 1e-6f,
                                      void* stream = nullptr) noexcept;

// Fused HC down projection (Q8_0, Q8_1 __dp4a) + SiLU low / 2*sigmoid inject epilogue.
int launch_qwen4_hc_down_low_inject_q8_f32(const uint8_t* d_w_q8,
                                           const float* d_N,
                                           float* d_low,
                                           float* d_inject,
                                           uint32_t rank,
                                           uint32_t streams,
                                           uint32_t cols,
                                           void* stream = nullptr) noexcept;

// Fused HC up projection (Q8_0, Q8_1 __dp4a) + 4-stream sigmoid mix epilogue (eliminates up_out round-trip).
int launch_qwen4_hc_up_mix_q8_f32(const uint8_t* d_w_q8,
                                  const float* d_low,
                                  const float* d_N,
                                  float* d_x,
                                  uint32_t streams,
                                  uint32_t dim,
                                  uint32_t rank,
                                  void* stream = nullptr) noexcept;

// Fused Q8_0 multi-projection GEMV sharing x[cols] quantized once in SMEM (bit-exact with separate launches).
// Pair: e.g. GDN attn_qkv_gate [12288,2048] + ssm_beta_alpha [64,2048].
int launch_q8_0_gemv_pair_f32(const uint8_t* d_w0, uint32_t rows0, float* d_y0,
                              const uint8_t* d_w1, uint32_t rows1, float* d_y1,
                              const float* d_x, uint32_t cols,
                              void* stream = nullptr) noexcept;

// Triple: e.g. Full-Attn Q [8192,2048] + K [512,2048] + V [512,2048].
int launch_q8_0_gemv_triple_f32(const uint8_t* d_w0, uint32_t rows0, float* d_y0,
                                const uint8_t* d_w1, uint32_t rows1, float* d_y1,
                                const uint8_t* d_w2, uint32_t rows2, float* d_y2,
                                const float* d_x, uint32_t cols,
                                void* stream = nullptr) noexcept;

#endif

} // namespace felsic::kernels
