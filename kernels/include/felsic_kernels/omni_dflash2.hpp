// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).
#pragma once

#include <cstdint>

namespace felsic::kernels {

#if defined(FELSIC_KERNELS_CUDA)

// DFlash2 2-tap group-16 dynamic depthwise convolution (in-place or out-of-place).
//   conv_base: [2048, 2, 2] FP32 laid out as [side=0..1][tap=0..1][dim=0..2047]
//   conv_proj: [M, 512] FP32 laid out as [side=0..1][tap=0..1][group=0..127] (group size = 16)
//   prev:      [dim] FP32 (token immediately preceding row 0; may be null -> zeros)
//   x:         [M, dim] FP32 input
//   out:       [M, dim] FP32 output (must not alias x)
//   side:      0 (input-side conv) or 1 (output-side conv)
int launch_dflash2_conv2_f32(const float* d_x,
                             const float* d_prev,
                             const float* d_conv_base,
                             const float* d_conv_proj,
                             float* d_out,
                             uint32_t m,
                             uint32_t dim,
                             uint32_t side,
                             void* stream = nullptr) noexcept;

// DFlash2 per-head RMSNorm + full 128D NEOX RoPE (base=10e6) for Q [M, 16, 128] & K [M, 2, 128].
// Optionally writes normalized+RoPE'd K and raw V into the FP16 ring KV cache (ring_size power of 2).
int launch_dflash2_qk_norm_rope_f32(float* d_q,
                                    float* d_k,
                                    const float* d_v,
                                    const float* d_q_norm,
                                    const float* d_k_norm,
                                    uint16_t* d_k_ring_f16,
                                    uint16_t* d_v_ring_f16,
                                    uint32_t start_pos,
                                    uint32_t m,
                                    uint32_t ring_size,
                                    float rope_freq_base = 10000000.0f,
                                    float rms_eps = 1e-6f,
                                    bool write_ring = true,
                                    void* stream = nullptr) noexcept;

// DFlash2 causal sliding-window GQA attention (16 Q heads / 2 KV heads, head_dim = 128).
// Each query row r in [0..m-1] at position (start_pos + r) attends to:
//   1. Context positions [max(0, start_pos + r - (window - 1)), start_pos - 1] in the FP16 ring cache.
//   2. Block-local positions [0..r] in d_k_block / d_v_block (FP32).
int launch_dflash2_attn_f32(const float* d_q_block,
                            const float* d_k_block,
                            const float* d_v_block,
                            const uint16_t* d_k_ring_f16,
                            const uint16_t* d_v_ring_f16,
                            float* d_out,
                            uint32_t start_pos,
                            uint32_t m,
                            uint32_t ring_size,
                            uint32_t window = 2048u,
                            void* stream = nullptr) noexcept;

// Device-pointer start_pos variants for zero-recapture CUDA Graph capture of DFlash2 draft().
int launch_dflash2_qk_norm_rope_dpos_f32(float* d_q,
                                         float* d_k,
                                         const float* d_v,
                                         const float* d_q_norm,
                                         const float* d_k_norm,
                                         uint16_t* d_k_ring_f16,
                                         uint16_t* d_v_ring_f16,
                                         const uint32_t* d_start_pos,
                                         uint32_t m,
                                         uint32_t ring_size,
                                         float rope_freq_base = 10000000.0f,
                                         float rms_eps = 1e-6f,
                                         bool write_ring = true,
                                         void* stream = nullptr) noexcept;

int launch_dflash2_attn_dpos_f32(const float* d_q_block,
                                 const float* d_k_block,
                                 const float* d_v_block,
                                 const uint16_t* d_k_ring_f16,
                                 const uint16_t* d_v_ring_f16,
                                 float* d_out,
                                 const uint32_t* d_start_pos,
                                 uint32_t m,
                                 uint32_t ring_size,
                                 uint32_t window = 2048u,
                                 void* stream = nullptr) noexcept;

// DFlash2 top-16 candidate extraction over shortlist logits [slots, vocab_listed].
// Deterministic lowest-index tie-break.
int launch_dflash2_topk16_f32(const float* d_logits,
                              uint32_t slots,
                              uint32_t vocab_listed,
                              int32_t* d_out_ids,
                              float* d_out_scores,
                              void* stream = nullptr) noexcept;

#endif // FELSIC_KERNELS_CUDA

} // namespace felsic::kernels
