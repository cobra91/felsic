// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

namespace felsic::kernels {

// CPU FP32 golden reference for GQA FlashAttention (FP16 inputs, optional causal + SWA + sigmoid gate).
// q: [seq_len, num_q_heads, head_dim] FP16; k, v: [kv_len, num_kv_heads, head_dim] FP16
// gate (optional): [seq_len, num_q_heads, head_dim] FP16; out: [seq_len, num_q_heads, head_dim] FP32
void flash_attn_gqa_f16_ref(const uint16_t* q_f16,
                            const uint16_t* k_f16,
                            const uint16_t* v_f16,
                            const uint16_t* gate_f16,
                            float* out_f32,
                            uint32_t seq_len,
                            uint32_t kv_len,
                            uint32_t past_len,
                            uint32_t num_q_heads,
                            uint32_t num_kv_heads,
                            uint32_t head_dim,
                            uint32_t swa_window = 0) noexcept;

// CPU FP32 golden reference for FP8 E4M3fn KV cache GQA Attention (per-head FP16 scales).
// k_fp8, v_fp8: [kv_len, num_kv_heads, head_dim] E4M3; k_sc, v_sc: [kv_len, num_kv_heads] FP16
// Optional tree_mask[t]: bit j (0..seq_len-1) enables attention from query t to suffix token (past_len + j).
void attn_gqa_fp8_ref(const uint16_t* q_f16,
                      const uint8_t* k_fp8,
                      const uint16_t* k_scales,
                      const uint8_t* v_fp8,
                      const uint16_t* v_scales,
                      const uint64_t* tree_mask,
                      float* out_f32,
                      uint32_t seq_len,
                      uint32_t kv_len,
                      uint32_t past_len,
                      uint32_t num_q_heads,
                      uint32_t num_kv_heads,
                      uint32_t head_dim,
                      uint32_t swa_window = 0) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// Ampere sm_80+ Tensor-Core GQA FlashAttention-2 Prefill (mma.m16n8k16.f16 + cp.async.cg 16B).
// Specialized for head_dim == 128 and head_dim == 256 (MiniCPM-o 5.5 16Q/2KV & Qwen3.5/4).
int launch_flash_attn_gqa_f16_tc(const uint16_t* d_q_f16,
                                 const uint16_t* d_k_f16,
                                 const uint16_t* d_v_f16,
                                 const uint16_t* d_gate_f16,
                                 float* d_out_f32,
                                 uint32_t seq_len,
                                 uint32_t kv_len,
                                 uint32_t past_len,
                                 uint32_t num_q_heads,
                                 uint32_t num_kv_heads,
                                 uint32_t head_dim,
                                 uint32_t swa_window = 0,
                                 void* stream = nullptr) noexcept;

// Ampere sm_80+ PVTC Tensor-Core FP8-KV Decode/Verify/Tree Attention (T = 1..16, D = 128 or 256).
// Decodes OCP FP8 E4M3 K and V on-the-fly in registers (zero LUT, exact 2^-8 fold into scale),
// computes BOTH Q*K^T and P*V on mma.m16n8k16.f16 with optional speculative tree_mask!
int launch_pvtc_attn_fp8_tc(const uint16_t* d_q_f16,
                            const uint8_t* d_k_fp8,
                            const uint16_t* d_k_scales,
                            const uint8_t* d_v_fp8,
                            const uint16_t* d_v_scales,
                            const uint64_t* d_tree_mask,
                            float* d_out_f32,
                            uint32_t seq_len,
                            uint32_t kv_len,
                            uint32_t past_len,
                            uint32_t num_q_heads,
                            uint32_t num_kv_heads,
                            uint32_t head_dim,
                            uint32_t swa_window = 0,
                            void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
