// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

namespace felsic::kernels {

// CPU FP32 golden reference for RMSNorm: y = x * rsqrt(mean(x^2) + eps) * weight
void rmsnorm_ref_f32(const float* x, const float* weight, float* y,
                     uint32_t rows, uint32_t dim, float eps = 1e-6f) noexcept;

// CPU FP32 golden reference for fused SwiGLU: y = silu(gate) * up
void swiglu_ref_f32(const float* gate, const float* up, float* y,
                    uint64_t n) noexcept;

// CPU FP32 golden reference for MoE Top-K softmax router (e.g. 256 experts -> top-8).
void moe_topk_softmax_ref_f32(const float* logits, uint32_t num_tokens, uint32_t num_experts,
                              uint32_t top_k, int32_t* out_indices, float* out_weights) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// Custom CUDA kernels (Source-Available — LICENSE-KERNELS). Return 0 on success, CUDA error code otherwise.
int launch_rmsnorm_f32(const float* d_x, const float* d_weight, float* d_y,
                       uint32_t rows, uint32_t dim, float eps = 1e-6f, void* stream = nullptr) noexcept;

int launch_swiglu_f32(const float* d_gate, const float* d_up, float* d_y,
                      uint64_t n, void* stream = nullptr) noexcept;

int launch_moe_topk_softmax_f32(const float* d_logits, uint32_t num_tokens, uint32_t num_experts,
                                uint32_t top_k, int32_t* d_out_indices, float* d_out_weights,
                                void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
