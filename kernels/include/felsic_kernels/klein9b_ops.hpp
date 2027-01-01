// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

namespace felsic::kernels {

static constexpr uint32_t kQk40 = 32;

// Exact GGML Q4_0 wire block (18 bytes per 32 weights, little-endian).
#pragma pack(push, 1)
struct BlockQ4_0 {
  uint16_t d;           // FP16 scale
  uint8_t qs[kQk40 / 2];// 16 bytes (32 nibbles: low = 0..15, high = 16..31)
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

// CPU FP32 golden references
void q4_0_gemv_ref_f32(const BlockQ4_0* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept;

void q4_0_gemm_ref_f32(const BlockQ4_0* w, const float* x, float* y,
                       uint32_t m_tokens, uint32_t n_rows, uint32_t k_cols) noexcept;

void adaln_modulate_ref_f32(const float* x, const float* shift, const float* scale, float* y,
                            uint32_t rows, uint32_t dim, float eps = 1e-6f) noexcept;

void qk_rmsnorm_bf16scale_ref_f32(const float* x, const uint16_t* bf16_scale, float* y,
                                  uint32_t heads_total, uint32_t head_dim, float eps = 1e-6f) noexcept;

void rope_apply_ref_f32(const float* x, const float* cos_tab, const float* sin_tab, float* y,
                        uint32_t tokens, uint32_t heads, uint32_t head_dim) noexcept;

void swiglu_fused_ref_f32(const float* gate, const float* up, float* y, uint64_t count) noexcept;

void sdpa_noncausal_ref_f32(const float* q, const float* k, const float* v, float* out,
                            uint32_t seq_len, uint32_t heads, uint32_t head_dim,
                            float scale) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// Custom CUDA kernels for Klein 9B DiT (Source-Available — LICENSE-KERNELS).
int launch_q4_0_gemv_f32(const BlockQ4_0* d_w, const float* d_x, float* d_y,
                         uint32_t rows, uint32_t cols, void* stream = nullptr) noexcept;

int launch_q4_0_gemv_coalesced_f32(const BlockQ4_0* d_w, const float* d_x, float* d_y,
                                   uint32_t rows, uint32_t cols, void* stream = nullptr) noexcept;

// Batched Q4_0 DiT GEMM: x [M, K] row-major, w [N, K] Q4_0 blocks, y [M, N] row-major.
int launch_q4_0_gemm_f32(const BlockQ4_0* d_w, const float* d_x, float* d_y,
                         uint32_t m_tokens, uint32_t n_rows, uint32_t k_cols,
                         void* stream = nullptr) noexcept;

// Fused AdaLN modulation: x [rows, dim] row-major; shift [dim] and scale [dim] shared per channel.
int launch_adaln_modulate_f32(const float* d_x, const float* d_shift, const float* d_scale, float* d_y,
                              uint32_t rows, uint32_t dim, float eps = 1e-6f, void* stream = nullptr) noexcept;

// QK-RMSNorm with BF16 scale: x [heads_total, head_dim] row-major; d_bf16_scale [head_dim] shared across heads.
int launch_qk_rmsnorm_bf16scale_f32(const float* d_x, const uint16_t* d_bf16_scale, float* d_y,
                                    uint32_t heads_total, uint32_t head_dim, float eps = 1e-6f,
                                    void* stream = nullptr) noexcept;

// RoPE apply: x, y [tokens, heads, head_dim] row-major; cos_tab, sin_tab [tokens, head_dim/2].
// Pairing convention: interleaved adjacent pairs (x[2*p], x[2*p+1]) rotated by (cos[p], sin[p]).
// Requires even head_dim > 0, heads > 0, and 1 <= tokens <= 65535 (blockIdx.y grid limit).
int launch_rope_apply_f32(const float* d_x, const float* d_cos_tab, const float* d_sin_tab, float* d_y,
                          uint32_t tokens, uint32_t heads, uint32_t head_dim, void* stream = nullptr) noexcept;

// Fused SwiGLU: y[i] = silu(gate[i]) * up[i] for i in [0, count).
// Uses float4 vectorized path when all pointers are 16-byte aligned and count % 4 == 0; otherwise scalar fallback.
// In-place aliasing (d_y == d_gate or d_y == d_up) is supported.
int launch_swiglu_fused_f32(const float* d_gate, const float* d_up, float* d_y,
                            uint64_t count, void* stream = nullptr) noexcept;

// Non-causal online-softmax SDPA: q, k, v, out in [seq_len, heads, head_dim] row-major layout.
// Requires 1 <= head_dim <= 128, non-zero seq_len and heads; d_out must not alias d_q/d_k/d_v.
int launch_sdpa_noncausal_f32(const float* d_q, const float* d_k, const float* d_v, float* d_out,
                              uint32_t seq_len, uint32_t heads, uint32_t head_dim,
                              float scale, void* stream = nullptr) noexcept;

// BF16 weight linear: y [m_tokens, n_rows] = x [m_tokens, k_cols] * W_bf16 [n_rows, k_cols]^T.
// Uses BF16 WMMA on Ampere+ for m_tokens >= 16, else warp-per-row FP32 accumulation.
int launch_bf16_gemm_f32(const uint16_t* d_w_bf16, const float* d_x, float* d_y,
                         uint32_t m_tokens, uint32_t n_rows, uint32_t k_cols,
                         void* stream = nullptr) noexcept;

// In-place gated residual add: d_dst[t * dim + c] += d_gate[c] * d_src[t * dim + c].
int launch_gated_residual_add_f32(float* d_dst, const float* d_src, const float* d_gate,
                                  uint32_t tokens, uint32_t dim, void* stream = nullptr) noexcept;

// Unpack Q, K, V slices from interleaved [tokens, src_stride] -> contiguous [tokens, dim].
int launch_qkv_unpack_f32(const float* d_src, float* d_q, float* d_k, float* d_v,
                          uint32_t tokens, uint32_t dim, uint32_t src_stride,
                          void* stream = nullptr) noexcept;

// Strided SwiGLU: d_out[t*out_stride + out_off + c] = silu(g) * u where g, u come from
// d_in[t*in_stride + in_off + c] and + mlp_dim.
int launch_strided_swiglu_f32(const float* d_in, float* d_out,
                              uint32_t tokens, uint32_t mlp_dim,
                              uint32_t in_stride, uint32_t in_off,
                              uint32_t out_stride, uint32_t out_off,
                              void* stream = nullptr) noexcept;

// Strided 2D row copy: d_dst[t*dst_stride + dst_off + c] = d_src[t*src_stride + src_off + c].
int launch_strided_copy_2d_f32(const float* d_src, float* d_dst,
                               uint32_t tokens, uint32_t cols,
                               uint32_t src_stride, uint32_t src_off,
                               uint32_t dst_stride, uint32_t dst_off,
                               void* stream = nullptr) noexcept;

// In-place SiLU activation: d_x[i] = d_x[i] / (1 + exp(-d_x[i])).
int launch_silu_inplace_f32(float* d_x, uint64_t count, void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
