// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include "felsic_kernels/omni_kquant.hpp"

#include <cstdint>

namespace felsic::kernels {

// Exact GGML IQ2_XXS superblock wire layout (66 bytes per 256 weights, little-endian).
#pragma pack(push, 1)
struct BlockIQ2XXS {
  uint16_t d;           // 2 (IEEE 754 binary16 superblock scale)
  uint16_t qs[kQkK / 8];// 64 (8 groups x 4 uint16: aux0=4 grid idx, aux1=4x7-bit signs + 4-bit scale)
};
#pragma pack(pop)
static_assert(sizeof(BlockIQ2XXS) == 66, "BlockIQ2XXS must be 66 bytes");

// Exact GGML Q2_K superblock wire layout (84 bytes per 256 weights, little-endian).
#pragma pack(push, 1)
struct BlockQ2K {
  uint8_t scales[kQkK / 16]; // 16: low nibble = scale, high nibble = min
  uint8_t qs[kQkK / 4];      // 64: 2-bit quants (4 weights/byte)
  uint16_t d;                // 2 (IEEE 754 binary16)
  uint16_t dmin;             // 2 (IEEE 754 binary16)
};
#pragma pack(pop)
static_assert(sizeof(BlockQ2K) == 84, "BlockQ2K must be 84 bytes");

// CPU FP32 golden reference oracles for MiniMax-H3 operators.

// Linearly interpolates adaln_t_table [num_curves, table_len] (row-major) at t in [0, 1].
// Clamps t to [0, 1]. Produces out [num_curves].
void h3_adaln_table_interp_ref_f32(const float* table,
                                   uint32_t num_curves,
                                   uint32_t table_len,
                                   float t_norm,
                                   float* out) noexcept;

// RMSNorm with IEEE-754 binary16 scale weights: x, y [rows, dim] row-major, scale_f16 [dim].
void h3_rmsnorm_f16_ref_f32(const float* x,
                            const uint16_t* scale_f16,
                            float* y,
                            uint32_t rows,
                            uint32_t dim,
                            float eps = 1e-6f) noexcept;

// LayerNorm with IEEE-754 F16 scale and optional bias (nullptr = 0): x, y [rows, dim] row-major.
void h3_layernorm_f16_ref_f32(const float* x,
                              const uint16_t* scale_f16,
                              const uint16_t* bias_f16,
                              float* y,
                              uint32_t rows,
                              uint32_t dim,
                              float eps = 1e-6f) noexcept;

// Fused residual + per-channel F16 scale: y[r, c] = x[r, c] + f16(scale[c]) * delta[r, c].
// In-place aliasing (y == x) is supported.
void h3_residual_scale_add_f16_ref_f32(const float* x,
                                       const float* delta,
                                       const uint16_t* scale_f16,
                                       float* y,
                                       uint32_t rows,
                                       uint32_t dim) noexcept;

// 3D RoPE apply for MiniMax-H3 video tokens:
//   x, y: [tokens, heads, head_dim] row-major
//   coords: [tokens, 3] integer/float (t, h, w) coordinates
//   dim_t, dim_h, dim_w: even partition sizes summing to head_dim
//   inv_freq_t [dim_t/2], inv_freq_h [dim_h/2], inv_freq_w [dim_w/2]
// Interleaved adjacent pairs (x[2*p], x[2*p+1]) rotated within each axis slice.
void h3_rope_3d_apply_ref_f32(const float* x,
                              const float* coords,
                              const float* inv_freq_t,
                              const float* inv_freq_h,
                              const float* inv_freq_w,
                              float* y,
                              uint32_t tokens,
                              uint32_t heads,
                              uint32_t dim_t,
                              uint32_t dim_h,
                              uint32_t dim_w) noexcept;

// Batched F16 GEMM: x [m_tokens, k_cols] F32 row-major, w [n_rows, k_cols] IEEE-754 F16 row-major,
// optional bias [n_rows] F16 (nullable), y [m_tokens, n_rows] F32.
void h3_f16_gemm_ref_f32(const uint16_t* w_f16,
                         const uint16_t* bias_f16,
                         const float* x,
                         float* y,
                         uint32_t m_tokens,
                         uint32_t n_rows,
                         uint32_t k_cols) noexcept;

// Batched BF16 GEMM: x [m_tokens, k_cols] F32 row-major, w [n_rows, k_cols] BF16 row-major,
// optional bias [n_rows] BF16 (nullable), y [m_tokens, n_rows] F32.
void h3_bf16_gemm_ref_f32(const uint16_t* w_bf16,
                          const uint16_t* bias_bf16,
                          const float* x,
                          float* y,
                          uint32_t m_tokens,
                          uint32_t n_rows,
                          uint32_t k_cols) noexcept;

// Batched IQ2_XXS GEMM: x [m_tokens, k_cols] row-major, w [n_rows, k_cols] BlockIQ2XXS, y [m_tokens, n_rows].
// Requires k_cols % 256 == 0.
void h3_iq2xxs_gemm_ref_f32(const BlockIQ2XXS* w,
                            const float* x,
                            float* y,
                            uint32_t m_tokens,
                            uint32_t n_rows,
                            uint32_t k_cols) noexcept;

// Batched Q2_K GEMM: x [m_tokens, k_cols] row-major, w [n_rows, k_cols] BlockQ2K, y [m_tokens, n_rows].
// Requires k_cols % 256 == 0.
void h3_q2k_gemm_ref_f32(const BlockQ2K* w,
                         const float* x,
                         float* y,
                         uint32_t m_tokens,
                         uint32_t n_rows,
                         uint32_t k_cols) noexcept;

// Batched Q3_K GEMM: x [m_tokens, k_cols] row-major, w [n_rows, k_cols] BlockQ3K, y [m_tokens, n_rows].
// Requires k_cols % 256 == 0.
void h3_q3k_gemm_ref_f32(const BlockQ3K* w,
                         const float* x,
                         float* y,
                         uint32_t m_tokens,
                         uint32_t n_rows,
                         uint32_t k_cols) noexcept;

// Batched Q4_K GEMM: x [m_tokens, k_cols] row-major, w [n_rows, k_cols] BlockQ4K, y [m_tokens, n_rows].
// Requires k_cols % 256 == 0.
void h3_q4k_gemm_ref_f32(const BlockQ4K* w,
                         const float* x,
                         float* y,
                         uint32_t m_tokens,
                         uint32_t n_rows,
                         uint32_t k_cols) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// Custom CUDA kernels for MiniMax-H3 (Source-Available — LICENSE-KERNELS).

int launch_h3_adaln_table_interp_f32(const float* d_table,
                                     uint32_t num_curves,
                                     uint32_t table_len,
                                     float t_norm,
                                     float* d_out,
                                     void* stream = nullptr) noexcept;

int launch_h3_rmsnorm_f16_f32(const float* d_x,
                              const uint16_t* d_scale_f16,
                              float* d_y,
                              uint32_t rows,
                              uint32_t dim,
                              float eps = 1e-6f,
                              void* stream = nullptr) noexcept;

int launch_h3_layernorm_f16_f32(const float* d_x,
                                const uint16_t* d_scale_f16,
                                const uint16_t* d_bias_f16,
                                float* d_y,
                                uint32_t rows,
                                uint32_t dim,
                                float eps = 1e-6f,
                                void* stream = nullptr) noexcept;

// In-place aliasing (d_y == d_x) is supported.
int launch_h3_residual_scale_add_f16_f32(const float* d_x,
                                         const float* d_delta,
                                         const uint16_t* d_scale_f16,
                                         float* d_y,
                                         uint32_t rows,
                                         uint32_t dim,
                                         void* stream = nullptr) noexcept;

int launch_h3_rope_3d_apply_f32(const float* d_x,
                                const float* d_coords,
                                const float* d_inv_freq_t,
                                const float* d_inv_freq_h,
                                const float* d_inv_freq_w,
                                float* d_y,
                                uint32_t tokens,
                                uint32_t heads,
                                uint32_t dim_t,
                                uint32_t dim_h,
                                uint32_t dim_w,
                                void* stream = nullptr) noexcept;

// On Ampere+ (sm_80+), batched GEMMs with m_tokens >= 16 (and k_cols >= 32 for F16/BF16,
// 2-byte-aligned weights for quantized formats) dispatch to PTX BF16->FP32 Tensor Core MMA
// (rounding FP32 activations / dequantized weights to BF16 prior to FP32 accumulation).
int launch_h3_f16_gemm_f32(const uint16_t* d_w_f16,
                           const uint16_t* d_bias_f16,
                           const float* d_x,
                           float* d_y,
                           uint32_t m_tokens,
                           uint32_t n_rows,
                           uint32_t k_cols,
                           void* stream = nullptr) noexcept;

int launch_h3_bf16_gemm_f32(const uint16_t* d_w_bf16,
                            const uint16_t* d_bias_bf16,
                            const float* d_x,
                            float* d_y,
                            uint32_t m_tokens,
                            uint32_t n_rows,
                            uint32_t k_cols,
                            void* stream = nullptr) noexcept;

int launch_h3_iq2xxs_gemm_f32(const BlockIQ2XXS* d_w,
                              const float* d_x,
                              float* d_y,
                              uint32_t m_tokens,
                              uint32_t n_rows,
                              uint32_t k_cols,
                              void* stream = nullptr) noexcept;

int launch_h3_q2k_gemm_f32(const BlockQ2K* d_w,
                           const float* d_x,
                           float* d_y,
                           uint32_t m_tokens,
                           uint32_t n_rows,
                           uint32_t k_cols,
                           void* stream = nullptr) noexcept;

int launch_h3_q3k_gemm_f32(const BlockQ3K* d_w,
                           const float* d_x,
                           float* d_y,
                           uint32_t m_tokens,
                           uint32_t n_rows,
                           uint32_t k_cols,
                           void* stream = nullptr) noexcept;

int launch_h3_q4k_gemm_f32(const BlockQ4K* d_w,
                           const float* d_x,
                           float* d_y,
                           uint32_t m_tokens,
                           uint32_t n_rows,
                           uint32_t k_cols,
                           void* stream = nullptr) noexcept;

// Fused H3 DiT GPU-resident block helpers (zero D2H/H2D inside the 50-block loop).
// mod_idx per token: t < aud_start -> 0 (video), use_aud && t < txt_start -> 2 (audio), else 1 (text).
int launch_h3_rmsnorm_modulate_f32(const float* d_x,
                                   const float* d_norm_w,
                                   const float* d_mod, // nullptr -> plain rmsnorm
                                   float* d_y,
                                   uint32_t tokens,
                                   uint32_t dim,
                                   uint32_t aud_start,
                                   uint32_t txt_start,
                                   bool use_aud,
                                   uint32_t shift_slot,
                                   uint32_t scale_slot,
                                   float eps = 1e-5f,
                                   void* stream = nullptr) noexcept;

int launch_h3_gate_add_f32(float* d_x,
                           const float* d_delta,
                           const float* d_mod, // nullptr -> x += delta
                           uint32_t tokens,
                           uint32_t dim,
                           uint32_t aud_start,
                           uint32_t txt_start,
                           bool use_aud,
                           uint32_t gate_slot,
                           void* stream = nullptr) noexcept;

// Splits qkv [S, 3*heads*head_dim] -> q, k, v [S, heads, head_dim], applies per-head RMSNorm (qn/kn),
// and optional 3D split-half MM-RoPE (when d_coords != nullptr && d_inv_freq != nullptr).
int launch_h3_qkv_split_rope_3d_f32(const float* d_qkv,
                                    const float* d_qn,
                                    const float* d_kn,
                                    const float* d_coords,   // [S, 3] or nullptr
                                    const float* d_inv_freq, // [16] or nullptr
                                    float* d_q,
                                    float* d_k,
                                    float* d_v,
                                    uint32_t tokens,
                                    uint32_t heads,
                                    uint32_t head_dim,
                                    float eps = 1e-5f,
                                    void* stream = nullptr) noexcept;

// Fused split SwiGLU: y[t, i] = silu(fc1[t, i]) * fc1[t, mid + i].
int launch_h3_swiglu_split_f32(const float* d_fc1,
                               float* d_act,
                               uint32_t tokens,
                               uint32_t mid,
                               void* stream = nullptr) noexcept;

// Fused H3 ViT-VAE interleaved per-head QKV split + parameter-free QK-RMSNorm + split-half ND RoPE.
// qkv layout: [tokens, heads, 3 * 64]. Requires head_dim == 64.
int launch_h3_vae_qkv_rope_f32(const float* d_qkv,
                               const float* d_coords,   // [tokens, n_rope_dims]
                               const float* d_inv_freq, // [pairs_per_axis]
                               float* d_q,
                               float* d_k,
                               float* d_v,
                               uint32_t tokens,
                               uint32_t heads,
                               uint32_t n_rope_dims,
                               uint32_t rope_pairs,
                               uint32_t pairs_per_axis,
                               float eps = 1e-5f,
                               void* stream = nullptr) noexcept;

// Batched FP32 GEMM: w [n_rows, k_cols] row-major, optional bias [n_rows] (nullable),
// x [m_tokens, k_cols] row-major, y [m_tokens, n_rows]. On sm_80+ with m_tokens >= 16, k_cols >= 16,
// and ceil(m_tokens / 64) <= 65535, uses 3-term Split-TF32 Tensor Core MMA (~20-21 bit mantissa,
// ~1e-5 relative error; assumes finite operands since non-finite cross-terms yield NaN); otherwise
// uses exact FP32 kTm=8 warp tiles.
int launch_h3_f32_gemm_f32(const float* d_w,
                           const float* d_bias,
                           const float* d_x,
                           float* d_y,
                           uint32_t m_tokens,
                           uint32_t n_rows,
                           uint32_t k_cols,
                           void* stream = nullptr) noexcept;

// In-place broadcast bias add: y[t, r] += bias[r] for t in [0, m_tokens), r in [0, n_rows).
int launch_h3_add_bias_f32(float* d_y,
                           const float* d_bias,
                           uint32_t m_tokens,
                           uint32_t n_rows,
                           void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
