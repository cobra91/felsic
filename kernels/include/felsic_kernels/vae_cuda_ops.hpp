// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

namespace felsic::kernels {

#ifdef FELSIC_KERNELS_CUDA
// Custom CUDA kernels for Flux AutoencoderKL (ae.safetensors) VAE decoder.
// Layout: NCHW (batch = 1) -> [C, H, W] contiguous row-major.
// Return 0 on success, negative error code on invalid args or CUDA launch failure.

int launch_vae_group_norm_f32(const float* d_x,
                              const float* d_gamma,
                              const float* d_beta,
                              float* d_y,
                              uint32_t channels,
                              uint32_t height,
                              uint32_t width,
                              uint32_t num_groups,
                              float eps = 1e-6f,
                              void* stream = nullptr) noexcept;

int launch_vae_silu_inplace_f32(float* d_x,
                                uint64_t count,
                                void* stream = nullptr) noexcept;

// Implicit-GEMM Conv2D 3x3 (pad=1, stride=1) and 1x1 on NCHW [C, H, W] tensors.
// On devices with sm_80+ and a kernel image compiled for sm_80+, when 16 <= hw <= 8,388,480,
// out_c >= 16, 32 <= K <= 2^31-1 (K = in_c * 9 for 3x3, in_c for 1x1), and the launch grid
// fits within 65535 x 65535, dispatches BF16 Tensor Core MMA (~7-bit mantissa precision,
// FP32 accumulation); otherwise uses exact FP32 fallback.
int launch_vae_conv2d_3x3_pad1_f32(const float* d_x,
                                   const float* d_weight,
                                   const float* d_bias,
                                   float* d_y,
                                   uint32_t in_c,
                                   uint32_t out_c,
                                   uint32_t height,
                                   uint32_t width,
                                   void* stream = nullptr) noexcept;

int launch_vae_conv2d_1x1_f32(const float* d_x,
                              const float* d_weight,
                              const float* d_bias,
                              float* d_y,
                              uint32_t in_c,
                              uint32_t out_c,
                              uint32_t height,
                              uint32_t width,
                              void* stream = nullptr) noexcept;

int launch_vae_upsample_nearest_2x_f32(const float* d_x,
                                       float* d_y,
                                       uint32_t channels,
                                       uint32_t height,
                                       uint32_t width,
                                       void* stream = nullptr) noexcept;

int launch_vae_chw_f32_to_rgb24(const float* d_chw,
                                uint8_t* d_rgb,
                                uint32_t height,
                                uint32_t width,
                                void* stream = nullptr) noexcept;

int launch_vae_add_inplace_f32(float* d_dst,
                               const float* d_src,
                               uint64_t count,
                               void* stream = nullptr) noexcept;

// Single-head online-softmax SDPA directly on NCHW [C, S] tensors (Flux AE mid.attn_1).
// Requires 1 <= channels <= 1024 and 1 <= hw <= 65535.
int launch_vae_mid_attn_sdpa_f32(const float* d_q,
                                 const float* d_k,
                                 const float* d_v,
                                 float* d_out,
                                 uint32_t channels,
                                 uint32_t hw,
                                 void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
