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
#endif

} // namespace felsic::kernels
