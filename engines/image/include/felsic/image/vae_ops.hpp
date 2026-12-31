// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>

namespace felsic::image {

// Minimal CPU reference operators for Flux AutoencoderKL (ae.safetensors) decoding.
// Tensor layout: NCHW (batch = 1) -> [C, H, W] contiguous row-major.

void group_norm_f32(const float* x,
                    const float* gamma,
                    const float* beta,
                    float* y,
                    uint32_t channels,
                    uint32_t height,
                    uint32_t width,
                    uint32_t num_groups,
                    float eps = 1e-6f) noexcept;

void silu_inplace_f32(float* x, uint64_t count) noexcept;

void conv2d_3x3_pad1_f32(const float* x,
                         const float* weight,
                         const float* bias,
                         float* y,
                         uint32_t in_c,
                         uint32_t out_c,
                         uint32_t height,
                         uint32_t width) noexcept;

void upsample_nearest_2x_f32(const float* x,
                             float* y,
                             uint32_t channels,
                             uint32_t height,
                             uint32_t width) noexcept;

// Converts a decoded [-1, 1] CHW [3, H, W] float tensor into packed RGB24 [H * W * 3].
void chw_f32_to_rgb24(const float* chw,
                      uint8_t* rgb,
                      uint32_t height,
                      uint32_t width) noexcept;

} // namespace felsic::image
