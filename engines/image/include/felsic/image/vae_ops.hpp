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

// Executes one Flux AutoencoderKL ResNet block (GroupNorm -> SiLU -> Conv3x3 -> GroupNorm -> SiLU -> Conv3x3 + skip).
// When in_c != out_c, nin_shortcut_w [out_c, in_c] (1x1 conv) and optional nin_shortcut_b [out_c] must be provided.
// Scratch workspace tmp1/tmp2 must hold max(in_c, out_c) * height * width floats each.
int vae_resnet_block_f32(const float* x,
                         uint32_t in_c,
                         uint32_t out_c,
                         uint32_t height,
                         uint32_t width,
                         uint32_t num_groups,
                         const float* norm1_g, const float* norm1_b,
                         const float* conv1_w, const float* conv1_b,
                         const float* norm2_g, const float* norm2_b,
                         const float* conv2_w, const float* conv2_b,
                         const float* shortcut_w, const float* shortcut_b,
                         float* tmp1,
                         float* tmp2,
                         float* y,
                         float eps = 1e-6f) noexcept;

// Executes Flux AutoencoderKL single-head spatial self-attention block (mid.attn_1):
// GroupNorm -> 1x1 Q/K/V -> scaled dot-product attention over H*W tokens -> 1x1 proj_out + residual.
// Scratch workspace ws_q/ws_k/ws_v/ws_norm must hold channels * height * width floats each.
int vae_attention_block_f32(const float* x,
                            uint32_t channels,
                            uint32_t height,
                            uint32_t width,
                            uint32_t num_groups,
                            const float* norm_g, const float* norm_b,
                            const float* q_w, const float* q_b,
                            const float* k_w, const float* k_b,
                            const float* v_w, const float* v_b,
                            const float* proj_w, const float* proj_b,
                            float* ws_norm,
                            float* ws_q,
                            float* ws_k,
                            float* ws_v,
                            float* y,
                            float eps = 1e-6f) noexcept;

} // namespace felsic::image
