// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <vector>

namespace felsic::video {

// Converts MiniMax-H3 Image ViT-VAE patches [ph * pw, 16 * 16 * 3] (values in [-1, 1])
// into interleaved RGB24 image [ph * 16, pw * 16, 3].
// Layout per patch: C-major [3, 16, 16] (c * 256 + py * 16 + px).
bool unpatchify_h3_image_to_rgb24(const float* patches,
                                  uint32_t ph,
                                  uint32_t pw,
                                  std::vector<uint8_t>& out_rgb,
                                  uint32_t& out_w,
                                  uint32_t& out_h) noexcept;

// Converts MiniMax-H3 Video ViT-VAE patches [pt * ph * pw, 4 * 16 * 16 * 3] (values in [-1, 1])
// into interleaved RGB24 frame sequence of length pt * 4, each frame [ph * 16, pw * 16, 3].
// Layout per patch: [3, 4, 16, 16] (c * 1024 + t * 256 + py * 16 + px).
bool unpatchify_h3_video_to_rgb24(const float* patches,
                                  uint32_t pt,
                                  uint32_t ph,
                                  uint32_t pw,
                                  std::vector<uint8_t>& out_frames_rgb,
                                  uint32_t& out_frames,
                                  uint32_t& out_w,
                                  uint32_t& out_h) noexcept;

} // namespace felsic::video
