// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/video/h3_postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace felsic::video {

namespace {

constexpr float kImageNetMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kImageNetStd[3] = {0.229f, 0.224f, 0.225f};

inline uint8_t norm_to_u8(float v, uint32_t c) noexcept {
  if (!std::isfinite(v)) return 0u;
  const float p = std::clamp(v * kImageNetStd[c] + kImageNetMean[c], 0.0f, 1.0f);
  return static_cast<uint8_t>(std::clamp(std::lround(p * 255.0f), 0L, 255L));
}

} // namespace

bool unpatchify_h3_image_to_rgb24(const float* patches,
                                  uint32_t ph,
                                  uint32_t pw,
                                  std::vector<uint8_t>& out_rgb,
                                  uint32_t& out_w,
                                  uint32_t& out_h) noexcept {
  constexpr uint32_t kP = 16u;
  if (!patches || ph == 0u || pw == 0u) return false;
  if (ph > std::numeric_limits<uint32_t>::max() / kP ||
      pw > std::numeric_limits<uint32_t>::max() / kP) return false;

  const uint32_t H = ph * kP;
  const uint32_t W = pw * kP;
  const size_t total = static_cast<size_t>(H) * W * 3u;
  try {
    out_rgb.assign(total, 0u);
  } catch (...) {
    return false;
  }

  for (uint32_t y_blk = 0; y_blk < ph; ++y_blk) {
    for (uint32_t x_blk = 0; x_blk < pw; ++x_blk) {
      const float* p = patches + (static_cast<size_t>(y_blk) * pw + x_blk) * 768u;
      for (uint32_t py = 0; py < kP; ++py) {
        const uint32_t oy = y_blk * kP + py;
        for (uint32_t px = 0; px < kP; ++px) {
          const uint32_t ox = x_blk * kP + px;
          const size_t dst = (static_cast<size_t>(oy) * W + ox) * 3u;
          const size_t off = static_cast<size_t>(py) * kP + px;
          out_rgb[dst + 0u] = norm_to_u8(p[0u * 256u + off], 0u);
          out_rgb[dst + 1u] = norm_to_u8(p[1u * 256u + off], 1u);
          out_rgb[dst + 2u] = norm_to_u8(p[2u * 256u + off], 2u);
        }
      }
    }
  }
  out_w = W;
  out_h = H;
  return true;
}

bool unpatchify_h3_video_to_rgb24(const float* patches,
                                  uint32_t pt,
                                  uint32_t ph,
                                  uint32_t pw,
                                  std::vector<uint8_t>& out_frames_rgb,
                                  uint32_t& out_frames,
                                  uint32_t& out_w,
                                  uint32_t& out_h) noexcept {
  constexpr uint32_t kT = 4u;
  constexpr uint32_t kP = 16u;
  if (!patches || pt == 0u || ph == 0u || pw == 0u) return false;
  if (pt > std::numeric_limits<uint32_t>::max() / kT ||
      ph > std::numeric_limits<uint32_t>::max() / kP ||
      pw > std::numeric_limits<uint32_t>::max() / kP) return false;

  const uint32_t F = pt * kT;
  const uint32_t H = ph * kP;
  const uint32_t W = pw * kP;
  const size_t frame_stride = static_cast<size_t>(H) * W * 3u;
  const size_t total = static_cast<size_t>(F) * frame_stride;
  try {
    out_frames_rgb.assign(total, 0u);
  } catch (...) {
    return false;
  }

  for (uint32_t t_blk = 0; t_blk < pt; ++t_blk) {
    for (uint32_t y_blk = 0; y_blk < ph; ++y_blk) {
      for (uint32_t x_blk = 0; x_blk < pw; ++x_blk) {
        const size_t p_idx = (static_cast<size_t>(t_blk) * ph + y_blk) * pw + x_blk;
        const float* p = patches + p_idx * 3072u;
        for (uint32_t lt = 0; lt < kT; ++lt) {
          const uint32_t f_idx = t_blk * kT + lt;
          uint8_t* frame = out_frames_rgb.data() + static_cast<size_t>(f_idx) * frame_stride;
          for (uint32_t py = 0; py < kP; ++py) {
            const uint32_t oy = y_blk * kP + py;
            for (uint32_t px = 0; px < kP; ++px) {
              const uint32_t ox = x_blk * kP + px;
              const size_t dst = (static_cast<size_t>(oy) * W + ox) * 3u;
              const size_t off = static_cast<size_t>(lt) * 256u + static_cast<size_t>(py) * kP + px;
              frame[dst + 0u] = norm_to_u8(p[0u * 1024u + off], 0u);
              frame[dst + 1u] = norm_to_u8(p[1u * 1024u + off], 1u);
              frame[dst + 2u] = norm_to_u8(p[2u * 1024u + off], 2u);
            }
          }
        }
      }
    }
  }
  out_frames = F;
  out_w = W;
  out_h = H;
  return true;
}

} // namespace felsic::video
