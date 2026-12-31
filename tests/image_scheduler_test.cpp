// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/klein9b_scheduler.hpp"
#include "felsic/image/png_writer.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
  using felsic::image::FlowMatchEulerScheduler;

  // Scheduler checks
  if (!FlowMatchEulerScheduler::build_sigmas({0, 1.0f}).empty()) return 1;
  if (!FlowMatchEulerScheduler::build_sigmas({4, 0.0f}).empty()) return 1;
  if (FlowMatchEulerScheduler::step(nullptr, nullptr, 1.0f, 0.5f, 4, nullptr) != -1) return 1;

  const auto s_lin = FlowMatchEulerScheduler::build_sigmas({4, 1.0f});
  if (s_lin.size() != 5 || s_lin.front() != 1.0f || s_lin.back() != 0.0f) return 1;
  for (size_t i = 1; i < s_lin.size(); ++i) {
    if (!(s_lin[i] < s_lin[i - 1])) return 1;
  }

  const auto s_sh = FlowMatchEulerScheduler::build_sigmas({4, 3.0f});
  if (s_sh.size() != 5 || s_sh.front() != 1.0f || s_sh.back() != 0.0f) return 1;
  for (size_t i = 1; i < s_sh.size(); ++i) {
    if (!(s_sh[i] < s_sh[i - 1])) return 1;
  }
  if (!(s_sh[1] > s_lin[1])) return 1;

  std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> v = {2.0f, -2.0f, 0.0f, 4.0f};
  std::vector<float> y(4, 0.0f);
  if (FlowMatchEulerScheduler::step(x.data(), v.data(), 1.0f, 0.5f, 4, y.data()) != 0) return 1;
  const std::vector<float> expected = {0.0f, 3.0f, 3.0f, 2.0f};
  for (size_t i = 0; i < 4; ++i) {
    if (std::fabs(y[i] - expected[i]) > 1e-6f) return 1;
  }
  if (FlowMatchEulerScheduler::step(x.data(), v.data(), 1.0f, 0.5f, 4, x.data()) != 0) return 1;
  for (size_t i = 0; i < 4; ++i) {
    if (std::fabs(x[i] - expected[i]) > 1e-6f) return 1;
  }

  // Native zero-dep PNG writer checks
  std::vector<uint8_t> png;
  if (felsic::image::encode_rgb_png(nullptr, 4, 4, png)) return 1;
  if (felsic::image::encode_rgb_png(std::vector<uint8_t>(12, 0).data(), 0, 4, png)) return 1;

  constexpr uint32_t W = 8, H = 6;
  std::vector<uint8_t> rgb(W * H * 3);
  for (uint32_t py = 0; py < H; ++py) {
    for (uint32_t px = 0; px < W; ++px) {
      const size_t i = (static_cast<size_t>(py) * W + px) * 3;
      rgb[i + 0] = static_cast<uint8_t>(px * 32);
      rgb[i + 1] = static_cast<uint8_t>(py * 40);
      rgb[i + 2] = 180;
    }
  }
  if (!felsic::image::encode_rgb_png(rgb.data(), W, H, png)) return 1;
  if (png.size() < 45) return 1;
  if (png[0] != 0x89 || png[1] != 0x50 || png[2] != 0x4E || png[3] != 0x47) return 1;
  if (png[12] != 'I' || png[13] != 'H' || png[14] != 'D' || png[15] != 'R') return 1;

  std::cout << "[PASS] klein9b FlowMatchEulerScheduler & native PNG writer tests (" << png.size() << " bytes)\n";
  return 0;
}
