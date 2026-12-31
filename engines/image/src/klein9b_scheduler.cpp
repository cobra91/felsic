// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/klein9b_scheduler.hpp"

#include <cmath>

namespace felsic::image {

std::vector<float> FlowMatchEulerScheduler::build_sigmas(const FlowMatchScheduleConfig& cfg) {
  if (cfg.steps == 0 || !std::isfinite(cfg.shift) || cfg.shift <= 0.0f) {
    return {};
  }
  std::vector<float> sigmas;
  sigmas.reserve(static_cast<size_t>(cfg.steps) + 1u);
  for (uint32_t i = 0; i <= cfg.steps; ++i) {
    const float t = 1.0f - static_cast<float>(i) / static_cast<float>(cfg.steps);
    if (i == cfg.steps) {
      sigmas.push_back(0.0f);
    } else if (i == 0) {
      sigmas.push_back(1.0f);
    } else {
      const float s = (cfg.shift * t) / (1.0f + (cfg.shift - 1.0f) * t);
      sigmas.push_back(s);
    }
  }
  return sigmas;
}

int FlowMatchEulerScheduler::step(const float* x,
                                  const float* v_pred,
                                  float sigma,
                                  float sigma_next,
                                  uint64_t count,
                                  float* out) noexcept {
  if (!x || !v_pred || !out || count == 0) return -1;
  if (!std::isfinite(sigma) || !std::isfinite(sigma_next)) return -1;
  const float dt = sigma_next - sigma;
  for (uint64_t i = 0; i < count; ++i) {
    out[i] = x[i] + dt * v_pred[i];
  }
  return 0;
}

} // namespace felsic::image
