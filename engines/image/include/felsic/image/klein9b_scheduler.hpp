// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <vector>

namespace felsic::image {

// Deterministic flow-matching Euler denoising scheduler for native Klein 9B DiT inference.
// Produces a strictly descending sigma schedule from 1.0 (pure noise) to 0.0 (clean latent),
// with optional resolution-dependent Flux time-shift (mu).
struct FlowMatchScheduleConfig {
  uint32_t steps = 4;   // Distilled Klein 9B default
  float shift = 1.0f;   // Flux time-shift (>= 1.0 = no shift when 1.0)
};

class FlowMatchEulerScheduler {
public:
  // Generates steps + 1 sigma values descending from 1.0 to 0.0.
  // Returns empty vector if config.steps == 0 or shift <= 0.
  static std::vector<float> build_sigmas(const FlowMatchScheduleConfig& cfg);

  // Applies one Euler flow-matching step in-place or out-of-place:
  //   out[i] = x[i] + (sigma_next - sigma) * v_pred[i]
  // Returns 0 on success, -1 on invalid arguments.
  static int step(const float* x,
                  const float* v_pred,
                  float sigma,
                  float sigma_next,
                  uint64_t count,
                  float* out) noexcept;
};

} // namespace felsic::image
