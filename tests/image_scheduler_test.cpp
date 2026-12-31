// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/klein9b_scheduler.hpp"

#include <cmath>
#include <iostream>
#include <vector>

int main() {
  using felsic::image::FlowMatchEulerScheduler;

  // Invalid args
  if (!FlowMatchEulerScheduler::build_sigmas({0, 1.0f}).empty()) return 1;
  if (!FlowMatchEulerScheduler::build_sigmas({4, 0.0f}).empty()) return 1;
  if (FlowMatchEulerScheduler::step(nullptr, nullptr, 1.0f, 0.5f, 4, nullptr) != -1) return 1;

  // Linear schedule (shift=1.0)
  const auto s_lin = FlowMatchEulerScheduler::build_sigmas({4, 1.0f});
  if (s_lin.size() != 5 || s_lin.front() != 1.0f || s_lin.back() != 0.0f) return 1;
  for (size_t i = 1; i < s_lin.size(); ++i) {
    if (!(s_lin[i] < s_lin[i - 1])) return 1;
  }

  // Time-shifted schedule (shift=3.0)
  const auto s_sh = FlowMatchEulerScheduler::build_sigmas({4, 3.0f});
  if (s_sh.size() != 5 || s_sh.front() != 1.0f || s_sh.back() != 0.0f) return 1;
  for (size_t i = 1; i < s_sh.size(); ++i) {
    if (!(s_sh[i] < s_sh[i - 1])) return 1;
  }
  if (!(s_sh[1] > s_lin[1])) return 1; // shift > 1 keeps sigmas higher early on

  // Euler step (out-of-place & in-place)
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

  std::cout << "[PASS] klein9b FlowMatchEulerScheduler tests\n";
  return 0;
}
