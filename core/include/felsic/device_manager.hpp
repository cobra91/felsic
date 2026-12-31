// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace felsic {

enum class ExecutionMode {
  Split, // GPU 0 + GPU 1 dedicated to LLM (Strata Dual-GPU)
  Cross  // GPU 0 -> LLM Chat, GPU 1 -> Image (Klein 9B) / Video (H3)
};

struct GpuDeviceInfo {
  int index = 0;
  std::string name;
  uint64_t total_vram_bytes = 0;
  uint64_t free_vram_bytes = 0;
  uint64_t leased_vram_bytes = 0;
};

class DeviceManager {
public:
  DeviceManager() = default;

  // Probes available CUDA devices (or reports CPU-only fallback when built without CUDA).
  bool probe();

  const std::vector<GpuDeviceInfo>& devices() const noexcept { return devices_; }
  ExecutionMode mode() const noexcept { return mode_; }
  void set_mode(ExecutionMode mode) noexcept { mode_ = mode; }

  // Returns the assigned GPU index for a workload, or -1 if unavailable.
  int target_gpu_for_llm() const noexcept;
  int target_gpu_for_media() const noexcept;

  static const char* mode_to_string(ExecutionMode mode) noexcept;

private:
  std::vector<GpuDeviceInfo> devices_;
  ExecutionMode mode_ = ExecutionMode::Cross;
};

} // namespace felsic
