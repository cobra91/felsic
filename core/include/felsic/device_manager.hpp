// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <mutex>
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

struct VramLease {
  uint64_t id = 0;
  int gpu_index = -1;
  std::string owner;
  uint64_t bytes = 0;
};

struct LeaseResult {
  bool ok = false;
  uint64_t lease_id = 0;
  std::string error;
};

class DeviceManager {
public:
  DeviceManager() = default;

  // Probes available CUDA devices (or reports CPU-only fallback when built without CUDA).
  bool probe();

  // Re-reads free/total VRAM from CUDA runtime for already-probed devices.
  void refresh_memory();

  std::vector<GpuDeviceInfo> devices() const;
  ExecutionMode mode() const;
  void set_mode(ExecutionMode mode);

  // Thread-safe VRAM lease accounting.
  LeaseResult acquire_lease(int gpu_index, const std::string& owner, uint64_t bytes);
  bool release_lease(uint64_t lease_id);
  std::vector<VramLease> active_leases() const;

  // Returns the assigned GPU index for a workload, or -1 if unavailable.
  int target_gpu_for_llm() const;
  int target_gpu_for_media() const;

  std::string to_json() const;

  static const char* mode_to_string(ExecutionMode mode) noexcept;

private:
  void recompute_leased_locked();
  int find_device_idx_locked(int gpu_index) const noexcept;

  mutable std::mutex mutex_;
  std::vector<GpuDeviceInfo> devices_;
  std::vector<VramLease> leases_;
  uint64_t next_lease_id_ = 1;
  ExecutionMode mode_ = ExecutionMode::Cross;
};

} // namespace felsic
