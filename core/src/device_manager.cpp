// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/device_manager.hpp"

#ifdef FELSIC_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace felsic {

bool DeviceManager::probe() {
  devices_.clear();

#ifdef FELSIC_HAS_CUDA
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    return false;
  }
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) {
      continue;
    }
    size_t free_bytes = 0;
    size_t total_bytes = prop.totalGlobalMem;
    if (cudaSetDevice(i) == cudaSuccess) {
      cudaMemGetInfo(&free_bytes, &total_bytes);
    }
    GpuDeviceInfo info;
    info.index = i;
    info.name = prop.name;
    info.total_vram_bytes = static_cast<uint64_t>(total_bytes);
    info.free_vram_bytes = static_cast<uint64_t>(free_bytes);
    devices_.push_back(std::move(info));
  }
  return !devices_.empty();
#else
  return false;
#endif
}

int DeviceManager::target_gpu_for_llm() const noexcept {
  if (devices_.empty()) {
    return -1;
  }
  return devices_[0].index;
}

int DeviceManager::target_gpu_for_media() const noexcept {
  if (devices_.empty()) {
    return -1;
  }
  if (mode_ == ExecutionMode::Cross && devices_.size() >= 2) {
    return devices_[1].index;
  }
  return devices_[0].index;
}

const char* DeviceManager::mode_to_string(ExecutionMode mode) noexcept {
  switch (mode) {
    case ExecutionMode::Split: return "split";
    case ExecutionMode::Cross: return "cross";
  }
  return "unknown";
}

} // namespace felsic
