// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/device_manager.hpp"

#include "felsic/json_utils.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <sstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifdef FELSIC_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace felsic {

namespace {

// Minimal dynamic NVML wrapper: queries GPU inventory and VRAM without creating
// any CUDA runtime context (0 MiB idle VRAM overhead).
class NvmlReader {
public:
  using nvmlReturn_t = int;
  using nvmlDevice_t = void*;
  struct nvmlMemory_t {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
  };
  static constexpr nvmlReturn_t kSuccess = 0;

  NvmlReader() { load(); }
  ~NvmlReader() { unload(); }
  NvmlReader(const NvmlReader&) = delete;
  NvmlReader& operator=(const NvmlReader&) = delete;

  bool available() const noexcept { return initialized_; }

  bool query_all(std::vector<GpuDeviceInfo>& out) const {
    if (!initialized_) return false;
    unsigned int count = 0;
    if (get_count_(&count) != kSuccess || count == 0u) return false;
    out.clear();
    out.reserve(count);
    for (unsigned int i = 0; i < count; ++i) {
      nvmlDevice_t dev = nullptr;
      if (get_handle_(i, &dev) != kSuccess || !dev) continue;
      char name_buf[128]{};
      if (get_name_(dev, name_buf, sizeof(name_buf)) != kSuccess) {
        std::strncpy(name_buf, "NVIDIA GPU", sizeof(name_buf) - 1u);
      }
      nvmlMemory_t mem{};
      if (get_mem_(dev, &mem) != kSuccess) continue;
      GpuDeviceInfo info;
      info.index = static_cast<int>(i);
      info.name = name_buf;
      info.total_vram_bytes = static_cast<uint64_t>(mem.total);
      info.free_vram_bytes = static_cast<uint64_t>(mem.free);
      out.push_back(std::move(info));
    }
    return out.size() == count;
  }

  bool query_memory(int index, uint64_t& free_bytes, uint64_t& total_bytes) const {
    if (!initialized_ || index < 0) return false;
    nvmlDevice_t dev = nullptr;
    if (get_handle_(static_cast<unsigned int>(index), &dev) != kSuccess || !dev) return false;
    nvmlMemory_t mem{};
    if (get_mem_(dev, &mem) != kSuccess) return false;
    free_bytes = static_cast<uint64_t>(mem.free);
    total_bytes = static_cast<uint64_t>(mem.total);
    return true;
  }

private:
  using InitFn = nvmlReturn_t (*)();
  using ShutdownFn = nvmlReturn_t (*)();
  using GetCountFn = nvmlReturn_t (*)(unsigned int*);
  using GetHandleFn = nvmlReturn_t (*)(unsigned int, nvmlDevice_t*);
  using GetNameFn = nvmlReturn_t (*)(nvmlDevice_t, char*, unsigned int);
  using GetMemFn = nvmlReturn_t (*)(nvmlDevice_t, nvmlMemory_t*);

  void* load_sym(const char* name) noexcept {
#ifdef _WIN32
    return lib_ ? reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib_), name)) : nullptr;
#else
    return lib_ ? dlsym(lib_, name) : nullptr;
#endif
  }

  void load() noexcept {
#ifdef _WIN32
    lib_ = static_cast<void*>(LoadLibraryA("nvml.dll"));
#else
    lib_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib_) lib_ = dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
#endif
    if (!lib_) return;
    init_ = reinterpret_cast<InitFn>(load_sym("nvmlInit_v2"));
    shutdown_ = reinterpret_cast<ShutdownFn>(load_sym("nvmlShutdown"));
    get_count_ = reinterpret_cast<GetCountFn>(load_sym("nvmlDeviceGetCount_v2"));
    get_handle_ = reinterpret_cast<GetHandleFn>(load_sym("nvmlDeviceGetHandleByIndex_v2"));
    get_name_ = reinterpret_cast<GetNameFn>(load_sym("nvmlDeviceGetName"));
    get_mem_ = reinterpret_cast<GetMemFn>(load_sym("nvmlDeviceGetMemoryInfo"));
    if (!init_ || !shutdown_ || !get_count_ || !get_handle_ || !get_name_ || !get_mem_) {
      unload();
      return;
    }
    if (init_() != kSuccess) {
      unload();
      return;
    }
    initialized_ = true;
  }

  void unload() noexcept {
    if (initialized_ && shutdown_) {
      shutdown_();
    }
    initialized_ = false;
    if (lib_) {
#ifdef _WIN32
      FreeLibrary(static_cast<HMODULE>(lib_));
#else
      dlclose(lib_);
#endif
      lib_ = nullptr;
    }
  }

  void* lib_ = nullptr;
  bool initialized_ = false;
  InitFn init_ = nullptr;
  ShutdownFn shutdown_ = nullptr;
  GetCountFn get_count_ = nullptr;
  GetHandleFn get_handle_ = nullptr;
  GetNameFn get_name_ = nullptr;
  GetMemFn get_mem_ = nullptr;
};

NvmlReader& nvml() {
  static NvmlReader reader;
  return reader;
}

} // namespace

int DeviceManager::find_device_idx_locked(int gpu_index) const noexcept {
  for (size_t i = 0; i < devices_.size(); ++i) {
    if (devices_[i].index == gpu_index) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

void DeviceManager::recompute_leased_locked() {
  for (auto& d : devices_) {
    d.leased_vram_bytes = 0;
  }
  for (const auto& l : leases_) {
    const int idx = find_device_idx_locked(l.gpu_index);
    if (idx >= 0) {
      devices_[static_cast<size_t>(idx)].leased_vram_bytes += l.bytes;
    }
  }
}

bool DeviceManager::probe() {
  std::lock_guard<std::mutex> lock(mutex_);
  devices_.clear();

  bool use_nvml = nvml().available();
  if (const char* cvd = std::getenv("CUDA_VISIBLE_DEVICES")) {
    if (cvd[0] != '\0') use_nvml = false;
  }

  // Prefer NVML so idle daemon holds 0 MiB VRAM (no CUDA primary context created).
  if (use_nvml && nvml().query_all(devices_)) {
    recompute_leased_locked();
    return true;
  }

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
  recompute_leased_locked();
  return !devices_.empty();
#else
  return false;
#endif
}

void DeviceManager::refresh_memory() {
  std::lock_guard<std::mutex> lock(mutex_);
  bool use_nvml = nvml().available();
  if (const char* cvd = std::getenv("CUDA_VISIBLE_DEVICES")) {
    if (cvd[0] != '\0') use_nvml = false;
  }
  for (auto& d : devices_) {
    if (use_nvml) {
      uint64_t free_bytes = 0;
      uint64_t total_bytes = 0;
      if (nvml().query_memory(d.index, free_bytes, total_bytes)) {
        d.free_vram_bytes = free_bytes;
        d.total_vram_bytes = total_bytes;
        continue;
      }
    }
#ifdef FELSIC_HAS_CUDA
    if (cudaSetDevice(d.index) == cudaSuccess) {
      size_t free_bytes = 0;
      size_t total_bytes = 0;
      if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        d.free_vram_bytes = static_cast<uint64_t>(free_bytes);
        d.total_vram_bytes = static_cast<uint64_t>(total_bytes);
      }
    }
#endif
  }
  recompute_leased_locked();
}

std::vector<GpuDeviceInfo> DeviceManager::devices() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return devices_;
}

ExecutionMode DeviceManager::mode() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return mode_;
}

void DeviceManager::set_mode(ExecutionMode mode) {
  std::lock_guard<std::mutex> lock(mutex_);
  mode_ = mode;
}

LeaseResult DeviceManager::acquire_lease(int gpu_index, const std::string& owner, uint64_t bytes) {
  std::lock_guard<std::mutex> lock(mutex_);
  const int idx = find_device_idx_locked(gpu_index);
  if (idx < 0) {
    return {false, 0, "gpu_not_found"};
  }
  auto& dev = devices_[static_cast<size_t>(idx)];
  const uint64_t unleased_free =
      (dev.free_vram_bytes > dev.leased_vram_bytes)
          ? (dev.free_vram_bytes - dev.leased_vram_bytes)
          : 0;
  if (bytes > unleased_free) {
    return {false, 0, "insufficient_vram_budget"};
  }

  const uint64_t id = next_lease_id_++;
  leases_.push_back({id, gpu_index, owner, bytes});
  recompute_leased_locked();
  return {true, id, ""};
}

bool DeviceManager::release_lease(uint64_t lease_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = std::find_if(leases_.begin(), leases_.end(),
                         [lease_id](const VramLease& l) { return l.id == lease_id; });
  if (it == leases_.end()) {
    return false;
  }
  leases_.erase(it);
  recompute_leased_locked();
  return true;
}

std::vector<VramLease> DeviceManager::active_leases() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return leases_;
}

int DeviceManager::target_gpu_for_llm() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (devices_.empty()) {
    return -1;
  }
  return devices_[0].index;
}

int DeviceManager::target_gpu_for_media() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (devices_.empty()) {
    return -1;
  }
  if (mode_ == ExecutionMode::Cross && devices_.size() >= 2) {
    return devices_[1].index;
  }
  return devices_[0].index;
}

std::string DeviceManager::to_json() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::ostringstream os;
  os << "{\"mode\":\"" << mode_to_string(mode_) << "\",\"gpus\":[";
  for (size_t i = 0; i < devices_.size(); ++i) {
    const auto& d = devices_[i];
    if (i > 0) os << ",";
    os << "{\"index\":" << d.index
       << ",\"name\":\"" << json::escape(d.name) << "\""
       << ",\"total_vram_bytes\":" << d.total_vram_bytes
       << ",\"free_vram_bytes\":" << d.free_vram_bytes
       << ",\"leased_vram_bytes\":" << d.leased_vram_bytes
       << "}";
  }
  os << "],\"leases\":[";
  for (size_t i = 0; i < leases_.size(); ++i) {
    const auto& l = leases_[i];
    if (i > 0) os << ",";
    os << "{\"id\":" << l.id
       << ",\"gpu_index\":" << l.gpu_index
       << ",\"owner\":\"" << json::escape(l.owner) << "\""
       << ",\"bytes\":" << l.bytes
       << "}";
  }
  os << "]}";
  return os.str();
}

const char* DeviceManager::mode_to_string(ExecutionMode mode) noexcept {
  switch (mode) {
    case ExecutionMode::Split: return "split";
    case ExecutionMode::Cross: return "cross";
  }
  return "unknown";
}

} // namespace felsic
