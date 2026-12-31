// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_les.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <new>

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

namespace felsic::kernels {

LesPlacementPlan compute_les_placement_plan(const LesBudgetRequest& req) noexcept {
  LesPlacementPlan plan;
  const uint64_t fixed_cost = req.vram_reserve_bytes + req.trunk_and_kv_bytes + req.sidecars_bytes;
  if (req.available_vram_bytes <= fixed_cost || req.num_layers == 0 || req.experts_per_layer == 0) {
    plan.expert_ram_offload_bytes = req.model_experts_total_bytes;
    plan.streamed_experts_per_layer = req.experts_per_layer;
    return plan;
  }

  const uint64_t usable_for_experts = req.available_vram_bytes - fixed_cost;
  if (usable_for_experts >= req.model_experts_total_bytes) {
    plan.fits_fully_in_vram = true;
    plan.expert_vram_budget_bytes = req.model_experts_total_bytes;
    plan.expert_ram_offload_bytes = 0;
    plan.resident_experts_per_layer = req.experts_per_layer;
    plan.streamed_experts_per_layer = 0;
    return plan;
  }

  const uint64_t total_slots = static_cast<uint64_t>(req.num_layers) * req.experts_per_layer;
  const uint64_t bytes_per_expert = std::max<uint64_t>(1, req.model_experts_total_bytes / total_slots);
  const uint64_t slots_in_vram = usable_for_experts / bytes_per_expert;
  const uint32_t per_layer_resident = static_cast<uint32_t>(
      std::min<uint64_t>(req.experts_per_layer, slots_in_vram / req.num_layers));

  plan.fits_fully_in_vram = false;
  plan.resident_experts_per_layer = per_layer_resident;
  plan.streamed_experts_per_layer = req.experts_per_layer - per_layer_resident;
  plan.expert_vram_budget_bytes = static_cast<uint64_t>(per_layer_resident) * req.num_layers * bytes_per_expert;
  plan.expert_ram_offload_bytes =
      (req.model_experts_total_bytes > plan.expert_vram_budget_bytes)
          ? (req.model_experts_total_bytes - plan.expert_vram_budget_bytes)
          : 0;
  return plan;
}

LesPinnedRingPrefetcher::~LesPinnedRingPrefetcher() {
  shutdown();
}

int LesPinnedRingPrefetcher::init(uint32_t num_slots,
                                  uint64_t slot_bytes,
                                  int device_index,
                                  bool enable_cuda) noexcept {
  shutdown();
  if (num_slots < 2 || num_slots > static_cast<uint32_t>(std::numeric_limits<int>::max()) || slot_bytes == 0) {
    return -1;
  }
  if (slot_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return -1;

  try {
    slots_.resize(num_slots);
    host_ptrs_.assign(num_slots, nullptr);
    dev_ptrs_.assign(num_slots, nullptr);
    events_.assign(num_slots, nullptr);
  } catch (const std::bad_alloc&) {
    shutdown();
    return -2;
  }

  for (uint32_t i = 0; i < num_slots; ++i) {
    slots_[i].slot_index = i;
    slots_[i].state = LesSlotState::Free;
  }

  slot_bytes_ = slot_bytes;
  device_index_ = device_index;
  next_slot_ = 0;

#ifdef FELSIC_KERNELS_CUDA
  if (enable_cuda) {
    if (cudaSetDevice(device_index_) != cudaSuccess) {
      shutdown();
      return -3;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
      shutdown();
      return -4;
    }
    prefetch_stream_ = static_cast<void*>(stream);

    const size_t bytes = static_cast<size_t>(slot_bytes_);
    for (uint32_t i = 0; i < num_slots; ++i) {
      void* hp = nullptr;
      void* dp = nullptr;
      cudaEvent_t ev = nullptr;
      if (cudaHostAlloc(&hp, bytes, cudaHostAllocDefault) != cudaSuccess) {
        shutdown();
        return -5;
      }
      host_ptrs_[i] = hp;
      if (cudaMalloc(&dp, bytes) != cudaSuccess) {
        shutdown();
        return -6;
      }
      dev_ptrs_[i] = dp;
      if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        shutdown();
        return -7;
      }
      events_[i] = static_cast<void*>(ev);
    }
    cuda_enabled_ = true;
    initialized_ = true;
    return 0;
  }
#else
  (void)enable_cuda;
#endif

  const size_t bytes = static_cast<size_t>(slot_bytes_);
  for (uint32_t i = 0; i < num_slots; ++i) {
    void* hp = std::malloc(bytes);
    if (!hp) {
      shutdown();
      return -5;
    }
    host_ptrs_[i] = hp;
  }
  cuda_enabled_ = false;
  initialized_ = true;
  return 0;
}

void LesPinnedRingPrefetcher::shutdown() noexcept {
#ifdef FELSIC_KERNELS_CUDA
  if (cuda_enabled_ || prefetch_stream_ != nullptr) {
    (void)cudaSetDevice(device_index_);
    if (prefetch_stream_ != nullptr) {
      cudaStream_t s = static_cast<cudaStream_t>(prefetch_stream_);
      (void)cudaStreamSynchronize(s);
    }
    for (void*& ev_ptr : events_) {
      if (ev_ptr != nullptr) {
        (void)cudaEventDestroy(static_cast<cudaEvent_t>(ev_ptr));
        ev_ptr = nullptr;
      }
    }
    for (void*& dp : dev_ptrs_) {
      if (dp != nullptr) {
        (void)cudaFree(dp);
        dp = nullptr;
      }
    }
    for (void*& hp : host_ptrs_) {
      if (hp != nullptr) {
        (void)cudaFreeHost(hp);
        hp = nullptr;
      }
    }
    if (prefetch_stream_ != nullptr) {
      (void)cudaStreamDestroy(static_cast<cudaStream_t>(prefetch_stream_));
      prefetch_stream_ = nullptr;
    }
  } else
#endif
  {
    for (void*& hp : host_ptrs_) {
      if (hp != nullptr) {
        std::free(hp);
        hp = nullptr;
      }
    }
  }

  slots_.clear();
  host_ptrs_.clear();
  dev_ptrs_.clear();
  events_.clear();
  slot_bytes_ = 0;
  next_slot_ = 0;
  cuda_enabled_ = false;
  initialized_ = false;
}

int LesPinnedRingPrefetcher::acquire_free_slot(uint32_t layer_idx, uint32_t expert_id) noexcept {
  if (!initialized_ || slots_.empty()) return -1;
  const uint32_t n = static_cast<uint32_t>(slots_.size());
  for (uint32_t offset = 0; offset < n; ++offset) {
    const uint32_t idx = (next_slot_ + offset) % n;
    if (slots_[idx].state == LesSlotState::Free) {
      slots_[idx].layer_idx = layer_idx;
      slots_[idx].expert_id = expert_id;
      slots_[idx].payload_bytes = 0;
      slots_[idx].state = LesSlotState::Acquired;
      next_slot_ = (idx + 1u) % n;
      return static_cast<int>(idx);
    }
  }
  return -1;
}

void* LesPinnedRingPrefetcher::host_buffer(uint32_t slot_index) noexcept {
  if (!initialized_ || slot_index >= host_ptrs_.size()) return nullptr;
  return host_ptrs_[slot_index];
}

const void* LesPinnedRingPrefetcher::device_buffer(uint32_t slot_index) const noexcept {
  if (!initialized_ || slot_index >= dev_ptrs_.size()) return nullptr;
  return dev_ptrs_[slot_index];
}

int LesPinnedRingPrefetcher::prefetch_async(uint32_t slot_index, uint64_t payload_bytes) noexcept {
  if (!initialized_ || slot_index >= slots_.size()) return -1;
  if (payload_bytes == 0 || payload_bytes > slot_bytes_) return -2;
  if (slots_[slot_index].state != LesSlotState::Acquired) return -6;

#ifdef FELSIC_KERNELS_CUDA
  if (cuda_enabled_) {
    if (cudaSetDevice(device_index_) != cudaSuccess) return -3;
    cudaStream_t stream = static_cast<cudaStream_t>(prefetch_stream_);
    cudaEvent_t ev = static_cast<cudaEvent_t>(events_[slot_index]);
    if (cudaMemcpyAsync(dev_ptrs_[slot_index],
                        host_ptrs_[slot_index],
                        static_cast<size_t>(payload_bytes),
                        cudaMemcpyHostToDevice,
                        stream) != cudaSuccess) {
      return -4;
    }
    if (cudaEventRecord(ev, stream) != cudaSuccess) {
      return -5;
    }
    slots_[slot_index].payload_bytes = payload_bytes;
    slots_[slot_index].state = LesSlotState::InFlight;
    return 0;
  }
#endif

  slots_[slot_index].payload_bytes = payload_bytes;
  slots_[slot_index].state = LesSlotState::Ready;
  return 0;
}

int LesPinnedRingPrefetcher::poll_slot(uint32_t slot_index) noexcept {
  if (!initialized_ || slot_index >= slots_.size()) return -1;
  if (slots_[slot_index].state == LesSlotState::Ready) return 1;
  if (slots_[slot_index].state == LesSlotState::Free || slots_[slot_index].state == LesSlotState::Acquired) return -2;

#ifdef FELSIC_KERNELS_CUDA
  if (cuda_enabled_) {
    if (cudaSetDevice(device_index_) != cudaSuccess) return -3;
    cudaEvent_t ev = static_cast<cudaEvent_t>(events_[slot_index]);
    const cudaError_t q = cudaEventQuery(ev);
    if (q == cudaSuccess) {
      slots_[slot_index].state = LesSlotState::Ready;
      return 1;
    }
    if (q == cudaErrorNotReady) {
      return 0;
    }
    return -3;
  }
#endif

  slots_[slot_index].state = LesSlotState::Ready;
  return 1;
}

int LesPinnedRingPrefetcher::find_ready(uint32_t layer_idx, uint32_t expert_id) noexcept {
  if (!initialized_) return -1;
  for (uint32_t i = 0; i < slots_.size(); ++i) {
    if (slots_[i].state == LesSlotState::InFlight) {
      (void)poll_slot(i);
    }
    if (slots_[i].state == LesSlotState::Ready &&
        slots_[i].layer_idx == layer_idx &&
        slots_[i].expert_id == expert_id) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

int LesPinnedRingPrefetcher::release_slot(uint32_t slot_index) noexcept {
  if (!initialized_ || slot_index >= slots_.size()) return -1;
  if (slots_[slot_index].state == LesSlotState::InFlight) {
    return -2;
  }
  slots_[slot_index].state = LesSlotState::Free;
  slots_[slot_index].layer_idx = 0;
  slots_[slot_index].expert_id = 0;
  slots_[slot_index].payload_bytes = 0;
  return 0;
}

bool LesPinnedRingPrefetcher::get_slot_meta(uint32_t slot_index, LesRingSlotMeta& out) const noexcept {
  if (!initialized_ || slot_index >= slots_.size()) return false;
  out = slots_[slot_index];
  return true;
}

} // namespace felsic::kernels
