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

namespace {

uint64_t sat_add_u64(uint64_t a, uint64_t b) noexcept {
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  return (a > kMax - b) ? kMax : (a + b);
}

uint64_t sat_mul_u64(uint64_t a, uint64_t b) noexcept {
  if (a == 0ULL || b == 0ULL) return 0ULL;
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  return (a > kMax / b) ? kMax : (a * b);
}

} // namespace

LesDualGpuSplitPlan compute_les_dual_gpu_split_plan(const LesDualGpuSplitRequest& req) noexcept {
  LesDualGpuSplitPlan best;
  if (req.num_layers < 2u || req.experts_per_layer == 0u) {
    return best;
  }

  // Overflow-safe ceiling division so non-divisible per-layer byte counts never overestimate resident slots.
  const uint64_t bytes_per_expert =
      (req.experts_per_layer_bytes > 0ULL)
          ? (1ULL + (req.experts_per_layer_bytes - 1ULL) / static_cast<uint64_t>(req.experts_per_layer))
          : 0ULL;
  const uint64_t total_experts_bytes = sat_mul_u64(req.experts_per_layer_bytes, static_cast<uint64_t>(req.num_layers));

  uint32_t s_lo = 1u;
  uint32_t s_hi = req.num_layers - 1u;
  if (req.forced_split_layer != 0u) {
    if (req.forced_split_layer >= req.num_layers) {
      return best;
    }
    s_lo = req.forced_split_layer;
    s_hi = req.forced_split_layer;
  }

  bool have_best = false;
  uint64_t best_resident_total = 0ULL;
  uint64_t best_min_headroom = 0ULL;

  for (uint32_t s = s_lo; s <= s_hi; ++s) {
    const uint32_t n0 = s;
    const uint32_t n1 = req.num_layers - s;

    const uint64_t non_reserve0 = sat_add_u64(
        sat_add_u64(req.gpu0_sidecars_bytes, req.embed_bytes),
        sat_mul_u64(static_cast<uint64_t>(n0), req.trunk_and_kv_per_layer_bytes));
    const uint64_t non_reserve1 = sat_add_u64(
        sat_add_u64(req.gpu1_sidecars_bytes, req.output_head_bytes),
        sat_mul_u64(static_cast<uint64_t>(n1), req.trunk_and_kv_per_layer_bytes));
    const uint64_t fixed0 = sat_add_u64(req.vram_reserve_bytes, non_reserve0);
    const uint64_t fixed1 = sat_add_u64(req.vram_reserve_bytes, non_reserve1);

    if (req.gpu0_available_vram_bytes < fixed0 || req.gpu1_available_vram_bytes < fixed1) {
      // Allow forced split even under extreme memory pressure (0 resident experts), but skip infeasible auto splits
      if (req.forced_split_layer == 0u) {
        continue;
      }
    }

    const uint64_t usable0 =
        (req.gpu0_available_vram_bytes > fixed0) ? (req.gpu0_available_vram_bytes - fixed0) : 0ULL;
    const uint64_t usable1 =
        (req.gpu1_available_vram_bytes > fixed1) ? (req.gpu1_available_vram_bytes - fixed1) : 0ULL;

    const uint64_t need0 = sat_mul_u64(static_cast<uint64_t>(n0), req.experts_per_layer_bytes);
    const uint64_t need1 = sat_mul_u64(static_cast<uint64_t>(n1), req.experts_per_layer_bytes);

    uint32_t res0 = req.experts_per_layer;
    uint64_t exp0_used = need0;
    if (usable0 < need0) {
      res0 = (bytes_per_expert > 0ULL)
                 ? static_cast<uint32_t>(std::min<uint64_t>(
                       req.experts_per_layer - 1u, (usable0 / bytes_per_expert) / static_cast<uint64_t>(n0)))
                 : 0u;
      exp0_used = sat_mul_u64(sat_mul_u64(static_cast<uint64_t>(res0), static_cast<uint64_t>(n0)), bytes_per_expert);
    }

    uint32_t res1 = req.experts_per_layer;
    uint64_t exp1_used = need1;
    if (usable1 < need1) {
      res1 = (bytes_per_expert > 0ULL)
                 ? static_cast<uint32_t>(std::min<uint64_t>(
                       req.experts_per_layer - 1u, (usable1 / bytes_per_expert) / static_cast<uint64_t>(n1)))
                 : 0u;
      exp1_used = sat_mul_u64(sat_mul_u64(static_cast<uint64_t>(res1), static_cast<uint64_t>(n1)), bytes_per_expert);
    }

    const uint64_t used0 = sat_add_u64(non_reserve0, exp0_used);
    const uint64_t used1 = sat_add_u64(non_reserve1, exp1_used);
    const uint64_t headroom0 = (usable0 > exp0_used) ? (usable0 - exp0_used) : 0ULL;
    const uint64_t headroom1 = (usable1 > exp1_used) ? (usable1 - exp1_used) : 0ULL;
    const uint64_t min_headroom = std::min(headroom0, headroom1);
    const uint64_t res_total = sat_add_u64(sat_mul_u64(static_cast<uint64_t>(n0), res0),
                                           sat_mul_u64(static_cast<uint64_t>(n1), res1));

    if (!have_best || res_total > best_resident_total ||
        (res_total == best_resident_total && min_headroom > best_min_headroom)) {
      have_best = true;
      best_resident_total = res_total;
      best_min_headroom = min_headroom;

      best.valid = true;
      best.fits_fully_in_vram = (res0 == req.experts_per_layer && res1 == req.experts_per_layer &&
                                 req.gpu0_available_vram_bytes >= fixed0 && usable0 >= need0 &&
                                 req.gpu1_available_vram_bytes >= fixed1 && usable1 >= need1);
      best.split_layer = s;
      best.gpu0_layers = n0;
      best.gpu1_layers = n1;
      best.gpu0_resident_experts_per_layer = res0;
      best.gpu1_resident_experts_per_layer = res1;
      best.gpu0_vram_used_bytes = used0;
      best.gpu1_vram_used_bytes = used1;
      const uint64_t total_exp_used = sat_add_u64(exp0_used, exp1_used);
      best.expert_ram_offload_bytes =
          (total_experts_bytes > total_exp_used) ? (total_experts_bytes - total_exp_used) : 0ULL;
    }
  }

  return best;
}

LesPinnedRingPrefetcher::~LesPinnedRingPrefetcher() {
  shutdown();
}

int LesPinnedRingPrefetcher::init(uint32_t num_slots,
                                  uint64_t slot_bytes,
                                  int device_index,
                                  bool enable_cuda,
                                  bool allocate_device_buffers) noexcept {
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
  has_dev_buffers_ = false;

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
        (void)cudaGetLastError();
        shutdown();
        return -5;
      }
      host_ptrs_[i] = hp;
      if (allocate_device_buffers) {
        if (cudaMalloc(&dp, bytes) != cudaSuccess) {
          (void)cudaGetLastError();
          shutdown();
          return -6;
        }
        dev_ptrs_[i] = dp;
      }
      if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        shutdown();
        return -7;
      }
      events_[i] = static_cast<void*>(ev);
    }
    has_dev_buffers_ = allocate_device_buffers;
    cuda_enabled_ = true;
    initialized_ = true;
    return 0;
  }
#else
  (void)enable_cuda;
  (void)allocate_device_buffers;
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
  has_dev_buffers_ = false;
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
    if (!has_dev_buffers_ || dev_ptrs_[slot_index] == nullptr) return -7;
    return prefetch_to_device_async(slot_index, dev_ptrs_[slot_index], payload_bytes);
  }
#endif

  slots_[slot_index].payload_bytes = payload_bytes;
  slots_[slot_index].state = LesSlotState::Ready;
  return 0;
}

int LesPinnedRingPrefetcher::prefetch_to_device_async(uint32_t slot_index,
                                                      void* dst_dev_ptr,
                                                      uint64_t payload_bytes) noexcept {
  if (!initialized_ || slot_index >= slots_.size()) return -1;
  if (payload_bytes == 0 || payload_bytes > slot_bytes_) return -2;
  if (slots_[slot_index].state != LesSlotState::Acquired) return -6;

#ifdef FELSIC_KERNELS_CUDA
  if (cuda_enabled_) {
    if (dst_dev_ptr == nullptr) return -7;
    if (cudaSetDevice(device_index_) != cudaSuccess) return -3;
    cudaStream_t stream = static_cast<cudaStream_t>(prefetch_stream_);
    cudaEvent_t ev = static_cast<cudaEvent_t>(events_[slot_index]);
    if (cudaMemcpyAsync(dst_dev_ptr,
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
#else
  (void)dst_dev_ptr;
#endif

  slots_[slot_index].payload_bytes = payload_bytes;
  slots_[slot_index].state = LesSlotState::Ready;
  return 0;
}

int LesPinnedRingPrefetcher::wait_compute_event(void* cuda_event) noexcept {
  if (!initialized_) return -1;
#ifdef FELSIC_KERNELS_CUDA
  if (cuda_enabled_ && cuda_event != nullptr) {
    if (cudaSetDevice(device_index_) != cudaSuccess) return -3;
    if (cudaStreamWaitEvent(static_cast<cudaStream_t>(prefetch_stream_),
                            static_cast<cudaEvent_t>(cuda_event),
                            0) != cudaSuccess) {
      return -4;
    }
  }
#else
  (void)cuda_event;
#endif
  return 0;
}

int LesPinnedRingPrefetcher::wait_slot_on_stream(uint32_t slot_index, void* compute_stream) noexcept {
  if (!initialized_ || slot_index >= slots_.size()) return -1;
  if (slots_[slot_index].state == LesSlotState::Free || slots_[slot_index].state == LesSlotState::Acquired) {
    return -2;
  }
#ifdef FELSIC_KERNELS_CUDA
  if (cuda_enabled_) {
    if (cudaSetDevice(device_index_) != cudaSuccess) return -3;
    cudaEvent_t ev = static_cast<cudaEvent_t>(events_[slot_index]);
    if (cudaStreamWaitEvent(static_cast<cudaStream_t>(compute_stream), ev, 0) != cudaSuccess) {
      return -4;
    }
  }
#else
  (void)compute_stream;
#endif
  return 0;
}

int LesPinnedRingPrefetcher::wait_slot_host(uint32_t slot_index) noexcept {
  if (!initialized_ || slot_index >= slots_.size()) return -1;
  if (slots_[slot_index].state == LesSlotState::Ready) return 0;
  if (slots_[slot_index].state != LesSlotState::InFlight) return -2;
#ifdef FELSIC_KERNELS_CUDA
  if (cuda_enabled_) {
    if (cudaSetDevice(device_index_) != cudaSuccess) return -3;
    cudaEvent_t ev = static_cast<cudaEvent_t>(events_[slot_index]);
    if (cudaEventSynchronize(ev) != cudaSuccess) return -4;
    slots_[slot_index].state = LesSlotState::Ready;
    return 0;
  }
#endif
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

// ============================================================================
// LesLruExpertCache: O(1) Per-Layer LRU Expert Cache with Two-Pass Step Pinning
// ============================================================================

bool LesLruExpertCache::init(uint32_t num_layers,
                             uint32_t num_experts,
                             const std::vector<uint32_t>& slots_per_layer) noexcept {
  reset();
  if (num_layers == 0u || num_experts == 0u || slots_per_layer.size() != num_layers) {
    return false;
  }
  if (num_experts > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    return false;
  }

  try {
    layers_.resize(num_layers);
    for (uint32_t l = 0u; l < num_layers; ++l) {
      const uint32_t ns = std::min(slots_per_layer[l], num_experts);
      auto& st = layers_[l];
      st.num_slots = ns;
      st.unoccupied_slots = ns;
      st.expert_to_slot.assign(num_experts, -1);
      st.slot_to_expert.assign(ns, -1);
      st.prev.assign(ns, -1);
      st.next.assign(ns, -1);
      st.pin_epoch.assign(ns, 0ULL);
      if (ns > 0u) {
        st.head = 0;
        st.tail = static_cast<int32_t>(ns - 1u);
        for (uint32_t s = 0u; s < ns; ++s) {
          st.prev[s] = (s > 0u) ? static_cast<int32_t>(s - 1u) : -1;
          st.next[s] = (s + 1u < ns) ? static_cast<int32_t>(s + 1u) : -1;
        }
      }
    }
  } catch (const std::bad_alloc&) {
    reset();
    return false;
  }

  num_layers_ = num_layers;
  num_experts_ = num_experts;
  epoch_ = 0ULL;
  stats_ = {};
  initialized_ = true;
  return true;
}

bool LesLruExpertCache::init_uniform(uint32_t num_layers,
                                     uint32_t num_experts,
                                     uint32_t slots_per_layer) noexcept {
  try {
    std::vector<uint32_t> counts(num_layers, slots_per_layer);
    return init(num_layers, num_experts, counts);
  } catch (const std::bad_alloc&) {
    return false;
  }
}

void LesLruExpertCache::reset() noexcept {
  layers_.clear();
  num_layers_ = 0u;
  num_experts_ = 0u;
  epoch_ = 0ULL;
  stats_ = {};
  initialized_ = false;
}

uint32_t LesLruExpertCache::layer_slots(uint32_t layer_idx) const noexcept {
  if (!initialized_ || layer_idx >= layers_.size()) return 0u;
  return layers_[layer_idx].num_slots;
}

bool LesLruExpertCache::bind_initial(uint32_t layer_idx, uint32_t expert_id, uint32_t slot_index) noexcept {
  if (!initialized_ || layer_idx >= layers_.size() || expert_id >= num_experts_) return false;
  auto& st = layers_[layer_idx];
  if (slot_index >= st.num_slots) return false;

  // Unbind any prior owner of this slot or prior slot of this expert
  const int32_t prev_exp = st.slot_to_expert[slot_index];
  if (prev_exp >= 0 && static_cast<uint32_t>(prev_exp) < num_experts_) {
    st.expert_to_slot[static_cast<size_t>(prev_exp)] = -1;
    ++st.unoccupied_slots;
  }
  const int32_t prev_slot = st.expert_to_slot[expert_id];
  if (prev_slot >= 0 && static_cast<uint32_t>(prev_slot) < st.num_slots) {
    st.slot_to_expert[static_cast<size_t>(prev_slot)] = -1;
    ++st.unoccupied_slots;
  }

  st.slot_to_expert[slot_index] = static_cast<int32_t>(expert_id);
  st.expert_to_slot[expert_id] = static_cast<int32_t>(slot_index);
  if (st.unoccupied_slots > 0u) --st.unoccupied_slots;
  return true;
}

int32_t LesLruExpertCache::lookup_slot(uint32_t layer_idx, uint32_t expert_id) const noexcept {
  if (!initialized_ || layer_idx >= layers_.size() || expert_id >= num_experts_) return -1;
  return layers_[layer_idx].expert_to_slot[expert_id];
}

void LesLruExpertCache::move_to_head(LayerState& st, int32_t slot) noexcept {
  if (slot < 0 || slot == st.head) return;
  const int32_t p = st.prev[static_cast<size_t>(slot)];
  const int32_t n = st.next[static_cast<size_t>(slot)];
  if (p >= 0) st.next[static_cast<size_t>(p)] = n;
  if (n >= 0) st.prev[static_cast<size_t>(n)] = p;
  if (slot == st.tail) st.tail = p;

  st.prev[static_cast<size_t>(slot)] = -1;
  st.next[static_cast<size_t>(slot)] = st.head;
  if (st.head >= 0) st.prev[static_cast<size_t>(st.head)] = slot;
  st.head = slot;
  if (st.tail < 0) st.tail = slot;
}

int32_t LesLruExpertCache::pick_victim_slot(const LayerState& st, uint64_t cur_epoch) const noexcept {
  // Fast O(1) steady-state path: when all slots are occupied, return the first unpinned LRU slot from tail!
  if (st.unoccupied_slots == 0u) {
    for (int32_t s = st.tail; s >= 0; s = st.prev[static_cast<size_t>(s)]) {
      if (st.pin_epoch[static_cast<size_t>(s)] != cur_epoch) {
        return s;
      }
    }
    return -1;
  }
  // Warmup path while unoccupied slots exist: prefer any unoccupied unpinned slot, else oldest unpinned LRU slot.
  int32_t fallback_lru = -1;
  for (int32_t s = st.tail; s >= 0; s = st.prev[static_cast<size_t>(s)]) {
    if (st.pin_epoch[static_cast<size_t>(s)] == cur_epoch) {
      continue;
    }
    if (st.slot_to_expert[static_cast<size_t>(s)] < 0) {
      return s;
    }
    if (fallback_lru < 0) {
      fallback_lru = s;
    }
  }
  return fallback_lru;
}

uint32_t LesLruExpertCache::resolve_step(uint32_t layer_idx,
                                         const int32_t* expert_ids,
                                         uint32_t count,
                                         LesRouteDecision* out_decisions) noexcept {
  if (!initialized_ || layer_idx >= layers_.size() || !expert_ids || !out_decisions || count == 0u) {
    return 0u;
  }
  auto& st = layers_[layer_idx];
  ++epoch_;
  if (epoch_ == 0ULL) {
    for (auto& ly : layers_) {
      std::fill(ly.pin_epoch.begin(), ly.pin_epoch.end(), 0ULL);
    }
    epoch_ = 1ULL;
  }
  const uint64_t cur_epoch = epoch_;

  // Pass 1: Validate IDs, pin all resident hits, and promote hits to MRU.
  for (uint32_t i = 0u; i < count; ++i) {
    auto& d = out_decisions[i];
    d = LesRouteDecision{};
    const int32_t ei = expert_ids[i];
    if (ei < 0 || static_cast<uint32_t>(ei) >= num_experts_) {
      continue;
    }
    const uint32_t e = static_cast<uint32_t>(ei);
    d.valid = true;
    d.expert_id = e;
    const int32_t slot = st.expert_to_slot[e];
    if (slot >= 0) {
      d.hit = true;
      d.slot_index = static_cast<uint32_t>(slot);
      d.promoted_to_cache = false;
      st.pin_epoch[static_cast<size_t>(slot)] = cur_epoch;
      move_to_head(st, slot);
      ++stats_.hits;
    }
  }

  // Pass 2: Resolve misses with intra-step deduplication & pin-guarded LRU eviction.
  uint32_t unique_misses = 0u;
  uint32_t ephemeral_slot = 0u;
  for (uint32_t i = 0u; i < count; ++i) {
    auto& d = out_decisions[i];
    if (!d.valid || d.hit) continue;

    // Check if the same expert already missed earlier in this exact step
    int32_t prior_idx = -1;
    for (uint32_t j = 0u; j < i; ++j) {
      if (out_decisions[j].valid && !out_decisions[j].hit && out_decisions[j].expert_id == d.expert_id) {
        prior_idx = static_cast<int32_t>(j);
        break;
      }
    }
    if (prior_idx >= 0) {
      const auto& prev_d = out_decisions[static_cast<size_t>(prior_idx)];
      d.slot_index = prev_d.slot_index;
      d.promoted_to_cache = prev_d.promoted_to_cache;
      d.evicted_expert_id = -1;
      d.duplicate_miss = true;
      ++stats_.misses;
      continue;
    }

    ++stats_.misses;
    ++unique_misses;

    const int32_t victim = (st.num_slots > 0u) ? pick_victim_slot(st, cur_epoch) : -1;
    if (victim >= 0) {
      const int32_t old_exp = st.slot_to_expert[static_cast<size_t>(victim)];
      if (old_exp >= 0 && static_cast<uint32_t>(old_exp) < num_experts_) {
        st.expert_to_slot[static_cast<size_t>(old_exp)] = -1;
        d.evicted_expert_id = old_exp;
        ++stats_.evictions;
      } else if (st.unoccupied_slots > 0u) {
        --st.unoccupied_slots;
      }
      st.slot_to_expert[static_cast<size_t>(victim)] = static_cast<int32_t>(d.expert_id);
      st.expert_to_slot[d.expert_id] = victim;
      st.pin_epoch[static_cast<size_t>(victim)] = cur_epoch;
      move_to_head(st, victim);

      d.slot_index = static_cast<uint32_t>(victim);
      d.promoted_to_cache = true;
    } else {
      // Zero cache slots on this layer or all slots already pinned by active picks in this step:
      // route through caller's ephemeral staging buffer without evicting any active expert!
      d.slot_index = ephemeral_slot++;
      d.promoted_to_cache = false;
      d.evicted_expert_id = -1;
    }
  }

  return unique_misses;
}

} // namespace felsic::kernels
