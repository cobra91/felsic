// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>
#include <vector>

namespace felsic::kernels {

struct LesBudgetRequest {
  uint64_t available_vram_bytes = 0;
  uint64_t vram_reserve_bytes = 1024ULL * 1024ULL * 1024ULL; // 1 GiB safety reserve
  uint64_t trunk_and_kv_bytes = 0;
  uint64_t sidecars_bytes = 0;
  uint64_t model_experts_total_bytes = 0;
  uint32_t num_layers = 40;
  uint32_t experts_per_layer = 256;
};

struct LesPlacementPlan {
  bool fits_fully_in_vram = false;
  uint64_t expert_vram_budget_bytes = 0;
  uint64_t expert_ram_offload_bytes = 0;
  uint32_t resident_experts_per_layer = 0;
  uint32_t streamed_experts_per_layer = 0;
};

// Computes deterministic VRAM-resident vs RAM-streamed expert budget for Lookahead Expert Scheduling (LES 2.0).
LesPlacementPlan compute_les_placement_plan(const LesBudgetRequest& req) noexcept;

enum class LesSlotState : uint8_t {
  Free = 0,
  Acquired = 1,
  InFlight = 2,
  Ready = 3,
};

struct LesRingSlotMeta {
  uint32_t slot_index = 0;
  uint32_t layer_idx = 0;
  uint32_t expert_id = 0;
  uint64_t payload_bytes = 0;
  LesSlotState state = LesSlotState::Free;
};

// Deterministic pinned-host -> device ring buffer for LES 2.0 async expert prefetching.
// Not internally synchronized: callers must use a single thread or external synchronization.
// Lifecycle: acquire_free_slot -> copy into host_buffer -> prefetch_async -> poll_slot -> release_slot.
class LesPinnedRingPrefetcher {
public:
  LesPinnedRingPrefetcher() = default;
  ~LesPinnedRingPrefetcher();

  LesPinnedRingPrefetcher(const LesPinnedRingPrefetcher&) = delete;
  LesPinnedRingPrefetcher& operator=(const LesPinnedRingPrefetcher&) = delete;

  // Initializes num_slots (>= 2) of slot_bytes (> 0) each.
  // When enable_cuda is true and FELSIC_KERNELS_CUDA is defined, allocates pinned host
  // buffers, device buffers, a non-blocking prefetch stream, and per-slot completion events.
  int init(uint32_t num_slots, uint64_t slot_bytes, int device_index = 0, bool enable_cuda = true) noexcept;
  void shutdown() noexcept;

  bool is_initialized() const noexcept { return initialized_; }
  bool is_cuda_enabled() const noexcept { return cuda_enabled_; }
  uint32_t num_slots() const noexcept { return static_cast<uint32_t>(slots_.size()); }
  uint64_t slot_bytes() const noexcept { return slot_bytes_; }

  // Acquires a Free slot in round-robin order. Returns slot index >= 0, or -1 if none free.
  int acquire_free_slot(uint32_t layer_idx, uint32_t expert_id) noexcept;

  // Returns writable host buffer for a slot (pinned when CUDA is enabled).
  void* host_buffer(uint32_t slot_index) noexcept;

  // Returns device buffer pointer for a slot (nullptr in host-only mode).
  const void* device_buffer(uint32_t slot_index) const noexcept;

  // Schedules an async H2D transfer for payload_bytes (<= slot_bytes) and marks slot InFlight.
  // In host-only mode, marks the slot Ready immediately.
  int prefetch_async(uint32_t slot_index, uint64_t payload_bytes) noexcept;

  // Polls completion of an InFlight slot without blocking. Upgrades state to Ready when done.
  // Returns 1 if Ready, 0 if still InFlight, or < 0 on error / invalid slot.
  int poll_slot(uint32_t slot_index) noexcept;

  // Finds a Ready slot matching (layer_idx, expert_id), or returns -1.
  int find_ready(uint32_t layer_idx, uint32_t expert_id) noexcept;

  // Releases a slot back to Free state.
  int release_slot(uint32_t slot_index) noexcept;

  // Copies slot metadata snapshot if slot_index is valid.
  bool get_slot_meta(uint32_t slot_index, LesRingSlotMeta& out) const noexcept;

private:
  bool initialized_ = false;
  bool cuda_enabled_ = false;
  int device_index_ = 0;
  uint64_t slot_bytes_ = 0;
  uint32_t next_slot_ = 0;
  std::vector<LesRingSlotMeta> slots_;
  std::vector<void*> host_ptrs_;
  std::vector<void*> dev_ptrs_;
  std::vector<void*> events_;
  void* prefetch_stream_ = nullptr;
};

} // namespace felsic::kernels
