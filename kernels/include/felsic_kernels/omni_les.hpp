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

// Dual-GPU Split Mode planner (e.g. 16 GiB RTX 5080 + 16 GiB RTX 4060 Ti = 32 GiB VRAM).
// Places layers [0 .. split_layer - 1] + token embedding on GPU 0 and
// layers [split_layer .. num_layers - 1] + output head on GPU 1, maximizing total resident
// experts first and balanced free VRAM headroom second.
struct LesDualGpuSplitRequest {
  uint64_t gpu0_available_vram_bytes = 0;
  uint64_t gpu1_available_vram_bytes = 0;
  uint64_t vram_reserve_bytes = 1024ULL * 1024ULL * 1024ULL; // 1 GiB per-GPU safety reserve
  uint64_t gpu0_sidecars_bytes = 0;
  uint64_t gpu1_sidecars_bytes = 0;
  uint64_t embed_bytes = 0;
  uint64_t output_head_bytes = 0;
  uint64_t trunk_and_kv_per_layer_bytes = 0;
  uint64_t experts_per_layer_bytes = 0;
  uint32_t num_layers = 40;
  uint32_t experts_per_layer = 256;
  uint32_t forced_split_layer = 0; // 0 = auto-select optimal split_layer in [1, num_layers - 1]
};

struct LesDualGpuSplitPlan {
  bool valid = false;
  bool fits_fully_in_vram = false;
  uint32_t split_layer = 0; // layers [0 .. split_layer - 1] on GPU 0, [split_layer .. N - 1] on GPU 1
  uint32_t gpu0_layers = 0;
  uint32_t gpu1_layers = 0;
  uint32_t gpu0_resident_experts_per_layer = 0;
  uint32_t gpu1_resident_experts_per_layer = 0;
  uint64_t gpu0_vram_used_bytes = 0;
  uint64_t gpu1_vram_used_bytes = 0;
  uint64_t expert_ram_offload_bytes = 0;
};

LesDualGpuSplitPlan compute_les_dual_gpu_split_plan(const LesDualGpuSplitRequest& req) noexcept;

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
// Lifecycle (internal device buffers): acquire_free_slot -> copy into host_buffer -> prefetch_async -> poll_slot -> release_slot.
// Lifecycle (external LRU slab target): acquire_free_slot -> copy into host_buffer -> prefetch_to_device_async -> wait_slot_on_stream -> wait_slot_host/poll_slot -> release_slot.
class LesPinnedRingPrefetcher {
public:
  LesPinnedRingPrefetcher() = default;
  ~LesPinnedRingPrefetcher();

  LesPinnedRingPrefetcher(const LesPinnedRingPrefetcher&) = delete;
  LesPinnedRingPrefetcher& operator=(const LesPinnedRingPrefetcher&) = delete;

  // Initializes num_slots (>= 2) of slot_bytes (> 0) each.
  // When enable_cuda is true and FELSIC_KERNELS_CUDA is defined, allocates pinned host
  // buffers, optional internal device buffers, a non-blocking prefetch stream, and per-slot completion events.
  int init(uint32_t num_slots,
           uint64_t slot_bytes,
           int device_index = 0,
           bool enable_cuda = true,
           bool allocate_device_buffers = true) noexcept;
  void shutdown() noexcept;

  bool is_initialized() const noexcept { return initialized_; }
  bool is_cuda_enabled() const noexcept { return cuda_enabled_; }
  uint32_t num_slots() const noexcept { return static_cast<uint32_t>(slots_.size()); }
  uint64_t slot_bytes() const noexcept { return slot_bytes_; }
  void* prefetch_stream() const noexcept { return prefetch_stream_; }

  // Acquires a Free slot in round-robin order. Returns slot index >= 0, or -1 if none free.
  int acquire_free_slot(uint32_t layer_idx, uint32_t expert_id) noexcept;

  // Returns writable host buffer for a slot (pinned when CUDA is enabled).
  void* host_buffer(uint32_t slot_index) noexcept;

  // Returns internal device buffer pointer for a slot (nullptr in host-only or external-target mode).
  const void* device_buffer(uint32_t slot_index) const noexcept;

  // Schedules an async H2D transfer into this slot's internal device buffer and marks slot InFlight.
  // In host-only mode, marks the slot Ready immediately.
  int prefetch_async(uint32_t slot_index, uint64_t payload_bytes) noexcept;

  // Schedules an async H2D transfer from this slot's pinned host buffer directly into an external
  // caller-owned VRAM destination (e.g. an LRU expert cache victim slot) on prefetch_stream_.
  int prefetch_to_device_async(uint32_t slot_index, void* dst_dev_ptr, uint64_t payload_bytes) noexcept;

  // Instructs prefetch_stream_ to wait on a CUDA event recorded on the compute stream before
  // starting subsequent DMA transfers (prevents overwriting an LRU victim slot still in use).
  int wait_compute_event(void* cuda_event) noexcept;

  // Instructs compute_stream to wait in hardware on slot_index's completion event (zero CPU stall).
  int wait_slot_on_stream(uint32_t slot_index, void* compute_stream) noexcept;

  // Synchronizes on host until an InFlight slot completes (upgrades state to Ready).
  int wait_slot_host(uint32_t slot_index) noexcept;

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
  bool has_dev_buffers_ = false;
  int device_index_ = 0;
  uint64_t slot_bytes_ = 0;
  uint32_t next_slot_ = 0;
  std::vector<LesRingSlotMeta> slots_;
  std::vector<void*> host_ptrs_;
  std::vector<void*> dev_ptrs_;
  std::vector<void*> events_;
  void* prefetch_stream_ = nullptr;
};

// Runtime telemetry for LES 2.0 dynamic LRU expert cache.
struct LesRuntimeStats {
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t evictions = 0;
  uint64_t pcie_transfer_bytes = 0;

  double hit_rate() const noexcept {
    const uint64_t total = hits + misses;
    return (total > 0ULL) ? (static_cast<double>(hits) / static_cast<double>(total)) : 0.0;
  }
};

// Per-expert routing outcome emitted by LesLruExpertCache::resolve_step.
struct LesRouteDecision {
  uint32_t expert_id = 0;
  uint32_t slot_index = 0;        // VRAM cache slot if hit or promoted_to_cache; else ephemeral staging index
  int32_t evicted_expert_id = -1; // >= 0 if an old resident expert was evicted from slot_index
  bool valid = false;
  bool hit = false;
  bool promoted_to_cache = false; // true: DMA into VRAM LRU slot_index; false: ephemeral staging/zero-copy
  bool duplicate_miss = false;    // true: same expert missed earlier in this step (do not DMA twice)
};

// O(1) deterministic per-layer LRU expert cache with two-pass step pinning.
// Guarantees that no expert active in the current step (top_k or CSR prefill batch) can ever be
// evicted by another miss in the same step. Zero heap allocations after init().
class LesLruExpertCache {
public:
  LesLruExpertCache() = default;

  bool init(uint32_t num_layers,
            uint32_t num_experts,
            const std::vector<uint32_t>& slots_per_layer) noexcept;

  bool init_uniform(uint32_t num_layers,
                    uint32_t num_experts,
                    uint32_t slots_per_layer) noexcept;

  void reset() noexcept;

  bool is_initialized() const noexcept { return initialized_; }
  uint32_t num_layers() const noexcept { return num_layers_; }
  uint32_t num_experts() const noexcept { return num_experts_; }
  uint32_t layer_slots(uint32_t layer_idx) const noexcept;

  // Binds an initially resident expert uploaded during model load into a specific VRAM slot.
  bool bind_initial(uint32_t layer_idx, uint32_t expert_id, uint32_t slot_index) noexcept;

  // Non-mutating lookup: returns resident VRAM slot index >= 0, or -1 if not cached.
  int32_t lookup_slot(uint32_t layer_idx, uint32_t expert_id) const noexcept;

  // Resolves `count` expert picks for `layer_idx` in two passes:
  //   Pass 1: Pin & promote all hits (prevents intra-step eviction).
  //   Pass 2: Admit unique misses into free or unpinned LRU slots (or mark ephemeral if all slots pinned).
  // Returns the number of unique misses that require host->device transfer.
  uint32_t resolve_step(uint32_t layer_idx,
                        const int32_t* expert_ids,
                        uint32_t count,
                        LesRouteDecision* out_decisions) noexcept;

  void record_transfer_bytes(uint64_t bytes) noexcept { stats_.pcie_transfer_bytes += bytes; }
  const LesRuntimeStats& stats() const noexcept { return stats_; }
  void reset_stats() noexcept { stats_ = {}; }

private:
  struct LayerState {
    uint32_t num_slots = 0;
    uint32_t unoccupied_slots = 0;
    int32_t head = -1; // MRU
    int32_t tail = -1; // LRU
    std::vector<int32_t> expert_to_slot; // [num_experts], -1 if not resident
    std::vector<int32_t> slot_to_expert; // [num_slots], -1 if unoccupied
    std::vector<int32_t> prev;           // [num_slots]
    std::vector<int32_t> next;           // [num_slots]
    std::vector<uint64_t> pin_epoch;     // [num_slots]
  };

  void move_to_head(LayerState& st, int32_t slot) noexcept;
  int32_t pick_victim_slot(const LayerState& st, uint64_t cur_epoch) const noexcept;

  bool initialized_ = false;
  uint32_t num_layers_ = 0;
  uint32_t num_experts_ = 0;
  uint64_t epoch_ = 0;
  std::vector<LayerState> layers_;
  LesRuntimeStats stats_{};
};

} // namespace felsic::kernels
