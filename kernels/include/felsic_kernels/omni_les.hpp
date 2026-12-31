// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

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

} // namespace felsic::kernels
