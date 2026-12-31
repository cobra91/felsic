// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_les.hpp"

#include <algorithm>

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

} // namespace felsic::kernels
