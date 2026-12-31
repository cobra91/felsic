// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/scheduler.hpp"

namespace felsic {

JobRoute Scheduler::plan_route(const JobRequest& req) const {
  JobRoute route;
  if (req.kind == JobKind::Chat) {
    route.gpu_index = dm_.target_gpu_for_llm();
    route.accepted = true;
    route.reason = (route.gpu_index >= 0) ? "routed_to_llm_gpu" : "cpu_fallback";
    return route;
  }

  // Image / Video workloads
  if (dm_.mode() == ExecutionMode::Split && dm_.devices().size() >= 2) {
    route.gpu_index = -1;
    route.accepted = false;
    route.reason = "split_mode_active_switch_to_cross_required";
    return route;
  }

  route.gpu_index = dm_.target_gpu_for_media();
  route.accepted = (route.gpu_index >= 0);
  route.reason = route.accepted ? "routed_to_media_gpu" : "no_gpu_available";
  return route;
}

} // namespace felsic
