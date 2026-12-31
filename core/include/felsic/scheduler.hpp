// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/device_manager.hpp"

#include <cstdint>
#include <string>

namespace felsic {

enum class JobKind {
  Chat,
  Image,
  Video
};

struct JobRequest {
  uint64_t id = 0;
  JobKind kind = JobKind::Chat;
  std::string model_id;
  std::string payload_json;
};

struct JobRoute {
  int gpu_index = -1;
  bool accepted = false;
  std::string reason;
};

class Scheduler {
public:
  explicit Scheduler(DeviceManager& dm) noexcept : dm_(dm) {}

  JobRoute plan_route(const JobRequest& req) const;

private:
  DeviceManager& dm_;
};

} // namespace felsic
