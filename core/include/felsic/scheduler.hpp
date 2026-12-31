// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/device_manager.hpp"

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace felsic {

enum class JobKind {
  Chat,
  Image,
  Video
};

enum class JobStatus {
  Queued,
  Running,
  Completed,
  Rejected,
  Failed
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

struct JobRecord {
  uint64_t id = 0;
  JobKind kind = JobKind::Chat;
  JobStatus status = JobStatus::Queued;
  int gpu_index = -1;
  std::string model_id;
  std::string message;
};

class Scheduler {
public:
  explicit Scheduler(DeviceManager& dm) noexcept : dm_(dm) {}

  JobRoute plan_route(const JobRequest& req) const;
  JobRecord submit(const JobRequest& req);
  std::optional<JobRecord> get_job(uint64_t id) const;
  std::vector<JobRecord> list_jobs() const;

  static const char* kind_to_string(JobKind kind) noexcept;
  static const char* status_to_string(JobStatus status) noexcept;
  static std::string record_to_json(const JobRecord& rec);

private:
  DeviceManager& dm_;
  mutable std::mutex mutex_;
  uint64_t next_job_id_ = 1;
  std::vector<JobRecord> jobs_;
};

} // namespace felsic
