// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/scheduler.hpp"

#include "felsic/json_utils.hpp"

#include <sstream>

namespace felsic {

JobRoute Scheduler::plan_route_locked(const JobRequest& req) const {
  JobRoute route;
  if (req.model_id.rfind("download:", 0) == 0) {
    route.gpu_index = -1;
    route.accepted = true;
    route.reason = "cpu_download";
    return route;
  }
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

  const int media_gpu = dm_.target_gpu_for_media();
  const int llm_gpu = dm_.target_gpu_for_llm();
  if (llm_gpu >= 0 && llm_gpu != media_gpu) {
    bool llm_busy = false;
    for (const auto& j : jobs_) {
      if ((j.status == JobStatus::Queued || j.status == JobStatus::Running) &&
          j.model_id.rfind("download:", 0) != 0 &&
          (j.kind == JobKind::Chat || j.gpu_index == llm_gpu)) {
        llm_busy = true;
        break;
      }
    }
    if (!llm_busy) {
      const auto devs = dm_.devices();
      const GpuDeviceInfo* llm_dev = nullptr;
      const GpuDeviceInfo* media_dev = nullptr;
      for (const auto& d : devs) {
        if (d.index == llm_gpu) llm_dev = &d;
        if (d.index == media_gpu) media_dev = &d;
      }
      if (llm_dev && media_dev &&
          llm_dev->leased_vram_bytes == 0 &&
          llm_dev->total_vram_bytes > 0 &&
          llm_dev->free_vram_bytes >= (llm_dev->total_vram_bytes * 75ULL) / 100ULL &&
          (llm_dev->free_vram_bytes >= media_dev->free_vram_bytes ||
           media_dev->free_vram_bytes - llm_dev->free_vram_bytes <= (1ULL << 30))) {
        route.gpu_index = llm_gpu;
        route.accepted = true;
        route.reason = "routed_to_idle_primary_gpu";
        return route;
      }
    }
  }

  route.gpu_index = media_gpu;
  route.accepted = (route.gpu_index >= 0);
  route.reason = route.accepted ? "routed_to_media_gpu" : "no_gpu_available";
  return route;
}

JobRoute Scheduler::plan_route(const JobRequest& req) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return plan_route_locked(req);
}

JobRecord Scheduler::submit(const JobRequest& req) {
  std::lock_guard<std::mutex> lock(mutex_);
  const JobRoute route = plan_route_locked(req);
  JobRecord rec;
  rec.id = next_job_id_++;
  rec.kind = req.kind;
  rec.gpu_index = route.gpu_index;
  rec.model_id = req.model_id;
  rec.status = route.accepted ? JobStatus::Queued : JobStatus::Rejected;
  rec.message = route.reason;
  jobs_.push_back(rec);
  return rec;
}

bool Scheduler::update_job(uint64_t id,
                           JobStatus status,
                           const std::string& message,
                           const std::string& output_file,
                           uint64_t elapsed_ms) {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto& j : jobs_) {
    if (j.id == id) {
      j.status = status;
      j.message = message;
      if (!output_file.empty()) {
        j.output_file = output_file;
      }
      if (elapsed_ms > 0 || status == JobStatus::Completed || status == JobStatus::Failed) {
        j.elapsed_ms = elapsed_ms;
      }
      return true;
    }
  }
  return false;
}

std::optional<JobRecord> Scheduler::get_job(uint64_t id) const {
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& j : jobs_) {
    if (j.id == id) {
      return j;
    }
  }
  return std::nullopt;
}

std::vector<JobRecord> Scheduler::list_jobs() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return jobs_;
}

const char* Scheduler::kind_to_string(JobKind kind) noexcept {
  switch (kind) {
    case JobKind::Chat: return "chat";
    case JobKind::Image: return "image";
    case JobKind::Video: return "video";
  }
  return "unknown";
}

const char* Scheduler::status_to_string(JobStatus status) noexcept {
  switch (status) {
    case JobStatus::Queued: return "queued";
    case JobStatus::Running: return "running";
    case JobStatus::Completed: return "completed";
    case JobStatus::Rejected: return "rejected";
    case JobStatus::Failed: return "failed";
  }
  return "unknown";
}

std::string Scheduler::record_to_json(const JobRecord& rec) {
  std::ostringstream os;
  os << "{\"id\":" << rec.id
     << ",\"kind\":\"" << kind_to_string(rec.kind) << "\""
     << ",\"status\":\"" << status_to_string(rec.status) << "\""
     << ",\"gpu_index\":" << rec.gpu_index
     << ",\"model_id\":\"" << json::escape(rec.model_id) << "\""
     << ",\"message\":\"" << json::escape(rec.message) << "\""
     << ",\"output_file\":\"" << json::escape(rec.output_file) << "\""
     << ",\"output_url\":\""
     << (rec.output_file.empty() ? "" : ("/v1/outputs/" + json::escape(rec.output_file))) << "\""
     << ",\"elapsed_ms\":" << rec.elapsed_ms
     << "}";
  return os.str();
}

} // namespace felsic
