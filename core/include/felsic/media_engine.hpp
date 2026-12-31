// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/device_manager.hpp"
#include "felsic/scheduler.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <queue>
#include <string>
#include <thread>

namespace felsic {

struct MediaEngineConfig {
  std::string sd_cli_path;      // e.g. sd-cli.exe (Windows) or sd-cli (Linux)
  std::string klein_dit_path;   // flux-2-klein-9b-Q4_0.gguf
  std::string klein_te_path;    // flux2-klein-9b-uncensored-q4_k_m.gguf
  std::string klein_vae_path;   // ae.safetensors
  std::string output_dir = "outputs";
  uint64_t klein_vram_lease_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL; // Conservative 8 GiB budget
};

struct ImageGenTask {
  uint64_t job_id = 0;
  int gpu_index = -1;
  std::string prompt;
  int width = 512;
  int height = 512;
  int steps = 4;
  double cfg_scale = 1.0;
  int64_t seed = 42;
};

class MediaEngine {
public:
  MediaEngine(DeviceManager& dm, Scheduler& sched, MediaEngineConfig cfg);
  ~MediaEngine();

  bool is_configured() const noexcept;
  const std::string& output_dir() const noexcept { return cfg_.output_dir; }
  std::string status_json() const;

  void start();
  void stop();
  void enqueue(ImageGenTask task);

private:
  void worker_loop();
  void run_task(const ImageGenTask& task);

  DeviceManager& dm_;
  Scheduler& sched_;
  MediaEngineConfig cfg_;

  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::queue<ImageGenTask> queue_;
  std::atomic<bool> running_{false};
  std::thread worker_;
};

} // namespace felsic
