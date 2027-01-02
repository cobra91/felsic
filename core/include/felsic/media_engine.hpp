// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/device_manager.hpp"
#include "felsic/scheduler.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>

namespace felsic {

struct MediaEngineConfig {
  std::string sd_cli_path;        // Deprecated / unused (zero sd-cli native runtime)
  std::string klein_dit_path;     // flux-2-klein-9b-Q4_0.gguf (100% native C++/CUDA)
  std::string klein_te_path;      // flux2-klein-9b-uncensored-q4_k_m.gguf
  std::string klein_vae_path;     // ae.safetensors
  std::string h3_img_dit_path;    // minimax_h3_image_pruned-*.gguf
  std::string h3_vid_dit_path;    // minimax_h3_fl2va_turbo_8step_*.gguf
  std::string h3_te_path;         // Qwen3-VL-32B-*-H3-*.gguf
  std::string h3_img_vae_path;    // minimax_h3_image_vae_fp16.safetensors
  std::string h3_vid_vae_path;    // minimax_h3_video_vae_fp16.safetensors
  std::string h3_audio_vae_path;  // minimax_h3_audio_vae_fp32.safetensors
  std::string ffmpeg_path;        // Optional ffmpeg binary for MP4 transcode
  std::string output_dir = "outputs";
  std::string models_dir = "models";
  uint64_t klein_vram_lease_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL; // Conservative 8 GiB budget
  uint64_t h3_vram_lease_bytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;   // H3 8-step turbo video budget
};

struct ImageGenTask {
  uint64_t job_id = 0;
  int gpu_index = -1;
  bool use_h3 = false;
  bool is_video = false;
  std::string prompt;
  int width = 512;
  int height = 512;
  int steps = 4;
  int video_frames = 81;
  int fps = 16;
  double cfg_scale = 1.0;
  int64_t seed = 42;
};

class MediaEngine {
public:
  MediaEngine(DeviceManager& dm, Scheduler& sched, MediaEngineConfig cfg);
  ~MediaEngine();

  bool is_configured() const noexcept;
  bool is_h3_image_configured() const noexcept;
  bool is_h3_video_configured() const noexcept;
  const std::string& output_dir() const noexcept { return cfg_.output_dir; }
  const std::string& models_dir() const noexcept { return cfg_.models_dir; }
  bool is_catalog_id_installed(const std::string& catalog_id) const noexcept;
  bool is_catalog_id_supported(const std::string& catalog_id) const noexcept;
  bool start_model_download(const std::string& catalog_id, uint64_t job_id, std::string& error);
  bool import_local_model(const std::string& catalog_id, const std::string& local_path, std::string& error);
  void auto_detect_local_models();
  std::string status_json() const;
  std::string h3_status_json() const;

  void start();
  void stop();
  void enqueue(ImageGenTask task);

private:
  struct GpuWorker {
    std::mutex mutex;
    std::condition_variable cv;
    std::queue<ImageGenTask> queue;
    std::thread thread;
  };

  void worker_loop(GpuWorker* worker);
  void run_task(const ImageGenTask& task);
  MediaEngineConfig snapshot_config() const;

  DeviceManager& dm_;
  Scheduler& sched_;
  mutable std::mutex cfg_mutex_;
  MediaEngineConfig cfg_;

  std::mutex workers_mutex_;
  std::map<int, std::unique_ptr<GpuWorker>> workers_;
  std::mutex dl_mutex_;
  std::vector<std::thread> dl_threads_;
  std::atomic<bool> running_{false};
};

} // namespace felsic
