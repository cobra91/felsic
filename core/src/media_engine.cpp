// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/media_engine.hpp"

#include "felsic/image/klein9b_runner.hpp"
#include "felsic/image/klein9b_scheduler.hpp"
#include "felsic/image/png_writer.hpp"
#include "felsic/image/qwen3_loader.hpp"
#include "felsic/image/qwen3_runner.hpp"
#include "felsic/image/safetensors_reader.hpp"
#include "felsic/image/vae_decoder.hpp"
#include "felsic/json_utils.hpp"
#include "felsic/video/h3_config.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>

namespace felsic {

namespace {

bool file_exists(const std::string& p) {
  if (p.empty()) return false;
  std::error_code ec;
  return std::filesystem::exists(p, ec) && std::filesystem::is_regular_file(p, ec);
}

bool load_ae_bn_stats(const std::string& vae_path,
                      std::vector<float>& out_mean,
                      std::vector<float>& out_std,
                      std::string& error) {
  const auto sum = image::inspect_safetensors_header(vae_path);
  if (!sum.ok) {
    error = sum.error;
    return false;
  }
  const image::SafeTensorInfo* e_mean = nullptr;
  const image::SafeTensorInfo* e_var = nullptr;
  for (const auto& t : sum.tensors) {
    if (t.name == "bn.running_mean" && t.dtype == "F32") e_mean = &t;
    if (t.name == "bn.running_var" && t.dtype == "F32") e_var = &t;
  }
  if (!e_mean || !e_var) {
    error = "missing_bn_stats_in_ae";
    return false;
  }
  constexpr uint64_t kExpected = 128ULL * sizeof(float);
  if (e_mean->data_end < e_mean->data_begin || e_var->data_end < e_var->data_begin ||
      (e_mean->data_end - e_mean->data_begin) != kExpected ||
      (e_var->data_end - e_var->data_begin) != kExpected) {
    error = "unexpected_bn_stats_size";
    return false;
  }
  std::ifstream f(vae_path, std::ios::binary);
  if (!f.is_open()) {
    error = "cannot_open_vae_for_bn";
    return false;
  }
  out_mean.resize(128);
  std::vector<float> var(128);
  f.seekg(static_cast<std::streamoff>(sum.data_offset + e_mean->data_begin), std::ios::beg);
  f.read(reinterpret_cast<char*>(out_mean.data()), static_cast<std::streamsize>(kExpected));
  f.seekg(static_cast<std::streamoff>(sum.data_offset + e_var->data_begin), std::ios::beg);
  f.read(reinterpret_cast<char*>(var.data()), static_cast<std::streamsize>(kExpected));
  if (!f.good()) {
    error = "short_read_bn_stats";
    return false;
  }
  out_std.resize(128);
  for (size_t i = 0; i < 128; ++i) {
    out_std[i] = std::sqrt((std::max)(var[i], 0.0f) + 1e-4f);
  }
  return true;
}

float flux2_empirical_mu(uint32_t steps, uint32_t img_seq_len) noexcept {
  constexpr float a1 = 8.73809524e-05f;
  constexpr float b1 = 1.89833333f;
  constexpr float a2 = 0.00016927f;
  constexpr float b2 = 0.45666666f;
  if (img_seq_len > 4300u) return a2 * static_cast<float>(img_seq_len) + b2;
  const float m200 = a2 * static_cast<float>(img_seq_len) + b2;
  const float m10 = a1 * static_cast<float>(img_seq_len) + b1;
  const float a = (m200 - m10) / 190.0f;
  const float b = m200 - 200.0f * a;
  return a * static_cast<float>(steps) + b;
}

std::vector<float> build_flux2_sigmas(uint32_t steps, uint32_t img_seq_len) {
  const float mu = flux2_empirical_mu(steps, img_seq_len);
  std::vector<float> sigmas;
  sigmas.reserve(static_cast<size_t>(steps) + 1u);
  const float emu = std::exp(mu);
  for (uint32_t i = 0; i < steps; ++i) {
    const float t = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
    const float s = (t >= 1.0f) ? 1.0f : (emu / (emu + (1.0f / t - 1.0f)));
    sigmas.push_back(s);
  }
  sigmas.push_back(0.0f);
  return sigmas;
}

void unpatchify_2x2(const float* patches, uint32_t ph, uint32_t pw, float* chw) noexcept {
  constexpr uint32_t C = 32;
  const uint32_t H = ph * 2u;
  const uint32_t W = pw * 2u;
  for (uint32_t py = 0; py < ph; ++py) {
    for (uint32_t px = 0; px < pw; ++px) {
      const float* p = patches + static_cast<size_t>(py * pw + px) * 128u;
      for (uint32_t c = 0; c < C; ++c) {
        chw[(static_cast<size_t>(c) * H + (py * 2u + 0u)) * W + (px * 2u + 0u)] = p[c * 4u + 0u];
        chw[(static_cast<size_t>(c) * H + (py * 2u + 0u)) * W + (px * 2u + 1u)] = p[c * 4u + 1u];
        chw[(static_cast<size_t>(c) * H + (py * 2u + 1u)) * W + (px * 2u + 0u)] = p[c * 4u + 2u];
        chw[(static_cast<size_t>(c) * H + (py * 2u + 1u)) * W + (px * 2u + 1u)] = p[c * 4u + 3u];
      }
    }
  }
}

} // namespace

MediaEngine::MediaEngine(DeviceManager& dm, Scheduler& sched, MediaEngineConfig cfg)
    : dm_(dm), sched_(sched), cfg_(std::move(cfg)) {
  std::error_code ec;
  std::filesystem::create_directories(cfg_.output_dir, ec);
}

MediaEngine::~MediaEngine() {
  stop();
}

bool MediaEngine::is_configured() const noexcept {
  return file_exists(cfg_.klein_dit_path) &&
         file_exists(cfg_.klein_te_path) &&
         file_exists(cfg_.klein_vae_path);
}

bool MediaEngine::is_h3_image_configured() const noexcept {
  return file_exists(cfg_.h3_img_dit_path) &&
         file_exists(cfg_.h3_te_path) &&
         file_exists(cfg_.h3_img_vae_path);
}

bool MediaEngine::is_h3_video_configured() const noexcept {
  return file_exists(cfg_.h3_vid_dit_path) &&
         file_exists(cfg_.h3_te_path) &&
         file_exists(cfg_.h3_vid_vae_path);
}

std::string MediaEngine::status_json() const {
  const std::string dit_name = std::filesystem::path(cfg_.klein_dit_path).filename().string();
  std::ostringstream os;
  os << "{\"backend\":\"native-klein9b (in-process C++/CUDA, zero sd-cli)\""
     << ",\"configured\":" << (is_configured() ? "true" : "false")
     << ",\"klein_dit_model\":\"" << json::escape(dit_name) << "\"}";
  return os.str();
}

std::string MediaEngine::h3_status_json() const {
  const bool img_ok = file_exists(cfg_.h3_img_dit_path) && file_exists(cfg_.h3_te_path) && file_exists(cfg_.h3_img_vae_path);
  const bool vid_ok = file_exists(cfg_.h3_vid_dit_path) && file_exists(cfg_.h3_te_path) && file_exists(cfg_.h3_vid_vae_path);
  const std::string img_name = std::filesystem::path(cfg_.h3_img_dit_path).filename().string();
  const std::string vid_name = std::filesystem::path(cfg_.h3_vid_dit_path).filename().string();
  std::ostringstream os;
  os << "{\"backend\":\"minimax-h3-native (zero sd-cli; engines/video + kernels/ in progress)\""
     << ",\"image_models_present\":" << (img_ok ? "true" : "false")
     << ",\"video_models_present\":" << (vid_ok ? "true" : "false")
     << ",\"h3_image_model\":\"" << json::escape(img_name) << "\""
     << ",\"h3_video_model\":\"" << json::escape(vid_name) << "\"}";
  return os.str();
}

void MediaEngine::start() {
  if (running_.exchange(true)) return;
  worker_ = std::thread(&MediaEngine::worker_loop, this);
}

void MediaEngine::stop() {
  if (!running_.exchange(false)) return;
  queue_cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
}

void MediaEngine::enqueue(ImageGenTask task) {
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    queue_.push(std::move(task));
  }
  queue_cv_.notify_one();
}

void MediaEngine::worker_loop() {
  while (running_.load()) {
    ImageGenTask task;
    {
      std::unique_lock<std::mutex> lock(queue_mutex_);
      queue_cv_.wait(lock, [this] { return !running_.load() || !queue_.empty(); });
      if (!running_.load() && queue_.empty()) break;
      task = std::move(queue_.front());
      queue_.pop();
    }
    run_task(task);
  }
}

void MediaEngine::run_task(const ImageGenTask& task) {
  if (task.use_h3) {
    sched_.update_job(task.job_id, JobStatus::Failed,
                      "h3_native_kernels_in_progress", "", 0);
    return;
  }

  if (!is_configured()) {
    sched_.update_job(task.job_id, JobStatus::Failed, "klein9b_backend_not_configured", "", 0);
    return;
  }
  if (task.width < 64 || task.height < 64 || task.width > 2048 || task.height > 2048 ||
      (task.width % 16) != 0 || (task.height % 16) != 0 || task.steps < 1 || task.steps > 100) {
    sched_.update_job(task.job_id, JobStatus::Failed, "invalid_image_dimensions_or_steps", "", 0);
    return;
  }

  dm_.refresh_memory();
  const LeaseResult lease = dm_.acquire_lease(task.gpu_index, "klein-9b-job-" + std::to_string(task.job_id),
                                              cfg_.klein_vram_lease_bytes);
  if (!lease.ok) {
    sched_.update_job(task.job_id, JobStatus::Failed, "vram_lease_denied:" + lease.error, "", 0);
    return;
  }

  const std::string out_name = "klein9b_job" + std::to_string(task.job_id) + ".png";
  std::error_code ec;
  const std::filesystem::path out_path = std::filesystem::absolute(std::filesystem::path(cfg_.output_dir) / out_name, ec);
  if (ec) {
    dm_.release_lease(lease.lease_id);
    sched_.update_job(task.job_id, JobStatus::Failed, "output_path_error", "", 0);
    return;
  }

  sched_.update_job(task.job_id, JobStatus::Running, "generating_native_on_gpu_" + std::to_string(task.gpu_index));
  const auto t0 = std::chrono::steady_clock::now();

  std::string err;
  bool ok = false;
  do {
    const uint32_t ph = static_cast<uint32_t>(task.height / 16);
    const uint32_t pw = static_cast<uint32_t>(task.width / 16);
    const uint32_t img_len = ph * pw;

    // 1. Qwen3 prompt conditioning (full 36 layers, Flux.2 Klein 9B chat template)
    image::Qwen3TextEncoderLoader qwen_loader;
    if (!qwen_loader.load_gguf(cfg_.klein_te_path, err)) break;
    const std::string wrapped =
        "<|im_start|>user\n" + task.prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const auto ids = qwen_loader.encode(wrapped);
    if (ids.empty()) {
      err = "empty_prompt_tokens";
      break;
    }
    const int dev = task.gpu_index >= 0 ? task.gpu_index : 0;
    image::Qwen3Runner qwen(qwen_loader);
    std::vector<float> cond;
    if (!qwen.encode_conditioning_f32(ids, cond, err, 0, dev)) break;

    // 2. Latent initialization + Klein 9B DiT denoising
    std::mt19937 rng(static_cast<uint32_t>(task.seed));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> patches(static_cast<size_t>(img_len) * 128u);
    for (auto& v : patches) v = nd(rng);

    image::Klein9BDitRunner dit(cfg_.klein_dit_path, dev);
    if (!dit.load(err)) break;

    const auto sigmas = build_flux2_sigmas(static_cast<uint32_t>(task.steps), img_len);
    std::vector<float> v_pred;
    bool step_ok = true;
    for (size_t s = 0; s + 1 < sigmas.size(); ++s) {
      if (!dit.predict_velocity_f32(patches.data(), img_len, cond.data(), static_cast<uint32_t>(ids.size()),
                                    sigmas[s], v_pred, err, 0, 0, ph, pw)) {
        step_ok = false;
        break;
      }
      if (image::FlowMatchEulerScheduler::step(patches.data(), v_pred.data(),
                                               sigmas[s], sigmas[s + 1],
                                               patches.size(), patches.data()) != 0) {
        err = "euler_step_failed";
        step_ok = false;
        break;
      }
    }
    dit.release_cache();
    if (!step_ok) break;

    // 3. Flux.2 BN denormalization + unpatchify + VAE decode + PNG write
    std::vector<float> bn_mean, bn_std;
    if (!load_ae_bn_stats(cfg_.klein_vae_path, bn_mean, bn_std, err)) break;
    for (uint32_t i = 0; i < img_len; ++i) {
      float* p = patches.data() + static_cast<size_t>(i) * 128u;
      for (uint32_t ch = 0; ch < 128u; ++ch) {
        p[ch] = p[ch] * bn_std[ch] + bn_mean[ch];
      }
    }
    std::vector<float> chw(32u * (ph * 2u) * (pw * 2u), 0.0f);
    unpatchify_2x2(patches.data(), ph, pw, chw.data());

    image::FluxVaeDecoder vae;
    if (!vae.load_safetensors(cfg_.klein_vae_path, err)) break;
    std::vector<uint8_t> rgb;
    uint32_t out_h = 0, out_w = 0;
#ifdef FELSIC_KERNELS_CUDA
    if (!vae.decode_to_rgb24_cuda(chw.data(), ph * 2u, pw * 2u, rgb, out_h, out_w, err,
                                  task.gpu_index >= 0 ? task.gpu_index : 0)) break;
#else
    if (!vae.decode_to_rgb24(chw.data(), ph * 2u, pw * 2u, rgb, out_h, out_w, err)) break;
#endif
    if (!image::write_rgb_png(out_path.string(), rgb.data(), out_w, out_h)) {
      err = "write_png_failed";
      break;
    }
    ok = true;
  } while (false);

  const auto t1 = std::chrono::steady_clock::now();
  const uint64_t elapsed_ms = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());

  dm_.release_lease(lease.lease_id);
  dm_.refresh_memory();

  if (ok && file_exists(out_path.string())) {
    sched_.update_job(task.job_id, JobStatus::Completed, "image_generated_native", out_name, elapsed_ms);
  } else {
    sched_.update_job(task.job_id, JobStatus::Failed, "native_klein9b_failed:" + err, "", elapsed_ms);
  }
}

} // namespace felsic
