// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/image/klein9b_loader.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace felsic::image {

// Native in-process Flux.2 Klein 9B DiT forward-pass runner (zero sd-cli dependency).
// Reads real BF16 & Q4_0 tensors directly from flux-2-klein-9b-Q4_0.gguf.
class Klein9BDitRunner {
public:
  explicit Klein9BDitRunner(std::string gguf_path, int gpu_index = 0);
  ~Klein9BDitRunner();

  Klein9BDitRunner(const Klein9BDitRunner&) = delete;
  Klein9BDitRunner& operator=(const Klein9BDitRunner&) = delete;

  bool load(std::string& error);
  void release_cache() noexcept;
  bool is_loaded() const noexcept { return report_.ok; }
  const Klein9BGgufReport& report() const noexcept { return report_; }

  // Runs one denoising step forward pass predicting velocity v_pred [img_len * 128].
  //   img_patches: [img_len * 128] (patchified latent)
  //   txt_cond:    [txt_len * 12288] (concatenated Qwen3 hidden states)
  //   timestep:    scalar in [0, 1] (scaled to 0..1000 internally)
  //   max_double / max_single: set > 0 to run a layer prefix for fast smoke testing.
  //   img_ph / img_pw: latent patch grid height/width (0 = assume square sqrt(img_len)).
  bool predict_velocity_f32(const float* img_patches,
                            uint32_t img_len,
                            const float* txt_cond,
                            uint32_t txt_len,
                            float timestep,
                            std::vector<float>& out_v_pred,
                            std::string& error,
                            uint32_t max_double = 0,
                            uint32_t max_single = 0,
                            uint32_t img_ph = 0,
                            uint32_t img_pw = 0) const;

private:
  bool read_bf16_f32(const std::string& name, std::vector<float>& out, std::string& error) const;
  bool run_bf16_linear(const std::string& name,
                       const float* x,
                       float* y,
                       uint32_t tokens,
                       uint32_t out_dim,
                       uint32_t in_dim,
                       std::string& error) const;
  bool run_q40_linear(const std::string& name,
                      const float* x,
                      float* y,
                      uint32_t tokens,
                      uint32_t out_dim,
                      uint32_t in_dim,
                      std::string& error) const;

  std::string path_;
  int gpu_index_ = 0;
  Klein9BGgufReport report_;
  std::unordered_map<std::string, std::vector<float>> bf16_cache_;
  std::unordered_map<std::string, std::vector<uint16_t>> bf16_u16_cache_;
  std::unordered_map<std::string, void*> bf16_u16_dev_cache_;
  std::unordered_map<std::string, void*> q40_dev_cache_;
  void* weight_arena_ = nullptr;
  std::unordered_map<std::string, std::vector<uint8_t>> q40_host_cache_;
  bool cuda_resident_ = false;
};

} // namespace felsic::image
