// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace felsic::video {

struct H3DitTensorInfo {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t ggml_type = 0; // 0=F32, 1=F16, 10=Q2_K, 11=Q3_K, 12=Q4_K, 30=BF16
  uint64_t abs_offset = 0;
};

// Native CUDA streaming runner for MiniMax-H3 DiT models:
//   - Image: minimax_h3_image_pruned-UD-Q2_K_XL.gguf (arch=hyvid, 528 tensors, 50 blocks)
//   - Video: minimax_h3_fl2va_turbo_8step_v1.0-Q4_K_M.gguf (arch=ltx2, 682 tensors, 50 blocks)
// Powered exclusively by Felsic's LICENSE-KERNELS CUDA operators (zero sd.cpp / zero MIT).
class H3DitRunner {
public:
  explicit H3DitRunner(std::string gguf_path, int gpu_index = 0)
      : path_(std::move(gguf_path)), gpu_index_(gpu_index) {}
  ~H3DitRunner();

  H3DitRunner(const H3DitRunner&) = delete;
  H3DitRunner& operator=(const H3DitRunner&) = delete;

  bool load_index(std::string& error);
  void release_cache() noexcept;
  bool loaded() const noexcept { return loaded_; }
  const std::string& architecture() const noexcept { return arch_; }
  uint32_t num_blocks() const noexcept { return num_blocks_; }
  uint32_t video_out_dim() const noexcept { return video_out_dim_; }
  bool has_audio() const noexcept { return has_audio_; }

  // Runs one denoising step at normalized timestep t_norm in [0, 1].
  //   video_latents: [video_tokens, 96] float32 row-major
  //   text_cond:     [text_tokens, 5120] float32 row-major (from H3Qwen3VlRunner)
  //   out_video_vel: [video_tokens, video_out_dim] float32 row-major
  //   optional audio_latents [audio_tokens, 32] -> out_audio_vel [audio_tokens, 32]
  bool predict_velocity_f32(const float* video_latents,
                            uint32_t video_tokens,
                            const float* video_coords, // [video_tokens, 3] (t, h, w) or nullptr
                            const float* text_cond,
                            uint32_t text_tokens,
                            float t_norm,
                            std::vector<float>& out_video_vel,
                            std::string& error,
                            const float* audio_latents = nullptr,
                            uint32_t audio_tokens = 0,
                            std::vector<float>* out_audio_vel = nullptr,
                            uint32_t max_blocks_override = 0) const;

private:
  struct CachedDevTensor {
    void* ptr = nullptr;
    size_t bytes = 0;
    uint32_t ggml_type = 0;
  };

  std::string path_;
  int gpu_index_ = 0;
  bool loaded_ = false;
  std::string arch_;
  uint32_t num_blocks_ = 0;
  uint32_t video_out_dim_ = 0;
  bool has_audio_ = false;
  std::unordered_map<std::string, H3DitTensorInfo> tensors_;
  mutable std::unordered_map<std::string, CachedDevTensor> dev_cache_;
  mutable std::unordered_map<std::string, std::vector<float>> vec_cache_;
};

} // namespace felsic::video
