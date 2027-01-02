// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace felsic::omni {

struct MmprojVisionConfig {
  std::string projector_type = "qwen3vl_merger";
  uint32_t image_size = 768;
  uint32_t patch_size = 16;
  uint32_t spatial_merge_size = 2;
  uint32_t embed_dim = 1152;
  uint32_t ffn_dim = 4304;
  uint32_t num_layers = 27;
  uint32_t num_heads = 16;
  uint32_t projection_dim = 2048;
  float layer_norm_eps = 1e-6f;
  float image_mean[3] = {0.5f, 0.5f, 0.5f};
  float image_std[3] = {0.5f, 0.5f, 0.5f};
  bool use_gelu = true;
};

// Native zero-dependency GGUF mmproj vision encoder (Qwen3-VL / SigLIP 27L qwen3vl_merger).
// Reads Q8_0/F16/F32 tensors directly from mmproj-*.gguf without external dependencies.
class MmprojVisionEncoder {
public:
  MmprojVisionEncoder() = default;
  ~MmprojVisionEncoder();

  MmprojVisionEncoder(const MmprojVisionEncoder&) = delete;
  MmprojVisionEncoder& operator=(const MmprojVisionEncoder&) = delete;

  bool load(const std::string& gguf_path, std::string& error);
  void unload() noexcept;

  bool is_loaded() const noexcept { return loaded_; }
  const MmprojVisionConfig& config() const noexcept { return cfg_; }
  uint32_t tensor_count() const noexcept { return tensor_count_; }
  uint64_t file_size_bytes() const noexcept { return file_size_bytes_; }

  // Encodes an RGB image (uint8_t[width * height * 3]) into merged visual token embeddings
  // of shape [out_num_tokens, cfg.projection_dim] (FP32, row-major).
  bool encode_rgb(const uint8_t* rgb,
                  uint32_t width,
                  uint32_t height,
                  std::vector<float>& out_embeddings,
                  uint32_t& out_num_tokens,
                  std::string& error) const;

private:
  struct Impl;
  Impl* impl_ = nullptr;
  MmprojVisionConfig cfg_;
  uint32_t tensor_count_ = 0;
  uint64_t file_size_bytes_ = 0;
  bool loaded_ = false;
};

} // namespace felsic::omni
