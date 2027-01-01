// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/video/h3_vae.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace felsic::video {

// Native CUDA ViT-VAE decoder runner for MiniMax-H3 Image (24 blocks, dim=1024, proj_out=768)
// and Video (36 blocks, dim=2048, proj_out=3072) FP16 SafeTensors decoders.
// Powered exclusively by Felsic's LICENSE-KERNELS CUDA operators (zero sd.cpp / zero MIT).
class H3VaeDecoder {
public:
  explicit H3VaeDecoder(const H3ImageVaeLoader& loader) : loader_(loader) {}
  ~H3VaeDecoder();

  H3VaeDecoder(const H3VaeDecoder&) = delete;
  H3VaeDecoder& operator=(const H3VaeDecoder&) = delete;

  void release_cache() const noexcept;

  // Runs the full ViT-VAE transformer stack on latent tokens [num_tokens, in_ch] (in_ch == 24)
  // and outputs projected patches [num_tokens, proj_out_dim].
  // Returns true on success; populates error on failure.
  bool decode_tokens_cuda_f32(const float* latents_f32,
                              uint32_t num_tokens,
                              std::vector<float>& out_patches,
                              std::string& error,
                              int gpu_index = 0,
                              uint32_t grid_t = 1,
                              uint32_t grid_h = 0,
                              uint32_t grid_w = 0) const;

private:
  const H3ImageVaeLoader& loader_;
  mutable int cached_gpu_ = -1;
  mutable std::unordered_map<std::string, void*> dev_cache_;
};

} // namespace felsic::video
