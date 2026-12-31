// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace felsic::image {

// Real Flux AutoencoderKL decoder loaded directly from ae.safetensors (zero sd-cli dependency).
// Decodes a [32, lat_h, lat_w] latent tensor into an [8*lat_h, 8*lat_w, 3] RGB24 image.
class FluxVaeDecoder {
public:
  bool load_safetensors(const std::string& path, std::string& error);
  bool is_loaded() const noexcept { return loaded_; }

  // Decodes CHW [32, lat_h, lat_w] latents into packed RGB24 [8*lat_h * 8*lat_w * 3] on CPU.
  bool decode_to_rgb24(const float* latents,
                       uint32_t lat_h,
                       uint32_t lat_w,
                       std::vector<uint8_t>& out_rgb,
                       uint32_t& out_h,
                       uint32_t& out_w,
                       std::string& error) const;

#ifdef FELSIC_KERNELS_CUDA
  // Decodes CHW [32, lat_h, lat_w] latents using custom CUDA kernels (LICENSE-KERNELS).
  bool decode_to_rgb24_cuda(const float* latents,
                            uint32_t lat_h,
                            uint32_t lat_w,
                            std::vector<uint8_t>& out_rgb,
                            uint32_t& out_h,
                            uint32_t& out_w,
                            std::string& error,
                            int device_index = 0) const;
#endif

private:
  struct TensorView {
    uint64_t file_offset = 0;
    uint64_t bytes = 0;
    std::vector<uint64_t> shape;
  };

  const float* get_tensor_f32(const std::string& name, std::vector<float>& storage) const;
  bool read_tensor_f32(const std::string& name, std::vector<float>& out) const;

  bool loaded_ = false;
  std::string path_;
  std::unordered_map<std::string, TensorView> index_;
};

} // namespace felsic::image
