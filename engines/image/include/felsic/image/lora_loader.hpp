// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace felsic::image {

struct LoraPair {
  std::string target_tensor; // Normalized DiT tensor name, e.g. "double_blocks.0.img_attn.qkv.weight"
  std::string dtype;         // "F16", "BF16", or "F32"
  uint32_t rank = 0;         // r (e.g. 64)
  uint32_t in_features = 0;  // K
  uint32_t out_features = 0; // N
  float alpha = 0.0f;        // Optional explicit alpha (0 -> defaults to rank)
  uint64_t down_file_offset = 0;
  uint64_t down_bytes = 0;
  uint64_t up_file_offset = 0;
  uint64_t up_bytes = 0;
};

struct LoraSummary {
  bool ok = false;
  std::string error;
  std::string path;
  uint64_t total_tensors = 0;
  std::vector<LoraPair> pairs;
};

// Parses a SafeTensors LoRA file (zero external dependencies) and pairs lora_down / lora_up weights.
// Maps Kohya/ComfyUI naming (e.g. lora_unet_double_blocks_0_img_attn_qkv) to Klein 9B GGUF tensor names.
LoraSummary inspect_lora_safetensors(const std::string& path);

// Applies W[out, in] += (strength * scale) * (up[out, rank] @ down[rank, in]) in FP32.
// where scale = (alpha > 0 ? alpha / rank : 1.0f).
int apply_lora_delta_f32(float* weight_out_in,
                         const float* down_r_in,
                         const float* up_out_r,
                         uint32_t out_features,
                         uint32_t in_features,
                         uint32_t rank,
                         float strength,
                         float alpha = 0.0f) noexcept;

} // namespace felsic::image
