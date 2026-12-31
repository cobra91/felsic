// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace felsic::image {

struct Klein9BTensorEntry {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t ggml_type = 0; // 2 = Q4_0, 30 = BF16
  uint64_t rel_offset = 0;
  uint64_t abs_offset = 0;
};

struct Klein9BBlockBindings {
  uint32_t block_index = 0;
  bool has_img_qkv = false;
  bool has_img_proj = false;
  bool has_img_mlp0 = false;
  bool has_img_mlp2 = false;
  bool has_img_qnorm = false;
  bool has_img_knorm = false;
  bool has_txt_qkv = false;
  bool has_txt_proj = false;
  bool has_txt_mlp0 = false;
  bool has_txt_mlp2 = false;
  bool has_txt_qnorm = false;
  bool has_txt_knorm = false;

  bool is_double_complete() const noexcept {
    return has_img_qkv && has_img_proj && has_img_mlp0 && has_img_mlp2 &&
           has_img_qnorm && has_img_knorm &&
           has_txt_qkv && has_txt_proj && has_txt_mlp0 && has_txt_mlp2 &&
           has_txt_qnorm && has_txt_knorm;
  }
};

struct Klein9BSingleBinding {
  uint32_t block_index = 0;
  bool has_linear1 = false;
  bool has_linear2 = false;
  bool has_qnorm = false;
  bool has_knorm = false;

  bool is_single_complete() const noexcept {
    return has_linear1 && has_linear2 && has_qnorm && has_knorm;
  }
};

struct Klein9BGgufReport {
  bool ok = false;
  std::string error;
  uint64_t total_tensors = 0;
  uint64_t data_offset = 0; // 32-byte aligned start of tensor payload
  uint32_t complete_double_blocks = 0;
  uint32_t complete_single_blocks = 0;
  std::vector<Klein9BBlockBindings> double_blocks;
  std::vector<Klein9BSingleBinding> single_blocks;
  std::unordered_map<std::string, Klein9BTensorEntry> tensors;
};

// Parses a real flux-2-klein-9b-Q4_0.gguf header, indexes all tensors with aligned file offsets,
// and verifies all 8 double_blocks + 24 single_blocks bindings.
Klein9BGgufReport audit_klein9b_gguf(const std::string& gguf_path);

// Reads raw bytes of an indexed GGUF tensor from gguf_path into out_bytes.
bool read_gguf_tensor_bytes(const std::string& gguf_path,
                            const Klein9BTensorEntry& entry,
                            uint64_t expected_bytes,
                            std::vector<uint8_t>& out_bytes);

// Reads a BF16 (ggml_type == 30) tensor from gguf_path and converts every element to FP32.
bool read_gguf_bf16_as_f32(const std::string& gguf_path,
                           const Klein9BTensorEntry& entry,
                           std::vector<float>& out_f32);

} // namespace felsic::image
