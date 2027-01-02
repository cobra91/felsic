// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/omni/agnes31_loader.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace felsic::omni {

struct MiniCpmMetadata {
  std::string architecture;
  std::string name;

  // Backbone geometry
  uint32_t block_count = 40;
  uint32_t full_attention_interval = 4;
  uint32_t embedding_length = 2048;
  uint32_t context_length = 262144;
  uint32_t head_count = 16;
  uint32_t head_count_kv = 2;
  uint32_t key_length = 256;
  uint32_t value_length = 256;
  float rms_eps = 1e-6f;
  float rope_freq_base = 10000000.0f;
  uint32_t rope_dimension_count = 64;
  uint32_t rope_sections[4] = {11, 11, 10, 0};

  // Linear attention (GDN)
  uint32_t ssm_conv_kernel = 4;
  uint32_t ssm_state_size = 128;
  uint32_t ssm_group_count = 16;
  uint32_t ssm_time_step_rank = 32;
  uint32_t ssm_inner_size = 4096;

  // Sparse MoE
  uint32_t expert_count = 256;
  uint32_t expert_used_count = 8;
  uint32_t expert_ffn_length = 512;
  uint32_t shared_expert_ffn_length = 512;
  uint32_t nextn_predict_layers = 0;

  // Tokenizer metadata
  std::string tokenizer_model;
  std::string tokenizer_pre;
  uint32_t bos_token_id = 248045;
  uint32_t eos_token_id = 248046;
  uint32_t pad_token_id = 248044;
  uint32_t unk_token_id = 248077;
  std::string chat_template;
  std::vector<std::string> tokens;
  std::vector<std::string> merges;
  std::vector<int32_t> token_types;

  bool is_full_attention_layer(uint32_t layer_idx) const noexcept {
    return full_attention_interval > 0 && ((layer_idx + 1u) % full_attention_interval == 0u);
  }
};

// Zero-copy mmap GGUF loader for MiniCPM-o 5.5 (qwen35moe) — ZERO GGML / llama.cpp dependency.
class MiniCpmModel {
public:
  MiniCpmModel() = default;

  bool open(const std::string& gguf_path, std::string& error);
  void close() noexcept;

  bool is_open() const noexcept { return file_.is_open(); }
  const MiniCpmMetadata& meta() const noexcept { return meta_; }
  const TensorView* find_tensor(const std::string& name) const noexcept;
  const uint8_t* file_data() const noexcept { return file_.data(); }
  uint64_t file_size() const noexcept { return file_.size(); }
  size_t tensor_count() const noexcept { return tensors_.size(); }

private:
  MappedFile file_;
  MiniCpmMetadata meta_;
  std::unordered_map<std::string, TensorView> tensors_;
};

} // namespace felsic::omni
