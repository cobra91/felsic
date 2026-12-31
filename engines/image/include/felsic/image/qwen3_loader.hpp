// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace felsic::image {

struct Qwen3Config {
  uint32_t block_count = 0;
  uint32_t embedding_length = 0;
  uint32_t feed_forward_length = 0;
  uint32_t head_count = 0;
  uint32_t head_count_kv = 0;
  uint32_t key_length = 0;
  uint32_t value_length = 0;
  float rope_freq_base = 1000000.0f;
  float rms_eps = 1e-6f;
  uint32_t bos_token_id = 151643;
  uint32_t eos_token_id = 151645;
  uint32_t pad_token_id = 151643;
};

struct Qwen3TensorEntry {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t ggml_type = 0; // 0=F32, 12=Q4_K, 14=Q6_K
  uint64_t rel_offset = 0;
  uint64_t abs_offset = 0;
};

// Zero-dependency GGUF loader + byte-level BPE tokenizer for Qwen3 text encoder (Klein 9B).
class Qwen3TextEncoderLoader {
public:
  bool load_gguf(const std::string& path, std::string& error);
  bool is_loaded() const noexcept { return loaded_; }

  const Qwen3Config& config() const noexcept { return cfg_; }
  const std::string& path() const noexcept { return path_; }
  const std::unordered_map<std::string, Qwen3TensorEntry>& tensors() const noexcept { return tensors_; }
  const std::vector<std::string>& vocab() const noexcept { return vocab_; }
  uint64_t data_offset() const noexcept { return data_offset_; }

  // Encodes a UTF-8 prompt string into Qwen3 token IDs using the loaded GGUF BPE vocabulary & merges.
  std::vector<int32_t> encode(const std::string& prompt, bool add_bos = false) const;

private:
  bool loaded_ = false;
  std::string path_;
  Qwen3Config cfg_;
  uint64_t data_offset_ = 0;
  std::vector<std::string> vocab_;
  std::unordered_map<std::string, int32_t> token_to_id_;
  std::unordered_map<std::string, uint32_t> merge_ranks_;
  std::unordered_map<std::string, Qwen3TensorEntry> tensors_;
};

} // namespace felsic::image
