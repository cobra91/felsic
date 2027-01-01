// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace felsic::omni {

struct ChatMessage {
  std::string role;
  std::string content;
};

// Lightweight zero-dependency Qwen4/GPT-2 byte-level BPE tokenizer loaded directly from GGUF metadata.
class Qwen4Tokenizer {
public:
  bool init(const std::vector<std::string>& tokens,
            const std::vector<std::string>& merges,
            const std::vector<int32_t>& token_types,
            uint32_t eos_id,
            std::string& error);

  bool ready() const noexcept { return !id_to_token_.empty(); }
  uint32_t vocab_size() const noexcept { return static_cast<uint32_t>(id_to_token_.size()); }
  uint32_t eos_id() const noexcept { return eos_id_; }

  std::vector<int32_t> encode(const std::string& text) const;
  std::string decode_token(int32_t id) const;
  std::string decode(const std::vector<int32_t>& ids) const;

  static std::string format_chat_prompt(const std::vector<ChatMessage>& messages,
                                        bool add_generation_prompt = true);

  bool is_stop_token(int32_t id) const noexcept;

private:
  void encode_segment_bpe(const std::string& byte_encoded, std::vector<int32_t>& out) const;
  void encode_plain_text(const std::string& text, std::vector<int32_t>& out) const;

  std::vector<std::string> id_to_token_;
  std::vector<int32_t> token_types_;
  std::unordered_map<std::string, int32_t> token_to_id_;
  std::unordered_map<std::string, int32_t> merge_ranks_;
  std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first
  uint32_t eos_id_ = 248046u;
  int32_t im_end_id_ = -1;
};

} // namespace felsic::omni
