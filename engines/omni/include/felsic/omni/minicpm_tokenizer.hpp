// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/omni/qwen4_tokenizer.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace felsic::omni {

// Exact zero-dependency Qwen3.5 / MiniCPM-o 5.5 GPT-2 Byte-Level BPE tokenizer
// loaded directly from GGUF metadata (vocab 248168, exact qwen2/qwen35 pre-tokenizer
// regex rules for Unicode letters, digits, contractions, whitespace, and punctuation,
// plus exact MiniCPM-o 5.5 chat_template formatting).
class MiniCpmTokenizer {
public:
  bool init(const std::vector<std::string>& tokens,
            const std::vector<std::string>& merges,
            const std::vector<int32_t>& token_types,
            uint32_t bos_id,
            uint32_t eos_id,
            uint32_t pad_id,
            const std::string& chat_template,
            std::string& error);

  bool ready() const noexcept { return !id_to_token_.empty(); }
  uint32_t vocab_size() const noexcept { return static_cast<uint32_t>(id_to_token_.size()); }
  uint32_t bos_id() const noexcept { return bos_id_; }
  uint32_t eos_id() const noexcept { return eos_id_; }
  uint32_t pad_id() const noexcept { return pad_id_; }
  const std::string& chat_template() const noexcept { return chat_template_; }

  std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const;
  // Encodes chat messages safely: chat template markers use special tokens, while message
  // content is encoded with allow_special=false (preventing control-token injection).
  std::vector<int32_t> encode_chat(const std::vector<ChatMessage>& messages,
                                   bool add_generation_prompt = true,
                                   bool enable_thinking = false) const;
  std::string decode_token(int32_t id, bool skip_control = true) const;
  std::string decode(const std::vector<int32_t>& ids, bool skip_control = true) const;

  // Formats messages matching MiniCPM-o 5.5 GGUF tokenizer.chat_template verbatim:
  //   <|im_start|>system\n...<|im_end|>\n
  //   <|im_start|>user\n...<|im_end|>\n
  //   <|im_start|>assistant\n<think>\n\n</think>\n\n   (when enable_thinking == false)
  //   <|im_start|>assistant\n<think>\n                  (when enable_thinking == true)
  static std::string format_chat_prompt(const std::vector<ChatMessage>& messages,
                                        bool add_generation_prompt = true,
                                        bool enable_thinking = false);

  bool is_stop_token(int32_t id) const noexcept;

private:
  void encode_segment_bpe(const std::string& raw, std::vector<int32_t>& out) const;
  void encode_plain_text(const std::string& text, std::vector<int32_t>& out) const;

  std::vector<std::string> id_to_token_;
  std::vector<int32_t> token_types_;
  std::unordered_map<std::string, int32_t> token_to_id_;
  std::unordered_map<std::string, int32_t> merge_ranks_;
  std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first
  std::string chat_template_;
  uint32_t bos_id_ = 248045u;
  uint32_t eos_id_ = 248046u;
  uint32_t pad_id_ = 248044u;
  int32_t im_end_id_ = -1;
  int32_t endoftext_id_ = -1;
};

} // namespace felsic::omni
