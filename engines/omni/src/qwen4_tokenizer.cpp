// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/qwen4_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <limits>

namespace felsic::omni {

namespace {

// GPT-2 bytes_to_unicode mapping (reversible 1:1 mapping from byte 0..255 to UTF-8 codepoint).
std::string codepoint_to_utf8(uint32_t cp) {
  std::string s;
  if (cp < 0x80u) {
    s.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
  return s;
}

bool is_gpt2_direct_byte(int b) noexcept {
  return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
}

const std::array<std::string, 256>& byte_to_gpt2_utf8() {
  static const std::array<std::string, 256> tbl = [] {
    std::array<std::string, 256> t;
    uint32_t next = 256;
    for (int b = 0; b < 256; ++b) {
      const uint32_t cp = is_gpt2_direct_byte(b) ? static_cast<uint32_t>(b) : next++;
      t[static_cast<size_t>(b)] = codepoint_to_utf8(cp);
    }
    return t;
  }();
  return tbl;
}

const std::unordered_map<uint32_t, uint8_t>& gpt2_cp_to_byte() {
  static const std::unordered_map<uint32_t, uint8_t> mp = [] {
    std::unordered_map<uint32_t, uint8_t> m;
    uint32_t next = 256;
    for (int b = 0; b < 256; ++b) {
      const uint32_t cp = is_gpt2_direct_byte(b) ? static_cast<uint32_t>(b) : next++;
      m[cp] = static_cast<uint8_t>(b);
    }
    return m;
  }();
  return mp;
}

std::string utf8_from_bytes(const std::string& raw) {
  const auto& tbl = byte_to_gpt2_utf8();
  std::string out;
  out.reserve(raw.size() * 2);
  for (unsigned char c : raw) out += tbl[c];
  return out;
}

std::string bytes_from_gpt2_utf8(const std::string& enc) {
  const auto& mp = gpt2_cp_to_byte();
  std::string out;
  out.reserve(enc.size());
  size_t i = 0;
  while (i < enc.size()) {
    const unsigned char c = static_cast<unsigned char>(enc[i]);
    uint32_t cp = c;
    size_t len = 1;
    if ((c & 0xE0u) == 0xC0u && i + 1 < enc.size()) {
      cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(enc[i + 1]) & 0x3Fu);
      len = 2;
    } else if ((c & 0xF0u) == 0xE0u && i + 2 < enc.size()) {
      cp = ((c & 0x0Fu) << 12) |
           ((static_cast<unsigned char>(enc[i + 1]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(enc[i + 2]) & 0x3Fu);
      len = 3;
    } else if ((c & 0xF8u) == 0xF0u && i + 3 < enc.size()) {
      cp = ((c & 0x07u) << 18) |
           ((static_cast<unsigned char>(enc[i + 1]) & 0x3Fu) << 12) |
           ((static_cast<unsigned char>(enc[i + 2]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(enc[i + 3]) & 0x3Fu);
      len = 4;
    }
    const auto it = mp.find(cp);
    if (it != mp.end()) {
      out.push_back(static_cast<char>(it->second));
    } else {
      out.append(enc, i, len);
    }
    i += len;
  }
  return out;
}

bool is_ascii_alpha(unsigned char c) noexcept {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80u;
}
bool is_ascii_digit(unsigned char c) noexcept {
  return c >= '0' && c <= '9';
}
bool is_ascii_ws(unsigned char c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

// Simple Qwen-compatible pre-tokenization splitting words (with optional leading space), digits, newlines, punctuation.
std::vector<std::string> pretokenize_qwen(const std::string& text) {
  std::vector<std::string> chunks;
  size_t i = 0;
  const size_t n = text.size();
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    if (c == '\r' || c == '\n') {
      size_t j = i + 1;
      while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
      chunks.push_back(text.substr(i, j - i));
      i = j;
    } else if (c == ' ' && i + 1 < n && is_ascii_alpha(static_cast<unsigned char>(text[i + 1]))) {
      size_t j = i + 1;
      while (j < n && is_ascii_alpha(static_cast<unsigned char>(text[j]))) ++j;
      chunks.push_back(text.substr(i, j - i));
      i = j;
    } else if (is_ascii_alpha(c)) {
      size_t j = i + 1;
      while (j < n && is_ascii_alpha(static_cast<unsigned char>(text[j]))) ++j;
      chunks.push_back(text.substr(i, j - i));
      i = j;
    } else if (is_ascii_digit(c)) {
      // Qwen splits digits individually.
      chunks.push_back(text.substr(i, 1));
      ++i;
    } else if (is_ascii_ws(c)) {
      size_t j = i + 1;
      while (j < n && text[j] == ' ') ++j;
      chunks.push_back(text.substr(i, j - i));
      i = j;
    } else {
      // Punctuation (optionally prefixed with one space in next pass).
      size_t j = i + 1;
      while (j < n && !is_ascii_alpha(static_cast<unsigned char>(text[j])) &&
             !is_ascii_digit(static_cast<unsigned char>(text[j])) &&
             !is_ascii_ws(static_cast<unsigned char>(text[j]))) {
        ++j;
      }
      chunks.push_back(text.substr(i, j - i));
      i = j;
    }
  }
  return chunks;
}

} // namespace

bool Qwen4Tokenizer::init(const std::vector<std::string>& tokens,
                          const std::vector<std::string>& merges,
                          const std::vector<int32_t>& token_types,
                          uint32_t eos_id,
                          std::string& error) {
  if (tokens.empty()) {
    error = "empty_vocab_tokens";
    return false;
  }
  id_to_token_ = tokens;
  token_types_ = token_types;
  eos_id_ = eos_id;
  token_to_id_.clear();
  token_to_id_.reserve(tokens.size() * 2);
  special_tokens_.clear();

  for (size_t i = 0; i < tokens.size(); ++i) {
    token_to_id_[tokens[i]] = static_cast<int32_t>(i);
    // Token type 3 = CONTROL, 4 = USER_DEFINED in GGUF.
    const int32_t tt = (i < token_types.size()) ? token_types[i] : 1;
    if ((tt == 3 || tt == 4) && !tokens[i].empty()) {
      special_tokens_.emplace_back(tokens[i], static_cast<int32_t>(i));
    }
  }
  std::sort(special_tokens_.begin(), special_tokens_.end(),
            [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

  merge_ranks_.clear();
  merge_ranks_.reserve(merges.size() * 2);
  for (size_t r = 0; r < merges.size(); ++r) {
    merge_ranks_[merges[r]] = static_cast<int32_t>(r);
  }

  const auto it_im_end = token_to_id_.find("<|im_end|>");
  im_end_id_ = (it_im_end != token_to_id_.end()) ? it_im_end->second : -1;
  return true;
}

void Qwen4Tokenizer::encode_segment_bpe(const std::string& raw, std::vector<int32_t>& out) const {
  if (raw.empty()) return;
  const std::string enc = utf8_from_bytes(raw);

  // Split into UTF-8 codepoints (each is 1 GPT-2 byte symbol).
  std::vector<std::string> syms;
  size_t i = 0;
  while (i < enc.size()) {
    const unsigned char c = static_cast<unsigned char>(enc[i]);
    size_t len = 1;
    if ((c & 0xE0u) == 0xC0u) len = 2;
    else if ((c & 0xF0u) == 0xE0u) len = 3;
    else if ((c & 0xF8u) == 0xF0u) len = 4;
    if (i + len > enc.size()) len = enc.size() - i;
    syms.push_back(enc.substr(i, len));
    i += len;
  }

  while (syms.size() >= 2) {
    int32_t best_rank = std::numeric_limits<int32_t>::max();
    size_t best_pos = syms.size();
    for (size_t p = 0; p + 1 < syms.size(); ++p) {
      std::string key;
      key.reserve(syms[p].size() + 1 + syms[p + 1].size());
      key += syms[p];
      key.push_back(' ');
      key += syms[p + 1];
      const auto it = merge_ranks_.find(key);
      if (it != merge_ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_pos = p;
      }
    }
    if (best_pos == syms.size()) break;
    syms[best_pos] += syms[best_pos + 1];
    syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_pos + 1));
  }

  for (const auto& s : syms) {
    const auto it = token_to_id_.find(s);
    if (it != token_to_id_.end()) {
      out.push_back(it->second);
    }
  }
}

void Qwen4Tokenizer::encode_plain_text(const std::string& text, std::vector<int32_t>& out) const {
  const auto chunks = pretokenize_qwen(text);
  for (const auto& ch : chunks) {
    encode_segment_bpe(ch, out);
  }
}

std::vector<int32_t> Qwen4Tokenizer::encode(const std::string& text) const {
  std::vector<int32_t> out;
  size_t pos = 0;
  while (pos < text.size()) {
    size_t best_idx = std::string::npos;
    int32_t best_id = -1;
    size_t best_len = 0;
    for (const auto& st : special_tokens_) {
      if (text.compare(pos, st.first.size(), st.first) == 0) {
        best_idx = pos;
        best_id = st.second;
        best_len = st.first.size();
        break; // sorted longest-first
      }
    }
    if (best_idx == pos) {
      out.push_back(best_id);
      pos += best_len;
      continue;
    }
    // Scan until next special token occurrence.
    size_t next_special = text.size();
    for (const auto& st : special_tokens_) {
      const size_t found = text.find(st.first, pos);
      if (found != std::string::npos && found < next_special) {
        next_special = found;
      }
    }
    encode_plain_text(text.substr(pos, next_special - pos), out);
    pos = next_special;
  }
  return out;
}

std::string Qwen4Tokenizer::decode_token(int32_t id) const {
  if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return {};
  const size_t u = static_cast<size_t>(id);
  const int32_t tt = (u < token_types_.size()) ? token_types_[u] : 1;
  if (tt == 3) {
    // Preserve reasoning delimiters so Studio UI and voice bridge can strip or collapse <think>...</think>.
    if (id_to_token_[u] == "<think>" || id_to_token_[u] == "</think>") {
      return id_to_token_[u];
    }
    return {}; // hide other control tokens
  }
  return bytes_from_gpt2_utf8(id_to_token_[u]);
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& ids) const {
  std::string out;
  for (int32_t id : ids) out += decode_token(id);
  return out;
}

std::string Qwen4Tokenizer::format_chat_prompt(const std::vector<ChatMessage>& messages,
                                               bool add_generation_prompt) {
  std::string s;
  for (const auto& m : messages) {
    s += "<|im_start|>";
    s += m.role;
    s += "\n";
    s += m.content;
    s += "<|im_end|>\n";
  }
  if (add_generation_prompt) {
    s += "<|im_start|>assistant\n";
  }
  return s;
}

bool Qwen4Tokenizer::is_stop_token(int32_t id) const noexcept {
  return id == static_cast<int32_t>(eos_id_) || (im_end_id_ >= 0 && id == im_end_id_) || id == 248044;
}

} // namespace felsic::omni
