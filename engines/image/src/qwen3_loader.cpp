// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/qwen3_loader.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace felsic::image {

namespace {

template <typename T>
bool read_le(std::ifstream& f, T& out) {
  f.read(reinterpret_cast<char*>(&out), sizeof(T));
  return f.gcount() == static_cast<std::streamsize>(sizeof(T));
}

bool read_gguf_str(std::ifstream& f, std::string& out) {
  uint64_t len = 0;
  if (!read_le(f, len) || len > 16ULL * 1024ULL * 1024ULL) return false;
  out.resize(static_cast<size_t>(len));
  if (len > 0) {
    f.read(out.data(), static_cast<std::streamsize>(len));
    if (static_cast<uint64_t>(f.gcount()) != len) return false;
  }
  return true;
}

uint64_t scalar_type_size(uint32_t t) noexcept {
  switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
  }
}

uint64_t align_up(uint64_t v, uint64_t a) noexcept {
  return ((v + a - 1u) / a) * a;
}

// Standard GPT-2 bytes-to-unicode table (encodes raw byte 0..255 into UTF-8 codepoint string).
std::string byte_to_gpt2_utf8(uint8_t b) {
  auto encode_cp = [](uint32_t cp) -> std::string {
    std::string s;
    if (cp <= 0x7Fu) {
      s.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
  };
  static const std::array<std::string, 256> table = [&]() {
    std::array<std::string, 256> t;
    std::array<bool, 256> direct{};
    for (int i = 33; i <= 126; ++i) direct[i] = true;
    for (int i = 161; i <= 172; ++i) direct[i] = true;
    for (int i = 174; i <= 255; ++i) direct[i] = true;
    uint32_t next_cp = 256;
    for (int i = 0; i < 256; ++i) {
      if (direct[i]) t[i] = encode_cp(static_cast<uint32_t>(i));
      else t[i] = encode_cp(next_cp++);
    }
    return t;
  }();
  return table[b];
}

} // namespace

bool Qwen3TextEncoderLoader::load_gguf(const std::string& path, std::string& error) {
  loaded_ = false;
  path_.clear();
  cfg_ = {};
  data_offset_ = 0;
  vocab_.clear();
  token_to_id_.clear();
  merge_ranks_.clear();
  tensors_.clear();

  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) {
    error = "cannot_open_qwen3_gguf";
    return false;
  }
  char magic[4]{};
  f.read(magic, 4);
  if (f.gcount() != 4 || std::string(magic, 4) != "GGUF") {
    error = "invalid_gguf_magic";
    return false;
  }

  uint32_t version = 0;
  uint64_t tensor_count = 0;
  uint64_t kv_count = 0;
  if (!read_le(f, version) || !read_le(f, tensor_count) || !read_le(f, kv_count)) {
    error = "truncated_gguf_header";
    return false;
  }
  if (version < 2 || version > 3) {
    error = "unsupported_gguf_version";
    return false;
  }

  auto skip_bytes = [&](uint64_t n) -> bool {
    f.seekg(static_cast<std::streamoff>(n), std::ios::cur);
    return f.good();
  };

  for (uint64_t i = 0; i < kv_count; ++i) {
    std::string key;
    uint32_t vt = 0;
    if (!read_gguf_str(f, key) || !read_le(f, vt)) {
      error = "truncated_kv_header";
      return false;
    }
    if (vt == 8) { // string
      std::string val;
      if (!read_gguf_str(f, val)) { error = "truncated_kv_string"; return false; }
    } else if (vt == 9) { // array
      uint32_t et = 0;
      uint64_t el = 0;
      if (!read_le(f, et) || !read_le(f, el)) { error = "truncated_kv_array"; return false; }
      if (et == 8) {
        if (key == "tokenizer.ggml.tokens") {
          vocab_.reserve(static_cast<size_t>(el));
          token_to_id_.reserve(static_cast<size_t>(el));
          for (uint64_t j = 0; j < el; ++j) {
            std::string tok;
            if (!read_gguf_str(f, tok)) { error = "truncated_vocab_token"; return false; }
            token_to_id_[tok] = static_cast<int32_t>(j);
            vocab_.push_back(std::move(tok));
          }
        } else if (key == "tokenizer.ggml.merges") {
          merge_ranks_.reserve(static_cast<size_t>(el));
          for (uint64_t j = 0; j < el; ++j) {
            std::string m;
            if (!read_gguf_str(f, m)) { error = "truncated_merge"; return false; }
            merge_ranks_[std::move(m)] = static_cast<uint32_t>(j);
          }
        } else {
          for (uint64_t j = 0; j < el; ++j) {
            std::string tmp;
            if (!read_gguf_str(f, tmp)) { error = "truncated_str_array"; return false; }
          }
        }
      } else {
        const uint64_t sz = scalar_type_size(et);
        if (sz == 0 || !skip_bytes(el * sz)) { error = "unsupported_array_type"; return false; }
      }
    } else if (vt == 4 || vt == 5) { // uint32 / int32
      uint32_t v = 0;
      if (!read_le(f, v)) { error = "truncated_kv_u32"; return false; }
      if (key == "qwen3.block_count" || key == "qwen3vl.block_count") cfg_.block_count = v;
      else if (key == "qwen3.embedding_length" || key == "qwen3vl.embedding_length") cfg_.embedding_length = v;
      else if (key == "qwen3.feed_forward_length" || key == "qwen3vl.feed_forward_length") cfg_.feed_forward_length = v;
      else if (key == "qwen3.attention.head_count" || key == "qwen3vl.attention.head_count") cfg_.head_count = v;
      else if (key == "qwen3.attention.head_count_kv" || key == "qwen3vl.attention.head_count_kv") cfg_.head_count_kv = v;
      else if (key == "qwen3.attention.key_length" || key == "qwen3vl.attention.key_length") cfg_.key_length = v;
      else if (key == "qwen3.attention.value_length" || key == "qwen3vl.attention.value_length") cfg_.value_length = v;
      else if (key == "tokenizer.ggml.bos_token_id") cfg_.bos_token_id = v;
      else if (key == "tokenizer.ggml.eos_token_id") cfg_.eos_token_id = v;
      else if (key == "tokenizer.ggml.padding_token_id") cfg_.pad_token_id = v;
    } else if (vt == 6) { // float32
      float v = 0.0f;
      if (!read_le(f, v)) { error = "truncated_kv_f32"; return false; }
      if (key == "qwen3.rope.freq_base" || key == "qwen3vl.rope.freq_base") cfg_.rope_freq_base = v;
      else if (key == "qwen3.attention.layer_norm_rms_epsilon" || key == "qwen3vl.attention.layer_norm_rms_epsilon") cfg_.rms_eps = v;
    } else {
      const uint64_t sz = scalar_type_size(vt);
      if (sz == 0 || !skip_bytes(sz)) { error = "unsupported_kv_type"; return false; }
    }
  }

  for (uint64_t i = 0; i < tensor_count; ++i) {
    Qwen3TensorEntry e;
    uint32_t n_dims = 0;
    if (!read_gguf_str(f, e.name) || !read_le(f, n_dims) || n_dims > 8) {
      error = "truncated_tensor_entry";
      return false;
    }
    e.dims.resize(n_dims);
    for (uint32_t d = 0; d < n_dims; ++d) {
      if (!read_le(f, e.dims[d])) { error = "truncated_tensor_dim"; return false; }
    }
    if (!read_le(f, e.ggml_type) || !read_le(f, e.rel_offset)) {
      error = "truncated_tensor_meta";
      return false;
    }
    tensors_[e.name] = std::move(e);
  }

  const auto pos = f.tellg();
  if (pos < 0) { error = "tellg_failed"; return false; }
  data_offset_ = align_up(static_cast<uint64_t>(pos), 32ULL);
  for (auto& [_, t] : tensors_) {
    t.abs_offset = data_offset_ + t.rel_offset;
  }

  if (cfg_.block_count == 0 || vocab_.empty() || tensors_.empty()) {
    error = "incomplete_qwen3_gguf";
    return false;
  }
  path_ = path;
  loaded_ = true;
  return true;
}

std::vector<int32_t> Qwen3TextEncoderLoader::encode(const std::string& prompt, bool add_bos) const {
  std::vector<int32_t> ids;
  if (!loaded_) return ids;
  if (add_bos) ids.push_back(static_cast<int32_t>(cfg_.bos_token_id));
  if (prompt.empty()) return ids;

  // Byte-level GPT-2 BPE encoding with exact special-token passthrough
  // (required for Flux.2 Klein 9B chat template tags).
  static const char* const kSpecials[] = {
      "<|im_start|>",
      "<|im_end|>",
      "<|endoftext|>",
      "<think>",
      "</think>",
  };

  auto encode_plain = [&](const std::string& seg) {
    if (seg.empty()) return;
    std::vector<std::string> pieces;
    pieces.reserve(seg.size());
    for (unsigned char c : seg) {
      pieces.push_back(byte_to_gpt2_utf8(c));
    }
    while (pieces.size() > 1) {
      uint32_t best_rank = std::numeric_limits<uint32_t>::max();
      size_t best_i = 0;
      bool found = false;
      for (size_t i = 0; i + 1 < pieces.size(); ++i) {
        const auto it = merge_ranks_.find(pieces[i] + " " + pieces[i + 1]);
        if (it != merge_ranks_.end() && it->second < best_rank) {
          best_rank = it->second;
          best_i = i;
          found = true;
        }
      }
      if (!found) break;
      pieces[best_i] += pieces[best_i + 1];
      pieces.erase(pieces.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
    }
    ids.reserve(ids.size() + pieces.size());
    for (const auto& p : pieces) {
      const auto it = token_to_id_.find(p);
      if (it != token_to_id_.end()) {
        ids.push_back(it->second);
      }
    }
  };

  size_t pos = 0;
  while (pos < prompt.size()) {
    size_t best_pos = std::string::npos;
    std::string best_tok;
    for (const char* sp : kSpecials) {
      const std::string s(sp);
      const size_t f = prompt.find(s, pos);
      if (f != std::string::npos && (best_pos == std::string::npos || f < best_pos)) {
        best_pos = f;
        best_tok = s;
      }
    }
    if (best_pos == std::string::npos) {
      encode_plain(prompt.substr(pos));
      break;
    }
    if (best_pos > pos) {
      encode_plain(prompt.substr(pos, best_pos - pos));
    }
    const auto it = token_to_id_.find(best_tok);
    if (it != token_to_id_.end()) {
      ids.push_back(it->second);
    } else {
      encode_plain(best_tok);
    }
    pos = best_pos + best_tok.size();
  }
  return ids;
}

} // namespace felsic::image
