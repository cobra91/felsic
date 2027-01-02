// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/minicpm_loader.hpp"

#include <cstring>
#include <limits>

namespace felsic::omni {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF"
constexpr uint64_t kDefaultAlign = 32ULL;

enum GgufType : uint32_t {
  T_UINT8 = 0,
  T_INT8 = 1,
  T_UINT16 = 2,
  T_INT16 = 3,
  T_UINT32 = 4,
  T_INT32 = 5,
  T_FLOAT32 = 6,
  T_BOOL = 7,
  T_STRING = 8,
  T_ARRAY = 9,
  T_UINT64 = 10,
  T_INT64 = 11,
  T_FLOAT64 = 12,
};

struct BufReader {
  const uint8_t* base = nullptr;
  uint64_t size = 0;
  uint64_t pos = 0;

  bool can_read(uint64_t n) const noexcept {
    return n <= size && pos <= size - n;
  }

  template <typename T>
  bool read_pod(T& out) noexcept {
    if (!can_read(sizeof(T))) return false;
    std::memcpy(&out, base + pos, sizeof(T));
    pos += sizeof(T);
    return true;
  }

  bool skip(uint64_t n) noexcept {
    if (!can_read(n)) return false;
    pos += n;
    return true;
  }

  bool read_str(std::string& out, uint64_t max_len = 64ULL * 1024ULL * 1024ULL) {
    uint64_t len = 0;
    if (!read_pod(len) || len > max_len || !can_read(len)) return false;
    out.assign(reinterpret_cast<const char*>(base + pos), static_cast<size_t>(len));
    pos += len;
    return true;
  }

  bool read_u64(uint32_t vt, uint64_t& out) noexcept {
    switch (vt) {
      case T_UINT8:  { uint8_t v = 0; if (!read_pod(v)) return false; out = v; return true; }
      case T_INT8:   { int8_t v = 0; if (!read_pod(v) || v < 0) return false; out = static_cast<uint64_t>(v); return true; }
      case T_UINT16: { uint16_t v = 0; if (!read_pod(v)) return false; out = v; return true; }
      case T_INT16:  { int16_t v = 0; if (!read_pod(v) || v < 0) return false; out = static_cast<uint64_t>(v); return true; }
      case T_UINT32: { uint32_t v = 0; if (!read_pod(v)) return false; out = v; return true; }
      case T_INT32:  { int32_t v = 0; if (!read_pod(v) || v < 0) return false; out = static_cast<uint64_t>(v); return true; }
      case T_UINT64: return read_pod(out);
      case T_INT64:  { int64_t v = 0; if (!read_pod(v) || v < 0) return false; out = static_cast<uint64_t>(v); return true; }
      default: return false;
    }
  }

  bool read_f32(uint32_t vt, float& out) noexcept {
    if (vt == T_FLOAT32) return read_pod(out);
    if (vt == T_FLOAT64) {
      double d = 0.0;
      if (!read_pod(d)) return false;
      out = static_cast<float>(d);
      return true;
    }
    return false;
  }

  bool read_str_array(std::vector<std::string>& out) {
    uint32_t et = 0;
    uint64_t cnt = 0;
    if (!read_pod(et) || et != T_STRING || !read_pod(cnt) || cnt > 2000000ULL) return false;
    // Each GGUF string occupies at least 8 bytes (uint64 length prefix).
    if (cnt > (size - pos) / 8ULL) return false;
    out.clear();
    out.reserve(static_cast<size_t>(cnt));
    for (uint64_t i = 0; i < cnt; ++i) {
      std::string s;
      if (!read_str(s, 1024ULL * 1024ULL)) return false;
      out.push_back(std::move(s));
    }
    return true;
  }

  bool read_i32_array(std::vector<int32_t>& out) {
    uint32_t et = 0;
    uint64_t cnt = 0;
    if (!read_pod(et) || !read_pod(cnt) || cnt > 2000000ULL) return false;
    if ((et != T_INT32 && et != T_UINT32) || cnt > (size - pos) / 4ULL) return false;
    out.resize(static_cast<size_t>(cnt));
    for (uint64_t i = 0; i < cnt; ++i) {
      if (et == T_INT32) {
        if (!read_pod(out[i])) return false;
      } else {
        uint32_t v = 0;
        if (!read_pod(v)) return false;
        out[i] = static_cast<int32_t>(v);
      }
    }
    return true;
  }

  bool skip_scalar(uint32_t vt) noexcept {
    switch (vt) {
      case T_UINT8:
      case T_INT8:
      case T_BOOL: return skip(1);
      case T_UINT16:
      case T_INT16: return skip(2);
      case T_UINT32:
      case T_INT32:
      case T_FLOAT32: return skip(4);
      case T_UINT64:
      case T_INT64:
      case T_FLOAT64: return skip(8);
      case T_STRING: {
        uint64_t len = 0;
        if (!read_pod(len) || len > 256ULL * 1024ULL * 1024ULL) return false;
        return skip(len);
      }
      default: return false;
    }
  }

  bool skip_val(uint32_t vt, int depth = 0) noexcept {
    if (depth > 8) return false;
    if (vt != T_ARRAY) return skip_scalar(vt);
    uint32_t et = 0;
    uint64_t cnt = 0;
    if (!read_pod(et) || !read_pod(cnt) || cnt > 50000000ULL) return false;
    if (et != T_STRING && et != T_ARRAY) {
      uint64_t es = 0;
      switch (et) {
        case T_UINT8:
        case T_INT8:
        case T_BOOL: es = 1; break;
        case T_UINT16:
        case T_INT16: es = 2; break;
        case T_UINT32:
        case T_INT32:
        case T_FLOAT32: es = 4; break;
        case T_UINT64:
        case T_INT64:
        case T_FLOAT64: es = 8; break;
        default: return false;
      }
      if (es > 0 && cnt > (size / es)) return false;
      return skip(cnt * es);
    }
    for (uint64_t i = 0; i < cnt; ++i) {
      if (!skip_val(et, depth + 1)) return false;
    }
    return true;
  }
};

uint64_t align_up(uint64_t x, uint64_t a) noexcept {
  if (a == 0) return x;
  const uint64_t rem = x % a;
  if (rem == 0) return x;
  const uint64_t add = a - rem;
  return (x <= std::numeric_limits<uint64_t>::max() - add) ? (x + add) : 0ULL;
}

} // namespace

bool MiniCpmModel::open(const std::string& gguf_path, std::string& error) {
  close();
  if (!file_.open(gguf_path, error)) return false;

  BufReader r{file_.data(), file_.size(), 0};
  uint32_t magic = 0, version = 0;
  uint64_t n_tensors = 0, n_kv = 0;
  if (!r.read_pod(magic) || magic != kGgufMagic) {
    error = "invalid_gguf_magic";
    close();
    return false;
  }
  if (!r.read_pod(version) || (version != 2u && version != 3u)) {
    error = "unsupported_gguf_version";
    close();
    return false;
  }
  if (!r.read_pod(n_tensors) || !r.read_pod(n_kv)) {
    error = "truncated_gguf_header";
    close();
    return false;
  }
  if (n_tensors > 1000000ULL || n_kv > 1000000ULL) {
    error = "gguf_count_out_of_range";
    close();
    return false;
  }

  uint64_t alignment = kDefaultAlign;
  auto llm_key = [](const std::string& k, const char* field) -> bool {
    static constexpr const char kPrefix[] = "qwen35moe.";
    static constexpr size_t kPrefixLen = sizeof(kPrefix) - 1;
    const size_t fl = std::strlen(field);
    return k.size() == kPrefixLen + fl &&
           k.compare(0, kPrefixLen, kPrefix) == 0 &&
           k.compare(kPrefixLen, fl, field) == 0;
  };

  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string key;
    uint32_t vt = 0;
    if (!r.read_str(key) || !r.read_pod(vt)) {
      error = "corrupt_gguf_kv";
      close();
      return false;
    }

    auto read_u32_into = [&](uint32_t& dst) -> bool {
      uint64_t v = 0;
      if (!r.read_u64(vt, v) || v > 0xFFFFFFFFULL) return false;
      dst = static_cast<uint32_t>(v);
      return true;
    };

    bool ok = true;
    if (key == "general.alignment") {
      uint64_t a = 0;
      ok = r.read_u64(vt, a) && a >= 16ULL && a <= (1ULL << 24) && (a & (a - 1ULL)) == 0;
      if (ok) alignment = a;
    } else if (key == "general.architecture" && vt == T_STRING) {
      ok = r.read_str(meta_.architecture);
    } else if (key == "general.name" && vt == T_STRING) {
      ok = r.read_str(meta_.name);
    } else if (llm_key(key, "block_count")) {
      ok = read_u32_into(meta_.block_count);
    } else if (llm_key(key, "full_attention_interval")) {
      ok = read_u32_into(meta_.full_attention_interval);
    } else if (llm_key(key, "embedding_length")) {
      ok = read_u32_into(meta_.embedding_length);
    } else if (llm_key(key, "context_length")) {
      ok = read_u32_into(meta_.context_length);
    } else if (llm_key(key, "attention.head_count")) {
      ok = read_u32_into(meta_.head_count);
    } else if (llm_key(key, "attention.head_count_kv")) {
      ok = read_u32_into(meta_.head_count_kv);
    } else if (llm_key(key, "attention.key_length")) {
      ok = read_u32_into(meta_.key_length);
    } else if (llm_key(key, "attention.value_length")) {
      ok = read_u32_into(meta_.value_length);
    } else if (llm_key(key, "attention.layer_norm_rms_epsilon")) {
      ok = r.read_f32(vt, meta_.rms_eps);
    } else if (llm_key(key, "rope.freq_base")) {
      ok = r.read_f32(vt, meta_.rope_freq_base);
    } else if (llm_key(key, "rope.dimension_count")) {
      ok = read_u32_into(meta_.rope_dimension_count);
    } else if (llm_key(key, "rope.dimension_sections") && vt == T_ARRAY) {
      std::vector<int32_t> sec;
      ok = r.read_i32_array(sec);
      if (ok) {
        for (size_t s = 0; s < 4 && s < sec.size(); ++s) {
          meta_.rope_sections[s] = sec[s] > 0 ? static_cast<uint32_t>(sec[s]) : 0u;
        }
      }
    } else if (llm_key(key, "ssm.conv_kernel")) {
      ok = read_u32_into(meta_.ssm_conv_kernel);
    } else if (llm_key(key, "ssm.state_size")) {
      ok = read_u32_into(meta_.ssm_state_size);
    } else if (llm_key(key, "ssm.group_count")) {
      ok = read_u32_into(meta_.ssm_group_count);
    } else if (llm_key(key, "ssm.time_step_rank")) {
      ok = read_u32_into(meta_.ssm_time_step_rank);
    } else if (llm_key(key, "ssm.inner_size")) {
      ok = read_u32_into(meta_.ssm_inner_size);
    } else if (llm_key(key, "expert_count")) {
      ok = read_u32_into(meta_.expert_count);
    } else if (llm_key(key, "expert_used_count")) {
      ok = read_u32_into(meta_.expert_used_count);
    } else if (llm_key(key, "expert_feed_forward_length")) {
      ok = read_u32_into(meta_.expert_ffn_length);
    } else if (llm_key(key, "expert_shared_feed_forward_length")) {
      ok = read_u32_into(meta_.shared_expert_ffn_length);
    } else if (llm_key(key, "nextn_predict_layers")) {
      ok = read_u32_into(meta_.nextn_predict_layers);
    } else if (key == "tokenizer.ggml.model" && vt == T_STRING) {
      ok = r.read_str(meta_.tokenizer_model);
    } else if (key == "tokenizer.ggml.pre" && vt == T_STRING) {
      ok = r.read_str(meta_.tokenizer_pre);
    } else if (key == "tokenizer.ggml.bos_token_id") {
      ok = read_u32_into(meta_.bos_token_id);
    } else if (key == "tokenizer.ggml.eos_token_id") {
      ok = read_u32_into(meta_.eos_token_id);
    } else if (key == "tokenizer.ggml.padding_token_id") {
      ok = read_u32_into(meta_.pad_token_id);
    } else if (key == "tokenizer.ggml.unknown_token_id") {
      ok = read_u32_into(meta_.unk_token_id);
    } else if (key == "tokenizer.chat_template" && vt == T_STRING) {
      ok = r.read_str(meta_.chat_template);
    } else if (key == "tokenizer.ggml.tokens" && vt == T_ARRAY) {
      ok = r.read_str_array(meta_.tokens);
    } else if (key == "tokenizer.ggml.merges" && vt == T_ARRAY) {
      ok = r.read_str_array(meta_.merges);
    } else if (key == "tokenizer.ggml.token_type" && vt == T_ARRAY) {
      ok = r.read_i32_array(meta_.token_types);
    } else {
      ok = r.skip_val(vt);
    }

    if (!ok) {
      error = "failed_parsing_kv:" + key;
      close();
      return false;
    }
  }

  if (meta_.architecture != "qwen35moe") {
    error = "unsupported_minicpm_architecture:" + meta_.architecture;
    close();
    return false;
  }

  struct RawInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggml_type = 0;
    uint64_t rel_offset = 0;
  };
  std::vector<RawInfo> infos;
  infos.reserve(static_cast<size_t>(n_tensors));
  for (uint64_t i = 0; i < n_tensors; ++i) {
    RawInfo ti;
    uint32_t nd = 0;
    if (!r.read_str(ti.name) || !r.read_pod(nd) || nd > 4u) {
      error = "corrupt_tensor_info";
      close();
      return false;
    }
    ti.dims.resize(nd);
    for (uint32_t d = 0; d < nd; ++d) {
      if (!r.read_pod(ti.dims[d])) {
        error = "corrupt_tensor_dims";
        close();
        return false;
      }
    }
    if (!r.read_pod(ti.ggml_type) || !r.read_pod(ti.rel_offset)) {
      error = "corrupt_tensor_tail";
      close();
      return false;
    }
    infos.push_back(std::move(ti));
  }

  const uint64_t data_base = align_up(r.pos, alignment);
  if (data_base == 0ULL || data_base > file_.size()) {
    error = "invalid_tensor_data_offset";
    close();
    return false;
  }

  tensors_.clear();
  tensors_.reserve(infos.size() * 2);
  for (auto& ti : infos) {
    const uint64_t nb = gguf_tensor_bytes(ti.ggml_type, ti.dims);
    if (nb == 0ULL) {
      error = "unsupported_tensor_type:" + ti.name;
      close();
      return false;
    }
    if (ti.rel_offset > file_.size() - data_base || nb > file_.size() - (data_base + ti.rel_offset)) {
      error = "tensor_out_of_bounds:" + ti.name;
      close();
      return false;
    }
    TensorView tv;
    tv.data = file_.data() + data_base + ti.rel_offset;
    tv.n_bytes = nb;
    tv.ggml_type = ti.ggml_type;
    tv.shard_index = 0;
    tv.dims = std::move(ti.dims);
    tensors_.emplace(std::move(ti.name), std::move(tv));
  }
  return true;
}

void MiniCpmModel::close() noexcept {
  tensors_.clear();
  meta_ = MiniCpmMetadata{};
  file_.close();
}

const TensorView* MiniCpmModel::find_tensor(const std::string& name) const noexcept {
  const auto it = tensors_.find(name);
  return (it != tensors_.end()) ? &it->second : nullptr;
}

} // namespace felsic::omni
