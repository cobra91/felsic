// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/agnes31_loader.hpp"

#include "felsic_kernels/omni_quant_dispatch.hpp"

#include <cstring>
#include <filesystem>
#include <limits>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace felsic::omni {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF"
constexpr uint64_t kDefaultGgufAlign = 32ULL;

enum GgufValType : uint32_t {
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

  bool skip_scalar(uint32_t t) noexcept {
    switch (t) {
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

  bool skip_val(uint32_t t, int depth = 0) noexcept {
    if (depth > 8) return false;
    if (t != T_ARRAY) return skip_scalar(t);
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

  bool read_u64_scalar(uint32_t t, uint64_t& out) noexcept {
    switch (t) {
      case T_UINT8: { uint8_t v = 0; if (!read_pod(v)) return false; out = v; return true; }
      case T_INT8: { int8_t v = 0; if (!read_pod(v) || v < 0) return false; out = static_cast<uint64_t>(v); return true; }
      case T_UINT16: { uint16_t v = 0; if (!read_pod(v)) return false; out = v; return true; }
      case T_INT16: { int16_t v = 0; if (!read_pod(v) || v < 0) return false; out = static_cast<uint64_t>(v); return true; }
      case T_UINT32: { uint32_t v = 0; if (!read_pod(v)) return false; out = v; return true; }
      case T_INT32: { int32_t v = 0; if (!read_pod(v) || v < 0) return false; out = static_cast<uint64_t>(v); return true; }
      case T_UINT64: return read_pod(out);
      case T_INT64: { int64_t v = 0; if (!read_pod(v) || v < 0) return false; out = static_cast<uint64_t>(v); return true; }
      default: return false;
    }
  }

  bool read_u64_array(uint64_t* dst, size_t max_n, size_t& out_n) noexcept {
    uint32_t et = 0;
    uint64_t cnt = 0;
    if (!read_pod(et) || !read_pod(cnt) || cnt > max_n) return false;
    for (uint64_t i = 0; i < cnt; ++i) {
      if (!read_u64_scalar(et, dst[i])) return false;
    }
    out_n = static_cast<size_t>(cnt);
    return true;
  }

  bool read_str_array(std::vector<std::string>& out) {
    uint32_t et = 0;
    uint64_t cnt = 0;
    if (!read_pod(et) || et != T_STRING || !read_pod(cnt) || cnt > 2000000ULL) return false;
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
    out.resize(static_cast<size_t>(cnt));
    for (uint64_t i = 0; i < cnt; ++i) {
      if (et == T_INT32) {
        if (!read_pod(out[i])) return false;
      } else if (et == T_UINT32) {
        uint32_t v = 0;
        if (!read_pod(v)) return false;
        out[i] = static_cast<int32_t>(v);
      } else {
        return false;
      }
    }
    return true;
  }
};

uint64_t align_up(uint64_t x, uint64_t a) noexcept {
  if (a == 0) return x;
  const uint64_t rem = x % a;
  if (rem == 0) return x;
  const uint64_t add = a - rem;
  return (x <= std::numeric_limits<uint64_t>::max() - add) ? (x + add) : 0;
}

std::string derive_shard2_path(const std::string& shard1_path) {
  const std::string needle = "-00001-of-00002.gguf";
  const auto pos = shard1_path.rfind(needle);
  if (pos == std::string::npos) return {};
  return shard1_path.substr(0, pos) + "-00002-of-00002.gguf";
}

bool parse_shard(const MappedFile& file,
                 uint32_t shard_index,
                 bool parse_meta,
                 Agnes31Metadata& meta,
                 std::unordered_map<std::string, TensorView>& tensors,
                 std::string& error) {
  BufReader r{file.data(), file.size(), 0};
  uint32_t magic = 0, version = 0;
  uint64_t n_tensors = 0, n_kv = 0;
  if (!r.read_pod(magic) || magic != kGgufMagic) {
    error = "invalid_gguf_magic";
    return false;
  }
  if (!r.read_pod(version) || (version != 2 && version != 3)) {
    error = "unsupported_gguf_version";
    return false;
  }
  if (!r.read_pod(n_tensors) || !r.read_pod(n_kv)) {
    error = "truncated_gguf_header";
    return false;
  }
  if (n_tensors > 1000000ULL || n_kv > 1000000ULL) {
    error = "gguf_count_out_of_range";
    return false;
  }

  uint64_t alignment = kDefaultGgufAlign;
  bool got_mult = false, got_off = false, got_prime = false;

  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string key;
    uint32_t vt = 0;
    if (!r.read_str(key) || !r.read_pod(vt)) {
      error = "corrupt_metadata_entry";
      return false;
    }

    if (key == "general.alignment") {
      uint64_t a = 0;
      if (!r.read_u64_scalar(vt, a) || a == 0 || a > (1ULL << 24) || (a & (a - 1ULL)) != 0) {
        error = "invalid_gguf_alignment";
        return false;
      }
      alignment = a;
      continue;
    }

    if (!parse_meta) {
      if (!r.skip_val(vt)) {
        error = "corrupt_metadata_value";
        return false;
      }
      continue;
    }

    if (key == "general.architecture" && vt == T_STRING) {
      if (!r.read_str(meta.architecture)) { error = "bad_arch"; return false; }
    } else if (key == "qwen4exp.block_count") {
      uint64_t v = 0;
      if (!r.read_u64_scalar(vt, v)) { error = "bad_block_count"; return false; }
      meta.block_count = static_cast<uint32_t>(v);
    } else if (key == "qwen4exp.nextn_predict_layers") {
      uint64_t v = 0;
      if (!r.read_u64_scalar(vt, v)) { error = "bad_nextn"; return false; }
      meta.nextn_predict_layers = static_cast<uint32_t>(v);
    } else if (key == "qwen4exp.embedding_length") {
      uint64_t v = 0;
      if (!r.read_u64_scalar(vt, v)) { error = "bad_embd_len"; return false; }
      meta.embedding_length = static_cast<uint32_t>(v);
    } else if (key == "qwen4exp.attention.head_count") {
      uint64_t v = 0;
      if (!r.read_u64_scalar(vt, v)) { error = "bad_hc"; return false; }
      meta.head_count = static_cast<uint32_t>(v);
    } else if (key == "qwen4exp.attention.head_count_kv") {
      uint64_t v = 0;
      if (!r.read_u64_scalar(vt, v)) { error = "bad_hckv"; return false; }
      meta.head_count_kv = static_cast<uint32_t>(v);
    } else if (key == "qwen4exp.attention.key_length") {
      uint64_t v = 0;
      if (!r.read_u64_scalar(vt, v)) { error = "bad_kl"; return false; }
      meta.key_length = static_cast<uint32_t>(v);
    } else if (key == "qwen4exp.attention.layer_norm_rms_epsilon" && vt == T_FLOAT32) {
      if (!r.read_pod(meta.rms_eps)) { error = "bad_rms_eps"; return false; }
    } else if (key == "qwen4exp.rope.freq_base" && vt == T_FLOAT32) {
      if (!r.read_pod(meta.rope_freq_base)) { error = "bad_rope_base"; return false; }
    } else if (key == "qwen4exp.ple.eos_token_id") {
      uint64_t v = 0;
      if (!r.read_u64_scalar(vt, v)) { error = "bad_ple_eos"; return false; }
      meta.ple_eos_token_id = static_cast<int32_t>(v);
    } else if (key == "qwen4exp.ple.layer_multipliers" && vt == T_ARRAY) {
      size_t n = 0;
      if (!r.read_u64_array(meta.ple_multipliers, 3, n) || n != 3) { error = "bad_ple_mult"; return false; }
      got_mult = true;
    } else if (key == "qwen4exp.ple.head_offsets" && vt == T_ARRAY) {
      size_t n = 0;
      if (!r.read_u64_array(meta.ple_offsets, 16, n) || n != 16) { error = "bad_ple_off"; return false; }
      got_off = true;
    } else if (key == "qwen4exp.ple.head_vocab_sizes" && vt == T_ARRAY) {
      size_t n = 0;
      if (!r.read_u64_array(meta.ple_primes, 16, n) || n != 16) { error = "bad_ple_prime"; return false; }
      got_prime = true;
    } else if (key == "tokenizer.ggml.eos_token_id") {
      uint64_t v = 0;
      if (!r.read_u64_scalar(vt, v)) { error = "bad_eos"; return false; }
      meta.eos_token_id = static_cast<uint32_t>(v);
    } else if (key == "tokenizer.ggml.bos_token_id") {
      uint64_t v = 0;
      if (!r.read_u64_scalar(vt, v)) { error = "bad_bos"; return false; }
      meta.bos_token_id = static_cast<uint32_t>(v);
    } else if (key == "tokenizer.ggml.padding_token_id") {
      uint64_t v = 0;
      if (!r.read_u64_scalar(vt, v)) { error = "bad_pad"; return false; }
      meta.pad_token_id = static_cast<uint32_t>(v);
    } else if (key == "tokenizer.chat_template" && vt == T_STRING) {
      if (!r.read_str(meta.chat_template, 1024ULL * 1024ULL)) { error = "bad_chat_template"; return false; }
    } else if (key == "tokenizer.ggml.tokens" && vt == T_ARRAY) {
      if (!r.read_str_array(meta.tokens)) { error = "bad_tokens"; return false; }
    } else if (key == "tokenizer.ggml.merges" && vt == T_ARRAY) {
      if (!r.read_str_array(meta.merges)) { error = "bad_merges"; return false; }
    } else if (key == "tokenizer.ggml.token_type" && vt == T_ARRAY) {
      if (!r.read_i32_array(meta.token_types)) { error = "bad_token_types"; return false; }
    } else {
      if (!r.skip_val(vt)) {
        error = "corrupt_metadata_value";
        return false;
      }
    }
  }

  if (parse_meta && got_mult && got_off && got_prime) {
    meta.has_ple_meta = true;
  }

  struct RawInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggml_type = 0;
    uint64_t offset = 0;
  };
  std::vector<RawInfo> raw;
  raw.reserve(static_cast<size_t>(n_tensors));

  for (uint64_t i = 0; i < n_tensors; ++i) {
    RawInfo info;
    uint32_t nd = 0;
    if (!r.read_str(info.name, 4096) || !r.read_pod(nd) || nd > 8) {
      error = "corrupt_tensor_info";
      return false;
    }
    info.dims.resize(nd);
    for (uint32_t d = 0; d < nd; ++d) {
      if (!r.read_pod(info.dims[d])) {
        error = "corrupt_tensor_dims";
        return false;
      }
    }
    if (!r.read_pod(info.ggml_type) || !r.read_pod(info.offset)) {
      error = "corrupt_tensor_tail";
      return false;
    }
    raw.push_back(std::move(info));
  }

  const uint64_t data_base = align_up(r.pos, alignment);
  if (data_base < r.pos || data_base > file.size()) {
    error = "corrupt_data_offset";
    return false;
  }

  for (auto& info : raw) {
    const uint64_t nbytes = gguf_tensor_bytes(info.ggml_type, info.dims);
    if (nbytes == 0) {
      error = "invalid_tensor_size:" + info.name;
      return false;
    }
    if (info.offset > file.size() - data_base || nbytes > file.size() - data_base - info.offset) {
      error = "tensor_out_of_bounds:" + info.name;
      return false;
    }
    TensorView tv;
    tv.data = file.data() + data_base + info.offset;
    tv.n_bytes = nbytes;
    tv.ggml_type = info.ggml_type;
    tv.shard_index = shard_index;
    tv.dims = std::move(info.dims);
    tensors[std::move(info.name)] = std::move(tv);
  }
  return true;
}

} // namespace

MappedFile::~MappedFile() {
  close();
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(other.data_),
      size_(other.size_)
#ifdef _WIN32
      , file_handle_(other.file_handle_),
      map_handle_(other.map_handle_)
#else
      , fd_(other.fd_)
#endif
{
  other.data_ = nullptr;
  other.size_ = 0;
#ifdef _WIN32
  other.file_handle_ = nullptr;
  other.map_handle_ = nullptr;
#else
  other.fd_ = -1;
#endif
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this != &other) {
    close();
    data_ = other.data_;
    size_ = other.size_;
#ifdef _WIN32
    file_handle_ = other.file_handle_;
    map_handle_ = other.map_handle_;
    other.file_handle_ = nullptr;
    other.map_handle_ = nullptr;
#else
    fd_ = other.fd_;
    other.fd_ = -1;
#endif
    other.data_ = nullptr;
    other.size_ = 0;
  }
  return *this;
}

bool MappedFile::open(const std::string& path, std::string& error) noexcept {
  close();
#ifdef _WIN32
  std::wstring wpath;
  const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
  if (wlen <= 0) {
    error = "mmap_path_convert_failed:" + path;
    return false;
  }
  wpath.resize(static_cast<size_t>(wlen));
  MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
  HANDLE hf = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (hf == INVALID_HANDLE_VALUE) {
    error = "mmap_open_failed:" + path;
    return false;
  }
  LARGE_INTEGER li{};
  if (!GetFileSizeEx(hf, &li) || li.QuadPart <= 0) {
    CloseHandle(hf);
    error = "mmap_size_failed:" + path;
    return false;
  }
  HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!hm) {
    CloseHandle(hf);
    error = "mmap_create_mapping_failed:" + path;
    return false;
  }
  void* ptr = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
  if (!ptr) {
    CloseHandle(hm);
    CloseHandle(hf);
    error = "mmap_view_failed:" + path;
    return false;
  }
  file_handle_ = hf;
  map_handle_ = hm;
  data_ = static_cast<const uint8_t*>(ptr);
  size_ = static_cast<uint64_t>(li.QuadPart);
  return true;
#else
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    error = "mmap_open_failed:" + path;
    return false;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    error = "mmap_stat_failed:" + path;
    return false;
  }
  void* ptr = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  if (ptr == MAP_FAILED) {
    ::close(fd);
    error = "mmap_failed:" + path;
    return false;
  }
  fd_ = fd;
  data_ = static_cast<const uint8_t*>(ptr);
  size_ = static_cast<uint64_t>(st.st_size);
  return true;
#endif
}

void MappedFile::close() noexcept {
#ifdef _WIN32
  if (data_) {
    UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (map_handle_) {
    CloseHandle(static_cast<HANDLE>(map_handle_));
    map_handle_ = nullptr;
  }
  if (file_handle_) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (data_ && size_ > 0) {
    ::munmap(const_cast<uint8_t*>(data_), static_cast<size_t>(size_));
    data_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
#endif
  size_ = 0;
}

uint64_t gguf_tensor_bytes(uint32_t ggml_type, const std::vector<uint64_t>& dims) noexcept {
  if (dims.empty()) return 0;
  const uint64_t cols = dims[0];
  if (cols == 0 || cols > std::numeric_limits<uint32_t>::max()) return 0;
  uint64_t rows = 1;
  for (size_t i = 1; i < dims.size(); ++i) {
    if (dims[i] == 0) return 0;
    if (rows > std::numeric_limits<uint64_t>::max() / dims[i]) return 0;
    rows *= dims[i];
  }

  const uint64_t rb = felsic::kernels::quant_row_bytes(ggml_type, static_cast<uint32_t>(cols));
  if (rb > 0) {
    if (rb > std::numeric_limits<uint64_t>::max() / rows) return 0;
    return rb * rows;
  }

  // Fallback for block types not in GEMV dispatcher (e.g. MTP blk.48).
  if (cols > std::numeric_limits<uint64_t>::max() / rows) return 0;
  const uint64_t total = cols * rows;
  if ((total % 256ULL) != 0) return 0;
  const uint64_t blocks = total / 256ULL;
  uint64_t bsz = 0;
  switch (ggml_type) {
    case 17: bsz = 74ULL; break;   // IQ2_XS
    case 18: bsz = 98ULL; break;   // IQ3_XXS
    case 19: bsz = 50ULL; break;   // IQ1_S
    case 22: bsz = 82ULL; break;   // IQ2_S
    case 29: bsz = 56ULL; break;   // IQ1_M
    default: return 0;
  }
  if (blocks > std::numeric_limits<uint64_t>::max() / bsz) return 0;
  return blocks * bsz;
}

bool Agnes31Model::open(const std::string& shard1_path,
                        const std::string& shard2_path,
                        std::string& error) {
  close();
  if (!shard1_.open(shard1_path, error)) return false;
  if (!parse_shard(shard1_, 0, true, meta_, tensors_, error)) {
    close();
    return false;
  }

  std::string s2 = shard2_path;
  if (s2.empty()) {
    const std::string guessed = derive_shard2_path(shard1_path);
    std::error_code ec;
    if (!guessed.empty() && std::filesystem::exists(guessed, ec) && !ec) {
      s2 = guessed;
    }
  }
  if (!s2.empty()) {
    if (!shard2_.open(s2, error)) {
      close();
      return false;
    }
    if (!parse_shard(shard2_, 1, false, meta_, tensors_, error)) {
      close();
      return false;
    }
    if (const TensorView* ple = find_tensor("per_layer_token_embd.weight")) {
      ple_table_ = *ple;
    }
  }
  return true;
}

void Agnes31Model::close() noexcept {
  tensors_.clear();
  ple_table_ = {};
  meta_ = {};
  shard2_.close();
  shard1_.close();
}

const TensorView* Agnes31Model::find_tensor(const std::string& name) const noexcept {
  const auto it = tensors_.find(name);
  return (it != tensors_.end()) ? &it->second : nullptr;
}

} // namespace felsic::omni
