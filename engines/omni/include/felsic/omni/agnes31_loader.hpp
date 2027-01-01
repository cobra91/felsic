// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace felsic::omni {

// Cross-platform read-only memory-mapped file (Windows CreateFileMapping / POSIX mmap).
class MappedFile {
public:
  MappedFile() = default;
  ~MappedFile();

  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;

  bool open(const std::string& path, std::string& error) noexcept;
  void close() noexcept;

  bool is_open() const noexcept { return data_ != nullptr; }
  const uint8_t* data() const noexcept { return data_; }
  uint64_t size() const noexcept { return size_; }

private:
  const uint8_t* data_ = nullptr;
  uint64_t size_ = 0;
#ifdef _WIN32
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

struct TensorView {
  const uint8_t* data = nullptr;
  uint64_t n_bytes = 0;
  uint32_t ggml_type = 0;
  uint32_t shard_index = 0;
  std::vector<uint64_t> dims; // GGUF order: dims[0] = inner (K), dims[1] = rows (N), dims[2] = experts

  uint64_t ne0() const noexcept { return dims.size() > 0 ? dims[0] : 1; }
  uint64_t ne1() const noexcept { return dims.size() > 1 ? dims[1] : 1; }
  uint64_t ne2() const noexcept { return dims.size() > 2 ? dims[2] : 1; }
  uint64_t element_count() const noexcept {
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    return n;
  }
};

struct Agnes31Metadata {
  std::string architecture;
  uint32_t block_count = 0;
  uint32_t nextn_predict_layers = 0;
  uint32_t embedding_length = 0;
  uint32_t head_count = 0;
  uint32_t head_count_kv = 0;
  uint32_t key_length = 0;
  float rms_eps = 1e-6f;
  float rope_freq_base = 10000000.0f;

  // PLE N-gram metadata
  int32_t ple_eos_token_id = 248044;
  uint64_t ple_multipliers[3] = {0, 0, 0};
  uint64_t ple_offsets[16] = {0};
  uint64_t ple_primes[16] = {0};
  bool has_ple_meta = false;

  // Tokenizer metadata
  uint32_t eos_token_id = 248046;
  uint32_t bos_token_id = 248043;
  uint32_t pad_token_id = 248044;
  std::string chat_template;
  std::vector<std::string> tokens;
  std::vector<std::string> merges;
  std::vector<int32_t> token_types;
};

class Agnes31Model {
public:
  Agnes31Model() = default;

  // Opens shard 1 (trunk + metadata + tokenizer) and shard 2 (PLE Q4_0 table) via zero-copy mmap.
  // If shard2_path is empty, attempts to auto-resolve sibling "-00002-of-00002.gguf".
  bool open(const std::string& shard1_path,
            const std::string& shard2_path,
            std::string& error);

  void close() noexcept;

  bool is_open() const noexcept { return shard1_.is_open(); }
  bool has_ple_table() const noexcept { return ple_table_.data != nullptr; }

  const Agnes31Metadata& meta() const noexcept { return meta_; }
  const TensorView* find_tensor(const std::string& name) const noexcept;
  const TensorView* ple_table() const noexcept { return ple_table_.data ? &ple_table_ : nullptr; }

  uint64_t shard1_size() const noexcept { return shard1_.size(); }
  uint64_t shard2_size() const noexcept { return shard2_.size(); }
  size_t tensor_count() const noexcept { return tensors_.size(); }

private:
  MappedFile shard1_;
  MappedFile shard2_;
  Agnes31Metadata meta_;
  std::unordered_map<std::string, TensorView> tensors_;
  TensorView ple_table_{};
};

// Computes exact byte size for a GGUF tensor given its type and dimensions (0 if unknown type).
uint64_t gguf_tensor_bytes(uint32_t ggml_type, const std::vector<uint64_t>& dims) noexcept;

} // namespace felsic::omni
