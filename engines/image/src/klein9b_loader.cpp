// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/klein9b_loader.hpp"

#include "felsic/image/klein9b_config.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>

namespace felsic::image {

namespace {

template <typename T>
bool read_le(std::ifstream& f, T& out) {
  f.read(reinterpret_cast<char*>(&out), sizeof(T));
  return f.gcount() == static_cast<std::streamsize>(sizeof(T));
}

bool read_gguf_str(std::ifstream& f, std::string& out) {
  uint64_t len = 0;
  if (!read_le(f, len) || len > 4096) return false;
  out.resize(static_cast<size_t>(len));
  f.read(out.data(), static_cast<std::streamsize>(len));
  return static_cast<uint64_t>(f.gcount()) == len;
}

uint64_t align_up(uint64_t v, uint64_t align) noexcept {
  return ((v + align - 1u) / align) * align;
}

} // namespace

Klein9BGgufReport audit_klein9b_gguf(const std::string& gguf_path) {
  Klein9BGgufReport r;
  r.double_blocks.resize(Klein9BConfig::kDoubleBlocks);
  r.single_blocks.resize(Klein9BConfig::kSingleBlocks);
  for (uint32_t i = 0; i < Klein9BConfig::kDoubleBlocks; ++i) r.double_blocks[i].block_index = i;
  for (uint32_t i = 0; i < Klein9BConfig::kSingleBlocks; ++i) r.single_blocks[i].block_index = i;

  std::ifstream f(gguf_path, std::ios::binary);
  if (!f.is_open()) {
    r.error = "cannot_open_gguf";
    return r;
  }

  char magic[4]{};
  f.read(magic, 4);
  if (f.gcount() != 4 || std::string(magic, 4) != "GGUF") {
    r.error = "invalid_gguf_magic";
    return r;
  }

  uint32_t version = 0;
  uint64_t tensor_count = 0;
  uint64_t kv_count = 0;
  if (!read_le(f, version) || !read_le(f, tensor_count) || !read_le(f, kv_count)) {
    r.error = "truncated_gguf_header";
    return r;
  }
  if (version < 2 || version > 3) {
    r.error = "unsupported_gguf_version";
    return r;
  }
  if (kv_count != 0) {
    r.error = "unexpected_nonzero_kv_count";
    return r;
  }

  r.total_tensors = tensor_count;
  for (uint64_t i = 0; i < tensor_count; ++i) {
    std::string name;
    if (!read_gguf_str(f, name)) {
      r.error = "truncated_tensor_name";
      return r;
    }
    uint32_t n_dims = 0;
    if (!read_le(f, n_dims) || n_dims > 8) {
      r.error = "invalid_tensor_dims";
      return r;
    }
    Klein9BTensorEntry entry;
    entry.name = name;
    entry.dims.reserve(n_dims);
    for (uint32_t d = 0; d < n_dims; ++d) {
      uint64_t dim = 0;
      if (!read_le(f, dim)) {
        r.error = "truncated_tensor_dim";
        return r;
      }
      entry.dims.push_back(dim);
    }
    if (!read_le(f, entry.ggml_type) || !read_le(f, entry.rel_offset)) {
      r.error = "truncated_tensor_meta";
      return r;
    }
    r.tensors[name] = std::move(entry);

    if (name.rfind("double_blocks.", 0) == 0) {
      const size_t dot = name.find('.', 14);
      if (dot != std::string::npos && dot > 14) {
        const uint32_t idx = static_cast<uint32_t>(std::stoul(name.substr(14, dot - 14)));
        if (idx < Klein9BConfig::kDoubleBlocks) {
          auto& b = r.double_blocks[idx];
          const std::string tail = name.substr(dot + 1);
          if (tail == "img_attn.qkv.weight") b.has_img_qkv = true;
          else if (tail == "img_attn.proj.weight") b.has_img_proj = true;
          else if (tail == "img_mlp.0.weight") b.has_img_mlp0 = true;
          else if (tail == "img_mlp.2.weight") b.has_img_mlp2 = true;
          else if (tail == "img_attn.norm.query_norm.scale") b.has_img_qnorm = true;
          else if (tail == "img_attn.norm.key_norm.scale") b.has_img_knorm = true;
          else if (tail == "txt_attn.qkv.weight") b.has_txt_qkv = true;
          else if (tail == "txt_attn.proj.weight") b.has_txt_proj = true;
          else if (tail == "txt_mlp.0.weight") b.has_txt_mlp0 = true;
          else if (tail == "txt_mlp.2.weight") b.has_txt_mlp2 = true;
          else if (tail == "txt_attn.norm.query_norm.scale") b.has_txt_qnorm = true;
          else if (tail == "txt_attn.norm.key_norm.scale") b.has_txt_knorm = true;
        }
      }
    } else if (name.rfind("single_blocks.", 0) == 0) {
      const size_t dot = name.find('.', 14);
      if (dot != std::string::npos && dot > 14) {
        const uint32_t idx = static_cast<uint32_t>(std::stoul(name.substr(14, dot - 14)));
        if (idx < Klein9BConfig::kSingleBlocks) {
          auto& b = r.single_blocks[idx];
          const std::string tail = name.substr(dot + 1);
          if (tail == "linear1.weight") b.has_linear1 = true;
          else if (tail == "linear2.weight") b.has_linear2 = true;
          else if (tail == "norm.query_norm.scale") b.has_qnorm = true;
          else if (tail == "norm.key_norm.scale") b.has_knorm = true;
        }
      }
    }
  }

  const auto pos = f.tellg();
  if (pos < 0) {
    r.error = "tellg_failed";
    return r;
  }
  r.data_offset = align_up(static_cast<uint64_t>(pos), 32ULL);
  for (auto& [_, t] : r.tensors) {
    t.abs_offset = r.data_offset + t.rel_offset;
  }

  for (const auto& b : r.double_blocks) {
    if (b.is_double_complete()) ++r.complete_double_blocks;
  }
  for (const auto& b : r.single_blocks) {
    if (b.is_single_complete()) ++r.complete_single_blocks;
  }
  r.ok = true;
  return r;
}

bool read_gguf_tensor_bytes(const std::string& gguf_path,
                            const Klein9BTensorEntry& entry,
                            uint64_t expected_bytes,
                            std::vector<uint8_t>& out_bytes) {
  out_bytes.clear();
  if (expected_bytes == 0) return false;
  std::ifstream f(gguf_path, std::ios::binary);
  if (!f.is_open()) return false;
  f.seekg(static_cast<std::streamoff>(entry.abs_offset), std::ios::beg);
  out_bytes.resize(static_cast<size_t>(expected_bytes));
  f.read(reinterpret_cast<char*>(out_bytes.data()), static_cast<std::streamsize>(expected_bytes));
  return static_cast<uint64_t>(f.gcount()) == expected_bytes;
}

bool read_gguf_bf16_as_f32(const std::string& gguf_path,
                           const Klein9BTensorEntry& entry,
                           std::vector<float>& out_f32) {
  out_f32.clear();
  if (entry.ggml_type != 30u || entry.dims.empty()) return false;
  uint64_t count = 1;
  for (uint64_t d : entry.dims) {
    if (d == 0) return false;
    count *= d;
  }
  std::vector<uint8_t> raw;
  if (!read_gguf_tensor_bytes(gguf_path, entry, count * 2ULL, raw)) return false;
  out_f32.resize(static_cast<size_t>(count));
  for (size_t i = 0; i < static_cast<size_t>(count); ++i) {
    uint16_t bf16 = static_cast<uint16_t>(raw[i * 2u]) |
                    (static_cast<uint16_t>(raw[i * 2u + 1u]) << 8);
    uint32_t bits = static_cast<uint32_t>(bf16) << 16;
    std::memcpy(&out_f32[i], &bits, sizeof(float));
  }
  return true;
}

} // namespace felsic::image
