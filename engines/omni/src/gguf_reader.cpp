// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/gguf_reader.hpp"

#include <cstring>
#include <fstream>

namespace felsic::omni {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747u; // "GGUF" little-endian

enum GgufValueType : uint32_t {
  GGUF_TYPE_UINT8 = 0,
  GGUF_TYPE_INT8 = 1,
  GGUF_TYPE_UINT16 = 2,
  GGUF_TYPE_INT16 = 3,
  GGUF_TYPE_UINT32 = 4,
  GGUF_TYPE_INT32 = 5,
  GGUF_TYPE_FLOAT32 = 6,
  GGUF_TYPE_BOOL = 7,
  GGUF_TYPE_STRING = 8,
  GGUF_TYPE_ARRAY = 9,
  GGUF_TYPE_UINT64 = 10,
  GGUF_TYPE_INT64 = 11,
  GGUF_TYPE_FLOAT64 = 12,
};

template <typename T>
bool read_pod(std::ifstream& f, T& out) {
  return static_cast<bool>(f.read(reinterpret_cast<char*>(&out), sizeof(T)));
}

bool read_string(std::ifstream& f, std::string& out) {
  uint64_t len = 0;
  if (!read_pod(f, len) || len > (64ULL * 1024ULL * 1024ULL)) {
    return false;
  }
  out.resize(static_cast<size_t>(len));
  if (len == 0) return true;
  return static_cast<bool>(f.read(out.data(), static_cast<std::streamsize>(len)));
}

bool skip_bytes(std::ifstream& f, uint64_t n) {
  return static_cast<bool>(f.seekg(static_cast<std::streamoff>(n), std::ios::cur));
}

bool skip_scalar(std::ifstream& f, uint32_t type) {
  switch (type) {
    case GGUF_TYPE_UINT8:
    case GGUF_TYPE_INT8:
    case GGUF_TYPE_BOOL:
      return skip_bytes(f, 1);
    case GGUF_TYPE_UINT16:
    case GGUF_TYPE_INT16:
      return skip_bytes(f, 2);
    case GGUF_TYPE_UINT32:
    case GGUF_TYPE_INT32:
    case GGUF_TYPE_FLOAT32:
      return skip_bytes(f, 4);
    case GGUF_TYPE_UINT64:
    case GGUF_TYPE_INT64:
    case GGUF_TYPE_FLOAT64:
      return skip_bytes(f, 8);
    case GGUF_TYPE_STRING: {
      uint64_t len = 0;
      if (!read_pod(f, len) || len > (256ULL * 1024ULL * 1024ULL)) return false;
      return skip_bytes(f, len);
    }
    default:
      return false;
  }
}

bool skip_value(std::ifstream& f, uint32_t type, int depth = 0) {
  if (depth > 8) return false;
  if (type != GGUF_TYPE_ARRAY) {
    return skip_scalar(f, type);
  }
  uint32_t elem_type = 0;
  uint64_t count = 0;
  if (!read_pod(f, elem_type) || !read_pod(f, count)) return false;
  if (count > 50000000ULL) return false;

  if (elem_type != GGUF_TYPE_STRING && elem_type != GGUF_TYPE_ARRAY) {
    uint64_t elem_sz = 0;
    switch (elem_type) {
      case GGUF_TYPE_UINT8:
      case GGUF_TYPE_INT8:
      case GGUF_TYPE_BOOL: elem_sz = 1; break;
      case GGUF_TYPE_UINT16:
      case GGUF_TYPE_INT16: elem_sz = 2; break;
      case GGUF_TYPE_UINT32:
      case GGUF_TYPE_INT32:
      case GGUF_TYPE_FLOAT32: elem_sz = 4; break;
      case GGUF_TYPE_UINT64:
      case GGUF_TYPE_INT64:
      case GGUF_TYPE_FLOAT64: elem_sz = 8; break;
      default: return false;
    }
    return skip_bytes(f, count * elem_sz);
  }

  for (uint64_t i = 0; i < count; ++i) {
    if (!skip_value(f, elem_type, depth + 1)) return false;
  }
  return true;
}

} // namespace

GgufSummary inspect_gguf_header(const std::string& path, bool load_tensors) {
  GgufSummary out;
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) {
    out.error = "file_open_failed";
    return out;
  }

  uint32_t magic = 0;
  if (!read_pod(f, magic) || magic != kGgufMagic) {
    out.error = "invalid_gguf_magic";
    return out;
  }
  if (!read_pod(f, out.version) || (out.version != 2 && out.version != 3)) {
    out.error = "unsupported_gguf_version";
    return out;
  }
  if (!read_pod(f, out.tensor_count) || !read_pod(f, out.metadata_kv_count)) {
    out.error = "truncated_gguf_header";
    return out;
  }

  for (uint64_t i = 0; i < out.metadata_kv_count; ++i) {
    std::string key;
    uint32_t val_type = 0;
    if (!read_string(f, key) || !read_pod(f, val_type)) {
      out.error = "corrupt_metadata_entry";
      return out;
    }
    if (key == "general.architecture" && val_type == GGUF_TYPE_STRING) {
      if (!read_string(f, out.architecture)) {
        out.error = "corrupt_architecture_string";
        return out;
      }
    } else {
      if (!skip_value(f, val_type)) {
        out.error = "corrupt_metadata_value";
        return out;
      }
    }
  }

  if (load_tensors) {
    out.tensors.reserve(static_cast<size_t>(out.tensor_count));
    for (uint64_t i = 0; i < out.tensor_count; ++i) {
      GgufTensorInfo info;
      uint32_t n_dims = 0;
      if (!read_string(f, info.name) || !read_pod(f, n_dims) || n_dims > 8) {
        out.error = "corrupt_tensor_info";
        return out;
      }
      info.dims.resize(n_dims);
      for (uint32_t d = 0; d < n_dims; ++d) {
        if (!read_pod(f, info.dims[d])) {
          out.error = "corrupt_tensor_dims";
          return out;
        }
      }
      if (!read_pod(f, info.ggml_type) || !read_pod(f, info.offset)) {
        out.error = "corrupt_tensor_tail";
        return out;
      }
      out.tensors.push_back(std::move(info));
    }
  }

  out.ok = true;
  return out;
}

} // namespace felsic::omni
