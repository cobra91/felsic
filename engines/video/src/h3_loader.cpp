// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/video/h3_config.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>

namespace felsic::video {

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

uint64_t scalar_size(uint32_t t) noexcept {
  switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
  }
}

bool skip_gguf_val(std::ifstream& f, uint32_t vt) {
  if (vt == 8) {
    std::string tmp;
    return read_gguf_str(f, tmp);
  }
  if (vt == 9) {
    uint32_t et = 0;
    uint64_t el = 0;
    if (!read_le(f, et) || !read_le(f, el)) return false;
    if (et == 8) {
      if (el > 16ULL * 1024ULL * 1024ULL) return false;
      for (uint64_t i = 0; i < el; ++i) {
        std::string tmp;
        if (!read_gguf_str(f, tmp)) return false;
      }
      return true;
    }
    const uint64_t sz = scalar_size(et);
    if (sz == 0 || el > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()) / sz) return false;
    f.seekg(static_cast<std::streamoff>(el * sz), std::ios::cur);
    return f.good();
  }
  const uint64_t sz = scalar_size(vt);
  if (sz == 0) return false;
  f.seekg(static_cast<std::streamoff>(sz), std::ios::cur);
  return f.good();
}

} // namespace

H3GgufAudit audit_h3_gguf(const std::string& path) {
  H3GgufAudit out;
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) {
    out.error = "cannot_open_h3_gguf";
    return out;
  }
  char magic[4]{};
  f.read(magic, 4);
  if (f.gcount() != 4 || std::string(magic, 4) != "GGUF") {
    out.error = "invalid_gguf_magic";
    return out;
  }
  if (!read_le(f, out.version) || !read_le(f, out.tensor_count) || !read_le(f, out.kv_count)) {
    out.error = "truncated_gguf_header";
    return out;
  }
  if (out.version < 2 || out.version > 3) {
    out.error = "unsupported_gguf_version";
    return out;
  }
  for (uint64_t i = 0; i < out.kv_count; ++i) {
    std::string key;
    uint32_t vt = 0;
    if (!read_gguf_str(f, key) || !read_le(f, vt)) {
      out.error = "truncated_kv_header";
      return out;
    }
    if (key == "general.architecture" && vt == 8) {
      if (!read_gguf_str(f, out.architecture)) {
        out.error = "truncated_kv_arch";
        return out;
      }
    } else if (!skip_gguf_val(f, vt)) {
      out.error = "unsupported_kv_type";
      return out;
    }
  }

  for (uint64_t i = 0; i < out.tensor_count; ++i) {
    std::string name;
    uint32_t n_dims = 0;
    if (!read_gguf_str(f, name) || !read_le(f, n_dims) || n_dims > 8) {
      out.error = "truncated_tensor_entry";
      return out;
    }
    f.seekg(static_cast<std::streamoff>(static_cast<uint64_t>(n_dims) * 8ULL + 12ULL), std::ios::cur);
    if (!f.good()) {
      out.error = "truncated_tensor_meta";
      return out;
    }
    if (name == "video_patch_proj.weight") out.has_video_patch_proj = true;
    else if (name == "audio_patch_proj.weight") out.has_audio_patch_proj = true;
    else if (name == "adaln_t_table") out.has_adaln_t_table = true;
    else if (name.rfind("token_refiner.", 0) == 0) out.has_token_refiner = true;

    if (name.rfind("blocks.", 0) == 0) {
      const size_t dot = name.find('.', 7);
      if (dot != std::string::npos && dot > 7) {
        const std::string idx_s = name.substr(7, dot - 7);
        bool all_digit = !idx_s.empty() && std::all_of(idx_s.begin(), idx_s.end(), [](unsigned char c) { return c >= '0' && c <= '9'; });
        if (all_digit) {
          uint64_t idx = 0;
          const auto res = std::from_chars(idx_s.data(), idx_s.data() + idx_s.size(), idx);
          if (res.ec == std::errc() && idx < std::numeric_limits<uint64_t>::max()) {
            if (idx + 1 > out.block_count) out.block_count = idx + 1;
          }
        }
      }
    }
  }

  if (!out.has_video_patch_proj || !out.has_adaln_t_table || out.block_count == 0) {
    out.error = "incomplete_h3_model";
    return out;
  }
  out.ok = true;
  return out;
}

} // namespace felsic::video
