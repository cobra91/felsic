// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/safetensors_reader.hpp"

#include <cctype>
#include <cstdint>
#include <fstream>
#include <string>
#include <string_view>

namespace felsic::image {

namespace {

uint64_t read_le64(const uint8_t b[8]) noexcept {
  uint64_t v = 0;
  for (int i = 7; i >= 0; --i) {
    v = (v << 8) | b[i];
  }
  return v;
}

void skip_ws(std::string_view s, size_t& i) noexcept {
  while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) {
    ++i;
  }
}

bool parse_json_string(std::string_view s, size_t& i, std::string& out) {
  skip_ws(s, i);
  if (i >= s.size() || s[i] != '"') return false;
  ++i;
  out.clear();
  while (i < s.size()) {
    const char c = s[i++];
    if (c == '"') return true;
    if (c == '\\' && i < s.size()) {
      out.push_back(s[i++]);
    } else {
      out.push_back(c);
    }
  }
  return false;
}

bool parse_u64(std::string_view s, size_t& i, uint64_t& out) {
  skip_ws(s, i);
  if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
  uint64_t v = 0;
  while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
    v = v * 10u + static_cast<uint64_t>(s[i] - '0');
    ++i;
  }
  out = v;
  return true;
}

bool skip_json_value(std::string_view s, size_t& i) {
  skip_ws(s, i);
  if (i >= s.size()) return false;
  if (s[i] == '"') {
    std::string tmp;
    return parse_json_string(s, i, tmp);
  }
  if (s[i] == '{' || s[i] == '[') {
    const char open = s[i];
    const char close = (open == '{') ? '}' : ']';
    int depth = 1;
    ++i;
    while (i < s.size() && depth > 0) {
      if (s[i] == '"') {
        std::string tmp;
        if (!parse_json_string(s, i, tmp)) return false;
      } else {
        if (s[i] == open) ++depth;
        else if (s[i] == close) --depth;
        ++i;
      }
    }
    return depth == 0;
  }
  while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
  return true;
}

} // namespace

SafeTensorsSummary inspect_safetensors_header(const std::string& path) {
  SafeTensorsSummary res;
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) {
    res.error = "cannot_open_file";
    return res;
  }

  uint8_t len_buf[8]{};
  f.read(reinterpret_cast<char*>(len_buf), 8);
  if (f.gcount() != 8) {
    res.error = "file_too_short";
    return res;
  }

  const uint64_t header_len = read_le64(len_buf);
  constexpr uint64_t kMaxHeaderBytes = 64ULL * 1024ULL * 1024ULL;
  if (header_len == 0 || header_len > kMaxHeaderBytes) {
    res.error = "invalid_header_length";
    return res;
  }

  std::string hdr(static_cast<size_t>(header_len), '\0');
  f.read(hdr.data(), static_cast<std::streamsize>(header_len));
  if (static_cast<uint64_t>(f.gcount()) != header_len) {
    res.error = "truncated_header";
    return res;
  }

  res.header_bytes = header_len;
  res.data_offset = 8ULL + header_len;

  size_t i = 0;
  std::string_view sv(hdr);
  skip_ws(sv, i);
  if (i >= sv.size() || sv[i] != '{') {
    res.error = "invalid_json_root";
    return res;
  }
  ++i;

  for (;;) {
    skip_ws(sv, i);
    if (i >= sv.size()) break;
    if (sv[i] == '}') {
      ++i;
      break;
    }
    if (sv[i] == ',') {
      ++i;
      continue;
    }

    std::string key;
    if (!parse_json_string(sv, i, key)) {
      res.error = "invalid_tensor_key";
      return res;
    }
    skip_ws(sv, i);
    if (i >= sv.size() || sv[i] != ':') {
      res.error = "expected_colon";
      return res;
    }
    ++i;
    skip_ws(sv, i);

    if (key == "__metadata__" || i >= sv.size() || sv[i] != '{') {
      if (!skip_json_value(sv, i)) {
        res.error = "invalid_metadata_value";
        return res;
      }
      continue;
    }

    SafeTensorInfo info;
    info.name = std::move(key);
    ++i; // '{'
    for (;;) {
      skip_ws(sv, i);
      if (i >= sv.size()) break;
      if (sv[i] == '}') {
        ++i;
        break;
      }
      if (sv[i] == ',') {
        ++i;
        continue;
      }
      std::string field;
      if (!parse_json_string(sv, i, field)) {
        res.error = "invalid_field_key";
        return res;
      }
      skip_ws(sv, i);
      if (i >= sv.size() || sv[i] != ':') {
        res.error = "expected_field_colon";
        return res;
      }
      ++i;
      if (field == "dtype") {
        if (!parse_json_string(sv, i, info.dtype)) {
          res.error = "invalid_dtype";
          return res;
        }
      } else if (field == "shape") {
        skip_ws(sv, i);
        if (i >= sv.size() || sv[i] != '[') {
          res.error = "invalid_shape";
          return res;
        }
        ++i;
        for (;;) {
          skip_ws(sv, i);
          if (i >= sv.size()) break;
          if (sv[i] == ']') {
            ++i;
            break;
          }
          if (sv[i] == ',') {
            ++i;
            continue;
          }
          uint64_t dim = 0;
          if (!parse_u64(sv, i, dim)) {
            res.error = "invalid_shape_dim";
            return res;
          }
          info.shape.push_back(dim);
        }
      } else if (field == "data_offsets") {
        skip_ws(sv, i);
        if (i >= sv.size() || sv[i] != '[') {
          res.error = "invalid_offsets";
          return res;
        }
        ++i;
        if (!parse_u64(sv, i, info.data_begin)) {
          res.error = "invalid_offset_begin";
          return res;
        }
        skip_ws(sv, i);
        if (i >= sv.size() || sv[i] != ',') {
          res.error = "expected_offset_comma";
          return res;
        }
        ++i;
        if (!parse_u64(sv, i, info.data_end)) {
          res.error = "invalid_offset_end";
          return res;
        }
        skip_ws(sv, i);
        if (i >= sv.size() || sv[i] != ']') {
          res.error = "expected_offset_close";
          return res;
        }
        ++i;
      } else {
        if (!skip_json_value(sv, i)) {
          res.error = "invalid_field_value";
          return res;
        }
      }
    }
    res.tensors.push_back(std::move(info));
  }

  res.ok = true;
  return res;
}

} // namespace felsic::image
