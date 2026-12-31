// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>

namespace felsic::json {

inline std::string escape(const std::string& input) {
  std::string out;
  out.reserve(input.size() + 8);
  for (unsigned char c : input) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          static constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(kHex[(c >> 4) & 0xF]);
          out.push_back(kHex[c & 0xF]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

inline size_t find_key_value_start(const std::string& body, const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  size_t pos = body.find(needle);
  while (pos != std::string::npos) {
    size_t after = pos + needle.size();
    while (after < body.size() && (body[after] == ' ' || body[after] == '\t' || body[after] == '\r' || body[after] == '\n')) {
      ++after;
    }
    if (after < body.size() && body[after] == ':') {
      ++after;
      while (after < body.size() && (body[after] == ' ' || body[after] == '\t' || body[after] == '\r' || body[after] == '\n')) {
        ++after;
      }
      return after;
    }
    pos = body.find(needle, after);
  }
  return std::string::npos;
}

inline std::string get_string(const std::string& body, const std::string& key, const std::string& fallback = "") {
  const size_t start = find_key_value_start(body, key);
  if (start == std::string::npos || start >= body.size() || body[start] != '"') {
    return fallback;
  }
  std::string out;
  for (size_t i = start + 1; i < body.size(); ++i) {
    char c = body[i];
    if (c == '\\' && i + 1 < body.size()) {
      char next = body[++i];
      switch (next) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        default: out.push_back(next); break;
      }
    } else if (c == '"') {
      return out;
    } else {
      out.push_back(c);
    }
  }
  return fallback;
}

inline int64_t get_int(const std::string& body, const std::string& key, int64_t fallback = 0) {
  const size_t start = find_key_value_start(body, key);
  if (start == std::string::npos || start >= body.size()) {
    return fallback;
  }
  const char* p = body.c_str() + start;
  char* end = nullptr;
  const long long val = std::strtoll(p, &end, 10);
  if (end == p) {
    return fallback;
  }
  return static_cast<int64_t>(val);
}

inline double get_double(const std::string& body, const std::string& key, double fallback = 0.0) {
  const size_t start = find_key_value_start(body, key);
  if (start == std::string::npos || start >= body.size()) {
    return fallback;
  }
  const char* p = body.c_str() + start;
  char* end = nullptr;
  const double val = std::strtod(p, &end);
  if (end == p) {
    return fallback;
  }
  return val;
}

} // namespace felsic::json
