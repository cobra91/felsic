// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/tinyasr_stt.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <type_traits>
#include <utility>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#else
  #include <dlfcn.h>
#endif

namespace felsic::omni {

namespace {

// Opaque C ABI structs from upstream TinyASR (include/tinyasr.h & include/tinylid.h, API v11, Apache-2.0)
struct tinyasr_models;
struct tinyasr_session;
struct tinyasr_file;
struct TinylidModel;

using fn_tinyasr_version_t = uint32_t (*)();
using fn_tinyasr_load_file_t = tinyasr_models* (*)(const char*, const char*, char*, size_t);
using fn_tinyasr_set_para_file_t = int (*)(tinyasr_models*, const char*, char*, size_t);
using fn_tinyasr_free_t = void (*)(tinyasr_models*);
using fn_tinyasr_chunk_ms_t = uint32_t (*)(const tinyasr_models*);
using fn_tinyasr_lang_count_t = uint32_t (*)(const tinyasr_models*);
using fn_tinyasr_lang_t = const char* (*)(const tinyasr_models*, uint32_t);
using fn_tinyasr_set_threads_t = void (*)(tinyasr_models*, uint32_t);

using fn_tinyasr_session_new_t = tinyasr_session* (*)(const tinyasr_models*, const char*, double (*)(), uint32_t, int, char*, size_t);
using fn_tinyasr_session_push_t = const char* (*)(tinyasr_session*, const float*, size_t);
using fn_tinyasr_session_finish_t = const char* (*)(tinyasr_session*);
using fn_tinyasr_session_lang_t = const char* (*)(const tinyasr_session*);
using fn_tinyasr_session_free_t = void (*)(tinyasr_session*);

using fn_tinyasr_file_new_t = tinyasr_file* (*)(const tinyasr_models*, const char*, uint32_t, char*, size_t);
using fn_tinyasr_file_push_t = void (*)(tinyasr_file*, const float*, size_t);
using fn_tinyasr_file_finish_t = void (*)(tinyasr_file*);
using fn_tinyasr_file_next_t = const char* (*)(tinyasr_file*);
using fn_tinyasr_file_free_t = void (*)(tinyasr_file*);

using fn_tinylid_load_t = TinylidModel* (*)(const uint8_t*, size_t);
using fn_tinylid_free_t = void (*)(TinylidModel*);
using fn_tinylid_set_threads_t = void (*)(TinylidModel*, uint32_t);
using fn_tinylid_set_vad_t = int32_t (*)(TinylidModel*, const uint8_t*, size_t);
using fn_tinylid_detect_t = int32_t (*)(const TinylidModel*, const float*, size_t, const char*, char*, size_t, float*);

struct TinyAsrApi {
#ifdef _WIN32
  HMODULE handle = nullptr;
#else
  void* handle = nullptr;
#endif
  fn_tinyasr_version_t version = nullptr;
  fn_tinyasr_load_file_t load_file = nullptr;
  fn_tinyasr_set_para_file_t set_para_file = nullptr;
  fn_tinyasr_free_t free_models = nullptr;
  fn_tinyasr_chunk_ms_t chunk_ms = nullptr;
  fn_tinyasr_lang_count_t lang_count = nullptr;
  fn_tinyasr_lang_t lang = nullptr;
  fn_tinyasr_set_threads_t set_threads = nullptr;

  fn_tinyasr_session_new_t session_new = nullptr;
  fn_tinyasr_session_push_t session_push = nullptr;
  fn_tinyasr_session_finish_t session_finish = nullptr;
  fn_tinyasr_session_lang_t session_lang = nullptr;
  fn_tinyasr_session_free_t session_free = nullptr;

  fn_tinyasr_file_new_t file_new = nullptr;
  fn_tinyasr_file_push_t file_push = nullptr;
  fn_tinyasr_file_finish_t file_finish = nullptr;
  fn_tinyasr_file_next_t file_next = nullptr;
  fn_tinyasr_file_free_t file_free = nullptr;

  fn_tinylid_load_t lid_load = nullptr;
  fn_tinylid_free_t lid_free = nullptr;
  fn_tinylid_set_threads_t lid_set_threads = nullptr;
  fn_tinylid_set_vad_t lid_set_vad = nullptr;
  fn_tinylid_detect_t lid_detect = nullptr;

  void* sym(const char* name) const noexcept {
    if (!handle) return nullptr;
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(handle, name));
#else
    return dlsym(handle, name);
#endif
  }

  void close() noexcept {
    if (handle) {
#ifdef _WIN32
      FreeLibrary(handle);
#else
      dlclose(handle);
#endif
      handle = nullptr;
    }
  }

  bool open(const std::string& path, std::string& error) {
    close();
#ifdef _WIN32
    handle = LoadLibraryA(path.c_str());
    if (!handle) {
      error = "tinyasr_load_library_failed:" + path;
      return false;
    }
#else
    handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
      const char* dlerr = dlerror();
      error = std::string("tinyasr_dlopen_failed:") + path + (dlerr ? (std::string(":") + dlerr) : "");
      return false;
    }
#endif
    auto bind = [&](auto& fn, const char* name, bool required) -> bool {
      void* p = sym(name);
      if (!p && required) {
        error = std::string("tinyasr_missing_symbol:") + name;
        return false;
      }
      fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
      return true;
    };

    const bool ok =
        bind(version, "tinyasr_version", true) &&
        bind(load_file, "tinyasr_load_file", true) &&
        bind(set_para_file, "tinyasr_set_para_file", false) &&
        bind(free_models, "tinyasr_free", true) &&
        bind(chunk_ms, "tinyasr_chunk_ms", true) &&
        bind(lang_count, "tinyasr_lang_count", true) &&
        bind(lang, "tinyasr_lang", true) &&
        bind(set_threads, "tinyasr_set_threads", false) &&
        bind(session_new, "tinyasr_session_new", true) &&
        bind(session_push, "tinyasr_session_push", true) &&
        bind(session_finish, "tinyasr_session_finish", true) &&
        bind(session_lang, "tinyasr_session_lang", false) &&
        bind(session_free, "tinyasr_session_free", true) &&
        bind(file_new, "tinyasr_file_new", true) &&
        bind(file_push, "tinyasr_file_push", true) &&
        bind(file_finish, "tinyasr_file_finish", true) &&
        bind(file_next, "tinyasr_file_next", true) &&
        bind(file_free, "tinyasr_file_free", true) &&
        bind(lid_load, "tinylid_load", false) &&
        bind(lid_free, "tinylid_free", false) &&
        bind(lid_set_threads, "tinylid_set_threads", false) &&
        bind(lid_set_vad, "tinylid_set_vad", false) &&
        bind(lid_detect, "tinylid_detect", false);

    if (!ok) {
      close();
      return false;
    }
    return true;
  }
};

std::string to_lower_ascii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

std::string trim_ascii(std::string s) {
  size_t a = 0;
  while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
  size_t b = s.size();
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
  return s.substr(a, b - a);
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, size_t max_bytes = 64u * 1024u * 1024u) {
  std::ifstream is(path, std::ios::binary | std::ios::ate);
  if (!is.is_open()) return false;
  const std::streamoff sz = is.tellg();
  if (sz <= 0 || static_cast<size_t>(sz) > max_bytes) return false;
  is.seekg(0, std::ios::beg);
  out.resize(static_cast<size_t>(sz));
  return static_cast<bool>(is.read(reinterpret_cast<char*>(out.data()), sz));
}

uint16_t read_le16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_le32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

// Minimal JSON string unescaper for TinyASR's compact UTF-8 JSON output.
bool parse_json_string_at(const std::string& s, size_t quote_pos, std::string& out, size_t& next_pos) {
  if (quote_pos >= s.size() || s[quote_pos] != '"') return false;
  out.clear();
  size_t i = quote_pos + 1;
  while (i < s.size()) {
    const char c = s[i++];
    if (c == '"') {
      next_pos = i;
      return true;
    }
    if (c == '\\') {
      if (i >= s.size()) return false;
      const char e = s[i++];
      switch (e) {
        case '"':  out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/':  out.push_back('/'); break;
        case 'b':  out.push_back('\b'); break;
        case 'f':  out.push_back('\f'); break;
        case 'n':  out.push_back('\n'); break;
        case 'r':  out.push_back('\r'); break;
        case 't':  out.push_back('\t'); break;
        case 'u': {
          if (i + 4 > s.size()) return false;
          uint32_t cp = 0;
          for (int k = 0; k < 4; ++k) {
            const unsigned char h = static_cast<unsigned char>(s[i++]);
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
            else return false;
          }
          if (cp >= 0xD800u && cp <= 0xDBFFu && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
            uint32_t lo = 0;
            bool ok_lo = true;
            for (int k = 0; k < 4; ++k) {
              const unsigned char h = static_cast<unsigned char>(s[i + 2 + k]);
              lo <<= 4;
              if (h >= '0' && h <= '9') lo |= static_cast<uint32_t>(h - '0');
              else if (h >= 'a' && h <= 'f') lo |= static_cast<uint32_t>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') lo |= static_cast<uint32_t>(h - 'A' + 10);
              else ok_lo = false;
            }
            if (ok_lo && lo >= 0xDC00u && lo <= 0xDFFFu) {
              i += 6;
              cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
            }
          }
          if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
          } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
          }
          break;
        }
        default: out.push_back(e); break;
      }
    } else {
      out.push_back(c);
    }
  }
  return false;
}

size_t skip_ws(const std::string& s, size_t pos) noexcept {
  while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
  return pos;
}

size_t find_matching_delim(const std::string& s, size_t open_pos, char open_ch, char close_ch) noexcept {
  if (open_pos >= s.size() || s[open_pos] != open_ch) return std::string::npos;
  int depth = 0;
  bool in_str = false;
  bool esc = false;
  for (size_t i = open_pos; i < s.size(); ++i) {
    const char c = s[i];
    if (in_str) {
      if (esc) esc = false;
      else if (c == '\\') esc = true;
      else if (c == '"') in_str = false;
      continue;
    }
    if (c == '"') in_str = true;
    else if (c == open_ch) ++depth;
    else if (c == close_ch) {
      --depth;
      if (depth == 0) return i;
    }
  }
  return std::string::npos;
}

// Extracts top-level JSON objects {...} from a JSON array [...].
std::vector<std::string> split_json_object_array(const std::string& arr) {
  std::vector<std::string> objs;
  size_t i = skip_ws(arr, 0);
  if (i >= arr.size() || arr[i] != '[') return objs;
  ++i;
  while (i < arr.size()) {
    i = skip_ws(arr, i);
    if (i >= arr.size() || arr[i] == ']') break;
    if (arr[i] == ',') {
      ++i;
      continue;
    }
    if (arr[i] == '{') {
      const size_t end = find_matching_delim(arr, i, '{', '}');
      if (end == std::string::npos) break;
      objs.push_back(arr.substr(i, end - i + 1));
      i = end + 1;
    } else {
      break;
    }
  }
  return objs;
}

// Finds a field value start position inside a single JSON object (top-level keys only).
size_t find_obj_field_val(const std::string& obj, const std::string& target_key) {
  size_t i = skip_ws(obj, 0);
  if (i >= obj.size() || obj[i] != '{') return std::string::npos;
  ++i;
  while (i < obj.size()) {
    i = skip_ws(obj, i);
    if (i >= obj.size() || obj[i] == '}') break;
    if (obj[i] == ',') {
      ++i;
      continue;
    }
    std::string key;
    size_t after_key = 0;
    if (!parse_json_string_at(obj, i, key, after_key)) break;
    i = skip_ws(obj, after_key);
    if (i >= obj.size() || obj[i] != ':') break;
    i = skip_ws(obj, i + 1);
    if (i >= obj.size()) break;
    if (key == target_key) return i;
    // Skip value
    if (obj[i] == '"') {
      std::string dummy;
      if (!parse_json_string_at(obj, i, dummy, i)) break;
    } else if (obj[i] == '{') {
      const size_t end = find_matching_delim(obj, i, '{', '}');
      if (end == std::string::npos) break;
      i = end + 1;
    } else if (obj[i] == '[') {
      const size_t end = find_matching_delim(obj, i, '[', ']');
      if (end == std::string::npos) break;
      i = end + 1;
    } else {
      while (i < obj.size() && obj[i] != ',' && obj[i] != '}') ++i;
    }
  }
  return std::string::npos;
}

std::string obj_get_str(const std::string& obj, const std::string& key) {
  const size_t v = find_obj_field_val(obj, key);
  if (v == std::string::npos || v >= obj.size() || obj[v] != '"') return {};
  std::string out;
  size_t next = 0;
  return parse_json_string_at(obj, v, out, next) ? out : std::string{};
}

bool obj_get_bool(const std::string& obj, const std::string& key, bool fallback = false) {
  const size_t v = find_obj_field_val(obj, key);
  if (v == std::string::npos) return fallback;
  if (obj.compare(v, 4, "true") == 0) return true;
  if (obj.compare(v, 5, "false") == 0) return false;
  return fallback;
}

double obj_get_num(const std::string& obj, const std::string& key, double fallback = 0.0) {
  const size_t v = find_obj_field_val(obj, key);
  if (v == std::string::npos) return fallback;
  char* end = nullptr;
  const double d = std::strtod(obj.c_str() + v, &end);
  return (end && end != obj.c_str() + v && std::isfinite(d)) ? d : fallback;
}

std::string obj_get_array(const std::string& obj, const std::string& key) {
  const size_t v = find_obj_field_val(obj, key);
  if (v == std::string::npos || v >= obj.size() || obj[v] != '[') return {};
  const size_t end = find_matching_delim(obj, v, '[', ']');
  if (end == std::string::npos) return {};
  return obj.substr(v, end - v + 1);
}

void append_word_piece(std::string& acc, const std::string& word, bool join) {
  if (word.empty()) return;
  if (join || acc.empty() || acc.back() == '\n' || acc.back() == ' ' || word.front() == '\n') {
    acc += word;
  } else {
    acc.push_back(' ');
    acc += word;
  }
}

void append_words_array(std::string& acc, const std::string& words_arr) {
  for (const auto& wobj : split_json_object_array(words_arr)) {
    const std::string t = obj_get_str(wobj, "text");
    const bool join = obj_get_bool(wobj, "join", false);
    append_word_piece(acc, t, join);
  }
}

double monotonic_seconds() noexcept {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int64_t steady_now_ms() noexcept {
  using namespace std::chrono;
  return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

std::string sanitize_json_array(const std::string& raw) {
  const size_t s = skip_ws(raw, 0);
  if (s >= raw.size() || raw[s] != '[') return "[]";
  const size_t e = find_matching_delim(raw, s, '[', ']');
  if (e == std::string::npos) return "[]";
  const size_t tail = skip_ws(raw, e + 1);
  if (tail != raw.size()) return "[]";
  return raw.substr(s, e - s + 1);
}

} // namespace

// ============================================================================
// Pure C++ Audio, Base64, Multipart & TinyASR JSON Parsing Helpers
// ============================================================================

std::vector<float> resample_linear_f32(const float* src, size_t src_count, uint32_t src_rate, uint32_t dst_rate) {
  if (!src || src_count == 0 || src_rate == 0 || dst_rate == 0) return {};
  constexpr size_t kMaxSamples = 16000u * 3600u; // 1 hour @ 16 kHz safety ceiling
  if (src_rate == dst_rate) {
    if (src_count > kMaxSamples) return {};
    return std::vector<float>(src, src + src_count);
  }
  const double ratio = static_cast<double>(dst_rate) / static_cast<double>(src_rate);
  const double est = static_cast<double>(src_count) * ratio;
  if (!std::isfinite(est) || est <= 0.0 || est > static_cast<double>(kMaxSamples)) return {};
  const size_t dst_count = std::max<size_t>(1, static_cast<size_t>(std::llround(est)));
  std::vector<float> dst(dst_count, 0.0f);
  const double step = static_cast<double>(src_rate) / static_cast<double>(dst_rate);
  for (size_t i = 0; i < dst_count; ++i) {
    const double pos = static_cast<double>(i) * step;
    const size_t idx0 = std::min<size_t>(static_cast<size_t>(pos), src_count - 1);
    const size_t idx1 = std::min<size_t>(idx0 + 1, src_count - 1);
    const float frac = static_cast<float>(pos - static_cast<double>(idx0));
    dst[i] = src[idx0] * (1.0f - frac) + src[idx1] * frac;
  }
  return dst;
}

bool decode_wav_to_f32_16k(const uint8_t* data,
                           size_t len,
                           std::vector<float>& out_pcm_16k,
                           uint32_t& out_orig_rate,
                           std::string& error) {
  out_pcm_16k.clear();
  out_orig_rate = 0;
  if (!data || len < 44) {
    error = "wav_too_short";
    return false;
  }
  if (std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) {
    error = "invalid_wav_header";
    return false;
  }

  uint16_t audio_fmt = 0;
  uint16_t channels = 0;
  uint32_t sample_rate = 0;
  uint16_t bits_per_sample = 0;
  bool have_fmt = false;

  const uint8_t* pcm_ptr = nullptr;
  size_t pcm_bytes = 0;

  size_t off = 12;
  while (len - off >= 8) {
    const uint8_t* cid = data + off;
    const uint32_t csz = read_le32(data + off + 4);
    off += 8;
    if (csz > len - off) {
      // Tolerate slightly oversized data chunk sizes in streamed WAVs, reject truncated fmt
      if (std::memcmp(cid, "data", 4) == 0) {
        pcm_ptr = data + off;
        pcm_bytes = len - off;
        break;
      }
      error = "wav_chunk_truncated";
      return false;
    }
    if (std::memcmp(cid, "fmt ", 4) == 0) {
      if (csz < 16) {
        error = "wav_fmt_too_short";
        return false;
      }
      audio_fmt = read_le16(data + off);
      channels = read_le16(data + off + 2);
      sample_rate = read_le32(data + off + 4);
      bits_per_sample = read_le16(data + off + 14);
      if (audio_fmt == 0xFFFEu && csz >= 40) {
        // WAVE_FORMAT_EXTENSIBLE: subformat GUID first 2 bytes hold actual PCM/IEEE tag
        audio_fmt = read_le16(data + off + 24);
      }
      have_fmt = true;
    } else if (std::memcmp(cid, "data", 4) == 0) {
      pcm_ptr = data + off;
      pcm_bytes = csz;
      break;
    }
    const size_t step = static_cast<size_t>(csz) + static_cast<size_t>(csz & 1u);
    if (step > len - off) break;
    off += step;
  }

  if (!have_fmt || !pcm_ptr || pcm_bytes == 0) {
    error = "wav_missing_fmt_or_data";
    return false;
  }
  if (channels == 0 || channels > 8 || sample_rate < 8000 || sample_rate > 192000) {
    error = "wav_unsupported_channels_or_rate";
    return false;
  }
  const uint32_t bytes_per_sample = bits_per_sample / 8u;
  if ((audio_fmt != 1u && audio_fmt != 3u) ||
      (audio_fmt == 1u && bits_per_sample != 16u && bits_per_sample != 24u && bits_per_sample != 32u) ||
      (audio_fmt == 3u && bits_per_sample != 32u)) {
    error = "wav_unsupported_sample_format";
    return false;
  }

  const size_t frame_bytes = static_cast<size_t>(channels) * bytes_per_sample;
  const size_t frames = pcm_bytes / frame_bytes;
  if (frames == 0) {
    error = "wav_empty_audio";
    return false;
  }

  std::vector<float> mono(frames, 0.0f);
  const float inv_ch = 1.0f / static_cast<float>(channels);
  for (size_t f = 0; f < frames; ++f) {
    double sum = 0.0;
    const uint8_t* fp = pcm_ptr + f * frame_bytes;
    for (uint16_t ch = 0; ch < channels; ++ch) {
      const uint8_t* sp = fp + static_cast<size_t>(ch) * bytes_per_sample;
      float v = 0.0f;
      if (audio_fmt == 3u) {
        std::memcpy(&v, sp, 4);
        if (!std::isfinite(v)) v = 0.0f;
      } else if (bits_per_sample == 16u) {
        const int16_t s16 = static_cast<int16_t>(read_le16(sp));
        v = static_cast<float>(s16) / 32768.0f;
      } else if (bits_per_sample == 24u) {
        int32_t s24 = static_cast<int32_t>(sp[0]) |
                      (static_cast<int32_t>(sp[1]) << 8) |
                      (static_cast<int32_t>(sp[2]) << 16);
        if (s24 & 0x800000) s24 |= ~0xFFFFFF;
        v = static_cast<float>(s24) / 8388608.0f;
      } else {
        const int32_t s32 = static_cast<int32_t>(read_le32(sp));
        v = static_cast<float>(static_cast<double>(s32) / 2147483648.0);
      }
      sum += std::clamp(v, -1.0f, 1.0f);
    }
    mono[f] = static_cast<float>(sum * inv_ch);
  }

  out_orig_rate = sample_rate;
  out_pcm_16k = resample_linear_f32(mono.data(), mono.size(), sample_rate, 16000u);
  if (out_pcm_16k.empty()) {
    error = "wav_resample_failed";
    return false;
  }
  return true;
}

bool decode_pcm_to_f32_16k(const uint8_t* data,
                           size_t len,
                           const std::string& format,
                           uint32_t sample_rate,
                           std::vector<float>& out_pcm_16k,
                           std::string& error) {
  out_pcm_16k.clear();
  if (!data || len == 0) {
    error = "empty_audio_payload";
    return false;
  }
  const std::string fmt = to_lower_ascii(format);
  if (fmt == "wav" || fmt == "auto" || fmt.empty()) {
    if (len >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WAVE", 4) == 0) {
      uint32_t orig_rate = 0;
      return decode_wav_to_f32_16k(data, len, out_pcm_16k, orig_rate, error);
    }
    if (fmt == "wav") {
      error = "invalid_wav_header";
      return false;
    }
  }

  if (sample_rate < 8000 || sample_rate > 192000) {
    error = "invalid_sample_rate";
    return false;
  }

  if (fmt == "pcm_f32" || fmt == "f32" || fmt == "pcm_f32le") {
    const size_t n = len / sizeof(float);
    if (n == 0) {
      error = "empty_pcm_f32";
      return false;
    }
    std::vector<float> tmp(n);
    std::memcpy(tmp.data(), data, n * sizeof(float));
    for (float& v : tmp) {
      if (!std::isfinite(v)) v = 0.0f;
      else v = std::clamp(v, -1.0f, 1.0f);
    }
    out_pcm_16k = resample_linear_f32(tmp.data(), tmp.size(), sample_rate, 16000u);
    if (out_pcm_16k.empty()) {
      error = "invalid_resample_length";
      return false;
    }
    return true;
  }

  if (fmt == "pcm_s16" || fmt == "s16" || fmt == "pcm_s16le") {
    const size_t n = len / sizeof(int16_t);
    if (n == 0) {
      error = "empty_pcm_s16";
      return false;
    }
    std::vector<float> tmp(n);
    for (size_t i = 0; i < n; ++i) {
      const int16_t s16 = static_cast<int16_t>(read_le16(data + i * 2));
      tmp[i] = std::clamp(static_cast<float>(s16) / 32768.0f, -1.0f, 1.0f);
    }
    out_pcm_16k = resample_linear_f32(tmp.data(), tmp.size(), sample_rate, 16000u);
    if (out_pcm_16k.empty()) {
      error = "invalid_resample_length";
      return false;
    }
    return true;
  }

  error = "unsupported_audio_format:" + format;
  return false;
}

bool base64_decode_bytes(const std::string& b64, std::vector<uint8_t>& out, size_t max_decoded_bytes) {
  out.clear();
  if (b64.empty()) return true;
  if (b64.size() > max_decoded_bytes * 2u + 16u) return false;

  static const int8_t kDec[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-2,-2,-1,-1,-2,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-3,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
  };

  out.reserve(std::min<size_t>((b64.size() / 4u) * 3u + 3u, max_decoded_bytes));
  uint32_t acc = 0;
  int bits = 0;
  bool seen_pad = false;
  for (unsigned char c : b64) {
    const int8_t v = kDec[c];
    if (v == -2) continue; // whitespace
    if (v == -3) {
      seen_pad = true;
      continue;
    }
    if (v < 0 || seen_pad) {
      out.clear();
      return false;
    }
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      if (out.size() >= max_decoded_bytes) {
        out.clear();
        return false;
      }
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
    }
  }
  return true;
}

bool extract_multipart_field(const std::string& content_type,
                             const std::string& body,
                             const std::string& field_name,
                             std::string& out_data,
                             std::string* out_filename) {
  out_data.clear();
  if (out_filename) out_filename->clear();
  const std::string ct_low = to_lower_ascii(content_type);
  const size_t bpos = ct_low.find("boundary=");
  if (bpos == std::string::npos) return false;
  std::string boundary = content_type.substr(bpos + 9);
  const size_t semi = boundary.find(';');
  if (semi != std::string::npos) boundary = boundary.substr(0, semi);
  while (!boundary.empty() && (boundary.front() == ' ' || boundary.front() == '"')) boundary.erase(boundary.begin());
  while (!boundary.empty() && (boundary.back() == ' ' || boundary.back() == '"' || boundary.back() == '\r' || boundary.back() == '\n')) {
    boundary.pop_back();
  }
  if (boundary.empty()) return false;

  const std::string marker = "--" + boundary;
  size_t pos = body.find(marker);
  while (pos != std::string::npos) {
    pos += marker.size();
    if (pos + 2 <= body.size() && body[pos] == '-' && body[pos + 1] == '-') break;
    if (pos + 2 <= body.size() && body[pos] == '\r' && body[pos + 1] == '\n') pos += 2;
    else if (pos < body.size() && body[pos] == '\n') pos += 1;

    const size_t hdr_end = body.find("\r\n\r\n", pos);
    const size_t hdr_sep_len = 4;
    if (hdr_end == std::string::npos) break;
    const std::string part_hdr = body.substr(pos, hdr_end - pos);
    const size_t data_start = hdr_end + hdr_sep_len;
    const size_t next_marker = body.find("\r\n" + marker, data_start);
    if (next_marker == std::string::npos) break;

    // Parse Content-Disposition `;`-separated parameters with quoted-string awareness so
    // adversarial filenames like `filename="a; name=\"language\""` can never spoof `name=`.
    bool matched_name = false;
    std::string found_filename;
    size_t lstart = 0;
    while (lstart < part_hdr.size()) {
      size_t lend = part_hdr.find("\r\n", lstart);
      if (lend == std::string::npos) lend = part_hdr.size();
      const std::string line = part_hdr.substr(lstart, lend - lstart);
      if (to_lower_ascii(line).rfind("content-disposition:", 0) == 0) {
        size_t i = line.find(':');
        if (i != std::string::npos) ++i;
        while (i < line.size()) {
          // Skip leading whitespace and semicolons
          while (i < line.size() && (line[i] == ';' || line[i] == ' ' || line[i] == '\t')) ++i;
          if (i >= line.size()) break;
          const size_t kstart = i;
          while (i < line.size() && line[i] != '=' && line[i] != ';') ++i;
          if (i >= line.size() || line[i] == ';') {
            if (i < line.size()) ++i;
            continue;
          }
          std::string key = to_lower_ascii(trim_ascii(line.substr(kstart, i - kstart)));
          ++i; // skip '='
          while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
          std::string val;
          if (i < line.size() && line[i] == '"') {
            ++i;
            while (i < line.size() && line[i] != '"') {
              if (line[i] == '\\' && i + 1 < line.size()) {
                val.push_back(line[i + 1]);
                i += 2;
              } else {
                val.push_back(line[i++]);
              }
            }
            if (i < line.size() && line[i] == '"') ++i;
            while (i < line.size() && line[i] != ';') ++i;
          } else {
            const size_t vstart = i;
            while (i < line.size() && line[i] != ';') ++i;
            val = trim_ascii(line.substr(vstart, i - vstart));
          }
          if (key == "name" && val == field_name) {
            matched_name = true;
          } else if (key == "filename") {
            found_filename = val;
          }
        }
        if (matched_name) break;
      }
      if (lend >= part_hdr.size()) break;
      lstart = lend + 2;
    }

    if (matched_name) {
      out_data = body.substr(data_start, next_marker - data_start);
      if (out_filename) {
        *out_filename = found_filename;
      }
      return true;
    }
    pos = next_marker + 2;
  }
  return false;
}

std::string parse_tinyasr_words_to_text(const std::string& words_array_json) {
  std::string out;
  append_words_array(out, words_array_json);
  return out;
}

void apply_tinyasr_stream_events(const std::string& events_json,
                                 std::string& io_committed_text,
                                 std::string& out_committed_delta,
                                 std::string& out_partial_text,
                                 bool& out_eou_detected,
                                 float& out_eou_prob,
                                 double& out_eou_at_sec) {
  out_committed_delta.clear();
  out_partial_text.clear();
  out_eou_detected = false;
  out_eou_prob = 0.0f;
  out_eou_at_sec = 0.0;

  for (const auto& ev : split_json_object_array(events_json)) {
    const std::string type = obj_get_str(ev, "type");
    if (type == "commit") {
      const std::string warr = obj_get_array(ev, "words");
      append_words_array(out_committed_delta, warr);
      append_words_array(io_committed_text, warr);
    } else if (type == "replace") {
      const std::string warr = obj_get_array(ev, "words");
      io_committed_text.clear();
      append_words_array(io_committed_text, warr);
      out_committed_delta = io_committed_text;
    } else if (type == "partial") {
      out_partial_text.clear();
      const std::string open_arr = obj_get_array(ev, "open");
      const std::string tail_arr = obj_get_array(ev, "tail");
      append_words_array(out_partial_text, open_arr);
      append_words_array(out_partial_text, tail_arr);
    } else if (type == "eou") {
      const float p = static_cast<float>(obj_get_num(ev, "p", 0.0));
      const double at = obj_get_num(ev, "at", 0.0);
      if (std::isfinite(p) && p >= out_eou_prob) {
        out_eou_prob = p;
        out_eou_at_sec = std::isfinite(at) ? at : 0.0;
      }
      if (std::isfinite(p) && p > 0.5f) {
        out_eou_detected = true;
      }
    }
  }
}

// ============================================================================
// TinyAsrEngine Native Dynamic-ABI Implementation
// ============================================================================

struct LoadedModelEntry {
  tinyasr_models* handle = nullptr;
  TinyAsrModelInfo info;
};

struct StreamSessionEntry {
  tinyasr_session* session = nullptr;
  std::string language;
  std::string committed_text;
  std::mutex mu;
  std::atomic<int64_t> last_used_ms{0};
};

struct TinyAsrEngine::Impl {
  TinyAsrApi api;
  uint32_t version = 0;
  TinyAsrConfig cfg;
  std::vector<LoadedModelEntry> models;
  TinylidModel* lid = nullptr;
  std::string all_candidates_csv;

  mutable std::mutex sessions_mu;
  std::unordered_map<std::string, std::shared_ptr<StreamSessionEntry>> sessions;
  std::atomic<uint64_t> next_sid{1};

  static constexpr size_t kMaxActiveSessions = 32;
  static constexpr int64_t kSessionIdleEvictMs = 300000; // 5 minutes

  ~Impl() {
    release_all();
  }

  bool resolve_model_for_lang(const std::string& requested_lang,
                              const LoadedModelEntry*& out_model,
                              std::string& out_exact_lang) const {
    if (models.empty()) return false;
    const std::string req_low = to_lower_ascii(requested_lang);

    // 1. Exact case-insensitive match
    if (!req_low.empty()) {
      for (const auto& m : models) {
        for (const auto& l : m.info.languages) {
          if (to_lower_ascii(l) == req_low) {
            out_model = &m;
            out_exact_lang = l;
            return true;
          }
        }
      }
      // 2. Base language prefix match (e.g. "en" -> "en-US", "zh" -> "zh-Hans")
      for (const auto& m : models) {
        for (const auto& l : m.info.languages) {
          const std::string ll = to_lower_ascii(l);
          if (ll.rfind(req_low + "-", 0) == 0) {
            out_model = &m;
            out_exact_lang = l;
            return true;
          }
        }
      }
      // 3. Reverse base match (e.g. "fr-FR" -> "fr")
      const size_t dash = req_low.find('-');
      if (dash != std::string::npos) {
        const std::string base = req_low.substr(0, dash);
        for (const auto& m : models) {
          for (const auto& l : m.info.languages) {
            if (to_lower_ascii(l) == base) {
              out_model = &m;
              out_exact_lang = l;
              return true;
            }
          }
        }
      }
      return false;
    }

    // Fallback: first language of first loaded model
    if (!models[0].info.languages.empty()) {
      out_model = &models[0];
      out_exact_lang = models[0].info.languages[0];
      return true;
    }
    return false;
  }

  void release_all() noexcept {
    // 1. Free all live streaming sessions BEFORE freeing models or dlclose!
    {
      std::lock_guard<std::mutex> lk(sessions_mu);
      for (auto& kv : sessions) {
        if (kv.second) {
          std::lock_guard<std::mutex> slk(kv.second->mu);
          if (kv.second->session && api.session_free) {
            api.session_free(kv.second->session);
            kv.second->session = nullptr;
          }
        }
      }
      sessions.clear();
    }
    // 2. Free TinyLID
    if (lid && api.lid_free) {
      api.lid_free(lid);
      lid = nullptr;
    }
    // 3. Free loaded ASR models
    for (auto& m : models) {
      if (m.handle && api.free_models) {
        api.free_models(m.handle);
        m.handle = nullptr;
      }
    }
    models.clear();
    // 4. Close shared library
    api.close();
  }
};

TinyAsrEngine::TinyAsrEngine() = default;

TinyAsrEngine::~TinyAsrEngine() {
  unload();
}

void TinyAsrEngine::unload() noexcept {
  loaded_.store(false, std::memory_order_release);
  std::unique_lock<std::shared_mutex> lk(impl_mu_);
  impl_.reset();
}

bool TinyAsrEngine::load(const TinyAsrConfig& cfg, std::string& error) {
  unload();
  namespace fs = std::filesystem;

  auto im = std::make_unique<Impl>();
  im->cfg = cfg;
  im->cfg.threads = std::clamp<uint32_t>(cfg.threads == 0 ? 4u : cfg.threads, 1u, 16u);

  // Discover paths from model_dir when provided (all filesystem calls non-throwing via std::error_code)
  std::string lib_path = cfg.lib_path;
  std::string vad_path = cfg.vad_path;
  std::string lid_path = cfg.lid_path;
  std::string para_path = cfg.para_path;
  std::vector<std::string> tzf_paths = cfg.model_paths;

  auto exists_file = [](const fs::path& p) -> bool {
    std::error_code ec;
    return fs::is_regular_file(p, ec) && !ec;
  };

  if (!cfg.model_dir.empty()) {
    const fs::path dir(cfg.model_dir);
    std::error_code ec;
    if (!fs::exists(dir, ec) || ec || !fs::is_directory(dir, ec) || ec) {
      error = "tinyasr_model_dir_not_found:" + cfg.model_dir;
      return false;
    }
    if (lib_path.empty()) {
#ifdef _WIN32
      const fs::path cand = dir / "tinyasr.dll";
#elif defined(__APPLE__)
      const fs::path cand = dir / "libtinyasr.dylib";
#else
      const fs::path cand = dir / "libtinyasr.so";
#endif
      if (exists_file(cand)) lib_path = cand.string();
    }
    if (vad_path.empty() && exists_file(dir / "silero_vad.onnx")) {
      vad_path = (dir / "silero_vad.onnx").string();
    }
    if (lid_path.empty() && exists_file(dir / "tinylid.bin")) {
      lid_path = (dir / "tinylid.bin").string();
    }
    if (para_path.empty() && exists_file(dir / "tinypar.tpar")) {
      para_path = (dir / "tinypar.tpar").string();
    }
    if (tzf_paths.empty()) {
      std::error_code dec;
      for (const auto& entry : fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, dec)) {
        if (dec) break;
        std::error_code fec;
        if (entry.is_regular_file(fec) && !fec && entry.path().extension() == ".tzf") {
          tzf_paths.push_back(entry.path().string());
        }
      }
      std::sort(tzf_paths.begin(), tzf_paths.end());
    }
  }

  if (lib_path.empty()) {
#ifdef _WIN32
    lib_path = "tinyasr.dll";
#elif defined(__APPLE__)
    lib_path = "libtinyasr.dylib";
#else
    lib_path = "libtinyasr.so";
#endif
  }
  if (vad_path.empty()) {
    error = "tinyasr_vad_path_required";
    return false;
  }
  if (tzf_paths.empty()) {
    error = "tinyasr_no_tzf_models_found";
    return false;
  }

  if (!im->api.open(lib_path, error)) {
    return false;
  }
  im->version = im->api.version();

  // Load each .tzf model with silero_vad.onnx
  std::vector<std::string> all_langs;
  for (const auto& mp : tzf_paths) {
    char err_buf[512]{};
    tinyasr_models* mh = im->api.load_file(mp.c_str(), vad_path.c_str(), err_buf, sizeof(err_buf));
    err_buf[sizeof(err_buf) - 1] = '\0';
    if (!mh) {
      error = "tinyasr_load_model_failed:" + mp + ":" + std::string(err_buf);
      return false;
    }
    if (im->api.set_threads) {
      im->api.set_threads(mh, im->cfg.threads);
    }
    if (!para_path.empty() && im->api.set_para_file) {
      char perr[256]{};
      (void)im->api.set_para_file(mh, para_path.c_str(), perr, sizeof(perr));
    }

    LoadedModelEntry entry;
    entry.handle = mh;
    entry.info.path = mp;
    entry.info.chunk_ms = im->api.chunk_ms(mh);
    const uint32_t lc = im->api.lang_count(mh);
    for (uint32_t i = 0; i < lc; ++i) {
      const char* code = im->api.lang(mh, i);
      if (code && code[0] != '\0') {
        entry.info.languages.emplace_back(code);
        all_langs.emplace_back(code);
      }
    }
    im->models.push_back(std::move(entry));
  }

  for (size_t i = 0; i < all_langs.size(); ++i) {
    if (i > 0) im->all_candidates_csv.push_back(',');
    im->all_candidates_csv += all_langs[i];
  }

  // Optional TinyLID spoken language identification (with Silero VAD attached)
  if (!lid_path.empty() && im->api.lid_load && im->api.lid_free) {
    std::vector<uint8_t> lid_bytes;
    if (read_file_bytes(lid_path, lid_bytes)) {
      im->lid = im->api.lid_load(lid_bytes.data(), lid_bytes.size());
      if (im->lid) {
        if (im->api.lid_set_threads) {
          im->api.lid_set_threads(im->lid, im->cfg.threads);
        }
        if (im->api.lid_set_vad) {
          std::vector<uint8_t> vad_bytes;
          if (read_file_bytes(vad_path, vad_bytes)) {
            (void)im->api.lid_set_vad(im->lid, vad_bytes.data(), vad_bytes.size());
          }
        }
      }
    }
  }

  {
    std::unique_lock<std::shared_mutex> lk(impl_mu_);
    impl_ = std::move(im);
    loaded_.store(true, std::memory_order_release);
  }
  return true;
}

bool TinyAsrEngine::has_lid() const noexcept {
  std::shared_lock<std::shared_mutex> lk(impl_mu_);
  return impl_ && impl_->lid != nullptr;
}

uint32_t TinyAsrEngine::api_version() const noexcept {
  std::shared_lock<std::shared_mutex> lk(impl_mu_);
  return impl_ ? impl_->version : 0u;
}

uint32_t TinyAsrEngine::chunk_ms() const noexcept {
  std::shared_lock<std::shared_mutex> lk(impl_mu_);
  return (impl_ && !impl_->models.empty()) ? impl_->models[0].info.chunk_ms : 0u;
}

std::string TinyAsrEngine::default_lang() const {
  std::shared_lock<std::shared_mutex> lk(impl_mu_);
  return impl_ ? impl_->cfg.default_lang : std::string{};
}

std::vector<std::string> TinyAsrEngine::supported_languages() const {
  std::vector<std::string> out;
  std::shared_lock<std::shared_mutex> lk(impl_mu_);
  if (!impl_) return out;
  for (const auto& m : impl_->models) {
    for (const auto& l : m.info.languages) out.push_back(l);
  }
  return out;
}

std::vector<TinyAsrModelInfo> TinyAsrEngine::loaded_models() const {
  std::vector<TinyAsrModelInfo> out;
  std::shared_lock<std::shared_mutex> lk(impl_mu_);
  if (!impl_) return out;
  for (const auto& m : impl_->models) out.push_back(m.info);
  return out;
}

bool TinyAsrEngine::detect_language(const float* pcm_16k,
                                    size_t num_samples,
                                    const std::string& candidates,
                                    std::string& out_lang,
                                    float& out_prob,
                                    std::string& error) const {
  out_lang.clear();
  out_prob = 0.0f;
  std::shared_lock<std::shared_mutex> lk(impl_mu_);
  if (!impl_) {
    error = "tinyasr_not_loaded";
    return false;
  }
  if (!impl_->lid || !impl_->api.lid_detect) {
    error = "tinylid_not_loaded";
    return false;
  }
  if (!pcm_16k || num_samples == 0) {
    error = "empty_audio";
    return false;
  }
  const std::string cands = candidates.empty() ? impl_->all_candidates_csv : candidates;
  char lang_buf[64]{};
  float prob = 0.0f;
  const int32_t rc = impl_->api.lid_detect(
      impl_->lid, pcm_16k, num_samples, cands.empty() ? nullptr : cands.c_str(), lang_buf, sizeof(lang_buf), &prob);
  lang_buf[sizeof(lang_buf) - 1] = '\0';
  if (rc == 1 && lang_buf[0] != '\0') {
    out_lang = lang_buf;
    out_prob = std::isfinite(prob) ? prob : 0.0f;
    return true;
  }
  error = (rc == 0) ? "tinylid_no_speech_detected" : "tinylid_detect_failed";
  return false;
}

TinyAsrTranscribeResult TinyAsrEngine::transcribe_pcm_f32_16k(const float* pcm_16k,
                                                              size_t num_samples,
                                                              const std::string& language,
                                                              uint32_t beam) const {
  TinyAsrTranscribeResult res;
  std::shared_lock<std::shared_mutex> lk(impl_mu_);
  if (!impl_) {
    res.error = "tinyasr_not_loaded";
    return res;
  }
  if (!pcm_16k || num_samples == 0) {
    res.error = "empty_audio";
    return res;
  }

  const auto t0 = std::chrono::steady_clock::now();
  res.audio_sec = static_cast<double>(num_samples) / 16000.0;

  std::string req_lang = language.empty() ? impl_->cfg.default_lang : language;
  if (to_lower_ascii(req_lang) == "auto") {
    if (impl_->lid && impl_->api.lid_detect) {
      char lang_buf[64]{};
      float prob = 0.0f;
      const char* cands = impl_->all_candidates_csv.empty() ? nullptr : impl_->all_candidates_csv.c_str();
      const int32_t rc = impl_->api.lid_detect(impl_->lid, pcm_16k, num_samples, cands, lang_buf, sizeof(lang_buf), &prob);
      lang_buf[sizeof(lang_buf) - 1] = '\0';
      if (rc == 1 && lang_buf[0] != '\0') {
        req_lang = lang_buf;
        res.language_prob = std::isfinite(prob) ? prob : 0.0f;
      } else {
        req_lang.clear();
      }
    } else {
      req_lang.clear();
    }
  }

  const LoadedModelEntry* model = nullptr;
  std::string exact_lang;
  if (!impl_->resolve_model_for_lang(req_lang, model, exact_lang)) {
    // Fallback to first loaded model language if requested code isn't available
    if (!impl_->resolve_model_for_lang("", model, exact_lang)) {
      res.error = "tinyasr_language_not_supported:" + req_lang;
      return res;
    }
  }

  const uint32_t eff_beam = (beam == 0u) ? impl_->cfg.beam : beam;
  char err_buf[512]{};
  tinyasr_file* f = impl_->api.file_new(model->handle, exact_lang.c_str(), eff_beam, err_buf, sizeof(err_buf));
  err_buf[sizeof(err_buf) - 1] = '\0';
  if (!f) {
    res.error = std::string("tinyasr_file_new_failed:") + err_buf;
    return res;
  }
  struct FileGuard {
    fn_tinyasr_file_free_t fn = nullptr;
    tinyasr_file* ptr = nullptr;
    ~FileGuard() { if (fn && ptr) fn(ptr); }
  } fguard{impl_->api.file_free, f};

  std::string all_text;
  std::ostringstream words_oss;
  words_oss << "[";
  bool first_word_obj = true;

  auto drain = [&]() {
    while (const char* chunk = impl_->api.file_next(f)) {
      const std::string s(chunk);
      // Append directly to preserve join=true across chunk boundaries!
      append_words_array(all_text, s);
      for (const auto& wobj : split_json_object_array(s)) {
        if (!first_word_obj) words_oss << ",";
        words_oss << wobj;
        first_word_obj = false;
      }
    }
  };

  constexpr size_t kChunkSamples = 16000u * 5u; // 5 s chunks keep RAM bounded
  for (size_t off = 0; off < num_samples; off += kChunkSamples) {
    const size_t n = std::min(kChunkSamples, num_samples - off);
    impl_->api.file_push(f, pcm_16k + off, n);
    drain();
  }
  impl_->api.file_finish(f);
  drain();

  words_oss << "]";
  const auto t1 = std::chrono::steady_clock::now();
  res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  res.rtf = (res.audio_sec > 0.0) ? ((res.elapsed_ms / 1000.0) / res.audio_sec) : 0.0;
  res.language = exact_lang;
  res.text = std::move(all_text);
  res.words_json = words_oss.str();
  res.ok = true;
  return res;
}

TinyAsrTranscribeResult TinyAsrEngine::transcribe_audio_bytes(const uint8_t* data,
                                                              size_t len,
                                                              const std::string& format,
                                                              uint32_t sample_rate,
                                                              const std::string& language,
                                                              uint32_t beam) const {
  TinyAsrTranscribeResult res;
  std::vector<float> pcm;
  std::string dec_err;
  if (!decode_pcm_to_f32_16k(data, len, format, sample_rate, pcm, dec_err)) {
    res.error = dec_err;
    return res;
  }
  return transcribe_pcm_f32_16k(pcm.data(), pcm.size(), language, beam);
}

bool TinyAsrEngine::create_stream_session(const std::string& language,
                                          uint32_t beam,
                                          bool low_cpu,
                                          std::string& out_session_id,
                                          std::string& out_resolved_lang,
                                          std::string& error) {
  out_session_id.clear();
  out_resolved_lang.clear();
  error.clear();
  std::shared_lock<std::shared_mutex> lk(impl_mu_);
  if (!impl_) {
    error = "tinyasr_not_loaded";
    return false;
  }

  std::string req_lang = language.empty() ? impl_->cfg.default_lang : language;
  if (to_lower_ascii(req_lang) == "auto") req_lang.clear();

  const LoadedModelEntry* model = nullptr;
  std::string exact_lang;
  if (!impl_->resolve_model_for_lang(req_lang, model, exact_lang)) {
    if (!impl_->resolve_model_for_lang("", model, exact_lang)) {
      error = "tinyasr_language_not_supported:" + req_lang;
      return false;
    }
  }

  // Evict stale sessions (> 5 min idle) non-blockingly and check capacity BEFORE allocating native session!
  std::vector<std::shared_ptr<StreamSessionEntry>> to_free;
  bool capacity_full = false;
  {
    std::lock_guard<std::mutex> slk_map(impl_->sessions_mu);
    const int64_t now_ms = steady_now_ms();
    for (auto it = impl_->sessions.begin(); it != impl_->sessions.end(); ) {
      const int64_t last_ms = it->second->last_used_ms.load(std::memory_order_relaxed);
      if (now_ms - last_ms > Impl::kSessionIdleEvictMs) {
        std::unique_lock<std::mutex> try_lk(it->second->mu, std::try_to_lock);
        if (try_lk.owns_lock() &&
            (steady_now_ms() - it->second->last_used_ms.load(std::memory_order_relaxed) > Impl::kSessionIdleEvictMs)) {
          to_free.push_back(std::move(it->second));
          it = impl_->sessions.erase(it);
          continue;
        }
      }
      ++it;
    }
    if (impl_->sessions.size() >= Impl::kMaxActiveSessions) {
      capacity_full = true;
    }
  }
  for (auto& stale : to_free) {
    std::lock_guard<std::mutex> slk(stale->mu);
    if (stale->session) {
      impl_->api.session_free(stale->session);
      stale->session = nullptr;
    }
  }
  if (capacity_full) {
    error = "tinyasr_too_many_active_sessions";
    return false;
  }

  const uint32_t eff_beam = (beam == 0u) ? impl_->cfg.beam : beam;
  char err_buf[512]{};
  tinyasr_session* s = impl_->api.session_new(
      model->handle, exact_lang.c_str(), &monotonic_seconds, eff_beam, low_cpu ? 1 : 0, err_buf, sizeof(err_buf));
  err_buf[sizeof(err_buf) - 1] = '\0';
  if (!s) {
    error = std::string("tinyasr_session_new_failed:") + err_buf;
    return false;
  }

  auto entry = std::make_shared<StreamSessionEntry>();
  entry->session = s;
  entry->language = exact_lang;
  entry->last_used_ms.store(steady_now_ms(), std::memory_order_relaxed);

  const std::string sid = "tasr-" + std::to_string(impl_->next_sid.fetch_add(1, std::memory_order_relaxed));
  bool inserted = false;
  {
    std::lock_guard<std::mutex> slk_map(impl_->sessions_mu);
    if (impl_->sessions.size() < Impl::kMaxActiveSessions) {
      impl_->sessions.emplace(sid, std::move(entry));
      inserted = true;
    }
  }
  if (!inserted) {
    impl_->api.session_free(s);
    error = "tinyasr_too_many_active_sessions";
    return false;
  }

  out_session_id = sid;
  out_resolved_lang = exact_lang;
  return true;
}

TinyAsrStreamUpdate TinyAsrEngine::push_stream_pcm_f32_16k(const std::string& session_id,
                                                           const float* pcm_16k,
                                                           size_t num_samples) {
  TinyAsrStreamUpdate upd;
  upd.session_id = session_id;
  std::shared_lock<std::shared_mutex> lk(impl_mu_);
  if (!impl_) {
    upd.error = "tinyasr_not_loaded";
    return upd;
  }
  std::shared_ptr<StreamSessionEntry> entry;
  {
    std::lock_guard<std::mutex> slk_map(impl_->sessions_mu);
    auto it = impl_->sessions.find(session_id);
    if (it != impl_->sessions.end()) entry = it->second;
  }
  if (!entry) {
    upd.error = "tinyasr_session_not_found";
    return upd;
  }

  std::lock_guard<std::mutex> slk(entry->mu);
  if (!entry->session) {
    upd.error = "tinyasr_session_closed";
    return upd;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const char* ev = (pcm_16k && num_samples > 0)
      ? impl_->api.session_push(entry->session, pcm_16k, num_samples)
      : "[]";
  const auto t1 = std::chrono::steady_clock::now();
  entry->last_used_ms.store(steady_now_ms(), std::memory_order_relaxed);

  upd.language = entry->language;
  upd.events_json = (ev && ev[0] != '\0') ? sanitize_json_array(std::string(ev)) : "[]";
  apply_tinyasr_stream_events(upd.events_json,
                              entry->committed_text,
                              upd.committed_delta,
                              upd.partial_text,
                              upd.eou_detected,
                              upd.eou_prob,
                              upd.eou_at_sec);
  upd.committed_text = entry->committed_text;
  upd.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  upd.ok = true;
  return upd;
}

TinyAsrStreamUpdate TinyAsrEngine::finish_stream_session(const std::string& session_id) {
  TinyAsrStreamUpdate upd;
  upd.session_id = session_id;
  std::shared_lock<std::shared_mutex> lk(impl_mu_);
  if (!impl_) {
    upd.error = "tinyasr_not_loaded";
    return upd;
  }
  std::shared_ptr<StreamSessionEntry> entry;
  {
    std::lock_guard<std::mutex> slk_map(impl_->sessions_mu);
    auto it = impl_->sessions.find(session_id);
    if (it != impl_->sessions.end()) {
      entry = it->second;
      impl_->sessions.erase(it);
    }
  }
  if (!entry) {
    upd.error = "tinyasr_session_not_found";
    return upd;
  }

  std::lock_guard<std::mutex> slk(entry->mu);
  if (!entry->session) {
    upd.error = "tinyasr_session_closed";
    return upd;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const char* ev = impl_->api.session_finish(entry->session);
  const auto t1 = std::chrono::steady_clock::now();

  upd.language = entry->language;
  upd.events_json = (ev && ev[0] != '\0') ? sanitize_json_array(std::string(ev)) : "[]";
  apply_tinyasr_stream_events(upd.events_json,
                              entry->committed_text,
                              upd.committed_delta,
                              upd.partial_text,
                              upd.eou_detected,
                              upd.eou_prob,
                              upd.eou_at_sec);
  upd.committed_text = entry->committed_text;
  upd.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  impl_->api.session_free(entry->session);
  entry->session = nullptr;
  upd.ok = true;
  return upd;
}

bool TinyAsrEngine::close_stream_session(const std::string& session_id) {
  std::shared_lock<std::shared_mutex> lk(impl_mu_);
  if (!impl_) return false;
  std::shared_ptr<StreamSessionEntry> entry;
  {
    std::lock_guard<std::mutex> slk_map(impl_->sessions_mu);
    auto it = impl_->sessions.find(session_id);
    if (it != impl_->sessions.end()) {
      entry = it->second;
      impl_->sessions.erase(it);
    }
  }
  if (!entry) return false;
  std::lock_guard<std::mutex> slk(entry->mu);
  if (entry->session && impl_->api.session_free) {
    impl_->api.session_free(entry->session);
    entry->session = nullptr;
  }
  return true;
}

size_t TinyAsrEngine::active_stream_count() const {
  std::shared_lock<std::shared_mutex> lk(impl_mu_);
  if (!impl_) return 0;
  std::lock_guard<std::mutex> slk_map(impl_->sessions_mu);
  return impl_->sessions.size();
}

} // namespace felsic::omni
