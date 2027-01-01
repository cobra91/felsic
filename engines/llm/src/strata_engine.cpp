// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/llm/strata_engine.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <unordered_set>

#ifdef FELSIC_HAS_INPROCESS_STRATA
#include "strata/core/device.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include <cuda_runtime.h>
#endif

namespace felsic::llm {

struct StrataInProcessEngine::Impl {
#ifdef FELSIC_HAS_INPROCESS_STRATA
  bool loaded = false;
  bool session_initialized = false;
  std::string pack_dir;
  int gpu_ordinal = 0;
  int64_t max_context = 0;
  uint64_t weight_bytes = 0;
  uint64_t sess_bytes = 0;
  strata::core::ModelGeometry geom = strata::core::kCompiledGeometry;
  std::unique_ptr<strata::core::DeviceArena> weight_arena;
  strata::core::WeightTable weights;
  void* session_buf = nullptr;
  void* parts_scratch = nullptr;
  cudaStream_t stream = nullptr;
  strata::core::SessionState session;

  void release() noexcept {
    if (!loaded && !session_initialized && !parts_scratch && !session_buf && !stream && !weight_arena) {
      return;
    }
    (void)cudaSetDevice(gpu_ordinal);
    if (session_initialized) {
      if (stream) {
        (void)cudaStreamSynchronize(stream);
      }
      strata::core::session_release(session);
      session = strata::core::SessionState{};
      session_initialized = false;
    }
    loaded = false;
    if (parts_scratch) {
      cudaFree(parts_scratch);
      parts_scratch = nullptr;
    }
    if (session_buf) {
      cudaFree(session_buf);
      session_buf = nullptr;
    }
    if (stream) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
    weights = strata::core::WeightTable{};
    weight_arena.reset();
    pack_dir.clear();
    max_context = 0;
    weight_bytes = 0;
    sess_bytes = 0;
  }

  ~Impl() { release(); }
#endif
};

StrataInProcessEngine::StrataInProcessEngine() : impl_(std::make_unique<Impl>()) {}

StrataInProcessEngine::~StrataInProcessEngine() {
  unload_pack();
}

bool StrataInProcessEngine::is_compiled_in() noexcept {
#ifdef FELSIC_HAS_INPROCESS_STRATA
  return true;
#else
  return false;
#endif
}

const char* StrataInProcessEngine::backend_name() noexcept {
#ifdef FELSIC_HAS_INPROCESS_STRATA
  return "strata_engine (in-process C++/CUDA, zero Python/HTTP)";
#else
  return "strata_engine (disabled; rebuild with -DFELSIC_BUILD_STRATA=ON)";
#endif
}

const char* StrataInProcessEngine::compiled_geometry() noexcept {
#ifdef FELSIC_HAS_INPROCESS_STRATA
  return strata::core::kGeometryName;
#else
  return "disabled";
#endif
}

int StrataInProcessEngine::device_count() noexcept {
#ifdef FELSIC_HAS_INPROCESS_STRATA
  return strata::core::device_count();
#else
  return 0;
#endif
}

std::vector<StrataDeviceSummary> StrataInProcessEngine::list_devices() {
  std::vector<StrataDeviceSummary> out;
#ifdef FELSIC_HAS_INPROCESS_STRATA
  const int n = strata::core::device_count();
  out.reserve(n > 0 ? static_cast<size_t>(n) : 0u);
  for (int i = 0; i < n; ++i) {
    StrataDeviceSummary s;
    s.ordinal = i;
    if (strata::core::device_summary(i, s.name, s.detail)) {
      out.push_back(std::move(s));
    }
  }
#endif
  return out;
}

bool StrataInProcessEngine::is_valid_pack_dir(const std::string& pack_dir) {
  if (pack_dir.empty()) return false;
  std::error_code ec;
  const std::filesystem::path p(pack_dir);
  return std::filesystem::exists(p, ec) && std::filesystem::is_directory(p, ec);
}

std::vector<StrataPackInfo> StrataInProcessEngine::discover_packs() {
  namespace fs = std::filesystem;
  std::vector<fs::path> roots;
  roots.emplace_back("packs");
#ifdef _WIN32
  roots.emplace_back(R"(D:\StrataModels\packs)");
  if (const char* local_app = std::getenv("LOCALAPPDATA"); local_app && *local_app != '\0') {
    roots.emplace_back(fs::path(local_app) / "Strata" / "packs");
  }
#else
  if (const char* home = std::getenv("HOME"); home && *home != '\0') {
    roots.emplace_back(fs::path(home) / ".strata" / "packs");
    roots.emplace_back(fs::path(home) / "StrataModels" / "packs");
  }
#endif

  std::vector<StrataPackInfo> found;
  std::unordered_set<std::string> seen;
  for (const auto& root : roots) {
    std::error_code ec;
    if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) continue;
    for (fs::directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
      const auto& entry = *it;
      std::error_code iec;
      if (!entry.is_directory(iec) || iec) continue;
      const fs::path p = entry.path();
      if (fs::is_regular_file(p / "index.txt", iec) && !iec &&
          fs::is_regular_file(p / "dense.bin", iec) && !iec) {
        std::error_code cec;
        const fs::path canon = fs::weakly_canonical(p, cec);
        const std::string key = cec ? p.string() : canon.string();
        if (!seen.insert(key).second) continue;
        StrataPackInfo info;
        info.id = p.filename().string();
        info.path = p.string();
        info.has_tokenizer = fs::is_directory(p / "tokenizer", iec) && !iec;
        found.push_back(std::move(info));
      }
    }
  }
  return found;
}

namespace {

std::string json_escape_local(const std::string& input) {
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
        if (c < 0x20u) {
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

std::string json_get_string_local(const std::string& body, const std::string& key) {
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
      if (after >= body.size() || body[after] != '"') return "";
      std::string out;
      for (size_t i = after + 1; i < body.size(); ++i) {
        const char c = body[i];
        if (c == '\\' && i + 1 < body.size()) {
          const char n = body[++i];
          switch (n) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            default: out.push_back(n); break;
          }
        } else if (c == '"') {
          return out;
        } else {
          out.push_back(c);
        }
      }
      return "";
    }
    pos = body.find(needle, after);
  }
  return "";
}

int json_get_int_local(const std::string& body, const std::string& key, int fallback) {
  const std::string needle = "\"" + key + "\"";
  const size_t pos = body.find(needle);
  if (pos == std::string::npos) return fallback;
  size_t after = pos + needle.size();
  while (after < body.size() && (body[after] == ' ' || body[after] == '\t' || body[after] == '\r' || body[after] == '\n')) {
    ++after;
  }
  if (after >= body.size() || body[after] != ':') return fallback;
  ++after;
  while (after < body.size() && (body[after] == ' ' || body[after] == '\t' || body[after] == '\r' || body[after] == '\n')) {
    ++after;
  }
  if (after >= body.size()) return fallback;
  char* end = nullptr;
  const long v = std::strtol(body.c_str() + after, &end, 10);
  if (end == body.c_str() + after) return fallback;
  return static_cast<int>(v);
}

} // namespace

std::vector<StrataInstallProfile> StrataInProcessEngine::discover_install_profiles() {
  namespace fs = std::filesystem;
  std::vector<fs::path> roots;
#ifdef _WIN32
  if (const char* local_app = std::getenv("LOCALAPPDATA"); local_app && *local_app != '\0') {
    roots.emplace_back(fs::path(local_app) / "Strata" / "install");
  }
#else
  if (const char* home = std::getenv("HOME"); home && *home != '\0') {
    roots.emplace_back(fs::path(home) / ".local" / "share" / "Strata" / "install");
    roots.emplace_back(fs::path(home) / ".strata" / "install");
  }
#endif

  std::vector<StrataInstallProfile> found;
  std::unordered_set<std::string> seen;
  constexpr uint64_t kMaxConfigBytes = 256ULL * 1024ULL;

  for (const auto& root : roots) {
    std::error_code ec;
    if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) continue;
    for (fs::directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
      const auto& entry = *it;
      std::error_code iec;
      if (!entry.is_regular_file(iec) || iec) continue;
      const fs::path p = entry.path();
      if (p.extension() != ".json") continue;
      const uint64_t fsz = fs::file_size(p, iec);
      if (iec || fsz == 0 || fsz > kMaxConfigBytes) continue;

      std::error_code cec;
      const fs::path canon = fs::weakly_canonical(p, cec);
      const std::string key = cec ? p.string() : canon.string();
      if (!seen.insert(key).second) continue;

      std::ifstream f(p, std::ios::binary);
      if (!f.is_open()) continue;
      std::string text(static_cast<size_t>(fsz), '\0');
      f.read(text.data(), static_cast<std::streamsize>(fsz));
      if (!f.good() && !f.eof()) continue;

      const std::string model_name = json_get_string_local(text, "model_name");
      if (model_name.empty()) continue;

      StrataInstallProfile prof;
      prof.id = model_name;
      prof.shape_title = json_get_string_local(text, "shape_title");
      if (prof.shape_title.empty()) prof.shape_title = model_name;
      prof.arch = json_get_string_local(text, "arch");
      const std::string exe = json_get_string_local(text, "exe");
      if (exe.rfind("component:", 0) == 0) {
        prof.engine_ref = exe;
      } else if (!exe.empty()) {
        prof.engine_ref = fs::path(exe).filename().string();
      }
      const int parsed_port = json_get_int_local(text, "port", 8080);
      prof.port = (parsed_port > 0 && parsed_port <= 65535) ? parsed_port : 8080;
      prof.has_vision = (text.find("\"vision\"") != std::string::npos);
      prof.has_mtp = (text.find("\"qwen4_mtp\"") != std::string::npos || text.find("--mtp") != std::string::npos);
      prof.has_dflash = (text.find("DFlash2") != std::string::npos || text.find("dflash") != std::string::npos);
      prof.config_path = p.string();
      found.push_back(std::move(prof));
    }
  }
  return found;
}

std::string StrataInProcessEngine::profiles_json() {
  const auto profiles = discover_install_profiles();
  std::ostringstream os;
  os << "{\"profiles\":[";
  for (size_t i = 0; i < profiles.size(); ++i) {
    const auto& p = profiles[i];
    if (i > 0) os << ",";
    os << "{\"id\":\"" << json_escape_local(p.id) << "\""
       << ",\"shape_title\":\"" << json_escape_local(p.shape_title) << "\""
       << ",\"arch\":\"" << json_escape_local(p.arch) << "\""
       << ",\"engine\":\"" << json_escape_local(p.engine_ref) << "\""
       << ",\"port\":" << p.port
       << ",\"has_vision\":" << (p.has_vision ? "true" : "false")
       << ",\"has_mtp\":" << (p.has_mtp ? "true" : "false")
       << ",\"has_dflash\":" << (p.has_dflash ? "true" : "false")
       << "}";
  }
  os << "]}";
  return os.str();
}

bool StrataInProcessEngine::set_primary_device(int ordinal, std::string& error) {
  if (ordinal < 0) {
    error = "invalid_gpu_ordinal";
    return false;
  }
#ifdef FELSIC_HAS_INPROCESS_STRATA
  std::lock_guard<std::mutex> lock(mutex_);
  if (impl_ && impl_->loaded) {
    error = "cannot_change_device_while_pack_loaded";
    return false;
  }
  const int count = strata::core::device_count();
  if (count <= 0 || ordinal >= count) {
    error = "gpu_ordinal_out_of_range";
    return false;
  }
  strata::core::set_primary_device(ordinal);
  primary_device_ = strata::core::primary_device();
  return true;
#else
  error = "inprocess_strata_not_compiled";
  return false;
#endif
}

int StrataInProcessEngine::primary_device() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
#ifdef FELSIC_HAS_INPROCESS_STRATA
  return strata::core::primary_device();
#else
  return primary_device_;
#endif
}

bool StrataInProcessEngine::load_pack(const std::string& pack_dir, int64_t max_context, std::string& error) {
  if (!is_valid_pack_dir(pack_dir)) {
    error = "invalid_pack_dir";
    return false;
  }
  if (max_context <= 0 || max_context > 131072) {
    error = "invalid_max_context";
    return false;
  }
#ifdef FELSIC_HAS_INPROCESS_STRATA
  std::lock_guard<std::mutex> lock(mutex_);
  impl_->release();

  const int dev = strata::core::primary_device();
  if (cudaSetDevice(dev) != cudaSuccess) {
    error = "cuda_set_device_failed";
    return false;
  }
  impl_->gpu_ordinal = dev;

  std::set<std::string> skip;
  std::string serr;
  if (!strata::core::WeightTable::index_shape_only(pack_dir, skip, serr)) {
    error = serr.empty() ? "index_shape_only_failed" : serr;
    return false;
  }

  uint64_t pool_bytes = 0;
  if (!strata::core::WeightTable::pool_bytes(pack_dir, pool_bytes, error, skip.empty() ? nullptr : &skip)) {
    return false;
  }

  try {
    impl_->weight_arena = std::make_unique<strata::core::DeviceArena>(pool_bytes, dev);
  } catch (const std::exception& ex) {
    error = std::string("weight_arena_alloc_failed:") + ex.what();
    impl_->release();
    return false;
  }

  if (!impl_->weights.load(pack_dir, impl_->weight_arena->base(), impl_->weight_arena->capacity(),
                           error, skip.empty() ? nullptr : &skip)) {
    impl_->release();
    return false;
  }

  const auto& g = impl_->geom;
  const uint64_t sbytes = strata::core::session_bytes(g, max_context, g.n_expert_used);
  if (sbytes == 0 || cudaMalloc(&impl_->session_buf, static_cast<size_t>(sbytes)) != cudaSuccess) {
    error = "session_vram_alloc_failed";
    impl_->release();
    return false;
  }

  const size_t parts_bytes = static_cast<size_t>(g.n_expert_used) * static_cast<size_t>(g.n_embd) * sizeof(float);
  if (cudaMalloc(&impl_->parts_scratch, parts_bytes) != cudaSuccess ||
      cudaMemset(impl_->parts_scratch, 0, parts_bytes) != cudaSuccess) {
    error = "parts_scratch_alloc_failed";
    impl_->release();
    return false;
  }

  if (cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking) != cudaSuccess) {
    error = "cuda_stream_create_failed";
    impl_->release();
    return false;
  }

  const uint64_t used = strata::core::session_init(g, max_context, g.n_expert_used,
                                                   impl_->session_buf, impl_->session);
  if (used == 0 || used > sbytes) {
    error = "session_init_failed";
    impl_->release();
    return false;
  }
  impl_->session_initialized = true;

  strata::core::session_zero(impl_->session, g, nullptr, impl_->stream);
  if (cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
    error = "session_zero_sync_failed";
    impl_->release();
    return false;
  }

  impl_->pack_dir = pack_dir;
  impl_->max_context = max_context;
  impl_->weight_bytes = pool_bytes;
  impl_->sess_bytes = sbytes;
  impl_->loaded = true;
  return true;
#else
  (void)max_context;
  error = "inprocess_strata_not_compiled";
  return false;
#endif
}

void StrataInProcessEngine::unload_pack() noexcept {
#ifdef FELSIC_HAS_INPROCESS_STRATA
  std::lock_guard<std::mutex> lock(mutex_);
  if (impl_) impl_->release();
#endif
}

bool StrataInProcessEngine::is_pack_loaded() const noexcept {
#ifdef FELSIC_HAS_INPROCESS_STRATA
  std::lock_guard<std::mutex> lock(mutex_);
  return impl_ && impl_->loaded;
#else
  return false;
#endif
}

StrataSessionInfo StrataInProcessEngine::session_info() const {
  StrataSessionInfo info;
  info.geometry = compiled_geometry();
#ifdef FELSIC_HAS_INPROCESS_STRATA
  std::lock_guard<std::mutex> lock(mutex_);
  if (impl_ && impl_->loaded) {
    info.loaded = true;
    info.pack_dir = impl_->pack_dir;
    info.gpu_ordinal = impl_->gpu_ordinal;
    info.max_context = impl_->max_context;
    info.weight_arena_bytes = impl_->weight_bytes;
    info.session_bytes = impl_->sess_bytes;
    info.tensor_count = impl_->weights.all().size();
  }
#endif
  return info;
}

bool StrataInProcessEngine::step_token(int64_t pos, int32_t pos_base, const float* d_parts, std::string& error) {
#ifdef FELSIC_HAS_INPROCESS_STRATA
  std::lock_guard<std::mutex> lock(mutex_);
  if (!impl_ || !impl_->loaded) {
    error = "pack_not_loaded";
    return false;
  }
  if (cudaSetDevice(impl_->gpu_ordinal) != cudaSuccess) {
    error = "cuda_set_device_failed";
    return false;
  }
  const float* parts = d_parts ? d_parts : reinterpret_cast<const float*>(impl_->parts_scratch);
  const bool ok = strata::core::session_token(impl_->weights, impl_->geom, pos, pos_base,
                                              impl_->session, parts, impl_->stream,
                                              /*sync_every_layer=*/false, error);
  if (!ok) return false;
  if (cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
    error = "session_token_sync_failed";
    return false;
  }
  return true;
#else
  (void)pos;
  (void)pos_base;
  (void)d_parts;
  error = "inprocess_strata_not_compiled";
  return false;
#endif
}

std::string StrataInProcessEngine::status_json() const {
  int dev = 0;
  bool loaded = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
#ifdef FELSIC_HAS_INPROCESS_STRATA
    dev = strata::core::primary_device();
    loaded = impl_ && impl_->loaded;
#else
    dev = primary_device_;
#endif
  }
  std::ostringstream os;
  os << "{\"in_process\":" << (is_compiled_in() ? "true" : "false")
     << ",\"backend\":\"" << backend_name() << "\""
     << ",\"geometry\":\"" << compiled_geometry() << "\""
     << ",\"pack_loaded\":" << (loaded ? "true" : "false")
     << ",\"device_count\":" << device_count()
     << ",\"primary_device\":" << dev
     << "}";
  return os.str();
}

} // namespace felsic::llm
