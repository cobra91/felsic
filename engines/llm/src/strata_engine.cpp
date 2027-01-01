// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/llm/strata_engine.hpp"

#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <unordered_set>

#ifdef FELSIC_HAS_INPROCESS_STRATA
#include "strata/core/device.hpp"
#endif

namespace felsic::llm {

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

bool StrataInProcessEngine::set_primary_device(int ordinal, std::string& error) {
  if (ordinal < 0) {
    error = "invalid_gpu_ordinal";
    return false;
  }
#ifdef FELSIC_HAS_INPROCESS_STRATA
  std::lock_guard<std::mutex> lock(mutex_);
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

std::string StrataInProcessEngine::status_json() const {
  const int dev = primary_device();
  std::ostringstream os;
  os << "{\"in_process\":" << (is_compiled_in() ? "true" : "false")
     << ",\"backend\":\"" << backend_name() << "\""
     << ",\"device_count\":" << device_count()
     << ",\"primary_device\":" << dev
     << "}";
  return os.str();
}

} // namespace felsic::llm
