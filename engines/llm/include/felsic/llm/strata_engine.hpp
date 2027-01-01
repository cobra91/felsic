// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <mutex>
#include <string>
#include <vector>

namespace felsic::llm {

struct StrataDeviceSummary {
  int ordinal = -1;
  std::string name;
  std::string detail;
};

struct StrataPackInfo {
  std::string id;
  std::string path;
  bool has_tokenizer = false;
};

// Direct in-process C++ bridge to strata_engine (MIT, zero Python/TUI/HTTP server).
// Enabled when built with -DFELSIC_BUILD_STRATA=ON.
class StrataInProcessEngine {
public:
  StrataInProcessEngine() = default;

  // Returns true when strata_engine was statically linked into this binary.
  static bool is_compiled_in() noexcept;
  static const char* backend_name() noexcept;

  // Queries devices directly via strata::core (no external process).
  static int device_count() noexcept;
  static std::vector<StrataDeviceSummary> list_devices();

  // Checks if a Strata pack directory looks valid on disk.
  static bool is_valid_pack_dir(const std::string& pack_dir);

  // Scans common local directories (D:\StrataModels\packs, ~/.strata/packs, packs/)
  // for prepared Strata packs containing index.txt + dense.bin.
  static std::vector<StrataPackInfo> discover_packs();

  // Sets the primary CUDA ordinal for Strata before initializing a session.
  // Safe to call concurrently; call before creating any Strata context.
  bool set_primary_device(int ordinal, std::string& error);
  int primary_device() const noexcept;

  std::string status_json() const;

private:
  mutable std::mutex mutex_;
  int primary_device_ = 0;
};

} // namespace felsic::llm
