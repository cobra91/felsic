// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <memory>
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

struct StrataInstallProfile {
  std::string id;           // e.g. qwen4-35b-a3b-gsq-rco-q4_k_s
  std::string shape_title;  // e.g. Qwen Qwen4-35B-A3B
  std::string arch;         // e.g. qwen4exp_q4_lite
  std::string engine_ref;   // e.g. component:strata-q4-lite (never exposes absolute paths)
  int port = 8080;
  bool has_vision = false;
  bool has_mtp = false;
  bool has_dflash = false;
  std::string config_path;  // Local path for server-side launch only (omitted from public JSON)
};

struct StrataSessionInfo {
  bool loaded = false;
  std::string pack_dir;
  std::string geometry;
  int gpu_ordinal = 0;
  int64_t max_context = 0;
  uint64_t weight_arena_bytes = 0;
  uint64_t session_bytes = 0;
  size_t tensor_count = 0;
};

// Direct in-process C++ bridge to strata_engine (MIT, zero Python/TUI/HTTP server).
// Enabled when built with -DFELSIC_BUILD_STRATA=ON.
class StrataInProcessEngine {
public:
  StrataInProcessEngine();
  ~StrataInProcessEngine();

  StrataInProcessEngine(const StrataInProcessEngine&) = delete;
  StrataInProcessEngine& operator=(const StrataInProcessEngine&) = delete;

  // Returns true when strata_engine was statically linked into this binary.
  static bool is_compiled_in() noexcept;
  static const char* backend_name() noexcept;
  static const char* compiled_geometry() noexcept;

  // Queries devices directly via strata::core (no external process).
  static int device_count() noexcept;
  static std::vector<StrataDeviceSummary> list_devices();

  // Checks if a Strata pack directory looks valid on disk.
  static bool is_valid_pack_dir(const std::string& pack_dir);

  // Scans common local directories (D:\StrataModels\packs, ~/.strata/packs, packs/)
  // for prepared Strata packs containing index.txt + dense.bin.
  static std::vector<StrataPackInfo> discover_packs();

  // Scans %LOCALAPPDATA%\Strata\install (Windows) or ~/.local/share/Strata/install
  // / ~/.strata/install (Linux) for Strata model profile JSON configs.
  static std::vector<StrataInstallProfile> discover_install_profiles();

  // Safe public JSON summary of discovered Strata profiles (no absolute paths leaked).
  static std::string profiles_json();

  // Sets the primary CUDA ordinal for Strata before initializing a session.
  // Safe to call concurrently; call before creating any Strata context.
  bool set_primary_device(int ordinal, std::string& error);
  int primary_device() const noexcept;

  // Loads a prepared Strata pack into VRAM and initializes a real SessionState
  // via strata::core::WeightTable::load + session_init + session_zero.
  bool load_pack(const std::string& pack_dir, int64_t max_context, std::string& error);
  void unload_pack() noexcept;
  bool is_pack_loaded() const noexcept;
  StrataSessionInfo session_info() const;

  // Runs one full transformer forward pass across all layers using strata::core::session_token.
  // d_parts must be a device buffer of shape (n_expert_used, n_embd) float32 (or nullptr to use zeroed scratch).
  bool step_token(int64_t pos, int32_t pos_base, const float* d_parts, std::string& error);

  std::string status_json() const;

private:
  struct Impl;
  mutable std::mutex mutex_;
  int primary_device_ = 0;
  std::unique_ptr<Impl> impl_;
};

} // namespace felsic::llm
