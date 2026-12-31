// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace felsic::omni {

struct GgufTensorInfo {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t ggml_type = 0;
  uint64_t offset = 0;
};

struct GgufSummary {
  bool ok = false;
  std::string error;
  uint32_t version = 0;
  uint64_t tensor_count = 0;
  uint64_t metadata_kv_count = 0;
  std::string architecture;
  std::vector<GgufTensorInfo> tensors;
};

// Lightweight zero-dependency GGUF v2/v3 header & tensor-directory reader (Windows & Linux).
GgufSummary inspect_gguf_header(const std::string& path, bool load_tensors = true);

} // namespace felsic::omni
