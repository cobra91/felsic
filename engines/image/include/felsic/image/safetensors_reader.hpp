// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace felsic::image {

struct SafeTensorInfo {
  std::string name;
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t data_begin = 0; // Byte offset relative to start of data section
  uint64_t data_end = 0;
};

struct SafeTensorsSummary {
  bool ok = false;
  std::string error;
  uint64_t header_bytes = 0;
  uint64_t data_offset = 0; // Absolute file offset where tensor payload begins (8 + header_bytes)
  std::vector<SafeTensorInfo> tensors;
};

// Lightweight zero-dependency SafeTensors header reader (Windows & Linux) for ae.safetensors VAE.
SafeTensorsSummary inspect_safetensors_header(const std::string& path);

} // namespace felsic::image
