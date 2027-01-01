// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>

namespace felsic::video {

// Verified architectural constants inspected from local MiniMax-H3 GGUF & SafeTensors files.
struct H3Config {
  static constexpr uint32_t kHiddenSize = 5376;
  static constexpr uint32_t kHeadDim = 128;
  static constexpr uint32_t kMlpHidden = 14336;
  static constexpr uint32_t kVideoPatchDim = 96;
  static constexpr uint32_t kAudioPatchDim = 32;
  static constexpr uint32_t kDefaultFps = 16;
  static constexpr uint32_t kDefault5sFrames = 81; // 4*20 + 1 frames @ 16 fps = 5.0625 s
};

struct H3GgufAudit {
  bool ok = false;
  std::string error;
  std::string architecture;
  uint32_t version = 0;
  uint64_t tensor_count = 0;
  uint64_t kv_count = 0;
  uint64_t block_count = 0;
  bool has_video_patch_proj = false;
  bool has_audio_patch_proj = false;
  bool has_adaln_t_table = false;
  bool has_token_refiner = false;
};

// Lightweight zero-dependency GGUF header auditor for MiniMax-H3 image & video models.
H3GgufAudit audit_h3_gguf(const std::string& path);

} // namespace felsic::video
