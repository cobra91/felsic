// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>

namespace felsic::video {

// Verified architectural constants inspected from local MiniMax-H3 GGUF & SafeTensors files.
struct H3Config {
  // Main DiT (50-block hyvid image / ltx2 video)
  static constexpr uint32_t kHiddenSize = 5376;
  static constexpr uint32_t kNumHeads = 56;       // 56 * 128 = 7168 (qkv_proj out = 21504 = 3 * 7168)
  static constexpr uint32_t kHeadDim = 128;
  static constexpr uint32_t kMlpHidden = 14336;   // fc1 out = 28672 = 2 * 14336 (SwiGLU)
  static constexpr uint32_t kConditionDim = 5120; // Qwen3-VL-32B embedding_length
  static constexpr uint32_t kAdalnInDim = 8;
  static constexpr uint32_t kAdalnTableLen = 1025;
  static constexpr uint32_t kAdalnProjOut = 96768; // 18 * 5376
  static constexpr uint32_t kTokenRefinerBlocks = 2;
  static constexpr uint32_t kRopeInvFreqLen = 16;

  // Patch projections
  static constexpr uint32_t kVideoPatchDim = 96;
  static constexpr uint32_t kImageFinalOutDim = 576;
  static constexpr uint32_t kAudioPatchDim = 32;

  // ViT-VAE decoders (FP16 SafeTensors)
  static constexpr uint32_t kImageVaeDim = 1024;
  static constexpr uint32_t kImageVaeProjOut = 768;   // 16 * 16 * 3
  static constexpr uint32_t kVideoVaeDim = 2048;
  static constexpr uint32_t kVideoVaeProjOut = 3072;  // 4 * 16 * 16 * 3
  static constexpr uint32_t kVideoVaeLatentCh = 24;

  // Video timing
  static constexpr uint32_t kNativeFps = 24;
  static constexpr uint32_t kFrames5s = 121;          // 121 frames @ 24 fps = 5.0417 s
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
