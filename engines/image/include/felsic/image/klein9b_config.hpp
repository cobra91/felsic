// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>

namespace felsic::image {

// Exact geometry and wire-format constants audited from local Klein 9B files:
//   - flux-2-klein-9b-Q4_0.gguf (5.23 GiB, 201 tensors: Q4_0=112, BF16=89)
//   - flux2-klein-9b-uncensored-q4_k_m.gguf (4.68 GiB, arch=qwen3, 399 tensors: F32=145, Q4_K=217, Q6_K=37)
//   - ae.safetensors (251 tensors: F32=250, I64=1)
struct Klein9BConfig {
  static constexpr uint32_t kDoubleBlocks = 8;
  static constexpr uint32_t kSingleBlocks = 24;
  static constexpr uint32_t kHiddenSize = 4096;
  static constexpr uint32_t kNumHeads = 32;
  static constexpr uint32_t kHeadDim = 128;       // 32 * 128 = 4096
  static constexpr uint32_t kQkvDim = 12288;      // 3 * 4096
  static constexpr uint32_t kMlpHidden = 12288;   // SwiGLU intermediate
  static constexpr uint32_t kMlpGateUp = 24576;   // 2 * 12288
  static constexpr uint32_t kImgInDim = 128;      // 32 latent channels * 2x2 patchify
  static constexpr uint32_t kTxtInDim = 12288;    // 3 * 4096 concatenated Qwen3 hidden layers
  static constexpr uint32_t kTimeInDim = 256;
  static constexpr uint32_t kVaeChannels = 32;
  static constexpr uint32_t kVaeOutChannels = 3;

  // Audited file sizes (bytes)
  static constexpr uint64_t kDitQ40Bytes = 5616208032ULL;  // ~5.23 GiB
  static constexpr uint64_t kTeQ4KmBytes = 5027783648ULL;  // ~4.68 GiB
  static constexpr uint64_t kVaeF32Bytes = 336211292ULL;   // ~0.31 GiB
};

} // namespace felsic::image
