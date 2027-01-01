// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>

namespace felsic::omni {

// Exact architecture constants verified directly from:
//   Agnes-3.1-Flash-NumaroQ-IQ4_XS-00001-of-00002.gguf
//   Agnes-3.1-Flash-NumaroQ-IQ4_XS-00002-of-00002.gguf
struct Agnes31Config {
  static constexpr const char* kModelRepo = "Numaro/Agnes-3.1-Flash-NumaroQ-GGUF";
  static constexpr const char* kArchitecture = "qwen4exp";

  // Backbone geometry (48 trunk layers + 1 MTP layer at blk.48)
  static constexpr uint32_t kTotalBlocks = 49;
  static constexpr uint32_t kTrunkLayers = 48;
  static constexpr uint32_t kMtpLayerIndex = 48;
  static constexpr uint32_t kFullAttnPeriod = 4; // Full attention at blk.3, 7, 11, ..., 47

  static constexpr uint32_t kHiddenSize = 2048;
  static constexpr uint32_t kVocabSize = 248320;
  static constexpr uint32_t kContextLength = 1048576;
  static constexpr float kRmsEps = 1e-6f;
  static constexpr float kRopeFreqBase = 10000000.0f;
  static constexpr uint32_t kRopeDimCount = 64;
  static constexpr uint32_t kMropeSection0 = 11;
  static constexpr uint32_t kMropeSection1 = 11;
  static constexpr uint32_t kMropeSection2 = 10;

  // Full attention (every 4th layer) + sparse indexer
  static constexpr uint32_t kNumAttnHeads = 16;
  static constexpr uint32_t kNumKvHeads = 2;
  static constexpr uint32_t kHeadDim = 256;
  static constexpr uint32_t kIndexerHeads = 4;
  static constexpr uint32_t kIndexerKeyDim = 128;
  static constexpr uint32_t kIndexerTopK = 2048;

  // Linear attention / GDN (3 out of every 4 layers)
  static constexpr uint32_t kSsmConvKernel = 4;
  static constexpr uint32_t kSsmStateSize = 128;
  static constexpr uint32_t kSsmGroupCount = 16;
  static constexpr uint32_t kSsmTimeStepRank = 32;
  static constexpr uint32_t kSsmInnerSize = 4096;

  // Hyper-Connections (HC) residual stream: 4 * 2048 = 8192
  static constexpr uint32_t kHcCount = 4;
  static constexpr uint32_t kHcLowRank = 256;
  static constexpr uint32_t kHcWidth = kHcCount * kHiddenSize; // 8192

  // Sparse MoE (256 routed experts + 1 shared expert)
  static constexpr uint32_t kNumExperts = 256;
  static constexpr uint32_t kNumExpertsPerTok = 8;
  static constexpr uint32_t kExpertIntermediate = 512;
  static constexpr uint32_t kSharedExpertIntermediate = 512;

  // Per-Layer N-Gram Embedding (PLE, shard 2, Q4_0)
  static constexpr uint32_t kPleLayerIndex = 1;
  static constexpr uint32_t kPleNgramSize = 3;
  static constexpr uint32_t kPleHeadsPerNgram = 8;
  static constexpr uint32_t kPleConvKernel = 4;
  static constexpr uint32_t kPleDim = 128;
  static constexpr uint64_t kPleTableRows = 160003584ULL;
  static constexpr uint32_t kPleEosTokenId = 248044u;
  static constexpr uint32_t kPleImageTokenId = 248056u;

  // Special tokens
  static constexpr uint32_t kEosTokenId = 248046u;
  static constexpr uint32_t kPadTokenId = 248044u;

  static constexpr bool is_full_attention_layer(uint32_t layer_idx) noexcept {
    return layer_idx == kMtpLayerIndex || ((layer_idx + 1u) % kFullAttnPeriod) == 0u;
  }
};

} // namespace felsic::omni
