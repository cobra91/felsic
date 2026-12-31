// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>

namespace felsic::omni {

// Exact architecture constants verified from openbmb/MiniCPM-o-5_5/config.json.
struct MiniCpmO55Config {
  static constexpr const char* kModelRepo = "openbmb/MiniCPM-o-5_5";
  static constexpr const char* kGgufRepo = "openbmb/MiniCPM-o-5_5-gguf";
  static constexpr const char* kTextModelType = "qwen3_5_moe_text";

  // Backbone geometry
  static constexpr uint32_t kNumLayers = 40;
  static constexpr uint32_t kNumLinearAttnLayers = 30; // GDN / linear_attention (3 out of every 4)
  static constexpr uint32_t kNumFullAttnLayers = 10;   // full_attention (layers 3, 7, 11, ..., 39)
  static constexpr uint32_t kFullAttnPeriod = 4;

  static constexpr uint32_t kHiddenSize = 2048;
  static constexpr uint32_t kVocabSize = 248168;
  static constexpr uint32_t kMaxPosEmbeddings = 262144;

  // Full attention
  static constexpr uint32_t kNumAttnHeads = 16;
  static constexpr uint32_t kNumKvHeads = 2;
  static constexpr uint32_t kHeadDim = 256;
  static constexpr float kPartialRotaryFactor = 0.25f;
  static constexpr uint32_t kMropeSection0 = 11;
  static constexpr uint32_t kMropeSection1 = 11;
  static constexpr uint32_t kMropeSection2 = 10;

  // Linear attention (GDN)
  static constexpr uint32_t kLinearConvKernelDim = 4;
  static constexpr uint32_t kLinearKeyHeadDim = 128;
  static constexpr uint32_t kLinearValueHeadDim = 128;
  static constexpr uint32_t kLinearNumKeyHeads = 16;
  static constexpr uint32_t kLinearNumValueHeads = 32;

  // Sparse MoE
  static constexpr uint32_t kNumExperts = 256;
  static constexpr uint32_t kNumExpertsPerTok = 8;
  static constexpr uint32_t kMoeIntermediateSize = 512;
  static constexpr uint32_t kSharedExpertIntermediateSize = 512;
  static constexpr uint32_t kMtpLayers = 1;

  // Omni-modal sidecars
  static constexpr uint32_t kVisionLayers = 27;
  static constexpr uint32_t kVisionHiddenSize = 1152;
  static constexpr uint32_t kVisionPatchSize = 14;
  static constexpr uint32_t kVisionQueryNum = 64;

  static constexpr uint32_t kAudioLayers = 24;
  static constexpr uint32_t kAudioDim = 1024;
  static constexpr uint32_t kAudioMelBins = 80;

  static constexpr uint32_t kTtsLayers = 20;
  static constexpr uint32_t kTtsHiddenSize = 768;
  static constexpr uint32_t kTtsSampleRate = 16000;

  // Verified HF GGUF byte sizes (openbmb/MiniCPM-o-5_5-gguf)
  static constexpr uint64_t kMixQ3Bytes = 15504013792ULL;   // ~14.44 GiB
  static constexpr uint64_t kQ4KMBytes = 21166323776ULL;    // ~19.71 GiB
  static constexpr uint64_t kQ80Bytes = 36902474176ULL;     // ~34.37 GiB
  static constexpr uint64_t kAudioF16Bytes = 630791392ULL;  // ~0.59 GiB
  static constexpr uint64_t kVisionF16Bytes = 1106898496ULL;// ~1.03 GiB
  static constexpr uint64_t kTtsF16Bytes = 841529696ULL;    // tts + projector (~0.78 GiB)
  static constexpr uint64_t kToken2WavBytes = 917944256ULL; // 5 files (~0.86 GiB)
  static constexpr uint64_t kAllSidecarsBytes =
      kAudioF16Bytes + kVisionF16Bytes + kTtsF16Bytes + kToken2WavBytes;

  static constexpr bool is_full_attention_layer(uint32_t layer_idx) noexcept {
    return (layer_idx + 1) % kFullAttnPeriod == 0;
  }
};

} // namespace felsic::omni
