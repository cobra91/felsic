// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace felsic::video {

struct H3AudioVaeAudit {
  bool ok = false;
  std::string error;
  uint32_t tensor_count = 0;
  uint32_t num_ups = 0;
  bool has_dec_in_proj = false;
  bool has_conv_pre = false;
  bool has_conv_post = false;
};

H3AudioVaeAudit audit_h3_audio_vae_safetensors(const std::string& path);

// Writes a mono 16-bit PCM WAV file from float32 samples clamped to [-1, 1].
bool write_wav_mono_pcm16(const std::string& path,
                          const float* samples,
                          size_t num_samples,
                          uint32_t sample_rate = 24000u) noexcept;

} // namespace felsic::video
