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
                          uint32_t sample_rate = 32000u) noexcept;

// Writes an interleaved stereo 16-bit PCM WAV file from planar left/right float32 waveforms.
bool write_wav_stereo_pcm16(const std::string& path,
                            const float* left,
                            const float* right,
                            size_t num_samples,
                            uint32_t sample_rate = 32000u) noexcept;

// Native BigVGAN 32 kHz stereo decoder for minimax_h3_audio_vae_fp32.safetensors.
// Input: normalized latents [ch * T, 32] channel-major (ch0 t0..T-1, ch1 t0..T-1).
// Output: planar stereo waveforms out_left, out_right of length T * 800 samples at 32 kHz.
bool decode_h3_audio_vae_f32(const std::string& safetensors_path,
                             const float* latents_packed,
                             uint32_t latent_t,
                             std::vector<float>& out_left,
                             std::vector<float>& out_right,
                             std::string& error);

} // namespace felsic::video
