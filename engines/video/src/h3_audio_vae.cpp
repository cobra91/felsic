// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/video/h3_audio_vae.hpp"

#include "felsic/image/safetensors_reader.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>

namespace felsic::video {

namespace {

void write_u16_le(std::ofstream& f, uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); }
void write_u32_le(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_i16_le(std::ofstream& f, int16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); }

} // namespace

H3AudioVaeAudit audit_h3_audio_vae_safetensors(const std::string& path) {
  H3AudioVaeAudit out;
  const auto sum = image::inspect_safetensors_header(path);
  if (!sum.ok) {
    out.error = sum.error;
    return out;
  }
  out.tensor_count = static_cast<uint32_t>(sum.tensors.size());
  constexpr std::string_view kUpsPrefix = "decoder.ups.";
  for (const auto& t : sum.tensors) {
    if (t.name == "dec_in_proj.weight" && t.dtype == "F32") out.has_dec_in_proj = true;
    else if (t.name == "decoder.conv_pre.weight" && t.dtype == "F32") out.has_conv_pre = true;
    else if (t.name == "decoder.conv_post.weight" && t.dtype == "F32") out.has_conv_post = true;
    else if (t.name.rfind(kUpsPrefix.data(), 0) == 0) {
      const size_t dot = t.name.find('.', kUpsPrefix.size());
      if (dot != std::string::npos && dot > kUpsPrefix.size()) {
        uint32_t idx = 0;
        const char* b = t.name.data() + kUpsPrefix.size();
        const char* e = t.name.data() + dot;
        const auto res = std::from_chars(b, e, idx);
        if (res.ec == std::errc() && res.ptr == e && idx < 64u) {
          if (idx + 1u > out.num_ups) out.num_ups = idx + 1u;
        }
      }
    }
  }
  if (!out.has_dec_in_proj || !out.has_conv_pre || !out.has_conv_post || out.num_ups == 0) {
    out.error = "incomplete_h3_audio_vae";
    return out;
  }
  out.ok = true;
  return out;
}

bool write_wav_mono_pcm16(const std::string& path,
                          const float* samples,
                          size_t num_samples,
                          uint32_t sample_rate) noexcept {
  if (!samples || num_samples == 0 || sample_rate == 0) return false;
  if (num_samples > (std::numeric_limits<uint32_t>::max() - 36u) / 2u) return false;
  try {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) return false;
    const uint32_t data_bytes = static_cast<uint32_t>(num_samples * 2u);
    const uint32_t byte_rate = sample_rate * 2u;
    f.write("RIFF", 4);
    write_u32_le(f, 36u + data_bytes);
    f.write("WAVE", 4);
    f.write("fmt ", 4);
    write_u32_le(f, 16u);
    write_u16_le(f, 1u); // PCM
    write_u16_le(f, 1u); // mono
    write_u32_le(f, sample_rate);
    write_u32_le(f, byte_rate);
    write_u16_le(f, 2u); // block align
    write_u16_le(f, 16u); // bits per sample
    f.write("data", 4);
    write_u32_le(f, data_bytes);
    for (size_t i = 0; i < num_samples; ++i) {
      const float s = std::isfinite(samples[i]) ? std::clamp(samples[i], -1.0f, 1.0f) : 0.0f;
      write_i16_le(f, static_cast<int16_t>(std::lround(s * 32767.0f)));
    }
    return f.good();
  } catch (...) {
    return false;
  }
}

} // namespace felsic::video
