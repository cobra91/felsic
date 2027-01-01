// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/video/h3_audio_vae.hpp"

#include "felsic/image/safetensors_reader.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace felsic::video {

namespace {

template <typename Fn>
void parallel_for_u32(uint32_t count, Fn&& fn) {
  const uint32_t hw = std::max(1u, std::min<uint32_t>(16u, std::thread::hardware_concurrency()));
  if (count <= 2u || hw <= 1u) {
    for (uint32_t i = 0; i < count; ++i) fn(i);
    return;
  }
  const uint32_t nth = std::min(hw, count);
  std::vector<std::thread> workers;
  workers.reserve(nth);
  std::mutex err_mu;
  std::exception_ptr first_err;
  auto join_all = [&]() {
    for (auto& w : workers) {
      if (w.joinable()) w.join();
    }
  };
  try {
    for (uint32_t tid = 0; tid < nth; ++tid) {
      workers.emplace_back([tid, nth, count, &fn, &err_mu, &first_err]() {
        try {
          for (uint32_t i = tid; i < count; i += nth) fn(i);
        } catch (...) {
          std::lock_guard<std::mutex> lk(err_mu);
          if (!first_err) first_err = std::current_exception();
        }
      });
    }
  } catch (...) {
    join_all();
    throw;
  }
  join_all();
  if (first_err) std::rethrow_exception(first_err);
}

void write_u16_le(std::ofstream& f, uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); }
void write_u32_le(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_i16_le(std::ofstream& f, int16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); }

struct TensorBuf {
  std::vector<float> data;
  std::vector<uint64_t> shape;
};

bool load_f32_tensor(std::ifstream& f, uint64_t data_offset,
                     const std::unordered_map<std::string, const image::SafeTensorInfo*>& map,
                     const std::string& name, size_t expected_elems, TensorBuf& out, std::string& err) {
  const auto it = map.find(name);
  if (it == map.end() || it->second->dtype != "F32") {
    err = "h3_audio_vae_missing_or_non_f32:" + name;
    return false;
  }
  if (it->second->data_end <= it->second->data_begin) {
    err = "h3_audio_vae_bad_range:" + name;
    return false;
  }
  const uint64_t bytes = it->second->data_end - it->second->data_begin;
  if (bytes == 0 || (bytes % 4u) != 0u) {
    err = "h3_audio_vae_bad_size:" + name;
    return false;
  }
  const uint64_t elems = bytes / 4u;
  if (expected_elems > 0u && elems != expected_elems) {
    err = "h3_audio_vae_shape_mismatch:" + name;
    return false;
  }
  out.data.resize(static_cast<size_t>(elems));
  out.shape = it->second->shape;
  f.seekg(static_cast<std::streamoff>(data_offset + it->second->data_begin), std::ios::beg);
  f.read(reinterpret_cast<char*>(out.data.data()), static_cast<std::streamsize>(bytes));
  if (!f.good()) {
    err = "h3_audio_vae_short_read:" + name;
    return false;
  }
  return true;
}

// [C, T] conv1d with optional bias, dilation, symmetric pad.
std::vector<float> conv1d_f32(const std::vector<float>& x, uint32_t C_in, uint32_t T,
                              const std::vector<float>& w, const std::vector<float>* b,
                              uint32_t C_out, uint32_t K, uint32_t dilation, uint32_t pad) {
  std::vector<float> y(static_cast<size_t>(C_out) * T, 0.0f);
  parallel_for_u32(C_out, [&](uint32_t oc) {
    const float bias = b ? (*b)[oc] : 0.0f;
    float* yo = y.data() + static_cast<size_t>(oc) * T;
    for (uint32_t t = 0; t < T; ++t) yo[t] = bias;
    for (uint32_t ic = 0; ic < C_in; ++ic) {
      const float* xi = x.data() + static_cast<size_t>(ic) * T;
      const float* wi = w.data() + (static_cast<size_t>(oc) * C_in + ic) * K;
      for (uint32_t k = 0; k < K; ++k) {
        const float wk = wi[k];
        const int64_t offset = static_cast<int64_t>(k) * dilation - static_cast<int64_t>(pad);
        for (uint32_t t = 0; t < T; ++t) {
          const int64_t ti = static_cast<int64_t>(t) + offset;
          if (ti >= 0 && ti < static_cast<int64_t>(T)) yo[t] += wk * xi[static_cast<size_t>(ti)];
        }
      }
    }
  });
  return y;
}

// [C_in, T_in] conv_transpose1d with weight [C_in, C_out, K], stride u, pad=(K-u)/2.
std::vector<float> conv_transpose1d_f32(const std::vector<float>& x, uint32_t C_in, uint32_t T_in,
                                        const std::vector<float>& w, const std::vector<float>* b,
                                        uint32_t C_out, uint32_t K, uint32_t stride, uint32_t pad,
                                        uint32_t& out_T) {
  out_T = (T_in - 1u) * stride + K - 2u * pad;
  std::vector<float> y(static_cast<size_t>(C_out) * out_T, 0.0f);
  parallel_for_u32(C_out, [&](uint32_t oc) {
    float* yo = y.data() + static_cast<size_t>(oc) * out_T;
    if (b) std::fill(yo, yo + out_T, (*b)[oc]);
    for (uint32_t ic = 0; ic < C_in; ++ic) {
      const float* xi = x.data() + static_cast<size_t>(ic) * T_in;
      const float* wi = w.data() + (static_cast<size_t>(ic) * C_out + oc) * K;
      for (uint32_t t = 0; t < T_in; ++t) {
        const float xv = xi[t];
        const int64_t base = static_cast<int64_t>(t) * stride - static_cast<int64_t>(pad);
        for (uint32_t k = 0; k < K; ++k) {
          const int64_t to = base + static_cast<int64_t>(k);
          if (to >= 0 && to < static_cast<int64_t>(out_T)) {
            yo[static_cast<size_t>(to)] += xv * wi[k];
          }
        }
      }
    }
  });
  return y;
}

// Anti-aliased SnakeBeta activation: UpSample1d(2, k=12) -> SnakeBeta -> DownSample1d(2, k=12).
std::vector<float> activation1d_snakebeta(const std::vector<float>& x, uint32_t C, uint32_t T,
                                          const std::vector<float>& alpha_log,
                                          const std::vector<float>& beta_log,
                                          const std::vector<float>& up_filt,
                                          const std::vector<float>& down_filt) {
  // UpSample1d(ratio=2, k=12): pad=5, pad_left=15, pad_right=15.
  constexpr int64_t kPad = 5;
  constexpr uint32_t kK = 12;
  constexpr uint32_t kPadL = 15;
  constexpr uint32_t kPadR = 15;
  const uint32_t T_pad = T + 2u * kPad;
  const uint32_t T_up_full = (T_pad - 1u) * 2u + kK;
  const uint32_t T_up = T_up_full - kPadL - kPadR; // == 2 * T

  std::vector<float> y(static_cast<size_t>(C) * T, 0.0f);
  parallel_for_u32(C, [&](uint32_t c) {
    std::vector<float> up_row(T_up, 0.0f);
    const float* xc = x.data() + static_cast<size_t>(c) * T;
    const float a = std::exp(alpha_log[c]);
    const float inv_b = 1.0f / (std::exp(beta_log[c]) + 1e-9f);

    for (uint32_t o = 0; o < T_up; ++o) {
      const int64_t full_o = static_cast<int64_t>(o) + kPadL;
      float acc = 0.0f;
      for (uint32_t k = 0; k < kK; ++k) {
        const int64_t rem = full_o - static_cast<int64_t>(k);
        if (rem >= 0 && (rem & 1) == 0) {
          const int64_t tp = rem >> 1;
          if (tp < static_cast<int64_t>(T_pad)) {
            const int64_t ti = std::clamp<int64_t>(tp - kPad, 0, static_cast<int64_t>(T) - 1);
            acc += xc[static_cast<size_t>(ti)] * up_filt[k];
          }
        }
      }
      const float v = acc * 2.0f;
      const float s = std::sin(a * v);
      up_row[o] = v + s * s * inv_b;
    }

    float* yc = y.data() + static_cast<size_t>(c) * T;
    for (uint32_t t = 0; t < T; ++t) {
      const int64_t base = static_cast<int64_t>(t) * 2 - 5;
      float acc = 0.0f;
      for (uint32_t k = 0; k < kK; ++k) {
        const int64_t ui = std::clamp<int64_t>(base + static_cast<int64_t>(k), 0, static_cast<int64_t>(T_up) - 1);
        acc += up_row[static_cast<size_t>(ui)] * down_filt[k];
      }
      yc[t] = acc;
    }
  });
  return y;
}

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
    f.write("RIFF", 4);
    write_u32_le(f, 36u + data_bytes);
    f.write("WAVE", 4);
    f.write("fmt ", 4);
    write_u32_le(f, 16u);
    write_u16_le(f, 1u);
    write_u16_le(f, 1u);
    write_u32_le(f, sample_rate);
    write_u32_le(f, sample_rate * 2u);
    write_u16_le(f, 2u);
    write_u16_le(f, 16u);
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

bool write_wav_stereo_pcm16(const std::string& path,
                            const float* left,
                            const float* right,
                            size_t num_samples,
                            uint32_t sample_rate) noexcept {
  if (!left || !right || num_samples == 0 || sample_rate == 0) return false;
  if (sample_rate > std::numeric_limits<uint32_t>::max() / 4u) return false;
  if (num_samples > (std::numeric_limits<uint32_t>::max() - 36u) / 4u) return false;
  try {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) return false;
    const uint32_t data_bytes = static_cast<uint32_t>(num_samples * 4u);
    f.write("RIFF", 4);
    write_u32_le(f, 36u + data_bytes);
    f.write("WAVE", 4);
    f.write("fmt ", 4);
    write_u32_le(f, 16u);
    write_u16_le(f, 1u); // PCM
    write_u16_le(f, 2u); // stereo
    write_u32_le(f, sample_rate);
    write_u32_le(f, sample_rate * 4u);
    write_u16_le(f, 4u);
    write_u16_le(f, 16u);
    f.write("data", 4);
    write_u32_le(f, data_bytes);
    for (size_t i = 0; i < num_samples; ++i) {
      const float sl = std::isfinite(left[i]) ? std::clamp(left[i], -1.0f, 1.0f) : 0.0f;
      const float sr = std::isfinite(right[i]) ? std::clamp(right[i], -1.0f, 1.0f) : 0.0f;
      write_i16_le(f, static_cast<int16_t>(std::lround(sl * 32767.0f)));
      write_i16_le(f, static_cast<int16_t>(std::lround(sr * 32767.0f)));
    }
    return f.good();
  } catch (...) {
    return false;
  }
}

bool decode_h3_audio_vae_f32(const std::string& safetensors_path,
                             const float* latents_packed,
                             uint32_t latent_t,
                             std::vector<float>& out_left,
                             std::vector<float>& out_right,
                             std::string& error) {
  if (!latents_packed || latent_t == 0) {
    error = "h3_audio_vae_invalid_input";
    return false;
  }
  const auto sum = image::inspect_safetensors_header(safetensors_path);
  if (!sum.ok) { error = sum.error; return false; }
  std::unordered_map<std::string, const image::SafeTensorInfo*> map;
  for (const auto& t : sum.tensors) map[t.name] = &t;

  std::ifstream f(safetensors_path, std::ios::binary);
  if (!f.is_open()) { error = "h3_audio_vae_open_failed"; return false; }

  TensorBuf mean_b, std_b, in_w, in_b, cp_w, cp_b, post_w, post_a, post_bt, post_uf, post_df;
  if (!load_f32_tensor(f, sum.data_offset, map, "latents_mean", 32u, mean_b, error) ||
      !load_f32_tensor(f, sum.data_offset, map, "latents_std", 32u, std_b, error) ||
      !load_f32_tensor(f, sum.data_offset, map, "dec_in_proj.weight", 2048u * 32u, in_w, error) ||
      !load_f32_tensor(f, sum.data_offset, map, "dec_in_proj.bias", 2048u, in_b, error) ||
      !load_f32_tensor(f, sum.data_offset, map, "decoder.conv_pre.weight", 1024u * 2048u * 7u, cp_w, error) ||
      !load_f32_tensor(f, sum.data_offset, map, "decoder.conv_pre.bias", 1024u, cp_b, error) ||
      !load_f32_tensor(f, sum.data_offset, map, "decoder.conv_post.weight", 1u * 8u * 7u, post_w, error) ||
      !load_f32_tensor(f, sum.data_offset, map, "decoder.activation_post.act.alpha", 8u, post_a, error) ||
      !load_f32_tensor(f, sum.data_offset, map, "decoder.activation_post.act.beta", 8u, post_bt, error) ||
      !load_f32_tensor(f, sum.data_offset, map, "decoder.activation_post.upsample.filter", 12u, post_uf, error) ||
      !load_f32_tensor(f, sum.data_offset, map, "decoder.activation_post.downsample.lowpass.filter", 12u, post_df, error)) {
    return false;
  }

  constexpr uint32_t kRates[7] = {5, 5, 2, 2, 2, 2, 2};
  constexpr uint32_t kUpK[7] = {9, 9, 4, 4, 4, 4, 4};
  constexpr uint32_t kResK[3] = {3, 7, 11};
  constexpr uint32_t kDils[3] = {1, 3, 5};

  auto decode_channel = [&](const float* ch_packed, std::vector<float>& out_wav) -> bool {
    // ch_packed is [T, 32] -> transpose to [32, T] and denormalize.
    std::vector<float> z(32u * static_cast<size_t>(latent_t));
    for (uint32_t t = 0; t < latent_t; ++t) {
      for (uint32_t c = 0; c < 32u; ++c) {
        z[static_cast<size_t>(c) * latent_t + t] =
            ch_packed[static_cast<size_t>(t) * 32u + c] * std_b.data[c] + mean_b.data[c];
      }
    }
    std::vector<float> x = conv1d_f32(z, 32u, latent_t, in_w.data, &in_b.data, 2048u, 1u, 1u, 0u);
    x = conv1d_f32(x, 2048u, latent_t, cp_w.data, &cp_b.data, 1024u, 7u, 1u, 3u);
    uint32_t T = latent_t;
    uint32_t C = 1024u;

    for (uint32_t i = 0; i < 7u; ++i) {
      const uint32_t next_C = C / 2u;
      const uint32_t u = kRates[i];
      const uint32_t k = kUpK[i];
      TensorBuf uw, ub;
      const std::string up_pfx = "decoder.ups." + std::to_string(i) + ".0.";
      if (!load_f32_tensor(f, sum.data_offset, map, up_pfx + "weight", static_cast<size_t>(C) * next_C * k, uw, error) ||
          !load_f32_tensor(f, sum.data_offset, map, up_pfx + "bias", next_C, ub, error)) return false;
      uint32_t new_T = 0;
      x = conv_transpose1d_f32(x, C, T, uw.data, &ub.data, next_C, k, u, (k - u) / 2u, new_T);
      T = new_T;
      C = next_C;

      std::vector<float> acc(static_cast<size_t>(C) * T, 0.0f);
      for (uint32_t j = 0; j < 3u; ++j) {
        const uint32_t rk = kResK[j];
        const std::string rb_pfx = "decoder.resblocks." + std::to_string(i * 3u + j) + ".";
        std::vector<float> xt = x;
        for (uint32_t d_idx = 0; d_idx < 3u; ++d_idx) {
          const uint32_t dil = kDils[d_idx];
          TensorBuf a1, b1, uf1, df1, c1w, c1b, a2, b2, uf2, df2, c2w, c2b;
          const std::string ap1 = rb_pfx + "activations." + std::to_string(d_idx * 2u) + ".";
          const std::string ap2 = rb_pfx + "activations." + std::to_string(d_idx * 2u + 1u) + ".";
          const size_t cw_elems = static_cast<size_t>(C) * C * rk;
          if (!load_f32_tensor(f, sum.data_offset, map, ap1 + "act.alpha", C, a1, error) ||
              !load_f32_tensor(f, sum.data_offset, map, ap1 + "act.beta", C, b1, error) ||
              !load_f32_tensor(f, sum.data_offset, map, ap1 + "upsample.filter", 12u, uf1, error) ||
              !load_f32_tensor(f, sum.data_offset, map, ap1 + "downsample.lowpass.filter", 12u, df1, error) ||
              !load_f32_tensor(f, sum.data_offset, map, rb_pfx + "convs1." + std::to_string(d_idx) + ".weight", cw_elems, c1w, error) ||
              !load_f32_tensor(f, sum.data_offset, map, rb_pfx + "convs1." + std::to_string(d_idx) + ".bias", C, c1b, error) ||
              !load_f32_tensor(f, sum.data_offset, map, ap2 + "act.alpha", C, a2, error) ||
              !load_f32_tensor(f, sum.data_offset, map, ap2 + "act.beta", C, b2, error) ||
              !load_f32_tensor(f, sum.data_offset, map, ap2 + "upsample.filter", 12u, uf2, error) ||
              !load_f32_tensor(f, sum.data_offset, map, ap2 + "downsample.lowpass.filter", 12u, df2, error) ||
              !load_f32_tensor(f, sum.data_offset, map, rb_pfx + "convs2." + std::to_string(d_idx) + ".weight", cw_elems, c2w, error) ||
              !load_f32_tensor(f, sum.data_offset, map, rb_pfx + "convs2." + std::to_string(d_idx) + ".bias", C, c2b, error)) {
            return false;
          }
          std::vector<float> h = activation1d_snakebeta(xt, C, T, a1.data, b1.data, uf1.data, df1.data);
          h = conv1d_f32(h, C, T, c1w.data, &c1b.data, C, rk, dil, ((rk - 1u) * dil) / 2u);
          h = activation1d_snakebeta(h, C, T, a2.data, b2.data, uf2.data, df2.data);
          h = conv1d_f32(h, C, T, c2w.data, &c2b.data, C, rk, 1u, (rk - 1u) / 2u);
          for (size_t idx = 0; idx < xt.size(); ++idx) xt[idx] += h[idx];
        }
        for (size_t idx = 0; idx < acc.size(); ++idx) acc[idx] += xt[idx];
      }
      for (auto& v : acc) v /= 3.0f;
      x = std::move(acc);
    }

    x = activation1d_snakebeta(x, 8u, T, post_a.data, post_bt.data, post_uf.data, post_df.data);
    out_wav = conv1d_f32(x, 8u, T, post_w.data, nullptr, 1u, 7u, 1u, 3u);
    for (auto& v : out_wav) v = std::clamp(v, -1.0f, 1.0f);
    return true;
  };

  return decode_channel(latents_packed, out_left) &&
         decode_channel(latents_packed + static_cast<size_t>(latent_t) * 32u, out_right);
}

} // namespace felsic::video
