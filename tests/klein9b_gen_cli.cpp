// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/klein9b_runner.hpp"
#include "felsic/image/klein9b_scheduler.hpp"
#include "felsic/image/png_writer.hpp"
#include "felsic/image/qwen3_loader.hpp"
#include "felsic/image/qwen3_runner.hpp"
#include "felsic/image/safetensors_reader.hpp"
#include "felsic/image/vae_decoder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

bool load_ae_bn_stats(const std::string& vae_path,
                      std::vector<float>& out_mean,
                      std::vector<float>& out_std,
                      std::string& error) {
  const auto sum = felsic::image::inspect_safetensors_header(vae_path);
  if (!sum.ok) {
    error = sum.error;
    return false;
  }
  const felsic::image::SafeTensorInfo* e_mean = nullptr;
  const felsic::image::SafeTensorInfo* e_var = nullptr;
  for (const auto& t : sum.tensors) {
    if (t.name == "bn.running_mean" && t.dtype == "F32") e_mean = &t;
    if (t.name == "bn.running_var" && t.dtype == "F32") e_var = &t;
  }
  if (!e_mean || !e_var) {
    error = "missing_bn_stats_in_ae";
    return false;
  }
  const uint64_t expected = 128ULL * sizeof(float);
  if (e_mean->data_end < e_mean->data_begin || e_var->data_end < e_var->data_begin ||
      (e_mean->data_end - e_mean->data_begin) != expected ||
      (e_var->data_end - e_var->data_begin) != expected) {
    error = "unexpected_bn_stats_size";
    return false;
  }
  std::ifstream f(vae_path, std::ios::binary);
  if (!f.is_open()) {
    error = "cannot_open_vae_for_bn";
    return false;
  }
  out_mean.resize(128);
  std::vector<float> var(128);
  f.seekg(static_cast<std::streamoff>(sum.data_offset + e_mean->data_begin), std::ios::beg);
  f.read(reinterpret_cast<char*>(out_mean.data()), static_cast<std::streamsize>(expected));
  f.seekg(static_cast<std::streamoff>(sum.data_offset + e_var->data_begin), std::ios::beg);
  f.read(reinterpret_cast<char*>(var.data()), static_cast<std::streamsize>(expected));
  if (!f.good()) {
    error = "short_read_bn_stats";
    return false;
  }
  out_std.resize(128);
  for (size_t i = 0; i < 128; ++i) {
    out_std[i] = std::sqrt(std::max(var[i], 0.0f) + 1e-4f);
  }
  return true;
}

float flux2_empirical_mu(uint32_t steps, uint32_t img_seq_len) noexcept {
  constexpr float a1 = 8.73809524e-05f;
  constexpr float b1 = 1.89833333f;
  constexpr float a2 = 0.00016927f;
  constexpr float b2 = 0.45666666f;
  if (img_seq_len > 4300u) return a2 * static_cast<float>(img_seq_len) + b2;
  const float m200 = a2 * static_cast<float>(img_seq_len) + b2;
  const float m10 = a1 * static_cast<float>(img_seq_len) + b1;
  const float a = (m200 - m10) / 190.0f;
  const float b = m200 - 200.0f * a;
  return a * static_cast<float>(steps) + b;
}

std::vector<float> build_flux2_sigmas(uint32_t steps, uint32_t img_seq_len) {
  const float mu = flux2_empirical_mu(steps, img_seq_len);
  std::vector<float> sigmas;
  sigmas.reserve(static_cast<size_t>(steps) + 1u);
  const float emu = std::exp(mu);
  for (uint32_t i = 0; i < steps; ++i) {
    const float t = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
    const float s = (t >= 1.0f) ? 1.0f : (emu / (emu + (1.0f / t - 1.0f)));
    sigmas.push_back(s);
  }
  sigmas.push_back(0.0f);
  return sigmas;
}

void unpatchify_2x2(const float* patches, uint32_t ph, uint32_t pw, float* chw) {
  // patches: [ph*pw, 32*2*2] -> chw: [32, ph*2, pw*2]
  constexpr uint32_t C = 32;
  const uint32_t H = ph * 2u;
  const uint32_t W = pw * 2u;
  for (uint32_t py = 0; py < ph; ++py) {
    for (uint32_t px = 0; px < pw; ++px) {
      const float* p = patches + static_cast<size_t>(py * pw + px) * 128u;
      for (uint32_t c = 0; c < C; ++c) {
        chw[(static_cast<size_t>(c) * H + (py * 2u + 0u)) * W + (px * 2u + 0u)] = p[c * 4u + 0u];
        chw[(static_cast<size_t>(c) * H + (py * 2u + 0u)) * W + (px * 2u + 1u)] = p[c * 4u + 1u];
        chw[(static_cast<size_t>(c) * H + (py * 2u + 1u)) * W + (px * 2u + 0u)] = p[c * 4u + 2u];
        chw[(static_cast<size_t>(c) * H + (py * 2u + 1u)) * W + (px * 2u + 1u)] = p[c * 4u + 3u];
      }
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  std::string dit_path = R"(C:\Dev\router\sd_models\diffusion_models\flux-2-klein-9b-Q4_0.gguf)";
  std::string te_path = R"(C:\Dev\router\sd_models\text_encoders\flux2-klein-9b-uncensored-q4_k_m.gguf)";
  std::string vae_path = R"(C:\Dev\router\sd_models\vae\ae.safetensors)";
  std::string out_path = R"(C:\Dev\felsic\outputs\felsic_native_256.png)";
  std::string prompt = "a cozy cabin in snowy mountains at sunset";
  uint32_t size = 256;
  uint32_t steps = 4;
  uint32_t seed = 42;
  uint32_t te_layers = 0;   // 0 = all 36 layers
  uint32_t dit_double = 0;  // 0 = all 8 double blocks
  uint32_t dit_single = 0;  // 0 = all 24 single blocks

  auto parse_u32 = [](const char* s, uint32_t& out) -> bool {
    try {
      size_t idx = 0;
      const unsigned long v = std::stoul(s, &idx);
      if (idx == 0 || s[idx] != '\0') return false;
      out = static_cast<uint32_t>(v);
      return true;
    } catch (...) {
      return false;
    }
  };

  for (int i = 1; i + 1 < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--size") { if (!parse_u32(argv[++i], size)) { std::cerr << "[ERR] bad --size\n"; return 1; } }
    else if (arg == "--steps") { if (!parse_u32(argv[++i], steps)) { std::cerr << "[ERR] bad --steps\n"; return 1; } }
    else if (arg == "--seed") { if (!parse_u32(argv[++i], seed)) { std::cerr << "[ERR] bad --seed\n"; return 1; } }
    else if (arg == "--prompt") prompt = argv[++i];
    else if (arg == "--out") out_path = argv[++i];
    else if (arg == "--te-layers") { if (!parse_u32(argv[++i], te_layers)) { std::cerr << "[ERR] bad --te-layers\n"; return 1; } }
    else if (arg == "--dit-double") { if (!parse_u32(argv[++i], dit_double)) { std::cerr << "[ERR] bad --dit-double\n"; return 1; } }
    else if (arg == "--dit-single") { if (!parse_u32(argv[++i], dit_single)) { std::cerr << "[ERR] bad --dit-single\n"; return 1; } }
  }
  if (steps == 0) {
    std::cerr << "[ERR] --steps must be >= 1\n";
    return 1;
  }
  if (size < 64 || (size % 16) != 0) {
    std::cerr << "[ERR] --size must be >= 64 and a multiple of 16\n";
    return 1;
  }

  const uint32_t ph = size / 16u;
  const uint32_t pw = size / 16u;
  const uint32_t img_len = ph * pw;

  const auto t0 = std::chrono::steady_clock::now();

  // 1. Qwen3 tokenize with exact Flux.2 Klein 9B chat template & encode all 36 layers
  felsic::image::Qwen3TextEncoderLoader qwen_loader;
  std::string err;
  if (!qwen_loader.load_gguf(te_path, err)) {
    std::cerr << "[ERR] qwen3 load: " << err << "\n";
    return 1;
  }
  const std::string wrapped_prompt =
      "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
  const auto ids = qwen_loader.encode(wrapped_prompt);
  std::cout << "[1/4] Qwen3 tokenized " << ids.size() << " tokens (template wrapped): [";
  for (size_t i = 0; i < std::min<size_t>(ids.size(), 12); ++i) {
    if (i) std::cout << ",";
    std::cout << ids[i];
  }
  if (ids.size() > 12) std::cout << ",...";
  std::cout << "]\n";

  felsic::image::Qwen3Runner qwen(qwen_loader);
  std::vector<float> cond;
  if (!qwen.encode_conditioning_f32(ids, cond, err, te_layers)) {
    std::cerr << "[ERR] qwen3 forward: " << err << "\n";
    return 1;
  }
  const auto t1 = std::chrono::steady_clock::now();
  std::cout << "[2/4] Qwen3 conditioning ready (" << cond.size() << " floats, layers="
            << (te_layers == 0 ? 36u : te_layers) << ") in "
            << std::chrono::duration<double>(t1 - t0).count() << " s\n";

  // 2. Initialize latent & run FULL Klein 9B DiT (8 double + 24 single blocks)
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> patches(static_cast<size_t>(img_len) * 128u);
  for (auto& v : patches) v = nd(rng);

  felsic::image::Klein9BDitRunner dit(dit_path);
  if (!dit.load(err)) {
    std::cerr << "[ERR] dit load: " << err << "\n";
    return 1;
  }
  const auto t_dit_load = std::chrono::steady_clock::now();
  std::cout << "      DiT loaded & cached in "
            << std::chrono::duration<double>(t_dit_load - t1).count() << " s\n";

  const auto sigmas = build_flux2_sigmas(steps, img_len);
  std::cout << "      Flux2 sigmas (mu=" << flux2_empirical_mu(steps, img_len) << "):";
  for (float s : sigmas) std::cout << " " << s;
  std::cout << "\n";

  std::vector<float> v_pred;
  for (size_t step = 0; step + 1 < sigmas.size(); ++step) {
    if (!dit.predict_velocity_f32(patches.data(), img_len, cond.data(), static_cast<uint32_t>(ids.size()),
                                  sigmas[step], v_pred, err, dit_double, dit_single, ph, pw)) {
      std::cerr << "[ERR] dit step " << step << ": " << err << "\n";
      return 1;
    }
    if (felsic::image::FlowMatchEulerScheduler::step(patches.data(), v_pred.data(),
                                                     sigmas[step], sigmas[step + 1],
                                                     patches.size(), patches.data()) != 0) {
      std::cerr << "[ERR] euler step failed\n";
      return 1;
    }
    std::cout << "      step " << (step + 1) << "/" << steps << " sigma "
              << sigmas[step] << " -> " << sigmas[step + 1]
              << " v0=" << v_pred[0] << " x0=" << patches[0] << "\n";
  }
  dit.release_cache();
  const auto t2 = std::chrono::steady_clock::now();
  std::cout << "[3/4] DiT " << steps << "-step sampling done in "
            << std::chrono::duration<double>(t2 - t_dit_load).count() << " s\n";

  // 3. Flux.2 BN denormalization + unpatchify + CUDA Flux VAE decode
  std::vector<float> bn_mean, bn_std;
  if (!load_ae_bn_stats(vae_path, bn_mean, bn_std, err)) {
    std::cerr << "[ERR] bn stats: " << err << "\n";
    return 1;
  }
  for (uint32_t i = 0; i < img_len; ++i) {
    float* p = patches.data() + static_cast<size_t>(i) * 128u;
    for (uint32_t ch = 0; ch < 128u; ++ch) {
      p[ch] = p[ch] * bn_std[ch] + bn_mean[ch];
    }
  }

  std::vector<float> chw(32u * (ph * 2u) * (pw * 2u), 0.0f);
  unpatchify_2x2(patches.data(), ph, pw, chw.data());

  felsic::image::FluxVaeDecoder vae;
  if (!vae.load_safetensors(vae_path, err)) {
    std::cerr << "[ERR] vae load: " << err << "\n";
    return 1;
  }
  std::vector<uint8_t> rgb;
  uint32_t out_h = 0, out_w = 0;
#ifdef FELSIC_KERNELS_CUDA
  if (!vae.decode_to_rgb24_cuda(chw.data(), ph * 2u, pw * 2u, rgb, out_h, out_w, err, 0)) {
    std::cerr << "[ERR] vae cuda decode: " << err << "\n";
    return 1;
  }
#else
  if (!vae.decode_to_rgb24(chw.data(), ph * 2u, pw * 2u, rgb, out_h, out_w, err)) {
    std::cerr << "[ERR] vae cpu decode: " << err << "\n";
    return 1;
  }
#endif
  if (!felsic::image::write_rgb_png(out_path, rgb.data(), out_w, out_h)) {
    std::cerr << "[ERR] write png failed\n";
    return 1;
  }
  const auto t3 = std::chrono::steady_clock::now();
  std::cout << "[4/4] VAE CUDA decode + PNG write (" << out_w << "x" << out_h << ") in "
            << std::chrono::duration<double>(t3 - t2).count() << " s -> " << out_path << "\n";
  std::cout << "TOTAL NATIVE WALL-CLOCK: " << std::chrono::duration<double>(t3 - t0).count() << " s (ZERO sd-cli!)\n";
  return 0;
}
