// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/klein9b_runner.hpp"
#include "felsic/image/klein9b_scheduler.hpp"
#include "felsic/image/png_writer.hpp"
#include "felsic/image/qwen3_loader.hpp"
#include "felsic/image/qwen3_runner.hpp"
#include "felsic/image/vae_decoder.hpp"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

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

int main() {
  const std::string dit_path = R"(C:\Dev\router\sd_models\diffusion_models\flux-2-klein-9b-Q4_0.gguf)";
  const std::string te_path = R"(C:\Dev\router\sd_models\text_encoders\flux2-klein-9b-uncensored-q4_k_m.gguf)";
  const std::string vae_path = R"(C:\Dev\router\sd_models\vae\ae.safetensors)";
  const std::string out_path = R"(C:\Dev\felsic\outputs\felsic_native_128.png)";
  const std::string prompt = "a cozy cabin in snowy mountains at sunset";

  const auto t0 = std::chrono::steady_clock::now();

  // 1. Qwen3 tokenize & encode
  felsic::image::Qwen3TextEncoderLoader qwen_loader;
  std::string err;
  if (!qwen_loader.load_gguf(te_path, err)) {
    std::cerr << "[ERR] qwen3 load: " << err << "\n";
    return 1;
  }
  const auto ids = qwen_loader.encode(prompt);
  std::cout << "[1/4] Qwen3 tokenized " << ids.size() << " tokens\n";

  felsic::image::Qwen3Runner qwen(qwen_loader);
  std::vector<float> cond;
  if (!qwen.encode_conditioning_f32(ids, cond, err, 2)) {
    std::cerr << "[ERR] qwen3 forward: " << err << "\n";
    return 1;
  }
  const auto t1 = std::chrono::steady_clock::now();
  std::cout << "[2/4] Qwen3 conditioning ready (" << cond.size() << " floats) in "
            << std::chrono::duration<double>(t1 - t0).count() << " s\n";

  // 2. Initialize 16x16 latent -> 8x8 = 64 patches -> 128x128 final PNG
  constexpr uint32_t ph = 8, pw = 8; // latent 16x16 -> output 128x128
  constexpr uint32_t img_len = ph * pw;
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> patches(static_cast<size_t>(img_len) * 128u);
  for (auto& v : patches) v = nd(rng);

  felsic::image::Klein9BDitRunner dit(dit_path);
  if (!dit.load(err)) {
    std::cerr << "[ERR] dit load: " << err << "\n";
    return 1;
  }

  const auto sigmas = felsic::image::FlowMatchEulerScheduler::build_sigmas({4, 1.0f});
  std::vector<float> v_pred;
  for (size_t step = 0; step + 1 < sigmas.size(); ++step) {
    if (!dit.predict_velocity_f32(patches.data(), img_len, cond.data(), static_cast<uint32_t>(ids.size()),
                                  sigmas[step], v_pred, err, 1, 1)) {
      std::cerr << "[ERR] dit step " << step << ": " << err << "\n";
      return 1;
    }
    if (felsic::image::FlowMatchEulerScheduler::step(patches.data(), v_pred.data(),
                                                     sigmas[step], sigmas[step + 1],
                                                     patches.size(), patches.data()) != 0) {
      std::cerr << "[ERR] euler step failed\n";
      return 1;
    }
    std::cout << "      step " << (step + 1) << "/4 sigma " << sigmas[step] << " -> " << sigmas[step + 1] << "\n";
  }
  const auto t2 = std::chrono::steady_clock::now();
  std::cout << "[3/4] DiT 4-step sampling done in "
            << std::chrono::duration<double>(t2 - t1).count() << " s\n";

  // 3. Unpatchify & decode with real CUDA Flux VAE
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
