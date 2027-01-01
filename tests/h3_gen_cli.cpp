// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/png_writer.hpp"
#include "felsic/image/qwen3_loader.hpp"
#include "felsic/video/h3_dit_runner.hpp"
#include "felsic/video/h3_postprocess.hpp"
#include "felsic/video/h3_qwen3vl_runner.hpp"
#include "felsic/video/h3_vae.hpp"
#include "felsic/video/h3_vae_decoder.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

// Unpack [ph * pw, 96] (patch 2x2 over 24 latent channels) into [ph * 2 * pw * 2, 24] tokens for H3 ViT-VAE.
void unpack_dit_patches_to_vae_tokens(const float* patches, uint32_t ph, uint32_t pw,
                                      uint32_t patch_stride, std::vector<float>& out_tokens) {
  const uint32_t H = ph * 2u;
  const uint32_t W = pw * 2u;
  out_tokens.assign(static_cast<size_t>(H) * W * 24u, 0.0f);
  for (uint32_t y = 0; y < ph; ++y) {
    for (uint32_t x = 0; x < pw; ++x) {
      const float* p = patches + (static_cast<size_t>(y) * pw + x) * patch_stride;
      for (uint32_t py = 0; py < 2u; ++py) {
        for (uint32_t px = 0; px < 2u; ++px) {
          float* dst = out_tokens.data() + (static_cast<size_t>(y * 2u + py) * W + (x * 2u + px)) * 24u;
          for (uint32_t c = 0; c < 24u; ++c) {
            dst[c] = p[c * 4u + py * 2u + px];
          }
        }
      }
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  std::string te_path = "C:\\Dev\\router\\sd_models\\text_encoders\\Qwen3-VL-32B-Ultra-Heretic-H3-L0-49-IQ2_XXS.gguf";
  std::string dit_path = "C:\\Dev\\router\\sd_models\\diffusion_models\\minimax_h3_image_pruned-UD-Q2_K_XL.gguf";
  std::string vae_path = "C:\\Dev\\router\\sd_models\\vae\\minimax_h3_image_vae_fp16.safetensors";
  std::string prompt = "A cozy wooden cabin in snowy mountains at sunset, warm glowing windows, photorealistic";
  std::string out_path = "outputs\\h3_native_image.png";
  uint32_t size = 128;
  uint32_t steps = 4;
  uint32_t seed = 42;
  uint32_t max_blocks = 0; // 0 = all 50 blocks
  int gpu = 0;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--te" && i + 1 < argc) te_path = argv[++i];
    else if (a == "--dit" && i + 1 < argc) dit_path = argv[++i];
    else if (a == "--vae" && i + 1 < argc) vae_path = argv[++i];
    else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    else if (a == "--size" && i + 1 < argc) size = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--steps" && i + 1 < argc) steps = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--seed" && i + 1 < argc) seed = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--max-blocks" && i + 1 < argc) max_blocks = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--gpu" && i + 1 < argc) gpu = std::stoi(argv[++i]);
  }

  if (size < 64 || (size % 32) != 0 || steps == 0) {
    std::cerr << "Invalid --size (multiple of 32, >=64) or --steps\n";
    return 1;
  }

  const auto t_start = std::chrono::steady_clock::now();
  std::string err;

  // 1. Qwen3-VL-32B text conditioning
  felsic::image::Qwen3TextEncoderLoader te_loader;
  if (!te_loader.load_gguf(te_path, err)) {
    std::cerr << "TE load failed: " << err << "\n";
    return 1;
  }
  const std::string wrapped = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
  const auto ids = te_loader.encode(wrapped);
  if (ids.empty()) {
    std::cerr << "TE encode empty\n";
    return 1;
  }
  std::vector<float> cond;
  felsic::video::H3Qwen3VlRunner te(te_loader);
  const auto t1 = std::chrono::steady_clock::now();
  if (!te.encode_conditioning_f32(ids, cond, err, gpu)) {
    std::cerr << "TE forward failed: " << err << "\n";
    return 1;
  }
  const auto t2 = std::chrono::steady_clock::now();
  std::cout << "[H3] Qwen3-VL-32B encoded " << ids.size() << " tokens in "
            << std::chrono::duration<double>(t2 - t1).count() << " s\n";

  // 2. H3 Image DiT denoising loop
  const uint32_t ph = size / 32u;
  const uint32_t pw = size / 32u;
  const uint32_t vid_tokens = ph * pw;

  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> lat(static_cast<size_t>(vid_tokens) * 96u);
  for (auto& v : lat) v = nd(rng);

  felsic::video::H3DitRunner dit(dit_path, gpu);
  if (!dit.load_index(err)) {
    std::cerr << "DiT load_index failed: " << err << "\n";
    return 1;
  }
  const uint32_t out_dim = dit.video_out_dim();
  std::vector<float> vel;
  for (uint32_t s = 0; s < steps; ++s) {
    const float t_cur = 1.0f - static_cast<float>(s) / static_cast<float>(steps);
    const float t_next = 1.0f - static_cast<float>(s + 1u) / static_cast<float>(steps);
    const float dt = t_next - t_cur; // negative
    const auto ts0 = std::chrono::steady_clock::now();
    if (!dit.predict_velocity_f32(lat.data(), vid_tokens, nullptr, cond.data(),
                                  static_cast<uint32_t>(ids.size()), t_cur, vel, err,
                                  nullptr, 0, nullptr, max_blocks)) {
      std::cerr << "DiT step " << s << " failed: " << err << "\n";
      return 1;
    }
    for (uint32_t i = 0; i < vid_tokens; ++i) {
      float* lp = lat.data() + static_cast<size_t>(i) * 96u;
      const float* vp = vel.data() + static_cast<size_t>(i) * out_dim;
      for (uint32_t c = 0; c < 96u; ++c) lp[c] += dt * vp[c];
    }
    const auto ts1 = std::chrono::steady_clock::now();
    std::cout << "[H3] DiT step " << (s + 1u) << "/" << steps << " (t=" << t_cur << ") in "
              << std::chrono::duration<double>(ts1 - ts0).count() << " s\n";
  }

  // 3. Unpack latents -> 24-block H3 Image ViT-VAE -> RGB24 PNG
  std::vector<float> vae_tokens;
  unpack_dit_patches_to_vae_tokens(lat.data(), ph, pw, 96u, vae_tokens);
  felsic::video::H3ImageVaeLoader vae_loader;
  if (!vae_loader.load_index(vae_path, err)) {
    std::cerr << "VAE load_index failed: " << err << "\n";
    return 1;
  }
  const auto tv0 = std::chrono::steady_clock::now();
  std::vector<float> rgb_patches;
  felsic::video::H3VaeDecoder vae(vae_loader);
  if (!vae.decode_tokens_cuda_f32(vae_tokens.data(), ph * 2u * pw * 2u, rgb_patches, err, gpu)) {
    std::cerr << "VAE decode failed: " << err << "\n";
    return 1;
  }
  const auto tv1 = std::chrono::steady_clock::now();
  std::cout << "[H3] Image ViT-VAE decoded in "
            << std::chrono::duration<double>(tv1 - tv0).count() << " s\n";

  std::vector<uint8_t> rgb;
  uint32_t ow = 0, oh = 0;
  if (!felsic::video::unpatchify_h3_image_to_rgb24(rgb_patches.data(), ph * 2u, pw * 2u, rgb, ow, oh) ||
      !felsic::image::write_rgb_png(out_path, rgb.data(), ow, oh)) {
    std::cerr << "Postprocess / PNG write failed\n";
    return 1;
  }
  const auto t_end = std::chrono::steady_clock::now();
  std::cout << "[H3] Wrote native PNG " << out_path << " (" << ow << "x" << oh << ") in "
            << std::chrono::duration<double>(t_end - t_start).count() << " s total.\n";
  return 0;
}
