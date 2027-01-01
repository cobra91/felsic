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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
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
  float vel_sign = 1.0f;
  bool use_t_asc = false;
  bool use_denorm = true;
  bool vae_only = false;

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
    else if (a == "--vel-sign" && i + 1 < argc) vel_sign = std::stof(argv[++i]);
    else if (a == "--t-asc") use_t_asc = true;
    else if (a == "--denorm") use_denorm = true;
    else if (a == "--vae-only") vae_only = true;
  }

  if (!vae_only && (size < 64 || (size % 32) != 0 || steps == 0)) {
    std::cerr << "Invalid --size (multiple of 32, >=64) or --steps\n";
    return 1;
  }

  const auto t_start = std::chrono::steady_clock::now();
  std::string err;

  const uint32_t ph = size / 32u;
  const uint32_t pw = size / 32u;
  const uint32_t vid_tokens = ph * pw;

  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> lat(static_cast<size_t>(vid_tokens) * 96u);
  if (vae_only) {
    // Smooth spatial gradient across latent tokens to test VAE boundary continuity.
    for (uint32_t y = 0; y < ph; ++y) {
      for (uint32_t x = 0; x < pw; ++x) {
        float* lp = lat.data() + (static_cast<size_t>(y) * pw + x) * 96u;
        const float gy = static_cast<float>(y) / static_cast<float>(ph);
        const float gx = static_cast<float>(x) / static_cast<float>(pw);
        for (uint32_t c = 0; c < 96u; ++c) lp[c] = (c % 2 == 0) ? (gy - 0.5f) : (gx - 0.5f);
      }
    }
    steps = 0;
  } else {
    for (auto& v : lat) v = nd(rng);
  }

  std::vector<float> cond;
  felsic::image::Qwen3TextEncoderLoader te_loader;
  std::vector<int32_t> ids;
  if (!vae_only) {
    if (!te_loader.load_gguf(te_path, err)) { std::cerr << "TE load failed: " << err << "\n"; return 1; }
    const std::string wrapped = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
    ids = te_loader.encode(wrapped);
    if (ids.empty()) { std::cerr << "TE encode empty\n"; return 1; }
    felsic::video::H3Qwen3VlRunner te(te_loader);
    const auto t1 = std::chrono::steady_clock::now();
    if (!te.encode_conditioning_f32(ids, cond, err, gpu)) { std::cerr << "TE forward failed: " << err << "\n"; return 1; }
    const auto t2 = std::chrono::steady_clock::now();
    double csum = 0.0, csq = 0.0; float cmax = 0.0f;
    for (float v : cond) { csum += v; csq += double(v)*v; cmax = std::max(cmax, std::fabs(v)); }
    std::cout << "[H3] Qwen3-VL-32B encoded " << ids.size() << " tokens in "
              << std::chrono::duration<double>(t2 - t1).count() << " s"
              << " (mean=" << csum / cond.size() << " std=" << std::sqrt(csq / cond.size()) << " max=" << cmax << ")\n";
  }

  // 2. H3 Image DiT denoising loop
  felsic::video::H3DitRunner dit(dit_path, gpu);
  uint32_t out_dim = 96u;
  if (!vae_only) {
    if (!dit.load_index(err)) { std::cerr << "DiT load_index failed: " << err << "\n"; return 1; }
    out_dim = dit.video_out_dim();
  }
  std::vector<float> vel;
  // Exact MiniMax-H3-Image distilled 6-step PDD sigma grid (fallback to shift=12 for non-PDD step counts).
  static constexpr float kH3ImagePddSigmas[7] = {1.0f, 0.9675f, 0.8875f, 0.75f, 0.5328f, 0.232f, 0.0f};
  auto h3_shift = [](float s, float shift) -> float {
    return (shift * s) / (1.0f + (shift - 1.0f) * s);
  };
  const bool use_pdd_grid = (out_dim == 576u && steps == 6u);
  for (uint32_t s = 0; s < steps; ++s) {
    const float lin_cur = 1.0f - static_cast<float>(s) / static_cast<float>(steps);
    const float lin_next = 1.0f - static_cast<float>(s + 1u) / static_cast<float>(steps);
    const float sigma_cur = use_pdd_grid ? kH3ImagePddSigmas[s] : h3_shift(lin_cur, 12.0f);
    const float sigma_next = use_pdd_grid ? kH3ImagePddSigmas[s + 1u] : h3_shift(lin_next, 12.0f);
    const float t_emb_val = use_t_asc ? sigma_cur : (1.0f - sigma_cur);
    const float dt = sigma_next - sigma_cur; // negative: moving from sigma=1 -> 0
    const auto ts0 = std::chrono::steady_clock::now();
    if (!dit.predict_velocity_f32(lat.data(), vid_tokens, nullptr, cond.data(),
                                  static_cast<uint32_t>(ids.size()), t_emb_val, vel, err,
                                  nullptr, 0, nullptr, max_blocks)) {
      std::cerr << "DiT step " << s << " failed: " << err << "\n";
      return 1;
    }
    const uint32_t pdd_head = (out_dim == 576u) ? std::min<uint32_t>(s, 5u) : 0u;
    for (uint32_t i = 0; i < vid_tokens; ++i) {
      float* lp = lat.data() + static_cast<size_t>(i) * 96u;
      const float* vp0 = vel.data() + static_cast<size_t>(i) * out_dim;
      const float* vps = vp0 + static_cast<size_t>(pdd_head) * 96u;
      for (uint32_t c = 0; c < 96u; ++c) {
        const float v = (pdd_head == 0u) ? vp0[c] : (vp0[c] + vps[c]);
        lp[c] += vel_sign * dt * v;
      }
    }
    const float t_cur = sigma_cur;
    const auto ts1 = std::chrono::steady_clock::now();
    double vsum = 0.0, vsq = 0.0; float vmax = 0.0f;
    for (float v : vel) { vsum += v; vsq += double(v)*v; vmax = std::max(vmax, std::fabs(v)); }
    double lsq = 0.0; float lmax = 0.0f;
    for (float v : lat) { lsq += double(v)*v; lmax = std::max(lmax, std::fabs(v)); }
    std::cout << "[H3] DiT step " << (s + 1u) << "/" << steps << " (t=" << t_cur << ") in "
              << std::chrono::duration<double>(ts1 - ts0).count() << " s"
              << " (vel_std=" << std::sqrt(vsq / vel.size()) << " vel_max=" << vmax
              << " lat_std=" << std::sqrt(lsq / lat.size()) << " lat_max=" << lmax << ")\n";
  }

  // 3. Unpack latents -> 24-block H3 Image ViT-VAE -> RGB24 PNG
  dit.release_cache();
  std::vector<float> vae_tokens;
  unpack_dit_patches_to_vae_tokens(lat.data(), ph, pw, 96u, vae_tokens);
  if (use_denorm) {
    static constexpr float kMean[24] = {
        0.8579f, -0.9604f, 1.0664f, -0.5088f, -0.2727f, -1.3672f, -0.2554f, -0.269f,
        -0.5376f, -0.0464f, 0.6655f, 0.1969f, -0.5459f, -0.4036f, -0.2368f, 0.2593f,
        -0.3013f, 0.2113f, -1.1211f, 0.3582f, -0.0422f, 0.2605f, 0.2286f, 0.7056f};
    static constexpr float kStd[24] = {
        1.2227f, 1.2764f, 1.6836f, 1.7549f, 1.5635f, 2.1934f, 0.9653f, 1.0566f,
        0.8418f, 0.7729f, 1.8955f, 0.9468f, 0.7998f, 0.45f, 0.7197f, 0.6938f,
        2.9609f, 2.7695f, 3.0488f, 2.1094f, 3.2754f, 3.1621f, 2.2812f, 2.6133f};
    const uint32_t ntok = ph * 2u * pw * 2u;
    for (uint32_t t = 0; t < ntok; ++t) {
      float* p = vae_tokens.data() + static_cast<size_t>(t) * 24u;
      for (uint32_t c = 0; c < 24u; ++c) p[c] = p[c] * kStd[c] + kMean[c];
    }
  }
  felsic::video::H3ImageVaeLoader vae_loader;
  if (!vae_loader.load_index(vae_path, err)) {
    std::cerr << "VAE load_index failed: " << err << "\n";
    return 1;
  }
  const auto tv0 = std::chrono::steady_clock::now();
  const uint32_t lat_h = ph * 2u;
  const uint32_t lat_w = pw * 2u;
  const uint32_t img_h = lat_h * 16u;
  const uint32_t img_w = lat_w * 16u;
  felsic::video::H3VaeDecoder vae(vae_loader);
  std::vector<uint8_t> rgb;
  uint32_t ow = img_w, oh = img_h;

  if (lat_h <= 16u && lat_w <= 16u) {
    std::vector<float> rgb_patches;
    if (!vae.decode_tokens_cuda_f32(vae_tokens.data(), lat_h * lat_w, rgb_patches, err, gpu, 1u, lat_h, lat_w)) {
      std::cerr << "VAE decode failed: " << err << "\n";
      return 1;
    }
    if (!felsic::video::unpatchify_h3_image_to_rgb24(rgb_patches.data(), lat_h, lat_w, rgb, ow, oh)) {
      std::cerr << "Postprocess failed\n";
      return 1;
    }
  } else {
    // MiniMax-H3 ViT-VAE is trained for 16x16 latent (256x256 px) tiles.
    // Decode overlapping 16x16 latent tiles with stride 8 and blend smoothly.
    constexpr uint32_t kTile = 16u;
    constexpr uint32_t kStride = 8u;
    auto build_starts = [](uint32_t full) -> std::vector<uint32_t> {
      if (full <= kTile) return {0u};
      std::vector<uint32_t> st;
      for (uint32_t s = 0u; s + kTile < full; s += kStride) st.push_back(s);
      const uint32_t last = full - kTile;
      if (st.empty() || st.back() != last) st.push_back(last);
      return st;
    };
    const auto ys = build_starts(lat_h);
    const auto xs = build_starts(lat_w);
    std::vector<float> acc(static_cast<size_t>(img_h) * img_w * 3u, 0.0f);
    std::vector<float> wacc(static_cast<size_t>(img_h) * img_w, 0.0f);
    std::vector<float> tile_in(static_cast<size_t>(kTile) * kTile * 24u);
    std::vector<float> tile_out;
    constexpr float kBlendPx = 64.0f;

    for (size_t iy = 0; iy < ys.size(); ++iy) {
      const uint32_t y0 = ys[iy];
      const uint32_t th = std::min(kTile, lat_h - y0);
      for (size_t ix = 0; ix < xs.size(); ++ix) {
        const uint32_t x0 = xs[ix];
        const uint32_t tw = std::min(kTile, lat_w - x0);
        for (uint32_t y = 0; y < th; ++y) {
          for (uint32_t x = 0; x < tw; ++x) {
            const float* src = vae_tokens.data() + ((static_cast<size_t>(y0 + y) * lat_w) + (x0 + x)) * 24u;
            float* dst = tile_in.data() + (static_cast<size_t>(y) * tw + x) * 24u;
            std::memcpy(dst, src, 24u * sizeof(float));
          }
        }
        if (!vae.decode_tokens_cuda_f32(tile_in.data(), th * tw, tile_out, err, gpu, 1u, th, tw)) {
          std::cerr << "VAE tiled decode failed: " << err << "\n";
          return 1;
        }
        const uint32_t py_full = th * 16u;
        const uint32_t px_full = tw * 16u;
        for (uint32_t yb = 0; yb < th; ++yb) {
          for (uint32_t xb = 0; xb < tw; ++xb) {
            const float* p = tile_out.data() + (static_cast<size_t>(yb) * tw + xb) * 768u;
            for (uint32_t py = 0; py < 16u; ++py) {
              const uint32_t ly = yb * 16u + py;
              const uint32_t oy = y0 * 16u + ly;
              float wy = 1.0f;
              if (iy > 0) wy = std::min(wy, (static_cast<float>(ly) + 0.5f) / kBlendPx);
              if (iy + 1u < ys.size()) wy = std::min(wy, (static_cast<float>(py_full - 1u - ly) + 0.5f) / kBlendPx);
              wy = std::clamp(wy, 0.0f, 1.0f);
              for (uint32_t px = 0; px < 16u; ++px) {
                const uint32_t lx = xb * 16u + px;
                const uint32_t ox = x0 * 16u + lx;
                float wx = 1.0f;
                if (ix > 0) wx = std::min(wx, (static_cast<float>(lx) + 0.5f) / kBlendPx);
                if (ix + 1u < xs.size()) wx = std::min(wx, (static_cast<float>(px_full - 1u - lx) + 0.5f) / kBlendPx);
                wx = std::clamp(wx, 0.0f, 1.0f);
                const float w = wy * wx;
                const size_t oidx = static_cast<size_t>(oy) * img_w + ox;
                const size_t off = static_cast<size_t>(py) * 16u + px;
                acc[oidx * 3u + 0u] += w * p[0u * 256u + off];
                acc[oidx * 3u + 1u] += w * p[1u * 256u + off];
                acc[oidx * 3u + 2u] += w * p[2u * 256u + off];
                wacc[oidx] += w;
              }
            }
          }
        }
      }
    }
    static constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
    static constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};
    rgb.resize(static_cast<size_t>(img_h) * img_w * 3u);
    for (size_t i = 0; i < static_cast<size_t>(img_h) * img_w; ++i) {
      const float inv = (wacc[i] > 0.0f) ? (1.0f / wacc[i]) : 1.0f;
      for (uint32_t c = 0; c < 3u; ++c) {
        const float v = acc[i * 3u + c] * inv;
        const float u = std::isfinite(v) ? std::clamp(v * kStd[c] + kMean[c], 0.0f, 1.0f) : 0.0f;
        rgb[i * 3u + c] = static_cast<uint8_t>(std::clamp(std::lround(u * 255.0f), 0L, 255L));
      }
    }
    std::cout << "[H3] Image ViT-VAE decoded " << (ys.size() * xs.size()) << " overlapping 256x256 tiles\n";
  }
  const auto tv1 = std::chrono::steady_clock::now();
  std::cout << "[H3] Image ViT-VAE total decode time: "
            << std::chrono::duration<double>(tv1 - tv0).count() << " s\n";

  if (!felsic::image::write_rgb_png(out_path, rgb.data(), ow, oh)) {
    std::cerr << "PNG write failed\n";
    return 1;
  }
  const auto t_end = std::chrono::steady_clock::now();
  std::cout << "[H3] Wrote native PNG " << out_path << " (" << ow << "x" << oh << ") in "
            << std::chrono::duration<double>(t_end - t_start).count() << " s total.\n";
  return 0;
}
