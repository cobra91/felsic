// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/qwen3_loader.hpp"
#include "felsic/video/h3_audio_vae.hpp"
#include "felsic/video/h3_dit_runner.hpp"
#include "felsic/video/h3_postprocess.hpp"
#include "felsic/video/h3_qwen3vl_runner.hpp"
#include "felsic/video/h3_vae.hpp"
#include "felsic/video/h3_vae_decoder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace {

inline float f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) bits = sign;
    else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0) { m <<= 1; --e; }
      m &= 0x3FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

void unpack_video_patches_to_vae_tokens(const float* patches, uint32_t pt, uint32_t ph, uint32_t pw,
                                        std::vector<float>& out_tokens) {
  const uint32_t H = ph * 2u;
  const uint32_t W = pw * 2u;
  out_tokens.assign(static_cast<size_t>(pt) * H * W * 24u, 0.0f);
  for (uint32_t t = 0; t < pt; ++t) {
    for (uint32_t y = 0; y < ph; ++y) {
      for (uint32_t x = 0; x < pw; ++x) {
        const float* p = patches + ((static_cast<size_t>(t) * ph + y) * pw + x) * 96u;
        for (uint32_t py = 0; py < 2u; ++py) {
          for (uint32_t px = 0; px < 2u; ++px) {
            float* dst = out_tokens.data() + ((static_cast<size_t>(t) * H + (y * 2u + py)) * W + (x * 2u + px)) * 24u;
            for (uint32_t c = 0; c < 24u; ++c) dst[c] = p[c * 4u + py * 2u + px];
          }
        }
      }
    }
  }
}

float h3_shift(float s, float shift) noexcept {
  return (shift * s) / (1.0f + (shift - 1.0f) * s);
}

bool try_parse_u32(const char* s, uint32_t& out) noexcept {
  if (!s || *s == '\0') return false;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s, &end, 10);
  if (end == s || *end != '\0' || v > std::numeric_limits<uint32_t>::max()) return false;
  out = static_cast<uint32_t>(v);
  return true;
}

bool try_parse_i32(const char* s, int& out) noexcept {
  if (!s || *s == '\0') return false;
  char* end = nullptr;
  const long long v = std::strtoll(s, &end, 10);
  if (end == s || *end != '\0' || v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
  out = static_cast<int>(v);
  return true;
}

#ifdef _WIN32
std::string quote_win_arg(const std::string& arg) {
  std::string out = "\"";
  size_t bs = 0;
  for (char c : arg) {
    if (c == '\\') {
      ++bs;
    } else if (c == '"') {
      out.append(bs * 2u + 1u, '\\');
      out.push_back('"');
      bs = 0;
    } else {
      out.append(bs, '\\');
      out.push_back(c);
      bs = 0;
    }
  }
  out.append(bs * 2u, '\\');
  out.push_back('"');
  return out;
}
#endif

int run_process_no_shell(const std::string& exe, const std::vector<std::string>& args) {
#ifdef _WIN32
  std::string cmdline = quote_win_arg(exe);
  for (const auto& a : args) {
    cmdline.push_back(' ');
    cmdline += quote_win_arg(a);
  }
  std::vector<char> buf(cmdline.begin(), cmdline.end());
  buf.push_back('\0');
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  if (!CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
    return -1;
  }
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  return static_cast<int>(code);
#else
  std::vector<char*> argv;
  argv.reserve(args.size() + 2u);
  argv.push_back(const_cast<char*>(exe.c_str()));
  for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);
  pid_t pid = -1;
  if (posix_spawnp(&pid, exe.c_str(), nullptr, nullptr, argv.data(), environ) != 0) return -1;
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

} // namespace

int main(int argc, char** argv) {
  std::string te_path;
  std::string dit_path;
  std::string vvae_path;
  std::string avae_path;
  std::string ffmpeg = "ffmpeg";
  std::string prompt = "A cozy wooden cabin in snowy mountains at sunset, smoke rising from chimney, gentle wind sound, photorealistic";
  std::string out_mp4 = "outputs/h3_native_video_audio.mp4";
  uint32_t width = 128;
  uint32_t height = 128;
  uint32_t pt = 4;        // 4 * 4 = 16 frames (0.67 s @ 24 fps) default for fast verify; pass --pt 31 for 5.17 s!
  uint32_t steps = 4;
  uint32_t seed = 42;
  uint32_t max_blocks = 0;
  int gpu = 0;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--te" && i + 1 < argc) te_path = argv[++i];
    else if (a == "--dit" && i + 1 < argc) dit_path = argv[++i];
    else if (a == "--vvae" && i + 1 < argc) vvae_path = argv[++i];
    else if (a == "--avae" && i + 1 < argc) avae_path = argv[++i];
    else if (a == "--ffmpeg" && i + 1 < argc) ffmpeg = argv[++i];
    else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_mp4 = argv[++i];
    else if (a == "--width" && i + 1 < argc) { if (!try_parse_u32(argv[++i], width)) { std::cerr << "Invalid --width\n"; return 1; } }
    else if (a == "--height" && i + 1 < argc) { if (!try_parse_u32(argv[++i], height)) { std::cerr << "Invalid --height\n"; return 1; } }
    else if (a == "--pt" && i + 1 < argc) { if (!try_parse_u32(argv[++i], pt)) { std::cerr << "Invalid --pt\n"; return 1; } }
    else if (a == "--steps" && i + 1 < argc) { if (!try_parse_u32(argv[++i], steps)) { std::cerr << "Invalid --steps\n"; return 1; } }
    else if (a == "--seed" && i + 1 < argc) { if (!try_parse_u32(argv[++i], seed)) { std::cerr << "Invalid --seed\n"; return 1; } }
    else if (a == "--max-blocks" && i + 1 < argc) { if (!try_parse_u32(argv[++i], max_blocks)) { std::cerr << "Invalid --max-blocks\n"; return 1; } }
    else if (a == "--gpu" && i + 1 < argc) { if (!try_parse_i32(argv[++i], gpu)) { std::cerr << "Invalid --gpu\n"; return 1; } }
  }

  if (te_path.empty() || dit_path.empty() || vvae_path.empty() || avae_path.empty()) {
    std::cerr << "Usage: felsic_h3_video_gen --te <qwen3vl.gguf> --dit <h3_ltx2.gguf> --vvae <video_vae.safetensors> --avae <audio_vae.safetensors> [options]\n";
    return 1;
  }

  if (width < 64 || height < 64 || (width % 32) != 0 || (height % 32) != 0 || pt == 0 || steps == 0) {
    std::cerr << "Invalid dims/pt/steps\n";
    return 1;
  }

  const auto t_start = std::chrono::steady_clock::now();
  std::string err;

  // 1. Qwen3-VL-32B text conditioning
  felsic::image::Qwen3TextEncoderLoader te_loader;
  if (!te_loader.load_gguf(te_path, err)) { std::cerr << "TE load: " << err << "\n"; return 1; }
  const std::string wrapped = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
  const auto ids = te_loader.encode(wrapped);
  if (ids.empty()) { std::cerr << "TE empty ids\n"; return 1; }
  std::vector<float> cond;
  felsic::video::H3Qwen3VlRunner te(te_loader);
  const auto t1 = std::chrono::steady_clock::now();
  if (!te.encode_conditioning_f32(ids, cond, err, gpu)) { std::cerr << "TE fwd: " << err << "\n"; return 1; }
  std::cout << "[H3-VID] Qwen3-VL-32B encoded " << ids.size() << " tokens in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() << " s\n";

  // 2. Initialize video [pt * ph * pw, 96] + stereo audio [2 * aud_t, 32] latents
  const uint32_t ph = height / 32u;
  const uint32_t pw = width / 32u;
  const uint64_t vid_tokens_u64 = static_cast<uint64_t>(pt) * ph * pw;
  const uint64_t num_frames_u64 = static_cast<uint64_t>(pt) * 4u;
  if (vid_tokens_u64 == 0u || vid_tokens_u64 > std::numeric_limits<uint32_t>::max() / 4u ||
      num_frames_u64 > std::numeric_limits<uint32_t>::max()) {
    std::cerr << "Dimensions overflow\n";
    return 1;
  }
  const uint32_t vid_tokens = static_cast<uint32_t>(vid_tokens_u64);
  const uint32_t num_frames = static_cast<uint32_t>(num_frames_u64);
  const double duration_s = static_cast<double>(num_frames) / 24.0;
  // 40 audio latent frames per second (800 samples @ 32 kHz)
  const uint32_t aud_t = std::max<uint32_t>(1u, static_cast<uint32_t>(std::round(duration_s * 40.0)));
  const uint32_t aud_tokens = 2u * aud_t;

  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> vlat(static_cast<size_t>(vid_tokens) * 96u);
  std::vector<float> alat(static_cast<size_t>(aud_tokens) * 32u);
  for (auto& v : vlat) v = nd(rng);
  for (auto& v : alat) v = nd(rng);

  // Build exact 3D video coordinates [vid_tokens, 3]
  std::vector<float> vcoords(static_cast<size_t>(vid_tokens) * 3u);
  for (uint32_t t = 0; t < pt; ++t) {
    for (uint32_t y = 0; y < ph; ++y) {
      for (uint32_t x = 0; x < pw; ++x) {
        const size_t idx = (static_cast<size_t>(t) * ph + y) * pw + x;
        vcoords[idx * 3u + 0u] = static_cast<float>(t);
        vcoords[idx * 3u + 1u] = static_cast<float>(y);
        vcoords[idx * 3u + 2u] = static_cast<float>(x);
      }
    }
  }

  // 3. Joint Video+Audio DiT denoising (ltx2, flow shift 12.0 video / 3.0 audio)
  felsic::video::H3DitRunner dit(dit_path, gpu);
  if (!dit.load_index(err) || !dit.has_audio()) { std::cerr << "DiT load: " << err << "\n"; return 1; }
  std::vector<float> vvel, avel;
  for (uint32_t s = 0; s < steps; ++s) {
    const float lin_cur = 1.0f - static_cast<float>(s) / static_cast<float>(steps);
    const float lin_next = 1.0f - static_cast<float>(s + 1u) / static_cast<float>(steps);
    const float sv_cur = h3_shift(lin_cur, 12.0f), sv_next = h3_shift(lin_next, 12.0f);
    const float sa_cur = h3_shift(lin_cur, 3.0f), sa_next = h3_shift(lin_next, 3.0f);
    const float dt_v = sv_next - sv_cur;
    const float dt_a = sa_next - sa_cur;
    const float t_emb_v = 1.0f - sv_cur;

    const auto ts0 = std::chrono::steady_clock::now();
    if (!dit.predict_velocity_f32(vlat.data(), vid_tokens, vcoords.data(), cond.data(),
                                  static_cast<uint32_t>(ids.size()), t_emb_v, vvel, err,
                                  alat.data(), aud_tokens, &avel, max_blocks)) {
      std::cerr << "DiT step " << s << " failed: " << err << "\n";
      return 1;
    }
    for (size_t i = 0; i < vlat.size(); ++i) vlat[i] += dt_v * vvel[i];
    for (size_t i = 0; i < alat.size(); ++i) alat[i] += dt_a * avel[i];
    std::cout << "[H3-VID] DiT step " << (s + 1u) << "/" << steps << " (sv=" << sv_cur << ") in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count() << " s\n";
  }

  // 4. Decode Video ViT-VAE (36 blocks, FP16) + latents_mean/latents_std denorm
  dit.release_cache();
  std::vector<float> vae_tokens;
  unpack_video_patches_to_vae_tokens(vlat.data(), pt, ph, pw, vae_tokens);
  felsic::video::H3ImageVaeLoader vvae_loader;
  if (!vvae_loader.load_index(vvae_path, err)) { std::cerr << "VVAE load: " << err << "\n"; return 1; }
  const uint32_t lat_h = ph * 2u;
  const uint32_t lat_w = pw * 2u;
  if (vvae_loader.has_latents_stats()) {
    std::vector<uint16_t> mh, sh;
    if (!vvae_loader.read_tensor_f16(vvae_loader.latents_mean(), mh, err) ||
        !vvae_loader.read_tensor_f16(vvae_loader.latents_std(), sh, err) ||
        mh.size() != 24 || sh.size() != 24) {
      std::cerr << "VVAE latents_stats read/size failed: " << err << "\n";
      return 1;
    }
    const size_t ntok = static_cast<size_t>(pt) * lat_h * lat_w;
    for (size_t t = 0; t < ntok; ++t) {
      float* p = vae_tokens.data() + t * 24u;
      for (uint32_t c = 0; c < 24u; ++c) p[c] = p[c] * f16_to_f32(sh[c]) + f16_to_f32(mh[c]);
    }
  }
  const auto tv0 = std::chrono::steady_clock::now();
  felsic::video::H3VaeDecoder vvae(vvae_loader);
  std::vector<uint8_t> frames_rgb;
  uint32_t out_f = pt * 4u, out_w = lat_w * 16u, out_h = lat_h * 16u;

  if (lat_h <= 16u && lat_w <= 16u) {
    std::vector<float> vid_patches;
    if (!vvae.decode_tokens_cuda_f32(vae_tokens.data(), pt * lat_h * lat_w, vid_patches, err, gpu,
                                     pt, lat_h, lat_w)) {
      std::cerr << "VVAE decode failed: " << err << "\n";
      return 1;
    }
    if (!felsic::video::unpatchify_h3_video_to_rgb24(vid_patches.data(), pt, lat_h, lat_w,
                                                     frames_rgb, out_f, out_w, out_h)) {
      std::cerr << "Video unpatchify failed\n";
      return 1;
    }
  } else {
    // Spatial 16x16 latent (256x256 px) overlapping tile decode with stride 8 linear blend.
    constexpr uint32_t kTile = 16u;
    constexpr uint32_t kStride = 8u;
    constexpr float kBlendPx = 64.0f;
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
    const size_t frame_px = static_cast<size_t>(out_h) * out_w;
    std::vector<float> acc(static_cast<size_t>(out_f) * frame_px * 3u, 0.0f);
    std::vector<float> wacc(frame_px, 0.0f);
    std::vector<float> tile_in(static_cast<size_t>(pt) * kTile * kTile * 24u);
    std::vector<float> tile_out;

    for (size_t iy = 0; iy < ys.size(); ++iy) {
      const uint32_t y0 = ys[iy];
      const uint32_t th = std::min(kTile, lat_h - y0);
      for (size_t ix = 0; ix < xs.size(); ++ix) {
        const uint32_t x0 = xs[ix];
        const uint32_t tw = std::min(kTile, lat_w - x0);
        for (uint32_t tb = 0; tb < pt; ++tb) {
          for (uint32_t y = 0; y < th; ++y) {
            for (uint32_t x = 0; x < tw; ++x) {
              const float* src = vae_tokens.data() + ((static_cast<size_t>(tb) * lat_h + (y0 + y)) * lat_w + (x0 + x)) * 24u;
              float* dst = tile_in.data() + ((static_cast<size_t>(tb) * th + y) * tw + x) * 24u;
              std::memcpy(dst, src, 24u * sizeof(float));
            }
          }
        }
        if (!vvae.decode_tokens_cuda_f32(tile_in.data(), pt * th * tw, tile_out, err, gpu, pt, th, tw)) {
          std::cerr << "VVAE tiled decode failed: " << err << "\n";
          return 1;
        }
        const uint32_t py_full = th * 16u;
        const uint32_t px_full = tw * 16u;
        // Accumulate spatial weight mask once per tile (same for all frames).
        for (uint32_t ly = 0; ly < py_full; ++ly) {
          float wy = 1.0f;
          if (iy > 0) wy = std::min(wy, (static_cast<float>(ly) + 0.5f) / kBlendPx);
          if (iy + 1u < ys.size()) wy = std::min(wy, (static_cast<float>(py_full - 1u - ly) + 0.5f) / kBlendPx);
          wy = std::clamp(wy, 0.0f, 1.0f);
          const uint32_t oy = y0 * 16u + ly;
          for (uint32_t lx = 0; lx < px_full; ++lx) {
            float wx = 1.0f;
            if (ix > 0) wx = std::min(wx, (static_cast<float>(lx) + 0.5f) / kBlendPx);
            if (ix + 1u < xs.size()) wx = std::min(wx, (static_cast<float>(px_full - 1u - lx) + 0.5f) / kBlendPx);
            wx = std::clamp(wx, 0.0f, 1.0f);
            wacc[static_cast<size_t>(oy) * out_w + (x0 * 16u + lx)] += wy * wx;
          }
        }
        for (uint32_t tb = 0; tb < pt; ++tb) {
          for (uint32_t yb = 0; yb < th; ++yb) {
            for (uint32_t xb = 0; xb < tw; ++xb) {
              const float* p = tile_out.data() + ((static_cast<size_t>(tb) * th + yb) * tw + xb) * 3072u;
              for (uint32_t lt = 0; lt < 4u; ++lt) {
                const uint32_t f_idx = tb * 4u + lt;
                float* facc = acc.data() + static_cast<size_t>(f_idx) * frame_px * 3u;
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
                    const size_t oidx = (static_cast<size_t>(oy) * out_w + ox) * 3u;
                    const size_t off = static_cast<size_t>(lt) * 256u + static_cast<size_t>(py) * 16u + px;
                    facc[oidx + 0u] += w * p[0u * 1024u + off];
                    facc[oidx + 1u] += w * p[1u * 1024u + off];
                    facc[oidx + 2u] += w * p[2u * 1024u + off];
                  }
                }
              }
            }
          }
        }
      }
    }
    static constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
    static constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};
    frames_rgb.resize(static_cast<size_t>(out_f) * frame_px * 3u);
    for (uint32_t fi = 0; fi < out_f; ++fi) {
      const float* facc = acc.data() + static_cast<size_t>(fi) * frame_px * 3u;
      uint8_t* fdst = frames_rgb.data() + static_cast<size_t>(fi) * frame_px * 3u;
      for (size_t i = 0; i < frame_px; ++i) {
        const float inv = (wacc[i] > 0.0f) ? (1.0f / wacc[i]) : 1.0f;
        for (uint32_t c = 0; c < 3u; ++c) {
          const float v = facc[i * 3u + c] * inv;
          const float u = std::isfinite(v) ? std::clamp(v * kStd[c] + kMean[c], 0.0f, 1.0f) : 0.0f;
          fdst[i * 3u + c] = static_cast<uint8_t>(std::clamp(std::lround(u * 255.0f), 0L, 255L));
        }
      }
    }
    std::cout << "[H3-VID] Video ViT-VAE decoded " << (ys.size() * xs.size()) << " overlapping 256x256 spatial tiles\n";
  }
  std::cout << "[H3-VID] Video ViT-VAE (36 blocks) total decode time: "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count() << " s\n";

  // 5. Decode Stereo 32 kHz Audio VAE (BigVGAN)
  const auto ta0 = std::chrono::steady_clock::now();
  std::vector<float> wav_l, wav_r;
  if (!felsic::video::decode_h3_audio_vae_f32(avae_path, alat.data(), aud_t, wav_l, wav_r, err)) {
    std::cerr << "Audio VAE decode failed: " << err << "\n";
    return 1;
  }
  std::cout << "[H3-VID] Audio VAE decoded " << wav_l.size() << " stereo samples @ 32 kHz in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count() << " s\n";

  // 6. Write temporary rawvideo + WAV and mux to H.264/AAC MP4 via ffmpeg
  const std::string raw_vid = out_mp4 + ".rgb24";
  const std::string tmp_wav = out_mp4 + ".wav";
  {
    std::ofstream rf(raw_vid, std::ios::binary | std::ios::trunc);
    rf.write(reinterpret_cast<const char*>(frames_rgb.data()), static_cast<std::streamsize>(frames_rgb.size()));
    if (!rf.good()) { std::cerr << "rawvideo write failed\n"; return 1; }
  }
  if (!felsic::video::write_wav_stereo_pcm16(tmp_wav, wav_l.data(), wav_r.data(), wav_l.size(), 32000u)) {
    std::remove(raw_vid.c_str());
    std::cerr << "WAV write failed\n";
    return 1;
  }
  const int rc = run_process_no_shell(ffmpeg, {
      "-y",
      "-f", "rawvideo",
      "-pix_fmt", "rgb24",
      "-s", std::to_string(out_w) + "x" + std::to_string(out_h),
      "-r", "24",
      "-i", raw_vid,
      "-i", tmp_wav,
      "-c:v", "libx264",
      "-pix_fmt", "yuv420p",
      "-c:a", "aac",
      "-shortest",
      out_mp4,
  });
  std::remove(raw_vid.c_str());
  std::remove(tmp_wav.c_str());
  if (rc != 0) { std::cerr << "ffmpeg mux failed rc=" << rc << "\n"; return 1; }

  std::cout << "[H3-VID] Wrote native MP4+AAC " << out_mp4 << " (" << out_w << "x" << out_h
            << ", " << out_f << " frames @ 24 fps = " << duration_s << " s, 32 kHz stereo) in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() << " s total.\n";
  return 0;
}
