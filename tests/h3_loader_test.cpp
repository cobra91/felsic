// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/video/h3_config.hpp"
#include "felsic/video/h3_dit_runner.hpp"
#include "felsic/video/h3_postprocess.hpp"
#include "felsic/video/h3_qwen3vl_runner.hpp"
#include "felsic/video/h3_vae.hpp"
#include "felsic/video/h3_vae_decoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

void write_le_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_le_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_gguf_str(std::ofstream& f, const std::string& s) {
  write_le_u64(f, s.size());
  f.write(s.data(), static_cast<std::streamsize>(s.size()));
}
void write_tensor(std::ofstream& f, const std::string& name, uint32_t dims) {
  write_gguf_str(f, name);
  write_le_u32(f, dims);
  for (uint32_t i = 0; i < dims; ++i) write_le_u64(f, 8);
  write_le_u32(f, 0); // type F32
  write_le_u64(f, 0); // offset
}

} // namespace

int main() {
  // 1. Missing file fails gracefully.
  const auto miss = felsic::video::audit_h3_gguf("nonexistent_h3_file_12345.gguf");
  if (miss.ok || miss.error != "cannot_open_h3_gguf") {
    std::cerr << "FAIL missing file check\n";
    return 1;
  }

  // 2. Synthetic valid MiniMax-H3 video GGUF header passes audit.
  const auto tmp = std::filesystem::temp_directory_path() / "felsic_h3_synth_test.gguf";
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    f.write("GGUF", 4);
    write_le_u32(f, 3); // version
    write_le_u64(f, 4); // tensor_count
    write_le_u64(f, 1); // kv_count
    write_gguf_str(f, "general.architecture");
    write_le_u32(f, 8); // string
    write_gguf_str(f, "ltx2");
    write_tensor(f, "video_patch_proj.weight", 2);
    write_tensor(f, "audio_patch_proj.weight", 2);
    write_tensor(f, "adaln_t_table", 2);
    write_tensor(f, "blocks.49.attn.q.weight", 2);
  }
  const auto ok = felsic::video::audit_h3_gguf(tmp.string());
  std::error_code ec;
  std::filesystem::remove(tmp, ec);
  if (!ok.ok || ok.architecture != "ltx2" || !ok.has_video_patch_proj ||
      !ok.has_audio_patch_proj || !ok.has_adaln_t_table || ok.block_count != 50) {
    std::cerr << "FAIL synthetic H3 GGUF audit: ok=" << ok.ok << " err=" << ok.error
              << " blocks=" << ok.block_count << "\n";
    return 1;
  }
  std::cout << "[PASS] h3_loader_test synthetic GGUF audit (arch=" << ok.architecture
            << " blocks=" << ok.block_count << ")\n";

  // 3. Synthetic 1-block MiniMax-H3 Image ViT-VAE SafeTensors test (portable for CI).
  const auto tmp_vae = std::filesystem::temp_directory_path() / "felsic_h3_vae_synth.safetensors";
  {
    const std::string hdr =
        "{"
        "\"post_quant_conv.weight\":{\"dtype\":\"F16\",\"shape\":[2,2],\"data_offsets\":[0,8]},"
        "\"post_quant_conv.bias\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[8,12]},"
        "\"decoder.x_embedder.weight\":{\"dtype\":\"F16\",\"shape\":[4,2],\"data_offsets\":[12,28]},"
        "\"decoder.x_embedder.bias\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[28,36]},"
        "\"decoder.register_tokens\":{\"dtype\":\"F16\",\"shape\":[1,2,4],\"data_offsets\":[36,52]},"
        "\"decoder.norm_out.weight\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[52,60]},"
        "\"decoder.norm_out.bias\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[60,68]},"
        "\"decoder.proj_out.weight\":{\"dtype\":\"F16\",\"shape\":[6,4],\"data_offsets\":[68,116]},"
        "\"decoder.proj_out.bias\":{\"dtype\":\"F16\",\"shape\":[6],\"data_offsets\":[116,128]},"
        "\"decoder.transformer_blocks.0.norm1.weight\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[128,136]},"
        "\"decoder.transformer_blocks.0.norm2.weight\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[136,144]},"
        "\"decoder.transformer_blocks.0.scale1\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[144,152]},"
        "\"decoder.transformer_blocks.0.scale2\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[152,160]},"
        "\"decoder.transformer_blocks.0.attn.to_qkv.weight\":{\"dtype\":\"F16\",\"shape\":[12,4],\"data_offsets\":[160,256]},"
        "\"decoder.transformer_blocks.0.attn.to_qkv.bias\":{\"dtype\":\"F16\",\"shape\":[12],\"data_offsets\":[256,280]},"
        "\"decoder.transformer_blocks.0.attn.to_out.weight\":{\"dtype\":\"F16\",\"shape\":[4,4],\"data_offsets\":[280,312]},"
        "\"decoder.transformer_blocks.0.attn.to_out.bias\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[312,320]},"
        "\"decoder.transformer_blocks.0.ff.w1.weight\":{\"dtype\":\"F16\",\"shape\":[8,4],\"data_offsets\":[320,384]},"
        "\"decoder.transformer_blocks.0.ff.w1.bias\":{\"dtype\":\"F16\",\"shape\":[8],\"data_offsets\":[384,400]},"
        "\"decoder.transformer_blocks.0.ff.w2.weight\":{\"dtype\":\"F16\",\"shape\":[4,4],\"data_offsets\":[400,432]},"
        "\"decoder.transformer_blocks.0.ff.w2.bias\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[432,440]}"
        "}";
    std::ofstream f(tmp_vae, std::ios::binary | std::ios::trunc);
    write_le_u64(f, hdr.size());
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    std::string zeros(440, '\0');
    f.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
  }
  const auto sva = felsic::video::audit_h3_image_vae_safetensors(tmp_vae.string());
  felsic::video::H3ImageVaeLoader sloader;
  std::string serr;
  const bool sload_ok = sloader.load_index(tmp_vae.string(), serr);
  std::vector<uint16_t> buf;
  const bool sread_ok = sload_ok && sloader.read_tensor_f16(sloader.blocks()[0].norm1_w, buf, serr) && buf.size() == 4;
  std::filesystem::remove(tmp_vae, ec);
  if (!sva.ok || sva.num_blocks != 1 || sva.hidden_dim != 4 || sva.proj_out_dim != 6 ||
      !sload_ok || !sread_ok) {
    std::cerr << "FAIL synthetic H3 Image VAE test: audit=" << sva.ok << " load=" << sload_ok
              << " read=" << sread_ok << " err=" << serr << "\n";
    return 1;
  }
  std::cout << "[PASS] h3_loader_test synthetic Image ViT-VAE audit/index/read\n";

  // 3b. Image & Video unpatchify mapping + ImageNet unnorm + NaN clamping tests.
  {
    std::vector<float> img_p(2u * 2u * 768u, 0.0f);
    img_p[0u * 256u + 0u] = 1.0f;       // R = round((1.0 * 0.229 + 0.485) * 255) = 182
    img_p[1u * 256u + 0u] = -1.0f;      // G = round((-1.0 * 0.224 + 0.456) * 255) = 59
    img_p[2u * 256u + 0u] = std::numeric_limits<float>::quiet_NaN(); // B = 0 (NaN clamped)
    std::vector<uint8_t> rgb;
    uint32_t w = 0, h = 0;
    if (!felsic::video::unpatchify_h3_image_to_rgb24(img_p.data(), 2u, 2u, rgb, w, h) ||
        w != 32u || h != 32u || rgb.size() != 32u * 32u * 3u ||
        rgb[0] != 182u || rgb[1] != 59u || rgb[2] != 0u) {
      std::cerr << "FAIL unpatchify_h3_image_to_rgb24\n";
      return 1;
    }
    std::vector<float> vid_p(2u * 3072u, 1.0f);
    std::vector<uint8_t> vrgb;
    uint32_t frames = 0, vw = 0, vh = 0;
    if (!felsic::video::unpatchify_h3_video_to_rgb24(vid_p.data(), 2u, 1u, 1u, vrgb, frames, vw, vh) ||
        frames != 8u || vw != 16u || vh != 16u || vrgb.size() != 8u * 16u * 16u * 3u ||
        vrgb[0] != 182u) {
      std::cerr << "FAIL unpatchify_h3_video_to_rgb24\n";
      return 1;
    }
    std::cout << "[PASS] h3_postprocess unpatchify image (32x32) + video (8x16x16)\n";
  }

  // 4. Optional real local MiniMax-H3 Image & Video ViT-VAE checks via env vars.
  if (const char* env_vae = std::getenv("FELSIC_H3_VAE_PATH")) {
    if (env_vae[0] != '\0' && std::filesystem::exists(env_vae, ec) && !ec) {
      const auto va = felsic::video::audit_h3_image_vae_safetensors(env_vae);
      felsic::video::H3ImageVaeLoader loader;
      std::string verr;
      if (!va.ok || va.num_blocks != 24 || va.hidden_dim != 1024 || va.proj_out_dim != 768 ||
          !loader.load_index(env_vae, verr) || loader.num_blocks() != 24) {
        std::cerr << "FAIL local H3 Image VAE check: " << va.error << " " << verr << "\n";
        return 1;
      }
      std::cout << "[PASS] h3_loader_test local Image ViT-VAE indexed ("
                << loader.num_blocks() << " blocks, dim=" << loader.hidden_dim()
                << ", proj_out=" << loader.proj_out_dim() << ")\n";
#ifdef FELSIC_KERNELS_CUDA
      // Smoke test: run all 24 real F16 ViT-VAE blocks on RTX 5080 (4 latent tokens).
      std::vector<float> lat(4u * 24u, 0.05f);
      std::vector<float> patches;
      felsic::video::H3VaeDecoder dec(loader);
      if (!dec.decode_tokens_cuda_f32(lat.data(), 4u, patches, verr, 0) ||
          patches.size() != 4u * 768u) {
        std::cerr << "FAIL local H3 Image ViT-VAE GPU decode: " << verr << "\n";
        return 1;
      }
      float max_abs = 0.0f;
      for (float v : patches) {
        if (!std::isfinite(v)) {
          std::cerr << "FAIL non-finite output in H3 Image ViT-VAE GPU decode\n";
          return 1;
        }
        const float a = std::fabs(v);
        if (a > max_abs) max_abs = a;
      }
      std::cout << "[PASS] h3_vae_decoder local 24-block GPU decode (tokens=4, out="
                << patches.size() << ", max_abs=" << max_abs << ")\n";
#endif
    }
  }
  if (const char* env_vvae = std::getenv("FELSIC_H3_VID_VAE_PATH")) {
    if (env_vvae[0] != '\0' && std::filesystem::exists(env_vvae, ec) && !ec) {
      const auto va = felsic::video::audit_h3_image_vae_safetensors(env_vvae);
      felsic::video::H3ImageVaeLoader loader;
      std::string verr;
      if (!va.ok || !va.has_latents_stats || va.num_blocks != 36 || va.hidden_dim != 2048 ||
          va.proj_out_dim != 3072 || !loader.load_index(env_vvae, verr) ||
          loader.num_blocks() != 36 || !loader.has_latents_stats()) {
        std::cerr << "FAIL local H3 Video VAE check: " << va.error << " " << verr << "\n";
        return 1;
      }
      std::cout << "[PASS] h3_loader_test local Video ViT-VAE indexed ("
                << loader.num_blocks() << " blocks, dim=" << loader.hidden_dim()
                << ", proj_out=" << loader.proj_out_dim() << ", latents_stats=true)\n";
#ifdef FELSIC_KERNELS_CUDA
      // Smoke test: run all 36 real F16 Video ViT-VAE blocks on RTX 5080 (2 latent tokens).
      std::vector<float> vlat(2u * 24u, 0.05f);
      std::vector<float> vpatches;
      felsic::video::H3VaeDecoder vdec(loader);
      if (!vdec.decode_tokens_cuda_f32(vlat.data(), 2u, vpatches, verr, 0) ||
          vpatches.size() != 2u * 3072u) {
        std::cerr << "FAIL local H3 Video ViT-VAE GPU decode: " << verr << "\n";
        return 1;
      }
      float vmax = 0.0f;
      for (float v : vpatches) {
        if (!std::isfinite(v)) {
          std::cerr << "FAIL non-finite output in H3 Video ViT-VAE GPU decode\n";
          return 1;
        }
        const float a = std::fabs(v);
        if (a > vmax) vmax = a;
      }
      std::cout << "[PASS] h3_vae_decoder local 36-block VIDEO GPU decode (tokens=2, out="
                << vpatches.size() << ", max_abs=" << vmax << ")\n";
#endif
    }
  }
  if (const char* env_img = std::getenv("FELSIC_H3_IMG_DIT_PATH")) {
    if (env_img[0] != '\0' && std::filesystem::exists(env_img, ec) && !ec) {
      const auto a = felsic::video::audit_h3_gguf(env_img);
      if (!a.ok || a.architecture != "hyvid" || !a.has_video_patch_proj ||
          !a.has_adaln_t_table || !a.has_token_refiner || a.block_count == 0) {
        std::cerr << "FAIL local H3 Image DiT audit: " << a.error << " arch=" << a.architecture
                  << " blocks=" << a.block_count << "\n";
        return 1;
      }
      std::cout << "[PASS] h3_loader_test local H3 Image DiT audited (arch=" << a.architecture
                << " tensors=" << a.tensor_count << " blocks=" << a.block_count << ")\n";
#ifdef FELSIC_KERNELS_CUDA
      felsic::video::H3DitRunner img_dit(env_img, 0);
      std::string derr;
      if (!img_dit.load_index(derr) || img_dit.num_blocks() != 50) {
        std::cerr << "FAIL H3 Image DiT load_index: " << derr << "\n";
        return 1;
      }
      std::vector<float> vlat(2u * 96u, 0.05f), tcond(4u * 5120u, 0.01f), vvel;
      if (!img_dit.predict_velocity_f32(vlat.data(), 2u, nullptr, tcond.data(), 4u, 0.5f, vvel, derr, nullptr, 0, nullptr, 2u) ||
          vvel.size() != 2u * img_dit.video_out_dim()) {
        std::cerr << "FAIL H3 Image DiT forward: " << derr << "\n";
        return 1;
      }
      float dmax = 0.0f;
      for (float v : vvel) {
        if (!std::isfinite(v)) { std::cerr << "FAIL non-finite H3 Image DiT output\n"; return 1; }
        dmax = std::max(dmax, std::fabs(v));
      }
      std::cout << "[PASS] h3_dit_runner IMAGE forward (blocks=2/50, out=" << vvel.size()
                << ", out_dim=" << img_dit.video_out_dim() << ", max_abs=" << dmax << ")\n";
#endif
    }
  }
  if (const char* env_vid = std::getenv("FELSIC_H3_VID_DIT_PATH")) {
    if (env_vid[0] != '\0' && std::filesystem::exists(env_vid, ec) && !ec) {
      const auto a = felsic::video::audit_h3_gguf(env_vid);
      if (!a.ok || a.architecture != "ltx2" || !a.has_video_patch_proj ||
          !a.has_audio_patch_proj || !a.has_adaln_t_table || !a.has_token_refiner || a.block_count == 0) {
        std::cerr << "FAIL local H3 Video DiT audit: " << a.error << " arch=" << a.architecture
                  << " blocks=" << a.block_count << "\n";
        return 1;
      }
      std::cout << "[PASS] h3_loader_test local H3 Video DiT audited (arch=" << a.architecture
                << " tensors=" << a.tensor_count << " blocks=" << a.block_count << ")\n";
#ifdef FELSIC_KERNELS_CUDA
      felsic::video::H3DitRunner vid_dit(env_vid, 0);
      std::string derr;
      if (!vid_dit.load_index(derr) || !vid_dit.has_audio() || vid_dit.num_blocks() != 50) {
        std::cerr << "FAIL H3 Video DiT load_index: " << derr << "\n";
        return 1;
      }
      std::vector<float> vlat(2u * 96u, 0.05f), alat(2u * 32u, 0.02f), tcond(4u * 5120u, 0.01f), vvel, avel;
      if (!vid_dit.predict_velocity_f32(vlat.data(), 2u, nullptr, tcond.data(), 4u, 0.5f, vvel, derr,
                                        alat.data(), 2u, &avel, 2u) ||
          vvel.size() != 2u * vid_dit.video_out_dim() || avel.size() != 2u * 32u) {
        std::cerr << "FAIL H3 Video DiT forward: " << derr << "\n";
        return 1;
      }
      float vmax = 0.0f, amax = 0.0f;
      for (float v : vvel) {
        if (!std::isfinite(v)) { std::cerr << "FAIL non-finite H3 Video DiT output\n"; return 1; }
        vmax = std::max(vmax, std::fabs(v));
      }
      for (float v : avel) {
        if (!std::isfinite(v)) { std::cerr << "FAIL non-finite H3 Audio DiT output\n"; return 1; }
        amax = std::max(amax, std::fabs(v));
      }
      std::cout << "[PASS] h3_dit_runner VIDEO+AUDIO forward (blocks=2/50, vid_out=" << vvel.size()
                << ", aud_out=" << avel.size() << ", vmax=" << vmax << ", amax=" << amax << ")\n";
#endif
    }
  }
  if (const char* env_te = std::getenv("FELSIC_H3_TE_PATH")) {
    if (env_te[0] != '\0' && std::filesystem::exists(env_te, ec) && !ec) {
      felsic::image::Qwen3TextEncoderLoader te_loader;
      std::string terr;
      if (!te_loader.load_gguf(env_te, terr)) {
        std::cerr << "FAIL Qwen3-VL-32B load_gguf: " << terr << "\n";
        return 1;
      }
      const auto ids = te_loader.encode("A cozy cabin in snowy mountains at sunset.");
      if (ids.empty()) {
        std::cerr << "FAIL Qwen3-VL-32B encode returned empty token list\n";
        return 1;
      }
      std::cout << "[PASS] h3_qwen3vl loaded (blocks=" << te_loader.config().block_count
                << " emb=" << te_loader.config().embedding_length
                << " tokens=" << ids.size() << ")\n";
#ifdef FELSIC_KERNELS_CUDA
      std::vector<float> hidden;
      felsic::video::H3Qwen3VlRunner runner(te_loader);
      if (!runner.encode_conditioning_f32(ids, hidden, terr, 0) ||
          hidden.size() != ids.size() * te_loader.config().embedding_length) {
        std::cerr << "FAIL Qwen3-VL-32B GPU encode: " << terr << "\n";
        return 1;
      }
      float max_abs = 0.0f;
      for (float v : hidden) {
        if (!std::isfinite(v)) {
          std::cerr << "FAIL non-finite hidden state in Qwen3-VL-32B\n";
          return 1;
        }
        const float a = std::fabs(v);
        if (a > max_abs) max_abs = a;
      }
      std::cout << "[PASS] h3_qwen3vl 50-layer GPU encode (out=" << hidden.size()
                << ", max_abs=" << max_abs << ")\n";
#endif
    }
  }
  return 0;
}
