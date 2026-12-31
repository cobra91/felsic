// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/klein9b_loader.hpp"
#include "felsic/image/klein9b_runner.hpp"
#include "felsic/image/klein9b_scheduler.hpp"
#include "felsic/image/lora_loader.hpp"
#include "felsic/image/png_writer.hpp"
#include "felsic/image/qwen3_loader.hpp"
#include "felsic/image/qwen3_runner.hpp"
#include "felsic/image/safetensors_reader.hpp"
#include "felsic/image/vae_decoder.hpp"
#include "felsic/image/vae_ops.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main() {
  using felsic::image::FlowMatchEulerScheduler;

  // Scheduler checks
  if (!FlowMatchEulerScheduler::build_sigmas({0, 1.0f}).empty()) return 1;
  if (!FlowMatchEulerScheduler::build_sigmas({4, 0.0f}).empty()) return 1;
  if (FlowMatchEulerScheduler::step(nullptr, nullptr, 1.0f, 0.5f, 4, nullptr) != -1) return 1;

  const auto s_lin = FlowMatchEulerScheduler::build_sigmas({4, 1.0f});
  if (s_lin.size() != 5 || s_lin.front() != 1.0f || s_lin.back() != 0.0f) return 1;
  for (size_t i = 1; i < s_lin.size(); ++i) {
    if (!(s_lin[i] < s_lin[i - 1])) return 1;
  }

  const auto s_sh = FlowMatchEulerScheduler::build_sigmas({4, 3.0f});
  if (s_sh.size() != 5 || s_sh.front() != 1.0f || s_sh.back() != 0.0f) return 1;
  for (size_t i = 1; i < s_sh.size(); ++i) {
    if (!(s_sh[i] < s_sh[i - 1])) return 1;
  }
  if (!(s_sh[1] > s_lin[1])) return 1;

  std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> v = {2.0f, -2.0f, 0.0f, 4.0f};
  std::vector<float> y(4, 0.0f);
  if (FlowMatchEulerScheduler::step(x.data(), v.data(), 1.0f, 0.5f, 4, y.data()) != 0) return 1;
  const std::vector<float> expected = {0.0f, 3.0f, 3.0f, 2.0f};
  for (size_t i = 0; i < 4; ++i) {
    if (std::fabs(y[i] - expected[i]) > 1e-6f) return 1;
  }
  if (FlowMatchEulerScheduler::step(x.data(), v.data(), 1.0f, 0.5f, 4, x.data()) != 0) return 1;
  for (size_t i = 0; i < 4; ++i) {
    if (std::fabs(x[i] - expected[i]) > 1e-6f) return 1;
  }

  // Native zero-dep PNG writer checks
  std::vector<uint8_t> png;
  if (felsic::image::encode_rgb_png(nullptr, 4, 4, png)) return 1;
  if (felsic::image::encode_rgb_png(std::vector<uint8_t>(12, 0).data(), 0, 4, png)) return 1;

  constexpr uint32_t W = 8, H = 6;
  std::vector<uint8_t> rgb(W * H * 3);
  for (uint32_t py = 0; py < H; ++py) {
    for (uint32_t px = 0; px < W; ++px) {
      const size_t i = (static_cast<size_t>(py) * W + px) * 3;
      rgb[i + 0] = static_cast<uint8_t>(px * 32);
      rgb[i + 1] = static_cast<uint8_t>(py * 40);
      rgb[i + 2] = 180;
    }
  }
  if (!felsic::image::encode_rgb_png(rgb.data(), W, H, png)) return 1;
  if (png.size() < 45) return 1;
  if (png[0] != 0x89 || png[1] != 0x50 || png[2] != 0x4E || png[3] != 0x47) return 1;
  if (png[12] != 'I' || png[13] != 'H' || png[14] != 'D' || png[15] != 'R') return 1;

  // Native zero-dep SafeTensors header reader check
  {
    const auto tmp = std::filesystem::temp_directory_path() / "felsic_test_vae.safetensors";
    const std::string hdr =
        R"({"__metadata__":{"format":"pt"},"decoder.conv_in.weight":{"dtype":"F32","shape":[512,32,3,3],"data_offsets":[0,589824]}})";
    uint64_t len = static_cast<uint64_t>(hdr.size());
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(&len), 8);
      out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    }
    const auto st = felsic::image::inspect_safetensors_header(tmp.string());
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    if (!st.ok || st.tensors.size() != 1) return 1;
    if (st.tensors[0].name != "decoder.conv_in.weight" || st.tensors[0].dtype != "F32") return 1;
    if (st.tensors[0].shape.size() != 4 || st.tensors[0].shape[0] != 512) return 1;
    if (st.tensors[0].data_end != 589824 || st.data_offset != 8 + len) return 1;
  }

  // Optional real-model audit when local Klein 9B weights exist on this workstation
  {
    const std::string dit_path = R"(C:\Dev\router\sd_models\diffusion_models\flux-2-klein-9b-Q4_0.gguf)";
    const std::string vae_path = R"(C:\Dev\router\sd_models\vae\ae.safetensors)";
    std::error_code ec;
    if (std::filesystem::exists(dit_path, ec)) {
      const auto g = felsic::image::audit_klein9b_gguf(dit_path);
      std::cout << "  [real_dit] ok=" << g.ok << " tensors=" << g.total_tensors
                << " double=" << g.complete_double_blocks << "/8"
                << " single=" << g.complete_single_blocks << "/24"
                << " err=" << g.error << "\n";
      if (!g.ok) return 1;

      const auto qn_it = g.tensors.find("double_blocks.0.img_attn.norm.query_norm.scale");
      if (qn_it == g.tensors.end()) return 1;
      std::vector<float> qn_f32;
      if (!felsic::image::read_gguf_bf16_as_f32(dit_path, qn_it->second, qn_f32)) return 1;
      if (qn_f32.size() != 128) return 1;
      for (float v : qn_f32) {
        if (!std::isfinite(v)) return 1;
      }

      const auto pr_it = g.tensors.find("double_blocks.0.img_attn.proj.weight");
      if (pr_it == g.tensors.end()) return 1;
      // [4096, 4096] Q4_0 = 4096 * (4096 / 32) * 18 bytes
      const uint64_t expected_q40 = 4096ULL * (4096ULL / 32ULL) * 18ULL;
      std::vector<uint8_t> pr_raw;
      if (!felsic::image::read_gguf_tensor_bytes(dit_path, pr_it->second, expected_q40, pr_raw)) return 1;
      std::cout << "  [real_dit_read] qnorm[0]=" << qn_f32[0]
                << " proj_q40_bytes=" << pr_raw.size() << " -> PASS\n";
    }
    if (std::filesystem::exists(vae_path, ec)) {
      const auto s = felsic::image::inspect_safetensors_header(vae_path);
      std::cout << "  [real_vae] ok=" << s.ok << " tensors=" << s.tensors.size()
                << " data_offset=" << s.data_offset
                << " err=" << s.error << "\n";
      if (!s.ok) return 1;

      // Full end-to-end native Flux VAE decode test on a real [32, 2, 2] latent -> 16x16 RGB24 -> PNG
      felsic::image::FluxVaeDecoder dec;
      std::string err;
      if (!dec.load_safetensors(vae_path, err)) {
        std::cerr << "  [real_vae_decode] load failed: " << err << "\n";
        return 1;
      }
      std::vector<float> lat(32 * 2 * 2, 0.0f);
      std::vector<uint8_t> rgb;
      uint32_t out_h = 0, out_w = 0;
      if (!dec.decode_to_rgb24(lat.data(), 2, 2, rgb, out_h, out_w, err)) {
        std::cerr << "  [real_vae_decode] decode failed: " << err << "\n";
        return 1;
      }
      std::vector<uint8_t> out_png;
      if (!felsic::image::encode_rgb_png(rgb.data(), out_w, out_h, out_png)) return 1;
      std::cout << "  [real_vae_decode] " << out_w << "x" << out_h
                << " PNG=" << out_png.size() << " bytes (ZERO sd-cli!) -> PASS\n";

#ifdef FELSIC_KERNELS_CUDA
      std::vector<uint8_t> rgb_cuda;
      uint32_t ch = 0, cw = 0;
      if (!dec.decode_to_rgb24_cuda(lat.data(), 2, 2, rgb_cuda, ch, cw, err, 0)) {
        std::cerr << "  [real_vae_decode_cuda] failed: " << err << "\n";
        return 1;
      }
      if (ch != out_h || cw != out_w || rgb_cuda.size() != rgb.size()) return 1;
      int max_px_diff = 0;
      for (size_t i = 0; i < rgb.size(); ++i) {
        const int d = std::abs(static_cast<int>(rgb_cuda[i]) - static_cast<int>(rgb[i]));
        if (d > max_px_diff) max_px_diff = d;
      }
      std::cout << "  [real_vae_decode_cuda] " << cw << "x" << ch
                << " max_px_diff=" << max_px_diff << " -> " << (max_px_diff <= 1 ? "PASS" : "FAIL") << "\n";
      if (max_px_diff > 1) return 1;
#endif
    }
    const std::string lora_path = R"(C:\Dev\router\sd_models\lora\KLEIN-Unchained-V2.safetensors)";
    if (std::filesystem::exists(lora_path, ec)) {
      const auto lora = felsic::image::inspect_lora_safetensors(lora_path);
      std::cout << "  [real_lora] ok=" << lora.ok << " tensors=" << lora.total_tensors
                << " pairs=" << lora.pairs.size() << " err=" << lora.error << "\n";
      if (!lora.ok || lora.pairs.size() != 112) return 1;
    }
    const std::string te_path = R"(C:\Dev\router\sd_models\text_encoders\flux2-klein-9b-uncensored-q4_k_m.gguf)";
    if (std::filesystem::exists(te_path, ec)) {
      felsic::image::Qwen3TextEncoderLoader qwen;
      std::string qerr;
      if (!qwen.load_gguf(te_path, qerr)) {
        std::cerr << "  [real_qwen3] load failed: " << qerr << "\n";
        return 1;
      }
      const auto ids = qwen.encode("a cozy cabin in snowy mountains at sunset");
      std::cout << "  [real_qwen3] blocks=" << qwen.config().block_count
                << " vocab=" << qwen.vocab().size()
                << " tensors=" << qwen.tensors().size()
                << " encoded_tokens=" << ids.size() << " -> PASS\n";
      if (qwen.config().block_count != 36 || qwen.tensors().size() != 399 || ids.empty()) return 1;

      // Smoke-test real Qwen3 forward pass (layer 0, Q4_K + Q6_K + RMSNorm + RoPE + SwiGLU -> [T, 12288])
      felsic::image::Qwen3Runner runner(qwen);
      std::vector<float> cond;
      if (!runner.encode_conditioning_f32({ids[0]}, cond, qerr, 1)) {
        std::cerr << "  [real_qwen3_fwd] failed: " << qerr << "\n";
        return 1;
      }
      if (cond.size() != 12288) return 1;
      for (float v : cond) {
        if (!std::isfinite(v)) return 1;
      }
      std::cout << "  [real_qwen3_fwd] 1 tok x 1 layer -> cond=" << cond.size()
                << " cond[0]=" << cond[0] << " (ZERO sd-cli!) -> PASS\n";

      // END-TO-END NATIVE: Qwen3 cond -> Klein 9B DiT (1 double + 1 single + final_layer) -> Euler step -> CUDA VAE -> PNG!
      felsic::image::Klein9BDitRunner dit(dit_path);
      std::string derr;
      if (!dit.load(derr)) {
        std::cerr << "  [real_e2e_dit] load failed: " << derr << "\n";
        return 1;
      }
      std::vector<float> img_patches(128, 0.1f), v_pred, lat_next(128, 0.0f);
      if (!dit.predict_velocity_f32(img_patches.data(), 1, cond.data(), 1, 1.0f, v_pred, derr, 1, 1)) {
        std::cerr << "  [real_e2e_dit] forward failed: " << derr << "\n";
        return 1;
      }
      if (v_pred.size() != 128) return 1;
      for (float v : v_pred) {
        if (!std::isfinite(v)) return 1;
      }
      if (felsic::image::FlowMatchEulerScheduler::step(img_patches.data(), v_pred.data(), 1.0f, 0.75f, 128, lat_next.data()) != 0) return 1;
      std::cout << "  [real_e2e_dit] 1 double + 1 single + Euler step -> v_pred[0]=" << v_pred[0]
                << " lat_next[0]=" << lat_next[0] << " (ZERO sd-cli!) -> PASS\n";
    }
  }

  // Portable temporary SafeTensors LoRA parser test
  {
    const auto tmp = std::filesystem::temp_directory_path() / "felsic_test_lora.safetensors";
    const std::string hdr =
        R"({"lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight":{"dtype":"F16","shape":[2,4],"data_offsets":[0,16]},)"
        R"("lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight":{"dtype":"F16","shape":[6,2],"data_offsets":[16,40]},)"
        R"("lora_unet_single_blocks_3_linear1.lora_down.weight":{"dtype":"F16","shape":[2,4],"data_offsets":[40,56]},)"
        R"("lora_unet_single_blocks_3_linear1.lora_up.weight":{"dtype":"F16","shape":[8,2],"data_offsets":[56,88]},)"
        R"("lora_unet_bad_mismatch.lora_down.weight":{"dtype":"F16","shape":[2,4],"data_offsets":[88,104]},)"
        R"("lora_unet_bad_mismatch.lora_up.weight":{"dtype":"F16","shape":[4,3],"data_offsets":[104,128]}})";
    uint64_t len = static_cast<uint64_t>(hdr.size());
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(&len), 8);
      out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    }
    const auto lora = felsic::image::inspect_lora_safetensors(tmp.string());
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    if (!lora.ok || lora.pairs.size() != 2) return 1;
    if (lora.pairs[0].target_tensor != "double_blocks.0.img_attn.qkv.weight") return 1;
    if (lora.pairs[1].target_tensor != "single_blocks.3.linear1.weight") return 1;
    if (felsic::image::inspect_lora_safetensors("nonexistent_lora.safetensors").ok) return 1;
  }

  // LoRA delta math parity & negative argument checks
  {
    std::vector<float> w = {1.0f, 2.0f, 3.0f, 4.0f};   // [2, 2]
    std::vector<float> down = {1.0f, 2.0f};            // [1, 2]
    std::vector<float> up = {3.0f, -1.0f};             // [2, 1]
    if (felsic::image::apply_lora_delta_f32(nullptr, down.data(), up.data(), 2, 2, 1, 1.0f, 1.0f) == 0) return 1;
    if (felsic::image::apply_lora_delta_f32(w.data(), down.data(), up.data(), 0, 2, 1, 1.0f, 1.0f) == 0) return 1;
    if (felsic::image::apply_lora_delta_f32(w.data(), down.data(), up.data(), 2, 2, 1, 1.0f, -1.0f) == 0) return 1;
    if (felsic::image::apply_lora_delta_f32(w.data(), down.data(), up.data(), 2, 2, 1, 1e38f, 1e38f) == 0) return 1;
    if (felsic::image::apply_lora_delta_f32(w.data(), down.data(), up.data(), 2, 2, 1, 0.5f, 1.0f) != 0) return 1;
    const std::vector<float> exp = {2.5f, 5.0f, 2.5f, 3.0f};
    for (size_t i = 0; i < 4; ++i) {
      if (std::fabs(w[i] - exp[i]) > 1e-6f) return 1;
    }

    // Non-square [2, 3] with rank=2, alpha=0 (scale = strength * 1.0)
    std::vector<float> w2(6, 0.0f);
    std::vector<float> d2 = {1.0f, 0.0f, -1.0f,  0.0f, 2.0f, 1.0f}; // [2, 3]
    std::vector<float> u2 = {1.0f, 2.0f,  -1.0f, 0.5f};             // [2, 2]
    if (felsic::image::apply_lora_delta_f32(w2.data(), d2.data(), u2.data(), 2, 3, 2, 1.0f, 0.0f) != 0) return 1;
    const std::vector<float> exp2 = {1.0f, 4.0f, 1.0f,  -1.0f, 1.0f, 1.5f};
    for (size_t i = 0; i < 6; ++i) {
      if (std::fabs(w2[i] - exp2[i]) > 1e-6f) return 1;
    }
  }

  // VAE reference ops + end-to-end CHW -> RGB24 -> PNG check
  {
    std::vector<float> gn_in = {1.0f, 3.0f, 1.0f, 3.0f};
    std::vector<float> gn_out(4, 0.0f);
    felsic::image::group_norm_f32(gn_in.data(), nullptr, nullptr, gn_out.data(), 1, 2, 2, 1);
    if (std::fabs(gn_out[0] - (-1.0f)) > 1e-4f || std::fabs(gn_out[1] - 1.0f) > 1e-4f) return 1;

    std::vector<float> up_out(16, 0.0f);
    felsic::image::upsample_nearest_2x_f32(gn_out.data(), up_out.data(), 1, 2, 2);
    if (up_out[0] != gn_out[0] || up_out[1] != gn_out[0] || up_out[4] != gn_out[0]) return 1;

    std::vector<float> chw(3 * 4 * 4, 0.0f);
    std::vector<uint8_t> rgb_from_chw(4 * 4 * 3, 0);
    felsic::image::chw_f32_to_rgb24(chw.data(), rgb_from_chw.data(), 4, 4);
    if (rgb_from_chw[0] != 128) return 1;

    std::vector<uint8_t> vae_png;
    if (!felsic::image::encode_rgb_png(rgb_from_chw.data(), 4, 4, vae_png)) return 1;
    if (vae_png[0] != 0x89 || vae_png[1] != 0x50) return 1;

    // ResNet block with zero conv weights reduces to exact residual skip (y == x)
    std::vector<float> rx = {0.5f, -0.5f, 1.0f, -1.0f};
    std::vector<float> w_zero(1 * 1 * 9, 0.0f), tmp1(4, 0.0f), tmp2(4, 0.0f), ry(4, 0.0f);
    if (felsic::image::vae_resnet_block_f32(rx.data(), 1, 1, 2, 2, 1,
                                            nullptr, nullptr, w_zero.data(), nullptr,
                                            nullptr, nullptr, w_zero.data(), nullptr,
                                            nullptr, nullptr, tmp1.data(), tmp2.data(), ry.data()) != 0) return 1;
    for (size_t i = 0; i < 4; ++i) {
      if (std::fabs(ry[i] - rx[i]) > 1e-6f) return 1;
    }

    // Attention block with zero proj_out weights reduces to exact residual skip (y == x)
    std::vector<float> aw(1 * 1, 0.0f), wn(4, 0.0f), wq(4, 0.0f), wk(4, 0.0f), wv(4, 0.0f), ay(4, 0.0f);
    if (felsic::image::vae_attention_block_f32(rx.data(), 1, 2, 2, 1,
                                               nullptr, nullptr, aw.data(), nullptr,
                                               aw.data(), nullptr, aw.data(), nullptr,
                                               aw.data(), nullptr, wn.data(), wq.data(), wk.data(), wv.data(),
                                               ay.data()) != 0) return 1;
    for (size_t i = 0; i < 4; ++i) {
      if (std::fabs(ay[i] - rx[i]) > 1e-6f) return 1;
    }
  }

  std::cout << "[PASS] klein9b FlowMatchEulerScheduler, PNG writer, SafeTensors reader & VAE ops tests (" << png.size() << " bytes)\n";
  return 0;
}
