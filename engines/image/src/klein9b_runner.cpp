// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/klein9b_runner.hpp"

#include "felsic/image/klein9b_config.hpp"
#include "felsic_kernels/klein9b_ops.hpp"

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

namespace felsic::image {

namespace {

void timestep_embedding_256(float t_scaled, std::vector<float>& out) {
  out.resize(Klein9BConfig::kTimeInDim);
  constexpr uint32_t half = Klein9BConfig::kTimeInDim / 2u;
  constexpr float kMaxPeriod = 10000.0f;
  const float log_max = std::log(kMaxPeriod);
  for (uint32_t i = 0; i < half; ++i) {
    const float freq = std::exp(-log_max * static_cast<float>(i) / static_cast<float>(half));
    const float ang = t_scaled * freq;
    out[i] = std::cos(ang);
    out[i + half] = std::sin(ang);
  }
}

void silu_vec(std::vector<float>& v) noexcept {
  for (float& x : v) {
    x = x / (1.0f + std::exp(-x));
  }
}

void read_bf16_u16(const std::string& path,
                   const Klein9BTensorEntry& e,
                   std::vector<uint16_t>& out) {
  uint64_t n = 1;
  for (uint64_t d : e.dims) n *= d;
  std::vector<uint8_t> raw;
  if (!read_gguf_tensor_bytes(path, e, n * 2ULL, raw)) {
    out.clear();
    return;
  }
  out.resize(static_cast<size_t>(n));
  std::memcpy(out.data(), raw.data(), static_cast<size_t>(n * 2ULL));
}

void build_rope_tabs(uint32_t tokens, uint32_t head_dim, std::vector<float>& cos_t, std::vector<float>& sin_t) {
  const uint32_t half = head_dim / 2u;
  cos_t.resize(static_cast<size_t>(tokens) * half);
  sin_t.resize(static_cast<size_t>(tokens) * half);
  for (uint32_t t = 0; t < tokens; ++t) {
    for (uint32_t p = 0; p < half; ++p) {
      const float freq = 1.0f / std::pow(2000.0f, static_cast<float>(p) / static_cast<float>(half));
      const float ang = static_cast<float>(t) * freq;
      cos_t[static_cast<size_t>(t) * half + p] = std::cos(ang);
      sin_t[static_cast<size_t>(t) * half + p] = std::sin(ang);
    }
  }
}

} // namespace

Klein9BDitRunner::Klein9BDitRunner(std::string gguf_path) : path_(std::move(gguf_path)) {}

bool Klein9BDitRunner::load(std::string& error) {
  report_ = audit_klein9b_gguf(path_);
  if (!report_.ok) {
    error = report_.error;
    return false;
  }
  if (report_.complete_double_blocks != Klein9BConfig::kDoubleBlocks ||
      report_.complete_single_blocks != Klein9BConfig::kSingleBlocks) {
    error = "incomplete_klein9b_blocks";
    return false;
  }
  return true;
}

bool Klein9BDitRunner::read_bf16_f32(const std::string& name, std::vector<float>& out, std::string& error) const {
  const auto it = report_.tensors.find(name);
  if (it == report_.tensors.end()) { error = "missing_tensor:" + name; return false; }
  if (!read_gguf_bf16_as_f32(path_, it->second, out)) { error = "read_bf16_failed:" + name; return false; }
  return true;
}

bool Klein9BDitRunner::run_bf16_linear(const std::string& name,
                                       const float* x,
                                       float* y,
                                       uint32_t tokens,
                                       uint32_t out_dim,
                                       uint32_t in_dim,
                                       std::string& error) const {
  std::vector<float> w;
  if (!read_bf16_f32(name, w, error)) return false;
  if (w.size() != static_cast<size_t>(out_dim) * in_dim) { error = "bad_bf16_shape:" + name; return false; }
  for (uint32_t t = 0; t < tokens; ++t) {
    const float* xt = x + static_cast<size_t>(t) * in_dim;
    float* yt = y + static_cast<size_t>(t) * out_dim;
    for (uint32_t o = 0; o < out_dim; ++o) {
      const float* wo = w.data() + static_cast<size_t>(o) * in_dim;
      float acc = 0.0f;
      for (uint32_t i = 0; i < in_dim; ++i) acc += xt[i] * wo[i];
      yt[o] = acc;
    }
  }
  return true;
}

bool Klein9BDitRunner::run_q40_linear(const std::string& name,
                                      const float* x,
                                      float* y,
                                      uint32_t tokens,
                                      uint32_t out_dim,
                                      uint32_t in_dim,
                                      std::string& error) const {
  const auto it = report_.tensors.find(name);
  if (it == report_.tensors.end()) { error = "missing_tensor:" + name; return false; }
  const uint64_t expected_bytes = static_cast<uint64_t>(out_dim) * (in_dim / kernels::kQk40) * sizeof(kernels::BlockQ4_0);
  std::vector<uint8_t> raw;
  if (!read_gguf_tensor_bytes(path_, it->second, expected_bytes, raw)) { error = "read_q40_failed:" + name; return false; }

#ifdef FELSIC_KERNELS_CUDA
  if (cudaSetDevice(0) == cudaSuccess) {
    kernels::BlockQ4_0* d_w = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    const size_t x_bytes = static_cast<size_t>(tokens) * in_dim * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(tokens) * out_dim * sizeof(float);
    if (cudaMalloc(&d_w, static_cast<size_t>(expected_bytes)) == cudaSuccess &&
        cudaMalloc(&d_x, x_bytes) == cudaSuccess &&
        cudaMalloc(&d_y, y_bytes) == cudaSuccess &&
        cudaMemcpy(d_w, raw.data(), static_cast<size_t>(expected_bytes), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_x, x, x_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
        kernels::launch_q4_0_gemm_f32(d_w, d_x, d_y, tokens, out_dim, in_dim) == 0 &&
        cudaDeviceSynchronize() == cudaSuccess &&
        cudaMemcpy(y, d_y, y_bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
      cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
      return true;
    }
    if (d_w) cudaFree(d_w);
    if (d_x) cudaFree(d_x);
    if (d_y) cudaFree(d_y);
  }
#endif

  kernels::q4_0_gemm_ref_f32(reinterpret_cast<const kernels::BlockQ4_0*>(raw.data()), x, y, tokens, out_dim, in_dim);
  return true;
}

bool Klein9BDitRunner::predict_velocity_f32(const float* img_patches,
                                            uint32_t img_len,
                                            const float* txt_cond,
                                            uint32_t txt_len,
                                            float timestep,
                                            std::vector<float>& out_v_pred,
                                            std::string& error,
                                            uint32_t max_double,
                                            uint32_t max_single) const {
  if (!report_.ok) { error = "dit_not_loaded"; return false; }
  if (!img_patches || !txt_cond || img_len == 0 || txt_len == 0) { error = "invalid_dit_args"; return false; }

  constexpr uint32_t H = Klein9BConfig::kHiddenSize;       // 4096
  constexpr uint32_t NH = Klein9BConfig::kNumHeads;        // 32
  constexpr uint32_t HD = Klein9BConfig::kHeadDim;         // 128
  constexpr uint32_t MLP = Klein9BConfig::kMlpHidden;      // 12288
  const uint32_t S = img_len + txt_len;
  const uint32_t n_double = (max_double > 0 && max_double < Klein9BConfig::kDoubleBlocks) ? max_double : Klein9BConfig::kDoubleBlocks;
  const uint32_t n_single = (max_single > 0 && max_single < Klein9BConfig::kSingleBlocks) ? max_single : Klein9BConfig::kSingleBlocks;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

  // 1. Timestep embedding -> vec [4096]
  std::vector<float> t_emb, t_mid(H), vec(H);
  timestep_embedding_256(timestep * 1000.0f, t_emb);
  if (!run_bf16_linear("time_in.in_layer.weight", t_emb.data(), t_mid.data(), 1, H, Klein9BConfig::kTimeInDim, error)) return false;
  silu_vec(t_mid);
  if (!run_bf16_linear("time_in.out_layer.weight", t_mid.data(), vec.data(), 1, H, H, error)) return false;
  silu_vec(vec);

  // 2. Shared global modulations
  std::vector<float> mod_img(6u * H), mod_txt(6u * H), mod_single(3u * H);
  if (!run_bf16_linear("double_stream_modulation_img.lin.weight", vec.data(), mod_img.data(), 1, 6u * H, H, error) ||
      !run_bf16_linear("double_stream_modulation_txt.lin.weight", vec.data(), mod_txt.data(), 1, 6u * H, H, error) ||
      !run_bf16_linear("single_stream_modulation.lin.weight", vec.data(), mod_single.data(), 1, 3u * H, H, error)) {
    return false;
  }

  // 3. Project inputs into hidden dim [H=4096]
  std::vector<float> img(static_cast<size_t>(img_len) * H), txt(static_cast<size_t>(txt_len) * H);
  if (!run_bf16_linear("img_in.weight", img_patches, img.data(), img_len, H, Klein9BConfig::kImgInDim, error) ||
      !run_bf16_linear("txt_in.weight", txt_cond, txt.data(), txt_len, H, Klein9BConfig::kTxtInDim, error)) {
    return false;
  }

  std::vector<float> rope_cos, rope_sin;
  build_rope_tabs(S, HD, rope_cos, rope_sin);

  // 4. Double blocks (dual-stream image + text joint attention)
  std::vector<float> img_n(img.size()), txt_n(txt.size());
  std::vector<float> img_qkv(static_cast<size_t>(img_len) * 3u * H), txt_qkv(static_cast<size_t>(txt_len) * 3u * H);
  std::vector<float> jq(static_cast<size_t>(S) * H), jk(static_cast<size_t>(S) * H), jv(static_cast<size_t>(S) * H);
  std::vector<float> jqr(static_cast<size_t>(S) * H), jkr(static_cast<size_t>(S) * H), ja(static_cast<size_t>(S) * H);
  std::vector<float> img_proj(img.size()), txt_proj(txt.size());
  std::vector<float> img_gu(static_cast<size_t>(img_len) * 2u * MLP), txt_gu(static_cast<size_t>(txt_len) * 2u * MLP);
  std::vector<float> img_sw(static_cast<size_t>(img_len) * MLP), txt_sw(static_cast<size_t>(txt_len) * MLP);

  for (uint32_t bi = 0; bi < n_double; ++bi) {
    const std::string p = "double_blocks." + std::to_string(bi) + ".";
    kernels::adaln_modulate_ref_f32(img.data(), mod_img.data(), mod_img.data() + H, img_n.data(), img_len, H);
    kernels::adaln_modulate_ref_f32(txt.data(), mod_txt.data(), mod_txt.data() + H, txt_n.data(), txt_len, H);
    if (!run_q40_linear(p + "img_attn.qkv.weight", img_n.data(), img_qkv.data(), img_len, 3u * H, H, error) ||
        !run_q40_linear(p + "txt_attn.qkv.weight", txt_n.data(), txt_qkv.data(), txt_len, 3u * H, H, error)) {
      return false;
    }
    for (uint32_t t = 0; t < txt_len; ++t) {
      const float* src = txt_qkv.data() + static_cast<size_t>(t) * 3u * H;
      std::memcpy(jq.data() + static_cast<size_t>(t) * H, src, H * sizeof(float));
      std::memcpy(jk.data() + static_cast<size_t>(t) * H, src + H, H * sizeof(float));
      std::memcpy(jv.data() + static_cast<size_t>(t) * H, src + 2u * H, H * sizeof(float));
    }
    for (uint32_t t = 0; t < img_len; ++t) {
      const float* src = img_qkv.data() + static_cast<size_t>(t) * 3u * H;
      std::memcpy(jq.data() + static_cast<size_t>(txt_len + t) * H, src, H * sizeof(float));
      std::memcpy(jk.data() + static_cast<size_t>(txt_len + t) * H, src + H, H * sizeof(float));
      std::memcpy(jv.data() + static_cast<size_t>(txt_len + t) * H, src + 2u * H, H * sizeof(float));
    }

    std::vector<uint16_t> tqn, tkn, iqn, ikn;
    read_bf16_u16(path_, report_.tensors.at(p + "txt_attn.norm.query_norm.scale"), tqn);
    read_bf16_u16(path_, report_.tensors.at(p + "txt_attn.norm.key_norm.scale"), tkn);
    read_bf16_u16(path_, report_.tensors.at(p + "img_attn.norm.query_norm.scale"), iqn);
    read_bf16_u16(path_, report_.tensors.at(p + "img_attn.norm.key_norm.scale"), ikn);
    kernels::qk_rmsnorm_bf16scale_ref_f32(jq.data(), tqn.data(), jq.data(), txt_len * NH, HD);
    kernels::qk_rmsnorm_bf16scale_ref_f32(jk.data(), tkn.data(), jk.data(), txt_len * NH, HD);
    kernels::qk_rmsnorm_bf16scale_ref_f32(jq.data() + static_cast<size_t>(txt_len) * H, iqn.data(), jq.data() + static_cast<size_t>(txt_len) * H, img_len * NH, HD);
    kernels::qk_rmsnorm_bf16scale_ref_f32(jk.data() + static_cast<size_t>(txt_len) * H, ikn.data(), jk.data() + static_cast<size_t>(txt_len) * H, img_len * NH, HD);

    kernels::rope_apply_ref_f32(jq.data(), rope_cos.data(), rope_sin.data(), jqr.data(), S, NH, HD);
    kernels::rope_apply_ref_f32(jk.data(), rope_cos.data(), rope_sin.data(), jkr.data(), S, NH, HD);
    kernels::sdpa_noncausal_ref_f32(jqr.data(), jkr.data(), jv.data(), ja.data(), S, NH, HD, attn_scale);

    if (!run_q40_linear(p + "txt_attn.proj.weight", ja.data(), txt_proj.data(), txt_len, H, H, error) ||
        !run_q40_linear(p + "img_attn.proj.weight", ja.data() + static_cast<size_t>(txt_len) * H, img_proj.data(), img_len, H, H, error)) {
      return false;
    }
    for (uint32_t t = 0; t < txt_len; ++t) {
      for (uint32_t c = 0; c < H; ++c) txt[static_cast<size_t>(t) * H + c] += mod_txt[2u * H + c] * txt_proj[static_cast<size_t>(t) * H + c];
    }
    for (uint32_t t = 0; t < img_len; ++t) {
      for (uint32_t c = 0; c < H; ++c) img[static_cast<size_t>(t) * H + c] += mod_img[2u * H + c] * img_proj[static_cast<size_t>(t) * H + c];
    }

    kernels::adaln_modulate_ref_f32(txt.data(), mod_txt.data() + 3u * H, mod_txt.data() + 4u * H, txt_n.data(), txt_len, H);
    kernels::adaln_modulate_ref_f32(img.data(), mod_img.data() + 3u * H, mod_img.data() + 4u * H, img_n.data(), img_len, H);
    if (!run_q40_linear(p + "txt_mlp.0.weight", txt_n.data(), txt_gu.data(), txt_len, 2u * MLP, H, error) ||
        !run_q40_linear(p + "img_mlp.0.weight", img_n.data(), img_gu.data(), img_len, 2u * MLP, H, error)) {
      return false;
    }
    for (uint32_t t = 0; t < txt_len; ++t) {
      kernels::swiglu_fused_ref_f32(txt_gu.data() + static_cast<size_t>(t) * 2u * MLP, txt_gu.data() + static_cast<size_t>(t) * 2u * MLP + MLP, txt_sw.data() + static_cast<size_t>(t) * MLP, MLP);
    }
    for (uint32_t t = 0; t < img_len; ++t) {
      kernels::swiglu_fused_ref_f32(img_gu.data() + static_cast<size_t>(t) * 2u * MLP, img_gu.data() + static_cast<size_t>(t) * 2u * MLP + MLP, img_sw.data() + static_cast<size_t>(t) * MLP, MLP);
    }
    if (!run_q40_linear(p + "txt_mlp.2.weight", txt_sw.data(), txt_proj.data(), txt_len, H, MLP, error) ||
        !run_q40_linear(p + "img_mlp.2.weight", img_sw.data(), img_proj.data(), img_len, H, MLP, error)) {
      return false;
    }
    for (uint32_t t = 0; t < txt_len; ++t) {
      for (uint32_t c = 0; c < H; ++c) txt[static_cast<size_t>(t) * H + c] += mod_txt[5u * H + c] * txt_proj[static_cast<size_t>(t) * H + c];
    }
    for (uint32_t t = 0; t < img_len; ++t) {
      for (uint32_t c = 0; c < H; ++c) img[static_cast<size_t>(t) * H + c] += mod_img[5u * H + c] * img_proj[static_cast<size_t>(t) * H + c];
    }
  }

  // 5. Single blocks (concatenated [txt, img] stream)
  std::vector<float> x(static_cast<size_t>(S) * H);
  std::memcpy(x.data(), txt.data(), txt.size() * sizeof(float));
  std::memcpy(x.data() + txt.size(), img.data(), img.size() * sizeof(float));

  std::vector<float> xn(x.size()), lin1(static_cast<size_t>(S) * 36864u), concat(static_cast<size_t>(S) * 16384u), s_out(x.size());
  for (uint32_t bi = 0; bi < n_single; ++bi) {
    const std::string p = "single_blocks." + std::to_string(bi) + ".";
    kernels::adaln_modulate_ref_f32(x.data(), mod_single.data(), mod_single.data() + H, xn.data(), S, H);
    if (!run_q40_linear(p + "linear1.weight", xn.data(), lin1.data(), S, 36864u, H, error)) return false;

    for (uint32_t t = 0; t < S; ++t) {
      const float* src = lin1.data() + static_cast<size_t>(t) * 36864u;
      std::memcpy(jq.data() + static_cast<size_t>(t) * H, src, H * sizeof(float));
      std::memcpy(jk.data() + static_cast<size_t>(t) * H, src + H, H * sizeof(float));
      std::memcpy(jv.data() + static_cast<size_t>(t) * H, src + 2u * H, H * sizeof(float));
    }
    std::vector<uint16_t> qn, kn;
    read_bf16_u16(path_, report_.tensors.at(p + "norm.query_norm.scale"), qn);
    read_bf16_u16(path_, report_.tensors.at(p + "norm.key_norm.scale"), kn);
    kernels::qk_rmsnorm_bf16scale_ref_f32(jq.data(), qn.data(), jq.data(), S * NH, HD);
    kernels::qk_rmsnorm_bf16scale_ref_f32(jk.data(), kn.data(), jk.data(), S * NH, HD);
    kernels::rope_apply_ref_f32(jq.data(), rope_cos.data(), rope_sin.data(), jqr.data(), S, NH, HD);
    kernels::rope_apply_ref_f32(jk.data(), rope_cos.data(), rope_sin.data(), jkr.data(), S, NH, HD);
    kernels::sdpa_noncausal_ref_f32(jqr.data(), jkr.data(), jv.data(), ja.data(), S, NH, HD, attn_scale);

    for (uint32_t t = 0; t < S; ++t) {
      float* dst = concat.data() + static_cast<size_t>(t) * 16384u;
      std::memcpy(dst, ja.data() + static_cast<size_t>(t) * H, H * sizeof(float));
      const float* mlp_src = lin1.data() + static_cast<size_t>(t) * 36864u + 3u * H;
      kernels::swiglu_fused_ref_f32(mlp_src, mlp_src + MLP, dst + H, MLP);
    }
    if (!run_q40_linear(p + "linear2.weight", concat.data(), s_out.data(), S, H, 16384u, error)) return false;
    for (uint32_t t = 0; t < S; ++t) {
      for (uint32_t c = 0; c < H; ++c) x[static_cast<size_t>(t) * H + c] += mod_single[2u * H + c] * s_out[static_cast<size_t>(t) * H + c];
    }
  }

  // 6. Final layer (img slice only) -> [img_len, 128]
  std::vector<float> fmod(2u * H), img_final_n(static_cast<size_t>(img_len) * H);
  if (!run_bf16_linear("final_layer.adaLN_modulation.1.weight", vec.data(), fmod.data(), 1, 2u * H, H, error)) return false;
  kernels::adaln_modulate_ref_f32(x.data() + static_cast<size_t>(txt_len) * H, fmod.data(), fmod.data() + H, img_final_n.data(), img_len, H);
  out_v_pred.resize(static_cast<size_t>(img_len) * Klein9BConfig::kImgInDim);
  if (!run_bf16_linear("final_layer.linear.weight", img_final_n.data(), out_v_pred.data(), img_len, Klein9BConfig::kImgInDim, H, error)) return false;
  return true;
}

} // namespace felsic::image
