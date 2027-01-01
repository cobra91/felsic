// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace felsic::video {

// Verified tensor manifest for the MiniMax-H3 FP16 ViT-VAE decoder
// (minimax_h3_image_vae_fp16.safetensors: 24 blocks, dim=1024, proj_out=768).
struct H3VaeAudit {
  bool ok = false;
  std::string error;
  uint32_t num_blocks = 0;
  uint32_t hidden_dim = 0;
  uint32_t proj_out_dim = 0;
  uint32_t register_tokens = 0;
  bool has_post_quant_conv = false;
  bool has_x_embedder = false;
  bool has_norm_out = false;
  bool has_proj_out = false;
  bool has_latents_stats = false;
};

H3VaeAudit audit_h3_image_vae_safetensors(const std::string& path);

struct H3VaeTensorView {
  uint64_t offset = 0; // byte offset from start of file
  uint64_t bytes = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
};

struct H3VaeBlockViews {
  H3VaeTensorView norm1_w;
  H3VaeTensorView norm2_w;
  H3VaeTensorView scale1;
  H3VaeTensorView scale2;
  H3VaeTensorView qkv_w;
  H3VaeTensorView qkv_b;
  H3VaeTensorView out_w;
  H3VaeTensorView out_b;
  H3VaeTensorView w1_w;
  H3VaeTensorView w1_b;
  H3VaeTensorView w2_w;
  H3VaeTensorView w2_b;
};

// Lightweight FP16 ViT-VAE decoder loader for MiniMax-H3 Image VAE.
// Loads weights lazily per block or on-demand into GPU memory using our LICENSE-KERNELS CUDA ops.
class H3ImageVaeLoader {
public:
  bool load_index(const std::string& path, std::string& error);
  bool loaded() const noexcept { return loaded_; }
  const std::string& path() const noexcept { return path_; }
  uint32_t num_blocks() const noexcept { return static_cast<uint32_t>(blocks_.size()); }
  uint32_t hidden_dim() const noexcept { return hidden_dim_; }
  uint32_t proj_out_dim() const noexcept { return proj_out_dim_; }
  bool has_latents_stats() const noexcept { return has_latents_stats_; }
  const H3VaeTensorView& post_quant_w() const noexcept { return post_quant_w_; }
  const H3VaeTensorView& post_quant_b() const noexcept { return post_quant_b_; }
  const H3VaeTensorView& x_embed_w() const noexcept { return x_embed_w_; }
  const H3VaeTensorView& x_embed_b() const noexcept { return x_embed_b_; }
  const H3VaeTensorView& reg_tokens() const noexcept { return reg_tokens_; }
  const H3VaeTensorView& mask_token() const noexcept { return mask_token_; }
  const H3VaeTensorView& norm_out_w() const noexcept { return norm_out_w_; }
  const H3VaeTensorView& norm_out_b() const noexcept { return norm_out_b_; }
  const H3VaeTensorView& proj_out_w() const noexcept { return proj_out_w_; }
  const H3VaeTensorView& proj_out_b() const noexcept { return proj_out_b_; }
  const H3VaeTensorView& latents_mean() const noexcept { return latents_mean_; }
  const H3VaeTensorView& latents_std() const noexcept { return latents_std_; }
  const std::vector<H3VaeBlockViews>& blocks() const noexcept { return blocks_; }

  bool read_tensor_f16(const H3VaeTensorView& view, std::vector<uint16_t>& out, std::string& error) const;

private:
  bool loaded_ = false;
  std::string path_;
  uint32_t hidden_dim_ = 0;
  uint32_t proj_out_dim_ = 0;
  bool has_latents_stats_ = false;
  H3VaeTensorView latents_mean_;
  H3VaeTensorView latents_std_;
  H3VaeTensorView post_quant_w_;
  H3VaeTensorView post_quant_b_;
  H3VaeTensorView x_embed_w_;
  H3VaeTensorView x_embed_b_;
  H3VaeTensorView reg_tokens_;
  H3VaeTensorView mask_token_;
  H3VaeTensorView norm_out_w_;
  H3VaeTensorView norm_out_b_;
  H3VaeTensorView proj_out_w_;
  H3VaeTensorView proj_out_b_;
  std::vector<H3VaeBlockViews> blocks_;
};

} // namespace felsic::video
