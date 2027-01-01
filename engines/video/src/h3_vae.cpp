// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/video/h3_vae.hpp"

#include "felsic/image/safetensors_reader.hpp"

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>

namespace felsic::video {

namespace {

constexpr std::string_view kBlockPrefix = "decoder.transformer_blocks.";
constexpr uint32_t kMaxVaeBlocks = 4096u;

bool parse_block_index(const std::string& name, uint32_t& out_idx) {
  if (name.rfind(kBlockPrefix.data(), 0) != 0) return false;
  const size_t dot = name.find('.', kBlockPrefix.size());
  if (dot == std::string::npos || dot <= kBlockPrefix.size()) return false;
  uint32_t idx = 0;
  const char* begin = name.data() + kBlockPrefix.size();
  const char* end = name.data() + dot;
  const auto res = std::from_chars(begin, end, idx);
  if (res.ec != std::errc() || res.ptr != end || idx >= kMaxVaeBlocks) return false;
  out_idx = idx;
  return true;
}

bool make_view_checked(uint64_t data_offset, const image::SafeTensorInfo& info, H3VaeTensorView& out) {
  if (info.data_end < info.data_begin) return false;
  if (info.data_begin > std::numeric_limits<uint64_t>::max() - data_offset) return false;
  const uint64_t bytes = info.data_end - info.data_begin;
  if (bytes == 0 || (bytes % 2u) != 0u) return false;

  uint32_t rows = 0;
  uint32_t cols = 0;
  if (info.shape.size() == 1) {
    if (info.shape[0] <= 0 || static_cast<uint64_t>(info.shape[0]) > std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    rows = 1;
    cols = static_cast<uint32_t>(info.shape[0]);
  } else if (info.shape.size() >= 2) {
    if (info.shape[0] <= 0 || static_cast<uint64_t>(info.shape[0]) > std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    rows = static_cast<uint32_t>(info.shape[0]);
    uint64_t rest = 1;
    for (size_t i = 1; i < info.shape.size(); ++i) {
      if (info.shape[i] <= 0) return false;
      const uint64_t dim = static_cast<uint64_t>(info.shape[i]);
      if (rest > std::numeric_limits<uint32_t>::max() / dim) return false;
      rest *= dim;
    }
    cols = static_cast<uint32_t>(rest);
  } else {
    return false;
  }

  out.offset = data_offset + info.data_begin;
  out.bytes = bytes;
  out.rows = rows;
  out.cols = cols;
  return true;
}

bool find_f16(const std::unordered_map<std::string, const image::SafeTensorInfo*>& map,
              const std::string& name,
              uint64_t data_offset,
              H3VaeTensorView& out) {
  const auto it = map.find(name);
  if (it == map.end() || it->second->dtype != "F16") return false;
  return make_view_checked(data_offset, *it->second, out);
}

} // namespace

H3VaeAudit audit_h3_image_vae_safetensors(const std::string& path) {
  H3VaeAudit out;
  const auto sum = image::inspect_safetensors_header(path);
  if (!sum.ok) {
    out.error = sum.error;
    return out;
  }

  for (const auto& t : sum.tensors) {
    uint32_t idx = 0;
    if (t.name == "post_quant_conv.weight" && t.dtype == "F16") {
      out.has_post_quant_conv = true;
    } else if (t.name == "decoder.x_embedder.weight" && t.dtype == "F16" && t.shape.size() == 2 &&
               t.shape[0] > 0 && static_cast<uint64_t>(t.shape[0]) <= std::numeric_limits<uint32_t>::max()) {
      out.has_x_embedder = true;
      out.hidden_dim = static_cast<uint32_t>(t.shape[0]);
    } else if (t.name == "decoder.register_tokens" && t.dtype == "F16" && t.shape.size() == 3 &&
               t.shape[1] >= 0 && static_cast<uint64_t>(t.shape[1]) <= std::numeric_limits<uint32_t>::max()) {
      out.register_tokens = static_cast<uint32_t>(t.shape[1]);
    } else if (t.name == "decoder.norm_out.weight" && t.dtype == "F16") {
      out.has_norm_out = true;
    } else if (t.name == "decoder.proj_out.weight" && t.dtype == "F16" && t.shape.size() == 2 &&
               t.shape[0] > 0 && static_cast<uint64_t>(t.shape[0]) <= std::numeric_limits<uint32_t>::max()) {
      out.has_proj_out = true;
      out.proj_out_dim = static_cast<uint32_t>(t.shape[0]);
    } else if (t.name == "latents_mean" && t.dtype == "F16") {
      out.has_latents_stats = true;
    } else if (parse_block_index(t.name, idx)) {
      if (idx + 1u > out.num_blocks) out.num_blocks = idx + 1u;
    }
  }

  if (!out.has_post_quant_conv || !out.has_x_embedder || !out.has_norm_out ||
      !out.has_proj_out || out.num_blocks == 0u || out.hidden_dim == 0u) {
    out.error = "incomplete_h3_image_vae";
    return out;
  }
  out.ok = true;
  return out;
}

bool H3ImageVaeLoader::load_index(const std::string& path, std::string& error) {
  loaded_ = false;
  path_.clear();
  hidden_dim_ = 0;
  proj_out_dim_ = 0;
  has_latents_stats_ = false;
  latents_mean_ = {};
  latents_std_ = {};
  blocks_.clear();

  const auto sum = image::inspect_safetensors_header(path);
  if (!sum.ok) {
    error = sum.error;
    return false;
  }

  std::unordered_map<std::string, const image::SafeTensorInfo*> map;
  map.reserve(sum.tensors.size());
  uint32_t max_blk = 0;
  bool any_blk = false;
  for (const auto& t : sum.tensors) {
    if (!map.emplace(t.name, &t).second) {
      error = "duplicate_h3_vae_tensor:" + t.name;
      return false;
    }
    uint32_t idx = 0;
    if (parse_block_index(t.name, idx)) {
      any_blk = true;
      if (idx + 1u > max_blk) max_blk = idx + 1u;
    }
  }

  if (!any_blk || max_blk > kMaxVaeBlocks || max_blk > sum.tensors.size() ||
      !find_f16(map, "post_quant_conv.weight", sum.data_offset, post_quant_w_) ||
      !find_f16(map, "post_quant_conv.bias", sum.data_offset, post_quant_b_) ||
      !find_f16(map, "decoder.x_embedder.weight", sum.data_offset, x_embed_w_) ||
      !find_f16(map, "decoder.x_embedder.bias", sum.data_offset, x_embed_b_) ||
      !find_f16(map, "decoder.register_tokens", sum.data_offset, reg_tokens_) ||
      !find_f16(map, "decoder.norm_out.weight", sum.data_offset, norm_out_w_) ||
      !find_f16(map, "decoder.norm_out.bias", sum.data_offset, norm_out_b_) ||
      !find_f16(map, "decoder.proj_out.weight", sum.data_offset, proj_out_w_) ||
      !find_f16(map, "decoder.proj_out.bias", sum.data_offset, proj_out_b_)) {
    error = "missing_h3_vae_header_tensors";
    return false;
  }

  blocks_.resize(max_blk);
  for (uint32_t i = 0; i < max_blk; ++i) {
    const std::string p = std::string(kBlockPrefix) + std::to_string(i) + ".";
    auto& b = blocks_[i];
    if (!find_f16(map, p + "norm1.weight", sum.data_offset, b.norm1_w) ||
        !find_f16(map, p + "norm2.weight", sum.data_offset, b.norm2_w) ||
        !find_f16(map, p + "scale1", sum.data_offset, b.scale1) ||
        !find_f16(map, p + "scale2", sum.data_offset, b.scale2) ||
        !find_f16(map, p + "attn.to_qkv.weight", sum.data_offset, b.qkv_w) ||
        !find_f16(map, p + "attn.to_qkv.bias", sum.data_offset, b.qkv_b) ||
        !find_f16(map, p + "attn.to_out.weight", sum.data_offset, b.out_w) ||
        !find_f16(map, p + "attn.to_out.bias", sum.data_offset, b.out_b) ||
        !find_f16(map, p + "ff.w1.weight", sum.data_offset, b.w1_w) ||
        !find_f16(map, p + "ff.w1.bias", sum.data_offset, b.w1_b) ||
        !find_f16(map, p + "ff.w2.weight", sum.data_offset, b.w2_w) ||
        !find_f16(map, p + "ff.w2.bias", sum.data_offset, b.w2_b)) {
      error = "missing_h3_vae_block_tensors:" + std::to_string(i);
      blocks_.clear();
      return false;
    }
  }

  has_latents_stats_ = find_f16(map, "latents_mean", sum.data_offset, latents_mean_) &&
                       find_f16(map, "latents_std", sum.data_offset, latents_std_);
  find_f16(map, "decoder.mask_token", sum.data_offset, mask_token_);
  hidden_dim_ = x_embed_w_.rows;
  proj_out_dim_ = proj_out_w_.rows;
  path_ = path;
  loaded_ = true;
  return true;
}

bool H3ImageVaeLoader::read_tensor_f16(const H3VaeTensorView& view,
                                       std::vector<uint16_t>& out,
                                       std::string& error) const {
  const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());
  if (!loaded_ || view.bytes == 0 || (view.bytes % 2u) != 0u ||
      view.offset > max_off || view.bytes > max_off - view.offset) {
    error = "invalid_h3_vae_tensor_view";
    return false;
  }

  std::error_code ec;
  const uint64_t fsz = std::filesystem::file_size(path_, ec);
  if (ec || view.offset + view.bytes > fsz) {
    error = "h3_vae_tensor_out_of_bounds";
    return false;
  }

  std::ifstream f(path_, std::ios::binary);
  if (!f.is_open()) {
    error = "cannot_open_h3_vae_file";
    return false;
  }
  out.resize(static_cast<size_t>(view.bytes / 2u));
  f.seekg(static_cast<std::streamoff>(view.offset), std::ios::beg);
  f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(view.bytes));
  if (!f.good()) {
    error = "short_read_h3_vae_tensor";
    out.clear();
    return false;
  }
  return true;
}

} // namespace felsic::video
