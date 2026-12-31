// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/lora_loader.hpp"

#include "felsic/image/safetensors_reader.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_map>

namespace felsic::image {

namespace {

uint64_t dtype_elem_bytes(const std::string& d) noexcept {
  if (d == "F32") return 4ULL;
  if (d == "F16" || d == "BF16") return 2ULL;
  return 0ULL;
}

std::string normalize_lora_prefix(const std::string& raw_prefix) {
  std::string s = raw_prefix;
  if (s.rfind("lora_unet_", 0) == 0) s = s.substr(10);
  if (s.rfind("double_blocks_", 0) == 0) {
    size_t p = 14;
    size_t u = s.find('_', p);
    if (u == std::string::npos || u == p) return s;
    const std::string idx = s.substr(p, u - p);
    std::string tail = s.substr(u + 1);
    if (tail == "img_attn_proj") return "double_blocks." + idx + ".img_attn.proj.weight";
    if (tail == "img_attn_qkv") return "double_blocks." + idx + ".img_attn.qkv.weight";
    if (tail == "img_mlp_0") return "double_blocks." + idx + ".img_mlp.0.weight";
    if (tail == "img_mlp_2") return "double_blocks." + idx + ".img_mlp.2.weight";
    if (tail == "txt_attn_proj") return "double_blocks." + idx + ".txt_attn.proj.weight";
    if (tail == "txt_attn_qkv") return "double_blocks." + idx + ".txt_attn.qkv.weight";
    if (tail == "txt_mlp_0") return "double_blocks." + idx + ".txt_mlp.0.weight";
    if (tail == "txt_mlp_2") return "double_blocks." + idx + ".txt_mlp.2.weight";
  } else if (s.rfind("single_blocks_", 0) == 0) {
    size_t p = 14;
    size_t u = s.find('_', p);
    if (u == std::string::npos || u == p) return s;
    const std::string idx = s.substr(p, u - p);
    std::string tail = s.substr(u + 1);
    if (tail == "linear1") return "single_blocks." + idx + ".linear1.weight";
    if (tail == "linear2") return "single_blocks." + idx + ".linear2.weight";
  }
  return s;
}

} // namespace

LoraSummary inspect_lora_safetensors(const std::string& path) {
  LoraSummary out;
  out.path = path;
  const SafeTensorsSummary st = inspect_safetensors_header(path);
  if (!st.ok) {
    out.error = st.error;
    return out;
  }
  out.total_tensors = st.tensors.size();

  struct HalfEntry {
    const SafeTensorInfo* down = nullptr;
    const SafeTensorInfo* up = nullptr;
  };
  std::unordered_map<std::string, HalfEntry> map;

  const std::string kDownSuffix = ".lora_down.weight";
  const std::string kUpSuffix = ".lora_up.weight";

  for (const auto& t : st.tensors) {
    if (t.name.size() > kDownSuffix.size() &&
        t.name.compare(t.name.size() - kDownSuffix.size(), kDownSuffix.size(), kDownSuffix) == 0) {
      const std::string prefix = t.name.substr(0, t.name.size() - kDownSuffix.size());
      map[prefix].down = &t;
    } else if (t.name.size() > kUpSuffix.size() &&
               t.name.compare(t.name.size() - kUpSuffix.size(), kUpSuffix.size(), kUpSuffix) == 0) {
      const std::string prefix = t.name.substr(0, t.name.size() - kUpSuffix.size());
      map[prefix].up = &t;
    }
  }

  constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
  constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();

  for (const auto& [prefix, entry] : map) {
    if (!entry.down || !entry.up) continue;
    if (entry.down->shape.size() != 2 || entry.up->shape.size() != 2) continue;
    if (entry.down->dtype != entry.up->dtype) continue;
    const uint64_t elem_bytes = dtype_elem_bytes(entry.down->dtype);
    if (elem_bytes == 0) continue;

    const uint64_t r64 = entry.down->shape[0];
    const uint64_t in64 = entry.down->shape[1];
    const uint64_t out64 = entry.up->shape[0];
    if (r64 == 0 || in64 == 0 || out64 == 0) continue;
    if (r64 != entry.up->shape[1]) continue;
    if (r64 > kMaxU32 || in64 > kMaxU32 || out64 > kMaxU32) continue;

    if (entry.down->data_end < entry.down->data_begin || entry.up->data_end < entry.up->data_begin) continue;
    if (entry.down->data_begin > kMaxU64 - st.data_offset || entry.up->data_begin > kMaxU64 - st.data_offset) continue;

    const uint64_t down_bytes = entry.down->data_end - entry.down->data_begin;
    const uint64_t up_bytes = entry.up->data_end - entry.up->data_begin;
    if (down_bytes != r64 * in64 * elem_bytes || up_bytes != out64 * r64 * elem_bytes) continue;

    LoraPair pair;
    pair.target_tensor = normalize_lora_prefix(prefix);
    pair.dtype = entry.down->dtype;
    pair.rank = static_cast<uint32_t>(r64);
    pair.in_features = static_cast<uint32_t>(in64);
    pair.out_features = static_cast<uint32_t>(out64);
    pair.down_file_offset = st.data_offset + entry.down->data_begin;
    pair.down_bytes = down_bytes;
    pair.up_file_offset = st.data_offset + entry.up->data_begin;
    pair.up_bytes = up_bytes;
    out.pairs.push_back(std::move(pair));
  }

  std::sort(out.pairs.begin(), out.pairs.end(), [](const LoraPair& a, const LoraPair& b) {
    return a.target_tensor < b.target_tensor;
  });

  out.ok = true;
  return out;
}

int apply_lora_delta_f32(float* weight_out_in,
                         const float* down_r_in,
                         const float* up_out_r,
                         uint32_t out_features,
                         uint32_t in_features,
                         uint32_t rank,
                         float strength,
                         float alpha) noexcept {
  if (!weight_out_in || !down_r_in || !up_out_r) return -1;
  if (out_features == 0 || in_features == 0 || rank == 0) return -1;
  if (!std::isfinite(strength) || !std::isfinite(alpha) || alpha < 0.0f) return -1;
  if (strength == 0.0f) return 0;

  const float scale = strength * ((alpha > 0.0f) ? (alpha / static_cast<float>(rank)) : 1.0f);
  if (!std::isfinite(scale)) return -1;

  for (uint32_t o = 0; o < out_features; ++o) {
    float* w_row = weight_out_in + static_cast<size_t>(o) * in_features;
    const float* u_row = up_out_r + static_cast<size_t>(o) * rank;
    for (uint32_t r = 0; r < rank; ++r) {
      const float coeff = scale * u_row[r];
      const float* d_row = down_r_in + static_cast<size_t>(r) * in_features;
      for (uint32_t i = 0; i < in_features; ++i) {
        w_row[i] += coeff * d_row[i];
      }
    }
  }
  return 0;
}

} // namespace felsic::image
