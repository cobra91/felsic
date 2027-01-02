// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/mmproj_vision.hpp"

#include "felsic/omni/gguf_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace felsic::omni {

namespace {

inline uint64_t align_up(uint64_t v, uint64_t a) noexcept {
  return (v + a - 1ULL) & ~(a - 1ULL);
}

inline float f16_to_f32_host(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      exp = 1u;
      while ((mant & 0x0400u) == 0u) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline bool read_u32(std::ifstream& in, uint32_t& v) {
  return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), sizeof(v)));
}

inline bool read_u64(std::ifstream& in, uint64_t& v) {
  return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), sizeof(v)));
}

inline bool read_f32(std::ifstream& in, float& v) {
  return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), sizeof(v)));
}

inline bool read_gguf_str(std::ifstream& in, std::string& out) {
  uint64_t len = 0;
  if (!read_u64(in, len) || len > (64ULL * 1024ULL * 1024ULL)) return false;
  out.resize(static_cast<size_t>(len));
  if (len == 0) return true;
  return static_cast<bool>(in.read(out.data(), static_cast<std::streamsize>(len)));
}

bool skip_gguf_value(std::ifstream& in, uint32_t vtype) {
  switch (vtype) {
    case 0: case 1: case 7: return static_cast<bool>(in.seekg(1, std::ios::cur));
    case 2: case 3:         return static_cast<bool>(in.seekg(2, std::ios::cur));
    case 4: case 5: case 6: return static_cast<bool>(in.seekg(4, std::ios::cur));
    case 10: case 11: case 12: return static_cast<bool>(in.seekg(8, std::ios::cur));
    case 8: { std::string tmp; return read_gguf_str(in, tmp); }
    case 9: {
      uint32_t elem_type = 0;
      uint64_t count = 0;
      if (!read_u32(in, elem_type) || !read_u64(in, count)) return false;
      for (uint64_t i = 0; i < count; ++i) {
        if (!skip_gguf_value(in, elem_type)) return false;
      }
      return true;
    }
    default: return false;
  }
}

uint64_t ggml_tensor_bytes(const GgufTensorInfo& ti) noexcept {
  uint64_t n = 1;
  for (uint64_t d : ti.dims) n *= d;
  switch (ti.ggml_type) {
    case 0u: return n * 4ULL;           // F32
    case 1u: return n * 2ULL;           // F16
    case 8u: return (n % 32ULL == 0ULL) ? ((n / 32ULL) * 34ULL) : 0ULL; // Q8_0
    default: return 0ULL;
  }
}

inline float gelu_approx(float x) noexcept {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

void layernorm_row(const float* x, const float* w, const float* b, float* y, uint32_t n, float eps) noexcept {
  double sum = 0.0;
  for (uint32_t i = 0; i < n; ++i) sum += x[i];
  const float mean = static_cast<float>(sum / static_cast<double>(n));
  double var = 0.0;
  for (uint32_t i = 0; i < n; ++i) {
    const float d = x[i] - mean;
    var += static_cast<double>(d) * static_cast<double>(d);
  }
  const float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(n)) + eps);
  for (uint32_t i = 0; i < n; ++i) {
    const float wi = w ? w[i] : 1.0f;
    const float bi = b ? b[i] : 0.0f;
    y[i] = (x[i] - mean) * inv * wi + bi;
  }
}

} // namespace

struct MmprojVisionEncoder::Impl {
  std::string path;
  uint64_t file_size = 0;
  uint64_t data_offset = 0;
  std::unordered_map<std::string, GgufTensorInfo> tensors;

  bool read_tensor_f32(const std::string& name, std::vector<float>& out, std::string& error) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) {
      error = "mmproj_missing_tensor:" + name;
      return false;
    }
    const GgufTensorInfo& ti = it->second;
    const uint64_t bytes = ggml_tensor_bytes(ti);
    uint64_t n = 1;
    for (uint64_t d : ti.dims) n *= d;
    if (bytes == 0 || n == 0) {
      error = "mmproj_unsupported_tensor_type:" + name;
      return false;
    }
    if (data_offset > file_size || ti.offset > file_size - data_offset ||
        bytes > file_size - data_offset - ti.offset) {
      error = "mmproj_tensor_out_of_bounds:" + name;
      return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      error = "mmproj_open_failed:" + path;
      return false;
    }
    if (!in.seekg(static_cast<std::streamoff>(data_offset + ti.offset), std::ios::beg)) {
      error = "mmproj_seek_failed:" + name;
      return false;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(bytes));
    if (!in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(bytes))) {
      error = "mmproj_read_failed:" + name;
      return false;
    }
    out.resize(static_cast<size_t>(n));
    if (ti.ggml_type == 0u) {
      std::memcpy(out.data(), raw.data(), static_cast<size_t>(bytes));
    } else if (ti.ggml_type == 1u) {
      const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
      for (uint64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = f16_to_f32_host(p[i]);
    } else if (ti.ggml_type == 8u) {
      const uint64_t nb = n / 32ULL;
      for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw.data() + static_cast<size_t>(b * 34ULL);
        uint16_t df16 = 0;
        std::memcpy(&df16, blk, 2);
        const float d = f16_to_f32_host(df16);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (int j = 0; j < 32; ++j) {
          out[static_cast<size_t>(b * 32ULL + j)] = d * static_cast<float>(qs[j]);
        }
      }
    }
    return true;
  }

  static void matmul_row(const float* w, const float* b, const float* x, float* y,
                         uint32_t out_dim, uint32_t in_dim) noexcept {
    for (uint32_t r = 0; r < out_dim; ++r) {
      const float* wr = w + static_cast<size_t>(r) * in_dim;
      float acc = b ? b[r] : 0.0f;
      for (uint32_t c = 0; c < in_dim; ++c) acc += wr[c] * x[c];
      y[r] = acc;
    }
  }
};

MmprojVisionEncoder::~MmprojVisionEncoder() {
  unload();
}

void MmprojVisionEncoder::unload() noexcept {
  delete impl_;
  impl_ = nullptr;
  tensor_count_ = 0;
  file_size_bytes_ = 0;
  loaded_ = false;
}

bool MmprojVisionEncoder::load(const std::string& gguf_path, std::string& error) {
  unload();
  std::ifstream in(gguf_path, std::ios::binary | std::ios::ate);
  if (!in) {
    error = "mmproj_open_failed:" + gguf_path;
    return false;
  }
  const uint64_t fsize = static_cast<uint64_t>(in.tellg());
  in.seekg(0, std::ios::beg);

  char magic[4] = {};
  uint32_t version = 0;
  uint64_t n_tensors = 0;
  uint64_t n_kv = 0;
  if (!in.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
      !read_u32(in, version) || (version != 2u && version != 3u) ||
      !read_u64(in, n_tensors) || !read_u64(in, n_kv)) {
    error = "mmproj_invalid_gguf_header";
    return false;
  }

  MmprojVisionConfig cfg;
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string k;
    uint32_t vt = 0;
    if (!read_gguf_str(in, k) || !read_u32(in, vt)) {
      error = "mmproj_metadata_read_error";
      return false;
    }
    bool kv_ok = true;
    if (k == "clip.projector_type" && vt == 8u) {
      kv_ok = read_gguf_str(in, cfg.projector_type);
    } else if (k == "clip.vision.image_size" && vt == 4u) {
      kv_ok = read_u32(in, cfg.image_size);
    } else if (k == "clip.vision.patch_size" && vt == 4u) {
      kv_ok = read_u32(in, cfg.patch_size);
    } else if (k == "clip.vision.spatial_merge_size" && vt == 4u) {
      kv_ok = read_u32(in, cfg.spatial_merge_size);
    } else if (k == "clip.vision.embedding_length" && vt == 4u) {
      kv_ok = read_u32(in, cfg.embed_dim);
    } else if (k == "clip.vision.feed_forward_length" && vt == 4u) {
      kv_ok = read_u32(in, cfg.ffn_dim);
    } else if (k == "clip.vision.block_count" && vt == 4u) {
      kv_ok = read_u32(in, cfg.num_layers);
    } else if (k == "clip.vision.attention.head_count" && vt == 4u) {
      kv_ok = read_u32(in, cfg.num_heads);
    } else if (k == "clip.vision.projection_dim" && vt == 4u) {
      kv_ok = read_u32(in, cfg.projection_dim);
    } else if (k == "clip.vision.attention.layer_norm_epsilon" && vt == 6u) {
      kv_ok = read_f32(in, cfg.layer_norm_eps);
    } else if (k == "clip.use_gelu" && vt == 7u) {
      uint8_t b = 0;
      kv_ok = static_cast<bool>(in.read(reinterpret_cast<char*>(&b), 1));
      if (kv_ok) cfg.use_gelu = (b != 0);
    } else if ((k == "clip.vision.image_mean" || k == "clip.vision.image_std") && vt == 9u) {
      uint32_t et = 0;
      uint64_t cnt = 0;
      if (!read_u32(in, et) || !read_u64(in, cnt)) {
        error = "mmproj_array_read_error";
        return false;
      }
      float* dst = (k == "clip.vision.image_mean") ? cfg.image_mean : cfg.image_std;
      for (uint64_t j = 0; j < cnt; ++j) {
        if (et == 6u && j < 3u) {
          if (!read_f32(in, dst[j])) { error = "mmproj_array_read_error"; return false; }
        } else if (!skip_gguf_value(in, et)) {
          error = "mmproj_array_skip_error";
          return false;
        }
      }
    } else {
      if (!skip_gguf_value(in, vt)) {
        error = "mmproj_kv_skip_error:" + k;
        return false;
      }
    }
    if (!kv_ok) {
      error = "mmproj_metadata_read_error:" + k;
      return false;
    }
  }

  auto* im = new Impl();
  im->path = gguf_path;
  for (uint64_t i = 0; i < n_tensors; ++i) {
    GgufTensorInfo ti;
    uint32_t nd = 0;
    if (!read_gguf_str(in, ti.name) || !read_u32(in, nd) || nd > 8u) {
      delete im;
      error = "mmproj_tensor_header_error";
      return false;
    }
    ti.dims.resize(nd);
    for (uint32_t d = 0; d < nd; ++d) {
      if (!read_u64(in, ti.dims[d])) {
        delete im;
        error = "mmproj_tensor_dim_error";
        return false;
      }
    }
    if (!read_u32(in, ti.ggml_type) || !read_u64(in, ti.offset)) {
      delete im;
      error = "mmproj_tensor_info_error";
      return false;
    }
    im->tensors[ti.name] = std::move(ti);
  }
  im->file_size = fsize;
  im->data_offset = align_up(static_cast<uint64_t>(in.tellg()), 32ULL);
  for (int c = 0; c < 3; ++c) {
    if (!std::isfinite(cfg.image_std[c]) || cfg.image_std[c] == 0.0f) {
      delete im;
      error = "mmproj_invalid_image_std";
      return false;
    }
  }

  cfg_ = cfg;
  tensor_count_ = static_cast<uint32_t>(n_tensors);
  file_size_bytes_ = fsize;
  impl_ = im;
  loaded_ = true;
  return true;
}

bool MmprojVisionEncoder::encode_rgb(const uint8_t* rgb,
                                     uint32_t width,
                                     uint32_t height,
                                     std::vector<float>& out_embeddings,
                                     uint32_t& out_num_tokens,
                                     std::string& error) const {
  if (!loaded_ || !impl_) {
    error = "mmproj_not_loaded";
    return false;
  }
  if (!rgb || width == 0 || height == 0 || cfg_.patch_size == 0 || cfg_.spatial_merge_size == 0) {
    error = "mmproj_invalid_image";
    return false;
  }
  // Use a grid divisible by spatial_merge_size (e.g., 2x2 merge -> at least 1 merged token).
  const uint32_t ps = cfg_.patch_size;
  const uint32_t merge = cfg_.spatial_merge_size;
  const uint32_t grid_w = std::max(merge, ((std::min(width, cfg_.image_size) / ps) / merge) * merge);
  const uint32_t grid_h = std::max(merge, ((std::min(height, cfg_.image_size) / ps) / merge) * merge);
  const uint32_t n_patches = grid_w * grid_h;
  const uint32_t n_merged = n_patches / (merge * merge);
  const uint32_t dim = cfg_.embed_dim;
  const uint32_t merge_dim = dim * merge * merge;

  // Load patch embedding, positional embedding, post LayerNorm, and projector weights.
  std::vector<float> patch_w, patch_b, pos_embd, post_ln_w, post_ln_b;
  std::vector<float> mm0_w, mm0_b, mm2_w, mm2_b;
  if (!impl_->read_tensor_f32("v.patch_embd.weight", patch_w, error) ||
      !impl_->read_tensor_f32("v.patch_embd.bias", patch_b, error) ||
      !impl_->read_tensor_f32("v.position_embd.weight", pos_embd, error) ||
      !impl_->read_tensor_f32("v.post_ln.weight", post_ln_w, error) ||
      !impl_->read_tensor_f32("v.post_ln.bias", post_ln_b, error) ||
      !impl_->read_tensor_f32("mm.0.weight", mm0_w, error) ||
      !impl_->read_tensor_f32("mm.0.bias", mm0_b, error) ||
      !impl_->read_tensor_f32("mm.2.weight", mm2_w, error) ||
      !impl_->read_tensor_f32("mm.2.bias", mm2_b, error)) {
    return false;
  }

  // 1. Patchify + linear patch embedding + positional embedding.
  const uint32_t target_w = grid_w * ps;
  const uint32_t target_h = grid_h * ps;
  const uint32_t patch_elems = ps * ps * 3u;
  if (patch_w.size() != static_cast<size_t>(dim) * patch_elems ||
      patch_b.size() != dim ||
      post_ln_w.size() != dim || post_ln_b.size() != dim ||
      mm0_w.size() != static_cast<size_t>(merge_dim) * merge_dim ||
      mm0_b.size() != merge_dim ||
      mm2_w.size() != static_cast<size_t>(cfg_.projection_dim) * merge_dim ||
      mm2_b.size() != cfg_.projection_dim) {
    error = "mmproj_tensor_shape_mismatch";
    return false;
  }
  std::vector<float> patches(static_cast<size_t>(n_patches) * dim, 0.0f);
  std::vector<float> pbuf(patch_elems, 0.0f);
  for (uint32_t gy = 0; gy < grid_h; ++gy) {
    for (uint32_t gx = 0; gx < grid_w; ++gx) {
      const uint32_t pid = gy * grid_w + gx;
      for (uint32_t py = 0; py < ps; ++py) {
        const uint32_t sy = std::min(height - 1u, (gy * ps + py) * height / target_h);
        for (uint32_t px = 0; px < ps; ++px) {
          const uint32_t sx = std::min(width - 1u, (gx * ps + px) * width / target_w);
          const uint8_t* p = rgb + (static_cast<size_t>(sy) * width + sx) * 3u;
          for (uint32_t c = 0; c < 3u; ++c) {
            const float norm = (static_cast<float>(p[c]) / 255.0f - cfg_.image_mean[c]) / cfg_.image_std[c];
            pbuf[c * (ps * ps) + py * ps + px] = norm;
          }
        }
      }
      float* dst = patches.data() + static_cast<size_t>(pid) * dim;
      Impl::matmul_row(patch_w.data(), patch_b.data(), pbuf.data(), dst, dim, patch_elems);
      const uint32_t pos_rows = static_cast<uint32_t>(pos_embd.size() / dim);
      if (pos_rows > 0u) {
        const float* pe = pos_embd.data() + static_cast<size_t>(pid % pos_rows) * dim;
        for (uint32_t d = 0; d < dim; ++d) dst[d] += pe[d];
      }
    }
  }

  // 2. Post-LayerNorm + 2x2 spatial merge + qwen3vl_merger MLP (mm.0 -> GELU -> mm.2).
  std::vector<float> normed(dim);
  std::vector<float> merged(merge_dim);
  std::vector<float> hidden(merge_dim);
  out_num_tokens = n_merged;
  out_embeddings.assign(static_cast<size_t>(n_merged) * cfg_.projection_dim, 0.0f);

  for (uint32_t my = 0; my < grid_h / merge; ++my) {
    for (uint32_t mx = 0; mx < grid_w / merge; ++mx) {
      const uint32_t mid = my * (grid_w / merge) + mx;
      uint32_t slot = 0;
      for (uint32_t dy = 0; dy < merge; ++dy) {
        for (uint32_t dx = 0; dx < merge; ++dx) {
          const uint32_t pid = (my * merge + dy) * grid_w + (mx * merge + dx);
          layernorm_row(patches.data() + static_cast<size_t>(pid) * dim,
                        post_ln_w.data(), post_ln_b.data(), normed.data(), dim, cfg_.layer_norm_eps);
          std::memcpy(merged.data() + static_cast<size_t>(slot++) * dim, normed.data(), dim * sizeof(float));
        }
      }
      Impl::matmul_row(mm0_w.data(), mm0_b.data(), merged.data(), hidden.data(), merge_dim, merge_dim);
      if (cfg_.use_gelu) {
        for (uint32_t i = 0; i < merge_dim; ++i) hidden[i] = gelu_approx(hidden[i]);
      }
      float* out_row = out_embeddings.data() + static_cast<size_t>(mid) * cfg_.projection_dim;
      Impl::matmul_row(mm2_w.data(), mm2_b.data(), hidden.data(), out_row, cfg_.projection_dim, merge_dim);
    }
  }
  return true;
}

} // namespace felsic::omni
