// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/video/h3_dit_runner.hpp"

#include "felsic_kernels/h3_ops.hpp"
#include "felsic_kernels/klein9b_ops.hpp"
#include "felsic_kernels/omni_kquant.hpp"

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace felsic::video {

namespace {

template <typename T>
bool read_le(std::ifstream& f, T& out) {
  f.read(reinterpret_cast<char*>(&out), sizeof(T));
  return f.gcount() == static_cast<std::streamsize>(sizeof(T));
}

bool read_gguf_str(std::ifstream& f, std::string& out) {
  uint64_t len = 0;
  if (!read_le(f, len) || len > 16ULL * 1024ULL * 1024ULL) return false;
  out.resize(static_cast<size_t>(len));
  if (len > 0) {
    f.read(out.data(), static_cast<std::streamsize>(len));
    if (static_cast<uint64_t>(f.gcount()) != len) return false;
  }
  return true;
}

uint64_t scalar_size(uint32_t t) noexcept {
  switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
  }
}

bool skip_gguf_val(std::ifstream& f, uint32_t vt) {
  if (vt == 8) {
    std::string tmp;
    return read_gguf_str(f, tmp);
  }
  if (vt == 9) {
    uint32_t et = 0;
    uint64_t el = 0;
    if (!read_le(f, et) || !read_le(f, el)) return false;
    if (et == 8) {
      if (el > 16ULL * 1024ULL * 1024ULL) return false;
      for (uint64_t i = 0; i < el; ++i) {
        std::string tmp;
        if (!read_gguf_str(f, tmp)) return false;
      }
      return true;
    }
    const uint64_t sz = scalar_size(et);
    if (sz == 0 || el > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()) / sz) return false;
    f.seekg(static_cast<std::streamoff>(el * sz), std::ios::cur);
    return f.good();
  }
  const uint64_t sz = scalar_size(vt);
  if (sz == 0) return false;
  f.seekg(static_cast<std::streamoff>(sz), std::ios::cur);
  return f.good();
}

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

inline float bf16_to_f32(uint16_t b) noexcept {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline uint64_t tensor_bytes(uint32_t ggml_type, uint64_t rows, uint64_t cols) noexcept {
  if (rows == 0 || cols == 0) return 0;
  switch (ggml_type) {
    case 0: return rows * cols * 4ULL;
    case 1: case 30: return rows * cols * 2ULL;
    case 10: return (cols % kernels::kQkK == 0) ? rows * (cols / kernels::kQkK) * sizeof(kernels::BlockQ2K) : 0;
    case 11: return (cols % kernels::kQkK == 0) ? rows * (cols / kernels::kQkK) * sizeof(kernels::BlockQ3K) : 0;
    case 12: return (cols % kernels::kQkK == 0) ? rows * (cols / kernels::kQkK) * sizeof(kernels::BlockQ4K) : 0;
    default: return 0;
  }
}

void decode_to_f32(const uint8_t* raw, uint32_t ggml_type, size_t n, std::vector<float>& out) {
  out.resize(n);
  if (ggml_type == 0) {
    std::memcpy(out.data(), raw, n * sizeof(float));
  } else if (ggml_type == 1) {
    const auto* p = reinterpret_cast<const uint16_t*>(raw);
    for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]);
  } else if (ggml_type == 30) {
    const auto* p = reinterpret_cast<const uint16_t*>(raw);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
  }
}

void rmsnorm_cpu(const float* x, const float* w, float* y, size_t rows, uint32_t dim, float eps = 1e-5f) noexcept {
  for (size_t r = 0; r < rows; ++r) {
    const float* xr = x + r * dim;
    float* yr = y + r * dim;
    double ss = 0.0;
    for (uint32_t i = 0; i < dim; ++i) ss += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
    for (uint32_t i = 0; i < dim; ++i) yr[i] = xr[i] * inv * w[i];
  }
}

void linear_f32_cpu(const float* x, const float* w, const float* b, float* y,
                    uint32_t m, uint32_t n, uint32_t k) noexcept {
  for (uint32_t tok = 0; tok < m; ++tok) {
    const float* xt = x + static_cast<size_t>(tok) * k;
    for (uint32_t row = 0; row < n; ++row) {
      const float* wr = w + static_cast<size_t>(row) * k;
      double acc = b ? static_cast<double>(b[row]) : 0.0;
      for (uint32_t i = 0; i < k; ++i) acc += static_cast<double>(xt[i]) * static_cast<double>(wr[i]);
      y[static_cast<size_t>(tok) * n + row] = static_cast<float>(acc);
    }
  }
}

#ifdef FELSIC_KERNELS_CUDA
struct DevBuf {
  void* ptr = nullptr;
  size_t cap = 0;
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  ~DevBuf() { if (ptr) cudaFree(ptr); }
  bool alloc(size_t bytes, std::string& err) {
    if (bytes == 0) { err = "h3_dit_zero_alloc"; return false; }
    if (ptr && bytes <= cap) return true;
    if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
    const cudaError_t st = cudaMalloc(&ptr, bytes);
    if (st != cudaSuccess) { err = std::string("h3_dit_malloc:") + cudaGetErrorString(st); return false; }
    cap = bytes;
    return true;
  }
  bool upload(const void* src, size_t bytes, std::string& err) {
    if (!alloc(bytes, err)) return false;
    const cudaError_t st = cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice);
    if (st != cudaSuccess) { err = std::string("h3_dit_h2d:") + cudaGetErrorString(st); return false; }
    return true;
  }
  template <typename T>
  T* as() noexcept { return static_cast<T*>(ptr); }
};
#endif

} // namespace

H3DitRunner::~H3DitRunner() {
  release_cache();
}

void H3DitRunner::release_cache() noexcept {
#ifdef FELSIC_KERNELS_CUDA
  if (!dev_cache_.empty()) {
    cudaSetDevice(gpu_index_ >= 0 ? gpu_index_ : 0);
    for (auto& kv : dev_cache_) {
      if (kv.second.ptr) cudaFree(kv.second.ptr);
    }
    dev_cache_.clear();
  }
#endif
  vec_cache_.clear();
}

bool H3DitRunner::load_index(std::string& error) {
  release_cache();
  loaded_ = false;
  arch_.clear();
  num_blocks_ = 0;
  video_out_dim_ = 0;
  has_audio_ = false;
  tensors_.clear();

  std::ifstream f(path_, std::ios::binary);
  if (!f.is_open()) {
    error = "h3_dit_cannot_open";
    return false;
  }
  char magic[4]{};
  f.read(magic, 4);
  if (f.gcount() != 4 || std::string(magic, 4) != "GGUF") {
    error = "h3_dit_bad_magic";
    return false;
  }
  uint32_t ver = 0;
  uint64_t nt = 0, nkv = 0;
  if (!read_le(f, ver) || !read_le(f, nt) || !read_le(f, nkv) || ver < 2 || ver > 3) {
    error = "h3_dit_bad_header";
    return false;
  }
  for (uint64_t i = 0; i < nkv; ++i) {
    std::string k;
    uint32_t vt = 0;
    if (!read_gguf_str(f, k) || !read_le(f, vt)) {
      error = "h3_dit_bad_kv";
      return false;
    }
    if (k == "general.architecture" && vt == 8) {
      if (!read_gguf_str(f, arch_)) { error = "h3_dit_bad_arch"; return false; }
    } else if (!skip_gguf_val(f, vt)) {
      error = "h3_dit_skip_kv_failed";
      return false;
    }
  }
  if (nt > (1ULL << 20)) {
    error = "h3_dit_too_many_tensors";
    return false;
  }
  struct RawInfo { std::string name; std::vector<uint64_t> dims; uint32_t tt; uint64_t rel; };
  std::vector<RawInfo> raw;
  raw.reserve(static_cast<size_t>(nt));
  for (uint64_t i = 0; i < nt; ++i) {
    RawInfo r;
    uint32_t nd = 0;
    if (!read_gguf_str(f, r.name) || !read_le(f, nd) || nd > 8) {
      error = "h3_dit_bad_tensor_entry";
      return false;
    }
    r.dims.resize(nd);
    for (uint32_t d = 0; d < nd; ++d) {
      if (!read_le(f, r.dims[d])) { error = "h3_dit_bad_tensor_dim"; return false; }
    }
    if (!read_le(f, r.tt) || !read_le(f, r.rel)) {
      error = "h3_dit_bad_tensor_meta";
      return false;
    }
    if (r.name == "audio_patch_proj.weight") has_audio_ = true;
    if (r.name == "final_layer.video_out.weight" && r.dims.size() == 2 &&
        r.dims[1] > 0 && r.dims[1] <= std::numeric_limits<uint32_t>::max()) {
      video_out_dim_ = static_cast<uint32_t>(r.dims[1]);
    }
    if (r.name.rfind("blocks.", 0) == 0) {
      const size_t dot = r.name.find('.', 7);
      if (dot != std::string::npos && dot > 7) {
        uint32_t idx = 0;
        const auto res = std::from_chars(r.name.data() + 7, r.name.data() + dot, idx);
        if (res.ec == std::errc() && res.ptr == r.name.data() + dot && idx < 4096u) {
          if (idx + 1u > num_blocks_) num_blocks_ = idx + 1u;
        }
      }
    }
    raw.push_back(std::move(r));
  }
  const auto pos = f.tellg();
  if (pos < 0) { error = "h3_dit_tellg_failed"; return false; }
  const uint64_t data_off = (static_cast<uint64_t>(pos) + 31ULL) & ~31ULL;
  for (auto& r : raw) {
    if (r.rel > std::numeric_limits<uint64_t>::max() - data_off) {
      error = "h3_dit_offset_overflow";
      return false;
    }
    H3DitTensorInfo ti{r.name, std::move(r.dims), r.tt, data_off + r.rel};
    tensors_[r.name] = std::move(ti);
  }
  if (num_blocks_ == 0 || video_out_dim_ == 0) {
    error = "h3_dit_incomplete";
    return false;
  }
  loaded_ = true;
  return true;
}

bool H3DitRunner::predict_velocity_f32(const float* video_latents,
                                       uint32_t video_tokens,
                                       const float* video_coords,
                                       const float* text_cond,
                                       uint32_t text_tokens,
                                       float t_norm,
                                       std::vector<float>& out_video_vel,
                                       std::string& error,
                                       const float* audio_latents,
                                       uint32_t audio_tokens,
                                       std::vector<float>* out_audio_vel,
                                       uint32_t max_blocks_override) const {
#ifndef FELSIC_KERNELS_CUDA
  (void)video_latents; (void)video_tokens; (void)video_coords; (void)text_cond;
  (void)text_tokens; (void)t_norm; (void)out_video_vel; (void)audio_latents;
  (void)audio_tokens; (void)out_audio_vel; (void)max_blocks_override;
  error = "h3_dit_cuda_disabled";
  return false;
#else
  if (!loaded_ || !video_latents || video_tokens == 0 || !text_cond || text_tokens == 0) {
    error = "h3_dit_invalid_input";
    return false;
  }
  const cudaError_t dst = cudaSetDevice(gpu_index_ >= 0 ? gpu_index_ : 0);
  if (dst != cudaSuccess) {
    error = std::string("h3_dit_set_device:") + cudaGetErrorString(dst);
    return false;
  }

  constexpr uint32_t H = 5376u;
  constexpr uint32_t HEADS = 56u;
  constexpr uint32_t HD = 128u;
  constexpr uint32_t QDIM = HEADS * HD; // 7168
  constexpr uint32_t MLP_MID = 14336u;
  constexpr uint32_t MLP_OUT = 28672u;
  constexpr uint32_t COND_IN = 5120u;
  constexpr uint32_t VID_PATCH = 96u;
  constexpr uint32_t AUD_PATCH = 32u;

  std::ifstream gf(path_, std::ios::binary);
  if (!gf.is_open()) {
    error = "h3_dit_reopen_failed";
    return false;
  }

  constexpr uint64_t kMaxOff = static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());
  auto read_raw = [&](const std::string& name, uint64_t rows, uint64_t cols,
                      std::vector<uint8_t>& buf, uint32_t& out_type) -> bool {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) { error = "h3_dit_missing:" + name; return false; }
    uint64_t prod = 1;
    for (uint64_t d : it->second.dims) {
      if (d == 0 || prod > std::numeric_limits<uint64_t>::max() / d) { error = "h3_dit_bad_shape:" + name; return false; }
      prod *= d;
    }
    if (rows == 0 || cols > std::numeric_limits<uint64_t>::max() / rows || prod != rows * cols) {
      error = "h3_dit_shape_mismatch:" + name;
      return false;
    }
    const uint64_t bytes = tensor_bytes(it->second.ggml_type, rows, cols);
    if (bytes == 0 || it->second.abs_offset > kMaxOff || bytes > kMaxOff - it->second.abs_offset) {
      error = "h3_dit_bad_type_or_size:" + name;
      return false;
    }
    buf.resize(static_cast<size_t>(bytes));
    gf.seekg(static_cast<std::streamoff>(it->second.abs_offset), std::ios::beg);
    gf.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes));
    if (!gf.good()) { error = "h3_dit_short_read:" + name; return false; }
    out_type = it->second.ggml_type;
    return true;
  };

  auto read_vec_f32 = [&](const std::string& name, uint32_t len, std::vector<float>& out) -> bool {
    const auto cit = vec_cache_.find(name);
    if (cit != vec_cache_.end() && cit->second.size() == len) {
      out = cit->second;
      return true;
    }
    std::vector<uint8_t> raw;
    uint32_t tt = 0;
    if (!read_raw(name, 1u, len, raw, tt)) return false;
    if (tt != 0u && tt != 1u && tt != 30u) { error = "h3_dit_vec_bad_type:" + name; return false; }
    decode_to_f32(raw.data(), tt, len, out);
    vec_cache_[name] = out;
    return true;
  };

  DevBuf d_w, d_in, d_out, d_q, d_k, d_v, d_sdpa_out;
  // Reserve headroom so VRAM never OOMs during activations/SDPA/VAE decode.
  constexpr size_t kVramHeadroomBytes = 1024ULL * 1024ULL * 1024ULL;
  auto linear_gpu = [&](const std::string& w_name, const std::string& b_name,
                        const float* x_host, uint32_t m, uint32_t n, uint32_t k,
                        std::vector<float>& y_host) -> bool {
    const void* w_dev_ptr = nullptr;
    uint32_t tt = 0;
    const auto cit = dev_cache_.find(w_name);
    if (cit != dev_cache_.end()) {
      w_dev_ptr = cit->second.ptr;
      tt = cit->second.ggml_type;
      y_host.resize(static_cast<size_t>(m) * n);
    } else {
      std::vector<uint8_t> raw;
      if (!read_raw(w_name, n, k, raw, tt)) return false;
      y_host.resize(static_cast<size_t>(m) * n);
      if (tt == 0u) {
        std::vector<float> wf, bf;
        decode_to_f32(raw.data(), tt, static_cast<size_t>(n) * k, wf);
        if (!b_name.empty() && !read_vec_f32(b_name, n, bf)) return false;
        linear_f32_cpu(x_host, wf.data(), bf.empty() ? nullptr : bf.data(), y_host.data(), m, n, k);
        return true;
      }
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > raw.size() + kVramHeadroomBytes) {
        void* cached_ptr = nullptr;
        if (cudaMalloc(&cached_ptr, raw.size()) == cudaSuccess) {
          if (cudaMemcpy(cached_ptr, raw.data(), raw.size(), cudaMemcpyHostToDevice) == cudaSuccess) {
            dev_cache_[w_name] = CachedDevTensor{cached_ptr, raw.size(), tt};
            w_dev_ptr = cached_ptr;
          } else {
            cudaFree(cached_ptr);
          }
        }
      }
      if (!w_dev_ptr) {
        if (!d_w.upload(raw.data(), raw.size(), error)) return false;
        w_dev_ptr = d_w.ptr;
      }
    }
    if (!d_in.upload(x_host, static_cast<size_t>(m) * k * sizeof(float), error) ||
        !d_out.alloc(static_cast<size_t>(m) * n * sizeof(float), error)) {
      return false;
    }
    int rc = -1;
    if (tt == 1u) rc = kernels::launch_h3_f16_gemm_f32(static_cast<const uint16_t*>(w_dev_ptr), nullptr, d_in.as<float>(), d_out.as<float>(), m, n, k);
    else if (tt == 30u) rc = kernels::launch_h3_bf16_gemm_f32(static_cast<const uint16_t*>(w_dev_ptr), nullptr, d_in.as<float>(), d_out.as<float>(), m, n, k);
    else if (tt == 10u) rc = kernels::launch_h3_q2k_gemm_f32(static_cast<const kernels::BlockQ2K*>(w_dev_ptr), d_in.as<float>(), d_out.as<float>(), m, n, k);
    else if (tt == 11u) rc = kernels::launch_h3_q3k_gemm_f32(static_cast<const kernels::BlockQ3K*>(w_dev_ptr), d_in.as<float>(), d_out.as<float>(), m, n, k);
    else if (tt == 12u) rc = kernels::launch_h3_q4k_gemm_f32(static_cast<const kernels::BlockQ4K*>(w_dev_ptr), d_in.as<float>(), d_out.as<float>(), m, n, k);
    if (rc != 0) { error = "h3_dit_gemm_fail:" + w_name + ":" + std::to_string(rc); return false; }
    const cudaError_t cst = cudaMemcpy(y_host.data(), d_out.ptr, y_host.size() * sizeof(float), cudaMemcpyDeviceToHost);
    if (cst != cudaSuccess) {
      error = "h3_dit_d2h:" + w_name + ":" + cudaGetErrorString(cst);
      return false;
    }
    if (!b_name.empty()) {
      std::vector<float> bf;
      if (!read_vec_f32(b_name, n, bf)) return false;
      for (uint32_t t = 0; t < m; ++t) {
        float* row = y_host.data() + static_cast<size_t>(t) * n;
        for (uint32_t r = 0; r < n; ++r) row[r] += bf[r];
      }
    }
    return true;
  };

  // 1. adaln_t_table lookup: stored [1025, 8] row-major -> interpolate t_emb[8].
  std::vector<uint8_t> tab_raw;
  uint32_t tab_tt = 0;
  if (!read_raw("adaln_t_table", 1025u, 8u, tab_raw, tab_tt)) return false;
  std::vector<float> tab_f32;
  decode_to_f32(tab_raw.data(), tab_tt, 1025u * 8u, tab_f32);
  const float tc = std::isfinite(t_norm) ? std::clamp(t_norm, 0.0f, 1.0f) : 0.0f;
  const float pos = tc * 1024.0f;
  const uint32_t i0 = static_cast<uint32_t>(std::floor(pos));
  const uint32_t i1 = (i0 + 1u < 1025u) ? (i0 + 1u) : 1024u;
  const float frac = pos - static_cast<float>(i0);
  float t_emb[8];
  for (uint32_t c = 0; c < 8u; ++c) {
    t_emb[c] = tab_f32[static_cast<size_t>(i0) * 8u + c] * (1.0f - frac) +
               tab_f32[static_cast<size_t>(i1) * 8u + c] * frac;
  }

  // 2. Project text condition [text_tokens, 5120] -> [text_tokens, 5376] and video patches [video_tokens, 96] -> [video_tokens, 5376].
  std::vector<float> cond_h, vid_h, aud_h;
  if (!linear_gpu("condition_proj.weight", "condition_proj.bias", text_cond, text_tokens, H, COND_IN, cond_h)) return false;
  if (!linear_gpu("video_patch_proj.weight", "video_patch_proj.bias", video_latents, video_tokens, H, VID_PATCH, vid_h)) return false;
  const bool use_aud = has_audio_ && audio_latents && audio_tokens > 0;
  if (use_aud) {
    if (!linear_gpu("audio_patch_proj.weight", "audio_patch_proj.bias", audio_latents, audio_tokens, H, AUD_PATCH, aud_h)) return false;
  }

  // 2b. Load rope.inv_freq [16] for 3D MM-RoPE (axes: t=32, h=32, w=32, pad=32 -> 128).
  std::vector<float> inv_freq;
  if (!read_vec_f32("rope.inv_freq", 16u, inv_freq)) return false;

  // Build default coords [S_total, 3] for 3D MM-RoPE when video_coords is supplied or derived.
  const uint64_t s_total_u64 = static_cast<uint64_t>(video_tokens) +
                               (use_aud ? static_cast<uint64_t>(audio_tokens) : 0ULL) +
                               static_cast<uint64_t>(text_tokens);
  if (s_total_u64 == 0 || s_total_u64 > std::numeric_limits<uint32_t>::max()) {
    error = "h3_dit_seq_len_overflow";
    return false;
  }
  const uint32_t S_total = static_cast<uint32_t>(s_total_u64);
  std::vector<float> rope_coords(static_cast<size_t>(S_total) * 3u, 0.0f);
  if (video_coords) {
    std::memcpy(rope_coords.data(), video_coords, static_cast<size_t>(video_tokens) * 3u * sizeof(float));
  } else {
    const uint32_t side = static_cast<uint32_t>(std::round(std::sqrt(static_cast<double>(video_tokens))));
    const uint32_t w_dim = (side > 0u && side * side == video_tokens) ? side : video_tokens;
    for (uint32_t i = 0; i < video_tokens; ++i) {
      rope_coords[static_cast<size_t>(i) * 3u + 0u] = 0.0f;
      rope_coords[static_cast<size_t>(i) * 3u + 1u] = static_cast<float>(i / w_dim);
      rope_coords[static_cast<size_t>(i) * 3u + 2u] = static_cast<float>(i % w_dim);
    }
  }
  const uint32_t aud_start = video_tokens;
  const uint32_t txt_start = video_tokens + (use_aud ? audio_tokens : 0u);
  if (use_aud) {
    for (uint32_t i = 0; i < audio_tokens; ++i) {
      rope_coords[static_cast<size_t>(aud_start + i) * 3u + 0u] = static_cast<float>(i);
    }
  }
  for (uint32_t i = 0; i < text_tokens; ++i) {
    rope_coords[static_cast<size_t>(txt_start + i) * 3u + 0u] = static_cast<float>(i);
  }

  // 3. GPU-resident helper for cached weight pointer + F32 vector caching on device.
  auto get_cached_vec_dev = [&](const std::string& name, uint32_t len, const float*& out_dev) -> bool {
    const std::string key = "__vec__" + name;
    const auto cit = dev_cache_.find(key);
    if (cit != dev_cache_.end() && cit->second.bytes == static_cast<size_t>(len) * sizeof(float)) {
      out_dev = static_cast<const float*>(cit->second.ptr);
      return true;
    }
    std::vector<float> hv;
    if (!read_vec_f32(name, len, hv)) return false;
    const size_t bytes = hv.size() * sizeof(float);
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess ||
        cudaMemcpy(ptr, hv.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      if (ptr) cudaFree(ptr);
      error = "h3_dit_vec_gpu_alloc:" + name;
      return false;
    }
    if (cit != dev_cache_.end() && cit->second.ptr) cudaFree(cit->second.ptr);
    dev_cache_[key] = CachedDevTensor{ptr, bytes, 0u};
    out_dev = static_cast<const float*>(ptr);
    return true;
  };

  auto linear_dev = [&](const std::string& w_name, const float* d_x_in, float* d_y_out,
                        uint32_t m, uint32_t n, uint32_t k) -> bool {
    const void* w_dev_ptr = nullptr;
    uint32_t tt = 0;
    const auto cit = dev_cache_.find(w_name);
    if (cit != dev_cache_.end()) {
      w_dev_ptr = cit->second.ptr;
      tt = cit->second.ggml_type;
    } else {
      std::vector<uint8_t> raw;
      if (!read_raw(w_name, n, k, raw, tt)) return false;
      if (tt == 0u) {
        error = "h3_dit_unexpected_f32_weight:" + w_name;
        return false;
      }
      size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > kVramHeadroomBytes && raw.size() < free_b - kVramHeadroomBytes) {
        void* cached_ptr = nullptr;
        if (cudaMalloc(&cached_ptr, raw.size()) == cudaSuccess) {
          if (cudaMemcpy(cached_ptr, raw.data(), raw.size(), cudaMemcpyHostToDevice) == cudaSuccess) {
            dev_cache_[w_name] = CachedDevTensor{cached_ptr, raw.size(), tt};
            w_dev_ptr = cached_ptr;
          } else {
            cudaFree(cached_ptr);
          }
        }
      }
      if (!w_dev_ptr) {
        if (!d_w.upload(raw.data(), raw.size(), error)) return false;
        w_dev_ptr = d_w.ptr;
      }
    }
    int rc = -1;
    if (tt == 1u) rc = kernels::launch_h3_f16_gemm_f32(static_cast<const uint16_t*>(w_dev_ptr), nullptr, d_x_in, d_y_out, m, n, k);
    else if (tt == 30u) rc = kernels::launch_h3_bf16_gemm_f32(static_cast<const uint16_t*>(w_dev_ptr), nullptr, d_x_in, d_y_out, m, n, k);
    else if (tt == 10u) rc = kernels::launch_h3_q2k_gemm_f32(static_cast<const kernels::BlockQ2K*>(w_dev_ptr), d_x_in, d_y_out, m, n, k);
    else if (tt == 11u) rc = kernels::launch_h3_q3k_gemm_f32(static_cast<const kernels::BlockQ3K*>(w_dev_ptr), d_x_in, d_y_out, m, n, k);
    else if (tt == 12u) rc = kernels::launch_h3_q4k_gemm_f32(static_cast<const kernels::BlockQ4K*>(w_dev_ptr), d_x_in, d_y_out, m, n, k);
    if (rc != 0) { error = "h3_dit_gemm_fail:" + w_name + ":" + std::to_string(rc); return false; }
    return true;
  };

  // Pre-allocate reusable GPU activation buffers (zero D2H/H2D inside all 50 blocks!).
  DevBuf d_x, d_norm, d_qkv, d_fc1, d_act, d_proj, d_mod, d_coords, d_inv_freq;
  if (!d_norm.alloc(static_cast<size_t>(S_total) * H * sizeof(float), error) ||
      !d_qkv.alloc(static_cast<size_t>(S_total) * QDIM * 3u * sizeof(float), error) ||
      !d_q.alloc(static_cast<size_t>(S_total) * QDIM * sizeof(float), error) ||
      !d_k.alloc(static_cast<size_t>(S_total) * QDIM * sizeof(float), error) ||
      !d_v.alloc(static_cast<size_t>(S_total) * QDIM * sizeof(float), error) ||
      !d_sdpa_out.alloc(static_cast<size_t>(S_total) * QDIM * sizeof(float), error) ||
      !d_fc1.alloc(static_cast<size_t>(S_total) * MLP_OUT * sizeof(float), error) ||
      !d_act.alloc(static_cast<size_t>(S_total) * MLP_MID * sizeof(float), error) ||
      !d_proj.alloc(static_cast<size_t>(S_total) * H * sizeof(float), error) ||
      !d_mod.alloc(18u * H * sizeof(float), error) ||
      !d_coords.upload(rope_coords.data(), rope_coords.size() * sizeof(float), error) ||
      !d_inv_freq.upload(inv_freq.data(), inv_freq.size() * sizeof(float), error)) {
    return false;
  }

  auto run_attn_dev = [&](const std::string& pfx, uint32_t S, bool use_rope) -> bool {
    const float *d_qn = nullptr, *d_kn = nullptr;
    if (!get_cached_vec_dev(pfx + "attn.q_norm.weight", HD, d_qn) ||
        !get_cached_vec_dev(pfx + "attn.k_norm.weight", HD, d_kn) ||
        !linear_dev(pfx + "attn.qkv_proj.weight", d_norm.as<float>(), d_qkv.as<float>(), S, QDIM * 3u, H)) {
      return false;
    }
    const float sc = 1.0f / std::sqrt(static_cast<float>(HD));
    if (kernels::launch_h3_qkv_split_rope_3d_f32(
            d_qkv.as<float>(), d_qn, d_kn,
            use_rope ? d_coords.as<float>() : nullptr,
            use_rope ? d_inv_freq.as<float>() : nullptr,
            d_q.as<float>(), d_k.as<float>(), d_v.as<float>(),
            S, HEADS, HD, 1e-5f) != 0 ||
        kernels::launch_sdpa_noncausal_f32(
            d_q.as<float>(), d_k.as<float>(), d_v.as<float>(),
            d_sdpa_out.as<float>(), S, HEADS, HD, sc) != 0) {
      error = "h3_dit_attn_gpu_failed:" + pfx;
      return false;
    }
    return linear_dev(pfx + "attn.out_proj.weight", d_sdpa_out.as<float>(), d_proj.as<float>(), S, H, QDIM);
  };

  auto run_mlp_dev = [&](const std::string& pfx, uint32_t S) -> bool {
    if (!linear_dev(pfx + "mlp.fc1.weight", d_norm.as<float>(), d_fc1.as<float>(), S, MLP_OUT, H)) return false;
    if (kernels::launch_h3_swiglu_split_f32(d_fc1.as<float>(), d_act.as<float>(), S, MLP_MID) != 0) {
      error = "h3_dit_swiglu_gpu_failed:" + pfx;
      return false;
    }
    return linear_dev(pfx + "mlp.fc2.weight", d_act.as<float>(), d_proj.as<float>(), S, H, MLP_MID);
  };

  // 4. Token refiner (2 blocks) over text tokens (fully GPU-resident).
  if (!d_x.upload(cond_h.data(), cond_h.size() * sizeof(float), error)) return false;
  for (uint32_t ri = 0; ri < 2u; ++ri) {
    const std::string pfx = "token_refiner.blocks." + std::to_string(ri) + ".";
    const float *d_n1 = nullptr, *d_n2 = nullptr;
    if (!get_cached_vec_dev(pfx + "norm1.weight", H, d_n1) ||
        !get_cached_vec_dev(pfx + "norm2.weight", H, d_n2)) return false;
    if (kernels::launch_h3_rmsnorm_modulate_f32(d_x.as<float>(), d_n1, nullptr, d_norm.as<float>(),
                                                text_tokens, H, 0u, 0u, false, 0u, 0u, 1e-5f) != 0 ||
        !run_attn_dev(pfx, text_tokens, false) ||
        kernels::launch_h3_gate_add_f32(d_x.as<float>(), d_proj.as<float>(), nullptr,
                                        text_tokens, H, 0u, 0u, false, 0u) != 0 ||
        kernels::launch_h3_rmsnorm_modulate_f32(d_x.as<float>(), d_n2, nullptr, d_norm.as<float>(),
                                                text_tokens, H, 0u, 0u, false, 0u, 0u, 1e-5f) != 0 ||
        !run_mlp_dev(pfx, text_tokens) ||
        kernels::launch_h3_gate_add_f32(d_x.as<float>(), d_proj.as<float>(), nullptr,
                                        text_tokens, H, 0u, 0u, false, 0u) != 0) {
      if (error.empty()) error = "h3_dit_refiner_failed";
      return false;
    }
  }
  {
    const float* d_tfn = nullptr;
    if (!get_cached_vec_dev("token_refiner.final_norm.weight", H, d_tfn) ||
        kernels::launch_h3_rmsnorm_modulate_f32(d_x.as<float>(), d_tfn, nullptr, d_norm.as<float>(),
                                                text_tokens, H, 0u, 0u, false, 0u, 0u, 1e-5f) != 0 ||
        cudaMemcpy(cond_h.data(), d_norm.ptr, cond_h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
      if (error.empty()) error = "h3_dit_refiner_final_failed";
      return false;
    }
  }

  // 5. Concatenate joint sequence [video | (optional audio) | text] and upload ONCE to GPU.
  std::vector<float> x(static_cast<size_t>(S_total) * H);
  std::memcpy(x.data(), vid_h.data(), vid_h.size() * sizeof(float));
  size_t off = vid_h.size();
  if (use_aud) {
    std::memcpy(x.data() + off, aud_h.data(), aud_h.size() * sizeof(float));
    off += aud_h.size();
  }
  std::memcpy(x.data() + off, cond_h.data(), cond_h.size() * sizeof(float));
  if (!d_x.upload(x.data(), x.size() * sizeof(float), error)) return false;

  // 6. Main DiT blocks — ZERO D2H/H2D inside all 50 blocks!
  const uint32_t n_run = (max_blocks_override > 0 && max_blocks_override < num_blocks_)
                             ? max_blocks_override
                             : num_blocks_;
  std::vector<float> mod;
  for (uint32_t bi = 0; bi < n_run; ++bi) {
    const std::string pfx = "blocks." + std::to_string(bi) + ".";
    const float *d_n1 = nullptr, *d_n2 = nullptr;
    if (!get_cached_vec_dev(pfx + "norm1.weight", H, d_n1) ||
        !get_cached_vec_dev(pfx + "norm2.weight", H, d_n2) ||
        !linear_gpu(pfx + "adaln_proj.linear.weight", pfx + "adaln_proj.linear.bias", t_emb, 1u, 18u * H, 8u, mod) ||
        !d_mod.upload(mod.data(), mod.size() * sizeof(float), error)) {
      return false;
    }
    if (kernels::launch_h3_rmsnorm_modulate_f32(d_x.as<float>(), d_n1, d_mod.as<float>(), d_norm.as<float>(),
                                                S_total, H, aud_start, txt_start, use_aud, 0u, 1u, 1e-5f) != 0 ||
        !run_attn_dev(pfx, S_total, true) ||
        kernels::launch_h3_gate_add_f32(d_x.as<float>(), d_proj.as<float>(), d_mod.as<float>(),
                                        S_total, H, aud_start, txt_start, use_aud, 2u) != 0 ||
        kernels::launch_h3_rmsnorm_modulate_f32(d_x.as<float>(), d_n2, d_mod.as<float>(), d_norm.as<float>(),
                                                S_total, H, aud_start, txt_start, use_aud, 3u, 4u, 1e-5f) != 0 ||
        !run_mlp_dev(pfx, S_total) ||
        kernels::launch_h3_gate_add_f32(d_x.as<float>(), d_proj.as<float>(), d_mod.as<float>(),
                                        S_total, H, aud_start, txt_start, use_aud, 5u) != 0) {
      if (error.empty()) error = "h3_dit_block_failed:" + std::to_string(bi);
      return false;
    }
  }
  // Single D2H copy of the output states at the end of all 50 blocks.
  if (cudaMemcpy(x.data(), d_x.ptr, static_cast<size_t>(aud_start + (use_aud ? audio_tokens : 0u)) * H * sizeof(float),
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    error = "h3_dit_final_x_d2h_failed";
    return false;
  }

  // 7. Final layer AdaLN + norm + video_out (and optional audio_out).
  std::vector<float> fn, fmod;
  if (!read_vec_f32("final_layer.norm.weight", H, fn) ||
      !linear_gpu("final_layer.adaln_proj.linear.weight", "final_layer.adaln_proj.linear.bias", t_emb, 1u, 2u * H, 8u, fmod)) {
    return false;
  }
  const float* fsh = fmod.data();
  const float* fsc = fmod.data() + H;
  std::vector<float> vid_final(static_cast<size_t>(video_tokens) * H);
  rmsnorm_cpu(x.data(), fn.data(), vid_final.data(), video_tokens, H);
  for (uint32_t t = 0; t < video_tokens; ++t) {
    float* r = vid_final.data() + static_cast<size_t>(t) * H;
    for (uint32_t c = 0; c < H; ++c) r[c] = r[c] * (1.0f + fsc[c]) + fsh[c];
  }
  if (!linear_gpu("final_layer.video_out.weight", "final_layer.video_out.bias",
                  vid_final.data(), video_tokens, video_out_dim_, H, out_video_vel)) {
    return false;
  }
  // Exact MiniMax-H3 velocity sign convention (model.py:848 returns [-video_out, -audio_out]).
  for (float& v : out_video_vel) v = -v;
  if (use_aud && out_audio_vel) {
    std::vector<float> aud_final(static_cast<size_t>(audio_tokens) * H);
    rmsnorm_cpu(x.data() + static_cast<size_t>(video_tokens) * H, fn.data(), aud_final.data(), audio_tokens, H);
    for (uint32_t t = 0; t < audio_tokens; ++t) {
      float* r = aud_final.data() + static_cast<size_t>(t) * H;
      for (uint32_t c = 0; c < H; ++c) r[c] = r[c] * (1.0f + fsc[c]) + fsh[c];
    }
    if (!linear_gpu("final_layer.audio_out.weight", "final_layer.audio_out.bias",
                    aud_final.data(), audio_tokens, AUD_PATCH, H, *out_audio_vel)) {
      return false;
    }
    for (float& v : *out_audio_vel) v = -v;
  }
  return true;
#endif
}

} // namespace felsic::video
