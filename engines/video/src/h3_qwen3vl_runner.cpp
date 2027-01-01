// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/video/h3_qwen3vl_runner.hpp"

#include "felsic_kernels/h3_ops.hpp"
#include "felsic_kernels/klein9b_ops.hpp"
#include "felsic_kernels/omni_kquant.hpp"

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace felsic::video {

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

inline size_t row_bytes_for_type(uint32_t ggml_type, uint32_t cols) noexcept {
  if (cols == 0u) return 0u;
  if (ggml_type == 0u) return static_cast<size_t>(cols) * 4u;
  if ((cols % kernels::kQkK) != 0u) return 0u;
  const size_t nb = cols / kernels::kQkK;
  switch (ggml_type) {
    case 10: return nb * sizeof(kernels::BlockQ2K);
    case 11: return nb * sizeof(kernels::BlockQ3K);
    case 12: return nb * sizeof(kernels::BlockQ4K);
    case 16: return nb * sizeof(kernels::BlockIQ2XXS);
    default: return 0u;
  }
}

void dequant_q2k_row(const kernels::BlockQ2K* row, uint32_t cols, float* out) noexcept {
  const uint32_t nb = cols / kernels::kQkK;
  for (uint32_t b = 0; b < nb; ++b) {
    const kernels::BlockQ2K& blk = row[b];
    const float d = f16_to_f32(blk.d);
    const float dmin = f16_to_f32(blk.dmin);
    float* y = out + static_cast<size_t>(b) * kernels::kQkK;
    for (uint32_t h = 0; h < 2u; ++h) {
      for (uint32_t sh = 0; sh < 4u; ++sh) {
        for (uint32_t l = 0; l < 32u; ++l) {
          const uint32_t sub = l >> 4;
          const uint8_t sc_byte = blk.scales[h * 8u + sh * 2u + sub];
          const float dl = d * static_cast<float>(sc_byte & 0x0Fu);
          const float ml = dmin * static_cast<float>(sc_byte >> 4);
          const uint8_t qv = (blk.qs[h * 32u + l] >> (sh * 2u)) & 0x03u;
          y[h * 128u + sh * 32u + l] = dl * static_cast<float>(qv) - ml;
        }
      }
    }
  }
}

void rmsnorm_f32_cpu(const float* x, const float* w, float* y, size_t rows, uint32_t dim, float eps) noexcept {
  for (size_t r = 0; r < rows; ++r) {
    const float* xr = x + r * dim;
    float* yr = y + r * dim;
    double ss = 0.0;
    for (uint32_t i = 0; i < dim; ++i) ss += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
    for (uint32_t i = 0; i < dim; ++i) yr[i] = xr[i] * inv * w[i];
  }
}

void apply_rope_neox_f32(float* vec, uint32_t seq_len, uint32_t heads, uint32_t head_dim, float freq_base) noexcept {
  const uint32_t half = head_dim / 2u;
  for (uint32_t t = 0; t < seq_len; ++t) {
    for (uint32_t h = 0; h < heads; ++h) {
      float* p = vec + (static_cast<size_t>(t) * heads + h) * head_dim;
      for (uint32_t i = 0; i < half; ++i) {
        const float freq = 1.0f / std::pow(freq_base, static_cast<float>(2u * i) / static_cast<float>(head_dim));
        const float angle = static_cast<float>(t) * freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x0 = p[i];
        const float x1 = p[i + half];
        p[i] = x0 * c - x1 * s;
        p[i + half] = x0 * s + x1 * c;
      }
    }
  }
}

bool checked_tensor_elems(const std::vector<uint64_t>& dims, uint64_t expected) noexcept {
  uint64_t prod = 1;
  for (uint64_t d : dims) {
    if (d == 0 || prod > std::numeric_limits<uint64_t>::max() / d) return false;
    prod *= d;
  }
  return prod == expected;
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
    if (bytes == 0) { err = "qwen3vl_zero_alloc"; return false; }
    if (ptr && bytes <= cap) return true;
    if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
    const cudaError_t st = cudaMalloc(&ptr, bytes);
    if (st != cudaSuccess) { err = std::string("qwen3vl_malloc:") + cudaGetErrorString(st); return false; }
    cap = bytes;
    return true;
  }
  bool upload(const void* src, size_t bytes, std::string& err) {
    if (!alloc(bytes, err)) return false;
    const cudaError_t st = cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice);
    if (st != cudaSuccess) { err = std::string("qwen3vl_h2d:") + cudaGetErrorString(st); return false; }
    return true;
  }
  template <typename T>
  T* as() noexcept { return static_cast<T*>(ptr); }
};

bool run_quant_gemm(const void* d_w, uint32_t ggml_type, const float* d_x, float* d_y,
                    uint32_t m, uint32_t n, uint32_t k, std::string& err) {
  int rc = -1;
  switch (ggml_type) {
    case 10: rc = kernels::launch_h3_q2k_gemm_f32(static_cast<const kernels::BlockQ2K*>(d_w), d_x, d_y, m, n, k); break;
    case 11: rc = kernels::launch_h3_q3k_gemm_f32(static_cast<const kernels::BlockQ3K*>(d_w), d_x, d_y, m, n, k); break;
    case 12: rc = kernels::launch_h3_q4k_gemm_f32(static_cast<const kernels::BlockQ4K*>(d_w), d_x, d_y, m, n, k); break;
    case 16: rc = kernels::launch_h3_iq2xxs_gemm_f32(static_cast<const kernels::BlockIQ2XXS*>(d_w), d_x, d_y, m, n, k); break;
    default: err = "qwen3vl_unsupported_ggml_type:" + std::to_string(ggml_type); return false;
  }
  if (rc != 0) {
    err = "qwen3vl_gemm_failed_type_" + std::to_string(ggml_type);
    return false;
  }
  return true;
}
#endif

} // namespace

bool H3Qwen3VlRunner::encode_conditioning_f32(const std::vector<int32_t>& token_ids,
                                              std::vector<float>& out_hidden,
                                              std::string& error,
                                              int gpu_index) const {
#ifndef FELSIC_KERNELS_CUDA
  (void)token_ids; (void)out_hidden; (void)gpu_index;
  error = "qwen3vl_cuda_disabled";
  return false;
#else
  if (!loader_.is_loaded() || token_ids.empty() || token_ids.size() > 65535u) {
    error = "qwen3vl_invalid_input";
    return false;
  }
  const auto& cfg = loader_.config();
  const uint32_t T = static_cast<uint32_t>(token_ids.size());
  const uint32_t H = cfg.embedding_length;
  const uint32_t F = cfg.feed_forward_length;
  const uint32_t HQ = cfg.head_count;
  const uint32_t HKV = cfg.head_count_kv;
  const uint32_t HD = cfg.key_length ? cfg.key_length : 128u;
  if (H == 0 || F == 0 || HQ == 0 || HKV == 0 || (HQ % HKV) != 0 || cfg.block_count == 0 ||
      HD == 0 || (HD % 2u) != 0 || (H % kernels::kQkK) != 0 || (F % kernels::kQkK) != 0 ||
      cfg.rms_eps <= 0.0f || cfg.rope_freq_base <= 0.0f) {
    error = "qwen3vl_bad_config";
    return false;
  }
  if (static_cast<uint64_t>(HQ) * HD > std::numeric_limits<uint32_t>::max() ||
      static_cast<uint64_t>(HKV) * HD > std::numeric_limits<uint32_t>::max()) {
    error = "qwen3vl_dim_overflow";
    return false;
  }
  const uint32_t QDIM = HQ * HD;
  const uint32_t KVDIM = HKV * HD;
  if ((QDIM % kernels::kQkK) != 0) {
    error = "qwen3vl_qdim_alignment";
    return false;
  }
  const cudaError_t dev_st = cudaSetDevice(gpu_index >= 0 ? gpu_index : 0);
  if (dev_st != cudaSuccess) {
    error = std::string("qwen3vl_set_device_failed:") + cudaGetErrorString(dev_st);
    return false;
  }

  std::ifstream gf(loader_.path(), std::ios::binary);
  if (!gf.is_open()) {
    error = "qwen3vl_cannot_open_gguf";
    return false;
  }
  constexpr uint64_t kMaxOff = static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());

  auto read_tensor = [&](const std::string& name, uint32_t rows, uint32_t cols,
                         std::vector<uint8_t>& buf, uint32_t& out_type) -> bool {
    const auto it = loader_.tensors().find(name);
    if (it == loader_.tensors().end()) {
      error = "qwen3vl_missing_tensor:" + name;
      return false;
    }
    if (!checked_tensor_elems(it->second.dims, static_cast<uint64_t>(rows) * cols)) {
      error = "qwen3vl_tensor_shape_mismatch:" + name;
      return false;
    }
    const size_t rb = row_bytes_for_type(it->second.ggml_type, cols);
    if (rb == 0) {
      error = "qwen3vl_bad_tensor_type:" + name;
      return false;
    }
    const size_t bytes = static_cast<size_t>(rows) * rb;
    if (it->second.abs_offset > kMaxOff || bytes > kMaxOff - it->second.abs_offset) {
      error = "qwen3vl_tensor_offset_overflow:" + name;
      return false;
    }
    buf.resize(bytes);
    gf.seekg(static_cast<std::streamoff>(it->second.abs_offset), std::ios::beg);
    gf.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes));
    if (!gf.good()) {
      error = "qwen3vl_short_read:" + name;
      return false;
    }
    out_type = it->second.ggml_type;
    return true;
  };

  // 1. Token embeddings (Q2_K rows).
  const auto emb_it = loader_.tensors().find("token_embd.weight");
  if (emb_it == loader_.tensors().end() || emb_it->second.ggml_type != 10u ||
      !checked_tensor_elems(emb_it->second.dims, static_cast<uint64_t>(loader_.vocab().size()) * H)) {
    error = "qwen3vl_embd_invalid";
    return false;
  }
  const size_t emb_row_bytes = row_bytes_for_type(10u, H);
  if (emb_row_bytes == 0) {
    error = "qwen3vl_embd_row_bytes_zero";
    return false;
  }
  std::vector<float> x(static_cast<size_t>(T) * H);
  std::vector<uint8_t> emb_raw(emb_row_bytes);
  for (uint32_t t = 0; t < T; ++t) {
    const int32_t id = token_ids[t];
    if (id < 0 || static_cast<size_t>(id) >= loader_.vocab().size()) {
      error = "qwen3vl_token_oob";
      return false;
    }
    const uint64_t off = emb_it->second.abs_offset + static_cast<uint64_t>(id) * emb_row_bytes;
    if (off > kMaxOff || emb_row_bytes > kMaxOff - off) {
      error = "qwen3vl_embd_offset_overflow";
      return false;
    }
    gf.seekg(static_cast<std::streamoff>(off), std::ios::beg);
    gf.read(reinterpret_cast<char*>(emb_raw.data()), static_cast<std::streamsize>(emb_row_bytes));
    if (!gf.good()) {
      error = "qwen3vl_embd_read_failed";
      return false;
    }
    dequant_q2k_row(reinterpret_cast<const kernels::BlockQ2K*>(emb_raw.data()), H, x.data() + static_cast<size_t>(t) * H);
  }

  const uint32_t group = HQ / HKV;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

  std::vector<float> norm(static_cast<size_t>(T) * H);
  std::vector<float> q(static_cast<size_t>(T) * QDIM);
  std::vector<float> k(static_cast<size_t>(T) * KVDIM);
  std::vector<float> v(static_cast<size_t>(T) * KVDIM);
  std::vector<float> attn(static_cast<size_t>(T) * QDIM);
  std::vector<float> proj(static_cast<size_t>(T) * H);
  std::vector<float> gate(static_cast<size_t>(T) * F);
  std::vector<float> up(static_cast<size_t>(T) * F);
  std::vector<float> act(static_cast<size_t>(T) * F);
  std::vector<uint8_t> raw_w;

  DevBuf d_norm, d_w, d_q, d_k, d_v, d_attn, d_proj, d_gate, d_up, d_act;
  if (!d_norm.alloc(norm.size() * sizeof(float), error) ||
      !d_q.alloc(q.size() * sizeof(float), error) ||
      !d_k.alloc(k.size() * sizeof(float), error) ||
      !d_v.alloc(v.size() * sizeof(float), error) ||
      !d_attn.alloc(attn.size() * sizeof(float), error) ||
      !d_proj.alloc(proj.size() * sizeof(float), error) ||
      !d_gate.alloc(gate.size() * sizeof(float), error) ||
      !d_up.alloc(up.size() * sizeof(float), error) ||
      !d_act.alloc(act.size() * sizeof(float), error)) {
    return false;
  }

  auto gemm_layer = [&](const std::string& name, uint32_t out_n, uint32_t in_k,
                        const float* d_in, float* d_out, std::vector<float>& h_out) -> bool {
    uint32_t wt = 0;
    if (!read_tensor(name, out_n, in_k, raw_w, wt) ||
        !d_w.upload(raw_w.data(), raw_w.size(), error) ||
        !run_quant_gemm(d_w.ptr, wt, d_in, d_out, T, out_n, in_k, error)) {
      return false;
    }
    if (!h_out.empty()) {
      if (h_out.size() != static_cast<size_t>(T) * out_n) {
        error = "qwen3vl_h_out_size_mismatch:" + name;
        return false;
      }
      if (cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        error = "qwen3vl_d2h:" + name;
        return false;
      }
    }
    return true;
  };

  auto read_f32_vec = [&](const std::string& name, uint32_t len, std::vector<float>& out) -> bool {
    uint32_t wt = 0;
    if (!read_tensor(name, 1u, len, raw_w, wt)) return false;
    if (wt != 0u) {
      error = "qwen3vl_norm_not_f32:" + name;
      return false;
    }
    out.resize(len);
    std::memcpy(out.data(), raw_w.data(), static_cast<size_t>(len) * sizeof(float));
    return true;
  };

  std::vector<float> an, fn, qn, kn;
  std::vector<float> empty_h;
  std::vector<float> scores(T);

  // 2. Run all 50 layers (L0-49) streaming weights layer by layer (pooled DevBuf).
  for (uint32_t li = 0; li < cfg.block_count; ++li) {
    const std::string p = "blk." + std::to_string(li) + ".";
    if (!read_f32_vec(p + "attn_norm.weight", H, an) ||
        !read_f32_vec(p + "attn_q_norm.weight", HD, qn) ||
        !read_f32_vec(p + "attn_k_norm.weight", HD, kn) ||
        !read_f32_vec(p + "ffn_norm.weight", H, fn)) {
      return false;
    }

    rmsnorm_f32_cpu(x.data(), an.data(), norm.data(), T, H, cfg.rms_eps);
    if (cudaMemcpy(d_norm.ptr, norm.data(), norm.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
      error = "qwen3vl_h2d_norm";
      return false;
    }

    if (!gemm_layer(p + "attn_q.weight", QDIM, H, d_norm.as<float>(), d_q.as<float>(), q) ||
        !gemm_layer(p + "attn_k.weight", KVDIM, H, d_norm.as<float>(), d_k.as<float>(), k) ||
        !gemm_layer(p + "attn_v.weight", KVDIM, H, d_norm.as<float>(), d_v.as<float>(), v)) {
      return false;
    }

    rmsnorm_f32_cpu(q.data(), qn.data(), q.data(), static_cast<size_t>(T) * HQ, HD, cfg.rms_eps);
    rmsnorm_f32_cpu(k.data(), kn.data(), k.data(), static_cast<size_t>(T) * HKV, HD, cfg.rms_eps);
    apply_rope_neox_f32(q.data(), T, HQ, HD, cfg.rope_freq_base);
    apply_rope_neox_f32(k.data(), T, HKV, HD, cfg.rope_freq_base);

    // Causal GQA attention.
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t h = 0; h < HQ; ++h) {
        const uint32_t kvh = h / group;
        const float* qvec = q.data() + (static_cast<size_t>(t) * HQ + h) * HD;
        float max_s = -1e30f;
        for (uint32_t s = 0; s <= t; ++s) {
          const float* kvec = k.data() + (static_cast<size_t>(s) * HKV + kvh) * HD;
          float dot = 0.0f;
          for (uint32_t d = 0; d < HD; ++d) dot += qvec[d] * kvec[d];
          scores[s] = dot * attn_scale;
          if (scores[s] > max_s) max_s = scores[s];
        }
        float sum_e = 0.0f;
        for (uint32_t s = 0; s <= t; ++s) {
          scores[s] = std::exp(scores[s] - max_s);
          sum_e += scores[s];
        }
        float* ovec = attn.data() + (static_cast<size_t>(t) * HQ + h) * HD;
        std::fill(ovec, ovec + HD, 0.0f);
        const float inv = (sum_e > 0.0f && std::isfinite(sum_e)) ? (1.0f / sum_e) : 0.0f;
        for (uint32_t s = 0; s <= t; ++s) {
          const float w_s = scores[s] * inv;
          const float* vvec = v.data() + (static_cast<size_t>(s) * HKV + kvh) * HD;
          for (uint32_t d = 0; d < HD; ++d) ovec[d] += w_s * vvec[d];
        }
      }
    }

    if (cudaMemcpy(d_attn.ptr, attn.data(), attn.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        !gemm_layer(p + "attn_output.weight", H, QDIM, d_attn.as<float>(), d_proj.as<float>(), proj)) {
      return false;
    }
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

    // SwiGLU FFN branch (fused on GPU).
    rmsnorm_f32_cpu(x.data(), fn.data(), norm.data(), T, H, cfg.rms_eps);
    if (cudaMemcpy(d_norm.ptr, norm.data(), norm.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        !gemm_layer(p + "ffn_gate.weight", F, H, d_norm.as<float>(), d_gate.as<float>(), empty_h) ||
        !gemm_layer(p + "ffn_up.weight", F, H, d_norm.as<float>(), d_up.as<float>(), empty_h)) {
      return false;
    }
    if (kernels::launch_swiglu_fused_f32(d_gate.as<float>(), d_up.as<float>(), d_act.as<float>(),
                                         static_cast<uint64_t>(T) * F) != 0 ||
        !gemm_layer(p + "ffn_down.weight", H, F, d_act.as<float>(), d_proj.as<float>(), proj)) {
      error = "qwen3vl_ffn_failed:" + std::to_string(li);
      return false;
    }
    for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
  }

  out_hidden = std::move(x);
  return true;
#endif
}

} // namespace felsic::video
