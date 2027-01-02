// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/qwen3_runner.hpp"

#include "felsic_kernels/h3_ops.hpp"
#include "felsic_kernels/omni_kquant.hpp"
#include "felsic_kernels/omni_ops.hpp"

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

namespace felsic::image {

namespace {

float f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      f = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(float));
  return out;
}

void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
  if (j < 4) {
    d = q[j] & 63u;
    m = q[j + 4] & 63u;
  } else {
    d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

void dequant_q4k_row(const kernels::BlockQ4K* row, uint32_t cols, float* out) noexcept {
  const uint32_t nb = cols / kernels::kQkK;
  for (uint32_t b = 0; b < nb; ++b) {
    const float d = f16_to_f32(row[b].d);
    const float dmin = f16_to_f32(row[b].dmin);
    const uint8_t* q = row[b].qs;
    int is = 0;
    float* y = out + static_cast<size_t>(b) * kernels::kQkK;
    for (int j = 0; j < 256; j += 64) {
      uint8_t sc = 0, mn = 0;
      get_scale_min_k4(is + 0, row[b].scales, sc, mn);
      const float d1 = d * sc, m1 = dmin * mn;
      get_scale_min_k4(is + 1, row[b].scales, sc, mn);
      const float d2 = d * sc, m2 = dmin * mn;
      for (int l = 0; l < 32; ++l) y[j + l] = d1 * (q[l] & 0x0Fu) - m1;
      for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * (q[l] >> 4) - m2;
      q += 32;
      is += 2;
    }
  }
}

void apply_rope_neox_f32(float* vec, uint32_t heads, uint32_t head_dim, uint32_t pos, float freq_base) noexcept {
  const uint32_t half = head_dim / 2u;
  for (uint32_t h = 0; h < heads; ++h) {
    float* ptr = vec + static_cast<size_t>(h) * head_dim;
    for (uint32_t i = 0; i < half; ++i) {
      const float freq = 1.0f / std::pow(freq_base, static_cast<float>(2u * i) / static_cast<float>(head_dim));
      const float angle = static_cast<float>(pos) * freq;
      const float c = std::cos(angle);
      const float s = std::sin(angle);
      const float x0 = ptr[i];
      const float x1 = ptr[i + half];
      ptr[i] = x0 * c - x1 * s;
      ptr[i + half] = x0 * s + x1 * c;
    }
  }
}

} // namespace

bool Qwen3Runner::read_tensor_bytes(const std::string& name,
                                    uint64_t expected_bytes,
                                    std::vector<uint8_t>& out,
                                    std::string& error) const {
  const auto it = loader_.tensors().find(name);
  if (it == loader_.tensors().end()) {
    error = "missing_tensor:" + name;
    return false;
  }
  std::ifstream f(loader_.path(), std::ios::binary);
  if (!f.is_open()) {
    error = "cannot_open_qwen3_gguf";
    return false;
  }
  out.resize(static_cast<size_t>(expected_bytes));
  f.seekg(static_cast<std::streamoff>(it->second.abs_offset), std::ios::beg);
  f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expected_bytes));
  if (static_cast<uint64_t>(f.gcount()) != expected_bytes) {
    error = "short_read:" + name;
    return false;
  }
  return true;
}

bool Qwen3Runner::lookup_token_embedding_f32(int32_t token_id,
                                             std::vector<float>& out_row,
                                             std::string& error) const {
  if (!loader_.is_loaded()) { error = "qwen3_not_loaded"; return false; }
  const uint32_t emb_dim = loader_.config().embedding_length;
  if (token_id < 0 || static_cast<size_t>(token_id) >= loader_.vocab().size()) {
    error = "token_id_out_of_range";
    return false;
  }
  const auto it = loader_.tensors().find("token_embd.weight");
  if (it == loader_.tensors().end() || it->second.ggml_type != 12u) {
    error = "token_embd_not_q4k";
    return false;
  }
  const uint64_t row_bytes = static_cast<uint64_t>(emb_dim / kernels::kQkK) * sizeof(kernels::BlockQ4K);
  std::vector<uint8_t> raw(static_cast<size_t>(row_bytes));
  std::ifstream f(loader_.path(), std::ios::binary);
  if (!f.is_open()) { error = "cannot_open_qwen3_gguf"; return false; }
  f.seekg(static_cast<std::streamoff>(it->second.abs_offset + static_cast<uint64_t>(token_id) * row_bytes), std::ios::beg);
  f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(row_bytes));
  if (static_cast<uint64_t>(f.gcount()) != row_bytes) { error = "short_read_token_embd"; return false; }

  out_row.resize(emb_dim);
  dequant_q4k_row(reinterpret_cast<const kernels::BlockQ4K*>(raw.data()), emb_dim, out_row.data());
  return true;
}

bool Qwen3Runner::run_linear(const std::string& name,
                             const float* x,
                             float* y,
                             uint32_t out_rows,
                             uint32_t in_cols,
                             std::string& error) const {
  const auto it = loader_.tensors().find(name);
  if (it == loader_.tensors().end()) { error = "missing_tensor:" + name; return false; }
  const uint32_t t = it->second.ggml_type;
  const uint64_t nb = static_cast<uint64_t>(out_rows) * (in_cols / kernels::kQkK);
  std::vector<uint8_t> raw;
  if (t == 12u) { // Q4_K
    if (!read_tensor_bytes(name, nb * sizeof(kernels::BlockQ4K), raw, error)) return false;
    kernels::q4k_gemv_ref_f32(reinterpret_cast<const kernels::BlockQ4K*>(raw.data()), x, y, out_rows, in_cols);
    return true;
  }
  if (t == 14u) { // Q6_K
    if (!read_tensor_bytes(name, nb * sizeof(kernels::BlockQ6K), raw, error)) return false;
    kernels::q6k_gemv_ref_f32(reinterpret_cast<const kernels::BlockQ6K*>(raw.data()), x, y, out_rows, in_cols);
    return true;
  }
  error = "unsupported_qwen3_linear_type:" + name;
  return false;
}

bool Qwen3Runner::encode_conditioning_f32(const std::vector<int32_t>& token_ids,
                                          std::vector<float>& out_cond_t_x_3h,
                                          std::string& error,
                                          uint32_t max_layers,
                                          int gpu_index) const {
  if (!loader_.is_loaded()) { error = "qwen3_not_loaded"; return false; }
  if (token_ids.empty()) { error = "empty_token_ids"; return false; }

  const auto& cfg = loader_.config();
  const uint32_t T = static_cast<uint32_t>(token_ids.size());
  const uint32_t H = cfg.embedding_length;
  const uint32_t FFN = cfg.feed_forward_length;
  const uint32_t nq = cfg.head_count;
  const uint32_t nkv = cfg.head_count_kv;
  const uint32_t hd = cfg.key_length;
  const uint32_t kv_dim = nkv * hd;
  const uint32_t layers = (max_layers > 0 && max_layers < cfg.block_count) ? max_layers : cfg.block_count;

  // Flux.2 Klein 9B concatenates 3 hidden states [9, 18, 27] (or last layer repeated for prefix tests)
  const uint32_t tap0 = (layers >= 10) ? 9u : (layers - 1u);
  const uint32_t tap1 = (layers >= 19) ? 18u : (layers - 1u);
  const uint32_t tap2 = (layers >= 28) ? 27u : (layers - 1u);

  std::vector<float> hidden(static_cast<size_t>(T) * H, 0.0f);
  for (uint32_t t = 0; t < T; ++t) {
    std::vector<float> row;
    if (!lookup_token_embedding_f32(token_ids[t], row, error)) return false;
    std::copy_n(row.data(), H, hidden.data() + static_cast<size_t>(t) * H);
  }

  out_cond_t_x_3h.assign(static_cast<size_t>(T) * 3u * H, 0.0f);
  std::vector<float> norm_all(static_cast<size_t>(T) * H);
  std::vector<float> k_all(static_cast<size_t>(T) * kv_dim), v_all(static_cast<size_t>(T) * kv_dim);
  std::vector<float> q_all(static_cast<size_t>(T) * nq * hd);
  std::vector<float> attn_all(static_cast<size_t>(T) * nq * hd), o_all(static_cast<size_t>(T) * H);
  std::vector<float> gate_all(static_cast<size_t>(T) * FFN), up_all(static_cast<size_t>(T) * FFN);
  std::vector<float> swiglu_all(static_cast<size_t>(T) * FFN), down_all(static_cast<size_t>(T) * H);
  std::vector<uint8_t> raw_norm;

  // Open GGUF once for the entire forward pass.
  std::ifstream gf(loader_.path(), std::ios::binary);
  if (!gf.is_open()) { error = "cannot_open_qwen3_gguf"; return false; }

  auto read_from_open = [&](const std::string& name, uint64_t expected_bytes, std::vector<uint8_t>& out) -> bool {
    const auto it = loader_.tensors().find(name);
    if (it == loader_.tensors().end()) { error = "missing_tensor:" + name; return false; }
    out.resize(static_cast<size_t>(expected_bytes));
    gf.clear();
    gf.seekg(static_cast<std::streamoff>(it->second.abs_offset), std::ios::beg);
    gf.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expected_bytes));
    if (static_cast<uint64_t>(gf.gcount()) != expected_bytes) { error = "short_read:" + name; return false; }
    return true;
  };

  auto load_f32 = [&](const std::string& name, uint32_t count, std::vector<float>& dst) -> bool {
    if (!read_from_open(name, static_cast<uint64_t>(count) * 4ULL, raw_norm)) return false;
    dst.resize(count);
    std::memcpy(dst.data(), raw_norm.data(), static_cast<size_t>(count) * 4u);
    return true;
  };

  struct RawWeight {
    uint32_t ggml_type = 0;
    uint32_t out_rows = 0;
    uint32_t in_cols = 0;
    std::vector<uint8_t> bytes;
#ifdef FELSIC_KERNELS_CUDA
    void* d_ptr = nullptr;
    size_t d_cap = 0;
#endif
  };

#ifdef FELSIC_KERNELS_CUDA
  const int dev = gpu_index >= 0 ? gpu_index : 0;
  const bool use_cuda = (cudaSetDevice(dev) == cudaSuccess);
  float* d_in = nullptr;
  float* d_out = nullptr;
  const uint32_t max_dim = std::max({H, FFN, nq * hd});
  bool cuda_ok = use_cuda &&
                 cudaMalloc(&d_in, static_cast<size_t>(T) * max_dim * sizeof(float)) == cudaSuccess &&
                 cudaMalloc(&d_out, static_cast<size_t>(T) * max_dim * sizeof(float)) == cudaSuccess;
  auto free_dev = [](RawWeight& rw) {
    if (rw.d_ptr) { cudaFree(rw.d_ptr); rw.d_ptr = nullptr; rw.d_cap = 0; }
  };
#else
  const bool cuda_ok = false;
  auto free_dev = [](RawWeight&) {};
#endif

  // Persistent pooled weight slots reused across all 36 layers (RAII guard prevents leaks on exceptions).
  RawWeight wq, wk, wv, wo, wgate, wup, wdown;
  auto free_all = [&]() {
    free_dev(wq); free_dev(wk); free_dev(wv); free_dev(wo);
    free_dev(wgate); free_dev(wup); free_dev(wdown);
#ifdef FELSIC_KERNELS_CUDA
    if (d_in) { cudaFree(d_in); d_in = nullptr; }
    if (d_out) { cudaFree(d_out); d_out = nullptr; }
#endif
  };
  struct PoolGuard {
    decltype(free_all)& fn;
    ~PoolGuard() { fn(); }
  } pool_guard{free_all};

  uint8_t* h_pin = nullptr;
  size_t h_pin_cap = 0;
  struct PinGuard {
    uint8_t*& p;
    ~PinGuard() {
#ifdef FELSIC_KERNELS_CUDA
      if (p) { cudaFreeHost(p); p = nullptr; }
#endif
    }
  } pin_guard{h_pin};

  auto load_w = [&](const std::string& name, uint32_t out_rows, uint32_t in_cols, RawWeight& rw) -> bool {
    const auto it = loader_.tensors().find(name);
    if (it == loader_.tensors().end()) { error = "missing_tensor:" + name; return false; }
    rw.ggml_type = it->second.ggml_type;
    rw.out_rows = out_rows;
    rw.in_cols = in_cols;
    const uint64_t nb = static_cast<uint64_t>(out_rows) * (in_cols / kernels::kQkK);
    uint64_t expected_bytes = 0;
    if (rw.ggml_type == 12u) expected_bytes = nb * sizeof(kernels::BlockQ4K);
    else if (rw.ggml_type == 14u) expected_bytes = nb * sizeof(kernels::BlockQ6K);
    else { error = "unsupported_qwen3_linear_type:" + name; return false; }
#ifdef FELSIC_KERNELS_CUDA
    if (cuda_ok) {
      const size_t need = static_cast<size_t>(expected_bytes);
      if (need > rw.d_cap) {
        if (rw.d_ptr) { cudaFree(rw.d_ptr); rw.d_ptr = nullptr; rw.d_cap = 0; }
        if (cudaMalloc(&rw.d_ptr, need) != cudaSuccess) {
          (void)cudaGetLastError();
          rw.d_ptr = nullptr;
        } else {
          rw.d_cap = need;
        }
      }
      if (rw.d_ptr) {
        if (need > h_pin_cap) {
          if (h_pin) { cudaFreeHost(h_pin); h_pin = nullptr; h_pin_cap = 0; }
          if (cudaHostAlloc(&h_pin, need, cudaHostAllocPortable) == cudaSuccess) {
            h_pin_cap = need;
          } else {
            (void)cudaGetLastError();
          }
        }
        if (h_pin && h_pin_cap >= need) {
          gf.clear();
          gf.seekg(static_cast<std::streamoff>(it->second.abs_offset), std::ios::beg);
          gf.read(reinterpret_cast<char*>(h_pin), static_cast<std::streamsize>(expected_bytes));
          if (static_cast<uint64_t>(gf.gcount()) != expected_bytes) { error = "short_read:" + name; return false; }
          if (cudaMemcpy(rw.d_ptr, h_pin, need, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            free_dev(rw);
          }
          return true;
        }
      }
    }
#endif
    if (!read_from_open(name, expected_bytes, rw.bytes)) return false;
#ifdef FELSIC_KERNELS_CUDA
    if (cuda_ok && rw.d_ptr) {
      if (cudaMemcpy(rw.d_ptr, rw.bytes.data(), static_cast<size_t>(expected_bytes), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        free_dev(rw);
      }
    }
#endif
    return true;
  };

  // Batched [T, in_cols] * W[out_rows, in_cols]^T -> [T, out_rows] (1 weight read across all T tokens).
  auto run_w_batch = [&](const RawWeight& rw, const float* x_all, float* y_all) -> bool {
#ifdef FELSIC_KERNELS_CUDA
    if (cuda_ok && rw.d_ptr) {
      const size_t x_bytes = static_cast<size_t>(T) * rw.in_cols * sizeof(float);
      const size_t y_bytes = static_cast<size_t>(T) * rw.out_rows * sizeof(float);
      if (cudaMemcpy(d_in, x_all, x_bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
        int rc = -1;
        if (rw.ggml_type == 12u) {
          rc = kernels::launch_h3_q4k_gemm_f32(
              reinterpret_cast<const kernels::BlockQ4K*>(rw.d_ptr), d_in, d_out, T, rw.out_rows, rw.in_cols);
        } else if (rw.ggml_type == 14u) {
          rc = 0;
          for (uint32_t t = 0; t < T && rc == 0; ++t) {
            rc = kernels::launch_q6k_gemv_f32(
                reinterpret_cast<const kernels::BlockQ6K*>(rw.d_ptr),
                d_in + static_cast<size_t>(t) * rw.in_cols,
                d_out + static_cast<size_t>(t) * rw.out_rows,
                rw.out_rows, rw.in_cols);
          }
        }
        if (rc == 0 && cudaMemcpy(y_all, d_out, y_bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
          return true;
        }
        (void)cudaGetLastError();
      } else {
        (void)cudaGetLastError();
      }
    }
#endif
    for (uint32_t t = 0; t < T; ++t) {
      const float* xt = x_all + static_cast<size_t>(t) * rw.in_cols;
      float* yt = y_all + static_cast<size_t>(t) * rw.out_rows;
      if (rw.ggml_type == 12u) {
        kernels::q4k_gemv_ref_f32(reinterpret_cast<const kernels::BlockQ4K*>(rw.bytes.data()), xt, yt, rw.out_rows, rw.in_cols);
      } else if (rw.ggml_type == 14u) {
        kernels::q6k_gemv_ref_f32(reinterpret_cast<const kernels::BlockQ6K*>(rw.bytes.data()), xt, yt, rw.out_rows, rw.in_cols);
      } else {
        error = "unsupported_qwen3_linear_type";
        return false;
      }
    }
    return true;
  };

  const uint32_t group = nq / nkv;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  std::vector<float> an, qn, kn, fn;

  for (uint32_t l = 0; l < layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    if (!load_f32(p + "attn_norm.weight", H, an) ||
        !load_f32(p + "attn_q_norm.weight", hd, qn) ||
        !load_f32(p + "attn_k_norm.weight", hd, kn) ||
        !load_f32(p + "ffn_norm.weight", H, fn) ||
        !load_w(p + "attn_q.weight", nq * hd, H, wq) ||
        !load_w(p + "attn_k.weight", kv_dim, H, wk) ||
        !load_w(p + "attn_v.weight", kv_dim, H, wv) ||
        !load_w(p + "attn_output.weight", H, nq * hd, wo) ||
        !load_w(p + "ffn_gate.weight", FFN, H, wgate) ||
        !load_w(p + "ffn_up.weight", FFN, H, wup) ||
        !load_w(p + "ffn_down.weight", H, FFN, wdown)) {
      free_all();
      return false;
    }

    // Batched RMSNorm + QKV projections + per-head QK RMSNorm + NeoX RoPE
    kernels::rmsnorm_ref_f32(hidden.data(), an.data(), norm_all.data(), T, H, cfg.rms_eps);
    if (!run_w_batch(wq, norm_all.data(), q_all.data()) ||
        !run_w_batch(wk, norm_all.data(), k_all.data()) ||
        !run_w_batch(wv, norm_all.data(), v_all.data())) {
      free_all();
      return false;
    }
    for (uint32_t t = 0; t < T; ++t) {
      float* qt = q_all.data() + static_cast<size_t>(t) * nq * hd;
      float* kt = k_all.data() + static_cast<size_t>(t) * kv_dim;
      kernels::rmsnorm_ref_f32(qt, qn.data(), qt, nq, hd, cfg.rms_eps);
      kernels::rmsnorm_ref_f32(kt, kn.data(), kt, nkv, hd, cfg.rms_eps);
      apply_rope_neox_f32(qt, nq, hd, t, cfg.rope_freq_base);
      apply_rope_neox_f32(kt, nkv, hd, t, cfg.rope_freq_base);
    }

    // Causal GQA attention across all T tokens
    for (uint32_t t = 0; t < T; ++t) {
      const float* qt = q_all.data() + static_cast<size_t>(t) * nq * hd;
      float* ot = attn_all.data() + static_cast<size_t>(t) * nq * hd;
      for (uint32_t h = 0; h < nq; ++h) {
        const uint32_t kvh = h / group;
        const float* qh = qt + static_cast<size_t>(h) * hd;
        float* oh = ot + static_cast<size_t>(h) * hd;
        float max_s = -1e30f;
        std::vector<float> scores(t + 1u);
        for (uint32_t s = 0; s <= t; ++s) {
          const float* kh = k_all.data() + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * hd;
          float dot = 0.0f;
          for (uint32_t d = 0; d < hd; ++d) dot += qh[d] * kh[d];
          scores[s] = dot * scale;
          if (scores[s] > max_s) max_s = scores[s];
        }
        float sum_e = 0.0f;
        for (uint32_t d = 0; d < hd; ++d) oh[d] = 0.0f;
        for (uint32_t s = 0; s <= t; ++s) {
          const float e = std::exp(scores[s] - max_s);
          sum_e += e;
          const float* vh = v_all.data() + static_cast<size_t>(s) * kv_dim + static_cast<size_t>(kvh) * hd;
          for (uint32_t d = 0; d < hd; ++d) oh[d] += e * vh[d];
        }
        const float inv = 1.0f / sum_e;
        for (uint32_t d = 0; d < hd; ++d) oh[d] *= inv;
      }
    }

    // Batched output proj + residual
    if (!run_w_batch(wo, attn_all.data(), o_all.data())) {
      free_all();
      return false;
    }
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += o_all[i];

    // Batched FFN RMSNorm + SwiGLU + down proj + residual
    kernels::rmsnorm_ref_f32(hidden.data(), fn.data(), norm_all.data(), T, H, cfg.rms_eps);
    if (!run_w_batch(wgate, norm_all.data(), gate_all.data()) ||
        !run_w_batch(wup, norm_all.data(), up_all.data())) {
      free_all();
      return false;
    }
    kernels::swiglu_ref_f32(gate_all.data(), up_all.data(), swiglu_all.data(), static_cast<uint64_t>(T) * FFN);
    if (!run_w_batch(wdown, swiglu_all.data(), down_all.data())) {
      free_all();
      return false;
    }
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += down_all[i];

    if (l == tap0) {
      for (uint32_t t = 0; t < T; ++t) {
        std::copy_n(hidden.data() + static_cast<size_t>(t) * H, H, out_cond_t_x_3h.data() + static_cast<size_t>(t) * 3u * H);
      }
    }
    if (l == tap1) {
      for (uint32_t t = 0; t < T; ++t) {
        std::copy_n(hidden.data() + static_cast<size_t>(t) * H, H, out_cond_t_x_3h.data() + static_cast<size_t>(t) * 3u * H + H);
      }
    }
    if (l == tap2) {
      for (uint32_t t = 0; t < T; ++t) {
        std::copy_n(hidden.data() + static_cast<size_t>(t) * H, H, out_cond_t_x_3h.data() + static_cast<size_t>(t) * 3u * H + 2u * H);
      }
    }
  }
  free_all();
  return true;
}

} // namespace felsic::image
