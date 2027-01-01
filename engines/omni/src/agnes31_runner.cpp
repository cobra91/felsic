// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/agnes31_runner.hpp"

#include "felsic_kernels/omni_ops.hpp"
#include "felsic_kernels/omni_quant_dispatch.hpp"
#include "felsic_kernels/omni_qwen4_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <list>
#include <mutex>
#include <unordered_map>

namespace felsic::omni {

namespace {

using Clock = std::chrono::steady_clock;

float fp16_to_fp32(uint16_t h) noexcept {
  const uint32_t sign = (h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
      mant &= 0x3FFu;
      bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

float bf16_to_fp32(uint16_t b) noexcept {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// Dequantizes one Q4_0 row of length `cols` (multiple of 32) on host CPU.
void dequant_q4_0_row(const uint8_t* row, uint32_t cols, float* out) noexcept {
  const uint32_t nb = cols / 32u;
  for (uint32_t b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 18u;
    uint16_t d_bits = 0;
    std::memcpy(&d_bits, blk, 2);
    const float d = fp16_to_fp32(d_bits);
    const uint8_t* qs = blk + 2;
    float* dst = out + static_cast<size_t>(b) * 32u;
    for (uint32_t j = 0; j < 16u; ++j) {
      const int v0 = static_cast<int>(qs[j] & 0x0Fu) - 8;
      const int v1 = static_cast<int>(qs[j] >> 4) - 8;
      dst[j] = static_cast<float>(v0) * d;
      dst[j + 16u] = static_cast<float>(v1) * d;
    }
  }
}

// Dequantizes one Q5_K row of length `cols` (multiple of 256) on host CPU.
void dequant_q5_k_row(const uint8_t* row, uint32_t cols, float* out) noexcept {
  const uint32_t nb = cols / 256u;
  for (uint32_t b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 176u;
    uint16_t d_bits = 0, dmin_bits = 0;
    std::memcpy(&d_bits, blk, 2);
    std::memcpy(&dmin_bits, blk + 2, 2);
    const float d = fp16_to_fp32(d_bits);
    const float dmin = fp16_to_fp32(dmin_bits);
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* qs = blk + 48;
    float* dst = out + static_cast<size_t>(b) * 256u;

    auto get_sc_min = [&](int j, uint8_t& sc, uint8_t& mn) {
      if (j < 4) {
        sc = scales[j] & 63u;
        mn = scales[j + 4] & 63u;
      } else {
        sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
      }
    };

    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    const uint8_t* ql = qs;
    for (int j = 0; j < 256; j += 64) {
      uint8_t sc = 0, mn = 0;
      get_sc_min(is, sc, mn);
      const float d1 = d * static_cast<float>(sc);
      const float m1 = dmin * static_cast<float>(mn);
      get_sc_min(is + 1, sc, mn);
      const float d2 = d * static_cast<float>(sc);
      const float m2 = dmin * static_cast<float>(mn);
      for (int l = 0; l < 32; ++l) {
        dst[j + l] = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u)) - m1;
      }
      for (int l = 0; l < 32; ++l) {
        dst[j + 32 + l] = d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16u : 0u)) - m2;
      }
      ql += 32;
      is += 2;
      u1 <<= 2;
      u2 <<= 2;
    }
  }
}

void dequant_row_generic(const TensorView& tv, uint64_t row_idx, float* out) noexcept {
  const uint32_t cols = static_cast<uint32_t>(tv.ne0());
  const uint64_t rb = felsic::kernels::quant_row_bytes(tv.ggml_type, cols);
  if (rb == 0) {
    std::memset(out, 0, static_cast<size_t>(cols) * sizeof(float));
    return;
  }
  const uint8_t* src = tv.data + row_idx * rb;
  if (tv.ggml_type == 0) {
    std::memcpy(out, src, static_cast<size_t>(cols) * sizeof(float));
  } else if (tv.ggml_type == 1) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
    for (uint32_t i = 0; i < cols; ++i) out[i] = fp16_to_fp32(p[i]);
  } else if (tv.ggml_type == 30) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
    for (uint32_t i = 0; i < cols; ++i) out[i] = bf16_to_fp32(p[i]);
  } else if (tv.ggml_type == 2) {
    dequant_q4_0_row(src, cols, out);
  } else if (tv.ggml_type == 13) {
    dequant_q5_k_row(src, cols, out);
  } else {
    std::memset(out, 0, static_cast<size_t>(cols) * sizeof(float));
  }
}

struct DevMatrix {
  const uint8_t* d_ptr = nullptr;
  uint32_t type = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
};

struct HostExperts {
  const uint8_t* base = nullptr;
  uint32_t type = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint64_t expert_bytes = 0;
};

struct DevLayer {
  bool linear = false;
  const float* hc_attn_norm = nullptr;
  DevMatrix hc_attn_down_inject;
  DevMatrix hc_attn_up;
  const float* hc_ffn_norm = nullptr;
  DevMatrix hc_ffn_down_inject;
  DevMatrix hc_ffn_up;

  // Linear attention (GDN)
  DevMatrix attn_qkv_gate;
  DevMatrix ssm_beta_alpha;
  DevMatrix ssm_out;
  const float* ssm_conv1d = nullptr;
  const float* ssm_a = nullptr;
  const float* ssm_dt = nullptr;
  const float* ssm_norm = nullptr;

  // Full attention (GQA 16:2)
  DevMatrix attn_q;
  DevMatrix attn_k;
  DevMatrix attn_v;
  DevMatrix attn_output;
  const float* attn_q_norm = nullptr;
  const float* attn_k_norm = nullptr;

  // MoE
  DevMatrix router;
  DevMatrix shexp_gate_inp;
  DevMatrix shexp_gate;
  DevMatrix shexp_up;
  DevMatrix shexp_down;
  HostExperts gate_exps;
  HostExperts up_exps;
  HostExperts down_exps;
};

struct ExpertKey {
  uint32_t layer = 0;
  uint32_t expert = 0;
  uint8_t kind = 0; // 0=gate, 1=up, 2=down
  bool operator==(const ExpertKey& o) const noexcept {
    return layer == o.layer && expert == o.expert && kind == o.kind;
  }
};

struct ExpertKeyHash {
  size_t operator()(const ExpertKey& k) const noexcept {
    return (static_cast<size_t>(k.layer) << 16) ^ (static_cast<size_t>(k.expert) << 2) ^ k.kind;
  }
};

struct ExpertCacheEntry {
  uint8_t* d_ptr = nullptr;
  uint64_t bytes = 0;
  std::list<ExpertKey>::iterator lru_it;
};

} // namespace

struct Agnes31Runner::Impl {
  int device_index = 0;
  uint32_t max_seq_len = 2048;
  uint64_t expert_cache_limit = 0;
  uint64_t expert_cache_used = 0;
  cudaStream_t stream = nullptr;
  std::mutex run_mu;

  Agnes31Model model;
  std::vector<uint8_t*> trunk_allocs;
  std::vector<DevLayer> layers;

  // Output head & final HC
  const float* output_hc_norm = nullptr;
  DevMatrix output_hc_down;
  DevMatrix output_hc_up;
  DevMatrix output_weight;

  // PLE (blk.1)
  DevMatrix ple_key;
  DevMatrix ple_value;
  const float* ple_norm_key = nullptr;
  const float* ple_norm_query = nullptr;
  const float* ple_norm_conv = nullptr;
  const float* ple_conv1d = nullptr;

  // Persistent recurrent / KV states (GPU)
  std::vector<float*> gdn_conv_states; // 48 entries (non-null for linear layers)
  std::vector<float*> gdn_states;      // 48 entries
  std::vector<float*> kv_k_caches;     // 48 entries (non-null for full-attn layers)
  std::vector<float*> kv_v_caches;     // 48 entries
  float* d_ple_b_hist = nullptr;       // [10, 8192]

  // Scratch buffers (GPU)
  float* d_H = nullptr;          // [8192]
  float* d_N = nullptr;          // [8192]
  float* d_down_out = nullptr;   // [260]
  float* d_low = nullptr;        // [256]
  float* d_inject = nullptr;     // [4]
  float* d_up_out = nullptr;     // [8192]
  float* d_x = nullptr;          // [2048]
  float* d_y = nullptr;          // [2048]
  float* d_qkv_gate = nullptr;   // [12288]
  float* d_qkv_scratch = nullptr;// [8192]
  float* d_beta_alpha = nullptr; // [64]
  float* d_attn_out = nullptr;   // [4096]
  float* d_q_gate = nullptr;     // [8192]
  float* d_kv = nullptr;         // [1024] (k[512], v[512])
  float* d_router_logits = nullptr; // [256]
  int32_t* d_topk_idx = nullptr;    // [8]
  float* d_topk_w = nullptr;        // [8]
  float* d_shexp_gate = nullptr;    // [1]
  float* d_ffn_gate = nullptr;      // [512]
  float* d_ffn_up = nullptr;        // [512]
  float* d_ffn_act = nullptr;       // [512]
  float* d_ffn_out = nullptr;       // [2048]
  float* d_moe_sum = nullptr;       // [2048]
  float* d_ple_in = nullptr;        // [2048]
  float* d_ple_k = nullptr;         // [8192]
  float* d_ple_v = nullptr;         // [2048]
  float* d_logits = nullptr;        // [248320]
  int32_t* d_argmax = nullptr;      // [1]

  // Reusable staging buffers (indexed by kind: 0=gate, 1=up, 2=down) when expert cache is smaller than 1 expert.
  uint8_t* d_exp_stage[3] = {nullptr, nullptr, nullptr};
  uint64_t exp_stage_bytes[3] = {0, 0, 0};

  // Bounded LRU cache for routed experts on GPU
  std::list<ExpertKey> lru_list;
  std::unordered_map<ExpertKey, ExpertCacheEntry, ExpertKeyHash> lru_map;
  uint64_t cache_hits = 0;
  uint64_t cache_misses = 0;

  // Host scratch
  std::vector<float> h_embd;
  std::vector<float> h_ple;
  std::vector<int32_t> h_topk_idx;
  std::vector<float> h_topk_w;
  std::vector<int32_t> tok_hist;

  bool upload_raw(const void* src, uint64_t bytes, uint8_t** out_ptr, std::string& error) {
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) {
      error = std::string("cudaMalloc_failed:") + cudaGetErrorString(err);
      return false;
    }
    err = cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
      cudaFree(p);
      error = std::string("cudaMemcpy_failed:") + cudaGetErrorString(err);
      return false;
    }
    trunk_allocs.push_back(static_cast<uint8_t*>(p));
    *out_ptr = static_cast<uint8_t*>(p);
    return true;
  }

  bool upload_matrix(const std::string& name, DevMatrix& out, uint64_t& total_bytes, std::string& error) {
    const TensorView* tv = model.find_tensor(name);
    if (!tv) {
      error = "missing_tensor:" + name;
      return false;
    }
    if (!felsic::kernels::quant_type_supported(tv->ggml_type)) {
      error = "unsupported_tensor_type:" + name + ":" + std::to_string(tv->ggml_type);
      return false;
    }
    uint8_t* ptr = nullptr;
    if (!upload_raw(tv->data, tv->n_bytes, &ptr, error)) return false;
    out.d_ptr = ptr;
    out.type = tv->ggml_type;
    out.cols = static_cast<uint32_t>(tv->ne0());
    out.rows = static_cast<uint32_t>(tv->ne1());
    total_bytes += tv->n_bytes;
    return true;
  }

  bool upload_f32_vec(const std::string& name, const float** out, uint64_t& total_bytes, std::string& error) {
    const TensorView* tv = model.find_tensor(name);
    if (!tv) {
      error = "missing_tensor:" + name;
      return false;
    }
    const uint64_t count = tv->element_count();
    const uint64_t expected_src_bytes = count * (tv->ggml_type == 30 ? 2ULL : 4ULL);
    if (tv->ggml_type != 0 && tv->ggml_type != 30) {
      error = "norm_not_f32_or_bf16:" + name;
      return false;
    }
    if (tv->n_bytes < expected_src_bytes) {
      error = "norm_size_mismatch:" + name;
      return false;
    }
    std::vector<float> tmp;
    const void* src = tv->data;
    uint64_t bytes = count * sizeof(float);
    if (tv->ggml_type == 30) { // BF16 -> F32 exact widen
      tmp.resize(static_cast<size_t>(count));
      const uint16_t* p = reinterpret_cast<const uint16_t*>(tv->data);
      for (uint64_t i = 0; i < count; ++i) tmp[static_cast<size_t>(i)] = bf16_to_fp32(p[i]);
      src = tmp.data();
    }
    uint8_t* ptr = nullptr;
    if (!upload_raw(src, bytes, &ptr, error)) return false;
    *out = reinterpret_cast<const float*>(ptr);
    total_bytes += bytes;
    return true;
  }

  bool bind_host_experts(const std::string& name, HostExperts& out, std::string& error) {
    const TensorView* tv = model.find_tensor(name);
    if (!tv) {
      error = "missing_tensor:" + name;
      return false;
    }
    if (!felsic::kernels::quant_type_supported(tv->ggml_type)) {
      error = "unsupported_expert_type:" + name + ":" + std::to_string(tv->ggml_type);
      return false;
    }
    const uint32_t cols = static_cast<uint32_t>(tv->ne0());
    const uint32_t rows = static_cast<uint32_t>(tv->ne1());
    const uint64_t rb = felsic::kernels::quant_row_bytes(tv->ggml_type, cols);
    out.base = tv->data;
    out.type = tv->ggml_type;
    out.cols = cols;
    out.rows = rows;
    out.expert_bytes = rb * static_cast<uint64_t>(rows);
    return true;
  }

  const uint8_t* fetch_expert(uint32_t layer, uint32_t expert, uint8_t kind, const HostExperts& he) {
    const uint8_t* h_src = he.base + static_cast<uint64_t>(expert) * he.expert_bytes;
    const uint8_t k = (kind < 3u) ? kind : 0u;
    if (expert_cache_limit < he.expert_bytes) {
      if (exp_stage_bytes[k] < he.expert_bytes) {
        if (d_exp_stage[k]) cudaFree(d_exp_stage[k]);
        d_exp_stage[k] = nullptr;
        if (cudaMalloc(&d_exp_stage[k], he.expert_bytes) != cudaSuccess) return nullptr;
        exp_stage_bytes[k] = he.expert_bytes;
      }
      ++cache_misses;
      if (cudaMemcpyAsync(d_exp_stage[k], h_src, he.expert_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return nullptr;
      }
      return d_exp_stage[k];
    }

    const ExpertKey key{layer, expert, kind};
    auto it = lru_map.find(key);
    if (it != lru_map.end()) {
      ++cache_hits;
      lru_list.splice(lru_list.begin(), lru_list, it->second.lru_it);
      return it->second.d_ptr;
    }
    ++cache_misses;

    uint8_t* d_slot = nullptr;
    while (expert_cache_used + he.expert_bytes > expert_cache_limit && !lru_list.empty()) {
      const ExpertKey evict_key = lru_list.back();
      lru_list.pop_back();
      auto eit = lru_map.find(evict_key);
      if (eit != lru_map.end()) {
        expert_cache_used -= eit->second.bytes;
        if (eit->second.bytes >= he.expert_bytes && d_slot == nullptr) {
          d_slot = eit->second.d_ptr;
          if (eit->second.bytes > he.expert_bytes) {
            cudaFree(d_slot);
            d_slot = nullptr;
          }
        } else {
          cudaFree(eit->second.d_ptr);
        }
        lru_map.erase(eit);
      }
    }
    if (!d_slot) {
      void* p = nullptr;
      if (cudaMalloc(&p, he.expert_bytes) != cudaSuccess) return nullptr;
      d_slot = static_cast<uint8_t*>(p);
    }
    if (cudaMemcpyAsync(d_slot, h_src, he.expert_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      cudaFree(d_slot);
      return nullptr;
    }
    lru_list.push_front(key);
    lru_map[key] = ExpertCacheEntry{d_slot, he.expert_bytes, lru_list.begin()};
    expert_cache_used += he.expert_bytes;
    return d_slot;
  }

  void compute_ple_embedding(uint32_t pos) {
    const TensorView* tbl = model.ple_table();
    if (!tbl) {
      std::fill(h_ple.begin(), h_ple.end(), 0.0f);
      return;
    }
    const auto& m = model.meta();
    const int32_t eos = m.ple_eos_token_id;
    int32_t c[3] = {eos, eos, eos};
    bool blocked = false;
    for (int k = 0; k < 3; ++k) {
      if (pos < static_cast<uint32_t>(k) || blocked) {
        c[k] = eos;
      } else {
        const int32_t tid = tok_hist[pos - static_cast<uint32_t>(k)];
        if (k > 0 && tid == eos) {
          blocked = true;
          c[k] = eos;
        } else {
          c[k] = tid;
        }
      }
    }

    for (uint32_t h = 0; h < 16u; ++h) {
      uint64_t hash = 0;
      if (h < 8u) {
        // 2-gram
        hash = (static_cast<uint64_t>(c[0]) * m.ple_multipliers[0]) ^
               (static_cast<uint64_t>(c[1]) * m.ple_multipliers[1]);
      } else {
        // 3-gram
        hash = (static_cast<uint64_t>(c[0]) * m.ple_multipliers[0]) ^
               (static_cast<uint64_t>(c[1]) * m.ple_multipliers[1]) ^
               (static_cast<uint64_t>(c[2]) * m.ple_multipliers[2]);
      }
      const int64_t prime = static_cast<int64_t>(m.ple_primes[h]);
      int64_t rem = (prime > 0) ? (static_cast<int64_t>(hash) % prime) : 0;
      if (rem < 0) rem += prime;
      const uint64_t row = m.ple_offsets[h] + static_cast<uint64_t>(rem);
      if (row >= tbl->ne1()) {
        std::memset(h_ple.data() + static_cast<size_t>(h) * 128u, 0, 128u * sizeof(float));
        continue;
      }
      dequant_row_generic(*tbl, row, h_ple.data() + static_cast<size_t>(h) * 128u);
    }
  }

  bool alloc_scratch(float** ptr, uint64_t floats, uint64_t& total, std::string& error) {
    void* p = nullptr;
    const uint64_t bytes = floats * sizeof(float);
    cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) {
      error = std::string("cudaMalloc_scratch_failed:") + cudaGetErrorString(err);
      return false;
    }
    cudaMemset(p, 0, bytes);
    *ptr = static_cast<float*>(p);
    total += bytes;
    return true;
  }

  int32_t forward_token(int32_t token_id, uint32_t pos, std::string& out_error) {
    using namespace felsic::kernels;
    if (token_id < 0) token_id = 0;
    const TensorView* embd_tv = model.find_tensor("token_embd.weight");
    const uint32_t meta_vocab = static_cast<uint32_t>(model.meta().tokens.size());
    const uint32_t max_vocab = (meta_vocab > 0)
        ? std::min(meta_vocab, static_cast<uint32_t>(embd_tv->ne1()))
        : static_cast<uint32_t>(embd_tv->ne1());
    if (max_vocab > 0 && static_cast<uint32_t>(token_id) >= max_vocab) token_id = 0;

    if (tok_hist.size() <= pos) tok_hist.resize(pos + 1, model.meta().ple_eos_token_id);
    tok_hist[pos] = token_id;

    // 1. Token embedding lookup on CPU (0 VRAM!) -> broadcast to 4 residual streams H[4, 2048].
    dequant_row_generic(*embd_tv, static_cast<uint64_t>(token_id), h_embd.data());
    for (uint32_t s = 0; s < 4u; ++s) {
      cudaMemcpyAsync(d_H + s * 2048u, h_embd.data(), 2048u * sizeof(float), cudaMemcpyHostToDevice, stream);
    }

    // 2. 48 trunk layers
    for (uint32_t l = 0; l < Agnes31Config::kTrunkLayers; ++l) {
      const DevLayer& ly = layers[l];

      // PLE N-gram injection at front of blk.1
      if (l == Agnes31Config::kPleLayerIndex && model.has_ple_table() && model.meta().has_ple_meta) {
        compute_ple_embedding(pos);
        cudaMemcpyAsync(d_ple_in, h_ple.data(), 2048u * sizeof(float), cudaMemcpyHostToDevice, stream);
        launch_quant_gemv_f32(ple_key.type, ple_key.d_ptr, d_ple_in, d_ple_k, ple_key.rows, ple_key.cols, stream);
        launch_quant_gemv_f32(ple_value.type, ple_value.d_ptr, d_ple_in, d_ple_v, ple_value.rows, ple_value.cols, stream);
        launch_ple_mix_f32(d_H, d_ple_k, d_ple_v, ple_norm_key, ple_norm_query, ple_norm_conv,
                           ple_conv1d, d_ple_b_hist, pos, Agnes31Config::kRmsEps, stream);
      }

      // --- Attention HC read ---
      launch_hc_norm_streams_f32(d_H, ly.hc_attn_norm, d_N, 4u, 2048u, Agnes31Config::kRmsEps, stream);
      launch_quant_gemv_f32(ly.hc_attn_down_inject.type, ly.hc_attn_down_inject.d_ptr,
                            d_N, d_down_out, 260u, 8192u, stream);
      launch_hc_low_and_inject_f32(d_down_out, d_low, d_inject, 256u, 4u, stream);
      launch_quant_gemv_f32(ly.hc_attn_up.type, ly.hc_attn_up.d_ptr,
                            d_low, d_up_out, 8192u, 256u, stream);
      launch_hc_mix_f32(d_up_out, d_N, d_x, 4u, 2048u, stream);

      // --- Attention / GDN block ---
      if (ly.linear) {
        launch_quant_gemv_f32(ly.attn_qkv_gate.type, ly.attn_qkv_gate.d_ptr,
                              d_x, d_qkv_gate, 12288u, 2048u, stream);
        launch_quant_gemv_f32(ly.ssm_beta_alpha.type, ly.ssm_beta_alpha.d_ptr,
                              d_x, d_beta_alpha, 64u, 2048u, stream);
        launch_gdn_qwen4_step_f32(d_qkv_gate, d_beta_alpha, ly.ssm_conv1d, ly.ssm_a, ly.ssm_dt,
                                  ly.ssm_norm, gdn_conv_states[l], gdn_states[l], d_qkv_scratch,
                                  d_attn_out, Agnes31Config::kRmsEps, stream);
        launch_quant_gemv_f32(ly.ssm_out.type, ly.ssm_out.d_ptr,
                              d_attn_out, d_y, 2048u, 4096u, stream);
      } else {
        launch_quant_gemv_f32(ly.attn_q.type, ly.attn_q.d_ptr,
                              d_x, d_q_gate, 8192u, 2048u, stream);
        launch_quant_gemv_f32(ly.attn_k.type, ly.attn_k.d_ptr,
                              d_x, d_kv, 512u, 2048u, stream);
        launch_quant_gemv_f32(ly.attn_v.type, ly.attn_v.d_ptr,
                              d_x, d_kv + 512u, 512u, 2048u, stream);
        launch_qwen4_attn_step_f32(d_q_gate, d_kv, d_kv + 512u, ly.attn_q_norm, ly.attn_k_norm,
                                   kv_k_caches[l], kv_v_caches[l], d_attn_out, pos, max_seq_len,
                                   Agnes31Config::kRopeFreqBase, Agnes31Config::kRmsEps, stream);
        launch_quant_gemv_f32(ly.attn_output.type, ly.attn_output.d_ptr,
                              d_attn_out, d_y, 2048u, 4096u, stream);
      }

      // Inject attention output into residual streams H
      launch_hc_inject_add_f32(d_H, d_inject, d_y, nullptr, nullptr, 4u, 2048u, stream);

      // --- FFN / MoE HC read ---
      launch_hc_norm_streams_f32(d_H, ly.hc_ffn_norm, d_N, 4u, 2048u, Agnes31Config::kRmsEps, stream);
      launch_quant_gemv_f32(ly.hc_ffn_down_inject.type, ly.hc_ffn_down_inject.d_ptr,
                            d_N, d_down_out, 260u, 8192u, stream);
      launch_hc_low_and_inject_f32(d_down_out, d_low, d_inject, 256u, 4u, stream);
      launch_quant_gemv_f32(ly.hc_ffn_up.type, ly.hc_ffn_up.d_ptr,
                            d_low, d_up_out, 8192u, 256u, stream);
      launch_hc_mix_f32(d_up_out, d_N, d_x, 4u, 2048u, stream);

      // Router + shared expert gate
      launch_quant_gemv_f32(ly.router.type, ly.router.d_ptr,
                            d_x, d_router_logits, 256u, 2048u, stream);
      launch_moe_topk_softmax_f32(d_router_logits, 1u, 256u, 8u, d_topk_idx, d_topk_w, stream);
      launch_quant_gemv_f32(ly.shexp_gate_inp.type, ly.shexp_gate_inp.d_ptr,
                            d_x, d_shexp_gate, 1u, 2048u, stream);
      launch_sigmoid_scalar_f32(d_shexp_gate, stream);

      // Shared expert forward
      launch_quant_gemv_f32(ly.shexp_gate.type, ly.shexp_gate.d_ptr,
                            d_x, d_ffn_gate, 512u, 2048u, stream);
      launch_quant_gemv_f32(ly.shexp_up.type, ly.shexp_up.d_ptr,
                            d_x, d_ffn_up, 512u, 2048u, stream);
      launch_swiglu_f32(d_ffn_gate, d_ffn_up, d_ffn_act, 512u, stream);
      launch_quant_gemv_f32(ly.shexp_down.type, ly.shexp_down.d_ptr,
                            d_ffn_act, d_y, 2048u, 512u, stream);

      // Routed experts (top-8)
      cudaMemcpyAsync(h_topk_idx.data(), d_topk_idx, 8u * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(h_topk_w.data(), d_topk_w, 8u * sizeof(float), cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);

      cudaMemsetAsync(d_moe_sum, 0, 2048u * sizeof(float), stream);
      for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t eid = static_cast<uint32_t>(std::max(0, std::min(255, h_topk_idx[k])));
        const float ew = h_topk_w[k];
        const uint8_t* dg = fetch_expert(l, eid, 0, ly.gate_exps);
        const uint8_t* du = fetch_expert(l, eid, 1, ly.up_exps);
        const uint8_t* dd = fetch_expert(l, eid, 2, ly.down_exps);
        if (!dg || !du || !dd) continue;
        launch_quant_gemv_f32(ly.gate_exps.type, dg, d_x, d_ffn_gate, 512u, 2048u, stream);
        launch_quant_gemv_f32(ly.up_exps.type, du, d_x, d_ffn_up, 512u, 2048u, stream);
        launch_swiglu_f32(d_ffn_gate, d_ffn_up, d_ffn_act, 512u, stream);
        launch_quant_gemv_f32(ly.down_exps.type, dd, d_ffn_act, d_ffn_out, 2048u, 512u, stream);
        launch_vec_add_scaled_f32(d_moe_sum, d_ffn_out, ew, nullptr, 2048u, stream);
      }

      // Inject routed + sigmoid(shexp_gate) * shared into residual streams H
      launch_hc_inject_add_f32(d_H, d_inject, d_moe_sum, d_y, d_shexp_gate, 4u, 2048u, stream);
    }

    // 3. Final output HC read (no inject) + LM head + GPU argmax
    launch_hc_norm_streams_f32(d_H, output_hc_norm, d_N, 4u, 2048u, Agnes31Config::kRmsEps, stream);
    launch_quant_gemv_f32(output_hc_down.type, output_hc_down.d_ptr,
                          d_N, d_down_out, 256u, 8192u, stream);
    launch_hc_low_and_inject_f32(d_down_out, d_low, nullptr, 256u, 4u, stream);
    launch_quant_gemv_f32(output_hc_up.type, output_hc_up.d_ptr,
                          d_low, d_up_out, 8192u, 256u, stream);
    launch_hc_mix_f32(d_up_out, d_N, d_x, 4u, 2048u, stream);

    launch_quant_gemv_f32(output_weight.type, output_weight.d_ptr,
                          d_x, d_logits, output_weight.rows, output_weight.cols, stream);
    launch_argmax_f32(d_logits, output_weight.rows, d_argmax, stream);

    int32_t next_tok = static_cast<int32_t>(model.meta().eos_token_id);
    cudaError_t ce = cudaMemcpyAsync(&next_tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      out_error = std::string("cuda_forward_error:") + cudaGetErrorString(ce);
      return -1;
    }
    return next_tok;
  }
};

Agnes31Runner::~Agnes31Runner() {
  unload();
}

bool Agnes31Runner::load(const std::string& shard1_path,
                         const std::string& shard2_path,
                         int device_index,
                         uint64_t expert_cache_bytes,
                         uint32_t max_seq_len,
                         std::string& error) {
  unload();
  auto* im = new Impl();
  im->device_index = device_index;
  im->max_seq_len = std::max(64u, max_seq_len);
  im->expert_cache_limit = expert_cache_bytes;
  impl_ = im;

  if (!im->model.open(shard1_path, shard2_path, error)) {
    unload();
    return false;
  }
  const auto& meta = im->model.meta();
  if (meta.architecture != "qwen4exp") {
    error = "unexpected_architecture:" + meta.architecture;
    unload();
    return false;
  }
  if (!tokenizer_.init(meta.tokens, meta.merges, meta.token_types, meta.eos_token_id, error)) {
    unload();
    return false;
  }
  if (!im->model.find_tensor("token_embd.weight")) {
    error = "missing_token_embd";
    unload();
    return false;
  }

  if (cudaSetDevice(device_index) != cudaSuccess ||
      cudaStreamCreate(&im->stream) != cudaSuccess) {
    error = "cuda_init_failed";
    unload();
    return false;
  }

  uint64_t trunk_b = 0;
  im->layers.resize(Agnes31Config::kTrunkLayers);
  im->gdn_conv_states.assign(Agnes31Config::kTrunkLayers, nullptr);
  im->gdn_states.assign(Agnes31Config::kTrunkLayers, nullptr);
  im->kv_k_caches.assign(Agnes31Config::kTrunkLayers, nullptr);
  im->kv_v_caches.assign(Agnes31Config::kTrunkLayers, nullptr);

  uint64_t state_b = 0;
  for (uint32_t l = 0; l < Agnes31Config::kTrunkLayers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    DevLayer& ly = im->layers[l];
    ly.linear = (im->model.find_tensor(p + "attn_qkv_gate.weight") != nullptr);

    bool ok = im->upload_f32_vec(p + "hc_attn_norm.weight", &ly.hc_attn_norm, trunk_b, error) &&
              im->upload_matrix(p + "hc_attn_down_inject.weight", ly.hc_attn_down_inject, trunk_b, error) &&
              im->upload_matrix(p + "hc_attn_up.weight", ly.hc_attn_up, trunk_b, error) &&
              im->upload_f32_vec(p + "hc_ffn_norm.weight", &ly.hc_ffn_norm, trunk_b, error) &&
              im->upload_matrix(p + "hc_ffn_down_inject.weight", ly.hc_ffn_down_inject, trunk_b, error) &&
              im->upload_matrix(p + "hc_ffn_up.weight", ly.hc_ffn_up, trunk_b, error);
    if (!ok) { unload(); return false; }

    if (ly.linear) {
      ok = im->upload_matrix(p + "attn_qkv_gate.weight", ly.attn_qkv_gate, trunk_b, error) &&
           im->upload_matrix(p + "ssm_beta_alpha.weight", ly.ssm_beta_alpha, trunk_b, error) &&
           im->upload_matrix(p + "ssm_out.weight", ly.ssm_out, trunk_b, error) &&
           im->upload_f32_vec(p + "ssm_conv1d.weight", &ly.ssm_conv1d, trunk_b, error) &&
           im->upload_f32_vec(p + "ssm_a", &ly.ssm_a, trunk_b, error) &&
           im->upload_f32_vec(p + "ssm_dt.bias", &ly.ssm_dt, trunk_b, error) &&
           im->upload_f32_vec(p + "ssm_norm.weight", &ly.ssm_norm, trunk_b, error) &&
           im->alloc_scratch(&im->gdn_conv_states[l], 4u * 8192u, state_b, error) &&
           im->alloc_scratch(&im->gdn_states[l], 32u * 128u * 128u, state_b, error);
    } else {
      ok = im->upload_matrix(p + "attn_q.weight", ly.attn_q, trunk_b, error) &&
           im->upload_matrix(p + "attn_k.weight", ly.attn_k, trunk_b, error) &&
           im->upload_matrix(p + "attn_v.weight", ly.attn_v, trunk_b, error) &&
           im->upload_matrix(p + "attn_output.weight", ly.attn_output, trunk_b, error) &&
           im->upload_f32_vec(p + "attn_q_norm.weight", &ly.attn_q_norm, trunk_b, error) &&
           im->upload_f32_vec(p + "attn_k_norm.weight", &ly.attn_k_norm, trunk_b, error) &&
           im->alloc_scratch(&im->kv_k_caches[l], static_cast<uint64_t>(im->max_seq_len) * 512u, state_b, error) &&
           im->alloc_scratch(&im->kv_v_caches[l], static_cast<uint64_t>(im->max_seq_len) * 512u, state_b, error);
    }
    if (!ok) { unload(); return false; }

    ok = im->upload_matrix(p + "ffn_gate_inp.weight", ly.router, trunk_b, error) &&
         im->upload_matrix(p + "ffn_gate_inp_shexp.weight", ly.shexp_gate_inp, trunk_b, error) &&
         im->upload_matrix(p + "ffn_gate_shexp.weight", ly.shexp_gate, trunk_b, error) &&
         im->upload_matrix(p + "ffn_up_shexp.weight", ly.shexp_up, trunk_b, error) &&
         im->upload_matrix(p + "ffn_down_shexp.weight", ly.shexp_down, trunk_b, error) &&
         im->bind_host_experts(p + "ffn_gate_exps.weight", ly.gate_exps, error) &&
         im->bind_host_experts(p + "ffn_up_exps.weight", ly.up_exps, error) &&
         im->bind_host_experts(p + "ffn_down_exps.weight", ly.down_exps, error);
    if (!ok) { unload(); return false; }
  }

  // Output HC & LM head
  if (!im->upload_f32_vec("output_hc_norm.weight", &im->output_hc_norm, trunk_b, error) ||
      !im->upload_matrix("output_hc_down.weight", im->output_hc_down, trunk_b, error) ||
      !im->upload_matrix("output_hc_up.weight", im->output_hc_up, trunk_b, error) ||
      !im->upload_matrix("output.weight", im->output_weight, trunk_b, error)) {
    unload();
    return false;
  }

  // PLE weights (blk.1)
  if (im->model.has_ple_table()) {
    if (!im->upload_matrix("blk.1.ple_key.weight", im->ple_key, trunk_b, error) ||
        !im->upload_matrix("blk.1.ple_value.weight", im->ple_value, trunk_b, error) ||
        !im->upload_f32_vec("blk.1.ple_norm_key.weight", &im->ple_norm_key, trunk_b, error) ||
        !im->upload_f32_vec("blk.1.ple_norm_query.weight", &im->ple_norm_query, trunk_b, error) ||
        !im->upload_f32_vec("blk.1.ple_norm_conv.weight", &im->ple_norm_conv, trunk_b, error) ||
        !im->upload_f32_vec("blk.1.ple_conv1d.weight", &im->ple_conv1d, trunk_b, error) ||
        !im->alloc_scratch(&im->d_ple_b_hist, 10u * 8192u, state_b, error)) {
      unload();
      return false;
    }
  }

  // Scratch allocations
  const bool ok_s =
      im->alloc_scratch(&im->d_H, 8192u, state_b, error) &&
      im->alloc_scratch(&im->d_N, 8192u, state_b, error) &&
      im->alloc_scratch(&im->d_down_out, 260u, state_b, error) &&
      im->alloc_scratch(&im->d_low, 256u, state_b, error) &&
      im->alloc_scratch(&im->d_inject, 4u, state_b, error) &&
      im->alloc_scratch(&im->d_up_out, 8192u, state_b, error) &&
      im->alloc_scratch(&im->d_x, 2048u, state_b, error) &&
      im->alloc_scratch(&im->d_y, 2048u, state_b, error) &&
      im->alloc_scratch(&im->d_qkv_gate, 12288u, state_b, error) &&
      im->alloc_scratch(&im->d_qkv_scratch, 8192u, state_b, error) &&
      im->alloc_scratch(&im->d_beta_alpha, 64u, state_b, error) &&
      im->alloc_scratch(&im->d_attn_out, 4096u, state_b, error) &&
      im->alloc_scratch(&im->d_q_gate, 8192u, state_b, error) &&
      im->alloc_scratch(&im->d_kv, 1024u, state_b, error) &&
      im->alloc_scratch(&im->d_router_logits, 256u, state_b, error) &&
      im->alloc_scratch(&im->d_shexp_gate, 1u, state_b, error) &&
      im->alloc_scratch(&im->d_ffn_gate, 512u, state_b, error) &&
      im->alloc_scratch(&im->d_ffn_up, 512u, state_b, error) &&
      im->alloc_scratch(&im->d_ffn_act, 512u, state_b, error) &&
      im->alloc_scratch(&im->d_ffn_out, 2048u, state_b, error) &&
      im->alloc_scratch(&im->d_moe_sum, 2048u, state_b, error) &&
      im->alloc_scratch(&im->d_ple_in, 2048u, state_b, error) &&
      im->alloc_scratch(&im->d_ple_k, 8192u, state_b, error) &&
      im->alloc_scratch(&im->d_ple_v, 2048u, state_b, error) &&
      im->alloc_scratch(&im->d_logits, im->output_weight.rows, state_b, error);
  if (!ok_s) { unload(); return false; }

  if (cudaMalloc(&im->d_topk_idx, 8u * sizeof(int32_t)) != cudaSuccess ||
      cudaMalloc(&im->d_topk_w, 8u * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&im->d_argmax, sizeof(int32_t)) != cudaSuccess) {
    error = "cudaMalloc_scalars_failed";
    unload();
    return false;
  }

  im->h_embd.resize(2048u, 0.0f);
  im->h_ple.resize(2048u, 0.0f);
  im->h_topk_idx.resize(8u, 0);
  im->h_topk_w.resize(8u, 0.0f);

  trunk_vram_bytes_ = trunk_b;
  state_vram_bytes_ = state_b;
  expert_cache_bytes_ = expert_cache_bytes;
  loaded_ = true;
  return true;
}

void Agnes31Runner::unload() noexcept {
  if (!impl_) return;
  cudaSetDevice(impl_->device_index);
  if (impl_->stream) {
    cudaStreamSynchronize(impl_->stream);
  }
  for (auto& kv : impl_->lru_map) {
    if (kv.second.d_ptr) cudaFree(kv.second.d_ptr);
  }
  impl_->lru_map.clear();
  impl_->lru_list.clear();
  for (int k = 0; k < 3; ++k) {
    if (impl_->d_exp_stage[k]) cudaFree(impl_->d_exp_stage[k]);
  }

  for (auto* p : impl_->trunk_allocs) cudaFree(p);
  for (auto* p : impl_->gdn_conv_states) if (p) cudaFree(p);
  for (auto* p : impl_->gdn_states) if (p) cudaFree(p);
  for (auto* p : impl_->kv_k_caches) if (p) cudaFree(p);
  for (auto* p : impl_->kv_v_caches) if (p) cudaFree(p);
  if (impl_->d_ple_b_hist) cudaFree(impl_->d_ple_b_hist);

  auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  f(impl_->d_H); f(impl_->d_N); f(impl_->d_down_out); f(impl_->d_low);
  f(impl_->d_inject); f(impl_->d_up_out); f(impl_->d_x); f(impl_->d_y);
  f(impl_->d_qkv_gate); f(impl_->d_qkv_scratch); f(impl_->d_beta_alpha);
  f(impl_->d_attn_out); f(impl_->d_q_gate); f(impl_->d_kv);
  f(impl_->d_router_logits); f(impl_->d_topk_idx); f(impl_->d_topk_w);
  f(impl_->d_shexp_gate); f(impl_->d_ffn_gate); f(impl_->d_ffn_up);
  f(impl_->d_ffn_act); f(impl_->d_ffn_out); f(impl_->d_moe_sum);
  f(impl_->d_ple_in); f(impl_->d_ple_k); f(impl_->d_ple_v);
  f(impl_->d_logits); f(impl_->d_argmax);

  if (impl_->stream) cudaStreamDestroy(impl_->stream);
  impl_->model.close();
  delete impl_;
  impl_ = nullptr;
  loaded_ = false;
  trunk_vram_bytes_ = 0;
  state_vram_bytes_ = 0;
  expert_cache_bytes_ = 0;
}

void Agnes31Runner::reset_state() noexcept {
  if (!impl_) return;
  cudaSetDevice(impl_->device_index);
  for (auto* p : impl_->gdn_conv_states) if (p) cudaMemsetAsync(p, 0, 4u * 8192u * sizeof(float), impl_->stream);
  for (auto* p : impl_->gdn_states) if (p) cudaMemsetAsync(p, 0, 32u * 128u * 128u * sizeof(float), impl_->stream);
  for (auto* p : impl_->kv_k_caches) if (p) cudaMemsetAsync(p, 0, static_cast<uint64_t>(impl_->max_seq_len) * 512u * sizeof(float), impl_->stream);
  for (auto* p : impl_->kv_v_caches) if (p) cudaMemsetAsync(p, 0, static_cast<uint64_t>(impl_->max_seq_len) * 512u * sizeof(float), impl_->stream);
  if (impl_->d_ple_b_hist) cudaMemsetAsync(impl_->d_ple_b_hist, 0, 10u * 8192u * sizeof(float), impl_->stream);
  impl_->tok_hist.clear();
  cudaStreamSynchronize(impl_->stream);
}

Agnes31GenerateResult Agnes31Runner::generate_chat(const std::vector<ChatMessage>& messages,
                                                   const Agnes31GenerateParams& params) {
  return generate_prompt(Qwen4Tokenizer::format_chat_prompt(messages, true), params);
}

Agnes31GenerateResult Agnes31Runner::generate_prompt(const std::string& prompt,
                                                     const Agnes31GenerateParams& params) {
  Agnes31GenerateResult res;
  if (!loaded_ || !impl_) {
    res.error = "model_not_loaded";
    return res;
  }
  std::lock_guard<std::mutex> lock(impl_->run_mu);
  cudaSetDevice(impl_->device_index);
  reset_state();
  impl_->cache_hits = 0;
  impl_->cache_misses = 0;

  const auto prompt_ids = tokenizer_.encode(prompt);
  if (prompt_ids.empty()) {
    res.error = "empty_prompt_tokens";
    return res;
  }
  const uint32_t max_ctx = std::min(params.max_seq_len, impl_->max_seq_len);
  if (prompt_ids.size() >= max_ctx) {
    res.error = "prompt_exceeds_max_seq";
    return res;
  }

  res.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
  const auto t0 = Clock::now();
  int32_t next_tok = 0;
  std::string fwd_err;
  for (uint32_t i = 0; i < res.prompt_tokens; ++i) {
    next_tok = impl_->forward_token(prompt_ids[i], i, fwd_err);
    if (!fwd_err.empty()) {
      res.error = fwd_err;
      return res;
    }
  }
  const auto t1 = Clock::now();
  res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  uint32_t pos = res.prompt_tokens;
  std::vector<int32_t> out_ids;
  const auto td0 = Clock::now();
  for (uint32_t step = 0; step < params.max_new_tokens && pos < max_ctx; ++step) {
    if (tokenizer_.is_stop_token(next_tok)) break;
    out_ids.push_back(next_tok);
    const std::string piece = tokenizer_.decode_token(next_tok);
    res.text += piece;
    if (params.on_token && !piece.empty()) {
      if (!params.on_token(piece)) break;
    }
    if (step + 1 < params.max_new_tokens && pos + 1 < max_ctx) {
      next_tok = impl_->forward_token(next_tok, pos, fwd_err);
      if (!fwd_err.empty()) {
        res.error = fwd_err;
        return res;
      }
    }
    ++pos;
  }
  const auto td1 = Clock::now();
  res.generated_tokens = static_cast<uint32_t>(out_ids.size());
  res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
  res.tokens_per_sec = (res.decode_ms > 0.0) ? (1000.0 * res.generated_tokens / res.decode_ms) : 0.0;
  res.expert_cache_hits = impl_->cache_hits;
  res.expert_cache_misses = impl_->cache_misses;
  res.ok = true;
  return res;
}

} // namespace felsic::omni
