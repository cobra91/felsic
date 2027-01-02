// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/agnes31_runner.hpp"
#include "felsic/omni/dflash2_runner.hpp"
#include "felsic/omni/p2p_safe.hpp"

#include "felsic_kernels/omni_mono_moe.hpp"
#include "felsic_kernels/omni_ops.hpp"
#include "felsic_kernels/omni_quant_dispatch.hpp"
#include "felsic_kernels/omni_qwen4_moe.hpp"
#include "felsic_kernels/omni_qwen4_ops.hpp"
#include "felsic_kernels/quant_gemm_tc.hpp"
#include "felsic_kernels/quant_mmvq.hpp"
#include "felsic_kernels/quant_pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
  mutable int8_t* d_sq8_q = nullptr;
  mutable uint16_t* d_sq8_d = nullptr;
  uint32_t type = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
};

struct HostExperts {
  const uint8_t* base = nullptr;
  const uint8_t* d_mapped = nullptr;
  uint64_t total_bytes = 0;
  bool registered = false;
  uint32_t type = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint64_t expert_bytes = 0;
};

inline void dispatch_gemv(uint32_t type, const uint8_t* d_w, const float* d_x, float* d_y,
                          uint32_t rows, uint32_t cols, cudaStream_t stream) noexcept {
  if (type == 8u && cols <= 12288u && (cols % 32u) == 0u) {
    felsic::kernels::launch_q8_0_gemv_fast_f32(d_w, d_x, d_y, rows, cols, stream);
  } else if (type == 30u && cols <= 12288u && (cols & 7u) == 0u) {
    felsic::kernels::launch_bf16_gemv_fast_f32(d_w, d_x, d_y, rows, cols, stream);
  } else if (type == 14u && cols <= 12288u && (cols % 256u) == 0u) {
    felsic::kernels::launch_q6k_gemv_fast_f32(d_w, d_x, d_y, rows, cols, stream);
  } else {
    felsic::kernels::launch_quant_gemv_f32(type, d_w, d_x, d_y, rows, cols, stream);
  }
}

struct DevLayer {
  bool linear = false;
  bool experts_resident = false;
  bool peer_pinned = false;
  int gpu_slot = 0; // 0 = primary GPU, 1 = secondary GPU (Dual-GPU Split)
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
  const uint8_t* d_gate_all = nullptr; // all 256 experts resident in VRAM (Split mode!)
  const uint8_t* d_up_all = nullptr;
  const uint8_t* d_down_all = nullptr;
  // Mono-GPU zero-sync residence tables (256 device pointers each: nullptr = miss, slot = hit)
  const uint8_t** d_res_ptr[3] = {nullptr, nullptr, nullptr};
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

struct GpuScratch {
  int device_index = -1;
  cudaStream_t stream = nullptr;
  std::vector<uint8_t*> allocs;
  float* d_H = nullptr;             // [8192]
  float* d_N = nullptr;             // [8192]
  float* d_down_out = nullptr;      // [260]
  float* d_low = nullptr;           // [256]
  float* d_inject = nullptr;        // [4]
  float* d_up_out = nullptr;        // [8192]
  float* d_x = nullptr;             // [2048]
  float* d_y = nullptr;             // [2048]
  float* d_qkv_gate = nullptr;      // [12288]
  float* d_qkv_scratch = nullptr;   // [8192]
  float* d_beta_alpha = nullptr;    // [64]
  float* d_attn_out = nullptr;      // [4096]
  float* d_q_gate = nullptr;        // [8192]
  float* d_kv = nullptr;            // [1024]
  float* d_router_logits = nullptr; // [256]
  int32_t* d_topk_idx = nullptr;    // [8]
  float* d_topk_w = nullptr;        // [8]
  float* d_shexp_gate = nullptr;    // [1]
  float* d_ffn_gate = nullptr;      // [512]
  float* d_ffn_up = nullptr;        // [512]
  float* d_ffn_act = nullptr;       // [512]
  float* d_ffn_act_all = nullptr;   // [8 * 512] (grouped MoE!)
  float* d_ffn_out = nullptr;       // [2048]
  float* d_moe_sum = nullptr;       // [2048]
  uint32_t* d_pos = nullptr;        // [1] device-side token position (for CUDA Graph)
  cudaGraphExec_t graph_exec = nullptr;
  bool graph_captured = false;
};

struct Agnes31Runner::Impl {
  int device_index = 0;
  int second_device_index = -1;
  int peer_device_index = -1;
  bool peer_p2p_enabled = false;
  std::vector<uint8_t*> peer_allocs;
  bool split_mode = false;
  uint32_t split_layer = 24;
  uint32_t max_seq_len = 2048;
  uint64_t expert_cache_limit = 0;
  uint64_t expert_cache_used = 0;
  cudaStream_t stream = nullptr;
  std::mutex run_mu;

  Agnes31Model model;
  std::vector<uint8_t*> trunk_allocs;
  std::vector<DevLayer> layers;
  GpuScratch sc[2];
  std::vector<float> h_relay; // fallback relay if P2P not enabled

  // Output head & final HC (live on output_slot = split_mode ? 1 : 0)
  int output_slot = 0;
  const float* output_hc_norm = nullptr;
  DevMatrix output_hc_down;
  DevMatrix output_hc_up;
  DevMatrix output_weight;

  // PLE (blk.1, lives on slot 0)
  DevMatrix ple_key;
  DevMatrix ple_value;
  const float* ple_norm_key = nullptr;
  const float* ple_norm_query = nullptr;
  const float* ple_norm_conv = nullptr;
  const float* ple_conv1d = nullptr;

  // Track B: optional MTP speculative draft head (blk.48, lives on output_slot)
  bool mtp_loaded = false;
  DevLayer mtp_layer;
  const float* mtp_enorm = nullptr;
  const float* mtp_hnorm = nullptr;
  DevMatrix mtp_eh_proj;
  const float* mtp_hc_head_norm = nullptr;
  DevMatrix mtp_hc_head_down;
  DevMatrix mtp_hc_head_up;
  float* d_mtp_k_cache = nullptr;
  float* d_mtp_v_cache = nullptr;
  float* d_mtp_embd = nullptr;     // [2048]
  float* d_mtp_joined = nullptr;   // [4096]
  float* d_mtp_H = nullptr;        // [8192]
  float* d_mtp_proj = nullptr;     // [2048]
  double accum_mtp_ms = 0.0;
  uint32_t mtp_drafts = 0;
  uint32_t mtp_accepted = 0;

  // DFlash2 multi-token speculative drafter (optional, mono-GPU slot 0)
  static constexpr uint32_t kMaxVerifyM = 8u;
  static constexpr uint32_t kMaxPrefillM = 512u;
  static constexpr uint32_t kPrefillStageSlots = 256u;
  static constexpr uint32_t kTopkLogMaxTok = 8u;
  DFlash2Runner dflash2;
  float* d_df2_taps = nullptr;        // [5 * 2048]
  float* d_df2_block_embd = nullptr;  // [8 * 2048]
  std::vector<float> h_df2_embd;      // [8 * 2048]
  double accum_df2_ms = 0.0;
  uint32_t df2_blocks = 0;
  uint32_t df2_drafts = 0;
  uint32_t df2_prefix_acc = 0;
  uint32_t df2_slot0_acc = 0;
  uint32_t df2_calls = 0;

  // Batched-M verify scratch (mono-GPU slot 0, allocated lazily on first verify load)
  float* d_v_H = nullptr;            // [M * 8192]
  float* d_v_N = nullptr;            // [M * 8192]
  float* d_v_down_out = nullptr;     // [M * 260]
  float* d_v_low = nullptr;          // [M * 256]
  float* d_v_inject = nullptr;       // [M * 4]
  float* d_v_up_out = nullptr;       // [M * 8192]
  float* d_v_x = nullptr;            // [M * 2048]
  float* d_v_y = nullptr;            // [M * 2048]
  float* d_v_qkv_gate = nullptr;     // [M * 12288]
  float* d_v_beta_alpha = nullptr;   // [M * 64]
  float* d_v_attn_out = nullptr;     // [M * 4096]
  float* d_v_q_gate = nullptr;       // [M * 8192]
  float* d_v_kv = nullptr;           // [M * 1024]
  float* d_v_ffn_gate = nullptr;     // [M * 512]
  float* d_v_ffn_up = nullptr;       // [M * 512]
  float* d_v_ffn_act = nullptr;      // [M * 512]
  float* d_v_ffn_act_all = nullptr;  // [M * 8 * 512]
  float* d_v_moe_sum = nullptr;      // [M * 2048]
  float* d_v_shexp_gate = nullptr;   // [M]
  float* d_v_router_logits = nullptr;// [M * 256]
  int32_t* d_v_topk_idx = nullptr;   // [M * 8]
  int32_t* d_v_topk_log = nullptr;   // [48 * 8] token-0 topk log for async LRU cache warming
  std::vector<int32_t> h_v_topk_log; // [48 * 8]
  float* d_v_topk_w = nullptr;       // [M * 8]
  const uint8_t** d_v_moe_ptrs[3] = {nullptr, nullptr, nullptr}; // [M * 8] each
  const uint8_t** d_v_moe_miss[3] = {nullptr, nullptr, nullptr}; // [M * 8] each
  uint8_t* d_v_mono_stage[3] = {nullptr, nullptr, nullptr};      // [M * 8 * expert_bytes] each
  const uint8_t** d_p_moe_ptrs_e[3] = {nullptr, nullptr, nullptr}; // [256] each (CSR prefill)
  const uint8_t** d_p_moe_miss_e[3] = {nullptr, nullptr, nullptr}; // [kPrefillStageSlots] each
  uint8_t* d_p_mono_stage[3] = {nullptr, nullptr, nullptr};        // [kPrefillStageSlots * expert_bytes] each
  uint32_t* d_p_miss_counter = nullptr;
  const uint8_t*** d_patch_dsts = nullptr;
  const uint8_t** d_patch_vals = nullptr;
  uint32_t patch_cap = 0;
  std::vector<const uint8_t**> h_patch_dsts;
  std::vector<const uint8_t*> h_patch_vals;
  float* d_p_ple_k = nullptr;        // [kMaxPrefillM * 8192]
  float* d_p_ple_v = nullptr;        // [kMaxPrefillM * 2048]
  uint32_t last_topk_log_toks = 1u;
  float* d_v_logits = nullptr;       // [M * vocab]
  float* d_v_taps = nullptr;         // [M * 5 * 2048]
  felsic::kernels::BlockQ8_1* d_v_q8 = nullptr; // [M * 8192 / 32]
  // Rollback backups (for exact bit-identical replay on mismatch)
  std::vector<float*> gdn_conv_bak;  // 48 entries (non-null for linear layers)
  std::vector<float*> gdn_state_bak; // 48 entries
  std::vector<float*> gdn_qkv_bak;   // 48 entries [M * 12288]
  std::vector<float*> gdn_beta_bak;  // 48 entries [M * 64]
  float* d_ple_b_bak = nullptr;      // [10 * 8192]
  float* d_ple_H_bak = nullptr;      // [M * 8192]
  float* d_ple_k_bak = nullptr;      // [M * 8192]
  float* d_ple_v_bak = nullptr;      // [M * 2048]
  float* d_ple_in_batch = nullptr;
  float* d_p_qkv_scratch = nullptr;
  uint32_t* d_bl_counts = nullptr;
  uint32_t* d_bl_offsets = nullptr;
  uint32_t* d_bl_cursors = nullptr;
  uint32_t* d_bl_tokens = nullptr;
  float* d_bl_weights = nullptr;   // [M * 2048]
  std::vector<float> h_ple_batch;    // [M * 2048]
  std::vector<const uint8_t*> h_res_ptr_stage; // persistent host staging for async d_res_ptr updates
  uint32_t* d_v_pos = nullptr;       // [M] device-side positions for CUDA-Graphed verify
  std::vector<uint32_t> h_v_pos;
  cudaGraphExec_t verify_graph_exec = nullptr;
  uint32_t verify_graph_m = 0;
  cudaGraphExec_t rollback_graph_exec[kMaxVerifyM] = {};
  cudaGraphExec_t prefill_graph_exec = nullptr;
  uint32_t prefill_graph_m = 0;
  bool lru_pending = false;
  bool verify_ready = false;

  bool ensure_verify_buffers(std::string& error) {
    if (verify_ready) return true;
    uint64_t dummy = 0;
    const uint32_t M = kMaxVerifyM;
    const uint32_t P = kMaxPrefillM;
    bool ok =
        alloc_scratch(&d_v_H, P * 8192u, dummy, error) &&
        alloc_scratch(&d_v_N, P * 8192u, dummy, error) &&
        alloc_scratch(&d_v_down_out, P * 260u, dummy, error) &&
        alloc_scratch(&d_v_low, P * 256u, dummy, error) &&
        alloc_scratch(&d_v_inject, P * 4u, dummy, error) &&
        alloc_scratch(&d_v_up_out, P * 8192u, dummy, error) &&
        alloc_scratch(&d_v_x, P * 2048u, dummy, error) &&
        alloc_scratch(&d_v_y, P * 2048u, dummy, error) &&
        alloc_scratch(&d_v_qkv_gate, P * 12288u, dummy, error) &&
        alloc_scratch(&d_v_beta_alpha, P * 64u, dummy, error) &&
        alloc_scratch(&d_v_attn_out, P * 4096u, dummy, error) &&
        alloc_scratch(&d_v_q_gate, P * 8192u, dummy, error) &&
        alloc_scratch(&d_v_kv, P * 1024u, dummy, error) &&
        alloc_scratch(&d_v_ffn_gate, P * 512u, dummy, error) &&
        alloc_scratch(&d_v_ffn_up, P * 512u, dummy, error) &&
        alloc_scratch(&d_v_ffn_act, P * 512u, dummy, error) &&
        alloc_scratch(&d_v_ffn_act_all, P * 8u * 512u, dummy, error) &&
        alloc_scratch(&d_v_moe_sum, P * 2048u, dummy, error) &&
        alloc_scratch(&d_v_shexp_gate, P, dummy, error) &&
        alloc_scratch(&d_v_router_logits, P * 256u, dummy, error) &&
        alloc_scratch(&d_v_topk_w, P * 8u, dummy, error) &&
        alloc_scratch(&d_v_taps, P * 5u * 2048u, dummy, error) &&
        alloc_scratch(&d_v_logits, M * Agnes31Config::kVocabSize, dummy, error) &&
        alloc_scratch(&d_ple_b_bak, 10u * 8192u, dummy, error) &&
        alloc_scratch(&d_ple_H_bak, M * 8192u, dummy, error) &&
        alloc_scratch(&d_ple_k_bak, M * 8192u, dummy, error) &&
        alloc_scratch(&d_ple_v_bak, M * 2048u, dummy, error) &&
        alloc_scratch(&d_p_ple_k, P * 8192u, dummy, error) &&
        alloc_scratch(&d_p_ple_v, P * 2048u, dummy, error) &&
        alloc_scratch(&d_ple_in_batch, P * 2048u, dummy, error) &&
        alloc_scratch(&d_p_qkv_scratch, P * 8192u, dummy, error) &&
        alloc_scratch(&d_bl_weights, P * 8u, dummy, error);
    h_ple_batch.resize(static_cast<size_t>(P) * 2048u);
    h_res_ptr_stage.reserve(Agnes31Config::kTrunkLayers * 64u);
    if (!ok) return false;
    void* qp = nullptr;
    if (cudaMalloc(&qp, P * (8192u / 32u) * sizeof(felsic::kernels::BlockQ8_1)) != cudaSuccess || !qp) {
      error = "verify_q8_alloc_failed";
      return false;
    }
    d_v_q8 = static_cast<felsic::kernels::BlockQ8_1*>(qp);
    void* tp = nullptr;
    if (cudaMalloc(&tp, P * 8u * sizeof(int32_t)) != cudaSuccess || !tp) {
      error = "verify_topk_alloc_failed"; return false;
    }
    d_v_topk_idx = static_cast<int32_t*>(tp);
    void* tlp = nullptr;
    if (cudaMalloc(&tlp, Agnes31Config::kTrunkLayers * kTopkLogMaxTok * 8u * sizeof(int32_t)) != cudaSuccess || !tlp) {
      error = "verify_topk_log_alloc_failed"; return false;
    }
    d_v_topk_log = static_cast<int32_t*>(tlp);
    h_v_topk_log.resize(Agnes31Config::kTrunkLayers * kTopkLogMaxTok * 8u);
    void* pp = nullptr;
    if (cudaMalloc(&pp, P * sizeof(uint32_t)) != cudaSuccess || !pp) {
      error = "verify_pos_alloc_failed"; return false;
    }
    d_v_pos = static_cast<uint32_t*>(pp);
    h_v_pos.resize(P);
    void* bl1 = nullptr; void* bl2 = nullptr; void* bl3 = nullptr; void* bl4 = nullptr;
    if (cudaMalloc(&bl1, 256u * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&bl2, 257u * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&bl3, 256u * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&bl4, P * 8u * sizeof(uint32_t)) != cudaSuccess) {
      if (bl1) cudaFree(bl1);
      if (bl2) cudaFree(bl2);
      if (bl3) cudaFree(bl3);
      if (bl4) cudaFree(bl4);
      (void)cudaGetLastError();
      error = "verify_block_list_alloc_failed"; return false;
    }
    d_bl_counts = static_cast<uint32_t*>(bl1);
    d_bl_offsets = static_cast<uint32_t*>(bl2);
    d_bl_cursors = static_cast<uint32_t*>(bl3);
    d_bl_tokens = static_cast<uint32_t*>(bl4);
    void* mcp = nullptr;
    if (cudaMalloc(&mcp, sizeof(uint32_t)) != cudaSuccess || !mcp) {
      error = "prefill_miss_counter_alloc_failed"; return false;
    }
    d_p_miss_counter = static_cast<uint32_t*>(mcp);
    const size_t max_picks = static_cast<size_t>(M) * 8u;
    uint64_t bsz[3] = {0, 0, 0};
    for (uint32_t l = 0; l < Agnes31Config::kTrunkLayers; ++l) {
      bsz[0] = std::max(bsz[0], layers[l].gate_exps.expert_bytes);
      bsz[1] = std::max(bsz[1], layers[l].up_exps.expert_bytes);
      bsz[2] = std::max(bsz[2], layers[l].down_exps.expert_bytes);
    }
    for (int k = 0; k < 3; ++k) {
      void* p1 = nullptr; void* p2 = nullptr; void* p3 = nullptr;
      void* e1 = nullptr; void* e2 = nullptr; void* e3 = nullptr;
      if (cudaMalloc(&p1, max_picks * sizeof(const uint8_t*)) != cudaSuccess ||
          cudaMalloc(&p2, max_picks * sizeof(const uint8_t*)) != cudaSuccess ||
          cudaMalloc(&p3, max_picks * static_cast<size_t>(bsz[k])) != cudaSuccess ||
          cudaMalloc(&e1, 256u * sizeof(const uint8_t*)) != cudaSuccess ||
          cudaMalloc(&e2, kPrefillStageSlots * sizeof(const uint8_t*)) != cudaSuccess ||
          cudaMalloc(&e3, kPrefillStageSlots * static_cast<size_t>(bsz[k])) != cudaSuccess) {
        error = "verify_moe_stage_alloc_failed"; return false;
      }
      d_v_moe_ptrs[k] = static_cast<const uint8_t**>(p1);
      d_v_moe_miss[k] = static_cast<const uint8_t**>(p2);
      d_v_mono_stage[k] = static_cast<uint8_t*>(p3);
      d_p_moe_ptrs_e[k] = static_cast<const uint8_t**>(e1);
      d_p_moe_miss_e[k] = static_cast<const uint8_t**>(e2);
      d_p_mono_stage[k] = static_cast<uint8_t*>(e3);
    }
    gdn_conv_bak.assign(Agnes31Config::kTrunkLayers, nullptr);
    gdn_state_bak.assign(Agnes31Config::kTrunkLayers, nullptr);
    gdn_qkv_bak.assign(Agnes31Config::kTrunkLayers, nullptr);
    gdn_beta_bak.assign(Agnes31Config::kTrunkLayers, nullptr);
    for (uint32_t l = 0; l < Agnes31Config::kTrunkLayers; ++l) {
      if (!layers[l].linear) continue;
      if (!alloc_scratch(&gdn_conv_bak[l], 4u * 8192u, dummy, error) ||
          !alloc_scratch(&gdn_state_bak[l], 32u * 128u * 128u, dummy, error) ||
          !alloc_scratch(&gdn_qkv_bak[l], M * 12288u, dummy, error) ||
          !alloc_scratch(&gdn_beta_bak[l], M * 64u, dummy, error)) {
        return false;
      }
    }
    verify_ready = true;
    return true;
  }

  // Runs M tokens in parallel across ALL Q8_0 trunk projections and Q6_K output head.
  // Leaves backups intact so rollback_verify_state(accepted) can restore exact GDN/PLE state on mismatch.
  bool verify_tokens_batch(const int32_t* toks, uint32_t m, uint32_t start_pos,
                           int32_t* out_next_toks, std::string& out_error) noexcept {
    using namespace felsic::kernels;
    if (m == 0u || m > kMaxVerifyM || split_mode) { out_error = "invalid_verify_m"; return false; }
    cudaSetDevice(device_index);
    if (!ensure_verify_buffers(out_error)) return false;

    const auto tv0 = Clock::now();
    cudaStream_t st = sc[0].stream;
    GpuScratch& S = sc[0];

    // 1. Wait for any previous block's background LRU H2D updates before launching verify_graph_exec.
    if (lru_pending && prefetch_stream != nullptr && miss_events[0] != nullptr) {
      cudaStreamWaitEvent(st, miss_events[0], 0);
      lru_pending = false;
    }
    // Pre-compute PLE embeddings on host & upload positions + embeddings BEFORE graph capture/launch.
    for (uint32_t t = 0; t < m; ++t) h_v_pos[t] = start_pos + t;
    cudaMemcpyAsync(d_v_pos, h_v_pos.data(), m * sizeof(uint32_t), cudaMemcpyHostToDevice, st);

    const bool has_ple = (model.has_ple_table() && model.meta().has_ple_meta);
    if (has_ple) {
      for (uint32_t t = 0; t < m; ++t) {
        tok_hist.push_back(toks[t]);
        compute_ple_embedding(start_pos + t);
        std::memcpy(h_ple_batch.data() + static_cast<size_t>(t) * 2048u, h_ple.data(), 2048u * sizeof(float));
      }
      for (uint32_t t = 0; t < m; ++t) tok_hist.pop_back();
      cudaMemcpyAsync(d_ple_in_batch, h_ple_batch.data(), static_cast<size_t>(m) * 2048u * sizeof(float),
                      cudaMemcpyHostToDevice, st);
      for (uint32_t t = 0; t < m; ++t) {
        const float* pin = d_ple_in_batch + static_cast<size_t>(t) * 2048u;
        dispatch_gemv(ple_key.type, ple_key.d_ptr, pin, d_ple_k_bak + t * 8192u, ple_key.rows, ple_key.cols, st);
        dispatch_gemv(ple_value.type, ple_value.d_ptr, pin, d_ple_v_bak + t * 2048u, ple_value.rows, ple_value.cols, st);
      }
    }

    // 2. Embed M tokens and replicate into 4 HC streams (outside graph)
    const TensorView* embd_tv = model.find_tensor("token_embd.weight");
    if (!embd_tv) { out_error = "missing_token_embd"; return false; }
    h_df2_embd.resize(static_cast<size_t>(m) * 8192u);
    for (uint32_t t = 0; t < m; ++t) {
      const uint64_t safe_id = static_cast<uint64_t>(std::max<int32_t>(0, std::min<int32_t>(toks[t], static_cast<int32_t>(embd_tv->ne1() - 1))));
      float* dst = h_df2_embd.data() + static_cast<size_t>(t) * 8192u;
      dequant_row_generic(*embd_tv, safe_id, dst);
      std::memcpy(dst + 2048u, dst, 2048u * sizeof(float));
      std::memcpy(dst + 4096u, dst, 2048u * sizeof(float));
      std::memcpy(dst + 6144u, dst, 2048u * sizeof(float));
    }
    cudaMemcpyAsync(d_v_H, h_df2_embd.data(), static_cast<size_t>(m) * 8192u * sizeof(float), cudaMemcpyHostToDevice, st);

    auto q8_gemm = [&](const DevMatrix& M_w, const float* d_in, float* d_out) {
      if (M_w.type == 8u) {
        launch_quantize_f32_to_q8_1(d_in, d_v_q8, m, M_w.cols, st);
        if (m >= 16u && (M_w.cols & 31u) == 0u) {
          if (!M_w.d_sq8_q) {
            void* pq = nullptr;
            void* pd = nullptr;
            const size_t nq = static_cast<size_t>(M_w.rows) * M_w.cols;
            const size_t nd = static_cast<size_t>(M_w.rows) * (M_w.cols >> 5) * sizeof(uint16_t);
            if (cudaMalloc(&pq, nq) == cudaSuccess && cudaMalloc(&pd, nd) == cudaSuccess) {
              M_w.d_sq8_q = static_cast<int8_t*>(pq);
              M_w.d_sq8_d = static_cast<uint16_t*>(pd);
              sc[0].allocs.push_back(static_cast<uint8_t*>(pq));
              sc[0].allocs.push_back(static_cast<uint8_t*>(pd));
              launch_split_repack_q8_0(reinterpret_cast<const BlockQ8_0*>(M_w.d_ptr),
                                       M_w.d_sq8_q, M_w.d_sq8_d, M_w.rows, M_w.cols, st);
            } else {
              if (pq) cudaFree(pq);
              if (pd) cudaFree(pd);
              (void)cudaGetLastError();
            }
          }
          if (M_w.d_sq8_q && M_w.d_sq8_d) {
            launch_gemm_split_q8_0_imma(M_w.d_sq8_q, M_w.d_sq8_d, d_v_q8, d_out,
                                        M_w.rows, M_w.cols, m, st);
            return;
          }
        }
        launch_mmvq_q8_0_q8_1(reinterpret_cast<const BlockQ8_0*>(M_w.d_ptr), d_v_q8, d_out, M_w.rows, M_w.cols, m, st);
      } else {
        for (uint32_t t = 0; t < m; ++t) {
          dispatch_gemv(M_w.type, M_w.d_ptr, d_in + t * M_w.cols, d_out + t * M_w.rows, M_w.rows, M_w.cols, st);
        }
      }
    };

    auto launch_verify_body = [&]() {
      // Snapshot GDN & PLE states before batch
      for (uint32_t l = 0; l < Agnes31Config::kTrunkLayers; ++l) {
        if (!layers[l].linear) continue;
        cudaMemcpyAsync(gdn_conv_bak[l], gdn_conv_states[l], 4u * 8192u * sizeof(float), cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(gdn_state_bak[l], gdn_states[l], 32u * 128u * 128u * sizeof(float), cudaMemcpyDeviceToDevice, st);
      }
      if (d_ple_b_hist && d_ple_b_bak) {
        cudaMemcpyAsync(d_ple_b_bak, d_ple_b_hist, 10u * 8192u * sizeof(float), cudaMemcpyDeviceToDevice, st);
      }

      // 48 trunk layers with batched-M Q8_0 trunk projections + indirect_batch MoE!
      for (uint32_t l = 0; l < Agnes31Config::kTrunkLayers; ++l) {
        const DevLayer& ly = layers[l];

        if (l == Agnes31Config::kPleLayerIndex && has_ple) {
          cudaMemcpyAsync(d_ple_H_bak, d_v_H, static_cast<size_t>(m) * 8192u * sizeof(float), cudaMemcpyDeviceToDevice, st);
          for (uint32_t t = 0; t < m; ++t) {
            launch_ple_mix_dpos_f32(d_v_H + t * 8192u, d_ple_k_bak + t * 8192u, d_ple_v_bak + t * 2048u,
                                    ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d, d_ple_b_hist,
                                    d_v_pos + t, Agnes31Config::kRmsEps, st);
          }
        }

        launch_hc_norm_streams_batch_f32(d_v_H, ly.hc_attn_norm, d_v_N, m, 4u, 2048u, Agnes31Config::kRmsEps, st);
        q8_gemm(ly.hc_attn_down_inject, d_v_N, d_v_down_out);
        launch_hc_low_and_inject_batch_f32(d_v_down_out, d_v_low, d_v_inject, m, 256u, 4u, st);
        q8_gemm(ly.hc_attn_up, d_v_low, d_v_up_out);
        launch_hc_mix_batch_f32(d_v_up_out, d_v_N, d_v_x, m, 4u, 2048u, st);
        if (dflash2.is_loaded() && d_v_taps != nullptr) {
          const auto& tl = dflash2.config().target_layers;
          for (size_t ti = 0; ti < tl.size(); ++ti) {
            if (tl[ti] == l) {
              for (uint32_t t = 0; t < m; ++t) {
                cudaMemcpyAsync(d_v_taps + t * 10240u + ti * 2048u, d_v_x + t * 2048u, 2048u * sizeof(float),
                                cudaMemcpyDeviceToDevice, st);
              }
              break;
            }
          }
        }

        if (ly.linear) {
          q8_gemm(ly.attn_qkv_gate, d_v_x, d_v_qkv_gate);
          if (ly.attn_qkv_gate.type == 8u && ly.ssm_beta_alpha.type == 8u && m < 16u) {
            launch_mmvq_q8_0_q8_1(reinterpret_cast<const BlockQ8_0*>(ly.ssm_beta_alpha.d_ptr), d_v_q8, d_v_beta_alpha, 64u, 2048u, m, st);
          } else {
            q8_gemm(ly.ssm_beta_alpha, d_v_x, d_v_beta_alpha);
          }
          cudaMemcpyAsync(gdn_qkv_bak[l], d_v_qkv_gate, static_cast<size_t>(m) * 12288u * sizeof(float), cudaMemcpyDeviceToDevice, st);
          cudaMemcpyAsync(gdn_beta_bak[l], d_v_beta_alpha, static_cast<size_t>(m) * 64u * sizeof(float), cudaMemcpyDeviceToDevice, st);
          launch_gdn_qwen4_prefill_chunked_f32(
              d_v_qkv_gate, d_v_beta_alpha,
              ly.ssm_conv1d, ly.ssm_a, ly.ssm_dt, ly.ssm_norm,
              gdn_conv_states[l], gdn_states[l], d_p_qkv_scratch,
              d_v_attn_out, m, Agnes31Config::kRmsEps, st);
          q8_gemm(ly.ssm_out, d_v_attn_out, d_v_y);
        } else {
          q8_gemm(ly.attn_q, d_v_x, d_v_q_gate);
          if (ly.attn_q.type == 8u && ly.attn_k.type == 8u && ly.attn_v.type == 8u && m < 16u) {
            launch_mmvq_q8_0_q8_1(reinterpret_cast<const BlockQ8_0*>(ly.attn_k.d_ptr), d_v_q8, d_v_kv, 512u, 2048u, m, st);
            launch_mmvq_q8_0_q8_1(reinterpret_cast<const BlockQ8_0*>(ly.attn_v.d_ptr), d_v_q8, d_v_kv + m * 512u, 512u, 2048u, m, st);
          } else if (m >= 16u) {
            q8_gemm(ly.attn_k, d_v_x, d_v_kv);
            q8_gemm(ly.attn_v, d_v_x, d_v_kv + m * 512u);
          } else {
            for (uint32_t t = 0; t < m; ++t) {
              dispatch_gemv(ly.attn_k.type, ly.attn_k.d_ptr, d_v_x + t * 2048u, d_v_kv + t * 512u, 512u, 2048u, st);
              dispatch_gemv(ly.attn_v.type, ly.attn_v.d_ptr, d_v_x + t * 2048u, d_v_kv + m * 512u + t * 512u, 512u, 2048u, st);
            }
          }
          launch_qwen4_attn_prefill_kv(d_v_q_gate, d_v_kv, d_v_kv + m * 512u,
                                       ly.attn_q_norm, ly.attn_k_norm,
                                       kv_k_caches[l], kv_v_caches[l], d_v_attn_out,
                                       d_v_pos, m, kv_alloc_seq, kv_type,
                                       Agnes31Config::kRopeFreqBase, Agnes31Config::kRmsEps, st,
                                       attn_budget);
          q8_gemm(ly.attn_output, d_v_attn_out, d_v_y);
        }

        launch_hc_inject_add_and_norm_batch_f32(d_v_H, d_v_inject, d_v_y, ly.hc_ffn_norm, d_v_N, m, 4u, 2048u, Agnes31Config::kRmsEps, st);
        q8_gemm(ly.hc_ffn_down_inject, d_v_N, d_v_down_out);
        launch_hc_low_and_inject_batch_f32(d_v_down_out, d_v_low, d_v_inject, m, 256u, 4u, st);
        q8_gemm(ly.hc_ffn_up, d_v_low, d_v_up_out);
        launch_hc_mix_batch_f32(d_v_up_out, d_v_N, d_v_x, m, 4u, 2048u, st);

        q8_gemm(ly.shexp_gate, d_v_x, d_v_ffn_gate);
        if (ly.shexp_gate.type == 8u && ly.shexp_up.type == 8u && m < 16u) {
          launch_mmvq_q8_0_q8_1(reinterpret_cast<const BlockQ8_0*>(ly.shexp_up.d_ptr), d_v_q8, d_v_ffn_up, 512u, 2048u, m, st);
        } else if (m >= 16u) {
          q8_gemm(ly.shexp_up, d_v_x, d_v_ffn_up);
        } else {
          for (uint32_t t = 0; t < m; ++t) {
            dispatch_gemv(ly.shexp_up.type, ly.shexp_up.d_ptr, d_v_x + t * 2048u, d_v_ffn_up + t * 512u, 512u, 2048u, st);
          }
        }
        launch_swiglu_f32(d_v_ffn_gate, d_v_ffn_up, d_v_ffn_act, static_cast<uint64_t>(m) * 512u, st);
        q8_gemm(ly.shexp_down, d_v_ffn_act, d_v_y);

        if (ly.router.type == 0u && ly.shexp_gate_inp.type == 0u) {
          launch_qwen4_router_shexp_gate_batch_f32(
              reinterpret_cast<const float*>(ly.router.d_ptr),
              reinterpret_cast<const float*>(ly.shexp_gate_inp.d_ptr),
              d_v_x, d_v_router_logits, d_v_shexp_gate, m, 256u, 2048u, st);
        } else {
          for (uint32_t t = 0; t < m; ++t) {
            const float* xt = d_v_x + t * 2048u;
            dispatch_gemv(ly.router.type, ly.router.d_ptr, xt, d_v_router_logits + t * 256u, 256u, 2048u, st);
            dispatch_gemv(ly.shexp_gate_inp.type, ly.shexp_gate_inp.d_ptr, xt, d_v_shexp_gate + t, 1u, 2048u, st);
            launch_sigmoid_scalar_f32(d_v_shexp_gate + t, st);
          }
        }
        launch_moe_topk_softmax_f32(d_v_router_logits, m, 256u, 8u, d_v_topk_idx, d_v_topk_w, st);
        if (d_bl_counts && d_bl_offsets && d_bl_cursors && d_bl_tokens && d_bl_weights) {
          launch_qwen4_moe_block_list_build(
              d_v_topk_idx, d_v_topk_w, 256u, m, 8u,
              d_bl_counts, d_bl_offsets, d_bl_cursors, d_bl_tokens, d_bl_weights, st);
        }
        if (d_v_topk_log) {
          const uint32_t log_t = std::min(m, kTopkLogMaxTok);
          cudaMemcpyAsync(d_v_topk_log + l * kTopkLogMaxTok * 8u, d_v_topk_idx,
                          log_t * 8u * sizeof(int32_t), cudaMemcpyDeviceToDevice, st);
        }
        launch_mono_moe_route_dedup_3(
            d_v_topk_idx,
            ly.d_res_ptr[0], ly.d_res_ptr[1], ly.d_res_ptr[2],
            ly.gate_exps.d_mapped, ly.up_exps.d_mapped, ly.down_exps.d_mapped,
            d_v_mono_stage[0], d_v_mono_stage[1], d_v_mono_stage[2],
            ly.gate_exps.expert_bytes, ly.up_exps.expert_bytes, ly.down_exps.expert_bytes,
            256u, m * 8u,
            d_v_moe_ptrs[0], d_v_moe_ptrs[1], d_v_moe_ptrs[2],
            d_v_moe_miss[0], d_v_moe_miss[1], d_v_moe_miss[2], st);
        launch_mono_moe_pull_zero_copy_3(
            d_v_moe_miss[0], d_v_moe_miss[1], d_v_moe_miss[2],
            d_v_mono_stage[0], d_v_mono_stage[1], d_v_mono_stage[2],
            ly.gate_exps.expert_bytes, ly.up_exps.expert_bytes, ly.down_exps.expert_bytes,
            m * 8u, st);
        launch_qwen4_grouped_moe_gate_up_swiglu_indirect_batch_f32(
            ly.gate_exps.type, d_v_moe_ptrs[0],
            ly.up_exps.type, d_v_moe_ptrs[1],
            m, 8u, d_v_x, d_v_ffn_act_all, 2048u, 512u, st);
        launch_qwen4_grouped_moe_down_sum_indirect_batch_f32(
            ly.down_exps.type, d_v_moe_ptrs[2],
            d_v_topk_w, m, 8u, d_v_ffn_act_all, d_v_moe_sum, 2048u, 512u, st);
        launch_hc_inject_add_batch_f32(d_v_H, d_v_inject, d_v_moe_sum, d_v_y, d_v_shexp_gate, m, 4u, 2048u, st);
      }

      launch_hc_norm_streams_batch_f32(d_v_H, output_hc_norm, d_v_N, m, 4u, 2048u, Agnes31Config::kRmsEps, st);
      q8_gemm(output_hc_down, d_v_N, d_v_down_out);
      launch_hc_low_and_inject_batch_f32(d_v_down_out, d_v_low, nullptr, m, 256u, 4u, st);
      q8_gemm(output_hc_up, d_v_low, d_v_up_out);
      launch_hc_mix_batch_f32(d_v_up_out, d_v_N, d_v_x, m, 4u, 2048u, st);
      launch_quantize_f32_to_q8_1(d_v_x, d_v_q8, m, 2048u, st);
      launch_mmvq_q6_k_q8_1(reinterpret_cast<const BlockQ6K*>(output_weight.d_ptr), d_v_q8, d_v_logits,
                             Agnes31Config::kVocabSize, 2048u, m, st);
      for (uint32_t t = 0; t < m; ++t) {
        launch_argmax_f32(d_v_logits + static_cast<size_t>(t) * Agnes31Config::kVocabSize,
                          Agnes31Config::kVocabSize, d_argmax, st,
                          d_argmax_vals, d_argmax_idxs, 128u);
        cudaMemcpyAsync(d_v_topk_idx + t, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToDevice, st);
      }
    };

    if (verify_graph_m != m) {
      if (verify_graph_exec) {
        cudaGraphExecDestroy(verify_graph_exec);
        verify_graph_exec = nullptr;
      }
      verify_graph_m = 0;
      cudaGraph_t vg = nullptr;
      cudaError_t ce = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
      if (ce == cudaSuccess) {
        launch_verify_body();
        ce = cudaStreamEndCapture(st, &vg);
      }
      if (ce == cudaSuccess && vg) {
        ce = cudaGraphInstantiate(&verify_graph_exec, vg, nullptr, nullptr, 0);
      }
      if (vg) cudaGraphDestroy(vg);
      if (ce == cudaSuccess) {
        verify_graph_m = m;
      } else {
        cudaGetLastError();
        verify_graph_exec = nullptr;
        launch_verify_body();
      }
    }
    if (verify_graph_exec && verify_graph_m == m) {
      cudaGraphLaunch(verify_graph_exec, st);
    }
    cudaMemcpyAsync(out_next_toks, d_v_topk_idx, m * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    if (d_v_topk_log) {
      last_topk_log_toks = std::min(m, kTopkLogMaxTok);
      cudaMemcpyAsync(h_v_topk_log.data(), d_v_topk_log,
                      Agnes31Config::kTrunkLayers * kTopkLogMaxTok * 8u * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    }
    const cudaError_t ce = cudaStreamSynchronize(st);
    accum_gpu0_ms += std::chrono::duration<double, std::milli>(Clock::now() - tv0).count();
    if (ce != cudaSuccess) {
      out_error = std::string("verify_batch_failed:") + cudaGetErrorString(ce);
      return false;
    }
    warm_lru_from_topk_log(st);
    return true;
  }

  void warm_lru_from_topk_log(cudaStream_t st) noexcept {
    if (!d_v_topk_log || split_mode || d_lru_arena == nullptr) return;
    cudaStream_t lru_st = (prefetch_stream != nullptr) ? prefetch_stream : st;
    if (lru_st != st) cudaStreamSynchronize(lru_st);
    h_patch_dsts.clear();
    h_patch_vals.clear();
    const uint32_t n_picks = std::min(last_topk_log_toks, kTopkLogMaxTok) * 8u;
    uint64_t seen[4];
    for (uint32_t l = 0; l < Agnes31Config::kTrunkLayers; ++l) {
      const DevLayer& ly = layers[l];
      if (ly.experts_resident || ly.peer_pinned) continue;
      seen[0] = seen[1] = seen[2] = seen[3] = 0ULL;
      const HostExperts* hes[3] = {&ly.gate_exps, &ly.up_exps, &ly.down_exps};
      const size_t base = static_cast<size_t>(l) * kTopkLogMaxTok * 8u;
      for (uint32_t k = 0; k < n_picks; ++k) {
        const int32_t raw_id = h_v_topk_log[base + k];
        if (raw_id < 0 || raw_id >= 256) continue;
        const uint32_t eid = static_cast<uint32_t>(raw_id);
        const uint64_t bit = 1ULL << (eid & 63u);
        if (seen[eid >> 6] & bit) continue;
        seen[eid >> 6] |= bit;
        for (uint8_t kind = 0; kind < 3u; ++kind) {
          const ExpertKey key{l, eid, kind};
          auto it = lru_map.find(key);
          if (it != lru_map.end()) {
            lru_list.splice(lru_list.begin(), lru_list, it->second.lru_it);
            ++cache_hits;
          } else {
            ++cache_misses;
            const uint8_t* src = hes[kind]->base + static_cast<size_t>(eid) * hes[kind]->expert_bytes;
            uint8_t* dst = nullptr;
            if (lru_next_alloc < lru_slot_count) {
              dst = d_lru_arena + static_cast<size_t>(lru_next_alloc++) * lru_slot_bytes;
            } else if (!lru_list.empty()) {
              const ExpertKey ev = lru_list.back();
              lru_list.pop_back();
              auto eit = lru_map.find(ev);
              if (eit != lru_map.end()) {
                dst = eit->second.d_ptr;
                lru_map.erase(eit);
                const uint8_t** rtbl = layers[ev.layer].d_res_ptr[ev.kind];
                if (rtbl) {
                  h_patch_dsts.push_back(rtbl + ev.expert);
                  h_patch_vals.push_back(nullptr);
                }
              }
            }
            if (dst) {
              cudaMemcpyAsync(dst, src, static_cast<size_t>(hes[kind]->expert_bytes), cudaMemcpyHostToDevice, lru_st);
              lru_list.push_front(key);
              lru_map[key] = ExpertCacheEntry{dst, hes[kind]->expert_bytes, lru_list.begin()};
              const uint8_t** rtbl = ly.d_res_ptr[kind];
              if (rtbl) {
                h_patch_dsts.push_back(rtbl + eid);
                h_patch_vals.push_back(dst);
              }
            }
          }
        }
      }
    }
    if (!h_patch_dsts.empty()) {
      const uint32_t cnt = static_cast<uint32_t>(h_patch_dsts.size());
      if (cnt > patch_cap) {
        if (d_patch_dsts) cudaFree(d_patch_dsts);
        if (d_patch_vals) cudaFree(d_patch_vals);
        const uint32_t ncap = std::max(cnt, patch_cap * 2u + 1024u);
        void* pd = nullptr; void* pv = nullptr;
        if (cudaMalloc(&pd, static_cast<size_t>(ncap) * sizeof(const uint8_t**)) == cudaSuccess &&
            cudaMalloc(&pv, static_cast<size_t>(ncap) * sizeof(const uint8_t*)) == cudaSuccess) {
          d_patch_dsts = static_cast<const uint8_t***>(pd);
          d_patch_vals = static_cast<const uint8_t**>(pv);
          patch_cap = ncap;
        } else {
          if (pd) cudaFree(pd);
          if (pv) cudaFree(pv);
          d_patch_dsts = nullptr;
          d_patch_vals = nullptr;
          patch_cap = 0;
          (void)cudaGetLastError();
        }
      }
      if (d_patch_dsts && d_patch_vals) {
        cudaMemcpyAsync(d_patch_dsts, h_patch_dsts.data(),
                        static_cast<size_t>(cnt) * sizeof(const uint8_t**), cudaMemcpyHostToDevice, lru_st);
        cudaMemcpyAsync(d_patch_vals, h_patch_vals.data(),
                        static_cast<size_t>(cnt) * sizeof(const uint8_t*), cudaMemcpyHostToDevice, lru_st);
        felsic::kernels::launch_mono_moe_apply_ptr_patches(d_patch_dsts, d_patch_vals, cnt, lru_st);
      } else {
        for (uint32_t i = 0; i < cnt; ++i) {
          cudaMemcpyAsync(h_patch_dsts[i], &h_patch_vals[i], sizeof(const uint8_t*), cudaMemcpyHostToDevice, lru_st);
        }
      }
    }
    if (lru_st != st && miss_events[0] != nullptr) {
      cudaEventRecord(miss_events[0], lru_st);
      lru_pending = true;
    }
  }

  void ensure_sq8(const DevMatrix& M_w, cudaStream_t st) noexcept {
    if (M_w.type != 8u || M_w.d_sq8_q || (M_w.cols & 31u) != 0u) return;
    void* pq = nullptr;
    void* pd = nullptr;
    const size_t nq = static_cast<size_t>(M_w.rows) * M_w.cols;
    const size_t nd = static_cast<size_t>(M_w.rows) * (M_w.cols >> 5) * sizeof(uint16_t);
    if (cudaMalloc(&pq, nq) == cudaSuccess && cudaMalloc(&pd, nd) == cudaSuccess) {
      M_w.d_sq8_q = static_cast<int8_t*>(pq);
      M_w.d_sq8_d = static_cast<uint16_t*>(pd);
      sc[0].allocs.push_back(static_cast<uint8_t*>(pq));
      sc[0].allocs.push_back(static_cast<uint8_t*>(pd));
      felsic::kernels::launch_split_repack_q8_0(
          reinterpret_cast<const felsic::kernels::BlockQ8_0*>(M_w.d_ptr),
          M_w.d_sq8_q, M_w.d_sq8_d, M_w.rows, M_w.cols, st);
    } else {
      if (pq) cudaFree(pq);
      if (pd) cudaFree(pd);
      (void)cudaGetLastError();
    }
  }

  bool trunk_sq8_repacked = false;
  void ensure_all_trunk_sq8(cudaStream_t st) noexcept {
    if (trunk_sq8_repacked) return;
    for (uint32_t l = 0; l < Agnes31Config::kTrunkLayers; ++l) {
      const DevLayer& ly = layers[l];
      ensure_sq8(ly.hc_attn_down_inject, st);
      ensure_sq8(ly.hc_attn_up, st);
      ensure_sq8(ly.hc_ffn_down_inject, st);
      ensure_sq8(ly.hc_ffn_up, st);
      if (ly.linear) {
        ensure_sq8(ly.attn_qkv_gate, st);
        ensure_sq8(ly.ssm_beta_alpha, st);
        ensure_sq8(ly.ssm_out, st);
      } else {
        ensure_sq8(ly.attn_q, st);
        ensure_sq8(ly.attn_k, st);
        ensure_sq8(ly.attn_v, st);
        ensure_sq8(ly.attn_output, st);
      }
      ensure_sq8(ly.shexp_gate, st);
      ensure_sq8(ly.shexp_up, st);
      ensure_sq8(ly.shexp_down, st);
    }
    cudaStreamSynchronize(st);
    trunk_sq8_repacked = true;
  }

  // Batched-M prefill (no state backup copies, no 248K LM head, IMMA.16832 Tensor Cores + CSR MoE for M<=64).
  bool prefill_tokens_batch(const int32_t* toks, uint32_t m, uint32_t start_pos,
                            std::string& out_error) noexcept {
    using namespace felsic::kernels;
    if (!toks || m == 0u || m > kMaxPrefillM || split_mode || !mono_zero_sync_enabled ||
        start_pos > max_seq_len || m > max_seq_len - start_pos) {
      out_error = "invalid_prefill_m";
      return false;
    }
    cudaSetDevice(device_index);
    if (!ensure_verify_buffers(out_error)) return false;

    cudaStream_t st = sc[0].stream;
    GpuScratch& S = sc[0];
    if (m >= 16u) {
      ensure_all_trunk_sq8(st);
    }

    if (lru_pending && prefetch_stream != nullptr && miss_events[0] != nullptr) {
      cudaStreamWaitEvent(st, miss_events[0], 0);
      lru_pending = false;
    }
    const bool do_prof = (std::getenv("FELSIC_PROF") != nullptr);
    const auto tp0 = Clock::now();
    if (do_prof) cudaStreamSynchronize(st);
    const auto tp1 = Clock::now();

    for (uint32_t t = 0; t < m; ++t) h_v_pos[t] = start_pos + t;
    cudaMemcpyAsync(d_v_pos, h_v_pos.data(), m * sizeof(uint32_t), cudaMemcpyHostToDevice, st);

    const bool has_ple = (model.has_ple_table() && model.meta().has_ple_meta);
    if (has_ple) {
      for (uint32_t t = 0; t < m; ++t) {
        tok_hist.push_back(toks[t]);
        compute_ple_embedding(start_pos + t);
        std::memcpy(h_ple_batch.data() + static_cast<size_t>(t) * 2048u, h_ple.data(), 2048u * sizeof(float));
      }
      cudaMemcpyAsync(d_ple_in_batch, h_ple_batch.data(), static_cast<size_t>(m) * 2048u * sizeof(float),
                      cudaMemcpyHostToDevice, st);
      for (uint32_t t = 0; t < m; ++t) {
        const float* pin = d_ple_in_batch + static_cast<size_t>(t) * 2048u;
        dispatch_gemv(ple_key.type, ple_key.d_ptr, pin, d_p_ple_k + t * 8192u, ple_key.rows, ple_key.cols, st);
        dispatch_gemv(ple_value.type, ple_value.d_ptr, pin, d_p_ple_v + t * 2048u, ple_value.rows, ple_value.cols, st);
      }
    } else {
      for (uint32_t t = 0; t < m; ++t) tok_hist.push_back(toks[t]);
    }

    const TensorView* embd_tv = model.find_tensor("token_embd.weight");
    if (!embd_tv) { out_error = "missing_token_embd"; return false; }
    h_df2_embd.resize(static_cast<size_t>(m) * 8192u);
    for (uint32_t t = 0; t < m; ++t) {
      const uint64_t safe_id = static_cast<uint64_t>(std::max<int32_t>(0, std::min<int32_t>(toks[t], static_cast<int32_t>(embd_tv->ne1() - 1))));
      float* dst = h_df2_embd.data() + static_cast<size_t>(t) * 8192u;
      dequant_row_generic(*embd_tv, safe_id, dst);
      std::memcpy(dst + 2048u, dst, 2048u * sizeof(float));
      std::memcpy(dst + 4096u, dst, 2048u * sizeof(float));
      std::memcpy(dst + 6144u, dst, 2048u * sizeof(float));
    }
    cudaMemcpyAsync(d_v_H, h_df2_embd.data(), static_cast<size_t>(m) * 8192u * sizeof(float), cudaMemcpyHostToDevice, st);

    auto q8_gemm = [&](const DevMatrix& M_w, const float* d_in, float* d_out) {
      if (M_w.type == 8u) {
        launch_quantize_f32_to_q8_1(d_in, d_v_q8, m, M_w.cols, st);
        if (m >= 16u && (M_w.cols & 31u) == 0u) {
          if (!M_w.d_sq8_q) {
            void* pq = nullptr;
            void* pd = nullptr;
            const size_t nq = static_cast<size_t>(M_w.rows) * M_w.cols;
            const size_t nd = static_cast<size_t>(M_w.rows) * (M_w.cols >> 5) * sizeof(uint16_t);
            if (cudaMalloc(&pq, nq) == cudaSuccess && cudaMalloc(&pd, nd) == cudaSuccess) {
              M_w.d_sq8_q = static_cast<int8_t*>(pq);
              M_w.d_sq8_d = static_cast<uint16_t*>(pd);
              sc[0].allocs.push_back(static_cast<uint8_t*>(pq));
              sc[0].allocs.push_back(static_cast<uint8_t*>(pd));
              launch_split_repack_q8_0(reinterpret_cast<const BlockQ8_0*>(M_w.d_ptr),
                                       M_w.d_sq8_q, M_w.d_sq8_d, M_w.rows, M_w.cols, st);
            } else {
              if (pq) cudaFree(pq);
              if (pd) cudaFree(pd);
              (void)cudaGetLastError();
            }
          }
          if (M_w.d_sq8_q && M_w.d_sq8_d) {
            launch_gemm_split_q8_0_imma(M_w.d_sq8_q, M_w.d_sq8_d, d_v_q8, d_out,
                                        M_w.rows, M_w.cols, m, st);
            return;
          }
        }
        launch_mmvq_q8_0_q8_1(reinterpret_cast<const BlockQ8_0*>(M_w.d_ptr), d_v_q8, d_out, M_w.rows, M_w.cols, m, st);
      } else {
        for (uint32_t t = 0; t < m; ++t) {
          dispatch_gemv(M_w.type, M_w.d_ptr, d_in + t * M_w.cols, d_out + t * M_w.rows, M_w.rows, M_w.cols, st);
        }
      }
    };

    auto launch_prefill_body = [&]() {
      const bool prof_layers = (std::getenv("FELSIC_PROF") != nullptr && m >= 64u && start_pos == 0u);
      cudaEvent_t ev[9] = {};
      if (prof_layers) {
        for (int i = 0; i < 9; ++i) cudaEventCreate(&ev[i]);
      }
      double t_hc = 0, t_seq = 0, t_hc2 = 0, t_sh = 0, t_route = 0, t_pull = 0, t_gu = 0, t_dn = 0;
      auto stamp = [&](int i) { if (prof_layers) cudaEventRecord(ev[i], st); };
      auto flush_layer = [&]() {
        if (!prof_layers) return;
        cudaEventSynchronize(ev[8]);
        float dt = 0;
        cudaEventElapsedTime(&dt, ev[0], ev[1]); t_hc += dt;
        cudaEventElapsedTime(&dt, ev[1], ev[2]); t_seq += dt;
        cudaEventElapsedTime(&dt, ev[2], ev[3]); t_hc2 += dt;
        cudaEventElapsedTime(&dt, ev[3], ev[4]); t_sh += dt;
        cudaEventElapsedTime(&dt, ev[4], ev[5]); t_route += dt;
        cudaEventElapsedTime(&dt, ev[5], ev[6]); t_pull += dt;
        cudaEventElapsedTime(&dt, ev[6], ev[7]); t_gu += dt;
        cudaEventElapsedTime(&dt, ev[7], ev[8]); t_dn += dt;
      };
      for (uint32_t l = 0; l < Agnes31Config::kTrunkLayers; ++l) {
        const DevLayer& ly = layers[l];

        if (l == Agnes31Config::kPleLayerIndex && has_ple) {
          for (uint32_t t = 0; t < m; ++t) {
            launch_ple_mix_dpos_f32(d_v_H + t * 8192u, d_p_ple_k + t * 8192u, d_p_ple_v + t * 2048u,
                                    ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d, d_ple_b_hist,
                                    d_v_pos + t, Agnes31Config::kRmsEps, st);
          }
        }

        stamp(0);
        launch_hc_norm_streams_batch_f32(d_v_H, ly.hc_attn_norm, d_v_N, m, 4u, 2048u, Agnes31Config::kRmsEps, st);
        q8_gemm(ly.hc_attn_down_inject, d_v_N, d_v_down_out);
        launch_hc_low_and_inject_batch_f32(d_v_down_out, d_v_low, d_v_inject, m, 256u, 4u, st);
        q8_gemm(ly.hc_attn_up, d_v_low, d_v_up_out);
        launch_hc_mix_batch_f32(d_v_up_out, d_v_N, d_v_x, m, 4u, 2048u, st);
        if (dflash2.is_loaded() && d_v_taps != nullptr) {
          const auto& tl = dflash2.config().target_layers;
          for (size_t ti = 0; ti < tl.size(); ++ti) {
            if (tl[ti] == l) {
              for (uint32_t t = 0; t < m; ++t) {
                cudaMemcpyAsync(d_v_taps + t * 10240u + ti * 2048u, d_v_x + t * 2048u, 2048u * sizeof(float),
                                cudaMemcpyDeviceToDevice, st);
              }
              break;
            }
          }
        }

        stamp(1);
        if (ly.linear) {
          q8_gemm(ly.attn_qkv_gate, d_v_x, d_v_qkv_gate);
          if (ly.attn_qkv_gate.type == 8u && ly.ssm_beta_alpha.type == 8u && m < 16u) {
            launch_mmvq_q8_0_q8_1(reinterpret_cast<const BlockQ8_0*>(ly.ssm_beta_alpha.d_ptr), d_v_q8, d_v_beta_alpha, 64u, 2048u, m, st);
          } else {
            q8_gemm(ly.ssm_beta_alpha, d_v_x, d_v_beta_alpha);
          }
          launch_gdn_qwen4_prefill_chunked_f32(
              d_v_qkv_gate, d_v_beta_alpha,
              ly.ssm_conv1d, ly.ssm_a, ly.ssm_dt, ly.ssm_norm,
              gdn_conv_states[l], gdn_states[l], d_p_qkv_scratch,
              d_v_attn_out, m, Agnes31Config::kRmsEps, st);
          q8_gemm(ly.ssm_out, d_v_attn_out, d_v_y);
        } else {
          q8_gemm(ly.attn_q, d_v_x, d_v_q_gate);
          if (ly.attn_q.type == 8u && ly.attn_k.type == 8u && ly.attn_v.type == 8u && m < 16u) {
            launch_mmvq_q8_0_q8_1(reinterpret_cast<const BlockQ8_0*>(ly.attn_k.d_ptr), d_v_q8, d_v_kv, 512u, 2048u, m, st);
            launch_mmvq_q8_0_q8_1(reinterpret_cast<const BlockQ8_0*>(ly.attn_v.d_ptr), d_v_q8, d_v_kv + m * 512u, 512u, 2048u, m, st);
          } else if (m >= 16u) {
            q8_gemm(ly.attn_k, d_v_x, d_v_kv);
            q8_gemm(ly.attn_v, d_v_x, d_v_kv + m * 512u);
          } else {
            for (uint32_t t = 0; t < m; ++t) {
              dispatch_gemv(ly.attn_k.type, ly.attn_k.d_ptr, d_v_x + t * 2048u, d_v_kv + t * 512u, 512u, 2048u, st);
              dispatch_gemv(ly.attn_v.type, ly.attn_v.d_ptr, d_v_x + t * 2048u, d_v_kv + m * 512u + t * 512u, 512u, 2048u, st);
            }
          }
          launch_qwen4_attn_prefill_kv(d_v_q_gate, d_v_kv, d_v_kv + m * 512u,
                                       ly.attn_q_norm, ly.attn_k_norm,
                                       kv_k_caches[l], kv_v_caches[l], d_v_attn_out,
                                       d_v_pos, m, kv_alloc_seq, kv_type,
                                       Agnes31Config::kRopeFreqBase, Agnes31Config::kRmsEps, st,
                                       attn_budget);
          q8_gemm(ly.attn_output, d_v_attn_out, d_v_y);
        }

        stamp(2);
        launch_hc_inject_add_and_norm_batch_f32(d_v_H, d_v_inject, d_v_y, ly.hc_ffn_norm, d_v_N, m, 4u, 2048u, Agnes31Config::kRmsEps, st);
        q8_gemm(ly.hc_ffn_down_inject, d_v_N, d_v_down_out);
        launch_hc_low_and_inject_batch_f32(d_v_down_out, d_v_low, d_v_inject, m, 256u, 4u, st);
        q8_gemm(ly.hc_ffn_up, d_v_low, d_v_up_out);
        launch_hc_mix_batch_f32(d_v_up_out, d_v_N, d_v_x, m, 4u, 2048u, st);

        stamp(3);
        q8_gemm(ly.shexp_gate, d_v_x, d_v_ffn_gate);
        if (ly.shexp_gate.type == 8u && ly.shexp_up.type == 8u && m < 16u) {
          launch_mmvq_q8_0_q8_1(reinterpret_cast<const BlockQ8_0*>(ly.shexp_up.d_ptr), d_v_q8, d_v_ffn_up, 512u, 2048u, m, st);
        } else if (m >= 16u) {
          q8_gemm(ly.shexp_up, d_v_x, d_v_ffn_up);
        } else {
          for (uint32_t t = 0; t < m; ++t) {
            dispatch_gemv(ly.shexp_up.type, ly.shexp_up.d_ptr, d_v_x + t * 2048u, d_v_ffn_up + t * 512u, 512u, 2048u, st);
          }
        }
        launch_swiglu_f32(d_v_ffn_gate, d_v_ffn_up, d_v_ffn_act, static_cast<uint64_t>(m) * 512u, st);
        q8_gemm(ly.shexp_down, d_v_ffn_act, d_v_y);

        stamp(4);
        if (ly.router.type == 0u && ly.shexp_gate_inp.type == 0u) {
          launch_qwen4_router_shexp_gate_batch_f32(
              reinterpret_cast<const float*>(ly.router.d_ptr),
              reinterpret_cast<const float*>(ly.shexp_gate_inp.d_ptr),
              d_v_x, d_v_router_logits, d_v_shexp_gate, m, 256u, 2048u, st);
        } else {
          for (uint32_t t = 0; t < m; ++t) {
            const float* xt = d_v_x + t * 2048u;
            dispatch_gemv(ly.router.type, ly.router.d_ptr, xt, d_v_router_logits + t * 256u, 256u, 2048u, st);
            dispatch_gemv(ly.shexp_gate_inp.type, ly.shexp_gate_inp.d_ptr, xt, d_v_shexp_gate + t, 1u, 2048u, st);
            launch_sigmoid_scalar_f32(d_v_shexp_gate + t, st);
          }
        }
        launch_moe_topk_softmax_f32(d_v_router_logits, m, 256u, 8u, d_v_topk_idx, d_v_topk_w, st);
        if (d_bl_counts && d_bl_offsets && d_bl_cursors && d_bl_tokens && d_bl_weights) {
          launch_qwen4_moe_block_list_build(
              d_v_topk_idx, d_v_topk_w, 256u, m, 8u,
              d_bl_counts, d_bl_offsets, d_bl_cursors, d_bl_tokens, d_bl_weights, st);
        }
        if (d_v_topk_log) {
          const uint32_t log_t = std::min(m, kTopkLogMaxTok);
          cudaMemcpyAsync(d_v_topk_log + l * kTopkLogMaxTok * 8u, d_v_topk_idx,
                          log_t * 8u * sizeof(int32_t), cudaMemcpyDeviceToDevice, st);
        }
        launch_mono_moe_route_by_eid_3(
            d_bl_offsets,
            ly.d_res_ptr[0], ly.d_res_ptr[1], ly.d_res_ptr[2],
            ly.gate_exps.d_mapped, ly.up_exps.d_mapped, ly.down_exps.d_mapped,
            d_p_mono_stage[0], d_p_mono_stage[1], d_p_mono_stage[2],
            ly.gate_exps.expert_bytes, ly.up_exps.expert_bytes, ly.down_exps.expert_bytes,
            256u, kPrefillStageSlots, d_p_miss_counter,
            d_p_moe_ptrs_e[0], d_p_moe_ptrs_e[1], d_p_moe_ptrs_e[2],
            d_p_moe_miss_e[0], d_p_moe_miss_e[1], d_p_moe_miss_e[2], st);
        stamp(5);
        launch_mono_moe_pull_zero_copy_3(
            d_p_moe_miss_e[0], d_p_moe_miss_e[1], d_p_moe_miss_e[2],
            d_p_mono_stage[0], d_p_mono_stage[1], d_p_mono_stage[2],
            ly.gate_exps.expert_bytes, ly.up_exps.expert_bytes, ly.down_exps.expert_bytes,
            kPrefillStageSlots, st);
        stamp(6);
        launch_qwen4_grouped_moe_gate_up_swiglu_csr_f32(
            ly.gate_exps.type, d_p_moe_ptrs_e[0],
            ly.up_exps.type, d_p_moe_ptrs_e[1],
            d_bl_offsets, d_bl_tokens, 256u,
            d_v_x, d_v_ffn_act_all, 2048u, 512u, st);
        stamp(7);
        launch_qwen4_grouped_moe_down_sum_csr_f32(
            ly.down_exps.type, d_p_moe_ptrs_e[2],
            d_bl_offsets, d_bl_tokens, d_bl_weights, 256u, m,
            d_v_ffn_act_all, d_v_moe_sum, 2048u, 512u, st);
        launch_hc_inject_add_batch_f32(d_v_H, d_v_inject, d_v_moe_sum, d_v_y, d_v_shexp_gate, m, 4u, 2048u, st);
        stamp(8);
        flush_layer();
      }
      if (prof_layers) {
        std::fprintf(stderr, "[PROF 48L m=%u] hc1=%.1fms seq=%.1fms hc2=%.1fms shexp=%.1fms route=%.1fms pull=%.1fms gu=%.1fms dn=%.1fms\n",
                     m, t_hc, t_seq, t_hc2, t_sh, t_route, t_pull, t_gu, t_dn);
        for (int i = 0; i < 9; ++i) cudaEventDestroy(ev[i]);
      }
    };

    if (m == kMaxPrefillM && !do_prof) {
      if (!prefill_graph_exec || prefill_graph_m != m) {
        if (prefill_graph_exec) {
          cudaGraphExecDestroy(prefill_graph_exec);
          prefill_graph_exec = nullptr;
        }
        prefill_graph_m = 0;
        cudaGraph_t pg = nullptr;
        cudaError_t ce = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
        if (ce == cudaSuccess) {
          launch_prefill_body();
          ce = cudaStreamEndCapture(st, &pg);
        }
        if (ce == cudaSuccess && pg) {
          ce = cudaGraphInstantiate(&prefill_graph_exec, pg, nullptr, nullptr, 0);
        }
        if (pg) cudaGraphDestroy(pg);
        if (ce == cudaSuccess) {
          prefill_graph_m = m;
        } else {
          cudaGetLastError();
          prefill_graph_exec = nullptr;
          launch_prefill_body();
        }
      }
      if (prefill_graph_exec && prefill_graph_m == m) {
        cudaGraphLaunch(prefill_graph_exec, st);
      }
    } else {
      launch_prefill_body();
    }

    if (dflash2.is_loaded() && d_v_taps != nullptr) {
      dflash2.push_context_taps_batch(d_v_taps, m, start_pos, st);
    }
    if (d_v_topk_log) {
      last_topk_log_toks = std::min(m, kTopkLogMaxTok);
      cudaMemcpyAsync(h_v_topk_log.data(), d_v_topk_log,
                      Agnes31Config::kTrunkLayers * kTopkLogMaxTok * 8u * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    }
    const cudaError_t ce = cudaStreamSynchronize(st);
    const auto tp2 = Clock::now();
    if (ce != cudaSuccess) {
      out_error = std::string("prefill_batch_failed:") + cudaGetErrorString(ce);
      return false;
    }
    // Warm the LRU arena asynchronously on prefetch_stream using persistent host staging.
    warm_lru_from_topk_log(st);
    const auto tp3 = Clock::now();
    if (do_prof) {
      const double wait_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
      const double comp_ms = std::chrono::duration<double, std::milli>(tp2 - tp1).count();
      const double warm_ms = std::chrono::duration<double, std::milli>(tp3 - tp2).count();
      std::fprintf(stderr, "[PROF prefill m=%u pos=%u] lru_wait=%.2fms  gpu=%.2fms  warm_cpu=%.2fms\n",
                   m, start_pos, wait_ms, comp_ms, warm_ms);
    }
    return true;
  }

  void rollback_verify_state(uint32_t accepted_count, uint32_t m, uint32_t start_pos) noexcept {
    using namespace felsic::kernels;
    cudaStream_t st = sc[0].stream;
    // Commit accepted_count + 1 tokens (toks[0]..toks[accepted]) — if accepted < m - 1, restore + replay.
    if (accepted_count + 1u >= m) return;
    const uint32_t keep = accepted_count + 1u;
    if (d_ple_b_hist && d_ple_b_bak && d_ple_H_bak) {
      for (uint32_t t = 0; t < keep; ++t) h_v_pos[t] = start_pos + t;
      cudaMemcpyAsync(d_v_pos, h_v_pos.data(), keep * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    }
    auto launch_rb = [&]() {
      if (d_ple_b_hist && d_ple_b_bak && d_ple_H_bak) {
        cudaMemcpyAsync(d_ple_b_hist, d_ple_b_bak, 10u * 8192u * sizeof(float), cudaMemcpyDeviceToDevice, st);
        for (uint32_t t = 0; t < keep; ++t) {
          launch_ple_mix_dpos_f32(d_ple_H_bak + t * 8192u, d_ple_k_bak + t * 8192u, d_ple_v_bak + t * 2048u,
                                  ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d, d_ple_b_hist,
                                  d_v_pos + t, Agnes31Config::kRmsEps, st);
        }
      }
      for (uint32_t l = 0; l < Agnes31Config::kTrunkLayers; ++l) {
        if (!layers[l].linear) continue;
        cudaMemcpyAsync(gdn_conv_states[l], gdn_conv_bak[l], 4u * 8192u * sizeof(float), cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(gdn_states[l], gdn_state_bak[l], 32u * 128u * 128u * sizeof(float), cudaMemcpyDeviceToDevice, st);
        for (uint32_t t = 0; t < keep; ++t) {
          launch_gdn_qwen4_step_f32(gdn_qkv_bak[l] + t * 12288u, gdn_beta_bak[l] + t * 64u,
                                    layers[l].ssm_conv1d, layers[l].ssm_a, layers[l].ssm_dt, layers[l].ssm_norm,
                                    gdn_conv_states[l], gdn_states[l], sc[0].d_qkv_scratch,
                                    d_v_attn_out, Agnes31Config::kRmsEps, st);
        }
      }
    };
    if (accepted_count < kMaxVerifyM) {
      if (!rollback_graph_exec[accepted_count]) {
        cudaGraph_t rg = nullptr;
        cudaError_t ce = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
        if (ce == cudaSuccess) {
          launch_rb();
          ce = cudaStreamEndCapture(st, &rg);
        }
        if (ce == cudaSuccess && rg) {
          ce = cudaGraphInstantiate(&rollback_graph_exec[accepted_count], rg, nullptr, nullptr, 0);
        }
        if (rg) cudaGraphDestroy(rg);
        if (ce != cudaSuccess) {
          cudaGetLastError();
          launch_rb();
          return;
        }
      }
      cudaGraphLaunch(rollback_graph_exec[accepted_count], st);
    } else {
      launch_rb();
    }
  }

  void build_df2_block_embd(int32_t anchor_tok, uint32_t n_drafts) noexcept {
    const TensorView* embd_tv = model.find_tensor("token_embd.weight");
    if (!embd_tv || !d_df2_block_embd) return;
    const uint32_t m = n_drafts + 1u;
    h_df2_embd.resize(static_cast<size_t>(m) * 2048u);
    const uint64_t rows = embd_tv->ne1();
    const uint64_t safe_anchor = static_cast<uint64_t>(std::max<int32_t>(0, std::min<int32_t>(anchor_tok, static_cast<int32_t>(rows - 1))));
    const uint64_t safe_mask = static_cast<uint64_t>(std::max<int32_t>(0, std::min<int32_t>(dflash2.config().mask_token_id, static_cast<int32_t>(rows - 1))));
    dequant_row_generic(*embd_tv, safe_anchor, h_df2_embd.data());
    dequant_row_generic(*embd_tv, safe_mask, h_df2_embd.data() + 2048u);
    for (uint32_t r = 2u; r < m; ++r) {
      std::memcpy(h_df2_embd.data() + static_cast<size_t>(r) * 2048u, h_df2_embd.data() + 2048u, 2048u * sizeof(float));
    }
    cudaMemcpyAsync(d_df2_block_embd, h_df2_embd.data(), static_cast<size_t>(m) * 2048u * sizeof(float),
                    cudaMemcpyHostToDevice, sc[0].stream);
  }

  // Persistent recurrent / KV states (GPU)
  std::vector<float*> gdn_conv_states; // 48 entries (non-null for linear layers)
  std::vector<float*> gdn_states;      // 48 entries
  std::vector<void*> kv_k_caches;      // 48 entries (non-null for full-attn layers, dynamic capacity)
  std::vector<void*> kv_v_caches;      // 48 entries
  felsic::kernels::Qwen4KvType kv_type = felsic::kernels::Qwen4KvType::FP32;
  uint32_t kv_alloc_seq = 0;
  uint32_t attn_budget = 2048;

  bool ensure_kv_capacity(uint32_t needed_seq, std::string& error) noexcept {
    if (needed_seq <= kv_alloc_seq) return true;
    if (needed_seq > max_seq_len) {
      error = "kv_exceeds_max_seq";
      return false;
    }
    uint32_t new_cap = (kv_alloc_seq > 0u) ? kv_alloc_seq : std::min<uint32_t>(max_seq_len, 512u);
    while (new_cap < needed_seq && new_cap < max_seq_len) {
      const uint32_t doubled = (new_cap <= max_seq_len / 2u) ? (new_cap * 2u) : max_seq_len;
      new_cap = std::min<uint32_t>(max_seq_len, doubled);
    }
    if (new_cap < needed_seq) new_cap = needed_seq;

    const uint64_t bpt = felsic::kernels::qwen4_kv_bytes_per_token(kv_type);
    const uint64_t old_bytes = static_cast<uint64_t>(kv_alloc_seq) * bpt;
    const uint64_t new_bytes = static_cast<uint64_t>(new_cap) * bpt;

    // Synchronize active streams before reallocating KV buffers.
    cudaSetDevice(sc[0].device_index);
    if (sc[0].stream) cudaStreamSynchronize(sc[0].stream);
    if (split_mode && sc[1].device_index >= 0) {
      cudaSetDevice(sc[1].device_index);
      if (sc[1].stream) cudaStreamSynchronize(sc[1].stream);
    }

    std::vector<void*> new_k(layers.size(), nullptr);
    std::vector<void*> new_v(layers.size(), nullptr);
    for (size_t l = 0; l < layers.size(); ++l) {
      if (layers[l].linear) continue;
      const int dev = sc[layers[l].gpu_slot].device_index;
      cudaSetDevice(dev);
      void* pk = nullptr;
      void* pv = nullptr;
      if (cudaMalloc(&pk, static_cast<size_t>(new_bytes)) != cudaSuccess || !pk ||
          cudaMalloc(&pv, static_cast<size_t>(new_bytes)) != cudaSuccess || !pv) {
        if (pk) cudaFree(pk);
        if (pv) cudaFree(pv);
        for (size_t j = 0; j < l; ++j) {
          if (new_k[j] || new_v[j]) {
            cudaSetDevice(sc[layers[j].gpu_slot].device_index);
            if (new_k[j]) cudaFree(new_k[j]);
            if (new_v[j]) cudaFree(new_v[j]);
          }
        }
        cudaSetDevice(device_index);
        (void)cudaGetLastError();
        error = "kv_dynamic_grow_oom";
        return false;
      }
      cudaMemset(pk, 0, static_cast<size_t>(new_bytes));
      cudaMemset(pv, 0, static_cast<size_t>(new_bytes));
      if (old_bytes > 0 && kv_k_caches[l] && kv_v_caches[l]) {
        cudaMemcpy(pk, kv_k_caches[l], static_cast<size_t>(old_bytes), cudaMemcpyDeviceToDevice);
        cudaMemcpy(pv, kv_v_caches[l], static_cast<size_t>(old_bytes), cudaMemcpyDeviceToDevice);
      }
      new_k[l] = pk;
      new_v[l] = pv;
    }

    for (size_t l = 0; l < layers.size(); ++l) {
      if (layers[l].linear) continue;
      cudaSetDevice(sc[layers[l].gpu_slot].device_index);
      if (kv_k_caches[l]) cudaFree(kv_k_caches[l]);
      if (kv_v_caches[l]) cudaFree(kv_v_caches[l]);
      kv_k_caches[l] = new_k[l];
      kv_v_caches[l] = new_v[l];
    }

    // Invalidate captured CUDA Graphs because KV cache device pointers changed.
    const int n_slots = split_mode ? 2 : 1;
    for (int s = 0; s < n_slots; ++s) {
      if (sc[s].device_index < 0) continue;
      cudaSetDevice(sc[s].device_index);
      if (sc[s].graph_exec) {
        cudaGraphExecDestroy(sc[s].graph_exec);
        sc[s].graph_exec = nullptr;
      }
      sc[s].graph_captured = false;
    }
    cudaSetDevice(device_index);
    if (verify_graph_exec) {
      cudaGraphExecDestroy(verify_graph_exec);
      verify_graph_exec = nullptr;
    }
    verify_graph_m = 0;
    if (prefill_graph_exec) {
      cudaGraphExecDestroy(prefill_graph_exec);
      prefill_graph_exec = nullptr;
    }
    prefill_graph_m = 0;
    kv_alloc_seq = new_cap;
    return true;
  }
  float* d_ple_b_hist = nullptr;       // [10, 8192]

  // Scratch buffers (GPU) — aliased to sc[0] for minimal diff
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
  float* d_argmax_vals = nullptr;   // [128]
  int32_t* d_argmax_idxs = nullptr; // [128]

  // Reusable staging buffers (indexed by kind: 0=gate, 1=up, 2=down) when expert cache is smaller than 1 expert.
  uint8_t* d_exp_stage[3] = {nullptr, nullptr, nullptr};
  uint64_t exp_stage_bytes[3] = {0, 0, 0};

  // Bounded LRU cache for routed experts on GPU (Track C: contiguous arena + zero cudaFree + async prefetch)
  uint8_t* d_lru_arena = nullptr;
  uint64_t lru_slot_bytes = 0;
  uint32_t lru_slot_count = 0;
  uint32_t lru_next_alloc = 0;
  std::list<ExpertKey> lru_list;
  std::unordered_map<ExpertKey, ExpertCacheEntry, ExpertKeyHash> lru_map;
  cudaStream_t prefetch_stream = nullptr;
  cudaEvent_t miss_events[8] = {nullptr};
  // Track C+: pinned host bounce ring (zero pageable staging stall on PCIe DMA)
  static constexpr uint32_t kPinRingSlots = 32;
  uint8_t* h_pin_slot[kPinRingSlots] = {nullptr};
  uint64_t pin_slot_bytes[kPinRingSlots] = {0};
  cudaEvent_t pin_events[kPinRingSlots] = {nullptr};
  uint32_t pin_next = 0;
  const uint8_t** d_mono_ptrs = nullptr;
  const uint8_t* h_mono_ptrs[24] = {nullptr};
  // Mono-GPU zero-sync GPU-driven MoE buffers (route_split + uint4 zero-copy pull)
  uint8_t* d_mono_stage[3] = {nullptr, nullptr, nullptr};
  uint64_t mono_stage_bytes[3] = {0, 0, 0};
  const uint8_t** d_mono_miss[3] = {nullptr, nullptr, nullptr};
  bool mono_zero_sync_enabled = false;
  uint32_t mono_warmup_tokens = 0;
  uint64_t cache_hits = 0;
  uint64_t cache_misses = 0;
  double accum_gpu0_ms = 0.0;
  double accum_gpu1_ms = 0.0;

  // Host scratch
  std::vector<float> h_embd;
  std::vector<float> h_ple;
  std::vector<int32_t> h_topk_idx;
  std::vector<float> h_topk_w;
  std::vector<int32_t> tok_hist;

  bool upload_raw(const void* src, uint64_t bytes, uint8_t** out_ptr, std::string& error, int slot = 0) {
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
    if (slot == 1 && sc[1].device_index >= 0) sc[1].allocs.push_back(static_cast<uint8_t*>(p));
    else trunk_allocs.push_back(static_cast<uint8_t*>(p));
    *out_ptr = static_cast<uint8_t*>(p);
    return true;
  }

  bool upload_matrix(const std::string& name, DevMatrix& out, uint64_t& total_bytes, std::string& error, int slot = 0) {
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
    if (!upload_raw(tv->data, tv->n_bytes, &ptr, error, slot)) return false;
    out.d_ptr = ptr;
    out.type = tv->ggml_type;
    out.cols = static_cast<uint32_t>(tv->ne0());
    out.rows = static_cast<uint32_t>(tv->ne1());
    total_bytes += tv->n_bytes;
    return true;
  }

  bool upload_f32_vec(const std::string& name, const float** out, uint64_t& total_bytes, std::string& error, int slot = 0) {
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
    if (!upload_raw(src, bytes, &ptr, error, slot)) return false;
    *out = reinterpret_cast<const float*>(ptr);
    total_bytes += bytes;
    return true;
  }

  bool upload_experts_resident(const std::string& name, const HostExperts& he, const uint8_t** d_out,
                               uint64_t& total_bytes, int slot, std::string& error) {
    const TensorView* tv = model.find_tensor(name);
    if (!tv) { error = "missing_tensor:" + name; return false; }
    if (tv->n_bytes < he.expert_bytes * 256ULL) {
      error = "expert_tensor_size_mismatch:" + name;
      return false;
    }
    uint8_t* ptr = nullptr;
    if (!upload_raw(tv->data, tv->n_bytes, &ptr, error, slot)) return false;
    *d_out = ptr;
    total_bytes += tv->n_bytes;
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
    out.total_bytes = tv->n_bytes;
    out.type = tv->ggml_type;
    out.cols = cols;
    out.rows = rows;
    out.expert_bytes = rb * static_cast<uint64_t>(rows);
    if (!split_mode && tv->data && tv->n_bytes > 0) {
      const cudaError_t rerr = cudaHostRegister(
          const_cast<uint8_t*>(tv->data), tv->n_bytes,
          cudaHostRegisterReadOnly | cudaHostRegisterMapped);
      if (rerr == cudaSuccess) {
        out.registered = true;
        void* dptr = nullptr;
        if (cudaHostGetDevicePointer(&dptr, const_cast<uint8_t*>(tv->data), 0) == cudaSuccess) {
          out.d_mapped = static_cast<const uint8_t*>(dptr);
        } else {
          cudaGetLastError();
        }
      } else {
        cudaGetLastError();
      }
    }
    return true;
  }

  // Track C: O(1) contiguous LRU arena slot acquisition (ZERO cudaMalloc/cudaFree during inference!)
  uint8_t* acquire_lru_slot(const ExpertKey& key, uint64_t bytes) noexcept {
    if (d_lru_arena && lru_slot_count > 0 && bytes <= lru_slot_bytes) {
      uint8_t* d_slot = nullptr;
      if (lru_next_alloc < lru_slot_count) {
        d_slot = d_lru_arena + static_cast<size_t>(lru_next_alloc++) * lru_slot_bytes;
      } else if (!lru_list.empty()) {
        const ExpertKey evict_key = lru_list.back();
        lru_list.pop_back();
        auto eit = lru_map.find(evict_key);
        if (eit != lru_map.end()) {
          d_slot = eit->second.d_ptr;
          lru_map.erase(eit);
          if (evict_key.layer < layers.size() && evict_key.kind < 3u && evict_key.expert < 256u) {
            const uint8_t** rtbl = layers[evict_key.layer].d_res_ptr[evict_key.kind];
            if (rtbl) {
              const uint8_t* z = nullptr;
              cudaMemcpyAsync(rtbl + evict_key.expert, &z, sizeof(const uint8_t*), cudaMemcpyHostToDevice, stream);
            }
          }
        }
      }
      if (d_slot) {
        lru_list.push_front(key);
        lru_map[key] = ExpertCacheEntry{d_slot, bytes, lru_list.begin()};
        if (key.layer < layers.size() && key.kind < 3u && key.expert < 256u) {
          const uint8_t** rtbl = layers[key.layer].d_res_ptr[key.kind];
          if (rtbl) {
            const uint8_t* p = d_slot;
            cudaMemcpyAsync(rtbl + key.expert, &p, sizeof(const uint8_t*), cudaMemcpyHostToDevice, stream);
          }
        }
        return d_slot;
      }
    }
    return nullptr;
  }

  const uint8_t* fetch_expert(uint32_t layer, uint32_t expert, uint8_t kind, const HostExperts& he,
                              cudaStream_t copy_stream = nullptr, bool* out_is_miss = nullptr) {
    const uint8_t* h_src = he.base + static_cast<uint64_t>(expert) * he.expert_bytes;
    const uint8_t k = (kind < 3u) ? kind : 0u;
    const cudaStream_t cs = copy_stream ? copy_stream : stream;

    const ExpertKey key{layer, expert, kind};
    auto it = lru_map.find(key);
    if (it != lru_map.end()) {
      ++cache_hits;
      if (out_is_miss) *out_is_miss = false;
      lru_list.splice(lru_list.begin(), lru_list, it->second.lru_it);
      return it->second.d_ptr;
    }
    ++cache_misses;
    if (out_is_miss) *out_is_miss = true;

    // Fast path: pre-allocated contiguous LRU arena (O(1) eviction, zero cudaFree).
    uint8_t* d_slot = acquire_lru_slot(key, he.expert_bytes);
    const bool inserted_in_lru = (d_slot != nullptr);
    if (!d_slot) {
      if (exp_stage_bytes[k] < he.expert_bytes) {
        if (d_exp_stage[k]) cudaFree(d_exp_stage[k]);
        d_exp_stage[k] = nullptr;
        if (cudaMalloc(&d_exp_stage[k], he.expert_bytes) != cudaSuccess) return nullptr;
        exp_stage_bytes[k] = he.expert_bytes;
      }
      d_slot = d_exp_stage[k];
    }

    const uint8_t* h_dma_src = h_src;
    uint32_t pslot = 0;
    bool use_pin = false;
    if (!he.registered) {
      pslot = pin_next;
      pin_next = (pin_next + 1u) % kPinRingSlots;
      if (pin_events[pslot] == nullptr) {
        cudaEventCreateWithFlags(&pin_events[pslot], cudaEventDisableTiming);
      } else {
        cudaEventSynchronize(pin_events[pslot]);
      }
      if (pin_slot_bytes[pslot] < he.expert_bytes) {
        if (h_pin_slot[pslot]) {
          cudaFreeHost(h_pin_slot[pslot]);
          h_pin_slot[pslot] = nullptr;
          pin_slot_bytes[pslot] = 0;
        }
        if (cudaHostAlloc(&h_pin_slot[pslot], he.expert_bytes, cudaHostAllocPortable) == cudaSuccess) {
          pin_slot_bytes[pslot] = he.expert_bytes;
        } else {
          cudaGetLastError();
        }
      }
      if (h_pin_slot[pslot] && pin_slot_bytes[pslot] >= he.expert_bytes) {
        std::memcpy(h_pin_slot[pslot], h_src, static_cast<size_t>(he.expert_bytes));
        h_dma_src = h_pin_slot[pslot];
        use_pin = true;
      }
    }

    if (cudaMemcpyAsync(d_slot, h_dma_src, he.expert_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
      if (inserted_in_lru) {
        auto mit = lru_map.find(key);
        if (mit != lru_map.end()) {
          lru_list.erase(mit->second.lru_it);
          lru_map.erase(mit);
        }
      }
      return nullptr;
    }
    if (use_pin && pin_events[pslot]) {
      cudaEventRecord(pin_events[pslot], cs);
    }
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

  int32_t run_mtp_draft(int32_t token_id, uint32_t pos) noexcept {
    using namespace felsic::kernels;
    if (!mtp_loaded || pos >= max_seq_len) return -1;
    const TensorView* embd_tv = model.find_tensor("token_embd.weight");
    if (!embd_tv) return -1;
    const uint32_t max_vocab = static_cast<uint32_t>(embd_tv->ne1());
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= max_vocab) token_id = 0;

    const auto t0 = Clock::now();
    GpuScratch& S = sc[output_slot];
    cudaStream_t st = S.stream;
    cudaSetDevice(S.device_index);

    // 1. Qwen4 MTP eh_proj: concat(rmsnorm(embd, enorm), mean_s(hc_norm(last_H, hnorm))) -> eh_proj
    dequant_row_generic(*embd_tv, static_cast<uint64_t>(token_id), h_embd.data());
    cudaMemcpyAsync(d_mtp_embd, h_embd.data(), 2048u * sizeof(float), cudaMemcpyHostToDevice, st);
    launch_rmsnorm_f32(d_mtp_embd, mtp_enorm, d_mtp_joined, 1u, 2048u, Agnes31Config::kRmsEps, st);
    launch_hc_norm_streams_f32(S.d_H, mtp_hnorm, S.d_N, 4u, 2048u, Agnes31Config::kRmsEps, st);
    cudaMemsetAsync(d_mtp_joined + 2048u, 0, 2048u * sizeof(float), st);
    for (uint32_t s = 0; s < 4u; ++s) {
      launch_vec_add_scaled_f32(d_mtp_joined + 2048u, S.d_N + s * 2048u, 0.25f, nullptr, 2048u, st);
    }
    dispatch_gemv(mtp_eh_proj.type, mtp_eh_proj.d_ptr, d_mtp_joined, d_mtp_proj, 2048u, 4096u, st);
    for (uint32_t s = 0; s < 4u; ++s) {
      cudaMemcpyAsync(d_mtp_H + s * 2048u, d_mtp_proj, 2048u * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }

    // 2. blk.48 Full-Attention + MoE (IQ2_XXS)
    const DevLayer& ly = mtp_layer;
    launch_hc_norm_streams_f32(d_mtp_H, ly.hc_attn_norm, S.d_N, 4u, 2048u, Agnes31Config::kRmsEps, st);
    dispatch_gemv(ly.hc_attn_down_inject.type, ly.hc_attn_down_inject.d_ptr, S.d_N, S.d_down_out, 260u, 8192u, st);
    launch_hc_low_and_inject_f32(S.d_down_out, S.d_low, S.d_inject, 256u, 4u, st);
    dispatch_gemv(ly.hc_attn_up.type, ly.hc_attn_up.d_ptr, S.d_low, S.d_up_out, 8192u, 256u, st);
    launch_hc_mix_f32(S.d_up_out, S.d_N, S.d_x, 4u, 2048u, st);

    dispatch_gemv(ly.attn_q.type, ly.attn_q.d_ptr, S.d_x, S.d_q_gate, 8192u, 2048u, st);
    dispatch_gemv(ly.attn_k.type, ly.attn_k.d_ptr, S.d_x, S.d_kv, 512u, 2048u, st);
    dispatch_gemv(ly.attn_v.type, ly.attn_v.d_ptr, S.d_x, S.d_kv + 512u, 512u, 2048u, st);
    launch_qwen4_attn_step_f32(S.d_q_gate, S.d_kv, S.d_kv + 512u, ly.attn_q_norm, ly.attn_k_norm,
                               d_mtp_k_cache, d_mtp_v_cache, S.d_attn_out, pos, max_seq_len,
                               Agnes31Config::kRopeFreqBase, Agnes31Config::kRmsEps, st);
    dispatch_gemv(ly.attn_output.type, ly.attn_output.d_ptr, S.d_attn_out, S.d_y, 2048u, 4096u, st);

    launch_hc_inject_add_and_norm_f32(d_mtp_H, S.d_inject, S.d_y, nullptr, nullptr,
                                      ly.hc_ffn_norm, S.d_N, 4u, 2048u, Agnes31Config::kRmsEps, st);
    dispatch_gemv(ly.hc_ffn_down_inject.type, ly.hc_ffn_down_inject.d_ptr, S.d_N, S.d_down_out, 260u, 8192u, st);
    launch_hc_low_and_inject_f32(S.d_down_out, S.d_low, S.d_inject, 256u, 4u, st);
    dispatch_gemv(ly.hc_ffn_up.type, ly.hc_ffn_up.d_ptr, S.d_low, S.d_up_out, 8192u, 256u, st);
    launch_hc_mix_f32(S.d_up_out, S.d_N, S.d_x, 4u, 2048u, st);

    launch_qwen4_moe_front_fused_f32(
        reinterpret_cast<const float*>(ly.router.d_ptr),
        reinterpret_cast<const float*>(ly.shexp_gate_inp.d_ptr),
        ly.shexp_gate.d_ptr, ly.shexp_up.d_ptr,
        S.d_x, S.d_router_logits, S.d_shexp_gate, S.d_ffn_gate, S.d_ffn_up,
        256u, 2048u, 512u, st);
    launch_moe_topk_softmax_f32(S.d_router_logits, 1u, 256u, 8u, S.d_topk_idx, S.d_topk_w, st);
    launch_qwen4_shexp_swiglu_down_f32(ly.shexp_down.d_ptr, S.d_ffn_gate, S.d_ffn_up, S.d_y, 2048u, 512u, st);

    // Routed IQ2_XXS experts (resident in VRAM)
    cudaMemcpyAsync(h_topk_idx.data(), S.d_topk_idx, 8u * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_topk_w.data(), S.d_topk_w, 8u * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    cudaMemsetAsync(S.d_moe_sum, 0, 2048u * sizeof(float), st);
    for (uint32_t k = 0; k < 8u; ++k) {
      const uint32_t eid = static_cast<uint32_t>(std::max(0, std::min(255, h_topk_idx[k])));
      const uint8_t* dg = ly.d_gate_all + static_cast<size_t>(eid) * ly.gate_exps.expert_bytes;
      const uint8_t* du = ly.d_up_all + static_cast<size_t>(eid) * ly.up_exps.expert_bytes;
      const uint8_t* dd = ly.d_down_all + static_cast<size_t>(eid) * ly.down_exps.expert_bytes;
      dispatch_gemv(ly.gate_exps.type, dg, S.d_x, S.d_ffn_gate, 512u, 2048u, st);
      dispatch_gemv(ly.up_exps.type, du, S.d_x, S.d_ffn_up, 512u, 2048u, st);
      launch_swiglu_f32(S.d_ffn_gate, S.d_ffn_up, S.d_ffn_act, 512u, st);
      dispatch_gemv(ly.down_exps.type, dd, S.d_ffn_act, S.d_ffn_out, 2048u, 512u, st);
      launch_vec_add_scaled_f32(S.d_moe_sum, S.d_ffn_out, h_topk_w[k], nullptr, 2048u, st);
    }
    launch_hc_inject_add_f32(d_mtp_H, S.d_inject, S.d_moe_sum, S.d_y, S.d_shexp_gate, 4u, 2048u, st);

    // 3. MTP hc_head + shared output.weight + argmax
    launch_hc_norm_streams_f32(d_mtp_H, mtp_hc_head_norm, S.d_N, 4u, 2048u, Agnes31Config::kRmsEps, st);
    dispatch_gemv(mtp_hc_head_down.type, mtp_hc_head_down.d_ptr, S.d_N, S.d_down_out, 256u, 8192u, st);
    launch_hc_low_and_inject_f32(S.d_down_out, S.d_low, nullptr, 256u, 4u, st);
    dispatch_gemv(mtp_hc_head_up.type, mtp_hc_head_up.d_ptr, S.d_low, S.d_up_out, 8192u, 256u, st);
    launch_hc_mix_f32(S.d_up_out, S.d_N, S.d_x, 4u, 2048u, st);
    dispatch_gemv(output_weight.type, output_weight.d_ptr, S.d_x, d_logits, output_weight.rows, output_weight.cols, st);
    launch_argmax_f32(d_logits, output_weight.rows, d_argmax, st, d_argmax_vals, d_argmax_idxs, 128u);

    int32_t draft_tok = -1;
    cudaMemcpyAsync(&draft_tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    accum_mtp_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return draft_tok;
  }

  void launch_layer_range(uint32_t l_begin, uint32_t l_end, bool include_output, int slot) noexcept {
    using namespace felsic::kernels;
    GpuScratch& S = sc[slot];
    cudaStream_t st = S.stream;
    bool prev_ffn_pending = false;
    bool shexp_async_pending = false;
    const bool allow_shexp_overlap = (!split_mode && slot == 0 && prefetch_stream != nullptr &&
                                      miss_events[0] != nullptr && miss_events[1] != nullptr);
    for (uint32_t l = l_begin; l < l_end; ++l) {
      const DevLayer& ly = layers[l];
      if (l == Agnes31Config::kPleLayerIndex && model.has_ple_table() && model.meta().has_ple_meta) {
        if (prev_ffn_pending) {
          if (shexp_async_pending) {
            cudaStreamWaitEvent(st, miss_events[1], 0);
            shexp_async_pending = false;
          }
          launch_hc_inject_add_f32(S.d_H, S.d_inject, S.d_moe_sum, S.d_y, S.d_shexp_gate, 4u, 2048u, st);
          prev_ffn_pending = false;
        }
        dispatch_gemv(ple_key.type, ple_key.d_ptr, d_ple_in, d_ple_k, ple_key.rows, ple_key.cols, st);
        dispatch_gemv(ple_value.type, ple_value.d_ptr, d_ple_in, d_ple_v, ple_value.rows, ple_value.cols, st);
        launch_ple_mix_dpos_f32(S.d_H, d_ple_k, d_ple_v, ple_norm_key, ple_norm_query, ple_norm_conv,
                                ple_conv1d, d_ple_b_hist, S.d_pos, Agnes31Config::kRmsEps, st);
      }

      if (prev_ffn_pending) {
        if (shexp_async_pending) {
          cudaStreamWaitEvent(st, miss_events[1], 0);
          shexp_async_pending = false;
        }
        launch_hc_inject_add_and_norm_f32(S.d_H, S.d_inject, S.d_moe_sum, S.d_y, S.d_shexp_gate,
                                          ly.hc_attn_norm, S.d_N, 4u, 2048u, Agnes31Config::kRmsEps, st);
        prev_ffn_pending = false;
      } else {
        launch_hc_norm_streams_f32(S.d_H, ly.hc_attn_norm, S.d_N, 4u, 2048u, Agnes31Config::kRmsEps, st);
      }
      if (ly.hc_attn_down_inject.type == 8u && ly.hc_attn_up.type == 8u) {
        launch_qwen4_hc_down_low_inject_q8_f32(ly.hc_attn_down_inject.d_ptr, S.d_N, S.d_low, S.d_inject, 256u, 4u, 8192u, st);
        launch_qwen4_hc_up_mix_q8_f32(ly.hc_attn_up.d_ptr, S.d_low, S.d_N, S.d_x, 4u, 2048u, 256u, st);
      } else {
        dispatch_gemv(ly.hc_attn_down_inject.type, ly.hc_attn_down_inject.d_ptr,
                      S.d_N, S.d_down_out, 260u, 8192u, st);
        launch_hc_low_and_inject_f32(S.d_down_out, S.d_low, S.d_inject, 256u, 4u, st);
        dispatch_gemv(ly.hc_attn_up.type, ly.hc_attn_up.d_ptr,
                      S.d_low, S.d_up_out, 8192u, 256u, st);
        launch_hc_mix_f32(S.d_up_out, S.d_N, S.d_x, 4u, 2048u, st);
      }
      if (slot == 0 && dflash2.is_loaded() && d_df2_taps != nullptr) {
        const auto& tl = dflash2.config().target_layers;
        for (size_t ti = 0; ti < tl.size(); ++ti) {
          if (tl[ti] == l) {
            cudaMemcpyAsync(d_df2_taps + ti * 2048u, S.d_x, 2048u * sizeof(float), cudaMemcpyDeviceToDevice, st);
            break;
          }
        }
      }

      if (ly.linear) {
        if (ly.attn_qkv_gate.type == 8u && ly.ssm_beta_alpha.type == 8u) {
          launch_q8_0_gemv_pair_f32(ly.attn_qkv_gate.d_ptr, 12288u, S.d_qkv_gate,
                                    ly.ssm_beta_alpha.d_ptr, 64u, S.d_beta_alpha,
                                    S.d_x, 2048u, st);
        } else {
          dispatch_gemv(ly.attn_qkv_gate.type, ly.attn_qkv_gate.d_ptr,
                        S.d_x, S.d_qkv_gate, 12288u, 2048u, st);
          dispatch_gemv(ly.ssm_beta_alpha.type, ly.ssm_beta_alpha.d_ptr,
                        S.d_x, S.d_beta_alpha, 64u, 2048u, st);
        }
        launch_gdn_qwen4_step_f32(S.d_qkv_gate, S.d_beta_alpha, ly.ssm_conv1d, ly.ssm_a, ly.ssm_dt,
                                  ly.ssm_norm, gdn_conv_states[l], gdn_states[l], S.d_qkv_scratch,
                                  S.d_attn_out, Agnes31Config::kRmsEps, st);
        dispatch_gemv(ly.ssm_out.type, ly.ssm_out.d_ptr,
                      S.d_attn_out, S.d_y, 2048u, 4096u, st);
      } else {
        if (ly.attn_q.type == 8u && ly.attn_k.type == 8u && ly.attn_v.type == 8u) {
          launch_q8_0_gemv_triple_f32(ly.attn_q.d_ptr, 8192u, S.d_q_gate,
                                      ly.attn_k.d_ptr, 512u, S.d_kv,
                                      ly.attn_v.d_ptr, 512u, S.d_kv + 512u,
                                      S.d_x, 2048u, st);
        } else {
          dispatch_gemv(ly.attn_q.type, ly.attn_q.d_ptr,
                        S.d_x, S.d_q_gate, 8192u, 2048u, st);
          dispatch_gemv(ly.attn_k.type, ly.attn_k.d_ptr,
                        S.d_x, S.d_kv, 512u, 2048u, st);
          dispatch_gemv(ly.attn_v.type, ly.attn_v.d_ptr,
                        S.d_x, S.d_kv + 512u, 512u, 2048u, st);
        }
        launch_qwen4_attn_step_dpos_kv(S.d_q_gate, S.d_kv, S.d_kv + 512u, ly.attn_q_norm, ly.attn_k_norm,
                                       kv_k_caches[l], kv_v_caches[l], S.d_attn_out, S.d_pos, kv_alloc_seq, kv_type,
                                       Agnes31Config::kRopeFreqBase, Agnes31Config::kRmsEps, st, attn_budget);
        dispatch_gemv(ly.attn_output.type, ly.attn_output.d_ptr,
                      S.d_attn_out, S.d_y, 2048u, 4096u, st);
      }

      // Fused inject_add (attn output) + FFN per-stream RMSNorm (saves 1 launch & H round-trip)
      launch_hc_inject_add_and_norm_f32(S.d_H, S.d_inject, S.d_y, nullptr, nullptr,
                                        ly.hc_ffn_norm, S.d_N, 4u, 2048u, Agnes31Config::kRmsEps, st);
      if (ly.hc_ffn_down_inject.type == 8u && ly.hc_ffn_up.type == 8u) {
        launch_qwen4_hc_down_low_inject_q8_f32(ly.hc_ffn_down_inject.d_ptr, S.d_N, S.d_low, S.d_inject, 256u, 4u, 8192u, st);
        launch_qwen4_hc_up_mix_q8_f32(ly.hc_ffn_up.d_ptr, S.d_low, S.d_N, S.d_x, 4u, 2048u, 256u, st);
      } else {
        dispatch_gemv(ly.hc_ffn_down_inject.type, ly.hc_ffn_down_inject.d_ptr,
                      S.d_N, S.d_down_out, 260u, 8192u, st);
        launch_hc_low_and_inject_f32(S.d_down_out, S.d_low, S.d_inject, 256u, 4u, st);
        dispatch_gemv(ly.hc_ffn_up.type, ly.hc_ffn_up.d_ptr,
                      S.d_low, S.d_up_out, 8192u, 256u, st);
        launch_hc_mix_f32(S.d_up_out, S.d_N, S.d_x, 4u, 2048u, st);
      }

      // Fused MoE front: router + shexp_gate_inp(sigmoid) + shexp_gate + shexp_up in ONE launch!
      if (ly.router.type == 0u && ly.shexp_gate_inp.type == 0u &&
          ly.shexp_gate.type == 8u && ly.shexp_up.type == 8u) {
        launch_qwen4_moe_front_fused_f32(
            reinterpret_cast<const float*>(ly.router.d_ptr),
            reinterpret_cast<const float*>(ly.shexp_gate_inp.d_ptr),
            ly.shexp_gate.d_ptr, ly.shexp_up.d_ptr,
            S.d_x, S.d_router_logits, S.d_shexp_gate, S.d_ffn_gate, S.d_ffn_up,
            256u, 2048u, 512u, st);
      } else {
        dispatch_gemv(ly.router.type, ly.router.d_ptr, S.d_x, S.d_router_logits, 256u, 2048u, st);
        dispatch_gemv(ly.shexp_gate_inp.type, ly.shexp_gate_inp.d_ptr, S.d_x, S.d_shexp_gate, 1u, 2048u, st);
        launch_sigmoid_scalar_f32(S.d_shexp_gate, st);
        dispatch_gemv(ly.shexp_gate.type, ly.shexp_gate.d_ptr, S.d_x, S.d_ffn_gate, 512u, 2048u, st);
        dispatch_gemv(ly.shexp_up.type, ly.shexp_up.d_ptr, S.d_x, S.d_ffn_up, 512u, 2048u, st);
      }
      // Overlap shared-expert SwiGLU+down on prefetch_stream with ENTIRE routed MoE branch
      // (topk + route_split_3 + pull_zero_copy_3 + moe_gu + moe_dn) inside the CUDA Graph!
      if (allow_shexp_overlap) {
        cudaEventRecord(miss_events[0], st);
        cudaStreamWaitEvent(prefetch_stream, miss_events[0], 0);
        if (ly.shexp_down.type == 8u) {
          launch_qwen4_shexp_swiglu_down_f32(ly.shexp_down.d_ptr, S.d_ffn_gate, S.d_ffn_up, S.d_y, 2048u, 512u, prefetch_stream);
        } else {
          launch_swiglu_f32(S.d_ffn_gate, S.d_ffn_up, S.d_ffn_act, 512u, prefetch_stream);
          dispatch_gemv(ly.shexp_down.type, ly.shexp_down.d_ptr, S.d_ffn_act, S.d_y, 2048u, 512u, prefetch_stream);
        }
        cudaEventRecord(miss_events[1], prefetch_stream);
        shexp_async_pending = true;
      }
      launch_moe_topk_softmax_f32(S.d_router_logits, 1u, 256u, 8u, S.d_topk_idx, S.d_topk_w, st);

      if (!allow_shexp_overlap) {
        // Fused shared-expert SwiGLU + down projection in ONE launch!
        if (ly.shexp_down.type == 8u) {
          launch_qwen4_shexp_swiglu_down_f32(ly.shexp_down.d_ptr, S.d_ffn_gate, S.d_ffn_up, S.d_y, 2048u, 512u, st);
        } else {
          launch_swiglu_f32(S.d_ffn_gate, S.d_ffn_up, S.d_ffn_act, 512u, st);
          dispatch_gemv(ly.shexp_down.type, ly.shexp_down.d_ptr, S.d_ffn_act, S.d_y, 2048u, 512u, st);
        }
      }

      if (ly.experts_resident) {
        launch_qwen4_grouped_moe_gate_up_swiglu_f32(
            ly.gate_exps.type, ly.d_gate_all, ly.gate_exps.expert_bytes,
            ly.up_exps.type, ly.d_up_all, ly.up_exps.expert_bytes,
            S.d_topk_idx, 256u, 8u, S.d_x, S.d_ffn_act_all, 2048u, 512u, st);
        launch_qwen4_grouped_moe_down_sum_f32(
            ly.down_exps.type, ly.d_down_all, ly.down_exps.expert_bytes,
            S.d_topk_idx, S.d_topk_w, 256u, 8u, S.d_ffn_act_all, S.d_moe_sum, 2048u, 512u, st);
      } else {
        felsic::kernels::launch_mono_moe_route_split_3(
            S.d_topk_idx,
            ly.d_res_ptr[0], ly.d_res_ptr[1], ly.d_res_ptr[2],
            ly.gate_exps.d_mapped, ly.up_exps.d_mapped, ly.down_exps.d_mapped,
            d_mono_stage[0], d_mono_stage[1], d_mono_stage[2],
            ly.gate_exps.expert_bytes, ly.up_exps.expert_bytes, ly.down_exps.expert_bytes,
            256u, 8u, d_mono_ptrs,
            d_mono_miss[0], d_mono_miss[1], d_mono_miss[2], st);
        if (allow_shexp_overlap && miss_events[2] != nullptr && miss_events[3] != nullptr) {
          // True hits // misses overlap inside the CUDA Graph:
          //   prefetch_stream: shexp_swiglu_down (already queued!) -> gate_up HITS (VRAM)
          //   st:              pull_zero_copy_3 (PCIe DMA)         -> gate_up MISSES (staging)
          cudaEventRecord(miss_events[2], st);
          cudaStreamWaitEvent(prefetch_stream, miss_events[2], 0);
          launch_qwen4_grouped_moe_gate_up_swiglu_indirect_f32(
              ly.gate_exps.type, d_mono_ptrs,
              ly.up_exps.type, d_mono_ptrs + 8u,
              8u, S.d_x, S.d_ffn_act_all, 2048u, 512u, prefetch_stream,
              d_mono_miss[0], d_mono_miss[1], 1);
          cudaEventRecord(miss_events[3], prefetch_stream);
          felsic::kernels::launch_mono_moe_pull_zero_copy_3(
              d_mono_miss[0], d_mono_miss[1], d_mono_miss[2],
              d_mono_stage[0], d_mono_stage[1], d_mono_stage[2],
              ly.gate_exps.expert_bytes, ly.up_exps.expert_bytes, ly.down_exps.expert_bytes,
              8u, st);
          launch_qwen4_grouped_moe_gate_up_swiglu_indirect_f32(
              ly.gate_exps.type, d_mono_ptrs,
              ly.up_exps.type, d_mono_ptrs + 8u,
              8u, S.d_x, S.d_ffn_act_all, 2048u, 512u, st,
              d_mono_miss[0], d_mono_miss[1], 2);
          cudaStreamWaitEvent(st, miss_events[3], 0);
          // shexp_swiglu_down is ordered before gate_up HITS on prefetch_stream,
          // so waiting on miss_events[3] also guarantees S.d_y is complete!
          shexp_async_pending = false;
        } else {
          felsic::kernels::launch_mono_moe_pull_zero_copy_3(
              d_mono_miss[0], d_mono_miss[1], d_mono_miss[2],
              d_mono_stage[0], d_mono_stage[1], d_mono_stage[2],
              ly.gate_exps.expert_bytes, ly.up_exps.expert_bytes, ly.down_exps.expert_bytes,
              8u, st);
          launch_qwen4_grouped_moe_gate_up_swiglu_indirect_f32(
              ly.gate_exps.type, d_mono_ptrs,
              ly.up_exps.type, d_mono_ptrs + 8u,
              8u, S.d_x, S.d_ffn_act_all, 2048u, 512u, st);
        }
        launch_qwen4_grouped_moe_down_sum_indirect_f32(
            ly.down_exps.type, d_mono_ptrs + 16u,
            S.d_topk_w, 8u, S.d_ffn_act_all, S.d_moe_sum, 2048u, 512u, st);
      }

      prev_ffn_pending = true;
    }

    if (include_output) {
      if (prev_ffn_pending) {
        if (shexp_async_pending) {
          cudaStreamWaitEvent(st, miss_events[1], 0);
          shexp_async_pending = false;
        }
        launch_hc_inject_add_and_norm_f32(S.d_H, S.d_inject, S.d_moe_sum, S.d_y, S.d_shexp_gate,
                                          output_hc_norm, S.d_N, 4u, 2048u, Agnes31Config::kRmsEps, st);
      } else {
        launch_hc_norm_streams_f32(S.d_H, output_hc_norm, S.d_N, 4u, 2048u, Agnes31Config::kRmsEps, st);
      }
      if (output_hc_down.type == 8u && output_hc_up.type == 8u) {
        launch_qwen4_hc_down_low_inject_q8_f32(output_hc_down.d_ptr, S.d_N, S.d_low, nullptr, 256u, 4u, 8192u, st);
        launch_qwen4_hc_up_mix_q8_f32(output_hc_up.d_ptr, S.d_low, S.d_N, S.d_x, 4u, 2048u, 256u, st);
      } else {
        dispatch_gemv(output_hc_down.type, output_hc_down.d_ptr,
                      S.d_N, S.d_down_out, 256u, 8192u, st);
        launch_hc_low_and_inject_f32(S.d_down_out, S.d_low, nullptr, 256u, 4u, st);
        dispatch_gemv(output_hc_up.type, output_hc_up.d_ptr,
                      S.d_low, S.d_up_out, 8192u, 256u, st);
        launch_hc_mix_f32(S.d_up_out, S.d_N, S.d_x, 4u, 2048u, st);
      }
      dispatch_gemv(output_weight.type, output_weight.d_ptr,
                    S.d_x, d_logits, output_weight.rows, output_weight.cols, st);
      launch_argmax_f32(d_logits, output_weight.rows, d_argmax, st, d_argmax_vals, d_argmax_idxs, 128u);
    } else if (prev_ffn_pending) {
      if (shexp_async_pending) {
        cudaStreamWaitEvent(st, miss_events[1], 0);
        shexp_async_pending = false;
      }
      launch_hc_inject_add_f32(S.d_H, S.d_inject, S.d_moe_sum, S.d_y, S.d_shexp_gate, 4u, 2048u, st);
    }
  }

  int32_t forward_token_split_graph(int32_t token_id, uint32_t pos, std::string& out_error) {
    const TensorView* embd_tv = model.find_tensor("token_embd.weight");
    const uint32_t meta_vocab = static_cast<uint32_t>(model.meta().tokens.size());
    const uint32_t max_vocab = (meta_vocab > 0)
        ? std::min(meta_vocab, static_cast<uint32_t>(embd_tv->ne1()))
        : static_cast<uint32_t>(embd_tv->ne1());
    if (token_id < 0 || (max_vocab > 0 && static_cast<uint32_t>(token_id) >= max_vocab)) token_id = 0;

    if (tok_hist.size() <= pos) tok_hist.resize(pos + 1, model.meta().ple_eos_token_id);
    tok_hist[pos] = token_id;

    // 1. CPU embedding + PLE lookup (0 VRAM)
    dequant_row_generic(*embd_tv, static_cast<uint64_t>(token_id), h_embd.data());
    if (model.has_ple_table() && model.meta().has_ple_meta) {
      compute_ple_embedding(pos);
    }

    const auto tg0 = Clock::now();
    cudaSetDevice(sc[0].device_index);
    for (uint32_t s = 0; s < 4u; ++s) {
      cudaMemcpyAsync(sc[0].d_H + s * 2048u, h_embd.data(), 2048u * sizeof(float), cudaMemcpyHostToDevice, sc[0].stream);
    }
    if (model.has_ple_table() && model.meta().has_ple_meta) {
      cudaMemcpyAsync(d_ple_in, h_ple.data(), 2048u * sizeof(float), cudaMemcpyHostToDevice, sc[0].stream);
    }
    cudaMemcpyAsync(sc[0].d_pos, &pos, sizeof(uint32_t), cudaMemcpyHostToDevice, sc[0].stream);

    if (!sc[0].graph_captured) {
      cudaGraph_t g0 = nullptr;
      cudaError_t ce = cudaStreamBeginCapture(sc[0].stream, cudaStreamCaptureModeThreadLocal);
      if (ce == cudaSuccess) {
        launch_layer_range(0, split_layer, false, 0);
        ce = cudaStreamEndCapture(sc[0].stream, &g0);
      }
      if (ce == cudaSuccess && g0) {
        ce = cudaGraphInstantiate(&sc[0].graph_exec, g0, nullptr, nullptr, 0);
      }
      if (g0) {
        cudaGraphDestroy(g0);
        g0 = nullptr;
      }
      if (ce != cudaSuccess) {
        out_error = std::string("graph0_capture_failed:") + cudaGetErrorString(ce);
        return -1;
      }
      sc[0].graph_captured = true;
    }
    cudaError_t ce0 = cudaGraphLaunch(sc[0].graph_exec, sc[0].stream);
    if (ce0 == cudaSuccess) ce0 = cudaStreamSynchronize(sc[0].stream);
    accum_gpu0_ms += std::chrono::duration<double, std::milli>(Clock::now() - tg0).count();
    if (ce0 != cudaSuccess) {
      out_error = std::string("graph0_exec_failed:") + cudaGetErrorString(ce0);
      return -1;
    }

    // 2. Single 32 KiB residual relay GPU 0 -> GPU 1
    ce0 = cudaMemcpy(h_relay.data(), sc[0].d_H, 8192u * sizeof(float), cudaMemcpyDeviceToHost);
    if (ce0 == cudaSuccess) ce0 = cudaSetDevice(sc[1].device_index);
    if (ce0 != cudaSuccess) {
      out_error = std::string("split_relay_error:") + cudaGetErrorString(ce0);
      return -1;
    }

    const auto tg1 = Clock::now();
    cudaMemcpyAsync(sc[1].d_H, h_relay.data(), 8192u * sizeof(float), cudaMemcpyHostToDevice, sc[1].stream);
    cudaMemcpyAsync(sc[1].d_pos, &pos, sizeof(uint32_t), cudaMemcpyHostToDevice, sc[1].stream);

    if (!sc[1].graph_captured) {
      cudaGraph_t g1 = nullptr;
      cudaError_t ce = cudaStreamBeginCapture(sc[1].stream, cudaStreamCaptureModeThreadLocal);
      if (ce == cudaSuccess) {
        launch_layer_range(split_layer, Agnes31Config::kTrunkLayers, true, 1);
        ce = cudaStreamEndCapture(sc[1].stream, &g1);
      }
      if (ce == cudaSuccess && g1) {
        ce = cudaGraphInstantiate(&sc[1].graph_exec, g1, nullptr, nullptr, 0);
      }
      if (g1) {
        cudaGraphDestroy(g1);
        g1 = nullptr;
      }
      if (ce != cudaSuccess) {
        out_error = std::string("graph1_capture_failed:") + cudaGetErrorString(ce);
        return -1;
      }
      sc[1].graph_captured = true;
    }
    cudaError_t ce1 = cudaGraphLaunch(sc[1].graph_exec, sc[1].stream);

    int32_t next_tok = static_cast<int32_t>(model.meta().eos_token_id);
    if (ce1 == cudaSuccess) ce1 = cudaMemcpyAsync(&next_tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, sc[1].stream);
    if (ce1 == cudaSuccess) ce1 = cudaStreamSynchronize(sc[1].stream);
    accum_gpu1_ms += std::chrono::duration<double, std::milli>(Clock::now() - tg1).count();
    if (ce1 != cudaSuccess) {
      out_error = std::string("graph1_exec_failed:") + cudaGetErrorString(ce1);
      return -1;
    }
    return next_tok;
  }

  int32_t forward_token(int32_t token_id, uint32_t pos, std::string& out_error) {
    if (split_mode) {
      return forward_token_split_graph(token_id, pos, out_error);
    }
    using namespace felsic::kernels;
    cudaSetDevice(device_index);
    if (lru_pending && prefetch_stream != nullptr && miss_events[0] != nullptr) {
      cudaStreamWaitEvent(sc[0].stream, miss_events[0], 0);
      lru_pending = false;
    }
    if (token_id < 0) token_id = 0;
    const TensorView* embd_tv = model.find_tensor("token_embd.weight");
    const uint32_t meta_vocab = static_cast<uint32_t>(model.meta().tokens.size());
    const uint32_t max_vocab = (meta_vocab > 0)
        ? std::min(meta_vocab, static_cast<uint32_t>(embd_tv->ne1()))
        : static_cast<uint32_t>(embd_tv->ne1());
    if (max_vocab > 0 && static_cast<uint32_t>(token_id) >= max_vocab) token_id = 0;

    if (tok_hist.size() <= pos) tok_hist.resize(pos + 1, model.meta().ple_eos_token_id);
    tok_hist[pos] = token_id;

    // 1. Token embedding lookup on CPU (0 VRAM!) -> broadcast to 4 residual streams H[4, 2048] on GPU 0.
    cudaSetDevice(device_index);
    dequant_row_generic(*embd_tv, static_cast<uint64_t>(token_id), h_embd.data());
    for (uint32_t s = 0; s < 4u; ++s) {
      cudaMemcpyAsync(sc[0].d_H + s * 2048u, h_embd.data(), 2048u * sizeof(float), cudaMemcpyHostToDevice, sc[0].stream);
    }

    // Fast path: once mono-GPU LRU arena is full, capture & replay ALL 48 layers in ONE CUDA Graph!
    if (!split_mode && mono_zero_sync_enabled && lru_slot_count > 0 && lru_next_alloc >= lru_slot_count) {
      const auto tmg = Clock::now();
      if (model.has_ple_table() && model.meta().has_ple_meta) {
        compute_ple_embedding(pos);
        cudaMemcpyAsync(d_ple_in, h_ple.data(), 2048u * sizeof(float), cudaMemcpyHostToDevice, sc[0].stream);
      }
      cudaMemcpyAsync(sc[0].d_pos, &pos, sizeof(uint32_t), cudaMemcpyHostToDevice, sc[0].stream);
      if (!sc[0].graph_captured) {
        cudaGraph_t g0 = nullptr;
        cudaError_t ce = cudaStreamBeginCapture(sc[0].stream, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) {
          launch_layer_range(0, Agnes31Config::kTrunkLayers, true, 0);
          ce = cudaStreamEndCapture(sc[0].stream, &g0);
        }
        if (ce == cudaSuccess && g0) {
          ce = cudaGraphInstantiate(&sc[0].graph_exec, g0, nullptr, nullptr, 0);
        }
        if (g0) {
          cudaGraphDestroy(g0);
          g0 = nullptr;
        }
        if (ce == cudaSuccess) {
          sc[0].graph_captured = true;
        } else {
          cudaGetLastError();
        }
      }
      if (sc[0].graph_captured) {
        cudaError_t ce = cudaGraphLaunch(sc[0].graph_exec, sc[0].stream);
        int32_t next_tok = 0;
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(&next_tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, sc[0].stream);
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(sc[0].stream);
        accum_gpu0_ms += std::chrono::duration<double, std::milli>(Clock::now() - tmg).count();
        if (ce == cudaSuccess) return next_tok;
        out_error = std::string("mono_graph_exec_failed:") + cudaGetErrorString(ce);
        return -1;
      }
    }

    int cur_slot = 0;
    const auto tg0 = Clock::now();
    auto tg1_start = tg0;
    // 2. 48 trunk layers
    for (uint32_t l = 0; l < Agnes31Config::kTrunkLayers; ++l) {
      const DevLayer& ly = layers[l];
      if (ly.gpu_slot != cur_slot) {
        // Single 32 KiB residual stream handoff GPU 0 -> GPU 1!
        const int next_slot = ly.gpu_slot;
        cudaError_t ce = cudaStreamSynchronize(sc[cur_slot].stream);
        accum_gpu0_ms += std::chrono::duration<double, std::milli>(Clock::now() - tg0).count();
        if (ce == cudaSuccess) {
          ce = cudaMemcpy(h_relay.data(), sc[cur_slot].d_H, 8192u * sizeof(float), cudaMemcpyDeviceToHost);
        }
        if (ce == cudaSuccess) {
          ce = cudaSetDevice(sc[next_slot].device_index);
        }
        tg1_start = Clock::now();
        if (ce == cudaSuccess) {
          ce = cudaMemcpyAsync(sc[next_slot].d_H, h_relay.data(), 8192u * sizeof(float), cudaMemcpyHostToDevice, sc[next_slot].stream);
        }
        if (ce != cudaSuccess) {
          out_error = std::string("split_relay_error:") + cudaGetErrorString(ce);
          return -1;
        }
        cur_slot = next_slot;
      }
      GpuScratch& S = sc[cur_slot];
      cudaStream_t st = S.stream;

      // PLE N-gram injection at front of blk.1 (always on slot 0)
      if (l == Agnes31Config::kPleLayerIndex && model.has_ple_table() && model.meta().has_ple_meta) {
        compute_ple_embedding(pos);
        cudaMemcpyAsync(d_ple_in, h_ple.data(), 2048u * sizeof(float), cudaMemcpyHostToDevice, st);
        dispatch_gemv(ple_key.type, ple_key.d_ptr, d_ple_in, d_ple_k, ple_key.rows, ple_key.cols, st);
        dispatch_gemv(ple_value.type, ple_value.d_ptr, d_ple_in, d_ple_v, ple_value.rows, ple_value.cols, st);
        launch_ple_mix_f32(S.d_H, d_ple_k, d_ple_v, ple_norm_key, ple_norm_query, ple_norm_conv,
                           ple_conv1d, d_ple_b_hist, pos, Agnes31Config::kRmsEps, st);
      }

      // --- Attention HC read ---
      launch_hc_norm_streams_f32(S.d_H, ly.hc_attn_norm, S.d_N, 4u, 2048u, Agnes31Config::kRmsEps, st);
      if (ly.hc_attn_down_inject.type == 8u && ly.hc_attn_up.type == 8u) {
        launch_qwen4_hc_down_low_inject_q8_f32(ly.hc_attn_down_inject.d_ptr, S.d_N, S.d_low, S.d_inject, 256u, 4u, 8192u, st);
        launch_qwen4_hc_up_mix_q8_f32(ly.hc_attn_up.d_ptr, S.d_low, S.d_N, S.d_x, 4u, 2048u, 256u, st);
      } else {
        dispatch_gemv(ly.hc_attn_down_inject.type, ly.hc_attn_down_inject.d_ptr,
                      S.d_N, S.d_down_out, 260u, 8192u, st);
        launch_hc_low_and_inject_f32(S.d_down_out, S.d_low, S.d_inject, 256u, 4u, st);
        dispatch_gemv(ly.hc_attn_up.type, ly.hc_attn_up.d_ptr,
                      S.d_low, S.d_up_out, 8192u, 256u, st);
        launch_hc_mix_f32(S.d_up_out, S.d_N, S.d_x, 4u, 2048u, st);
      }
      if (cur_slot == 0 && dflash2.is_loaded() && d_df2_taps != nullptr) {
        const auto& tl = dflash2.config().target_layers;
        for (size_t ti = 0; ti < tl.size(); ++ti) {
          if (tl[ti] == l) {
            cudaMemcpyAsync(d_df2_taps + ti * 2048u, S.d_x, 2048u * sizeof(float), cudaMemcpyDeviceToDevice, st);
            break;
          }
        }
      }

      // --- Attention / GDN block ---
      if (ly.linear) {
        if (ly.attn_qkv_gate.type == 8u && ly.ssm_beta_alpha.type == 8u) {
          launch_q8_0_gemv_pair_f32(ly.attn_qkv_gate.d_ptr, 12288u, S.d_qkv_gate,
                                    ly.ssm_beta_alpha.d_ptr, 64u, S.d_beta_alpha,
                                    S.d_x, 2048u, st);
        } else {
          dispatch_gemv(ly.attn_qkv_gate.type, ly.attn_qkv_gate.d_ptr,
                        S.d_x, S.d_qkv_gate, 12288u, 2048u, st);
          dispatch_gemv(ly.ssm_beta_alpha.type, ly.ssm_beta_alpha.d_ptr,
                        S.d_x, S.d_beta_alpha, 64u, 2048u, st);
        }
        launch_gdn_qwen4_step_f32(S.d_qkv_gate, S.d_beta_alpha, ly.ssm_conv1d, ly.ssm_a, ly.ssm_dt,
                                  ly.ssm_norm, gdn_conv_states[l], gdn_states[l], S.d_qkv_scratch,
                                  S.d_attn_out, Agnes31Config::kRmsEps, st);
        dispatch_gemv(ly.ssm_out.type, ly.ssm_out.d_ptr,
                      S.d_attn_out, S.d_y, 2048u, 4096u, st);
      } else {
        if (ly.attn_q.type == 8u && ly.attn_k.type == 8u && ly.attn_v.type == 8u) {
          launch_q8_0_gemv_triple_f32(ly.attn_q.d_ptr, 8192u, S.d_q_gate,
                                      ly.attn_k.d_ptr, 512u, S.d_kv,
                                      ly.attn_v.d_ptr, 512u, S.d_kv + 512u,
                                      S.d_x, 2048u, st);
        } else {
          dispatch_gemv(ly.attn_q.type, ly.attn_q.d_ptr,
                        S.d_x, S.d_q_gate, 8192u, 2048u, st);
          dispatch_gemv(ly.attn_k.type, ly.attn_k.d_ptr,
                        S.d_x, S.d_kv, 512u, 2048u, st);
          dispatch_gemv(ly.attn_v.type, ly.attn_v.d_ptr,
                        S.d_x, S.d_kv + 512u, 512u, 2048u, st);
        }
        launch_qwen4_attn_step_kv(S.d_q_gate, S.d_kv, S.d_kv + 512u, ly.attn_q_norm, ly.attn_k_norm,
                                  kv_k_caches[l], kv_v_caches[l], S.d_attn_out, pos, kv_alloc_seq, kv_type,
                                  Agnes31Config::kRopeFreqBase, Agnes31Config::kRmsEps, st, attn_budget);
        dispatch_gemv(ly.attn_output.type, ly.attn_output.d_ptr,
                      S.d_attn_out, S.d_y, 2048u, 4096u, st);
      }

      // Inject attention output + FFN per-stream RMSNorm (fused!)
      launch_hc_inject_add_and_norm_f32(S.d_H, S.d_inject, S.d_y, nullptr, nullptr,
                                        ly.hc_ffn_norm, S.d_N, 4u, 2048u, Agnes31Config::kRmsEps, st);
      if (ly.hc_ffn_down_inject.type == 8u && ly.hc_ffn_up.type == 8u) {
        launch_qwen4_hc_down_low_inject_q8_f32(ly.hc_ffn_down_inject.d_ptr, S.d_N, S.d_low, S.d_inject, 256u, 4u, 8192u, st);
        launch_qwen4_hc_up_mix_q8_f32(ly.hc_ffn_up.d_ptr, S.d_low, S.d_N, S.d_x, 4u, 2048u, 256u, st);
      } else {
        dispatch_gemv(ly.hc_ffn_down_inject.type, ly.hc_ffn_down_inject.d_ptr,
                      S.d_N, S.d_down_out, 260u, 8192u, st);
        launch_hc_low_and_inject_f32(S.d_down_out, S.d_low, S.d_inject, 256u, 4u, st);
        dispatch_gemv(ly.hc_ffn_up.type, ly.hc_ffn_up.d_ptr,
                      S.d_low, S.d_up_out, 8192u, 256u, st);
        launch_hc_mix_f32(S.d_up_out, S.d_N, S.d_x, 4u, 2048u, st);
      }

      // Fused MoE front + topk_softmax
      if (ly.router.type == 0u && ly.shexp_gate_inp.type == 0u &&
          ly.shexp_gate.type == 8u && ly.shexp_up.type == 8u) {
        launch_qwen4_moe_front_fused_f32(
            reinterpret_cast<const float*>(ly.router.d_ptr),
            reinterpret_cast<const float*>(ly.shexp_gate_inp.d_ptr),
            ly.shexp_gate.d_ptr, ly.shexp_up.d_ptr,
            S.d_x, S.d_router_logits, S.d_shexp_gate, S.d_ffn_gate, S.d_ffn_up,
            256u, 2048u, 512u, st);
      } else {
        dispatch_gemv(ly.router.type, ly.router.d_ptr, S.d_x, S.d_router_logits, 256u, 2048u, st);
        dispatch_gemv(ly.shexp_gate_inp.type, ly.shexp_gate_inp.d_ptr, S.d_x, S.d_shexp_gate, 1u, 2048u, st);
        launch_sigmoid_scalar_f32(S.d_shexp_gate, st);
        dispatch_gemv(ly.shexp_gate.type, ly.shexp_gate.d_ptr, S.d_x, S.d_ffn_gate, 512u, 2048u, st);
        dispatch_gemv(ly.shexp_up.type, ly.shexp_up.d_ptr, S.d_x, S.d_ffn_up, 512u, 2048u, st);
      }
      launch_moe_topk_softmax_f32(S.d_router_logits, 1u, 256u, 8u, S.d_topk_idx, S.d_topk_w, st);

      // Kick off shared expert SwiGLU + down in parallel with topk D2H (when non-resident)
      if (!ly.experts_resident) {
        cudaMemcpyAsync(h_topk_idx.data(), S.d_topk_idx, 8u * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(h_topk_w.data(), S.d_topk_w, 8u * sizeof(float), cudaMemcpyDeviceToHost, st);
      }
      if (ly.shexp_down.type == 8u) {
        launch_qwen4_shexp_swiglu_down_f32(ly.shexp_down.d_ptr, S.d_ffn_gate, S.d_ffn_up, S.d_y, 2048u, 512u, st);
      } else {
        launch_swiglu_f32(S.d_ffn_gate, S.d_ffn_up, S.d_ffn_act, 512u, st);
        dispatch_gemv(ly.shexp_down.type, ly.shexp_down.d_ptr, S.d_ffn_act, S.d_y, 2048u, 512u, st);
      }

      // Routed experts (top-8): LES 2.0 async pinned prefetch overlapping cache hits!
      if (ly.experts_resident) {
        launch_qwen4_grouped_moe_gate_up_swiglu_f32(
            ly.gate_exps.type, ly.d_gate_all, ly.gate_exps.expert_bytes,
            ly.up_exps.type, ly.d_up_all, ly.up_exps.expert_bytes,
            S.d_topk_idx, 256u, 8u, S.d_x, S.d_ffn_act_all, 2048u, 512u, st);
        launch_qwen4_grouped_moe_down_sum_f32(
            ly.down_exps.type, ly.d_down_all, ly.down_exps.expert_bytes,
            S.d_topk_idx, S.d_topk_w, 256u, 8u, S.d_ffn_act_all, S.d_moe_sum, 2048u, 512u, st);
      } else if (mono_zero_sync_enabled && lru_slot_count > 0 && lru_next_alloc >= lru_slot_count &&
                 ly.d_res_ptr[0] && ly.d_res_ptr[1] && ly.d_res_ptr[2] &&
                 ly.gate_exps.d_mapped && ly.up_exps.d_mapped && ly.down_exps.d_mapped &&
                 d_mono_ptrs && d_mono_stage[0] && d_mono_stage[1] && d_mono_stage[2] &&
                 d_mono_miss[0] && d_mono_miss[1] && d_mono_miss[2] && S.d_ffn_act_all) {
        // 100% GPU-driven zero-sync mono-GPU path: 1 fused route_split_3 + 1 fused pull_zero_copy_3 + 2 indirect MoE launches!
        felsic::kernels::launch_mono_moe_route_split_3(
            S.d_topk_idx,
            ly.d_res_ptr[0], ly.d_res_ptr[1], ly.d_res_ptr[2],
            ly.gate_exps.d_mapped, ly.up_exps.d_mapped, ly.down_exps.d_mapped,
            d_mono_stage[0], d_mono_stage[1], d_mono_stage[2],
            ly.gate_exps.expert_bytes, ly.up_exps.expert_bytes, ly.down_exps.expert_bytes,
            256u, 8u, d_mono_ptrs,
            d_mono_miss[0], d_mono_miss[1], d_mono_miss[2], st);
        felsic::kernels::launch_mono_moe_pull_zero_copy_3(
            d_mono_miss[0], d_mono_miss[1], d_mono_miss[2],
            d_mono_stage[0], d_mono_stage[1], d_mono_stage[2],
            ly.gate_exps.expert_bytes, ly.up_exps.expert_bytes, ly.down_exps.expert_bytes,
            8u, st);
        launch_qwen4_grouped_moe_gate_up_swiglu_indirect_f32(
            ly.gate_exps.type, d_mono_ptrs,
            ly.up_exps.type, d_mono_ptrs + 8u,
            8u, S.d_x, S.d_ffn_act_all, 2048u, 512u, st);
        launch_qwen4_grouped_moe_down_sum_indirect_f32(
            ly.down_exps.type, d_mono_ptrs + 16u,
            S.d_topk_w, 8u, S.d_ffn_act_all, S.d_moe_sum, 2048u, 512u, st);
      } else {
        cudaStreamSynchronize(st);
        cudaMemsetAsync(S.d_moe_sum, 0, 2048u * sizeof(float), st);

        const bool use_two_phase = (d_lru_arena != nullptr && lru_slot_count >= 24u &&
                                    ly.gate_exps.expert_bytes <= lru_slot_bytes &&
                                    ly.up_exps.expert_bytes <= lru_slot_bytes &&
                                    ly.down_exps.expert_bytes <= lru_slot_bytes);
        if (use_two_phase) {
          const bool use_async = (prefetch_stream != nullptr);
          const uint8_t* d_g[8] = {nullptr};
          const uint8_t* d_u[8] = {nullptr};
          const uint8_t* d_d[8] = {nullptr};
          bool is_miss[8] = {false};

          // Phase 1: resolve all hits immediately, enqueue all misses on prefetch_stream!
          for (uint32_t k = 0; k < 8u; ++k) {
            const uint32_t eid = static_cast<uint32_t>(std::max(0, std::min(255, h_topk_idx[k])));
            bool mg = false, mu = false, md = false;
            const cudaStream_t cs = use_async ? prefetch_stream : st;
            d_g[k] = fetch_expert(l, eid, 0, ly.gate_exps, cs, &mg);
            d_u[k] = fetch_expert(l, eid, 1, ly.up_exps, cs, &mu);
            d_d[k] = fetch_expert(l, eid, 2, ly.down_exps, cs, &md);
            is_miss[k] = (mg || mu || md);
            if (use_async && is_miss[k] && miss_events[k]) {
              cudaEventRecord(miss_events[k], prefetch_stream);
            }
          }

          // Phase 2: wait for any pending misses and execute ALL 8 experts in 2 fused launches!
          if (!d_mono_ptrs) {
            cudaMalloc(reinterpret_cast<void**>(&d_mono_ptrs), 24u * sizeof(const uint8_t*));
          }
          if (d_mono_ptrs && S.d_ffn_act_all) {
            for (uint32_t k = 0; k < 8u; ++k) {
              if (use_async && is_miss[k] && miss_events[k]) {
                cudaStreamWaitEvent(st, miss_events[k], 0);
              }
              h_mono_ptrs[k] = d_g[k];
              h_mono_ptrs[8u + k] = d_u[k];
              h_mono_ptrs[16u + k] = d_d[k];
            }
            cudaMemcpyAsync(d_mono_ptrs, h_mono_ptrs, 24u * sizeof(const uint8_t*), cudaMemcpyHostToDevice, st);
            launch_qwen4_grouped_moe_gate_up_swiglu_indirect_f32(
                ly.gate_exps.type, d_mono_ptrs,
                ly.up_exps.type, d_mono_ptrs + 8u,
                8u, S.d_x, S.d_ffn_act_all, 2048u, 512u, st);
            launch_qwen4_grouped_moe_down_sum_indirect_f32(
                ly.down_exps.type, d_mono_ptrs + 16u,
                S.d_topk_w, 8u, S.d_ffn_act_all, S.d_moe_sum, 2048u, 512u, st);
          } else {
            for (int pass = 0; pass < 2; ++pass) {
              const bool want_miss = (pass == 1);
              for (uint32_t k = 0; k < 8u; ++k) {
                if (is_miss[k] != want_miss) continue;
                if (!d_g[k] || !d_u[k] || !d_d[k]) continue;
                if (use_async && want_miss && miss_events[k]) {
                  cudaStreamWaitEvent(st, miss_events[k], 0);
                }
                const float ew = h_topk_w[k];
                dispatch_gemv(ly.gate_exps.type, d_g[k], S.d_x, S.d_ffn_gate, 512u, 2048u, st);
                dispatch_gemv(ly.up_exps.type, d_u[k], S.d_x, S.d_ffn_up, 512u, 2048u, st);
                launch_swiglu_f32(S.d_ffn_gate, S.d_ffn_up, S.d_ffn_act, 512u, st);
                dispatch_gemv(ly.down_exps.type, d_d[k], S.d_ffn_act, S.d_ffn_out, 2048u, 512u, st);
                launch_vec_add_scaled_f32(S.d_moe_sum, S.d_ffn_out, ew, nullptr, 2048u, st);
              }
            }
          }
        } else {
          // Safe sequential fallback when arena is disabled or smaller than 24 slots.
          for (uint32_t k = 0; k < 8u; ++k) {
            const uint32_t eid = static_cast<uint32_t>(std::max(0, std::min(255, h_topk_idx[k])));
            const uint8_t* dg = fetch_expert(l, eid, 0, ly.gate_exps, st, nullptr);
            const uint8_t* du = fetch_expert(l, eid, 1, ly.up_exps, st, nullptr);
            const uint8_t* dd = fetch_expert(l, eid, 2, ly.down_exps, st, nullptr);
            if (!dg || !du || !dd) continue;
            const float ew = h_topk_w[k];
            dispatch_gemv(ly.gate_exps.type, dg, S.d_x, S.d_ffn_gate, 512u, 2048u, st);
            dispatch_gemv(ly.up_exps.type, du, S.d_x, S.d_ffn_up, 512u, 2048u, st);
            launch_swiglu_f32(S.d_ffn_gate, S.d_ffn_up, S.d_ffn_act, 512u, st);
            dispatch_gemv(ly.down_exps.type, dd, S.d_ffn_act, S.d_ffn_out, 2048u, 512u, st);
            launch_vec_add_scaled_f32(S.d_moe_sum, S.d_ffn_out, ew, nullptr, 2048u, st);
          }
        }
      }

      // Inject routed + sigmoid(shexp_gate) * shared into residual streams H
      launch_hc_inject_add_f32(S.d_H, S.d_inject, S.d_moe_sum, S.d_y, S.d_shexp_gate, 4u, 2048u, st);
    }

    // 3. Final output HC read (no inject) + LM head + GPU argmax on output_slot
    GpuScratch& OS = sc[output_slot];
    cudaStream_t ost = OS.stream;
    launch_hc_norm_streams_f32(OS.d_H, output_hc_norm, OS.d_N, 4u, 2048u, Agnes31Config::kRmsEps, ost);
    dispatch_gemv(output_hc_down.type, output_hc_down.d_ptr,
                  OS.d_N, OS.d_down_out, 256u, 8192u, ost);
    launch_hc_low_and_inject_f32(OS.d_down_out, OS.d_low, nullptr, 256u, 4u, ost);
    dispatch_gemv(output_hc_up.type, output_hc_up.d_ptr,
                  OS.d_low, OS.d_up_out, 8192u, 256u, ost);
    launch_hc_mix_f32(OS.d_up_out, OS.d_N, OS.d_x, 4u, 2048u, ost);

    dispatch_gemv(output_weight.type, output_weight.d_ptr,
                  OS.d_x, d_logits, output_weight.rows, output_weight.cols, ost);
    launch_argmax_f32(d_logits, output_weight.rows, d_argmax, ost, d_argmax_vals, d_argmax_idxs, 128u);

    int32_t next_tok = static_cast<int32_t>(model.meta().eos_token_id);
    cudaError_t ce = cudaMemcpyAsync(&next_tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, ost);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(ost);
    if (split_mode) {
      accum_gpu1_ms += std::chrono::duration<double, std::milli>(Clock::now() - tg1_start).count();
    } else {
      accum_gpu0_ms += std::chrono::duration<double, std::milli>(Clock::now() - tg0).count();
    }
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
                         std::string& error,
                         int second_device_index,
                         uint32_t split_layer,
                         bool load_mtp,
                         const std::string& dflash2_path,
                         Agnes31KvType kv_type,
                         int peer_device_index) {
  unload();
  auto* im = new Impl();
  im->device_index = device_index;
  im->second_device_index = second_device_index;
  im->peer_device_index = peer_device_index;
  im->split_mode = (second_device_index >= 0 && second_device_index != device_index);
  im->kv_type = static_cast<felsic::kernels::Qwen4KvType>(kv_type);
  kv_type_ = kv_type;
  im->output_slot = im->split_mode ? 1 : 0;
  im->split_layer = std::max(1u, std::min(Agnes31Config::kTrunkLayers - 1u, split_layer));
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

  im->sc[0].device_index = device_index;
  if (cudaSetDevice(device_index) != cudaSuccess ||
      cudaStreamCreate(&im->sc[0].stream) != cudaSuccess) {
    error = "cuda_init_failed";
    unload();
    return false;
  }
  im->stream = im->sc[0].stream;

  if (im->split_mode) {
    im->sc[1].device_index = second_device_index;
    if (cudaSetDevice(second_device_index) != cudaSuccess ||
        cudaStreamCreate(&im->sc[1].stream) != cudaSuccess) {
      error = "cuda_init_device2_failed";
      unload();
      return false;
    }
    im->h_relay.resize(8192u, 0.0f);
  }

  uint64_t trunk_b = 0;
  im->layers.resize(Agnes31Config::kTrunkLayers);
  im->gdn_conv_states.assign(Agnes31Config::kTrunkLayers, nullptr);
  im->gdn_states.assign(Agnes31Config::kTrunkLayers, nullptr);
  im->kv_k_caches.assign(Agnes31Config::kTrunkLayers, nullptr);
  im->kv_v_caches.assign(Agnes31Config::kTrunkLayers, nullptr);
  im->kv_alloc_seq = std::min<uint32_t>(im->max_seq_len, 512u);
  const uint64_t init_kv_bytes = static_cast<uint64_t>(im->kv_alloc_seq) *
                                 felsic::kernels::qwen4_kv_bytes_per_token(im->kv_type);

  uint64_t state_b = 0;
  for (uint32_t l = 0; l < Agnes31Config::kTrunkLayers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    DevLayer& ly = im->layers[l];
    ly.linear = (im->model.find_tensor(p + "attn_qkv_gate.weight") != nullptr);
    ly.gpu_slot = (im->split_mode && l >= im->split_layer) ? 1 : 0;
    cudaSetDevice(im->sc[ly.gpu_slot].device_index);

    bool ok = im->upload_f32_vec(p + "hc_attn_norm.weight", &ly.hc_attn_norm, trunk_b, error, ly.gpu_slot) &&
              im->upload_matrix(p + "hc_attn_down_inject.weight", ly.hc_attn_down_inject, trunk_b, error, ly.gpu_slot) &&
              im->upload_matrix(p + "hc_attn_up.weight", ly.hc_attn_up, trunk_b, error, ly.gpu_slot) &&
              im->upload_f32_vec(p + "hc_ffn_norm.weight", &ly.hc_ffn_norm, trunk_b, error, ly.gpu_slot) &&
              im->upload_matrix(p + "hc_ffn_down_inject.weight", ly.hc_ffn_down_inject, trunk_b, error, ly.gpu_slot) &&
              im->upload_matrix(p + "hc_ffn_up.weight", ly.hc_ffn_up, trunk_b, error, ly.gpu_slot);
    if (!ok) { unload(); return false; }

    if (ly.linear) {
      ok = im->upload_matrix(p + "attn_qkv_gate.weight", ly.attn_qkv_gate, trunk_b, error, ly.gpu_slot) &&
           im->upload_matrix(p + "ssm_beta_alpha.weight", ly.ssm_beta_alpha, trunk_b, error, ly.gpu_slot) &&
           im->upload_matrix(p + "ssm_out.weight", ly.ssm_out, trunk_b, error, ly.gpu_slot) &&
           im->upload_f32_vec(p + "ssm_conv1d.weight", &ly.ssm_conv1d, trunk_b, error, ly.gpu_slot) &&
           im->upload_f32_vec(p + "ssm_a", &ly.ssm_a, trunk_b, error, ly.gpu_slot) &&
           im->upload_f32_vec(p + "ssm_dt.bias", &ly.ssm_dt, trunk_b, error, ly.gpu_slot) &&
           im->upload_f32_vec(p + "ssm_norm.weight", &ly.ssm_norm, trunk_b, error, ly.gpu_slot) &&
           im->alloc_scratch(&im->gdn_conv_states[l], 4u * 8192u, state_b, error) &&
           im->alloc_scratch(&im->gdn_states[l], 32u * 128u * 128u, state_b, error);
    } else {
      auto alloc_kv = [&](void** ptr) -> bool {
        if (cudaMalloc(ptr, static_cast<size_t>(init_kv_bytes)) != cudaSuccess || !*ptr) {
          error = "kv_cache_alloc_failed";
          return false;
        }
        cudaMemset(*ptr, 0, static_cast<size_t>(init_kv_bytes));
        state_b += init_kv_bytes;
        return true;
      };
      ok = im->upload_matrix(p + "attn_q.weight", ly.attn_q, trunk_b, error, ly.gpu_slot) &&
           im->upload_matrix(p + "attn_k.weight", ly.attn_k, trunk_b, error, ly.gpu_slot) &&
           im->upload_matrix(p + "attn_v.weight", ly.attn_v, trunk_b, error, ly.gpu_slot) &&
           im->upload_matrix(p + "attn_output.weight", ly.attn_output, trunk_b, error, ly.gpu_slot) &&
           im->upload_f32_vec(p + "attn_q_norm.weight", &ly.attn_q_norm, trunk_b, error, ly.gpu_slot) &&
           im->upload_f32_vec(p + "attn_k_norm.weight", &ly.attn_k_norm, trunk_b, error, ly.gpu_slot) &&
           alloc_kv(&im->kv_k_caches[l]) &&
           alloc_kv(&im->kv_v_caches[l]);
    }
    if (!ok) { unload(); return false; }

    ok = im->upload_matrix(p + "ffn_gate_inp.weight", ly.router, trunk_b, error, ly.gpu_slot) &&
         im->upload_matrix(p + "ffn_gate_inp_shexp.weight", ly.shexp_gate_inp, trunk_b, error, ly.gpu_slot) &&
         im->upload_matrix(p + "ffn_gate_shexp.weight", ly.shexp_gate, trunk_b, error, ly.gpu_slot) &&
         im->upload_matrix(p + "ffn_up_shexp.weight", ly.shexp_up, trunk_b, error, ly.gpu_slot) &&
         im->upload_matrix(p + "ffn_down_shexp.weight", ly.shexp_down, trunk_b, error, ly.gpu_slot) &&
         im->bind_host_experts(p + "ffn_gate_exps.weight", ly.gate_exps, error) &&
         im->bind_host_experts(p + "ffn_up_exps.weight", ly.up_exps, error) &&
         im->bind_host_experts(p + "ffn_down_exps.weight", ly.down_exps, error);
    if (!ok) { unload(); return false; }

    // In Dual-GPU Split mode, upload ALL 256 routed experts per layer into VRAM -> ZERO PCIe misses, ZERO CPU syncs!
    if (im->split_mode) {
      ok = im->upload_experts_resident(p + "ffn_gate_exps.weight", ly.gate_exps, &ly.d_gate_all, trunk_b, ly.gpu_slot, error) &&
           im->upload_experts_resident(p + "ffn_up_exps.weight", ly.up_exps, &ly.d_up_all, trunk_b, ly.gpu_slot, error) &&
           im->upload_experts_resident(p + "ffn_down_exps.weight", ly.down_exps, &ly.d_down_all, trunk_b, ly.gpu_slot, error);
      if (!ok) { unload(); return false; }
      ly.experts_resident = true;
    }
  }

  // Output HC & LM head on output_slot (GPU 1 in Split, GPU 0 otherwise)
  cudaSetDevice(im->sc[im->output_slot].device_index);
  if (!im->upload_f32_vec("output_hc_norm.weight", &im->output_hc_norm, trunk_b, error, im->output_slot) ||
      !im->upload_matrix("output_hc_down.weight", im->output_hc_down, trunk_b, error, im->output_slot) ||
      !im->upload_matrix("output_hc_up.weight", im->output_hc_up, trunk_b, error, im->output_slot) ||
      !im->upload_matrix("output.weight", im->output_weight, trunk_b, error, im->output_slot)) {
    unload();
    return false;
  }

  // PLE weights (blk.1) always on GPU 0
  cudaSetDevice(device_index);
  if (im->model.has_ple_table()) {
    if (!im->upload_matrix("blk.1.ple_key.weight", im->ple_key, trunk_b, error, 0) ||
        !im->upload_matrix("blk.1.ple_value.weight", im->ple_value, trunk_b, error, 0) ||
        !im->upload_f32_vec("blk.1.ple_norm_key.weight", &im->ple_norm_key, trunk_b, error, 0) ||
        !im->upload_f32_vec("blk.1.ple_norm_query.weight", &im->ple_norm_query, trunk_b, error, 0) ||
        !im->upload_f32_vec("blk.1.ple_norm_conv.weight", &im->ple_norm_conv, trunk_b, error, 0) ||
        !im->upload_f32_vec("blk.1.ple_conv1d.weight", &im->ple_conv1d, trunk_b, error, 0) ||
        !im->alloc_scratch(&im->d_ple_b_hist, 10u * 8192u, state_b, error)) {
      unload();
      return false;
    }
  }

  // Per-GPU scratch allocations
  const int n_slots = im->split_mode ? 2 : 1;
  for (int s = 0; s < n_slots; ++s) {
    cudaSetDevice(im->sc[s].device_index);
    GpuScratch& S = im->sc[s];
    const bool ok_s =
        im->alloc_scratch(&S.d_H, 8192u, state_b, error) &&
        im->alloc_scratch(&S.d_N, 8192u, state_b, error) &&
        im->alloc_scratch(&S.d_down_out, 260u, state_b, error) &&
        im->alloc_scratch(&S.d_low, 256u, state_b, error) &&
        im->alloc_scratch(&S.d_inject, 4u, state_b, error) &&
        im->alloc_scratch(&S.d_up_out, 8192u, state_b, error) &&
        im->alloc_scratch(&S.d_x, 2048u, state_b, error) &&
        im->alloc_scratch(&S.d_y, 2048u, state_b, error) &&
        im->alloc_scratch(&S.d_qkv_gate, 12288u, state_b, error) &&
        im->alloc_scratch(&S.d_qkv_scratch, 8192u, state_b, error) &&
        im->alloc_scratch(&S.d_beta_alpha, 64u, state_b, error) &&
        im->alloc_scratch(&S.d_attn_out, 4096u, state_b, error) &&
        im->alloc_scratch(&S.d_q_gate, 8192u, state_b, error) &&
        im->alloc_scratch(&S.d_kv, 1024u, state_b, error) &&
        im->alloc_scratch(&S.d_router_logits, 256u, state_b, error) &&
        im->alloc_scratch(&S.d_shexp_gate, 1u, state_b, error) &&
        im->alloc_scratch(&S.d_ffn_gate, 512u, state_b, error) &&
        im->alloc_scratch(&S.d_ffn_up, 512u, state_b, error) &&
        im->alloc_scratch(&S.d_ffn_act, 512u, state_b, error) &&
        im->alloc_scratch(&S.d_ffn_act_all, 8u * 512u, state_b, error) &&
        im->alloc_scratch(&S.d_ffn_out, 2048u, state_b, error) &&
        im->alloc_scratch(&S.d_moe_sum, 2048u, state_b, error);
    if (!ok_s) { unload(); return false; }
    if (cudaMalloc(&S.d_topk_idx, 8u * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&S.d_topk_w, 8u * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&S.d_pos, sizeof(uint32_t)) != cudaSuccess) {
      error = "cudaMalloc_scratch_failed";
      unload();
      return false;
    }
  }

  cudaSetDevice(device_index);
  if (!im->alloc_scratch(&im->d_ple_in, 2048u, state_b, error) ||
      !im->alloc_scratch(&im->d_ple_k, 8192u, state_b, error) ||
      !im->alloc_scratch(&im->d_ple_v, 2048u, state_b, error)) {
    unload();
    return false;
  }

  cudaSetDevice(im->sc[im->output_slot].device_index);
  if (!im->alloc_scratch(&im->d_logits, im->output_weight.rows, state_b, error) ||
      cudaMalloc(&im->d_argmax, sizeof(int32_t)) != cudaSuccess ||
      cudaMalloc(&im->d_argmax_vals, 128u * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&im->d_argmax_idxs, 128u * sizeof(int32_t)) != cudaSuccess) {
    error = "cudaMalloc_logits_failed";
    unload();
    return false;
  }

  // Track B: optional MTP speculative draft layer (blk.48, ~0.35 GiB resident on output_slot)
  if (load_mtp && im->model.find_tensor("blk.48.nextn.eh_proj.weight")) {
    const int os = im->output_slot;
    const std::string mp = "blk.48.";
    DevLayer& ly = im->mtp_layer;
    ly.gpu_slot = os;
    cudaSetDevice(im->sc[os].device_index);
    bool mok =
        im->upload_f32_vec(mp + "nextn.enorm.weight", &im->mtp_enorm, trunk_b, error, os) &&
        im->upload_f32_vec(mp + "nextn.hnorm.weight", &im->mtp_hnorm, trunk_b, error, os) &&
        im->upload_matrix(mp + "nextn.eh_proj.weight", im->mtp_eh_proj, trunk_b, error, os) &&
        im->upload_f32_vec(mp + "nextn.hc_head_norm.weight", &im->mtp_hc_head_norm, trunk_b, error, os) &&
        im->upload_matrix(mp + "nextn.hc_head_down.weight", im->mtp_hc_head_down, trunk_b, error, os) &&
        im->upload_matrix(mp + "nextn.hc_head_up.weight", im->mtp_hc_head_up, trunk_b, error, os) &&
        im->upload_f32_vec(mp + "hc_attn_norm.weight", &ly.hc_attn_norm, trunk_b, error, os) &&
        im->upload_matrix(mp + "hc_attn_down_inject.weight", ly.hc_attn_down_inject, trunk_b, error, os) &&
        im->upload_matrix(mp + "hc_attn_up.weight", ly.hc_attn_up, trunk_b, error, os) &&
        im->upload_f32_vec(mp + "hc_ffn_norm.weight", &ly.hc_ffn_norm, trunk_b, error, os) &&
        im->upload_matrix(mp + "hc_ffn_down_inject.weight", ly.hc_ffn_down_inject, trunk_b, error, os) &&
        im->upload_matrix(mp + "hc_ffn_up.weight", ly.hc_ffn_up, trunk_b, error, os) &&
        im->upload_matrix(mp + "attn_q.weight", ly.attn_q, trunk_b, error, os) &&
        im->upload_matrix(mp + "attn_k.weight", ly.attn_k, trunk_b, error, os) &&
        im->upload_matrix(mp + "attn_v.weight", ly.attn_v, trunk_b, error, os) &&
        im->upload_matrix(mp + "attn_output.weight", ly.attn_output, trunk_b, error, os) &&
        im->upload_f32_vec(mp + "attn_q_norm.weight", &ly.attn_q_norm, trunk_b, error, os) &&
        im->upload_f32_vec(mp + "attn_k_norm.weight", &ly.attn_k_norm, trunk_b, error, os) &&
        im->upload_matrix(mp + "ffn_gate_inp.weight", ly.router, trunk_b, error, os) &&
        im->upload_matrix(mp + "ffn_gate_inp_shexp.weight", ly.shexp_gate_inp, trunk_b, error, os) &&
        im->upload_matrix(mp + "ffn_gate_shexp.weight", ly.shexp_gate, trunk_b, error, os) &&
        im->upload_matrix(mp + "ffn_up_shexp.weight", ly.shexp_up, trunk_b, error, os) &&
        im->upload_matrix(mp + "ffn_down_shexp.weight", ly.shexp_down, trunk_b, error, os) &&
        im->bind_host_experts(mp + "ffn_gate_exps.weight", ly.gate_exps, error) &&
        im->bind_host_experts(mp + "ffn_up_exps.weight", ly.up_exps, error) &&
        im->bind_host_experts(mp + "ffn_down_exps.weight", ly.down_exps, error) &&
        im->upload_experts_resident(mp + "ffn_gate_exps.weight", ly.gate_exps, &ly.d_gate_all, trunk_b, os, error) &&
        im->upload_experts_resident(mp + "ffn_up_exps.weight", ly.up_exps, &ly.d_up_all, trunk_b, os, error) &&
        im->upload_experts_resident(mp + "ffn_down_exps.weight", ly.down_exps, &ly.d_down_all, trunk_b, os, error) &&
        im->alloc_scratch(&im->d_mtp_k_cache, static_cast<uint64_t>(im->max_seq_len) * 512u, state_b, error) &&
        im->alloc_scratch(&im->d_mtp_v_cache, static_cast<uint64_t>(im->max_seq_len) * 512u, state_b, error) &&
        im->alloc_scratch(&im->d_mtp_embd, 2048u, state_b, error) &&
        im->alloc_scratch(&im->d_mtp_joined, 4096u, state_b, error) &&
        im->alloc_scratch(&im->d_mtp_H, 8192u, state_b, error) &&
        im->alloc_scratch(&im->d_mtp_proj, 2048u, state_b, error);
    if (!mok) { unload(); return false; }
    im->mtp_loaded = true;
  }

  if (!dflash2_path.empty() && !im->split_mode) {
    cudaSetDevice(device_index);
    if (!im->dflash2.load(dflash2_path, device_index, error)) {
      unload();
      return false;
    }
    state_b += im->dflash2.vram_bytes();
    if (!im->alloc_scratch(&im->d_df2_taps, 5u * 2048u, state_b, error) ||
        !im->alloc_scratch(&im->d_df2_block_embd, 8u * 2048u, state_b, error)) {
      unload();
      return false;
    }
  }

  cudaSetDevice(device_index);
  // Track C: in single-GPU mode, pre-allocate contiguous LRU arena capped to free VRAM (zero cudaFree!)
  if (!im->split_mode && expert_cache_bytes > 0) {
    size_t free_b = 0, total_b = 0;
    const bool got_mem = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
    if (got_mem) {
      const uint64_t reserve = 512ULL * 1024ULL * 1024ULL;
      const uint64_t safe_cap = (free_b > reserve) ? (free_b - reserve) : 0ULL;
      if (expert_cache_bytes > safe_cap) {
        expert_cache_bytes = safe_cap;
      }
      uint64_t max_eb = 0;
      for (const auto& ly : im->layers) {
        max_eb = std::max(max_eb, ly.gate_exps.expert_bytes);
        max_eb = std::max(max_eb, ly.up_exps.expert_bytes);
        max_eb = std::max(max_eb, ly.down_exps.expert_bytes);
      }
      const uint64_t aligned_eb = (max_eb > 0 && max_eb <= (UINT64_MAX - 255ULL)) ? ((max_eb + 255ULL) & ~255ULL) : 0ULL;
      if (aligned_eb > 0 && expert_cache_bytes >= aligned_eb) {
        const uint32_t slots = static_cast<uint32_t>(std::min<uint64_t>(expert_cache_bytes / aligned_eb, 131072ULL));
        void* arena = nullptr;
        if (slots >= 24u && cudaMalloc(&arena, static_cast<size_t>(slots) * aligned_eb) == cudaSuccess) {
          im->d_lru_arena = static_cast<uint8_t*>(arena);
          im->lru_slot_bytes = aligned_eb;
          im->lru_slot_count = slots;
          im->lru_next_alloc = 0;
          bool async_ok = (cudaStreamCreateWithFlags(&im->prefetch_stream, cudaStreamNonBlocking) == cudaSuccess);
          for (int i = 0; async_ok && i < 8; ++i) {
            if (cudaEventCreateWithFlags(&im->miss_events[i], cudaEventDisableTiming) != cudaSuccess) {
              async_ok = false;
            }
          }
          if (!async_ok) {
            for (int i = 0; i < 8; ++i) {
              if (im->miss_events[i]) { cudaEventDestroy(im->miss_events[i]); im->miss_events[i] = nullptr; }
            }
            if (im->prefetch_stream) { cudaStreamDestroy(im->prefetch_stream); im->prefetch_stream = nullptr; }
          }
          // Allocate GPU-driven zero-sync mono-GPU MoE staging & residence tables
          bool zs_ok = (cudaMalloc(reinterpret_cast<void**>(&im->d_mono_ptrs), 24u * sizeof(const uint8_t*)) == cudaSuccess);
          for (int k = 0; zs_ok && k < 3; ++k) {
            if (cudaMalloc(reinterpret_cast<void**>(&im->d_mono_miss[k]), 8u * sizeof(const uint8_t*)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&im->d_mono_stage[k]), 8u * static_cast<size_t>(aligned_eb)) != cudaSuccess) {
              zs_ok = false;
            } else {
              im->mono_stage_bytes[k] = 8u * aligned_eb;
            }
          }
          for (size_t l = 0; zs_ok && l < im->layers.size(); ++l) {
            if (!im->layers[l].gate_exps.d_mapped || !im->layers[l].up_exps.d_mapped ||
                !im->layers[l].down_exps.d_mapped) {
              zs_ok = false;
              break;
            }
            for (int k = 0; zs_ok && k < 3; ++k) {
              if (cudaMalloc(reinterpret_cast<void**>(&im->layers[l].d_res_ptr[k]), 256u * sizeof(const uint8_t*)) != cudaSuccess) {
                zs_ok = false;
              } else {
                cudaMemset(im->layers[l].d_res_ptr[k], 0, 256u * sizeof(const uint8_t*));
              }
            }
          }
          im->mono_zero_sync_enabled = zs_ok;
        }
      }
    }
  }

  // Peer Mode (--peer-gpu): pin overflow layers into GPU 1 VRAM over verified bidirectional PCIe P2P.
  // Primary GPU 0 keeps 100% of trunk + DFlash2 + hot expert LRU arena; GPU 1 holds full expert layers
  // directly addressable from GPU 0 kernels via d_res_ptr[k][e] (zero host RAM misses!).
  if (peer_device_index >= 0 && peer_device_index != device_index &&
      !im->split_mode && im->mono_zero_sync_enabled) {
    const P2PStatus p2p = negotiate_p2p(device_index, peer_device_index);
    std::fprintf(stderr, "[P2P] primary=%d peer=%d enabled=%d native_atomics=%d roundtrip_ms=%.3f reason=%s\n",
                 device_index, peer_device_index, p2p.enabled ? 1 : 0,
                 p2p.native_atomics ? 1 : 0, p2p.roundtrip_ms, p2p.reason);
    if (p2p.enabled) {
      im->peer_p2p_enabled = true;
      // Fill GPU 0's free LRU arena FIRST with full layers (fastest RTX 5080 VRAM!),
      // then put all remaining layers into GPU 1 (RTX 4060 Ti peer VRAM pool)!
      uint32_t gpu0_pinned = 0u;
      uint32_t peer_pinned = 0u;
      uint64_t peer_used = 0ULL;
      size_t p_free = 0, p_total = 0;
      cudaSetDevice(peer_device_index);
      const bool got_p = (cudaMemGetInfo(&p_free, &p_total) == cudaSuccess);
      const uint64_t p_reserve = 512ULL * 1024ULL * 1024ULL;
      const uint64_t p_budget = (got_p && p_free > p_reserve) ? (p_free - p_reserve) : 0ULL;
      std::vector<const uint8_t*> ptr_tbl(256u, nullptr);

      for (uint32_t l = 0; l < Agnes31Config::kTrunkLayers; ++l) {
        DevLayer& ly = im->layers[l];
        const HostExperts* hes[3] = {&ly.gate_exps, &ly.up_exps, &ly.down_exps};
        const uint64_t layer_bytes = hes[0]->total_bytes + hes[1]->total_bytes + hes[2]->total_bytes;

        // Try GPU 0 LRU arena first (256 * 3 = 768 slots per full layer)
        if (im->d_lru_arena && im->lru_next_alloc + 768u <= im->lru_slot_count) {
          cudaSetDevice(device_index);
          for (int k = 0; k < 3; ++k) {
            for (uint32_t e = 0; e < 256u; ++e) {
              uint8_t* dst = im->d_lru_arena + static_cast<size_t>(im->lru_next_alloc++) * im->lru_slot_bytes;
              cudaMemcpy(dst, hes[k]->base + static_cast<size_t>(e) * hes[k]->expert_bytes,
                         static_cast<size_t>(hes[k]->expert_bytes), cudaMemcpyHostToDevice);
              ptr_tbl[e] = dst;
            }
            cudaMemcpy(ly.d_res_ptr[k], ptr_tbl.data(), 256u * sizeof(const uint8_t*), cudaMemcpyHostToDevice);
          }
          ly.peer_pinned = true;
          ++gpu0_pinned;
          continue;
        }

        // Otherwise spill the entire layer to GPU 1 peer VRAM pool (direct P2P pointers!)
        if (peer_used + layer_bytes <= p_budget) {
          cudaSetDevice(peer_device_index);
          uint8_t* dev_k[3] = {nullptr, nullptr, nullptr};
          bool alloc_ok = true;
          for (int k = 0; k < 3; ++k) {
            void* p = nullptr;
            if (cudaMalloc(&p, static_cast<size_t>(hes[k]->total_bytes)) != cudaSuccess || !p) {
              alloc_ok = false;
              break;
            }
            dev_k[k] = static_cast<uint8_t*>(p);
            im->peer_allocs.push_back(dev_k[k]);
            if (cudaMemcpy(dev_k[k], hes[k]->base, static_cast<size_t>(hes[k]->total_bytes),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
              alloc_ok = false;
              break;
            }
          }
          if (alloc_ok) {
            cudaSetDevice(device_index);
            for (int k = 0; k < 3; ++k) {
              for (uint32_t e = 0; e < 256u; ++e) {
                ptr_tbl[e] = dev_k[k] + static_cast<size_t>(e) * hes[k]->expert_bytes;
              }
              cudaMemcpy(ly.d_res_ptr[k], ptr_tbl.data(), 256u * sizeof(const uint8_t*), cudaMemcpyHostToDevice);
            }
            peer_used += layer_bytes;
            ly.peer_pinned = true;
            ++peer_pinned;
          } else {
            (void)cudaGetLastError();
          }
        }
      }
      cudaSetDevice(device_index);
      if (gpu0_pinned + peer_pinned == Agnes31Config::kTrunkLayers) {
        im->lru_next_alloc = im->lru_slot_count; // mark arena full so CUDA-Graph fast path activates!
      }
      std::fprintf(stderr, "[P2P] pinned full layers: gpu0=%u  peer_gpu%d=%u  (peer_used=%.2f GiB / %.2f GiB)\n",
                   gpu0_pinned, peer_device_index, peer_pinned,
                   static_cast<double>(peer_used) / (1024.0 * 1024.0 * 1024.0),
                   static_cast<double>(p_budget) / (1024.0 * 1024.0 * 1024.0));
    }
  }

  im->h_embd.resize(2048u, 0.0f);
  im->h_ple.resize(2048u, 0.0f);
  im->h_topk_idx.resize(8u, 0);
  im->h_topk_w.resize(8u, 0.0f);

  trunk_vram_bytes_ = trunk_b;
  state_vram_bytes_ = state_b;
  expert_cache_bytes_ = im->split_mode ? 0 : expert_cache_bytes;
  loaded_.store(true, std::memory_order_release);
  return true;
}

void Agnes31Runner::unload() noexcept {
  if (!impl_) return;
  if (impl_->sc[0].device_index >= 0) {
    cudaSetDevice(impl_->sc[0].device_index);
    if (impl_->sc[0].stream) cudaStreamSynchronize(impl_->sc[0].stream);
  }
  if (impl_->split_mode && impl_->sc[1].device_index >= 0 && impl_->sc[1].stream) {
    cudaSetDevice(impl_->sc[1].device_index);
    cudaStreamSynchronize(impl_->sc[1].stream);
  }
  if (!impl_->peer_allocs.empty() && impl_->peer_device_index >= 0) {
    cudaSetDevice(impl_->peer_device_index);
    for (uint8_t* p : impl_->peer_allocs) cudaFree(p);
    impl_->peer_allocs.clear();
  }
  if (impl_->peer_p2p_enabled && impl_->peer_device_index >= 0) {
    cudaSetDevice(impl_->sc[0].device_index);
    (void)cudaDeviceDisablePeerAccess(impl_->peer_device_index);
    cudaSetDevice(impl_->peer_device_index);
    (void)cudaDeviceDisablePeerAccess(impl_->sc[0].device_index);
    (void)cudaGetLastError();
    impl_->peer_p2p_enabled = false;
  }
  if (impl_->sc[0].device_index >= 0) cudaSetDevice(impl_->sc[0].device_index);
  if (impl_->d_mono_ptrs) { cudaFree(impl_->d_mono_ptrs); impl_->d_mono_ptrs = nullptr; }
  for (int k = 0; k < 3; ++k) {
    if (impl_->d_mono_miss[k]) { cudaFree(impl_->d_mono_miss[k]); impl_->d_mono_miss[k] = nullptr; }
    if (impl_->d_mono_stage[k]) { cudaFree(impl_->d_mono_stage[k]); impl_->d_mono_stage[k] = nullptr; }
    impl_->mono_stage_bytes[k] = 0;
  }
  for (auto& ly : impl_->layers) {
    for (int k = 0; k < 3; ++k) {
      if (ly.d_res_ptr[k]) { cudaFree(ly.d_res_ptr[k]); ly.d_res_ptr[k] = nullptr; }
    }
  }
  if (impl_->prefetch_stream) cudaStreamSynchronize(impl_->prefetch_stream);
  for (uint32_t i = 0; i < Impl::kPinRingSlots; ++i) {
    if (impl_->pin_events[i]) { cudaEventDestroy(impl_->pin_events[i]); impl_->pin_events[i] = nullptr; }
    if (impl_->h_pin_slot[i]) { cudaFreeHost(impl_->h_pin_slot[i]); impl_->h_pin_slot[i] = nullptr; }
    impl_->pin_slot_bytes[i] = 0;
  }
  for (int i = 0; i < 8; ++i) {
    if (impl_->miss_events[i]) { cudaEventDestroy(impl_->miss_events[i]); impl_->miss_events[i] = nullptr; }
  }
  if (impl_->prefetch_stream) { cudaStreamDestroy(impl_->prefetch_stream); impl_->prefetch_stream = nullptr; }
  if (impl_->d_lru_arena) {
    cudaFree(impl_->d_lru_arena);
    impl_->d_lru_arena = nullptr;
  } else {
    for (auto& kv : impl_->lru_map) {
      if (kv.second.d_ptr) cudaFree(kv.second.d_ptr);
    }
  }
  impl_->lru_slot_bytes = 0;
  impl_->lru_slot_count = 0;
  impl_->lru_next_alloc = 0;
  impl_->lru_map.clear();
  impl_->lru_list.clear();
  for (int k = 0; k < 3; ++k) {
    if (impl_->d_exp_stage[k]) { cudaFree(impl_->d_exp_stage[k]); impl_->d_exp_stage[k] = nullptr; }
    impl_->exp_stage_bytes[k] = 0;
  }

  for (auto* p : impl_->trunk_allocs) cudaFree(p);
  if (impl_->d_ple_b_hist) cudaFree(impl_->d_ple_b_hist);
  if (impl_->d_ple_in) cudaFree(impl_->d_ple_in);
  if (impl_->d_ple_k) cudaFree(impl_->d_ple_k);
  if (impl_->d_ple_v) cudaFree(impl_->d_ple_v);

  for (size_t l = 0; l < impl_->layers.size(); ++l) {
    const int dev = impl_->sc[impl_->layers[l].gpu_slot].device_index;
    if (dev < 0) continue;
    cudaSetDevice(dev);
    if (l < impl_->gdn_conv_states.size() && impl_->gdn_conv_states[l]) cudaFree(impl_->gdn_conv_states[l]);
    if (l < impl_->gdn_states.size() && impl_->gdn_states[l]) cudaFree(impl_->gdn_states[l]);
    if (l < impl_->kv_k_caches.size() && impl_->kv_k_caches[l]) cudaFree(impl_->kv_k_caches[l]);
    if (l < impl_->kv_v_caches.size() && impl_->kv_v_caches[l]) cudaFree(impl_->kv_v_caches[l]);
  }

  const int out_dev = impl_->sc[impl_->output_slot].device_index;
  if (out_dev >= 0) {
    cudaSetDevice(out_dev);
    if (impl_->d_logits) cudaFree(impl_->d_logits);
    if (impl_->d_argmax) cudaFree(impl_->d_argmax);
    if (impl_->d_argmax_vals) cudaFree(impl_->d_argmax_vals);
    if (impl_->d_argmax_idxs) cudaFree(impl_->d_argmax_idxs);
    if (impl_->d_mtp_k_cache) cudaFree(impl_->d_mtp_k_cache);
    if (impl_->d_mtp_v_cache) cudaFree(impl_->d_mtp_v_cache);
    if (impl_->d_mtp_embd) cudaFree(impl_->d_mtp_embd);
    if (impl_->d_mtp_joined) cudaFree(impl_->d_mtp_joined);
    if (impl_->d_mtp_H) cudaFree(impl_->d_mtp_H);
    if (impl_->d_mtp_proj) cudaFree(impl_->d_mtp_proj);
    if (impl_->d_df2_taps) cudaFree(impl_->d_df2_taps);
    if (impl_->d_df2_block_embd) cudaFree(impl_->d_df2_block_embd);
    auto vf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    vf(impl_->d_v_H); vf(impl_->d_v_N); vf(impl_->d_v_down_out); vf(impl_->d_v_low);
    vf(impl_->d_v_inject); vf(impl_->d_v_up_out); vf(impl_->d_v_x); vf(impl_->d_v_y);
    vf(impl_->d_v_qkv_gate); vf(impl_->d_v_beta_alpha); vf(impl_->d_v_attn_out);
    vf(impl_->d_v_q_gate); vf(impl_->d_v_kv); vf(impl_->d_v_ffn_gate); vf(impl_->d_v_ffn_up);
    vf(impl_->d_v_ffn_act); vf(impl_->d_v_ffn_act_all); vf(impl_->d_v_moe_sum); vf(impl_->d_v_shexp_gate);
    vf(impl_->d_v_logits); vf(impl_->d_v_taps); vf(impl_->d_v_q8);
    vf(impl_->d_v_router_logits); vf(impl_->d_v_topk_idx); vf(impl_->d_v_topk_log); vf(impl_->d_v_topk_w);
    for (int k = 0; k < 3; ++k) {
      vf(impl_->d_v_moe_ptrs[k]); vf(impl_->d_v_moe_miss[k]); vf(impl_->d_v_mono_stage[k]);
      vf(impl_->d_p_moe_ptrs_e[k]); vf(impl_->d_p_moe_miss_e[k]); vf(impl_->d_p_mono_stage[k]);
    }
    vf(impl_->d_p_miss_counter); vf(impl_->d_p_ple_k); vf(impl_->d_p_ple_v);
    vf(impl_->d_patch_dsts); vf(impl_->d_patch_vals); impl_->patch_cap = 0;
    vf(impl_->d_ple_b_bak); vf(impl_->d_ple_H_bak); vf(impl_->d_ple_k_bak); vf(impl_->d_ple_v_bak); vf(impl_->d_ple_in_batch);
    vf(impl_->d_p_qkv_scratch); vf(impl_->d_bl_counts); vf(impl_->d_bl_offsets);
    vf(impl_->d_bl_cursors); vf(impl_->d_bl_tokens); vf(impl_->d_bl_weights);
    vf(impl_->d_v_pos);
    if (impl_->verify_graph_exec) {
      cudaGraphExecDestroy(impl_->verify_graph_exec);
      impl_->verify_graph_exec = nullptr;
    }
    if (impl_->prefill_graph_exec) {
      cudaGraphExecDestroy(impl_->prefill_graph_exec);
      impl_->prefill_graph_exec = nullptr;
    }
    for (auto& g : impl_->rollback_graph_exec) {
      if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    }
    impl_->verify_graph_m = 0;
    impl_->prefill_graph_m = 0;
    impl_->lru_pending = false;
    for (auto*& p : impl_->gdn_conv_bak) vf(p);
    for (auto*& p : impl_->gdn_state_bak) vf(p);
    for (auto*& p : impl_->gdn_qkv_bak) vf(p);
    for (auto*& p : impl_->gdn_beta_bak) vf(p);
    impl_->verify_ready = false;
    impl_->dflash2.unload();
  }

  const int n_slots = impl_->split_mode ? 2 : 1;
  for (int s = 0; s < n_slots; ++s) {
    if (impl_->sc[s].device_index < 0) continue;
    cudaSetDevice(impl_->sc[s].device_index);
    GpuScratch& S = impl_->sc[s];
    for (auto* p : S.allocs) cudaFree(p);
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(S.d_H); f(S.d_N); f(S.d_down_out); f(S.d_low);
    f(S.d_inject); f(S.d_up_out); f(S.d_x); f(S.d_y);
    f(S.d_qkv_gate); f(S.d_qkv_scratch); f(S.d_beta_alpha);
    f(S.d_attn_out); f(S.d_q_gate); f(S.d_kv);
    f(S.d_router_logits); f(S.d_topk_idx); f(S.d_topk_w);
    f(S.d_shexp_gate); f(S.d_ffn_gate); f(S.d_ffn_up);
    f(S.d_ffn_act); f(S.d_ffn_act_all); f(S.d_ffn_out); f(S.d_moe_sum); f(S.d_pos);
    if (S.graph_exec) { cudaGraphExecDestroy(S.graph_exec); S.graph_exec = nullptr; }
    S.graph_captured = false;
    if (S.stream) cudaStreamDestroy(S.stream);
  }
  impl_->model.close();
  delete impl_;
  impl_ = nullptr;
  loaded_.store(false, std::memory_order_release);
  trunk_vram_bytes_ = 0;
  state_vram_bytes_ = 0;
  expert_cache_bytes_ = 0;
}

void Agnes31Runner::reset_state() noexcept {
  if (!impl_) return;
  for (size_t l = 0; l < impl_->layers.size(); ++l) {
    const int slot = impl_->layers[l].gpu_slot;
    cudaSetDevice(impl_->sc[slot].device_index);
    cudaStream_t st = impl_->sc[slot].stream;
    if (l < impl_->gdn_conv_states.size() && impl_->gdn_conv_states[l])
      cudaMemsetAsync(impl_->gdn_conv_states[l], 0, 4u * 8192u * sizeof(float), st);
    if (l < impl_->gdn_states.size() && impl_->gdn_states[l])
      cudaMemsetAsync(impl_->gdn_states[l], 0, 32u * 128u * 128u * sizeof(float), st);
    const uint64_t kv_clear_bytes = static_cast<uint64_t>(impl_->kv_alloc_seq) *
                                    felsic::kernels::qwen4_kv_bytes_per_token(impl_->kv_type);
    if (l < impl_->kv_k_caches.size() && impl_->kv_k_caches[l])
      cudaMemsetAsync(impl_->kv_k_caches[l], 0, static_cast<size_t>(kv_clear_bytes), st);
    if (l < impl_->kv_v_caches.size() && impl_->kv_v_caches[l])
      cudaMemsetAsync(impl_->kv_v_caches[l], 0, static_cast<size_t>(kv_clear_bytes), st);
  }
  cudaSetDevice(impl_->device_index);
  if (impl_->d_ple_b_hist) cudaMemsetAsync(impl_->d_ple_b_hist, 0, 10u * 8192u * sizeof(float), impl_->sc[0].stream);
  if (impl_->mtp_loaded) {
    cudaSetDevice(impl_->sc[impl_->output_slot].device_index);
    cudaStream_t ost = impl_->sc[impl_->output_slot].stream;
    if (impl_->d_mtp_k_cache) cudaMemsetAsync(impl_->d_mtp_k_cache, 0, static_cast<uint64_t>(impl_->max_seq_len) * 512u * sizeof(float), ost);
    if (impl_->d_mtp_v_cache) cudaMemsetAsync(impl_->d_mtp_v_cache, 0, static_cast<uint64_t>(impl_->max_seq_len) * 512u * sizeof(float), ost);
  }
  cudaSetDevice(impl_->device_index);
  if (impl_->dflash2.is_loaded()) impl_->dflash2.reset_state(impl_->sc[0].stream);
  impl_->tok_hist.clear();
  cudaStreamSynchronize(impl_->sc[0].stream);
  if (impl_->split_mode && impl_->sc[1].stream) {
    cudaSetDevice(impl_->sc[1].device_index);
    cudaStreamSynchronize(impl_->sc[1].stream);
    cudaSetDevice(impl_->device_index);
  }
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
  if (impl_->attn_budget != params.attn_budget) {
    impl_->attn_budget = params.attn_budget;
    const int n_slots = impl_->split_mode ? 2 : 1;
    for (int s = 0; s < n_slots; ++s) {
      if (impl_->sc[s].device_index < 0) continue;
      cudaSetDevice(impl_->sc[s].device_index);
      if (impl_->sc[s].graph_exec) {
        cudaGraphExecDestroy(impl_->sc[s].graph_exec);
        impl_->sc[s].graph_exec = nullptr;
      }
      impl_->sc[s].graph_captured = false;
    }
    cudaSetDevice(impl_->device_index);
    if (impl_->verify_graph_exec) {
      cudaGraphExecDestroy(impl_->verify_graph_exec);
      impl_->verify_graph_exec = nullptr;
    }
    impl_->verify_graph_m = 0;
    if (impl_->prefill_graph_exec) {
      cudaGraphExecDestroy(impl_->prefill_graph_exec);
      impl_->prefill_graph_exec = nullptr;
    }
    impl_->prefill_graph_m = 0;
  }
  if (!impl_->ensure_kv_capacity(res.prompt_tokens, res.error)) {
    return res;
  }
  const auto t0 = Clock::now();
  int32_t next_tok = 0;
  std::string fwd_err;
  if (!impl_->split_mode && !impl_->mtp_loaded && impl_->mono_zero_sync_enabled && res.prompt_tokens > 1u) {
    uint32_t ppos = 0u;
    while (ppos + 1u < res.prompt_tokens) {
      const uint32_t rem = (res.prompt_tokens - 1u) - ppos;
      const uint32_t chunk = std::min<uint32_t>(Agnes31Runner::Impl::kMaxPrefillM, rem);
      if (chunk >= 2u) {
        if (!impl_->prefill_tokens_batch(prompt_ids.data() + ppos, chunk, ppos, fwd_err)) {
          res.error = fwd_err;
          return res;
        }
        ppos += chunk;
      } else {
        impl_->forward_token(prompt_ids[ppos], ppos, fwd_err);
        if (!fwd_err.empty()) {
          res.error = fwd_err;
          return res;
        }
        if (impl_->dflash2.is_loaded()) {
          impl_->dflash2.push_context_taps(impl_->d_df2_taps, ppos, impl_->sc[0].stream);
        }
        ++ppos;
      }
    }
    next_tok = impl_->forward_token(prompt_ids[ppos], ppos, fwd_err);
    if (!fwd_err.empty()) {
      res.error = fwd_err;
      return res;
    }
    if (impl_->dflash2.is_loaded()) {
      impl_->dflash2.push_context_taps(impl_->d_df2_taps, ppos, impl_->sc[0].stream);
    }
  } else {
    for (uint32_t i = 0; i < res.prompt_tokens; ++i) {
      next_tok = impl_->forward_token(prompt_ids[i], i, fwd_err);
      if (!fwd_err.empty()) {
        res.error = fwd_err;
        return res;
      }
      // Warm up blk.48 MTP KV cache with (H_i, embd(prompt[i+1])).
      if (impl_->mtp_loaded && i + 1 < res.prompt_tokens) {
        impl_->run_mtp_draft(prompt_ids[i + 1], i);
      }
      if (impl_->dflash2.is_loaded()) {
        impl_->dflash2.push_context_taps(impl_->d_df2_taps, i, impl_->sc[0].stream);
      }
    }
  }
  const auto t1 = Clock::now();
  res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  uint32_t pos = res.prompt_tokens;
  std::vector<int32_t> out_ids;
  impl_->accum_gpu0_ms = 0.0;
  impl_->accum_gpu1_ms = 0.0;
  impl_->accum_mtp_ms = 0.0;
  impl_->mtp_drafts = 0;
  impl_->mtp_accepted = 0;
  impl_->accum_df2_ms = 0.0;
  impl_->df2_blocks = 0;
  impl_->df2_drafts = 0;
  impl_->df2_prefix_acc = 0;
  impl_->df2_slot0_acc = 0;
  impl_->df2_calls = 0;
  int32_t prev_draft = -1;
  // Populate slot (prompt_tokens - 1) of blk.48 KV cache and seed the first draft.
  if (impl_->mtp_loaded && res.prompt_tokens > 0) {
    prev_draft = impl_->run_mtp_draft(next_tok, res.prompt_tokens - 1u);
    impl_->accum_mtp_ms = 0.0; // exclude prefill draft from decode ms/draft average
  }
  int32_t df2_cur_drafts[7] = {};
  uint32_t df2_cur_len = 0;
  uint32_t df2_cur_idx = 0;
  bool df2_prefix_alive = false;
  auto launch_df2_block = [&](int32_t anchor, uint32_t start_pos) {
    const uint32_t n_drafts = std::min<uint32_t>(7u, impl_->dflash2.config().block_size - 1u);
    const auto tdf0 = Clock::now();
    impl_->build_df2_block_embd(anchor, n_drafts);
    const bool ok = impl_->dflash2.draft(impl_->d_df2_block_embd, impl_->output_weight.d_ptr,
                                         impl_->output_weight.type, 65536u, start_pos, anchor,
                                         n_drafts, df2_cur_drafts, impl_->sc[0].stream);
    impl_->accum_df2_ms += std::chrono::duration<double, std::milli>(Clock::now() - tdf0).count();
    ++impl_->df2_calls;
    df2_cur_len = ok ? n_drafts : 0u;
    df2_cur_idx = 0u;
    df2_prefix_alive = ok;
    if (ok) {
      ++impl_->df2_blocks;
      impl_->df2_drafts += n_drafts;
    }
  };
  if (impl_->dflash2.is_loaded() && res.prompt_tokens > 0) {
    launch_df2_block(next_tok, res.prompt_tokens);
    impl_->accum_df2_ms = 0.0;
    impl_->df2_calls = 0;
    impl_->df2_blocks = 0;
    impl_->df2_drafts = 0;
    df2_cur_len = 0;
  }
  uint32_t mtp_calls = 0;
  const auto td0 = Clock::now();
  const bool use_df2_verify = (impl_->dflash2.is_loaded() && !impl_->split_mode && params.dflash2_drafts > 0u);
  if (use_df2_verify) {
    const uint32_t n_drafts = std::min<uint32_t>(params.dflash2_drafts, std::min<uint32_t>(7u, impl_->dflash2.config().block_size - 1u));
    uint32_t step = 0;
    while (step < params.max_new_tokens && pos < max_ctx) {
      if (tokenizer_.is_stop_token(next_tok)) break;
      if (!impl_->ensure_kv_capacity(std::min<uint32_t>(max_ctx, pos + Agnes31Runner::Impl::kMaxVerifyM), res.error)) {
        return res;
      }
      out_ids.push_back(next_tok);
      const std::string piece0 = tokenizer_.decode_token(next_tok);
      res.text += piece0;
      if (params.on_token && !piece0.empty() && !params.on_token(piece0)) break;
      ++step;
      if (step >= params.max_new_tokens || pos + 1u >= max_ctx) break;

      const uint32_t room = std::min<uint32_t>(n_drafts, std::min<uint32_t>(params.max_new_tokens - step, max_ctx - pos - 1u));
      if (room == 0u) break;

      // 1. Draft `room` tokens with DFlash2
      const auto tdf0 = Clock::now();
      impl_->build_df2_block_embd(next_tok, room);
      const bool dok = impl_->dflash2.draft(impl_->d_df2_block_embd, impl_->output_weight.d_ptr,
                                            impl_->output_weight.type, 65536u, pos, next_tok,
                                            room, df2_cur_drafts, impl_->sc[0].stream);
      impl_->accum_df2_ms += std::chrono::duration<double, std::milli>(Clock::now() - tdf0).count();
      ++impl_->df2_calls;
      const uint32_t m = dok ? (room + 1u) : 1u;
      if (dok) {
        ++impl_->df2_blocks;
        impl_->df2_drafts += room;
      }

      int32_t cand_toks[8] = {};
      cand_toks[0] = next_tok;
      for (uint32_t k = 0; k < m - 1u; ++k) cand_toks[k + 1u] = df2_cur_drafts[k];

      // 2. Verify all `m` tokens in parallel across Q8_0 trunk + Q6_K output head!
      int32_t out_toks[8] = {};
      if (!impl_->verify_tokens_batch(cand_toks, m, pos, out_toks, fwd_err)) {
        res.error = fwd_err;
        return res;
      }

      // 3. Count exact greedy prefix acceptance
      uint32_t accepted = 0;
      if (m > 1u && out_toks[0] == cand_toks[1]) ++impl_->df2_slot0_acc;
      while (accepted < m - 1u && out_toks[accepted] == cand_toks[accepted + 1u]) {
        ++accepted;
      }
      impl_->df2_prefix_acc += accepted;

      // 4. Push accepted taps to DFlash2 ring cache & rollback GDN/PLE on mismatch
      for (uint32_t t = 0; t <= accepted; ++t) {
        impl_->dflash2.push_context_taps(impl_->d_v_taps + t * 10240u, pos + t, impl_->sc[0].stream);
        impl_->tok_hist.push_back(cand_toks[t]);
      }
      impl_->rollback_verify_state(accepted, m, pos);

      // 5. Emit the accepted draft tokens (out_toks[0..accepted-1]) and advance next_tok to out_toks[accepted]!
      bool stopped = false;
      for (uint32_t t = 0; t < accepted; ++t) {
        const int32_t tok = out_toks[t];
        if (tokenizer_.is_stop_token(tok)) { stopped = true; break; }
        out_ids.push_back(tok);
        const std::string p = tokenizer_.decode_token(tok);
        res.text += p;
        if (params.on_token && !p.empty() && !params.on_token(p)) { stopped = true; break; }
        ++step;
      }
      pos += accepted + 1u;
      next_tok = out_toks[accepted];
      if (stopped) break;
    }
    // Flush any deferred background LRU H2D updates before returning to non-speculative paths.
    if (impl_->lru_pending && impl_->prefetch_stream != nullptr && impl_->miss_events[0] != nullptr) {
      cudaStreamWaitEvent(impl_->sc[0].stream, impl_->miss_events[0], 0);
      impl_->lru_pending = false;
    }
  } else for (uint32_t step = 0; step < params.max_new_tokens && pos < max_ctx; ++step) {
    if (!impl_->ensure_kv_capacity(pos + 1u, res.error)) {
      return res;
    }
    if (tokenizer_.is_stop_token(next_tok)) break;
    out_ids.push_back(next_tok);
    const std::string piece = tokenizer_.decode_token(next_tok);
    res.text += piece;
    if (params.on_token && !piece.empty()) {
      if (!params.on_token(piece)) break;
    }
    if (step + 1 < params.max_new_tokens && pos + 1 < max_ctx) {
      const int32_t fed_tok = next_tok;
      if (impl_->dflash2.is_loaded() && df2_cur_len == 0u) {
        launch_df2_block(fed_tok, pos);
      }
      next_tok = impl_->forward_token(fed_tok, pos, fwd_err);
      if (!fwd_err.empty()) {
        res.error = fwd_err;
        return res;
      }
      if (impl_->dflash2.is_loaded()) {
        impl_->dflash2.push_context_taps(impl_->d_df2_taps, pos, impl_->sc[0].stream);
        if (df2_cur_len > 0u) {
          if (df2_cur_idx == 0u && df2_cur_drafts[0] == next_tok) ++impl_->df2_slot0_acc;
          if (df2_prefix_alive) {
            if (df2_cur_drafts[df2_cur_idx] == next_tok) {
              ++impl_->df2_prefix_acc;
              ++df2_cur_idx;
              if (df2_cur_idx >= df2_cur_len) df2_cur_len = 0u;
            } else {
              df2_prefix_alive = false;
              df2_cur_len = 0u;
            }
          }
        }
      }
      if (impl_->mtp_loaded) {
        if (prev_draft >= 0) {
          ++impl_->mtp_drafts;
          if (prev_draft == next_tok) ++impl_->mtp_accepted;
        }
        prev_draft = impl_->run_mtp_draft(next_tok, pos);
        ++mtp_calls;
      }
    }
    ++pos;
  }
  const auto td1 = Clock::now();
  res.generated_tokens = static_cast<uint32_t>(out_ids.size());
  res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
  res.tokens_per_sec = (res.decode_ms > 0.0) ? (1000.0 * res.generated_tokens / res.decode_ms) : 0.0;
  const double denom = static_cast<double>(std::max(1u, res.generated_tokens));
  res.gpu0_ms_per_tok = impl_->accum_gpu0_ms / denom;
  res.gpu1_ms_per_tok = impl_->accum_gpu1_ms / denom;
  res.mtp_draft_count = impl_->mtp_drafts;
  res.mtp_accepted_count = impl_->mtp_accepted;
  res.mtp_ms_per_draft = (mtp_calls > 0) ? (impl_->accum_mtp_ms / static_cast<double>(mtp_calls)) : 0.0;
  res.dflash2_blocks = impl_->df2_blocks;
  res.dflash2_draft_count = impl_->df2_drafts;
  res.dflash2_prefix_accepted = impl_->df2_prefix_acc;
  res.dflash2_slot0_accepted = impl_->df2_slot0_acc;
  res.dflash2_ms_per_draft = (impl_->df2_calls > 0) ? (impl_->accum_df2_ms / static_cast<double>(impl_->df2_calls)) : 0.0;
  res.expert_cache_hits = impl_->cache_hits;
  res.expert_cache_misses = impl_->cache_misses;
  res.ok = true;
  return res;
}

} // namespace felsic::omni
