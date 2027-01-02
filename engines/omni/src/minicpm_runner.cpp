// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/minicpm_runner.hpp"

#include "felsic_kernels/moe_exec.hpp"
#include "felsic_kernels/omni_minicpm_ops.hpp"
#include "felsic_kernels/omni_mono_moe.hpp"
#include "felsic_kernels/omni_quant_dispatch.hpp"
#include "felsic_kernels/omni_qwen4_moe.hpp"
#include "felsic_kernels/omni_qwen4_ops.hpp"
#include "felsic_kernels/quant_mmvq.hpp"
#include "felsic_kernels/quant_pack.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

namespace felsic::omni {

#ifndef FELSIC_KERNELS_CUDA

struct MiniCpmRunner::Impl {};
MiniCpmRunner::~MiniCpmRunner() = default;
bool MiniCpmRunner::load(const std::string&, int, uint64_t, uint32_t, std::string& error, Agnes31KvType) {
  error = "cuda_not_enabled";
  return false;
}
void MiniCpmRunner::unload() noexcept { loaded_.store(false, std::memory_order_release); }
void MiniCpmRunner::reset_state() noexcept {}
MiniCpmGenerateResult MiniCpmRunner::generate_chat(const std::vector<ChatMessage>&, const MiniCpmGenerateParams&) {
  MiniCpmGenerateResult r;
  r.error = "cuda_not_enabled";
  return r;
}
MiniCpmGenerateResult MiniCpmRunner::generate_prompt(const std::string&, const MiniCpmGenerateParams&) {
  MiniCpmGenerateResult r;
  r.error = "cuda_not_enabled";
  return r;
}
MiniCpmGenerateResult MiniCpmRunner::generate_tokens(const std::vector<int32_t>&, const MiniCpmGenerateParams&) {
  MiniCpmGenerateResult r;
  r.error = "cuda_not_enabled";
  return r;
}
bool MiniCpmRunner::eval_logits(const std::vector<int32_t>&, std::vector<float>&, std::string& error) {
  error = "cuda_not_enabled";
  return false;
}

#else

namespace {

using namespace felsic::kernels;

constexpr uint32_t kMaxBatch = 32u;
constexpr uint32_t kMaxStageSlots = 64u;

Qwen4KvType to_kernel_kv_type(Agnes31KvType t) noexcept {
  switch (t) {
    case Agnes31KvType::FP32: return Qwen4KvType::FP32;
    case Agnes31KvType::FP16: return Qwen4KvType::FP16;
    case Agnes31KvType::Q8_0: return Qwen4KvType::Q8_0;
    case Agnes31KvType::Q5_0: return Qwen4KvType::Q5_0;
    case Agnes31KvType::Q4_0: return Qwen4KvType::Q4_0;
    default:                  return Qwen4KvType::FP32;
  }
}

struct DevTensor {
  void* ptr = nullptr;
  uint32_t type = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint64_t n_bytes = 0;
};

struct HostExpertTensor {
  const uint8_t* h_base = nullptr;
  const uint8_t* d_mapped = nullptr; // zero-copy GPU-mapped base pointer (valid for e >= resident_count)
  uint32_t type = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint64_t expert_bytes = 0;
  uint64_t total_bytes = 0;
};

struct RegisteredSpan {
  void* host_ptr = nullptr;
  uint8_t* dev_ptr = nullptr;
  size_t bytes = 0;
};

bool is_q8_1_linear_type(uint32_t ggml_type) noexcept {
  switch (ggml_type) {
    case 2u:
    case 8u:
    case 10u:
    case 11u:
    case 12u:
    case 13u:
    case 14u:
    case 23u:
      return true;
    default:
      return false;
  }
}

// Returns the longest prefix length of `s` that ends on a complete UTF-8 codepoint boundary.
size_t utf8_complete_prefix_len(const std::string& s) noexcept {
  const size_t n = s.size();
  if (n == 0) return 0;
  size_t tail = 0;
  while (tail < n && tail < 3u && (static_cast<uint8_t>(s[n - 1u - tail]) & 0xC0u) == 0x80u) {
    ++tail;
  }
  if (tail >= n) return n; // stray continuation bytes only: flush as-is
  const size_t lead_idx = n - 1u - tail;
  const uint8_t lead = static_cast<uint8_t>(s[lead_idx]);
  size_t expected = 1u;
  if ((lead & 0x80u) == 0x00u) expected = 1u;
  else if ((lead & 0xE0u) == 0xC0u) expected = 2u;
  else if ((lead & 0xF0u) == 0xE0u) expected = 3u;
  else if ((lead & 0xF8u) == 0xF0u) expected = 4u;
  else return n; // invalid lead byte: flush as-is
  const size_t have = n - lead_idx;
  return (have < expected) ? lead_idx : n;
}

struct LayerWeights {
  bool is_full_attn = false;

  // Pre-attention norm
  const float* attn_norm = nullptr;

  // GDN linear attention weights
  DevTensor attn_qkv{};
  DevTensor attn_gate{};
  DevTensor ssm_alpha{};
  DevTensor ssm_beta{};
  const float* ssm_a = nullptr;
  const float* ssm_dt = nullptr;
  const float* ssm_conv1d = nullptr;
  const float* ssm_norm = nullptr;
  DevTensor ssm_out{};

  // Full attention weights
  DevTensor attn_q{};
  DevTensor attn_k{};
  DevTensor attn_v{};
  const float* attn_q_norm = nullptr;
  const float* attn_k_norm = nullptr;
  DevTensor attn_output{};

  // Post-attention norm & MoE router + shared expert
  const float* post_attn_norm = nullptr;
  const float* ffn_gate_inp = nullptr;       // [256, 2048] F32
  const float* ffn_gate_inp_shexp = nullptr; // [2048] F32
  DevTensor shexp_gate{};
  DevTensor shexp_up{};
  DevTensor shexp_down{};

  // Routed experts (resident slabs or host-mapped + pointer tables [256])
  HostExpertTensor h_gate{}, h_up{}, h_down{};
  uint8_t* d_res_slab_g = nullptr;
  uint8_t* d_res_slab_u = nullptr;
  uint8_t* d_res_slab_d = nullptr;
  const uint8_t** d_res_tbl_g = nullptr; // [num_experts]
  const uint8_t** d_res_tbl_u = nullptr;
  const uint8_t** d_res_tbl_d = nullptr;
  uint32_t resident_count = 0;
  bool zero_copy_ok = false;

  // Recurrent / KV states
  float* d_conv_state = nullptr; // [4, 8192]
  float* d_gdn_state = nullptr;  // [32, 128, 128]
  void* d_k_cache = nullptr;     // [max_seq, kv_bytes]
  void* d_v_cache = nullptr;     // [max_seq, kv_bytes]
};

// Dispatches quantized matrix-vector / multi-column GEMM using Q8_1 __dp4a MMVQ kernels
// (with exact FP32 GEMV fallback for any rare non-Q8_1 type).
int dispatch_linear(const DevTensor& w,
                    const BlockQ8_1* d_xq,
                    const float* d_xf,
                    float* d_y,
                    uint32_t m_tokens,
                    cudaStream_t stream) noexcept {
  switch (w.type) {
    case 12u:
      return launch_mmvq_q4_k_q8_1(static_cast<const BlockQ4K*>(w.ptr), d_xq, d_y, w.rows, w.cols, m_tokens, stream);
    case 14u:
      return launch_mmvq_q6_k_q8_1(static_cast<const BlockQ6K*>(w.ptr), d_xq, d_y, w.rows, w.cols, m_tokens, stream);
    case 8u:
      return launch_mmvq_q8_0_q8_1(static_cast<const BlockQ8_0*>(w.ptr), d_xq, d_y, w.rows, w.cols, m_tokens, stream);
    case 13u:
      return launch_mmvq_q5_k_q8_1(static_cast<const BlockQ5K*>(w.ptr), d_xq, d_y, w.rows, w.cols, m_tokens, stream);
    case 11u:
      return launch_mmvq_q3_k_q8_1(static_cast<const BlockQ3K*>(w.ptr), d_xq, d_y, w.rows, w.cols, m_tokens, stream);
    case 10u:
      return launch_mmvq_q2_k_q8_1(static_cast<const BlockQ2K*>(w.ptr), d_xq, d_y, w.rows, w.cols, m_tokens, stream);
    case 23u:
      return launch_mmvq_iq4_xs_q8_1(static_cast<const BlockIQ4XS*>(w.ptr), d_xq, d_y, w.rows, w.cols, m_tokens, stream);
    case 2u:
      return launch_mmvq_q4_0_q8_1(static_cast<const BlockQ4_0*>(w.ptr), d_xq, d_y, w.rows, w.cols, m_tokens, stream);
    case 30u:
      return launch_mmvf_bf16_f32(static_cast<const uint16_t*>(w.ptr), d_xf, d_y, w.rows, w.cols, m_tokens, stream);
    default: {
      for (uint32_t t = 0u; t < m_tokens; ++t) {
        const int rc = launch_quant_gemv_f32(
            w.type, w.ptr, d_xf + static_cast<size_t>(t) * w.cols,
            d_y + static_cast<size_t>(t) * w.rows, w.rows, w.cols, stream);
        if (rc != 0) return rc;
      }
      return 0;
    }
  }
}

} // namespace

struct MiniCpmRunner::Impl {
  int device = 0;
  uint32_t max_seq = 4096;
  Qwen4KvType kv_type = Qwen4KvType::FP32;
  uint32_t num_layers = 40;
  uint32_t hidden = 2048;
  uint32_t vocab_size = 248168;
  uint32_t embed_rows = 248168;
  uint32_t logit_rows = 248168;
  uint32_t valid_vocab = 248168;
  uint32_t num_experts = 256;
  uint32_t top_k = 8;
  uint32_t moe_inter = 512;
  uint32_t shexp_inter = 512;
  float rms_eps = 1e-6f;
  float rope_freq_base = 10000000.0f;
  bool all_resident = false;
  bool zero_copy_ready = true;

  MiniCpmModel model;
  cudaStream_t stream = nullptr;
  cudaGraphExec_t decode_graph_exec = nullptr;
  uint32_t captured_attn_budget = 0xFFFFFFFFu;

  std::vector<void*> device_allocs;
  std::vector<RegisteredSpan> registered_spans;
  std::vector<LayerWeights> layers;

  // Global weights
  DevTensor token_embd{};
  const float* output_norm = nullptr;
  DevTensor output_head{};

  // Scratch & activation buffers (sized for kMaxBatch = 32)
  int32_t* d_tok_ids = nullptr;     // [kMaxBatch]
  uint32_t* d_pos = nullptr;        // [kMaxBatch]
  int32_t* d_next_tok = nullptr;    // [1]
  float* d_h_a = nullptr;           // [kMaxBatch, hidden]
  float* d_h_b = nullptr;           // [kMaxBatch, hidden]
  float* d_norm = nullptr;          // [kMaxBatch, hidden]
  BlockQ8_1* d_xq = nullptr;        // [kMaxBatch, hidden/32]
  float* d_qkv = nullptr;           // [kMaxBatch, 8192] (reused as q_gate in Full Attn)
  float* d_qkv_scr = nullptr;       // [kMaxBatch, 8192]
  float* d_z = nullptr;             // [kMaxBatch, 4096]
  float* d_alpha = nullptr;         // [kMaxBatch, 32]
  float* d_beta = nullptr;          // [kMaxBatch, 32]
  float* d_k = nullptr;             // [kMaxBatch, 512]
  float* d_v = nullptr;             // [kMaxBatch, 512]
  float* d_attn_out = nullptr;      // [kMaxBatch, 4096]
  BlockQ8_1* d_attn_xq = nullptr;   // [kMaxBatch, 4096/32]
  float* d_delta = nullptr;         // [kMaxBatch, hidden]

  float* d_router_logits = nullptr; // [kMaxBatch, num_experts]
  float* d_shexp_gate = nullptr;    // [kMaxBatch]
  int32_t* d_topk_idx = nullptr;    // [kMaxBatch, top_k]
  float* d_topk_w = nullptr;        // [kMaxBatch, top_k]
  float* d_shexp_g = nullptr;       // [kMaxBatch, shexp_inter]
  float* d_shexp_u = nullptr;       // [kMaxBatch, shexp_inter]
  BlockQ8_1* d_shexp_xq = nullptr;  // [kMaxBatch, shexp_inter/32]
  float* d_shexp_out = nullptr;     // [kMaxBatch, hidden]
  BlockQ8_1* d_moe_act_q = nullptr; // [kMaxBatch * top_k, moe_inter/32]
  float* d_moe_out = nullptr;       // [kMaxBatch, hidden]

  // Indirect routing / CSR / zero-copy staging scratch
  const uint8_t** d_route_ptrs24 = nullptr; // [3 * top_k]
  const uint8_t** d_miss_g = nullptr;       // [kMaxStageSlots]
  const uint8_t** d_miss_u = nullptr;       // [kMaxStageSlots]
  const uint8_t** d_miss_d = nullptr;       // [kMaxStageSlots]
  const uint8_t** d_csr_ptrs_g = nullptr;   // [num_experts]
  const uint8_t** d_csr_ptrs_u = nullptr;   // [num_experts]
  const uint8_t** d_csr_ptrs_d = nullptr;   // [num_experts]
  uint32_t* d_csr_counts = nullptr;         // [num_experts]
  uint32_t* d_csr_offsets = nullptr;        // [num_experts + 1]
  uint32_t* d_csr_cursors = nullptr;        // [num_experts]
  uint32_t* d_csr_tokens = nullptr;         // [kMaxBatch * top_k]
  float* d_csr_weights = nullptr;           // [kMaxBatch * top_k]
  uint32_t* d_miss_counter = nullptr;       // [1]
  uint8_t* d_stage_g = nullptr;             // [kMaxStageSlots * max_g_bytes]
  uint8_t* d_stage_u = nullptr;
  uint8_t* d_stage_d = nullptr;

  float* d_logits = nullptr;        // [vocab_size]
  float* d_argmax_vals = nullptr;   // [128]
  int32_t* d_argmax_idxs = nullptr; // [128]

  // Pinned host staging for async token/pos H2D, next_tok D2H, and host-staged MoE fallback
  struct PinnedIo {
    int32_t tok_ids[kMaxBatch];
    uint32_t pos[kMaxBatch];
    int32_t next_tok;
    int32_t topk_idx[16];
    uint32_t csr_offsets[257];
    const uint8_t* route_ptrs[48];
    const uint8_t* csr_ptrs_g[256];
    const uint8_t* csr_ptrs_u[256];
    const uint8_t* csr_ptrs_d[256];
  };
  PinnedIo* h_io = nullptr;

  uint64_t total_hits = 0;
  uint64_t total_misses = 0;

  void* alloc_dev(size_t bytes, uint64_t& counter, std::string& error) {
    void* p = nullptr;
    const cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) {
      error = std::string("cudaMalloc_failed:") + cudaGetErrorString(err);
      return nullptr;
    }
    device_allocs.push_back(p);
    counter += bytes;
    return p;
  }

  bool upload_raw(const std::string& name,
                  DevTensor& out,
                  uint32_t expected_cols,
                  uint32_t expected_rows,
                  uint64_t& counter,
                  std::string& error) {
    const TensorView* tv = model.find_tensor(name);
    if (!tv) {
      error = "missing_tensor:" + name;
      return false;
    }
    const uint64_t cols = tv->ne0();
    const uint64_t rows = tv->ne1();
    if (cols == 0ULL || rows == 0ULL || cols > 0xFFFFFFFFULL || rows > 0xFFFFFFFFULL ||
        (expected_cols != 0u && cols != expected_cols) ||
        (expected_rows != 0u && rows != expected_rows)) {
      error = "tensor_shape_mismatch:" + name;
      return false;
    }
    const uint64_t rb = minicpm_quant_row_bytes(tv->ggml_type, static_cast<uint32_t>(cols));
    if (rb > 0ULL && rb * rows > tv->n_bytes) {
      error = "tensor_bytes_truncated:" + name;
      return false;
    }
    void* p = alloc_dev(static_cast<size_t>(tv->n_bytes), counter, error);
    if (!p) return false;
    const cudaError_t err = cudaMemcpy(p, tv->data, static_cast<size_t>(tv->n_bytes), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
      error = std::string("cudaMemcpy_failed:") + name + ":" + cudaGetErrorString(err);
      return false;
    }
    out.ptr = p;
    out.type = tv->ggml_type;
    out.cols = static_cast<uint32_t>(cols);
    out.rows = static_cast<uint32_t>(rows);
    out.n_bytes = tv->n_bytes;
    return true;
  }

  bool upload_f32(const std::string& name,
                  const float** out,
                  uint64_t expected_elems,
                  uint64_t& counter,
                  std::string& error) {
    const TensorView* tv = model.find_tensor(name);
    if (!tv) {
      error = "missing_tensor:" + name;
      return false;
    }
    if (tv->ggml_type != 0u) {
      error = "expected_f32_tensor:" + name;
      return false;
    }
    if (expected_elems > 0ULL && tv->n_bytes < expected_elems * sizeof(float)) {
      error = "f32_tensor_size_mismatch:" + name;
      return false;
    }
    void* p = alloc_dev(static_cast<size_t>(tv->n_bytes), counter, error);
    if (!p) return false;
    const cudaError_t err = cudaMemcpy(p, tv->data, static_cast<size_t>(tv->n_bytes), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
      error = std::string("cudaMemcpy_failed:") + name;
      return false;
    }
    *out = static_cast<const float*>(p);
    return true;
  }

  void destroy_decode_graph() noexcept {
    if (decode_graph_exec) {
      (void)cudaGraphExecDestroy(decode_graph_exec);
      decode_graph_exec = nullptr;
    }
    captured_attn_budget = 0xFFFFFFFFu;
  }

  void release_all() noexcept {
    (void)cudaSetDevice(device);
    if (stream) (void)cudaStreamSynchronize(stream);
    destroy_decode_graph();

    for (const auto& sp : registered_spans) {
      if (sp.host_ptr) {
        (void)cudaHostUnregister(sp.host_ptr);
      }
    }
    registered_spans.clear();
    layers.clear();
    for (void* p : device_allocs) {
      if (p) (void)cudaFree(p);
    }
    device_allocs.clear();
    if (h_io) {
      (void)cudaFreeHost(h_io);
      h_io = nullptr;
    }
    if (stream) {
      (void)cudaStreamDestroy(stream);
      stream = nullptr;
    }
    model.close();
  }

  int run_layer_decode(uint32_t l, float*& h_cur, float*& h_alt, uint32_t attn_budget) noexcept {
    const auto& ly = layers[l];
    int rc = launch_fused_rmsnorm_q8_1_f32(h_cur, nullptr, ly.attn_norm, nullptr, d_norm, d_xq, 1u, hidden, rms_eps, stream);
    if (rc != 0) return rc;

    if (!ly.is_full_attn) {
      if ((rc = dispatch_linear(ly.attn_qkv, d_xq, d_norm, d_qkv, 1u, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.attn_gate, d_xq, d_norm, d_z, 1u, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.ssm_alpha, d_xq, d_norm, d_alpha, 1u, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.ssm_beta, d_xq, d_norm, d_beta, 1u, stream)) != 0) return rc;
      if ((rc = launch_minicpm_gdn_step_f32(d_qkv, d_z, d_alpha, d_beta, ly.ssm_conv1d, ly.ssm_a,
                                            ly.ssm_dt, ly.ssm_norm, ly.d_conv_state, ly.d_gdn_state,
                                            d_qkv_scr, d_attn_out, rms_eps, stream)) != 0) {
        return rc;
      }
      if ((rc = launch_quantize_f32_to_q8_1(d_attn_out, d_attn_xq, 1u, 4096u, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.ssm_out, d_attn_xq, d_attn_out, d_delta, 1u, stream)) != 0) return rc;
    } else {
      if ((rc = dispatch_linear(ly.attn_q, d_xq, d_norm, d_qkv, 1u, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.attn_k, d_xq, d_norm, d_k, 1u, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.attn_v, d_xq, d_norm, d_v, 1u, stream)) != 0) return rc;
      if ((rc = launch_qwen4_attn_step_dpos_kv(d_qkv, d_k, d_v, ly.attn_q_norm, ly.attn_k_norm,
                                               ly.d_k_cache, ly.d_v_cache, d_attn_out, d_pos, max_seq,
                                               kv_type, rope_freq_base, rms_eps, stream, attn_budget)) != 0) {
        return rc;
      }
      if ((rc = launch_quantize_f32_to_q8_1(d_attn_out, d_attn_xq, 1u, 4096u, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.attn_output, d_attn_xq, d_attn_out, d_delta, 1u, stream)) != 0) return rc;
    }

    // Fused attention residual + post-attention RMSNorm + Q8_1 (ping-pong h_cur -> h_alt, zero alias!)
    if ((rc = launch_fused_rmsnorm_q8_1_f32(h_cur, d_delta, ly.post_attn_norm, h_alt, d_norm, d_xq,
                                            1u, hidden, rms_eps, stream)) != 0) {
      return rc;
    }
    std::swap(h_cur, h_alt);

    // Router + Shared Expert Gate + Softmax Top-8
    if ((rc = launch_qwen4_router_shexp_gate_batch_f32(ly.ffn_gate_inp, ly.ffn_gate_inp_shexp, d_norm,
                                                       d_router_logits, d_shexp_gate, 1u, num_experts, hidden, stream)) != 0) {
      return rc;
    }
    if ((rc = launch_moe_router_softmax_topk_fast(d_router_logits, 1u, num_experts, top_k,
                                                  d_topk_idx, d_topk_w, stream)) != 0) {
      return rc;
    }

    // Shared expert (reuses d_xq!)
    if ((rc = dispatch_linear(ly.shexp_gate, d_xq, d_norm, d_shexp_g, 1u, stream)) != 0) return rc;
    if ((rc = dispatch_linear(ly.shexp_up, d_xq, d_norm, d_shexp_u, 1u, stream)) != 0) return rc;
    if (is_q8_1_linear_type(ly.shexp_down.type)) {
      if ((rc = launch_fused_swiglu_q8_1_f32(d_shexp_g, d_shexp_u, d_shexp_xq, 1u, shexp_inter, 0.0f, stream)) != 0) return rc;
    } else {
      if ((rc = launch_minicpm_swiglu_inplace_f32(d_shexp_g, d_shexp_u, 1u, shexp_inter, stream)) != 0) return rc;
    }
    if ((rc = dispatch_linear(ly.shexp_down, d_shexp_xq, d_shexp_g, d_shexp_out, 1u, stream)) != 0) return rc;

    // Routed MoE (pointer-table lookup + zero-copy pull or host-staged H2D fallback if partially resident)
    if (ly.resident_count == num_experts || ly.zero_copy_ok) {
      const uint8_t* hg = ly.h_gate.d_mapped ? ly.h_gate.d_mapped : ly.d_res_slab_g;
      const uint8_t* hu = ly.h_up.d_mapped ? ly.h_up.d_mapped : ly.d_res_slab_u;
      const uint8_t* hd = ly.h_down.d_mapped ? ly.h_down.d_mapped : ly.d_res_slab_d;
      if (!launch_mono_moe_route_split_3(d_topk_idx, ly.d_res_tbl_g, ly.d_res_tbl_u, ly.d_res_tbl_d,
                                         hg, hu, hd, d_stage_g, d_stage_u, d_stage_d,
                                         ly.h_gate.expert_bytes, ly.h_up.expert_bytes, ly.h_down.expert_bytes,
                                         num_experts, top_k, d_route_ptrs24, d_miss_g, d_miss_u, d_miss_d, stream)) {
        return -1;
      }
      if (ly.resident_count < num_experts) {
        if (!launch_mono_moe_pull_zero_copy_3(d_miss_g, d_miss_u, d_miss_d,
                                              d_stage_g, d_stage_u, d_stage_d,
                                              ly.h_gate.expert_bytes, ly.h_up.expert_bytes, ly.h_down.expert_bytes,
                                              top_k, stream)) {
          return -2;
        }
      }
    } else {
      if (cudaMemcpyAsync(h_io->topk_idx, d_topk_idx, top_k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        return -4;
      }
      uint32_t slot = 0u;
      for (uint32_t k = 0u; k < top_k; ++k) {
        const int32_t ei = h_io->topk_idx[k];
        if (ei < 0 || static_cast<uint32_t>(ei) >= num_experts) {
          h_io->route_ptrs[k] = nullptr;
          h_io->route_ptrs[top_k + k] = nullptr;
          h_io->route_ptrs[2u * top_k + k] = nullptr;
          continue;
        }
        const uint32_t e = static_cast<uint32_t>(ei);
        if (e < ly.resident_count) {
          h_io->route_ptrs[k] = ly.d_res_slab_g + static_cast<size_t>(e) * ly.h_gate.expert_bytes;
          h_io->route_ptrs[top_k + k] = ly.d_res_slab_u + static_cast<size_t>(e) * ly.h_up.expert_bytes;
          h_io->route_ptrs[2u * top_k + k] = ly.d_res_slab_d + static_cast<size_t>(e) * ly.h_down.expert_bytes;
        } else {
          if (slot >= kMaxStageSlots) return -5;
          uint8_t* sg = d_stage_g + static_cast<size_t>(slot) * ly.h_gate.expert_bytes;
          uint8_t* su = d_stage_u + static_cast<size_t>(slot) * ly.h_up.expert_bytes;
          uint8_t* sd = d_stage_d + static_cast<size_t>(slot) * ly.h_down.expert_bytes;
          if (cudaMemcpyAsync(sg, ly.h_gate.h_base + static_cast<size_t>(e) * ly.h_gate.expert_bytes,
                              static_cast<size_t>(ly.h_gate.expert_bytes), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
              cudaMemcpyAsync(su, ly.h_up.h_base + static_cast<size_t>(e) * ly.h_up.expert_bytes,
                              static_cast<size_t>(ly.h_up.expert_bytes), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
              cudaMemcpyAsync(sd, ly.h_down.h_base + static_cast<size_t>(e) * ly.h_down.expert_bytes,
                              static_cast<size_t>(ly.h_down.expert_bytes), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return -6;
          }
          h_io->route_ptrs[k] = sg;
          h_io->route_ptrs[top_k + k] = su;
          h_io->route_ptrs[2u * top_k + k] = sd;
          ++slot;
        }
      }
      if (cudaMemcpyAsync(d_route_ptrs24, h_io->route_ptrs, 3u * top_k * sizeof(uint8_t*),
                          cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return -7;
      }
    }

    const uint8_t* const* g_ptrs = d_route_ptrs24;
    const uint8_t* const* u_ptrs = d_route_ptrs24 + top_k;
    const uint8_t* const* d_ptrs = d_route_ptrs24 + 2u * top_k;

    if ((rc = launch_minicpm_moe_gate_up_swiglu_q8_1(ly.h_gate.type, g_ptrs, ly.h_up.type, u_ptrs,
                                                     d_xq, d_moe_act_q, top_k, hidden, moe_inter, stream)) != 0) {
      return rc;
    }
    // Fused MoE Down + Weighted Sum + Residual + Gated Shared Expert -> h_alt!
    if ((rc = launch_minicpm_moe_down_sum_q8_1(ly.h_down.type, d_ptrs, d_topk_w, d_moe_act_q, h_alt,
                                               top_k, hidden, moe_inter, h_cur, d_shexp_out, d_shexp_gate, stream)) != 0) {
      return rc;
    }
    std::swap(h_cur, h_alt);
    return 0;
  }

  int run_decode_pipeline(uint32_t attn_budget) noexcept {
    int rc = launch_minicpm_embed_lookup_f32(token_embd.type, token_embd.ptr, d_tok_ids, d_h_a,
                                             1u, embed_rows, hidden, stream);
    if (rc != 0) return rc;

    float* h_cur = d_h_a;
    float* h_alt = d_h_b;
    for (uint32_t l = 0u; l < num_layers; ++l) {
      rc = run_layer_decode(l, h_cur, h_alt, attn_budget);
      if (rc != 0) return rc;
    }

    if ((rc = launch_fused_rmsnorm_q8_1_f32(h_cur, nullptr, output_norm, nullptr, d_norm, d_xq,
                                            1u, hidden, rms_eps, stream)) != 0) {
      return rc;
    }
    if ((rc = dispatch_linear(output_head, d_xq, d_norm, d_logits, 1u, stream)) != 0) return rc;
    return launch_argmax_f32(d_logits, valid_vocab, d_next_tok, stream, d_argmax_vals, d_argmax_idxs, 128u);
  }

  bool ensure_decode_graph(uint32_t attn_budget, std::string& error) {
    if (decode_graph_exec && captured_attn_budget == attn_budget) return true;
    destroy_decode_graph();

    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
      error = std::string("graph_begin_capture_failed:") + cudaGetErrorString(err);
      return false;
    }
    const int rc = run_decode_pipeline(attn_budget);
    cudaGraph_t graph = nullptr;
    err = cudaStreamEndCapture(stream, &graph);
    if (rc != 0 || err != cudaSuccess || !graph) {
      if (graph) (void)cudaGraphDestroy(graph);
      error = "graph_capture_failed";
      return false;
    }
    err = cudaGraphInstantiate(&decode_graph_exec, graph, nullptr, nullptr, 0);
    (void)cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
      decode_graph_exec = nullptr;
      error = std::string("graph_instantiate_failed:") + cudaGetErrorString(err);
      return false;
    }
    captured_attn_budget = attn_budget;
    return true;
  }

  int run_prefill_chunk(const int32_t* tok_ids,
                        uint32_t m_tokens,
                        uint32_t start_pos,
                        bool compute_last_logits,
                        uint32_t attn_budget) noexcept {
    if (!h_io || m_tokens == 0u || m_tokens > kMaxBatch) return -11;
    std::memcpy(h_io->tok_ids, tok_ids, m_tokens * sizeof(int32_t));
    for (uint32_t i = 0u; i < m_tokens; ++i) h_io->pos[i] = start_pos + i;

    if (cudaMemcpyAsync(d_tok_ids, h_io->tok_ids, m_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_pos, h_io->pos, m_tokens * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      return -10;
    }

    if (m_tokens == 1u) {
      int rc = launch_minicpm_embed_lookup_f32(token_embd.type, token_embd.ptr, d_tok_ids, d_h_a,
                                               1u, embed_rows, hidden, stream);
      if (rc != 0) return rc;
      float* h_cur = d_h_a;
      float* h_alt = d_h_b;
      for (uint32_t l = 0u; l < num_layers; ++l) {
        if ((rc = run_layer_decode(l, h_cur, h_alt, attn_budget)) != 0) return rc;
      }
      if (compute_last_logits) {
        if ((rc = launch_fused_rmsnorm_q8_1_f32(h_cur, nullptr, output_norm, nullptr, d_norm, d_xq,
                                                1u, hidden, rms_eps, stream)) != 0) return rc;
        if ((rc = dispatch_linear(output_head, d_xq, d_norm, d_logits, 1u, stream)) != 0) return rc;
        if ((rc = launch_argmax_f32(d_logits, valid_vocab, d_next_tok, stream, d_argmax_vals, d_argmax_idxs, 128u)) != 0) return rc;
      }
      return 0;
    }

    int rc = launch_minicpm_embed_lookup_f32(token_embd.type, token_embd.ptr, d_tok_ids, d_h_a,
                                             m_tokens, embed_rows, hidden, stream);
    if (rc != 0) return rc;

    float* h_cur = d_h_a;
    float* h_alt = d_h_b;
    for (uint32_t l = 0u; l < num_layers; ++l) {
      const auto& ly = layers[l];
      if ((rc = launch_fused_rmsnorm_q8_1_f32(h_cur, nullptr, ly.attn_norm, nullptr, d_norm, d_xq,
                                              m_tokens, hidden, rms_eps, stream)) != 0) return rc;

      if (!ly.is_full_attn) {
        if ((rc = dispatch_linear(ly.attn_qkv, d_xq, d_norm, d_qkv, m_tokens, stream)) != 0) return rc;
        if ((rc = dispatch_linear(ly.attn_gate, d_xq, d_norm, d_z, m_tokens, stream)) != 0) return rc;
        if ((rc = dispatch_linear(ly.ssm_alpha, d_xq, d_norm, d_alpha, m_tokens, stream)) != 0) return rc;
        if ((rc = dispatch_linear(ly.ssm_beta, d_xq, d_norm, d_beta, m_tokens, stream)) != 0) return rc;
        if ((rc = launch_minicpm_gdn_prefill_f32(d_qkv, d_z, d_alpha, d_beta, ly.ssm_conv1d, ly.ssm_a,
                                                 ly.ssm_dt, ly.ssm_norm, ly.d_conv_state, ly.d_gdn_state,
                                                 d_qkv_scr, d_attn_out, m_tokens, rms_eps, stream)) != 0) return rc;
        if ((rc = launch_quantize_f32_to_q8_1(d_attn_out, d_attn_xq, m_tokens, 4096u, stream)) != 0) return rc;
        if ((rc = dispatch_linear(ly.ssm_out, d_attn_xq, d_attn_out, d_delta, m_tokens, stream)) != 0) return rc;
      } else {
        if ((rc = dispatch_linear(ly.attn_q, d_xq, d_norm, d_qkv, m_tokens, stream)) != 0) return rc;
        if ((rc = dispatch_linear(ly.attn_k, d_xq, d_norm, d_k, m_tokens, stream)) != 0) return rc;
        if ((rc = dispatch_linear(ly.attn_v, d_xq, d_norm, d_v, m_tokens, stream)) != 0) return rc;
        if ((rc = launch_qwen4_attn_prefill_kv(d_qkv, d_k, d_v, ly.attn_q_norm, ly.attn_k_norm,
                                               ly.d_k_cache, ly.d_v_cache, d_attn_out, d_pos, m_tokens,
                                               max_seq, kv_type, rope_freq_base, rms_eps, stream, attn_budget)) != 0) return rc;
        if ((rc = launch_quantize_f32_to_q8_1(d_attn_out, d_attn_xq, m_tokens, 4096u, stream)) != 0) return rc;
        if ((rc = dispatch_linear(ly.attn_output, d_attn_xq, d_attn_out, d_delta, m_tokens, stream)) != 0) return rc;
      }

      if ((rc = launch_fused_rmsnorm_q8_1_f32(h_cur, d_delta, ly.post_attn_norm, h_alt, d_norm, d_xq,
                                              m_tokens, hidden, rms_eps, stream)) != 0) return rc;
      std::swap(h_cur, h_alt);

      if ((rc = launch_qwen4_router_shexp_gate_batch_f32(ly.ffn_gate_inp, ly.ffn_gate_inp_shexp, d_norm,
                                                         d_router_logits, d_shexp_gate, m_tokens,
                                                         num_experts, hidden, stream)) != 0) return rc;
      if ((rc = launch_moe_router_softmax_topk_fast(d_router_logits, m_tokens, num_experts, top_k,
                                                    d_topk_idx, d_topk_w, stream)) != 0) return rc;

      // Shared expert
      if ((rc = dispatch_linear(ly.shexp_gate, d_xq, d_norm, d_shexp_g, m_tokens, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.shexp_up, d_xq, d_norm, d_shexp_u, m_tokens, stream)) != 0) return rc;
      if (is_q8_1_linear_type(ly.shexp_down.type)) {
        if ((rc = launch_fused_swiglu_q8_1_f32(d_shexp_g, d_shexp_u, d_shexp_xq, m_tokens, shexp_inter, 0.0f, stream)) != 0) return rc;
      } else {
        if ((rc = launch_minicpm_swiglu_inplace_f32(d_shexp_g, d_shexp_u, m_tokens, shexp_inter, stream)) != 0) return rc;
      }
      if ((rc = dispatch_linear(ly.shexp_down, d_shexp_xq, d_shexp_g, d_shexp_out, m_tokens, stream)) != 0) return rc;

      // CSR-grouped MoE across all m_tokens
      if ((rc = launch_qwen4_moe_block_list_build(d_topk_idx, d_topk_w, num_experts, m_tokens, top_k,
                                                  d_csr_counts, d_csr_offsets, d_csr_cursors,
                                                  d_csr_tokens, d_csr_weights, stream)) != 0) return rc;

      const uint8_t* const* g_ptrs_e = ly.d_res_tbl_g;
      const uint8_t* const* u_ptrs_e = ly.d_res_tbl_u;
      const uint8_t* const* d_ptrs_e = ly.d_res_tbl_d;
      if (ly.resident_count < num_experts) {
        if (ly.zero_copy_ok) {
          const uint8_t* hg = ly.h_gate.d_mapped ? ly.h_gate.d_mapped : ly.d_res_slab_g;
          const uint8_t* hu = ly.h_up.d_mapped ? ly.h_up.d_mapped : ly.d_res_slab_u;
          const uint8_t* hd = ly.h_down.d_mapped ? ly.h_down.d_mapped : ly.d_res_slab_d;
          if (!launch_mono_moe_route_by_eid_3(d_csr_offsets, ly.d_res_tbl_g, ly.d_res_tbl_u, ly.d_res_tbl_d,
                                              hg, hu, hd, d_stage_g, d_stage_u, d_stage_d,
                                              ly.h_gate.expert_bytes, ly.h_up.expert_bytes, ly.h_down.expert_bytes,
                                              num_experts, kMaxStageSlots, d_miss_counter,
                                              d_csr_ptrs_g, d_csr_ptrs_u, d_csr_ptrs_d,
                                              d_miss_g, d_miss_u, d_miss_d, stream) ||
              !launch_mono_moe_pull_zero_copy_3(d_miss_g, d_miss_u, d_miss_d,
                                                d_stage_g, d_stage_u, d_stage_d,
                                                ly.h_gate.expert_bytes, ly.h_up.expert_bytes, ly.h_down.expert_bytes,
                                                kMaxStageSlots, stream)) {
            return -3;
          }
        } else {
          if (cudaMemcpyAsync(h_io->csr_offsets, d_csr_offsets, (num_experts + 1u) * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
              cudaStreamSynchronize(stream) != cudaSuccess) {
            return -8;
          }
          uint32_t slot = 0u;
          for (uint32_t e = 0u; e < num_experts; ++e) {
            if (h_io->csr_offsets[e] == h_io->csr_offsets[e + 1u]) {
              h_io->csr_ptrs_g[e] = nullptr;
              h_io->csr_ptrs_u[e] = nullptr;
              h_io->csr_ptrs_d[e] = nullptr;
            } else if (e < ly.resident_count) {
              h_io->csr_ptrs_g[e] = ly.d_res_slab_g + static_cast<size_t>(e) * ly.h_gate.expert_bytes;
              h_io->csr_ptrs_u[e] = ly.d_res_slab_u + static_cast<size_t>(e) * ly.h_up.expert_bytes;
              h_io->csr_ptrs_d[e] = ly.d_res_slab_d + static_cast<size_t>(e) * ly.h_down.expert_bytes;
            } else {
              if (slot >= kMaxStageSlots) return -9;
              uint8_t* sg = d_stage_g + static_cast<size_t>(slot) * ly.h_gate.expert_bytes;
              uint8_t* su = d_stage_u + static_cast<size_t>(slot) * ly.h_up.expert_bytes;
              uint8_t* sd = d_stage_d + static_cast<size_t>(slot) * ly.h_down.expert_bytes;
              if (cudaMemcpyAsync(sg, ly.h_gate.h_base + static_cast<size_t>(e) * ly.h_gate.expert_bytes,
                                  static_cast<size_t>(ly.h_gate.expert_bytes), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                  cudaMemcpyAsync(su, ly.h_up.h_base + static_cast<size_t>(e) * ly.h_up.expert_bytes,
                                  static_cast<size_t>(ly.h_up.expert_bytes), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                  cudaMemcpyAsync(sd, ly.h_down.h_base + static_cast<size_t>(e) * ly.h_down.expert_bytes,
                                  static_cast<size_t>(ly.h_down.expert_bytes), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return -10;
              }
              h_io->csr_ptrs_g[e] = sg;
              h_io->csr_ptrs_u[e] = su;
              h_io->csr_ptrs_d[e] = sd;
              ++slot;
            }
          }
          const size_t tb = static_cast<size_t>(num_experts) * sizeof(uint8_t*);
          if (cudaMemcpyAsync(d_csr_ptrs_g, h_io->csr_ptrs_g, tb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
              cudaMemcpyAsync(d_csr_ptrs_u, h_io->csr_ptrs_u, tb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
              cudaMemcpyAsync(d_csr_ptrs_d, h_io->csr_ptrs_d, tb, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return -12;
          }
        }
        g_ptrs_e = d_csr_ptrs_g;
        u_ptrs_e = d_csr_ptrs_u;
        d_ptrs_e = d_csr_ptrs_d;
      }

      if ((rc = launch_minicpm_moe_gate_up_swiglu_csr_q8_1(ly.h_gate.type, g_ptrs_e, ly.h_up.type, u_ptrs_e,
                                                           d_csr_offsets, d_csr_tokens, num_experts,
                                                           d_xq, d_moe_act_q, hidden, moe_inter, stream)) != 0) return rc;
      if ((rc = launch_minicpm_moe_down_sum_csr_q8_1(ly.h_down.type, d_ptrs_e, d_csr_offsets, d_csr_tokens,
                                                     d_csr_weights, num_experts, m_tokens, d_moe_act_q,
                                                     d_moe_out, hidden, moe_inter, stream)) != 0) return rc;
      if ((rc = launch_minicpm_residual_shexp_combine_f32(h_cur, d_moe_out, d_shexp_out, d_shexp_gate,
                                                          m_tokens, hidden, stream)) != 0) return rc;
    }

    if (compute_last_logits) {
      const float* h_last = h_cur + static_cast<size_t>(m_tokens - 1u) * hidden;
      if ((rc = launch_fused_rmsnorm_q8_1_f32(h_last, nullptr, output_norm, nullptr, d_norm, d_xq,
                                              1u, hidden, rms_eps, stream)) != 0) return rc;
      if ((rc = dispatch_linear(output_head, d_xq, d_norm, d_logits, 1u, stream)) != 0) return rc;
      if ((rc = launch_argmax_f32(d_logits, valid_vocab, d_next_tok, stream, d_argmax_vals, d_argmax_idxs, 128u)) != 0) return rc;
    }
    return 0;
  }
};

MiniCpmRunner::~MiniCpmRunner() {
  unload();
}

void MiniCpmRunner::unload() noexcept {
  loaded_.store(false, std::memory_order_release);
  if (impl_) {
    impl_->release_all();
    delete impl_;
    impl_ = nullptr;
  }
  trunk_vram_bytes_ = 0;
  state_vram_bytes_ = 0;
  expert_vram_bytes_ = 0;
  all_experts_resident_ = false;
}

bool MiniCpmRunner::load(const std::string& gguf_path,
                         int device_index,
                         uint64_t expert_cache_bytes,
                         uint32_t max_seq_len,
                         std::string& error,
                         Agnes31KvType kv_type) {
  unload();
  auto im = std::make_unique<Impl>();
  im->device = device_index;
  im->max_seq = std::clamp<uint32_t>(max_seq_len, 256u, 32768u);
  im->kv_type = to_kernel_kv_type(kv_type);

  if (!im->model.open(gguf_path, error)) return false;
  const auto& m = im->model.meta();
  if (m.block_count == 0u || m.embedding_length != 2048u || m.head_count != 16u ||
      m.head_count_kv != 2u || m.key_length != 256u || m.value_length != 256u ||
      m.rope_dimension_count != 64u || m.ssm_conv_kernel != 4u || m.ssm_state_size != 128u ||
      m.ssm_group_count != 16u || m.ssm_time_step_rank != 32u || m.ssm_inner_size != 4096u ||
      m.expert_count == 0u || m.expert_count > 256u ||
      m.expert_used_count == 0u || m.expert_used_count > std::min<uint32_t>(16u, m.expert_count) ||
      m.expert_ffn_length == 0u || (m.expert_ffn_length % 256u) != 0u || m.expert_ffn_length > 4096u ||
      m.shared_expert_ffn_length == 0u || (m.shared_expert_ffn_length % 32u) != 0u ||
      !std::isfinite(m.rms_eps) || m.rms_eps < 0.0f ||
      !std::isfinite(m.rope_freq_base) || m.rope_freq_base <= 0.0f) {
    error = "unsupported_minicpm_geometry";
    return false;
  }
  if (!tokenizer_.init(m.tokens, m.merges, m.token_types, m.bos_token_id, m.eos_token_id,
                       m.pad_token_id, m.chat_template, error)) {
    return false;
  }

  im->num_layers = m.block_count;
  im->hidden = m.embedding_length;
  im->vocab_size = static_cast<uint32_t>(m.tokens.size());
  im->num_experts = m.expert_count;
  im->top_k = m.expert_used_count;
  im->moe_inter = m.expert_ffn_length;
  im->shexp_inter = m.shared_expert_ffn_length;
  im->rms_eps = m.rms_eps;
  im->rope_freq_base = m.rope_freq_base;

  if (cudaSetDevice(im->device) != cudaSuccess) {
    error = "cudaSetDevice_failed";
    return false;
  }
  if (cudaStreamCreateWithFlags(&im->stream, cudaStreamNonBlocking) != cudaSuccess) {
    error = "cudaStreamCreate_failed";
    return false;
  }
  if (cudaHostAlloc(&im->h_io, sizeof(Impl::PinnedIo), cudaHostAllocDefault) != cudaSuccess) {
    error = "cudaHostAlloc_io_failed";
    im->release_all();
    return false;
  }

  uint64_t trunk_b = 0;
  uint64_t state_b = 0;
  uint64_t exp_b = 0;

  if (!im->upload_raw("token_embd.weight", im->token_embd, im->hidden, 0u, trunk_b, error) ||
      !im->upload_f32("output_norm.weight", &im->output_norm, im->hidden, trunk_b, error) ||
      !im->upload_raw("output.weight", im->output_head, im->hidden, 0u, trunk_b, error)) {
    im->release_all();
    return false;
  }
  if (minicpm_quant_row_bytes(im->token_embd.type, im->hidden) == 0ULL) {
    error = "unsupported_token_embd_quant";
    im->release_all();
    return false;
  }
  im->embed_rows = im->token_embd.rows;
  im->logit_rows = im->output_head.rows;
  im->valid_vocab = std::min(im->vocab_size, im->logit_rows);
  if (im->embed_rows == 0u || im->valid_vocab == 0u) {
    error = "invalid_vocab_dimensions";
    im->release_all();
    return false;
  }

  im->layers.resize(im->num_layers);
  uint64_t total_experts_bytes = 0;
  uint64_t max_g_eb = 0, max_u_eb = 0, max_d_eb = 0;

  // Phase 1: Upload all trunk & attention & shared-expert weights + allocate states
  const uint64_t kv_bytes_per_tok = qwen4_kv_bytes_per_token(im->kv_type);
  for (uint32_t l = 0u; l < im->num_layers; ++l) {
    auto& ly = im->layers[l];
    ly.is_full_attn = m.is_full_attention_layer(l);
    const std::string p = "blk." + std::to_string(l) + ".";

    bool ok = im->upload_f32(p + "attn_norm.weight", &ly.attn_norm, im->hidden, trunk_b, error) &&
              im->upload_f32(p + "post_attention_norm.weight", &ly.post_attn_norm, im->hidden, trunk_b, error) &&
              im->upload_f32(p + "ffn_gate_inp.weight", &ly.ffn_gate_inp,
                             static_cast<uint64_t>(im->num_experts) * im->hidden, trunk_b, error) &&
              im->upload_f32(p + "ffn_gate_inp_shexp.weight", &ly.ffn_gate_inp_shexp, im->hidden, trunk_b, error) &&
              im->upload_raw(p + "ffn_gate_shexp.weight", ly.shexp_gate, im->hidden, im->shexp_inter, trunk_b, error) &&
              im->upload_raw(p + "ffn_up_shexp.weight", ly.shexp_up, im->hidden, im->shexp_inter, trunk_b, error) &&
              im->upload_raw(p + "ffn_down_shexp.weight", ly.shexp_down, im->shexp_inter, im->hidden, trunk_b, error);
    if (!ok) { im->release_all(); return false; }

    if (!ly.is_full_attn) {
      ok = im->upload_raw(p + "attn_qkv.weight", ly.attn_qkv, im->hidden, 8192u, trunk_b, error) &&
           im->upload_raw(p + "attn_gate.weight", ly.attn_gate, im->hidden, 4096u, trunk_b, error) &&
           im->upload_raw(p + "ssm_alpha.weight", ly.ssm_alpha, im->hidden, 32u, trunk_b, error) &&
           im->upload_raw(p + "ssm_beta.weight", ly.ssm_beta, im->hidden, 32u, trunk_b, error) &&
           im->upload_f32(p + "ssm_a", &ly.ssm_a, 32ULL, trunk_b, error) &&
           im->upload_f32(p + "ssm_dt.bias", &ly.ssm_dt, 32ULL, trunk_b, error) &&
           im->upload_f32(p + "ssm_conv1d.weight", &ly.ssm_conv1d, 8192ULL * 4ULL, trunk_b, error) &&
           im->upload_f32(p + "ssm_norm.weight", &ly.ssm_norm, 128ULL, trunk_b, error) &&
           im->upload_raw(p + "ssm_out.weight", ly.ssm_out, 4096u, im->hidden, trunk_b, error);
      if (!ok) { im->release_all(); return false; }

      ly.d_conv_state = static_cast<float*>(im->alloc_dev(4ULL * 8192ULL * sizeof(float), state_b, error));
      ly.d_gdn_state = static_cast<float*>(im->alloc_dev(32ULL * 128ULL * 128ULL * sizeof(float), state_b, error));
      if (!ly.d_conv_state || !ly.d_gdn_state) { im->release_all(); return false; }
    } else {
      ok = im->upload_raw(p + "attn_q.weight", ly.attn_q, im->hidden, 8192u, trunk_b, error) &&
           im->upload_raw(p + "attn_k.weight", ly.attn_k, im->hidden, 512u, trunk_b, error) &&
           im->upload_raw(p + "attn_v.weight", ly.attn_v, im->hidden, 512u, trunk_b, error) &&
           im->upload_f32(p + "attn_q_norm.weight", &ly.attn_q_norm, 256ULL, trunk_b, error) &&
           im->upload_f32(p + "attn_k_norm.weight", &ly.attn_k_norm, 256ULL, trunk_b, error) &&
           im->upload_raw(p + "attn_output.weight", ly.attn_output, 4096u, im->hidden, trunk_b, error);
      if (!ok) { im->release_all(); return false; }

      const size_t kv_sz = static_cast<size_t>(im->max_seq) * static_cast<size_t>(kv_bytes_per_tok);
      ly.d_k_cache = im->alloc_dev(kv_sz, state_b, error);
      ly.d_v_cache = im->alloc_dev(kv_sz, state_b, error);
      if (!ly.d_k_cache || !ly.d_v_cache) { im->release_all(); return false; }
    }

    auto bind_exp = [&](const std::string& suffix, HostExpertTensor& dst, uint32_t exp_rows, uint32_t exp_cols) -> bool {
      const TensorView* tv = im->model.find_tensor(p + suffix);
      if (!tv || tv->dims.size() < 3u || tv->ne0() != exp_cols || tv->ne1() != exp_rows ||
          tv->ne2() != im->num_experts) {
        error = "missing_or_bad_expert_tensor:" + p + suffix;
        return false;
      }
      if (!minicpm_moe_type_supported(tv->ggml_type)) {
        error = "unsupported_expert_quant:" + p + suffix;
        return false;
      }
      const uint64_t rb = minicpm_quant_row_bytes(tv->ggml_type, exp_cols);
      const uint64_t eb = rb * static_cast<uint64_t>(exp_rows);
      if (rb == 0ULL || eb == 0ULL || eb * static_cast<uint64_t>(im->num_experts) > tv->n_bytes) {
        error = "expert_tensor_bytes_truncated:" + p + suffix;
        return false;
      }
      dst.h_base = tv->data;
      dst.type = tv->ggml_type;
      dst.rows = exp_rows;
      dst.cols = exp_cols;
      dst.expert_bytes = eb;
      dst.total_bytes = tv->n_bytes;
      return true;
    };
    if (!bind_exp("ffn_gate_exps.weight", ly.h_gate, im->moe_inter, im->hidden) ||
        !bind_exp("ffn_up_exps.weight", ly.h_up, im->moe_inter, im->hidden) ||
        !bind_exp("ffn_down_exps.weight", ly.h_down, im->hidden, im->moe_inter)) {
      im->release_all();
      return false;
    }
    total_experts_bytes += ly.h_gate.total_bytes + ly.h_up.total_bytes + ly.h_down.total_bytes;
    max_g_eb = std::max(max_g_eb, ly.h_gate.expert_bytes);
    max_u_eb = std::max(max_u_eb, ly.h_up.expert_bytes);
    max_d_eb = std::max(max_d_eb, ly.h_down.expert_bytes);
  }

  // Phase 2: Allocate scratch & activation buffers BEFORE expert residency sizing (every alloc checked!)
  bool scr_ok = true;
  auto alloc_scr = [&](size_t bytes) -> void* {
    void* p = im->alloc_dev(bytes, state_b, error);
    if (!p) scr_ok = false;
    return p;
  };
  im->d_tok_ids = static_cast<int32_t*>(alloc_scr(kMaxBatch * sizeof(int32_t)));
  im->d_pos = static_cast<uint32_t*>(alloc_scr(kMaxBatch * sizeof(uint32_t)));
  im->d_next_tok = static_cast<int32_t*>(alloc_scr(sizeof(int32_t)));
  im->d_h_a = static_cast<float*>(alloc_scr(kMaxBatch * im->hidden * sizeof(float)));
  im->d_h_b = static_cast<float*>(alloc_scr(kMaxBatch * im->hidden * sizeof(float)));
  im->d_norm = static_cast<float*>(alloc_scr(kMaxBatch * im->hidden * sizeof(float)));
  im->d_xq = static_cast<BlockQ8_1*>(alloc_scr(kMaxBatch * (im->hidden / 32u) * sizeof(BlockQ8_1)));
  im->d_qkv = static_cast<float*>(alloc_scr(kMaxBatch * 8192u * sizeof(float)));
  im->d_qkv_scr = static_cast<float*>(alloc_scr(kMaxBatch * 8192u * sizeof(float)));
  im->d_z = static_cast<float*>(alloc_scr(kMaxBatch * 4096u * sizeof(float)));
  im->d_alpha = static_cast<float*>(alloc_scr(kMaxBatch * 32u * sizeof(float)));
  im->d_beta = static_cast<float*>(alloc_scr(kMaxBatch * 32u * sizeof(float)));
  im->d_k = static_cast<float*>(alloc_scr(kMaxBatch * 512u * sizeof(float)));
  im->d_v = static_cast<float*>(alloc_scr(kMaxBatch * 512u * sizeof(float)));
  im->d_attn_out = static_cast<float*>(alloc_scr(kMaxBatch * 4096u * sizeof(float)));
  im->d_attn_xq = static_cast<BlockQ8_1*>(alloc_scr(kMaxBatch * (4096u / 32u) * sizeof(BlockQ8_1)));
  im->d_delta = static_cast<float*>(alloc_scr(kMaxBatch * im->hidden * sizeof(float)));
  im->d_router_logits = static_cast<float*>(alloc_scr(kMaxBatch * im->num_experts * sizeof(float)));
  im->d_shexp_gate = static_cast<float*>(alloc_scr(kMaxBatch * sizeof(float)));
  im->d_topk_idx = static_cast<int32_t*>(alloc_scr(kMaxBatch * im->top_k * sizeof(int32_t)));
  im->d_topk_w = static_cast<float*>(alloc_scr(kMaxBatch * im->top_k * sizeof(float)));
  im->d_shexp_g = static_cast<float*>(alloc_scr(kMaxBatch * im->shexp_inter * sizeof(float)));
  im->d_shexp_u = static_cast<float*>(alloc_scr(kMaxBatch * im->shexp_inter * sizeof(float)));
  im->d_shexp_xq = static_cast<BlockQ8_1*>(alloc_scr(kMaxBatch * (im->shexp_inter / 32u) * sizeof(BlockQ8_1)));
  im->d_shexp_out = static_cast<float*>(alloc_scr(kMaxBatch * im->hidden * sizeof(float)));
  im->d_moe_act_q = static_cast<BlockQ8_1*>(alloc_scr(kMaxBatch * im->top_k * (im->moe_inter / 32u) * sizeof(BlockQ8_1)));
  im->d_moe_out = static_cast<float*>(alloc_scr(kMaxBatch * im->hidden * sizeof(float)));
  im->d_route_ptrs24 = static_cast<const uint8_t**>(alloc_scr(3u * im->top_k * sizeof(uint8_t*)));
  im->d_miss_g = static_cast<const uint8_t**>(alloc_scr(kMaxStageSlots * sizeof(uint8_t*)));
  im->d_miss_u = static_cast<const uint8_t**>(alloc_scr(kMaxStageSlots * sizeof(uint8_t*)));
  im->d_miss_d = static_cast<const uint8_t**>(alloc_scr(kMaxStageSlots * sizeof(uint8_t*)));
  im->d_csr_ptrs_g = static_cast<const uint8_t**>(alloc_scr(im->num_experts * sizeof(uint8_t*)));
  im->d_csr_ptrs_u = static_cast<const uint8_t**>(alloc_scr(im->num_experts * sizeof(uint8_t*)));
  im->d_csr_ptrs_d = static_cast<const uint8_t**>(alloc_scr(im->num_experts * sizeof(uint8_t*)));
  im->d_csr_counts = static_cast<uint32_t*>(alloc_scr(im->num_experts * sizeof(uint32_t)));
  im->d_csr_offsets = static_cast<uint32_t*>(alloc_scr((im->num_experts + 1u) * sizeof(uint32_t)));
  im->d_csr_cursors = static_cast<uint32_t*>(alloc_scr(im->num_experts * sizeof(uint32_t)));
  im->d_csr_tokens = static_cast<uint32_t*>(alloc_scr(kMaxBatch * im->top_k * sizeof(uint32_t)));
  im->d_csr_weights = static_cast<float*>(alloc_scr(kMaxBatch * im->top_k * sizeof(float)));
  im->d_miss_counter = static_cast<uint32_t*>(alloc_scr(sizeof(uint32_t)));
  im->d_logits = static_cast<float*>(alloc_scr(static_cast<size_t>(im->logit_rows) * sizeof(float)));
  im->d_argmax_vals = static_cast<float*>(alloc_scr(128u * sizeof(float)));
  im->d_argmax_idxs = static_cast<int32_t*>(alloc_scr(128u * sizeof(int32_t)));
  if (!scr_ok) { im->release_all(); return false; }

  // Phase 3: Determine expert residency budget (100% VRAM resident when it fits, else bounded cache + zero-copy/staged!)
  size_t free_vram = 0, total_vram = 0;
  if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
    error = "cudaMemGetInfo_failed";
    im->release_all();
    return false;
  }
  const uint64_t safety_margin = 512ULL * 1024ULL * 1024ULL;
  const uint64_t usable_vram = (free_vram > safety_margin) ? (free_vram - safety_margin) : 0ULL;
  const uint64_t budget = (expert_cache_bytes == 0ULL) ? usable_vram : std::min(expert_cache_bytes, usable_vram);
  const uint64_t stage_bytes_needed = static_cast<uint64_t>(kMaxStageSlots) * (max_g_eb + max_u_eb + max_d_eb);

  im->all_resident = (budget >= total_experts_bytes);
  const uint64_t eff_budget = im->all_resident ? total_experts_bytes
      : ((budget > stage_bytes_needed) ? (budget - stage_bytes_needed) : 0ULL);

  // Allocate staging slots (1 slot if 100% resident for route_split_3 non-null ptr, or full kMaxStageSlots)
  const uint32_t stage_slots = im->all_resident ? 1u : kMaxStageSlots;
  im->d_stage_g = static_cast<uint8_t*>(alloc_scr(static_cast<size_t>(stage_slots) * max_g_eb));
  im->d_stage_u = static_cast<uint8_t*>(alloc_scr(static_cast<size_t>(stage_slots) * max_u_eb));
  im->d_stage_d = static_cast<uint8_t*>(alloc_scr(static_cast<size_t>(stage_slots) * max_d_eb));
  if (!scr_ok) { im->release_all(); return false; }

  const uint64_t per_layer_budget = eff_budget / im->num_layers;
  struct PendingSpan {
    uintptr_t lo = 0;
    uintptr_t hi = 0;
  };
  std::vector<PendingSpan> pending_spans;
  const uintptr_t file_lo = reinterpret_cast<uintptr_t>(im->model.file_data());
  const uintptr_t file_hi = file_lo + static_cast<uintptr_t>(im->model.file_size());
  constexpr uintptr_t kPageSize = 4096u;

  for (uint32_t l = 0u; l < im->num_layers; ++l) {
    auto& ly = im->layers[l];
    const uint64_t tri_eb = ly.h_gate.expert_bytes + ly.h_up.expert_bytes + ly.h_down.expert_bytes;
    const uint32_t res_n = im->all_resident
        ? im->num_experts
        : static_cast<uint32_t>(std::min<uint64_t>(im->num_experts, per_layer_budget / std::max<uint64_t>(1ULL, tri_eb)));
    ly.resident_count = res_n;

    if (res_n > 0u) {
      const size_t sg = static_cast<size_t>(res_n) * ly.h_gate.expert_bytes;
      const size_t su = static_cast<size_t>(res_n) * ly.h_up.expert_bytes;
      const size_t sd = static_cast<size_t>(res_n) * ly.h_down.expert_bytes;
      ly.d_res_slab_g = static_cast<uint8_t*>(im->alloc_dev(sg, exp_b, error));
      ly.d_res_slab_u = static_cast<uint8_t*>(im->alloc_dev(su, exp_b, error));
      ly.d_res_slab_d = static_cast<uint8_t*>(im->alloc_dev(sd, exp_b, error));
      if (!ly.d_res_slab_g || !ly.d_res_slab_u || !ly.d_res_slab_d) { im->release_all(); return false; }
      if (cudaMemcpy(ly.d_res_slab_g, ly.h_gate.h_base, sg, cudaMemcpyHostToDevice) != cudaSuccess ||
          cudaMemcpy(ly.d_res_slab_u, ly.h_up.h_base, su, cudaMemcpyHostToDevice) != cudaSuccess ||
          cudaMemcpy(ly.d_res_slab_d, ly.h_down.h_base, sd, cudaMemcpyHostToDevice) != cudaSuccess) {
        error = "expert_slab_upload_failed";
        im->release_all();
        return false;
      }
    }

    if (res_n < im->num_experts) {
      auto enqueue_span = [&](const HostExpertTensor& he) {
        if (!he.h_base || ((reinterpret_cast<uintptr_t>(he.h_base) & 15u) != 0u)) return;
        const uintptr_t nr_lo = reinterpret_cast<uintptr_t>(he.h_base) + static_cast<uintptr_t>(res_n) * he.expert_bytes;
        const uintptr_t nr_hi = reinterpret_cast<uintptr_t>(he.h_base) + static_cast<uintptr_t>(he.total_bytes);
        if (nr_lo < file_lo || nr_hi > file_hi || nr_lo >= nr_hi) return;
        const uintptr_t p_lo = std::max(file_lo, nr_lo & ~(kPageSize - 1u));
        const uintptr_t p_hi = std::min(file_hi, (nr_hi + kPageSize - 1u) & ~(kPageSize - 1u));
        if (p_hi > p_lo) pending_spans.push_back({p_lo, p_hi});
      };
      enqueue_span(ly.h_gate);
      enqueue_span(ly.h_up);
      enqueue_span(ly.h_down);
    }

    std::vector<const uint8_t*> tbl_g(im->num_experts, nullptr);
    std::vector<const uint8_t*> tbl_u(im->num_experts, nullptr);
    std::vector<const uint8_t*> tbl_d(im->num_experts, nullptr);
    for (uint32_t e = 0u; e < res_n; ++e) {
      tbl_g[e] = ly.d_res_slab_g + static_cast<size_t>(e) * ly.h_gate.expert_bytes;
      tbl_u[e] = ly.d_res_slab_u + static_cast<size_t>(e) * ly.h_up.expert_bytes;
      tbl_d[e] = ly.d_res_slab_d + static_cast<size_t>(e) * ly.h_down.expert_bytes;
    }
    const size_t tb = static_cast<size_t>(im->num_experts) * sizeof(uint8_t*);
    ly.d_res_tbl_g = static_cast<const uint8_t**>(im->alloc_dev(tb, state_b, error));
    ly.d_res_tbl_u = static_cast<const uint8_t**>(im->alloc_dev(tb, state_b, error));
    ly.d_res_tbl_d = static_cast<const uint8_t**>(im->alloc_dev(tb, state_b, error));
    if (!ly.d_res_tbl_g || !ly.d_res_tbl_u || !ly.d_res_tbl_d) { im->release_all(); return false; }
    if (cudaMemcpy(ly.d_res_tbl_g, tbl_g.data(), tb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ly.d_res_tbl_u, tbl_u.data(), tb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ly.d_res_tbl_d, tbl_d.data(), tb, cudaMemcpyHostToDevice) != cudaSuccess) {
      error = "expert_ptr_table_upload_failed";
      im->release_all();
      return false;
    }
  }

  // Merge non-overlapping 4 KiB page-aligned host spans and attempt portable zero-copy registration.
  // If the OS/driver rejects pinning (e.g., low ulimit -l), we seamlessly fall back to host-staged H2D.
  if (!pending_spans.empty()) {
    std::sort(pending_spans.begin(), pending_spans.end(),
              [](const PendingSpan& a, const PendingSpan& b) { return a.lo < b.lo; });
    std::vector<PendingSpan> merged;
    for (const auto& sp : pending_spans) {
      if (!merged.empty() && sp.lo <= merged.back().hi) {
        merged.back().hi = std::max(merged.back().hi, sp.hi);
      } else {
        merged.push_back(sp);
      }
    }

    int ro_supported = 0;
    if (cudaDeviceGetAttribute(&ro_supported, cudaDevAttrHostRegisterReadOnlySupported, im->device) != cudaSuccess) {
      cudaGetLastError();
      ro_supported = 0;
    }
    const unsigned int reg_flags = cudaHostRegisterMapped | (ro_supported ? cudaHostRegisterReadOnly : 0u);

    for (const auto& sp : merged) {
      void* hp = reinterpret_cast<void*>(sp.lo);
      const size_t sz = static_cast<size_t>(sp.hi - sp.lo);
      if (cudaHostRegister(hp, sz, reg_flags) == cudaSuccess) {
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp != nullptr) {
          im->registered_spans.push_back({hp, static_cast<uint8_t*>(dp), sz});
        } else {
          cudaGetLastError();
          (void)cudaHostUnregister(hp);
        }
      } else {
        cudaGetLastError();
      }
    }

    auto resolve_mapped = [&](HostExpertTensor& he, uint32_t res_n) {
      if (!he.h_base || ((reinterpret_cast<uintptr_t>(he.h_base) & 15u) != 0u)) return;
      const uintptr_t nr_lo = reinterpret_cast<uintptr_t>(he.h_base) + static_cast<uintptr_t>(res_n) * he.expert_bytes;
      const uintptr_t nr_hi = reinterpret_cast<uintptr_t>(he.h_base) + static_cast<uintptr_t>(he.total_bytes);
      for (const auto& sp : im->registered_spans) {
        const uintptr_t s_lo = reinterpret_cast<uintptr_t>(sp.host_ptr);
        const uintptr_t s_hi = s_lo + sp.bytes;
        if (nr_lo >= s_lo && nr_hi <= s_hi) {
          const uintptr_t dev_nr = reinterpret_cast<uintptr_t>(sp.dev_ptr) + (nr_lo - s_lo);
          const uintptr_t back = static_cast<uintptr_t>(res_n) * he.expert_bytes;
          if (dev_nr >= back) {
            he.d_mapped = reinterpret_cast<const uint8_t*>(dev_nr - back);
          }
          return;
        }
      }
    };

    for (auto& ly : im->layers) {
      if (ly.resident_count < im->num_experts) {
        resolve_mapped(ly.h_gate, ly.resident_count);
        resolve_mapped(ly.h_up, ly.resident_count);
        resolve_mapped(ly.h_down, ly.resident_count);
        ly.zero_copy_ok = (ly.h_gate.d_mapped != nullptr && ly.h_up.d_mapped != nullptr && ly.h_down.d_mapped != nullptr);
        if (!ly.zero_copy_ok) im->zero_copy_ready = false;
      } else {
        ly.zero_copy_ok = true;
      }
    }
  } else {
    for (auto& ly : im->layers) {
      ly.zero_copy_ok = (ly.resident_count == im->num_experts);
      if (!ly.zero_copy_ok) im->zero_copy_ready = false;
    }
  }

  meta_ = m;
  kv_type_ = kv_type;
  trunk_vram_bytes_ = trunk_b;
  state_vram_bytes_ = state_b;
  expert_vram_bytes_ = exp_b;
  all_experts_resident_ = im->all_resident;
  impl_ = im.release();
  loaded_.store(true, std::memory_order_release);
  reset_state();
  return true;
}

void MiniCpmRunner::reset_state() noexcept {
  if (!impl_) return;
  (void)cudaSetDevice(impl_->device);
  const size_t kv_sz = static_cast<size_t>(impl_->max_seq) * static_cast<size_t>(qwen4_kv_bytes_per_token(impl_->kv_type));
  for (auto& ly : impl_->layers) {
    if (!ly.is_full_attn) {
      if (ly.d_conv_state) (void)cudaMemsetAsync(ly.d_conv_state, 0, 4ULL * 8192ULL * sizeof(float), impl_->stream);
      if (ly.d_gdn_state) (void)cudaMemsetAsync(ly.d_gdn_state, 0, 32ULL * 128ULL * 128ULL * sizeof(float), impl_->stream);
    } else {
      if (ly.d_k_cache) (void)cudaMemsetAsync(ly.d_k_cache, 0, kv_sz, impl_->stream);
      if (ly.d_v_cache) (void)cudaMemsetAsync(ly.d_v_cache, 0, kv_sz, impl_->stream);
    }
  }
  (void)cudaStreamSynchronize(impl_->stream);
}

MiniCpmGenerateResult MiniCpmRunner::generate_chat(const std::vector<ChatMessage>& messages,
                                                   const MiniCpmGenerateParams& params) {
  if (!is_loaded() || !impl_) {
    MiniCpmGenerateResult r;
    r.error = "minicpm_runner_not_loaded";
    return r;
  }
  const std::vector<int32_t> ids = tokenizer_.encode_chat(messages, true, params.enable_thinking);
  return generate_tokens(ids, params);
}

MiniCpmGenerateResult MiniCpmRunner::generate_prompt(const std::string& prompt,
                                                     const MiniCpmGenerateParams& params) {
  if (!is_loaded() || !impl_) {
    MiniCpmGenerateResult r;
    r.error = "minicpm_runner_not_loaded";
    return r;
  }
  const std::vector<int32_t> ids = tokenizer_.encode(prompt);
  return generate_tokens(ids, params);
}

MiniCpmGenerateResult MiniCpmRunner::generate_tokens(const std::vector<int32_t>& prompt_ids,
                                                     const MiniCpmGenerateParams& params) {
  MiniCpmGenerateResult res;
  if (!is_loaded() || !impl_) {
    res.error = "minicpm_runner_not_loaded";
    return res;
  }
  if (prompt_ids.empty()) {
    res.error = "empty_prompt_tokens";
    return res;
  }

  (void)cudaSetDevice(impl_->device);
  reset_state();

  const uint32_t eff_max_seq = std::min(params.max_seq_len, impl_->max_seq);
  if (prompt_ids.size() >= eff_max_seq) {
    res.error = "prompt_exceeds_max_seq";
    return res;
  }

  res.prompt_token_ids = prompt_ids;
  res.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());

  // Prefill in chunks (capped so partial residency NEVER overflows kMaxStageSlots)
  const uint32_t prefill_cap = impl_->all_resident
      ? kMaxBatch
      : std::min<uint32_t>(kMaxBatch, std::max<uint32_t>(1u, kMaxStageSlots / std::max<uint32_t>(1u, impl_->top_k)));
  const auto tp0 = std::chrono::steady_clock::now();
  uint32_t pos = 0u;
  while (pos < res.prompt_tokens) {
    const uint32_t chunk = std::min<uint32_t>(prefill_cap, res.prompt_tokens - pos);
    const bool is_last = (pos + chunk == res.prompt_tokens);
    const int rc = impl_->run_prefill_chunk(prompt_ids.data() + pos, chunk, pos, is_last, params.attn_budget);
    if (rc != 0) {
      res.error = "prefill_cuda_error:" + std::to_string(rc);
      return res;
    }
    if (!is_last && cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
      res.error = "prefill_chunk_sync_failed";
      return res;
    }
    pos += chunk;
  }

  if (cudaMemcpyAsync(&impl_->h_io->next_tok, impl_->d_next_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess ||
      cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
    res.error = "prefill_sync_failed";
    return res;
  }
  int32_t next_tok = impl_->h_io->next_tok;
  const auto tp1 = std::chrono::steady_clock::now();
  res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

  // Autoregressive greedy decode (defer CUDA Graph capture until first decode step!)
  std::string graph_err;
  bool graph_attempted = false;
  bool use_graph = false;

  const auto td0 = std::chrono::steady_clock::now();
  uint32_t emitted = 0u;
  std::string pending_utf8;
  bool cb_aborted = false;
  while (emitted < params.max_new_tokens && pos < eff_max_seq) {
    if (tokenizer_.is_stop_token(next_tok)) break;
    res.generated_token_ids.push_back(next_tok);
    ++emitted;

    const std::string piece = tokenizer_.decode_token(next_tok);
    res.text += piece;
    if (params.on_token_id && !params.on_token_id(next_tok)) {
      cb_aborted = true;
      break;
    }
    if (params.on_token && !piece.empty()) {
      pending_utf8 += piece;
      const size_t ready = utf8_complete_prefix_len(pending_utf8);
      if (ready > 0u) {
        const std::string chunk = pending_utf8.substr(0, ready);
        pending_utf8.erase(0, ready);
        if (!params.on_token(chunk)) {
          cb_aborted = true;
          break;
        }
      }
    }
    if (emitted >= params.max_new_tokens || pos + 1u >= eff_max_seq) break;

    if (!graph_attempted) {
      graph_attempted = true;
      use_graph = (impl_->all_resident || impl_->zero_copy_ready) &&
                  impl_->ensure_decode_graph(params.attn_budget, graph_err);
    }

    impl_->h_io->tok_ids[0] = next_tok;
    impl_->h_io->pos[0] = pos;
    if (cudaMemcpyAsync(impl_->d_tok_ids, impl_->h_io->tok_ids, sizeof(int32_t), cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess ||
        cudaMemcpyAsync(impl_->d_pos, impl_->h_io->pos, sizeof(uint32_t), cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess) {
      res.error = "decode_input_copy_failed";
      return res;
    }

    if (use_graph) {
      if (cudaGraphLaunch(impl_->decode_graph_exec, impl_->stream) != cudaSuccess) {
        res.error = "decode_graph_launch_failed";
        return res;
      }
    } else {
      const int rc = impl_->run_decode_pipeline(params.attn_budget);
      if (rc != 0) {
        res.error = "decode_cuda_error:" + std::to_string(rc);
        return res;
      }
    }

    if (cudaMemcpyAsync(&impl_->h_io->next_tok, impl_->d_next_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess ||
        cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
      res.error = "decode_sync_failed";
      return res;
    }
    next_tok = impl_->h_io->next_tok;
    ++pos;
  }
  if (!cb_aborted && params.on_token && !pending_utf8.empty()) {
    (void)params.on_token(pending_utf8);
  }
  const auto td1 = std::chrono::steady_clock::now();
  res.generated_tokens = emitted;
  res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
  const uint32_t decode_steps = (emitted > 1u) ? (emitted - 1u) : 0u;
  res.tokens_per_sec = (decode_steps > 0u && res.decode_ms > 0.0)
      ? (1000.0 * static_cast<double>(decode_steps) / res.decode_ms)
      : 0.0;
  res.ok = true;
  return res;
}

bool MiniCpmRunner::eval_logits(const std::vector<int32_t>& prompt_ids,
                                std::vector<float>& out_logits,
                                std::string& error) {
  if (!is_loaded() || !impl_) {
    error = "minicpm_runner_not_loaded";
    return false;
  }
  if (prompt_ids.empty() || prompt_ids.size() >= impl_->max_seq) {
    error = "invalid_prompt_length";
    return false;
  }
  (void)cudaSetDevice(impl_->device);
  reset_state();

  const uint32_t prefill_cap = impl_->all_resident
      ? kMaxBatch
      : std::min<uint32_t>(kMaxBatch, std::max<uint32_t>(1u, kMaxStageSlots / std::max<uint32_t>(1u, impl_->top_k)));
  uint32_t pos = 0u;
  const uint32_t total = static_cast<uint32_t>(prompt_ids.size());
  while (pos < total) {
    const uint32_t chunk = std::min<uint32_t>(prefill_cap, total - pos);
    const bool is_last = (pos + chunk == total);
    const int rc = impl_->run_prefill_chunk(prompt_ids.data() + pos, chunk, pos, is_last, 0u);
    if (rc != 0) {
      error = "eval_logits_cuda_error:" + std::to_string(rc);
      return false;
    }
    if (!is_last && cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
      error = "eval_logits_chunk_sync_failed";
      return false;
    }
    pos += chunk;
  }

  out_logits.resize(impl_->valid_vocab);
  if (cudaMemcpyAsync(out_logits.data(), impl_->d_logits, impl_->valid_vocab * sizeof(float),
                      cudaMemcpyDeviceToHost, impl_->stream) != cudaSuccess ||
      cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
    error = "eval_logits_copy_failed";
    return false;
  }
  return true;
}

#endif // FELSIC_KERNELS_CUDA

} // namespace felsic::omni
