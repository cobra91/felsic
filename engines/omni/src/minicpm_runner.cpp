// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/minicpm_runner.hpp"

#include "felsic_kernels/moe_exec.hpp"
#include "felsic_kernels/omni_les.hpp"
#include "felsic_kernels/omni_minicpm_ops.hpp"
#include "felsic_kernels/omni_mono_moe.hpp"
#include "felsic_kernels/omni_quant_dispatch.hpp"
#include "felsic_kernels/omni_qwen4_moe.hpp"
#include "felsic_kernels/omni_qwen4_ops.hpp"
#include "felsic_kernels/quant_mmvq.hpp"
#include "felsic_kernels/quant_pack.hpp"

#include <algorithm>
#include <array>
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

bool MiniCpmRunner::load(const std::string& gguf_path,
                         int device_index,
                         uint64_t expert_cache_bytes,
                         uint32_t max_seq_len,
                         std::string& error,
                         Agnes31KvType kv_type) {
  MiniCpmLoadOptions opts;
  opts.device_index = device_index;
  opts.expert_cache_bytes = expert_cache_bytes;
  opts.max_seq_len = max_seq_len;
  opts.kv_type = kv_type;
  return load(gguf_path, opts, error);
}

#ifndef FELSIC_KERNELS_CUDA

struct MiniCpmRunner::Impl {};
MiniCpmRunner::~MiniCpmRunner() = default;
bool MiniCpmRunner::load(const std::string&, const MiniCpmLoadOptions&, std::string& error) {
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
constexpr uint32_t kHiddenDim = 2048u;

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
  const uint8_t* d_mapped = nullptr; // zero-copy GPU-mapped base pointer (valid on layer's GPU)
  uint32_t type = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint64_t expert_bytes = 0;
  uint64_t total_bytes = 0;
};

struct RegisteredSpan {
  void* host_ptr = nullptr;
  size_t bytes = 0;
  uint8_t* dev_ptr[2] = {nullptr, nullptr};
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
  if (tail >= n) return n;
  const size_t lead_idx = n - 1u - tail;
  const uint8_t lead = static_cast<uint8_t>(s[lead_idx]);
  size_t expected_len = 1u;
  if ((lead & 0x80u) == 0u) expected_len = 1u;
  else if ((lead & 0xE0u) == 0xC0u) expected_len = 2u;
  else if ((lead & 0xF0u) == 0xE0u) expected_len = 3u;
  else if ((lead & 0xF8u) == 0xF0u) expected_len = 4u;
  else return n;
  return (tail + 1u < expected_len) ? lead_idx : n;
}

struct LayerWeights {
  int gpu_idx = 0; // 0 = primary GPU, 1 = secondary GPU (Split Mode)
  bool is_full_attn = false;
  const float* attn_norm = nullptr;

  // GDN linear-attention weights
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

  // Routed experts (LRU VRAM slabs or full resident slabs + host-mapped / pinned DMA)
  HostExpertTensor h_gate{}, h_up{}, h_down{};
  uint8_t* d_res_slab_g = nullptr;
  uint8_t* d_res_slab_u = nullptr;
  uint8_t* d_res_slab_d = nullptr;
  const uint8_t** d_res_tbl_g = nullptr; // [num_experts]
  const uint8_t** d_res_tbl_u = nullptr;
  const uint8_t** d_res_tbl_d = nullptr;
  uint32_t resident_count = 0;
  bool zero_copy_ok = false;
  bool h_pinned = false; // true if full [0..num_experts) spans are cudaHostRegister-pinned

  // Per-layer MoE completion event (prevents prefetch_stream from overwriting an active LRU slot)
  cudaEvent_t moe_done_ev = nullptr;

  // Recurrent / KV states
  float* d_conv_state = nullptr; // [4, 8192]
  float* d_gdn_state = nullptr;  // [32, 128, 128]
  void* d_k_cache = nullptr;     // [max_seq, kv_bytes]
  void* d_v_cache = nullptr;     // [max_seq, kv_bytes]
};

struct DeviceContext {
  int device_id = -1;
  bool active = false;
  bool all_resident = false;
  bool zero_copy_ready = true;
  uint64_t total_vram_bytes = 0;
  uint64_t expert_vram_bytes = 0;
  uint32_t min_resident_experts = 0;

  cudaStream_t stream = nullptr;
  cudaStream_t prefetch_stream = nullptr; // borrowed from ring_prefetcher when active, or standalone
  bool owns_prefetch_stream = false;

  cudaEvent_t router_ev = nullptr;
  cudaEvent_t topk_d2h_ev = nullptr;
  cudaEvent_t gu_ready_ev = nullptr;
  cudaEvent_t down_ready_ev = nullptr;
  cudaEvent_t handoff_ev = nullptr;

  cudaGraphExec_t decode_graph_exec = nullptr;
  float* graph_handoff_out = nullptr; // fixed Stage 0 output pointer in Split Mode

  LesPinnedRingPrefetcher ring_prefetcher;
  std::vector<uint32_t> active_ring_slots;
  std::vector<void*> device_allocs;

  // Scratch & activation buffers (sized for kMaxBatch = 32)
  int32_t* d_tok_ids = nullptr;     // [kMaxBatch] (GPU 0 only)
  uint32_t* d_pos = nullptr;        // [kMaxBatch]
  int32_t* d_next_tok = nullptr;    // [1] (output GPU only)
  float* d_h_a = nullptr;           // [kMaxBatch, hidden]
  float* d_h_b = nullptr;           // [kMaxBatch, hidden]
  float* d_norm = nullptr;          // [kMaxBatch, hidden]
  BlockQ8_1* d_xq = nullptr;        // [kMaxBatch, hidden/32]
  float* d_qkv = nullptr;           // [kMaxBatch, 8192]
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
  uint8_t* d_stage_g = nullptr;
  uint8_t* d_stage_u = nullptr;
  uint8_t* d_stage_d = nullptr;

  float* d_logits = nullptr;        // [logit_rows] (output GPU only)
  float* d_argmax_vals = nullptr;   // [128] (output GPU only)
  int32_t* d_argmax_idxs = nullptr; // [128] (output GPU only)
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
  bool split_mode = false;
  bool p2p_enabled = false;
  bool les_lru_enabled = true;
  bool all_resident = false;
  uint32_t split_layer = 0; // when split_mode: [0..split_layer-1] on dev[0], [split_layer..num_layers-1] on dev[1]
  int output_gpu = 0;       // 0 in single GPU, 1 in Split Mode

  uint32_t max_seq = 4096;
  Qwen4KvType kv_type = Qwen4KvType::FP32;
  uint32_t num_layers = 40;
  uint32_t hidden = kHiddenDim;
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
  uint32_t captured_attn_budget = 0xFFFFFFFFu;

  MiniCpmModel model;
  DeviceContext dev[2];
  std::vector<RegisteredSpan> registered_spans;
  std::vector<LayerWeights> layers;
  LesLruExpertCache les_cache;

  // Global weights (token_embd on dev[0], output_norm & output_head on dev[output_gpu])
  DevTensor token_embd{};
  const float* output_norm = nullptr;
  DevTensor output_head{};

  // Pinned host staging for async token/pos H2D, next_tok D2H, Split relay, and LES 2.0 routing
  struct PinnedIo {
    int32_t tok_ids[kMaxBatch];
    uint32_t pos[kMaxBatch];
    int32_t next_tok;
    int32_t topk_idx[16];
    uint32_t csr_offsets[257];
    const uint8_t* route_ptrs[48];
    const uint8_t* miss_mask[16];
    const uint8_t* csr_ptrs_g[256];
    const uint8_t* csr_ptrs_u[256];
    const uint8_t* csr_ptrs_d[256];
    float h_relay[kMaxBatch * kHiddenDim]; // 256 KiB pinned fallback relay for non-P2P Split handoff
  };
  PinnedIo* h_io = nullptr;

  uint64_t resident_layer_hits = 0; // counts hits on 100%-resident layers when mixed with LRU layers

  void* alloc_dev(int g, size_t bytes, uint64_t& counter, std::string& error) {
    if (cudaSetDevice(dev[g].device_id) != cudaSuccess) {
      error = "cudaSetDevice_failed";
      return nullptr;
    }
    void* p = nullptr;
    const cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) {
      error = std::string("cudaMalloc_failed:") + cudaGetErrorString(err);
      return nullptr;
    }
    dev[g].device_allocs.push_back(p);
    dev[g].total_vram_bytes += bytes;
    counter += bytes;
    return p;
  }

  bool upload_raw(int g,
                  const std::string& name,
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
    void* p = alloc_dev(g, static_cast<size_t>(tv->n_bytes), counter, error);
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

  bool upload_f32(int g,
                  const std::string& name,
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
    void* p = alloc_dev(g, static_cast<size_t>(tv->n_bytes), counter, error);
    if (!p) return false;
    const cudaError_t err = cudaMemcpy(p, tv->data, static_cast<size_t>(tv->n_bytes), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
      error = std::string("cudaMemcpy_failed:") + name;
      return false;
    }
    *out = static_cast<const float*>(p);
    return true;
  }

  void destroy_decode_graphs() noexcept {
    for (int g = 0; g < 2; ++g) {
      if (!dev[g].active) continue;
      (void)cudaSetDevice(dev[g].device_id);
      if (dev[g].decode_graph_exec) {
        (void)cudaGraphExecDestroy(dev[g].decode_graph_exec);
        dev[g].decode_graph_exec = nullptr;
      }
      dev[g].graph_handoff_out = nullptr;
    }
    captured_attn_budget = 0xFFFFFFFFu;
  }

  void release_active_ring_slots(DeviceContext& dc) noexcept {
    if (dc.active_ring_slots.empty() || !dc.ring_prefetcher.is_initialized()) return;
    for (uint32_t s : dc.active_ring_slots) {
      (void)dc.ring_prefetcher.wait_slot_host(s);
      (void)dc.ring_prefetcher.release_slot(s);
    }
    dc.active_ring_slots.clear();
  }

  // Enqueues async H2D copy of a single expert matrix (gate/up/down) on dc.prefetch_stream:
  //   - Fast path (h_pinned): direct DMA from cudaHostRegister-pinned mmap host memory (zero CPU memcpy!)
  //   - Fallback path (!h_pinned): copy into LesPinnedRingPrefetcher pinned bounce buffer + async H2D DMA!
  int enqueue_expert_matrix_dma(DeviceContext& dc,
                                uint32_t layer_idx,
                                uint32_t expert_id,
                                bool h_pinned,
                                const uint8_t* h_src,
                                uint8_t* d_dst,
                                uint64_t bytes) noexcept {
    if (bytes == 0ULL) return 0;
    if (h_pinned) {
      if (cudaMemcpyAsync(d_dst, h_src, static_cast<size_t>(bytes),
                          cudaMemcpyHostToDevice, dc.prefetch_stream) != cudaSuccess) {
        return -20;
      }
      return 0;
    }
    if (!dc.ring_prefetcher.is_initialized()) {
      if (cudaMemcpyAsync(d_dst, h_src, static_cast<size_t>(bytes),
                          cudaMemcpyHostToDevice, dc.prefetch_stream) != cudaSuccess) {
        return -21;
      }
      return 0;
    }
    int slot = dc.ring_prefetcher.acquire_free_slot(layer_idx, expert_id);
    if (slot < 0) {
      release_active_ring_slots(dc);
      slot = dc.ring_prefetcher.acquire_free_slot(layer_idx, expert_id);
      if (slot < 0) return -22;
    }
    void* hb = dc.ring_prefetcher.host_buffer(static_cast<uint32_t>(slot));
    if (!hb) {
      (void)dc.ring_prefetcher.release_slot(static_cast<uint32_t>(slot));
      return -23;
    }
    std::memcpy(hb, h_src, static_cast<size_t>(bytes));
    if (dc.ring_prefetcher.prefetch_to_device_async(static_cast<uint32_t>(slot), d_dst, bytes) != 0) {
      (void)dc.ring_prefetcher.release_slot(static_cast<uint32_t>(slot));
      return -24;
    }
    dc.active_ring_slots.push_back(static_cast<uint32_t>(slot));
    return 0;
  }

  void release_all() noexcept {
    for (int g = 0; g < 2; ++g) {
      if (!dev[g].active) continue;
      (void)cudaSetDevice(dev[g].device_id);
      if (dev[g].stream) (void)cudaStreamSynchronize(dev[g].stream);
      if (dev[g].prefetch_stream) (void)cudaStreamSynchronize(dev[g].prefetch_stream);
      release_active_ring_slots(dev[g]);
    }
    destroy_decode_graphs();

    for (auto& ly : layers) {
      if (ly.moe_done_ev && ly.gpu_idx >= 0 && ly.gpu_idx < 2 && dev[ly.gpu_idx].active) {
        (void)cudaSetDevice(dev[ly.gpu_idx].device_id);
        (void)cudaEventDestroy(ly.moe_done_ev);
        ly.moe_done_ev = nullptr;
      }
    }
    layers.clear();

    for (const auto& sp : registered_spans) {
      if (sp.host_ptr) {
        (void)cudaHostUnregister(sp.host_ptr);
      }
    }
    registered_spans.clear();

    for (int g = 0; g < 2; ++g) {
      if (!dev[g].active) continue;
      (void)cudaSetDevice(dev[g].device_id);
      dev[g].ring_prefetcher.shutdown();
      if (dev[g].owns_prefetch_stream && dev[g].prefetch_stream) {
        (void)cudaStreamDestroy(dev[g].prefetch_stream);
      }
      dev[g].prefetch_stream = nullptr;
      dev[g].owns_prefetch_stream = false;

      auto destroy_ev = [](cudaEvent_t& ev) {
        if (ev) {
          (void)cudaEventDestroy(ev);
          ev = nullptr;
        }
      };
      destroy_ev(dev[g].router_ev);
      destroy_ev(dev[g].topk_d2h_ev);
      destroy_ev(dev[g].gu_ready_ev);
      destroy_ev(dev[g].down_ready_ev);
      destroy_ev(dev[g].handoff_ev);

      for (void* p : dev[g].device_allocs) {
        if (p) (void)cudaFree(p);
      }
      dev[g].device_allocs.clear();
      if (dev[g].stream) {
        (void)cudaStreamDestroy(dev[g].stream);
        dev[g].stream = nullptr;
      }
      dev[g].active = false;
    }

    if (h_io) {
      (void)cudaFreeHost(h_io);
      h_io = nullptr;
    }
    les_cache.reset();
    model.close();
  }

  // Transfers hidden state [m_tokens, hidden] FP32 from dev[0] to dev[1] (Split Mode handoff).
  int transfer_hidden_dev0_to_dev1(const float* src_h0, float* dst_h1, uint32_t m_tokens) noexcept {
    const size_t bytes = static_cast<size_t>(m_tokens) * hidden * sizeof(float);
    if (dev[0].device_id == dev[1].device_id) {
      if (cudaSetDevice(dev[0].device_id) != cudaSuccess) return -30;
      if (cudaMemcpyAsync(dst_h1, src_h0, bytes, cudaMemcpyDeviceToDevice, dev[0].stream) != cudaSuccess ||
          cudaEventRecord(dev[0].handoff_ev, dev[0].stream) != cudaSuccess) {
        return -31;
      }
      if (cudaStreamWaitEvent(dev[1].stream, dev[0].handoff_ev, 0) != cudaSuccess) return -32;
      return 0;
    }
    if (p2p_enabled) {
      if (cudaSetDevice(dev[0].device_id) != cudaSuccess ||
          cudaEventRecord(dev[0].handoff_ev, dev[0].stream) != cudaSuccess) {
        return -33;
      }
      if (cudaSetDevice(dev[1].device_id) != cudaSuccess ||
          cudaStreamWaitEvent(dev[1].stream, dev[0].handoff_ev, 0) != cudaSuccess ||
          cudaMemcpyPeerAsync(dst_h1, dev[1].device_id, src_h0, dev[0].device_id, bytes, dev[1].stream) != cudaSuccess) {
        return -34;
      }
      return 0;
    }
    // Non-P2P consumer multi-GPU fast pinned host relay (~10-15 us for 8 KiB decode hidden state!)
    if (cudaSetDevice(dev[0].device_id) != cudaSuccess ||
        cudaMemcpyAsync(h_io->h_relay, src_h0, bytes, cudaMemcpyDeviceToHost, dev[0].stream) != cudaSuccess ||
        cudaEventRecord(dev[0].handoff_ev, dev[0].stream) != cudaSuccess) {
      return -35;
    }
    if (cudaSetDevice(dev[1].device_id) != cudaSuccess ||
        cudaStreamWaitEvent(dev[1].stream, dev[0].handoff_ev, 0) != cudaSuccess ||
        cudaMemcpyAsync(dst_h1, h_io->h_relay, bytes, cudaMemcpyHostToDevice, dev[1].stream) != cudaSuccess) {
      return -36;
    }
    return 0;
  }

  // Runs a single decode layer `l` on its owning device `dev[ly.gpu_idx]`.
  // Assumes cudaSetDevice(dev[ly.gpu_idx].device_id) is already active.
  int run_layer_decode(uint32_t l, float*& h_cur, float*& h_alt, uint32_t attn_budget) noexcept {
    const auto& ly = layers[l];
    auto& dc = dev[ly.gpu_idx];
    cudaStream_t stream = dc.stream;

    int rc = launch_fused_rmsnorm_q8_1_f32(h_cur, nullptr, ly.attn_norm, nullptr, dc.d_norm, dc.d_xq,
                                           1u, hidden, rms_eps, stream);
    if (rc != 0) return rc;

    if (!ly.is_full_attn) {
      if ((rc = dispatch_linear(ly.attn_qkv, dc.d_xq, dc.d_norm, dc.d_qkv, 1u, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.attn_gate, dc.d_xq, dc.d_norm, dc.d_z, 1u, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.ssm_alpha, dc.d_xq, dc.d_norm, dc.d_alpha, 1u, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.ssm_beta, dc.d_xq, dc.d_norm, dc.d_beta, 1u, stream)) != 0) return rc;
      if ((rc = launch_minicpm_gdn_step_f32(dc.d_qkv, dc.d_z, dc.d_alpha, dc.d_beta, ly.ssm_conv1d, ly.ssm_a,
                                            ly.ssm_dt, ly.ssm_norm, ly.d_conv_state, ly.d_gdn_state,
                                            dc.d_qkv_scr, dc.d_attn_out, rms_eps, stream)) != 0) {
        return rc;
      }
      if ((rc = launch_quantize_f32_to_q8_1(dc.d_attn_out, dc.d_attn_xq, 1u, 4096u, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.ssm_out, dc.d_attn_xq, dc.d_attn_out, dc.d_delta, 1u, stream)) != 0) return rc;
    } else {
      if ((rc = dispatch_linear(ly.attn_q, dc.d_xq, dc.d_norm, dc.d_qkv, 1u, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.attn_k, dc.d_xq, dc.d_norm, dc.d_k, 1u, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.attn_v, dc.d_xq, dc.d_norm, dc.d_v, 1u, stream)) != 0) return rc;
      if ((rc = launch_qwen4_attn_step_dpos_kv(dc.d_qkv, dc.d_k, dc.d_v, ly.attn_q_norm, ly.attn_k_norm,
                                               ly.d_k_cache, ly.d_v_cache, dc.d_attn_out, dc.d_pos, max_seq,
                                               kv_type, rope_freq_base, rms_eps, stream, attn_budget)) != 0) {
        return rc;
      }
      if ((rc = launch_quantize_f32_to_q8_1(dc.d_attn_out, dc.d_attn_xq, 1u, 4096u, stream)) != 0) return rc;
      if ((rc = dispatch_linear(ly.attn_output, dc.d_attn_xq, dc.d_attn_out, dc.d_delta, 1u, stream)) != 0) return rc;
    }

    // Fused attention residual + post-attention RMSNorm + Q8_1 (ping-pong h_cur -> h_alt)
    if ((rc = launch_fused_rmsnorm_q8_1_f32(h_cur, dc.d_delta, ly.post_attn_norm, h_alt, dc.d_norm, dc.d_xq,
                                            1u, hidden, rms_eps, stream)) != 0) {
      return rc;
    }
    std::swap(h_cur, h_alt);

    // Router + Shared Expert Gate + Softmax Top-K FIRST so LES 2.0 overlaps router D2H with Shared Expert!
    if ((rc = launch_qwen4_router_shexp_gate_batch_f32(ly.ffn_gate_inp, ly.ffn_gate_inp_shexp, dc.d_norm,
                                                       dc.d_router_logits, dc.d_shexp_gate, 1u, num_experts,
                                                       hidden, stream)) != 0) {
      return rc;
    }
    if ((rc = launch_moe_router_softmax_topk_fast(dc.d_router_logits, 1u, num_experts, top_k,
                                                  dc.d_topk_idx, dc.d_topk_w, stream)) != 0) {
      return rc;
    }

    const bool use_les_dynamic = (ly.resident_count < num_experts) && les_lru_enabled;
    if (use_les_dynamic) {
      // Kick off 32-byte topk_idx D2H on prefetch_stream IMMEDIATELY while Shared Expert computes on stream!
      if (cudaEventRecord(dc.router_ev, stream) != cudaSuccess ||
          cudaStreamWaitEvent(dc.prefetch_stream, dc.router_ev, 0) != cudaSuccess ||
          cudaMemcpyAsync(h_io->topk_idx, dc.d_topk_idx, top_k * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, dc.prefetch_stream) != cudaSuccess ||
          cudaEventRecord(dc.topk_d2h_ev, dc.prefetch_stream) != cudaSuccess) {
        return -40;
      }
    }

    // Shared expert runs on compute stream IN PARALLEL with topk_idx D2H!
    if ((rc = dispatch_linear(ly.shexp_gate, dc.d_xq, dc.d_norm, dc.d_shexp_g, 1u, stream)) != 0) return rc;
    if ((rc = dispatch_linear(ly.shexp_up, dc.d_xq, dc.d_norm, dc.d_shexp_u, 1u, stream)) != 0) return rc;
    if (is_q8_1_linear_type(ly.shexp_down.type)) {
      if ((rc = launch_fused_swiglu_q8_1_f32(dc.d_shexp_g, dc.d_shexp_u, dc.d_shexp_xq, 1u, shexp_inter,
                                             0.0f, stream)) != 0) return rc;
    } else {
      if ((rc = launch_minicpm_swiglu_inplace_f32(dc.d_shexp_g, dc.d_shexp_u, 1u, shexp_inter, stream)) != 0) return rc;
    }
    if ((rc = dispatch_linear(ly.shexp_down, dc.d_shexp_xq, dc.d_shexp_g, dc.d_shexp_out, 1u, stream)) != 0) return rc;

    const uint8_t* const* g_ptrs = dc.d_route_ptrs24;
    const uint8_t* const* u_ptrs = dc.d_route_ptrs24 + top_k;
    const uint8_t* const* d_ptrs = dc.d_route_ptrs24 + 2u * top_k;

    if (use_les_dynamic) {
      // Wait for tiny 32-byte topk_idx D2H (overlapped with Shared Expert!)
      if (cudaEventSynchronize(dc.topk_d2h_ev) != cudaSuccess) return -41;
      release_active_ring_slots(dc);

      std::array<LesRouteDecision, 16> decs{};
      const uint32_t unique_misses = les_cache.resolve_step(l, h_io->topk_idx, top_k, decs.data());

      uint32_t n_hits = 0u;
      uint32_t n_misses = 0u;
      for (uint32_t k = 0u; k < top_k; ++k) {
        const auto& d = decs[k];
        if (!d.valid) {
          h_io->route_ptrs[k] = nullptr;
          h_io->route_ptrs[top_k + k] = nullptr;
          h_io->route_ptrs[2u * top_k + k] = nullptr;
          h_io->miss_mask[k] = nullptr;
          continue;
        }
        if (d.hit) {
          h_io->route_ptrs[k] = ly.d_res_slab_g + static_cast<size_t>(d.slot_index) * ly.h_gate.expert_bytes;
          h_io->route_ptrs[top_k + k] = ly.d_res_slab_u + static_cast<size_t>(d.slot_index) * ly.h_up.expert_bytes;
          h_io->route_ptrs[2u * top_k + k] = ly.d_res_slab_d + static_cast<size_t>(d.slot_index) * ly.h_down.expert_bytes;
          h_io->miss_mask[k] = nullptr;
          ++n_hits;
        } else {
          uint8_t* dst_g = d.promoted_to_cache
              ? (ly.d_res_slab_g + static_cast<size_t>(d.slot_index) * ly.h_gate.expert_bytes)
              : (dc.d_stage_g + static_cast<size_t>(d.slot_index) * ly.h_gate.expert_bytes);
          uint8_t* dst_u = d.promoted_to_cache
              ? (ly.d_res_slab_u + static_cast<size_t>(d.slot_index) * ly.h_up.expert_bytes)
              : (dc.d_stage_u + static_cast<size_t>(d.slot_index) * ly.h_up.expert_bytes);
          uint8_t* dst_d = d.promoted_to_cache
              ? (ly.d_res_slab_d + static_cast<size_t>(d.slot_index) * ly.h_down.expert_bytes)
              : (dc.d_stage_d + static_cast<size_t>(d.slot_index) * ly.h_down.expert_bytes);
          if (!d.promoted_to_cache && d.slot_index >= kMaxStageSlots) return -42;
          h_io->route_ptrs[k] = dst_g;
          h_io->route_ptrs[top_k + k] = dst_u;
          h_io->route_ptrs[2u * top_k + k] = dst_d;
          h_io->miss_mask[k] = dst_g; // non-null marks miss for filter_mode 1/2
          ++n_misses;
        }
      }

      if (cudaMemcpyAsync(dc.d_route_ptrs24, h_io->route_ptrs, 3u * top_k * sizeof(uint8_t*),
                          cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return -43;
      }

      if (unique_misses == 0u) {
        // 100% LRU Cache Hit: ZERO PCIe transfer, single fused compute pass!
        if ((rc = launch_minicpm_moe_gate_up_swiglu_q8_1(ly.h_gate.type, g_ptrs, ly.h_up.type, u_ptrs,
                                                         dc.d_xq, dc.d_moe_act_q, top_k, hidden, moe_inter,
                                                         stream)) != 0) {
          return rc;
        }
        if ((rc = launch_minicpm_moe_down_sum_q8_1(ly.h_down.type, d_ptrs, dc.d_topk_w, dc.d_moe_act_q, h_alt,
                                                   top_k, hidden, moe_inter, h_cur, dc.d_shexp_out,
                                                   dc.d_shexp_gate, stream)) != 0) {
          return rc;
        }
      } else {
        if (cudaMemcpyAsync(dc.d_miss_g, h_io->miss_mask, top_k * sizeof(uint8_t*),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
          return -44;
        }
        // Wait for any previous token's MoE kernel on this layer to finish before overwriting victim slots
        if (ly.moe_done_ev && cudaStreamWaitEvent(dc.prefetch_stream, ly.moe_done_ev, 0) != cudaSuccess) {
          return -45;
        }

        // Stage 1 DMA on prefetch_stream: gate + up for missed experts ONLY
        uint64_t xfer_bytes = 0ULL;
        for (uint32_t k = 0u; k < top_k; ++k) {
          const auto& d = decs[k];
          if (!d.valid || d.hit || d.duplicate_miss) continue;
          uint8_t* dst_g = const_cast<uint8_t*>(h_io->route_ptrs[k]);
          uint8_t* dst_u = const_cast<uint8_t*>(h_io->route_ptrs[top_k + k]);
          if ((rc = enqueue_expert_matrix_dma(dc, l, d.expert_id, ly.h_pinned,
                                              ly.h_gate.h_base + static_cast<size_t>(d.expert_id) * ly.h_gate.expert_bytes,
                                              dst_g, ly.h_gate.expert_bytes)) != 0) return rc;
          if ((rc = enqueue_expert_matrix_dma(dc, l, d.expert_id, ly.h_pinned,
                                              ly.h_up.h_base + static_cast<size_t>(d.expert_id) * ly.h_up.expert_bytes,
                                              dst_u, ly.h_up.expert_bytes)) != 0) return rc;
          xfer_bytes += ly.h_gate.expert_bytes + ly.h_up.expert_bytes;
        }
        if (cudaEventRecord(dc.gu_ready_ev, dc.prefetch_stream) != cudaSuccess) return -46;

        // Stage 2 DMA on prefetch_stream: down for missed experts (overlaps with Hit + Miss Gate+Up compute!)
        for (uint32_t k = 0u; k < top_k; ++k) {
          const auto& d = decs[k];
          if (!d.valid || d.hit || d.duplicate_miss) continue;
          uint8_t* dst_d = const_cast<uint8_t*>(h_io->route_ptrs[2u * top_k + k]);
          if ((rc = enqueue_expert_matrix_dma(dc, l, d.expert_id, ly.h_pinned,
                                              ly.h_down.h_base + static_cast<size_t>(d.expert_id) * ly.h_down.expert_bytes,
                                              dst_d, ly.h_down.expert_bytes)) != 0) return rc;
          xfer_bytes += ly.h_down.expert_bytes;
        }
        if (cudaEventRecord(dc.down_ready_ev, dc.prefetch_stream) != cudaSuccess) return -47;
        les_cache.record_transfer_bytes(xfer_bytes);

        // OVERLAP 1: Compute ALL cache-HIT experts Gate+Up on compute stream while Miss Gate+Up DMAs!
        if (n_hits > 0u) {
          if ((rc = launch_minicpm_moe_gate_up_swiglu_q8_1(ly.h_gate.type, g_ptrs, ly.h_up.type, u_ptrs,
                                                           dc.d_xq, dc.d_moe_act_q, top_k, hidden, moe_inter,
                                                           stream, dc.d_miss_g, nullptr, 1)) != 0) {
            return rc;
          }
        }
        // Hardware GPU wait for Miss Gate+Up DMA, then compute Miss Gate+Up IN PARALLEL with Miss Down DMA!
        if (cudaStreamWaitEvent(stream, dc.gu_ready_ev, 0) != cudaSuccess) return -48;
        if (n_misses > 0u) {
          const int32_t miss_filter = (n_hits > 0u) ? 2 : 0;
          if ((rc = launch_minicpm_moe_gate_up_swiglu_q8_1(ly.h_gate.type, g_ptrs, ly.h_up.type, u_ptrs,
                                                           dc.d_xq, dc.d_moe_act_q, top_k, hidden, moe_inter,
                                                           stream, dc.d_miss_g, nullptr, miss_filter)) != 0) {
            return rc;
          }
        }
        // Hardware GPU wait for Miss Down DMA, then fused Down + Weighted Sum + Residual + Shared Expert!
        if (cudaStreamWaitEvent(stream, dc.down_ready_ev, 0) != cudaSuccess) return -49;
        if ((rc = launch_minicpm_moe_down_sum_q8_1(ly.h_down.type, d_ptrs, dc.d_topk_w, dc.d_moe_act_q, h_alt,
                                                   top_k, hidden, moe_inter, h_cur, dc.d_shexp_out,
                                                   dc.d_shexp_gate, stream)) != 0) {
          return rc;
        }
      }
      if (ly.moe_done_ev && cudaEventRecord(ly.moe_done_ev, stream) != cudaSuccess) return -50;
      std::swap(h_cur, h_alt);
      return 0;
    }

    // 100% VRAM resident OR static baseline (--no-les-lru): 100% CUDA-Graph capturable!
    if (ly.resident_count == num_experts || ly.zero_copy_ok) {
      if (ly.resident_count == num_experts) {
        resident_layer_hits += top_k;
      }
      const uint8_t* hg = ly.h_gate.d_mapped ? ly.h_gate.d_mapped : ly.d_res_slab_g;
      const uint8_t* hu = ly.h_up.d_mapped ? ly.h_up.d_mapped : ly.d_res_slab_u;
      const uint8_t* hd = ly.h_down.d_mapped ? ly.h_down.d_mapped : ly.d_res_slab_d;
      if (!launch_mono_moe_route_split_3(dc.d_topk_idx, ly.d_res_tbl_g, ly.d_res_tbl_u, ly.d_res_tbl_d,
                                         hg, hu, hd, dc.d_stage_g, dc.d_stage_u, dc.d_stage_d,
                                         ly.h_gate.expert_bytes, ly.h_up.expert_bytes, ly.h_down.expert_bytes,
                                         num_experts, top_k, dc.d_route_ptrs24, dc.d_miss_g, dc.d_miss_u,
                                         dc.d_miss_d, stream)) {
        return -1;
      }
      if (ly.resident_count < num_experts) {
        if (!launch_mono_moe_pull_zero_copy_3(dc.d_miss_g, dc.d_miss_u, dc.d_miss_d,
                                              dc.d_stage_g, dc.d_stage_u, dc.d_stage_d,
                                              ly.h_gate.expert_bytes, ly.h_up.expert_bytes, ly.h_down.expert_bytes,
                                              top_k, stream)) {
          return -2;
        }
      }
    } else {
      if (cudaMemcpyAsync(h_io->topk_idx, dc.d_topk_idx, top_k * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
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
          uint8_t* sg = dc.d_stage_g + static_cast<size_t>(slot) * ly.h_gate.expert_bytes;
          uint8_t* su = dc.d_stage_u + static_cast<size_t>(slot) * ly.h_up.expert_bytes;
          uint8_t* sd = dc.d_stage_d + static_cast<size_t>(slot) * ly.h_down.expert_bytes;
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
      if (cudaMemcpyAsync(dc.d_route_ptrs24, h_io->route_ptrs, 3u * top_k * sizeof(uint8_t*),
                          cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return -7;
      }
    }

    if ((rc = launch_minicpm_moe_gate_up_swiglu_q8_1(ly.h_gate.type, g_ptrs, ly.h_up.type, u_ptrs,
                                                     dc.d_xq, dc.d_moe_act_q, top_k, hidden, moe_inter,
                                                     stream)) != 0) {
      return rc;
    }
    if ((rc = launch_minicpm_moe_down_sum_q8_1(ly.h_down.type, d_ptrs, dc.d_topk_w, dc.d_moe_act_q, h_alt,
                                               top_k, hidden, moe_inter, h_cur, dc.d_shexp_out,
                                               dc.d_shexp_gate, stream)) != 0) {
      return rc;
    }
    std::swap(h_cur, h_alt);
    return 0;
  }

  // Runs Stage 0 on dev[0]: token_embd -> layers [0 .. end_l - 1], optionally + output head if !split_mode.
  int run_stage_decode(int g, uint32_t attn_budget, float*& out_h_cur) noexcept {
    auto& dc = dev[g];
    if (cudaSetDevice(dc.device_id) != cudaSuccess) return -60;
    const uint32_t l_begin = (g == 0) ? 0u : split_layer;
    const uint32_t l_end = (split_mode && g == 0) ? split_layer : num_layers;

    if (g == 0) {
      const int rc = launch_minicpm_embed_lookup_f32(token_embd.type, token_embd.ptr, dc.d_tok_ids, dc.d_h_a,
                                                     1u, embed_rows, hidden, dc.stream);
      if (rc != 0) return rc;
    }

    float* h_cur = dc.d_h_a;
    float* h_alt = dc.d_h_b;
    for (uint32_t l = l_begin; l < l_end; ++l) {
      const int rc = run_layer_decode(l, h_cur, h_alt, attn_budget);
      if (rc != 0) return rc;
    }
    out_h_cur = h_cur;

    if (g == output_gpu) {
      int rc = launch_fused_rmsnorm_q8_1_f32(h_cur, nullptr, output_norm, nullptr, dc.d_norm, dc.d_xq,
                                             1u, hidden, rms_eps, dc.stream);
      if (rc != 0) return rc;
      if ((rc = dispatch_linear(output_head, dc.d_xq, dc.d_norm, dc.d_logits, 1u, dc.stream)) != 0) return rc;
      if ((rc = launch_argmax_f32(dc.d_logits, valid_vocab, dc.d_next_tok, dc.stream,
                                  dc.d_argmax_vals, dc.d_argmax_idxs, 128u)) != 0) {
        return rc;
      }
    }
    return 0;
  }

  bool can_capture_gpu_graph(int g) const noexcept {
    const auto& dc = dev[g];
    if (!dc.active) return false;
    if (dc.all_resident) return true;
    // Static zero-copy baseline is also graph-capturable; dynamic LES LRU uses per-layer host LRU + async DMA
    return (!les_lru_enabled) && dc.zero_copy_ready;
  }

  bool ensure_gpu_decode_graph(int g, uint32_t attn_budget, std::string& error) {
    auto& dc = dev[g];
    if (!can_capture_gpu_graph(g)) return false;
    if (dc.decode_graph_exec && captured_attn_budget == attn_budget) return true;

    if (cudaSetDevice(dc.device_id) != cudaSuccess) {
      error = "graph_set_device_failed";
      return false;
    }
    if (dc.decode_graph_exec) {
      (void)cudaGraphExecDestroy(dc.decode_graph_exec);
      dc.decode_graph_exec = nullptr;
    }

    cudaError_t err = cudaStreamBeginCapture(dc.stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      error = std::string("graph_begin_capture_failed:") + cudaGetErrorString(err);
      return false;
    }
    float* h_out = nullptr;
    const uint64_t saved_res_hits = resident_layer_hits;
    const int rc = run_stage_decode(g, attn_budget, h_out);
    resident_layer_hits = saved_res_hits; // capture does not execute
    cudaGraph_t graph = nullptr;
    err = cudaStreamEndCapture(dc.stream, &graph);
    if (rc != 0 || err != cudaSuccess || !graph) {
      if (graph) (void)cudaGraphDestroy(graph);
      (void)cudaGetLastError();
      error = "graph_capture_failed";
      return false;
    }
    err = cudaGraphInstantiate(&dc.decode_graph_exec, graph, nullptr, nullptr, 0);
    (void)cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      dc.decode_graph_exec = nullptr;
      error = std::string("graph_instantiate_failed:") + cudaGetErrorString(err);
      return false;
    }
    dc.graph_handoff_out = h_out;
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

    if (cudaSetDevice(dev[0].device_id) != cudaSuccess ||
        cudaMemcpyAsync(dev[0].d_tok_ids, h_io->tok_ids, m_tokens * sizeof(int32_t),
                        cudaMemcpyHostToDevice, dev[0].stream) != cudaSuccess ||
        cudaMemcpyAsync(dev[0].d_pos, h_io->pos, m_tokens * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, dev[0].stream) != cudaSuccess) {
      return -10;
    }
    if (split_mode) {
      if (cudaSetDevice(dev[1].device_id) != cudaSuccess ||
          cudaMemcpyAsync(dev[1].d_pos, h_io->pos, m_tokens * sizeof(uint32_t),
                          cudaMemcpyHostToDevice, dev[1].stream) != cudaSuccess) {
        return -10;
      }
      if (cudaSetDevice(dev[0].device_id) != cudaSuccess) return -10;
    }

    if (m_tokens == 1u) {
      int rc = launch_minicpm_embed_lookup_f32(token_embd.type, token_embd.ptr, dev[0].d_tok_ids, dev[0].d_h_a,
                                               1u, embed_rows, hidden, dev[0].stream);
      if (rc != 0) return rc;
      float* h_cur = dev[0].d_h_a;
      float* h_alt = dev[0].d_h_b;
      const uint32_t l0_end = split_mode ? split_layer : num_layers;
      for (uint32_t l = 0u; l < l0_end; ++l) {
        if ((rc = run_layer_decode(l, h_cur, h_alt, attn_budget)) != 0) return rc;
      }
      if (split_mode) {
        if ((rc = transfer_hidden_dev0_to_dev1(h_cur, dev[1].d_h_a, 1u)) != 0) return rc;
        if (cudaSetDevice(dev[1].device_id) != cudaSuccess) return -61;
        h_cur = dev[1].d_h_a;
        h_alt = dev[1].d_h_b;
        for (uint32_t l = split_layer; l < num_layers; ++l) {
          if ((rc = run_layer_decode(l, h_cur, h_alt, attn_budget)) != 0) return rc;
        }
      }
      if (compute_last_logits) {
        auto& out_dc = dev[output_gpu];
        if (cudaSetDevice(out_dc.device_id) != cudaSuccess) return -62;
        if ((rc = launch_fused_rmsnorm_q8_1_f32(h_cur, nullptr, output_norm, nullptr, out_dc.d_norm, out_dc.d_xq,
                                                1u, hidden, rms_eps, out_dc.stream)) != 0) return rc;
        if ((rc = dispatch_linear(output_head, out_dc.d_xq, out_dc.d_norm, out_dc.d_logits, 1u, out_dc.stream)) != 0) return rc;
        if ((rc = launch_argmax_f32(out_dc.d_logits, valid_vocab, out_dc.d_next_tok, out_dc.stream,
                                    out_dc.d_argmax_vals, out_dc.d_argmax_idxs, 128u)) != 0) return rc;
      }
      return 0;
    }

    int rc = launch_minicpm_embed_lookup_f32(token_embd.type, token_embd.ptr, dev[0].d_tok_ids, dev[0].d_h_a,
                                             m_tokens, embed_rows, hidden, dev[0].stream);
    if (rc != 0) return rc;

    auto run_prefill_stage = [&](int g, uint32_t l_begin, uint32_t l_end, float*& h_cur) -> int {
      auto& dc = dev[g];
      if (cudaSetDevice(dc.device_id) != cudaSuccess) return -63;
      cudaStream_t stream = dc.stream;
      h_cur = dc.d_h_a;
      float* h_alt = dc.d_h_b;

      for (uint32_t l = l_begin; l < l_end; ++l) {
        const auto& ly = layers[l];
        if ((rc = launch_fused_rmsnorm_q8_1_f32(h_cur, nullptr, ly.attn_norm, nullptr, dc.d_norm, dc.d_xq,
                                                m_tokens, hidden, rms_eps, stream)) != 0) return rc;

        if (!ly.is_full_attn) {
          if ((rc = dispatch_linear(ly.attn_qkv, dc.d_xq, dc.d_norm, dc.d_qkv, m_tokens, stream)) != 0) return rc;
          if ((rc = dispatch_linear(ly.attn_gate, dc.d_xq, dc.d_norm, dc.d_z, m_tokens, stream)) != 0) return rc;
          if ((rc = dispatch_linear(ly.ssm_alpha, dc.d_xq, dc.d_norm, dc.d_alpha, m_tokens, stream)) != 0) return rc;
          if ((rc = dispatch_linear(ly.ssm_beta, dc.d_xq, dc.d_norm, dc.d_beta, m_tokens, stream)) != 0) return rc;
          if ((rc = launch_minicpm_gdn_prefill_f32(dc.d_qkv, dc.d_z, dc.d_alpha, dc.d_beta, ly.ssm_conv1d, ly.ssm_a,
                                                   ly.ssm_dt, ly.ssm_norm, ly.d_conv_state, ly.d_gdn_state,
                                                   dc.d_qkv_scr, dc.d_attn_out, m_tokens, rms_eps, stream)) != 0) return rc;
          if ((rc = launch_quantize_f32_to_q8_1(dc.d_attn_out, dc.d_attn_xq, m_tokens, 4096u, stream)) != 0) return rc;
          if ((rc = dispatch_linear(ly.ssm_out, dc.d_attn_xq, dc.d_attn_out, dc.d_delta, m_tokens, stream)) != 0) return rc;
        } else {
          if ((rc = dispatch_linear(ly.attn_q, dc.d_xq, dc.d_norm, dc.d_qkv, m_tokens, stream)) != 0) return rc;
          if ((rc = dispatch_linear(ly.attn_k, dc.d_xq, dc.d_norm, dc.d_k, m_tokens, stream)) != 0) return rc;
          if ((rc = dispatch_linear(ly.attn_v, dc.d_xq, dc.d_norm, dc.d_v, m_tokens, stream)) != 0) return rc;
          if ((rc = launch_qwen4_attn_prefill_kv(dc.d_qkv, dc.d_k, dc.d_v, ly.attn_q_norm, ly.attn_k_norm,
                                                 ly.d_k_cache, ly.d_v_cache, dc.d_attn_out, dc.d_pos, m_tokens,
                                                 max_seq, kv_type, rope_freq_base, rms_eps, stream, attn_budget)) != 0) return rc;
          if ((rc = launch_quantize_f32_to_q8_1(dc.d_attn_out, dc.d_attn_xq, m_tokens, 4096u, stream)) != 0) return rc;
          if ((rc = dispatch_linear(ly.attn_output, dc.d_attn_xq, dc.d_attn_out, dc.d_delta, m_tokens, stream)) != 0) return rc;
        }

        if ((rc = launch_fused_rmsnorm_q8_1_f32(h_cur, dc.d_delta, ly.post_attn_norm, h_alt, dc.d_norm, dc.d_xq,
                                                m_tokens, hidden, rms_eps, stream)) != 0) return rc;
        std::swap(h_cur, h_alt);

        if ((rc = launch_qwen4_router_shexp_gate_batch_f32(ly.ffn_gate_inp, ly.ffn_gate_inp_shexp, dc.d_norm,
                                                           dc.d_router_logits, dc.d_shexp_gate, m_tokens,
                                                           num_experts, hidden, stream)) != 0) return rc;
        if ((rc = launch_moe_router_softmax_topk_fast(dc.d_router_logits, m_tokens, num_experts, top_k,
                                                      dc.d_topk_idx, dc.d_topk_w, stream)) != 0) return rc;

        // Shared expert
        if ((rc = dispatch_linear(ly.shexp_gate, dc.d_xq, dc.d_norm, dc.d_shexp_g, m_tokens, stream)) != 0) return rc;
        if ((rc = dispatch_linear(ly.shexp_up, dc.d_xq, dc.d_norm, dc.d_shexp_u, m_tokens, stream)) != 0) return rc;
        if (is_q8_1_linear_type(ly.shexp_down.type)) {
          if ((rc = launch_fused_swiglu_q8_1_f32(dc.d_shexp_g, dc.d_shexp_u, dc.d_shexp_xq, m_tokens,
                                                 shexp_inter, 0.0f, stream)) != 0) return rc;
        } else {
          if ((rc = launch_minicpm_swiglu_inplace_f32(dc.d_shexp_g, dc.d_shexp_u, m_tokens,
                                                      shexp_inter, stream)) != 0) return rc;
        }
        if ((rc = dispatch_linear(ly.shexp_down, dc.d_shexp_xq, dc.d_shexp_g, dc.d_shexp_out, m_tokens, stream)) != 0) return rc;

        // CSR-grouped MoE across all m_tokens
        if ((rc = launch_qwen4_moe_block_list_build(dc.d_topk_idx, dc.d_topk_w, num_experts, m_tokens, top_k,
                                                    dc.d_csr_counts, dc.d_csr_offsets, dc.d_csr_cursors,
                                                    dc.d_csr_tokens, dc.d_csr_weights, stream)) != 0) return rc;

        const uint8_t* const* g_ptrs_e = ly.d_res_tbl_g;
        const uint8_t* const* u_ptrs_e = ly.d_res_tbl_u;
        const uint8_t* const* d_ptrs_e = ly.d_res_tbl_d;

        if (ly.resident_count == num_experts) {
          resident_layer_hits += static_cast<uint64_t>(m_tokens) * top_k;
        } else if (les_lru_enabled) {
          // LES 2.0 Prefill LRU Warmup: admits active prompt experts straight into VRAM LRU slots via prefetch_stream!
          if (cudaMemcpyAsync(h_io->csr_offsets, dc.d_csr_offsets, (num_experts + 1u) * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
              cudaStreamSynchronize(stream) != cudaSuccess) {
            return -51;
          }
          release_active_ring_slots(dc);

          std::array<int32_t, 256> active_ids{};
          std::array<LesRouteDecision, 256> decs{};
          uint32_t active_n = 0u;
          for (uint32_t e = 0u; e < num_experts; ++e) {
            h_io->csr_ptrs_g[e] = nullptr;
            h_io->csr_ptrs_u[e] = nullptr;
            h_io->csr_ptrs_d[e] = nullptr;
            if (h_io->csr_offsets[e] < h_io->csr_offsets[e + 1u]) {
              active_ids[active_n++] = static_cast<int32_t>(e);
            }
          }
          if (active_n > 0u) {
            const uint32_t unique_misses = les_cache.resolve_step(l, active_ids.data(), active_n, decs.data());
            if (unique_misses > 0u && ly.moe_done_ev &&
                cudaStreamWaitEvent(dc.prefetch_stream, ly.moe_done_ev, 0) != cudaSuccess) {
              return -52;
            }
            uint64_t xfer_bytes = 0ULL;
            for (uint32_t i = 0u; i < active_n; ++i) {
              const auto& d = decs[i];
              if (!d.valid) continue;
              const uint32_t e = d.expert_id;
              if (d.hit) {
                h_io->csr_ptrs_g[e] = ly.d_res_slab_g + static_cast<size_t>(d.slot_index) * ly.h_gate.expert_bytes;
                h_io->csr_ptrs_u[e] = ly.d_res_slab_u + static_cast<size_t>(d.slot_index) * ly.h_up.expert_bytes;
                h_io->csr_ptrs_d[e] = ly.d_res_slab_d + static_cast<size_t>(d.slot_index) * ly.h_down.expert_bytes;
              } else {
                if (!d.promoted_to_cache && d.slot_index >= kMaxStageSlots) return -53;
                uint8_t* dst_g = d.promoted_to_cache
                    ? (ly.d_res_slab_g + static_cast<size_t>(d.slot_index) * ly.h_gate.expert_bytes)
                    : (dc.d_stage_g + static_cast<size_t>(d.slot_index) * ly.h_gate.expert_bytes);
                uint8_t* dst_u = d.promoted_to_cache
                    ? (ly.d_res_slab_u + static_cast<size_t>(d.slot_index) * ly.h_up.expert_bytes)
                    : (dc.d_stage_u + static_cast<size_t>(d.slot_index) * ly.h_up.expert_bytes);
                uint8_t* dst_d = d.promoted_to_cache
                    ? (ly.d_res_slab_d + static_cast<size_t>(d.slot_index) * ly.h_down.expert_bytes)
                    : (dc.d_stage_d + static_cast<size_t>(d.slot_index) * ly.h_down.expert_bytes);
                if ((rc = enqueue_expert_matrix_dma(dc, l, e, ly.h_pinned,
                                                    ly.h_gate.h_base + static_cast<size_t>(e) * ly.h_gate.expert_bytes,
                                                    dst_g, ly.h_gate.expert_bytes)) != 0) return rc;
                if ((rc = enqueue_expert_matrix_dma(dc, l, e, ly.h_pinned,
                                                    ly.h_up.h_base + static_cast<size_t>(e) * ly.h_up.expert_bytes,
                                                    dst_u, ly.h_up.expert_bytes)) != 0) return rc;
                if ((rc = enqueue_expert_matrix_dma(dc, l, e, ly.h_pinned,
                                                    ly.h_down.h_base + static_cast<size_t>(e) * ly.h_down.expert_bytes,
                                                    dst_d, ly.h_down.expert_bytes)) != 0) return rc;
                xfer_bytes += ly.h_gate.expert_bytes + ly.h_up.expert_bytes + ly.h_down.expert_bytes;
                h_io->csr_ptrs_g[e] = dst_g;
                h_io->csr_ptrs_u[e] = dst_u;
                h_io->csr_ptrs_d[e] = dst_d;
              }
            }
            if (unique_misses > 0u) {
              les_cache.record_transfer_bytes(xfer_bytes);
              if (cudaEventRecord(dc.down_ready_ev, dc.prefetch_stream) != cudaSuccess ||
                  cudaStreamWaitEvent(stream, dc.down_ready_ev, 0) != cudaSuccess) {
                return -54;
              }
            }
          }
          const size_t tb = static_cast<size_t>(num_experts) * sizeof(uint8_t*);
          if (cudaMemcpyAsync(dc.d_csr_ptrs_g, h_io->csr_ptrs_g, tb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
              cudaMemcpyAsync(dc.d_csr_ptrs_u, h_io->csr_ptrs_u, tb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
              cudaMemcpyAsync(dc.d_csr_ptrs_d, h_io->csr_ptrs_d, tb, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return -55;
          }
          g_ptrs_e = dc.d_csr_ptrs_g;
          u_ptrs_e = dc.d_csr_ptrs_u;
          d_ptrs_e = dc.d_csr_ptrs_d;
        } else {
          // Static baseline prefill (zero-copy or staged H2D)
          if (ly.zero_copy_ok) {
            const uint8_t* hg = ly.h_gate.d_mapped ? ly.h_gate.d_mapped : ly.d_res_slab_g;
            const uint8_t* hu = ly.h_up.d_mapped ? ly.h_up.d_mapped : ly.d_res_slab_u;
            const uint8_t* hd = ly.h_down.d_mapped ? ly.h_down.d_mapped : ly.d_res_slab_d;
            if (!launch_mono_moe_route_by_eid_3(dc.d_csr_offsets, ly.d_res_tbl_g, ly.d_res_tbl_u, ly.d_res_tbl_d,
                                                hg, hu, hd, dc.d_stage_g, dc.d_stage_u, dc.d_stage_d,
                                                ly.h_gate.expert_bytes, ly.h_up.expert_bytes, ly.h_down.expert_bytes,
                                                num_experts, kMaxStageSlots, dc.d_miss_counter,
                                                dc.d_csr_ptrs_g, dc.d_csr_ptrs_u, dc.d_csr_ptrs_d,
                                                dc.d_miss_g, dc.d_miss_u, dc.d_miss_d, stream) ||
                !launch_mono_moe_pull_zero_copy_3(dc.d_miss_g, dc.d_miss_u, dc.d_miss_d,
                                                  dc.d_stage_g, dc.d_stage_u, dc.d_stage_d,
                                                  ly.h_gate.expert_bytes, ly.h_up.expert_bytes, ly.h_down.expert_bytes,
                                                  kMaxStageSlots, stream)) {
              return -3;
            }
          } else {
            if (cudaMemcpyAsync(h_io->csr_offsets, dc.d_csr_offsets, (num_experts + 1u) * sizeof(uint32_t),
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
                uint8_t* sg = dc.d_stage_g + static_cast<size_t>(slot) * ly.h_gate.expert_bytes;
                uint8_t* su = dc.d_stage_u + static_cast<size_t>(slot) * ly.h_up.expert_bytes;
                uint8_t* sd = dc.d_stage_d + static_cast<size_t>(slot) * ly.h_down.expert_bytes;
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
            if (cudaMemcpyAsync(dc.d_csr_ptrs_g, h_io->csr_ptrs_g, tb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(dc.d_csr_ptrs_u, h_io->csr_ptrs_u, tb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(dc.d_csr_ptrs_d, h_io->csr_ptrs_d, tb, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
              return -12;
            }
          }
          g_ptrs_e = dc.d_csr_ptrs_g;
          u_ptrs_e = dc.d_csr_ptrs_u;
          d_ptrs_e = dc.d_csr_ptrs_d;
        }

        if ((rc = launch_minicpm_moe_gate_up_swiglu_csr_q8_1(ly.h_gate.type, g_ptrs_e, ly.h_up.type, u_ptrs_e,
                                                             dc.d_csr_offsets, dc.d_csr_tokens, num_experts,
                                                             dc.d_xq, dc.d_moe_act_q, hidden, moe_inter, stream)) != 0) return rc;
        if ((rc = launch_minicpm_moe_down_sum_csr_q8_1(ly.h_down.type, d_ptrs_e, dc.d_csr_offsets, dc.d_csr_tokens,
                                                       dc.d_csr_weights, num_experts, m_tokens, dc.d_moe_act_q,
                                                       dc.d_moe_out, hidden, moe_inter, stream)) != 0) return rc;
        if ((rc = launch_minicpm_residual_shexp_combine_f32(h_cur, dc.d_moe_out, dc.d_shexp_out, dc.d_shexp_gate,
                                                            m_tokens, hidden, stream)) != 0) return rc;
        if (ly.moe_done_ev && cudaEventRecord(ly.moe_done_ev, stream) != cudaSuccess) return -56;
      }
      return 0;
    };

    float* h_cur = nullptr;
    const uint32_t l0_end = split_mode ? split_layer : num_layers;
    if ((rc = run_prefill_stage(0, 0u, l0_end, h_cur)) != 0) return rc;
    if (split_mode) {
      if ((rc = transfer_hidden_dev0_to_dev1(h_cur, dev[1].d_h_a, m_tokens)) != 0) return rc;
      if ((rc = run_prefill_stage(1, split_layer, num_layers, h_cur)) != 0) return rc;
    }

    if (compute_last_logits) {
      auto& out_dc = dev[output_gpu];
      if (cudaSetDevice(out_dc.device_id) != cudaSuccess) return -64;
      const float* h_last = h_cur + static_cast<size_t>(m_tokens - 1u) * hidden;
      if ((rc = launch_fused_rmsnorm_q8_1_f32(h_last, nullptr, output_norm, nullptr, out_dc.d_norm, out_dc.d_xq,
                                              1u, hidden, rms_eps, out_dc.stream)) != 0) return rc;
      if ((rc = dispatch_linear(output_head, out_dc.d_xq, out_dc.d_norm, out_dc.d_logits, 1u, out_dc.stream)) != 0) return rc;
      if ((rc = launch_argmax_f32(out_dc.d_logits, valid_vocab, out_dc.d_next_tok, out_dc.stream,
                                  out_dc.d_argmax_vals, out_dc.d_argmax_idxs, 128u)) != 0) return rc;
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
  primary_vram_bytes_ = 0;
  secondary_vram_bytes_ = 0;
  expert_vram_bytes_gpu0_ = 0;
  expert_vram_bytes_gpu1_ = 0;
  resident_experts_gpu0_ = 0;
  resident_experts_gpu1_ = 0;
  all_experts_resident_ = false;
  split_mode_ = false;
  split_layer_ = 0;
  primary_device_ = 0;
  secondary_device_ = -1;
  p2p_enabled_ = false;
  les_lru_enabled_ = false;
}

bool MiniCpmRunner::load(const std::string& gguf_path,
                         const MiniCpmLoadOptions& opts,
                         std::string& error) {
  unload();
  error.clear();

  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    error = "no_cuda_devices";
    return false;
  }
  if (opts.device_index < 0 || opts.device_index >= dev_count) {
    error = "invalid_primary_device_index";
    return false;
  }
  const bool want_split = (opts.secondary_device_index >= 0) &&
                          (opts.secondary_device_index != opts.device_index || opts.allow_same_device_split);
  if (opts.secondary_device_index >= 0 && opts.secondary_device_index >= dev_count) {
    error = "invalid_secondary_device_index";
    return false;
  }

  auto im = std::make_unique<Impl>();
  im->split_mode = want_split;
  im->output_gpu = want_split ? 1 : 0;
  im->les_lru_enabled = opts.enable_les_lru;
  im->max_seq = std::clamp<uint32_t>(opts.max_seq_len, 256u, 32768u);
  im->kv_type = to_kernel_kv_type(opts.kv_type);

  if (!im->model.open(gguf_path, error)) return false;
  const auto& m = im->model.meta();
  if (m.block_count == 0u || m.embedding_length != kHiddenDim || m.head_count != 16u ||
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
  if (want_split && m.block_count < 2u) {
    error = "split_requires_at_least_2_layers";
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

  // Initialize DeviceContext(s)
  const int num_gpus = want_split ? 2 : 1;
  im->dev[0].device_id = opts.device_index;
  im->dev[0].active = true;
  if (want_split) {
    im->dev[1].device_id = opts.secondary_device_index;
    im->dev[1].active = true;
  }

  for (int g = 0; g < num_gpus; ++g) {
    auto& dc = im->dev[g];
    if (cudaSetDevice(dc.device_id) != cudaSuccess ||
        cudaStreamCreateWithFlags(&dc.stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&dc.router_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&dc.topk_d2h_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&dc.gu_ready_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&dc.down_ready_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&dc.handoff_ev, cudaEventDisableTiming) != cudaSuccess) {
      error = "cuda_context_init_failed";
      im->release_all();
      return false;
    }
  }

  if (want_split && im->dev[0].device_id != im->dev[1].device_id) {
    int can01 = 0, can10 = 0;
    (void)cudaDeviceCanAccessPeer(&can01, im->dev[0].device_id, im->dev[1].device_id);
    (void)cudaDeviceCanAccessPeer(&can10, im->dev[1].device_id, im->dev[0].device_id);
    if (can01 && can10) {
      (void)cudaSetDevice(im->dev[0].device_id);
      cudaError_t e0 = cudaDeviceEnablePeerAccess(im->dev[1].device_id, 0);
      if (e0 != cudaSuccess) {
        cudaGetLastError();
        if (e0 == cudaErrorPeerAccessAlreadyEnabled) e0 = cudaSuccess;
      }
      (void)cudaSetDevice(im->dev[1].device_id);
      cudaError_t e1 = cudaDeviceEnablePeerAccess(im->dev[0].device_id, 0);
      if (e1 != cudaSuccess) {
        cudaGetLastError();
        if (e1 == cudaErrorPeerAccessAlreadyEnabled) e1 = cudaSuccess;
      }
      im->p2p_enabled = (e0 == cudaSuccess && e1 == cudaSuccess);
    }
  }

  (void)cudaSetDevice(im->dev[0].device_id);
  if (cudaHostAlloc(&im->h_io, sizeof(Impl::PinnedIo), cudaHostAllocPortable) != cudaSuccess) {
    error = "cudaHostAlloc_io_failed";
    im->release_all();
    return false;
  }

  // Decide Dual-GPU Split Layer using LES 2.0 Split Planner before uploading weights!
  if (want_split) {
    size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
    if (cudaSetDevice(im->dev[0].device_id) != cudaSuccess ||
        cudaMemGetInfo(&free0, &tot0) != cudaSuccess ||
        cudaSetDevice(im->dev[1].device_id) != cudaSuccess ||
        cudaMemGetInfo(&free1, &tot1) != cudaSuccess) {
      error = "cudaMemGetInfo_split_failed";
      im->release_all();
      return false;
    }
    if (im->dev[0].device_id == im->dev[1].device_id) {
      free0 /= 2u;
      free1 = free0;
    }
    const TensorView* tv_emb = im->model.find_tensor("token_embd.weight");
    const TensorView* tv_out = im->model.find_tensor("output.weight");
    const TensorView* tv_g0 = im->model.find_tensor("blk.0.ffn_gate_exps.weight");
    const TensorView* tv_u0 = im->model.find_tensor("blk.0.ffn_up_exps.weight");
    const TensorView* tv_d0 = im->model.find_tensor("blk.0.ffn_down_exps.weight");
    const uint64_t exp_per_layer =
        (tv_g0 ? tv_g0->n_bytes : 0ULL) + (tv_u0 ? tv_u0->n_bytes : 0ULL) + (tv_d0 ? tv_d0->n_bytes : 0ULL);
    const uint64_t kv_bytes_per_tok = qwen4_kv_bytes_per_token(im->kv_type);
    const uint64_t est_trunk_per_layer =
        (35ULL * 1024ULL * 1024ULL) + (static_cast<uint64_t>(im->max_seq) * kv_bytes_per_tok / 2ULL);

    LesDualGpuSplitRequest sreq;
    sreq.gpu0_available_vram_bytes = static_cast<uint64_t>(free0);
    sreq.gpu1_available_vram_bytes = static_cast<uint64_t>(free1);
    sreq.vram_reserve_bytes = 512ULL * 1024ULL * 1024ULL;
    sreq.embed_bytes = tv_emb ? tv_emb->n_bytes : 0ULL;
    sreq.output_head_bytes = tv_out ? tv_out->n_bytes : 0ULL;
    sreq.trunk_and_kv_per_layer_bytes = est_trunk_per_layer;
    sreq.experts_per_layer_bytes = exp_per_layer;
    sreq.num_layers = im->num_layers;
    sreq.experts_per_layer = im->num_experts;
    sreq.forced_split_layer = opts.split_layer;

    const auto splan = compute_les_dual_gpu_split_plan(sreq);
    if (!splan.valid) {
      error = "invalid_split_layer";
      im->release_all();
      return false;
    }
    im->split_layer = splan.split_layer;
  } else {
    im->split_layer = im->num_layers;
  }

  uint64_t trunk_b = 0;
  uint64_t state_b = 0;
  uint64_t exp_b = 0;

  if (!im->upload_raw(0, "token_embd.weight", im->token_embd, im->hidden, 0u, trunk_b, error) ||
      !im->upload_f32(im->output_gpu, "output_norm.weight", &im->output_norm, im->hidden, trunk_b, error) ||
      !im->upload_raw(im->output_gpu, "output.weight", im->output_head, im->hidden, 0u, trunk_b, error)) {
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
  uint64_t gpu_experts_total[2] = {0ULL, 0ULL};
  uint32_t gpu_layer_count[2] = {0u, 0u};
  uint64_t max_g_eb[2] = {0ULL, 0ULL};
  uint64_t max_u_eb[2] = {0ULL, 0ULL};
  uint64_t max_d_eb[2] = {0ULL, 0ULL};

  // Phase 1: Upload trunk, attention, router, shared-expert weights + allocate per-layer states on owning GPU
  const uint64_t kv_bytes_per_tok = qwen4_kv_bytes_per_token(im->kv_type);
  for (uint32_t l = 0u; l < im->num_layers; ++l) {
    auto& ly = im->layers[l];
    const int g = (want_split && l >= im->split_layer) ? 1 : 0;
    ly.gpu_idx = g;
    ++gpu_layer_count[g];
    ly.is_full_attn = m.is_full_attention_layer(l);
    const std::string p = "blk." + std::to_string(l) + ".";

    bool ok = im->upload_f32(g, p + "attn_norm.weight", &ly.attn_norm, im->hidden, trunk_b, error) &&
              im->upload_f32(g, p + "post_attention_norm.weight", &ly.post_attn_norm, im->hidden, trunk_b, error) &&
              im->upload_f32(g, p + "ffn_gate_inp.weight", &ly.ffn_gate_inp,
                             static_cast<uint64_t>(im->num_experts) * im->hidden, trunk_b, error) &&
              im->upload_f32(g, p + "ffn_gate_inp_shexp.weight", &ly.ffn_gate_inp_shexp, im->hidden, trunk_b, error) &&
              im->upload_raw(g, p + "ffn_gate_shexp.weight", ly.shexp_gate, im->hidden, im->shexp_inter, trunk_b, error) &&
              im->upload_raw(g, p + "ffn_up_shexp.weight", ly.shexp_up, im->hidden, im->shexp_inter, trunk_b, error) &&
              im->upload_raw(g, p + "ffn_down_shexp.weight", ly.shexp_down, im->shexp_inter, im->hidden, trunk_b, error);
    if (!ok) { im->release_all(); return false; }

    if (!ly.is_full_attn) {
      ok = im->upload_raw(g, p + "attn_qkv.weight", ly.attn_qkv, im->hidden, 8192u, trunk_b, error) &&
           im->upload_raw(g, p + "attn_gate.weight", ly.attn_gate, im->hidden, 4096u, trunk_b, error) &&
           im->upload_raw(g, p + "ssm_alpha.weight", ly.ssm_alpha, im->hidden, 32u, trunk_b, error) &&
           im->upload_raw(g, p + "ssm_beta.weight", ly.ssm_beta, im->hidden, 32u, trunk_b, error) &&
           im->upload_f32(g, p + "ssm_a", &ly.ssm_a, 32ULL, trunk_b, error) &&
           im->upload_f32(g, p + "ssm_dt.bias", &ly.ssm_dt, 32ULL, trunk_b, error) &&
           im->upload_f32(g, p + "ssm_conv1d.weight", &ly.ssm_conv1d, 8192ULL * 4ULL, trunk_b, error) &&
           im->upload_f32(g, p + "ssm_norm.weight", &ly.ssm_norm, 128ULL, trunk_b, error) &&
           im->upload_raw(g, p + "ssm_out.weight", ly.ssm_out, 4096u, im->hidden, trunk_b, error);
      if (!ok) { im->release_all(); return false; }

      ly.d_conv_state = static_cast<float*>(im->alloc_dev(g, 4ULL * 8192ULL * sizeof(float), state_b, error));
      ly.d_gdn_state = static_cast<float*>(im->alloc_dev(g, 32ULL * 128ULL * 128ULL * sizeof(float), state_b, error));
      if (!ly.d_conv_state || !ly.d_gdn_state) { im->release_all(); return false; }
    } else {
      ok = im->upload_raw(g, p + "attn_q.weight", ly.attn_q, im->hidden, 8192u, trunk_b, error) &&
           im->upload_raw(g, p + "attn_k.weight", ly.attn_k, im->hidden, 512u, trunk_b, error) &&
           im->upload_raw(g, p + "attn_v.weight", ly.attn_v, im->hidden, 512u, trunk_b, error) &&
           im->upload_f32(g, p + "attn_q_norm.weight", &ly.attn_q_norm, 256ULL, trunk_b, error) &&
           im->upload_f32(g, p + "attn_k_norm.weight", &ly.attn_k_norm, 256ULL, trunk_b, error) &&
           im->upload_raw(g, p + "attn_output.weight", ly.attn_output, 4096u, im->hidden, trunk_b, error);
      if (!ok) { im->release_all(); return false; }

      const size_t kv_sz = static_cast<size_t>(im->max_seq) * static_cast<size_t>(kv_bytes_per_tok);
      ly.d_k_cache = im->alloc_dev(g, kv_sz, state_b, error);
      ly.d_v_cache = im->alloc_dev(g, kv_sz, state_b, error);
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
    gpu_experts_total[g] += ly.h_gate.total_bytes + ly.h_up.total_bytes + ly.h_down.total_bytes;
    max_g_eb[g] = std::max(max_g_eb[g], ly.h_gate.expert_bytes);
    max_u_eb[g] = std::max(max_u_eb[g], ly.h_up.expert_bytes);
    max_d_eb[g] = std::max(max_d_eb[g], ly.h_down.expert_bytes);

    if (cudaSetDevice(im->dev[g].device_id) != cudaSuccess ||
        cudaEventCreateWithFlags(&ly.moe_done_ev, cudaEventDisableTiming) != cudaSuccess) {
      error = "layer_event_create_failed";
      im->release_all();
      return false;
    }
  }

  // Phase 2: Allocate per-GPU scratch & activation buffers BEFORE expert cache sizing
  for (int g = 0; g < num_gpus; ++g) {
    auto& dc = im->dev[g];
    bool scr_ok = true;
    auto alloc_scr = [&](size_t bytes) -> void* {
      void* p = im->alloc_dev(g, bytes, state_b, error);
      if (!p) scr_ok = false;
      return p;
    };
    if (g == 0) {
      dc.d_tok_ids = static_cast<int32_t*>(alloc_scr(kMaxBatch * sizeof(int32_t)));
    }
    dc.d_pos = static_cast<uint32_t*>(alloc_scr(kMaxBatch * sizeof(uint32_t)));
    dc.d_h_a = static_cast<float*>(alloc_scr(kMaxBatch * im->hidden * sizeof(float)));
    dc.d_h_b = static_cast<float*>(alloc_scr(kMaxBatch * im->hidden * sizeof(float)));
    dc.d_norm = static_cast<float*>(alloc_scr(kMaxBatch * im->hidden * sizeof(float)));
    dc.d_xq = static_cast<BlockQ8_1*>(alloc_scr(kMaxBatch * (im->hidden / 32u) * sizeof(BlockQ8_1)));
    dc.d_qkv = static_cast<float*>(alloc_scr(kMaxBatch * 8192u * sizeof(float)));
    dc.d_qkv_scr = static_cast<float*>(alloc_scr(kMaxBatch * 8192u * sizeof(float)));
    dc.d_z = static_cast<float*>(alloc_scr(kMaxBatch * 4096u * sizeof(float)));
    dc.d_alpha = static_cast<float*>(alloc_scr(kMaxBatch * 32u * sizeof(float)));
    dc.d_beta = static_cast<float*>(alloc_scr(kMaxBatch * 32u * sizeof(float)));
    dc.d_k = static_cast<float*>(alloc_scr(kMaxBatch * 512u * sizeof(float)));
    dc.d_v = static_cast<float*>(alloc_scr(kMaxBatch * 512u * sizeof(float)));
    dc.d_attn_out = static_cast<float*>(alloc_scr(kMaxBatch * 4096u * sizeof(float)));
    dc.d_attn_xq = static_cast<BlockQ8_1*>(alloc_scr(kMaxBatch * (4096u / 32u) * sizeof(BlockQ8_1)));
    dc.d_delta = static_cast<float*>(alloc_scr(kMaxBatch * im->hidden * sizeof(float)));
    dc.d_router_logits = static_cast<float*>(alloc_scr(kMaxBatch * im->num_experts * sizeof(float)));
    dc.d_shexp_gate = static_cast<float*>(alloc_scr(kMaxBatch * sizeof(float)));
    dc.d_topk_idx = static_cast<int32_t*>(alloc_scr(kMaxBatch * im->top_k * sizeof(int32_t)));
    dc.d_topk_w = static_cast<float*>(alloc_scr(kMaxBatch * im->top_k * sizeof(float)));
    dc.d_shexp_g = static_cast<float*>(alloc_scr(kMaxBatch * im->shexp_inter * sizeof(float)));
    dc.d_shexp_u = static_cast<float*>(alloc_scr(kMaxBatch * im->shexp_inter * sizeof(float)));
    dc.d_shexp_xq = static_cast<BlockQ8_1*>(alloc_scr(kMaxBatch * (im->shexp_inter / 32u) * sizeof(BlockQ8_1)));
    dc.d_shexp_out = static_cast<float*>(alloc_scr(kMaxBatch * im->hidden * sizeof(float)));
    dc.d_moe_act_q = static_cast<BlockQ8_1*>(alloc_scr(kMaxBatch * im->top_k * (im->moe_inter / 32u) * sizeof(BlockQ8_1)));
    dc.d_moe_out = static_cast<float*>(alloc_scr(kMaxBatch * im->hidden * sizeof(float)));
    dc.d_route_ptrs24 = static_cast<const uint8_t**>(alloc_scr(3u * im->top_k * sizeof(uint8_t*)));
    dc.d_miss_g = static_cast<const uint8_t**>(alloc_scr(kMaxStageSlots * sizeof(uint8_t*)));
    dc.d_miss_u = static_cast<const uint8_t**>(alloc_scr(kMaxStageSlots * sizeof(uint8_t*)));
    dc.d_miss_d = static_cast<const uint8_t**>(alloc_scr(kMaxStageSlots * sizeof(uint8_t*)));
    dc.d_csr_ptrs_g = static_cast<const uint8_t**>(alloc_scr(im->num_experts * sizeof(uint8_t*)));
    dc.d_csr_ptrs_u = static_cast<const uint8_t**>(alloc_scr(im->num_experts * sizeof(uint8_t*)));
    dc.d_csr_ptrs_d = static_cast<const uint8_t**>(alloc_scr(im->num_experts * sizeof(uint8_t*)));
    dc.d_csr_counts = static_cast<uint32_t*>(alloc_scr(im->num_experts * sizeof(uint32_t)));
    dc.d_csr_offsets = static_cast<uint32_t*>(alloc_scr((im->num_experts + 1u) * sizeof(uint32_t)));
    dc.d_csr_cursors = static_cast<uint32_t*>(alloc_scr(im->num_experts * sizeof(uint32_t)));
    dc.d_csr_tokens = static_cast<uint32_t*>(alloc_scr(kMaxBatch * im->top_k * sizeof(uint32_t)));
    dc.d_csr_weights = static_cast<float*>(alloc_scr(kMaxBatch * im->top_k * sizeof(float)));
    dc.d_miss_counter = static_cast<uint32_t*>(alloc_scr(sizeof(uint32_t)));
    if (g == im->output_gpu) {
      dc.d_next_tok = static_cast<int32_t*>(alloc_scr(sizeof(int32_t)));
      dc.d_logits = static_cast<float*>(alloc_scr(static_cast<size_t>(im->logit_rows) * sizeof(float)));
      dc.d_argmax_vals = static_cast<float*>(alloc_scr(128u * sizeof(float)));
      dc.d_argmax_idxs = static_cast<int32_t*>(alloc_scr(128u * sizeof(int32_t)));
    }
    if (!scr_ok) { im->release_all(); return false; }
  }

  // Phase 3: Per-GPU LES 2.0 Expert Residency Sizing & Slab Upload
  uint64_t per_layer_budget[2] = {0ULL, 0ULL};
  for (int g = 0; g < num_gpus; ++g) {
    auto& dc = im->dev[g];
    size_t free_vram = 0, total_vram = 0;
    if (cudaSetDevice(dc.device_id) != cudaSuccess ||
        cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
      error = "cudaMemGetInfo_failed";
      im->release_all();
      return false;
    }
    const uint64_t safety_margin = 512ULL * 1024ULL * 1024ULL;
    uint64_t usable_vram = (free_vram > safety_margin) ? (free_vram - safety_margin) : 0ULL;
    if (want_split && im->dev[0].device_id == im->dev[1].device_id) {
      // Split available VRAM equally between both virtual GPUs because expert slabs are allocated in Phase 4.
      usable_vram /= 2ULL;
    }
    const uint64_t req_cap = (g == 0) ? opts.expert_cache_bytes : opts.secondary_expert_cache_bytes;
    const uint64_t budget = (req_cap == 0ULL) ? usable_vram : std::min(req_cap, usable_vram);
    const uint64_t stage_bytes_needed = static_cast<uint64_t>(kMaxStageSlots) * (max_g_eb[g] + max_u_eb[g] + max_d_eb[g]);

    LesBudgetRequest breq;
    breq.available_vram_bytes = budget;
    breq.vram_reserve_bytes = 0ULL; // already deducted safety_margin above
    breq.trunk_and_kv_bytes = 0ULL; // already allocated above
    breq.sidecars_bytes = (budget >= gpu_experts_total[g]) ? 0ULL : stage_bytes_needed;
    breq.model_experts_total_bytes = gpu_experts_total[g];
    breq.num_layers = std::max<uint32_t>(1u, gpu_layer_count[g]);
    breq.experts_per_layer = im->num_experts;
    const auto plan = compute_les_placement_plan(breq);

    dc.all_resident = plan.fits_fully_in_vram;
    const uint64_t eff_budget = dc.all_resident
        ? gpu_experts_total[g]
        : ((budget > stage_bytes_needed) ? (budget - stage_bytes_needed) : 0ULL);
    per_layer_budget[g] = eff_budget / std::max<uint32_t>(1u, gpu_layer_count[g]);

    const uint32_t stage_slots = dc.all_resident ? 1u : kMaxStageSlots;
    dc.d_stage_g = static_cast<uint8_t*>(im->alloc_dev(g, static_cast<size_t>(stage_slots) * max_g_eb[g], state_b, error));
    dc.d_stage_u = static_cast<uint8_t*>(im->alloc_dev(g, static_cast<size_t>(stage_slots) * max_u_eb[g], state_b, error));
    dc.d_stage_d = static_cast<uint8_t*>(im->alloc_dev(g, static_cast<size_t>(stage_slots) * max_d_eb[g], state_b, error));
    if (!dc.d_stage_g || !dc.d_stage_u || !dc.d_stage_d) {
      im->release_all();
      return false;
    }

    if (!dc.all_resident) {
      // Initialize LES 2.0 pinned-host ring prefetcher (external-target mode: zero duplicate device VRAM!)
      const uint64_t max_single_mat = std::max<uint64_t>({max_g_eb[g], max_u_eb[g], max_d_eb[g], uint64_t{1}});
      const uint32_t ring_slots = std::max<uint32_t>(24u, 3u * im->top_k);
      if (dc.ring_prefetcher.init(ring_slots, max_single_mat, dc.device_id, true, false) == 0) {
        dc.prefetch_stream = static_cast<cudaStream_t>(dc.ring_prefetcher.prefetch_stream());
        dc.owns_prefetch_stream = false;
      } else {
        (void)cudaGetLastError();
        if (cudaSetDevice(dc.device_id) != cudaSuccess ||
            cudaStreamCreateWithFlags(&dc.prefetch_stream, cudaStreamNonBlocking) != cudaSuccess) {
          error = "prefetch_stream_create_failed";
          im->release_all();
          return false;
        }
        dc.owns_prefetch_stream = true;
      }
    }
    dc.min_resident_experts = im->num_experts;
  }

  im->all_resident = im->dev[0].all_resident && (!want_split || im->dev[1].all_resident);

  struct PendingSpan {
    uintptr_t lo = 0;
    uintptr_t hi = 0;
  };
  std::vector<PendingSpan> pending_spans;
  const uintptr_t file_lo = reinterpret_cast<uintptr_t>(im->model.file_data());
  const uintptr_t file_hi = file_lo + static_cast<uintptr_t>(im->model.file_size());
  constexpr uintptr_t kPageSize = 4096u;
  std::vector<uint32_t> lru_slots_per_layer(im->num_layers, 0u);

  for (uint32_t l = 0u; l < im->num_layers; ++l) {
    auto& ly = im->layers[l];
    const int g = ly.gpu_idx;
    auto& dc = im->dev[g];
    if (cudaSetDevice(dc.device_id) != cudaSuccess) {
      error = "cudaSetDevice_slab_failed";
      im->release_all();
      return false;
    }

    const uint64_t tri_eb = ly.h_gate.expert_bytes + ly.h_up.expert_bytes + ly.h_down.expert_bytes;
    const uint32_t res_n = dc.all_resident
        ? im->num_experts
        : static_cast<uint32_t>(std::min<uint64_t>(im->num_experts, per_layer_budget[g] / std::max<uint64_t>(1ULL, tri_eb)));
    ly.resident_count = res_n;
    lru_slots_per_layer[l] = res_n;
    dc.min_resident_experts = std::min(dc.min_resident_experts, res_n);

    if (res_n > 0u) {
      const size_t sg = static_cast<size_t>(res_n) * ly.h_gate.expert_bytes;
      const size_t su = static_cast<size_t>(res_n) * ly.h_up.expert_bytes;
      const size_t sd = static_cast<size_t>(res_n) * ly.h_down.expert_bytes;
      ly.d_res_slab_g = static_cast<uint8_t*>(im->alloc_dev(g, sg, exp_b, error));
      ly.d_res_slab_u = static_cast<uint8_t*>(im->alloc_dev(g, su, exp_b, error));
      ly.d_res_slab_d = static_cast<uint8_t*>(im->alloc_dev(g, sd, exp_b, error));
      if (!ly.d_res_slab_g || !ly.d_res_slab_u || !ly.d_res_slab_d) { im->release_all(); return false; }
      dc.expert_vram_bytes += sg + su + sd;
      if (cudaMemcpy(ly.d_res_slab_g, ly.h_gate.h_base, sg, cudaMemcpyHostToDevice) != cudaSuccess ||
          cudaMemcpy(ly.d_res_slab_u, ly.h_up.h_base, su, cudaMemcpyHostToDevice) != cudaSuccess ||
          cudaMemcpy(ly.d_res_slab_d, ly.h_down.h_base, sd, cudaMemcpyHostToDevice) != cudaSuccess) {
        error = "expert_slab_upload_failed";
        im->release_all();
        return false;
      }
    }

    if (res_n < im->num_experts) {
      // With dynamic LRU, ANY expert [0..num_experts) can be evicted and later re-fetched,
      // so pin the full expert tensor span (static mode only needs [res_n..num_experts)).
      const uint32_t span_start_e = im->les_lru_enabled ? 0u : res_n;
      auto enqueue_span = [&](const HostExpertTensor& he) {
        if (!he.h_base || ((reinterpret_cast<uintptr_t>(he.h_base) & 15u) != 0u)) return;
        const uintptr_t nr_lo = reinterpret_cast<uintptr_t>(he.h_base) + static_cast<uintptr_t>(span_start_e) * he.expert_bytes;
        const uintptr_t nr_hi = reinterpret_cast<uintptr_t>(he.h_base) + static_cast<uintptr_t>(he.total_bytes);
        if (nr_lo < file_lo || nr_hi > file_hi || nr_lo >= nr_hi) return;
        const uintptr_t p_lo = std::max(file_lo, nr_lo & ~(kPageSize - 1u));
        const uintptr_t file_hi_aligned = file_hi & ~(kPageSize - 1u);
        const uintptr_t p_hi = std::min(file_hi_aligned, (nr_hi + kPageSize - 1u) & ~(kPageSize - 1u));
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
    ly.d_res_tbl_g = static_cast<const uint8_t**>(im->alloc_dev(g, tb, state_b, error));
    ly.d_res_tbl_u = static_cast<const uint8_t**>(im->alloc_dev(g, tb, state_b, error));
    ly.d_res_tbl_d = static_cast<const uint8_t**>(im->alloc_dev(g, tb, state_b, error));
    if (!ly.d_res_tbl_g || !ly.d_res_tbl_u || !ly.d_res_tbl_d) { im->release_all(); return false; }
    if (cudaMemcpy(ly.d_res_tbl_g, tbl_g.data(), tb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ly.d_res_tbl_u, tbl_u.data(), tb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ly.d_res_tbl_d, tbl_d.data(), tb, cudaMemcpyHostToDevice) != cudaSuccess) {
      error = "expert_ptr_table_upload_failed";
      im->release_all();
      return false;
    }
  }

  // Initialize LES 2.0 O(1) LRU expert cache and bind initially uploaded experts [0 .. res_n)
  if (!im->les_cache.init(im->num_layers, im->num_experts, lru_slots_per_layer)) {
    error = "les_lru_cache_init_failed";
    im->release_all();
    return false;
  }
  for (uint32_t l = 0u; l < im->num_layers; ++l) {
    for (uint32_t e = 0u; e < im->layers[l].resident_count; ++e) {
      (void)im->les_cache.bind_initial(l, e, e);
    }
  }

  // Register merged 4 KiB page-aligned host spans for portable direct DMA / zero-copy.
  // If OS ulimit -l rejects host pinning, LES 2.0 transparently falls back to LesPinnedRingPrefetcher bounce slots.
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

    int ro_supported = 1;
    for (int g = 0; g < num_gpus; ++g) {
      int attr = 0;
      (void)cudaSetDevice(im->dev[g].device_id);
      if (cudaDeviceGetAttribute(&attr, cudaDevAttrHostRegisterReadOnlySupported, im->dev[g].device_id) != cudaSuccess) {
        cudaGetLastError();
        attr = 0;
      }
      if (attr == 0) ro_supported = 0;
    }
    // Only register read-only mmap spans when the driver actually supports cudaHostRegisterReadOnly;
    // otherwise skip cudaHostRegister cleanly and stream through LesPinnedRingPrefetcher bounce slots.
    if (ro_supported) {
      const unsigned int reg_flags = cudaHostRegisterPortable | cudaHostRegisterMapped | cudaHostRegisterReadOnly;
      for (const auto& sp : merged) {
        void* hp = reinterpret_cast<void*>(sp.lo);
        const size_t sz = static_cast<size_t>(sp.hi - sp.lo);
        if (sz == 0u || (sz & (kPageSize - 1u)) != 0u) continue;
        if (cudaHostRegister(hp, sz, reg_flags) == cudaSuccess) {
          RegisteredSpan rspan{};
          rspan.host_ptr = hp;
          rspan.bytes = sz;
          bool any_ok = false;
          for (int g = 0; g < num_gpus; ++g) {
            (void)cudaSetDevice(im->dev[g].device_id);
            void* dp = nullptr;
            if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp != nullptr) {
              rspan.dev_ptr[g] = static_cast<uint8_t*>(dp);
              any_ok = true;
            } else {
              cudaGetLastError();
            }
          }
          if (any_ok) {
            im->registered_spans.push_back(rspan);
          } else {
            (void)cudaHostUnregister(hp);
          }
        } else {
          cudaGetLastError();
        }
      }
    }

    auto resolve_mapped = [&](HostExpertTensor& he, int g, uint32_t span_start_e) -> bool {
      if (!he.h_base || ((reinterpret_cast<uintptr_t>(he.h_base) & 15u) != 0u)) return false;
      const uintptr_t nr_lo = reinterpret_cast<uintptr_t>(he.h_base) + static_cast<uintptr_t>(span_start_e) * he.expert_bytes;
      const uintptr_t nr_hi = reinterpret_cast<uintptr_t>(he.h_base) + static_cast<uintptr_t>(he.total_bytes);
      for (const auto& sp : im->registered_spans) {
        if (!sp.dev_ptr[g]) continue;
        const uintptr_t s_lo = reinterpret_cast<uintptr_t>(sp.host_ptr);
        const uintptr_t s_hi = s_lo + sp.bytes;
        if (nr_lo >= s_lo && nr_hi <= s_hi) {
          const uintptr_t dev_nr = reinterpret_cast<uintptr_t>(sp.dev_ptr[g]) + (nr_lo - s_lo);
          const uintptr_t back = static_cast<uintptr_t>(span_start_e) * he.expert_bytes;
          if (dev_nr >= back) {
            he.d_mapped = reinterpret_cast<const uint8_t*>(dev_nr - back);
            return true;
          }
        }
      }
      return false;
    };

    for (auto& ly : im->layers) {
      auto& dc = im->dev[ly.gpu_idx];
      if (ly.resident_count < im->num_experts) {
        const uint32_t start_e = im->les_lru_enabled ? 0u : ly.resident_count;
        const bool ok_g = resolve_mapped(ly.h_gate, ly.gpu_idx, start_e);
        const bool ok_u = resolve_mapped(ly.h_up, ly.gpu_idx, start_e);
        const bool ok_d = resolve_mapped(ly.h_down, ly.gpu_idx, start_e);
        ly.zero_copy_ok = ok_g && ok_u && ok_d;
        ly.h_pinned = im->les_lru_enabled && ly.zero_copy_ok;
        if (!ly.zero_copy_ok) dc.zero_copy_ready = false;
      } else {
        ly.zero_copy_ok = true;
        ly.h_pinned = false;
      }
    }
  } else {
    for (auto& ly : im->layers) {
      ly.zero_copy_ok = (ly.resident_count == im->num_experts);
      ly.h_pinned = false;
      if (!ly.zero_copy_ok) im->dev[ly.gpu_idx].zero_copy_ready = false;
    }
  }

  meta_ = m;
  kv_type_ = opts.kv_type;
  trunk_vram_bytes_ = trunk_b;
  state_vram_bytes_ = state_b;
  expert_vram_bytes_ = exp_b;
  primary_vram_bytes_ = im->dev[0].total_vram_bytes;
  secondary_vram_bytes_ = want_split ? im->dev[1].total_vram_bytes : 0ULL;
  expert_vram_bytes_gpu0_ = im->dev[0].expert_vram_bytes;
  expert_vram_bytes_gpu1_ = want_split ? im->dev[1].expert_vram_bytes : 0ULL;
  resident_experts_gpu0_ = im->dev[0].min_resident_experts;
  resident_experts_gpu1_ = want_split ? im->dev[1].min_resident_experts : 0u;
  all_experts_resident_ = im->all_resident;
  split_mode_ = want_split;
  split_layer_ = im->split_layer;
  primary_device_ = im->dev[0].device_id;
  secondary_device_ = want_split ? im->dev[1].device_id : -1;
  p2p_enabled_ = im->p2p_enabled;
  les_lru_enabled_ = im->les_lru_enabled;

  impl_ = im.release();
  loaded_.store(true, std::memory_order_release);
  reset_state();
  return true;
}

void MiniCpmRunner::reset_state() noexcept {
  if (!impl_) return;
  const size_t kv_sz = static_cast<size_t>(impl_->max_seq) * static_cast<size_t>(qwen4_kv_bytes_per_token(impl_->kv_type));
  for (int g = 0; g < 2; ++g) {
    if (!impl_->dev[g].active) continue;
    (void)cudaSetDevice(impl_->dev[g].device_id);
    if (impl_->dev[g].prefetch_stream) (void)cudaStreamSynchronize(impl_->dev[g].prefetch_stream);
    impl_->release_active_ring_slots(impl_->dev[g]);
    for (auto& ly : impl_->layers) {
      if (ly.gpu_idx != g) continue;
      if (!ly.is_full_attn) {
        if (ly.d_conv_state) (void)cudaMemsetAsync(ly.d_conv_state, 0, 4ULL * 8192ULL * sizeof(float), impl_->dev[g].stream);
        if (ly.d_gdn_state) (void)cudaMemsetAsync(ly.d_gdn_state, 0, 32ULL * 128ULL * 128ULL * sizeof(float), impl_->dev[g].stream);
      } else {
        if (ly.d_k_cache) (void)cudaMemsetAsync(ly.d_k_cache, 0, kv_sz, impl_->dev[g].stream);
        if (ly.d_v_cache) (void)cudaMemsetAsync(ly.d_v_cache, 0, kv_sz, impl_->dev[g].stream);
      }
    }
    (void)cudaStreamSynchronize(impl_->dev[g].stream);
  }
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

  reset_state();
  impl_->les_cache.reset_stats();
  impl_->resident_layer_hits = 0ULL;

  const uint32_t eff_max_seq = std::min(params.max_seq_len, impl_->max_seq);
  if (prompt_ids.size() >= eff_max_seq) {
    res.error = "prompt_exceeds_max_seq";
    return res;
  }

  res.prompt_token_ids = prompt_ids;
  res.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());

  const uint32_t prefill_cap = impl_->all_resident
      ? kMaxBatch
      : std::min<uint32_t>(kMaxBatch, std::max<uint32_t>(1u, kMaxStageSlots / std::max<uint32_t>(1u, impl_->top_k)));
  const auto tp0 = std::chrono::steady_clock::now();
  uint32_t pos = 0u;
  auto& out_dc = impl_->dev[impl_->output_gpu];
  while (pos < res.prompt_tokens) {
    const uint32_t chunk = std::min<uint32_t>(prefill_cap, res.prompt_tokens - pos);
    const bool is_last = (pos + chunk == res.prompt_tokens);
    const int rc = impl_->run_prefill_chunk(prompt_ids.data() + pos, chunk, pos, is_last, params.attn_budget);
    if (rc != 0) {
      res.error = "prefill_cuda_error:" + std::to_string(rc);
      return res;
    }
    if (!is_last) {
      if (cudaSetDevice(out_dc.device_id) != cudaSuccess ||
          cudaStreamSynchronize(out_dc.stream) != cudaSuccess) {
        res.error = "prefill_chunk_sync_failed";
        return res;
      }
    }
    pos += chunk;
  }

  if (cudaSetDevice(out_dc.device_id) != cudaSuccess ||
      cudaMemcpyAsync(&impl_->h_io->next_tok, out_dc.d_next_tok, sizeof(int32_t),
                      cudaMemcpyDeviceToHost, out_dc.stream) != cudaSuccess ||
      cudaStreamSynchronize(out_dc.stream) != cudaSuccess) {
    res.error = "prefill_sync_failed";
    return res;
  }
  int32_t next_tok = impl_->h_io->next_tok;
  const auto tp1 = std::chrono::steady_clock::now();
  res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

  // Autoregressive greedy decode (per-GPU CUDA Graph capture when resident/static, else LES 2.0 LRU + async DMA!)
  std::string graph_err;
  bool graph_attempted = false;
  bool use_graph[2] = {false, false};
  uint64_t graph_resident_hits_per_step = 0ULL;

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
      const int ng = impl_->split_mode ? 2 : 1;
      for (int g = 0; g < ng; ++g) {
        use_graph[g] = impl_->ensure_gpu_decode_graph(g, params.attn_budget, graph_err);
      }
      if (use_graph[0] || (impl_->split_mode && use_graph[1])) {
        impl_->captured_attn_budget = params.attn_budget;
      }
      graph_resident_hits_per_step = 0ULL;
      for (const auto& ly : impl_->layers) {
        if (ly.resident_count == impl_->num_experts && use_graph[ly.gpu_idx]) {
          graph_resident_hits_per_step += impl_->top_k;
        }
      }
    }

    impl_->h_io->tok_ids[0] = next_tok;
    impl_->h_io->pos[0] = pos;
    if (cudaSetDevice(impl_->dev[0].device_id) != cudaSuccess ||
        cudaMemcpyAsync(impl_->dev[0].d_tok_ids, impl_->h_io->tok_ids, sizeof(int32_t),
                        cudaMemcpyHostToDevice, impl_->dev[0].stream) != cudaSuccess ||
        cudaMemcpyAsync(impl_->dev[0].d_pos, impl_->h_io->pos, sizeof(uint32_t),
                        cudaMemcpyHostToDevice, impl_->dev[0].stream) != cudaSuccess) {
      res.error = "decode_input_copy_failed";
      return res;
    }
    if (impl_->split_mode) {
      if (cudaSetDevice(impl_->dev[1].device_id) != cudaSuccess ||
          cudaMemcpyAsync(impl_->dev[1].d_pos, impl_->h_io->pos, sizeof(uint32_t),
                          cudaMemcpyHostToDevice, impl_->dev[1].stream) != cudaSuccess) {
        res.error = "decode_pos_copy_gpu1_failed";
        return res;
      }
    }

    // Stage 0 (dev[0])
    float* h_stage0_out = nullptr;
    if (use_graph[0]) {
      if (cudaSetDevice(impl_->dev[0].device_id) != cudaSuccess ||
          cudaGraphLaunch(impl_->dev[0].decode_graph_exec, impl_->dev[0].stream) != cudaSuccess) {
        res.error = "decode_graph_launch_gpu0_failed";
        return res;
      }
      h_stage0_out = impl_->dev[0].graph_handoff_out;
    } else {
      const int rc = impl_->run_stage_decode(0, params.attn_budget, h_stage0_out);
      if (rc != 0) {
        res.error = "decode_cuda_error_gpu0:" + std::to_string(rc);
        return res;
      }
    }

    // Stage 1 (dev[1], Split Mode only)
    if (impl_->split_mode) {
      const int hrc = impl_->transfer_hidden_dev0_to_dev1(h_stage0_out, impl_->dev[1].d_h_a, 1u);
      if (hrc != 0) {
        res.error = "split_handoff_failed:" + std::to_string(hrc);
        return res;
      }
      if (use_graph[1]) {
        if (cudaSetDevice(impl_->dev[1].device_id) != cudaSuccess ||
            cudaGraphLaunch(impl_->dev[1].decode_graph_exec, impl_->dev[1].stream) != cudaSuccess) {
          res.error = "decode_graph_launch_gpu1_failed";
          return res;
        }
      } else {
        float* h_stage1_out = nullptr;
        const int rc = impl_->run_stage_decode(1, params.attn_budget, h_stage1_out);
        if (rc != 0) {
          res.error = "decode_cuda_error_gpu1:" + std::to_string(rc);
          return res;
        }
      }
    }

    impl_->resident_layer_hits += graph_resident_hits_per_step;

    if (cudaSetDevice(out_dc.device_id) != cudaSuccess ||
        cudaMemcpyAsync(&impl_->h_io->next_tok, out_dc.d_next_tok, sizeof(int32_t),
                        cudaMemcpyDeviceToHost, out_dc.stream) != cudaSuccess ||
        cudaStreamSynchronize(out_dc.stream) != cudaSuccess) {
      res.error = "decode_sync_failed";
      return res;
    }
    next_tok = impl_->h_io->next_tok;
    ++pos;
  }

  // Ensure any outstanding ring prefetcher slots are cleanly released
  for (int g = 0; g < 2; ++g) {
    if (impl_->dev[g].active) {
      impl_->release_active_ring_slots(impl_->dev[g]);
    }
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

  const auto& st = impl_->les_cache.stats();
  res.expert_cache_hits = st.hits + impl_->resident_layer_hits;
  res.expert_cache_misses = st.misses;
  res.expert_cache_evictions = st.evictions;
  res.pcie_transfer_bytes = st.pcie_transfer_bytes;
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
  reset_state();

  const uint32_t prefill_cap = impl_->all_resident
      ? kMaxBatch
      : std::min<uint32_t>(kMaxBatch, std::max<uint32_t>(1u, kMaxStageSlots / std::max<uint32_t>(1u, impl_->top_k)));
  uint32_t pos = 0u;
  const uint32_t total = static_cast<uint32_t>(prompt_ids.size());
  auto& out_dc = impl_->dev[impl_->output_gpu];
  while (pos < total) {
    const uint32_t chunk = std::min<uint32_t>(prefill_cap, total - pos);
    const bool is_last = (pos + chunk == total);
    const int rc = impl_->run_prefill_chunk(prompt_ids.data() + pos, chunk, pos, is_last, 0u);
    if (rc != 0) {
      error = "eval_logits_cuda_error:" + std::to_string(rc);
      return false;
    }
    if (!is_last) {
      if (cudaSetDevice(out_dc.device_id) != cudaSuccess ||
          cudaStreamSynchronize(out_dc.stream) != cudaSuccess) {
        error = "eval_logits_chunk_sync_failed";
        return false;
      }
    }
    pos += chunk;
  }

  out_logits.resize(impl_->valid_vocab);
  if (cudaSetDevice(out_dc.device_id) != cudaSuccess ||
      cudaMemcpyAsync(out_logits.data(), out_dc.d_logits, impl_->valid_vocab * sizeof(float),
                      cudaMemcpyDeviceToHost, out_dc.stream) != cudaSuccess ||
      cudaStreamSynchronize(out_dc.stream) != cudaSuccess) {
    error = "eval_logits_copy_failed";
    return false;
  }
  for (int g = 0; g < 2; ++g) {
    if (impl_->dev[g].active) impl_->release_active_ring_slots(impl_->dev[g]);
  }
  return true;
}

#endif // FELSIC_KERNELS_CUDA

} // namespace felsic::omni
