// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/dflash2_runner.hpp"
#include "felsic/omni/agnes31_loader.hpp"

#include "felsic_kernels/omni_dflash2.hpp"
#include "felsic_kernels/omni_ops.hpp"
#include "felsic_kernels/omni_qwen4_ops.hpp"
#include "felsic_kernels/quant_mmvq.hpp"
#include "felsic_kernels/quant_pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace felsic::omni {
namespace {

using felsic::kernels::BlockIQ4NL;
using felsic::kernels::BlockQ6K;
using felsic::kernels::BlockQ8_1;

inline float bf16_to_f32(uint16_t b) noexcept {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

struct Cursor {
  const uint8_t* ptr = nullptr;
  const uint8_t* end = nullptr;
  bool read(void* dst, size_t n) noexcept {
    if (static_cast<size_t>(end - ptr) < n) return false;
    std::memcpy(dst, ptr, n);
    ptr += n;
    return true;
  }
  template <typename T>
  bool read_val(T& out) noexcept { return read(&out, sizeof(T)); }
  bool read_str(std::string& out) {
    uint64_t len = 0;
    if (!read_val(len) || static_cast<size_t>(end - ptr) < len) return false;
    out.assign(reinterpret_cast<const char*>(ptr), static_cast<size_t>(len));
    ptr += len;
    return true;
  }
  bool skip_val(uint32_t type) {
    switch (type) {
      case 0: case 1: case 7: return ptr + 1 <= end && (ptr += 1, true);
      case 2: case 3: return ptr + 2 <= end && (ptr += 2, true);
      case 4: case 5: case 6: return ptr + 4 <= end && (ptr += 4, true);
      case 10: case 11: case 12: return ptr + 8 <= end && (ptr += 8, true);
      case 8: { std::string tmp; return read_str(tmp); }
      case 9: {
        uint32_t et = 0;
        uint64_t n = 0;
        if (!read_val(et) || !read_val(n)) return false;
        for (uint64_t i = 0; i < n; ++i) if (!skip_val(et)) return false;
        return true;
      }
      default: return false;
    }
  }
};

struct DfTensor {
  const uint8_t* host_ptr = nullptr;
  uint64_t n_bytes = 0;
  uint32_t ggml_type = 0;
  std::vector<uint64_t> dims;
};

struct DfBlock {
  const float* attn_norm = nullptr;
  const uint8_t* attn_conv_proj = nullptr;
  const float* attn_conv_base = nullptr;
  const uint8_t* attn_q = nullptr;
  const uint8_t* attn_k = nullptr;
  const uint8_t* attn_v = nullptr;
  const uint8_t* attn_o = nullptr;
  const float* attn_q_norm = nullptr;
  const float* attn_k_norm = nullptr;
  const float* ffn_norm = nullptr;
  const uint8_t* ffn_conv_proj = nullptr;
  const float* ffn_conv_base = nullptr;
  const uint8_t* ffn_gate = nullptr;
  const uint8_t* ffn_up = nullptr;
  const uint8_t* ffn_down = nullptr;
  uint16_t* k_ring_f16 = nullptr; // [ring_size, 2, 128]
  uint16_t* v_ring_f16 = nullptr; // [ring_size, 2, 128]
};

static uint64_t df_tensor_bytes(uint32_t t, const std::vector<uint64_t>& dims) noexcept {
  uint64_t n = 1;
  for (uint64_t d : dims) n *= d;
  if (t == 0) return n * 4u;
  if (t == 1 || t == 30) return n * 2u;
  if (t == 20) return (n / 32u) * 18u; // IQ4_NL
  return gguf_tensor_bytes(t, dims);
}

static bool parse_dflash2_gguf(const MappedFile& mf,
                               DFlash2Config& cfg,
                               std::unordered_map<std::string, DfTensor>& tensors,
                               std::string& error) {
  Cursor c{mf.data(), mf.data() + mf.size()};
  char magic[4] = {};
  uint32_t version = 0;
  uint64_t n_tensors = 0, n_kv = 0;
  if (!c.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
      !c.read_val(version) || (version != 2 && version != 3) ||
      !c.read_val(n_tensors) || !c.read_val(n_kv)) {
    error = "dflash2: invalid GGUF header";
    return false;
  }

  uint64_t alignment = 32;
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string key;
    uint32_t vtype = 0;
    if (!c.read_str(key) || !c.read_val(vtype)) {
      error = "dflash2: corrupt GGUF metadata entry";
      return false;
    }
    if (key == "general.alignment" && vtype == 4) {
      uint32_t a = 32; c.read_val(a); if (a > 0) alignment = a;
    } else if (key == "dflash.block_count" && vtype == 4) {
      c.read_val(cfg.block_count);
    } else if (key == "dflash.embedding_length" && vtype == 4) {
      c.read_val(cfg.hidden_size);
    } else if (key == "dflash.feed_forward_length" && vtype == 4) {
      c.read_val(cfg.ffn_size);
    } else if (key == "dflash.attention.head_count" && vtype == 4) {
      c.read_val(cfg.head_count);
    } else if (key == "dflash.attention.head_count_kv" && vtype == 4) {
      c.read_val(cfg.head_count_kv);
    } else if (key == "dflash.attention.key_length" && vtype == 4) {
      c.read_val(cfg.head_dim);
    } else if (key == "dflash.block_size" && vtype == 4) {
      c.read_val(cfg.block_size);
    } else if (key == "dflash.conv_kernel_size" && vtype == 4) {
      c.read_val(cfg.conv_kernel_size);
    } else if (key == "dflash.conv_group_size" && vtype == 4) {
      c.read_val(cfg.conv_group_size);
    } else if (key == "dflash.selector_rank" && vtype == 4) {
      c.read_val(cfg.selector_rank);
    } else if (key == "dflash.selector_top_k" && vtype == 4) {
      c.read_val(cfg.selector_top_k);
    } else if (key == "dflash.attention.sliding_window" && vtype == 4) {
      c.read_val(cfg.sliding_window);
    } else if (key == "dflash.rope.freq_base" && vtype == 6) {
      c.read_val(cfg.rope_freq_base);
    } else if (key == "dflash.attention.layer_norm_rms_epsilon" && vtype == 6) {
      c.read_val(cfg.rms_eps);
    } else if (key == "tokenizer.ggml.mask_token_id" && (vtype == 4 || vtype == 5)) {
      c.read_val(cfg.mask_token_id);
    } else if (key == "dflash.target_layers" && vtype == 9) {
      uint32_t et = 0; uint64_t n = 0;
      if (!c.read_val(et) || !c.read_val(n)) { error = "dflash2: bad target_layers"; return false; }
      cfg.target_layers.clear();
      for (uint64_t j = 0; j < n; ++j) {
        if (et == 4) { uint32_t v = 0; c.read_val(v); cfg.target_layers.push_back(v); }
        else if (et == 5) { int32_t v = 0; c.read_val(v); cfg.target_layers.push_back(static_cast<uint32_t>(v)); }
        else { if (!c.skip_val(et)) return false; }
      }
    } else {
      if (!c.skip_val(vtype)) {
        error = "dflash2: failed skipping KV " + key;
        return false;
      }
    }
  }

  struct RawInfo { std::string name; std::vector<uint64_t> dims; uint32_t type; uint64_t off; };
  std::vector<RawInfo> infos;
  infos.reserve(static_cast<size_t>(n_tensors));
  for (uint64_t i = 0; i < n_tensors; ++i) {
    RawInfo info;
    uint32_t nd = 0;
    if (!c.read_str(info.name) || !c.read_val(nd) || nd > 8) {
      error = "dflash2: corrupt tensor info";
      return false;
    }
    info.dims.resize(nd);
    for (uint32_t d = 0; d < nd; ++d) if (!c.read_val(info.dims[d])) return false;
    if (!c.read_val(info.type) || !c.read_val(info.off)) return false;
    infos.push_back(std::move(info));
  }

  const uint64_t header_off = static_cast<uint64_t>(c.ptr - mf.data());
  const uint64_t data_base = ((header_off + alignment - 1u) / alignment) * alignment;
  for (const auto& info : infos) {
    const uint64_t nb = df_tensor_bytes(info.type, info.dims);
    if (nb == 0 || data_base + info.off + nb > mf.size()) {
      error = "dflash2: tensor out of bounds: " + info.name;
      return false;
    }
    tensors[info.name] = DfTensor{mf.data() + data_base + info.off, nb, info.type, info.dims};
  }
  return true;
}

} // namespace

struct DFlash2Runner::Impl {
  int device_index = 0;
  MappedFile mf;
  std::vector<uint8_t*> allocs;

  const uint8_t* d_fc_w = nullptr;
  const float* d_enc_norm = nullptr;
  const float* d_out_norm = nullptr;
  const uint16_t* d_sel_hidden_bf16 = nullptr;
  const uint16_t* h_sel_pred_bf16 = nullptr; // host mmap
  const uint16_t* h_sel_succ_bf16 = nullptr; // host mmap
  std::vector<DfBlock> blocks;

  // Scratch buffers (sized for max m = block_size = 8)
  BlockQ8_1* d_q8_ctx = nullptr;   // [10240 / 32] = 320
  float* d_ctx_h = nullptr;        // [2048]
  float* d_ctx_k = nullptr;        // [256]
  float* d_ctx_v = nullptr;        // [256]
  float* d_h = nullptr;            // [8, 2048]
  float* d_x = nullptr;            // [8, 2048]
  float* d_xc = nullptr;           // [8, 2048]
  float* d_dyn = nullptr;          // [8, 512]
  float* d_q = nullptr;            // [8, 2048]
  float* d_k = nullptr;            // [8, 256]
  float* d_v = nullptr;            // [8, 256]
  float* d_attn = nullptr;         // [8, 2048]
  float* d_o = nullptr;            // [8, 2048]
  float* d_gate = nullptr;         // [8, 6144]
  float* d_up = nullptr;           // [8, 6144]
  float* d_down = nullptr;         // [8, 2048]
  BlockQ8_1* d_q8_h = nullptr;     // [8, 2048 / 32]
  BlockQ8_1* d_q8_ffn = nullptr;   // [8, 6144 / 32]
  float* d_logits = nullptr;       // [7, max_shortlist]
  uint32_t logits_cap_vocab = 0;
  int32_t* d_top_ids = nullptr;    // [7, 16]
  float* d_top_scores = nullptr;   // [7, 16]
  float* d_sel_hp = nullptr;       // [7, 256]
  uint32_t* d_start_pos = nullptr; // [1] device-side start_pos for CUDA-Graphed draft()
  uint32_t h_start_pos = 0;        // persistent host staging for async start_pos copy
  cudaGraphExec_t draft_graph_exec = nullptr;
  uint32_t draft_graph_m = 0;
  uint32_t draft_graph_vs = 0;
  const uint8_t* draft_graph_out_w = nullptr;

  // Tiny host staging buffers for candidate selector
  std::vector<int32_t> h_top_ids;
  std::vector<float> h_top_scores;
  std::vector<float> h_sel_hp;
  std::vector<float> h_pred_row;

  uint8_t* gpu_alloc(size_t bytes, uint64_t& counter) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess || !p) return nullptr;
    allocs.push_back(static_cast<uint8_t*>(p));
    counter += bytes;
    return static_cast<uint8_t*>(p);
  }

  const uint8_t* upload(const std::unordered_map<std::string, DfTensor>& ts,
                        const std::string& name,
                        uint32_t expected_type,
                        uint64_t& counter,
                        std::string& error) {
    auto it = ts.find(name);
    if (it == ts.end()) {
      error = "dflash2: missing tensor " + name;
      return nullptr;
    }
    if (it->second.ggml_type != expected_type) {
      error = "dflash2: unexpected type for " + name;
      return nullptr;
    }
    uint8_t* dst = gpu_alloc(static_cast<size_t>(it->second.n_bytes), counter);
    if (!dst) {
      error = "dflash2: cudaMalloc failed for " + name;
      return nullptr;
    }
    if (cudaMemcpy(dst, it->second.host_ptr, static_cast<size_t>(it->second.n_bytes),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      error = "dflash2: cudaMemcpy failed for " + name;
      return nullptr;
    }
    return dst;
  }
};

DFlash2Runner::~DFlash2Runner() { unload(); }

void DFlash2Runner::unload() noexcept {
  if (!impl_) return;
  cudaSetDevice(impl_->device_index);
  if (impl_->draft_graph_exec) {
    cudaGraphExecDestroy(impl_->draft_graph_exec);
    impl_->draft_graph_exec = nullptr;
  }
  for (uint8_t* p : impl_->allocs) {
    if (p) cudaFree(p);
  }
  impl_->allocs.clear();
  impl_->mf.close();
  delete impl_;
  impl_ = nullptr;
  loaded_ = false;
  vram_bytes_ = 0;
}

bool DFlash2Runner::load(const std::string& gguf_path,
                         int device_index,
                         std::string& error) {
  unload();
  if (cudaSetDevice(device_index) != cudaSuccess) {
    error = "dflash2: cudaSetDevice failed";
    return false;
  }
  auto* im = new Impl();
  im->device_index = device_index;
  if (!im->mf.open(gguf_path, error)) {
    delete im;
    return false;
  }
  DFlash2Config cfg;
  std::unordered_map<std::string, DfTensor> ts;
  if (!parse_dflash2_gguf(im->mf, cfg, ts, error)) {
    delete im;
    return false;
  }
  if (cfg.block_count == 0 || cfg.selector_rank == 0 || cfg.hidden_size != 2048 ||
      cfg.head_count != 16 || cfg.head_count_kv != 2 || cfg.head_dim != 128 ||
      cfg.block_size != 8 || cfg.conv_kernel_size != 2 || cfg.conv_group_size != 16 ||
      cfg.selector_top_k != 16 || cfg.target_layers.size() != 5) {
    error = "dflash2: unsupported model geometry";
    delete im;
    return false;
  }
  cfg.ring_size = 2048u;

  uint64_t bytes = 0;
  im->d_fc_w = im->upload(ts, "fc.weight", 20u, bytes, error);
  im->d_enc_norm = reinterpret_cast<const float*>(im->upload(ts, "enc.output_norm.weight", 0u, bytes, error));
  im->d_out_norm = reinterpret_cast<const float*>(im->upload(ts, "output_norm.weight", 0u, bytes, error));
  im->d_sel_hidden_bf16 = reinterpret_cast<const uint16_t*>(im->upload(ts, "selector_hidden.weight", 30u, bytes, error));
  if (!im->d_fc_w || !im->d_enc_norm || !im->d_out_norm || !im->d_sel_hidden_bf16) {
    impl_ = im; unload(); return false;
  }

  auto it_p = ts.find("selector_predecessor.weight");
  auto it_s = ts.find("selector_successor.weight");
  if (it_p == ts.end() || it_s == ts.end() || it_p->second.ggml_type != 30u || it_s->second.ggml_type != 30u) {
    error = "dflash2: missing BF16 selector codebooks";
    impl_ = im; unload(); return false;
  }
  cfg.vocab_size = static_cast<uint32_t>(it_p->second.dims.size() > 1 ? it_p->second.dims[1] : 0u);
  const uint64_t expected_cb_bytes = static_cast<uint64_t>(cfg.vocab_size) * cfg.selector_rank * sizeof(uint16_t);
  if (cfg.vocab_size == 0u || it_p->second.n_bytes < expected_cb_bytes || it_s->second.n_bytes < expected_cb_bytes) {
    error = "dflash2: invalid BF16 selector codebook dimensions";
    impl_ = im; unload(); return false;
  }
  im->h_sel_pred_bf16 = reinterpret_cast<const uint16_t*>(it_p->second.host_ptr);
  im->h_sel_succ_bf16 = reinterpret_cast<const uint16_t*>(it_s->second.host_ptr);

  im->blocks.resize(cfg.block_count);
  const size_t ring_elems = static_cast<size_t>(cfg.ring_size) * cfg.head_count_kv * cfg.head_dim;
  for (uint32_t l = 0; l < cfg.block_count; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    auto& b = im->blocks[l];
    b.attn_norm = reinterpret_cast<const float*>(im->upload(ts, p + "attn_norm.weight", 0u, bytes, error));
    b.attn_conv_proj = im->upload(ts, p + "attn_conv_proj.weight", 20u, bytes, error);
    b.attn_conv_base = reinterpret_cast<const float*>(im->upload(ts, p + "attn_conv_base", 0u, bytes, error));
    b.attn_q = im->upload(ts, p + "attn_q.weight", 20u, bytes, error);
    b.attn_k = im->upload(ts, p + "attn_k.weight", 20u, bytes, error);
    b.attn_v = im->upload(ts, p + "attn_v.weight", 20u, bytes, error);
    b.attn_o = im->upload(ts, p + "attn_output.weight", 20u, bytes, error);
    b.attn_q_norm = reinterpret_cast<const float*>(im->upload(ts, p + "attn_q_norm.weight", 0u, bytes, error));
    b.attn_k_norm = reinterpret_cast<const float*>(im->upload(ts, p + "attn_k_norm.weight", 0u, bytes, error));
    b.ffn_norm = reinterpret_cast<const float*>(im->upload(ts, p + "ffn_norm.weight", 0u, bytes, error));
    b.ffn_conv_proj = im->upload(ts, p + "ffn_conv_proj.weight", 20u, bytes, error);
    b.ffn_conv_base = reinterpret_cast<const float*>(im->upload(ts, p + "ffn_conv_base", 0u, bytes, error));
    b.ffn_gate = im->upload(ts, p + "ffn_gate.weight", 20u, bytes, error);
    b.ffn_up = im->upload(ts, p + "ffn_up.weight", 20u, bytes, error);
    b.ffn_down = im->upload(ts, p + "ffn_down.weight", 20u, bytes, error);
    b.k_ring_f16 = reinterpret_cast<uint16_t*>(im->gpu_alloc(ring_elems * sizeof(uint16_t), bytes));
    b.v_ring_f16 = reinterpret_cast<uint16_t*>(im->gpu_alloc(ring_elems * sizeof(uint16_t), bytes));
    if (!b.attn_norm || !b.attn_conv_proj || !b.attn_conv_base ||
        !b.attn_q || !b.attn_k || !b.attn_v || !b.attn_o ||
        !b.attn_q_norm || !b.attn_k_norm ||
        !b.ffn_norm || !b.ffn_conv_proj || !b.ffn_conv_base ||
        !b.ffn_gate || !b.ffn_up || !b.ffn_down ||
        !b.k_ring_f16 || !b.v_ring_f16) {
      impl_ = im; unload(); return false;
    }
    cudaMemset(b.k_ring_f16, 0, ring_elems * sizeof(uint16_t));
    cudaMemset(b.v_ring_f16, 0, ring_elems * sizeof(uint16_t));
  }

  const uint32_t B = cfg.block_size;
  const uint32_t H = cfg.hidden_size;
  const uint32_t I = cfg.ffn_size;
  im->d_q8_ctx = reinterpret_cast<BlockQ8_1*>(im->gpu_alloc((5u * H / 32u) * sizeof(BlockQ8_1), bytes));
  im->d_ctx_h = reinterpret_cast<float*>(im->gpu_alloc(H * sizeof(float), bytes));
  im->d_ctx_k = reinterpret_cast<float*>(im->gpu_alloc(256u * sizeof(float), bytes));
  im->d_ctx_v = reinterpret_cast<float*>(im->gpu_alloc(256u * sizeof(float), bytes));
  im->d_h = reinterpret_cast<float*>(im->gpu_alloc(B * H * sizeof(float), bytes));
  im->d_x = reinterpret_cast<float*>(im->gpu_alloc(B * H * sizeof(float), bytes));
  im->d_xc = reinterpret_cast<float*>(im->gpu_alloc(B * H * sizeof(float), bytes));
  im->d_dyn = reinterpret_cast<float*>(im->gpu_alloc(B * 512u * sizeof(float), bytes));
  im->d_q = reinterpret_cast<float*>(im->gpu_alloc(B * H * sizeof(float), bytes));
  im->d_k = reinterpret_cast<float*>(im->gpu_alloc(B * 256u * sizeof(float), bytes));
  im->d_v = reinterpret_cast<float*>(im->gpu_alloc(B * 256u * sizeof(float), bytes));
  im->d_attn = reinterpret_cast<float*>(im->gpu_alloc(B * H * sizeof(float), bytes));
  im->d_o = reinterpret_cast<float*>(im->gpu_alloc(B * H * sizeof(float), bytes));
  im->d_gate = reinterpret_cast<float*>(im->gpu_alloc(B * I * sizeof(float), bytes));
  im->d_up = reinterpret_cast<float*>(im->gpu_alloc(B * I * sizeof(float), bytes));
  im->d_down = reinterpret_cast<float*>(im->gpu_alloc(B * H * sizeof(float), bytes));
  im->d_q8_h = reinterpret_cast<BlockQ8_1*>(im->gpu_alloc(B * (H / 32u) * sizeof(BlockQ8_1), bytes));
  im->d_q8_ffn = reinterpret_cast<BlockQ8_1*>(im->gpu_alloc(B * (I / 32u) * sizeof(BlockQ8_1), bytes));
  im->logits_cap_vocab = 65536u;
  im->d_logits = reinterpret_cast<float*>(im->gpu_alloc((B - 1u) * im->logits_cap_vocab * sizeof(float), bytes));
  im->d_top_ids = reinterpret_cast<int32_t*>(im->gpu_alloc((B - 1u) * 16u * sizeof(int32_t), bytes));
  im->d_top_scores = reinterpret_cast<float*>(im->gpu_alloc((B - 1u) * 16u * sizeof(float), bytes));
  im->d_sel_hp = reinterpret_cast<float*>(im->gpu_alloc((B - 1u) * cfg.selector_rank * sizeof(float), bytes));
  im->d_start_pos = reinterpret_cast<uint32_t*>(im->gpu_alloc(sizeof(uint32_t), bytes));

  im->h_top_ids.resize((B - 1u) * 16u);
  im->h_top_scores.resize((B - 1u) * 16u);
  im->h_sel_hp.resize((B - 1u) * cfg.selector_rank);
  im->h_pred_row.resize(cfg.selector_rank);

  if (!im->d_q8_ctx || !im->d_logits || !im->d_sel_hp || !im->d_start_pos) {
    error = "dflash2: scratch cudaMalloc failed";
    impl_ = im; unload(); return false;
  }

  impl_ = im;
  cfg_ = cfg;
  vram_bytes_ = bytes;
  loaded_ = true;
  return true;
}

void DFlash2Runner::reset_state(void* stream) noexcept {
  if (!loaded_ || !impl_) return;
  cudaSetDevice(impl_->device_index);
  const size_t ring_bytes = static_cast<size_t>(cfg_.ring_size) * cfg_.head_count_kv * cfg_.head_dim * sizeof(uint16_t);
  auto st = static_cast<cudaStream_t>(stream);
  for (auto& b : impl_->blocks) {
    cudaMemsetAsync(b.k_ring_f16, 0, ring_bytes, st);
    cudaMemsetAsync(b.v_ring_f16, 0, ring_bytes, st);
  }
}

bool DFlash2Runner::push_context_taps(const float* d_taps_concat,
                                      uint32_t pos,
                                      void* stream) noexcept {
  if (!loaded_ || !impl_ || !d_taps_concat) return false;
  cudaSetDevice(impl_->device_index);
  auto& im = *impl_;
  const uint32_t H = cfg_.hidden_size;
  if (felsic::kernels::launch_quantize_f32_to_q8_1(d_taps_concat, im.d_q8_ctx, 1u, 5u * H, stream) != 0) return false;
  if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
          reinterpret_cast<const BlockIQ4NL*>(im.d_fc_w), im.d_q8_ctx, im.d_ctx_h, H, 5u * H, 1u, stream) != 0) return false;
  if (felsic::kernels::launch_fused_rmsnorm_q8_1_f32(
          im.d_ctx_h, nullptr, im.d_enc_norm, nullptr, im.d_ctx_h, im.d_q8_h, 1u, H, cfg_.rms_eps, stream) != 0) return false;

  for (uint32_t l = 0; l < cfg_.block_count; ++l) {
    auto& b = im.blocks[l];
    if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
            reinterpret_cast<const BlockIQ4NL*>(b.attn_k), im.d_q8_h, im.d_ctx_k, 256u, H, 1u, stream) != 0) return false;
    if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
            reinterpret_cast<const BlockIQ4NL*>(b.attn_v), im.d_q8_h, im.d_ctx_v, 256u, H, 1u, stream) != 0) return false;
    // Reuse d_q[0..2047] as dummy Q slot for shared QK norm+RoPE+ring write kernel.
    if (felsic::kernels::launch_dflash2_qk_norm_rope_f32(
            im.d_q, im.d_ctx_k, im.d_ctx_v, b.attn_q_norm, b.attn_k_norm,
            b.k_ring_f16, b.v_ring_f16, pos, 1u, cfg_.ring_size,
            cfg_.rope_freq_base, cfg_.rms_eps, true, stream) != 0) return false;
  }
  return true;
}

bool DFlash2Runner::push_context_taps_batch(const float* d_taps_concat,
                                            uint32_t m_tokens,
                                            uint32_t start_pos,
                                            void* stream) noexcept {
  if (!loaded_ || !impl_ || !d_taps_concat || m_tokens == 0u) return false;
  cudaSetDevice(impl_->device_index);
  auto& im = *impl_;
  const uint32_t H = cfg_.hidden_size;
  const uint32_t B = cfg_.block_size; // 8
  for (uint32_t off = 0u; off < m_tokens; off += B) {
    const uint32_t c = std::min(B, m_tokens - off);
    const float* chunk_taps = d_taps_concat + static_cast<size_t>(off) * 5u * H;
    // Note: d_q8_ctx holds 1 row (320 blocks), so quantize/fc into d_h in chunks or loop fc/norm in batches.
    // Reuse d_q[0..B*H-1] as dummy Q slot and d_x[0..B*H-1] for batched ctx_h.
    for (uint32_t t = 0u; t < c; ++t) {
      if (felsic::kernels::launch_quantize_f32_to_q8_1(chunk_taps + static_cast<size_t>(t) * 5u * H,
                                                       im.d_q8_ctx, 1u, 5u * H, stream) != 0) return false;
      if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
              reinterpret_cast<const BlockIQ4NL*>(im.d_fc_w), im.d_q8_ctx,
              im.d_x + static_cast<size_t>(t) * H, H, 5u * H, 1u, stream) != 0) return false;
    }
    if (felsic::kernels::launch_fused_rmsnorm_q8_1_f32(
            im.d_x, nullptr, im.d_enc_norm, nullptr, im.d_x, im.d_q8_h, c, H, cfg_.rms_eps, stream) != 0) return false;
    for (uint32_t l = 0u; l < cfg_.block_count; ++l) {
      auto& b = im.blocks[l];
      if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
              reinterpret_cast<const BlockIQ4NL*>(b.attn_k), im.d_q8_h, im.d_k, 256u, H, c, stream) != 0) return false;
      if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
              reinterpret_cast<const BlockIQ4NL*>(b.attn_v), im.d_q8_h, im.d_v, 256u, H, c, stream) != 0) return false;
      if (felsic::kernels::launch_dflash2_qk_norm_rope_f32(
              im.d_q, im.d_k, im.d_v, b.attn_q_norm, b.attn_k_norm,
              b.k_ring_f16, b.v_ring_f16, start_pos + off, c, cfg_.ring_size,
              cfg_.rope_freq_base, cfg_.rms_eps, true, stream) != 0) return false;
    }
  }
  return true;
}

bool DFlash2Runner::draft(const float* d_block_embd,
                          const uint8_t* d_output_w,
                          uint32_t output_w_type,
                          uint32_t vocab_shortlist,
                          uint32_t start_pos,
                          int32_t anchor_tok,
                          uint32_t n_drafts,
                          int32_t* out_drafts,
                          void* stream) noexcept {
  if (!loaded_ || !impl_ || !d_block_embd || !d_output_w || !out_drafts ||
      output_w_type != 14u || n_drafts == 0u || n_drafts >= cfg_.block_size) {
    return false;
  }
  cudaSetDevice(impl_->device_index);
  auto& im = *impl_;
  auto st = static_cast<cudaStream_t>(stream);
  const uint32_t m = n_drafts + 1u;
  const uint32_t H = cfg_.hidden_size;
  const uint32_t I = cfg_.ffn_size;
  const uint32_t vs = std::min(vocab_shortlist, std::min(im.logits_cap_vocab, cfg_.vocab_size));
  if (vs < 16u) return false;

  im.h_start_pos = start_pos;
  if (cudaMemcpyAsync(im.d_h, d_block_embd, static_cast<size_t>(m) * H * sizeof(float),
                      cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
      cudaMemcpyAsync(im.d_start_pos, &im.h_start_pos, sizeof(uint32_t),
                      cudaMemcpyHostToDevice, st) != cudaSuccess) {
    return false;
  }

  auto launch_draft_body = [&]() -> bool {
    for (uint32_t l = 0; l < cfg_.block_count; ++l) {
      auto& b = im.blocks[l];
      if (felsic::kernels::launch_fused_rmsnorm_q8_1_f32(
              im.d_h, nullptr, b.attn_norm, nullptr, im.d_x, im.d_q8_h, m, H, cfg_.rms_eps, stream) != 0) return false;
      if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
              reinterpret_cast<const BlockIQ4NL*>(b.attn_conv_proj), im.d_q8_h, im.d_dyn, 512u, H, m, stream) != 0) return false;
      if (felsic::kernels::launch_dflash2_conv2_f32(
              im.d_x, nullptr, b.attn_conv_base, im.d_dyn, im.d_xc, m, H, 0u, stream) != 0) return false;
      if (felsic::kernels::launch_quantize_f32_to_q8_1(im.d_xc, im.d_q8_h, m, H, stream) != 0) return false;
      if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
              reinterpret_cast<const BlockIQ4NL*>(b.attn_q), im.d_q8_h, im.d_q, H, H, m, stream) != 0) return false;
      if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
              reinterpret_cast<const BlockIQ4NL*>(b.attn_k), im.d_q8_h, im.d_k, 256u, H, m, stream) != 0) return false;
      if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
              reinterpret_cast<const BlockIQ4NL*>(b.attn_v), im.d_q8_h, im.d_v, 256u, H, m, stream) != 0) return false;
      if (felsic::kernels::launch_dflash2_qk_norm_rope_dpos_f32(
              im.d_q, im.d_k, im.d_v, b.attn_q_norm, b.attn_k_norm,
              nullptr, nullptr, im.d_start_pos, m, cfg_.ring_size,
              cfg_.rope_freq_base, cfg_.rms_eps, false, stream) != 0) return false;
      if (felsic::kernels::launch_dflash2_attn_dpos_f32(
              im.d_q, im.d_k, im.d_v, b.k_ring_f16, b.v_ring_f16, im.d_attn,
              im.d_start_pos, m, cfg_.ring_size, cfg_.sliding_window, stream) != 0) return false;
      if (felsic::kernels::launch_quantize_f32_to_q8_1(im.d_attn, im.d_q8_h, m, H, stream) != 0) return false;
      if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
              reinterpret_cast<const BlockIQ4NL*>(b.attn_o), im.d_q8_h, im.d_o, H, H, m, stream) != 0) return false;
      if (felsic::kernels::launch_dflash2_conv2_f32(
              im.d_o, nullptr, b.attn_conv_base, im.d_dyn, im.d_xc, m, H, 1u, stream) != 0) return false;
      if (felsic::kernels::launch_vec_add_scaled_f32(im.d_h, im.d_xc, 1.0f, nullptr, m * H, stream) != 0) return false;

      if (felsic::kernels::launch_fused_rmsnorm_q8_1_f32(
              im.d_h, nullptr, b.ffn_norm, nullptr, im.d_x, im.d_q8_h, m, H, cfg_.rms_eps, stream) != 0) return false;
      if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
              reinterpret_cast<const BlockIQ4NL*>(b.ffn_conv_proj), im.d_q8_h, im.d_dyn, 512u, H, m, stream) != 0) return false;
      if (felsic::kernels::launch_dflash2_conv2_f32(
              im.d_x, nullptr, b.ffn_conv_base, im.d_dyn, im.d_xc, m, H, 0u, stream) != 0) return false;
      if (felsic::kernels::launch_quantize_f32_to_q8_1(im.d_xc, im.d_q8_h, m, H, stream) != 0) return false;
      if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
              reinterpret_cast<const BlockIQ4NL*>(b.ffn_gate), im.d_q8_h, im.d_gate, I, H, m, stream) != 0) return false;
      if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
              reinterpret_cast<const BlockIQ4NL*>(b.ffn_up), im.d_q8_h, im.d_up, I, H, m, stream) != 0) return false;
      if (felsic::kernels::launch_fused_swiglu_q8_1_f32(
              im.d_gate, im.d_up, im.d_q8_ffn, m, I, 0.0f, stream) != 0) return false;
      if (felsic::kernels::launch_mmvq_iq4_nl_q8_1(
              reinterpret_cast<const BlockIQ4NL*>(b.ffn_down), im.d_q8_ffn, im.d_down, H, I, m, stream) != 0) return false;
      if (felsic::kernels::launch_dflash2_conv2_f32(
              im.d_down, nullptr, b.ffn_conv_base, im.d_dyn, im.d_xc, m, H, 1u, stream) != 0) return false;
      if (felsic::kernels::launch_vec_add_scaled_f32(im.d_h, im.d_xc, 1.0f, nullptr, m * H, stream) != 0) return false;
    }

    const float* d_h_draft = im.d_h + H;
    if (felsic::kernels::launch_fused_rmsnorm_q8_1_f32(
            d_h_draft, nullptr, im.d_out_norm, nullptr, im.d_x, im.d_q8_h, n_drafts, H, cfg_.rms_eps, stream) != 0) return false;
    if (felsic::kernels::launch_mmvq_q6_k_q8_1(
            reinterpret_cast<const BlockQ6K*>(d_output_w), im.d_q8_h, im.d_logits, vs, H, n_drafts, stream) != 0) return false;
    if (felsic::kernels::launch_dflash2_topk16_f32(
            im.d_logits, n_drafts, vs, im.d_top_ids, im.d_top_scores, stream) != 0) return false;
    if (felsic::kernels::launch_mmvf_bf16_f32(
            im.d_sel_hidden_bf16, im.d_x, im.d_sel_hp, cfg_.selector_rank, H, n_drafts, stream) != 0) return false;
    return true;
  };

  if (st != nullptr) {
    if (im.draft_graph_m != m || im.draft_graph_vs != vs || im.draft_graph_out_w != d_output_w) {
      if (im.draft_graph_exec) {
        cudaGraphExecDestroy(im.draft_graph_exec);
        im.draft_graph_exec = nullptr;
      }
      im.draft_graph_m = 0;
      cudaGraph_t dg = nullptr;
      cudaError_t ce = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
      bool body_ok = false;
      if (ce == cudaSuccess) {
        body_ok = launch_draft_body();
        ce = cudaStreamEndCapture(st, &dg);
      }
      if (ce == cudaSuccess && body_ok && dg) {
        ce = cudaGraphInstantiate(&im.draft_graph_exec, dg, nullptr, nullptr, 0);
      }
      if (dg) cudaGraphDestroy(dg);
      if (ce == cudaSuccess && body_ok && im.draft_graph_exec) {
        im.draft_graph_m = m;
        im.draft_graph_vs = vs;
        im.draft_graph_out_w = d_output_w;
      } else {
        cudaGetLastError();
        im.draft_graph_exec = nullptr;
        if (!launch_draft_body()) return false;
      }
    }
    if (im.draft_graph_exec && im.draft_graph_m == m) {
      if (cudaGraphLaunch(im.draft_graph_exec, st) != cudaSuccess) return false;
    }
  } else {
    if (!launch_draft_body()) return false;
  }

  // Tiny host staging for sequential candidate selector (7 * 16 * 256 = 28K FMAs, < 10 us).
  if (cudaMemcpyAsync(im.h_top_ids.data(), im.d_top_ids, n_drafts * 16u * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaMemcpyAsync(im.h_top_scores.data(), im.d_top_scores, n_drafts * 16u * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaMemcpyAsync(im.h_sel_hp.data(), im.d_sel_hp, n_drafts * cfg_.selector_rank * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
      cudaStreamSynchronize(st) != cudaSuccess) {
    return false;
  }

  int32_t pred = std::clamp(anchor_tok, 0, static_cast<int32_t>(cfg_.vocab_size - 1u));
  const uint32_t R = cfg_.selector_rank;
  for (uint32_t i = 0; i < n_drafts; ++i) {
    const uint16_t* a_row = im.h_sel_pred_bf16 + static_cast<size_t>(pred) * R;
    const float* hp = im.h_sel_hp.data() + static_cast<size_t>(i) * R;
    for (uint32_t r = 0; r < R; ++r) im.h_pred_row[r] = bf16_to_f32(a_row[r]) * hp[r];

    float best_sc = -1e30f;
    int32_t best_tok = std::clamp(im.h_top_ids[i * 16u], 0, static_cast<int32_t>(cfg_.vocab_size - 1u));
    for (uint32_t k = 0; k < 16u; ++k) {
      const int32_t raw_cand = im.h_top_ids[i * 16u + k];
      if (raw_cand < 0 || static_cast<uint32_t>(raw_cand) >= cfg_.vocab_size) continue;
      const uint16_t* b_row = im.h_sel_succ_bf16 + static_cast<size_t>(raw_cand) * R;
      float pair = 0.0f;
      for (uint32_t r = 0; r < R; ++r) pair += bf16_to_f32(b_row[r]) * im.h_pred_row[r];
      const float sc = im.h_top_scores[i * 16u + k] + pair;
      if (sc > best_sc) {
        best_sc = sc;
        best_tok = raw_cand;
      }
    }
    out_drafts[i] = best_tok;
    pred = std::clamp(best_tok, 0, static_cast<int32_t>(cfg_.vocab_size - 1u));
  }
  return true;
}

} // namespace felsic::omni
