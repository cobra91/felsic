// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace felsic::omni {

struct DFlash2Config {
  uint32_t block_count = 5;
  uint32_t hidden_size = 2048;
  uint32_t ffn_size = 6144;
  uint32_t head_count = 16;
  uint32_t head_count_kv = 2;
  uint32_t head_dim = 128;
  uint32_t block_size = 8;
  uint32_t conv_kernel_size = 2;
  uint32_t conv_group_size = 16;
  uint32_t selector_rank = 256;
  uint32_t selector_top_k = 16;
  uint32_t sliding_window = 2048;
  uint32_t ring_size = 2048; // power-of-2 ring cache
  int32_t mask_token_id = 248077;
  uint32_t vocab_size = 248320;
  float rope_freq_base = 10000000.0f;
  float rms_eps = 1e-6f;
  std::vector<uint32_t> target_layers; // e.g. [20, 32, 36, 40, 44]
};

// Native Felsic DFlash2 multi-token speculative drafter (AGPL-3.0-only).
// Uses felsic_kernels (LICENSE-KERNELS) exclusively. Keeps only the ~145 MiB active weights
// and FP16 ring KV cache on GPU; keeps the 254 MiB BF16 selector codebooks on host mmap.
class DFlash2Runner {
public:
  DFlash2Runner() = default;
  ~DFlash2Runner();

  DFlash2Runner(const DFlash2Runner&) = delete;
  DFlash2Runner& operator=(const DFlash2Runner&) = delete;

  bool load(const std::string& gguf_path,
            int device_index,
            std::string& error);

  void unload() noexcept;
  bool is_loaded() const noexcept { return loaded_; }

  const DFlash2Config& config() const noexcept { return cfg_; }
  uint64_t vram_bytes() const noexcept { return vram_bytes_; }

  // Clears the ring KV cache for a new conversation turn.
  void reset_state(void* stream = nullptr) noexcept;

  // Projects the 5 concatenated target hidden states ([5 * hidden_size] FP32 on GPU)
  // and writes K (norm+RoPE) and V into the FP16 ring cache at `pos`.
  bool push_context_taps(const float* d_taps_concat,
                         uint32_t pos,
                         void* stream = nullptr) noexcept;

  // Batched variant for prefill: processes `m_tokens` contiguous tokens in chunks of `block_size`.
  // Reduces DFlash2 prefill kernel launches by up to 8x with zero extra VRAM allocation.
  bool push_context_taps_batch(const float* d_taps_concat,
                               uint32_t m_tokens,
                               uint32_t start_pos,
                               void* stream = nullptr) noexcept;

  // Runs the 5-layer DFlash2 drafter over `m = n_drafts + 1` rows (row 0 = anchor, rows 1..n_drafts = mask).
  // `d_block_embd` is [m, hidden_size] FP32 on GPU.
  // `d_output_w` is the target model's Q6_K LM head [vocab_size, hidden_size] on GPU (non-owning).
  // Uses the first `vocab_shortlist` rows of `d_output_w` (e.g. 65536).
  bool draft(const float* d_block_embd,
             const uint8_t* d_output_w,
             uint32_t output_w_type,
             uint32_t vocab_shortlist,
             uint32_t start_pos,
             int32_t anchor_tok,
             uint32_t n_drafts,
             int32_t* out_drafts,
             void* stream = nullptr) noexcept;

private:
  struct Impl;
  Impl* impl_ = nullptr;
  bool loaded_ = false;
  DFlash2Config cfg_;
  uint64_t vram_bytes_ = 0;
};

} // namespace felsic::omni
