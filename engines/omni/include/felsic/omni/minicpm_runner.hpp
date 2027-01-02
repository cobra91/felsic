// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/omni/agnes31_runner.hpp"
#include "felsic/omni/minicpm_loader.hpp"
#include "felsic/omni/minicpm_tokenizer.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace felsic::omni {

struct MiniCpmLoadOptions {
  int device_index = 0;
  int secondary_device_index = -1; // >= 0 activates 32 GiB Dual-GPU Split Mode (e.g. 2x 16 GiB)
  uint32_t split_layer = 0;        // 0 = auto-select optimal split layer via LES 2.0 Split planner
  uint64_t expert_cache_bytes = 0; // 0 = auto from primary GPU free VRAM
  uint64_t secondary_expert_cache_bytes = 0; // 0 = auto from secondary GPU free VRAM
  uint32_t max_seq_len = 4096;
  Agnes31KvType kv_type = Agnes31KvType::FP32;
  bool enable_les_lru = true;      // LES 2.0 dynamic LRU + async pinned-ring prefetch (false = static baseline)
  bool allow_same_device_split = false; // allows self-testing Dual-GPU Split pipeline on one physical GPU
};

struct MiniCpmGenerateParams {
  uint32_t max_new_tokens = 128;
  uint32_t max_seq_len = 4096;
  bool enable_thinking = false;
  uint32_t attn_budget = 0; // 0 = exact full attention
  std::function<bool(const std::string& piece)> on_token;
  std::function<bool(int32_t token_id)> on_token_id;
};

struct MiniCpmGenerateResult {
  bool ok = false;
  std::string error;
  std::string text;
  std::vector<int32_t> prompt_token_ids;
  std::vector<int32_t> generated_token_ids;
  uint32_t prompt_tokens = 0;
  uint32_t generated_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double tokens_per_sec = 0.0;
  uint64_t expert_cache_hits = 0;
  uint64_t expert_cache_misses = 0;
  uint64_t expert_cache_evictions = 0;
  uint64_t pcie_transfer_bytes = 0;
};

// Native 100% Felsic 40-layer MiniCPM-o 5.5 (qwen35moe) runner:
//   30 GDN linear-attention layers + 10 Full-Attention layers + 256E top-8 MoE + shared expert.
//   Supports Cross Mode (16 GiB single-GPU with LES 2.0 dynamic LRU + async pinned-ring prefetch)
//   and Split Mode (32 GiB Dual-GPU full-VRAM pipeline parallel with P2P / pinned activation handoff).
//   ZERO GGML, ZERO llama.cpp, ZERO Strata, ZERO cuBLAS runtime dependencies.
class MiniCpmRunner {
public:
  MiniCpmRunner() = default;
  ~MiniCpmRunner();

  MiniCpmRunner(const MiniCpmRunner&) = delete;
  MiniCpmRunner& operator=(const MiniCpmRunner&) = delete;

  // Loads GGUF weights with full LES 2.0 Cross / Dual-GPU Split configuration.
  bool load(const std::string& gguf_path,
            const MiniCpmLoadOptions& options,
            std::string& error);

  // Backward-compatible single-GPU load helper.
  bool load(const std::string& gguf_path,
            int device_index,
            uint64_t expert_cache_bytes,
            uint32_t max_seq_len,
            std::string& error,
            Agnes31KvType kv_type = Agnes31KvType::FP32);

  void unload() noexcept;
  bool is_loaded() const noexcept { return loaded_.load(std::memory_order_acquire); }

  uint64_t trunk_vram_bytes() const noexcept { return trunk_vram_bytes_; }
  uint64_t state_vram_bytes() const noexcept { return state_vram_bytes_; }
  uint64_t expert_vram_bytes() const noexcept { return expert_vram_bytes_; }
  uint64_t primary_vram_bytes() const noexcept { return primary_vram_bytes_; }
  uint64_t secondary_vram_bytes() const noexcept { return secondary_vram_bytes_; }
  uint64_t expert_vram_bytes_gpu0() const noexcept { return expert_vram_bytes_gpu0_; }
  uint64_t expert_vram_bytes_gpu1() const noexcept { return expert_vram_bytes_gpu1_; }
  uint32_t resident_experts_gpu0() const noexcept { return resident_experts_gpu0_; }
  uint32_t resident_experts_gpu1() const noexcept { return resident_experts_gpu1_; }
  bool all_experts_resident() const noexcept { return all_experts_resident_; }
  bool is_split_mode() const noexcept { return split_mode_; }
  uint32_t split_layer() const noexcept { return split_layer_; }
  int primary_device_index() const noexcept { return primary_device_; }
  int secondary_device_index() const noexcept { return secondary_device_; }
  bool p2p_enabled() const noexcept { return p2p_enabled_; }
  bool les_lru_enabled() const noexcept { return les_lru_enabled_; }
  Agnes31KvType kv_type() const noexcept { return kv_type_; }

  const MiniCpmTokenizer& tokenizer() const noexcept { return tokenizer_; }
  const MiniCpmMetadata& meta() const noexcept { return meta_; }

  void reset_state() noexcept;

  MiniCpmGenerateResult generate_chat(const std::vector<ChatMessage>& messages,
                                      const MiniCpmGenerateParams& params);

  MiniCpmGenerateResult generate_prompt(const std::string& prompt,
                                        const MiniCpmGenerateParams& params);

  MiniCpmGenerateResult generate_tokens(const std::vector<int32_t>& prompt_ids,
                                        const MiniCpmGenerateParams& params);

  // Evaluates `prompt_ids` from fresh state and copies back final next-token FP32 logits [vocab_size].
  bool eval_logits(const std::vector<int32_t>& prompt_ids,
                   std::vector<float>& out_logits,
                   std::string& error);

private:
  struct Impl;
  Impl* impl_ = nullptr;
  std::atomic<bool> loaded_{false};
  uint64_t trunk_vram_bytes_ = 0;
  uint64_t state_vram_bytes_ = 0;
  uint64_t expert_vram_bytes_ = 0;
  uint64_t primary_vram_bytes_ = 0;
  uint64_t secondary_vram_bytes_ = 0;
  uint64_t expert_vram_bytes_gpu0_ = 0;
  uint64_t expert_vram_bytes_gpu1_ = 0;
  uint32_t resident_experts_gpu0_ = 0;
  uint32_t resident_experts_gpu1_ = 0;
  bool all_experts_resident_ = false;
  bool split_mode_ = false;
  uint32_t split_layer_ = 0;
  int primary_device_ = 0;
  int secondary_device_ = -1;
  bool p2p_enabled_ = false;
  bool les_lru_enabled_ = false;
  Agnes31KvType kv_type_ = Agnes31KvType::FP32;
  MiniCpmMetadata meta_;
  MiniCpmTokenizer tokenizer_;
};

} // namespace felsic::omni
