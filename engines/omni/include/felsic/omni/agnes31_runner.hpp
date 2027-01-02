// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/omni/agnes31_config.hpp"
#include "felsic/omni/agnes31_loader.hpp"
#include "felsic/omni/qwen4_tokenizer.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace felsic::omni {

struct Agnes31GenerateParams {
  uint32_t max_new_tokens = 128;
  uint32_t max_seq_len = 2048;
  // When > 0 and DFlash2 is loaded, enables real batched-M speculative verify (M = 1 + dflash2_drafts, max 7).
  // When 0 and DFlash2 is loaded, runs probe-only mode (no verify).
  uint32_t dflash2_drafts = 0;
  // Optional streaming callback invoked with each decoded UTF-8 piece. Return false to stop early.
  std::function<bool(const std::string& piece)> on_token;
};

struct Agnes31GenerateResult {
  bool ok = false;
  std::string error;
  std::string text;
  uint32_t prompt_tokens = 0;
  uint32_t generated_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double tokens_per_sec = 0.0;
  double gpu0_ms_per_tok = 0.0;
  double gpu1_ms_per_tok = 0.0;
  uint32_t mtp_draft_count = 0;
  uint32_t mtp_accepted_count = 0;
  double mtp_ms_per_draft = 0.0;
  uint32_t dflash2_blocks = 0;
  uint32_t dflash2_draft_count = 0;
  uint32_t dflash2_prefix_accepted = 0;
  uint32_t dflash2_slot0_accepted = 0;
  double dflash2_ms_per_draft = 0.0;
  uint64_t expert_cache_hits = 0;
  uint64_t expert_cache_misses = 0;
};

// Native 100% Felsic 48-layer Agnes 3.1 Flash (qwen4exp) runner — ZERO Strata dependency.
// Keeps trunk weights (~2.6 GiB) resident on GPU 0, PLE Q4_0 table (10.74 GiB) zero-copy mmap on host,
// and routed experts in a bounded VRAM LRU cache (default 4 GiB, safe in cross mode alongside image/video).
class Agnes31Runner {
public:
  Agnes31Runner() = default;
  ~Agnes31Runner();

  Agnes31Runner(const Agnes31Runner&) = delete;
  Agnes31Runner& operator=(const Agnes31Runner&) = delete;

  bool load(const std::string& shard1_path,
            const std::string& shard2_path,
            int device_index,
            uint64_t expert_cache_bytes,
            uint32_t max_seq_len,
            std::string& error,
            int second_device_index = -1,
            uint32_t split_layer = 32,
            bool load_mtp = false,
            const std::string& dflash2_path = "");

  void unload() noexcept;
  bool is_loaded() const noexcept { return loaded_.load(std::memory_order_acquire); }

  uint64_t trunk_vram_bytes() const noexcept { return trunk_vram_bytes_; }
  uint64_t state_vram_bytes() const noexcept { return state_vram_bytes_; }
  uint64_t expert_cache_bytes() const noexcept { return expert_cache_bytes_; }

  const Qwen4Tokenizer& tokenizer() const noexcept { return tokenizer_; }

  // Resets KV cache, GDN recurrent states, conv1d states, and PLE history for a new conversation turn.
  void reset_state() noexcept;

  // Runs greedy autoregressive generation from chat messages.
  Agnes31GenerateResult generate_chat(const std::vector<ChatMessage>& messages,
                                      const Agnes31GenerateParams& params);

  // Runs greedy autoregressive generation from a raw formatted prompt string.
  Agnes31GenerateResult generate_prompt(const std::string& prompt,
                                        const Agnes31GenerateParams& params);

private:
  struct Impl;
  Impl* impl_ = nullptr;
  std::atomic<bool> loaded_{false};
  uint64_t trunk_vram_bytes_ = 0;
  uint64_t state_vram_bytes_ = 0;
  uint64_t expert_cache_bytes_ = 0;
  Qwen4Tokenizer tokenizer_;
};

} // namespace felsic::omni
