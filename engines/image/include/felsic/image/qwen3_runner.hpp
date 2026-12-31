// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/image/qwen3_loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace felsic::image {

// Native in-process Qwen3 text-encoder runner for Flux.2 Klein 9B (zero sd-cli dependency).
// Produces concatenated hidden states [tokens, 3 * hidden] ([T, 12288]) expected by txt_in.weight.
class Qwen3Runner {
public:
  explicit Qwen3Runner(const Qwen3TextEncoderLoader& loader) : loader_(loader) {}

  // Extracts and dequantizes a single token row [embedding_length] from token_embd.weight (Q4_K).
  bool lookup_token_embedding_f32(int32_t token_id, std::vector<float>& out_row, std::string& error) const;

  // Runs a full Qwen3 transformer pass over token_ids and concatenates 3 hidden layer outputs
  // (by default layers {9, 18, 27} when num_layers == 36, matching Flux.2 Klein 9B txt_in_dim = 12288).
  // Set max_layers > 0 to run a prefix for fast smoke testing.
  bool encode_conditioning_f32(const std::vector<int32_t>& token_ids,
                               std::vector<float>& out_cond_t_x_3h,
                               std::string& error,
                               uint32_t max_layers = 0,
                               int gpu_index = 0) const;

private:
  bool read_tensor_bytes(const std::string& name,
                         uint64_t expected_bytes,
                         std::vector<uint8_t>& out,
                         std::string& error) const;
  bool run_linear(const std::string& name,
                  const float* x,
                  float* y,
                  uint32_t out_rows,
                  uint32_t in_cols,
                  std::string& error) const;

  const Qwen3TextEncoderLoader& loader_;
};

} // namespace felsic::image
