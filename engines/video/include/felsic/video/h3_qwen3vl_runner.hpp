// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/image/qwen3_loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace felsic::video {

// Native CUDA runner for Qwen3-VL-32B-Ultra-Heretic-H3-L0-49-IQ2_XXS.gguf.
// Streams one transformer layer at a time to VRAM using Felsic's LICENSE-KERNELS CUDA ops
// (IQ2_XXS / Q2_K / Q4_K), returning layer-49 hidden states [seq_len, 5120] for MiniMax-H3.
class H3Qwen3VlRunner {
public:
  explicit H3Qwen3VlRunner(const image::Qwen3TextEncoderLoader& loader) : loader_(loader) {}

  bool encode_conditioning_f32(const std::vector<int32_t>& token_ids,
                               std::vector<float>& out_hidden,
                               std::string& error,
                               int gpu_index = 0) const;

private:
  const image::Qwen3TextEncoderLoader& loader_;
};

} // namespace felsic::video
