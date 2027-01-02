// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/minicpm_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: felsic_minicpm_chat <model.gguf> [--prompt text] [--raw-prompt text] "
                 "[--max-tokens N] [--ctx N] [--kv-type fp32|fp16|q8_0|q5_0|q4_0] "
                 "[--cache-gb G] [--device D] [--thinking] [--print-tokens] [--dump-top-logits N]\n";
    return 1;
  }
  const std::string model_path = argv[1];
  std::string prompt = "What is the capital of France? Reply in one short sentence.";
  bool raw_prompt = false;
  bool enable_thinking = false;
  bool print_tokens = false;
  uint32_t dump_top_logits = 0;
  uint32_t max_tokens = 48;
  uint32_t max_ctx = 4096;
  felsic::omni::Agnes31KvType kv_type = felsic::omni::Agnes31KvType::FP32;
  double cache_gb = 0.0; // 0 = auto (100% resident when VRAM permits)
  int device = 0;

  auto parse_u32 = [](const char* s, uint32_t& out) -> bool {
    if (!s || s[0] == '\0' || s[0] == '-') return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (!end || *end != '\0' || v > 0xFFFFFFFFULL) return false;
    out = static_cast<uint32_t>(v);
    return true;
  };

  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--prompt" && i + 1 < argc) { prompt = argv[++i]; raw_prompt = false; }
    else if (a == "--raw-prompt" && i + 1 < argc) { prompt = argv[++i]; raw_prompt = true; }
    else if (a == "--max-tokens" && i + 1 < argc) {
      if (!parse_u32(argv[++i], max_tokens) || max_tokens == 0u) {
        std::cerr << "[FAIL] invalid --max-tokens\n";
        return 1;
      }
    } else if (a == "--ctx" && i + 1 < argc) {
      uint32_t v = 0;
      if (!parse_u32(argv[++i], v)) {
        std::cerr << "[FAIL] invalid --ctx\n";
        return 1;
      }
      max_ctx = std::clamp<uint32_t>(v, 256u, 32768u);
    } else if (a == "--kv-type" && i + 1 < argc) {
      if (!felsic::omni::parse_agnes31_kv_type(argv[++i], kv_type)) {
        std::cerr << "[FAIL] invalid --kv-type (expected fp32|fp16|q8_0|q5_0|q4_0)\n";
        return 1;
      }
    } else if (a == "--cache-gb" && i + 1 < argc) cache_gb = std::strtod(argv[++i], nullptr);
    else if (a == "--device" && i + 1 < argc) device = std::atoi(argv[++i]);
    else if (a == "--thinking") enable_thinking = true;
    else if (a == "--print-tokens") print_tokens = true;
    else if (a == "--dump-top-logits" && i + 1 < argc) {
      if (!parse_u32(argv[++i], dump_top_logits)) {
        std::cerr << "[FAIL] invalid --dump-top-logits\n";
        return 1;
      }
    } else {
      std::cerr << "[FAIL] unknown or incomplete argument: " << a << "\n";
      return 1;
    }
  }

  felsic::omni::MiniCpmRunner runner;
  std::string err;
  const auto tl0 = std::chrono::steady_clock::now();
  const double safe_gb = (std::isfinite(cache_gb) && cache_gb > 0.0) ? std::min(cache_gb, 1024.0) : 0.0;
  const uint64_t cache_bytes = static_cast<uint64_t>(safe_gb * 1024.0 * 1024.0 * 1024.0);
  if (!runner.load(model_path, device, cache_bytes, max_ctx, err, kv_type)) {
    std::cerr << "[FAIL] load: " << err << "\n";
    return 1;
  }
  const auto tl1 = std::chrono::steady_clock::now();
  const double load_s = std::chrono::duration<double>(tl1 - tl0).count();
  std::cout << std::fixed << std::setprecision(2)
            << "[OK] Loaded MiniCPM-o 5.5 (40L Zero-GGML native Felsic) in " << load_s << " s\n"
            << "     trunk_vram=" << (runner.trunk_vram_bytes() / (1024.0 * 1024.0 * 1024.0)) << " GiB"
            << "  experts_vram=" << (runner.expert_vram_bytes() / (1024.0 * 1024.0 * 1024.0)) << " GiB"
            << "  state_vram=" << (runner.state_vram_bytes() / (1024.0 * 1024.0)) << " MiB"
            << "  resident=" << (runner.all_experts_resident() ? "100%" : "partial")
            << "  kv=" << felsic::omni::agnes31_kv_type_name(runner.kv_type())
            << "  vocab=" << runner.tokenizer().vocab_size() << "\n";

  const auto prompt_ids = raw_prompt
      ? runner.tokenizer().encode(prompt, true)
      : runner.tokenizer().encode_chat({{"user", prompt}}, true, enable_thinking);
  if (print_tokens) {
    std::cout << "[PROMPT_IDS] (" << prompt_ids.size() << "):";
    for (int32_t id : prompt_ids) std::cout << " " << id;
    std::cout << "\n";
  }

  if (dump_top_logits > 0u) {
    std::vector<float> logits;
    if (!runner.eval_logits(prompt_ids, logits, err)) {
      std::cerr << "[FAIL] eval_logits: " << err << "\n";
      return 1;
    }
    std::vector<uint32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0u);
    const uint32_t k = std::min<uint32_t>(dump_top_logits, static_cast<uint32_t>(order.size()));
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](uint32_t a, uint32_t b) {
                        const bool na = std::isnan(logits[a]);
                        const bool nb = std::isnan(logits[b]);
                        if (na != nb) return !na;
                        if (na && nb) return a < b;
                        return logits[a] > logits[b];
                      });
    std::cout << "[TOP_LOGITS]\n";
    for (uint32_t i = 0u; i < k; ++i) {
      const uint32_t id = order[i];
      std::cout << "  #" << (i + 1u) << " id=" << id << " logit=" << std::setprecision(5) << logits[id]
                << " piece=\"" << runner.tokenizer().decode_token(static_cast<int32_t>(id), false) << "\"\n";
    }
  }

  felsic::omni::MiniCpmGenerateParams params;
  params.max_new_tokens = max_tokens;
  params.max_seq_len = max_ctx;
  params.enable_thinking = enable_thinking;

  std::cout << "\n> " << prompt << "\n< " << std::flush;
  params.on_token = [](const std::string& piece) {
    std::cout << piece << std::flush;
    return true;
  };
  const auto res = runner.generate_tokens(prompt_ids, params);
  std::cout << "\n\n";
  if (!res.ok) {
    std::cerr << "[FAIL] generate: " << res.error << "\n";
    return 1;
  }
  if (print_tokens) {
    std::cout << "[GEN_IDS] (" << res.generated_token_ids.size() << "):";
    for (int32_t id : res.generated_token_ids) std::cout << " " << id;
    std::cout << "\n";
  }
  std::cout << std::setprecision(2)
            << "[STATS] prompt_tok=" << res.prompt_tokens
            << "  gen_tok=" << res.generated_tokens
            << "  prefill_ms=" << res.prefill_ms
            << "  decode_ms=" << res.decode_ms
            << "  tok/s=" << res.tokens_per_sec << "\n";
  return 0;
}
