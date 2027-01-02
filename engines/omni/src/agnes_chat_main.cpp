// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/agnes31_runner.hpp"
#include "felsic/omni/mmproj_vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: felsic_agnes_chat <shard1.gguf> [--shard2 path] [--prompt text] [--prompt-file path] "
                 "[--max-tokens N] [--ctx N] [--kv-type fp32|fp16|q8_0|q5_0|q4_0] [--attn-budget N] "
                 "[--mmproj path] [--cache-gb G] "
                 "[--device D] [--device2 D2] [--peer-gpu P] [--split-layer L] [--mtp] [--dflash2 path] [--df2-drafts N]\n";
    return 1;
  }
  std::string shard1 = argv[1];
  std::string shard2;
  std::string dflash2_path;
  std::string mmproj_path;
  uint32_t df2_drafts = 0;
  std::string prompt = "Who are you? Reply in one short sentence.";
  uint32_t max_tokens = 48;
  uint32_t max_ctx = 4096;
  uint32_t attn_budget = 2048;
  felsic::omni::Agnes31KvType kv_type = felsic::omni::Agnes31KvType::Q8_0;
  double cache_gb = 6.0;
  int device = 0;
  int device2 = -1;
  int peer_gpu = -1;
  uint32_t split_layer = 32;
  bool enable_mtp = false;

  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--shard2" && i + 1 < argc) shard2 = argv[++i];
    else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    else if (a == "--prompt-file" && i + 1 < argc) {
      std::ifstream pf(argv[++i], std::ios::binary);
      if (!pf) {
        std::cerr << "[FAIL] cannot open --prompt-file\n";
        return 1;
      }
      std::ostringstream ss;
      ss << pf.rdbuf();
      prompt = ss.str();
    }
    else if (a == "--max-tokens" && i + 1 < argc) max_tokens = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    else if (a == "--ctx" && i + 1 < argc) max_ctx = std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)), 512u, 32768u);
    else if (a == "--attn-budget" && i + 1 < argc) attn_budget = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    else if (a == "--kv-type" && i + 1 < argc) {
      if (!felsic::omni::parse_agnes31_kv_type(argv[++i], kv_type)) {
        std::cerr << "[FAIL] invalid --kv-type (expected fp32|fp16|q8_0|q5_0|q4_0)\n";
        return 1;
      }
    }
    else if (a == "--cache-gb" && i + 1 < argc) cache_gb = std::strtod(argv[++i], nullptr);
    else if (a == "--device" && i + 1 < argc) device = std::atoi(argv[++i]);
    else if (a == "--device2" && i + 1 < argc) device2 = std::atoi(argv[++i]);
    else if (a == "--peer-gpu" && i + 1 < argc) peer_gpu = std::atoi(argv[++i]);
    else if (a == "--split-layer" && i + 1 < argc) split_layer = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    else if (a == "--mtp") enable_mtp = true;
    else if (a == "--dflash2" && i + 1 < argc) dflash2_path = argv[++i];
    else if (a == "--mmproj" && i + 1 < argc) mmproj_path = argv[++i];
    else if (a == "--df2-drafts" && i + 1 < argc) df2_drafts = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
  }

  felsic::omni::Agnes31Runner runner;
  std::string err;
  const auto tl0 = std::chrono::steady_clock::now();
  const double safe_gb = (std::isfinite(cache_gb) && cache_gb > 0.0) ? std::min(cache_gb, 1024.0) : 0.0;
  const uint64_t cache_bytes = static_cast<uint64_t>(safe_gb * 1024.0 * 1024.0 * 1024.0);
  if (!runner.load(shard1, shard2, device, cache_bytes, max_ctx, err, device2, split_layer, enable_mtp, dflash2_path, kv_type, peer_gpu)) {
    std::cerr << "[FAIL] load: " << err << "\n";
    return 1;
  }
  const auto tl1 = std::chrono::steady_clock::now();
  const double load_s = std::chrono::duration<double>(tl1 - tl0).count();
  std::cout << std::fixed << std::setprecision(2)
            << "[OK] Loaded Agnes 3.1 Flash (100% native Felsic, zero Strata) in " << load_s << " s\n"
            << "     trunk_vram=" << (runner.trunk_vram_bytes() / (1024.0 * 1024.0 * 1024.0)) << " GiB"
            << "  state_vram=" << (runner.state_vram_bytes() / (1024.0 * 1024.0)) << " MiB"
            << "  kv=" << felsic::omni::agnes31_kv_type_name(runner.kv_type())
            << "  expert_cache_cap=" << (runner.expert_cache_bytes() / (1024.0 * 1024.0 * 1024.0)) << " GiB"
            << "  vocab=" << runner.tokenizer().vocab_size() << "\n";

  felsic::omni::MmprojVisionEncoder vision;
  if (!mmproj_path.empty()) {
    std::string verr;
    if (!vision.load(mmproj_path, verr)) {
      std::cerr << "[FAIL] mmproj load: " << verr << "\n";
      return 1;
    }
    const auto& vc = vision.config();
    std::cout << "[OK] Loaded mmproj vision encoder (" << vc.projector_type
              << ", " << vc.num_layers << "L, embed=" << vc.embed_dim
              << ", proj=" << vc.projection_dim << ", patch=" << vc.patch_size
              << ", merge=" << vc.spatial_merge_size
              << ", tensors=" << vision.tensor_count()
              << ", size=" << std::fixed << std::setprecision(1)
              << (vision.file_size_bytes() / (1024.0 * 1024.0)) << " MiB)\n";
  }

  felsic::omni::Agnes31GenerateParams params;
  params.max_new_tokens = max_tokens;
  params.max_seq_len = max_ctx;
  params.attn_budget = attn_budget;
  params.dflash2_drafts = df2_drafts;
  std::cout << "\n> " << prompt << "\n< " << std::flush;
  params.on_token = [](const std::string& piece) {
    std::cout << piece << std::flush;
    return true;
  };
  const auto res = runner.generate_chat({{"user", prompt}}, params);
  std::cout << "\n\n";
  if (!res.ok) {
    std::cerr << "[FAIL] generate: " << res.error << "\n";
    return 1;
  }
  std::cout << "[STATS] prompt_tok=" << res.prompt_tokens
            << "  gen_tok=" << res.generated_tokens
            << "  prefill_ms=" << res.prefill_ms
            << "  decode_ms=" << res.decode_ms
            << "  tok/s=" << res.tokens_per_sec
            << "  gpu0_ms/tok=" << res.gpu0_ms_per_tok
            << "  gpu1_ms/tok=" << res.gpu1_ms_per_tok
            << "  cache_hit=" << res.expert_cache_hits
            << "  cache_miss=" << res.expert_cache_misses << "\n";
  if (res.mtp_draft_count > 0) {
    const double acc_pct = 100.0 * static_cast<double>(res.mtp_accepted_count) / static_cast<double>(res.mtp_draft_count);
    std::cout << "[MTP]   drafts=" << res.mtp_draft_count
              << "  accepted=" << res.mtp_accepted_count
              << "  accept_rate=" << acc_pct << "%"
              << "  ms/draft=" << res.mtp_ms_per_draft << "\n";
  }
  if (res.dflash2_blocks > 0) {
    const double slot0_pct = 100.0 * static_cast<double>(res.dflash2_slot0_accepted) / static_cast<double>(res.dflash2_blocks);
    const double mean_tau = 1.0 + static_cast<double>(res.dflash2_prefix_accepted) / static_cast<double>(res.dflash2_blocks);
    std::cout << "[DF2]   blocks=" << res.dflash2_blocks
              << "  drafts=" << res.dflash2_draft_count
              << "  prefix_acc=" << res.dflash2_prefix_accepted
              << "  slot0_acc=" << slot0_pct << "%"
              << "  tau=" << mean_tau
              << "  ms/draft=" << res.dflash2_ms_per_draft << "\n";
  }
  return 0;
}
