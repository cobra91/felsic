// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/omni/config.hpp"
#include "felsic/omni/gguf_reader.hpp"
#include "felsic_kernels/omni_les.hpp"

#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: felsic_omni_inspect <model.gguf> [more.gguf ...]\n";
    return 1;
  }

  for (int a = 1; a < argc; ++a) {
    const std::string path = argv[a];
    std::error_code ec;
    const uint64_t fsize = std::filesystem::file_size(path, ec);

    const auto s = felsic::omni::inspect_gguf_header(path, true);
    if (!s.ok) {
      std::cerr << "[FAIL] " << path << " -> " << s.error << "\n";
      return 1;
    }

    std::cout << "=== " << std::filesystem::path(path).filename().string() << " ===\n";
    std::cout << "  Size        : " << std::fixed << std::setprecision(2)
              << (static_cast<double>(fsize) / (1024.0 * 1024.0 * 1024.0)) << " GiB (" << fsize << " bytes)\n";
    std::cout << "  GGUF        : v" << s.version << " | arch=" << (s.architecture.empty() ? "<unset>" : s.architecture)
              << " | tensors=" << s.tensor_count << " | kv=" << s.metadata_kv_count << "\n";

    std::map<uint32_t, uint64_t> type_counts;
    uint64_t expert_tensors = 0;
    uint64_t gdn_tensors = 0;
    uint64_t attn_tensors = 0;
    for (const auto& t : s.tensors) {
      type_counts[t.ggml_type]++;
      if (t.name.find("_exps") != std::string::npos || t.name.find("exp_") != std::string::npos) ++expert_tensors;
      if (t.name.find("ssm_") != std::string::npos || t.name.find("linear") != std::string::npos) ++gdn_tensors;
      if (t.name.find("attn_") != std::string::npos) ++attn_tensors;
    }
    std::cout << "  Groups      : expert_tensors=" << expert_tensors
              << " | gdn/ssm_tensors=" << gdn_tensors
              << " | attn_tensors=" << attn_tensors << "\n";
    std::cout << "  GGML types  :";
    for (const auto& [t, c] : type_counts) {
      std::cout << " type" << t << "=" << c;
    }
    std::cout << "\n";

    const size_t sample = std::min<size_t>(s.tensors.size(), 12);
    std::cout << "  Sample tensors:\n";
    for (size_t i = 0; i < sample; ++i) {
      const auto& t = s.tensors[i];
      std::cout << "    - " << t.name << " [";
      for (size_t d = 0; d < t.dims.size(); ++d) {
        if (d > 0) std::cout << "x";
        std::cout << t.dims[d];
      }
      std::cout << "] type=" << t.ggml_type << "\n";
    }

    if (s.architecture.find("qwen") != std::string::npos || expert_tensors > 0) {
      using C = felsic::omni::MiniCpmO55Config;
      for (uint64_t vram_gib : {16ULL, 32ULL}) {
        const auto plan = felsic::kernels::compute_les_placement_plan({
            vram_gib * 1024ULL * 1024ULL * 1024ULL,
            1ULL * 1024ULL * 1024ULL * 1024ULL,
            (vram_gib == 16ULL) ? (1536ULL * 1024ULL * 1024ULL) : (3ULL * 1024ULL * 1024ULL * 1024ULL),
            C::kAllSidecarsBytes,
            fsize,
            C::kNumLayers,
            C::kNumExperts
        });
        std::cout << "  LES 2.0 (" << vram_gib << " GiB + all sidecars): "
                  << (plan.fits_fully_in_vram ? "FULL_VRAM" : "HYBRID_OFFLOAD")
                  << " | resident=" << plan.resident_experts_per_layer << "/" << C::kNumExperts
                  << " per layer | ram_offload="
                  << (static_cast<double>(plan.expert_ram_offload_bytes) / (1024.0 * 1024.0 * 1024.0))
                  << " GiB\n";
      }
    }
    std::cout << "\n";
  }

  return 0;
}
