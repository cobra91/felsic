// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/device_manager.hpp"
#include "felsic/scheduler.hpp"
#include "felsic_kernels/version.hpp"

#include <iostream>
#include <string_view>

namespace {

void print_version() {
  std::cout
      << "Felsic Daemon (felsicd) v" << FELSIC_VERSION << "\n"
      << "Copyright (c) 2026 cobra91 (https://github.com/cobra91/felsic)\n"
      << "License: AGPL-3.0-only + Section 7(b) Attribution (core/engines/desktop)\n"
      << "Kernels: " << felsic::kernels::banner() << "\n"
      << "Upstream LLM Engine: Strata (MIT) — Copyright (c) 2026 Niko1221 and the Strata contributors\n";
}

void print_help() {
  std::cout
      << "Usage: felsicd [options]\n"
      << "  --version        Show version, license, and mandatory attribution\n"
      << "  --check-gpus     Probe GPUs and display Split/Cross routing plan\n"
      << "  --mode <mode>    Set execution mode: cross (default) | split\n"
      << "  --help           Show this help message\n";
}

} // namespace

int main(int argc, char** argv) {
  felsic::DeviceManager dm;
  bool check_gpus = false;

  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg == "--version" || arg == "-v") {
      print_version();
      return 0;
    }
    if (arg == "--help" || arg == "-h") {
      print_help();
      return 0;
    }
    if (arg == "--check-gpus") {
      check_gpus = true;
    } else if (arg == "--mode" && i + 1 < argc) {
      std::string_view m(argv[++i]);
      if (m == "split") {
        dm.set_mode(felsic::ExecutionMode::Split);
      } else if (m == "cross") {
        dm.set_mode(felsic::ExecutionMode::Cross);
      } else {
        std::cerr << "Unknown mode: " << m << " (expected 'split' or 'cross')\n";
        return 1;
      }
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      print_help();
      return 1;
    }
  }

  print_version();
  const bool found = dm.probe();

  if (check_gpus) {
    std::cout << "\nExecution mode: " << felsic::DeviceManager::mode_to_string(dm.mode()) << "\n";
    if (!found) {
      std::cout << "No CUDA devices detected (or built with FELSIC_ENABLE_CUDA=OFF).\n";
      return 0;
    }
    for (const auto& gpu : dm.devices()) {
      const double total_gb = static_cast<double>(gpu.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0);
      const double free_gb = static_cast<double>(gpu.free_vram_bytes) / (1024.0 * 1024.0 * 1024.0);
      std::cout << "  GPU " << gpu.index << ": " << gpu.name
                << " (" << free_gb << " / " << total_gb << " GiB free)\n";
    }
    felsic::Scheduler sched(dm);
    const auto chat_r = sched.plan_route({1, felsic::JobKind::Chat, "strata-llm", "{}"});
    const auto img_r = sched.plan_route({2, felsic::JobKind::Image, "klein-9b", "{}"});
    std::cout << "  Route [Chat]  -> GPU " << chat_r.gpu_index << " (" << chat_r.reason << ")\n";
    std::cout << "  Route [Image] -> GPU " << img_r.gpu_index << " (" << img_r.reason << ")\n";
  }

  return 0;
}
