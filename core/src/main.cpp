// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/device_manager.hpp"
#include "felsic/endpoint_registry.hpp"
#include "felsic/http_server.hpp"
#include "felsic/json_utils.hpp"
#include "felsic/media_engine.hpp"
#include "felsic/omni/agnes31_runner.hpp"
#include "felsic/omni/minicpm_runner.hpp"
#include "felsic/omni/mmproj_vision.hpp"
#include "felsic/scheduler.hpp"
#include "felsic/strata_bridge.hpp"
#include "felsic_kernels/version.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

felsic::HttpServer* g_server = nullptr;

void handle_signal(int) {
  if (g_server != nullptr) {
    g_server->stop();
  }
}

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
      << "  --version              Show version, license, and mandatory attribution\n"
      << "  --check-gpus           Probe GPUs and display Split/Cross routing plan\n"
      << "  --serve                Run unified local HTTP API + Felsic Studio Web UI\n"
      << "  --host <ip>            Bind address for --serve (default: 127.0.0.1)\n"
      << "  --port <port>          TCP port for --serve (default: 8090)\n"
      << "  --api-token <token>    Bearer token for /v1/* (or FELSIC_API_TOKEN env var; required for non-loopback --host)\n"
      << "  --logo-path <path>     Path to felsic-logo.png for Studio UI\n"
      << "  --strata-url <url>     Running Strata OpenAI-compatible HTTP endpoint to proxy\n"
      << "  --strata-api-key <key> Optional Bearer token (or FELSIC_STRATA_API_KEY env var)\n"
      << "  --endpoint <id=url>    Register a LAN/Workstation OpenAI-compatible endpoint (repeatable)\n"
      << "  --duplex-url <ws>      Full-Duplex Voice/Vision WebSocket URL (e.g. ws://192.168.1.42:8080/backend)\n"
      << "  --agnes-model <path>   Path to Agnes 3.1 Flash shard-1 GGUF (100% native Felsic chat, zero Strata)\n"
      << "  --agnes-dflash2 <path> Optional DFlash2 drafter GGUF for native speculative decode (100+ tok/s)\n"
      << "  --agnes-drafts <k>     DFlash2 draft tokens per step (0..7, default: 5; 0 disables speculative decode)\n"
      << "  --agnes-ctx <n>        Max context length for native Agnes KV cache (default: 4096)\n"
      << "  --agnes-kv-type <t>    Dynamic KV cache format: fp32|fp16|q8_0|q5_0|q4_0 (default: q8_0)\n"
      << "  --agnes-mmproj <path>  Optional Agnes mmproj GGUF vision encoder (qwen3vl_merger)\n"
      << "  --agnes-cache-gb <G>   VRAM LRU cache size in GiB for Agnes routed experts (default: 6.0)\n"
      << "  --agnes-device <idx>   CUDA device index for native Agnes runner (default: 0)\n"
      << "  --agnes-device2 <idx>  Optional 2nd GPU for Dual-GPU Split (100% resident, zero PCIe misses)\n"
      << "  --minicpm-model <path> Path to MiniCPM-o 5.5 GGUF (100% native 40L Zero-GGML runner)\n"
      << "  --minicpm-ctx <n>      Max context length for native MiniCPM-o 5.5 KV cache (default: 4096)\n"
      << "  --minicpm-kv-type <t>  KV cache format for MiniCPM-o 5.5: fp32|fp16|q8_0|q5_0|q4_0 (default: fp32)\n"
      << "  --minicpm-cache-gb <G> VRAM expert cache cap in GiB for MiniCPM-o 5.5 (0 = auto / 100% resident)\n"
      << "  --minicpm-device <idx> CUDA device index for native MiniCPM-o 5.5 runner (default: 0)\n"
      << "  --minicpm-device2 <idx> Optional 2nd GPU for MiniCPM-o 5.5 Dual-GPU Split (32 GiB full VRAM)\n"
      << "  --minicpm-split-layer <L> Optional manual split layer for Dual-GPU Split (0 = auto LES 2.0)\n"
      << "  --minicpm-no-les-lru   Disable LES 2.0 dynamic LRU expert cache (use static baseline)\n"
      << "  --minicpm-thinking     Enable <think> reasoning mode by default for MiniCPM-o 5.5\n"
      << "  --klein-dit <path>     Path to flux-2-klein-9b DiT GGUF\n"
      << "  --klein-te <path>      Path to flux2-klein-9b text encoder GGUF\n"
      << "  --klein-vae <path>     Path to ae.safetensors VAE\n"
      << "  --h3-img-dit <path>    Path to MiniMax-H3 image DiT GGUF\n"
      << "  --h3-vid-dit <path>    Path to MiniMax-H3 video DiT GGUF\n"
      << "  --h3-te <path>         Path to Qwen3-VL-32B H3 text encoder GGUF\n"
      << "  --h3-img-vae <path>    Path to MiniMax-H3 image VAE SafeTensors\n"
      << "  --h3-vid-vae <path>    Path to MiniMax-H3 video VAE SafeTensors\n"
      << "  --h3-audio-vae <path>  Path to MiniMax-H3 audio VAE SafeTensors\n"
      << "  --ffmpeg <path>        Path to ffmpeg executable (for MP4 encoding)\n"
      << "  --output-dir <dir>     Directory for generated images (default: outputs)\n"
      << "  --mode <mode>          Set execution mode: cross (default) | split\n"
      << "  --help                 Show this help message\n";
}

} // namespace

int main(int argc, char** argv) {
  felsic::DeviceManager dm;
  felsic::HttpServerConfig http_cfg;
  felsic::StrataBridgeConfig strata_cfg;
  felsic::MediaEngineConfig media_cfg;
  std::vector<std::pair<std::string, std::string>> cli_endpoints;
  std::string agnes_model_path;
  std::string agnes_dflash2_path;
  std::string agnes_mmproj_path;
  uint32_t agnes_drafts = 5;
  uint32_t agnes_ctx = 4096;
  felsic::omni::Agnes31KvType agnes_kv_type = felsic::omni::Agnes31KvType::Q8_0;
  double agnes_cache_gb = 6.0;
  int agnes_device = 0;
  int agnes_device2 = -1;
  std::string minicpm_model_path;
  uint32_t minicpm_ctx = 4096;
  felsic::omni::Agnes31KvType minicpm_kv_type = felsic::omni::Agnes31KvType::FP32;
  double minicpm_cache_gb = 0.0;
  int minicpm_device = 0;
  int minicpm_device2 = -1;
  uint32_t minicpm_split_layer = 0;
  bool minicpm_les_lru = true;
  bool minicpm_thinking = false;
  bool check_gpus = false;
  bool serve = false;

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
    } else if (arg == "--serve") {
      serve = true;
    } else if (arg == "--host" && i + 1 < argc) {
      http_cfg.host = argv[++i];
    } else if (arg == "--port" && i + 1 < argc) {
      http_cfg.port = static_cast<uint16_t>(std::stoi(argv[++i]));
    } else if (arg == "--api-token" && i + 1 < argc) {
      http_cfg.api_token = argv[++i];
    } else if (arg == "--logo-path" && i + 1 < argc) {
      http_cfg.logo_path = argv[++i];
    } else if (arg == "--strata-url" && i + 1 < argc) {
      strata_cfg.endpoint_url = argv[++i];
    } else if (arg == "--strata-api-key" && i + 1 < argc) {
      strata_cfg.api_key = argv[++i];
    } else if (arg == "--duplex-url" && i + 1 < argc) {
      http_cfg.duplex_ws_url = argv[++i];
    } else if (arg == "--endpoint" && i + 1 < argc) {
      const std::string spec = argv[++i];
      const size_t eq = spec.find('=');
      if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
        std::cerr << "Invalid --endpoint format (expected id=http://host:port): " << spec << "\n";
        return 1;
      }
      cli_endpoints.emplace_back(spec.substr(0, eq), spec.substr(eq + 1));
    } else if (arg == "--agnes-model" && i + 1 < argc) {
      agnes_model_path = argv[++i];
    } else if (arg == "--agnes-dflash2" && i + 1 < argc) {
      agnes_dflash2_path = argv[++i];
    } else if (arg == "--agnes-mmproj" && i + 1 < argc) {
      agnes_mmproj_path = argv[++i];
    } else if (arg == "--agnes-drafts" && i + 1 < argc) {
      const int v = std::atoi(argv[++i]);
      agnes_drafts = static_cast<uint32_t>(std::clamp(v, 0, 7));
    } else if (arg == "--agnes-ctx" && i + 1 < argc) {
      const int v = std::atoi(argv[++i]);
      agnes_ctx = static_cast<uint32_t>(std::clamp(v, 512, 32768));
    } else if (arg == "--agnes-kv-type" && i + 1 < argc) {
      if (!felsic::omni::parse_agnes31_kv_type(argv[++i], agnes_kv_type)) {
        std::cerr << "Invalid --agnes-kv-type (expected fp32|fp16|q8_0|q5_0|q4_0)\n";
        return 1;
      }
    } else if (arg == "--agnes-cache-gb" && i + 1 < argc) {
      agnes_cache_gb = std::strtod(argv[++i], nullptr);
    } else if (arg == "--agnes-device" && i + 1 < argc) {
      agnes_device = std::atoi(argv[++i]);
    } else if (arg == "--agnes-device2" && i + 1 < argc) {
      agnes_device2 = std::atoi(argv[++i]);
    } else if (arg == "--minicpm-model" && i + 1 < argc) {
      minicpm_model_path = argv[++i];
    } else if (arg == "--minicpm-ctx" && i + 1 < argc) {
      const int v = std::atoi(argv[++i]);
      minicpm_ctx = static_cast<uint32_t>(std::clamp(v, 256, 32768));
    } else if (arg == "--minicpm-kv-type" && i + 1 < argc) {
      if (!felsic::omni::parse_agnes31_kv_type(argv[++i], minicpm_kv_type)) {
        std::cerr << "Invalid --minicpm-kv-type (expected fp32|fp16|q8_0|q5_0|q4_0)\n";
        return 1;
      }
    } else if (arg == "--minicpm-cache-gb" && i + 1 < argc) {
      minicpm_cache_gb = std::strtod(argv[++i], nullptr);
    } else if (arg == "--minicpm-device" && i + 1 < argc) {
      minicpm_device = std::atoi(argv[++i]);
    } else if (arg == "--minicpm-device2" && i + 1 < argc) {
      minicpm_device2 = std::atoi(argv[++i]);
    } else if (arg == "--minicpm-split-layer" && i + 1 < argc) {
      const int v = std::atoi(argv[++i]);
      minicpm_split_layer = static_cast<uint32_t>(std::max(0, v));
    } else if (arg == "--minicpm-no-les-lru") {
      minicpm_les_lru = false;
    } else if (arg == "--minicpm-thinking") {
      minicpm_thinking = true;
    } else if (arg == "--sd-cli" && i + 1 < argc) {
      // Deprecated no-op kept for backward CLI compatibility (Klein 9B is now native).
      media_cfg.sd_cli_path = argv[++i];
    } else if (arg == "--klein-dit" && i + 1 < argc) {
      media_cfg.klein_dit_path = argv[++i];
    } else if (arg == "--klein-te" && i + 1 < argc) {
      media_cfg.klein_te_path = argv[++i];
    } else if (arg == "--klein-vae" && i + 1 < argc) {
      media_cfg.klein_vae_path = argv[++i];
    } else if (arg == "--h3-img-dit" && i + 1 < argc) {
      media_cfg.h3_img_dit_path = argv[++i];
    } else if (arg == "--h3-vid-dit" && i + 1 < argc) {
      media_cfg.h3_vid_dit_path = argv[++i];
    } else if (arg == "--h3-te" && i + 1 < argc) {
      media_cfg.h3_te_path = argv[++i];
    } else if (arg == "--h3-img-vae" && i + 1 < argc) {
      media_cfg.h3_img_vae_path = argv[++i];
    } else if (arg == "--h3-vid-vae" && i + 1 < argc) {
      media_cfg.h3_vid_vae_path = argv[++i];
    } else if (arg == "--h3-audio-vae" && i + 1 < argc) {
      media_cfg.h3_audio_vae_path = argv[++i];
    } else if (arg == "--ffmpeg" && i + 1 < argc) {
      media_cfg.ffmpeg_path = argv[++i];
    } else if (arg == "--output-dir" && i + 1 < argc) {
      media_cfg.output_dir = argv[++i];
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

  if (strata_cfg.api_key.empty()) {
    if (const char* env_key = std::getenv("FELSIC_STRATA_API_KEY")) {
      strata_cfg.api_key = env_key;
    }
  }
  if (http_cfg.api_token.empty()) {
    if (const char* env_tok = std::getenv("FELSIC_API_TOKEN")) {
      http_cfg.api_token = env_tok;
    }
  }
  if (http_cfg.duplex_ws_url.empty()) {
    if (const char* env_dup = std::getenv("FELSIC_DUPLEX_URL")) {
      http_cfg.duplex_ws_url = env_dup;
    }
  }

  print_version();
  const bool found = dm.probe();

  if (check_gpus) {
    std::cout << "\nExecution mode: " << felsic::DeviceManager::mode_to_string(dm.mode()) << "\n";
    if (!found) {
      std::cout << "No CUDA devices detected (or built with FELSIC_ENABLE_CUDA=OFF).\n";
    } else {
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
  }

  if (serve) {
    felsic::Scheduler sched(dm);
    felsic::StrataBridge strata(strata_cfg);
    felsic::omni::Agnes31Runner agnes;
    http_cfg.agnes_dflash2_drafts = agnes_dflash2_path.empty() ? 0u : agnes_drafts;
    http_cfg.agnes_max_seq_len = agnes_ctx;
    if (agnes_model_path.empty()) {
      std::error_code aec;
      const std::filesystem::path agnes_dir = std::filesystem::path(media_cfg.models_dir) / "agnes-3.1-flash";
      const std::filesystem::path marker = agnes_dir / "imported.json";
      if (std::filesystem::is_regular_file(marker, aec) && !aec) {
        std::ifstream mf(marker);
        if (mf.is_open()) {
          std::string raw((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
          const std::string p = felsic::json::get_string(raw, "path", "");
          if (!p.empty() && std::filesystem::is_regular_file(p, aec) && !aec) {
            agnes_model_path = p;
          }
        }
      }
      if (agnes_model_path.empty() && std::filesystem::is_directory(agnes_dir, aec) && !aec) {
        std::vector<std::string> ggufs;
        for (const auto& de : std::filesystem::recursive_directory_iterator(
                 agnes_dir, std::filesystem::directory_options::skip_permission_denied, aec)) {
          if (aec) break;
          std::error_code fec;
          if (!de.is_regular_file(fec) || fec) continue;
          std::string ext = de.path().extension().string();
          for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
          if (ext == ".gguf") ggufs.push_back(de.path().string());
        }
        std::sort(ggufs.begin(), ggufs.end());
        if (!ggufs.empty()) agnes_model_path = ggufs.front();
      }
    }
    if (!agnes_model_path.empty()) {
      std::string aerr;
      const double safe_gb = (std::isfinite(agnes_cache_gb) && agnes_cache_gb > 0.0)
          ? std::min(agnes_cache_gb, 1024.0)
          : 0.0;
      const uint64_t cache_bytes =
          static_cast<uint64_t>(safe_gb * 1024.0 * 1024.0 * 1024.0);
      const bool split_active = (agnes_device2 >= 0 && agnes_device2 != agnes_device);
      if (agnes.load(agnes_model_path, "", agnes_device, cache_bytes, agnes_ctx, aerr,
                     agnes_device2, 32u, false, agnes_dflash2_path, agnes_kv_type)) {
        std::cout << "Native Agnes 3.1  : ready on GPU " << agnes_device
                  << (split_active ? ("+" + std::to_string(agnes_device2) + " Split 100% resident") : "")
                  << (agnes_dflash2_path.empty() ? "" : (" + DFlash2(drafts=" + std::to_string(agnes_drafts) + ")"))
                  << " (zero Strata, trunk+experts=" << (agnes.trunk_vram_bytes() / (1024.0 * 1024.0 * 1024.0))
                  << " GiB, cache_cap=" << (split_active ? 0.0 : agnes_cache_gb)
                  << " GiB, ctx=" << agnes_ctx
                  << ", kv=" << felsic::omni::agnes31_kv_type_name(agnes_kv_type) << ")\n";
      } else {
        std::cerr << "Warning: failed to load native Agnes model: " << aerr << "\n";
      }
    }
    felsic::omni::MmprojVisionEncoder agnes_vision;
    if (!agnes_mmproj_path.empty()) {
      std::string verr;
      if (agnes_vision.load(agnes_mmproj_path, verr)) {
        const auto& vc = agnes_vision.config();
        std::cout << "Agnes Vision      : ready (" << vc.projector_type
                  << ", " << vc.num_layers << "L, embed=" << vc.embed_dim
                  << ", proj=" << vc.projection_dim
                  << ", tensors=" << agnes_vision.tensor_count()
                  << ", size=" << (agnes_vision.file_size_bytes() / (1024.0 * 1024.0)) << " MiB)\n";
      } else {
        std::cerr << "Warning: failed to load Agnes mmproj: " << verr << "\n";
      }
    }
    felsic::omni::MiniCpmRunner minicpm;
    http_cfg.minicpm_max_seq_len = minicpm_ctx;
    http_cfg.minicpm_thinking = minicpm_thinking;
    if (!minicpm_model_path.empty()) {
      std::string merr;
      const double safe_mgb = (std::isfinite(minicpm_cache_gb) && minicpm_cache_gb > 0.0)
          ? std::min(minicpm_cache_gb, 1024.0)
          : 0.0;
      const uint64_t mcache_bytes =
          static_cast<uint64_t>(safe_mgb * 1024.0 * 1024.0 * 1024.0);
      felsic::omni::MiniCpmLoadOptions mopts;
      mopts.device_index = minicpm_device;
      mopts.secondary_device_index = minicpm_device2;
      mopts.split_layer = minicpm_split_layer;
      mopts.expert_cache_bytes = mcache_bytes;
      mopts.max_seq_len = minicpm_ctx;
      mopts.kv_type = minicpm_kv_type;
      mopts.enable_les_lru = minicpm_les_lru;
      if (minicpm.load(minicpm_model_path, mopts, merr)) {
        std::cout << "Native MiniCPM5.5 : ready on GPU " << minicpm_device;
        if (minicpm.is_split_mode()) {
          std::cout << "+" << minicpm.secondary_device_index()
                    << " (Split L=" << minicpm.split_layer()
                    << ", P2P=" << (minicpm.p2p_enabled() ? "yes" : "relay") << ")";
        }
        std::cout << " (40L Zero-GGML, trunk=" << (minicpm.trunk_vram_bytes() / (1024.0 * 1024.0 * 1024.0))
                  << " GiB, experts=" << (minicpm.expert_vram_bytes() / (1024.0 * 1024.0 * 1024.0))
                  << " GiB, resident=" << (minicpm.all_experts_resident() ? "100%" : "partial")
                  << ", les_lru=" << (minicpm.les_lru_enabled() ? "on" : "off")
                  << ", ctx=" << minicpm_ctx
                  << ", kv=" << felsic::omni::agnes31_kv_type_name(minicpm_kv_type) << ")\n";
      } else {
        std::cerr << "Warning: failed to load native MiniCPM-o 5.5 model: " << merr << "\n";
      }
    }
    // Only auto-attach Strata if caller did not configure native Felsic-only chat.
    if (!agnes.is_loaded() && !minicpm.is_loaded() && !strata.is_attached()) {
      strata.auto_attach_local();
    }
    felsic::EndpointRegistry endpoints;
    if (strata.is_attached()) {
      felsic::EndpointSpec ep;
      ep.id = "strata-local";
      ep.name = "Strata Endpoint";
      ep.url = strata.endpoint_url();
      ep.api_key = strata_cfg.api_key;
      ep.role = "primary";
      endpoints.upsert(ep);
    }
    for (const auto& [id, url] : cli_endpoints) {
      felsic::EndpointSpec ep;
      ep.id = id;
      ep.name = id;
      ep.url = url;
      ep.role = endpoints.empty() ? "primary" : "escalate";
      std::string ep_err;
      if (!endpoints.upsert(ep, &ep_err)) {
        std::cerr << "[felsicd] Ignoring --endpoint " << id << "=" << url
                  << " (" << ep_err << ")\n";
      }
    }
    std::thread probe_thread;
    if (!endpoints.empty()) {
      probe_thread = std::thread([&endpoints]() { endpoints.probe_all(); });
    }

    felsic::MediaEngine media(dm, sched, media_cfg);
    media.start();
    felsic::HttpServer server(dm, sched, strata, endpoints, media, http_cfg,
                              agnes.is_loaded() ? &agnes : nullptr,
                              minicpm.is_loaded() ? &minicpm : nullptr);
    g_server = &server;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
#endif
    const bool ok = server.run();
    g_server = nullptr;
    media.stop();
    if (probe_thread.joinable()) {
      probe_thread.join();
    }
    return ok ? 0 : 1;
  }

  return 0;
}
