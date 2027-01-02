// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/device_manager.hpp"
#include "felsic/endpoint_registry.hpp"
#include "felsic/media_engine.hpp"
#include "felsic/omni/agnes31_runner.hpp"
#include "felsic/scheduler.hpp"
#include "felsic/strata_bridge.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

namespace felsic {

struct HttpServerConfig {
  std::string host = "127.0.0.1";
  uint16_t port = 8090;
  std::string logo_path = "assets/felsic-logo.png";
  std::string api_token; // Mandatory when host is non-loopback; protects all /v1/* endpoints.
  std::string duplex_ws_url;
  uint32_t agnes_dflash2_drafts = 5;
  uint32_t agnes_max_seq_len = 4096;
  // Lazy-load / auto-swap configuration (ZERO VRAM used at startup until first request).
  std::string agnes_model_path;
  std::string agnes_dflash2_path;
  double agnes_cache_gb = 6.0;
  int agnes_device = 0;
  int agnes_device2 = -1;
  uint32_t agnes_split_layer = 32;
  omni::Agnes31KvType agnes_kv_type = omni::Agnes31KvType::Q8_0;
  std::string omni_bin_path;
  std::string omni_model_path;
  int omni_port = 8080;
};

class HttpServer {
public:
  HttpServer(DeviceManager& dm,
             Scheduler& sched,
             StrataBridge& strata,
             EndpointRegistry& endpoints,
             MediaEngine& media,
             HttpServerConfig cfg,
             omni::Agnes31Runner* agnes = nullptr);
  ~HttpServer();

  // Blocks until stop() is called or a fatal listen error occurs.
  bool run();
  void stop();

  // Per-boot random CSRF token injected into / for loopback mutating duplex/endpoint routes.
  const std::string& csrf_token() const { return csrf_token_; }

  // Actual bound TCP port (useful when cfg.port == 0 requests an ephemeral port).
  uint16_t bound_port() const { return bound_port_.load(std::memory_order_acquire); }

private:
  struct HttpResponse {
    int status = 200;
    std::string status_text = "OK";
    std::string content_type = "application/json";
    std::string body;
  };

  HttpResponse handle_request(const std::string& method,
                              const std::string& path,
                              const std::string& body,
                              const std::string& auth_header,
                              bool csrf_ok,
                              bool forwarded_hop);

  bool try_stream_agnes_chat(intptr_t client_sock,
                             const std::string& body,
                             const std::string& auth_header,
                             const std::string& allowed_origin);

  bool ensure_agnes_loaded(std::string& out_error);
  bool unload_agnes();
  bool ensure_omni_running(int port, std::string& out_error);
  bool stop_omni();
  bool is_omni_managed_running() const;

  DeviceManager& dm_;
  Scheduler& sched_;
  StrataBridge& strata_;
  EndpointRegistry& endpoints_;
  MediaEngine& media_;
  omni::Agnes31Runner* agnes_ = nullptr;
  std::mutex agnes_mu_;
  std::mutex swap_mu_; // Serializes ensure_agnes_loaded() and ensure_omni_running() (acquired before agnes_mu_/omni_mu_).
  mutable std::mutex omni_mu_;
  intptr_t omni_proc_ = 0; // HANDLE on Windows, pid_t on POSIX
  intptr_t omni_job_ = 0;  // Windows Job Object HANDLE (KILL_ON_JOB_CLOSE)
#ifndef _WIN32
  std::mutex spawner_mu_;
  std::condition_variable spawner_cv_;
  std::thread spawner_thread_;
  bool spawner_stop_ = false;
  bool spawner_req_ = false;
  bool spawner_done_ = false;
  bool spawner_multi_gpu_ = false;
  int spawner_port_ = 8080;
  intptr_t spawner_result_pid_ = -1;
  intptr_t spawn_omni_posix(int port, bool multi_gpu);
#endif
  HttpServerConfig cfg_;
  std::string csrf_token_;
  mutable std::mutex duplex_mu_;
  std::string duplex_ws_url_;
  std::atomic<bool> running_{false};
  std::atomic<int> active_handlers_{0};
  std::atomic<intptr_t> listen_fd_{-1};
  std::atomic<uint16_t> bound_port_{0};
};

} // namespace felsic
