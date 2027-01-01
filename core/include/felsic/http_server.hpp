// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/device_manager.hpp"
#include "felsic/media_engine.hpp"
#include "felsic/omni/agnes31_runner.hpp"
#include "felsic/scheduler.hpp"
#include "felsic/strata_bridge.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

namespace felsic {

struct HttpServerConfig {
  std::string host = "127.0.0.1";
  uint16_t port = 8090;
  std::string logo_path = "assets/felsic-logo.png";
  std::string api_token; // Mandatory when host is non-loopback; protects all /v1/* endpoints.
};

class HttpServer {
public:
  HttpServer(DeviceManager& dm,
             Scheduler& sched,
             StrataBridge& strata,
             MediaEngine& media,
             HttpServerConfig cfg,
             omni::Agnes31Runner* agnes = nullptr);
  ~HttpServer();

  // Blocks until stop() is called or a fatal listen error occurs.
  bool run();
  void stop();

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
                              const std::string& auth_header);

  DeviceManager& dm_;
  Scheduler& sched_;
  StrataBridge& strata_;
  MediaEngine& media_;
  omni::Agnes31Runner* agnes_ = nullptr;
  std::mutex agnes_mu_;
  HttpServerConfig cfg_;
  std::atomic<bool> running_{false};
  intptr_t listen_fd_ = -1;
};

} // namespace felsic
