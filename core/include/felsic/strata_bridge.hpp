// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <string>

namespace felsic {

struct StrataBridgeConfig {
  std::string endpoint_url; // e.g. http://127.0.0.1:8080 when running an attached Strata server
  int timeout_ms = 120000;
};

struct ProxyResponse {
  bool ok = false;
  int http_status = 502;
  std::string content_type = "application/json";
  std::string body;
  std::string error;
};

class StrataBridge {
public:
  explicit StrataBridge(StrataBridgeConfig cfg = {});

  bool is_attached() const noexcept { return !cfg_.endpoint_url.empty(); }
  const std::string& endpoint_url() const noexcept { return cfg_.endpoint_url; }

  // Proxies POST /v1/chat/completions to the attached Strata HTTP server (forcing stream=false if absent).
  ProxyResponse forward_chat_completion(const std::string& body_json) const;

  // Returns status JSON describing the Strata LLM adapter.
  std::string status_json() const;

private:
  bool parse_endpoint(std::string& host, uint16_t& port, std::string& base_path) const;

  StrataBridgeConfig cfg_;
};

} // namespace felsic
