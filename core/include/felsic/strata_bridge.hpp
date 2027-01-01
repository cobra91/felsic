// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>

namespace felsic {

struct StrataBridgeConfig {
  std::string endpoint_url; // e.g. http://127.0.0.1:8080 when running an attached Strata server
  std::string api_key;      // Optional Bearer token (never exposed in status_json)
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
  ~StrataBridge();

  StrataBridge(const StrataBridge&) = delete;
  StrataBridge& operator=(const StrataBridge&) = delete;

  bool is_attached() const;
  std::string endpoint_url() const;
  std::string api_key() const;
  bool set_endpoint_url(const std::string& url);

  // Returns true only when url is http:// with an exact IPv4 loopback host (127.0.0.1, localhost)
  // and no control characters, whitespace, or backslashes.
  static bool is_loopback_url(const std::string& url);

  // Checks if a local HTTP endpoint accepts TCP connections within timeout_ms.
  static bool probe_endpoint(const std::string& url, int timeout_ms = 500);

  // Searches common OS locations for an installed Strata server executable.
  static std::string discover_binary();

  // Official release URL for beginner install prompt.
  static constexpr const char* kInstallUrl = "https://github.com/cobra91/Strata-DualGPU/releases";

  // Proxies POST /v1/chat/completions to the attached Strata HTTP server (forcing stream=false if absent).
  ProxyResponse forward_chat_completion(const std::string& body_json) const;

  // Streams POST /v1/chat/completions (SSE) chunk-by-chunk to avoid proxy timeouts (e.g. Cloudflare 524).
  // on_chunk receives decoded body bytes; returning false aborts streaming cleanly.
  bool forward_chat_completion_stream(const std::string& body_json,
                                      const std::function<bool(int status, const std::string& content_type)>& on_headers,
                                      const std::function<bool(const char* data, size_t len)>& on_chunk,
                                      int& out_status,
                                      std::string& out_error) const;

  // Proxies GET /v1/models to the attached Strata HTTP server so the UI can list available chat models.
  ProxyResponse forward_get_models() const;

  // Returns status JSON describing the Strata LLM adapter and local discovery state.
  std::string status_json() const;

  // Probes common local ports and attaches the first responsive Strata endpoint.
  bool auto_attach_local();

  // Launches an installed Strata profile JSON (validated strictly against
  // discover_install_profiles()) as a managed local loopback child process.
  bool launch_profile(const std::string& profile_id, int gpu_index, std::string& error);
  void stop_managed_server();
  std::string active_profile_id() const;

private:
  static bool parse_endpoint_str(const std::string& url_in, std::string& host, uint16_t& port, std::string& base_path);
  bool parse_endpoint(std::string& host, uint16_t& port, std::string& base_path) const;
  void stop_managed_server_locked();

  mutable std::mutex mutex_;
  StrataBridgeConfig cfg_;
  std::string active_profile_id_;
  std::string managed_endpoint_;
  void* child_handle_ = nullptr; // HANDLE on Windows
  int child_pid_ = -1;           // pid_t on POSIX
};

} // namespace felsic
