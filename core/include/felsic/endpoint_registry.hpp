// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include "felsic/strata_bridge.hpp"

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace felsic {

struct EndpointSpec {
  std::string id;                      // e.g. "workstation-nemochonk", "strata-local"
  std::string name;                    // Friendly display name
  std::string url;                     // e.g. "http://192.168.1.50:8080"
  std::string kind = "remote_openai";  // "remote_openai" | "local_omni"
  std::string role = "primary";        // "primary" | "escalate" | "chat" | "omni"
  std::string default_model;           // Model ID to send (empty -> first discovered or "default")
  std::string api_key;                 // Optional Bearer token (never echoed in full in status JSON)
  bool supports_vision = true;
  int timeout_ms = 120000;

  // Live probe telemetry (updated by probe_endpoint)
  bool online = false;
  int64_t last_latency_ms = 0;
  std::string last_error;
  std::vector<std::string> discovered_models;
};

class EndpointRegistry {
public:
  EndpointRegistry() = default;

  // Records the daemon's own listen address so self-referencing endpoints are rejected.
  void set_self_listen(const std::string& host, uint16_t port);

  // Inserts or updates an endpoint by ID. Returns false if id or url is invalid.
  bool upsert(EndpointSpec spec, std::string* error_out = nullptr);

  // Removes an endpoint by ID.
  bool remove(const std::string& id);

  // Sets an existing endpoint's role to "primary" (demoting any previous primary to "chat").
  bool set_primary(const std::string& id);

  std::vector<EndpointSpec> list() const;
  std::optional<EndpointSpec> get(const std::string& id) const;

  // Resolves by explicit ID, or falls back to primary / first matching role / first endpoint.
  std::optional<EndpointSpec> resolve(const std::string& preferred_id = "",
                                      const std::string& preferred_role = "") const;

  bool empty() const;

  // Probes GET <url>/v1/models (with GET /health fallback), updates online/latency/discovered_models.
  bool probe(const std::string& id);
  void probe_all();

  // Sends POST <url>/v1/chat/completions to the specified (or resolved) endpoint.
  ProxyResponse chat_completion(const std::string& endpoint_id, const std::string& body_json) const;

  // Extracts assistant text content from an OpenAI-compatible chat/completions JSON response.
  static std::string extract_assistant_content(const std::string& response_json);

  // Extracts model IDs from an OpenAI-compatible GET /v1/models JSON payload.
  static std::vector<std::string> parse_models_list(const std::string& models_json);

  std::string to_json() const;
  static std::string spec_to_json(const EndpointSpec& ep);

private:
  static bool is_valid_id(const std::string& id);
  static bool parse_http_url(const std::string& url,
                             std::string& host,
                             uint16_t& port,
                             std::string& base_path);
  static ProxyResponse http_request(const std::string& url,
                                    const std::string& method,
                                    const std::string& sub_path,
                                    const std::string& body,
                                    const std::string& api_key,
                                    int timeout_ms);

  mutable std::mutex mu_;
  std::string self_host_;
  uint16_t self_port_ = 0;
  std::vector<EndpointSpec> endpoints_;
};

} // namespace felsic
