// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <string>

namespace felsic {

struct StrataBridgeConfig {
  std::string endpoint_url; // e.g. http://127.0.0.1:8080 when running an attached Strata instance
};

class StrataBridge {
public:
  explicit StrataBridge(StrataBridgeConfig cfg = {}) : cfg_(std::move(cfg)) {}

  bool is_attached() const noexcept { return !cfg_.endpoint_url.empty(); }
  const std::string& endpoint_url() const noexcept { return cfg_.endpoint_url; }

  // Returns status JSON describing the Strata LLM adapter.
  std::string status_json() const;

private:
  StrataBridgeConfig cfg_;
};

} // namespace felsic
