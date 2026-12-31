// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/strata_bridge.hpp"

#include <sstream>

namespace felsic {

std::string StrataBridge::status_json() const {
  std::ostringstream os;
  os << "{\"backend\":\"strata\",\"license\":\"MIT\",\"attached\":"
     << (is_attached() ? "true" : "false")
     << ",\"endpoint\":\"" << cfg_.endpoint_url << "\"}";
  return os.str();
}

} // namespace felsic
