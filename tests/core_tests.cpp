// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/device_manager.hpp"
#include "felsic/json_utils.hpp"
#include "felsic/scheduler.hpp"
#include "felsic/strata_bridge.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

int g_failures = 0;

void expect(bool cond, const char* expr, int line) {
  if (!cond) {
    std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
    ++g_failures;
  }
}

#define EXPECT(cond) expect((cond), #cond, __LINE__)

void test_json_utils() {
  const std::string body = R"({"mode":"cross","prompt":"hello \"world\"\nline2","width":768,"cfg_scale":1.5,"seed":-1})";
  EXPECT(felsic::json::get_string(body, "mode") == "cross");
  EXPECT(felsic::json::get_string(body, "prompt") == "hello \"world\"\nline2");
  EXPECT(felsic::json::get_int(body, "width") == 768);
  EXPECT(felsic::json::get_int(body, "seed") == -1);
  EXPECT(felsic::json::get_double(body, "cfg_scale") > 1.49 && felsic::json::get_double(body, "cfg_scale") < 1.51);
  EXPECT(felsic::json::get_string(body, "missing", "fallback") == "fallback");
  EXPECT(felsic::json::escape("a\"b\\c\nd") == "a\\\"b\\\\c\\nd");
}

void test_device_manager_and_scheduler() {
  felsic::DeviceManager dm;
  const bool has_cuda = dm.probe();

  // Mode transitions
  dm.set_mode(felsic::ExecutionMode::Cross);
  EXPECT(dm.mode() == felsic::ExecutionMode::Cross);
  dm.set_mode(felsic::ExecutionMode::Split);
  EXPECT(dm.mode() == felsic::ExecutionMode::Split);
  dm.set_mode(felsic::ExecutionMode::Cross);

  if (has_cuda && !dm.devices().empty()) {
    const auto dev0 = dm.devices()[0];
    const uint64_t tiny = 64ULL * 1024ULL * 1024ULL;
    const auto l1 = dm.acquire_lease(dev0.index, "test-owner", tiny);
    EXPECT(l1.ok);
    EXPECT(dm.active_leases().size() == 1);
    EXPECT(dm.devices()[0].leased_vram_bytes == tiny);

    // Over-budget lease must fail
    const auto l_huge = dm.acquire_lease(dev0.index, "too-big", dev0.total_vram_bytes + tiny);
    EXPECT(!l_huge.ok);
    EXPECT(l_huge.error == "insufficient_vram_budget");

    EXPECT(dm.release_lease(l1.lease_id));
    EXPECT(dm.active_leases().empty());
    EXPECT(dm.devices()[0].leased_vram_bytes == 0);
    EXPECT(!dm.release_lease(999999));

    felsic::Scheduler sched(dm);
    const auto img_cross = sched.submit({0, felsic::JobKind::Image, "klein-9b", "{}"});
    EXPECT(img_cross.status == felsic::JobStatus::Queued);
    if (dm.devices().size() >= 2) {
      EXPECT(img_cross.gpu_index == dm.devices()[1].index);
      dm.set_mode(felsic::ExecutionMode::Split);
      const auto img_split = sched.submit({0, felsic::JobKind::Image, "klein-9b", "{}"});
      EXPECT(img_split.status == felsic::JobStatus::Rejected);
      EXPECT(img_split.message == "split_mode_active_switch_to_cross_required");
    }

    EXPECT(sched.update_job(img_cross.id, felsic::JobStatus::Completed, "ok", "test.png", 123));
    const auto fetched = sched.get_job(img_cross.id);
    EXPECT(fetched.has_value());
    EXPECT(fetched->status == felsic::JobStatus::Completed);
    EXPECT(fetched->elapsed_ms == 123);
    EXPECT(fetched->output_file == "test.png");
  }
}

void test_strata_bridge_unattached() {
  felsic::StrataBridge bridge;
  EXPECT(!bridge.is_attached());
  const auto px = bridge.forward_chat_completion("{}");
  EXPECT(!px.ok);
  EXPECT(px.http_status == 503);
}

} // namespace

int main() {
  test_json_utils();
  test_device_manager_and_scheduler();
  test_strata_bridge_unattached();

  if (g_failures == 0) {
    std::cout << "[PASS] All Felsic core tests passed.\n";
    return EXIT_SUCCESS;
  }
  std::cerr << "[FAIL] " << g_failures << " test assertion(s) failed.\n";
  return EXIT_FAILURE;
}
