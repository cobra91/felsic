// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/device_manager.hpp"
#include "felsic/json_utils.hpp"
#include "felsic/omni/config.hpp"
#include "felsic/omni/gguf_reader.hpp"
#include "felsic/scheduler.hpp"
#include "felsic/strata_bridge.hpp"
#include "felsic_kernels/omni_les.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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
      const auto& d0 = dm.devices()[0];
      const auto& d1 = dm.devices()[1];
      const bool d0_idle_room =
          d0.leased_vram_bytes == 0 && d0.total_vram_bytes > 0 &&
          d0.free_vram_bytes >= (d0.total_vram_bytes * 75ULL) / 100ULL &&
          (d0.free_vram_bytes >= d1.free_vram_bytes || d1.free_vram_bytes - d0.free_vram_bytes <= (1ULL << 30));
      // Idle primary GPU takes Image/Video when it has room; otherwise falls back to GPU 1.
      EXPECT(img_cross.gpu_index == (d0_idle_room ? d0.index : d1.index));
      // When GPU 0 holds a lease (e.g. LLM active), Image/Video always routes to GPU 1 in parallel.
      const auto llm_lease = dm.acquire_lease(dev0.index, "sim-llm", tiny);
      EXPECT(llm_lease.ok);
      const auto img_busy = sched.submit({0, felsic::JobKind::Image, "klein-9b", "{}"});
      EXPECT(img_busy.status == felsic::JobStatus::Queued);
      EXPECT(img_busy.gpu_index == d1.index);
      EXPECT(dm.release_lease(llm_lease.lease_id));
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

  // Strict loopback allow-list (anti-SSRF / anti-prefix-bypass)
  EXPECT(felsic::StrataBridge::is_loopback_url("http://127.0.0.1:8080"));
  EXPECT(felsic::StrataBridge::is_loopback_url("http://localhost:8080/v1"));
  EXPECT(!felsic::StrataBridge::is_loopback_url("http://127.0.0.1.evil.com:8080"));
  EXPECT(!felsic::StrataBridge::is_loopback_url("http://localhost.attacker.tld:8080"));
  EXPECT(!felsic::StrataBridge::is_loopback_url("https://127.0.0.1:8080"));
  EXPECT(!felsic::StrataBridge::is_loopback_url("http://[::1]:8080"));

  // CRLF / control-char / backslash injection rejection in set_endpoint_url()
  EXPECT(!bridge.set_endpoint_url("http://127.0.0.1:8080/ HTTP/1.1\r\nX-Injected: 1"));
  EXPECT(!bridge.set_endpoint_url("http://127.0.0.1:8080\\path"));
  EXPECT(!bridge.set_endpoint_url("http://127.0.0.1:8080\n"));
  EXPECT(!bridge.is_attached());
  EXPECT(bridge.set_endpoint_url("http://127.0.0.1:8080/"));
  EXPECT(bridge.endpoint_url() == "http://127.0.0.1:8080");
}

void test_omni_config_and_les_planner() {
  using C = felsic::omni::MiniCpmO55Config;
  uint32_t full_count = 0;
  uint32_t lin_count = 0;
  for (uint32_t i = 0; i < C::kNumLayers; ++i) {
    if (C::is_full_attention_layer(i)) ++full_count;
    else ++lin_count;
  }
  EXPECT(full_count == C::kNumFullAttnLayers);
  EXPECT(lin_count == C::kNumLinearAttnLayers);
  EXPECT(C::kMropeSection0 + C::kMropeSection1 + C::kMropeSection2 == 32);

  // 32 GiB Split mode with Q4_K_M (~19.71 GiB) + all sidecars (~3.26 GiB): fits fully in VRAM
  const auto split_plan = felsic::kernels::compute_les_placement_plan({
      32ULL * 1024ULL * 1024ULL * 1024ULL,
      1ULL * 1024ULL * 1024ULL * 1024ULL,
      3ULL * 1024ULL * 1024ULL * 1024ULL,
      C::kAllSidecarsBytes,
      C::kQ4KMBytes,
      C::kNumLayers,
      C::kNumExperts
  });
  EXPECT(split_plan.fits_fully_in_vram);
  EXPECT(split_plan.resident_experts_per_layer == C::kNumExperts);
  EXPECT(split_plan.streamed_experts_per_layer == 0);

  // 16 GiB single-GPU Cross mode with mix_q3gud_im (~14.44 GiB) + all sidecars: partial offload
  const auto cross_plan = felsic::kernels::compute_les_placement_plan({
      16ULL * 1024ULL * 1024ULL * 1024ULL,
      1ULL * 1024ULL * 1024ULL * 1024ULL,
      1536ULL * 1024ULL * 1024ULL,
      C::kAllSidecarsBytes,
      C::kMixQ3Bytes,
      C::kNumLayers,
      C::kNumExperts
  });
  EXPECT(!cross_plan.fits_fully_in_vram);
  EXPECT(cross_plan.resident_experts_per_layer > 0);
  EXPECT(cross_plan.resident_experts_per_layer + cross_plan.streamed_experts_per_layer == C::kNumExperts);
  EXPECT(cross_plan.expert_ram_offload_bytes > 0);
}

void test_gguf_reader_synthetic() {
  const auto tmp_path = std::filesystem::temp_directory_path() / "felsic_test_header.gguf";
  {
    std::ofstream f(tmp_path, std::ios::binary);
    const uint32_t magic = 0x46554747u; // "GGUF"
    const uint32_t version = 3;
    const uint64_t tensor_count = 1;
    const uint64_t kv_count = 1;
    f.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    f.write(reinterpret_cast<const char*>(&version), sizeof(version));
    f.write(reinterpret_cast<const char*>(&tensor_count), sizeof(tensor_count));
    f.write(reinterpret_cast<const char*>(&kv_count), sizeof(kv_count));

    // KV: general.architecture = "qwen3_5_moe_text"
    const std::string key = "general.architecture";
    const uint64_t klen = key.size();
    const uint32_t vtype = 8; // GGUF_TYPE_STRING
    const std::string val = "qwen3_5_moe_text";
    const uint64_t vlen = val.size();
    f.write(reinterpret_cast<const char*>(&klen), sizeof(klen));
    f.write(key.data(), static_cast<std::streamsize>(klen));
    f.write(reinterpret_cast<const char*>(&vtype), sizeof(vtype));
    f.write(reinterpret_cast<const char*>(&vlen), sizeof(vlen));
    f.write(val.data(), static_cast<std::streamsize>(vlen));

    // Tensor 0: blk.0.attn_q.weight [2048, 256] type=0 offset=0
    const std::string tname = "blk.0.attn_q.weight";
    const uint64_t tlen = tname.size();
    const uint32_t ndims = 2;
    const uint64_t d0 = 2048;
    const uint64_t d1 = 256;
    const uint32_t gtype = 0;
    const uint64_t offset = 0;
    f.write(reinterpret_cast<const char*>(&tlen), sizeof(tlen));
    f.write(tname.data(), static_cast<std::streamsize>(tlen));
    f.write(reinterpret_cast<const char*>(&ndims), sizeof(ndims));
    f.write(reinterpret_cast<const char*>(&d0), sizeof(d0));
    f.write(reinterpret_cast<const char*>(&d1), sizeof(d1));
    f.write(reinterpret_cast<const char*>(&gtype), sizeof(gtype));
    f.write(reinterpret_cast<const char*>(&offset), sizeof(offset));
  }

  const auto summary = felsic::omni::inspect_gguf_header(tmp_path.string(), true);
  std::error_code ec;
  std::filesystem::remove(tmp_path, ec);

  EXPECT(summary.ok);
  EXPECT(summary.version == 3);
  EXPECT(summary.architecture == "qwen3_5_moe_text");
  EXPECT(summary.tensors.size() == 1);
  EXPECT(summary.tensors[0].name == "blk.0.attn_q.weight");
  EXPECT(summary.tensors[0].dims.size() == 2 && summary.tensors[0].dims[0] == 2048 && summary.tensors[0].dims[1] == 256);

  const auto missing = felsic::omni::inspect_gguf_header("Z:/definitely/missing.gguf");
  EXPECT(!missing.ok);
  EXPECT(missing.error == "file_open_failed");
}

} // namespace

int main() {
  test_json_utils();
  test_device_manager_and_scheduler();
  test_strata_bridge_unattached();
  test_omni_config_and_les_planner();
  test_gguf_reader_synthetic();

  if (g_failures == 0) {
    std::cout << "[PASS] All Felsic core tests passed.\n";
    return EXIT_SUCCESS;
  }
  std::cerr << "[FAIL] " << g_failures << " test assertion(s) failed.\n";
  return EXIT_FAILURE;
}
