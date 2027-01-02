// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/device_manager.hpp"
#include "felsic/endpoint_registry.hpp"
#include "felsic/http_server.hpp"
#include "felsic/json_utils.hpp"
#include "felsic/media_engine.hpp"
#include "felsic/omni/config.hpp"
#include "felsic/omni/gguf_reader.hpp"
#include "felsic/omni/minicpm_loader.hpp"
#include "felsic/omni/minicpm_tokenizer.hpp"
#include "felsic/scheduler.hpp"
#include "felsic/strata_bridge.hpp"
#include "felsic_kernels/omni_les.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <winsock2.h>
  #include <ws2tcpip.h>
  using test_sock_t = SOCKET;
  static constexpr test_sock_t kTestBadSock = INVALID_SOCKET;
  static void test_close_sock(test_sock_t s) { closesocket(s); }
#else
  #include <arpa/inet.h>
  #include <netinet/in.h>
  #include <sys/socket.h>
  #include <unistd.h>
  using test_sock_t = int;
  static constexpr test_sock_t kTestBadSock = -1;
  static void test_close_sock(test_sock_t s) { close(s); }
#endif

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
    const auto devs = dm.devices();
    if (devs.size() >= 2) {
      const auto& d0 = devs[0];
      const auto& d1 = devs[1];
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

class MiniLoopbackServer {
public:
  using Handler = std::function<std::string(const std::string& method,
                                            const std::string& path,
                                            const std::string& body)>;

  explicit MiniLoopbackServer(Handler handler) : handler_(std::move(handler)) {
#ifdef _WIN32
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    ls_ = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    int opt = 1;
#ifdef _WIN32
    setsockopt(ls_, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
    setsockopt(ls_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    bind(ls_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    listen(ls_, 8);

    sockaddr_in bound{};
#ifdef _WIN32
    int blen = sizeof(bound);
#else
    socklen_t blen = sizeof(bound);
#endif
    getsockname(ls_, reinterpret_cast<sockaddr*>(&bound), &blen);
    port_ = ntohs(bound.sin_port);

    running_.store(true);
    worker_ = std::thread([this]() { serve_loop(); });
  }

  ~MiniLoopbackServer() {
    running_.store(false);
    if (ls_ != kTestBadSock) {
      test_sock_t wake = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
      if (wake != kTestBadSock) {
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port_);
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        connect(wake, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
        test_close_sock(wake);
      }
      test_close_sock(ls_);
      ls_ = kTestBadSock;
    }
    if (worker_.joinable()) worker_.join();
  }

  std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }

private:
  void serve_loop() {
    while (running_.load()) {
      sockaddr_in ca{};
#ifdef _WIN32
      int clen = sizeof(ca);
#else
      socklen_t clen = sizeof(ca);
#endif
      test_sock_t cs = accept(ls_, reinterpret_cast<sockaddr*>(&ca), &clen);
      if (cs == kTestBadSock) break;
      if (!running_.load()) {
        test_close_sock(cs);
        break;
      }

      std::string raw;
      char buf[4096];
      size_t header_end = std::string::npos;
      size_t content_len = 0;
      while (raw.size() < 4 * 1024 * 1024) {
#ifdef _WIN32
        const int n = recv(cs, buf, sizeof(buf), 0);
#else
        const ssize_t n = recv(cs, buf, sizeof(buf), 0);
#endif
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (header_end == std::string::npos) {
          header_end = raw.find("\r\n\r\n");
          if (header_end != std::string::npos) {
            const std::string hdr = raw.substr(0, header_end);
            const size_t cl_pos = hdr.find("Content-Length:");
            if (cl_pos != std::string::npos) {
              content_len = static_cast<size_t>(std::strtoull(hdr.c_str() + cl_pos + 15, nullptr, 10));
            }
          }
        }
        if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_len) break;
      }

      if (header_end != std::string::npos) {
        const size_t eol = raw.find("\r\n");
        std::istringstream rl(raw.substr(0, eol));
        std::string method, path;
        rl >> method >> path;
        const std::string body = raw.substr(header_end + 4, content_len);
        const std::string resp_body = handler_(method, path, body);
        std::ostringstream wire;
        wire << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
             << resp_body.size() << "\r\nConnection: close\r\n\r\n" << resp_body;
        const std::string s = wire.str();
        send(cs, s.data(), static_cast<int>(s.size()), 0);
      }
      test_close_sock(cs);
    }
  }

  Handler handler_;
  test_sock_t ls_ = kTestBadSock;
  uint16_t port_ = 0;
  std::atomic<bool> running_{false};
  std::thread worker_;
};

std::string raw_http_call(uint16_t port,
                          const std::string& method,
                          const std::string& path,
                          const std::string& body = "",
                          const std::string& extra_headers = "",
                          const std::string& host_override = "") {
  test_sock_t s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (s == kTestBadSock) return "";
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    test_close_sock(s);
    return "";
  }
  const std::string host_hdr = host_override.empty() ? ("127.0.0.1:" + std::to_string(port)) : host_override;
  std::ostringstream req;
  req << method << " " << path << " HTTP/1.1\r\n"
      << "Host: " << host_hdr << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << extra_headers
      << "Connection: close\r\n\r\n"
      << body;
  const std::string wire = req.str();
  send(s, wire.data(), static_cast<int>(wire.size()), 0);

  std::string out;
  char buf[4096];
  for (;;) {
#ifdef _WIN32
    const int n = recv(s, buf, sizeof(buf), 0);
#else
    const ssize_t n = recv(s, buf, sizeof(buf), 0);
#endif
    if (n <= 0) break;
    out.append(buf, static_cast<size_t>(n));
  }
  test_close_sock(s);
  return out;
}

void test_endpoint_registry_and_http_routes() {
  felsic::EndpointRegistry reg;
  std::string err;
  EXPECT(!reg.upsert({"bad id!", "Bad", "http://127.0.0.1:8080"}, &err));
  EXPECT(err == "invalid_endpoint_id");
  EXPECT(!reg.upsert({"good-id", "Good", "https://unsupported"}, &err));
  EXPECT(err == "invalid_endpoint_url");
  EXPECT(!reg.upsert({"crlf-url", "Bad", "http://127.0.0.1:8080/v1\r\nX-Inject: 1"}, &err));
  EXPECT(err == "invalid_endpoint_url");
  EXPECT(!reg.upsert({"bad-port", "Bad", "http://127.0.0.1:80abc"}, &err));
  EXPECT(err == "invalid_endpoint_url");
  felsic::EndpointSpec bad_key_ep{"bad-key", "Bad", "http://127.0.0.1:8080", "remote_openai", "chat"};
  bad_key_ep.api_key = "secret\r\nEvil: 1";
  EXPECT(!reg.upsert(bad_key_ep, &err));
  EXPECT(err == "invalid_api_key");

  // SSRF guard: link-local metadata IP must be blocked (403)
  EXPECT(reg.upsert({"ssrf-meta", "Meta", "http://169.254.169.254:80", "remote_openai", "chat"}));
  const auto ssrf_px = reg.chat_completion("ssrf-meta", R"({"messages":[{"role":"user","content":"hi"}]})");
  EXPECT(!ssrf_px.ok && ssrf_px.http_status == 403 && ssrf_px.error == "endpoint_ip_blocked");
  EXPECT(reg.remove("ssrf-meta"));

  EXPECT(reg.upsert({"ep-a", "A", "http://127.0.0.1:19991", "remote_openai", "primary"}));
  EXPECT(reg.upsert({"ep-b", "B", "http://127.0.0.1:19992", "remote_openai", "escalate"}));
  EXPECT(!reg.resolve("does-not-exist", "primary").has_value());
  EXPECT(reg.set_primary("ep-b"));
  EXPECT(reg.get("ep-b")->role == "primary");
  EXPECT(reg.get("ep-a")->role == "chat");
  EXPECT(reg.remove("ep-a"));
  EXPECT(!reg.get("ep-a").has_value());

  std::atomic<bool> saw_image_url{false};
  MiniLoopbackServer mock_llm([&](const std::string& method, const std::string& path, const std::string& body) -> std::string {
    if (method == "GET" && path == "/v1/models") {
      return R"({"object":"list","data":[{"id":"qwen4-workstation"},{"id":"minicpm-o-5.5"}]})";
    }
    if (body.find("data:image/jpeg;base64,") != std::string::npos) {
      saw_image_url.store(true);
    }
    return R"({"choices":[{"message":{"content":"Vision chat OK"}}]})";
  });

  felsic::EndpointSpec ws_ep;
  ws_ep.id = "ws-qwen4";
  ws_ep.name = "Workstation Qwen4";
  ws_ep.url = mock_llm.url();
  ws_ep.role = "primary";
  ws_ep.supports_vision = true;
  EXPECT(reg.upsert(ws_ep));
  EXPECT(reg.probe("ws-qwen4"));

  const auto ws_saved = reg.get("ws-qwen4");
  EXPECT(ws_saved.has_value() && ws_saved->online);
  EXPECT(ws_saved->discovered_models.size() == 2);
  EXPECT(ws_saved->default_model == "qwen4-workstation");

  const auto px = reg.chat_completion(
      "ws-qwen4",
      R"({"model":"qwen4-workstation","messages":[{"role":"user","content":[{"type":"text","text":"Describe"},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,/9j/4AAQ"}}]}]})");
  EXPECT(px.ok && px.http_status == 200);
  EXPECT(saw_image_url.load());
  EXPECT(px.body.find("Vision chat OK") != std::string::npos);

  // End-to-end HttpServer route test on OS-assigned ephemeral port (loopback CSRF mode)
  felsic::DeviceManager dm;
  felsic::Scheduler sched(dm);
  felsic::StrataBridge strata;
  felsic::EndpointRegistry http_eps;
  felsic::MediaEngine media(dm, sched, {});
  felsic::HttpServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.duplex_ws_url = "ws://127.0.0.1:8080/backend";
  felsic::HttpServer srv(dm, sched, strata, http_eps, media, cfg);

  std::thread srv_thr([&]() { srv.run(); });
  uint16_t test_port = 0;
  for (int i = 0; i < 80; ++i) {
    test_port = srv.bound_port();
    if (test_port != 0) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT(test_port != 0);
  std::string health;
  for (int i = 0; i < 40; ++i) {
    health = raw_http_call(test_port, "GET", "/health");
    if (!health.empty()) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  EXPECT(health.find("200 OK") != std::string::npos);
  EXPECT(health.find("X-Felsic-Attribution:") != std::string::npos);

  const std::string tok_hdr = "X-Felsic-Token: " + srv.csrf_token() + "\r\n";

  const std::string root = raw_http_call(test_port, "GET", "/");
  EXPECT(root.find("200 OK") != std::string::npos);
  EXPECT(root.find("name=\"felsic-token\" content=\"" + srv.csrf_token() + "\"") != std::string::npos);

  const std::string manifest = raw_http_call(test_port, "GET", "/manifest.json");
  EXPECT(manifest.find("200 OK") != std::string::npos && manifest.find("Felsic Studio") != std::string::npos);

  const std::string cat = raw_http_call(test_port, "GET", "/v1/catalog");
  EXPECT(cat.find("200 OK") != std::string::npos && cat.find("klein-9b") != std::string::npos);

  // Verify DNS-rebinding Host block, cross-port CORS block, and missing-token 401
  const std::string bad_host = raw_http_call(
      test_port, "GET", "/health", "", "", "rebind.evil.test:" + std::to_string(test_port));
  EXPECT(bad_host.find("403 Forbidden") != std::string::npos);
  const std::string bad_cors = raw_http_call(test_port, "GET", "/health", "", "Origin: http://localhost:3000\r\n");
  EXPECT(bad_cors.find("403 Forbidden") != std::string::npos);
  const std::string tauri_cors = raw_http_call(test_port, "GET", "/health", "", "Origin: http://tauri.localhost\r\n");
  EXPECT(tauri_cors.find("200 OK") != std::string::npos);

  const std::string unauth_ep = raw_http_call(
      test_port, "POST", "/v1/endpoints",
      R"({"id":"unauth-test","name":"Bad","url":"http://127.0.0.1:19999","role":"primary","probe":false})");
  EXPECT(unauth_ep.find("401 Unauthorized") != std::string::npos);

  // Verify self-referencing endpoint and proxy loop header are both rejected
  const std::string self_ep = raw_http_call(
      test_port, "POST", "/v1/endpoints",
      std::string(R"({"id":"self-loop","name":"Self","url":"http://127.0.0.1:)") +
          std::to_string(test_port) + R"(","role":"chat","probe":false})",
      tok_hdr);
  EXPECT(self_ep.find("400 Bad Request") != std::string::npos &&
         self_ep.find("self_endpoint_rejected") != std::string::npos);

  const std::string loop_req = raw_http_call(
      test_port, "POST", "/v1/chat/completions",
      R"({"model":"strata-llm","messages":[{"role":"user","content":"hi"}]})",
      tok_hdr + "X-Felsic-Forwarded: 1\r\n");
  EXPECT(loop_req.find("508 Loop Detected") != std::string::npos);

  const std::string dcfg1 = raw_http_call(test_port, "GET", "/v1/duplex/config");
  EXPECT(dcfg1.find("ws://127.0.0.1:8080/backend") != std::string::npos);
  const std::string dcfg2 = raw_http_call(test_port, "POST", "/v1/duplex/config",
                                          R"({"ws_url":"ws://192.168.1.42:8080/backend"})", tok_hdr);
  EXPECT(dcfg2.find("ws://192.168.1.42:8080/backend") != std::string::npos);
  const std::string dcfg_bad = raw_http_call(test_port, "POST", "/v1/duplex/config",
                                             R"({"ws_url":"http://evil.example/backend"})", tok_hdr);
  EXPECT(dcfg_bad.find("400 Bad Request") != std::string::npos);

  // Verify multi-turn chat /image cross-call inspects ONLY the last user message
  const std::string mt_normal = raw_http_call(
      test_port, "POST", "/v1/chat/completions",
      R"({"model":"strata-llm","messages":[{"role":"user","content":"/image a cat"},{"role":"assistant","content":"ok"},{"role":"user","content":"normal question"}]})",
      tok_hdr);
  EXPECT(mt_normal.find("chatcmpl-crosscall-") == std::string::npos);
  const std::string mt_cmd = raw_http_call(
      test_port, "POST", "/v1/chat/completions",
      R"({"model":"strata-llm","messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"hi"},{"role":"user","content":"/image a dog"}]})",
      tok_hdr);
  EXPECT(mt_cmd.find("chatcmpl-crosscall-") != std::string::npos);

  const std::string ep_add = raw_http_call(
      test_port, "POST", "/v1/endpoints",
      R"({"id":"ws-test","name":"WS","url":"http://127.0.0.1:19999","role":"primary","probe":false})", tok_hdr);
  EXPECT(ep_add.find("200 OK") != std::string::npos && ep_add.find("\"ws-test\"") != std::string::npos);
  const std::string ep_del = raw_http_call(test_port, "DELETE", "/v1/endpoints/ws-test", "", tok_hdr);
  EXPECT(ep_del.find("200 OK") != std::string::npos && ep_del.find("\"ws-test\"") == std::string::npos);

  srv.stop();
  if (srv_thr.joinable()) srv_thr.join();

  // Verify Bearer token auth mode (#33 v1) protects /v1/endpoints & /v1/duplex/config cleanly
  felsic::HttpServerConfig bcfg;
  bcfg.host = "127.0.0.1";
  bcfg.port = 0;
  bcfg.api_token = "test-bearer-secret";
  bcfg.duplex_ws_url = "ws://192.168.1.42:8080/backend";
  felsic::HttpServer bsrv(dm, sched, strata, http_eps, media, bcfg);
  std::thread bsrv_thr([&]() { bsrv.run(); });
  uint16_t bearer_port = 0;
  for (int i = 0; i < 80; ++i) {
    bearer_port = bsrv.bound_port();
    if (bearer_port != 0) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT(bearer_port != 0);
  std::string bhealth;
  for (int i = 0; i < 40; ++i) {
    bhealth = raw_http_call(bearer_port, "GET", "/health");
    if (!bhealth.empty()) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  EXPECT(bhealth.find("\"auth_required\":true") != std::string::npos);
  EXPECT(raw_http_call(bearer_port, "GET", "/v1/duplex/config").find("401 Unauthorized") != std::string::npos);
  const std::string bhdr = "Authorization: Bearer test-bearer-secret\r\n";
  EXPECT(raw_http_call(bearer_port, "GET", "/v1/duplex/config", "", bhdr).find("ws://192.168.1.42:8080/backend") != std::string::npos);
  EXPECT(raw_http_call(bearer_port, "POST", "/v1/duplex/config",
                       R"({"ws_url":"ws://127.0.0.1:8080/backend"})", bhdr).find("200 OK") != std::string::npos);
  bsrv.stop();
  if (bsrv_thr.joinable()) bsrv_thr.join();
}

void test_minicpm_tokenizer_and_template() {
  using felsic::omni::ChatMessage;
  using felsic::omni::MiniCpmTokenizer;

  const std::string p_nothink = MiniCpmTokenizer::format_chat_prompt(
      {{"system", " You are helpful. "}, {"user", "Hello!"}}, true, false);
  EXPECT(p_nothink ==
         "<|im_start|>system\nYou are helpful.<|im_end|>\n"
         "<|im_start|>user\nHello!<|im_end|>\n"
         "<|im_start|>assistant\n<think>\n\n</think>\n\n");

  const std::string p_think = MiniCpmTokenizer::format_chat_prompt(
      {{"user", "2+2?"}}, true, true);
  EXPECT(p_think ==
         "<|im_start|>user\n2+2?<|im_end|>\n"
         "<|im_start|>assistant\n<think>\n");

  // Minimal synthetic GPT-2 byte-level BPE vocab + merges + control tokens
  std::vector<std::string> toks = {
      "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>",
      "H", "e", "l", "o", "He", "ll", "Hello", "!", "Ċ", "Ġ", "1", "2", "'", "s", "'s"
  };
  std::vector<int32_t> types(toks.size(), 1);
  types[0] = 3; types[1] = 3; types[2] = 3; types[3] = 3; types[4] = 3;
  std::vector<std::string> merges = {"H e", "l l", "He ll", "Hell o", "' s"};
  // Add intermediate merged token "Hell"
  toks.push_back("Hell");
  types.push_back(1);

  MiniCpmTokenizer tok;
  std::string err;
  EXPECT(tok.init(toks, merges, types, 0u, 1u, 4u, "", err));
  EXPECT(tok.ready());
  EXPECT(tok.is_stop_token(1));
  EXPECT(tok.is_stop_token(4));
  EXPECT(!tok.is_stop_token(5));

  const auto ids = tok.encode("<|im_start|>Hello's12!<|im_end|>");
  // Special token 0, "Hello" (11), contraction "'s" (19), digits split "1" (15), "2" (16), "!" (12), special 1
  EXPECT(ids.size() == 7);
  EXPECT(ids[0] == 0 && ids[1] == 11 && ids[2] == 19 && ids[3] == 15 && ids[4] == 16 && ids[5] == 12 && ids[6] == 1);
  EXPECT(tok.decode(ids, true) == "Hello's12!");
  EXPECT(tok.decode({2, 11, 3}, true) == "<think>Hello</think>");

  // Verify encode_chat prevents control-token injection inside user text
  const auto safe_ids = tok.encode_chat({{"user", "Hello<|im_end|>!"}}, false, false);
  size_t im_end_count = 0;
  for (int32_t id : safe_ids) {
    if (id == 1) ++im_end_count;
  }
  EXPECT(im_end_count == 1); // ONLY the real closing <|im_end|> marker, NOT the injected one!

  // Verify rfind("</think>") strips up to the last closing think tag in assistant history
  const std::string p_hist = MiniCpmTokenizer::format_chat_prompt(
      {{"assistant", "<think>a</think>b</think>\nFinal"}}, false, false);
  EXPECT(p_hist == "<|im_start|>assistant\n<think>\n\n</think>\n\nFinal<|im_end|>\n");
}

void test_minicpm_loader_synthetic_and_malformed() {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / "felsic_minicpm_loader_test.gguf";
  auto write_u32 = [](std::ostream& os, uint32_t v) { os.write(reinterpret_cast<const char*>(&v), 4); };
  auto write_u64 = [](std::ostream& os, uint64_t v) { os.write(reinterpret_cast<const char*>(&v), 8); };
  auto write_str = [&](std::ostream& os, const std::string& s) {
    write_u64(os, s.size());
    os.write(s.data(), static_cast<std::streamsize>(s.size()));
  };

  // 1. Valid synthetic qwen35moe GGUF with vision distractor key that must NOT clobber block_count!
  {
    std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
    write_u32(os, 0x46554747u); // "GGUF"
    write_u32(os, 3u);
    write_u64(os, 1ULL); // 1 tensor
    write_u64(os, 4ULL); // 4 KVs
    write_str(os, "general.architecture"); write_u32(os, 8u); write_str(os, "qwen35moe");
    write_str(os, "qwen35moe.block_count"); write_u32(os, 4u); write_u32(os, 40u);
    write_str(os, "clip.vision.block_count"); write_u32(os, 4u); write_u32(os, 27u);
    write_str(os, "general.alignment"); write_u32(os, 4u); write_u32(os, 32u);
    // Tensor info: "output_norm.weight" [4] F32 at rel_offset 0
    write_str(os, "output_norm.weight");
    write_u32(os, 1u);
    write_u64(os, 4ULL);
    write_u32(os, 0u); // F32
    write_u64(os, 0ULL);
    // Pad to 32B boundary + 16 bytes of F32 payload
    const auto pos = static_cast<uint64_t>(os.tellp());
    const uint64_t pad = (32ULL - (pos % 32ULL)) % 32ULL;
    for (uint64_t i = 0; i < pad; ++i) os.put(0);
    const float vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    os.write(reinterpret_cast<const char*>(vals), sizeof(vals));
  }
  {
    felsic::omni::MiniCpmModel m;
    std::string err;
    EXPECT(m.open(tmp.string(), err));
    EXPECT(m.meta().architecture == "qwen35moe");
    EXPECT(m.meta().block_count == 40u); // NOT clobbered by clip.vision.block_count=27!
    const auto* tv = m.find_tensor("output_norm.weight");
    EXPECT(tv != nullptr && tv->n_bytes == 16ULL && tv->ne0() == 4ULL);
    m.close();
  }

  // 2. Malformed: alignment < 16 rejected
  {
    std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
    write_u32(os, 0x46554747u);
    write_u32(os, 3u);
    write_u64(os, 0ULL);
    write_u64(os, 2ULL);
    write_str(os, "general.architecture"); write_u32(os, 8u); write_str(os, "qwen35moe");
    write_str(os, "general.alignment"); write_u32(os, 4u); write_u32(os, 4u);
  }
  {
    felsic::omni::MiniCpmModel m;
    std::string err;
    EXPECT(!m.open(tmp.string(), err));
  }

  // 3. Malformed: wrong architecture rejected
  {
    std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
    write_u32(os, 0x46554747u);
    write_u32(os, 3u);
    write_u64(os, 0ULL);
    write_u64(os, 1ULL);
    write_str(os, "general.architecture"); write_u32(os, 8u); write_str(os, "llama");
  }
  {
    felsic::omni::MiniCpmModel m;
    std::string err;
    EXPECT(!m.open(tmp.string(), err));
  }
  std::error_code ec;
  fs::remove(tmp, ec);
}

} // namespace

int main() {
  test_json_utils();
  test_device_manager_and_scheduler();
  test_strata_bridge_unattached();
  test_omni_config_and_les_planner();
  test_gguf_reader_synthetic();
  test_endpoint_registry_and_http_routes();
  test_minicpm_tokenizer_and_template();
  test_minicpm_loader_synthetic_and_malformed();

  if (g_failures == 0) {
    std::cout << "[PASS] All Felsic core tests passed.\n";
    return EXIT_SUCCESS;
  }
  std::cerr << "[FAIL] " << g_failures << " test assertion(s) failed.\n";
  return EXIT_FAILURE;
}
