// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/http_server.hpp"

#include "felsic/json_utils.hpp"
#include "felsic/llm/strata_engine.hpp"
#include "felsic/studio_ui.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <winsock2.h>
  #include <ws2tcpip.h>
  using socket_t = SOCKET;
  static constexpr socket_t kInvalidSocket = INVALID_SOCKET;
  static void close_socket(socket_t s) { closesocket(s); }
  static bool ensure_http_winsock() {
    struct WsaGuard {
      bool ok = false;
      WsaGuard() {
        WSADATA wsa{};
        ok = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
      }
      ~WsaGuard() {
        if (ok) WSACleanup();
      }
    };
    static WsaGuard guard;
    return guard.ok;
  }
#else
  #include <arpa/inet.h>
  #include <netinet/in.h>
  #include <sys/socket.h>
  #include <sys/time.h>
  #include <unistd.h>
  using socket_t = int;
  static constexpr socket_t kInvalidSocket = -1;
  static void close_socket(socket_t s) { close(s); }
  static bool ensure_http_winsock() { return true; }
#endif

namespace felsic {

namespace {

constexpr const char* kAttributionHeader =
    "Felsic v" FELSIC_VERSION " by cobra91 | Upstream: Strata (MIT) by Niko1221";

bool send_all(socket_t s, const std::string& data) {
  size_t total = 0;
  while (total < data.size()) {
    const auto remaining = static_cast<int>(std::min<size_t>(data.size() - total, 65536));
#ifdef _WIN32
    const int n = send(s, data.data() + total, remaining, 0);
#elif defined(MSG_NOSIGNAL)
    const ssize_t n = send(s, data.data() + total, static_cast<size_t>(remaining), MSG_NOSIGNAL);
#else
    const ssize_t n = send(s, data.data() + total, static_cast<size_t>(remaining), 0);
#endif
    if (n <= 0) {
      return false;
    }
    total += static_cast<size_t>(n);
  }
  return true;
}

std::string generate_boot_token() {
  unsigned char bytes[32]{};
#ifndef _WIN32
  std::ifstream ur("/dev/urandom", std::ios::binary);
  if (ur.is_open() && ur.read(reinterpret_cast<char*>(bytes), sizeof(bytes))) {
    // filled from CSPRNG
  } else
#endif
  {
    std::random_device rd;
    for (size_t i = 0; i < sizeof(bytes); ++i) {
      bytes[i] = static_cast<unsigned char>(rd() & 0xFFu);
    }
  }
  std::ostringstream os;
  os << std::hex << std::setfill('0');
  for (unsigned char b : bytes) os << std::setw(2) << static_cast<int>(b);
  return os.str();
}

std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

bool is_trycloudflare_host(const std::string& h) {
  static const std::string kSuffix = ".trycloudflare.com";
  return h.size() > kSuffix.size() &&
         h.compare(h.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0;
}

bool is_allowed_host_header(const std::string& host_hdr,
                            const std::string& bind_host,
                            uint16_t port,
                            bool allow_tunnel) {
  if (host_hdr.empty()) return true;
  const std::string h = to_lower(host_hdr);
  const std::string p = std::to_string(port);
  if (h == ("127.0.0.1:" + p) ||
      h == ("localhost:" + p) ||
      h == (to_lower(bind_host) + ":" + p) ||
      (port == 80 && (h == "127.0.0.1" || h == "localhost"))) {
    return true;
  }
  return allow_tunnel && is_trycloudflare_host(h);
}

bool is_allowed_loopback_origin(const std::string& origin,
                                const std::string& bind_host,
                                uint16_t port,
                                bool allow_tunnel) {
  if (origin.empty()) return false;
  const std::string p = std::to_string(port);
  if (origin == ("http://127.0.0.1:" + p) ||
      origin == ("http://localhost:" + p) ||
      origin == ("http://" + bind_host + ":" + p) ||
      origin == "tauri://localhost" ||
      origin == "http://tauri.localhost" ||
      origin == "https://tauri.localhost") {
    return true;
  }
  static const std::string kHttpsPrefix = "https://";
  return allow_tunnel &&
         origin.rfind(kHttpsPrefix, 0) == 0 &&
         is_trycloudflare_host(to_lower(origin.substr(kHttpsPrefix.size())));
}

std::string inject_hud_token_meta(const std::string& html, const std::string& token) {
  if (token.empty()) return html;
  const std::string tag = "<meta name=\"felsic-token\" content=\"" + token + "\" />\n</head>";
  const size_t pos = html.find("</head>");
  if (pos == std::string::npos) return html;
  std::string out;
  out.reserve(html.size() + tag.size());
  out.append(html, 0, pos);
  out.append(tag);
  out.append(html, pos + 7, std::string::npos);
  return out;
}

std::string build_http_response(int status,
                                const std::string& status_text,
                                const std::string& content_type,
                                const std::string& body,
                                const std::string& cors_origin = "") {
  std::ostringstream os;
  os << "HTTP/1.1 " << status << " " << status_text << "\r\n"
     << "Content-Type: " << content_type << "\r\n"
     << "Content-Length: " << body.size() << "\r\n"
     << "Cache-Control: no-store\r\n"
     << "Connection: close\r\n";
  if (!cors_origin.empty()) {
    os << "Access-Control-Allow-Origin: " << cors_origin << "\r\n";
    if (cors_origin != "*") {
      os << "Vary: Origin\r\n";
    }
    os << "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
       << "Access-Control-Allow-Headers: Content-Type, Authorization, X-Felsic-Token\r\n";
  }
  os << "X-Felsic-Attribution: " << kAttributionHeader << "\r\n"
     << "\r\n"
     << body;
  return os.str();
}

size_t parse_content_length(const std::string& headers) {
  const std::string lower = to_lower(headers);
  const std::string key = "content-length:";
  const size_t pos = lower.find(key);
  if (pos == std::string::npos) return 0;
  size_t start = pos + key.size();
  while (start < lower.size() && (lower[start] == ' ' || lower[start] == '\t')) ++start;
  size_t end = start;
  while (end < lower.size() && std::isdigit(static_cast<unsigned char>(lower[end]))) ++end;
  if (end == start) return 0;
  try {
    constexpr size_t kMaxBody = 32ULL * 1024ULL * 1024ULL;
    const unsigned long long val = std::stoull(lower.substr(start, end - start));
    return static_cast<size_t>(std::min<unsigned long long>(val, kMaxBody));
  } catch (...) {
    return 0;
  }
}

bool is_safe_filename(const std::string& name) {
  if (name.empty() || name.size() > 128) return false;
  if (name.find("..") != std::string::npos) return false;
  for (unsigned char c : name) {
    if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) {
      return false;
    }
  }
  return true;
}

bool read_binary_file(const std::string& path, std::string& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

std::string parse_header_value(const std::string& headers, const std::string& name_lower) {
  size_t line_start = 0;
  while (line_start < headers.size()) {
    size_t line_end = headers.find("\r\n", line_start);
    if (line_end == std::string::npos) line_end = headers.size();
    const std::string line = headers.substr(line_start, line_end - line_start);
    const size_t colon = line.find(':');
    if (colon != std::string::npos && to_lower(line.substr(0, colon)) == name_lower) {
      size_t s = colon + 1;
      while (s < line.size() && (line[s] == ' ' || line[s] == '\t')) ++s;
      size_t e = line.size();
      while (e > s && (line[e - 1] == ' ' || line[e - 1] == '\t')) --e;
      return line.substr(s, e - s);
    }
    line_start = line_end + 2;
  }
  return "";
}

bool constant_time_equal(const std::string& a, const std::string& b) noexcept {
  if (a.size() != b.size()) return false;
  unsigned char diff = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    diff |= static_cast<unsigned char>(a[i] ^ b[i]);
  }
  return diff == 0;
}

bool is_loopback_host(const std::string& host) noexcept {
  return host == "127.0.0.1" || host == "localhost" || host == "::1";
}

bool is_valid_duplex_ws_url(const std::string& url) {
  if (url.empty()) return true;
  if (url.size() > 512) return false;
  if (url.rfind("ws://", 0) != 0 && url.rfind("wss://", 0) != 0) return false;
  for (unsigned char c : url) {
    if (c <= 0x20 || c >= 0x7F) return false;
  }
  return true;
}

std::string extract_last_user_message_content(const std::string& body) {
  const std::string msgs = json::get_raw_value(body, "messages");
  if (msgs.empty() || msgs.front() != '[') {
    return json::get_string(body, "content", "");
  }
  bool in_str = false;
  bool esc = false;
  int depth = 0;
  size_t cur_start = std::string::npos;
  size_t last_start = std::string::npos;
  size_t last_end = std::string::npos;
  for (size_t i = 0; i < msgs.size(); ++i) {
    const char c = msgs[i];
    if (in_str) {
      if (esc) esc = false;
      else if (c == '\\') esc = true;
      else if (c == '"') in_str = false;
      continue;
    }
    if (c == '"') {
      in_str = true;
    } else if (c == '[' || c == '{') {
      if (c == '{' && depth == 1) cur_start = i;
      ++depth;
    } else if (c == ']' || c == '}') {
      --depth;
      if (c == '}' && depth == 1 && cur_start != std::string::npos) {
        last_start = cur_start;
        last_end = i;
        cur_start = std::string::npos;
      }
    }
  }
  if (last_start == std::string::npos || last_end == std::string::npos) {
    return "";
  }
  const std::string last_obj = msgs.substr(last_start, last_end - last_start + 1);
  if (json::get_string(last_obj, "role", "user") != "user") {
    return "";
  }
  if (!json::get_raw_value(last_obj, "content").empty()) {
    // Multimodal array/object content: pass through to VLM without /image or /video interception.
    return "";
  }
  return json::get_string(last_obj, "content", "");
}

bool check_bearer_auth(const std::string& expected_token, const std::string& auth_header) {
  if (expected_token.empty()) return true;
  if (auth_header.size() < 8) return false;
  static constexpr const char kPrefix[] = "bearer ";
  for (size_t i = 0; i < 7; ++i) {
    if (std::tolower(static_cast<unsigned char>(auth_header[i])) != kPrefix[i]) return false;
  }
  return constant_time_equal(auth_header.substr(7), expected_token);
}

std::string status_text_for(int code) {
  switch (code) {
    case 200: return "OK";
    case 202: return "Accepted";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 408: return "Request Timeout";
    case 409: return "Conflict";
    case 423: return "Locked";
    case 429: return "Too Many Requests";
    case 502: return "Bad Gateway";
    case 503: return "Service Unavailable";
    case 508: return "Loop Detected";
    default: return "Error";
  }
}

std::string json_unescape_basic(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) {
    if (raw[i] == '\\' && i + 1 < raw.size()) {
      const char n = raw[++i];
      if (n == 'n') out.push_back('\n');
      else if (n == 'r') out.push_back('\r');
      else if (n == 't') out.push_back('\t');
      else if (n == '"' || n == '\\' || n == '/') out.push_back(n);
      else out.push_back(n);
    } else {
      out.push_back(raw[i]);
    }
  }
  return out;
}

size_t find_matching_delim(const std::string& s, size_t start, char open_ch, char close_ch) {
  int depth = 0;
  bool in_str = false;
  bool esc = false;
  for (size_t i = start; i < s.size(); ++i) {
    const char c = s[i];
    if (in_str) {
      if (esc) { esc = false; continue; }
      if (c == '\\') { esc = true; continue; }
      if (c == '"') { in_str = false; }
      continue;
    }
    if (c == '"') { in_str = true; continue; }
    if (c == open_ch) { ++depth; continue; }
    if (c == close_ch) {
      --depth;
      if (depth == 0) return i;
    }
  }
  return std::string::npos;
}

std::vector<omni::ChatMessage> parse_chat_messages(const std::string& body) {
  std::vector<omni::ChatMessage> msgs;
  const size_t arr_pos = body.find("\"messages\"");
  if (arr_pos != std::string::npos) {
    const size_t arr_start = body.find('[', arr_pos);
    const size_t arr_end = (arr_start != std::string::npos)
        ? find_matching_delim(body, arr_start, '[', ']')
        : std::string::npos;
    if (arr_start != std::string::npos && arr_end != std::string::npos) {
      size_t pos = arr_start + 1;
      while (pos < arr_end) {
        const size_t obj_start = body.find('{', pos);
        if (obj_start == std::string::npos || obj_start >= arr_end) break;
        const size_t obj_end = find_matching_delim(body, obj_start, '{', '}');
        if (obj_end == std::string::npos || obj_end > arr_end) break;
        const std::string obj = body.substr(obj_start, obj_end - obj_start + 1);
        const std::string role = json_unescape_basic(json::get_string(obj, "role", "user"));
        const std::string content = json_unescape_basic(json::get_string(obj, "content", ""));
        if (!content.empty()) {
          msgs.push_back({role, content});
        }
        pos = obj_end + 1;
      }
    }
  }
  if (msgs.empty()) {
    const std::string fallback = json_unescape_basic(json::get_string(body, "content", ""));
    if (!fallback.empty()) msgs.push_back({"user", fallback});
  }
  return msgs;
}

} // namespace

HttpServer::HttpServer(DeviceManager& dm,
                       Scheduler& sched,
                       StrataBridge& strata,
                       EndpointRegistry& endpoints,
                       MediaEngine& media,
                       HttpServerConfig cfg,
                       omni::Agnes31Runner* agnes)
    : dm_(dm),
      sched_(sched),
      strata_(strata),
      endpoints_(endpoints),
      media_(media),
      agnes_(agnes),
      cfg_(std::move(cfg)),
      csrf_token_(generate_boot_token()),
      duplex_ws_url_(cfg_.duplex_ws_url) {}

HttpServer::~HttpServer() {
  stop();
  for (int i = 0; i < 200 && active_handlers_.load() > 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
}

void HttpServer::stop() {
  running_.store(false);
  const intptr_t raw_fd = listen_fd_.exchange(-1);
  if (raw_fd != -1) {
    const socket_t fd = static_cast<socket_t>(raw_fd);
#ifndef _WIN32
    ::shutdown(fd, SHUT_RDWR);
#endif
    close_socket(fd);
  }
}

HttpServer::HttpResponse HttpServer::handle_request(const std::string& method,
                                                    const std::string& path,
                                                    const std::string& body,
                                                    const std::string& auth_header,
                                                    bool csrf_ok,
                                                    bool forwarded_hop) {
  if (method == "OPTIONS") {
    return {204, "No Content", "text/plain", ""};
  }

  if (forwarded_hop && (path == "/v1/chat/completions" || path == "/v1/models")) {
    return {508, "Loop Detected", "application/json",
            "{\"error\":\"proxy_loop_detected\",\"hint\":\"Refusing to proxy a request already forwarded by felsicd\"}"};
  }

  if (method == "GET" && (path == "/" || path == "/index.html")) {
    return {200, "OK", "text/html; charset=utf-8", inject_hud_token_meta(ui::kStudioHtml, csrf_token_)};
  }

  if (method == "GET" && path == "/manifest.json") {
    static constexpr const char* kManifest =
        "{\"name\":\"Felsic Studio\",\"short_name\":\"Felsic\","
        "\"start_url\":\"/\",\"display\":\"standalone\","
        "\"background_color\":\"#0c0e11\",\"theme_color\":\"#0c0e11\","
        "\"icons\":[{\"src\":\"/assets/felsic-logo.png\",\"sizes\":\"512x512\",\"type\":\"image/png\"}]}";
    return {200, "OK", "application/manifest+json", kManifest};
  }

  if (method == "GET" && path == "/assets/felsic-logo.png") {
    std::string png;
    if (read_binary_file(cfg_.logo_path, png)) {
      return {200, "OK", "image/png", std::move(png)};
    }
    return {404, "Not Found", "application/json", "{\"error\":\"logo_not_found\"}"};
  }

  if (method == "GET" && path == "/health") {
    std::ostringstream os;
    os << "{\"status\":\"ok\",\"version\":\"" << FELSIC_VERSION
       << "\",\"auth_required\":" << (cfg_.api_token.empty() ? "false" : "true")
       << ",\"attribution\":\"" << kAttributionHeader << "\"}";
    return {200, "OK", "application/json", os.str()};
  }

  // Protect all /v1/* endpoints when api_token is configured (Bearer auth for remote/LAN).
  if (path.rfind("/v1/", 0) == 0 && !check_bearer_auth(cfg_.api_token, auth_header)) {
    return {401, "Unauthorized", "application/json", "{\"error\":\"unauthorized\"}"};
  }

  // On loopback without --api-token, require per-boot X-Felsic-Token on mutating endpoint/duplex routes.
  const bool is_mutating_network_cfg =
      (method == "POST" || method == "DELETE") &&
      (path.rfind("/v1/endpoints", 0) == 0 || path == "/v1/duplex/config");
  if (cfg_.api_token.empty() && is_mutating_network_cfg && !csrf_ok) {
    return {401, "Unauthorized", "application/json",
            "{\"ok\":false,\"error\":\"unauthorized_missing_felsic_token\"}"};
  }

  if (method == "GET" && path == "/v1/system/gpus") {
    dm_.refresh_memory();
    return {200, "OK", "application/json", dm_.to_json()};
  }

  if (method == "POST" && path == "/v1/system/mode") {
    const std::string requested = to_lower(json::get_string(body, "mode"));
    if (requested == "split") {
      dm_.set_mode(ExecutionMode::Split);
    } else if (requested == "cross") {
      dm_.set_mode(ExecutionMode::Cross);
    } else {
      return {400, "Bad Request", "application/json",
              "{\"error\":\"invalid_mode\",\"expected\":[\"cross\",\"split\"]}"};
    }
    return {200, "OK", "application/json", dm_.to_json()};
  }

  if (method == "POST" && path == "/v1/strata/connect") {
    const std::string requested = json::get_string(body, "endpoint", "");
    auto sync_strata_endpoint = [&]() {
      if (strata_.is_attached()) {
        const auto existing = endpoints_.get("strata-local");
        EndpointSpec ep;
        ep.id = "strata-local";
        ep.name = "Strata Endpoint";
        ep.url = strata_.endpoint_url();
        ep.api_key = strata_.api_key();
        ep.role = existing.has_value() ? existing->role : (endpoints_.empty() ? "primary" : "chat");
        if (endpoints_.upsert(ep)) {
          endpoints_.probe("strata-local");
        }
      }
    };
    if (!requested.empty()) {
      if (!StrataBridge::is_loopback_url(requested)) {
        return {400, "Bad Request", "application/json",
                "{\"error\":\"non_loopback_endpoint_rejected\",\"hint\":\"Only local loopback http:// URLs are allowed\"}"};
      }
      const uint16_t self_p = bound_port_.load(std::memory_order_acquire);
      if (self_p != 0 && requested.find(":" + std::to_string(self_p)) != std::string::npos) {
        return {400, "Bad Request", "application/json",
                "{\"error\":\"self_endpoint_rejected\",\"hint\":\"Cannot attach Strata to felsicd's own listen port\"}"};
      }
      if (StrataBridge::probe_endpoint(requested, 500)) {
        if (!strata_.set_endpoint_url(requested)) {
          return {400, "Bad Request", "application/json", "{\"error\":\"invalid_strata_url\"}"};
        }
        sync_strata_endpoint();
        return {200, "OK", "application/json", strata_.status_json()};
      }
      return {502, "Bad Gateway", "application/json",
              "{\"error\":\"strata_unreachable\",\"endpoint\":\"" + json::escape(requested) +
                  "\",\"install_url\":\"" + std::string(StrataBridge::kInstallUrl) + "\"}"};
    }

    if (strata_.auto_attach_local()) {
      sync_strata_endpoint();
      return {200, "OK", "application/json", strata_.status_json()};
    }

    const std::string bin_path = StrataBridge::discover_binary();
    if (!bin_path.empty()) {
      return {503, "Service Unavailable", "application/json", strata_.status_json()};
    }
    return {404, "Not Found", "application/json", strata_.status_json()};
  }

  if (method == "GET" && path == "/v1/strata/profiles") {
    return {200, "OK", "application/json", llm::StrataInProcessEngine::profiles_json()};
  }

  if (method == "POST" && path == "/v1/strata/launch") {
    const std::string profile_id = json::get_string(body, "profile_id", "");
    if (profile_id.empty()) {
      return {400, "Bad Request", "application/json", "{\"error\":\"profile_id_required\"}"};
    }
    std::string err;
    if (!strata_.launch_profile(profile_id, dm_.target_gpu_for_llm(), err)) {
      const int code = (err == "profile_not_found") ? 404 : 500;
      const char* text = (code == 404) ? "Not Found" : "Internal Server Error";
      return {code, text, "application/json", "{\"error\":\"" + json::escape(err) + "\"}"};
    }
    if (!strata_.endpoint_url().empty()) {
      const auto existing = endpoints_.get("strata-local");
      EndpointSpec ep;
      ep.id = "strata-local";
      ep.name = "Strata Endpoint";
      ep.url = strata_.endpoint_url();
      ep.api_key = strata_.api_key();
      ep.role = existing.has_value() ? existing->role : (endpoints_.empty() ? "primary" : "chat");
      endpoints_.upsert(ep);
    }
    return {202, "Accepted", "application/json",
            "{\"status\":\"starting\",\"profile_id\":\"" + json::escape(profile_id) +
                "\",\"endpoint\":\"" + json::escape(strata_.endpoint_url()) + "\"}"};
  }

  if (method == "POST" && path == "/v1/strata/stop") {
    strata_.stop_managed_server();
    endpoints_.remove("strata-local");
    return {200, "OK", "application/json", "{\"status\":\"stopped\"}"};
  }

  if (method == "GET" && path == "/v1/strata/models") {
    const ProxyResponse px = strata_.forward_get_models();
    return {px.http_status, status_text_for(px.http_status), px.content_type, px.body};
  }

  if (method == "GET" && path == "/v1/catalog") {
    const auto devs = dm_.devices();
    uint64_t avail_bytes = 0;
    if (dm_.mode() == ExecutionMode::Split) {
      for (const auto& d : devs) avail_bytes += d.total_vram_bytes;
    } else if (!devs.empty()) {
      for (const auto& d : devs) {
        if (d.total_vram_bytes > avail_bytes) avail_bytes = d.total_vram_bytes;
      }
    }
    const auto fits = [avail_bytes](uint64_t req_bytes) -> const char* {
      return (avail_bytes >= req_bytes) ? "true" : "false";
    };
    std::ostringstream os;
    os << "{\"object\":\"list\",\"mode\":\"" << DeviceManager::mode_to_string(dm_.mode())
       << "\",\"available_vram_bytes\":" << avail_bytes << ",\"data\":["
       << "{\"id\":\"klein-9b\",\"family\":\"Klein 9B\",\"kind\":\"image\",\"quant\":\"Q4_0\",\"tier_label\":\"Balanced\",\"role\":\"best-fit\","
       << "\"repo\":\"black-forest-labs/FLUX.2-klein-9B\","
       << "\"estimated_bytes\":10980202972,\"fits_in_vram\":" << fits(10980202972ULL)
       << ",\"status\":\"" << (media_.is_catalog_id_installed("klein-9b") ? "installed" : "not_installed") << "\"},"
       << "{\"id\":\"agnes-3.1-flash\",\"family\":\"Agnes 3.1 Flash\",\"kind\":\"chat\",\"quant\":\"IQ4_XS\",\"tier_label\":\"Balanced\",\"role\":\"best-fit\","
       << "\"repo\":\"numaro/Agnes-3.1-Flash-GGUF\","
       << "\"estimated_bytes\":23410000000,\"fits_in_vram\":" << fits(14000000000ULL)
       << ",\"status\":\"" << ((agnes_ != nullptr && agnes_->is_loaded()) ? "active" : (media_.is_catalog_id_installed("agnes-3.1-flash") ? "installed" : "not_installed")) << "\"},"
       << "{\"id\":\"minicpm-o-5.5-q3\",\"family\":\"MiniCPM-o 5.5\",\"kind\":\"omni\",\"quant\":\"mix_q3gud_im\",\"tier_label\":\"Compact\",\"role\":\"option\","
       << "\"repo\":\"openbmb/MiniCPM-o-5_5-gguf\","
       << "\"estimated_bytes\":19001177984,\"fits_in_vram\":" << fits(19001177984ULL)
       << ",\"status\":\"" << (media_.is_catalog_id_installed("minicpm-o-5.5-q3") ? "installed" : "not_installed") << "\"},"
       << "{\"id\":\"minicpm-o-5.5\",\"family\":\"MiniCPM-o 5.5\",\"kind\":\"omni\",\"quant\":\"Q4_K_M\",\"tier_label\":\"Balanced\",\"role\":\"best-fit\","
       << "\"repo\":\"openbmb/MiniCPM-o-5_5-gguf\","
       << "\"estimated_bytes\":24663487968,\"fits_in_vram\":" << fits(24663487968ULL)
       << ",\"status\":\"" << (media_.is_catalog_id_installed("minicpm-o-5.5") ? "installed" : "not_installed") << "\"},"
       << "{\"id\":\"h3-image\",\"family\":\"H3 Image\",\"kind\":\"image\",\"quant\":\"UD-Q2_K_XL\",\"tier_label\":\"Compact\",\"role\":\"best-fit\","
       << "\"repo\":\"MiniMaxAI/H3-Image\",\"estimated_bytes\":12884901888,\"fits_in_vram\":" << fits(12884901888ULL)
       << ",\"status\":\"" << (media_.is_catalog_id_installed("h3-image") ? "installed" : "not_installed") << "\"},"
       << "{\"id\":\"h3-video\",\"family\":\"H3 Video\",\"kind\":\"video\",\"quant\":\"Q4_K_M\",\"tier_label\":\"Balanced\",\"role\":\"best-fit\","
       << "\"repo\":\"MiniMaxAI/H3-FL2VA\",\"estimated_bytes\":12884901888,\"fits_in_vram\":" << fits(12884901888ULL)
       << ",\"status\":\"" << (media_.is_catalog_id_installed("h3-video") ? "installed" : "not_installed") << "\"}"
       << "]}";
    return {200, "OK", "application/json", os.str()};
  }

  if (method == "POST" && path == "/v1/models/download") {
    const std::string id = json::get_string(body, "id", "");
    if (id.empty()) {
      return {400, "Bad Request", "application/json", "{\"error\":\"catalog_id_required\"}"};
    }
    if (id != "klein-9b" && id != "h3-image" && id != "h3-video" &&
        id != "minicpm-o-5.5-q3" && id != "minicpm-o-5.5") {
      return {400, "Bad Request", "application/json", "{\"error\":\"unknown_catalog_id\"}"};
    }
    const JobRecord rec = sched_.submit({0, JobKind::Image, "download:" + id, body});
    std::string err;
    if (!media_.start_model_download(id, rec.id, err)) {
      sched_.update_job(rec.id, JobStatus::Failed, err, "", 0);
      const int code = (err == "unknown_catalog_id") ? 400 : 500;
      const char* txt = (code == 400) ? "Bad Request" : "Internal Server Error";
      return {code, txt, "application/json", "{\"error\":\"" + json::escape(err) + "\"}"};
    }
    return {202, "Accepted", "application/json", Scheduler::record_to_json(rec)};
  }

  if (method == "POST" && path == "/v1/models/import") {
    const std::string id = json::get_string(body, "id", "");
    const std::string local_path = json::get_string(body, "path", "");
    if (id.empty() || local_path.empty()) {
      return {400, "Bad Request", "application/json", "{\"error\":\"id_and_path_required\"}"};
    }
    std::string err;
    if (!media_.import_local_model(id, local_path, err)) {
      const int code = (err == "unknown_catalog_id" || err == "unsupported_model_extension" || err == "file_not_found") ? 400 : 500;
      const char* txt = (code == 400) ? "Bad Request" : "Internal Server Error";
      return {code, txt, "application/json", "{\"error\":\"" + json::escape(err) + "\"}"};
    }
    return {200, "OK", "application/json",
            "{\"status\":\"imported\",\"id\":\"" + json::escape(id) + "\"}"};
  }

  if (method == "GET" && path == "/v1/models") {
    const auto eps = endpoints_.list();
    const bool agnes_ready = (agnes_ != nullptr && agnes_->is_loaded());
    std::ostringstream os;
    os << "{\"object\":\"list\",\"data\":["
       << "{\"id\":\"agnes-3.1-flash\",\"kind\":\"chat\",\"status\":\""
       << (agnes_ready ? "ready" : "unconfigured")
       << "\",\"backend\":\"felsic-omni-native\"},"
       << "{\"id\":\"strata-llm\",\"kind\":\"chat\",\"status\":\""
       << (strata_.is_attached() ? "attached" : "unattached") << "\",\"adapter\":" << strata_.status_json() << "},"
       << "{\"id\":\"klein-9b\",\"kind\":\"image\",\"status\":\""
       << (media_.is_configured() ? "ready" : "unconfigured") << "\",\"adapter\":" << media_.status_json() << "},"
       << "{\"id\":\"minicpm-o-5.5\",\"kind\":\"omni\",\"status\":\"planned_phase2\"},"
       << "{\"id\":\"h3-image\",\"kind\":\"image\",\"status\":\""
       << (media_.is_h3_image_configured() ? "ready" : "unconfigured") << "\",\"adapter\":" << media_.h3_status_json() << "},"
       << "{\"id\":\"h3\",\"kind\":\"video\",\"status\":\""
       << (media_.is_h3_video_configured() ? "ready" : "unconfigured") << "\",\"adapter\":" << media_.h3_status_json() << "}";
    for (const auto& ep : eps) {
      os << ",{\"id\":\"endpoint:" << json::escape(ep.id) << "\",\"kind\":\"" << json::escape(ep.role)
         << "\",\"status\":\"" << (ep.online ? "ready" : "offline")
         << "\",\"endpoint\":" << EndpointRegistry::spec_to_json(ep) << "}";
    }
    os << "]}";
    return {200, "OK", "application/json", os.str()};
  }

  if (method == "GET" && path == "/v1/endpoints") {
    return {200, "OK", "application/json", endpoints_.to_json()};
  }

  if (method == "POST" && path == "/v1/endpoints") {
    EndpointSpec spec;
    spec.id = json::get_string(body, "id");
    spec.name = json::get_string(body, "name");
    spec.url = json::get_string(body, "url");
    spec.kind = json::get_string(body, "kind", "remote_openai");
    spec.role = json::get_string(body, "role", "chat");
    spec.default_model = json::get_string(body, "default_model");
    spec.api_key = json::get_string(body, "api_key");
    spec.supports_vision = json::get_bool(body, "supports_vision", true);
    spec.timeout_ms = static_cast<int>(json::get_int(body, "timeout_ms", 120000));
    const bool should_probe = json::get_bool(body, "probe", true);

    std::string err;
    if (!endpoints_.upsert(spec, &err)) {
      return {400, "Bad Request", "application/json",
              "{\"error\":\"" + json::escape(err) + "\"}"};
    }
    if (should_probe) {
      endpoints_.probe(spec.id);
    }
    const auto saved = endpoints_.get(spec.id);
    return {200, "OK", "application/json",
            saved.has_value() ? EndpointRegistry::spec_to_json(*saved) : "{}"};
  }

  if (method == "POST" && path == "/v1/endpoints/probe") {
    const std::string id = json::get_string(body, "id");
    if (!id.empty()) {
      endpoints_.probe(id);
    } else {
      endpoints_.probe_all();
    }
    return {200, "OK", "application/json", endpoints_.to_json()};
  }

  if (method == "POST" && path == "/v1/endpoints/primary") {
    const std::string id = json::get_string(body, "id");
    if (!endpoints_.set_primary(id)) {
      return {404, "Not Found", "application/json", "{\"error\":\"endpoint_not_found\"}"};
    }
    return {200, "OK", "application/json", endpoints_.to_json()};
  }

  if (method == "DELETE" && path.rfind("/v1/endpoints/", 0) == 0) {
    const std::string id = path.substr(14);
    if (!endpoints_.remove(id)) {
      return {404, "Not Found", "application/json", "{\"error\":\"endpoint_not_found\"}"};
    }
    return {200, "OK", "application/json", endpoints_.to_json()};
  }

  if (method == "GET" && path == "/v1/duplex/config") {
    std::lock_guard<std::mutex> lk(duplex_mu_);
    return {200, "OK", "application/json",
            "{\"ws_url\":\"" + json::escape(duplex_ws_url_) + "\"}"};
  }

  if (method == "POST" && path == "/v1/duplex/config") {
    const std::string ws_url = json::get_string(body, "ws_url");
    if (!is_valid_duplex_ws_url(ws_url)) {
      return {400, "Bad Request", "application/json",
              "{\"error\":\"invalid_ws_url\",\"hint\":\"Expected ws:// or wss:// URL without whitespace or control chars\"}"};
    }
    {
      std::lock_guard<std::mutex> lk(duplex_mu_);
      duplex_ws_url_ = ws_url;
    }
    return {200, "OK", "application/json",
            "{\"ok\":true,\"ws_url\":\"" + json::escape(ws_url) + "\"}"};
  }

  if (method == "GET" && path == "/v1/jobs") {
    const auto jobs = sched_.list_jobs();
    std::ostringstream os;
    os << "{\"jobs\":[";
    for (size_t i = 0; i < jobs.size(); ++i) {
      if (i > 0) os << ",";
      os << Scheduler::record_to_json(jobs[i]);
    }
    os << "]}";
    return {200, "OK", "application/json", os.str()};
  }

  if (method == "GET" && path.rfind("/v1/jobs/", 0) == 0) {
    try {
      const uint64_t id = std::stoull(path.substr(9));
      const auto rec = sched_.get_job(id);
      if (!rec.has_value()) {
        return {404, "Not Found", "application/json", "{\"error\":\"job_not_found\"}"};
      }
      return {200, "OK", "application/json", Scheduler::record_to_json(*rec)};
    } catch (...) {
      return {400, "Bad Request", "application/json", "{\"error\":\"invalid_job_id\"}"};
    }
  }

  if (method == "GET" && path.rfind("/v1/outputs/", 0) == 0) {
    const std::string fname = path.substr(12);
    if (!is_safe_filename(fname)) {
      return {400, "Bad Request", "application/json", "{\"error\":\"invalid_filename\"}"};
    }
    const std::filesystem::path full = std::filesystem::path(media_.output_dir()) / fname;
    std::string data;
    if (!read_binary_file(full.string(), data)) {
      return {404, "Not Found", "application/json", "{\"error\":\"output_not_found\"}"};
    }
    const std::string ctype =
        (fname.size() >= 4 && fname.compare(fname.size() - 4, 4, ".mp4") == 0) ? "video/mp4" :
        (fname.size() >= 5 && fname.compare(fname.size() - 5, 5, ".webm") == 0) ? "video/webm" :
        "image/png";
    return {200, "OK", ctype, std::move(data)};
  }

  if (method == "POST" && path == "/v1/images/generations") {
    const std::string model = json::get_string(body, "model", "klein-9b");
    const std::string prompt = json::get_string(body, "prompt");
    if (prompt.empty()) {
      return {400, "Bad Request", "application/json", "{\"error\":\"prompt_required\"}"};
    }

    const bool use_h3 = (model == "h3-image" || model == "h3" || model == "minimax-h3-image");
    if (use_h3 && !media_.is_h3_image_configured()) {
      return {400, "Bad Request", "application/json",
              "{\"error\":\"h3_image_not_configured\"}"};
    }

    const JobRecord rec = sched_.submit({0, JobKind::Image, use_h3 ? "h3-image" : model, body});
    if (rec.status == JobStatus::Rejected) {
      return {409, "Conflict", "application/json", Scheduler::record_to_json(rec)};
    }

    ImageGenTask task;
    task.job_id = rec.id;
    task.gpu_index = rec.gpu_index;
    task.use_h3 = use_h3;
    task.is_video = false;
    task.prompt = prompt;
    task.width = static_cast<int>(std::clamp<int64_t>(json::get_int(body, "width", 512), 256, 1536));
    task.height = static_cast<int>(std::clamp<int64_t>(json::get_int(body, "height", 512), 256, 1536));
    task.steps = static_cast<int>(std::clamp<int64_t>(json::get_int(body, "steps", use_h3 ? 6 : 4), 1, 50));
    task.cfg_scale = json::get_double(body, "cfg_scale", 1.0);
    task.seed = json::get_int(body, "seed", 42);

    media_.enqueue(std::move(task));
    return {202, "Accepted", "application/json", Scheduler::record_to_json(rec)};
  }

  if (method == "POST" && path == "/v1/videos/generations") {
    const std::string prompt = json::get_string(body, "prompt");
    if (prompt.empty()) {
      return {400, "Bad Request", "application/json", "{\"error\":\"prompt_required\"}"};
    }
    if (!media_.is_h3_video_configured()) {
      return {400, "Bad Request", "application/json", "{\"error\":\"h3_video_not_configured\"}"};
    }
    const JobRecord rec = sched_.submit({0, JobKind::Video, "h3-video", body});
    if (rec.status == JobStatus::Rejected) {
      return {409, "Conflict", "application/json", Scheduler::record_to_json(rec)};
    }
    ImageGenTask task;
    task.job_id = rec.id;
    task.gpu_index = rec.gpu_index;
    task.use_h3 = true;
    task.is_video = true;
    task.prompt = prompt;
    task.width = static_cast<int>(std::clamp<int64_t>(json::get_int(body, "width", 512), 64, 1536));
    task.height = static_cast<int>(std::clamp<int64_t>(json::get_int(body, "height", 512), 64, 1536));
    task.steps = static_cast<int>(std::clamp<int64_t>(json::get_int(body, "steps", 8), 1, 50));
    task.video_frames = static_cast<int>(std::clamp<int64_t>(json::get_int(body, "frames", 16), 4, 124));
    task.fps = static_cast<int>(std::clamp<int64_t>(json::get_int(body, "fps", 24), 1, 60));
    task.seed = json::get_int(body, "seed", 42);
    media_.enqueue(std::move(task));
    return {202, "Accepted", "application/json", Scheduler::record_to_json(rec)};
  }

  if (method == "POST" && path == "/v1/chat/completions") {
    const std::string content = extract_last_user_message_content(body);
    const bool is_img_cmd = (content.rfind("/image ", 0) == 0 || content.rfind("/h3-image ", 0) == 0);
    const bool is_vid_cmd = (content.rfind("/video ", 0) == 0 || content.rfind("/h3-video ", 0) == 0);
    if (is_img_cmd || is_vid_cmd) {
      const bool use_h3_img = (content.rfind("/h3-image ", 0) == 0);
      const size_t sp = content.find(' ');
      const std::string media_prompt = (sp != std::string::npos) ? content.substr(sp + 1) : "";
      if (!media_prompt.empty()) {
        if (is_vid_cmd && !media_.is_h3_video_configured()) {
          return {400, "Bad Request", "application/json", "{\"error\":\"h3_video_not_configured\"}"};
        }
        if (use_h3_img && !media_.is_h3_image_configured()) {
          return {400, "Bad Request", "application/json", "{\"error\":\"h3_image_not_configured\"}"};
        }
        const JobKind kind = is_vid_cmd ? JobKind::Video : JobKind::Image;
        const std::string mdl = is_vid_cmd ? "h3-video" : (use_h3_img ? "h3-image" : "klein-9b");
        const JobRecord mrec = sched_.submit({0, kind, mdl, body});
        if (mrec.status != JobStatus::Rejected) {
          ImageGenTask task;
          task.job_id = mrec.id;
          task.gpu_index = mrec.gpu_index;
          task.use_h3 = (is_vid_cmd || use_h3_img);
          task.is_video = is_vid_cmd;
          task.prompt = media_prompt;
          task.width = 512;
          task.height = 512;
          task.steps = is_vid_cmd ? 8 : (use_h3_img ? 6 : 4);
          task.video_frames = 16;
          task.fps = 24;
          task.seed = 42;
          media_.enqueue(std::move(task));
        }
        const std::string reply_msg =
            (mrec.status == JobStatus::Rejected)
                ? ("Request rejected (" + mrec.message + ").")
                : ("Generating " + std::string(is_vid_cmd ? "video" : "image") + " (" + mdl +
                   ") on GPU " + std::to_string(mrec.gpu_index) + " (job #" + std::to_string(mrec.id) + ").");
        std::ostringstream os;
        os << "{\"id\":\"chatcmpl-crosscall-" << mrec.id << "\",\"object\":\"chat.completion\","
           << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
           << json::escape(reply_msg) << "\"},"
           << "\"finish_reason\":\"stop\"}],"
           << "\"felsic_cross_call\":" << Scheduler::record_to_json(mrec) << "}";
        return {mrec.status == JobStatus::Rejected ? 409 : 200,
                mrec.status == JobStatus::Rejected ? "Conflict" : "OK",
                "application/json", os.str()};
      }
    }

    const std::string model = json::get_string(body, "model", "strata-llm");
    const std::string endpoint_id = json::get_string(body, "endpoint_id");
    const bool use_agnes = (agnes_ != nullptr && agnes_->is_loaded()) &&
                           (model == "agnes-3.1-flash" || (!strata_.is_attached() && endpoints_.empty() && endpoint_id.empty()));
    const JobRecord rec = sched_.submit({0, JobKind::Chat, use_agnes ? "agnes-3.1-flash" : model, body});
    if (rec.status == JobStatus::Rejected) {
      return {409, "Conflict", "application/json", Scheduler::record_to_json(rec)};
    }
    if (use_agnes) {
      const auto msgs = parse_chat_messages(body);
      if (msgs.empty()) {
        sched_.update_job(rec.id, JobStatus::Failed, "empty_messages");
        return {400, "Bad Request", "application/json", "{\"error\":\"messages_required\"}"};
      }
      const uint32_t max_tok = static_cast<uint32_t>(std::clamp<int64_t>(json::get_int(body, "max_tokens", 256), 1, 1024));
      sched_.update_job(rec.id, JobStatus::Running, "generating_native_agnes");
      omni::Agnes31GenerateParams params;
      params.max_new_tokens = max_tok;
      omni::Agnes31GenerateResult ares;
      {
        std::lock_guard<std::mutex> lock(agnes_mu_);
        ares = agnes_->generate_chat(msgs, params);
      }
      sched_.update_job(rec.id,
                        ares.ok ? JobStatus::Completed : JobStatus::Failed,
                        ares.ok ? "agnes_completed" : ares.error);
      if (!ares.ok) {
        return {500, "Internal Server Error", "application/json",
                "{\"error\":\"" + json::escape(ares.error) + "\"}"};
      }
      std::ostringstream os;
      os << "{\"id\":\"chatcmpl-agnes-" << rec.id << "\",\"object\":\"chat.completion\","
         << "\"model\":\"agnes-3.1-flash\","
         << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
         << json::escape(ares.text) << "\"},\"finish_reason\":\"stop\"}],"
         << "\"usage\":{\"prompt_tokens\":" << ares.prompt_tokens
         << ",\"completion_tokens\":" << ares.generated_tokens
         << ",\"total_tokens\":" << (ares.prompt_tokens + ares.generated_tokens) << "}}";
      return {200, "OK", "application/json", os.str()};
    }

    // Prefer EndpointRegistry (multi-endpoint LAN/Workstation router), fallback to StrataBridge.
    if (!endpoints_.empty() || !endpoint_id.empty()) {
      const auto target = endpoints_.resolve(endpoint_id, "primary");
      if (!target.has_value()) {
        sched_.update_job(rec.id, JobStatus::Failed, "endpoint_not_found");
        return {404, "Not Found", "application/json",
                "{\"error\":\"endpoint_not_found\",\"endpoint_id\":\"" + json::escape(endpoint_id) + "\"}"};
      }
      const std::string label = target->id;
      sched_.update_job(rec.id, JobStatus::Running, "proxying_to_" + label);
      const ProxyResponse px = endpoints_.chat_completion(endpoint_id, body);
      sched_.update_job(rec.id,
                        px.ok ? JobStatus::Completed : JobStatus::Failed,
                        px.ok ? ("completed:" + label) : (px.error.empty() ? "endpoint_error" : px.error));
      return {px.http_status, status_text_for(px.http_status), px.content_type, px.body};
    }

    if (!strata_.is_attached()) {
      sched_.update_job(rec.id, JobStatus::Failed, "strata_backend_not_attached");
      std::ostringstream os;
      os << "{\"error\":\"strata_backend_not_attached\","
         << "\"hint\":\"Pass --strata-url http://127.0.0.1:8080 when starting felsicd or register a LAN endpoint\","
         << "\"job\":" << Scheduler::record_to_json(rec) << "}";
      return {503, "Service Unavailable", "application/json", os.str()};
    }

    sched_.update_job(rec.id, JobStatus::Running, "proxying_to_strata");
    const ProxyResponse px = strata_.forward_chat_completion(body);
    sched_.update_job(rec.id,
                      px.ok ? JobStatus::Completed : JobStatus::Failed,
                      px.ok ? "strata_completed" : (px.error.empty() ? "strata_error" : px.error));
    return {px.http_status, status_text_for(px.http_status), px.content_type, px.body};
  }

  return {404, "Not Found", "application/json", "{\"error\":\"not_found\"}"};
}

bool HttpServer::run() {
  if (!is_loopback_host(cfg_.host) && cfg_.api_token.empty()) {
    std::cerr << "Refusing to bind non-loopback host '" << cfg_.host
              << "' without --api-token (or FELSIC_API_TOKEN env var).\n";
    return false;
  }
  if (!ensure_http_winsock()) {
    std::cerr << "Winsock initialization failed\n";
    return false;
  }

  socket_t ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (ls == kInvalidSocket) {
    std::cerr << "Failed to create listen socket\n";
    return false;
  }

  int opt = 1;
#ifdef _WIN32
  setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
  setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg_.port);
  if (inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
    std::cerr << "Invalid bind host: " << cfg_.host << "\n";
    close_socket(ls);
    return false;
  }

  if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    std::cerr << "Failed to bind " << cfg_.host << ":" << cfg_.port << "\n";
    close_socket(ls);
    return false;
  }

  if (listen(ls, 32) != 0) {
    std::cerr << "Failed to listen on " << cfg_.host << ":" << cfg_.port << "\n";
    close_socket(ls);
    return false;
  }

  sockaddr_in bound{};
#ifdef _WIN32
  int bound_len = sizeof(bound);
#else
  socklen_t bound_len = sizeof(bound);
#endif
  uint16_t actual_port = cfg_.port;
  if (getsockname(ls, reinterpret_cast<sockaddr*>(&bound), &bound_len) == 0) {
    actual_port = ntohs(bound.sin_port);
  }
  endpoints_.set_self_listen(cfg_.host, actual_port);
  listen_fd_.store(static_cast<intptr_t>(ls));
  running_.store(true);
  bound_port_.store(actual_port, std::memory_order_release);
  std::cout << "Felsic Studio UI  : http://" << cfg_.host << ":" << actual_port << "/\n";
  std::cout << "Strata LLM bridge : " << (strata_.is_attached() ? strata_.endpoint_url() : "unattached (--strata-url)") << "\n";
  std::cout << "Klein 9B media    : " << (media_.is_configured() ? "ready" : "unconfigured (--klein-*)") << "\n";
  std::cout << std::flush;

  const bool loopback_only = is_loopback_host(cfg_.host) && cfg_.api_token.empty();

  while (running_.load()) {
    sockaddr_in client_addr{};
#ifdef _WIN32
    int client_len = sizeof(client_addr);
#else
    socklen_t client_len = sizeof(client_addr);
#endif
    socket_t cs = accept(ls, reinterpret_cast<sockaddr*>(&client_addr), &client_len);
    if (cs == kInvalidSocket) {
      if (!running_.load()) break;
      continue;
    }

    active_handlers_.fetch_add(1);
    std::thread([this, cs, loopback_only, actual_port]() {
      struct HandlerGuard {
        std::atomic<int>& cnt;
        socket_t sock;
        ~HandlerGuard() {
          close_socket(sock);
          cnt.fetch_sub(1);
        }
      } guard{active_handlers_, cs};
      try {
#ifdef _WIN32
        const DWORD rcv_ms = 15000;
        setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_ms), sizeof(rcv_ms));
#else
        timeval tv{};
        tv.tv_sec = 15;
        tv.tv_usec = 0;
        setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
        std::string raw;
        char buf[4096];
        size_t header_end = std::string::npos;
        size_t content_length = 0;

        while (raw.size() < 32 * 1024 * 1024) {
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
              content_length = parse_content_length(raw.substr(0, header_end));
            }
          }
          if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_length) {
            break;
          }
        }

        if (header_end != std::string::npos) {
          if (raw.size() < header_end + 4 + content_length) {
            const std::string wire = build_http_response(
                408, "Request Timeout", "application/json", "{\"error\":\"incomplete_request_body\"}");
            send_all(cs, wire);
          } else {
            const std::string header_block = raw.substr(0, header_end);
            const std::string body = raw.substr(header_end + 4, content_length);
            const size_t line_end = header_block.find("\r\n");
            const std::string req_line = header_block.substr(0, line_end);
            std::istringstream rs(req_line);
            std::string method, full_path;
            rs >> method >> full_path;
            const size_t qpos = full_path.find('?');
            const std::string path = (qpos == std::string::npos) ? full_path : full_path.substr(0, qpos);

            const std::string host_hdr = parse_header_value(header_block, "host");
            const std::string req_origin = parse_header_value(header_block, "origin");
            const std::string auth_header = parse_header_value(header_block, "authorization");
            const std::string csrf_header = parse_header_value(header_block, "x-felsic-token");
            const bool forwarded_hop = !parse_header_value(header_block, "x-felsic-forwarded").empty();
            const bool csrf_ok = constant_time_equal(csrf_header, csrf_token_);

            if (loopback_only) {
              const bool allow_tunnel = !cfg_.api_token.empty();
              const std::string allowed_origin =
                  is_allowed_loopback_origin(req_origin, cfg_.host, actual_port, allow_tunnel) ? req_origin : "";
              if (!is_allowed_host_header(host_hdr, cfg_.host, actual_port, allow_tunnel)) {
                const std::string wire = build_http_response(
                    403, "Forbidden", "application/json", "{\"error\":\"host_not_allowed\"}");
                send_all(cs, wire);
              } else if (!req_origin.empty() && allowed_origin.empty()) {
                const std::string wire = build_http_response(
                    403, "Forbidden", "application/json", "{\"error\":\"origin_not_allowed\"}");
                send_all(cs, wire);
              } else {
                const HttpResponse resp = handle_request(method, path, body, auth_header, csrf_ok, forwarded_hop);
                const std::string wire = build_http_response(
                    resp.status, resp.status_text, resp.content_type, resp.body, allowed_origin);
                send_all(cs, wire);
              }
            } else {
              const HttpResponse resp = handle_request(method, path, body, auth_header, csrf_ok, forwarded_hop);
              const std::string wire = build_http_response(
                  resp.status, resp.status_text, resp.content_type, resp.body, "*");
              send_all(cs, wire);
            }
          }
        }
      } catch (...) {
        static constexpr char kErr500[] =
            "HTTP/1.1 500 Internal Server Error\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 33\r\n"
            "Connection: close\r\n\r\n"
            "{\"error\":\"internal_server_error\"}";
        size_t sent = 0;
        const size_t total = sizeof(kErr500) - 1;
        while (sent < total) {
#ifdef _WIN32
          const int n = send(cs, kErr500 + sent, static_cast<int>(total - sent), 0);
#elif defined(MSG_NOSIGNAL)
          const ssize_t n = send(cs, kErr500 + sent, total - sent, MSG_NOSIGNAL);
#else
          const ssize_t n = send(cs, kErr500 + sent, total - sent, 0);
#endif
          if (n <= 0) break;
          sent += static_cast<size_t>(n);
        }
      }
    }).detach();
  }

  stop();
  return true;
}

} // namespace felsic
