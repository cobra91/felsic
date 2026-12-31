// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/strata_bridge.hpp"

#include "felsic/json_utils.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <vector>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <winsock2.h>
  #include <ws2tcpip.h>
  #pragma comment(lib, "ws2_32.lib")
  using socket_t = SOCKET;
  static constexpr socket_t kInvalidSock = INVALID_SOCKET;
  static void close_sock(socket_t s) { closesocket(s); }
#else
  #include <arpa/inet.h>
  #include <netdb.h>
  #include <netinet/in.h>
  #include <sys/socket.h>
  #include <sys/time.h>
  #include <unistd.h>
  using socket_t = int;
  static constexpr socket_t kInvalidSock = -1;
  static void close_sock(socket_t s) { close(s); }
#endif

namespace felsic {

namespace {

std::string to_lower_copy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

std::string extract_header_value(const std::string& headers, const std::string& name_lower) {
  std::istringstream is(headers);
  std::string line;
  while (std::getline(is, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const size_t colon = line.find(':');
    if (colon == std::string::npos) continue;
    if (to_lower_copy(line.substr(0, colon)) == name_lower) {
      std::string val = line.substr(colon + 1);
      while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.erase(val.begin());
      return val;
    }
  }
  return "";
}

std::string decode_chunked(const std::string& raw) {
  std::string out;
  size_t pos = 0;
  while (pos < raw.size()) {
    const size_t line_end = raw.find("\r\n", pos);
    if (line_end == std::string::npos) break;
    const std::string size_str = raw.substr(pos, line_end - pos);
    char* end = nullptr;
    const unsigned long chunk_sz = std::strtoul(size_str.c_str(), &end, 16);
    if (end == size_str.c_str() || chunk_sz == 0) break;
    pos = line_end + 2;
    if (pos + chunk_sz > raw.size()) {
      out.append(raw.data() + pos, raw.size() - pos);
      break;
    }
    out.append(raw.data() + pos, chunk_sz);
    pos += chunk_sz;
    if (pos + 2 <= raw.size() && raw[pos] == '\r' && raw[pos + 1] == '\n') {
      pos += 2;
    }
  }
  return out;
}

bool send_all_bytes(socket_t s, const std::string& data) {
  size_t sent = 0;
  while (sent < data.size()) {
    const int chunk = static_cast<int>(std::min<size_t>(data.size() - sent, 65536));
#ifdef _WIN32
    const int n = send(s, data.data() + sent, chunk, 0);
#else
    const ssize_t n = send(s, data.data() + sent, static_cast<size_t>(chunk), 0);
#endif
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

} // namespace

StrataBridge::StrataBridge(StrataBridgeConfig cfg) : cfg_(std::move(cfg)) {
  while (!cfg_.endpoint_url.empty() && cfg_.endpoint_url.back() == '/') {
    cfg_.endpoint_url.pop_back();
  }
}

bool StrataBridge::is_attached() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return !cfg_.endpoint_url.empty();
}

std::string StrataBridge::endpoint_url() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return cfg_.endpoint_url;
}

bool StrataBridge::parse_endpoint_str(const std::string& url_in,
                                      std::string& host,
                                      uint16_t& port,
                                      std::string& base_path) {
  if (url_in.empty() || url_in.size() > 512) return false;
  for (unsigned char c : url_in) {
    if (c <= 0x20 || c == 0x7F || c == '\\') return false;
  }
  std::string url = url_in;
  const std::string prefix = "http://";
  if (url.rfind(prefix, 0) == 0) {
    url = url.substr(prefix.size());
  } else if (url.rfind("https://", 0) == 0) {
    return false;
  }
  const size_t slash = url.find('/');
  std::string hostport = (slash == std::string::npos) ? url : url.substr(0, slash);
  base_path = (slash == std::string::npos) ? "" : url.substr(slash);

  if (!hostport.empty() && hostport.front() == '[') {
    const size_t rb = hostport.find(']');
    if (rb == std::string::npos) return false;
    host = hostport.substr(1, rb - 1);
    if (rb + 1 < hostport.size() && hostport[rb + 1] == ':') {
      const int p = std::atoi(hostport.substr(rb + 2).c_str());
      if (p <= 0 || p > 65535) return false;
      port = static_cast<uint16_t>(p);
    } else if (rb + 1 == hostport.size()) {
      port = 80;
    } else {
      return false;
    }
    return !host.empty();
  }

  const size_t colon = hostport.rfind(':');
  if (colon == std::string::npos) {
    host = hostport;
    port = 80;
  } else {
    host = hostport.substr(0, colon);
    const int p = std::atoi(hostport.substr(colon + 1).c_str());
    if (p <= 0 || p > 65535) return false;
    port = static_cast<uint16_t>(p);
  }
  return !host.empty();
}

bool StrataBridge::parse_endpoint(std::string& host, uint16_t& port, std::string& base_path) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return parse_endpoint_str(cfg_.endpoint_url, host, port, base_path);
}

bool StrataBridge::is_loopback_url(const std::string& url) {
  if (url.rfind("http://", 0) != 0) return false;
  std::string host;
  uint16_t port = 0;
  std::string base_path;
  if (!parse_endpoint_str(url, host, port, base_path)) return false;
  const std::string h = to_lower_copy(host);
  return h == "127.0.0.1" || h == "localhost";
}

static bool is_safe_header_token(const std::string& s) noexcept {
  for (unsigned char c : s) {
    if (c <= 0x20u || c >= 0x7Fu) return false;
  }
  return true;
}

std::string StrataBridge::api_key() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return cfg_.api_key;
}

bool StrataBridge::set_endpoint_url(const std::string& url) {
  std::string trimmed = url;
  while (!trimmed.empty() && trimmed.back() == '/') {
    trimmed.pop_back();
  }
  std::string host;
  uint16_t port = 0;
  std::string base_path;
  if (!parse_endpoint_str(trimmed, host, port, base_path)) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  cfg_.endpoint_url = std::move(trimmed);
  return true;
}

ProxyResponse StrataBridge::forward_chat_completion(const std::string& body_json) const {
  ProxyResponse resp;
  const std::string ep = endpoint_url();
  if (ep.empty()) {
    resp.http_status = 503;
    resp.error = "strata_backend_not_attached";
    resp.body = "{\"error\":\"strata_backend_not_attached\"}";
    return resp;
  }

  std::string host;
  uint16_t port = 0;
  std::string base_path;
  if (!parse_endpoint_str(ep, host, port, base_path)) {
    resp.http_status = 500;
    resp.error = "invalid_strata_url";
    resp.body = "{\"error\":\"invalid_strata_url\",\"hint\":\"Expected http://host:port\"}";
    return resp;
  }

  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  const std::string port_str = std::to_string(port);
  if (getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
    resp.http_status = 502;
    resp.error = "strata_dns_failed";
    resp.body = "{\"error\":\"strata_dns_failed\"}";
    return resp;
  }

  socket_t s = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
  if (s == kInvalidSock) {
    freeaddrinfo(res);
    resp.http_status = 502;
    resp.error = "socket_create_failed";
    resp.body = "{\"error\":\"socket_create_failed\"}";
    return resp;
  }

#ifdef _WIN32
  const DWORD timeout = static_cast<DWORD>(cfg_.timeout_ms);
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
#else
  timeval tv{};
  tv.tv_sec = cfg_.timeout_ms / 1000;
  tv.tv_usec = (cfg_.timeout_ms % 1000) * 1000;
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif

  if (connect(s, res->ai_addr, static_cast<int>(res->ai_addrlen)) != 0) {
    close_sock(s);
    freeaddrinfo(res);
    resp.http_status = 502;
    resp.error = "strata_unreachable";
    resp.body = "{\"error\":\"strata_unreachable\",\"endpoint\":\"" + json::escape(ep) + "\"}";
    return resp;
  }
  freeaddrinfo(res);

  const std::string target_path = base_path + "/v1/chat/completions";
  const std::string key = api_key();
  std::ostringstream req;
  req << "POST " << target_path << " HTTP/1.1\r\n"
      << "Host: " << host << ":" << port << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body_json.size() << "\r\n";
  if (!key.empty() && is_safe_header_token(key)) {
    req << "Authorization: Bearer " << key << "\r\n";
  }
  req << "Connection: close\r\n"
      << "\r\n"
      << body_json;

  if (!send_all_bytes(s, req.str())) {
    close_sock(s);
    resp.http_status = 502;
    resp.error = "strata_send_failed";
    resp.body = "{\"error\":\"strata_send_failed\"}";
    return resp;
  }

  std::string raw;
  char buf[8192];
  for (;;) {
#ifdef _WIN32
    const int n = recv(s, buf, sizeof(buf), 0);
#else
    const ssize_t n = recv(s, buf, sizeof(buf), 0);
#endif
    if (n <= 0) break;
    raw.append(buf, static_cast<size_t>(n));
    if (raw.size() > 16 * 1024 * 1024) break;
  }
  close_sock(s);

  const size_t sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) {
    resp.http_status = 502;
    resp.error = "strata_invalid_response";
    resp.body = "{\"error\":\"strata_invalid_response\"}";
    return resp;
  }

  const std::string headers = raw.substr(0, sep);
  std::string body = raw.substr(sep + 4);

  const size_t first_line_end = headers.find("\r\n");
  const std::string status_line = (first_line_end == std::string::npos) ? headers : headers.substr(0, first_line_end);
  std::istringstream ss(status_line);
  std::string http_ver;
  int code = 502;
  ss >> http_ver >> code;

  const std::string ctype = extract_header_value(headers, "content-type");
  const std::string te = to_lower_copy(extract_header_value(headers, "transfer-encoding"));
  if (te.find("chunked") != std::string::npos) {
    body = decode_chunked(body);
  }

  resp.ok = (code >= 200 && code < 300);
  resp.http_status = code;
  resp.content_type = ctype.empty() ? "application/json" : ctype;
  resp.body = std::move(body);
  return resp;
}

ProxyResponse StrataBridge::forward_get_models() const {
  ProxyResponse resp;
  const std::string ep = endpoint_url();
  if (ep.empty()) {
    resp.http_status = 503;
    resp.error = "strata_backend_not_attached";
    resp.body = "{\"error\":\"strata_backend_not_attached\"}";
    return resp;
  }

  std::string host;
  uint16_t port = 0;
  std::string base_path;
  if (!parse_endpoint_str(ep, host, port, base_path)) {
    resp.http_status = 500;
    resp.error = "invalid_strata_url";
    resp.body = "{\"error\":\"invalid_strata_url\"}";
    return resp;
  }

  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  const std::string port_str = std::to_string(port);
  if (getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
    resp.http_status = 502;
    resp.error = "strata_dns_failed";
    resp.body = "{\"error\":\"strata_dns_failed\"}";
    return resp;
  }

  socket_t s = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
  if (s == kInvalidSock) {
    freeaddrinfo(res);
    resp.http_status = 502;
    resp.error = "socket_create_failed";
    resp.body = "{\"error\":\"socket_create_failed\"}";
    return resp;
  }

#ifdef _WIN32
  const DWORD timeout = 5000;
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
#else
  timeval tv{};
  tv.tv_sec = 5;
  tv.tv_usec = 0;
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif

  if (connect(s, res->ai_addr, static_cast<int>(res->ai_addrlen)) != 0) {
    close_sock(s);
    freeaddrinfo(res);
    resp.http_status = 502;
    resp.error = "strata_unreachable";
    resp.body = "{\"error\":\"strata_unreachable\",\"endpoint\":\"" + json::escape(ep) + "\"}";
    return resp;
  }
  freeaddrinfo(res);

  const std::string target_path = base_path + "/v1/models";
  const std::string key = api_key();
  std::ostringstream req;
  req << "GET " << target_path << " HTTP/1.1\r\n"
      << "Host: " << host << ":" << port << "\r\n";
  if (!key.empty() && is_safe_header_token(key)) {
    req << "Authorization: Bearer " << key << "\r\n";
  }
  req << "Connection: close\r\n"
      << "\r\n";

  if (!send_all_bytes(s, req.str())) {
    close_sock(s);
    resp.http_status = 502;
    resp.error = "strata_send_failed";
    resp.body = "{\"error\":\"strata_send_failed\"}";
    return resp;
  }

  std::string raw;
  char buf[8192];
  for (;;) {
#ifdef _WIN32
    const int n = recv(s, buf, sizeof(buf), 0);
#else
    const ssize_t n = recv(s, buf, sizeof(buf), 0);
#endif
    if (n <= 0) break;
    raw.append(buf, static_cast<size_t>(n));
    if (raw.size() > 2 * 1024 * 1024) break;
  }
  close_sock(s);

  const size_t sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) {
    resp.http_status = 502;
    resp.error = "strata_invalid_response";
    resp.body = "{\"error\":\"strata_invalid_response\"}";
    return resp;
  }

  const std::string headers = raw.substr(0, sep);
  std::string body = raw.substr(sep + 4);
  const size_t first_line_end = headers.find("\r\n");
  const std::string status_line = (first_line_end == std::string::npos) ? headers : headers.substr(0, first_line_end);
  std::istringstream ss(status_line);
  std::string http_ver;
  int code = 502;
  ss >> http_ver >> code;

  const std::string ctype = extract_header_value(headers, "content-type");
  const std::string te = to_lower_copy(extract_header_value(headers, "transfer-encoding"));
  if (te.find("chunked") != std::string::npos) {
    body = decode_chunked(body);
  }

  resp.ok = (code >= 200 && code < 300);
  resp.http_status = code;
  resp.content_type = ctype.empty() ? "application/json" : ctype;
  resp.body = std::move(body);
  return resp;
}

bool StrataBridge::probe_endpoint(const std::string& url, int timeout_ms) {
  StrataBridgeConfig tmp;
  tmp.endpoint_url = url;
  StrataBridge bridge(tmp);
  std::string host;
  uint16_t port = 0;
  std::string base_path;
  if (!bridge.parse_endpoint(host, port, base_path)) return false;

  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  const std::string port_str = std::to_string(port);
  if (getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
    return false;
  }

  socket_t s = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
  if (s == kInvalidSock) {
    freeaddrinfo(res);
    return false;
  }

#ifdef _WIN32
  const DWORD timeout = static_cast<DWORD>((std::max)(timeout_ms, 100));
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
#else
  timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif

  const bool connected = (connect(s, res->ai_addr, static_cast<int>(res->ai_addrlen)) == 0);
  close_sock(s);
  freeaddrinfo(res);
  return connected;
}

std::string StrataBridge::discover_binary() {
  namespace fs = std::filesystem;
  std::vector<fs::path> candidates;

#ifdef _WIN32
  constexpr std::array<const char*, 2> kNames = {"strata-server.exe", "strata.exe"};
  if (const char* local_app = std::getenv("LOCALAPPDATA")) {
    for (const char* name : kNames) {
      candidates.emplace_back(fs::path(local_app) / "Strata" / name);
    }
  }
#else
  constexpr std::array<const char*, 2> kNames = {"strata-server", "strata"};
  if (const char* home = std::getenv("HOME")) {
    for (const char* name : kNames) {
      candidates.emplace_back(fs::path(home) / ".local" / "bin" / name);
    }
  }
#endif

  for (const char* name : kNames) {
    std::error_code cwd_ec;
    const fs::path cwd = fs::current_path(cwd_ec);
    if (!cwd_ec) {
      candidates.emplace_back(cwd / name);
      candidates.emplace_back(cwd / "build" / name);
      candidates.emplace_back(cwd / "build" / "Release" / name);
      candidates.emplace_back(cwd / "third_party" / "strata" / "build" / name);
      candidates.emplace_back(cwd / "third_party" / "strata" / "build" / "Release" / name);
      candidates.emplace_back(cwd / "build-strata" / "third_party" / "strata" / "engine" / name);
      candidates.emplace_back(cwd / "build-strata" / "third_party" / "strata" / "engine" / "Release" / name);
    }
  }

  for (const auto& p : candidates) {
    std::error_code ec;
    if (fs::exists(p, ec) && fs::is_regular_file(p, ec)) {
      return p.string();
    }
  }
  return "";
}

bool StrataBridge::auto_attach_local() {
  const std::string ep = endpoint_url();
  if (!ep.empty()) {
    // Respect an explicitly configured --strata-url; never silently replace it with another listener.
    return probe_endpoint(ep, 400);
  }
  constexpr std::array<const char*, 3> kCandidates = {
      "http://127.0.0.1:8080",
      "http://127.0.0.1:8081",
      "http://127.0.0.1:11434",
  };
  for (const char* url : kCandidates) {
    if (probe_endpoint(url, 300)) {
      set_endpoint_url(url);
      return true;
    }
  }
  return false;
}

std::string StrataBridge::status_json() const {
  const std::string ep = endpoint_url();
  const bool attached = !ep.empty();
  const bool binary_found = !discover_binary().empty();
  const char* state = attached ? "connected" : (binary_found ? "binary_ready" : "not_installed");
  std::ostringstream os;
  os << "{\"backend\":\"strata\",\"license\":\"MIT\",\"attached\":"
     << (attached ? "true" : "false")
     << ",\"endpoint\":\"" << json::escape(ep) << "\""
     << ",\"state\":\"" << state << "\""
     << ",\"binary_found\":" << (binary_found ? "true" : "false")
     << ",\"install_url\":\"" << kInstallUrl << "\"}";
  return os.str();
}

} // namespace felsic
