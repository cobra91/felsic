// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/strata_bridge.hpp"

#include "felsic/json_utils.hpp"
#include "felsic/llm/strata_engine.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#include <vector>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <winsock2.h>
  #include <ws2tcpip.h>
  #include <windows.h>
  #pragma comment(lib, "ws2_32.lib")
  using socket_t = SOCKET;
  static constexpr socket_t kInvalidSock = INVALID_SOCKET;
  static void close_sock(socket_t s) { closesocket(s); }
#else
  #include <arpa/inet.h>
  #include <netdb.h>
  #include <netinet/in.h>
  #include <signal.h>
  #include <sys/socket.h>
  #include <sys/time.h>
  #include <sys/wait.h>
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

bool StrataBridge::forward_chat_completion_stream(
    const std::string& body_json,
    const std::function<bool(int status, const std::string& content_type)>& on_headers,
    const std::function<bool(const char* data, size_t len)>& on_chunk,
    int& out_status,
    std::string& out_error) const {
  out_status = 502;
  out_error.clear();
  const std::string ep = endpoint_url();
  if (ep.empty()) {
    out_status = 503;
    out_error = "strata_backend_not_attached";
    return false;
  }

  std::string host;
  uint16_t port = 0;
  std::string base_path;
  if (!parse_endpoint_str(ep, host, port, base_path)) {
    out_status = 500;
    out_error = "invalid_strata_url";
    return false;
  }

  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  const std::string port_str = std::to_string(port);
  if (getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
    out_error = "strata_dns_failed";
    return false;
  }

  socket_t s = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
  if (s == kInvalidSock) {
    freeaddrinfo(res);
    out_error = "socket_create_failed";
    return false;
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
    out_error = "strata_unreachable";
    return false;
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
  req << "Connection: close\r\n\r\n" << body_json;

  if (!send_all_bytes(s, req.str())) {
    close_sock(s);
    out_error = "strata_send_failed";
    return false;
  }

  std::string pending;
  char buf[8192];
  bool got_headers = false;
  bool is_chunked = false;
  bool ok = true;

  // Incremental chunked-transfer decoder.
  size_t chunk_rem = 0;
  bool need_chunk_crlf = false;
  bool chunk_done = false;
  auto emit_decoded = [&]() -> bool {
    if (!is_chunked) {
      if (!pending.empty()) {
        if (!on_chunk(pending.data(), pending.size())) return false;
        pending.clear();
      }
      return true;
    }
    while (!chunk_done) {
      if (need_chunk_crlf) {
        if (pending.size() < 2) break;
        if (pending[0] != '\r' || pending[1] != '\n') {
          out_error = "strata_bad_chunk_terminator";
          return false;
        }
        pending.erase(0, 2);
        need_chunk_crlf = false;
      } else if (chunk_rem > 0) {
        if (pending.empty()) break;
        const size_t take = (std::min)(chunk_rem, pending.size());
        if (!on_chunk(pending.data(), take)) return false;
        pending.erase(0, take);
        chunk_rem -= take;
        if (chunk_rem == 0) {
          need_chunk_crlf = true;
        }
      } else {
        const size_t crlf = pending.find("\r\n");
        if (crlf == std::string::npos) break;
        std::string size_str = pending.substr(0, crlf);
        const size_t semi = size_str.find(';');
        if (semi != std::string::npos) size_str.resize(semi);
        while (!size_str.empty() && (size_str.back() == ' ' || size_str.back() == '\t')) size_str.pop_back();
        if (size_str.empty()) {
          out_error = "strata_bad_chunk_size";
          return false;
        }
        for (unsigned char c : size_str) {
          const bool is_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
          if (!is_hex) {
            out_error = "strata_bad_chunk_size";
            return false;
          }
        }
        unsigned long sz = 0;
        size_t parsed = 0;
        try {
          sz = std::stoul(size_str, &parsed, 16);
        } catch (...) {
          out_error = "strata_bad_chunk_size";
          return false;
        }
        if (parsed != size_str.size()) {
          out_error = "strata_bad_chunk_size";
          return false;
        }
        pending.erase(0, crlf + 2);
        if (sz == 0) {
          chunk_done = true;
          break;
        }
        chunk_rem = static_cast<size_t>(sz);
      }
    }
    return true;
  };

  bool recv_err = false;
  for (;;) {
#ifdef _WIN32
    const int n = recv(s, buf, sizeof(buf), 0);
#else
    const ssize_t n = recv(s, buf, sizeof(buf), 0);
#endif
    if (n < 0) { recv_err = true; break; }
    if (n == 0) break;
    pending.append(buf, static_cast<size_t>(n));
    if (!got_headers) {
      const size_t sep = pending.find("\r\n\r\n");
      if (sep == std::string::npos) {
        if (pending.size() > 64 * 1024) {
          out_error = "strata_header_too_large";
          ok = false;
          break;
        }
        continue;
      }
      const std::string headers = pending.substr(0, sep);
      pending.erase(0, sep + 4);
      const size_t first_end = headers.find("\r\n");
      const std::string status_line = (first_end == std::string::npos) ? headers : headers.substr(0, first_end);
      std::istringstream ss(status_line);
      std::string http_ver;
      int code = 502;
      ss >> http_ver >> code;
      out_status = code;
      const std::string ctype = extract_header_value(headers, "content-type");
      const std::string te = to_lower_copy(extract_header_value(headers, "transfer-encoding"));
      is_chunked = (te.find("chunked") != std::string::npos);
      got_headers = true;
      if (!on_headers(code, ctype.empty() ? "text/event-stream; charset=utf-8" : ctype)) {
        ok = false;
        break;
      }
    }
    if (!emit_decoded()) {
      ok = false;
      break;
    }
    if (is_chunked && chunk_done) break;
  }
  close_sock(s);
  if (!got_headers && out_error.empty()) {
    out_error = "strata_invalid_response";
    return false;
  }
  if (recv_err && !(is_chunked && chunk_done)) {
    if (out_error.empty()) out_error = "strata_recv_error";
    return false;
  }
  if (is_chunked && !chunk_done) {
    if (out_error.empty()) out_error = "strata_truncated_stream";
    return false;
  }
  return ok && (out_status >= 200 && out_status < 300);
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
#else
  constexpr std::array<const char*, 2> kNames = {"strata-server", "strata"};
#endif

  auto append_engine_candidates = [&](const fs::path& eng_dir) {
    std::error_code dir_ec;
    if (!fs::is_directory(eng_dir, dir_ec) || dir_ec) return;
    std::vector<fs::path> subdirs;
    for (fs::directory_iterator it(eng_dir, fs::directory_options::skip_permission_denied, dir_ec), end;
         !dir_ec && it != end; it.increment(dir_ec)) {
      std::error_code entry_ec;
      if (!it->is_directory(entry_ec) || entry_ec) continue;
      subdirs.push_back(it->path());
    }
    std::sort(subdirs.rbegin(), subdirs.rend());
    for (const auto& sd : subdirs) {
      for (const char* name : kNames) {
        candidates.emplace_back(sd / name);
      }
    }
  };

#ifdef _WIN32
  if (const char* local_app = std::getenv("LOCALAPPDATA")) {
    const fs::path base = fs::path(local_app) / "Strata";
    for (const char* name : kNames) {
      candidates.emplace_back(base / name);
    }
    append_engine_candidates(base / "components" / "engine");
  }
#else
  if (const char* home = std::getenv("HOME")) {
    for (const char* name : kNames) {
      candidates.emplace_back(fs::path(home) / ".local" / "bin" / name);
    }
    const char* xdg = std::getenv("XDG_DATA_HOME");
    const fs::path data_root = (xdg && xdg[0] != '\0') ? fs::path(xdg) : (fs::path(home) / ".local" / "share");
    append_engine_candidates(data_root / "Strata" / "components" / "engine");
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
  const std::string active_prof = active_profile_id();
  const char* state = attached ? "connected" : (binary_found ? "binary_ready" : "not_installed");
  std::ostringstream os;
  os << "{\"backend\":\"strata\",\"license\":\"MIT\",\"attached\":"
     << (attached ? "true" : "false")
     << ",\"endpoint\":\"" << json::escape(ep) << "\""
     << ",\"state\":\"" << state << "\""
     << ",\"active_profile\":\"" << json::escape(active_prof) << "\""
     << ",\"binary_found\":" << (binary_found ? "true" : "false")
     << ",\"install_url\":\"" << kInstallUrl << "\"}";
  return os.str();
}

namespace {

std::filesystem::path find_strata_components_root() {
  namespace fs = std::filesystem;
#ifdef _WIN32
  if (const char* local_app = std::getenv("LOCALAPPDATA"); local_app && *local_app != '\0') {
    return fs::path(local_app) / "Strata" / "components";
  }
#else
  if (const char* home = std::getenv("HOME"); home && *home != '\0') {
    const fs::path p1 = fs::path(home) / ".local" / "share" / "Strata" / "components";
    std::error_code ec;
    if (fs::is_directory(p1, ec)) return p1;
    return fs::path(home) / ".strata" / "components";
  }
#endif
  return {};
}

std::string find_newest_exe_in(const std::filesystem::path& dir, const std::string& filename) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_directory(dir, ec) || ec) return "";
  std::string best;
  std::string best_ver;
  for (fs::directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end;
       !ec && it != end; it.increment(ec)) {
    std::error_code iec;
    if (!it->is_directory(iec) || iec) continue;
    const fs::path candidate = it->path() / filename;
    if (fs::is_regular_file(candidate, iec) && !iec) {
      const std::string ver = it->path().filename().string();
      if (best.empty() || ver > best_ver) {
        best = candidate.string();
        best_ver = ver;
      }
    }
  }
  return best;
}

std::string resolve_component_exe(const std::string& comp_ref) {
  namespace fs = std::filesystem;
  const fs::path root = find_strata_components_root();
  if (root.empty()) return "";
#ifdef _WIN32
  const std::string ext = ".exe";
#else
  const std::string ext = "";
#endif
  if (comp_ref == "component:strata-engine") {
    return find_newest_exe_in(root / "engine", "strata" + ext);
  }
  if (comp_ref == "component:strata-q4-lite") {
    return find_newest_exe_in(root / "shapes" / "q4_lite" / "engine", "strata" + ext);
  }
  if (comp_ref == "component:strata-q4-lite/strata-vision") {
    return find_newest_exe_in(root / "shapes" / "q4_lite" / "engine", "strata-vision" + ext);
  }
  if (comp_ref == "component:strata-engine/strata-vision") {
    return find_newest_exe_in(root / "engine", "strata-vision" + ext);
  }
  if (comp_ref.rfind("component:strata-", 0) == 0) {
    const std::string name = comp_ref.substr(std::string("component:strata-").size());
    if (name.find_first_of("/\\.") != std::string::npos) return "";
    return find_newest_exe_in(root / "shapes" / name / "engine", "strata-" + name + ext);
  }
  return "";
}

std::string find_strata_python() {
  namespace fs = std::filesystem;
  const fs::path root = find_strata_components_root();
#ifdef _WIN32
  if (!root.empty()) {
    const std::string py = find_newest_exe_in(root / "control", "python/python.exe");
    if (!py.empty()) return py;
  }
  return "python.exe";
#else
  if (!root.empty()) {
    const std::string py = find_newest_exe_in(root / "control", "python/bin/python3");
    if (!py.empty()) return py;
  }
  return "python3";
#endif
}

std::string find_terminal_dir() {
  namespace fs = std::filesystem;
  std::error_code ec;
  auto has_server = [&](const fs::path& dir) -> bool {
    std::error_code fec;
    return fs::is_regular_file(dir / "serve" / "server.py", fec) && !fec;
  };
  const fs::path cwd = fs::current_path(ec);
  if (!ec) {
    fs::path cur = cwd;
    for (int depth = 0; depth < 6; ++depth) {
      const fs::path cand = cur / "third_party" / "strata" / "terminal";
      if (has_server(cand)) return cand.string();
      if (!cur.has_parent_path() || cur.parent_path() == cur) break;
      cur = cur.parent_path();
    }
  }
  const fs::path root = find_strata_components_root();
  if (!root.empty()) {
    const fs::path ctrl_dir = root / "control";
    std::error_code dir_ec;
    if (fs::is_directory(ctrl_dir, dir_ec) && !dir_ec) {
      std::vector<fs::path> subdirs;
      for (fs::directory_iterator it(ctrl_dir, fs::directory_options::skip_permission_denied, dir_ec), end;
           !dir_ec && it != end; it.increment(dir_ec)) {
        std::error_code eec;
        if (it->is_directory(eec) && !eec) subdirs.push_back(it->path());
      }
      std::sort(subdirs.rbegin(), subdirs.rend());
      for (const auto& sd : subdirs) {
        if (has_server(sd)) return sd.string();
      }
    }
  }
  return "";
}

void replace_first_json_string(std::string& text, const std::string& key, const std::string& new_val) {
  const std::string needle = "\"" + key + "\"";
  const size_t pos = text.find(needle);
  if (pos == std::string::npos) return;
  size_t after = pos + needle.size();
  while (after < text.size() && (text[after] == ' ' || text[after] == '\t' || text[after] == '\r' || text[after] == '\n')) ++after;
  if (after >= text.size() || text[after] != ':') return;
  ++after;
  while (after < text.size() && (text[after] == ' ' || text[after] == '\t' || text[after] == '\r' || text[after] == '\n')) ++after;
  if (after >= text.size() || text[after] != '"') return;
  size_t end = after + 1;
  while (end < text.size()) {
    if (text[end] == '\\' && end + 1 < text.size()) { end += 2; continue; }
    if (text[end] == '"') break;
    ++end;
  }
  if (end < text.size() && text[end] == '"') {
    text.replace(after + 1, end - after - 1, json::escape(new_val));
  }
}

void replace_all_component_refs(std::string& text) {
  static constexpr std::array<const char*, 9> kKnown = {
      "component:strata-q4-lite/strata-vision",
      "component:strata-engine/strata-vision",
      "component:strata-q4-lite",
      "component:strata-engine",
      "component:strata-glimmer",
      "component:strata-hy4",
      "component:strata-nemochonk",
      "component:strata-inkling2",
      "component:strata-dsv41",
  };
  for (const char* ref : kKnown) {
    const std::string resolved = resolve_component_exe(ref);
    if (resolved.empty()) continue;
    const std::string needle = std::string("\"") + ref + "\"";
    const std::string repl = "\"" + json::escape(resolved) + "\"";
    size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
      text.replace(pos, needle.size(), repl);
      pos += repl.size();
    }
  }
}

#ifdef _WIN32
std::string win_quote_arg(const std::string& arg) {
  if (!arg.empty() && arg.find_first_of(" \t\n\v\"") == std::string::npos) return arg;
  std::string out = "\"";
  size_t backslashes = 0;
  for (char c : arg) {
    if (c == '\\') {
      ++backslashes;
    } else if (c == '"') {
      out.append(backslashes * 2 + 1, '\\');
      out.push_back('"');
      backslashes = 0;
    } else {
      out.append(backslashes, '\\');
      out.push_back(c);
      backslashes = 0;
    }
  }
  out.append(backslashes * 2, '\\');
  out.push_back('"');
  return out;
}
#endif

std::filesystem::path find_private_runtime_dir() {
  namespace fs = std::filesystem;
  std::error_code ec;
#ifdef _WIN32
  if (const char* local_app = std::getenv("LOCALAPPDATA"); local_app && *local_app != '\0') {
    const fs::path d = fs::path(local_app) / "Felsic";
    fs::create_directories(d, ec);
    if (!ec) return d;
  }
#else
  fs::path d;
  if (const char* xdg = std::getenv("XDG_RUNTIME_DIR"); xdg && *xdg != '\0') {
    d = fs::path(xdg) / "felsic";
  } else if (const char* home = std::getenv("HOME"); home && *home != '\0') {
    d = fs::path(home) / ".cache" / "felsic";
  }
  if (!d.empty()) {
    fs::create_directories(d, ec);
    if (!ec) {
      fs::permissions(d, fs::perms::owner_all, fs::perm_options::replace, ec);
      return d;
    }
  }
#endif
  return {};
}

} // namespace

StrataBridge::~StrataBridge() {
  stop_managed_server();
}

std::string StrataBridge::active_profile_id() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return active_profile_id_;
}

void StrataBridge::stop_managed_server_locked() {
#ifdef _WIN32
  if (child_handle_ != nullptr) {
    HANDLE h = static_cast<HANDLE>(child_handle_);
    TerminateProcess(h, 0);
    WaitForSingleObject(h, 2000);
    CloseHandle(h);
    child_handle_ = nullptr;
  }
#else
  if (child_pid_ > 0) {
    const pid_t pid = static_cast<pid_t>(child_pid_);
    kill(pid, SIGTERM);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
    int status = 0;
    bool reaped = false;
    while (std::chrono::steady_clock::now() < deadline) {
      const pid_t r = waitpid(pid, &status, WNOHANG);
      if (r == pid || r < 0) {
        reaped = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    if (!reaped) {
      kill(pid, SIGKILL);
      (void)waitpid(pid, &status, 0);
    }
    child_pid_ = -1;
  }
#endif
  if (!managed_endpoint_.empty() && cfg_.endpoint_url == managed_endpoint_) {
    cfg_.endpoint_url.clear();
  }
  managed_endpoint_.clear();
  active_profile_id_.clear();
}

void StrataBridge::stop_managed_server() {
  std::lock_guard<std::mutex> lock(mutex_);
  stop_managed_server_locked();
}

bool StrataBridge::launch_profile(const std::string& profile_id, int /*gpu_index*/, std::string& error) {
  if (profile_id.empty()) {
    error = "profile_id_required";
    return false;
  }
  const auto profiles = llm::StrataInProcessEngine::discover_install_profiles();
  const llm::StrataInstallProfile* found = nullptr;
  for (const auto& p : profiles) {
    if (p.id == profile_id) {
      found = &p;
      break;
    }
  }
  if (!found) {
    error = "profile_not_found";
    return false;
  }

  const std::string term_dir = find_terminal_dir();
  if (term_dir.empty()) {
    error = "strata_terminal_dir_not_found";
    return false;
  }
  const std::string py_exe = find_strata_python();

  std::ifstream in(found->config_path, std::ios::binary);
  if (!in.is_open()) {
    error = "cannot_open_profile_config";
    return false;
  }
  std::string cfg_text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (cfg_text.empty()) {
    error = "empty_profile_config";
    return false;
  }

  replace_all_component_refs(cfg_text);
  constexpr int kManagedPort = 8088;
  namespace fs = std::filesystem;
  const fs::path rt_dir = find_private_runtime_dir();
  if (rt_dir.empty()) {
    error = "private_runtime_dir_unavailable";
    return false;
  }
  const fs::path cfg_out = rt_dir / "felsic_strata_managed.json";
  const fs::path log_out = rt_dir / "felsic_strata_managed.log";
  replace_first_json_string(cfg_text, "log", log_out.string());

  std::lock_guard<std::mutex> lock(mutex_);
  stop_managed_server_locked();

  {
    std::ofstream out(cfg_out, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
      error = "cannot_write_temp_config";
      return false;
    }
    out.write(cfg_text.data(), static_cast<std::streamsize>(cfg_text.size()));
    if (!out.good()) {
      error = "write_temp_config_failed";
      return false;
    }
  }

#ifdef _WIN32
  std::string cmdline = win_quote_arg(py_exe) +
      " -m serve.server --engine strata --config " + win_quote_arg(cfg_out.string()) +
      " --host 127.0.0.1 --port " + std::to_string(kManagedPort) + " --no-api-key";
  std::vector<char> mutable_cmd(cmdline.begin(), cmdline.end());
  mutable_cmd.push_back('\0');
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  BOOL ok = CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE,
                           CREATE_NO_WINDOW, nullptr, term_dir.c_str(), &si, &pi);
  if (!ok) {
    error = "spawn_strata_failed";
    return false;
  }
  CloseHandle(pi.hThread);
  child_handle_ = pi.hProcess;
#else
  const std::string port_s = std::to_string(kManagedPort);
  pid_t pid = fork();
  if (pid < 0) {
    error = "fork_strata_failed";
    return false;
  }
  if (pid == 0) {
    if (chdir(term_dir.c_str()) != 0) _exit(126);
    execlp(py_exe.c_str(), py_exe.c_str(), "-m", "serve.server",
           "--engine", "strata", "--config", cfg_out.c_str(),
           "--host", "127.0.0.1", "--port", port_s.c_str(),
           "--no-api-key", static_cast<char*>(nullptr));
    _exit(127);
  }
  child_pid_ = static_cast<int>(pid);
#endif

  managed_endpoint_ = "http://127.0.0.1:" + std::to_string(kManagedPort);
  cfg_.endpoint_url = managed_endpoint_;
  active_profile_id_ = profile_id;
  return true;
}

} // namespace felsic
