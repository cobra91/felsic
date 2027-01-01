// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/endpoint_registry.hpp"

#include "felsic/json_utils.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <unordered_set>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <winsock2.h>
  #include <ws2tcpip.h>
  #pragma comment(lib, "ws2_32.lib")
  using ep_socket_t = SOCKET;
  static constexpr ep_socket_t kEpInvalidSock = INVALID_SOCKET;
  static void ep_close_sock(ep_socket_t s) { closesocket(s); }
  static bool ensure_ep_winsock() {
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
  #include <fcntl.h>
  #include <netdb.h>
  #include <netinet/in.h>
  #include <poll.h>
  #include <sys/socket.h>
  #include <sys/time.h>
  #include <unistd.h>
  using ep_socket_t = int;
  static constexpr ep_socket_t kEpInvalidSock = -1;
  static void ep_close_sock(ep_socket_t s) { close(s); }
  static bool ensure_ep_winsock() { return true; }
#endif

namespace felsic {

namespace {

std::string ep_to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

std::string ep_extract_header(const std::string& headers, const std::string& name_lower) {
  std::istringstream is(headers);
  std::string line;
  while (std::getline(is, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const size_t colon = line.find(':');
    if (colon == std::string::npos) continue;
    if (ep_to_lower(line.substr(0, colon)) == name_lower) {
      std::string val = line.substr(colon + 1);
      while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.erase(val.begin());
      return val;
    }
  }
  return "";
}

std::string ep_decode_chunked(const std::string& raw) {
  std::string out;
  size_t pos = 0;
  while (pos < raw.size()) {
    const size_t line_end = raw.find("\r\n", pos);
    if (line_end == std::string::npos) break;
    std::string size_str = raw.substr(pos, line_end - pos);
    const size_t semi = size_str.find(';');
    if (semi != std::string::npos) size_str.resize(semi);
    while (!size_str.empty() && (size_str.front() == ' ' || size_str.front() == '\t')) size_str.erase(size_str.begin());
    while (!size_str.empty() && (size_str.back() == ' ' || size_str.back() == '\t')) size_str.pop_back();
    if (size_str.empty()) break;
    bool all_hex = true;
    for (unsigned char c : size_str) {
      if (!std::isxdigit(c)) {
        all_hex = false;
        break;
      }
    }
    if (!all_hex) break;
    char* end = nullptr;
    errno = 0;
    const unsigned long long chunk_sz = std::strtoull(size_str.c_str(), &end, 16);
    if (end == size_str.c_str() || *end != '\0' || errno == ERANGE || chunk_sz == 0) break;
    pos = line_end + 2;
    if (pos >= raw.size()) break;
    const size_t remaining = raw.size() - pos;
    if (chunk_sz > static_cast<unsigned long long>(remaining)) {
      out.append(raw.data() + pos, remaining);
      break;
    }
    const size_t take = static_cast<size_t>(chunk_sz);
    out.append(raw.data() + pos, take);
    pos += take;
    if (pos + 2 <= raw.size() && raw[pos] == '\r' && raw[pos + 1] == '\n') {
      pos += 2;
    }
  }
  return out;
}

bool ep_send_all(ep_socket_t s, const std::string& data) {
  size_t sent = 0;
  while (sent < data.size()) {
    const int chunk = static_cast<int>(std::min<size_t>(data.size() - sent, 65536));
#ifdef _WIN32
    const int n = send(s, data.data() + sent, chunk, 0);
#elif defined(MSG_NOSIGNAL)
    const ssize_t n = send(s, data.data() + sent, static_cast<size_t>(chunk), MSG_NOSIGNAL);
#else
    const ssize_t n = send(s, data.data() + sent, static_cast<size_t>(chunk), 0);
#endif
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

std::string normalize_url(std::string url) {
  while (!url.empty() && std::isspace(static_cast<unsigned char>(url.front()))) url.erase(url.begin());
  while (!url.empty() && std::isspace(static_cast<unsigned char>(url.back()))) url.pop_back();
  while (!url.empty() && url.back() == '/') url.pop_back();
  return url;
}

bool is_safe_header_token(const std::string& s) {
  for (unsigned char c : s) {
    if (c <= 0x20 || c >= 0x7F || c == '\\') return false;
  }
  return true;
}

bool is_allowed_lan_ipv4(uint32_t ip_net_order) {
  const uint32_t ip = ntohl(ip_net_order);
  const uint8_t a = static_cast<uint8_t>((ip >> 24) & 0xFFu);
  const uint8_t b = static_cast<uint8_t>((ip >> 16) & 0xFFu);
  if (a == 127) return true;                          // 127.0.0.0/8 loopback
  if (a == 10) return true;                           // 10.0.0.0/8 RFC1918
  if (a == 172 && b >= 16 && b <= 31) return true;    // 172.16.0.0/12 RFC1918
  if (a == 192 && b == 168) return true;              // 192.168.0.0/16 RFC1918
  if (a == 100 && b >= 64 && b <= 127) return true;   // 100.64.0.0/10 CGNAT / Tailscale
  return false; // Rejects 0.0.0.0/8, 169.254.0.0/16 link-local, multicast, and public IPs on plaintext HTTP
}

bool ep_connect_with_timeout(ep_socket_t s, const sockaddr* addr, int addrlen, int timeout_ms) {
#ifdef _WIN32
  u_long nonblock = 1;
  if (ioctlsocket(s, FIONBIO, &nonblock) != 0) return false;
  const int rc = connect(s, addr, addrlen);
  if (rc != 0) {
    const int err = WSAGetLastError();
    if (err != WSAEWOULDBLOCK && err != WSAEINPROGRESS) return false;
    fd_set wfds, efds;
    FD_ZERO(&wfds);
    FD_ZERO(&efds);
    FD_SET(s, &wfds);
    FD_SET(s, &efds);
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    const int sel = select(0, nullptr, &wfds, &efds, &tv);
    if (sel <= 0 || FD_ISSET(s, &efds) || !FD_ISSET(s, &wfds)) return false;
    int so_err = 0;
    int so_len = sizeof(so_err);
    if (getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &so_len) != 0 || so_err != 0) {
      return false;
    }
  }
  nonblock = 0;
  ioctlsocket(s, FIONBIO, &nonblock);
  return true;
#else
  const int flags = fcntl(s, F_GETFL, 0);
  if (flags < 0 || fcntl(s, F_SETFL, flags | O_NONBLOCK) < 0) return false;
  const int rc = connect(s, addr, static_cast<socklen_t>(addrlen));
  if (rc != 0) {
    if (errno != EINPROGRESS) {
      fcntl(s, F_SETFL, flags);
      return false;
    }
    struct pollfd pfd{};
    pfd.fd = s;
    pfd.events = POLLOUT;
    const int pr = poll(&pfd, 1, timeout_ms);
    if (pr <= 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) || !(pfd.revents & POLLOUT)) {
      fcntl(s, F_SETFL, flags);
      return false;
    }
    int so_err = 0;
    socklen_t so_len = sizeof(so_err);
    if (getsockopt(s, SOL_SOCKET, SO_ERROR, &so_err, &so_len) != 0 || so_err != 0) {
      fcntl(s, F_SETFL, flags);
      return false;
    }
  }
  fcntl(s, F_SETFL, flags);
  return true;
#endif
}

} // namespace

bool EndpointRegistry::is_valid_id(const std::string& id) {
  if (id.empty() || id.size() > 64) return false;
  for (unsigned char c : id) {
    if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) {
      return false;
    }
  }
  return true;
}

bool EndpointRegistry::parse_http_url(const std::string& raw_url,
                                      std::string& host,
                                      uint16_t& port,
                                      std::string& base_path) {
  std::string url = normalize_url(raw_url);
  if (url.empty() || !is_safe_header_token(url)) return false;
  if (url.rfind("http://", 0) == 0) {
    url = url.substr(7);
  } else if (url.rfind("https://", 0) == 0) {
    return false; // Plain HTTP LAN/local endpoints supported natively without OpenSSL dependency
  } else if (url.find("://") != std::string::npos) {
    return false;
  }

  const size_t slash = url.find('/');
  std::string hostport = (slash == std::string::npos) ? url : url.substr(0, slash);
  base_path = (slash == std::string::npos) ? "" : url.substr(slash);

  // Trim trailing /v1 if user pasted http://host:port/v1 so we don't double-prefix /v1/v1/...
  if (base_path == "/v1") {
    base_path.clear();
  } else if (base_path.size() > 3 && base_path.substr(base_path.size() - 3) == "/v1") {
    base_path.resize(base_path.size() - 3);
  }

  const size_t colon = hostport.rfind(':');
  if (colon == std::string::npos) {
    host = hostport;
    port = 80;
  } else {
    host = hostport.substr(0, colon);
    const std::string port_s = hostport.substr(colon + 1);
    if (port_s.empty() || port_s.size() > 5) return false;
    for (unsigned char c : port_s) {
      if (!std::isdigit(c)) return false;
    }
    const int p = std::atoi(port_s.c_str());
    if (p <= 0 || p > 65535) return false;
    port = static_cast<uint16_t>(p);
  }
  if (host.empty() || host.find('@') != std::string::npos) return false;
  return true;
}

ProxyResponse EndpointRegistry::http_request(const std::string& url,
                                             const std::string& method,
                                             const std::string& sub_path,
                                             const std::string& body,
                                             const std::string& api_key,
                                             int timeout_ms) {
  ProxyResponse resp;
  std::string host;
  uint16_t port = 0;
  std::string base_path;
  if (!parse_http_url(url, host, port, base_path) || !is_safe_header_token(sub_path) ||
      (!api_key.empty() && !is_safe_header_token(api_key))) {
    resp.http_status = 400;
    resp.error = "invalid_endpoint_url";
    resp.body = "{\"error\":\"invalid_endpoint_url\",\"hint\":\"Expected http://host:port with valid header characters\"}";
    return resp;
  }

  if (!ensure_ep_winsock()) {
    resp.http_status = 502;
    resp.error = "winsock_init_failed";
    resp.body = "{\"error\":\"winsock_init_failed\"}";
    return resp;
  }

  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  const std::string port_str = std::to_string(port);
  if (getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
    resp.http_status = 502;
    resp.error = "endpoint_dns_failed";
    resp.body = "{\"error\":\"endpoint_dns_failed\",\"host\":\"" + json::escape(host) + "\"}";
    return resp;
  }

  // Validate every resolved IPv4 address against loopback / private LAN allowlist (blocks SSRF / metadata)
  for (addrinfo* cur = res; cur != nullptr; cur = cur->ai_next) {
    if (cur->ai_family != AF_INET || cur->ai_addrlen < sizeof(sockaddr_in)) continue;
    const auto* sin = reinterpret_cast<const sockaddr_in*>(cur->ai_addr);
    if (!is_allowed_lan_ipv4(sin->sin_addr.s_addr)) {
      freeaddrinfo(res);
      resp.http_status = 403;
      resp.error = "endpoint_ip_blocked";
      resp.body = "{\"error\":\"endpoint_ip_blocked\",\"hint\":\"Plain HTTP endpoints are restricted to localhost and private LAN ranges\"}";
      return resp;
    }
  }

  ep_socket_t s = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
  if (s == kEpInvalidSock) {
    freeaddrinfo(res);
    resp.http_status = 502;
    resp.error = "socket_create_failed";
    resp.body = "{\"error\":\"socket_create_failed\"}";
    return resp;
  }

  const int eff_timeout = std::clamp(timeout_ms, 500, 600000);
  const int connect_timeout = std::clamp(eff_timeout, 500, 10000);
  if (!ep_connect_with_timeout(s, res->ai_addr, static_cast<int>(res->ai_addrlen), connect_timeout)) {
    ep_close_sock(s);
    freeaddrinfo(res);
    resp.http_status = 502;
    resp.error = "endpoint_unreachable";
    resp.body = "{\"error\":\"endpoint_unreachable\",\"endpoint\":\"" + json::escape(url) + "\"}";
    return resp;
  }
  freeaddrinfo(res);

#ifdef _WIN32
  const DWORD timeout = static_cast<DWORD>(eff_timeout);
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
#else
  timeval tv{};
  tv.tv_sec = eff_timeout / 1000;
  tv.tv_usec = (eff_timeout % 1000) * 1000;
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif

  const std::string target_path = base_path + sub_path;
  std::ostringstream req;
  req << method << " " << target_path << " HTTP/1.1\r\n"
      << "Host: " << host << ":" << port << "\r\n"
      << "Accept: application/json\r\n"
      << "X-Felsic-Forwarded: 1\r\n";
  if (!api_key.empty()) {
    req << "Authorization: Bearer " << api_key << "\r\n";
  }
  if (method == "POST" || !body.empty()) {
    req << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n";
  }
  req << "Connection: close\r\n\r\n" << body;

  if (!ep_send_all(s, req.str())) {
    ep_close_sock(s);
    resp.http_status = 502;
    resp.error = "endpoint_send_failed";
    resp.body = "{\"error\":\"endpoint_send_failed\"}";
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
    if (raw.size() > 32 * 1024 * 1024) break;
  }
  ep_close_sock(s);

  const size_t sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) {
    resp.http_status = 502;
    resp.error = "endpoint_invalid_response";
    resp.body = "{\"error\":\"endpoint_invalid_response\"}";
    return resp;
  }

  const std::string headers = raw.substr(0, sep);
  std::string resp_body = raw.substr(sep + 4);

  const size_t first_line_end = headers.find("\r\n");
  const std::string status_line = (first_line_end == std::string::npos) ? headers : headers.substr(0, first_line_end);
  std::istringstream ss(status_line);
  std::string http_ver;
  int code = 502;
  ss >> http_ver >> code;

  const std::string ctype = ep_extract_header(headers, "content-type");
  const std::string te = ep_to_lower(ep_extract_header(headers, "transfer-encoding"));
  if (te.find("chunked") != std::string::npos) {
    resp_body = ep_decode_chunked(resp_body);
  }

  resp.ok = (code >= 200 && code < 300);
  resp.http_status = code;
  resp.content_type = ctype.empty() ? "application/json" : ctype;
  resp.body = std::move(resp_body);
  if (!resp.ok) {
    resp.error = "http_" + std::to_string(code);
  }
  return resp;
}

void EndpointRegistry::set_self_listen(const std::string& host, uint16_t port) {
  std::lock_guard<std::mutex> lk(mu_);
  self_host_ = ep_to_lower(host);
  self_port_ = port;
}

bool EndpointRegistry::upsert(EndpointSpec spec, std::string* error_out) {
  if (!is_valid_id(spec.id)) {
    if (error_out) *error_out = "invalid_endpoint_id";
    return false;
  }
  spec.url = normalize_url(spec.url);
  std::string parsed_host;
  uint16_t parsed_port = 0;
  if (spec.kind != "local_omni") {
    std::string bp;
    if (!parse_http_url(spec.url, parsed_host, parsed_port, bp)) {
      if (error_out) *error_out = "invalid_endpoint_url";
      return false;
    }
  }
  if (!spec.api_key.empty() && !is_safe_header_token(spec.api_key)) {
    if (error_out) *error_out = "invalid_api_key";
    return false;
  }
  if (spec.name.empty()) spec.name = spec.id;
  if (spec.role.empty()) spec.role = "chat";
  if (spec.timeout_ms <= 0) spec.timeout_ms = 120000;

  std::lock_guard<std::mutex> lk(mu_);
  if (spec.kind != "local_omni" && self_port_ != 0 && parsed_port == self_port_) {
    const std::string lh = ep_to_lower(parsed_host);
    const bool target_is_loopback = (lh == "127.0.0.1" || lh == "localhost" || lh == "::1" || lh == "0.0.0.0");
    const bool self_is_any = (self_host_.empty() || self_host_ == "0.0.0.0" || self_host_ == "::");
    const bool self_is_loopback = (self_host_ == "127.0.0.1" || self_host_ == "localhost" || self_host_ == "::1");
    if (lh == self_host_ || (target_is_loopback && (self_is_loopback || self_is_any))) {
      if (error_out) *error_out = "self_endpoint_rejected";
      return false;
    }
  }
  if (spec.role == "primary") {
    for (auto& existing : endpoints_) {
      if (existing.id != spec.id && existing.role == "primary") {
        existing.role = "chat";
      }
    }
  }

  for (auto& existing : endpoints_) {
    if (existing.id == spec.id) {
      // Preserve api_key if omitted on update unless explicitly changed
      if (spec.api_key.empty() && !existing.api_key.empty()) {
        spec.api_key = existing.api_key;
      }
      existing = std::move(spec);
      return true;
    }
  }

  if (endpoints_.empty() && spec.role == "chat") {
    spec.role = "primary";
  }
  endpoints_.push_back(std::move(spec));
  return true;
}

bool EndpointRegistry::remove(const std::string& id) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = std::remove_if(endpoints_.begin(), endpoints_.end(),
                                 [&id](const EndpointSpec& ep) { return ep.id == id; });
  if (it == endpoints_.end()) return false;
  endpoints_.erase(it, endpoints_.end());
  return true;
}

bool EndpointRegistry::set_primary(const std::string& id) {
  std::lock_guard<std::mutex> lk(mu_);
  bool found = false;
  for (auto& ep : endpoints_) {
    if (ep.id == id) {
      found = true;
    }
  }
  if (!found) return false;
  for (auto& ep : endpoints_) {
    if (ep.id == id) {
      ep.role = "primary";
    } else if (ep.role == "primary") {
      ep.role = "chat";
    }
  }
  return true;
}

std::vector<EndpointSpec> EndpointRegistry::list() const {
  std::lock_guard<std::mutex> lk(mu_);
  return endpoints_;
}

std::optional<EndpointSpec> EndpointRegistry::get(const std::string& id) const {
  std::lock_guard<std::mutex> lk(mu_);
  for (const auto& ep : endpoints_) {
    if (ep.id == id) return ep;
  }
  return std::nullopt;
}

std::optional<EndpointSpec> EndpointRegistry::resolve(const std::string& preferred_id,
                                                      const std::string& preferred_role) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (!preferred_id.empty()) {
    for (const auto& ep : endpoints_) {
      if (ep.id == preferred_id) return ep;
    }
    return std::nullopt; // Explicit endpoint_id requested: never silently route elsewhere
  }
  if (!preferred_role.empty()) {
    for (const auto& ep : endpoints_) {
      if (ep.role == preferred_role) return ep;
    }
  }
  for (const auto& ep : endpoints_) {
    if (ep.role == "primary") return ep;
  }
  if (!endpoints_.empty()) {
    return endpoints_.front();
  }
  return std::nullopt;
}

bool EndpointRegistry::empty() const {
  std::lock_guard<std::mutex> lk(mu_);
  return endpoints_.empty();
}

std::vector<std::string> EndpointRegistry::parse_models_list(const std::string& models_json) {
  std::vector<std::string> ids;
  std::unordered_set<std::string> seen;
  size_t pos = 0;
  constexpr size_t kMaxLookahead = 4096;
  while (pos < models_json.size()) {
    const size_t key_pos = models_json.find("\"id\"", pos);
    if (key_pos == std::string::npos) break;
    const size_t win_len = std::min<size_t>(kMaxLookahead, models_json.size() - key_pos);
    const std::string val = json::get_string(models_json.substr(key_pos, win_len), "id");
    if (!val.empty() && seen.insert(val).second) {
      ids.push_back(val);
    }
    pos = key_pos + 4;
  }
  return ids;
}

bool EndpointRegistry::probe(const std::string& id) {
  EndpointSpec copy;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = std::find_if(endpoints_.begin(), endpoints_.end(),
                           [&id](const EndpointSpec& ep) { return ep.id == id; });
    if (it == endpoints_.end()) return false;
    copy = *it;
  }

  if (copy.kind == "local_omni") {
    return copy.online;
  }

  const auto t0 = std::chrono::steady_clock::now();
  ProxyResponse px = http_request(copy.url, "GET", "/v1/models", "", copy.api_key, 4000);
  if (!px.ok && px.http_status == 404) {
    px = http_request(copy.url, "GET", "/health", "", copy.api_key, 4000);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const int64_t elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

  std::vector<std::string> models;
  if (px.ok) {
    models = parse_models_list(px.body);
  }

  std::lock_guard<std::mutex> lk(mu_);
  for (auto& ep : endpoints_) {
    if (ep.id == id) {
      ep.online = px.ok;
      ep.last_latency_ms = elapsed;
      ep.last_error = px.ok ? "" : px.error;
      if (!models.empty()) {
        ep.discovered_models = models;
        if (ep.default_model.empty()) {
          ep.default_model = models.front();
        }
      }
      return ep.online;
    }
  }
  return false;
}

void EndpointRegistry::probe_all() {
  std::vector<std::string> ids;
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& ep : endpoints_) ids.push_back(ep.id);
  }
  for (const auto& id : ids) {
    probe(id);
  }
}

ProxyResponse EndpointRegistry::chat_completion(const std::string& endpoint_id,
                                                const std::string& body_json) const {
  const auto ep_opt = resolve(endpoint_id, "primary");
  if (!ep_opt.has_value()) {
    ProxyResponse resp;
    resp.http_status = 503;
    resp.error = "no_endpoint_configured";
    resp.body = "{\"error\":\"no_endpoint_configured\",\"hint\":\"Add a LAN/Workstation endpoint in Models -> Network Endpoints or pass --strata-url\"}";
    return resp;
  }

  const auto& ep = *ep_opt;
  if (ep.kind == "local_omni") {
    ProxyResponse resp;
    resp.http_status = 501;
    resp.error = "local_omni_not_loaded";
    resp.body = "{\"error\":\"local_omni_not_loaded\",\"hint\":\"MiniCPM-o 5.5 native inference engine is scheduled for Bloc B\"}";
    return resp;
  }

  return http_request(ep.url, "POST", "/v1/chat/completions", body_json, ep.api_key, ep.timeout_ms);
}

std::string EndpointRegistry::extract_assistant_content(const std::string& response_json) {
  // Prefer choices[0].message.content; fall back to top-level "content" or "text".
  const size_t msg_pos = response_json.find("\"message\"");
  if (msg_pos != std::string::npos) {
    const std::string content = json::get_string(response_json.substr(msg_pos), "content");
    if (!content.empty()) return content;
  }
  const std::string direct = json::get_string(response_json, "content");
  if (!direct.empty()) return direct;
  return json::get_string(response_json, "text");
}

std::string EndpointRegistry::spec_to_json(const EndpointSpec& ep) {
  std::ostringstream os;
  os << "{"
     << "\"id\":\"" << json::escape(ep.id) << "\","
     << "\"name\":\"" << json::escape(ep.name) << "\","
     << "\"url\":\"" << json::escape(ep.url) << "\","
     << "\"kind\":\"" << json::escape(ep.kind) << "\","
     << "\"role\":\"" << json::escape(ep.role) << "\","
     << "\"default_model\":\"" << json::escape(ep.default_model) << "\","
     << "\"has_api_key\":" << (ep.api_key.empty() ? "false" : "true") << ","
     << "\"supports_vision\":" << (ep.supports_vision ? "true" : "false") << ","
     << "\"timeout_ms\":" << ep.timeout_ms << ","
     << "\"online\":" << (ep.online ? "true" : "false") << ","
     << "\"last_latency_ms\":" << ep.last_latency_ms << ","
     << "\"last_error\":\"" << json::escape(ep.last_error) << "\","
     << "\"discovered_models\":[";
  for (size_t i = 0; i < ep.discovered_models.size(); ++i) {
    if (i > 0) os << ",";
    os << "\"" << json::escape(ep.discovered_models[i]) << "\"";
  }
  os << "]}";
  return os.str();
}

std::string EndpointRegistry::to_json() const {
  std::lock_guard<std::mutex> lk(mu_);
  std::ostringstream os;
  os << "{\"endpoints\":[";
  for (size_t i = 0; i < endpoints_.size(); ++i) {
    if (i > 0) os << ",";
    os << spec_to_json(endpoints_[i]);
  }
  os << "]}";
  return os.str();
}

} // namespace felsic
