// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/http_server.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <iostream>
#include <sstream>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <winsock2.h>
  #include <ws2tcpip.h>
  using socket_t = SOCKET;
  static constexpr socket_t kInvalidSocket = INVALID_SOCKET;
  static void close_socket(socket_t s) { closesocket(s); }
#else
  #include <arpa/inet.h>
  #include <netinet/in.h>
  #include <sys/socket.h>
  #include <unistd.h>
  using socket_t = int;
  static constexpr socket_t kInvalidSocket = -1;
  static void close_socket(socket_t s) { close(s); }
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

std::string build_http_response(int status,
                                const std::string& status_text,
                                const std::string& content_type,
                                const std::string& body) {
  std::ostringstream os;
  os << "HTTP/1.1 " << status << " " << status_text << "\r\n"
     << "Content-Type: " << content_type << "\r\n"
     << "Content-Length: " << body.size() << "\r\n"
     << "Connection: close\r\n"
     << "Access-Control-Allow-Origin: *\r\n"
     << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
     << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
     << "X-Felsic-Attribution: " << kAttributionHeader << "\r\n"
     << "\r\n"
     << body;
  return os.str();
}

std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

size_t parse_content_length(const std::string& headers) {
  const std::string lower = to_lower(headers);
  const std::string key = "content-length:";
  const size_t pos = lower.find(key);
  if (pos == std::string::npos) {
    return 0;
  }
  size_t start = pos + key.size();
  while (start < lower.size() && (lower[start] == ' ' || lower[start] == '\t')) {
    ++start;
  }
  size_t end = start;
  while (end < lower.size() && std::isdigit(static_cast<unsigned char>(lower[end]))) {
    ++end;
  }
  if (end == start) {
    return 0;
  }
  return static_cast<size_t>(std::stoull(lower.substr(start, end - start)));
}

std::string extract_json_string(const std::string& body, const std::string& key) {
  const std::string needle = "\"" + key + "\"";
  const size_t pos = body.find(needle);
  if (pos == std::string::npos) return "";
  const size_t colon = body.find(':', pos + needle.size());
  if (colon == std::string::npos) return "";
  const size_t q1 = body.find('"', colon + 1);
  if (q1 == std::string::npos) return "";
  const size_t q2 = body.find('"', q1 + 1);
  if (q2 == std::string::npos) return "";
  return body.substr(q1 + 1, q2 - q1 - 1);
}

} // namespace

HttpServer::HttpServer(DeviceManager& dm, Scheduler& sched, StrataBridge& strata, HttpServerConfig cfg)
    : dm_(dm), sched_(sched), strata_(strata), cfg_(std::move(cfg)) {}

HttpServer::~HttpServer() {
  stop();
}

void HttpServer::stop() {
  const bool was_running = running_.exchange(false);
  if (listen_fd_ != -1) {
    close_socket(static_cast<socket_t>(listen_fd_));
    listen_fd_ = -1;
  }
  (void)was_running;
}

HttpServer::HttpResponse HttpServer::handle_request(const std::string& method,
                                                    const std::string& path,
                                                    const std::string& body) {
  if (method == "OPTIONS") {
    return {204, "No Content", "text/plain", ""};
  }

  if (method == "GET" && path == "/health") {
    std::ostringstream os;
    os << "{\"status\":\"ok\",\"version\":\"" << FELSIC_VERSION
       << "\",\"attribution\":\"" << kAttributionHeader << "\"}";
    return {200, "OK", "application/json", os.str()};
  }

  if (method == "GET" && path == "/v1/system/gpus") {
    dm_.refresh_memory();
    return {200, "OK", "application/json", dm_.to_json()};
  }

  if (method == "POST" && path == "/v1/system/mode") {
    const std::string requested = to_lower(extract_json_string(body, "mode"));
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

  if (method == "GET" && path == "/v1/models") {
    std::ostringstream os;
    os << "{\"object\":\"list\",\"data\":["
       << "{\"id\":\"strata-llm\",\"kind\":\"chat\",\"status\":\""
       << (strata_.is_attached() ? "attached" : "unattached") << "\",\"adapter\":" << strata_.status_json() << "},"
       << "{\"id\":\"klein-9b\",\"kind\":\"image\",\"status\":\"planned_phase2\"},"
       << "{\"id\":\"h3\",\"kind\":\"video\",\"status\":\"planned_phase4\"}"
       << "]}";
    return {200, "OK", "application/json", os.str()};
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

  if (method == "POST" && path == "/v1/images/generations") {
    const std::string model = extract_json_string(body, "model");
    const JobRecord rec = sched_.submit({0, JobKind::Image, model.empty() ? "klein-9b" : model, body});
    if (rec.status == JobStatus::Rejected) {
      return {409, "Conflict", "application/json", Scheduler::record_to_json(rec)};
    }
    return {202, "Accepted", "application/json", Scheduler::record_to_json(rec)};
  }

  if (method == "POST" && path == "/v1/chat/completions") {
    const std::string model = extract_json_string(body, "model");
    const JobRecord rec = sched_.submit({0, JobKind::Chat, model.empty() ? "strata-llm" : model, body});
    if (!strata_.is_attached()) {
      std::ostringstream os;
      os << "{\"error\":\"strata_backend_not_attached\","
         << "\"hint\":\"Pass --strata-url http://127.0.0.1:8080 when starting felsicd\","
         << "\"job\":" << Scheduler::record_to_json(rec) << "}";
      return {503, "Service Unavailable", "application/json", os.str()};
    }
    std::ostringstream os;
    os << "{\"status\":\"routed_to_strata\",\"endpoint\":\"" << strata_.endpoint_url()
       << "\",\"job\":" << Scheduler::record_to_json(rec) << "}";
    return {202, "Accepted", "application/json", os.str()};
  }

  return {404, "Not Found", "application/json", "{\"error\":\"not_found\"}"};
}

bool HttpServer::run() {
#ifdef _WIN32
  WSADATA wsa{};
  if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
    std::cerr << "WSAStartup failed\n";
    return false;
  }
#endif

  socket_t ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (ls == kInvalidSocket) {
    std::cerr << "Failed to create listen socket\n";
#ifdef _WIN32
    WSACleanup();
#endif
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
#ifdef _WIN32
    WSACleanup();
#endif
    return false;
  }

  if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    std::cerr << "Failed to bind " << cfg_.host << ":" << cfg_.port << "\n";
    close_socket(ls);
#ifdef _WIN32
    WSACleanup();
#endif
    return false;
  }

  if (listen(ls, 16) != 0) {
    std::cerr << "Failed to listen on " << cfg_.host << ":" << cfg_.port << "\n";
    close_socket(ls);
#ifdef _WIN32
    WSACleanup();
#endif
    return false;
  }

  listen_fd_ = static_cast<intptr_t>(ls);
  running_.store(true);
  std::cout << "felsicd HTTP API listening on http://" << cfg_.host << ":" << cfg_.port << "\n";
  std::cout << "Endpoints: /health, /v1/system/gpus, /v1/system/mode, /v1/models, /v1/jobs, /v1/chat/completions, /v1/images/generations\n";
  std::cout << std::flush;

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

    std::string raw;
    char buf[4096];
    size_t header_end = std::string::npos;
    size_t content_length = 0;

    while (raw.size() < 1024 * 1024) {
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
      const std::string header_block = raw.substr(0, header_end);
      const std::string body = raw.substr(header_end + 4, content_length);
      const size_t line_end = header_block.find("\r\n");
      const std::string req_line = header_block.substr(0, line_end);
      std::istringstream rs(req_line);
      std::string method, full_path;
      rs >> method >> full_path;
      const size_t qpos = full_path.find('?');
      const std::string path = (qpos == std::string::npos) ? full_path : full_path.substr(0, qpos);

      const HttpResponse resp = handle_request(method, path, body);
      const std::string wire = build_http_response(resp.status, resp.status_text, resp.content_type, resp.body);
      send_all(cs, wire);
    }

    close_socket(cs);
  }

  stop();
#ifdef _WIN32
  WSACleanup();
#endif
  return true;
}

} // namespace felsic
