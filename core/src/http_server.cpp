// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/http_server.hpp"

#include "felsic/json_utils.hpp"
#include "felsic/llm/strata_engine.hpp"
#include "felsic/studio_ui.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>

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
  if (pos == std::string::npos) return 0;
  size_t start = pos + key.size();
  while (start < lower.size() && (lower[start] == ' ' || lower[start] == '\t')) ++start;
  size_t end = start;
  while (end < lower.size() && std::isdigit(static_cast<unsigned char>(lower[end]))) ++end;
  if (end == start) return 0;
  return static_cast<size_t>(std::stoull(lower.substr(start, end - start)));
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
    case 404: return "Not Found";
    case 409: return "Conflict";
    case 502: return "Bad Gateway";
    case 503: return "Service Unavailable";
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
                       MediaEngine& media,
                       HttpServerConfig cfg,
                       omni::Agnes31Runner* agnes)
    : dm_(dm), sched_(sched), strata_(strata), media_(media), agnes_(agnes), cfg_(std::move(cfg)) {}

HttpServer::~HttpServer() {
  stop();
}

void HttpServer::stop() {
  running_.store(false);
  if (listen_fd_ != -1) {
    close_socket(static_cast<socket_t>(listen_fd_));
    listen_fd_ = -1;
  }
}

HttpServer::HttpResponse HttpServer::handle_request(const std::string& method,
                                                    const std::string& path,
                                                    const std::string& body,
                                                    const std::string& auth_header) {
  if (method == "OPTIONS") {
    return {204, "No Content", "text/plain", ""};
  }

  if (method == "GET" && (path == "/" || path == "/index.html")) {
    return {200, "OK", "text/html; charset=utf-8", ui::kStudioHtml};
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

  // Protect all /v1/* endpoints when api_token is configured.
  if (path.rfind("/v1/", 0) == 0 && !check_bearer_auth(cfg_.api_token, auth_header)) {
    return {401, "Unauthorized", "application/json", "{\"error\":\"unauthorized\"}"};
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
    if (!requested.empty()) {
      if (!StrataBridge::is_loopback_url(requested)) {
        return {400, "Bad Request", "application/json",
                "{\"error\":\"non_loopback_endpoint_rejected\",\"hint\":\"Only local loopback http:// URLs are allowed\"}"};
      }
      if (StrataBridge::probe_endpoint(requested, 500)) {
        if (!strata_.set_endpoint_url(requested)) {
          return {400, "Bad Request", "application/json", "{\"error\":\"invalid_strata_url\"}"};
        }
        return {200, "OK", "application/json", strata_.status_json()};
      }
      return {502, "Bad Gateway", "application/json",
              "{\"error\":\"strata_unreachable\",\"endpoint\":\"" + json::escape(requested) +
                  "\",\"install_url\":\"" + std::string(StrataBridge::kInstallUrl) + "\"}"};
    }

    if (strata_.auto_attach_local()) {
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
    return {202, "Accepted", "application/json",
            "{\"status\":\"starting\",\"profile_id\":\"" + json::escape(profile_id) +
                "\",\"endpoint\":\"" + json::escape(strata_.endpoint_url()) + "\"}"};
  }

  if (method == "POST" && path == "/v1/strata/stop") {
    strata_.stop_managed_server();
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
       << "{\"id\":\"klein-9b\",\"kind\":\"image\",\"quant\":\"Q4_0\","
       << "\"repo\":\"black-forest-labs/FLUX.2-klein-9B\","
       << "\"estimated_bytes\":10980202972,\"fits_in_vram\":" << fits(10980202972ULL)
       << ",\"status\":\"" << (media_.is_catalog_id_installed("klein-9b") ? "installed" : "not_installed") << "\"},"
       << "{\"id\":\"minicpm-o-5.5-q3\",\"kind\":\"omni\",\"quant\":\"mix_q3gud_im\","
       << "\"repo\":\"openbmb/MiniCPM-o-5_5-gguf\","
       << "\"estimated_bytes\":19001177984,\"fits_in_vram\":" << fits(19001177984ULL)
       << ",\"status\":\"" << (media_.is_catalog_id_installed("minicpm-o-5.5-q3") ? "installed" : "not_installed") << "\"},"
       << "{\"id\":\"minicpm-o-5.5\",\"kind\":\"omni\",\"quant\":\"Q4_K_M\","
       << "\"repo\":\"openbmb/MiniCPM-o-5_5-gguf\","
       << "\"estimated_bytes\":24663487968,\"fits_in_vram\":" << fits(24663487968ULL)
       << ",\"status\":\"" << (media_.is_catalog_id_installed("minicpm-o-5.5") ? "installed" : "not_installed") << "\"},"
       << "{\"id\":\"h3-image\",\"kind\":\"image\",\"quant\":\"UD-Q2_K_XL\","
       << "\"repo\":\"MiniMaxAI/H3-Image\",\"estimated_bytes\":12884901888,\"fits_in_vram\":" << fits(12884901888ULL)
       << ",\"status\":\"" << (media_.is_catalog_id_installed("h3-image") ? "installed" : "not_installed") << "\"},"
       << "{\"id\":\"h3-video\",\"kind\":\"video\",\"quant\":\"Q4_K_M\","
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
       << "{\"id\":\"h3-image\",\"kind\":\"image\",\"status\":\""
       << (media_.is_h3_image_configured() ? "ready" : "unconfigured") << "\",\"adapter\":" << media_.h3_status_json() << "},"
       << "{\"id\":\"h3\",\"kind\":\"video\",\"status\":\""
       << (media_.is_h3_video_configured() ? "ready" : "unconfigured") << "\",\"adapter\":" << media_.h3_status_json() << "}"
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
    const std::string content = json::get_string(body, "content", "");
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
    const bool use_agnes = (agnes_ != nullptr && agnes_->is_loaded()) &&
                           (model == "agnes-3.1-flash" || !strata_.is_attached());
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

    if (!strata_.is_attached()) {
      sched_.update_job(rec.id, JobStatus::Failed, "strata_backend_not_attached");
      std::ostringstream os;
      os << "{\"error\":\"strata_backend_not_attached\","
         << "\"hint\":\"Pass --strata-url http://127.0.0.1:8080 when starting felsicd\","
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

  if (listen(ls, 32) != 0) {
    std::cerr << "Failed to listen on " << cfg_.host << ":" << cfg_.port << "\n";
    close_socket(ls);
#ifdef _WIN32
    WSACleanup();
#endif
    return false;
  }

  listen_fd_ = static_cast<intptr_t>(ls);
  running_.store(true);
  std::cout << "Felsic Studio UI  : http://" << cfg_.host << ":" << cfg_.port << "/\n";
  std::cout << "Strata LLM bridge : " << (strata_.is_attached() ? strata_.endpoint_url() : "unattached (--strata-url)") << "\n";
  std::cout << "Klein 9B media    : " << (media_.is_configured() ? "ready" : "unconfigured (--sd-cli / --klein-*)") << "\n";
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

    // Handle each HTTP connection on a detached thread so slow Chat proxy calls never stall /v1/system/gpus or /v1/images/generations.
    std::thread([this, cs]() {
      std::string raw;
      char buf[4096];
      size_t header_end = std::string::npos;
      size_t content_length = 0;

      while (raw.size() < 2 * 1024 * 1024) {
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

        const std::string auth_header = parse_header_value(header_block, "authorization");
        // True SSE streaming pass-through for /v1/chat/completions (prevents proxy timeouts like Cloudflare 524).
        const bool is_chat_post = (method == "POST" && path == "/v1/chat/completions");
        const bool wants_chat_stream =
            is_chat_post &&
            (body.find("\"stream\":true") != std::string::npos ||
             body.find("\"stream\": true") != std::string::npos ||
             body.find("\"stream\" : true") != std::string::npos);
        const std::string msg_content = is_chat_post ? json::get_string(body, "content", "") : "";
        const bool is_media_cc =
            (msg_content.rfind("/image ", 0) == 0 || msg_content.rfind("/h3-image ", 0) == 0 ||
             msg_content.rfind("/video ", 0) == 0 || msg_content.rfind("/h3-video ", 0) == 0);
        const std::string req_model = is_chat_post ? json::get_string(body, "model", "") : "";
        const bool use_agnes_stream =
            wants_chat_stream && !is_media_cc && check_bearer_auth(cfg_.api_token, auth_header) &&
            (agnes_ != nullptr && agnes_->is_loaded()) &&
            (req_model == "agnes-3.1-flash" || !strata_.is_attached());
        if (use_agnes_stream) {
          const auto msgs = parse_chat_messages(body);
          if (msgs.empty()) {
            send_all(cs, build_http_response(400, "Bad Request", "application/json", "{\"error\":\"messages_required\"}"));
          } else {
            const JobRecord rec = sched_.submit({0, JobKind::Chat, "agnes-3.1-flash", body});
            if (rec.status == JobStatus::Rejected) {
              send_all(cs, build_http_response(409, "Conflict", "application/json", Scheduler::record_to_json(rec)));
            } else {
              sched_.update_job(rec.id, JobStatus::Running, "streaming_native_agnes");
              std::ostringstream hs;
              hs << "HTTP/1.1 200 OK\r\n"
                 << "Content-Type: text/event-stream; charset=utf-8\r\n"
                 << "Cache-Control: no-cache\r\n"
                 << "X-Accel-Buffering: no\r\n"
                 << "Access-Control-Allow-Origin: *\r\n"
                 << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                 << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                 << "X-Felsic-Attribution: " << kAttributionHeader << "\r\n"
                 << "Connection: close\r\n\r\n";
              bool alive = send_all(cs, hs.str());
              const uint32_t max_tok = static_cast<uint32_t>(std::clamp<int64_t>(json::get_int(body, "max_tokens", 256), 1, 1024));
              omni::Agnes31GenerateParams params;
              params.max_new_tokens = max_tok;
              params.on_token = [&](const std::string& piece) -> bool {
                if (!alive) return false;
                const std::string ev =
                    "data: {\"id\":\"chatcmpl-agnes-" + std::to_string(rec.id) +
                    "\",\"object\":\"chat.completion.chunk\",\"model\":\"agnes-3.1-flash\","
                    "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json::escape(piece) +
                    "\"},\"finish_reason\":null}]}\n\n";
                alive = send_all(cs, ev);
                return alive;
              };
              omni::Agnes31GenerateResult ares;
              {
                std::lock_guard<std::mutex> lock(agnes_mu_);
                ares = agnes_->generate_chat(msgs, params);
              }
              if (alive) {
                send_all(cs, "data: {\"id\":\"chatcmpl-agnes-" + std::to_string(rec.id) +
                                 "\",\"object\":\"chat.completion.chunk\",\"model\":\"agnes-3.1-flash\","
                                 "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
                                 "data: [DONE]\n\n");
              }
              sched_.update_job(rec.id, ares.ok ? JobStatus::Completed : JobStatus::Failed,
                                ares.ok ? "agnes_stream_completed" : ares.error);
            }
          }
        } else if (wants_chat_stream && !is_media_cc && check_bearer_auth(cfg_.api_token, auth_header) && strata_.is_attached()) {
          const std::string model = json::get_string(body, "model", "strata-llm");
          const JobRecord rec = sched_.submit({0, JobKind::Chat, model, body});
          if (rec.status != JobStatus::Rejected) {
            sched_.update_job(rec.id, JobStatus::Running, "streaming_from_strata");
          }
          bool headers_sent = false;
          int st_code = 502;
          std::string st_err;
          const bool ok = strata_.forward_chat_completion_stream(
              body,
              [&](int code, const std::string& ctype) -> bool {
                headers_sent = true;
                std::string safe_ctype = ctype;
                for (unsigned char c : safe_ctype) {
                  if (c < 0x20u || c == 0x7Fu) { safe_ctype = "text/event-stream; charset=utf-8"; break; }
                }
                std::ostringstream hs;
                hs << "HTTP/1.1 " << code << " " << status_text_for(code) << "\r\n"
                   << "Content-Type: " << safe_ctype << "\r\n"
                   << "Cache-Control: no-cache\r\n"
                   << "X-Accel-Buffering: no\r\n"
                   << "Access-Control-Allow-Origin: *\r\n"
                   << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                   << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                   << "X-Felsic-Attribution: " << kAttributionHeader << "\r\n"
                   << "Connection: close\r\n\r\n";
                return send_all(cs, hs.str());
              },
              [&](const char* data, size_t len) -> bool {
                return send_all(cs, std::string(data, len));
              },
              st_code, st_err);
          if (rec.status != JobStatus::Rejected) {
            sched_.update_job(rec.id, ok ? JobStatus::Completed : JobStatus::Failed,
                              ok ? "strata_stream_completed" : (st_err.empty() ? "strata_stream_error" : st_err));
          }
          if (!headers_sent) {
            const std::string err_body = "{\"error\":\"" + json::escape(st_err.empty() ? "strata_stream_failed" : st_err) + "\"}";
            send_all(cs, build_http_response(st_code, status_text_for(st_code), "application/json", err_body));
          }
        } else {
          const HttpResponse resp = handle_request(method, path, body, auth_header);
          const std::string wire = build_http_response(resp.status, resp.status_text, resp.content_type, resp.body);
          send_all(cs, wire);
        }
      }

      close_socket(cs);
    }).detach();
  }

  stop();
#ifdef _WIN32
  WSACleanup();
#endif
  return true;
}

} // namespace felsic
