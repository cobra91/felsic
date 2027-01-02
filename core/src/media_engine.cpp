// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/media_engine.hpp"

#include "felsic/image/klein9b_runner.hpp"
#include "felsic/image/klein9b_scheduler.hpp"
#include "felsic/image/png_writer.hpp"
#include "felsic/image/qwen3_loader.hpp"
#include "felsic/image/qwen3_runner.hpp"
#include "felsic/image/safetensors_reader.hpp"
#include "felsic/image/vae_decoder.hpp"
#include "felsic/json_utils.hpp"
#include "felsic/video/h3_audio_vae.hpp"
#include "felsic/video/h3_config.hpp"
#include "felsic/video/h3_dit_runner.hpp"
#include "felsic/video/h3_postprocess.hpp"
#include "felsic/video/h3_qwen3vl_runner.hpp"
#include "felsic/video/h3_vae.hpp"
#include "felsic/video/h3_vae_decoder.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace felsic {

namespace {

bool file_exists(const std::string& p) {
  if (p.empty()) return false;
  std::error_code ec;
  return std::filesystem::exists(p, ec) && std::filesystem::is_regular_file(p, ec);
}

bool load_ae_bn_stats(const std::string& vae_path,
                      std::vector<float>& out_mean,
                      std::vector<float>& out_std,
                      std::string& error) {
  const auto sum = image::inspect_safetensors_header(vae_path);
  if (!sum.ok) {
    error = sum.error;
    return false;
  }
  const image::SafeTensorInfo* e_mean = nullptr;
  const image::SafeTensorInfo* e_var = nullptr;
  for (const auto& t : sum.tensors) {
    if (t.name == "bn.running_mean" && t.dtype == "F32") e_mean = &t;
    if (t.name == "bn.running_var" && t.dtype == "F32") e_var = &t;
  }
  if (!e_mean || !e_var) {
    error = "missing_bn_stats_in_ae";
    return false;
  }
  constexpr uint64_t kExpected = 128ULL * sizeof(float);
  if (e_mean->data_end < e_mean->data_begin || e_var->data_end < e_var->data_begin ||
      (e_mean->data_end - e_mean->data_begin) != kExpected ||
      (e_var->data_end - e_var->data_begin) != kExpected) {
    error = "unexpected_bn_stats_size";
    return false;
  }
  std::ifstream f(vae_path, std::ios::binary);
  if (!f.is_open()) {
    error = "cannot_open_vae_for_bn";
    return false;
  }
  out_mean.resize(128);
  std::vector<float> var(128);
  f.seekg(static_cast<std::streamoff>(sum.data_offset + e_mean->data_begin), std::ios::beg);
  f.read(reinterpret_cast<char*>(out_mean.data()), static_cast<std::streamsize>(kExpected));
  f.seekg(static_cast<std::streamoff>(sum.data_offset + e_var->data_begin), std::ios::beg);
  f.read(reinterpret_cast<char*>(var.data()), static_cast<std::streamsize>(kExpected));
  if (!f.good()) {
    error = "short_read_bn_stats";
    return false;
  }
  out_std.resize(128);
  for (size_t i = 0; i < 128; ++i) {
    out_std[i] = std::sqrt((std::max)(var[i], 0.0f) + 1e-4f);
  }
  return true;
}

float flux2_empirical_mu(uint32_t steps, uint32_t img_seq_len) noexcept {
  constexpr float a1 = 8.73809524e-05f;
  constexpr float b1 = 1.89833333f;
  constexpr float a2 = 0.00016927f;
  constexpr float b2 = 0.45666666f;
  if (img_seq_len > 4300u) return a2 * static_cast<float>(img_seq_len) + b2;
  const float m200 = a2 * static_cast<float>(img_seq_len) + b2;
  const float m10 = a1 * static_cast<float>(img_seq_len) + b1;
  const float a = (m200 - m10) / 190.0f;
  const float b = m200 - 200.0f * a;
  return a * static_cast<float>(steps) + b;
}

std::vector<float> build_flux2_sigmas(uint32_t steps, uint32_t img_seq_len) {
  const float mu = flux2_empirical_mu(steps, img_seq_len);
  std::vector<float> sigmas;
  sigmas.reserve(static_cast<size_t>(steps) + 1u);
  const float emu = std::exp(mu);
  for (uint32_t i = 0; i < steps; ++i) {
    const float t = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
    const float s = (t >= 1.0f) ? 1.0f : (emu / (emu + (1.0f / t - 1.0f)));
    sigmas.push_back(s);
  }
  sigmas.push_back(0.0f);
  return sigmas;
}

void unpatchify_2x2(const float* patches, uint32_t ph, uint32_t pw, float* chw) noexcept {
  constexpr uint32_t C = 32;
  const uint32_t H = ph * 2u;
  const uint32_t W = pw * 2u;
  for (uint32_t py = 0; py < ph; ++py) {
    for (uint32_t px = 0; px < pw; ++px) {
      const float* p = patches + static_cast<size_t>(py * pw + px) * 128u;
      for (uint32_t c = 0; c < C; ++c) {
        chw[(static_cast<size_t>(c) * H + (py * 2u + 0u)) * W + (px * 2u + 0u)] = p[c * 4u + 0u];
        chw[(static_cast<size_t>(c) * H + (py * 2u + 0u)) * W + (px * 2u + 1u)] = p[c * 4u + 1u];
        chw[(static_cast<size_t>(c) * H + (py * 2u + 1u)) * W + (px * 2u + 0u)] = p[c * 4u + 2u];
        chw[(static_cast<size_t>(c) * H + (py * 2u + 1u)) * W + (px * 2u + 1u)] = p[c * 4u + 3u];
      }
    }
  }
}

} // namespace

MediaEngine::MediaEngine(DeviceManager& dm, Scheduler& sched, MediaEngineConfig cfg)
    : dm_(dm), sched_(sched), cfg_(std::move(cfg)) {
  std::error_code ec;
  std::filesystem::create_directories(cfg_.output_dir, ec);
}

MediaEngine::~MediaEngine() {
  stop();
}

MediaEngineConfig MediaEngine::snapshot_config() const {
  std::lock_guard<std::mutex> lk(cfg_mutex_);
  return cfg_;
}

bool MediaEngine::is_configured() const noexcept {
  std::lock_guard<std::mutex> lk(cfg_mutex_);
  return file_exists(cfg_.klein_dit_path) &&
         file_exists(cfg_.klein_te_path) &&
         file_exists(cfg_.klein_vae_path);
}

bool MediaEngine::is_h3_image_configured() const noexcept {
  std::lock_guard<std::mutex> lk(cfg_mutex_);
  return file_exists(cfg_.h3_img_dit_path) &&
         file_exists(cfg_.h3_te_path) &&
         file_exists(cfg_.h3_img_vae_path);
}

bool MediaEngine::is_h3_video_configured() const noexcept {
  std::lock_guard<std::mutex> lk(cfg_mutex_);
  return file_exists(cfg_.h3_vid_dit_path) &&
         file_exists(cfg_.h3_te_path) &&
         file_exists(cfg_.h3_vid_vae_path);
}

std::string MediaEngine::status_json() const {
  const MediaEngineConfig cfg = snapshot_config();
  const bool ok = file_exists(cfg.klein_dit_path) &&
                  file_exists(cfg.klein_te_path) &&
                  file_exists(cfg.klein_vae_path);
  const std::string dit_name = std::filesystem::path(cfg.klein_dit_path).filename().string();
  std::ostringstream os;
  os << "{\"backend\":\"native-klein9b (in-process C++/CUDA, zero sd-cli)\""
     << ",\"configured\":" << (ok ? "true" : "false")
     << ",\"klein_dit_model\":\"" << json::escape(dit_name) << "\"}";
  return os.str();
}

std::string MediaEngine::h3_status_json() const {
  const MediaEngineConfig cfg = snapshot_config();
  const bool img_ok = file_exists(cfg.h3_img_dit_path) &&
                      file_exists(cfg.h3_te_path) &&
                      file_exists(cfg.h3_img_vae_path);
  const bool vid_ok = file_exists(cfg.h3_vid_dit_path) &&
                      file_exists(cfg.h3_te_path) &&
                      file_exists(cfg.h3_vid_vae_path);
  const std::string img_name = std::filesystem::path(cfg.h3_img_dit_path).filename().string();
  const std::string vid_name = std::filesystem::path(cfg.h3_vid_dit_path).filename().string();
  std::ostringstream os;
  os << "{\"backend\":\"minimax-h3-native (in-process C++/CUDA, zero sd-cli)\""
     << ",\"image_models_present\":" << (img_ok ? "true" : "false")
     << ",\"video_models_present\":" << (vid_ok ? "true" : "false")
     << ",\"h3_image_model\":\"" << json::escape(img_name) << "\""
     << ",\"h3_video_model\":\"" << json::escape(vid_name) << "\"}";
  return os.str();
}

void MediaEngine::start() {
  auto_detect_local_models();
  running_.store(true);
}

void MediaEngine::stop() {
  if (!running_.exchange(false)) return;
  std::map<int, std::unique_ptr<GpuWorker>> to_join;
  {
    std::lock_guard<std::mutex> lock(workers_mutex_);
    to_join = std::move(workers_);
  }
  for (auto& kv : to_join) {
    {
      std::lock_guard<std::mutex> qlock(kv.second->mutex);
    }
    kv.second->cv.notify_all();
    if (kv.second->thread.joinable()) {
      kv.second->thread.join();
    }
  }
  std::vector<std::thread> dl_join;
  {
    std::lock_guard<std::mutex> dlock(dl_mutex_);
    running_.store(false);
    dl_join = std::move(dl_threads_);
  }
  for (auto& t : dl_join) {
    if (t.joinable()) t.join();
  }
}

namespace {

struct CatalogEntry {
  const char* id;
  const char* repo;
  uint64_t estimated_bytes;
};

static constexpr CatalogEntry kCatalogAllowlist[] = {
    {"klein-9b", "black-forest-labs/FLUX.2-klein-9B", 10980202972ULL},
    {"agnes-3.1-flash", "numaro/Agnes-3.1-Flash-GGUF", 23410000000ULL},
    {"minicpm-o-5.5-q3", "openbmb/MiniCPM-o-5_5-gguf", 19001177984ULL},
    {"minicpm-o-5.5", "openbmb/MiniCPM-o-5_5-gguf", 24663487968ULL},
    {"h3-image", "MiniMaxAI/H3-Image", 12884901888ULL},
    {"h3-video", "MiniMaxAI/H3-FL2VA", 12884901888ULL},
};

const CatalogEntry* find_catalog_entry(const std::string& id) noexcept {
  for (const auto& e : kCatalogAllowlist) {
    if (id == e.id) return &e;
  }
  return nullptr;
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

std::string find_curl_cli() {
  namespace fs = std::filesystem;
  std::error_code ec;
#ifdef _WIN32
  if (const char* windir = std::getenv("SystemRoot")) {
    const fs::path p = fs::path(windir) / "System32" / "curl.exe";
    if (fs::is_regular_file(p, ec) && !ec) return p.string();
  }
  return "curl.exe";
#else
  return "curl";
#endif
}

std::string find_hf_cli() {
  namespace fs = std::filesystem;
  std::error_code ec;
#ifdef _WIN32
  if (const char* up = std::getenv("USERPROFILE")) {
    const fs::path p = fs::path(up) / ".local" / "bin" / "hf.exe";
    if (fs::is_regular_file(p, ec) && !ec) return p.string();
  }
  return "hf.exe";
#else
  if (const char* home = std::getenv("HOME")) {
    const fs::path p = fs::path(home) / ".local" / "bin" / "hf";
    if (fs::is_regular_file(p, ec) && !ec) return p.string();
  }
  return "hf";
#endif
}

int run_process_capture(const std::string& exe,
                        const std::vector<std::string>& args,
                        std::string& out_stdout) {
  out_stdout.clear();
#ifdef _WIN32
  auto quote = [](const std::string& arg) {
    std::string out = "\"";
    size_t bs = 0;
    for (char c : arg) {
      if (c == '\\') ++bs;
      else if (c == '"') { out.append(bs * 2u + 1u, '\\'); out.push_back('"'); bs = 0; }
      else { out.append(bs, '\\'); out.push_back(c); bs = 0; }
    }
    out.append(bs * 2u, '\\');
    out.push_back('"');
    return out;
  };
  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.bInheritHandle = TRUE;
  HANDLE rd = nullptr;
  HANDLE wr = nullptr;
  if (!CreatePipe(&rd, &wr, &sa, 0)) return -1;
  SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);

  std::string cmdline = quote(exe);
  for (const auto& a : args) { cmdline.push_back(' '); cmdline += quote(a); }
  std::vector<char> buf(cmdline.begin(), cmdline.end());
  buf.push_back('\0');
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdOutput = wr;
  si.hStdError = wr;
  si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
  PROCESS_INFORMATION pi{};
  const BOOL ok = CreateProcessA(nullptr, buf.data(), nullptr, nullptr, TRUE,
                                 CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
  CloseHandle(wr);
  if (!ok) {
    CloseHandle(rd);
    return -1;
  }
  char chunk[4096];
  DWORD n = 0;
  while (ReadFile(rd, chunk, sizeof(chunk), &n, nullptr) && n > 0) {
    if (out_stdout.size() < 4U * 1024U * 1024U) {
      out_stdout.append(chunk, n);
    }
  }
  CloseHandle(rd);
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  return static_cast<int>(code);
#else
  int pipefd[2];
  if (pipe(pipefd) != 0) return -1;
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_addclose(&fa, pipefd[0]);
  posix_spawn_file_actions_adddup2(&fa, pipefd[1], STDOUT_FILENO);
  posix_spawn_file_actions_addclose(&fa, pipefd[1]);
  std::vector<char*> argv;
  argv.reserve(args.size() + 2u);
  argv.push_back(const_cast<char*>(exe.c_str()));
  for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);
  pid_t pid = -1;
  const int sp = posix_spawnp(&pid, exe.c_str(), &fa, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&fa);
  close(pipefd[1]);
  if (sp != 0) {
    close(pipefd[0]);
    return -1;
  }
  char chunk[4096];
  ssize_t n = 0;
  while ((n = read(pipefd[0], chunk, sizeof(chunk))) > 0) {
    if (out_stdout.size() < 4U * 1024U * 1024U) {
      out_stdout.append(chunk, static_cast<size_t>(n));
    }
  }
  close(pipefd[0]);
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) return -1;
  }
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

struct RepoFileEntry {
  std::string path;
  uint64_t size = 0;
};

bool is_safe_rel_path(const std::string& p) {
  if (p.empty() || p.front() == '/' || p.front() == '\\') return false;
  if (p.find("..") != std::string::npos) return false;
  if (p.find(':') != std::string::npos) return false;
  if (p.find('\\') != std::string::npos) return false;
  for (unsigned char c : p) {
    if (c <= 0x1F || c == 0x7F) return false;
  }
  return true;
}

std::vector<RepoFileEntry> parse_hf_tree_json(const std::string& body) {
  std::vector<RepoFileEntry> out;
  size_t i = 0;
  const size_t n = body.size();
  while (i < n) {
    while (i < n && body[i] != '{') ++i;
    if (i >= n) break;
    const size_t start = i;
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    while (i < n) {
      const char c = body[i++];
      if (in_str) {
        if (esc) { esc = false; }
        else if (c == '\\') { esc = true; }
        else if (c == '"') { in_str = false; }
      } else {
        if (c == '"') { in_str = true; }
        else if (c == '{') { ++depth; }
        else if (c == '}') {
          --depth;
          if (depth == 0) break;
        }
      }
    }
    if (depth != 0) break;
    const std::string obj = body.substr(start, i - start);
    if (json::get_string(obj, "type", "") != "file") continue;
    const std::string rel = json::get_string(obj, "path", "");
    if (!is_safe_rel_path(rel)) continue;
    int64_t sz = json::get_int(obj, "size", 0);
    if (sz < 0) sz = 0;
    out.push_back({rel, static_cast<uint64_t>(sz)});
  }
  return out;
}

bool should_download_repo_file(const std::string& catalog_id, const std::string& rel_path) {
  const std::string lo = to_lower_ascii(rel_path);
  const std::string fname = to_lower_ascii(std::filesystem::path(rel_path).filename().string());
  if (fname.empty() || fname.front() == '.') return false;
  if (lo.rfind("readme", 0) == 0 || fname.rfind("readme", 0) == 0) return false;
  if (lo.size() >= 3 && lo.substr(lo.size() - 3) == ".md") return false;
  if (lo.size() >= 4 && (lo.substr(lo.size() - 4) == ".png" || lo.substr(lo.size() - 4) == ".jpg")) return false;

  if (catalog_id == "minicpm-o-5.5-q3" || catalog_id == "minicpm-o-5.5") {
    if (lo.rfind("audio/", 0) == 0 || lo.rfind("token2wav-gguf/", 0) == 0 ||
        lo.rfind("tts/", 0) == 0 || lo.rfind("vision/", 0) == 0) {
      return true;
    }
    if (catalog_id == "minicpm-o-5.5-q3") {
      return fname == "minicpm-o-5_5-mix_q3gud_im.gguf";
    }
    return fname == "minicpm-o-5_5-q4_k_m.gguf";
  }
  if (catalog_id == "agnes-3.1-flash") {
    return lo.find(".gguf") != std::string::npos && lo.find("iq4_xs") != std::string::npos;
  }
  return lo.find(".gguf") != std::string::npos ||
         lo.find(".safetensors") != std::string::npos;
}

std::string url_encode_path(const std::string& rel_path) {
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string out;
  out.reserve(rel_path.size() + 16);
  for (unsigned char c : rel_path) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' || c == '/') {
      out.push_back(static_cast<char>(c));
    } else {
      out.push_back('%');
      out.push_back(kHex[(c >> 4) & 0x0F]);
      out.push_back(kHex[c & 0x0F]);
    }
  }
  return out;
}

int run_process_direct(const std::string& exe, const std::vector<std::string>& args) {
#ifdef _WIN32
  auto quote = [](const std::string& arg) {
    std::string out = "\"";
    size_t bs = 0;
    for (char c : arg) {
      if (c == '\\') ++bs;
      else if (c == '"') { out.append(bs * 2u + 1u, '\\'); out.push_back('"'); bs = 0; }
      else { out.append(bs, '\\'); out.push_back(c); bs = 0; }
    }
    out.append(bs * 2u, '\\');
    out.push_back('"');
    return out;
  };
  std::string cmdline = quote(exe);
  for (const auto& a : args) { cmdline.push_back(' '); cmdline += quote(a); }
  std::vector<char> buf(cmdline.begin(), cmdline.end());
  buf.push_back('\0');
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  if (!CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
    return -1;
  }
  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  return static_cast<int>(code);
#else
  std::vector<char*> argv;
  argv.reserve(args.size() + 2u);
  argv.push_back(const_cast<char*>(exe.c_str()));
  for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);
  pid_t pid = -1;
  if (posix_spawnp(&pid, exe.c_str(), nullptr, nullptr, argv.data(), environ) != 0) return -1;
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) return -1;
  }
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

bool has_model_ext(const std::string& path) {
  std::string ext = std::filesystem::path(path).extension().string();
  for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return ext == ".gguf" || ext == ".safetensors";
}

} // namespace

bool MediaEngine::is_catalog_id_installed(const std::string& catalog_id) const noexcept {
  if (catalog_id == "klein-9b" && is_configured()) return true;
  if (catalog_id == "h3-image" && is_h3_image_configured()) return true;
  if (catalog_id == "h3-video" && is_h3_video_configured()) return true;
  if (!find_catalog_entry(catalog_id)) return false;
  std::error_code ec;
  const std::filesystem::path marker = std::filesystem::path(cfg_.models_dir) / catalog_id / "imported.json";
  return std::filesystem::is_regular_file(marker, ec) && !ec;
}

bool MediaEngine::is_catalog_id_supported(const std::string& catalog_id) const noexcept {
  return find_catalog_entry(catalog_id) != nullptr;
}

void MediaEngine::auto_detect_local_models() {
  namespace fs = std::filesystem;
  const std::string models_dir = snapshot_config().models_dir;
  std::vector<fs::path> search_roots;
  std::error_code ec;
  const fs::path base_models(models_dir);
  if (fs::is_directory(base_models, ec) && !ec) {
    search_roots.push_back(base_models);
  }

  auto add_imported_dirs = [&](const std::string& catalog_id) {
    const fs::path marker = base_models / catalog_id / "imported.json";
    std::ifstream f(marker);
    if (!f.is_open()) return;
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string raw = ss.str();
    const std::string p = json::get_string(raw, "path", "");
    if (!p.empty()) {
      const fs::path fp(p);
      if (fp.has_parent_path()) {
        const fs::path par = fp.parent_path();
        search_roots.push_back(par);
        if (par.has_parent_path()) {
          const fs::path gp = par.parent_path();
          for (const char* sub : {"diffusion_models", "text_encoders", "vae"}) {
            const fs::path cand = gp / sub;
            std::error_code sec;
            if (fs::is_directory(cand, sec) && !sec) search_roots.push_back(cand);
          }
        }
      }
    }
  };
  add_imported_dirs("klein-9b");
  add_imported_dirs("h3-image");
  add_imported_dirs("h3-video");

  std::vector<fs::path> files;
  for (const auto& root : search_roots) {
    std::error_code rec;
    if (!fs::is_directory(root, rec) || rec) continue;
    for (const auto& de : fs::recursive_directory_iterator(
             root, fs::directory_options::skip_permission_denied, rec)) {
      if (rec) break;
      std::error_code fec;
      if (!de.is_regular_file(fec) || fec) continue;
      const std::string p = de.path().string();
      if (has_model_ext(p)) files.push_back(de.path());
    }
  }

  std::string klein_dit, klein_te, klein_vae;
  std::string h3_te, h3_img_dit, h3_vid_dit;
  std::string h3_img_vae, h3_vid_vae, h3_audio_vae;
  auto pick_first = [](std::string& slot, const std::string& cand) {
    if (slot.empty() && file_exists(cand)) slot = cand;
  };

  for (const auto& fp : files) {
    const std::string full = fp.string();
    const std::string fname = to_lower_ascii(fp.filename().string());
    const std::string ext = to_lower_ascii(fp.extension().string());

    if (ext == ".gguf") {
      if (fname.find("klein") != std::string::npos) {
        const bool looks_te = fname.find("uncensored") != std::string::npos ||
                              fname.find("qwen") != std::string::npos ||
                              fname.find("text_encoder") != std::string::npos ||
                              fname.find("_te") != std::string::npos ||
                              fname.find("-te") != std::string::npos;
        if (looks_te) pick_first(klein_te, full);
        else pick_first(klein_dit, full);
      }
      if (fname.find("qwen3-vl") != std::string::npos ||
          (fname.find("qwen") != std::string::npos && fname.find("h3") != std::string::npos)) {
        pick_first(h3_te, full);
      }
      if (fname.find("h3") != std::string::npos && fname.find("image") != std::string::npos &&
          fname.find("vae") == std::string::npos) {
        pick_first(h3_img_dit, full);
      }
      if (fname.find("h3") != std::string::npos &&
          (fname.find("fl2va") != std::string::npos || fname.find("video") != std::string::npos) &&
          fname.find("vae") == std::string::npos) {
        pick_first(h3_vid_dit, full);
      }
    } else if (ext == ".safetensors") {
      if (fname == "ae.safetensors") {
        pick_first(klein_vae, full);
      } else if (fname.find("h3") != std::string::npos && fname.find("vae") != std::string::npos) {
        if (fname.find("image") != std::string::npos) pick_first(h3_img_vae, full);
        else if (fname.find("video") != std::string::npos) pick_first(h3_vid_vae, full);
        else if (fname.find("audio") != std::string::npos) pick_first(h3_audio_vae, full);
      }
    }
  }

  auto set_if_missing = [](std::string& slot, const std::string& cand) {
    if (!file_exists(slot) && !cand.empty()) slot = cand;
  };
  std::lock_guard<std::mutex> lk(cfg_mutex_);
  set_if_missing(cfg_.klein_dit_path, klein_dit);
  set_if_missing(cfg_.klein_te_path, klein_te);
  set_if_missing(cfg_.klein_vae_path, klein_vae);
  set_if_missing(cfg_.h3_te_path, h3_te);
  set_if_missing(cfg_.h3_img_dit_path, h3_img_dit);
  set_if_missing(cfg_.h3_vid_dit_path, h3_vid_dit);
  set_if_missing(cfg_.h3_img_vae_path, h3_img_vae);
  set_if_missing(cfg_.h3_vid_vae_path, h3_vid_vae);
  set_if_missing(cfg_.h3_audio_vae_path, h3_audio_vae);
}

bool MediaEngine::start_model_download(const std::string& catalog_id, uint64_t job_id, std::string& error) {
  const CatalogEntry* entry = find_catalog_entry(catalog_id);
  if (!entry) {
    error = "unknown_catalog_id";
    return false;
  }
  const std::string curl_exe = find_curl_cli();
  const std::string hf_exe = find_hf_cli();
  const std::filesystem::path dest = std::filesystem::path(cfg_.models_dir) / entry->id;
  std::error_code ec;
  std::filesystem::create_directories(dest, ec);
  if (ec) {
    error = "models_dir_create_failed";
    return false;
  }
  const std::string cid = entry->id;
  const std::string repo = entry->repo;
  const std::string dest_str = dest.string();
  const uint64_t fallback_total = entry->estimated_bytes;
  std::lock_guard<std::mutex> dlock(dl_mutex_);
  if (!running_.load()) {
    error = "engine_stopped";
    return false;
  }
  sched_.update_job(job_id, JobStatus::Running, "downloading:0:" + std::to_string(fallback_total) + ":0");
  dl_threads_.emplace_back([this, job_id, cid, curl_exe, hf_exe, repo, dest_str, fallback_total]() {
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<bool> done{false};
    std::atomic<uint64_t> target_total{fallback_total};
    std::thread monitor([this, job_id, dest_str, &target_total, &done]() {
      uint64_t prev_bytes = 0;
      auto prev_t = std::chrono::steady_clock::now();
      while (!done.load()) {
        for (int i = 0; i < 10 && !done.load(); ++i) {
          std::this_thread::sleep_for(std::chrono::milliseconds(150));
        }
        if (done.load()) break;
        uint64_t total_on_disk = 0;
        std::error_code it_ec;
        for (const auto& de : std::filesystem::recursive_directory_iterator(
                 dest_str, std::filesystem::directory_options::skip_permission_denied, it_ec)) {
          if (it_ec) break;
          std::error_code f_ec;
          if (de.is_regular_file(f_ec) && !f_ec) {
            const uintmax_t sz = de.file_size(f_ec);
            if (!f_ec) total_on_disk += static_cast<uint64_t>(sz);
          }
        }
        const auto now = std::chrono::steady_clock::now();
        const double dt_s = std::chrono::duration<double>(now - prev_t).count();
        const double mb_s = (dt_s > 0.05 && total_on_disk >= prev_bytes)
            ? (static_cast<double>(total_on_disk - prev_bytes) / (1024.0 * 1024.0) / dt_s)
            : 0.0;
        prev_bytes = total_on_disk;
        prev_t = now;
        const uint64_t mb_s_int = static_cast<uint64_t>(mb_s + 0.5);
        sched_.update_job(job_id, JobStatus::Running,
                          "downloading:" + std::to_string(total_on_disk) + ":" +
                          std::to_string(target_total.load()) + ":" + std::to_string(mb_s_int));
      }
    });

    std::string hf_token;
    if (const char* t = std::getenv("HF_TOKEN"); t && *t) {
      hf_token = t;
    } else if (const char* t2 = std::getenv("HUGGING_FACE_HUB_TOKEN"); t2 && *t2) {
      hf_token = t2;
    }

    int rc = -1;
    std::string fail_reason;

    // 1. Native HTTPS download via system curl (zero Python / zero hf CLI required)
    struct CurlAuthConfigGuard {
      std::filesystem::path path;
      ~CurlAuthConfigGuard() {
        if (!path.empty()) {
          std::error_code ec;
          std::filesystem::remove(path, ec);
        }
      }
    } auth_cfg;
    if (!hf_token.empty()) {
      std::string sanitized;
      sanitized.reserve(hf_token.size());
      for (unsigned char c : hf_token) {
        if (c > 0x1F && c != 0x7F && c != '"' && c != '\\') sanitized.push_back(static_cast<char>(c));
      }
      if (!sanitized.empty()) {
        std::error_code cec;
        const std::filesystem::path tmp_cfg =
            std::filesystem::temp_directory_path(cec) /
            ("felsic_hf_" + std::to_string(job_id) + ".curl");
        if (!cec) {
          std::ofstream cf(tmp_cfg, std::ios::trunc);
          if (cf.is_open()) {
            cf << "header = \"Authorization: Bearer " << sanitized << "\"\n";
            cf.close();
            std::error_code pec;
            std::filesystem::permissions(
                tmp_cfg,
                std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                std::filesystem::perm_options::replace, pec);
            auth_cfg.path = tmp_cfg;
          }
        }
      }
    }

    std::vector<std::string> tree_args = {
        "-sSL", "--connect-timeout", "15", "-w", "\n%{http_code}",
    };
    if (!auth_cfg.path.empty()) {
      tree_args.push_back("--config");
      tree_args.push_back(auth_cfg.path.string());
    }
    tree_args.push_back("https://huggingface.co/api/models/" + repo + "/tree/main?recursive=1");

    std::string tree_out;
    const int tree_rc = run_process_capture(curl_exe, tree_args, tree_out);
    if (tree_rc == 0) {
      int http_code = 0;
      const size_t nl = tree_out.rfind('\n');
      std::string json_body = tree_out;
      if (nl != std::string::npos) {
        try { http_code = std::stoi(tree_out.substr(nl + 1)); } catch (...) {}
        json_body = tree_out.substr(0, nl);
      }
      if (http_code == 401 || http_code == 403) {
        rc = 1;
        fail_reason = "hf_auth_required";
      } else if (http_code == 200) {
        const auto all_files = parse_hf_tree_json(json_body);
        std::vector<RepoFileEntry> wanted;
        uint64_t sum_bytes = 0;
        for (const auto& f : all_files) {
          if (should_download_repo_file(cid, f.path)) {
            wanted.push_back(f);
            sum_bytes += f.size;
          }
        }
        if (wanted.empty()) {
          // Fallback: take all .gguf / .safetensors if filter matched nothing
          for (const auto& f : all_files) {
            if (has_model_ext(f.path)) {
              wanted.push_back(f);
              sum_bytes += f.size;
            }
          }
        }
        if (sum_bytes > 0) target_total.store(sum_bytes);
        if (!wanted.empty()) {
          rc = 0;
          for (const auto& f : wanted) {
            if (!running_.load()) {
              rc = 1;
              fail_reason = "download_cancelled";
              break;
            }
            const std::filesystem::path target_path = std::filesystem::path(dest_str) / f.path;
            std::error_code pec;
            std::filesystem::create_directories(target_path.parent_path(), pec);
            if (pec) {
              rc = 1;
              fail_reason = "models_dir_create_failed";
              break;
            }
            if (file_exists(target_path.string()) && f.size > 0) {
              std::error_code sec;
              const auto existing_sz = std::filesystem::file_size(target_path, sec);
              if (!sec && static_cast<uint64_t>(existing_sz) == f.size) {
                continue;
              }
            }
            const std::filesystem::path part_path = target_path.string() + ".part";
            std::vector<std::string> dl_args = {
                "-fSL", "--retry", "3", "--retry-delay", "2", "--connect-timeout", "20",
                "-C", "-", "-o", part_path.string(),
            };
            if (!auth_cfg.path.empty()) {
              dl_args.push_back("--config");
              dl_args.push_back(auth_cfg.path.string());
            }
            dl_args.push_back("https://huggingface.co/" + repo + "/resolve/main/" + url_encode_path(f.path));
            const int dl_rc = run_process_direct(curl_exe, dl_args);
            if (dl_rc != 0) {
              rc = dl_rc;
              fail_reason = (dl_rc == 22) ? "hf_auth_required" : ("curl_download_failed:" + std::to_string(dl_rc));
              break;
            }
            std::error_code rec;
            std::filesystem::rename(part_path, target_path, rec);
            if (rec) {
              std::filesystem::remove(target_path, rec);
              std::filesystem::rename(part_path, target_path, rec);
              if (rec) {
                rc = 1;
                fail_reason = "file_rename_failed";
                break;
              }
            }
          }
        } else {
          rc = 1;
          fail_reason = "no_model_files_in_repo";
        }
      } else {
        rc = 1;
        fail_reason = "hf_api_http_" + std::to_string(http_code);
      }
    } else if (tree_rc == -1) {
      // 2. Fallback to hf CLI only if system curl was unavailable
      rc = run_process_direct(hf_exe, {"download", repo, "--local-dir", dest_str});
      if (rc == -1) fail_reason = "downloader_not_found";
      else if (rc != 0) fail_reason = "hf_download_failed:" + std::to_string(rc);
    } else {
      rc = tree_rc;
      fail_reason = "network_error";
    }

    done.store(true);
    if (monitor.joinable()) monitor.join();
    const uint64_t elapsed_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
    if (rc == 0) {
      std::error_code mec;
      std::filesystem::create_directories(dest_str, mec);
      std::ofstream mf(std::filesystem::path(dest_str) / "imported.json", std::ios::trunc);
      mf << "{\"repo\":\"" << json::escape(repo) << "\",\"source\":\"huggingface\"}\n";
      mf.flush();
      if (!mf.is_open() || !mf.good()) {
        sched_.update_job(job_id, JobStatus::Failed, "import_marker_write_failed", "", elapsed_ms);
      } else {
        auto_detect_local_models();
        sched_.update_job(job_id, JobStatus::Completed, "download_completed", "", elapsed_ms);
      }
    } else {
      sched_.update_job(job_id, JobStatus::Failed,
                        fail_reason.empty() ? ("download_failed:" + std::to_string(rc)) : fail_reason,
                        "", elapsed_ms);
    }
  });
  return true;
}

bool MediaEngine::import_local_model(const std::string& catalog_id, const std::string& local_path, std::string& error) {
  if (!find_catalog_entry(catalog_id)) {
    error = "unknown_catalog_id";
    return false;
  }
  if (local_path.empty() || !file_exists(local_path)) {
    error = "file_not_found";
    return false;
  }
  if (!has_model_ext(local_path)) {
    error = "unsupported_model_extension";
    return false;
  }
  std::error_code ec;
  const std::filesystem::path dest = std::filesystem::path(cfg_.models_dir) / catalog_id;
  std::filesystem::create_directories(dest, ec);
  if (ec) {
    error = "models_dir_create_failed";
    return false;
  }
  std::ofstream mf(dest / "imported.json", std::ios::trunc);
  if (!mf.is_open()) {
    error = "import_marker_write_failed";
    return false;
  }
  mf << "{\"path\":\"" << json::escape(local_path) << "\",\"source\":\"local_import\"}\n";
  if (!mf.good()) {
    error = "import_marker_write_failed";
    return false;
  }
  mf.close();
  auto_detect_local_models();
  return true;
}

void MediaEngine::enqueue(ImageGenTask task) {
  const int gpu_key = (task.gpu_index >= 0) ? task.gpu_index : 0;
  std::lock_guard<std::mutex> lock(workers_mutex_);
  if (!running_.load()) return;
  auto it = workers_.find(gpu_key);
  if (it == workers_.end()) {
    auto nw = std::make_unique<GpuWorker>();
    nw->queue.push(std::move(task));
    auto [inserted, ok] = workers_.emplace(gpu_key, std::move(nw));
    (void)ok;
    GpuWorker* raw = inserted->second.get();
    try {
      raw->thread = std::thread(&MediaEngine::worker_loop, this, raw);
    } catch (...) {
      workers_.erase(inserted);
      throw;
    }
    raw->cv.notify_one();
  } else {
    GpuWorker* w = it->second.get();
    {
      std::lock_guard<std::mutex> qlock(w->mutex);
      w->queue.push(std::move(task));
    }
    w->cv.notify_one();
  }
}

void MediaEngine::worker_loop(GpuWorker* worker) {
  while (true) {
    ImageGenTask task;
    {
      std::unique_lock<std::mutex> lock(worker->mutex);
      worker->cv.wait(lock, [this, worker] { return !running_.load() || !worker->queue.empty(); });
      if (!running_.load() && worker->queue.empty()) break;
      task = std::move(worker->queue.front());
      worker->queue.pop();
    }
    run_task(task);
  }
}

void MediaEngine::run_task(const ImageGenTask& task) {
  const MediaEngineConfig cfg = snapshot_config();
  if (task.use_h3) {
    if (task.is_video) {
      if (!is_h3_video_configured()) {
        sched_.update_job(task.job_id, JobStatus::Failed, "h3_video_not_configured", "", 0);
        return;
      }
      if (task.width < 64 || task.height < 64 || task.width > 1536 || task.height > 1536 ||
          (task.width % 32) != 0 || (task.height % 32) != 0 || task.steps < 1 || task.steps > 50) {
        sched_.update_job(task.job_id, JobStatus::Failed, "invalid_video_dimensions_or_steps", "", 0);
        return;
      }
      dm_.refresh_memory();
      const LeaseResult lease = dm_.acquire_lease(task.gpu_index, "h3-video-job-" + std::to_string(task.job_id),
                                                  cfg.h3_vram_lease_bytes);
      if (!lease.ok) {
        sched_.update_job(task.job_id, JobStatus::Failed, "vram_lease_denied:" + lease.error, "", 0);
        return;
      }
      struct LeaseGuard {
        DeviceManager& dm;
        uint64_t id;
        bool active = true;
        ~LeaseGuard() { if (active) { dm.release_lease(id); dm.refresh_memory(); } }
      } lease_guard{dm_, lease.lease_id};
      const std::string out_name = "h3_video_job" + std::to_string(task.job_id) + ".mp4";
      std::error_code ec;
      const std::filesystem::path out_path = std::filesystem::absolute(std::filesystem::path(cfg.output_dir) / out_name, ec);
      if (ec) {
        sched_.update_job(task.job_id, JobStatus::Failed, "output_path_error", "", 0);
        return;
      }
      std::filesystem::create_directories(out_path.parent_path(), ec);
      sched_.update_job(task.job_id, JobStatus::Running, "generating_h3_video_on_gpu_" + std::to_string(task.gpu_index));
      const auto t0 = std::chrono::steady_clock::now();
      std::string err;
      bool ok = false;
      const int dev = task.gpu_index >= 0 ? task.gpu_index : 0;
      const uint32_t ph = static_cast<uint32_t>(task.height / 32);
      const uint32_t pw = static_cast<uint32_t>(task.width / 32);
      const uint32_t pt = static_cast<uint32_t>(std::clamp((task.video_frames + 3) / 4, 1, 32));
      const uint32_t vid_tokens = pt * ph * pw;
      const uint32_t out_f = pt * 4u;
      const uint32_t fps = static_cast<uint32_t>(std::clamp(task.fps, 1, 60));
      const double duration_s = static_cast<double>(out_f) / static_cast<double>(fps);
      const uint32_t aud_t = std::max<uint32_t>(1u, static_cast<uint32_t>(std::lround(duration_s * 12.5)));
      const uint32_t aud_tokens = 2u * aud_t;
      const bool with_audio = file_exists(cfg.h3_audio_vae_path);

      auto f16_to_f32_local = [](uint16_t h) noexcept -> float {
        const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
        const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
        const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
        uint32_t bits = 0;
        if (exp == 0) {
          if (mant == 0) bits = sign;
          else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
          }
        } else if (exp == 31) {
          bits = sign | 0x7F800000u | (mant << 13);
        } else {
          bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
      };
      auto run_ffmpeg = [&](const std::vector<std::string>& args) -> int {
        const std::string exe = cfg.ffmpeg_path.empty() ? "ffmpeg" : cfg.ffmpeg_path;
#ifdef _WIN32
        auto quote = [](const std::string& arg) {
          std::string out = "\"";
          size_t bs = 0;
          for (char c : arg) {
            if (c == '\\') ++bs;
            else if (c == '"') { out.append(bs * 2u + 1u, '\\'); out.push_back('"'); bs = 0; }
            else { out.append(bs, '\\'); out.push_back(c); bs = 0; }
          }
          out.append(bs * 2u, '\\');
          out.push_back('"');
          return out;
        };
        std::string cmdline = quote(exe);
        for (const auto& a : args) { cmdline.push_back(' '); cmdline += quote(a); }
        std::vector<char> buf(cmdline.begin(), cmdline.end());
        buf.push_back('\0');
        STARTUPINFOA si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        if (!CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) return -1;
        WaitForSingleObject(pi.hProcess, INFINITE);
        DWORD code = 1;
        GetExitCodeProcess(pi.hProcess, &code);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return static_cast<int>(code);
#else
        std::vector<char*> argv;
        argv.reserve(args.size() + 2u);
        argv.push_back(const_cast<char*>(exe.c_str()));
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        pid_t pid = -1;
        if (posix_spawnp(&pid, exe.c_str(), nullptr, nullptr, argv.data(), environ) != 0) return -1;
        int status = 0;
        while (waitpid(pid, &status, 0) < 0) {
          if (errno != EINTR) return -1;
        }
        return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
      };

      do {
        sched_.update_job(task.job_id, JobStatus::Running, "encoding_prompt");
        image::Qwen3TextEncoderLoader te_loader;
        if (!te_loader.load_gguf(cfg.h3_te_path, err)) break;
        // MiniMax-H3 Qwen3-VL expects raw prompt tokens (no Klein/chat template wrapper).
        const auto ids = te_loader.encode(task.prompt);
        if (ids.empty()) { err = "empty_prompt_tokens"; break; }
        video::H3Qwen3VlRunner te(te_loader);
        std::vector<float> cond;
        if (!te.encode_conditioning_f32(ids, cond, err, dev)) break;

        std::mt19937 rng(static_cast<uint32_t>(task.seed));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> vlat(static_cast<size_t>(vid_tokens) * 96u);
        std::vector<float> alat(static_cast<size_t>(aud_tokens) * 32u);
        for (auto& v : vlat) v = nd(rng);
        for (auto& v : alat) v = nd(rng);
        std::vector<float> vcoords(static_cast<size_t>(vid_tokens) * 3u);
        for (uint32_t t = 0; t < pt; ++t) {
          for (uint32_t y = 0; y < ph; ++y) {
            for (uint32_t x = 0; x < pw; ++x) {
              const size_t idx = (static_cast<size_t>(t) * ph + y) * pw + x;
              vcoords[idx * 3u + 0u] = static_cast<float>(t);
              vcoords[idx * 3u + 1u] = static_cast<float>(y);
              vcoords[idx * 3u + 2u] = static_cast<float>(x);
            }
          }
        }
        auto h3_shift = [](float s, float sh) -> float { return (sh * s) / (1.0f + (sh - 1.0f) * s); };
        video::H3DitRunner dit(cfg.h3_vid_dit_path, dev);
        if (!dit.load_index(err) || !dit.has_audio()) { if (err.empty()) err = "h3_vid_dit_invalid"; break; }
        std::vector<float> vvel, avel;
        bool step_ok = true;
        for (int s = 0; s < task.steps; ++s) {
          sched_.update_job(task.job_id, JobStatus::Running,
                            "step_" + std::to_string(s + 1) + "_of_" + std::to_string(task.steps));
          const float lc = 1.0f - static_cast<float>(s) / static_cast<float>(task.steps);
          const float ln = 1.0f - static_cast<float>(s + 1) / static_cast<float>(task.steps);
          const float sv_c = h3_shift(lc, 12.0f), sv_n = h3_shift(ln, 12.0f);
          const float sa_c = h3_shift(lc, 3.0f), sa_n = h3_shift(ln, 3.0f);
          const float dt_v = sv_n - sv_c, dt_a = sa_n - sa_c;
          if (!dit.predict_velocity_f32(vlat.data(), vid_tokens, vcoords.data(), cond.data(),
                                        static_cast<uint32_t>(ids.size()), 1.0f - sv_c, vvel, err,
                                        alat.data(), aud_tokens, &avel, 0u)) {
            step_ok = false;
            break;
          }
          for (size_t i = 0; i < vlat.size(); ++i) vlat[i] += dt_v * vvel[i];
          for (size_t i = 0; i < alat.size(); ++i) alat[i] += dt_a * avel[i];
        }
        dit.release_cache();
        if (!step_ok) break;
        sched_.update_job(task.job_id, JobStatus::Running, "decoding_video");

        const uint32_t lat_h = ph * 2u, lat_w = pw * 2u;
        const uint32_t out_h = lat_h * 16u, out_w = lat_w * 16u;
        std::vector<float> vae_tokens(static_cast<size_t>(pt) * lat_h * lat_w * 24u, 0.0f);
        for (uint32_t t = 0; t < pt; ++t) {
          for (uint32_t y = 0; y < ph; ++y) {
            for (uint32_t x = 0; x < pw; ++x) {
              const float* p = vlat.data() + ((static_cast<size_t>(t) * ph + y) * pw + x) * 96u;
              for (uint32_t py = 0; py < 2u; ++py) {
                for (uint32_t px = 0; px < 2u; ++px) {
                  float* dst = vae_tokens.data() + ((static_cast<size_t>(t) * lat_h + (y * 2u + py)) * lat_w + (x * 2u + px)) * 24u;
                  for (uint32_t c = 0; c < 24u; ++c) dst[c] = p[c * 4u + py * 2u + px];
                }
              }
            }
          }
        }
        video::H3ImageVaeLoader vvae_loader;
        if (!vvae_loader.load_index(cfg.h3_vid_vae_path, err)) break;
        if (vvae_loader.has_latents_stats()) {
          std::vector<uint16_t> mh, sh;
          if (!vvae_loader.read_tensor_f16(vvae_loader.latents_mean(), mh, err) ||
              !vvae_loader.read_tensor_f16(vvae_loader.latents_std(), sh, err) ||
              mh.size() != 24 || sh.size() != 24) {
            if (err.empty()) err = "vvae_latents_stats_invalid";
            break;
          }
          const size_t ntok = static_cast<size_t>(pt) * lat_h * lat_w;
          for (size_t t = 0; t < ntok; ++t) {
            float* p = vae_tokens.data() + t * 24u;
            for (uint32_t c = 0; c < 24u; ++c) p[c] = p[c] * f16_to_f32_local(sh[c]) + f16_to_f32_local(mh[c]);
          }
        }
        video::H3VaeDecoder vvae(vvae_loader);
        std::vector<uint8_t> frames_rgb;
        uint32_t got_f = out_f, got_w = out_w, got_h = out_h;
        if (lat_h <= 16u && lat_w <= 16u) {
          std::vector<float> vid_patches;
          if (!vvae.decode_tokens_cuda_f32(vae_tokens.data(), pt * lat_h * lat_w, vid_patches, err, dev, pt, lat_h, lat_w)) break;
          if (!video::unpatchify_h3_video_to_rgb24(vid_patches.data(), pt, lat_h, lat_w, frames_rgb, got_f, got_w, got_h)) {
            err = "video_unpatchify_failed";
            break;
          }
        } else {
          constexpr uint32_t kTile = 16u, kStride = 8u;
          constexpr float kBlendPx = 64.0f;
          auto build_starts = [](uint32_t full) -> std::vector<uint32_t> {
            if (full <= kTile) return {0u};
            std::vector<uint32_t> st;
            for (uint32_t s = 0u; s + kTile < full; s += kStride) st.push_back(s);
            const uint32_t last = full - kTile;
            if (st.empty() || st.back() != last) st.push_back(last);
            return st;
          };
          const auto ys = build_starts(lat_h);
          const auto xs = build_starts(lat_w);
          const size_t frame_px = static_cast<size_t>(out_h) * out_w;
          std::vector<float> acc(static_cast<size_t>(out_f) * frame_px * 3u, 0.0f);
          std::vector<float> wacc(frame_px, 0.0f);
          std::vector<float> tile_in(static_cast<size_t>(pt) * kTile * kTile * 24u);
          std::vector<float> tile_out;
          bool tile_ok = true;
          for (size_t iy = 0; iy < ys.size() && tile_ok; ++iy) {
            const uint32_t y0 = ys[iy], th = std::min(kTile, lat_h - y0);
            for (size_t ix = 0; ix < xs.size() && tile_ok; ++ix) {
              const uint32_t x0 = xs[ix], tw = std::min(kTile, lat_w - x0);
              for (uint32_t tb = 0; tb < pt; ++tb) {
                for (uint32_t y = 0; y < th; ++y) {
                  for (uint32_t x = 0; x < tw; ++x) {
                    const float* src = vae_tokens.data() + ((static_cast<size_t>(tb) * lat_h + (y0 + y)) * lat_w + (x0 + x)) * 24u;
                    float* dst = tile_in.data() + ((static_cast<size_t>(tb) * th + y) * tw + x) * 24u;
                    std::memcpy(dst, src, 24u * sizeof(float));
                  }
                }
              }
              if (!vvae.decode_tokens_cuda_f32(tile_in.data(), pt * th * tw, tile_out, err, dev, pt, th, tw)) {
                tile_ok = false;
                break;
              }
              const uint32_t py_full = th * 16u, px_full = tw * 16u;
              for (uint32_t ly = 0; ly < py_full; ++ly) {
                float wy = 1.0f;
                if (iy > 0) wy = std::min(wy, (static_cast<float>(ly) + 0.5f) / kBlendPx);
                if (iy + 1u < ys.size()) wy = std::min(wy, (static_cast<float>(py_full - 1u - ly) + 0.5f) / kBlendPx);
                wy = std::clamp(wy, 0.0f, 1.0f);
                const uint32_t oy = y0 * 16u + ly;
                for (uint32_t lx = 0; lx < px_full; ++lx) {
                  float wx = 1.0f;
                  if (ix > 0) wx = std::min(wx, (static_cast<float>(lx) + 0.5f) / kBlendPx);
                  if (ix + 1u < xs.size()) wx = std::min(wx, (static_cast<float>(px_full - 1u - lx) + 0.5f) / kBlendPx);
                  wx = std::clamp(wx, 0.0f, 1.0f);
                  wacc[static_cast<size_t>(oy) * out_w + (x0 * 16u + lx)] += wy * wx;
                }
              }
              for (uint32_t tb = 0; tb < pt; ++tb) {
                for (uint32_t yb = 0; yb < th; ++yb) {
                  for (uint32_t xb = 0; xb < tw; ++xb) {
                    const float* p = tile_out.data() + ((static_cast<size_t>(tb) * th + yb) * tw + xb) * 3072u;
                    for (uint32_t lt = 0; lt < 4u; ++lt) {
                      float* facc = acc.data() + static_cast<size_t>(tb * 4u + lt) * frame_px * 3u;
                      for (uint32_t py = 0; py < 16u; ++py) {
                        const uint32_t ly = yb * 16u + py, oy = y0 * 16u + ly;
                        float wy = 1.0f;
                        if (iy > 0) wy = std::min(wy, (static_cast<float>(ly) + 0.5f) / kBlendPx);
                        if (iy + 1u < ys.size()) wy = std::min(wy, (static_cast<float>(py_full - 1u - ly) + 0.5f) / kBlendPx);
                        wy = std::clamp(wy, 0.0f, 1.0f);
                        for (uint32_t px = 0; px < 16u; ++px) {
                          const uint32_t lx = xb * 16u + px, ox = x0 * 16u + lx;
                          float wx = 1.0f;
                          if (ix > 0) wx = std::min(wx, (static_cast<float>(lx) + 0.5f) / kBlendPx);
                          if (ix + 1u < xs.size()) wx = std::min(wx, (static_cast<float>(px_full - 1u - lx) + 0.5f) / kBlendPx);
                          wx = std::clamp(wx, 0.0f, 1.0f);
                          const float w = wy * wx;
                          const size_t oidx = (static_cast<size_t>(oy) * out_w + ox) * 3u;
                          const size_t off = static_cast<size_t>(lt) * 256u + static_cast<size_t>(py) * 16u + px;
                          facc[oidx + 0u] += w * p[0u * 1024u + off];
                          facc[oidx + 1u] += w * p[1u * 1024u + off];
                          facc[oidx + 2u] += w * p[2u * 1024u + off];
                        }
                      }
                    }
                  }
                }
              }
            }
          }
          if (!tile_ok) break;
          static constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
          static constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};
          frames_rgb.resize(static_cast<size_t>(out_f) * frame_px * 3u);
          for (uint32_t fi = 0; fi < out_f; ++fi) {
            const float* facc = acc.data() + static_cast<size_t>(fi) * frame_px * 3u;
            uint8_t* fdst = frames_rgb.data() + static_cast<size_t>(fi) * frame_px * 3u;
            for (size_t i = 0; i < frame_px; ++i) {
              const float inv = (wacc[i] > 0.0f) ? (1.0f / wacc[i]) : 1.0f;
              for (uint32_t c = 0; c < 3u; ++c) {
                const float v = facc[i * 3u + c] * inv;
                const float u = std::isfinite(v) ? std::clamp(v * kStd[c] + kMean[c], 0.0f, 1.0f) : 0.0f;
                fdst[i * 3u + c] = static_cast<uint8_t>(std::clamp(std::lround(u * 255.0f), 0L, 255L));
              }
            }
          }
        }
        vvae.release_cache();

        const std::string raw_vid = out_path.string() + ".rgb24";
        const std::string tmp_wav = out_path.string() + ".wav";
        struct TempFileGuard {
          std::string path;
          bool active = false;
          ~TempFileGuard() { if (active && !path.empty()) std::remove(path.c_str()); }
        };
        TempFileGuard raw_guard{raw_vid, true};
        TempFileGuard wav_guard{tmp_wav, false};
        {
          std::ofstream rf(raw_vid, std::ios::binary | std::ios::trunc);
          rf.write(reinterpret_cast<const char*>(frames_rgb.data()), static_cast<std::streamsize>(frames_rgb.size()));
          if (!rf.good()) { err = "rawvideo_write_failed"; break; }
        }
        bool has_wav = false;
        if (with_audio) {
          sched_.update_job(task.job_id, JobStatus::Running, "decoding_audio");
          std::vector<float> wav_l, wav_r;
          if (!video::decode_h3_audio_vae_f32(cfg.h3_audio_vae_path, alat.data(), aud_t, wav_l, wav_r, err)) {
            break;
          }
          wav_guard.active = true;
          if (!video::write_wav_stereo_pcm16(tmp_wav, wav_l.data(), wav_r.data(), wav_l.size(), 32000u)) {
            err = "wav_write_failed";
            break;
          }
          has_wav = true;
        }
        std::vector<std::string> ff_args = {
            "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", std::to_string(got_w) + "x" + std::to_string(got_h),
            "-r", std::to_string(fps), "-i", raw_vid};
        if (has_wav) {
          ff_args.push_back("-i");
          ff_args.push_back(tmp_wav);
        }
        ff_args.insert(ff_args.end(), {"-c:v", "libx264", "-pix_fmt", "yuv420p"});
        if (has_wav) ff_args.insert(ff_args.end(), {"-c:a", "aac", "-shortest"});
        ff_args.push_back(out_path.string());
        sched_.update_job(task.job_id, JobStatus::Running, "muxing_video");
        const int rc = run_ffmpeg(ff_args);
        if (rc != 0) { err = "ffmpeg_mux_failed:" + std::to_string(rc); break; }
        ok = true;
      } while (false);

      const uint64_t elapsed_ms = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
      if (ok && file_exists(out_path.string())) {
        sched_.update_job(task.job_id, JobStatus::Completed, "video_generated_h3_native", out_name, elapsed_ms);
      } else {
        sched_.update_job(task.job_id, JobStatus::Failed, "native_h3_video_failed:" + err, "", elapsed_ms);
      }
      return;
    }

    // Native H3 Image generation
    if (!is_h3_image_configured()) {
      sched_.update_job(task.job_id, JobStatus::Failed, "h3_image_not_configured", "", 0);
      return;
    }
    if (task.width < 64 || task.height < 64 || task.width > 1536 || task.height > 1536 ||
        (task.width % 32) != 0 || (task.height % 32) != 0 || task.steps < 1 || task.steps > 50) {
      sched_.update_job(task.job_id, JobStatus::Failed, "invalid_image_dimensions_or_steps", "", 0);
      return;
    }
    dm_.refresh_memory();
    const LeaseResult lease = dm_.acquire_lease(task.gpu_index, "h3-image-job-" + std::to_string(task.job_id),
                                                cfg.h3_vram_lease_bytes);
    if (!lease.ok) {
      sched_.update_job(task.job_id, JobStatus::Failed, "vram_lease_denied:" + lease.error, "", 0);
      return;
    }
    struct LeaseGuard {
      DeviceManager& dm;
      uint64_t id;
      bool active = true;
      ~LeaseGuard() { if (active) { dm.release_lease(id); dm.refresh_memory(); } }
    } lease_guard{dm_, lease.lease_id};
    const std::string out_name = "h3_image_job" + std::to_string(task.job_id) + ".png";
    std::error_code ec;
    const std::filesystem::path out_path = std::filesystem::absolute(std::filesystem::path(cfg.output_dir) / out_name, ec);
    if (ec) {
      sched_.update_job(task.job_id, JobStatus::Failed, "output_path_error", "", 0);
      return;
    }
    std::filesystem::create_directories(out_path.parent_path(), ec);
    sched_.update_job(task.job_id, JobStatus::Running, "generating_h3_image_on_gpu_" + std::to_string(task.gpu_index));
    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    bool ok = false;
    const int dev = task.gpu_index >= 0 ? task.gpu_index : 0;
    const uint32_t ph = static_cast<uint32_t>(task.height / 32);
    const uint32_t pw = static_cast<uint32_t>(task.width / 32);
    const uint32_t vid_tokens = ph * pw;

    do {
      sched_.update_job(task.job_id, JobStatus::Running, "encoding_prompt");
      image::Qwen3TextEncoderLoader te_loader;
      if (!te_loader.load_gguf(cfg.h3_te_path, err)) break;
      // MiniMax-H3 Qwen3-VL expects raw prompt tokens (no Klein/chat template wrapper).
      const auto ids = te_loader.encode(task.prompt);
      if (ids.empty()) { err = "empty_prompt_tokens"; break; }
      video::H3Qwen3VlRunner te(te_loader);
      std::vector<float> cond;
      if (!te.encode_conditioning_f32(ids, cond, err, dev)) break;

      std::mt19937 rng(static_cast<uint32_t>(task.seed));
      std::normal_distribution<float> nd(0.0f, 1.0f);
      std::vector<float> lat(static_cast<size_t>(vid_tokens) * 96u);
      for (auto& v : lat) v = nd(rng);

      video::H3DitRunner dit(cfg.h3_img_dit_path, dev);
      if (!dit.load_index(err)) break;
      const uint32_t out_dim = dit.video_out_dim();
      static constexpr float kH3ImagePddSigmas[7] = {1.0f, 0.9675f, 0.8875f, 0.75f, 0.5328f, 0.232f, 0.0f};
      auto h3_shift = [](float s, float sh) -> float { return (sh * s) / (1.0f + (sh - 1.0f) * s); };
      const bool use_pdd_grid = (out_dim == 576u && task.steps == 6);
      std::vector<float> vel;
      bool step_ok = true;
      for (int s = 0; s < task.steps; ++s) {
        sched_.update_job(task.job_id, JobStatus::Running,
                          "step_" + std::to_string(s + 1) + "_of_" + std::to_string(task.steps));
        const float lc = 1.0f - static_cast<float>(s) / static_cast<float>(task.steps);
        const float ln = 1.0f - static_cast<float>(s + 1) / static_cast<float>(task.steps);
        const float sc = use_pdd_grid ? kH3ImagePddSigmas[s] : h3_shift(lc, 12.0f);
        const float sn = use_pdd_grid ? kH3ImagePddSigmas[s + 1] : h3_shift(ln, 12.0f);
        const float dt = sn - sc;
        if (!dit.predict_velocity_f32(lat.data(), vid_tokens, nullptr, cond.data(),
                                      static_cast<uint32_t>(ids.size()), 1.0f - sc, vel, err,
                                      nullptr, 0, nullptr, 0u)) {
          step_ok = false;
          break;
        }
        const uint32_t pdd_head = (out_dim == 576u) ? std::min<uint32_t>(static_cast<uint32_t>(s), 5u) : 0u;
        for (uint32_t i = 0; i < vid_tokens; ++i) {
          float* lp = lat.data() + static_cast<size_t>(i) * 96u;
          const float* vp0 = vel.data() + static_cast<size_t>(i) * out_dim;
          const float* vps = vp0 + static_cast<size_t>(pdd_head) * 96u;
          for (uint32_t c = 0; c < 96u; ++c) {
            const float v = (pdd_head == 0u) ? vp0[c] : (vp0[c] + vps[c]);
            lp[c] += dt * v;
          }
        }
      }
      dit.release_cache();
      if (!step_ok) break;
      sched_.update_job(task.job_id, JobStatus::Running, "decoding_image");

      const uint32_t lat_h = ph * 2u, lat_w = pw * 2u;
      const uint32_t img_h = lat_h * 16u, img_w = lat_w * 16u;
      std::vector<float> vae_tokens(static_cast<size_t>(lat_h) * lat_w * 24u, 0.0f);
      for (uint32_t y = 0; y < ph; ++y) {
        for (uint32_t x = 0; x < pw; ++x) {
          const float* p = lat.data() + (static_cast<size_t>(y) * pw + x) * 96u;
          for (uint32_t py = 0; py < 2u; ++py) {
            for (uint32_t px = 0; px < 2u; ++px) {
              float* dst = vae_tokens.data() + (static_cast<size_t>(y * 2u + py) * lat_w + (x * 2u + px)) * 24u;
              for (uint32_t c = 0; c < 24u; ++c) dst[c] = p[c * 4u + py * 2u + px];
            }
          }
        }
      }
      static constexpr float kLatMean[24] = {
          0.8579f, -0.9604f, 1.0664f, -0.5088f, -0.2727f, -1.3672f, -0.2554f, -0.269f,
          -0.5376f, -0.0464f, 0.6655f, 0.1969f, -0.5459f, -0.4036f, -0.2368f, 0.2593f,
          -0.3013f, 0.2113f, -1.1211f, 0.3582f, -0.0422f, 0.2605f, 0.2286f, 0.7056f};
      static constexpr float kLatStd[24] = {
          1.2227f, 1.2764f, 1.6836f, 1.7549f, 1.5635f, 2.1934f, 0.9653f, 1.0566f,
          0.8418f, 0.7729f, 1.8955f, 0.9468f, 0.7998f, 0.45f, 0.7197f, 0.6938f,
          2.9609f, 2.7695f, 3.0488f, 2.1094f, 3.2754f, 3.1621f, 2.2812f, 2.6133f};
      for (uint32_t t = 0; t < lat_h * lat_w; ++t) {
        float* p = vae_tokens.data() + static_cast<size_t>(t) * 24u;
        for (uint32_t c = 0; c < 24u; ++c) p[c] = p[c] * kLatStd[c] + kLatMean[c];
      }
      video::H3ImageVaeLoader vae_loader;
      if (!vae_loader.load_index(cfg.h3_img_vae_path, err)) break;
      video::H3VaeDecoder vae(vae_loader);
      std::vector<uint8_t> rgb;
      uint32_t ow = img_w, oh = img_h;
      if (lat_h <= 16u && lat_w <= 16u) {
        std::vector<float> rgb_patches;
        if (!vae.decode_tokens_cuda_f32(vae_tokens.data(), lat_h * lat_w, rgb_patches, err, dev, 1u, lat_h, lat_w)) break;
        if (!video::unpatchify_h3_image_to_rgb24(rgb_patches.data(), lat_h, lat_w, rgb, ow, oh)) {
          err = "image_unpatchify_failed";
          break;
        }
      } else {
        constexpr uint32_t kTile = 16u, kStride = 8u;
        constexpr float kBlendPx = 64.0f;
        auto build_starts = [](uint32_t full) -> std::vector<uint32_t> {
          if (full <= kTile) return {0u};
          std::vector<uint32_t> st;
          for (uint32_t s = 0u; s + kTile < full; s += kStride) st.push_back(s);
          const uint32_t last = full - kTile;
          if (st.empty() || st.back() != last) st.push_back(last);
          return st;
        };
        const auto ys = build_starts(lat_h);
        const auto xs = build_starts(lat_w);
        std::vector<float> acc(static_cast<size_t>(img_h) * img_w * 3u, 0.0f);
        std::vector<float> wacc(static_cast<size_t>(img_h) * img_w, 0.0f);
        std::vector<float> tile_in(static_cast<size_t>(kTile) * kTile * 24u);
        std::vector<float> tile_out;
        bool tile_ok = true;
        for (size_t iy = 0; iy < ys.size() && tile_ok; ++iy) {
          const uint32_t y0 = ys[iy], th = std::min(kTile, lat_h - y0);
          for (size_t ix = 0; ix < xs.size() && tile_ok; ++ix) {
            const uint32_t x0 = xs[ix], tw = std::min(kTile, lat_w - x0);
            for (uint32_t y = 0; y < th; ++y) {
              for (uint32_t x = 0; x < tw; ++x) {
                const float* src = vae_tokens.data() + ((static_cast<size_t>(y0 + y) * lat_w) + (x0 + x)) * 24u;
                float* dst = tile_in.data() + (static_cast<size_t>(y) * tw + x) * 24u;
                std::memcpy(dst, src, 24u * sizeof(float));
              }
            }
            if (!vae.decode_tokens_cuda_f32(tile_in.data(), th * tw, tile_out, err, dev, 1u, th, tw)) {
              tile_ok = false;
              break;
            }
            const uint32_t py_full = th * 16u, px_full = tw * 16u;
            for (uint32_t yb = 0; yb < th; ++yb) {
              for (uint32_t xb = 0; xb < tw; ++xb) {
                const float* p = tile_out.data() + (static_cast<size_t>(yb) * tw + xb) * 768u;
                for (uint32_t py = 0; py < 16u; ++py) {
                  const uint32_t ly = yb * 16u + py, oy = y0 * 16u + ly;
                  float wy = 1.0f;
                  if (iy > 0) wy = std::min(wy, (static_cast<float>(ly) + 0.5f) / kBlendPx);
                  if (iy + 1u < ys.size()) wy = std::min(wy, (static_cast<float>(py_full - 1u - ly) + 0.5f) / kBlendPx);
                  wy = std::clamp(wy, 0.0f, 1.0f);
                  for (uint32_t px = 0; px < 16u; ++px) {
                    const uint32_t lx = xb * 16u + px, ox = x0 * 16u + lx;
                    float wx = 1.0f;
                    if (ix > 0) wx = std::min(wx, (static_cast<float>(lx) + 0.5f) / kBlendPx);
                    if (ix + 1u < xs.size()) wx = std::min(wx, (static_cast<float>(px_full - 1u - lx) + 0.5f) / kBlendPx);
                    wx = std::clamp(wx, 0.0f, 1.0f);
                    const float w = wy * wx;
                    const size_t oidx = static_cast<size_t>(oy) * img_w + ox;
                    const size_t off = static_cast<size_t>(py) * 16u + px;
                    acc[oidx * 3u + 0u] += w * p[0u * 256u + off];
                    acc[oidx * 3u + 1u] += w * p[1u * 256u + off];
                    acc[oidx * 3u + 2u] += w * p[2u * 256u + off];
                    wacc[oidx] += w;
                  }
                }
              }
            }
          }
        }
        if (!tile_ok) break;
        static constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
        static constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};
        rgb.resize(static_cast<size_t>(img_h) * img_w * 3u);
        for (size_t i = 0; i < static_cast<size_t>(img_h) * img_w; ++i) {
          const float inv = (wacc[i] > 0.0f) ? (1.0f / wacc[i]) : 1.0f;
          for (uint32_t c = 0; c < 3u; ++c) {
            const float v = acc[i * 3u + c] * inv;
            const float u = std::isfinite(v) ? std::clamp(v * kStd[c] + kMean[c], 0.0f, 1.0f) : 0.0f;
            rgb[i * 3u + c] = static_cast<uint8_t>(std::clamp(std::lround(u * 255.0f), 0L, 255L));
          }
        }
      }
      vae.release_cache();
      if (!image::write_rgb_png(out_path.string(), rgb.data(), ow, oh)) {
        err = "write_png_failed";
        break;
      }
      ok = true;
    } while (false);

    const uint64_t elapsed_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
    if (ok && file_exists(out_path.string())) {
      sched_.update_job(task.job_id, JobStatus::Completed, "image_generated_h3_native", out_name, elapsed_ms);
    } else {
      sched_.update_job(task.job_id, JobStatus::Failed, "native_h3_image_failed:" + err, "", elapsed_ms);
    }
    return;
  }

  if (!is_configured()) {
    sched_.update_job(task.job_id, JobStatus::Failed, "klein9b_backend_not_configured", "", 0);
    return;
  }
  if (task.width < 64 || task.height < 64 || task.width > 2048 || task.height > 2048 ||
      (task.width % 16) != 0 || (task.height % 16) != 0 || task.steps < 1 || task.steps > 100) {
    sched_.update_job(task.job_id, JobStatus::Failed, "invalid_image_dimensions_or_steps", "", 0);
    return;
  }

  dm_.refresh_memory();
  const LeaseResult lease = dm_.acquire_lease(task.gpu_index, "klein-9b-job-" + std::to_string(task.job_id),
                                              cfg.klein_vram_lease_bytes);
  if (!lease.ok) {
    sched_.update_job(task.job_id, JobStatus::Failed, "vram_lease_denied:" + lease.error, "", 0);
    return;
  }

  const std::string out_name = "klein9b_job" + std::to_string(task.job_id) + ".png";
  std::error_code ec;
  const std::filesystem::path out_path = std::filesystem::absolute(std::filesystem::path(cfg.output_dir) / out_name, ec);
  if (ec) {
    dm_.release_lease(lease.lease_id);
    sched_.update_job(task.job_id, JobStatus::Failed, "output_path_error", "", 0);
    return;
  }

  sched_.update_job(task.job_id, JobStatus::Running, "generating_native_on_gpu_" + std::to_string(task.gpu_index));
  const auto t0 = std::chrono::steady_clock::now();

  std::string err;
  bool ok = false;
  do {
    const uint32_t ph = static_cast<uint32_t>(task.height / 16);
    const uint32_t pw = static_cast<uint32_t>(task.width / 16);
    const uint32_t img_len = ph * pw;

    // 1. Qwen3 prompt conditioning (full 36 layers, Flux.2 Klein 9B chat template)
    sched_.update_job(task.job_id, JobStatus::Running, "encoding_prompt");
    image::Qwen3TextEncoderLoader qwen_loader;
    if (!qwen_loader.load_gguf(cfg.klein_te_path, err)) break;
    const std::string wrapped =
        "<|im_start|>user\n" + task.prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const auto ids = qwen_loader.encode(wrapped);
    if (ids.empty()) {
      err = "empty_prompt_tokens";
      break;
    }
    const int dev = task.gpu_index >= 0 ? task.gpu_index : 0;
    image::Qwen3Runner qwen(qwen_loader);
    std::vector<float> cond;
    if (!qwen.encode_conditioning_f32(ids, cond, err, 0, dev)) break;

    // 2. Latent initialization + Klein 9B DiT denoising
    std::mt19937 rng(static_cast<uint32_t>(task.seed));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> patches(static_cast<size_t>(img_len) * 128u);
    for (auto& v : patches) v = nd(rng);

    image::Klein9BDitRunner dit(cfg.klein_dit_path, dev);
    if (!dit.load(err)) break;

    const auto sigmas = build_flux2_sigmas(static_cast<uint32_t>(task.steps), img_len);
    std::vector<float> v_pred;
    bool step_ok = true;
    for (size_t s = 0; s + 1 < sigmas.size(); ++s) {
      sched_.update_job(task.job_id, JobStatus::Running,
                        "step_" + std::to_string(s + 1) + "_of_" + std::to_string(sigmas.size() - 1));
      if (!dit.predict_velocity_f32(patches.data(), img_len, cond.data(), static_cast<uint32_t>(ids.size()),
                                    sigmas[s], v_pred, err, 0, 0, ph, pw)) {
        step_ok = false;
        break;
      }
      if (image::FlowMatchEulerScheduler::step(patches.data(), v_pred.data(),
                                               sigmas[s], sigmas[s + 1],
                                               patches.size(), patches.data()) != 0) {
        err = "euler_step_failed";
        step_ok = false;
        break;
      }
    }
    dit.release_cache();
    if (!step_ok) break;
    sched_.update_job(task.job_id, JobStatus::Running, "decoding_image");

    // 3. Flux.2 BN denormalization + unpatchify + VAE decode + PNG write
    std::vector<float> bn_mean, bn_std;
    if (!load_ae_bn_stats(cfg.klein_vae_path, bn_mean, bn_std, err)) break;
    for (uint32_t i = 0; i < img_len; ++i) {
      float* p = patches.data() + static_cast<size_t>(i) * 128u;
      for (uint32_t ch = 0; ch < 128u; ++ch) {
        p[ch] = p[ch] * bn_std[ch] + bn_mean[ch];
      }
    }
    std::vector<float> chw(32u * (ph * 2u) * (pw * 2u), 0.0f);
    unpatchify_2x2(patches.data(), ph, pw, chw.data());

    image::FluxVaeDecoder vae;
    if (!vae.load_safetensors(cfg.klein_vae_path, err)) break;
    std::vector<uint8_t> rgb;
    uint32_t out_h = 0, out_w = 0;
#ifdef FELSIC_KERNELS_CUDA
    if (!vae.decode_to_rgb24_cuda(chw.data(), ph * 2u, pw * 2u, rgb, out_h, out_w, err,
                                  task.gpu_index >= 0 ? task.gpu_index : 0)) break;
#else
    if (!vae.decode_to_rgb24(chw.data(), ph * 2u, pw * 2u, rgb, out_h, out_w, err)) break;
#endif
    if (!image::write_rgb_png(out_path.string(), rgb.data(), out_w, out_h)) {
      err = "write_png_failed";
      break;
    }
    ok = true;
  } while (false);

  const auto t1 = std::chrono::steady_clock::now();
  const uint64_t elapsed_ms = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());

  dm_.release_lease(lease.lease_id);
  dm_.refresh_memory();

  if (ok && file_exists(out_path.string())) {
    sched_.update_job(task.job_id, JobStatus::Completed, "image_generated_native", out_name, elapsed_ms);
  } else {
    sched_.update_job(task.job_id, JobStatus::Failed, "native_klein9b_failed:" + err, "", elapsed_ms);
  }
}

} // namespace felsic
