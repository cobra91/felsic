// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/media_engine.hpp"

#include "felsic/json_utils.hpp"

#include <cctype>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <vector>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#else
  #include <cstring>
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

#ifdef _WIN32
std::string quote_win_arg(const std::string& arg) {
  if (!arg.empty() && arg.find_first_of(" \t\n\v\"") == std::string::npos) {
    return arg;
  }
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

std::string build_env_block_with_gpu(int gpu_index) {
  std::vector<std::string> entries;
  LPCH env_raw = GetEnvironmentStringsA();
  if (env_raw) {
    const char* p = env_raw;
    while (*p != '\0') {
      std::string entry(p);
      p += entry.size() + 1;
      auto starts_ci = [&entry](const char* key) {
        const size_t n = std::strlen(key);
        if (entry.size() < n) return false;
        for (size_t i = 0; i < n; ++i) {
          if (std::tolower(static_cast<unsigned char>(entry[i])) != std::tolower(static_cast<unsigned char>(key[i]))) {
            return false;
          }
        }
        return true;
      };
      if (starts_ci("CUDA_VISIBLE_DEVICES=") || starts_ci("CUDA_DEVICE_ORDER=")) {
        continue;
      }
      entries.push_back(std::move(entry));
    }
    FreeEnvironmentStringsA(env_raw);
  }
  entries.push_back("CUDA_DEVICE_ORDER=PCI_BUS_ID");
  if (gpu_index >= 0) {
    entries.push_back("CUDA_VISIBLE_DEVICES=" + std::to_string(gpu_index));
  }
  std::string block;
  for (const auto& e : entries) {
    block.append(e);
    block.push_back('\0');
  }
  block.push_back('\0');
  return block;
}

int run_process_with_gpu(const std::string& exe,
                         const std::vector<std::string>& args,
                         int gpu_index,
                         const std::string& log_path) {
  std::string cmdline = quote_win_arg(exe);
  for (const auto& a : args) {
    cmdline.push_back(' ');
    cmdline += quote_win_arg(a);
  }
  std::string env_block = build_env_block_with_gpu(gpu_index);

  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof(sa);
  sa.bInheritHandle = TRUE;
  HANDLE hLog = CreateFileA(log_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa,
                            CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);

  STARTUPINFOA si{};
  si.cb = sizeof(si);
  if (hLog != INVALID_HANDLE_VALUE) {
    si.dwFlags |= STARTF_USESTDHANDLES;
    si.hStdOutput = hLog;
    si.hStdError = hLog;
    si.hStdInput = nullptr;
  }

  std::string work_dir = std::filesystem::path(exe).parent_path().string();
  PROCESS_INFORMATION pi{};
  std::vector<char> mutable_cmd(cmdline.begin(), cmdline.end());
  mutable_cmd.push_back('\0');

  BOOL ok = CreateProcessA(
      exe.c_str(),
      mutable_cmd.data(),
      nullptr,
      nullptr,
      (hLog != INVALID_HANDLE_VALUE) ? TRUE : FALSE,
      CREATE_NO_WINDOW,
      env_block.data(),
      work_dir.empty() ? nullptr : work_dir.c_str(),
      &si,
      &pi);

  if (!ok) {
    if (hLog != INVALID_HANDLE_VALUE) CloseHandle(hLog);
    return -1;
  }

  WaitForSingleObject(pi.hProcess, INFINITE);
  DWORD exit_code = 1;
  GetExitCodeProcess(pi.hProcess, &exit_code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  if (hLog != INVALID_HANDLE_VALUE) CloseHandle(hLog);
  return static_cast<int>(exit_code);
}
#else
int run_process_with_gpu(const std::string& exe,
                         const std::vector<std::string>& args,
                         int gpu_index,
                         const std::string& log_path) {
  pid_t pid = fork();
  if (pid < 0) return -1;
  if (pid == 0) {
    setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);
    if (gpu_index >= 0) {
      const std::string idx = std::to_string(gpu_index);
      setenv("CUDA_VISIBLE_DEVICES", idx.c_str(), 1);
    }
    FILE* f = std::fopen(log_path.c_str(), "wb");
    if (f) {
      dup2(fileno(f), STDOUT_FILENO);
      dup2(fileno(f), STDERR_FILENO);
      std::fclose(f);
    }
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>(exe.c_str()));
    for (const auto& a : args) {
      argv.push_back(const_cast<char*>(a.c_str()));
    }
    argv.push_back(nullptr);
    execv(exe.c_str(), argv.data());
    _exit(127);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}
#endif

} // namespace

MediaEngine::MediaEngine(DeviceManager& dm, Scheduler& sched, MediaEngineConfig cfg)
    : dm_(dm), sched_(sched), cfg_(std::move(cfg)) {
  std::error_code ec;
  std::filesystem::create_directories(cfg_.output_dir, ec);
}

MediaEngine::~MediaEngine() {
  stop();
}

bool MediaEngine::is_configured() const noexcept {
  return file_exists(cfg_.sd_cli_path) &&
         file_exists(cfg_.klein_dit_path) &&
         file_exists(cfg_.klein_te_path) &&
         file_exists(cfg_.klein_vae_path);
}

std::string MediaEngine::status_json() const {
  std::ostringstream os;
  os << "{\"backend\":\"sd-cli (POC adapter before native kernels/)\""
     << ",\"configured\":" << (is_configured() ? "true" : "false")
     << ",\"sd_cli_path\":\"" << json::escape(cfg_.sd_cli_path) << "\""
     << ",\"klein_dit_path\":\"" << json::escape(cfg_.klein_dit_path) << "\""
     << ",\"output_dir\":\"" << json::escape(cfg_.output_dir) << "\"}";
  return os.str();
}

void MediaEngine::start() {
  if (running_.exchange(true)) return;
  worker_ = std::thread(&MediaEngine::worker_loop, this);
}

void MediaEngine::stop() {
  if (!running_.exchange(false)) return;
  queue_cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
}

void MediaEngine::enqueue(ImageGenTask task) {
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    queue_.push(std::move(task));
  }
  queue_cv_.notify_one();
}

void MediaEngine::worker_loop() {
  while (running_.load()) {
    ImageGenTask task;
    {
      std::unique_lock<std::mutex> lock(queue_mutex_);
      queue_cv_.wait(lock, [this] { return !running_.load() || !queue_.empty(); });
      if (!running_.load() && queue_.empty()) break;
      task = std::move(queue_.front());
      queue_.pop();
    }
    run_task(task);
  }
}

void MediaEngine::run_task(const ImageGenTask& task) {
  if (!is_configured()) {
    sched_.update_job(task.job_id, JobStatus::Failed, "klein9b_backend_not_configured", "", 0);
    return;
  }

  dm_.refresh_memory();
  const LeaseResult lease = dm_.acquire_lease(task.gpu_index, "klein-9b-job-" + std::to_string(task.job_id),
                                              cfg_.klein_vram_lease_bytes);
  if (!lease.ok) {
    sched_.update_job(task.job_id, JobStatus::Failed, "vram_lease_denied:" + lease.error, "", 0);
    return;
  }

  const std::string out_name = "klein9b_job" + std::to_string(task.job_id) + ".png";
  const std::filesystem::path out_path = std::filesystem::absolute(std::filesystem::path(cfg_.output_dir) / out_name);
  const std::string log_path = out_path.string() + ".log";

  sched_.update_job(task.job_id, JobStatus::Running, "generating_on_gpu_" + std::to_string(task.gpu_index));

  std::vector<std::string> args = {
      "--diffusion-model", cfg_.klein_dit_path,
      "--vae", cfg_.klein_vae_path,
      "--llm", cfg_.klein_te_path,
      "--vae-format", "flux2",
      "--cfg-scale", std::to_string(task.cfg_scale),
      "--steps", std::to_string(task.steps),
      "--vae-tiling",
      "-W", std::to_string(task.width),
      "-H", std::to_string(task.height),
      "-s", std::to_string(task.seed),
      "-p", task.prompt,
      "-o", out_path.string()
  };

  const auto t0 = std::chrono::steady_clock::now();
  const int rc = run_process_with_gpu(cfg_.sd_cli_path, args, task.gpu_index, log_path);
  const auto t1 = std::chrono::steady_clock::now();
  const uint64_t elapsed_ms = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());

  dm_.release_lease(lease.lease_id);
  dm_.refresh_memory();

  if (rc == 0 && file_exists(out_path.string())) {
    sched_.update_job(task.job_id, JobStatus::Completed, "image_generated", out_name, elapsed_ms);
  } else {
    sched_.update_job(task.job_id, JobStatus::Failed,
                      "sd_cli_failed_exit_" + std::to_string(rc) + " (see " + out_name + ".log)",
                      "", elapsed_ms);
  }
}

} // namespace felsic
