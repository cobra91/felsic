// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/klein9b_runner.hpp"

#include "felsic/image/klein9b_config.hpp"
#include "felsic_kernels/klein9b_ops.hpp"

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <utility>
#include <vector>

namespace felsic::image {

namespace {

void timestep_embedding_256(float t_scaled, std::vector<float>& out) {
  out.resize(Klein9BConfig::kTimeInDim);
  constexpr uint32_t half = Klein9BConfig::kTimeInDim / 2u;
  constexpr float kMaxPeriod = 10000.0f;
  const float log_max = std::log(kMaxPeriod);
  for (uint32_t i = 0; i < half; ++i) {
    const float freq = std::exp(-log_max * static_cast<float>(i) / static_cast<float>(half));
    const float ang = t_scaled * freq;
    out[i] = std::cos(ang);
    out[i + half] = std::sin(ang);
  }
}

void silu_vec(std::vector<float>& v) noexcept {
  for (float& x : v) {
    x = x / (1.0f + std::exp(-x));
  }
}

// Exact Flux.2 Klein 9B 4D axis RoPE:
//   axes_dim = {32, 32, 32, 32}, theta = 2000.0f
//   Text tokens [0 .. txt_len-1]:        ids = [0, 0, 0, t]
//   Image tokens [txt_len .. S-1]:       ids = [0, row, col, 0]
// Produces cos_t, sin_t with shape [S, head_dim/2] for interleaved-pair rotation.
void build_flux2_rope_tabs(uint32_t txt_len,
                           uint32_t ph,
                           uint32_t pw,
                           std::vector<float>& cos_t,
                           std::vector<float>& sin_t) {
  constexpr uint32_t kAxes = 4u;
  constexpr uint32_t kAxisDim = 32u;
  constexpr uint32_t kAxisHalf = kAxisDim / 2u; // 16
  constexpr uint32_t kHalf = kAxes * kAxisHalf; // 64
  constexpr float kTheta = 2000.0f;

  float omega[kAxisHalf];
  for (uint32_t p = 0; p < kAxisHalf; ++p) {
    omega[p] = 1.0f / std::pow(kTheta, static_cast<float>(2u * p) / static_cast<float>(kAxisDim));
  }

  const uint32_t img_len = ph * pw;
  const uint32_t S = txt_len + img_len;
  cos_t.assign(static_cast<size_t>(S) * kHalf, 1.0f);
  sin_t.assign(static_cast<size_t>(S) * kHalf, 0.0f);

  // Text tokens: axes 0,1,2 are 0 (cos=1, sin=0); axis 3 = token index t.
  for (uint32_t t = 0; t < txt_len; ++t) {
    float* c_row = cos_t.data() + static_cast<size_t>(t) * kHalf + 3u * kAxisHalf;
    float* s_row = sin_t.data() + static_cast<size_t>(t) * kHalf + 3u * kAxisHalf;
    for (uint32_t p = 0; p < kAxisHalf; ++p) {
      const float ang = static_cast<float>(t) * omega[p];
      c_row[p] = std::cos(ang);
      s_row[p] = std::sin(ang);
    }
  }

  // Image tokens: axis 0 = 0, axis 1 = row, axis 2 = col, axis 3 = 0.
  for (uint32_t idx = 0; idx < img_len; ++idx) {
    const uint32_t row = idx / pw;
    const uint32_t col = idx % pw;
    float* c_base = cos_t.data() + static_cast<size_t>(txt_len + idx) * kHalf;
    float* s_base = sin_t.data() + static_cast<size_t>(txt_len + idx) * kHalf;
    for (uint32_t p = 0; p < kAxisHalf; ++p) {
      const float ang_r = static_cast<float>(row) * omega[p];
      const float ang_c = static_cast<float>(col) * omega[p];
      c_base[1u * kAxisHalf + p] = std::cos(ang_r);
      s_base[1u * kAxisHalf + p] = std::sin(ang_r);
      c_base[2u * kAxisHalf + p] = std::cos(ang_c);
      s_base[2u * kAxisHalf + p] = std::sin(ang_c);
    }
  }
}

float bf16_to_f32_scalar(uint16_t b) noexcept {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

} // namespace

Klein9BDitRunner::Klein9BDitRunner(std::string gguf_path, int gpu_index)
    : path_(std::move(gguf_path)), gpu_index_(gpu_index >= 0 ? gpu_index : 0) {}

Klein9BDitRunner::~Klein9BDitRunner() {
  release_cache();
}

void Klein9BDitRunner::release_cache() noexcept {
#ifdef FELSIC_KERNELS_CUDA
  if (weight_arena_ || !q40_dev_cache_.empty() || !bf16_u16_dev_cache_.empty()) {
    (void)cudaSetDevice(gpu_index_);
    if (weight_arena_) {
      cudaFree(weight_arena_);
      weight_arena_ = nullptr;
    } else {
      for (auto& [_, ptr] : q40_dev_cache_) {
        if (ptr) cudaFree(ptr);
      }
      for (auto& [_, ptr] : bf16_u16_dev_cache_) {
        if (ptr) cudaFree(ptr);
      }
    }
  }
#endif
  q40_dev_cache_.clear();
  bf16_u16_dev_cache_.clear();
  q40_host_cache_.clear();
  bf16_cache_.clear();
  bf16_u16_cache_.clear();
  cuda_resident_ = false;
}

bool Klein9BDitRunner::load(std::string& error) {
  release_cache();
  report_ = audit_klein9b_gguf(path_);
  if (!report_.ok) {
    error = report_.error;
    return false;
  }
  if (report_.complete_double_blocks != Klein9BConfig::kDoubleBlocks ||
      report_.complete_single_blocks != Klein9BConfig::kSingleBlocks) {
    error = "incomplete_klein9b_blocks";
    return false;
  }

  std::ifstream f(path_, std::ios::binary);
  if (!f.is_open()) {
    error = "cannot_open_klein9b_gguf";
    return false;
  }

#ifdef FELSIC_KERNELS_CUDA
  bool use_cuda = (cudaSetDevice(gpu_index_) == cudaSuccess);
#else
  bool use_cuda = false;
#endif
  cuda_resident_ = use_cuda;

  // Sort tensors by file offset for strictly sequential NVMe reads.
  using Entry = decltype(report_.tensors)::mapped_type;
  std::vector<std::pair<std::string, const Entry*>> ordered;
  ordered.reserve(report_.tensors.size());
  size_t max_bytes = 0;
  for (const auto& [name, e] : report_.tensors) {
    uint64_t ne = 1;
    for (uint64_t d : e.dims) ne *= d;
    uint64_t b = 0;
    if (e.ggml_type == 30u) b = ne * 2ULL;
    else if (e.ggml_type == 2u && (ne % kernels::kQk40) == 0) b = (ne / kernels::kQk40) * sizeof(kernels::BlockQ4_0);
    if (b > max_bytes) max_bytes = static_cast<size_t>(b);
    ordered.emplace_back(name, &e);
  }
  std::sort(ordered.begin(), ordered.end(),
            [](const auto& a, const auto& b) { return a.second->abs_offset < b.second->abs_offset; });

#ifdef FELSIC_KERNELS_CUDA
  // Fast path: 1 single cudaMalloc arena + 1 contiguous 64 MiB pinned async streaming read.
  // Eliminates 201 cudaMalloc calls and 201 seekg/read syscalls for full NVMe bandwidth.
  if (cuda_resident_ && !ordered.empty()) {
    const uint64_t first_off = ordered.front().second->abs_offset;
    uint64_t last_end = first_off;
    uint64_t packed_sum = 0;
    bool all_aligned = true;
    for (const auto& [name, ep] : ordered) {
      const Entry& e = *ep;
      uint64_t ne = 1;
      for (uint64_t d : e.dims) ne *= d;
      uint64_t b = 0;
      if (e.ggml_type == 30u) {
        if (ne > std::numeric_limits<uint64_t>::max() / 2ULL) { all_aligned = false; break; }
        b = ne * 2ULL;
      } else if (e.ggml_type == 2u) {
        if ((ne % kernels::kQk40) != 0) {
          release_cache();
          error = "bad_q40_ne:" + name;
          return false;
        }
        const uint64_t nb = ne / kernels::kQk40;
        if (nb > std::numeric_limits<uint64_t>::max() / sizeof(kernels::BlockQ4_0)) { all_aligned = false; break; }
        b = nb * sizeof(kernels::BlockQ4_0);
      } else {
        continue;
      }
      if (b > std::numeric_limits<uint64_t>::max() - packed_sum ||
          b > std::numeric_limits<uint64_t>::max() - e.abs_offset ||
          ((e.abs_offset - first_off) & 15ULL) != 0ULL) {
        all_aligned = false;
        break;
      }
      packed_sum += b;
      if (e.abs_offset + b > last_end) last_end = e.abs_offset + b;
    }
    const uint64_t span = (last_end > first_off) ? (last_end - first_off) : 0ULL;
    // Only use single contiguous span if file has <= 64 MiB gap overhead and all offsets are 16B aligned.
    if (all_aligned && span > 0 &&
        span <= std::numeric_limits<size_t>::max() &&
        (span <= packed_sum || (span - packed_sum) <= (64ULL << 20))) {
      constexpr size_t kChunk = 64ULL << 20; // 64 MiB
      const size_t chunk_sz = static_cast<size_t>(std::min<uint64_t>(span, kChunk));
      void* arena = nullptr;
      cudaStream_t st = nullptr;
      uint8_t* pbuf[2] = {nullptr, nullptr};
      cudaEvent_t pev[2] = {nullptr, nullptr};
      if (cudaMalloc(&arena, static_cast<size_t>(span)) == cudaSuccess &&
          cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
          cudaHostAlloc(&pbuf[0], chunk_sz, cudaHostAllocDefault) == cudaSuccess &&
          cudaHostAlloc(&pbuf[1], chunk_sz, cudaHostAllocDefault) == cudaSuccess &&
          cudaEventCreateWithFlags(&pev[0], cudaEventDisableTiming) == cudaSuccess &&
          cudaEventCreateWithFlags(&pev[1], cudaEventDisableTiming) == cudaSuccess) {
        f.clear();
        f.seekg(static_cast<std::streamoff>(first_off), std::ios::beg);
        uint64_t done = 0;
        int slot = 0;
        bool ok = true;
        while (done < span) {
          const size_t n = static_cast<size_t>(std::min<uint64_t>(span - done, chunk_sz));
          (void)cudaEventSynchronize(pev[slot]);
          f.read(reinterpret_cast<char*>(pbuf[slot]), static_cast<std::streamsize>(n));
          if (static_cast<size_t>(f.gcount()) != n) { ok = false; break; }
          if (cudaMemcpyAsync(static_cast<uint8_t*>(arena) + done, pbuf[slot], n,
                              cudaMemcpyHostToDevice, st) != cudaSuccess) {
            ok = false;
            break;
          }
          (void)cudaEventRecord(pev[slot], st);
          done += n;
          slot ^= 1;
        }
        (void)cudaStreamSynchronize(st);
        cudaEventDestroy(pev[0]); cudaEventDestroy(pev[1]);
        cudaFreeHost(pbuf[0]); cudaFreeHost(pbuf[1]);
        cudaStreamDestroy(st);
        if (ok) {
          weight_arena_ = arena;
          uint8_t* base = static_cast<uint8_t*>(arena);
          try {
            for (const auto& [name, ep] : ordered) {
              const Entry& e = *ep;
              void* ptr = base + (e.abs_offset - first_off);
              if (e.ggml_type == 30u) bf16_u16_dev_cache_.emplace(name, ptr);
              else if (e.ggml_type == 2u) q40_dev_cache_.emplace(name, ptr);
            }
          } catch (...) {
            release_cache();
            report_.ok = false;
            throw;
          }
          return true;
        }
        cudaFree(arena);
        (void)cudaGetLastError();
      } else {
        if (pev[0]) cudaEventDestroy(pev[0]);
        if (pev[1]) cudaEventDestroy(pev[1]);
        if (pbuf[0]) cudaFreeHost(pbuf[0]);
        if (pbuf[1]) cudaFreeHost(pbuf[1]);
        if (st) cudaStreamDestroy(st);
        if (arena) cudaFree(arena);
        (void)cudaGetLastError();
      }
    }
  }
#endif

#ifdef FELSIC_KERNELS_CUDA
  cudaStream_t up_stream = nullptr;
  uint8_t* pinned[2] = {nullptr, nullptr};
  cudaEvent_t ev[2] = {nullptr, nullptr};
  bool use_pinned = false;
  if (cuda_resident_ && max_bytes > 0) {
    if (cudaStreamCreateWithFlags(&up_stream, cudaStreamNonBlocking) == cudaSuccess &&
        cudaHostAlloc(&pinned[0], max_bytes, cudaHostAllocDefault) == cudaSuccess &&
        cudaHostAlloc(&pinned[1], max_bytes, cudaHostAllocDefault) == cudaSuccess &&
        cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) == cudaSuccess &&
        cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) == cudaSuccess) {
      use_pinned = true;
    } else {
      if (ev[0]) { cudaEventDestroy(ev[0]); ev[0] = nullptr; }
      if (ev[1]) { cudaEventDestroy(ev[1]); ev[1] = nullptr; }
      if (pinned[0]) { cudaFreeHost(pinned[0]); pinned[0] = nullptr; }
      if (pinned[1]) { cudaFreeHost(pinned[1]); pinned[1] = nullptr; }
      if (up_stream) { cudaStreamDestroy(up_stream); up_stream = nullptr; }
      (void)cudaGetLastError();
    }
  }
  struct PinnedGuard {
    uint8_t* (&buf)[2];
    cudaEvent_t (&events)[2];
    cudaStream_t& st;
    ~PinnedGuard() {
      if (st) { (void)cudaStreamSynchronize(st); (void)cudaStreamDestroy(st); st = nullptr; }
      if (events[0]) { cudaEventDestroy(events[0]); events[0] = nullptr; }
      if (events[1]) { cudaEventDestroy(events[1]); events[1] = nullptr; }
      if (buf[0]) { cudaFreeHost(buf[0]); buf[0] = nullptr; }
      if (buf[1]) { cudaFreeHost(buf[1]); buf[1] = nullptr; }
    }
  } pinned_guard{pinned, ev, up_stream};
  int pslot = 0;
  auto abort_load = [&](const std::string& msg) -> bool {
    if (up_stream) (void)cudaStreamSynchronize(up_stream);
    release_cache();
    error = msg;
    return false;
  };
#else
  auto abort_load = [&](const std::string& msg) -> bool {
    release_cache();
    error = msg;
    return false;
  };
#endif

  std::vector<uint8_t> raw;
  for (const auto& [name, ep] : ordered) {
    const Entry& e = *ep;
    uint64_t ne = 1;
    for (uint64_t d : e.dims) ne *= d;
    if (e.ggml_type == 30u) { // BF16
      const uint64_t bytes = ne * 2ULL;
#ifdef FELSIC_KERNELS_CUDA
      if (cuda_resident_) {
        uint8_t* dst = nullptr;
        if (use_pinned) {
          // Only wait for THIS slot's previous async upload; the other slot overlaps with disk read.
          (void)cudaEventSynchronize(ev[pslot]);
          dst = pinned[pslot];
        } else {
          raw.resize(static_cast<size_t>(bytes));
          dst = raw.data();
        }
        f.clear();
        f.seekg(static_cast<std::streamoff>(e.abs_offset), std::ios::beg);
        f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        if (static_cast<uint64_t>(f.gcount()) != bytes) {
          return abort_load("short_read_bf16:" + name);
        }
        void* d_b = nullptr;
        if (cudaMalloc(&d_b, static_cast<size_t>(bytes)) == cudaSuccess &&
            (use_pinned ? cudaMemcpyAsync(d_b, dst, static_cast<size_t>(bytes), cudaMemcpyHostToDevice, up_stream)
                        : cudaMemcpy(d_b, dst, static_cast<size_t>(bytes), cudaMemcpyHostToDevice)) == cudaSuccess) {
          try {
            bf16_u16_dev_cache_.emplace(name, d_b);
          } catch (...) {
            if (use_pinned) (void)cudaStreamSynchronize(up_stream);
            cudaFree(d_b);
            throw;
          }
          if (use_pinned) {
            (void)cudaEventRecord(ev[pslot], up_stream);
            pslot ^= 1;
          }
          continue;
        }
        if (use_pinned) (void)cudaStreamSynchronize(up_stream);
        if (d_b) cudaFree(d_b);
        (void)cudaGetLastError();
        return abort_load("cuda_bf16_upload_failed:" + name);
      }
#endif
      raw.resize(static_cast<size_t>(bytes));
      f.clear();
      f.seekg(static_cast<std::streamoff>(e.abs_offset), std::ios::beg);
      f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(bytes));
      if (static_cast<uint64_t>(f.gcount()) != bytes) {
        return abort_load("short_read_bf16:" + name);
      }
      if (e.dims.size() == 1) {
        std::vector<uint16_t> u16(static_cast<size_t>(ne));
        std::memcpy(u16.data(), raw.data(), static_cast<size_t>(bytes));
        bf16_u16_cache_[name] = std::move(u16);
      } else {
        std::vector<float> f32(static_cast<size_t>(ne));
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (uint64_t i = 0; i < ne; ++i) f32[static_cast<size_t>(i)] = bf16_to_f32_scalar(src[i]);
        bf16_cache_[name] = std::move(f32);
      }
    } else if (e.ggml_type == 2u) { // Q4_0
      if ((ne % kernels::kQk40) != 0) {
        return abort_load("bad_q40_ne:" + name);
      }
      const uint64_t bytes = (ne / kernels::kQk40) * sizeof(kernels::BlockQ4_0);
#ifdef FELSIC_KERNELS_CUDA
      if (cuda_resident_) {
        uint8_t* dst = nullptr;
        if (use_pinned) {
          // Only wait for THIS slot's previous async upload; the other slot overlaps with disk read.
          (void)cudaEventSynchronize(ev[pslot]);
          dst = pinned[pslot];
        } else {
          raw.resize(static_cast<size_t>(bytes));
          dst = raw.data();
        }
        f.clear();
        f.seekg(static_cast<std::streamoff>(e.abs_offset), std::ios::beg);
        f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        if (static_cast<uint64_t>(f.gcount()) != bytes) {
          return abort_load("short_read_q40:" + name);
        }
        void* d_w = nullptr;
        if (cudaMalloc(&d_w, static_cast<size_t>(bytes)) == cudaSuccess &&
            (use_pinned ? cudaMemcpyAsync(d_w, dst, static_cast<size_t>(bytes), cudaMemcpyHostToDevice, up_stream)
                        : cudaMemcpy(d_w, dst, static_cast<size_t>(bytes), cudaMemcpyHostToDevice)) == cudaSuccess) {
          try {
            q40_dev_cache_.emplace(name, d_w);
          } catch (...) {
            if (use_pinned) (void)cudaStreamSynchronize(up_stream);
            cudaFree(d_w);
            throw;
          }
          if (use_pinned) {
            (void)cudaEventRecord(ev[pslot], up_stream);
            pslot ^= 1;
          }
          continue;
        }
        if (use_pinned) (void)cudaStreamSynchronize(up_stream);
        if (d_w) cudaFree(d_w);
        (void)cudaGetLastError();
        return abort_load("cuda_q40_upload_failed:" + name);
      }
#endif
      raw.resize(static_cast<size_t>(bytes));
      f.clear();
      f.seekg(static_cast<std::streamoff>(e.abs_offset), std::ios::beg);
      f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(bytes));
      if (static_cast<uint64_t>(f.gcount()) != bytes) {
        return abort_load("short_read_q40:" + name);
      }
      q40_host_cache_[name] = raw;
    }
  }
  return true;
}

bool Klein9BDitRunner::read_bf16_f32(const std::string& name, std::vector<float>& out, std::string& error) const {
  const auto it = bf16_cache_.find(name);
  if (it != bf16_cache_.end()) {
    out = it->second;
    return true;
  }
  const auto te = report_.tensors.find(name);
  if (te == report_.tensors.end()) { error = "missing_tensor:" + name; return false; }
  if (!read_gguf_bf16_as_f32(path_, te->second, out)) { error = "read_bf16_failed:" + name; return false; }
  return true;
}

bool Klein9BDitRunner::run_bf16_linear(const std::string& name,
                                       const float* x,
                                       float* y,
                                       uint32_t tokens,
                                       uint32_t out_dim,
                                       uint32_t in_dim,
                                       std::string& error) const {
  const auto it = bf16_cache_.find(name);
  if (it == bf16_cache_.end()) {
    error = "missing_bf16_cache:" + name;
    return false;
  }
  const std::vector<float>& w = it->second;
  if (w.size() != static_cast<size_t>(out_dim) * in_dim) { error = "bad_bf16_shape:" + name; return false; }
  for (uint32_t t = 0; t < tokens; ++t) {
    const float* xt = x + static_cast<size_t>(t) * in_dim;
    float* yt = y + static_cast<size_t>(t) * out_dim;
    for (uint32_t o = 0; o < out_dim; ++o) {
      const float* wo = w.data() + static_cast<size_t>(o) * in_dim;
      float acc = 0.0f;
      for (uint32_t i = 0; i < in_dim; ++i) acc += xt[i] * wo[i];
      yt[o] = acc;
    }
  }
  return true;
}

bool Klein9BDitRunner::run_q40_linear(const std::string& name,
                                      const float* x,
                                      float* y,
                                      uint32_t tokens,
                                      uint32_t out_dim,
                                      uint32_t in_dim,
                                      std::string& error) const {
#ifdef FELSIC_KERNELS_CUDA
  const auto dit = q40_dev_cache_.find(name);
  if (dit != q40_dev_cache_.end() && dit->second != nullptr) {
    if (cudaSetDevice(gpu_index_) == cudaSuccess) {
      float *d_x = nullptr, *d_y = nullptr;
      const size_t x_bytes = static_cast<size_t>(tokens) * in_dim * sizeof(float);
      const size_t y_bytes = static_cast<size_t>(tokens) * out_dim * sizeof(float);
      if (cudaMalloc(&d_x, x_bytes) == cudaSuccess &&
          cudaMalloc(&d_y, y_bytes) == cudaSuccess &&
          cudaMemcpy(d_x, x, x_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
          kernels::launch_q4_0_gemm_f32(reinterpret_cast<const kernels::BlockQ4_0*>(dit->second), d_x, d_y, tokens, out_dim, in_dim) == 0 &&
          cudaDeviceSynchronize() == cudaSuccess &&
          cudaMemcpy(y, d_y, y_bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
        cudaFree(d_x); cudaFree(d_y);
        return true;
      }
      if (d_x) cudaFree(d_x);
      if (d_y) cudaFree(d_y);
    }
  }
#endif
  const auto hit = q40_host_cache_.find(name);
  if (hit == q40_host_cache_.end()) {
    error = "missing_q40_cache:" + name;
    return false;
  }
  kernels::q4_0_gemm_ref_f32(reinterpret_cast<const kernels::BlockQ4_0*>(hit->second.data()), x, y, tokens, out_dim, in_dim);
  return true;
}

bool Klein9BDitRunner::predict_velocity_f32(const float* img_patches,
                                            uint32_t img_len,
                                            const float* txt_cond,
                                            uint32_t txt_len,
                                            float timestep,
                                            std::vector<float>& out_v_pred,
                                            std::string& error,
                                            uint32_t max_double,
                                            uint32_t max_single,
                                            uint32_t img_ph,
                                            uint32_t img_pw) const {
  if (!report_.ok) { error = "dit_not_loaded"; return false; }
  if (!img_patches || !txt_cond || img_len == 0 || txt_len == 0) { error = "invalid_dit_args"; return false; }

  uint32_t ph = img_ph;
  uint32_t pw = img_pw;
  if (ph == 0 || pw == 0) {
    const uint32_t side = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(img_len))));
    if (side * side != img_len) { error = "non_square_img_len_without_ph_pw"; return false; }
    ph = side;
    pw = side;
  }
  if (ph * pw != img_len) { error = "ph_pw_mismatch_img_len"; return false; }

  constexpr uint32_t H = Klein9BConfig::kHiddenSize;       // 4096
  constexpr uint32_t NH = Klein9BConfig::kNumHeads;        // 32
  constexpr uint32_t HD = Klein9BConfig::kHeadDim;         // 128
  constexpr uint32_t MLP = Klein9BConfig::kMlpHidden;      // 12288
  const uint32_t S = img_len + txt_len;
  const uint32_t n_double = (max_double > 0 && max_double < Klein9BConfig::kDoubleBlocks) ? max_double : Klein9BConfig::kDoubleBlocks;
  const uint32_t n_single = (max_single > 0 && max_single < Klein9BConfig::kSingleBlocks) ? max_single : Klein9BConfig::kSingleBlocks;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

  // 1. Timestep embedding -> vec [4096]
  std::vector<float> t_emb;
  timestep_embedding_256(timestep * 1000.0f, t_emb);

  std::vector<float> rope_cos, rope_sin;
  build_flux2_rope_tabs(txt_len, ph, pw, rope_cos, rope_sin);

#ifdef FELSIC_KERNELS_CUDA
  // 100% GPU-resident forward pass: 1 H2D upload at start, 0 round-trips inside 32 blocks, 1 D2H download at end.
  if (cuda_resident_ && cudaSetDevice(gpu_index_) == cudaSuccess) {
    auto dev_q40 = [&](const std::string& k) -> const kernels::BlockQ4_0* {
      const auto it = q40_dev_cache_.find(k);
      return (it != q40_dev_cache_.end()) ? reinterpret_cast<const kernels::BlockQ4_0*>(it->second) : nullptr;
    };
    auto dev_bf16 = [&](const std::string& k) -> const uint16_t* {
      const auto it = bf16_u16_dev_cache_.find(k);
      return (it != bf16_u16_dev_cache_.end()) ? reinterpret_cast<const uint16_t*>(it->second) : nullptr;
    };
    struct DevF32 {
      float* p = nullptr;
      DevF32() = default;
      DevF32(const DevF32&) = delete;
      DevF32& operator=(const DevF32&) = delete;
      ~DevF32() { if (p) cudaFree(p); }
      bool alloc(size_t n) {
        if (p) { cudaFree(p); p = nullptr; }
        return cudaMalloc(&p, n * sizeof(float)) == cudaSuccess;
      }
      bool upload(const float* src, size_t n) {
        return alloc(n) && cudaMemcpy(p, src, n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
      }
    };

    const uint16_t* w_t_in = dev_bf16("time_in.in_layer.weight");
    const uint16_t* w_t_out = dev_bf16("time_in.out_layer.weight");
    const uint16_t* w_m_img = dev_bf16("double_stream_modulation_img.lin.weight");
    const uint16_t* w_m_txt = dev_bf16("double_stream_modulation_txt.lin.weight");
    const uint16_t* w_m_sng = dev_bf16("single_stream_modulation.lin.weight");
    const uint16_t* w_img_in = dev_bf16("img_in.weight");
    const uint16_t* w_txt_in = dev_bf16("txt_in.weight");
    const uint16_t* w_f_mod = dev_bf16("final_layer.adaLN_modulation.1.weight");
    const uint16_t* w_f_lin = dev_bf16("final_layer.linear.weight");

    if (w_t_in && w_t_out && w_m_img && w_m_txt && w_m_sng && w_img_in && w_txt_in && w_f_mod && w_f_lin) {
      DevF32 d_temb, d_tmid, d_vec, d_mod_img, d_mod_txt, d_mod_sng, d_fmod;
      DevF32 d_img_in, d_txt_in, d_img, d_txt, d_img_n, d_txt_n, d_x, d_xn;
      DevF32 d_img_qkv, d_txt_qkv, d_jq, d_jk, d_jv, d_jqr, d_jkr, d_ja;
      DevF32 d_img_proj, d_txt_proj, d_gu, d_sw, d_lin1, d_concat, d_sout, d_vout;
      DevF32 d_cos, d_sin;

      const size_t max_gu = static_cast<size_t>(std::max(img_len, txt_len)) * 2u * MLP;
      const size_t max_sw = static_cast<size_t>(std::max(img_len, txt_len)) * MLP;
      constexpr uint32_t kLin1Dim = 3u * H + 2u * MLP;
      constexpr uint32_t kConcatDim = H + MLP;
      const bool ok_alloc =
          d_temb.upload(t_emb.data(), t_emb.size()) &&
          d_tmid.alloc(H) && d_vec.alloc(H) &&
          d_mod_img.alloc(6u * H) && d_mod_txt.alloc(6u * H) && d_mod_sng.alloc(3u * H) && d_fmod.alloc(2u * H) &&
          d_img_in.upload(img_patches, static_cast<size_t>(img_len) * Klein9BConfig::kImgInDim) &&
          d_txt_in.upload(txt_cond, static_cast<size_t>(txt_len) * Klein9BConfig::kTxtInDim) &&
          d_img.alloc(static_cast<size_t>(img_len) * H) && d_txt.alloc(static_cast<size_t>(txt_len) * H) &&
          d_img_n.alloc(static_cast<size_t>(img_len) * H) && d_txt_n.alloc(static_cast<size_t>(txt_len) * H) &&
          d_x.alloc(static_cast<size_t>(S) * H) && d_xn.alloc(static_cast<size_t>(S) * H) &&
          d_img_qkv.alloc(static_cast<size_t>(img_len) * 3u * H) && d_txt_qkv.alloc(static_cast<size_t>(txt_len) * 3u * H) &&
          d_jq.alloc(static_cast<size_t>(S) * H) && d_jk.alloc(static_cast<size_t>(S) * H) && d_jv.alloc(static_cast<size_t>(S) * H) &&
          d_jqr.alloc(static_cast<size_t>(S) * H) && d_jkr.alloc(static_cast<size_t>(S) * H) && d_ja.alloc(static_cast<size_t>(S) * H) &&
          d_img_proj.alloc(static_cast<size_t>(img_len) * H) && d_txt_proj.alloc(static_cast<size_t>(txt_len) * H) &&
          d_gu.alloc(max_gu) && d_sw.alloc(max_sw) &&
          d_lin1.alloc(static_cast<size_t>(S) * kLin1Dim) && d_concat.alloc(static_cast<size_t>(S) * kConcatDim) &&
          d_sout.alloc(static_cast<size_t>(S) * H) &&
          d_vout.alloc(static_cast<size_t>(img_len) * Klein9BConfig::kImgInDim) &&
          d_cos.upload(rope_cos.data(), rope_cos.size()) && d_sin.upload(rope_sin.data(), rope_sin.size());

      if (ok_alloc) {
        int rc = 0;
        rc |= kernels::launch_bf16_gemm_f32(w_t_in, d_temb.p, d_tmid.p, 1, H, Klein9BConfig::kTimeInDim);
        rc |= kernels::launch_silu_inplace_f32(d_tmid.p, H);
        rc |= kernels::launch_bf16_gemm_f32(w_t_out, d_tmid.p, d_vec.p, 1, H, H);
        rc |= kernels::launch_silu_inplace_f32(d_vec.p, H);
        rc |= kernels::launch_bf16_gemm_f32(w_m_img, d_vec.p, d_mod_img.p, 1, 6u * H, H);
        rc |= kernels::launch_bf16_gemm_f32(w_m_txt, d_vec.p, d_mod_txt.p, 1, 6u * H, H);
        rc |= kernels::launch_bf16_gemm_f32(w_m_sng, d_vec.p, d_mod_sng.p, 1, 3u * H, H);
        rc |= kernels::launch_bf16_gemm_f32(w_img_in, d_img_in.p, d_img.p, img_len, H, Klein9BConfig::kImgInDim);
        rc |= kernels::launch_bf16_gemm_f32(w_txt_in, d_txt_in.p, d_txt.p, txt_len, H, Klein9BConfig::kTxtInDim);

        for (uint32_t bi = 0; bi < n_double && rc == 0; ++bi) {
          const std::string p = "double_blocks." + std::to_string(bi) + ".";
          const auto* iqkv = dev_q40(p + "img_attn.qkv.weight");
          const auto* tqkv = dev_q40(p + "txt_attn.qkv.weight");
          const auto* tqn = dev_bf16(p + "txt_attn.norm.query_norm.scale");
          const auto* tkn = dev_bf16(p + "txt_attn.norm.key_norm.scale");
          const auto* iqn = dev_bf16(p + "img_attn.norm.query_norm.scale");
          const auto* ikn = dev_bf16(p + "img_attn.norm.key_norm.scale");
          const auto* tproj = dev_q40(p + "txt_attn.proj.weight");
          const auto* iproj = dev_q40(p + "img_attn.proj.weight");
          const auto* tmlp0 = dev_q40(p + "txt_mlp.0.weight");
          const auto* imlp0 = dev_q40(p + "img_mlp.0.weight");
          const auto* tmlp2 = dev_q40(p + "txt_mlp.2.weight");
          const auto* imlp2 = dev_q40(p + "img_mlp.2.weight");
          if (!iqkv || !tqkv || !tqn || !tkn || !iqn || !ikn || !tproj || !iproj || !tmlp0 || !imlp0 || !tmlp2 || !imlp2) {
            rc = -1;
            break;
          }
          rc |= kernels::launch_adaln_modulate_f32(d_img.p, d_mod_img.p, d_mod_img.p + H, d_img_n.p, img_len, H);
          rc |= kernels::launch_adaln_modulate_f32(d_txt.p, d_mod_txt.p, d_mod_txt.p + H, d_txt_n.p, txt_len, H);
          rc |= kernels::launch_q4_0_gemm_f32(iqkv, d_img_n.p, d_img_qkv.p, img_len, 3u * H, H);
          rc |= kernels::launch_q4_0_gemm_f32(tqkv, d_txt_n.p, d_txt_qkv.p, txt_len, 3u * H, H);
          rc |= kernels::launch_qkv_unpack_f32(d_txt_qkv.p, d_jq.p, d_jk.p, d_jv.p, txt_len, H, 3u * H);
          rc |= kernels::launch_qkv_unpack_f32(d_img_qkv.p,
                                               d_jq.p + static_cast<size_t>(txt_len) * H,
                                               d_jk.p + static_cast<size_t>(txt_len) * H,
                                               d_jv.p + static_cast<size_t>(txt_len) * H,
                                               img_len, H, 3u * H);
          rc |= kernels::launch_qk_rmsnorm_bf16scale_f32(d_jq.p, tqn, d_jq.p, txt_len * NH, HD);
          rc |= kernels::launch_qk_rmsnorm_bf16scale_f32(d_jk.p, tkn, d_jk.p, txt_len * NH, HD);
          rc |= kernels::launch_qk_rmsnorm_bf16scale_f32(d_jq.p + static_cast<size_t>(txt_len) * H, iqn, d_jq.p + static_cast<size_t>(txt_len) * H, img_len * NH, HD);
          rc |= kernels::launch_qk_rmsnorm_bf16scale_f32(d_jk.p + static_cast<size_t>(txt_len) * H, ikn, d_jk.p + static_cast<size_t>(txt_len) * H, img_len * NH, HD);
          rc |= kernels::launch_rope_apply_f32(d_jq.p, d_cos.p, d_sin.p, d_jqr.p, S, NH, HD);
          rc |= kernels::launch_rope_apply_f32(d_jk.p, d_cos.p, d_sin.p, d_jkr.p, S, NH, HD);
          rc |= kernels::launch_sdpa_noncausal_f32(d_jqr.p, d_jkr.p, d_jv.p, d_ja.p, S, NH, HD, attn_scale);
          rc |= kernels::launch_q4_0_gemm_f32(tproj, d_ja.p, d_txt_proj.p, txt_len, H, H);
          rc |= kernels::launch_q4_0_gemm_f32(iproj, d_ja.p + static_cast<size_t>(txt_len) * H, d_img_proj.p, img_len, H, H);
          rc |= kernels::launch_gated_residual_add_f32(d_txt.p, d_txt_proj.p, d_mod_txt.p + 2u * H, txt_len, H);
          rc |= kernels::launch_gated_residual_add_f32(d_img.p, d_img_proj.p, d_mod_img.p + 2u * H, img_len, H);

          rc |= kernels::launch_adaln_modulate_f32(d_txt.p, d_mod_txt.p + 3u * H, d_mod_txt.p + 4u * H, d_txt_n.p, txt_len, H);
          rc |= kernels::launch_q4_0_gemm_f32(tmlp0, d_txt_n.p, d_gu.p, txt_len, 2u * MLP, H);
          rc |= kernels::launch_strided_swiglu_f32(d_gu.p, d_sw.p, txt_len, MLP, 2u * MLP, 0, MLP, 0);
          rc |= kernels::launch_q4_0_gemm_f32(tmlp2, d_sw.p, d_txt_proj.p, txt_len, H, MLP);
          rc |= kernels::launch_gated_residual_add_f32(d_txt.p, d_txt_proj.p, d_mod_txt.p + 5u * H, txt_len, H);

          rc |= kernels::launch_adaln_modulate_f32(d_img.p, d_mod_img.p + 3u * H, d_mod_img.p + 4u * H, d_img_n.p, img_len, H);
          rc |= kernels::launch_q4_0_gemm_f32(imlp0, d_img_n.p, d_gu.p, img_len, 2u * MLP, H);
          rc |= kernels::launch_strided_swiglu_f32(d_gu.p, d_sw.p, img_len, MLP, 2u * MLP, 0, MLP, 0);
          rc |= kernels::launch_q4_0_gemm_f32(imlp2, d_sw.p, d_img_proj.p, img_len, H, MLP);
          rc |= kernels::launch_gated_residual_add_f32(d_img.p, d_img_proj.p, d_mod_img.p + 5u * H, img_len, H);
        }

        if (rc == 0) {
          if (cudaMemcpyAsync(d_x.p, d_txt.p, static_cast<size_t>(txt_len) * H * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess ||
              cudaMemcpyAsync(d_x.p + static_cast<size_t>(txt_len) * H, d_img.p, static_cast<size_t>(img_len) * H * sizeof(float), cudaMemcpyDeviceToDevice) != cudaSuccess) {
            rc = -1;
          }
        }

        for (uint32_t bi = 0; bi < n_single && rc == 0; ++bi) {
          const std::string p = "single_blocks." + std::to_string(bi) + ".";
          const auto* l1 = dev_q40(p + "linear1.weight");
          const auto* l2 = dev_q40(p + "linear2.weight");
          const auto* qn = dev_bf16(p + "norm.query_norm.scale");
          const auto* kn = dev_bf16(p + "norm.key_norm.scale");
          if (!l1 || !l2 || !qn || !kn) {
            rc = -1;
            break;
          }
          rc |= kernels::launch_adaln_modulate_f32(d_x.p, d_mod_sng.p, d_mod_sng.p + H, d_xn.p, S, H);
          rc |= kernels::launch_q4_0_gemm_f32(l1, d_xn.p, d_lin1.p, S, kLin1Dim, H);
          rc |= kernels::launch_qkv_unpack_f32(d_lin1.p, d_jq.p, d_jk.p, d_jv.p, S, H, kLin1Dim);
          rc |= kernels::launch_qk_rmsnorm_bf16scale_f32(d_jq.p, qn, d_jq.p, S * NH, HD);
          rc |= kernels::launch_qk_rmsnorm_bf16scale_f32(d_jk.p, kn, d_jk.p, S * NH, HD);
          rc |= kernels::launch_rope_apply_f32(d_jq.p, d_cos.p, d_sin.p, d_jqr.p, S, NH, HD);
          rc |= kernels::launch_rope_apply_f32(d_jk.p, d_cos.p, d_sin.p, d_jkr.p, S, NH, HD);
          rc |= kernels::launch_sdpa_noncausal_f32(d_jqr.p, d_jkr.p, d_jv.p, d_ja.p, S, NH, HD, attn_scale);
          rc |= kernels::launch_strided_copy_2d_f32(d_ja.p, d_concat.p, S, H, H, 0, kConcatDim, 0);
          rc |= kernels::launch_strided_swiglu_f32(d_lin1.p, d_concat.p, S, MLP, kLin1Dim, 3u * H, kConcatDim, H);
          rc |= kernels::launch_q4_0_gemm_f32(l2, d_concat.p, d_sout.p, S, H, kConcatDim);
          rc |= kernels::launch_gated_residual_add_f32(d_x.p, d_sout.p, d_mod_sng.p + 2u * H, S, H);
        }

        if (rc == 0) {
          rc |= kernels::launch_bf16_gemm_f32(w_f_mod, d_vec.p, d_fmod.p, 1, 2u * H, H);
          rc |= kernels::launch_adaln_modulate_f32(d_x.p + static_cast<size_t>(txt_len) * H, d_fmod.p, d_fmod.p + H, d_img_n.p, img_len, H);
          rc |= kernels::launch_bf16_gemm_f32(w_f_lin, d_img_n.p, d_vout.p, img_len, Klein9BConfig::kImgInDim, H);
        }

        if (rc == 0) {
          out_v_pred.resize(static_cast<size_t>(img_len) * Klein9BConfig::kImgInDim);
          if (cudaMemcpy(out_v_pred.data(), d_vout.p, out_v_pred.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
            return true;
          }
        }
        error = "klein9b_gpu_resident_step_failed";
        return false;
      } else {
        (void)cudaGetLastError();
      }
    }
  }
#endif

  std::vector<float> t_mid(H), vec(H);
  if (!run_bf16_linear("time_in.in_layer.weight", t_emb.data(), t_mid.data(), 1, H, Klein9BConfig::kTimeInDim, error)) return false;
  silu_vec(t_mid);
  if (!run_bf16_linear("time_in.out_layer.weight", t_mid.data(), vec.data(), 1, H, H, error)) return false;
  silu_vec(vec);

  // 2. Shared global modulations
  std::vector<float> mod_img(6u * H), mod_txt(6u * H), mod_single(3u * H);
  if (!run_bf16_linear("double_stream_modulation_img.lin.weight", vec.data(), mod_img.data(), 1, 6u * H, H, error) ||
      !run_bf16_linear("double_stream_modulation_txt.lin.weight", vec.data(), mod_txt.data(), 1, 6u * H, H, error) ||
      !run_bf16_linear("single_stream_modulation.lin.weight", vec.data(), mod_single.data(), 1, 3u * H, H, error)) {
    return false;
  }

  // 3. Project inputs into hidden dim [H=4096]
  std::vector<float> img(static_cast<size_t>(img_len) * H), txt(static_cast<size_t>(txt_len) * H);
  if (!run_bf16_linear("img_in.weight", img_patches, img.data(), img_len, H, Klein9BConfig::kImgInDim, error) ||
      !run_bf16_linear("txt_in.weight", txt_cond, txt.data(), txt_len, H, Klein9BConfig::kTxtInDim, error)) {
    return false;
  }

  // Persistent GPU scratch buffers for attention/RoPE/SwiGLU/GEMM when CUDA resident.
#ifdef FELSIC_KERNELS_CUDA
  float *d_x = nullptr, *d_y = nullptr, *d_jq = nullptr, *d_jk = nullptr, *d_jv = nullptr;
  float *d_jqr = nullptr, *d_jkr = nullptr, *d_ja = nullptr, *d_cos = nullptr, *d_sin = nullptr;
  uint16_t* d_norm = nullptr;
  const bool use_gpu_ops = cuda_resident_ && (cudaSetDevice(gpu_index_) == cudaSuccess) &&
      cudaMalloc(&d_x, static_cast<size_t>(S) * 16384u * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&d_y, static_cast<size_t>(S) * 36864u * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&d_jq, static_cast<size_t>(S) * H * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&d_jk, static_cast<size_t>(S) * H * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&d_jv, static_cast<size_t>(S) * H * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&d_jqr, static_cast<size_t>(S) * H * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&d_jkr, static_cast<size_t>(S) * H * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&d_ja, static_cast<size_t>(S) * H * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&d_cos, rope_cos.size() * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&d_sin, rope_sin.size() * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&d_norm, HD * sizeof(uint16_t)) == cudaSuccess &&
      cudaMemcpy(d_cos, rope_cos.data(), rope_cos.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
      cudaMemcpy(d_sin, rope_sin.data(), rope_sin.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
  auto free_scratch = [&]() {
    if (d_x) cudaFree(d_x);
    if (d_y) cudaFree(d_y);
    if (d_jq) cudaFree(d_jq);
    if (d_jk) cudaFree(d_jk);
    if (d_jv) cudaFree(d_jv);
    if (d_jqr) cudaFree(d_jqr);
    if (d_jkr) cudaFree(d_jkr);
    if (d_ja) cudaFree(d_ja);
    if (d_cos) cudaFree(d_cos);
    if (d_sin) cudaFree(d_sin);
    if (d_norm) cudaFree(d_norm);
  };
  auto run_q40_fast = [&](const std::string& name, const float* x, float* y, uint32_t tok, uint32_t out_d, uint32_t in_d) -> bool {
    if (use_gpu_ops) {
      const auto dit = q40_dev_cache_.find(name);
      if (dit != q40_dev_cache_.end() && dit->second != nullptr) {
        const size_t xb = static_cast<size_t>(tok) * in_d * sizeof(float);
        const size_t yb = static_cast<size_t>(tok) * out_d * sizeof(float);
        if (cudaMemcpy(d_x, x, xb, cudaMemcpyHostToDevice) == cudaSuccess &&
            kernels::launch_q4_0_gemm_f32(reinterpret_cast<const kernels::BlockQ4_0*>(dit->second), d_x, d_y, tok, out_d, in_d) == 0 &&
            cudaMemcpy(y, d_y, yb, cudaMemcpyDeviceToHost) == cudaSuccess) {
          return true;
        }
      }
    }
    return run_q40_linear(name, x, y, tok, out_d, in_d, error);
  };
#else
  const bool use_gpu_ops = false;
  auto free_scratch = []() {};
  auto run_q40_fast = [&](const std::string& name, const float* x, float* y, uint32_t tok, uint32_t out_d, uint32_t in_d) -> bool {
    return run_q40_linear(name, x, y, tok, out_d, in_d, error);
  };
#endif

  auto get_bf16_u16 = [&](const std::string& key, const uint16_t*& out_ptr) -> bool {
    const auto it = bf16_u16_cache_.find(key);
    if (it == bf16_u16_cache_.end() || it->second.size() != HD) {
      error = "missing_bf16_u16:" + key;
      return false;
    }
    out_ptr = it->second.data();
    return true;
  };

  auto run_attn = [&](const std::vector<float>& jq,
                      const std::vector<float>& jk,
                      const std::vector<float>& jv,
                      const uint16_t* tqn, const uint16_t* tkn,
                      const uint16_t* iqn, const uint16_t* ikn,
                      std::vector<float>& ja) -> bool {
#ifdef FELSIC_KERNELS_CUDA
    if (use_gpu_ops) {
      const size_t sb = static_cast<size_t>(S) * H * sizeof(float);
      bool ok = cudaMemcpy(d_jq, jq.data(), sb, cudaMemcpyHostToDevice) == cudaSuccess &&
                cudaMemcpy(d_jk, jk.data(), sb, cudaMemcpyHostToDevice) == cudaSuccess &&
                cudaMemcpy(d_jv, jv.data(), sb, cudaMemcpyHostToDevice) == cudaSuccess;
      if (ok && iqn && ikn) {
        ok = cudaMemcpy(d_norm, tqn, HD * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
             kernels::launch_qk_rmsnorm_bf16scale_f32(d_jq, d_norm, d_jq, txt_len * NH, HD) == 0 &&
             cudaMemcpy(d_norm, tkn, HD * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
             kernels::launch_qk_rmsnorm_bf16scale_f32(d_jk, d_norm, d_jk, txt_len * NH, HD) == 0 &&
             cudaMemcpy(d_norm, iqn, HD * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
             kernels::launch_qk_rmsnorm_bf16scale_f32(d_jq + static_cast<size_t>(txt_len) * H, d_norm, d_jq + static_cast<size_t>(txt_len) * H, img_len * NH, HD) == 0 &&
             cudaMemcpy(d_norm, ikn, HD * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
             kernels::launch_qk_rmsnorm_bf16scale_f32(d_jk + static_cast<size_t>(txt_len) * H, d_norm, d_jk + static_cast<size_t>(txt_len) * H, img_len * NH, HD) == 0;
      } else if (ok) {
        ok = cudaMemcpy(d_norm, tqn, HD * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
             kernels::launch_qk_rmsnorm_bf16scale_f32(d_jq, d_norm, d_jq, S * NH, HD) == 0 &&
             cudaMemcpy(d_norm, tkn, HD * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
             kernels::launch_qk_rmsnorm_bf16scale_f32(d_jk, d_norm, d_jk, S * NH, HD) == 0;
      }
      if (ok &&
          kernels::launch_rope_apply_f32(d_jq, d_cos, d_sin, d_jqr, S, NH, HD) == 0 &&
          kernels::launch_rope_apply_f32(d_jk, d_cos, d_sin, d_jkr, S, NH, HD) == 0 &&
          kernels::launch_sdpa_noncausal_f32(d_jqr, d_jkr, d_jv, d_ja, S, NH, HD, attn_scale) == 0 &&
          cudaMemcpy(ja.data(), d_ja, sb, cudaMemcpyDeviceToHost) == cudaSuccess) {
        return true;
      }
    }
#endif
    std::vector<float> qn = jq, kn = jk, qr(jq.size()), kr(jk.size());
    if (iqn && ikn) {
      kernels::qk_rmsnorm_bf16scale_ref_f32(qn.data(), tqn, qn.data(), txt_len * NH, HD);
      kernels::qk_rmsnorm_bf16scale_ref_f32(kn.data(), tkn, kn.data(), txt_len * NH, HD);
      kernels::qk_rmsnorm_bf16scale_ref_f32(qn.data() + static_cast<size_t>(txt_len) * H, iqn, qn.data() + static_cast<size_t>(txt_len) * H, img_len * NH, HD);
      kernels::qk_rmsnorm_bf16scale_ref_f32(kn.data() + static_cast<size_t>(txt_len) * H, ikn, kn.data() + static_cast<size_t>(txt_len) * H, img_len * NH, HD);
    } else {
      kernels::qk_rmsnorm_bf16scale_ref_f32(qn.data(), tqn, qn.data(), S * NH, HD);
      kernels::qk_rmsnorm_bf16scale_ref_f32(kn.data(), tkn, kn.data(), S * NH, HD);
    }
    kernels::rope_apply_ref_f32(qn.data(), rope_cos.data(), rope_sin.data(), qr.data(), S, NH, HD);
    kernels::rope_apply_ref_f32(kn.data(), rope_cos.data(), rope_sin.data(), kr.data(), S, NH, HD);
    kernels::sdpa_noncausal_ref_f32(qr.data(), kr.data(), jv.data(), ja.data(), S, NH, HD, attn_scale);
    return true;
  };

  // 4. Double blocks (dual-stream image + text joint attention)
  std::vector<float> img_n(img.size()), txt_n(txt.size());
  std::vector<float> img_qkv(static_cast<size_t>(img_len) * 3u * H), txt_qkv(static_cast<size_t>(txt_len) * 3u * H);
  std::vector<float> jq(static_cast<size_t>(S) * H), jk(static_cast<size_t>(S) * H), jv(static_cast<size_t>(S) * H);
  std::vector<float> ja(static_cast<size_t>(S) * H);
  std::vector<float> img_proj(img.size()), txt_proj(txt.size());
  std::vector<float> img_gu(static_cast<size_t>(img_len) * 2u * MLP), txt_gu(static_cast<size_t>(txt_len) * 2u * MLP);
  std::vector<float> img_sw(static_cast<size_t>(img_len) * MLP), txt_sw(static_cast<size_t>(txt_len) * MLP);

  for (uint32_t bi = 0; bi < n_double; ++bi) {
    const std::string p = "double_blocks." + std::to_string(bi) + ".";
    kernels::adaln_modulate_ref_f32(img.data(), mod_img.data(), mod_img.data() + H, img_n.data(), img_len, H);
    kernels::adaln_modulate_ref_f32(txt.data(), mod_txt.data(), mod_txt.data() + H, txt_n.data(), txt_len, H);
    if (!run_q40_fast(p + "img_attn.qkv.weight", img_n.data(), img_qkv.data(), img_len, 3u * H, H) ||
        !run_q40_fast(p + "txt_attn.qkv.weight", txt_n.data(), txt_qkv.data(), txt_len, 3u * H, H)) {
      free_scratch();
      return false;
    }
    for (uint32_t t = 0; t < txt_len; ++t) {
      const float* src = txt_qkv.data() + static_cast<size_t>(t) * 3u * H;
      std::memcpy(jq.data() + static_cast<size_t>(t) * H, src, H * sizeof(float));
      std::memcpy(jk.data() + static_cast<size_t>(t) * H, src + H, H * sizeof(float));
      std::memcpy(jv.data() + static_cast<size_t>(t) * H, src + 2u * H, H * sizeof(float));
    }
    for (uint32_t t = 0; t < img_len; ++t) {
      const float* src = img_qkv.data() + static_cast<size_t>(t) * 3u * H;
      std::memcpy(jq.data() + static_cast<size_t>(txt_len + t) * H, src, H * sizeof(float));
      std::memcpy(jk.data() + static_cast<size_t>(txt_len + t) * H, src + H, H * sizeof(float));
      std::memcpy(jv.data() + static_cast<size_t>(txt_len + t) * H, src + 2u * H, H * sizeof(float));
    }

    const uint16_t *tqn = nullptr, *tkn = nullptr, *iqn = nullptr, *ikn = nullptr;
    if (!get_bf16_u16(p + "txt_attn.norm.query_norm.scale", tqn) ||
        !get_bf16_u16(p + "txt_attn.norm.key_norm.scale", tkn) ||
        !get_bf16_u16(p + "img_attn.norm.query_norm.scale", iqn) ||
        !get_bf16_u16(p + "img_attn.norm.key_norm.scale", ikn) ||
        !run_attn(jq, jk, jv, tqn, tkn, iqn, ikn, ja)) {
      free_scratch();
      return false;
    }

    if (!run_q40_fast(p + "txt_attn.proj.weight", ja.data(), txt_proj.data(), txt_len, H, H) ||
        !run_q40_fast(p + "img_attn.proj.weight", ja.data() + static_cast<size_t>(txt_len) * H, img_proj.data(), img_len, H, H)) {
      free_scratch();
      return false;
    }
    for (uint32_t t = 0; t < txt_len; ++t) {
      for (uint32_t c = 0; c < H; ++c) txt[static_cast<size_t>(t) * H + c] += mod_txt[2u * H + c] * txt_proj[static_cast<size_t>(t) * H + c];
    }
    for (uint32_t t = 0; t < img_len; ++t) {
      for (uint32_t c = 0; c < H; ++c) img[static_cast<size_t>(t) * H + c] += mod_img[2u * H + c] * img_proj[static_cast<size_t>(t) * H + c];
    }

    kernels::adaln_modulate_ref_f32(txt.data(), mod_txt.data() + 3u * H, mod_txt.data() + 4u * H, txt_n.data(), txt_len, H);
    kernels::adaln_modulate_ref_f32(img.data(), mod_img.data() + 3u * H, mod_img.data() + 4u * H, img_n.data(), img_len, H);
    if (!run_q40_fast(p + "txt_mlp.0.weight", txt_n.data(), txt_gu.data(), txt_len, 2u * MLP, H) ||
        !run_q40_fast(p + "img_mlp.0.weight", img_n.data(), img_gu.data(), img_len, 2u * MLP, H)) {
      free_scratch();
      return false;
    }
    for (uint32_t t = 0; t < txt_len; ++t) {
      kernels::swiglu_fused_ref_f32(txt_gu.data() + static_cast<size_t>(t) * 2u * MLP, txt_gu.data() + static_cast<size_t>(t) * 2u * MLP + MLP, txt_sw.data() + static_cast<size_t>(t) * MLP, MLP);
    }
    for (uint32_t t = 0; t < img_len; ++t) {
      kernels::swiglu_fused_ref_f32(img_gu.data() + static_cast<size_t>(t) * 2u * MLP, img_gu.data() + static_cast<size_t>(t) * 2u * MLP + MLP, img_sw.data() + static_cast<size_t>(t) * MLP, MLP);
    }
    if (!run_q40_fast(p + "txt_mlp.2.weight", txt_sw.data(), txt_proj.data(), txt_len, H, MLP) ||
        !run_q40_fast(p + "img_mlp.2.weight", img_sw.data(), img_proj.data(), img_len, H, MLP)) {
      free_scratch();
      return false;
    }
    for (uint32_t t = 0; t < txt_len; ++t) {
      for (uint32_t c = 0; c < H; ++c) txt[static_cast<size_t>(t) * H + c] += mod_txt[5u * H + c] * txt_proj[static_cast<size_t>(t) * H + c];
    }
    for (uint32_t t = 0; t < img_len; ++t) {
      for (uint32_t c = 0; c < H; ++c) img[static_cast<size_t>(t) * H + c] += mod_img[5u * H + c] * img_proj[static_cast<size_t>(t) * H + c];
    }
  }

  // 5. Single blocks (concatenated [txt, img] stream)
  std::vector<float> x(static_cast<size_t>(S) * H);
  std::memcpy(x.data(), txt.data(), txt.size() * sizeof(float));
  std::memcpy(x.data() + txt.size(), img.data(), img.size() * sizeof(float));

  std::vector<float> xn(x.size()), lin1(static_cast<size_t>(S) * 36864u), concat(static_cast<size_t>(S) * 16384u), s_out(x.size());
  for (uint32_t bi = 0; bi < n_single; ++bi) {
    const std::string p = "single_blocks." + std::to_string(bi) + ".";
    kernels::adaln_modulate_ref_f32(x.data(), mod_single.data(), mod_single.data() + H, xn.data(), S, H);
    if (!run_q40_fast(p + "linear1.weight", xn.data(), lin1.data(), S, 36864u, H)) {
      free_scratch();
      return false;
    }

    for (uint32_t t = 0; t < S; ++t) {
      const float* src = lin1.data() + static_cast<size_t>(t) * 36864u;
      std::memcpy(jq.data() + static_cast<size_t>(t) * H, src, H * sizeof(float));
      std::memcpy(jk.data() + static_cast<size_t>(t) * H, src + H, H * sizeof(float));
      std::memcpy(jv.data() + static_cast<size_t>(t) * H, src + 2u * H, H * sizeof(float));
    }
    const uint16_t *qn = nullptr, *kn = nullptr;
    if (!get_bf16_u16(p + "norm.query_norm.scale", qn) ||
        !get_bf16_u16(p + "norm.key_norm.scale", kn) ||
        !run_attn(jq, jk, jv, qn, kn, nullptr, nullptr, ja)) {
      free_scratch();
      return false;
    }

    for (uint32_t t = 0; t < S; ++t) {
      float* dst = concat.data() + static_cast<size_t>(t) * 16384u;
      std::memcpy(dst, ja.data() + static_cast<size_t>(t) * H, H * sizeof(float));
      const float* mlp_src = lin1.data() + static_cast<size_t>(t) * 36864u + 3u * H;
      kernels::swiglu_fused_ref_f32(mlp_src, mlp_src + MLP, dst + H, MLP);
    }
    if (!run_q40_fast(p + "linear2.weight", concat.data(), s_out.data(), S, H, 16384u)) {
      free_scratch();
      return false;
    }
    for (uint32_t t = 0; t < S; ++t) {
      for (uint32_t c = 0; c < H; ++c) x[static_cast<size_t>(t) * H + c] += mod_single[2u * H + c] * s_out[static_cast<size_t>(t) * H + c];
    }
  }

  free_scratch();

  // 6. Final layer (img slice only) -> [img_len, 128]
  std::vector<float> fmod(2u * H), img_final_n(static_cast<size_t>(img_len) * H);
  if (!run_bf16_linear("final_layer.adaLN_modulation.1.weight", vec.data(), fmod.data(), 1, 2u * H, H, error)) return false;
  kernels::adaln_modulate_ref_f32(x.data() + static_cast<size_t>(txt_len) * H, fmod.data(), fmod.data() + H, img_final_n.data(), img_len, H);
  out_v_pred.resize(static_cast<size_t>(img_len) * Klein9BConfig::kImgInDim);
  if (!run_bf16_linear("final_layer.linear.weight", img_final_n.data(), out_v_pred.data(), img_len, Klein9BConfig::kImgInDim, H, error)) return false;
  return true;
}

} // namespace felsic::image
