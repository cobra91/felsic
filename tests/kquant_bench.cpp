// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_kquant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <type_traits>
#include <vector>

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

namespace {

#ifdef FELSIC_KERNELS_CUDA
#define CUDA_CHECK(expr)                                                                    \
  do {                                                                                      \
    cudaError_t _e = (expr);                                                                \
    if (_e != cudaSuccess) {                                                                \
      std::cerr << "[CUDA ERR] " << #expr << " -> " << cudaGetErrorString(_e) << "\n";     \
      return 1;                                                                             \
    }                                                                                       \
  } while (0)

template <typename Fn>
float measure_median_ms(Fn&& fn, int warmup = 10, int iters = 100) {
  for (int i = 0; i < warmup; ++i) fn();
  cudaDeviceSynchronize();
  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  std::vector<float> times;
  times.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    cudaEventRecord(ev0);
    fn();
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    times.push_back(ms);
  }
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

// Clean FP16 encoding for finite positive scales in [0.001, 0.05]
uint16_t encode_f16_small(float v) {
  uint32_t f = 0;
  std::memcpy(&f, &v, sizeof(f));
  uint32_t sign = (f >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = (f >> 13) & 0x03FFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

template <typename BlockT, typename RefFn, typename LaunchFn>
int bench_quant(const char* label,
                uint32_t rows,
                uint32_t cols,
                std::mt19937& rng,
                RefFn ref_fn,
                LaunchFn launch_fn,
                bool has_dmin) {
  const uint32_t blk_sz = std::is_same_v<BlockT, felsic::kernels::BlockQ8_0>
                              ? felsic::kernels::kQk80
                              : felsic::kernels::kQkK;
  const uint32_t bpr = cols / blk_sz;
  const size_t nblocks = static_cast<size_t>(rows) * bpr;
  std::vector<BlockT> h_w(nblocks);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.002f, 0.02f);
  std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);

  for (auto& blk : h_w) {
    uint8_t* raw = reinterpret_cast<uint8_t*>(&blk);
    for (size_t i = 0; i < sizeof(BlockT); ++i) raw[i] = static_cast<uint8_t>(byte_dist(rng));
    blk.d = encode_f16_small(scale_dist(rng));
    if constexpr (sizeof(BlockT) == 144 || sizeof(BlockT) == 176) {
      if (has_dmin) blk.dmin = encode_f16_small(scale_dist(rng));
    }
  }

  std::vector<float> h_x(cols), h_ref(rows), h_out(rows);
  for (auto& v : h_x) v = x_dist(rng);

  ref_fn(h_w.data(), h_x.data(), h_ref.data(), rows, cols);

  BlockT* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  CUDA_CHECK(cudaMalloc(&d_w, nblocks * sizeof(BlockT)));
  CUDA_CHECK(cudaMalloc(&d_x, cols * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_y, rows * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), nblocks * sizeof(BlockT), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), cols * sizeof(float), cudaMemcpyHostToDevice));

  if (launch_fn(d_w, d_x, d_y, rows, cols) != 0) {
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
    return 1;
  }
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, rows * sizeof(float), cudaMemcpyDeviceToHost));

  float max_abs = 0.0f;
  float max_rel = 0.0f;
  bool all_ok = true;
  constexpr float kAtol = 5e-4f;
  constexpr float kRtol = 5e-4f;
  for (uint32_t r = 0; r < rows; ++r) {
    if (!std::isfinite(h_out[r]) || !std::isfinite(h_ref[r])) {
      all_ok = false;
      continue;
    }
    const float err = std::fabs(h_out[r] - h_ref[r]);
    max_abs = std::max(max_abs, err);
    const float denom = std::max(1e-6f, std::fabs(h_ref[r]));
    const float rel = err / denom;
    max_rel = std::max(max_rel, rel);
    if (err > kAtol && rel > kRtol) {
      all_ok = false;
    }
  }

  const float ms = measure_median_ms([&] {
    launch_fn(d_w, d_x, d_y, rows, cols);
  });
  const double bytes = static_cast<double>(nblocks * sizeof(BlockT) + (cols + rows) * sizeof(float));
  const double gbps = (ms > 0.0f) ? ((bytes / (ms * 1e-3)) / 1e9) : 0.0;

  std::cout << "  [" << std::left << std::setw(22) << label << "] "
            << "max_abs=" << std::scientific << std::setprecision(2) << max_abs
            << " max_rel=" << max_rel
            << " | median=" << std::fixed << std::setprecision(4) << ms << " ms"
            << " | " << std::setprecision(1) << gbps << " GB/s\n";

  cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
  return all_ok ? 0 : 1;
}

int run_on_device(int dev_idx) {
  CUDA_CHECK(cudaSetDevice(dev_idx));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_idx));
  std::cout << "\n=== GPU " << dev_idx << ": " << prop.name
            << " (sm_" << prop.major << prop.minor << ") ===\n";

  std::mt19937 rng(1337);
  // Real MiniCPM-o 5.5 shapes:
  //   Q3_K routed expert gate: [512, 2048]
  //   Q4_K trunk attn_gate:    [4096, 2048]
  //   Q6_K trunk attn_qkv:     [8192, 2048]
  if (bench_quant<felsic::kernels::BlockQ3K>(
          "Q3_K 512x2048 (1 exp)", 512, 2048, rng,
          felsic::kernels::q3k_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q3k_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockQ3K>(
          "Q3_K 4096x2048 (8exp)", 4096, 2048, rng,
          felsic::kernels::q3k_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q3k_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockQ4K>(
          "Q4_K 4096x2048 (trunk)", 4096, 2048, rng,
          felsic::kernels::q4k_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q4k_gemv_f32(w, x, y, r, c);
          }, true) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockQ6K>(
          "Q6_K 8192x2048 (qkv)", 8192, 2048, rng,
          felsic::kernels::q6k_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q6k_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  // Agnes 3.1 Flash (qwen4exp) real tensor shapes:
  if (bench_quant<felsic::kernels::BlockQ8_0>(
          "Q8_0 4096x2048 (attn)", 4096, 2048, rng,
          felsic::kernels::q8_0_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q8_0_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockQ5K>(
          "Q5_K 2048x2048 (emb)", 2048, 2048, rng,
          felsic::kernels::q5k_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q5k_gemv_f32(w, x, y, r, c);
          }, true) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockIQ4XS>(
          "IQ4_XS 512x2048 (exp)", 512, 2048, rng,
          felsic::kernels::iq4xs_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_iq4xs_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockIQ4XS>(
          "IQ4_XS 4096x2048(8ex)", 4096, 2048, rng,
          felsic::kernels::iq4xs_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_iq4xs_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  // Sustained DRAM-bound 8192x4096 shapes (exceeds RTX 3090 6 MiB L2 cache):
  if (bench_quant<felsic::kernels::BlockQ3K>(
          "Q3_K 8192x4096 (DRAM)", 8192, 4096, rng,
          felsic::kernels::q3k_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q3k_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockQ4K>(
          "Q4_K 8192x4096 (DRAM)", 8192, 4096, rng,
          felsic::kernels::q4k_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q4k_gemv_f32(w, x, y, r, c);
          }, true) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockQ5K>(
          "Q5_K 8192x4096 (DRAM)", 8192, 4096, rng,
          felsic::kernels::q5k_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q5k_gemv_f32(w, x, y, r, c);
          }, true) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockQ6K>(
          "Q6_K 8192x4096 (DRAM)", 8192, 4096, rng,
          felsic::kernels::q6k_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q6k_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockQ8_0>(
          "Q8_0 8192x4096 (DRAM)", 8192, 4096, rng,
          felsic::kernels::q8_0_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q8_0_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockIQ4XS>(
          "IQ4_XS 8192x4096(DRAM)", 8192, 4096, rng,
          felsic::kernels::iq4xs_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_iq4xs_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  // Edge-case tail-warp, single-block & pair-tail parity tests (AGENTS.md §6):
  if (bench_quant<felsic::kernels::BlockQ8_0>(
          "Q8_0   5x32   (tail)", 5, 32, rng,
          felsic::kernels::q8_0_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q8_0_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockQ8_0>(
          "Q8_0   5x832  (ptail)", 5, 832, rng,
          felsic::kernels::q8_0_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q8_0_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockQ3K>(
          "Q3_K   5x2560 (ptail)", 5, 2560, rng,
          felsic::kernels::q3k_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q3k_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockQ6K>(
          "Q6_K   5x2560 (ptail)", 5, 2560, rng,
          felsic::kernels::q6k_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q6k_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockQ5K>(
          "Q5_K   5x256  (tail)", 5, 256, rng,
          felsic::kernels::q5k_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_q5k_gemv_f32(w, x, y, r, c);
          }, true) != 0) return 1;

  if (bench_quant<felsic::kernels::BlockIQ4XS>(
          "IQ4_XS 5x256  (tail)", 5, 256, rng,
          felsic::kernels::iq4xs_gemv_ref_f32,
          [](const auto* w, const auto* x, auto* y, uint32_t r, uint32_t c) {
            return felsic::kernels::launch_iq4xs_gemv_f32(w, x, y, r, c);
          }, false) != 0) return 1;

  return 0;
}
#endif

} // namespace

int main() {
#ifndef FELSIC_KERNELS_CUDA
  std::cout << "[SKIP] Built without FELSIC_ENABLE_CUDA.\n";
  return 0;
#else
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    std::cout << "[SKIP] No CUDA devices available.\n";
    return 0;
  }
  for (int i = 0; i < count; ++i) {
    if (run_on_device(i) != 0) {
      std::cerr << "[FAIL] K-quant parity failed on GPU " << i << "\n";
      return 1;
    }
  }
  std::cout << "\n[PASS] Q8_0, Q3_K, Q4_K, Q5_K, IQ4_XS, and Q6_K GEMV kernels matched FP32 oracle across "
            << count << " GPU(s).\n";
  return 0;
#endif
}
