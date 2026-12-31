// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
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

int run_on_device(int dev_idx) {
  CUDA_CHECK(cudaSetDevice(dev_idx));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_idx));
  std::cout << "\n=== GPU " << dev_idx << ": " << prop.name
            << " (sm_" << prop.major << prop.minor << ") ===\n";

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  // 1. RMSNorm (MiniCPM-o 5.5 hidden_size=2048, rows=512)
  {
    constexpr uint32_t rows = 512, dim = 2048;
    std::vector<float> h_x(rows * dim), h_w(dim), h_ref(rows * dim), h_out(rows * dim);
    for (auto& v : h_x) v = dist(rng);
    for (auto& v : h_w) v = 0.5f + 0.5f * dist(rng);
    felsic::kernels::rmsnorm_ref_f32(h_x.data(), h_w.data(), h_ref.data(), rows, dim);

    float *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, h_out.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_rmsnorm_f32(d_x, d_w, d_y, rows, dim) != 0) return 1;
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (size_t i = 0; i < h_out.size(); ++i) max_err = std::max(max_err, std::fabs(h_out[i] - h_ref[i]));

    const float ms = measure_median_ms([&] {
      felsic::kernels::launch_rmsnorm_f32(d_x, d_w, d_y, rows, dim);
    });
    const double bytes = static_cast<double>((2ULL * rows * dim + dim) * sizeof(float));
    const double gbps = (bytes / (ms * 1e-3)) / 1e9;
    std::cout << "  [RMSNorm 512x2048]     max_err=" << std::scientific << std::setprecision(2) << max_err
              << " | median=" << std::fixed << std::setprecision(4) << ms << " ms | "
              << std::setprecision(1) << gbps << " GB/s\n";

    cudaFree(d_x); cudaFree(d_w); cudaFree(d_y);
    if (max_err > 1e-4f) return 1;
  }

  // 2. SwiGLU (MiniCPM-o 5.5 moe_intermediate_size=512, 4096 tokens -> 2,097,152 elements)
  {
    constexpr uint64_t n = 4096ULL * 512ULL;
    std::vector<float> h_g(n), h_u(n), h_ref(n), h_out(n);
    for (auto& v : h_g) v = dist(rng);
    for (auto& v : h_u) v = dist(rng);
    felsic::kernels::swiglu_ref_f32(h_g.data(), h_u.data(), h_ref.data(), n);

    float *d_g = nullptr, *d_u = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_g, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_swiglu_f32(d_g, d_u, d_y, n) != 0) return 1;
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (size_t i = 0; i < n; ++i) max_err = std::max(max_err, std::fabs(h_out[i] - h_ref[i]));

    const float ms = measure_median_ms([&] {
      felsic::kernels::launch_swiglu_f32(d_g, d_u, d_y, n);
    });
    const double bytes = static_cast<double>(3ULL * n * sizeof(float));
    const double gbps = (bytes / (ms * 1e-3)) / 1e9;
    std::cout << "  [SwiGLU 2M elems]      max_err=" << std::scientific << std::setprecision(2) << max_err
              << " | median=" << std::fixed << std::setprecision(4) << ms << " ms | "
              << std::setprecision(1) << gbps << " GB/s\n";

    cudaFree(d_g); cudaFree(d_u); cudaFree(d_y);
    if (max_err > 1e-4f) return 1;
  }

  // 3. MoE Router Softmax + Top-8 (MiniCPM-o 5.5: 256 experts -> top-8, 256 tokens)
  {
    constexpr uint32_t tokens = 256, experts = 256, top_k = 8;
    std::vector<float> h_logits(tokens * experts), h_w_ref(tokens * top_k), h_w_out(tokens * top_k);
    std::vector<int32_t> h_i_ref(tokens * top_k), h_i_out(tokens * top_k);
    for (auto& v : h_logits) v = dist(rng) * 3.0f;
    felsic::kernels::moe_topk_softmax_ref_f32(h_logits.data(), tokens, experts, top_k, h_i_ref.data(), h_w_ref.data());

    float *d_logits = nullptr, *d_w = nullptr;
    int32_t* d_i = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w_out.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_i, h_i_out.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_moe_topk_softmax_f32(d_logits, tokens, experts, top_k, d_i, d_w) != 0) return 1;
    CUDA_CHECK(cudaMemcpy(h_i_out.data(), d_i, h_i_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_w_out.data(), d_w, h_w_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int idx_mismatches = 0;
    float max_w_err = 0.0f;
    for (size_t i = 0; i < h_i_out.size(); ++i) {
      if (h_i_out[i] != h_i_ref[i]) ++idx_mismatches;
      max_w_err = std::max(max_w_err, std::fabs(h_w_out[i] - h_w_ref[i]));
    }

    const float ms = measure_median_ms([&] {
      felsic::kernels::launch_moe_topk_softmax_f32(d_logits, tokens, experts, top_k, d_i, d_w);
    });
    std::cout << "  [MoE Top-8 256x256]    idx_mismatch=" << idx_mismatches
              << " | w_err=" << std::scientific << std::setprecision(2) << max_w_err
              << " | median=" << std::fixed << std::setprecision(4) << ms << " ms\n";

    cudaFree(d_logits); cudaFree(d_w); cudaFree(d_i);
    if (idx_mismatches != 0 || max_w_err > 1e-4f) return 1;
  }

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
      std::cerr << "[FAIL] Kernel parity failed on GPU " << i << "\n";
      return 1;
    }
  }
  std::cout << "\n[PASS] All custom CUDA kernels matched FP32 oracle across " << count << " GPU(s).\n";
  return 0;
#endif
}
