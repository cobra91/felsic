// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic_kernels/omni_full_attn.hpp"
#include "felsic_kernels/omni_gdn.hpp"
#include "felsic_kernels/omni_ops.hpp"
#include "felsic_kernels/omni_qwen4_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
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

bool g_verify_only = false;

template <typename Fn>
float measure_median_ms(Fn&& fn, int warmup = 10, int iters = 100) {
  if (g_verify_only) {
    fn();
    cudaDeviceSynchronize();
    return 0.001f;
  }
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

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
      return std::numeric_limits<float>::infinity();
    }
    m = (std::max)(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

int run_on_device(int dev_idx) {
  CUDA_CHECK(cudaSetDevice(dev_idx));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_idx));
  std::cout << "\n=== GPU " << dev_idx << ": " << prop.name
            << " (sm_" << prop.major << prop.minor << ", " << prop.multiProcessorCount << " SMs) ===\n";

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_real_distribution<float> small_dist(-0.5f, 0.5f);

  // ==========================================================================
  // 1. RMSNorm (MiniCPM-o 5.5 hidden_size=2048, rows=512)
  // ==========================================================================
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

    if (felsic::kernels::launch_rmsnorm_f32(d_x, d_w, d_y, rows, dim) != 0) {
      cudaFree(d_x); cudaFree(d_w); cudaFree(d_y);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const float max_err = max_abs_diff(h_out, h_ref);
    const float ms = measure_median_ms([&] {
      felsic::kernels::launch_rmsnorm_f32(d_x, d_w, d_y, rows, dim);
    });
    const double bytes = static_cast<double>((2ULL * rows * dim + dim) * sizeof(float));
    const double gbps = (bytes / (ms * 1e-3)) / 1e9;
    std::cout << "  [RMSNorm 512x2048]              max_err=" << std::scientific << std::setprecision(2) << max_err
              << " | median=" << std::fixed << std::setprecision(4) << ms << " ms | "
              << std::setprecision(1) << gbps << " GB/s\n";

    cudaFree(d_x); cudaFree(d_w); cudaFree(d_y);
    if (max_err > 1e-4f) return 1;
  }

  // ==========================================================================
  // 2. SwiGLU (MiniCPM-o 5.5 moe_intermediate_size=512, 4096 tokens -> 2M elems)
  // ==========================================================================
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

    if (felsic::kernels::launch_swiglu_f32(d_g, d_u, d_y, n) != 0) {
      cudaFree(d_g); cudaFree(d_u); cudaFree(d_y);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost));

    const float max_err = max_abs_diff(h_out, h_ref);
    const float ms = measure_median_ms([&] {
      felsic::kernels::launch_swiglu_f32(d_g, d_u, d_y, n);
    });
    const double bytes = static_cast<double>(3ULL * n * sizeof(float));
    const double gbps = (bytes / (ms * 1e-3)) / 1e9;
    std::cout << "  [SwiGLU 2M elems]               max_err=" << std::scientific << std::setprecision(2) << max_err
              << " | median=" << std::fixed << std::setprecision(4) << ms << " ms | "
              << std::setprecision(1) << gbps << " GB/s\n";

    cudaFree(d_g); cudaFree(d_u); cudaFree(d_y);
    if (max_err > 1e-4f) return 1;
  }

  // ==========================================================================
  // 3. MoE Router Softmax + Top-8 (256 experts -> top-8, 256 tokens)
  // ==========================================================================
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

    if (felsic::kernels::launch_moe_topk_softmax_f32(d_logits, tokens, experts, top_k, d_i, d_w) != 0) {
      cudaFree(d_logits); cudaFree(d_w); cudaFree(d_i);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_i_out.data(), d_i, h_i_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_w_out.data(), d_w, h_w_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int idx_mismatches = 0;
    for (size_t i = 0; i < h_i_out.size(); ++i) {
      if (h_i_out[i] != h_i_ref[i]) ++idx_mismatches;
    }
    const float max_w_err = max_abs_diff(h_w_out, h_w_ref);

    const float ms = measure_median_ms([&] {
      felsic::kernels::launch_moe_topk_softmax_f32(d_logits, tokens, experts, top_k, d_i, d_w);
    });
    std::cout << "  [MoE Top-8 256x256]             idx_mismatch=" << idx_mismatches
              << " | w_err=" << std::scientific << std::setprecision(2) << max_w_err
              << " | median=" << std::fixed << std::setprecision(4) << ms << " ms\n";

    cudaFree(d_logits); cudaFree(d_w); cudaFree(d_i);
    if (idx_mismatches != 0 || max_w_err > 1e-4f) return 1;
  }

  // ==========================================================================
  // 4. Issue #3: GDN Causal Conv1D + SiLU (C=8192, K=4, decode & prefill T=64)
  // ==========================================================================
  {
    constexpr uint32_t C = 8192, K = 4, T = 64;
    std::vector<float> h_x(C), h_st_init(C * K), h_w(C * K), h_y_ref(C), h_y_out(C);
    for (auto& v : h_x) v = small_dist(rng);
    for (auto& v : h_st_init) v = small_dist(rng);
    for (auto& v : h_w) v = small_dist(rng);

    std::vector<float> h_st_ref = h_st_init;
    std::vector<float> h_st_out(C * K);
    felsic::kernels::gdn_causal_conv1d_silu_decode_ref_f32(
        h_x.data(), h_st_ref.data(), h_w.data(), nullptr, h_y_ref.data(), C, K);

    float *d_x = nullptr, *d_st = nullptr, *d_w = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_st, C * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, C * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, C * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_st, h_st_init.data(), C * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), C * K * sizeof(float), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_gdn_causal_conv1d_silu_decode_f32(d_x, d_st, d_w, nullptr, d_y, C, K) != 0) {
      cudaFree(d_x); cudaFree(d_st); cudaFree(d_w); cudaFree(d_y);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_y_out.data(), d_y, C * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_st_out.data(), d_st, C * K * sizeof(float), cudaMemcpyDeviceToHost));

    const float y_err = max_abs_diff(h_y_out, h_y_ref);
    const float st_err = max_abs_diff(h_st_out, h_st_ref);
    const float ms = measure_median_ms([&] {
      felsic::kernels::launch_gdn_causal_conv1d_silu_decode_f32(d_x, d_st, d_w, nullptr, d_y, C, K);
    });
    const double bytes = static_cast<double>((2ULL * C + 3ULL * C * K) * sizeof(float));
    std::cout << "  [GDN Conv1D+SiLU Decode 8192]   max_err=" << std::scientific << std::setprecision(2)
              << (std::max)(y_err, st_err)
              << " | median=" << std::fixed << std::setprecision(4) << ms << " ms | "
              << std::setprecision(1) << ((bytes / (ms * 1e-3)) / 1e9) << " GB/s\n";

    cudaFree(d_x); cudaFree(d_st); cudaFree(d_w); cudaFree(d_y);
    if (y_err > 1e-5f || st_err > 1e-6f) return 1;

    // Prefill T=64
    std::vector<float> hp_x(T * C), hp_y_ref(T * C), hp_y_out(T * C);
    for (auto& v : hp_x) v = small_dist(rng);
    h_st_ref = h_st_init;
    felsic::kernels::gdn_causal_conv1d_silu_prefill_ref_f32(
        hp_x.data(), h_st_ref.data(), h_w.data(), nullptr, hp_y_ref.data(), T, C, K);

    CUDA_CHECK(cudaMalloc(&d_x, hp_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_st, C * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, C * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, hp_y_out.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, hp_x.data(), hp_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_st, h_st_init.data(), C * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), C * K * sizeof(float), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_gdn_causal_conv1d_silu_prefill_f32(d_x, d_st, d_w, nullptr, d_y, T, C, K) != 0) {
      cudaFree(d_x); cudaFree(d_st); cudaFree(d_w); cudaFree(d_y);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(hp_y_out.data(), d_y, hp_y_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_st_out.data(), d_st, C * K * sizeof(float), cudaMemcpyDeviceToHost));

    const float py_err = max_abs_diff(hp_y_out, hp_y_ref);
    const float pst_err = max_abs_diff(h_st_out, h_st_ref);
    const float pms = measure_median_ms([&] {
      felsic::kernels::launch_gdn_causal_conv1d_silu_prefill_f32(d_x, d_st, d_w, nullptr, d_y, T, C, K);
    });
    const double pbytes = static_cast<double>((2ULL * T * C + 3ULL * C * K) * sizeof(float));
    std::cout << "  [GDN Conv1D+SiLU Prefill 64x8K] max_err=" << std::scientific << std::setprecision(2)
              << (std::max)(py_err, pst_err)
              << " | median=" << std::fixed << std::setprecision(4) << pms << " ms | "
              << std::setprecision(1) << ((pbytes / (pms * 1e-3)) / 1e9) << " GB/s\n";

    cudaFree(d_x); cudaFree(d_st); cudaFree(d_w); cudaFree(d_y);
    if (py_err > 1e-5f || pst_err > 1e-6f) return 1;
  }

  // ==========================================================================
  // 5. Issue #3: GDN Zero-Smem Warp-Vectorized Recurrence (30L MiniCPM-o 5.5)
  //    H_k=16, H_v=32, d_k=128, d_v=128, S=[32, 128, 128] FP32 (2.0 MiB)
  // ==========================================================================
  {
    constexpr uint32_t Hk = 16, Hv = 32, Dk = 128, Dv = 128;
    const size_t state_elems = static_cast<size_t>(Hv) * Dk * Dv;

    std::vector<float> h_q(Hk * Dk), h_k(Hk * Dk), h_v(Hv * Dv);
    std::vector<float> h_a(Hv), h_b(Hv), h_alog(Hv), h_dt(Hv);
    std::vector<float> h_state_init(state_elems), h_out_ref(Hv * Dv), h_out_gpu(Hv * Dv);
    for (auto& v : h_q) v = small_dist(rng);
    for (auto& v : h_k) v = small_dist(rng);
    for (auto& v : h_v) v = small_dist(rng);
    for (auto& v : h_a) v = small_dist(rng);
    for (auto& v : h_b) v = dist(rng);
    for (auto& v : h_alog) v = small_dist(rng) - 1.5f;
    for (auto& v : h_dt) v = small_dist(rng);
    for (auto& v : h_state_init) v = small_dist(rng) * 0.25f;

    std::vector<float> h_state_ref = h_state_init;
    std::vector<float> h_state_gpu(state_elems);
    felsic::kernels::gdn_decode_step_ref_f32(
        h_q.data(), h_k.data(), h_v.data(), h_a.data(), h_b.data(),
        h_alog.data(), h_dt.data(), h_state_ref.data(), h_out_ref.data(),
        Hk, Hv, Dk, Dv, true, 1e-6f);

    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_a = nullptr, *d_b = nullptr;
    float *d_alog = nullptr, *d_dt = nullptr, *d_state = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a, Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_alog, Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state, state_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, h_out_gpu.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_state, h_state_init.data(), state_elems * sizeof(float), cudaMemcpyHostToDevice));

    const int rc = felsic::kernels::launch_gdn_decode_step_f32(
        d_q, d_k, d_v, d_a, d_b, d_alog, d_dt, d_state, d_out,
        Hk, Hv, Dk, Dv, true, 1e-6f);
    if (rc != 0) {
      cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_a); cudaFree(d_b);
      cudaFree(d_alog); cudaFree(d_dt); cudaFree(d_state); cudaFree(d_out);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_out_gpu.data(), d_out, h_out_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_state_gpu.data(), d_state, state_elems * sizeof(float), cudaMemcpyDeviceToHost));

    const float out_err = max_abs_diff(h_out_gpu, h_out_ref);
    const float st_err = max_abs_diff(h_state_gpu, h_state_ref);
    const float ms = measure_median_ms([&] {
      felsic::kernels::launch_gdn_decode_step_f32(
          d_q, d_k, d_v, d_a, d_b, d_alog, d_dt, d_state, d_out,
          Hk, Hv, Dk, Dv, true, 1e-6f);
    });
    const double bytes = static_cast<double>((2ULL * state_elems + 2ULL * Hk * Dk + 2ULL * Hv * Dv) * sizeof(float));
    std::cout << "  [GDN Decode 32x128x128 0-smem]  out_err=" << std::scientific << std::setprecision(2) << out_err
              << " | st_err=" << st_err
              << " | median=" << std::fixed << std::setprecision(4) << ms << " ms | "
              << std::setprecision(1) << ((bytes / (ms * 1e-3)) / 1e9) << " GB/s\n";

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_a); cudaFree(d_b);
    cudaFree(d_alog); cudaFree(d_dt); cudaFree(d_state); cudaFree(d_out);
    if (out_err > 1e-4f || st_err > 1e-4f) return 1;

    // Multi-token Prefill (T=64 tokens)
    constexpr uint32_t T = 64;
    std::vector<float> pq(T * Hk * Dk), pk(T * Hk * Dk), pv(T * Hv * Dv);
    std::vector<float> pa(T * Hv), pb(T * Hv), pout_ref(T * Hv * Dv), pout_gpu(T * Hv * Dv);
    for (auto& v : pq) v = small_dist(rng);
    for (auto& v : pk) v = small_dist(rng);
    for (auto& v : pv) v = small_dist(rng);
    for (auto& v : pa) v = small_dist(rng);
    for (auto& v : pb) v = dist(rng);

    h_state_ref = h_state_init;
    felsic::kernels::gdn_prefill_ref_f32(
        pq.data(), pk.data(), pv.data(), pa.data(), pb.data(),
        h_alog.data(), h_dt.data(), h_state_ref.data(), pout_ref.data(),
        T, Hk, Hv, Dk, Dv, true, 1e-6f);

    CUDA_CHECK(cudaMalloc(&d_q, pq.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, pk.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, pv.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a, pa.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, pb.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_alog, Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state, state_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, pout_gpu.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_q, pq.data(), pq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, pk.data(), pk.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, pv.data(), pv.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, pa.data(), pa.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, pb.data(), pb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_state, h_state_init.data(), state_elems * sizeof(float), cudaMemcpyHostToDevice));

    const int prc = felsic::kernels::launch_gdn_prefill_f32(
        d_q, d_k, d_v, d_a, d_b, d_alog, d_dt, d_state, d_out,
        T, Hk, Hv, Dk, Dv, true, 1e-6f);
    if (prc != 0) {
      cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_a); cudaFree(d_b);
      cudaFree(d_alog); cudaFree(d_dt); cudaFree(d_state); cudaFree(d_out);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(pout_gpu.data(), d_out, pout_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_state_gpu.data(), d_state, state_elems * sizeof(float), cudaMemcpyDeviceToHost));

    const float pout_err = max_abs_diff(pout_gpu, pout_ref);
    const float pst_err = max_abs_diff(h_state_gpu, h_state_ref);
    const float pms = measure_median_ms([&] {
      felsic::kernels::launch_gdn_prefill_f32(
          d_q, d_k, d_v, d_a, d_b, d_alog, d_dt, d_state, d_out,
          T, Hk, Hv, Dk, Dv, true, 1e-6f);
    });
    std::cout << "  [GDN Prefill T=64 32x128x128]   out_err=" << std::scientific << std::setprecision(2) << pout_err
              << " | st_err=" << pst_err
              << " | median=" << std::fixed << std::setprecision(4) << pms << " ms | "
              << std::setprecision(1) << (static_cast<double>(T) / (pms * 1e-3)) << " tok/s\n";

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_a); cudaFree(d_b);
    cudaFree(d_alog); cudaFree(d_dt); cudaFree(d_state); cudaFree(d_out);
    if (pout_err > 1e-4f || pst_err > 1e-4f) return 1;
  }

  // ==========================================================================
  // 6. Issue #3: GDN Gated RMSNorm (rows = 64 * 32 = 2048, dim = 128)
  // ==========================================================================
  {
    constexpr uint32_t rows = 2048, dim = 128;
    std::vector<float> h_x(rows * dim), h_z(rows * dim), h_w(dim), h_ref(rows * dim), h_out(rows * dim);
    for (auto& v : h_x) v = dist(rng);
    for (auto& v : h_z) v = dist(rng);
    for (auto& v : h_w) v = 0.5f + 0.5f * small_dist(rng);
    felsic::kernels::gdn_rms_norm_gated_ref_f32(h_x.data(), h_z.data(), h_w.data(), h_ref.data(), rows, dim);

    float *d_x = nullptr, *d_z = nullptr, *d_w = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z, h_z.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, h_out.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), dim * sizeof(float), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_gdn_rms_norm_gated_f32(d_x, d_z, d_w, d_y, rows, dim) != 0) {
      cudaFree(d_x); cudaFree(d_z); cudaFree(d_w); cudaFree(d_y);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const float max_err = max_abs_diff(h_out, h_ref);
    const float ms = measure_median_ms([&] {
      felsic::kernels::launch_gdn_rms_norm_gated_f32(d_x, d_z, d_w, d_y, rows, dim);
    });
    const double bytes = static_cast<double>((3ULL * rows * dim + dim) * sizeof(float));
    std::cout << "  [GDN RMSNormGated 2048x128]     max_err=" << std::scientific << std::setprecision(2) << max_err
              << " | median=" << std::fixed << std::setprecision(4) << ms << " ms | "
              << std::setprecision(1) << ((bytes / (ms * 1e-3)) / 1e9) << " GB/s\n";

    cudaFree(d_x); cudaFree(d_z); cudaFree(d_w); cudaFree(d_y);
    if (max_err > 1e-4f) return 1;
  }

  // ==========================================================================
  // 7. Issue #3: Full Attn Q/K RMSNorm + Partial Interleaved MRoPE [11,11,10]
  //    16 Q / 2 KV, head_dim=256, rotary_dim=64, rope_theta=1e7, 3D (T, H, W)
  // ==========================================================================
  {
    constexpr uint32_t T = 128, Hq = 16, Hkv = 2, D = 256;
    felsic::kernels::MRoPEConfig cfg;
    std::vector<float> h_qin(T * Hq * D), h_kin(T * Hkv * D), h_qw(D), h_kw(D);
    std::vector<float> h_qref(T * Hq * D), h_kref(T * Hkv * D), h_qout(T * Hq * D), h_kout(T * Hkv * D);
    std::vector<int32_t> h_pt(T), h_ph(T), h_pw(T);
    for (auto& v : h_qin) v = dist(rng);
    for (auto& v : h_kin) v = dist(rng);
    for (auto& v : h_qw) v = small_dist(rng);
    for (auto& v : h_kw) v = small_dist(rng);
    for (uint32_t t = 0; t < T; ++t) {
      h_pt[t] = static_cast<int32_t>(4096 + t);
      h_ph[t] = static_cast<int32_t>((t / 8) * 3 + 17);
      h_pw[t] = static_cast<int32_t>((t % 8) * 5 + 101);
    }

    felsic::kernels::full_attn_qknorm_mrope_ref_f32(
        h_qin.data(), h_kin.data(), h_qw.data(), h_kw.data(),
        h_pt.data(), h_ph.data(), h_pw.data(),
        h_qref.data(), h_kref.data(), T, Hq, Hkv, cfg);

    float *d_qin = nullptr, *d_kin = nullptr, *d_qw = nullptr, *d_kw = nullptr, *d_qo = nullptr, *d_ko = nullptr;
    int32_t *d_pt = nullptr, *d_ph = nullptr, *d_pw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_qin, h_qin.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kin, h_kin.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qw, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kw, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qo, h_qout.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ko, h_kout.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pt, T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ph, T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pw, T * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_qin, h_qin.data(), h_qin.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kin, h_kin.data(), h_kin.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qw, h_qw.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kw, h_kw.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ph, h_ph.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pw, h_pw.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_full_attn_qknorm_mrope_f32(
            d_qin, d_kin, d_qw, d_kw, d_pt, d_ph, d_pw, d_qo, d_ko, T, Hq, Hkv, cfg) != 0) {
      cudaFree(d_qin); cudaFree(d_kin); cudaFree(d_qw); cudaFree(d_kw);
      cudaFree(d_qo); cudaFree(d_ko); cudaFree(d_pt); cudaFree(d_ph); cudaFree(d_pw);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_qout.data(), d_qo, h_qout.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kout.data(), d_ko, h_kout.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const float q_err = max_abs_diff(h_qout, h_qref);
    const float k_err = max_abs_diff(h_kout, h_kref);
    const float ms = measure_median_ms([&] {
      felsic::kernels::launch_full_attn_qknorm_mrope_f32(
          d_qin, d_kin, d_qw, d_kw, d_pt, d_ph, d_pw, d_qo, d_ko, T, Hq, Hkv, cfg);
    });
    const double bytes = static_cast<double>((2ULL * T * (Hq + Hkv) * D + 2ULL * D) * sizeof(float));
    std::cout << "  [QKNorm+MRoPE [11,11,10] T=128] q_err=" << std::scientific << std::setprecision(2) << q_err
              << " | k_err=" << k_err
              << " | median=" << std::fixed << std::setprecision(4) << ms << " ms | "
              << std::setprecision(1) << ((bytes / (ms * 1e-3)) / 1e9) << " GB/s\n";

    cudaFree(d_qin); cudaFree(d_kin); cudaFree(d_qw); cudaFree(d_kw);
    cudaFree(d_qo); cudaFree(d_ko); cudaFree(d_pt); cudaFree(d_ph); cudaFree(d_pw);
    if (q_err > 1e-4f || k_err > 1e-4f) return 1;
  }

  // ==========================================================================
  // 8. Issue #3: Full Attn GQA Decode (16Q/2KV, D=256, kv_len=2048, +gate)
  //    A/B: GQA-Grouped float4 (1-split) vs Split-KVx32 (64 blocks = 512 warps)
  // ==========================================================================
  {
    constexpr uint32_t Hq = 16, Hkv = 2, D = 256, kv_len = 2048, num_splits = 32;
    std::vector<float> h_q(Hq * D), h_kc(kv_len * Hkv * D), h_vc(kv_len * Hkv * D), h_gate(Hq * D);
    std::vector<float> h_ref(Hq * D), h_out_1w(Hq * D), h_out_skv(Hq * D);
    for (auto& v : h_q) v = small_dist(rng);
    for (auto& v : h_kc) v = small_dist(rng);
    for (auto& v : h_vc) v = small_dist(rng);
    for (auto& v : h_gate) v = dist(rng);

    felsic::kernels::full_attn_decode_gqa_ref_f32(
        h_q.data(), h_kc.data(), h_vc.data(), h_gate.data(), h_ref.data(), kv_len, Hq, Hkv, D);

    const uint64_t scratch_n = felsic::kernels::full_attn_splitkv_scratch_floats(Hq, num_splits, D);
    float *d_q = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_g = nullptr, *d_sc = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, h_gate.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sc, scratch_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o, h_ref.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_full_attn_decode_gqa_f32(d_q, d_kc, d_vc, d_g, d_o, kv_len, Hq, Hkv, D) != 0) {
      cudaFree(d_q); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_g); cudaFree(d_sc); cudaFree(d_o);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_out_1w.data(), d_o, h_out_1w.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const float err_1w = max_abs_diff(h_out_1w, h_ref);
    const float ms_1w = measure_median_ms([&] {
      felsic::kernels::launch_full_attn_decode_gqa_f32(d_q, d_kc, d_vc, d_g, d_o, kv_len, Hq, Hkv, D);
    });

    if (felsic::kernels::launch_full_attn_decode_gqa_splitkv_f32(
            d_q, d_kc, d_vc, d_g, d_sc, d_o, kv_len, Hq, Hkv, D, num_splits) != 0) {
      cudaFree(d_q); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_g); cudaFree(d_sc); cudaFree(d_o);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_out_skv.data(), d_o, h_out_skv.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const float err_skv = max_abs_diff(h_out_skv, h_ref);
    const float ms_skv = measure_median_ms([&] {
      felsic::kernels::launch_full_attn_decode_gqa_splitkv_f32(
          d_q, d_kc, d_vc, d_g, d_sc, d_o, kv_len, Hq, Hkv, D, num_splits);
    });

    const double kv_bytes = static_cast<double>(2ULL * kv_len * Hkv * D * sizeof(float));
    std::cout << "  [FullAttn Decode 2K GQA-1blk]   max_err=" << std::scientific << std::setprecision(2) << err_1w
              << " | median=" << std::fixed << std::setprecision(4) << ms_1w << " ms | "
              << std::setprecision(1) << ((kv_bytes / (ms_1w * 1e-3)) / 1e9) << " GB/s\n";
    std::cout << "  [FullAttn Decode 2K SplitKVx32] max_err=" << std::scientific << std::setprecision(2) << err_skv
              << " | median=" << std::fixed << std::setprecision(4) << ms_skv << " ms | "
              << std::setprecision(1) << ((kv_bytes / (ms_skv * 1e-3)) / 1e9) << " GB/s\n";

    cudaFree(d_q); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_g); cudaFree(d_sc); cudaFree(d_o);
    if (err_1w > 1e-4f || err_skv > 1e-4f) return 1;
  }

  // ==========================================================================
  // 9. Issue #3: Full Attn Causal GQA Prefill (16Q/2KV, D=256, T=128, past=64)
  // ==========================================================================
  {
    constexpr uint32_t T = 128, past = 64, Hq = 16, Hkv = 2, D = 256;
    const uint32_t total_kv = T + past;
    std::vector<float> h_q(T * Hq * D), h_kc(total_kv * Hkv * D), h_vc(total_kv * Hkv * D);
    std::vector<float> h_gate(T * Hq * D), h_ref(T * Hq * D), h_out(T * Hq * D);
    for (auto& v : h_q) v = small_dist(rng);
    for (auto& v : h_kc) v = small_dist(rng);
    for (auto& v : h_vc) v = small_dist(rng);
    for (auto& v : h_gate) v = dist(rng);

    felsic::kernels::full_attn_prefill_gqa_ref_f32(
        h_q.data(), h_kc.data(), h_vc.data(), h_gate.data(), h_ref.data(), T, past, Hq, Hkv, D);

    float *d_q = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_g = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, h_gate.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o, h_out.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_full_attn_prefill_gqa_f32(
            d_q, d_kc, d_vc, d_g, d_o, T, past, Hq, Hkv, D) != 0) {
      cudaFree(d_q); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_g); cudaFree(d_o);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_o, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const float max_err = max_abs_diff(h_out, h_ref);
    const float ms = measure_median_ms([&] {
      felsic::kernels::launch_full_attn_prefill_gqa_f32(
          d_q, d_kc, d_vc, d_g, d_o, T, past, Hq, Hkv, D);
    });
    std::cout << "  [FullAttn Prefill T=128+64]     max_err=" << std::scientific << std::setprecision(2) << max_err
              << " | median=" << std::fixed << std::setprecision(4) << ms << " ms\n";

    cudaFree(d_q); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_g); cudaFree(d_o);
    if (max_err > 1e-4f) return 1;
  }

  // ==========================================================================
  // 10. Issue #3 Edge-Case & Boundary-Guard Parity Suite (Pre-PR Quality Gate)
  // ==========================================================================
  {
    // 10a. Full 262,144 max-context MRoPE [11,11,10] + in-place aliasing + non-zero DC offset (+5.0)
    constexpr uint32_t T = 8, Hq = 16, Hkv = 2, D = 256;
    felsic::kernels::MRoPEConfig cfg;
    std::vector<float> h_q(T * Hq * D), h_k(T * Hkv * D), h_qw(D), h_kw(D);
    for (auto& v : h_q) v = 5.0f + dist(rng);
    for (auto& v : h_k) v = -3.5f + dist(rng);
    for (auto& v : h_qw) v = small_dist(rng);
    for (auto& v : h_kw) v = small_dist(rng);
    std::vector<int32_t> h_pt = {262136, 262137, 262138, 262139, 262140, 262141, 262142, 262144};
    std::vector<int32_t> h_ph = {120000, 120001, 120002, 120003, 120004, 120005, 120006, 120007};
    std::vector<int32_t> h_pw = {50000, 50001, 50002, 50003, 50004, 50005, 50006, 50007};
    std::vector<float> h_qref = h_q, h_kref = h_k, h_qgpu(h_q.size()), h_kgpu(h_k.size());
    felsic::kernels::full_attn_qknorm_mrope_ref_f32(
        h_qref.data(), h_kref.data(), h_qw.data(), h_kw.data(),
        h_pt.data(), h_ph.data(), h_pw.data(), h_qref.data(), h_kref.data(), T, Hq, Hkv, cfg);

    float *d_q = nullptr, *d_k = nullptr, *d_qw = nullptr, *d_kw = nullptr;
    int32_t *d_pt = nullptr, *d_ph = nullptr, *d_pw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qw, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kw, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pt, T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ph, T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pw, T * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qw, h_qw.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kw, h_kw.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ph, h_ph.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pw, h_pw.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

    const int rc_alias = felsic::kernels::launch_full_attn_qknorm_mrope_f32(
        d_q, d_k, d_qw, d_kw, d_pt, d_ph, d_pw, d_q, d_k, T, Hq, Hkv, cfg);
    CUDA_CHECK(cudaMemcpy(h_qgpu.data(), d_q, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_kgpu.data(), d_k, h_k.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const float err_262k = (std::max)(max_abs_diff(h_qgpu, h_qref), max_abs_diff(h_kgpu, h_kref));
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_qw); cudaFree(d_kw);
    cudaFree(d_pt); cudaFree(d_ph); cudaFree(d_pw);
    std::cout << "  [Edge: MRoPE 262K+Alias+DC]     max_err=" << std::scientific << std::setprecision(2) << err_262k
              << " | " << ((rc_alias == 0 && err_262k <= 1e-5f) ? "PASS" : "FAIL") << "\n";
    if (rc_alias != 0 || err_262k > 1e-5f) return 1;

    // 10b. Generic QK-Norm+MRoPE fallback (odd D=77, R=20, GGUF offset=0, null pos_h/w, alias, DC) + R=0 NoPE
    {
      constexpr uint32_t gT = 5, gHq = 6, gHkv = 2, gD = 77;
      float err_gen_mrope = 0.0f;
      bool gen_mrope_ok = true;
      for (uint32_t test_rot : {20u, 0u}) {
        felsic::kernels::MRoPEConfig gcfg;
        gcfg.head_dim = gD;
        gcfg.rotary_dim = test_rot;
        gcfg.section_t = 4;
        gcfg.section_h = 3;
        gcfg.section_w = 3;
        gcfg.norm_weight_offset = (test_rot == 20u) ? 0.0f : 1.0f;
        std::vector<float> gq(gT * gHq * gD), gk(gT * gHkv * gD), gqw(gD), gkw(gD);
        for (auto& v : gq) v = 4.2f + dist(rng);
        for (auto& v : gk) v = -2.7f + dist(rng);
        for (auto& v : gqw) v = 0.8f + small_dist(rng);
        for (auto& v : gkw) v = 0.8f + small_dist(rng);
        std::vector<int32_t> gpt = {0, 17, 4096, 65537, 262144};
        std::vector<float> gq_ref = gq, gk_ref = gk, gq_gpu(gq.size()), gk_gpu(gk.size());
        felsic::kernels::full_attn_qknorm_mrope_ref_f32(
            gq_ref.data(), gk_ref.data(), gqw.data(), gkw.data(),
            gpt.data(), nullptr, nullptr, gq_ref.data(), gk_ref.data(), gT, gHq, gHkv, gcfg);
        float *dgq = nullptr, *dgk = nullptr, *dgqw = nullptr, *dgkw = nullptr;
        int32_t* dgpt = nullptr;
        CUDA_CHECK(cudaMalloc(&dgq, gq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dgk, gk.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dgqw, gD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dgkw, gD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dgpt, gT * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(dgq, gq.data(), gq.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dgk, gk.data(), gk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dgqw, gqw.data(), gD * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dgkw, gkw.data(), gD * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dgpt, gpt.data(), gT * sizeof(int32_t), cudaMemcpyHostToDevice));
        const int rc_gm = felsic::kernels::launch_full_attn_qknorm_mrope_f32(
            dgq, dgk, dgqw, dgkw, dgpt, nullptr, nullptr, dgq, dgk, gT, gHq, gHkv, gcfg);
        CUDA_CHECK(cudaMemcpy(gq_gpu.data(), dgq, gq.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gk_gpu.data(), dgk, gk.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const float e = (std::max)(max_abs_diff(gq_gpu, gq_ref), max_abs_diff(gk_gpu, gk_ref));
        err_gen_mrope = (std::max)(err_gen_mrope, e);
        if (rc_gm != 0 || e > 1e-5f) gen_mrope_ok = false;
        cudaFree(dgq); cudaFree(dgk); cudaFree(dgqw); cudaFree(dgkw); cudaFree(dgpt);
      }
      std::cout << "  [Edge: MRoPE Generic D=77,R=20/0] max_err=" << std::scientific << std::setprecision(2) << err_gen_mrope
                << " | " << (gen_mrope_ok ? "PASS" : "FAIL") << "\n";
      if (!gen_mrope_ok) return 1;
    }

    // 10c. Odd C=131, K=3 Conv1D Decode & Prefill (T=7) + Bias + Unaligned (+1 float) + state parity
    {
      constexpr uint32_t C_odd = 131, K_odd = 3, T_odd = 7;
      std::vector<float> cx(T_odd * C_odd), cst(C_odd * K_odd + 1), cw(C_odd * K_odd + 1), cb(C_odd);
      for (auto& v : cx) v = small_dist(rng);
      for (auto& v : cst) v = small_dist(rng);
      for (auto& v : cw) v = small_dist(rng);
      for (auto& v : cb) v = small_dist(rng);

      // Decode generic
      std::vector<float> cst_dec_ref(cst.begin() + 1, cst.end()), cy_dec_ref(C_odd), cy_dec_gpu(C_odd), cst_dec_gpu(cst.size());
      felsic::kernels::gdn_causal_conv1d_silu_decode_ref_f32(
          cx.data(), cst_dec_ref.data(), cw.data() + 1, cb.data(), cy_dec_ref.data(), C_odd, K_odd);
      // Prefill generic
      std::vector<float> cst_pre_ref(cst.begin() + 1, cst.end()), cy_pre_ref(T_odd * C_odd), cy_pre_gpu(T_odd * C_odd), cst_pre_gpu(cst.size());
      felsic::kernels::gdn_causal_conv1d_silu_prefill_ref_f32(
          cx.data(), cst_pre_ref.data(), cw.data() + 1, cb.data(), cy_pre_ref.data(), T_odd, C_odd, K_odd);

      float *dcx = nullptr, *dcst = nullptr, *dcw = nullptr, *dcb = nullptr, *dcy = nullptr;
      CUDA_CHECK(cudaMalloc(&dcx, cx.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dcst, cst.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dcw, cw.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dcb, cb.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dcy, cy_pre_gpu.size() * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(dcx, cx.data(), cx.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dcst, cst.data(), cst.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dcw, cw.data(), cw.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dcb, cb.data(), cb.size() * sizeof(float), cudaMemcpyHostToDevice));

      const int rc_conv_d = felsic::kernels::launch_gdn_causal_conv1d_silu_decode_f32(
          dcx, dcst + 1, dcw + 1, dcb, dcy, C_odd, K_odd);
      CUDA_CHECK(cudaMemcpy(cy_dec_gpu.data(), dcy, cy_dec_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(cst_dec_gpu.data(), dcst, cst_dec_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
      std::vector<float> cst_dec_slice(cst_dec_gpu.begin() + 1, cst_dec_gpu.end());

      CUDA_CHECK(cudaMemcpy(dcst, cst.data(), cst.size() * sizeof(float), cudaMemcpyHostToDevice));
      const int rc_conv_p = felsic::kernels::launch_gdn_causal_conv1d_silu_prefill_f32(
          dcx, dcst + 1, dcw + 1, dcb, dcy, T_odd, C_odd, K_odd);
      CUDA_CHECK(cudaMemcpy(cy_pre_gpu.data(), dcy, cy_pre_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(cst_pre_gpu.data(), dcst, cst_pre_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
      std::vector<float> cst_pre_slice(cst_pre_gpu.begin() + 1, cst_pre_gpu.end());

      const float err_conv_odd = (std::max)(
          (std::max)(max_abs_diff(cy_dec_gpu, cy_dec_ref), max_abs_diff(cst_dec_slice, cst_dec_ref)),
          (std::max)(max_abs_diff(cy_pre_gpu, cy_pre_ref), max_abs_diff(cst_pre_slice, cst_pre_ref)));
      cudaFree(dcx); cudaFree(dcst); cudaFree(dcw); cudaFree(dcb); cudaFree(dcy);
      std::cout << "  [Edge: GDN Conv1D Odd C=131 D+P] max_err=" << std::scientific << std::setprecision(2) << err_conv_odd
                << " | " << ((rc_conv_d == 0 && rc_conv_p == 0 && err_conv_odd <= 1e-5f) ? "PASS" : "FAIL") << "\n";
      if (rc_conv_d != 0 || rc_conv_p != 0 || err_conv_odd > 1e-5f) return 1;
    }

    // 10d. GDN Tail-warp odd Dv=49: BOTH dk128 fast path (use_qk_l2norm=false) AND generic Dk=96 unaligned (+state parity)
    {
      float max_gdn_edge_err = 0.0f;
      bool gdn_edge_ok = true;
      for (int mode = 0; mode < 2; ++mode) {
        const uint32_t Hk = 2, Hv = 4, Dk = (mode == 0) ? 128u : 96u, Dv = 49u;
        const size_t pad = (mode == 0) ? 0u : 1u;
        const bool l2norm = (mode != 0);
        std::vector<float> u_q(Hk * Dk + pad), u_k(Hk * Dk + pad), u_v(Hv * Dv), u_a(Hv), u_b(Hv), u_alog(Hv), u_dt(Hv);
        std::vector<float> u_st_ref(Hv * Dk * Dv), u_st_gpu(Hv * Dk * Dv), u_out_ref(Hv * Dv), u_out_gpu(Hv * Dv);
        for (auto& v : u_q) v = (l2norm ? 2.0f : 0.0f) + small_dist(rng);
        for (auto& v : u_k) v = (l2norm ? -1.5f : 0.0f) + small_dist(rng);
        for (auto& v : u_v) v = small_dist(rng);
        for (auto& v : u_a) v = small_dist(rng);
        for (auto& v : u_b) v = small_dist(rng);
        for (auto& v : u_alog) v = -1.2f;
        for (auto& v : u_dt) v = 0.1f;
        for (auto& v : u_st_ref) v = small_dist(rng) * 0.2f;
        std::vector<float> u_st_init = u_st_ref;
        felsic::kernels::gdn_decode_step_ref_f32(
            u_q.data() + pad, u_k.data() + pad, u_v.data(), u_a.data(), u_b.data(),
            u_alog.data(), u_dt.data(), u_st_ref.data(), u_out_ref.data(), Hk, Hv, Dk, Dv, l2norm, 1e-6f);

        float *dq = nullptr, *dk = nullptr, *dv = nullptr, *da = nullptr, *db = nullptr;
        float *dal = nullptr, *ddt = nullptr, *dst = nullptr, *dout = nullptr;
        CUDA_CHECK(cudaMalloc(&dq, u_q.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dk, u_k.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dv, u_v.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&da, Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&db, Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dal, Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ddt, Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dst, u_st_init.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dout, u_out_gpu.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dq, u_q.data(), u_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dk, u_k.data(), u_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv, u_v.data(), u_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(da, u_a.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, u_b.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dal, u_alog.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ddt, u_dt.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dst, u_st_init.data(), u_st_init.size() * sizeof(float), cudaMemcpyHostToDevice));
        const int rc_gdn_odd = felsic::kernels::launch_gdn_decode_step_f32(
            dq + pad, dk + pad, dv, da, db, dal, ddt, dst, dout, Hk, Hv, Dk, Dv, l2norm, 1e-6f);
        CUDA_CHECK(cudaMemcpy(u_out_gpu.data(), dout, u_out_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(u_st_gpu.data(), dst, u_st_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const float e = (std::max)(max_abs_diff(u_out_gpu, u_out_ref), max_abs_diff(u_st_gpu, u_st_ref));
        max_gdn_edge_err = (std::max)(max_gdn_edge_err, e);
        if (rc_gdn_odd != 0 || e > 1e-4f) gdn_edge_ok = false;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(da); cudaFree(db);
        cudaFree(dal); cudaFree(ddt); cudaFree(dst); cudaFree(dout);
      }
      std::cout << "  [Edge: GDN Dv=49 dk128+Generic] max_err=" << std::scientific << std::setprecision(2) << max_gdn_edge_err
                << " | " << (gdn_edge_ok ? "PASS" : "FAIL") << "\n";
      if (!gdn_edge_ok) return 1;
    }

    // 10e. Odd dim=77 + non-zero DC mean (+4.0) + unaligned GDN RMSNormGated
    constexpr uint32_t nr = 19, nd = 77;
    std::vector<float> nx(nr * nd + 1), nz(nr * nd + 1), nw(nd + 1), ny_ref(nr * nd), ny_gpu(nr * nd + 1);
    for (auto& v : nx) v = 4.0f + dist(rng);
    for (auto& v : nz) v = dist(rng);
    for (auto& v : nw) v = 0.7f + small_dist(rng);
    felsic::kernels::gdn_rms_norm_gated_ref_f32(nx.data() + 1, nz.data() + 1, nw.data() + 1, ny_ref.data(), nr, nd);
    float *dnx = nullptr, *dnz = nullptr, *dnw = nullptr, *dny = nullptr;
    CUDA_CHECK(cudaMalloc(&dnx, nx.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dnz, nz.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dnw, nw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dny, ny_gpu.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dnx, nx.data(), nx.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dnz, nz.data(), nz.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dnw, nw.data(), nw.size() * sizeof(float), cudaMemcpyHostToDevice));
    const int rc_ng = felsic::kernels::launch_gdn_rms_norm_gated_f32(dnx + 1, dnz + 1, dnw + 1, dny + 1, nr, nd);
    CUDA_CHECK(cudaMemcpy(ny_gpu.data(), dny, ny_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> ny_sliced(ny_gpu.begin() + 1, ny_gpu.end());
    const float err_ng_odd = max_abs_diff(ny_sliced, ny_ref);
    cudaFree(dnx); cudaFree(dnz); cudaFree(dnw); cudaFree(dny);
    std::cout << "  [Edge: RMSNormGated Odd 19x77]  max_err=" << std::scientific << std::setprecision(2) << err_ng_odd
              << " | " << ((rc_ng == 0 && err_ng_odd <= 1e-4f) ? "PASS" : "FAIL") << "\n";
    if (rc_ng != 0 || err_ng_odd > 1e-4f) return 1;

    // 10f. Generic FullAttn fallback (odd D=45, Hq=6, Hkv=2, decode + causal prefill, gated & null gate)
    {
      constexpr uint32_t gT = 9, gPast = 7, gTot = gT + gPast, gHq = 6, gHkv = 2, gD = 45;
      std::vector<float> aq(gT * gHq * gD), akc(gTot * gHkv * gD), avc(gTot * gHkv * gD), ag(gT * gHq * gD);
      std::vector<float> ad_ref(gHq * gD), ad_gpu(gHq * gD), ap_ref(gT * gHq * gD), ap_gpu(gT * gHq * gD);
      for (auto& v : aq) v = small_dist(rng);
      for (auto& v : akc) v = small_dist(rng);
      for (auto& v : avc) v = small_dist(rng);
      for (auto& v : ag) v = dist(rng);

      felsic::kernels::full_attn_decode_gqa_ref_f32(aq.data(), akc.data(), avc.data(), ag.data(), ad_ref.data(), gTot, gHq, gHkv, gD);
      felsic::kernels::full_attn_prefill_gqa_ref_f32(aq.data(), akc.data(), avc.data(), nullptr, ap_ref.data(), gT, gPast, gHq, gHkv, gD);

      float *daq = nullptr, *dakc = nullptr, *davc = nullptr, *dag = nullptr, *dao = nullptr;
      CUDA_CHECK(cudaMalloc(&daq, aq.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dakc, akc.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&davc, avc.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dag, ag.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dao, ap_gpu.size() * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(daq, aq.data(), aq.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dakc, akc.data(), akc.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(davc, avc.data(), avc.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dag, ag.data(), ag.size() * sizeof(float), cudaMemcpyHostToDevice));

      const int rc_gd = felsic::kernels::launch_full_attn_decode_gqa_f32(daq, dakc, davc, dag, dao, gTot, gHq, gHkv, gD);
      CUDA_CHECK(cudaMemcpy(ad_gpu.data(), dao, ad_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const int rc_gp = felsic::kernels::launch_full_attn_prefill_gqa_f32(daq, dakc, davc, nullptr, dao, gT, gPast, gHq, gHkv, gD);
      CUDA_CHECK(cudaMemcpy(ap_gpu.data(), dao, ap_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const float err_attn_gen = (std::max)(max_abs_diff(ad_gpu, ad_ref), max_abs_diff(ap_gpu, ap_ref));
      cudaFree(daq); cudaFree(dakc); cudaFree(davc); cudaFree(dag); cudaFree(dao);
      std::cout << "  [Edge: FullAttn Generic D=45]   max_err=" << std::scientific << std::setprecision(2) << err_attn_gen
                << " | " << ((rc_gd == 0 && rc_gp == 0 && err_attn_gen <= 1e-4f) ? "PASS" : "FAIL") << "\n";
      if (rc_gd != 0 || rc_gp != 0 || err_attn_gen > 1e-4f) return 1;
    }

    // 10g. Split-KV edge cases: kv_len=1 (null scratch & gate), kv_len=5 (empty tail split), and unaligned scratch (+1 float) fallback
    float max_skv_edge_err = 0.0f;
    bool skv_edge_ok = true;
    for (int sc_case = 0; sc_case < 3; ++sc_case) {
      const uint32_t edge_kv = (sc_case == 0) ? 1u : ((sc_case == 1) ? 5u : 17u);
      const bool unalign_scratch = (sc_case == 2);
      std::vector<float> eq(Hq * D), ekc(edge_kv * Hkv * D), evc(edge_kv * Hkv * D), eref(Hq * D), eout(Hq * D);
      for (auto& v : eq) v = small_dist(rng);
      for (auto& v : ekc) v = small_dist(rng);
      for (auto& v : evc) v = small_dist(rng);
      felsic::kernels::full_attn_decode_gqa_ref_f32(eq.data(), ekc.data(), evc.data(), nullptr, eref.data(), edge_kv, Hq, Hkv, D);
      float *deq = nullptr, *dek = nullptr, *dev = nullptr, *dsc = nullptr, *deo = nullptr;
      CUDA_CHECK(cudaMalloc(&deq, eq.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dek, ekc.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dev, evc.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&deo, eout.size() * sizeof(float)));
      if (edge_kv > 1u) {
        const size_t sc_elems = static_cast<size_t>(felsic::kernels::full_attn_splitkv_scratch_floats(Hq, 4u, D)) + (unalign_scratch ? 1u : 0u);
        CUDA_CHECK(cudaMalloc(&dsc, sc_elems * sizeof(float)));
      }
      CUDA_CHECK(cudaMemcpy(deq, eq.data(), eq.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dek, ekc.data(), ekc.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dev, evc.data(), evc.size() * sizeof(float), cudaMemcpyHostToDevice));
      float* scratch_arg = dsc ? (dsc + (unalign_scratch ? 1u : 0u)) : nullptr;
      const int rc_e = felsic::kernels::launch_full_attn_decode_gqa_splitkv_f32(
          deq, dek, dev, nullptr, scratch_arg, deo, edge_kv, Hq, Hkv, D, 4u);
      CUDA_CHECK(cudaMemcpy(eout.data(), deo, eout.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const float eerr = max_abs_diff(eout, eref);
      max_skv_edge_err = (std::max)(max_skv_edge_err, eerr);
      if (rc_e != 0 || eerr > 1e-4f) skv_edge_ok = false;
      cudaFree(deq); cudaFree(dek); cudaFree(dev); cudaFree(deo);
      if (dsc) cudaFree(dsc);
    }
    std::cout << "  [Edge: SplitKV kv=1,5+Unalign]  max_err=" << std::scientific << std::setprecision(2) << max_skv_edge_err
              << " | " << (skv_edge_ok ? "PASS" : "FAIL") << "\n";
    if (!skv_edge_ok) return 1;

    // 10h. Boundary guards: non-null dummy pointers so parameter validation is exercised directly (must return cudaErrorInvalidValue)
    float dummy_f = 0.0f;
    int32_t dummy_i = 0;
    const int kInv = static_cast<int>(cudaErrorInvalidValue);
    felsic::kernels::MRoPEConfig bad_theta;
    bad_theta.rope_theta = -1.0f;
    felsic::kernels::MRoPEConfig nan_theta;
    nan_theta.rope_theta = std::numeric_limits<float>::quiet_NaN();
    felsic::kernels::MRoPEConfig inf_theta;
    inf_theta.rope_theta = std::numeric_limits<float>::infinity();
    felsic::kernels::MRoPEConfig odd_rot;
    odd_rot.rotary_dim = 63u;
    felsic::kernels::MRoPEConfig big_rot;
    big_rot.rotary_dim = 300u;

    // Also verify CPU prefill oracles do not crash or do null pointer arithmetic when seq_len >= 2 with nullptr
    felsic::kernels::gdn_prefill_ref_f32(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 4, 16, 32, 128, 128);
    felsic::kernels::full_attn_prefill_gqa_ref_f32(nullptr, nullptr, nullptr, nullptr, nullptr, 4, 0, 16, 2, 256);
    felsic::kernels::full_attn_decode_gqa_ref_f32(&dummy_f, &dummy_f, &dummy_f, nullptr, &dummy_f, 4, 16, 2, 0);

    const bool guards_ok =
        (felsic::kernels::launch_gdn_decode_step_f32(nullptr, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, 16, 32, 128, 128) == kInv) &&
        (felsic::kernels::launch_gdn_decode_step_f32(&dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, 3, 5, 128, 128) == kInv) &&
        (felsic::kernels::launch_gdn_decode_step_f32(&dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, 16, 32, 128, 128, true, -1e-6f) == kInv) &&
        (felsic::kernels::launch_gdn_prefill_f32(&dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_f, 4, 16, 32, 128, 128, true, std::numeric_limits<float>::quiet_NaN()) == kInv) &&
        (felsic::kernels::launch_gdn_causal_conv1d_silu_decode_f32(&dummy_f, &dummy_f, &dummy_f, nullptr, &dummy_f, 128, 0) == kInv) &&
        (felsic::kernels::launch_gdn_rms_norm_gated_f32(&dummy_f, &dummy_f, &dummy_f, &dummy_f, 8, 128, -1e-5f) == kInv) &&
        (felsic::kernels::launch_full_attn_qknorm_mrope_f32(&dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_i, nullptr, nullptr, &dummy_f, &dummy_f, 1, 16, 2, bad_theta) == kInv) &&
        (felsic::kernels::launch_full_attn_qknorm_mrope_f32(&dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_i, nullptr, nullptr, &dummy_f, &dummy_f, 1, 16, 2, nan_theta) == kInv) &&
        (felsic::kernels::launch_full_attn_qknorm_mrope_f32(&dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_i, nullptr, nullptr, &dummy_f, &dummy_f, 1, 16, 2, inf_theta) == kInv) &&
        (felsic::kernels::launch_full_attn_qknorm_mrope_f32(&dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_i, nullptr, nullptr, &dummy_f, &dummy_f, 1, 16, 2, odd_rot) == kInv) &&
        (felsic::kernels::launch_full_attn_qknorm_mrope_f32(&dummy_f, &dummy_f, &dummy_f, &dummy_f, &dummy_i, nullptr, nullptr, &dummy_f, &dummy_f, 1, 16, 2, big_rot) == kInv) &&
        (felsic::kernels::launch_full_attn_decode_gqa_f32(&dummy_f, &dummy_f, &dummy_f, nullptr, &dummy_f, 0, 16, 2, 256) == kInv) &&
        (felsic::kernels::launch_full_attn_decode_gqa_f32(&dummy_f, &dummy_f, &dummy_f, nullptr, &dummy_f, 8, 5, 2, 256) == kInv) &&
        (felsic::kernels::launch_full_attn_prefill_gqa_f32(&dummy_f, &dummy_f, &dummy_f, nullptr, &dummy_f, 0, 0, 16, 2, 256) == kInv);
    std::cout << "  [Edge: Boundary Guards]         " << (guards_ok ? "PASS" : "FAIL") << "\n";
    if (!guards_ok) return 1;

    // 10i. Independent literal HF Qwen3_5MoeTextRotaryEmbedding [11,11,10] interleaved MRoPE oracle
    // Hand-encoded 32-pair axis table (0=T x11, 1=H x11, 2=W x10) checked directly against GPU output
    // without calling mrope_interleaved_axis() or full_attn_qknorm_mrope_ref_f32().
    {
      static constexpr int kHfAxis32[32] = {
          0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0,
          1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1
      };
      constexpr uint32_t mD = 256u, mR = 64u;
      const int32_t pt = 10000, ph = 700, pw = 2300;
      std::vector<float> mq(mD), mk(mD), mw(mD, 0.0f), mq_gpu(mD), mk_gpu(mD), mq_ref(mD), mk_ref(mD);
      for (uint32_t d = 0; d < mD; ++d) {
        mq[d] = (d < mR) ? (1.0f + 0.05f * static_cast<float>(d)) : 0.25f;
        mk[d] = (d < mR) ? (-0.8f + 0.03f * static_cast<float>(d)) : -0.5f;
      }
      felsic::kernels::MRoPEConfig mcfg;
      mcfg.head_dim = mD;
      mcfg.rotary_dim = mR;
      mcfg.section_t = 11u;
      mcfg.section_h = 11u;
      mcfg.section_w = 10u;
      mcfg.rope_theta = 10000000.0f;
      mcfg.rms_norm_eps = 1e-6f;
      mcfg.norm_weight_offset = 1.0f;

      float *dmq = nullptr, *dmk = nullptr, *dmw = nullptr, *dmqo = nullptr, *dmko = nullptr;
      int32_t *dpt = nullptr, *dph = nullptr, *dpw = nullptr;
      CUDA_CHECK(cudaMalloc(&dmq, mD * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dmk, mD * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dmw, mD * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dmqo, mD * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dmko, mD * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dpt, sizeof(int32_t)));
      CUDA_CHECK(cudaMalloc(&dph, sizeof(int32_t)));
      CUDA_CHECK(cudaMalloc(&dpw, sizeof(int32_t)));
      CUDA_CHECK(cudaMemcpy(dmq, mq.data(), mD * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dmk, mk.data(), mD * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dmw, mw.data(), mD * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dpt, &pt, sizeof(int32_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dph, &ph, sizeof(int32_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dpw, &pw, sizeof(int32_t), cudaMemcpyHostToDevice));
      const int rc_mrope_ind = felsic::kernels::launch_full_attn_qknorm_mrope_f32(
          dmq, dmk, dmw, dmw, dpt, dph, dpw, dmqo, dmko, 1u, 1u, 1u, mcfg);
      CUDA_CHECK(cudaMemcpy(mq_gpu.data(), dmqo, mD * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(mk_gpu.data(), dmko, mD * sizeof(float), cudaMemcpyDeviceToHost));
      cudaFree(dmq); cudaFree(dmk); cudaFree(dmw); cudaFree(dmqo); cudaFree(dmko);
      cudaFree(dpt); cudaFree(dph); cudaFree(dpw);

      double ss_q = 0.0, ss_k = 0.0;
      for (uint32_t d = 0; d < mD; ++d) {
        ss_q += static_cast<double>(mq[d]) * mq[d];
        ss_k += static_cast<double>(mk[d]) * mk[d];
      }
      const double inv_q = 1.0 / std::sqrt(ss_q / mD + mcfg.rms_norm_eps);
      const double inv_k = 1.0 / std::sqrt(ss_k / mD + mcfg.rms_norm_eps);
      const int32_t pos_by_axis[3] = {pt, ph, pw};
      for (uint32_t p = 0; p < 32u; ++p) {
        const double inv_freq = std::pow(10000000.0, -2.0 * static_cast<double>(p) / 64.0);
        const double ang = static_cast<double>(pos_by_axis[kHfAxis32[p]]) * inv_freq;
        const double c = std::cos(ang), s = std::sin(ang);
        const double q0 = mq[p] * inv_q, q1 = mq[p + 32u] * inv_q;
        const double k0 = mk[p] * inv_k, k1 = mk[p + 32u] * inv_k;
        mq_ref[p] = static_cast<float>(q0 * c - q1 * s);
        mq_ref[p + 32u] = static_cast<float>(q1 * c + q0 * s);
        mk_ref[p] = static_cast<float>(k0 * c - k1 * s);
        mk_ref[p + 32u] = static_cast<float>(k1 * c + k0 * s);
      }
      for (uint32_t d = mR; d < mD; ++d) {
        mq_ref[d] = static_cast<float>(mq[d] * inv_q);
        mk_ref[d] = static_cast<float>(mk[d] * inv_k);
      }
      const float max_mrope_ind_err = (std::max)(max_abs_diff(mq_gpu, mq_ref), max_abs_diff(mk_gpu, mk_ref));
      std::cout << "  [Edge: MRoPE Indep Table 32p]   max_err=" << std::scientific << std::setprecision(2)
                << max_mrope_ind_err << " | "
                << ((rc_mrope_ind == 0 && max_mrope_ind_err <= 1e-5f) ? "PASS" : "FAIL") << "\n";
      if (rc_mrope_ind != 0 || max_mrope_ind_err > 1e-5f) return 1;
    }

    // 10j. Fast-path dimension +1-float unaligned pointer tests (verifies is_aligned_16 alone forces safe fallback)
    {
      float max_unalign_err = 0.0f;
      bool unalign_ok = true;

      // Conv1D K=4, C=128 (exact fast-path dims, +1 float unaligned)
      {
        constexpr uint32_t uC = 128u, uK = 4u;
        std::vector<float> ux(uC + 1), ust(uC * uK + 1), uw(uC * uK + 1), uy_ref(uC), uy_gpu(uC + 1);
        for (auto& v : ux) v = small_dist(rng);
        for (auto& v : ust) v = small_dist(rng);
        for (auto& v : uw) v = small_dist(rng);
        std::vector<float> ust_ref(ust.begin() + 1, ust.end());
        felsic::kernels::gdn_causal_conv1d_silu_decode_ref_f32(
            ux.data() + 1, ust_ref.data(), uw.data() + 1, nullptr, uy_ref.data(), uC, uK);
        float *dx = nullptr, *ds = nullptr, *dw = nullptr, *dy = nullptr;
        CUDA_CHECK(cudaMalloc(&dx, ux.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ds, ust.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dw, uw.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dy, uy_gpu.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dx, ux.data(), ux.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds, ust.data(), ust.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw, uw.data(), uw.size() * sizeof(float), cudaMemcpyHostToDevice));
        const int rc = felsic::kernels::launch_gdn_causal_conv1d_silu_decode_f32(
            dx + 1, ds + 1, dw + 1, nullptr, dy + 1, uC, uK);
        CUDA_CHECK(cudaMemcpy(uy_gpu.data(), dy, uy_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> uy_sl(uy_gpu.begin() + 1, uy_gpu.end());
        const float e = max_abs_diff(uy_sl, uy_ref);
        max_unalign_err = (std::max)(max_unalign_err, e);
        if (rc != 0 || e > 1e-5f) unalign_ok = false;
        cudaFree(dx); cudaFree(ds); cudaFree(dw); cudaFree(dy);
      }

      // GDN decode Dk=128, Dv=64 (exact fast-path dims, +1 float unaligned on q/k/state)
      {
        constexpr uint32_t uHk = 2u, uHv = 4u, uDk = 128u, uDv = 64u;
        std::vector<float> uq(uHk * uDk + 1), uk(uHk * uDk + 1), uv(uHv * uDv + 1);
        std::vector<float> ua(uHv), ub(uHv), ual(uHv, -1.0f), udt(uHv, 0.1f);
        std::vector<float> ust(uHv * uDk * uDv + 1), uo_ref(uHv * uDv), uo_gpu(uHv * uDv + 1);
        for (auto& v : uq) v = small_dist(rng);
        for (auto& v : uk) v = small_dist(rng);
        for (auto& v : uv) v = small_dist(rng);
        for (auto& v : ua) v = small_dist(rng);
        for (auto& v : ub) v = small_dist(rng);
        for (auto& v : ust) v = small_dist(rng) * 0.1f;
        std::vector<float> ust_ref(ust.begin() + 1, ust.end());
        felsic::kernels::gdn_decode_step_ref_f32(
            uq.data() + 1, uk.data() + 1, uv.data() + 1, ua.data(), ub.data(),
            ual.data(), udt.data(), ust_ref.data(), uo_ref.data(), uHk, uHv, uDk, uDv);
        float *dq = nullptr, *dk = nullptr, *dv = nullptr, *da = nullptr, *db = nullptr;
        float *dal = nullptr, *ddt = nullptr, *dst = nullptr, *dout = nullptr;
        CUDA_CHECK(cudaMalloc(&dq, uq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dk, uk.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dv, uv.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&da, uHv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&db, uHv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dal, uHv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ddt, uHv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dst, ust.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dout, uo_gpu.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dq, uq.data(), uq.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dk, uk.data(), uk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv, uv.data(), uv.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(da, ua.data(), uHv * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, ub.data(), uHv * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dal, ual.data(), uHv * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ddt, udt.data(), uHv * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dst, ust.data(), ust.size() * sizeof(float), cudaMemcpyHostToDevice));
        const int rc = felsic::kernels::launch_gdn_decode_step_f32(
            dq + 1, dk + 1, dv + 1, da, db, dal, ddt, dst + 1, dout + 1, uHk, uHv, uDk, uDv);
        CUDA_CHECK(cudaMemcpy(uo_gpu.data(), dout, uo_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> uo_sl(uo_gpu.begin() + 1, uo_gpu.end());
        const float e = max_abs_diff(uo_sl, uo_ref);
        max_unalign_err = (std::max)(max_unalign_err, e);
        if (rc != 0 || e > 1e-4f) unalign_ok = false;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(da); cudaFree(db);
        cudaFree(dal); cudaFree(ddt); cudaFree(dst); cudaFree(dout);
      }

      // RMSNormGated dim=128 + FullAttn decode D=256 (exact fast-path dims, +1 float unaligned)
      {
        constexpr uint32_t uR = 8u, uDim = 128u;
        std::vector<float> ux(uR * uDim + 1), uz(uR * uDim + 1), uw(uDim + 1), uy_ref(uR * uDim), uy_gpu(uR * uDim + 1);
        for (auto& v : ux) v = 2.0f + small_dist(rng);
        for (auto& v : uz) v = small_dist(rng);
        for (auto& v : uw) v = 0.8f + small_dist(rng);
        felsic::kernels::gdn_rms_norm_gated_ref_f32(ux.data() + 1, uz.data() + 1, uw.data() + 1, uy_ref.data(), uR, uDim);
        float *dx = nullptr, *dz = nullptr, *dw = nullptr, *dy = nullptr;
        CUDA_CHECK(cudaMalloc(&dx, ux.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dz, uz.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dw, uw.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dy, uy_gpu.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dx, ux.data(), ux.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dz, uz.data(), uz.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw, uw.data(), uw.size() * sizeof(float), cudaMemcpyHostToDevice));
        const int rc = felsic::kernels::launch_gdn_rms_norm_gated_f32(dx + 1, dz + 1, dw + 1, dy + 1, uR, uDim);
        CUDA_CHECK(cudaMemcpy(uy_gpu.data(), dy, uy_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> uy_sl(uy_gpu.begin() + 1, uy_gpu.end());
        const float e = max_abs_diff(uy_sl, uy_ref);
        max_unalign_err = (std::max)(max_unalign_err, e);
        if (rc != 0 || e > 1e-4f) unalign_ok = false;
        cudaFree(dx); cudaFree(dz); cudaFree(dw); cudaFree(dy);
      }
      {
        constexpr uint32_t uKv = 12u, uHq = 4u, uHkv = 2u, uD = 256u;
        std::vector<float> uq(uHq * uD + 1), uk(uKv * uHkv * uD + 1), uv(uKv * uHkv * uD + 1);
        std::vector<float> uo_ref(uHq * uD), uo_gpu(uHq * uD + 1);
        for (auto& v : uq) v = small_dist(rng);
        for (auto& v : uk) v = small_dist(rng);
        for (auto& v : uv) v = small_dist(rng);
        felsic::kernels::full_attn_decode_gqa_ref_f32(uq.data() + 1, uk.data() + 1, uv.data() + 1, nullptr, uo_ref.data(), uKv, uHq, uHkv, uD);
        float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        CUDA_CHECK(cudaMalloc(&dq, uq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dk, uk.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dv, uv.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dout, uo_gpu.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dq, uq.data(), uq.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dk, uk.data(), uk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv, uv.data(), uv.size() * sizeof(float), cudaMemcpyHostToDevice));
        const int rc = felsic::kernels::launch_full_attn_decode_gqa_f32(
            dq + 1, dk + 1, dv + 1, nullptr, dout + 1, uKv, uHq, uHkv, uD);
        CUDA_CHECK(cudaMemcpy(uo_gpu.data(), dout, uo_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> uo_sl(uo_gpu.begin() + 1, uo_gpu.end());
        const float e = max_abs_diff(uo_sl, uo_ref);
        max_unalign_err = (std::max)(max_unalign_err, e);
        if (rc != 0 || e > 1e-4f) unalign_ok = false;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
      }
      std::cout << "  [Edge: Unaligned Fast-Dims +1f] max_err=" << std::scientific << std::setprecision(2)
                << max_unalign_err << " | " << (unalign_ok ? "PASS" : "FAIL") << "\n";
      if (!unalign_ok) return 1;
    }

    // 10e. Qwen4 zero-stack RoPE + GQA decode parity (host pos + device d_pos, 16Q/2KV, D=256, R=64)
    {
      constexpr uint32_t kHq = 16u, kHkv = 2u, kD = 256u, kMaxSeq = 16u, kPos = 5u;
      constexpr float kTheta = 10000000.0f, kEps = 1e-6f;
      std::vector<float> h_qgate(kHq * 2u * kD), h_k(kHkv * kD), h_v(kHkv * kD);
      std::vector<float> h_qn(kD), h_kn(kD);
      std::vector<float> h_kc_init(kMaxSeq * kHkv * kD), h_vc_init(kMaxSeq * kHkv * kD);
      for (auto& v : h_qgate) v = small_dist(rng);
      for (auto& v : h_k) v = small_dist(rng);
      for (auto& v : h_v) v = small_dist(rng);
      for (auto& v : h_qn) v = 0.7f + small_dist(rng);
      for (auto& v : h_kn) v = 0.7f + small_dist(rng);
      for (auto& v : h_kc_init) v = small_dist(rng);
      for (auto& v : h_vc_init) v = small_dist(rng);

      // CPU FP64-accumulated golden oracle for qwen4_attn_step at pos=5
      std::vector<float> h_kc_ref = h_kc_init, h_vc_ref = h_vc_init, h_out_ref(kHq * kD, 0.0f);
      std::vector<double> invf(32);
      for (uint32_t j = 0; j < 32u; ++j) {
        invf[j] = std::pow(static_cast<double>(kTheta), -2.0 * static_cast<double>(j) / 64.0);
      }
      for (uint32_t kh = 0; kh < kHkv; ++kh) {
        double ss = 0.0;
        for (uint32_t d = 0; d < kD; ++d) ss += static_cast<double>(h_k[kh * kD + d]) * h_k[kh * kD + d];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / kD) + kEps);
        std::vector<float> knorm(kD);
        for (uint32_t d = 0; d < kD; ++d) knorm[d] = h_k[kh * kD + d] * inv * h_kn[d];
        const size_t dst = static_cast<size_t>(kPos) * kHkv * kD + kh * kD;
        for (uint32_t d = 0; d < kD; ++d) {
          h_kc_ref[dst + d] = knorm[d];
          h_vc_ref[dst + d] = h_v[kh * kD + d];
        }
        for (uint32_t i = 0; i < 32u; ++i) {
          const double ang = static_cast<double>(kPos) * invf[i];
          const float c = static_cast<float>(std::cos(ang)), s = static_cast<float>(std::sin(ang));
          h_kc_ref[dst + i] = knorm[i] * c - knorm[i + 32u] * s;
          h_kc_ref[dst + i + 32u] = knorm[i] * s + knorm[i + 32u] * c;
        }
      }
      for (uint32_t qh = 0; qh < kHq; ++qh) {
        const uint32_t kh = qh / 8u;
        const float* hb = h_qgate.data() + static_cast<size_t>(qh) * 512u;
        double ss = 0.0;
        for (uint32_t d = 0; d < kD; ++d) ss += static_cast<double>(hb[d]) * hb[d];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / kD) + kEps);
        std::vector<float> qn(kD), qr(kD);
        for (uint32_t d = 0; d < kD; ++d) qn[d] = qr[d] = hb[d] * inv * h_qn[d];
        for (uint32_t i = 0; i < 32u; ++i) {
          const double ang = static_cast<double>(kPos) * invf[i];
          const float c = static_cast<float>(std::cos(ang)), s = static_cast<float>(std::sin(ang));
          qr[i] = qn[i] * c - qn[i + 32u] * s;
          qr[i + 32u] = qn[i] * s + qn[i + 32u] * c;
        }
        std::vector<double> sc(kPos + 1u);
        double max_s = -1e300;
        for (uint32_t t = 0; t <= kPos; ++t) {
          double dot = 0.0;
          const size_t base = static_cast<size_t>(t) * 512u + kh * kD;
          for (uint32_t d = 0; d < kD; ++d) dot += static_cast<double>(qr[d]) * h_kc_ref[base + d];
          sc[t] = dot * 0.0625;
          if (sc[t] > max_s) max_s = sc[t];
        }
        double sum_e = 0.0;
        for (uint32_t t = 0; t <= kPos; ++t) { sc[t] = std::exp(sc[t] - max_s); sum_e += sc[t]; }
        for (uint32_t d = 0; d < kD; ++d) {
          double acc = 0.0;
          for (uint32_t t = 0; t <= kPos; ++t) acc += (sc[t] / sum_e) * h_vc_ref[static_cast<size_t>(t) * 512u + kh * kD + d];
          const float g = 1.0f / (1.0f + std::exp(-hb[kD + d]));
          h_out_ref[qh * kD + d] = static_cast<float>(acc) * g;
        }
      }

      float *dqg = nullptr, *dk = nullptr, *dv = nullptr, *dqn = nullptr, *dkn = nullptr;
      float *dkc = nullptr, *dvc = nullptr, *dout = nullptr;
      uint32_t* dpos = nullptr;
      CUDA_CHECK(cudaMalloc(&dqg, h_qgate.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dk, h_k.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dv, h_v.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dqn, kD * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dkn, kD * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dkc, h_kc_init.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dvc, h_vc_init.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dout, h_out_ref.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dpos, sizeof(uint32_t)));
      CUDA_CHECK(cudaMemcpy(dqg, h_qgate.data(), h_qgate.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dk, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dv, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dqn, h_qn.data(), kD * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dkn, h_kn.data(), kD * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dkc, h_kc_init.data(), h_kc_init.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dvc, h_vc_init.data(), h_vc_init.size() * sizeof(float), cudaMemcpyHostToDevice));
      const uint32_t h_pos = kPos;
      CUDA_CHECK(cudaMemcpy(dpos, &h_pos, sizeof(uint32_t), cudaMemcpyHostToDevice));

      std::vector<float> h_out_host(kHq * kD), h_out_dpos(kHq * kD), h_kc_pos(kHkv * kD);
      const int rc_h = felsic::kernels::launch_qwen4_attn_step_f32(
          dqg, dk, dv, dqn, dkn, dkc, dvc, dout, kPos, kMaxSeq, kTheta, kEps);
      CUDA_CHECK(cudaMemcpy(h_out_host.data(), dout, h_out_host.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_kc_pos.data(), dkc + static_cast<size_t>(kPos) * kHkv * kD,
                            h_kc_pos.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(dkc, h_kc_init.data(), h_kc_init.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dvc, h_vc_init.data(), h_vc_init.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(dout, 0, h_out_ref.size() * sizeof(float)));
      const int rc_d = felsic::kernels::launch_qwen4_attn_step_dpos_f32(
          dqg, dk, dv, dqn, dkn, dkc, dvc, dout, dpos, kMaxSeq, kTheta, kEps);
      CUDA_CHECK(cudaMemcpy(h_out_dpos.data(), dout, h_out_dpos.size() * sizeof(float), cudaMemcpyDeviceToHost));

      std::vector<float> h_kc_pos_ref(
          h_kc_ref.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(kPos) * kHkv * kD),
          h_kc_ref.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(kPos + 1u) * kHkv * kD));
      const float q4_err = (std::max)({max_abs_diff(h_out_host, h_out_ref),
                                       max_abs_diff(h_out_dpos, h_out_ref),
                                       max_abs_diff(h_kc_pos, h_kc_pos_ref)});
      cudaFree(dqg); cudaFree(dk); cudaFree(dv); cudaFree(dqn); cudaFree(dkn);
      cudaFree(dkc); cudaFree(dvc); cudaFree(dout); cudaFree(dpos);
      std::cout << "  [Edge: Qwen4 Attn+dpos 0-stack] max_err=" << std::scientific << std::setprecision(2)
                << q4_err << " | " << ((rc_h == 0 && rc_d == 0 && q4_err <= 1e-4f) ? "PASS" : "FAIL") << "\n";
      if (rc_h != 0 || rc_d != 0 || q4_err > 1e-4f) return 1;
    }

    // 10f. Tiled Conv1D Prefill non-multiple-of-8 tail (T=19, C=259) + in-place alias fallback
    {
      constexpr uint32_t tT = 19u, tC = 259u, tK = 4u;
      std::vector<float> tx(tT * tC), tst(tC * tK), tw(tC * tK), tb(tC), ty_ref(tT * tC), ty_gpu(tT * tC), tst_gpu(tC * tK);
      for (auto& v : tx) v = small_dist(rng);
      for (auto& v : tst) v = small_dist(rng);
      for (auto& v : tw) v = small_dist(rng);
      for (auto& v : tb) v = small_dist(rng);
      std::vector<float> tst_ref = tst;
      felsic::kernels::gdn_causal_conv1d_silu_prefill_ref_f32(
          tx.data(), tst_ref.data(), tw.data(), tb.data(), ty_ref.data(), tT, tC, tK);
      float *dtx = nullptr, *dtst = nullptr, *dtw = nullptr, *dtb = nullptr, *dty = nullptr;
      CUDA_CHECK(cudaMalloc(&dtx, tx.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dtst, tst.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dtw, tw.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dtb, tb.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dty, ty_gpu.size() * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(dtx, tx.data(), tx.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dtst, tst.data(), tst.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dtw, tw.data(), tw.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dtb, tb.data(), tb.size() * sizeof(float), cudaMemcpyHostToDevice));
      const int rc_t = felsic::kernels::launch_gdn_causal_conv1d_silu_prefill_f32(
          dtx, dtst, dtw, dtb, dty, tT, tC, tK);
      CUDA_CHECK(cudaMemcpy(ty_gpu.data(), dty, ty_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(tst_gpu.data(), dtst, tst_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
      float err_t = (std::max)(max_abs_diff(ty_gpu, ty_ref), max_abs_diff(tst_gpu, tst_ref));
      // Also verify in-place d_x == d_y fallback!
      CUDA_CHECK(cudaMemcpy(dtst, tst.data(), tst.size() * sizeof(float), cudaMemcpyHostToDevice));
      const int rc_ip = felsic::kernels::launch_gdn_causal_conv1d_silu_prefill_f32(
          dtx, dtst, dtw, dtb, dtx, tT, tC, tK);
      CUDA_CHECK(cudaMemcpy(ty_gpu.data(), dtx, ty_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(tst_gpu.data(), dtst, tst_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
      err_t = (std::max)({err_t, max_abs_diff(ty_gpu, ty_ref), max_abs_diff(tst_gpu, tst_ref)});
      cudaFree(dtx); cudaFree(dtst); cudaFree(dtw); cudaFree(dtb); cudaFree(dty);
      std::cout << "  [Edge: Conv1D Tiled+Alias T=19] max_err=" << std::scientific << std::setprecision(2)
                << err_t << " | " << ((rc_t == 0 && rc_ip == 0 && err_t <= 1e-5f) ? "PASS" : "FAIL") << "\n";
      if (rc_t != 0 || rc_ip != 0 || err_t > 1e-5f) return 1;
    }

    // 10g. RMSNorm (<1> dim=512, <4> dim=3072 in-place, generic odd dim=131), SwiGLU unaligned +1f,
    //      MoE top_k=40 (>32 non-SMEM), ties & all -inf guard
    {
      float edge_err = 0.0f;
      bool edge_ok = true;
      for (uint32_t rdim : {512u, 3072u, 131u}) {
        const uint32_t rrows = 7u;
        std::vector<float> rx(rrows * rdim), rw(rdim), rref(rrows * rdim), rgpu(rrows * rdim);
        for (auto& v : rx) v = 2.5f + dist(rng);
        for (auto& v : rw) v = 1.0f + small_dist(rng);
        felsic::kernels::rmsnorm_ref_f32(rx.data(), rw.data(), rref.data(), rrows, rdim, 1e-6f);
        float *drx = nullptr, *drw = nullptr;
        CUDA_CHECK(cudaMalloc(&drx, rx.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&drw, rw.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(drx, rx.data(), rx.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(drw, rw.data(), rw.size() * sizeof(float), cudaMemcpyHostToDevice));
        // Test in-place (d_x == d_y) on all three RMSNorm paths!
        const int rc_r = felsic::kernels::launch_rmsnorm_f32(drx, drw, drx, rrows, rdim, 1e-6f);
        CUDA_CHECK(cudaMemcpy(rgpu.data(), drx, rgpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(drx); cudaFree(drw);
        const float e = max_abs_diff(rgpu, rref);
        edge_err = (std::max)(edge_err, e);
        if (rc_r != 0 || e > 1e-5f) edge_ok = false;
      }

      // SwiGLU unaligned (+1 float) fallback
      {
        const uint64_t sn = 1031ULL;
        std::vector<float> sg(sn + 1ULL), su(sn + 1ULL), sy_ref(sn), sy_gpu(sn);
        for (auto& v : sg) v = dist(rng);
        for (auto& v : su) v = dist(rng);
        felsic::kernels::swiglu_ref_f32(sg.data() + 1, su.data() + 1, sy_ref.data(), sn);
        float *dsg = nullptr, *dsu = nullptr, *dsy = nullptr;
        CUDA_CHECK(cudaMalloc(&dsg, sg.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dsu, su.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dsy, (sn + 1ULL) * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dsg, sg.data(), sg.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dsu, su.data(), su.size() * sizeof(float), cudaMemcpyHostToDevice));
        const int rc_s = felsic::kernels::launch_swiglu_f32(dsg + 1, dsu + 1, dsy + 1, sn);
        CUDA_CHECK(cudaMemcpy(sy_gpu.data(), dsy + 1, sn * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(dsg); cudaFree(dsu); cudaFree(dsy);
        const float e = max_abs_diff(sy_gpu, sy_ref);
        edge_err = (std::max)(edge_err, e);
        if (rc_s != 0 || e > 1e-5f) edge_ok = false;
      }

      // MoE top_k=40 (>32), num_experts=64 (<256), ties, and all -inf safety
      {
        const uint32_t mT = 3u, mE = 64u, mK = 40u;
        std::vector<float> mlg(mT * mE, 0.0f);
        for (uint32_t e = 0; e < mE; ++e) mlg[e] = dist(rng);                      // tok 0: random
        for (uint32_t e = 0; e < mE; ++e) mlg[mE + e] = (e % 3u == 0u) ? 2.0f : -1.0f; // tok 1: exact ties
        for (uint32_t e = 0; e < mE; ++e) mlg[2u * mE + e] = -std::numeric_limits<float>::infinity(); // tok 2: all -inf
        std::vector<int32_t> mi_ref(2u * mK), mi_gpu(mT * mK);
        std::vector<float> mw_ref(2u * mK), mw_gpu(mT * mK);
        felsic::kernels::moe_topk_softmax_ref_f32(mlg.data(), 2u, mE, mK, mi_ref.data(), mw_ref.data());
        float *dmlg = nullptr, *dmw = nullptr;
        int32_t* dmi = nullptr;
        CUDA_CHECK(cudaMalloc(&dmlg, mlg.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dmi, mi_gpu.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dmw, mw_gpu.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dmlg, mlg.data(), mlg.size() * sizeof(float), cudaMemcpyHostToDevice));
        const int rc_m = felsic::kernels::launch_moe_topk_softmax_f32(dmlg, mT, mE, mK, dmi, dmw);
        CUDA_CHECK(cudaMemcpy(mi_gpu.data(), dmi, mi_gpu.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(mw_gpu.data(), dmw, mw_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cudaFree(dmlg); cudaFree(dmi); cudaFree(dmw);
        if (rc_m != 0) edge_ok = false;
        for (uint32_t i = 0; i < 2u * mK; ++i) {
          if (mi_gpu[i] != mi_ref[i]) edge_ok = false;
          edge_err = (std::max)(edge_err, std::fabs(mw_gpu[i] - mw_ref[i]));
        }
        // tok 2 (all -inf): distinct valid indices [0..mK-1], non-negative finite weights (no -2.0f leak!)
        for (uint32_t k = 0; k < mK; ++k) {
          const int32_t idx = mi_gpu[2u * mK + k];
          const float w = mw_gpu[2u * mK + k];
          if (idx != static_cast<int32_t>(k) || !std::isfinite(w) || w < 0.0f) edge_ok = false;
        }
      }
      std::cout << "  [Edge: RMS3K+SwiUnal+MoE40/Inf] max_err=" << std::scientific << std::setprecision(2)
                << edge_err << " | " << ((edge_ok && edge_err <= 1e-5f) ? "PASS" : "FAIL") << "\n";
      if (!edge_ok || edge_err > 1e-5f) return 1;
    }
  }

  return 0;
}
#endif

} // namespace

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--verify-only") == 0) g_verify_only = true;
  }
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
