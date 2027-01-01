// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/klein9b_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

template <typename T>
struct CudaBuf {
  T* ptr = nullptr;
  CudaBuf() = default;
  CudaBuf(const CudaBuf&) = delete;
  CudaBuf& operator=(const CudaBuf&) = delete;
  ~CudaBuf() {
    if (ptr) cudaFree(ptr);
  }
  bool alloc(size_t n) {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
    return cudaMalloc(&ptr, n * sizeof(T)) == cudaSuccess;
  }
  bool upload(const std::vector<T>& src) {
    if (!alloc(src.size())) return false;
    return cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
  }
  bool download(std::vector<T>& dst) const {
    return cudaMemcpy(dst.data(), ptr, dst.size() * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
  }
};

template <typename Fn>
float measure_median_ms(Fn&& fn, int warmup = 10, int iters = 100) {
  for (int i = 0; i < warmup; ++i) {
    if (fn() != 0) return -1.0f;
  }
  if (cudaDeviceSynchronize() != cudaSuccess) return -1.0f;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) {
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    return -1.0f;
  }
  std::vector<float> times;
  times.reserve(iters);
  bool ok = true;
  for (int i = 0; i < iters; ++i) {
    if (cudaEventRecord(ev0) != cudaSuccess || fn() != 0 ||
        cudaEventRecord(ev1) != cudaSuccess || cudaEventSynchronize(ev1) != cudaSuccess) {
      ok = false;
      break;
    }
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) {
      ok = false;
      break;
    }
    times.push_back(ms);
  }
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  if (!ok || times.empty()) return -1.0f;
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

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

uint16_t encode_bf16(float v) {
  uint32_t f = 0;
  std::memcpy(&f, &v, sizeof(f));
  return static_cast<uint16_t>(f >> 16);
}

bool check_allclose(const std::vector<float>& got, const std::vector<float>& ref,
                    float atol, float rtol, float& max_abs, float& max_rel) {
  if (got.size() != ref.size()) return false;
  max_abs = 0.0f;
  max_rel = 0.0f;
  bool ok = true;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
      ok = false;
      continue;
    }
    const float err = std::fabs(got[i] - ref[i]);
    const float rel = err / std::max(1e-6f, std::fabs(ref[i]));
    max_abs = std::max(max_abs, err);
    max_rel = std::max(max_rel, rel);
    if (err > atol && rel > rtol) ok = false;
  }
  return ok;
}

int run_on_device(int dev_idx) {
  CUDA_CHECK(cudaSetDevice(dev_idx));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_idx));
  std::cout << "\n=== GPU " << dev_idx << ": " << prop.name
            << " (sm_" << prop.major << prop.minor << ") ===\n";

  std::mt19937 rng(2026);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.005f, 0.05f);
  std::uniform_real_distribution<float> val_dist(-1.5f, 1.5f);

  // 1. Q4_0 GEMV (Klein 9B DiT attn.qkv: [12288, 4096])
  {
    constexpr uint32_t rows = 12288, cols = 4096;
    const size_t nblocks = static_cast<size_t>(rows) * (cols / felsic::kernels::kQk40);
    std::vector<felsic::kernels::BlockQ4_0> h_w(nblocks);
    for (auto& blk : h_w) {
      blk.d = encode_f16_small(scale_dist(rng));
      for (int i = 0; i < 16; ++i) blk.qs[i] = static_cast<uint8_t>(byte_dist(rng));
    }
    std::vector<float> h_x(cols), h_ref(rows), h_out(rows);
    for (auto& v : h_x) v = val_dist(rng);
    felsic::kernels::q4_0_gemv_ref_f32(h_w.data(), h_x.data(), h_ref.data(), rows, cols);

    felsic::kernels::BlockQ4_0* d_w = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, nblocks * sizeof(felsic::kernels::BlockQ4_0)));
    CUDA_CHECK(cudaMalloc(&d_x, cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), nblocks * sizeof(felsic::kernels::BlockQ4_0), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), cols * sizeof(float), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_q4_0_gemv_f32(d_w, d_x, d_y, rows, cols) != 0) {
      cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, rows * sizeof(float), cudaMemcpyDeviceToHost));
    float max_abs = 0.0f, max_rel = 0.0f;
    const bool ok = check_allclose(h_out, h_ref, 2e-4f, 1e-4f, max_abs, max_rel);
    const float ms_v1 = measure_median_ms([&] { return felsic::kernels::launch_q4_0_gemv_f32(d_w, d_x, d_y, rows, cols); });
    if (ms_v1 <= 0.0f) { cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); return 1; }
    const double bytes = static_cast<double>(nblocks * sizeof(felsic::kernels::BlockQ4_0) + (cols + rows) * sizeof(float));
    std::cout << "  [Q4_0 GEMV v1 12288x4k ] max_abs=" << std::scientific << std::setprecision(2) << max_abs
              << " max_rel=" << max_rel << " | median=" << std::fixed << std::setprecision(4) << ms_v1
              << " ms | " << std::setprecision(1) << ((bytes / (ms_v1 * 1e-3)) / 1e9) << " GB/s\n";

    // v2 Coalesced GEMV
    if (felsic::kernels::launch_q4_0_gemv_coalesced_f32(d_w, d_x, d_y, rows, cols) != 0) {
      cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, rows * sizeof(float), cudaMemcpyDeviceToHost));
    float max_abs2 = 0.0f, max_rel2 = 0.0f;
    const bool ok2 = check_allclose(h_out, h_ref, 2e-4f, 1e-4f, max_abs2, max_rel2);
    const float ms_v2 = measure_median_ms([&] { return felsic::kernels::launch_q4_0_gemv_coalesced_f32(d_w, d_x, d_y, rows, cols); });
    if (ms_v2 <= 0.0f) { cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); return 1; }
    std::cout << "  [Q4_0 GEMV v2 coal.   ] max_abs=" << std::scientific << std::setprecision(2) << max_abs2
              << " max_rel=" << max_rel2 << " | median=" << std::fixed << std::setprecision(4) << ms_v2
              << " ms | " << std::setprecision(1) << ((bytes / (ms_v2 * 1e-3)) / 1e9) << " GB/s"
              << " (" << std::setprecision(2) << (ms_v1 / ms_v2) << "x vs v1)\n";

    // Batched DiT GEMM parity (odd tail M=13) + speed (M=64)
    bool ok_gemm = true;
    {
      constexpr uint32_t m_odd = 13;
      std::vector<float> hx_m(static_cast<size_t>(m_odd) * cols);
      std::vector<float> hr_m(static_cast<size_t>(m_odd) * rows);
      std::vector<float> ho_m(static_cast<size_t>(m_odd) * rows);
      for (auto& v : hx_m) v = val_dist(rng);
      felsic::kernels::q4_0_gemm_ref_f32(h_w.data(), hx_m.data(), hr_m.data(), m_odd, rows, cols);

      float *d_xm = nullptr, *d_ym = nullptr;
      CUDA_CHECK(cudaMalloc(&d_xm, hx_m.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_ym, ho_m.size() * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(d_xm, hx_m.data(), hx_m.size() * sizeof(float), cudaMemcpyHostToDevice));
      if (felsic::kernels::launch_q4_0_gemm_f32(d_w, d_xm, d_ym, m_odd, rows, cols) != 0) {
        cudaFree(d_xm); cudaFree(d_ym); cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
        return 1;
      }
      CUDA_CHECK(cudaMemcpy(ho_m.data(), d_ym, ho_m.size() * sizeof(float), cudaMemcpyDeviceToHost));
      float ga = 0.0f, gr = 0.0f;
      ok_gemm = check_allclose(ho_m, hr_m, 2e-4f, 1e-4f, ga, gr);
      cudaFree(d_xm); cudaFree(d_ym);

      constexpr uint32_t m_bench = 64;
      CUDA_CHECK(cudaMalloc(&d_xm, static_cast<size_t>(m_bench) * cols * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_ym, static_cast<size_t>(m_bench) * rows * sizeof(float)));
      CUDA_CHECK(cudaMemset(d_xm, 0, static_cast<size_t>(m_bench) * cols * sizeof(float)));
      const float ms_gemm = measure_median_ms([&] {
        return felsic::kernels::launch_q4_0_gemm_f32(d_w, d_xm, d_ym, m_bench, rows, cols);
      }, 5, 50);
      if (ms_gemm <= 0.0f) {
        cudaFree(d_xm); cudaFree(d_ym); cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
        return 1;
      }
      const double flops = 2.0 * static_cast<double>(m_bench) * rows * cols;
      const double tflops = (flops / (ms_gemm * 1e-3)) / 1e12;
      std::cout << "  [Q4_0 GEMM M=64 DiT   ] odd13_abs=" << std::scientific << std::setprecision(2) << ga
                << " odd13_rel=" << gr << " | median=" << std::fixed << std::setprecision(4) << ms_gemm
                << " ms | " << std::setprecision(2) << tflops << " TFLOPS"
                << " (" << std::setprecision(2) << ((ms_v2 * m_bench) / ms_gemm) << "x vs 64x GEMV)\n";
      cudaFree(d_xm); cudaFree(d_ym);
    }

    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
    if (!ok || !ok2 || !ok_gemm) return 1;
  }

  // 2. Fused AdaLN Modulation (1024 tokens x 4096 hidden)
  {
    constexpr uint32_t rows = 1024, dim = 4096;
    std::vector<float> h_x(rows * dim), h_shift(dim), h_scale(dim), h_ref(rows * dim), h_out(rows * dim);
    for (auto& v : h_x) v = 1000.0f + val_dist(rng);
    for (auto& v : h_shift) v = 0.25f * val_dist(rng);
    for (auto& v : h_scale) v = 0.25f * val_dist(rng);
    felsic::kernels::adaln_modulate_ref_f32(h_x.data(), h_shift.data(), h_scale.data(), h_ref.data(), rows, dim);

    float *d_x = nullptr, *d_sh = nullptr, *d_sc = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh, dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sc, dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, h_out.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh, h_shift.data(), dim * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_scale.data(), dim * sizeof(float), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_adaln_modulate_f32(d_x, d_sh, d_sc, d_y, rows, dim) != 0) {
      cudaFree(d_x); cudaFree(d_sh); cudaFree(d_sc); cudaFree(d_y);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_abs = 0.0f, max_rel = 0.0f;
    const bool ok = check_allclose(h_out, h_ref, 2e-4f, 1e-4f, max_abs, max_rel);
    const float ms = measure_median_ms([&] { return felsic::kernels::launch_adaln_modulate_f32(d_x, d_sh, d_sc, d_y, rows, dim); });
    if (ms <= 0.0f) { cudaFree(d_x); cudaFree(d_sh); cudaFree(d_sc); cudaFree(d_y); return 1; }
    const double bytes = static_cast<double>((2ULL * rows * dim + 2ULL * dim) * sizeof(float));
    std::cout << "  [AdaLN 1024x4096      ] max_abs=" << std::scientific << std::setprecision(2) << max_abs
              << " max_rel=" << max_rel << " | median=" << std::fixed << std::setprecision(4) << ms
              << " ms | " << std::setprecision(1) << ((bytes / (ms * 1e-3)) / 1e9) << " GB/s\n";
    cudaFree(d_x); cudaFree(d_sh); cudaFree(d_sc); cudaFree(d_y);
    if (!ok) return 1;
  }

  // 3. QK-RMSNorm with BF16 scale (1024 tokens x 32 heads x 128 head_dim)
  {
    constexpr uint32_t heads_total = 1024 * 32, head_dim = 128;
    std::vector<float> h_x(static_cast<size_t>(heads_total) * head_dim), h_ref(h_x.size()), h_out(h_x.size());
    std::vector<uint16_t> h_sc(head_dim);
    for (auto& v : h_x) v = val_dist(rng);
    for (auto& v : h_sc) v = encode_bf16(0.5f + 0.5f * val_dist(rng));
    felsic::kernels::qk_rmsnorm_bf16scale_ref_f32(h_x.data(), h_sc.data(), h_ref.data(), heads_total, head_dim);

    float *d_x = nullptr, *d_y = nullptr;
    uint16_t* d_sc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sc, head_dim * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_y, h_out.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), head_dim * sizeof(uint16_t), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_qk_rmsnorm_bf16scale_f32(d_x, d_sc, d_y, heads_total, head_dim) != 0) {
      cudaFree(d_x); cudaFree(d_sc); cudaFree(d_y);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_abs = 0.0f, max_rel = 0.0f;
    const bool ok = check_allclose(h_out, h_ref, 1e-4f, 1e-4f, max_abs, max_rel);
    const float ms = measure_median_ms([&] { return felsic::kernels::launch_qk_rmsnorm_bf16scale_f32(d_x, d_sc, d_y, heads_total, head_dim); });
    if (ms <= 0.0f) { cudaFree(d_x); cudaFree(d_sc); cudaFree(d_y); return 1; }
    const double bytes = static_cast<double>(2ULL * h_x.size() * sizeof(float) + head_dim * sizeof(uint16_t));
    std::cout << "  [QKNorm BF16 32768x128] max_abs=" << std::scientific << std::setprecision(2) << max_abs
              << " max_rel=" << max_rel << " | median=" << std::fixed << std::setprecision(4) << ms
              << " ms | " << std::setprecision(1) << ((bytes / (ms * 1e-3)) / 1e9) << " GB/s\n";
    cudaFree(d_x); cudaFree(d_sc); cudaFree(d_y);
    if (!ok) return 1;
  }

  // 4. RoPE Apply (1024 tokens x 32 heads x 128 head_dim)
  {
    constexpr uint32_t tokens = 1024, heads = 32, head_dim = 128;
    const size_t total = static_cast<size_t>(tokens) * heads * head_dim;
    const size_t tab_sz = static_cast<size_t>(tokens) * (head_dim / 2);
    std::vector<float> h_x(total), h_cos(tab_sz), h_sin(tab_sz), h_ref(total), h_out(total);
    for (auto& v : h_x) v = val_dist(rng);
    for (size_t i = 0; i < tab_sz; ++i) {
      const float ang = static_cast<float>(i % 1024) * 0.01f;
      h_cos[i] = std::cos(ang);
      h_sin[i] = std::sin(ang);
    }
    felsic::kernels::rope_apply_ref_f32(h_x.data(), h_cos.data(), h_sin.data(), h_ref.data(), tokens, heads, head_dim);

    float *d_x = nullptr, *d_cos = nullptr, *d_sin = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cos, tab_sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sin, tab_sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, total * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos, h_cos.data(), tab_sz * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), tab_sz * sizeof(float), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_rope_apply_f32(d_x, d_cos, d_sin, d_y, tokens, heads, head_dim) != 0) {
      cudaFree(d_x); cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_y);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, total * sizeof(float), cudaMemcpyDeviceToHost));
    float max_abs = 0.0f, max_rel = 0.0f;
    const bool ok = check_allclose(h_out, h_ref, 1e-5f, 1e-5f, max_abs, max_rel);
    const float ms = measure_median_ms([&] { return felsic::kernels::launch_rope_apply_f32(d_x, d_cos, d_sin, d_y, tokens, heads, head_dim); });
    if (ms <= 0.0f) { cudaFree(d_x); cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_y); return 1; }
    const double bytes = static_cast<double>(2ULL * total * sizeof(float) + 2ULL * tab_sz * sizeof(float));
    std::cout << "  [RoPE 1024x32x128     ] max_abs=" << std::scientific << std::setprecision(2) << max_abs
              << " max_rel=" << max_rel << " | median=" << std::fixed << std::setprecision(4) << ms
              << " ms | " << std::setprecision(1) << ((bytes / (ms * 1e-3)) / 1e9) << " GB/s\n";
    cudaFree(d_x); cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_y);
    if (!ok) return 1;
  }

  // 5. Fused SwiGLU (1024 tokens x 12288 FFN intermediate)
  {
    constexpr uint64_t count = 1024ULL * 12288ULL;
    std::vector<float> h_g(count), h_u(count), h_ref(count), h_out(count);
    for (auto& v : h_g) v = val_dist(rng);
    for (auto& v : h_u) v = val_dist(rng);
    felsic::kernels::swiglu_fused_ref_f32(h_g.data(), h_u.data(), h_ref.data(), count);

    float *d_g = nullptr, *d_u = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_g, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, count * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), count * sizeof(float), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_swiglu_fused_f32(d_g, d_u, d_y, count) != 0) {
      cudaFree(d_g); cudaFree(d_u); cudaFree(d_y);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, count * sizeof(float), cudaMemcpyDeviceToHost));
    float max_abs = 0.0f, max_rel = 0.0f;
    const bool ok = check_allclose(h_out, h_ref, 1e-5f, 1e-5f, max_abs, max_rel);
    const float ms = measure_median_ms([&] { return felsic::kernels::launch_swiglu_fused_f32(d_g, d_u, d_y, count); });
    if (ms <= 0.0f) { cudaFree(d_g); cudaFree(d_u); cudaFree(d_y); return 1; }
    const double bytes = static_cast<double>(3ULL * count * sizeof(float));
    std::cout << "  [SwiGLU 1024x12288    ] max_abs=" << std::scientific << std::setprecision(2) << max_abs
              << " max_rel=" << max_rel << " | median=" << std::fixed << std::setprecision(4) << ms
              << " ms | " << std::setprecision(1) << ((bytes / (ms * 1e-3)) / 1e9) << " GB/s\n";
    cudaFree(d_g); cudaFree(d_u); cudaFree(d_y);
    if (!ok) return 1;

    // Scalar fallback parity (count % 4 != 0)
    constexpr uint64_t odd_count = 1027ULL;
    std::vector<float> hg_o(odd_count), hu_o(odd_count), hr_o(odd_count), ho_o(odd_count);
    for (auto& v : hg_o) v = val_dist(rng);
    for (auto& v : hu_o) v = val_dist(rng);
    felsic::kernels::swiglu_fused_ref_f32(hg_o.data(), hu_o.data(), hr_o.data(), odd_count);
    CUDA_CHECK(cudaMalloc(&d_g, odd_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u, odd_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, odd_count * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_g, hg_o.data(), odd_count * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u, hu_o.data(), odd_count * sizeof(float), cudaMemcpyHostToDevice));
    if (felsic::kernels::launch_swiglu_fused_f32(d_g, d_u, d_y, odd_count) != 0) {
      cudaFree(d_g); cudaFree(d_u); cudaFree(d_y);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(ho_o.data(), d_y, odd_count * sizeof(float), cudaMemcpyDeviceToHost));
    float ma_o = 0.0f, mr_o = 0.0f;
    const bool ok_odd = check_allclose(ho_o, hr_o, 1e-5f, 1e-5f, ma_o, mr_o);
    std::cout << "  [SwiGLU scalar n=1027 ] max_abs=" << std::scientific << std::setprecision(2) << ma_o
              << " max_rel=" << mr_o << " | " << (ok_odd ? "PASS" : "FAIL") << "\n";
    cudaFree(d_g); cudaFree(d_u); cudaFree(d_y);
    if (!ok_odd) return 1;
  }

  // 6. Non-causal online-softmax SDPA (seq=256, heads=32, head_dim=128)
  {
    constexpr uint32_t seq_len = 256, heads = 32, head_dim = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const size_t total = static_cast<size_t>(seq_len) * heads * head_dim;
    std::vector<float> h_q(total), h_k(total), h_v(total), h_ref(total), h_out(total);
    for (auto& x : h_q) x = val_dist(rng);
    for (auto& x : h_k) x = val_dist(rng);
    for (auto& x : h_v) x = val_dist(rng);
    felsic::kernels::sdpa_noncausal_ref_f32(h_q.data(), h_k.data(), h_v.data(), h_ref.data(),
                                            seq_len, heads, head_dim, scale);

    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o, total * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), total * sizeof(float), cudaMemcpyHostToDevice));

    if (felsic::kernels::launch_sdpa_noncausal_f32(d_q, d_k, d_v, d_o, seq_len, heads, head_dim, scale) != 0) {
      cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_o, total * sizeof(float), cudaMemcpyDeviceToHost));
    float max_abs = 0.0f, max_rel = 0.0f;
    const bool ok = check_allclose(h_out, h_ref, 2e-4f, 2e-4f, max_abs, max_rel);
    const float ms = measure_median_ms([&] {
      return felsic::kernels::launch_sdpa_noncausal_f32(d_q, d_k, d_v, d_o, seq_len, heads, head_dim, scale);
    }, 5, 50);
    if (ms <= 0.0f) { cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o); return 1; }
    const double flops = 4.0 * static_cast<double>(heads) * seq_len * seq_len * head_dim;
    const double tflops = (flops / (ms * 1e-3)) / 1e12;
    std::cout << "  [SDPA 256x32x128      ] max_abs=" << std::scientific << std::setprecision(2) << max_abs
              << " max_rel=" << max_rel << " | median=" << std::fixed << std::setprecision(4) << ms
              << " ms | " << std::setprecision(2) << tflops << " TFLOPS\n";
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    if (!ok) return 1;

    // Edge-case parity: tail-warp guard (5*3=15 warps) & d < head_dim masking (head_dim=96)
    constexpr uint32_t s_e = 5, h_e = 3, d_e = 96;
    const float scale_e = 1.0f / std::sqrt(static_cast<float>(d_e));
    const size_t tot_e = static_cast<size_t>(s_e) * h_e * d_e;
    std::vector<float> hq_e(tot_e), hk_e(tot_e), hv_e(tot_e), hr_e(tot_e), ho_e(tot_e);
    for (auto& x : hq_e) x = val_dist(rng);
    for (auto& x : hk_e) x = val_dist(rng);
    for (auto& x : hv_e) x = val_dist(rng);
    felsic::kernels::sdpa_noncausal_ref_f32(hq_e.data(), hk_e.data(), hv_e.data(), hr_e.data(),
                                            s_e, h_e, d_e, scale_e);
    CUDA_CHECK(cudaMalloc(&d_q, tot_e * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, tot_e * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, tot_e * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o, tot_e * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_q, hq_e.data(), tot_e * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, hk_e.data(), tot_e * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, hv_e.data(), tot_e * sizeof(float), cudaMemcpyHostToDevice));
    if (felsic::kernels::launch_sdpa_noncausal_f32(d_q, d_k, d_v, d_o, s_e, h_e, d_e, scale_e) != 0) {
      cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
      return 1;
    }
    CUDA_CHECK(cudaMemcpy(ho_e.data(), d_o, tot_e * sizeof(float), cudaMemcpyDeviceToHost));
    float ma_e = 0.0f, mr_e = 0.0f;
    const bool ok_e = check_allclose(ho_e, hr_e, 2e-4f, 2e-4f, ma_e, mr_e);
    std::cout << "  [SDPA edge 5x3x96     ] max_abs=" << std::scientific << std::setprecision(2) << ma_e
              << " max_rel=" << mr_e << " | " << (ok_e ? "PASS" : "FAIL") << "\n";
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    if (!ok_e) return 1;
  }

  // 7. Boundary-guard checks: GEMV rows%4!=0, QKNorm heads%8!=0, RoPE total_hp%256!=0
  {
    // GEMV rows=5 (rows%4 != 0)
    constexpr uint32_t rows = 5, cols = 64;
    const size_t nblocks = static_cast<size_t>(rows) * (cols / felsic::kernels::kQk40);
    std::vector<felsic::kernels::BlockQ4_0> hw(nblocks);
    for (auto& blk : hw) {
      blk.d = encode_f16_small(scale_dist(rng));
      for (int i = 0; i < 16; ++i) blk.qs[i] = static_cast<uint8_t>(byte_dist(rng));
    }
    std::vector<float> hx(cols), hr(rows), ho(rows);
    for (auto& v : hx) v = val_dist(rng);
    felsic::kernels::q4_0_gemv_ref_f32(hw.data(), hx.data(), hr.data(), rows, cols);
    felsic::kernels::BlockQ4_0* dw = nullptr;
    float *dx = nullptr, *dy = nullptr;
    CUDA_CHECK(cudaMalloc(&dw, nblocks * sizeof(felsic::kernels::BlockQ4_0)));
    CUDA_CHECK(cudaMalloc(&dx, cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dw, hw.data(), nblocks * sizeof(felsic::kernels::BlockQ4_0), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), cols * sizeof(float), cudaMemcpyHostToDevice));
    const int e1 = felsic::kernels::launch_q4_0_gemv_f32(dw, dx, dy, rows, cols);
    CUDA_CHECK(cudaMemcpy(ho.data(), dy, rows * sizeof(float), cudaMemcpyDeviceToHost));
    float a1 = 0.0f, r1 = 0.0f;
    const bool ok1 = (e1 == 0) && check_allclose(ho, hr, 1e-4f, 1e-4f, a1, r1);
    const int e2 = felsic::kernels::launch_q4_0_gemv_coalesced_f32(dw, dx, dy, rows, cols);
    CUDA_CHECK(cudaMemcpy(ho.data(), dy, rows * sizeof(float), cudaMemcpyDeviceToHost));
    float a2 = 0.0f, r2 = 0.0f;
    const bool ok2 = (e2 == 0) && check_allclose(ho, hr, 1e-4f, 1e-4f, a2, r2);
    cudaFree(dw); cudaFree(dx); cudaFree(dy);

    // QKNorm heads_total=11 (heads_total%8 != 0)
    constexpr uint32_t h_odd = 11, hd = 64;
    std::vector<float> hqx(h_odd * hd), hqr(h_odd * hd), hqo(h_odd * hd);
    std::vector<uint16_t> hqsc(hd);
    for (auto& v : hqx) v = val_dist(rng);
    for (auto& v : hqsc) v = encode_bf16(0.5f + 0.5f * val_dist(rng));
    felsic::kernels::qk_rmsnorm_bf16scale_ref_f32(hqx.data(), hqsc.data(), hqr.data(), h_odd, hd);
    float *dqx = nullptr, *dqy = nullptr;
    uint16_t* dqsc = nullptr;
    CUDA_CHECK(cudaMalloc(&dqx, hqx.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dqsc, hqsc.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dqy, hqo.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dqx, hqx.data(), hqx.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dqsc, hqsc.data(), hqsc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    const int e3 = felsic::kernels::launch_qk_rmsnorm_bf16scale_f32(dqx, dqsc, dqy, h_odd, hd);
    CUDA_CHECK(cudaMemcpy(hqo.data(), dqy, hqo.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float a3 = 0.0f, r3 = 0.0f;
    const bool ok3 = (e3 == 0) && check_allclose(hqo, hqr, 1e-4f, 1e-4f, a3, r3);
    cudaFree(dqx); cudaFree(dqsc); cudaFree(dqy);

    // RoPE tokens=3, heads=5, head_dim=64 (total_hp=160, 160%256 != 0)
    constexpr uint32_t rt = 3, rh = 5, rd = 64;
    const size_t rtot = static_cast<size_t>(rt) * rh * rd;
    const size_t rtab = static_cast<size_t>(rt) * (rd / 2);
    std::vector<float> hrx(rtot), hrc(rtab), hrs(rtab), hrr(rtot), hro(rtot);
    for (auto& v : hrx) v = val_dist(rng);
    for (size_t i = 0; i < rtab; ++i) {
      const float ang = static_cast<float>(i) * 0.05f;
      hrc[i] = std::cos(ang);
      hrs[i] = std::sin(ang);
    }
    felsic::kernels::rope_apply_ref_f32(hrx.data(), hrc.data(), hrs.data(), hrr.data(), rt, rh, rd);
    float *drx = nullptr, *drc = nullptr, *drs = nullptr, *dry = nullptr;
    CUDA_CHECK(cudaMalloc(&drx, rtot * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&drc, rtab * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&drs, rtab * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dry, rtot * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(drx, hrx.data(), rtot * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(drc, hrc.data(), rtab * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(drs, hrs.data(), rtab * sizeof(float), cudaMemcpyHostToDevice));
    const int e4 = felsic::kernels::launch_rope_apply_f32(drx, drc, drs, dry, rt, rh, rd);
    CUDA_CHECK(cudaMemcpy(hro.data(), dry, rtot * sizeof(float), cudaMemcpyDeviceToHost));
    float a4 = 0.0f, r4 = 0.0f;
    const bool ok4 = (e4 == 0) && check_allclose(hro, hrr, 1e-5f, 1e-5f, a4, r4);
    cudaFree(drx); cudaFree(drc); cudaFree(drs); cudaFree(dry);

    const bool ok_bounds = ok1 && ok2 && ok3 && ok4;
    std::cout << "  [Boundary guards      ] GEMV(5) v1=" << std::scientific << std::setprecision(2) << a1
              << " v2=" << a2 << " QKNorm(11)=" << a3 << " RoPE(3x5x64)=" << a4
              << " | " << (ok_bounds ? "PASS" : "FAIL") << "\n";
    if (!ok_bounds) return 1;

    // SwiGLU vec4 tail (count=1028 -> count4=257, fires idx >= count4 guard in vec4 kernel)
    constexpr uint64_t sw_count = 1028ULL;
    std::vector<float> hg(sw_count), hu(sw_count), hsr(sw_count), hso(sw_count);
    for (auto& v : hg) v = val_dist(rng);
    for (auto& v : hu) v = val_dist(rng);
    felsic::kernels::swiglu_fused_ref_f32(hg.data(), hu.data(), hsr.data(), sw_count);
    float *dg = nullptr, *du = nullptr, *dy_sw = nullptr;
    CUDA_CHECK(cudaMalloc(&dg, sw_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&du, sw_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy_sw, sw_count * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dg, hg.data(), sw_count * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(du, hu.data(), sw_count * sizeof(float), cudaMemcpyHostToDevice));
    const int e5 = felsic::kernels::launch_swiglu_fused_f32(dg, du, dy_sw, sw_count);
    CUDA_CHECK(cudaMemcpy(hso.data(), dy_sw, sw_count * sizeof(float), cudaMemcpyDeviceToHost));
    float a5 = 0.0f, r5 = 0.0f;
    const bool ok5 = (e5 == 0) && check_allclose(hso, hsr, 1e-5f, 1e-5f, a5, r5);
    cudaFree(dg); cudaFree(du); cudaFree(dy_sw);
    std::cout << "  [SwiGLU vec4 tail 1028] max_abs=" << std::scientific << std::setprecision(2) << a5
              << " max_rel=" << r5 << " | " << (ok5 ? "PASS" : "FAIL") << "\n";
    if (!ok5) return 1;
  }

  // 8. BF16 Weight GEMM: 2-stage cp.async fast path (K=64..1024), Split-K odd fallback (K=1027), M<16 scalar + 64x12kx4k bench
  {
    auto test_bf16_case = [&](uint32_t m_c, uint32_t n_c, uint32_t k_c, float& out_ma) -> bool {
      std::vector<uint16_t> hw_p(static_cast<size_t>(n_c) * k_c);
      std::vector<float> hx_p(static_cast<size_t>(m_c) * k_c), href_p(static_cast<size_t>(m_c) * n_c),
          hout_p(static_cast<size_t>(m_c) * n_c);
      for (auto& v : hw_p) v = encode_bf16(0.25f * val_dist(rng));
      for (auto& v : hx_p) v = val_dist(rng);
      for (uint32_t m = 0; m < m_c; ++m) {
        for (uint32_t n = 0; n < n_c; ++n) {
          double acc = 0.0;
          for (uint32_t k = 0; k < k_c; ++k) {
            uint32_t bits = static_cast<uint32_t>(hw_p[static_cast<size_t>(n) * k_c + k]) << 16;
            float wf = 0.0f;
            std::memcpy(&wf, &bits, sizeof(wf));
            acc += static_cast<double>(wf) * static_cast<double>(hx_p[static_cast<size_t>(m) * k_c + k]);
          }
          href_p[static_cast<size_t>(m) * n_c + n] = static_cast<float>(acc);
        }
      }
      CudaBuf<uint16_t> dw;
      CudaBuf<float> dx, dy;
      if (!dw.upload(hw_p) || !dx.upload(hx_p) || !dy.alloc(hout_p.size())) return false;
      if (cudaMemset(dy.ptr, 0x5A, hout_p.size() * sizeof(float)) != cudaSuccess) return false;
      if (felsic::kernels::launch_bf16_gemm_f32(dw.ptr, dx.ptr, dy.ptr, m_c, n_c, k_c) != 0) return false;
      if (cudaDeviceSynchronize() != cudaSuccess || !dy.download(hout_p)) return false;
      float mr = 0.0f;
      const float tol = (m_c >= 16u) ? ((k_c >= 1024u) ? 6e-2f : 4e-2f) : 1e-4f;
      const float rtol = (m_c >= 16u) ? 1.5e-2f : 1e-4f;
      return check_allclose(hout_p, href_p, tol, rtol, out_ma, mr);
    };

    float ma64 = 0.f, ma128 = 0.f, ma192 = 0.f, ma256 = 0.f, ma1024 = 0.f, ma1027 = 0.f, ma131 = 0.f, ma_sc = 0.f;
    const bool ok_bp = test_bf16_case(19, 131, 64, ma64) &&
                       test_bf16_case(19, 131, 128, ma128) &&
                       test_bf16_case(19, 131, 192, ma192) &&
                       test_bf16_case(19, 131, 256, ma256) &&
                       test_bf16_case(19, 131, 1024, ma1024) &&
                       test_bf16_case(19, 131, 1027, ma1027) &&
                       test_bf16_case(19, 131, 131, ma131) &&
                       test_bf16_case(5, 67, 131, ma_sc);

    constexpr uint32_t m_b = 64, n_b = 12288, k_b = 4096;
    CudaBuf<uint16_t> dw;
    CudaBuf<float> dx, dy;
    if (!dw.alloc(static_cast<size_t>(n_b) * k_b) ||
        !dx.alloc(static_cast<size_t>(m_b) * k_b) ||
        !dy.alloc(static_cast<size_t>(m_b) * n_b)) return 1;
    CUDA_CHECK(cudaMemset(dw.ptr, 0, static_cast<size_t>(n_b) * k_b * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemset(dx.ptr, 0, static_cast<size_t>(m_b) * k_b * sizeof(float)));
    const float ms_bf = measure_median_ms([&] {
      return felsic::kernels::launch_bf16_gemm_f32(dw.ptr, dx.ptr, dy.ptr, m_b, n_b, k_b);
    }, 5, 50);
    if (ms_bf <= 0.0f) return 1;
    const double flops = 2.0 * static_cast<double>(m_b) * n_b * k_b;
    const double tflops = (flops / (ms_bf * 1e-3)) / 1e12;
    std::cout << "  [BF16 GEMM 64x12kx4k  ] cp_async(64..1024)=" << std::scientific << std::setprecision(2)
              << std::max({ma64, ma128, ma192, ma256, ma1024}) << " odd=" << std::max(ma131, ma1027) << " sc=" << ma_sc
              << " | median=" << std::fixed << std::setprecision(4) << ms_bf
              << " ms | " << std::setprecision(2) << tflops << " TFLOPS | "
              << (ok_bp ? "PASS" : "FAIL") << "\n";
    if (!ok_bp) return 1;
  }

  // 9. Odd-tail, unaligned, head_dim=64 TC, and AdaLN corner-outlier parity checks
  {
    // 9a. SDPA TC odd seq_len (D=128 + D=64 + unaligned pointers + alias guard)
    auto test_sdpa = [&](uint32_t s_c, uint32_t h_c, uint32_t d_c, bool unaligned, float& ma_out) -> bool {
      const float sc = 1.0f / std::sqrt(static_cast<float>(d_c));
      const size_t tot = static_cast<size_t>(s_c) * h_c * d_c;
      std::vector<float> hq(tot), hk(tot), hv(tot), hr(tot), ho(tot);
      for (auto& x : hq) x = val_dist(rng);
      for (auto& x : hk) x = val_dist(rng);
      for (auto& x : hv) x = val_dist(rng);
      felsic::kernels::sdpa_noncausal_ref_f32(hq.data(), hk.data(), hv.data(), hr.data(), s_c, h_c, d_c, sc);
      const size_t off = unaligned ? 1u : 0u;
      CudaBuf<float> dq, dk, dv, dout;
      if (!dq.alloc(tot + off) || !dk.alloc(tot + off) || !dv.alloc(tot + off) || !dout.alloc(tot + off)) return false;
      if (cudaMemcpy(dq.ptr + off, hq.data(), tot * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
          cudaMemcpy(dk.ptr + off, hk.data(), tot * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
          cudaMemcpy(dv.ptr + off, hv.data(), tot * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
      if (felsic::kernels::launch_sdpa_noncausal_f32(dq.ptr + off, dk.ptr + off, dv.ptr + off, dout.ptr + off,
                                                     s_c, h_c, d_c, sc) != 0) return false;
      if (cudaDeviceSynchronize() != cudaSuccess ||
          cudaMemcpy(ho.data(), dout.ptr + off, tot * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
      const bool alias_rejected =
          felsic::kernels::launch_sdpa_noncausal_f32(dq.ptr + off, dk.ptr + off, dv.ptr + off, dq.ptr + off,
                                                     s_c, h_c, d_c, sc) != 0 &&
          felsic::kernels::launch_sdpa_noncausal_f32(dq.ptr + off, dk.ptr + off, dv.ptr + off, dk.ptr + off,
                                                     s_c, h_c, d_c, sc) != 0 &&
          felsic::kernels::launch_sdpa_noncausal_f32(dq.ptr + off, dk.ptr + off, dv.ptr + off, dv.ptr + off,
                                                     s_c, h_c, d_c, sc) != 0;
      float mr = 0.0f;
      return alias_rejected && check_allclose(ho, hr, 2e-4f, 2e-4f, ma_out, mr);
    };
    float ma_s128 = 0.f, ma_s64 = 0.f, ma_su = 0.f;
    const bool ok_s = test_sdpa(73, 4, 128, false, ma_s128) &&
                      test_sdpa(73, 4, 64, false, ma_s64) &&
                      test_sdpa(37, 2, 64, true, ma_su);

    // 9b. Q4_0 GEMM TC (aligned + unaligned, odd bpr=3 K=96 tail + Split-K=4 K=1024 with 0x5A poison)
    //     + Q4_0 GEMV v2 all 3 alignment modes (W_MODE=2 with tail K=832, W_MODE=1 odd bpr=3 K=96, W_MODE=0 +1B)!
    auto test_q4_case = [&](uint32_t m_q, uint32_t n_q, uint32_t k_q, size_t w_off, size_t x_off,
                            float tol_gemm, float& ma_out) -> bool {
      const size_t nb_q = static_cast<size_t>(n_q) * (k_q / felsic::kernels::kQk40);
      std::vector<felsic::kernels::BlockQ4_0> hw(nb_q);
      for (auto& blk : hw) {
        blk.d = encode_f16_small(scale_dist(rng));
        for (int i = 0; i < 16; ++i) blk.qs[i] = static_cast<uint8_t>(byte_dist(rng));
      }
      std::vector<float> hx(static_cast<size_t>(m_q) * k_q), hgr(static_cast<size_t>(m_q) * n_q),
          hgo(static_cast<size_t>(m_q) * n_q);
      for (auto& v : hx) v = val_dist(rng);
      felsic::kernels::q4_0_gemm_ref_f32(hw.data(), hx.data(), hgr.data(), m_q, n_q, k_q);
      CudaBuf<uint8_t> dw_raw;
      CudaBuf<float> dx_u, dy_u;
      const size_t w_bytes = nb_q * sizeof(felsic::kernels::BlockQ4_0);
      if (!dw_raw.alloc(w_bytes + w_off) || !dx_u.alloc(hx.size() + x_off) || !dy_u.alloc(hgo.size())) return false;
      if (cudaMemcpy(dw_raw.ptr + w_off, hw.data(), w_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
          cudaMemcpy(dx_u.ptr + x_off, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
          cudaMemset(dy_u.ptr, 0x5A, hgo.size() * sizeof(float)) != cudaSuccess) return false;
      const auto* dw_ptr = reinterpret_cast<const felsic::kernels::BlockQ4_0*>(dw_raw.ptr + w_off);
      if (felsic::kernels::launch_q4_0_gemm_f32(dw_ptr, dx_u.ptr + x_off, dy_u.ptr, m_q, n_q, k_q) != 0 ||
          cudaDeviceSynchronize() != cudaSuccess || !dy_u.download(hgo)) return false;
      float mr_q = 0.0f;
      if (!check_allclose(hgo, hgr, tol_gemm, 1.5e-2f, ma_out, mr_q)) return false;
      // Verify Q4_0 GEMV v2 on row 0 of hx with exact same alignment mode!
      std::vector<float> hgv_r(n_q), hgv_o(n_q);
      felsic::kernels::q4_0_gemv_ref_f32(hw.data(), hx.data(), hgv_r.data(), n_q, k_q);
      if (felsic::kernels::launch_q4_0_gemv_coalesced_f32(dw_ptr, dx_u.ptr + x_off, dy_u.ptr, n_q, k_q) != 0 ||
          cudaDeviceSynchronize() != cudaSuccess ||
          cudaMemcpy(hgv_o.data(), dy_u.ptr, n_q * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
      float mgv_a = 0.f, mgv_r = 0.f;
      return check_allclose(hgv_o, hgv_r, 5e-4f, 5e-4f, mgv_a, mgv_r);
    };
    float ma_q96a = 0.f, ma_q96u = 0.f, ma_q832 = 0.f, ma_q1k_a = 0.f, ma_q1k_u = 0.f;
    const bool ok_q = test_q4_case(19, 131, 96,   0u, 0u, 2e-2f, ma_q96a) &&  // odd bpr=3 aligned (GEMV W_MODE=1 + GEMM sk=1)
                      test_q4_case(19, 131, 96,   1u, 1u, 2e-2f, ma_q96u) &&  // odd bpr=3 unaligned +1B (GEMV W_MODE=0)
                      test_q4_case(19, 131, 832,  0u, 0u, 4e-2f, ma_q832) &&  // bpr=26 -> GEMV W_MODE=2 main+2 tail iters!
                      test_q4_case(19, 131, 1024, 0u, 0u, 6e-2f, ma_q1k_a) && // aligned Split-K=4 + 0x5A poison!
                      test_q4_case(19, 131, 1024, 1u, 1u, 6e-2f, ma_q1k_u);   // unaligned Split-K=4 + GEMV W_MODE=0!
    const float ma_q = std::max({ma_q96a, ma_q96u, ma_q832, ma_q1k_a, ma_q1k_u});

    // 9c. AdaLN corner-outlier (x[0] = 0.0f while rest = 1000.0f + U(-1.5,1.5)) + odd dim=131 fallback
    auto test_adaln = [&](uint32_t r_a, uint32_t d_a, bool spike0, float& ma_out) -> bool {
      std::vector<float> ax(static_cast<size_t>(r_a) * d_a), ash(d_a), asc(d_a), ar(ax.size()), ao(ax.size());
      for (auto& v : ax) v = 1000.0f + val_dist(rng);
      if (spike0) {
        for (uint32_t r = 0; r < r_a; ++r) ax[static_cast<size_t>(r) * d_a] = 0.0f;
      }
      for (auto& v : ash) v = 0.25f * val_dist(rng);
      for (auto& v : asc) v = 0.25f * val_dist(rng);
      felsic::kernels::adaln_modulate_ref_f32(ax.data(), ash.data(), asc.data(), ar.data(), r_a, d_a);
      CudaBuf<float> dax, dash, dasc, day;
      if (!dax.upload(ax) || !dash.upload(ash) || !dasc.upload(asc) || !day.alloc(ao.size())) return false;
      if (felsic::kernels::launch_adaln_modulate_f32(dax.ptr, dash.ptr, dasc.ptr, day.ptr, r_a, d_a) != 0) return false;
      if (cudaDeviceSynchronize() != cudaSuccess || !day.download(ao)) return false;
      float mr = 0.0f;
      return check_allclose(ao, ar, 2e-4f, 2e-4f, ma_out, mr);
    };
    float ma_as = 0.f, ma_ao = 0.f;
    const bool ok_a = test_adaln(8, 1024, true, ma_as) && test_adaln(5, 131, true, ma_ao);

    std::cout << "  [TC/Edge parity       ] SDPA(128/64/un)=" << std::scientific << std::setprecision(2)
              << std::max({ma_s128, ma_s64, ma_su}) << " Q4_0_un=" << ma_q
              << " AdaLN(spike/odd)=" << std::max(ma_as, ma_ao)
              << " | " << ((ok_s && ok_q && ok_a) ? "PASS" : "FAIL") << "\n";
    if (!ok_s || !ok_q || !ok_a) return 1;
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
      std::cerr << "[FAIL] Klein 9B kernel parity failed on GPU " << i << "\n";
      return 1;
    }
  }
  std::cout << "\n[PASS] All Klein 9B CUDA kernels matched FP32 oracle across " << count << " GPU(s).\n";
  return 0;
#endif
}
