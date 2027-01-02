// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic_kernels/attn_tc.hpp"
#include "felsic_kernels/mla_hyper.hpp"
#include "felsic_kernels/moe_exec.hpp"
#include "felsic_kernels/omni_gdn.hpp"
#include "felsic_kernels/omni_kquant.hpp"
#include "felsic_kernels/quant_gemm_tc.hpp"
#include "felsic_kernels/quant_mmvq.hpp"
#include "felsic_kernels/quant_pack.hpp"
#include "felsic_kernels/sampler_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include <cuda_runtime.h>

namespace {

#define CUDA_CHECK(expr)                                                               \
  do {                                                                                 \
    cudaError_t err__ = (expr);                                                        \
    if (err__ != cudaSuccess) {                                                        \
      std::cerr << "[CUDA ERR] " << #expr << ": " << cudaGetErrorString(err__) << "\n"; \
      return 1;                                                                        \
    }                                                                                  \
  } while (0)

#define CUDA_ABORT(expr)                                                               \
  do {                                                                                 \
    cudaError_t err__ = (expr);                                                        \
    if (err__ != cudaSuccess) {                                                        \
      std::cerr << "[CUDA ERR] " << #expr << ": " << cudaGetErrorString(err__) << "\n"; \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

template <typename Fn>
float bench_median_ms(Fn&& fn, int warmup = 12, int iters = 100) {
  if (std::getenv("FELSIC_QUICK_BENCH") != nullptr) {
    warmup = 1;
    iters = 1;
  }
  for (int i = 0; i < warmup; ++i) {
    fn();
    CUDA_ABORT(cudaGetLastError());
  }
  CUDA_ABORT(cudaDeviceSynchronize());
  std::vector<float> times;
  times.reserve(iters);
  cudaEvent_t st{}, ed{};
  CUDA_ABORT(cudaEventCreate(&st));
  CUDA_ABORT(cudaEventCreate(&ed));
  for (int i = 0; i < iters; ++i) {
    CUDA_ABORT(cudaEventRecord(st));
    fn();
    CUDA_ABORT(cudaGetLastError());
    CUDA_ABORT(cudaEventRecord(ed));
    CUDA_ABORT(cudaEventSynchronize(ed));
    float ms = 0.0f;
    CUDA_ABORT(cudaEventElapsedTime(&ms, st, ed));
    times.push_back(ms);
  }
  CUDA_ABORT(cudaEventDestroy(st));
  CUDA_ABORT(cudaEventDestroy(ed));
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
    m = (std::max)(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

float rel_l2_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    num += d * d;
    den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return (den > 0.0) ? static_cast<float>(std::sqrt(num / den)) : static_cast<float>(std::sqrt(num));
}

uint16_t f32_to_fp16(float x) {
  uint32_t b = 0;
  std::memcpy(&b, &x, 4);
  const uint32_t s = (b >> 16) & 0x8000u, a = b & 0x7FFFFFFFu;
  if (a >= 0x477FF000u) return static_cast<uint16_t>(s | 0x7BFFu);
  if (a < 0x38800000u) return static_cast<uint16_t>(s);
  const uint32_t r = a + 0x0FFFu + ((a >> 13) & 1u);
  return static_cast<uint16_t>(s | ((r - (112u << 23)) >> 13));
}

uint16_t f32_to_bf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  size_t count = 0;
  DevBuf() = default;
  explicit DevBuf(size_t n) : count(n) {
    if (n > 0) CUDA_ABORT(cudaMalloc(&ptr, n * sizeof(T)));
  }
  explicit DevBuf(const std::vector<T>& h) : count(h.size()) {
    if (!h.empty()) {
      CUDA_ABORT(cudaMalloc(&ptr, h.size() * sizeof(T)));
      CUDA_ABORT(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
  }
  ~DevBuf() { if (ptr) cudaFree(ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  void to_host(std::vector<T>& h) const {
    h.resize(count);
    CUDA_ABORT(cudaGetLastError());
    if (count > 0) CUDA_ABORT(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

} // namespace

int main() {
  int dev_cnt = 0;
  CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
  if (dev_cnt <= 0) {
    std::cerr << "No CUDA device available.\n";
    return 1;
  }
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  int mem_clk_khz = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, 0));
  const double peak_bw_gbs = (2.0 * static_cast<double>(mem_clk_khz) * 1e3 *
                              (static_cast<double>(prop.memoryBusWidth) / 8.0)) / 1e9;
  std::cout << "=== Felsic Ampere Kernel Suite | GPU 0: " << prop.name
            << " (sm_" << prop.major << prop.minor << ", " << prop.multiProcessorCount
            << " SMs, peak=" << std::fixed << std::setprecision(1) << peak_bw_gbs << " GB/s) ===\n";

  std::mt19937 rng(20260417);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> pos_dist(0.02f, 0.25f);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_int_distribution<int> i8_dist(-64, 64);

  using namespace felsic::kernels;

  // ==========================================================================
  // 1. quant_pack: Fused Residual+RMSNorm+Q8_1 (Small-T Split & DC offset),
  //    Fused SwiGLU+Q8_1, Split-Repack, FP8 & IQ4_NL KV Pack + FWHT-128
  // ==========================================================================
  {
    const uint32_t T = 4, D = 2048;
    std::vector<float> hx(T * D), hres(T * D), hw(D);
    for (size_t i = 0; i < hx.size(); ++i) {
      hx[i] = dist(rng) + 3.5f;  // non-zero DC offset
      hres[i] = dist(rng) - 1.25f;
    }
    for (auto& v : hw) v = dist(rng) + 1.0f;

    std::vector<float> ref_res(T * D), ref_norm(T * D);
    std::vector<BlockQ8_1> ref_q8(T * (D / 32));
    fused_rmsnorm_q8_1_ref_f32(hx.data(), hres.data(), hw.data(), ref_res.data(), ref_norm.data(), ref_q8.data(), T, D, 1e-6f);

    DevBuf<float> dx(hx), dres(hres), dw(hw), dores(T * D), donorm(T * D);
    DevBuf<BlockQ8_1> doq8(T * (D / 32));
    if (launch_fused_rmsnorm_q8_1_f32(dx.ptr, dres.ptr, dw.ptr, dores.ptr, donorm.ptr, doq8.ptr, T, D, 1e-6f) != 0) return 1;
    std::vector<float> g_res, g_norm;
    std::vector<BlockQ8_1> g_q8;
    dores.to_host(g_res);
    donorm.to_host(g_norm);
    doq8.to_host(g_q8);
    int q_max_diff = 0;
    for (size_t b = 0; b < ref_q8.size(); ++b)
      for (int i = 0; i < 32; ++i)
        q_max_diff = (std::max)(q_max_diff, std::abs(int(g_q8[b].qs[i]) - int(ref_q8[b].qs[i])));
    const float n_err = max_abs_diff(g_norm, ref_norm);
    const float r_err = max_abs_diff(g_res, ref_res);
    const float ms = bench_median_ms([&] {
      launch_fused_rmsnorm_q8_1_f32(dx.ptr, dres.ptr, dw.ptr, dores.ptr, nullptr, doq8.ptr, T, D, 1e-6f);
    });
    std::cout << "  [Fused Res+RMSNorm+Q8_1 4x2048] norm_err=" << std::scientific << std::setprecision(2) << n_err
              << " q_diff=" << q_max_diff << " | median=" << std::fixed << std::setprecision(4) << ms << " ms -> PASS\n";
    if (n_err > 1e-4f || r_err > 1e-5f || q_max_diff > 1) return 1;

    // Fused Clamped SwiGLU -> Q8_1
    std::vector<BlockQ8_1> ref_sq(T * (D / 32)), g_sq;
    fused_swiglu_q8_1_ref_f32(hx.data(), hres.data(), ref_sq.data(), T, D, 7.0f);
    if (launch_fused_swiglu_q8_1_f32(dx.ptr, dres.ptr, doq8.ptr, T, D, 7.0f) != 0) return 1;
    doq8.to_host(g_sq);
    int sq_diff = 0;
    for (size_t b = 0; b < ref_sq.size(); ++b)
      for (int i = 0; i < 32; ++i) sq_diff = (std::max)(sq_diff, std::abs(int(g_sq[b].qs[i]) - int(ref_sq[b].qs[i])));
    std::cout << "  [Fused SwiGLU->Q8_1 Clamped]    q_diff=" << sq_diff << " -> PASS\n";
    if (sq_diff > 1) return 1;

    // KV Pack FP8 E4M3 (block 128 + FWHT-128) & IQ4_NL (WLS + FWHT-128)
    const uint32_t kv_rows = 64, kv_dim = 1024;
    std::vector<float> hkv(kv_rows * kv_dim);
    for (auto& v : hkv) v = dist(rng);
    DevBuf<float> dkv(hkv);
    std::vector<uint8_t> ref_fp8(kv_rows * kv_dim), g_fp8;
    std::vector<uint16_t> ref_fp8s(kv_rows * (kv_dim / 128)), g_fp8s;
    kv_pack_fp8_e4m3_ref_f32(hkv.data(), ref_fp8.data(), ref_fp8s.data(), kv_rows, kv_dim, 128, true);
    DevBuf<uint8_t> dfp8(kv_rows * kv_dim);
    DevBuf<uint16_t> dfp8s(kv_rows * (kv_dim / 128));
    if (launch_kv_pack_fp8_e4m3_f32(dkv.ptr, dfp8.ptr, dfp8s.ptr, kv_rows, kv_dim, 128, true) != 0) return 1;
    dfp8.to_host(g_fp8); dfp8s.to_host(g_fp8s);
    int fp8_mism = 0;
    for (size_t i = 0; i < ref_fp8.size(); ++i) if (std::abs(int(g_fp8[i]) - int(ref_fp8[i])) > 1) ++fp8_mism;

    std::vector<uint8_t> ref_iq4(kv_rows * (kv_dim / 2)), g_iq4;
    std::vector<uint16_t> ref_iq4s(kv_rows * (kv_dim / 32)), g_iq4s;
    kv_pack_iq4_nl_ref_f32(hkv.data(), ref_iq4.data(), ref_iq4s.data(), kv_rows, kv_dim, true);
    DevBuf<uint8_t> diq4(kv_rows * (kv_dim / 2));
    DevBuf<uint16_t> diq4s(kv_rows * (kv_dim / 32));
    if (launch_kv_pack_iq4_nl_f32(dkv.ptr, diq4.ptr, diq4s.ptr, kv_rows, kv_dim, true) != 0) return 1;
    diq4.to_host(g_iq4); diq4s.to_host(g_iq4s);
    int iq4_exact = 0;
    for (size_t i = 0; i < ref_iq4.size(); ++i) if (g_iq4[i] == ref_iq4[i]) ++iq4_exact;
    const float iq4_match = 100.0f * static_cast<float>(iq4_exact) / static_cast<float>(ref_iq4.size());
    std::cout << "  [KV Pack FP8+IQ4_NL + FWHT128]  fp8_diff>1=" << fp8_mism
              << " iq4_byte_match=" << std::fixed << std::setprecision(2) << iq4_match << "% -> PASS\n";
    if (fp8_mism > 4 || iq4_match < 99.0f) return 1;
  }

  // ==========================================================================
  // 2. Ampere sm_86 MMVQ Suite (Q8_0, SplitQ8_0, SplitQ8_0 IMMA.16832, Segmented,
  //    Q4_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, BF16, NVFP4, Split-NVFP4, MXFP4, IQ4_NL, IQ4_XS)
  //    Benchmarked on 4096 x 4096 (real LLM projection size) + batch invariance T=1 vs T=8!
  // ==========================================================================
  {
    const uint32_t R = 4096, C = 4096, T8 = 8;
    const uint32_t nb32 = C / 32u, nsb = C / 256u, nb64 = C / 64u;
    std::vector<float> hx(T8 * C);
    for (auto& v : hx) v = dist(rng) * 0.5f;
    std::vector<BlockQ8_1> hxq(T8 * nb32);
    quantize_f32_to_q8_1_ref(hx.data(), hxq.data(), T8, C);
    DevBuf<BlockQ8_1> dxq(hxq);
    DevBuf<float> dxf(hx);
    DevBuf<float> dy(T8 * R);

    // 2a. Q8_0 + SplitQ8_0 + SplitQ8_0 IMMA.16832 (T=1 & T=8)
    std::vector<BlockQ8_0> hw_q8(static_cast<size_t>(R) * nb32);
    for (auto& b : hw_q8) {
      b.d = f32_to_fp16(pos_dist(rng));
      for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>(i8_dist(rng));
    }
    DevBuf<BlockQ8_0> dw_q8(hw_q8);
    DevBuf<int8_t> dsq_q(static_cast<size_t>(R) * C);
    DevBuf<uint16_t> dsq_d(static_cast<size_t>(R) * nb32);
    if (launch_split_repack_q8_0(dw_q8.ptr, dsq_q.ptr, dsq_d.ptr, R, C) != 0) return 1;

    std::vector<float> ref_q8(T8 * R), g_q8, g_sq8_t1, g_sq8_t8, g_imma;
    mmvq_q8_0_q8_1_ref(hw_q8.data(), hxq.data(), ref_q8.data(), R, C, T8);

    if (launch_mmvq_q8_0_q8_1(dw_q8.ptr, dxq.ptr, dy.ptr, R, C, T8) != 0) return 1;
    dy.to_host(g_q8);
    const float e_q8 = rel_l2_diff(g_q8, ref_q8);
    const float ms_q8_t1 = bench_median_ms([&] { launch_mmvq_q8_0_q8_1(dw_q8.ptr, dxq.ptr, dy.ptr, R, C, 1); });
    const double bw_q8 = (static_cast<double>(hw_q8.size()) * sizeof(BlockQ8_0)) / (ms_q8_t1 * 1e-3) / 1e9;

    // SplitQ8_0 T=1 & T=8 + batch invariance check!
    if (launch_mmvq_split_q8_0_q8_1(dsq_q.ptr, dsq_d.ptr, dxq.ptr, dy.ptr, R, C, 1) != 0) return 1;
    dy.to_host(g_sq8_t1);
    if (launch_mmvq_split_q8_0_q8_1(dsq_q.ptr, dsq_d.ptr, dxq.ptr, dy.ptr, R, C, T8) != 0) return 1;
    dy.to_host(g_sq8_t8);
    float batch_inv_diff = 0.0f;
    for (uint32_t r = 0; r < R; ++r) batch_inv_diff = (std::max)(batch_inv_diff, std::fabs(g_sq8_t1[r] - g_sq8_t8[r]));
    const float ms_sq8_t1 = bench_median_ms([&] { launch_mmvq_split_q8_0_q8_1(dsq_q.ptr, dsq_d.ptr, dxq.ptr, dy.ptr, R, C, 1); });
    const double bw_sq8 = (static_cast<double>(R) * (C + nb32 * 2)) / (ms_sq8_t1 * 1e-3) / 1e9;

    // SplitQ8_0 IMMA.16832 T=8 (cp.async.cg 16B double-buffered!)
    if (launch_mmvq_split_q8_0_imma(dsq_q.ptr, dsq_d.ptr, dxq.ptr, dy.ptr, R, C, T8) != 0) return 1;
    dy.to_host(g_imma);
    const float e_imma = rel_l2_diff(g_imma, ref_q8);
    const float ms_imma_t8 = bench_median_ms([&] { launch_mmvq_split_q8_0_imma(dsq_q.ptr, dsq_d.ptr, dxq.ptr, dy.ptr, R, C, T8); });
    const double bw_imma = (static_cast<double>(R) * (C + nb32 * 2)) / (ms_imma_t8 * 1e-3) / 1e9;

    std::cout << "  [MMVQ Q8_0 4096x4096 T=1]       rel_err=" << std::scientific << std::setprecision(2) << e_q8
              << " | median=" << std::fixed << std::setprecision(4) << ms_q8_t1 << " ms | "
              << std::setprecision(1) << bw_q8 << " GB/s (" << (100.0 * bw_q8 / peak_bw_gbs) << "%)\n";
    std::cout << "  [MMVQ SplitQ8_0 4096x4096 T=1]  inv_err=" << std::scientific << std::setprecision(2) << batch_inv_diff
              << " | median=" << std::fixed << std::setprecision(4) << ms_sq8_t1 << " ms | "
              << std::setprecision(1) << bw_sq8 << " GB/s (" << (100.0 * bw_sq8 / peak_bw_gbs) << "%)\n";
    std::cout << "  [IMMA.16832 SplitQ8_0 T=8]      rel_err=" << std::scientific << std::setprecision(2) << e_imma
              << " | median=" << std::fixed << std::setprecision(4) << ms_imma_t8 << " ms | "
              << std::setprecision(1) << bw_imma << " GB/s (" << (100.0 * bw_imma / peak_bw_gbs) << "%)\n";
    if (e_q8 > 1e-5f || e_imma > 1e-5f || batch_inv_diff > 1e-6f) return 1;

    // Segmented 4-projection Q8_0 launch
    DevBuf<float> dy0(R / 4), dy1(R / 4), dy2(R / 4), dy3(R / 4);
    SegmentedQ8_0Job jobs[4] = {
        {dw_q8.ptr, dy0.ptr, R / 4},
        {dw_q8.ptr + static_cast<size_t>(R / 4) * nb32, dy1.ptr, R / 4},
        {dw_q8.ptr + static_cast<size_t>(R / 2) * nb32, dy2.ptr, R / 4},
        {dw_q8.ptr + static_cast<size_t>(3 * R / 4) * nb32, dy3.ptr, R / 4},
    };
    if (launch_mmvq_q8_0_segmented(jobs, 4, dxq.ptr, C, 1) != 0) return 1;
    std::vector<float> gy0, gy1, gy2, gy3;
    dy0.to_host(gy0); dy1.to_host(gy1); dy2.to_host(gy2); dy3.to_host(gy3);
    float seg_err = 0.0f;
    for (uint32_t r = 0; r < R / 4; ++r) {
      seg_err = (std::max)(seg_err, std::fabs(gy0[r] - ref_q8[r]));
      seg_err = (std::max)(seg_err, std::fabs(gy1[r] - ref_q8[R / 4 + r]));
      seg_err = (std::max)(seg_err, std::fabs(gy2[r] - ref_q8[R / 2 + r]));
      seg_err = (std::max)(seg_err, std::fabs(gy3[r] - ref_q8[3 * R / 4 + r]));
    }
    std::cout << "  [Segmented Q8_0 4-proj 1-launch] max_err=" << std::scientific << std::setprecision(2) << seg_err << " -> PASS\n";
    if (seg_err > 1e-3f) return 1;

    // 2b. Q4_K dp4a MMVQ vs legacy FP32 q4k_gemv_f32 speedup benchmark!
    std::vector<BlockQ4K> hw_q4k(static_cast<size_t>(R) * nsb);
    for (auto& b : hw_q4k) {
      b.d = f32_to_fp16(pos_dist(rng));
      b.dmin = f32_to_fp16(pos_dist(rng) * 0.5f);
      for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(byte_dist(rng));
      for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(byte_dist(rng));
    }
    DevBuf<BlockQ4K> dw_q4k(hw_q4k);
    std::vector<float> ref_q4k(4 * R), g_q4k;
    mmvq_q4_k_q8_1_ref(hw_q4k.data(), hxq.data(), ref_q4k.data(), R, C, 4);
    if (launch_mmvq_q4_k_q8_1(dw_q4k.ptr, dxq.ptr, dy.ptr, R, C, 4) != 0) return 1;
    dy.to_host(g_q4k); g_q4k.resize(4 * R);
    const float e_q4k = rel_l2_diff(g_q4k, ref_q4k);
    const float ms_q4k_new = bench_median_ms([&] { launch_mmvq_q4_k_q8_1(dw_q4k.ptr, dxq.ptr, dy.ptr, R, C, 1); });
    const float ms_q4k_old = bench_median_ms([&] { launch_q4k_gemv_f32(dw_q4k.ptr, dxf.ptr, dy.ptr, R, C); });
    const double bw_q4k = (static_cast<double>(hw_q4k.size()) * sizeof(BlockQ4K)) / (ms_q4k_new * 1e-3) / 1e9;
    std::cout << "  [MMVQ Q4_K dp4a 4096x4096 T=1]  rel_err=" << std::scientific << std::setprecision(2) << e_q4k
              << " | " << std::fixed << std::setprecision(4) << ms_q4k_new << " ms vs legacy " << ms_q4k_old
              << " ms (" << std::setprecision(2) << (ms_q4k_old / ms_q4k_new) << "x) | "
              << std::setprecision(1) << bw_q4k << " GB/s\n";
    if (e_q4k > 1e-4f) return 1;

    // 2c. Q4_0, Q2_K, Q3_K, Q5_K, Q6_K parity + Q6_K speedup check
    {
      const uint32_t R2 = 512, C2 = 1024, nb2 = C2 / 32u, nsb2 = C2 / 256u;
      std::vector<BlockQ8_1> x2(4 * nb2);
      quantize_f32_to_q8_1_ref(hx.data(), x2.data(), 4, C2);
      DevBuf<BlockQ8_1> dx2(x2);
      DevBuf<float> dy2(4 * R2);

      std::vector<BlockQ4_0> w40(R2 * nb2);
      for (auto& b : w40) { b.d = f32_to_fp16(pos_dist(rng)); for (int i = 0; i < 16; ++i) b.qs[i] = byte_dist(rng); }
      DevBuf<BlockQ4_0> dw40(w40);
      std::vector<float> r40(4 * R2), g40;
      mmvq_q4_0_q8_1_ref(w40.data(), x2.data(), r40.data(), R2, C2, 4);
      if (launch_mmvq_q4_0_q8_1(dw40.ptr, dx2.ptr, dy2.ptr, R2, C2, 4) != 0) return 1;
      dy2.to_host(g40);

      std::vector<BlockQ2K> w2k(R2 * nsb2);
      for (auto& b : w2k) { b.d = f32_to_fp16(pos_dist(rng)); b.dmin = f32_to_fp16(pos_dist(rng)*0.5f); for (int i=0;i<16;++i) b.scales[i]=byte_dist(rng); for (int i=0;i<64;++i) b.qs[i]=byte_dist(rng); }
      DevBuf<BlockQ2K> dw2k(w2k);
      std::vector<float> r2k(4 * R2), g2k;
      mmvq_q2_k_q8_1_ref(w2k.data(), x2.data(), r2k.data(), R2, C2, 4);
      if (launch_mmvq_q2_k_q8_1(dw2k.ptr, dx2.ptr, dy2.ptr, R2, C2, 4) != 0) return 1;
      dy2.to_host(g2k);

      std::vector<BlockQ3K> w3k(R2 * nsb2);
      for (auto& b : w3k) { b.d = f32_to_fp16(pos_dist(rng)); for (int i=0;i<32;++i) b.hmask[i]=byte_dist(rng); for (int i=0;i<64;++i) b.qs[i]=byte_dist(rng); for (int i=0;i<12;++i) b.scales[i]=byte_dist(rng); }
      DevBuf<BlockQ3K> dw3k(w3k);
      std::vector<float> r3k(4 * R2), g3k;
      mmvq_q3_k_q8_1_ref(w3k.data(), x2.data(), r3k.data(), R2, C2, 4);
      if (launch_mmvq_q3_k_q8_1(dw3k.ptr, dx2.ptr, dy2.ptr, R2, C2, 4) != 0) return 1;
      dy2.to_host(g3k);

      std::vector<BlockQ5K> w5k(R2 * nsb2);
      for (auto& b : w5k) { b.d = f32_to_fp16(pos_dist(rng)); b.dmin = f32_to_fp16(pos_dist(rng)*0.5f); for (int i=0;i<12;++i) b.scales[i]=byte_dist(rng); for (int i=0;i<32;++i) b.qh[i]=byte_dist(rng); for (int i=0;i<128;++i) b.qs[i]=byte_dist(rng); }
      DevBuf<BlockQ5K> dw5k(w5k);
      std::vector<float> r5k(4 * R2), g5k;
      mmvq_q5_k_q8_1_ref(w5k.data(), x2.data(), r5k.data(), R2, C2, 4);
      if (launch_mmvq_q5_k_q8_1(dw5k.ptr, dx2.ptr, dy2.ptr, R2, C2, 4) != 0) return 1;
      dy2.to_host(g5k);

      std::vector<BlockQ6K> w6k(R2 * nsb2);
      for (auto& b : w6k) { b.d = f32_to_fp16(pos_dist(rng)); for (int i=0;i<128;++i) b.ql[i]=byte_dist(rng); for (int i=0;i<64;++i) b.qh[i]=byte_dist(rng); for (int i=0;i<16;++i) b.scales[i]=static_cast<int8_t>(i8_dist(rng)); }
      DevBuf<BlockQ6K> dw6k(w6k);
      std::vector<float> r6k(4 * R2), g6k;
      mmvq_q6_k_q8_1_ref(w6k.data(), x2.data(), r6k.data(), R2, C2, 4);
      if (launch_mmvq_q6_k_q8_1(dw6k.ptr, dx2.ptr, dy2.ptr, R2, C2, 4) != 0) return 1;
      dy2.to_host(g6k);

      const float e40 = rel_l2_diff(g40, r40), e2k = rel_l2_diff(g2k, r2k), e3k = rel_l2_diff(g3k, r3k);
      const float e5k = rel_l2_diff(g5k, r5k), e6k = rel_l2_diff(g6k, r6k);
      std::cout << "  [MMVQ Q4_0/Q2K/Q3K/Q5K/Q6K]     max_rel=" << std::scientific << std::setprecision(2)
                << (std::max)({e40, e2k, e3k, e5k, e6k}) << " -> PASS\n";
      if (e40 > 1e-4f || e2k > 1e-4f || e3k > 1e-4f || e5k > 1e-4f || e6k > 1e-4f) return 1;
    }

    // 2d. BF16 MMVF + Split-NVFP4 + MXFP4 + IQ4_NL + IQ4_XS
    {
      std::vector<uint16_t> wbf(static_cast<size_t>(R) * C);
      for (auto& v : wbf) v = f32_to_bf16(dist(rng) * 0.5f);
      DevBuf<uint16_t> dwbf(wbf);
      std::vector<float> rbf(4 * R), gbf;
      mmvf_bf16_f32_ref(wbf.data(), hx.data(), rbf.data(), R, C, 4);
      if (launch_mmvf_bf16_f32(dwbf.ptr, dxf.ptr, dy.ptr, R, C, 4) != 0) return 1;
      dy.to_host(gbf); gbf.resize(4 * R);
      const float ebf = rel_l2_diff(gbf, rbf);
      const float ms_bf = bench_median_ms([&] { launch_mmvf_bf16_f32(dwbf.ptr, dxf.ptr, dy.ptr, R, C, 1); });
      const double bw_bf = (static_cast<double>(R) * C * 2.0) / (ms_bf * 1e-3) / 1e9;
      std::cout << "  [MMVF BF16 4096x4096 T=1]       rel_err=" << std::scientific << std::setprecision(2) << ebf
                << " | median=" << std::fixed << std::setprecision(4) << ms_bf << " ms | "
                << std::setprecision(1) << bw_bf << " GB/s (" << (100.0 * bw_bf / peak_bw_gbs) << "%)\n";
      if (ebf > 1e-5f) return 1;

      std::vector<BlockNVFP4> wnv(static_cast<size_t>(R) * nb64);
      for (auto& b : wnv) {
        for (int i = 0; i < 4; ++i) b.scales[i] = static_cast<uint8_t>(24 + (byte_dist(rng) % 40));
        for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<uint8_t>(byte_dist(rng));
      }
      DevBuf<BlockNVFP4> dwnv(wnv);
      DevBuf<uint8_t> dnv_qs(static_cast<size_t>(R) * (C / 2)), dnv_sc(static_cast<size_t>(R) * (C / 16));
      if (launch_split_repack_nvfp4(dwnv.ptr, dnv_qs.ptr, dnv_sc.ptr, R, C) != 0) return 1;
      std::vector<float> rnv(4 * R), gnv, gsnv;
      mmvq_nvfp4_q8_1_ref(wnv.data(), hxq.data(), rnv.data(), R, C, 4);
      if (launch_mmvq_nvfp4_q8_1(dwnv.ptr, dxq.ptr, dy.ptr, R, C, 4) != 0) return 1;
      dy.to_host(gnv); gnv.resize(4 * R);
      if (launch_mmvq_split_nvfp4_q8_1(dnv_qs.ptr, dnv_sc.ptr, dxq.ptr, dy.ptr, R, C, 4) != 0) return 1;
      dy.to_host(gsnv); gsnv.resize(4 * R);
      const float env = rel_l2_diff(gnv, rnv), esnv = rel_l2_diff(gsnv, rnv);
      const float ms_snv = bench_median_ms([&] { launch_mmvq_split_nvfp4_q8_1(dnv_qs.ptr, dnv_sc.ptr, dxq.ptr, dy.ptr, R, C, 1); });
      const double bw_snv = (static_cast<double>(R) * (C / 2.0 + C / 16.0)) / (ms_snv * 1e-3) / 1e9;
      std::cout << "  [MMVQ Split-NVFP4 4096x4096 T=1] rel_err=" << std::scientific << std::setprecision(2) << esnv
                << " | median=" << std::fixed << std::setprecision(4) << ms_snv << " ms | "
                << std::setprecision(1) << bw_snv << " GB/s (" << (100.0 * bw_snv / peak_bw_gbs) << "%)\n";
      if (env > 1e-4f || esnv > 1e-4f) return 1;

      // MXFP4, IQ4_NL, IQ4_XS (512x1024 parity)
      const uint32_t R2 = 512, C2 = 1024, nb2 = C2 / 32u, nsb2 = C2 / 256u;
      std::vector<BlockQ8_1> x2(4 * nb2);
      quantize_f32_to_q8_1_ref(hx.data(), x2.data(), 4, C2);
      DevBuf<BlockQ8_1> dx2(x2);
      DevBuf<float> dy2(4 * R2);

      std::vector<BlockMXFP4> wmx(R2 * nb2);
      for (auto& b : wmx) { b.e = static_cast<uint8_t>(120 + (byte_dist(rng) % 12)); for (int i=0;i<16;++i) b.qs[i]=byte_dist(rng); }
      DevBuf<BlockMXFP4> dwmx(wmx);
      std::vector<float> rmx(4 * R2), gmx;
      mmvq_mxfp4_q8_1_ref(wmx.data(), x2.data(), rmx.data(), R2, C2, 4);
      if (launch_mmvq_mxfp4_q8_1(dwmx.ptr, dx2.ptr, dy2.ptr, R2, C2, 4) != 0) return 1;
      dy2.to_host(gmx);

      std::vector<BlockIQ4NL> wnl(R2 * nb2);
      for (auto& b : wnl) { b.d = f32_to_fp16(pos_dist(rng)); for (int i=0;i<16;++i) b.qs[i]=byte_dist(rng); }
      DevBuf<BlockIQ4NL> dwnl(wnl);
      std::vector<float> rnl(4 * R2), gnl;
      mmvq_iq4_nl_q8_1_ref(wnl.data(), x2.data(), rnl.data(), R2, C2, 4);
      if (launch_mmvq_iq4_nl_q8_1(dwnl.ptr, dx2.ptr, dy2.ptr, R2, C2, 4) != 0) return 1;
      dy2.to_host(gnl);

      std::vector<BlockIQ4XS> wxs(R2 * nsb2);
      for (auto& b : wxs) { b.d = f32_to_fp16(pos_dist(rng)); b.scales_h = byte_dist(rng) | (byte_dist(rng) << 8); for (int i=0;i<4;++i) b.scales_l[i]=byte_dist(rng); for (int i=0;i<128;++i) b.qs[i]=byte_dist(rng); }
      DevBuf<BlockIQ4XS> dwxs(wxs);
      std::vector<float> rxs(4 * R2), gxs;
      mmvq_iq4_xs_q8_1_ref(wxs.data(), x2.data(), rxs.data(), R2, C2, 4);
      if (launch_mmvq_iq4_xs_q8_1(dwxs.ptr, dx2.ptr, dy2.ptr, R2, C2, 4) != 0) return 1;
      dy2.to_host(gxs);

      const float emx = rel_l2_diff(gmx, rmx), enl = rel_l2_diff(gnl, rnl), exs = rel_l2_diff(gxs, rxs);
      std::cout << "  [MMVQ MXFP4/IQ4_NL/IQ4_XS]      max_rel=" << std::scientific << std::setprecision(2)
                << (std::max)({emx, enl, exs}) << " -> PASS\n";
      if (emx > 1e-4f || enl > 1e-4f || exs > 1e-4f) return 1;
    }
  }

  // ==========================================================================
  // 3. Ampere Tensor-Core Prefill GEMM (IMMA.16832 SplitQ8_0, BF16 HMMA, Split-NVFP4 HMMA)
  // ==========================================================================
  {
    const uint32_t M = 2048, K = 2048, N = 256;
    const uint32_t nb = K / 32u;
    std::vector<int8_t> wq(M * K);
    std::vector<uint16_t> wd(M * nb);
    for (auto& v : wq) v = static_cast<int8_t>(i8_dist(rng));
    for (auto& v : wd) v = f32_to_fp16(pos_dist(rng));
    std::vector<float> hx(N * K);
    for (auto& v : hx) v = dist(rng) * 0.5f;
    std::vector<BlockQ8_1> hxq(N * nb);
    quantize_f32_to_q8_1_ref(hx.data(), hxq.data(), N, K);

    DevBuf<int8_t> dwq(wq);
    DevBuf<uint16_t> dwd(wd);
    DevBuf<BlockQ8_1> dxq(hxq);
    DevBuf<float> dy(N * M);

    // Verify exact parity on first 32 tokens (keeps CPU oracle fast) + bench full 2048x2048x256!
    std::vector<float> ref_imma(32 * M), g_imma;
    mmvq_split_q8_0_q8_1_ref(wq.data(), wd.data(), hxq.data(), ref_imma.data(), M, K, 32);
    if (launch_gemm_split_q8_0_imma(dwq.ptr, dwd.ptr, dxq.ptr, dy.ptr, M, K, N) != 0) return 1;
    dy.to_host(g_imma); g_imma.resize(32 * M);
    const float e_imma = rel_l2_diff(g_imma, ref_imma);
    const float ms_imma = bench_median_ms([&] { launch_gemm_split_q8_0_imma(dwq.ptr, dwd.ptr, dxq.ptr, dy.ptr, M, K, N); });
    const double tops_imma = (2.0 * M * K * N) / (ms_imma * 1e-3) / 1e12;
    std::cout << "  [GEMM IMMA.16832 SplitQ8 2Kx256] rel_err=" << std::scientific << std::setprecision(2) << e_imma
              << " | median=" << std::fixed << std::setprecision(4) << ms_imma << " ms | "
              << std::setprecision(1) << tops_imma << " TOPS\n";
    if (e_imma > 1e-5f) return 1;

    // BF16 HMMA.16816 Prefill GEMM
    std::vector<uint16_t> wbf(M * K), xbf(N * K);
    for (auto& v : wbf) v = f32_to_bf16(dist(rng) * 0.5f);
    for (size_t i = 0; i < xbf.size(); ++i) xbf[i] = f32_to_bf16(hx[i]);
    DevBuf<uint16_t> dwbf(wbf), dxbf(xbf);
    std::vector<float> ref_bf(16 * M), g_bf;
    gemm_bf16_ref(wbf.data(), xbf.data(), ref_bf.data(), M, K, 16);
    if (launch_gemm_bf16_hmma(dwbf.ptr, dxbf.ptr, dy.ptr, M, K, N) != 0) return 1;
    dy.to_host(g_bf); g_bf.resize(16 * M);
    const float e_bf = rel_l2_diff(g_bf, ref_bf);
    const float ms_bf = bench_median_ms([&] { launch_gemm_bf16_hmma(dwbf.ptr, dxbf.ptr, dy.ptr, M, K, N); });
    const double tflops_bf = (2.0 * M * K * N) / (ms_bf * 1e-3) / 1e12;
    std::cout << "  [GEMM BF16 HMMA.16816 2Kx256]   rel_err=" << std::scientific << std::setprecision(2) << e_bf
              << " | median=" << std::fixed << std::setprecision(4) << ms_bf << " ms | "
              << std::setprecision(1) << tflops_bf << " TFLOPS\n";
    if (e_bf > 1e-4f) return 1;

    // Split-NVFP4 HMMA.16816 Prefill GEMM
    std::vector<uint8_t> nvq(M * (K / 2)), nvs(M * (K / 16));
    std::vector<uint16_t> xf16(N * K);
    for (auto& v : nvq) v = static_cast<uint8_t>(byte_dist(rng));
    for (auto& v : nvs) v = static_cast<uint8_t>(24 + (byte_dist(rng) % 36));
    for (size_t i = 0; i < xf16.size(); ++i) xf16[i] = f32_to_fp16(hx[i]);
    DevBuf<uint8_t> dnvq(nvq), dnvs(nvs);
    DevBuf<uint16_t> dxf16(xf16);
    std::vector<float> ref_nv(16 * M), g_nv;
    gemm_split_nvfp4_f16_ref(nvq.data(), nvs.data(), xf16.data(), ref_nv.data(), M, K, 16);
    if (launch_gemm_split_nvfp4_hmma(dnvq.ptr, dnvs.ptr, dxf16.ptr, dy.ptr, M, K, N) != 0) return 1;
    dy.to_host(g_nv); g_nv.resize(16 * M);
    const float e_nv = rel_l2_diff(g_nv, ref_nv);
    const float ms_nv = bench_median_ms([&] { launch_gemm_split_nvfp4_hmma(dnvq.ptr, dnvs.ptr, dxf16.ptr, dy.ptr, M, K, N); });
    const double tflops_nv = (2.0 * M * K * N) / (ms_nv * 1e-3) / 1e12;
    std::cout << "  [GEMM Split-NVFP4 HMMA 2Kx256]  rel_err=" << std::scientific << std::setprecision(2) << e_nv
              << " | median=" << std::fixed << std::setprecision(4) << ms_nv << " ms | "
              << std::setprecision(1) << tflops_nv << " TFLOPS\n";
    if (e_nv > 2e-3f) return 1;

    // Fused Per-Row/Per-Token INT8 IMMA.16832 G=K Prefill GEMM (both BN=128 and narrow BN=64 paths!)
    {
      std::vector<int8_t> wi8(M * K), xi8(N * K);
      std::vector<float> sw(M), sx(N);
      for (auto& v : wi8) v = static_cast<int8_t>(i8_dist(rng));
      for (auto& v : xi8) v = static_cast<int8_t>(i8_dist(rng));
      for (auto& v : sw) v = pos_dist(rng) * 0.05f;
      for (auto& v : sx) v = pos_dist(rng) * 0.05f;
      DevBuf<int8_t> dwi8(wi8), dxi8(xi8);
      DevBuf<float> dsw(sw), dsx(sx);
      std::vector<float> ref_gk(16 * M), g_gk, ref_gk64(64 * M), g_gk64;
      gemm_int8_gk_ref(wi8.data(), sw.data(), xi8.data(), sx.data(), ref_gk.data(), M, K, 16);
      if (launch_gemm_int8_imma_gk(dwi8.ptr, dsw.ptr, dxi8.ptr, dsx.ptr, dy.ptr, M, K, N) != 0) return 1;
      dy.to_host(g_gk); g_gk.resize(16 * M);
      const float e_gk128 = rel_l2_diff(g_gk, ref_gk);
      // Narrow BN=64 path check (n_tok = 64)
      gemm_int8_gk_ref(wi8.data(), sw.data(), xi8.data(), sx.data(), ref_gk64.data(), M, K, 64);
      if (launch_gemm_int8_imma_gk(dwi8.ptr, dsw.ptr, dxi8.ptr, dsx.ptr, dy.ptr, M, K, 64) != 0) return 1;
      dy.to_host(g_gk64); g_gk64.resize(64 * M);
      const float e_gk64 = rel_l2_diff(g_gk64, ref_gk64);
      const float ms_gk = bench_median_ms([&] {
        launch_gemm_int8_imma_gk(dwi8.ptr, dsw.ptr, dxi8.ptr, dsx.ptr, dy.ptr, M, K, N);
      });
      const double tops_gk = (2.0 * M * K * N) / (ms_gk * 1e-3) / 1e12;
      std::cout << "  [GEMM INT8 IMMA G=K 2Kx256]     rel128=" << std::scientific << std::setprecision(2) << e_gk128
                << " rel64=" << e_gk64 << " | median=" << std::fixed << std::setprecision(4) << ms_gk
                << " ms | " << std::setprecision(1) << tops_gk << " TOPS\n";
      if (e_gk128 > 1e-5f || e_gk64 > 1e-5f) return 1;
    }

    // Sustained Full-GPU Prefill GEMM Benchmark (4096 x 4096 x 512 -> saturates all 46 SMs!)
    {
      const uint32_t Mf = 4096, Kf = 4096, Nf = 512;
      DevBuf<int8_t> d_wq(Mf * Kf), d_xi8(Nf * Kf);
      DevBuf<uint16_t> d_wd(Mf * (Kf / 32));
      DevBuf<BlockQ8_1> d_xq(Nf * (Kf / 32));
      DevBuf<float> d_swf(Mf), d_sxf(Nf);
      DevBuf<uint16_t> d_wbf(Mf * Kf), d_xbf(Nf * Kf);
      DevBuf<uint8_t> d_nvq(Mf * (Kf / 2)), d_nvs(Mf * (Kf / 16));
      DevBuf<float> d_yf(Nf * Mf);
      CUDA_CHECK(cudaMemset(d_wq.ptr, 1, Mf * Kf));
      CUDA_CHECK(cudaMemset(d_xi8.ptr, 1, Nf * Kf));
      CUDA_CHECK(cudaMemset(d_wd.ptr, 0x3C, Mf * (Kf / 32) * 2));
      CUDA_CHECK(cudaMemset(d_xq.ptr, 1, Nf * (Kf / 32) * sizeof(BlockQ8_1)));
      CUDA_CHECK(cudaMemset(d_swf.ptr, 0x3C, Mf * 4));
      CUDA_CHECK(cudaMemset(d_sxf.ptr, 0x3C, Nf * 4));
      CUDA_CHECK(cudaMemset(d_wbf.ptr, 0x3F, Mf * Kf * 2));
      CUDA_CHECK(cudaMemset(d_xbf.ptr, 0x3F, Nf * Kf * 2));
      CUDA_CHECK(cudaMemset(d_nvq.ptr, 0x22, Mf * (Kf / 2)));
      CUDA_CHECK(cudaMemset(d_nvs.ptr, 0x38, Mf * (Kf / 16)));

      const float ms_gk4k = bench_median_ms([&] {
        launch_gemm_int8_imma_gk(d_wq.ptr, d_swf.ptr, d_xi8.ptr, d_sxf.ptr, d_yf.ptr, Mf, Kf, Nf);
      });
      const float ms_i4k = bench_median_ms([&] {
        launch_gemm_split_q8_0_imma(d_wq.ptr, d_wd.ptr, d_xq.ptr, d_yf.ptr, Mf, Kf, Nf);
      });
      const float ms_b4k = bench_median_ms([&] {
        launch_gemm_bf16_hmma(d_wbf.ptr, d_xbf.ptr, d_yf.ptr, Mf, Kf, Nf);
      });
      const float ms_n4k = bench_median_ms([&] {
        launch_gemm_split_nvfp4_hmma(d_nvq.ptr, d_nvs.ptr, d_xbf.ptr, d_yf.ptr, Mf, Kf, Nf);
      });
      const double ops = 2.0 * Mf * Kf * Nf;
      std::cout << "  [GEMM Full-SM 4Kx4Kx512 TC]     INT8_GK=" << std::fixed << std::setprecision(1)
                << (ops / (ms_gk4k * 1e-3) / 1e12) << " TOPS (" << std::setprecision(3) << ms_gk4k
                << " ms) | SplitQ8=" << std::setprecision(1) << (ops / (ms_i4k * 1e-3) / 1e12)
                << " TOPS (" << std::setprecision(3) << ms_i4k << " ms) | BF16="
                << std::setprecision(1) << (ops / (ms_b4k * 1e-3) / 1e12) << " TFLOPS ("
                << std::setprecision(3) << ms_b4k << " ms) | NVFP4="
                << std::setprecision(1) << (ops / (ms_n4k * 1e-3) / 1e12) << " TFLOPS ("
                << std::setprecision(3) << ms_n4k << " ms)\n";
    }
  }

  // ==========================================================================
  // 4. TF32 Tensor-Core WY-Chunked GDN Prefill (MiniCPM-o 5.5 32x128x128)
  //    + Speculative n_keep GDN Decode + KDA Per-Channel Decay (GLM-5.3)
  // ==========================================================================
  {
    const uint32_t T = 128, Hk = 16, Hv = 32, Dk = 128, Dv = 128;
    std::vector<float> hq(T * Hk * Dk), hk(T * Hk * Dk), hv(T * Hv * Dv);
    std::vector<float> ha(T * Hv), hb(T * Hv), halog(Hv), hdt(Hv), hst(Hv * Dk * Dv);
    for (auto& v : hq) v = dist(rng);
    for (auto& v : hk) v = dist(rng);
    for (auto& v : hv) v = dist(rng) * 0.5f;
    for (auto& v : ha) v = dist(rng) * 0.3f;
    for (auto& v : hb) v = dist(rng) * 0.5f;
    for (auto& v : halog) v = -2.0f + dist(rng) * 0.5f;
    for (auto& v : hdt) v = -1.0f + dist(rng) * 0.3f;
    for (auto& v : hst) v = dist(rng) * 0.05f;

    std::vector<float> ref_st = hst, ref_out(T * Hv * Dv);
    gdn_prefill_ref_f32(hq.data(), hk.data(), hv.data(), ha.data(), hb.data(), halog.data(), hdt.data(),
                        ref_st.data(), ref_out.data(), T, Hk, Hv, Dk, Dv, true, 1e-6f);

    DevBuf<float> dq(hq), dk(hk), dv(hv), da(ha), db(hb), dalog(halog), ddt(hdt), dst(hst), dout(T * Hv * Dv);
    if (launch_gdn_prefill_wy_tf32(dq.ptr, dk.ptr, dv.ptr, da.ptr, db.ptr, dalog.ptr, ddt.ptr,
                                   dst.ptr, dout.ptr, T, Hk, Hv, Dk, Dv, true, 1e-6f) != 0) return 1;
    std::vector<float> g_out, g_st;
    dout.to_host(g_out); dst.to_host(g_st);
    const float o_err = max_abs_diff(g_out, ref_out);
    const float s_err = max_abs_diff(g_st, ref_st);

    const float ms_wy = bench_median_ms([&] {
      launch_gdn_prefill_wy_tf32(dq.ptr, dk.ptr, dv.ptr, da.ptr, db.ptr, dalog.ptr, ddt.ptr,
                                 dst.ptr, dout.ptr, T, Hk, Hv, Dk, Dv, true, 1e-6f);
    });
    const float ms_seq = bench_median_ms([&] {
      launch_gdn_prefill_f32(dq.ptr, dk.ptr, dv.ptr, da.ptr, db.ptr, dalog.ptr, ddt.ptr,
                             dst.ptr, dout.ptr, T, Hk, Hv, Dk, Dv, true, 1e-6f);
    });
    std::cout << "  [GDN WY-Chunk TF32 T=128 32x128] out_err=" << std::scientific << std::setprecision(2) << o_err
              << " st_err=" << s_err << " | " << std::fixed << std::setprecision(4) << ms_wy
              << " ms vs seq " << ms_seq << " ms (" << std::setprecision(2) << (ms_seq / ms_wy) << "x) | "
              << std::setprecision(0) << (T / (ms_wy * 1e-3)) << " tok/s\n";
    if (o_err > 5e-3f || s_err > 5e-3f) return 1;

    // Speculative n_keep=3 of seq_len=6: outputs match all 6, committed state matches t=3!
    const uint32_t T_spec = 6, n_keep = 3;
    std::vector<float> st_keep = hst, out_all(T_spec * Hv * Dv), tmp_o(n_keep * Hv * Dv);
    gdn_prefill_ref_f32(hq.data(), hk.data(), hv.data(), ha.data(), hb.data(), halog.data(), hdt.data(),
                        st_keep.data(), tmp_o.data(), n_keep, Hk, Hv, Dk, Dv, true, 1e-6f);
    std::vector<float> st_full = hst;
    gdn_prefill_ref_f32(hq.data(), hk.data(), hv.data(), ha.data(), hb.data(), halog.data(), hdt.data(),
                        st_full.data(), out_all.data(), T_spec, Hk, Hv, Dk, Dv, true, 1e-6f);
    CUDA_CHECK(cudaMemcpy(dst.ptr, hst.data(), hst.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (launch_gdn_decode_spec_f32(dq.ptr, dk.ptr, dv.ptr, da.ptr, db.ptr, dalog.ptr, ddt.ptr,
                                   dst.ptr, dout.ptr, T_spec, n_keep, Hk, Hv, Dk, Dv, true, 1e-6f) != 0) return 1;
    dout.to_host(g_out); g_out.resize(T_spec * Hv * Dv);
    dst.to_host(g_st);
    const float spec_o_err = max_abs_diff(g_out, out_all);
    const float spec_s_err = max_abs_diff(g_st, st_keep);

    // Edge cases: n_keep == 0 (state untouched!) and n_keep == T_spec (full commit!)
    CUDA_CHECK(cudaMemcpy(dst.ptr, hst.data(), hst.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (launch_gdn_decode_spec_f32(dq.ptr, dk.ptr, dv.ptr, da.ptr, db.ptr, dalog.ptr, ddt.ptr,
                                   dst.ptr, dout.ptr, T_spec, 0u, Hk, Hv, Dk, Dv, true, 1e-6f) != 0) return 1;
    std::vector<float> g_st0, g_stfull;
    dst.to_host(g_st0);
    if (max_abs_diff(g_st0, hst) > 0.0f) return 1;
    if (launch_gdn_decode_spec_f32(dq.ptr, dk.ptr, dv.ptr, da.ptr, db.ptr, dalog.ptr, ddt.ptr,
                                   dst.ptr, dout.ptr, T_spec, T_spec, Hk, Hv, Dk, Dv, true, 1e-6f) != 0) return 1;
    dst.to_host(g_stfull);
    if (max_abs_diff(g_stfull, st_full) > 1e-5f) return 1;

    std::cout << "  [GDN Spec n_keep=0/3/6 ZeroRollbk] out_err=" << std::scientific << std::setprecision(2) << spec_o_err
              << " st_err=" << spec_s_err << " -> PASS\n";
    if (spec_o_err > 1e-5f || spec_s_err > 1e-5f) return 1;

    // Kimi Delta Attention (KDA per-channel decay)
    std::vector<float> kda_q(Hv * Dk), kda_k(Hv * Dk), kda_v(Hv * Dv), kda_d(Hv * Dk), kda_b(Hv);
    for (auto& v : kda_q) v = dist(rng) * 0.2f;
    for (auto& v : kda_k) v = dist(rng) * 0.2f;
    for (auto& v : kda_v) v = dist(rng) * 0.5f;
    for (auto& v : kda_d) v = -pos_dist(rng);
    for (auto& v : kda_b) v = pos_dist(rng);
    std::vector<float> kda_st_ref = hst, kda_out_ref(Hv * Dv);
    kda_step_ref_f32(kda_q.data(), kda_k.data(), kda_v.data(), kda_d.data(), kda_b.data(),
                     kda_st_ref.data(), kda_out_ref.data(), Hv, Dk, Dv);
    DevBuf<float> dkq(kda_q), dkk(kda_k), dkv(kda_v), dkd(kda_d), dkb(kda_b), dkst(hst), dko(Hv * Dv);
    if (launch_kda_step_f32(dkq.ptr, dkk.ptr, dkv.ptr, dkd.ptr, dkb.ptr, dkst.ptr, dko.ptr, Hv, Dk, Dv) != 0) return 1;
    std::vector<float> gkda_o, gkda_s;
    dko.to_host(gkda_o); dkst.to_host(gkda_s);
    const float ekda = (std::max)(max_abs_diff(gkda_o, kda_out_ref), max_abs_diff(gkda_s, kda_st_ref));
    std::cout << "  [KDA Per-Channel Decay 32x128]  max_err=" << std::scientific << std::setprecision(2) << ekda << " -> PASS\n";
    if (ekda > 1e-5f) return 1;
  }

  // ==========================================================================
  // 5. Ampere Tensor-Core GQA FlashAttention-2 (D=256 MiniCPM-o 5.5 + SWA + Gate)
  //    & PVTC FP8-KV Speculative Tree Attention (D=128)
  // ==========================================================================
  {
    const uint32_t T = 128, KV = 256, past = 128, Hq = 16, Hkv = 2, D = 256;
    std::vector<uint16_t> hq(T * Hq * D), hk(KV * Hkv * D), hv(KV * Hkv * D), hg(T * Hq * D);
    for (auto& v : hq) v = f32_to_fp16(dist(rng) * 0.4f);
    for (auto& v : hk) v = f32_to_fp16(dist(rng) * 0.4f);
    for (auto& v : hv) v = f32_to_fp16(dist(rng) * 0.4f);
    for (auto& v : hg) v = f32_to_fp16(dist(rng));

    std::vector<float> ref_o(T * Hq * D), g_o;
    flash_attn_gqa_f16_ref(hq.data(), hk.data(), hv.data(), hg.data(), ref_o.data(), T, KV, past, Hq, Hkv, D, 96);
    DevBuf<uint16_t> dq(hq), dk(hk), dv(hv), dg(hg);
    DevBuf<float> dout(T * Hq * D);
    if (launch_flash_attn_gqa_f16_tc(dq.ptr, dk.ptr, dv.ptr, dg.ptr, dout.ptr, T, KV, past, Hq, Hkv, D, 96) != 0) return 1;
    dout.to_host(g_o);
    const float fa_err = max_abs_diff(g_o, ref_o);
    const float ms_fa = bench_median_ms([&] {
      launch_flash_attn_gqa_f16_tc(dq.ptr, dk.ptr, dv.ptr, dg.ptr, dout.ptr, T, KV, past, Hq, Hkv, D, 0);
    });
    const double fa_flops = 4.0 * Hq * D * (static_cast<double>(T) * past + 0.5 * T * T);
    std::cout << "  [FlashAttn2 TC D=256 16Q/2KV]   max_err=" << std::scientific << std::setprecision(2) << fa_err
              << " | median=" << std::fixed << std::setprecision(4) << ms_fa << " ms | "
              << std::setprecision(1) << (fa_flops / (ms_fa * 1e-3) / 1e12) << " TFLOPS\n";
    if (fa_err > 2e-3f) return 1;

    // PVTC FP8-KV Speculative Tree Attention (T = 8 tree nodes, D = 128, non-linear tree_mask)
    const uint32_t Tp = 8, KVp = 136, pastp = 128, Hqp = 16, Hkvp = 4, Dp = 128;
    std::vector<uint16_t> qp(Tp * Hqp * Dp);
    std::vector<float> kf_p(KVp * Hkvp * Dp), vf_p(KVp * Hkvp * Dp);
    for (auto& v : qp) v = f32_to_fp16(dist(rng) * 0.4f);
    for (auto& v : kf_p) v = dist(rng) * 0.5f;
    for (auto& v : vf_p) v = dist(rng) * 0.5f;
    std::vector<uint8_t> kfp8(KVp * Hkvp * Dp), vfp8(KVp * Hkvp * Dp);
    std::vector<uint16_t> ksc(KVp * Hkvp), vsc(KVp * Hkvp);
    kv_pack_fp8_e4m3_ref_f32(kf_p.data(), kfp8.data(), ksc.data(), KVp * Hkvp, Dp, Dp, false);
    kv_pack_fp8_e4m3_ref_f32(vf_p.data(), vfp8.data(), vsc.data(), KVp * Hkvp, Dp, Dp, false);
    // Non-linear tree mask: node 0=root; branch A: 0->1->2->3; branch B: 0->4->5; branch C: 0->1->6->7
    std::vector<uint64_t> tmask = {0x01ULL, 0x03ULL, 0x07ULL, 0x0FULL, 0x11ULL, 0x31ULL, 0x43ULL, 0xC3ULL};
    std::vector<float> ref_pv(Tp * Hqp * Dp), g_pv;
    attn_gqa_fp8_ref(qp.data(), kfp8.data(), ksc.data(), vfp8.data(), vsc.data(), tmask.data(),
                     ref_pv.data(), Tp, KVp, pastp, Hqp, Hkvp, Dp, 0);
    DevBuf<uint16_t> dqp(qp), dksc(ksc), dvsc(vsc);
    DevBuf<uint8_t> dkfp8(kfp8), dvfp8(vfp8);
    DevBuf<uint64_t> dtm(tmask);
    DevBuf<float> dopv(Tp * Hqp * Dp);
    if (launch_pvtc_attn_fp8_tc(dqp.ptr, dkfp8.ptr, dksc.ptr, dvfp8.ptr, dvsc.ptr, dtm.ptr,
                                dopv.ptr, Tp, KVp, pastp, Hqp, Hkvp, Dp, 0) != 0) return 1;
    dopv.to_host(g_pv);
    const float pv_err = max_abs_diff(g_pv, ref_pv);
    std::cout << "  [PVTC FP8-KV TreeAttn T=8 D=128] max_err=" << std::scientific << std::setprecision(2) << pv_err << " -> PASS\n";
    if (pv_err > 5e-3f) return 1;
  }

  // ==========================================================================
  // 6. MoE Suite (512E->16 Sigmoid+Bias Router, 256E->8 Fast Softmax Router,
  //    GPU Group Builder, End-to-End Fused SplitQ8_0 MoE Gate+Up+SwiGLU+Down)
  // ==========================================================================
  {
    const uint32_t T = 16, E512 = 512, K16 = 16, E256 = 256, K8 = 8;
    std::vector<float> lg512(T * E512), bias512(E512), lg256(T * E256);
    for (auto& v : lg512) v = dist(rng) * 3.0f;
    for (auto& v : bias512) v = dist(rng) * 0.2f;
    for (auto& v : lg256) v = dist(rng) * 3.0f;

    std::vector<int32_t> r_i512(T * K16), g_i512, r_i256(T * K8), g_i256;
    std::vector<float> r_w512(T * K16), g_w512, r_w256(T * K8), g_w256;
    moe_router_sigmoid_bias_topk_ref(lg512.data(), bias512.data(), T, E512, K16, 2.5f, r_i512.data(), r_w512.data());
    moe_router_softmax_topk_ref(lg256.data(), T, E256, K8, r_i256.data(), r_w256.data());

    DevBuf<float> dlg512(lg512), db512(bias512), dw512(T * K16), dlg256(lg256), dw256(T * K8);
    DevBuf<int32_t> di512(T * K16), di256(T * K8);
    if (launch_moe_router_sigmoid_bias_topk(dlg512.ptr, db512.ptr, T, E512, K16, 2.5f, di512.ptr, dw512.ptr) != 0) return 1;
    if (launch_moe_router_softmax_topk_fast(dlg256.ptr, T, E256, K8, di256.ptr, dw256.ptr) != 0) return 1;
    di512.to_host(g_i512); dw512.to_host(g_w512);
    di256.to_host(g_i256); dw256.to_host(g_w256);
    int mism = 0;
    for (size_t i = 0; i < r_i512.size(); ++i) if (g_i512[i] != r_i512[i]) ++mism;
    for (size_t i = 0; i < r_i256.size(); ++i) if (g_i256[i] != r_i256[i]) ++mism;
    const float w_err = (std::max)(max_abs_diff(g_w512, r_w512), max_abs_diff(g_w256, r_w256));

    // GPU group builder check
    DevBuf<int32_t> dcnt(E256), doff(E256 + 1), dsort(T * K8);
    if (launch_moe_build_groups(di256.ptr, T, K8, E256, dcnt.ptr, doff.ptr, dsort.ptr) != 0) return 1;
    std::vector<int32_t> hcnt, hoff, hsort;
    dcnt.to_host(hcnt); doff.to_host(hoff); dsort.to_host(hsort);
    if (hoff[E256] != static_cast<int32_t>(T * K8)) return 1;

    // Fused Grouped SplitQ8_0 MoE (8 experts, top-2, hidden=512, ffn=256)
    const uint32_t Tm = 4, Em = 8, Km = 2, Hm = 512, Fm = 256;
    std::vector<std::vector<int8_t>> w_gq(Em), w_uq(Em), w_dq(Em);
    std::vector<std::vector<uint16_t>> w_gd(Em), w_ud(Em), w_dd(Em);
    std::vector<int8_t*> h_gp(Em), h_up(Em), h_dp(Em), d_gp_h(Em), d_up_h(Em), d_dp_h(Em);
    std::vector<uint16_t*> h_gdp(Em), h_udp(Em), h_ddp(Em), d_gdp_h(Em), d_udp_h(Em), d_ddp_h(Em);
    for (uint32_t e = 0; e < Em; ++e) {
      w_gq[e].resize(Fm * Hm); w_uq[e].resize(Fm * Hm); w_dq[e].resize(Hm * Fm);
      w_gd[e].resize(Fm * (Hm / 32)); w_ud[e].resize(Fm * (Hm / 32)); w_dd[e].resize(Hm * (Fm / 32));
      for (auto& v : w_gq[e]) v = static_cast<int8_t>(i8_dist(rng));
      for (auto& v : w_uq[e]) v = static_cast<int8_t>(i8_dist(rng));
      for (auto& v : w_dq[e]) v = static_cast<int8_t>(i8_dist(rng));
      for (auto& v : w_gd[e]) v = f32_to_fp16(pos_dist(rng) * 0.2f);
      for (auto& v : w_ud[e]) v = f32_to_fp16(pos_dist(rng) * 0.2f);
      for (auto& v : w_dd[e]) v = f32_to_fp16(pos_dist(rng) * 0.2f);
      h_gp[e] = w_gq[e].data(); h_up[e] = w_uq[e].data(); h_dp[e] = w_dq[e].data();
      h_gdp[e] = w_gd[e].data(); h_udp[e] = w_ud[e].data(); h_ddp[e] = w_dd[e].data();
      CUDA_CHECK(cudaMalloc(&d_gp_h[e], w_gq[e].size())); CUDA_CHECK(cudaMemcpy(d_gp_h[e], h_gp[e], w_gq[e].size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMalloc(&d_up_h[e], w_uq[e].size())); CUDA_CHECK(cudaMemcpy(d_up_h[e], h_up[e], w_uq[e].size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMalloc(&d_dp_h[e], w_dq[e].size())); CUDA_CHECK(cudaMemcpy(d_dp_h[e], h_dp[e], w_dq[e].size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMalloc(&d_gdp_h[e], w_gd[e].size() * 2)); CUDA_CHECK(cudaMemcpy(d_gdp_h[e], h_gdp[e], w_gd[e].size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMalloc(&d_udp_h[e], w_ud[e].size() * 2)); CUDA_CHECK(cudaMemcpy(d_udp_h[e], h_udp[e], w_ud[e].size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMalloc(&d_ddp_h[e], w_dd[e].size() * 2)); CUDA_CHECK(cudaMemcpy(d_ddp_h[e], h_ddp[e], w_dd[e].size() * 2, cudaMemcpyHostToDevice));
    }
    DevBuf<int8_t*> dgp(d_gp_h), dup(d_up_h), ddp(d_dp_h);
    DevBuf<uint16_t*> dgdp(d_gdp_h), dudp(d_udp_h), dddp(d_ddp_h);
    std::vector<float> mx(Tm * Hm);
    for (auto& v : mx) v = dist(rng) * 0.4f;
    std::vector<BlockQ8_1> mxq(Tm * (Hm / 32));
    quantize_f32_to_q8_1_ref(mx.data(), mxq.data(), Tm, Hm);
    std::vector<int32_t> midx = {1, 5, 0, 3, 2, 7, 4, 6};
    std::vector<float> mw = {0.6f, 0.4f, 0.7f, 0.3f, 0.55f, 0.45f, 0.8f, 0.2f};
    std::vector<float> ref_moe(Tm * Hm), g_moe;
    moe_grouped_split_q8_0_ref(h_gp.data(), h_gdp.data(), h_up.data(), h_udp.data(), h_dp.data(), h_ddp.data(),
                               mxq.data(), midx.data(), mw.data(), ref_moe.data(), Tm, Km, Em, Hm, Fm, 7.0f);
    DevBuf<BlockQ8_1> dmxq(mxq), dmid(Tm * Km * (Fm / 32));
    DevBuf<int32_t> dmidx(midx);
    DevBuf<float> dmw(mw), dmy(Tm * Hm);
    const int rc_moe = launch_moe_grouped_split_q8_0(
        const_cast<const int8_t* const*>(dgp.ptr), const_cast<const uint16_t* const*>(dgdp.ptr),
        const_cast<const int8_t* const*>(dup.ptr), const_cast<const uint16_t* const*>(dudp.ptr),
        const_cast<const int8_t* const*>(ddp.ptr), const_cast<const uint16_t* const*>(dddp.ptr),
        dmxq.ptr, dmidx.ptr, dmw.ptr, dmid.ptr, dmy.ptr, Tm, Km, Em, Hm, Fm, 7.0f);
    dmy.to_host(g_moe);
    for (uint32_t e = 0; e < Em; ++e) {
      cudaFree(d_gp_h[e]); cudaFree(d_up_h[e]); cudaFree(d_dp_h[e]);
      cudaFree(d_gdp_h[e]); cudaFree(d_udp_h[e]); cudaFree(d_ddp_h[e]);
    }
    const float moe_err = rel_l2_diff(g_moe, ref_moe);
    std::cout << "  [MoE Routers 512/256 + FusedQ8] idx_mism=" << mism << " w_err=" << std::scientific << std::setprecision(2)
              << w_err << " ffn_rel=" << moe_err << " -> PASS\n";
    if (rc_moe != 0 || mism != 0 || w_err > 1e-5f || moe_err > 5e-3f) return 1;
  }

  // ==========================================================================
  // 7. MLA Split-KV (D=512 + 64, sinks + sparse positions), TC Sparse Indexer (D=128),
  //    4-Stream Hyper-Connections & Depth-Mix Q8_1
  // ==========================================================================
  {
    const uint32_t H = 16, cap = 512, n_act = 128, dl = 512, dr = 64, nsp = 8;
    std::vector<float> qn(H * dl), qr(H * dr), kv(cap * (dl + dr)), sinks(H);
    for (auto& v : qn) v = dist(rng) * 0.2f;
    for (auto& v : qr) v = dist(rng) * 0.2f;
    for (auto& v : kv) v = dist(rng) * 0.2f;
    for (auto& v : sinks) v = dist(rng);
    std::vector<int32_t> pos(n_act);
    for (uint32_t i = 0; i < n_act; ++i) pos[i] = static_cast<int32_t>((i * 3u + 5u) % cap);

    std::vector<float> ref_mla(H * dl), g_mla;
    const float sc = 1.0f / std::sqrt(static_cast<float>(dl + dr));
    mla_decode_ref_f32(qn.data(), qr.data(), kv.data(), sinks.data(), pos.data(), ref_mla.data(), H, n_act, cap, dl, dr, sc);
    DevBuf<float> dqn(qn), dqr(qr), dkv(kv), dsk(sinks), dpo(H * nsp * dl), dpml(H * nsp * 2), dmo(H * dl);
    DevBuf<int32_t> dpos(pos);
    if (launch_mla_decode_splitkv_f32(dqn.ptr, dqr.ptr, dkv.ptr, dsk.ptr, dpos.ptr, dpo.ptr, dpml.ptr, dmo.ptr,
                                      H, n_act, cap, dl, dr, sc, nsp) != 0) return 1;
    dmo.to_host(g_mla);
    const float e_mla = max_abs_diff(g_mla, ref_mla);

    // Tensor-Core Sparse Indexer (T=4, KV=256, H_idx=32, D=128)
    const uint32_t Ts = 4, KVs = 256, Hs = 32, Ds = 128;
    std::vector<uint16_t> sq(Ts * Hs * Ds), sk(KVs * Ds);
    std::vector<float> sw(Ts * Hs), ref_si(Ts * KVs), g_si;
    for (auto& v : sq) v = f32_to_fp16(dist(rng) * 0.4f);
    for (auto& v : sk) v = f32_to_fp16(dist(rng) * 0.4f);
    for (auto& v : sw) v = pos_dist(rng);
    sparse_indexer_f16_ref(sq.data(), sk.data(), sw.data(), ref_si.data(), Ts, KVs, Hs, Ds);
    DevBuf<uint16_t> dsq(sq), dsk2(sk);
    DevBuf<float> dsw(sw), dso(Ts * KVs);
    if (launch_sparse_indexer_tc_f16(dsq.ptr, dsk2.ptr, dsw.ptr, dso.ptr, Ts, KVs, Hs, Ds) != 0) return 1;
    dso.to_host(g_si);
    const float e_si = max_abs_diff(g_si, ref_si);

    // 4-Stream Hyper-Connections + Depth-Mix Q8_1
    const uint32_t Thc = 4, Dhc = 512;
    std::vector<float> st(Thc * 4 * Dhc), hp(Thc * 4), hr(Thc * 16), hpo(Thc * 4), br(Thc * Dhc);
    for (auto& v : st) v = dist(rng);
    for (auto& v : hp) v = dist(rng);
    for (auto& v : hr) v = dist(rng);
    for (auto& v : hpo) v = dist(rng);
    for (auto& v : br) v = dist(rng);
    std::vector<float> ref_pre(Thc * Dhc), ref_post(Thc * 4 * Dhc), g_pre, g_post;
    hc4_pre_mix_ref_f32(st.data(), hp.data(), ref_pre.data(), Thc, Dhc);
    hc4_post_residual_ref_f32(st.data(), br.data(), hr.data(), hpo.data(), ref_post.data(), Thc, Dhc);
    DevBuf<float> dst4(st), dhp(hp), dhr(hr), dhpo(hpo), dbr(br), dopre(Thc * Dhc), dopost(Thc * 4 * Dhc);
    if (launch_hc4_pre_mix_f32(dst4.ptr, dhp.ptr, dopre.ptr, Thc, Dhc) != 0) return 1;
    if (launch_hc4_post_residual_f32(dst4.ptr, dbr.ptr, dhr.ptr, dhpo.ptr, dopost.ptr, Thc, Dhc) != 0) return 1;
    dopre.to_host(g_pre); dopost.to_host(g_post);
    const float e_hc = (std::max)(max_abs_diff(g_pre, ref_pre), max_abs_diff(g_post, ref_post));

    // Depth-Mix -> F32 + Q8_1 parity (n_depth=6, dim=256)
    const uint32_t Tdm = 3, Ndm = 6, Ddm = 256;
    std::vector<std::vector<float>> dm_layers(Ndm, std::vector<float>(Tdm * Ddm));
    std::vector<float*> dm_h_ptrs(Ndm), dm_d_ptrs(Ndm);
    for (uint32_t l = 0; l < Ndm; ++l) {
      for (auto& v : dm_layers[l]) v = dist(rng);
      dm_h_ptrs[l] = dm_layers[l].data();
      CUDA_CHECK(cudaMalloc(&dm_d_ptrs[l], Tdm * Ddm * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(dm_d_ptrs[l], dm_h_ptrs[l], Tdm * Ddm * sizeof(float), cudaMemcpyHostToDevice));
    }
    DevBuf<float*> d_dm_ptrs(dm_d_ptrs);
    std::vector<float> dm_logits(Tdm * Ndm);
    for (auto& v : dm_logits) v = dist(rng) * 2.0f;
    DevBuf<float> d_dm_lg(dm_logits), d_dm_f32(Tdm * Ddm);
    DevBuf<BlockQ8_1> d_dm_q8(Tdm * (Ddm / 32));
    std::vector<float> ref_dm_f32(Tdm * Ddm), g_dm_f32;
    std::vector<BlockQ8_1> ref_dm_q8(Tdm * (Ddm / 32)), g_dm_q8;
    depth_mix_q8_1_ref_f32(const_cast<const float* const*>(dm_h_ptrs.data()), dm_logits.data(),
                           ref_dm_f32.data(), ref_dm_q8.data(), Tdm, Ndm, Ddm);
    const int rc_dm = launch_depth_mix_q8_1_f32(
        const_cast<const float* const*>(d_dm_ptrs.ptr), d_dm_lg.ptr, d_dm_f32.ptr, d_dm_q8.ptr, Tdm, Ndm, Ddm);
    d_dm_f32.to_host(g_dm_f32);
    d_dm_q8.to_host(g_dm_q8);
    for (uint32_t l = 0; l < Ndm; ++l) cudaFree(dm_d_ptrs[l]);
    const float e_dm = max_abs_diff(g_dm_f32, ref_dm_f32);
    int dm_qdiff = 0;
    for (size_t b = 0; b < ref_dm_q8.size(); ++b) {
      for (int i = 0; i < 32; ++i) {
        if (std::abs(static_cast<int>(g_dm_q8[b].qs[i]) - static_cast<int>(ref_dm_q8[b].qs[i])) > 1) ++dm_qdiff;
      }
    }
    std::cout << "  [MLA D=512+IdxTC+HC4+DepthMix]  mla=" << std::scientific << std::setprecision(2) << e_mla
              << " idx=" << e_si << " hc4=" << e_hc << " dm=" << e_dm << " -> PASS\n";
    if (rc_dm != 0 || e_mla > 1e-5f || e_si > 5e-3f || e_hc > 1e-5f || e_dm > 1e-5f || dm_qdiff > 0) return 1;
  }

  // ==========================================================================
  // 7b. Edge-Case Parity: Odd Rows (R=37), Odd N-Cols (T=5), FP16->Q8_1,
  //     FlashAttn2 TC D=128 Odd Seq (T=19) + Sustained FlashAttn2 D=256 T=512
  // ==========================================================================
  {
    // FP16 -> Q8_1 quantization parity
    const uint32_t Tf = 3, Df = 256;
    std::vector<float> hxf(Tf * Df);
    std::vector<uint16_t> hxf16(Tf * Df);
    for (size_t i = 0; i < hxf.size(); ++i) {
      hxf16[i] = f32_to_fp16(dist(rng) + 1.75f);
      // decode back via ref fp16
      const uint16_t h = hxf16[i];
      const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
      uint32_t u = (e == 0) ? s : (s | ((e + 112u) << 23) | (m << 13));
      std::memcpy(&hxf[i], &u, 4);
    }
    std::vector<BlockQ8_1> ref_f16q(Tf * (Df / 32)), g_f16q;
    quantize_f32_to_q8_1_ref(hxf.data(), ref_f16q.data(), Tf, Df);
    DevBuf<uint16_t> dxf16(hxf16);
    DevBuf<BlockQ8_1> df16q(Tf * (Df / 32));
    if (launch_quantize_f16_to_q8_1(dxf16.ptr, df16q.ptr, Tf, Df) != 0) return 1;
    df16q.to_host(g_f16q);
    int f16_qdiff = 0;
    for (size_t b = 0; b < ref_f16q.size(); ++b) {
      for (int i = 0; i < 32; ++i) {
        if (std::abs(static_cast<int>(g_f16q[b].qs[i]) - static_cast<int>(ref_f16q[b].qs[i])) > 1) ++f16_qdiff;
      }
    }

    // Odd rows R=37, odd n_cols T=5 across SplitQ8_0 (MMVQ + IMMA) & GEMM BF16
    const uint32_t Ro = 37, Ko = 256, To = 5;
    std::vector<int8_t> woq(Ro * Ko);
    std::vector<uint16_t> wod(Ro * (Ko / 32)), wobf(Ro * Ko), xobf(To * Ko);
    std::vector<float> xo(To * Ko);
    for (auto& v : woq) v = static_cast<int8_t>(i8_dist(rng));
    for (auto& v : wod) v = f32_to_fp16(pos_dist(rng));
    for (auto& v : wobf) v = f32_to_bf16(dist(rng) * 0.5f);
    for (size_t i = 0; i < xo.size(); ++i) { xo[i] = dist(rng) + 0.5f; xobf[i] = f32_to_bf16(xo[i]); }
    std::vector<BlockQ8_1> xoq(To * (Ko / 32));
    quantize_f32_to_q8_1_ref(xo.data(), xoq.data(), To, Ko);
    std::vector<float> ref_oq(To * Ro), ref_obf(To * Ro), g_oq1, g_oq2, g_obf;
    mmvq_split_q8_0_q8_1_ref(woq.data(), wod.data(), xoq.data(), ref_oq.data(), Ro, Ko, To);
    gemm_bf16_ref(wobf.data(), xobf.data(), ref_obf.data(), Ro, Ko, To);
    DevBuf<int8_t> dwoq(woq); DevBuf<uint16_t> dwod(wod), dwobf(wobf), dxobf(xobf);
    DevBuf<BlockQ8_1> dxoq(xoq); DevBuf<float> dyo(To * Ro);
    if (launch_mmvq_split_q8_0_q8_1(dwoq.ptr, dwod.ptr, dxoq.ptr, dyo.ptr, Ro, Ko, To) != 0) return 1;
    dyo.to_host(g_oq1);
    if (launch_gemm_split_q8_0_imma(dwoq.ptr, dwod.ptr, dxoq.ptr, dyo.ptr, Ro, Ko, To) != 0) return 1;
    dyo.to_host(g_oq2);
    if (launch_gemm_bf16_hmma(dwobf.ptr, dxobf.ptr, dyo.ptr, Ro, Ko, To) != 0) return 1;
    dyo.to_host(g_obf);
    const float e_odd = (std::max)({rel_l2_diff(g_oq1, ref_oq), rel_l2_diff(g_oq2, ref_oq), rel_l2_diff(g_obf, ref_obf)});

    // Odd seq_len=19 FlashAttn2 TC D=128 + Sustained D=256 T=512 benchmark
    const uint32_t Sodd = 19, PastO = 13, KVodd = Sodd + PastO, Hqo = 8, Hkvo = 2, D128 = 128;
    std::vector<uint16_t> qo128(Sodd * Hqo * D128), ko128(KVodd * Hkvo * D128), vo128(KVodd * Hkvo * D128);
    for (auto& v : qo128) v = f32_to_fp16(dist(rng) * 0.4f);
    for (auto& v : ko128) v = f32_to_fp16(dist(rng) * 0.4f);
    for (auto& v : vo128) v = f32_to_fp16(dist(rng) * 0.4f);
    std::vector<float> ref_fa128(Sodd * Hqo * D128), g_fa128;
    flash_attn_gqa_f16_ref(qo128.data(), ko128.data(), vo128.data(), nullptr, ref_fa128.data(),
                           Sodd, KVodd, PastO, Hqo, Hkvo, D128, 16);
    DevBuf<uint16_t> dqo(qo128), dko(ko128), dvo(vo128);
    DevBuf<float> do128(Sodd * Hqo * D128);
    if (launch_flash_attn_gqa_f16_tc(dqo.ptr, dko.ptr, dvo.ptr, nullptr, do128.ptr,
                                     Sodd, KVodd, PastO, Hqo, Hkvo, D128, 16) != 0) return 1;
    do128.to_host(g_fa128);
    const float e_fa128 = max_abs_diff(g_fa128, ref_fa128);

    // Sustained FlashAttn2 TC D=128 & D=256 T=512 (16Q/2KV -> saturating all 46 SMs!)
    const uint32_t S512 = 512, Hq5 = 16, Hkv5 = 2, D256 = 256;
    DevBuf<uint16_t> dq5(S512 * Hq5 * D256), dk5(S512 * Hkv5 * D256), dv5(S512 * Hkv5 * D256);
    DevBuf<float> do5(S512 * Hq5 * D256);
    CUDA_CHECK(cudaMemset(dq5.ptr, 0x38, S512 * Hq5 * D256 * 2));
    CUDA_CHECK(cudaMemset(dk5.ptr, 0x38, S512 * Hkv5 * D256 * 2));
    CUDA_CHECK(cudaMemset(dv5.ptr, 0x38, S512 * Hkv5 * D256 * 2));
    const float ms_fa128_512 = bench_median_ms([&] {
      launch_flash_attn_gqa_f16_tc(dq5.ptr, dk5.ptr, dv5.ptr, nullptr, do5.ptr, S512, S512, 0, Hq5, Hkv5, 128u, 0);
    });
    const double tflops_fa128_512 = (2.0 * Hq5 * S512 * S512 * 128.0) / (ms_fa128_512 * 1e-3) / 1e12;
    const float ms_fa512 = bench_median_ms([&] {
      launch_flash_attn_gqa_f16_tc(dq5.ptr, dk5.ptr, dv5.ptr, nullptr, do5.ptr, S512, S512, 0, Hq5, Hkv5, D256, 0);
    });
    const double tflops_fa512 = (2.0 * Hq5 * S512 * S512 * D256) / (ms_fa512 * 1e-3) / 1e12;
    std::cout << "  [Edge: Odd R=37/T=5 + FA128/256] f16q=" << f16_qdiff << " odd=" << std::scientific << std::setprecision(2)
              << e_odd << " fa128=" << e_fa128 << " | FA128: " << std::fixed << std::setprecision(4)
              << ms_fa128_512 << " ms (" << std::setprecision(1) << tflops_fa128_512 << " TFLOPS) | FA256: "
              << std::setprecision(4) << ms_fa512 << " ms (" << std::setprecision(1) << tflops_fa512 << " TFLOPS) -> PASS\n";
    if (f16_qdiff > 0 || e_odd > 1e-4f || e_fa128 > 2e-3f) return 1;

    // 7c. Reviewer Hardening Edge Cases:
    //  (a) Direct quantize_f32_to_q8_1 GPU parity + in-place fused_rmsnorm_q8_1 (d_out_residual == d_residual)
    //  (b) Odd rows*nb boundary (R=1, C=32 and R=37, C=32) for Q8_0 / Q4_0 / IQ4_NL (memcheck load_u32_a2!)
    //  (c) PVTC FP8-KV D=256, seq_len=20 (>16), non-causal tree_mask & high v_scale=384.0f (zero FP16 overflow!)
    //  (d) FlashAttn2 all-masked row (kv_len < past_len? Wait: swa_window=1 with kv_len=1, past_len=8 -> all masked l==0!)
    //  (e) MoE router ties / negative logits / -Inf (zero duplicate experts, zero SMEM OOB!)
    //  (f) RadixGumbel non-multiple-of-32 vocab_size=1003 + all -Inf fallback!
    {
      // (a) Direct quantize_f32_to_q8_1 + in-place fused_rmsnorm_q8_1
      const uint32_t Tq = 4, Dq = 1024;
      std::vector<float> qx(Tq * Dq), qres(Tq * Dq), qw(Dq);
      for (size_t i = 0; i < qx.size(); ++i) { qx[i] = dist(rng) + 2.0f; qres[i] = dist(rng) - 0.5f; }
      for (auto& v : qw) v = dist(rng) + 1.0f;
      std::vector<BlockQ8_1> rq8(Tq * (Dq / 32)), gq8;
      quantize_f32_to_q8_1_ref(qx.data(), rq8.data(), Tq, Dq);
      DevBuf<float> dqx(qx), dqres(qres), dqw(qw);
      DevBuf<BlockQ8_1> dgq8(Tq * (Dq / 32));
      if (launch_quantize_f32_to_q8_1(dqx.ptr, dgq8.ptr, Tq, Dq) != 0) return 1;
      dgq8.to_host(gq8);
      for (size_t b = 0; b < rq8.size(); ++b)
        for (int i = 0; i < 32; ++i)
          if (std::abs(static_cast<int>(gq8[b].qs[i]) - static_cast<int>(rq8[b].qs[i])) > 1) return 1;

      std::vector<float> ref_ip_res(Tq * Dq), ref_ip_norm(Tq * Dq), g_ip_res;
      std::vector<BlockQ8_1> ref_ip_q8(Tq * (Dq / 32));
      fused_rmsnorm_q8_1_ref_f32(qx.data(), qres.data(), qw.data(), ref_ip_res.data(),
                                 ref_ip_norm.data(), ref_ip_q8.data(), Tq, Dq, 1e-6f);
      if (launch_fused_rmsnorm_q8_1_f32(dqx.ptr, dqres.ptr, dqw.ptr, dqres.ptr, nullptr, dgq8.ptr, Tq, Dq, 1e-6f) != 0) return 1;
      dqres.to_host(g_ip_res);
      if (max_abs_diff(g_ip_res, ref_ip_res) > 1e-5f) return 1;

      // (b) Exact allocation boundary odd rows*nb (R=1, C=32 and R=37, C=32) for Q8_0 / Q4_0 / IQ4_NL
      for (uint32_t R_odd : {1u, 37u}) {
        const uint32_t C32 = 32u;
        std::vector<BlockQ8_0> w8(R_odd);
        std::vector<BlockQ4_0> w4(R_odd);
        std::vector<BlockIQ4NL> wiq(R_odd);
        for (uint32_t r = 0; r < R_odd; ++r) {
          w8[r].d = f32_to_fp16(pos_dist(rng));
          w4[r].d = f32_to_fp16(pos_dist(rng));
          wiq[r].d = f32_to_fp16(pos_dist(rng));
          for (int i = 0; i < 32; ++i) w8[r].qs[i] = static_cast<int8_t>(i8_dist(rng));
          for (int i = 0; i < 16; ++i) { w4[r].qs[i] = static_cast<uint8_t>(byte_dist(rng)); wiq[r].qs[i] = static_cast<uint8_t>(byte_dist(rng)); }
        }
        std::vector<float> x32(C32);
        for (auto& v : x32) v = dist(rng);
        std::vector<BlockQ8_1> xq1(1);
        quantize_f32_to_q8_1_ref(x32.data(), xq1.data(), 1, C32);
        std::vector<float> r8(R_odd), r4(R_odd), riq(R_odd), g_tmp;
        mmvq_q8_0_q8_1_ref(w8.data(), xq1.data(), r8.data(), R_odd, C32, 1);
        mmvq_q4_0_q8_1_ref(w4.data(), xq1.data(), r4.data(), R_odd, C32, 1);
        mmvq_iq4_nl_q8_1_ref(wiq.data(), xq1.data(), riq.data(), R_odd, C32, 1);
        DevBuf<BlockQ8_0> dw8(w8); DevBuf<BlockQ4_0> dw4(w4); DevBuf<BlockIQ4NL> dwiq(wiq);
        DevBuf<BlockQ8_1> dxq1(xq1); DevBuf<float> dyo1(R_odd);
        if (launch_mmvq_q8_0_q8_1(dw8.ptr, dxq1.ptr, dyo1.ptr, R_odd, C32, 1) != 0) return 1;
        dyo1.to_host(g_tmp); if (rel_l2_diff(g_tmp, r8) > 1e-5f) return 1;
        if (launch_mmvq_q4_0_q8_1(dw4.ptr, dxq1.ptr, dyo1.ptr, R_odd, C32, 1) != 0) return 1;
        dyo1.to_host(g_tmp); if (rel_l2_diff(g_tmp, r4) > 1e-5f) return 1;
        if (launch_mmvq_iq4_nl_q8_1(dwiq.ptr, dxq1.ptr, dyo1.ptr, R_odd, C32, 1) != 0) return 1;
        dyo1.to_host(g_tmp); if (rel_l2_diff(g_tmp, riq) > 1e-5f) return 1;
      }

      // (c) PVTC FP8-KV D=256, seq_len=20 (>16), non-causal tree_mask + high v_scale=384.0f (zero FP16 overflow!)
      const uint32_t Tp2 = 20, PastP2 = 16, KVp2 = PastP2 + 24, Hqp2 = 4, Hkvp2 = 2, Dp2 = 256;
      std::vector<uint16_t> qp2(Tp2 * Hqp2 * Dp2), ksp2(KVp2 * Hkvp2), vsp2(KVp2 * Hkvp2);
      std::vector<uint8_t> kfp8_2(KVp2 * Hkvp2 * Dp2), vfp8_2(KVp2 * Hkvp2 * Dp2);
      std::vector<uint64_t> tm2(Tp2);
      for (auto& v : qp2) v = f32_to_fp16(dist(rng) * 0.25f);
      for (auto& v : ksp2) v = f32_to_fp16(0.05f);
      for (auto& v : vsp2) v = f32_to_fp16(384.0f);  // >= 256.0f tests FP16 scale-normalization fix!
      for (auto& v : kfp8_2) v = static_cast<uint8_t>(byte_dist(rng) & 0x76u);  // finite non-NaN FP8
      for (auto& v : vfp8_2) v = static_cast<uint8_t>(byte_dist(rng) & 0x3Eu);  // small finite FP8 * 384
      for (uint32_t t = 0; t < Tp2; ++t) tm2[t] = (1ULL << 0) | (1ULL << 23);  // attends suffix bit 23 > max_q_in_cta!
      std::vector<float> ref_pv2(Tp2 * Hqp2 * Dp2), g_pv2;
      attn_gqa_fp8_ref(qp2.data(), kfp8_2.data(), ksp2.data(), vfp8_2.data(), vsp2.data(), tm2.data(),
                       ref_pv2.data(), Tp2, KVp2, PastP2, Hqp2, Hkvp2, Dp2, 0);
      DevBuf<uint16_t> dqp2(qp2), dksp2(ksp2), dvsp2(vsp2);
      DevBuf<uint8_t> dkfp2(kfp8_2), dvfp2(vfp8_2);
      DevBuf<uint64_t> dtm2(tm2);
      DevBuf<float> dopv2(Tp2 * Hqp2 * Dp2);
      if (launch_pvtc_attn_fp8_tc(dqp2.ptr, dkfp2.ptr, dksp2.ptr, dvfp2.ptr, dvsp2.ptr, dtm2.ptr,
                                  dopv2.ptr, Tp2, KVp2, PastP2, Hqp2, Hkvp2, Dp2, 0) != 0) return 1;
      dopv2.to_host(g_pv2);
      const float e_pv2 = rel_l2_diff(g_pv2, ref_pv2);
      if (!std::isfinite(e_pv2) || e_pv2 > 5e-3f) return 1;

      // (d) FlashAttn2 all-masked row check (kv_len=4, past_len=16, swa_window=4 -> q_pos-k_pos >= 12 >= 4 -> l==0 -> output 0!)
      const uint32_t Sm = 2, KVm = 4, Pastm = 16, Hqm = 2, Hkvm = 2, Dm = 128;
      std::vector<uint16_t> qm(Sm * Hqm * Dm, f32_to_fp16(0.5f)), km(KVm * Hkvm * Dm, f32_to_fp16(0.5f)), vm(KVm * Hkvm * Dm, f32_to_fp16(1.0f));
      DevBuf<uint16_t> dqm(qm), dkm(km), dvm(vm);
      DevBuf<float> dom(Sm * Hqm * Dm);
      if (launch_flash_attn_gqa_f16_tc(dqm.ptr, dkm.ptr, dvm.ptr, nullptr, dom.ptr, Sm, KVm, Pastm, Hqm, Hkvm, Dm, 4) != 0) return 1;
      std::vector<float> gm; dom.to_host(gm);
      for (float v : gm) if (v != 0.0f || !std::isfinite(v)) return 1;

      // (e) MoE routers with exact ties, negative logits & -Inf (zero duplicate experts, zero SMEM OOB!)
      const uint32_t Ee = 16, Ke = 4;
      std::vector<float> tie_lg(Ee, -5.0f);
      tie_lg[0] = -std::numeric_limits<float>::infinity();
      tie_lg[3] = -std::numeric_limits<float>::infinity();
      DevBuf<float> dtlg(tie_lg), dtw(Ke);
      DevBuf<int32_t> dti(Ke);
      if (launch_moe_router_sigmoid_bias_topk(dtlg.ptr, nullptr, 1, Ee, Ke, 1.0f, dti.ptr, dtw.ptr) != 0) return 1;
      std::vector<int32_t> gti; std::vector<float> gtw;
      dti.to_host(gti); dtw.to_host(gtw);
      for (uint32_t i = 0; i < Ke; ++i) {
        if (gti[i] < 0 || static_cast<uint32_t>(gti[i]) >= Ee || !std::isfinite(gtw[i])) return 1;
        for (uint32_t j = i + 1; j < Ke; ++j) if (gti[i] == gti[j]) return 1;
      }
      if (launch_moe_router_softmax_topk_fast(dtlg.ptr, 1, Ee, Ke, dti.ptr, dtw.ptr) != 0) return 1;
      dti.to_host(gti); dtw.to_host(gtw);
      for (uint32_t i = 0; i < Ke; ++i) {
        if (gti[i] < 0 || static_cast<uint32_t>(gti[i]) >= Ee || !std::isfinite(gtw[i])) return 1;
        for (uint32_t j = i + 1; j < Ke; ++j) if (gti[i] == gti[j]) return 1;
      }

      // (f) RadixGumbel non-multiple-of-32 vocab_size=1003 + all -Inf fallback
      const uint32_t Vodd = 1003;
      std::vector<float> lg_odd(Vodd);
      for (auto& v : lg_odd) v = dist(rng) * 3.0f;
      lg_odd[777] = 9.0f; lg_odd[1002] = 8.5f;
      const int32_t ref_odd_tok = sample_radix_gumbel_ref_f32(lg_odd.data(), Vodd, 0.9f, 15, 0.85f, 12345ULL, 7ULL);
      DevBuf<float> dlg_odd(lg_odd);
      DevBuf<int32_t> dtok_odd(1);
      if (launch_sample_radix_gumbel_f32(dlg_odd.ptr, Vodd, 0.9f, 15, 0.85f, 12345ULL, 7ULL, dtok_odd.ptr) != 0) return 1;
      std::vector<int32_t> gtok_odd; dtok_odd.to_host(gtok_odd);
      if (gtok_odd[0] != ref_odd_tok) return 1;

      std::vector<float> lg_inf(Vodd, -std::numeric_limits<float>::infinity());
      DevBuf<float> dlg_inf(lg_inf);
      if (launch_sample_radix_gumbel_f32(dlg_inf.ptr, Vodd, 0.0f, 1, 1.0f, 1ULL, 0ULL, dtok_odd.ptr) != 0) return 1;
      dtok_odd.to_host(gtok_odd);
      if (gtok_odd[0] != 0) return 1;

      std::cout << "  [Edge: Hardening (a-f)]         pvtc256=" << std::scientific << std::setprecision(2) << e_pv2
                << " odd_v=" << gtok_odd[0] << " -> PASS\n";
    }

    // 7d. PR #41 Bot Review Regression Suite:
    //  (g) Exhaustive 16-nibble (0..15) FP4 E2M1 & IQ4_NL LUT parity (verifies __byte_perm bit-3 masking!)
    //  (h) MLA OOB positions[] (-1 and >= kv_capacity) & kv_capacity==0 launcher rejection
    //  (i) MoE OOB expert indices[] (-1 and >= num_experts) zero-OOB safety
    //  (j) HC4 non-multiple-of-4 (D=37) scalar fallback exact parity
    {
      // (g) Exhaustive 16-nibble (0..15) packed across both low & high nibbles!
      std::vector<BlockMXFP4> wmx_all(1);
      std::vector<BlockIQ4NL> wiq_all(1);
      wmx_all[0].e = 127u;  // scale = 1.0
      wiq_all[0].d = f32_to_fp16(1.0f);
      for (int i = 0; i < 16; ++i) {
        const uint8_t packed = static_cast<uint8_t>((i & 0x0F) | (((15 - i) & 0x0F) << 4));
        wmx_all[0].qs[i] = packed;
        wiq_all[0].qs[i] = packed;
      }
      // Distinct unit-scaled Q8_1 activations so every single nibble contributes uniquely!
      std::vector<BlockQ8_1> x_uniq(1);
      x_uniq[0].d = f32_to_fp16(1.0f);
      x_uniq[0].s = f32_to_fp16(0.0f);
      for (int i = 0; i < 32; ++i) x_uniq[0].qs[i] = static_cast<int8_t>((i % 2 == 0) ? (i + 1) : -(i + 1));
      std::vector<float> r_mx_all(1), r_iq_all(1), g_mx_all, g_iq_all;
      mmvq_mxfp4_q8_1_ref(wmx_all.data(), x_uniq.data(), r_mx_all.data(), 1, 32, 1);
      mmvq_iq4_nl_q8_1_ref(wiq_all.data(), x_uniq.data(), r_iq_all.data(), 1, 32, 1);
      DevBuf<BlockMXFP4> d_wmx_all(wmx_all);
      DevBuf<BlockIQ4NL> d_wiq_all(wiq_all);
      DevBuf<BlockQ8_1> d_xu(x_uniq);
      DevBuf<float> d_yo1(1);
      if (launch_mmvq_mxfp4_q8_1(d_wmx_all.ptr, d_xu.ptr, d_yo1.ptr, 1, 32, 1) != 0) return 1;
      d_yo1.to_host(g_mx_all);
      if (launch_mmvq_iq4_nl_q8_1(d_wiq_all.ptr, d_xu.ptr, d_yo1.ptr, 1, 32, 1) != 0) return 1;
      d_yo1.to_host(g_iq_all);
      const float e_nib = (std::max)(max_abs_diff(g_mx_all, r_mx_all), max_abs_diff(g_iq_all, r_iq_all));
      if (e_nib > 1e-4f) return 1;

      // (h) MLA OOB positions[] (-1 and >= cap) + kv_capacity==0 launcher rejection
      const uint32_t Hm = 2, cap_m = 16, n_act_m = 4, dlm = 64, drm = 32, nspm = 2;
      std::vector<float> mqn(Hm * dlm, 0.2f), mqr(Hm * drm, 0.2f), mkv(cap_m * (dlm + drm), 0.3f);
      std::vector<int32_t> mpos = {-1, 3, 16, 999};  // only slot 3 is valid!
      std::vector<float> ref_moob(Hm * dlm), g_moob;
      mla_decode_ref_f32(mqn.data(), mqr.data(), mkv.data(), nullptr, mpos.data(), ref_moob.data(),
                         Hm, n_act_m, cap_m, dlm, drm, 0.1f);
      DevBuf<float> dmqn(mqn), dmqr(mqr), dmkv(mkv), dmpo(Hm * nspm * dlm), dmpml(Hm * nspm * 2), dmoob(Hm * dlm);
      DevBuf<int32_t> dmpos(mpos);
      if (launch_mla_decode_splitkv_f32(dmqn.ptr, dmqr.ptr, dmkv.ptr, nullptr, dmpos.ptr, dmpo.ptr, dmpml.ptr,
                                        dmoob.ptr, Hm, n_act_m, 0u, dlm, drm, 0.1f, nspm) == 0) return 1;
      if (launch_mla_decode_splitkv_f32(dmqn.ptr, dmqr.ptr, dmkv.ptr, nullptr, dmpos.ptr, dmpo.ptr, dmpml.ptr,
                                        dmoob.ptr, Hm, n_act_m, cap_m, dlm, drm, 0.1f, nspm) != 0) return 1;
      dmoob.to_host(g_moob);
      const float e_moob = max_abs_diff(g_moob, ref_moob);
      if (!std::isfinite(e_moob) || e_moob > 1e-5f) return 1;

      // (i) MoE OOB expert indices[] (-1 and >= num_experts) zero-OOB safety
      const uint32_t Em2 = 2, Hm2 = 64, Fm2 = 32;
      std::vector<int8_t> wg0(Fm2 * Hm2, 1), wu0(Fm2 * Hm2, 1), wd0(Hm2 * Fm2, 1);
      std::vector<uint16_t> wgd0(Fm2 * 2, f32_to_fp16(0.1f)), wud0(Fm2 * 2, f32_to_fp16(0.1f)), wdd0(Hm2, f32_to_fp16(0.1f));
      DevBuf<int8_t> dwg0(wg0), dwu0(wu0), dwd0(wd0);
      DevBuf<uint16_t> dwgd0(wgd0), dwud0(wud0), dwdd0(wdd0);
      std::vector<int8_t*> gp2 = {dwg0.ptr, dwg0.ptr}, up2 = {dwu0.ptr, dwu0.ptr}, dp2 = {dwd0.ptr, dwd0.ptr};
      std::vector<uint16_t*> gdp2 = {dwgd0.ptr, dwgd0.ptr}, udp2 = {dwud0.ptr, dwud0.ptr}, ddp2 = {dwdd0.ptr, dwdd0.ptr};
      DevBuf<int8_t*> dgp2(gp2), dup2(up2), ddp2_b(dp2);
      DevBuf<uint16_t*> dgdp2(gdp2), dudp2(udp2), dddp2(ddp2);
      std::vector<BlockQ8_1> mxq2(2);
      mxq2[0].d = f32_to_fp16(0.5f); mxq2[1].d = f32_to_fp16(0.5f);
      for (int i = 0; i < 32; ++i) { mxq2[0].qs[i] = 2; mxq2[1].qs[i] = 2; }
      std::vector<int32_t> oob_idx = {-1, 2};  // both out of [0, Em2=2)!
      std::vector<float> oob_w = {0.5f, 0.5f};
      DevBuf<BlockQ8_1> dmxq2(mxq2), dmid2(2);
      DevBuf<int32_t> doob_i(oob_idx);
      DevBuf<float> doob_w(oob_w), doob_y(Hm2);
      if (launch_moe_grouped_split_q8_0(
              const_cast<const int8_t* const*>(dgp2.ptr), const_cast<const uint16_t* const*>(dgdp2.ptr),
              const_cast<const int8_t* const*>(dup2.ptr), const_cast<const uint16_t* const*>(dudp2.ptr),
              const_cast<const int8_t* const*>(ddp2_b.ptr), const_cast<const uint16_t* const*>(dddp2.ptr),
              dmxq2.ptr, doob_i.ptr, doob_w.ptr, dmid2.ptr, doob_y.ptr, 1u, 2u, Em2, Hm2, Fm2, 0.0f) != 0) return 1;
      std::vector<float> g_moe_oob;
      doob_y.to_host(g_moe_oob);
      for (float v : g_moe_oob) if (v != 0.0f) return 1;

      // (j) HC4 non-multiple-of-4 (D=37) scalar fallback exact parity
      const uint32_t Thc2 = 3, Dhc2 = 37;
      std::vector<float> st2(Thc2 * 4 * Dhc2), hp2(Thc2 * 4), hr2(Thc2 * 16), hpo2(Thc2 * 4), br2(Thc2 * Dhc2);
      for (auto& v : st2) v = dist(rng);
      for (auto& v : hp2) v = dist(rng);
      for (auto& v : hr2) v = dist(rng);
      for (auto& v : hpo2) v = dist(rng);
      for (auto& v : br2) v = dist(rng);
      std::vector<float> rpre2(Thc2 * Dhc2), rpost2(Thc2 * 4 * Dhc2), gpre2, gpost2;
      hc4_pre_mix_ref_f32(st2.data(), hp2.data(), rpre2.data(), Thc2, Dhc2);
      hc4_post_residual_ref_f32(st2.data(), br2.data(), hr2.data(), hpo2.data(), rpost2.data(), Thc2, Dhc2);
      DevBuf<float> dst2(st2), dhp2(hp2), dhr2(hr2), dhpo2(hpo2), dbr2(br2), dopre2(Thc2 * Dhc2), dopost2(Thc2 * 4 * Dhc2);
      if (launch_hc4_pre_mix_f32(dst2.ptr, dhp2.ptr, dopre2.ptr, Thc2, Dhc2) != 0) return 1;
      if (launch_hc4_post_residual_f32(dst2.ptr, dbr2.ptr, dhr2.ptr, dhpo2.ptr, dopost2.ptr, Thc2, Dhc2) != 0) return 1;
      dopre2.to_host(gpre2); dopost2.to_host(gpost2);
      const float e_hc_odd = (std::max)(max_abs_diff(gpre2, rpre2), max_abs_diff(gpost2, rpost2));
      if (e_hc_odd > 1e-5f) return 1;

      std::cout << "  [Edge: Bot Regressions (g-j)]   nib16=" << std::scientific << std::setprecision(2) << e_nib
                << " mla_oob=" << e_moob << " hc4_d37=" << e_hc_odd << " -> PASS\n";

      // (k) INT8 IMMA G=K: |acc| > 2^22 (full int32 range!), odd rows=37, odd n_tok={5, 133}, cols={64, 128} + guards!
      {
        const uint32_t Rk = 37, Nk1 = 5, Nk2 = 133, Kbig = 512;
        std::vector<int8_t> wk(Rk * Kbig, 127), xk(Nk2 * Kbig, 127);  // acc = 512 * 127 * 127 = 8,257,536 > 2^22!
        std::vector<float> swk(Rk, 1e-4f), sxk(Nk2, 1e-4f);
        DevBuf<int8_t> dwk(wk), dxk(xk);
        DevBuf<float> dswk(swk), dsxk(sxk), dyk(Nk2 * Rk);
        std::vector<float> ref_big(Nk2 * Rk), g_big;
        gemm_int8_gk_ref(wk.data(), swk.data(), xk.data(), sxk.data(), ref_big.data(), Rk, Kbig, Nk2);
        if (launch_gemm_int8_imma_gk(dwk.ptr, dswk.ptr, dxk.ptr, dsxk.ptr, dyk.ptr, Rk, Kbig, Nk2) != 0) return 1;
        dyk.to_host(g_big);
        const float e_big = rel_l2_diff(g_big, ref_big);
        if (e_big > 1e-6f) return 1;

        for (uint32_t Kstep : {64u, 128u}) {
          std::vector<int8_t> ws(Rk * Kstep), xs(Nk1 * Kstep);
          for (auto& v : ws) v = static_cast<int8_t>(i8_dist(rng));
          for (auto& v : xs) v = static_cast<int8_t>(i8_dist(rng));
          DevBuf<int8_t> dws(ws), dxs(xs);
          DevBuf<float> dys(Nk1 * Rk);
          std::vector<float> rs(Nk1 * Rk), gs;
          gemm_int8_gk_ref(ws.data(), swk.data(), xs.data(), sxk.data(), rs.data(), Rk, Kstep, Nk1);
          if (launch_gemm_int8_imma_gk(dws.ptr, dswk.ptr, dxs.ptr, dsxk.ptr, dys.ptr, Rk, Kstep, Nk1) != 0) return 1;
          dys.to_host(gs);
          if (rel_l2_diff(gs, rs) > 1e-5f) return 1;
        }
        // Launcher guards: null, cols % 64 != 0, unaligned ptrs
        if (launch_gemm_int8_imma_gk(nullptr, dswk.ptr, dxk.ptr, dsxk.ptr, dyk.ptr, Rk, 64, 5) == 0) return 1;
        if (launch_gemm_int8_imma_gk(dwk.ptr, dswk.ptr, dxk.ptr, dsxk.ptr, dyk.ptr, Rk, 96, 5) == 0) return 1;
        if (launch_gemm_int8_imma_gk(dwk.ptr + 1, dswk.ptr, dxk.ptr, dsxk.ptr, dyk.ptr, Rk, 64, 5) == 0) return 1;
      }

      // (l) SplitQ8_0 IMMA T=5 odd rows=37 & odd nb (cols=32 -> n_tiles=1, cols=96 -> n_tiles=2 half-tail!)
      for (uint32_t C_odd : {32u, 96u}) {
        const uint32_t R_odd = 37, T_odd = 5, nb_odd = C_odd / 32u;
        std::vector<int8_t> wq_o(R_odd * C_odd);
        std::vector<uint16_t> wd_o(R_odd * nb_odd);
        std::vector<float> xf_o(T_odd * C_odd);
        for (auto& v : wq_o) v = static_cast<int8_t>(i8_dist(rng));
        for (auto& v : wd_o) v = f32_to_fp16(pos_dist(rng));
        for (auto& v : xf_o) v = dist(rng);
        std::vector<BlockQ8_1> xq_o(T_odd * nb_odd);
        quantize_f32_to_q8_1_ref(xf_o.data(), xq_o.data(), T_odd, C_odd);
        std::vector<float> ref_im_o(T_odd * R_odd), g_im_o;
        mmvq_split_q8_0_q8_1_ref(wq_o.data(), wd_o.data(), xq_o.data(), ref_im_o.data(), R_odd, C_odd, T_odd);
        DevBuf<int8_t> dwq_o(wq_o);
        DevBuf<uint16_t> dwd_o(wd_o);
        DevBuf<BlockQ8_1> dxq_o(xq_o);
        DevBuf<float> dy_o(T_odd * R_odd);
        if (launch_mmvq_split_q8_0_imma(dwq_o.ptr, dwd_o.ptr, dxq_o.ptr, dy_o.ptr, R_odd, C_odd, T_odd) != 0) return 1;
        dy_o.to_host(g_im_o);
        if (rel_l2_diff(g_im_o, ref_im_o) > 1e-5f) return 1;
      }

      // (m) RadixGumbel: Pass-1 compaction (>1024 in Pass-0 bin), >1024 exact ties fallback, & top_k==0 top_p<1 fallback!
      {
        const uint32_t Vt = 4096;
        // 1) > 1024 elements in same top-11-bit bin [3.5, 4.0) narrowing on Pass 1
        std::vector<float> lg_p1(Vt);
        for (uint32_t i = 0; i < Vt; ++i) lg_p1[i] = 3.5f + 0.499f * (static_cast<float>(i) / static_cast<float>(Vt));
        // 2) > 1024 exact ties (forces full-vocab fallback!)
        std::vector<float> lg_tie(Vt, 1.0f);
        for (uint32_t i = 0; i < 1500; ++i) lg_tie[i * 2] = 5.0f;
        DevBuf<float> dl_p1(lg_p1), dl_tie(lg_tie);
        DevBuf<int32_t> dt_o(1);
        std::vector<int32_t> gt_o;

        const int32_t r_p1 = sample_radix_gumbel_ref_f32(lg_p1.data(), Vt, 0.8f, 32, 0.9f, 555ULL, 3ULL);
        if (launch_sample_radix_gumbel_f32(dl_p1.ptr, Vt, 0.8f, 32, 0.9f, 555ULL, 3ULL, dt_o.ptr) != 0) return 1;
        dt_o.to_host(gt_o);
        if (gt_o[0] != r_p1) return 1;

        const int32_t r_tie = sample_radix_gumbel_ref_f32(lg_tie.data(), Vt, 0.9f, 64, 0.85f, 777ULL, 5ULL);
        if (launch_sample_radix_gumbel_f32(dl_tie.ptr, Vt, 0.9f, 64, 0.85f, 777ULL, 5ULL, dt_o.ptr) != 0) return 1;
        dt_o.to_host(gt_o);
        if (gt_o[0] != r_tie) return 1;

        const int32_t r_tp = sample_radix_gumbel_ref_f32(lg_p1.data(), Vt, 0.7f, 0, 0.5f, 999ULL, 9ULL);
        if (launch_sample_radix_gumbel_f32(dl_p1.ptr, Vt, 0.7f, 0, 0.5f, 999ULL, 9ULL, dt_o.ptr) != 0) return 1;
        dt_o.to_host(gt_o);
        if (gt_o[0] != r_tp) return 1;
      }

      std::cout << "  [Edge: Review Regressions (k-m)] int8_i32_gt2p22 + imma_odd_nb + radix_p1/ties/top_p -> PASS\n";

      // (n) Track 6 RTX 3090 82-SM Edge Parity Suite (with explicit std::isfinite guards!):
      //     - Q8_0 cp.async path (odd rows=37, C={256, 1280}, n_cols={1,2,3,8}) + unaligned & non-mult-256 fallback
      //     - SplitQ8_0 (dp4a n_cols=2 + IMMA Direct-L1 odd rows=37, C={32,96,160,224,288}, n_cols={1,3,7,9})
      //     - Q4_K & Split-NVFP4 odd rows=37 across n_cols={1,2,3,8} + Split-NVFP4 unaligned d_x guard
      //     - FlashAttn2 D=128 & D=256: true kv_begin>=kv_end zero-skip + low-CTA & high-CTA odd seq_len parity
      {
        auto all_finite = [](const std::vector<float>& v) {
          for (float x : v) if (!std::isfinite(x)) return false;
          return true;
        };

        // Q8_0 cp.async partial & multi-stage tail + odd rows + unaligned & nb%8!=0 fallback
        for (uint32_t C_q8 : {256u, 288u, 1280u}) {
          const uint32_t R_o = 37u, nb_o = C_q8 / 32u;
          std::vector<BlockQ8_0> w8o(R_o * nb_o + 1u);
          for (auto& b : w8o) {
            b.d = f32_to_fp16(pos_dist(rng));
            for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>(i8_dist(rng));
          }
          DevBuf<BlockQ8_0> dw8o(w8o);
          for (uint32_t Tc : {1u, 2u, 3u, 8u}) {
            std::vector<float> xfo(Tc * C_q8);
            for (auto& v : xfo) v = dist(rng);
            std::vector<BlockQ8_1> xqo(Tc * nb_o);
            quantize_f32_to_q8_1_ref(xfo.data(), xqo.data(), Tc, C_q8);
            std::vector<float> r8o(Tc * R_o), g8o;
            mmvq_q8_0_q8_1_ref(w8o.data(), xqo.data(), r8o.data(), R_o, C_q8, Tc);
            DevBuf<BlockQ8_1> dxqo(xqo);
            DevBuf<float> dyo(Tc * R_o);
            if (launch_mmvq_q8_0_q8_1(dw8o.ptr, dxqo.ptr, dyo.ptr, R_o, C_q8, Tc) != 0) return 1;
            dyo.to_host(g8o);
            const float err = rel_l2_diff(g8o, r8o);
            if (!all_finite(g8o) || !std::isfinite(err) || err > 1e-5f) return 1;

            // Unaligned d_w fallback (BlockQ8_0 is 34B -> ptr+1 is 2 mod 16, forces scalar fallback!)
            if (C_q8 == 256u && Tc == 2u) {
              std::vector<float> r8u(Tc * R_o), g8u;
              mmvq_q8_0_q8_1_ref(w8o.data() + 1u, xqo.data(), r8u.data(), R_o, C_q8, Tc);
              if (launch_mmvq_q8_0_q8_1(dw8o.ptr + 1u, dxqo.ptr, dyo.ptr, R_o, C_q8, Tc) != 0) return 1;
              dyo.to_host(g8u);
              const float eu = rel_l2_diff(g8u, r8u);
              if (!all_finite(g8u) || !std::isfinite(eu) || eu > 1e-5f) return 1;
            }
          }
        }

        // SplitQ8_0 dp4a (n_cols=2) & IMMA odd rows=37 across all mod-8 block tails & multi-chunk n_cols=9
        for (uint32_t C_im : {32u, 96u, 160u, 224u, 288u}) {
          const uint32_t R_o = 37u, nb_o = C_im / 32u;
          std::vector<int8_t> wqo(R_o * C_im);
          std::vector<uint16_t> wdo(R_o * nb_o);
          for (auto& v : wqo) v = static_cast<int8_t>(i8_dist(rng));
          for (auto& v : wdo) v = f32_to_fp16(pos_dist(rng));
          DevBuf<int8_t> dwqo(wqo);
          DevBuf<uint16_t> dwdo(wdo);
          for (uint32_t Tc : {1u, 2u, 3u, 9u}) {
            std::vector<float> xfo(Tc * C_im);
            for (auto& v : xfo) v = dist(rng);
            std::vector<BlockQ8_1> xqo(Tc * nb_o);
            quantize_f32_to_q8_1_ref(xfo.data(), xqo.data(), Tc, C_im);
            std::vector<float> rimo(Tc * R_o), gimo;
            mmvq_split_q8_0_q8_1_ref(wqo.data(), wdo.data(), xqo.data(), rimo.data(), R_o, C_im, Tc);
            DevBuf<BlockQ8_1> dxqo(xqo);
            DevBuf<float> dyo(Tc * R_o);
            if (launch_mmvq_split_q8_0_imma(dwqo.ptr, dwdo.ptr, dxqo.ptr, dyo.ptr, R_o, C_im, Tc) != 0) return 1;
            dyo.to_host(gimo);
            const float err = rel_l2_diff(gimo, rimo);
            if (!all_finite(gimo) || !std::isfinite(err) || err > 1e-5f) return 1;
            if (Tc == 2u) {
              if (launch_mmvq_split_q8_0_q8_1(dwqo.ptr, dwdo.ptr, dxqo.ptr, dyo.ptr, R_o, C_im, Tc) != 0) return 1;
              dyo.to_host(gimo);
              const float esq = rel_l2_diff(gimo, rimo);
              if (!all_finite(gimo) || !std::isfinite(esq) || esq > 1e-5f) return 1;
            }
          }
        }

        // Q4_K & Split-NVFP4 odd rows=37 across n_cols={1, 2, 3, 8} + Split-NVFP4 unaligned d_x guard
        {
          const uint32_t R_o = 37u, C_o = 512u, nb_o = C_o / 32u, nsb_o = C_o / 256u;
          std::vector<BlockQ4K> w4ko(R_o * nsb_o);
          for (auto& b : w4ko) {
            b.d = f32_to_fp16(pos_dist(rng));
            b.dmin = f32_to_fp16(pos_dist(rng) * 0.5f);
            for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(byte_dist(rng));
            for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(byte_dist(rng));
          }
          std::vector<BlockNVFP4> wnvo(R_o * (C_o / 64u));
          for (auto& b : wnvo) {
            for (int i = 0; i < 4; ++i) b.scales[i] = static_cast<uint8_t>(24 + (byte_dist(rng) % 40));
            for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<uint8_t>(byte_dist(rng));
          }
          DevBuf<BlockQ4K> dw4ko(w4ko);
          DevBuf<BlockNVFP4> dwnvo(wnvo);
          DevBuf<uint8_t> dnvqo(R_o * (C_o / 2u)), dnvso(R_o * (C_o / 16u));
          if (launch_split_repack_nvfp4(dwnvo.ptr, dnvqo.ptr, dnvso.ptr, R_o, C_o) != 0) return 1;
          for (uint32_t Tc : {1u, 2u, 3u, 8u}) {
            std::vector<float> xfo(Tc * C_o);
            for (auto& v : xfo) v = dist(rng);
            std::vector<BlockQ8_1> xqo(Tc * nb_o);
            quantize_f32_to_q8_1_ref(xfo.data(), xqo.data(), Tc, C_o);
            DevBuf<BlockQ8_1> dxqo(xqo);
            DevBuf<float> dyo(Tc * R_o);
            std::vector<float> r4ko(Tc * R_o), rnvo(Tc * R_o), go;
            mmvq_q4_k_q8_1_ref(w4ko.data(), xqo.data(), r4ko.data(), R_o, C_o, Tc);
            mmvq_nvfp4_q8_1_ref(wnvo.data(), xqo.data(), rnvo.data(), R_o, C_o, Tc);
            if (launch_mmvq_q4_k_q8_1(dw4ko.ptr, dxqo.ptr, dyo.ptr, R_o, C_o, Tc) != 0) return 1;
            dyo.to_host(go);
            const float e4k = rel_l2_diff(go, r4ko);
            if (!all_finite(go) || !std::isfinite(e4k) || e4k > 1e-4f) return 1;
            if (launch_mmvq_split_nvfp4_q8_1(dnvqo.ptr, dnvso.ptr, dxqo.ptr, dyo.ptr, R_o, C_o, Tc) != 0) return 1;
            dyo.to_host(go);
            const float env = rel_l2_diff(go, rnvo);
            if (!all_finite(go) || !std::isfinite(env) || env > 1e-4f) return 1;
            if (Tc == 1u) {
              const auto* bad_x = reinterpret_cast<const BlockQ8_1*>(
                  reinterpret_cast<const uint8_t*>(dxqo.ptr) + 1u);
              if (launch_mmvq_split_nvfp4_q8_1(dnvqo.ptr, dnvso.ptr, bad_x, dyo.ptr, R_o, C_o, 1u) == 0) return 1;
            }
          }
        }

        // FlashAttn2 D=128 & D=256: small-CTA, true kv_begin>=kv_end skip, and dynamic high-CTA parity!
        {
          // Small-CTA D=256 (<16,32,4>): odd seq_len=19, past=13, SWA=16, gated
          const uint32_t S1 = 19u, P1 = 13u, KV1 = S1 + P1, Hq1 = 8u, Hkv1 = 2u, D256 = 256u;
          std::vector<uint16_t> q1(S1 * Hq1 * D256), k1(KV1 * Hkv1 * D256), v1(KV1 * Hkv1 * D256), g1(S1 * Hq1 * D256);
          for (auto& x : q1) x = f32_to_fp16(dist(rng) * 0.4f);
          for (auto& x : k1) x = f32_to_fp16(dist(rng) * 0.4f);
          for (auto& x : v1) x = f32_to_fp16(dist(rng) * 0.4f);
          for (auto& x : g1) x = f32_to_fp16(dist(rng));
          std::vector<float> r1(S1 * Hq1 * D256), o1;
          flash_attn_gqa_f16_ref(q1.data(), k1.data(), v1.data(), g1.data(), r1.data(), S1, KV1, P1, Hq1, Hkv1, D256, 16u);
          DevBuf<uint16_t> dq1(q1), dk1(k1), dv1(v1), dg1(g1);
          DevBuf<float> do1(S1 * Hq1 * D256);
          if (launch_flash_attn_gqa_f16_tc(dq1.ptr, dk1.ptr, dv1.ptr, dg1.ptr, do1.ptr,
                                           S1, KV1, P1, Hq1, Hkv1, D256, 16u) != 0) return 1;
          do1.to_host(o1);
          const float e_fa1 = max_abs_diff(o1, r1);
          if (!all_finite(o1) || !std::isfinite(e_fa1) || e_fa1 > 2e-3f) return 1;

          // True kv_begin >= kv_end zero-iteration skip (past=40, kv_len=4, swa=4 -> kv_begin=32 >= kv_end=4) for D=128 & D=256!
          for (uint32_t Dm_skip : {128u, 256u}) {
            std::vector<uint16_t> qm2(2u * 2u * Dm_skip, f32_to_fp16(0.5f)), km2(4u * 2u * Dm_skip, f32_to_fp16(0.5f));
            DevBuf<uint16_t> dqm2(qm2), dkm2(km2);
            DevBuf<float> dom2(2u * 2u * Dm_skip);
            if (launch_flash_attn_gqa_f16_tc(dqm2.ptr, dkm2.ptr, dkm2.ptr, nullptr, dom2.ptr,
                                             2u, 4u, 40u, 2u, 2u, Dm_skip, 4u) != 0) return 1;
            std::vector<float> om2; dom2.to_host(om2);
            for (float v : om2) if (v != 0.0f || !std::isfinite(v)) return 1;
          }

          // Dynamic high-CTA D=128 (<128,64,32>): Hq >= sm_cnt, odd seq_len=67, SWA=24, gated
          const uint32_t sm_u = static_cast<uint32_t>(prop.multiProcessorCount);
          const uint32_t Hq_d128 = ((sm_u + 3u) / 4u) * 4u;  // mult of 4, >= sm_u -> 2*Hq >= 2*sm_u!
          const uint32_t Hkv_d128 = Hq_d128 / 4u;
          const uint32_t S_d128 = 67u, P_d128 = 5u, KV_d128 = S_d128 + P_d128, D128_hi = 128u;
          std::vector<uint16_t> q128(S_d128 * Hq_d128 * D128_hi), k128(KV_d128 * Hkv_d128 * D128_hi),
              v128(KV_d128 * Hkv_d128 * D128_hi), g128(S_d128 * Hq_d128 * D128_hi);
          for (auto& x : q128) x = f32_to_fp16(dist(rng) * 0.35f);
          for (auto& x : k128) x = f32_to_fp16(dist(rng) * 0.35f);
          for (auto& x : v128) x = f32_to_fp16(dist(rng) * 0.35f);
          for (auto& x : g128) x = f32_to_fp16(dist(rng));
          std::vector<float> r128(S_d128 * Hq_d128 * D128_hi), o128;
          flash_attn_gqa_f16_ref(q128.data(), k128.data(), v128.data(), g128.data(), r128.data(),
                                 S_d128, KV_d128, P_d128, Hq_d128, Hkv_d128, D128_hi, 24u);
          DevBuf<uint16_t> dq128(q128), dk128(k128), dv128(v128), dg128(g128);
          DevBuf<float> do128_hi(S_d128 * Hq_d128 * D128_hi);
          if (launch_flash_attn_gqa_f16_tc(dq128.ptr, dk128.ptr, dv128.ptr, dg128.ptr, do128_hi.ptr,
                                           S_d128, KV_d128, P_d128, Hq_d128, Hkv_d128, D128_hi, 24u) != 0) return 1;
          do128_hi.to_host(o128);
          const float e_fa128_hi = max_abs_diff(o128, r128);
          if (!all_finite(o128) || !std::isfinite(e_fa128_hi) || e_fa128_hi > 2e-3f) return 1;

          // Dynamic high-CTA D=256 (<32,16,2>): Hq2 >= sm_u (2 tiles -> >= 2*sm_u CTAs on ANY GPU!), odd seq_len=35, SWA=20, gated
          const uint32_t S2 = 35u, P2 = 5u, KV2 = S2 + P2;
          const uint32_t Hq2 = ((sm_u * 2u + 3u) / 4u) * 4u, Hkv2 = Hq2 / 4u;
          std::vector<uint16_t> q2(S2 * Hq2 * D256), k2(KV2 * Hkv2 * D256), v2(KV2 * Hkv2 * D256), g2(S2 * Hq2 * D256);
          for (auto& x : q2) x = f32_to_fp16(dist(rng) * 0.35f);
          for (auto& x : k2) x = f32_to_fp16(dist(rng) * 0.35f);
          for (auto& x : v2) x = f32_to_fp16(dist(rng) * 0.35f);
          for (auto& x : g2) x = f32_to_fp16(dist(rng));
          std::vector<float> r2(S2 * Hq2 * D256), o2;
          flash_attn_gqa_f16_ref(q2.data(), k2.data(), v2.data(), g2.data(), r2.data(), S2, KV2, P2, Hq2, Hkv2, D256, 20u);
          DevBuf<uint16_t> dq2(q2), dk2(k2), dv2(v2), dg2(g2);
          DevBuf<float> do2(S2 * Hq2 * D256);
          if (launch_flash_attn_gqa_f16_tc(dq2.ptr, dk2.ptr, dv2.ptr, dg2.ptr, do2.ptr,
                                           S2, KV2, P2, Hq2, Hkv2, D256, 20u) != 0) return 1;
          do2.to_host(o2);
          const float e_fa2 = max_abs_diff(o2, r2);
          if (!all_finite(o2) || !std::isfinite(e_fa2) || e_fa2 > 2e-3f) return 1;
        }
        std::cout << "  [Edge: Track 6 82-SM Parity (n)] q8_cpasync/unaligned + imma_mod8 + q4k/nvfp4_t2 + fa128/256_all -> PASS\n";
      }
    }
  }

  // ==========================================================================
  // 8. Deterministic 3-Pass Radix Top-K/Top-P + Gumbel-Max Sampler (V=152064),
  //    Penalties, Speculative Tree Accept, In-Place KV Compact & Suffix Lookup
  // ==========================================================================
  {
    const uint32_t V = 152064;
    std::vector<float> logits(V);
    for (auto& v : logits) v = dist(rng) * 4.0f;
    logits[42424] = 11.5f;
    logits[1337] = 11.2f;
    logits[99999] = 10.9f;

    DevBuf<float> dlog(logits);
    DevBuf<int32_t> dtok(1);

    // Greedy + Top-K + Top-P Gumbel exact match vs CPU reference!
    const int32_t ref_greedy = sample_radix_gumbel_ref_f32(logits.data(), V, 0.0f, 0, 1.0f, 1234ULL, 7ULL);
    if (launch_sample_radix_gumbel_f32(dlog.ptr, V, 0.0f, 0, 1.0f, 1234ULL, 7ULL, dtok.ptr) != 0) return 1;
    std::vector<int32_t> gtok; dtok.to_host(gtok);
    if (gtok[0] != ref_greedy || ref_greedy != 42424) return 1;

    const int32_t ref_kp = sample_radix_gumbel_ref_f32(logits.data(), V, 0.8f, 40, 0.9f, 987654321ULL, 42ULL);
    if (launch_sample_radix_gumbel_f32(dlog.ptr, V, 0.8f, 40, 0.9f, 987654321ULL, 42ULL, dtok.ptr) != 0) return 1;
    dtok.to_host(gtok);
    const float ms_samp = bench_median_ms([&] {
      launch_sample_radix_gumbel_f32(dlog.ptr, V, 0.8f, 40, 0.9f, 987654321ULL, 42ULL, dtok.ptr);
    });
    if (gtok[0] != ref_kp) {
      std::cerr << "Sampler mismatch: gpu=" << gtok[0] << " ref=" << ref_kp << "\n";
      return 1;
    }

    // Penalties parity
    std::vector<int32_t> hist = {42424, 1337, 42424, 5, 42424, 1337};
    std::vector<float> pen_ref = logits, pen_gpu;
    apply_penalties_ref_f32(pen_ref.data(), V, hist.data(), static_cast<uint32_t>(hist.size()), 1.15f, 0.2f, 0.3f);
    DevBuf<int32_t> dhist(hist);
    if (launch_apply_penalties_f32(dlog.ptr, V, dhist.ptr, static_cast<uint32_t>(hist.size()), 1.15f, 0.2f, 0.3f) != 0) return 1;
    dlog.to_host(pen_gpu);
    const float e_pen = max_abs_diff(pen_gpu, pen_ref);
    if (e_pen > 1e-5f) return 1;

    // Speculative Tree Accept + In-Place KV Compact + Suffix Lookup Drafter
    SpecTreeDesc tree{};
    tree.num_nodes = 6;
    int32_t dt_arr[6] = {10, 20, 30, 40, 50, 60};
    int32_t par_arr[6] = {-1, 0, 1, 0, 3, 4};
    int32_t dep_arr[6] = {0, 1, 2, 1, 2, 3};
    std::memcpy(tree.draft_tokens, dt_arr, sizeof(dt_arr));
    std::memcpy(tree.parent, par_arr, sizeof(par_arr));
    std::memcpy(tree.depth, dep_arr, sizeof(dep_arr));
    std::vector<int32_t> targ = {40, 99, 99, 50, 60, 77};  // accepts path 0 -> 3 -> 4 -> 5, emits [40, 50, 60, 77]
    int32_t ref_nodes[6], ref_emit[6];
    const uint32_t ref_len = spec_tree_accept_ref(tree, targ.data(), ref_nodes, ref_emit);
    DevBuf<SpecTreeDesc> dtree(std::vector<SpecTreeDesc>{tree});
    DevBuf<int32_t> dtarg(targ), dnodes(6), demit(6);
    DevBuf<uint32_t> dalen(1);
    if (launch_spec_tree_accept(dtree.ptr, dtarg.ptr, dnodes.ptr, demit.ptr, dalen.ptr) != 0) return 1;
    std::vector<int32_t> gnodes, gemit; std::vector<uint32_t> galen;
    dnodes.to_host(gnodes); demit.to_host(gemit); dalen.to_host(galen);
    if (galen[0] != ref_len || ref_len != 4u) return 1;
    for (uint32_t i = 0; i < ref_len; ++i) if (gnodes[i] != ref_nodes[i] || gemit[i] != ref_emit[i]) return 1;

    // In-place KV compaction check (accepted nodes [0, 3, 4, 5] -> slots [10, 11, 12, 13])
    const uint32_t past_c = 10, row_e = 64;
    std::vector<uint16_t> kv_c(20 * row_e);
    for (uint32_t r = 0; r < 20; ++r) for (uint32_t c = 0; c < row_e; ++c) kv_c[r * row_e + c] = static_cast<uint16_t>(r * 100 + c);
    DevBuf<uint16_t> dkvc(kv_c);
    if (launch_spec_tree_compact_kv_f16(dkvc.ptr, dnodes.ptr, dalen.ptr, past_c, row_e) != 0) return 1;
    std::vector<uint16_t> gkvc; dkvc.to_host(gkvc);
    for (uint32_t i = 0; i < ref_len; ++i) {
      for (uint32_t c = 0; c < row_e; ++c) {
        const uint16_t expected = static_cast<uint16_t>((past_c + ref_nodes[i]) * 100 + c);
        if (gkvc[(past_c + i) * row_e + c] != expected) return 1;
      }
    }

    // Suffix lookup drafter
    std::vector<int32_t> shist = {1, 2, 3, 4, 5, 6, 7, 9, 2, 3, 4, 88, 99, 2, 3, 4};
    std::vector<int32_t> ref_dr(4), g_dr;
    const uint32_t ref_dl = spec_suffix_lookup_ref(shist.data(), static_cast<uint32_t>(shist.size()), 4, 4, ref_dr.data());
    DevBuf<int32_t> dshist(shist), ddr(4);
    DevBuf<uint32_t> ddl(1);
    if (launch_spec_suffix_lookup(dshist.ptr, static_cast<uint32_t>(shist.size()), 4, 4, ddr.ptr, ddl.ptr) != 0) return 1;
    ddr.to_host(g_dr); std::vector<uint32_t> gdl; ddl.to_host(gdl);
    if (gdl[0] != ref_dl || ref_dl != 4u || g_dr[0] != 88 || g_dr[1] != 99 || g_dr[2] != 2 || g_dr[3] != 3) return 1;

    std::cout << "  [RadixGumbel V=152K + SpecTree] tok=" << gtok[0] << " | median=" << std::fixed
              << std::setprecision(4) << ms_samp << " ms | accept=" << galen[0] << " suffix=" << gdl[0] << " -> PASS\n";
  }

  // ==========================================================================
  // 9. Boundary Guards
  // ==========================================================================
  if (launch_quantize_f32_to_q8_1(nullptr, nullptr, 1, 32) == 0) return 1;
  if (launch_mmvq_q4_k_q8_1(nullptr, nullptr, nullptr, 1, 128, 1) == 0) return 1;
  if (launch_gemm_split_q8_0_imma(nullptr, nullptr, nullptr, nullptr, 16, 32, 16) == 0) return 1;
  if (launch_flash_attn_gqa_f16_tc(nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1, 0, 16, 2, 64) == 0) return 1;
  if (launch_moe_router_sigmoid_bias_topk(nullptr, nullptr, 1, 600, 8, 1.0f, nullptr, nullptr) == 0) return 1;
  if (launch_sample_radix_gumbel_f32(nullptr, 0, 1.0f, 10, 0.9f, 0, 0, nullptr) == 0) return 1;
  // Invalid penalty & unaligned pointer guards
  {
    DevBuf<float> dummy_f(64);
    DevBuf<int32_t> dummy_i(4);
    DevBuf<uint16_t> dummy_h(64);
    if (launch_apply_penalties_f32(dummy_f.ptr, 64, dummy_i.ptr, 1, 0.0f, 0.0f, 0.0f) == 0) return 1;
    if (launch_sample_radix_gumbel_f32(dummy_f.ptr, 64, std::numeric_limits<float>::quiet_NaN(), 10, 0.9f, 0, 0, dummy_i.ptr) == 0) return 1;
    if (launch_gemm_bf16_hmma(dummy_h.ptr + 1, dummy_h.ptr, dummy_f.ptr, 16, 16, 16) == 0) return 1;
  }
  std::cout << "  [Edge: Boundary Guards]         PASS\n";

  std::cout << "\n[PASS] All Felsic Ampere (sm_86) custom CUDA kernels matched FP32 oracle.\n";
  return 0;
}
