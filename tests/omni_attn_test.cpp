// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_attn.hpp"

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
template <typename T>
struct CudaBuf {
  T* ptr = nullptr;
  CudaBuf() = default;
  CudaBuf(const CudaBuf&) = delete;
  CudaBuf& operator=(const CudaBuf&) = delete;
  ~CudaBuf() {
    if (ptr) cudaFree(ptr);
  }
  bool alloc(size_t n) { return cudaMalloc(&ptr, n * sizeof(T)) == cudaSuccess; }
  bool upload(const std::vector<T>& src) {
    if (!alloc(src.size())) return false;
    return cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
  }
};

template <typename Fn>
float measure_median_ms(Fn&& fn, int warmup = 10, int iters = 100) {
  for (int i = 0; i < warmup; ++i) fn();
  cudaDeviceSynchronize();
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  std::vector<float> times;
  times.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    cudaEventRecord(e0);
    fn();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    times.push_back(ms);
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

bool check_allclose(const std::vector<float>& got, const std::vector<float>& ref,
                    float atol, float rtol, float& max_abs, float& max_rel) {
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

bool test_mrope(const char* label, const felsic::kernels::MropeDesc& desc, bool in_place, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<int32_t> pos_dist(0, 4096);
  const size_t total = static_cast<size_t>(desc.tokens) * desc.heads * desc.head_dim;
  const uint32_t pairs = desc.s0 + desc.s1 + desc.s2;

  std::vector<float> h_x(total), h_inv(pairs), h_ref(total), h_out(total);
  std::vector<int32_t> h_pt(desc.tokens), h_ph(desc.tokens), h_pw(desc.tokens);
  for (auto& v : h_x) v = dist(rng);
  for (uint32_t p = 0; p < pairs; ++p) h_inv[p] = 1.0f / std::pow(10000.0f, static_cast<float>(p) / pairs);
  for (uint32_t t = 0; t < desc.tokens; ++t) {
    h_pt[t] = pos_dist(rng);
    h_ph[t] = pos_dist(rng);
    h_pw[t] = pos_dist(rng);
  }
  if (felsic::kernels::mrope_partial_apply_ref_f32(desc, h_x.data(), h_inv.data(), h_pt.data(), h_ph.data(), h_pw.data(), h_ref.data()) != 0) {
    return false;
  }

  CudaBuf<float> d_x, d_y_buf, d_inv;
  CudaBuf<int32_t> d_pt, d_ph, d_pw;
  if (!d_x.upload(h_x) || !d_inv.upload(h_inv) || !d_pt.upload(h_pt) || !d_ph.upload(h_ph) || !d_pw.upload(h_pw) ||
      (!in_place && !d_y_buf.alloc(total))) {
    return false;
  }
  float* d_y = in_place ? d_x.ptr : d_y_buf.ptr;
  if (felsic::kernels::launch_mrope_partial_apply_f32(desc, d_x.ptr, d_inv.ptr, d_pt.ptr, d_ph.ptr, d_pw.ptr, d_y) != 0) {
    return false;
  }
  if (cudaDeviceSynchronize() != cudaSuccess) return false;
  if (cudaMemcpy(h_out.data(), d_y, total * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;

  float ma = 0.0f, mr = 0.0f;
  const bool ok = check_allclose(h_out, h_ref, 2e-5f, 2e-5f, ma, mr);
  const float ms = measure_median_ms([&] {
    felsic::kernels::launch_mrope_partial_apply_f32(desc, d_x.ptr, d_inv.ptr, d_pt.ptr, d_ph.ptr, d_pw.ptr, d_y);
  });
  std::cout << "  [MRoPE " << label << "] max_abs=" << std::scientific << std::setprecision(2) << ma
            << " max_rel=" << mr << " | median=" << std::fixed << std::setprecision(4) << ms << " ms -> "
            << (ok ? "PASS" : "FAIL") << "\n";
  return ok;
}

bool test_gdn(const char* label, const felsic::kernels::GdnStepDesc& desc, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::uniform_real_distribution<float> g_dist(0.85f, 0.99f);
  std::uniform_real_distribution<float> b_dist(0.05f, 0.5f);
  const size_t state_n = static_cast<size_t>(desc.num_v_heads) * desc.v_dim * desc.k_dim;
  const size_t qk_n = static_cast<size_t>(desc.num_k_heads) * desc.k_dim;
  const size_t v_n = static_cast<size_t>(desc.num_v_heads) * desc.v_dim;

  std::vector<float> h_s0(state_n), h_s_ref(state_n), h_s_out(state_n);
  std::vector<float> h_q(qk_n), h_k(qk_n), h_v(v_n), h_decay(desc.num_v_heads), h_beta(desc.num_v_heads);
  std::vector<float> h_out_ref(v_n), h_out_gpu(v_n);

  for (auto& x : h_s0) x = dist(rng);
  h_s_ref = h_s0;
  for (auto& x : h_q) x = dist(rng);
  for (auto& x : h_k) x = dist(rng);
  for (auto& x : h_v) x = dist(rng);
  for (auto& x : h_decay) x = g_dist(rng);
  for (auto& x : h_beta) x = b_dist(rng);

  if (felsic::kernels::gdn_recurrence_step_ref_f32(desc, h_s_ref.data(), h_q.data(), h_k.data(),
                                                   h_v.data(), h_decay.data(), h_beta.data(), h_out_ref.data()) != 0) {
    return false;
  }

  CudaBuf<float> d_s, d_q, d_k, d_v, d_decay, d_beta, d_out;
  if (!d_s.upload(h_s0) || !d_q.upload(h_q) || !d_k.upload(h_k) || !d_v.upload(h_v) ||
      !d_decay.upload(h_decay) || !d_beta.upload(h_beta) || !d_out.alloc(v_n)) {
    return false;
  }
  if (felsic::kernels::launch_gdn_recurrence_step_f32(desc, d_s.ptr, d_q.ptr, d_k.ptr, d_v.ptr,
                                                      d_decay.ptr, d_beta.ptr, d_out.ptr) != 0) {
    return false;
  }
  if (cudaDeviceSynchronize() != cudaSuccess) return false;
  if (cudaMemcpy(h_out_gpu.data(), d_out.ptr, v_n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
  if (cudaMemcpy(h_s_out.data(), d_s.ptr, state_n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;

  float oa = 0.0f, or_ = 0.0f, sa = 0.0f, sr = 0.0f;
  const bool ok_out = check_allclose(h_out_gpu, h_out_ref, 2e-5f, 2e-5f, oa, or_);
  const bool ok_st = check_allclose(h_s_out, h_s_ref, 2e-5f, 2e-5f, sa, sr);
  const float ms = measure_median_ms([&] {
    felsic::kernels::launch_gdn_recurrence_step_f32(desc, d_s.ptr, d_q.ptr, d_k.ptr, d_v.ptr,
                                                    d_decay.ptr, d_beta.ptr, d_out.ptr);
  });
  const bool ok = ok_out && ok_st;
  std::cout << "  [GDN   " << label << "] out_err=" << std::scientific << std::setprecision(2) << oa
            << " state_err=" << sa << " | median=" << std::fixed << std::setprecision(4) << ms << " ms -> "
            << (ok ? "PASS" : "FAIL") << "\n";
  return ok;
}
#endif

} // namespace

int main() {
#ifndef FELSIC_KERNELS_CUDA
  std::cout << "[SKIP] FELSIC_KERNELS_CUDA not enabled\n";
  return 0;
#else
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    std::cout << "[SKIP] No CUDA devices found\n";
    return 0;
  }
  std::mt19937 rng(2026);
  for (int dev = 0; dev < count; ++dev) {
    if (cudaSetDevice(dev) != cudaSuccess) return 1;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 1;
    std::cout << "=== GPU " << dev << ": " << prop.name << " (sm_" << prop.major << prop.minor << ") ===\n";
    if (!test_mrope("16Q_256d_11_11_10", {64, 16, 256, 11, 11, 10}, false, rng)) return 1;
    if (!test_mrope("inplace_13t_16Q  ", {13, 16, 256, 11, 11, 10}, true, rng)) return 1;
    if (!test_gdn("16K_32V_128d     ", {16, 32, 128, 128}, rng)) return 1;
  }
  return 0;
#endif
}
