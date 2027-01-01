// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_quant_dispatch.hpp"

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

uint16_t encode_f16(float v) {
  uint32_t f = 0;
  std::memcpy(&f, &v, sizeof(f));
  const uint32_t sign = (f >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
  const uint32_t mant = (f >> 13) & 0x03FFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

uint16_t encode_bf16(float v) {
  uint32_t f = 0;
  std::memcpy(&f, &v, sizeof(f));
  return static_cast<uint16_t>(f >> 16);
}

#ifdef FELSIC_KERNELS_CUDA
int test_type(uint32_t ggml_type, const char* name, uint32_t rows, uint32_t cols, std::mt19937& rng) {
  const uint64_t rb = felsic::kernels::quant_row_bytes(ggml_type, cols);
  if (!felsic::kernels::quant_type_supported(ggml_type) || rb == 0ULL) {
    std::cerr << "[FAIL] unsupported type " << name << " (" << ggml_type << ")\n";
    return 1;
  }

  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
  std::uniform_real_distribution<float> sdist(0.002f, 0.02f);

  std::vector<uint8_t> h_w(static_cast<size_t>(rb * rows));
  if (ggml_type == 0u) {
    float* wf = reinterpret_cast<float*>(h_w.data());
    for (size_t i = 0; i < static_cast<size_t>(rows) * cols; ++i) wf[i] = fdist(rng);
  } else if (ggml_type == 1u) {
    uint16_t* wh = reinterpret_cast<uint16_t*>(h_w.data());
    for (size_t i = 0; i < static_cast<size_t>(rows) * cols; ++i) wh[i] = encode_f16(fdist(rng));
  } else if (ggml_type == 30u) {
    uint16_t* wb = reinterpret_cast<uint16_t*>(h_w.data());
    for (size_t i = 0; i < static_cast<size_t>(rows) * cols; ++i) wb[i] = encode_bf16(fdist(rng));
  } else {
    for (auto& b : h_w) b = static_cast<uint8_t>(byte_dist(rng));
    // Sanitize FP16 scales/mins inside each block to finite small values.
    const uint32_t blk_n = (ggml_type == 10u || ggml_type == 11u || ggml_type == 12u ||
                            ggml_type == 13u || ggml_type == 14u || ggml_type == 16u ||
                            ggml_type == 21u || ggml_type == 23u)
                               ? 256u
                               : 32u;
    const uint64_t bsz = rb / (cols / blk_n);
    const size_t total_blocks = static_cast<size_t>((cols / blk_n) * rows);
    for (size_t i = 0; i < total_blocks; ++i) {
      uint8_t* p = h_w.data() + i * static_cast<size_t>(bsz);
      const uint16_t d = encode_f16(sdist(rng));
      const uint16_t m = encode_f16(sdist(rng));
      if (ggml_type == 11u) { // Q3_K: d at end (108)
        std::memcpy(p + 108, &d, 2);
      } else if (ggml_type == 14u) { // Q6_K: d at end (208)
        std::memcpy(p + 208, &d, 2);
      } else if (ggml_type == 10u) { // Q2_K: d at 80, dmin at 82
        std::memcpy(p + 80, &d, 2);
        std::memcpy(p + 82, &m, 2);
      } else if (ggml_type == 3u || ggml_type == 7u || ggml_type == 9u || ggml_type == 12u || ggml_type == 13u) {
        std::memcpy(p, &d, 2);
        std::memcpy(p + 2, &m, 2);
      } else { // Q4_0, Q5_0, Q8_0, IQ2_XXS, IQ4_XS: d at offset 0
        std::memcpy(p, &d, 2);
      }
    }
  }

  std::vector<float> h_x(cols), h_ref(rows), h_out(rows);
  for (auto& v : h_x) v = fdist(rng);

  if (felsic::kernels::quant_gemv_ref_f32(ggml_type, h_w.data(), h_x.data(), h_ref.data(), rows, cols) != 0) {
    std::cerr << "[FAIL] ref failed for " << name << "\n";
    return 1;
  }

  void* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  if (cudaMalloc(&d_w, h_w.size()) != cudaSuccess ||
      cudaMalloc(&d_x, cols * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_y, rows * sizeof(float)) != cudaSuccess ||
      cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_x, h_x.data(), cols * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
    if (d_w) cudaFree(d_w);
    if (d_x) cudaFree(d_x);
    if (d_y) cudaFree(d_y);
    return 1;
  }

  const int rc = felsic::kernels::launch_quant_gemv_f32(ggml_type, d_w, d_x, d_y, rows, cols);
  const cudaError_t cpy = cudaMemcpy(h_out.data(), d_y, rows * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d_w);
  cudaFree(d_x);
  cudaFree(d_y);
  if (rc != 0 || cpy != cudaSuccess) {
    std::cerr << "[FAIL] cuda launch/copy failed for " << name << " rc=" << rc << "\n";
    return 1;
  }

  float max_abs = 0.0f;
  float max_rel = 0.0f;
  bool ok = true;
  // Q2_K / IQ2_XXS WMMA paths use BF16 operands (~1e-2 rel); others stay tight FP32.
  const bool wmma_path = (ggml_type == 10u || ggml_type == 16u);
  const float atol = wmma_path ? 5e-3f : 5e-4f;
  const float rtol = wmma_path ? 1e-2f : 5e-4f;
  for (uint32_t r = 0; r < rows; ++r) {
    if (!std::isfinite(h_out[r]) || !std::isfinite(h_ref[r])) ok = false;
    const float err = std::fabs(h_out[r] - h_ref[r]);
    const float rel = err / std::max(1e-6f, std::fabs(h_ref[r]));
    max_abs = std::max(max_abs, err);
    max_rel = std::max(max_rel, rel);
    if (err > atol && rel > rtol) ok = false;
  }
  std::cout << "  [" << std::left << std::setw(8) << name << " " << std::right << std::setw(3) << rows
            << "x" << std::left << std::setw(3) << cols << "] max_abs=" << std::scientific
            << std::setprecision(2) << max_abs << " max_rel=" << max_rel
            << " -> " << (ok ? "PASS" : "FAIL") << "\n";
  return ok ? 0 : 1;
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
  struct Case { uint32_t t; const char* name; };
  static constexpr Case kCases[] = {
      {0u, "F32"},    {1u, "F16"},    {30u, "BF16"},
      {2u, "Q4_0"},   {3u, "Q4_1"},   {6u, "Q5_0"},   {7u, "Q5_1"},
      {8u, "Q8_0"},   {9u, "Q8_1"},
      {10u, "Q2_K"},  {11u, "Q3_K"},  {12u, "Q4_K"},  {13u, "Q5_K"},  {14u, "Q6_K"},
      {16u, "IQ2XXS"},{21u, "IQ3_S"}, {23u, "IQ4_XS"},
  };
  std::mt19937 rng(2027);
  for (int dev = 0; dev < count; ++dev) {
    if (cudaSetDevice(dev) != cudaSuccess) return 1;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 1;
    std::cout << "\n=== GPU " << dev << ": " << prop.name << " (sm_" << prop.major << prop.minor << ") ===\n";
    for (const auto& c : kCases) {
      if (test_type(c.t, c.name, 64u, 256u, rng) != 0) return 1;
      if (test_type(c.t, c.name, 5u, 256u, rng) != 0) return 1; // odd tail-warp
    }
  }
  if (felsic::kernels::quant_type_supported(999u) || felsic::kernels::quant_row_bytes(999u, 256u) != 0ULL) {
    std::cerr << "[FAIL] unsupported type guard failed\n";
    return 1;
  }
  std::cout << "\n[PASS] Unified quant dispatcher (17 formats, nominal + tail-warp) passed on " << count << " GPU(s).\n";
  return 0;
#endif
}
