// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/klein9b_block.hpp"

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
template <typename T>
struct CudaBuf {
  T* ptr = nullptr;
  CudaBuf() = default;
  CudaBuf(const CudaBuf&) = delete;
  CudaBuf& operator=(const CudaBuf&) = delete;
  ~CudaBuf() {
    if (ptr) cudaFree(ptr);
  }
  bool alloc(size_t count) {
    return cudaMalloc(&ptr, count * sizeof(T)) == cudaSuccess;
  }
  bool upload(const std::vector<T>& src) {
    if (!alloc(src.size())) return false;
    return cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
  }
};

uint16_t encode_f16(float v) {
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

std::vector<felsic::kernels::BlockQ4_0> make_q4_0(std::mt19937& rng, uint32_t rows, uint32_t cols) {
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.005f, 0.02f);
  std::vector<felsic::kernels::BlockQ4_0> out(static_cast<size_t>(rows) * (cols / felsic::kernels::kQk40));
  for (auto& blk : out) {
    blk.d = encode_f16(scale_dist(rng));
    for (int i = 0; i < 16; ++i) blk.qs[i] = static_cast<uint8_t>(byte_dist(rng));
  }
  return out;
}

int run_case(const char* label, const felsic::kernels::Klein9BSingleBlockDesc& desc, bool in_place, std::mt19937& rng) {
  std::uniform_real_distribution<float> val_dist(-1.0f, 1.0f);
  const size_t s = desc.seq_len;
  const size_t h = desc.hidden;
  const size_t m = desc.mlp_hidden;
  const size_t concat_dim = h + m;

  std::vector<float> h_x(s * h);
  std::vector<float> h_shift(h), h_scale(h), h_gate(h);
  std::vector<uint16_t> h_qn(desc.head_dim), h_kn(desc.head_dim);
  std::vector<float> h_cos(s * (desc.head_dim / 2));
  std::vector<float> h_sin(s * (desc.head_dim / 2));

  // Non-zero mean offset on x_in to exercise AdaLN normalization.
  for (auto& v : h_x) v = 250.0f + val_dist(rng);
  for (auto& v : h_shift) v = 0.1f * val_dist(rng);
  for (auto& v : h_scale) v = 0.1f * val_dist(rng);
  for (auto& v : h_gate) v = 0.2f * val_dist(rng);
  for (auto& v : h_qn) v = encode_bf16(0.8f + 0.4f * val_dist(rng));
  for (auto& v : h_kn) v = encode_bf16(0.8f + 0.4f * val_dist(rng));
  for (size_t t = 0; t < s; ++t) {
    for (uint32_t p = 0; p < desc.head_dim / 2; ++p) {
      const float ang = static_cast<float>(t) * 0.03f / std::pow(10000.0f, static_cast<float>(2 * p) / desc.head_dim);
      h_cos[t * (desc.head_dim / 2) + p] = std::cos(ang);
      h_sin[t * (desc.head_dim / 2) + p] = std::sin(ang);
    }
  }

  auto w_qkv = make_q4_0(rng, static_cast<uint32_t>(3u * h), desc.hidden);
  auto w_gate = make_q4_0(rng, desc.mlp_hidden, desc.hidden);
  auto w_up = make_q4_0(rng, desc.mlp_hidden, desc.hidden);
  auto w_out = make_q4_0(rng, desc.hidden, static_cast<uint32_t>(concat_dim));

  std::vector<float> cpu_h_norm(s * h), cpu_qkv(s * 3u * h), cpu_q(s * h), cpu_k(s * h),
      cpu_qr(s * h), cpu_kr(s * h), cpu_v(s * h), cpu_attn(s * h), cpu_mg(s * m), cpu_mu(s * m),
      cpu_concat(s * concat_dim), cpu_proj(s * h), cpu_y(s * h);

  felsic::kernels::Klein9BSingleBlockWeights h_w{
      h_shift.data(), h_scale.data(), h_gate.data(),
      w_qkv.data(), w_gate.data(), w_up.data(), w_out.data(),
      h_qn.data(), h_kn.data(), h_cos.data(), h_sin.data()};
  felsic::kernels::Klein9BSingleBlockWorkspace h_ws{
      cpu_h_norm.data(), cpu_qkv.data(), cpu_q.data(), cpu_k.data(),
      cpu_qr.data(), cpu_kr.data(), cpu_v.data(), cpu_attn.data(),
      cpu_mg.data(), cpu_mu.data(), cpu_concat.data(), cpu_proj.data()};

  if (felsic::kernels::klein9b_single_block_ref_f32(desc, h_w, h_x.data(), cpu_y.data(), h_ws) != 0) {
    std::cerr << "[FAIL] CPU ref rejected " << label << "\n";
    return 1;
  }

  CudaBuf<float> d_x, d_y_buf, d_shift, d_scale, d_gate, d_cos, d_sin;
  CudaBuf<uint16_t> d_qn, d_kn;
  CudaBuf<felsic::kernels::BlockQ4_0> d_wqkv, d_wg, d_wu, d_wo;
  CudaBuf<float> ws_h_norm, ws_qkv, ws_q, ws_k, ws_qr, ws_kr, ws_v, ws_attn, ws_mg, ws_mu, ws_concat, ws_proj;

  if (!d_x.upload(h_x) || !d_shift.upload(h_shift) || !d_scale.upload(h_scale) || !d_gate.upload(h_gate) ||
      !d_cos.upload(h_cos) || !d_sin.upload(h_sin) || !d_qn.upload(h_qn) || !d_kn.upload(h_kn) ||
      !d_wqkv.upload(w_qkv) || !d_wg.upload(w_gate) || !d_wu.upload(w_up) || !d_wo.upload(w_out) ||
      (!in_place && !d_y_buf.alloc(h_x.size())) ||
      !ws_h_norm.alloc(cpu_h_norm.size()) || !ws_qkv.alloc(cpu_qkv.size()) ||
      !ws_q.alloc(cpu_q.size()) || !ws_k.alloc(cpu_k.size()) ||
      !ws_qr.alloc(cpu_qr.size()) || !ws_kr.alloc(cpu_kr.size()) ||
      !ws_v.alloc(cpu_v.size()) || !ws_attn.alloc(cpu_attn.size()) ||
      !ws_mg.alloc(cpu_mg.size()) || !ws_mu.alloc(cpu_mu.size()) ||
      !ws_concat.alloc(cpu_concat.size()) || !ws_proj.alloc(cpu_proj.size())) {
    std::cerr << "[CUDA ERR] allocation/upload failed for " << label << "\n";
    return 1;
  }

  float* d_y = in_place ? d_x.ptr : d_y_buf.ptr;
  felsic::kernels::Klein9BSingleBlockWeights d_w{
      d_shift.ptr, d_scale.ptr, d_gate.ptr,
      d_wqkv.ptr, d_wg.ptr, d_wu.ptr, d_wo.ptr,
      d_qn.ptr, d_kn.ptr, d_cos.ptr, d_sin.ptr};
  felsic::kernels::Klein9BSingleBlockWorkspace d_ws{
      ws_h_norm.ptr, ws_qkv.ptr, ws_q.ptr, ws_k.ptr,
      ws_qr.ptr, ws_kr.ptr, ws_v.ptr, ws_attn.ptr,
      ws_mg.ptr, ws_mu.ptr, ws_concat.ptr, ws_proj.ptr};

  const int rc = felsic::kernels::launch_klein9b_single_block_f32(desc, d_w, d_x.ptr, d_y, d_ws);
  if (cudaDeviceSynchronize() != cudaSuccess) {
    std::cerr << "[CUDA ERR] sync failed for " << label << "\n";
    return 1;
  }

  std::vector<float> h_out(h_x.size());
  if (cudaMemcpy(h_out.data(), d_y, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::cerr << "[CUDA ERR] D2H copy failed for " << label << "\n";
    return 1;
  }

  float max_abs = 0.0f, max_rel = 0.0f;
  const bool ok = (rc == 0) && check_allclose(h_out, cpu_y, 5e-3f, 5e-4f, max_abs, max_rel);
  std::cout << "  [" << label << "] rc=" << rc
            << " max_abs=" << std::scientific << std::setprecision(2) << max_abs
            << " max_rel=" << max_rel << " -> " << (ok ? "PASS" : "FAIL") << "\n";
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
    std::cerr << "[FAIL] No CUDA devices found\n";
    return 1;
  }
  std::mt19937 rng(2026);
  for (int dev = 0; dev < count; ++dev) {
    if (cudaSetDevice(dev) != cudaSuccess) return 1;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 1;
    std::cout << "=== GPU " << dev << ": " << prop.name << " (sm_" << prop.major << prop.minor << ") ===\n";
    if (run_case("nominal_16x256", {16, 256, 4, 64, 512, 1e-6f, 0.0f}, false, rng) != 0) return 1;
    if (run_case("odd_13x128_tail", {13, 128, 2, 64, 192, 1e-6f, 0.0f}, false, rng) != 0) return 1;
    if (run_case("inplace_16x256", {16, 256, 4, 64, 512, 1e-6f, 0.0f}, true, rng) != 0) return 1;
  }
  return 0;
#endif
}
