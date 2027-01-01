// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/klein9b_double_block.hpp"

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
  bool alloc(size_t n) { return cudaMalloc(&ptr, n * sizeof(T)) == cudaSuccess; }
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

int run_case(const char* label, const felsic::kernels::Klein9BDoubleBlockDesc& desc, bool in_place, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const size_t il = desc.img_len, tl = desc.txt_len, s = il + tl;
  const size_t h = desc.hidden, m = desc.mlp_hidden;

  std::vector<float> h_img(il * h), h_txt(tl * h);
  std::vector<float> i_sh(h), i_sc(h), i_g(h), t_sh(h), t_sc(h), t_g(h);
  std::vector<uint16_t> i_qn(desc.head_dim), i_kn(desc.head_dim), t_qn(desc.head_dim), t_kn(desc.head_dim);
  std::vector<float> h_cos(s * (desc.head_dim / 2)), h_sin(s * (desc.head_dim / 2));

  for (auto& v : h_img) v = dist(rng);
  for (auto& v : h_txt) v = dist(rng);
  for (auto& v : i_sh) v = 0.1f * dist(rng);
  for (auto& v : i_sc) v = 0.1f * dist(rng);
  for (auto& v : i_g) v = 0.2f * dist(rng);
  for (auto& v : t_sh) v = 0.1f * dist(rng);
  for (auto& v : t_sc) v = 0.1f * dist(rng);
  for (auto& v : t_g) v = 0.2f * dist(rng);
  for (auto& v : i_qn) v = encode_bf16(0.8f + 0.4f * dist(rng));
  for (auto& v : i_kn) v = encode_bf16(0.8f + 0.4f * dist(rng));
  for (auto& v : t_qn) v = encode_bf16(0.8f + 0.4f * dist(rng));
  for (auto& v : t_kn) v = encode_bf16(0.8f + 0.4f * dist(rng));
  for (size_t t = 0; t < s; ++t) {
    for (uint32_t p = 0; p < desc.head_dim / 2; ++p) {
      const float ang = static_cast<float>(t) * 0.03f / std::pow(10000.0f, static_cast<float>(2 * p) / desc.head_dim);
      h_cos[t * (desc.head_dim / 2) + p] = std::cos(ang);
      h_sin[t * (desc.head_dim / 2) + p] = std::sin(ang);
    }
  }

  auto i_wqkv = make_q4_0(rng, 3u * desc.hidden, desc.hidden);
  auto i_wproj = make_q4_0(rng, desc.hidden, desc.hidden);
  auto i_wg = make_q4_0(rng, desc.mlp_hidden, desc.hidden);
  auto i_wu = make_q4_0(rng, desc.mlp_hidden, desc.hidden);
  auto i_wd = make_q4_0(rng, desc.hidden, desc.mlp_hidden);
  auto t_wqkv = make_q4_0(rng, 3u * desc.hidden, desc.hidden);
  auto t_wproj = make_q4_0(rng, desc.hidden, desc.hidden);
  auto t_wg = make_q4_0(rng, desc.mlp_hidden, desc.hidden);
  auto t_wu = make_q4_0(rng, desc.mlp_hidden, desc.hidden);
  auto t_wd = make_q4_0(rng, desc.hidden, desc.mlp_hidden);

  std::vector<float> c_in(il * h), c_tn(tl * h), c_iqkv(il * 3u * h), c_tqkv(tl * 3u * h),
      c_jq(s * h), c_jk(s * h), c_jv(s * h), c_jqr(s * h), c_jkr(s * h), c_ja(s * h),
      c_ip(il * h), c_tp(tl * h), c_img(il * m), c_imu(il * m), c_tmg(tl * m), c_tmu(tl * m),
      cpu_img_out(il * h), cpu_txt_out(tl * h);

  felsic::kernels::Klein9BDoubleBlockWeights h_w{
      i_sh.data(), i_sc.data(), i_g.data(), i_wqkv.data(), i_qn.data(), i_kn.data(),
      i_wproj.data(), i_wg.data(), i_wu.data(), i_wd.data(),
      t_sh.data(), t_sc.data(), t_g.data(), t_wqkv.data(), t_qn.data(), t_kn.data(),
      t_wproj.data(), t_wg.data(), t_wu.data(), t_wd.data(),
      h_cos.data(), h_sin.data()};
  felsic::kernels::Klein9BDoubleBlockWorkspace h_ws{
      c_in.data(), c_tn.data(), c_iqkv.data(), c_tqkv.data(),
      c_jq.data(), c_jk.data(), c_jv.data(), c_jqr.data(), c_jkr.data(), c_ja.data(),
      c_ip.data(), c_tp.data(), c_img.data(), c_imu.data(), c_tmg.data(), c_tmu.data()};

  if (felsic::kernels::klein9b_double_block_ref_f32(desc, h_w, h_img.data(), h_txt.data(),
                                                    cpu_img_out.data(), cpu_txt_out.data(), h_ws) != 0) {
    return 1;
  }

  CudaBuf<float> d_img, d_txt, d_img_obuf, d_txt_obuf, d_ish, d_isc, d_ig, d_tsh, d_tsc, d_tg, d_cos, d_sin;
  CudaBuf<uint16_t> d_iqn, d_ikn, d_tqn, d_tkn;
  CudaBuf<felsic::kernels::BlockQ4_0> d_iwqkv, d_iwproj, d_iwg, d_iwu, d_iwd, d_twqkv, d_twproj, d_twg, d_twu, d_twd;
  CudaBuf<float> w_in, w_tn, w_iqkv, w_tqkv, w_jq, w_jk, w_jv, w_jqr, w_jkr, w_ja, w_ip, w_tp, w_img, w_imu, w_tmg, w_tmu;

  if (!d_img.upload(h_img) || !d_txt.upload(h_txt) ||
      (!in_place && (!d_img_obuf.alloc(il * h) || !d_txt_obuf.alloc(tl * h))) ||
      !d_ish.upload(i_sh) || !d_isc.upload(i_sc) || !d_ig.upload(i_g) ||
      !d_tsh.upload(t_sh) || !d_tsc.upload(t_sc) || !d_tg.upload(t_g) ||
      !d_cos.upload(h_cos) || !d_sin.upload(h_sin) ||
      !d_iqn.upload(i_qn) || !d_ikn.upload(i_kn) || !d_tqn.upload(t_qn) || !d_tkn.upload(t_kn) ||
      !d_iwqkv.upload(i_wqkv) || !d_iwproj.upload(i_wproj) || !d_iwg.upload(i_wg) || !d_iwu.upload(i_wu) || !d_iwd.upload(i_wd) ||
      !d_twqkv.upload(t_wqkv) || !d_twproj.upload(t_wproj) || !d_twg.upload(t_wg) || !d_twu.upload(t_wu) || !d_twd.upload(t_wd) ||
      !w_in.alloc(il * h) || !w_tn.alloc(tl * h) || !w_iqkv.alloc(il * 3u * h) || !w_tqkv.alloc(tl * 3u * h) ||
      !w_jq.alloc(s * h) || !w_jk.alloc(s * h) || !w_jv.alloc(s * h) || !w_jqr.alloc(s * h) || !w_jkr.alloc(s * h) || !w_ja.alloc(s * h) ||
      !w_ip.alloc(il * h) || !w_tp.alloc(tl * h) || !w_img.alloc(il * m) || !w_imu.alloc(il * m) || !w_tmg.alloc(tl * m) || !w_tmu.alloc(tl * m)) {
    return 1;
  }

  float* d_img_out = in_place ? d_img.ptr : d_img_obuf.ptr;
  float* d_txt_out = in_place ? d_txt.ptr : d_txt_obuf.ptr;
  felsic::kernels::Klein9BDoubleBlockWeights d_w{
      d_ish.ptr, d_isc.ptr, d_ig.ptr, d_iwqkv.ptr, d_iqn.ptr, d_ikn.ptr, d_iwproj.ptr, d_iwg.ptr, d_iwu.ptr, d_iwd.ptr,
      d_tsh.ptr, d_tsc.ptr, d_tg.ptr, d_twqkv.ptr, d_tqn.ptr, d_tkn.ptr, d_twproj.ptr, d_twg.ptr, d_twu.ptr, d_twd.ptr,
      d_cos.ptr, d_sin.ptr};
  felsic::kernels::Klein9BDoubleBlockWorkspace d_ws{
      w_in.ptr, w_tn.ptr, w_iqkv.ptr, w_tqkv.ptr,
      w_jq.ptr, w_jk.ptr, w_jv.ptr, w_jqr.ptr, w_jkr.ptr, w_ja.ptr,
      w_ip.ptr, w_tp.ptr, w_img.ptr, w_imu.ptr, w_tmg.ptr, w_tmu.ptr};

  const int rc = felsic::kernels::launch_klein9b_double_block_f32(desc, d_w, d_img.ptr, d_txt.ptr, d_img_out, d_txt_out, d_ws);
  if (cudaDeviceSynchronize() != cudaSuccess) return 1;

  std::vector<float> got_img(il * h), got_txt(tl * h);
  if (cudaMemcpy(got_img.data(), d_img_out, got_img.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
  if (cudaMemcpy(got_txt.data(), d_txt_out, got_txt.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;

  float ia = 0.0f, ir = 0.0f, ta = 0.0f, tr = 0.0f;
  // BF16 WMMA Tensor Core path is used when tokens >= 16 (7 mantissa bits).
  const float img_tol = (desc.img_len >= 16u) ? 5e-3f : 5e-4f;
  const float txt_tol = (desc.txt_len >= 16u) ? 5e-3f : 5e-4f;
  const bool ok = (rc == 0) &&
                  check_allclose(got_img, cpu_img_out, img_tol, img_tol, ia, ir) &&
                  check_allclose(got_txt, cpu_txt_out, txt_tol, txt_tol, ta, tr);
  std::cout << "  [" << label << "] rc=" << rc
            << " img_err=" << std::scientific << std::setprecision(2) << ia
            << " txt_err=" << ta << " -> " << (ok ? "PASS" : "FAIL") << "\n";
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
  std::mt19937 rng(2026);
  for (int dev = 0; dev < count; ++dev) {
    if (cudaSetDevice(dev) != cudaSuccess) return 1;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 1;
    std::cout << "=== GPU " << dev << ": " << prop.name << " (sm_" << prop.major << prop.minor << ") ===\n";
    if (run_case("nominal_16i_8t ", {16, 8, 256, 4, 64, 512, 1e-6f, 0.0f}, false, rng) != 0) return 1;
    if (run_case("odd_13i_5t_tail", {13, 5, 128, 2, 64, 192, 1e-6f, 0.0f}, false, rng) != 0) return 1;
    if (run_case("inplace_16i_8t ", {16, 8, 256, 4, 64, 512, 1e-6f, 0.0f}, true, rng) != 0) return 1;
  }
  return 0;
#endif
}
