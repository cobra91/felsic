// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic_kernels/h3_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

uint16_t f32_to_f16_bits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<float>::infinity();
    const float e = std::fabs(a[i] - b[i]);
    if (e > m) m = e;
  }
  return m;
}

float rel_l2_err(const std::vector<float>& ref, const std::vector<float>& got) {
  if (ref.size() != got.size()) return std::numeric_limits<float>::infinity();
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) return std::numeric_limits<float>::infinity();
    const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
    num += d * d;
    den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  return (den > 0.0) ? static_cast<float>(std::sqrt(num / den)) : static_cast<float>(std::sqrt(num));
}

bool check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    std::cerr << "CUDA error at " << msg << ": " << cudaGetErrorString(err) << "\n";
    return false;
  }
  return true;
}

bool test_adaln_interp() {
  constexpr uint32_t C = 8;
  const uint32_t lengths[] = {1, 1025};
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  const float ts[] = {-0.2f, 0.0f, 0.1234f, 0.5f, 0.9995f, 1.0f, 1.5f};

  float worst = 0.0f;
  for (uint32_t L : lengths) {
    std::vector<float> table(static_cast<size_t>(C) * L);
    for (auto& v : table) v = dist(rng);

    float* d_table = nullptr;
    float* d_out = nullptr;
    bool ok_cuda = check_cuda(cudaMalloc(&d_table, table.size() * sizeof(float)), "alloc table") &&
                   check_cuda(cudaMalloc(&d_out, C * sizeof(float)), "alloc out") &&
                   check_cuda(cudaMemcpy(d_table, table.data(), table.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy table");
    if (ok_cuda) {
      for (float t : ts) {
        std::vector<float> ref(C), got(C);
        felsic::kernels::h3_adaln_table_interp_ref_f32(table.data(), C, L, t, ref.data());
        if (felsic::kernels::launch_h3_adaln_table_interp_f32(d_table, C, L, t, d_out) != 0 ||
            !check_cuda(cudaMemcpy(got.data(), d_out, C * sizeof(float), cudaMemcpyDeviceToHost), "cpy out")) {
          ok_cuda = false;
          break;
        }
        worst = std::max(worst, max_abs_err(ref, got));
      }
    }
    if (d_table) cudaFree(d_table);
    if (d_out) cudaFree(d_out);
    if (!ok_cuda) return false;
  }
  const bool ok = worst < 1e-5f;
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << "h3_adaln_table_interp_f32 (L=1,1025) max_abs_err=" << worst << "\n";
  return ok;
}

bool test_rmsnorm_f16() {
  struct Case { uint32_t rows, dim; float offset; };
  const Case cases[] = {{1, 5376, 0.0f}, {7, 131, 3.5f}, {16, 128, -1.25f}};
  std::mt19937 rng(123);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  float worst = 0.0f;
  for (const auto& cs : cases) {
    std::vector<float> x(static_cast<size_t>(cs.rows) * cs.dim);
    std::vector<uint16_t> scale(cs.dim);
    for (auto& v : x) v = nd(rng) + cs.offset;
    for (auto& s : scale) s = f32_to_f16_bits(0.5f + nd(rng) * 0.25f);
    std::vector<float> ref(x.size()), got(x.size());
    felsic::kernels::h3_rmsnorm_f16_ref_f32(x.data(), scale.data(), ref.data(), cs.rows, cs.dim);

    float *d_x = nullptr, *d_y = nullptr;
    uint16_t* d_s = nullptr;
    bool ok_cuda = check_cuda(cudaMalloc(&d_x, x.size() * sizeof(float)), "alloc x") &&
                   check_cuda(cudaMalloc(&d_s, scale.size() * sizeof(uint16_t)), "alloc s") &&
                   check_cuda(cudaMalloc(&d_y, got.size() * sizeof(float)), "alloc y") &&
                   check_cuda(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x") &&
                   check_cuda(cudaMemcpy(d_s, scale.data(), scale.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cpy s") &&
                   felsic::kernels::launch_h3_rmsnorm_f16_f32(d_x, d_s, d_y, cs.rows, cs.dim) == 0 &&
                   check_cuda(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy y");
    if (d_x) cudaFree(d_x);
    if (d_s) cudaFree(d_s);
    if (d_y) cudaFree(d_y);
    if (!ok_cuda) return false;
    worst = std::max(worst, max_abs_err(ref, got));
  }
  const bool ok = worst < 1e-4f;
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << "h3_rmsnorm_f16_f32 (nominal+odd+offset) max_abs_err=" << worst << "\n";
  return ok;
}

bool test_layernorm_and_res_scale_f16() {
  struct Case { uint32_t rows, dim; float offset; bool with_bias; bool inplace; };
  const Case cases[] = {
      {7, 131, 2.75f, true, false},
      {5, 517, 1000.0f, false, true}, // >256 stride loop, large mean offset, null bias, in-place!
  };
  std::mt19937 rng(555);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  float e_ln = 0.0f, e_ra = 0.0f;
  for (const auto& cs : cases) {
    std::vector<float> x(static_cast<size_t>(cs.rows) * cs.dim), delta(static_cast<size_t>(cs.rows) * cs.dim);
    std::vector<uint16_t> sc(cs.dim), bi(cs.dim);
    for (auto& v : x) v = nd(rng) + cs.offset;
    for (auto& v : delta) v = nd(rng);
    for (auto& s : sc) s = f32_to_f16_bits(0.75f + nd(rng) * 0.25f);
    for (auto& b : bi) b = f32_to_f16_bits(nd(rng) * 0.25f);

    std::vector<float> ref_ln(x.size()), got_ln(x.size());
    std::vector<float> ref_ra(x.size()), got_ra(x.size());
    felsic::kernels::h3_layernorm_f16_ref_f32(x.data(), sc.data(), cs.with_bias ? bi.data() : nullptr,
                                              ref_ln.data(), cs.rows, cs.dim);
    felsic::kernels::h3_residual_scale_add_f16_ref_f32(x.data(), delta.data(), sc.data(),
                                                       ref_ra.data(), cs.rows, cs.dim);

    float *d_x = nullptr, *d_d = nullptr, *d_yln = nullptr, *d_yra = nullptr;
    uint16_t *d_s = nullptr, *d_b = nullptr;
    bool ok_cuda = check_cuda(cudaMalloc(&d_x, x.size() * sizeof(float)), "alloc x") &&
                   check_cuda(cudaMalloc(&d_d, delta.size() * sizeof(float)), "alloc d") &&
                   check_cuda(cudaMalloc(&d_s, sc.size() * sizeof(uint16_t)), "alloc s") &&
                   (!cs.with_bias || check_cuda(cudaMalloc(&d_b, bi.size() * sizeof(uint16_t)), "alloc b")) &&
                   check_cuda(cudaMalloc(&d_yln, got_ln.size() * sizeof(float)), "alloc yln") &&
                   (cs.inplace || check_cuda(cudaMalloc(&d_yra, got_ra.size() * sizeof(float)), "alloc yra")) &&
                   check_cuda(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x") &&
                   check_cuda(cudaMemcpy(d_d, delta.data(), delta.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy d") &&
                   check_cuda(cudaMemcpy(d_s, sc.data(), sc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cpy s") &&
                   (!cs.with_bias || check_cuda(cudaMemcpy(d_b, bi.data(), bi.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cpy b")) &&
                   felsic::kernels::launch_h3_layernorm_f16_f32(d_x, d_s, cs.with_bias ? d_b : nullptr, d_yln, cs.rows, cs.dim) == 0 &&
                   felsic::kernels::launch_h3_residual_scale_add_f16_f32(d_x, d_d, d_s, cs.inplace ? d_x : d_yra, cs.rows, cs.dim) == 0 &&
                   check_cuda(cudaMemcpy(got_ln.data(), d_yln, got_ln.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy yln") &&
                   check_cuda(cudaMemcpy(got_ra.data(), cs.inplace ? d_x : d_yra, got_ra.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy yra");
    if (d_x) cudaFree(d_x);
    if (d_d) cudaFree(d_d);
    if (d_s) cudaFree(d_s);
    if (d_b) cudaFree(d_b);
    if (d_yln) cudaFree(d_yln);
    if (d_yra) cudaFree(d_yra);
    if (!ok_cuda) return false;
    e_ln = std::max(e_ln, max_abs_err(ref_ln, got_ln));
    e_ra = std::max(e_ra, max_abs_err(ref_ra, got_ra));
  }
  const bool ok = e_ln < 1e-3f && e_ra < 1e-5f;
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << "h3_layernorm/res_scale_add_f16_f32 (D=131,517 offset=2.75,1000 nullbias+inplace) ln_err="
            << e_ln << " ra_err=" << e_ra << "\n";
  return ok;
}

bool test_rope_3d() {
  constexpr uint32_t T = 9, H = 6, DT = 32, DH = 48, DW = 48;
  constexpr uint32_t HD = DT + DH + DW;
  std::mt19937 rng(777);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> x(static_cast<size_t>(T) * H * HD);
  std::vector<float> coords(static_cast<size_t>(T) * 3);
  std::vector<float> ft(DT / 2), fh(DH / 2), fw(DW / 2);
  for (auto& v : x) v = nd(rng);
  for (uint32_t i = 0; i < T; ++i) {
    coords[i * 3 + 0] = static_cast<float>(i);
    coords[i * 3 + 1] = static_cast<float>(i % 3);
    coords[i * 3 + 2] = static_cast<float>((i * 2) % 5);
  }
  for (uint32_t p = 0; p < DT / 2; ++p) ft[p] = std::pow(10000.0f, -2.0f * p / DT);
  for (uint32_t p = 0; p < DH / 2; ++p) fh[p] = std::pow(10000.0f, -2.0f * p / DH);
  for (uint32_t p = 0; p < DW / 2; ++p) fw[p] = std::pow(10000.0f, -2.0f * p / DW);

  std::vector<float> ref(x.size()), got(x.size());
  felsic::kernels::h3_rope_3d_apply_ref_f32(x.data(), coords.data(), ft.data(), fh.data(), fw.data(),
                                            ref.data(), T, H, DT, DH, DW);

  float *d_x = nullptr, *d_c = nullptr, *d_ft = nullptr, *d_fh = nullptr, *d_fw = nullptr, *d_y = nullptr;
  bool ok_cuda = check_cuda(cudaMalloc(&d_x, x.size() * sizeof(float)), "alloc x") &&
                 check_cuda(cudaMalloc(&d_c, coords.size() * sizeof(float)), "alloc c") &&
                 check_cuda(cudaMalloc(&d_ft, ft.size() * sizeof(float)), "alloc ft") &&
                 check_cuda(cudaMalloc(&d_fh, fh.size() * sizeof(float)), "alloc fh") &&
                 check_cuda(cudaMalloc(&d_fw, fw.size() * sizeof(float)), "alloc fw") &&
                 check_cuda(cudaMalloc(&d_y, got.size() * sizeof(float)), "alloc y") &&
                 check_cuda(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x") &&
                 check_cuda(cudaMemcpy(d_c, coords.data(), coords.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy c") &&
                 check_cuda(cudaMemcpy(d_ft, ft.data(), ft.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy ft") &&
                 check_cuda(cudaMemcpy(d_fh, fh.data(), fh.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy fh") &&
                 check_cuda(cudaMemcpy(d_fw, fw.data(), fw.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy fw") &&
                 felsic::kernels::launch_h3_rope_3d_apply_f32(d_x, d_c, d_ft, d_fh, d_fw, d_y, T, H, DT, DH, DW) == 0 &&
                 check_cuda(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy y");
  if (d_x) cudaFree(d_x);
  if (d_c) cudaFree(d_c);
  if (d_ft) cudaFree(d_ft);
  if (d_fh) cudaFree(d_fh);
  if (d_fw) cudaFree(d_fw);
  if (d_y) cudaFree(d_y);
  if (!ok_cuda) return false;
  const float worst = max_abs_err(ref, got);
  const bool ok = worst < 1e-5f;
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << "h3_rope_3d_apply_f32 max_abs_err=" << worst << "\n";
  return ok;
}

uint16_t f32_to_bf16_bits(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return static_cast<uint16_t>(bits >> 16);
}

bool test_f16_bf16_gemm() {
  constexpr uint32_t M = 3, N = 29, K = 131;
  std::mt19937 rng(444);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::vector<uint16_t> w16(static_cast<size_t>(N) * K), b16(N);
  std::vector<uint16_t> wbf(static_cast<size_t>(N) * K), bbf(N);
  for (size_t i = 0; i < w16.size(); ++i) {
    const float v = nd(rng);
    w16[i] = f32_to_f16_bits(v);
    wbf[i] = f32_to_bf16_bits(v);
  }
  for (uint32_t r = 0; r < N; ++r) {
    const float v = nd(rng);
    b16[r] = f32_to_f16_bits(v);
    bbf[r] = f32_to_bf16_bits(v);
  }
  std::vector<float> x(static_cast<size_t>(M) * K);
  for (auto& v : x) v = nd(rng);

  std::vector<float> ref16(static_cast<size_t>(M) * N), got16(static_cast<size_t>(M) * N);
  std::vector<float> refbf(static_cast<size_t>(M) * N), gotbf(static_cast<size_t>(M) * N);
  felsic::kernels::h3_f16_gemm_ref_f32(w16.data(), b16.data(), x.data(), ref16.data(), M, N, K);
  felsic::kernels::h3_bf16_gemm_ref_f32(wbf.data(), bbf.data(), x.data(), refbf.data(), M, N, K);

  uint16_t *d_w16 = nullptr, *d_b16 = nullptr, *d_wbf = nullptr, *d_bbf = nullptr;
  float *d_x = nullptr, *d_y16 = nullptr, *d_ybf = nullptr;
  bool ok_cuda = check_cuda(cudaMalloc(&d_w16, w16.size() * sizeof(uint16_t)), "alloc w16") &&
                 check_cuda(cudaMalloc(&d_b16, b16.size() * sizeof(uint16_t)), "alloc b16") &&
                 check_cuda(cudaMalloc(&d_wbf, wbf.size() * sizeof(uint16_t)), "alloc wbf") &&
                 check_cuda(cudaMalloc(&d_bbf, bbf.size() * sizeof(uint16_t)), "alloc bbf") &&
                 check_cuda(cudaMalloc(&d_x, x.size() * sizeof(float)), "alloc x") &&
                 check_cuda(cudaMalloc(&d_y16, got16.size() * sizeof(float)), "alloc y16") &&
                 check_cuda(cudaMalloc(&d_ybf, gotbf.size() * sizeof(float)), "alloc ybf") &&
                 check_cuda(cudaMemcpy(d_w16, w16.data(), w16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cpy w16") &&
                 check_cuda(cudaMemcpy(d_b16, b16.data(), b16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cpy b16") &&
                 check_cuda(cudaMemcpy(d_wbf, wbf.data(), wbf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cpy wbf") &&
                 check_cuda(cudaMemcpy(d_bbf, bbf.data(), bbf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cpy bbf") &&
                 check_cuda(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x") &&
                 felsic::kernels::launch_h3_f16_gemm_f32(d_w16, d_b16, d_x, d_y16, M, N, K) == 0 &&
                 felsic::kernels::launch_h3_bf16_gemm_f32(d_wbf, d_bbf, d_x, d_ybf, M, N, K) == 0 &&
                 check_cuda(cudaMemcpy(got16.data(), d_y16, got16.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy y16") &&
                 check_cuda(cudaMemcpy(gotbf.data(), d_ybf, gotbf.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy ybf");
  if (d_w16) cudaFree(d_w16);
  if (d_b16) cudaFree(d_b16);
  if (d_wbf) cudaFree(d_wbf);
  if (d_bbf) cudaFree(d_bbf);
  if (d_x) cudaFree(d_x);
  if (d_y16) cudaFree(d_y16);
  if (d_ybf) cudaFree(d_ybf);
  if (!ok_cuda) return false;
  const float e16 = max_abs_err(ref16, got16);
  const float ebf = max_abs_err(refbf, gotbf);
  const bool ok = e16 < 1e-4f && ebf < 1e-4f;
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << "h3_f16/bf16_gemm_f32 (M=3 N=29 K=131) f16_err=" << e16
            << " bf16_err=" << ebf << "\n";
  return ok;
}

bool test_iq2xxs_gemm() {
  constexpr uint32_t M = 5, N = 37, K = 512;
  const uint32_t nb = K / felsic::kernels::kQkK;
  std::mt19937 rng(1616);
  std::uniform_int_distribution<int> u16_dist(0, 65535);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  std::vector<felsic::kernels::BlockIQ2XXS> w(static_cast<size_t>(N) * nb);
  for (auto& blk : w) {
    blk.d = f32_to_f16_bits(0.01f);
    for (auto& q : blk.qs) q = static_cast<uint16_t>(u16_dist(rng));
  }
  std::vector<float> x(static_cast<size_t>(M) * K);
  for (auto& v : x) v = nd(rng);
  std::vector<float> ref(static_cast<size_t>(M) * N), got(static_cast<size_t>(M) * N);
  felsic::kernels::h3_iq2xxs_gemm_ref_f32(w.data(), x.data(), ref.data(), M, N, K);

  felsic::kernels::BlockIQ2XXS* d_w = nullptr;
  float *d_x = nullptr, *d_y = nullptr;
  bool ok_cuda = check_cuda(cudaMalloc(&d_w, w.size() * sizeof(felsic::kernels::BlockIQ2XXS)), "alloc w") &&
                 check_cuda(cudaMalloc(&d_x, x.size() * sizeof(float)), "alloc x") &&
                 check_cuda(cudaMalloc(&d_y, got.size() * sizeof(float)), "alloc y") &&
                 check_cuda(cudaMemcpy(d_w, w.data(), w.size() * sizeof(felsic::kernels::BlockIQ2XXS), cudaMemcpyHostToDevice), "cpy w") &&
                 check_cuda(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x") &&
                 felsic::kernels::launch_h3_iq2xxs_gemm_f32(d_w, d_x, d_y, M, N, K) == 0 &&
                 check_cuda(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy y");
  if (d_w) cudaFree(d_w);
  if (d_x) cudaFree(d_x);
  if (d_y) cudaFree(d_y);
  if (!ok_cuda) return false;
  const float worst = max_abs_err(ref, got);
  const bool ok = worst < 1e-4f;
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << "h3_iq2xxs_gemm_f32 (M=" << M << " N=" << N << " K=" << K << ") max_abs_err=" << worst << "\n";
  return ok;
}

bool test_q2k_gemm() {
  constexpr uint32_t M = 5, N = 37, K = 512;
  const uint32_t nb = K / felsic::kernels::kQkK;
  std::mt19937 rng(222);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  std::vector<felsic::kernels::BlockQ2K> w(static_cast<size_t>(N) * nb);
  for (auto& blk : w) {
    blk.d = f32_to_f16_bits(0.05f);
    blk.dmin = f32_to_f16_bits(0.02f);
    for (auto& s : blk.scales) s = static_cast<uint8_t>(byte_dist(rng));
    for (auto& q : blk.qs) q = static_cast<uint8_t>(byte_dist(rng));
  }
  std::vector<float> x(static_cast<size_t>(M) * K);
  for (auto& v : x) v = nd(rng);
  std::vector<float> ref(static_cast<size_t>(M) * N), got(static_cast<size_t>(M) * N);
  felsic::kernels::h3_q2k_gemm_ref_f32(w.data(), x.data(), ref.data(), M, N, K);

  felsic::kernels::BlockQ2K* d_w = nullptr;
  float *d_x = nullptr, *d_y = nullptr;
  bool ok_cuda = check_cuda(cudaMalloc(&d_w, w.size() * sizeof(felsic::kernels::BlockQ2K)), "alloc w") &&
                 check_cuda(cudaMalloc(&d_x, x.size() * sizeof(float)), "alloc x") &&
                 check_cuda(cudaMalloc(&d_y, got.size() * sizeof(float)), "alloc y") &&
                 check_cuda(cudaMemcpy(d_w, w.data(), w.size() * sizeof(felsic::kernels::BlockQ2K), cudaMemcpyHostToDevice), "cpy w") &&
                 check_cuda(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x") &&
                 felsic::kernels::launch_h3_q2k_gemm_f32(d_w, d_x, d_y, M, N, K) == 0 &&
                 check_cuda(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy y");
  if (d_w) cudaFree(d_w);
  if (d_x) cudaFree(d_x);
  if (d_y) cudaFree(d_y);
  if (!ok_cuda) return false;
  const float worst = max_abs_err(ref, got);
  const bool ok = worst < 1e-4f;
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << "h3_q2k_gemm_f32 (M=" << M << " N=" << N << " K=" << K << ") max_abs_err=" << worst << "\n";
  return ok;
}

bool test_q3k_gemm() {
  constexpr uint32_t M = 5, N = 37, K = 512;
  const uint32_t nb = K / felsic::kernels::kQkK;
  std::mt19937 rng(333);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  std::vector<felsic::kernels::BlockQ3K> w(static_cast<size_t>(N) * nb);
  for (auto& blk : w) {
    blk.d = f32_to_f16_bits(0.04f);
    for (auto& hm : blk.hmask) hm = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : blk.scales) s = static_cast<uint8_t>(byte_dist(rng));
    for (auto& q : blk.qs) q = static_cast<uint8_t>(byte_dist(rng));
  }
  std::vector<float> x(static_cast<size_t>(M) * K);
  for (auto& v : x) v = nd(rng);
  std::vector<float> ref(static_cast<size_t>(M) * N), got(static_cast<size_t>(M) * N);
  felsic::kernels::h3_q3k_gemm_ref_f32(w.data(), x.data(), ref.data(), M, N, K);

  felsic::kernels::BlockQ3K* d_w = nullptr;
  float *d_x = nullptr, *d_y = nullptr;
  bool ok_cuda = check_cuda(cudaMalloc(&d_w, w.size() * sizeof(felsic::kernels::BlockQ3K)), "alloc w") &&
                 check_cuda(cudaMalloc(&d_x, x.size() * sizeof(float)), "alloc x") &&
                 check_cuda(cudaMalloc(&d_y, got.size() * sizeof(float)), "alloc y") &&
                 check_cuda(cudaMemcpy(d_w, w.data(), w.size() * sizeof(felsic::kernels::BlockQ3K), cudaMemcpyHostToDevice), "cpy w") &&
                 check_cuda(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x") &&
                 felsic::kernels::launch_h3_q3k_gemm_f32(d_w, d_x, d_y, M, N, K) == 0 &&
                 check_cuda(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy y");
  if (d_w) cudaFree(d_w);
  if (d_x) cudaFree(d_x);
  if (d_y) cudaFree(d_y);
  if (!ok_cuda) return false;
  const float worst = max_abs_err(ref, got);
  const bool ok = worst < 1e-4f;
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << "h3_q3k_gemm_f32 (M=" << M << " N=" << N << " K=" << K << ") max_abs_err=" << worst << "\n";
  return ok;
}

bool test_q4k_gemm() {
  constexpr uint32_t M = 5, N = 37, K = 512;
  const uint32_t nb = K / felsic::kernels::kQkK;
  std::mt19937 rng(999);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  std::vector<felsic::kernels::BlockQ4K> w(static_cast<size_t>(N) * nb);
  for (auto& blk : w) {
    blk.d = f32_to_f16_bits(0.05f);
    blk.dmin = f32_to_f16_bits(0.02f);
    for (auto& s : blk.scales) s = static_cast<uint8_t>(byte_dist(rng));
    for (auto& q : blk.qs) q = static_cast<uint8_t>(byte_dist(rng));
  }
  std::vector<float> x(static_cast<size_t>(M) * K);
  for (auto& v : x) v = nd(rng);
  std::vector<float> ref(static_cast<size_t>(M) * N), got(static_cast<size_t>(M) * N);
  felsic::kernels::h3_q4k_gemm_ref_f32(w.data(), x.data(), ref.data(), M, N, K);

  felsic::kernels::BlockQ4K* d_w = nullptr;
  float *d_x = nullptr, *d_y = nullptr;
  bool ok_cuda = check_cuda(cudaMalloc(&d_w, w.size() * sizeof(felsic::kernels::BlockQ4K)), "alloc w") &&
                 check_cuda(cudaMalloc(&d_x, x.size() * sizeof(float)), "alloc x") &&
                 check_cuda(cudaMalloc(&d_y, got.size() * sizeof(float)), "alloc y") &&
                 check_cuda(cudaMemcpy(d_w, w.data(), w.size() * sizeof(felsic::kernels::BlockQ4K), cudaMemcpyHostToDevice), "cpy w") &&
                 check_cuda(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x") &&
                 felsic::kernels::launch_h3_q4k_gemm_f32(d_w, d_x, d_y, M, N, K) == 0 &&
                 check_cuda(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy y");
  if (d_w) cudaFree(d_w);
  if (d_x) cudaFree(d_x);
  if (d_y) cudaFree(d_y);
  if (!ok_cuda) return false;
  const float worst = max_abs_err(ref, got);
  const bool ok = worst < 1e-3f;
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << "h3_q4k_gemm_f32 (M=" << M << " N=" << N << " K=" << K << ") max_abs_err=" << worst << "\n";
  return ok;
}

bool test_f32_gemm_and_bias() {
  constexpr uint32_t M = 19, N = 37, K = 131;
  std::mt19937 rng(2027);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::vector<float> w(static_cast<size_t>(N) * K);
  std::vector<float> b(N);
  std::vector<float> x(static_cast<size_t>(M) * K);
  for (auto& v : w) v = nd(rng);
  for (auto& v : b) v = nd(rng);
  for (auto& v : x) v = nd(rng);

  std::vector<float> ref_nobias(static_cast<size_t>(M) * N, 0.0f);
  std::vector<float> ref_bias(static_cast<size_t>(M) * N, 0.0f);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        acc += static_cast<double>(w[static_cast<size_t>(n) * K + k]) *
               static_cast<double>(x[static_cast<size_t>(m) * K + k]);
      }
      ref_nobias[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
      ref_bias[static_cast<size_t>(m) * N + n] = static_cast<float>(acc) + b[n];
    }
  }

  float *d_w = nullptr, *d_b = nullptr, *d_x = nullptr, *d_y = nullptr;
  std::vector<float> got_nobias(ref_nobias.size()), got_bias(ref_bias.size()), got_addbias(ref_bias.size());
  bool ok_cuda = check_cuda(cudaMalloc(&d_w, w.size() * sizeof(float)), "alloc f32 w") &&
                 check_cuda(cudaMalloc(&d_b, b.size() * sizeof(float)), "alloc f32 b") &&
                 check_cuda(cudaMalloc(&d_x, x.size() * sizeof(float)), "alloc f32 x") &&
                 check_cuda(cudaMalloc(&d_y, ref_nobias.size() * sizeof(float)), "alloc f32 y") &&
                 check_cuda(cudaMemcpy(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy f32 w") &&
                 check_cuda(cudaMemcpy(d_b, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy f32 b") &&
                 check_cuda(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy f32 x") &&
                 felsic::kernels::launch_h3_f32_gemm_f32(d_w, nullptr, d_x, d_y, M, N, K) == 0 &&
                 check_cuda(cudaMemcpy(got_nobias.data(), d_y, got_nobias.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy y nobias") &&
                 felsic::kernels::launch_h3_add_bias_f32(d_y, d_b, M, N) == 0 &&
                 check_cuda(cudaMemcpy(got_addbias.data(), d_y, got_addbias.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy y addbias") &&
                 felsic::kernels::launch_h3_f32_gemm_f32(d_w, d_b, d_x, d_y, M, N, K) == 0 &&
                 check_cuda(cudaMemcpy(got_bias.data(), d_y, got_bias.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy y bias");
  if (d_w) cudaFree(d_w);
  if (d_b) cudaFree(d_b);
  if (d_x) cudaFree(d_x);
  if (d_y) cudaFree(d_y);
  if (!ok_cuda) return false;

  const float err_nb = max_abs_err(ref_nobias, got_nobias);
  const float err_b = max_abs_err(ref_bias, got_bias);
  const float err_ab = max_abs_err(ref_bias, got_addbias);
  const bool ok = (err_nb < 1e-4f) && (err_b < 1e-4f) && (err_ab < 1e-4f);
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << "h3_f32_gemm_f32 + add_bias (M=" << M << " N=" << N << " K=" << K
            << ") err_nb=" << err_nb << " err_b=" << err_b << " err_ab=" << err_ab << "\n";
  return ok;
}

bool test_tc_and_gemv_paths() {
  std::mt19937 rng(2028);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_int_distribution<int> u16_dist(0, 65535);

  // 1) Dense F16/BF16/F32 paths:
  //    - M=5, K=20 & M=19, K=11 (exercises F32 warp fallback h3_f32_gemm_kernel!)
  //    - M=19 (<=64 m64_k64) AND M=73 (>64 BM=128x64)
  //    - K=72 (multiple of 8, non-multiple of 64/16 -> exercises cp_async16z K-tail predicates!)
  //    - K=128 (full tile cp.async) & K=131 (odd scalar tail)
  //    - both null bias and non-null bias
  struct DenseCase { uint32_t m, n, k; bool with_bias; bool expect_tc_bf16; bool non_default_stream; };
  const DenseCase dense_cases[] = {
      {5u,   29u, 20u,   true,  false, false},  // F32 warp fallback (M<16) + F16/BF16 small-M fallback
      {19u,  37u, 11u,   false, false, false},  // F32 warp fallback (K<16) + F16/BF16 small-K fallback
      {19u,  37u, 72u,   true,  true,  false},  // M<=64, WFastCpAsync=true + K-tail predicate (sk=1)
      {19u,  37u, 75u,   true,  true,  false},  // M<=64, non-cp.async F32 TF32 sk=1 + BF16 sk=1
      {19u,  37u, 128u,  true,  true,  false},  // M<=64, F32 sk=2, F16/BF16 sk=1
      {19u,  37u, 131u,  false, true,  false},  // M<=64, BF16 non-cp.async sk=1 + F32 non-cp.async sk=2
      {19u,  37u, 264u,  true,  true,  false},  // M<=64, Split-K=2 with bias + K-tail (264 % 64 != 0)
      {19u,  37u, 1024u, true,  true,  true},   // M<=64, Split-K=4 with bias on non-default stream
      {19u,  37u, 1031u, false, true,  false},  // M<=64, Split-K=4 odd K-tail, null bias
      {73u,  67u, 32u,   true,  true,  false},  // 64<M<=256, 3-stage BF16 n_iters=1
      {73u,  67u, 64u,   true,  true,  false},  // 64<M<=256, 3-stage BF16 n_iters=2
      {73u,  67u, 72u,   true,  true,  false},  // 64<M<=256, 3-stage BM=64 BN=64 + K-tail (n_iters=3)
      {73u,  67u, 160u,  true,  true,  false},  // 64<M<=256, 3-stage BF16 ring wrap-around (n_iters=5)
      {73u,  67u, 131u,  false, true,  false},  // 64<M<=256, WFastCpAsync=false, null bias
      {260u, 67u, 72u,   true,  true,  false},  // M>256, BM=128 BN=64 cp.async + K-tail
      {260u, 67u, 131u,  false, true,  false},  // M>256, BM=128 BN=64 non-cp.async
  };
  cudaStream_t nb_stream = nullptr;
  if (!check_cuda(cudaStreamCreateWithFlags(&nb_stream, cudaStreamNonBlocking), "nb stream")) return false;
  float worst_f16 = 0.0f, worst_bf16 = 0.0f, worst_f32 = 0.0f;
  for (const auto& cs : dense_cases) {
    std::vector<uint16_t> w16(static_cast<size_t>(cs.n) * cs.k), b16(cs.n);
    std::vector<uint16_t> wbf(static_cast<size_t>(cs.n) * cs.k), bbf(cs.n);
    std::vector<float> wf32(static_cast<size_t>(cs.n) * cs.k), bf32(cs.n);
    std::vector<float> x(static_cast<size_t>(cs.m) * cs.k);
    for (size_t i = 0; i < w16.size(); ++i) {
      const float v = nd(rng);
      w16[i] = f32_to_f16_bits(v);
      wbf[i] = f32_to_bf16_bits(v);
      wf32[i] = v;
    }
    for (uint32_t r = 0; r < cs.n; ++r) {
      const float v = nd(rng);
      b16[r] = f32_to_f16_bits(v);
      bbf[r] = f32_to_bf16_bits(v);
      bf32[r] = v;
    }
    for (auto& v : x) v = nd(rng);

    std::vector<float> ref16(static_cast<size_t>(cs.m) * cs.n), got16(ref16.size());
    std::vector<float> refbf(ref16.size()), gotbf(ref16.size());
    std::vector<float> reff32(ref16.size()), gotf32(ref16.size());
    felsic::kernels::h3_f16_gemm_ref_f32(w16.data(), cs.with_bias ? b16.data() : nullptr, x.data(), ref16.data(), cs.m, cs.n, cs.k);
    felsic::kernels::h3_bf16_gemm_ref_f32(wbf.data(), cs.with_bias ? bbf.data() : nullptr, x.data(), refbf.data(), cs.m, cs.n, cs.k);
    for (uint32_t m = 0; m < cs.m; ++m) {
      for (uint32_t n = 0; n < cs.n; ++n) {
        double acc = 0.0;
        for (uint32_t k = 0; k < cs.k; ++k) {
          acc += static_cast<double>(wf32[static_cast<size_t>(n) * cs.k + k]) *
                 static_cast<double>(x[static_cast<size_t>(m) * cs.k + k]);
        }
        if (cs.with_bias) acc += static_cast<double>(bf32[n]);
        reff32[static_cast<size_t>(m) * cs.n + n] = static_cast<float>(acc);
      }
    }

    uint16_t *d_w16 = nullptr, *d_b16 = nullptr, *d_wbf = nullptr, *d_bbf = nullptr;
    float *d_wf32 = nullptr, *d_bf32 = nullptr, *d_x = nullptr, *d_y16 = nullptr, *d_ybf = nullptr, *d_yf32 = nullptr;
    cudaStream_t use_s = cs.non_default_stream ? nb_stream : nullptr;
    bool ok_cuda = check_cuda(cudaMalloc(&d_w16, w16.size() * sizeof(uint16_t)), "tc w16") &&
                   check_cuda(cudaMalloc(&d_b16, b16.size() * sizeof(uint16_t)), "tc b16") &&
                   check_cuda(cudaMalloc(&d_wbf, wbf.size() * sizeof(uint16_t)), "tc wbf") &&
                   check_cuda(cudaMalloc(&d_bbf, bbf.size() * sizeof(uint16_t)), "tc bbf") &&
                   check_cuda(cudaMalloc(&d_wf32, wf32.size() * sizeof(float)), "tc wf32") &&
                   check_cuda(cudaMalloc(&d_bf32, bf32.size() * sizeof(float)), "tc bf32") &&
                   check_cuda(cudaMalloc(&d_x, x.size() * sizeof(float)), "tc x") &&
                   check_cuda(cudaMalloc(&d_y16, got16.size() * sizeof(float)), "tc y16") &&
                   check_cuda(cudaMalloc(&d_ybf, gotbf.size() * sizeof(float)), "tc ybf") &&
                   check_cuda(cudaMalloc(&d_yf32, gotf32.size() * sizeof(float)), "tc yf32") &&
                   // Pre-poison output buffers so Split-K cudaMemsetAsync is actively verified!
                   check_cuda(cudaMemsetAsync(d_y16, 0x5A, got16.size() * sizeof(float), use_s), "poison y16") &&
                   check_cuda(cudaMemsetAsync(d_ybf, 0x5A, gotbf.size() * sizeof(float), use_s), "poison ybf") &&
                   check_cuda(cudaMemsetAsync(d_yf32, 0x5A, gotf32.size() * sizeof(float), use_s), "poison yf32") &&
                   check_cuda(cudaMemcpyAsync(d_w16, w16.data(), w16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, use_s), "cp w16") &&
                   check_cuda(cudaMemcpyAsync(d_b16, b16.data(), b16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, use_s), "cp b16") &&
                   check_cuda(cudaMemcpyAsync(d_wbf, wbf.data(), wbf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, use_s), "cp wbf") &&
                   check_cuda(cudaMemcpyAsync(d_bbf, bbf.data(), bbf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, use_s), "cp bbf") &&
                   check_cuda(cudaMemcpyAsync(d_wf32, wf32.data(), wf32.size() * sizeof(float), cudaMemcpyHostToDevice, use_s), "cp wf32") &&
                   check_cuda(cudaMemcpyAsync(d_bf32, bf32.data(), bf32.size() * sizeof(float), cudaMemcpyHostToDevice, use_s), "cp bf32") &&
                   check_cuda(cudaMemcpyAsync(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, use_s), "cp x") &&
                   felsic::kernels::launch_h3_f16_gemm_f32(d_w16, cs.with_bias ? d_b16 : nullptr, d_x, d_y16, cs.m, cs.n, cs.k, use_s) == 0 &&
                   felsic::kernels::launch_h3_bf16_gemm_f32(d_wbf, cs.with_bias ? d_bbf : nullptr, d_x, d_ybf, cs.m, cs.n, cs.k, use_s) == 0 &&
                   felsic::kernels::launch_h3_f32_gemm_f32(d_wf32, cs.with_bias ? d_bf32 : nullptr, d_x, d_yf32, cs.m, cs.n, cs.k, use_s) == 0 &&
                   check_cuda(cudaMemcpyAsync(got16.data(), d_y16, got16.size() * sizeof(float), cudaMemcpyDeviceToHost, use_s), "d2h y16") &&
                   check_cuda(cudaMemcpyAsync(gotbf.data(), d_ybf, gotbf.size() * sizeof(float), cudaMemcpyDeviceToHost, use_s), "d2h ybf") &&
                   check_cuda(cudaMemcpyAsync(gotf32.data(), d_yf32, gotf32.size() * sizeof(float), cudaMemcpyDeviceToHost, use_s), "d2h yf32") &&
                   check_cuda(cudaStreamSynchronize(use_s), "sync dense");
    if (d_w16) cudaFree(d_w16);
    if (d_b16) cudaFree(d_b16);
    if (d_wbf) cudaFree(d_wbf);
    if (d_bbf) cudaFree(d_bbf);
    if (d_wf32) cudaFree(d_wf32);
    if (d_bf32) cudaFree(d_bf32);
    if (d_x) cudaFree(d_x);
    if (d_y16) cudaFree(d_y16);
    if (d_ybf) cudaFree(d_ybf);
    if (d_yf32) cudaFree(d_yf32);
    if (!ok_cuda) { cudaStreamDestroy(nb_stream); return false; }
    if (cs.expect_tc_bf16) {
      worst_f16 = std::max(worst_f16, rel_l2_err(ref16, got16));
      worst_bf16 = std::max(worst_bf16, rel_l2_err(refbf, gotbf));
    } else {
      if (max_abs_err(ref16, got16) >= 1e-4f || max_abs_err(refbf, gotbf) >= 1e-4f) {
        std::cerr << "[FAIL] small-M/K dense fallback accuracy mismatch\n";
        cudaStreamDestroy(nb_stream);
        return false;
      }
    }
    worst_f32 = std::max(worst_f32, max_abs_err(reff32, gotf32));
  }
  int cur_dev = 0;
  int sm_major = 0;
  (void)cudaGetDevice(&cur_dev);
  (void)cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, cur_dev);
  const char* tc_tag = (sm_major >= 8) ? "TC" : "scalar fallback";
  const bool ok_dense = (worst_f16 < 5e-3f) && (worst_bf16 < 5e-3f) && (worst_f32 < 1e-4f);
  std::cout << (ok_dense ? "[PASS, " : "[FAIL, ") << tc_tag << "] "
            << "h3_tc_dense_gemm (M=5,19,73,260 K=11..1031 SplitK+3stage+nondef-stream) f16_rel=" << worst_f16
            << " bf16_rel=" << worst_bf16 << " f32_tf32_abs=" << worst_f32 << "\n";
  if (!ok_dense) { cudaStreamDestroy(nb_stream); return false; }

  // 2) Quantized TC (M=19,73, Split-K=1/2/4 + non-divisible nb=9) AND M=1 GEMV (aligned/unaligned X,
  //    odd nb=1 K=256, 2B-aligned !4B-aligned W, AND 1B-unaligned W fallback!).
  struct QuantCase { uint32_t m, n, k; uint32_t x_off_floats; uint32_t w_off_bytes; bool non_default_stream; };
  const QuantCase qcases[] = {
      {1u,  37u, 512u,  0u, 0u, false},  // M=1 aligned float4 X + aligned W
      {1u,  37u, 512u,  1u, 0u, false},  // M=1 unaligned X + 4B-aligned W (XAligned16=false, WAligned4=true)
      {1u,  37u, 512u,  1u, 2u, false},  // M=1 unaligned X + 2B-aligned W (XAligned16=false, WAligned4=false)
      {1u,  37u, 256u,  0u, 2u, false},  // M=1 odd nb=1 + 2B-aligned !4B-aligned W
      {1u,  37u, 512u,  1u, 1u, false},  // M=1 unaligned X + odd-byte 1B-aligned W (scalar byte-safe fallback)
      {19u, 37u, 512u,  0u, 2u, false},  // M=19 TC (sk=1) with 2B-aligned !4B-aligned W
      {19u, 37u, 512u,  1u, 0u, false},  // M=19 TC (sk=1) with unaligned X (x_fast4=false)
      {19u, 37u, 1024u, 0u, 0u, false},  // M=19 TC Split-K=2 (nb=4)
      {19u, 37u, 2048u, 0u, 2u, true},   // M=19 TC Split-K=4 (nb=8) on non-default stream + 2B-aligned W
      {19u, 37u, 2304u, 0u, 0u, false},  // M=19 TC Split-K=4 non-divisible nb=9 (z=3 early-return b_start>=b_end)
      {73u, 37u, 512u,  0u, 0u, false},  // M=73 TC multi-tile with aligned X & W
  };
  float w_m1_abs = 0.0f;
  float w_iq2_tc = 0.0f, w_q2k_tc = 0.0f, w_q3k_tc = 0.0f, w_q4k_tc = 0.0f;
  for (const auto& qc : qcases) {
    const uint32_t nb = qc.k / felsic::kernels::kQkK;
    std::vector<felsic::kernels::BlockIQ2XXS> w_iq2(static_cast<size_t>(qc.n) * nb);
    std::vector<felsic::kernels::BlockQ2K> w_q2k(static_cast<size_t>(qc.n) * nb);
    std::vector<felsic::kernels::BlockQ3K> w_q3k(static_cast<size_t>(qc.n) * nb);
    std::vector<felsic::kernels::BlockQ4K> w_q4k(static_cast<size_t>(qc.n) * nb);
    for (auto& blk : w_iq2) { blk.d = f32_to_f16_bits(0.01f); for (auto& q : blk.qs) q = static_cast<uint16_t>(u16_dist(rng)); }
    for (auto& blk : w_q2k) {
      blk.d = f32_to_f16_bits(0.05f); blk.dmin = f32_to_f16_bits(0.02f);
      for (auto& s : blk.scales) s = static_cast<uint8_t>(byte_dist(rng));
      for (auto& q : blk.qs) q = static_cast<uint8_t>(byte_dist(rng));
    }
    for (auto& blk : w_q3k) {
      blk.d = f32_to_f16_bits(0.04f);
      for (auto& hm : blk.hmask) hm = static_cast<uint8_t>(byte_dist(rng));
      for (auto& s : blk.scales) s = static_cast<uint8_t>(byte_dist(rng));
      for (auto& q : blk.qs) q = static_cast<uint8_t>(byte_dist(rng));
    }
    for (auto& blk : w_q4k) {
      blk.d = f32_to_f16_bits(0.05f); blk.dmin = f32_to_f16_bits(0.02f);
      for (auto& s : blk.scales) s = static_cast<uint8_t>(byte_dist(rng));
      for (auto& q : blk.qs) q = static_cast<uint8_t>(byte_dist(rng));
    }

    std::vector<float> x(static_cast<size_t>(qc.m) * qc.k + qc.x_off_floats);
    for (auto& v : x) v = nd(rng);
    const float* xp = x.data() + qc.x_off_floats;

    std::vector<float> r_iq2(static_cast<size_t>(qc.m) * qc.n), g_iq2(r_iq2.size());
    std::vector<float> r_q2k(r_iq2.size()), g_q2k(r_iq2.size());
    std::vector<float> r_q3k(r_iq2.size()), g_q3k(r_iq2.size());
    std::vector<float> r_q4k(r_iq2.size()), g_q4k(r_iq2.size());
    felsic::kernels::h3_iq2xxs_gemm_ref_f32(w_iq2.data(), xp, r_iq2.data(), qc.m, qc.n, qc.k);
    felsic::kernels::h3_q2k_gemm_ref_f32(w_q2k.data(), xp, r_q2k.data(), qc.m, qc.n, qc.k);
    felsic::kernels::h3_q3k_gemm_ref_f32(w_q3k.data(), xp, r_q3k.data(), qc.m, qc.n, qc.k);
    felsic::kernels::h3_q4k_gemm_ref_f32(w_q4k.data(), xp, r_q4k.data(), qc.m, qc.n, qc.k);

    uint8_t *d_biq2 = nullptr, *d_bq2k = nullptr, *d_bq3k = nullptr, *d_bq4k = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    const size_t sz_iq2 = w_iq2.size() * sizeof(felsic::kernels::BlockIQ2XXS);
    const size_t sz_q2k = w_q2k.size() * sizeof(felsic::kernels::BlockQ2K);
    const size_t sz_q3k = w_q3k.size() * sizeof(felsic::kernels::BlockQ3K);
    const size_t sz_q4k = w_q4k.size() * sizeof(felsic::kernels::BlockQ4K);
    bool ok_q = check_cuda(cudaMalloc(&d_biq2, sz_iq2 + qc.w_off_bytes), "q iq2") &&
                check_cuda(cudaMalloc(&d_bq2k, sz_q2k + qc.w_off_bytes), "q q2k") &&
                check_cuda(cudaMalloc(&d_bq3k, sz_q3k + qc.w_off_bytes), "q q3k") &&
                check_cuda(cudaMalloc(&d_bq4k, sz_q4k + qc.w_off_bytes), "q q4k") &&
                check_cuda(cudaMalloc(&d_x, x.size() * sizeof(float)), "q x") &&
                check_cuda(cudaMalloc(&d_y, g_iq2.size() * sizeof(float)), "q y");
    if (ok_q) {
      cudaStream_t use_qs = qc.non_default_stream ? nb_stream : nullptr;
      const auto* d_wiq2 = reinterpret_cast<const felsic::kernels::BlockIQ2XXS*>(d_biq2 + qc.w_off_bytes);
      const auto* d_wq2k = reinterpret_cast<const felsic::kernels::BlockQ2K*>(d_bq2k + qc.w_off_bytes);
      const auto* d_wq3k = reinterpret_cast<const felsic::kernels::BlockQ3K*>(d_bq3k + qc.w_off_bytes);
      const auto* d_wq4k = reinterpret_cast<const felsic::kernels::BlockQ4K*>(d_bq4k + qc.w_off_bytes);
      const float* d_xp = d_x + qc.x_off_floats;
      ok_q = check_cuda(cudaMemcpyAsync(d_biq2 + qc.w_off_bytes, w_iq2.data(), sz_iq2, cudaMemcpyHostToDevice, use_qs), "cp iq2") &&
             check_cuda(cudaMemcpyAsync(d_bq2k + qc.w_off_bytes, w_q2k.data(), sz_q2k, cudaMemcpyHostToDevice, use_qs), "cp q2k") &&
             check_cuda(cudaMemcpyAsync(d_bq3k + qc.w_off_bytes, w_q3k.data(), sz_q3k, cudaMemcpyHostToDevice, use_qs), "cp q3k") &&
             check_cuda(cudaMemcpyAsync(d_bq4k + qc.w_off_bytes, w_q4k.data(), sz_q4k, cudaMemcpyHostToDevice, use_qs), "cp q4k") &&
             check_cuda(cudaMemcpyAsync(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, use_qs), "cp qx") &&
             check_cuda(cudaMemsetAsync(d_y, 0x5A, g_iq2.size() * sizeof(float), use_qs), "poison iq2") &&
             felsic::kernels::launch_h3_iq2xxs_gemm_f32(d_wiq2, d_xp, d_y, qc.m, qc.n, qc.k, use_qs) == 0 &&
             check_cuda(cudaMemcpyAsync(g_iq2.data(), d_y, g_iq2.size() * sizeof(float), cudaMemcpyDeviceToHost, use_qs), "d2h iq2") &&
             check_cuda(cudaMemsetAsync(d_y, 0x5A, g_q2k.size() * sizeof(float), use_qs), "poison q2k") &&
             felsic::kernels::launch_h3_q2k_gemm_f32(d_wq2k, d_xp, d_y, qc.m, qc.n, qc.k, use_qs) == 0 &&
             check_cuda(cudaMemcpyAsync(g_q2k.data(), d_y, g_q2k.size() * sizeof(float), cudaMemcpyDeviceToHost, use_qs), "d2h q2k") &&
             check_cuda(cudaMemsetAsync(d_y, 0x5A, g_q3k.size() * sizeof(float), use_qs), "poison q3k") &&
             felsic::kernels::launch_h3_q3k_gemm_f32(d_wq3k, d_xp, d_y, qc.m, qc.n, qc.k, use_qs) == 0 &&
             check_cuda(cudaMemcpyAsync(g_q3k.data(), d_y, g_q3k.size() * sizeof(float), cudaMemcpyDeviceToHost, use_qs), "d2h q3k") &&
             check_cuda(cudaMemsetAsync(d_y, 0x5A, g_q4k.size() * sizeof(float), use_qs), "poison q4k") &&
             felsic::kernels::launch_h3_q4k_gemm_f32(d_wq4k, d_xp, d_y, qc.m, qc.n, qc.k, use_qs) == 0 &&
             check_cuda(cudaMemcpyAsync(g_q4k.data(), d_y, g_q4k.size() * sizeof(float), cudaMemcpyDeviceToHost, use_qs), "d2h q4k") &&
             check_cuda(cudaStreamSynchronize(use_qs), "sync q");
    }
    if (d_biq2) cudaFree(d_biq2);
    if (d_bq2k) cudaFree(d_bq2k);
    if (d_bq3k) cudaFree(d_bq3k);
    if (d_bq4k) cudaFree(d_bq4k);
    if (d_x) cudaFree(d_x);
    if (d_y) cudaFree(d_y);
    if (!ok_q) { cudaStreamDestroy(nb_stream); return false; }
    if (qc.m == 1u) {
      w_m1_abs = std::max({w_m1_abs, max_abs_err(r_iq2, g_iq2), max_abs_err(r_q2k, g_q2k),
                           max_abs_err(r_q3k, g_q3k), max_abs_err(r_q4k, g_q4k)});
    } else {
      w_iq2_tc = std::max(w_iq2_tc, rel_l2_err(r_iq2, g_iq2));
      w_q2k_tc = std::max(w_q2k_tc, rel_l2_err(r_q2k, g_q2k));
      w_q3k_tc = std::max(w_q3k_tc, rel_l2_err(r_q3k, g_q3k));
      w_q4k_tc = std::max(w_q4k_tc, rel_l2_err(r_q4k, g_q4k));
    }
  }
  cudaStreamDestroy(nb_stream);
  const bool ok_quant = (w_m1_abs < 1e-3f) &&
                        (w_iq2_tc < 5e-3f) && (w_q2k_tc < 5e-3f) && (w_q3k_tc < 5e-3f) && (w_q4k_tc < 5e-3f);
  std::cout << (ok_quant ? "[PASS, " : "[FAIL, ") << tc_tag << "] "
            << "h3_quant_m1_and_tc (M=1,19,73 K=256..2304 SplitK+align=0,1,2B+nondef-stream) m1_abs=" << w_m1_abs
            << " iq2_rel=" << w_iq2_tc << " q2k_rel=" << w_q2k_tc << " q3k_rel=" << w_q3k_tc << " q4k_rel=" << w_q4k_tc << "\n";
  if (!ok_quant) return false;

  // 3) Vec4 register-cached LayerNorm + RMSNorm:
  //    - D=5376 offset=1000 spike@0 with bias AND null bias AND unaligned scale/bias (+2B)
  //    - D=6160 (>6144 fallback path!) aligned
  float e_ln5k = 0.0f, e_rms5k = 0.0f;
  struct NormCase { uint32_t r, d; bool with_bias; uint32_t sc_off_u16; };
  const NormCase norm_cases[] = {
      {4u, 5376u, true,  0u},  // vec4 cached + aligned8 scale/bias
      {4u, 5376u, false, 1u},  // vec4 cached + null bias + unaligned8 scale!
      {2u, 6160u, true,  0u},  // >6144 scalar fallback with aligned buffers!
  };
  for (const auto& nc : norm_cases) {
    std::vector<float> nx(static_cast<size_t>(nc.r) * nc.d);
    std::vector<uint16_t> nsc(nc.d + nc.sc_off_u16), nbi(nc.d + nc.sc_off_u16);
    for (auto& v : nx) v = nd(rng) + 1000.0f;
    nx[0] = 0.0f;
    for (auto& s : nsc) s = f32_to_f16_bits(0.75f + nd(rng) * 0.25f);
    for (auto& b : nbi) b = f32_to_f16_bits(nd(rng) * 0.25f);
    std::vector<float> r_ln(nx.size()), g_ln(nx.size()), r_rms(nx.size()), g_rms(nx.size());
    felsic::kernels::h3_layernorm_f16_ref_f32(
        nx.data(), nsc.data() + nc.sc_off_u16, nc.with_bias ? (nbi.data() + nc.sc_off_u16) : nullptr,
        r_ln.data(), nc.r, nc.d);
    felsic::kernels::h3_rmsnorm_f16_ref_f32(nx.data(), nsc.data() + nc.sc_off_u16, r_rms.data(), nc.r, nc.d);
    float *d_nx = nullptr, *d_yln = nullptr, *d_yrms = nullptr;
    uint16_t *d_nsc = nullptr, *d_nbi = nullptr;
    bool ok_n = check_cuda(cudaMalloc(&d_nx, nx.size() * sizeof(float)), "n x") &&
                check_cuda(cudaMalloc(&d_nsc, nsc.size() * sizeof(uint16_t)), "n sc") &&
                check_cuda(cudaMalloc(&d_nbi, nbi.size() * sizeof(uint16_t)), "n bi") &&
                check_cuda(cudaMalloc(&d_yln, g_ln.size() * sizeof(float)), "n yln") &&
                check_cuda(cudaMalloc(&d_yrms, g_rms.size() * sizeof(float)), "n yrms") &&
                check_cuda(cudaMemcpy(d_nx, nx.data(), nx.size() * sizeof(float), cudaMemcpyHostToDevice), "cp nx") &&
                check_cuda(cudaMemcpy(d_nsc, nsc.data(), nsc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp nsc") &&
                check_cuda(cudaMemcpy(d_nbi, nbi.data(), nbi.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp nbi");
    if (ok_n) {
      const uint16_t* d_scp = d_nsc + nc.sc_off_u16;
      const uint16_t* d_bip = nc.with_bias ? (d_nbi + nc.sc_off_u16) : nullptr;
      ok_n = felsic::kernels::launch_h3_layernorm_f16_f32(d_nx, d_scp, d_bip, d_yln, nc.r, nc.d) == 0 &&
             felsic::kernels::launch_h3_rmsnorm_f16_f32(d_nx, d_scp, d_yrms, nc.r, nc.d) == 0 &&
             check_cuda(cudaMemcpy(g_ln.data(), d_yln, g_ln.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ln") &&
             check_cuda(cudaMemcpy(g_rms.data(), d_yrms, g_rms.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h rms");
    }
    if (d_nx) cudaFree(d_nx);
    if (d_nsc) cudaFree(d_nsc);
    if (d_nbi) cudaFree(d_nbi);
    if (d_yln) cudaFree(d_yln);
    if (d_yrms) cudaFree(d_yrms);
    if (!ok_n) return false;
    e_ln5k = std::max(e_ln5k, max_abs_err(r_ln, g_ln));
    e_rms5k = std::max(e_rms5k, max_abs_err(r_rms, g_rms));
  }
  const bool ok_norm5k = (e_ln5k < 1e-4f) && (e_rms5k < 1e-4f);
  std::cout << (ok_norm5k ? "[PASS] " : "[FAIL] ")
            << "h3_vec4_cached_norms (D=5376,6160 offset=1000 spike@0 nullbias+unaligned8) ln_err=" << e_ln5k
            << " rms_err=" << e_rms5k << "\n";
  if (!ok_norm5k) return false;

  // 4) Fused H3 DiT rmsnorm_modulate (vec4 cached D=5376 + odd fallback D=131, both with mod and mod=nullptr)
  //    + add_bias vec4 (D=5376) + add_bias 1D fallback (M=65537 > 65535)!
  float e_rmod = 0.0f, e_ab4 = 0.0f;
  struct ModCase { uint32_t r, d; bool with_mod; };
  const ModCase mod_cases[] = {
      {4u, 5376u, true},   // vec4 cached + mod
      {4u, 5376u, false},  // vec4 cached + null mod
      {4u, 131u,  true},   // odd fallback + mod
      {4u, 131u,  false},  // odd fallback + null mod
  };
  for (const auto& mc : mod_cases) {
    std::vector<float> mx(static_cast<size_t>(mc.r) * mc.d);
    std::vector<float> mw(mc.d), mod(static_cast<size_t>(3u) * 6u * mc.d);
    std::vector<float> ref_mod(mx.size()), got_mod(mx.size()), got_ab(mx.size());
    for (auto& v : mx) v = nd(rng) + 10.0f;
    for (auto& v : mw) v = 0.75f + nd(rng) * 0.25f;
    for (auto& v : mod) v = nd(rng) * 0.25f;
    for (uint32_t t = 0; t < mc.r; ++t) {
      double ss = 0.0;
      for (uint32_t c = 0; c < mc.d; ++c) {
        const double v = static_cast<double>(mx[static_cast<size_t>(t) * mc.d + c]);
        ss += v * v;
      }
      const float inv = 1.0f / std::sqrt(static_cast<float>(ss / mc.d) + 1e-5f);
      const uint32_t midx = (t < 2u) ? 0u : ((t < 3u) ? 2u : 1u);
      const size_t mb = static_cast<size_t>(midx) * 6u * mc.d;
      for (uint32_t c = 0; c < mc.d; ++c) {
        const size_t idx = static_cast<size_t>(t) * mc.d + c;
        const float base = mx[idx] * inv * mw[c];
        ref_mod[idx] = mc.with_mod ? (base * (1.0f + mod[mb + mc.d + c]) + mod[mb + c]) : base;
      }
    }
    float *d_mx = nullptr, *d_mw = nullptr, *d_mod = nullptr, *d_my = nullptr;
    bool ok_m = check_cuda(cudaMalloc(&d_mx, mx.size() * sizeof(float)), "m x") &&
                check_cuda(cudaMalloc(&d_mw, mw.size() * sizeof(float)), "m w") &&
                check_cuda(cudaMalloc(&d_mod, mod.size() * sizeof(float)), "m mod") &&
                check_cuda(cudaMalloc(&d_my, got_mod.size() * sizeof(float)), "m y") &&
                check_cuda(cudaMemcpy(d_mx, mx.data(), mx.size() * sizeof(float), cudaMemcpyHostToDevice), "cp mx") &&
                check_cuda(cudaMemcpy(d_mw, mw.data(), mw.size() * sizeof(float), cudaMemcpyHostToDevice), "cp mw") &&
                check_cuda(cudaMemcpy(d_mod, mod.data(), mod.size() * sizeof(float), cudaMemcpyHostToDevice), "cp mmod") &&
                felsic::kernels::launch_h3_rmsnorm_modulate_f32(
                    d_mx, d_mw, mc.with_mod ? d_mod : nullptr, d_my, mc.r, mc.d, 2u, 3u, true, 0u, 1u, 1e-5f) == 0 &&
                check_cuda(cudaMemcpy(got_mod.data(), d_my, got_mod.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h my") &&
                felsic::kernels::launch_h3_add_bias_f32(d_my, d_mw, mc.r, mc.d) == 0 &&
                check_cuda(cudaMemcpy(got_ab.data(), d_my, got_ab.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ab4");
    if (d_mx) cudaFree(d_mx);
    if (d_mw) cudaFree(d_mw);
    if (d_mod) cudaFree(d_mod);
    if (d_my) cudaFree(d_my);
    if (!ok_m) return false;
    e_rmod = std::max(e_rmod, max_abs_err(ref_mod, got_mod));
    for (uint32_t t = 0; t < mc.r; ++t) {
      for (uint32_t c = 0; c < mc.d; ++c) ref_mod[static_cast<size_t>(t) * mc.d + c] += mw[c];
    }
    e_ab4 = std::max(e_ab4, max_abs_err(ref_mod, got_ab));
  }
  // Also test h3_add_bias_1d_kernel (m_tokens = 65537 > 65535).
  {
    constexpr uint32_t M1D = 65537u, N1D = 5u;
    std::vector<float> y1d(static_cast<size_t>(M1D) * N1D, 1.25f), b1d(N1D), g1d(y1d.size());
    for (uint32_t c = 0; c < N1D; ++c) b1d[c] = 0.5f + static_cast<float>(c) * 0.25f;
    float *d_y1d = nullptr, *d_b1d = nullptr;
    bool ok_1d = check_cuda(cudaMalloc(&d_y1d, y1d.size() * sizeof(float)), "1d y") &&
                 check_cuda(cudaMalloc(&d_b1d, b1d.size() * sizeof(float)), "1d b") &&
                 check_cuda(cudaMemcpy(d_y1d, y1d.data(), y1d.size() * sizeof(float), cudaMemcpyHostToDevice), "cp y1d") &&
                 check_cuda(cudaMemcpy(d_b1d, b1d.data(), b1d.size() * sizeof(float), cudaMemcpyHostToDevice), "cp b1d") &&
                 felsic::kernels::launch_h3_add_bias_f32(d_y1d, d_b1d, M1D, N1D) == 0 &&
                 check_cuda(cudaMemcpy(g1d.data(), d_y1d, g1d.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h y1d");
    if (d_y1d) cudaFree(d_y1d);
    if (d_b1d) cudaFree(d_b1d);
    if (!ok_1d) return false;
    for (uint32_t t = 0; t < M1D; ++t) {
      for (uint32_t c = 0; c < N1D; ++c) y1d[static_cast<size_t>(t) * N1D + c] += b1d[c];
    }
    e_ab4 = std::max(e_ab4, max_abs_err(y1d, g1d));
  }
  const bool ok_rmod = (e_rmod < 1e-4f) && (e_ab4 < 1e-4f);
  std::cout << (ok_rmod ? "[PASS] " : "[FAIL] ")
            << "h3_rmsnorm_modulate (D=5376,131 mod+null) + add_bias (vec4+2D+1D) rmod_err=" << e_rmod
            << " ab_err=" << e_ab4 << "\n";
  if (!ok_rmod) return false;

  // 5) Large-angle RoPE accuracy check (tok coord up to 4007 -> verifies Cody-Waite fast_sincosf!).
  constexpr uint32_t RT = 5u, RH = 4u, RHD = 128u;
  std::vector<float> qkv(static_cast<size_t>(RT) * RH * RHD * 3u);
  std::vector<float> qn(RHD), kn(RHD), coords(static_cast<size_t>(RT) * 3u), invf(16u);
  for (auto& v : qkv) v = nd(rng);
  for (auto& v : qn) v = 0.8f + nd(rng) * 0.2f;
  for (auto& v : kn) v = 0.8f + nd(rng) * 0.2f;
  for (uint32_t t = 0; t < RT; ++t) {
    coords[t * 3u + 0u] = static_cast<float>(t * 1000u + 7u);
    coords[t * 3u + 1u] = static_cast<float>(t * 500u + 13u);
    coords[t * 3u + 2u] = static_cast<float>(t * 250u + 29u);
  }
  for (uint32_t k = 0; k < 16u; ++k) invf[k] = std::pow(10000.0f, -2.0f * k / 32.0f);
  std::vector<float> ref_q(static_cast<size_t>(RT) * RH * RHD), ref_k(ref_q.size()), ref_v(ref_q.size());
  for (uint32_t t = 0; t < RT; ++t) {
    const uint32_t qdim = RH * RHD;
    for (uint32_t h = 0; h < RH; ++h) {
      const size_t qb = static_cast<size_t>(t) * qdim * 3u + static_cast<size_t>(h) * RHD;
      const size_t db = (static_cast<size_t>(t) * RH + h) * RHD;
      double qss = 0.0, kss = 0.0;
      for (uint32_t d = 0; d < RHD; ++d) {
        qss += static_cast<double>(qkv[qb + d]) * qkv[qb + d];
        kss += static_cast<double>(qkv[qb + qdim + d]) * qkv[qb + qdim + d];
        ref_v[db + d] = qkv[qb + 2u * qdim + d];
      }
      const float qinv = 1.0f / std::sqrt(static_cast<float>(qss / RHD) + 1e-5f);
      const float kinv = 1.0f / std::sqrt(static_cast<float>(kss / RHD) + 1e-5f);
      for (uint32_t d = 0; d < RHD; ++d) {
        ref_q[db + d] = qkv[qb + d] * qinv * qn[d];
        ref_k[db + d] = qkv[qb + qdim + d] * kinv * kn[d];
      }
      for (uint32_t p = 0; p < 48u; ++p) {
        const float ang = coords[t * 3u + (p / 16u)] * invf[p % 16u];
        const float c = std::cos(ang), s = std::sin(ang);
        const float q0 = ref_q[db + p], q1 = ref_q[db + p + 48u];
        ref_q[db + p] = q0 * c - q1 * s;
        ref_q[db + p + 48u] = q0 * s + q1 * c;
        const float k0 = ref_k[db + p], k1 = ref_k[db + p + 48u];
        ref_k[db + p] = k0 * c - k1 * s;
        ref_k[db + p + 48u] = k0 * s + k1 * c;
      }
    }
  }
  std::vector<float> got_q(ref_q.size()), got_k(ref_k.size()), got_v(ref_v.size());
  float *d_qkv = nullptr, *d_qn = nullptr, *d_kn = nullptr, *d_c = nullptr, *d_f = nullptr;
  float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
  bool ok_r = check_cuda(cudaMalloc(&d_qkv, qkv.size() * sizeof(float)), "r qkv") &&
              check_cuda(cudaMalloc(&d_qn, qn.size() * sizeof(float)), "r qn") &&
              check_cuda(cudaMalloc(&d_kn, kn.size() * sizeof(float)), "r kn") &&
              check_cuda(cudaMalloc(&d_c, coords.size() * sizeof(float)), "r c") &&
              check_cuda(cudaMalloc(&d_f, invf.size() * sizeof(float)), "r f") &&
              check_cuda(cudaMalloc(&d_q, got_q.size() * sizeof(float)), "r q") &&
              check_cuda(cudaMalloc(&d_k, got_k.size() * sizeof(float)), "r k") &&
              check_cuda(cudaMalloc(&d_v, got_v.size() * sizeof(float)), "r v") &&
              check_cuda(cudaMemcpy(d_qkv, qkv.data(), qkv.size() * sizeof(float), cudaMemcpyHostToDevice), "cp qkv") &&
              check_cuda(cudaMemcpy(d_qn, qn.data(), qn.size() * sizeof(float), cudaMemcpyHostToDevice), "cp qn") &&
              check_cuda(cudaMemcpy(d_kn, kn.data(), kn.size() * sizeof(float), cudaMemcpyHostToDevice), "cp kn") &&
              check_cuda(cudaMemcpy(d_c, coords.data(), coords.size() * sizeof(float), cudaMemcpyHostToDevice), "cp c") &&
              check_cuda(cudaMemcpy(d_f, invf.data(), invf.size() * sizeof(float), cudaMemcpyHostToDevice), "cp f") &&
              felsic::kernels::launch_h3_qkv_split_rope_3d_f32(d_qkv, d_qn, d_kn, d_c, d_f, d_q, d_k, d_v, RT, RH, RHD, 1e-5f) == 0 &&
              check_cuda(cudaMemcpy(got_q.data(), d_q, got_q.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h q") &&
              check_cuda(cudaMemcpy(got_k.data(), d_k, got_k.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h k") &&
              check_cuda(cudaMemcpy(got_v.data(), d_v, got_v.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h v");
  if (d_qkv) cudaFree(d_qkv);
  if (d_qn) cudaFree(d_qn);
  if (d_kn) cudaFree(d_kn);
  if (d_c) cudaFree(d_c);
  if (d_f) cudaFree(d_f);
  if (d_q) cudaFree(d_q);
  if (d_k) cudaFree(d_k);
  if (d_v) cudaFree(d_v);
  if (!ok_r) return false;
  const float e_rq = std::max({max_abs_err(ref_q, got_q), max_abs_err(ref_k, got_k), max_abs_err(ref_v, got_v)});
  const bool ok_rq = e_rq < 1e-5f;
  std::cout << (ok_rq ? "[PASS] " : "[FAIL] ")
            << "h3_qkv_split_rope_3d (large coords<=4007) max_abs_err=" << e_rq << "\n";
  if (!ok_rq) return false;

  // 6) H3 ViT-VAE QKV + RoPE (head_dim=64, 3D video coords) large-angle parity check.
  constexpr uint32_t VT = 5u, VH = 4u, VHD = 64u, VRP = 24u, VPPA = 8u;
  constexpr float kTwoPi = 6.28318530717958647692f;
  std::vector<float> vqkv(static_cast<size_t>(VT) * VH * VHD * 3u);
  std::vector<float> vinvf(VPPA);
  for (auto& v : vqkv) v = nd(rng);
  for (uint32_t k = 0; k < VPPA; ++k) vinvf[k] = std::pow(10000.0f, -2.0f * k / 16.0f);
  std::vector<float> vrq(static_cast<size_t>(VT) * VH * VHD), vrk(vrq.size()), vrv(vrq.size());
  for (uint32_t t = 0; t < VT; ++t) {
    for (uint32_t h = 0; h < VH; ++h) {
      const size_t sb = (static_cast<size_t>(t) * VH + h) * 192u;
      const size_t db = (static_cast<size_t>(t) * VH + h) * 64u;
      double qss = 0.0, kss = 0.0;
      for (uint32_t d = 0; d < 64u; ++d) {
        qss += static_cast<double>(vqkv[sb + d]) * vqkv[sb + d];
        kss += static_cast<double>(vqkv[sb + 64u + d]) * vqkv[sb + 64u + d];
        vrv[db + d] = vqkv[sb + 128u + d];
      }
      const float qinv = 1.0f / std::sqrt(static_cast<float>(qss / 64.0) + 1e-5f);
      const float kinv = 1.0f / std::sqrt(static_cast<float>(kss / 64.0) + 1e-5f);
      for (uint32_t d = 0; d < 64u; ++d) {
        vrq[db + d] = vqkv[sb + d] * qinv;
        vrk[db + d] = vqkv[sb + 64u + d] * kinv;
      }
      for (uint32_t p = 0; p < VRP; ++p) {
        const float ang = kTwoPi * coords[t * 3u + (p / VPPA)] * vinvf[p % VPPA];
        const float c = std::cos(ang), s = std::sin(ang);
        const float a0 = vrq[db + p], a1 = vrq[db + p + VRP];
        vrq[db + p] = a0 * c - a1 * s;
        vrq[db + p + VRP] = a0 * s + a1 * c;
        const float b0 = vrk[db + p], b1 = vrk[db + p + VRP];
        vrk[db + p] = b0 * c - b1 * s;
        vrk[db + p + VRP] = b0 * s + b1 * c;
      }
    }
  }
  std::vector<float> vgq(vrq.size()), vgk(vrk.size()), vgv(vrv.size());
  float *d_vqkv = nullptr, *d_vc = nullptr, *d_vf = nullptr, *d_vq = nullptr, *d_vk = nullptr, *d_vv = nullptr;
  bool ok_vr = check_cuda(cudaMalloc(&d_vqkv, vqkv.size() * sizeof(float)), "vr qkv") &&
               check_cuda(cudaMalloc(&d_vc, coords.size() * sizeof(float)), "vr c") &&
               check_cuda(cudaMalloc(&d_vf, vinvf.size() * sizeof(float)), "vr f") &&
               check_cuda(cudaMalloc(&d_vq, vgq.size() * sizeof(float)), "vr q") &&
               check_cuda(cudaMalloc(&d_vk, vgk.size() * sizeof(float)), "vr k") &&
               check_cuda(cudaMalloc(&d_vv, vgv.size() * sizeof(float)), "vr v") &&
               check_cuda(cudaMemcpy(d_vqkv, vqkv.data(), vqkv.size() * sizeof(float), cudaMemcpyHostToDevice), "cp vqkv") &&
               check_cuda(cudaMemcpy(d_vc, coords.data(), coords.size() * sizeof(float), cudaMemcpyHostToDevice), "cp vc") &&
               check_cuda(cudaMemcpy(d_vf, vinvf.data(), vinvf.size() * sizeof(float), cudaMemcpyHostToDevice), "cp vf") &&
               felsic::kernels::launch_h3_vae_qkv_rope_f32(d_vqkv, d_vc, d_vf, d_vq, d_vk, d_vv, VT, VH, 3u, VRP, VPPA, 1e-5f) == 0 &&
               check_cuda(cudaMemcpy(vgq.data(), d_vq, vgq.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h vq") &&
               check_cuda(cudaMemcpy(vgk.data(), d_vk, vgk.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h vk") &&
               check_cuda(cudaMemcpy(vgv.data(), d_vv, vgv.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h vv");
  if (d_vqkv) cudaFree(d_vqkv);
  if (d_vc) cudaFree(d_vc);
  if (d_vf) cudaFree(d_vf);
  if (d_vq) cudaFree(d_vq);
  if (d_vk) cudaFree(d_vk);
  if (d_vv) cudaFree(d_vv);
  if (!ok_vr) return false;
  const float e_vr = std::max({max_abs_err(vrq, vgq), max_abs_err(vrk, vgk), max_abs_err(vrv, vgv)});
  const bool ok_vae_r = e_vr < 1e-5f;
  std::cout << (ok_vae_r ? "[PASS] " : "[FAIL] ")
            << "h3_vae_qkv_rope (large coords<=4007) max_abs_err=" << e_vr << "\n";
  return ok_vae_r;
}

template <typename Fn>
double measure_median_ms(Fn&& fn, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) {
    if (fn() != 0) return -1.0;
  }
  if (cudaDeviceSynchronize() != cudaSuccess) return -1.0;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) {
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    return -1.0;
  }
  std::vector<double> samples;
  samples.reserve(static_cast<size_t>(iters));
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
    samples.push_back(static_cast<double>(ms));
  }
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  if (!ok || samples.empty()) return -1.0;
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

bool run_benchmarks() {
  const std::ios_base::fmtflags saved_flags = std::cout.flags();
  const std::streamsize saved_prec = std::cout.precision();
  std::cout << "\n--- H3 CUDA Kernels Roofline Benchmarks ---\n" << std::fixed << std::setprecision(4);
  constexpr uint32_t M64 = 64u, M256 = 256u, N4K = 4096u, K4K = 4096u;
  constexpr uint32_t NB = K4K / felsic::kernels::kQkK;

  // Allocate reusable buffers.
  float *d_x = nullptr, *d_y = nullptr, *d_w_f32 = nullptr, *d_b_f32 = nullptr;
  uint16_t *d_w16 = nullptr, *d_b16 = nullptr;
  felsic::kernels::BlockIQ2XXS* d_iq2 = nullptr;
  felsic::kernels::BlockQ2K* d_q2k = nullptr;
  felsic::kernels::BlockQ3K* d_q3k = nullptr;
  felsic::kernels::BlockQ4K* d_q4k = nullptr;

  bool ok = check_cuda(cudaMalloc(&d_x, static_cast<size_t>(M256) * K4K * sizeof(float)), "bench x") &&
            check_cuda(cudaMalloc(&d_y, static_cast<size_t>(M256) * N4K * sizeof(float)), "bench y") &&
            check_cuda(cudaMalloc(&d_w_f32, static_cast<size_t>(N4K) * K4K * sizeof(float)), "bench wf32") &&
            check_cuda(cudaMalloc(&d_b_f32, static_cast<size_t>(N4K) * sizeof(float)), "bench bf32") &&
            check_cuda(cudaMalloc(&d_w16, static_cast<size_t>(N4K) * K4K * sizeof(uint16_t)), "bench w16") &&
            check_cuda(cudaMalloc(&d_b16, static_cast<size_t>(N4K) * sizeof(uint16_t)), "bench b16") &&
            check_cuda(cudaMalloc(&d_iq2, static_cast<size_t>(N4K) * NB * sizeof(felsic::kernels::BlockIQ2XXS)), "bench iq2") &&
            check_cuda(cudaMalloc(&d_q2k, static_cast<size_t>(N4K) * NB * sizeof(felsic::kernels::BlockQ2K)), "bench q2k") &&
            check_cuda(cudaMalloc(&d_q3k, static_cast<size_t>(N4K) * NB * sizeof(felsic::kernels::BlockQ3K)), "bench q3k") &&
            check_cuda(cudaMalloc(&d_q4k, static_cast<size_t>(N4K) * NB * sizeof(felsic::kernels::BlockQ4K)), "bench q4k") &&
            check_cuda(cudaMemset(d_x, 0x3C, static_cast<size_t>(M256) * K4K * sizeof(float)), "memset x") &&
            check_cuda(cudaMemset(d_w_f32, 0x3C, static_cast<size_t>(N4K) * K4K * sizeof(float)), "memset wf32") &&
            check_cuda(cudaMemset(d_b_f32, 0, static_cast<size_t>(N4K) * sizeof(float)), "memset bf32") &&
            check_cuda(cudaMemset(d_w16, 0x38, static_cast<size_t>(N4K) * K4K * sizeof(uint16_t)), "memset w16") &&
            check_cuda(cudaMemset(d_b16, 0, static_cast<size_t>(N4K) * sizeof(uint16_t)), "memset b16") &&
            check_cuda(cudaMemset(d_iq2, 0x38, static_cast<size_t>(N4K) * NB * sizeof(felsic::kernels::BlockIQ2XXS)), "memset iq2") &&
            check_cuda(cudaMemset(d_q2k, 0x38, static_cast<size_t>(N4K) * NB * sizeof(felsic::kernels::BlockQ2K)), "memset q2k") &&
            check_cuda(cudaMemset(d_q3k, 0x38, static_cast<size_t>(N4K) * NB * sizeof(felsic::kernels::BlockQ3K)), "memset q3k") &&
            check_cuda(cudaMemset(d_q4k, 0x38, static_cast<size_t>(N4K) * NB * sizeof(felsic::kernels::BlockQ4K)), "memset q4k");

  bool bench_ok = ok;
  if (ok) {
    auto report_gemm = [&](const char* name, double ms, uint32_t m, uint32_t n, uint32_t k, double bytes) {
      if (ms <= 0.0 || !std::isfinite(ms)) {
        std::cerr << "[FAIL] " << name << " benchmark failed (ms=" << ms << ")\n";
        bench_ok = false;
        return;
      }
      const double tflops = (2.0 * m * n * k) / (ms * 1e9);
      const double gbs = bytes / (ms * 1e6);
      std::cout << "[BENCH] " << std::left << std::setw(32) << name << std::right
                << std::setw(8) << ms << " ms  "
                << std::setw(7) << tflops << " TFLOPS  "
                << std::setw(7) << gbs << " GB/s\n";
    };

    report_gemm("F16  GEMM 256x3072x1024",
                measure_median_ms([&] { return felsic::kernels::launch_h3_f16_gemm_f32(d_w16, d_b16, d_x, d_y, 256u, 3072u, 1024u); }, 5, 25),
                256u, 3072u, 1024u, 3072.0 * 1024.0 * 2.0 + 256.0 * (1024.0 + 3072.0) * 4.0);
    report_gemm("F16  GEMM 64x4096x4096",
                measure_median_ms([&] { return felsic::kernels::launch_h3_f16_gemm_f32(d_w16, d_b16, d_x, d_y, M64, N4K, K4K); }, 5, 25),
                M64, N4K, K4K, double(N4K) * K4K * 2.0 + double(M64) * (K4K + N4K) * 4.0);
    report_gemm("BF16 GEMM 64x4096x4096",
                measure_median_ms([&] { return felsic::kernels::launch_h3_bf16_gemm_f32(d_w16, d_b16, d_x, d_y, M64, N4K, K4K); }, 3, 10),
                M64, N4K, K4K, double(N4K) * K4K * 2.0 + double(M64) * (K4K + N4K) * 4.0);
    report_gemm("BF16 GEMM 256x4096x4096",
                measure_median_ms([&] { return felsic::kernels::launch_h3_bf16_gemm_f32(d_w16, d_b16, d_x, d_y, M256, N4K, K4K); }, 2, 5),
                M256, N4K, K4K, double(N4K) * K4K * 2.0 + double(M256) * (K4K + N4K) * 4.0);
    report_gemm("F32  GEMM 64x4096x4096",
                measure_median_ms([&] { return felsic::kernels::launch_h3_f32_gemm_f32(d_w_f32, d_b_f32, d_x, d_y, M64, N4K, K4K); }, 3, 15),
                M64, N4K, K4K, double(N4K) * K4K * 4.0 + double(M64) * (K4K + N4K) * 4.0);
    report_gemm("IQ2XXS GEMM 64x4096x4096",
                measure_median_ms([&] { return felsic::kernels::launch_h3_iq2xxs_gemm_f32(d_iq2, d_x, d_y, M64, N4K, K4K); }, 3, 10),
                M64, N4K, K4K, double(N4K) * NB * sizeof(felsic::kernels::BlockIQ2XXS) + double(M64) * (K4K + N4K) * 4.0);
    report_gemm("IQ2XXS GEMV 1x4096x4096",
                measure_median_ms([&] { return felsic::kernels::launch_h3_iq2xxs_gemm_f32(d_iq2, d_x, d_y, 1u, N4K, K4K); }, 5, 25),
                1u, N4K, K4K, double(N4K) * NB * sizeof(felsic::kernels::BlockIQ2XXS) + (K4K + N4K) * 4.0);
    report_gemm("Q2_K GEMM 64x4096x4096",
                measure_median_ms([&] { return felsic::kernels::launch_h3_q2k_gemm_f32(d_q2k, d_x, d_y, M64, N4K, K4K); }, 5, 25),
                M64, N4K, K4K, double(N4K) * NB * sizeof(felsic::kernels::BlockQ2K) + double(M64) * (K4K + N4K) * 4.0);
    report_gemm("Q2_K GEMV 1x4096x4096",
                measure_median_ms([&] { return felsic::kernels::launch_h3_q2k_gemm_f32(d_q2k, d_x, d_y, 1u, N4K, K4K); }, 5, 25),
                1u, N4K, K4K, double(N4K) * NB * sizeof(felsic::kernels::BlockQ2K) + (K4K + N4K) * 4.0);
    report_gemm("Q3_K GEMM 64x4096x4096",
                measure_median_ms([&] { return felsic::kernels::launch_h3_q3k_gemm_f32(d_q3k, d_x, d_y, M64, N4K, K4K); }, 5, 25),
                M64, N4K, K4K, double(N4K) * NB * sizeof(felsic::kernels::BlockQ3K) + double(M64) * (K4K + N4K) * 4.0);
    report_gemm("Q4_K GEMM 64x4096x4096",
                measure_median_ms([&] { return felsic::kernels::launch_h3_q4k_gemm_f32(d_q4k, d_x, d_y, M64, N4K, K4K); }, 5, 25),
                M64, N4K, K4K, double(N4K) * NB * sizeof(felsic::kernels::BlockQ4K) + double(M64) * (K4K + N4K) * 4.0);
  }
  if (d_x) cudaFree(d_x);
  if (d_y) cudaFree(d_y);
  if (d_w_f32) cudaFree(d_w_f32);
  if (d_b_f32) cudaFree(d_b_f32);
  if (d_w16) cudaFree(d_w16);
  if (d_b16) cudaFree(d_b16);
  if (d_iq2) cudaFree(d_iq2);
  if (d_q2k) cudaFree(d_q2k);
  if (d_q3k) cudaFree(d_q3k);
  if (d_q4k) cudaFree(d_q4k);

  // Elementwise, norms, and RoPE benchmarks on H3 DiT / ViT-VAE shapes.
  constexpr uint32_t R = 1024u, D = 5376u;
  float *d_a = nullptr, *d_b = nullptr, *d_mod = nullptr, *d_nw = nullptr;
  float *d_qkv = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
  float *d_coords = nullptr, *d_freq = nullptr, *d_qn = nullptr, *d_kn = nullptr;
  uint16_t *d_s16 = nullptr, *d_bi16 = nullptr;
  bool ok2 = check_cuda(cudaMalloc(&d_a, static_cast<size_t>(R) * D * 2u * sizeof(float)), "bw a") &&
             check_cuda(cudaMalloc(&d_b, static_cast<size_t>(R) * D * sizeof(float)), "bw b") &&
             check_cuda(cudaMalloc(&d_mod, static_cast<size_t>(3u) * 6u * D * sizeof(float)), "bw mod") &&
             check_cuda(cudaMalloc(&d_nw, static_cast<size_t>(D) * sizeof(float)), "bw nw") &&
             check_cuda(cudaMalloc(&d_s16, static_cast<size_t>(D) * sizeof(uint16_t)), "bw s16") &&
             check_cuda(cudaMalloc(&d_bi16, static_cast<size_t>(D) * sizeof(uint16_t)), "bw bi16") &&
             check_cuda(cudaMalloc(&d_qkv, static_cast<size_t>(R) * 32u * 128u * 3u * sizeof(float)), "bw qkv") &&
             check_cuda(cudaMalloc(&d_q, static_cast<size_t>(R) * 32u * 128u * sizeof(float)), "bw q") &&
             check_cuda(cudaMalloc(&d_k, static_cast<size_t>(R) * 32u * 128u * sizeof(float)), "bw k") &&
             check_cuda(cudaMalloc(&d_v, static_cast<size_t>(R) * 32u * 128u * sizeof(float)), "bw v") &&
             check_cuda(cudaMalloc(&d_coords, static_cast<size_t>(R) * 3u * sizeof(float)), "bw coords") &&
             check_cuda(cudaMalloc(&d_freq, static_cast<size_t>(64u) * sizeof(float)), "bw freq") &&
             check_cuda(cudaMalloc(&d_qn, static_cast<size_t>(128u) * sizeof(float)), "bw qn") &&
             check_cuda(cudaMalloc(&d_kn, static_cast<size_t>(128u) * sizeof(float)), "bw kn") &&
             check_cuda(cudaMemset(d_a, 0x3C, static_cast<size_t>(R) * D * 2u * sizeof(float)), "ms a") &&
             check_cuda(cudaMemset(d_b, 0x3C, static_cast<size_t>(R) * D * sizeof(float)), "ms b") &&
             check_cuda(cudaMemset(d_mod, 0x3C, static_cast<size_t>(3u) * 6u * D * sizeof(float)), "ms mod") &&
             check_cuda(cudaMemset(d_nw, 0x3C, static_cast<size_t>(D) * sizeof(float)), "ms nw") &&
             check_cuda(cudaMemset(d_s16, 0x3C, static_cast<size_t>(D) * sizeof(uint16_t)), "ms s16") &&
             check_cuda(cudaMemset(d_bi16, 0x3C, static_cast<size_t>(D) * sizeof(uint16_t)), "ms bi16") &&
             check_cuda(cudaMemset(d_qkv, 0x3C, static_cast<size_t>(R) * 32u * 128u * 3u * sizeof(float)), "ms qkv") &&
             check_cuda(cudaMemset(d_q, 0x3C, static_cast<size_t>(R) * 32u * 128u * sizeof(float)), "ms q") &&
             check_cuda(cudaMemset(d_coords, 0x3C, static_cast<size_t>(R) * 3u * sizeof(float)), "ms coords") &&
             check_cuda(cudaMemset(d_freq, 0x3C, static_cast<size_t>(64u) * sizeof(float)), "ms freq") &&
             check_cuda(cudaMemset(d_qn, 0x3C, static_cast<size_t>(128u) * sizeof(float)), "ms qn") &&
             check_cuda(cudaMemset(d_kn, 0x3C, static_cast<size_t>(128u) * sizeof(float)), "ms kn");
  bench_ok = bench_ok && ok2;
  if (ok2) {
    auto report_bw = [&](const char* name, double ms, double bytes) {
      if (ms <= 0.0 || !std::isfinite(ms)) {
        std::cerr << "[FAIL] " << name << " benchmark failed (ms=" << ms << ")\n";
        bench_ok = false;
        return;
      }
      const double gbs = bytes / (ms * 1e6);
      std::cout << "[BENCH] " << std::left << std::setw(32) << name << std::right
                << std::setw(8) << ms << " ms  "
                << std::setw(15) << " "
                << std::setw(7) << gbs << " GB/s\n";
    };
    const double rd_f32 = double(R) * D * 4.0;
    report_bw("RMSNorm F16 1024x5376",
              measure_median_ms([&] { return felsic::kernels::launch_h3_rmsnorm_f16_f32(d_a, d_s16, d_b, R, D); }, 10, 50),
              2.0 * rd_f32 + double(D) * 2.0);
    report_bw("LayerNorm F16 1024x5376",
              measure_median_ms([&] { return felsic::kernels::launch_h3_layernorm_f16_f32(d_a, d_s16, d_bi16, d_b, R, D); }, 10, 50),
              2.0 * rd_f32 + double(D) * 4.0);
    report_bw("RMSNorm+Mod 1024x5376",
              measure_median_ms([&] { return felsic::kernels::launch_h3_rmsnorm_modulate_f32(d_a, d_nw, d_mod, d_b, R, D, 512u, 768u, true, 0u, 1u); }, 10, 50),
              2.0 * rd_f32 + double(D) * 12.0);
    report_bw("ResScaleAdd F16 1024x5376",
              measure_median_ms([&] { return felsic::kernels::launch_h3_residual_scale_add_f16_f32(d_a, d_b, d_s16, d_a, R, D); }, 10, 50),
              3.0 * rd_f32 + double(D) * 2.0);
    report_bw("GateAdd 1024x5376",
              measure_median_ms([&] { return felsic::kernels::launch_h3_gate_add_f32(d_a, d_b, d_mod, R, D, 512u, 768u, true, 2u); }, 10, 50),
              3.0 * rd_f32 + double(D) * 4.0);
    report_bw("SwiGLU Split 1024x5376",
              measure_median_ms([&] { return felsic::kernels::launch_h3_swiglu_split_f32(d_a, d_b, R, D); }, 10, 50),
              3.0 * rd_f32);
    report_bw("AddBias 1024x5376",
              measure_median_ms([&] { return felsic::kernels::launch_h3_add_bias_f32(d_b, d_nw, R, D); }, 10, 50),
              2.0 * rd_f32 + double(D) * 4.0);
    report_bw("RoPE 3D Apply 1024x32x128",
              measure_median_ms([&] { return felsic::kernels::launch_h3_rope_3d_apply_f32(d_q, d_coords, d_freq, d_freq, d_freq, d_k, R, 32u, 32u, 48u, 48u); }, 10, 50),
              2.0 * double(R) * 32.0 * 128.0 * 4.0);
    report_bw("QKV Split+RoPE3D 1024x32x128",
              measure_median_ms([&] { return felsic::kernels::launch_h3_qkv_split_rope_3d_f32(d_qkv, d_qn, d_kn, d_coords, d_freq, d_q, d_k, d_v, R, 32u, 128u); }, 10, 50),
              6.0 * double(R) * 32.0 * 128.0 * 4.0);
    report_bw("VAE QKV+RoPE 1024x32x64",
              measure_median_ms([&] { return felsic::kernels::launch_h3_vae_qkv_rope_f32(d_qkv, d_coords, d_freq, d_q, d_k, d_v, R, 32u, 3u, 24u, 8u); }, 10, 50),
              6.0 * double(R) * 32.0 * 64.0 * 4.0);
  }
  if (d_a) cudaFree(d_a);
  if (d_b) cudaFree(d_b);
  if (d_mod) cudaFree(d_mod);
  if (d_nw) cudaFree(d_nw);
  if (d_s16) cudaFree(d_s16);
  if (d_bi16) cudaFree(d_bi16);
  if (d_qkv) cudaFree(d_qkv);
  if (d_q) cudaFree(d_q);
  if (d_k) cudaFree(d_k);
  if (d_v) cudaFree(d_v);
  if (d_coords) cudaFree(d_coords);
  if (d_freq) cudaFree(d_freq);
  if (d_qn) cudaFree(d_qn);
  if (d_kn) cudaFree(d_kn);
  std::cout.flags(saved_flags);
  std::cout.precision(saved_prec);
  return bench_ok;
}

} // namespace

int main(int argc, char** argv) {
  bool bench_only = false;
  bool run_bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--bench") run_bench = true;
    if (std::string(argv[i]) == "--bench-only") {
      run_bench = true;
      bench_only = true;
    }
  }
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
    std::cerr << "No CUDA devices available.\n";
    return 1;
  }
  for (int d = 0; d < dev_count; ++d) {
    cudaDeviceProp prop{};
    if (!check_cuda(cudaGetDeviceProperties(&prop, d), "get device props") ||
        !check_cuda(cudaSetDevice(d), "set device")) {
      return 1;
    }
    std::cout << "=== GPU " << d << ": " << prop.name << " (sm_" << prop.major << prop.minor << ") ===\n";
    if (!bench_only) {
      if (!test_adaln_interp() || !test_rmsnorm_f16() || !test_layernorm_and_res_scale_f16() || !test_rope_3d() ||
          !test_f16_bf16_gemm() || !test_iq2xxs_gemm() || !test_q2k_gemm() || !test_q3k_gemm() || !test_q4k_gemm() ||
          !test_f32_gemm_and_bias() || !test_tc_and_gemv_paths()) {
        std::cerr << "FAIL on GPU " << d << "\n";
        return 1;
      }
    }
    if (run_bench && !run_benchmarks()) {
      std::cerr << "BENCHMARK FAIL on GPU " << d << "\n";
      return 1;
    }
  }
  if (!bench_only) std::cout << "ALL H3 CUDA KERNEL PARITY TESTS PASSED.\n";
  return 0;
}
