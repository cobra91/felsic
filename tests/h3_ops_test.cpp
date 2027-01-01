// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic_kernels/h3_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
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
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    const float e = std::fabs(a[i] - b[i]);
    if (e > m) m = e;
  }
  return m;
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

} // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
    std::cerr << "No CUDA devices available.\n";
    return 1;
  }
  for (int d = 0; d < dev_count; ++d) {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, d);
    cudaSetDevice(d);
    std::cout << "=== GPU " << d << ": " << prop.name << " (sm_" << prop.major << prop.minor << ") ===\n";
    if (!test_adaln_interp() || !test_rmsnorm_f16() || !test_layernorm_and_res_scale_f16() || !test_rope_3d() ||
        !test_f16_bf16_gemm() || !test_iq2xxs_gemm() || !test_q2k_gemm() || !test_q3k_gemm() || !test_q4k_gemm() ||
        !test_f32_gemm_and_bias()) {
      std::cerr << "FAIL on GPU " << d << "\n";
      return 1;
    }
  }
  std::cout << "ALL H3 CUDA KERNEL PARITY TESTS PASSED.\n";
  return 0;
}
