// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic_kernels/omni_minicpm_ops.hpp"
#include "felsic_kernels/omni_qwen4_moe.hpp"
#include "felsic_kernels/quant_pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace felsic::kernels;

namespace {

uint16_t f32_to_f16_host(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

uint16_t f32_to_bf16_host(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  return static_cast<uint16_t>(x >> 16);
}

#define CHECK_CUDA(expr)                                                                         \
  do {                                                                                           \
    cudaError_t _err = (expr);                                                                   \
    if (_err != cudaSuccess) {                                                                   \
      std::cerr << "[FAIL] CUDA error " << cudaGetErrorString(_err) << " at line " << __LINE__  \
                << "\n";                                                                         \
      return false;                                                                              \
    }                                                                                            \
  } while (0)

void fill_random_quant_bytes(uint32_t ggml_type, std::vector<uint8_t>& buf, uint32_t rows, uint32_t cols, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_int_distribution<int> s8_dist(-32, 31);
  std::uniform_real_distribution<float> fdist(-0.08f, 0.08f);
  const uint64_t rb = minicpm_quant_row_bytes(ggml_type, cols);
  buf.assign(static_cast<size_t>(rows) * rb, 0u);

  for (uint32_t r = 0u; r < rows; ++r) {
    uint8_t* row = buf.data() + static_cast<size_t>(r) * rb;
    if (ggml_type == 0u) {
      float* p = reinterpret_cast<float*>(row);
      for (uint32_t c = 0u; c < cols; ++c) p[c] = fdist(rng);
    } else if (ggml_type == 1u) {
      uint16_t* p = reinterpret_cast<uint16_t*>(row);
      for (uint32_t c = 0u; c < cols; ++c) p[c] = f32_to_f16_host(fdist(rng));
    } else if (ggml_type == 30u) {
      uint16_t* p = reinterpret_cast<uint16_t*>(row);
      for (uint32_t c = 0u; c < cols; ++c) p[c] = f32_to_bf16_host(fdist(rng));
    } else if (ggml_type == 8u) {
      BlockQ8_0* blks = reinterpret_cast<BlockQ8_0*>(row);
      for (uint32_t b = 0u; b < cols / 32u; ++b) {
        blks[b].d = f32_to_f16_host(0.01f + 0.005f * (b & 3u));
        for (int i = 0; i < 32; ++i) blks[b].qs[i] = static_cast<int8_t>(s8_dist(rng));
      }
    } else if (ggml_type == 12u) {
      BlockQ4K* blks = reinterpret_cast<BlockQ4K*>(row);
      for (uint32_t sb = 0u; sb < cols / 256u; ++sb) {
        // Zero-centered realistic Q4_K weights: d * sc * 7.5 ~= dmin * m (std ~ 0.03)
        blks[sb].d = f32_to_f16_host(0.00025f + 0.0001f * (sb & 3u));
        blks[sb].dmin = f32_to_f16_host(0.0018f + 0.0006f * (sb & 3u));
        for (int i = 0; i < 12; ++i) blks[sb].scales[i] = static_cast<uint8_t>(byte_dist(rng) & 0x3Fu);
        for (int i = 0; i < 128; ++i) blks[sb].qs[i] = static_cast<uint8_t>(byte_dist(rng));
      }
    } else if (ggml_type == 14u) {
      BlockQ6K* blks = reinterpret_cast<BlockQ6K*>(row);
      for (uint32_t sb = 0u; sb < cols / 256u; ++sb) {
        blks[sb].d = f32_to_f16_host(0.0004f + 0.0001f * (sb & 3u));
        for (int i = 0; i < 128; ++i) blks[sb].ql[i] = static_cast<uint8_t>(byte_dist(rng));
        for (int i = 0; i < 64; ++i) blks[sb].qh[i] = static_cast<uint8_t>(byte_dist(rng));
        for (int i = 0; i < 16; ++i) blks[sb].scales[i] = static_cast<int8_t>(s8_dist(rng));
      }
    } else if (ggml_type == 13u) {
      BlockQ5K* blks = reinterpret_cast<BlockQ5K*>(row);
      for (uint32_t sb = 0u; sb < cols / 256u; ++sb) {
        blks[sb].d = f32_to_f16_host(0.00015f);
        blks[sb].dmin = f32_to_f16_host(0.0022f);
        for (int i = 0; i < 12; ++i) blks[sb].scales[i] = static_cast<uint8_t>(byte_dist(rng) & 0x3Fu);
        for (int i = 0; i < 32; ++i) blks[sb].qh[i] = static_cast<uint8_t>(byte_dist(rng));
        for (int i = 0; i < 128; ++i) blks[sb].qs[i] = static_cast<uint8_t>(byte_dist(rng));
      }
    } else if (ggml_type == 11u) {
      BlockQ3K* blks = reinterpret_cast<BlockQ3K*>(row);
      for (uint32_t sb = 0u; sb < cols / 256u; ++sb) {
        blks[sb].d = f32_to_f16_host(0.001f);
        for (int i = 0; i < 32; ++i) blks[sb].hmask[i] = static_cast<uint8_t>(byte_dist(rng));
        for (int i = 0; i < 64; ++i) blks[sb].qs[i] = static_cast<uint8_t>(byte_dist(rng));
        for (int i = 0; i < 12; ++i) blks[sb].scales[i] = static_cast<uint8_t>(byte_dist(rng));
      }
    } else if (ggml_type == 10u) {
      BlockQ2K* blks = reinterpret_cast<BlockQ2K*>(row);
      for (uint32_t sb = 0u; sb < cols / 256u; ++sb) {
        blks[sb].d = f32_to_f16_host(0.001f);
        blks[sb].dmin = f32_to_f16_host(0.0015f);
        for (int i = 0; i < 16; ++i) blks[sb].scales[i] = static_cast<uint8_t>(byte_dist(rng));
        for (int i = 0; i < 64; ++i) blks[sb].qs[i] = static_cast<uint8_t>(byte_dist(rng));
      }
    } else if (ggml_type == 23u) {
      BlockIQ4XS* blks = reinterpret_cast<BlockIQ4XS*>(row);
      for (uint32_t sb = 0u; sb < cols / 256u; ++sb) {
        blks[sb].d = f32_to_f16_host(0.00015f);
        blks[sb].scales_h = static_cast<uint16_t>(byte_dist(rng) | (byte_dist(rng) << 8));
        for (int i = 0; i < 4; ++i) blks[sb].scales_l[i] = static_cast<uint8_t>(byte_dist(rng));
        for (int i = 0; i < 128; ++i) blks[sb].qs[i] = static_cast<uint8_t>(byte_dist(rng));
      }
    }
  }
}

bool test_embed_lookup() {
  const uint32_t types[] = {0u, 1u, 30u, 8u, 10u, 11u, 12u, 13u, 14u, 23u};
  constexpr uint32_t kVocab = 37;
  constexpr uint32_t kHidden = 2048;
  // Include nominal, edge (0, vocab-1), and out-of-range (-1, vocab) token IDs!
  const std::vector<int32_t> h_ids = {0, 17, 36, -1, 37, 5};
  const uint32_t m = static_cast<uint32_t>(h_ids.size());

  int32_t* d_ids = nullptr;
  float* d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(m) * kHidden * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

  float worst_err = 0.0f;
  for (uint32_t t : types) {
    std::vector<uint8_t> table;
    fill_random_quant_bytes(t, table, kVocab, kHidden, 100u + t);
    std::vector<float> ref(static_cast<size_t>(m) * kHidden, -99.0f);
    if (minicpm_embed_lookup_ref_f32(t, table.data(), h_ids.data(), ref.data(), m, kVocab, kHidden) != 0) {
      std::cerr << "[FAIL] embed ref failed for type " << t << "\n";
      return false;
    }

    uint8_t* d_tab = nullptr;
    CHECK_CUDA(cudaMalloc(&d_tab, table.size()));
    CHECK_CUDA(cudaMemcpy(d_tab, table.data(), table.size(), cudaMemcpyHostToDevice));
    if (launch_minicpm_embed_lookup_f32(t, d_tab, d_ids, d_out, m, kVocab, kHidden) != 0) {
      std::cerr << "[FAIL] embed launch failed for type " << t << "\n";
      cudaFree(d_tab);
      return false;
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> got(ref.size(), 0.0f);
    CHECK_CUDA(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_tab);

    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
      max_err = std::max(max_err, std::fabs(ref[i] - got[i]));
    }
    worst_err = std::max(worst_err, max_err);
    if (max_err > 1e-6f) {
      std::cerr << "[FAIL] embed parity type=" << t << " max_err=" << max_err << "\n";
      return false;
    }
  }
  cudaFree(d_ids);
  cudaFree(d_out);
  // Edge case: odd hidden_dim=259 for F32 / F16 / BF16
  const uint32_t odd_m = static_cast<uint32_t>(h_ids.size());
  for (uint32_t t : {0u, 1u, 30u}) {
    constexpr uint32_t kOddH = 259;
    const uint64_t rb = minicpm_quant_row_bytes(t, kOddH);
    std::vector<uint8_t> h_tab;
    fill_random_quant_bytes(t, h_tab, kVocab, kOddH, 900u + t);
    std::vector<float> ref(odd_m * kOddH, 0.0f), got(odd_m * kOddH, 0.0f);
    if (minicpm_embed_lookup_ref_f32(t, h_tab.data(), h_ids.data(), ref.data(), odd_m, kVocab, kOddH) != 0) {
      std::cerr << "[FAIL] embed ref odd failed for type=" << t << "\n";
      return false;
    }
    void* d_tab = nullptr;
    int32_t* d_ids = nullptr;
    float* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_tab, h_tab.size()));
    CHECK_CUDA(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out, got.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_tab, h_tab.data(), h_tab.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    const int rc = launch_minicpm_embed_lookup_f32(t, d_tab, d_ids, d_out, odd_m, kVocab, kOddH);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_tab); cudaFree(d_ids); cudaFree(d_out);
    if (rc != 0 || rb == 0ULL) {
      std::cerr << "[FAIL] embed launch odd failed for type=" << t << "\n";
      return false;
    }
    for (size_t i = 0; i < ref.size(); ++i) {
      worst_err = std::max(worst_err, std::fabs(ref[i] - got[i]));
    }
  }
  if (worst_err > 1e-5f) {
    std::cerr << "[FAIL] embed odd hidden_dim worst_err=" << worst_err << "\n";
    return false;
  }

  std::cout << "[PASS] MiniCPM embed lookup (10 types incl. Q2_K/Q4_K/Q6_K/Q8_0/IQ4_XS + odd dim + OOB): max_err="
            << worst_err << "\n";
  return true;
}

bool test_gdn_step_and_prefill() {
  constexpr uint32_t kM = 7; // odd multi-token prefill length
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

  std::vector<float> h_qkv(kM * 8192u), h_z(kM * 4096u), h_alpha(kM * 32u), h_beta(kM * 32u);
  std::vector<float> h_conv_w(8192u * 4u), h_ssm_a(32u), h_ssm_dt(32u), h_ssm_norm(128u);
  for (auto& v : h_qkv) v = dist(rng) + 0.35f; // non-zero mean offset!
  for (auto& v : h_z) v = dist(rng) + 0.25f;
  for (auto& v : h_alpha) v = dist(rng);
  for (auto& v : h_beta) v = dist(rng);
  for (auto& v : h_conv_w) v = dist(rng) * 0.5f;
  for (uint32_t i = 0u; i < 32u; ++i) {
    h_ssm_a[i] = -std::exp(dist(rng)); // negative -exp(A_log)
    h_ssm_dt[i] = dist(rng);
  }
  for (auto& v : h_ssm_norm) v = 1.0f + dist(rng) * 0.3f;

  // CPU golden oracle starting from NON-ZERO initial conv_state and GDN recurrent state!
  std::vector<float> init_conv_st(4u * 8192u);
  std::vector<float> init_state(32u * 128u * 128u);
  for (auto& v : init_conv_st) v = dist(rng) * 0.25f + 0.1f;
  for (auto& v : init_state) v = dist(rng) * 0.15f - 0.05f;

  std::vector<float> ref_conv_st = init_conv_st;
  std::vector<float> ref_state = init_state;
  std::vector<float> ref_out(kM * 4096u, 0.0f);
  minicpm_gdn_prefill_ref_f32(h_qkv.data(), h_z.data(), h_alpha.data(), h_beta.data(),
                              h_conv_w.data(), h_ssm_a.data(), h_ssm_dt.data(), h_ssm_norm.data(),
                              ref_conv_st.data(), ref_state.data(), ref_out.data(), kM, 1e-6f);

  // Upload inputs
  float *d_qkv = nullptr, *d_z = nullptr, *d_alpha = nullptr, *d_beta = nullptr;
  float *d_conv_w = nullptr, *d_ssm_a = nullptr, *d_ssm_dt = nullptr, *d_ssm_norm = nullptr;
  float *d_conv_st = nullptr, *d_state = nullptr, *d_scratch = nullptr, *d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_z, h_z.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_alpha, h_alpha.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_conv_w, h_conv_w.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_ssm_a, h_ssm_a.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_ssm_dt, h_ssm_dt.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_ssm_norm, h_ssm_norm.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_conv_st, ref_conv_st.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_state, ref_state.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_scratch, kM * 8192u * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out, kM * 4096u * sizeof(float)));

  CHECK_CUDA(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_alpha, h_alpha.data(), h_alpha.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_conv_w, h_conv_w.data(), h_conv_w.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_ssm_a, h_ssm_a.data(), h_ssm_a.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_ssm_dt, h_ssm_dt.data(), h_ssm_dt.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_ssm_norm, h_ssm_norm.data(), h_ssm_norm.size() * sizeof(float), cudaMemcpyHostToDevice));

  // A) Chunked prefill from non-zero initial state
  CHECK_CUDA(cudaMemcpy(d_conv_st, init_conv_st.data(), init_conv_st.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_state, init_state.data(), init_state.size() * sizeof(float), cudaMemcpyHostToDevice));
  if (launch_minicpm_gdn_prefill_f32(d_qkv, d_z, d_alpha, d_beta, d_conv_w, d_ssm_a, d_ssm_dt,
                                     d_ssm_norm, d_conv_st, d_state, d_scratch, d_out, kM, 1e-6f) != 0) {
    std::cerr << "[FAIL] gdn prefill launch failed\n";
    return false;
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> got_prefill(ref_out.size()), got_state(ref_state.size());
  CHECK_CUDA(cudaMemcpy(got_prefill.data(), d_out, got_prefill.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_state.data(), d_state, got_state.size() * sizeof(float), cudaMemcpyDeviceToHost));

  float err_prefill = 0.0f, err_state = 0.0f;
  for (size_t i = 0; i < ref_out.size(); ++i) err_prefill = std::max(err_prefill, std::fabs(ref_out[i] - got_prefill[i]));
  for (size_t i = 0; i < ref_state.size(); ++i) err_state = std::max(err_state, std::fabs(ref_state[i] - got_state[i]));

  // B) Sequential single-token decode steps from same non-zero initial state (must match prefill identically!)
  CHECK_CUDA(cudaMemcpy(d_conv_st, init_conv_st.data(), init_conv_st.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_state, init_state.data(), init_state.size() * sizeof(float), cudaMemcpyHostToDevice));
  for (uint32_t t = 0u; t < kM; ++t) {
    if (launch_minicpm_gdn_step_f32(d_qkv + t * 8192u, d_z + t * 4096u, d_alpha + t * 32u,
                                    d_beta + t * 32u, d_conv_w, d_ssm_a, d_ssm_dt, d_ssm_norm,
                                    d_conv_st, d_state, d_scratch, d_out + t * 4096u, 1e-6f) != 0) {
      std::cerr << "[FAIL] gdn step launch failed\n";
      return false;
    }
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> got_step(ref_out.size());
  CHECK_CUDA(cudaMemcpy(got_step.data(), d_out, got_step.size() * sizeof(float), cudaMemcpyDeviceToHost));

  float err_step_vs_prefill = 0.0f;
  for (size_t i = 0; i < ref_out.size(); ++i) {
    err_step_vs_prefill = std::max(err_step_vs_prefill, std::fabs(got_step[i] - got_prefill[i]));
  }

  // Microbenchmark decode step
  cudaEvent_t ev0, ev1;
  CHECK_CUDA(cudaEventCreate(&ev0));
  CHECK_CUDA(cudaEventCreate(&ev1));
  CHECK_CUDA(cudaEventRecord(ev0));
  for (int it = 0; it < 200; ++it) {
    launch_minicpm_gdn_step_f32(d_qkv, d_z, d_alpha, d_beta, d_conv_w, d_ssm_a, d_ssm_dt,
                                d_ssm_norm, d_conv_st, d_state, d_scratch, d_out, 1e-6f);
  }
  CHECK_CUDA(cudaEventRecord(ev1));
  CHECK_CUDA(cudaEventSynchronize(ev1));
  float ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);

  cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_alpha); cudaFree(d_beta);
  cudaFree(d_conv_w); cudaFree(d_ssm_a); cudaFree(d_ssm_dt); cudaFree(d_ssm_norm);
  cudaFree(d_conv_st); cudaFree(d_state); cudaFree(d_scratch); cudaFree(d_out);

  if (err_prefill > 5e-5f || err_state > 5e-5f || err_step_vs_prefill > 1e-6f) {
    std::cerr << "[FAIL] GDN parity err_prefill=" << err_prefill
              << " err_state=" << err_state
              << " step_vs_prefill=" << err_step_vs_prefill << "\n";
    return false;
  }
  std::cout << "[PASS] MiniCPM GDN (M=" << kM << ", SiLU-gated, kh=vh%16): out_err=" << err_prefill
            << " state_err=" << err_state
            << " step_vs_prefill=" << err_step_vs_prefill
            << " decode_us=" << std::fixed << std::setprecision(2) << (ms * 1000.0f / 200.0f) << "\n";
  return true;
}

bool test_moe_q8_1_decode_and_csr(uint32_t gate_type, uint32_t down_type, const char* label) {
  constexpr uint32_t kNumExperts = 16;
  constexpr uint32_t kTopK = 8;
  constexpr uint32_t kHidden = 2048;
  constexpr uint32_t kInter = 512;
  constexpr uint32_t kM = 5; // odd batch for CSR prefill

  const uint64_t g_eb = static_cast<uint64_t>(kInter) * minicpm_quant_row_bytes(gate_type, kHidden);
  const uint64_t d_eb = static_cast<uint64_t>(kHidden) * minicpm_quant_row_bytes(down_type, kInter);

  std::vector<uint8_t> h_gate, h_up, h_down;
  fill_random_quant_bytes(gate_type, h_gate, kNumExperts * kInter, kHidden, 300u + gate_type);
  fill_random_quant_bytes(gate_type, h_up, kNumExperts * kInter, kHidden, 400u + gate_type);
  fill_random_quant_bytes(down_type, h_down, kNumExperts * kHidden, kInter, 500u + down_type);

  std::mt19937 rng(777u + gate_type * 17u + down_type);
  std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
  std::vector<float> h_x(kM * kHidden), h_res(kHidden), h_shexp(kHidden);
  for (auto& v : h_x) v = fdist(rng) + 0.2f;
  for (auto& v : h_res) v = fdist(rng);
  for (auto& v : h_shexp) v = fdist(rng);
  float h_sgate = 0.63f;

  std::vector<BlockQ8_1> h_xq(kM * (kHidden / 32u));
  quantize_f32_to_q8_1_ref(h_x.data(), h_xq.data(), kM, kHidden);

  std::vector<int32_t> h_topk_idx(kM * kTopK);
  std::vector<float> h_topk_w(kM * kTopK);
  for (uint32_t t = 0u; t < kM; ++t) {
    float sum_w = 0.0f;
    for (uint32_t k = 0u; k < kTopK; ++k) {
      h_topk_idx[t * kTopK + k] = static_cast<int32_t>((t * 3u + k * 2u) % kNumExperts);
      h_topk_w[t * kTopK + k] = 0.05f + 0.02f * static_cast<float>(k + 1u);
      sum_w += h_topk_w[t * kTopK + k];
    }
    for (uint32_t k = 0u; k < kTopK; ++k) h_topk_w[t * kTopK + k] /= sum_w;
  }

  // Reference token 0 (with fused residual + gated shexp)
  std::vector<const uint8_t*> ref_g_ptrs(kTopK), ref_u_ptrs(kTopK), ref_d_ptrs(kTopK);
  for (uint32_t k = 0u; k < kTopK; ++k) {
    const uint32_t e = static_cast<uint32_t>(h_topk_idx[k]);
    ref_g_ptrs[k] = h_gate.data() + e * g_eb;
    ref_u_ptrs[k] = h_up.data() + e * g_eb;
    ref_d_ptrs[k] = h_down.data() + e * d_eb;
  }
  std::vector<BlockQ8_1> ref_act_q(kTopK * (kInter / 32u));
  std::vector<float> ref_out0(kHidden, 0.0f);
  if (minicpm_moe_gate_up_swiglu_q8_1_ref(gate_type, ref_g_ptrs.data(), gate_type, ref_u_ptrs.data(),
                                          h_xq.data(), ref_act_q.data(), kTopK, kHidden, kInter) != 0) {
    std::cerr << "[FAIL] moe gate_up ref failed\n";
    return false;
  }
  if (minicpm_moe_down_sum_q8_1_ref(down_type, ref_d_ptrs.data(), h_topk_w.data(), ref_act_q.data(),
                                    ref_out0.data(), kTopK, kHidden, kInter,
                                    h_res.data(), h_shexp.data(), &h_sgate) != 0) {
    std::cerr << "[FAIL] moe down ref failed\n";
    return false;
  }

  // Reference all M tokens for CSR prefill (unfused residual)
  std::vector<float> ref_out_m(kM * kHidden, 0.0f);
  for (uint32_t t = 0u; t < kM; ++t) {
    for (uint32_t k = 0u; k < kTopK; ++k) {
      const uint32_t e = static_cast<uint32_t>(h_topk_idx[t * kTopK + k]);
      ref_g_ptrs[k] = h_gate.data() + e * g_eb;
      ref_u_ptrs[k] = h_up.data() + e * g_eb;
      ref_d_ptrs[k] = h_down.data() + e * d_eb;
    }
    minicpm_moe_gate_up_swiglu_q8_1_ref(gate_type, ref_g_ptrs.data(), gate_type, ref_u_ptrs.data(),
                                        h_xq.data() + t * (kHidden / 32u), ref_act_q.data(), kTopK, kHidden, kInter);
    minicpm_moe_down_sum_q8_1_ref(down_type, ref_d_ptrs.data(), h_topk_w.data() + t * kTopK, ref_act_q.data(),
                                  ref_out_m.data() + t * kHidden, kTopK, kHidden, kInter);
  }

  // Device allocations
  uint8_t *d_gate = nullptr, *d_up = nullptr, *d_down = nullptr;
  BlockQ8_1 *d_xq = nullptr, *d_act_q = nullptr, *d_act_csr = nullptr;
  float *d_topk_w = nullptr, *d_out = nullptr, *d_res = nullptr, *d_shexp = nullptr, *d_sgate = nullptr;
  int32_t* d_topk_idx = nullptr;
  const uint8_t **d_g_ptrs = nullptr, **d_u_ptrs = nullptr, **d_d_ptrs = nullptr;
  const uint8_t **d_g_ptrs_e = nullptr, **d_u_ptrs_e = nullptr, **d_d_ptrs_e = nullptr;
  const uint8_t** d_miss_mask = nullptr;
  uint32_t *d_counts = nullptr, *d_offsets = nullptr, *d_cursors = nullptr, *d_tokens = nullptr;
  float* d_csr_w = nullptr;

  CHECK_CUDA(cudaMalloc(&d_gate, h_gate.size()));
  CHECK_CUDA(cudaMalloc(&d_up, h_up.size()));
  CHECK_CUDA(cudaMalloc(&d_down, h_down.size()));
  CHECK_CUDA(cudaMalloc(&d_xq, h_xq.size() * sizeof(BlockQ8_1)));
  CHECK_CUDA(cudaMalloc(&d_act_q, kTopK * (kInter / 32u) * sizeof(BlockQ8_1)));
  CHECK_CUDA(cudaMalloc(&d_act_csr, kM * kTopK * (kInter / 32u) * sizeof(BlockQ8_1)));
  CHECK_CUDA(cudaMalloc(&d_topk_idx, h_topk_idx.size() * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_topk_w, h_topk_w.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out, kM * kHidden * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_res, kHidden * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_shexp, kHidden * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_sgate, sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_g_ptrs, kTopK * sizeof(uint8_t*)));
  CHECK_CUDA(cudaMalloc(&d_u_ptrs, kTopK * sizeof(uint8_t*)));
  CHECK_CUDA(cudaMalloc(&d_d_ptrs, kTopK * sizeof(uint8_t*)));
  CHECK_CUDA(cudaMalloc(&d_g_ptrs_e, kNumExperts * sizeof(uint8_t*)));
  CHECK_CUDA(cudaMalloc(&d_u_ptrs_e, kNumExperts * sizeof(uint8_t*)));
  CHECK_CUDA(cudaMalloc(&d_d_ptrs_e, kNumExperts * sizeof(uint8_t*)));
  CHECK_CUDA(cudaMalloc(&d_miss_mask, kTopK * sizeof(uint8_t*)));
  CHECK_CUDA(cudaMalloc(&d_counts, kNumExperts * sizeof(uint32_t)));
  CHECK_CUDA(cudaMalloc(&d_offsets, (kNumExperts + 1u) * sizeof(uint32_t)));
  CHECK_CUDA(cudaMalloc(&d_cursors, kNumExperts * sizeof(uint32_t)));
  CHECK_CUDA(cudaMalloc(&d_tokens, kM * kTopK * sizeof(uint32_t)));
  CHECK_CUDA(cudaMalloc(&d_csr_w, kM * kTopK * sizeof(float)));

  CHECK_CUDA(cudaMemcpy(d_gate, h_gate.data(), h_gate.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_up, h_up.data(), h_up.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_down, h_down.data(), h_down.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_xq, h_xq.data(), h_xq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_topk_idx, h_topk_idx.data(), h_topk_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_topk_w, h_topk_w.data(), h_topk_w.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_res, h_res.data(), kHidden * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_shexp, h_shexp.data(), kHidden * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sgate, &h_sgate, sizeof(float), cudaMemcpyHostToDevice));

  std::vector<const uint8_t*> hg0(kTopK), hu0(kTopK), hd0(kTopK), hmask(kTopK, nullptr);
  for (uint32_t k = 0u; k < kTopK; ++k) {
    const uint32_t e = static_cast<uint32_t>(h_topk_idx[k]);
    hg0[k] = d_gate + e * g_eb;
    hu0[k] = d_up + e * g_eb;
    hd0[k] = d_down + e * d_eb;
    if (k % 2u == 1u) hmask[k] = hg0[k]; // simulate alternating LES hit/miss
  }
  CHECK_CUDA(cudaMemcpy(d_g_ptrs, hg0.data(), kTopK * sizeof(uint8_t*), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_u_ptrs, hu0.data(), kTopK * sizeof(uint8_t*), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_d_ptrs, hd0.data(), kTopK * sizeof(uint8_t*), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_miss_mask, hmask.data(), kTopK * sizeof(uint8_t*), cudaMemcpyHostToDevice));

  std::vector<const uint8_t*> hge(kNumExperts), hue(kNumExperts), hde(kNumExperts);
  for (uint32_t e = 0u; e < kNumExperts; ++e) {
    hge[e] = d_gate + e * g_eb;
    hue[e] = d_up + e * g_eb;
    hde[e] = d_down + e * d_eb;
  }
  CHECK_CUDA(cudaMemcpy(d_g_ptrs_e, hge.data(), kNumExperts * sizeof(uint8_t*), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_u_ptrs_e, hue.data(), kNumExperts * sizeof(uint8_t*), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_d_ptrs_e, hde.data(), kNumExperts * sizeof(uint8_t*), cudaMemcpyHostToDevice));

  // Test 1: Decode with LES filter_mode=1 (hits) + filter_mode=2 (misses) + fused down+residual+shexp
  CHECK_CUDA(cudaMemset(d_act_q, 0, kTopK * (kInter / 32u) * sizeof(BlockQ8_1)));
  if (launch_minicpm_moe_gate_up_swiglu_q8_1(gate_type, d_g_ptrs, gate_type, d_u_ptrs, d_xq, d_act_q,
                                             kTopK, kHidden, kInter, nullptr, d_miss_mask, nullptr, 1) != 0 ||
      launch_minicpm_moe_gate_up_swiglu_q8_1(gate_type, d_g_ptrs, gate_type, d_u_ptrs, d_xq, d_act_q,
                                             kTopK, kHidden, kInter, nullptr, d_miss_mask, nullptr, 2) != 0 ||
      launch_minicpm_moe_down_sum_q8_1(down_type, d_d_ptrs, d_topk_w, d_act_q, d_out,
                                       kTopK, kHidden, kInter, d_res, d_shexp, d_sgate) != 0) {
    std::cerr << "[FAIL] moe decode launch failed for " << label << "\n";
    return false;
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> got_dec(kHidden);
  CHECK_CUDA(cudaMemcpy(got_dec.data(), d_out, kHidden * sizeof(float), cudaMemcpyDeviceToHost));

  float err_dec = 0.0f;
  for (uint32_t i = 0u; i < kHidden; ++i) err_dec = std::max(err_dec, std::fabs(ref_out0[i] - got_dec[i]));

  // Test 2: CSR Prefill across kM tokens
  if (launch_qwen4_moe_block_list_build(d_topk_idx, d_topk_w, kNumExperts, kM, kTopK,
                                        d_counts, d_offsets, d_cursors, d_tokens, d_csr_w) != 0 ||
      launch_minicpm_moe_gate_up_swiglu_csr_q8_1(gate_type, d_g_ptrs_e, gate_type, d_u_ptrs_e,
                                                 d_offsets, d_tokens, kNumExperts, d_xq, d_act_csr,
                                                 kHidden, kInter) != 0 ||
      launch_minicpm_moe_down_sum_csr_q8_1(down_type, d_d_ptrs_e, d_offsets, d_tokens, d_csr_w,
                                           kNumExperts, kM, d_act_csr, d_out, kHidden, kInter) != 0) {
    std::cerr << "[FAIL] moe csr launch failed for " << label << "\n";
    return false;
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> got_csr(kM * kHidden);
  CHECK_CUDA(cudaMemcpy(got_csr.data(), d_out, got_csr.size() * sizeof(float), cudaMemcpyDeviceToHost));

  float err_csr = 0.0f;
  for (size_t i = 0; i < got_csr.size(); ++i) err_csr = std::max(err_csr, std::fabs(ref_out_m[i] - got_csr[i]));

  // Microbenchmark decode (gate_up + down_sum)
  cudaEvent_t ev0, ev1;
  CHECK_CUDA(cudaEventCreate(&ev0));
  CHECK_CUDA(cudaEventCreate(&ev1));
  CHECK_CUDA(cudaEventRecord(ev0));
  for (int it = 0; it < 200; ++it) {
    launch_minicpm_moe_gate_up_swiglu_q8_1(gate_type, d_g_ptrs, gate_type, d_u_ptrs, d_xq, d_act_q,
                                           kTopK, kHidden, kInter);
    launch_minicpm_moe_down_sum_q8_1(down_type, d_d_ptrs, d_topk_w, d_act_q, d_out,
                                     kTopK, kHidden, kInter, d_res, d_shexp, d_sgate);
  }
  CHECK_CUDA(cudaEventRecord(ev1));
  CHECK_CUDA(cudaEventSynchronize(ev1));
  float ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
  const double us = static_cast<double>(ms) * 1000.0 / 200.0;
  const double bytes = static_cast<double>(kTopK) * (2.0 * g_eb + d_eb);
  const double gbps = (bytes / 1e9) / (us * 1e-6);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);

  cudaFree(d_gate); cudaFree(d_up); cudaFree(d_down);
  cudaFree(d_xq); cudaFree(d_act_q); cudaFree(d_act_csr);
  cudaFree(d_topk_idx); cudaFree(d_topk_w); cudaFree(d_out);
  cudaFree(d_res); cudaFree(d_shexp); cudaFree(d_sgate);
  cudaFree(d_g_ptrs); cudaFree(d_u_ptrs); cudaFree(d_d_ptrs);
  cudaFree(d_g_ptrs_e); cudaFree(d_u_ptrs_e); cudaFree(d_d_ptrs_e);
  cudaFree(d_miss_mask);
  cudaFree(d_counts); cudaFree(d_offsets); cudaFree(d_cursors); cudaFree(d_tokens); cudaFree(d_csr_w);

  if (err_dec > 1e-3f || err_csr > 1e-3f) {
    std::cerr << "[FAIL] MiniCPM MoE " << label << " err_dec=" << err_dec << " err_csr=" << err_csr << "\n";
    return false;
  }
  std::cout << "[PASS] MiniCPM MoE " << label << " (decode+LES_split+fused_res + CSR M=" << kM
            << "): dec_err=" << err_dec << " csr_err=" << err_csr
            << " us=" << std::fixed << std::setprecision(2) << us
            << " eff_bw=" << std::setprecision(1) << gbps << " GB/s\n";
  return true;
}

bool test_moe_edge_cases_and_helpers() {
  // 1. CSR multi-chunk (>8 tokens hitting expert 0), tail-warp hidden%8!=0 (261),
  //    AND unaligned +2B Q4_K row_ptr fallback!
  constexpr uint32_t kNumExperts = 4;
  constexpr uint32_t kTopK = 2;
  constexpr uint32_t kHiddenIn = 512;   // %256==0 for gate/up
  constexpr uint32_t kHiddenOut = 261;  // %8 == 5 != 0 tail-warp for down_sum & down_sum_csr!
  constexpr uint32_t kInter = 256;
  constexpr uint32_t kM = 12;           // >8 tokens hitting expert 0 -> exercises CSR c_start += 8 loop!

  const uint64_t g_eb = static_cast<uint64_t>(kInter) * minicpm_quant_row_bytes(12u, kHiddenIn);
  const uint64_t d_eb = static_cast<uint64_t>(kHiddenOut) * minicpm_quant_row_bytes(14u, kInter);
  std::vector<uint8_t> h_gate, h_up, h_down;
  fill_random_quant_bytes(12u, h_gate, kNumExperts * kInter, kHiddenIn, 811u);
  fill_random_quant_bytes(12u, h_up, kNumExperts * kInter, kHiddenIn, 812u);
  fill_random_quant_bytes(14u, h_down, kNumExperts * kHiddenOut, kInter, 813u);

  std::mt19937 rng(814u);
  std::uniform_real_distribution<float> fdist(-0.8f, 0.8f);
  std::vector<float> h_x(kM * kHiddenIn);
  for (auto& v : h_x) v = fdist(rng) + 0.25f;
  std::vector<BlockQ8_1> h_xq(kM * (kHiddenIn / 32u));
  quantize_f32_to_q8_1_ref(h_x.data(), h_xq.data(), kM, kHiddenIn);

  std::vector<int32_t> h_topk_idx(kM * kTopK);
  std::vector<float> h_topk_w(kM * kTopK);
  for (uint32_t t = 0u; t < kM; ++t) {
    h_topk_idx[t * kTopK + 0u] = 0; // ALL 12 tokens hit expert 0!
    h_topk_idx[t * kTopK + 1u] = static_cast<int32_t>(1u + (t % 3u));
    h_topk_w[t * kTopK + 0u] = 0.65f;
    h_topk_w[t * kTopK + 1u] = 0.35f;
  }

  std::vector<float> ref_csr(kM * kHiddenOut, 0.0f);
  std::vector<BlockQ8_1> ref_act(kTopK * (kInter / 32u));
  for (uint32_t t = 0u; t < kM; ++t) {
    const uint8_t* gp[2] = {h_gate.data() + h_topk_idx[t * 2] * g_eb, h_gate.data() + h_topk_idx[t * 2 + 1] * g_eb};
    const uint8_t* up[2] = {h_up.data() + h_topk_idx[t * 2] * g_eb, h_up.data() + h_topk_idx[t * 2 + 1] * g_eb};
    const uint8_t* dp[2] = {h_down.data() + h_topk_idx[t * 2] * d_eb, h_down.data() + h_topk_idx[t * 2 + 1] * d_eb};
    minicpm_moe_gate_up_swiglu_q8_1_ref(12u, gp, 12u, up, h_xq.data() + t * (kHiddenIn / 32u), ref_act.data(), kTopK, kHiddenIn, kInter);
    minicpm_moe_down_sum_q8_1_ref(14u, dp, h_topk_w.data() + t * kTopK, ref_act.data(), ref_csr.data() + t * kHiddenOut, kTopK, kHiddenOut, kInter);
  }

  // Shift d_gate by +2 bytes to exercise unaligned Q4_K row_ptr fallback!
  uint8_t *d_gate_raw = nullptr, *d_up = nullptr, *d_down = nullptr;
  BlockQ8_1 *d_xq = nullptr, *d_act_csr = nullptr;
  int32_t* d_topk_idx = nullptr;
  float *d_topk_w = nullptr, *d_out = nullptr, *d_csr_w = nullptr;
  const uint8_t **d_g_e = nullptr, **d_u_e = nullptr, **d_d_e = nullptr;
  uint32_t *d_counts = nullptr, *d_offsets = nullptr, *d_cursors = nullptr, *d_tokens = nullptr;
  CHECK_CUDA(cudaMalloc(&d_gate_raw, h_gate.size() + 16u));
  CHECK_CUDA(cudaMalloc(&d_up, h_up.size()));
  CHECK_CUDA(cudaMalloc(&d_down, h_down.size()));
  CHECK_CUDA(cudaMalloc(&d_xq, h_xq.size() * sizeof(BlockQ8_1)));
  CHECK_CUDA(cudaMalloc(&d_act_csr, kM * kTopK * (kInter / 32u) * sizeof(BlockQ8_1)));
  CHECK_CUDA(cudaMalloc(&d_topk_idx, h_topk_idx.size() * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_topk_w, h_topk_w.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out, kM * kHiddenOut * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_g_e, kNumExperts * sizeof(uint8_t*)));
  CHECK_CUDA(cudaMalloc(&d_u_e, kNumExperts * sizeof(uint8_t*)));
  CHECK_CUDA(cudaMalloc(&d_d_e, kNumExperts * sizeof(uint8_t*)));
  CHECK_CUDA(cudaMalloc(&d_counts, kNumExperts * sizeof(uint32_t)));
  CHECK_CUDA(cudaMalloc(&d_offsets, (kNumExperts + 1u) * sizeof(uint32_t)));
  CHECK_CUDA(cudaMalloc(&d_cursors, kNumExperts * sizeof(uint32_t)));
  CHECK_CUDA(cudaMalloc(&d_tokens, kM * kTopK * sizeof(uint32_t)));
  CHECK_CUDA(cudaMalloc(&d_csr_w, kM * kTopK * sizeof(float)));

  uint8_t* d_gate_unaligned = d_gate_raw + 2u;
  CHECK_CUDA(cudaMemcpy(d_gate_unaligned, h_gate.data(), h_gate.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_up, h_up.data(), h_up.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_down, h_down.data(), h_down.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_xq, h_xq.data(), h_xq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_topk_idx, h_topk_idx.data(), h_topk_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_topk_w, h_topk_w.data(), h_topk_w.size() * sizeof(float), cudaMemcpyHostToDevice));

  const uint8_t* hge[kNumExperts];
  const uint8_t* hue[kNumExperts];
  const uint8_t* hde[kNumExperts];
  for (uint32_t e = 0u; e < kNumExperts; ++e) {
    hge[e] = d_gate_unaligned + e * g_eb;
    hue[e] = d_up + e * g_eb;
    hde[e] = d_down + e * d_eb;
  }
  CHECK_CUDA(cudaMemcpy(d_g_e, hge, sizeof(hge), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_u_e, hue, sizeof(hue), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_d_e, hde, sizeof(hde), cudaMemcpyHostToDevice));

  if (launch_qwen4_moe_block_list_build(d_topk_idx, d_topk_w, kNumExperts, kM, kTopK,
                                        d_counts, d_offsets, d_cursors, d_tokens, d_csr_w) != 0 ||
      launch_minicpm_moe_gate_up_swiglu_csr_q8_1(12u, d_g_e, 12u, d_u_e, d_offsets, d_tokens,
                                                 kNumExperts, d_xq, d_act_csr, kHiddenIn, kInter) != 0 ||
      launch_minicpm_moe_down_sum_csr_q8_1(14u, d_d_e, d_offsets, d_tokens, d_csr_w,
                                           kNumExperts, kM, d_act_csr, d_out, kHiddenOut, kInter) != 0) {
    std::cerr << "[FAIL] moe edge csr launch failed\n";
    return false;
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> got_csr(kM * kHiddenOut);
  CHECK_CUDA(cudaMemcpy(got_csr.data(), d_out, got_csr.size() * sizeof(float), cudaMemcpyDeviceToHost));
  float err_edge_csr = 0.0f;
  for (size_t i = 0; i < got_csr.size(); ++i) err_edge_csr = std::max(err_edge_csr, std::fabs(ref_csr[i] - got_csr[i]));

  cudaFree(d_gate_raw); cudaFree(d_up); cudaFree(d_down); cudaFree(d_xq); cudaFree(d_act_csr);
  cudaFree(d_topk_idx); cudaFree(d_topk_w); cudaFree(d_out);
  cudaFree(d_g_e); cudaFree(d_u_e); cudaFree(d_d_e);
  cudaFree(d_counts); cudaFree(d_offsets); cudaFree(d_cursors); cudaFree(d_tokens); cudaFree(d_csr_w);

  // 2. Test launch_minicpm_residual_shexp_combine_f32 and launch_minicpm_swiglu_inplace_f32 (odd dim=261)
  std::vector<float> h_h(kM * kHiddenOut), h_moe(kM * kHiddenOut), h_sh(kM * kHiddenOut), h_sg(kM);
  for (auto& v : h_h) v = fdist(rng) + 0.3f;
  for (auto& v : h_moe) v = fdist(rng);
  for (auto& v : h_sh) v = fdist(rng);
  for (auto& v : h_sg) v = 0.4f + 0.2f * fdist(rng);

  std::vector<float> ref_comb = h_h;
  std::vector<float> ref_swiglu = h_moe;
  for (uint32_t t = 0u; t < kM; ++t) {
    for (uint32_t d = 0u; d < kHiddenOut; ++d) {
      const size_t i = static_cast<size_t>(t) * kHiddenOut + d;
      ref_comb[i] += h_moe[i] + h_sg[t] * h_sh[i];
      const float g = h_moe[i];
      ref_swiglu[i] = (g / (1.0f + std::exp(-g))) * h_sh[i];
    }
  }
  float *d_h = nullptr, *d_moe = nullptr, *d_sh = nullptr, *d_sg = nullptr;
  CHECK_CUDA(cudaMalloc(&d_h, h_h.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_moe, h_moe.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_sh, h_sh.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_sg, h_sg.size() * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_h, h_h.data(), h_h.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_moe, h_moe.data(), h_moe.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * sizeof(float), cudaMemcpyHostToDevice));

  if (launch_minicpm_residual_shexp_combine_f32(d_h, d_moe, d_sh, d_sg, kM, kHiddenOut) != 0 ||
      launch_minicpm_swiglu_inplace_f32(d_moe, d_sh, kM, kHiddenOut) != 0) {
    std::cerr << "[FAIL] combine or swiglu_inplace launch failed\n";
    return false;
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<float> got_comb(ref_comb.size()), got_swiglu(ref_swiglu.size());
  CHECK_CUDA(cudaMemcpy(got_comb.data(), d_h, got_comb.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(got_swiglu.data(), d_moe, got_swiglu.size() * sizeof(float), cudaMemcpyDeviceToHost));
  cudaFree(d_h); cudaFree(d_moe); cudaFree(d_sh); cudaFree(d_sg);

  float err_comb = 0.0f, err_swiglu = 0.0f;
  for (size_t i = 0; i < ref_comb.size(); ++i) {
    err_comb = std::max(err_comb, std::fabs(ref_comb[i] - got_comb[i]));
    err_swiglu = std::max(err_swiglu, std::fabs(ref_swiglu[i] - got_swiglu[i]));
  }
  if (err_edge_csr > 1e-3f || err_comb > 1e-5f || err_swiglu > 1e-5f) {
    std::cerr << "[FAIL] MiniCPM edge cases: err_csr=" << err_edge_csr
              << " err_comb=" << err_comb << " err_swiglu=" << err_swiglu << "\n";
    return false;
  }
  std::cout << "[PASS] MiniCPM edge cases (CSR M=12>8, tail-warp hidden=261, unaligned +2B Q4_K, combine, swiglu): "
            << "csr_err=" << err_edge_csr << " comb_err=" << err_comb << " swiglu_err=" << err_swiglu << "\n";
  return true;
}

} // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::cout << "[SKIP] No CUDA device available\n";
    return 0;
  }
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  std::cout << "[INFO] MiniCPM-o 5.5 CUDA Kernel Parity & Bench on " << prop.name << "\n";

  bool ok = true;
  ok = test_embed_lookup() && ok;
  ok = test_gdn_step_and_prefill() && ok;
  ok = test_moe_q8_1_decode_and_csr(12u, 14u, "Q4_K+Q6_K (Q4_K_M)") && ok;
  ok = test_moe_q8_1_decode_and_csr(8u, 8u, "Q8_0+Q8_0") && ok;
  ok = test_moe_q8_1_decode_and_csr(23u, 12u, "IQ4_XS+Q4_K") && ok;
  ok = test_moe_q8_1_decode_and_csr(11u, 13u, "Q3_K+Q5_K") && ok;
  ok = test_moe_q8_1_decode_and_csr(10u, 12u, "Q2_K+Q4_K") && ok;
  ok = test_moe_edge_cases_and_helpers() && ok;
  return ok ? 0 : 1;
}
