// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

#include "felsic_kernels/quant_pack.hpp"

namespace felsic::kernels {

// CPU FP32 golden reference for BF16 prefill GEMM: Y[t, r] = sum_k W_bf16[r, k] * X_bf16[t, k].
void gemm_bf16_ref(const uint16_t* w_bf16, const uint16_t* x_bf16, float* y,
                   uint32_t rows, uint32_t cols, uint32_t n_tok) noexcept;

// CPU FP32 golden reference for Split-NVFP4 x FP16 prefill GEMM: Y[t, r] = sum_k W_nvfp4[r, k] * X_f16[t, k].
void gemm_split_nvfp4_f16_ref(const uint8_t* w_qs, const uint8_t* w_scales, const uint16_t* x_f16, float* y,
                              uint32_t rows, uint32_t cols, uint32_t n_tok) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// Ampere sm_80+ 3-stage cp.async.cg 16B + ldmatrix + IMMA.16832 exact per-32 block-scale SplitQ8_0 prefill GEMM.
// Computes Y[t * rows + r] = dot(W_split_q8_0[r, :], X_q8_1[t, :]) with exact decode parity for any n_tok >= 1.
int launch_gemm_split_q8_0_imma(const int8_t* d_w_q, const uint16_t* d_w_d, const BlockQ8_1* d_x,
                                float* d_y, uint32_t rows, uint32_t cols, uint32_t n_tok,
                                void* stream = nullptr) noexcept;

// Ampere sm_80+ 3-stage cp.async.cg 16B + XOR-swizzled SMEM + BF16 HMMA.16816 prefill GEMM (rows x cols, n_tok).
int launch_gemm_bf16_hmma(const uint16_t* d_w_bf16, const uint16_t* d_x_bf16, float* d_y,
                          uint32_t rows, uint32_t cols, uint32_t n_tok,
                          void* stream = nullptr) noexcept;

// Ampere sm_80+ 3-stage cp.async.cg 16B + joint 2-row E2M1 decode + FP16 HMMA.16816 Split-NVFP4 prefill GEMM.
int launch_gemm_split_nvfp4_hmma(const uint8_t* d_w_qs, const uint8_t* d_w_scales, const uint16_t* d_x_f16,
                                 float* d_y, uint32_t rows, uint32_t cols, uint32_t n_tok,
                                 void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
