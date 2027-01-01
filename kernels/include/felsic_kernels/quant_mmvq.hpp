// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

#include "felsic_kernels/omni_kquant.hpp"
#include "felsic_kernels/quant_pack.hpp"

namespace felsic::kernels {

// Descriptor for multi-matrix segmented MMVQ (packs up to 8 projections into 1 launch).
struct SegmentedQ8_0Job {
  const BlockQ8_0* w;   // [rows * (cols / 32)]
  float* y;             // [n_cols * rows]
  uint32_t rows;
};

// CPU FP32 golden reference oracles (y[t * rows + r] = dot(W[r, :], X[t, :])).
void mmvq_q8_0_q8_1_ref(const BlockQ8_0* w, const BlockQ8_1* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_cols = 1) noexcept;
void mmvq_split_q8_0_q8_1_ref(const int8_t* w_q, const uint16_t* w_d, const BlockQ8_1* x, float* y,
                              uint32_t rows, uint32_t cols, uint32_t n_cols = 1) noexcept;
void mmvq_q4_0_q8_1_ref(const BlockQ4_0* w, const BlockQ8_1* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_cols = 1) noexcept;
void mmvq_q2_k_q8_1_ref(const BlockQ2K* w, const BlockQ8_1* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_cols = 1) noexcept;
void mmvq_q3_k_q8_1_ref(const BlockQ3K* w, const BlockQ8_1* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_cols = 1) noexcept;
void mmvq_q4_k_q8_1_ref(const BlockQ4K* w, const BlockQ8_1* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_cols = 1) noexcept;
void mmvq_q5_k_q8_1_ref(const BlockQ5K* w, const BlockQ8_1* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_cols = 1) noexcept;
void mmvq_q6_k_q8_1_ref(const BlockQ6K* w, const BlockQ8_1* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_cols = 1) noexcept;
void mmvf_bf16_f32_ref(const uint16_t* w_bf16, const float* x, float* y,
                       uint32_t rows, uint32_t cols, uint32_t n_cols = 1) noexcept;

void mmvq_nvfp4_q8_1_ref(const BlockNVFP4* w, const BlockQ8_1* x, float* y,
                         uint32_t rows, uint32_t cols, uint32_t n_cols = 1) noexcept;
void mmvq_split_nvfp4_q8_1_ref(const uint8_t* w_qs, const uint8_t* w_scales, const BlockQ8_1* x, float* y,
                               uint32_t rows, uint32_t cols, uint32_t n_cols = 1) noexcept;
void mmvq_mxfp4_q8_1_ref(const BlockMXFP4* w, const BlockQ8_1* x, float* y,
                         uint32_t rows, uint32_t cols, uint32_t n_cols = 1) noexcept;
void mmvq_iq4_nl_q8_1_ref(const BlockIQ4NL* w, const BlockQ8_1* x, float* y,
                          uint32_t rows, uint32_t cols, uint32_t n_cols = 1) noexcept;
void mmvq_iq4_xs_q8_1_ref(const BlockIQ4XS* w, const BlockQ8_1* x, float* y,
                          uint32_t rows, uint32_t cols, uint32_t n_cols = 1) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// K-Quant, Q8_0 (standard + 16B split + IMMA.16832 TC), Q4_0, BF16 (mmvf + BF16 TC), segmented MMVQ.
// All support batch-invariant multi-column decode/verify n_cols >= 1 (fast specializations for 1..8).
int launch_mmvq_q8_0_q8_1(const BlockQ8_0* d_w, const BlockQ8_1* d_x, float* d_y,
                          uint32_t rows, uint32_t cols, uint32_t n_cols = 1,
                          void* stream = nullptr) noexcept;
int launch_mmvq_split_q8_0_q8_1(const int8_t* d_w_q, const uint16_t* d_w_d, const BlockQ8_1* d_x, float* d_y,
                                uint32_t rows, uint32_t cols, uint32_t n_cols = 1,
                                void* stream = nullptr) noexcept;
// Ampere sm_80+ 3-stage cp.async.cg 16B + mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 for SplitQ8_0 (T = 1..8).
int launch_mmvq_split_q8_0_imma(const int8_t* d_w_q, const uint16_t* d_w_d, const BlockQ8_1* d_x, float* d_y,
                                uint32_t rows, uint32_t cols, uint32_t n_cols,
                                void* stream = nullptr) noexcept;
int launch_mmvq_q8_0_segmented(const SegmentedQ8_0Job* host_jobs, uint32_t num_jobs,
                               const BlockQ8_1* d_x, uint32_t cols, uint32_t n_cols = 1,
                               void* stream = nullptr) noexcept;

int launch_mmvq_q4_0_q8_1(const BlockQ4_0* d_w, const BlockQ8_1* d_x, float* d_y,
                          uint32_t rows, uint32_t cols, uint32_t n_cols = 1,
                          void* stream = nullptr) noexcept;
int launch_mmvq_q2_k_q8_1(const BlockQ2K* d_w, const BlockQ8_1* d_x, float* d_y,
                          uint32_t rows, uint32_t cols, uint32_t n_cols = 1,
                          void* stream = nullptr) noexcept;
int launch_mmvq_q3_k_q8_1(const BlockQ3K* d_w, const BlockQ8_1* d_x, float* d_y,
                          uint32_t rows, uint32_t cols, uint32_t n_cols = 1,
                          void* stream = nullptr) noexcept;
int launch_mmvq_q4_k_q8_1(const BlockQ4K* d_w, const BlockQ8_1* d_x, float* d_y,
                          uint32_t rows, uint32_t cols, uint32_t n_cols = 1,
                          void* stream = nullptr) noexcept;
int launch_mmvq_q5_k_q8_1(const BlockQ5K* d_w, const BlockQ8_1* d_x, float* d_y,
                          uint32_t rows, uint32_t cols, uint32_t n_cols = 1,
                          void* stream = nullptr) noexcept;
int launch_mmvq_q6_k_q8_1(const BlockQ6K* d_w, const BlockQ8_1* d_x, float* d_y,
                          uint32_t rows, uint32_t cols, uint32_t n_cols = 1,
                          void* stream = nullptr) noexcept;
int launch_mmvf_bf16_f32(const uint16_t* d_w_bf16, const float* d_x, float* d_y,
                         uint32_t rows, uint32_t cols, uint32_t n_cols = 1,
                         void* stream = nullptr) noexcept;

// Ultra-low-bit FP4 (NVFP4 standard + 16B split, MXFP4) and IQ4 (IQ4_NL, IQ4_XS) __byte_perm + dp4a MMVQ.
int launch_mmvq_nvfp4_q8_1(const BlockNVFP4* d_w, const BlockQ8_1* d_x, float* d_y,
                           uint32_t rows, uint32_t cols, uint32_t n_cols = 1,
                           void* stream = nullptr) noexcept;
int launch_mmvq_split_nvfp4_q8_1(const uint8_t* d_w_qs, const uint8_t* d_w_scales, const BlockQ8_1* d_x, float* d_y,
                                 uint32_t rows, uint32_t cols, uint32_t n_cols = 1,
                                 void* stream = nullptr) noexcept;
int launch_mmvq_mxfp4_q8_1(const BlockMXFP4* d_w, const BlockQ8_1* d_x, float* d_y,
                           uint32_t rows, uint32_t cols, uint32_t n_cols = 1,
                           void* stream = nullptr) noexcept;
int launch_mmvq_iq4_nl_q8_1(const BlockIQ4NL* d_w, const BlockQ8_1* d_x, float* d_y,
                            uint32_t rows, uint32_t cols, uint32_t n_cols = 1,
                            void* stream = nullptr) noexcept;
int launch_mmvq_iq4_xs_q8_1(const BlockIQ4XS* d_w, const BlockQ8_1* d_x, float* d_y,
                            uint32_t rows, uint32_t cols, uint32_t n_cols = 1,
                            void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
