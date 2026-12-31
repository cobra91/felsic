// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

namespace felsic::kernels {

static constexpr uint32_t kQkK = 256;

// Exact GGML K-quant superblock wire layouts (256 weights per block, little-endian).
#pragma pack(push, 1)
struct BlockQ3K {
  uint8_t hmask[kQkK / 8];  // 32
  uint8_t qs[kQkK / 4];     // 64
  uint8_t scales[12];       // 12
  uint16_t d;               // 2 (IEEE 754 binary16)
};

struct BlockQ4K {
  uint16_t d;               // 2 (IEEE 754 binary16)
  uint16_t dmin;            // 2 (IEEE 754 binary16)
  uint8_t scales[12];       // 12
  uint8_t qs[kQkK / 2];     // 128
};

struct BlockQ6K {
  uint8_t ql[kQkK / 2];     // 128
  uint8_t qh[kQkK / 4];     // 64
  int8_t scales[kQkK / 16]; // 16
  uint16_t d;               // 2 (IEEE 754 binary16)
};
#pragma pack(pop)

static_assert(sizeof(BlockQ3K) == 110, "BlockQ3K must be 110 bytes");
static_assert(sizeof(BlockQ4K) == 144, "BlockQ4K must be 144 bytes");
static_assert(sizeof(BlockQ6K) == 210, "BlockQ6K must be 210 bytes");

// CPU FP32 golden reference GEMV oracles: y[r] = dot(W[r, :], x[:]), cols % 256 == 0.
void q3k_gemv_ref_f32(const BlockQ3K* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept;
void q4k_gemv_ref_f32(const BlockQ4K* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept;
void q6k_gemv_ref_f32(const BlockQ6K* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// Zero-GGML warp-per-row CUDA GEMV kernels (0B smem, on-the-fly dequant in registers).
int launch_q3k_gemv_f32(const BlockQ3K* d_w, const float* d_x, float* d_y,
                        uint32_t rows, uint32_t cols, void* stream = nullptr) noexcept;

int launch_q4k_gemv_f32(const BlockQ4K* d_w, const float* d_x, float* d_y,
                        uint32_t rows, uint32_t cols, void* stream = nullptr) noexcept;

int launch_q6k_gemv_f32(const BlockQ6K* d_w, const float* d_x, float* d_y,
                        uint32_t rows, uint32_t cols, void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
