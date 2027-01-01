// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstdint>

namespace felsic::kernels {

static constexpr uint32_t kQk32 = 32;

// Legacy GGML 32-weight quantized block wire layouts (little-endian).
#pragma pack(push, 1)
struct BlockQ4_1 {
  uint16_t d;           // 2 (IEEE 754 binary16 scale)
  uint16_t m;           // 2 (IEEE 754 binary16 min)
  uint8_t qs[kQk32 / 2];// 16 (32 nibbles: low = 0..15, high = 16..31)
};

struct BlockQ5_0 {
  uint16_t d;           // 2 (IEEE 754 binary16 scale)
  uint8_t qh[4];        // 4 (32 high bits)
  uint8_t qs[kQk32 / 2];// 16 (32 low nibbles)
};

struct BlockQ5_1 {
  uint16_t d;           // 2 (IEEE 754 binary16 scale)
  uint16_t m;           // 2 (IEEE 754 binary16 min)
  uint8_t qh[4];        // 4 (32 high bits)
  uint8_t qs[kQk32 / 2];// 16 (32 low nibbles)
};

struct BlockQ8_1 {
  uint16_t d;           // 2 (IEEE 754 binary16 scale)
  uint16_t s;           // 2 (IEEE 754 binary16 d * sum(qs))
  int8_t qs[kQk32];     // 32
};

struct BlockIQ3S {
  uint16_t d;           // 2 (IEEE 754 binary16 super-block scale)
  uint8_t qs[64];       // 64 (low 8 bits of 9-bit grid index per 4 weights)
  uint8_t qh[8];        // 8 (high 9th bit of each grid index)
  uint8_t signs[32];    // 32 (1 sign bit per weight)
  uint8_t scales[4];    // 4 (4-bit unsigned scale per 32 weights: 1 + 2 * nibble)
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4_1) == 20, "BlockQ4_1 must be 20 bytes");
static_assert(sizeof(BlockQ5_0) == 22, "BlockQ5_0 must be 22 bytes");
static_assert(sizeof(BlockQ5_1) == 24, "BlockQ5_1 must be 24 bytes");
static_assert(sizeof(BlockQ8_1) == 36, "BlockQ8_1 must be 36 bytes");
static_assert(sizeof(BlockIQ3S) == 110, "BlockIQ3S must be 110 bytes");

// GGML tensor type identifiers supported by the unified dispatcher.
//   0=F32, 1=F16, 2=Q4_0, 3=Q4_1, 6=Q5_0, 7=Q5_1, 8=Q8_0, 9=Q8_1,
//   10=Q2_K, 11=Q3_K, 12=Q4_K, 13=Q5_K, 14=Q6_K, 16=IQ2_XXS, 21=IQ3_S, 23=IQ4_XS, 30=BF16
bool quant_type_supported(uint32_t ggml_type) noexcept;

// Returns exact byte size of one row of length `cols` for `ggml_type`, or 0 if unsupported/misaligned.
uint64_t quant_row_bytes(uint32_t ggml_type, uint32_t cols) noexcept;

// Model-agnostic CPU FP32 oracle GEMV: y[r] = dot(W[r, :], x[:]). Returns 0 on success.
int quant_gemv_ref_f32(uint32_t ggml_type,
                       const void* w,
                       const float* x,
                       float* y,
                       uint32_t rows,
                       uint32_t cols) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// Model-agnostic CUDA GEMV dispatcher across F32/F16/BF16 and Q2..Q8/IQ formats.
// Returns 0 on success, non-zero CUDA/validation error code otherwise.
int launch_quant_gemv_f32(uint32_t ggml_type,
                          const void* d_w,
                          const float* d_x,
                          float* d_y,
                          uint32_t rows,
                          uint32_t cols,
                          void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
