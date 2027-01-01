// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#pragma once

#include <cstddef>
#include <cstdint>

#include "felsic_kernels/omni_kquant.hpp"

namespace felsic::kernels {

static constexpr uint32_t kQk32 = 32;
static constexpr uint32_t kQk64 = 64;

// Standard quantized wire layouts (little-endian, packed to exact byte widths).
#pragma pack(push, 1)

struct BlockQ8_0 {
  uint16_t d;           // FP16 scale
  int8_t qs[32];        // 32 int8 quants
};

struct BlockQ8_1 {
  uint16_t d;           // FP16 scale
  uint16_t s;           // FP16 d * sum(qs)
  int8_t qs[32];        // 32 int8 quants
};

struct BlockQ4_0 {
  uint16_t d;           // FP16 scale
  uint8_t qs[16];       // low nibbles = 0..15, high nibbles = 16..31 (bias -8)
};

struct BlockQ2K {
  uint8_t scales[16];   // 4-bit scale (lo) and 4-bit min (hi) per 16 values
  uint8_t qs[64];       // 2-bit quants (256 values)
  uint16_t d;           // FP16 super-scale
  uint16_t dmin;        // FP16 super-min
};

struct BlockQ5K {
  uint16_t d;           // FP16 super-scale
  uint16_t dmin;        // FP16 super-min
  uint8_t scales[12];   // 8x 6-bit scale + 6-bit min
  uint8_t qh[32];       // 5th bit of 256 quants
  uint8_t qs[128];      // low 4 bits of 256 quants
};

struct BlockNVFP4 {
  uint8_t scales[4];    // 4x UE4M3 scales (1 per 16 values, 1/2 factor folded for doubled E2M1)
  uint8_t qs[32];       // 4x8 bytes: low nibbles = 0..7, high nibbles = 8..15 per sub-block
};

struct BlockMXFP4 {
  uint8_t e;            // OCP UE8M0 shared exponent (value = 2^(e-127) * e2m1 = 2^(e-128) * e2m1_doubled)
  uint8_t qs[16];       // low nibbles = 0..15, high nibbles = 16..31
};

struct BlockIQ4NL {
  uint16_t d;           // FP16 scale
  uint8_t qs[16];       // low nibbles = 0..15, high nibbles = 16..31 (indexed into IQ4_NL codebook)
};

struct BlockIQ4XS {
  uint16_t d;           // FP16 super-scale
  uint16_t scales_h;    // high 2 bits of 8x 6-bit sub-block scales
  uint8_t scales_l[4];  // low 4 bits of 8x 6-bit sub-block scales
  uint8_t qs[128];      // 8x16 bytes of IQ4_NL indices
};

#pragma pack(pop)

static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");
static_assert(sizeof(BlockQ8_1) == 36, "BlockQ8_1 must be 36 bytes");
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");
static_assert(sizeof(BlockQ2K) == 84, "BlockQ2K must be 84 bytes");
static_assert(sizeof(BlockQ5K) == 176, "BlockQ5K must be 176 bytes");
static_assert(sizeof(BlockNVFP4) == 36, "BlockNVFP4 must be 36 bytes");
static_assert(sizeof(BlockMXFP4) == 17, "BlockMXFP4 must be 17 bytes");
static_assert(sizeof(BlockIQ4NL) == 18, "BlockIQ4NL must be 18 bytes");
static_assert(sizeof(BlockIQ4XS) == 136, "BlockIQ4XS must be 136 bytes");

// 16B-aligned VRAM split-repacked views (eliminates unaligned 34B/36B/176B global loads on sm_86).
struct SplitQ8_0View {
  int8_t* q;            // [rows * cols] 16B-aligned
  uint16_t* d;          // [rows * (cols / 32)] FP16 scales
};

struct SplitNVFP4View {
  uint8_t* qs;          // [rows * (cols / 2)] 16B-aligned
  uint8_t* scales;      // [rows * (cols / 16)] UE4M3 scales
};

// CPU FP32 golden reference oracles.
void quantize_f32_to_q8_1_ref(const float* x, BlockQ8_1* out, uint32_t rows, uint32_t cols) noexcept;
void fused_rmsnorm_q8_1_ref_f32(const float* x, const float* residual, const float* weight,
                                float* out_residual, float* out_norm, BlockQ8_1* out_q8_1,
                                uint32_t rows, uint32_t dim, float eps = 1e-6f) noexcept;
void fused_swiglu_q8_1_ref_f32(const float* gate, const float* up, BlockQ8_1* out_q8_1,
                               uint32_t rows, uint32_t dim, float clamp_limit = 0.0f) noexcept;
void split_repack_q8_0_ref(const BlockQ8_0* src, int8_t* dst_q, uint16_t* dst_d,
                           uint32_t rows, uint32_t cols) noexcept;
void split_repack_nvfp4_ref(const BlockNVFP4* src, uint8_t* dst_qs, uint8_t* dst_scales,
                            uint32_t rows, uint32_t cols) noexcept;
void kv_pack_fp8_e4m3_ref_f32(const float* src, uint8_t* dst_codes, uint16_t* dst_scales,
                              uint32_t rows, uint32_t dim, uint32_t block_size,
                              bool apply_fwht128 = false) noexcept;
void kv_pack_iq4_nl_ref_f32(const float* src, uint8_t* dst_codes, uint16_t* dst_scales,
                            uint32_t rows, uint32_t dim, bool apply_fwht128 = false) noexcept;

#ifdef FELSIC_KERNELS_CUDA
// Vectorized Q8_1 quantizers (FP32 and FP16 inputs).
int launch_quantize_f32_to_q8_1(const float* d_x, BlockQ8_1* d_out,
                                uint32_t rows, uint32_t cols, void* stream = nullptr) noexcept;
int launch_quantize_f16_to_q8_1(const uint16_t* d_x_f16, BlockQ8_1* d_out,
                                uint32_t rows, uint32_t cols, void* stream = nullptr) noexcept;

// Fused (optional Residual Add) + RMSNorm + Q8_1 quant (multi-CTA split mode at small T for sm_86).
int launch_fused_rmsnorm_q8_1_f32(const float* d_x, const float* d_residual, const float* d_weight,
                                  float* d_out_residual, float* d_out_norm, BlockQ8_1* d_out_q8_1,
                                  uint32_t rows, uint32_t dim, float eps = 1e-6f,
                                  void* stream = nullptr) noexcept;

// Fused SwiGLU (optional clamp_limit > 0) -> Q8_1 quant (zero FP32 intermediate round-trip).
int launch_fused_swiglu_q8_1_f32(const float* d_gate, const float* d_up, BlockQ8_1* d_out_q8_1,
                                 uint32_t rows, uint32_t dim, float clamp_limit = 0.0f,
                                 void* stream = nullptr) noexcept;

// Load-time GPU VRAM split-repackers for 16B-aligned uint4 / cp.async.cg streams.
int launch_split_repack_q8_0(const BlockQ8_0* d_src, int8_t* d_dst_q, uint16_t* d_dst_d,
                             uint32_t rows, uint32_t cols, void* stream = nullptr) noexcept;
int launch_split_repack_nvfp4(const BlockNVFP4* d_src, uint8_t* d_dst_qs, uint8_t* d_dst_scales,
                              uint32_t rows, uint32_t cols, void* stream = nullptr) noexcept;

// Quantized KV cache packers (FP8 E4M3fn and IQ4_NL weighted-least-squares) with optional FWHT-128.
int launch_kv_pack_fp8_e4m3_f32(const float* d_src, uint8_t* d_dst_codes, uint16_t* d_dst_scales,
                                uint32_t rows, uint32_t dim, uint32_t block_size,
                                bool apply_fwht128 = false, void* stream = nullptr) noexcept;
int launch_kv_pack_iq4_nl_f32(const float* d_src, uint8_t* d_dst_codes, uint16_t* d_dst_scales,
                              uint32_t rows, uint32_t dim, bool apply_fwht128 = false,
                              void* stream = nullptr) noexcept;
#endif

} // namespace felsic::kernels
