// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/quant_gemm_tc.hpp"
#include "internal/sm86_primitives.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

using namespace sm86;

// ---------------------------------------------------------------------------
// 1. Ampere sm_80+ 3-Stage Single-Barrier cp.async.cg 16B + ldmatrix + IMMA.16832
//    SplitQ8_0 Prefill GEMM: BM = 128, BN = 64, BK = 32 (8 warps = 4x2, 32x32/warp)
//    Exact per-32 block-scale FP32 accumulation -> bit-exact parity with decode MMVQ!
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 2) gemm_split_q8_0_imma_sm86_kernel(
    const int8_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_d,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nb,
    uint32_t n_tok) {
#if __CUDA_ARCH__ >= 800
  // N-major CTA rasterization: CTAs sharing the same M-strip of W execute concurrently -> 8x L2 weight reuse!
  const uint32_t m0 = blockIdx.y * 128u;
  const uint32_t n0 = blockIdx.x * 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp >> 1;      // 0..3 -> 32 rows (2x m16)
  const uint32_t wn = warp & 1u;      // 0..1 -> 32 cols (4x n8)
  const uint32_t g = lane >> 2;       // 0..7
  const uint32_t t = lane & 3u;       // 0..3

  // 3-stage ring buffer with 48B conflict-free stride (rows 0..7 -> 8 distinct banks for ldmatrix!).
  // Total static SMEM: 3*(128*48 + 64*48 + 128*2 + 64*2) = 28.1 KiB -> 2+ CTAs/SM!
  constexpr uint32_t kStride = 48u;
  __shared__ alignas(16) int8_t s_w[3][128][kStride];
  __shared__ alignas(16) int8_t s_x[3][64][kStride];
  __shared__ uint16_t s_wd[3][128];
  __shared__ uint16_t s_xd[3][64];

  auto issue_stage = [&](uint32_t b, int st) {
    // All 256 threads load 128 rows x 2 uint4 = 256 uint4 (1 coalesced 16B cp.async.cg per thread!).
    const uint32_t r = tid >> 1;
    const uint32_t h = tid & 1u;
    const uint32_t gr = m0 + r;
    const bool ok_w = gr < rows;
    const int8_t* src = w_q + (static_cast<size_t>(ok_w ? gr : 0u) * nb + b) * 32u + h * 16u;
    cp_async16z(&s_w[st][r][h * 16u], src, ok_w);
    if (h == 0u) s_wd[st][r] = ok_w ? __ldg(w_d + static_cast<size_t>(gr) * nb + b) : 0u;

    // 256 threads load 64 tokens x 8 uint32 = 512 uint32 via async 4B cp.async.ca (4B-aligned on 36B BlockQ8_1!).
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
      const uint32_t idx = tid + p * 256u;
      const uint32_t col = idx >> 3;
      const uint32_t wi = idx & 7u;
      const uint32_t gc = n0 + col;
      const bool ok_x = gc < n_tok;
      const BlockQ8_1* xbp = x + static_cast<size_t>(ok_x ? gc : 0u) * nb + b;
      cp_async4z(&s_x[st][col][wi * 4u], xbp->qs + wi * 4u, ok_x);
      if (wi == 0u) s_xd[st][col] = ok_x ? __ldg(&xbp->d) : 0u;
    }
    cp_async_commit();
  };

  if (nb == 0u) return;
  issue_stage(0u, 0);
  if (nb > 1u) issue_stage(1u, 1);

  float acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
    }

  const uint32_t r_base = wm * 32u;
  const uint32_t c_base = wn * 32u;
  const int zero[4] = {0, 0, 0, 0};

  for (uint32_t b = 0u; b < nb; ++b) {
    const int cur = static_cast<int>(b % 3u);
    if (b + 1u < nb) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();

    uint32_t a[2][4];
    float wd[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const uint32_t rm = r_base + static_cast<uint32_t>(mi) * 16u;
      ldmatrix_x4(a[mi], &s_w[cur][rm + (lane & 15u)][((lane >> 4) & 1u) * 16u]);
      wd[mi][0] = fp16_bits_to_f32(s_wd[cur][rm + g]);
      wd[mi][1] = fp16_bits_to_f32(s_wd[cur][rm + g + 8u]);
    }

    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const uint32_t cn = c_base + static_cast<uint32_t>(ni) * 8u;
      uint32_t bv[2];
      ldmatrix_x2(bv, &s_x[cur][cn + (lane & 7u)][((lane >> 3) & 1u) * 16u]);
      const float xd0 = fp16_bits_to_f32(s_xd[cur][cn + 2u * t]);
      const float xd1 = fp16_bits_to_f32(s_xd[cur][cn + 2u * t + 1u]);

      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int dv[4];
        mma_s8_m16n8k32(dv, a[mi], bv, zero);
        acc[mi][ni][0] = fmaf(wd[mi][0] * xd0, i2f_exact(dv[0]), acc[mi][ni][0]);
        acc[mi][ni][1] = fmaf(wd[mi][0] * xd1, i2f_exact(dv[1]), acc[mi][ni][1]);
        acc[mi][ni][2] = fmaf(wd[mi][1] * xd0, i2f_exact(dv[2]), acc[mi][ni][2]);
        acc[mi][ni][3] = fmaf(wd[mi][1] * xd1, i2f_exact(dv[3]), acc[mi][ni][3]);
      }
    }

    if (b + 2u < nb) issue_stage(b + 2u, static_cast<int>((b + 2u) % 3u));
  }

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const uint32_t r0 = m0 + r_base + static_cast<uint32_t>(mi) * 16u + g;
    const uint32_t r1 = r0 + 8u;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const uint32_t c0 = n0 + c_base + static_cast<uint32_t>(ni) * 8u + 2u * t;
      const uint32_t c1 = c0 + 1u;
      if (r0 < rows) {
        if (c0 < n_tok) y[static_cast<size_t>(c0) * rows + r0] = acc[mi][ni][0];
        if (c1 < n_tok) y[static_cast<size_t>(c1) * rows + r0] = acc[mi][ni][1];
      }
      if (r1 < rows) {
        if (c0 < n_tok) y[static_cast<size_t>(c0) * rows + r1] = acc[mi][ni][2];
        if (c1 < n_tok) y[static_cast<size_t>(c1) * rows + r1] = acc[mi][ni][3];
      }
    }
  }
#else
  (void)w_q; (void)w_d; (void)x; (void)y; (void)rows; (void)nb; (void)n_tok;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// 2. Ampere sm_80+ 3-Stage Single-Barrier cp.async.cg 16B + XOR-Swizzled SMEM + ldmatrix
//    BF16 HMMA.16816 Prefill GEMM: BM = 128, BN = 64, BK = 32 (8 warps = 4x2, 16 HMMAs/tile!)
//    Zero-padding XOR swizzle (h ^ ((r >> 1) & 3)) -> 0 bank conflicts AND 36.0 KiB SMEM (2 CTAs/SM)!
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 2) gemm_bf16_hmma_sm86_kernel(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t n_tok) {
#if __CUDA_ARCH__ >= 800
  // N-major CTA rasterization: CTAs sharing the same M-strip of W execute concurrently -> 8x L2 weight reuse!
  const uint32_t m0 = blockIdx.y * 128u;
  const uint32_t n0 = blockIdx.x * 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp >> 1;      // 0..3 -> 32 rows
  const uint32_t wn = warp & 1u;      // 0..1 -> 32 cols
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  // 36.0 KiB static SMEM (zero padding!) -> fits 2 CTAs/SM on Ampere 100 KiB SMEM with 0 bank conflicts!
  __shared__ alignas(16) uint16_t s_w[3][128][32];
  __shared__ alignas(16) uint16_t s_x[3][64][32];

  const uint32_t n_k = (cols + 31u) >> 5;
  auto issue_stage = [&](uint32_t kt, int st) {
    const uint32_t k0 = kt << 5;
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
      const uint32_t idx = tid + p * 256u;
      const uint32_t r = idx >> 2;
      const uint32_t h = idx & 3u;
      const uint32_t hs = h ^ ((r >> 1) & 3u);
      const uint32_t gr = m0 + r;
      const uint32_t gk = k0 + h * 8u;
      const bool ok = (gr < rows) && (gk < cols);
      cp_async16z(&s_w[st][r][hs * 8u], w_bf16 + static_cast<size_t>(ok ? gr : 0u) * cols + (ok ? gk : 0u), ok);
    }
    {
      const uint32_t c = tid >> 2;
      const uint32_t h = tid & 3u;
      const uint32_t hs = h ^ ((c >> 1) & 3u);
      const uint32_t gc = n0 + c;
      const uint32_t gk = k0 + h * 8u;
      const bool ok = (gc < n_tok) && (gk < cols);
      cp_async16z(&s_x[st][c][hs * 8u], x_bf16 + static_cast<size_t>(ok ? gc : 0u) * cols + (ok ? gk : 0u), ok);
    }
    cp_async_commit();
  };

  if (n_k == 0u) return;
  issue_stage(0u, 0);
  if (n_k > 1u) issue_stage(1u, 1);

  float acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
    }

  const uint32_t r_base = wm * 32u;
  const uint32_t c_base = wn * 32u;

  for (uint32_t kt = 0u; kt < n_k; ++kt) {
    const int cur = static_cast<int>(kt % 3u);
    if (kt + 1u < n_k) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (uint32_t ks = 0u; ks < 2u; ++ks) {
      uint32_t a[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t rr = r_base + static_cast<uint32_t>(mi) * 16u + (lane & 15u);
        const uint32_t h = (ks << 1) | ((lane >> 4) & 1u);
        const uint32_t hs = h ^ ((rr >> 1) & 3u);
        ldmatrix_x4(a[mi], &s_w[cur][rr][hs * 8u]);
      }
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const uint32_t cc = c_base + static_cast<uint32_t>(ni) * 8u + (lane & 7u);
        const uint32_t h = (ks << 1) | ((lane >> 3) & 1u);
        const uint32_t hs = h ^ ((cc >> 1) & 3u);
        uint32_t bv[2];
        ldmatrix_x2(bv, &s_x[cur][cc][hs * 8u]);
        mma_bf16_m16n8k16(acc[0][ni], a[0], bv, acc[0][ni]);
        mma_bf16_m16n8k16(acc[1][ni], a[1], bv, acc[1][ni]);
      }
    }

    if (kt + 2u < n_k) issue_stage(kt + 2u, static_cast<int>((kt + 2u) % 3u));
  }

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const uint32_t r0 = m0 + r_base + static_cast<uint32_t>(mi) * 16u + g;
    const uint32_t r1 = r0 + 8u;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const uint32_t c0 = n0 + c_base + static_cast<uint32_t>(ni) * 8u + 2u * t;
      const uint32_t c1 = c0 + 1u;
      if (r0 < rows) {
        if (c0 < n_tok) y[static_cast<size_t>(c0) * rows + r0] = acc[mi][ni][0];
        if (c1 < n_tok) y[static_cast<size_t>(c1) * rows + r0] = acc[mi][ni][1];
      }
      if (r1 < rows) {
        if (c0 < n_tok) y[static_cast<size_t>(c0) * rows + r1] = acc[mi][ni][2];
        if (c1 < n_tok) y[static_cast<size_t>(c1) * rows + r1] = acc[mi][ni][3];
      }
    }
  }
#else
  (void)w_bf16; (void)x_bf16; (void)y; (void)rows; (void)cols; (void)n_tok;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// 3. Ampere sm_80+ 3-Stage Single-Barrier cp.async.cg 16B + Register E2M1 -> FP16 HMMA.16816
//    Split-NVFP4 Prefill GEMM: BM = 128, BN = 64, BK = 32 (8 warps = 4x2, 32x32/warp!)
//    Every decoded E2M1 weight is reused across 4 N-tiles (32 columns), zero global dequant!
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 2) gemm_split_nvfp4_hmma_sm86_kernel(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_scales,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t n_tok) {
#if __CUDA_ARCH__ >= 800
  // N-major CTA rasterization: CTAs sharing the same M-strip of W execute concurrently -> 8x L2 weight reuse!
  const uint32_t m0 = blockIdx.y * 128u;
  const uint32_t n0 = blockIdx.x * 64u;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp >> 1;      // 0..3 -> 32 rows
  const uint32_t wn = warp & 1u;      // 0..1 -> 32 cols
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  // Total static SMEM: 3*(128*16 + 128*2 + 64*40*2) = 21.8 KiB -> 2+ CTAs/SM!
  constexpr uint32_t kXStride = 40u;
  __shared__ alignas(16) uint8_t s_wq[3][128][16];
  __shared__ uint8_t s_ws[3][128][2];
  __shared__ alignas(16) uint16_t s_x[3][64][kXStride];

  const uint32_t nb32 = cols >> 5;
  auto issue_stage = [&](uint32_t b, int st) {
    // Threads 0..127: 128 rows x 16B Split-NVFP4 qs (1 coalesced 16B cp.async.cg/thread!)
    if (tid < 128u) {
      const uint32_t gr = m0 + tid;
      const bool ok = gr < rows;
      cp_async16z(&s_wq[st][tid][0], w_qs + (static_cast<size_t>(ok ? gr : 0u) * nb32 + b) * 16u, ok);
      if (ok) {
        const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(w_scales + (static_cast<size_t>(gr) * nb32 + b) * 2u);
        s_ws[st][tid][0] = static_cast<uint8_t>(sc2 & 0xFFu);
        s_ws[st][tid][1] = static_cast<uint8_t>(sc2 >> 8);
      } else {
        s_ws[st][tid][0] = 0u;
        s_ws[st][tid][1] = 0u;
      }
    }
    // All 256 threads: 64 tokens x 4 uint4 = 256 uint4 (32 FP16 = 64B per token!).
    {
      const uint32_t c = tid >> 2;
      const uint32_t h = tid & 3u;
      const uint32_t gc = n0 + c;
      const bool ok = gc < n_tok;
      cp_async16z(&s_x[st][c][h * 8u], x_f16 + static_cast<size_t>(ok ? gc : 0u) * cols + b * 32u + h * 8u, ok);
    }
    cp_async_commit();
  };

  if (nb32 == 0u) return;
  issue_stage(0u, 0);
  if (nb32 > 1u) issue_stage(1u, 1);

  float acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
    }

  // Jointly decode row `rr0` and row `rr1` (rr0 + 8) in ONE fp4_e2m1_dec8 + TWO i8x4_to_h2 (2x fewer dequant ops!).
  auto decode_nvfp4_two_rows = [&](int st, uint32_t rr0, uint32_t sb, uint32_t out_a[4]) {
    const uint32_t raw_r0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_wq[st][rr0][sb * 8u + t * 2u]));
    const uint32_t raw_r1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_wq[st][rr0 + 8u][sb * 8u + t * 2u]));
    int qlo, qhi;
    fp4_e2m1_dec8(raw_r0 | (raw_r1 << 16), qlo, qhi);
    __half2 hlo0, hlo1, hhi0, hhi1;
    i8x4_to_h2(static_cast<uint32_t>(qlo), hlo0, hlo1);
    i8x4_to_h2(static_cast<uint32_t>(qhi), hhi0, hhi1);
    const __half2 sc0 = __float2half2_rn(ue4m3_half_to_f32(s_ws[st][rr0][sb]));
    const __half2 sc1 = __float2half2_rn(ue4m3_half_to_f32(s_ws[st][rr0 + 8u][sb]));
    hlo0 = __hmul2(hlo0, sc0);
    hlo1 = __hmul2(hlo1, sc1);
    hhi0 = __hmul2(hhi0, sc0);
    hhi1 = __hmul2(hhi1, sc1);
    out_a[0] = *reinterpret_cast<const uint32_t*>(&hlo0);
    out_a[1] = *reinterpret_cast<const uint32_t*>(&hlo1);
    out_a[2] = *reinterpret_cast<const uint32_t*>(&hhi0);
    out_a[3] = *reinterpret_cast<const uint32_t*>(&hhi1);
  };

  const uint32_t r_base = wm * 32u;
  const uint32_t c_base = wn * 32u;

  for (uint32_t b = 0u; b < nb32; ++b) {
    const int cur = static_cast<int>(b % 3u);
    if (b + 1u < nb32) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (uint32_t sb = 0u; sb < 2u; ++sb) {
      uint32_t a[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t rm = r_base + static_cast<uint32_t>(mi) * 16u;
        decode_nvfp4_two_rows(cur, rm + g, sb, a[mi]);
      }

      const uint32_t xk = sb * 16u;
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        uint32_t bv[2];
        ldmatrix_x2(bv, &s_x[cur][c_base + static_cast<uint32_t>(ni) * 8u + (lane & 7u)][xk + ((lane >> 3) & 1u) * 8u]);
        mma_f16_m16n8k16(acc[0][ni], a[0], bv, acc[0][ni]);
        mma_f16_m16n8k16(acc[1][ni], a[1], bv, acc[1][ni]);
      }
    }

    if (b + 2u < nb32) issue_stage(b + 2u, static_cast<int>((b + 2u) % 3u));
  }

  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const uint32_t r0 = m0 + r_base + static_cast<uint32_t>(mi) * 16u + g;
    const uint32_t r1 = r0 + 8u;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const uint32_t c0 = n0 + c_base + static_cast<uint32_t>(ni) * 8u + 2u * t;
      const uint32_t c1 = c0 + 1u;
      if (r0 < rows) {
        if (c0 < n_tok) y[static_cast<size_t>(c0) * rows + r0] = acc[mi][ni][0];
        if (c1 < n_tok) y[static_cast<size_t>(c1) * rows + r0] = acc[mi][ni][1];
      }
      if (r1 < rows) {
        if (c0 < n_tok) y[static_cast<size_t>(c0) * rows + r1] = acc[mi][ni][2];
        if (c1 < n_tok) y[static_cast<size_t>(c1) * rows + r1] = acc[mi][ni][3];
      }
    }
  }
#else
  (void)w_qs; (void)w_scales; (void)x_f16; (void)y; (void)rows; (void)cols; (void)n_tok;
  __trap();
#endif
}

} // namespace

// ---------------------------------------------------------------------------
// CPU FP32 Golden Reference Oracles
// ---------------------------------------------------------------------------

void gemm_bf16_ref(const uint16_t* w_bf16, const uint16_t* x_bf16, float* y,
                   uint32_t rows, uint32_t cols, uint32_t n_tok) noexcept {
  for (uint32_t t = 0; t < n_tok; ++t) {
    const uint16_t* xt = x_bf16 + static_cast<size_t>(t) * cols;
    for (uint32_t r = 0; r < rows; ++r) {
      const uint16_t* wr = w_bf16 + static_cast<size_t>(r) * cols;
      double acc = 0.0;
      for (uint32_t k = 0; k < cols; ++k) {
        acc += static_cast<double>(bf16_bits_to_f32(wr[k])) * static_cast<double>(bf16_bits_to_f32(xt[k]));
      }
      y[static_cast<size_t>(t) * rows + r] = static_cast<float>(acc);
    }
  }
}

void gemm_split_nvfp4_f16_ref(const uint8_t* w_qs, const uint8_t* w_scales, const uint16_t* x_f16, float* y,
                              uint32_t rows, uint32_t cols, uint32_t n_tok) noexcept {
  const uint32_t nb32 = cols / 32u;
  for (uint32_t t = 0; t < n_tok; ++t) {
    const uint16_t* xt = x_f16 + static_cast<size_t>(t) * cols;
    for (uint32_t r = 0; r < rows; ++r) {
      const uint8_t* qr = w_qs + static_cast<size_t>(r) * (cols / 2u);
      const uint8_t* sr = w_scales + static_cast<size_t>(r) * (cols / 16u);
      double acc = 0.0;
      for (uint32_t b = 0; b < nb32; ++b) {
        for (int sb = 0; sb < 2; ++sb) {
          const float sc = ue4m3_half_to_f32(sr[b * 2u + sb]);
          for (int i = 0; i < 8; ++i) {
            const uint8_t q = qr[b * 16u + sb * 8 + i];
            const float w0 = sc * static_cast<float>(e2m1_doubled(q & 0x0F));
            const float w1 = sc * static_cast<float>(e2m1_doubled(q >> 4));
            acc += static_cast<double>(w0) * static_cast<double>(fp16_bits_to_f32(xt[b * 32u + sb * 16 + i]));
            acc += static_cast<double>(w1) * static_cast<double>(fp16_bits_to_f32(xt[b * 32u + sb * 16 + 8 + i]));
          }
        }
      }
      y[static_cast<size_t>(t) * rows + r] = static_cast<float>(acc);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA Launchers
// ---------------------------------------------------------------------------

int launch_gemm_split_q8_0_imma(const int8_t* d_w_q, const uint16_t* d_w_d, const BlockQ8_1* d_x,
                                float* d_y, uint32_t rows, uint32_t cols, uint32_t n_tok,
                                void* stream) noexcept {
  if (!d_w_q || !d_w_d || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 32u) != 0 || n_tok == 0 ||
      ((reinterpret_cast<uintptr_t>(d_w_q) & 15u) != 0u)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid((n_tok + 63u) / 64u, (rows + 127u) / 128u);
  gemm_split_q8_0_imma_sm86_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_w_q, d_w_d, d_x, d_y, rows, cols / 32u, n_tok);
  return static_cast<int>(cudaGetLastError());
}

int launch_gemm_bf16_hmma(const uint16_t* d_w_bf16, const uint16_t* d_x_bf16, float* d_y,
                          uint32_t rows, uint32_t cols, uint32_t n_tok,
                          void* stream) noexcept {
  if (!d_w_bf16 || !d_x_bf16 || !d_y || rows == 0 || cols == 0 || (cols % 16u) != 0 || n_tok == 0 ||
      ((reinterpret_cast<uintptr_t>(d_w_bf16) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_x_bf16) & 15u) != 0u)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid((n_tok + 63u) / 64u, (rows + 127u) / 128u);
  gemm_bf16_hmma_sm86_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_w_bf16, d_x_bf16, d_y, rows, cols, n_tok);
  return static_cast<int>(cudaGetLastError());
}

int launch_gemm_split_nvfp4_hmma(const uint8_t* d_w_qs, const uint8_t* d_w_scales, const uint16_t* d_x_f16,
                                 float* d_y, uint32_t rows, uint32_t cols, uint32_t n_tok,
                                 void* stream) noexcept {
  if (!d_w_qs || !d_w_scales || !d_x_f16 || !d_y || rows == 0 || cols == 0 || (cols % 64u) != 0 || n_tok == 0 ||
      ((reinterpret_cast<uintptr_t>(d_w_qs) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_w_scales) & 1u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_x_f16) & 15u) != 0u)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid((n_tok + 63u) / 64u, (rows + 127u) / 128u);
  gemm_split_nvfp4_hmma_sm86_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_w_qs, d_w_scales, d_x_f16, d_y, rows, cols, n_tok);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
