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

// 2D L2-cache-friendly swizzled CTA coordinates (GROUP_M M-tiles traverse all N-tiles together).
__device__ __forceinline__ void swizzle_cta_2d(uint32_t grid_n, uint32_t grid_m,
                                               uint32_t& bx_n, uint32_t& by_m) {
  constexpr uint32_t kGroupM = 8u;
  const uint32_t bid = blockIdx.x + blockIdx.y * gridDim.x;
  const uint32_t blocks_per_grp = kGroupM * grid_n;
  const uint32_t grp = bid / blocks_per_grp;
  const uint32_t rem = bid - grp * blocks_per_grp;
  const uint32_t gm_base = grp * kGroupM;
  const uint32_t gm_size = (gm_base + kGroupM <= grid_m) ? kGroupM : (grid_m - gm_base);
  bx_n = rem / gm_size;
  by_m = gm_base + (rem - bx_n * gm_size);
}

// ---------------------------------------------------------------------------
// 1. Ampere sm_80+ 3-Stage Single-Barrier cp.async.cg 16B + XOR-Swizzled SMEM + ldmatrix.x4 + IMMA.16832
//    Fused Per-Row / Per-Token INT8 G=K Prefill GEMM:
//      BM = 128, BN = 128 (or 64), BK = 64, 48.0 KiB (BN=128) / 36.0 KiB (BN=64) SMEM (2 CTAs/SM), GROUP_M = 8.
//    Pure INT32 Tensor Core accumulation across all K -> single sw[r] * sx[c] epilogue!
// ---------------------------------------------------------------------------

template <uint32_t BN>
__global__ void __launch_bounds__(256, 2) gemm_int8_imma_gk_sm86_kernel(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ sw,
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ sx,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t n_tok) {
#if __CUDA_ARCH__ >= 800
  static_assert(BN == 128u || BN == 64u, "BN must be 64 or 128");
  constexpr uint32_t kBM = 128u;
  constexpr uint32_t kBK = 64u;
  constexpr uint32_t kWnWarps = (BN == 128u) ? 4u : 2u;
  constexpr uint32_t kWmWarps = 8u / kWnWarps;          // 2 (64 rows = 4 MT) or 4 (32 rows = 2 MT)
  constexpr uint32_t kMT = (kBM / kWmWarps) / 16u;      // 4 or 2
  constexpr uint32_t kNT = (BN / kWnWarps) / 8u;        // 4

  const uint32_t grid_n = (n_tok + BN - 1u) / BN;
  const uint32_t grid_m = (rows + kBM - 1u) / kBM;
  uint32_t bx_n = 0u, by_m = 0u;
  swizzle_cta_2d(grid_n, grid_m, bx_n, by_m);
  const uint32_t m0 = by_m * kBM;
  const uint32_t n0 = bx_n * BN;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = (kWnWarps == 4u) ? (warp >> 2) : (warp >> 1);
  const uint32_t wn = warp & (kWnWarps - 1u);
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  // 3-stage single-barrier XOR-swizzled SMEM: 3*(128*64 + BN*64) = 48.0 KiB (BN=128) or 36.0 KiB (BN=64) -> 2 CTAs/SM!
  __shared__ alignas(16) int8_t s_w[3][kBM][kBK];
  __shared__ alignas(16) int8_t s_x[3][BN][kBK];

  const uint32_t c16 = (tid & 3u) << 4;  // 0, 16, 32, 48
  const uint32_t r_base_ld = tid >> 2;   // 0..63
  const uint32_t n_steps = cols >> 6;    // cols / 64

  auto issue_stage = [&](uint32_t ks, int buf) {
    const uint32_t k_off = ks * kBK + c16;
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
      const uint32_t r = p * 64u + r_base_ld;
      const uint32_t swz = c16 ^ ((r & 3u) << 4);
      const uint32_t gm = m0 + r;
      const bool ok_w = gm < rows;
      cp_async16z(&s_w[buf][r][swz], w_i8 + static_cast<size_t>(ok_w ? gm : 0u) * cols + k_off, ok_w);
      if constexpr (BN == 128u) {
        const uint32_t gn = n0 + r;
        const bool ok_x = gn < n_tok;
        cp_async16z(&s_x[buf][r][swz], x_i8 + static_cast<size_t>(ok_x ? gn : 0u) * cols + k_off, ok_x);
      }
    }
    if constexpr (BN == 64u) {
      const uint32_t swz = c16 ^ ((r_base_ld & 3u) << 4);
      const uint32_t gn = n0 + r_base_ld;
      const bool ok_x = gn < n_tok;
      cp_async16z(&s_x[buf][r_base_ld][swz], x_i8 + static_cast<size_t>(ok_x ? gn : 0u) * cols + k_off, ok_x);
    }
    cp_async_commit();
  };

  int acc[kMT][kNT][4];
  #pragma unroll
  for (uint32_t m = 0u; m < kMT; ++m)
    #pragma unroll
    for (uint32_t n = 0u; n < kNT; ++n) {
      acc[m][n][0] = 0; acc[m][n][1] = 0; acc[m][n][2] = 0; acc[m][n][3] = 0;
    }

  if (n_steps == 0u) return;
  issue_stage(0u, 0);
  if (n_steps > 1u) issue_stage(1u, 1);

  const uint32_t rm_warp = wm * (kMT * 16u);
  const uint32_t cn_warp = wn * 32u;

  for (uint32_t ks = 0u; ks < n_steps; ++ks) {
    const int cur = static_cast<int>(ks % 3u);
    if (ks + 1u < n_steps) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (uint32_t sb = 0u; sb < 2u; ++sb) {
      const uint32_t k_sub = sb * 32u;
      uint32_t a[kMT][4];
      #pragma unroll
      for (uint32_t mt = 0u; mt < kMT; ++mt) {
        const uint32_t r = rm_warp + mt * 16u + (lane & 15u);
        const uint32_t col = k_sub + ((lane >> 4) << 4);
        ldmatrix_x4(a[mt], &s_w[cur][r][col ^ ((r & 3u) << 4)]);
      }
      #pragma unroll
      for (uint32_t nt = 0u; nt < kNT; nt += 2u) {
        uint32_t b_pair[4];
        const uint32_t c = cn_warp + nt * 8u + (lane & 15u);
        const uint32_t col = k_sub + ((lane >> 4) << 4);
        ldmatrix_x4(b_pair, &s_x[cur][c][col ^ ((c & 3u) << 4)]);
        const uint32_t b0[2] = {b_pair[0], b_pair[2]};
        const uint32_t b1[2] = {b_pair[1], b_pair[3]};
        #pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
          mma_s8_m16n8k32(acc[mt][nt], a[mt], b0, acc[mt][nt]);
          mma_s8_m16n8k32(acc[mt][nt + 1u], a[mt], b1, acc[mt][nt + 1u]);
        }
      }
    }

    if (ks + 2u < n_steps) issue_stage(ks + 2u, static_cast<int>((ks + 2u) % 3u));
  }

  // Epilogue: apply per-row sw[r] and per-token sx[c] once!
  float sx_v[kNT][2];
  #pragma unroll
  for (uint32_t nt = 0u; nt < kNT; ++nt) {
    const uint32_t c0 = n0 + cn_warp + nt * 8u + 2u * t;
    sx_v[nt][0] = (c0 < n_tok) ? __ldg(sx + c0) : 0.0f;
    sx_v[nt][1] = (c0 + 1u < n_tok) ? __ldg(sx + c0 + 1u) : 0.0f;
  }

  #pragma unroll
  for (uint32_t mt = 0u; mt < kMT; ++mt) {
    const uint32_t r0 = m0 + rm_warp + mt * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const float sw0 = (r0 < rows) ? __ldg(sw + r0) : 0.0f;
    const float sw1 = (r1 < rows) ? __ldg(sw + r1) : 0.0f;
    #pragma unroll
    for (uint32_t nt = 0u; nt < kNT; ++nt) {
      const uint32_t c0 = n0 + cn_warp + nt * 8u + 2u * t;
      const uint32_t c1 = c0 + 1u;
      if (r0 < rows) {
        if (c0 < n_tok) y[static_cast<size_t>(c0) * rows + r0] = static_cast<float>(acc[mt][nt][0]) * (sw0 * sx_v[nt][0]);
        if (c1 < n_tok) y[static_cast<size_t>(c1) * rows + r0] = static_cast<float>(acc[mt][nt][1]) * (sw0 * sx_v[nt][1]);
      }
      if (r1 < rows) {
        if (c0 < n_tok) y[static_cast<size_t>(c0) * rows + r1] = static_cast<float>(acc[mt][nt][2]) * (sw1 * sx_v[nt][0]);
        if (c1 < n_tok) y[static_cast<size_t>(c1) * rows + r1] = static_cast<float>(acc[mt][nt][3]) * (sw1 * sx_v[nt][1]);
      }
    }
  }
#else
  (void)w_i8; (void)sw; (void)x_i8; (void)sx; (void)y; (void)rows; (void)cols; (void)n_tok;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// 2. Ampere sm_80+ 3-Stage Single-Barrier cp.async.cg 16B + kStride=48 SMEM + ldmatrix + IMMA.16832
//    SplitQ8_0 Prefill GEMM: BM = 128, BN = 64, BK = 32 (28.1 KiB SMEM -> 2+ CTAs/SM), GROUP_M = 8.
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
  const uint32_t grid_n = (n_tok + 63u) / 64u;
  const uint32_t grid_m = (rows + 127u) / 128u;
  uint32_t bx_n = 0u, by_m = 0u;
  swizzle_cta_2d(grid_n, grid_m, bx_n, by_m);
  const uint32_t m0 = by_m * 128u;
  const uint32_t n0 = bx_n * 64u;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp >> 1;      // 0..3 -> 32 rows (2x m16)
  const uint32_t wn = warp & 1u;      // 0..1 -> 32 cols (4x n8)
  const uint32_t g = lane >> 2;       // 0..7
  const uint32_t t = lane & 3u;       // 0..3

  // 3-stage ring buffer with 48B conflict-free stride (rows 0..7 -> 8 distinct banks for ldmatrix!).
  // Total static SMEM: 3*(128*48 + 64*48 + 128*2 + 64*2) = 28.1 KiB -> 2+ CTAs/SM, 100% async cp.async!
  constexpr uint32_t kStride = 48u;
  __shared__ alignas(16) int8_t s_w[3][128][kStride];
  __shared__ alignas(16) int8_t s_x[3][64][kStride];
  __shared__ alignas(4) uint16_t s_wd[3][128];
  __shared__ alignas(4) uint16_t s_xd[3][64];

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
      const float2 xf = __half22float2(*reinterpret_cast<const __half2*>(&s_xd[cur][cn + 2u * t]));

      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int dv[4];
        mma_s8_m16n8k32(dv, a[mi], bv, zero);
        acc[mi][ni][0] = fmaf(wd[mi][0] * xf.x, i2f_exact(dv[0]), acc[mi][ni][0]);
        acc[mi][ni][1] = fmaf(wd[mi][0] * xf.y, i2f_exact(dv[1]), acc[mi][ni][1]);
        acc[mi][ni][2] = fmaf(wd[mi][1] * xf.x, i2f_exact(dv[2]), acc[mi][ni][2]);
        acc[mi][ni][3] = fmaf(wd[mi][1] * xf.y, i2f_exact(dv[3]), acc[mi][ni][3]);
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
// 3. Ampere sm_80+ 3-Stage Single-Barrier cp.async.cg 16B + XOR-Swizzled SMEM + ldmatrix
//    BF16 HMMA.16816 Prefill GEMM: BM = 128, BN = 64, BK = 32 + GROUP_M = 8 L2 Swizzle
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
  const uint32_t grid_n = (n_tok + 63u) / 64u;
  const uint32_t grid_m = (rows + 127u) / 128u;
  uint32_t bx_n = 0u, by_m = 0u;
  swizzle_cta_2d(grid_n, grid_m, bx_n, by_m);
  const uint32_t m0 = by_m * 128u;
  const uint32_t n0 = bx_n * 64u;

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
// 4. Ampere sm_80+ 3-Stage Single-Barrier BK=64 cp.async.cg 16B + XOR-Swizzled s_x + Joint 2-Row E2M1 HMMA.16816
//    Split-NVFP4 Prefill GEMM: BM = 128, BN = 64, BK = 64 (4x 16-elem sub-blocks/stage, 1 barrier/stage!)
//    Total SMEM: 3*(128*32 + 128*4 + 64*64*2) = 38.4 KiB -> 2 CTAs/SM, 0 bank conflicts!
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
  const uint32_t grid_n = (n_tok + 63u) / 64u;
  const uint32_t grid_m = (rows + 127u) / 128u;
  uint32_t bx_n = 0u, by_m = 0u;
  swizzle_cta_2d(grid_n, grid_m, bx_n, by_m);
  const uint32_t m0 = by_m * 128u;
  const uint32_t n0 = bx_n * 64u;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp >> 1;      // 0..3 -> 32 rows
  const uint32_t wn = warp & 1u;      // 0..1 -> 32 cols
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  // 3-stage single-barrier SMEM: 3*(128*32 + 128*4 + 64*64*2) = 38.4 KiB -> 2 CTAs/SM, HALF barriers!
  __shared__ alignas(16) uint8_t s_wq[3][128][32];
  __shared__ alignas(4) uint8_t s_ws[3][128][4];
  __shared__ alignas(16) uint16_t s_x[3][64][64];

  const uint32_t nb64 = cols >> 6;
  const uint32_t nb32 = cols >> 5;
  auto issue_stage = [&](uint32_t b64, int st) {
    // 256 threads load 128 rows x 32B (2x 16B cp.async.cg/row = 1/thread!).
    const uint32_t r = tid >> 1;
    const uint32_t h = tid & 1u;
    const uint32_t gr = m0 + r;
    const bool ok_w = gr < rows;
    cp_async16z(&s_wq[st][r][h * 16u],
                w_qs + (static_cast<size_t>(ok_w ? gr : 0u) * nb32 + b64 * 2u + h) * 16u,
                ok_w);
    if (h == 0u) {
      if (ok_w) {
        const uint32_t sc4 = *reinterpret_cast<const uint32_t*>(
            w_scales + (static_cast<size_t>(gr) * nb32 + b64 * 2u) * 2u);
        *reinterpret_cast<uint32_t*>(&s_ws[st][r][0]) = sc4;
      } else {
        *reinterpret_cast<uint32_t*>(&s_ws[st][r][0]) = 0u;
      }
    }
    // 256 threads x 2 passes = 512 x 16B = 64 tokens x 64 FP16 (XOR-swizzled 16B chunks!).
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
      const uint32_t idx = tid + p * 256u;
      const uint32_t c = idx >> 3;           // 0..63
      const uint32_t chunk8 = idx & 7u;      // 0..7 (8 FP16 = 16B)
      const uint32_t swz = chunk8 ^ (c & 7u);
      const uint32_t gc = n0 + c;
      const bool ok_x = gc < n_tok;
      cp_async16z(&s_x[st][c][swz * 8u],
                  x_f16 + static_cast<size_t>(ok_x ? gc : 0u) * cols + b64 * 64u + chunk8 * 8u,
                  ok_x);
    }
    cp_async_commit();
  };

  if (nb64 == 0u) return;
  issue_stage(0u, 0);
  if (nb64 > 1u) issue_stage(1u, 1);

  float acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
    }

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

  for (uint32_t b64 = 0u; b64 < nb64; ++b64) {
    const int cur = static_cast<int>(b64 % 3u);
    if (b64 + 1u < nb64) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();

    #pragma unroll
    for (uint32_t sb = 0u; sb < 4u; ++sb) {
      uint32_t a[2][4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint32_t rm = r_base + static_cast<uint32_t>(mi) * 16u;
        decode_nvfp4_two_rows(cur, rm + g, sb, a[mi]);
      }

      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const uint32_t cc = c_base + static_cast<uint32_t>(ni) * 8u + (lane & 7u);
        const uint32_t chunk8 = (sb << 1) | ((lane >> 3) & 1u);
        const uint32_t swz = chunk8 ^ (cc & 7u);
        uint32_t bv[2];
        ldmatrix_x2(bv, &s_x[cur][cc][swz * 8u]);
        mma_f16_m16n8k16(acc[0][ni], a[0], bv, acc[0][ni]);
        mma_f16_m16n8k16(acc[1][ni], a[1], bv, acc[1][ni]);
      }
    }

    if (b64 + 2u < nb64) issue_stage(b64 + 2u, static_cast<int>((b64 + 2u) % 3u));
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

void gemm_int8_gk_ref(const int8_t* w_i8, const float* sw, const int8_t* x_i8, const float* sx,
                      float* y, uint32_t rows, uint32_t cols, uint32_t n_tok) noexcept {
  for (uint32_t t = 0; t < n_tok; ++t) {
    const int8_t* xt = x_i8 + static_cast<size_t>(t) * cols;
    const float xsc = sx[t];
    for (uint32_t r = 0; r < rows; ++r) {
      const int8_t* wr = w_i8 + static_cast<size_t>(r) * cols;
      int64_t acc = 0;
      for (uint32_t k = 0; k < cols; ++k) {
        acc += static_cast<int64_t>(wr[k]) * static_cast<int64_t>(xt[k]);
      }
      y[static_cast<size_t>(t) * rows + r] = static_cast<float>(acc) * (sw[r] * xsc);
    }
  }
}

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

int launch_gemm_int8_imma_gk(const int8_t* d_w_i8, const float* d_sw,
                             const int8_t* d_x_i8, const float* d_sx,
                             float* d_y, uint32_t rows, uint32_t cols, uint32_t n_tok,
                             void* stream) noexcept {
  if (!d_w_i8 || !d_sw || !d_x_i8 || !d_sx || !d_y || rows == 0 || cols == 0 || (cols % 64u) != 0 || n_tok == 0 ||
      ((reinterpret_cast<uintptr_t>(d_w_i8) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_x_i8) & 15u) != 0u)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (n_tok >= 128u) {
    const dim3 grid((n_tok + 127u) / 128u, (rows + 127u) / 128u);
    gemm_int8_imma_gk_sm86_kernel<128u><<<grid, 256, 0, s>>>(d_w_i8, d_sw, d_x_i8, d_sx, d_y, rows, cols, n_tok);
  } else {
    const dim3 grid((n_tok + 63u) / 64u, (rows + 127u) / 128u);
    gemm_int8_imma_gk_sm86_kernel<64u><<<grid, 256, 0, s>>>(d_w_i8, d_sw, d_x_i8, d_sx, d_y, rows, cols, n_tok);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_gemm_split_q8_0_imma(const int8_t* d_w_q, const uint16_t* d_w_d, const BlockQ8_1* d_x,
                                float* d_y, uint32_t rows, uint32_t cols, uint32_t n_tok,
                                void* stream) noexcept {
  if (!d_w_q || !d_w_d || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 32u) != 0 || n_tok == 0 ||
      ((reinterpret_cast<uintptr_t>(d_w_q) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_x) & 3u) != 0u)) {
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
      ((reinterpret_cast<uintptr_t>(d_w_scales) & 3u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_x_f16) & 15u) != 0u)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid((n_tok + 63u) / 64u, (rows + 127u) / 128u);
  gemm_split_nvfp4_hmma_sm86_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_w_qs, d_w_scales, d_x_f16, d_y, rows, cols, n_tok);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
