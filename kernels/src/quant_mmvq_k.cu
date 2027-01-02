// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/quant_mmvq.hpp"
#include "internal/sm86_primitives.cuh"

#include <atomic>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

using namespace sm86;

// Unpack Q4_K / Q5_K 6-bit scale & min for sub-block j in [0..7].
__host__ __device__ __forceinline__ void unpack_qk_sc_min(const uint8_t scales[12], int j,
                                                          uint8_t& sc, uint8_t& m) {
  if (j < 4) {
    sc = scales[j] & 63u;
    m = scales[j + 4] & 63u;
  } else {
    sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
    m = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
  }
}

// Unpack Q3_K 6-bit signed scale (-32 bias) for sub-block idx in [0..15].
__host__ __device__ __forceinline__ int8_t unpack_q3k_sc(const uint8_t scales[12], int idx) {
  uint32_t lo4 = 0u, hi2 = 0u;
  if (idx < 8) {
    lo4 = scales[idx] & 0x0Fu;
    hi2 = (scales[8 + (idx & 3)] >> (2 * (idx >> 2))) & 0x03u;
  } else {
    const int k = idx - 8;
    lo4 = scales[k] >> 4;
    hi2 = (scales[8 + (k & 3)] >> (4 + 2 * (k >> 2))) & 0x03u;
  }
  return static_cast<int8_t>(static_cast<int>(lo4 | (hi2 << 4)) - 32);
}

// ---------------------------------------------------------------------------
// 1. Q8_0 (34B) x Q8_1 Multi-Column Batch-Invariant dp4a MMVQ (with L2 prefetch & multi-row hoist)
// ---------------------------------------------------------------------------

template <int NCOLS, int ROWS_PER_WARP>
__global__ void __launch_bounds__(128) mmvq_q8_0_q8_1_kernel(
    const BlockQ8_0* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nb,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row0 = (blockIdx.x * 4u + warp) * ROWS_PER_WARP;
  if (row0 >= rows) return;

  // 4 lanes per 32-elem block (8 weights/lane = 2 dp4a); 8 blocks per warp step.
  const int b_lane = lane >> 2;
  const int q_lane = (lane & 3) * 8;

  float acc[ROWS_PER_WARP][NCOLS];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r)
    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[r][c] = 0.0f;

  for (uint32_t b0 = static_cast<uint32_t>(b_lane); b0 < nb; b0 += 8u) {
    // Hoist activation words across all ROWS_PER_WARP rows.
    int ax0[NCOLS], ax1[NCOLS];
    float xd[NCOLS];
    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
      if (static_cast<uint32_t>(c) < active_cols) {
        const BlockQ8_1* xb = x + static_cast<size_t>(c) * nb + b0;
        const uint8_t* xp = reinterpret_cast<const uint8_t*>(xb->qs) + q_lane;
        ax0[c] = static_cast<int>(*reinterpret_cast<const uint32_t*>(xp));
        ax1[c] = static_cast<int>(*reinterpret_cast<const uint32_t*>(xp + 4));
        xd[c] = fp16_bits_to_f32(xb->d);
      } else {
        ax0[c] = 0; ax1[c] = 0; xd[c] = 0.0f;
      }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      const uint32_t row = row0 + r;
      if (row < rows) {
        const BlockQ8_0* wb = w + static_cast<size_t>(row) * nb + b0;
        if (b0 + 16u < nb && (lane & 3) == 0) prefetch_l2(wb + 16);
        const float wd = fp16_bits_to_f32(wb->d);
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(wb->qs) + q_lane;
        const int w0 = static_cast<int>(load_u32_a2(wp));
        const int w1 = static_cast<int>(load_u32_a2(wp + 4));
        #pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
          const int s = dp4a_s8(w1, ax1[c], dp4a_s8(w0, ax0[c], 0));
          acc[r][c] += wd * xd[c] * i2f_exact(s);
        }
      }
    }
  }

  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const uint32_t row = row0 + r;
    if (row < rows) {
      #pragma unroll
      for (int c = 0; c < NCOLS; ++c) {
        const float total = warp_sum(acc[r][c]);
        if (lane == 0 && static_cast<uint32_t>(c) < active_cols) {
          y[static_cast<size_t>(c) * rows + row] = total;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 1b. 16B-Aligned Double-Buffered cp.async.cg Q8_0 x Q8_1 MMVQ (cols % 256 == 0)
//     32 blocks = 1088 B = 68 x 16B (exact 16B multiple); 1 lane = 1 block (32 weights = 8 dp4a)
//     Per-warp independent double-buffer (8.6 KiB SMEM -> high occupancy, zero __syncthreads()!)
// ---------------------------------------------------------------------------

template <int NCOLS, int ROWS_PER_WARP, int WARPS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, (WARPS_PER_CTA == 2) ? 8 : 4) mmvq_q8_0_q8_1_cpasync_kernel(
    const BlockQ8_0* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nb,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row0 = (blockIdx.x * static_cast<uint32_t>(WARPS_PER_CTA) + warp) * ROWS_PER_WARP;
  if (row0 >= rows) return;

  // 32 BlockQ8_0 = 1088 B (68 x 16B); +16B pad guarantees safe aligned 32-bit reads on tail blocks.
  constexpr uint32_t kStageStride = 1104u;
  __shared__ alignas(16) uint8_t s_w[WARPS_PER_CTA][2][kStageStride];

  const uint32_t nstages = (nb + 31u) >> 5;
  const size_t row_bytes = static_cast<size_t>(nb) * 34u;
  const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w);
  const bool even_lane = (lane & 1u) == 0u;

  float acc[ROWS_PER_WARP][NCOLS];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r)
    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[r][c] = 0.0f;

  // Stage activations once per K-stage, double-buffering weights via 16B cp.async.cg across stages/rows.
  const uint32_t total_steps = nstages * static_cast<uint32_t>(ROWS_PER_WARP);
  auto issue_step = [&](uint32_t step) {
    const uint32_t stg = step / static_cast<uint32_t>(ROWS_PER_WARP);
    const uint32_t r = step - stg * static_cast<uint32_t>(ROWS_PER_WARP);
    const uint32_t row = row0 + r;
    uint8_t* dst = &s_w[warp][step & 1u][0];
    if (row < rows) {
      const uint32_t b0 = stg << 5;
      const uint32_t nb_stg = (nb - b0 < 32u) ? (nb - b0) : 32u;
      const uint32_t nvec = (nb_stg * 34u) >> 4;  // nb % 8 == 0 => nb_stg * 34 is exact mult of 16B!
      const uint8_t* src = w_base + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(b0) * 34u;
      for (uint32_t i = lane; i < nvec; i += 32u) {
        cp_async16(dst + (i << 4), src + (i << 4));
      }
    }
    cp_async_commit();
  };

  if (total_steps == 0u) return;
  issue_step(0u);

  uint4 av0[NCOLS], av1[NCOLS];
  float xd[NCOLS];

  for (uint32_t stg = 0u; stg < nstages; ++stg) {
    const uint32_t b0 = stg << 5;
    const uint32_t nb_stg = (nb - b0 < 32u) ? (nb - b0) : 32u;
    const uint32_t b = b0 + lane;
    const bool lane_ok = lane < nb_stg;

    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
      const bool col_ok = (NCOLS == 1) ? true : (static_cast<uint32_t>(c) < active_cols);
      if (lane_ok && col_ok) {
        const BlockQ8_1* xb = x + static_cast<size_t>(c) * nb + b;
        av0[c] = load_u32x4_a4(xb->qs);
        av1[c] = load_u32x4_a4(xb->qs + 16);
        xd[c] = fp16_bits_to_f32(__ldg(&xb->d));
      } else {
        av0[c] = make_uint4(0u, 0u, 0u, 0u);
        av1[c] = make_uint4(0u, 0u, 0u, 0u);
        xd[c] = 0.0f;
      }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      const uint32_t step = stg * static_cast<uint32_t>(ROWS_PER_WARP) + static_cast<uint32_t>(r);
      if (step + 1u < total_steps) {
        issue_step(step + 1u);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncwarp();

      const uint32_t row = row0 + static_cast<uint32_t>(r);
      if (row < rows && lane_ok) {
        const uint8_t* blk = &s_w[warp][step & 1u][0] + lane * 34u;
        const float wd = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
        int wq[8];
        if (even_lane) {
          // Even lane: blk is 4B-aligned; blk[0..1]=d, blk[2..33]=qs[0..31].
          const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk);
          uint32_t prev = p32[0];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t next = p32[j + 1];
            wq[j] = static_cast<int>(__funnelshift_r(prev, next, 16));
            prev = next;
          }
        } else {
          // Odd lane: blk + 2 is 4B-aligned; qs[0..31] is contiguous 8 x uint32!
          const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk + 2);
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            wq[j] = static_cast<int>(p32[j]);
          }
        }
        #pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
          if (NCOLS == 1 || static_cast<uint32_t>(c) < active_cols) {
            int s = dp4a_s8(wq[0], static_cast<int>(av0[c].x), 0);
            s = dp4a_s8(wq[1], static_cast<int>(av0[c].y), s);
            s = dp4a_s8(wq[2], static_cast<int>(av0[c].z), s);
            s = dp4a_s8(wq[3], static_cast<int>(av0[c].w), s);
            s = dp4a_s8(wq[4], static_cast<int>(av1[c].x), s);
            s = dp4a_s8(wq[5], static_cast<int>(av1[c].y), s);
            s = dp4a_s8(wq[6], static_cast<int>(av1[c].z), s);
            s = dp4a_s8(wq[7], static_cast<int>(av1[c].w), s);
            acc[r][c] = fmaf(wd * xd[c], i2f_exact(s), acc[r][c]);
          }
        }
      }
      __syncwarp();
    }
  }

  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const uint32_t row = row0 + static_cast<uint32_t>(r);
    if (row < rows) {
      #pragma unroll
      for (int c = 0; c < NCOLS; ++c) {
        const float total = warp_sum(acc[r][c]);
        if (lane == 0u && (NCOLS == 1 || static_cast<uint32_t>(c) < active_cols)) {
          y[static_cast<size_t>(c) * rows + row] = total;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2. 16B-Aligned SplitQ8_0 x Q8_1 (2x uint4 = 32 weights/lane -> 1024B/warp, 1 scale load/block!)
// ---------------------------------------------------------------------------

template <int NCOLS, int ROWS_PER_WARP, int WARPS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, (WARPS_PER_CTA == 2) ? 8 : ((NCOLS <= 4) ? 4 : 2))
mmvq_split_q8_0_q8_1_kernel(
    const int8_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_d,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nb,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row0 = (blockIdx.x * static_cast<uint32_t>(WARPS_PER_CTA) + warp) * ROWS_PER_WARP;
  if (row0 >= rows) return;

  // 1 lane = 1 full 32-element block (2x uint4 = 32B/lane -> 1024B/warp step, 1 w_d + 1 xd + 1 i2f_exact/block!).
  float acc[ROWS_PER_WARP][NCOLS];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r)
    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[r][c] = 0.0f;

  #pragma unroll 2
  for (uint32_t b = static_cast<uint32_t>(lane); b < nb; b += 32u) {
    uint4 av0[NCOLS], av1[NCOLS];
    float xd[NCOLS];
    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
      if (static_cast<uint32_t>(c) < active_cols) {
        const BlockQ8_1* xb = x + static_cast<size_t>(c) * nb + b;
        av0[c] = load_u32x4_a4(xb->qs);
        av1[c] = load_u32x4_a4(xb->qs + 16);
        xd[c] = fp16_bits_to_f32(xb->d);
      } else {
        av0[c] = make_uint4(0u, 0u, 0u, 0u);
        av1[c] = make_uint4(0u, 0u, 0u, 0u);
        xd[c] = 0.0f;
      }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      const uint32_t row = row0 + r;
      if (row < rows) {
        const uint4* w_ptr = reinterpret_cast<const uint4*>(w_q + static_cast<size_t>(row) * (nb * 32u)) + (b << 1);
        const uint4 wv0 = __ldg(w_ptr);
        const uint4 wv1 = __ldg(w_ptr + 1);
        const float wd = fp16_bits_to_f32(__ldg(w_d + static_cast<size_t>(row) * nb + b));
        #pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
          int s = dp4a_s8(static_cast<int>(wv0.x), static_cast<int>(av0[c].x), 0);
          s = dp4a_s8(static_cast<int>(wv0.y), static_cast<int>(av0[c].y), s);
          s = dp4a_s8(static_cast<int>(wv0.z), static_cast<int>(av0[c].z), s);
          s = dp4a_s8(static_cast<int>(wv0.w), static_cast<int>(av0[c].w), s);
          s = dp4a_s8(static_cast<int>(wv1.x), static_cast<int>(av1[c].x), s);
          s = dp4a_s8(static_cast<int>(wv1.y), static_cast<int>(av1[c].y), s);
          s = dp4a_s8(static_cast<int>(wv1.z), static_cast<int>(av1[c].z), s);
          s = dp4a_s8(static_cast<int>(wv1.w), static_cast<int>(av1[c].w), s);
          acc[r][c] = fmaf(wd * xd[c], i2f_exact(s), acc[r][c]);
        }
      }
    }
  }

  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const uint32_t row = row0 + r;
    if (row < rows) {
      #pragma unroll
      for (int c = 0; c < NCOLS; ++c) {
        const float total = warp_sum(acc[r][c]);
        if (lane == 0 && static_cast<uint32_t>(c) < active_cols) {
          y[static_cast<size_t>(c) * rows + row] = total;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Ampere sm_80+ 3-Stage Single-Barrier cp.async.cg 16B + Direct-L1 B-Frag IMMA.16832 (T = 1..8)
//    BM = 8 rows, KW = 4 (4 warps = 128 threads saturating all 4 SM warp schedulers!),
//    BK = 256 (8x 32 blocks/stage = 2 IMMA steps/warp/barrier -> only 16 barriers for K=4096!),
//    1 single cp.async.cg 16B/thread for w_q (zero loop, bypasses L1 -> L1 stays 100% pinned for x!),
//    Activations x load straight from L1 into IMMA b[0..1] registers (ZERO s_x SMEM, ZERO ldmatrix_x2!),
//    512 CTAs for 4096 rows (breaks 256-CTA 82-SM wave cliff!), 7.2 KiB static SMEM -> 12+ CTAs/SM,
//    100% deterministic zero-atomic 4-warp epilogue combine!
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128, 6) mmvq_split_q8_0_imma_sm86_kernel(
    const int8_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_d,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nb,
    uint32_t n_cols) {
#if __CUDA_ARCH__ >= 800
  const uint32_t row0 = blockIdx.x * 8u;
  if (row0 >= rows) return;
  const uint32_t tid = threadIdx.x;   // 0..127
  const uint32_t kw = tid >> 5;       // 0..3 (K-split: 2 blocks/warp inside BK=256)
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;       // 0..7
  const uint32_t t = lane & 3u;       // 0..3

  // Only weights staged in SMEM (7.2 KiB total -> L1 stays 100% clean for x!).
  __shared__ alignas(16) int8_t s_w[3][8][256];
  __shared__ alignas(4) uint16_t s_wd[3][8][8];
  __shared__ float s_red[3][8][8];

  const uint32_t n_tiles = (nb + 7u) >> 3;
  const uint32_t r_ld = tid >> 4;           // 0..7
  const uint32_t c16_idx = tid & 15u;       // 0..15 (16 x 16B = 256B/row)
  const uint32_t swz_w = (c16_idx ^ r_ld) << 4;
  const uint32_t sb_w = c16_idx >> 1;       // 0..7
  const uint32_t half16_w = (c16_idx & 1u) << 4;
  const uint32_t gr_w = row0 + r_ld;

  auto issue_tile = [&](uint32_t tile, int stage) {
    const uint32_t b0 = tile << 3;
    const uint32_t blk_w = b0 + sb_w;
    const bool valid_w = (gr_w < rows) && (blk_w < nb);
    const int8_t* w_src = w_q + (static_cast<size_t>(valid_w ? gr_w : 0u) * nb + (valid_w ? blk_w : 0u)) * 32u +
                          half16_w;
    cp_async16z(&s_w[stage][r_ld][swz_w], w_src, valid_w);
    if (half16_w == 0u) {
      s_wd[stage][sb_w][r_ld] = valid_w ? __ldg(w_d + static_cast<size_t>(gr_w) * nb + blk_w) : 0u;
    }
    cp_async_commit();
  };

  if (n_tiles == 0u) return;
  issue_tile(0u, 0);
  if (n_tiles > 1u) issue_tile(1u, 1);

  float acc0 = 0.0f, acc1 = 0.0f;
  const uint32_t rr = lane & 7u;
  const uint32_t a_sub = lane >> 4;
  const uint32_t c0 = 2u * t;
  const uint32_t c1 = c0 + 1u;
  const bool g_col_ok = g < n_cols;
  const bool c0_ok = c0 < n_cols;
  const bool c1_ok = c1 < n_cols;
  const BlockQ8_1* x_g_base = g_col_ok ? (x + static_cast<size_t>(g) * nb) : nullptr;
  const BlockQ8_1* x_c0_base = c0_ok ? (x + static_cast<size_t>(c0) * nb) : nullptr;
  const BlockQ8_1* x_c1_base = c1_ok ? (x + static_cast<size_t>(c1) * nb) : nullptr;
  const int zero[4] = {0, 0, 0, 0};

  for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
    const int cur = static_cast<int>(tile % 3u);
    if (tile + 1u < n_tiles) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();

    if (tile + 2u < n_tiles) {
      issue_tile(tile + 2u, static_cast<int>((tile + 2u) % 3u));
    }

    #pragma unroll
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
      const uint32_t sb = (kw << 1) | sub;
      const uint32_t col_a_swz = (((sb << 1) | a_sub) ^ rr) << 4;
      uint32_t a[4];
      ldmatrix_x4(a, &s_w[cur][rr][col_a_swz]);

      const uint32_t blk = (tile << 3) + sb;
      const bool blk_ok = blk < nb;
      uint32_t b[2] = {0u, 0u};
      if (g_col_ok && blk_ok) {
        const BlockQ8_1* xbp = x_g_base + blk;
        b[0] = __ldg(reinterpret_cast<const uint32_t*>(xbp->qs + (t << 2)));
        b[1] = __ldg(reinterpret_cast<const uint32_t*>(xbp->qs + 16u + (t << 2)));
      }

      int d_i32[4];
      mma_s8_m16n8k32(d_i32, a, b, zero);

      const float wd0 = fp16_bits_to_f32(s_wd[cur][sb][g]);
      const float xf0 = (c0_ok && blk_ok) ? fp16_bits_to_f32(__ldg(&x_c0_base[blk].d)) : 0.0f;
      const float xf1 = (c1_ok && blk_ok) ? fp16_bits_to_f32(__ldg(&x_c1_base[blk].d)) : 0.0f;

      acc0 = fmaf(wd0 * xf0, i2f_exact(d_i32[0]), acc0);
      acc1 = fmaf(wd0 * xf1, i2f_exact(d_i32[1]), acc1);
    }
  }

  // Deterministic 1-time zero-atomic epilogue reduction across KW=4 warps (fixed order!).
  if (kw > 0u) {
    const uint32_t slot = kw - 1u;
    s_red[slot][g][c0] = acc0;
    s_red[slot][g][c1] = acc1;
  }
  __syncthreads();

  if (kw == 0u) {
    const uint32_t gr0 = row0 + g;
    if (gr0 < rows && c0_ok) {
      y[static_cast<size_t>(c0) * rows + gr0] =
          ((acc0 + s_red[0][g][c0]) + s_red[1][g][c0]) + s_red[2][g][c0];
    }
    if (gr0 < rows && c1_ok) {
      y[static_cast<size_t>(c1) * rows + gr0] =
          ((acc1 + s_red[0][g][c1]) + s_red[1][g][c1]) + s_red[2][g][c1];
    }
  }
#else
  (void)w_q; (void)w_d; (void)x; (void)y; (void)rows; (void)nb; (void)n_cols;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// 4. Segmented Multi-Projection Q8_0 MMVQ (up to 8 projections in 1 launch)
// ---------------------------------------------------------------------------

struct SegDescDevice {
  const BlockQ8_0* w[8];
  float* y[8];
  uint32_t rows[8];
  uint32_t row_off[9];
  uint32_t num_jobs;
};

template <int NCOLS>
__global__ void __launch_bounds__(128) mmvq_q8_0_segmented_kernel(
    SegDescDevice desc,
    const BlockQ8_1* __restrict__ x,
    uint32_t nb,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t g_row = blockIdx.x * 4u + warp;
  if (g_row >= desc.row_off[desc.num_jobs]) return;

  uint32_t j = 0u;
  while (j + 1u < desc.num_jobs && g_row >= desc.row_off[j + 1u]) ++j;
  const uint32_t local_row = g_row - desc.row_off[j];
  const uint32_t j_rows = desc.rows[j];
  const BlockQ8_0* row_ptr = desc.w[j] + static_cast<size_t>(local_row) * nb;

  const int b_lane = lane >> 2;
  const int q_lane = (lane & 3) * 8;
  float acc[NCOLS];
  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

  for (uint32_t b = static_cast<uint32_t>(b_lane); b < nb; b += 8u) {
    const BlockQ8_0* wb = row_ptr + b;
    const float wd = fp16_bits_to_f32(wb->d);
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(wb->qs) + q_lane;
    const int w0 = static_cast<int>(load_u32_a2(wp));
    const int w1 = static_cast<int>(load_u32_a2(wp + 4));
    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
      if (static_cast<uint32_t>(c) < active_cols) {
        const BlockQ8_1* xb = x + static_cast<size_t>(c) * nb + b;
        const uint8_t* xp = reinterpret_cast<const uint8_t*>(xb->qs) + q_lane;
        const int a0 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xp));
        const int a1 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xp + 4));
        const int s = dp4a_s8(w1, a1, dp4a_s8(w0, a0, 0));
        acc[c] += wd * fp16_bits_to_f32(xb->d) * i2f_exact(s);
      }
    }
  }

  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) {
    const float total = warp_sum(acc[c]);
    if (lane == 0 && static_cast<uint32_t>(c) < active_cols) {
      desc.y[j][static_cast<size_t>(c) * j_rows + local_row] = total;
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Q4_0 x Q8_1 Multi-Col dp4a MMVQ (4 bytes = 8 weights per lane, 2 dp4a)
// ---------------------------------------------------------------------------

template <int NCOLS>
__global__ void __launch_bounds__(128) mmvq_q4_0_q8_1_kernel(
    const BlockQ4_0* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nb,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;

  // 4 lanes per BlockQ4_0 (each lane reads 4 packed bytes = 4 lo elems + 4 hi elems).
  const int b_lane = lane >> 2;
  const int sub = (lane & 3) * 4;
  const BlockQ4_0* row_ptr = w + static_cast<size_t>(row) * nb;

  float acc[NCOLS];
  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

  for (uint32_t b = static_cast<uint32_t>(b_lane); b < nb; b += 8u) {
    const BlockQ4_0* wb = row_ptr + b;
    if (b + 16u < nb && (lane & 3) == 0) prefetch_l2(wb + 16);
    const float wd = fp16_bits_to_f32(wb->d);
    const uint32_t qw = load_u32_a2(wb->qs + sub);
    int wlo, whi;
    q4_0_unpack8(qw, wlo, whi);

    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
      if (static_cast<uint32_t>(c) < active_cols) {
        const BlockQ8_1* xb = x + static_cast<size_t>(c) * nb + b;
        const int alo = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb->qs + sub));
        const int ahi = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb->qs + 16 + sub));
        const int s = dp4a_s8(whi, ahi, dp4a_s8(wlo, alo, 0));
        acc[c] += wd * fp16_bits_to_f32(xb->d) * i2f_exact(s);
      }
    }
  }

  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) {
    const float total = warp_sum(acc[c]);
    if (lane == 0 && static_cast<uint32_t>(c) < active_cols) {
      y[static_cast<size_t>(c) * rows + row] = total;
    }
  }
}

// ---------------------------------------------------------------------------
// 6. K-Quants x Q8_1 (Q4_K, Q5_K, Q6_K, Q3_K, Q2_K): 1 warp = 1 superblock (256 weights)
//    Coalesced 32-bit loads + __dp4a + exact block-sum min correction (0B smem!)
// ---------------------------------------------------------------------------

template <int NCOLS, int ROWS_PER_WARP, int WARPS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, (WARPS_PER_CTA == 2) ? 8 : 4) mmvq_q4_k_q8_1_kernel(
    const BlockQ4K* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nsb,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row0 = (blockIdx.x * static_cast<uint32_t>(WARPS_PER_CTA) + warp) * ROWS_PER_WARP;
  if (row0 >= rows) return;

  // 8 lanes per superblock (4 superblocks = 576B = 1024 weights per warp step!).
  // Single 16B uint4 header load (d+dmin+scales[12]=16B) + 16B uint4 qs load + multi-row x hoist!
  const uint32_t sb_lane = static_cast<uint32_t>(lane >> 3);  // 0..3
  const int l8 = lane & 7;
  const int grp = l8 >> 1;           // 0..3 (sub-blocks 2*grp and 2*grp+1)
  const int off = (l8 & 1) * 16;     // 0 or 16 (16-byte aligned inside 144B BlockQ4K!)
  const bool emit_min = (l8 & 1) == 0;
  const uint32_t nb = nsb * 8u;

  float acc[ROWS_PER_WARP][NCOLS];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r)
    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[r][c] = 0.0f;

  #pragma unroll 2
  for (uint32_t sb = sb_lane; sb < nsb; sb += 4u) {
    // Hoist Q8_1 activations across rows only when ROWS_PER_WARP > 1 (avoids reg pressure at NCOLS=8!).
    constexpr int kHoistCols = (ROWS_PER_WARP > 1) ? NCOLS : 1;
    [[maybe_unused]] uint4 a0_h[kHoistCols], a1_h[kHoistCols];
    [[maybe_unused]] float2 fds0_h[kHoistCols], fds1_h[kHoistCols];
    if constexpr (ROWS_PER_WARP > 1) {
      #pragma unroll
      for (int c = 0; c < NCOLS; ++c) {
        if (NCOLS == 1 || static_cast<uint32_t>(c) < active_cols) {
          const BlockQ8_1* xb0 = x + static_cast<size_t>(c) * nb + sb * 8u + static_cast<uint32_t>(2 * grp);
          const BlockQ8_1* xb1 = xb0 + 1;
          a0_h[c] = load_u32x4_a4(xb0->qs + off);
          a1_h[c] = load_u32x4_a4(xb1->qs + off);
          fds0_h[c] = __half22float2(__ldg(reinterpret_cast<const __half2*>(&xb0->d)));
          fds1_h[c] = __half22float2(__ldg(reinterpret_cast<const __half2*>(&xb1->d)));
        }
      }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      const uint32_t row = row0 + static_cast<uint32_t>(r);
      if (row < rows) {
        const BlockQ4K* blk = w + static_cast<size_t>(row) * nsb + sb;

        // Single 16-byte __ldg loads d (2B), dmin (2B), and scales[0..11] (12B) in 1 transaction!
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(blk));
        const uint4 qw4 = __ldg(reinterpret_cast<const uint4*>(blk->qs + grp * 32 + off));

        const float2 fdm = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
        const uint32_t sw0 = hdr.y;
        const uint32_t sw1 = hdr.z;
        const uint32_t sw2 = hdr.w;

        int sc0, m0, sc1, m1;
        if (grp < 2) {
          const int sh0 = grp * 16;
          sc0 = static_cast<int>((sw0 >> sh0) & 63u);
          sc1 = static_cast<int>((sw0 >> (sh0 + 8)) & 63u);
          m0 = static_cast<int>((sw1 >> sh0) & 63u);
          m1 = static_cast<int>((sw1 >> (sh0 + 8)) & 63u);
        } else {
          const int sh0 = (grp - 2) * 16;
          const uint32_t b0 = (sw2 >> sh0) & 0xFFu;
          const uint32_t b1 = (sw2 >> (sh0 + 8)) & 0xFFu;
          sc0 = static_cast<int>((b0 & 0x0Fu) | (((sw0 >> (sh0 + 6)) & 3u) << 4));
          m0 = static_cast<int>((b0 >> 4) | (((sw1 >> (sh0 + 6)) & 3u) << 4));
          sc1 = static_cast<int>((b1 & 0x0Fu) | (((sw0 >> (sh0 + 14)) & 3u) << 4));
          m1 = static_cast<int>((b1 >> 4) | (((sw1 >> (sh0 + 14)) & 3u) << 4));
        }

        const int qlo0 = static_cast<int>(qw4.x & 0x0F0F0F0Fu);
        const int qlo1 = static_cast<int>(qw4.y & 0x0F0F0F0Fu);
        const int qlo2 = static_cast<int>(qw4.z & 0x0F0F0F0Fu);
        const int qlo3 = static_cast<int>(qw4.w & 0x0F0F0F0Fu);
        const int qhi0 = static_cast<int>((qw4.x >> 4) & 0x0F0F0F0Fu);
        const int qhi1 = static_cast<int>((qw4.y >> 4) & 0x0F0F0F0Fu);
        const int qhi2 = static_cast<int>((qw4.z >> 4) & 0x0F0F0F0Fu);
        const int qhi3 = static_cast<int>((qw4.w >> 4) & 0x0F0F0F0Fu);

        const float d_sc0 = fdm.x * i2f_exact(sc0);
        const float d_sc1 = fdm.x * i2f_exact(sc1);
        const float dm_m0 = fdm.y * i2f_exact(m0);
        const float dm_m1 = fdm.y * i2f_exact(m1);

        #pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
          if (NCOLS == 1 || static_cast<uint32_t>(c) < active_cols) {
            uint4 a0, a1;
            float2 fds0, fds1;
            if constexpr (ROWS_PER_WARP > 1) {
              a0 = a0_h[c];
              a1 = a1_h[c];
              fds0 = fds0_h[c];
              fds1 = fds1_h[c];
            } else {
              const BlockQ8_1* xb0 = x + static_cast<size_t>(c) * nb + sb * 8u + static_cast<uint32_t>(2 * grp);
              const BlockQ8_1* xb1 = xb0 + 1;
              a0 = load_u32x4_a4(xb0->qs + off);
              a1 = load_u32x4_a4(xb1->qs + off);
              fds0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(&xb0->d)));
              fds1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(&xb1->d)));
            }
            int s0 = dp4a_s8(qlo0, static_cast<int>(a0.x), 0);
            s0 = dp4a_s8(qlo1, static_cast<int>(a0.y), s0);
            s0 = dp4a_s8(qlo2, static_cast<int>(a0.z), s0);
            s0 = dp4a_s8(qlo3, static_cast<int>(a0.w), s0);
            int s1 = dp4a_s8(qhi0, static_cast<int>(a1.x), 0);
            s1 = dp4a_s8(qhi1, static_cast<int>(a1.y), s1);
            s1 = dp4a_s8(qhi2, static_cast<int>(a1.z), s1);
            s1 = dp4a_s8(qhi3, static_cast<int>(a1.w), s1);
            float term = fmaf(d_sc0 * fds0.x, i2f_exact(s0),
                              (d_sc1 * fds1.x) * i2f_exact(s1));
            if (emit_min) {
              term -= fmaf(dm_m0, fds0.y, dm_m1 * fds1.y);
            }
            acc[r][c] += term;
          }
        }
      }
    }
  }

  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const uint32_t row = row0 + static_cast<uint32_t>(r);
    if (row < rows) {
      #pragma unroll
      for (int c = 0; c < NCOLS; ++c) {
        const float total = warp_sum(acc[r][c]);
        if (lane == 0 && (NCOLS == 1 || static_cast<uint32_t>(c) < active_cols)) {
          y[static_cast<size_t>(c) * rows + row] = total;
        }
      }
    }
  }
}

template <int NCOLS>
__global__ void __launch_bounds__(128) mmvq_q5_k_q8_1_kernel(
    const BlockQ5K* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nsb,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;

  const int grp = lane >> 3;        // 0..3
  const int off = (lane & 7) * 4;   // 0..28
  const uint32_t nb = nsb * 8u;
  const BlockQ5K* row_ptr = w + static_cast<size_t>(row) * nsb;

  float acc[NCOLS];
  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

  for (uint32_t sb = 0u; sb < nsb; ++sb) {
    const BlockQ5K* blk = row_ptr + sb;
    if (sb + 2u < nsb && lane == 0) prefetch_l2(blk + 2);
    const float d = fp16_bits_to_f32(blk->d);
    const float dmin = fp16_bits_to_f32(blk->dmin);
    uint8_t sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
    unpack_qk_sc_min(blk->scales, 2 * grp, sc0, m0);
    unpack_qk_sc_min(blk->scales, 2 * grp + 1, sc1, m1);

    const uint32_t qw = *reinterpret_cast<const uint32_t*>(blk->qs + grp * 32 + off);
    const uint32_t hw = *reinterpret_cast<const uint32_t*>(blk->qh + off);
    const int qlo = static_cast<int>((qw & 0x0F0F0F0Fu) | (((hw >> (2 * grp)) & 0x01010101u) << 4));
    const int qhi = static_cast<int>(((qw >> 4) & 0x0F0F0F0Fu) | (((hw >> (2 * grp + 1)) & 0x01010101u) << 4));

    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
      if (static_cast<uint32_t>(c) < active_cols) {
        const BlockQ8_1* xb0 = x + static_cast<size_t>(c) * nb + sb * 8u + static_cast<uint32_t>(2 * grp);
        const BlockQ8_1* xb1 = xb0 + 1;
        const int a0 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb0->qs + off));
        const int a1 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb1->qs + off));
        const int s0 = dp4a_s8(qlo, a0, 0);
        const int s1 = dp4a_s8(qhi, a1, 0);
        float term = d * (static_cast<float>(sc0) * fp16_bits_to_f32(xb0->d) * i2f_exact(s0) +
                          static_cast<float>(sc1) * fp16_bits_to_f32(xb1->d) * i2f_exact(s1));
        if ((lane & 7) == 0) {
          term -= dmin * (static_cast<float>(m0) * fp16_bits_to_f32(xb0->s) +
                          static_cast<float>(m1) * fp16_bits_to_f32(xb1->s));
        }
        acc[c] += term;
      }
    }
  }

  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) {
    const float total = warp_sum(acc[c]);
    if (lane == 0 && static_cast<uint32_t>(c) < active_cols) {
      y[static_cast<size_t>(c) * rows + row] = total;
    }
  }
}

template <int NCOLS>
__global__ void __launch_bounds__(128) mmvq_q6_k_q8_1_kernel(
    const BlockQ6K* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nsb,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;

  // 2 halves (n=0..1), 8 lanes per 32-elem sub-half (off = 0,4,..,28 -> 4 bytes = 4 weights x 4 quarters = 16 weights/lane?
  // With 16 lanes per half: half = lane >> 4 (0..1), pos = (lane & 15) * 2 (0..30), or cleaner:
  // 8 lanes cover 32 bytes (4 bytes/lane) -> lane >> 3 selects (half*2 + qpair) in 0..3 -> 8 weights per lane!
  const int h_idx = lane >> 4;       // 0 or 1 (128-elem half)
  const int q_sub = (lane >> 3) & 1; // 0: ql0 (elems 0..31 & 64..95), 1: ql1 (elems 32..63 & 96..127)
  const int off = (lane & 7) * 4;    // 0, 4, ..., 28
  const int is = off >> 4;           // 0 for off 0..12, 1 for off 16..28
  const uint32_t nb = nsb * 8u;
  const BlockQ6K* row_ptr = w + static_cast<size_t>(row) * nsb;

  float acc[NCOLS];
  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

  for (uint32_t sb = 0u; sb < nsb; ++sb) {
    const BlockQ6K* blk = row_ptr + sb;
    if (sb + 2u < nsb && lane == 0) prefetch_l2(blk + 2);
    const float d = fp16_bits_to_f32(blk->d);
    const uint32_t ql = load_u32_a2(blk->ql + h_idx * 64 + q_sub * 32 + off);
    const uint32_t qh = load_u32_a2(blk->qh + h_idx * 32 + off);
    const int sh_lo = q_sub * 2;
    const int sh_hi = 4 + q_sub * 2;

    // Pack 4 signed int8 weights for low-quarter and 4 for high-quarter (subtract 32 -> 0x20202020).
    const uint32_t u_lo = (ql & 0x0F0F0F0Fu) | (((qh >> sh_lo) & 0x03030303u) << 4);
    const uint32_t u_hi = ((ql >> 4) & 0x0F0F0F0Fu) | (((qh >> sh_hi) & 0x03030303u) << 4);
    // Exact per-byte subtract 32 (since values are in [0..63], (v - 32) as int8 == ((v ^ 0x20) | (-(v<32)&0xC0)) = v - 0x20 modulo byte):
    // Note: in byte range [0..63], subtracting 32 produces [-32..31]: if bit5 is 0 -> negative (0xE0..0xFF), if bit5 is 1 -> 0x00..0x1F.
    const uint32_t neg_lo = ((~u_lo) & 0x20202020u);
    const uint32_t neg_hi = ((~u_hi) & 0x20202020u);
    const int w_lo = static_cast<int>((u_lo & 0x1F1F1F1Fu) | (neg_lo * 7u));
    const int w_hi = static_cast<int>((u_hi & 0x1F1F1F1Fu) | (neg_hi * 7u));

    const float d_sc_lo = d * static_cast<float>(blk->scales[h_idx * 8 + q_sub * 2 + is]);
    const float d_sc_hi = d * static_cast<float>(blk->scales[h_idx * 8 + 4 + q_sub * 2 + is]);

    const uint32_t xb_lo_idx = sb * 8u + static_cast<uint32_t>(h_idx * 4 + q_sub);
    const uint32_t xb_hi_idx = xb_lo_idx + 2u;

    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
      if (static_cast<uint32_t>(c) < active_cols) {
        const BlockQ8_1* xb0 = x + static_cast<size_t>(c) * nb + xb_lo_idx;
        const BlockQ8_1* xb1 = x + static_cast<size_t>(c) * nb + xb_hi_idx;
        const int a0 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb0->qs + off));
        const int a1 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb1->qs + off));
        const int s0 = dp4a_s8(w_lo, a0, 0);
        const int s1 = dp4a_s8(w_hi, a1, 0);
        acc[c] = fmaf(d_sc_lo * fp16_bits_to_f32(xb0->d), i2f_exact(s0),
                      fmaf(d_sc_hi * fp16_bits_to_f32(xb1->d), i2f_exact(s1), acc[c]));
      }
    }
  }

  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) {
    const float total = warp_sum(acc[c]);
    if (lane == 0 && static_cast<uint32_t>(c) < active_cols) {
      y[static_cast<size_t>(c) * rows + row] = total;
    }
  }
}

template <int NCOLS>
__global__ void __launch_bounds__(128) mmvq_q3_k_q8_1_kernel(
    const BlockQ3K* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nsb,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;

  // 8 lanes per 32-elem block (4 bytes/lane); 4 groups of 2 blocks = 8 blocks of 32 = 256 elems.
  const int grp = lane >> 3;        // 0..3 -> n = grp >> 1 (0..1), j_pair = grp & 1 -> j = 2*j_pair + 0/1
  const int n_half = grp >> 1;      // 0 or 1
  const int j0 = (grp & 1) * 2;     // 0 or 2
  const int off = (lane & 7) * 4;   // 0..28
  const int is = off >> 4;          // 0 or 1
  const uint32_t nb = nsb * 8u;
  const BlockQ3K* row_ptr = w + static_cast<size_t>(row) * nsb;

  float acc[NCOLS];
  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

  for (uint32_t sb = 0u; sb < nsb; ++sb) {
    const BlockQ3K* blk = row_ptr + sb;
    const float d = fp16_bits_to_f32(blk->d);
    const uint32_t qw = load_u32_a2(blk->qs + n_half * 32 + off);
    const uint32_t hm = load_u32_a2(blk->hmask + off);

    auto pack_q3 = [&](int j) -> int {
      const uint32_t lo2 = (qw >> (2 * j)) & 0x03030303u;
      const uint32_t hbit = (hm >> (n_half * 4 + j)) & 0x01010101u;
      // q = lo2 - (hbit ? 0 : 4) => if hbit == 0, sign-extend bit2=1 -> 0xFC | lo2.
      const uint32_t neg = (~hbit) & 0x01010101u;
      return static_cast<int>(lo2 | (neg * 0xFCu));
    };

    const int w0 = pack_q3(j0);
    const int w1 = pack_q3(j0 + 1);
    const float d_sc0 = d * i2f_exact(static_cast<int>(unpack_q3k_sc(blk->scales, n_half * 8 + 2 * j0 + is)));
    const float d_sc1 = d * i2f_exact(static_cast<int>(unpack_q3k_sc(blk->scales, n_half * 8 + 2 * (j0 + 1) + is)));
    const uint32_t xb0_idx = sb * 8u + static_cast<uint32_t>(n_half * 4 + j0);

    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
      if (static_cast<uint32_t>(c) < active_cols) {
        const BlockQ8_1* xb0 = x + static_cast<size_t>(c) * nb + xb0_idx;
        const BlockQ8_1* xb1 = xb0 + 1;
        const int a0 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb0->qs + off));
        const int a1 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb1->qs + off));
        acc[c] = fmaf(d_sc0 * fp16_bits_to_f32(xb0->d), i2f_exact(dp4a_s8(w0, a0, 0)),
                      fmaf(d_sc1 * fp16_bits_to_f32(xb1->d), i2f_exact(dp4a_s8(w1, a1, 0)), acc[c]));
      }
    }
  }

  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) {
    const float total = warp_sum(acc[c]);
    if (lane == 0 && static_cast<uint32_t>(c) < active_cols) {
      y[static_cast<size_t>(c) * rows + row] = total;
    }
  }
}

template <int NCOLS>
__global__ void __launch_bounds__(128) mmvq_q2_k_q8_1_kernel(
    const BlockQ2K* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nsb,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;

  const int grp = lane >> 3;        // 0..3 -> n_half = grp>>1, j0 = (grp&1)*2
  const int n_half = grp >> 1;
  const int j0 = (grp & 1) * 2;
  const int off = (lane & 7) * 4;
  const int is = off >> 4;
  const uint32_t nb = nsb * 8u;
  const BlockQ2K* row_ptr = w + static_cast<size_t>(row) * nsb;

  float acc[NCOLS];
  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

  for (uint32_t sb = 0u; sb < nsb; ++sb) {
    const BlockQ2K* blk = row_ptr + sb;
    const float d = fp16_bits_to_f32(blk->d);
    const float dmin = fp16_bits_to_f32(blk->dmin);
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(blk->qs + n_half * 32 + off);

    const int w0 = static_cast<int>((qw >> (2 * j0)) & 0x03030303u);
    const int w1 = static_cast<int>((qw >> (2 * (j0 + 1))) & 0x03030303u);
    const uint8_t s_byte0 = blk->scales[n_half * 8 + 2 * j0 + is];
    const uint8_t s_byte1 = blk->scales[n_half * 8 + 2 * (j0 + 1) + is];
    const int sc0 = s_byte0 & 0x0Fu, m0 = s_byte0 >> 4;
    const int sc1 = s_byte1 & 0x0Fu, m1 = s_byte1 >> 4;
    const uint32_t xb0_idx = sb * 8u + static_cast<uint32_t>(n_half * 4 + j0);

    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
      if (static_cast<uint32_t>(c) < active_cols) {
        const BlockQ8_1* xb0 = x + static_cast<size_t>(c) * nb + xb0_idx;
        const BlockQ8_1* xb1 = xb0 + 1;
        const int a0 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb0->qs + off));
        const int a1 = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb1->qs + off));
        const int sum_a0 = dp4a_s8(0x01010101, a0, 0);
        const int sum_a1 = dp4a_s8(0x01010101, a1, 0);
        const float xd0 = fp16_bits_to_f32(xb0->d);
        const float xd1 = fp16_bits_to_f32(xb1->d);
        acc[c] += d * (static_cast<float>(sc0) * xd0 * i2f_exact(dp4a_s8(w0, a0, 0)) +
                       static_cast<float>(sc1) * xd1 * i2f_exact(dp4a_s8(w1, a1, 0))) -
                  dmin * (static_cast<float>(m0) * xd0 * i2f_exact(sum_a0) +
                          static_cast<float>(m1) * xd1 * i2f_exact(sum_a1));
      }
    }
  }

  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) {
    const float total = warp_sum(acc[c]);
    if (lane == 0 && static_cast<uint32_t>(c) < active_cols) {
      y[static_cast<size_t>(c) * rows + row] = total;
    }
  }
}

// ---------------------------------------------------------------------------
// 7. BF16 x FP32 Vectorized uint4 Multi-Row Hoisted MMVF + BF16 TC (T >= 4)
// ---------------------------------------------------------------------------

template <int NCOLS, int ROWS_PER_WARP>
__global__ void __launch_bounds__(128) mmvf_bf16_f32_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row0 = (blockIdx.x * 4u + warp) * ROWS_PER_WARP;
  if (row0 >= rows) return;

  float acc[ROWS_PER_WARP][NCOLS];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r)
    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[r][c] = 0.0f;

  const uint32_t n8 = cols >> 3;
  const bool vec8_ok = ((cols & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(w_bf16) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
  if (vec8_ok) {
    #pragma unroll 2
    for (uint32_t i = static_cast<uint32_t>(lane); i < n8; i += 32u) {
      float4 xlo[NCOLS], xhi[NCOLS];
      #pragma unroll
      for (int c = 0; c < NCOLS; ++c) {
        if (static_cast<uint32_t>(c) < active_cols) {
          const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(c) * cols);
          xlo[c] = __ldg(x4 + i * 2u);
          xhi[c] = __ldg(x4 + i * 2u + 1u);
        } else {
          xlo[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          xhi[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
      #pragma unroll
      for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const uint32_t row = row0 + r;
        if (row < rows) {
          const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * cols) + i;
          const uint4 v = __ldg(w8);
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
          const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
          const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
          #pragma unroll
          for (int c = 0; c < NCOLS; ++c) {
            acc[r][c] = fmaf(f0.x, xlo[c].x, acc[r][c]);
            acc[r][c] = fmaf(f0.y, xlo[c].y, acc[r][c]);
            acc[r][c] = fmaf(f1.x, xlo[c].z, acc[r][c]);
            acc[r][c] = fmaf(f1.y, xlo[c].w, acc[r][c]);
            acc[r][c] = fmaf(f2.x, xhi[c].x, acc[r][c]);
            acc[r][c] = fmaf(f2.y, xhi[c].y, acc[r][c]);
            acc[r][c] = fmaf(f3.x, xhi[c].z, acc[r][c]);
            acc[r][c] = fmaf(f3.y, xhi[c].w, acc[r][c]);
          }
        }
      }
    }
  } else {
    for (uint32_t i = static_cast<uint32_t>(lane); i < cols; i += 32u) {
      #pragma unroll
      for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const uint32_t row = row0 + r;
        if (row < rows) {
          const float wv = bf16_bits_to_f32(w_bf16[static_cast<size_t>(row) * cols + i]);
          #pragma unroll
          for (int c = 0; c < NCOLS; ++c) {
            if (static_cast<uint32_t>(c) < active_cols) {
              acc[r][c] = fmaf(wv, x[static_cast<size_t>(c) * cols + i], acc[r][c]);
            }
          }
        }
      }
    }
  }

  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const uint32_t row = row0 + r;
    if (row < rows) {
      #pragma unroll
      for (int c = 0; c < NCOLS; ++c) {
        const float total = warp_sum(acc[r][c]);
        if (lane == 0 && static_cast<uint32_t>(c) < active_cols) {
          y[static_cast<size_t>(c) * rows + row] = total;
        }
      }
    }
  }
}

} // namespace

// ---------------------------------------------------------------------------
// CPU FP32 Golden Reference Oracles
// ---------------------------------------------------------------------------

void mmvq_q8_0_q8_1_ref(const BlockQ8_0* w, const BlockQ8_1* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_cols) noexcept {
  const uint32_t nb = cols / 32u;
  for (uint32_t c = 0; c < n_cols; ++c) {
    const BlockQ8_1* xc = x + static_cast<size_t>(c) * nb;
    for (uint32_t r = 0; r < rows; ++r) {
      const BlockQ8_0* wr = w + static_cast<size_t>(r) * nb;
      double acc = 0.0;
      for (uint32_t b = 0; b < nb; ++b) {
        int s = 0;
        for (int i = 0; i < 32; ++i) s += static_cast<int>(wr[b].qs[i]) * static_cast<int>(xc[b].qs[i]);
        acc += static_cast<double>(fp16_bits_to_f32(wr[b].d) * fp16_bits_to_f32(xc[b].d) * static_cast<float>(s));
      }
      y[static_cast<size_t>(c) * rows + r] = static_cast<float>(acc);
    }
  }
}

void mmvq_split_q8_0_q8_1_ref(const int8_t* w_q, const uint16_t* w_d, const BlockQ8_1* x, float* y,
                              uint32_t rows, uint32_t cols, uint32_t n_cols) noexcept {
  const uint32_t nb = cols / 32u;
  for (uint32_t c = 0; c < n_cols; ++c) {
    const BlockQ8_1* xc = x + static_cast<size_t>(c) * nb;
    for (uint32_t r = 0; r < rows; ++r) {
      const int8_t* qr = w_q + static_cast<size_t>(r) * cols;
      const uint16_t* dr = w_d + static_cast<size_t>(r) * nb;
      double acc = 0.0;
      for (uint32_t b = 0; b < nb; ++b) {
        int s = 0;
        for (int i = 0; i < 32; ++i) s += static_cast<int>(qr[b * 32u + i]) * static_cast<int>(xc[b].qs[i]);
        acc += static_cast<double>(fp16_bits_to_f32(dr[b]) * fp16_bits_to_f32(xc[b].d) * static_cast<float>(s));
      }
      y[static_cast<size_t>(c) * rows + r] = static_cast<float>(acc);
    }
  }
}

void mmvq_q4_0_q8_1_ref(const BlockQ4_0* w, const BlockQ8_1* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_cols) noexcept {
  const uint32_t nb = cols / 32u;
  for (uint32_t c = 0; c < n_cols; ++c) {
    const BlockQ8_1* xc = x + static_cast<size_t>(c) * nb;
    for (uint32_t r = 0; r < rows; ++r) {
      const BlockQ4_0* wr = w + static_cast<size_t>(r) * nb;
      double acc = 0.0;
      for (uint32_t b = 0; b < nb; ++b) {
        int s = 0;
        for (int i = 0; i < 16; ++i) {
          const int q0 = static_cast<int>(wr[b].qs[i] & 0x0Fu) - 8;
          const int q1 = static_cast<int>(wr[b].qs[i] >> 4) - 8;
          s += q0 * static_cast<int>(xc[b].qs[i]) + q1 * static_cast<int>(xc[b].qs[i + 16]);
        }
        acc += static_cast<double>(fp16_bits_to_f32(wr[b].d) * fp16_bits_to_f32(xc[b].d) * static_cast<float>(s));
      }
      y[static_cast<size_t>(c) * rows + r] = static_cast<float>(acc);
    }
  }
}

void mmvq_q2_k_q8_1_ref(const BlockQ2K* w, const BlockQ8_1* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_cols) noexcept {
  const uint32_t nsb = cols / 256u;
  const uint32_t nb = cols / 32u;
  for (uint32_t c = 0; c < n_cols; ++c) {
    const BlockQ8_1* xc = x + static_cast<size_t>(c) * nb;
    for (uint32_t r = 0; r < rows; ++r) {
      const BlockQ2K* wr = w + static_cast<size_t>(r) * nsb;
      double acc = 0.0;
      for (uint32_t sb = 0; sb < nsb; ++sb) {
        const float d = fp16_bits_to_f32(wr[sb].d);
        const float dmin = fp16_bits_to_f32(wr[sb].dmin);
        for (int n = 0; n < 2; ++n) {
          for (int j = 0; j < 4; ++j) {
            const BlockQ8_1& xb = xc[sb * 8u + n * 4 + j];
            const float xd = fp16_bits_to_f32(xb.d);
            for (int l = 0; l < 32; ++l) {
              const int is = l >> 4;
              const uint8_t scb = wr[sb].scales[n * 8 + 2 * j + is];
              const int q = (wr[sb].qs[n * 32 + l] >> (2 * j)) & 3;
              const float wf = d * static_cast<float>(scb & 0x0Fu) * static_cast<float>(q) -
                               dmin * static_cast<float>(scb >> 4);
              acc += static_cast<double>(wf) * static_cast<double>(xd * static_cast<float>(xb.qs[l]));
            }
          }
        }
      }
      y[static_cast<size_t>(c) * rows + r] = static_cast<float>(acc);
    }
  }
}

void mmvq_q3_k_q8_1_ref(const BlockQ3K* w, const BlockQ8_1* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_cols) noexcept {
  const uint32_t nsb = cols / 256u;
  const uint32_t nb = cols / 32u;
  for (uint32_t c = 0; c < n_cols; ++c) {
    const BlockQ8_1* xc = x + static_cast<size_t>(c) * nb;
    for (uint32_t r = 0; r < rows; ++r) {
      const BlockQ3K* wr = w + static_cast<size_t>(r) * nsb;
      double acc = 0.0;
      for (uint32_t sb = 0; sb < nsb; ++sb) {
        const float d = fp16_bits_to_f32(wr[sb].d);
        for (int n = 0; n < 2; ++n) {
          for (int j = 0; j < 4; ++j) {
            const BlockQ8_1& xb = xc[sb * 8u + n * 4 + j];
            const float xd = fp16_bits_to_f32(xb.d);
            for (int l = 0; l < 32; ++l) {
              const int q_low = (wr[sb].qs[n * 32 + l] >> (2 * j)) & 3;
              const int q = q_low - ((wr[sb].hmask[l] & (1u << (n * 4 + j))) ? 0 : 4);
              const int sc = unpack_q3k_sc(wr[sb].scales, n * 8 + 2 * j + (l >> 4));
              acc += static_cast<double>(d * static_cast<float>(sc * q) * xd * static_cast<float>(xb.qs[l]));
            }
          }
        }
      }
      y[static_cast<size_t>(c) * rows + r] = static_cast<float>(acc);
    }
  }
}

void mmvq_q4_k_q8_1_ref(const BlockQ4K* w, const BlockQ8_1* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_cols) noexcept {
  const uint32_t nsb = cols / 256u;
  const uint32_t nb = cols / 32u;
  for (uint32_t c = 0; c < n_cols; ++c) {
    const BlockQ8_1* xc = x + static_cast<size_t>(c) * nb;
    for (uint32_t r = 0; r < rows; ++r) {
      const BlockQ4K* wr = w + static_cast<size_t>(r) * nsb;
      double acc = 0.0;
      for (uint32_t sb = 0; sb < nsb; ++sb) {
        const float d = fp16_bits_to_f32(wr[sb].d);
        const float dmin = fp16_bits_to_f32(wr[sb].dmin);
        for (int g = 0; g < 4; ++g) {
          uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
          unpack_qk_sc_min(wr[sb].scales, 2 * g, sc0, m0);
          unpack_qk_sc_min(wr[sb].scales, 2 * g + 1, sc1, m1);
          const BlockQ8_1& xb0 = xc[sb * 8u + 2 * g];
          const BlockQ8_1& xb1 = xc[sb * 8u + 2 * g + 1];
          int s0 = 0, s1 = 0;
          for (int l = 0; l < 32; ++l) {
            const uint8_t qb = wr[sb].qs[g * 32 + l];
            s0 += static_cast<int>(qb & 0x0Fu) * static_cast<int>(xb0.qs[l]);
            s1 += static_cast<int>(qb >> 4) * static_cast<int>(xb1.qs[l]);
          }
          acc += static_cast<double>(d * static_cast<float>(sc0) * fp16_bits_to_f32(xb0.d) * static_cast<float>(s0) -
                                     dmin * static_cast<float>(m0) * fp16_bits_to_f32(xb0.s));
          acc += static_cast<double>(d * static_cast<float>(sc1) * fp16_bits_to_f32(xb1.d) * static_cast<float>(s1) -
                                     dmin * static_cast<float>(m1) * fp16_bits_to_f32(xb1.s));
        }
      }
      y[static_cast<size_t>(c) * rows + r] = static_cast<float>(acc);
    }
  }
}

void mmvq_q5_k_q8_1_ref(const BlockQ5K* w, const BlockQ8_1* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_cols) noexcept {
  const uint32_t nsb = cols / 256u;
  const uint32_t nb = cols / 32u;
  for (uint32_t c = 0; c < n_cols; ++c) {
    const BlockQ8_1* xc = x + static_cast<size_t>(c) * nb;
    for (uint32_t r = 0; r < rows; ++r) {
      const BlockQ5K* wr = w + static_cast<size_t>(r) * nsb;
      double acc = 0.0;
      for (uint32_t sb = 0; sb < nsb; ++sb) {
        const float d = fp16_bits_to_f32(wr[sb].d);
        const float dmin = fp16_bits_to_f32(wr[sb].dmin);
        for (int g = 0; g < 4; ++g) {
          uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
          unpack_qk_sc_min(wr[sb].scales, 2 * g, sc0, m0);
          unpack_qk_sc_min(wr[sb].scales, 2 * g + 1, sc1, m1);
          const BlockQ8_1& xb0 = xc[sb * 8u + 2 * g];
          const BlockQ8_1& xb1 = xc[sb * 8u + 2 * g + 1];
          int s0 = 0, s1 = 0;
          for (int l = 0; l < 32; ++l) {
            const uint8_t qb = wr[sb].qs[g * 32 + l];
            const uint8_t hb = wr[sb].qh[l];
            const int q0 = static_cast<int>(qb & 0x0Fu) | (((hb >> (2 * g)) & 1u) << 4);
            const int q1 = static_cast<int>(qb >> 4) | (((hb >> (2 * g + 1)) & 1u) << 4);
            s0 += q0 * static_cast<int>(xb0.qs[l]);
            s1 += q1 * static_cast<int>(xb1.qs[l]);
          }
          acc += static_cast<double>(d * static_cast<float>(sc0) * fp16_bits_to_f32(xb0.d) * static_cast<float>(s0) -
                                     dmin * static_cast<float>(m0) * fp16_bits_to_f32(xb0.s));
          acc += static_cast<double>(d * static_cast<float>(sc1) * fp16_bits_to_f32(xb1.d) * static_cast<float>(s1) -
                                     dmin * static_cast<float>(m1) * fp16_bits_to_f32(xb1.s));
        }
      }
      y[static_cast<size_t>(c) * rows + r] = static_cast<float>(acc);
    }
  }
}

void mmvq_q6_k_q8_1_ref(const BlockQ6K* w, const BlockQ8_1* x, float* y,
                        uint32_t rows, uint32_t cols, uint32_t n_cols) noexcept {
  const uint32_t nsb = cols / 256u;
  const uint32_t nb = cols / 32u;
  for (uint32_t c = 0; c < n_cols; ++c) {
    const BlockQ8_1* xc = x + static_cast<size_t>(c) * nb;
    for (uint32_t r = 0; r < rows; ++r) {
      const BlockQ6K* wr = w + static_cast<size_t>(r) * nsb;
      double acc = 0.0;
      for (uint32_t sb = 0; sb < nsb; ++sb) {
        const float d = fp16_bits_to_f32(wr[sb].d);
        for (int n = 0; n < 2; ++n) {
          const int8_t* sc = wr[sb].scales + n * 8;
          for (int l = 0; l < 32; ++l) {
            const int is = l >> 4;
            const uint8_t ql0 = wr[sb].ql[n * 64 + l];
            const uint8_t ql1 = wr[sb].ql[n * 64 + l + 32];
            const uint8_t qh = wr[sb].qh[n * 32 + l];
            const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qh >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql0 >> 4) | (((qh >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql1 >> 4) | (((qh >> 6) & 3u) << 4)) - 32;
            const BlockQ8_1& xb0 = xc[sb * 8u + n * 4 + 0];
            const BlockQ8_1& xb1 = xc[sb * 8u + n * 4 + 1];
            const BlockQ8_1& xb2 = xc[sb * 8u + n * 4 + 2];
            const BlockQ8_1& xb3 = xc[sb * 8u + n * 4 + 3];
            acc += static_cast<double>(d * static_cast<float>(sc[is + 0] * q1) * fp16_bits_to_f32(xb0.d) * static_cast<float>(xb0.qs[l]));
            acc += static_cast<double>(d * static_cast<float>(sc[is + 2] * q2) * fp16_bits_to_f32(xb1.d) * static_cast<float>(xb1.qs[l]));
            acc += static_cast<double>(d * static_cast<float>(sc[is + 4] * q3) * fp16_bits_to_f32(xb2.d) * static_cast<float>(xb2.qs[l]));
            acc += static_cast<double>(d * static_cast<float>(sc[is + 6] * q4) * fp16_bits_to_f32(xb3.d) * static_cast<float>(xb3.qs[l]));
          }
        }
      }
      y[static_cast<size_t>(c) * rows + r] = static_cast<float>(acc);
    }
  }
}

void mmvf_bf16_f32_ref(const uint16_t* w_bf16, const float* x, float* y,
                       uint32_t rows, uint32_t cols, uint32_t n_cols) noexcept {
  for (uint32_t c = 0; c < n_cols; ++c) {
    const float* xc = x + static_cast<size_t>(c) * cols;
    for (uint32_t r = 0; r < rows; ++r) {
      const uint16_t* wr = w_bf16 + static_cast<size_t>(r) * cols;
      double acc = 0.0;
      for (uint32_t k = 0; k < cols; ++k) {
        acc += static_cast<double>(bf16_bits_to_f32(wr[k])) * static_cast<double>(xc[k]);
      }
      y[static_cast<size_t>(c) * rows + r] = static_cast<float>(acc);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA Launchers (chunking n_cols into optimal 1 / 2 / 4 / 8 slices)
// ---------------------------------------------------------------------------

template <typename Fn>
static int dispatch_ncols(uint32_t n_cols, Fn&& fn) {
  uint32_t off = 0u;
  while (off < n_cols) {
    const uint32_t rem = n_cols - off;
    if (rem >= 8u) { fn(off, 8u, 8); off += 8u; }
    else if (rem >= 4u) { fn(off, rem, (rem == 4u) ? 4 : 8); off += rem; }
    else if (rem >= 2u) { fn(off, rem, (rem == 2u) ? 2 : 4); off += rem; }
    else { fn(off, 1u, 1); off += 1u; }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
  }
  return 0;
}

int launch_mmvq_q8_0_q8_1(const BlockQ8_0* d_w, const BlockQ8_1* d_x, float* d_y,
                          uint32_t rows, uint32_t cols, uint32_t n_cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 32u) != 0 || n_cols == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t nb = cols / 32u;
  const bool can_cpasync = ((nb % 8u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(d_w) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(d_x) & 3u) == 0u);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  return dispatch_ncols(n_cols, [&](uint32_t off, uint32_t active, int spec) {
    const BlockQ8_1* xo = d_x + static_cast<size_t>(off) * nb;
    float* yo = d_y + static_cast<size_t>(off) * rows;
    if (can_cpasync && spec <= 4) {
      if (spec == 1) {
        mmvq_q8_0_q8_1_cpasync_kernel<1, 2, 2><<<(rows + 3u) / 4u, 64, 0, s>>>(d_w, xo, yo, rows, nb, active);
      } else if (spec == 2) {
        mmvq_q8_0_q8_1_cpasync_kernel<2, 2, 4><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w, xo, yo, rows, nb, active);
      } else {
        mmvq_q8_0_q8_1_cpasync_kernel<4, 2, 4><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w, xo, yo, rows, nb, active);
      }
      return;
    }
    if (spec == 1) {
      mmvq_q8_0_q8_1_kernel<1, 1><<<(rows + 3u) / 4u, 128, 0, s>>>(d_w, xo, yo, rows, nb, active);
    } else if (spec == 2) {
      mmvq_q8_0_q8_1_kernel<2, 2><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w, xo, yo, rows, nb, active);
    } else if (spec == 4) {
      mmvq_q8_0_q8_1_kernel<4, 2><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w, xo, yo, rows, nb, active);
    } else if (active == 6u) {
      mmvq_q8_0_q8_1_kernel<6, 2><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w, xo, yo, rows, nb, active);
    } else {
      mmvq_q8_0_q8_1_kernel<8, 2><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w, xo, yo, rows, nb, active);
    }
  });
}

int launch_mmvq_split_q8_0_q8_1(const int8_t* d_w_q, const uint16_t* d_w_d, const BlockQ8_1* d_x, float* d_y,
                                uint32_t rows, uint32_t cols, uint32_t n_cols, void* stream) noexcept {
  if (!d_w_q || !d_w_d || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 32u) != 0 || n_cols == 0 ||
      ((reinterpret_cast<uintptr_t>(d_w_q) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_x) & 3u) != 0u)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t nb = cols / 32u;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  return dispatch_ncols(n_cols, [&](uint32_t off, uint32_t active, int spec) {
    const BlockQ8_1* xo = d_x + static_cast<size_t>(off) * nb;
    float* yo = d_y + static_cast<size_t>(off) * rows;
    if (spec == 1) {
      mmvq_split_q8_0_q8_1_kernel<1, 2, 2><<<(rows + 3u) / 4u, 64, 0, s>>>(d_w_q, d_w_d, xo, yo, rows, nb, active);
    } else if (spec == 2) {
      mmvq_split_q8_0_q8_1_kernel<2, 2, 4><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w_q, d_w_d, xo, yo, rows, nb, active);
    } else if (spec == 4) {
      mmvq_split_q8_0_q8_1_kernel<4, 2, 4><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w_q, d_w_d, xo, yo, rows, nb, active);
    } else {
      mmvq_split_q8_0_q8_1_kernel<8, 2, 4><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w_q, d_w_d, xo, yo, rows, nb, active);
    }
  });
}

int launch_mmvq_split_q8_0_imma(const int8_t* d_w_q, const uint16_t* d_w_d, const BlockQ8_1* d_x, float* d_y,
                                uint32_t rows, uint32_t cols, uint32_t n_cols, void* stream) noexcept {
  if (!d_w_q || !d_w_d || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 32u) != 0 || n_cols == 0 ||
      ((reinterpret_cast<uintptr_t>(d_w_q) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_x) & 3u) != 0u)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t nb = cols / 32u;
  static std::atomic<uint32_t> imma_carveout_mask{0u};
  int dev = 0;
  if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 32) {
    const uint32_t bit = 1u << static_cast<uint32_t>(dev);
    if ((imma_carveout_mask.load(std::memory_order_relaxed) & bit) == 0u) {
      // 50% carveout (~64 KiB L1 + 64 KiB SMEM on sm_86): fits 36 KiB x in L1 AND 8 CTAs/SM of 7.2 KiB SMEM!
      if (cudaFuncSetAttribute(mmvq_split_q8_0_imma_sm86_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               50) != cudaSuccess) {
        (void)cudaGetLastError();
      }
      imma_carveout_mask.fetch_or(bit, std::memory_order_relaxed);
    }
  } else {
    (void)cudaGetLastError();
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  uint32_t off = 0u;
  while (off < n_cols) {
    const uint32_t chunk = (n_cols - off >= 8u) ? 8u : (n_cols - off);
    mmvq_split_q8_0_imma_sm86_kernel<<<(rows + 7u) / 8u, 128, 0, s>>>(
        d_w_q, d_w_d, d_x + static_cast<size_t>(off) * nb, d_y + static_cast<size_t>(off) * rows,
        rows, nb, chunk);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    off += chunk;
  }
  return 0;
}

int launch_mmvq_q8_0_segmented(const SegmentedQ8_0Job* host_jobs, uint32_t num_jobs,
                               const BlockQ8_1* d_x, uint32_t cols, uint32_t n_cols, void* stream) noexcept {
  if (!host_jobs || num_jobs == 0 || num_jobs > 8u || !d_x || cols == 0 || (cols % 32u) != 0 || n_cols == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  SegDescDevice desc{};
  desc.num_jobs = num_jobs;
  uint32_t total_rows = 0u;
  for (uint32_t i = 0; i < num_jobs; ++i) {
    if (!host_jobs[i].w || !host_jobs[i].y || host_jobs[i].rows == 0) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
    desc.w[i] = host_jobs[i].w;
    desc.y[i] = host_jobs[i].y;
    desc.rows[i] = host_jobs[i].rows;
    desc.row_off[i] = total_rows;
    total_rows += host_jobs[i].rows;
  }
  desc.row_off[num_jobs] = total_rows;
  const uint32_t nb = cols / 32u;
  const uint32_t grid = (total_rows + 3u) / 4u;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  return dispatch_ncols(n_cols, [&](uint32_t off, uint32_t active, int spec) {
    SegDescDevice d_cur = desc;
    for (uint32_t i = 0; i < num_jobs; ++i) d_cur.y[i] += static_cast<size_t>(off) * d_cur.rows[i];
    const BlockQ8_1* xo = d_x + static_cast<size_t>(off) * nb;
    if (spec == 1) mmvq_q8_0_segmented_kernel<1><<<grid, 128, 0, s>>>(d_cur, xo, nb, active);
    else if (spec == 2) mmvq_q8_0_segmented_kernel<2><<<grid, 128, 0, s>>>(d_cur, xo, nb, active);
    else if (spec == 4) mmvq_q8_0_segmented_kernel<4><<<grid, 128, 0, s>>>(d_cur, xo, nb, active);
    else mmvq_q8_0_segmented_kernel<8><<<grid, 128, 0, s>>>(d_cur, xo, nb, active);
  });
}

int launch_mmvq_q4_0_q8_1(const BlockQ4_0* d_w, const BlockQ8_1* d_x, float* d_y,
                          uint32_t rows, uint32_t cols, uint32_t n_cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 32u) != 0 || n_cols == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t nb = cols / 32u;
  const uint32_t grid = (rows + 3u) / 4u;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  return dispatch_ncols(n_cols, [&](uint32_t off, uint32_t active, int spec) {
    const BlockQ8_1* xo = d_x + static_cast<size_t>(off) * nb;
    float* yo = d_y + static_cast<size_t>(off) * rows;
    if (spec == 1) mmvq_q4_0_q8_1_kernel<1><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nb, active);
    else if (spec == 2) mmvq_q4_0_q8_1_kernel<2><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nb, active);
    else if (spec == 4) mmvq_q4_0_q8_1_kernel<4><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nb, active);
    else mmvq_q4_0_q8_1_kernel<8><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nb, active);
  });
}

#define FELSIC_DEFINE_KQUANT_LAUNCHER(FN_NAME, BLK_TYPE, KERNEL_NAME)                                   \
  int FN_NAME(const BLK_TYPE* d_w, const BlockQ8_1* d_x, float* d_y,                                    \
              uint32_t rows, uint32_t cols, uint32_t n_cols, void* stream) noexcept {                   \
    if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 256u) != 0 || n_cols == 0) {          \
      return static_cast<int>(cudaErrorInvalidValue);                                                   \
    }                                                                                                   \
    const uint32_t nsb = cols / 256u;                                                                   \
    const uint32_t nb = cols / 32u;                                                                     \
    const uint32_t grid = (rows + 3u) / 4u;                                                             \
    cudaStream_t s = static_cast<cudaStream_t>(stream);                                                 \
    return dispatch_ncols(n_cols, [&](uint32_t off, uint32_t active, int spec) {                        \
      const BlockQ8_1* xo = d_x + static_cast<size_t>(off) * nb;                                        \
      float* yo = d_y + static_cast<size_t>(off) * rows;                                                \
      if (spec == 1) KERNEL_NAME<1><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nsb, active);               \
      else if (spec == 2) KERNEL_NAME<2><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nsb, active);          \
      else if (spec == 4) KERNEL_NAME<4><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nsb, active);          \
      else KERNEL_NAME<8><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nsb, active);                         \
    });                                                                                                 \
  }

FELSIC_DEFINE_KQUANT_LAUNCHER(launch_mmvq_q2_k_q8_1, BlockQ2K, mmvq_q2_k_q8_1_kernel)
FELSIC_DEFINE_KQUANT_LAUNCHER(launch_mmvq_q3_k_q8_1, BlockQ3K, mmvq_q3_k_q8_1_kernel)
FELSIC_DEFINE_KQUANT_LAUNCHER(launch_mmvq_q5_k_q8_1, BlockQ5K, mmvq_q5_k_q8_1_kernel)
FELSIC_DEFINE_KQUANT_LAUNCHER(launch_mmvq_q6_k_q8_1, BlockQ6K, mmvq_q6_k_q8_1_kernel)

int launch_mmvq_q4_k_q8_1(const BlockQ4K* d_w, const BlockQ8_1* d_x, float* d_y,
                          uint32_t rows, uint32_t cols, uint32_t n_cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 256u) != 0 || n_cols == 0 ||
      ((reinterpret_cast<uintptr_t>(d_w) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_x) & 3u) != 0u)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t nsb = cols / 256u;
  const uint32_t nb = cols / 32u;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  return dispatch_ncols(n_cols, [&](uint32_t off, uint32_t active, int spec) {
    const BlockQ8_1* xo = d_x + static_cast<size_t>(off) * nb;
    float* yo = d_y + static_cast<size_t>(off) * rows;
    if (spec == 1) {
      mmvq_q4_k_q8_1_kernel<1, 2, 2><<<(rows + 3u) / 4u, 64, 0, s>>>(d_w, xo, yo, rows, nsb, active);
    } else if (spec == 2) {
      mmvq_q4_k_q8_1_kernel<2, 2, 4><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w, xo, yo, rows, nsb, active);
    } else if (spec == 4) {
      mmvq_q4_k_q8_1_kernel<4, 2, 4><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w, xo, yo, rows, nsb, active);
    } else {
      mmvq_q4_k_q8_1_kernel<8, 1, 4><<<(rows + 3u) / 4u, 128, 0, s>>>(d_w, xo, yo, rows, nsb, active);
    }
  });
}

#undef FELSIC_DEFINE_KQUANT_LAUNCHER

int launch_mmvf_bf16_f32(const uint16_t* d_w_bf16, const float* d_x, float* d_y,
                         uint32_t rows, uint32_t cols, uint32_t n_cols, void* stream) noexcept {
  if (!d_w_bf16 || !d_x || !d_y || rows == 0 || cols == 0 || n_cols == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  return dispatch_ncols(n_cols, [&](uint32_t off, uint32_t active, int spec) {
    const float* xo = d_x + static_cast<size_t>(off) * cols;
    float* yo = d_y + static_cast<size_t>(off) * rows;
    if (spec == 1) {
      mmvf_bf16_f32_kernel<1, 1><<<(rows + 3u) / 4u, 128, 0, s>>>(d_w_bf16, xo, yo, rows, cols, active);
    } else if (spec == 2) {
      mmvf_bf16_f32_kernel<2, 2><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w_bf16, xo, yo, rows, cols, active);
    } else if (spec == 4) {
      mmvf_bf16_f32_kernel<4, 2><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w_bf16, xo, yo, rows, cols, active);
    } else {
      mmvf_bf16_f32_kernel<8, 2><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w_bf16, xo, yo, rows, cols, active);
    }
  });
}

} // namespace felsic::kernels
