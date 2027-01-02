// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/quant_mmvq.hpp"
#include "internal/sm86_primitives.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

using namespace sm86;

// ---------------------------------------------------------------------------
// 1. NVFP4 (36B/64) x Q8_1 Register __byte_perm E2M1 + dp4a MMVQ
// ---------------------------------------------------------------------------

template <int NCOLS>
__global__ void __launch_bounds__(128) mmvq_nvfp4_q8_1_kernel(
    const BlockNVFP4* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nblk64,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;

  // 4 lanes per 64-elem BlockNVFP4 (1 lane = 1 sub-block of 16 weights = 8 bytes = 2 uint32 -> 4 dp4a).
  const uint32_t nb32 = nblk64 * 2u;
  const BlockNVFP4* row_ptr = w + static_cast<size_t>(row) * nblk64;
  const int b_lane = lane >> 2;
  const int sb = lane & 3;  // sub-block 0..3 inside 64-elem block

  float acc[NCOLS];
  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

  for (uint32_t b = static_cast<uint32_t>(b_lane); b < nblk64; b += 8u) {
    const BlockNVFP4* blk = row_ptr + b;
    if (b + 16u < nblk64 && sb == 0) prefetch_l2(blk + 16);
    const float sc = ue4m3_half_to_f32(blk->scales[sb]);
    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(blk->qs + sb * 8);
    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(blk->qs + sb * 8 + 4);
    int q0, q2, q1, q3;
    fp4_e2m1_dec8(w0, q0, q2);  // low nibbles = 0..3, high nibbles = 8..11
    fp4_e2m1_dec8(w1, q1, q3);  // low nibbles = 4..7, high nibbles = 12..15

    const uint32_t xb_idx = b * 2u + static_cast<uint32_t>(sb >> 1);
    const int x_off = (sb & 1) * 16;

    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
      if (static_cast<uint32_t>(c) < active_cols) {
        const BlockQ8_1* xb = x + static_cast<size_t>(c) * nb32 + xb_idx;
        const uint4 av = load_u32x4_a4(xb->qs + x_off);
        int s = dp4a_s8(q0, static_cast<int>(av.x), 0);
        s = dp4a_s8(q1, static_cast<int>(av.y), s);
        s = dp4a_s8(q2, static_cast<int>(av.z), s);
        s = dp4a_s8(q3, static_cast<int>(av.w), s);
        acc[c] += sc * fp16_bits_to_f32(xb->d) * i2f_exact(s);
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
// 2. 16B-Aligned Split-NVFP4 x Q8_1 (1 uint4 = 32 weights/lane -> 1024 weights/warp step!)
// ---------------------------------------------------------------------------

template <int NCOLS, int ROWS_PER_WARP, int WARPS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, (WARPS_PER_CTA == 2) ? 8 : ((NCOLS <= 4) ? 4 : 2))
mmvq_split_nvfp4_q8_1_kernel(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_scales,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nb32,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row0 = (blockIdx.x * static_cast<uint32_t>(WARPS_PER_CTA) + warp) * ROWS_PER_WARP;
  if (row0 >= rows) return;

  float acc[ROWS_PER_WARP][NCOLS];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r)
    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) acc[r][c] = 0.0f;

  // Each lane handles 1 full 32-elem block (16 bytes = 1 uint4 = 2 sub-blocks of 16 weights!).
  // Multi-row activation hoisting amortizes the 36B Q8_1 load across ROWS_PER_WARP weight rows.
  #pragma unroll 2
  for (uint32_t b = static_cast<uint32_t>(lane); b < nb32; b += 32u) {
    uint4 av0[NCOLS], av1[NCOLS];
    float xd[NCOLS];
    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
      if (NCOLS == 1 || static_cast<uint32_t>(c) < active_cols) {
        const BlockQ8_1* xb = x + static_cast<size_t>(c) * nb32 + b;
        av0[c] = load_u32x4_a4(xb->qs);
        av1[c] = load_u32x4_a4(xb->qs + 16);
        xd[c] = fp16_bits_to_f32(__ldg(&xb->d));
      }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      const uint32_t row = row0 + static_cast<uint32_t>(r);
      if (row < rows) {
        const uint4* w_ptr = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(row) * (nb32 * 16u)) + b;
        const uint4 wv = __ldg(w_ptr);
        const uint16_t sc2 = __ldg(reinterpret_cast<const uint16_t*>(w_scales + static_cast<size_t>(row) * (nb32 * 2u)) + b);
        const float sc0 = ue4m3_half_to_f32(sc2 & 0xFFu);
        const float sc1 = ue4m3_half_to_f32(sc2 >> 8);

        int q0, q2, q1, q3, q4, q6, q5, q7;
        fp4_e2m1_dec8(wv.x, q0, q2);
        fp4_e2m1_dec8(wv.y, q1, q3);
        fp4_e2m1_dec8(wv.z, q4, q6);
        fp4_e2m1_dec8(wv.w, q5, q7);

        #pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
          if (NCOLS == 1 || static_cast<uint32_t>(c) < active_cols) {
            int s0 = dp4a_s8(q0, static_cast<int>(av0[c].x), 0);
            s0 = dp4a_s8(q1, static_cast<int>(av0[c].y), s0);
            s0 = dp4a_s8(q2, static_cast<int>(av0[c].z), s0);
            s0 = dp4a_s8(q3, static_cast<int>(av0[c].w), s0);
            int s1 = dp4a_s8(q4, static_cast<int>(av1[c].x), 0);
            s1 = dp4a_s8(q5, static_cast<int>(av1[c].y), s1);
            s1 = dp4a_s8(q6, static_cast<int>(av1[c].z), s1);
            s1 = dp4a_s8(q7, static_cast<int>(av1[c].w), s1);
            acc[r][c] = fmaf(sc0 * xd[c], i2f_exact(s0),
                             fmaf(sc1 * xd[c], i2f_exact(s1), acc[r][c]));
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

// ---------------------------------------------------------------------------
// 3. MXFP4 (17B/32: UE8M0 + E2M1) x Q8_1 Register __byte_perm + dp4a MMVQ
// ---------------------------------------------------------------------------

template <int NCOLS>
__global__ void __launch_bounds__(128) mmvq_mxfp4_q8_1_kernel(
    const BlockMXFP4* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nb32,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;

  // 4 lanes per 32-elem MXFP4 block (1 lane = 4 bytes = 4 low elems + 4 high elems).
  const int b_lane = lane >> 2;
  const int sub = (lane & 3) * 4;
  const BlockMXFP4* row_ptr = w + static_cast<size_t>(row) * nb32;

  float acc[NCOLS];
  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

  for (uint32_t b = static_cast<uint32_t>(b_lane); b < nb32; b += 8u) {
    const BlockMXFP4* blk = row_ptr + b;
    if (b + 16u < nb32 && (lane & 3) == 0) prefetch_l2(blk + 16);
    const float sc = ue8m0_half_to_f32(blk->e);
    // 17B blocks are byte-aligned; assemble 4 bytes cleanly via byte loads (L1-hit) -> register fp4_e2m1_dec8.
    const uint8_t* p = blk->qs + sub;
    const uint32_t qw = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                        (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    int wlo, whi;
    fp4_e2m1_dec8(qw, wlo, whi);

    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
      if (static_cast<uint32_t>(c) < active_cols) {
        const BlockQ8_1* xb = x + static_cast<size_t>(c) * nb32 + b;
        const int alo = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb->qs + sub));
        const int ahi = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb->qs + 16 + sub));
        const int s = dp4a_s8(whi, ahi, dp4a_s8(wlo, alo, 0));
        acc[c] += sc * fp16_bits_to_f32(xb->d) * i2f_exact(s);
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
// 4. IQ4_NL (18B/32) & IQ4_XS (136B/256) x Q8_1 Immediate-Word __byte_perm + dp4a
// ---------------------------------------------------------------------------

template <int NCOLS>
__global__ void __launch_bounds__(128) mmvq_iq4_nl_q8_1_kernel(
    const BlockIQ4NL* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nb32,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;

  const int b_lane = lane >> 2;
  const int sub = (lane & 3) * 4;
  const BlockIQ4NL* row_ptr = w + static_cast<size_t>(row) * nb32;

  float acc[NCOLS];
  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

  for (uint32_t b = static_cast<uint32_t>(b_lane); b < nb32; b += 8u) {
    const BlockIQ4NL* blk = row_ptr + b;
    if (b + 16u < nb32 && (lane & 3) == 0) prefetch_l2(blk + 16);
    const float wd = fp16_bits_to_f32(blk->d);
    const uint32_t qw = load_u32_a2(blk->qs + sub);
    int wlo, whi;
    iq4nl_unpack8(qw, wlo, whi);

    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
      if (static_cast<uint32_t>(c) < active_cols) {
        const BlockQ8_1* xb = x + static_cast<size_t>(c) * nb32 + b;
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

template <int NCOLS>
__global__ void __launch_bounds__(128) mmvq_iq4_xs_q8_1_kernel(
    const BlockIQ4XS* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t nsb,
    uint32_t active_cols) {
  const uint32_t warp = threadIdx.x >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t row = blockIdx.x * 4u + warp;
  if (row >= rows) return;

  // 8 sub-blocks of 32 per BlockIQ4XS; 4 lanes per sub-block -> 32 lanes = full 256-elem superblock!
  const int ib = lane >> 2;         // 0..7
  const int sub = (lane & 3) * 4;   // 0, 4, 8, 12
  const uint32_t nb32 = nsb * 8u;
  const BlockIQ4XS* row_ptr = w + static_cast<size_t>(row) * nsb;

  float acc[NCOLS];
  #pragma unroll
  for (int c = 0; c < NCOLS; ++c) acc[c] = 0.0f;

  for (uint32_t sb = 0u; sb < nsb; ++sb) {
    const BlockIQ4XS* blk = row_ptr + sb;
    if (sb + 2u < nsb && lane == 0) prefetch_l2(blk + 2);
    const float d = fp16_bits_to_f32(blk->d);
    const int ls = static_cast<int>(((blk->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                    (((blk->scales_h >> (2 * ib)) & 0x03u) << 4));
    const float dl = d * static_cast<float>(ls - 32);
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(blk->qs + ib * 16 + sub);
    int wlo, whi;
    iq4nl_unpack8(qw, wlo, whi);

    const uint32_t xb_idx = sb * 8u + static_cast<uint32_t>(ib);
    #pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
      if (static_cast<uint32_t>(c) < active_cols) {
        const BlockQ8_1* xb = x + static_cast<size_t>(c) * nb32 + xb_idx;
        const int alo = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb->qs + sub));
        const int ahi = static_cast<int>(*reinterpret_cast<const uint32_t*>(xb->qs + 16 + sub));
        const int s = dp4a_s8(whi, ahi, dp4a_s8(wlo, alo, 0));
        acc[c] += dl * fp16_bits_to_f32(xb->d) * i2f_exact(s);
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

} // namespace

// ---------------------------------------------------------------------------
// CPU FP32 Golden Reference Oracles
// ---------------------------------------------------------------------------

void mmvq_nvfp4_q8_1_ref(const BlockNVFP4* w, const BlockQ8_1* x, float* y,
                         uint32_t rows, uint32_t cols, uint32_t n_cols) noexcept {
  const uint32_t nblk = cols / 64u;
  const uint32_t nb32 = cols / 32u;
  for (uint32_t c = 0; c < n_cols; ++c) {
    const BlockQ8_1* xc = x + static_cast<size_t>(c) * nb32;
    for (uint32_t r = 0; r < rows; ++r) {
      const BlockNVFP4* wr = w + static_cast<size_t>(r) * nblk;
      double acc = 0.0;
      for (uint32_t b = 0; b < nblk; ++b) {
        for (int sb = 0; sb < 4; ++sb) {
          const float sc = ue4m3_half_to_f32(wr[b].scales[sb]);
          const BlockQ8_1& xb = xc[b * 2u + static_cast<uint32_t>(sb >> 1)];
          const int xoff = (sb & 1) * 16;
          int s = 0;
          for (int i = 0; i < 8; ++i) {
            const uint8_t q = wr[b].qs[sb * 8 + i];
            s += static_cast<int>(e2m1_doubled(q & 0x0F)) * static_cast<int>(xb.qs[xoff + i]);
            s += static_cast<int>(e2m1_doubled(q >> 4)) * static_cast<int>(xb.qs[xoff + 8 + i]);
          }
          acc += static_cast<double>(sc * fp16_bits_to_f32(xb.d) * static_cast<float>(s));
        }
      }
      y[static_cast<size_t>(c) * rows + r] = static_cast<float>(acc);
    }
  }
}

void mmvq_split_nvfp4_q8_1_ref(const uint8_t* w_qs, const uint8_t* w_scales, const BlockQ8_1* x, float* y,
                               uint32_t rows, uint32_t cols, uint32_t n_cols) noexcept {
  const uint32_t nb32 = cols / 32u;
  for (uint32_t c = 0; c < n_cols; ++c) {
    const BlockQ8_1* xc = x + static_cast<size_t>(c) * nb32;
    for (uint32_t r = 0; r < rows; ++r) {
      const uint8_t* qr = w_qs + static_cast<size_t>(r) * (cols / 2u);
      const uint8_t* sr = w_scales + static_cast<size_t>(r) * (cols / 16u);
      double acc = 0.0;
      for (uint32_t b = 0; b < nb32; ++b) {
        const BlockQ8_1& xb = xc[b];
        const float xd = fp16_bits_to_f32(xb.d);
        for (int sb = 0; sb < 2; ++sb) {
          const float sc = ue4m3_half_to_f32(sr[b * 2u + sb]);
          int s = 0;
          for (int i = 0; i < 8; ++i) {
            const uint8_t q = qr[b * 16u + sb * 8 + i];
            s += static_cast<int>(e2m1_doubled(q & 0x0F)) * static_cast<int>(xb.qs[sb * 16 + i]);
            s += static_cast<int>(e2m1_doubled(q >> 4)) * static_cast<int>(xb.qs[sb * 16 + 8 + i]);
          }
          acc += static_cast<double>(sc * xd * static_cast<float>(s));
        }
      }
      y[static_cast<size_t>(c) * rows + r] = static_cast<float>(acc);
    }
  }
}

void mmvq_mxfp4_q8_1_ref(const BlockMXFP4* w, const BlockQ8_1* x, float* y,
                         uint32_t rows, uint32_t cols, uint32_t n_cols) noexcept {
  const uint32_t nb32 = cols / 32u;
  for (uint32_t c = 0; c < n_cols; ++c) {
    const BlockQ8_1* xc = x + static_cast<size_t>(c) * nb32;
    for (uint32_t r = 0; r < rows; ++r) {
      const BlockMXFP4* wr = w + static_cast<size_t>(r) * nb32;
      double acc = 0.0;
      for (uint32_t b = 0; b < nb32; ++b) {
        const float sc = ue8m0_half_to_f32(wr[b].e);
        int s = 0;
        for (int i = 0; i < 16; ++i) {
          const uint8_t q = wr[b].qs[i];
          s += static_cast<int>(e2m1_doubled(q & 0x0F)) * static_cast<int>(xc[b].qs[i]);
          s += static_cast<int>(e2m1_doubled(q >> 4)) * static_cast<int>(xc[b].qs[i + 16]);
        }
        acc += static_cast<double>(sc * fp16_bits_to_f32(xc[b].d) * static_cast<float>(s));
      }
      y[static_cast<size_t>(c) * rows + r] = static_cast<float>(acc);
    }
  }
}

void mmvq_iq4_nl_q8_1_ref(const BlockIQ4NL* w, const BlockQ8_1* x, float* y,
                          uint32_t rows, uint32_t cols, uint32_t n_cols) noexcept {
  const uint32_t nb32 = cols / 32u;
  for (uint32_t c = 0; c < n_cols; ++c) {
    const BlockQ8_1* xc = x + static_cast<size_t>(c) * nb32;
    for (uint32_t r = 0; r < rows; ++r) {
      const BlockIQ4NL* wr = w + static_cast<size_t>(r) * nb32;
      double acc = 0.0;
      for (uint32_t b = 0; b < nb32; ++b) {
        int s = 0;
        for (int i = 0; i < 16; ++i) {
          const uint8_t q = wr[b].qs[i];
          s += static_cast<int>(iq4nl_val(q & 0x0F)) * static_cast<int>(xc[b].qs[i]);
          s += static_cast<int>(iq4nl_val(q >> 4)) * static_cast<int>(xc[b].qs[i + 16]);
        }
        acc += static_cast<double>(fp16_bits_to_f32(wr[b].d) * fp16_bits_to_f32(xc[b].d) * static_cast<float>(s));
      }
      y[static_cast<size_t>(c) * rows + r] = static_cast<float>(acc);
    }
  }
}

void mmvq_iq4_xs_q8_1_ref(const BlockIQ4XS* w, const BlockQ8_1* x, float* y,
                          uint32_t rows, uint32_t cols, uint32_t n_cols) noexcept {
  const uint32_t nsb = cols / 256u;
  const uint32_t nb32 = cols / 32u;
  for (uint32_t c = 0; c < n_cols; ++c) {
    const BlockQ8_1* xc = x + static_cast<size_t>(c) * nb32;
    for (uint32_t r = 0; r < rows; ++r) {
      const BlockIQ4XS* wr = w + static_cast<size_t>(r) * nsb;
      double acc = 0.0;
      for (uint32_t sb = 0; sb < nsb; ++sb) {
        const float d = fp16_bits_to_f32(wr[sb].d);
        for (int ib = 0; ib < 8; ++ib) {
          const int ls = static_cast<int>(((wr[sb].scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                          (((wr[sb].scales_h >> (2 * ib)) & 0x03u) << 4));
          const float dl = d * static_cast<float>(ls - 32);
          const BlockQ8_1& xb = xc[sb * 8u + static_cast<uint32_t>(ib)];
          int s = 0;
          for (int i = 0; i < 16; ++i) {
            const uint8_t q = wr[sb].qs[ib * 16 + i];
            s += static_cast<int>(iq4nl_val(q & 0x0F)) * static_cast<int>(xb.qs[i]);
            s += static_cast<int>(iq4nl_val(q >> 4)) * static_cast<int>(xb.qs[i + 16]);
          }
          acc += static_cast<double>(dl * fp16_bits_to_f32(xb.d) * static_cast<float>(s));
        }
      }
      y[static_cast<size_t>(c) * rows + r] = static_cast<float>(acc);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA Launchers
// ---------------------------------------------------------------------------

template <typename Fn>
static int dispatch_ncols_fp4(uint32_t n_cols, Fn&& fn) {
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

int launch_mmvq_nvfp4_q8_1(const BlockNVFP4* d_w, const BlockQ8_1* d_x, float* d_y,
                           uint32_t rows, uint32_t cols, uint32_t n_cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 64u) != 0 || n_cols == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t nblk64 = cols / 64u;
  const uint32_t nb32 = cols / 32u;
  const uint32_t grid = (rows + 3u) / 4u;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  return dispatch_ncols_fp4(n_cols, [&](uint32_t off, uint32_t active, int spec) {
    const BlockQ8_1* xo = d_x + static_cast<size_t>(off) * nb32;
    float* yo = d_y + static_cast<size_t>(off) * rows;
    if (spec == 1) mmvq_nvfp4_q8_1_kernel<1><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nblk64, active);
    else if (spec == 2) mmvq_nvfp4_q8_1_kernel<2><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nblk64, active);
    else if (spec == 4) mmvq_nvfp4_q8_1_kernel<4><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nblk64, active);
    else mmvq_nvfp4_q8_1_kernel<8><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nblk64, active);
  });
}

int launch_mmvq_split_nvfp4_q8_1(const uint8_t* d_w_qs, const uint8_t* d_w_scales, const BlockQ8_1* d_x, float* d_y,
                                 uint32_t rows, uint32_t cols, uint32_t n_cols, void* stream) noexcept {
  if (!d_w_qs || !d_w_scales || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 64u) != 0 || n_cols == 0 ||
      ((reinterpret_cast<uintptr_t>(d_w_qs) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_w_scales) & 1u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_x) & 3u) != 0u)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t nb32 = cols / 32u;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  return dispatch_ncols_fp4(n_cols, [&](uint32_t off, uint32_t active, int spec) {
    const BlockQ8_1* xo = d_x + static_cast<size_t>(off) * nb32;
    float* yo = d_y + static_cast<size_t>(off) * rows;
    if (spec == 1) {
      mmvq_split_nvfp4_q8_1_kernel<1, 2, 2><<<(rows + 3u) / 4u, 64, 0, s>>>(d_w_qs, d_w_scales, xo, yo, rows, nb32, active);
    } else if (spec == 2) {
      mmvq_split_nvfp4_q8_1_kernel<2, 2, 4><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w_qs, d_w_scales, xo, yo, rows, nb32, active);
    } else if (spec == 4) {
      mmvq_split_nvfp4_q8_1_kernel<4, 2, 4><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w_qs, d_w_scales, xo, yo, rows, nb32, active);
    } else {
      mmvq_split_nvfp4_q8_1_kernel<8, 2, 4><<<(rows + 7u) / 8u, 128, 0, s>>>(d_w_qs, d_w_scales, xo, yo, rows, nb32, active);
    }
  });
}

int launch_mmvq_mxfp4_q8_1(const BlockMXFP4* d_w, const BlockQ8_1* d_x, float* d_y,
                           uint32_t rows, uint32_t cols, uint32_t n_cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 32u) != 0 || n_cols == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t nb32 = cols / 32u;
  const uint32_t grid = (rows + 3u) / 4u;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  return dispatch_ncols_fp4(n_cols, [&](uint32_t off, uint32_t active, int spec) {
    const BlockQ8_1* xo = d_x + static_cast<size_t>(off) * nb32;
    float* yo = d_y + static_cast<size_t>(off) * rows;
    if (spec == 1) mmvq_mxfp4_q8_1_kernel<1><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nb32, active);
    else if (spec == 2) mmvq_mxfp4_q8_1_kernel<2><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nb32, active);
    else if (spec == 4) mmvq_mxfp4_q8_1_kernel<4><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nb32, active);
    else mmvq_mxfp4_q8_1_kernel<8><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nb32, active);
  });
}

int launch_mmvq_iq4_nl_q8_1(const BlockIQ4NL* d_w, const BlockQ8_1* d_x, float* d_y,
                            uint32_t rows, uint32_t cols, uint32_t n_cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 32u) != 0 || n_cols == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t nb32 = cols / 32u;
  const uint32_t grid = (rows + 3u) / 4u;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  return dispatch_ncols_fp4(n_cols, [&](uint32_t off, uint32_t active, int spec) {
    const BlockQ8_1* xo = d_x + static_cast<size_t>(off) * nb32;
    float* yo = d_y + static_cast<size_t>(off) * rows;
    if (spec == 1) mmvq_iq4_nl_q8_1_kernel<1><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nb32, active);
    else if (spec == 2) mmvq_iq4_nl_q8_1_kernel<2><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nb32, active);
    else if (spec == 4) mmvq_iq4_nl_q8_1_kernel<4><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nb32, active);
    else mmvq_iq4_nl_q8_1_kernel<8><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nb32, active);
  });
}

int launch_mmvq_iq4_xs_q8_1(const BlockIQ4XS* d_w, const BlockQ8_1* d_x, float* d_y,
                            uint32_t rows, uint32_t cols, uint32_t n_cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % 256u) != 0 || n_cols == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t nsb = cols / 256u;
  const uint32_t nb32 = cols / 32u;
  const uint32_t grid = (rows + 3u) / 4u;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  return dispatch_ncols_fp4(n_cols, [&](uint32_t off, uint32_t active, int spec) {
    const BlockQ8_1* xo = d_x + static_cast<size_t>(off) * nb32;
    float* yo = d_y + static_cast<size_t>(off) * rows;
    if (spec == 1) mmvq_iq4_xs_q8_1_kernel<1><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nsb, active);
    else if (spec == 2) mmvq_iq4_xs_q8_1_kernel<2><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nsb, active);
    else if (spec == 4) mmvq_iq4_xs_q8_1_kernel<4><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nsb, active);
    else mmvq_iq4_xs_q8_1_kernel<8><<<grid, 128, 0, s>>>(d_w, xo, yo, rows, nsb, active);
  });
}

} // namespace felsic::kernels
