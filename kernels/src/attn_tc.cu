// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/attn_tc.hpp"
#include "internal/sm86_primitives.cuh"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

using namespace sm86;

__device__ __forceinline__ float fast_exp2f(float x) {
#if __CUDA_ARCH__ >= 800
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  return exp2f(x);
#endif
}

inline int cached_sm_count() noexcept {
  static std::atomic<int> sm_cache[32] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
    (void)cudaGetLastError();
    return 64;
  }
  int sm = sm_cache[dev].load(std::memory_order_relaxed);
  if (sm == 0) {
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
      sm_cache[dev].store(sm, std::memory_order_relaxed);
    } else {
      (void)cudaGetLastError();
      return 64;
    }
  }
  return sm;
}

template <typename KernelFn>
inline void ensure_max_smem_carveout(KernelFn kernel, std::atomic<uint32_t>& configured_mask) noexcept {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
    (void)cudaGetLastError();
    return;
  }
  const uint32_t bit = 1u << static_cast<uint32_t>(dev);
  if ((configured_mask.load(std::memory_order_relaxed) & bit) == 0u) {
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared) !=
        cudaSuccess) {
      (void)cudaGetLastError();
    }
    configured_mask.fetch_or(bit, std::memory_order_relaxed);
  }
}

// ---------------------------------------------------------------------------
// 1. Ampere sm_80+ Tensor-Core GQA FlashAttention-2 Prefill (D = 128 or D = 256)
//    Zero-padding XOR-swizzled SMEM (0 bank conflicts for ldmatrix.x4 / x2 / x2.trans!),
//    ping-pong K/V overlap, reverse causal Q-tile scheduling (longest rows first!),
//    and log2e-folded ex2.approx.ftz softmax:
//    - D = 128: Br = 64 (32 KiB, 4 warps) or Br = 32 (24 KiB, 2 warps, 4 CTAs/SM for small-T 82-SM fill!)
//    - D = 256: Cooperative D-split (section 1b): <16,32,4> (128 th, 48 KiB SMEM) for small-T 82-SM fill
//               and <32,16,2> (128 th, 36 KiB SMEM) for large-T 2x K/V reuse!
// ---------------------------------------------------------------------------

template <uint32_t HD, uint32_t BR, uint32_t BC>
__global__ void __launch_bounds__((BR / 16u) * 32u, (HD == 128u) ? ((BR == 32u) ? 4 : 3) : 2)
flash_attn_gqa_f16_tc_kernel(
    const uint16_t* __restrict__ q_f16,
    const uint16_t* __restrict__ k_f16,
    const uint16_t* __restrict__ v_f16,
    const uint16_t* __restrict__ gate_f16,
    float* __restrict__ out_f32,
    uint32_t seq_len,
    uint32_t kv_len,
    uint32_t past_len,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t swa_window) {
#if __CUDA_ARCH__ >= 800
  static_assert((BR == 32u || BR == 64u) && (BC == 16u || BC == 32u), "BR in {32,64}, BC in {16,32}");
  constexpr uint32_t kThreads = (BR / 16u) * 32u;
  constexpr uint32_t kDChunks = HD / 8u;       // 16 (D=128) or 32 (D=256)
  constexpr uint32_t kBcTiles = BC / 16u;      // 2 (BC=32) or 1 (BC=16)

  const uint32_t qh = blockIdx.x;
  // Reverse causal Q-tile scheduling: longest causal rows execute first to avoid tail-wave stragglers!
  const uint32_t q_tile = gridDim.y - 1u - blockIdx.y;
  const uint32_t q0 = q_tile * BR;
  if (qh >= num_q_heads || q0 >= seq_len) return;

  const uint32_t group_ratio = num_q_heads / num_kv_heads;
  const uint32_t kvh = qh / group_ratio;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;       // 0..7
  const uint32_t t = lane & 3u;       // 0..3

  const float scale_log2 = rsqrtf(static_cast<float>(HD)) * 1.4426950408889634f;
  const size_t q_stride = static_cast<size_t>(num_q_heads) * HD;
  const size_t kv_stride = static_cast<size_t>(num_kv_heads) * HD;

  // Causal & SWA active KV span for this BR-token CTA.
  const uint32_t max_q_in_cta = ((q0 + BR - 1u < seq_len) ? (q0 + BR - 1u) : (seq_len - 1u));
  const uint32_t kv_end = ((past_len + max_q_in_cta + 1u) < kv_len) ? (past_len + max_q_in_cta + 1u) : kv_len;
  const uint32_t min_pos = past_len + q0;
  const uint32_t kv_begin = (swa_window > 0u && min_pos + 1u > swa_window)
                                ? ((min_pos + 1u - swa_window) & ~(BC - 1u))
                                : 0u;

  // Zero-padding XOR-swizzled static SMEM:
  //   D=128, BR=64, BC=32: (64+32+32)*128*2B = 32.0 KiB -> 3 CTAs/SM!
  //   D=128, BR=32, BC=32: (32+32+32)*128*2B = 24.0 KiB -> 4 CTAs/SM!
  __shared__ alignas(16) uint16_t s_Q[BR][HD];
  __shared__ alignas(16) uint16_t s_K[BC][HD];
  __shared__ alignas(16) uint16_t s_V[BC][HD];

  // Stage Q tile [BR x HD] once via 16B cp.async.cg (only when active KV span is non-empty).
  if (kv_begin < kv_end) {
    for (uint32_t idx = tid; idx < BR * kDChunks; idx += kThreads) {
      const uint32_t r = idx / kDChunks;
      const uint32_t c8 = idx - r * kDChunks;
      const uint32_t swz = c8 ^ (r & 7u);
      const uint32_t gq = q0 + r;
      const bool ok = gq < seq_len;
      cp_async16z(&s_Q[r][swz * 8u],
                  q_f16 + static_cast<size_t>(ok ? gq : 0u) * q_stride + static_cast<size_t>(qh) * HD + c8 * 8u,
                  ok);
    }
    cp_async_commit();
  }

  // Online softmax state per lane's 2 rows (row0 = warp*16 + g, row1 = warp*16 + g + 8).
  const uint32_t qr0 = q0 + warp * 16u + g;
  const uint32_t qr1 = qr0 + 8u;
  const uint32_t pos0 = past_len + qr0;
  const uint32_t pos1 = past_len + qr1;

  float m0 = -FLT_MAX, m1 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f;

  float o_acc[kDChunks][4];
  #pragma unroll
  for (uint32_t d = 0u; d < kDChunks; ++d) {
    o_acc[d][0] = 0.0f; o_acc[d][1] = 0.0f; o_acc[d][2] = 0.0f; o_acc[d][3] = 0.0f;
  }

  auto issue_k = [&](uint32_t j_tile) {
    for (uint32_t idx = tid; idx < BC * kDChunks; idx += kThreads) {
      const uint32_t r = idx / kDChunks;
      const uint32_t c8 = idx - r * kDChunks;
      const uint32_t swz = c8 ^ (r & 7u);
      const uint32_t gj = j_tile + r;
      const bool ok = gj < kv_end;
      const size_t base = static_cast<size_t>(ok ? gj : 0u) * kv_stride + static_cast<size_t>(kvh) * HD + c8 * 8u;
      cp_async16z(&s_K[r][swz * 8u], k_f16 + base, ok);
    }
    cp_async_commit();
  };

  auto issue_v = [&](uint32_t j_tile) {
    for (uint32_t idx = tid; idx < BC * kDChunks; idx += kThreads) {
      const uint32_t r = idx / kDChunks;
      const uint32_t c8 = idx - r * kDChunks;
      const uint32_t swz = c8 ^ (r & 7u);
      const uint32_t gj = j_tile + r;
      const bool ok = gj < kv_end;
      const size_t base = static_cast<size_t>(ok ? gj : 0u) * kv_stride + static_cast<size_t>(kvh) * HD + c8 * 8u;
      cp_async16z(&s_V[r][swz * 8u], v_f16 + base, ok);
    }
    cp_async_commit();
  };

  if (kv_begin < kv_end) issue_k(kv_begin);

  const uint32_t q_base = warp * 16u;
  for (uint32_t j0 = kv_begin; j0 < kv_end; j0 += BC) {
    // Wait for K[j0] (and Q on first iter); all warps finished reading s_V before this barrier!
    cp_async_wait<0>();
    __syncthreads();
    issue_v(j0);

    // Step 1: S = Q[16 x HD] * K[BC x HD]^T (XOR-swizzled ldmatrix -> 0 bank conflicts!).
    float s_mat[kBcTiles * 2u][4];
    #pragma unroll
    for (uint32_t bt = 0u; bt < kBcTiles * 2u; ++bt) {
      s_mat[bt][0] = 0.0f; s_mat[bt][1] = 0.0f; s_mat[bt][2] = 0.0f; s_mat[bt][3] = 0.0f;
    }

    const uint32_t qr_ld = q_base + (lane & 15u);
    const uint32_t q_swz_mask = qr_ld & 7u;
    const uint32_t q_sub = (lane >> 4) & 1u;
    const uint32_t k_sub = (lane >> 3) & 1u;
    const uint32_t kr_lane = lane & 7u;

    #pragma unroll
    for (uint32_t kc = 0u; kc < kDChunks; kc += 2u) {
      uint32_t a[4];
      const uint32_t c8_a = (kc | q_sub) ^ q_swz_mask;
      ldmatrix_x4(a, &s_Q[qr_ld][c8_a * 8u]);
      #pragma unroll
      for (uint32_t bt = 0u; bt < kBcTiles * 2u; ++bt) {
        const uint32_t kr = bt * 8u + kr_lane;
        const uint32_t c8_b = (kc | k_sub) ^ (kr & 7u);
        uint32_t b[2];
        ldmatrix_x2(b, &s_K[kr][c8_b * 8u]);
        mma_f16_m16n8k16(s_mat[bt], a, b, s_mat[bt]);
      }
    }

    // Step 2: Online softmax over BC keys (fast branchless interior path vs causal/SWA boundary!).
    const bool warp_interior = (q0 + warp * 16u + 15u < seq_len) &&
                               (j0 + BC <= past_len + q0 + warp * 16u + 1u) &&
                               (j0 + BC <= kv_len) &&
                               (swa_window == 0u || (past_len + q0 + warp * 16u + 15u - j0) < swa_window);

    float rm0 = -FLT_MAX, rm1 = -FLT_MAX;
    if (warp_interior) {
      #pragma unroll
      for (uint32_t bt = 0u; bt < kBcTiles * 2u; ++bt) {
        s_mat[bt][0] *= scale_log2; s_mat[bt][1] *= scale_log2;
        s_mat[bt][2] *= scale_log2; s_mat[bt][3] *= scale_log2;
        rm0 = fmaxf(rm0, fmaxf(s_mat[bt][0], s_mat[bt][1]));
        rm1 = fmaxf(rm1, fmaxf(s_mat[bt][2], s_mat[bt][3]));
      }
    } else {
      auto mask_score = [&](float val, uint32_t q_idx, uint32_t q_pos, uint32_t k_pos) -> float {
        if (q_idx >= seq_len || k_pos >= kv_len || k_pos > q_pos) return -FLT_MAX;
        if (swa_window > 0u && (q_pos - k_pos) >= swa_window) return -FLT_MAX;
        return val * scale_log2;
      };
      #pragma unroll
      for (uint32_t bt = 0u; bt < kBcTiles * 2u; ++bt) {
        const uint32_t kc0 = j0 + bt * 8u + 2u * t;
        const uint32_t kc1 = kc0 + 1u;
        s_mat[bt][0] = mask_score(s_mat[bt][0], qr0, pos0, kc0);
        s_mat[bt][1] = mask_score(s_mat[bt][1], qr0, pos0, kc1);
        s_mat[bt][2] = mask_score(s_mat[bt][2], qr1, pos1, kc0);
        s_mat[bt][3] = mask_score(s_mat[bt][3], qr1, pos1, kc1);
        rm0 = fmaxf(rm0, fmaxf(s_mat[bt][0], s_mat[bt][1]));
        rm1 = fmaxf(rm1, fmaxf(s_mat[bt][2], s_mat[bt][3]));
      }
    }

    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

    const float nm0 = fmaxf(m0, rm0);
    const float nm1 = fmaxf(m1, rm1);
    const float alpha0 = (m0 > -1e30f && nm0 > -1e30f) ? fast_exp2f(m0 - nm0) : 0.0f;
    const float alpha1 = (m1 > -1e30f && nm1 > -1e30f) ? fast_exp2f(m1 - nm1) : 0.0f;

    auto safe_exp2 = [](float sv, float mv) -> float {
      return (sv > -1e30f && mv > -1e30f) ? fast_exp2f(sv - mv) : 0.0f;
    };

    uint32_t pa[kBcTiles][4];
    float rs0 = 0.0f, rs1 = 0.0f;
    if (warp_interior) {
      #pragma unroll
      for (uint32_t bi = 0u; bi < kBcTiles; ++bi) {
        const float p00 = fast_exp2f(s_mat[bi * 2u][0] - nm0), p01 = fast_exp2f(s_mat[bi * 2u][1] - nm0);
        const float p02 = fast_exp2f(s_mat[bi * 2u + 1u][0] - nm0), p03 = fast_exp2f(s_mat[bi * 2u + 1u][1] - nm0);
        const float p10 = fast_exp2f(s_mat[bi * 2u][2] - nm1), p11 = fast_exp2f(s_mat[bi * 2u][3] - nm1);
        const float p12 = fast_exp2f(s_mat[bi * 2u + 1u][2] - nm1), p13 = fast_exp2f(s_mat[bi * 2u + 1u][3] - nm1);
        rs0 += (p00 + p01) + (p02 + p03);
        rs1 += (p10 + p11) + (p12 + p13);
        const __half2 hp0 = __floats2half2_rn(p00, p01);
        const __half2 hp1 = __floats2half2_rn(p10, p11);
        const __half2 hp2 = __floats2half2_rn(p02, p03);
        const __half2 hp3 = __floats2half2_rn(p12, p13);
        pa[bi][0] = *reinterpret_cast<const uint32_t*>(&hp0);
        pa[bi][1] = *reinterpret_cast<const uint32_t*>(&hp1);
        pa[bi][2] = *reinterpret_cast<const uint32_t*>(&hp2);
        pa[bi][3] = *reinterpret_cast<const uint32_t*>(&hp3);
      }
    } else {
      #pragma unroll
      for (uint32_t bi = 0u; bi < kBcTiles; ++bi) {
        const float p00 = safe_exp2(s_mat[bi * 2u][0], nm0), p01 = safe_exp2(s_mat[bi * 2u][1], nm0);
        const float p02 = safe_exp2(s_mat[bi * 2u + 1u][0], nm0), p03 = safe_exp2(s_mat[bi * 2u + 1u][1], nm0);
        const float p10 = safe_exp2(s_mat[bi * 2u][2], nm1), p11 = safe_exp2(s_mat[bi * 2u][3], nm1);
        const float p12 = safe_exp2(s_mat[bi * 2u + 1u][2], nm1), p13 = safe_exp2(s_mat[bi * 2u + 1u][3], nm1);
        rs0 += (p00 + p01) + (p02 + p03);
        rs1 += (p10 + p11) + (p12 + p13);
        const __half2 hp0 = __floats2half2_rn(p00, p01);
        const __half2 hp1 = __floats2half2_rn(p10, p11);
        const __half2 hp2 = __floats2half2_rn(p02, p03);
        const __half2 hp3 = __floats2half2_rn(p12, p13);
        pa[bi][0] = *reinterpret_cast<const uint32_t*>(&hp0);
        pa[bi][1] = *reinterpret_cast<const uint32_t*>(&hp1);
        pa[bi][2] = *reinterpret_cast<const uint32_t*>(&hp2);
        pa[bi][3] = *reinterpret_cast<const uint32_t*>(&hp3);
      }
    }

    rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
    rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
    rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
    rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);

    if (!__all_sync(0xFFFFFFFFu, alpha0 == 1.0f && alpha1 == 1.0f)) {
      #pragma unroll
      for (uint32_t d = 0u; d < kDChunks; ++d) {
        o_acc[d][0] *= alpha0;
        o_acc[d][1] *= alpha0;
        o_acc[d][2] *= alpha1;
        o_acc[d][3] *= alpha1;
      }
    }
    l0 = l0 * alpha0 + rs0;
    l1 = l1 * alpha1 + rs1;
    m0 = nm0;
    m1 = nm1;

    // Wait for V[j0] (arrived during Q*K^T!); all warps finished reading s_K -> overlap K[j0+BC] with P*V!
    cp_async_wait<0>();
    __syncthreads();
    if (j0 + BC < kv_end) issue_k(j0 + BC);

    // Step 3: O += P[16 x BC] * V[BC x HD] via XOR-swizzled ldmatrix.x2.trans (0 bank conflicts!).
    const uint32_t vr_sub = lane & 15u;
    const uint32_t vr_swz = vr_sub & 7u;
    #pragma unroll
    for (uint32_t bi = 0u; bi < kBcTiles; ++bi) {
      const uint32_t vr = bi * 16u + vr_sub;
      #pragma unroll
      for (uint32_t d = 0u; d < kDChunks; ++d) {
        uint32_t vb[2];
        const uint32_t c8_v = d ^ vr_swz;
        ldmatrix_x2_trans(vb, &s_V[vr][c8_v * 8u]);
        mma_f16_m16n8k16(o_acc[d], pa[bi], vb, o_acc[d]);
      }
    }
  }

  // Final normalize + optional fused sigmoid output gate (MiniCPM-o 5.5) + store!
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  auto apply_gate = [](float val, const uint16_t* gp, uint32_t col) -> float {
    if (!gp) return val;
    const float gv = fp16_bits_to_f32(gp[col]);
    return val * (1.0f / (1.0f + __expf(-gv)));
  };

  if (qr0 < seq_len) {
    float* op = out_f32 + static_cast<size_t>(qr0) * q_stride + static_cast<size_t>(qh) * HD;
    const uint16_t* gp = gate_f16 ? (gate_f16 + static_cast<size_t>(qr0) * q_stride + static_cast<size_t>(qh) * HD) : nullptr;
    #pragma unroll
    for (uint32_t d = 0u; d < kDChunks; ++d) {
      const uint32_t c0 = d * 8u + 2u * t;
      const uint32_t c1 = c0 + 1u;
      op[c0] = apply_gate(o_acc[d][0] * inv_l0, gp, c0);
      op[c1] = apply_gate(o_acc[d][1] * inv_l0, gp, c1);
    }
  }
  if (qr1 < seq_len) {
    float* op = out_f32 + static_cast<size_t>(qr1) * q_stride + static_cast<size_t>(qh) * HD;
    const uint16_t* gp = gate_f16 ? (gate_f16 + static_cast<size_t>(qr1) * q_stride + static_cast<size_t>(qh) * HD) : nullptr;
    #pragma unroll
    for (uint32_t d = 0u; d < kDChunks; ++d) {
      const uint32_t c0 = d * 8u + 2u * t;
      const uint32_t c1 = c0 + 1u;
      op[c0] = apply_gate(o_acc[d][2] * inv_l1, gp, c0);
      op[c1] = apply_gate(o_acc[d][3] * inv_l1, gp, c1);
    }
  }
#else
  (void)q_f16; (void)k_f16; (void)v_f16; (void)gate_f16; (void)out_f32;
  (void)seq_len; (void)kv_len; (void)past_len; (void)num_q_heads; (void)num_kv_heads; (void)swa_window;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// 1b. Ampere sm_80+ Cooperative D-Split FlashAttention-2 TC for D = 256 (MiniCPM-o 5.5)
//     Parameterized by <BR, BC, DW> (DW in {2, 4} D-split warps per 16 Q-rows):
//     - <16, 32, 4>: 4 D-warps (128 th, 64 D-dims/warp, 32 o_acc regs/th!), 48.0 KiB SMEM -> 2 CTAs/SM = 8 warps/SM!
//                    Saturates ALL 82 SMs and all 4 SM warp schedulers even at T=128 (128 CTAs)!
//     - <32, 16, 2>: 2 Q-warps x 2 D-warps (128 th), 36.0 KiB SMEM -> 2 CTAs/SM = 8 warps/SM (2x K/V reuse at T>=512!)
//     ZERO extra barriers (reuses V-wait barrier for bank-conflict-free s_S exchange), 100% deterministic!
// ---------------------------------------------------------------------------

template <uint32_t BR, uint32_t BC, uint32_t DW>
__global__ void __launch_bounds__((BR / 16u) * DW * 32u, 2)
flash_attn_gqa_f16_tc_d256_dsplit_kernel(
    const uint16_t* __restrict__ q_f16,
    const uint16_t* __restrict__ k_f16,
    const uint16_t* __restrict__ v_f16,
    const uint16_t* __restrict__ gate_f16,
    float* __restrict__ out_f32,
    uint32_t seq_len,
    uint32_t kv_len,
    uint32_t past_len,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t swa_window) {
#if __CUDA_ARCH__ >= 800
  static_assert((BR == 16u || BR == 32u) && (BC == 16u || BC == 32u) && (DW == 2u || DW == 4u),
                "BR,BC in {16,32}, DW in {2,4}");
  constexpr uint32_t HD = 256u;
  constexpr uint32_t kQWarps = BR / 16u;
  constexpr uint32_t kThreads = kQWarps * DW * 32u;
  constexpr uint32_t kDChunks = 32u;
  constexpr uint32_t kWarpDChunks = kDChunks / DW;  // 16 (DW=2) or 8 (DW=4)
  constexpr uint32_t kBcTiles = BC / 16u;
  constexpr uint32_t kSTiles = kBcTiles * 2u;

  const uint32_t qh = blockIdx.x;
  const uint32_t q_tile = gridDim.y - 1u - blockIdx.y;
  const uint32_t q0 = q_tile * BR;
  if (qh >= num_q_heads || q0 >= seq_len) return;

  const uint32_t group_ratio = num_q_heads / num_kv_heads;
  const uint32_t kvh = qh / group_ratio;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t qw = (kQWarps > 1u) ? (warp / DW) : 0u;
  const uint32_t wd = warp & (DW - 1u);             // 0..(DW-1)
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;                     // 0..7
  const uint32_t t = lane & 3u;                     // 0..3
  const uint32_t d_chunk_base = wd * kWarpDChunks;
  const uint32_t q_warp_off = qw * 16u;

  const float scale_log2 = rsqrtf(static_cast<float>(HD)) * 1.4426950408889634f;
  const size_t q_stride = static_cast<size_t>(num_q_heads) * HD;
  const size_t kv_stride = static_cast<size_t>(num_kv_heads) * HD;

  const uint32_t max_q_in_cta = ((q0 + BR - 1u < seq_len) ? (q0 + BR - 1u) : (seq_len - 1u));
  const uint32_t kv_end = ((past_len + max_q_in_cta + 1u) < kv_len) ? (past_len + max_q_in_cta + 1u) : kv_len;
  const uint32_t min_pos = past_len + q0;
  const uint32_t kv_begin = (swa_window > 0u && min_pos + 1u > swa_window)
                                ? ((min_pos + 1u - swa_window) & ~(BC - 1u))
                                : 0u;

  __shared__ alignas(16) uint16_t s_Q[BR][HD];
  __shared__ alignas(16) uint16_t s_K[BC][HD];
  __shared__ alignas(16) uint16_t s_V[BC][HD];
  __shared__ float s_S[kQWarps][DW][kSTiles][4][32];  // stride-1 across lane -> 0 bank conflicts!

  if (kv_begin < kv_end) {
    for (uint32_t idx = tid; idx < BR * kDChunks; idx += kThreads) {
      const uint32_t r = idx / kDChunks;
      const uint32_t c8 = idx - r * kDChunks;
      const uint32_t swz = c8 ^ (r & 7u);
      const uint32_t gq = q0 + r;
      const bool ok = gq < seq_len;
      cp_async16z(&s_Q[r][swz * 8u],
                  q_f16 + static_cast<size_t>(ok ? gq : 0u) * q_stride + static_cast<size_t>(qh) * HD + c8 * 8u,
                  ok);
    }
    cp_async_commit();
  }

  const uint32_t qr0 = q0 + q_warp_off + g;
  const uint32_t qr1 = qr0 + 8u;
  const uint32_t pos0 = past_len + qr0;
  const uint32_t pos1 = past_len + qr1;

  float m0 = -FLT_MAX, m1 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f;

  float o_acc[kWarpDChunks][4];
  #pragma unroll
  for (uint32_t d = 0u; d < kWarpDChunks; ++d) {
    o_acc[d][0] = 0.0f; o_acc[d][1] = 0.0f; o_acc[d][2] = 0.0f; o_acc[d][3] = 0.0f;
  }

  auto issue_k = [&](uint32_t j_tile) {
    for (uint32_t idx = tid; idx < BC * kDChunks; idx += kThreads) {
      const uint32_t r = idx / kDChunks;
      const uint32_t c8 = idx - r * kDChunks;
      const uint32_t swz = c8 ^ (r & 7u);
      const uint32_t gj = j_tile + r;
      const bool ok = gj < kv_end;
      const size_t base = static_cast<size_t>(ok ? gj : 0u) * kv_stride + static_cast<size_t>(kvh) * HD + c8 * 8u;
      cp_async16z(&s_K[r][swz * 8u], k_f16 + base, ok);
    }
    cp_async_commit();
  };

  auto issue_v = [&](uint32_t j_tile) {
    for (uint32_t idx = tid; idx < BC * kDChunks; idx += kThreads) {
      const uint32_t r = idx / kDChunks;
      const uint32_t c8 = idx - r * kDChunks;
      const uint32_t swz = c8 ^ (r & 7u);
      const uint32_t gj = j_tile + r;
      const bool ok = gj < kv_end;
      const size_t base = static_cast<size_t>(ok ? gj : 0u) * kv_stride + static_cast<size_t>(kvh) * HD + c8 * 8u;
      cp_async16z(&s_V[r][swz * 8u], v_f16 + base, ok);
    }
    cp_async_commit();
  };

  if (kv_begin < kv_end) issue_k(kv_begin);

  const uint32_t qr_ld = q_warp_off + (lane & 15u);
  const uint32_t q_swz_mask = qr_ld & 7u;
  const uint32_t q_sub = (lane >> 4) & 1u;
  const uint32_t k_sub = (lane >> 3) & 1u;
  const uint32_t kr_lane = lane & 7u;
  const uint32_t vr_sub = lane & 15u;
  const uint32_t vr_swz = vr_sub & 7u;

  for (uint32_t j0 = kv_begin; j0 < kv_end; j0 += BC) {
    cp_async_wait<0>();
    __syncthreads();
    issue_v(j0);

    float s_mat[kSTiles][4];
    #pragma unroll
    for (uint32_t bt = 0u; bt < kSTiles; ++bt) {
      s_mat[bt][0] = 0.0f; s_mat[bt][1] = 0.0f; s_mat[bt][2] = 0.0f; s_mat[bt][3] = 0.0f;
    }

    #pragma unroll
    for (uint32_t kc = 0u; kc < kWarpDChunks; kc += 2u) {
      const uint32_t k_abs = d_chunk_base + kc;
      uint32_t a[4];
      const uint32_t c8_a = (k_abs | q_sub) ^ q_swz_mask;
      ldmatrix_x4(a, &s_Q[qr_ld][c8_a * 8u]);
      #pragma unroll
      for (uint32_t bt = 0u; bt < kSTiles; ++bt) {
        const uint32_t kr = bt * 8u + kr_lane;
        const uint32_t c8_b = (k_abs | k_sub) ^ (kr & 7u);
        uint32_t b[2];
        ldmatrix_x2(b, &s_K[kr][c8_b * 8u]);
        mma_f16_m16n8k16(s_mat[bt], a, b, s_mat[bt]);
      }
    }

    #pragma unroll
    for (uint32_t bt = 0u; bt < kSTiles; ++bt) {
      s_S[qw][wd][bt][0][lane] = s_mat[bt][0];
      s_S[qw][wd][bt][1][lane] = s_mat[bt][1];
      s_S[qw][wd][bt][2][lane] = s_mat[bt][2];
      s_S[qw][wd][bt][3][lane] = s_mat[bt][3];
    }

    cp_async_wait<0>();
    __syncthreads();
    if (j0 + BC < kv_end) issue_k(j0 + BC);

    // Deterministic fixed-order sum across all DW warps -> bit-identical softmax in every warp!
    if constexpr (DW == 2u) {
      const uint32_t peer = wd ^ 1u;
      #pragma unroll
      for (uint32_t bt = 0u; bt < kSTiles; ++bt) {
        s_mat[bt][0] += s_S[qw][peer][bt][0][lane];
        s_mat[bt][1] += s_S[qw][peer][bt][1][lane];
        s_mat[bt][2] += s_S[qw][peer][bt][2][lane];
        s_mat[bt][3] += s_S[qw][peer][bt][3][lane];
      }
    } else {
      #pragma unroll
      for (uint32_t bt = 0u; bt < kSTiles; ++bt) {
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
          s_mat[bt][k] = (s_S[qw][0][bt][k][lane] + s_S[qw][1][bt][k][lane]) +
                         (s_S[qw][2][bt][k][lane] + s_S[qw][3][bt][k][lane]);
        }
      }
    }

    const bool warp_interior = (q0 + q_warp_off + 15u < seq_len) &&
                               (j0 + BC <= past_len + q0 + q_warp_off + 1u) &&
                               (j0 + BC <= kv_len) &&
                               (swa_window == 0u || (past_len + q0 + q_warp_off + 15u - j0) < swa_window);

    float rm0 = -FLT_MAX, rm1 = -FLT_MAX;
    if (warp_interior) {
      #pragma unroll
      for (uint32_t bt = 0u; bt < kSTiles; ++bt) {
        s_mat[bt][0] *= scale_log2; s_mat[bt][1] *= scale_log2;
        s_mat[bt][2] *= scale_log2; s_mat[bt][3] *= scale_log2;
        rm0 = fmaxf(rm0, fmaxf(s_mat[bt][0], s_mat[bt][1]));
        rm1 = fmaxf(rm1, fmaxf(s_mat[bt][2], s_mat[bt][3]));
      }
    } else {
      auto mask_score = [&](float val, uint32_t q_idx, uint32_t q_pos, uint32_t k_pos) -> float {
        if (q_idx >= seq_len || k_pos >= kv_len || k_pos > q_pos) return -FLT_MAX;
        if (swa_window > 0u && (q_pos - k_pos) >= swa_window) return -FLT_MAX;
        return val * scale_log2;
      };
      #pragma unroll
      for (uint32_t bt = 0u; bt < kSTiles; ++bt) {
        const uint32_t kc0 = j0 + bt * 8u + 2u * t;
        const uint32_t kc1 = kc0 + 1u;
        s_mat[bt][0] = mask_score(s_mat[bt][0], qr0, pos0, kc0);
        s_mat[bt][1] = mask_score(s_mat[bt][1], qr0, pos0, kc1);
        s_mat[bt][2] = mask_score(s_mat[bt][2], qr1, pos1, kc0);
        s_mat[bt][3] = mask_score(s_mat[bt][3], qr1, pos1, kc1);
        rm0 = fmaxf(rm0, fmaxf(s_mat[bt][0], s_mat[bt][1]));
        rm1 = fmaxf(rm1, fmaxf(s_mat[bt][2], s_mat[bt][3]));
      }
    }

    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

    const float nm0 = fmaxf(m0, rm0);
    const float nm1 = fmaxf(m1, rm1);
    const float alpha0 = (m0 > -1e30f && nm0 > -1e30f) ? fast_exp2f(m0 - nm0) : 0.0f;
    const float alpha1 = (m1 > -1e30f && nm1 > -1e30f) ? fast_exp2f(m1 - nm1) : 0.0f;

    auto safe_exp2 = [](float sv, float mv) -> float {
      return (sv > -1e30f && mv > -1e30f) ? fast_exp2f(sv - mv) : 0.0f;
    };

    uint32_t pa[kBcTiles][4];
    float rs0 = 0.0f, rs1 = 0.0f;
    if (warp_interior) {
      #pragma unroll
      for (uint32_t bi = 0u; bi < kBcTiles; ++bi) {
        const float p00 = fast_exp2f(s_mat[bi * 2u][0] - nm0), p01 = fast_exp2f(s_mat[bi * 2u][1] - nm0);
        const float p02 = fast_exp2f(s_mat[bi * 2u + 1u][0] - nm0), p03 = fast_exp2f(s_mat[bi * 2u + 1u][1] - nm0);
        const float p10 = fast_exp2f(s_mat[bi * 2u][2] - nm1), p11 = fast_exp2f(s_mat[bi * 2u][3] - nm1);
        const float p12 = fast_exp2f(s_mat[bi * 2u + 1u][2] - nm1), p13 = fast_exp2f(s_mat[bi * 2u + 1u][3] - nm1);
        rs0 += (p00 + p01) + (p02 + p03);
        rs1 += (p10 + p11) + (p12 + p13);
        const __half2 hp0 = __floats2half2_rn(p00, p01);
        const __half2 hp1 = __floats2half2_rn(p10, p11);
        const __half2 hp2 = __floats2half2_rn(p02, p03);
        const __half2 hp3 = __floats2half2_rn(p12, p13);
        pa[bi][0] = *reinterpret_cast<const uint32_t*>(&hp0);
        pa[bi][1] = *reinterpret_cast<const uint32_t*>(&hp1);
        pa[bi][2] = *reinterpret_cast<const uint32_t*>(&hp2);
        pa[bi][3] = *reinterpret_cast<const uint32_t*>(&hp3);
      }
    } else {
      #pragma unroll
      for (uint32_t bi = 0u; bi < kBcTiles; ++bi) {
        const float p00 = safe_exp2(s_mat[bi * 2u][0], nm0), p01 = safe_exp2(s_mat[bi * 2u][1], nm0);
        const float p02 = safe_exp2(s_mat[bi * 2u + 1u][0], nm0), p03 = safe_exp2(s_mat[bi * 2u + 1u][1], nm0);
        const float p10 = safe_exp2(s_mat[bi * 2u][2], nm1), p11 = safe_exp2(s_mat[bi * 2u][3], nm1);
        const float p12 = safe_exp2(s_mat[bi * 2u + 1u][2], nm1), p13 = safe_exp2(s_mat[bi * 2u + 1u][3], nm1);
        rs0 += (p00 + p01) + (p02 + p03);
        rs1 += (p10 + p11) + (p12 + p13);
        const __half2 hp0 = __floats2half2_rn(p00, p01);
        const __half2 hp1 = __floats2half2_rn(p10, p11);
        const __half2 hp2 = __floats2half2_rn(p02, p03);
        const __half2 hp3 = __floats2half2_rn(p12, p13);
        pa[bi][0] = *reinterpret_cast<const uint32_t*>(&hp0);
        pa[bi][1] = *reinterpret_cast<const uint32_t*>(&hp1);
        pa[bi][2] = *reinterpret_cast<const uint32_t*>(&hp2);
        pa[bi][3] = *reinterpret_cast<const uint32_t*>(&hp3);
      }
    }

    rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
    rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
    rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
    rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);

    if (!__all_sync(0xFFFFFFFFu, alpha0 == 1.0f && alpha1 == 1.0f)) {
      #pragma unroll
      for (uint32_t d = 0u; d < kWarpDChunks; ++d) {
        o_acc[d][0] *= alpha0;
        o_acc[d][1] *= alpha0;
        o_acc[d][2] *= alpha1;
        o_acc[d][3] *= alpha1;
      }
    }
    l0 = l0 * alpha0 + rs0;
    l1 = l1 * alpha1 + rs1;
    m0 = nm0;
    m1 = nm1;

    #pragma unroll
    for (uint32_t bi = 0u; bi < kBcTiles; ++bi) {
      const uint32_t vr = bi * 16u + vr_sub;
      #pragma unroll
      for (uint32_t d = 0u; d < kWarpDChunks; ++d) {
        uint32_t vb[2];
        const uint32_t c8_v = (d_chunk_base + d) ^ vr_swz;
        ldmatrix_x2_trans(vb, &s_V[vr][c8_v * 8u]);
        mma_f16_m16n8k16(o_acc[d], pa[bi], vb, o_acc[d]);
      }
    }
  }

  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

  auto apply_gate = [](float val, const uint16_t* gp, uint32_t col) -> float {
    if (!gp) return val;
    const float gv = fp16_bits_to_f32(gp[col]);
    return val * (1.0f / (1.0f + __expf(-gv)));
  };

  if (qr0 < seq_len) {
    float* op = out_f32 + static_cast<size_t>(qr0) * q_stride + static_cast<size_t>(qh) * HD;
    const uint16_t* gp = gate_f16 ? (gate_f16 + static_cast<size_t>(qr0) * q_stride + static_cast<size_t>(qh) * HD) : nullptr;
    #pragma unroll
    for (uint32_t d = 0u; d < kWarpDChunks; ++d) {
      const uint32_t c0 = (d_chunk_base + d) * 8u + 2u * t;
      const uint32_t c1 = c0 + 1u;
      op[c0] = apply_gate(o_acc[d][0] * inv_l0, gp, c0);
      op[c1] = apply_gate(o_acc[d][1] * inv_l0, gp, c1);
    }
  }
  if (qr1 < seq_len) {
    float* op = out_f32 + static_cast<size_t>(qr1) * q_stride + static_cast<size_t>(qh) * HD;
    const uint16_t* gp = gate_f16 ? (gate_f16 + static_cast<size_t>(qr1) * q_stride + static_cast<size_t>(qh) * HD) : nullptr;
    #pragma unroll
    for (uint32_t d = 0u; d < kWarpDChunks; ++d) {
      const uint32_t c0 = (d_chunk_base + d) * 8u + 2u * t;
      const uint32_t c1 = c0 + 1u;
      op[c0] = apply_gate(o_acc[d][2] * inv_l1, gp, c0);
      op[c1] = apply_gate(o_acc[d][3] * inv_l1, gp, c1);
    }
  }
#else
  (void)q_f16; (void)k_f16; (void)v_f16; (void)gate_f16; (void)out_f32;
  (void)seq_len; (void)kv_len; (void)past_len; (void)num_q_heads; (void)num_kv_heads; (void)swa_window;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// 2. Ampere sm_80+ PVTC Tensor-Core FP8-KV Decode/Verify/Tree Attention (T = 1..16, D = 128 or 256)
//    Decodes OCP FP8 E4M3 K and V on-the-fly in registers (fp8_e4m3_dec4_h2, zero LUT, 2^8 scale fold),
//    executes BOTH Q*K^T and P*V on mma.m16n8k16.f16 with optional speculative tree_mask!
// ---------------------------------------------------------------------------

template <uint32_t HD>
__global__ void __launch_bounds__(32, (HD == 128u) ? 4 : 2) pvtc_attn_fp8_tc_kernel(
    const uint16_t* __restrict__ q_f16,
    const uint8_t* __restrict__ k_fp8,
    const uint16_t* __restrict__ k_scales,
    const uint8_t* __restrict__ v_fp8,
    const uint16_t* __restrict__ v_scales,
    const uint64_t* __restrict__ tree_mask,
    float* __restrict__ out_f32,
    uint32_t seq_len,
    uint32_t kv_len,
    uint32_t past_len,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t swa_window) {
#if __CUDA_ARCH__ >= 800
  const uint32_t qh = blockIdx.x;
  const uint32_t q0 = blockIdx.y * 16u;
  if (qh >= num_q_heads || q0 >= seq_len) return;

  const uint32_t group_ratio = num_q_heads / num_kv_heads;
  const uint32_t kvh = qh / group_ratio;
  const uint32_t lane = threadIdx.x;
  const uint32_t g = lane >> 2;  // 0..7
  const uint32_t t = lane & 3u;  // 0..3

  // Fold 2^8 = 256.0f into scale because fp8_e4m3_dec4_h2 outputs exact (e4m3 * 2^-8)!
  const float qk_scale = rsqrtf(static_cast<float>(HD)) * 256.0f;
  const size_t q_stride = static_cast<size_t>(num_q_heads) * HD;
  const size_t kv_stride = static_cast<size_t>(num_kv_heads) * HD;
  constexpr uint32_t kDChunks = HD / 8u;
  constexpr uint32_t kStride = HD + 8u;

  // Compact SMEM per single-warp CTA: s_Q[16][HD+8] + s_K[16][HD+8] + s_V[16][HD+8]
  // For D=128: 3 * 16 * 136 * 2B = 13.0 KiB (7 CTAs/SM!); for D=256: 25.3 KiB (3 CTAs/SM!).
  __shared__ alignas(16) uint16_t s_Q[16][kStride];
  __shared__ alignas(16) uint16_t s_K[16][kStride];
  __shared__ alignas(16) uint16_t s_V[16][kStride];
  __shared__ float s_ks[16];
  __shared__ float s_vs[16];

  for (uint32_t idx = lane; idx < 16u * (HD / 8u); idx += 32u) {
    const uint32_t r = idx / (HD / 8u);
    const uint32_t c8 = idx - r * (HD / 8u);
    const uint32_t gq = q0 + r;
    const bool ok = gq < seq_len;
    cp_async16z(&s_Q[r][c8 * 8u],
                q_f16 + static_cast<size_t>(ok ? gq : 0u) * q_stride + static_cast<size_t>(qh) * HD + c8 * 8u,
                ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncwarp();

  const uint32_t qr0 = q0 + g;
  const uint32_t qr1 = qr0 + 8u;
  const uint32_t pos0 = past_len + qr0;
  const uint32_t pos1 = past_len + qr1;
  const uint64_t tmask0 = (tree_mask && qr0 < seq_len) ? tree_mask[qr0] : 0ULL;
  const uint64_t tmask1 = (tree_mask && qr1 < seq_len) ? tree_mask[qr1] : 0ULL;

  float m0 = -FLT_MAX, m1 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f;
  float v_scale_run = 0.0f;
  float o_acc[kDChunks][4];
  #pragma unroll
  for (uint32_t d = 0u; d < kDChunks; ++d) {
    o_acc[d][0] = 0.0f; o_acc[d][1] = 0.0f; o_acc[d][2] = 0.0f; o_acc[d][3] = 0.0f;
  }

  const uint32_t max_q_in_cta = ((q0 + 15u < seq_len) ? (q0 + 15u) : (seq_len - 1u));
  // With explicit tree_mask, suffix positions up to past_len + 64 (clamped to kv_len) may be attended regardless of q0.
  const uint32_t kv_end = tree_mask
                              ? kv_len
                              : (((past_len + max_q_in_cta + 1u) < kv_len) ? (past_len + max_q_in_cta + 1u) : kv_len);

  for (uint32_t j0 = 0u; j0 < kv_end; j0 += 16u) {
    // Decode 16 FP8 K and V rows directly into FP16 SMEM using branchless fp8_e4m3_dec4_h2 (4 bytes -> 2 half2)!
    // Track running online max |v_scale| so FP16 P*vs stays in [-1, 1] for ANY finite FP16 v_scale with ZERO extra regs!
    const uint32_t gj_lane = j0 + (lane & 15u);
    const bool ok_lane = (lane < 16u) && (gj_lane < kv_end);
    const float raw_vs = ok_lane ? fp16_bits_to_f32(v_scales[static_cast<size_t>(gj_lane) * num_kv_heads + kvh]) : 0.0f;
    const float tile_max_vs = warp_max(fabsf(raw_vs));
    const bool has_prior_o = !__all_sync(0xFFFFFFFFu, l0 == 0.0f && l1 == 0.0f);
    const float new_v_scale = has_prior_o ? fmaxf(v_scale_run, tile_max_vs) : tile_max_vs;
    const float v_ratio = (has_prior_o && new_v_scale > 0.0f) ? (v_scale_run / new_v_scale) : 0.0f;
    v_scale_run = new_v_scale;
    if (lane < 16u) {
      s_ks[lane] = ok_lane ? (fp16_bits_to_f32(k_scales[static_cast<size_t>(gj_lane) * num_kv_heads + kvh]) * qk_scale) : 0.0f;
      s_vs[lane] = (new_v_scale > 0.0f) ? (raw_vs / new_v_scale) : 0.0f;
    }
    for (uint32_t idx = lane; idx < 16u * (HD / 4u); idx += 32u) {
      const uint32_t r = idx / (HD / 4u);
      const uint32_t c4 = idx - r * (HD / 4u);
      const uint32_t gj = j0 + r;
      if (gj < kv_end) {
        const size_t base = static_cast<size_t>(gj) * kv_stride + static_cast<size_t>(kvh) * HD + c4 * 4u;
        const uint32_t kw = *reinterpret_cast<const uint32_t*>(k_fp8 + base);
        const uint32_t vw = *reinterpret_cast<const uint32_t*>(v_fp8 + base);
        __half2 kh0, kh1, vh0, vh1;
        fp8_e4m3_dec4_h2(kw, kh0, kh1);
        fp8_e4m3_dec4_h2(vw, vh0, vh1);
        *reinterpret_cast<__half2*>(&s_K[r][c4 * 4u]) = kh0;
        *reinterpret_cast<__half2*>(&s_K[r][c4 * 4u + 2u]) = kh1;
        *reinterpret_cast<__half2*>(&s_V[r][c4 * 4u]) = vh0;
        *reinterpret_cast<__half2*>(&s_V[r][c4 * 4u + 2u]) = vh1;
      } else {
        *reinterpret_cast<uint64_t*>(&s_K[r][c4 * 4u]) = 0ULL;
        *reinterpret_cast<uint64_t*>(&s_V[r][c4 * 4u]) = 0ULL;
      }
    }
    __syncwarp();

    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t k0 = 0u; k0 < HD; k0 += 16u) {
      uint32_t a[4];
      a[0] = *reinterpret_cast<const uint32_t*>(&s_Q[g][k0 + t * 2u]);
      a[1] = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8u][k0 + t * 2u]);
      a[2] = *reinterpret_cast<const uint32_t*>(&s_Q[g][k0 + 8u + t * 2u]);
      a[3] = *reinterpret_cast<const uint32_t*>(&s_Q[g + 8u][k0 + 8u + t * 2u]);

      uint32_t b0[2];
      b0[0] = *reinterpret_cast<const uint32_t*>(&s_K[g][k0 + t * 2u]);
      b0[1] = *reinterpret_cast<const uint32_t*>(&s_K[g][k0 + 8u + t * 2u]);
      mma_f16_m16n8k16(s0, a, b0, s0);

      uint32_t b1[2];
      b1[0] = *reinterpret_cast<const uint32_t*>(&s_K[8u + g][k0 + t * 2u]);
      b1[1] = *reinterpret_cast<const uint32_t*>(&s_K[8u + g][k0 + 8u + t * 2u]);
      mma_f16_m16n8k16(s1, a, b1, s1);
    }

    auto mask_tree_score = [&](float val, uint32_t q_idx, uint32_t q_pos, uint64_t tm, uint32_t k_local) -> float {
      const uint32_t k_pos = j0 + k_local;
      if (q_idx >= seq_len || k_pos >= kv_len) return -FLT_MAX;
      if (tree_mask) {
        if (k_pos >= past_len) {
          const uint32_t suf = k_pos - past_len;
          if (suf >= 64u || ((tm >> suf) & 1ULL) == 0ULL) return -FLT_MAX;
        }
      } else if (k_pos > q_pos) {
        return -FLT_MAX;
      }
      if (swa_window > 0u && k_pos <= q_pos && (q_pos - k_pos) >= swa_window) return -FLT_MAX;
      return val * s_ks[k_local];
    };

    const uint32_t l0_k = 2u * t, l1_k = l0_k + 1u, l2_k = l0_k + 8u, l3_k = l1_k + 8u;
    s0[0] = mask_tree_score(s0[0], qr0, pos0, tmask0, l0_k);
    s0[1] = mask_tree_score(s0[1], qr0, pos0, tmask0, l1_k);
    s1[0] = mask_tree_score(s1[0], qr0, pos0, tmask0, l2_k);
    s1[1] = mask_tree_score(s1[1], qr0, pos0, tmask0, l3_k);

    s0[2] = mask_tree_score(s0[2], qr1, pos1, tmask1, l0_k);
    s0[3] = mask_tree_score(s0[3], qr1, pos1, tmask1, l1_k);
    s1[2] = mask_tree_score(s1[2], qr1, pos1, tmask1, l2_k);
    s1[3] = mask_tree_score(s1[3], qr1, pos1, tmask1, l3_k);

    float rm0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
    float rm1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

    const float nm0 = fmaxf(m0, rm0);
    const float nm1 = fmaxf(m1, rm1);
    const float alpha0 = (m0 > -1e30f && nm0 > -1e30f) ? __expf(m0 - nm0) : 0.0f;
    const float alpha1 = (m1 > -1e30f && nm1 > -1e30f) ? __expf(m1 - nm1) : 0.0f;

    auto safe_exp = [](float sv, float mv) -> float {
      return (sv > -1e30f && mv > -1e30f) ? __expf(sv - mv) : 0.0f;
    };

    const float p00 = safe_exp(s0[0], nm0), p01 = safe_exp(s0[1], nm0);
    const float p02 = safe_exp(s1[0], nm0), p03 = safe_exp(s1[1], nm0);
    const float p10 = safe_exp(s0[2], nm1), p11 = safe_exp(s0[3], nm1);
    const float p12 = safe_exp(s1[2], nm1), p13 = safe_exp(s1[3], nm1);

    float rs0 = (p00 + p01) + (p02 + p03);
    float rs1 = (p10 + p11) + (p12 + p13);
    rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 1);
    rs0 += __shfl_xor_sync(0xFFFFFFFFu, rs0, 2);
    rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 1);
    rs1 += __shfl_xor_sync(0xFFFFFFFFu, rs1, 2);

    const float oa0 = alpha0 * v_ratio;
    const float oa1 = alpha1 * v_ratio;
    if (!__all_sync(0xFFFFFFFFu, oa0 == 1.0f && oa1 == 1.0f)) {
      #pragma unroll
      for (uint32_t d = 0u; d < kDChunks; ++d) {
        o_acc[d][0] *= oa0; o_acc[d][1] *= oa0;
        o_acc[d][2] *= oa1; o_acc[d][3] *= oa1;
      }
    }
    l0 = l0 * alpha0 + rs0;
    l1 = l1 * alpha1 + rs1;
    m0 = nm0;
    m1 = nm1;

    // Fold normalized V-row scale (v_scale / v_scale_run in [-1, 1]) into FP16 P; accumulate straight into o_acc (0 spills!).
    const float vs0 = s_vs[l0_k], vs1 = s_vs[l1_k], vs2 = s_vs[l2_k], vs3 = s_vs[l3_k];
    const __half2 hp0 = __floats2half2_rn(p00 * vs0, p01 * vs1);
    const __half2 hp1 = __floats2half2_rn(p10 * vs0, p11 * vs1);
    const __half2 hp2 = __floats2half2_rn(p02 * vs2, p03 * vs3);
    const __half2 hp3 = __floats2half2_rn(p12 * vs2, p13 * vs3);
    const uint32_t pa[4] = {
        *reinterpret_cast<const uint32_t*>(&hp0),
        *reinterpret_cast<const uint32_t*>(&hp1),
        *reinterpret_cast<const uint32_t*>(&hp2),
        *reinterpret_cast<const uint32_t*>(&hp3)};

    #pragma unroll
    for (uint32_t d = 0u; d < kDChunks; ++d) {
      uint32_t vb[2];
      ldmatrix_x2_trans(vb, &s_V[lane & 15u][d * 8u]);
      mma_f16_m16n8k16(o_acc[d], pa, vb, o_acc[d]);
    }
    __syncwarp();
  }

  // Fold the 2^8 factor from fp8_e4m3_dec4_h2 and running v_scale_run cleanly into FP32 epilogue!
  const float inv_l0 = (l0 > 0.0f) ? (256.0f * v_scale_run / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (256.0f * v_scale_run / l1) : 0.0f;
  if (qr0 < seq_len) {
    float* op = out_f32 + static_cast<size_t>(qr0) * q_stride + static_cast<size_t>(qh) * HD;
    #pragma unroll
    for (uint32_t d = 0u; d < kDChunks; ++d) {
      op[d * 8u + 2u * t] = o_acc[d][0] * inv_l0;
      op[d * 8u + 2u * t + 1u] = o_acc[d][1] * inv_l0;
    }
  }
  if (qr1 < seq_len) {
    float* op = out_f32 + static_cast<size_t>(qr1) * q_stride + static_cast<size_t>(qh) * HD;
    #pragma unroll
    for (uint32_t d = 0u; d < kDChunks; ++d) {
      op[d * 8u + 2u * t] = o_acc[d][2] * inv_l1;
      op[d * 8u + 2u * t + 1u] = o_acc[d][3] * inv_l1;
    }
  }
#else
  (void)q_f16; (void)k_fp8; (void)k_scales; (void)v_fp8; (void)v_scales; (void)tree_mask;
  (void)out_f32; (void)seq_len; (void)kv_len; (void)past_len; (void)num_q_heads; (void)num_kv_heads; (void)swa_window;
  __trap();
#endif
}

} // namespace

// ---------------------------------------------------------------------------
// CPU FP32 Golden Reference Oracles
// ---------------------------------------------------------------------------

void flash_attn_gqa_f16_ref(const uint16_t* q_f16, const uint16_t* k_f16, const uint16_t* v_f16,
                            const uint16_t* gate_f16, float* out_f32,
                            uint32_t seq_len, uint32_t kv_len, uint32_t past_len,
                            uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
                            uint32_t swa_window) noexcept {
  const uint32_t group_ratio = num_q_heads / num_kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> scores(kv_len);
  for (uint32_t t = 0; t < seq_len; ++t) {
    const uint32_t q_pos = past_len + t;
    for (uint32_t qh = 0; qh < num_q_heads; ++qh) {
      const uint32_t kvh = qh / group_ratio;
      const uint16_t* qp = q_f16 + (static_cast<size_t>(t) * num_q_heads + qh) * head_dim;
      const uint16_t* gp = gate_f16 ? (gate_f16 + (static_cast<size_t>(t) * num_q_heads + qh) * head_dim) : nullptr;
      float* op = out_f32 + (static_cast<size_t>(t) * num_q_heads + qh) * head_dim;

      float max_s = -FLT_MAX;
      for (uint32_t j = 0; j < kv_len; ++j) {
        if (j > q_pos || (swa_window > 0u && (q_pos - j) >= swa_window)) {
          scores[j] = -FLT_MAX;
          continue;
        }
        const uint16_t* kp = k_f16 + (static_cast<size_t>(j) * num_kv_heads + kvh) * head_dim;
        double dot = 0.0;
        for (uint32_t d = 0; d < head_dim; ++d) {
          dot += static_cast<double>(fp16_bits_to_f32(qp[d])) * static_cast<double>(fp16_bits_to_f32(kp[d]));
        }
        scores[j] = static_cast<float>(dot) * scale;
        max_s = (std::max)(max_s, scores[j]);
      }

      double sum_w = 0.0;
      for (uint32_t j = 0; j < kv_len; ++j) {
        scores[j] = (scores[j] > -1e30f) ? std::exp(scores[j] - max_s) : 0.0f;
        sum_w += static_cast<double>(scores[j]);
      }
      const float inv_w = (sum_w > 0.0) ? static_cast<float>(1.0 / sum_w) : 0.0f;
      for (uint32_t d = 0; d < head_dim; ++d) {
        double acc = 0.0;
        for (uint32_t j = 0; j < kv_len; ++j) {
          if (scores[j] == 0.0f) continue;
          const uint16_t* vp = v_f16 + (static_cast<size_t>(j) * num_kv_heads + kvh) * head_dim;
          acc += static_cast<double>(scores[j]) * static_cast<double>(fp16_bits_to_f32(vp[d]));
        }
        float v = static_cast<float>(acc) * inv_w;
        if (gp) {
          const float gv = fp16_bits_to_f32(gp[d]);
          v *= 1.0f / (1.0f + std::exp(-gv));
        }
        op[d] = v;
      }
    }
  }
}

void attn_gqa_fp8_ref(const uint16_t* q_f16, const uint8_t* k_fp8, const uint16_t* k_scales,
                      const uint8_t* v_fp8, const uint16_t* v_scales, const uint64_t* tree_mask,
                      float* out_f32, uint32_t seq_len, uint32_t kv_len, uint32_t past_len,
                      uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
                      uint32_t swa_window) noexcept {
  const uint32_t group_ratio = num_q_heads / num_kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> scores(kv_len);
  for (uint32_t t = 0; t < seq_len; ++t) {
    const uint32_t q_pos = past_len + t;
    const uint64_t tm = tree_mask ? tree_mask[t] : 0ULL;
    for (uint32_t qh = 0; qh < num_q_heads; ++qh) {
      const uint32_t kvh = qh / group_ratio;
      const uint16_t* qp = q_f16 + (static_cast<size_t>(t) * num_q_heads + qh) * head_dim;
      float* op = out_f32 + (static_cast<size_t>(t) * num_q_heads + qh) * head_dim;

      float max_s = -FLT_MAX;
      for (uint32_t j = 0; j < kv_len; ++j) {
        bool masked = false;
        if (tree_mask) {
          if (j >= past_len) {
            const uint32_t suf = j - past_len;
            if (suf >= 64u || ((tm >> suf) & 1ULL) == 0ULL) masked = true;
          }
        } else if (j > q_pos) {
          masked = true;
        }
        if (!masked && swa_window > 0u && j <= q_pos && (q_pos - j) >= swa_window) masked = true;
        if (masked) { scores[j] = -FLT_MAX; continue; }

        const uint8_t* kp = k_fp8 + (static_cast<size_t>(j) * num_kv_heads + kvh) * head_dim;
        const float ks = fp16_bits_to_f32(k_scales[static_cast<size_t>(j) * num_kv_heads + kvh]);
        double dot = 0.0;
        for (uint32_t d = 0; d < head_dim; ++d) {
          dot += static_cast<double>(fp16_bits_to_f32(qp[d])) * static_cast<double>(fp8_e4m3_to_f32(kp[d]) * ks);
        }
        scores[j] = static_cast<float>(dot) * scale;
        max_s = (std::max)(max_s, scores[j]);
      }

      double sum_w = 0.0;
      for (uint32_t j = 0; j < kv_len; ++j) {
        scores[j] = (scores[j] > -1e30f) ? std::exp(scores[j] - max_s) : 0.0f;
        sum_w += static_cast<double>(scores[j]);
      }
      const float inv_w = (sum_w > 0.0) ? static_cast<float>(1.0 / sum_w) : 0.0f;
      for (uint32_t d = 0; d < head_dim; ++d) {
        double acc = 0.0;
        for (uint32_t j = 0; j < kv_len; ++j) {
          if (scores[j] == 0.0f) continue;
          const uint8_t* vp = v_fp8 + (static_cast<size_t>(j) * num_kv_heads + kvh) * head_dim;
          const float vs = fp16_bits_to_f32(v_scales[static_cast<size_t>(j) * num_kv_heads + kvh]);
          acc += static_cast<double>(scores[j]) * static_cast<double>(fp8_e4m3_to_f32(vp[d]) * vs);
        }
        op[d] = static_cast<float>(acc) * inv_w;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA Launchers
// ---------------------------------------------------------------------------

int launch_flash_attn_gqa_f16_tc(const uint16_t* d_q_f16, const uint16_t* d_k_f16,
                                 const uint16_t* d_v_f16, const uint16_t* d_gate_f16,
                                 float* d_out_f32, uint32_t seq_len, uint32_t kv_len,
                                 uint32_t past_len, uint32_t num_q_heads, uint32_t num_kv_heads,
                                 uint32_t head_dim, uint32_t swa_window, void* stream) noexcept {
  if (!d_q_f16 || !d_k_f16 || !d_v_f16 || !d_out_f32 || seq_len == 0 || kv_len == 0 ||
      num_q_heads == 0 || num_kv_heads == 0 || (num_q_heads % num_kv_heads) != 0 ||
      (head_dim != 128u && head_dim != 256u) ||
      ((reinterpret_cast<uintptr_t>(d_q_f16) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_k_f16) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_v_f16) & 15u) != 0u)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const uint64_t sm_cnt = static_cast<uint64_t>(cached_sm_count());
  if (head_dim == 128u) {
    const uint64_t ctas_br64 = static_cast<uint64_t>(num_q_heads) * ((static_cast<uint64_t>(seq_len) + 63u) / 64u);
    if (ctas_br64 < sm_cnt) {
      static std::atomic<uint32_t> fa128_32_mask{0u};
      ensure_max_smem_carveout(flash_attn_gqa_f16_tc_kernel<128u, 32u, 32u>, fa128_32_mask);
      const dim3 grid(num_q_heads, (seq_len + 31u) / 32u);
      flash_attn_gqa_f16_tc_kernel<128u, 32u, 32u><<<grid, 64, 0, s>>>(
          d_q_f16, d_k_f16, d_v_f16, d_gate_f16, d_out_f32,
          seq_len, kv_len, past_len, num_q_heads, num_kv_heads, swa_window);
    } else {
      static std::atomic<uint32_t> fa128_64_mask{0u};
      ensure_max_smem_carveout(flash_attn_gqa_f16_tc_kernel<128u, 64u, 32u>, fa128_64_mask);
      const dim3 grid(num_q_heads, (seq_len + 63u) / 64u);
      flash_attn_gqa_f16_tc_kernel<128u, 64u, 32u><<<grid, 128, 0, s>>>(
          d_q_f16, d_k_f16, d_v_f16, d_gate_f16, d_out_f32,
          seq_len, kv_len, past_len, num_q_heads, num_kv_heads, swa_window);
    }
  } else {
    const uint64_t ctas_br32 = static_cast<uint64_t>(num_q_heads) * ((static_cast<uint64_t>(seq_len) + 31u) / 32u);
    if (ctas_br32 >= sm_cnt * 2u) {
      static std::atomic<uint32_t> fa256_32_16_mask{0u};
      ensure_max_smem_carveout(flash_attn_gqa_f16_tc_d256_dsplit_kernel<32u, 16u, 2u>, fa256_32_16_mask);
      const dim3 grid(num_q_heads, (seq_len + 31u) / 32u);
      flash_attn_gqa_f16_tc_d256_dsplit_kernel<32u, 16u, 2u><<<grid, 128, 0, s>>>(
          d_q_f16, d_k_f16, d_v_f16, d_gate_f16, d_out_f32,
          seq_len, kv_len, past_len, num_q_heads, num_kv_heads, swa_window);
    } else {
      static std::atomic<uint32_t> fa256_16_32_4_mask{0u};
      ensure_max_smem_carveout(flash_attn_gqa_f16_tc_d256_dsplit_kernel<16u, 32u, 4u>, fa256_16_32_4_mask);
      const dim3 grid(num_q_heads, (seq_len + 15u) / 16u);
      flash_attn_gqa_f16_tc_d256_dsplit_kernel<16u, 32u, 4u><<<grid, 128, 0, s>>>(
          d_q_f16, d_k_f16, d_v_f16, d_gate_f16, d_out_f32,
          seq_len, kv_len, past_len, num_q_heads, num_kv_heads, swa_window);
    }
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_pvtc_attn_fp8_tc(const uint16_t* d_q_f16, const uint8_t* d_k_fp8, const uint16_t* d_k_scales,
                            const uint8_t* d_v_fp8, const uint16_t* d_v_scales, const uint64_t* d_tree_mask,
                            float* d_out_f32, uint32_t seq_len, uint32_t kv_len, uint32_t past_len,
                            uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
                            uint32_t swa_window, void* stream) noexcept {
  if (!d_q_f16 || !d_k_fp8 || !d_k_scales || !d_v_fp8 || !d_v_scales || !d_out_f32 ||
      seq_len == 0 || kv_len == 0 || num_q_heads == 0 || num_kv_heads == 0 ||
      (num_q_heads % num_kv_heads) != 0 || (head_dim != 128u && head_dim != 256u) ||
      ((reinterpret_cast<uintptr_t>(d_q_f16) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_k_fp8) & 3u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_v_fp8) & 3u) != 0u)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid(num_q_heads, (seq_len + 15u) / 16u);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (head_dim == 128u) {
    pvtc_attn_fp8_tc_kernel<128u><<<grid, 32, 0, s>>>(
        d_q_f16, d_k_fp8, d_k_scales, d_v_fp8, d_v_scales, d_tree_mask, d_out_f32,
        seq_len, kv_len, past_len, num_q_heads, num_kv_heads, swa_window);
  } else {
    pvtc_attn_fp8_tc_kernel<256u><<<grid, 32, 0, s>>>(
        d_q_f16, d_k_fp8, d_k_scales, d_v_fp8, d_v_scales, d_tree_mask, d_out_f32,
        seq_len, kv_len, past_len, num_q_heads, num_kv_heads, swa_window);
  }
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
