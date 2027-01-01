// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_gdn.hpp"
#include "internal/sm86_primitives.cuh"

#include <cmath>
#include <vector>

#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

using namespace sm86;

__device__ __forceinline__ float dev_softplus(float x) {
  return (x > 20.0f) ? x : log1pf(__expf(x));
}

// ---------------------------------------------------------------------------
// 1. Ampere sm_80+ TF32 Tensor-Core WY-Chunked GDN Prefill (C = 16, D_k = 128)
//    1 CTA = (head_v, v_tile of 32 cols), 4 warps = 128 threads, ~40 KiB static SMEM.
//    State tile S[128][32] stays 100% SMEM-resident across ALL chunks (zero DRAM reload)!
//    All O(C*Dk*Dv) matrix products run on mma.sync.aligned.m16n8k8.f32.tf32!
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128, 2) gdn_prefill_wy_tf32_dk128_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    float* __restrict__ out,
    uint32_t seq_len,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t head_v_dim,
    bool use_qk_l2norm,
    float l2_eps) {
#if __CUDA_ARCH__ >= 800
  const uint32_t vh = blockIdx.x;
  const uint32_t v0 = blockIdx.y * 32u;
  if (vh >= num_v_heads || v0 >= head_v_dim) return;

  const uint32_t group_ratio = num_v_heads / num_k_heads;
  const uint32_t kh = vh / group_ratio;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;   // 0..3
  const uint32_t lane = tid & 31u;  // 0..31
  const uint32_t g = lane >> 2;     // 0..7
  const uint32_t t = lane & 3u;     // 0..3

  const float q_scale = rsqrtf(128.0f);
  const float neg_exp_alog = -expf(a_log[vh]);
  const float dt_b = dt_bias[vh];

  // Static SMEM budget (45.25 KiB <= 48 KiB -> 2 CTAs/SM on Ampere 100 KiB SMEM!).
  // Pre-converted TF32 s_Q, s_K, s_M, s_D_tf32, s_wd_tf32 + preloaded s_V eliminate all inner cvt.tf32 & global V stalls!
  __shared__ float s_S[128][33];
  __shared__ uint32_t s_Q[16][129];
  __shared__ uint32_t s_K[16][129];
  __shared__ union {
    float ks[16][33];
    uint32_t wd_tf32[16][33];
  } s_ks_wd;
  __shared__ float s_QS[16][33];
  __shared__ float s_V[16][33];
  __shared__ float s_D[16][33];
  __shared__ uint32_t s_D_tf32[16][33];
  __shared__ float s_A[16][17];
  __shared__ uint32_t s_M_tf32[16][17];
  __shared__ float s_G[16];
  __shared__ float s_expG[16];
  __shared__ float s_beta[16];

  float* s_global = state + static_cast<size_t>(vh) * 128u * head_v_dim;
  for (uint32_t idx = tid; idx < 128u * 32u; idx += 128u) {
    const uint32_t ik = idx >> 5;
    const uint32_t iv = idx & 31u;
    const uint32_t gv = v0 + iv;
    s_S[ik][iv] = (gv < head_v_dim) ? s_global[static_cast<size_t>(ik) * head_v_dim + gv] : 0.0f;
  }
  __syncthreads();

  const size_t qk_stride = static_cast<size_t>(num_k_heads) * 128u;
  const size_t v_stride = static_cast<size_t>(num_v_heads) * head_v_dim;

  for (uint32_t t0 = 0u; t0 < seq_len; t0 += 16u) {
    const uint32_t C = (t0 + 16u <= seq_len) ? 16u : (seq_len - t0);

    // Step 1: Cooperatively load Q, K (L2-norm + TF32) AND preload V[16][32] into SMEM!
    for (uint32_t r = warp; r < 16u; r += 4u) {
      if (r < C) {
        const float* qp = q + static_cast<size_t>(t0 + r) * qk_stride + static_cast<size_t>(kh) * 128u;
        const float* kp = k + static_cast<size_t>(t0 + r) * qk_stride + static_cast<size_t>(kh) * 128u;
        const float4 qv = *reinterpret_cast<const float4*>(qp + lane * 4u);
        const float4 kv = *reinterpret_cast<const float4*>(kp + lane * 4u);
        float q_inv = q_scale;
        float k_inv = 1.0f;
        if (use_qk_l2norm) {
          const float q_ss = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
          const float k_ss = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
          q_inv = rsqrtf(q_ss + l2_eps) * q_scale;
          k_inv = rsqrtf(k_ss + l2_eps);
        }
        s_Q[r][lane * 4u + 0u] = f32_to_tf32(qv.x * q_inv);
        s_Q[r][lane * 4u + 1u] = f32_to_tf32(qv.y * q_inv);
        s_Q[r][lane * 4u + 2u] = f32_to_tf32(qv.z * q_inv);
        s_Q[r][lane * 4u + 3u] = f32_to_tf32(qv.w * q_inv);
        s_K[r][lane * 4u + 0u] = f32_to_tf32(kv.x * k_inv);
        s_K[r][lane * 4u + 1u] = f32_to_tf32(kv.y * k_inv);
        s_K[r][lane * 4u + 2u] = f32_to_tf32(kv.z * k_inv);
        s_K[r][lane * 4u + 3u] = f32_to_tf32(kv.w * k_inv);
        const uint32_t gv = v0 + lane;
        s_V[r][lane] = (gv < head_v_dim)
                           ? __ldg(v + static_cast<size_t>(t0 + r) * v_stride + static_cast<size_t>(vh) * head_v_dim + gv)
                           : 0.0f;
      } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
          s_Q[r][lane * 4u + j] = 0u;
          s_K[r][lane * 4u + j] = 0u;
        }
        s_V[r][lane] = 0.0f;
      }
    }

    // Prefix log-decay G[0..C-1], exp(G[0..C-1]), and beta[0..C-1] on warp 0.
    if (warp == 0u && lane < 16u) {
      float gv = 0.0f;
      float bv = 0.0f;
      if (lane < C) {
        const size_t idx = static_cast<size_t>(t0 + lane) * num_v_heads + vh;
        gv = neg_exp_alog * dev_softplus(a[idx] + dt_b);
        bv = 1.0f / (1.0f + __expf(-b[idx]));
      }
      float pref = gv;
      #pragma unroll
      for (int o = 1; o < 16; o <<= 1) {
        const float up = __shfl_up_sync(0x0000FFFFu, pref, o);
        if (lane >= static_cast<uint32_t>(o)) pref += up;
      }
      s_G[lane] = pref;
      s_expG[lane] = (lane < C) ? __expf(pref) : 0.0f;
      s_beta[lane] = bv;
    }
    __syncthreads();

    // Step 2: TF32 Tensor-Core products across 4 warps; store s_M pre-rounded in TF32!
    {
      const bool is_qk = (warp >= 2u);
      const uint32_t n_off = (warp & 1u) * 8u;
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll 4
      for (uint32_t kk = 0u; kk < 128u; kk += 8u) {
        uint32_t fa[4], fb[2];
        if (is_qk) {
          fa[0] = s_Q[g][kk + t];
          fa[1] = s_Q[g + 8u][kk + t];
          fa[2] = s_Q[g][kk + 4u + t];
          fa[3] = s_Q[g + 8u][kk + 4u + t];
        } else {
          fa[0] = s_K[g][kk + t];
          fa[1] = s_K[g + 8u][kk + t];
          fa[2] = s_K[g][kk + 4u + t];
          fa[3] = s_K[g + 8u][kk + 4u + t];
        }
        fb[0] = s_K[n_off + g][kk + t];
        fb[1] = s_K[n_off + g][kk + 4u + t];
        mma_tf32_m16n8k8(acc, fa, fb, acc);
      }

      const uint32_t r0 = g, r1 = g + 8u;
      const uint32_t c0 = n_off + 2u * t, c1 = c0 + 1u;
      auto apply_store = [&](uint32_t r, uint32_t c, float val) {
        if (is_qk) {
          const float mv = (r < C && c <= r) ? (__expf(s_G[r] - s_G[c]) * val) : 0.0f;
          s_M_tf32[r][c] = f32_to_tf32(mv);
        } else {
          s_A[r][c] = (r < C && c < r) ? (s_beta[r] * __expf(s_G[r] - s_G[c]) * val) : 0.0f;
        }
      };
      apply_store(r0, c0, acc[0]);
      apply_store(r0, c1, acc[1]);
      apply_store(r1, c0, acc[2]);
      apply_store(r1, c1, acc[3]);
    }

    // Step 3: TF32 Tensor-Core K * S_0 [16 x 32] and Q * S_0 [16 x 32]!
    {
      const uint32_t vc = warp * 8u;
      float ks_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float qs_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll 4
      for (uint32_t kk = 0u; kk < 128u; kk += 8u) {
        uint32_t f_k[4], f_q[4], f_s[2];
        f_k[0] = s_K[g][kk + t];
        f_k[1] = s_K[g + 8u][kk + t];
        f_k[2] = s_K[g][kk + 4u + t];
        f_k[3] = s_K[g + 8u][kk + 4u + t];

        f_q[0] = s_Q[g][kk + t];
        f_q[1] = s_Q[g + 8u][kk + t];
        f_q[2] = s_Q[g][kk + 4u + t];
        f_q[3] = s_Q[g + 8u][kk + 4u + t];

        f_s[0] = f32_to_tf32(s_S[kk + t][vc + g]);
        f_s[1] = f32_to_tf32(s_S[kk + 4u + t][vc + g]);

        mma_tf32_m16n8k8(ks_acc, f_k, f_s, ks_acc);
        mma_tf32_m16n8k8(qs_acc, f_q, f_s, qs_acc);
      }
      const uint32_t c0 = vc + 2u * t, c1 = c0 + 1u;
      s_ks_wd.ks[g][c0] = ks_acc[0];
      s_ks_wd.ks[g][c1] = ks_acc[1];
      s_ks_wd.ks[g + 8u][c0] = ks_acc[2];
      s_ks_wd.ks[g + 8u][c1] = ks_acc[3];
      s_QS[g][c0] = qs_acc[0];
      s_QS[g][c1] = qs_acc[1];
      s_QS[g + 8u][c0] = qs_acc[2];
      s_QS[g + 8u][c1] = qs_acc[3];
    }
    __syncthreads();

    // Step 4: Forward-substitution solve (I + A) * D = R in registers on warp 0 (pure SMEM s_V + s_expG!).
    // Writes BOTH s_D (for weighted decay) and pre-rounded s_D_tf32 (zero inner cvt.tf32 in Step 5!).
    if (warp == 0u) {
      const uint32_t iv = lane;
      const uint32_t gv = v0 + iv;
      float d_col[16];
      #pragma unroll
      for (uint32_t r = 0u; r < 16u; ++r) {
        if (r < C && gv < head_v_dim) {
          float rhs = s_beta[r] * fmaf(-s_expG[r], s_ks_wd.ks[r][iv], s_V[r][iv]);
          #pragma unroll
          for (uint32_t s_i = 0u; s_i < r; ++s_i) {
            rhs = fmaf(-s_A[r][s_i], d_col[s_i], rhs);
          }
          d_col[r] = rhs;
        } else {
          d_col[r] = 0.0f;
        }
        s_D[r][iv] = d_col[r];
        s_D_tf32[r][iv] = f32_to_tf32(d_col[r]);
      }
    }
    __syncthreads();

    // Step 5: TF32 Tensor-Core Output O = exp(G) * (Q * S_0) + M * D (zero inner cvt.tf32!).
    {
      const uint32_t vc = warp * 8u;
      float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll
      for (uint32_t kk = 0u; kk < 16u; kk += 8u) {
        uint32_t fm[4], fd[2];
        fm[0] = s_M_tf32[g][kk + t];
        fm[1] = s_M_tf32[g + 8u][kk + t];
        fm[2] = s_M_tf32[g][kk + 4u + t];
        fm[3] = s_M_tf32[g + 8u][kk + 4u + t];

        fd[0] = s_D_tf32[kk + t][vc + g];
        fd[1] = s_D_tf32[kk + 4u + t][vc + g];
        mma_tf32_m16n8k8(o_acc, fm, fd, o_acc);
      }
      const uint32_t r0 = g, r1 = g + 8u;
      const uint32_t c0 = vc + 2u * t, c1 = c0 + 1u;
      const float eg0 = s_expG[r0];
      const float eg1 = s_expG[r1];
      if (r0 < C) {
        float* op = out + static_cast<size_t>(t0 + r0) * v_stride + static_cast<size_t>(vh) * head_v_dim;
        if (v0 + c0 < head_v_dim) op[v0 + c0] = fmaf(eg0, s_QS[r0][c0], o_acc[0]);
        if (v0 + c1 < head_v_dim) op[v0 + c1] = fmaf(eg0, s_QS[r0][c1], o_acc[1]);
      }
      if (r1 < C) {
        float* op = out + static_cast<size_t>(t0 + r1) * v_stride + static_cast<size_t>(vh) * head_v_dim;
        if (v0 + c0 < head_v_dim) op[v0 + c0] = fmaf(eg1, s_QS[r1][c0], o_acc[2]);
        if (v0 + c1 < head_v_dim) op[v0 + c1] = fmaf(eg1, s_QS[r1][c1], o_acc[3]);
      }
    }

    // Step 6: Write TF32-rounded W_D = D * exp(G[C-1] - G[s]) into s_ks_wd.wd_tf32 -> zero inner cvt.tf32!
    const float g_last = s_G[C - 1u];
    const float decay_chunk = s_expG[C - 1u];
    for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
      const uint32_t r = idx >> 5;
      const uint32_t iv = idx & 31u;
      const float wd_v = (r < C) ? (s_D[r][iv] * __expf(g_last - s_G[r])) : 0.0f;
      s_ks_wd.wd_tf32[r][iv] = f32_to_tf32(wd_v);
    }
    __syncthreads();

    // Each warp updates 8 V-columns across all 8 K-tiles of 16 rows (zero inner cvt.tf32!).
    {
      const uint32_t vc = warp * 8u;
      const uint32_t c0 = vc + 2u * t, c1 = c0 + 1u;
      #pragma unroll
      for (uint32_t k0 = 0u; k0 < 128u; k0 += 16u) {
        float acc[4];
        acc[0] = decay_chunk * s_S[k0 + g][c0];
        acc[1] = decay_chunk * s_S[k0 + g][c1];
        acc[2] = decay_chunk * s_S[k0 + g + 8u][c0];
        acc[3] = decay_chunk * s_S[k0 + g + 8u][c1];

        #pragma unroll
        for (uint32_t s_i = 0u; s_i < 16u; s_i += 8u) {
          uint32_t fkt[4], fdw[2];
          fkt[0] = s_K[s_i + t][k0 + g];
          fkt[1] = s_K[s_i + t][k0 + g + 8u];
          fkt[2] = s_K[s_i + 4u + t][k0 + g];
          fkt[3] = s_K[s_i + 4u + t][k0 + g + 8u];

          fdw[0] = s_ks_wd.wd_tf32[s_i + t][vc + g];
          fdw[1] = s_ks_wd.wd_tf32[s_i + 4u + t][vc + g];
          mma_tf32_m16n8k8(acc, fkt, fdw, acc);
        }
        s_S[k0 + g][c0] = acc[0];
        s_S[k0 + g][c1] = acc[1];
        s_S[k0 + g + 8u][c0] = acc[2];
        s_S[k0 + g + 8u][c1] = acc[3];
      }
    }
    __syncthreads();
  }

  // Write final recurrent state tile back to global VRAM once at end of sequence!
  for (uint32_t idx = tid; idx < 128u * 32u; idx += 128u) {
    const uint32_t ik = idx >> 5;
    const uint32_t iv = idx & 31u;
    const uint32_t gv = v0 + iv;
    if (gv < head_v_dim) s_global[static_cast<size_t>(ik) * head_v_dim + gv] = s_S[ik][iv];
  }
#else
  (void)q; (void)k; (void)v; (void)a; (void)b; (void)a_log; (void)dt_bias;
  (void)state; (void)out; (void)seq_len; (void)num_k_heads; (void)num_v_heads;
  (void)head_v_dim; (void)use_qk_l2norm; (void)l2_eps;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// 2. Speculative Multi-Token GDN Decode with Conditional n_keep State Commit
//    Zero rollback overhead: state in global memory is written ONLY at t == n_keep - 1!
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(32) gdn_decode_spec_dk128_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    float* __restrict__ out,
    uint32_t seq_len,
    uint32_t n_keep,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t head_v_dim,
    bool use_qk_l2norm,
    float l2_eps) {
  const uint32_t vh = blockIdx.x;
  const uint32_t v0 = blockIdx.y * 32u;
  const uint32_t lane = threadIdx.x;
  if (vh >= num_v_heads) return;

  const uint32_t group_ratio = num_v_heads / num_k_heads;
  const uint32_t kh = vh / group_ratio;
  const float q_scale = rsqrtf(128.0f);
  const float neg_exp_alog = -expf(a_log[vh]);
  const float dt_b = dt_bias[vh];

  // Keep this V-tile's 128 x 32 state (16 KiB) in SMEM while verifying T=1..16 tokens!
  // Only write back to global memory at t == n_keep - 1!
  __shared__ float s_S[128][32];
  float* s_global = state + static_cast<size_t>(vh) * 128u * head_v_dim;
  const uint32_t gv = v0 + lane;
  const bool active_v = gv < head_v_dim;

  for (uint32_t ik = 0u; ik < 128u; ++ik) {
    s_S[ik][lane] = active_v ? s_global[static_cast<size_t>(ik) * head_v_dim + gv] : 0.0f;
  }

  const size_t qk_stride = static_cast<size_t>(num_k_heads) * 128u;
  const size_t v_stride = static_cast<size_t>(num_v_heads) * head_v_dim;

  for (uint32_t t = 0u; t < seq_len; ++t) {
    const float* qp = q + static_cast<size_t>(t) * qk_stride + static_cast<size_t>(kh) * 128u;
    const float* kp = k + static_cast<size_t>(t) * qk_stride + static_cast<size_t>(kh) * 128u;
    const float4 qv = *reinterpret_cast<const float4*>(qp + lane * 4u);
    const float4 kv = *reinterpret_cast<const float4*>(kp + lane * 4u);

    float q_inv = q_scale, k_inv = 1.0f;
    if (use_qk_l2norm) {
      const float q_ss = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
      const float k_ss = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
      q_inv = rsqrtf(q_ss + l2_eps) * q_scale;
      k_inv = rsqrtf(k_ss + l2_eps);
    }

    const float q0 = qv.x * q_inv, q1 = qv.y * q_inv, q2 = qv.z * q_inv, q3 = qv.w * q_inv;
    const float k0 = kv.x * k_inv, k1 = kv.y * k_inv, k2 = kv.z * k_inv, k3 = kv.w * k_inv;

    const size_t ab_idx = static_cast<size_t>(t) * num_v_heads + vh;
    const float beta = 1.0f / (1.0f + __expf(-b[ab_idx]));
    const float decay = __expf(neg_exp_alog * dev_softplus(a[ab_idx] + dt_b));

    // Broadcast k & q across lanes in groups of 4 via __shfl_sync (0 extra smem).
    float kv_mem = 0.0f;
    #pragma unroll
    for (int src_l = 0; src_l < 32; ++src_l) {
      const float ks0 = __shfl_sync(0xFFFFFFFFu, k0, src_l);
      const float ks1 = __shfl_sync(0xFFFFFFFFu, k1, src_l);
      const float ks2 = __shfl_sync(0xFFFFFFFFu, k2, src_l);
      const float ks3 = __shfl_sync(0xFFFFFFFFu, k3, src_l);
      const int b4 = src_l * 4;
      const float s0 = s_S[b4 + 0][lane] * decay;
      const float s1 = s_S[b4 + 1][lane] * decay;
      const float s2 = s_S[b4 + 2][lane] * decay;
      const float s3 = s_S[b4 + 3][lane] * decay;
      s_S[b4 + 0][lane] = s0;
      s_S[b4 + 1][lane] = s1;
      s_S[b4 + 2][lane] = s2;
      s_S[b4 + 3][lane] = s3;
      kv_mem = fmaf(s0, ks0, fmaf(s1, ks1, fmaf(s2, ks2, fmaf(s3, ks3, kv_mem))));
    }

    const float vv = active_v ? v[static_cast<size_t>(t) * v_stride + static_cast<size_t>(vh) * head_v_dim + gv] : 0.0f;
    const float delta = (vv - kv_mem) * beta;
    const bool do_commit = (t + 1u == n_keep) && active_v;

    float o_val = 0.0f;
    #pragma unroll
    for (int src_l = 0; src_l < 32; ++src_l) {
      const float ks0 = __shfl_sync(0xFFFFFFFFu, k0, src_l);
      const float ks1 = __shfl_sync(0xFFFFFFFFu, k1, src_l);
      const float ks2 = __shfl_sync(0xFFFFFFFFu, k2, src_l);
      const float ks3 = __shfl_sync(0xFFFFFFFFu, k3, src_l);
      const float qs0 = __shfl_sync(0xFFFFFFFFu, q0, src_l);
      const float qs1 = __shfl_sync(0xFFFFFFFFu, q1, src_l);
      const float qs2 = __shfl_sync(0xFFFFFFFFu, q2, src_l);
      const float qs3 = __shfl_sync(0xFFFFFFFFu, q3, src_l);
      const int b4 = src_l * 4;
      const float s0 = fmaf(ks0, delta, s_S[b4 + 0][lane]);
      const float s1 = fmaf(ks1, delta, s_S[b4 + 1][lane]);
      const float s2 = fmaf(ks2, delta, s_S[b4 + 2][lane]);
      const float s3 = fmaf(ks3, delta, s_S[b4 + 3][lane]);
      s_S[b4 + 0][lane] = s0;
      s_S[b4 + 1][lane] = s1;
      s_S[b4 + 2][lane] = s2;
      s_S[b4 + 3][lane] = s3;
      if (do_commit) {
        s_global[static_cast<size_t>(b4 + 0) * head_v_dim + gv] = s0;
        s_global[static_cast<size_t>(b4 + 1) * head_v_dim + gv] = s1;
        s_global[static_cast<size_t>(b4 + 2) * head_v_dim + gv] = s2;
        s_global[static_cast<size_t>(b4 + 3) * head_v_dim + gv] = s3;
      }
      o_val = fmaf(s0, qs0, fmaf(s1, qs1, fmaf(s2, qs2, fmaf(s3, qs3, o_val))));
    }
    if (active_v) {
      out[static_cast<size_t>(t) * v_stride + static_cast<size_t>(vh) * head_v_dim + gv] = o_val;
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Kimi Delta Attention (KDA) Per-Channel Decay Step (GLM-5.3, 0B smem, float4)
//    S[h, ik, iv] = exp(decay_log[h, ik]) * S[h, ik, iv] + k[h, ik] * beta[h] * (v[h, iv] - kv_mem[iv])
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128) kda_step_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decay_log,
    const float* __restrict__ beta,
    float* __restrict__ state,
    float* __restrict__ out,
    uint32_t num_heads,
    uint32_t head_k_dim,
    uint32_t head_v_dim) {
  const uint32_t h = blockIdx.x;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t iv = blockIdx.y * 128u + warp * 32u + lane;
  if (h >= num_heads || iv >= head_v_dim) return;

  const float* qh = q + static_cast<size_t>(h) * head_k_dim;
  const float* kh = k + static_cast<size_t>(h) * head_k_dim;
  const float* dh = decay_log + static_cast<size_t>(h) * head_k_dim;
  const float b_val = beta[h];
  float* sh = state + static_cast<size_t>(h) * head_k_dim * head_v_dim;

  // Pass 1: Decay per K-channel & compute kv_mem[iv] = sum_ik S_dec[ik, iv] * k[ik].
  float kv_mem = 0.0f;
  for (uint32_t ik = 0u; ik < head_k_dim; ++ik) {
    const float dec = __expf(dh[ik]);
    const float sv = sh[static_cast<size_t>(ik) * head_v_dim + iv] * dec;
    sh[static_cast<size_t>(ik) * head_v_dim + iv] = sv;
    kv_mem = fmaf(sv, kh[ik], kv_mem);
  }

  const float delta = (v[static_cast<size_t>(h) * head_v_dim + iv] - kv_mem) * b_val;

  // Pass 2: Delta update + output dot with q.
  float o_val = 0.0f;
  for (uint32_t ik = 0u; ik < head_k_dim; ++ik) {
    const float sv = fmaf(kh[ik], delta, sh[static_cast<size_t>(ik) * head_v_dim + iv]);
    sh[static_cast<size_t>(ik) * head_v_dim + iv] = sv;
    o_val = fmaf(sv, qh[ik], o_val);
  }
  out[static_cast<size_t>(h) * head_v_dim + iv] = o_val;
}

} // namespace

// ---------------------------------------------------------------------------
// CPU FP32 Golden Reference for KDA
// ---------------------------------------------------------------------------

void kda_step_ref_f32(const float* q, const float* k, const float* v,
                      const float* decay_log, const float* beta,
                      float* state, float* out,
                      uint32_t num_heads, uint32_t head_k_dim, uint32_t head_v_dim) noexcept {
  if (!q || !k || !v || !decay_log || !beta || !state || !out) return;
  for (uint32_t h = 0; h < num_heads; ++h) {
    const float* qh = q + static_cast<size_t>(h) * head_k_dim;
    const float* kh = k + static_cast<size_t>(h) * head_k_dim;
    const float* vh = v + static_cast<size_t>(h) * head_v_dim;
    const float* dh = decay_log + static_cast<size_t>(h) * head_k_dim;
    float* sh = state + static_cast<size_t>(h) * head_k_dim * head_v_dim;
    float* oh = out + static_cast<size_t>(h) * head_v_dim;
    for (uint32_t iv = 0; iv < head_v_dim; ++iv) {
      double kv_mem = 0.0;
      for (uint32_t ik = 0; ik < head_k_dim; ++ik) {
        const float sv = sh[static_cast<size_t>(ik) * head_v_dim + iv] * std::exp(dh[ik]);
        sh[static_cast<size_t>(ik) * head_v_dim + iv] = sv;
        kv_mem += static_cast<double>(sv) * static_cast<double>(kh[ik]);
      }
      const float delta = (vh[iv] - static_cast<float>(kv_mem)) * beta[h];
      double o = 0.0;
      for (uint32_t ik = 0; ik < head_k_dim; ++ik) {
        const float sv = sh[static_cast<size_t>(ik) * head_v_dim + iv] + kh[ik] * delta;
        sh[static_cast<size_t>(ik) * head_v_dim + iv] = sv;
        o += static_cast<double>(sv) * static_cast<double>(qh[ik]);
      }
      oh[iv] = static_cast<float>(o);
    }
  }
}

// ---------------------------------------------------------------------------
// CUDA Launchers
// ---------------------------------------------------------------------------

int launch_gdn_prefill_wy_tf32(const float* d_q, const float* d_k, const float* d_v,
                               const float* d_a, const float* d_b, const float* d_a_log,
                               const float* d_dt_bias, float* d_state, float* d_out,
                               uint32_t seq_len, uint32_t num_k_heads, uint32_t num_v_heads,
                               uint32_t head_k_dim, uint32_t head_v_dim,
                               bool use_qk_l2norm, float l2_eps, void* stream) noexcept {
  if (!d_q || !d_k || !d_v || !d_a || !d_b || !d_a_log || !d_dt_bias || !d_state || !d_out) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (seq_len == 0 || num_k_heads == 0 || num_v_heads == 0 || (num_v_heads % num_k_heads) != 0 ||
      head_k_dim == 0 || head_v_dim == 0 || !std::isfinite(l2_eps) || l2_eps < 0.0f) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (head_k_dim != 128u || ((reinterpret_cast<uintptr_t>(d_q) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_k) & 15u) != 0u)) {
    return launch_gdn_prefill_f32(d_q, d_k, d_v, d_a, d_b, d_a_log, d_dt_bias, d_state, d_out,
                                  seq_len, num_k_heads, num_v_heads, head_k_dim, head_v_dim,
                                  use_qk_l2norm, l2_eps, stream);
  }
  const dim3 grid(num_v_heads, (head_v_dim + 31u) / 32u);
  gdn_prefill_wy_tf32_dk128_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      d_q, d_k, d_v, d_a, d_b, d_a_log, d_dt_bias, d_state, d_out,
      seq_len, num_k_heads, num_v_heads, head_v_dim, use_qk_l2norm, l2_eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_gdn_decode_spec_f32(const float* d_q, const float* d_k, const float* d_v,
                               const float* d_a, const float* d_b, const float* d_a_log,
                               const float* d_dt_bias, float* d_state, float* d_out,
                               uint32_t seq_len, uint32_t n_keep,
                               uint32_t num_k_heads, uint32_t num_v_heads,
                               uint32_t head_k_dim, uint32_t head_v_dim,
                               bool use_qk_l2norm, float l2_eps, void* stream) noexcept {
  if (!d_q || !d_k || !d_v || !d_a || !d_b || !d_a_log || !d_dt_bias || !d_state || !d_out) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (seq_len == 0 || n_keep > seq_len || num_k_heads == 0 || num_v_heads == 0 ||
      (num_v_heads % num_k_heads) != 0 || head_k_dim != 128u || head_v_dim == 0 ||
      !std::isfinite(l2_eps) || l2_eps < 0.0f ||
      ((reinterpret_cast<uintptr_t>(d_q) & 15u) != 0u) ||
      ((reinterpret_cast<uintptr_t>(d_k) & 15u) != 0u)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid(num_v_heads, (head_v_dim + 31u) / 32u);
  gdn_decode_spec_dk128_kernel<<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(
      d_q, d_k, d_v, d_a, d_b, d_a_log, d_dt_bias, d_state, d_out,
      seq_len, n_keep, num_k_heads, num_v_heads, head_v_dim, use_qk_l2norm, l2_eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_kda_step_f32(const float* d_q, const float* d_k, const float* d_v,
                        const float* d_decay_log, const float* d_beta,
                        float* d_state, float* d_out,
                        uint32_t num_heads, uint32_t head_k_dim, uint32_t head_v_dim,
                        void* stream) noexcept {
  if (!d_q || !d_k || !d_v || !d_decay_log || !d_beta || !d_state || !d_out ||
      num_heads == 0 || head_k_dim == 0 || head_v_dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid(num_heads, (head_v_dim + 127u) / 128u);
  kda_step_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
      d_q, d_k, d_v, d_decay_log, d_beta, d_state, d_out, num_heads, head_k_dim, head_v_dim);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
