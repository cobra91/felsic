// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_qwen4_ops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace felsic::kernels {

namespace {

// Host-precomputed FP64 RoPE inverse frequencies (passed by value in cmem[0], 256 B)
// to eliminate device powf/cosf/sinf ABI stack frames across sm_86/sm_89/sm_120.
struct Qwen4InvFreq32 {
  double inv_freq[32];
};

inline Qwen4InvFreq32 make_qwen4_inv_freq(float rope_freq_base) noexcept {
  Qwen4InvFreq32 tab{};
  const double base = static_cast<double>(rope_freq_base);
  for (uint32_t j = 0; j < 32u; ++j) {
    tab.inv_freq[j] = std::pow(base, -2.0 * static_cast<double>(j) / 64.0);
  }
  return tab;
}

__device__ __forceinline__ void qwen4_reduce_sincos(double raw_angle, float& s, float& c) {
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
  const double reduced = raw_angle - kTwoPi * rint(raw_angle * kInvTwoPi);
  __sincosf(static_cast<float>(reduced), &s, &c);
}

__device__ __forceinline__ float silu_f(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
  return fmaxf(x, 0.0f) + log1pf(__expf(-fabsf(x)));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

// Race-free block sum across up to 32 warps: smem[0..31] holds per-warp sums, smem[32] holds the broadcast result.
__device__ __forceinline__ float block_sum(float v, float* smem) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = blockDim.x >> 5;
  v = warp_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  float acc = (tid < nwarps) ? smem[tid] : 0.0f;
  if (warp == 0) {
    acc = warp_sum(acc);
    if (lane == 0) smem[32] = acc;
  }
  __syncthreads();
  return smem[32];
}

// 1. Per-stream RMSNorm on H[streams, dim]
__global__ void hc_norm_streams_kernel(const float* __restrict__ H,
                                       const float* __restrict__ w,
                                       float* __restrict__ N,
                                       uint32_t dim,
                                       float eps) {
  __shared__ float smem[33];
  const uint32_t s = blockIdx.x;
  const uint32_t base = s * dim;
  float ss = 0.0f;
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = H[base + d];
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum(ss, smem) / static_cast<float>(dim) + eps);
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    N[base + d] = H[base + d] * inv * w[base + d];
  }
}

// 2. Residual inject add: H[s, d] += inject[s] * (y[d] + y2_gate * y2[d])
__global__ void hc_inject_add_kernel(float* __restrict__ H,
                                     const float* __restrict__ inject,
                                     const float* __restrict__ y,
                                     const float* __restrict__ y2,
                                     const float* __restrict__ y2_gate,
                                     uint32_t streams,
                                     uint32_t dim) {
  const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= dim) return;
  float val = y[d];
  if (y2 != nullptr) {
    const float g = (y2_gate != nullptr) ? *y2_gate : 1.0f;
    val += g * y2[d];
  }
  for (uint32_t s = 0; s < streams; ++s) {
    H[s * dim + d] += inject[s] * val;
  }
}

// 3. low = silu(down_out * 0.25f), inject = 2 * sigmoid(down_out[rank:] * 0.25f)
__global__ void hc_low_and_inject_kernel(const float* __restrict__ down_out,
                                         float* __restrict__ low,
                                         float* __restrict__ inject,
                                         uint32_t rank,
                                         uint32_t streams) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rank) {
    low[i] = silu_f(down_out[i] * 0.25f);
  } else if (inject != nullptr && i < rank + streams) {
    inject[i - rank] = 2.0f * sigmoid_f(down_out[i] * 0.25f);
  }
}

// 4. x[d] = (1/streams) * sum_s sigmoid(up_out[s, d]) * N[s, d]
__global__ void hc_mix_kernel(const float* __restrict__ up_out,
                              const float* __restrict__ N,
                              float* __restrict__ x,
                              uint32_t streams,
                              uint32_t dim) {
  const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= dim) return;
  float acc = 0.0f;
  for (uint32_t s = 0; s < streams; ++s) {
    acc += sigmoid_f(up_out[s * dim + d]) * N[s * dim + d];
  }
  x[d] = acc / static_cast<float>(streams);
}

// 5. Vector add scaled
__global__ void vec_add_scaled_kernel(float* __restrict__ dst,
                                      const float* __restrict__ src,
                                      float scale,
                                      const float* __restrict__ d_scale,
                                      uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float s = (d_scale != nullptr) ? *d_scale : scale;
  dst[i] += s * src[i];
}

// 6a. Conv1d 4-tap shift + SiLU for GDN [8192]
__global__ void gdn_conv1d_silu_kernel(const float* __restrict__ in_qkv,
                                       const float* __restrict__ conv_w,
                                       float* __restrict__ conv_state,
                                       float* __restrict__ out_qkv,
                                       uint32_t channels) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  // Shift oldest -> newest: [0] <- [1], [1] <- [2], [2] <- [3], [3] <- in_qkv[c]
  const float s0 = conv_state[1 * channels + c];
  const float s1 = conv_state[2 * channels + c];
  const float s2 = conv_state[3 * channels + c];
  const float s3 = in_qkv[c];
  conv_state[0 * channels + c] = s0;
  conv_state[1 * channels + c] = s1;
  conv_state[2 * channels + c] = s2;
  conv_state[3 * channels + c] = s3;
  const float* w = conv_w + static_cast<size_t>(c) * 4u;
  const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + s3 * w[3];
  out_qkv[c] = silu_f(y);
}

// 6b. Qwen4 GDN step: 1 block per value head (32 blocks, 128 threads = 1 row of S per thread).
// Value head vh uses key head kh = vh % 16.
__global__ void gdn_qwen4_recurrence_kernel(const float* __restrict__ qkv_conv,
                                            const float* __restrict__ z_gate,
                                            const float* __restrict__ beta_alpha,
                                            const float* __restrict__ ssm_a,
                                            const float* __restrict__ ssm_dt,
                                            const float* __restrict__ ssm_norm,
                                            float* __restrict__ state,
                                            float* __restrict__ out,
                                            float rms_eps) {
  constexpr uint32_t kKeyHeads = 16;
  constexpr uint32_t kDim = 128;
  constexpr float kQScale = 0.08838834764831845f; // 1 / sqrt(128)
  constexpr float kL2Eps = 1e-6f;

  __shared__ float s_q[kDim];
  __shared__ float s_k[kDim];
  __shared__ float s_o[kDim];
  __shared__ float smem[33];

  const uint32_t vh = blockIdx.x;
  const uint32_t kh = vh % kKeyHeads;
  const uint32_t tid = threadIdx.x; // 0..127

  // Load raw q, k and L2 normalize across 128 dims
  const float q_raw = qkv_conv[kh * kDim + tid];
  const float k_raw = qkv_conv[2048u + kh * kDim + tid];
  const float q_inv = rsqrtf(block_sum(q_raw * q_raw, smem) + kL2Eps);
  const float k_inv = rsqrtf(block_sum(k_raw * k_raw, smem) + kL2Eps);
  s_q[tid] = q_raw * q_inv * kQScale;
  s_k[tid] = k_raw * k_inv;
  __syncthreads();

  const float beta = sigmoid_f(beta_alpha[vh]);
  const float alpha_raw = beta_alpha[32u + vh];
  const float decay = expf(ssm_a[vh] * softplus_f(alpha_raw + ssm_dt[vh]));

  // State row for (vh, v_row = tid): S[vh, tid, 0..127] — float4 vectorized (4x fewer load/store ops!)
  float4* s_row4 = reinterpret_cast<float4*>(state + (static_cast<size_t>(vh) * kDim + tid) * kDim);
  const float4* k4 = reinterpret_cast<const float4*>(s_k);
  const float4* q4 = reinterpret_cast<const float4*>(s_q);
  float sk = 0.0f;
#pragma unroll 4
  for (uint32_t j = 0; j < (kDim >> 2); ++j) {
    float4 sv = s_row4[j];
    sv.x *= decay;
    sv.y *= decay;
    sv.z *= decay;
    sv.w *= decay;
    s_row4[j] = sv;
    const float4 kv = k4[j];
    sk = fmaf(sv.x, kv.x, fmaf(sv.y, kv.y, fmaf(sv.z, kv.z, fmaf(sv.w, kv.w, sk))));
  }
  const float v_val = qkv_conv[4096u + vh * kDim + tid];
  const float delta = beta * (v_val - sk);
  float o_val = 0.0f;
#pragma unroll 4
  for (uint32_t j = 0; j < (kDim >> 2); ++j) {
    float4 sv = s_row4[j];
    const float4 kv = k4[j];
    const float4 qv = q4[j];
    sv.x = fmaf(delta, kv.x, sv.x);
    sv.y = fmaf(delta, kv.y, sv.y);
    sv.z = fmaf(delta, kv.z, sv.z);
    sv.w = fmaf(delta, kv.w, sv.w);
    s_row4[j] = sv;
    o_val = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, fmaf(sv.w, qv.w, o_val))));
  }
  s_o[tid] = o_val;
  __syncthreads();

  const float o_inv = rsqrtf(block_sum(o_val * o_val, smem) / static_cast<float>(kDim) + rms_eps);
  const float z = z_gate[vh * kDim + tid];
  out[vh * kDim + tid] = (s_o[tid] * o_inv * ssm_norm[tid]) * sigmoid_f(z);
}

// 7. Single-token Qwen4 Full Attention (16 Q heads, 2 KV heads, head_dim=256, NEOX partial RoPE 64/256).
// Step 7a: normalize & RoPE K, store K/V into cache (0 B stack / 0 B spills).
__global__ void qwen4_kv_prep_kernel(const float* __restrict__ k_in,
                                     const float* __restrict__ v_in,
                                     const float* __restrict__ k_norm,
                                     float* __restrict__ k_cache,
                                     float* __restrict__ v_cache,
                                     uint32_t pos,
                                     Qwen4InvFreq32 freq_tab,
                                     float rms_eps) {
  constexpr uint32_t kHeadDim = 256;
  constexpr uint32_t kRotaryHalf = 32; // 64 rotary dims paired (i, i + 32)
  __shared__ float smem[33];
  __shared__ float s_k[kHeadDim];

  const uint32_t kh = blockIdx.x; // 0..1
  const uint32_t tid = threadIdx.x; // 0..255
  const float kv = k_in[kh * kHeadDim + tid];
  const float inv = rsqrtf(block_sum(kv * kv, smem) / static_cast<float>(kHeadDim) + rms_eps);
  s_k[tid] = kv * inv * k_norm[tid];
  __syncthreads();

  float out_k = s_k[tid];
  if (tid < 2u * kRotaryHalf) {
    const uint32_t i = (tid < kRotaryHalf) ? tid : (tid - kRotaryHalf);
    float sn = 0.0f, c = 1.0f;
    qwen4_reduce_sincos(static_cast<double>(pos) * freq_tab.inv_freq[i], sn, c);
    if (tid < kRotaryHalf) {
      out_k = fmaf(s_k[i], c, -s_k[i + kRotaryHalf] * sn);
    } else {
      out_k = fmaf(s_k[i], sn, s_k[tid] * c);
    }
  }

  const size_t dst = static_cast<size_t>(pos) * 512u + kh * kHeadDim + tid;
  k_cache[dst] = out_k;
  v_cache[dst] = v_in[kh * kHeadDim + tid];
}

// Step 7b: 1 block per query head (16 blocks, 256 threads, 0 B stack / 0 B spills).
__global__ void qwen4_attn_decode_kernel(const float* __restrict__ q_gate,
                                         const float* __restrict__ q_norm,
                                         const float* __restrict__ k_cache,
                                         const float* __restrict__ v_cache,
                                         float* __restrict__ out,
                                         uint32_t pos,
                                         Qwen4InvFreq32 freq_tab,
                                         float rms_eps) {
  constexpr uint32_t kHeadDim = 256;
  constexpr uint32_t kRotaryHalf = 32;
  constexpr float kAttnScale = 0.0625f; // 1 / sqrt(256)
  __shared__ float smem[33];
  __shared__ float s_q[kHeadDim];

  const uint32_t qh = blockIdx.x; // 0..15
  const uint32_t kh = qh / 8u;    // GQA 16:2
  const uint32_t tid = threadIdx.x; // 0..255

  const float* head_base = q_gate + static_cast<size_t>(qh) * 512u;
  const float q_raw = head_base[tid];
  const float q_inv = rsqrtf(block_sum(q_raw * q_raw, smem) / static_cast<float>(kHeadDim) + rms_eps);
  s_q[tid] = q_raw * q_inv * q_norm[tid];
  __syncthreads();

  float q_rot = s_q[tid];
  if (tid < 2u * kRotaryHalf) {
    const uint32_t i = (tid < kRotaryHalf) ? tid : (tid - kRotaryHalf);
    float sn = 0.0f, c = 1.0f;
    qwen4_reduce_sincos(static_cast<double>(pos) * freq_tab.inv_freq[i], sn, c);
    if (tid < kRotaryHalf) {
      q_rot = fmaf(s_q[i], c, -s_q[i + kRotaryHalf] * sn);
    } else {
      q_rot = fmaf(s_q[i], sn, s_q[tid] * c);
    }
  }

  // Online softmax over t = 0..pos
  float m = -1e30f;
  float l = 0.0f;
  float acc = 0.0f;
  const uint32_t seq_len = pos + 1u;
  for (uint32_t t = 0; t < seq_len; ++t) {
    const size_t base = static_cast<size_t>(t) * 512u + kh * kHeadDim;
    const float sc = block_sum(q_rot * __ldg(k_cache + base + tid), smem) * kAttnScale;
    const float m_new = fmaxf(m, sc);
    const float alpha = __expf(m - m_new);
    const float p = __expf(sc - m_new);
    acc = fmaf(acc, alpha, p * __ldg(v_cache + base + tid));
    l = fmaf(l, alpha, p);
    m = m_new;
  }
  const float gate = sigmoid_f(head_base[kHeadDim + tid]);
  out[qh * kHeadDim + tid] = (acc / fmaxf(l, 1e-12f)) * gate;
}

// 8. PLE N-gram mix kernel (blk.1): 4 blocks (1 per stream), 256 threads.
__global__ void ple_mix_kernel(float* __restrict__ H,
                               const float* __restrict__ ple_key,
                               const float* __restrict__ ple_val,
                               const float* __restrict__ norm_key,
                               const float* __restrict__ norm_query,
                               const float* __restrict__ norm_conv,
                               const float* __restrict__ conv_w,
                               float* __restrict__ b_hist,
                               uint32_t pos,
                               float rms_eps) {
  constexpr uint32_t kDim = 2048;
  constexpr uint32_t kWide = 8192;
  constexpr uint32_t kRing = 10;
  constexpr float kInvSqrtD = 0.02209708691207961f; // 1 / sqrt(2048)
  __shared__ float smem[33];

  const uint32_t s = blockIdx.x;
  const uint32_t off = s * kDim;

  float p_ss = 0.0f, h_ss = 0.0f;
  for (uint32_t d = threadIdx.x; d < kDim; d += blockDim.x) {
    const float pv = ple_key[off + d];
    const float hv = H[off + d];
    p_ss += pv * pv;
    h_ss += hv * hv;
  }
  const float p_inv = rsqrtf(block_sum(p_ss, smem) / static_cast<float>(kDim) + rms_eps);
  const float h_inv = rsqrtf(block_sum(h_ss, smem) / static_cast<float>(kDim) + rms_eps);

  float dot_kq = 0.0f;
  for (uint32_t d = threadIdx.x; d < kDim; d += blockDim.x) {
    const float K = ple_key[off + d] * p_inv * norm_key[off + d];
    const float Q = H[off + d] * h_inv * norm_query[off + d];
    dot_kq += K * Q;
  }
  const float g = block_sum(dot_kq, smem) * kInvSqrtD;
  const float sg = (g >= 0.0f ? 1.0f : -1.0f) * sqrtf(fmaxf(fabsf(g), 1e-6f));
  const float a = sigmoid_f(sg);

  float a_ss = 0.0f;
  for (uint32_t d = threadIdx.x; d < kDim; d += blockDim.x) {
    const float av = a * ple_val[d];
    a_ss += av * av;
  }
  const float a_inv = rsqrtf(block_sum(a_ss, smem) / static_cast<float>(kDim) + rms_eps);

  const uint32_t cur_slot = pos % kRing;
  for (uint32_t d = threadIdx.x; d < kDim; d += blockDim.x) {
    const float av = a * ple_val[d];
    const float bv = av * a_inv * norm_conv[off + d];
    b_hist[cur_slot * kWide + off + d] = bv;
  }
  __syncthreads();

  const float b0_ok = (pos >= 9u) ? 1.0f : 0.0f;
  const float b1_ok = (pos >= 6u) ? 1.0f : 0.0f;
  const float b2_ok = (pos >= 3u) ? 1.0f : 0.0f;
  const uint32_t s0 = (pos >= 9u) ? ((pos - 9u) % kRing) : 0u;
  const uint32_t s1 = (pos >= 6u) ? ((pos - 6u) % kRing) : 0u;
  const uint32_t s2 = (pos >= 3u) ? ((pos - 3u) % kRing) : 0u;

  for (uint32_t d = threadIdx.x; d < kDim; d += blockDim.x) {
    const uint32_t idx = off + d;
    const float* w = conv_w + static_cast<size_t>(idx) * 4u;
    const float conv_val =
        w[0] * (b0_ok * b_hist[s0 * kWide + idx]) +
        w[1] * (b1_ok * b_hist[s1 * kWide + idx]) +
        w[2] * (b2_ok * b_hist[s2 * kWide + idx]) +
        w[3] * b_hist[cur_slot * kWide + idx];
    H[idx] += (a * ple_val[d]) + silu_f(conv_val);
  }
}

// 9. GPU argmax (race-free 2-stage 128-block -> 1-block with caller-owned scratch,
//    plus 1-block fallback; exact lowest-index tie-break, safe for NaN/-Inf)
__global__ void argmax_f32_1block_kernel(const float* __restrict__ logits, uint32_t n, int32_t* __restrict__ out_idx) {
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  float best_v = -INFINITY;
  int32_t best_i = 0x7FFFFFFF;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = logits[i];
    if (v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
      best_v = v;
      best_i = static_cast<int32_t>(i);
    }
  }
  s_val[threadIdx.x] = best_v;
  s_idx[threadIdx.x] = best_i;
  __syncthreads();
  for (uint32_t stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      if (s_val[threadIdx.x + stride] > s_val[threadIdx.x] ||
          (s_val[threadIdx.x + stride] == s_val[threadIdx.x] &&
           s_idx[threadIdx.x + stride] < s_idx[threadIdx.x])) {
        s_val[threadIdx.x] = s_val[threadIdx.x + stride];
        s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) *out_idx = (s_idx[0] == 0x7FFFFFFF) ? 0 : s_idx[0];
}

__global__ void argmax_stage1_kernel(const float* __restrict__ logits, uint32_t n,
                                     float* __restrict__ part_vals,
                                     int32_t* __restrict__ part_idxs) {
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  float best_v = -INFINITY;
  int32_t best_i = 0x7FFFFFFF;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride_g = gridDim.x * blockDim.x;
  for (uint32_t i = tid; i < n; i += stride_g) {
    const float v = logits[i];
    if (v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
      best_v = v;
      best_i = static_cast<int32_t>(i);
    }
  }
  s_val[threadIdx.x] = best_v;
  s_idx[threadIdx.x] = best_i;
  __syncthreads();
  for (uint32_t stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      if (s_val[threadIdx.x + stride] > s_val[threadIdx.x] ||
          (s_val[threadIdx.x + stride] == s_val[threadIdx.x] &&
           s_idx[threadIdx.x + stride] < s_idx[threadIdx.x])) {
        s_val[threadIdx.x] = s_val[threadIdx.x + stride];
        s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    part_vals[blockIdx.x] = s_val[0];
    part_idxs[blockIdx.x] = s_idx[0];
  }
}

__global__ void argmax_stage2_kernel(const float* __restrict__ part_vals,
                                     const int32_t* __restrict__ part_idxs,
                                     uint32_t blocks,
                                     int32_t* __restrict__ out_idx) {
  __shared__ float s_val[128];
  __shared__ int32_t s_idx[128];
  const uint32_t t = threadIdx.x;
  s_val[t] = (t < blocks) ? part_vals[t] : -INFINITY;
  s_idx[t] = (t < blocks) ? part_idxs[t] : 0x7FFFFFFF;
  __syncthreads();
  for (uint32_t stride = 64; stride > 0; stride >>= 1) {
    if (t < stride) {
      if (s_val[t + stride] > s_val[t] ||
          (s_val[t + stride] == s_val[t] && s_idx[t + stride] < s_idx[t])) {
        s_val[t] = s_val[t + stride];
        s_idx[t] = s_idx[t + stride];
      }
    }
    __syncthreads();
  }
  if (t == 0) *out_idx = (s_idx[0] == 0x7FFFFFFF) ? 0 : s_idx[0];
}

__global__ void sigmoid_scalar_kernel(float* __restrict__ x) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *x = sigmoid_f(*x);
  }
}

__global__ void qwen4_kv_prep_dpos_kernel(const float* __restrict__ k_in,
                                          const float* __restrict__ v_in,
                                          const float* __restrict__ k_norm,
                                          float* __restrict__ k_cache,
                                          float* __restrict__ v_cache,
                                          const uint32_t* __restrict__ d_pos,
                                          uint32_t max_seq,
                                          Qwen4InvFreq32 freq_tab,
                                          float rms_eps) {
  constexpr uint32_t kHeadDim = 256;
  constexpr uint32_t kRotaryHalf = 32;
  const uint32_t pos = *d_pos;
  if (pos >= max_seq) return;
  __shared__ float smem[33];
  __shared__ float s_k[kHeadDim];
  const uint32_t kh = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const float kv = k_in[kh * kHeadDim + tid];
  const float inv = rsqrtf(block_sum(kv * kv, smem) / static_cast<float>(kHeadDim) + rms_eps);
  s_k[tid] = kv * inv * k_norm[tid];
  __syncthreads();
  float out_k = s_k[tid];
  if (tid < 2u * kRotaryHalf) {
    const uint32_t i = (tid < kRotaryHalf) ? tid : (tid - kRotaryHalf);
    float sn = 0.0f, c = 1.0f;
    qwen4_reduce_sincos(static_cast<double>(pos) * freq_tab.inv_freq[i], sn, c);
    if (tid < kRotaryHalf) {
      out_k = fmaf(s_k[i], c, -s_k[i + kRotaryHalf] * sn);
    } else {
      out_k = fmaf(s_k[i], sn, s_k[tid] * c);
    }
  }
  const size_t dst = static_cast<size_t>(pos) * 512u + kh * kHeadDim + tid;
  k_cache[dst] = out_k;
  v_cache[dst] = v_in[kh * kHeadDim + tid];
}

__global__ void qwen4_attn_decode_dpos_kernel(const float* __restrict__ q_gate,
                                              const float* __restrict__ q_norm,
                                              const float* __restrict__ k_cache,
                                              const float* __restrict__ v_cache,
                                              float* __restrict__ out,
                                              const uint32_t* __restrict__ d_pos,
                                              uint32_t max_seq,
                                              Qwen4InvFreq32 freq_tab,
                                              float rms_eps) {
  constexpr uint32_t kHeadDim = 256;
  constexpr uint32_t kRotaryHalf = 32;
  constexpr float kAttnScale = 0.0625f;
  const uint32_t pos = *d_pos;
  if (pos >= max_seq) return;
  __shared__ float smem[33];
  __shared__ float s_q[kHeadDim];
  const uint32_t qh = blockIdx.x;
  const uint32_t kh = qh / 8u;
  const uint32_t tid = threadIdx.x;
  const float* head_base = q_gate + static_cast<size_t>(qh) * 512u;
  const float q_raw = head_base[tid];
  const float q_inv = rsqrtf(block_sum(q_raw * q_raw, smem) / static_cast<float>(kHeadDim) + rms_eps);
  s_q[tid] = q_raw * q_inv * q_norm[tid];
  __syncthreads();
  float q_rot = s_q[tid];
  if (tid < 2u * kRotaryHalf) {
    const uint32_t i = (tid < kRotaryHalf) ? tid : (tid - kRotaryHalf);
    float sn = 0.0f, c = 1.0f;
    qwen4_reduce_sincos(static_cast<double>(pos) * freq_tab.inv_freq[i], sn, c);
    if (tid < kRotaryHalf) {
      q_rot = fmaf(s_q[i], c, -s_q[i + kRotaryHalf] * sn);
    } else {
      q_rot = fmaf(s_q[i], sn, s_q[tid] * c);
    }
  }
  float m = -1e30f;
  float l = 0.0f;
  float acc = 0.0f;
  const uint32_t seq_len = pos + 1u;
  for (uint32_t t = 0; t < seq_len; ++t) {
    const size_t base = static_cast<size_t>(t) * 512u + kh * kHeadDim;
    const float sc = block_sum(q_rot * __ldg(k_cache + base + tid), smem) * kAttnScale;
    const float m_new = fmaxf(m, sc);
    const float alpha = __expf(m - m_new);
    const float p = __expf(sc - m_new);
    acc = fmaf(acc, alpha, p * __ldg(v_cache + base + tid));
    l = fmaf(l, alpha, p);
    m = m_new;
  }
  const float gate = sigmoid_f(head_base[kHeadDim + tid]);
  out[qh * kHeadDim + tid] = (acc / fmaxf(l, 1e-12f)) * gate;
}

__global__ void ple_mix_dpos_kernel(float* __restrict__ H,
                                    const float* __restrict__ ple_key,
                                    const float* __restrict__ ple_val,
                                    const float* __restrict__ norm_key,
                                    const float* __restrict__ norm_query,
                                    const float* __restrict__ norm_conv,
                                    const float* __restrict__ conv_w,
                                    float* __restrict__ b_hist,
                                    const uint32_t* __restrict__ d_pos,
                                    float rms_eps) {
  constexpr uint32_t kDim = 2048;
  constexpr uint32_t kWide = 8192;
  constexpr uint32_t kRing = 10;
  constexpr float kInvSqrtD = 0.02209708691207961f;
  const uint32_t pos = *d_pos;
  __shared__ float smem[33];
  const uint32_t s = blockIdx.x;
  const uint32_t off = s * kDim;
  float p_ss = 0.0f, h_ss = 0.0f;
  for (uint32_t d = threadIdx.x; d < kDim; d += blockDim.x) {
    const float pv = ple_key[off + d];
    const float hv = H[off + d];
    p_ss += pv * pv;
    h_ss += hv * hv;
  }
  const float p_inv = rsqrtf(block_sum(p_ss, smem) / static_cast<float>(kDim) + rms_eps);
  const float h_inv = rsqrtf(block_sum(h_ss, smem) / static_cast<float>(kDim) + rms_eps);
  float dot_kq = 0.0f;
  for (uint32_t d = threadIdx.x; d < kDim; d += blockDim.x) {
    const float K = ple_key[off + d] * p_inv * norm_key[off + d];
    const float Q = H[off + d] * h_inv * norm_query[off + d];
    dot_kq += K * Q;
  }
  const float g = block_sum(dot_kq, smem) * kInvSqrtD;
  const float sg = (g >= 0.0f ? 1.0f : -1.0f) * sqrtf(fmaxf(fabsf(g), 1e-6f));
  const float a = sigmoid_f(sg);
  float a_ss = 0.0f;
  for (uint32_t d = threadIdx.x; d < kDim; d += blockDim.x) {
    const float av = a * ple_val[d];
    a_ss += av * av;
  }
  const float a_inv = rsqrtf(block_sum(a_ss, smem) / static_cast<float>(kDim) + rms_eps);
  const uint32_t cur_slot = pos % kRing;
  for (uint32_t d = threadIdx.x; d < kDim; d += blockDim.x) {
    const float av = a * ple_val[d];
    b_hist[cur_slot * kWide + off + d] = av * a_inv * norm_conv[off + d];
  }
  __syncthreads();
  const float b0_ok = (pos >= 9u) ? 1.0f : 0.0f;
  const float b1_ok = (pos >= 6u) ? 1.0f : 0.0f;
  const float b2_ok = (pos >= 3u) ? 1.0f : 0.0f;
  const uint32_t s0 = (pos >= 9u) ? ((pos - 9u) % kRing) : 0u;
  const uint32_t s1 = (pos >= 6u) ? ((pos - 6u) % kRing) : 0u;
  const uint32_t s2 = (pos >= 3u) ? ((pos - 3u) % kRing) : 0u;
  for (uint32_t d = threadIdx.x; d < kDim; d += blockDim.x) {
    const uint32_t idx = off + d;
    const float* w = conv_w + static_cast<size_t>(idx) * 4u;
    const float conv_val =
        w[0] * (b0_ok * b_hist[s0 * kWide + idx]) +
        w[1] * (b1_ok * b_hist[s1 * kWide + idx]) +
        w[2] * (b2_ok * b_hist[s2 * kWide + idx]) +
        w[3] * b_hist[cur_slot * kWide + idx];
    H[idx] += (a * ple_val[d]) + silu_f(conv_val);
  }
}

// Quantized KV cache group blocks (4-byte aligned, 32 elements per group = 1 warp).
struct alignas(4) KvBlockQ8 {
  uint16_t d_f16;
  uint16_t pad;
  int8_t qs[32];
};
static_assert(sizeof(KvBlockQ8) == 36, "KvBlockQ8 size");

struct alignas(4) KvBlockQ5 {
  uint16_t d_f16;
  uint16_t pad;
  uint32_t qh;
  uint8_t qs[16];
};
static_assert(sizeof(KvBlockQ5) == 24, "KvBlockQ5 size");

struct alignas(4) KvBlockQ4 {
  uint16_t d_f16;
  uint16_t pad;
  uint8_t qs[16];
};
static_assert(sizeof(KvBlockQ4) == 20, "KvBlockQ4 size");

__device__ __forceinline__ float warp_max_abs_kv(float v) {
  float a = fabsf(v);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, off));
  }
  return a;
}

template <Qwen4KvType kKvType>
__device__ __forceinline__ void store_kv_head_256(void* __restrict__ cache,
                                                  uint32_t pos,
                                                  uint32_t kh,
                                                  uint32_t tid,
                                                  float val) {
  if constexpr (kKvType == Qwen4KvType::FP32) {
    float* dst = static_cast<float*>(cache) + static_cast<size_t>(pos) * 512u + kh * 256u;
    dst[tid] = val;
  } else if constexpr (kKvType == Qwen4KvType::FP16) {
    __half* dst = static_cast<__half*>(cache) + static_cast<size_t>(pos) * 512u + kh * 256u;
    dst[tid] = __float2half_rn(val);
  } else {
    const uint32_t g = tid >> 5;
    const uint32_t lane = tid & 31u;
    if constexpr (kKvType == Qwen4KvType::Q8_0) {
    KvBlockQ8* blk = static_cast<KvBlockQ8*>(cache) + static_cast<size_t>(pos) * 16u + kh * 8u + g;
    const float amax = warp_max_abs_kv(val);
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(val * inv_d)));
    if (lane == 0u) {
      blk->d_f16 = __half_as_ushort(__float2half_rn(d));
      blk->pad = 0u;
    }
    blk->qs[lane] = static_cast<int8_t>(qi);
  } else if constexpr (kKvType == Qwen4KvType::Q5_0) {
    KvBlockQ5* blk = static_cast<KvBlockQ5*>(cache) + static_cast<size_t>(pos) * 16u + kh * 8u + g;
    const float amax = warp_max_abs_kv(val);
    const float d = amax / 15.0f;
    const float inv_d = (amax > 0.0f) ? (15.0f / amax) : 0.0f;
    const uint32_t u = static_cast<uint32_t>(max(-16, min(15, __float2int_rn(val * inv_d))) + 16);
    const uint32_t qh = __ballot_sync(0xFFFFFFFFu, (u >> 4) & 1u);
    const uint32_t lo = u & 0x0Fu;
    const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, lo, 16);
    if (lane == 0u) {
      blk->d_f16 = __half_as_ushort(__float2half_rn(d));
      blk->pad = 0u;
      blk->qh = qh;
    }
    if (lane < 16u) {
      blk->qs[lane] = static_cast<uint8_t>(lo | (hi << 4));
    }
  } else {
    // Qwen4KvType::Q4_0
    KvBlockQ4* blk = static_cast<KvBlockQ4*>(cache) + static_cast<size_t>(pos) * 16u + kh * 8u + g;
    const float amax = warp_max_abs_kv(val);
    const float d = amax / 7.0f;
    const float inv_d = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    const uint32_t u = static_cast<uint32_t>(max(-8, min(7, __float2int_rn(val * inv_d))) + 8);
    const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, u, 16);
    if (lane == 0u) {
      blk->d_f16 = __half_as_ushort(__float2half_rn(d));
      blk->pad = 0u;
    }
    if (lane < 16u) {
      blk->qs[lane] = static_cast<uint8_t>(u | (hi << 4));
    }
    }
  }
}

template <Qwen4KvType kKvType>
__device__ __forceinline__ float load_kv_head_256(const void* __restrict__ cache,
                                                  uint32_t t,
                                                  uint32_t kh,
                                                  uint32_t tid) {
  if constexpr (kKvType == Qwen4KvType::FP32) {
    const float* src = static_cast<const float*>(cache) + static_cast<size_t>(t) * 512u + kh * 256u;
    return __ldg(src + tid);
  } else if constexpr (kKvType == Qwen4KvType::FP16) {
    const __half* src = static_cast<const __half*>(cache) + static_cast<size_t>(t) * 512u + kh * 256u;
    return __half2float(__ldg(src + tid));
  } else {
    const uint32_t g = tid >> 5;
    const uint32_t lane = tid & 31u;
    if constexpr (kKvType == Qwen4KvType::Q8_0) {
    const KvBlockQ8* blk = static_cast<const KvBlockQ8*>(cache) + static_cast<size_t>(t) * 16u + kh * 8u + g;
    const float d = __half2float(__ushort_as_half(__ldg(&blk->d_f16)));
    return d * static_cast<float>(__ldg(&blk->qs[lane]));
  } else if constexpr (kKvType == Qwen4KvType::Q5_0) {
    const KvBlockQ5* blk = static_cast<const KvBlockQ5*>(cache) + static_cast<size_t>(t) * 16u + kh * 8u + g;
    const float d = __half2float(__ushort_as_half(__ldg(&blk->d_f16)));
    const uint32_t qh = __ldg(&blk->qh);
    const uint8_t packed = __ldg(&blk->qs[lane & 15u]);
    const uint32_t nib = (lane < 16u) ? (packed & 0x0Fu) : ((packed >> 4) & 0x0Fu);
    const int q = static_cast<int>(nib | (((qh >> lane) & 1u) << 4)) - 16;
    return d * static_cast<float>(q);
  } else {
    // Qwen4KvType::Q4_0
    const KvBlockQ4* blk = static_cast<const KvBlockQ4*>(cache) + static_cast<size_t>(t) * 16u + kh * 8u + g;
    const float d = __half2float(__ushort_as_half(__ldg(&blk->d_f16)));
    const uint8_t packed = __ldg(&blk->qs[lane & 15u]);
    const int nib = static_cast<int>((lane < 16u) ? (packed & 0x0Fu) : ((packed >> 4) & 0x0Fu));
    return d * static_cast<float>(nib - 8);
    }
  }
}

template <Qwen4KvType kKvType>
__global__ void qwen4_kv_prep_quant_kernel(const float* __restrict__ k_in,
                                           const float* __restrict__ v_in,
                                           const float* __restrict__ k_norm,
                                           void* __restrict__ k_cache,
                                           void* __restrict__ v_cache,
                                           uint32_t pos,
                                           Qwen4InvFreq32 freq_tab,
                                           float rms_eps) {
  constexpr uint32_t kHeadDim = 256;
  constexpr uint32_t kRotaryHalf = 32;
  __shared__ float smem[33];
  __shared__ float s_k[kHeadDim];

  const uint32_t kh = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const float kv = k_in[kh * kHeadDim + tid];
  const float inv = rsqrtf(block_sum(kv * kv, smem) / static_cast<float>(kHeadDim) + rms_eps);
  s_k[tid] = kv * inv * k_norm[tid];
  __syncthreads();

  float out_k = s_k[tid];
  if (tid < 2u * kRotaryHalf) {
    const uint32_t i = (tid < kRotaryHalf) ? tid : (tid - kRotaryHalf);
    float sn = 0.0f, c = 1.0f;
    qwen4_reduce_sincos(static_cast<double>(pos) * freq_tab.inv_freq[i], sn, c);
    if (tid < kRotaryHalf) {
      out_k = fmaf(s_k[i], c, -s_k[i + kRotaryHalf] * sn);
    } else {
      out_k = fmaf(s_k[i], sn, s_k[tid] * c);
    }
  }
  store_kv_head_256<kKvType>(k_cache, pos, kh, tid, out_k);
  store_kv_head_256<kKvType>(v_cache, pos, kh, tid, v_in[kh * kHeadDim + tid]);
}

template <Qwen4KvType kKvType>
__global__ void qwen4_kv_prep_quant_dpos_kernel(const float* __restrict__ k_in,
                                                const float* __restrict__ v_in,
                                                const float* __restrict__ k_norm,
                                                void* __restrict__ k_cache,
                                                void* __restrict__ v_cache,
                                                const uint32_t* __restrict__ d_pos,
                                                uint32_t max_seq,
                                                Qwen4InvFreq32 freq_tab,
                                                float rms_eps) {
  const uint32_t pos = *d_pos;
  if (pos >= max_seq) return;
  constexpr uint32_t kHeadDim = 256;
  constexpr uint32_t kRotaryHalf = 32;
  __shared__ float smem[33];
  __shared__ float s_k[kHeadDim];

  const uint32_t kh = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const float kv = k_in[kh * kHeadDim + tid];
  const float inv = rsqrtf(block_sum(kv * kv, smem) / static_cast<float>(kHeadDim) + rms_eps);
  s_k[tid] = kv * inv * k_norm[tid];
  __syncthreads();

  float out_k = s_k[tid];
  if (tid < 2u * kRotaryHalf) {
    const uint32_t i = (tid < kRotaryHalf) ? tid : (tid - kRotaryHalf);
    float sn = 0.0f, c = 1.0f;
    qwen4_reduce_sincos(static_cast<double>(pos) * freq_tab.inv_freq[i], sn, c);
    if (tid < kRotaryHalf) {
      out_k = fmaf(s_k[i], c, -s_k[i + kRotaryHalf] * sn);
    } else {
      out_k = fmaf(s_k[i], sn, s_k[tid] * c);
    }
  }
  store_kv_head_256<kKvType>(k_cache, pos, kh, tid, out_k);
  store_kv_head_256<kKvType>(v_cache, pos, kh, tid, v_in[kh * kHeadDim + tid]);
}

template <Qwen4KvType kKvType>
__device__ __forceinline__ void attn_online_range(const void* __restrict__ k_cache,
                                                  const void* __restrict__ v_cache,
                                                  uint32_t t_begin,
                                                  uint32_t t_end,
                                                  uint32_t kh,
                                                  uint32_t tid,
                                                  float q_rot,
                                                  float* smem,
                                                  float& m,
                                                  float& l,
                                                  float& acc) {
  constexpr float kAttnScale = 0.0625f;
  for (uint32_t t = t_begin; t < t_end; ++t) {
    const float k_val = load_kv_head_256<kKvType>(k_cache, t, kh, tid);
    const float sc = block_sum(q_rot * k_val, smem) * kAttnScale;
    const float m_new = fmaxf(m, sc);
    const float alpha = __expf(m - m_new);
    const float p = __expf(sc - m_new);
    const float v_val = load_kv_head_256<kKvType>(v_cache, t, kh, tid);
    acc = fmaf(acc, alpha, p * v_val);
    l = fmaf(l, alpha, p);
    m = m_new;
  }
}

template <Qwen4KvType kKvType>
__device__ __forceinline__ void attn_sparse_or_full(const void* __restrict__ k_cache,
                                                    const void* __restrict__ v_cache,
                                                    uint32_t seq_len,
                                                    uint32_t attn_budget,
                                                    uint32_t kh,
                                                    uint32_t tid,
                                                    float q_rot,
                                                    float* smem,
                                                    float* s_page_scores,
                                                    uint32_t* s_top_pages,
                                                    float& m,
                                                    float& l,
                                                    float& acc) {
  if (attn_budget == 0u || seq_len <= attn_budget || attn_budget < 256u) {
    attn_online_range<kKvType>(k_cache, v_cache, 0u, seq_len, kh, tid, q_rot, smem, m, l, acc);
    return;
  }
  // Content-aware 2-tier sparse page indexer (exact budget, O(budget) KV reads at 32K+ context):
  //   - Sinks: [0, 64)
  //   - Retrieved mid-context pages: up to 8 highest-scoring 64-tok pages (<= 512 tokens)
  //   - Local window: [local_start, seq_len) filling the remainder of attn_budget
  constexpr uint32_t kPage = 64u;
  constexpr uint32_t kSink = 64u;
  constexpr uint32_t kMaxPages = 512u;
  const uint32_t max_ret_pages = min(8u, (attn_budget - kSink) / (2u * kPage));
  const uint32_t local_len = attn_budget - kSink - max_ret_pages * kPage;
  const uint32_t local_start = (seq_len > local_len) ? (seq_len - local_len) : kSink;

  // 1. Attention sinks [0, kSink)
  attn_online_range<kKvType>(k_cache, v_cache, 0u, kSink, kh, tid, q_rot, smem, m, l, acc);

  // 2. Score middle pages [kSink, local_start) via center-token representative K
  const uint32_t mid_len = (local_start > kSink) ? (local_start - kSink) : 0u;
  const uint32_t n_pages = min(kMaxPages, (mid_len + kPage - 1u) / kPage);
  if (n_pages > 0u && max_ret_pages > 0u) {
    for (uint32_t p = 0u; p < n_pages; ++p) {
      const uint32_t p_start = kSink + p * kPage;
      const uint32_t p_end = min(local_start, p_start + kPage);
      const uint32_t rep_t = p_start + ((p_end - p_start) >> 1);
      const float k_rep = load_kv_head_256<kKvType>(k_cache, rep_t, kh, tid);
      const float sc = block_sum(q_rot * k_rep, smem);
      if (tid == 0u) s_page_scores[p] = sc;
    }
    __syncthreads();
    const uint32_t k_sel = min(max_ret_pages, n_pages);
    if (tid == 0u) {
      for (uint32_t s = 0u; s < k_sel; ++s) {
        float best_v = -1e30f;
        uint32_t best_p = 0u;
        for (uint32_t p = 0u; p < n_pages; ++p) {
          if (s_page_scores[p] > best_v) {
            best_v = s_page_scores[p];
            best_p = p;
          }
        }
        s_top_pages[s] = best_p;
        s_page_scores[best_p] = -1e31f;
      }
    }
    __syncthreads();
    for (uint32_t s = 0u; s < k_sel; ++s) {
      const uint32_t p_start = kSink + s_top_pages[s] * kPage;
      const uint32_t p_end = min(local_start, p_start + kPage);
      attn_online_range<kKvType>(k_cache, v_cache, p_start, p_end, kh, tid, q_rot, smem, m, l, acc);
    }
  }

  // 3. Recent local window [local_start, seq_len)
  attn_online_range<kKvType>(k_cache, v_cache, local_start, seq_len, kh, tid, q_rot, smem, m, l, acc);
}

template <Qwen4KvType kKvType>
__global__ void qwen4_attn_decode_quant_kernel(const float* __restrict__ q_gate,
                                               const float* __restrict__ q_norm,
                                               const void* __restrict__ k_cache,
                                               const void* __restrict__ v_cache,
                                               float* __restrict__ out,
                                               uint32_t pos,
                                               uint32_t attn_budget,
                                               Qwen4InvFreq32 freq_tab,
                                               float rms_eps) {
  constexpr uint32_t kHeadDim = 256;
  constexpr uint32_t kRotaryHalf = 32;
  __shared__ float smem[33];
  __shared__ float s_q[kHeadDim];
  __shared__ float s_page_scores[512];
  __shared__ uint32_t s_top_pages[8];

  const uint32_t qh = blockIdx.x;
  const uint32_t kh = qh / 8u;
  const uint32_t tid = threadIdx.x;

  const float* head_base = q_gate + static_cast<size_t>(qh) * 512u;
  const float q_raw = head_base[tid];
  const float q_inv = rsqrtf(block_sum(q_raw * q_raw, smem) / static_cast<float>(kHeadDim) + rms_eps);
  s_q[tid] = q_raw * q_inv * q_norm[tid];
  __syncthreads();

  float q_rot = s_q[tid];
  if (tid < 2u * kRotaryHalf) {
    const uint32_t i = (tid < kRotaryHalf) ? tid : (tid - kRotaryHalf);
    float sn = 0.0f, c = 1.0f;
    qwen4_reduce_sincos(static_cast<double>(pos) * freq_tab.inv_freq[i], sn, c);
    if (tid < kRotaryHalf) {
      q_rot = fmaf(s_q[i], c, -s_q[i + kRotaryHalf] * sn);
    } else {
      q_rot = fmaf(s_q[i], sn, s_q[tid] * c);
    }
  }

  float m = -1e30f;
  float l = 0.0f;
  float acc = 0.0f;
  attn_sparse_or_full<kKvType>(k_cache, v_cache, pos + 1u, attn_budget, kh, tid, q_rot,
                               smem, s_page_scores, s_top_pages, m, l, acc);
  const float gate = sigmoid_f(head_base[kHeadDim + tid]);
  out[qh * kHeadDim + tid] = (acc / fmaxf(l, 1e-12f)) * gate;
}

template <Qwen4KvType kKvType>
__global__ void qwen4_attn_decode_quant_dpos_kernel(const float* __restrict__ q_gate,
                                                    const float* __restrict__ q_norm,
                                                    const void* __restrict__ k_cache,
                                                    const void* __restrict__ v_cache,
                                                    float* __restrict__ out,
                                                    const uint32_t* __restrict__ d_pos,
                                                    uint32_t max_seq,
                                                    uint32_t attn_budget,
                                                    Qwen4InvFreq32 freq_tab,
                                                    float rms_eps) {
  const uint32_t pos = *d_pos;
  if (pos >= max_seq) return;
  constexpr uint32_t kHeadDim = 256;
  constexpr uint32_t kRotaryHalf = 32;
  __shared__ float smem[33];
  __shared__ float s_q[kHeadDim];
  __shared__ float s_page_scores[512];
  __shared__ uint32_t s_top_pages[8];

  const uint32_t qh = blockIdx.x;
  const uint32_t kh = qh / 8u;
  const uint32_t tid = threadIdx.x;

  const float* head_base = q_gate + static_cast<size_t>(qh) * 512u;
  const float q_raw = head_base[tid];
  const float q_inv = rsqrtf(block_sum(q_raw * q_raw, smem) / static_cast<float>(kHeadDim) + rms_eps);
  s_q[tid] = q_raw * q_inv * q_norm[tid];
  __syncthreads();

  float q_rot = s_q[tid];
  if (tid < 2u * kRotaryHalf) {
    const uint32_t i = (tid < kRotaryHalf) ? tid : (tid - kRotaryHalf);
    float sn = 0.0f, c = 1.0f;
    qwen4_reduce_sincos(static_cast<double>(pos) * freq_tab.inv_freq[i], sn, c);
    if (tid < kRotaryHalf) {
      q_rot = fmaf(s_q[i], c, -s_q[i + kRotaryHalf] * sn);
    } else {
      q_rot = fmaf(s_q[i], sn, s_q[tid] * c);
    }
  }

  float m = -1e30f;
  float l = 0.0f;
  float acc = 0.0f;
  attn_sparse_or_full<kKvType>(k_cache, v_cache, pos + 1u, attn_budget, kh, tid, q_rot,
                               smem, s_page_scores, s_top_pages, m, l, acc);
  const float gate = sigmoid_f(head_base[kHeadDim + tid]);
  out[qh * kHeadDim + tid] = (acc / fmaxf(l, 1e-12f)) * gate;
}

template <Qwen4KvType kKvType>
__global__ void qwen4_kv_prep_quant_batch_kernel(const float* __restrict__ k_in,
                                                 const float* __restrict__ v_in,
                                                 const float* __restrict__ k_norm,
                                                 void* __restrict__ k_cache,
                                                 void* __restrict__ v_cache,
                                                 const uint32_t* __restrict__ d_pos,
                                                 uint32_t max_seq,
                                                 Qwen4InvFreq32 freq_tab,
                                                 float rms_eps) {
  constexpr uint32_t kHeadDim = 256u;
  constexpr uint32_t kRotaryHalf = 32u;
  __shared__ float smem[33];
  __shared__ float s_k[kHeadDim];
  __shared__ float s_v[kHeadDim];

  const uint32_t kh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t pos = d_pos[t];
  if (pos >= max_seq) return;
  const uint32_t tid = threadIdx.x;
  const float kv = k_in[static_cast<size_t>(t) * 512u + kh * kHeadDim + tid];
  const float inv = rsqrtf(block_sum(kv * kv, smem) / static_cast<float>(kHeadDim) + rms_eps);
  s_k[tid] = kv * inv * k_norm[tid];
  __syncthreads();

  float out_k = s_k[tid];
  if (tid < 2u * kRotaryHalf) {
    const uint32_t i = (tid < kRotaryHalf) ? tid : (tid - kRotaryHalf);
    float sn = 0.0f, c = 1.0f;
    qwen4_reduce_sincos(static_cast<double>(pos) * freq_tab.inv_freq[i], sn, c);
    if (tid < kRotaryHalf) {
      out_k = fmaf(s_k[i], c, -s_k[i + kRotaryHalf] * sn);
    } else {
      out_k = fmaf(s_k[i], sn, s_k[tid] * c);
    }
  }
  store_kv_head_256<kKvType>(k_cache, pos, kh, tid, out_k);
  store_kv_head_256<kKvType>(v_cache, pos, kh, tid, v_in[static_cast<size_t>(t) * 512u + kh * kHeadDim + tid]);
}

template <Qwen4KvType kKvType>
__global__ void qwen4_attn_prefill_quant_batch_kernel(const float* __restrict__ q_gate,
                                                      const float* __restrict__ q_norm,
                                                      const void* __restrict__ k_cache,
                                                      const void* __restrict__ v_cache,
                                                      float* __restrict__ out,
                                                      const uint32_t* __restrict__ d_pos,
                                                      uint32_t max_seq,
                                                      uint32_t attn_budget,
                                                      Qwen4InvFreq32 freq_tab,
                                                      float rms_eps) {
  constexpr uint32_t kHeadDim = 256u;
  constexpr uint32_t kRotaryHalf = 32u;
  __shared__ float smem[33];
  __shared__ float s_q[kHeadDim];
  __shared__ float s_page_scores[512];
  __shared__ uint32_t s_top_pages[8];

  const uint32_t qh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t pos = d_pos[t];
  if (pos >= max_seq) return;
  const uint32_t kh = qh / 8u;
  const uint32_t tid = threadIdx.x;

  const float* head_base = q_gate + static_cast<size_t>(t) * 8192u + static_cast<size_t>(qh) * 512u;
  const float q_raw = head_base[tid];
  const float q_inv = rsqrtf(block_sum(q_raw * q_raw, smem) / static_cast<float>(kHeadDim) + rms_eps);
  s_q[tid] = q_raw * q_inv * q_norm[tid];
  __syncthreads();

  float q_rot = s_q[tid];
  if (tid < 2u * kRotaryHalf) {
    const uint32_t i = (tid < kRotaryHalf) ? tid : (tid - kRotaryHalf);
    float sn = 0.0f, c = 1.0f;
    qwen4_reduce_sincos(static_cast<double>(pos) * freq_tab.inv_freq[i], sn, c);
    if (tid < kRotaryHalf) {
      q_rot = fmaf(s_q[i], c, -s_q[i + kRotaryHalf] * sn);
    } else {
      q_rot = fmaf(s_q[i], sn, s_q[tid] * c);
    }
  }

  float m = -1e30f;
  float l = 0.0f;
  float acc = 0.0f;
  attn_sparse_or_full<kKvType>(k_cache, v_cache, pos + 1u, attn_budget, kh, tid, q_rot,
                               smem, s_page_scores, s_top_pages, m, l, acc);
  const float gate = sigmoid_f(head_base[kHeadDim + tid]);
  out[static_cast<size_t>(t) * 4096u + qh * kHeadDim + tid] = (acc / fmaxf(l, 1e-12f)) * gate;
}

} // namespace

int launch_qwen4_attn_step_kv(const float* d_q_gate,
                              const float* d_k,
                              const float* d_v,
                              const float* d_q_norm,
                              const float* d_k_norm,
                              void* d_k_cache,
                              void* d_v_cache,
                              float* d_out,
                              uint32_t pos,
                              uint32_t max_seq,
                              Qwen4KvType kv_type,
                              float rope_freq_base,
                              float rms_eps,
                              void* stream,
                              uint32_t attn_budget) noexcept {
  if (!d_q_gate || !d_k || !d_v || !d_q_norm || !d_k_norm || !d_k_cache || !d_v_cache || !d_out) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (pos >= max_seq || !std::isfinite(rope_freq_base) || rope_freq_base <= 0.0f ||
      !std::isfinite(rms_eps) || rms_eps < 0.0f) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const Qwen4InvFreq32 freq_tab = make_qwen4_inv_freq(rope_freq_base);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  auto dispatch = [&](auto tag) -> int {
    constexpr Qwen4KvType kT = decltype(tag)::value;
    qwen4_kv_prep_quant_kernel<kT><<<2, 256, 0, s>>>(d_k, d_v, d_k_norm, d_k_cache, d_v_cache, pos, freq_tab, rms_eps);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    qwen4_attn_decode_quant_kernel<kT><<<16, 256, 0, s>>>(d_q_gate, d_q_norm, d_k_cache, d_v_cache, d_out, pos, attn_budget, freq_tab, rms_eps);
    return static_cast<int>(cudaGetLastError());
  };
  switch (kv_type) {
    case Qwen4KvType::FP32: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::FP32>{});
    case Qwen4KvType::FP16: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::FP16>{});
    case Qwen4KvType::Q8_0: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::Q8_0>{});
    case Qwen4KvType::Q5_0: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::Q5_0>{});
    case Qwen4KvType::Q4_0: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::Q4_0>{});
    default: return static_cast<int>(cudaErrorInvalidValue);
  }
}

int launch_qwen4_attn_step_dpos_kv(const float* d_q_gate,
                                   const float* d_k,
                                   const float* d_v,
                                   const float* d_q_norm,
                                   const float* d_k_norm,
                                   void* d_k_cache,
                                   void* d_v_cache,
                                   float* d_out,
                                   const uint32_t* d_pos,
                                   uint32_t max_seq,
                                   Qwen4KvType kv_type,
                                   float rope_freq_base,
                                   float rms_eps,
                                   void* stream,
                                   uint32_t attn_budget) noexcept {
  if (!d_q_gate || !d_k || !d_v || !d_q_norm || !d_k_norm || !d_k_cache || !d_v_cache || !d_out || !d_pos ||
      !std::isfinite(rope_freq_base) || rope_freq_base <= 0.0f ||
      !std::isfinite(rms_eps) || rms_eps < 0.0f) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const Qwen4InvFreq32 freq_tab = make_qwen4_inv_freq(rope_freq_base);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  auto dispatch = [&](auto tag) -> int {
    constexpr Qwen4KvType kT = decltype(tag)::value;
    qwen4_kv_prep_quant_dpos_kernel<kT><<<2, 256, 0, s>>>(d_k, d_v, d_k_norm, d_k_cache, d_v_cache, d_pos, max_seq, freq_tab, rms_eps);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    qwen4_attn_decode_quant_dpos_kernel<kT><<<16, 256, 0, s>>>(d_q_gate, d_q_norm, d_k_cache, d_v_cache, d_out, d_pos, max_seq, attn_budget, freq_tab, rms_eps);
    return static_cast<int>(cudaGetLastError());
  };
  switch (kv_type) {
    case Qwen4KvType::FP32: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::FP32>{});
    case Qwen4KvType::FP16: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::FP16>{});
    case Qwen4KvType::Q8_0: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::Q8_0>{});
    case Qwen4KvType::Q5_0: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::Q5_0>{});
    case Qwen4KvType::Q4_0: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::Q4_0>{});
    default: return static_cast<int>(cudaErrorInvalidValue);
  }
}

int launch_qwen4_attn_prefill_kv(const float* d_q_gate,
                                 const float* d_k,
                                 const float* d_v,
                                 const float* d_q_norm,
                                 const float* d_k_norm,
                                 void* d_k_cache,
                                 void* d_v_cache,
                                 float* d_out,
                                 const uint32_t* d_pos,
                                 uint32_t m_tokens,
                                 uint32_t max_seq,
                                 Qwen4KvType kv_type,
                                 float rope_freq_base,
                                 float rms_eps,
                                 void* stream,
                                 uint32_t attn_budget) noexcept {
  if (!d_q_gate || !d_k || !d_v || !d_q_norm || !d_k_norm || !d_k_cache || !d_v_cache ||
      !d_out || !d_pos || m_tokens == 0u ||
      !std::isfinite(rope_freq_base) || rope_freq_base <= 0.0f ||
      !std::isfinite(rms_eps) || rms_eps < 0.0f) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const Qwen4InvFreq32 freq_tab = make_qwen4_inv_freq(rope_freq_base);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  auto dispatch = [&](auto tag) -> int {
    constexpr Qwen4KvType kT = decltype(tag)::value;
    qwen4_kv_prep_quant_batch_kernel<kT><<<dim3(2u, m_tokens), 256, 0, s>>>(
        d_k, d_v, d_k_norm, d_k_cache, d_v_cache, d_pos, max_seq, freq_tab, rms_eps);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    qwen4_attn_prefill_quant_batch_kernel<kT><<<dim3(16u, m_tokens), 256, 0, s>>>(
        d_q_gate, d_q_norm, d_k_cache, d_v_cache, d_out, d_pos, max_seq, attn_budget, freq_tab, rms_eps);
    return static_cast<int>(cudaGetLastError());
  };
  switch (kv_type) {
    case Qwen4KvType::FP32: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::FP32>{});
    case Qwen4KvType::FP16: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::FP16>{});
    case Qwen4KvType::Q8_0: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::Q8_0>{});
    case Qwen4KvType::Q5_0: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::Q5_0>{});
    case Qwen4KvType::Q4_0: return dispatch(std::integral_constant<Qwen4KvType, Qwen4KvType::Q4_0>{});
    default: return static_cast<int>(cudaErrorInvalidValue);
  }
}

int launch_hc_norm_streams_f32(const float* d_H, const float* d_w, float* d_N,
                               uint32_t streams, uint32_t dim, float eps,
                               void* stream) noexcept {
  if (!d_H || !d_w || !d_N || streams == 0 || dim == 0) return static_cast<int>(cudaErrorInvalidValue);
  hc_norm_streams_kernel<<<streams, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_H, d_w, d_N, dim, eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_hc_inject_add_f32(float* d_H, const float* d_inject,
                             const float* d_y, const float* d_y2, const float* d_y2_gate,
                             uint32_t streams, uint32_t dim, void* stream) noexcept {
  if (!d_H || !d_inject || !d_y || streams == 0 || dim == 0) return static_cast<int>(cudaErrorInvalidValue);
  const uint32_t grid = (dim + 255u) / 256u;
  hc_inject_add_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_H, d_inject, d_y, d_y2, d_y2_gate, streams, dim);
  return static_cast<int>(cudaGetLastError());
}

int launch_hc_low_and_inject_f32(const float* d_down_out, float* d_low, float* d_inject,
                                 uint32_t rank, uint32_t streams, void* stream) noexcept {
  if (!d_down_out || !d_low || rank == 0) return static_cast<int>(cudaErrorInvalidValue);
  const uint32_t total = rank + (d_inject ? streams : 0u);
  const uint32_t grid = (total + 255u) / 256u;
  hc_low_and_inject_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_down_out, d_low, d_inject, rank, streams);
  return static_cast<int>(cudaGetLastError());
}

int launch_hc_mix_f32(const float* d_up_out, const float* d_N, float* d_x,
                      uint32_t streams, uint32_t dim, void* stream) noexcept {
  if (!d_up_out || !d_N || !d_x || streams == 0 || dim == 0) return static_cast<int>(cudaErrorInvalidValue);
  const uint32_t grid = (dim + 255u) / 256u;
  hc_mix_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_up_out, d_N, d_x, streams, dim);
  return static_cast<int>(cudaGetLastError());
}

int launch_vec_add_scaled_f32(float* d_dst, const float* d_src, float scale, const float* d_scale,
                              uint32_t n, void* stream) noexcept {
  if (!d_dst || !d_src || n == 0) return static_cast<int>(cudaErrorInvalidValue);
  const uint32_t grid = (n + 255u) / 256u;
  vec_add_scaled_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(d_dst, d_src, scale, d_scale, n);
  return static_cast<int>(cudaGetLastError());
}

int launch_gdn_qwen4_step_f32(const float* d_qkv_gate,
                              const float* d_beta_alpha,
                              const float* d_conv_w,
                              const float* d_ssm_a,
                              const float* d_ssm_dt,
                              const float* d_ssm_norm,
                              float* d_conv_state,
                              float* d_state,
                              float* d_qkv_scratch,
                              float* d_out,
                              float rms_eps,
                              void* stream) noexcept {
  if (!d_qkv_gate || !d_beta_alpha || !d_conv_w || !d_ssm_a || !d_ssm_dt ||
      !d_ssm_norm || !d_conv_state || !d_state || !d_qkv_scratch || !d_out) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  gdn_conv1d_silu_kernel<<<32, 256, 0, s>>>(d_qkv_gate, d_conv_w, d_conv_state, d_qkv_scratch, 8192u);
  gdn_qwen4_recurrence_kernel<<<32, 128, 0, s>>>(
      d_qkv_scratch, d_qkv_gate + 8192u, d_beta_alpha, d_ssm_a, d_ssm_dt, d_ssm_norm, d_state, d_out, rms_eps);
  return static_cast<int>(cudaGetLastError());
}

// Chunked parallel GDN prefill:
//   Step A: conv1d + SiLU for all M tokens in ONE launch (32 blocks x 256 threads).
//   Step B: recurrence for all M tokens in ONE launch (32 blocks x 128 threads, 1 block per value head).
__global__ void gdn_conv1d_silu_chunk_kernel(const float* __restrict__ qkv_gate,
                                             const float* __restrict__ conv_w,
                                             float* __restrict__ conv_state,
                                             float* __restrict__ qkv_out,
                                             uint32_t m_tokens,
                                             uint32_t conv_dim) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  float h0 = conv_state[0u * conv_dim + c];
  float h1 = conv_state[1u * conv_dim + c];
  float h2 = conv_state[2u * conv_dim + c];
  float h3 = conv_state[3u * conv_dim + c];
  const float* w = conv_w + static_cast<size_t>(c) * 4u;
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  for (uint32_t t = 0u; t < m_tokens; ++t) {
    h0 = h1;
    h1 = h2;
    h2 = h3;
    h3 = qkv_gate[static_cast<size_t>(t) * 12288u + c];
    const float v = w0 * h0 + w1 * h1 + w2 * h2 + w3 * h3;
    qkv_out[static_cast<size_t>(t) * conv_dim + c] = silu_f(v);
  }
  conv_state[0u * conv_dim + c] = h0;
  conv_state[1u * conv_dim + c] = h1;
  conv_state[2u * conv_dim + c] = h2;
  conv_state[3u * conv_dim + c] = h3;
}

__global__ void gdn_qwen4_recurrence_chunk_kernel(const float* __restrict__ qkv_m,
                                                  const float* __restrict__ qkv_gate_m,
                                                  const float* __restrict__ beta_alpha_m,
                                                  const float* __restrict__ ssm_a,
                                                  const float* __restrict__ ssm_dt,
                                                  const float* __restrict__ ssm_norm,
                                                  float* __restrict__ state,
                                                  float* __restrict__ out_m,
                                                  uint32_t m_tokens,
                                                  float rms_eps) {
  constexpr uint32_t kDim = 128u;
  constexpr float kQScale = 0.08838834764831845f; // 1 / sqrt(128)
  __shared__ float smem[33];
  __shared__ __align__(16) float s_q[kDim];
  __shared__ __align__(16) float s_k[kDim];
  __shared__ float s_v[kDim];
  __shared__ float s_o[kDim];

  const uint32_t vh = blockIdx.x;
  const uint32_t kh = vh & 15u;
  const uint32_t tid = threadIdx.x;
  const float a_val = ssm_a[vh];
  const float dt_val = ssm_dt[vh];
  const float nw = ssm_norm[tid];
  float* st_vh = state + static_cast<size_t>(vh) * kDim * kDim;
  float4* s_row4 = reinterpret_cast<float4*>(st_vh + static_cast<size_t>(tid) * kDim);
  const float4* k4 = reinterpret_cast<const float4*>(s_k);
  const float4* q4 = reinterpret_cast<const float4*>(s_q);

  // Keep the entire 128-element state row in registers across all m_tokens (bit-exact FMA order!).
  float4 sr[kDim >> 2];
#pragma unroll
  for (uint32_t j = 0u; j < (kDim >> 2); ++j) {
    sr[j] = s_row4[j];
  }

  for (uint32_t t = 0u; t < m_tokens; ++t) {
    const float* qkv = qkv_m + static_cast<size_t>(t) * 8192u;
    const float* ba = beta_alpha_m + static_cast<size_t>(t) * 64u;
    const float q_raw = qkv[kh * kDim + tid];
    const float k_raw = qkv[2048u + kh * kDim + tid];
    const float q_inv = rsqrtf(block_sum(q_raw * q_raw, smem) + 1e-6f);
    const float k_inv = rsqrtf(block_sum(k_raw * k_raw, smem) + 1e-6f);
    s_q[tid] = (q_raw * q_inv) * kQScale;
    s_k[tid] = k_raw * k_inv;
    s_v[tid] = qkv[4096u + vh * kDim + tid];
    __syncthreads();

    const float beta = sigmoid_f(ba[vh]);
    const float alpha_in = ba[32u + vh] + dt_val;
    const float g = expf(a_val * softplus_f(alpha_in));

    // Match gdn_qwen4_recurrence_kernel float4 reduction order bit-for-bit.
    float sk = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < (kDim >> 2); ++j) {
      float4 sv = sr[j];
      sv.x *= g;
      sv.y *= g;
      sv.z *= g;
      sv.w *= g;
      sr[j] = sv;
      const float4 kv = k4[j];
      sk = fmaf(sv.x, kv.x, fmaf(sv.y, kv.y, fmaf(sv.z, kv.z, fmaf(sv.w, kv.w, sk))));
    }
    const float delta = beta * (s_v[tid] - sk);
    float o = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < (kDim >> 2); ++j) {
      float4 sv = sr[j];
      const float4 kv = k4[j];
      const float4 qv = q4[j];
      sv.x = fmaf(delta, kv.x, sv.x);
      sv.y = fmaf(delta, kv.y, sv.y);
      sv.z = fmaf(delta, kv.z, sv.z);
      sv.w = fmaf(delta, kv.w, sv.w);
      sr[j] = sv;
      o = fmaf(sv.x, qv.x, fmaf(sv.y, qv.y, fmaf(sv.z, qv.z, fmaf(sv.w, qv.w, o))));
    }
    s_o[tid] = o;
    __syncthreads();

    const float o_inv = rsqrtf(block_sum(o * o, smem) / static_cast<float>(kDim) + rms_eps);
    const float z = qkv_gate_m[static_cast<size_t>(t) * 12288u + 8192u + vh * kDim + tid];
    out_m[static_cast<size_t>(t) * 4096u + vh * kDim + tid] = (s_o[tid] * o_inv * nw) * sigmoid_f(z);
    __syncthreads();
  }

#pragma unroll
  for (uint32_t j = 0u; j < (kDim >> 2); ++j) {
    s_row4[j] = sr[j];
  }
}

int launch_gdn_qwen4_prefill_chunked_f32(const float* d_qkv_gate,
                                         const float* d_beta_alpha,
                                         const float* d_conv_w,
                                         const float* d_ssm_a,
                                         const float* d_ssm_dt,
                                         const float* d_ssm_norm,
                                         float* d_conv_state,
                                         float* d_state,
                                         float* d_qkv_scratch_m,
                                         float* d_out,
                                         uint32_t m_tokens,
                                         float rms_eps,
                                         void* stream) noexcept {
  if (!d_qkv_gate || !d_beta_alpha || !d_conv_w || !d_ssm_a || !d_ssm_dt ||
      !d_ssm_norm || !d_conv_state || !d_state || !d_qkv_scratch_m || !d_out ||
      m_tokens == 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  gdn_conv1d_silu_chunk_kernel<<<32, 256, 0, s>>>(
      d_qkv_gate, d_conv_w, d_conv_state, d_qkv_scratch_m, m_tokens, 8192u);
  gdn_qwen4_recurrence_chunk_kernel<<<32, 128, 0, s>>>(
      d_qkv_scratch_m, d_qkv_gate, d_beta_alpha, d_ssm_a, d_ssm_dt, d_ssm_norm,
      d_state, d_out, m_tokens, rms_eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_qwen4_attn_step_f32(const float* d_q_gate,
                               const float* d_k,
                               const float* d_v,
                               const float* d_q_norm,
                               const float* d_k_norm,
                               float* d_k_cache,
                               float* d_v_cache,
                               float* d_out,
                               uint32_t pos,
                               uint32_t max_seq,
                               float rope_freq_base,
                               float rms_eps,
                               void* stream) noexcept {
  if (!d_q_gate || !d_k || !d_v || !d_q_norm || !d_k_norm || !d_k_cache || !d_v_cache || !d_out) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (pos >= max_seq || !std::isfinite(rope_freq_base) || rope_freq_base <= 0.0f ||
      !std::isfinite(rms_eps) || rms_eps < 0.0f) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const Qwen4InvFreq32 freq_tab = make_qwen4_inv_freq(rope_freq_base);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  qwen4_kv_prep_kernel<<<2, 256, 0, s>>>(d_k, d_v, d_k_norm, d_k_cache, d_v_cache, pos, freq_tab, rms_eps);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return static_cast<int>(err);
  qwen4_attn_decode_kernel<<<16, 256, 0, s>>>(d_q_gate, d_q_norm, d_k_cache, d_v_cache, d_out, pos, freq_tab, rms_eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_ple_mix_f32(float* d_H,
                       const float* d_ple_key,
                       const float* d_ple_val,
                       const float* d_norm_key,
                       const float* d_norm_query,
                       const float* d_norm_conv,
                       const float* d_conv_w,
                       float* d_b_hist,
                       uint32_t pos,
                       float rms_eps,
                       void* stream) noexcept {
  if (!d_H || !d_ple_key || !d_ple_val || !d_norm_key || !d_norm_query ||
      !d_norm_conv || !d_conv_w || !d_b_hist) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  ple_mix_kernel<<<4, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_H, d_ple_key, d_ple_val, d_norm_key, d_norm_query, d_norm_conv, d_conv_w, d_b_hist, pos, rms_eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_qwen4_attn_step_dpos_f32(const float* d_q_gate,
                                    const float* d_k,
                                    const float* d_v,
                                    const float* d_q_norm,
                                    const float* d_k_norm,
                                    float* d_k_cache,
                                    float* d_v_cache,
                                    float* d_out,
                                    const uint32_t* d_pos,
                                    uint32_t max_seq,
                                    float rope_freq_base,
                                    float rms_eps,
                                    void* stream) noexcept {
  if (!d_q_gate || !d_k || !d_v || !d_q_norm || !d_k_norm || !d_k_cache || !d_v_cache || !d_out || !d_pos ||
      !std::isfinite(rope_freq_base) || rope_freq_base <= 0.0f ||
      !std::isfinite(rms_eps) || rms_eps < 0.0f) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const Qwen4InvFreq32 freq_tab = make_qwen4_inv_freq(rope_freq_base);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  qwen4_kv_prep_dpos_kernel<<<2, 256, 0, s>>>(d_k, d_v, d_k_norm, d_k_cache, d_v_cache, d_pos, max_seq, freq_tab, rms_eps);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return static_cast<int>(err);
  qwen4_attn_decode_dpos_kernel<<<16, 256, 0, s>>>(d_q_gate, d_q_norm, d_k_cache, d_v_cache, d_out, d_pos, max_seq, freq_tab, rms_eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_ple_mix_dpos_f32(float* d_H,
                            const float* d_ple_key,
                            const float* d_ple_val,
                            const float* d_norm_key,
                            const float* d_norm_query,
                            const float* d_norm_conv,
                            const float* d_conv_w,
                            float* d_b_hist,
                            const uint32_t* d_pos,
                            float rms_eps,
                            void* stream) noexcept {
  if (!d_H || !d_ple_key || !d_ple_val || !d_norm_key || !d_norm_query ||
      !d_norm_conv || !d_conv_w || !d_b_hist || !d_pos) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  ple_mix_dpos_kernel<<<4, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_H, d_ple_key, d_ple_val, d_norm_key, d_norm_query, d_norm_conv, d_conv_w, d_b_hist, d_pos, rms_eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_argmax_f32(const float* d_logits, uint32_t n, int32_t* d_out_idx,
                      void* stream,
                      float* d_work_vals,
                      int32_t* d_work_idxs,
                      uint32_t work_cap) noexcept {
  if (!d_logits || !d_out_idx || n == 0 || n > 0x7FFFFFFFu) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  constexpr uint32_t kBlocks = 128u;
  if (d_work_vals && d_work_idxs && work_cap >= kBlocks) {
    argmax_stage1_kernel<<<kBlocks, 256, 0, s>>>(d_logits, n, d_work_vals, d_work_idxs);
    argmax_stage2_kernel<<<1, 128, 0, s>>>(d_work_vals, d_work_idxs, kBlocks, d_out_idx);
  } else {
    argmax_f32_1block_kernel<<<1, 256, 0, s>>>(d_logits, n, d_out_idx);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_sigmoid_scalar_f32(float* d_x, void* stream) noexcept {
  if (!d_x) return static_cast<int>(cudaErrorInvalidValue);
  sigmoid_scalar_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(d_x);
  return static_cast<int>(cudaGetLastError());
}

__global__ void hc_norm_streams_batch_kernel(const float* __restrict__ H,
                                             const float* __restrict__ w,
                                             float* __restrict__ N,
                                             uint32_t streams,
                                             uint32_t dim,
                                             float eps) {
  __shared__ float smem[33];
  const uint32_t s = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const size_t w_base = static_cast<size_t>(s) * dim;
  const size_t base = static_cast<size_t>(t) * streams * dim + w_base;
  float ss = 0.0f;
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = H[base + d];
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum(ss, smem) / static_cast<float>(dim) + eps);
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    N[base + d] = H[base + d] * inv * w[w_base + d];
  }
}

__global__ void hc_low_and_inject_batch_kernel(const float* __restrict__ down_out,
                                               float* __restrict__ low,
                                               float* __restrict__ inject,
                                               uint32_t rank,
                                               uint32_t streams) {
  const uint32_t t = blockIdx.y;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t down_stride = rank + (inject != nullptr ? streams : 0u);
  if (i < rank) {
    low[static_cast<size_t>(t) * rank + i] = silu_f(down_out[static_cast<size_t>(t) * down_stride + i] * 0.25f);
  } else if (inject != nullptr && i < down_stride) {
    inject[static_cast<size_t>(t) * streams + (i - rank)] =
        2.0f * sigmoid_f(down_out[static_cast<size_t>(t) * down_stride + i] * 0.25f);
  }
}

__global__ void hc_mix_batch_kernel(const float* __restrict__ up_out,
                                    const float* __restrict__ N,
                                    float* __restrict__ x,
                                    uint32_t streams,
                                    uint32_t dim) {
  const uint32_t t = blockIdx.y;
  const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= dim) return;
  const size_t t_base = static_cast<size_t>(t) * streams * dim;
  float acc = 0.0f;
  for (uint32_t s = 0; s < streams; ++s) {
    const size_t idx = t_base + static_cast<size_t>(s) * dim + d;
    acc = fmaf(sigmoid_f(up_out[idx]), N[idx], acc);
  }
  x[static_cast<size_t>(t) * dim + d] = acc / static_cast<float>(streams);
}

__global__ void hc_inject_add_batch_kernel(float* __restrict__ H,
                                           const float* __restrict__ inject,
                                           const float* __restrict__ y,
                                           const float* __restrict__ y2,
                                           const float* __restrict__ y2_gate,
                                           uint32_t streams,
                                           uint32_t dim) {
  const uint32_t t = blockIdx.y;
  const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= dim) return;
  float val = y[static_cast<size_t>(t) * dim + d];
  if (y2 != nullptr) {
    const float g = (y2_gate != nullptr) ? y2_gate[t] : 1.0f;
    val += g * y2[static_cast<size_t>(t) * dim + d];
  }
  const size_t h_base = static_cast<size_t>(t) * streams * dim;
  const float* inj = inject + static_cast<size_t>(t) * streams;
  for (uint32_t s = 0; s < streams; ++s) {
    H[h_base + static_cast<size_t>(s) * dim + d] += inj[s] * val;
  }
}

__global__ void hc_inject_add_and_norm_batch_kernel(float* __restrict__ H,
                                                    const float* __restrict__ inject,
                                                    const float* __restrict__ y,
                                                    const float* __restrict__ norm_w,
                                                    float* __restrict__ N,
                                                    uint32_t streams,
                                                    uint32_t dim,
                                                    float eps) {
  __shared__ float smem[33];
  const uint32_t s = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const size_t w_base = static_cast<size_t>(s) * dim;
  const size_t h_base = static_cast<size_t>(t) * streams * dim + w_base;
  const size_t y_base = static_cast<size_t>(t) * dim;
  const float inj = inject[static_cast<size_t>(t) * streams + s];
  float ss = 0.0f;
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = H[h_base + d] + inj * y[y_base + d];
    H[h_base + d] = v;
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum(ss, smem) / static_cast<float>(dim) + eps);
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    N[h_base + d] = H[h_base + d] * inv * norm_w[w_base + d];
  }
}

int launch_hc_norm_streams_batch_f32(const float* d_H, const float* d_w, float* d_N,
                                     uint32_t m_tokens, uint32_t streams, uint32_t dim,
                                     float eps, void* stream) noexcept {
  if (!d_H || !d_w || !d_N || m_tokens == 0 || streams == 0 || dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  hc_norm_streams_batch_kernel<<<dim3(streams, m_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_H, d_w, d_N, streams, dim, eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_hc_low_and_inject_batch_f32(const float* d_down_out, float* d_low, float* d_inject,
                                       uint32_t m_tokens, uint32_t rank, uint32_t streams,
                                       void* stream) noexcept {
  if (!d_down_out || !d_low || m_tokens == 0 || rank == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t n = rank + (d_inject != nullptr ? streams : 0u);
  hc_low_and_inject_batch_kernel<<<dim3((n + 255u) / 256u, m_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_down_out, d_low, d_inject, rank, streams);
  return static_cast<int>(cudaGetLastError());
}

int launch_hc_mix_batch_f32(const float* d_up_out, const float* d_N, float* d_x,
                            uint32_t m_tokens, uint32_t streams, uint32_t dim,
                            void* stream) noexcept {
  if (!d_up_out || !d_N || !d_x || m_tokens == 0 || streams == 0 || dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  hc_mix_batch_kernel<<<dim3((dim + 255u) / 256u, m_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_up_out, d_N, d_x, streams, dim);
  return static_cast<int>(cudaGetLastError());
}

int launch_hc_inject_add_batch_f32(float* d_H, const float* d_inject,
                                   const float* d_y, const float* d_y2, const float* d_y2_gate,
                                   uint32_t m_tokens, uint32_t streams, uint32_t dim,
                                   void* stream) noexcept {
  if (!d_H || !d_inject || !d_y || m_tokens == 0 || streams == 0 || dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  hc_inject_add_batch_kernel<<<dim3((dim + 255u) / 256u, m_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_H, d_inject, d_y, d_y2, d_y2_gate, streams, dim);
  return static_cast<int>(cudaGetLastError());
}

int launch_hc_inject_add_and_norm_batch_f32(float* d_H, const float* d_inject,
                                            const float* d_y, const float* d_norm_w, float* d_N,
                                            uint32_t m_tokens, uint32_t streams, uint32_t dim,
                                            float eps, void* stream) noexcept {
  if (!d_H || !d_inject || !d_y || !d_norm_w || !d_N || m_tokens == 0 || streams == 0 || dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  hc_inject_add_and_norm_batch_kernel<<<dim3(streams, m_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_H, d_inject, d_y, d_norm_w, d_N, streams, dim, eps);
  return static_cast<int>(cudaGetLastError());
}

__global__ void qwen4_router_shexp_gate_batch_kernel(const float* __restrict__ router,
                                                     const float* __restrict__ shexp_inp,
                                                     const float* __restrict__ x,
                                                     float* __restrict__ router_logits,
                                                     float* __restrict__ shexp_gate_out,
                                                     uint32_t num_experts,
                                                     uint32_t hidden) {
  const uint32_t t = blockIdx.y;
  const uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  if (row > num_experts) return;
  const float* xt = x + static_cast<size_t>(t) * hidden;
  const float* wt = (row < num_experts)
      ? (router + static_cast<size_t>(row) * hidden)
      : shexp_inp;
  float acc = 0.0f;
  for (uint32_t i = lane; i < hidden; i += 32u) {
    acc = fmaf(wt[i], xt[i], acc);
  }
  acc = warp_sum(acc);
  if (lane == 0u) {
    if (row < num_experts) {
      router_logits[static_cast<size_t>(t) * num_experts + row] = acc;
    } else {
      shexp_gate_out[t] = sigmoid_f(acc);
    }
  }
}

int launch_qwen4_router_shexp_gate_batch_f32(const float* d_router_f32,
                                             const float* d_shexp_gate_inp_f32,
                                             const float* d_x,
                                             float* d_router_logits,
                                             float* d_shexp_gate_out,
                                             uint32_t m_tokens,
                                             uint32_t num_experts,
                                             uint32_t hidden,
                                             void* stream) noexcept {
  if (!d_router_f32 || !d_shexp_gate_inp_f32 || !d_x || !d_router_logits || !d_shexp_gate_out ||
      m_tokens == 0 || num_experts == 0 || hidden == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t total_rows = num_experts + 1u;
  const dim3 grid((total_rows + 7u) / 8u, m_tokens);
  qwen4_router_shexp_gate_batch_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_router_f32, d_shexp_gate_inp_f32, d_x, d_router_logits, d_shexp_gate_out, num_experts, hidden);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
