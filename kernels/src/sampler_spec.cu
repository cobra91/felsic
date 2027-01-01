// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/sampler_spec.hpp"
#include "internal/sm86_primitives.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

using namespace sm86;

// Order-preserving descending IEEE-754 float -> uint32 key (larger float -> smaller uint32!).
FELSIC_HD uint32_t float_to_desc_key(float x) noexcept {
  const uint32_t u = f32_to_bits(x);
  const uint32_t asc = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  return ~asc;
}

// Pure stateless splitmix64 PRNG -> uniform (0, 1) -> Gumbel(-log(-log(u))).
FELSIC_HD float gumbel_noise(uint64_t seed, uint64_t step_pos, uint32_t tok) noexcept {
  uint64_t z = seed ^ (step_pos * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(tok) * 0xBF58476D1CE4E5B9ULL);
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  // Map top 23 bits strictly into [2^-24, 1 - 2^-24] so (float(k)+0.5f) is exact in FP32 and -logf(-logf(u)) never hits +Inf.
  const float u = (static_cast<float>(z >> 41) + 0.5f) * (1.0f / 8388608.0f);
#ifdef __CUDA_ARCH__
  return -logf(-logf(u));
#else
  return -std::log(-std::log(u));
#endif
}

// ---------------------------------------------------------------------------
// 1. 2/3-Pass Vectorized float4 Top-Bin SMEM-Compacted Radix Top-K / Top-P + Gumbel-Max Sampler
//    1 CTA (1024 threads = 32 warps), 2048-bin SMEM histogram + 1024-entry candidate cache.
//    Scan 1 (float4): global max_logit + greedy_tok AND Pass-0 top-11-bit histogram (zero __match_any_sync!).
//    Scan 2 (float4): total exp mass (when use_top_p) FUSED with:
//      - Direct SMEM compaction when Pass-0 bin total <= 1024 (2 scans total!), OR
//      - Pass-1 middle-11-bit histogram when Pass-0 bin total > 1024 (flat distributions!),
//        followed by 1 compact scan into SMEM when Pass-1 total <= 1024 (3 scans total!).
//    All remaining Top-K / Top-P / Gumbel-Max run purely in SMEM (~5x faster!).
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(1024) sample_radix_gumbel_f32_kernel(
    const float* __restrict__ logits,
    uint32_t vocab_size,
    float temperature,
    uint32_t top_k,
    float top_p,
    uint64_t seed,
    uint64_t step_pos,
    int32_t* __restrict__ out_token) {
  const uint32_t tid = threadIdx.x;
  const int lane = static_cast<int>(tid & 31u);
  const int warp = static_cast<int>(tid >> 5);

  constexpr uint32_t kCandCap = 1024u;
  __shared__ uint32_t s_cnt[2048];
  __shared__ union {
    unsigned long long mass[2048];
    uint32_t cnt_hi[4096];
  } s_shared_hist;
  __shared__ float s_cand_val[kCandCap];
  __shared__ uint32_t s_cand_id[kCandCap];
  __shared__ float s_red_f[32];
  __shared__ int32_t s_red_i[32];
  __shared__ uint32_t s_prefix_key;
  __shared__ uint32_t s_rem_k;
  __shared__ uint32_t s_before_k;
  __shared__ uint32_t s_compact_cut;
  __shared__ uint32_t s_cand_n;
  __shared__ uint64_t s_rem_mass;
  __shared__ float s_max_logit;
  __shared__ int s_run_top_p;
  __shared__ int s_compact_pass;  // 0 = none, 1 = compact after Pass 0, 2 = compact after Pass 1

  const uint32_t eff_k = (top_k > 0u && top_k < vocab_size) ? top_k : vocab_size;
  const bool need_hist0 = (temperature > 0.0f && top_k != 1u && eff_k < vocab_size);
  const bool vec4_ok = ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u);
  const uint32_t v4 = vec4_ok ? (vocab_size >> 2) : 0u;
  const uint32_t v4_tail = v4 << 2;

  // Use s_shared_hist.cnt_hi (16 KiB = 2 x 2048 uint32_t) as 2-way bank-striped Pass-0 counter (halves atomic contention!).
  unsigned long long* const s_mass = s_shared_hist.mass;
  uint32_t* const s_cnt_hi = s_shared_hist.cnt_hi;
  const uint32_t stripe = static_cast<uint32_t>(warp & 1) * 2048u;
  for (uint32_t b = tid; b < 4096u; b += 1024u) s_cnt_hi[b] = 0u;
  __syncthreads();

  // Scan 1 (float4): Global max logit + greedy argmax AND Pass-0 top-11-bit histogram!
  float my_max = -INFINITY;
  int32_t my_arg = 0x7FFFFFFF;
  auto step_scan1 = [&](float v, uint32_t idx) {
    if (v > my_max || (v == my_max && static_cast<int32_t>(idx) < my_arg)) {
      my_max = v;
      my_arg = static_cast<int32_t>(idx);
    }
    if (need_hist0) {
      atomicAdd(&s_cnt_hi[stripe + (float_to_desc_key(v) >> 21)], 1u);
    }
  };

  if (vec4_ok) {
    const float4* l4 = reinterpret_cast<const float4*>(logits);
    for (uint32_t i4 = tid; i4 < v4; i4 += 1024u) {
      const float4 q = __ldg(l4 + i4);
      const uint32_t base = i4 << 2;
      if (q.x > my_max || (q.x == my_max && static_cast<int32_t>(base) < my_arg)) { my_max = q.x; my_arg = static_cast<int32_t>(base); }
      if (q.y > my_max || (q.y == my_max && static_cast<int32_t>(base + 1u) < my_arg)) { my_max = q.y; my_arg = static_cast<int32_t>(base + 1u); }
      if (q.z > my_max || (q.z == my_max && static_cast<int32_t>(base + 2u) < my_arg)) { my_max = q.z; my_arg = static_cast<int32_t>(base + 2u); }
      if (q.w > my_max || (q.w == my_max && static_cast<int32_t>(base + 3u) < my_arg)) { my_max = q.w; my_arg = static_cast<int32_t>(base + 3u); }
      if (need_hist0) {
        const uint32_t b0 = float_to_desc_key(q.x) >> 21;
        const uint32_t b1 = float_to_desc_key(q.y) >> 21;
        const uint32_t b2 = float_to_desc_key(q.z) >> 21;
        const uint32_t b3 = float_to_desc_key(q.w) >> 21;
        // Coalesce identical bins within the 4-element float4 in registers before atomicAdd!
        uint32_t c0 = 1u;
        if (b1 == b0) ++c0;
        if (b2 == b0) ++c0;
        if (b3 == b0) ++c0;
        atomicAdd(&s_cnt_hi[stripe + b0], c0);
        if (b1 != b0) {
          uint32_t c1 = 1u;
          if (b2 == b1) ++c1;
          if (b3 == b1) ++c1;
          atomicAdd(&s_cnt_hi[stripe + b1], c1);
        }
        if (b2 != b0 && b2 != b1) {
          atomicAdd(&s_cnt_hi[stripe + b2], (b3 == b2) ? 2u : 1u);
        }
        if (b3 != b0 && b3 != b1 && b3 != b2) {
          atomicAdd(&s_cnt_hi[stripe + b3], 1u);
        }
      }
    }
  }
  for (uint32_t i = v4_tail + tid; i < vocab_size; i += 1024u) {
    step_scan1(__ldg(logits + i), i);
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float om = __shfl_xor_sync(0xFFFFFFFFu, my_max, o);
    const int32_t oa = __shfl_xor_sync(0xFFFFFFFFu, my_arg, o);
    if (om > my_max || (om == my_max && oa < my_arg)) { my_max = om; my_arg = oa; }
  }
  if (lane == 0) { s_red_f[warp] = my_max; s_red_i[warp] = my_arg; }
  __syncthreads();

  if (need_hist0) {
    for (uint32_t b = tid; b < 2048u; b += 1024u) {
      s_cnt[b] = s_cnt_hi[b] + s_cnt_hi[b + 2048u];
    }
  }
  __syncthreads();

  if (warp == 0) {
    float fm = s_red_f[lane];
    int32_t fa = s_red_i[lane];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float om = __shfl_xor_sync(0xFFFFFFFFu, fm, o);
      const int32_t oa = __shfl_xor_sync(0xFFFFFFFFu, fa, o);
      if (om > fm || (om == fm && oa < fa)) { fm = om; fa = oa; }
    }
    if (lane == 0) {
      s_max_logit = fm;
      s_red_i[0] = (fa >= 0 && static_cast<uint32_t>(fa) < vocab_size) ? fa : 0;
      s_prefix_key = 0u;
      s_rem_k = eff_k;
      s_before_k = 0u;
      s_compact_cut = 0xFFFFFFFFu;
      s_cand_n = 0u;
      s_run_top_p = 1;
      s_compact_pass = 0;
      if (need_hist0) {
        uint32_t acc = 0u;
        uint32_t chosen = 2047u;
        uint32_t rem = eff_k;
        for (uint32_t b = 0u; b < 2048u; ++b) {
          const uint32_t cb = s_cnt[b];
          if (acc + cb >= rem) {
            chosen = b;
            rem -= acc;
            s_before_k = acc;
            acc += cb;
            break;
          }
          acc += cb;
        }
        s_prefix_key = chosen << 21;
        s_rem_k = rem;
        if (acc <= kCandCap) {
          s_compact_pass = 1;
          s_compact_cut = (chosen << 21) | 0x001FFFFFu;
        }
      }
    }
  }
  __syncthreads();

  const int32_t greedy_tok = s_red_i[0];
  if (temperature <= 0.0f || top_k == 1u) {
    if (tid == 0u) *out_token = greedy_tok;
    return;
  }

  const float max_l = s_max_logit;
  const float inv_temp = 1.0f / temperature;
  const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);
  constexpr float kMassScaleF = 1073741824.0f;  // 2^30
  auto pass_shift = [](int p) -> int { return (p == 0) ? 21 : ((p == 1) ? 10 : 0); };
  auto pass_nbins = [](int p) -> uint32_t { return (p == 2) ? 1024u : 2048u; };
  auto pass_pmask = [](int p) -> uint32_t { return (p == 0) ? 0x00000000u : ((p == 1) ? 0xFFE00000u : 0xFFFFFC00u); };

  // Scan 2 (float4, FUSED): Total exp mass (when use_top_p) PLUS:
  //   - If s_compact_pass == 1: compact <=1024 candidates directly into SMEM!
  //   - Else if need_hist0: build Pass-1 (bits 10..20) histogram simultaneously (0 extra scans!!)!
  const int cpass0 = s_compact_pass;
  const bool do_compact0 = (cpass0 == 1);
  const bool do_pass1_fused = (cpass0 == 0 && need_hist0);
  const uint32_t pref0 = s_prefix_key;
  const uint32_t cut0 = s_compact_cut;

  if (do_pass1_fused) {
    for (uint32_t b = tid; b < 2048u; b += 1024u) s_cnt[b] = 0u;
    __syncthreads();
  }

  if (use_top_p || do_compact0 || do_pass1_fused) {
    unsigned long long local_m = 0ULL;
    auto step_scan2 = [&](float lv, uint32_t idx) {
      if (use_top_p) {
        const float d = (lv - max_l) * inv_temp;
        if (d > -28.0f) local_m += static_cast<unsigned long long>(__float2ull_rn(__expf(d) * kMassScaleF));
      }
      if (do_compact0) {
        if (float_to_desc_key(lv) <= cut0) {
          const uint32_t slot = atomicAdd(&s_cand_n, 1u);
          if (slot < kCandCap) { s_cand_val[slot] = lv; s_cand_id[slot] = idx; }
        }
      } else if (do_pass1_fused) {
        const uint32_t key = float_to_desc_key(lv);
        if ((key & 0xFFE00000u) == pref0) {
          atomicAdd(&s_cnt[(key >> 10) & 2047u], 1u);
        }
      }
    };
    if (vec4_ok) {
      const float4* l4 = reinterpret_cast<const float4*>(logits);
      for (uint32_t i4 = tid; i4 < v4; i4 += 1024u) {
        const float4 q = __ldg(l4 + i4);
        const uint32_t base = i4 << 2;
        step_scan2(q.x, base);
        step_scan2(q.y, base + 1u);
        step_scan2(q.z, base + 2u);
        step_scan2(q.w, base + 3u);
      }
    }
    for (uint32_t i = v4_tail + tid; i < vocab_size; i += 1024u) {
      step_scan2(__ldg(logits + i), i);
    }

    if (use_top_p) {
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) local_m += __shfl_xor_sync(0xFFFFFFFFu, local_m, o);
      if (lane == 0) s_mass[warp] = local_m;
    }
    __syncthreads();
    if (warp == 0) {
      if (use_top_p) {
        unsigned long long tot = s_mass[lane];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
        if (lane == 0) {
          uint64_t target = static_cast<uint64_t>(ceil(static_cast<double>(tot) * static_cast<double>(top_p)));
          if (target == 0ULL) target = 1ULL;
          s_rem_mass = target;
        }
      }
      if (lane == 0 && do_pass1_fused) {
        uint32_t acc = 0u;
        uint32_t chosen = 2047u;
        uint32_t rem = s_rem_k;
        for (uint32_t b = 0u; b < 2048u; ++b) {
          const uint32_t cb = s_cnt[b];
          if (acc + cb >= rem) {
            chosen = b;
            rem -= acc;
            acc += cb;
            break;
          }
          acc += cb;
        }
        const uint32_t pref1 = pref0 | (chosen << 10);
        s_prefix_key = pref1;
        s_rem_k = rem;
        if (s_before_k + acc <= kCandCap) {
          s_compact_pass = 2;
          s_compact_cut = pref1 | 0x000003FFu;
        }
      }
    }
    __syncthreads();
  }

  // If Pass 1 narrowed candidates to <= 1024 (flat distributions!), compact them in 1 fast float4 scan!
  if (s_compact_pass == 2) {
    const uint32_t cut1 = s_compact_cut;
    auto step_c1 = [&](float lv, uint32_t idx) {
      if (float_to_desc_key(lv) <= cut1) {
        const uint32_t slot = atomicAdd(&s_cand_n, 1u);
        if (slot < kCandCap) { s_cand_val[slot] = lv; s_cand_id[slot] = idx; }
      }
    };
    if (vec4_ok) {
      const float4* l4 = reinterpret_cast<const float4*>(logits);
      for (uint32_t i4 = tid; i4 < v4; i4 += 1024u) {
        const float4 q = __ldg(l4 + i4);
        const uint32_t base = i4 << 2;
        step_c1(q.x, base);
        step_c1(q.y, base + 1u);
        step_c1(q.z, base + 2u);
        step_c1(q.w, base + 3u);
      }
    }
    for (uint32_t i = v4_tail + tid; i < vocab_size; i += 1024u) {
      step_c1(__ldg(logits + i), i);
    }
    __syncthreads();
  }

  // ---- FAST SMEM PATH: All remaining Top-K, Top-P, and Gumbel-Max run on <= 1024 SMEM candidates! ----
  if (s_compact_pass > 0 && s_cand_n <= kCandCap) {
    const uint32_t cn = s_cand_n;
    const int start_pass = (s_compact_pass == 1) ? 1 : 2;
    uint32_t pref = s_prefix_key;
    uint32_t rem = s_rem_k;
    for (int pass = start_pass; pass < 3; ++pass) {
      const uint32_t nbins = pass_nbins(pass);
      for (uint32_t b = tid; b < nbins; b += 1024u) s_cnt[b] = 0u;
      __syncthreads();
      const int sh = pass_shift(pass);
      const uint32_t pmask = pass_pmask(pass);
      const uint32_t bmask = nbins - 1u;
      if (tid < cn) {
        const uint32_t key = float_to_desc_key(s_cand_val[tid]);
        if ((key & pmask) == pref) atomicAdd(&s_cnt[(key >> sh) & bmask], 1u);
      }
      __syncthreads();
      if (tid == 0u) {
        uint32_t acc = 0u;
        uint32_t chosen = nbins - 1u;
        for (uint32_t b = 0u; b < nbins; ++b) {
          if (acc + s_cnt[b] >= rem) {
            chosen = b;
            rem -= acc;
            break;
          }
          acc += s_cnt[b];
        }
        s_prefix_key = pref | (chosen << sh);
        s_rem_k = rem;
      }
      __syncthreads();
      pref = s_prefix_key;
      rem = s_rem_k;
    }
    const uint32_t cut_k = pref;

    uint32_t cut_p = 0xFFFFFFFFu;
    if (use_top_p) {
      unsigned long long topk_m = 0ULL;
      if (tid < cn) {
        const float lv = s_cand_val[tid];
        if (float_to_desc_key(lv) <= cut_k) {
          const float d = (lv - max_l) * inv_temp;
          if (d > -28.0f) topk_m = static_cast<unsigned long long>(__float2ull_rn(__expf(d) * kMassScaleF));
        }
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) topk_m += __shfl_xor_sync(0xFFFFFFFFu, topk_m, o);
      if (lane == 0) s_mass[warp] = topk_m;
      __syncthreads();
      if (warp == 0) {
        unsigned long long tot_k = s_mass[lane];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot_k += __shfl_xor_sync(0xFFFFFFFFu, tot_k, o);
        if (lane == 0) s_run_top_p = (static_cast<uint64_t>(tot_k) >= s_rem_mass) ? 1 : 0;
      }
      __syncthreads();

      if (s_run_top_p != 0) {
        uint32_t p_pref = 0u;
        uint64_t rem_m = s_rem_mass;
        for (int pass = 0; pass < 3; ++pass) {
          const uint32_t nbins = pass_nbins(pass);
          for (uint32_t b = tid; b < nbins; b += 1024u) s_mass[b] = 0ULL;
          __syncthreads();
          const int sh = pass_shift(pass);
          const uint32_t pmask = pass_pmask(pass);
          const uint32_t bmask = nbins - 1u;
          if (tid < cn) {
            const float lv = s_cand_val[tid];
            const uint32_t key = float_to_desc_key(lv);
            if (key <= cut_k && (key & pmask) == p_pref) {
              const float d = (lv - max_l) * inv_temp;
              if (d > -28.0f) {
                const unsigned long long mv = static_cast<unsigned long long>(__float2ull_rn(__expf(d) * kMassScaleF));
                atomicAdd(&s_mass[(key >> sh) & bmask], mv);
              }
            }
          }
          __syncthreads();
          if (tid == 0u) {
            uint64_t acc = 0ULL;
            uint32_t chosen = nbins - 1u;
            for (uint32_t b = 0u; b < nbins; ++b) {
              const uint64_t bm = static_cast<uint64_t>(s_mass[b]);
              if (acc + bm >= rem_m) {
                chosen = b;
                rem_m -= acc;
                break;
              }
              acc += bm;
            }
            s_prefix_key = p_pref | (chosen << sh);
            s_rem_mass = rem_m;
          }
          __syncthreads();
          p_pref = s_prefix_key;
          rem_m = s_rem_mass;
        }
        cut_p = p_pref;
      }
    }

    const uint32_t final_cut = (cut_k < cut_p) ? cut_k : cut_p;
    float best_g = -INFINITY;
    int32_t best_tok = greedy_tok;
    if (tid < cn) {
      const float lv = s_cand_val[tid];
      if (float_to_desc_key(lv) <= final_cut) {
        const uint32_t tok_id = s_cand_id[tid];
        best_g = (lv - max_l) * inv_temp + gumbel_noise(seed, step_pos, tok_id);
        best_tok = static_cast<int32_t>(tok_id);
      }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float og = __shfl_xor_sync(0xFFFFFFFFu, best_g, o);
      const int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, best_tok, o);
      if (og > best_g || (og == best_g && ot < best_tok)) { best_g = og; best_tok = ot; }
    }
    if (lane == 0) { s_red_f[warp] = best_g; s_red_i[warp] = best_tok; }
    __syncthreads();
    if (warp == 0) {
      float fg = s_red_f[lane];
      int32_t ft = s_red_i[lane];
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float og = __shfl_xor_sync(0xFFFFFFFFu, fg, o);
        const int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, ft, o);
        if (og > fg || (og == fg && ot < ft)) { fg = og; ft = ot; }
      }
      if (lane == 0) *out_token = ft;
    }
    return;
  }

  // ---- FALLBACK FULL-VOCAB RADIX PATH (eff_k == vocab_size or > 1024 tied candidates) ----
  const uint32_t v_pad = (vocab_size + 31u) & ~31u;
  uint32_t cut_k = 0xFFFFFFFFu;
  if (eff_k < vocab_size) {
    uint32_t pref = s_prefix_key;
    uint32_t rem = s_rem_k;
    const int fb_start = do_pass1_fused ? 2 : 1;
    for (int pass = fb_start; pass < 3; ++pass) {
      const uint32_t nbins = pass_nbins(pass);
      for (uint32_t b = tid; b < nbins; b += 1024u) s_cnt[b] = 0u;
      __syncthreads();

      const int sh = pass_shift(pass);
      const uint32_t pmask = pass_pmask(pass);
      const uint32_t bmask = nbins - 1u;
      for (uint32_t i = tid; i < v_pad; i += 1024u) {
        const bool valid = i < vocab_size;
        const uint32_t key = valid ? float_to_desc_key(__ldg(logits + i)) : 0xFFFFFFFFu;
        const bool match = valid && ((key & pmask) == pref);
        const uint32_t bin = (key >> sh) & bmask;
#if __CUDA_ARCH__ >= 700
        const unsigned active = __ballot_sync(0xFFFFFFFFu, match);
        if (match) {
          const unsigned peers = __match_any_sync(active, bin);
          const int leader = __ffs(static_cast<int>(peers)) - 1;
          if (lane == leader) {
            atomicAdd(&s_cnt[bin], static_cast<uint32_t>(__popc(peers)));
          }
        }
#else
        if (match) atomicAdd(&s_cnt[bin], 1u);
#endif
      }
      __syncthreads();

      if (tid == 0u) {
        uint32_t acc = 0u;
        uint32_t chosen = nbins - 1u;
        for (uint32_t b = 0u; b < nbins; ++b) {
          if (acc + s_cnt[b] >= rem) {
            chosen = b;
            rem -= acc;
            break;
          }
          acc += s_cnt[b];
        }
        s_prefix_key = pref | (chosen << sh);
        s_rem_k = rem;
      }
      __syncthreads();
      pref = s_prefix_key;
      rem = s_rem_k;
    }
    cut_k = pref;
  }

  // Top-P radix cutoff: ONLY tokens with key <= cut_k can tighten final_cut = min(cut_k, cut_p)!
  // Decision stored in dedicated s_run_top_p before __syncthreads() (zero WAR race on s_mass!).
  uint32_t cut_p = 0xFFFFFFFFu;
  if (use_top_p) {
    if (cut_k < 0xFFFFFFFFu) {
      unsigned long long topk_m = 0ULL;
      for (uint32_t i = tid; i < vocab_size; i += 1024u) {
        const float lv = __ldg(logits + i);
        if (float_to_desc_key(lv) <= cut_k) {
          const float d = (lv - max_l) * inv_temp;
          if (d > -28.0f) topk_m += static_cast<unsigned long long>(__float2ull_rn(__expf(d) * kMassScaleF));
        }
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) topk_m += __shfl_xor_sync(0xFFFFFFFFu, topk_m, o);
      if (lane == 0) s_mass[warp] = topk_m;
      __syncthreads();
      if (warp == 0) {
        unsigned long long tot_k = s_mass[lane];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot_k += __shfl_xor_sync(0xFFFFFFFFu, tot_k, o);
        if (lane == 0) s_run_top_p = (static_cast<uint64_t>(tot_k) >= s_rem_mass) ? 1 : 0;
      }
      __syncthreads();
    }

    if (s_run_top_p != 0) {
      uint32_t pref = 0u;
      uint64_t rem_m = s_rem_mass;
      for (int pass = 0; pass < 3; ++pass) {
        const uint32_t nbins = pass_nbins(pass);
        for (uint32_t b = tid; b < nbins; b += 1024u) s_mass[b] = 0ULL;
        __syncthreads();

        const int sh = pass_shift(pass);
        const uint32_t pmask = pass_pmask(pass);
        const uint32_t bmask = nbins - 1u;
        for (uint32_t i = tid; i < vocab_size; i += 1024u) {
          const float lv = __ldg(logits + i);
          const uint32_t key = float_to_desc_key(lv);
          if (key <= cut_k && (key & pmask) == pref) {
            const float d = (lv - max_l) * inv_temp;
            if (d > -28.0f) {
              const unsigned long long mv = static_cast<unsigned long long>(__float2ull_rn(__expf(d) * kMassScaleF));
              atomicAdd(&s_mass[(key >> sh) & bmask], mv);
            }
          }
        }
        __syncthreads();

        if (tid == 0u) {
          uint64_t acc = 0ULL;
          uint32_t chosen = nbins - 1u;
          for (uint32_t b = 0u; b < nbins; ++b) {
            const uint64_t bm = static_cast<uint64_t>(s_mass[b]);
            if (acc + bm >= rem_m) {
              chosen = b;
              rem_m -= acc;
              break;
            }
            acc += bm;
          }
          s_prefix_key = pref | (chosen << sh);
          s_rem_mass = rem_m;
        }
        __syncthreads();
        pref = s_prefix_key;
        rem_m = s_rem_mass;
      }
      cut_p = pref;
    }
  }

  // Tighter cutoff (smaller descending key = higher logit threshold!).
  const uint32_t final_cut = (cut_k < cut_p) ? cut_k : cut_p;

  // Step 3: Single-pass stateless Gumbel-Max draw over all surviving tokens (key <= final_cut).
  float best_g = -INFINITY;
  int32_t best_tok = greedy_tok;
  for (uint32_t i = tid; i < vocab_size; i += 1024u) {
    const float lv = __ldg(logits + i);
    if (float_to_desc_key(lv) <= final_cut) {
      const float score = (lv - max_l) * inv_temp + gumbel_noise(seed, step_pos, i);
      if (score > best_g || (score == best_g && static_cast<int32_t>(i) < best_tok)) {
        best_g = score;
        best_tok = static_cast<int32_t>(i);
      }
    }
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float og = __shfl_xor_sync(0xFFFFFFFFu, best_g, o);
    const int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, best_tok, o);
    if (og > best_g || (og == best_g && ot < best_tok)) { best_g = og; best_tok = ot; }
  }
  if (lane == 0) { s_red_f[warp] = best_g; s_red_i[warp] = best_tok; }
  __syncthreads();
  if (warp == 0) {
    float fg = s_red_f[lane];
    int32_t ft = s_red_i[lane];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float og = __shfl_xor_sync(0xFFFFFFFFu, fg, o);
      const int32_t ot = __shfl_xor_sync(0xFFFFFFFFu, ft, o);
      if (og > fg || (og == fg && ot < ft)) { fg = og; ft = ot; }
    }
    if (lane == 0) *out_token = ft;
  }
}

// ---------------------------------------------------------------------------
// 2. Fast GPU Repeat / Frequency / Presence Penalty Kernel
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) apply_penalties_f32_kernel(
    float* __restrict__ logits,
    uint32_t vocab_size,
    const int32_t* __restrict__ history_tokens,
    uint32_t history_len,
    float repeat_penalty,
    float freq_penalty,
    float presence_penalty) {
  // Compact single-CTA history count + direct logit update (avoids scanning 256K untouched logits!).
  const uint32_t tid = threadIdx.x;
  for (uint32_t i = tid; i < history_len; i += 256u) {
    const int32_t tok = history_tokens[i];
    if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) continue;
    // Only the FIRST occurrence of `tok` in history applies the exact total count (zero races, zero extra VRAM!).
    bool first = true;
    int32_t count = 1;
    for (uint32_t j = 0u; j < history_len; ++j) {
      if (history_tokens[j] == tok) {
        if (j < i) { first = false; break; }
        if (j > i) ++count;
      }
    }
    if (first) {
      float lv = logits[tok];
      if (repeat_penalty != 1.0f) {
        lv = (lv > 0.0f) ? (lv / repeat_penalty) : (lv * repeat_penalty);
      }
      lv -= freq_penalty * static_cast<float>(count) + presence_penalty;
      logits[tok] = lv;
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Speculative Tree Acceptance, In-Place KV Compaction & Suffix Lookup Drafter
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(32) spec_tree_accept_kernel(
    const SpecTreeDesc* __restrict__ tree,
    const int32_t* __restrict__ target_tokens,
    int32_t* __restrict__ out_accepted_nodes,
    int32_t* __restrict__ out_emitted_tokens,
    uint32_t* __restrict__ out_accepted_len) {
  if (threadIdx.x != 0u) return;
  const uint32_t n = (tree->num_nodes <= 64u) ? tree->num_nodes : 64u;
  if (n == 0u) { *out_accepted_len = 0u; return; }

  uint32_t len = 0u;
  int32_t cur = 0;  // Start at root node 0
  while (len < n) {
    out_accepted_nodes[len] = cur;
    const int32_t pred = target_tokens[cur];
    out_emitted_tokens[len] = pred;
    ++len;

    // Look for a child of `cur` whose draft token matches `pred` (deterministic lowest node index).
    int32_t next_node = -1;
    for (uint32_t child = static_cast<uint32_t>(cur) + 1u; child < n; ++child) {
      if (tree->parent[child] == cur && tree->draft_tokens[child] == pred) {
        next_node = static_cast<int32_t>(child);
        break;
      }
    }
    if (next_node < 0) break;
    cur = next_node;
  }
  *out_accepted_len = len;
}

__global__ void __launch_bounds__(256) spec_tree_compact_kv_f16_kernel(
    uint16_t* __restrict__ kv_buf,
    const int32_t* __restrict__ accepted_nodes,
    const uint32_t* __restrict__ accepted_len,
    uint32_t past_len,
    uint32_t row_elems) {
  const uint32_t len = *accepted_len;
  const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
  if (tid >= row_elems) return;

  // Increasing depth order guarantees accepted_nodes[i] >= i, so copying dst = past_len + i
  // from src = past_len + accepted_nodes[i] is 100% hazard-free in-place with zero scratch!
  for (uint32_t i = 0u; i < len; ++i) {
    const uint32_t src_slot = static_cast<uint32_t>(accepted_nodes[i]);
    if (src_slot != i) {
      kv_buf[static_cast<size_t>(past_len + i) * row_elems + tid] =
          kv_buf[static_cast<size_t>(past_len + src_slot) * row_elems + tid];
    }
  }
}

__global__ void __launch_bounds__(256) spec_suffix_lookup_kernel(
    const int32_t* __restrict__ history,
    uint32_t history_len,
    uint32_t max_ngram,
    uint32_t max_draft,
    int32_t* __restrict__ out_draft,
    uint32_t* __restrict__ out_draft_len) {
  const uint32_t tid = threadIdx.x;
  const int lane = static_cast<int>(tid & 31u);
  const int warp = static_cast<int>(tid >> 5);

  if (history_len < 2u || max_ngram == 0u || max_draft == 0u) {
    if (tid == 0u) *out_draft_len = 0u;
    return;
  }

  // Score encodes (match_len << 32) | pos -> prefers longest match, then most recent position!
  uint64_t best_key = 0ULL;
  const uint32_t max_n = (max_ngram < history_len - 1u) ? max_ngram : (history_len - 1u);

  for (uint32_t end_pos = tid; end_pos + 1u < history_len; end_pos += 256u) {
    uint32_t mlen = 0u;
    while (mlen < max_n && mlen <= end_pos &&
           history[end_pos - mlen] == history[history_len - 1u - mlen]) {
      ++mlen;
    }
    if (mlen > 0u) {
      const uint64_t key = (static_cast<uint64_t>(mlen) << 32) | static_cast<uint64_t>(end_pos);
      if (key > best_key) best_key = key;
    }
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const uint64_t ok = __shfl_xor_sync(0xFFFFFFFFu, best_key, o);
    if (ok > best_key) best_key = ok;
  }
  __shared__ uint64_t s_best[8];
  if (lane == 0) s_best[warp] = best_key;
  __syncthreads();

  if (tid == 0u) {
    uint64_t win = 0ULL;
    for (int w = 0; w < 8; ++w) if (s_best[w] > win) win = s_best[w];
    const uint32_t best_len = static_cast<uint32_t>(win >> 32);
    const uint32_t best_end = static_cast<uint32_t>(win & 0xFFFFFFFFULL);
    if (best_len == 0u) {
      *out_draft_len = 0u;
    } else {
      const uint32_t avail = history_len - 1u - best_end;
      const uint32_t emit = (avail < max_draft) ? avail : max_draft;
      for (uint32_t i = 0u; i < emit; ++i) out_draft[i] = history[best_end + 1u + i];
      *out_draft_len = emit;
    }
  }
}

} // namespace

// ---------------------------------------------------------------------------
// CPU Golden Reference Oracles
// ---------------------------------------------------------------------------

int32_t sample_radix_gumbel_ref_f32(const float* logits, uint32_t vocab_size,
                                    float temperature, uint32_t top_k, float top_p,
                                    uint64_t seed, uint64_t step_pos) noexcept {
  if (!logits || vocab_size == 0u) return 0;
  float max_l = -FLT_MAX;
  int32_t greedy = 0;
  for (uint32_t i = 0; i < vocab_size; ++i) {
    if (logits[i] > max_l) { max_l = logits[i]; greedy = static_cast<int32_t>(i); }
  }
  if (temperature <= 0.0f || top_k == 1u) return greedy;

  std::vector<uint32_t> keys(vocab_size);
  for (uint32_t i = 0; i < vocab_size; ++i) keys[i] = float_to_desc_key(logits[i]);
  std::vector<uint32_t> sorted_keys = keys;
  std::sort(sorted_keys.begin(), sorted_keys.end());

  const uint32_t eff_k = (top_k > 0u && top_k < vocab_size) ? top_k : vocab_size;
  uint32_t cut_k = (eff_k < vocab_size) ? sorted_keys[eff_k - 1u] : 0xFFFFFFFFu;

  uint32_t cut_p = 0xFFFFFFFFu;
  if (top_p > 0.0f && top_p < 1.0f) {
    constexpr double kMassScale = 1073741824.0;
    const float inv_t = 1.0f / temperature;
    std::vector<uint32_t> order(vocab_size);
    for (uint32_t i = 0; i < vocab_size; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return keys[a] < keys[b]; });
    uint64_t total_m = 0ULL;
    for (uint32_t i = 0; i < vocab_size; ++i) {
      const float d = (logits[i] - max_l) * inv_t;
      if (d > -30.0f) total_m += static_cast<uint64_t>(std::llround(std::exp(static_cast<double>(d)) * kMassScale));
    }
    uint64_t target = static_cast<uint64_t>(std::ceil(static_cast<double>(total_m) * static_cast<double>(top_p)));
    if (target == 0ULL) target = 1ULL;
    uint64_t acc = 0ULL;
    for (uint32_t i = 0; i < vocab_size; ++i) {
      const uint32_t id = order[i];
      const float d = (logits[id] - max_l) * inv_t;
      if (d > -30.0f) acc += static_cast<uint64_t>(std::llround(std::exp(static_cast<double>(d)) * kMassScale));
      if (acc >= target) { cut_p = keys[id]; break; }
    }
  }

  const uint32_t final_cut = (cut_k < cut_p) ? cut_k : cut_p;
  const float inv_t = 1.0f / temperature;
  float best_g = -FLT_MAX;
  int32_t best_tok = greedy;
  for (uint32_t i = 0; i < vocab_size; ++i) {
    if (keys[i] <= final_cut) {
      const float sc = (logits[i] - max_l) * inv_t + gumbel_noise(seed, step_pos, i);
      if (sc > best_g) { best_g = sc; best_tok = static_cast<int32_t>(i); }
    }
  }
  return best_tok;
}

void apply_penalties_ref_f32(float* logits, uint32_t vocab_size,
                             const int32_t* history_tokens, uint32_t history_len,
                             float repeat_penalty, float freq_penalty,
                             float presence_penalty) noexcept {
  std::unordered_map<int32_t, int32_t> counts;
  for (uint32_t i = 0; i < history_len; ++i) {
    const int32_t t = history_tokens[i];
    if (t >= 0 && static_cast<uint32_t>(t) < vocab_size) ++counts[t];
  }
  for (const auto& kv : counts) {
    float lv = logits[kv.first];
    if (repeat_penalty != 1.0f) lv = (lv > 0.0f) ? (lv / repeat_penalty) : (lv * repeat_penalty);
    lv -= freq_penalty * static_cast<float>(kv.second) + presence_penalty;
    logits[kv.first] = lv;
  }
}

uint32_t spec_tree_accept_ref(const SpecTreeDesc& tree, const int32_t* target_tokens,
                              int32_t* out_accepted_nodes, int32_t* out_emitted_tokens) noexcept {
  const uint32_t n = (tree.num_nodes <= 64u) ? tree.num_nodes : 64u;
  if (n == 0u) return 0u;
  uint32_t len = 0u;
  int32_t cur = 0;
  while (len < n) {
    out_accepted_nodes[len] = cur;
    const int32_t pred = target_tokens[cur];
    out_emitted_tokens[len] = pred;
    ++len;
    int32_t next_node = -1;
    for (uint32_t child = static_cast<uint32_t>(cur) + 1u; child < n; ++child) {
      if (tree.parent[child] == cur && tree.draft_tokens[child] == pred) {
        next_node = static_cast<int32_t>(child);
        break;
      }
    }
    if (next_node < 0) break;
    cur = next_node;
  }
  return len;
}

uint32_t spec_suffix_lookup_ref(const int32_t* history, uint32_t history_len,
                                uint32_t max_ngram, uint32_t max_draft,
                                int32_t* out_draft) noexcept {
  if (!history || history_len < 2u || max_ngram == 0u || max_draft == 0u) return 0u;
  const uint32_t max_n = (max_ngram < history_len - 1u) ? max_ngram : (history_len - 1u);
  uint32_t best_len = 0u, best_end = 0u;
  for (uint32_t end_pos = 0u; end_pos + 1u < history_len; ++end_pos) {
    uint32_t mlen = 0u;
    while (mlen < max_n && mlen <= end_pos &&
           history[end_pos - mlen] == history[history_len - 1u - mlen]) {
      ++mlen;
    }
    if (mlen > best_len || (mlen == best_len && mlen > 0u && end_pos > best_end)) {
      best_len = mlen;
      best_end = end_pos;
    }
  }
  if (best_len == 0u) return 0u;
  const uint32_t avail = history_len - 1u - best_end;
  const uint32_t emit = (avail < max_draft) ? avail : max_draft;
  for (uint32_t i = 0u; i < emit; ++i) out_draft[i] = history[best_end + 1u + i];
  return emit;
}

// ---------------------------------------------------------------------------
// CUDA Launchers
// ---------------------------------------------------------------------------

int launch_sample_radix_gumbel_f32(const float* d_logits, uint32_t vocab_size,
                                   float temperature, uint32_t top_k, float top_p,
                                   uint64_t seed, uint64_t step_pos, int32_t* d_out_token,
                                   void* stream) noexcept {
  if (!d_logits || !d_out_token || vocab_size == 0u ||
      !std::isfinite(temperature) || !std::isfinite(top_p)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  sample_radix_gumbel_f32_kernel<<<1, 1024, 0, static_cast<cudaStream_t>(stream)>>>(
      d_logits, vocab_size, temperature, top_k, top_p, seed, step_pos, d_out_token);
  return static_cast<int>(cudaGetLastError());
}

int launch_apply_penalties_f32(float* d_logits, uint32_t vocab_size,
                               const int32_t* d_history_tokens, uint32_t history_len,
                               float repeat_penalty, float freq_penalty,
                               float presence_penalty, void* stream) noexcept {
  if (!d_logits || vocab_size == 0u || !std::isfinite(repeat_penalty) || repeat_penalty <= 0.0f ||
      !std::isfinite(freq_penalty) || !std::isfinite(presence_penalty)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (history_len == 0u || !d_history_tokens) return 0;
  apply_penalties_f32_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_logits, vocab_size, d_history_tokens, history_len, repeat_penalty, freq_penalty, presence_penalty);
  return static_cast<int>(cudaGetLastError());
}

int launch_spec_tree_accept(const SpecTreeDesc* d_tree, const int32_t* d_target_tokens,
                            int32_t* d_out_accepted_nodes, int32_t* d_out_emitted_tokens,
                            uint32_t* d_out_accepted_len, void* stream) noexcept {
  if (!d_tree || !d_target_tokens || !d_out_accepted_nodes || !d_out_emitted_tokens || !d_out_accepted_len) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  spec_tree_accept_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
      d_tree, d_target_tokens, d_out_accepted_nodes, d_out_emitted_tokens, d_out_accepted_len);
  return static_cast<int>(cudaGetLastError());
}

int launch_spec_tree_compact_kv_f16(uint16_t* d_kv_buf, const int32_t* d_accepted_nodes,
                                    const uint32_t* d_accepted_len, uint32_t past_len,
                                    uint32_t row_elems, void* stream) noexcept {
  if (!d_kv_buf || !d_accepted_nodes || !d_accepted_len || row_elems == 0u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = (row_elems + 255u) / 256u;
  spec_tree_compact_kv_f16_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_kv_buf, d_accepted_nodes, d_accepted_len, past_len, row_elems);
  return static_cast<int>(cudaGetLastError());
}

int launch_spec_suffix_lookup(const int32_t* d_history, uint32_t history_len,
                              uint32_t max_ngram, uint32_t max_draft,
                              int32_t* d_out_draft, uint32_t* d_out_draft_len,
                              void* stream) noexcept {
  if (!d_history || !d_out_draft || !d_out_draft_len) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  spec_suffix_lookup_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_history, history_len, max_ngram, max_draft, d_out_draft, d_out_draft_len);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
