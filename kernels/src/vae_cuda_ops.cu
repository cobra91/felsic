// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/vae_cuda_ops.hpp"

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace felsic::kernels {

namespace {

constexpr uint32_t kVaeBlock = 256;
constexpr uint64_t kMaxGridX = 0x7fffffffULL;

inline int vae_device_sm_major() noexcept {
  static std::atomic<int> s_major[32] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 0;
  if (dev < 32) {
    const int cached = s_major[dev].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
  }
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
    return 0;
  }
  if (dev < 32 && major > 0) {
    s_major[dev].store(major, std::memory_order_relaxed);
  }
  return major;
}

template <auto Fn>
inline bool vae_kernel_supports_sm80() noexcept {
  static std::atomic<int> s_state[32] = {}; // 0=unknown, 1=no, 2=yes
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  if (dev < 32) {
    const int st = s_state[dev].load(std::memory_order_relaxed);
    if (st != 0) return st == 2;
  }
  bool ok = false;
  if (vae_device_sm_major() >= 8) {
    cudaFuncAttributes attr{};
    const cudaError_t err = cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(Fn));
    if (err != cudaSuccess) {
      (void)cudaGetLastError(); // Clear sticky runtime error before fallback launch.
      if (dev < 32 && (err == cudaErrorNoKernelImageForDevice || err == cudaErrorInvalidDeviceFunction)) {
        s_state[dev].store(1, std::memory_order_relaxed);
      }
      return false;
    }
    // Note: attr.ptxVersion is the compute_XX virtual arch the kernel was compiled for (not PTX ISA).
    // On a compute_75 PTX image JIT-compiled on sm_86, ptxVersion=75 while binaryVersion=86; gating on
    // ptxVersion >= 80 prevents launching a #else __trap() body under sub-80 PTX JIT.
    ok = (attr.ptxVersion >= 80) || (attr.ptxVersion == 0 && attr.binaryVersion >= 80);
  }
  if (dev < 32) {
    s_state[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
  }
  return ok;
}

bool calc_grid_1d(uint64_t total, uint32_t& grid_out) noexcept {
  if (total == 0) return false;
  const uint64_t blocks = (total - 1u) / kVaeBlock + 1u;
  if (blocks > kMaxGridX) return false;
  grid_out = static_cast<uint32_t>(blocks);
  return true;
}

__device__ __forceinline__ void chan_merge_f64(double& na, double& ma, double& m2a,
                                               double nb, double mb, double m2b) {
  if (nb <= 0.0) return;
  if (na <= 0.0) {
    na = nb;
    ma = mb;
    m2a = m2b;
    return;
  }
  const double n = na + nb;
  const double delta = mb - ma;
  const double ratio = nb / n;
  ma += delta * ratio;
  m2a += m2b + delta * delta * (na * ratio);
  na = n;
}

__device__ __forceinline__ void warp_chan_reduce_f64(double& n, double& m, double& m2) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const double nb = __shfl_down_sync(0xffffffffu, n, offset);
    const double mb = __shfl_down_sync(0xffffffffu, m, offset);
    const double m2b = __shfl_down_sync(0xffffffffu, m2, offset);
    chan_merge_f64(n, m, m2, nb, mb, m2b);
  }
}

__device__ __forceinline__ uint32_t pack_bf16x2_bits(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  uint32_t bits = 0u;
  memcpy(&bits, &v, sizeof(bits));
  return bits;
}

__device__ __forceinline__ float vae_silu(float v) {
  return v / (1.0f + __expf(-v));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr)
               : "memory");
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void split_f32_to_tf32_2(float v, uint32_t& hi, uint32_t& lo) {
  uint32_t h = 0u;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(h) : "f"(v));
  const float rem = v - __uint_as_float(h);
  uint32_t l = 0u;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(l) : "f"(rem));
  hi = h;
  lo = l;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ---- GroupNorm (per-thread FP32 Welford + FP64 Chan parallel merge + float4 vectorized) ----
// Single global read in Pass 1 (mean & variance simultaneously) + 1 read/write in Pass 2 (2R+1W total).
// Unconditionally immune to corner-pixel spikes and arbitrary per-channel DC offsets (zero anchor bias).
template <bool VEC4>
__global__ void vae_group_norm_kernel_f32(const float* x,
                                          const float* __restrict__ gamma,
                                          const float* __restrict__ beta,
                                          float* y,
                                          uint32_t c_per_g,
                                          uint64_t hw,
                                          float eps) {
  const uint32_t g = blockIdx.x;
  const uint32_t c0 = g * c_per_g;
  const uint64_t group_elems = static_cast<uint64_t>(c_per_g) * hw;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;
  const uint32_t num_warps = blockDim.x >> 5;

  const float* xg = x + static_cast<uint64_t>(c0) * hw;

  float t_count = 0.0f;
  float t_mean = 0.0f;
  float t_m2 = 0.0f;

  if constexpr (VEC4) {
    const uint64_t group_elems4 = group_elems >> 2;
    const auto* x4 = reinterpret_cast<const float4*>(xg);
    for (uint64_t idx = tid; idx < group_elems4; idx += blockDim.x) {
      const float4 v = x4[idx];
      const float bm = 0.25f * ((v.x + v.y) + (v.z + v.w));
      const float d0 = v.x - bm;
      const float d1 = v.y - bm;
      const float d2 = v.z - bm;
      const float d3 = v.w - bm;
      const float bm2 = __fmaf_rn(d0, d0, __fmaf_rn(d1, d1, __fmaf_rn(d2, d2, d3 * d3)));
      if (t_count == 0.0f) {
        t_mean = bm;
        t_m2 = bm2;
        t_count = 4.0f;
      } else {
        const float new_n = t_count + 4.0f;
        const float inv_n = __frcp_rn(new_n);
        const float delta = bm - t_mean;
        const float ratio = 4.0f * inv_n;
        t_mean = __fmaf_rn(delta, ratio, t_mean);
        t_m2 = __fmaf_rn(delta * delta, t_count * ratio, t_m2 + bm2);
        t_count = new_n;
      }
    }
  } else {
    for (uint64_t idx = tid; idx < group_elems; idx += blockDim.x) {
      const float v = xg[idx];
      if (t_count == 0.0f) {
        t_mean = v;
        t_m2 = 0.0f;
        t_count = 1.0f;
      } else {
        const float new_n = t_count + 1.0f;
        const float delta = v - t_mean;
        t_mean = __fmaf_rn(delta, __frcp_rn(new_n), t_mean);
        t_m2 = __fmaf_rn(delta, v - t_mean, t_m2);
        t_count = new_n;
      }
    }
  }

  double dn = static_cast<double>(t_count);
  double dm = static_cast<double>(t_mean);
  double dm2 = static_cast<double>(t_m2);
  warp_chan_reduce_f64(dn, dm, dm2);

  __shared__ double smem_n[32];
  __shared__ double smem_m[32];
  __shared__ double smem_m2[32];
  if (lane == 0u) {
    smem_n[warp] = dn;
    smem_m[warp] = dm;
    smem_m2[warp] = dm2;
  }
  __syncthreads();

  if (warp == 0u) {
    double bn = (lane < num_warps) ? smem_n[lane] : 0.0;
    double bm = (lane < num_warps) ? smem_m[lane] : 0.0;
    double bm2 = (lane < num_warps) ? smem_m2[lane] : 0.0;
    warp_chan_reduce_f64(bn, bm, bm2);
    if (lane == 0u) {
      smem_m[0] = bm;
      smem_m2[0] = (bn > 0.0) ? (bm2 / bn) : 0.0;
    }
  }
  __syncthreads();

  const float mean_f = static_cast<float>(smem_m[0]);
  const float inv_std = rsqrtf(fmaxf(0.0f, static_cast<float>(smem_m2[0])) + eps);

  // Pass 2: normalize + affine (channel-outer -> zero integer division, 2R+1W total across kernel).
  for (uint32_t c_off = 0; c_off < c_per_g; ++c_off) {
    const uint32_t ci = c0 + c_off;
    const float sc = (gamma ? gamma[ci] : 1.0f) * inv_std;
    const float bs = beta ? beta[ci] : 0.0f;
    const float* xc = x + static_cast<uint64_t>(ci) * hw;
    float* yc = y + static_cast<uint64_t>(ci) * hw;
    if constexpr (VEC4) {
      const uint64_t hw4 = hw >> 2;
      const auto* xc4 = reinterpret_cast<const float4*>(xc);
      auto* yc4 = reinterpret_cast<float4*>(yc);
      for (uint64_t p = tid; p < hw4; p += blockDim.x) {
        const float4 raw = xc4[p];
        yc4[p] = make_float4(__fmaf_rn(raw.x - mean_f, sc, bs),
                             __fmaf_rn(raw.y - mean_f, sc, bs),
                             __fmaf_rn(raw.z - mean_f, sc, bs),
                             __fmaf_rn(raw.w - mean_f, sc, bs));
      }
    } else {
      for (uint64_t p = tid; p < hw; p += blockDim.x) {
        yc[p] = __fmaf_rn(xc[p] - mean_f, sc, bs);
      }
    }
  }
}

__global__ void vae_silu_inplace_vec4_kernel_f32(float4* x, uint64_t count4) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count4) return;
  const float4 v = x[idx];
  x[idx] = make_float4(vae_silu(v.x), vae_silu(v.y), vae_silu(v.z), vae_silu(v.w));
}

__global__ void vae_silu_inplace_kernel_f32(float* x, uint64_t count) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  x[idx] = vae_silu(x[idx]);
}

__global__ void vae_conv2d_3x3_pad1_kernel_f32(const float* __restrict__ x,
                                               const float* __restrict__ weight,
                                               const float* __restrict__ bias,
                                               float* __restrict__ y,
                                               uint32_t in_c,
                                               uint32_t out_c,
                                               uint32_t height,
                                               uint32_t width) {
  const uint64_t hw = static_cast<uint64_t>(height) * width;
  const uint64_t total = static_cast<uint64_t>(out_c) * hw;
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const uint32_t oc = static_cast<uint32_t>(idx / hw);
  const uint64_t rem = idx - static_cast<uint64_t>(oc) * hw;
  const uint32_t oh = static_cast<uint32_t>(rem / width);
  const uint32_t ow = static_cast<uint32_t>(rem - static_cast<uint64_t>(oh) * width);

  float acc = bias ? bias[oc] : 0.0f;
  const float* w_oc = weight + static_cast<uint64_t>(oc) * in_c * 9ULL;
  for (uint32_t ic = 0; ic < in_c; ++ic) {
    const float* in_plane = x + static_cast<uint64_t>(ic) * hw;
    const float* k_plane = w_oc + static_cast<uint64_t>(ic) * 9ULL;
    #pragma unroll
    for (int kh = -1; kh <= 1; ++kh) {
      const int ih = static_cast<int>(oh) + kh;
      if (ih >= 0 && ih < static_cast<int>(height)) {
        const float* in_row = in_plane + static_cast<uint64_t>(ih) * width;
        const float* k_row = k_plane + (kh + 1) * 3;
        #pragma unroll
        for (int kw = -1; kw <= 1; ++kw) {
          const int iw = static_cast<int>(ow) + kw;
          if (iw >= 0 && iw < static_cast<int>(width)) {
            acc += in_row[iw] * k_row[kw + 1];
          }
        }
      }
    }
  }
  y[idx] = acc;
}

__global__ void vae_conv2d_1x1_kernel_f32(const float* __restrict__ x,
                                          const float* __restrict__ weight,
                                          const float* __restrict__ bias,
                                          float* __restrict__ y,
                                          uint32_t in_c,
                                          uint32_t out_c,
                                          uint64_t hw) {
  const uint64_t total = static_cast<uint64_t>(out_c) * hw;
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const uint32_t oc = static_cast<uint32_t>(idx / hw);
  const uint64_t p = idx - static_cast<uint64_t>(oc) * hw;
  float acc = bias ? bias[oc] : 0.0f;
  const float* w_oc = weight + static_cast<uint64_t>(oc) * in_c;
  for (uint32_t ic = 0; ic < in_c; ++ic) {
    acc += x[static_cast<uint64_t>(ic) * hw + p] * w_oc[ic];
  }
  y[idx] = acc;
}

__global__ void vae_upsample_nearest_2x_kernel_f32(const float* __restrict__ x,
                                                   float* __restrict__ y,
                                                   uint32_t channels,
                                                   uint32_t height,
                                                   uint32_t width) {
  const uint64_t in_hw = static_cast<uint64_t>(height) * width;
  const uint64_t total_in = static_cast<uint64_t>(channels) * in_hw;
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_in) return;

  const uint32_t c = static_cast<uint32_t>(idx / in_hw);
  const uint64_t rem = idx - static_cast<uint64_t>(c) * in_hw;
  const uint64_t ih = rem / width;
  const uint64_t iw = rem - ih * width;
  const float v = x[idx];

  const uint64_t out_w = static_cast<uint64_t>(width) * 2ULL;
  const uint64_t out_hw = (static_cast<uint64_t>(height) * 2ULL) * out_w;
  float* row0 = y + static_cast<uint64_t>(c) * out_hw + (ih * 2ULL) * out_w + iw * 2ULL;
  float* row1 = row0 + out_w;
  row0[0] = v;
  row0[1] = v;
  row1[0] = v;
  row1[1] = v;
}

__global__ void vae_chw_f32_to_rgb24_kernel(const float* __restrict__ chw,
                                            uint8_t* __restrict__ rgb,
                                            uint64_t hw) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= hw) return;
  #pragma unroll
  for (uint64_t c = 0; c < 3ULL; ++c) {
    float v = chw[c * hw + idx];
    v = fminf(1.0f, fmaxf(-1.0f, v));
    rgb[idx * 3ULL + c] = static_cast<uint8_t>(lrintf((v * 0.5f + 0.5f) * 255.0f));
  }
}

__global__ void vae_add_inplace_vec4_kernel_f32(float4* dst,
                                                const float4* src,
                                                uint64_t count4) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count4) return;
  const float4 a = dst[idx];
  const float4 b = src[idx];
  dst[idx] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__global__ void vae_add_inplace_kernel_f32(float* dst,
                                           const float* src,
                                           uint64_t count) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  dst[idx] += src[idx];
}

// ---- Implicit-GEMM BF16 Ampere Tensor Core Conv2D 3x3 (pad=1, stride=1) ----
// M = out_c (BM=64), N = hw (BN=128), K = in_c*9 (BK=32).
// CRITICAL COALESCING: xp = tid & 127u -> all 32 lanes of every warp read 32 CONTIGUOUS PIXELS
// at the EXACT SAME (ic, kh, kw) -> 100% coalesced 128B L1/L2 cache lines + uniform ic/kh/kw!
__global__ void vae_conv2d_3x3_pad1_mma_kernel(const float* __restrict__ x,
                                               const float* __restrict__ weight,
                                               const float* __restrict__ bias,
                                               float* __restrict__ y,
                                               uint32_t in_c,
                                               uint32_t out_c,
                                               uint32_t height,
                                               uint32_t width) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr uint32_t kBM = 64u;
  constexpr uint32_t kBN = 128u;
  constexpr uint32_t kBK = 32u;
  constexpr uint32_t kGroupM = 8u;

  __shared__ alignas(16) uint32_t s_w[2][kBM][16];
  __shared__ alignas(16) uint32_t s_x[2][kBN][16];

  const uint32_t tile_id = blockIdx.y * gridDim.x + blockIdx.x;
  const uint32_t tiles_per_group = kGroupM * gridDim.x;
  const uint32_t group_id = tile_id / tiles_per_group;
  const uint32_t first_m = group_id * kGroupM;
  const uint32_t group_size_m = min(gridDim.y - first_m, kGroupM);
  const uint32_t rem = tile_id - group_id * tiles_per_group;
  const uint32_t tile_m = first_m + (rem % group_size_m);
  const uint32_t tile_n = rem / group_size_m;

  const uint32_t hw = height * width;
  const uint32_t k_total = in_c * 9u;
  const uint32_t m_base = tile_m * kBM;
  const uint32_t n_base = tile_n * kBN;
  if (m_base >= out_c || n_base >= hw) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp_id >> 2;
  const uint32_t wn = warp_id & 3u;

  // W load: 256 threads -> 64 out_c rows x 4 chunks of 8 K.
  const uint32_t wr = tid >> 2;
  const uint32_t wc8 = tid & 3u;
  const uint32_t w_oc = m_base + wr;
  const float* w_row_ptr = (w_oc < out_c) ? (weight + static_cast<uint64_t>(w_oc) * k_total) : nullptr;
  const uint32_t w_c8_phys = (wc8 ^ ((wr >> 1) & 3u)) * 4u;

  // X im2col load: 128 contiguous pixels x 2 K-halves (16 K-values per thread).
  // Every warp reads 32 contiguous pixels at identical (ic, kh, kw) -> 100% coalesced!
  const uint32_t xp = tid & 127u;
  const uint32_t xk_half = tid >> 7;
  const uint32_t gp = n_base + xp;
  const bool valid_gp = gp < hw;
  const int oh = valid_gp ? static_cast<int>(gp / width) : -10;
  const int ow = valid_gp ? static_cast<int>(gp - static_cast<uint32_t>(oh) * width) : -10;
  const uint32_t x_c8_a = ((xk_half * 2u) ^ ((xp >> 1) & 3u)) * 4u;
  const uint32_t x_c8_b = ((xk_half * 2u + 1u) ^ ((xp >> 1) & 3u)) * 4u;

  auto load_tile_reg = [&](uint32_t k_tile, float wf[8], float xf[16]) {
    const uint32_t w_gk = k_tile + wc8 * 8u;
    if (w_row_ptr) {
      if (w_gk + 8u <= k_total && ((reinterpret_cast<uintptr_t>(w_row_ptr + w_gk) & 15u) == 0u)) {
        const float4 a = *reinterpret_cast<const float4*>(w_row_ptr + w_gk);
        const float4 b = *reinterpret_cast<const float4*>(w_row_ptr + w_gk + 4u);
        wf[0] = a.x; wf[1] = a.y; wf[2] = a.z; wf[3] = a.w;
        wf[4] = b.x; wf[5] = b.y; wf[6] = b.z; wf[7] = b.w;
      } else {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
          wf[i] = (w_gk + i < k_total) ? w_row_ptr[w_gk + i] : 0.0f;
        }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) wf[i] = 0.0f;
    }

    const uint32_t gk0 = k_tile + xk_half * 16u;
    if (valid_gp) {
      uint32_t ic = static_cast<uint32_t>((static_cast<uint64_t>(gk0) * 954437177ULL) >> 33);
      uint32_t k9 = gk0 - ic * 9u;
      #pragma unroll
      for (uint32_t i = 0; i < 16u; ++i) {
        const uint32_t gk = gk0 + i;
        float v = 0.0f;
        if (gk < k_total) {
          const int kh = (k9 >= 6u) ? 1 : (k9 >= 3u ? 0 : -1);
          const int kw = static_cast<int>(k9) - (kh + 1) * 3 - 1;
          const int ih = oh + kh;
          const int iw = ow + kw;
          if (static_cast<uint32_t>(ih) < height && static_cast<uint32_t>(iw) < width) {
            v = x[(static_cast<uint64_t>(ic) * height + static_cast<uint32_t>(ih)) * width +
                  static_cast<uint32_t>(iw)];
          }
        }
        xf[i] = v;
        ++k9;
        if (k9 == 9u) {
          k9 = 0u;
          ++ic;
        }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 16; ++i) xf[i] = 0.0f;
    }
  };

  auto store_stage = [&](uint32_t st, const float wf[8], const float xf[16]) {
    uint4 wp;
    wp.x = pack_bf16x2_bits(wf[0], wf[1]);
    wp.y = pack_bf16x2_bits(wf[2], wf[3]);
    wp.z = pack_bf16x2_bits(wf[4], wf[5]);
    wp.w = pack_bf16x2_bits(wf[6], wf[7]);
    *reinterpret_cast<uint4*>(&s_w[st][wr][w_c8_phys]) = wp;

    uint4 xa, xb;
    xa.x = pack_bf16x2_bits(xf[0], xf[1]);
    xa.y = pack_bf16x2_bits(xf[2], xf[3]);
    xa.z = pack_bf16x2_bits(xf[4], xf[5]);
    xa.w = pack_bf16x2_bits(xf[6], xf[7]);
    xb.x = pack_bf16x2_bits(xf[8], xf[9]);
    xb.y = pack_bf16x2_bits(xf[10], xf[11]);
    xb.z = pack_bf16x2_bits(xf[12], xf[13]);
    xb.w = pack_bf16x2_bits(xf[14], xf[15]);
    *reinterpret_cast<uint4*>(&s_x[st][xp][x_c8_a]) = xa;
    *reinterpret_cast<uint4*>(&s_x[st][xp][x_c8_b]) = xb;
  };

  float c[2][4][4] = {};
  float wf[8], xf[16];

  load_tile_reg(0u, wf, xf);
  store_stage(0u, wf, xf);
  __syncthreads();

  uint32_t stage = 0u;
  const uint32_t num_k_tiles = (k_total + kBK - 1u) / kBK;
  for (uint32_t kt = 0; kt < num_k_tiles; ++kt) {
    const bool has_next = (kt + 1u < num_k_tiles);
    if (has_next) {
      load_tile_reg((kt + 1u) * kBK, wf, xf);
    }

    #pragma unroll
    for (uint32_t ks = 0; ks < 2u; ++ks) {
      uint32_t a[2][4];
      #pragma unroll
      for (uint32_t mi = 0; mi < 2u; ++mi) {
        const uint32_t r = wm * 32u + mi * 16u + (lane & 15u);
        const uint32_t c8 = (ks * 2u + (lane >> 4)) ^ ((r >> 1) & 3u);
        ldmatrix_x4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], &s_w[stage][r][c8 * 4u]);
      }

      uint32_t breg[4][2];
      #pragma unroll
      for (uint32_t p = 0; p < 2u; ++p) {
        const uint32_t r = wn * 32u + p * 16u + ((lane >> 4) << 3) + (lane & 7u);
        const uint32_t c8 = (ks * 2u + ((lane >> 3) & 1u)) ^ ((r >> 1) & 3u);
        ldmatrix_x4(breg[p * 2u][0], breg[p * 2u][1], breg[p * 2u + 1u][0], breg[p * 2u + 1u][1],
                    &s_x[stage][r][c8 * 4u]);
      }

      #pragma unroll
      for (uint32_t mi = 0; mi < 2u; ++mi) {
        #pragma unroll
        for (uint32_t ni = 0; ni < 4u; ++ni) {
          mma_m16n8k16_bf16(c[mi][ni][0], c[mi][ni][1], c[mi][ni][2], c[mi][ni][3],
                            a[mi][0], a[mi][1], a[mi][2], a[mi][3],
                            breg[ni][0], breg[ni][1]);
        }
      }
    }

    if (has_next) {
      store_stage(stage ^ 1u, wf, xf);
      __syncthreads();
      stage ^= 1u;
    }
  }

  const uint32_t group = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  #pragma unroll
  for (uint32_t mi = 0; mi < 2u; ++mi) {
    const uint32_t oc0 = m_base + wm * 32u + mi * 16u + group;
    const uint32_t oc1 = oc0 + 8u;
    const float b0 = (bias && oc0 < out_c) ? bias[oc0] : 0.0f;
    const float b1 = (bias && oc1 < out_c) ? bias[oc1] : 0.0f;
    #pragma unroll
    for (uint32_t ni = 0; ni < 4u; ++ni) {
      const uint32_t p0 = n_base + wn * 32u + ni * 8u + tid4 * 2u;
      if (oc0 < out_c) {
        float* yp = y + static_cast<uint64_t>(oc0) * hw + p0;
        if (p0 + 1u < hw) {
          if ((reinterpret_cast<uintptr_t>(yp) & 7u) == 0u) {
            *reinterpret_cast<float2*>(yp) = make_float2(c[mi][ni][0] + b0, c[mi][ni][1] + b0);
          } else {
            yp[0] = c[mi][ni][0] + b0;
            yp[1] = c[mi][ni][1] + b0;
          }
        } else if (p0 < hw) {
          yp[0] = c[mi][ni][0] + b0;
        }
      }
      if (oc1 < out_c) {
        float* yp = y + static_cast<uint64_t>(oc1) * hw + p0;
        if (p0 + 1u < hw) {
          if ((reinterpret_cast<uintptr_t>(yp) & 7u) == 0u) {
            *reinterpret_cast<float2*>(yp) = make_float2(c[mi][ni][2] + b1, c[mi][ni][3] + b1);
          } else {
            yp[0] = c[mi][ni][2] + b1;
            yp[1] = c[mi][ni][3] + b1;
          }
        } else if (p0 < hw) {
          yp[0] = c[mi][ni][2] + b1;
        }
      }
    }
  }
#else
  __trap();
#endif
}

// ---- Implicit-GEMM BF16 Ampere Tensor Core Conv2D 1x1 ----
__global__ void vae_conv2d_1x1_mma_kernel(const float* __restrict__ x,
                                          const float* __restrict__ weight,
                                          const float* __restrict__ bias,
                                          float* __restrict__ y,
                                          uint32_t in_c,
                                          uint32_t out_c,
                                          uint32_t hw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr uint32_t kBM = 64u;
  constexpr uint32_t kBN = 128u;
  constexpr uint32_t kBK = 32u;
  constexpr uint32_t kGroupM = 8u;

  __shared__ alignas(16) uint32_t s_w[2][kBM][16];
  __shared__ alignas(16) uint32_t s_x[2][kBN][16];

  const uint32_t tile_id = blockIdx.y * gridDim.x + blockIdx.x;
  const uint32_t tiles_per_group = kGroupM * gridDim.x;
  const uint32_t group_id = tile_id / tiles_per_group;
  const uint32_t first_m = group_id * kGroupM;
  const uint32_t group_size_m = min(gridDim.y - first_m, kGroupM);
  const uint32_t rem = tile_id - group_id * tiles_per_group;
  const uint32_t tile_m = first_m + (rem % group_size_m);
  const uint32_t tile_n = rem / group_size_m;

  const uint32_t m_base = tile_m * kBM;
  const uint32_t n_base = tile_n * kBN;
  if (m_base >= out_c || n_base >= hw) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp_id >> 2;
  const uint32_t wn = warp_id & 3u;

  const uint32_t wr = tid >> 2;
  const uint32_t wc8 = tid & 3u;
  const uint32_t w_oc = m_base + wr;
  const float* w_row_ptr = (w_oc < out_c) ? (weight + static_cast<uint64_t>(w_oc) * in_c) : nullptr;
  const uint32_t w_c8_phys = (wc8 ^ ((wr >> 1) & 3u)) * 4u;

  const uint32_t xp = tid & 127u;
  const uint32_t xk_half = tid >> 7;
  const uint32_t gp = n_base + xp;
  const bool valid_gp = gp < hw;
  const uint32_t x_c8_a = ((xk_half * 2u) ^ ((xp >> 1) & 3u)) * 4u;
  const uint32_t x_c8_b = ((xk_half * 2u + 1u) ^ ((xp >> 1) & 3u)) * 4u;

  auto load_tile_reg = [&](uint32_t k_tile, float wf[8], float xf[16]) {
    const uint32_t w_gk = k_tile + wc8 * 8u;
    if (w_row_ptr) {
      if (w_gk + 8u <= in_c && ((reinterpret_cast<uintptr_t>(w_row_ptr + w_gk) & 15u) == 0u)) {
        const float4 a = *reinterpret_cast<const float4*>(w_row_ptr + w_gk);
        const float4 b = *reinterpret_cast<const float4*>(w_row_ptr + w_gk + 4u);
        wf[0] = a.x; wf[1] = a.y; wf[2] = a.z; wf[3] = a.w;
        wf[4] = b.x; wf[5] = b.y; wf[6] = b.z; wf[7] = b.w;
      } else {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
          wf[i] = (w_gk + i < in_c) ? w_row_ptr[w_gk + i] : 0.0f;
        }
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) wf[i] = 0.0f;
    }

    const uint32_t x_gk0 = k_tile + xk_half * 16u;
    if (valid_gp) {
      #pragma unroll
      for (uint32_t i = 0; i < 16u; ++i) {
        const uint32_t ic = x_gk0 + i;
        xf[i] = (ic < in_c) ? x[static_cast<uint64_t>(ic) * hw + gp] : 0.0f;
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 16; ++i) xf[i] = 0.0f;
    }
  };

  auto store_stage = [&](uint32_t st, const float wf[8], const float xf[16]) {
    uint4 wp;
    wp.x = pack_bf16x2_bits(wf[0], wf[1]);
    wp.y = pack_bf16x2_bits(wf[2], wf[3]);
    wp.z = pack_bf16x2_bits(wf[4], wf[5]);
    wp.w = pack_bf16x2_bits(wf[6], wf[7]);
    *reinterpret_cast<uint4*>(&s_w[st][wr][w_c8_phys]) = wp;

    uint4 xa, xb;
    xa.x = pack_bf16x2_bits(xf[0], xf[1]);
    xa.y = pack_bf16x2_bits(xf[2], xf[3]);
    xa.z = pack_bf16x2_bits(xf[4], xf[5]);
    xa.w = pack_bf16x2_bits(xf[6], xf[7]);
    xb.x = pack_bf16x2_bits(xf[8], xf[9]);
    xb.y = pack_bf16x2_bits(xf[10], xf[11]);
    xb.z = pack_bf16x2_bits(xf[12], xf[13]);
    xb.w = pack_bf16x2_bits(xf[14], xf[15]);
    *reinterpret_cast<uint4*>(&s_x[st][xp][x_c8_a]) = xa;
    *reinterpret_cast<uint4*>(&s_x[st][xp][x_c8_b]) = xb;
  };

  float c[2][4][4] = {};
  float wf[8], xf[16];

  load_tile_reg(0u, wf, xf);
  store_stage(0u, wf, xf);
  __syncthreads();

  uint32_t stage = 0u;
  const uint32_t num_k_tiles = (in_c + kBK - 1u) / kBK;
  for (uint32_t kt = 0; kt < num_k_tiles; ++kt) {
    const bool has_next = (kt + 1u < num_k_tiles);
    if (has_next) {
      load_tile_reg((kt + 1u) * kBK, wf, xf);
    }

    #pragma unroll
    for (uint32_t ks = 0; ks < 2u; ++ks) {
      uint32_t a[2][4];
      #pragma unroll
      for (uint32_t mi = 0; mi < 2u; ++mi) {
        const uint32_t r = wm * 32u + mi * 16u + (lane & 15u);
        const uint32_t c8 = (ks * 2u + (lane >> 4)) ^ ((r >> 1) & 3u);
        ldmatrix_x4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], &s_w[stage][r][c8 * 4u]);
      }

      uint32_t breg[4][2];
      #pragma unroll
      for (uint32_t p = 0; p < 2u; ++p) {
        const uint32_t r = wn * 32u + p * 16u + ((lane >> 4) << 3) + (lane & 7u);
        const uint32_t c8 = (ks * 2u + ((lane >> 3) & 1u)) ^ ((r >> 1) & 3u);
        ldmatrix_x4(breg[p * 2u][0], breg[p * 2u][1], breg[p * 2u + 1u][0], breg[p * 2u + 1u][1],
                    &s_x[stage][r][c8 * 4u]);
      }

      #pragma unroll
      for (uint32_t mi = 0; mi < 2u; ++mi) {
        #pragma unroll
        for (uint32_t ni = 0; ni < 4u; ++ni) {
          mma_m16n8k16_bf16(c[mi][ni][0], c[mi][ni][1], c[mi][ni][2], c[mi][ni][3],
                            a[mi][0], a[mi][1], a[mi][2], a[mi][3],
                            breg[ni][0], breg[ni][1]);
        }
      }
    }

    if (has_next) {
      store_stage(stage ^ 1u, wf, xf);
      __syncthreads();
      stage ^= 1u;
    }
  }

  const uint32_t group = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  #pragma unroll
  for (uint32_t mi = 0; mi < 2u; ++mi) {
    const uint32_t oc0 = m_base + wm * 32u + mi * 16u + group;
    const uint32_t oc1 = oc0 + 8u;
    const float b0 = (bias && oc0 < out_c) ? bias[oc0] : 0.0f;
    const float b1 = (bias && oc1 < out_c) ? bias[oc1] : 0.0f;
    #pragma unroll
    for (uint32_t ni = 0; ni < 4u; ++ni) {
      const uint32_t p0 = n_base + wn * 32u + ni * 8u + tid4 * 2u;
      if (oc0 < out_c) {
        float* yp = y + static_cast<uint64_t>(oc0) * hw + p0;
        if (p0 + 1u < hw) {
          if ((reinterpret_cast<uintptr_t>(yp) & 7u) == 0u) {
            *reinterpret_cast<float2*>(yp) = make_float2(c[mi][ni][0] + b0, c[mi][ni][1] + b0);
          } else {
            yp[0] = c[mi][ni][0] + b0;
            yp[1] = c[mi][ni][1] + b0;
          }
        } else if (p0 < hw) {
          yp[0] = c[mi][ni][0] + b0;
        }
      }
      if (oc1 < out_c) {
        float* yp = y + static_cast<uint64_t>(oc1) * hw + p0;
        if (p0 + 1u < hw) {
          if ((reinterpret_cast<uintptr_t>(yp) & 7u) == 0u) {
            *reinterpret_cast<float2*>(yp) = make_float2(c[mi][ni][2] + b1, c[mi][ni][3] + b1);
          } else {
            yp[0] = c[mi][ni][2] + b1;
            yp[1] = c[mi][ni][3] + b1;
          }
        } else if (p0 < hw) {
          yp[0] = c[mi][ni][2] + b1;
        }
      }
    }
  }
#else
  __trap();
#endif
}

// ---- Flux AE Mid-Attention SDPA (Parallel 4-C-warp 3-term TF32 FlashAttention-2, 0 B stack/spills) ----
// Precondition (enforced by launcher): channels == 4u * C_PER_WARP.
// All 4 C-warps execute concurrently on their own C_PER_WARP channel slice with compile-time unrolled
// accumulator indexing (0 B stack frame!). Union SMEM overlaps Q/K tiles with score reduction (33 KiB).
template <uint32_t C_PER_WARP>
__global__ void vae_mid_attn_sdpa_tf32_kernel(const float* q,
                                              const float* __restrict__ k,
                                              const float* __restrict__ v,
                                              float* out,
                                              uint32_t channels,
                                              uint32_t hw,
                                              float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr uint32_t kBr = 32u;
  constexpr uint32_t kBc = 32u;
  constexpr uint32_t kCStep = 32u;
  constexpr uint32_t kCTiles = C_PER_WARP / kCStep;
  constexpr uint32_t kD8 = C_PER_WARP / 8u;

  union SharedBuf {
    struct {
      float s_q[4][kBr][kCStep + 1u];   // 16,896 B
      float s_kv[4][kBc][kCStep + 1u];  // 16,896 B
    } qk;
    float s_s[2][4][16][kBc + 1u];      // 16,896 B
  };
  __shared__ SharedBuf smem;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t m_grp = warp_id >> 2;   // 0..1 (16 query rows each)
  const uint32_t c_grp = warp_id & 3u;   // 0..3 (C_PER_WARP channels each)
  const uint32_t group = lane >> 2;
  const uint32_t tid4 = lane & 3u;

  const uint32_t q_base = blockIdx.x * kBr;
  const uint32_t my_c_base = c_grp * C_PER_WARP;
  const uint32_t qr0 = m_grp * 16u + group;
  const uint32_t qr1 = qr0 + 8u;

  float o_acc[kD8][4];
  #pragma unroll
  for (uint32_t nd = 0; nd < kD8; ++nd) {
    o_acc[nd][0] = 0.0f;
    o_acc[nd][1] = 0.0f;
    o_acc[nd][2] = 0.0f;
    o_acc[nd][3] = 0.0f;
  }

  float m0 = -FLT_MAX;
  float m1 = -FLT_MAX;
  float l0 = 0.0f;
  float l1 = 0.0f;

  // Each c_grp has 2 warps (m_grp = 0 and m_grp = 1 = 64 threads).
  // For loading a [32 pixels x 32 channels] tile: lane = pixel (0..31, 100% coalesced along HW!),
  // m_grp selects half of the 32 channels (16 channels each).
  const uint32_t qp_glob = q_base + lane;
  const bool valid_qp = qp_glob < hw;

  for (uint32_t kv_start = 0; kv_start < hw; kv_start += kBc) {
    const uint32_t kp_glob = kv_start + lane;
    const bool valid_kp = kp_glob < hw;

    // 1. ALL 4 C-warps compute partial S[16 x 32] in parallel across kCTiles steps!
    float s_part[4][4] = {};

    #pragma unroll
    for (uint32_t ct = 0; ct < kCTiles; ++ct) {
      const uint32_t c_tile_base = my_c_base + ct * kCStep;
      #pragma unroll
      for (uint32_t ci = 0; ci < 16u; ++ci) {
        const uint32_t cl = m_grp * 16u + ci;
        const uint32_t cg = c_tile_base + cl;
        smem.qk.s_q[c_grp][lane][cl] = valid_qp ? (q[static_cast<uint64_t>(cg) * hw + qp_glob] * scale) : 0.0f;
        smem.qk.s_kv[c_grp][lane][cl] = valid_kp ? k[static_cast<uint64_t>(cg) * hw + kp_glob] : 0.0f;
      }
      __syncthreads();

      #pragma unroll
      for (uint32_t kd = 0; kd < kCStep; kd += 8u) {
        uint32_t qa_h0, qa_l0, qa_h1, qa_l1, qa_h2, qa_l2, qa_h3, qa_l3;
        split_f32_to_tf32_2(smem.qk.s_q[c_grp][qr0][kd + tid4], qa_h0, qa_l0);
        split_f32_to_tf32_2(smem.qk.s_q[c_grp][qr1][kd + tid4], qa_h1, qa_l1);
        split_f32_to_tf32_2(smem.qk.s_q[c_grp][qr0][kd + tid4 + 4u], qa_h2, qa_l2);
        split_f32_to_tf32_2(smem.qk.s_q[c_grp][qr1][kd + tid4 + 4u], qa_h3, qa_l3);

        #pragma unroll
        for (uint32_t nb = 0; nb < 4u; ++nb) {
          const uint32_t kr = nb * 8u + group;
          uint32_t kb_h0, kb_l0, kb_h1, kb_l1;
          split_f32_to_tf32_2(smem.qk.s_kv[c_grp][kr][kd + tid4], kb_h0, kb_l0);
          split_f32_to_tf32_2(smem.qk.s_kv[c_grp][kr][kd + tid4 + 4u], kb_h1, kb_l1);

          mma_m16n8k8_tf32(s_part[nb][0], s_part[nb][1], s_part[nb][2], s_part[nb][3],
                           qa_h0, qa_h1, qa_h2, qa_h3, kb_h0, kb_h1);
          mma_m16n8k8_tf32(s_part[nb][0], s_part[nb][1], s_part[nb][2], s_part[nb][3],
                           qa_h0, qa_h1, qa_h2, qa_h3, kb_l0, kb_l1);
          mma_m16n8k8_tf32(s_part[nb][0], s_part[nb][1], s_part[nb][2], s_part[nb][3],
                           qa_l0, qa_l1, qa_l2, qa_l3, kb_h0, kb_h1);
        }
      }
      __syncthreads();
    }

    // 2. Reduce partial S across the 4 C-warps via overlapped smem.s_s.
    #pragma unroll
    for (uint32_t nb = 0; nb < 4u; ++nb) {
      const uint32_t col0 = nb * 8u + tid4 * 2u;
      smem.s_s[m_grp][c_grp][group][col0] = s_part[nb][0];
      smem.s_s[m_grp][c_grp][group][col0 + 1u] = s_part[nb][1];
      smem.s_s[m_grp][c_grp][group + 8u][col0] = s_part[nb][2];
      smem.s_s[m_grp][c_grp][group + 8u][col0 + 1u] = s_part[nb][3];
    }
    __syncthreads();

    float row_max0 = -FLT_MAX;
    float row_max1 = -FLT_MAX;
    #pragma unroll
    for (uint32_t nb = 0; nb < 4u; ++nb) {
      const uint32_t col0 = nb * 8u + tid4 * 2u;
      const uint32_t col1 = col0 + 1u;
      float v0 = smem.s_s[m_grp][0][group][col0] + smem.s_s[m_grp][1][group][col0] +
                 smem.s_s[m_grp][2][group][col0] + smem.s_s[m_grp][3][group][col0];
      float v1 = smem.s_s[m_grp][0][group][col1] + smem.s_s[m_grp][1][group][col1] +
                 smem.s_s[m_grp][2][group][col1] + smem.s_s[m_grp][3][group][col1];
      float v2 = smem.s_s[m_grp][0][group + 8u][col0] + smem.s_s[m_grp][1][group + 8u][col0] +
                 smem.s_s[m_grp][2][group + 8u][col0] + smem.s_s[m_grp][3][group + 8u][col0];
      float v3 = smem.s_s[m_grp][0][group + 8u][col1] + smem.s_s[m_grp][1][group + 8u][col1] +
                 smem.s_s[m_grp][2][group + 8u][col1] + smem.s_s[m_grp][3][group + 8u][col1];
      if (kv_start + col0 >= hw) {
        v0 = -INFINITY;
        v2 = -INFINITY;
      }
      if (kv_start + col1 >= hw) {
        v1 = -INFINITY;
        v3 = -INFINITY;
      }
      s_part[nb][0] = v0;
      s_part[nb][1] = v1;
      s_part[nb][2] = v2;
      s_part[nb][3] = v3;
      row_max0 = fmaxf(row_max0, fmaxf(v0, v1));
      row_max1 = fmaxf(row_max1, fmaxf(v2, v3));
    }
    row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
    row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
    row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
    row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));

    const float m0_new = fmaxf(m0, row_max0);
    const float m1_new = fmaxf(m1, row_max1);
    const float alpha0 = __expf(m0 - m0_new);
    const float alpha1 = __expf(m1 - m1_new);

    float row_sum0 = 0.0f;
    float row_sum1 = 0.0f;
    #pragma unroll
    for (uint32_t nb = 0; nb < 4u; ++nb) {
      s_part[nb][0] = __expf(s_part[nb][0] - m0_new);
      s_part[nb][1] = __expf(s_part[nb][1] - m0_new);
      s_part[nb][2] = __expf(s_part[nb][2] - m1_new);
      s_part[nb][3] = __expf(s_part[nb][3] - m1_new);
      row_sum0 += s_part[nb][0] + s_part[nb][1];
      row_sum1 += s_part[nb][2] + s_part[nb][3];
    }
    row_sum0 += __shfl_xor_sync(0xffffffffu, row_sum0, 1);
    row_sum0 += __shfl_xor_sync(0xffffffffu, row_sum0, 2);
    row_sum1 += __shfl_xor_sync(0xffffffffu, row_sum1, 1);
    row_sum1 += __shfl_xor_sync(0xffffffffu, row_sum1, 2);

    l0 = l0 * alpha0 + row_sum0;
    l1 = l1 * alpha1 + row_sum1;
    m0 = m0_new;
    m1 = m1_new;

    #pragma unroll
    for (uint32_t nd = 0; nd < kD8; ++nd) {
      o_acc[nd][0] *= alpha0;
      o_acc[nd][1] *= alpha0;
      o_acc[nd][2] *= alpha1;
      o_acc[nd][3] *= alpha1;
    }

    // Store P[32 x 32] into unused smem.qk.s_q[0] (frees 48 registers -> 0 spills on sm_120!).
    __syncthreads();
    if (c_grp == 0u) {
      #pragma unroll
      for (uint32_t nb = 0; nb < 4u; ++nb) {
        const uint32_t col0 = nb * 8u + tid4 * 2u;
        smem.qk.s_q[0][qr0][col0] = s_part[nb][0];
        smem.qk.s_q[0][qr0][col0 + 1u] = s_part[nb][1];
        smem.qk.s_q[0][qr1][col0] = s_part[nb][2];
        smem.qk.s_q[0][qr1][col0 + 1u] = s_part[nb][3];
      }
    }

    // 3. ALL 4 C-warps accumulate O += P * V in parallel with compile-time constant ct*4 + nsub!
    #pragma unroll
    for (uint32_t ct = 0; ct < kCTiles; ++ct) {
      const uint32_t c_tile_base = my_c_base + ct * kCStep;
      #pragma unroll
      for (uint32_t ci = 0; ci < 16u; ++ci) {
        const uint32_t cl = m_grp * 16u + ci;
        const uint32_t cg = c_tile_base + cl;
        smem.qk.s_kv[c_grp][lane][cl] = valid_kp ? v[static_cast<uint64_t>(cg) * hw + kp_glob] : 0.0f;
      }
      __syncthreads();

      #pragma unroll 1
      for (uint32_t nb = 0; nb < 4u; ++nb) {
        const uint32_t k0 = nb * 8u;
        uint32_t pa_h0, pa_l0, pa_h1, pa_l1, pa_h2, pa_l2, pa_h3, pa_l3;
        split_f32_to_tf32_2(smem.qk.s_q[0][qr0][k0 + tid4], pa_h0, pa_l0);
        split_f32_to_tf32_2(smem.qk.s_q[0][qr1][k0 + tid4], pa_h1, pa_l1);
        split_f32_to_tf32_2(smem.qk.s_q[0][qr0][k0 + tid4 + 4u], pa_h2, pa_l2);
        split_f32_to_tf32_2(smem.qk.s_q[0][qr1][k0 + tid4 + 4u], pa_h3, pa_l3);

        const uint32_t vr0 = k0 + tid4;
        const uint32_t vr1 = vr0 + 4u;
        #pragma unroll
        for (uint32_t nsub = 0; nsub < 4u; ++nsub) {
          const uint32_t dc = nsub * 8u + group;
          uint32_t vb_h0, vb_l0, vb_h1, vb_l1;
          split_f32_to_tf32_2(smem.qk.s_kv[c_grp][vr0][dc], vb_h0, vb_l0);
          split_f32_to_tf32_2(smem.qk.s_kv[c_grp][vr1][dc], vb_h1, vb_l1);

          mma_m16n8k8_tf32(o_acc[ct * 4u + nsub][0], o_acc[ct * 4u + nsub][1],
                           o_acc[ct * 4u + nsub][2], o_acc[ct * 4u + nsub][3],
                           pa_h0, pa_h1, pa_h2, pa_h3, vb_h0, vb_h1);
          mma_m16n8k8_tf32(o_acc[ct * 4u + nsub][0], o_acc[ct * 4u + nsub][1],
                           o_acc[ct * 4u + nsub][2], o_acc[ct * 4u + nsub][3],
                           pa_h0, pa_h1, pa_h2, pa_h3, vb_l0, vb_l1);
          mma_m16n8k8_tf32(o_acc[ct * 4u + nsub][0], o_acc[ct * 4u + nsub][1],
                           o_acc[ct * 4u + nsub][2], o_acc[ct * 4u + nsub][3],
                           pa_l0, pa_l1, pa_l2, pa_l3, vb_h0, vb_h1);
        }
      }
      __syncthreads();
    }
  }

  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const uint32_t gq0 = q_base + m_grp * 16u + group;
  const uint32_t gq1 = gq0 + 8u;

  #pragma unroll
  for (uint32_t nd = 0; nd < kD8; ++nd) {
    const uint32_t c0 = my_c_base + nd * 8u + tid4 * 2u;
    const uint32_t c1 = c0 + 1u;
    if (gq0 < hw) {
      if (c0 < channels) out[static_cast<uint64_t>(c0) * hw + gq0] = o_acc[nd][0] * inv_l0;
      if (c1 < channels) out[static_cast<uint64_t>(c1) * hw + gq0] = o_acc[nd][1] * inv_l0;
    }
    if (gq1 < hw) {
      if (c0 < channels) out[static_cast<uint64_t>(c0) * hw + gq1] = o_acc[nd][2] * inv_l1;
      if (c1 < channels) out[static_cast<uint64_t>(c1) * hw + gq1] = o_acc[nd][3] * inv_l1;
    }
  }
#else
  __trap();
#endif
}

__global__ void vae_mid_attn_sdpa_kernel_f32(const float* q,
                                             const float* __restrict__ k,
                                             const float* __restrict__ v,
                                             float* out,
                                             uint32_t channels,
                                             uint32_t hw,
                                             float scale) {
  const uint32_t qi = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (qi >= hw) return;

  extern __shared__ float smem[];
  float* s_q = smem;
  float* s_acc = smem + channels;
  static_assert(kVaeBlock == 256u, "s_red assumes 8 warps");
  float* s_red = s_acc + channels;

  for (uint32_t c = tid; c < channels; c += blockDim.x) {
    s_q[c] = q[static_cast<uint64_t>(c) * hw + qi];
    s_acc[c] = 0.0f;
  }
  __syncthreads();

  float m = -FLT_MAX;
  float denom = 0.0f;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  for (uint32_t kj = 0; kj < hw; ++kj) {
    float dot = 0.0f;
    for (uint32_t c = tid; c < channels; c += blockDim.x) {
      dot += s_q[c] * k[static_cast<uint64_t>(c) * hw + kj];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    }
    if (lane == 0u) s_red[warp] = dot;
    __syncthreads();
    if (tid == 0u) {
      float total = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) total += s_red[w];
      s_red[0] = total * scale;
    }
    __syncthreads();
    const float score = s_red[0];
    const float m_new = fmaxf(m, score);
    const float alpha = __expf(m - m_new);
    const float beta = __expf(score - m_new);
    m = m_new;
    denom = denom * alpha + beta;
    for (uint32_t c = tid; c < channels; c += blockDim.x) {
      s_acc[c] = s_acc[c] * alpha + beta * v[static_cast<uint64_t>(c) * hw + kj];
    }
    __syncthreads();
  }

  const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  for (uint32_t c = tid; c < channels; c += blockDim.x) {
    out[static_cast<uint64_t>(c) * hw + qi] = s_acc[c] * inv;
  }
}

} // namespace

int launch_vae_group_norm_f32(const float* d_x,
                              const float* d_gamma,
                              const float* d_beta,
                              float* d_y,
                              uint32_t channels,
                              uint32_t height,
                              uint32_t width,
                              uint32_t num_groups,
                              float eps,
                              void* stream) noexcept {
  if (!d_x || !d_y || channels == 0 || height == 0 || width == 0 || num_groups == 0) return -1;
  if ((channels % num_groups) != 0 || num_groups > kMaxGridX) return -1;
  if (!std::isfinite(eps) || eps < 0.0f) return -1;
  const uint32_t c_per_g = channels / num_groups;
  const uint64_t hw = static_cast<uint64_t>(height) * width;
  const uint64_t group_elems = static_cast<uint64_t>(c_per_g) * hw;
  const uint32_t threads = (group_elems >= 16384ULL) ? 1024u : kVaeBlock;
  const bool vec4 = ((hw & 3ULL) == 0ULL) &&
                    ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(d_y) & 15u) == 0u);
  auto s = static_cast<cudaStream_t>(stream);
  if (vec4) {
    vae_group_norm_kernel_f32<true><<<num_groups, threads, 0, s>>>(
        d_x, d_gamma, d_beta, d_y, c_per_g, hw, eps);
  } else {
    vae_group_norm_kernel_f32<false><<<num_groups, threads, 0, s>>>(
        d_x, d_gamma, d_beta, d_y, c_per_g, hw, eps);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int launch_vae_silu_inplace_f32(float* d_x, uint64_t count, void* stream) noexcept {
  if (!d_x || count == 0) return -1;
  auto s = static_cast<cudaStream_t>(stream);
  if (((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u) && ((count & 3ULL) == 0ULL)) {
    uint32_t grid4 = 0;
    if (calc_grid_1d(count >> 2, grid4)) {
      vae_silu_inplace_vec4_kernel_f32<<<grid4, kVaeBlock, 0, s>>>(
          reinterpret_cast<float4*>(d_x), count >> 2);
      return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
    }
  }
  uint32_t grid = 0;
  if (!calc_grid_1d(count, grid)) return -1;
  vae_silu_inplace_kernel_f32<<<grid, kVaeBlock, 0, s>>>(d_x, count);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int launch_vae_conv2d_3x3_pad1_f32(const float* d_x,
                                   const float* d_weight,
                                   const float* d_bias,
                                   float* d_y,
                                   uint32_t in_c,
                                   uint32_t out_c,
                                   uint32_t height,
                                   uint32_t width,
                                   void* stream) noexcept {
  if (!d_x || !d_weight || !d_y || d_x == d_y || in_c == 0 || out_c == 0 || height == 0 || width == 0) return -1;
  const uint64_t hw = static_cast<uint64_t>(height) * width;
  const uint64_t k_total = static_cast<uint64_t>(in_c) * 9ULL;
  auto s = static_cast<cudaStream_t>(stream);
  if (hw >= 16ULL && hw <= 65535ULL * 128ULL && out_c >= 16u &&
      k_total >= 32ULL && k_total <= 0x7fffffffULL &&
      vae_kernel_supports_sm80<vae_conv2d_3x3_pad1_mma_kernel>()) {
    const uint32_t gx = static_cast<uint32_t>(1ULL + (hw - 1ULL) / 128ULL);
    const uint32_t gy = 1u + (out_c - 1u) / 64u;
    if (gx <= 65535u && gy <= 65535u) {
      const dim3 grid(gx, gy, 1u);
      vae_conv2d_3x3_pad1_mma_kernel<<<grid, 256u, 0, s>>>(
          d_x, d_weight, d_bias, d_y, in_c, out_c, height, width);
      return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
    }
  }
  const uint64_t total = static_cast<uint64_t>(out_c) * hw;
  uint32_t grid = 0;
  if (!calc_grid_1d(total, grid)) return -1;
  vae_conv2d_3x3_pad1_kernel_f32<<<grid, kVaeBlock, 0, s>>>(
      d_x, d_weight, d_bias, d_y, in_c, out_c, height, width);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int launch_vae_conv2d_1x1_f32(const float* d_x,
                              const float* d_weight,
                              const float* d_bias,
                              float* d_y,
                              uint32_t in_c,
                              uint32_t out_c,
                              uint32_t height,
                              uint32_t width,
                              void* stream) noexcept {
  if (!d_x || !d_weight || !d_y || d_x == d_y || in_c == 0 || out_c == 0 || height == 0 || width == 0) return -1;
  const uint64_t hw = static_cast<uint64_t>(height) * width;
  auto s = static_cast<cudaStream_t>(stream);
  if (hw >= 16ULL && hw <= 65535ULL * 128ULL && out_c >= 16u &&
      in_c >= 32u && in_c <= 0x7fffffffu &&
      vae_kernel_supports_sm80<vae_conv2d_1x1_mma_kernel>()) {
    const uint32_t gx = static_cast<uint32_t>(1ULL + (hw - 1ULL) / 128ULL);
    const uint32_t gy = 1u + (out_c - 1u) / 64u;
    if (gx <= 65535u && gy <= 65535u) {
      const dim3 grid(gx, gy, 1u);
      vae_conv2d_1x1_mma_kernel<<<grid, 256u, 0, s>>>(
          d_x, d_weight, d_bias, d_y, in_c, out_c, static_cast<uint32_t>(hw));
      return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
    }
  }
  const uint64_t total = static_cast<uint64_t>(out_c) * hw;
  uint32_t grid = 0;
  if (!calc_grid_1d(total, grid)) return -1;
  vae_conv2d_1x1_kernel_f32<<<grid, kVaeBlock, 0, s>>>(
      d_x, d_weight, d_bias, d_y, in_c, out_c, hw);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int launch_vae_upsample_nearest_2x_f32(const float* d_x,
                                       float* d_y,
                                       uint32_t channels,
                                       uint32_t height,
                                       uint32_t width,
                                       void* stream) noexcept {
  if (!d_x || !d_y || d_x == d_y || channels == 0 || height == 0 || width == 0) return -1;
  const uint64_t total_in = static_cast<uint64_t>(channels) * height * width;
  uint32_t grid = 0;
  if (!calc_grid_1d(total_in, grid)) return -1;
  vae_upsample_nearest_2x_kernel_f32<<<grid, kVaeBlock, 0, static_cast<cudaStream_t>(stream)>>>(
      d_x, d_y, channels, height, width);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int launch_vae_chw_f32_to_rgb24(const float* d_chw,
                                uint8_t* d_rgb,
                                uint32_t height,
                                uint32_t width,
                                void* stream) noexcept {
  if (!d_chw || !d_rgb || static_cast<const void*>(d_chw) == static_cast<const void*>(d_rgb) ||
      height == 0 || width == 0) return -1;
  const uint64_t hw = static_cast<uint64_t>(height) * width;
  uint32_t grid = 0;
  if (!calc_grid_1d(hw, grid)) return -1;
  vae_chw_f32_to_rgb24_kernel<<<grid, kVaeBlock, 0, static_cast<cudaStream_t>(stream)>>>(d_chw, d_rgb, hw);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int launch_vae_add_inplace_f32(float* d_dst,
                               const float* d_src,
                               uint64_t count,
                               void* stream) noexcept {
  if (!d_dst || !d_src || count == 0) return -1;
  auto s = static_cast<cudaStream_t>(stream);
  if (((reinterpret_cast<uintptr_t>(d_dst) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(d_src) & 15u) == 0u) &&
      ((count & 3ULL) == 0ULL)) {
    uint32_t grid4 = 0;
    if (calc_grid_1d(count >> 2, grid4)) {
      vae_add_inplace_vec4_kernel_f32<<<grid4, kVaeBlock, 0, s>>>(
          reinterpret_cast<float4*>(d_dst), reinterpret_cast<const float4*>(d_src), count >> 2);
      return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
    }
  }
  uint32_t grid = 0;
  if (!calc_grid_1d(count, grid)) return -1;
  vae_add_inplace_kernel_f32<<<grid, kVaeBlock, 0, s>>>(d_dst, d_src, count);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int launch_vae_mid_attn_sdpa_f32(const float* d_q,
                                 const float* d_k,
                                 const float* d_v,
                                 float* d_out,
                                 uint32_t channels,
                                 uint32_t hw,
                                 void* stream) noexcept {
  if (!d_q || !d_k || !d_v || !d_out || d_out == d_k || d_out == d_v ||
      channels == 0u || channels > 1024u || hw == 0u || hw > 65535u) {
    return -1;
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(channels));
  auto s = static_cast<cudaStream_t>(stream);
  if (hw >= 32u && (channels == 128u || channels == 256u || channels == 512u) &&
      vae_kernel_supports_sm80<vae_mid_attn_sdpa_tf32_kernel<128u>>()) {
    const uint32_t grid = (hw + 31u) / 32u;
    if (channels == 512u) {
      vae_mid_attn_sdpa_tf32_kernel<128u><<<grid, 256u, 0, s>>>(d_q, d_k, d_v, d_out, channels, hw, scale);
    } else if (channels == 256u) {
      vae_mid_attn_sdpa_tf32_kernel<64u><<<grid, 256u, 0, s>>>(d_q, d_k, d_v, d_out, channels, hw, scale);
    } else {
      vae_mid_attn_sdpa_tf32_kernel<32u><<<grid, 256u, 0, s>>>(d_q, d_k, d_v, d_out, channels, hw, scale);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
  }
  const size_t smem = static_cast<size_t>(channels * 2u + 8u) * sizeof(float);
  vae_mid_attn_sdpa_kernel_f32<<<hw, kVaeBlock, smem, s>>>(
      d_q, d_k, d_v, d_out, channels, hw, scale);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

} // namespace felsic::kernels
#endif
