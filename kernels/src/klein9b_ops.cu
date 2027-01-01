// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/klein9b_ops.hpp"

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace felsic::kernels {

namespace {

inline int current_device_sm_major() noexcept {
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
inline bool kernel_supports_sm80() noexcept {
  static std::atomic<int> s_state[32] = {}; // 0=unknown, 1=no, 2=yes
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  if (dev < 32) {
    const int st = s_state[dev].load(std::memory_order_relaxed);
    if (st != 0) return st == 2;
  }
  bool ok = false;
  if (current_device_sm_major() >= 8) {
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

inline float fp16_to_f32_host(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
  uint32_t f_bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      f_bits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      f_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    f_bits = sign | 0x7F800000u | (mant << 13);
  } else {
    f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f_bits, sizeof(out));
  return out;
}

__host__ __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  const uint32_t bits = static_cast<uint32_t>(b) << 16;
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

__device__ __forceinline__ float fp16_to_f32_dev(uint16_t h) {
  __half_raw raw;
  raw.x = h;
  return __half2float(__half(raw));
}

// Bit-exact full-rate FP32 conversion for nibble in [0..15] -> float(nib - 8).
__device__ __forceinline__ float q4_nib_to_f32(uint32_t nib) {
  return __fsub_rn(__uint_as_float(0x4B000000u | nib), 8388616.0f);
}

__device__ __forceinline__ uint32_t pack_bf16x2_bits(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  uint32_t bits = 0u;
  memcpy(&bits, &v, sizeof(bits));
  return bits;
}

__device__ __forceinline__ float2 bf16x2_u32_to_f2(uint32_t bits) {
  __nv_bfloat162 v;
  memcpy(&v, &bits, sizeof(v));
  return __bfloat1622float2(v);
}

__device__ __forceinline__ uint32_t load_u32_a2(const uint8_t* p) {
  const auto* p16 = reinterpret_cast<const uint16_t*>(p);
  const uint32_t lo = p16[0];
  const uint32_t hi = p16[1];
  return lo | (hi << 16);
}

__device__ __forceinline__ uint32_t load_u32_bytes(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ uint16_t load_u16_bytes(const uint8_t* p) {
  return static_cast<uint16_t>(static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8));
}

inline bool klein_ranges_overlap(const void* a, size_t na, const void* b, size_t nb) noexcept {
  if (!a || !b || na == 0u || nb == 0u) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  return (pa < pb) ? ((pb - pa) < na) : ((pa - pb) < nb);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void cp_async_cg_16_z(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(addr), "l"(gmem_ptr), "r"(src_bytes)
               : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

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

// ---- Q4_0 Warp-per-Row GEMV v1 (baseline reference kernel, 0B shared mem) ----
__global__ void q4_0_gemv_f32_kernel(const BlockQ4_0* __restrict__ w,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     uint32_t rows,
                                     uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  if (row >= rows) return;

  const BlockQ4_0* row_ptr = w + static_cast<size_t>(row) * blocks_per_row;
  float acc = 0.0f;

  for (uint32_t b = lane; b < blocks_per_row; b += 32u) {
    const BlockQ4_0& blk = row_ptr[b];
    const float d = fp16_to_f32_dev(blk.d);
    const float* xb = x + static_cast<size_t>(b) * kQk40;
    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint8_t qbyte = blk.qs[i];
      const float q0 = q4_nib_to_f32(qbyte & 0x0Fu);
      const float q1 = q4_nib_to_f32(qbyte >> 4);
      local_sum += q0 * xb[i] + q1 * xb[i + 16];
    }
    acc += d * local_sum;
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// ---- Q4_0 Coalesced GEMV v2 (1 row/warp, zero-divergence 36B pair-aligned 32-bit __ldg + funnelshift) ----
// W_MODE: 2 = 4B-aligned row & even bpr (reads 2 contiguous BlockQ4_0 = 9 aligned uint32s / 4 lanes, 0 divergence!),
//         1 = 2B-aligned, 0 = byte-safe.
template <int W_MODE, bool X_A16>
__global__ void q4_0_gemv_coalesced_f32_kernel(const BlockQ4_0* __restrict__ w,
                                               const float* __restrict__ x,
                                               float* __restrict__ y,
                                               uint32_t rows,
                                               uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  if (row >= rows) return;

  const uint32_t sub = lane & 3u;
  const uint32_t b_off = lane >> 2;
  const auto* row_bytes = reinterpret_cast<const uint8_t*>(w) +
                          static_cast<size_t>(row) * blocks_per_row * sizeof(BlockQ4_0);
  const uint32_t grp_lane0 = lane & ~3u;
  float acc = 0.0f;

  auto dot_q4_x = [&](uint32_t q4, uint32_t b) -> float {
    const float* xb = x + static_cast<size_t>(b) * kQk40 + sub * 4u;
    float4 xlo, xhi;
    if constexpr (X_A16) {
      xlo = __ldg(reinterpret_cast<const float4*>(xb));
      xhi = __ldg(reinterpret_cast<const float4*>(xb + 16u));
    } else {
      xlo = make_float4(xb[0], xb[1], xb[2], xb[3]);
      xhi = make_float4(xb[16], xb[17], xb[18], xb[19]);
    }
    float s = q4_nib_to_f32(q4 & 0x0Fu) * xlo.x;
    s = __fmaf_rn(q4_nib_to_f32((q4 >> 8) & 0x0Fu), xlo.y, s);
    s = __fmaf_rn(q4_nib_to_f32((q4 >> 16) & 0x0Fu), xlo.z, s);
    s = __fmaf_rn(q4_nib_to_f32((q4 >> 24) & 0x0Fu), xlo.w, s);
    s = __fmaf_rn(q4_nib_to_f32((q4 >> 4) & 0x0Fu), xhi.x, s);
    s = __fmaf_rn(q4_nib_to_f32((q4 >> 12) & 0x0Fu), xhi.y, s);
    s = __fmaf_rn(q4_nib_to_f32((q4 >> 20) & 0x0Fu), xhi.z, s);
    s = __fmaf_rn(q4_nib_to_f32(q4 >> 28), xhi.w, s);
    return s;
  };

  if constexpr (W_MODE == 2) {
    // 8 groups of 4 lanes process 8 pairs = 16 contiguous blocks (288B) per warp iteration, 0 divergence!
    uint32_t b_base = 0u;
    for (; b_base + 16u <= blocks_per_row; b_base += 16u) {
      const uint32_t b0 = b_base + b_off * 2u;
      const auto* p32 = reinterpret_cast<const uint32_t*>(row_bytes + static_cast<size_t>(b0) * sizeof(BlockQ4_0));
      const uint32_t u0 = __ldg(p32 + sub);
      const uint32_t w4 = __ldg(p32 + 4u);
      const uint32_t u1 = __ldg(p32 + 5u + sub);
      const uint32_t u0_shr = __shfl_down_sync(0xffffffffu, u0, 1);
      const uint32_t u0_hi = (sub == 3u) ? w4 : u0_shr;
      const uint32_t w0 = __shfl_sync(0xffffffffu, u0, grp_lane0);
      const float d0 = fp16_to_f32_dev(static_cast<uint16_t>(w0 & 0xFFFFu));
      const float d1 = fp16_to_f32_dev(static_cast<uint16_t>(w4 >> 16));
      const uint32_t q4_0 = __funnelshift_r(u0, u0_hi, 16u);
      acc = __fmaf_rn(d0, dot_q4_x(q4_0, b0), acc);
      acc = __fmaf_rn(d1, dot_q4_x(u1, b0 + 1u), acc);
    }
    for (; b_base < blocks_per_row; b_base += 8u) {
      const uint32_t b = b_base + b_off;
      if (b < blocks_per_row) {
        const uint8_t* blk_ptr = row_bytes + static_cast<size_t>(b) * sizeof(BlockQ4_0);
        const float d = fp16_to_f32_dev(__ldg(reinterpret_cast<const uint16_t*>(blk_ptr)));
        const uint32_t q4 = load_u32_a2(blk_ptr + 2u + sub * 4u);
        acc = __fmaf_rn(d, dot_q4_x(q4, b), acc);
      }
    }
  } else {
    for (uint32_t b = b_off; b < blocks_per_row; b += 8u) {
      const uint8_t* blk_ptr = row_bytes + static_cast<size_t>(b) * sizeof(BlockQ4_0);
      uint16_t d_bits;
      uint32_t q4;
      if constexpr (W_MODE == 1) {
        d_bits = __ldg(reinterpret_cast<const uint16_t*>(blk_ptr));
        q4 = load_u32_a2(blk_ptr + 2u + sub * 4u);
      } else {
        d_bits = load_u16_bytes(blk_ptr);
        q4 = load_u32_bytes(blk_ptr + 2u + sub * 4u);
      }
      acc = __fmaf_rn(fp16_to_f32_dev(d_bits), dot_q4_x(q4, b), acc);
    }
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0u) y[row] = acc;
}

// ---- Q4_0 Batched DiT GEMM (M < 16 FP32 exact fallback: 1 warp = 1 row x 8 tokens) ----
__global__ void q4_0_gemm_f32_kernel(const BlockQ4_0* __restrict__ w,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     uint32_t m_tokens,
                                     uint32_t n_rows,
                                     uint32_t k_cols,
                                     uint32_t blocks_per_row) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  const uint32_t m_base = blockIdx.y * 8u;
  if (row >= n_rows || m_base >= m_tokens) return;

  const uint32_t sub = lane & 7u;
  const uint32_t b_off = lane >> 3;
  const BlockQ4_0* row_ptr = w + static_cast<size_t>(row) * blocks_per_row;
  const uint32_t valid_m = (m_tokens - m_base < 8u) ? (m_tokens - m_base) : 8u;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (uint32_t b_base = 0; b_base < blocks_per_row; b_base += 4u) {
    const uint32_t b = b_base + b_off;
    if (b < blocks_per_row) {
      const BlockQ4_0& blk = row_ptr[b];
      const float d = fp16_to_f32_dev(blk.d);
      const uint8_t qbyte0 = blk.qs[sub * 2u];
      const uint8_t qbyte1 = blk.qs[sub * 2u + 1u];

      const float w0_lo = d * q4_nib_to_f32(qbyte0 & 0x0Fu);
      const float w1_lo = d * q4_nib_to_f32(qbyte1 & 0x0Fu);
      const float w0_hi = d * q4_nib_to_f32(qbyte0 >> 4);
      const float w1_hi = d * q4_nib_to_f32(qbyte1 >> 4);

      const uint32_t k_off = b * kQk40 + sub * 2u;
      if (valid_m == 8u) {
        #pragma unroll
        for (int tm = 0; tm < 8; ++tm) {
          const float* xm = x + static_cast<size_t>(m_base + tm) * k_cols + k_off;
          acc[tm] += w0_lo * xm[0] + w1_lo * xm[1] + w0_hi * xm[16] + w1_hi * xm[17];
        }
      } else {
        #pragma unroll
        for (int tm = 0; tm < 8; ++tm) {
          if (static_cast<uint32_t>(tm) < valid_m) {
            const float* xm = x + static_cast<size_t>(m_base + tm) * k_cols + k_off;
            acc[tm] += w0_lo * xm[0] + w1_lo * xm[1] + w0_hi * xm[16] + w1_hi * xm[17];
          }
        }
      }
    }
  }

  #pragma unroll
  for (int tm = 0; tm < 8; ++tm) {
    const float sum = warp_reduce_sum(acc[tm]);
    if (lane == 0u && static_cast<uint32_t>(tm) < valid_m) {
      y[static_cast<size_t>(m_base + tm) * n_rows + row] = sum;
    }
  }
}

// ---- Fused AdaLN Modulation: single-read register-cached float4 + FP64 warp/block reduction ----
// Per-thread accumulation stays full-rate FP32 (only <=16 elems/thread -> zero DC-cancellation & zero
// single-element anchor bias), while warp/block merge uses FP64 (5 ops/thread -> 0 overhead) with
// separate smem_sum/smem_var buffers (zero WAR race).
__global__ void adaln_modulate_f32_reg_vec4_kernel(const float* __restrict__ x,
                                                   const float* __restrict__ shift,
                                                   const float* __restrict__ scale,
                                                   float* __restrict__ y,
                                                   uint32_t dim4,
                                                   uint32_t dim,
                                                   float eps) {
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const auto* xr4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * dim);
  const auto* sh4 = reinterpret_cast<const float4*>(shift);
  const auto* sc4 = reinterpret_cast<const float4*>(scale);
  auto* yr4 = reinterpret_cast<float4*>(y + static_cast<size_t>(row) * dim);

  float4 cached[4];
  float local_sum = 0.0f;
  #pragma unroll
  for (uint32_t i = 0; i < 4u; ++i) {
    const uint32_t idx = tid + i * 256u;
    if (idx < dim4) {
      const float4 v = xr4[idx];
      cached[i] = v;
      local_sum += (v.x + v.y) + (v.z + v.w);
    }
  }

  __shared__ double smem_sum[8];
  __shared__ double smem_var[8];
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  double w_sum = warp_reduce_sum_f64(static_cast<double>(local_sum));
  if (lane == 0u) smem_sum[warp] = w_sum;
  __syncthreads();

  if (warp == 0u) {
    double total = (lane < 8u) ? smem_sum[lane] : 0.0;
    total = warp_reduce_sum_f64(total);
    if (lane == 0u) smem_sum[0] = total / static_cast<double>(dim);
  }
  __syncthreads();

  const float mean_f = static_cast<float>(smem_sum[0]);
  float local_sq = 0.0f;
  #pragma unroll
  for (uint32_t i = 0; i < 4u; ++i) {
    const uint32_t idx = tid + i * 256u;
    if (idx < dim4) {
      const float4 v = cached[i];
      const float d0 = v.x - mean_f;
      const float d1 = v.y - mean_f;
      const float d2 = v.z - mean_f;
      const float d3 = v.w - mean_f;
      local_sq = __fmaf_rn(d0, d0, local_sq);
      local_sq = __fmaf_rn(d1, d1, local_sq);
      local_sq = __fmaf_rn(d2, d2, local_sq);
      local_sq = __fmaf_rn(d3, d3, local_sq);
    }
  }

  double w_sq = warp_reduce_sum_f64(static_cast<double>(local_sq));
  if (lane == 0u) smem_var[warp] = w_sq;
  __syncthreads();

  if (warp == 0u) {
    double total = (lane < 8u) ? smem_var[lane] : 0.0;
    total = warp_reduce_sum_f64(total);
    if (lane == 0u) smem_var[0] = total / static_cast<double>(dim);
  }
  __syncthreads();

  const float inv_std = rsqrtf(static_cast<float>(smem_var[0]) + eps);

  #pragma unroll
  for (uint32_t i = 0; i < 4u; ++i) {
    const uint32_t idx = tid + i * 256u;
    if (idx < dim4) {
      const float4 v = cached[i];
      const float4 sc = sc4[idx];
      const float4 sh = sh4[idx];
      float4 out;
      out.x = __fmaf_rn((v.x - mean_f) * inv_std, 1.0f + sc.x, sh.x);
      out.y = __fmaf_rn((v.y - mean_f) * inv_std, 1.0f + sc.y, sh.y);
      out.z = __fmaf_rn((v.z - mean_f) * inv_std, 1.0f + sc.z, sh.z);
      out.w = __fmaf_rn((v.w - mean_f) * inv_std, 1.0f + sc.w, sh.w);
      yr4[idx] = out;
    }
  }
}

__global__ void adaln_modulate_f32_kernel(const float* __restrict__ x,
                                          const float* __restrict__ shift,
                                          const float* __restrict__ scale,
                                          float* __restrict__ y,
                                          uint32_t dim,
                                          float eps) {
  const uint32_t row = blockIdx.x;
  const float* xr = x + static_cast<size_t>(row) * dim;
  float* yr = y + static_cast<size_t>(row) * dim;

  double local_sum = 0.0;
  for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    local_sum += static_cast<double>(xr[c]);
  }

  __shared__ double smem_sum[8];
  __shared__ double smem_var[8];
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  local_sum = warp_reduce_sum_f64(local_sum);
  if (lane == 0u) smem_sum[warp] = local_sum;
  __syncthreads();

  const uint32_t num_warps = (blockDim.x + 31u) >> 5;
  if (warp == 0u) {
    double total_sum = (lane < num_warps) ? smem_sum[lane] : 0.0;
    total_sum = warp_reduce_sum_f64(total_sum);
    if (lane == 0u) smem_sum[0] = total_sum / static_cast<double>(dim);
  }
  __syncthreads();

  const double mean = smem_sum[0];
  double local_sq = 0.0;
  for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    const double diff = static_cast<double>(xr[c]) - mean;
    local_sq += diff * diff;
  }
  local_sq = warp_reduce_sum_f64(local_sq);
  if (lane == 0u) smem_var[warp] = local_sq;
  __syncthreads();

  if (warp == 0u) {
    double total_sq = (lane < num_warps) ? smem_var[lane] : 0.0;
    total_sq = warp_reduce_sum_f64(total_sq);
    if (lane == 0u) smem_var[0] = total_sq / static_cast<double>(dim);
  }
  __syncthreads();

  const float mean_f = static_cast<float>(mean);
  const float inv_std = rsqrtf(static_cast<float>(smem_var[0]) + eps);
  for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
    const float norm = (xr[c] - mean_f) * inv_std;
    yr[c] = __fmaf_rn(norm, 1.0f + scale[c], shift[c]);
  }
}

// ---- QK-RMSNorm with BF16 scale (single-read float4 path for head_dim == 128) ----
__global__ void qk_rmsnorm_bf16scale_d128_vec4_kernel(const float* __restrict__ x,
                                                      const uint16_t* __restrict__ bf16_scale,
                                                      float* __restrict__ y,
                                                      uint32_t heads_total,
                                                      float eps) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t h = blockIdx.x * 8u + warp_in_block;
  if (h >= heads_total) return;

  const auto* xh4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(h) * 128u);
  auto* yh4 = reinterpret_cast<float4*>(y + static_cast<size_t>(h) * 128u);

  const float4 v = xh4[lane];
  float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  ss = warp_reduce_sum(ss);
  const float inv_rms = rsqrtf(__shfl_sync(0xffffffffu, ss, 0) * (1.0f / 128.0f) + eps);

  const uint32_t c = lane * 4u;
  const float s0 = bf16_to_f32(bf16_scale[c]);
  const float s1 = bf16_to_f32(bf16_scale[c + 1u]);
  const float s2 = bf16_to_f32(bf16_scale[c + 2u]);
  const float s3 = bf16_to_f32(bf16_scale[c + 3u]);
  yh4[lane] = make_float4(v.x * inv_rms * s0,
                          v.y * inv_rms * s1,
                          v.z * inv_rms * s2,
                          v.w * inv_rms * s3);
}

__global__ void qk_rmsnorm_bf16scale_f32_kernel(const float* __restrict__ x,
                                                const uint16_t* __restrict__ bf16_scale,
                                                float* __restrict__ y,
                                                uint32_t heads_total,
                                                uint32_t head_dim,
                                                float eps) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t h = blockIdx.x * 8u + warp_in_block;
  if (h >= heads_total) return;

  const float* xh = x + static_cast<size_t>(h) * head_dim;
  float* yh = y + static_cast<size_t>(h) * head_dim;

  float ss = 0.0f;
  for (uint32_t c = lane; c < head_dim; c += 32u) {
    const float v = xh[c];
    ss += v * v;
  }
  ss = warp_reduce_sum(ss);
  const float inv_rms = rsqrtf(__shfl_sync(0xffffffffu, ss, 0) / static_cast<float>(head_dim) + eps);

  for (uint32_t c = lane; c < head_dim; c += 32u) {
    yh[c] = xh[c] * inv_rms * bf16_to_f32(bf16_scale[c]);
  }
}

// ---- RoPE Apply (interleaved pairs [2i, 2i+1], float2 vectorized when aligned) ----
template <bool ALIGNED8>
__global__ void rope_apply_f32_kernel(const float* __restrict__ x,
                                      const float* __restrict__ cos_tab,
                                      const float* __restrict__ sin_tab,
                                      float* __restrict__ y,
                                      uint32_t heads,
                                      uint32_t half_dim,
                                      uint32_t head_dim) {
  const uint32_t tok = blockIdx.y;
  const uint32_t hp = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total_hp = heads * half_dim;
  if (hp >= total_hp) return;

  const uint32_t head = hp / half_dim;
  const uint32_t pair = hp - head * half_dim;

  const float c = cos_tab[static_cast<size_t>(tok) * half_dim + pair];
  const float s = sin_tab[static_cast<size_t>(tok) * half_dim + pair];

  const size_t base = (static_cast<size_t>(tok) * heads + head) * head_dim + static_cast<size_t>(pair) * 2u;
  if constexpr (ALIGNED8) {
    const float2 xv = *reinterpret_cast<const float2*>(x + base);
    *reinterpret_cast<float2*>(y + base) = make_float2(xv.x * c - xv.y * s, xv.x * s + xv.y * c);
  } else {
    const float x0 = x[base];
    const float x1 = x[base + 1];
    y[base] = x0 * c - x1 * s;
    y[base + 1] = x0 * s + x1 * c;
  }
}

// ---- Fused SwiGLU (silu(gate) * up), float4 vectorized when aligned ----
__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

__global__ void swiglu_fused_f32_vec4_kernel(const float4* __restrict__ gate,
                                             const float4* __restrict__ up,
                                             float4* __restrict__ y,
                                             uint64_t count4) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count4) return;
  const float4 g = gate[idx];
  const float4 u = up[idx];
  y[idx] = make_float4(silu_f32(g.x) * u.x,
                       silu_f32(g.y) * u.y,
                       silu_f32(g.z) * u.z,
                       silu_f32(g.w) * u.w);
}

__global__ void swiglu_fused_f32_scalar_kernel(const float* __restrict__ gate,
                                               const float* __restrict__ up,
                                               float* __restrict__ y,
                                               uint64_t count) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  y[idx] = silu_f32(gate[idx]) * up[idx];
}

// ---- Non-causal online-softmax SDPA (Ampere+ 3-term TF32 Tensor Core FlashAttention-2) ----
// FP32-accurate (~1e-6 max_abs) via 2-slice TF32 splitting (hi*hi + hi*lo + lo*hi).
// Br = 64 (4 warps x 16 rows), Bc = 32, HD in {64, 128}. Zero bank conflicts via XOR swizzling.
// Static SMEM: HD=128 -> 32KB (s_Q) + 16KB (s_KV reused K->V) = 48 KiB exact (2 CTAs/SM on sm_86).
// Br=64 (4 warps = 128 threads, __launch_bounds__(128, 2) -> 2 CTAs/SM = 8 warps/SM)
// with cp.async.cg K/V overlap when ALIGNED16.
template <uint32_t HD, uint32_t kBr, bool ALIGNED16>
__global__ __launch_bounds__((kBr / 16u) * 32u, 2) void sdpa_noncausal_tf32_fa2_kernel(const float* __restrict__ q,
                                               const float* __restrict__ k,
                                               const float* __restrict__ v,
                                               float* __restrict__ out,
                                               uint32_t seq_len,
                                               uint32_t heads,
                                               float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr uint32_t kBc = 32u;
  constexpr uint32_t kThreads = (kBr / 16u) * 32u;
  constexpr uint32_t kD8 = HD / 8u;

  __shared__ alignas(16) float s_q[kBr][HD];
  __shared__ alignas(16) float s_kv[kBc][HD];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t group = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t head = blockIdx.y;
  const uint32_t q_base_tok = blockIdx.x * kBr;

  constexpr uint32_t kChunksQ = (kBr * HD) / 4u;
  for (uint32_t idx = tid; idx < kChunksQ; idx += kThreads) {
    const uint32_t r = idx / (HD / 4u);
    const uint32_t c4 = idx - r * (HD / 4u);
    const uint32_t c = c4 * 4u;
    const uint32_t tok = q_base_tok + r;
    float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tok < seq_len) {
      const float* qp = q + (static_cast<size_t>(tok) * heads + head) * HD + c;
      if constexpr (ALIGNED16) {
        qv = __ldg(reinterpret_cast<const float4*>(qp));
      } else {
        qv = make_float4(qp[0], qp[1], qp[2], qp[3]);
      }
      qv.x *= scale;
      qv.y *= scale;
      qv.z *= scale;
      qv.w *= scale;
    }
    const uint32_t c_swz = c ^ ((r & 7u) << 2);
    *reinterpret_cast<float4*>(&s_q[r][c_swz]) = qv;
  }
  __syncthreads();

  const uint32_t qr0 = warp_id * 16u + group;
  const uint32_t qr1 = qr0 + 8u;
  const uint32_t q_swz0 = (qr0 & 7u) << 2;
  const uint32_t q_swz1 = (qr1 & 7u) << 2;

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

  constexpr uint32_t kChunksKV = (kBc * HD) / 4u;
  const uint32_t base_lane = lane & ~3u;
  const uint32_t src_lo = base_lane + (tid4 >> 1);
  const uint32_t src_hi = base_lane + 2u + (tid4 >> 1);
  const bool is_odd_t = (tid4 & 1u) != 0u;

  for (uint32_t kv_start = 0; kv_start < seq_len; kv_start += kBc) {
    // 1. Load K tile into s_kv with swizzle (col ^ ((row & 7) << 2)) via cp.async.cg when aligned.
    for (uint32_t idx = tid; idx < kChunksKV; idx += kThreads) {
      const uint32_t r = idx / (HD / 4u);
      const uint32_t c = (idx - r * (HD / 4u)) * 4u;
      const uint32_t tok = kv_start + r;
      const uint32_t c_swz = c ^ ((r & 7u) << 2);
      if constexpr (ALIGNED16) {
        const bool valid = tok < seq_len;
        const float* kp = valid ? (k + (static_cast<size_t>(tok) * heads + head) * HD + c) : k;
        cp_async_cg_16_z(&s_kv[r][c_swz], kp, valid ? 16 : 0);
      } else {
        float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tok < seq_len) {
          const float* kp = k + (static_cast<size_t>(tok) * heads + head) * HD + c;
          kv = make_float4(kp[0], kp[1], kp[2], kp[3]);
        }
        *reinterpret_cast<float4*>(&s_kv[r][c_swz]) = kv;
      }
    }
    if constexpr (ALIGNED16) {
      cp_async_commit();
      cp_async_wait<0>();
    }
    __syncthreads();

    // 2. Compute S[16 x 32] = Q * K^T via 3-term TF32 MMA (FP32-exact).
    float s_acc[4][4] = {};
    for (uint32_t kd = 0; kd < HD; kd += 8u) {
      uint32_t qa_h0, qa_l0, qa_h1, qa_l1, qa_h2, qa_l2, qa_h3, qa_l3;
      split_f32_to_tf32_2(s_q[qr0][(kd + tid4) ^ q_swz0], qa_h0, qa_l0);
      split_f32_to_tf32_2(s_q[qr1][(kd + tid4) ^ q_swz1], qa_h1, qa_l1);
      split_f32_to_tf32_2(s_q[qr0][(kd + tid4 + 4u) ^ q_swz0], qa_h2, qa_l2);
      split_f32_to_tf32_2(s_q[qr1][(kd + tid4 + 4u) ^ q_swz1], qa_h3, qa_l3);

      #pragma unroll
      for (uint32_t nb = 0; nb < 4u; ++nb) {
        const uint32_t kr = nb * 8u + group;
        const uint32_t k_swz = (kr & 7u) << 2;
        uint32_t kb_h0, kb_l0, kb_h1, kb_l1;
        split_f32_to_tf32_2(s_kv[kr][(kd + tid4) ^ k_swz], kb_h0, kb_l0);
        split_f32_to_tf32_2(s_kv[kr][(kd + tid4 + 4u) ^ k_swz], kb_h1, kb_l1);

        mma_m16n8k8_tf32(s_acc[nb][0], s_acc[nb][1], s_acc[nb][2], s_acc[nb][3],
                         qa_h0, qa_h1, qa_h2, qa_h3, kb_h0, kb_h1);
        mma_m16n8k8_tf32(s_acc[nb][0], s_acc[nb][1], s_acc[nb][2], s_acc[nb][3],
                         qa_h0, qa_h1, qa_h2, qa_h3, kb_l0, kb_l1);
        mma_m16n8k8_tf32(s_acc[nb][0], s_acc[nb][1], s_acc[nb][2], s_acc[nb][3],
                         qa_l0, qa_l1, qa_l2, qa_l3, kb_h0, kb_h1);
      }
    }
    __syncthreads();

    // 3. Issue async V tile DMA into s_kv with swizzle (col ^ ((row & 3) << 3)) overlapped with softmax!
    for (uint32_t idx = tid; idx < kChunksKV; idx += kThreads) {
      const uint32_t r = idx / (HD / 4u);
      const uint32_t c = (idx - r * (HD / 4u)) * 4u;
      const uint32_t tok = kv_start + r;
      const uint32_t c_swz = c ^ ((r & 3u) << 3);
      if constexpr (ALIGNED16) {
        const bool valid = tok < seq_len;
        const float* vp = valid ? (v + (static_cast<size_t>(tok) * heads + head) * HD + c) : v;
        cp_async_cg_16_z(&s_kv[r][c_swz], vp, valid ? 16 : 0);
      } else {
        float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tok < seq_len) {
          const float* vp = v + (static_cast<size_t>(tok) * heads + head) * HD + c;
          vv = make_float4(vp[0], vp[1], vp[2], vp[3]);
        }
        *reinterpret_cast<float4*>(&s_kv[r][c_swz]) = vv;
      }
    }
    if constexpr (ALIGNED16) {
      cp_async_commit();
    }

    // 4. Online softmax over Bc=32 columns (overlapped with V cp.async DMA!).
    float row_max0 = -FLT_MAX;
    float row_max1 = -FLT_MAX;
    #pragma unroll
    for (uint32_t nb = 0; nb < 4u; ++nb) {
      const uint32_t kc0 = kv_start + nb * 8u + tid4 * 2u;
      const uint32_t kc1 = kc0 + 1u;
      if (kc0 >= seq_len) {
        s_acc[nb][0] = -INFINITY;
        s_acc[nb][2] = -INFINITY;
      }
      if (kc1 >= seq_len) {
        s_acc[nb][1] = -INFINITY;
        s_acc[nb][3] = -INFINITY;
      }
      row_max0 = fmaxf(row_max0, fmaxf(s_acc[nb][0], s_acc[nb][1]));
      row_max1 = fmaxf(row_max1, fmaxf(s_acc[nb][2], s_acc[nb][3]));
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
      s_acc[nb][0] = __expf(s_acc[nb][0] - m0_new);
      s_acc[nb][1] = __expf(s_acc[nb][1] - m0_new);
      s_acc[nb][2] = __expf(s_acc[nb][2] - m1_new);
      s_acc[nb][3] = __expf(s_acc[nb][3] - m1_new);
      row_sum0 += s_acc[nb][0] + s_acc[nb][1];
      row_sum1 += s_acc[nb][2] + s_acc[nb][3];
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

    if constexpr (ALIGNED16) {
      cp_async_wait<0>();
    }
    __syncthreads();

    // 5. Accumulate O[16 x HD] += P[16 x 32] * V[32 x HD] via 3-term TF32 MMA.
    #pragma unroll
    for (uint32_t nb = 0; nb < 4u; ++nb) {
      const float p0e = __shfl_sync(0xffffffffu, s_acc[nb][0], src_lo);
      const float p0o = __shfl_sync(0xffffffffu, s_acc[nb][1], src_lo);
      const float p2e = __shfl_sync(0xffffffffu, s_acc[nb][0], src_hi);
      const float p2o = __shfl_sync(0xffffffffu, s_acc[nb][1], src_hi);
      const float p1e = __shfl_sync(0xffffffffu, s_acc[nb][2], src_lo);
      const float p1o = __shfl_sync(0xffffffffu, s_acc[nb][3], src_lo);
      const float p3e = __shfl_sync(0xffffffffu, s_acc[nb][2], src_hi);
      const float p3o = __shfl_sync(0xffffffffu, s_acc[nb][3], src_hi);

      uint32_t pa_h0, pa_l0, pa_h1, pa_l1, pa_h2, pa_l2, pa_h3, pa_l3;
      split_f32_to_tf32_2(is_odd_t ? p0o : p0e, pa_h0, pa_l0);
      split_f32_to_tf32_2(is_odd_t ? p1o : p1e, pa_h1, pa_l1);
      split_f32_to_tf32_2(is_odd_t ? p2o : p2e, pa_h2, pa_l2);
      split_f32_to_tf32_2(is_odd_t ? p3o : p3e, pa_h3, pa_l3);

      const uint32_t vr0 = nb * 8u + tid4;
      const uint32_t vr1 = vr0 + 4u;
      const uint32_t v_swz = tid4 << 3;

      #pragma unroll
      for (uint32_t nd = 0; nd < kD8; ++nd) {
        const uint32_t dc = (nd * 8u + group) ^ v_swz;
        uint32_t vb_h0, vb_l0, vb_h1, vb_l1;
        split_f32_to_tf32_2(s_kv[vr0][dc], vb_h0, vb_l0);
        split_f32_to_tf32_2(s_kv[vr1][dc], vb_h1, vb_l1);

        mma_m16n8k8_tf32(o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3],
                         pa_h0, pa_h1, pa_h2, pa_h3, vb_h0, vb_h1);
        mma_m16n8k8_tf32(o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3],
                         pa_h0, pa_h1, pa_h2, pa_h3, vb_l0, vb_l1);
        mma_m16n8k8_tf32(o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3],
                         pa_l0, pa_l1, pa_l2, pa_l3, vb_h0, vb_h1);
      }
    }
    __syncthreads();
  }

  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const uint32_t gt0 = q_base_tok + qr0;
  const uint32_t gt1 = q_base_tok + qr1;

  if (gt0 < seq_len) {
    float* op0 = out + (static_cast<size_t>(gt0) * heads + head) * HD;
    #pragma unroll
    for (uint32_t nd = 0; nd < kD8; ++nd) {
      const uint32_t d0 = nd * 8u + tid4 * 2u;
      if constexpr (ALIGNED16) {
        *reinterpret_cast<float2*>(op0 + d0) = make_float2(o_acc[nd][0] * inv_l0, o_acc[nd][1] * inv_l0);
      } else {
        op0[d0] = o_acc[nd][0] * inv_l0;
        op0[d0 + 1u] = o_acc[nd][1] * inv_l0;
      }
    }
  }
  if (gt1 < seq_len) {
    float* op1 = out + (static_cast<size_t>(gt1) * heads + head) * HD;
    #pragma unroll
    for (uint32_t nd = 0; nd < kD8; ++nd) {
      const uint32_t d0 = nd * 8u + tid4 * 2u;
      if constexpr (ALIGNED16) {
        *reinterpret_cast<float2*>(op1 + d0) = make_float2(o_acc[nd][2] * inv_l1, o_acc[nd][3] * inv_l1);
      } else {
        op1[d0] = o_acc[nd][2] * inv_l1;
        op1[d0 + 1u] = o_acc[nd][3] * inv_l1;
      }
    }
  }
#else
  __trap();
#endif
}

// ---- Non-causal online-softmax SDPA (general scalar fallback for any head_dim <= 128) ----
__global__ void sdpa_noncausal_f32_kernel(const float* __restrict__ q,
                                          const float* __restrict__ k,
                                          const float* __restrict__ v,
                                          float* __restrict__ out,
                                          uint32_t seq_len,
                                          uint32_t heads,
                                          uint32_t head_dim,
                                          float scale) {
  constexpr uint32_t kWarps = 4u;
  constexpr uint32_t kTile = 16u;
  __shared__ float s_k[kTile][128];
  __shared__ float s_v[kTile][128];

  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t head = blockIdx.y;
  const uint32_t q_tok = blockIdx.x * kWarps + warp_in_block;
  const bool valid_q = (q_tok < seq_len);
  const size_t q_base = (static_cast<size_t>(q_tok) * heads + head) * head_dim;

  float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (valid_q) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t d = lane + static_cast<uint32_t>(i) * 32u;
      if (d < head_dim) q_reg[i] = q[q_base + d] * scale;
    }
  }

  float m_i = -FLT_MAX;
  float l_i = 0.0f;

  for (uint32_t tile_start = 0; tile_start < seq_len; tile_start += kTile) {
    const uint32_t tile_len = min(kTile, seq_len - tile_start);
    for (uint32_t idx = threadIdx.x; idx < tile_len * 128u; idx += blockDim.x) {
      const uint32_t kt_local = idx >> 7;
      const uint32_t d = idx & 127u;
      if (d < head_dim) {
        const size_t kv_base = (static_cast<size_t>(tile_start + kt_local) * heads + head) * head_dim;
        s_k[kt_local][d] = k[kv_base + d];
        s_v[kt_local][d] = v[kv_base + d];
      }
    }
    __syncthreads();

    if (valid_q) {
      for (uint32_t kt_local = 0; kt_local < tile_len; ++kt_local) {
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t d = lane + static_cast<uint32_t>(i) * 32u;
          if (d < head_dim) dot += q_reg[i] * s_k[kt_local][d];
        }
        dot = warp_reduce_sum(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0);

        const float m_new = fmaxf(m_i, dot);
        const float alpha = __expf(m_i - m_new);
        const float beta = __expf(dot - m_new);
        l_i = l_i * alpha + beta;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t d = lane + static_cast<uint32_t>(i) * 32u;
          if (d < head_dim) {
            o_reg[i] = o_reg[i] * alpha + beta * s_v[kt_local][d];
          }
        }
        m_i = m_new;
      }
    }
    __syncthreads();
  }

  if (valid_q) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t d = lane + static_cast<uint32_t>(i) * 32u;
      if (d < head_dim) {
        out[q_base + d] = o_reg[i] * inv_l;
      }
    }
  }
}

// ---- Q4_0 BF16 Ampere Tensor Core GEMM (BM=64, BN=64, BK=64, 2-stage, 32 KiB SMEM + optional Split-K) ----
// 4 threads/weight-row read 2 contiguous BlockQ4_0 (36B/row, 2x better L2 coalescing),
// 8 warps (2x4) -> each warp owns 32x16 = 2x2 m16n8k16 (only 16 acc regs -> 3 CTAs/SM!).
template <bool W_A2, bool X_A16, bool UseSplitK = false>
__global__ void q4_0_gemm_mma_bf16_kernel(const BlockQ4_0* __restrict__ w,
                                          const float* __restrict__ x,
                                          float* __restrict__ y,
                                          uint32_t m_tokens,
                                          uint32_t n_rows,
                                          uint32_t k_cols,
                                          uint32_t blocks_per_row) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr uint32_t kBM = 64u;
  constexpr uint32_t kBN = 64u;
  constexpr uint32_t kBK = 64u;
  constexpr uint32_t kGroupM = 8u;

  // 64 BF16 = 32 uint32_t = 8 chunks of 8 BF16 (128B/row -> XOR swizzle c8 ^ (r & 7) = 0 bank conflicts).
  __shared__ alignas(16) uint32_t s_x[2][kBM][32];
  __shared__ alignas(16) uint32_t s_w[2][kBN][32];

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

  const uint32_t total_pairs = (blocks_per_row + 1u) >> 1;
  uint32_t bp_start = 0u;
  uint32_t bp_end = total_pairs;
  if constexpr (UseSplitK) {
    const uint32_t bp_per = (total_pairs + gridDim.z - 1u) / gridDim.z;
    bp_start = blockIdx.z * bp_per;
    bp_end = (bp_start + bp_per < total_pairs) ? (bp_start + bp_per) : total_pairs;
    if (bp_start >= bp_end) return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp_id >> 2;  // 0..1 (32 rows)
  const uint32_t wn = warp_id & 3u;  // 0..3 (16 cols each)

  // X mapping: 256 threads -> 64 rows x 4 threads/row (each loads 2 chunks of 8 floats: c8_a and c8_a+4).
  const uint32_t xr = tid >> 2;
  const uint32_t xc_a = tid & 3u;
  const uint32_t xc_b = xc_a + 4u;
  const uint32_t x_mg = m_base + xr;
  const float* x_row_ptr = (x_mg < m_tokens) ? (x + static_cast<size_t>(x_mg) * k_cols) : nullptr;
  const uint32_t x_phys_a = (xc_a ^ (xr & 7u)) * 4u;
  const uint32_t x_phys_b = (xc_b ^ (xr & 7u)) * 4u;

  // W mapping: 256 threads -> 64 rows x 4 threads/row (2 contiguous BlockQ4_0 per row, 2 threads per block).
  const uint32_t wr = tid >> 2;
  const uint32_t wsub = tid & 3u;
  const uint32_t w_blk_off = wsub >> 1;  // 0..1
  const uint32_t wh = wsub & 1u;         // 0..1 (half of BlockQ4_0)
  const uint32_t w_ng = n_base + wr;
  const BlockQ4_0* w_row_ptr = (w_ng < n_rows) ? (w + static_cast<size_t>(w_ng) * blocks_per_row) : nullptr;
  const uint32_t w_swz_lo = ((w_blk_off * 4u + wh) ^ (wr & 7u)) * 4u;
  const uint32_t w_swz_hi = ((w_blk_off * 4u + wh + 2u) ^ (wr & 7u)) * 4u;

  auto load_tile_reg = [&](uint32_t b_pair, float4& xa0, float4& xa1, float4& xb0, float4& xb1,
                           uint16_t& d_bits, uint32_t& q0, uint32_t& q1, bool& w_valid) {
    const uint32_t k_base = b_pair * kBK;
    const uint32_t ka = k_base + xc_a * 8u;
    const uint32_t kb = k_base + xc_b * 8u;
    if (x_row_ptr) {
      if constexpr (X_A16) {
        xa0 = *reinterpret_cast<const float4*>(x_row_ptr + ka);
        xa1 = *reinterpret_cast<const float4*>(x_row_ptr + ka + 4u);
        if (kb < k_cols) {
          xb0 = *reinterpret_cast<const float4*>(x_row_ptr + kb);
          xb1 = *reinterpret_cast<const float4*>(x_row_ptr + kb + 4u);
        } else {
          xb0 = make_float4(0.f, 0.f, 0.f, 0.f);
          xb1 = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      } else {
        xa0 = make_float4(x_row_ptr[ka], x_row_ptr[ka + 1u], x_row_ptr[ka + 2u], x_row_ptr[ka + 3u]);
        xa1 = make_float4(x_row_ptr[ka + 4u], x_row_ptr[ka + 5u], x_row_ptr[ka + 6u], x_row_ptr[ka + 7u]);
        if (kb < k_cols) {
          xb0 = make_float4(x_row_ptr[kb], x_row_ptr[kb + 1u], x_row_ptr[kb + 2u], x_row_ptr[kb + 3u]);
          xb1 = make_float4(x_row_ptr[kb + 4u], x_row_ptr[kb + 5u], x_row_ptr[kb + 6u], x_row_ptr[kb + 7u]);
        } else {
          xb0 = make_float4(0.f, 0.f, 0.f, 0.f);
          xb1 = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
    } else {
      xa0 = make_float4(0.f, 0.f, 0.f, 0.f);
      xa1 = make_float4(0.f, 0.f, 0.f, 0.f);
      xb0 = make_float4(0.f, 0.f, 0.f, 0.f);
      xb1 = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    const uint32_t b = b_pair * 2u + w_blk_off;
    w_valid = (w_row_ptr != nullptr) && (b < blocks_per_row);
    if (w_valid) {
      const auto* blk_bytes = reinterpret_cast<const uint8_t*>(w_row_ptr + b);
      d_bits = W_A2 ? *reinterpret_cast<const uint16_t*>(blk_bytes) : load_u16_bytes(blk_bytes);
      const uint8_t* qp = blk_bytes + 2u + wh * 8u;
      q0 = W_A2 ? load_u32_a2(qp) : load_u32_bytes(qp);
      q1 = W_A2 ? load_u32_a2(qp + 4u) : load_u32_bytes(qp + 4u);
    } else {
      d_bits = 0u;
      q0 = 0u;
      q1 = 0u;
    }
  };

  auto store_stage = [&](uint32_t st, const float4& xa0, const float4& xa1,
                         const float4& xb0, const float4& xb1,
                         uint16_t d_bits, uint32_t q0, uint32_t q1, bool w_valid) {
    uint4 xpa, xpb;
    xpa.x = pack_bf16x2_bits(xa0.x, xa0.y);
    xpa.y = pack_bf16x2_bits(xa0.z, xa0.w);
    xpa.z = pack_bf16x2_bits(xa1.x, xa1.y);
    xpa.w = pack_bf16x2_bits(xa1.z, xa1.w);
    xpb.x = pack_bf16x2_bits(xb0.x, xb0.y);
    xpb.y = pack_bf16x2_bits(xb0.z, xb0.w);
    xpb.z = pack_bf16x2_bits(xb1.x, xb1.y);
    xpb.w = pack_bf16x2_bits(xb1.z, xb1.w);
    *reinterpret_cast<uint4*>(&s_x[st][xr][x_phys_a]) = xpa;
    *reinterpret_cast<uint4*>(&s_x[st][xr][x_phys_b]) = xpb;

    uint4 wlo, whi;
    if (w_valid) {
      const float d = fp16_to_f32_dev(d_bits);
      wlo.x = pack_bf16x2_bits(q4_nib_to_f32(q0 & 0x0Fu) * d, q4_nib_to_f32((q0 >> 8) & 0x0Fu) * d);
      wlo.y = pack_bf16x2_bits(q4_nib_to_f32((q0 >> 16) & 0x0Fu) * d, q4_nib_to_f32((q0 >> 24) & 0x0Fu) * d);
      wlo.z = pack_bf16x2_bits(q4_nib_to_f32(q1 & 0x0Fu) * d, q4_nib_to_f32((q1 >> 8) & 0x0Fu) * d);
      wlo.w = pack_bf16x2_bits(q4_nib_to_f32((q1 >> 16) & 0x0Fu) * d, q4_nib_to_f32((q1 >> 24) & 0x0Fu) * d);

      whi.x = pack_bf16x2_bits(q4_nib_to_f32((q0 >> 4) & 0x0Fu) * d, q4_nib_to_f32((q0 >> 12) & 0x0Fu) * d);
      whi.y = pack_bf16x2_bits(q4_nib_to_f32((q0 >> 20) & 0x0Fu) * d, q4_nib_to_f32(q0 >> 28) * d);
      whi.z = pack_bf16x2_bits(q4_nib_to_f32((q1 >> 4) & 0x0Fu) * d, q4_nib_to_f32((q1 >> 12) & 0x0Fu) * d);
      whi.w = pack_bf16x2_bits(q4_nib_to_f32((q1 >> 20) & 0x0Fu) * d, q4_nib_to_f32(q1 >> 28) * d);
    } else {
      wlo = make_uint4(0u, 0u, 0u, 0u);
      whi = make_uint4(0u, 0u, 0u, 0u);
    }
    *reinterpret_cast<uint4*>(&s_w[st][wr][w_swz_lo]) = wlo;
    *reinterpret_cast<uint4*>(&s_w[st][wr][w_swz_hi]) = whi;
  };

  float c[2][2][4] = {};

  float4 xa0, xa1, xb0, xb1;
  uint16_t wd = 0u;
  uint32_t wq0 = 0u, wq1 = 0u;
  bool wv = false;
  load_tile_reg(bp_start, xa0, xa1, xb0, xb1, wd, wq0, wq1, wv);
  store_stage(0u, xa0, xa1, xb0, xb1, wd, wq0, wq1, wv);
  __syncthreads();

  uint32_t stage = 0u;
  for (uint32_t bp = bp_start; bp < bp_end; ++bp) {
    const bool has_next = (bp + 1u < bp_end);
    if (has_next) {
      load_tile_reg(bp + 1u, xa0, xa1, xb0, xb1, wd, wq0, wq1, wv);
    }

    // 4 K-steps of 16 across BK=64.
    #pragma unroll
    for (uint32_t ks = 0; ks < 4u; ++ks) {
      uint32_t a[2][4];
      #pragma unroll
      for (uint32_t mi = 0; mi < 2u; ++mi) {
        const uint32_t r = wm * 32u + mi * 16u + (lane & 15u);
        const uint32_t c8 = (ks * 2u + (lane >> 4)) ^ (r & 7u);
        ldmatrix_x4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], &s_x[stage][r][c8 * 4u]);
      }

      uint32_t b0, b1, b2, b3;
      const uint32_t br = wn * 16u + ((lane >> 4) << 3) + (lane & 7u);
      const uint32_t bc8 = (ks * 2u + ((lane >> 3) & 1u)) ^ (br & 7u);
      ldmatrix_x4(b0, b1, b2, b3, &s_w[stage][br][bc8 * 4u]);

      #pragma unroll
      for (uint32_t mi = 0; mi < 2u; ++mi) {
        mma_m16n8k16_bf16(c[mi][0][0], c[mi][0][1], c[mi][0][2], c[mi][0][3],
                          a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
        mma_m16n8k16_bf16(c[mi][1][0], c[mi][1][1], c[mi][1][2], c[mi][1][3],
                          a[mi][0], a[mi][1], a[mi][2], a[mi][3], b2, b3);
      }
    }

    if (has_next) {
      store_stage(stage ^ 1u, xa0, xa1, xb0, xb1, wd, wq0, wq1, wv);
      __syncthreads();
      stage ^= 1u;
    }
  }

  const uint32_t group = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  #pragma unroll
  for (uint32_t mi = 0; mi < 2u; ++mi) {
    const uint32_t gm0 = m_base + wm * 32u + mi * 16u + group;
    const uint32_t gm1 = gm0 + 8u;
    #pragma unroll
    for (uint32_t ni = 0; ni < 2u; ++ni) {
      const uint32_t gn0 = n_base + wn * 16u + ni * 8u + tid4 * 2u;
      if (gm0 < m_tokens) {
        float* yp = y + static_cast<size_t>(gm0) * n_rows + gn0;
        if constexpr (UseSplitK) {
          if (gn0 < n_rows) atomicAdd(yp, c[mi][ni][0]);
          if (gn0 + 1u < n_rows) atomicAdd(yp + 1u, c[mi][ni][1]);
        } else if (gn0 + 1u < n_rows) {
          if ((reinterpret_cast<uintptr_t>(yp) & 7u) == 0u) {
            *reinterpret_cast<float2*>(yp) = make_float2(c[mi][ni][0], c[mi][ni][1]);
          } else {
            yp[0] = c[mi][ni][0];
            yp[1] = c[mi][ni][1];
          }
        } else if (gn0 < n_rows) {
          yp[0] = c[mi][ni][0];
        }
      }
      if (gm1 < m_tokens) {
        float* yp = y + static_cast<size_t>(gm1) * n_rows + gn0;
        if constexpr (UseSplitK) {
          if (gn0 < n_rows) atomicAdd(yp, c[mi][ni][2]);
          if (gn0 + 1u < n_rows) atomicAdd(yp + 1u, c[mi][ni][3]);
        } else if (gn0 + 1u < n_rows) {
          if ((reinterpret_cast<uintptr_t>(yp) & 7u) == 0u) {
            *reinterpret_cast<float2*>(yp) = make_float2(c[mi][ni][2], c[mi][ni][3]);
          } else {
            yp[0] = c[mi][ni][2];
            yp[1] = c[mi][ni][3];
          }
        } else if (gn0 < n_rows) {
          yp[0] = c[mi][ni][2];
        }
      }
    }
  }
#else
  __trap();
#endif
}

// ---- BF16 Weight Linear (M < 16 fallback + 2-stage cp.async Ampere TC GEMM + optional Split-K) ----
__global__ void bf16_gemm_scalar_f32_kernel(const uint16_t* __restrict__ w_bf16,
                                            const float* __restrict__ x,
                                            float* __restrict__ y,
                                            uint32_t m_tokens,
                                            uint32_t n_rows,
                                            uint32_t k_cols) {
  const uint32_t warp_in_block = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + warp_in_block;
  const uint32_t tok = blockIdx.y;
  if (row >= n_rows || tok >= m_tokens) return;

  const uint16_t* w_row = w_bf16 + static_cast<size_t>(row) * k_cols;
  const float* x_row = x + static_cast<size_t>(tok) * k_cols;
  float acc = 0.0f;
  const bool vec_ok = ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u);
  uint32_t k = lane * 8u;
  if (vec_ok) {
    for (; k + 8u <= k_cols; k += 256u) {
      const uint4 w8 = *reinterpret_cast<const uint4*>(w_row + k);
      const float4 x0 = *reinterpret_cast<const float4*>(x_row + k);
      const float4 x1 = *reinterpret_cast<const float4*>(x_row + k + 4u);
      const float2 f0 = bf16x2_u32_to_f2(w8.x);
      const float2 f1 = bf16x2_u32_to_f2(w8.y);
      const float2 f2 = bf16x2_u32_to_f2(w8.z);
      const float2 f3 = bf16x2_u32_to_f2(w8.w);
      acc = __fmaf_rn(f0.x, x0.x, acc);
      acc = __fmaf_rn(f0.y, x0.y, acc);
      acc = __fmaf_rn(f1.x, x0.z, acc);
      acc = __fmaf_rn(f1.y, x0.w, acc);
      acc = __fmaf_rn(f2.x, x1.x, acc);
      acc = __fmaf_rn(f2.y, x1.y, acc);
      acc = __fmaf_rn(f3.x, x1.z, acc);
      acc = __fmaf_rn(f3.y, x1.w, acc);
    }
    for (uint32_t kt = (k_cols & ~7u) + lane; kt < k_cols; kt += 32u) {
      acc = __fmaf_rn(bf16_to_f32(w_row[kt]), x_row[kt], acc);
    }
  } else {
    for (uint32_t kt = lane; kt < k_cols; kt += 32u) {
      acc = __fmaf_rn(bf16_to_f32(w_row[kt]), x_row[kt], acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) {
    y[static_cast<size_t>(tok) * n_rows + row] = acc;
  }
}

// BM=64, BN=64, BK=64 (128B/row = 1 exact cache line!), 2-stage cp.async.cg (32 KiB SMEM -> 3 CTAs/SM = 246 CTAs/wave on 82-SM RTX 3090!) + optional Split-K.
template <bool VEC16, bool UseSplitK = false>
__global__ void bf16_gemm_mma_f32_kernel(const uint16_t* __restrict__ w_bf16,
                                         const float* __restrict__ x,
                                         float* __restrict__ y,
                                         uint32_t m_tokens,
                                         uint32_t n_rows,
                                         uint32_t k_cols) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr uint32_t kBM = 64u;
  constexpr uint32_t kBN = 64u;
  constexpr uint32_t kBK = 64u;
  constexpr uint32_t kStages = 2u;
  constexpr uint32_t kGroupM = 8u;

  __shared__ alignas(16) uint32_t s_x[kStages][kBM][32];
  __shared__ alignas(16) uint32_t s_w[kStages][kBN][32];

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

  const uint32_t total_k_tiles = 1u + (k_cols - 1u) / kBK;
  uint32_t kt_start = 0u;
  uint32_t kt_end = total_k_tiles;
  if constexpr (UseSplitK) {
    const uint32_t kt_per = (total_k_tiles + gridDim.z - 1u) / gridDim.z;
    kt_start = blockIdx.z * kt_per;
    kt_end = (kt_start + kt_per < total_k_tiles) ? (kt_start + kt_per) : total_k_tiles;
    if (kt_start >= kt_end) return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t wm = warp_id >> 2;
  const uint32_t wn = warp_id & 3u;

  const uint32_t r = tid >> 2;      // 0..63
  const uint32_t ca = tid & 3u;     // 0..3
  const uint32_t cb = ca + 4u;      // 4..7
  const uint32_t phys_a = (ca ^ (r & 7u)) * 4u;
  const uint32_t phys_b = (cb ^ (r & 7u)) * 4u;

  const uint32_t x_mg = m_base + r;
  const float* x_row_ptr = (x_mg < m_tokens) ? (x + static_cast<size_t>(x_mg) * k_cols) : nullptr;
  const uint32_t w_ng = n_base + r;
  const uint16_t* w_row_ptr = (w_ng < n_rows) ? (w_bf16 + static_cast<size_t>(w_ng) * k_cols) : nullptr;

  auto issue_stage = [&](uint32_t st, uint32_t k_base) {
    const uint32_t ka = k_base + ca * 8u;
    const uint32_t kb = k_base + cb * 8u;
    if constexpr (VEC16) {
      // Async W load directly gmem -> smem (128B/row coalesced!).
      const int w_sz = w_row_ptr ? 16 : 0;
      const uint16_t* wp_safe = w_row_ptr ? w_row_ptr : w_bf16;
      cp_async_cg_16_z(&s_w[st][r][phys_a], wp_safe + ka, w_sz);
      cp_async_cg_16_z(&s_w[st][r][phys_b], wp_safe + kb, w_sz);
      cp_async_commit();

      uint4 xpa = make_uint4(0u, 0u, 0u, 0u);
      uint4 xpb = make_uint4(0u, 0u, 0u, 0u);
      if (x_row_ptr) {
        const float4 a0 = *reinterpret_cast<const float4*>(x_row_ptr + ka);
        const float4 a1 = *reinterpret_cast<const float4*>(x_row_ptr + ka + 4u);
        const float4 b0 = *reinterpret_cast<const float4*>(x_row_ptr + kb);
        const float4 b1 = *reinterpret_cast<const float4*>(x_row_ptr + kb + 4u);
        xpa.x = pack_bf16x2_bits(a0.x, a0.y);
        xpa.y = pack_bf16x2_bits(a0.z, a0.w);
        xpa.z = pack_bf16x2_bits(a1.x, a1.y);
        xpa.w = pack_bf16x2_bits(a1.z, a1.w);
        xpb.x = pack_bf16x2_bits(b0.x, b0.y);
        xpb.y = pack_bf16x2_bits(b0.z, b0.w);
        xpb.z = pack_bf16x2_bits(b1.x, b1.y);
        xpb.w = pack_bf16x2_bits(b1.z, b1.w);
      }
      *reinterpret_cast<uint4*>(&s_x[st][r][phys_a]) = xpa;
      *reinterpret_cast<uint4*>(&s_x[st][r][phys_b]) = xpb;
    } else {
      float xfa[8] = {}, xfb[8] = {};
      if (x_row_ptr) {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
          if (ka + i < k_cols) xfa[i] = x_row_ptr[ka + i];
          if (kb + i < k_cols) xfb[i] = x_row_ptr[kb + i];
        }
      }
      *reinterpret_cast<uint4*>(&s_x[st][r][phys_a]) = make_uint4(
          pack_bf16x2_bits(xfa[0], xfa[1]), pack_bf16x2_bits(xfa[2], xfa[3]),
          pack_bf16x2_bits(xfa[4], xfa[5]), pack_bf16x2_bits(xfa[6], xfa[7]));
      *reinterpret_cast<uint4*>(&s_x[st][r][phys_b]) = make_uint4(
          pack_bf16x2_bits(xfb[0], xfb[1]), pack_bf16x2_bits(xfb[2], xfb[3]),
          pack_bf16x2_bits(xfb[4], xfb[5]), pack_bf16x2_bits(xfb[6], xfb[7]));

      uint16_t wfa[8] = {}, wfb[8] = {};
      if (w_row_ptr) {
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
          if (ka + i < k_cols) wfa[i] = w_row_ptr[ka + i];
          if (kb + i < k_cols) wfb[i] = w_row_ptr[kb + i];
        }
      }
      *reinterpret_cast<uint4*>(&s_w[st][r][phys_a]) = make_uint4(
          static_cast<uint32_t>(wfa[0]) | (static_cast<uint32_t>(wfa[1]) << 16),
          static_cast<uint32_t>(wfa[2]) | (static_cast<uint32_t>(wfa[3]) << 16),
          static_cast<uint32_t>(wfa[4]) | (static_cast<uint32_t>(wfa[5]) << 16),
          static_cast<uint32_t>(wfa[6]) | (static_cast<uint32_t>(wfa[7]) << 16));
      *reinterpret_cast<uint4*>(&s_w[st][r][phys_b]) = make_uint4(
          static_cast<uint32_t>(wfb[0]) | (static_cast<uint32_t>(wfb[1]) << 16),
          static_cast<uint32_t>(wfb[2]) | (static_cast<uint32_t>(wfb[3]) << 16),
          static_cast<uint32_t>(wfb[4]) | (static_cast<uint32_t>(wfb[5]) << 16),
          static_cast<uint32_t>(wfb[6]) | (static_cast<uint32_t>(wfb[7]) << 16));
    }
  };

  float c[2][2][4] = {};

  // Prime 2-stage double buffer: issue kt_start, wait, then overlap kt+1 load with kt MMA!
  issue_stage(0u, kt_start * kBK);
  if constexpr (VEC16) cp_async_wait<0>();
  __syncthreads();

  for (uint32_t kt = kt_start; kt < kt_end; ++kt) {
    const uint32_t st = (kt - kt_start) & 1u;
    const uint32_t next_st = st ^ 1u;
    const bool has_next = (kt + 1u < kt_end);
    if (has_next) {
      if constexpr (VEC16) {
        issue_stage(next_st, (kt + 1u) * kBK);
      }
    }

    #pragma unroll
    for (uint32_t ks = 0; ks < 4u; ++ks) {
      uint32_t a[2][4];
      #pragma unroll
      for (uint32_t mi = 0; mi < 2u; ++mi) {
        const uint32_t ar = wm * 32u + mi * 16u + (lane & 15u);
        const uint32_t ac8 = (ks * 2u + (lane >> 4)) ^ (ar & 7u);
        ldmatrix_x4(a[mi][0], a[mi][1], a[mi][2], a[mi][3], &s_x[st][ar][ac8 * 4u]);
      }

      uint32_t b0, b1, b2, b3;
      const uint32_t br = wn * 16u + ((lane >> 4) << 3) + (lane & 7u);
      const uint32_t bc8 = (ks * 2u + ((lane >> 3) & 1u)) ^ (br & 7u);
      ldmatrix_x4(b0, b1, b2, b3, &s_w[st][br][bc8 * 4u]);

      #pragma unroll
      for (uint32_t mi = 0; mi < 2u; ++mi) {
        mma_m16n8k16_bf16(c[mi][0][0], c[mi][0][1], c[mi][0][2], c[mi][0][3],
                          a[mi][0], a[mi][1], a[mi][2], a[mi][3], b0, b1);
        mma_m16n8k16_bf16(c[mi][1][0], c[mi][1][1], c[mi][1][2], c[mi][1][3],
                          a[mi][0], a[mi][1], a[mi][2], a[mi][3], b2, b3);
      }
    }

    if (has_next) {
      if constexpr (VEC16) {
        cp_async_wait<0>();
      } else {
        issue_stage(next_st, (kt + 1u) * kBK);
      }
      __syncthreads();
    }
  }

  const uint32_t group = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  #pragma unroll
  for (uint32_t mi = 0; mi < 2u; ++mi) {
    const uint32_t gm0 = m_base + wm * 32u + mi * 16u + group;
    const uint32_t gm1 = gm0 + 8u;
    #pragma unroll
    for (uint32_t ni = 0; ni < 2u; ++ni) {
      const uint32_t gn0 = n_base + wn * 16u + ni * 8u + tid4 * 2u;
      if (gm0 < m_tokens) {
        float* yp = y + static_cast<size_t>(gm0) * n_rows + gn0;
        if constexpr (UseSplitK) {
          if (gn0 < n_rows) atomicAdd(yp, c[mi][ni][0]);
          if (gn0 + 1u < n_rows) atomicAdd(yp + 1u, c[mi][ni][1]);
        } else if (gn0 + 1u < n_rows) {
          if ((reinterpret_cast<uintptr_t>(yp) & 7u) == 0u) {
            *reinterpret_cast<float2*>(yp) = make_float2(c[mi][ni][0], c[mi][ni][1]);
          } else {
            yp[0] = c[mi][ni][0];
            yp[1] = c[mi][ni][1];
          }
        } else if (gn0 < n_rows) {
          yp[0] = c[mi][ni][0];
        }
      }
      if (gm1 < m_tokens) {
        float* yp = y + static_cast<size_t>(gm1) * n_rows + gn0;
        if constexpr (UseSplitK) {
          if (gn0 < n_rows) atomicAdd(yp, c[mi][ni][2]);
          if (gn0 + 1u < n_rows) atomicAdd(yp + 1u, c[mi][ni][3]);
        } else if (gn0 + 1u < n_rows) {
          if ((reinterpret_cast<uintptr_t>(yp) & 7u) == 0u) {
            *reinterpret_cast<float2*>(yp) = make_float2(c[mi][ni][2], c[mi][ni][3]);
          } else {
            yp[0] = c[mi][ni][2];
            yp[1] = c[mi][ni][3];
          }
        } else if (gn0 < n_rows) {
          yp[0] = c[mi][ni][2];
        }
      }
    }
  }
#else
  __trap();
#endif
}

__global__ void gated_residual_add_f32_vec4_kernel(float4* __restrict__ dst,
                                                   const float4* __restrict__ src,
                                                   const float4* __restrict__ gate,
                                                   uint64_t total4,
                                                   uint32_t dim4) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total4) return;
  const float4 d = dst[idx];
  const float4 s = src[idx];
  const float4 g = gate[idx % dim4];
  dst[idx] = make_float4(__fmaf_rn(g.x, s.x, d.x),
                         __fmaf_rn(g.y, s.y, d.y),
                         __fmaf_rn(g.z, s.z, d.z),
                         __fmaf_rn(g.w, s.w, d.w));
}

__global__ void gated_residual_add_f32_kernel(float* __restrict__ dst,
                                              const float* __restrict__ src,
                                              const float* __restrict__ gate,
                                              uint64_t total,
                                              uint32_t dim) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  dst[idx] = __fmaf_rn(gate[idx % dim], src[idx], dst[idx]);
}

__global__ void qkv_unpack_f32_kernel(const float* __restrict__ src,
                                      float* __restrict__ q_dst,
                                      float* __restrict__ k_dst,
                                      float* __restrict__ v_dst,
                                      uint64_t total,
                                      uint32_t dim,
                                      uint32_t src_stride) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const uint64_t t = idx / dim;
  const uint32_t c = static_cast<uint32_t>(idx - t * dim);
  const float* sr = src + t * src_stride;
  q_dst[idx] = sr[c];
  k_dst[idx] = sr[c + dim];
  v_dst[idx] = sr[c + 2u * dim];
}

__global__ void strided_swiglu_f32_kernel(const float* __restrict__ in,
                                          float* __restrict__ out,
                                          uint64_t total,
                                          uint32_t mlp_dim,
                                          uint32_t in_stride,
                                          uint32_t in_off,
                                          uint32_t out_stride,
                                          uint32_t out_off) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const uint64_t t = idx / mlp_dim;
  const uint32_t c = static_cast<uint32_t>(idx - t * mlp_dim);
  const float g = in[t * in_stride + in_off + c];
  const float u = in[t * in_stride + in_off + mlp_dim + c];
  out[t * out_stride + out_off + c] = silu_f32(g) * u;
}

__global__ void strided_copy_2d_f32_kernel(const float* __restrict__ src,
                                           float* __restrict__ dst,
                                           uint64_t total,
                                           uint32_t cols,
                                           uint32_t src_stride,
                                           uint32_t src_off,
                                           uint32_t dst_stride,
                                           uint32_t dst_off) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const uint64_t t = idx / cols;
  const uint32_t c = static_cast<uint32_t>(idx - t * cols);
  dst[t * dst_stride + dst_off + c] = src[t * src_stride + src_off + c];
}

__global__ void silu_inplace_f32_vec4_kernel(float4* x, uint64_t count4) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count4) return;
  const float4 v = x[idx];
  x[idx] = make_float4(silu_f32(v.x), silu_f32(v.y), silu_f32(v.z), silu_f32(v.w));
}

__global__ void silu_inplace_f32_kernel(float* x, uint64_t count) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  x[idx] = silu_f32(x[idx]);
}

} // namespace

// ---- CPU FP32 Golden References ----

void q4_0_gemv_ref_f32(const BlockQ4_0* w, const float* x, float* y, uint32_t rows, uint32_t cols) noexcept {
  const uint32_t bpr = cols / kQk40;
  for (uint32_t r = 0; r < rows; ++r) {
    double acc = 0.0;
    const BlockQ4_0* row_ptr = w + static_cast<size_t>(r) * bpr;
    for (uint32_t b = 0; b < bpr; ++b) {
      const float d = fp16_to_f32_host(row_ptr[b].d);
      const float* xb = x + static_cast<size_t>(b) * kQk40;
      for (int i = 0; i < 16; ++i) {
        const uint8_t qbyte = row_ptr[b].qs[i];
        const float q0 = static_cast<float>(static_cast<int>(qbyte & 0x0Fu) - 8);
        const float q1 = static_cast<float>(static_cast<int>(qbyte >> 4) - 8);
        acc += static_cast<double>(d * q0) * static_cast<double>(xb[i]);
        acc += static_cast<double>(d * q1) * static_cast<double>(xb[i + 16]);
      }
    }
    y[r] = static_cast<float>(acc);
  }
}

void q4_0_gemm_ref_f32(const BlockQ4_0* w, const float* x, float* y,
                       uint32_t m_tokens, uint32_t n_rows, uint32_t k_cols) noexcept {
  for (uint32_t m = 0; m < m_tokens; ++m) {
    q4_0_gemv_ref_f32(w, x + static_cast<size_t>(m) * k_cols,
                      y + static_cast<size_t>(m) * n_rows, n_rows, k_cols);
  }
}

void adaln_modulate_ref_f32(const float* x, const float* shift, const float* scale, float* y,
                            uint32_t rows, uint32_t dim, float eps) noexcept {
  for (uint32_t r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* yr = y + static_cast<size_t>(r) * dim;
    double sum = 0.0;
    for (uint32_t c = 0; c < dim; ++c) sum += static_cast<double>(xr[c]);
    const double mean = sum / static_cast<double>(dim);
    double var_sum = 0.0;
    for (uint32_t c = 0; c < dim; ++c) {
      const double diff = static_cast<double>(xr[c]) - mean;
      var_sum += diff * diff;
    }
    const float inv_std = 1.0f / std::sqrt(static_cast<float>(var_sum / static_cast<double>(dim)) + eps);
    for (uint32_t c = 0; c < dim; ++c) {
      const float norm = (xr[c] - static_cast<float>(mean)) * inv_std;
      yr[c] = norm * (1.0f + scale[c]) + shift[c];
    }
  }
}

void qk_rmsnorm_bf16scale_ref_f32(const float* x, const uint16_t* bf16_scale, float* y,
                                  uint32_t heads_total, uint32_t head_dim, float eps) noexcept {
  for (uint32_t h = 0; h < heads_total; ++h) {
    const float* xh = x + static_cast<size_t>(h) * head_dim;
    float* yh = y + static_cast<size_t>(h) * head_dim;
    double ss = 0.0;
    for (uint32_t c = 0; c < head_dim; ++c) ss += static_cast<double>(xh[c]) * static_cast<double>(xh[c]);
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / head_dim) + eps);
    for (uint32_t c = 0; c < head_dim; ++c) {
      yh[c] = xh[c] * inv_rms * bf16_to_f32(bf16_scale[c]);
    }
  }
}

void rope_apply_ref_f32(const float* x, const float* cos_tab, const float* sin_tab, float* y,
                        uint32_t tokens, uint32_t heads, uint32_t head_dim) noexcept {
  const uint32_t half_dim = head_dim >> 1;
  for (uint32_t t = 0; t < tokens; ++t) {
    for (uint32_t h = 0; h < heads; ++h) {
      const size_t base = (static_cast<size_t>(t) * heads + h) * head_dim;
      const size_t tab_base = static_cast<size_t>(t) * half_dim;
      for (uint32_t p = 0; p < half_dim; ++p) {
        const float x0 = x[base + 2 * p];
        const float x1 = x[base + 2 * p + 1];
        const float c = cos_tab[tab_base + p];
        const float s = sin_tab[tab_base + p];
        y[base + 2 * p] = x0 * c - x1 * s;
        y[base + 2 * p + 1] = x0 * s + x1 * c;
      }
    }
  }
}

void swiglu_fused_ref_f32(const float* gate, const float* up, float* y, uint64_t count) noexcept {
  for (uint64_t i = 0; i < count; ++i) {
    const float g = gate[i];
    const float s = g / (1.0f + std::exp(-g));
    y[i] = s * up[i];
  }
}

void sdpa_noncausal_ref_f32(const float* q, const float* k, const float* v, float* out,
                            uint32_t seq_len, uint32_t heads, uint32_t head_dim,
                            float scale) noexcept {
  for (uint32_t qt = 0; qt < seq_len; ++qt) {
    for (uint32_t h = 0; h < heads; ++h) {
      const size_t q_base = (static_cast<size_t>(qt) * heads + h) * head_dim;
      double m_i = -1e30;
      double l_i = 0.0;
      for (uint32_t d = 0; d < head_dim; ++d) out[q_base + d] = 0.0f;
      for (uint32_t kt = 0; kt < seq_len; ++kt) {
        const size_t kv_base = (static_cast<size_t>(kt) * heads + h) * head_dim;
        double dot = 0.0;
        for (uint32_t d = 0; d < head_dim; ++d) {
          dot += static_cast<double>(q[q_base + d]) * static_cast<double>(k[kv_base + d]);
        }
        dot *= static_cast<double>(scale);
        const double m_new = (dot > m_i) ? dot : m_i;
        const double alpha = std::exp(m_i - m_new);
        const double beta = std::exp(dot - m_new);
        l_i = l_i * alpha + beta;
        for (uint32_t d = 0; d < head_dim; ++d) {
          out[q_base + d] = static_cast<float>(static_cast<double>(out[q_base + d]) * alpha +
                                               beta * static_cast<double>(v[kv_base + d]));
        }
        m_i = m_new;
      }
      const double inv_l = (l_i > 0.0) ? (1.0 / l_i) : 0.0;
      for (uint32_t d = 0; d < head_dim; ++d) {
        out[q_base + d] = static_cast<float>(static_cast<double>(out[q_base + d]) * inv_l);
      }
    }
  }
}

// ---- CUDA Launchers ----

int launch_q4_0_gemv_f32(const BlockQ4_0* d_w, const float* d_x, float* d_y,
                         uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % kQk40) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = (rows + 3u) / 4u;
  q4_0_gemv_f32_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(d_w, d_x, d_y, rows, cols / kQk40);
  return static_cast<int>(cudaGetLastError());
}

int launch_q4_0_gemv_coalesced_f32(const BlockQ4_0* d_w, const float* d_x, float* d_y,
                                   uint32_t rows, uint32_t cols, void* stream) noexcept {
  if (!d_w || !d_x || !d_y || rows == 0 || cols == 0 || (cols % kQk40) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = (rows + 3u) / 4u;
  const uint32_t bpr = cols / kQk40;
  const bool w_a4 = ((reinterpret_cast<uintptr_t>(d_w) & 3u) == 0u) && ((bpr & 1u) == 0u);
  const bool w_a2 = (reinterpret_cast<uintptr_t>(d_w) & 1u) == 0u;
  const bool x_a16 = (reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u;
  auto s = static_cast<cudaStream_t>(stream);
  if (w_a4 && x_a16) {
    q4_0_gemv_coalesced_f32_kernel<2, true><<<grid, 128, 0, s>>>(d_w, d_x, d_y, rows, bpr);
  } else if (w_a4) {
    q4_0_gemv_coalesced_f32_kernel<2, false><<<grid, 128, 0, s>>>(d_w, d_x, d_y, rows, bpr);
  } else if (w_a2 && x_a16) {
    q4_0_gemv_coalesced_f32_kernel<1, true><<<grid, 128, 0, s>>>(d_w, d_x, d_y, rows, bpr);
  } else if (w_a2) {
    q4_0_gemv_coalesced_f32_kernel<1, false><<<grid, 128, 0, s>>>(d_w, d_x, d_y, rows, bpr);
  } else if (x_a16) {
    q4_0_gemv_coalesced_f32_kernel<0, true><<<grid, 128, 0, s>>>(d_w, d_x, d_y, rows, bpr);
  } else {
    q4_0_gemv_coalesced_f32_kernel<0, false><<<grid, 128, 0, s>>>(d_w, d_x, d_y, rows, bpr);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_q4_0_gemm_f32(const BlockQ4_0* d_w, const float* d_x, float* d_y,
                         uint32_t m_tokens, uint32_t n_rows, uint32_t k_cols,
                         void* stream) noexcept {
  if (!d_w || !d_x || !d_y || m_tokens == 0 || n_rows == 0 || k_cols == 0 || (k_cols % kQk40) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  auto s = static_cast<cudaStream_t>(stream);
  const bool w_a2 = (reinterpret_cast<uintptr_t>(d_w) & 1u) == 0u;
  const bool x_a16 = (reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u;
  const uint32_t bpr = k_cols / kQk40;
  if (m_tokens >= 16u && kernel_supports_sm80<q4_0_gemm_mma_bf16_kernel<true, true, false>>()) {
    const uint32_t tiles_n = 1u + (n_rows - 1u) / 64u;
    const uint32_t tiles_m = 1u + (m_tokens - 1u) / 64u;
    const size_t y_bytes = static_cast<size_t>(m_tokens) * n_rows * sizeof(float);
    const size_t x_bytes = static_cast<size_t>(m_tokens) * k_cols * sizeof(float);
    const size_t w_bytes = static_cast<size_t>(n_rows) * bpr * sizeof(BlockQ4_0);
    const bool no_alias = !klein_ranges_overlap(d_y, y_bytes, d_x, x_bytes) &&
                          !klein_ranges_overlap(d_y, y_bytes, d_w, w_bytes);
    const uint64_t tiles_mn = static_cast<uint64_t>(tiles_n) * tiles_m;
    const uint32_t sk = (no_alias && tiles_mn <= 80ULL && bpr >= 32u) ? 4u
                      : ((no_alias && tiles_mn <= 224ULL && bpr >= 32u) ? 2u : 1u);
    if (sk > 1u && kernel_supports_sm80<q4_0_gemm_mma_bf16_kernel<true, true, true>>()) {
      const cudaError_t me = cudaMemsetAsync(d_y, 0, y_bytes, s);
      if (me != cudaSuccess) return static_cast<int>(me);
      const dim3 grid(tiles_n, tiles_m, sk);
      if (w_a2 && x_a16) {
        q4_0_gemm_mma_bf16_kernel<true, true, true><<<grid, 256, 0, s>>>(d_w, d_x, d_y, m_tokens, n_rows, k_cols, bpr);
      } else {
        q4_0_gemm_mma_bf16_kernel<false, false, true><<<grid, 256, 0, s>>>(d_w, d_x, d_y, m_tokens, n_rows, k_cols, bpr);
      }
      return static_cast<int>(cudaGetLastError());
    }
    const dim3 grid(tiles_n, tiles_m);
    if (w_a2 && x_a16) {
      q4_0_gemm_mma_bf16_kernel<true, true, false><<<grid, 256, 0, s>>>(
          d_w, d_x, d_y, m_tokens, n_rows, k_cols, bpr);
    } else {
      q4_0_gemm_mma_bf16_kernel<false, false, false><<<grid, 256, 0, s>>>(
          d_w, d_x, d_y, m_tokens, n_rows, k_cols, bpr);
    }
    return static_cast<int>(cudaGetLastError());
  }
  const dim3 grid((n_rows + 3u) / 4u, (m_tokens + 7u) / 8u);
  q4_0_gemm_f32_kernel<<<grid, 128, 0, s>>>(
      d_w, d_x, d_y, m_tokens, n_rows, k_cols, bpr);
  return static_cast<int>(cudaGetLastError());
}

int launch_adaln_modulate_f32(const float* d_x, const float* d_shift, const float* d_scale, float* d_y,
                              uint32_t rows, uint32_t dim, float eps, void* stream) noexcept {
  if (!d_x || !d_shift || !d_scale || !d_y || rows == 0 || dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  auto s = static_cast<cudaStream_t>(stream);
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_shift) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_scale) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_y) & 15u) == 0u);
  if (aligned16 && (dim & 3u) == 0u && dim <= 4096u) {
    adaln_modulate_f32_reg_vec4_kernel<<<rows, 256, 0, s>>>(
        d_x, d_shift, d_scale, d_y, dim >> 2, dim, eps);
    return static_cast<int>(cudaGetLastError());
  }
  adaln_modulate_f32_kernel<<<rows, 256, 0, s>>>(d_x, d_shift, d_scale, d_y, dim, eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_qk_rmsnorm_bf16scale_f32(const float* d_x, const uint16_t* d_bf16_scale, float* d_y,
                                    uint32_t heads_total, uint32_t head_dim, float eps,
                                    void* stream) noexcept {
  if (!d_x || !d_bf16_scale || !d_y || heads_total == 0 || head_dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t grid = (heads_total + 7u) / 8u;
  auto s = static_cast<cudaStream_t>(stream);
  if (head_dim == 128u &&
      ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(d_y) & 15u) == 0u)) {
    qk_rmsnorm_bf16scale_d128_vec4_kernel<<<grid, 256, 0, s>>>(d_x, d_bf16_scale, d_y, heads_total, eps);
    return static_cast<int>(cudaGetLastError());
  }
  qk_rmsnorm_bf16scale_f32_kernel<<<grid, 256, 0, s>>>(
      d_x, d_bf16_scale, d_y, heads_total, head_dim, eps);
  return static_cast<int>(cudaGetLastError());
}

int launch_rope_apply_f32(const float* d_x, const float* d_cos_tab, const float* d_sin_tab, float* d_y,
                          uint32_t tokens, uint32_t heads, uint32_t head_dim, void* stream) noexcept {
  if (!d_x || !d_cos_tab || !d_sin_tab || !d_y || tokens == 0 || tokens > 65535u || heads == 0 ||
      head_dim == 0 || (head_dim & 1u) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint32_t half_dim = head_dim >> 1;
  const uint32_t total_hp = heads * half_dim;
  const dim3 grid((total_hp + 255u) / 256u, tokens);
  const bool aligned8 = ((reinterpret_cast<uintptr_t>(d_x) & 7u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(d_y) & 7u) == 0u);
  auto s = static_cast<cudaStream_t>(stream);
  if (aligned8) {
    rope_apply_f32_kernel<true><<<grid, 256, 0, s>>>(
        d_x, d_cos_tab, d_sin_tab, d_y, heads, half_dim, head_dim);
  } else {
    rope_apply_f32_kernel<false><<<grid, 256, 0, s>>>(
        d_x, d_cos_tab, d_sin_tab, d_y, heads, half_dim, head_dim);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_swiglu_fused_f32(const float* d_gate, const float* d_up, float* d_y,
                            uint64_t count, void* stream) noexcept {
  if (!d_gate || !d_up || !d_y || count == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uintptr_t align_mask = 15u;
  const bool aligned = ((reinterpret_cast<uintptr_t>(d_gate) & align_mask) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(d_up) & align_mask) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(d_y) & align_mask) == 0u);
  if (aligned && (count % 4ULL) == 0ULL) {
    const uint64_t count4 = count >> 2;
    const uint32_t blocks = static_cast<uint32_t>((count4 + 255ULL) / 256ULL);
    swiglu_fused_f32_vec4_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(d_gate),
        reinterpret_cast<const float4*>(d_up),
        reinterpret_cast<float4*>(d_y),
        count4);
  } else {
    const uint32_t blocks = static_cast<uint32_t>((count + 255ULL) / 256ULL);
    swiglu_fused_f32_scalar_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_gate, d_up, d_y, count);
  }
  return static_cast<int>(cudaGetLastError());
}

int launch_sdpa_noncausal_f32(const float* d_q, const float* d_k, const float* d_v, float* d_out,
                              uint32_t seq_len, uint32_t heads, uint32_t head_dim,
                              float scale, void* stream) noexcept {
  if (!d_q || !d_k || !d_v || !d_out ||
      d_out == d_q || d_out == d_k || d_out == d_v ||
      seq_len == 0 || heads == 0 ||
      head_dim == 0 || head_dim > 128u) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  auto s = static_cast<cudaStream_t>(stream);
  if (seq_len >= 16u && (head_dim == 128u || head_dim == 64u) &&
      kernel_supports_sm80<sdpa_noncausal_tf32_fa2_kernel<128u, 64u, true>>()) {
    const dim3 grid((seq_len + 63u) / 64u, heads);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(d_q) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(d_k) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(d_v) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(d_out) & 15u) == 0u);
    if (head_dim == 128u) {
      if (aligned16) {
        sdpa_noncausal_tf32_fa2_kernel<128u, 64u, true><<<grid, 128, 0, s>>>(d_q, d_k, d_v, d_out, seq_len, heads, scale);
      } else {
        sdpa_noncausal_tf32_fa2_kernel<128u, 64u, false><<<grid, 128, 0, s>>>(d_q, d_k, d_v, d_out, seq_len, heads, scale);
      }
    } else {
      if (aligned16) {
        sdpa_noncausal_tf32_fa2_kernel<64u, 64u, true><<<grid, 128, 0, s>>>(d_q, d_k, d_v, d_out, seq_len, heads, scale);
      } else {
        sdpa_noncausal_tf32_fa2_kernel<64u, 64u, false><<<grid, 128, 0, s>>>(d_q, d_k, d_v, d_out, seq_len, heads, scale);
      }
    }
    return static_cast<int>(cudaGetLastError());
  }
  const dim3 grid((seq_len + 3u) / 4u, heads);
  sdpa_noncausal_f32_kernel<<<grid, 128, 0, s>>>(
      d_q, d_k, d_v, d_out, seq_len, heads, head_dim, scale);
  return static_cast<int>(cudaGetLastError());
}

int launch_bf16_gemm_f32(const uint16_t* d_w_bf16, const float* d_x, float* d_y,
                         uint32_t m_tokens, uint32_t n_rows, uint32_t k_cols,
                         void* stream) noexcept {
  if (!d_w_bf16 || !d_x || !d_y || m_tokens == 0 || n_rows == 0 || k_cols == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  auto s = static_cast<cudaStream_t>(stream);
  if (m_tokens >= 16u && m_tokens <= 65535u &&
      kernel_supports_sm80<bf16_gemm_mma_f32_kernel<true, false>>()) {
    const uint32_t tiles_n = 1u + (n_rows - 1u) / 64u;
    const uint32_t tiles_m = 1u + (m_tokens - 1u) / 64u;
    const bool vec16 = ((k_cols & 63u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(d_w_bf16) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u);
    const size_t y_bytes = static_cast<size_t>(m_tokens) * n_rows * sizeof(float);
    const size_t x_bytes = static_cast<size_t>(m_tokens) * k_cols * sizeof(float);
    const size_t w_bytes = static_cast<size_t>(n_rows) * k_cols * sizeof(uint16_t);
    const bool no_alias = !klein_ranges_overlap(d_y, y_bytes, d_x, x_bytes) &&
                          !klein_ranges_overlap(d_y, y_bytes, d_w_bf16, w_bytes);
    const uint64_t tiles_mn = static_cast<uint64_t>(tiles_n) * tiles_m;
    const uint32_t sk = (no_alias && tiles_mn <= 80ULL && k_cols >= 1024u) ? 4u
                      : ((no_alias && tiles_mn <= 224ULL && k_cols >= 1024u) ? 2u : 1u);
    if (sk > 1u && kernel_supports_sm80<bf16_gemm_mma_f32_kernel<true, true>>()) {
      const cudaError_t me = cudaMemsetAsync(d_y, 0, y_bytes, s);
      if (me != cudaSuccess) return static_cast<int>(me);
      const dim3 grid(tiles_n, tiles_m, sk);
      if (vec16) {
        bf16_gemm_mma_f32_kernel<true, true><<<grid, 256, 0, s>>>(d_w_bf16, d_x, d_y, m_tokens, n_rows, k_cols);
      } else {
        bf16_gemm_mma_f32_kernel<false, true><<<grid, 256, 0, s>>>(d_w_bf16, d_x, d_y, m_tokens, n_rows, k_cols);
      }
      return static_cast<int>(cudaGetLastError());
    }
    const dim3 grid(tiles_n, tiles_m);
    if (vec16) {
      bf16_gemm_mma_f32_kernel<true, false><<<grid, 256, 0, s>>>(d_w_bf16, d_x, d_y, m_tokens, n_rows, k_cols);
    } else {
      bf16_gemm_mma_f32_kernel<false, false><<<grid, 256, 0, s>>>(d_w_bf16, d_x, d_y, m_tokens, n_rows, k_cols);
    }
    return static_cast<int>(cudaGetLastError());
  }
  if (m_tokens > 65535u) return static_cast<int>(cudaErrorInvalidValue);
  const dim3 grid(1u + (n_rows - 1u) / 4u, m_tokens);
  bf16_gemm_scalar_f32_kernel<<<grid, 128, 0, s>>>(d_w_bf16, d_x, d_y, m_tokens, n_rows, k_cols);
  return static_cast<int>(cudaGetLastError());
}

int launch_gated_residual_add_f32(float* d_dst, const float* d_src, const float* d_gate,
                                  uint32_t tokens, uint32_t dim, void* stream) noexcept {
  if (!d_dst || !d_src || !d_gate || tokens == 0 || dim == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  auto s = static_cast<cudaStream_t>(stream);
  const bool aligned16 = ((dim & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_dst) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_src) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_gate) & 15u) == 0u);
  if (aligned16) {
    const uint32_t dim4 = dim >> 2;
    const uint64_t total4 = static_cast<uint64_t>(tokens) * dim4;
    const uint32_t blocks = static_cast<uint32_t>((total4 + 255ULL) / 256ULL);
    gated_residual_add_f32_vec4_kernel<<<blocks, 256, 0, s>>>(
        reinterpret_cast<float4*>(d_dst),
        reinterpret_cast<const float4*>(d_src),
        reinterpret_cast<const float4*>(d_gate),
        total4, dim4);
    return static_cast<int>(cudaGetLastError());
  }
  const uint64_t total = static_cast<uint64_t>(tokens) * dim;
  const uint32_t blocks = static_cast<uint32_t>((total + 255ULL) / 256ULL);
  gated_residual_add_f32_kernel<<<blocks, 256, 0, s>>>(d_dst, d_src, d_gate, total, dim);
  return static_cast<int>(cudaGetLastError());
}

int launch_qkv_unpack_f32(const float* d_src, float* d_q, float* d_k, float* d_v,
                          uint32_t tokens, uint32_t dim, uint32_t src_stride,
                          void* stream) noexcept {
  if (!d_src || !d_q || !d_k || !d_v || tokens == 0 || dim == 0 ||
      static_cast<uint64_t>(src_stride) < 3ULL * dim) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t total = static_cast<uint64_t>(tokens) * dim;
  const uint32_t blocks = static_cast<uint32_t>((total + 255ULL) / 256ULL);
  qkv_unpack_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_src, d_q, d_k, d_v, total, dim, src_stride);
  return static_cast<int>(cudaGetLastError());
}

int launch_strided_swiglu_f32(const float* d_in, float* d_out,
                              uint32_t tokens, uint32_t mlp_dim,
                              uint32_t in_stride, uint32_t in_off,
                              uint32_t out_stride, uint32_t out_off,
                              void* stream) noexcept {
  if (!d_in || !d_out || tokens == 0 || mlp_dim == 0 ||
      static_cast<uint64_t>(in_off) + 2ULL * mlp_dim > in_stride ||
      static_cast<uint64_t>(out_off) + mlp_dim > out_stride) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t total = static_cast<uint64_t>(tokens) * mlp_dim;
  const uint32_t blocks = static_cast<uint32_t>((total + 255ULL) / 256ULL);
  strided_swiglu_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_in, d_out, total, mlp_dim, in_stride, in_off, out_stride, out_off);
  return static_cast<int>(cudaGetLastError());
}

int launch_strided_copy_2d_f32(const float* d_src, float* d_dst,
                               uint32_t tokens, uint32_t cols,
                               uint32_t src_stride, uint32_t src_off,
                               uint32_t dst_stride, uint32_t dst_off,
                               void* stream) noexcept {
  if (!d_src || !d_dst || tokens == 0 || cols == 0 ||
      static_cast<uint64_t>(src_off) + cols > src_stride ||
      static_cast<uint64_t>(dst_off) + cols > dst_stride) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const uint64_t total = static_cast<uint64_t>(tokens) * cols;
  const uint32_t blocks = static_cast<uint32_t>((total + 255ULL) / 256ULL);
  strided_copy_2d_f32_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
      d_src, d_dst, total, cols, src_stride, src_off, dst_stride, dst_off);
  return static_cast<int>(cudaGetLastError());
}

int launch_silu_inplace_f32(float* d_x, uint64_t count, void* stream) noexcept {
  if (!d_x || count == 0) return static_cast<int>(cudaErrorInvalidValue);
  auto s = static_cast<cudaStream_t>(stream);
  if (((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u) && ((count & 3ULL) == 0ULL)) {
    const uint64_t count4 = count >> 2;
    const uint64_t grid64 = (count4 - 1ULL) / 256ULL + 1ULL;
    if (grid64 <= 2147483647ULL) {
      silu_inplace_f32_vec4_kernel<<<static_cast<uint32_t>(grid64), 256, 0, s>>>(
          reinterpret_cast<float4*>(d_x), count4);
      return static_cast<int>(cudaGetLastError());
    }
  }
  const uint64_t grid64 = (count - 1ULL) / 256ULL + 1ULL;
  if (grid64 > 2147483647ULL) return static_cast<int>(cudaErrorInvalidConfiguration);
  silu_inplace_f32_kernel<<<static_cast<uint32_t>(grid64), 256, 0, s>>>(d_x, count);
  return static_cast<int>(cudaGetLastError());
}

} // namespace felsic::kernels
