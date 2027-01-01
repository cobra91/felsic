// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/vae_cuda_ops.hpp"

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cmath>
#include <cstdint>

namespace felsic::kernels {

namespace {

constexpr uint32_t kVaeBlock = 256;
constexpr uint64_t kMaxGridX = 0x7fffffffULL;

bool calc_grid_1d(uint64_t total, uint32_t& grid_out) noexcept {
  if (total == 0) return false;
  const uint64_t blocks = (total - 1u) / kVaeBlock + 1u;
  if (blocks > kMaxGridX) return false;
  grid_out = static_cast<uint32_t>(blocks);
  return true;
}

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

  __shared__ double smem[kVaeBlock];

  // Pass 1: mean in FP64 for exact parity on non-zero DC offsets
  double sum = 0.0;
  for (uint64_t idx = threadIdx.x; idx < group_elems; idx += blockDim.x) {
    const uint64_t c_off = idx / hw;
    const uint64_t p = idx - c_off * hw;
    sum += static_cast<double>(x[(static_cast<uint64_t>(c0) + c_off) * hw + p]);
  }
  smem[threadIdx.x] = sum;
  __syncthreads();
  for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  const double mean = smem[0] / static_cast<double>(group_elems);
  __syncthreads();

  // Pass 2: variance in FP64
  double var_sum = 0.0;
  for (uint64_t idx = threadIdx.x; idx < group_elems; idx += blockDim.x) {
    const uint64_t c_off = idx / hw;
    const uint64_t p = idx - c_off * hw;
    const double d = static_cast<double>(x[(static_cast<uint64_t>(c0) + c_off) * hw + p]) - mean;
    var_sum += d * d;
  }
  smem[threadIdx.x] = var_sum;
  __syncthreads();
  for (uint32_t s = blockDim.x / 2u; s > 0u; s >>= 1u) {
    if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
    __syncthreads();
  }
  const float inv_std = rsqrtf(static_cast<float>(smem[0] / static_cast<double>(group_elems)) + eps);
  const float mean_f = static_cast<float>(mean);

  // Pass 3: normalize + affine
  for (uint64_t idx = threadIdx.x; idx < group_elems; idx += blockDim.x) {
    const uint64_t c_off = idx / hw;
    const uint64_t p = idx - c_off * hw;
    const uint32_t ci = c0 + static_cast<uint32_t>(c_off);
    const float sc = gamma ? gamma[ci] : 1.0f;
    const float bs = beta ? beta[ci] : 0.0f;
    const uint64_t flat = static_cast<uint64_t>(ci) * hw + p;
    y[flat] = (x[flat] - mean_f) * inv_std * sc + bs;
  }
}

__global__ void vae_silu_inplace_kernel_f32(float* x, uint64_t count) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float v = x[idx];
  x[idx] = v / (1.0f + expf(-v));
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
  const uint64_t out_w = static_cast<uint64_t>(width) * 2ULL;
  const uint64_t out_h = static_cast<uint64_t>(height) * 2ULL;
  const uint64_t out_hw = out_h * out_w;
  const uint64_t total = static_cast<uint64_t>(channels) * out_hw;
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const uint32_t c = static_cast<uint32_t>(idx / out_hw);
  const uint64_t rem = idx - static_cast<uint64_t>(c) * out_hw;
  const uint64_t oh = rem / out_w;
  const uint64_t ow = rem - oh * out_w;
  const uint64_t ih = oh >> 1u;
  const uint64_t iw = ow >> 1u;
  y[idx] = x[(static_cast<uint64_t>(c) * height + ih) * width + iw];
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

__global__ void vae_add_inplace_kernel_f32(float* dst,
                                           const float* src,
                                           uint64_t count) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  dst[idx] += src[idx];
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
  vae_group_norm_kernel_f32<<<num_groups, kVaeBlock, 0, static_cast<cudaStream_t>(stream)>>>(
      d_x, d_gamma, d_beta, d_y, c_per_g, hw, eps);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int launch_vae_silu_inplace_f32(float* d_x, uint64_t count, void* stream) noexcept {
  uint32_t grid = 0;
  if (!d_x || !calc_grid_1d(count, grid)) return -1;
  vae_silu_inplace_kernel_f32<<<grid, kVaeBlock, 0, static_cast<cudaStream_t>(stream)>>>(d_x, count);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

// Implicit-GEMM BF16 WMMA Tensor Core Conv2D 3x3 (pad=1, stride=1).
// M = height * width, N = out_c, K = in_c * 9. Tile: BM=32, BN=64, BK=32 (8 warps, 1x 16x16x16/warp).
__global__ void vae_conv2d_3x3_pad1_wmma_kernel(const float* __restrict__ x,
                                                const float* __restrict__ weight,
                                                const float* __restrict__ bias,
                                                float* __restrict__ y,
                                                uint32_t in_c,
                                                uint32_t out_c,
                                                uint32_t height,
                                                uint32_t width) {
  constexpr uint32_t kBM = 32u;
  constexpr uint32_t kBN = 64u;
  constexpr uint32_t kBK = 32u;
  constexpr uint32_t kStride = 40u;

  __shared__ alignas(16) __nv_bfloat16 s_x[kBM][kStride];
  __shared__ alignas(16) __nv_bfloat16 s_w[kBN][kStride];
  __shared__ float s_out[8][256];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t wm = warp_id >> 2;
  const uint32_t wn = warp_id & 3u;
  const uint32_t hw = height * width;
  const uint32_t k_total = in_c * 9u;
  const uint32_t m_base = blockIdx.y * kBM;
  const uint32_t n_base = blockIdx.x * kBN;
  if (m_base >= hw || n_base >= out_c) return;

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc;
  nvcuda::wmma::fill_fragment(acc, 0.0f);

  for (uint32_t k_tile = 0; k_tile < k_total; k_tile += kBK) {
    // Load input patches [kBM, kBK] via implicit im2col into s_x.
    for (uint32_t idx = tid; idx < kBM * kBK; idx += 256u) {
      const uint32_t tm = idx >> 5;
      const uint32_t tk = idx & 31u;
      const uint32_t gm = m_base + tm;
      const uint32_t gk = k_tile + tk;
      float val = 0.0f;
      if (gm < hw && gk < k_total) {
        const uint32_t oh = gm / width;
        const uint32_t ow = gm - oh * width;
        const uint32_t ic = gk / 9u;
        const uint32_t k9 = gk - ic * 9u;
        const int kh = (k9 >= 6u) ? 1 : (k9 >= 3u ? 0 : -1);
        const int kw = static_cast<int>(k9) - (kh + 1) * 3 - 1;
        const int ih = static_cast<int>(oh) + kh;
        const int iw = static_cast<int>(ow) + kw;
        if (ih >= 0 && ih < static_cast<int>(height) && iw >= 0 && iw < static_cast<int>(width)) {
          val = x[(static_cast<uint64_t>(ic) * height + static_cast<uint32_t>(ih)) * width +
                  static_cast<uint32_t>(iw)];
        }
      }
      s_x[tm][tk] = __float2bfloat16(val);
    }
    // Load filter weights [kBN, kBK] into s_w.
    for (uint32_t idx = tid; idx < kBN * kBK; idx += 256u) {
      const uint32_t rn = idx >> 5;
      const uint32_t tk = idx & 31u;
      const uint32_t gr = n_base + rn;
      const uint32_t gk = k_tile + tk;
      s_w[rn][tk] = (gr < out_c && gk < k_total)
                        ? __float2bfloat16(weight[static_cast<uint64_t>(gr) * k_total + gk])
                        : __float2bfloat16(0.0f);
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t ks = 0; ks < kBK; ks += 16u) {
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> fb;
      nvcuda::wmma::load_matrix_sync(fa, &s_x[wm * 16u][ks], kStride);
      nvcuda::wmma::load_matrix_sync(fb, &s_w[wn * 16u][ks], kStride);
      nvcuda::wmma::mma_sync(acc, fa, fb, acc);
    }
    __syncthreads();
  }

  nvcuda::wmma::store_matrix_sync(s_out[warp_id], acc, 16u, nvcuda::wmma::mem_row_major);
  __syncwarp();
  const uint32_t lane = tid & 31u;
  for (uint32_t idx = lane; idx < 256u; idx += 32u) {
    const uint32_t tm = wm * 16u + (idx >> 4);
    const uint32_t rn = wn * 16u + (idx & 15u);
    const uint32_t gm = m_base + tm;
    const uint32_t gr = n_base + rn;
    if (gm < hw && gr < out_c) {
      const float b = bias ? bias[gr] : 0.0f;
      y[static_cast<uint64_t>(gr) * hw + gm] = s_out[warp_id][idx] + b;
    }
  }
}

// Implicit-GEMM BF16 WMMA Tensor Core Conv2D 1x1.
// M = hw, N = out_c, K = in_c. Tile: BM=32, BN=64, BK=32 (8 warps, 1x 16x16x16/warp).
__global__ void vae_conv2d_1x1_wmma_kernel(const float* __restrict__ x,
                                           const float* __restrict__ weight,
                                           const float* __restrict__ bias,
                                           float* __restrict__ y,
                                           uint32_t in_c,
                                           uint32_t out_c,
                                           uint32_t hw) {
  constexpr uint32_t kBM = 32u;
  constexpr uint32_t kBN = 64u;
  constexpr uint32_t kBK = 32u;
  constexpr uint32_t kStride = 40u;

  __shared__ alignas(16) __nv_bfloat16 s_x[kBM][kStride];
  __shared__ alignas(16) __nv_bfloat16 s_w[kBN][kStride];
  __shared__ float s_out[8][256];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid >> 5;
  const uint32_t wm = warp_id >> 2;
  const uint32_t wn = warp_id & 3u;
  const uint32_t m_base = blockIdx.y * kBM;
  const uint32_t n_base = blockIdx.x * kBN;
  if (m_base >= hw || n_base >= out_c) return;

  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc;
  nvcuda::wmma::fill_fragment(acc, 0.0f);

  for (uint32_t k_tile = 0; k_tile < in_c; k_tile += kBK) {
    for (uint32_t idx = tid; idx < kBM * kBK; idx += 256u) {
      const uint32_t tm = idx >> 5;
      const uint32_t tk = idx & 31u;
      const uint32_t gm = m_base + tm;
      const uint32_t gk = k_tile + tk;
      s_x[tm][tk] = (gm < hw && gk < in_c)
                        ? __float2bfloat16(x[static_cast<uint64_t>(gk) * hw + gm])
                        : __float2bfloat16(0.0f);
    }
    for (uint32_t idx = tid; idx < kBN * kBK; idx += 256u) {
      const uint32_t rn = idx >> 5;
      const uint32_t tk = idx & 31u;
      const uint32_t gr = n_base + rn;
      const uint32_t gk = k_tile + tk;
      s_w[rn][tk] = (gr < out_c && gk < in_c)
                        ? __float2bfloat16(weight[static_cast<uint64_t>(gr) * in_c + gk])
                        : __float2bfloat16(0.0f);
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t ks = 0; ks < kBK; ks += 16u) {
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> fa;
      nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> fb;
      nvcuda::wmma::load_matrix_sync(fa, &s_x[wm * 16u][ks], kStride);
      nvcuda::wmma::load_matrix_sync(fb, &s_w[wn * 16u][ks], kStride);
      nvcuda::wmma::mma_sync(acc, fa, fb, acc);
    }
    __syncthreads();
  }

  nvcuda::wmma::store_matrix_sync(s_out[warp_id], acc, 16u, nvcuda::wmma::mem_row_major);
  __syncwarp();
  const uint32_t lane = tid & 31u;
  for (uint32_t idx = lane; idx < 256u; idx += 32u) {
    const uint32_t tm = wm * 16u + (idx >> 4);
    const uint32_t rn = wn * 16u + (idx & 15u);
    const uint32_t gm = m_base + tm;
    const uint32_t gr = n_base + rn;
    if (gm < hw && gr < out_c) {
      const float b = bias ? bias[gr] : 0.0f;
      y[static_cast<uint64_t>(gr) * hw + gm] = s_out[warp_id][idx] + b;
    }
  }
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
  if (hw >= 16ULL && hw <= 65535ULL * 32ULL && out_c >= 16u && k_total >= 32ULL && k_total <= 0xffffffffULL) {
    const uint32_t gy = static_cast<uint32_t>(1ULL + (hw - 1ULL) / 32ULL);
    if (gy <= 65535u) {
      const dim3 grid(1u + (out_c - 1u) / 64u, gy, 1u);
      vae_conv2d_3x3_pad1_wmma_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
          d_x, d_weight, d_bias, d_y, in_c, out_c, height, width);
      return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
    }
  }
  const uint64_t total = static_cast<uint64_t>(out_c) * hw;
  uint32_t grid = 0;
  if (!calc_grid_1d(total, grid)) return -1;
  vae_conv2d_3x3_pad1_kernel_f32<<<grid, kVaeBlock, 0, static_cast<cudaStream_t>(stream)>>>(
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
  if (hw >= 16ULL && hw <= 65535ULL * 32ULL && out_c >= 16u && in_c >= 32u) {
    const uint32_t gy = static_cast<uint32_t>(1ULL + (hw - 1ULL) / 32ULL);
    if (gy <= 65535u) {
      const dim3 grid(1u + (out_c - 1u) / 64u, gy, 1u);
      vae_conv2d_1x1_wmma_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
          d_x, d_weight, d_bias, d_y, in_c, out_c, static_cast<uint32_t>(hw));
      return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
    }
  }
  const uint64_t total = static_cast<uint64_t>(out_c) * hw;
  uint32_t grid = 0;
  if (!calc_grid_1d(total, grid)) return -1;
  vae_conv2d_1x1_kernel_f32<<<grid, kVaeBlock, 0, static_cast<cudaStream_t>(stream)>>>(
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
  const uint64_t total = static_cast<uint64_t>(channels) * (height * 2ULL) * (width * 2ULL);
  uint32_t grid = 0;
  if (!calc_grid_1d(total, grid)) return -1;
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
  uint32_t grid = 0;
  if (!d_dst || !d_src || !calc_grid_1d(count, grid)) return -1;
  vae_add_inplace_kernel_f32<<<grid, kVaeBlock, 0, static_cast<cudaStream_t>(stream)>>>(d_dst, d_src, count);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

__global__ void vae_mid_attn_sdpa_kernel_f32(const float* __restrict__ q,
                                             const float* __restrict__ k,
                                             const float* __restrict__ v,
                                             float* __restrict__ out,
                                             uint32_t channels,
                                             uint32_t hw,
                                             float scale) {
  const uint32_t qi = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (qi >= hw) return;

  extern __shared__ float smem[];
  float* s_q = smem;               // [channels]
  float* s_acc = smem + channels;  // [channels]
  static_assert(kVaeBlock == 256u, "s_red assumes 8 warps");
  float* s_red = s_acc + channels; // [8] warp reduction slots

  for (uint32_t c = tid; c < channels; c += blockDim.x) {
    s_q[c] = q[static_cast<uint64_t>(c) * hw + qi];
    s_acc[c] = 0.0f;
  }
  __syncthreads();

  float m = -1e30f;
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
    const float alpha = expf(m - m_new);
    const float beta = expf(score - m_new);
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
  const size_t smem = static_cast<size_t>(channels * 2u + 8u) * sizeof(float);
  vae_mid_attn_sdpa_kernel_f32<<<hw, kVaeBlock, smem, static_cast<cudaStream_t>(stream)>>>(
      d_q, d_k, d_v, d_out, channels, hw, scale);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

} // namespace felsic::kernels
#endif
