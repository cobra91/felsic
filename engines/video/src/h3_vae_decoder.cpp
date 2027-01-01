// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/video/h3_vae_decoder.hpp"

#include "felsic_kernels/h3_ops.hpp"
#include "felsic_kernels/klein9b_ops.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

namespace felsic::video {

namespace {

constexpr float kPi = 3.14159265358979323846f;

inline float f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) bits = sign;
    else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0) { m <<= 1; --e; }
      m &= 0x3FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

void rmsnorm_no_affine(float* vec, uint32_t rows, uint32_t dim, float eps) noexcept {
  for (uint32_t r = 0; r < rows; ++r) {
    float* p = vec + static_cast<size_t>(r) * dim;
    double ss = 0.0;
    for (uint32_t i = 0; i < dim; ++i) ss += static_cast<double>(p[i]) * static_cast<double>(p[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
    for (uint32_t i = 0; i < dim; ++i) p[i] *= inv;
  }
}

#ifdef FELSIC_KERNELS_CUDA
struct DevBuf {
  void* ptr = nullptr;
  size_t cap = 0;
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  ~DevBuf() { if (ptr) cudaFree(ptr); }
  bool alloc(size_t bytes, std::string& err) {
    if (bytes == 0) { err = "h3_vae_zero_alloc"; return false; }
    if (ptr && bytes <= cap) return true;
    if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
    const cudaError_t st = cudaMalloc(&ptr, bytes);
    if (st != cudaSuccess) { err = std::string("h3_vae_cuda_malloc_failed:") + cudaGetErrorString(st); return false; }
    cap = bytes;
    return true;
  }
  bool upload(const void* src, size_t bytes, std::string& err) {
    if (!alloc(bytes, err)) return false;
    const cudaError_t st = cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice);
    if (st != cudaSuccess) { err = std::string("h3_vae_cuda_memcpy_h2d_failed:") + cudaGetErrorString(st); return false; }
    return true;
  }
  template <typename T>
  T* as() noexcept { return static_cast<T*>(ptr); }
};
#endif

} // namespace

H3VaeDecoder::~H3VaeDecoder() {
  release_cache();
}

void H3VaeDecoder::release_cache() const noexcept {
#ifdef FELSIC_KERNELS_CUDA
  if (!dev_cache_.empty()) {
    if (cached_gpu_ >= 0) cudaSetDevice(cached_gpu_);
    for (auto& kv : dev_cache_) {
      if (kv.second) cudaFree(kv.second);
    }
    dev_cache_.clear();
  }
#endif
  cached_gpu_ = -1;
}

bool H3VaeDecoder::decode_tokens_cuda_f32(const float* latents_f32,
                                          uint32_t num_tokens,
                                          std::vector<float>& out_patches,
                                          std::string& error,
                                          int gpu_index,
                                          uint32_t grid_t,
                                          uint32_t grid_h,
                                          uint32_t grid_w) const {
#ifndef FELSIC_KERNELS_CUDA
  (void)latents_f32; (void)num_tokens; (void)out_patches; (void)gpu_index;
  (void)grid_t; (void)grid_h; (void)grid_w;
  error = "h3_vae_cuda_disabled";
  return false;
#else
  if (!loader_.loaded() || !latents_f32 || num_tokens == 0u) {
    error = "h3_vae_invalid_input";
    return false;
  }
  const uint32_t dim = loader_.hidden_dim();
  const uint32_t in_ch = loader_.x_embed_w().cols;
  const uint32_t proj_out = loader_.proj_out_dim();
  // Exact MiniMax-H3 ViT-VAE spec: dim_head=64 (16 heads for Image dim=1024, 32 heads for Video dim=2048).
  constexpr uint32_t kHeadDim = 64u;
  constexpr float kEps = 1e-5f;
  if (dim == 0u || (dim % kHeadDim) != 0u || in_ch == 0u || proj_out == 0u) {
    error = "h3_vae_unsupported_dims";
    return false;
  }
  if ((loader_.reg_tokens().cols % dim) != 0u) {
    error = "h3_vae_invalid_reg_tokens_dim";
    return false;
  }
  const uint32_t reg_cnt = loader_.reg_tokens().cols / dim;
  // Suffix: register_tokens (4) + 1 zero token (per ViT3DDecoder forward spec).
  const uint32_t suffix_cnt = reg_cnt + 1u;
  if (suffix_cnt > std::numeric_limits<uint32_t>::max() - num_tokens) {
    error = "h3_vae_seq_len_overflow";
    return false;
  }
  const uint32_t seq_len = num_tokens + suffix_cnt;
  const uint32_t heads = dim / kHeadDim;
  const bool is_video = (proj_out == 3072u);
  const uint32_t n_rope_dims = is_video ? 3u : 2u;
  const uint32_t rope_dim = is_video ? 48u : 32u; // dim_head * (0.75 video / 0.5 image)
  const uint32_t rope_pairs = rope_dim / 2u;
  const uint32_t pairs_per_axis = rope_pairs / n_rope_dims; // 8 pairs per axis

  const int dev_id = gpu_index >= 0 ? gpu_index : 0;
  if (cached_gpu_ != -1 && cached_gpu_ != dev_id) {
    release_cache();
  }
  if (cudaSetDevice(dev_id) != cudaSuccess) {
    error = "h3_vae_cuda_set_device_failed";
    return false;
  }
  cached_gpu_ = dev_id;
  constexpr size_t kVramHeadroomBytes = 1024ULL * 1024ULL * 1024ULL;
  auto cached_upload_f16 = [&](const std::string& key, const H3VaeTensorView& tv,
                               DevBuf& scratch, std::vector<uint16_t>& buf, const uint16_t*& out_ptr) -> bool {
    const auto cit = dev_cache_.find(key);
    if (cit != dev_cache_.end()) {
      out_ptr = static_cast<const uint16_t*>(cit->second);
      return true;
    }
    if (!loader_.read_tensor_f16(tv, buf, error)) return false;
    const size_t bytes = buf.size() * sizeof(uint16_t);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > kVramHeadroomBytes && bytes < free_b - kVramHeadroomBytes) {
      void* p = nullptr;
      if (cudaMalloc(&p, bytes) == cudaSuccess) {
        if (cudaMemcpy(p, buf.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
          dev_cache_[key] = p;
          out_ptr = static_cast<const uint16_t*>(p);
          return true;
        }
        cudaFree(p);
      }
    }
    if (!scratch.upload(buf.data(), bytes, error)) return false;
    out_ptr = scratch.as<uint16_t>();
    return true;
  };

  std::vector<uint16_t> pq_w, pq_b, xe_w, xe_b, reg_h, no_w, no_b, po_w, po_b;
  if (!loader_.read_tensor_f16(loader_.post_quant_w(), pq_w, error) ||
      !loader_.read_tensor_f16(loader_.post_quant_b(), pq_b, error) ||
      !loader_.read_tensor_f16(loader_.x_embed_w(), xe_w, error) ||
      !loader_.read_tensor_f16(loader_.x_embed_b(), xe_b, error) ||
      !loader_.read_tensor_f16(loader_.reg_tokens(), reg_h, error) ||
      !loader_.read_tensor_f16(loader_.norm_out_w(), no_w, error) ||
      !loader_.read_tensor_f16(loader_.norm_out_b(), no_b, error) ||
      !loader_.read_tensor_f16(loader_.proj_out_w(), po_w, error) ||
      !loader_.read_tensor_f16(loader_.proj_out_b(), po_b, error)) {
    return false;
  }
  if (reg_h.size() != static_cast<size_t>(reg_cnt) * dim) {
    error = "h3_vae_reg_tokens_size_mismatch";
    return false;
  }

  DevBuf d_lat, d_pq_w, d_pq_b, d_pq_out, d_xe_w, d_xe_b, d_x, d_norm, d_qkv, d_attn_out;
  if (!d_lat.upload(latents_f32, static_cast<size_t>(num_tokens) * in_ch * sizeof(float), error) ||
      !d_pq_w.upload(pq_w.data(), pq_w.size() * sizeof(uint16_t), error) ||
      !d_pq_b.upload(pq_b.data(), pq_b.size() * sizeof(uint16_t), error) ||
      !d_pq_out.alloc(static_cast<size_t>(num_tokens) * in_ch * sizeof(float), error) ||
      !d_xe_w.upload(xe_w.data(), xe_w.size() * sizeof(uint16_t), error) ||
      !d_xe_b.upload(xe_b.data(), xe_b.size() * sizeof(uint16_t), error) ||
      !d_x.alloc(static_cast<size_t>(seq_len) * dim * sizeof(float), error) ||
      !d_norm.alloc(static_cast<size_t>(seq_len) * dim * sizeof(float), error) ||
      !d_qkv.alloc(static_cast<size_t>(seq_len) * dim * 3u * sizeof(float), error) ||
      !d_attn_out.alloc(static_cast<size_t>(seq_len) * dim * sizeof(float), error)) {
    return false;
  }

  if (kernels::launch_h3_f16_gemm_f32(d_pq_w.as<uint16_t>(), d_pq_b.as<uint16_t>(),
                                      d_lat.as<float>(), d_pq_out.as<float>(),
                                      num_tokens, in_ch, in_ch) != 0 ||
      kernels::launch_h3_f16_gemm_f32(d_xe_w.as<uint16_t>(), d_xe_b.as<uint16_t>(),
                                      d_pq_out.as<float>(), d_x.as<float>(),
                                      num_tokens, dim, in_ch) != 0) {
    error = "h3_vae_embed_failed";
    return false;
  }

  // Suffix: register_tokens (4) + 1 zero token.
  std::vector<float> suffix_f32(static_cast<size_t>(suffix_cnt) * dim, 0.0f);
  for (size_t i = 0; i < static_cast<size_t>(reg_cnt) * dim; ++i) suffix_f32[i] = f16_to_f32(reg_h[i]);
  if (cudaMemcpy(d_x.as<float>() + static_cast<size_t>(num_tokens) * dim,
                 suffix_f32.data(), suffix_f32.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
    error = "h3_vae_suffix_copy_failed";
    return false;
  }

  // Normalized coordinates in [-1, 1] per create_token_ids(), suffix rows remain 0 (no rotation).
  std::vector<float> coords(static_cast<size_t>(seq_len) * n_rope_dims, 0.0f);
  const uint32_t t_dim = (grid_t > 0u) ? grid_t : 1u;
  uint32_t h_dim = grid_h;
  uint32_t w_dim = grid_w;
  if (h_dim == 0u || w_dim == 0u || static_cast<uint64_t>(t_dim) * h_dim * w_dim != num_tokens) {
    if (num_tokens == 0u || t_dim > num_tokens) {
      error = "h3_vae_invalid_grid";
      return false;
    }
    const uint32_t per_frame = num_tokens / t_dim;
    const uint32_t side = static_cast<uint32_t>(std::round(std::sqrt(static_cast<double>(per_frame))));
    w_dim = (side > 0u && side * side == per_frame) ? side : per_frame;
    if (w_dim == 0u) {
      error = "h3_vae_invalid_grid";
      return false;
    }
    h_dim = per_frame / w_dim;
    if (h_dim == 0u) {
      error = "h3_vae_invalid_grid";
      return false;
    }
  }
  for (uint32_t i = 0; i < num_tokens; ++i) {
    const uint32_t it = i / (h_dim * w_dim);
    const uint32_t rem = i % (h_dim * w_dim);
    const uint32_t iy = rem / w_dim;
    const uint32_t ix = rem % w_dim;
    const float nt = (t_dim > 1u) ? (2.0f * ((static_cast<float>(it) + 0.5f) / static_cast<float>(t_dim)) - 1.0f) : 0.0f;
    const float ny = 2.0f * ((static_cast<float>(iy) + 0.5f) / static_cast<float>(h_dim)) - 1.0f;
    const float nx = 2.0f * ((static_cast<float>(ix) + 0.5f) / static_cast<float>(w_dim)) - 1.0f;
    if (is_video) {
      coords[static_cast<size_t>(i) * 3u + 0u] = nt;
      coords[static_cast<size_t>(i) * 3u + 1u] = ny;
      coords[static_cast<size_t>(i) * 3u + 2u] = nx;
    } else {
      coords[static_cast<size_t>(i) * 2u + 0u] = ny;
      coords[static_cast<size_t>(i) * 2u + 1u] = nx;
    }
  }

  // Exact RotaryEmbeddingND: base=100.0, angle_scale=2*pi, split-half over first rope_dim dims.
  std::vector<float> inv_freq(pairs_per_axis);
  for (uint32_t p = 0; p < pairs_per_axis; ++p) {
    const float exp_v = static_cast<float>(2u * n_rope_dims * p) / static_cast<float>(rope_dim);
    inv_freq[p] = 1.0f / std::pow(100.0f, exp_v);
  }
  auto apply_vae_rope_split_half = [&](std::vector<float>& vec) {
    for (uint32_t t = 0; t < seq_len; ++t) {
      for (uint32_t h = 0; h < heads; ++h) {
        float* ptr = vec.data() + (static_cast<size_t>(t) * heads + h) * kHeadDim;
        for (uint32_t p = 0; p < rope_pairs; ++p) {
          const uint32_t axis = p / pairs_per_axis;
          const uint32_t k = p % pairs_per_axis;
          const float ang = (2.0f * kPi) * coords[static_cast<size_t>(t) * n_rope_dims + axis] * inv_freq[k];
          const float c = std::cos(ang);
          const float s = std::sin(ang);
          const float x0 = ptr[p];
          const float x1 = ptr[p + rope_pairs];
          ptr[p] = x0 * c - x1 * s;
          ptr[p + rope_pairs] = x0 * s + x1 * c;
        }
      }
    }
  };

  const float sdpa_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  DevBuf d_q, d_k, d_v, d_ff1, d_ff_act, d_gate, d_up;
  if (!d_q.alloc(static_cast<size_t>(seq_len) * dim * sizeof(float), error) ||
      !d_k.alloc(static_cast<size_t>(seq_len) * dim * sizeof(float), error) ||
      !d_v.alloc(static_cast<size_t>(seq_len) * dim * sizeof(float), error)) {
    return false;
  }

  const auto& blocks = loader_.blocks();
  std::vector<uint16_t> w_buf;
  std::vector<float> qkv_host(static_cast<size_t>(seq_len) * dim * 3u);
  std::vector<float> q_host(static_cast<size_t>(seq_len) * dim);
  std::vector<float> k_host(static_cast<size_t>(seq_len) * dim);
  std::vector<float> v_host(static_cast<size_t>(seq_len) * dim);
  std::vector<float> ff1_h, gate_h, up_h;
  uint32_t alloc_ff_double = 0;

  for (size_t bi = 0; bi < blocks.size(); ++bi) {
    const auto& blk = blocks[bi];
    const uint32_t ff_double = blk.w1_w.rows;
    if (ff_double == 0u || (ff_double % 2u) != 0u) {
      error = "h3_vae_invalid_ff_dim:" + std::to_string(bi);
      return false;
    }
    const uint32_t ff_mid = ff_double / 2u;
    if (ff_double > alloc_ff_double) {
      if (!d_ff1.alloc(static_cast<size_t>(seq_len) * ff_double * sizeof(float), error) ||
          !d_ff_act.alloc(static_cast<size_t>(seq_len) * ff_mid * sizeof(float), error) ||
          !d_gate.alloc(static_cast<size_t>(seq_len) * ff_mid * sizeof(float), error) ||
          !d_up.alloc(static_cast<size_t>(seq_len) * ff_mid * sizeof(float), error)) {
        return false;
      }
      ff1_h.resize(static_cast<size_t>(seq_len) * ff_double);
      gate_h.resize(static_cast<size_t>(seq_len) * ff_mid);
      up_h.resize(static_cast<size_t>(seq_len) * ff_mid);
      alloc_ff_double = ff_double;
    }

    DevBuf dn1, dn2, ds1, ds2, dqw, dqb, dow, dob, dw1, db1, dw2, db2;
    const uint16_t *pn1 = nullptr, *pn2 = nullptr, *ps1 = nullptr, *ps2 = nullptr;
    const uint16_t *pqw = nullptr, *pqb = nullptr, *pow = nullptr, *pob = nullptr;
    const uint16_t *pw1 = nullptr, *pb1 = nullptr, *pw2 = nullptr, *pb2 = nullptr;
    const std::string bp = "b" + std::to_string(bi) + ".";
    if (!cached_upload_f16(bp + "n1", blk.norm1_w, dn1, w_buf, pn1) ||
        !cached_upload_f16(bp + "n2", blk.norm2_w, dn2, w_buf, pn2) ||
        !cached_upload_f16(bp + "s1", blk.scale1, ds1, w_buf, ps1) ||
        !cached_upload_f16(bp + "s2", blk.scale2, ds2, w_buf, ps2) ||
        !cached_upload_f16(bp + "qw", blk.qkv_w, dqw, w_buf, pqw) ||
        !cached_upload_f16(bp + "qb", blk.qkv_b, dqb, w_buf, pqb) ||
        !cached_upload_f16(bp + "ow", blk.out_w, dow, w_buf, pow) ||
        !cached_upload_f16(bp + "ob", blk.out_b, dob, w_buf, pob) ||
        !cached_upload_f16(bp + "w1", blk.w1_w, dw1, w_buf, pw1) ||
        !cached_upload_f16(bp + "b1", blk.w1_b, db1, w_buf, pb1) ||
        !cached_upload_f16(bp + "w2", blk.w2_w, dw2, w_buf, pw2) ||
        !cached_upload_f16(bp + "b2", blk.w2_b, db2, w_buf, pb2)) {
      return false;
    }

    if (kernels::launch_h3_rmsnorm_f16_f32(d_x.as<float>(), pn1, d_norm.as<float>(), seq_len, dim, kEps) != 0 ||
        kernels::launch_h3_f16_gemm_f32(pqw, pqb, d_norm.as<float>(), d_qkv.as<float>(), seq_len, dim * 3u, dim) != 0 ||
        cudaMemcpy(qkv_host.data(), d_qkv.ptr, qkv_host.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
      error = "h3_vae_block_qkv_failed:" + std::to_string(bi);
      return false;
    }
    // Exact ViT3DDecoder spec (minimax_vae.py:320-321):
    // qkv is [seq_len, heads, 3 * dim_head] -> per-head Q, K, V chunks.
    for (uint32_t t = 0; t < seq_len; ++t) {
      const float* row = qkv_host.data() + static_cast<size_t>(t) * dim * 3u;
      for (uint32_t h = 0; h < heads; ++h) {
        const float* hsrc = row + static_cast<size_t>(h) * (3u * kHeadDim);
        const size_t hdst = static_cast<size_t>(t) * dim + static_cast<size_t>(h) * kHeadDim;
        std::memcpy(q_host.data() + hdst, hsrc, kHeadDim * sizeof(float));
        std::memcpy(k_host.data() + hdst, hsrc + kHeadDim, kHeadDim * sizeof(float));
        std::memcpy(v_host.data() + hdst, hsrc + 2u * kHeadDim, kHeadDim * sizeof(float));
      }
    }
    // Parameter-free per-head QK-RMSNorm followed by partial split-half ND RoPE.
    rmsnorm_no_affine(q_host.data(), seq_len * heads, kHeadDim, kEps);
    rmsnorm_no_affine(k_host.data(), seq_len * heads, kHeadDim, kEps);
    apply_vae_rope_split_half(q_host);
    apply_vae_rope_split_half(k_host);

    if (cudaMemcpy(d_q.ptr, q_host.data(), q_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_k.ptr, k_host.data(), k_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_v.ptr, v_host.data(), v_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        kernels::launch_sdpa_noncausal_f32(d_q.as<float>(), d_k.as<float>(), d_v.as<float>(), d_norm.as<float>(),
                                           seq_len, heads, kHeadDim, sdpa_scale) != 0 ||
        kernels::launch_h3_f16_gemm_f32(pow, pob, d_norm.as<float>(), d_attn_out.as<float>(), seq_len, dim, dim) != 0 ||
        kernels::launch_h3_residual_scale_add_f16_f32(d_x.as<float>(), d_attn_out.as<float>(), ps1, d_x.as<float>(), seq_len, dim) != 0) {
      error = "h3_vae_block_attn_failed:" + std::to_string(bi);
      return false;
    }

    const size_t ff1_bytes = static_cast<size_t>(seq_len) * ff_double * sizeof(float);
    const size_t half_bytes = static_cast<size_t>(seq_len) * ff_mid * sizeof(float);
    if (kernels::launch_h3_rmsnorm_f16_f32(d_x.as<float>(), pn2, d_norm.as<float>(), seq_len, dim, kEps) != 0 ||
        kernels::launch_h3_f16_gemm_f32(pw1, pb1, d_norm.as<float>(), d_ff1.as<float>(), seq_len, ff_double, dim) != 0 ||
        cudaMemcpy(ff1_h.data(), d_ff1.ptr, ff1_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
      error = "h3_vae_block_ff1_failed:" + std::to_string(bi);
      return false;
    }
    for (uint32_t t = 0; t < seq_len; ++t) {
      const float* row = ff1_h.data() + static_cast<size_t>(t) * ff_double;
      std::memcpy(gate_h.data() + static_cast<size_t>(t) * ff_mid, row, ff_mid * sizeof(float));
      std::memcpy(up_h.data() + static_cast<size_t>(t) * ff_mid, row + ff_mid, ff_mid * sizeof(float));
    }
    if (cudaMemcpy(d_gate.ptr, gate_h.data(), half_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_up.ptr, up_h.data(), half_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        kernels::launch_swiglu_fused_f32(d_gate.as<float>(), d_up.as<float>(), d_ff_act.as<float>(),
                                         static_cast<uint64_t>(seq_len) * ff_mid) != 0 ||
        kernels::launch_h3_f16_gemm_f32(pw2, pb2, d_ff_act.as<float>(), d_attn_out.as<float>(), seq_len, dim, ff_mid) != 0 ||
        kernels::launch_h3_residual_scale_add_f16_f32(d_x.as<float>(), d_attn_out.as<float>(), ps2, d_x.as<float>(), seq_len, dim) != 0) {
      error = "h3_vae_block_ff2_failed:" + std::to_string(bi);
      return false;
    }
  }

  DevBuf d_no_w, d_no_b, d_po_w, d_po_b, d_out;
  if (!d_no_w.upload(no_w.data(), no_w.size() * sizeof(uint16_t), error) ||
      !d_no_b.upload(no_b.data(), no_b.size() * sizeof(uint16_t), error) ||
      !d_po_w.upload(po_w.data(), po_w.size() * sizeof(uint16_t), error) ||
      !d_po_b.upload(po_b.data(), po_b.size() * sizeof(uint16_t), error) ||
      !d_out.alloc(static_cast<size_t>(num_tokens) * proj_out * sizeof(float), error) ||
      kernels::launch_h3_layernorm_f16_f32(d_x.as<float>(),
                                           d_no_w.as<uint16_t>(), d_no_b.as<uint16_t>(),
                                           d_norm.as<float>(), num_tokens, dim, kEps) != 0 ||
      kernels::launch_h3_f16_gemm_f32(d_po_w.as<uint16_t>(), d_po_b.as<uint16_t>(),
                                      d_norm.as<float>(), d_out.as<float>(),
                                      num_tokens, proj_out, dim) != 0) {
    error = "h3_vae_proj_out_failed";
    return false;
  }

  out_patches.resize(static_cast<size_t>(num_tokens) * proj_out);
  if (cudaMemcpy(out_patches.data(), d_out.ptr, out_patches.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
    error = "h3_vae_out_d2h_failed";
    return false;
  }
  return true;
#endif
}

} // namespace felsic::video
