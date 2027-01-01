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

inline float f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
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

#ifdef FELSIC_KERNELS_CUDA
struct DevBuf {
  void* ptr = nullptr;
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  ~DevBuf() { if (ptr) cudaFree(ptr); }
  bool alloc(size_t bytes, std::string& err) {
    if (bytes == 0) {
      err = "h3_vae_zero_alloc";
      return false;
    }
    if (ptr) { cudaFree(ptr); ptr = nullptr; }
    const cudaError_t st = cudaMalloc(&ptr, bytes);
    if (st != cudaSuccess) {
      err = std::string("h3_vae_cuda_malloc_failed:") + cudaGetErrorString(st);
      return false;
    }
    return true;
  }
  bool upload(const void* src, size_t bytes, std::string& err) {
    if (!alloc(bytes, err)) return false;
    const cudaError_t st = cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice);
    if (st != cudaSuccess) {
      err = std::string("h3_vae_cuda_memcpy_h2d_failed:") + cudaGetErrorString(st);
      return false;
    }
    return true;
  }
  template <typename T>
  T* as() noexcept { return static_cast<T*>(ptr); }
};
#endif

} // namespace

bool H3VaeDecoder::decode_tokens_cuda_f32(const float* latents_f32,
                                          uint32_t num_tokens,
                                          std::vector<float>& out_patches,
                                          std::string& error,
                                          int gpu_index) const {
#ifndef FELSIC_KERNELS_CUDA
  (void)latents_f32; (void)num_tokens; (void)out_patches; (void)gpu_index;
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
  constexpr uint32_t kHeadDim = 128u;
  if (dim == 0u || (dim % kHeadDim) != 0u || in_ch == 0u || proj_out == 0u) {
    error = "h3_vae_unsupported_dims";
    return false;
  }
  if ((loader_.reg_tokens().cols % dim) != 0u) {
    error = "h3_vae_invalid_reg_tokens_dim";
    return false;
  }
  const uint32_t reg_cnt = loader_.reg_tokens().cols / dim;
  const bool has_mask = (loader_.mask_token().bytes == static_cast<uint64_t>(dim) * 2u);
  const uint32_t suffix_cnt = reg_cnt + (has_mask ? 1u : 0u);
  if (suffix_cnt > std::numeric_limits<uint32_t>::max() - num_tokens) {
    error = "h3_vae_seq_len_overflow";
    return false;
  }
  const uint32_t seq_len = num_tokens + suffix_cnt;
  const uint32_t heads = dim / kHeadDim;
  if (cudaSetDevice(gpu_index >= 0 ? gpu_index : 0) != cudaSuccess) {
    error = "h3_vae_cuda_set_device_failed";
    return false;
  }

  // 1. Load header tensors (F16) and run post_quant_conv + x_embedder.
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
                                      num_tokens, in_ch, in_ch) != 0) {
    error = "h3_vae_post_quant_failed";
    return false;
  }

  // Write image/video tokens [0 .. num_tokens), then append register_tokens + mask_token suffix.
  if (kernels::launch_h3_f16_gemm_f32(d_xe_w.as<uint16_t>(), d_xe_b.as<uint16_t>(),
                                      d_pq_out.as<float>(),
                                      d_x.as<float>(),
                                      num_tokens, dim, in_ch) != 0) {
    error = "h3_vae_x_embed_failed";
    return false;
  }
  std::vector<float> suffix_f32(static_cast<size_t>(suffix_cnt) * dim, 0.0f);
  for (size_t i = 0; i < static_cast<size_t>(reg_cnt) * dim; ++i) suffix_f32[i] = f16_to_f32(reg_h[i]);
  if (has_mask) {
    std::vector<uint16_t> mask_h;
    if (!loader_.read_tensor_f16(loader_.mask_token(), mask_h, error)) return false;
    for (size_t i = 0; i < dim; ++i) suffix_f32[static_cast<size_t>(reg_cnt) * dim + i] = f16_to_f32(mask_h[i]);
  }
  if (suffix_cnt > 0u &&
      cudaMemcpy(d_x.as<float>() + static_cast<size_t>(num_tokens) * dim,
                 suffix_f32.data(), suffix_f32.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
    error = "h3_vae_suffix_copy_failed";
    return false;
  }

  // Build 3D RoPE coords for ViT-VAE tokens (suffix register+mask tokens get (0,0,0)).
  std::vector<float> vae_coords(static_cast<size_t>(seq_len) * 3u, 0.0f);
  const uint32_t side = static_cast<uint32_t>(std::round(std::sqrt(static_cast<double>(num_tokens))));
  const uint32_t w_dim = (side > 0u && side * side == num_tokens) ? side : num_tokens;
  for (uint32_t i = 0; i < num_tokens; ++i) {
    vae_coords[static_cast<size_t>(i) * 3u + 1u] = static_cast<float>(i / w_dim);
    vae_coords[static_cast<size_t>(i) * 3u + 2u] = static_cast<float>(i % w_dim);
  }
  constexpr uint32_t kRopeAxisPairs = 21u; // 3 * 42 = 126 dims inside head_dim=128
  std::vector<float> rope_inv(kRopeAxisPairs);
  for (uint32_t p = 0; p < kRopeAxisPairs; ++p) {
    rope_inv[p] = 1.0f / std::pow(10000.0f, static_cast<float>(2u * 3u * p) / static_cast<float>(kHeadDim));
  }
  auto apply_vae_rope_3d = [&](std::vector<float>& vec) {
    for (uint32_t t = 0; t < seq_len; ++t) {
      const float ct = vae_coords[static_cast<size_t>(t) * 3u + 0u];
      const float ch = vae_coords[static_cast<size_t>(t) * 3u + 1u];
      const float cw = vae_coords[static_cast<size_t>(t) * 3u + 2u];
      for (uint32_t h = 0; h < heads; ++h) {
        float* ptr = vec.data() + (static_cast<size_t>(t) * heads + h) * kHeadDim;
        for (uint32_t axis = 0; axis < 3u; ++axis) {
          const float pa = (axis == 0u) ? ct : ((axis == 1u) ? ch : cw);
          const uint32_t base = axis * 42u;
          for (uint32_t p = 0; p < kRopeAxisPairs; ++p) {
            const float ang = pa * rope_inv[p];
            const float c = std::cos(ang);
            const float s = std::sin(ang);
            const float x0 = ptr[base + p * 2u];
            const float x1 = ptr[base + p * 2u + 1u];
            ptr[base + p * 2u] = x0 * c - x1 * s;
            ptr[base + p * 2u + 1u] = x0 * s + x1 * c;
          }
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

  // 2. Run every ViT transformer block (streaming block F16 weights to stay lean on VRAM).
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
    auto load_up = [&](const H3VaeTensorView& tv, DevBuf& dst) -> bool {
      return loader_.read_tensor_f16(tv, w_buf, error) &&
             dst.upload(w_buf.data(), w_buf.size() * sizeof(uint16_t), error);
    };
    if (!load_up(blk.norm1_w, dn1) || !load_up(blk.norm2_w, dn2) ||
        !load_up(blk.scale1, ds1) || !load_up(blk.scale2, ds2) ||
        !load_up(blk.qkv_w, dqw) || !load_up(blk.qkv_b, dqb) ||
        !load_up(blk.out_w, dow) || !load_up(blk.out_b, dob) ||
        !load_up(blk.w1_w, dw1) || !load_up(blk.w1_b, db1) ||
        !load_up(blk.w2_w, dw2) || !load_up(blk.w2_b, db2)) {
      return false;
    }

    // Attention branch
    if (kernels::launch_h3_rmsnorm_f16_f32(d_x.as<float>(), dn1.as<uint16_t>(), d_norm.as<float>(), seq_len, dim) != 0 ||
        kernels::launch_h3_f16_gemm_f32(dqw.as<uint16_t>(), dqb.as<uint16_t>(), d_norm.as<float>(), d_qkv.as<float>(), seq_len, dim * 3u, dim) != 0) {
      error = "h3_vae_block_qkv_failed:" + std::to_string(bi);
      return false;
    }
    if (cudaMemcpy(qkv_host.data(), d_qkv.ptr, qkv_host.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
      error = "h3_vae_qkv_d2h_failed";
      return false;
    }
    for (uint32_t t = 0; t < seq_len; ++t) {
      const float* src = qkv_host.data() + static_cast<size_t>(t) * dim * 3u;
      std::memcpy(q_host.data() + static_cast<size_t>(t) * dim, src, dim * sizeof(float));
      std::memcpy(k_host.data() + static_cast<size_t>(t) * dim, src + dim, dim * sizeof(float));
      std::memcpy(v_host.data() + static_cast<size_t>(t) * dim, src + dim * 2u, dim * sizeof(float));
    }
    apply_vae_rope_3d(q_host);
    apply_vae_rope_3d(k_host);
    if (cudaMemcpy(d_q.ptr, q_host.data(), q_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_k.ptr, k_host.data(), k_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_v.ptr, v_host.data(), v_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        kernels::launch_sdpa_noncausal_f32(d_q.as<float>(), d_k.as<float>(), d_v.as<float>(), d_norm.as<float>(),
                                           seq_len, heads, kHeadDim, sdpa_scale) != 0 ||
        kernels::launch_h3_f16_gemm_f32(dow.as<uint16_t>(), dob.as<uint16_t>(), d_norm.as<float>(), d_attn_out.as<float>(), seq_len, dim, dim) != 0 ||
        kernels::launch_h3_residual_scale_add_f16_f32(d_x.as<float>(), d_attn_out.as<float>(), ds1.as<uint16_t>(), d_x.as<float>(), seq_len, dim) != 0) {
      error = "h3_vae_block_attn_failed:" + std::to_string(bi);
      return false;
    }

    // SwiGLU FFN branch
    const size_t ff1_bytes = static_cast<size_t>(seq_len) * ff_double * sizeof(float);
    const size_t half_bytes = static_cast<size_t>(seq_len) * ff_mid * sizeof(float);
    if (kernels::launch_h3_rmsnorm_f16_f32(d_x.as<float>(), dn2.as<uint16_t>(), d_norm.as<float>(), seq_len, dim) != 0 ||
        kernels::launch_h3_f16_gemm_f32(dw1.as<uint16_t>(), db1.as<uint16_t>(), d_norm.as<float>(), d_ff1.as<float>(), seq_len, ff_double, dim) != 0 ||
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
        kernels::launch_h3_f16_gemm_f32(dw2.as<uint16_t>(), db2.as<uint16_t>(), d_ff_act.as<float>(), d_attn_out.as<float>(), seq_len, dim, ff_mid) != 0 ||
        kernels::launch_h3_residual_scale_add_f16_f32(d_x.as<float>(), d_attn_out.as<float>(), ds2.as<uint16_t>(), d_x.as<float>(), seq_len, dim) != 0) {
      error = "h3_vae_block_ff2_failed:" + std::to_string(bi);
      return false;
    }
  }

  // 3. Final norm_out + proj_out on image/video tokens [0 .. num_tokens) (dropping suffix register+mask tokens).
  DevBuf d_no_w, d_no_b, d_po_w, d_po_b, d_out;
  if (!d_no_w.upload(no_w.data(), no_w.size() * sizeof(uint16_t), error) ||
      !d_no_b.upload(no_b.data(), no_b.size() * sizeof(uint16_t), error) ||
      !d_po_w.upload(po_w.data(), po_w.size() * sizeof(uint16_t), error) ||
      !d_po_b.upload(po_b.data(), po_b.size() * sizeof(uint16_t), error) ||
      !d_out.alloc(static_cast<size_t>(num_tokens) * proj_out * sizeof(float), error) ||
      kernels::launch_h3_layernorm_f16_f32(d_x.as<float>(),
                                           d_no_w.as<uint16_t>(), d_no_b.as<uint16_t>(),
                                           d_norm.as<float>(), num_tokens, dim) != 0 ||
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
