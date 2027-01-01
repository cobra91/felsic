// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#include "felsic/image/vae_decoder.hpp"

#include "felsic/image/safetensors_reader.hpp"
#include "felsic/image/vae_ops.hpp"

#ifdef FELSIC_KERNELS_CUDA
#include "felsic_kernels/vae_cuda_ops.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <fstream>

namespace felsic::image {

namespace {

void conv1x1_f32(const float* x,
                 const float* w,
                 const float* b,
                 float* y,
                 uint32_t in_c,
                 uint32_t out_c,
                 uint32_t h,
                 uint32_t ww) noexcept {
  const size_t hw = static_cast<size_t>(h) * ww;
  for (uint32_t oc = 0; oc < out_c; ++oc) {
    const float bias = b ? b[oc] : 0.0f;
    for (size_t p = 0; p < hw; ++p) {
      float acc = bias;
      for (uint32_t ic = 0; ic < in_c; ++ic) {
        acc += x[static_cast<size_t>(ic) * hw + p] * w[static_cast<size_t>(oc) * in_c + ic];
      }
      y[static_cast<size_t>(oc) * hw + p] = acc;
    }
  }
}

} // namespace

bool FluxVaeDecoder::load_safetensors(const std::string& path, std::string& error) {
  loaded_ = false;
  index_.clear();
  path_.clear();

  const SafeTensorsSummary sum = inspect_safetensors_header(path);
  if (!sum.ok) {
    error = sum.error;
    return false;
  }

  for (const auto& t : sum.tensors) {
    if (t.name.rfind("decoder.", 0) != 0) continue;
    if (t.dtype != "F32") continue;
    if (t.data_end < t.data_begin) continue;
    index_[t.name] = TensorView{sum.data_offset + t.data_begin, t.data_end - t.data_begin, t.shape};
  }

  if (index_.find("decoder.conv_in.weight") == index_.end() ||
      index_.find("decoder.conv_out.weight") == index_.end() ||
      index_.find("decoder.mid.attn_1.q.weight") == index_.end()) {
    error = "missing_required_decoder_tensors";
    return false;
  }

  path_ = path;
  loaded_ = true;
  return true;
}

bool FluxVaeDecoder::read_tensor_f32(const std::string& name, std::vector<float>& out) const {
  const auto it = index_.find(name);
  if (it == index_.end()) return false;
  const uint64_t bytes = it->second.bytes;
  if ((bytes % sizeof(float)) != 0) return false;
  out.resize(static_cast<size_t>(bytes / sizeof(float)));
  std::ifstream f(path_, std::ios::binary);
  if (!f.is_open()) return false;
  f.seekg(static_cast<std::streamoff>(it->second.file_offset), std::ios::beg);
  f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
  return static_cast<uint64_t>(f.gcount()) == bytes;
}

bool FluxVaeDecoder::decode_to_rgb24(const float* latents,
                                     uint32_t lat_h,
                                     uint32_t lat_w,
                                     std::vector<uint8_t>& out_rgb,
                                     uint32_t& out_h,
                                     uint32_t& out_w,
                                     std::string& error) const {
  if (!loaded_) {
    error = "vae_not_loaded";
    return false;
  }
  if (!latents || lat_h == 0 || lat_w == 0) {
    error = "invalid_latent_args";
    return false;
  }

  constexpr uint32_t kGroups = 32;
  uint32_t h = lat_h;
  uint32_t w = lat_w;
  uint32_t c = 32;

  std::vector<float> cur(static_cast<size_t>(c) * h * w);
  std::copy_n(latents, cur.size(), cur.begin());

  // 1. Optional post_quant_conv (32 -> 32, 1x1)
  if (index_.find("decoder.post_quant_conv.weight") != index_.end()) {
    std::vector<float> pq_w, pq_b;
    if (!read_tensor_f32("decoder.post_quant_conv.weight", pq_w)) {
      error = "read_post_quant_conv_failed";
      return false;
    }
    (void)read_tensor_f32("decoder.post_quant_conv.bias", pq_b);
    std::vector<float> next(cur.size(), 0.0f);
    conv1x1_f32(cur.data(), pq_w.data(), pq_b.empty() ? nullptr : pq_b.data(), next.data(), 32, 32, h, w);
    cur.swap(next);
  }

  // 2. conv_in (32 -> 512, 3x3 pad 1)
  {
    std::vector<float> ci_w, ci_b;
    if (!read_tensor_f32("decoder.conv_in.weight", ci_w)) {
      error = "read_conv_in_failed";
      return false;
    }
    (void)read_tensor_f32("decoder.conv_in.bias", ci_b);
    std::vector<float> next(static_cast<size_t>(512) * h * w, 0.0f);
    conv2d_3x3_pad1_f32(cur.data(), ci_w.data(), ci_b.empty() ? nullptr : ci_b.data(), next.data(), 32, 512, h, w);
    cur.swap(next);
    c = 512;
  }

  auto run_resnet = [&](const std::string& prefix, uint32_t in_c, uint32_t out_c) -> bool {
    std::vector<float> n1g, n1b, c1w, c1b, n2g, n2b, c2w, c2b, sw, sb;
    if (!read_tensor_f32(prefix + ".norm1.weight", n1g) ||
        !read_tensor_f32(prefix + ".norm1.bias", n1b) ||
        !read_tensor_f32(prefix + ".conv1.weight", c1w) ||
        !read_tensor_f32(prefix + ".conv1.bias", c1b) ||
        !read_tensor_f32(prefix + ".norm2.weight", n2g) ||
        !read_tensor_f32(prefix + ".norm2.bias", n2b) ||
        !read_tensor_f32(prefix + ".conv2.weight", c2w) ||
        !read_tensor_f32(prefix + ".conv2.bias", c2b)) {
      error = "read_resnet_failed:" + prefix;
      return false;
    }
    if (in_c != out_c) {
      if (!read_tensor_f32(prefix + ".nin_shortcut.weight", sw)) {
        error = "read_shortcut_failed:" + prefix;
        return false;
      }
      (void)read_tensor_f32(prefix + ".nin_shortcut.bias", sb);
    }
    const size_t max_n = static_cast<size_t>(std::max(in_c, out_c)) * h * w;
    std::vector<float> tmp1(max_n, 0.0f), tmp2(max_n, 0.0f);
    std::vector<float> next(static_cast<size_t>(out_c) * h * w, 0.0f);
    if (vae_resnet_block_f32(cur.data(), in_c, out_c, h, w, kGroups,
                             n1g.data(), n1b.data(), c1w.data(), c1b.data(),
                             n2g.data(), n2b.data(), c2w.data(), c2b.data(),
                             sw.empty() ? nullptr : sw.data(),
                             sb.empty() ? nullptr : sb.data(),
                             tmp1.data(), tmp2.data(), next.data()) != 0) {
      error = "resnet_exec_failed:" + prefix;
      return false;
    }
    cur.swap(next);
    return true;
  };

  // 3. mid.block_1 -> mid.attn_1 -> mid.block_2
  if (!run_resnet("decoder.mid.block_1", 512, 512)) return false;
  {
    std::vector<float> ng, nb, qw, qb, kw, kb, vw, vb, pw, pb;
    if (!read_tensor_f32("decoder.mid.attn_1.norm.weight", ng) ||
        !read_tensor_f32("decoder.mid.attn_1.norm.bias", nb) ||
        !read_tensor_f32("decoder.mid.attn_1.q.weight", qw) ||
        !read_tensor_f32("decoder.mid.attn_1.q.bias", qb) ||
        !read_tensor_f32("decoder.mid.attn_1.k.weight", kw) ||
        !read_tensor_f32("decoder.mid.attn_1.k.bias", kb) ||
        !read_tensor_f32("decoder.mid.attn_1.v.weight", vw) ||
        !read_tensor_f32("decoder.mid.attn_1.v.bias", vb) ||
        !read_tensor_f32("decoder.mid.attn_1.proj_out.weight", pw) ||
        !read_tensor_f32("decoder.mid.attn_1.proj_out.bias", pb)) {
      error = "read_mid_attn_failed";
      return false;
    }
    const size_t n = static_cast<size_t>(512) * h * w;
    std::vector<float> wn(n), wq(n), wk(n), wv(n), next(n);
    if (vae_attention_block_f32(cur.data(), 512, h, w, kGroups,
                                ng.data(), nb.data(), qw.data(), qb.data(),
                                kw.data(), kb.data(), vw.data(), vb.data(),
                                pw.data(), pb.data(), wn.data(), wq.data(), wk.data(), wv.data(),
                                next.data()) != 0) {
      error = "mid_attn_exec_failed";
      return false;
    }
    cur.swap(next);
  }
  if (!run_resnet("decoder.mid.block_2", 512, 512)) return false;

  // 4. up.3 (512->512) -> up.2 (512->512) -> up.1 (512->256) -> up.0 (256->128)
  struct UpStage { int idx; uint32_t out_c; bool upsample; };
  constexpr UpStage kStages[4] = {
      {3, 512, true},
      {2, 512, true},
      {1, 256, true},
      {0, 128, false},
  };

  for (const auto& st : kStages) {
    const std::string base = "decoder.up." + std::to_string(st.idx);
    for (int bi = 0; bi < 3; ++bi) {
      const uint32_t next_c = (bi == 0) ? st.out_c : c;
      if (!run_resnet(base + ".block." + std::to_string(bi), c, next_c)) return false;
      c = next_c;
    }
    if (st.upsample) {
      std::vector<float> up(static_cast<size_t>(c) * (h * 2u) * (w * 2u), 0.0f);
      upsample_nearest_2x_f32(cur.data(), up.data(), c, h, w);
      h *= 2u;
      w *= 2u;
      std::vector<float> uw, ub;
      if (!read_tensor_f32(base + ".upsample.conv.weight", uw)) {
        error = "read_upsample_failed:" + base;
        return false;
      }
      (void)read_tensor_f32(base + ".upsample.conv.bias", ub);
      std::vector<float> conv_out(up.size(), 0.0f);
      conv2d_3x3_pad1_f32(up.data(), uw.data(), ub.empty() ? nullptr : ub.data(), conv_out.data(), c, c, h, w);
      cur.swap(conv_out);
    }
  }

  // 5. norm_out -> SiLU -> conv_out (128 -> 3) -> RGB24
  {
    std::vector<float> ng, nb, cw, cb;
    if (!read_tensor_f32("decoder.norm_out.weight", ng) ||
        !read_tensor_f32("decoder.norm_out.bias", nb) ||
        !read_tensor_f32("decoder.conv_out.weight", cw) ||
        !read_tensor_f32("decoder.conv_out.bias", cb)) {
      error = "read_out_layers_failed";
      return false;
    }
    std::vector<float> normed(cur.size(), 0.0f);
    group_norm_f32(cur.data(), ng.data(), nb.data(), normed.data(), c, h, w, kGroups);
    silu_inplace_f32(normed.data(), normed.size());
    std::vector<float> rgb_f32(static_cast<size_t>(3) * h * w, 0.0f);
    conv2d_3x3_pad1_f32(normed.data(), cw.data(), cb.data(), rgb_f32.data(), c, 3, h, w);

    out_h = h;
    out_w = w;
    out_rgb.resize(static_cast<size_t>(h) * w * 3u);
    chw_f32_to_rgb24(rgb_f32.data(), out_rgb.data(), h, w);
  }
  return true;
}

#ifdef FELSIC_KERNELS_CUDA
namespace {
template <typename T>
struct VaeDevBuf {
  T* ptr = nullptr;
  VaeDevBuf() = default;
  VaeDevBuf(const VaeDevBuf&) = delete;
  VaeDevBuf& operator=(const VaeDevBuf&) = delete;
  ~VaeDevBuf() { if (ptr) cudaFree(ptr); }
  bool alloc(size_t n) {
    if (ptr) { cudaFree(ptr); ptr = nullptr; }
    return cudaMalloc(&ptr, n * sizeof(T)) == cudaSuccess;
  }
  bool upload(const std::vector<T>& src) {
    if (!alloc(src.size())) return false;
    return cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
  }
};
} // namespace

bool FluxVaeDecoder::decode_to_rgb24_cuda(const float* latents,
                                          uint32_t lat_h,
                                          uint32_t lat_w,
                                          std::vector<uint8_t>& out_rgb,
                                          uint32_t& out_h,
                                          uint32_t& out_w,
                                          std::string& error,
                                          int device_index) const {
  if (!loaded_) { error = "vae_not_loaded"; return false; }
  if (!latents || lat_h == 0 || lat_w == 0) { error = "invalid_latent_args"; return false; }
  if (cudaSetDevice(device_index) != cudaSuccess) { error = "cuda_set_device_failed"; return false; }

  constexpr uint32_t kGroups = 32;
  uint32_t h = lat_h, w = lat_w, c = 32;

  std::vector<float> cur_host(static_cast<size_t>(c) * h * w);
  std::copy_n(latents, cur_host.size(), cur_host.begin());
  VaeDevBuf<float> d_cur;
  if (!d_cur.upload(cur_host)) { error = "cuda_upload_latents_failed"; return false; }

  auto upload_opt = [&](const std::string& name, VaeDevBuf<float>& buf) -> const float* {
    std::vector<float> tmp;
    if (!read_tensor_f32(name, tmp) || !buf.upload(tmp)) return nullptr;
    return buf.ptr;
  };

  // 1. post_quant_conv (32->32 1x1)
  if (index_.find("decoder.post_quant_conv.weight") != index_.end()) {
    VaeDevBuf<float> dw, db, d_next;
    const float* pw = upload_opt("decoder.post_quant_conv.weight", dw);
    const float* pb = upload_opt("decoder.post_quant_conv.bias", db);
    if (!pw || !d_next.alloc(static_cast<size_t>(32) * h * w)) { error = "cuda_pq_failed"; return false; }
    if (kernels::launch_vae_conv2d_1x1_f32(d_cur.ptr, pw, pb, d_next.ptr, 32, 32, h, w) != 0) {
      error = "cuda_pq_launch_failed"; return false;
    }
    std::swap(d_cur.ptr, d_next.ptr);
  }

  // 2. conv_in (32->512 3x3)
  {
    VaeDevBuf<float> dw, db, d_next;
    const float* pw = upload_opt("decoder.conv_in.weight", dw);
    const float* pb = upload_opt("decoder.conv_in.bias", db);
    if (!pw || !d_next.alloc(static_cast<size_t>(512) * h * w)) { error = "cuda_conv_in_failed"; return false; }
    if (kernels::launch_vae_conv2d_3x3_pad1_f32(d_cur.ptr, pw, pb, d_next.ptr, 32, 512, h, w) != 0) {
      error = "cuda_conv_in_launch_failed"; return false;
    }
    std::swap(d_cur.ptr, d_next.ptr);
    c = 512;
  }

  auto run_resnet_cuda = [&](const std::string& prefix, uint32_t in_c, uint32_t out_c) -> bool {
    VaeDevBuf<float> n1g, n1b, c1w, c1b, n2g, n2b, c2w, c2b, sw, sb, t1, t2, d_next;
    const float* pn1g = upload_opt(prefix + ".norm1.weight", n1g);
    const float* pn1b = upload_opt(prefix + ".norm1.bias", n1b);
    const float* pc1w = upload_opt(prefix + ".conv1.weight", c1w);
    const float* pc1b = upload_opt(prefix + ".conv1.bias", c1b);
    const float* pn2g = upload_opt(prefix + ".norm2.weight", n2g);
    const float* pn2b = upload_opt(prefix + ".norm2.bias", n2b);
    const float* pc2w = upload_opt(prefix + ".conv2.weight", c2w);
    const float* pc2b = upload_opt(prefix + ".conv2.bias", c2b);
    if (!pn1g || !pn1b || !pc1w || !pn2g || !pn2b || !pc2w) { error = "cuda_resnet_upload:" + prefix; return false; }
    const size_t in_n = static_cast<size_t>(in_c) * h * w;
    const size_t out_n = static_cast<size_t>(out_c) * h * w;
    if (!t1.alloc(std::max(in_n, out_n)) || !t2.alloc(std::max(in_n, out_n)) || !d_next.alloc(out_n)) {
      error = "cuda_resnet_alloc:" + prefix; return false;
    }
    if (kernels::launch_vae_group_norm_f32(d_cur.ptr, pn1g, pn1b, t1.ptr, in_c, h, w, kGroups) != 0) return false;
    if (kernels::launch_vae_silu_inplace_f32(t1.ptr, in_n) != 0) return false;
    if (kernels::launch_vae_conv2d_3x3_pad1_f32(t1.ptr, pc1w, pc1b, t2.ptr, in_c, out_c, h, w) != 0) return false;
    if (kernels::launch_vae_group_norm_f32(t2.ptr, pn2g, pn2b, t1.ptr, out_c, h, w, kGroups) != 0) return false;
    if (kernels::launch_vae_silu_inplace_f32(t1.ptr, out_n) != 0) return false;
    if (kernels::launch_vae_conv2d_3x3_pad1_f32(t1.ptr, pc2w, pc2b, d_next.ptr, out_c, out_c, h, w) != 0) return false;
    if (in_c == out_c) {
      if (kernels::launch_vae_add_inplace_f32(d_next.ptr, d_cur.ptr, out_n) != 0) return false;
    } else {
      const float* psw = upload_opt(prefix + ".nin_shortcut.weight", sw);
      const float* psb = upload_opt(prefix + ".nin_shortcut.bias", sb);
      if (!psw) { error = "cuda_shortcut_upload:" + prefix; return false; }
      if (kernels::launch_vae_conv2d_1x1_f32(d_cur.ptr, psw, psb, t1.ptr, in_c, out_c, h, w) != 0) return false;
      if (kernels::launch_vae_add_inplace_f32(d_next.ptr, t1.ptr, out_n) != 0) return false;
    }
    std::swap(d_cur.ptr, d_next.ptr);
    return true;
  };

  // 3. mid.block_1 -> mid.attn_1 (GPU-resident: GroupNorm + BF16 WMMA 1x1 + online SDPA) -> mid.block_2
  if (!run_resnet_cuda("decoder.mid.block_1", 512, 512)) return false;
  {
    const uint64_t hw64 = static_cast<uint64_t>(h) * w;
    if (hw64 == 0u || hw64 > 65535u) {
      error = "cuda_mid_attn_hw_out_of_range";
      return false;
    }
    const uint32_t hw = static_cast<uint32_t>(hw64);
    const size_t n = static_cast<size_t>(512) * hw;
    VaeDevBuf<float> ng, nb, qw, qb, kw, kb, vw, vb, pw, pb;
    VaeDevBuf<float> d_norm, d_q, d_k, d_v, d_ctx;
    const float* png = upload_opt("decoder.mid.attn_1.norm.weight", ng);
    const float* pnb = upload_opt("decoder.mid.attn_1.norm.bias", nb);
    const float* pqw = upload_opt("decoder.mid.attn_1.q.weight", qw);
    const float* pqb = upload_opt("decoder.mid.attn_1.q.bias", qb);
    const float* pkw = upload_opt("decoder.mid.attn_1.k.weight", kw);
    const float* pkb = upload_opt("decoder.mid.attn_1.k.bias", kb);
    const float* pvw = upload_opt("decoder.mid.attn_1.v.weight", vw);
    const float* pvb = upload_opt("decoder.mid.attn_1.v.bias", vb);
    const float* ppw = upload_opt("decoder.mid.attn_1.proj_out.weight", pw);
    const float* ppb = upload_opt("decoder.mid.attn_1.proj_out.bias", pb);
    if (!png || !pnb || !pqw || !pkw || !pvw || !ppw ||
        !d_norm.alloc(n) || !d_q.alloc(n) || !d_k.alloc(n) || !d_v.alloc(n) || !d_ctx.alloc(n)) {
      error = "cuda_mid_attn_alloc_failed";
      return false;
    }
    if (kernels::launch_vae_group_norm_f32(d_cur.ptr, png, pnb, d_norm.ptr, 512, h, w, kGroups) != 0 ||
        kernels::launch_vae_conv2d_1x1_f32(d_norm.ptr, pqw, pqb, d_q.ptr, 512, 512, h, w) != 0 ||
        kernels::launch_vae_conv2d_1x1_f32(d_norm.ptr, pkw, pkb, d_k.ptr, 512, 512, h, w) != 0 ||
        kernels::launch_vae_conv2d_1x1_f32(d_norm.ptr, pvw, pvb, d_v.ptr, 512, 512, h, w) != 0 ||
        kernels::launch_vae_mid_attn_sdpa_f32(d_q.ptr, d_k.ptr, d_v.ptr, d_ctx.ptr, 512, hw) != 0 ||
        kernels::launch_vae_conv2d_1x1_f32(d_ctx.ptr, ppw, ppb, d_norm.ptr, 512, 512, h, w) != 0 ||
        kernels::launch_vae_add_inplace_f32(d_cur.ptr, d_norm.ptr, n) != 0) {
      error = "cuda_mid_attn_gpu_failed";
      return false;
    }
  }
  if (!run_resnet_cuda("decoder.mid.block_2", 512, 512)) return false;

  // 4. up.3 -> up.2 -> up.1 -> up.0
  struct UpStage { int idx; uint32_t out_c; bool upsample; };
  constexpr UpStage kStages[4] = {{3, 512, true}, {2, 512, true}, {1, 256, true}, {0, 128, false}};
  for (const auto& st : kStages) {
    const std::string base = "decoder.up." + std::to_string(st.idx);
    for (int bi = 0; bi < 3; ++bi) {
      const uint32_t next_c = (bi == 0) ? st.out_c : c;
      if (!run_resnet_cuda(base + ".block." + std::to_string(bi), c, next_c)) return false;
      c = next_c;
    }
    if (st.upsample) {
      VaeDevBuf<float> d_up, dw, db, d_conv;
      const size_t up_n = static_cast<size_t>(c) * (h * 2u) * (w * 2u);
      if (!d_up.alloc(up_n) ||
          kernels::launch_vae_upsample_nearest_2x_f32(d_cur.ptr, d_up.ptr, c, h, w) != 0) {
        error = "cuda_upsample_failed:" + base; return false;
      }
      h *= 2u; w *= 2u;
      const float* pw = upload_opt(base + ".upsample.conv.weight", dw);
      const float* pb = upload_opt(base + ".upsample.conv.bias", db);
      if (!pw || !d_conv.alloc(up_n) ||
          kernels::launch_vae_conv2d_3x3_pad1_f32(d_up.ptr, pw, pb, d_conv.ptr, c, c, h, w) != 0) {
        error = "cuda_upsample_conv_failed:" + base; return false;
      }
      std::swap(d_cur.ptr, d_conv.ptr);
    }
  }

  // 5. norm_out -> SiLU -> conv_out (128->3) -> RGB24
  VaeDevBuf<float> ng, nb, cw, cb, d_norm, d_rgb_f32;
  VaeDevBuf<uint8_t> d_rgb;
  const float* png = upload_opt("decoder.norm_out.weight", ng);
  const float* pnb = upload_opt("decoder.norm_out.bias", nb);
  const float* pcw = upload_opt("decoder.conv_out.weight", cw);
  const float* pcb = upload_opt("decoder.conv_out.bias", cb);
  const size_t n = static_cast<size_t>(c) * h * w;
  const size_t rgb_n = static_cast<size_t>(h) * w * 3u;
  if (!png || !pnb || !pcw || !d_norm.alloc(n) || !d_rgb_f32.alloc(rgb_n) || !d_rgb.alloc(rgb_n)) {
    error = "cuda_out_alloc_failed"; return false;
  }
  if (kernels::launch_vae_group_norm_f32(d_cur.ptr, png, pnb, d_norm.ptr, c, h, w, kGroups) != 0 ||
      kernels::launch_vae_silu_inplace_f32(d_norm.ptr, n) != 0 ||
      kernels::launch_vae_conv2d_3x3_pad1_f32(d_norm.ptr, pcw, pcb, d_rgb_f32.ptr, c, 3, h, w) != 0 ||
      kernels::launch_vae_chw_f32_to_rgb24(d_rgb_f32.ptr, d_rgb.ptr, h, w) != 0 ||
      cudaDeviceSynchronize() != cudaSuccess) {
    error = "cuda_out_launch_failed"; return false;
  }
  out_h = h;
  out_w = w;
  out_rgb.resize(rgb_n);
  if (cudaMemcpy(out_rgb.data(), d_rgb.ptr, rgb_n, cudaMemcpyDeviceToHost) != cudaSuccess) {
    error = "cuda_d2h_rgb_failed"; return false;
  }
  return true;
}
#endif

} // namespace felsic::image
