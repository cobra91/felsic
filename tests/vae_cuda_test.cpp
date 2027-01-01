// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic/image/vae_ops.hpp"
#include "felsic_kernels/vae_cuda_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

namespace {

#ifdef FELSIC_KERNELS_CUDA
template <typename T>
struct CudaBuf {
  T* ptr = nullptr;
  CudaBuf() = default;
  CudaBuf(const CudaBuf&) = delete;
  CudaBuf& operator=(const CudaBuf&) = delete;
  ~CudaBuf() {
    if (ptr) cudaFree(ptr);
  }
  bool alloc(size_t n) {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
    }
    return cudaMalloc(&ptr, n * sizeof(T)) == cudaSuccess;
  }
  bool upload(const std::vector<T>& src) {
    if (!alloc(src.size())) return false;
    return cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
  }
  bool download(std::vector<T>& dst) const {
    return cudaMemcpy(dst.data(), ptr, dst.size() * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
  }
};

template <typename Fn>
float measure_median_ms(Fn&& fn, int warmup = 10, int iters = 100) {
  for (int i = 0; i < warmup; ++i) fn();
  cudaDeviceSynchronize();
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  std::vector<float> times;
  times.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    cudaEventRecord(e0);
    fn();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    times.push_back(ms);
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

bool check_allclose(const std::vector<float>& got, const std::vector<float>& ref,
                    float atol, float rtol, float& max_abs) {
  if (got.size() != ref.size()) return false;
  max_abs = 0.0f;
  bool ok = true;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
      ok = false;
      continue;
    }
    const float err = std::fabs(got[i] - ref[i]);
    const float rel = err / std::max(1e-6f, std::fabs(ref[i]));
    max_abs = std::max(max_abs, err);
    if (err > atol && rel > rtol) ok = false;
  }
  return ok;
}

bool test_device(int dev, std::mt19937& rng) {
  if (cudaSetDevice(dev) != cudaSuccess) return false;
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
  std::cout << "=== GPU " << dev << ": " << prop.name << " (sm_" << prop.major << prop.minor << ") ===\n";

  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  // 1. GroupNorm (with non-zero DC mean offset + odd spatial dims 13x11)
  {
    constexpr uint32_t C = 64, H = 13, W = 11, G = 16;
    const size_t n = static_cast<size_t>(C) * H * W;
    std::vector<float> hx(n), hg(C), hb(C), href(n), hout(n);
    for (auto& v : hx) v = 125.0f + dist(rng);
    for (auto& v : hg) v = 0.5f + 0.3f * dist(rng);
    for (auto& v : hb) v = 0.2f * dist(rng);
    felsic::image::group_norm_f32(hx.data(), hg.data(), hb.data(), href.data(), C, H, W, G);

    CudaBuf<float> dx, dg, db, dy;
    if (!dx.upload(hx) || !dg.upload(hg) || !db.upload(hb) || !dy.alloc(n)) return false;
    if (felsic::kernels::launch_vae_group_norm_f32(dx.ptr, dg.ptr, db.ptr, dy.ptr, C, H, W, G) != 0) return false;
    if (cudaDeviceSynchronize() != cudaSuccess || !dy.download(hout)) return false;

    float ma = 0.0f;
    const bool ok = check_allclose(hout, href, 1e-4f, 1e-4f, ma);
    const float ms = measure_median_ms([&] {
      felsic::kernels::launch_vae_group_norm_f32(dx.ptr, dg.ptr, db.ptr, dy.ptr, C, H, W, G);
    });
    std::cout << "  [VAE GroupNorm 64x13x11] max_abs=" << std::scientific << std::setprecision(2) << ma
              << " | median=" << std::fixed << std::setprecision(4) << ms << " ms -> " << (ok ? "PASS" : "FAIL") << "\n";
    if (!ok) return false;
  }

  // 2. Conv2d 3x3 pad 1 (32 -> 64, 17x15 odd dims)
  {
    constexpr uint32_t IC = 32, OC = 64, H = 17, W = 15;
    const size_t xn = static_cast<size_t>(IC) * H * W;
    const size_t wn = static_cast<size_t>(OC) * IC * 9;
    const size_t yn = static_cast<size_t>(OC) * H * W;
    std::vector<float> hx(xn), hw(wn), hb(OC), href(yn), hout(yn);
    for (auto& v : hx) v = dist(rng);
    for (auto& v : hw) v = 0.05f * dist(rng);
    for (auto& v : hb) v = 0.1f * dist(rng);
    felsic::image::conv2d_3x3_pad1_f32(hx.data(), hw.data(), hb.data(), href.data(), IC, OC, H, W);

    CudaBuf<float> dx, dw, db, dy;
    if (!dx.upload(hx) || !dw.upload(hw) || !db.upload(hb) || !dy.alloc(yn)) return false;
    if (felsic::kernels::launch_vae_conv2d_3x3_pad1_f32(dx.ptr, dw.ptr, db.ptr, dy.ptr, IC, OC, H, W) != 0) return false;
    if (cudaDeviceSynchronize() != cudaSuccess || !dy.download(hout)) return false;

    float ma = 0.0f;
    // BF16 WMMA Tensor Core path has 7 mantissa bits (~4e-3 relative precision).
    const bool ok = check_allclose(hout, href, 1e-2f, 1e-2f, ma);
    const float ms = measure_median_ms([&] {
      felsic::kernels::launch_vae_conv2d_3x3_pad1_f32(dx.ptr, dw.ptr, db.ptr, dy.ptr, IC, OC, H, W);
    });
    std::cout << "  [VAE Conv3x3  32->64  ] max_abs=" << std::scientific << std::setprecision(2) << ma
              << " | median=" << std::fixed << std::setprecision(4) << ms << " ms -> " << (ok ? "PASS" : "FAIL") << "\n";
    if (!ok) return false;
  }

  // 3. Upsample 2x nearest (32 x 13 x 11 -> 32 x 26 x 22)
  {
    constexpr uint32_t C = 32, H = 13, W = 11;
    std::vector<float> hx(C * H * W), href(C * H * 2 * W * 2), hout(C * H * 2 * W * 2);
    for (auto& v : hx) v = dist(rng);
    felsic::image::upsample_nearest_2x_f32(hx.data(), href.data(), C, H, W);

    CudaBuf<float> dx, dy;
    if (!dx.upload(hx) || !dy.alloc(href.size())) return false;
    if (felsic::kernels::launch_vae_upsample_nearest_2x_f32(dx.ptr, dy.ptr, C, H, W) != 0) return false;
    if (cudaDeviceSynchronize() != cudaSuccess || !dy.download(hout)) return false;

    float ma = 0.0f;
    const bool ok = check_allclose(hout, href, 0.0f, 0.0f, ma);
    std::cout << "  [VAE Upsample2x       ] max_abs=" << std::scientific << std::setprecision(2) << ma
              << " -> " << (ok ? "PASS" : "FAIL") << "\n";
    if (!ok) return false;
  }

  // 4. CHW f32 -> RGB24 exact parity
  {
    constexpr uint32_t H = 17, W = 19;
    std::vector<float> hx(3 * H * W);
    std::vector<uint8_t> href(H * W * 3), hout(H * W * 3);
    for (auto& v : hx) v = dist(rng);
    felsic::image::chw_f32_to_rgb24(hx.data(), href.data(), H, W);

    CudaBuf<float> dx;
    CudaBuf<uint8_t> dy;
    if (!dx.upload(hx) || !dy.alloc(href.size())) return false;
    if (felsic::kernels::launch_vae_chw_f32_to_rgb24(dx.ptr, dy.ptr, H, W) != 0) return false;
    if (cudaDeviceSynchronize() != cudaSuccess || !dy.download(hout)) return false;

    bool ok = true;
    for (size_t i = 0; i < href.size(); ++i) {
      if (std::abs(static_cast<int>(hout[i]) - static_cast<int>(href[i])) > 1) ok = false;
    }
    std::cout << "  [VAE CHW->RGB24       ] -> " << (ok ? "PASS" : "FAIL") << "\n";
    if (!ok) return false;
  }

  // 5. SiLU in-place parity
  {
    constexpr uint64_t N = 4099; // odd tail
    std::vector<float> hx(N), href(N), hout(N);
    for (auto& v : hx) v = dist(rng);
    href = hx;
    felsic::image::silu_inplace_f32(href.data(), N);

    CudaBuf<float> dx;
    if (!dx.upload(hx)) return false;
    if (felsic::kernels::launch_vae_silu_inplace_f32(dx.ptr, N) != 0) return false;
    if (cudaDeviceSynchronize() != cudaSuccess || !dx.download(hout)) return false;

    float ma = 0.0f;
    const bool ok = check_allclose(hout, href, 1e-5f, 1e-5f, ma);
    std::cout << "  [VAE SiLU in-place    ] max_abs=" << std::scientific << std::setprecision(2) << ma
              << " -> " << (ok ? "PASS" : "FAIL") << "\n";
    if (!ok) return false;
  }

  // 6. Conv2d 1x1 parity (32 -> 48, 13x11 odd dims)
  {
    constexpr uint32_t IC = 32, OC = 48, H = 13, W = 11;
    const size_t hw = static_cast<size_t>(H) * W;
    std::vector<float> hx(IC * hw), hw_mat(static_cast<size_t>(OC) * IC), hb(OC), href(OC * hw, 0.0f), hout(OC * hw);
    for (auto& v : hx) v = dist(rng);
    for (auto& v : hw_mat) v = 0.05f * dist(rng);
    for (auto& v : hb) v = 0.1f * dist(rng);
    for (uint32_t oc = 0; oc < OC; ++oc) {
      for (size_t p = 0; p < hw; ++p) {
        float acc = hb[oc];
        for (uint32_t ic = 0; ic < IC; ++ic) acc += hx[ic * hw + p] * hw_mat[static_cast<size_t>(oc) * IC + ic];
        href[oc * hw + p] = acc;
      }
    }
    CudaBuf<float> dx, dw, db, dy;
    if (!dx.upload(hx) || !dw.upload(hw_mat) || !db.upload(hb) || !dy.alloc(OC * hw)) return false;
    if (felsic::kernels::launch_vae_conv2d_1x1_f32(dx.ptr, dw.ptr, db.ptr, dy.ptr, IC, OC, H, W) != 0) return false;
    if (cudaDeviceSynchronize() != cudaSuccess || !dy.download(hout)) return false;
    float ma = 0.0f;
    // BF16 WMMA Tensor Core path has 7 mantissa bits (~4e-3 relative precision).
    const bool ok = check_allclose(hout, href, 1e-2f, 1e-2f, ma);
    std::cout << "  [VAE Conv1x1  32->48  ] max_abs=" << std::scientific << std::setprecision(2) << ma
              << " -> " << (ok ? "PASS" : "FAIL") << "\n";
    if (!ok) return false;
  }

  // 7. add_inplace parity (odd tail + self-alias dst == src)
  {
    constexpr uint64_t N = 4099;
    std::vector<float> ha(N), hb(N), href(N), hout(N);
    for (auto& v : ha) v = dist(rng);
    for (auto& v : hb) v = dist(rng);
    for (uint64_t i = 0; i < N; ++i) href[i] = ha[i] + hb[i];

    CudaBuf<float> da, db;
    if (!da.upload(ha) || !db.upload(hb)) return false;
    if (felsic::kernels::launch_vae_add_inplace_f32(da.ptr, db.ptr, N) != 0) return false;
    if (cudaDeviceSynchronize() != cudaSuccess || !da.download(hout)) return false;
    float ma = 0.0f;
    bool ok = check_allclose(hout, href, 1e-6f, 1e-6f, ma);

    // Self-alias: da += da
    for (uint64_t i = 0; i < N; ++i) href[i] *= 2.0f;
    if (felsic::kernels::launch_vae_add_inplace_f32(da.ptr, da.ptr, N) != 0) return false;
    if (cudaDeviceSynchronize() != cudaSuccess || !da.download(hout)) return false;
    float ma2 = 0.0f;
    ok = ok && check_allclose(hout, href, 1e-6f, 1e-6f, ma2);
    std::cout << "  [VAE add_inplace+self ] max_abs=" << std::scientific << std::setprecision(2) << std::max(ma, ma2)
              << " -> " << (ok ? "PASS" : "FAIL") << "\n";
    if (!ok) return false;
  }

  // 8. Mid-attention single-head online-softmax SDPA parity (odd hw=17, C=64)
  {
    constexpr uint32_t C = 64, HW = 17;
    const size_t n = static_cast<size_t>(C) * HW;
    std::vector<float> hq(n), hk(n), hv(n), href(n, 0.0f), hout(n);
    for (auto& v : hq) v = dist(rng);
    for (auto& v : hk) v = dist(rng);
    for (auto& v : hv) v = dist(rng);
    const float scale = 1.0f / std::sqrt(static_cast<float>(C));
    for (uint32_t qi = 0; qi < HW; ++qi) {
      std::vector<float> scores(HW, 0.0f);
      float m = -1e30f;
      for (uint32_t kj = 0; kj < HW; ++kj) {
        float dot = 0.0f;
        for (uint32_t c = 0; c < C; ++c) dot += hq[static_cast<size_t>(c) * HW + qi] * hk[static_cast<size_t>(c) * HW + kj];
        scores[kj] = dot * scale;
        m = std::max(m, scores[kj]);
      }
      float denom = 0.0f;
      for (uint32_t kj = 0; kj < HW; ++kj) {
        scores[kj] = std::exp(scores[kj] - m);
        denom += scores[kj];
      }
      for (uint32_t c = 0; c < C; ++c) {
        float acc = 0.0f;
        for (uint32_t kj = 0; kj < HW; ++kj) acc += scores[kj] * hv[static_cast<size_t>(c) * HW + kj];
        href[static_cast<size_t>(c) * HW + qi] = acc / denom;
      }
    }

    CudaBuf<float> dq, dk, dv, dout;
    if (!dq.upload(hq) || !dk.upload(hk) || !dv.upload(hv) || !dout.alloc(n)) return false;
    if (felsic::kernels::launch_vae_mid_attn_sdpa_f32(dq.ptr, dk.ptr, dv.ptr, dout.ptr, C, HW) != 0) return false;
    if (cudaDeviceSynchronize() != cudaSuccess || !dout.download(hout)) return false;

    float ma = 0.0f;
    const bool ok = check_allclose(hout, href, 1e-5f, 1e-5f, ma);
    const bool alias_rejected = (felsic::kernels::launch_vae_mid_attn_sdpa_f32(dq.ptr, dk.ptr, dv.ptr, dk.ptr, C, HW) != 0) &&
                                (felsic::kernels::launch_vae_mid_attn_sdpa_f32(dq.ptr, dk.ptr, dv.ptr, dv.ptr, C, HW) != 0);
    std::cout << "  [VAE MidAttn SDPA     ] max_abs=" << std::scientific << std::setprecision(2) << ma
              << " alias_guard=" << (alias_rejected ? "OK" : "FAIL")
              << " -> " << ((ok && alias_rejected) ? "PASS" : "FAIL") << "\n";
    if (!ok || !alias_rejected) return false;
  }

  return true;
}
#endif

} // namespace

int main() {
#ifndef FELSIC_KERNELS_CUDA
  std::cout << "[SKIP] FELSIC_KERNELS_CUDA not enabled\n";
  return 0;
#else
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    std::cout << "[SKIP] No CUDA devices found\n";
    return 0;
  }
  std::mt19937 rng(2026);
  for (int dev = 0; dev < count; ++dev) {
    if (!test_device(dev, rng)) return 1;
  }
  return 0;
#endif
}
