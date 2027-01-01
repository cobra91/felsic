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
  for (int i = 0; i < warmup; ++i) {
    if (fn() != 0) return -1.0f;
  }
  if (cudaDeviceSynchronize() != cudaSuccess) return -1.0f;
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    return -1.0f;
  }
  std::vector<float> times;
  times.reserve(iters);
  bool ok = true;
  for (int i = 0; i < iters; ++i) {
    if (cudaEventRecord(e0) != cudaSuccess || fn() != 0 ||
        cudaEventRecord(e1) != cudaSuccess || cudaEventSynchronize(e1) != cudaSuccess) {
      ok = false;
      break;
    }
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess) {
      ok = false;
      break;
    }
    times.push_back(ms);
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  if (!ok || times.empty()) return -1.0f;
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
      return felsic::kernels::launch_vae_group_norm_f32(dx.ptr, dg.ptr, db.ptr, dy.ptr, C, H, W, G);
    });
    if (ms <= 0.0f) return false;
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
      return felsic::kernels::launch_vae_conv2d_3x3_pad1_f32(dx.ptr, dw.ptr, db.ptr, dy.ptr, IC, OC, H, W);
    });
    if (ms <= 0.0f) return false;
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

  // 8b. Mid-attention Tensor Core parity (C=128/256/512, odd hw tails + d_out==d_q in-place!)
  {
    auto test_mid_tc = [&](uint32_t C, uint32_t HW, bool inplace_q, float& ma_out) -> bool {
      const size_t n = static_cast<size_t>(C) * HW;
      std::vector<float> hq(n), hk(n), hv(n), href(n, 0.0f), hout(n);
      for (auto& v : hq) v = dist(rng);
      for (auto& v : hk) v = dist(rng);
      for (auto& v : hv) v = dist(rng);
      const float scale = 1.0f / std::sqrt(static_cast<float>(C));
      for (uint32_t qi = 0; qi < HW; ++qi) {
        std::vector<double> scores(HW, 0.0);
        double m = -1e30;
        for (uint32_t kj = 0; kj < HW; ++kj) {
          double dot = 0.0;
          for (uint32_t c = 0; c < C; ++c) {
            dot += static_cast<double>(hq[static_cast<size_t>(c) * HW + qi]) *
                   static_cast<double>(hk[static_cast<size_t>(c) * HW + kj]);
          }
          scores[kj] = dot * static_cast<double>(scale);
          m = std::max(m, scores[kj]);
        }
        double denom = 0.0;
        for (uint32_t kj = 0; kj < HW; ++kj) {
          scores[kj] = std::exp(scores[kj] - m);
          denom += scores[kj];
        }
        for (uint32_t c = 0; c < C; ++c) {
          double acc = 0.0;
          for (uint32_t kj = 0; kj < HW; ++kj) {
            acc += scores[kj] * static_cast<double>(hv[static_cast<size_t>(c) * HW + kj]);
          }
          href[static_cast<size_t>(c) * HW + qi] = static_cast<float>(acc / denom);
        }
      }
      CudaBuf<float> dq, dk, dv, dout;
      if (!dq.upload(hq) || !dk.upload(hk) || !dv.upload(hv) || (!inplace_q && !dout.alloc(n))) return false;
      float* out_ptr = inplace_q ? dq.ptr : dout.ptr;
      if (felsic::kernels::launch_vae_mid_attn_sdpa_f32(dq.ptr, dk.ptr, dv.ptr, out_ptr, C, HW) != 0) return false;
      if (cudaDeviceSynchronize() != cudaSuccess) return false;
      if (cudaMemcpy(hout.data(), out_ptr, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
      return check_allclose(hout, href, 1e-5f, 1e-5f, ma_out);
    };

    float ma512 = 0.f, ma256 = 0.f, ma128 = 0.f, ma_ip = 0.f;
    float ma16 = 0.f, ma48 = 0.f, ma64 = 0.f;
    const bool ok = test_mid_tc(512, 49, false, ma512) &&
                    test_mid_tc(256, 37, false, ma256) &&
                    test_mid_tc(128, 37, false, ma128) &&
                    test_mid_tc(512, 49, true, ma_ip) &&
                    test_mid_tc(128, 16, false, ma16) &&   // hw==16 threshold + kv_vec4=true
                    test_mid_tc(256, 48, false, ma48) &&   // kv_vec4=true + valid_kp4 tail masking!
                    test_mid_tc(512, 64, true, ma64);      // kv_vec4=true multi-tile + in-place d_out==d_q!
    std::cout << "  [VAE MidAttn TC 128..512] max_abs=" << std::scientific << std::setprecision(2)
              << std::max({ma512, ma256, ma128, ma_ip, ma16, ma48, ma64}) << " -> " << (ok ? "PASS" : "FAIL") << "\n";
    if (!ok) return false;
  }

  // 8c. GroupNorm vec4 + threads=1024 + batch-16 multi-iter else merge + Pass 1/2 tails + in-place d_x==d_y!
  {
    auto test_gn_case = [&](uint32_t C, uint32_t H, uint32_t W, uint32_t G, bool inplace, float& ma_out) -> bool {
      const size_t n = static_cast<size_t>(C) * H * W;
      std::vector<float> hx(n), hg(C), hb(C), href(n), hout(n);
      for (auto& v : hx) v = 1000.0f + dist(rng);
      // Corner pixel spike at 0.0f for every group (exposes single-anchor cancellation!).
      for (uint32_t g = 0; g < G; ++g) hx[static_cast<size_t>(g * (C / G)) * H * W] = 0.0f;
      for (auto& v : hg) v = 0.5f + 0.3f * dist(rng);
      for (auto& v : hb) v = 0.2f * dist(rng);
      felsic::image::group_norm_f32(hx.data(), hg.data(), hb.data(), href.data(), C, H, W, G);

      CudaBuf<float> dx, dg, db, dy;
      if (!dx.upload(hx) || !dg.upload(hg) || !db.upload(hb) || (!inplace && !dy.alloc(n))) return false;
      float* out_ptr = inplace ? dx.ptr : dy.ptr;
      if (felsic::kernels::launch_vae_group_norm_f32(dx.ptr, dg.ptr, db.ptr, out_ptr, C, H, W, G) != 0) return false;
      if (cudaDeviceSynchronize() != cudaSuccess) return false;
      if (cudaMemcpy(hout.data(), out_ptr, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
      return check_allclose(hout, href, 1e-4f, 1e-4f, ma_out);
    };
    float ma1 = 0.f, ma2 = 0.f, ma3 = 0.f;
    // (64,32,32,4): group_elems=16384; (16,64,84,2): hw4=1344>1024, group_elems4=10752 -> hits batch-16 else merge,
    // Pass 1 VEC4 tail (10752 % 4096 != 0), AND Pass 2 2x-unroll + tail, both out-of-place and in-place d_x==d_y!
    const bool ok = test_gn_case(64, 32, 32, 4, false, ma1) &&
                    test_gn_case(16, 64, 84, 2, false, ma2) &&
                    test_gn_case(16, 64, 84, 2, true, ma3);
    std::cout << "  [VAE GrpNorm 1024th/sp ] max_abs=" << std::scientific << std::setprecision(2)
              << std::max({ma1, ma2, ma3}) << " -> " << (ok ? "PASS" : "FAIL") << "\n";
    if (!ok) return false;
  }

  // 8d. Conv3x3 (IC=5, OC=67, k_total=45%32!=0, bias=nullptr) & Conv1x1 (IC=69, OC=67, bias=nullptr) odd TC parity
  {
    constexpr uint32_t IC3 = 5, OC3 = 67, H3 = 9, W3 = 7;
    std::vector<float> hx3(IC3 * H3 * W3), hw3(OC3 * IC3 * 9), href3(OC3 * H3 * W3), hout3(OC3 * H3 * W3);
    for (auto& v : hx3) v = dist(rng);
    for (auto& v : hw3) v = 0.05f * dist(rng);
    felsic::image::conv2d_3x3_pad1_f32(hx3.data(), hw3.data(), nullptr, href3.data(), IC3, OC3, H3, W3);
    CudaBuf<float> dx3, dw3, dy3;
    if (!dx3.upload(hx3) || !dw3.upload(hw3) || !dy3.alloc(hout3.size())) return false;
    if (felsic::kernels::launch_vae_conv2d_3x3_pad1_f32(dx3.ptr, dw3.ptr, nullptr, dy3.ptr, IC3, OC3, H3, W3) != 0) return false;
    if (cudaDeviceSynchronize() != cudaSuccess || !dy3.download(hout3)) return false;
    float ma3 = 0.0f;
    const bool ok3 = check_allclose(hout3, href3, 1e-2f, 1e-2f, ma3);

    constexpr uint32_t IC1 = 69, OC1 = 67, H1 = 9, W1 = 7;
    const size_t hw1 = H1 * W1;
    std::vector<float> hx1(IC1 * hw1), hw1_m(OC1 * IC1), href1(OC1 * hw1, 0.f), hout1(OC1 * hw1);
    for (auto& v : hx1) v = dist(rng);
    for (auto& v : hw1_m) v = 0.05f * dist(rng);
    for (uint32_t oc = 0; oc < OC1; ++oc) {
      for (size_t p = 0; p < hw1; ++p) {
        double acc = 0.0;
        for (uint32_t ic = 0; ic < IC1; ++ic) acc += static_cast<double>(hx1[ic * hw1 + p]) * hw1_m[oc * IC1 + ic];
        href1[oc * hw1 + p] = static_cast<float>(acc);
      }
    }
    CudaBuf<float> dx1, dw1, dy1;
    if (!dx1.upload(hx1) || !dw1.upload(hw1_m) || !dy1.alloc(hout1.size())) return false;
    if (felsic::kernels::launch_vae_conv2d_1x1_f32(dx1.ptr, dw1.ptr, nullptr, dy1.ptr, IC1, OC1, H1, W1) != 0) return false;
    if (cudaDeviceSynchronize() != cudaSuccess || !dy1.download(hout1)) return false;
    float ma1 = 0.0f;
    const bool ok1 = check_allclose(hout1, href1, 1.5e-2f, 1.5e-2f, ma1);

    std::cout << "  [VAE Conv odd/nobias  ] 3x3=" << std::scientific << std::setprecision(2) << ma3
              << " 1x1=" << ma1 << " -> " << ((ok3 && ok1) ? "PASS" : "FAIL") << "\n";
    if (!ok3 || !ok1) return false;
  }

  // 9. Realistic Flux.2 VAE throughput benchmarks (512x512 decoder feature maps)
  {
    std::cout << "\n  --- Sustained Flux.2 VAE Benchmarks ---\n";
    // 9a. Conv2D 3x3: 256 -> 256 @ 128x128
    {
      constexpr uint32_t IC = 256, OC = 256, H = 128, W = 128;
      CudaBuf<float> dx, dw, db, dy;
      if (!dx.alloc(static_cast<size_t>(IC) * H * W) ||
          !dw.alloc(static_cast<size_t>(OC) * IC * 9) ||
          !db.alloc(OC) ||
          !dy.alloc(static_cast<size_t>(OC) * H * W)) return false;
      if (cudaMemset(dx.ptr, 0, static_cast<size_t>(IC) * H * W * sizeof(float)) != cudaSuccess ||
          cudaMemset(dw.ptr, 0, static_cast<size_t>(OC) * IC * 9 * sizeof(float)) != cudaSuccess ||
          cudaMemset(db.ptr, 0, OC * sizeof(float)) != cudaSuccess) return false;
      const float ms = measure_median_ms([&] {
        return felsic::kernels::launch_vae_conv2d_3x3_pad1_f32(dx.ptr, dw.ptr, db.ptr, dy.ptr, IC, OC, H, W);
      }, 5, 30);
      if (ms <= 0.0f) return false;
      const double flops = 2.0 * static_cast<double>(H) * W * OC * IC * 9.0;
      std::cout << "  [BENCH VAE Conv3x3 256->256 @128] median=" << std::fixed << std::setprecision(4) << ms
                << " ms | " << std::setprecision(2) << ((flops / (ms * 1e-3)) / 1e12) << " TFLOPS\n";
    }
    // 9b. Conv2D 3x3: 128 -> 128 @ 256x256
    {
      constexpr uint32_t IC = 128, OC = 128, H = 256, W = 256;
      CudaBuf<float> dx, dw, db, dy;
      if (!dx.alloc(static_cast<size_t>(IC) * H * W) ||
          !dw.alloc(static_cast<size_t>(OC) * IC * 9) ||
          !db.alloc(OC) ||
          !dy.alloc(static_cast<size_t>(OC) * H * W)) return false;
      if (cudaMemset(dx.ptr, 0, static_cast<size_t>(IC) * H * W * sizeof(float)) != cudaSuccess ||
          cudaMemset(dw.ptr, 0, static_cast<size_t>(OC) * IC * 9 * sizeof(float)) != cudaSuccess ||
          cudaMemset(db.ptr, 0, OC * sizeof(float)) != cudaSuccess) return false;
      const float ms = measure_median_ms([&] {
        return felsic::kernels::launch_vae_conv2d_3x3_pad1_f32(dx.ptr, dw.ptr, db.ptr, dy.ptr, IC, OC, H, W);
      }, 5, 30);
      if (ms <= 0.0f) return false;
      const double flops = 2.0 * static_cast<double>(H) * W * OC * IC * 9.0;
      std::cout << "  [BENCH VAE Conv3x3 128->128 @256] median=" << std::fixed << std::setprecision(4) << ms
                << " ms | " << std::setprecision(2) << ((flops / (ms * 1e-3)) / 1e12) << " TFLOPS\n";
    }
    // 9c. Conv2D 1x1: 512 -> 256 @ 64x64
    {
      constexpr uint32_t IC = 512, OC = 256, H = 64, W = 64;
      CudaBuf<float> dx, dw, db, dy;
      if (!dx.alloc(static_cast<size_t>(IC) * H * W) ||
          !dw.alloc(static_cast<size_t>(OC) * IC) ||
          !db.alloc(OC) ||
          !dy.alloc(static_cast<size_t>(OC) * H * W)) return false;
      if (cudaMemset(dx.ptr, 0, static_cast<size_t>(IC) * H * W * sizeof(float)) != cudaSuccess ||
          cudaMemset(dw.ptr, 0, static_cast<size_t>(OC) * IC * sizeof(float)) != cudaSuccess ||
          cudaMemset(db.ptr, 0, OC * sizeof(float)) != cudaSuccess) return false;
      const float ms = measure_median_ms([&] {
        return felsic::kernels::launch_vae_conv2d_1x1_f32(dx.ptr, dw.ptr, db.ptr, dy.ptr, IC, OC, H, W);
      }, 5, 50);
      if (ms <= 0.0f) return false;
      const double flops = 2.0 * static_cast<double>(H) * W * OC * IC;
      std::cout << "  [BENCH VAE Conv1x1 512->256 @64 ] median=" << std::fixed << std::setprecision(4) << ms
                << " ms | " << std::setprecision(2) << ((flops / (ms * 1e-3)) / 1e12) << " TFLOPS\n";
    }
    // 9d. GroupNorm: 256 x 128 x 128, G=32
    {
      constexpr uint32_t C = 256, H = 128, W = 128, G = 32;
      const size_t n = static_cast<size_t>(C) * H * W;
      CudaBuf<float> dx, dg, db, dy;
      if (!dx.alloc(n) || !dg.alloc(C) || !db.alloc(C) || !dy.alloc(n)) return false;
      if (cudaMemset(dx.ptr, 0, n * sizeof(float)) != cudaSuccess ||
          cudaMemset(dg.ptr, 0, C * sizeof(float)) != cudaSuccess ||
          cudaMemset(db.ptr, 0, C * sizeof(float)) != cudaSuccess) return false;
      const float ms = measure_median_ms([&] {
        return felsic::kernels::launch_vae_group_norm_f32(dx.ptr, dg.ptr, db.ptr, dy.ptr, C, H, W, G);
      }, 5, 50);
      if (ms <= 0.0f) return false;
      const double bytes = static_cast<double>(2ULL * n + 2ULL * C) * sizeof(float);
      std::cout << "  [BENCH VAE GrpNorm 256x128x128  ] median=" << std::fixed << std::setprecision(4) << ms
                << " ms | " << std::setprecision(1) << ((bytes / (ms * 1e-3)) / 1e9) << " GB/s\n";
    }
    // 9e. MidAttn SDPA: 512 x 1024 (32x32 latent)
    {
      constexpr uint32_t C = 512, HW = 1024;
      const size_t n = static_cast<size_t>(C) * HW;
      CudaBuf<float> dq, dk, dv, dout;
      if (!dq.alloc(n) || !dk.alloc(n) || !dv.alloc(n) || !dout.alloc(n)) return false;
      if (cudaMemset(dq.ptr, 0, n * sizeof(float)) != cudaSuccess ||
          cudaMemset(dk.ptr, 0, n * sizeof(float)) != cudaSuccess ||
          cudaMemset(dv.ptr, 0, n * sizeof(float)) != cudaSuccess) return false;
      const float ms = measure_median_ms([&] {
        return felsic::kernels::launch_vae_mid_attn_sdpa_f32(dq.ptr, dk.ptr, dv.ptr, dout.ptr, C, HW);
      }, 5, 30);
      if (ms <= 0.0f) return false;
      const double flops = 4.0 * static_cast<double>(HW) * HW * C;
      std::cout << "  [BENCH VAE MidAttn 512x1024     ] median=" << std::fixed << std::setprecision(4) << ms
                << " ms | " << std::setprecision(2) << ((flops / (ms * 1e-3)) / 1e12) << " TFLOPS\n";
    }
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
