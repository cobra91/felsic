// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

namespace felsic::omni {

struct P2PStatus {
  bool supported = false;
  bool enabled = false;
  bool native_atomics = false;
  double roundtrip_ms = 0.0;
  const char* reason = "untested";
};

namespace detail {

inline bool p2p_pair_allowed(int dev_a, int dev_b, bool native_atomics) noexcept {
  if (native_atomics) return true;
  cudaDeviceProp pa{}, pb{};
  if (cudaGetDeviceProperties(&pa, dev_a) != cudaSuccess ||
      cudaGetDeviceProperties(&pb, dev_b) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  // Disable non-atomic P2P involving Pascal sm_61+ (known BAR1 DMA stalls/corruption).
  if ((pa.major == 6 && pa.minor >= 1) || (pb.major == 6 && pb.minor >= 1)) {
    return false;
  }
  return true;
}

inline bool p2p_verify_roundtrip(int dev_a, int dev_b, double& out_ms) noexcept {
  constexpr size_t kCount = 1u << 14; // 16384 floats = 64 KiB
  constexpr size_t kBytes = kCount * sizeof(float);
  std::vector<float> h_src(kCount), h_dst(kCount, 0.0f);
  for (size_t i = 0; i < kCount; ++i) {
    h_src[i] = static_cast<float>(i) * 0.25f - 1024.0f;
  }
  float* d_a = nullptr;
  float* d_b = nullptr;
  bool ok = false;
  out_ms = 0.0;

  if (cudaSetDevice(dev_a) == cudaSuccess && cudaMalloc(&d_a, kBytes) == cudaSuccess &&
      cudaSetDevice(dev_b) == cudaSuccess && cudaMalloc(&d_b, kBytes) == cudaSuccess &&
      cudaSetDevice(dev_a) == cudaSuccess &&
      cudaMemcpy(d_a, h_src.data(), kBytes, cudaMemcpyHostToDevice) == cudaSuccess) {
    const auto t0 = std::chrono::steady_clock::now();
    const cudaError_t e1 = cudaMemcpyPeer(d_b, dev_b, d_a, dev_a, kBytes);
    const cudaError_t e2 = (e1 == cudaSuccess) ? cudaMemcpyPeer(d_a, dev_a, d_b, dev_b, kBytes) : e1;
    const auto t1 = std::chrono::steady_clock::now();
    out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (e2 == cudaSuccess &&
        cudaSetDevice(dev_a) == cudaSuccess &&
        cudaMemcpy(h_dst.data(), d_a, kBytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
        std::memcmp(h_src.data(), h_dst.data(), kBytes) == 0 &&
        out_ms <= 2.0) {
      ok = true;
    }
  }
  if (d_a) { cudaSetDevice(dev_a); cudaFree(d_a); }
  if (d_b) { cudaSetDevice(dev_b); cudaFree(d_b); }
  (void)cudaGetLastError();
  cudaSetDevice(dev_a);
  return ok;
}

} // namespace detail

// Negotiates bidirectional PCIe P2P between primary and peer GPUs with empirical 64 KiB round-trip check.
// On failure, disables peer access cleanly and returns supported=false so caller falls back to host staging.
inline P2PStatus negotiate_p2p(int primary_dev, int peer_dev) noexcept {
  P2PStatus st;
  if (primary_dev < 0 || peer_dev < 0 || primary_dev == peer_dev) {
    st.reason = "invalid_device_pair";
    return st;
  }
  int can01 = 0, can10 = 0;
  if (cudaDeviceCanAccessPeer(&can01, primary_dev, peer_dev) != cudaSuccess ||
      cudaDeviceCanAccessPeer(&can10, peer_dev, primary_dev) != cudaSuccess) {
    (void)cudaGetLastError();
    st.reason = "can_access_peer_query_failed";
    return st;
  }
  int nat01 = 0, nat10 = 0;
  (void)cudaDeviceGetP2PAttribute(&nat01, cudaDevP2PAttrNativeAtomicSupported, primary_dev, peer_dev);
  (void)cudaDeviceGetP2PAttribute(&nat10, cudaDevP2PAttrNativeAtomicSupported, peer_dev, primary_dev);
  (void)cudaGetLastError();
  st.native_atomics = (nat01 == 1 && nat10 == 1);

  if (!can01 || !can10) {
    st.reason = "peer_access_not_supported_by_hardware";
    return st;
  }
  if (!detail::p2p_pair_allowed(primary_dev, peer_dev, st.native_atomics)) {
    st.reason = "pair_blocked_by_safety_gate";
    return st;
  }

  auto enable_one = [](int from, int to) -> bool {
    if (cudaSetDevice(from) != cudaSuccess) return false;
    const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
    if (e == cudaErrorPeerAccessAlreadyEnabled) {
      (void)cudaGetLastError();
      return true;
    }
    return (e == cudaSuccess);
  };

  if (!enable_one(primary_dev, peer_dev) || !enable_one(peer_dev, primary_dev)) {
    (void)cudaSetDevice(primary_dev);
    (void)cudaDeviceDisablePeerAccess(peer_dev);
    (void)cudaSetDevice(peer_dev);
    (void)cudaDeviceDisablePeerAccess(primary_dev);
    (void)cudaGetLastError();
    (void)cudaSetDevice(primary_dev);
    st.reason = "enable_peer_access_failed";
    return st;
  }

  if (!detail::p2p_verify_roundtrip(primary_dev, peer_dev, st.roundtrip_ms)) {
    (void)cudaSetDevice(primary_dev);
    (void)cudaDeviceDisablePeerAccess(peer_dev);
    (void)cudaSetDevice(peer_dev);
    (void)cudaDeviceDisablePeerAccess(primary_dev);
    (void)cudaGetLastError();
    (void)cudaSetDevice(primary_dev);
    st.reason = "roundtrip_verification_failed";
    return st;
  }

  st.supported = true;
  st.enabled = true;
  st.reason = "ok";
  return st;
}

} // namespace felsic::omni
