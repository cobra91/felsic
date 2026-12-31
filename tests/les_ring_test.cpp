// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_les.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

namespace {

bool test_host_only_ring() {
  felsic::kernels::LesPinnedRingPrefetcher ring;
  if (ring.init(1, 1024, 0, false) == 0) {
    std::cerr << "[FAIL] init should reject num_slots < 2\n";
    return false;
  }
  if (ring.init(2, 0, 0, false) == 0) {
    std::cerr << "[FAIL] init should reject slot_bytes == 0\n";
    return false;
  }
  if (ring.init(3, 256, 0, false) != 0) {
    std::cerr << "[FAIL] host-only init failed\n";
    return false;
  }

  const int s0 = ring.acquire_free_slot(0, 7);
  const int s1 = ring.acquire_free_slot(1, 12);
  const int s2 = ring.acquire_free_slot(2, 42);
  if (s0 != 0 || s1 != 1 || s2 != 2) {
    std::cerr << "[FAIL] unexpected initial slot indices\n";
    return false;
  }
  if (ring.acquire_free_slot(3, 99) != -1) {
    std::cerr << "[FAIL] ring-full acquire_free_slot should return -1\n";
    return false;
  }
  if (ring.prefetch_async(static_cast<uint32_t>(s0), 0) == 0 ||
      ring.prefetch_async(static_cast<uint32_t>(s0), 257) == 0) {
    std::cerr << "[FAIL] prefetch_async should reject invalid payload sizes\n";
    return false;
  }
  if (ring.poll_slot(static_cast<uint32_t>(s0)) >= 0) {
    std::cerr << "[FAIL] poll_slot should reject Acquired slot\n";
    return false;
  }
  if (ring.prefetch_async(static_cast<uint32_t>(s0), 128) != 0 ||
      ring.prefetch_async(static_cast<uint32_t>(s1), 64) != 0) {
    std::cerr << "[FAIL] host-only prefetch_async failed\n";
    return false;
  }
  if (ring.prefetch_async(static_cast<uint32_t>(s0), 64) == 0) {
    std::cerr << "[FAIL] prefetch_async should reject Ready slot\n";
    return false;
  }
  if (ring.find_ready(1, 12) != s1 || ring.find_ready(0, 99) != -1) {
    std::cerr << "[FAIL] find_ready mismatch\n";
    return false;
  }
  if (ring.release_slot(static_cast<uint32_t>(s0)) != 0) {
    std::cerr << "[FAIL] release_slot failed\n";
    return false;
  }
  if (ring.poll_slot(static_cast<uint32_t>(s0)) >= 0) {
    std::cerr << "[FAIL] poll_slot should reject Free slot\n";
    return false;
  }
  if (ring.prefetch_async(static_cast<uint32_t>(s0), 64) == 0) {
    std::cerr << "[FAIL] prefetch_async should reject unacquired Free slot\n";
    return false;
  }
  std::cout << "  [host_only_ring] -> PASS\n";
  return true;
}

#ifdef FELSIC_KERNELS_CUDA
bool test_cuda_ring_on_device(int dev) {
  constexpr uint32_t kSlots = 4;
  constexpr uint64_t kSlotBytes = 64 * 1024;
  felsic::kernels::LesPinnedRingPrefetcher ring;
  if (ring.init(kSlots, kSlotBytes, dev, true) != 0) {
    std::cerr << "[FAIL] CUDA ring init failed on GPU " << dev << "\n";
    return false;
  }

  for (uint32_t i = 0; i < kSlots * 2; ++i) {
    const int slot = ring.acquire_free_slot(i, 100 + i);
    if (slot < 0) {
      std::cerr << "[FAIL] acquire_free_slot failed at iter " << i << "\n";
      return false;
    }
    auto* hp = static_cast<uint8_t*>(ring.host_buffer(static_cast<uint32_t>(slot)));
    const uint8_t pattern = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    std::memset(hp, pattern, static_cast<size_t>(kSlotBytes));

    if (ring.prefetch_async(static_cast<uint32_t>(slot), kSlotBytes) != 0) {
      std::cerr << "[FAIL] prefetch_async failed at iter " << i << "\n";
      return false;
    }

    int ready = 0;
    for (int spins = 0; spins < 100000 && ready == 0; ++spins) {
      ready = ring.poll_slot(static_cast<uint32_t>(slot));
    }
    if (ready != 1) {
      std::cerr << "[FAIL] poll_slot did not complete on GPU " << dev << " (rc=" << ready << ")\n";
      return false;
    }
    if (ring.find_ready(i, 100 + i) != slot) {
      std::cerr << "[FAIL] find_ready did not return expected slot\n";
      return false;
    }

    std::vector<uint8_t> verify(static_cast<size_t>(kSlotBytes));
    if (cudaMemcpy(verify.data(), ring.device_buffer(static_cast<uint32_t>(slot)),
                   static_cast<size_t>(kSlotBytes), cudaMemcpyDeviceToHost) != cudaSuccess) {
      std::cerr << "[FAIL] cudaMemcpy D2H failed on GPU " << dev << "\n";
      return false;
    }
    if (verify[0] != pattern || verify[kSlotBytes - 1] != pattern) {
      std::cerr << "[FAIL] data mismatch on GPU " << dev << "\n";
      return false;
    }

    if (ring.release_slot(static_cast<uint32_t>(slot)) != 0) {
      std::cerr << "[FAIL] release_slot failed at iter " << i << "\n";
      return false;
    }
  }

  std::cout << "  [cuda_ring_gpu" << dev << "] 8x async H2D round-robin -> PASS\n";
  return true;
}
#endif

} // namespace

int main() {
  if (!test_host_only_ring()) return 1;
#ifdef FELSIC_KERNELS_CUDA
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    std::cerr << "[FAIL] No CUDA devices found\n";
    return 1;
  }
  for (int dev = 0; dev < count; ++dev) {
    if (!test_cuda_ring_on_device(dev)) return 1;
  }
#endif
  return 0;
}
