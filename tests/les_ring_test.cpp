// Copyright (c) 2026 cobra91. All rights reserved.
// Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).

#include "felsic_kernels/omni_les.hpp"
#include "felsic_kernels/omni_minicpm_ops.hpp"
#include "felsic_kernels/quant_pack.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

#ifdef FELSIC_KERNELS_CUDA
#include <cuda_runtime.h>
#endif

namespace {

constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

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

bool test_dual_gpu_split_planner() {
  using namespace felsic::kernels;

  // 1. 32 GiB Split Mode (16 GiB RTX 5080 + 16 GiB RTX 4060 Ti) with MiniCPM-o 5.5 Q4_K_M (19.71 GiB + 3.26 GiB sidecars)
  LesDualGpuSplitRequest r32;
  r32.gpu0_available_vram_bytes = 16ULL * kGiB;
  r32.gpu1_available_vram_bytes = 16ULL * kGiB;
  r32.vram_reserve_bytes = 1ULL * kGiB;
  r32.gpu0_sidecars_bytes = static_cast<uint64_t>(3.26 * static_cast<double>(kGiB));
  r32.gpu1_sidecars_bytes = 0ULL;
  r32.embed_bytes = 512ULL * kMiB;
  r32.output_head_bytes = 512ULL * kMiB;
  r32.trunk_and_kv_per_layer_bytes = 35ULL * kMiB;
  r32.experts_per_layer_bytes = 470ULL * kMiB; // 40 * 470 MiB = 18.36 GiB experts
  r32.num_layers = 40u;
  r32.experts_per_layer = 256u;

  const auto p32 = compute_les_dual_gpu_split_plan(r32);
  if (!p32.valid || !p32.fits_fully_in_vram ||
      p32.gpu0_resident_experts_per_layer != 256u ||
      p32.gpu1_resident_experts_per_layer != 256u ||
      p32.expert_ram_offload_bytes != 0ULL ||
      p32.split_layer >= 20u || p32.split_layer == 0u ||
      p32.gpu0_vram_used_bytes > 15ULL * kGiB ||
      p32.gpu1_vram_used_bytes > 15ULL * kGiB) {
    std::cerr << "[FAIL] 32 GiB Split plan mismatch (split=" << p32.split_layer
              << ", fits=" << p32.fits_fully_in_vram << ")\n";
    return false;
  }

  // 2. Symmetric 16 + 16 GiB with zero sidecars -> centered split_layer == 20
  LesDualGpuSplitRequest rsym = r32;
  rsym.gpu0_sidecars_bytes = 0ULL;
  const auto psym = compute_les_dual_gpu_split_plan(rsym);
  if (!psym.valid || !psym.fits_fully_in_vram || psym.split_layer != 20u) {
    std::cerr << "[FAIL] symmetric 32 GiB Split should choose split_layer=20 (got " << psym.split_layer << ")\n";
    return false;
  }

  // 3. Asymmetric 24 + 16 GiB -> shifts more layers onto larger GPU 0
  LesDualGpuSplitRequest rasym = rsym;
  rasym.gpu0_available_vram_bytes = 24ULL * kGiB;
  const auto pasym = compute_les_dual_gpu_split_plan(rasym);
  if (!pasym.valid || !pasym.fits_fully_in_vram || pasym.split_layer <= 20u) {
    std::cerr << "[FAIL] asymmetric 24+16 GiB Split should place >20 layers on GPU 0 (got " << pasym.split_layer << ")\n";
    return false;
  }

  // 4. Constrained 8 + 8 GiB -> partial residency across both GPUs
  LesDualGpuSplitRequest rsmall = rsym;
  rsmall.gpu0_available_vram_bytes = 8ULL * kGiB;
  rsmall.gpu1_available_vram_bytes = 8ULL * kGiB;
  const auto psmall = compute_les_dual_gpu_split_plan(rsmall);
  if (!psmall.valid || psmall.fits_fully_in_vram ||
      psmall.gpu0_resident_experts_per_layer == 0u ||
      psmall.gpu1_resident_experts_per_layer == 0u ||
      psmall.expert_ram_offload_bytes == 0ULL) {
    std::cerr << "[FAIL] 8+8 GiB partial split plan invalid\n";
    return false;
  }

  // 5. Forced split layer validation (valid override + invalid out-of-range rejection)
  LesDualGpuSplitRequest rforced = rsym;
  rforced.forced_split_layer = 16u;
  const auto pforced = compute_les_dual_gpu_split_plan(rforced);
  if (!pforced.valid || pforced.split_layer != 16u || pforced.gpu0_layers != 16u || pforced.gpu1_layers != 24u) {
    std::cerr << "[FAIL] forced_split_layer=16 failed\n";
    return false;
  }
  rforced.forced_split_layer = 40u;
  if (compute_les_dual_gpu_split_plan(rforced).valid) {
    std::cerr << "[FAIL] forced_split_layer=40 should be rejected\n";
    return false;
  }

  // 6. Edge-case guards: num_layers < 2, experts_per_layer == 0, non-divisible bytes, and uint64 overflow safety
  LesDualGpuSplitRequest rbad = rsym;
  rbad.num_layers = 1u;
  if (compute_les_dual_gpu_split_plan(rbad).valid) {
    std::cerr << "[FAIL] num_layers < 2 should be rejected\n";
    return false;
  }
  rbad = rsym;
  rbad.experts_per_layer = 0u;
  if (compute_les_dual_gpu_split_plan(rbad).valid) {
    std::cerr << "[FAIL] experts_per_layer == 0 should be rejected\n";
    return false;
  }
  LesDualGpuSplitRequest rnondiv = rsym;
  rnondiv.num_layers = 2u;
  rnondiv.experts_per_layer = 10u;
  rnondiv.experts_per_layer_bytes = 1005ULL; // not divisible by 10 -> ceil = 101 B/expert
  rnondiv.vram_reserve_bytes = 0ULL;
  rnondiv.embed_bytes = 0ULL;
  rnondiv.output_head_bytes = 0ULL;
  rnondiv.trunk_and_kv_per_layer_bytes = 0ULL;
  rnondiv.gpu0_available_vram_bytes = 1004ULL; // 1 byte short of full residency!
  rnondiv.gpu1_available_vram_bytes = 1004ULL;
  const auto pnondiv = compute_les_dual_gpu_split_plan(rnondiv);
  if (!pnondiv.valid || pnondiv.fits_fully_in_vram ||
      pnondiv.gpu0_resident_experts_per_layer >= 10u ||
      pnondiv.gpu1_resident_experts_per_layer >= 10u) {
    std::cerr << "[FAIL] non-divisible bytes_per_expert overestimated resident slots\n";
    return false;
  }
  LesDualGpuSplitRequest rovf = rsym;
  rovf.gpu0_available_vram_bytes = 16ULL * kGiB;
  rovf.gpu1_available_vram_bytes = 16ULL * kGiB;
  rovf.experts_per_layer_bytes = std::numeric_limits<uint64_t>::max() / 2ULL;
  const auto povf = compute_les_dual_gpu_split_plan(rovf);
  if (povf.fits_fully_in_vram) {
    std::cerr << "[FAIL] uint64 overflow falsely marked fits_fully_in_vram=true\n";
    return false;
  }

  std::cout << std::fixed << std::setprecision(2)
            << "  [dual_gpu_split_planner] 32GiB+3.26GiB_sidecars split_layer=" << p32.split_layer
            << " (GPU0=" << (p32.gpu0_vram_used_bytes / static_cast<double>(kGiB))
            << " GiB, GPU1=" << (p32.gpu1_vram_used_bytes / static_cast<double>(kGiB))
            << " GiB, 100% resident) -> PASS\n";
  return true;
}

bool test_les_lru_cache() {
  using namespace felsic::kernels;

  // 1. Two-pass intra-step pin-guard when slots == top_k (8 slots, top_k = 8)
  LesLruExpertCache cache;
  if (!cache.init_uniform(2u, 256u, 8u)) {
    std::cerr << "[FAIL] LesLruExpertCache init failed\n";
    return false;
  }
  for (uint32_t e = 0u; e < 8u; ++e) {
    if (!cache.bind_initial(0u, e, e)) {
      std::cerr << "[FAIL] bind_initial failed\n";
      return false;
    }
  }

  // Request 4 oldest experts (4,5,6,7) + 4 new misses (100,101,102,103).
  // Hits 4,5,6,7 MUST stay untouched in their slots (pinned in Pass 1) while misses evict 0,1,2,3!
  const int32_t step1[8] = {100, 101, 102, 103, 4, 5, 6, 7};
  LesRouteDecision dec1[8]{};
  const uint32_t m1 = cache.resolve_step(0u, step1, 8u, dec1);
  if (m1 != 4u) {
    std::cerr << "[FAIL] expected 4 unique misses, got " << m1 << "\n";
    return false;
  }
  bool seen_slot[8] = {};
  for (int i = 0; i < 8; ++i) {
    if (!dec1[i].valid || dec1[i].slot_index >= 8u || seen_slot[dec1[i].slot_index]) {
      std::cerr << "[FAIL] slot collision or invalid decision at i=" << i << "\n";
      return false;
    }
    seen_slot[dec1[i].slot_index] = true;
    if (i < 4) {
      if (dec1[i].hit || !dec1[i].promoted_to_cache || dec1[i].evicted_expert_id < 0 || dec1[i].evicted_expert_id > 3) {
        std::cerr << "[FAIL] miss evicted active hit instead of LRU victim (evicted=" << dec1[i].evicted_expert_id << ")\n";
        return false;
      }
    } else {
      if (!dec1[i].hit || dec1[i].slot_index != static_cast<uint32_t>(step1[i])) {
        std::cerr << "[FAIL] expected hit on expert " << step1[i] << "\n";
        return false;
      }
    }
  }

  // 2. Duplicate miss deduplication within the same step
  const int32_t step2[4] = {200, 200, 100, 201};
  LesRouteDecision dec2[4]{};
  const uint32_t m2 = cache.resolve_step(0u, step2, 4u, dec2);
  if (m2 != 2u || !dec2[1].duplicate_miss || dec2[1].slot_index != dec2[0].slot_index || !dec2[2].hit) {
    std::cerr << "[FAIL] duplicate miss deduplication failed (m2=" << m2 << ")\n";
    return false;
  }

  // 3. Overflow / 0-slot layer routes to ephemeral staging without crashing
  LesLruExpertCache zero_cache;
  if (!zero_cache.init(2u, 64u, {0u, 2u})) {
    std::cerr << "[FAIL] heterogeneous LesLruExpertCache init failed\n";
    return false;
  }
  const int32_t step3[4] = {5, 6, 7, 8};
  LesRouteDecision dec3[4]{};
  if (zero_cache.resolve_step(0u, step3, 4u, dec3) != 4u ||
      dec3[0].promoted_to_cache || dec3[3].slot_index != 3u) {
    std::cerr << "[FAIL] 0-slot ephemeral routing failed\n";
    return false;
  }
  // Layer 1 has only 2 slots, 4 misses -> first 2 promoted to LRU slots, last 2 ephemeral
  if (zero_cache.resolve_step(1u, step3, 4u, dec3) != 4u ||
      !dec3[0].promoted_to_cache || !dec3[1].promoted_to_cache ||
      dec3[2].promoted_to_cache || dec3[3].promoted_to_cache ||
      dec3[2].slot_index != 0u || dec3[3].slot_index != 1u) {
    std::cerr << "[FAIL] overflow ephemeral routing failed\n";
    return false;
  }

  // 4. Zipfian workload simulation (10 GiB Cross Mode = 138/256 slots/layer, hot set skewed in upper expert IDs)
  LesLruExpertCache zipf;
  zipf.init_uniform(40u, 256u, 138u);
  for (uint32_t l = 0u; l < 40u; ++l) {
    for (uint32_t e = 0u; e < 138u; ++e) zipf.bind_initial(l, e, e);
  }
  uint64_t static_hits = 0ULL;
  uint64_t total_picks = 0ULL;
  uint32_t rng = 0x12345678u;
  auto next_u32 = [&]() -> uint32_t {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
  };
  for (uint32_t tok = 0u; tok < 128u; ++tok) {
    for (uint32_t l = 0u; l < 40u; ++l) {
      int32_t picks[8];
      for (uint32_t k = 0u; k < 8u; ++k) {
        // 90% of picks fall in a layer-specific 48-expert hot cluster centered in [140..255], 10% uniform cold
        const uint32_t base = (140u + l * 7u) % 256u;
        const uint32_t eid = ((next_u32() % 100u) < 90u)
            ? ((base + (next_u32() % 48u)) % 256u)
            : (next_u32() % 256u);
        picks[k] = static_cast<int32_t>(eid);
        if (eid < 138u) ++static_hits;
        ++total_picks;
      }
      LesRouteDecision out[8]{};
      (void)zipf.resolve_step(l, picks, 8u, out);
    }
  }
  const double lru_pct = 100.0 * zipf.stats().hit_rate();
  const double static_pct = 100.0 * static_cast<double>(static_hits) / static_cast<double>(total_picks);
  if (lru_pct < 85.0 || lru_pct <= static_pct + 20.0) {
    std::cerr << "[FAIL] Zipfian LRU hit rate too low: lru=" << lru_pct << "% vs static=" << static_pct << "%\n";
    return false;
  }

  std::cout << std::fixed << std::setprecision(1)
            << "  [les_lru_cache] pin-guard + dedup + overflow + Zipfian hit_rate=" << lru_pct
            << "% (vs static " << static_pct << "%) -> PASS\n";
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

// Verifies LES 2.0 external-target async pinned-ring DMA directly into VRAM LRU slots +
// overlapped Hit (filter_mode=1) / Miss (filter_mode=2) Q8_1 MoE bit-exact parity vs single-pass baseline.
bool test_cuda_les2_overlapped_moe_parity(int dev) {
  using namespace felsic::kernels;
  if (cudaSetDevice(dev) != cudaSuccess) return false;

  constexpr uint32_t kHidden = 2048u;
  constexpr uint32_t kInter = 512u;
  constexpr uint32_t kTopK = 8u;
  constexpr uint32_t kTypeQ8 = 8u; // Q8_0 (clean exact math, 34 B per 32 weights)
  const uint64_t g_eb = minicpm_quant_row_bytes(kTypeQ8, kHidden) * kInter;
  const uint64_t u_eb = g_eb;
  const uint64_t d_eb = minicpm_quant_row_bytes(kTypeQ8, kInter) * kHidden;
  const uint64_t max_eb = std::max({g_eb, u_eb, d_eb});

  // 8 experts on host: experts 0..3 resident in VRAM, experts 4..7 streamed via LES 2.0 pinned ring!
  std::vector<uint8_t> h_gate(kTopK * g_eb);
  std::vector<uint8_t> h_up(kTopK * u_eb);
  std::vector<uint8_t> h_down(kTopK * d_eb);
  auto fill_q8_0 = [](std::vector<uint8_t>& buf, uint32_t seed) {
    const size_t nblk = buf.size() / sizeof(BlockQ8_0);
    auto* blks = reinterpret_cast<BlockQ8_0*>(buf.data());
    uint32_t s = seed;
    for (size_t b = 0; b < nblk; ++b) {
      s = s * 1664525u + 1013904223u;
      blks[b].d = static_cast<uint16_t>(0x2400u + (s & 0x03FFu)); // small valid FP16 scale
      for (int i = 0; i < 32; ++i) {
        s = s * 1664525u + 1013904223u;
        blks[b].qs[i] = static_cast<int8_t>(static_cast<int>(s >> 24) - 128);
      }
    }
  };
  fill_q8_0(h_gate, 11u);
  fill_q8_0(h_up, 29u);
  fill_q8_0(h_down, 53u);

  std::vector<BlockQ8_1> h_xq(kHidden / 32u);
  for (size_t b = 0; b < h_xq.size(); ++b) {
    h_xq[b].d = 0x2C00u; // ~0.0625
    h_xq[b].s = 0x0000u;
    for (int i = 0; i < 32; ++i) h_xq[b].qs[i] = static_cast<int8_t>(((b * 7 + i * 3) % 31) - 15);
  }
  const float h_topk_w[kTopK] = {0.20f, 0.16f, 0.14f, 0.13f, 0.12f, 0.10f, 0.08f, 0.07f};

  cudaStream_t compute_stream = nullptr;
  cudaEvent_t poison_ev = nullptr, gu_ev = nullptr, down_ev = nullptr;
  LesPinnedRingPrefetcher ring;
  uint8_t *d_g = nullptr, *d_u = nullptr, *d_d = nullptr;
  BlockQ8_1 *d_xq = nullptr, *d_act_ref = nullptr, *d_act_les = nullptr;
  float *d_w = nullptr, *d_out_ref = nullptr, *d_out_les = nullptr;
  const uint8_t **d_g_ptrs = nullptr, **d_u_ptrs = nullptr, **d_d_ptrs = nullptr, **d_miss_mask = nullptr;
  auto cleanup = [&]() {
    ring.shutdown();
    if (d_g) cudaFree(d_g);
    if (d_u) cudaFree(d_u);
    if (d_d) cudaFree(d_d);
    if (d_xq) cudaFree(d_xq);
    if (d_act_ref) cudaFree(d_act_ref);
    if (d_act_les) cudaFree(d_act_les);
    if (d_w) cudaFree(d_w);
    if (d_out_ref) cudaFree(d_out_ref);
    if (d_out_les) cudaFree(d_out_les);
    if (d_g_ptrs) cudaFree(d_g_ptrs);
    if (d_u_ptrs) cudaFree(d_u_ptrs);
    if (d_d_ptrs) cudaFree(d_d_ptrs);
    if (d_miss_mask) cudaFree(d_miss_mask);
    if (poison_ev) cudaEventDestroy(poison_ev);
    if (gu_ev) cudaEventDestroy(gu_ev);
    if (down_ev) cudaEventDestroy(down_ev);
    if (compute_stream) cudaStreamDestroy(compute_stream);
  };

  if (cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking) != cudaSuccess ||
      cudaEventCreateWithFlags(&poison_ev, cudaEventDisableTiming) != cudaSuccess ||
      cudaEventCreateWithFlags(&gu_ev, cudaEventDisableTiming) != cudaSuccess ||
      cudaEventCreateWithFlags(&down_ev, cudaEventDisableTiming) != cudaSuccess) {
    cleanup();
    return false;
  }

  // External-target LesPinnedRingPrefetcher (allocate_device_buffers = false -> zero duplicate VRAM!)
  if (ring.init(24u, max_eb, dev, true, false) != 0) {
    std::cerr << "[FAIL] external-target ring init failed\n";
    cleanup();
    return false;
  }
  // Confirm prefetch_async rejects when allocate_device_buffers == false
  const int probe = ring.acquire_free_slot(0, 0);
  if (probe < 0 || ring.prefetch_async(static_cast<uint32_t>(probe), 64) == 0) {
    std::cerr << "[FAIL] prefetch_async should fail when allocate_device_buffers=false\n";
    cleanup();
    return false;
  }
  (void)ring.release_slot(static_cast<uint32_t>(probe));

  bool alloc_ok =
      cudaMalloc(&d_g, kTopK * g_eb) == cudaSuccess &&
      cudaMalloc(&d_u, kTopK * u_eb) == cudaSuccess &&
      cudaMalloc(&d_d, kTopK * d_eb) == cudaSuccess &&
      cudaMalloc(&d_xq, h_xq.size() * sizeof(BlockQ8_1)) == cudaSuccess &&
      cudaMalloc(&d_act_ref, kTopK * (kInter / 32u) * sizeof(BlockQ8_1)) == cudaSuccess &&
      cudaMalloc(&d_act_les, kTopK * (kInter / 32u) * sizeof(BlockQ8_1)) == cudaSuccess &&
      cudaMalloc(&d_w, kTopK * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&d_out_ref, kHidden * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&d_out_les, kHidden * sizeof(float)) == cudaSuccess &&
      cudaMalloc(&d_g_ptrs, kTopK * sizeof(uint8_t*)) == cudaSuccess &&
      cudaMalloc(&d_u_ptrs, kTopK * sizeof(uint8_t*)) == cudaSuccess &&
      cudaMalloc(&d_d_ptrs, kTopK * sizeof(uint8_t*)) == cudaSuccess &&
      cudaMalloc(&d_miss_mask, kTopK * sizeof(uint8_t*)) == cudaSuccess;
  if (!alloc_ok) { cleanup(); return false; }

  // 1. Reference: upload all 8 experts synchronously and run filter_mode=0
  std::array<const uint8_t*, kTopK> hp_g{}, hp_u{}, hp_d{}, hp_miss{};
  for (uint32_t k = 0u; k < kTopK; ++k) {
    hp_g[k] = d_g + k * g_eb;
    hp_u[k] = d_u + k * u_eb;
    hp_d[k] = d_d + k * d_eb;
    hp_miss[k] = (k >= 4u) ? hp_g[k] : nullptr; // k=0..3 hits, k=4..7 misses!
  }
  if (cudaMemcpy(d_g, h_gate.data(), h_gate.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_u, h_up.data(), h_up.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_d, h_down.data(), h_down.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_xq, h_xq.data(), h_xq.size() * sizeof(BlockQ8_1), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_w, h_topk_w, sizeof(h_topk_w), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_g_ptrs, hp_g.data(), sizeof(hp_g), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_u_ptrs, hp_u.data(), sizeof(hp_u), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_d_ptrs, hp_d.data(), sizeof(hp_d), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(d_miss_mask, hp_miss.data(), sizeof(hp_miss), cudaMemcpyHostToDevice) != cudaSuccess) {
    cleanup();
    return false;
  }

  if (launch_minicpm_moe_gate_up_swiglu_q8_1(kTypeQ8, d_g_ptrs, kTypeQ8, d_u_ptrs, d_xq, d_act_ref,
                                             kTopK, kHidden, kInter, compute_stream) != 0 ||
      launch_minicpm_moe_down_sum_q8_1(kTypeQ8, d_d_ptrs, d_w, d_act_ref, d_out_ref,
                                       kTopK, kHidden, kInter, nullptr, nullptr, nullptr, compute_stream) != 0 ||
      cudaStreamSynchronize(compute_stream) != cudaSuccess) {
    cleanup();
    return false;
  }

  // 2. Poison miss slots 4..7 on compute_stream and gate prefetch_stream via wait_compute_event (non-blocking stream sync!)
  if (cudaMemsetAsync(d_g + 4u * g_eb, 0x5A, 4u * g_eb, compute_stream) != cudaSuccess ||
      cudaMemsetAsync(d_u + 4u * u_eb, 0x5A, 4u * u_eb, compute_stream) != cudaSuccess ||
      cudaMemsetAsync(d_d + 4u * d_eb, 0x5A, 4u * d_eb, compute_stream) != cudaSuccess ||
      cudaEventRecord(poison_ev, compute_stream) != cudaSuccess ||
      ring.wait_compute_event(poison_ev) != 0) {
    cleanup();
    return false;
  }

  std::vector<uint32_t> used_slots;
  const auto t0 = std::chrono::steady_clock::now();
  // Enqueue missed gate+up via LesPinnedRingPrefetcher::prefetch_to_device_async
  for (uint32_t k = 4u; k < kTopK; ++k) {
    const int sg = ring.acquire_free_slot(0u, k);
    const int su = ring.acquire_free_slot(0u, k);
    if (sg < 0 || su < 0) { cleanup(); return false; }
    std::memcpy(ring.host_buffer(static_cast<uint32_t>(sg)), h_gate.data() + k * g_eb, g_eb);
    std::memcpy(ring.host_buffer(static_cast<uint32_t>(su)), h_up.data() + k * u_eb, u_eb);
    if (ring.prefetch_to_device_async(static_cast<uint32_t>(sg), d_g + k * g_eb, g_eb) != 0 ||
        ring.prefetch_to_device_async(static_cast<uint32_t>(su), d_u + k * u_eb, u_eb) != 0) {
      cleanup();
      return false;
    }
    used_slots.push_back(static_cast<uint32_t>(sg));
    used_slots.push_back(static_cast<uint32_t>(su));
  }
  cudaStream_t pstream = static_cast<cudaStream_t>(ring.prefetch_stream());
  if (cudaEventRecord(gu_ev, pstream) != cudaSuccess) { cleanup(); return false; }

  // Enqueue missed down on prefetch_stream right after gu_ev
  for (uint32_t k = 4u; k < kTopK; ++k) {
    const int sd = ring.acquire_free_slot(0u, k);
    if (sd < 0) { cleanup(); return false; }
    std::memcpy(ring.host_buffer(static_cast<uint32_t>(sd)), h_down.data() + k * d_eb, d_eb);
    if (ring.prefetch_to_device_async(static_cast<uint32_t>(sd), d_d + k * d_eb, d_eb) != 0) {
      cleanup();
      return false;
    }
    used_slots.push_back(static_cast<uint32_t>(sd));
  }
  if (cudaEventRecord(down_ev, pstream) != cudaSuccess) { cleanup(); return false; }

  // Compute hits (filter_mode=1) -> wait gu_ev -> compute misses (filter_mode=2) -> wait last down slot -> down_sum
  if (launch_minicpm_moe_gate_up_swiglu_q8_1(kTypeQ8, d_g_ptrs, kTypeQ8, d_u_ptrs, d_xq, d_act_les,
                                             kTopK, kHidden, kInter, compute_stream, d_miss_mask, nullptr, 1) != 0 ||
      cudaStreamWaitEvent(compute_stream, gu_ev, 0) != cudaSuccess ||
      launch_minicpm_moe_gate_up_swiglu_q8_1(kTypeQ8, d_g_ptrs, kTypeQ8, d_u_ptrs, d_xq, d_act_les,
                                             kTopK, kHidden, kInter, compute_stream, d_miss_mask, nullptr, 2) != 0 ||
      ring.wait_slot_on_stream(used_slots.back(), compute_stream) != 0 ||
      cudaStreamWaitEvent(compute_stream, down_ev, 0) != cudaSuccess ||
      launch_minicpm_moe_down_sum_q8_1(kTypeQ8, d_d_ptrs, d_w, d_act_les, d_out_les,
                                       kTopK, kHidden, kInter, nullptr, nullptr, nullptr, compute_stream) != 0 ||
      cudaStreamSynchronize(compute_stream) != cudaSuccess) {
    cleanup();
    return false;
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double xfer_mb = static_cast<double>(4u * (g_eb + u_eb + d_eb)) / (1024.0 * 1024.0);

  for (uint32_t s : used_slots) {
    if (ring.wait_slot_host(s) != 0 || ring.release_slot(s) != 0) {
      cleanup();
      return false;
    }
  }

  std::vector<float> h_ref(kHidden), h_les(kHidden);
  if (cudaMemcpy(h_ref.data(), d_out_ref, kHidden * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(h_les.data(), d_out_les, kHidden * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
    cleanup();
    return false;
  }
  float max_err = 0.0f;
  for (uint32_t i = 0u; i < kHidden; ++i) {
    max_err = std::max(max_err, std::fabs(h_ref[i] - h_les[i]));
  }
  cleanup();

  if (max_err != 0.0f) {
    std::cerr << "[FAIL] LES 2.0 overlapped MoE parity mismatch: max_err=" << max_err << "\n";
    return false;
  }
  std::cout << std::fixed << std::setprecision(2)
            << "  [cuda_les2_overlapped_moe_gpu" << dev << "] 4-hit/4-miss DMA=" << xfer_mb
            << " MiB in " << elapsed_ms << " ms, max_err=0.00 -> PASS\n";
  return true;
}
#endif

} // namespace

int main() {
  if (!test_host_only_ring()) return 1;
  if (!test_dual_gpu_split_planner()) return 1;
  if (!test_les_lru_cache()) return 1;
#ifdef FELSIC_KERNELS_CUDA
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    std::cout << "[SKIP] No CUDA devices found\n";
    return 0;
  }
  for (int dev = 0; dev < count; ++dev) {
    if (!test_cuda_ring_on_device(dev)) return 1;
    if (!test_cuda_les2_overlapped_moe_parity(dev)) return 1;
  }
#endif
  return 0;
}
