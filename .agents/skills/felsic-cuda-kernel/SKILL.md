---
name: felsic-cuda-kernel
description: Step-by-step workflow to design, implement, verify against an FP32 oracle, and benchmark custom CUDA kernels from scratch inside Felsic's protected `kernels/` directory (`LICENSE-KERNELS`). Use whenever writing or optimizing CUDA kernels for MiniCPM-o 5.5, Klein 9B, or H3.
---

# Felsic Custom CUDA Kernel Workflow

Follow this exact discipline for every new kernel or optimization in `kernels/`.

## 0. Audit Reference Architecture & Reuse Existing `kernels/` Primitives FIRST
Before writing any new CUDA kernel or shipping a fallback loop:
1. **Audit `third_party/strata/engine/` FIRST** (read-only spec verification, never raw copy-paste into `kernels/`): list every pipeline difference across attention/GDN batching, MoE grouping, Tensor Core paths, `copy_stream` async PCIe overlap, VMM elasticity, and CUDA Graphs **before** writing incremental patches.
2. **Audit existing `kernels/include/felsic_kernels/` primitives**:
   - **Prefill / Batched GEMM (Tensor Cores)**: `quant_gemm_tc.hpp` (`launch_gemm_split_q8_0_imma`, `launch_gemm_int8_imma_gk`, `launch_gemm_bf16_hmma`, `launch_gemm_split_nvfp4_hmma`).
   - **Hybrid Attention / GDN (Tensor Cores)**: `omni_gdn_tc.hpp`, `attn_tc.hpp`, `omni_qwen4_ops.hpp`.
   - **Decode MoE (`MMVQ` / `__dp4a` / dedup)**: `omni_qwen4_moe.hpp`, `omni_mono_moe.hpp`, `quant_mmvq_k.hpp`, `quant_mmvq_fp4_iq.hpp`.
3. **Rules**:
   - Never ship `M <= 8` MMVQ as a "final" prefill when `M >= 16` can use `IMMA.16832` / `HMMA.16816` Tensor Cores.
   - Never ship per-token `for (t = 0; t < m; ++t)` kernel launch loops in prefill (full attention, PLE, tap copies) when a single batched kernel can saturate all SMs.
   - Never patch device pointer tables with hundreds of individual 8-byte `cudaMemcpyAsync` calls; batch all updates.

## 1. Licensing & Location Gate (Mandatory)
- **All new custom CUDA kernels MUST live inside `kernels/`** (`include/felsic_kernels/` and `src/`).
- **Never** place new Felsic kernels inside `third_party/strata/`.
- Start every `.cuh`, `.hpp`, `.cu`, and `.cpp` file with:
  ```cpp
  // Copyright (c) 2026 cobra91. All rights reserved.
  // Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).
  ```
- Maintain clean cross-platform CMake (Windows MSVC + CUDA and Linux GCC + CUDA).

## 2. Exact Operator Contract
Before writing CUDA code, document:
1. **Model & real tensor names/shapes/types** verified with `felsic_omni_inspect` (or equivalent loader check). Never guess dimensions.
2. **Inputs / Outputs**: pointers, shapes, strides, dtypes (`FP32`, `BF16`, `FP16`, `Q4_0`, `Q3_*`, `INT8`, etc.).
3. **Target GPUs**:
   - `RTX 5080` (`sm_120`, Blackwell)
   - `RTX 4060 Ti` (`sm_89`, Ada Lovelace)
   - `RTX 3070` / `RTX 3090` (`sm_86`, Ampere)
4. **Memory / Compute bound diagnosis**: calculate minimum bytes moved vs FLOPs to know the theoretical ceiling (`HBM/GDDR7 GB/s` or `Tensor Core TFLOPS`).

## 3. Golden Reference Oracle FIRST
- Write a simple, readable **CPU FP32 reference** (or unoptimized CUDA naive kernel) first.
- Compare every optimized CUDA variant against the oracle using:
  - `max_abs_err`
  - `mean_abs_err` / relative L2 error
  - Exact top-K index match (for MoE router kernels)
- **Never optimize a kernel without an automated parity test registered in CTest.**

## 4. Reproducible Microbenchmark Harness
- Measure **empirically on target hardware** using `cudaEvent_t`:
  - Warmup: >= 10 iterations (untimed)
  - Timed loop: >= 100 iterations (report **median**, min, and effective `GB/s` or `TFLOPS`)
- Record exact GPU name, SM arch, CUDA toolkit version, input shapes, and baseline time before changing code.

## 5. Single-Lever Optimization Loop
Apply **one change at a time** and re-measure both **parity** and **speed**:
1. Vectorized global memory loads/stores (`int4` / `float4` / `uint4`, aligned coalescing).
2. Operator fusion (e.g., `RMSNorm + residual`, `SiLU(gate) * up`, `router logits -> softmax -> top-8` in one kernel launch to eliminate global round-trips).
3. Warp-level primitives (`__shfl_down_sync`, `__ballot_sync`) and shared memory tiling without bank conflicts.
4. Quantized weight dequantization on-the-fly inside registers (never materialize full FP16/BF16 matrices to global memory).
5. Tensor Core instructions (`mma.sync` / SM89+ / SM120+ paths) only behind explicit arch guards (`#if __CUDA_ARCH__ >= 890`).
6. Async overlap (`cudaMemcpyAsync` on pinned host buffers + dedicated prefetch stream for **`LES 2.0`** expert streaming).
7. Always keep a clean fallback path for older architectures or mismatched shapes.

## 6. Reference Walkthrough: Spec → Felsic `kernels/` (Clean-Room)
When implementing a high-speed kernel from a verified mathematical specification or reference layout:
1. **Read the spec, never copy-paste external code**: extract exact tensor layout, quantization block bytes (e.g., `Q8_0` = 34 B/32, `IQ4_XS` = 136 B/256), tile shape (`BM`/`BN`/`BK`), and math (RoPE pairing, RMSNorm `(1+w)` convention, activation scaling).
2. **Separate decode vs prefill**:
   - **Decode (`M=1..8`)**: memory-bandwidth bound → `cp.async` 16 B double-buffered `MMVQ` + `Q8_1 __dp4a` + shared-expert/router fusion + CUDA Graph.
   - **Prefill (`M=64..256`)**: compute bound → 3-stage `cp.async.cg 16B` + XOR-swizzled SMEM + `ldmatrix` + `mma.sync` (`IMMA.16832` / `HMMA.16816`).
3. **Verify `ptxas -v` on every compile**: require **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** on both `sm_89` and `sm_120`.
4. **Eliminate host/GPU sync stalls**: use persistent host staging for async LRU updates, `cudaStreamWaitEvent` instead of `cudaDeviceSynchronize()`, and invalidate CUDA Graphs whenever buffer pointers or kernel parameters change.
5. **Measure before/after with real numbers** on identical prompt/context sizes before moving to the next lever.

## 7. Verification & Shipping Gate
- Pass **100% parity + unit tests** (`ctest -C Release --output-on-failure`).
- Re-measure speedup vs baseline on **both `RTX 5080` and `RTX 4060 Ti`** (when available) — **never extrapolate or publish unmeasured numbers**.
- Commit one kernel / one measured improvement per commit with real benchmark output in the commit message (plain Markdown, zero parasitic LaTeX).
