---
name: felsic-cuda-kernel
description: Step-by-step workflow to design, implement, verify against an FP32 oracle, and benchmark custom CUDA kernels from scratch inside Felsic's protected `kernels/` directory (`LICENSE-KERNELS`). Use whenever writing or optimizing CUDA kernels for MiniCPM-o 5.5, Klein 9B, or H3.
---

# Felsic Custom CUDA Kernel Workflow

Follow this exact discipline for every new kernel or optimization in `kernels/`.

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

## 6. Verification & Shipping Gate
- Pass **100% parity + unit tests** (`ctest -C Release --output-on-failure`).
- Re-measure speedup vs baseline on **both `RTX 5080` and `RTX 4060 Ti`** (when available) — **never extrapolate or publish unmeasured numbers**.
- Commit one kernel / one measured improvement per commit with real benchmark output in the commit message (plain Markdown, zero parasitic LaTeX).
