# Felsic Architecture Blueprint

## 1. Core Principle: One Process, One VRAM Arbiter
Felsic replaces fragmented local stacks (`Strata` + `sd.cpp` + ad-hoc scripts) with a single native daemon (`felsicd`) that owns GPU memory budgets across all installed NVIDIA GPUs.

```text
+-----------------------------------------------------------------------+
|                       Felsic Desktop (Tauri UI)                       |
|         [ Chat ]     [ Image (Klein 9B) ]     [ Video (H3) ]          |
|                 Live Dual-GPU Telemetry & Mode Switch                 |
+----------------------------------+------------------------------------+
                                   | Local HTTP / WebSocket API
+----------------------------------v------------------------------------+
|                         felsicd (Core Daemon)                         |
|  +-------------------------+  +------------------------------------+  |
|  |     DeviceManager       |  |           Job Scheduler            |  |
|  | - GPU 0 / GPU 1 probe   |  | - Split Mode: GPU 0+1 -> LLM       |  |
|  | - VRAM budget & leases  |  | - Cross Mode: GPU 0 LLM / GPU 1 Img|  |
|  | - Clean eviction hooks  |  | - Cross-call tool queue            |  |
|  +-------------------------+  +------------------------------------+  |
+----------+-----------------------------+---------------------+--------+
           |                             |                     |
   +-------v--------+           +--------v--------+    +-------v-------+
   | engines/llm    |           | engines/image   |    | engines/video |
   | (Strata MIT)   |           | (Klein 9B)      |    | (H3)          |
   +----------------+           +--------+--------+    +-------+-------+
                                         |                     |
                                         +----------+----------+
                                                    |
                                        +-----------v-----------+
                                        |   kernels/ (CUDA)     |
                                        | Source-Available      |
                                        | DiT / GEMM / VAE      |
                                        +-----------------------+
```

## 2. Execution Modes
1. **Split Mode (`ExecutionMode::Split`)**
   - All available GPUs (`GPU 0 + GPU 1`) are leased to the LLM backend (`Strata`).
   - Submitting an Image/Video job either queues it or triggers a clean mode transition if auto-switch is enabled.
2. **Cross-Execution Mode (`ExecutionMode::Cross`)**
   - `GPU 0` serves interactive LLM chat (`Strata` single-GPU).
   - `GPU 1` executes Image (`Klein 9B`) or Video (`H3`) generation jobs concurrently.
   - Chat tool calls (`generate_image`, `generate_video`) dispatch directly into the `Scheduler` targeting `GPU 1` without stalling `GPU 0`.

## 3. Target Rollout
- **Phase 1**: Real CUDA probing (`cudaGetDeviceCount`, `cudaMemGetInfo`), VRAM lease accounting, HTTP/WS server, and Strata LLM bridge.
- **Phase 2**: `Klein 9B` reference inference inside `engines/image/` with deterministic benchmark suite (ms/step, peak VRAM, output parity).
- **Phase 3**: Profile `Klein 9B`, then implement targeted custom CUDA kernels in `kernels/` (verified empirically against Phase 2 baseline).
- **Phase 4**: Tauri desktop frontend + `H3` video engine.
