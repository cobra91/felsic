<div align="center">

<img src="assets/social-preview-1280x640.png" alt="Felsic — Native Multi-GPU AI Studio" width="720" />

# Felsic

**Native C++/CUDA Dual-GPU Multimodal Inference Engine & Desktop Studio**

LLM (via Strata) · Image (`Klein 9B`) · Video (`H3`) — unified under one VRAM arbiter.

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus)](CMakeLists.txt)
[![CUDA](https://img.shields.io/badge/CUDA-13.5-76B900?style=flat-square&logo=nvidia)](CMakeLists.txt)
[![License: AGPL-3.0](https://img.shields.io/badge/Core-AGPL--3.0%20%2B%20Sec.%207(b)-blue?style=flat-square)](LICENSE)
[![Kernels: Source-Available](https://img.shields.io/badge/Kernels-Source--Available-F59E0B?style=flat-square)](LICENSE-KERNELS)
[![Upstream: Strata MIT](https://img.shields.io/badge/Upstream-Strata%20(MIT)-38BDF8?style=flat-square)](THIRD_PARTY_NOTICES.md)

*Built by **cobra91**, standing on the shoulders of [Strata](https://github.com/Niko1221/Strata) — full credit to Niko1221 and the Strata contributors.*

> **Nouveau sur Felsic ?** Consultez le [Guide d'installation débutant](docs/INSTALL.md) (Windows & Linux).

</div>

---

## Why Felsic?

Running local multimodal workflows usually means juggling separate processes (`Strata`, `sd.cpp`, Python scripts) that fight over GPU memory, duplicate loaders, and crash with OOM errors.

**Felsic** unifies everything inside a single native C++/CUDA daemon (`felsicd`) driven by a central **Multi-GPU VRAM Arbiter**:

- **Split Mode** — Dedicate `GPU 0 + GPU 1` to large LLM inference (Strata Dual-GPU).
- **Cross-Execution Mode** — Keep interactive Chat/LLM responsive on `GPU 0` while `GPU 1` concurrently renders Image (`Klein 9B`) or Video (`H3`), including native cross-calls triggered directly from Chat.
- **Targeted Custom Kernels** — Hand-tuned CUDA kernels in `kernels/` written only where profiling reveals real bottlenecks (DiT attention, quantized GEMM, RoPE 2D/3D, VAE decode).
- **Zero-Bloat Desktop Studio** — Lightweight Tauri frontend (`desktop/`) with unified Chat, Image, Video views and live Dual-GPU telemetry.

---

## First Official Native Model: Agnes 3.1 Flash (`qwen4exp`)

**Felsic** natively runs **Agnes 3.1 Flash (42B-A4.4B, `IQ4_XS` 33.15 GiB)** with 100% custom Felsic C++/CUDA kernels (`kernels/`, `engines/omni/`) — zero Python, zero Strata dependency required for Agnes inference:

- **IMMA.16832 Tensor Core prefill** (`M=512` chunking) + **CSR-grouped `IQ4_XS __dp4a` MoE** (`256` staging slots)
- **Batched causal full-attention prefill** (`launch_qwen4_attn_prefill_kv`) & **register-resident GDN chunk recurrence**
- **DFlash2 speculative decoding (`M=6`)** with CUDA-Graphed draft/verify/rollback and batched GPU LRU pointer-table patching
- **Dynamic KV cache** (`fp32` / `fp16` / `q8_0` / `q5_0` / `q4_0`) + **content-aware sparse page attention** + native `mmproj` vision encoder (`qwen3vl_merger`)

### Verified RTX 5080 (16 GB) Benchmark vs `llama.cpp b13909`

Same GPU (`RTX 5080`, `sm_120`), same model (`Agnes-3.1-Flash-NumaroQ-IQ4_XS`), same C++ code prompt (`LRU cache`, `256` tokens, greedy):

| Engine | Prefill | Decode (`tok/s`) | Latency / tok | Speedup vs `llama.cpp` |
| --- | ---: | ---: | ---: | ---: |
| `llama.cpp b13909` (CUDA 13.5, `-ot exps=CPU`) | `1,046.53 ms` (`27` tok) | `25.99 tok/s` | `38.48 ms/tok` | `1.00x` |
| **Felsic `32ef5dc` (`M=1` baseline)** | `593.78 ms` (`36` tok) | **`63.68 tok/s`** | `15.67 ms/tok` | **`2.45x`** |
| **Felsic `32ef5dc` (`M=6` DFlash2)** | **`570.12 ms`** (`36` tok) | **`121.16 – 123.27 tok/s`** | **`6.00 – 6.13 ms/tok`** | **`4.74x`** |

Long-prompt prefill (`670` tokens, `cache=12 GiB`, `kv=q8_0`): **`6,203.98 ms` → `2,573.95 ms` (`260.3 tok/s`, `-58.5%`, `m=512` chunk at `316.5 tok/s`)**.

*(All `kernels/` verified `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` on `sm_89` and `sm_120`; `ctest -C Release`: `14/14` passed.)*

---

## Architecture

```text
Felsic Desktop (Tauri UI: Chat · Image · Video · Dual-GPU Bar)
                          │  Local HTTP / WebSocket
                 felsicd (Core Daemon)
        ┌─────────────────┴─────────────────┐
        │   DeviceManager & Job Scheduler   │
        │   Split (0+1 -> LLM)              │
        │   Cross (0 -> LLM | 1 -> Media)   │
        └───────┬─────────────────┬─────────┘
                │                 │
        engines/llm         engines/image (Klein 9B)
     (Strata-DualGPU)       engines/video (H3)
                                  │
                     kernels/ (felsic_kernels)
                  Source-Available CUDA Kernels
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design breakdown.

---

## Verified Hardware Probe & POC Results

Verified empirically on Windows 11 with **MSVC 19.51**, **CUDA 13.5.79**, and `ctest`:

| Device | Detected Name | Free / Total VRAM | `cross` Mode Routing | `split` Mode Routing |
| --- | --- | --- | --- | --- |
| `GPU 0` | NVIDIA GeForce RTX 5080 | 14.63 / 15.89 GiB | `Chat` (`routed_to_llm_gpu`) | `Chat` (`routed_to_llm_gpu`) |
| `GPU 1` | NVIDIA GeForce RTX 4060 Ti | 14.88 / 16.00 GiB | `Image` (`routed_to_media_gpu`) | Blocked (`split_mode_active_switch_to_cross_required`) |

| Check | Measured Result |
| --- | --- |
| Unit tests (`ctest -C Release`) | `1/1 felsic_core_tests Passed` (`0.22 sec`) |
| Native Desktop App (`felsic-studio.exe`, Tauri v2) | **`3.63 MiB`** (`3804672` bytes), auto-spawns `felsicd.exe` sidecar (`/health -> ok`, `klein-9b -> ready`) |
| Studio UI (`GET /`) | `200 OK` + `/assets/felsic-logo.png` (`600704` bytes) |
| Real `Klein 9B` render (`512x512`, `4 steps`, `seed 42`, `cfg 1.0`, `GPU 1`) | `completed` in **`8061 ms`** (`357866` bytes PNG via `GET /v1/outputs/klein9b_job1.png`) |
| VRAM lease lifecycle during render | Acquired `8589934592` bytes (8 GiB) on `GPU 1`, released cleanly to `0` after render |
| Concurrent Chat proxy (`POST /v1/chat/completions` while `GPU 1` busy) | `200 OK` (`StrataBridge proxy OK`) |
| Path traversal guard (`GET /v1/outputs/..%2fREADME.md`) | `400 Bad Request` |

*(The current POC uses prebuilt `sd-cli.exe` pinned via `CUDA_VISIBLE_DEVICES` as a clean baseline before native `engines/image` + `kernels/` replacement.)*

---

## Repository Layout & Dual-Zone Licensing

Felsic enforces clear licensing boundaries to protect original engineering work and preserve mandatory credit:

| Path | License | Terms |
| --- | --- | --- |
| `core/`, `engines/`, `desktop/`, `docs/` | **AGPL-3.0-only** + Section 7(b) Attribution + Kernel Linking Exception ([LICENSE](LICENSE)) | Strong copyleft open-source. Mandatory visible attribution (`NOTICE`, CLI version banner, UI). Cannot be absorbed into MIT, Apache-2.0, or closed-source engines. |
| `kernels/` | **Source-Available — All Rights Reserved** ([LICENSE-KERNELS](LICENSE-KERNELS)) | Public for inspection and personal local builds inside Felsic only. Extracting, porting, or reusing these kernels in any other engine (commercial or open-source) is prohibited without written permission. |
| `third_party/strata/` | **MIT** ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)) | Upstream Strata license and copyright preserved intact. |

---

## Quick Start (Testable POC Studio)

Prerequisites: **CMake 3.24+**, **C++20 compiler (MSVC / GCC)**, and **NVIDIA CUDA Toolkit**.

**Build & Run the Native Desktop App (Tauri v2 — Windows & Linux):**
```powershell
# Windows
.\tools\build-desktop.ps1
.\desktop\src-tauri\target\release\felsic-studio.exe
```
```bash
# Linux
./tools/build-desktop.sh
./desktop/src-tauri/target/release/felsic-studio
```

**Windows daemon launcher (auto-detects local `sd-cli.exe` and `Klein 9B` models):**
```powershell
.\tools\run-poc.ps1
# Optional: attach a live Strata server for Chat
.\tools\run-poc.ps1 -StrataUrl http://127.0.0.1:8080
```

**Linux:**
```bash
FELSIC_STRATA_URL=http://127.0.0.1:8080 ./tools/run-poc.sh
```

Then open **`http://127.0.0.1:8090/`** in your browser for **Felsic Studio** (live Dual-GPU telemetry, `Cross <-> Split` switch, `Klein 9B` image generation, Chat proxy, and Jobs log).

**Build & Run Unit Tests manually:**
```powershell
cmake -S . -B build -DFELSIC_ENABLE_CUDA=ON -DFELSIC_BUILD_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

---

## Roadmap

- [x] **Phase 0 — Foundations**: Repository layout, dual-zone licensing (`LICENSE` + `LICENSE-KERNELS`), brand identity, CMake CUDA build, `felsicd` GPU probe & `split`/`cross` scheduler skeleton.
- [x] **Phase 1 — Testable POC Daemon & Native Desktop App**: Submodule aligned on `Niko1221/Strata` `v0.2.47` (`cobra91/Strata-DualGPU`), thread-safe VRAM leases, `StrataBridge` HTTP proxy, async `Klein 9B` POC adapter pinned to Media GPU, calm beginner-friendly **Tauri v2 Desktop App** (`felsic-studio.exe`, `3.63 MiB`, Windows & Linux), CTest suite, and `.ps1`/`.sh` build/launch scripts.
- [ ] **Phase 2 — `MiniCPM-o 5.5` Custom Omni Engine (Priority #1)**: Native `35B-A3B` full-duplex engine (`engines/omni/`, `AGPL-3.0 + Sec. 7(b)`) + custom MoE / `LES 2.0` CUDA kernels strictly inside `kernels/` (`LICENSE-KERNELS`, zero MIT code).
- [x] **Phase 3 — Native Image Engine (`Klein 9B`)**: In-process C++/CUDA DiT/VAE pipeline (`engines/image/`) + custom kernels replacing the POC `sd-cli` adapter (performance optimizations tracked in #31).
- [x] **Phase 4 — Video (`H3`) & Full-Duplex Cross-Calls**: Native `H3` Image & Video+Audio pipeline (`engines/video/`, zero `sd-cli`) wired into `felsicd` API, Studio UI (`[Klein 9B | H3 Image]`, `Video` mode, live progress bar, per-GPU parallel workers), and inline chat cross-calls (`/image`, `/h3-image`, `/video`, `/h3-video`). Further perf tracked in #32; `MiniCPM-o 5.5` voice/omni tracked in Phase 2 (#4, #5, #6).

---

## Acknowledgments

Thank you to **Niko1221** and every **Strata** contributor for building the open-source LLM inference foundation that powers Felsic's text engine.  
Please keep [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) intact in any derivative work or deployment.
