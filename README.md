<div align="center">

<img src="assets/felsic-logo.png" alt="Felsic Logo" width="168" />

# Felsic

**Native C++/CUDA Dual-GPU Multimodal Inference Engine & Desktop Studio**

LLM (via Strata) · Image (`Klein 9B`) · Video (`H3`) — unified under one VRAM arbiter.

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus)](CMakeLists.txt)
[![CUDA](https://img.shields.io/badge/CUDA-13.5-76B900?style=flat-square&logo=nvidia)](CMakeLists.txt)
[![License: AGPL-3.0](https://img.shields.io/badge/Core-AGPL--3.0%20%2B%20Sec.%207(b)-blue?style=flat-square)](LICENSE)
[![Kernels: Source-Available](https://img.shields.io/badge/Kernels-Source--Available-F59E0B?style=flat-square)](LICENSE-KERNELS)
[![Upstream: Strata MIT](https://img.shields.io/badge/Upstream-Strata%20(MIT)-38BDF8?style=flat-square)](THIRD_PARTY_NOTICES.md)

*Built by **cobra91**, standing on the shoulders of [Strata](https://github.com/Niko1221/Strata) — full credit to Niko1221 and the Strata contributors.*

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

## Verified Hardware Probe (Phase 0)

Verified empirically on Windows 11 with **MSVC 19.51** and **CUDA 13.5.79** (`.\build\Release\felsicd.exe --check-gpus`):

| Device | Detected Name | Free / Total VRAM | `cross` Mode Routing | `split` Mode Routing |
| --- | --- | --- | --- | --- |
| `GPU 0` | NVIDIA GeForce RTX 5080 | 14.63 / 15.89 GiB | `Chat` (`routed_to_llm_gpu`) | `Chat` (`routed_to_llm_gpu`) |
| `GPU 1` | NVIDIA GeForce RTX 4060 Ti | 14.88 / 16.00 GiB | `Image` (`routed_to_media_gpu`) | Blocked (`split_mode_active_switch_to_cross_required`) |

---

## Repository Layout & Dual-Zone Licensing

Felsic enforces clear licensing boundaries to protect original engineering work and preserve mandatory credit:

| Path | License | Terms |
| --- | --- | --- |
| `core/`, `engines/`, `desktop/`, `docs/` | **AGPL-3.0-only** + Section 7(b) Attribution + Kernel Linking Exception ([LICENSE](LICENSE)) | Strong copyleft open-source. Mandatory visible attribution (`NOTICE`, CLI version banner, UI). Cannot be absorbed into MIT, Apache-2.0, or closed-source engines. |
| `kernels/` | **Source-Available — All Rights Reserved** ([LICENSE-KERNELS](LICENSE-KERNELS)) | Public for inspection and personal local builds inside Felsic only. Extracting, porting, or reusing these kernels in any other engine (commercial or open-source) is prohibited without written permission. |
| `third_party/strata/` | **MIT** ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)) | Upstream Strata license and copyright preserved intact. |

---

## Quick Start (Phase 0)

Prerequisites: **CMake 3.24+**, **MSVC (C++20)**, and **NVIDIA CUDA Toolkit**.

```powershell
cmake -S . -B build -DFELSIC_ENABLE_CUDA=ON
cmake --build build --config Release
.\build\Release\felsicd.exe --check-gpus --mode cross
.\build\Release\felsicd.exe --check-gpus --mode split
```

---

## Roadmap

- [x] **Phase 0 — Foundations**: Repository layout, dual-zone licensing (`LICENSE` + `LICENSE-KERNELS`), brand identity, CMake CUDA build, `felsicd` GPU probe & `split`/`cross` scheduler skeleton.
- [ ] **Phase 1 — Unified Daemon & LLM Bridge**: Submodule integration (`cobra91/Strata-DualGPU`), VRAM lease accounting, local HTTP/WS API (`/v1/chat/completions`, `/v1/images/generations`, `/v1/system/gpus`).
- [ ] **Phase 2 — First Image Engine (`Klein 9B`)**: Native reference pipeline inside `felsicd` with deterministic benchmark harness (`ms/step`, peak VRAM).
- [ ] **Phase 3 — Custom CUDA Kernels**: Profile `Klein 9B` hotspots and land empirically verified kernels in `kernels/`.
- [ ] **Phase 4 — Desktop Studio & Video (`H3`)**: Tauri UI (Chat / Image / Video + Dual-GPU bar + inline Chat → Media cross-calls) and `H3` video pipeline.

---

## Acknowledgments

Thank you to **Niko1221** and every **Strata** contributor for building the open-source LLM inference foundation that powers Felsic's text engine.  
Please keep [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) intact in any derivative work or deployment.
