# MiniCPM-o 5.5 — Native Zero-GGML Blueprint (Felsic)

Inspired directly by the proven collaboration pattern on **`Niko1221/Strata#10138`** (`nemochonk` by `RubenTorney` & contributors), adapted cleanly to **Felsic's dual-zone licensing** (`AGPL-3.0 + Sec. 7(b)` in `engines/omni/`, **`LICENSE-KERNELS` Source-Available** in `kernels/` — zero MIT leak).

## 1. Core Engineering Principles (from `Strata#10138`)
- **Zero-GGML runtime**: parse GGUF directly (`engines/omni/src/gguf_reader.cpp`), dispatch straight into Felsic CUDA/CPU kernels.
- **Zero stack / zero register spills** on hot kernels (`-Xptxas=-v` audited before landing).
- **Exact FP32 parity oracle FIRST** (via `.agents/skills/felsic-cuda-kernel/SKILL.md` + `tests/kernels_bench.cpp`).
- **Triple-SM native build by default**: `sm_86` (`RTX 3070/3090`, Ampere) + `sm_89` (`RTX 4060 Ti`, Ada) + `sm_120` (`RTX 5080`, Blackwell), ready to expand to `sm_75;80;90;120a` and optional HIP/SYCL later.
- **Every benchmark cited must be empirically measured** on target hardware.

## 2. Module Mapping (`nemochonk` -> `Felsic`)

| `nemochonk` (`Strata#10138`) | Felsic Module | License Zone | Status |
| --- | --- | --- | --- |
| `nc_config.hpp` | `engines/omni/include/felsic/omni/config.hpp` | `AGPL-3.0 + Sec. 7(b)` | Done |
| `nc_gguf.hpp` | `engines/omni/include/felsic/omni/gguf_reader.hpp` / `.cpp` | `AGPL-3.0 + Sec. 7(b)` | Done |
| `nc_kernels.cu` / `nc_kquant_kernels.cu` | `kernels/src/omni_ops.cu` *(next: `omni_gdn.cu`, `omni_kquant.cu`, `omni_attn.cu`)* | **`LICENSE-KERNELS`** | Started (`RMSNorm`, `SwiGLU`, `MoE Top-8`) |
| Elastic / pinned-ring LRU | `kernels/src/omni_les.cpp` *(next: async pinned-ring + `LES 2.0` stream)* | **`LICENSE-KERNELS`** | Planner done |
| `nc_cpu_mxfp4*.cpp` | `engines/omni/src/cpu_expert_pool.cpp` | `AGPL-3.0 + Sec. 7(b)` | Planned |
| `nc_engine.cu/.hpp` | `engines/omni/src/omni_engine.cu/.hpp` *(40L = 30 GDN + 10 full + 256E top-8 + 1 MTP)* | `AGPL-3.0 + Sec. 7(b)` | Planned |
| `nc_mmproj.hpp` | `engines/omni/src/sidecars/` *(MiniCPMV 4.7, Whisper-med, MiniCPMTTS, Token2Wav)* | `AGPL-3.0 + Sec. 7(b)` | Planned |
| `nc_sampling.hpp` | `engines/omni/src/sampling.cpp` *(+ TDM full-duplex protocol)* | `AGPL-3.0 + Sec. 7(b)` | Planned |
| `nc_http_server.hpp` | `core/src/http_server.cpp` *(+ `/v1/realtime` WS later)* | `AGPL-3.0 + Sec. 7(b)` | Done (HTTP POC) |
| `nc_unit_test.cpp` | `tests/core_tests.cpp` + `tests/kernels_bench.cpp` | `AGPL-3.0` / `LICENSE-KERNELS` | Done (live on 2 GPUs) |

## 3. Recommended Duo Split (`cobra91` + `RubenTorney`)

1. **Track A — Quantized Kernels & Dual-GPU (`kernels/`)**:
   - Inspect exact GGML tensor types inside `MiniCPM-o-5_5-mix_q3gud_im.gguf` via `felsic_omni_inspect.exe`.
   - Implement exact on-the-fly dequant GEMV/GEMM kernels for the quant types actually used in `mix_q3gud_im` and `Q4_K_M`.
   - Build **GDN linear-attention recurrence** (30 of 40 layers, zero-smem warp-vectorized pattern from `nemochonk`) and **Full Attention + interleaved MRoPE `[11, 11, 10]`** (10 of 40 layers).
   - Wire **`LES 2.0`** async pinned-ring prefetch (`GPU 0` `16 GiB` Cross mode) + **`Split` (`32 GiB`)** full-VRAM mode.

2. **Track B — Engine Orchestration, Tokenizer & Omni Sidecars (`engines/omni/`)**:
   - Exact tokenizer & chat template loader (from GGUF metadata, vocab `248168`).
   - Full 40-layer forward pass (`omni_engine`) matching PyTorch/HF logits oracle on greedy test prompts.
   - Sidecar loaders: `vision` (`1.03 GiB`), `audio` (`0.59 GiB`), `tts` + `projector` (`0.78 GiB`), `token2wav` (`0.86 GiB`).
   - TDM full-duplex session loop + `POST /v1/chat/completions` & `WS /v1/realtime` hook into `felsicd` / `felsic-studio.exe`.

## 4. Target Milestones
- **M1 — Real GGUF Audit**: run `felsic_omni_inspect.exe` on `E:\FelsicModels\minicpm-o-5.5\*.gguf` and lock exact quant kernel list.
- **M2 — Text-Only First Token**: greedy decode parity for `qwen3_5_moe_text` (`40L`) inside `felsic_omni` (0 external libs).
- **M3 — Dual-GPU Split & Cross**: `Q4_K_M` full-VRAM (`32 GiB` Split) + `mix_q3gud_im` (`16 GiB` Cross + `LES 2.0` RAM streaming).
- **M4 — Vision + Audio In + TTS Out**: wire sidecars and live duplex mode inside `felsic-studio.exe`.
