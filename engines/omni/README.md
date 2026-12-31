# engines/omni — MiniCPM-o 5.5 (Primary Custom Target)

**License:** `AGPL-3.0-only` + Section 7(b) Attribution ([LICENSE](../../LICENSE))  
**Custom CUDA Kernels:** `kernels/` under `LICENSE-KERNELS` (Source-Available — All Rights Reserved)

`openbmb/MiniCPM-o-5_5` is **NOT** part of upstream Strata. All runtime logic, TDM full-duplex scheduling, and custom CUDA kernels (`LES 2.0` lookahead expert scheduling, MoE 35B-A3B SM120/SM89 kernels, audio/vision integration) live strictly inside **Felsic** (`engines/omni/` + `kernels/`), never inside `third_party/strata/`.

## Target Architecture (`openbmb/MiniCPM-o-5_5`, Apache 2.0)
- **Backbone**: 35B-A3B Sparse MoE (~3B active, 40 layers)
- **Modalities**: Native full-duplex text, vision (SigLIP), continuous audio input, TTS speech output, and tool calling on a unified Time-Division Multiplexing (TDM) timeline
- **Dual-GPU Placement (`RTX 5080 16 GiB` + `RTX 4060 Ti 16 GiB`)**:
  - **Split Mode (32 GiB VRAM)**: `Q4_K_M` (~21.2 GB main + vision/audio/TTS ≈ 23–25 GB total) fits fully in VRAM with headroom for KV cache.
  - **Cross Mode (`GPU 0`: Omni Agent / `GPU 1`: `Klein 9B` or `H3`)**: Hot experts + vision/audio/TTS pinned on `GPU 0`, cold experts streamed from RAM with Lookahead Expert Scheduling (`LES 2.0`) while `GPU 1` renders images/video concurrently.
