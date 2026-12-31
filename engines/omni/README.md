# engines/omni — MiniCPM-o 5.5 (Primary Custom Target)

**License:** `AGPL-3.0-only` + Section 7(b) Attribution ([LICENSE](../../LICENSE))  
**Custom CUDA Kernels:** `kernels/` under `LICENSE-KERNELS` (Source-Available — All Rights Reserved)

`openbmb/MiniCPM-o-5_5` is **NOT** part of upstream Strata. All runtime logic, TDM full-duplex scheduling, and custom CUDA kernels (`LES 2.0` lookahead expert scheduling, MoE `35B-A3B` SM120/SM89 kernels, audio/vision integration) live strictly inside **Felsic** (`engines/omni/` + `kernels/`), never inside `third_party/strata/`.

## Verified Backbone (`openbmb/MiniCPM-o-5_5/config.json`)
- **Text Backbone**: `qwen3_5_moe_text` — **40 layers** (**30 `linear_attention` GDN** + **10 `full_attention`**, period 4)
- **Attention**: `16 Q / 2 KV` heads, `head_dim = 256`, `partial_rotary_factor = 0.25`, `mrope_section = [11, 11, 10]`
- **Sparse MoE**: **256 experts**, **top-8**, `hidden_size = 2048`, `moe_intermediate_size = 512`, `shared_expert_intermediate_size = 512`, `vocab_size = 248168`, `1 MTP` layer
- **Vision**: `minicpmv4_7_vision` (27 layers, `hidden_size = 1152`, `patch_size = 14`, `query_num = 64`)
- **Audio In**: `MiniCPMWhisperEncoder` (24 layers, `d_model = 1024`, `80 mel bins`)
- **TTS Out**: `minicpmtts` (20-layer Llama, `hidden_size = 768`, `12 heads`, `16 kHz`)

## Verified GGUF Sizes (`openbmb/MiniCPM-o-5_5-gguf`)
| Component | File | Exact Size | Recommendation |
| --- | --- | --- | --- |
| Main LLM (`mix_q3gud_im`) | `MiniCPM-o-5_5-mix_q3gud_im.gguf` | **`14.44 GiB`** (`15,504,013,792` B) | **16 GiB Cross Mode** (`RTX 5080`) with light LES 2.0 expert offload |
| Main LLM (`Q4_K_M`) | `MiniCPM-o-5_5-Q4_K_M.gguf` | **`19.71 GiB`** (`21,166,323,776` B) | **32 GiB Split Mode** (`5080 + 4060 Ti`, fits fully in VRAM) |
| Main LLM (`Q8_0`) | `MiniCPM-o-5_5-Q8_0.gguf` | **`34.37 GiB`** (`36,902,474,176` B) | Exceeds 32 GiB VRAM |
| Audio Encoder | `audio/MiniCPM-o-5_5-audio-F16.gguf` | **`0.59 GiB`** (`630,791,392` B) | Required for live listening |
| Vision Encoder | `vision/MiniCPM-o-5_5-vision-F16.gguf` | **`1.03 GiB`** (`1,106,898,496` B) | Required for live vision |
| TTS + Projector | `tts/MiniCPM-o-5_5-tts-F16.gguf` + `projector` | **`0.78 GiB`** (`841,529,696` B) | Required for speech output |
| Token2Wav (5 files) | `token2wav-gguf/*.gguf` | **`0.86 GiB`** (`917,944,256` B) | Required for waveform synthesis |
| **Total Sidecars** | | **`3.26 GiB`** | |

## Phase 2 Modules Implemented
- `include/felsic/omni/config.hpp` — verified geometry & HF byte constants
- `include/felsic/omni/gguf_reader.hpp` / `src/gguf_reader.cpp` — zero-dependency GGUF v2/v3 header & tensor-index reader
- `kernels/include/felsic_kernels/omni_les.hpp` / `kernels/src/omni_les.cpp` — `LES 2.0` VRAM vs RAM expert budget planner (`LICENSE-KERNELS`)
