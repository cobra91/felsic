# engines/image — Klein 9B Pipeline (Phase 2 Target)

Native C++/CUDA image generation backend inside `felsicd`.

- **Phase 2**: Reference `Klein 9B` inference pipeline (GGUF / safetensors weight loader, DiT blocks, VAE decode) respecting `DeviceManager` VRAM leases, plus reproducible benchmark harness (`ms/step`, peak VRAM).
- **Phase 3**: Replace profiled hotspots with custom CUDA kernels from `kernels/` (`felsic_kernels`).
