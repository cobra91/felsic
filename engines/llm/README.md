# engines/llm — Strata Adapter

Bridges `felsicd` to the vendored Strata LLM engine (`third_party/strata/engine`).

- **Phase 1**: Load/unload lifecycle managed by `DeviceManager` (single-GPU in `Cross` mode, dual-GPU in `Split` mode), streaming `/v1/chat/completions`, and native cross-call tool hooks (`generate_image`, `generate_video`).
