# AGENTS.md — Felsic Project Rules

Single source of truth for any AI agent or contributor working on **Felsic** (`cobra91/felsic`).

## 1. Dual-Zone Licensing Boundaries (NON-NEGOTIABLE)
- **Never mix licenses across folders.**
  - `core/`, `engines/`, `desktop/`, `docs/`, `tools/`, root CMake: **`AGPL-3.0-only` + Section 7(b) Attribution + Kernel Linking Exception** ([LICENSE](LICENSE)).
  - `kernels/`: **`Source-Available — All Rights Reserved`** ([LICENSE-KERNELS](LICENSE-KERNELS)).
    - **ALL new original custom CUDA kernels** (`Klein 9B`, `H3`, etc.) MUST live in `kernels/`, never inside `third_party/strata/`.
    - **Reference reading vs. raw copy-paste**: reading MIT/open-source references (`third_party/strata/`, `ggml`, `llama.cpp`, etc.) to verify exact math specs, tensor layouts, or binary quantization formats (e.g. `IQ2_XXS`, `Q2_K`, RoPE conventions) is **allowed and encouraged** — **never raw copy-paste** external source code into `kernels/`. Re-implement cleanly from the verified specification inside `kernels/`.
  - `third_party/strata/`: **`MIT`** (upstream Strata by `Niko1221` and contributors — preserve [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [NOTICE](NOTICE)).
- **Mandatory file headers** on every new source file:
  - In `core/`, `engines/`, `desktop/`:
    ```cpp
    // Copyright (c) 2026 cobra91.
    // SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
    // See LICENSE and NOTICE in the repository root.
    ```
  - In `kernels/`:
    ```cpp
    // Copyright (c) 2026 cobra91. All rights reserved.
    // Governed strictly by LICENSE-KERNELS (Source-Available — No extraction or reuse outside Felsic).
    ```
- Never remove, shorten, or hide attribution in `NOTICE`, `THIRD_PARTY_NOTICES.md`, `felsicd --version`, API headers, or desktop UI About/footer.

## 2. Submodule & Upstream Sync Discipline (`third_party/strata/`)
- Submodule points to **`cobra91/Strata-DualGPU`** on branch **`main`** (for v0.1/POC), keeping `Niko1221/Strata` as `upstream` remote.
- **Keep diff footprint near zero inside `third_party/strata/`**: only minimal C++/CMake bridge hooks needed by `felsicd`. No Felsic UI, no scheduler logic, no image/video kernels inside Strata files.
- Branch rule in `third_party/strata/`: keep a clean fast-forward mirror of `upstream/main`, and rebase Felsic integration commits on top of it using **`tools/sync-strata.ps1`** (Windows) or **`tools/sync-strata.sh`** (Linux).
- When porting lab code from `cobra91/Strata-DualGPU` branches: port **100% ISO** — never simplify conditional GPU/VRAM logic into global constants or hacks.

## 3. Empirical Verification Before Any Published Claim
- **Every metric, throughput (`tok/s`, `ms/step`), VRAM reading, or benchmark** cited in `README.md`, docs, commits, PRs, or release notes MUST be **measured empirically at least once** on target hardware (`RTX 5080` / `RTX 4060 Ti`).
- Never extrapolate, round speculatively, or publish placeholder performance numbers.
- No parasitic LaTeX syntax in GitHub Markdown (`README.md`, PR bodies, issues).

## 4. Architecture, Cross-Platform, UX & Build Discipline
- **UI Rule (Beginner-First + Zero Dead Controls):** Default UI view must stay minimal and beginner-friendly (no GPU jargon, no raw numeric flags, no dead/placeholder buttons). Technical controls (`Monitor`, VRAM leases, `cross <-> split`, `Tasks`, `Width/Height/Steps/Seed`) belong exclusively behind the persisted **`Expert mode`** toggle.
- **Minimum OS support: Windows and Linux.** Every new helper script in `tools/` MUST ship in both PowerShell (`.ps1`) and POSIX/Bash (`.sh`), and all C++/CUDA code must stay portable (no unguarded Windows-only APIs).
- Single-process daemon (`felsicd`) owns all GPU VRAM budgets through `DeviceManager` (`Split`: `GPU 0+1 -> LLM` | `Cross`: `GPU 0 -> LLM`, `GPU 1 -> Image/Video`).
- Check for official prebuilt releases before compiling third-party dependencies from source, unless testing unpublished commits or local changes.
- Target rollout order:
  1. **Phase 0**: Foundations & build (done)
  2. **Phase 1**: Unified `felsicd` daemon, VRAM leases, HTTP API, Strata bridge, native Tauri v2 desktop app (`desktop/`) (done)
  3. **Phase 2 (Priority #1 Custom Engine)**: **`engines/omni/` — `MiniCPM-o 5.5` (35B-A3B full-duplex omni-modal)** + custom MoE / `LES 2.0` CUDA kernels strictly inside `kernels/` (`LICENSE-KERNELS`, zero MIT code!)
  4. **Phase 3**: Native `Klein 9B` image pipeline (`engines/image/`) + custom DiT/VAE CUDA kernels in `kernels/` (replacing POC `sd-cli` adapter)
  5. **Phase 4**: `H3` video pipeline (`engines/video/`) & inline voice/chat -> media cross-calls in Tauri Desktop Studio

## 5. Never Commit
- Model weights (`*.gguf`, `*.safetensors`, `*.bin`, `*.pt`, `*.pth`, `models/`), secrets, tokens, or build artifacts (`build/`).

## 6. Pre-PR Quality Gate & Review Policy
- **UI sync**: never regenerate `core/include/felsic/studio_ui.hpp` with ad-hoc inline commands. Always run **`tools/sync-ui.ps1`** (Windows) or **`tools/sync-ui.sh`** (Linux) to guarantee the full copyright header, UTF-8 without BOM, and `/assets/felsic-logo.png`.
- **CUDA kernels**: every new kernel PR must include nominal + edge-case parity tests (odd sizes, tail-warp, masked dims, non-zero mean offsets for normalizations) with labelled `std::cout` lines and verified `0 B stack / 0 B spills`.
- **Scripts (`tools/`)**: verify every computed path (`Split-Path`, `dirname`) and error-handling branch (null HTTP response, explicit status codes rather than accepting `404` as a security-guard pass) before opening a PR.
- **Merge discipline**: address every `critical` and `warning` finding before merge. Future optimization suggestions (e.g., shared-memory tiling variants) belong in follow-up issues rather than blocking already-correct v1 PRs.
- **Pre-commit fresh-context code review (mandatory)**: before every `git commit` / `git push`, run a fast code review on `git diff` using a **fresh-context subagent** (without prior conversation context) to catch real bugs, security/portability issues, misleading status codes, and rule violations before triggering CI or review bots. Fix every `critical` and `warning` finding locally before pushing.
