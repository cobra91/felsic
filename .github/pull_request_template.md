## Summary
<!-- Briefly describe what changed and why. -->

## Pre-PR Quality Gate
- [ ] Mandatory copyright/SPDX headers present (`AGPL-3.0` for `core/`/`engines/`/`desktop/`/`tools/`, `LICENSE-KERNELS` for `kernels/`).
- [ ] **UI changes**: synced via `tools/sync-ui.ps1` / `tools/sync-ui.sh` (UTF-8 no BOM, `/assets/felsic-logo.png` preserved).
- [ ] **CUDA kernels**: tested nominal + edge cases (odd sizes / tail-warp / non-zero offset) with labelled `std::cout` output and `0 B stack / 0 B spills` in `-Xptxas=-v`.
- [ ] **Scripts (`tools/`)**: `.ps1` + `.sh` parity, verified relative paths (`Split-Path` / `dirname`), no silent error swallowing.
- [ ] **Verification**: all relevant `ctest` / benchmark commands executed on target hardware with exact output pasted below (no unmeasured numbers, no parasitic LaTeX).

## Verification
<!-- Paste real command output here. -->
