---
name: pre-commit-review
description: Read-only, fresh-context pre-commit code review checklist for Felsic. Run on `git diff` before every `git commit` / `git push` to catch critical and warning issues locally before triggering CI or external review bots.
---

# Pre-Commit Fresh-Context Code Review

Run this review in a **fresh-context subagent** (no prior conversation context) on `git diff` before committing or pushing.

## Constraints
- **READ-ONLY**: do not edit files, commit, push, or run build commands.
- **Changed lines only**: flag real issues in changed code or directly caused by it.
- **All issues in ONE pass**: do not hold findings back.
- **Verify before flagging**: read the actual file lines before reporting an issue.

## Checklist (Felsic-specific)

### 1. Security (Critical / Warning)
- **URL & HTTP handling**: strict parsing (no prefix matching like `rfind("http://127.0.0.1", 0)`), exact host allow-list (`127.0.0.1`, `localhost`, `::1`), reject control chars (`<= 0x20`, `0x7F`, `\`), cap length.
- **CORS `*` / Unauthenticated API**: never expose absolute local filesystem paths (`binary_path`, `HOME`, `LOCALAPPDATA`) in public JSON responses.
- **UI XSS / URLs**: validate `https://` before placing dynamic URLs into `href`; escape all interpolated text with `escapeHtml()`; zero inline event handlers (`onclick=`, etc.) for Tauri CSP.

### 2. Concurrency & Robustness (Warning)
- `HttpServer` handles connections on detached `std::thread`s: any mutable member accessed across requests (`StrataBridge`, `DeviceManager`, `Scheduler`) MUST be guarded by `std::mutex`.
- `std::filesystem` calls (`current_path`, `exists`, `is_regular_file`) MUST use `std::error_code` overloads (never throw across HTTP handlers).
- Socket timeouts: do not rely on `SO_RCVTIMEO`/`SO_SNDTIMEO` to bound a blocking `connect()`.

### 3. Honest API / UI Contracts (Warning)
- Never return `202 Accepted` unless a background task/process was actually started.
- Every non-200 status returned by an endpoint must have an explicit, accurate branch in the UI.
- Re-check callers when changing a function signature or removing a field/key (no dead i18n keys, no undefined CSS classes).

### 4. i18n, Accessibility & UX (Suggestion / Nitpick)
- All visible strings translated across **EN / FR / ES** (no hardcoded English leftovers like `'Coming soon'`).
- Dynamic status/feedback spans use `role="status" aria-live="polite"`.
- Disable action buttons while a `fetch()` is in flight to prevent double-submit races.
- Re-render the active view when switching language without destroying in-flight generations.
- Verify `core/include/felsic/studio_ui.hpp` is in sync with `desktop/ui/index.html` (`tools/sync-ui.ps1`).

### 5. Repo Rules (`AGENTS.md`)
- Dual-zone license headers on new files (`AGPL-3.0-only` in `core/engines/desktop`, `LICENSE-KERNELS` in `kernels/`).
- Cross-platform: Windows and Linux.

## Output Format
Return a concise list grouped by severity (`critical`, `warning`, `suggestion`, `nitpick`), with `file:line`, problem, and exact 1-line fix.
End with `PASS` (0 critical, 0 warning) or `FAIL` (must fix locally before pushing).
