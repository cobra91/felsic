#!/usr/bin/env bash
# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.
#
# Bundles desktop/ui/{index.html,styles.css,locales/*.js,app.js} into core/include/felsic/studio_ui.hpp (UTF-8 no BOM, chunked <= 12 KiB for MSVC C2026).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UI_DIR="${REPO_ROOT}/desktop/ui"
STUDIO_DST="${REPO_ROOT}/core/include/felsic/studio_ui.hpp"

if [[ ! -f "${UI_DIR}/index.html" ]]; then
  echo "Source UI file not found: ${UI_DIR}/index.html" >&2
  exit 1
fi

python3 - "${UI_DIR}" "${STUDIO_DST}" <<'PY'
import sys
from pathlib import Path

ui_dir = Path(sys.argv[1])
studio_dst = Path(sys.argv[2])

def read_norm(rel: str) -> str:
    p = ui_dir / rel
    if not p.is_file():
        raise SystemExit(f"Required UI asset not found: {p}")
    return p.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")

def emit_chunked_header(dst: Path, symbol: str, source_desc: str, content: str) -> None:
    delim = "FELSIC_UI_RAW"
    if f"){delim}\"" in content:
        raise SystemExit(f"Delimiter ){delim}\" found inside {source_desc}")
    # Chunk by UTF-8 byte budget <= 12000 bytes (MSVC C2026 limit is 16380 bytes per literal)
    chunks = []
    cur = []
    cur_bytes = 0
    for ch in content:
        b = len(ch.encode("utf-8"))
        if cur_bytes + b > 12000 and cur:
            chunks.append("".join(cur))
            cur = [ch]
            cur_bytes = b
        else:
            cur.append(ch)
            cur_bytes += b
    if cur:
        chunks.append("".join(cur))

    lines = [
        "// Copyright (c) 2026 cobra91.",
        "// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception",
        "// See LICENSE and NOTICE in the repository root.",
        f"// Auto-synced from {source_desc} via tools/sync-ui.{{ps1,sh}} (UTF-8 no BOM, chunked <= 12 KiB for MSVC C2026).",
        "",
        "#pragma once",
        "",
        "#include <string>",
        "",
        "namespace felsic::ui {",
        f"inline const std::string {symbol} =",
    ]
    for i, c in enumerate(chunks):
        prefix = "    std::string(" if i == 0 else "  + std::string("
        suffix = ");" if i == len(chunks) - 1 else ")"
        lines.append(f'{prefix}R"{delim}({c}){delim}"{suffix}')
    lines.append("} // namespace felsic::ui")
    lines.append("")
    dst.write_bytes("\n".join(lines).encode("utf-8"))

html = read_norm("index.html")
css = read_norm("styles.css")
en_js = read_norm("locales/en.js")
fr_js = read_norm("locales/fr.js")
es_js = read_norm("locales/es.js")
app_js = read_norm("app.js")

link_tag = '<link rel="stylesheet" href="styles.css" />'
if link_tag not in html:
    raise SystemExit("Stylesheet link tag not found in index.html")
html = html.replace(link_tag, f"<style>\n{css}</style>")

script_block = "\n".join([
    '<script src="locales/en.js"></script>',
    '<script src="locales/fr.js"></script>',
    '<script src="locales/es.js"></script>',
    '<script src="app.js"></script>',
])
if script_block not in html:
    raise SystemExit("Script block not found in index.html")
bundled_js = f"{en_js}\n{fr_js}\n{es_js}\n{app_js}"
html = html.replace(script_block, f"<script>\n{bundled_js}</script>")

old_logo = 'src="felsic-logo.png"'
new_logo = 'src="/assets/felsic-logo.png"'
if old_logo in html:
    html = html.replace(old_logo, new_logo)
elif new_logo not in html:
    raise SystemExit("Logo path pattern not found in index.html")

emit_chunked_header(studio_dst, "kStudioHtml", "desktop/ui/*", html)
print(f"[sync-ui] Bundled desktop/ui/* -> {studio_dst} (UTF-8 no BOM, chunked <= 12 KiB)")
PY
