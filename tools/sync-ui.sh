#!/usr/bin/env bash
# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.
#
# Syncs desktop/ui/index.html into core/include/felsic/studio_ui.hpp (UTF-8 no BOM).
# Ensures the full license header and daemon-served /assets/felsic-logo.png path are preserved.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_PATH="${REPO_ROOT}/desktop/ui/index.html"
DST_PATH="${REPO_ROOT}/core/include/felsic/studio_ui.hpp"

if [[ ! -f "${SRC_PATH}" ]]; then
  echo "Source UI file not found: ${SRC_PATH}" >&2
  exit 1
fi

python3 - "${SRC_PATH}" "${DST_PATH}" <<'PY'
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])

html = src.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
old_logo = 'src="felsic-logo.png"'
new_logo = 'src="/assets/felsic-logo.png"'
if old_logo in html:
    html = html.replace(old_logo, new_logo)
elif new_logo not in html:
    raise SystemExit(f"Logo path pattern not found in {src}")

header = (
    "// Copyright (c) 2026 cobra91.\n"
    "// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception\n"
    "// See LICENSE and NOTICE in the repository root.\n"
    "// Auto-synced from desktop/ui/index.html via tools/sync-ui.{ps1,sh} (UTF-8 no BOM).\n"
    "\n"
    "#pragma once\n"
    "\n"
    "namespace felsic::ui {\n"
    'inline constexpr const char* kStudioHtml = R"FELSIC_UI('
)
footer = ')FELSIC_UI";\n} // namespace felsic::ui\n'
dst.write_text(header + html + footer, encoding="utf-8", newline="\n")
print(f"[sync-ui] Synced {src} -> {dst} (UTF-8 no BOM, /assets/felsic-logo.png)")
PY
