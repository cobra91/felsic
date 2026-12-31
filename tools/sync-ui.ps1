# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

<#
.SYNOPSIS
Syncs desktop/ui/index.html into core/include/felsic/studio_ui.hpp (UTF-8 no BOM).
Ensures the full license header and daemon-served /assets/felsic-logo.png path are preserved.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
$SrcPath = Join-Path $RepoRoot 'desktop/ui/index.html'
$DstPath = Join-Path $RepoRoot 'core/include/felsic/studio_ui.hpp'

if (-not (Test-Path $SrcPath)) {
  throw "Source UI file not found: $SrcPath"
}

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$html = [System.IO.File]::ReadAllText($SrcPath, $utf8NoBom)
$html = $html.Replace("`r`n", "`n").Replace("`r", "`n")
$oldLogo = 'src="felsic-logo.png"'
$newLogo = 'src="/assets/felsic-logo.png"'
if ($html.Contains($oldLogo)) {
  $html = $html.Replace($oldLogo, $newLogo)
} elseif (-not $html.Contains($newLogo)) {
  throw "Logo path pattern not found in $SrcPath"
}

$header = @(
  '// Copyright (c) 2026 cobra91.',
  '// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception',
  '// See LICENSE and NOTICE in the repository root.',
  '// Auto-synced from desktop/ui/index.html via tools/sync-ui.{ps1,sh} (UTF-8 no BOM).',
  '',
  '#pragma once',
  '',
  'namespace felsic::ui {',
  'inline constexpr const char* kStudioHtml = R"FELSIC_UI('
) -join "`n"

$footer = ")FELSIC_UI`";`n} // namespace felsic::ui`n"
[System.IO.File]::WriteAllText($DstPath, $header + $html + $footer, $utf8NoBom)
Write-Host "[sync-ui] Synced $SrcPath -> $DstPath (UTF-8 no BOM, /assets/felsic-logo.png)"
