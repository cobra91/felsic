# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

<#
.SYNOPSIS
Bundles desktop/ui/{index.html,styles.css,locales/*.js,app.js} into core/include/felsic/studio_ui.hpp (UTF-8 no BOM).
Ensures the full license header and daemon-served /assets/felsic-logo.png path are preserved.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
$UiDir = Join-Path $RepoRoot 'desktop/ui'
$SrcPath = Join-Path $UiDir 'index.html'
$DstPath = Join-Path $RepoRoot 'core/include/felsic/studio_ui.hpp'

if (-not (Test-Path $SrcPath)) {
  throw "Source UI file not found: $SrcPath"
}

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
function Read-Normalized([string]$Path) {
  if (-not (Test-Path $Path)) {
    throw "Required UI asset not found: $Path"
  }
  return [System.IO.File]::ReadAllText($Path, $utf8NoBom).Replace("`r`n", "`n").Replace("`r", "`n")
}

$html = Read-Normalized $SrcPath
$css = Read-Normalized (Join-Path $UiDir 'styles.css')
$enJs = Read-Normalized (Join-Path $UiDir 'locales/en.js')
$frJs = Read-Normalized (Join-Path $UiDir 'locales/fr.js')
$esJs = Read-Normalized (Join-Path $UiDir 'locales/es.js')
$appJs = Read-Normalized (Join-Path $UiDir 'app.js')

$linkTag = '<link rel="stylesheet" href="styles.css" />'
if (-not $html.Contains($linkTag)) {
  throw "Stylesheet link tag not found in $SrcPath"
}
$html = $html.Replace($linkTag, "<style>`n$css</style>")

$scriptBlock = @(
  '<script src="locales/en.js"></script>',
  '<script src="locales/fr.js"></script>',
  '<script src="locales/es.js"></script>',
  '<script src="app.js"></script>'
) -join "`n"
if (-not $html.Contains($scriptBlock)) {
  throw "Script block not found in $SrcPath"
}
$bundledJs = "$enJs`n$frJs`n$esJs`n$appJs"
$html = $html.Replace($scriptBlock, "<script>`n$bundledJs</script>")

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
  '// Auto-synced from desktop/ui/* via tools/sync-ui.{ps1,sh} (UTF-8 no BOM).',
  '',
  '#pragma once',
  '',
  'namespace felsic::ui {',
  'inline constexpr const char* kStudioHtml = R"FELSIC_UI('
) -join "`n"

$footer = ")FELSIC_UI`";`n} // namespace felsic::ui`n"
[System.IO.File]::WriteAllText($DstPath, $header + $html + $footer, $utf8NoBom)
Write-Host "[sync-ui] Bundled desktop/ui/* -> $DstPath (UTF-8 no BOM, /assets/felsic-logo.png)"
