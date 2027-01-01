# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

<#
.SYNOPSIS
Bundles desktop/ui/{index.html,styles.css,locales/*.js,app.js} into core/include/felsic/studio_ui.hpp (UTF-8 no BOM, chunked <= 12 KiB for MSVC C2026).
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '..')
$UiDir = Join-Path $RepoRoot 'desktop/ui'
$SrcPath = Join-Path $UiDir 'index.html'
$StudioDst = Join-Path $RepoRoot 'core/include/felsic/studio_ui.hpp'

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

function Write-ChunkedHeader([string]$DstPath, [string]$Symbol, [string]$SourceDesc, [string]$Content) {
  $delim = 'FELSIC_UI_RAW'
  if ($Content.Contains(")$delim`"")) {
    throw "Delimiter )$delim`" found inside $SourceDesc"
  }
  $chunks = New-Object System.Collections.Generic.List[string]
  $sb = New-Object System.Text.StringBuilder
  $curBytes = 0
  $i = 0
  while ($i -lt $Content.Length) {
    $step = 1
    if ([char]::IsHighSurrogate($Content[$i]) -and ($i + 1 -lt $Content.Length) -and [char]::IsLowSurrogate($Content[$i + 1])) {
      $step = 2
    }
    $piece = $Content.Substring($i, $step)
    $b = $utf8NoBom.GetByteCount($piece)
    if (($curBytes + $b -gt 12000) -and ($sb.Length -gt 0)) {
      $chunks.Add($sb.ToString())
      $sb.Clear() | Out-Null
      $curBytes = 0
    }
    $sb.Append($piece) | Out-Null
    $curBytes += $b
    $i += $step
  }
  if ($sb.Length -gt 0) {
    $chunks.Add($sb.ToString())
  }

  $out = New-Object System.Collections.Generic.List[string]
  $out.Add('// Copyright (c) 2026 cobra91.')
  $out.Add('// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception')
  $out.Add('// See LICENSE and NOTICE in the repository root.')
  $out.Add("// Auto-synced from $SourceDesc via tools/sync-ui.{ps1,sh} (UTF-8 no BOM, chunked <= 12 KiB for MSVC C2026).")
  $out.Add('')
  $out.Add('#pragma once')
  $out.Add('')
  $out.Add('#include <string>')
  $out.Add('')
  $out.Add('namespace felsic::ui {')
  $out.Add("inline const std::string $Symbol =")
  for ($idx = 0; $idx -lt $chunks.Count; $idx++) {
    $prefix = if ($idx -eq 0) { '    std::string(' } else { '  + std::string(' }
    $suffix = if ($idx -eq ($chunks.Count - 1)) { ');' } else { ')' }
    $out.Add("$prefix" + "R`"$delim(" + $chunks[$idx] + ")$delim`"$suffix")
  }
  $out.Add('} // namespace felsic::ui')
  $out.Add('')
  [System.IO.File]::WriteAllText($DstPath, ($out -join "`n"), $utf8NoBom)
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

Write-ChunkedHeader $StudioDst 'kStudioHtml' 'desktop/ui/*' $html
Write-Host "[sync-ui] Bundled desktop/ui/* -> $StudioDst (UTF-8 no BOM, chunked <= 12 KiB)"
