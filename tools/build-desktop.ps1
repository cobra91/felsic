# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

<#
.SYNOPSIS
  Builds the native Felsic Studio desktop app (Tauri v2) + felsicd daemon on Windows.
#>
param(
  [switch]$Bundle
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$DesktopDir = Join-Path $RepoRoot "desktop"

# Ensure Rust cargo is on PATH in current shell session
$CargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if ((Test-Path $CargoBin) -and ($env:PATH -notlike "*$CargoBin*")) {
  $env:PATH = "$CargoBin;$env:PATH"
}

Write-Host "[1/3] Building felsicd daemon (CUDA)..."
cmake -S $RepoRoot -B (Join-Path $RepoRoot "build") -DFELSIC_ENABLE_CUDA=ON -DFELSIC_BUILD_TESTS=ON
cmake --build (Join-Path $RepoRoot "build") --config Release

Write-Host "[2/3] Installing desktop dependencies..."
Push-Location $DesktopDir
try {
  if (-not (Test-Path "node_modules")) {
    npm install
  }
  Write-Host "[3/3] Building native Tauri v2 app..."
  if ($Bundle) {
    npm run bundle
  } else {
    npm run build
  }
}
finally {
  Pop-Location
}

$AppExe = Join-Path $DesktopDir "src-tauri\target\release\felsic-studio.exe"
if (Test-Path $AppExe) {
  Write-Host "`nBuilt successfully: $AppExe"
}
