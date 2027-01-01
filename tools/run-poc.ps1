# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

<#
.SYNOPSIS
  Launches the testable Felsic Studio POC daemon (felsicd) on Windows.
  Auto-detects local native Klein 9B model paths if present (zero sd-cli required).
#>
param(
  [string]$ListenHost = "127.0.0.1",
  [int]$Port = 8090,
  [string]$Mode = "cross",
  [string]$StrataUrl = "",
  [string]$StrataApiKey = "",
  [string]$KleinDit = "C:\Dev\router\sd_models\diffusion_models\flux-2-klein-9b-Q4_0.gguf",
  [string]$KleinTe = "C:\Dev\router\sd_models\text_encoders\flux2-klein-9b-uncensored-q4_k_m.gguf",
  [string]$KleinVae = "C:\Dev\router\sd_models\vae\ae.safetensors",
  [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Exe = Join-Path $RepoRoot "build-strata\Release\felsicd.exe"
if (-not (Test-Path $Exe)) {
  $Exe = Join-Path $RepoRoot "build\Release\felsicd.exe"
}

if (-not (Test-Path $Exe)) {
  Write-Host "felsicd.exe not found. Building with CUDA..."
  cmake -S $RepoRoot -B (Join-Path $RepoRoot "build") -DFELSIC_ENABLE_CUDA=ON
  cmake --build (Join-Path $RepoRoot "build") --config Release
}

if (-not $OutputDir) {
  $OutputDir = Join-Path $RepoRoot "outputs"
}

$argsList = @(
  "--serve",
  "--host", $ListenHost,
  "--port", "$Port",
  "--mode", $Mode,
  "--logo-path", (Join-Path $RepoRoot "assets\felsic-logo.png"),
  "--output-dir", $OutputDir
)

if ($StrataUrl) {
  $argsList += @("--strata-url", $StrataUrl)
}
if ($StrataApiKey) {
  $env:FELSIC_STRATA_API_KEY = $StrataApiKey
}

if ((Test-Path $KleinDit) -and (Test-Path $KleinTe) -and (Test-Path $KleinVae)) {
  Write-Host "Detected native Klein 9B models (zero sd-cli)"
  $argsList += @(
    "--klein-dit", $KleinDit,
    "--klein-te", $KleinTe,
    "--klein-vae", $KleinVae
  )
} else {
  Write-Warning "Klein 9B models not fully found; starting Studio without image generation backend."
}

& $Exe @argsList
