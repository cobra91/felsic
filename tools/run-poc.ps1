# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

<#
.SYNOPSIS
  Launches the testable Felsic Studio POC daemon (felsicd) on Windows.
  Auto-detects local sd-cli.exe and Klein 9B model paths if present.
#>
param(
  [string]$ListenHost = "127.0.0.1",
  [int]$Port = 8090,
  [string]$Mode = "cross",
  [string]$StrataUrl = "",
  [string]$SdCli = "C:\Dev\router\sd-master-0a45f1e-bin-win-cuda12-x64\sd-cli.exe",
  [string]$KleinDit = "C:\Dev\router\sd_models\diffusion_models\flux-2-klein-9b-Q4_0.gguf",
  [string]$KleinTe = "C:\Dev\router\sd_models\text_encoders\flux2-klein-9b-uncensored-q4_k_m.gguf",
  [string]$KleinVae = "C:\Dev\router\sd_models\vae\ae.safetensors",
  [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Exe = Join-Path $RepoRoot "build\Release\felsicd.exe"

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

if ((Test-Path $SdCli) -and (Test-Path $KleinDit) -and (Test-Path $KleinTe) -and (Test-Path $KleinVae)) {
  Write-Host "Detected Klein 9B POC backend: $SdCli"
  $argsList += @(
    "--sd-cli", $SdCli,
    "--klein-dit", $KleinDit,
    "--klein-te", $KleinTe,
    "--klein-vae", $KleinVae
  )
} else {
  Write-Warning "Klein 9B binary/models not fully found; starting Studio without image generation backend."
}

& $Exe @argsList
