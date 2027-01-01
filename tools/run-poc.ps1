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
  [string]$DuplexUrl = "",
  [string]$Endpoint = "",
  [string]$KleinDit = "C:\Dev\router\sd_models\diffusion_models\flux-2-klein-9b-Q4_0.gguf",
  [string]$KleinTe = "C:\Dev\router\sd_models\text_encoders\flux2-klein-9b-uncensored-q4_k_m.gguf",
  [string]$KleinVae = "C:\Dev\router\sd_models\vae\ae.safetensors",
  [string]$H3ImgDit = "C:\Dev\router\sd_models\diffusion_models\minimax_h3_image_pruned-UD-Q2_K_XL.gguf",
  [string]$H3VidDit = "C:\Dev\router\sd_models\diffusion_models\minimax_h3_fl2va_turbo_8step_v1.0-Q4_K_M.gguf",
  [string]$H3Te = "C:\Dev\router\sd_models\text_encoders\Qwen3-VL-32B-Ultra-Heretic-H3-L0-49-IQ2_XXS.gguf",
  [string]$H3ImgVae = "C:\Dev\router\sd_models\vae\minimax_h3_image_vae_fp16.safetensors",
  [string]$H3VidVae = "C:\Dev\router\sd_models\vae\minimax_h3_video_vae_fp16.safetensors",
  [string]$H3AudioVae = "C:\Dev\router\sd_models\vae\minimax_h3_audio_vae_fp32.safetensors",
  [string]$Ffmpeg = "C:\Dev\router\ffmpeg\ffmpeg-master-latest-win64-gpl\bin\ffmpeg.exe",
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
if ($DuplexUrl) {
  $argsList += @("--duplex-url", $DuplexUrl)
}
if ($Endpoint) {
  $argsList += @("--endpoint", $Endpoint)
}

if ((Test-Path $KleinDit) -and (Test-Path $KleinTe) -and (Test-Path $KleinVae)) {
  Write-Host "Detected native Klein 9B models (zero sd-cli)"
  $argsList += @(
    "--klein-dit", $KleinDit,
    "--klein-te", $KleinTe,
    "--klein-vae", $KleinVae
  )
} else {
  Write-Warning "Klein 9B models not fully found; starting Studio without native image backend."
}

if ((Test-Path $H3Te) -and ((Test-Path $H3ImgDit) -or (Test-Path $H3VidDit))) {
  Write-Host "Detected MiniMax H3 image/video models (native loader, zero sd-cli)"
  $argsList += @("--h3-te", $H3Te)
  if ((Test-Path $H3ImgDit) -and (Test-Path $H3ImgVae)) {
    $argsList += @("--h3-img-dit", $H3ImgDit, "--h3-img-vae", $H3ImgVae)
  }
  if ((Test-Path $H3VidDit) -and (Test-Path $H3VidVae)) {
    $argsList += @("--h3-vid-dit", $H3VidDit, "--h3-vid-vae", $H3VidVae)
  }
  if (Test-Path $H3AudioVae) {
    $argsList += @("--h3-audio-vae", $H3AudioVae)
  }
  if (Test-Path $Ffmpeg) {
    $argsList += @("--ffmpeg", $Ffmpeg)
  }
}

& $Exe @argsList
