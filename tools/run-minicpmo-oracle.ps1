# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

<#
.SYNOPSIS
  Starts the temporary llama.cpp-omni reference server (oracle) for MiniCPM-o 5.5
  with verified LES 2.0 / full-duplex voice environment variables.
#>
param(
  [string]$ServerExe = "C:\Dev\llama.cpp-omni\build\bin\Release\llama-omni-server.exe",
  [string]$ModelPath = "E:\FelsicModels\minicpm-o-5.5\MiniCPM-o-5_5-mix_q3gud_im.gguf",
  [string]$OutputDir = "E:\FelsicModels\minicpm-o-5.5\output",
  [int]$Port = 19095,
  [int]$ContextSize = 8192
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $ServerExe)) {
  Write-Error "llama-omni-server.exe not found at $ServerExe"
  exit 1
}
if (-not (Test-Path $ModelPath)) {
  Write-Error "Model not found at $ModelPath"
  exit 1
}

# Check free VRAM across GPUs before starting (optional, matches .sh sibling)
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
  $gpus = nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader,nounits
  Write-Host "Current GPU VRAM status:"
  $gpus | ForEach-Object { Write-Host "  $_" }
} else {
  Write-Host "nvidia-smi not found; skipping VRAM check."
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

# Verified LES 2.0 + full-duplex voice tuning (OpenSQZ/MiniCPM-V-CookBook)
$envVars = @{
  OMNI_TTS_RETRY_FIRST          = "1"
  LLAMA_MOE_KEEP_DECODE         = "1"
  LLAMA_MOE_LOOKAHEAD_PREFETCH  = "1"
  LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH = "8"
  LLAMA_MOE_IO_THREADS          = "8"
  LLAMA_MOE_F_NOCACHE           = "0"
  OMNI_O5_EAGER_PCM             = "1"
  OMNI_O5_AUDIO_GRACE_MS        = "120"
  OMNI_O5_REQUIRE_PROMPT_CACHE  = "1"
}

$prevEnv = @{}
foreach ($k in $envVars.Keys) {
  $prevEnv[$k] = [Environment]::GetEnvironmentVariable($k, "Process")
  [Environment]::SetEnvironmentVariable($k, $envVars[$k], "Process")
}

Write-Host "`nStarting llama-omni-server on http://127.0.0.1:$Port ..."
Write-Host "Once healthy, initialize omni context with:"
Write-Host "  curl.exe -X POST http://127.0.0.1:$Port/v1/stream/omni_init -H `"Content-Type: application/json`" -d `"{`\`"media_type`\`":2,`\`"duplex_mode`\`":true,`\`"use_tts`\`":true,`\`"fc_mode`\`":false,`\`"output_dir`\`":`\`"$($OutputDir -replace '\\','/')`\`"}`""

# Walk 4 parents from <root>\build\bin\Release\llama-omni-server.exe -> <root>
$serverRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $ServerExe)))
Push-Location $serverRoot
try {
  & $ServerExe `
    -m $ModelPath `
    -ngl 99 `
    -c $ContextSize `
    -b 2048 `
    -ub 512 `
    -t 8 `
    --seed 123 `
    --host 127.0.0.1 `
    --port $Port
} finally {
  Pop-Location
  foreach ($k in $prevEnv.Keys) {
    [Environment]::SetEnvironmentVariable($k, $prevEnv[$k], "Process")
  }
}
