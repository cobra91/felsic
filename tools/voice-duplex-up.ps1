# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.
param(
  [int]$Port = 8080,
  [string]$FastUrl = "http://127.0.0.1:8081",
  [string]$FastModel = "Qwen3.5-4B-Q4_0.gguf",
  [string]$HeavyUrl = "",
  [string]$HeavyModel = "",
  [string]$Lang = "fr",
  [string]$VoiceName = "fr_FR-siwis-medium",
  [string]$AllowedOriginPorts = "8090"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { $env:TEMP }
$BaseDir = Join-Path $RootDir "felsic-voice"
$VenvDir = Join-Path $BaseDir "venv"
$ModelsDir = Join-Path $BaseDir "models"
$PyExe = Join-Path $VenvDir "Scripts\python.exe"

function Resolve-HostPython {
  if (Get-Command py -ErrorAction SilentlyContinue) { return @("py", "-3") }
  if (Get-Command python3 -ErrorAction SilentlyContinue) { return @("python3") }
  if (Get-Command python -ErrorAction SilentlyContinue) { return @("python") }
  throw "Python 3 not found. Install Python 3.10+ and retry."
}

New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null
if (-not (Test-Path $PyExe)) {
  Write-Host "[Felsic Voice] Creating isolated voice venv at $VenvDir..."
  $HostPy = Resolve-HostPython
  if ($HostPy.Count -gt 1) {
    & $HostPy[0] $HostPy[1] -m venv $VenvDir
  } else {
    & $HostPy[0] -m venv $VenvDir
  }
  if ($LASTEXITCODE -ne 0) { throw "Failed to create Python venv (exit $LASTEXITCODE)" }
}

& $PyExe -c "import websockets, faster_whisper, piper, numpy" 2>$null
if ($LASTEXITCODE -ne 0) {
  Write-Host "[Felsic Voice] Installing voice duplex dependencies in $VenvDir..."
  & $PyExe -m pip install -q --upgrade pip
  if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed (exit $LASTEXITCODE)" }
  & $PyExe -m pip install -q websockets faster-whisper piper-tts numpy
  if ($LASTEXITCODE -ne 0) { throw "Dependency install failed (exit $LASTEXITCODE)" }
}

$OnnxPath = Join-Path $ModelsDir "$VoiceName.onnx"
if (-not (Test-Path $OnnxPath)) {
  Write-Host "[Felsic Voice] Downloading Piper neural voice $VoiceName..."
  & $PyExe -m piper.download_voices --download-dir $ModelsDir $VoiceName
  if ($LASTEXITCODE -ne 0) { throw "Piper voice download failed (exit $LASTEXITCODE)" }
}

$BridgeArgs = @(
  (Join-Path $ScriptDir "local_duplex_bridge.py"),
  "--host", "127.0.0.1",
  "--port", "$Port",
  "--fast-url", $FastUrl,
  "--fast-model", $FastModel,
  "--language", $Lang,
  "--allowed-origin-ports", $AllowedOriginPorts,
  "--piper-model", $OnnxPath
)
if ($HeavyUrl) { $BridgeArgs += @("--heavy-url", $HeavyUrl) }
if ($HeavyModel) { $BridgeArgs += @("--heavy-model", $HeavyModel) }

& $PyExe @BridgeArgs
