# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.
#
# Builds the zero-dependency Rust TinyASR DLL (tinyasr.dll, Apache-2.0)
# and downloads verified INT4 models from TelegramMessenger/TinyASR into models/tinyasr/.

[CmdletBinding()]
param(
  [string]$OutDir = "",
  [string[]]$Models = @("fr-de.tzf.gz", "en.tzf.gz"),
  [switch]$SkipBuild,
  [switch]$SkipModels
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir
if ([string]::IsNullOrWhiteSpace($OutDir)) {
  $OutDir = Join-Path $RootDir "models\tinyasr"
}
$SrcDir = Join-Path $OutDir "_src_tinyasr"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
$SrcDir = Join-Path $OutDir "_src_tinyasr"

if (-not $SkipBuild) {
  if (-not (Get-Command rustc -ErrorAction SilentlyContinue)) {
    throw "rustc not found in PATH. Install Rust (https://rustup.rs) first."
  }
  if (-not (Test-Path (Join-Path $SrcDir ".git"))) {
    Write-Host "[TinyASR] Cloning https://github.com/dkaraush/tinyasr.git ..."
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
      git clone --depth 1 https://github.com/dkaraush/tinyasr.git $SrcDir
      $cloneExit = $LASTEXITCODE
    } finally {
      $ErrorActionPreference = $prevPref
    }
    if ($cloneExit -ne 0) { throw "git clone tinyasr failed" }
  } else {
    Write-Host "[TinyASR] Updating $SrcDir ..."
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
      git -C $SrcDir pull --ff-only 2>$null
    } finally {
      $ErrorActionPreference = $prevPref
    }
  }

  $DllOut = Join-Path $OutDir "tinyasr.dll"
  $RspFile = Join-Path $OutDir "_rustc_tinyasr.rsp"
  Write-Host "[TinyASR] Compiling zero-dependency Rust cdylib -> $DllOut ..."
  Push-Location $SrcDir
  try {
    # Use a rustc @response file so Windows PowerShell 5.1 preserves inner double quotes in --cfg flags!
    $rspLines = @(
      "--edition=2024",
      "--crate-name=tinyasr",
      "--crate-type=cdylib",
      "-C", "opt-level=3",
      "-C", "lto=thin",
      "-C", "codegen-units=1",
      "-C", "panic=abort",
      "--cfg", 'feature="std"',
      "--cfg", 'feature="c-api"',
      "src\lib.rs",
      "-o", $DllOut
    )
    [System.IO.File]::WriteAllLines($RspFile, $rspLines, (New-Object System.Text.UTF8Encoding($false)))
    & rustc "@$RspFile"
    if ($LASTEXITCODE -ne 0) { throw "rustc failed to build tinyasr.dll" }
  } finally {
    Pop-Location
    Remove-Item -Force -ErrorAction SilentlyContinue $RspFile
  }
}

if (-not $SkipModels) {
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
  $ProgressPreference = "SilentlyContinue"
  $BaseUrl = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"
  $AllFiles = @("silero_vad.onnx.gz", "tinylid.bin.gz") + $Models
  foreach ($f in $AllFiles) {
    $dstName = $f -replace '\.gz$', ''
    $dst = Join-Path $OutDir $dstName
    if ((Test-Path $dst) -and ((Get-Item $dst).Length -gt 0)) {
      Write-Host "[TinyASR] Already present: $dst"
      continue
    }
    $gzTmp = "$dst.gz.tmp"
    $rawTmp = "$dst.tmp"
    $url = "$BaseUrl/$f"
    Write-Host "[TinyASR] Downloading $f -> $dst ..."
    try {
      Invoke-WebRequest -Uri $url -OutFile $gzTmp -UseBasicParsing
      $inStream = [System.IO.File]::OpenRead($gzTmp)
      try {
        $gzStream = New-Object System.IO.Compression.GZipStream($inStream, [System.IO.Compression.CompressionMode]::Decompress)
        try {
          $outStream = [System.IO.File]::Create($rawTmp)
          try {
            $gzStream.CopyTo($outStream)
          } finally {
            $outStream.Dispose()
          }
        } finally {
          $gzStream.Dispose()
        }
      } finally {
        $inStream.Dispose()
      }
      if (-not (Test-Path $rawTmp) -or ((Get-Item $rawTmp).Length -eq 0)) {
        throw "Decompressed file is empty: $f"
      }
      Move-Item -Force $rawTmp $dst
    } finally {
      Remove-Item -Force -ErrorAction SilentlyContinue $gzTmp, $rawTmp
    }
  }
}

Write-Host ""
Write-Host "[OK] TinyASR ready in $OutDir"
Write-Host "Launch felsicd with native zero-Python streaming STT:"
Write-Host "  .\build\Release\felsicd.exe --serve --tinyasr-dir `"$OutDir`" --tinyasr-lang fr"
