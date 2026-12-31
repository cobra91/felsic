# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

<#
.SYNOPSIS
  End-to-end smoke test for felsicd (starts daemon on an ephemeral port by default,
  probes core HTTP endpoints, verifies attribution header & path-traversal guard, exits cleanly).
#>
param(
  [string]$DaemonExe = "build\Release\felsicd.exe",
  [int]$Port = 0,
  [int]$TimeoutSec = 15
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $DaemonExe)) {
  Write-Error "felsicd executable not found at $DaemonExe"
  exit 1
}

if ($Port -le 0) {
  $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
  $listener.Start()
  $Port = $listener.LocalEndpoint.Port
  $listener.Stop()
}

$base = "http://127.0.0.1:$Port"
$logFile = Join-Path ([System.IO.Path]::GetTempPath()) "felsicd-smoke-$Port.log"
$errFile = Join-Path ([System.IO.Path]::GetTempPath()) "felsicd-smoke-$Port.err.log"
$proc = Start-Process -FilePath $DaemonExe -ArgumentList @("--serve", "--port", "$Port") -PassThru -WindowStyle Hidden -RedirectStandardOutput $logFile -RedirectStandardError $errFile
try {
  $deadline = (Get-Date).AddSeconds($TimeoutSec)
  $ready = $false
  while ((Get-Date) -lt $deadline) {
    if ($proc.HasExited) {
      $errOut = if (Test-Path $errFile) { Get-Content $errFile -Raw } else { "" }
      throw "felsicd exited prematurely (code $($proc.ExitCode)): $errOut"
    }
    try {
      $r = Invoke-WebRequest -Uri "$base/v1/system/gpus" -UseBasicParsing -TimeoutSec 2
      if ($r.StatusCode -eq 200) { $ready = $true; break }
    } catch {
      Start-Sleep -Milliseconds 200
    }
  }
  if (-not $ready) {
    $stdOut = if (Test-Path $logFile) { Get-Content $logFile -Raw } else { "" }
    $errOut = if (Test-Path $errFile) { Get-Content $errFile -Raw } else { "" }
    throw "felsicd did not become ready on $base within ${TimeoutSec}s.`n--- stdout ---`n$stdOut`n--- stderr ---`n$errOut"
  }

  # 1. /v1/system/gpus + X-Felsic-Attribution header
  $gpus = Invoke-WebRequest -Uri "$base/v1/system/gpus" -UseBasicParsing -TimeoutSec 5
  if ($gpus.StatusCode -ne 200) { throw "/v1/system/gpus returned $($gpus.StatusCode)" }
  if (-not $gpus.Headers["X-Felsic-Attribution"]) { throw "Missing X-Felsic-Attribution header" }
  Write-Host "[OK] /v1/system/gpus (200, attribution present)"

  # 2. /v1/models
  $models = Invoke-WebRequest -Uri "$base/v1/models" -UseBasicParsing -TimeoutSec 5
  if ($models.StatusCode -ne 200) { throw "/v1/models returned $($models.StatusCode)" }
  Write-Host "[OK] /v1/models (200)"

  # 3. /v1/jobs
  $jobs = Invoke-WebRequest -Uri "$base/v1/jobs" -UseBasicParsing -TimeoutSec 5
  if ($jobs.StatusCode -ne 200) { throw "/v1/jobs returned $($jobs.StatusCode)" }
  Write-Host "[OK] /v1/jobs (200)"

  # 4. Path-traversal guard on /v1/outputs/ (require explicit 400 or 403, not 404)
  $code = & curl.exe -s -o NUL -w "%{http_code}" --path-as-is "$base/v1/outputs/../README.md"
  if ($code -ne "400" -and $code -ne "403") {
    throw "Path traversal request was not explicitly rejected (HTTP $code)"
  }
  Write-Host "[OK] /v1/outputs/ traversal guard rejected request (HTTP $code)"

  Write-Host "`n[PASS] felsicd smoke test succeeded on $base"
} finally {
  if ($proc -and -not $proc.HasExited) {
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
  }
  Remove-Item $logFile, $errFile -ErrorAction SilentlyContinue
}
