# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

<#
.SYNOPSIS
  End-to-end smoke test for felsicd (starts daemon on an ephemeral port, probes
  core HTTP endpoints, verifies attribution header & path-traversal guard, exits cleanly).
#>
param(
  [string]$DaemonExe = "build\Release\felsicd.exe",
  [int]$Port = 18099
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $DaemonExe)) {
  Write-Error "felsicd executable not found at $DaemonExe"
  exit 1
}

$base = "http://127.0.0.1:$Port"
$proc = Start-Process -FilePath $DaemonExe -ArgumentList @("--serve", "--port", "$Port") -PassThru -WindowStyle Hidden
try {
  $ready = $false
  for ($i = 0; $i -lt 30; $i++) {
    try {
      $r = Invoke-WebRequest -Uri "$base/v1/system/gpus" -UseBasicParsing -TimeoutSec 2
      if ($r.StatusCode -eq 200) { $ready = $true; break }
    } catch {
      Start-Sleep -Milliseconds 200
    }
  }
  if (-not $ready) {
    throw "felsicd did not become ready on $base within 6s"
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

  # 4. Path-traversal guard on /v1/outputs/
  $blocked = $false
  try {
    $null = Invoke-WebRequest -Uri "$base/v1/outputs/..%2F..%2FREADME.md" -UseBasicParsing -TimeoutSec 5
  } catch {
    $code = $_.Exception.Response.StatusCode.value__
    if ($code -eq 400 -or $code -eq 403 -or $code -eq 404) { $blocked = $true }
  }
  if (-not $blocked) { throw "Path traversal request was not rejected" }
  Write-Host "[OK] /v1/outputs/ traversal guard rejected request"

  Write-Host "`n[PASS] felsicd smoke test succeeded on $base"
} finally {
  if ($proc -and -not $proc.HasExited) {
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
  }
}
