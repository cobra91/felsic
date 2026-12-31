# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

<#
.SYNOPSIS
  Checks or syncs third_party/strata (cobra91/Strata-DualGPU) against upstream (Niko1221/Strata).
.PARAMETER Apply
  Fast-forward or rebase the current branch onto upstream/<UpstreamBranch>.
  Without -Apply, runs in read-only check mode (safe dry-run).
.PARAMETER UpstreamUrl
  Upstream Strata repository URL.
.PARAMETER UpstreamBranch
  Upstream branch to compare/sync against (default: main).
#>
param(
  [switch]$Apply,
  [string]$UpstreamUrl = "https://github.com/Niko1221/Strata.git",
  [string]$UpstreamBranch = "main"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$SubmodulePath = Join-Path $RepoRoot "third_party/strata"

if (-not (Test-Path (Join-Path $SubmodulePath ".git"))) {
  Write-Error "Submodule third_party/strata is not initialized. Run: git submodule update --init --recursive"
  exit 1
}

Push-Location $SubmodulePath
try {
  $status = git status --porcelain
  if ($status) {
    Write-Error "Working tree in third_party/strata is dirty. Commit or stash changes before syncing."
    exit 1
  }

  $remotes = git remote
  if ($remotes -notcontains "upstream") {
    Write-Host "Adding remote 'upstream' -> $UpstreamUrl"
    git remote add upstream $UpstreamUrl
  } else {
    $currentUpstream = git remote get-url upstream
    if ($currentUpstream -ne $UpstreamUrl) {
      Write-Warning "Remote 'upstream' points to $currentUpstream (expected $UpstreamUrl)."
    }
  }

  Write-Host "Fetching upstream/$UpstreamBranch and tags..."
  git fetch upstream $UpstreamBranch --tags

  $currentBranch = git rev-parse --abbrev-ref HEAD
  $targetRef = "upstream/$UpstreamBranch"
  $aheadBehind = git rev-list --left-right --count "HEAD...$targetRef"
  $parts = $aheadBehind -split "\s+"
  $localAhead = [int]$parts[0]
  $upstreamAhead = [int]$parts[1]

  Write-Host "Submodule branch : $currentBranch"
  Write-Host "Compare vs       : $targetRef"
  Write-Host "Local ahead      : $localAhead commit(s)"
  Write-Host "Upstream ahead   : $upstreamAhead commit(s)"

  if ($upstreamAhead -eq 0) {
    Write-Host "Already up to date with $targetRef."
    exit 0
  }

  Write-Host "`nIncoming commits from $targetRef (up to 25):"
  git log --oneline "HEAD..$targetRef" -n 25

  if (-not $Apply) {
    Write-Host "`nDry-run mode. Re-run with -Apply to sync third_party/strata onto $targetRef."
    exit 0
  }

  if ($currentBranch -eq "HEAD") {
    Write-Error "third_party/strata is in detached HEAD state. Checkout a branch (e.g. main) before running -Apply."
    exit 1
  }

  if ($localAhead -eq 0) {
    Write-Host "`nFast-forwarding $currentBranch to $targetRef..."
    git merge --ff-only $targetRef
  } else {
    Write-Host "`nRebasing $currentBranch onto $targetRef..."
    git rebase $targetRef
    if ($LASTEXITCODE -ne 0) {
      Write-Error "Rebase stopped due to conflicts. Resolve them in third_party/strata (or run 'git rebase --abort')."
      exit 1
    }
  }

  $newSha = git rev-parse --short HEAD
  Write-Host "`nSync succeeded. third_party/strata is now at $newSha."
  Write-Host "Next steps:"
  Write-Host "  1. Rebuild and verify Felsic (with Strata enabled)."
  Write-Host "  2. In repo root: git add third_party/strata && git commit -m `"chore(strata): sync upstream/$UpstreamBranch ($newSha)`""
}
finally {
  Pop-Location
}
