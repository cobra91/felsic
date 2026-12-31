#!/usr/bin/env bash
# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

set -euo pipefail

APPLY=0
UPSTREAM_URL="https://github.com/Niko1221/Strata.git"
UPSTREAM_BRANCH="main"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--apply] [--upstream-url URL] [--branch NAME]

Checks or syncs third_party/strata (cobra91/Strata-DualGPU) against upstream (Niko1221/Strata).
Without --apply, runs in read-only check mode (safe dry-run).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --apply)
      APPLY=1
      shift
      ;;
    --upstream-url)
      UPSTREAM_URL="${2:?Missing value for --upstream-url}"
      shift 2
      ;;
    --branch)
      UPSTREAM_BRANCH="${2:?Missing value for --branch}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SUBMODULE_PATH="${REPO_ROOT}/third_party/strata"

if [[ ! -e "${SUBMODULE_PATH}/.git" ]]; then
  echo "Error: third_party/strata is not initialized. Run: git submodule update --init --recursive" >&2
  exit 1
fi

cd "${SUBMODULE_PATH}"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Error: Working tree in third_party/strata is dirty. Commit or stash changes before syncing." >&2
  exit 1
fi

if ! git remote | grep -qx "upstream"; then
  echo "Adding remote 'upstream' -> ${UPSTREAM_URL}"
  git remote add upstream "${UPSTREAM_URL}"
else
  CURRENT_UPSTREAM="$(git remote get-url upstream)"
  if [[ "${CURRENT_UPSTREAM}" != "${UPSTREAM_URL}" ]]; then
    echo "Warning: remote 'upstream' points to ${CURRENT_UPSTREAM} (expected ${UPSTREAM_URL})." >&2
  fi
fi

echo "Fetching upstream/${UPSTREAM_BRANCH} and tags..."
git fetch upstream "${UPSTREAM_BRANCH}" --tags

CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
TARGET_REF="upstream/${UPSTREAM_BRANCH}"
read -r LOCAL_AHEAD UPSTREAM_AHEAD < <(git rev-list --left-right --count "HEAD...${TARGET_REF}")

echo "Submodule branch : ${CURRENT_BRANCH}"
echo "Compare vs       : ${TARGET_REF}"
echo "Local ahead      : ${LOCAL_AHEAD} commit(s)"
echo "Upstream ahead   : ${UPSTREAM_AHEAD} commit(s)"

if [[ "${UPSTREAM_AHEAD}" -eq 0 ]]; then
  echo "Already up to date with ${TARGET_REF}."
  exit 0
fi

echo ""
echo "Incoming commits from ${TARGET_REF} (up to 25):"
git log --oneline "HEAD..${TARGET_REF}" -n 25

if [[ "${APPLY}" -eq 0 ]]; then
  echo ""
  echo "Dry-run mode. Re-run with --apply to sync third_party/strata onto ${TARGET_REF}."
  exit 0
fi

if [[ "${CURRENT_BRANCH}" == "HEAD" ]]; then
  echo "Error: third_party/strata is in detached HEAD state. Checkout a branch (e.g. main) before running --apply." >&2
  exit 1
fi

if [[ "${LOCAL_AHEAD}" -eq 0 ]]; then
  echo ""
  echo "Fast-forwarding ${CURRENT_BRANCH} to ${TARGET_REF}..."
  git merge --ff-only "${TARGET_REF}"
else
  echo ""
  echo "Rebasing ${CURRENT_BRANCH} onto ${TARGET_REF}..."
  if ! git rebase "${TARGET_REF}"; then
    echo "Error: Rebase stopped due to conflicts. Resolve them in third_party/strata (or run 'git rebase --abort')." >&2
    exit 1
  fi
fi

NEW_SHA="$(git rev-parse --short HEAD)"
echo ""
echo "Sync succeeded. third_party/strata is now at ${NEW_SHA}."
echo "Next steps:"
echo "  1. Rebuild and verify Felsic (with Strata enabled)."
echo "  2. In repo root: git add third_party/strata && git commit -m \"chore(strata): sync upstream/${UPSTREAM_BRANCH} (${NEW_SHA})\""
