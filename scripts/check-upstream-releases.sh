#!/usr/bin/env bash
# check-upstream-releases.sh — Upstream Release Drift Checker entrypoint.
#
# Compares every recipe family under recipes/ (source.toml pins + the
# mode = "prebuilt" variant asset pins) against the latest upstream GitHub
# releases / branch heads and reports whether a recipe update is available:
#
#   - tag-tracked families: newest GitHub release carrying the COMPLETE set
#     of pinned Linux release asset filename templates (empty semver-only
#     releases with 0 assets are skipped automatically); the exact 40-char
#     commit SHA is resolved for the candidate tag (annotated tags peeled).
#   - branch-tracked families (upstream_version like "main-<sha>", e.g.
#     ik_llama.cpp): HEAD of refs/heads/main via the GitHub API.
#   - candidate asset SHA-256 digests are extracted without downloading the
#     multi-GB binaries whenever upstream publishes them (GitHub API asset
#     digest field, .sha256 sidecar or SHA256SUMS.txt release assets).
#
# GITHUB_TOKEN (optional) raises the API rate limit; it is sent ONLY to
# api.github.com / github.com and is never logged or printed.
#
# Exit codes (with --exit-code, ideal for CI/cron drift checks):
#   0 — all checked families up-to-date
#   2 — an update is available for at least one family
#   1 — network/parse error
#
# Thin wrapper around build/release/check_upstream.py (Python 3 stdlib
# only); this wrapper checks the environment and delegates. Run inside
# `nix develop`.
#
# Usage:
#   scripts/check-upstream-releases.sh [--recipes-dir <dir>] [--family <dir-name>]
#                                      [--json] [--exit-code]

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
CHECK_PY="$REPO_ROOT/build/release/check_upstream.py"

if [ ! -f "$CHECK_PY" ]; then
  echo "check-upstream-releases: ERROR: implementation not found: $CHECK_PY" >&2
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "check-upstream-releases: ERROR: python3 not found in PATH — run inside 'nix develop'" >&2
  exit 1
fi

exec python3 "$CHECK_PY" "$@"