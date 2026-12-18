#!/usr/bin/env bash
# update-prebuilt-recipe.sh — Automated Prebuilt Recipe Updater entrypoint.
#
# Updates a mode = "prebuilt" recipe family (e.g. llama.cpp-prebuilt) in
# place to the newest verified upstream release:
#
#   - resolves the target release tag (newest release covering the COMPLETE
#     pinned Linux asset set, or an explicit --tag) and the exact 40-char
#     commit SHA for that tag (annotated tags peeled cleanly),
#   - downloads every pinned asset (main + companions) into a temp dir
#     under /tmp/opencode (removed unconditionally — zero leftover
#     tarballs), verifies the exact SHA-256 against the upstream digest
#     whenever one is published (GitHub API digest / .sha256 sidecar /
#     SHA256SUMS.txt), extracts with the strict prebuilt-driver safety
#     rules, recomputes executable_path + executable_sha256,
#   - with --verify-elf: runs verify-elf with the recipe's own linkage
#     class (prebuilt-upstream families get --package-root) on every
#     variant's extracted tree — ANY failure refuses the whole update,
#   - rewrites the TOML files SURGICALLY (comments, ordering and
#     formatting preserved byte-for-byte outside the updated values),
#     resetting revision to 1 on a new upstream tag (+1 on a moved tag),
#   - validates EVERY updated recipe through the frozen
#     recipes/schema/v1/validate-recipe.py on a candidate copy BEFORE any
#     write, then writes atomically (sibling temp → fsync → os.replace):
#     all-or-nothing per family.
#
# Build-only families (e.g. ik_llama.cpp) and mixed families are refused
# with a clear error: this tool updates mode = "prebuilt" families only.
#
# GITHUB_TOKEN (optional) raises the API rate limit; it is sent ONLY to
# api.github.com / github.com (never to asset-download redirect targets)
# and is never logged or printed.
#
# Exit codes:
#   0 — success (family updated, or already up-to-date)
#   1 — any error (nothing was written in that case)
#
# Thin wrapper around build/release/update_prebuilt.py (Python 3 stdlib
# only); this wrapper checks the environment and delegates. Run inside
# `nix develop`.
#
# Usage:
#   scripts/update-prebuilt-recipe.sh <family> [--recipes-dir <dir>]
#                                     [--tag <tag>] [--dry-run]
#                                     [--verify-elf] [--out-report <path>]

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
UPDATE_PY="$REPO_ROOT/build/release/update_prebuilt.py"

if [ ! -f "$UPDATE_PY" ]; then
  echo "update-prebuilt-recipe: ERROR: implementation not found: $UPDATE_PY" >&2
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "update-prebuilt-recipe: ERROR: python3 not found in PATH — run inside 'nix develop'" >&2
  exit 1
fi

exec python3 "$UPDATE_PY" "$@"