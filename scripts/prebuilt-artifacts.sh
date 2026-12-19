#!/usr/bin/env bash
# prebuilt-artifacts.sh — emit 0B .artifact.json entries from validated
# mode = "prebuilt" Recipe Schema v1 files for signed channel snapshots.
#
# Thin wrapper around build/release/prebuilt_artifacts.py (Python 3 stdlib).
#
# Usage:
#   scripts/prebuilt-artifacts.sh --out-dir <dir>
#       [--recipes-dir recipes]
#       [--publish-status docs/licensing/publish-status.json]
#       [--filter <family-or-name/variant> ...]
#       [--sizes-json <url-to-size.json>]
#
# Run inside `nix develop` (needs python3).

set -euo pipefail

die() {
  echo "prebuilt-artifacts: ERROR: $*" >&2
  exit 1
}

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
IMPL="$REPO_ROOT/build/release/prebuilt_artifacts.py"

[ -f "$IMPL" ] || die "implementation not found: $IMPL"

command -v python3 >/dev/null 2>&1 ||
  die "required tool 'python3' not found in PATH — run inside 'nix develop'"

exec python3 "$IMPL" "$@"
