#!/usr/bin/env bash
# package-engine.sh — deterministic release packaging entrypoint (workstream 0H).
#
# Thin wrapper around build/release/package.py (Python 3 stdlib). Implements
# the release-candidate step of the phase-0 pipeline (ARCHITECTURE.md §4
# "One build path", §6 "Registry, distribution and trust") against a 0C/0G
# staged artifact directory (docs/contracts/recipe-schema.md §10).
#
# Usage:
#   scripts/package-engine.sh <staged-dir> --gate-report <gate-report.json>
#       --out-dir <release-dir> [--publish-status <file>]
#       [--notices-dir <dir>] [--source-date-epoch <int>]
#
# Hard gates (both fail closed — nothing is written unless ALL pass):
#
#   Gate A — verification evidence: the 0G gate report must carry
#            passed == true and its executable_sha256 must match BOTH the
#            staged manifest.unsigned.json AND the actual executable bytes
#            on disk.
#   Gate B — redistribution status (0F §8.3): the (name, variant) target
#            must be PUBLISH in docs/licensing/publish-status.json. HOLD or
#            unlisted targets are refused with a pointer to
#            docs/licensing/redistribution-review.md.
#
# Outputs in <release-dir> (never overwrites):
#   <base>.tar.zst       deterministic zstd archive (sorted entries, fixed
#                        mtime/owner, zero symlinks) — mode == "build" only
#   <base>.spdx.json     SPDX 2.3 JSON SBOM (0F §8.2)
#   <base>.artifact.json 0B artifact entry for snapshot assembly
#
# For mode == "prebuilt" recipes the gates, SBOM and .artifact.json are
# still produced, but the artifact points directly at the verified upstream
# release URLs + pinned archive digest — no re-archiving/re-hosting
# (ARCHITECTURE.md §1/§4 prebuilt-first policy).
#
# Run inside `nix develop` (needs python3; zstd for archiving).

set -euo pipefail

die() {
  echo "package-engine: ERROR: $*" >&2
  exit 1
}

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
PACKAGE_PY="$REPO_ROOT/build/release/package.py"

[ -f "$PACKAGE_PY" ] || die "packaging implementation not found: $PACKAGE_PY"

for tool in python3 zstd; do
  command -v "$tool" >/dev/null 2>&1 ||
    die "required tool '$tool' not found in PATH — run inside 'nix develop'"
done

exec python3 "$PACKAGE_PY" "$@"