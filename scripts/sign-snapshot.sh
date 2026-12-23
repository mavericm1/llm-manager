#!/usr/bin/env bash
# sign-snapshot.sh — channel snapshot assembly + signing entrypoint (workstream 0H).
#
# Thin wrapper around build/release/snapshot.py (Python 3 stdlib). Assembles
# the canonical Registry Schema v1 channel snapshot (docs/contracts/
# registry-schema.md §3–§5) from 0H candidate .artifact.json files,
# optionally signs it with an isolated Minisign (Ed25519) secret key and
# validates the result with the frozen 0B validator
# (registry/schema/v1/validate-registry.py).
#
# Usage:
#   scripts/sign-snapshot.sh --channel <stable|experimental> --snapshot <N>
#       --out <snapshot.json> --url-base <https://...> [--url-base <mirror> ...]
#       [--ttl-days 30] [--revoke <sha256> ...]
#       [--secret-key <key.sec>] [--pubkey <key.pub>] [--now <RFC3339>]
#       <artifact1.artifact.json> [...]
#
# Semantics:
#   - mode == "build" artifacts: urls are constructed from the repeatable
#     --url-base list (origin + mirrors) joined with archive_filename.
#   - mode == "prebuilt" artifacts: the verified upstream urls are preserved
#     verbatim (prebuilt-first policy, ARCHITECTURE.md §1/§4).
#   - Hard gate (0F §8.3): every artifact target must be PUBLISH in
#     docs/licensing/publish-status.json; HOLD targets are refused — they
#     must never appear in a signed snapshot, even as experimental.
#   - --secret-key signs the EXACT snapshot bytes:
#     minisign -S -s <key> -m <out> -x <out>.minisig -c <comment>
#     (minisign 2.x: Ed25519 is the default; never pass -E to -S).
#   - --pubkey runs validate-registry.py against the written snapshot +
#     .minisig and fails if validation does not exit 0.
#
# SECURITY (ARCHITECTURE.md §6): signing keys exist ONLY in the restricted
# release job (environment: release-signing). Build jobs have ZERO signing
# keys. Never commit a .sec file; ephemeral test keys live outside the repo
# and are deleted immediately.
#
# Run inside `nix develop` (needs python3; minisign when signing/validating).

set -euo pipefail

die() {
  echo "sign-snapshot: ERROR: $*" >&2
  exit 1
}

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
SNAPSHOT_PY="$REPO_ROOT/build/release/snapshot.py"

[ -f "$SNAPSHOT_PY" ] || die "snapshot implementation not found: $SNAPSHOT_PY"

command -v python3 >/dev/null 2>&1 ||
  die "required tool 'python3' not found in PATH — run inside 'nix develop'"

# minisign is required whenever signing or validating is requested.
needs_minisign=0
for arg in "$@"; do
  case "$arg" in
    --secret-key | --secret-key=* | --pubkey | --pubkey=*) needs_minisign=1 ;;
  esac
done
if [ "$needs_minisign" -eq 1 ]; then
  command -v minisign >/dev/null 2>&1 ||
    die "required tool 'minisign' not found in PATH — run inside 'nix develop'"
fi

exec python3 "$SNAPSHOT_PY" "$@"