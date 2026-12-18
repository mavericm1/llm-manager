#!/usr/bin/env bash
# clean-host-proof.sh — Phase 0 exit proof entrypoint (workstreams 0I + 0J).
#
# Runs the full, repeatable Phase 0 exit proof (ARCHITECTURE.md §11: "a clean
# Linux host downloads a verified engine and runs actual inference without
# build tools or engine libraries") against BOTH real 0D staged CPU builds
# (build/out/llama.cpp/{cpu-generic,cpu-avx2}/b13449-r1) and the tiny
# testdata/models/stories260K-f32.gguf fixture:
#
#   0I — local signed publish spike:
#     * build/verification/run-gates.sh on both staged builds (5/5 gates),
#     * scripts/package-engine.sh on both (deterministic .tar.zst + SPDX
#       SBOM + .artifact.json; notices + digests verified),
#     * an EPHEMERAL test Minisign Ed25519 keypair (minisign -GEW) under the
#       temp work dir,
#     * scripts/sign-snapshot.sh producing stable-snapshot-1.json +
#       .minisig carrying BOTH artifacts, validated with the frozen 0B
#       validator,
#     * a local loopback publish server serving the exact signed URLs
#       (HTTPS on 127.0.0.1 with an ephemeral self-signed test certificate —
#       openssl is present in the Nix devShell; test-only trust anchor).
#
#   0J — independent clean-host verification & inference proof:
#     starting from an EMPTY clean directory and ONLY the public key + the
#     publish server: verify the snapshot signature with the frozen 0B
#     validator (exit 0, 2 active artifacts, 0 revoked), prove tamper
#     rejection (1 flipped byte => SIG_INVALID), then per artifact download
#     the archive over the signed URL, verify exact size + sha256 against
#     the SIGNED snapshot before extraction, safely extract (rejecting '..',
#     absolute paths, symlinks), verify the executable + SBOM digests, and
#     run the extracted llama-server under
#     `env -i HOME=<tmp> TMPDIR=<tmp> PATH=/nonexistent` (zero Nix PATH,
#     zero build tools, zero LD_LIBRARY_PATH, zero engine .so libraries):
#     GET /health, GET /v1/models, non-streaming + streaming
#     /v1/chat/completions, clean SIGTERM shutdown (exit 0).
#
# Writes the generated evidence record to docs/evidence/0J-clean-host-proof.md
# (override with --evidence-out). ALL ephemeral secrets (Minisign secret key,
# TLS private key) live only inside the temp work dir under /tmp/opencode/
# and are removed by the EXIT trap (AGENTGUIDE.md §4: never commit secrets).
#
# Thin wrapper around build/release/clean_host_proof.py (Python 3 stdlib
# only), which implements every phase; this wrapper checks the environment
# and delegates. Run inside `nix develop`.
#
# Usage:
#   scripts/clean-host-proof.sh [--evidence-out <file>] [--results-out <file>]
#       [--keep]

set -euo pipefail

die() {
  echo "clean-host-proof: ERROR: $*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage: scripts/clean-host-proof.sh [options]

Run the full Phase 0 exit proof (0I signed publish spike + 0J clean-host
verification & inference proof) against the real staged llama.cpp CPU
builds and the tiny GGUF fixture.

Options:
  --evidence-out <file>  Markdown evidence report to write (default:
                         <repo>/docs/evidence/0J-clean-host-proof.md)
  --results-out <file>   Machine-readable results JSON (default:
                         <work-dir>/proof-results.json, ephemeral)
  --keep                 Keep the temp work directory for debugging
                         (it contains ephemeral secrets — default: removed
                         on exit)
  -h, --help             Print this help and exit
EOF
}

EVIDENCE_OUT=""
RESULTS_OUT=""
KEEP=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --evidence-out)
      [ "$#" -ge 2 ] || die "--evidence-out requires a value"
      EVIDENCE_OUT="$2"
      shift 2
      ;;
    --results-out)
      [ "$#" -ge 2 ] || die "--results-out requires a value"
      RESULTS_OUT="$2"
      shift 2
      ;;
    --keep)
      KEEP=1
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument '$1' (see --help)"
      ;;
  esac
done

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
PROOF_PY="$REPO_ROOT/build/release/clean_host_proof.py"

[ -f "$PROOF_PY" ] || die "proof implementation not found: $PROOF_PY"

# Environment checks (fail fast with a clear message; the helper re-checks).
for tool in python3 zstd minisign openssl env; do
  command -v "$tool" >/dev/null 2>&1 ||
    die "required tool '$tool' not found in PATH — run inside 'nix develop'"
done

if [ -z "$EVIDENCE_OUT" ]; then
  EVIDENCE_OUT="$REPO_ROOT/docs/evidence/0J-clean-host-proof.md"
fi

# Fresh temp work dir under /tmp/opencode; EVERYTHING ephemeral — including
# the Minisign secret key and the TLS private key — lives inside it and is
# removed on exit unless --keep.
mkdir -p /tmp/opencode
WORK_DIR=$(mktemp -d /tmp/opencode/llm-manager-clean-host-proof.XXXXXX)

cleanup() {
  if [ "$KEEP" -eq 1 ]; then
    echo "clean-host-proof: work directory kept (contains ephemeral secrets): $WORK_DIR" >&2
  else
    rm -rf "$WORK_DIR"
  fi
}
trap cleanup EXIT

ARGS=(
  --repo-root "$REPO_ROOT"
  --work-dir "$WORK_DIR"
  --evidence-out "$EVIDENCE_OUT"
)
if [ -n "$RESULTS_OUT" ]; then
  ARGS+=(--results-out "$RESULTS_OUT")
fi

# NOTE: no `exec` here — the EXIT trap must run to delete the ephemeral
# secrets when the helper finishes (exec would replace this process and
# skip the trap).
python3 "$PROOF_PY" "${ARGS[@]}"