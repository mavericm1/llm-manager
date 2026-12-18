#!/usr/bin/env bash
# run-gates.sh — 0G package verification gate entrypoint (Phase 0).
#
# Runs the five release gates from ARCHITECTURE.md §5 ("Release
# verification") against a 0C staged artifact directory (recipe-schema.md
# §10 layout):
#
#   Gate 1  staged contract & digest integrity (meta.json/manifest,
#           licenses/, executable mode + exact sha256/size)
#   Gate 2  ELF linkage allowlist (verify-elf per manifest class)
#   Gate 3  ISA disassembly audit (objdump -d; baseline or AVX2 mode)
#   Gate 4  clean-env strace .so load trace (env -i, zero LD_LIBRARY_PATH)
#   Gate 5  real tiny-GGUF inference smoke test (same traced run)
#
# Usage:
#   run-gates.sh <staged-dir> --model <tiny.gguf> [--report <gate-report.json>]
#
# Writes a canonical JSON per-digest evidence report to --report (stdout
# when omitted). Exit 0 iff ALL five gates pass, 1 otherwise.
#
# All logic lives in gates.py (Python 3 stdlib only); this wrapper checks
# that the Nix-provided verification tools are present and delegates.
# Run inside `nix develop` (needs python3, verify-elf, objdump, strace,
# env, coreutils).

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

usage() {
  cat <<'EOF'
Usage: build/verification/run-gates.sh <staged-dir> --model <tiny.gguf> [--report <gate-report.json>]

Run the five 0G package verification gates against a staged engine
artifact directory and write a canonical JSON evidence report.

Options:
  <staged-dir>            0C staged artifact directory (contains the
                          executable, licenses/, meta.json,
                          manifest.unsigned.json)
  --model <tiny.gguf>     tiny GGUF model file for the real-inference gate
  --report <file>         write the JSON gate report here (default: stdout)
  -h, --help              print this help and exit
EOF
}

die() {
  echo "run-gates: ERROR: $*" >&2
  exit 1
}

STAGED_DIR=""
MODEL=""
REPORT=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    -h | --help)
      usage
      exit 0
      ;;
    --model)
      [ "$#" -ge 2 ] || die "--model requires a value"
      MODEL="$2"
      shift 2
      ;;
    --report)
      [ "$#" -ge 2 ] || die "--report requires a value"
      REPORT="$2"
      shift 2
      ;;
    -*)
      die "unknown option '$1'"
      ;;
    *)
      if [ -n "$STAGED_DIR" ]; then
        die "unexpected extra argument '$1' (only one staged directory may be given)"
      fi
      STAGED_DIR="$1"
      shift
      ;;
  esac
done

[ -n "$STAGED_DIR" ] || { usage >&2; exit 1; }
[ -n "$MODEL" ] || die "--model <tiny.gguf> is required"
[ -d "$STAGED_DIR" ] || die "staged directory not found: '$STAGED_DIR'"
[ -f "$MODEL" ] || die "model file not found: '$MODEL'"

for tool in python3 verify-elf objdump strace env; do
  command -v "$tool" >/dev/null 2>&1 ||
    die "required tool '$tool' not found in PATH — run inside 'nix develop'"
done

ARGS=(--model "$MODEL")
if [ -n "$REPORT" ]; then
  ARGS+=(--report "$REPORT")
fi

exec python3 "$SCRIPT_DIR/gates.py" "$STAGED_DIR" "${ARGS[@]}"
