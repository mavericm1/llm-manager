#!/usr/bin/env bash
# verify-elf.sh — linkage-class ELF verifier for llm-manager engine binaries.
#
# Implements the release verification gates from ARCHITECTURE.md §5:
#
#   fully-static      Official CPU builds (Nix pkgsStatic / musl). The ELF
#                     must have zero DT_NEEDED entries, no PT_INTERP program
#                     header and no DT_RPATH/DT_RUNPATH.
#
#   driver-dependent  Official GPU builds. The ELF must use exactly the
#                     standard /lib64/ld-linux-x86-64.so.2 interpreter, its
#                     DT_NEEDED entries must be a subset of the per-backend
#                     allowlist (cuda or vulkan), and every required
#                     GLIBC_<ver> symbol version must be <= the recorded
#                     --glibc-max ceiling (e.g. 2.35 for Ubuntu 22.04,
#                     2.28 for AlmaLinux 8).
#
# Both classes reject ANY /nix/store occurrence in PT_INTERP, DT_RPATH or
# DT_RUNPATH so Nix store paths can never leak into portable artifacts.
#
# Exit codes: 0 = pass (concise summary on stdout); 1 = fail (one or more
# "ERROR: ..." lines on stderr).

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: verify-elf --class <fully-static|driver-dependent> [options] <binary>

Verify that an ELF executable conforms to the llm-manager linkage policy
(ARCHITECTURE.md §5).

Options:
  --class <class>      Linkage class to verify (required):
                         fully-static      zero DT_NEEDED, no PT_INTERP,
                                           no DT_RPATH/DT_RUNPATH.
                         driver-dependent  standard /lib64/ld-linux-x86-64.so.2
                                           interpreter, DT_NEEDED a subset of
                                           the backend allowlist, and every
                                           required GLIBC_<ver> <= --glibc-max.
  --backend <name>     cpu | cuda | vulkan (default: cpu). driver-dependent
                       requires cuda or vulkan.
  --glibc-max <ver>    Maximum allowed required GLIBC_<ver> symbol version,
                       e.g. 2.35 (Ubuntu 22.04) or 2.28 (AlmaLinux 8).
                       Required for driver-dependent.
  --arch <arch>        Expected ELF machine architecture (default: x86_64).
  -h, --help           Print this help text and exit.

Exit status:
  0  the binary satisfies the class; a summary is printed on stdout
  1  verification failed; "ERROR: ..." reasons are printed on stderr
EOF
}

fail_usage() {
  echo "ERROR: $1" >&2
  exit 1
}

CLASS=""
BACKEND="cpu"
GLIBC_MAX=""
ARCH="x86_64"
BINARY=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    -h | --help)
      usage
      exit 0
      ;;
    --class)
      [ "$#" -ge 2 ] || fail_usage "--class requires a value"
      CLASS="$2"
      shift 2
      ;;
    --backend)
      [ "$#" -ge 2 ] || fail_usage "--backend requires a value"
      BACKEND="$2"
      shift 2
      ;;
    --glibc-max)
      [ "$#" -ge 2 ] || fail_usage "--glibc-max requires a value"
      GLIBC_MAX="$2"
      shift 2
      ;;
    --arch)
      [ "$#" -ge 2 ] || fail_usage "--arch requires a value"
      ARCH="$2"
      shift 2
      ;;
    -*)
      fail_usage "unknown option '$1'"
      ;;
    *)
      if [ -n "$BINARY" ]; then
        fail_usage "unexpected extra argument '$1' (only one binary may be given)"
      fi
      BINARY="$1"
      shift
      ;;
  esac
done

# --- argument validation -----------------------------------------------------

[ -n "$CLASS" ] || fail_usage "--class is required (fully-static|driver-dependent)"
case "$CLASS" in
  fully-static | driver-dependent) ;;
  *) fail_usage "invalid --class '$CLASS' (expected fully-static or driver-dependent)" ;;
esac

case "$BACKEND" in
  cpu | cuda | vulkan) ;;
  *) fail_usage "invalid --backend '$BACKEND' (expected cpu, cuda or vulkan)" ;;
esac

if [ "$CLASS" = "driver-dependent" ]; then
  case "$BACKEND" in
    cuda | vulkan) ;;
    *) fail_usage "driver-dependent requires --backend cuda or --backend vulkan (got '$BACKEND')" ;;
  esac
  [ -n "$GLIBC_MAX" ] || fail_usage "driver-dependent requires --glibc-max <ver> (e.g. 2.35)"
fi

if [ -n "$GLIBC_MAX" ]; then
  if ! [[ "$GLIBC_MAX" =~ ^[0-9]+(\.[0-9]+)*$ ]]; then
    fail_usage "invalid --glibc-max '$GLIBC_MAX' (expected a numeric version like 2.35)"
  fi
fi

case "$ARCH" in
  x86_64) EXPECTED_MACHINE="Advanced Micro Devices X86-64" ;;
  *) fail_usage "unsupported --arch '$ARCH' (only x86_64 is supported)" ;;
esac

[ -n "$BINARY" ] || fail_usage "missing <binary> argument"
if [ ! -f "$BINARY" ] || [ ! -r "$BINARY" ]; then
  fail_usage "binary '$BINARY' does not exist or is not readable"
fi

command -v readelf >/dev/null 2>&1 || fail_usage "readelf (binutils) not found in PATH"

# --- ELF header --------------------------------------------------------------

ERRORS=()
err() { ERRORS+=("$1"); }

header="$(readelf -h "$BINARY" 2>&1)" || {
  echo "ERROR: readelf -h failed for '$BINARY' (not a readable ELF file?)" >&2
  exit 1
}

if ! printf '%s\n' "$header" | grep -qE '^[[:space:]]*Class:[[:space:]]*ELF64[[:space:]]*$'; then
  err "ELF class is not ELF64"
fi

if ! printf '%s\n' "$header" | grep -qE "^[[:space:]]*Machine:[[:space:]]*${EXPECTED_MACHINE}([[:space:]]|$)"; then
  err "ELF machine is not '$EXPECTED_MACHINE' (expected --arch $ARCH)"
fi

# Accept both readelf renderings: "EXEC (Executable file)" / "EXEC(Executable)"
# and "DYN (Position-Independent Executable file)" (static-PIE / PIE).
if ! printf '%s\n' "$header" | grep -qE '^[[:space:]]*Type:[[:space:]]*(EXEC|DYN)([[:space:](]|$)'; then
  err "ELF type is not an executable (expected EXEC or DYN/PIE)"
fi

# --- dynamic section: DT_NEEDED, DT_RPATH, DT_RUNPATH ------------------------

dynamic="$(readelf -d "$BINARY" 2>&1)" || {
  echo "ERROR: readelf -d failed for '$BINARY'" >&2
  exit 1
}

NEEDED=()
while IFS= read -r line; do
  [ -n "$line" ] || continue
  name="${line#*\[}"
  name="${name%%\]*}"
  NEEDED+=("$name")
done < <(printf '%s\n' "$dynamic" | grep '(NEEDED)' || true)

RPATH_VALUE=""
RUNPATH_VALUE=""
while IFS= read -r line; do
  case "$line" in
    *"(RPATH)"*)
      RPATH_VALUE="${line#*Library rpath: }"
      RPATH_VALUE="${RPATH_VALUE%%\]*}"
      ;;
    *"(RUNPATH)"*)
      RUNPATH_VALUE="${line#*Library runpath: }"
      RUNPATH_VALUE="${RUNPATH_VALUE%%\]*}"
      ;;
  esac
done < <(printf '%s\n' "$dynamic" | grep -E '\((RPATH|RUNPATH)\)' || true)

# --- program headers: PT_INTERP ----------------------------------------------

program="$(readelf -l "$BINARY" 2>&1)" || {
  echo "ERROR: readelf -l failed for '$BINARY'" >&2
  exit 1
}

INTERP=""
while IFS= read -r line; do
  case "$line" in
    *"[Requesting program interpreter:"*)
      INTERP="${line#*\[Requesting program interpreter: }"
      INTERP="${INTERP%%\]*}"
      ;;
  esac
done < <(printf '%s\n' "$program" | grep 'Requesting program interpreter' || true)

# --- /nix/store leak check (both classes) ------------------------------------

if [ -n "$INTERP" ] && printf '%s' "$INTERP" | grep -q '/nix/store'; then
  err "PT_INTERP contains /nix/store: $INTERP"
fi
if [ -n "$RPATH_VALUE" ] && printf '%s' "$RPATH_VALUE" | grep -q '/nix/store'; then
  err "DT_RPATH contains /nix/store: $RPATH_VALUE"
fi
if [ -n "$RUNPATH_VALUE" ] && printf '%s' "$RUNPATH_VALUE" | grep -q '/nix/store'; then
  err "DT_RUNPATH contains /nix/store: $RUNPATH_VALUE"
fi

# --- class-specific checks ----------------------------------------------------

MAX_REQUIRED=""

if [ "$CLASS" = "fully-static" ]; then
  if [ "${#NEEDED[@]}" -gt 0 ]; then
    err "fully-static binary must have zero DT_NEEDED entries, found ${#NEEDED[@]}: $(printf '%s ' "${NEEDED[@]}")"
  fi
  if [ -n "$INTERP" ]; then
    err "fully-static binary must not have a PT_INTERP program header (found: $INTERP)"
  fi
  if [ -n "$RPATH_VALUE" ]; then
    err "fully-static binary must not have DT_RPATH (found: $RPATH_VALUE)"
  fi
  if [ -n "$RUNPATH_VALUE" ]; then
    err "fully-static binary must not have DT_RUNPATH (found: $RUNPATH_VALUE)"
  fi
fi

if [ "$CLASS" = "driver-dependent" ]; then
  if [ -z "$INTERP" ]; then
    err "driver-dependent binary must have a PT_INTERP program header"
  elif [ "$INTERP" != "/lib64/ld-linux-x86-64.so.2" ]; then
    err "PT_INTERP must be exactly /lib64/ld-linux-x86-64.so.2 (found: $INTERP)"
  fi

  case "$BACKEND" in
    cuda)
      ALLOWLIST=(libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1 ld-linux-x86-64.so.2 libcuda.so.1)
      ;;
    vulkan)
      ALLOWLIST=(libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1 ld-linux-x86-64.so.2 libvulkan.so.1)
      ;;
    *)
      ALLOWLIST=() # unreachable: --backend validated above
      ;;
  esac

  for needed in "${NEEDED[@]}"; do
    found=0
    for allowed in "${ALLOWLIST[@]}"; do
      if [ "$needed" = "$allowed" ]; then
        found=1
        break
      fi
    done
    if [ "$found" -eq 0 ]; then
      err "DT_NEEDED '$needed' is not in the $BACKEND allowlist"
    fi
  done

  # Symbol version ceiling: every required GLIBC_<ver> must be <= --glibc-max,
  # compared numerically via sort -V (never string compare). The GLIBC_ prefix
  # is stripped before comparison: sort -V orders letter-initial strings after
  # digit-initial ones, so comparing "GLIBC_2.32" against "2.35" would always
  # report an overrun (0E finding — fixed 2026-12-18). Non-numeric GLIBC tags
  # (e.g. GLIBC_ABI_DT_RELR) are not version requirements.
  version_info="$(readelf -V "$BINARY" 2>&1 || true)"
  REQUIRED_VERSIONS=()
  while IFS= read -r ver; do
    [ -n "$ver" ] || continue
    REQUIRED_VERSIONS+=("$ver")
  done < <(printf '%s\n' "$version_info" | grep -oE 'GLIBC_[0-9][0-9.]*' | sed -e 's/^GLIBC_//' | sort -u || true)

  if [ "${#REQUIRED_VERSIONS[@]}" -gt 0 ]; then
    MAX_REQUIRED="$(printf '%s\n' "${REQUIRED_VERSIONS[@]}" | sort -V | tail -n 1)"
    for ver in "${REQUIRED_VERSIONS[@]}"; do
      biggest="$(printf '%s\n%s\n' "$GLIBC_MAX" "$ver" | sort -V | tail -n 1)"
      if [ "$biggest" != "$GLIBC_MAX" ]; then
        err "required symbol version $ver exceeds --glibc-max $GLIBC_MAX"
      fi
    done
  fi
fi

# --- result -------------------------------------------------------------------

if [ "${#ERRORS[@]}" -gt 0 ]; then
  {
    echo "verify-elf: FAIL class=$CLASS file=$BINARY"
    for e in "${ERRORS[@]}"; do
      echo "ERROR: $e"
    done
  } >&2
  exit 1
fi

echo "verify-elf: PASS class=$CLASS backend=$BACKEND arch=$ARCH"
echo "  file:  $BINARY"
echo "  ELF:   ELF64 $EXPECTED_MACHINE executable"
echo "  DT_NEEDED entries: ${#NEEDED[@]}"
if [ -n "$INTERP" ]; then
  echo "  PT_INTERP: $INTERP"
else
  echo "  PT_INTERP: none"
fi
if [ -n "$MAX_REQUIRED" ]; then
  echo "  max required GLIBC version: $MAX_REQUIRED (limit: $GLIBC_MAX)"
fi
exit 0