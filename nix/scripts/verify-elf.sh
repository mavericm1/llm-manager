#!/usr/bin/env bash
export LC_ALL=C
# verify-elf.sh — linkage-class ELF verifier for llm-manager engine binaries.
#
# Implements the release verification gates from ARCHITECTURE.md §5:
#
#   fully-static      Official CPU builds (Nix pkgsStatic / musl). The ELF
#                     must have zero DT_NEEDED entries, no PT_INTERP program
#                     header and no DT_RPATH/DT_RUNPATH.
#
#   driver-dependent  Official GPU builds. The ELF must use exactly the
#                     standard distro loader interpreter —
#                     /lib64/ld-linux-x86-64.so.2 on x86_64,
#                     /lib/ld-linux-aarch64.so.1 on aarch64/arm64 — its
#                     DT_NEEDED entries must be a subset of the per-backend
#                     allowlist (cuda, vulkan or rocm), and every required
#                     GLIBC_<ver> symbol version must be <= the recorded
#                     --glibc-max ceiling (e.g. 2.35 for Ubuntu 22.04,
#                     2.28 for AlmaLinux 8).
#
#   prebuilt-upstream Official upstream Linux release binaries consumed
#                     directly (mode = "prebuilt"; owner-approved Option 1
#                     amendment, ARCHITECTURE.md §5). The ELF must use
#                     exactly the standard distro loader interpreter
#                     (/lib64/ld-linux-x86-64.so.2 on x86_64,
#                     /lib/ld-linux-aarch64.so.1 on aarch64/arm64); every
#                     RPATH/RUNPATH entry must be $ORIGIN or
#                     $ORIGIN/<relative-subpath> — "."/".." components are
#                     accepted only when the directory the entry resolves to
#                     is provably inside the package root (owner-approved
#                     2026-12-22: upstream seppia v0.8.2 ships bin/<exe> +
#                     sibling lib/*.so with RUNPATH $ORIGIN/../lib —
#                     containment is provable, so prove it instead of
#                     banning the pattern); no absolute host paths, no
#                     /nix/store; every DT_NEEDED
#                     entry must be either in the host base + per-backend
#                     driver allowlist (libc/libm/libdl/libpthread/librt/
#                     loader/libstdc++/libgcc_s/libgomp, + libcuda.so.1 for
#                     cuda, + libvulkan.so.1 for vulkan) or a local .so file
#                     that actually exists strictly inside the immutable
#                     package root (--package-root, default: dirname
#                     <binary>); libpython* is always rejected; and every
#                     required GLIBC_<ver> must be <= --glibc-max. The
#                     GLIBC ceiling and the /nix-store + libpython* hygiene
#                     rules are checked TRANSITIVELY: every regular
#                     .so / .so.* file under --package-root is verified like
#                     the main executable. (Bundled .so GLIBC overruns were
#                     discovered in the upstream llama.cpp b13467 CUDA
#                     bundle: the llama-server executable itself required
#                     only GLIBC_2.34 while bundled libggml-cuda.so,
#                     libggml-cpu-*.so and libllama-server-impl.so required
#                     GLIBC_2.38 — an executable-only check missed it.)
#
# All classes reject ANY /nix/store occurrence in PT_INTERP, DT_RPATH or
# DT_RUNPATH so Nix store paths can never leak into portable artifacts.
#
# Exit codes: 0 = pass (concise summary on stdout); 1 = fail (one or more
# "ERROR: ..." lines on stderr).

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: verify-elf --class <fully-static|driver-dependent|prebuilt-upstream> [options] <binary>

Verify that an ELF executable conforms to the llm-manager linkage policy
(ARCHITECTURE.md §5).

Options:
  --class <class>      Linkage class to verify (required):
                         fully-static      zero DT_NEEDED, no PT_INTERP,
                                           no DT_RPATH/DT_RUNPATH.
                         driver-dependent  standard distro loader
                                           interpreter (/lib64/ld-linux-
                                           x86-64.so.2 on x86_64,
                                           /lib/ld-linux-aarch64.so.1 on
                                           aarch64/arm64), DT_NEEDED a
                                           subset of the backend
                                           allowlist, and every required
                                           GLIBC_<ver> <= --glibc-max.
                         prebuilt-upstream standard distro loader
                                           interpreter (same per-arch
                                           rule as driver-dependent),
                                           $ORIGIN-relative
                                           RPATH/RUNPATH ('.'/'..' only when
                                           the resolved directory stays
                                           inside --package-root), DT_NEEDED
                                           limited to
                                           the host base + backend driver
                                           allowlist or local .so files inside
                                           --package-root (never libpython*),
                                           and every required GLIBC_<ver> <=
                                           --glibc-max — checked on the
                                           executable AND on every bundled
                                           .so / .so.* under --package-root.
  --engine <name>      Engine family for scoped upstream runtime checks.
  --backend <name>     cpu | cuda | vulkan | sycl | rocm (default: cpu).
                       driver-dependent requires cuda, vulkan or rocm.
  --glibc-max <ver>    Maximum allowed required GLIBC_<ver> symbol version,
                       e.g. 2.35 (Ubuntu 22.04) or 2.28 (AlmaLinux 8).
                       Required for driver-dependent and prebuilt-upstream.
                       For prebuilt-upstream the ceiling is enforced on the
                       executable AND on every bundled .so / .so.* under
                       --package-root.
  --package-root <dir> Install/package root used to resolve local .so files
                       for --class prebuilt-upstream (default: dirname
                       <binary>). Every resolved library must stay strictly
                       inside this directory.
  --arch <arch>        Expected ELF machine architecture: x86_64 (default)
                       or aarch64 / arm64.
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
ENGINE=""
BACKEND="cpu"
GLIBC_MAX=""
ARCH="x86_64"
PACKAGE_ROOT=""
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
    --engine)
      [ "$#" -ge 2 ] || fail_usage "--engine requires a value"
      ENGINE="$2"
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
    --package-root)
      [ "$#" -ge 2 ] || fail_usage "--package-root requires a value"
      PACKAGE_ROOT="$2"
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

[ -n "$CLASS" ] ||
  fail_usage "--class is required (fully-static|driver-dependent|prebuilt-upstream)"
case "$CLASS" in
  fully-static | driver-dependent | prebuilt-upstream) ;;
  *)
    fail_usage "invalid --class '$CLASS' (expected fully-static, driver-dependent or prebuilt-upstream)"
    ;;
esac

case "$BACKEND" in
  cpu | cuda | vulkan | sycl | rocm) ;;
  *) fail_usage "invalid --backend '$BACKEND' (expected cpu, cuda, vulkan, sycl or rocm)" ;;
esac

if [[ "$BACKEND" == sycl || "$BACKEND" == rocm ]] && [ "$ARCH" != x86_64 ]; then
  fail_usage "SYCL and ROCm require Linux x86_64"
fi

if [ "$CLASS" = "driver-dependent" ]; then
  case "$BACKEND" in
    cuda | vulkan | rocm) ;;
    *) fail_usage "driver-dependent requires --backend cuda, vulkan or rocm (got '$BACKEND')" ;;
  esac
fi

if [ "$CLASS" = "driver-dependent" ] || [ "$CLASS" = "prebuilt-upstream" ]; then
  [ -n "$GLIBC_MAX" ] ||
    fail_usage "$CLASS requires --glibc-max <ver> (e.g. 2.35)"
fi

if [ -n "$GLIBC_MAX" ]; then
  if ! [[ "$GLIBC_MAX" =~ ^[0-9]+(\.[0-9]+)*$ ]]; then
    fail_usage "invalid --glibc-max '$GLIBC_MAX' (expected a numeric version like 2.35)"
  fi
fi

# Per-arch expectations: the ELF machine name readelf reports, the standard
# distro dynamic loader (PT_INTERP) and the loader soname allowed in
# DT_NEEDED. x86_64 behavior is unchanged from the original single-arch
# verifier.
case "$ARCH" in
  x86_64)
    EXPECTED_MACHINE="Advanced Micro Devices X86-64"
    EXPECTED_INTERP="/lib64/ld-linux-x86-64.so.2"
    LOADER_SONAME="ld-linux-x86-64.so.2"
    ;;
  aarch64 | arm64)
    EXPECTED_MACHINE="AArch64"
    EXPECTED_INTERP="/lib/ld-linux-aarch64.so.1"
    LOADER_SONAME="ld-linux-aarch64.so.1"
    ;;
  *)
    fail_usage "unsupported --arch '$ARCH' (supported: x86_64, aarch64, arm64)"
    ;;
esac

[ -n "$BINARY" ] || fail_usage "missing <binary> argument"
if [ ! -f "$BINARY" ] || [ ! -r "$BINARY" ]; then
  fail_usage "binary '$BINARY' does not exist or is not readable"
fi

# Package root for local .so resolution (prebuilt-upstream): the declared
# --package-root, or the directory containing the binary by default.
if [ -n "$PACKAGE_ROOT" ]; then
  [ -d "$PACKAGE_ROOT" ] || fail_usage "--package-root '$PACKAGE_ROOT' is not a directory"
  PACKAGE_ROOT="$(cd "$PACKAGE_ROOT" && pwd -P)"
else
  PACKAGE_ROOT="$(cd "$(dirname "$BINARY")" && pwd -P)"
fi
PACKAGE_ROOT_REAL="$(realpath "$PACKAGE_ROOT")"
EXE_DIR="$(cd "$(dirname "$BINARY")" && pwd -P)"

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
      RPATH_VALUE="${RPATH_VALUE#\[}"
      ;;
    *"(RUNPATH)"*)
      RUNPATH_VALUE="${line#*Library runpath: }"
      RUNPATH_VALUE="${RUNPATH_VALUE%%\]*}"
      RUNPATH_VALUE="${RUNPATH_VALUE#\[}"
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

# Symbol version ceiling: every required GLIBC_<ver> must be <= --glibc-max,
# compared numerically via sort -V (never string compare). Requirements are
# extracted STRICTLY from the "Version needs section '.gnu.version_r'"
# (verneed) of readelf -V with section-scoped awk, so verdef entries and
# symbol-table noise never count as requirements. The GLIBC_ prefix is
# stripped before comparison: sort -V orders letter-initial strings after
# digit-initial ones, so comparing "GLIBC_2.32" against "2.35" would always
# report an overrun (0E finding — fixed 2026-12-18). Non-numeric GLIBC tags
# (e.g. GLIBC_ABI_DT_RELR) are not version requirements.
#
# Arguments: <file> [label] — label names the checked file in the error
# message (the bundled .so path relative to the package root); empty for the
# main binary. MAX_REQUIRED accumulates the highest requirement across every
# checked file for the summary output.
check_glibc_ceiling() {
  local target="$1" label="${2:-}" version_info ver biggest file_max
  local -a REQUIRED_VERSIONS=()
  version_info="$(readelf -V "$target" 2>&1 || true)"
  while IFS= read -r ver; do
    [ -n "$ver" ] || continue
    REQUIRED_VERSIONS+=("$ver")
  done < <(printf '%s\n' "$version_info" | awk '
    /^Version needs section/ { verneed = 1; next }
    verneed && $0 !~ /^[[:space:]]/ { verneed = 0 }
    verneed && match($0, /GLIBC_[0-9][0-9.]*[0-9]/) { print substr($0, RSTART, RLENGTH) }
  ' | sed -e 's/^GLIBC_//' | sort -u)

  if [ "${#REQUIRED_VERSIONS[@]}" -gt 0 ]; then
    file_max="$(printf '%s\n' "${REQUIRED_VERSIONS[@]}" | sort -V | tail -n 1)"
    if [ -z "$MAX_REQUIRED" ]; then
      MAX_REQUIRED="$file_max"
    else
      MAX_REQUIRED="$(printf '%s\n%s\n' "$MAX_REQUIRED" "$file_max" | sort -V | tail -n 1)"
    fi
    for ver in "${REQUIRED_VERSIONS[@]}"; do
      biggest="$(printf '%s\n%s\n' "$GLIBC_MAX" "$ver" | sort -V | tail -n 1)"
      if [ "$biggest" != "$GLIBC_MAX" ]; then
        if [ -n "$label" ]; then
          err "bundled library '$label' requires symbol version $ver which exceeds --glibc-max $GLIBC_MAX"
        else
          err "required symbol version $ver exceeds --glibc-max $GLIBC_MAX"
        fi
      fi
    done
  fi
}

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
  elif [ "$INTERP" != "$EXPECTED_INTERP" ]; then
    err "PT_INTERP must be exactly $EXPECTED_INTERP (found: $INTERP)"
  fi

  case "$BACKEND" in
    cuda)
      ALLOWLIST=(libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1 "$LOADER_SONAME" libcuda.so.1)
      ;;
    vulkan)
      ALLOWLIST=(libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1 "$LOADER_SONAME" libvulkan.so.1)
      ;;
    rocm)
      # AMD ROCm driver boundary: the HIP runtime and the BLAS library the
      # HIP backend links directly (measured DT_NEEDED of the b13449 spike
      # build, 2026-12-19: libamdhip64.so.6 + libhipblas.so.2; roc::rocblas
      # is linked by the build system but --as-needed drops it — no direct
      # symbol references — and it is NOT allowlisted). libgcc_s.so.1 stays
      # dynamic: the clang HIP objects reference __truncsfhf2@@GCC_12.0.0,
      # absent from Ubuntu 22.04's static libgcc. The host provides the ROCm
      # runtime; none of these may be shipped inside the package.
      ALLOWLIST=(libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1 "$LOADER_SONAME"
                 libgcc_s.so.1 libamdhip64.so.6 libhipblas.so.2)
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

  # Symbol version ceiling on the executable (shared logic, see
  # check_glibc_ceiling above).
  check_glibc_ceiling "$BINARY"
fi

if [ "$CLASS" = "prebuilt-upstream" ]; then
  # True when the given resolved directory is the package root itself or
  # lies strictly inside it. Shared by the RPATH/RUNPATH entry containment
  # check and the DT_NEEDED local-.so containment check below.
  is_in_package_root() {
    case "$1" in
      "$PACKAGE_ROOT_REAL" | "$PACKAGE_ROOT_REAL"/*) return 0 ;;
      *) return 1 ;;
    esac
  }

  # Interpreter: exactly the standard distro loader for the expected arch —
  # no /nix/store, no custom interpreter paths (the global /nix/store leak
  # check above also covers PT_INTERP/DT_RPATH/DT_RUNPATH for every class).
  if [ -z "$INTERP" ]; then
    err "prebuilt-upstream binary must have a PT_INTERP program header"
  elif [ "$INTERP" != "$EXPECTED_INTERP" ]; then
    err "PT_INTERP must be exactly $EXPECTED_INTERP (found: $INTERP)"
  fi

  # Host base runtime + per-backend GPU driver interface. Everything else
  # must resolve to a local .so file inside the immutable package root.
  ALLOWLIST=(libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1
             "$LOADER_SONAME" libstdc++.so.6 libgcc_s.so.1 libgomp.so.1)
  case "$BACKEND" in
    cuda) ALLOWLIST+=(libcuda.so.1) ;;
    vulkan) ALLOWLIST+=(libvulkan.so.1) ;;
    # The official upstream SYCL release builds enable LLAMA_CONNECT, whose
    # llama-server links OpenSSL directly (measured 2026-12-19 on b13494:
    # DT_NEEDED libssl.so.3 + libcrypto.so.3 on the executable itself).
    sycl)
      ALLOWLIST+=(libssl.so.3 libcrypto.so.3 libze_loader.so.1 libOpenCL.so.1
        libsycl.so.8 libsycl.so.9 libdnnl.so.3 libtbb.so.12 libiomp5.so
        libimf.so libsvml.so libirng.so libintlc.so.5 libmkl_sycl_blas.so.5
        libmkl_sycl_blas.so.6 libmkl_intel_ilp64.so.2 libmkl_intel_ilp64.so.3
        libmkl_tbb_thread.so.2 libmkl_intel_thread.so.3 libmkl_core.so.2 libmkl_core.so.3)
      ;;
    rocm) ALLOWLIST+=(libamdhip64.so.7 libhipblas.so.3 librocblas.so.5 libhipblaslt.so.1) ;;
  esac
  if [[ "$ENGINE" == prism-llama.cpp && "$ARCH" == x86_64 ]]; then
    case "$BACKEND" in
      cuda) ALLOWLIST+=(libssl.so.3 libcrypto.so.3 libcudart.so.12 libcudart.so.13
        libcublas.so.12 libcublas.so.13 libcublasLt.so.12 libcublasLt.so.13) ;;
      rocm) ALLOWLIST+=(libssl.so.3 libcrypto.so.3) ;;
    esac
  fi

  # RPATH/RUNPATH: every entry must be "$ORIGIN" or
  # "$ORIGIN/<relative-subpath>" — no absolute host paths, no empty
  # entries. "."/".." components are accepted only when the directory the
  # entry resolves to is provably inside the package root (owner-approved
  # 2026-12-22: upstream seppia v0.8.2 ships bin/<exe> + sibling
  # lib/*.so with RUNPATH $ORIGIN/../lib — containment is provable, so
  # prove it instead of banning the pattern). Collected search dirs feed
  # the local .so resolution below.
  SEARCH_DIRS=()
  # SC2016: the literal string $ORIGIN is intentional — it is the dynamic
  # loader's own token, never a shell variable.
  # shellcheck disable=SC2016
  origin_prefix='$ORIGIN/'
  for tag_value in "$RPATH_VALUE" "$RUNPATH_VALUE"; do
    [ -n "$tag_value" ] || continue
    case "$tag_value" in
      *:)
        err "RPATH/RUNPATH contains a trailing empty entry (an empty entry means the current working directory)"
        ;;
    esac
    entries=()
    IFS=':' read -r -a entries <<< "$tag_value"
    for entry in "${entries[@]}"; do
      if [ -z "$entry" ]; then
        err "RPATH/RUNPATH contains an empty entry (an empty entry means the current working directory)"
        continue
      fi
      # shellcheck disable=SC2016
      if [ "$entry" = '$ORIGIN' ]; then
        if is_in_package_root "$EXE_DIR"; then
          SEARCH_DIRS+=("$EXE_DIR")
        else
          err "RPATH/RUNPATH entry '$entry' resolves outside the package root ($PACKAGE_ROOT_REAL): $EXE_DIR"
        fi
        continue
      fi
      case "$entry" in
        "$origin_prefix"*)
          sub="${entry#"$origin_prefix"}"
          # Reject leading/trailing slashes and empty components.
          if ! [[ "$sub" =~ ^[A-Za-z0-9._+-]+(/[A-Za-z0-9._+-]+)*$ ]]; then
            err "RPATH/RUNPATH entry '$entry' is not a safe relative subpath of \$ORIGIN"
            continue
          fi
          # EVERY $ORIGIN-relative entry — with or without "."/".."
          # components — is resolved via "realpath -m" (normalizes "."/".."
          # lexically, resolves symlinks in the existing prefix, and does
          # not require the tail to exist) and checked against
          # $PACKAGE_ROOT_REAL. That rejects both traversal escapes
          # ($ORIGIN/../../outside) and escaping symlinks (e.g.
          # $ORIGIN/escape -> /usr/lib, where the link target leaves the
          # package root even though the entry text itself looks safe),
          # mirroring the DT_NEEDED containment guard below. Entries
          # containing "."/".." are accepted only through this proof
          # (owner-approved 2026-12-22: upstream seppia v0.8.2 ships
          # bin/<exe> + sibling lib/*.so with RUNPATH $ORIGIN/../lib —
          # containment is provable, so prove it instead of banning the
          # pattern).
          resolved_dir="$(realpath -m "$EXE_DIR/$sub" 2>/dev/null || true)"
          if [ -z "$resolved_dir" ]; then
            err "RPATH/RUNPATH entry '$entry' could not be resolved"
            continue
          fi
          if is_in_package_root "$resolved_dir"; then
            SEARCH_DIRS+=("$resolved_dir")
          else
            err "RPATH/RUNPATH entry '$entry' resolves outside the package root ($PACKAGE_ROOT_REAL): $resolved_dir"
          fi
          ;;
        *)
          err "RPATH/RUNPATH entry '$entry' is not \$ORIGIN-relative (absolute host paths and \$ORIGIN-less entries are rejected)"
          ;;
      esac
    done
  done

  # DT_NEEDED: allowlisted host/driver sonames, or local .so files that
  # actually exist strictly inside the immutable package root. Search order:
  # $ORIGIN-expanded RPATH/RUNPATH dirs, then the executable directory,
  # then its lib/ subdirectory (matching the loader's own fallbacks).
  for needed in "${NEEDED[@]}"; do
    case "$needed" in
      */* | '')
        err "DT_NEEDED '$needed' is not a plain library soname"
        continue
        ;;
    esac
    if [[ "$needed" == libpython* ]]; then
      err "DT_NEEDED '$needed' (libpython*) is rejected: engine binaries must not depend on a Python interpreter"
      continue
    fi
    in_allowlist=0
    for allowed in "${ALLOWLIST[@]}"; do
      if [ "$needed" = "$allowed" ]; then
        in_allowlist=1
        break
      fi
    done
    if [ "$in_allowlist" -eq 1 ]; then
      continue
    fi
    found_local=0
    for dir in "${SEARCH_DIRS[@]}" "$EXE_DIR" "$EXE_DIR/lib"; do
      candidate="$dir/$needed"
      [ -e "$candidate" ] || continue
      real="$(realpath "$candidate" 2>/dev/null || true)"
      if [ -z "$real" ]; then
        err "local library '$needed' at '$candidate' could not be resolved"
        found_local=2
        continue
      fi
      if is_in_package_root "$real"; then
        # Inside the package root (in-root relative symlinks for
        # versioned .so chains such as libggml.so -> libggml.so.1.3.0
        # resolve here and are allowed — ARCHITECTURE.md §6).
        found_local=1
        break
      else
        err "local library '$needed' resolves outside the package root ($PACKAGE_ROOT_REAL): $real"
        found_local=2
      fi
    done
    if [ "$found_local" -eq 0 ]; then
      err "DT_NEEDED '$needed' is neither in the $BACKEND allowlist nor a local .so inside the package root ($PACKAGE_ROOT_REAL)"
    fi
  done

  # Symbol version ceiling on the executable (shared logic, see
  # check_glibc_ceiling above), then the SAME transitive sweep over every
  # bundled library: the upstream llama.cpp b13467 CUDA bundle proved an
  # executable can fit the ceiling while a bundled .so overruns it (the
  # executable needed GLIBC_2.34, bundled .so files needed GLIBC_2.38).
  check_glibc_ceiling "$BINARY"

  # Every regular .so / .so.* file under the package root must obey the
  # same rules as the main executable: no /nix/store in DT_RPATH/DT_RUNPATH,
  # no libpython* DT_NEEDED, and every required GLIBC_<ver> <= --glibc-max.
  # The error names the offending .so by its package-root-relative path.
  while IFS= read -r so_file; do
    so_rel="${so_file#"$PACKAGE_ROOT_REAL"/}"
    # Only real ELF objects: a non-ELF file merely carrying a .so name is
    # not a linkage artifact and is skipped.
    if ! readelf -h "$so_file" >/dev/null 2>&1; then
      continue
    fi
    so_dynamic="$(readelf -d "$so_file" 2>&1)" || {
      err "readelf -d failed for bundled library '$so_rel'"
      continue
    }
    so_dir="$(dirname "$so_file")"
    while IFS= read -r line; do
      so_tag_val=""
      so_tag_name=""
      case "$line" in
        *"(RPATH)"*)
          so_tag_name="DT_RPATH"
          so_tag_val="${line#*Library rpath: }"
          so_tag_val="${so_tag_val%%\]*}"
          so_tag_val="${so_tag_val#\[}"
          ;;
        *"(RUNPATH)"*)
          so_tag_name="DT_RUNPATH"
          so_tag_val="${line#*Library runpath: }"
          so_tag_val="${so_tag_val%%\]*}"
          so_tag_val="${so_tag_val#\[}"
          ;;
      esac
      [ -n "$so_tag_val" ] || continue
      if printf '%s' "$so_tag_val" | grep -q '/nix/store'; then
        err "bundled library '$so_rel' has $so_tag_name containing /nix/store: $so_tag_val"
      fi
      case "$so_tag_val" in
        *:)
          err "bundled library '$so_rel' has $so_tag_name with trailing empty entry (CWD)"
          ;;
      esac
      so_entries=()
      IFS=':' read -r -a so_entries <<< "$so_tag_val"
      for so_entry in "${so_entries[@]}"; do
        if [ -z "$so_entry" ]; then
          err "bundled library '$so_rel' has $so_tag_name with empty entry (CWD)"
          continue
        fi
        # shellcheck disable=SC2016
        if [ "$so_entry" = '$ORIGIN' ]; then
          continue
        fi
        case "$so_entry" in
          "$origin_prefix"*)
            so_sub="${so_entry#"$origin_prefix"}"
            so_resolved="$(realpath -m "$so_dir/$so_sub" 2>/dev/null || true)"
            if [ -z "$so_resolved" ] || ! is_in_package_root "$so_resolved"; then
              err "bundled library '$so_rel' $so_tag_name entry '$so_entry' resolves outside package root ($PACKAGE_ROOT_REAL)"
            fi
            ;;
          *)
            err "bundled library '$so_rel' $so_tag_name entry '$so_entry' is not \$ORIGIN-relative"
            ;;
        esac
      done
    done < <(printf '%s\n' "$so_dynamic" | grep -E '\((RPATH|RUNPATH)\)' || true)
    while IFS= read -r line; do
      so_needed="${line#*\[}"
      so_needed="${so_needed%%\]*}"
      if [[ "$so_needed" == libpython* ]]; then
        err "bundled library '$so_rel' has a libpython* DT_NEEDED: $so_needed (engine bundles must not depend on a Python interpreter)"
      fi
      # The accelerated packages load their GPU code through plugins. Check
      # those objects as well as the server stub before approving the bundle.
      if [[ "$BACKEND" == sycl || "$BACKEND" == rocm || ( "$ENGINE" == prism-llama.cpp && "$BACKEND" == cuda ) ]]; then
        case "$so_needed" in
          */* | '') err "invalid dependency in '$so_rel': $so_needed"; continue ;;
        esac
        for allowed in "${ALLOWLIST[@]}"; do
          if [ "$so_needed" = "$allowed" ]; then continue 2; fi
        done
        so_found=0
        for sdir in "$so_dir" "${SEARCH_DIRS[@]}"; do
          candidate="$sdir/$so_needed"
          if [ -f "$candidate" ] && is_in_package_root "$(realpath "$candidate")"; then
            so_found=1
            break
          fi
        done
        if [ "$so_found" -eq 0 ]; then
          err "bundled library '$so_rel' needs unapproved host library '$so_needed'"
        fi
      fi
    done < <(printf '%s\n' "$so_dynamic" | grep '(NEEDED)' || true)
    check_glibc_ceiling "$so_file" "$so_rel"
  done < <(find "$PACKAGE_ROOT_REAL" -type f \( -name '*.so' -o -name '*.so.*' \) | sort)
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
if [ "$CLASS" = "prebuilt-upstream" ]; then
  echo "  package root: $PACKAGE_ROOT_REAL"
fi
if [ -n "$MAX_REQUIRED" ]; then
  echo "  max required GLIBC version: $MAX_REQUIRED (limit: $GLIBC_MAX)"
fi
exit 0