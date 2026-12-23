#!/usr/bin/env bash
# build/drivers/cmake.sh — shared CMake+Ninja build driver (workstream 0C).
#
# Invoked by scripts/build-engine.sh after the pinned source has been
# acquired, commit-verified and patched. Implements ARCHITECTURE.md §4/§5:
#
#   linkage = "fully-static" (toolchain nix:pkgsStatic):
#     Builds with the Nix pkgsStatic musl toolchain. When not already inside
#     `nix develop .#static-cpu` (no musl compiler reachable), the driver
#     re-enters that shell once via `nix develop .#static-cpu --command ...`
#     and re-runs itself. The musl compilers are used exclusively — bare
#     cc/g++ are never invoked for musl static builds (0N convention).
#     Audits <build>/compile_commands.json and refuses to build when any
#     compiler command contains -march=native or -mtune=native (host ISA
#     leakage guard, ARCHITECTURE.md §5).
#
#   linkage = "driver-dependent" (pinned build.image):
#     Runs the same CMake+Ninja configure/build sequence inside
#     `docker run --rm --network=none --user <uid>:<gid> -e HOME=/tmp
#     -v <src>:/src:ro -v <build>:/build ...` — network is disabled during
#     compilation (ARCHITECTURE.md §4) and the container runs as the
#     invoking user so host-mounted build outputs stay user-owned (0E F1).
#
# Outputs:
#   --out            the built package.executable, copied, mode 0755
#   --meta-out       JSON provenance fragment consumed by build-engine.sh:
#                    {"compiler", "cmake_version", "cuda_version",
#                     "rocm_version", "container_digest"}
#
# Usage:
#   cmake.sh --src DIR --build DIR --out FILE --executable NAME
#            --linkage <fully-static|driver-dependent>
#            [--image REF] [--backend cpu|cuda|vulkan|rocm] [--meta-out FILE]
#            [--source-date-epoch INT] [--target NAME]... [--cmake-arg ARG]...

set -euo pipefail

die() {
  echo "cmake driver: ERROR: $*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage: build/drivers/cmake.sh --src DIR --build DIR --out FILE --executable NAME
       --linkage <fully-static|driver-dependent>
       [--image <ref@sha256:...>] [--backend <cpu|cuda|vulkan|rocm>]
       [--meta-out FILE] [--source-date-epoch INT]
       [--target NAME]... [--cmake-arg ARG]...
EOF
}

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

ORIG_ARGS=("$@")
SRC_DIR=""
BUILD_DIR=""
OUT_FILE=""
EXECUTABLE=""
LINKAGE=""
IMAGE=""
BACKEND="cpu"
META_OUT=""
SOURCE_DATE_EPOCH="0"
TARGETS=()
CMAKE_ARGS=()

while [ "$#" -gt 0 ]; do
  case "$1" in
    --src)
      [ "$#" -ge 2 ] || die "--src requires a value"
      SRC_DIR="$2"
      shift 2
      ;;
    --build)
      [ "$#" -ge 2 ] || die "--build requires a value"
      BUILD_DIR="$2"
      shift 2
      ;;
    --out)
      [ "$#" -ge 2 ] || die "--out requires a value"
      OUT_FILE="$2"
      shift 2
      ;;
    --executable)
      [ "$#" -ge 2 ] || die "--executable requires a value"
      EXECUTABLE="$2"
      shift 2
      ;;
    --linkage)
      [ "$#" -ge 2 ] || die "--linkage requires a value"
      LINKAGE="$2"
      shift 2
      ;;
    --image)
      [ "$#" -ge 2 ] || die "--image requires a value"
      IMAGE="$2"
      shift 2
      ;;
    --backend)
      [ "$#" -ge 2 ] || die "--backend requires a value"
      BACKEND="$2"
      shift 2
      ;;
    --meta-out)
      [ "$#" -ge 2 ] || die "--meta-out requires a value"
      META_OUT="$2"
      shift 2
      ;;
    --source-date-epoch)
      [ "$#" -ge 2 ] || die "--source-date-epoch requires a value"
      [[ "$2" =~ ^[0-9]+$ ]] || die "--source-date-epoch must be a non-negative integer, got '$2'"
      SOURCE_DATE_EPOCH="$2"
      shift 2
      ;;
    --target)
      [ "$#" -ge 2 ] || die "--target requires a value"
      TARGETS+=("$2")
      shift 2
      ;;
    --cmake-arg)
      [ "$#" -ge 2 ] || die "--cmake-arg requires a value"
      CMAKE_ARGS+=("$2")
      shift 2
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

[ -n "$SRC_DIR" ] && [ -d "$SRC_DIR" ] || die "--src must be an existing directory"
[ -n "$BUILD_DIR" ] || die "--build is required"
[ -n "$OUT_FILE" ] || die "--out is required"
[ -n "$EXECUTABLE" ] || die "--executable is required"
case "$LINKAGE" in
  fully-static | driver-dependent) ;;
  *) die "--linkage must be fully-static or driver-dependent, got '$LINKAGE'" ;;
esac
[ "${#TARGETS[@]}" -gt 0 ] || die "at least one --target is required"
case "$BACKEND" in
  cpu | cuda | vulkan | rocm) ;;
  *) die "--backend must be cpu, cuda, vulkan or rocm, got '$BACKEND'" ;;
esac

ABS_SELF=$(readlink -f "${BASH_SOURCE[0]}")
REPO_ROOT=$(cd -- "$(dirname -- "$ABS_SELF")/../.." && pwd)

export SOURCE_DATE_EPOCH="$SOURCE_DATE_EPOCH"

# Resolve to absolute paths (the docker driver mounts them into the
# container, which requires absolute host paths).
SRC_DIR=$(readlink -f "$SRC_DIR")
mkdir -p "$BUILD_DIR"
BUILD_DIR=$(readlink -f "$BUILD_DIR")

# ---------------------------------------------------------------------------
# Musl toolchain resolution (fully-static path)
# ---------------------------------------------------------------------------

# Echo the compiler to use for $1 in {CC, CXX}: prefer $CC/$CXX when it
# already targets musl; otherwise the target-prefixed pkgsStatic compilers
# that `nix develop .#static-cpu` puts on PATH. Never bare cc/g++: the
# plain names in the dev shell may resolve to the GNU toolchain (0N note).
pick_musl_compiler() {
  local env_name="$1"
  local cand="" arch prefix name
  if [ "$env_name" = "CC" ]; then
    cand="${CC:-}"
  else
    cand="${CXX:-}"
  fi
  if [ -n "$cand" ] && command -v "$cand" >/dev/null 2>&1 &&
    "$cand" -dumpmachine 2>/dev/null | grep -q 'musl'; then
    printf '%s\n' "$cand"
    return 0
  fi
  for arch in x86_64 aarch64; do
    prefix="${arch}-unknown-linux-musl-"
    if [ "$env_name" = "CC" ]; then
      name="${prefix}gcc"
    else
      name="${prefix}g++"
    fi
    if command -v "$name" >/dev/null 2>&1; then
      printf '%s\n' "$name"
      return 0
    fi
  done
  return 1
}

if [ "$LINKAGE" = "fully-static" ] &&
  [ "${LLMGR_CMAKE_DRIVER_REEXEC:-0}" != "1" ]; then
  if ! pick_musl_compiler CC >/dev/null 2>&1 || ! pick_musl_compiler CXX >/dev/null 2>&1; then
    echo "cmake driver: no musl toolchain reachable; entering nix develop .#static-cpu" >&2
    exec env LLMGR_CMAKE_DRIVER_REEXEC=1 \
      nix develop "$REPO_ROOT#static-cpu" --command bash "$ABS_SELF" "${ORIG_ARGS[@]}"
  fi
fi

# ---------------------------------------------------------------------------
# Shared post-configure steps (host side)
# ---------------------------------------------------------------------------

audit_compile_commands() {
  local cc_file="$BUILD_DIR/compile_commands.json"
  [ -f "$cc_file" ] ||
    die "compile_commands.json not found under $BUILD_DIR — cannot audit for host-native ISA leakage"
  if grep -qE -e '-m(tune|arch)=native' "$cc_file"; then
    die "compile_commands.json contains host-native ISA flags (-march=native / -mtune=native); refusing to build (ARCHITECTURE.md §5 host ISA leakage guard)"
  fi
}

locate_and_stage_executable() {
  local built=""
  if [ -f "$BUILD_DIR/bin/$EXECUTABLE" ]; then
    built="$BUILD_DIR/bin/$EXECUTABLE"
  elif [ -f "$BUILD_DIR/$EXECUTABLE" ]; then
    built="$BUILD_DIR/$EXECUTABLE"
  else
    die "built executable '$EXECUTABLE' not found under $BUILD_DIR/bin/ or $BUILD_DIR/"
  fi
  cp "$built" "$OUT_FILE"
  chmod 0755 "$OUT_FILE"
}

write_meta_fragment() {
  # $1 = compiler line, $2 = cmake line, $3 = cuda version (may be empty),
  # $4 = rocm version (may be empty), $5 = container digest (may be empty).
  [ -n "$META_OUT" ] || return 0
  python3 - "$META_OUT" "$1" "$2" "$3" "$4" "$5" <<'PY'
import json
import sys

out_path, compiler, cmake_version, cuda_version, rocm_version, container_digest = sys.argv[1:7]
fragment = {
    "compiler": compiler,
    "cmake_version": cmake_version,
    "cuda_version": cuda_version if cuda_version else None,
    "rocm_version": rocm_version if rocm_version else None,
    "container_digest": container_digest if container_digest else None,
}
with open(out_path, "w", encoding="utf-8") as fh:
    fh.write(json.dumps(fragment, indent=2, sort_keys=True) + "\n")
PY
}

# ---------------------------------------------------------------------------
# Driver dispatch
# ---------------------------------------------------------------------------

if [ "$LINKAGE" = "fully-static" ]; then
  CC_BIN=$(pick_musl_compiler CC) ||
    die "no musl C compiler found (expected \$CC targeting musl or ${ARCH:-x86_64}-unknown-linux-musl-gcc on PATH; run inside nix develop .#static-cpu)"
  CXX_BIN=$(pick_musl_compiler CXX) ||
    die "no musl C++ compiler found (expected \$CXX targeting musl or *-unknown-linux-musl-g++ on PATH; run inside nix develop .#static-cpu)"

  command -v cmake >/dev/null 2>&1 || die "cmake not found in PATH"
  command -v ninja >/dev/null 2>&1 || die "ninja not found in PATH"

  mkdir -p "$BUILD_DIR"
  CONFIGURE_ARGS=(
    -S "$SRC_DIR"
    -B "$BUILD_DIR"
    -G Ninja
    "-DCMAKE_C_COMPILER=$CC_BIN"
    "-DCMAKE_CXX_COMPILER=$CXX_BIN"
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    -DBUILD_SHARED_LIBS=OFF
  )
  has_build_type=0
  for arg in ${CMAKE_ARGS[@]+"${CMAKE_ARGS[@]}"}; do
    case "$arg" in
      -DCMAKE_BUILD_TYPE=*) has_build_type=1 ;;
    esac
  done
  if [ "$has_build_type" -eq 0 ]; then
    CONFIGURE_ARGS+=(-DCMAKE_BUILD_TYPE=Release)
  fi
  CONFIGURE_ARGS+=(${CMAKE_ARGS[@]+"${CMAKE_ARGS[@]}"})

  echo "cmake driver: configuring ($CC_BIN)" >&2
  cmake "${CONFIGURE_ARGS[@]}" || die "cmake configure failed"

  # Audit BEFORE building: compile_commands.json is written at configure
  # time; fail fast on host-native ISA leakage (ARCHITECTURE.md §5).
  audit_compile_commands

  echo "cmake driver: building targets: ${TARGETS[*]}" >&2
  cmake --build "$BUILD_DIR" --target "${TARGETS[@]}" -j "$(nproc)" ||
    die "cmake build failed"

  locate_and_stage_executable

  compiler_line=$("$CXX_BIN" --version | head -n 1)
  cmake_line=$(cmake --version | head -n 1)
  write_meta_fragment "$compiler_line" "$cmake_line" "" "" ""
else
  # driver-dependent: pinned container, network disabled during compilation.
  command -v docker >/dev/null 2>&1 ||
    die "docker is required for driver-dependent builds but was not found in PATH"
  [ -n "$IMAGE" ] || die "linkage driver-dependent requires build.image (pinned container reference)"

  mkdir -p "$BUILD_DIR"
  container_script="$BUILD_DIR/container-build.sh"
  {
    printf '%s\n' '#!/usr/bin/env bash' 'set -euo pipefail'
    printf 'cmake'
    printf ' %q' -S /src -B /build -G Ninja \
      -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DBUILD_SHARED_LIBS=OFF
    has_build_type=0
    for arg in ${CMAKE_ARGS[@]+"${CMAKE_ARGS[@]}"}; do
      case "$arg" in
        -DCMAKE_BUILD_TYPE=*) has_build_type=1 ;;
      esac
    done
    if [ "$has_build_type" -eq 0 ]; then
      printf ' %q' -DCMAKE_BUILD_TYPE=Release
    fi
    for arg in ${CMAKE_ARGS[@]+"${CMAKE_ARGS[@]}"}; do
      printf ' %q' "$arg"
    done
    printf '\ncmake --build /build --target'
    for target in "${TARGETS[@]}"; do
      printf ' %q' "$target"
    done
    printf ' -j %q\n' "$(nproc)"
  } >"$container_script"
  chmod 0755 "$container_script"

  echo "cmake driver: building in container $IMAGE (network disabled)" >&2
  # Run the container as the invoking user (--user uid:gid, HOME=/tmp) so
  # every file written into the host-mounted /build bind directory is owned
  # by the host user. Root-owned artifacts could not be removed by the host
  # user and made the build-engine.sh cleanup trap fail after a successful
  # build (0E finding F1).
  if ! docker run --rm --network=none \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -v "$SRC_DIR:/src:ro" \
    -v "$BUILD_DIR:/build" \
    -e SOURCE_DATE_EPOCH \
    "$IMAGE" bash /build/container-build.sh; then
    die "container build failed (image $IMAGE exited non-zero)"
  fi

  audit_compile_commands
  locate_and_stage_executable

  compiler_line=$(docker run --rm --network=none "$IMAGE" \
    bash -ec 'c++ --version 2>/dev/null || cc --version' 2>/dev/null | head -n 1 || true)
  cmake_line=$(docker run --rm --network=none "$IMAGE" \
    bash -ec 'cmake --version 2>/dev/null' 2>/dev/null | head -n 1 || true)
  [ -n "$compiler_line" ] || die "could not determine the container compiler version (provenance required)"
  [ -n "$cmake_line" ] || die "could not determine the container CMake version (provenance required)"
  cuda_version=""
  if [ "$BACKEND" = "cuda" ]; then
    cuda_version=$(docker run --rm --network=none "$IMAGE" \
      bash -ec 'nvcc --version 2>/dev/null' 2>/dev/null |
      grep -oE 'release [0-9][0-9.]*' | head -n 1 || true)
    [ -n "$cuda_version" ] ||
      die "could not determine the CUDA toolkit version from the container (backend is cuda)"
  fi
  rocm_version=""
  if [ "$BACKEND" = "rocm" ]; then
    # /opt/rocm/.info/version is the ROCm release the container ships
    # (e.g. "6.4.4-129"); the meta fragment records it as build provenance.
    rocm_version=$(docker run --rm --network=none "$IMAGE" \
      bash -ec 'cat /opt/rocm/.info/version 2>/dev/null' 2>/dev/null |
      head -n 1 || true)
    [ -n "$rocm_version" ] ||
      die "could not determine the ROCm version from the container (backend is rocm)"
  fi
  write_meta_fragment "$compiler_line" "$cmake_line" "$cuda_version" "$rocm_version" "$IMAGE"
fi
