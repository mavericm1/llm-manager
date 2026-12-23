#!/usr/bin/env bash
# build/drivers/cargo.sh — shared Cargo build driver (workstream 3B).
#
# Invoked by scripts/build-engine.sh after the pinned source has been
# acquired, commit-verified and patched. Implements ARCHITECTURE.md §4/§5
# for Rust engines (recipe driver = "cargo"), mirroring the staging and
# metadata-fragment interface of build/drivers/cmake.sh:
#
#   linkage = "fully-static" (toolchain nix:pkgsStatic):
#     Builds with the host Rust toolchain targeting
#     <host-arch>-unknown-linux-musl and
#     RUSTFLAGS="-C target-feature=+crt-static", producing a fully static
#     musl ELF (zero DT_NEEDED, no PT_INTERP — the same class the CMake
#     driver produces with the pkgsStatic musl toolchain). The musl Rust
#     target std must be installed in the rustc sysroot; bare host-glibc
#     builds are never accepted for this class. Host-native ISA leakage is
#     rejected: any --cargo-arg containing "target-cpu=native" (the
#     -C target-cpu=native / -Ctarget-cpu=native / RUSTFLAGS spellings)
#     fails the build (ARCHITECTURE.md §5), and the driver sets RUSTFLAGS
#     explicitly so an ambient RUSTFLAGS can never leak in.
#
#   linkage = "driver-dependent" (pinned build.image):
#     Runs the same Cargo build inside
#     `docker run --rm --network=none --user <uid>:<gid> -e HOME=/tmp
#     -v <src>:/src:ro -v <build>:/build ...` — network is disabled during
#     compilation (ARCHITECTURE.md §4) and the container runs as the
#     invoking user so host-mounted build outputs stay user-owned (0E F1). A
#     preceding `cargo fetch --locked` phase (with network, like the git
#     fetch phase of the harness) populates a shared CARGO_HOME so the
#     offline build phase inside the network-disabled container resolves
#     every dependency from the lockfile.
#
# Dependency policy: `cargo fetch --locked` runs once with network access
# (the same trust window as the source fetch); the compile itself always
# runs `cargo build --locked --offline` so compilation never touches the
# network. Pass --offline when dependencies are already vendored/pre-
# fetched to skip the fetch phase entirely.
#
# Outputs:
#   --out            the built package.executable, copied, mode 0755
#   --meta-out       JSON provenance fragment consumed by build-engine.sh:
#                    {"compiler", "cmake_version", "cargo_version",
#                     "cuda_version", "container_digest"}
#                    (cmake_version is always null for this driver; the
#                     exact rustc and cargo versions are recorded.)
#
# Usage:
#   cargo.sh --src DIR --build DIR --out FILE --executable NAME
#            --linkage <fully-static|driver-dependent>
#            [--image REF] [--backend cpu|cuda|vulkan] [--offline]
#            [--meta-out FILE] [--source-date-epoch INT]
#            [--target NAME]... [--cargo-arg ARG]...

set -euo pipefail

die() {
  echo "cargo driver: ERROR: $*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage: build/drivers/cargo.sh --src DIR --build DIR --out FILE --executable NAME
       --linkage <fully-static|driver-dependent>
       [--image <ref@sha256:...>] [--backend <cpu|cuda|vulkan>] [--offline]
       [--meta-out FILE] [--source-date-epoch INT]
       [--target NAME]... [--cargo-arg ARG]...
EOF
}

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

SRC_DIR=""
BUILD_DIR=""
OUT_FILE=""
EXECUTABLE=""
LINKAGE=""
IMAGE=""
BACKEND="cpu"
OFFLINE=0
META_OUT=""
SOURCE_DATE_EPOCH="0"
TARGETS=()
CARGO_ARGS=()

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
    --offline)
      OFFLINE=1
      shift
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
    --cargo-arg)
      [ "$#" -ge 2 ] || die "--cargo-arg requires a value"
      CARGO_ARGS+=("$2")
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
[ -f "$SRC_DIR/Cargo.toml" ] ||
  die "no Cargo.toml found under --src '$SRC_DIR' (the pinned tree must be a Cargo workspace)"

# Host-native ISA leakage guard (ARCHITECTURE.md §5): the Rust spelling of
# -march=native is "-C target-cpu=native" (also "-Ctarget-cpu=native" and
# inside RUSTFLAGS-style values). Reject every spelling at the recipe-arg
# level; the driver additionally sets RUSTFLAGS explicitly below so an
# ambient RUSTFLAGS can never leak into the build.
for arg in ${CARGO_ARGS[@]+"${CARGO_ARGS[@]}"}; do
  case "$arg" in
    *target-cpu=native*)
      die "cargo arg '$arg' contains host-native ISA leakage (target-cpu=native); refusing to build (ARCHITECTURE.md §5 host ISA leakage guard)"
      ;;
  esac
done

export SOURCE_DATE_EPOCH="$SOURCE_DATE_EPOCH"

# Resolve to absolute paths (the docker driver mounts them into the
# container, which requires absolute host paths).
SRC_DIR=$(readlink -f "$SRC_DIR")
mkdir -p "$BUILD_DIR"
BUILD_DIR=$(readlink -f "$BUILD_DIR")

# ---------------------------------------------------------------------------
# Shared steps
# ---------------------------------------------------------------------------

# Locate the built executable under the cargo target directory and copy it
# to --out with mode 0755.
locate_and_stage_executable() {
  local target_dir="$1"
  local built=""
  if [ -n "$target_dir" ] && [ -f "$BUILD_DIR/target/$target_dir/release/$EXECUTABLE" ]; then
    built="$BUILD_DIR/target/$target_dir/release/$EXECUTABLE"
  elif [ -f "$BUILD_DIR/target/release/$EXECUTABLE" ]; then
    built="$BUILD_DIR/target/release/$EXECUTABLE"
  else
    die "built executable '$EXECUTABLE' not found under $BUILD_DIR/target/$target_dir/release/ or $BUILD_DIR/target/release/"
  fi
  cp "$built" "$OUT_FILE"
  chmod 0755 "$OUT_FILE"
}

# write_meta_fragment $1=rustc line $2=cargo line $3=cuda (may be empty)
# $4=container digest (may be empty). cmake_version is always null: this
# driver compiles with Cargo, not CMake (recipe-schema.md §10 records
# compiler versions "where applicable").
write_meta_fragment() {
  [ -n "$META_OUT" ] || return 0
  python3 - "$META_OUT" "$1" "$2" "$3" "$4" <<'PY'
import json
import sys

out_path, compiler, cargo_version, cuda_version, container_digest = sys.argv[1:6]
fragment = {
    "compiler": compiler,
    "cmake_version": None,
    "cargo_version": cargo_version,
    "cuda_version": cuda_version if cuda_version else None,
    "container_digest": container_digest if container_digest else None,
}
with open(out_path, "w", encoding="utf-8") as fh:
    fh.write(json.dumps(fragment, indent=2, sort_keys=True) + "\n")
PY
}

# Assemble the shared cargo build argv (individual validated arguments,
# never a shell): --locked enforces the lockfile, --offline enforces that
# compilation never touches the network (dependencies were fetched in the
# trusted fetch phase).
cargo_build_argv() {
  local target_triple="$1"
  CARGO_BUILD_ARGS=(build --locked --offline --release)
  if [ -n "$target_triple" ]; then
    CARGO_BUILD_ARGS+=(--target "$target_triple")
  fi
  local t
  for t in "${TARGETS[@]}"; do
    CARGO_BUILD_ARGS+=(--bin "$t")
  done
  CARGO_BUILD_ARGS+=(${CARGO_ARGS[@]+"${CARGO_ARGS[@]}"})
}

# ---------------------------------------------------------------------------
# Driver dispatch
# ---------------------------------------------------------------------------

if [ "$LINKAGE" = "fully-static" ]; then
  command -v cargo >/dev/null 2>&1 ||
    die "cargo not found in PATH (a Rust toolchain with the musl target std installed is required for fully-static builds; see AGENTGUIDE.md §2)"
  command -v rustc >/dev/null 2>&1 ||
    die "rustc not found in PATH (a Rust toolchain with the musl target std installed is required for fully-static builds)"

  # Resolve the host triple and map it onto the musl static target.
  host_tuple=$(rustc -vV 2>/dev/null | awk '/^host: /{print $2}')
  [ -n "$host_tuple" ] || die "could not determine the rustc host triple (rustc -vV)"
  case "$host_tuple" in
    x86_64-unknown-linux-musl | aarch64-unknown-linux-musl)
      musl_triple="$host_tuple"
      ;;
    x86_64-unknown-linux-gnu) musl_triple="x86_64-unknown-linux-musl" ;;
    aarch64-unknown-linux-gnu) musl_triple="aarch64-unknown-linux-musl" ;;
    *)
      die "unsupported rustc host triple '$host_tuple' for fully-static musl builds (want *-unknown-linux-gnu or *-unknown-linux-musl)"
      ;;
  esac

  # The musl target standard library must be installed in the sysroot.
  sysroot=$(rustc --print sysroot 2>/dev/null)
  [ -n "$sysroot" ] || die "could not determine the rustc sysroot (rustc --print sysroot)"
  [ -d "$sysroot/lib/rustlib/$musl_triple/lib" ] ||
    die "musl target std not installed for $musl_triple (sysroot $sysroot lacks lib/rustlib/$musl_triple/lib; install the rustc musl std component)"

  # Fully static: crt-static links the musl libc statically; RUSTFLAGS is
  # set explicitly here so no ambient value can leak in.
  export RUSTFLAGS="-C target-feature=+crt-static"
  export CARGO_TARGET_DIR="$BUILD_DIR/target"

  if [ "$OFFLINE" -eq 0 ]; then
    echo "cargo driver: fetching locked dependencies (trusted fetch phase)" >&2
    (cd "$SRC_DIR" && cargo fetch --locked) ||
      die "cargo fetch --locked failed"
  fi

  cargo_build_argv "$musl_triple"
  echo "cargo driver: building targets: ${TARGETS[*]} ($musl_triple, crt-static)" >&2
  (cd "$SRC_DIR" && cargo "${CARGO_BUILD_ARGS[@]}") ||
    die "cargo build failed"

  locate_and_stage_executable "$musl_triple"

  compiler_line=$(rustc --version | head -n 1)
  cargo_line=$(cargo --version | head -n 1)
  write_meta_fragment "$compiler_line" "$cargo_line" "" ""
else
  # driver-dependent: pinned container, network disabled during compilation.
  command -v docker >/dev/null 2>&1 ||
    die "docker is required for driver-dependent builds but was not found in PATH"
  [ -n "$IMAGE" ] || die "linkage driver-dependent requires build.image (pinned container reference)"

  CARGO_HOME_DIR="$BUILD_DIR/cargo-home"
  mkdir -p "$CARGO_HOME_DIR"

  # Fetch phase (with network — the same trust window as the source fetch):
  # populate the shared CARGO_HOME from the lockfile. The container runs as
  # the invoking user (--user uid:gid, HOME=/tmp) so the fetched files in
  # the host-mounted /cargo-home bind directory stay user-owned (0E F1).
  if [ "$OFFLINE" -eq 0 ]; then
    echo "cargo driver: fetching locked dependencies in container $IMAGE (fetch phase)" >&2
    if ! docker run --rm \
      --user "$(id -u):$(id -g)" \
      -e HOME=/tmp \
      -v "$SRC_DIR:/src:ro" \
      -v "$CARGO_HOME_DIR:/cargo-home" \
      -e CARGO_HOME=/cargo-home \
      -e SOURCE_DATE_EPOCH \
      "$IMAGE" bash -ec 'cargo fetch --locked --manifest-path /src/Cargo.toml'; then
      die "cargo fetch --locked failed in container (image $IMAGE)"
    fi
  fi

  # Build phase: network disabled (ARCHITECTURE.md §4: "Disable network
  # access for compilation after fetching inputs").
  container_script="$BUILD_DIR/container-build.sh"
  {
    printf '%s\n' '#!/usr/bin/env bash' 'set -euo pipefail' 'cd /src'
    printf 'cargo'
    printf ' %q' build --locked --offline --release
    for t in "${TARGETS[@]}"; do
      printf ' %q' --bin "$t"
    done
    for arg in ${CARGO_ARGS[@]+"${CARGO_ARGS[@]}"}; do
      printf ' %q' "$arg"
    done
    printf '\n'
  } >"$container_script"
  chmod 0755 "$container_script"

  echo "cargo driver: building in container $IMAGE (network disabled)" >&2
  # Run as the invoking user (--user uid:gid, HOME=/tmp) so everything the
  # container writes into the host-mounted /build and /cargo-home bind
  # directories is owned by the host user (0E finding F1: root-owned
  # artifacts broke the host-side cleanup trap after a successful build).
  if ! docker run --rm --network=none \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -v "$SRC_DIR:/src:ro" \
    -v "$BUILD_DIR:/build" \
    -v "$CARGO_HOME_DIR:/cargo-home" \
    -e CARGO_HOME=/cargo-home \
    -e CARGO_TARGET_DIR=/build/target \
    -e SOURCE_DATE_EPOCH \
    "$IMAGE" bash /build/container-build.sh; then
    die "container build failed (image $IMAGE exited non-zero)"
  fi

  locate_and_stage_executable ""

  compiler_line=$(docker run --rm --network=none "$IMAGE" \
    bash -ec 'rustc --version' 2>/dev/null | head -n 1 || true)
  cargo_line=$(docker run --rm --network=none "$IMAGE" \
    bash -ec 'cargo --version' 2>/dev/null | head -n 1 || true)
  [ -n "$compiler_line" ] || die "could not determine the container rustc version (provenance required)"
  [ -n "$cargo_line" ] || die "could not determine the container cargo version (provenance required)"
  cuda_version=""
  if [ "$BACKEND" = "cuda" ]; then
    cuda_version=$(docker run --rm --network=none "$IMAGE" \
      bash -ec 'nvcc --version 2>/dev/null' 2>/dev/null |
      grep -oE 'release [0-9][0-9.]*' | head -n 1 || true)
    [ -n "$cuda_version" ] ||
      die "could not determine the CUDA toolkit version from the container (backend is cuda)"
  fi
  write_meta_fragment "$compiler_line" "$cargo_line" "$cuda_version" "$IMAGE"
fi