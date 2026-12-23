#!/usr/bin/env bash
# build-engine.sh — single local & CI build entrypoint (workstream 0C).
#
# Implements ARCHITECTURE.md §4 ("One build path") and the frozen Recipe
# Schema v1 staged-output contract (docs/contracts/recipe-schema.md §10):
#
#   scripts/build-engine.sh <variant.toml> [--out-dir <dir>] [--work-dir <dir>]
#       [--source-dir <local-git-checkout>] [--prebuilt-file <local-asset>]
#       [--source-date-epoch <int>]
#
# Pipeline (identical for local and CI):
#
#   1. Validate the merged recipe with the frozen v1 validator BEFORE any
#      network fetch; compute recipe_sha256 (canonical merged JSON) and
#      flake_lock_digest (SHA-256 of flake.lock).
#   2. Dispatch by mode:
#        mode = "build"    — acquire the pinned source (or a verified local
#                            checkout via --source-dir), apply ordered patches
#                            strictly (digest + zero-fuzz), then invoke the
#                            shared driver for the recipe's build.driver:
#                            build/drivers/cmake.sh (driver = "cmake") or
#                            build/drivers/cargo.sh (driver = "cargo", Rust
#                            engines per ARCHITECTURE.md §4).
#        mode = "prebuilt" — invoke the shared driver
#                            build/drivers/prebuilt.sh (verified upstream
#                            asset acquisition).
#   3. Mandatory ELF linkage gate (IDENTICAL for both modes): verify-elf
#      --class fully-static | driver-dependent | prebuilt-upstream on the
#      staged executable. The prebuilt-upstream class verifies the whole
#      staged package tree (bundled upstream .so files resolve through
#      --package-root; owner-approved Option 1 amendment).
#   4. Stage outputs atomically under
#      <out-dir>/<name>/<variant>/<upstream_version>-r<revision>/:
#      <executable>, licenses/<basename>, meta.json, manifest.unsigned.json.
#      Nothing is published unless every check passed.
#
# Nix integration: fully-static CPU builds need the pkgsStatic musl toolchain
# from `nix develop .#static-cpu`. When invoked outside that shell (and a
# fully-static build is required), this script re-enters
# `nix develop .#static-cpu --command ...` once. It never nests nix inside a
# flake-check sandbox derivation.

set -euo pipefail

die() {
  echo "build-engine: ERROR: $*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage: scripts/build-engine.sh <variant.toml> [options]

Build or verify-stage an engine package from a Recipe Schema v1 variant file.

Options:
  --out-dir <dir>             Output root (default: <repo>/build/out).
  --work-dir <dir>            Scratch directory for source/build trees
                              (default: a fresh mktemp dir; removed on
                              success, kept on failure for debugging).
  --source-dir <dir>          Use an existing local git checkout of the
                              pinned source instead of cloning (HEAD must
                              equal source.commit and the tree must be clean).
  --prebuilt-file <path>      Use a local file as the prebuilt upstream asset
                              instead of downloading prebuilt.urls (offline
                              / deterministic testing).
  --source-date-epoch <int>   SOURCE_DATE_EPOCH for reproducible builds
                              (default: 0).
  -h, --help                  Print this help and exit.
EOF
}

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

ORIG_ARGS=("$@")
VARIANT_TOML=""
OUT_DIR=""
WORK_DIR_OPT=""
SOURCE_DIR=""
PREBUILT_FILE=""
SOURCE_DATE_EPOCH="0"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --out-dir)
      [ "$#" -ge 2 ] || die "--out-dir requires a value"
      OUT_DIR="$2"
      shift 2
      ;;
    --work-dir)
      [ "$#" -ge 2 ] || die "--work-dir requires a value"
      WORK_DIR_OPT="$2"
      shift 2
      ;;
    --source-dir)
      [ "$#" -ge 2 ] || die "--source-dir requires a value"
      SOURCE_DIR="$2"
      shift 2
      ;;
    --prebuilt-file)
      [ "$#" -ge 2 ] || die "--prebuilt-file requires a value"
      PREBUILT_FILE="$2"
      shift 2
      ;;
    --source-date-epoch)
      [ "$#" -ge 2 ] || die "--source-date-epoch requires a value"
      [[ "$2" =~ ^[0-9]+$ ]] || die "--source-date-epoch must be a non-negative integer, got '$2'"
      SOURCE_DATE_EPOCH="$2"
      shift 2
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    -*)
      die "unknown option '$1' (see --help)"
      ;;
    *)
      if [ -z "$VARIANT_TOML" ]; then
        VARIANT_TOML="$1"
        shift
      else
        die "unexpected extra argument '$1' (see --help)"
      fi
      ;;
  esac
done

[ -n "$VARIANT_TOML" ] || { usage >&2; exit 1; }
[ -f "$VARIANT_TOML" ] || die "recipe file '$VARIANT_TOML' does not exist"

# ---------------------------------------------------------------------------
# Repo layout & cleanup traps
# ---------------------------------------------------------------------------

ABS_SELF=$(readlink -f "${BASH_SOURCE[0]}")
REPO_ROOT=$(cd -- "$(dirname -- "$ABS_SELF")/.." && pwd)
VALIDATOR="$REPO_ROOT/recipes/schema/v1/validate-recipe.py"
FLAKE_LOCK="$REPO_ROOT/flake.lock"

VARIANT_TOML=$(readlink -f "$VARIANT_TOML")
RECIPE_DIR=$(dirname -- "$VARIANT_TOML")

[ -f "$VALIDATOR" ] || die "frozen validator not found: $VALIDATOR"
[ -f "$FLAKE_LOCK" ] || die "flake.lock not found: $FLAKE_LOCK"

if [ -z "$OUT_DIR" ]; then
  OUT_DIR="$REPO_ROOT/build/out"
fi
mkdir -p "$OUT_DIR"
OUT_DIR=$(readlink -f "$OUT_DIR")

BUILD_OK=0
STAGE=""
WORK_DIR=""
WORK_DIR_CREATED=0
TMP_DIR=""

on_exit() {
  # Preserve the script's real exit status: capture it first and re-exit
  # with it at the end. Cleanup failures (e.g. an rm -rf hitting files the
  # user cannot remove) must never clobber a successful exit or turn a
  # pipeline failure into a different code — they only warn on stderr
  # (0E finding F1: root-owned container artifacts made the post-success
  # cleanup trap exit 1 after the package was already published).
  local rc=$?
  if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
    if ! rm -rf "$TMP_DIR"; then
      echo "build-engine: WARNING: could not remove temp dir $TMP_DIR; left in place for manual cleanup" >&2
    fi
  fi
  if [ "$BUILD_OK" -eq 1 ]; then
    if [ "$WORK_DIR_CREATED" -eq 1 ] && [ -n "$WORK_DIR" ] && [ -d "$WORK_DIR" ]; then
      if ! rm -rf "$WORK_DIR"; then
        echo "build-engine: WARNING: could not remove work dir $WORK_DIR; left in place for manual cleanup" >&2
      fi
    fi
  else
    if [ -n "$STAGE" ] && [ -d "$STAGE" ]; then
      if ! rm -rf "$STAGE"; then
        echo "build-engine: WARNING: could not remove staging dir $STAGE; left in place for manual cleanup" >&2
      fi
    fi
    if [ "$WORK_DIR_CREATED" -eq 1 ] && [ -n "$WORK_DIR" ] && [ -d "$WORK_DIR" ]; then
      echo "build-engine: work directory kept for debugging: $WORK_DIR" >&2
    fi
  fi
  exit "$rc"
}
trap on_exit EXIT

sha256_of() {
  sha256sum "$1" | cut -d ' ' -f 1
}

# A musl toolchain is "present" when $CC itself targets musl, or when the
# target-prefixed pkgsStatic compilers are on PATH (nix develop .#static-cpu).
have_musl_toolchain() {
  local arch prefix
  if [ -n "${CC:-}" ] && command -v "$CC" >/dev/null 2>&1 &&
    "$CC" -dumpmachine 2>/dev/null | grep -q 'musl'; then
    return 0
  fi
  for arch in x86_64 aarch64; do
    prefix="${arch}-unknown-linux-musl-"
    if command -v "${prefix}gcc" >/dev/null 2>&1 &&
      command -v "${prefix}g++" >/dev/null 2>&1; then
      return 0
    fi
  done
  return 1
}

# ---------------------------------------------------------------------------
# Step 1 — validation BEFORE any fetch (frozen recipe-schema.md §9)
# ---------------------------------------------------------------------------

TMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/llm-manager-build-engine.XXXXXX")

MERGED_JSON="$TMP_DIR/recipe-merged.json"

echo "build-engine: validating recipe $VARIANT_TOML" >&2
python3 "$VALIDATOR" "$VARIANT_TOML" >"$MERGED_JSON" ||
  die "recipe validation failed (see validator errors above); nothing was fetched"

RECIPE_SHA256=$(sha256_of "$MERGED_JSON")
FLAKE_LOCK_DIGEST=$(sha256_of "$FLAKE_LOCK")

MODE=$(jq -r '.mode' "$MERGED_JSON")
NAME=$(jq -r '.name' "$MERGED_JSON")
VARIANT=$(jq -r '.variant' "$MERGED_JSON")
REVISION=$(jq -r '.revision' "$MERGED_JSON")
UPSTREAM_VERSION=$(jq -r '.source.upstream_version' "$MERGED_JSON")
COMMIT=$(jq -r '.source.commit' "$MERGED_JSON")
REPO_URL=$(jq -r '.source.repo' "$MERGED_JSON")
LINKAGE=$(jq -r '.compatibility.linkage' "$MERGED_JSON")
ARCH=$(jq -r '.compatibility.arch' "$MERGED_JSON")
BACKEND=$(jq -r '.compatibility.backend' "$MERGED_JSON")
EXECUTABLE=$(jq -r '.package.executable' "$MERGED_JSON")
DRIVER=$(jq -r '.build.driver // empty' "$MERGED_JSON")
TOOLCHAIN=$(jq -r '.build.toolchain // empty' "$MERGED_JSON")
IMAGE=$(jq -r '.build.image // empty' "$MERGED_JSON")
GLIBC_MIN=$(jq -r '.compatibility.glibc_min // empty' "$MERGED_JSON")

case "$MODE" in
  build | prebuilt) ;;
  *) die "merged recipe has invalid mode '$MODE'" ;;
esac

# Flag/option consistency with the selected mode.
if [ "$MODE" = "build" ] && [ -n "$PREBUILT_FILE" ]; then
  die "--prebuilt-file is only valid for mode = \"prebuilt\" recipes"
fi
if [ "$MODE" = "prebuilt" ] && [ -n "$SOURCE_DIR" ]; then
  die "--source-dir is only valid for mode = \"build\" recipes"
fi

# ---------------------------------------------------------------------------
# Re-enter the Nix musl static-cpu shell when a fully-static build is needed
# and we are not already inside it (never nested inside a flake-check
# derivation; see the header note).
# ---------------------------------------------------------------------------

# The static-cpu shell re-entry is a CMake-driver concern (the pkgsStatic
# musl C/C++ toolchain). Cargo fully-static builds use the Rust musl target
# instead and are validated by build/drivers/cargo.sh itself, so the
# re-entry applies only to driver = "cmake" (workstream 3B).
if [ "$MODE" = "build" ] && [ "$DRIVER" = "cmake" ] && [ "$LINKAGE" = "fully-static" ] &&
  [ "${LLMGR_BUILD_ENGINE_REEXEC:-0}" != "1" ] && ! have_musl_toolchain; then
  echo "build-engine: entering nix develop .#static-cpu (pkgsStatic musl toolchain)" >&2
  # exec replaces this process (EXIT traps do not run), so clean up first.
  rm -rf "$TMP_DIR"
  TMP_DIR=""
  exec env LLMGR_BUILD_ENGINE_REEXEC=1 \
    nix develop "$REPO_ROOT#static-cpu" --command bash "$ABS_SELF" "${ORIG_ARGS[@]}"
fi
if [ "$MODE" = "build" ] && [ "$DRIVER" = "cmake" ] &&
  [ "${LLMGR_BUILD_ENGINE_REEXEC:-0}" = "1" ] && ! have_musl_toolchain; then
  die "static-cpu environment does not provide a musl toolchain; check nix/static-cpu.nix"
fi

# ---------------------------------------------------------------------------
# Work dir, staging dir and final output location
# ---------------------------------------------------------------------------

if [ -n "$WORK_DIR_OPT" ]; then
  mkdir -p "$WORK_DIR_OPT"
  WORK_DIR=$(readlink -f "$WORK_DIR_OPT")
else
  WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/llm-manager-build-work.XXXXXX")
  WORK_DIR_CREATED=1
fi
rm -rf "$WORK_DIR/src" "$WORK_DIR/build" "$WORK_DIR/deps"

STAGE=$(mktemp -d "$OUT_DIR/.staging-XXXXXX")
FINAL_DIR="$OUT_DIR/$NAME/$VARIANT/$UPSTREAM_VERSION-r$REVISION"
if [ -e "$FINAL_DIR" ]; then
  die "staged output '$FINAL_DIR' already exists; remove it or bump the recipe revision"
fi

export SOURCE_DATE_EPOCH="$SOURCE_DATE_EPOCH"

# ---------------------------------------------------------------------------
# Step 2 — dispatch by mode
# ---------------------------------------------------------------------------

if [ "$MODE" = "build" ]; then
  case "$DRIVER" in
    cmake | cargo) ;;
    *) die "unsupported build driver '$DRIVER' (supported drivers: 'cmake', 'cargo'; see ARCHITECTURE.md §4)" ;;
  esac
  if [ "$LINKAGE" = "fully-static" ] && [ -z "$TOOLCHAIN" ]; then
    die "fully-static build requires build.toolchain = \"nix:pkgsStatic\""
  fi

  # --- acquire the pinned source -----------------------------------------
  SRC_DIR="$WORK_DIR/src"
  if [ -n "$SOURCE_DIR" ]; then
    [ -d "$SOURCE_DIR" ] || die "--source-dir '$SOURCE_DIR' does not exist"
    SOURCE_DIR=$(readlink -f "$SOURCE_DIR")
    git -C "$SOURCE_DIR" rev-parse --git-dir >/dev/null 2>&1 ||
      die "--source-dir '$SOURCE_DIR' is not a git repository"
    head_sha=$(git -C "$SOURCE_DIR" rev-parse HEAD)
    [ "$head_sha" = "$COMMIT" ] ||
      die "--source-dir HEAD ($head_sha) does not match pinned source.commit ($COMMIT)"
    [ -z "$(git -C "$SOURCE_DIR" status --porcelain)" ] ||
      die "--source-dir '$SOURCE_DIR' has uncommitted changes; the pinned tree must be clean"
    cp -a "$SOURCE_DIR" "$SRC_DIR"
    head_sha=$(git -C "$SRC_DIR" rev-parse HEAD)
    [ "$head_sha" = "$COMMIT" ] ||
      die "copied source HEAD ($head_sha) does not match pinned source.commit ($COMMIT)"
    echo "build-engine: using local source checkout $SOURCE_DIR @ $head_sha" >&2
  else
    mkdir -p "$SRC_DIR"
    git -C "$SRC_DIR" init -q
    git -C "$SRC_DIR" remote add origin "$REPO_URL"
    echo "build-engine: fetching $REPO_URL @ $COMMIT" >&2
    git -C "$SRC_DIR" fetch -q --depth 1 origin "$COMMIT" ||
      die "failed to fetch pinned commit $COMMIT from $REPO_URL"
    git -C "$SRC_DIR" checkout -q --detach FETCH_HEAD
    head_sha=$(git -C "$SRC_DIR" rev-parse HEAD)
    [ "$head_sha" = "$COMMIT" ] ||
      die "fetched HEAD ($head_sha) does not match pinned source.commit ($COMMIT)"
  fi

  # --- submodules: init and verify each pinned commit ----------------------
  while IFS=$'\t' read -r sub_path sub_commit; do
    [ -n "$sub_path" ] || continue
    git -C "$SRC_DIR" submodule update --init -- "$sub_path" ||
      die "failed to initialize submodule '$sub_path'"
    sub_head=$(git -C "$SRC_DIR/$sub_path" rev-parse HEAD) ||
      die "submodule '$sub_path' has no checked-out commit"
    [ "$sub_head" = "$sub_commit" ] ||
      die "submodule '$sub_path' HEAD ($sub_head) does not match pinned commit ($sub_commit)"
  done < <(jq -r '.source.submodules[] | .path + "\t" + .commit' "$MERGED_JSON")

  # --- dependency pins: fetch and verify each sha256 -----------------------
  if jq -e '.source.dep | length > 0' "$MERGED_JSON" >/dev/null; then
    mkdir -p "$WORK_DIR/deps"
    while IFS=$'\t' read -r dep_name dep_url dep_sha; do
      [ -n "$dep_name" ] || continue
      echo "build-engine: fetching dependency '$dep_name' from $dep_url" >&2
      curl -fsSL --proto '=https' --tlsv1.2 -o "$WORK_DIR/deps/$dep_name" "$dep_url" ||
        die "failed to fetch dependency '$dep_name' from $dep_url"
      dep_actual=$(sha256_of "$WORK_DIR/deps/$dep_name")
      [ "$dep_actual" = "$dep_sha" ] ||
        die "dependency '$dep_name' sha256 mismatch: expected $dep_sha, got $dep_actual"
    done < <(jq -r '.source.dep[] | .name + "\t" + .url + "\t" + .sha256' "$MERGED_JSON")
  fi

  # --- patches: strict, ordered, zero-fuzz (frozen recipe-schema.md §7) ----
  while IFS=$'\t' read -r patch_file patch_sha; do
    [ -n "$patch_file" ] || continue
    # Defensive re-check of the relative-path rules (the validator already
    # rejected traversal/absolute paths at schema level).
    patch_safe=1
    case "$patch_file" in
      /* | *\\*) patch_safe=0 ;;
    esac
    IFS='/' read -ra patch_parts <<<"$patch_file"
    for part in "${patch_parts[@]}"; do
      if [ -z "$part" ] || [ "$part" = ".." ]; then
        patch_safe=0
      fi
    done
    [ "$patch_safe" -eq 1 ] ||
      die "patch file path '$patch_file' is not a safe relative path"

    patch_path="$RECIPE_DIR/$patch_file"
    [ -f "$patch_path" ] || die "patch file '$patch_file' not found at '$patch_path'"
    patch_actual=$(sha256_of "$patch_path")
    [ "$patch_actual" = "$patch_sha" ] ||
      die "patch '$patch_file' sha256 mismatch: expected $patch_sha, got $patch_actual (refusing to apply)"
    git -C "$SRC_DIR" apply --check --unidiff-zero "$patch_path" ||
      die "patch '$patch_file' does not apply cleanly to the pinned tree (zero-fuzz policy)"
    git -C "$SRC_DIR" apply --unidiff-zero "$patch_path"
    echo "build-engine: applied patch $patch_file" >&2
  done < <(jq -r '.patches[] | .file + "\t" + .sha256' "$MERGED_JSON")

  # --- copy license texts from the (patched) source tree -------------------
  mkdir -p "$STAGE/licenses"
  while IFS= read -r -d '' license_rel; do
    [ -n "$license_rel" ] || continue
    license_src="$SRC_DIR/$license_rel"
    [ -f "$license_src" ] ||
      die "license file '$license_rel' not found in the source tree"
    cp "$license_src" "$STAGE/licenses/$(basename -- "$license_rel")"
  done < <(jq -j '.package.license_files[] + "\u0000"' "$MERGED_JSON")

  # --- shared build driver (CMake+Ninja or Cargo, per build.driver) --------
  driver_args=(
    --src "$SRC_DIR"
    --build "$WORK_DIR/build"
    --out "$STAGE/$EXECUTABLE"
    --executable "$EXECUTABLE"
    --linkage "$LINKAGE"
    --backend "$BACKEND"
    --meta-out "$TMP_DIR/meta-fragment.json"
    --source-date-epoch "$SOURCE_DATE_EPOCH"
  )
  if [ -n "$IMAGE" ]; then
    driver_args+=(--image "$IMAGE")
  fi
  while IFS= read -r -d '' target; do
    [ -n "$target" ] || continue
    driver_args+=(--target "$target")
  done < <(jq -j '.build.targets[] + "\u0000"' "$MERGED_JSON")
  while IFS= read -r -d '' build_arg; do
    [ -n "$build_arg" ] || continue
    if [ "$DRIVER" = "cargo" ]; then
      driver_args+=(--cargo-arg "$build_arg")
    else
      driver_args+=(--cmake-arg "$build_arg")
    fi
  done < <(jq -j '.build.args[] + "\u0000"' "$MERGED_JSON")

  if [ "$DRIVER" = "cargo" ]; then
    "$REPO_ROOT/build/drivers/cargo.sh" "${driver_args[@]}"
  else
    "$REPO_ROOT/build/drivers/cmake.sh" "${driver_args[@]}"
  fi
else
  # mode == "prebuilt": verified upstream asset acquisition driver.
  prebuilt_args=(
    --recipe "$MERGED_JSON"
    --out "$STAGE/$EXECUTABLE"
    --licenses-dir "$STAGE/licenses"
    --meta-out "$TMP_DIR/meta-fragment.json"
    --work-dir "$WORK_DIR"
  )
  if [ -n "$PREBUILT_FILE" ]; then
    prebuilt_args+=(--asset "$PREBUILT_FILE")
  fi
  "$REPO_ROOT/build/drivers/prebuilt.sh" "${prebuilt_args[@]}"
fi

# ---------------------------------------------------------------------------
# Step 3 — mandatory ELF linkage gate (IDENTICAL for both modes; §10)
# ---------------------------------------------------------------------------

STAGED_EXE_REL="$(jq -r '.staged_executable // empty' "$TMP_DIR/meta-fragment.json" 2>/dev/null || true)"
if [ -n "$STAGED_EXE_REL" ]; then
  STAGED_EXE="$STAGE/$STAGED_EXE_REL"
  OUTPUT_EXE_REL="$STAGED_EXE_REL"
else
  STAGED_EXE="$STAGE/$EXECUTABLE"
  OUTPUT_EXE_REL="$EXECUTABLE"
fi
[ -f "$STAGED_EXE" ] || die "driver did not produce the staged executable '$STAGED_EXE'"
chmod 0755 "$STAGED_EXE"

echo "build-engine: running verify-elf gate (class=$LINKAGE)" >&2
case "$LINKAGE" in
  fully-static)
    verify-elf --class fully-static --arch "$ARCH" "$STAGED_EXE" ||
      die "verify-elf gate FAILED for '$EXECUTABLE' (class fully-static); refusing to publish"
    ;;
  prebuilt-upstream)
    # Owner-approved Option 1 amendment (ARCHITECTURE.md §5): the whole
    # staged package tree (executable + bundled upstream .so files, with
    # in-root relative symlinks) is the verification root, so every local
    # DT_NEEDED resolves through --package-root.
    [ -n "$GLIBC_MIN" ] || die "prebuilt-upstream linkage requires compatibility.glibc_min"
    verify-elf --class prebuilt-upstream --engine "$NAME" --backend "$BACKEND" --glibc-max "$GLIBC_MIN" --arch "$ARCH" --package-root "$STAGE" "$STAGED_EXE" ||
      die "verify-elf gate FAILED for '$EXECUTABLE' (class prebuilt-upstream); refusing to publish"
    ;;
  *)
    [ -n "$GLIBC_MIN" ] || die "driver-dependent linkage requires compatibility.glibc_min"
    case "$BACKEND" in
      cuda | vulkan | rocm) ;;
      *) die "driver-dependent verification requires backend cuda, vulkan or rocm, got '$BACKEND'" ;;
    esac
    verify-elf --class driver-dependent --backend "$BACKEND" --glibc-max "$GLIBC_MIN" --arch "$ARCH" "$STAGED_EXE" ||
      die "verify-elf gate FAILED for '$EXECUTABLE' (class driver-dependent); refusing to publish"
    ;;
esac

# ---------------------------------------------------------------------------
# Step 4 — meta.json + manifest.unsigned.json, then atomic publication
# ---------------------------------------------------------------------------

EXE_SHA256=$(sha256_of "$STAGED_EXE")
EXE_SIZE=$(stat -c %s "$STAGED_EXE")

python3 - "$MERGED_JSON" "$TMP_DIR/meta-fragment.json" "$STAGE" "$RECIPE_SHA256" \
  "$FLAKE_LOCK_DIGEST" "$SOURCE_DATE_EPOCH" "$EXE_SHA256" "$EXE_SIZE" "$OUTPUT_EXE_REL" <<'PY'
import json
import os
import sys

(
    merged_path,
    fragment_path,
    stage_dir,
    recipe_sha256,
    flake_lock_digest,
    source_date_epoch,
    exe_sha256,
    exe_size,
    exe_name,
) = sys.argv[1:10]

with open(merged_path, encoding="utf-8") as fh:
    merged = json.load(fh)
with open(fragment_path, encoding="utf-8") as fh:
    fragment = json.load(fh)

mode = merged["mode"]
source = merged["source"]
compat = merged["compatibility"]
package = merged["package"]

outputs = [{"path": exe_name, "sha256": exe_sha256, "size": int(exe_size)}]

meta = {
    "schema": 1,
    "name": merged["name"],
    "variant": merged["variant"],
    "recipe_revision": merged["revision"],
    "mode": mode,
    "recipe_sha256": recipe_sha256,
    "upstream_version": source["upstream_version"],
    "commit": source["commit"],
    "submodules": source["submodules"],
    "dep": source["dep"],
    "patches": [
        {"file": p["file"], "sha256": p["sha256"]} for p in merged["patches"]
    ],
    # Build fields: null/empty for prebuilt (nothing was compiled here).
    "driver": None,
    "toolchain": None,
    "image": None,
    "args": [],
    "targets": [],
    "environment": None,
    "outputs": outputs,
    "prebuilt": None,
}
if mode == "build":
    build = merged["build"]
    meta["driver"] = build["driver"]
    meta["toolchain"] = build.get("toolchain")
    meta["image"] = build.get("image")
    meta["args"] = build["args"]
    meta["targets"] = build["targets"]
    meta["environment"] = {
        "flake_lock_digest": flake_lock_digest,
        "compiler": fragment.get("compiler"),
        "cmake_version": fragment.get("cmake_version"),
        "cuda_version": fragment.get("cuda_version"),
        "container_digest": fragment.get("container_digest"),
        "source_date_epoch": int(source_date_epoch),
    }
    # Cargo-driver builds record the exact cargo version alongside the
    # rustc compiler line (workstream 3B; recipe-schema.md §10 records
    # toolchain versions "where applicable").
    if fragment.get("cargo_version") is not None:
        meta["environment"]["cargo_version"] = fragment["cargo_version"]
    # ROCm builds record the ROCm release the HIP toolchain came from
    # (same "where applicable" latitude as cuda_version above).
    if fragment.get("rocm_version") is not None:
        meta["environment"]["rocm_version"] = fragment["rocm_version"]
else:
    prebuilt = fragment["prebuilt"]
    # The 0C prebuilt driver records the exact byte size of the acquired
    # upstream asset; fail closed if it is missing (0H consumes
    # prebuilt.asset_size as the artifact 'size' — no fallback allowed).
    asset_size = prebuilt.get("asset_size")
    if type(asset_size) is not int or asset_size < 1:
        sys.exit(
            "build-engine: ERROR: prebuilt driver fragment has no valid "
            f"prebuilt.asset_size (got {asset_size!r}); refusing to stage"
        )
    meta["prebuilt"] = prebuilt

manifest = {
    "schema": 1,
    "name": merged["name"],
    "variant": merged["variant"],
    "upstream_version": source["upstream_version"],
    "commit": source["commit"],
    "recipe_revision": merged["revision"],
    "mode": mode,
    "adapter": package["adapter"],
    "adapter_version": package["adapter_version"],
    "executable": package["executable"],
    "os": compat["os"],
    "arch": compat["arch"],
    "backend": compat["backend"],
    "linkage": compat["linkage"],
    "cpu_features": compat["cpu_features"],
    "formats": compat["formats"],
    "executable_sha256": exe_sha256,
    "executable_size": int(exe_size),
    "license_files": package["license_files"],
}
if compat["linkage"] in ("driver-dependent", "prebuilt-upstream"):
    # Both classes run against the host glibc runtime; the manifest
    # records the declared minimum (0G/0H consume it as the artifact
    # compatibility floor).
    manifest["glibc_min"] = compat["glibc_min"]
backend = compat["backend"]
if backend in ("cuda", "vulkan", "sycl", "rocm"):
    manifest[backend] = compat[backend]


def dump(name: str, document: dict) -> None:
    path = os.path.join(stage_dir, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


dump("meta.json", meta)
dump("manifest.unsigned.json", manifest)
PY

# Atomic publication: the staging directory was created under $OUT_DIR (same
# filesystem), so the final rename is atomic. Nothing is visible at
# $FINAL_DIR until every gate above passed.
mkdir -p "$(dirname -- "$FINAL_DIR")"
mv "$STAGE" "$FINAL_DIR"
BUILD_OK=1

echo "build-engine: staged package published at:" >&2
echo "  $FINAL_DIR" >&2
