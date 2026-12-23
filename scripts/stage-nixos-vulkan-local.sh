#!/usr/bin/env bash
# stage-nixos-vulkan-local.sh — re-stage a portable Vulkan build for bare
# NixOS (workstream 2I "Vulkan Backend Recipe, Portable Build, Missing-Loader
# Proof & Real Intel Arc B390 GPU Qualification").
#
# The portable Vulkan package produced by scripts/build-engine.sh (the frozen
# Recipe Schema v1 staged output, docs/contracts/recipe-schema.md §10) is
# built inside the pinned Docker builder and links against the generic
# /lib64/ld-linux-x86-64.so.2 loader. On a bare NixOS host that loader path
# does not exist, so the executable cannot run even when the Vulkan driver
# stack is present. This script produces a NixOS-local re-staging of such a
# package WITHOUT ever mutating the portable artifact:
#
#   scripts/stage-nixos-vulkan-local.sh <portable-vulkan-staged-dir>
#       [--out-dir <dir>] [--vulkan-loader-lib <dir>]
#
# Pipeline (mirrors scripts/stage-nixos-cuda-local.sh):
#
#   1. Validate the staged package: manifest.unsigned.json, meta.json,
#      licenses/ and the executable; backend must be "vulkan" and linkage
#      "driver-dependent"; the executable is re-hashed against the manifest
#      before anything is copied.
#   2. Discover the Nix glibc dynamic loader (NIX_LD) and its directory
#      (NIX_GLIBC_LIB) from the PT_INTERP of a Nix-store binary on PATH
#      (`readelf -l "$(command -v env)"`) — zero impure `nix eval`.
#   3. Verify the Vulkan loader locations: /run/opengl-driver/lib/libvulkan.so.1
#      (the NixOS driver stack) and, when given, the --vulkan-loader-lib
#      directory; warn (non-fatal) when neither carries the loader.
#   4. Copy the package atomically (staging temp directory + rename) under
#      <out-dir>/<name>/<variant>-nixos-local/<upstream_version>-r<revision>/,
#      rewrite the staged executable with
#        patchelf --set-interpreter "$NIX_LD" \
#                --set-rpath "$NIX_GLIBC_LIB[:$VULKAN_LOADER_LIB]:/run/opengl-driver/lib"
#      and chmod 0755. --vulkan-loader-lib names an extra search directory
#      (e.g. a vulkan-loader store path on hosts whose /run/opengl-driver/lib
#      does not carry libvulkan.so.1); it is always appended last after
#      /run/opengl-driver/lib for parity with the CUDA stager.
#   5. Verify the rewritten ELF: PT_INTERP equals NIX_LD, RUNPATH carries the
#      search directories, and every DT_NEEDED entry is on the frozen
#      allowlist (libc.so.6, libm.so.6, libdl.so.2, libpthread.so.0,
#      librt.so.1, ld-linux-x86-64.so.2, libvulkan.so.1 — zero
#      libshaderc/libstdc++/libgomp; Shaderc is linked STATICALLY into the
#      portable build and compiles GLSL -> SPIR-V at runtime).
#   6. Recompute executable_sha256/executable_size and rewrite
#      manifest.unsigned.json (variant + digest + size ONLY: the staged
#      manifest is parsed with DisallowUnknownFields downstream, so no new
#      fields may appear) and meta.json (variant, outputs[0] digest/size,
#      nixos_local: true, portable_release_eligible: false,
#      source_portable_sha256: the original portable executable digest).
#
# The result feeds
#   llmmgr engine build --staged-dir <out-dir>/<name>/<variant>-nixos-local/<version>
# and is explicitly NOT eligible for portable release publication.
#
# Run inside `nix develop` on NixOS (patchelf, readelf, jq must be on PATH).

set -euo pipefail

die() {
  echo "stage-nixos-vulkan-local: ERROR: $*" >&2
  exit 1
}

info() {
  echo "stage-nixos-vulkan-local: $*"
}

usage() {
  cat <<'EOF'
Usage: scripts/stage-nixos-vulkan-local.sh <portable-vulkan-staged-dir> [options]

Re-stage a portable Vulkan staged build (recipe-schema.md §10 layout) so it
runs directly on bare NixOS: the executable's PT_INTERP is rewritten to the
Nix glibc loader and its RUNPATH to "<nix-glibc-lib>[:<vulkan-loader-lib>]:
/run/opengl-driver/lib". The portable source package is never modified; the
result is a local-build source with portable_release_eligible recorded as
false in meta.json.

Options:
  --out-dir <dir>          Output root (default: <repo>/build/out). The
                           package is staged under
                           <out-dir>/<name>/<variant>-nixos-local/
                           <upstream_version>-r<revision>/.
  --vulkan-loader-lib <dir>
                           Extra RUNPATH directory holding libvulkan.so.1
                           (e.g. a vulkan-loader Nix store path) for hosts
                           whose /run/opengl-driver/lib does not carry the
                           loader.
  -h, --help               Print this help and exit.
EOF
}

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

SRC_DIR=""
OUT_DIR=""
VULKAN_LOADER_LIB=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --out-dir)
      [ "$#" -ge 2 ] || die "--out-dir requires a value"
      OUT_DIR="$2"
      shift 2
      ;;
    --vulkan-loader-lib)
      [ "$#" -ge 2 ] || die "--vulkan-loader-lib requires a value"
      VULKAN_LOADER_LIB="$2"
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
      if [ -z "$SRC_DIR" ]; then
        SRC_DIR="$1"
        shift
      else
        die "unexpected positional argument '$1' (exactly one staged directory is accepted)"
      fi
      ;;
  esac
done

[ -n "$SRC_DIR" ] || {
  usage >&2
  die "a <portable-vulkan-staged-dir> is required"
}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -z "$OUT_DIR" ]; then
  OUT_DIR="$REPO_ROOT/build/out"
fi

if [ -n "$VULKAN_LOADER_LIB" ]; then
  [ -d "$VULKAN_LOADER_LIB" ] || die "--vulkan-loader-lib '$VULKAN_LOADER_LIB' is not an existing directory"
  VULKAN_LOADER_LIB="$(cd "$VULKAN_LOADER_LIB" && pwd)"
fi

# ---------------------------------------------------------------------------
# Tool dependencies (all provided by `nix develop`)
# ---------------------------------------------------------------------------

for tool in jq readelf patchelf sha256sum; do
  command -v "$tool" >/dev/null 2>&1 || die "required tool '$tool' not on PATH (run inside 'nix develop')"
done

# ---------------------------------------------------------------------------
# 1. Validate the staged portable package (read-only)
# ---------------------------------------------------------------------------

[ -d "$SRC_DIR" ] || die "staged directory '$SRC_DIR' does not exist"
SRC_DIR="$(cd "$SRC_DIR" && pwd)"

MANIFEST="$SRC_DIR/manifest.unsigned.json"
META="$SRC_DIR/meta.json"
[ -f "$MANIFEST" ] || die "'$MANIFEST' not found (not a staged build directory?)"
[ -f "$META" ] || die "'$META' not found (not a staged build directory?)"

MANIFEST_JSON="$(cat "$MANIFEST")" || die "read $MANIFEST"
echo "$MANIFEST_JSON" | jq -e . >/dev/null 2>&1 || die "manifest.unsigned.json is not valid JSON"

NAME="$(echo "$MANIFEST_JSON" | jq -r '.name')"
VARIANT="$(echo "$MANIFEST_JSON" | jq -r '.variant')"
UPSTREAM_VERSION="$(echo "$MANIFEST_JSON" | jq -r '.upstream_version')"
RECIPE_REVISION="$(echo "$MANIFEST_JSON" | jq -r '.recipe_revision')"
EXECUTABLE="$(echo "$MANIFEST_JSON" | jq -r '.executable')"
MANIFEST_SHA="$(echo "$MANIFEST_JSON" | jq -r '.executable_sha256')"
MANIFEST_SIZE="$(echo "$MANIFEST_JSON" | jq -r '.executable_size')"
BACKEND="$(echo "$MANIFEST_JSON" | jq -r '.backend')"
LINKAGE="$(echo "$MANIFEST_JSON" | jq -r '.linkage')"

for field in name variant upstream_version recipe_revision executable executable_sha256 executable_size backend linkage; do
  value="$(echo "$MANIFEST_JSON" | jq -r ".$field")"
  [ "$value" != "null" ] && [ -n "$value" ] || die "manifest field '$field' is missing or empty"
done

[ "$BACKEND" = "vulkan" ] || die "manifest backend is '$BACKEND', want 'vulkan' (this script only re-stages Vulkan packages)"
[ "$LINKAGE" = "driver-dependent" ] || die "manifest linkage is '$LINKAGE', want 'driver-dependent'"
case "$VARIANT" in
*-nixos-local)
  die "manifest variant '$VARIANT' is already a NixOS-local re-staging; refusing to re-stage a re-staging"
  ;;
esac

SRC_EXEC="$SRC_DIR/$EXECUTABLE"
[ -f "$SRC_EXEC" ] && [ ! -L "$SRC_EXEC" ] || die "staged executable '$SRC_EXEC' is not a regular file"

# Every listed license file must be present under the flat licenses/
# directory (the frozen staged layout, recipe-schema.md §10).
while IFS= read -r lic; do
  lic_base="$(basename "$lic")"
  [ -f "$SRC_DIR/licenses/$lic_base" ] || die "license file 'licenses/$lic_base' (manifest entry '$lic') is missing"
done < <(echo "$MANIFEST_JSON" | jq -r '.license_files[]')

info "validating portable package: $NAME $VARIANT $UPSTREAM_VERSION-r$RECIPE_REVISION"
SRC_SHA="$(sha256sum "$SRC_EXEC" | cut -d ' ' -f 1)"
[ "$SRC_SHA" = "$MANIFEST_SHA" ] || die "executable SHA-256 mismatch: manifest $MANIFEST_SHA, on-disk $SRC_SHA"
SRC_SIZE="$(stat -c %s "$SRC_EXEC")"
[ "$SRC_SIZE" = "$MANIFEST_SIZE" ] || die "executable size mismatch: manifest $MANIFEST_SIZE, on-disk $SRC_SIZE"
info "source executable verified: sha256 $SRC_SHA, size $SRC_SIZE bytes"

# ---------------------------------------------------------------------------
# 2. Discover the Nix glibc loader from a Nix-store binary on PATH
#    (zero impure `nix eval`: the PT_INTERP of `env` IS the loader path).
# ---------------------------------------------------------------------------

ENV_BIN="$(command -v env)" || die "'env' not found on PATH"
NIX_LD="$(readelf -l "$ENV_BIN" |
  sed -n 's/.*Requesting program interpreter: \(\/nix\/store\/[^]]*\).*/\1/p' |
  head -n 1)"
[ -n "$NIX_LD" ] || die "could not discover the Nix dynamic loader from '$ENV_BIN' (run inside 'nix develop' on NixOS; expected a /nix/store PT_INTERP)"
[ -f "$NIX_LD" ] || die "discovered loader '$NIX_LD' does not exist"
NIX_GLIBC_LIB="$(dirname "$NIX_LD")"
info "Nix glibc loader: $NIX_LD"
info "glibc library directory: $NIX_GLIBC_LIB"

# ---------------------------------------------------------------------------
# 3. Verify the Vulkan loader locations (non-fatal warnings).
# ---------------------------------------------------------------------------

LOADER_RESOLVABLE=0
if [ -e /run/opengl-driver/lib/libvulkan.so.1 ]; then
  info "driver stubs: /run/opengl-driver/lib/libvulkan.so.1 present"
  LOADER_RESOLVABLE=1
fi
if [ -n "$VULKAN_LOADER_LIB" ]; then
  if [ -e "$VULKAN_LOADER_LIB/libvulkan.so.1" ]; then
    info "vulkan loader lib: $VULKAN_LOADER_LIB/libvulkan.so.1 present"
    LOADER_RESOLVABLE=1
  else
    echo "stage-nixos-vulkan-local: WARNING: '$VULKAN_LOADER_LIB/libvulkan.so.1' not found;" >&2
    echo "stage-nixos-vulkan-local: WARNING: the staged executable will not resolve the Vulkan loader from --vulkan-loader-lib" >&2
  fi
fi
if [ "$LOADER_RESOLVABLE" -eq 0 ]; then
  echo "stage-nixos-vulkan-local: WARNING: no libvulkan.so.1 found in /run/opengl-driver/lib or --vulkan-loader-lib;" >&2
  echo "stage-nixos-vulkan-local: WARNING: the staged executable will not run until a Vulkan loader is reachable" >&2
fi

# ---------------------------------------------------------------------------
# 4. Atomic copy + patchelf re-write
# ---------------------------------------------------------------------------

VERSION_DIR="${UPSTREAM_VERSION}-r${RECIPE_REVISION}"
DEST_PARENT="$OUT_DIR/$NAME/${VARIANT}-nixos-local"
DEST="$DEST_PARENT/$VERSION_DIR"
NEW_VARIANT="${VARIANT}-nixos-local"

# RUNPATH: glibc directory first, optional Vulkan loader directory, then the
# NixOS driver stack (parity with the CUDA stager's tail element).
RUNPATH_VALUE="$NIX_GLIBC_LIB"
if [ -n "$VULKAN_LOADER_LIB" ]; then
  RUNPATH_VALUE="$RUNPATH_VALUE:$VULKAN_LOADER_LIB"
fi
RUNPATH_VALUE="$RUNPATH_VALUE:/run/opengl-driver/lib"

mkdir -p "$DEST_PARENT"
STAGING="$(mktemp -d "$DEST_PARENT/.staging-XXXXXX")"
cleanup() {
  if [ -n "${STAGING:-}" ] && [ -d "$STAGING" ]; then
    rm -rf "$STAGING"
  fi
}
trap cleanup EXIT

info "copying package to the staging directory"
cp "$SRC_EXEC" "$STAGING/$EXECUTABLE"
cp -a "$SRC_DIR/licenses" "$STAGING/licenses"
chmod 0755 "$STAGING/$EXECUTABLE"

info "rewriting the ELF: interpreter -> $NIX_LD, RUNPATH -> $RUNPATH_VALUE"
patchelf --set-interpreter "$NIX_LD" --set-rpath "$RUNPATH_VALUE" "$STAGING/$EXECUTABLE"
chmod 0755 "$STAGING/$EXECUTABLE"

# ---------------------------------------------------------------------------
# 5. Verify the rewritten ELF (PT_INTERP, RUNPATH, DT_NEEDED allowlist).
# ---------------------------------------------------------------------------

STAGED_EXEC="$STAGING/$EXECUTABLE"

GOT_INTERP="$(LC_ALL=C readelf -l "$STAGED_EXEC" |
  sed -n 's/.*Requesting program interpreter: \([^]]*\)\].*/\1/p' |
  head -n 1)"
[ "$GOT_INTERP" = "$NIX_LD" ] || die "PT_INTERP is '$GOT_INTERP', want '$NIX_LD'"

DUMP="$(LC_ALL=C readelf -d "$STAGED_EXEC")"

RUNPATH="$(echo "$DUMP" | sed -n 's/.*(RUNPATH).*\[\(.*\)\]/\1/p' | head -n 1)"
[ -n "$RUNPATH" ] || RUNPATH="$(echo "$DUMP" | sed -n 's/.*(RPATH).*\[\(.*\)\]/\1/p' | head -n 1)"
[ -n "$RUNPATH" ] || die "the rewritten executable carries no RUNPATH/RPATH"
case ":$RUNPATH:" in
*":$NIX_GLIBC_LIB:"*) ;;
*) die "RUNPATH '$RUNPATH' does not carry the glibc directory '$NIX_GLIBC_LIB'" ;;
esac
if [ -n "$VULKAN_LOADER_LIB" ]; then
  case ":$RUNPATH:" in
  *":$VULKAN_LOADER_LIB:"*) ;;
  *) die "RUNPATH '$RUNPATH' does not carry the Vulkan loader directory '$VULKAN_LOADER_LIB'" ;;
  esac
fi
case ":$RUNPATH:" in
*":/run/opengl-driver/lib:"*) ;;
*) die "RUNPATH '$RUNPATH' does not carry /run/opengl-driver/lib" ;;
esac

# DT_NEEDED allowlist: exactly the driver-dependent portable Vulkan vocabulary
# plus the loader itself. libshaderc/libstdc++/libgomp are statically linked
# into the portable build (or disabled outright) and must never appear.
ALLOWLIST=" libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1 ld-linux-x86-64.so.2 libvulkan.so.1 "
NEEDED_LINES="$(echo "$DUMP" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')"
NEEDED_COUNT=0
while IFS= read -r needed; do
  [ -n "$needed" ] || continue
  NEEDED_COUNT=$((NEEDED_COUNT + 1))
  case "$ALLOWLIST" in
  *" $needed "*) ;;
  *) die "DT_NEEDED '$needed' is not on the frozen allowlist" ;;
  esac
done <<<"$NEEDED_LINES"
[ "$NEEDED_COUNT" -ge 1 ] || die "the rewritten executable carries no DT_NEEDED entries"
for forbidden in libshaderc libstdc++ libgomp; do
  if printf '%s\n' "$NEEDED_LINES" | grep -q "$forbidden"; then
    die "the rewritten executable must not reference $forbidden (statically linked or disabled by design)"
  fi
done
info "ELF verified: PT_INTERP $GOT_INTERP, RUNPATH $RUNPATH, $NEEDED_COUNT DT_NEEDED entries (allowlist clean)"

# ---------------------------------------------------------------------------
# 6. Recompute digests and rewrite manifest.unsigned.json + meta.json.
# ---------------------------------------------------------------------------

NEW_SHA="$(sha256sum "$STAGED_EXEC" | cut -d ' ' -f 1)"
NEW_SIZE="$(stat -c %s "$STAGED_EXEC")"
info "re-staged executable: sha256 $NEW_SHA, size $NEW_SIZE bytes"

# manifest.unsigned.json: variant + digest + size ONLY. The staged manifest
# is parsed with DisallowUnknownFields downstream (installer/localbuild.go),
# so no additional fields may be introduced here.
jq -S \
  --arg variant "$NEW_VARIANT" \
  --arg sha "$NEW_SHA" \
  --argjson size "$NEW_SIZE" \
  '.variant = $variant | .executable_sha256 = $sha | .executable_size = $size' \
  "$MANIFEST" >"$STAGING/manifest.unsigned.json"

# meta.json: variant, outputs[0] digest/size and the NixOS-local provenance
# flags. meta tolerates unknown fields (recipe-schema.md §10 "at minimum").
jq -S \
  --arg variant "$NEW_VARIANT" \
  --arg sha "$NEW_SHA" \
  --argjson size "$NEW_SIZE" \
  --arg sourceSha "$SRC_SHA" \
  '.variant = $variant
   | .outputs[0].sha256 = $sha
   | .outputs[0].size = $size
   | .nixos_local = true
   | .portable_release_eligible = false
   | .source_portable_sha256 = $sourceSha' \
  "$META" >"$STAGING/meta.json"

# Sanity: the rewritten JSON must parse and the two records must agree on
# the executable identity (the installer cross-checks them).
jq -e . >/dev/null "$STAGING/manifest.unsigned.json" || die "rewritten manifest.unsigned.json is not valid JSON"
jq -e . >/dev/null "$STAGING/meta.json" || die "rewritten meta.json is not valid JSON"
META_SHA="$(jq -r '.outputs[0].sha256' "$STAGING/meta.json")"
MANIFEST_SHA_NEW="$(jq -r '.executable_sha256' "$STAGING/manifest.unsigned.json")"
[ "$META_SHA" = "$MANIFEST_SHA_NEW" ] || die "internal error: meta/manifest executable digests disagree"

# Promote only AFTER staging, patching and verification succeeded so an
# earlier error never leaves $DEST destroyed.
if [ -e "$DEST" ]; then
  info "replacing existing re-staging at $DEST"
  rm -rf "$DEST"
fi
mv "$STAGING" "$DEST"
STAGING=""

info "staged NixOS-local package: $DEST"
info "  variant: $NEW_VARIANT (portable_release_eligible: false)"
info "  ingest with: llmmgr engine build --staged-dir $DEST"
