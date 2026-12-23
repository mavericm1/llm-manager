#!/usr/bin/env bash
# build/drivers/prebuilt.sh — verified upstream prebuilt acquisition driver
# (workstream 0C), implementing the prebuilt-first policy (ARCHITECTURE.md
# §1/§4) and recipe-schema.md §5.5/§10.
#
# Acquires the pinned upstream release asset (downloading prebuilt.urls in
# order via curl, or using a local file via --asset for deterministic
# offline testing), verifies the exact archive sha256 BEFORE any extraction,
# safely extracts tar.zst / tar.gz / tar.xz / zip (or handles a raw
# executable), locates prebuilt.executable_path, verifies
# prebuilt.executable_sha256 when pinned, copies every
# [package].license_files entry out of the archive, and stages the
# executable for the caller's mandatory verify-elf gate.
#
# Extraction is strict: absolute paths, '..' traversal, hardlinks and
# device/fifo/socket entries are rejected BEFORE anything is written. The
# single documented exception (owner-approved Option 1 amendment,
# ARCHITECTURE.md §5/§6): linkage "prebuilt-upstream" recipes additionally
# allow RELATIVE symlinks that resolve strictly inside the extraction root
# (official upstream release tarballs carry versioned .so chains like
# libggml.so -> libggml.so.1 -> libggml.so.1.3.0); the rules match
# internal/engines/installer/extract.go (ExtractLimits.AllowInRootSymlinks)
# for tar archives. ZIP links are limited to same-directory library names.
#
# For linkage "prebuilt-upstream" the ENTIRE extracted package tree is
# copied into the staged root (a single top-level wrapper directory such
# as llama-b13465/ is flattened; subdirectory layouts such as bin/<exe> +
# sibling lib/*.so keep their relative structure so $ORIGIN/../lib stays
# valid inside --package-root <staged-root>), so the caller's verify-elf
# gate can validate every local .so with --package-root <staged-root>.
# [package].license_files may be empty when [package].upstream_license is
# set (the license record then lives in meta.json's prebuilt fragment
# instead of licenses/).
#
# Usage:
#   prebuilt.sh --recipe <merged-recipe.json> --out FILE --licenses-dir DIR
#               --meta-out FILE [--asset LOCAL_FILE] [--work-dir DIR]

set -euo pipefail

die() {
  echo "prebuilt driver: ERROR: $*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage: build/drivers/prebuilt.sh --recipe MERGED_JSON --out FILE
       --licenses-dir DIR --meta-out FILE [--asset LOCAL_FILE] [--work-dir DIR]

  --recipe        Path to the canonical merged recipe JSON (validator output).
  --out           Destination of the staged executable (copied, mode 0755).
  --licenses-dir  Directory receiving licenses/<basename> copies.
  --meta-out      JSON provenance fragment: {"prebuilt": {...}}.
  --asset         Use this local file as the upstream asset instead of
                  downloading prebuilt.urls (offline / deterministic tests).
  --work-dir      Scratch directory (default: fresh mktemp dir, removed on
                  exit).
EOF
}

RECIPE_JSON=""
OUT_FILE=""
LICENSES_DIR=""
META_OUT=""
ASSET_IN=""
WORK_DIR=""
WORK_DIR_CREATED=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --recipe)
      [ "$#" -ge 2 ] || die "--recipe requires a value"
      RECIPE_JSON="$2"
      shift 2
      ;;
    --out)
      [ "$#" -ge 2 ] || die "--out requires a value"
      OUT_FILE="$2"
      shift 2
      ;;
    --licenses-dir)
      [ "$#" -ge 2 ] || die "--licenses-dir requires a value"
      LICENSES_DIR="$2"
      shift 2
      ;;
    --meta-out)
      [ "$#" -ge 2 ] || die "--meta-out requires a value"
      META_OUT="$2"
      shift 2
      ;;
    --asset)
      [ "$#" -ge 2 ] || die "--asset requires a value"
      ASSET_IN="$2"
      shift 2
      ;;
    --work-dir)
      [ "$#" -ge 2 ] || die "--work-dir requires a value"
      WORK_DIR="$2"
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

[ -n "$RECIPE_JSON" ] && [ -f "$RECIPE_JSON" ] || die "--recipe must be an existing merged recipe JSON"
[ -n "$OUT_FILE" ] || die "--out is required"
[ -n "$LICENSES_DIR" ] || die "--licenses-dir is required"
[ -n "$META_OUT" ] || die "--meta-out is required"

if [ -n "$WORK_DIR" ]; then
  mkdir -p "$WORK_DIR"
else
  WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/llm-manager-prebuilt.XXXXXX")
  WORK_DIR_CREATED=1
fi

on_exit() {
  if [ "$WORK_DIR_CREATED" -eq 1 ] && [ -d "$WORK_DIR" ]; then
    rm -rf "$WORK_DIR"
  fi
}
trap on_exit EXIT

# ---------------------------------------------------------------------------
# Read the [prebuilt] table + license list from the merged recipe
# ---------------------------------------------------------------------------

ARCHIVE_SHA=$(jq -r '.prebuilt.sha256' "$RECIPE_JSON")
ARCHIVE_FORMAT=$(jq -r '.prebuilt.archive_format' "$RECIPE_JSON")
EXECUTABLE_PATH=$(jq -r '.prebuilt.executable_path' "$RECIPE_JSON")
PINNED_EXE_SHA=$(jq -r '.prebuilt.executable_sha256 // empty' "$RECIPE_JSON")
PACKAGE_EXECUTABLE=$(jq -r '.package.executable' "$RECIPE_JSON")
LINKAGE=$(jq -r '.compatibility.linkage // empty' "$RECIPE_JSON")
UPSTREAM_LICENSE=$(jq -r '.package.upstream_license // empty' "$RECIPE_JSON")

mapfile -d '' URLS < <(jq -j '.prebuilt.urls[] + "\u0000"' "$RECIPE_JSON")
mapfile -d '' LICENSE_FILES < <(jq -j '.package.license_files[]? + "\u0000"' "$RECIPE_JSON")

[ -n "$ARCHIVE_SHA" ] && [ "$ARCHIVE_SHA" != "null" ] || die "recipe has no prebuilt.sha256"
[ -n "$ARCHIVE_FORMAT" ] || die "recipe has no prebuilt.archive_format"
[ -n "$EXECUTABLE_PATH" ] || die "recipe has no prebuilt.executable_path"
[ "${#URLS[@]}" -gt 0 ] || die "recipe prebuilt.urls is empty"

# License record: either in-archive license_files or an upstream_license
# reference (the frozen validator enforces one of the two for every
# prebuilt recipe; this is the driver's defensive re-check).
if [ "${#LICENSE_FILES[@]}" -eq 0 ] && [ -z "$UPSTREAM_LICENSE" ]; then
  die "recipe has neither package.license_files entries nor package.upstream_license"
fi

# ---------------------------------------------------------------------------
# Acquire the asset (local file or download, mirrors tried in order)
# ---------------------------------------------------------------------------

ASSET="$WORK_DIR/prebuilt-asset"
SOURCE_KIND="download"
if [ -n "$ASSET_IN" ]; then
  [ -f "$ASSET_IN" ] || die "--asset file '$ASSET_IN' does not exist"
  cp "$ASSET_IN" "$ASSET"
  SOURCE_KIND="local-file"
  echo "prebuilt driver: using local asset $ASSET_IN" >&2
else
  fetched=0
  for url in "${URLS[@]}"; do
    echo "prebuilt driver: fetching $url" >&2
    if curl -fsSL --proto '=https' --tlsv1.2 -o "$ASSET" "$url"; then
      fetched=1
      break
    fi
    echo "prebuilt driver: fetch failed for $url; trying next mirror" >&2
  done
  [ "$fetched" -eq 1 ] || die "all prebuilt asset URLs failed"
fi

# ---------------------------------------------------------------------------
# Verify the archive sha256 BEFORE any extraction (frozen recipe-schema §5.5)
# ---------------------------------------------------------------------------

actual_sha=$(sha256sum "$ASSET" | cut -d ' ' -f 1)
[ "$actual_sha" = "$ARCHIVE_SHA" ] ||
  die "prebuilt asset sha256 mismatch: expected $ARCHIVE_SHA, got $actual_sha (refusing to extract)"
echo "prebuilt driver: archive sha256 verified ($actual_sha)" >&2

# ---------------------------------------------------------------------------
# Safe extraction (strict: no absolute paths, no '..', no hardlinks, no
# device/fifo/socket entries — rejected BEFORE anything is written).
# linkage "prebuilt-upstream" additionally honors RELATIVE symlinks whose
# target resolves strictly inside the extraction root (rules match
# internal/engines/installer/extract.go writeSymlink entry for entry).
# ---------------------------------------------------------------------------

EXTRACT_DIR="$WORK_DIR/prebuilt-extract"
rm -rf "$EXTRACT_DIR"
mkdir -p "$EXTRACT_DIR"

# 1 when in-root relative symlinks are allowed (prebuilt-upstream only).
if [ "$LINKAGE" = "prebuilt-upstream" ]; then
  ALLOW_SYMLINKS=1
else
  ALLOW_SYMLINKS=0
fi

case "$ARCHIVE_FORMAT" in
  tar.zst)
    command -v zstd >/dev/null 2>&1 || die "zstd not found in PATH (needed for tar.zst)"
    zstd -d -q -f "$ASSET" -o "$WORK_DIR/prebuilt-asset.tar" ||
      die "zstd decompression failed"
    python3 - "$WORK_DIR/prebuilt-asset.tar" "$EXTRACT_DIR" tar "$ALLOW_SYMLINKS" <<'PY'
import posixpath
import sys
import tarfile

asset, dest, fmt, allow_symlinks = sys.argv[1:5]
allow_symlinks = allow_symlinks == "1"

with tarfile.open(asset, "r:") as tf:
    for member in tf.getmembers():
        name = member.name
        if not name or name.startswith("/") or "\\" in name:
            sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (absolute/backslash path): {name!r}")
        parts = name.split("/")
        if any(part in ("", "..") for part in parts):
            sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (traversal/empty component): {name!r}")
        if member.issym():
            if not allow_symlinks:
                sys.exit(f"prebuilt driver: ERROR: unexpected symlink archive entry rejected: {name!r}")
            target = member.linkname
            if not target:
                sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (symlink with empty link target): {name!r}")
            if "\x00" in target or "\\" in target:
                sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (symlink link target with NUL/backslash): {name!r}")
            if target.startswith("/"):
                sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (symlink with absolute link target {target!r}): {name!r}")
            # Lexical resolution exactly like extract.go writeSymlink:
            # Clean(join(dirname(link), target)) must be a strict, in-root
            # path (never the extraction root itself, never an escape).
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), target))
            if resolved in (".", "..") or resolved.startswith("../") or resolved.startswith("/"):
                sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (symlink target {target!r} escapes the extraction root): {name!r}")
        elif member.islnk():
            sys.exit(f"prebuilt driver: ERROR: unexpected hardlink archive entry rejected: {name!r}")
        elif not (member.isreg() or member.isdir()):
            sys.exit(f"prebuilt driver: ERROR: unexpected device/fifo/socket archive entry rejected: {name!r}")
    tf.extractall(dest, filter="data")
PY
    ;;
  tar)
    # Uncompressed tar: the asset IS the tar stream (no decompression
    # step); the security checks below are identical to the tar.zst case
    # (and to internal/engines/installer/extract.go).
    python3 - "$ASSET" "$EXTRACT_DIR" tar "$ALLOW_SYMLINKS" <<'PY'
import posixpath
import sys
import tarfile

asset, dest, fmt, allow_symlinks = sys.argv[1:5]
allow_symlinks = allow_symlinks == "1"

with tarfile.open(asset, "r:") as tf:
    for member in tf.getmembers():
        name = member.name
        if not name or name.startswith("/") or "\\" in name:
            sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (absolute/backslash path): {name!r}")
        parts = name.split("/")
        if any(part in ("", "..") for part in parts):
            sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (traversal/empty component): {name!r}")
        if member.issym():
            if not allow_symlinks:
                sys.exit(f"prebuilt driver: ERROR: unexpected symlink archive entry rejected: {name!r}")
            target = member.linkname
            if not target:
                sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (symlink with empty link target): {name!r}")
            if "\x00" in target or "\\" in target:
                sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (symlink link target with NUL/backslash): {name!r}")
            if target.startswith("/"):
                sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (symlink with absolute link target {target!r}): {name!r}")
            # Lexical resolution exactly like extract.go writeSymlink:
            # Clean(join(dirname(link), target)) must be a strict, in-root
            # path (never the extraction root itself, never an escape).
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), target))
            if resolved in (".", "..") or resolved.startswith("../") or resolved.startswith("/"):
                sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (symlink target {target!r} escapes the extraction root): {name!r}")
        elif member.islnk():
            sys.exit(f"prebuilt driver: ERROR: unexpected hardlink archive entry rejected: {name!r}")
        elif not (member.isreg() or member.isdir()):
            sys.exit(f"prebuilt driver: ERROR: unexpected device/fifo/socket archive entry rejected: {name!r}")
    tf.extractall(dest, filter="data")
PY
    ;;
  tar.gz | tar.xz)
    python3 - "$ASSET" "$EXTRACT_DIR" "$ARCHIVE_FORMAT" "$ALLOW_SYMLINKS" <<'PY'
import posixpath
import sys
import tarfile

asset, dest, fmt, allow_symlinks = sys.argv[1:5]
allow_symlinks = allow_symlinks == "1"
mode = {"tar.gz": "r:gz", "tar.xz": "r:xz"}[fmt]

with tarfile.open(asset, mode) as tf:
    for member in tf.getmembers():
        name = member.name
        if not name or name.startswith("/") or "\\" in name:
            sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (absolute/backslash path): {name!r}")
        parts = name.split("/")
        if any(part in ("", "..") for part in parts):
            sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (traversal/empty component): {name!r}")
        if member.issym():
            if not allow_symlinks:
                sys.exit(f"prebuilt driver: ERROR: unexpected symlink archive entry rejected: {name!r}")
            target = member.linkname
            if not target:
                sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (symlink with empty link target): {name!r}")
            if "\x00" in target or "\\" in target:
                sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (symlink link target with NUL/backslash): {name!r}")
            if target.startswith("/"):
                sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (symlink with absolute link target {target!r}): {name!r}")
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), target))
            if resolved in (".", "..") or resolved.startswith("../") or resolved.startswith("/"):
                sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (symlink target {target!r} escapes the extraction root): {name!r}")
        elif member.islnk():
            sys.exit(f"prebuilt driver: ERROR: unexpected hardlink archive entry rejected: {name!r}")
        elif not (member.isreg() or member.isdir()):
            sys.exit(f"prebuilt driver: ERROR: unexpected device/fifo/socket archive entry rejected: {name!r}")
    tf.extractall(dest, filter="data")
PY
    ;;
  zip)
    python3 - "$ASSET" "$EXTRACT_DIR" "$ALLOW_SYMLINKS" <<'PY'
import os
import sys
import zipfile

asset, dest, allow_links = sys.argv[1:4]
with zipfile.ZipFile(asset) as zf:
    files = []
    links = {}
    seen = set()
    for info in zf.infolist():
        name = info.filename.removesuffix("/")
        if (not name or "\\" in name or name.startswith("/") or name in seen
                or any(part in ("", ".", "..") for part in name.split("/"))):
            sys.exit(f"prebuilt driver: ERROR: unsafe zip entry: {info.filename!r}")
        seen.add(name)
        mode_bits = (info.external_attr >> 16) & 0o170000
        if mode_bits in (0, 0o100000, 0o040000):
            files.append(info)
        elif mode_bits == 0o120000 and allow_links == "1" and info.file_size <= 4096:
            target = zf.read(info).decode("utf-8")
            if not target or target in (".", "..") or any(c in target for c in "/\\\x00"):
                sys.exit(f"prebuilt driver: ERROR: unsafe zip symlink: {name!r}")
            links[name] = target
        else:
            sys.exit(f"prebuilt driver: ERROR: unexpected zip entry type rejected: {name!r}")
    # No archive write can follow a link. Only create sibling links after
    # all files are in place. Reject cycles, directory aliases and dangling links.
    zf.extractall(dest, files)
    for name, target in links.items():
        path = os.path.join(dest, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        os.symlink(target, path)
    for name in links:
        if not os.path.isfile(os.path.join(dest, name)):
            sys.exit(f"prebuilt driver: ERROR: unresolved zip symlink: {name!r}")
PY
    ;;
  raw)
    # A raw asset is the executable itself; there is no archive and no way
    # to carry license texts inside it.
    for license_rel in "${LICENSE_FILES[@]}"; do
      [ -n "$license_rel" ] || continue
      die "archive_format 'raw' cannot provide license file '$license_rel' (a raw asset carries no other files); use an archive format"
    done
    cp "$ASSET" "$WORK_DIR/raw-executable"
    ;;
  *)
    die "unsupported archive_format '$ARCHIVE_FORMAT'"
    ;;
esac

# ---------------------------------------------------------------------------
# Locate the executable, verify its digest, stage it + licenses
# ---------------------------------------------------------------------------

if [ "$ARCHIVE_FORMAT" = "raw" ]; then
  [ "$EXECUTABLE_PATH" = "$PACKAGE_EXECUTABLE" ] ||
    die "with archive_format 'raw', prebuilt.executable_path must equal package.executable ('$EXECUTABLE_PATH' vs '$PACKAGE_EXECUTABLE')"
  EXE_SRC="$WORK_DIR/raw-executable"
else
  EXE_SRC="$EXTRACT_DIR/$EXECUTABLE_PATH"
fi
[ -f "$EXE_SRC" ] ||
  die "prebuilt.executable_path '$EXECUTABLE_PATH' not found in the upstream asset"

exe_sha=$(sha256sum "$EXE_SRC" | cut -d ' ' -f 1)
if [ -n "$PINNED_EXE_SHA" ] && [ "$exe_sha" != "$PINNED_EXE_SHA" ]; then
  die "prebuilt executable sha256 mismatch: recipe pins $PINNED_EXE_SHA, asset contains $exe_sha"
fi

# ---------------------------------------------------------------------------
# Stage the executable (+ the ENTIRE package tree for prebuilt-upstream)
# and the license texts
# ---------------------------------------------------------------------------

STAGED_EXE_REL=""
if [ "$LINKAGE" = "prebuilt-upstream" ] && [ "$ARCHIVE_FORMAT" != "raw" ]; then
  # Owner-approved Option 1 amendment (ARCHITECTURE.md §5/§6): official
  # upstream release bundles carry shared objects alongside or in sibling
  # directories of the executable ($ORIGIN-relative loading, including
  # bin/<exe> + sibling lib/*.so with RUNPATH $ORIGIN/../lib per the
  # 2026-12-22 containment amendment). The staged root therefore receives
  # the WHOLE package tree, so the caller's
  #   verify-elf --class prebuilt-upstream ... --package-root <staged-root>
  # gate can resolve and validate every local .so (including in-root
  # relative symlink chains).
  #
  # Package root inside the extraction tree: the single top-level wrapper
  # directory (llama-b13465/) when the archive has exactly one, else the
  # extraction dir itself (mistral.rs ships ./mistralrs + ./lib/ at the
  # top level; seppia ships bin/seppia + lib/*.so at the top level). The
  # wrapper is flattened into the staged root.
  mapfile -d '' TOP_ENTRIES < <(find "$EXTRACT_DIR" -mindepth 1 -maxdepth 1 -print0)
  if [ "${#TOP_ENTRIES[@]}" -eq 1 ] && [ -d "${TOP_ENTRIES[0]}" ] && [ ! -L "${TOP_ENTRIES[0]}" ]; then
    PKG_ROOT="${TOP_ENTRIES[0]}"
  else
    PKG_ROOT="$EXTRACT_DIR"
  fi
  exe_in_pkg="${EXE_SRC#"$PKG_ROOT"/}"
  STAGED_ROOT=$(dirname -- "$OUT_FILE")
  mkdir -p "$STAGED_ROOT"
  # cp -a preserves symlinks (never follows them), modes and timestamps.
  cp -a "$PKG_ROOT/." "$STAGED_ROOT/"
  staged_exe="$STAGED_ROOT/$exe_in_pkg"
  [ -e "$staged_exe" ] ||
    die "prebuilt-upstream: staged executable '$staged_exe' missing after tree copy"
  if [ "$(dirname -- "$exe_in_pkg")" = "." ]; then
    # Top-level executable: keep --out parity when the recipe basename differs.
    if [ "$staged_exe" != "$OUT_FILE" ]; then
      cp -a "$staged_exe" "$OUT_FILE"
    fi
    chmod 0755 "$OUT_FILE"
  else
    # Subdirectory layout (e.g. bin/seppia + sibling lib/*.so): preserve
    # the executable in place so $ORIGIN/../lib resolves inside
    # --package-root "$STAGED_ROOT", and tell build-engine.sh its
    # package-root-relative path via meta-fragment.json.
    chmod 0755 "$staged_exe"
    STAGED_EXE_REL="$exe_in_pkg"
  fi
else
  mkdir -p "$(dirname -- "$OUT_FILE")"
  cp "$EXE_SRC" "$OUT_FILE"
  chmod 0755 "$OUT_FILE"
fi

mkdir -p "$LICENSES_DIR"
if [ "$ARCHIVE_FORMAT" != "raw" ]; then
  for license_rel in "${LICENSE_FILES[@]}"; do
    [ -n "$license_rel" ] || continue
    license_src="$EXTRACT_DIR/$license_rel"
    [ -f "$license_src" ] ||
      die "license file '$license_rel' not found in the prebuilt archive"
    cp "$license_src" "$LICENSES_DIR/$(basename -- "$license_rel")"
  done
fi

# ---------------------------------------------------------------------------
# Provenance fragment for meta.json (frozen recipe-schema.md §10)
# ---------------------------------------------------------------------------

# Exact byte size of the acquired upstream asset (downloaded or --asset).
# Recorded as prebuilt.asset_size so 0H packaging can report the exact
# artifact 'size' without a fallback (0H handoff / 0H-cleanup 2026-12).
ASSET_SIZE=$(stat -c %s "$ASSET")

python3 - "$META_OUT" "$RECIPE_JSON" "$exe_sha" "$SOURCE_KIND" "$ASSET_SIZE" "$STAGED_EXE_REL" <<'PY'
import json
import sys

out_path, recipe_path, exe_sha, source_kind, asset_size, staged_exe_rel = sys.argv[1:7]
with open(recipe_path, encoding="utf-8") as fh:
    recipe = json.load(fh)
prebuilt = recipe["prebuilt"]
fragment_prebuilt = {
    "urls": prebuilt["urls"],
    "sha256": prebuilt["sha256"],
    "archive_format": prebuilt["archive_format"],
    "executable_path": prebuilt["executable_path"],
    "executable_sha256": exe_sha,
    "asset_size": int(asset_size),
    "source": source_kind,
}
# Owner-approved Option 1 amendment: a prebuilt-upstream recipe may record
# the license as an SPDX expression / https:// URL instead of shipping
# in-archive license texts; the record travels in meta.json. Companion
# pins (split upstream runtime archives, installed beside the executable)
# are recorded verbatim for downstream packaging provenance.
upstream_license = recipe.get("package", {}).get("upstream_license")
if upstream_license:
    fragment_prebuilt["upstream_license"] = upstream_license
companions = prebuilt.get("companions")
if companions:
    fragment_prebuilt["companions"] = companions
fragment = {"prebuilt": fragment_prebuilt}
if staged_exe_rel:
    fragment["staged_executable"] = staged_exe_rel
with open(out_path, "w", encoding="utf-8") as fh:
    fh.write(json.dumps(fragment, indent=2, sort_keys=True) + "\n")
PY

echo "prebuilt driver: staged executable ($exe_sha) and licenses" >&2
