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
# Extraction is strict: absolute paths, '..' traversal, symlinks/hardlinks
# and device/fifo/socket entries are rejected BEFORE anything is written.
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

mapfile -d '' URLS < <(jq -j '.prebuilt.urls[] + "\u0000"' "$RECIPE_JSON")
mapfile -d '' LICENSE_FILES < <(jq -j '.package.license_files[] + "\u0000"' "$RECIPE_JSON")

[ -n "$ARCHIVE_SHA" ] && [ "$ARCHIVE_SHA" != "null" ] || die "recipe has no prebuilt.sha256"
[ -n "$ARCHIVE_FORMAT" ] || die "recipe has no prebuilt.archive_format"
[ -n "$EXECUTABLE_PATH" ] || die "recipe has no prebuilt.executable_path"
[ "${#URLS[@]}" -gt 0 ] || die "recipe prebuilt.urls is empty"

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
# Safe extraction (strict: no absolute paths, no '..', no links, no
# device/fifo/socket entries — rejected BEFORE anything is written)
# ---------------------------------------------------------------------------

EXTRACT_DIR="$WORK_DIR/prebuilt-extract"
rm -rf "$EXTRACT_DIR"
mkdir -p "$EXTRACT_DIR"

case "$ARCHIVE_FORMAT" in
  tar.zst)
    command -v zstd >/dev/null 2>&1 || die "zstd not found in PATH (needed for tar.zst)"
    zstd -d -q -f "$ASSET" -o "$WORK_DIR/prebuilt-asset.tar" ||
      die "zstd decompression failed"
    python3 - "$WORK_DIR/prebuilt-asset.tar" "$EXTRACT_DIR" tar <<'PY'
import sys
import tarfile

asset, dest = sys.argv[1:3]
with tarfile.open(asset, "r:") as tf:
    for member in tf.getmembers():
        name = member.name
        if not name or name.startswith("/") or "\\" in name:
            sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (absolute/backslash path): {name!r}")
        parts = name.split("/")
        if any(part in ("", "..") for part in parts):
            sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (traversal/empty component): {name!r}")
        if not (member.isreg() or member.isdir()):
            kind = "symlink" if member.issym() else "hardlink" if member.islnk() else "device/fifo/socket"
            sys.exit(f"prebuilt driver: ERROR: unexpected {kind} archive entry rejected: {name!r}")
    tf.extractall(dest, filter="data")
PY
    ;;
  tar.gz | tar.xz)
    python3 - "$ASSET" "$EXTRACT_DIR" "$ARCHIVE_FORMAT" <<'PY'
import sys
import tarfile

asset, dest, fmt = sys.argv[1:4]
mode = {"tar.gz": "r:gz", "tar.xz": "r:xz"}[fmt]
with tarfile.open(asset, mode) as tf:
    for member in tf.getmembers():
        name = member.name
        if not name or name.startswith("/") or "\\" in name:
            sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (absolute/backslash path): {name!r}")
        parts = name.split("/")
        if any(part in ("", "..") for part in parts):
            sys.exit(f"prebuilt driver: ERROR: unsafe archive entry (traversal/empty component): {name!r}")
        if not (member.isreg() or member.isdir()):
            kind = "symlink" if member.issym() else "hardlink" if member.islnk() else "device/fifo/socket"
            sys.exit(f"prebuilt driver: ERROR: unexpected {kind} archive entry rejected: {name!r}")
    tf.extractall(dest, filter="data")
PY
    ;;
  zip)
    python3 - "$ASSET" "$EXTRACT_DIR" <<'PY'
import sys
import zipfile

asset, dest = sys.argv[1:3]
with zipfile.ZipFile(asset) as zf:
    for info in zf.infolist():
        name = info.filename.replace("\\", "/")
        if not name or name.startswith("/"):
            sys.exit(f"prebuilt driver: ERROR: unsafe zip entry (absolute path): {info.filename!r}")
        parts = name.split("/")
        if any(part in ("", "..") for part in parts):
            sys.exit(f"prebuilt driver: ERROR: unsafe zip entry (traversal/empty component): {info.filename!r}")
        mode_bits = (info.external_attr >> 16) & 0o170000
        if mode_bits in (0, 0o100000, 0o040000):
            continue  # unknown / regular file / directory
        if mode_bits == 0o120000:
            sys.exit(f"prebuilt driver: ERROR: symlink zip entry rejected: {info.filename!r}")
        sys.exit(f"prebuilt driver: ERROR: unexpected zip entry type rejected: {info.filename!r}")
    zf.extractall(dest)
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

mkdir -p "$(dirname -- "$OUT_FILE")"
cp "$EXE_SRC" "$OUT_FILE"
chmod 0755 "$OUT_FILE"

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

python3 - "$META_OUT" "$RECIPE_JSON" "$exe_sha" "$SOURCE_KIND" "$ASSET_SIZE" <<'PY'
import json
import sys

out_path, recipe_path, exe_sha, source_kind, asset_size = sys.argv[1:6]
with open(recipe_path, encoding="utf-8") as fh:
    prebuilt = json.load(fh)["prebuilt"]
fragment = {
    "prebuilt": {
        "urls": prebuilt["urls"],
        "sha256": prebuilt["sha256"],
        "archive_format": prebuilt["archive_format"],
        "executable_path": prebuilt["executable_path"],
        "executable_sha256": exe_sha,
        "asset_size": int(asset_size),
        "source": source_kind,
    }
}
with open(out_path, "w", encoding="utf-8") as fh:
    fh.write(json.dumps(fragment, indent=2, sort_keys=True) + "\n")
PY

echo "prebuilt driver: staged executable ($exe_sha) and licenses" >&2
