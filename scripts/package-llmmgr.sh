#!/usr/bin/env bash
# package-llmmgr.sh — deterministic static release packager for llmmgr.
#
# Builds the fully-static CGO_ENABLED=0 linux/amd64 llmmgr binary, verifies
# its ELF linkage with the 0G verifier (verify-elf --class fully-static),
# self-checks `--version`, and emits the deterministic release assets:
#
#   llmmgr-<version>-linux-x86_64.tar.gz    (llmmgr, README.md, LICENSE)
#   llmmgr-<version>-linux-x86_64.tar.zst   (llmmgr, README.md, LICENSE)
#   llmmgr-<version>-linux-x86_64           (raw static executable)
#   SHA256SUMS.txt                          (verifiable with sha256sum -c)
#
# Determinism: -trimpath builds, fixed tar metadata (--sort=name --owner=0
# --group=0 --numeric-owner --mtime=@SOURCE_DATE_EPOCH), gzip -n, and
# SOURCE_DATE_EPOCH defaults to the HEAD commit timestamp. The archives
# contain zero symlinks. Run inside `nix develop` (needs go, git, zstd,
# gzip, tar, sha256sum and the repo's verify-elf tooling).
#
# Usage:
#   scripts/package-llmmgr.sh --version <v0.1> [--out-dir dist/release]
#                             [--commit <sha>] [--date <RFC3339>]

set -euo pipefail

usage() {
	cat <<'EOF'
Usage: package-llmmgr.sh --version <version> [options]

Build the deterministic static llmmgr release assets.

Options:
  --version <v>      Release version (e.g. v0.1); a leading "v" is
                     stripped for the main.version ldflag and asset names
                     keep the full string.
  --out-dir <dir>    Output directory (default: dist/release).
  --commit <sha>     Commit recorded in main.commit (default:
                     git rev-parse --short HEAD).
  --date <RFC3339>   Build date recorded in main.date, UTC
                     YYYY-MM-DDTHH:MM:SSZ (default: HEAD commit time).
  -h, --help         Print this help.
EOF
}

die() {
	echo "package-llmmgr: $*" >&2
	exit 1
}

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VERSION=""
OUT_DIR="dist/release"
COMMIT=""
DATE=""

while [ $# -gt 0 ]; do
	case "$1" in
	--version)
		[ $# -ge 2 ] || die "--version requires a value"
		VERSION="$2"
		shift 2
		;;
	--out-dir)
		[ $# -ge 2 ] || die "--out-dir requires a value"
		OUT_DIR="$2"
		shift 2
		;;
	--commit)
		[ $# -ge 2 ] || die "--commit requires a value"
		COMMIT="$2"
		shift 2
		;;
	--date)
		[ $# -ge 2 ] || die "--date requires a value"
		DATE="$2"
		shift 2
		;;
	-h | --help)
		usage
		exit 0
		;;
	*)
		die "unknown argument: $1 (see --help)"
		;;
	esac
done

[ -n "$VERSION" ] || die "--version is required (see --help)"

# Strip a leading "v" for the ldflags-injected version string.
VERSION_BARE=${VERSION#v}
[ -n "$VERSION_BARE" ] || die "--version must not be empty after stripping the v prefix"

# Default commit: short SHA of HEAD.
if [ -z "$COMMIT" ]; then
	COMMIT=$(git -C "$REPO_ROOT" rev-parse --short HEAD) ||
		die "could not determine the commit; pass --commit explicitly"
fi

# Default date: HEAD committer time converted to UTC RFC3339; the same
# commit timestamp also becomes SOURCE_DATE_EPOCH for tar determinism.
SOURCE_DATE_EPOCH=$(git -C "$REPO_ROOT" show -s --format=%ct HEAD) ||
	die "could not determine the commit timestamp; pass --date explicitly"
if [ -z "$DATE" ]; then
	DATE=$(date -u -d "@${SOURCE_DATE_EPOCH}" +%Y-%m-%dT%H:%M:%SZ) ||
		die "could not convert the commit timestamp to UTC"
fi
case "$DATE" in
*Z) ;;
*) die "--date must be UTC RFC3339 (YYYY-MM-DDTHH:MM:SSZ), got: $DATE" ;;
esac

export SOURCE_DATE_EPOCH

ASSET_BASE="llmmgr-${VERSION}-linux-x86_64"
STAGING=$(mktemp -d)
# shellcheck disable=SC2064 # expand STAGING now, not at trap time
trap "rm -rf '$STAGING'" EXIT

echo "package-llmmgr: version=${VERSION} commit=${COMMIT} date=${DATE} epoch=${SOURCE_DATE_EPOCH}"

# 1. Deterministic static build (AGENTGUIDE.md §2: CGO_ENABLED=0, -trimpath).
BIN="${STAGING}/llmmgr"
(
	cd "$REPO_ROOT"
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build \
		-trimpath \
		-ldflags "-s -w -X main.version=${VERSION_BARE} -X main.commit=${COMMIT} -X main.date=${DATE}" \
		-o "$BIN" \
		./cmd/llmmgr
) || die "go build failed"

# 2. Linkage gate: fully static (zero DT_NEEDED, no PT_INTERP, no
#    /nix/store references). Fails the whole packaging on any violation.
"${REPO_ROOT}/nix/scripts/verify-elf.sh" --class fully-static --arch x86_64 "$BIN" ||
	die "verify-elf fully-static gate FAILED for ${ASSET_BASE}"

# 3. Self-check: the injected version must appear in `--version` output.
VERSION_OUTPUT=$("$BIN" --version) || die "built binary failed --version"
case "$VERSION_OUTPUT" in
*"$VERSION_BARE"*) ;;
*) die "built binary --version output lacks '${VERSION_BARE}': ${VERSION_OUTPUT}" ;;
esac
echo "package-llmmgr: --version reports: ${VERSION_OUTPUT}"

# 4. Assemble deterministic assets in a clean staging tree (no symlinks).
mkdir -p "$OUT_DIR" "$STAGING/payload"
cp "$BIN" "${STAGING}/payload/llmmgr"
chmod 0755 "${STAGING}/payload/llmmgr"
cp "${REPO_ROOT}/README.md" "${REPO_ROOT}/LICENSE" "${STAGING}/payload/"

TAR_FLAGS=(
	--sort=name
	--owner=0
	--group=0
	--numeric-owner
	"--mtime=@${SOURCE_DATE_EPOCH}"
)

# .tar.gz (gzip -n: no embedded filename/timestamp for reproducibility).
tar -C "${STAGING}/payload" "${TAR_FLAGS[@]}" -cf - llmmgr README.md LICENSE |
	gzip -n -9 >"${OUT_DIR}/${ASSET_BASE}.tar.gz" || die "tar.gz creation failed"

# .tar.zst (fixed level; zstd frames embed no timestamp by default).
tar -C "${STAGING}/payload" "${TAR_FLAGS[@]}" -cf - llmmgr README.md LICENSE |
	zstd -q -o "${OUT_DIR}/${ASSET_BASE}.tar.zst" || die "tar.zst creation failed"

# Raw static executable (portable to any x86_64 Linux distro).
install -m 0755 "$BIN" "${OUT_DIR}/${ASSET_BASE}"

# 5. SHA-256 manifest over exactly the three release files, sorted, so
#    `cd <out-dir> && sha256sum -c SHA256SUMS.txt` verifies everything.
(
	cd "$OUT_DIR"
	sha256sum \
		"${ASSET_BASE}.tar.gz" \
		"${ASSET_BASE}.tar.zst" \
		"${ASSET_BASE}" |
		sort >SHA256SUMS.txt
)

echo "package-llmmgr: wrote release assets to ${OUT_DIR}:"
ls -1 "${OUT_DIR}/${ASSET_BASE}.tar.gz" \
	"${OUT_DIR}/${ASSET_BASE}.tar.zst" \
	"${OUT_DIR}/${ASSET_BASE}" \
	"${OUT_DIR}/SHA256SUMS.txt"