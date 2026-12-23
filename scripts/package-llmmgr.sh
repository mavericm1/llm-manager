#!/usr/bin/env bash
# package-llmmgr.sh — deterministic multi-platform static release packager
# for llmmgr.
#
# Builds the fully-static CGO_ENABLED=0 llmmgr binaries for every requested
# target platform, verifies each one, and emits the deterministic release
# assets. Targets:
#
#   linux-x86_64   GOOS=linux  GOARCH=amd64   — verify-elf --class
#                   fully-static --arch x86_64 (zero DT_NEEDED, no PT_INTERP)
#   linux-arm64    GOOS=linux  GOARCH=arm64   — verify-elf --class
#                   fully-static --arch aarch64 (same static gates)
#   darwin-arm64   GOOS=darwin GOARCH=arm64   — Mach-O 64-bit ARM64 magic
#                   header check (first 8 bytes cffaedfe0c000001)
#
# For every built target it emits:
#
#   llmmgr-<version>-<target>.tar.gz    (llmmgr, README.md, LICENSE)
#   llmmgr-<version>-<target>.tar.zst   (llmmgr, README.md, LICENSE)
#   llmmgr-<version>-<target>           (raw executable)
#
# plus ONE combined sorted SHA256SUMS.txt over ALL emitted release files
# (verifiable with `cd <out-dir> && sha256sum -c SHA256SUMS.txt`).
#
# The binary self-check (`--version`) runs whenever the build host matches
# the target platform (e.g. linux-x86_64 on Linux x86_64, darwin-arm64 on
# Apple Silicon macOS); cross-built targets are verified by the linkage /
# magic gates only.
#
# Determinism: -trimpath builds, fixed tar metadata (--sort=name --owner=0
# --group=0 --numeric-owner --mtime=@SOURCE_DATE_EPOCH), gzip -n, and
# SOURCE_DATE_EPOCH defaults to the HEAD commit timestamp. The archives
# contain zero symlinks. Run inside `nix develop` (needs go, git, zstd,
# gzip, tar, sha256sum and the repo's verify-elf tooling).
#
# Usage:
#   scripts/package-llmmgr.sh --version <v0.1> [--target all|linux-x86_64|linux-arm64|darwin-arm64]
#                             [--out-dir dist/release]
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
  --target <t>       Target platform(s) to build (default: all):
                       all           linux-x86_64 + linux-arm64 + darwin-arm64
                       linux-x86_64  fully static ELF (x86_64)
                       linux-arm64   fully static ELF (aarch64)
                       darwin-arm64  Mach-O 64-bit ARM64 executable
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
TARGET="all"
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
	--target)
		[ $# -ge 2 ] || die "--target requires a value"
		TARGET="$2"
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

case "$TARGET" in
all)
	TARGETS=(linux-x86_64 linux-arm64 darwin-arm64)
	;;
linux-x86_64 | linux-arm64 | darwin-arm64)
	TARGETS=("$TARGET")
	;;
*)
	die "invalid --target '$TARGET' (expected all, linux-x86_64, linux-arm64 or darwin-arm64)"
	;;
esac

# Default commit: short SHA of HEAD.
if [ -z "$COMMIT" ]; then
	COMMIT=$(git -C "$REPO_ROOT" rev-parse --short HEAD) ||
		die "could not determine the commit; pass --commit explicitly"
fi

# Default date: HEAD committer time converted to UTC RFC3339; the same
# commit timestamp also becomes SOURCE_DATE_EPOCH for tar determinism.
if [ -n "$DATE" ]; then
	SOURCE_DATE_EPOCH=$(git -C "$REPO_ROOT" show -s --format=%ct HEAD 2>/dev/null || echo 0)
else
	SOURCE_DATE_EPOCH=$(git -C "$REPO_ROOT" show -s --format=%ct HEAD) ||
		die "could not determine the commit timestamp; pass --date explicitly"
	DATE=$(date -u -d "@${SOURCE_DATE_EPOCH}" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null ||
		date -u -r "${SOURCE_DATE_EPOCH}" +%Y-%m-%dT%H:%M:%SZ) ||
		die "could not convert the commit timestamp to UTC"
fi
case "$DATE" in
*Z) ;;
*) die "--date must be UTC RFC3339 (YYYY-MM-DDTHH:MM:SSZ), got: $DATE" ;;
esac

export SOURCE_DATE_EPOCH

HOST_OS=$(uname -s)
HOST_ARCH=$(uname -m)

STAGING=$(mktemp -d)
# shellcheck disable=SC2064 # expand STAGING now, not at trap time
trap "rm -rf '$STAGING'" EXIT

echo "package-llmmgr: version=${VERSION} commit=${COMMIT} date=${DATE} epoch=${SOURCE_DATE_EPOCH}"
echo "package-llmmgr: host=${HOST_OS}/${HOST_ARCH} targets=${TARGETS[*]}"

TAR_FLAGS=(
	--sort=name
	--owner=0
	--group=0
	--numeric-owner
	"--mtime=@${SOURCE_DATE_EPOCH}"
)

# Emitted release file names (relative to OUT_DIR), in build order; the
# combined SHA256SUMS.txt is generated over exactly these at the end.
EMITTED=()

# self_check <binary> — the injected version must appear in `--version`
# output. Only ever invoked for a target matching the build host.
self_check() {
	local bin="$1" version_output
	version_output=$("$bin" --version) || die "built binary failed --version"
	case "$version_output" in
	*"$VERSION_BARE"*) ;;
	*) die "built binary --version output lacks '${VERSION_BARE}': ${version_output}" ;;
	esac
	echo "package-llmmgr: --version reports: ${version_output}"
}

# build_target <target> — build, gate and emit all release assets for one
# target platform.
build_target() {
	local target="$1" goos goarch elf_arch asset_base bin payload magic
	case "$target" in
	linux-x86_64)
		goos=linux
		goarch=amd64
		;;
	linux-arm64)
		goos=linux
		goarch=arm64
		;;
	darwin-arm64)
		goos=darwin
		goarch=arm64
		;;
	esac
	asset_base="llmmgr-${VERSION}-${target}"
	bin="${STAGING}/${target}/llmmgr"
	payload="${STAGING}/${target}/payload"

	# 1. Deterministic static build (AGENTGUIDE.md §2: CGO_ENABLED=0,
	#    -trimpath). Go cross-compiles natively — no emulator involved.
	echo "package-llmmgr: building ${target} (CGO_ENABLED=0 GOOS=${goos} GOARCH=${goarch})"
	mkdir -p "${STAGING}/${target}"
	(
		cd "$REPO_ROOT"
		CGO_ENABLED=0 GOOS="$goos" GOARCH="$goarch" go build \
			-trimpath \
			-ldflags "-s -w -X main.version=${VERSION_BARE} -X main.commit=${COMMIT} -X main.date=${DATE}" \
			-o "$bin" \
			./cmd/llmmgr
	) || die "go build failed for ${target}"

	# 2. Linkage gate + self-check (self-check only when the build host can
	#    actually execute the target binary).
	case "$target" in
	linux-x86_64 | linux-arm64)
		# Fully static (zero DT_NEEDED, no PT_INTERP, no /nix/store refs):
		# fails the whole packaging on any violation.
		elf_arch=x86_64
		if [ "$target" = "linux-arm64" ]; then
			elf_arch=aarch64
		fi
		"${REPO_ROOT}/nix/scripts/verify-elf.sh" --class fully-static --arch "$elf_arch" "$bin" ||
			die "verify-elf fully-static gate FAILED for ${asset_base}"
		if [ "$HOST_OS" = "Linux" ]; then
			case "${target}:${HOST_ARCH}" in
			linux-x86_64:x86_64 | linux-arm64:aarch64 | linux-arm64:arm64)
				self_check "$bin"
				;;
			esac
		fi
		;;
	darwin-arm64)
		# Mach-O 64-bit ARM64 magic header: MH_MAGIC_64 (0xFEEDFACF,
		# little-endian cf fa ed fe) + MH_CPU_TYPE_ARM64 (0x0100000C,
		# little-endian 0c 00 00 01). od/tr are deterministic and portable.
		magic=$(od -An -tx1 -N8 "$bin" | tr -d ' \n')
		if [ "$magic" != "cffaedfe0c000001" ]; then
			die "Mach-O 64-bit ARM64 magic check FAILED for ${asset_base} (first 8 bytes: ${magic}, expected: cffaedfe0c000001)"
		fi
		echo "package-llmmgr: Mach-O 64-bit ARM64 magic verified for ${asset_base}"
		if [ "$HOST_OS" = "Darwin" ] && [ "$HOST_ARCH" = "arm64" ]; then
			self_check "$bin"
		fi
		;;
	esac

	# 3. Assemble deterministic assets in a clean staging tree (no symlinks).
	mkdir -p "$OUT_DIR" "$payload"
	cp "$bin" "${payload}/llmmgr"
	chmod 0755 "${payload}/llmmgr"
	cp "${REPO_ROOT}/README.md" "${REPO_ROOT}/LICENSE" "${payload}/"

	# .tar.gz (gzip -n: no embedded filename/timestamp for reproducibility).
	tar -C "$payload" "${TAR_FLAGS[@]}" -cf - llmmgr README.md LICENSE |
		gzip -n -9 >"${OUT_DIR}/${asset_base}.tar.gz" || die "tar.gz creation failed for ${target}"

	# .tar.zst (fixed level; zstd frames embed no timestamp by default).
	tar -C "$payload" "${TAR_FLAGS[@]}" -cf - llmmgr README.md LICENSE |
		zstd -q -f -o "${OUT_DIR}/${asset_base}.tar.zst" || die "tar.zst creation failed for ${target}"

	# Raw executable (portable to the target platform).
	install -m 0755 "$bin" "${OUT_DIR}/${asset_base}"

	EMITTED+=("${asset_base}.tar.gz" "${asset_base}.tar.zst" "${asset_base}")
	echo "package-llmmgr: wrote ${asset_base}{.tar.gz,.tar.zst,} to ${OUT_DIR}"
}

mkdir -p "$OUT_DIR"
for target in "${TARGETS[@]}"; do
	build_target "$target"
done

# 4. Combined SHA-256 manifest over exactly ALL emitted release files,
#    sorted, so `cd <out-dir> && sha256sum -c SHA256SUMS.txt` verifies
#    everything in one shot.
(
	cd "$OUT_DIR"
	sha256sum "${EMITTED[@]}" | LC_ALL=C sort -k2 >SHA256SUMS.txt
)

echo "package-llmmgr: wrote release assets to ${OUT_DIR}:"
(
	cd "$OUT_DIR"
	ls -1 "${EMITTED[@]}" SHA256SUMS.txt
)