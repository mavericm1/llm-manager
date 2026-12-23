#!/bin/sh
# install.sh — one-line POSIX installer for the llmmgr binary.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/mavericm1/llm-manager/main/scripts/install.sh | sh
#
# Supported platforms (auto-detected from uname):
#   linux-x86_64    Linux x86_64          (uname -s = Linux,  uname -m = x86_64|amd64)
#   linux-arm64     Linux arm64           (uname -s = Linux,  uname -m = aarch64|arm64)
#   darwin-arm64    Apple Silicon macOS   (uname -s = Darwin, uname -m = arm64)
#   Anything else (e.g. Darwin x86_64, Windows) fails cleanly with the
#   supported-platform list.
#
# Environment overrides:
#   LLMMGR_VERSION           release tag to install (default: the latest
#                            tag from the GitHub releases API)
#   LLMMGR_INSTALL_DIR       install directory (default: ${HOME}/.local/bin)
#   LLMMGR_REPO              GitHub "owner/repo" (default: mavericm1/llm-manager)
#   LLMMGR_RELEASE_BASE_URL  base URL for release assets (default: the GitHub
#                            release download URL; override for mirrors or
#                            local loopback testing)
#   LLMMGR_OS                override the detected OS (uname -s): Linux or
#                            Darwin (for cross-OS install testing)
#   LLMMGR_ARCH              override the detected architecture (uname -m):
#                            x86_64|amd64 or aarch64|arm64
#   LLMMGR_SKIP_SELF_TEST    set to any value to skip the post-install
#                            `llmmgr --version` smoke check
#
# The --version smoke check runs unless LLMMGR_SKIP_SELF_TEST is set OR the
# selected target cannot execute on this host (e.g. LLMMGR_OS/LLMMGR_ARCH
# overrides that pick a foreign-platform binary for cross-OS testing).
#
# Security: the archive and SHA256SUMS.txt are downloaded, and the SHA-256
# checksum is verified FAIL-CLOSED before any extraction or install. A
# missing or mismatched checksum aborts with a non-zero exit — unverified
# bytes are never installed.

set -eu

die() {
	echo "install.sh: $*" >&2
	exit 1
}

# 1. Resolve configuration.
LLMMGR_REPO=${LLMMGR_REPO:-mavericm1/llm-manager}
LLMMGR_INSTALL_DIR=${LLMMGR_INSTALL_DIR:-${HOME}/.local/bin}

TMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/llmmgr-install.XXXXXX")
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

fetch() {
	# fetch <url> <destination> — curl with a wget fallback. Enforce HTTPS
	# and TLS >= 1.2 unless an explicit local override base URL was supplied.
	if command -v curl >/dev/null 2>&1; then
		if [ -n "${LLMMGR_RELEASE_BASE_URL:-}" ]; then
			curl -fsSL -o "$2" "$1"
		else
			curl --proto '=https' --tlsv1.2 -fsSL -o "$2" "$1"
		fi
	elif command -v wget >/dev/null 2>&1; then
		wget -qO "$2" "$1"
	else
		die "neither curl nor wget is available; cannot download"
	fi
}

if [ -z "${LLMMGR_VERSION:-}" ]; then
	echo "install.sh: resolving the latest release of ${LLMMGR_REPO}..."
	LATEST_JSON="${TMP_DIR}/latest.json"
	fetch "https://api.github.com/repos/${LLMMGR_REPO}/releases/latest" "$LATEST_JSON" ||
		die "could not query the GitHub releases API for the latest version"
	if command -v jq >/dev/null 2>&1; then
		LLMMGR_VERSION=$(jq -r '.tag_name // empty' "$LATEST_JSON")
	else
		LLMMGR_VERSION=$(sed -n 's/^[[:space:]]*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$LATEST_JSON" |
			head -n 1)
	fi
	[ -n "$LLMMGR_VERSION" ] || die "could not determine the latest release tag"
fi

# 2. OS/arch detection → release target. LLMMGR_OS / LLMMGR_ARCH override
#    the detection (cross-OS install testing); unsupported combinations
#    fail cleanly with the supported-platform list.
OS_NAME=${LLMMGR_OS:-$(uname -s)}
ARCH_NAME=${LLMMGR_ARCH:-$(uname -m)}

case "$OS_NAME" in
Linux | linux)
	OS_FAMILY=linux
	;;
Darwin | darwin)
	OS_FAMILY=darwin
	;;
*)
	die "unsupported OS: ${OS_NAME} (supported: Linux x86_64/arm64, Apple Silicon macOS arm64)"
	;;
esac

case "$ARCH_NAME" in
x86_64 | amd64)
	ARCH_FAMILY=x86_64
	;;
aarch64 | arm64)
	ARCH_FAMILY=arm64
	;;
*)
	die "unsupported architecture: ${ARCH_NAME} (supported: x86_64/amd64, aarch64/arm64)"
	;;
esac

case "${OS_FAMILY}:${ARCH_FAMILY}" in
linux:x86_64)
	TARGET=linux-x86_64
	;;
linux:arm64)
	TARGET=linux-arm64
	;;
darwin:arm64)
	TARGET=darwin-arm64
	;;
*)
	die "unsupported platform: ${OS_NAME}/${ARCH_NAME} (supported release targets: linux-x86_64, linux-arm64, darwin-arm64)"
	;;
esac

ASSET_BASE="llmmgr-${LLMMGR_VERSION}-${TARGET}"
TARBALL="${ASSET_BASE}.tar.gz"

if [ -n "${LLMMGR_RELEASE_BASE_URL:-}" ]; then
	BASE_URL=${LLMMGR_RELEASE_BASE_URL%/}
else
	BASE_URL="https://github.com/${LLMMGR_REPO}/releases/download/${LLMMGR_VERSION}"
fi

# 3. Download into the temp dir created above (cleaned up on exit).

echo "install.sh: detected ${OS_NAME}/${ARCH_NAME} → target ${TARGET}"
echo "install.sh: downloading ${TARBALL} from ${BASE_URL}..."
fetch "${BASE_URL}/${TARBALL}" "${TMP_DIR}/${TARBALL}" ||
	die "download of ${TARBALL} failed"
fetch "${BASE_URL}/SHA256SUMS.txt" "${TMP_DIR}/SHA256SUMS.txt" ||
	die "download of SHA256SUMS.txt failed"

# 4. FAIL-CLOSED SHA-256 verification BEFORE any extraction.
if command -v sha256sum >/dev/null 2>&1; then
	SHA256_CMD=sha256sum
elif command -v shasum >/dev/null 2>&1; then
	SHA256_CMD="shasum -a 256"
else
	die "neither sha256sum nor shasum is available; refusing to install unverified bytes"
fi

EXPECTED=$(awk -v f="$TARBALL" '$2 == f || $2 == "*" f { print $1 }' \
	"${TMP_DIR}/SHA256SUMS.txt" | head -n 1)
[ -n "$EXPECTED" ] ||
	die "no SHA-256 entry for ${TARBALL} in SHA256SUMS.txt; refusing to install"

# shellcheck disable=SC2086 # SHA256_CMD is intentionally two words
$SHA256_CMD "${TMP_DIR}/${TARBALL}" >"${TMP_DIR}/actual.sha256" ||
	die "SHA-256 computation failed"
ACTUAL=$(cut -d ' ' -f 1 "${TMP_DIR}/actual.sha256")
if [ "$ACTUAL" != "$EXPECTED" ]; then
	die "SHA-256 MISMATCH for ${TARBALL}: expected ${EXPECTED}, got ${ACTUAL}; refusing to install"
fi
echo "install.sh: SHA-256 verified (${ACTUAL})"

# 5. Extract and install atomically.
tar -xzf "${TMP_DIR}/${TARBALL}" -C "$TMP_DIR" llmmgr ||
	die "extraction failed (corrupt archive?)"
[ -f "${TMP_DIR}/llmmgr" ] || die "archive does not contain llmmgr"

mkdir -p "$LLMMGR_INSTALL_DIR"
TMP_BIN="${LLMMGR_INSTALL_DIR}/.llmmgr.install.$$"
cp "${TMP_DIR}/llmmgr" "$TMP_BIN"
chmod 0755 "$TMP_BIN"
mv "$TMP_BIN" "${LLMMGR_INSTALL_DIR}/llmmgr"

# 6. Smoke-check the installed binary — unless LLMMGR_SKIP_SELF_TEST is set
#    or the selected target cannot execute on this host (cross-OS installs
#    via LLMMGR_OS/LLMMGR_ARCH overrides install foreign-platform binaries).
HOST_OS=$(uname -s)
HOST_ARCH=$(uname -m)
run_self_test=1
if [ -n "${LLMMGR_SKIP_SELF_TEST:-}" ]; then
	run_self_test=0
else
	case "${TARGET}:${HOST_OS}:${HOST_ARCH}" in
	linux-x86_64:Linux:x86_64 | linux-arm64:Linux:aarch64 | linux-arm64:Linux:arm64 | darwin-arm64:Darwin:arm64) ;;
	*) run_self_test=0 ;;
	esac
fi

if [ "$run_self_test" -eq 1 ]; then
	"${LLMMGR_INSTALL_DIR}/llmmgr" --version ||
		die "installed binary failed --version"
else
	echo "install.sh: skipping --version smoke check (target ${TARGET} cannot execute on ${HOST_OS}/${HOST_ARCH}, or LLMMGR_SKIP_SELF_TEST is set)"
fi
echo "install.sh: installed llmmgr ${LLMMGR_VERSION} (${TARGET}) to ${LLMMGR_INSTALL_DIR}/llmmgr"

case ":${PATH}:" in
*":${LLMMGR_INSTALL_DIR}:"*) ;;
*)
	echo ""
	echo "Note: ${LLMMGR_INSTALL_DIR} is not in your PATH yet. Add it with:"
	echo "  export PATH=\"${LLMMGR_INSTALL_DIR}:\$PATH\""
	;;
esac