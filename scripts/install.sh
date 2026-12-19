#!/bin/sh
# install.sh — one-line POSIX installer for the static llmmgr binary.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/mavericm1/llm-manager/main/scripts/install.sh | sh
#
# Environment overrides:
#   LLMMGR_VERSION           release tag to install (default: the latest
#                            tag from the GitHub releases API)
#   LLMMGR_INSTALL_DIR       install directory (default: ${HOME}/.local/bin)
#   LLMMGR_REPO              GitHub "owner/repo" (default: mavericm1/llm-manager)
#   LLMMGR_RELEASE_BASE_URL  base URL for release assets (default: the GitHub
#                            release download URL; override for mirrors or
#                            local loopback testing)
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

fetch() {
	# fetch <url> <destination> — curl with a wget fallback.
	if command -v curl >/dev/null 2>&1; then
		curl -fsSL -o "$2" "$1"
	elif command -v wget >/dev/null 2>&1; then
		wget -qO "$2" "$1"
	else
		die "neither curl nor wget is available; cannot download"
	fi
}

if [ -z "${LLMMGR_VERSION:-}" ]; then
	echo "install.sh: resolving the latest release of ${LLMMGR_REPO}..."
	LATEST_JSON=$(mktemp)
	fetch "https://api.github.com/repos/${LLMMGR_REPO}/releases/latest" "$LATEST_JSON" ||
		die "could not query the GitHub releases API for the latest version"
	LLMMGR_VERSION=$(sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$LATEST_JSON" |
		head -n 1)
	rm -f "$LATEST_JSON"
	[ -n "$LLMMGR_VERSION" ] || die "could not determine the latest release tag"
fi

case "$(uname -s)" in
Linux) ;;
*) die "unsupported OS: $(uname -s) (only Linux is supported)" ;;
esac
case "$(uname -m)" in
x86_64 | amd64) ;;
*) die "unsupported architecture: $(uname -m) (only x86_64 is supported)" ;;
esac

ASSET_BASE="llmmgr-${LLMMGR_VERSION}-linux-x86_64"
TARBALL="${ASSET_BASE}.tar.gz"

if [ -n "${LLMMGR_RELEASE_BASE_URL:-}" ]; then
	BASE_URL=${LLMMGR_RELEASE_BASE_URL%/}
else
	BASE_URL="https://github.com/${LLMMGR_REPO}/releases/download/${LLMMGR_VERSION}"
fi

# 2. Download into a temp dir that is always cleaned up.
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

echo "install.sh: downloading ${TARBALL} from ${BASE_URL}..."
fetch "${BASE_URL}/${TARBALL}" "${TMP_DIR}/${TARBALL}" ||
	die "download of ${TARBALL} failed"
fetch "${BASE_URL}/SHA256SUMS.txt" "${TMP_DIR}/SHA256SUMS.txt" ||
	die "download of SHA256SUMS.txt failed"

# 3. FAIL-CLOSED SHA-256 verification BEFORE any extraction.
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

cd "$TMP_DIR"
# shellcheck disable=SC2086 # SHA256_CMD is intentionally two words
$SHA256_CMD "${TMP_DIR}/${TARBALL}" >"${TMP_DIR}/actual.sha256" ||
	die "SHA-256 computation failed"
ACTUAL=$(cut -d ' ' -f 1 "${TMP_DIR}/actual.sha256")
if [ "$ACTUAL" != "$EXPECTED" ]; then
	die "SHA-256 MISMATCH for ${TARBALL}: expected ${EXPECTED}, got ${ACTUAL}; refusing to install"
fi
echo "install.sh: SHA-256 verified (${ACTUAL})"

# 4. Extract and install atomically.
tar -xzf "${TMP_DIR}/${TARBALL}" -C "$TMP_DIR" llmmgr ||
	die "extraction failed (corrupt archive?)"
[ -f "${TMP_DIR}/llmmgr" ] || die "archive does not contain llmmgr"

mkdir -p "$LLMMGR_INSTALL_DIR"
TMP_BIN="${LLMMGR_INSTALL_DIR}/.llmmgr.install.$$"
cp "${TMP_DIR}/llmmgr" "$TMP_BIN"
chmod 0755 "$TMP_BIN"
mv "$TMP_BIN" "${LLMMGR_INSTALL_DIR}/llmmgr"

# 5. Smoke-check the installed binary.
"${LLMMGR_INSTALL_DIR}/llmmgr" --version ||
	die "installed binary failed --version"
echo "install.sh: installed llmmgr ${LLMMGR_VERSION} to ${LLMMGR_INSTALL_DIR}/llmmgr"

case ":${PATH}:" in
*":${LLMMGR_INSTALL_DIR}:"*) ;;
*)
	echo ""
	echo "Note: ${LLMMGR_INSTALL_DIR} is not in your PATH yet. Add it with:"
	echo "  export PATH=\"${LLMMGR_INSTALL_DIR}:\$PATH\""
	;;
esac