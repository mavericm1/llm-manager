#!/usr/bin/env python3
"""Automated prebuilt recipe updater for llm-manager recipe families.

Updates a ``mode = "prebuilt"`` recipe family (e.g. ``llama.cpp-prebuilt``)
in place to the newest verified upstream release. Normally invoked through
the thin wrapper ``scripts/update-prebuilt-recipe.sh``:

    scripts/update-prebuilt-recipe.sh <family> [--recipes-dir recipes]
        [--tag <tag>] [--dry-run] [--verify-elf] [--out-report <path>]

Pipeline (fail-closed end to end — NOTHING is written unless every gate
passes for every variant of the family):

1. Load the family with ``check_upstream.load_family`` and gate it: this
   tool updates TAG-TRACKED, PURE ``mode = "prebuilt"`` families only.
   Build-only families (e.g. ik_llama.cpp) and mixed families are refused
   with a clear error — ``source.toml`` is shared with the from-source
   variants, so a mixed family must never be bumped here.
2. Resolve the target release: the newest release whose assets cover the
   COMPLETE pinned Linux asset filename template set (``--tag`` pins an
   explicit target), plus the exact 40-char commit SHA for that tag
   (annotated tags peeled cleanly), reusing ``check_upstream`` helpers.
3. For EVERY prebuilt variant, resolve each pinned asset's candidate in
   the target release (main assets AND every companion asset) and its
   SHA-256 digest whenever upstream publishes one (GitHub API ``digest``
   field, ``<asset>.sha256`` sidecar or ``SHA256SUMS.txt`` asset).
4. Download every asset into a temp directory under ``/tmp/opencode``
   (unconditionally removed on exit — zero leftover tarballs), verify the
   exact SHA-256 against the upstream digest when one is known (otherwise
   the computed digest becomes the pin), extract each archive with the
   SAME strict safety rules as ``build/drivers/prebuilt.sh`` (no absolute
   paths, no ``..`` traversal, no hardlinks, no device/fifo/socket
   entries; in-root relative symlinks only for ``prebuilt-upstream``
   trees), verify the new ``executable_path`` exists inside the archive
   and compute the exact ``executable_sha256``.
5. With ``--verify-elf``: extract each variant's companions beside the
   executable (installer ``extractCompanion`` semantics) and run
   ``verify-elf`` with the recipe's own linkage class
   (``--class prebuilt-upstream`` for our families, including
   ``--package-root``) on the extracted package tree. ANY variant failing
   the gate refuses the whole family update.
6. Compute the new ``executable_path`` by substituting the old tag for the
   new one (e.g. ``llama-b13465/llama-server`` → ``llama-b13467/
   llama-server``; also applied to ``license_files`` entries), and
   SURGICALLY rewrite the TOML files line by line — comments, ordering
   and formatting are preserved byte-for-byte outside the updated values.
   ``revision`` resets to ``1`` when ``upstream_version`` changes, or is
   bumped ``+1`` when the same tag moves to a new commit.
7. Validate EVERY updated recipe through the frozen
   ``recipes/schema/v1/validate-recipe.py`` on a candidate copy of the
   family BEFORE any write, then write all files atomically (sibling
   temp file → ``fsync`` → ``os.replace`` → directory ``fsync``) —
   all-or-nothing per family.

``--dry-run`` runs the ENTIRE pipeline (downloads, verification,
candidate validation) but writes nothing: it prints the unified diff of
every planned file change instead.

Secret hygiene matches ``check_upstream``: ``GITHUB_TOKEN`` (optional) is
sent ONLY to api.github.com / github.com API requests, never to asset
download redirect targets, and never logged — every error message is
redacted before it reaches stdout/stderr.

Python 3 stdlib only (``tomllib``, ``urllib.request``, ``tarfile``,
``zipfile``, ``hashlib``, ``difflib`` — zero external pip dependencies).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import posixpath
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

# check_upstream.py lives next to this file; make it importable both when
# this module is run as a script and when it is imported by the test suite.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import check_upstream as cu  # noqa: E402  (path set up above)

REPO_ROOT = Path(__file__).resolve().parents[2]
VALIDATOR = REPO_ROOT / "recipes" / "schema" / "v1" / "validate-recipe.py"

# All temporary archive downloads live under a private temp base (honoring
# RUNNER_TEMP / TMPDIR) and are removed unconditionally in a finally/cleanup
# path: ZERO temp tarballs may remain after a run.
TMP_BASE = Path(os.environ.get("RUNNER_TEMP") or os.environ.get("TMPDIR") or "/tmp/opencode")

DOWNLOAD_TIMEOUT_SECONDS = 300
CHUNK_SIZE = 1024 * 1024


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class UpdateError(Exception):
    """Raised for any recoverable updater failure (fail-closed: no writes)."""


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", text)


def _load_toml(path: Path) -> dict:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except OSError as exc:
        raise UpdateError(f"cannot read {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise UpdateError(f"TOML parse error in {path}: {exc}") from exc


def _ensure_tmp_base() -> Path:
    try:
        TMP_BASE.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise UpdateError(f"cannot create temp base directory {TMP_BASE}: {exc}") from exc
    return TMP_BASE


# --------------------------------------------------------------------------
# Asset download transport (stdlib urllib, streaming, NO auth)
# --------------------------------------------------------------------------


class DownloadTransport:
    """Live HTTPS asset transport.

    Streams the asset to the destination path and returns the byte count.
    The ``GITHUB_TOKEN`` is NEVER attached here: asset downloads follow
    public CDN redirects and the token must never reach a redirect target
    (same hygiene rule as ``check_upstream.HttpTransport.get_text``).
    """

    def __init__(self, timeout: int = DOWNLOAD_TIMEOUT_SECONDS):
        self.timeout = timeout

    def download(self, url: str, dest: Path) -> int:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": cu.USER_AGENT, "Accept": "application/octet-stream"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                with dest.open("wb") as handle:
                    while True:
                        chunk = response.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        handle.write(chunk)
        except urllib.error.HTTPError as exc:
            raise UpdateError(f"HTTP {exc.code} downloading {url}") from exc
        except urllib.error.URLError as exc:
            raise UpdateError(f"network error downloading {url}: {exc.reason}") from exc
        return dest.stat().st_size


# --------------------------------------------------------------------------
# Family loading + gating
# --------------------------------------------------------------------------


def _find_family_dir(recipes_dir: Path, family_name: str) -> Path:
    if not recipes_dir.is_dir():
        raise UpdateError(f"recipes directory not found: {recipes_dir}")
    for entry in sorted(recipes_dir.iterdir()):
        if entry.is_dir() and entry.name == family_name and (entry / "source.toml").is_file():
            return entry
    raise UpdateError(f"unknown recipe family '{family_name}' under {recipes_dir}")


def _gate_family(family: dict) -> None:
    """Refuse anything this tool must not touch (fail-closed, clear errors)."""
    modes = {variant["mode"] for variant in family["variants"]}
    if "build" in modes:
        build_variants = sorted(
            variant["name"] for variant in family["variants"] if variant["mode"] == "build"
        )
        raise UpdateError(
            f"family '{family['dir']}' contains build-mode variant(s) "
            f"({', '.join(build_variants)}): update-prebuilt-recipe updates "
            'mode = "prebuilt" families only — source.toml is shared with the '
            "from-source variants, so a build-only or mixed family must not "
            "be bumped by this tool"
        )
    if not modes:
        raise UpdateError(f"family '{family['dir']}' has no variant recipes")
    if family["tracking"] != "tag":
        raise UpdateError(
            f"family '{family['dir']}' tracks branch '{family['branch']}' "
            f"(upstream_version '{family['upstream_version']}'): "
            "update-prebuilt-recipe only updates tag-tracked release families"
        )


# --------------------------------------------------------------------------
# Release resolution
# --------------------------------------------------------------------------


def _asset_names(release: dict) -> set[str]:
    assets = release.get("assets")
    if not isinstance(assets, list):
        raise UpdateError(f"release '{release.get('tag_name')}' has no asset list")
    return {
        asset["name"]
        for asset in assets
        if isinstance(asset, dict) and isinstance(asset.get("name"), str)
    }


def _assets_by_name(release: dict) -> dict[str, dict]:
    by_name: dict[str, dict] = {}
    for asset in release.get("assets") or []:
        if isinstance(asset, dict) and isinstance(asset.get("name"), str):
            by_name[asset["name"]] = asset
    return by_name


def resolve_target_release(transport, family: dict, tag: str | None = None, *, releases=None) -> dict:
    """Resolve the target release for the family (newest covering, or --tag)."""
    owner, repo = cu.parse_repo_url(family["repo"])
    if releases is None:
        releases = transport.get_json(
            f"{cu.API_BASE}/repos/{owner}/{repo}/releases?per_page={cu.RELEASES_PAGE_SIZE}"
        )
    if not isinstance(releases, list):
        raise UpdateError(
            "GitHub releases API returned an unexpected payload (expected an array)"
        )
    plan = cu.build_asset_plan(family)

    if tag is not None:
        release = next(
            (
                candidate
                for candidate in releases
                if isinstance(candidate, dict) and candidate.get("tag_name") == tag
            ),
            None,
        )
        if release is None:
            quoted = urllib.parse.quote(tag, safe="")
            release = transport.get_json(
                f"{cu.API_BASE}/repos/{owner}/{repo}/releases/tags/{quoted}"
            )
        if not isinstance(release, dict):
            raise UpdateError(f"GitHub API returned an unexpected payload for release '{tag}'")
        if release.get("draft"):
            raise UpdateError(f"release '{tag}' is a draft; refusing to update to it")
        if release.get("tag_name") != tag:
            raise UpdateError(
                f"GitHub API returned release '{release.get('tag_name')}' for tag '{tag}'"
            )
        names = _asset_names(release)
        missing = [
            name
            for name in (cu.expected_name(entry, tag) for entry in plan)
            if name not in names
        ]
        if missing:
            raise UpdateError(
                f"release '{tag}' does not carry the complete pinned Linux "
                f"asset set for family '{family['dir']}' "
                f"(missing: {', '.join(missing)})"
            )
        return release

    release, _expected = cu.pick_release(releases, plan)
    if release is None:
        raise UpdateError(
            "no release among the latest "
            f"{cu.RELEASES_PAGE_SIZE} carries the complete pinned Linux asset "
            f"set for family '{family['dir']}'"
        )
    return release


# --------------------------------------------------------------------------
# Per-variant candidate asset resolution
# --------------------------------------------------------------------------


def _resolve_candidate(
    pinned_url: str,
    old_tag: str,
    new_tag: str,
    assets_by_name: dict[str, dict],
    variant_name: str,
    role: str,
    companion_index: int,
    transport,
) -> dict:
    """Map one pinned asset URL to its candidate in the target release."""
    name = pinned_url.rsplit("/", 1)[-1]
    new_name = cu.expected_name({"template": cu.asset_template(name, old_tag)}, new_tag)
    asset = assets_by_name.get(new_name)
    if asset is None:
        raise UpdateError(
            f"variant '{variant_name}': release '{new_tag}' has no asset matching "
            f"pinned URL '{pinned_url}' (expected asset '{new_name}')"
        )
    browser_url = asset.get("browser_download_url")
    if not isinstance(browser_url, str) or not browser_url:
        raise UpdateError(f"asset '{new_name}' has no browser_download_url")
    sha256, digest_source = cu.resolve_asset_digest(asset, assets_by_name, transport)
    size = asset.get("size")
    return {
        "role": role,
        "companion_index": companion_index,
        "pinned_url": pinned_url,
        "name": new_name,
        "url": browser_url,
        "size": size if isinstance(size, int) else None,
        "sha256": sha256,
        "digest_source": digest_source,
    }


def plan_variant_assets(
    family: dict, release: dict, variant_docs: dict[str, tuple[Path, dict]], transport
) -> list[dict]:
    """Per prebuilt variant: candidate records for the target release.

    Returns one entry per prebuilt variant (family order):
    ``{"variant", "path", "doc", "main": [record], "companions": [[record]]}``.
    Every pinned URL maps positionally to exactly one candidate record
    (mirrors keep their slot); the download phase verifies at least one
    main mirror per variant.
    """
    old_tag = family["upstream_version"]
    new_tag = release["tag_name"]
    assets_by_name = _assets_by_name(release)
    planned: list[dict] = []
    for variant in family["variants"]:
        if variant["mode"] != "prebuilt":
            continue
        path, doc = variant_docs[variant["name"]]
        prebuilt = doc.get("prebuilt")
        if not isinstance(prebuilt, dict):
            raise UpdateError(f"{path}: missing [prebuilt] table")
        main_urls = [url for url in (prebuilt.get("urls") or []) if isinstance(url, str)]
        if not main_urls:
            raise UpdateError(f"{path}: [prebuilt].urls is empty")
        companions_raw = prebuilt.get("companions") or []
        main_records = [
            _resolve_candidate(
                url, old_tag, new_tag, assets_by_name, variant["name"], "main", -1, transport
            )
            for url in main_urls
        ]
        companion_records: list[list[dict]] = []
        for index, companion in enumerate(companions_raw):
            if not isinstance(companion, dict):
                raise UpdateError(f"{path}: companions[{index}] must be a table")
            comp_urls = [
                url for url in (companion.get("urls") or []) if isinstance(url, str)
            ]
            if not comp_urls:
                raise UpdateError(f"{path}: companions[{index}].urls is empty")
            companion_records.append(
                [
                    _resolve_candidate(
                        url,
                        old_tag,
                        new_tag,
                        assets_by_name,
                        variant["name"],
                        "companion",
                        index,
                        transport,
                    )
                    for url in comp_urls
                ]
            )
        planned.append(
            {
                "variant": variant["name"],
                "path": path,
                "doc": doc,
                "main": main_records,
                "companions": companion_records,
            }
        )
    return planned


# --------------------------------------------------------------------------
# Strict archive extraction (mirrors build/drivers/prebuilt.sh)
# --------------------------------------------------------------------------


def _extract_tar(archive: Path, dest: Path, mode: str, allow_in_root_symlinks: bool) -> None:
    with tarfile.open(archive, mode) as tf:
        for member in tf.getmembers():
            name = member.name
            if not name or name.startswith("/") or "\\" in name:
                raise UpdateError(
                    f"unsafe archive entry (absolute/backslash path): {name!r}"
                )
            parts = name.split("/")
            if any(part in ("", "..") for part in parts):
                raise UpdateError(
                    f"unsafe archive entry (traversal/empty component): {name!r}"
                )
            if member.issym():
                if not allow_in_root_symlinks:
                    raise UpdateError(
                        f"unexpected symlink archive entry rejected: {name!r}"
                    )
                target = member.linkname
                if not target or "\x00" in target or "\\" in target or target.startswith("/"):
                    raise UpdateError(
                        f"unsafe archive entry (symlink link target {target!r}): {name!r}"
                    )
                # Lexical resolution exactly like prebuilt.sh / extract.go:
                # Clean(join(dirname(link), target)) must be a strict,
                # in-root path (never the extraction root itself, never an
                # escape).
                resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), target))
                if (
                    resolved in (".", "..")
                    or resolved.startswith("../")
                    or resolved.startswith("/")
                ):
                    raise UpdateError(
                        f"unsafe archive entry (symlink target {target!r} escapes "
                        f"the extraction root): {name!r}"
                    )
            elif member.islnk():
                raise UpdateError(f"unexpected hardlink archive entry rejected: {name!r}")
            elif not (member.isreg() or member.isdir()):
                raise UpdateError(
                    f"unexpected device/fifo/socket archive entry rejected: {name!r}"
                )
        tf.extractall(dest, filter="data")


def _extract_zip(archive: Path, dest: Path, *, allow_in_root_symlinks: bool = False) -> None:
    dest_real = dest.resolve()
    seen: set[str] = set()
    symlinks: list[tuple[Path, str]] = []
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            raw = info.filename
            if "\\" in raw:
                raise UpdateError(f"unsafe zip entry (backslash): {raw!r}")
            if not raw or raw.startswith("/"):
                raise UpdateError(f"unsafe zip entry (absolute path): {raw!r}")
            is_dir = info.is_dir() or raw.endswith("/")
            name = raw.rstrip("/") if is_dir else raw
            if is_dir and name in ("", "."):
                continue
            parts = name.split("/")
            if any(part in ("", ".", "..") for part in parts):
                raise UpdateError(f"unsafe zip entry (traversal): {raw!r}")
            if name in seen:
                raise UpdateError(f"duplicate zip entry rejected: {raw!r}")
            seen.add(name)
            mode_bits = (info.external_attr >> 16) & 0o170000
            if mode_bits == 0o120000:
                if not allow_in_root_symlinks:
                    raise UpdateError(f"symlink zip entry rejected: {raw!r}")
                link_target = zf.read(info).decode("utf-8")
                if not link_target or link_target.startswith("/") or "\\" in link_target:
                    raise UpdateError(
                        f"unsafe zip symlink target {link_target!r} for {raw!r}"
                    )
                link_path = dest_real / name
                resolved = (link_path.parent / link_target).resolve()
                if resolved != dest_real and dest_real not in resolved.parents:
                    raise UpdateError(
                        f"escaping zip symlink {raw!r} -> {link_target!r} rejected"
                    )
                symlinks.append((link_path, link_target))
                continue
            if mode_bits not in (0, 0o100000, 0o040000):
                raise UpdateError(f"unexpected zip entry type rejected: {raw!r}")
        for info in zf.infolist():
            mode_bits = (info.external_attr >> 16) & 0o170000
            if mode_bits == 0o120000:
                continue
            raw = info.filename
            is_dir = info.is_dir() or raw.endswith("/")
            name = raw.rstrip("/") if is_dir else raw
            if is_dir and name in ("", "."):
                continue
            zf.extract(info, dest)
        for link_path, link_target in symlinks:
            link_path.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(link_target, link_path)


def _safe_extract(
    archive: Path, dest: Path, archive_format: str, *, allow_in_root_symlinks: bool
) -> None:
    """Strict extraction with the exact safety rules of prebuilt.sh."""
    if archive_format in ("tar.gz", "tar.xz", "tar"):
        mode = {"tar.gz": "r:gz", "tar.xz": "r:xz", "tar": "r:"}[archive_format]
        _extract_tar(archive, dest, mode, allow_in_root_symlinks)
    elif archive_format == "tar.zst":
        # Python's tarfile cannot read zstandard: decompress with the zstd
        # CLI first (provided by the dev shell), then extract the tar.
        plain = dest.parent / f"{dest.name}.tar"
        try:
            subprocess.run(
                ["zstd", "-d", "-q", "-f", str(archive), "-o", str(plain)],
                capture_output=True,
                check=True,
            )
        except FileNotFoundError:
            raise UpdateError(
                "archive_format 'tar.zst' requires the zstd tool in PATH "
                "(run inside 'nix develop')"
            ) from None
        except subprocess.CalledProcessError as exc:
            raise UpdateError(f"zstd decompression failed for {archive}") from exc
        try:
            _extract_tar(plain, dest, "r:", allow_in_root_symlinks)
        finally:
            plain.unlink(missing_ok=True)
    elif archive_format == "zip":
        _extract_zip(archive, dest, allow_in_root_symlinks=allow_in_root_symlinks)
    elif archive_format == "raw":
        raise UpdateError("raw assets are not archives; the caller handles them directly")
    else:
        raise UpdateError(f"unsupported archive_format '{archive_format}'")


# --------------------------------------------------------------------------
# Surgical TOML rewriting (comments + formatting preserved byte-for-byte)
# --------------------------------------------------------------------------


def _kv_re(key: str) -> re.Pattern[str]:
    """Match ``key = "value"`` lines, capturing prefix/value/trailing text."""
    return re.compile(
        r'^(?P<prefix>\s*' + re.escape(key) + r'\s*=\s*)"(?P<value>[^"]*)"(?P<suffix>.*)$'
    )


_REVISION_RE = re.compile(r"^(?P<prefix>\s*revision\s*=\s*)(?P<value>\d+)(?P<suffix>.*)$")
_URL_ENTRY_RE = re.compile(r'^(?P<prefix>\s*)"(?P<value>[^"]*)"(?P<suffix>,?.*)$')
_URLS_OPEN_RE = re.compile(r"^(?P<prefix>\s*urls\s*=\s*\[)(?P<rest>\s*(?:#.*)?)$")
_URLS_INLINE_RE = re.compile(
    r"^(?P<prefix>\s*urls\s*=\s*)\[(?P<body>[^\]]*)\](?P<suffix>\s*(?:#.*)?)$"
)
_LICENSE_OPEN_RE = re.compile(
    r"^(?P<prefix>\s*license_files\s*=\s*\[)(?P<rest>\s*(?:#.*)?)$"
)
_LICENSE_INLINE_RE = re.compile(
    r"^(?P<prefix>\s*license_files\s*=\s*)\[(?P<body>[^\]]*)\](?P<suffix>\s*(?:#.*)?)$"
)


def _strip_header_comment(stripped: str) -> str:
    return stripped.split("#", 1)[0].strip()


def _format_inline_strings(values: list[str]) -> str:
    return ", ".join(f'"{v}"' for v in values)


def _substitute_inline_strings(body: str, old_tag: str, new_tag: str) -> str:
    return re.sub(
        r'"([^"]*)"',
        lambda m: '"' + m.group(1).replace(old_tag, new_tag) + '"',
        body,
    )


def _check_array_open(rest: str, label: str) -> None:
    stripped = rest.strip()
    if stripped and not stripped.startswith("#"):
        raise UpdateError(
            f"{label}: unexpected content after '[' — the surgical editor "
            "expects plain multi-line arrays"
        )


def _update_source_toml(
    text: str, *, label: str, commit: str, upstream_version: str
) -> str:
    """Update [source].commit + [source].upstream_version line-surgically."""
    lines = text.split("\n")
    out: list[str] = []
    section = "top"
    applied = {"commit": False, "upstream_version": False}
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("["):
            section = "source" if _strip_header_comment(stripped) == "[source]" else "other"
            out.append(line)
            continue
        if section == "source":
            replaced = False
            for key, value in (("commit", commit), ("upstream_version", upstream_version)):
                match = _kv_re(key).match(line)
                if match and not applied[key]:
                    out.append(f'{match.group("prefix")}"{value}"{match.group("suffix")}')
                    applied[key] = True
                    replaced = True
                    break
            if not replaced:
                out.append(line)
            continue
        out.append(line)

    missing = sorted(key for key, ok in applied.items() if not ok)
    if missing:
        raise UpdateError(
            f"{label}: surgical editor could not locate [source].{', [source].'.join(missing)} "
            "— refusing to write a guessed change"
        )
    new_text = "\n".join(out)
    try:
        doc = tomllib.loads(new_text)
    except tomllib.TOMLDecodeError as exc:
        raise UpdateError(f"{label}: surgical update produced invalid TOML: {exc}") from exc
    source = doc.get("source") or {}
    if source.get("commit") != commit or source.get("upstream_version") != upstream_version:
        raise UpdateError(
            f"{label}: post-update re-parse mismatch for [source].commit/"
            "upstream_version — refusing to write"
        )
    return new_text


def _update_variant_toml(
    text: str,
    *,
    label: str,
    revision: int,
    prebuilt_plan: dict,
    companion_plans: list[dict],
    license_files: list[str],
    old_tag: str,
    new_tag: str,
) -> str:
    """Surgically update one variant TOML (values only; comments untouched).

    ``prebuilt_plan``: ``{"urls", "sha256", "executable_path",
    "executable_sha256"}`` (positional new URL list, new digests).
    ``companion_plans``: one ``{"urls", "sha256"}`` per
    ``[[prebuilt.companions]]`` section, in file order.
    ``license_files``: the intended post-substitution license paths
    (verified by re-parse below).
    """
    lines = text.split("\n")
    out: list[str] = []
    section = "top"
    companion_idx = -1
    applied = {
        "revision": False,
        "urls": False,
        "sha256": False,
        "executable_path": False,
        "executable_sha256": False,
    }
    companion_applied = [{"urls": False, "sha256": False} for _ in companion_plans]
    # array_mode: None | ("urls", positional new URL list) | ("license", None)
    array_mode: tuple[str, list[str] | None] | None = None
    urls_seen = 0

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("["):
            array_mode = None  # a table header can never sit inside an array
            header = _strip_header_comment(stripped)
            if header == "[prebuilt]":
                section = "prebuilt"
            elif header == "[[prebuilt.companions]]":
                companion_idx += 1
                section = "companion" if companion_idx < len(companion_plans) else "other"
            elif header == "[package]":
                section = "package"
            else:
                section = "other"
            out.append(line)
            continue

        if section == "top":
            match = _REVISION_RE.match(line)
            if match and not applied["revision"]:
                out.append(f'{match.group("prefix")}{revision}{match.group("suffix")}')
                applied["revision"] = True
                continue
            out.append(line)
            continue

        if array_mode is not None:
            kind, payload = array_mode
            if stripped.startswith("]"):
                array_mode = None
                out.append(line)
                continue
            match = _URL_ENTRY_RE.match(line)
            if match:
                if kind == "urls":
                    index = urls_seen
                    urls_seen += 1
                    value = (
                        payload[index]
                        if index < len(payload)
                        else match.group("value")
                    )
                else:  # license_files: tag substitution inside each entry
                    value = match.group("value").replace(old_tag, new_tag)
                out.append(f'{match.group("prefix")}"{value}"{match.group("suffix")}')
                continue
            out.append(line)  # defensive: non-entry line inside an array
            continue

        if section == "prebuilt":
            match = _URLS_INLINE_RE.match(line)
            if match and not applied["urls"]:
                applied["urls"] = True
                out.append(
                    f'{match.group("prefix")}[{_format_inline_strings(prebuilt_plan["urls"])}]{match.group("suffix")}'
                )
                continue
            match = _URLS_OPEN_RE.match(line)
            if match and not applied["urls"]:
                _check_array_open(match.group("rest"), label)
                array_mode = ("urls", prebuilt_plan["urls"])
                urls_seen = 0
                applied["urls"] = True
                out.append(line)
                continue
            replaced = False
            for key in ("sha256", "executable_path", "executable_sha256"):
                match = _kv_re(key).match(line)
                if match and not applied[key]:
                    out.append(
                        f'{match.group("prefix")}"{prebuilt_plan[key]}"{match.group("suffix")}'
                    )
                    applied[key] = True
                    replaced = True
                    break
            if not replaced:
                out.append(line)
            continue

        if section == "companion":
            plan = companion_plans[companion_idx]
            flags = companion_applied[companion_idx]
            match = _URLS_INLINE_RE.match(line)
            if match and not flags["urls"]:
                flags["urls"] = True
                out.append(
                    f'{match.group("prefix")}[{_format_inline_strings(plan["urls"])}]{match.group("suffix")}'
                )
                continue
            match = _URLS_OPEN_RE.match(line)
            if match and not flags["urls"]:
                _check_array_open(match.group("rest"), label)
                array_mode = ("urls", plan["urls"])
                urls_seen = 0
                flags["urls"] = True
                out.append(line)
                continue
            match = _kv_re("sha256").match(line)
            if match and not flags["sha256"]:
                out.append(f'{match.group("prefix")}"{plan["sha256"]}"{match.group("suffix")}')
                flags["sha256"] = True
                continue
            out.append(line)
            continue

        if section == "package":
            match = _LICENSE_INLINE_RE.match(line)
            if match and array_mode is None:
                body = _substitute_inline_strings(match.group("body"), old_tag, new_tag)
                out.append(f'{match.group("prefix")}[{body}]{match.group("suffix")}')
                continue
            match = _LICENSE_OPEN_RE.match(line)
            if match and array_mode is None:
                _check_array_open(match.group("rest"), label)
                array_mode = ("license", None)
                out.append(line)
                continue
            out.append(line)
            continue

        out.append(line)  # sections we never edit ([compatibility] etc.)

    if not applied["executable_sha256"]:
        # The recipe pins no executable_sha256 yet: insert the computed
        # digest directly after the (just updated) executable_path line.
        exe_re = _kv_re("executable_path")
        for index, line in enumerate(out):
            match = exe_re.match(line)
            if match:
                indent = re.match(r"^(\s*)", line).group(1)
                out.insert(
                    index + 1,
                    f'{indent}executable_sha256 = "{prebuilt_plan["executable_sha256"]}"',
                )
                applied["executable_sha256"] = True
                break

    missing = sorted(key for key, ok in applied.items() if not ok)
    if missing:
        raise UpdateError(
            f"{label}: surgical editor could not locate {', '.join(missing)} in "
            "[prebuilt]/top level — refusing to write a guessed change"
        )
    for index, flags in enumerate(companion_applied):
        if not flags["urls"] or not flags["sha256"]:
            raise UpdateError(
                f"{label}: surgical editor could not locate companions[{index}] "
                "urls/sha256 — refusing to write a guessed change"
            )

    new_text = "\n".join(out)
    # Fail-closed guard: the updated text must re-parse to EXACTLY the
    # intended values (catches any format surprise in the surgery).
    try:
        doc = tomllib.loads(new_text)
    except tomllib.TOMLDecodeError as exc:
        raise UpdateError(f"{label}: surgical update produced invalid TOML: {exc}") from exc
    problems: list[str] = []
    if doc.get("revision") != revision:
        problems.append("revision")
    prebuilt = doc.get("prebuilt") or {}
    for key in ("urls", "sha256", "executable_path", "executable_sha256"):
        if prebuilt.get(key) != prebuilt_plan[key]:
            problems.append(f"prebuilt.{key}")
    companions = prebuilt.get("companions") or []
    if len(companions) != len(companion_plans):
        problems.append("companions length")
    else:
        for index, (companion, plan) in enumerate(zip(companions, companion_plans)):
            if companion.get("urls") != plan["urls"] or companion.get("sha256") != plan["sha256"]:
                problems.append(f"companions[{index}]")
    actual_licenses = (doc.get("package") or {}).get("license_files") or []
    if actual_licenses != license_files:
        problems.append("package.license_files")
    if problems:
        raise UpdateError(
            f"{label}: post-update re-parse mismatch ({', '.join(problems)}) — "
            "refusing to write"
        )
    return new_text


# --------------------------------------------------------------------------
# Download + verify + extract
# --------------------------------------------------------------------------


def _download_records(
    records: list[dict],
    variant_dir: Path,
    asset_transport,
    *,
    label: str,
) -> list[dict]:
    """Download+verify one record group (main mirrors or one companion).

    Returns the records that were successfully downloaded and verified, in
    pinned order (mirrors: the first one whose bytes match the upstream
    digest wins; companions have exactly one slot). Raises when NO record
    of the group could be verified (fail-closed).
    """
    verified: list[dict] = []
    errors: list[str] = []
    for index, record in enumerate(records):
        dest = variant_dir / f"{_slug(record['name'])}.{index}.asset"
        try:
            record["verified_size"] = asset_transport.download(record["url"], dest)
        except UpdateError as exc:
            errors.append(f"{record['url']}: {exc}")
            continue
        actual = _sha256_file(dest)
        if record["sha256"] is not None and actual != record["sha256"]:
            errors.append(
                f"asset '{record['name']}' ({record['url']}): SHA-256 mismatch — "
                f"upstream digest {record['sha256']} ({record['digest_source']}), "
                f"downloaded bytes hash to {actual}"
            )
            continue
        record["verified_sha256"] = actual
        record["local_path"] = str(dest)
        verified.append(record)
        # First verified record wins: mirror slots share one upstream asset
        # (and therefore one digest), so a second mirror adds nothing.
        break
    if not verified:
        raise UpdateError(
            f"{label}: no downloadable asset matched the upstream digests: "
            + "; ".join(errors)
        )
    return verified


def _package_root(extract_dir: Path) -> Path:
    """The single top-level wrapper directory when the archive has one."""
    top = list(extract_dir.iterdir())
    if len(top) == 1 and top[0].is_dir() and not top[0].is_symlink():
        return top[0]
    return extract_dir


def _flatten_companion(comp_extract: Path, pkg_root: Path, index: int) -> None:
    """Installer extractCompanion semantics: a single wrapper directory is
    flattened, every top-level entry lands beside the executable."""
    top = list(comp_extract.iterdir())
    source = (
        top[0]
        if len(top) == 1 and top[0].is_dir() and not top[0].is_symlink()
        else comp_extract
    )
    for entry in sorted(source.iterdir()):
        dest = pkg_root / entry.name
        if os.path.lexists(dest):
            raise UpdateError(
                f"companion[{index}] entry '{entry.name}' collides with an "
                "existing file in the package tree"
            )
        shutil.move(str(entry), str(dest))


def _has_arm64_executable(path: Path) -> bool:
    """Check a thin Mach-O header or the ARM64 slice of a universal binary."""
    arm64 = 0x0100000C
    header = struct.Struct("<8I")  # mach_header_64, little-endian
    with path.open("rb") as handle:
        length = os.fstat(handle.fileno()).st_size
        if length < header.size:
            return False
        magic, count = struct.unpack(">II", handle.read(8))
        offset, size = 0, length
        if magic in (0xCAFEBABE, 0xCAFEBABF):  # FAT_MAGIC, FAT_MAGIC_64
            record = struct.Struct(">5I" if magic == 0xCAFEBABE else ">IIQQII")
            table_end = 8 + count * record.size
            if not 1 <= count <= 32 or table_end > length:
                return False
            ranges = []
            for _ in range(count):
                cpu, _, start, span, *_ = record.unpack(handle.read(record.size))
                end = start + span
                if start < table_end or span == 0 or end > length:
                    return False
                if any(start < hi and end > lo for lo, hi in ranges):
                    return False
                ranges.append((start, end))
                if cpu == arm64:
                    offset, size = start, span
            if not offset or size < header.size:
                return False

        # Check the slice itself, not just the architecture advertised by
        # the outer table. Hashing and installation still use the whole file.
        handle.seek(offset)
        magic, cpu, _, kind, _, commands_size, _, _ = header.unpack(handle.read(header.size))
        return (magic == 0xFEEDFACF and cpu == arm64 and kind == 2  # MH_EXECUTE
                and commands_size <= size - header.size)


def _run_verify_elf(
    plan_entry: dict, exe_full: Path, pkg_root: Path, *, engine: str | None = None
) -> str:
    """Verify Darwin ARM64 executable headers or run the Linux ELF linkage gate."""
    compat = plan_entry["doc"].get("compatibility") or {}
    if compat.get("os") == "darwin":
        if not _has_arm64_executable(exe_full):
            raise UpdateError(
                f"variant '{plan_entry['variant']}': darwin executable "
                f"'{exe_full}' has no valid Mach-O 64-bit ARM64 executable header "
                "(thin or universal); refusing to write any recipe change"
            )
        return "darwin Mach-O 64-bit ARM64 executable header OK"
    linkage = compat.get("linkage")
    arch = compat.get("arch")
    backend = compat.get("backend")
    glibc_min = compat.get("glibc_min")
    argv = ["verify-elf", "--class", str(linkage), "--arch", str(arch)]
    if linkage in ("driver-dependent", "prebuilt-upstream"):
        argv += ["--backend", str(backend), "--glibc-max", str(glibc_min)]
    if linkage == "prebuilt-upstream":
        argv += ["--package-root", str(pkg_root)]
        if engine:
            argv += ["--engine", str(engine)]
    argv.append(str(exe_full))
    try:
        proc = subprocess.run(argv, capture_output=True, text=True)
    except FileNotFoundError:
        raise UpdateError(
            "--verify-elf requires the verify-elf tool in PATH "
            "(run inside 'nix develop')"
        ) from None
    except OSError as exc:
        raise UpdateError(f"verify-elf could not run: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise UpdateError(
            f"verify-elf gate FAILED for variant '{plan_entry['variant']}' "
            f"(class {linkage}); refusing to write any recipe change:\n{detail}"
        )
    return (proc.stdout or "").strip()


# --------------------------------------------------------------------------
# Candidate validation + atomic writes + report
# --------------------------------------------------------------------------


def _validate_candidate(
    family_dir: Path, new_texts: dict[str, str], variant_files: list[Path]
) -> None:
    """Run the frozen v1 validator on a candidate copy of the WHOLE family.

    Every variant is validated against the updated sibling source.toml in
    the candidate directory BEFORE any real file is touched.
    """
    if not VALIDATOR.is_file():
        raise UpdateError(f"frozen validator not found: {VALIDATOR}")
    candidate_root = Path(tempfile.mkdtemp(prefix="update-prebuilt-cand-", dir=str(_ensure_tmp_base())))
    try:
        candidate_family = candidate_root / "family"
        shutil.copytree(family_dir, candidate_family)
        for rel_path, text in new_texts.items():
            (candidate_family / rel_path).write_text(text, encoding="utf-8", newline="")
        for variant_path in sorted(variant_files):
            rel = variant_path.relative_to(family_dir)
            proc = subprocess.run(
                [sys.executable, str(VALIDATOR), str(candidate_family / rel)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout).strip()
                raise UpdateError(
                    f"recipe validation failed for {rel} after the planned "
                    f"update; refusing to write:\n{detail}"
                )
    finally:
        shutil.rmtree(candidate_root, ignore_errors=True)


def _atomic_write_text(path: Path, text: str) -> None:
    """Sibling temp file → fsync → os.replace → directory fsync."""
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    dir_fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _write_report(out_report: str | None, report: dict) -> None:
    if out_report is None:
        return
    try:
        path = Path(out_report)
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(path, json.dumps(report, indent=2, sort_keys=True) + "\n")
    except (OSError, UpdateError) as exc:
        # The recipes are the source of truth; a report write failure is a
        # loud warning, never a silent loss.
        sys.stderr.write(f"update-prebuilt: WARNING: could not write report {out_report}: {exc}\n")


def _unified_diff(rel_path: str, old_text: str, new_text: str) -> str:
    return "".join(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
        )
    )


# --------------------------------------------------------------------------
# The updater proper
# --------------------------------------------------------------------------


def update_family(
    recipes_dir: Path,
    family_name: str,
    *,
    tag: str | None = None,
    dry_run: bool = False,
    verify_elf: bool = False,
    transport=None,
    asset_transport=None,
    token: str | None = None,
    out_report: str | None = None,
    stream=None,
    releases=None,
) -> dict:
    """Update one prebuilt recipe family; returns the run report dict."""
    if transport is None:
        transport = cu.HttpTransport(token=token)
    if asset_transport is None:
        asset_transport = DownloadTransport()
    stream = stream if stream is not None else sys.stdout

    family_dir = _find_family_dir(recipes_dir, family_name)
    family = cu.load_family(family_dir)
    _gate_family(family)

    old_tag = family["upstream_version"]
    sys.stderr.write(
        f"update-prebuilt: family '{family_name}' pinned {old_tag} "
        f"@ {family['commit'][:12]}\n"
    )

    # Parse every prebuilt variant's full TOML document (the surgeon and the
    # companion grouping need the real structure, not the flattened loader).
    variant_docs: dict[str, tuple[Path, dict]] = {}
    for variant in family["variants"]:
        if variant["mode"] != "prebuilt":
            continue
        path = family_dir / f"{variant['name']}.toml"
        variant_docs[variant["name"]] = (path, _load_toml(path))

    release = resolve_target_release(transport, family, tag=tag, releases=releases)
    new_tag = release["tag_name"]
    owner, repo = cu.parse_repo_url(family["repo"])
    new_commit = cu.resolve_tag_commit(transport, owner, repo, new_tag, family["repo"])
    sys.stderr.write(
        f"update-prebuilt: target release {new_tag} @ {new_commit[:12]}\n"
    )

    report: dict = {
        "family": family_name,
        "recipes_dir": str(recipes_dir),
        "dry_run": dry_run,
        "verify_elf": verify_elf,
        "old": {"tag": old_tag, "commit": family["commit"]},
        "new": {"tag": new_tag, "commit": new_commit},
        "files_changed": [],
        "diffs": {},
    }

    if new_tag == old_tag and new_commit == family["commit"]:
        report["status"] = "up-to-date"
        _write_report(out_report, report)
        stream.write(
            f"update-prebuilt: family '{family_name}' is already up-to-date "
            f"at {new_tag} ({new_commit[:12]}); nothing to do\n"
        )
        return report

    planned = plan_variant_assets(family, release, variant_docs, transport)

    work = tempfile.TemporaryDirectory(
        prefix="update-prebuilt-", dir=str(_ensure_tmp_base())
    )
    try:
        new_texts: dict[str, str] = {}
        variant_reports: list[dict] = []
        old_texts: dict[str, str] = {}

        for plan_entry in planned:
            variant = plan_entry["variant"]
            path: Path = plan_entry["path"]
            doc = plan_entry["doc"]
            rel = str(path.relative_to(family_dir))
            old_text = path.read_text(encoding="utf-8")
            old_texts[rel] = old_text

            variant_dir = Path(work.name) / _slug(variant)
            variant_dir.mkdir()

            # --- download + SHA-256 verify every asset -------------------
            main_verified = _download_records(
                plan_entry["main"], variant_dir, asset_transport,
                label=f"variant '{variant}' main asset",
            )
            companion_verified: list[list[dict]] = []
            for index, comp_records in enumerate(plan_entry["companions"]):
                companion_verified.append(
                    _download_records(
                        comp_records, variant_dir, asset_transport,
                        label=f"variant '{variant}' companion[{index}]",
                    )
                )
            used_main = main_verified[0]
            sys.stderr.write(
                f"update-prebuilt: variant '{variant}': verified "
                f"{used_main['name']} ({used_main['verified_size']} bytes)\n"
            )

            # --- safe extraction + executable_path/exe digest ------------
            prebuilt = doc["prebuilt"]
            archive_format = prebuilt.get("archive_format")
            linkage = (doc.get("compatibility") or {}).get("linkage")
            allow_symlinks = linkage == "prebuilt-upstream"
            old_exe_path = prebuilt.get("executable_path")
            if not isinstance(old_exe_path, str) or not old_exe_path:
                raise UpdateError(f"{path}: [prebuilt].executable_path missing")
            new_exe_path = (
                old_exe_path.replace(old_tag, new_tag) if old_tag in old_exe_path else old_exe_path
            )

            if archive_format == "raw":
                exe_full = Path(used_main["local_path"])
                pkg_root = variant_dir
            else:
                extract_dir = variant_dir / "extract"
                extract_dir.mkdir()
                _safe_extract(
                    Path(used_main["local_path"]),
                    extract_dir,
                    archive_format,
                    allow_in_root_symlinks=allow_symlinks,
                )
                exe_full = extract_dir / new_exe_path
                if not exe_full.is_file():
                    raise UpdateError(
                        f"variant '{variant}': executable_path '{new_exe_path}' "
                        f"(substituted from '{old_exe_path}') does not exist "
                        f"inside the new upstream asset '{used_main['name']}'"
                    )
                pkg_root = _package_root(extract_dir)

            exe_sha = _sha256_file(exe_full)

            # --- license_files: tag substitution + existence check -------
            old_licenses = list((doc.get("package") or {}).get("license_files") or [])
            new_licenses = [
                entry.replace(old_tag, new_tag) if old_tag in entry else entry
                for entry in old_licenses
            ]
            if archive_format != "raw":
                for entry in new_licenses:
                    if not (extract_dir / entry).is_file():
                        raise UpdateError(
                            f"variant '{variant}': license_files entry '{entry}' "
                            f"not found in the new upstream asset"
                        )

            # --- companions beside the executable (verify-elf trees) -----
            if verify_elf:
                for index, comp_records in enumerate(companion_verified):
                    comp_rec = comp_records[0]
                    comp_format = (doc["prebuilt"]["companions"][index]).get("archive_format")
                    comp_extract = variant_dir / f"companion-{index}-extract"
                    comp_extract.mkdir()
                    _safe_extract(
                        Path(comp_rec["local_path"]),
                        comp_extract,
                        comp_format,
                        allow_in_root_symlinks=allow_symlinks,
                    )
                    _flatten_companion(comp_extract, pkg_root, index)

            # --- verify-elf gate (refuses the whole family on failure) ---
            verify_result = "skipped"
            if verify_elf:
                _run_verify_elf(plan_entry, exe_full, pkg_root, engine=family.get("engine"))
                verify_result = "pass"
                sys.stderr.write(
                    f"update-prebuilt: variant '{variant}': verify-elf PASS "
                    f"(class {linkage})\n"
                )

            # --- surgical TOML rewrite ------------------------------------
            old_revision = doc.get("revision")
            if not isinstance(old_revision, int):
                raise UpdateError(f"{path}: missing integer 'revision'")
            new_revision = 1 if new_tag != old_tag else old_revision + 1
            # Positional mirror slots: every pinned URL keeps its slot (the
            # coverage check guarantees a candidate exists for each); the
            # verified digest comes from the mirror that actually downloaded.
            prebuilt_plan = {
                "urls": [record["url"] for record in plan_entry["main"]],
                "sha256": used_main["verified_sha256"],
                "executable_path": new_exe_path,
                "executable_sha256": exe_sha,
            }
            companion_plans = [
                {
                    "urls": [record["url"] for record in plan_entry["companions"][index]],
                    "sha256": companion_verified[index][0]["verified_sha256"],
                }
                for index in range(len(plan_entry["companions"]))
            ]
            new_variant_text = _update_variant_toml(
                old_text,
                label=str(path),
                revision=new_revision,
                prebuilt_plan=prebuilt_plan,
                companion_plans=companion_plans,
                license_files=new_licenses,
                old_tag=old_tag,
                new_tag=new_tag,
            )
            new_texts[rel] = new_variant_text

            variant_reports.append(
                {
                    "variant": variant,
                    "file": rel,
                    "revision_old": old_revision,
                    "revision_new": new_revision,
                    "main_assets": [
                        {
                            "name": record["name"],
                            "url": record["url"],
                            "size": record.get("size"),
                            "sha256": record["sha256"],
                            "digest_source": record["digest_source"],
                            "verified_sha256": record.get("verified_sha256"),
                            "verified_size": record.get("verified_size"),
                        }
                        for record in main_verified
                    ],
                    "companions": [
                        [
                            {
                                "name": record["name"],
                                "url": record["url"],
                                "size": record.get("size"),
                                "sha256": record["sha256"],
                                "digest_source": record["digest_source"],
                                "verified_sha256": record.get("verified_sha256"),
                                "verified_size": record.get("verified_size"),
                            }
                            for record in group
                        ]
                        for group in companion_verified
                    ],
                    "executable_path_old": old_exe_path,
                    "executable_path_new": new_exe_path,
                    "executable_sha256": exe_sha,
                    "verify_elf": verify_result,
                }
            )

            # Keep peak disk use to one variant plus its companions. Only
            # digests and metadata are needed after this point.
            shutil.rmtree(variant_dir)

        # --- source.toml --------------------------------------------------
        source_path = family_dir / "source.toml"
        source_rel = "source.toml"
        old_texts[source_rel] = source_path.read_text(encoding="utf-8")
        new_texts[source_rel] = _update_source_toml(
            old_texts[source_rel],
            label=str(source_path),
            commit=new_commit,
            upstream_version=new_tag,
        )

        # --- frozen validator on a candidate copy (all variants) ---------
        variant_files = [plan_entry["path"] for plan_entry in planned]
        _validate_candidate(family_dir, new_texts, variant_files)
        sys.stderr.write(
            f"update-prebuilt: all {len(variant_files)} variant recipe(s) pass "
            "validate-recipe.py on the candidate family\n"
        )

        # --- diffs + write decision ---------------------------------------
        changed = sorted(
            rel for rel in new_texts if new_texts[rel] != old_texts[rel]
        )
        report["status"] = "updated" if not dry_run else "planned"
        report["variants"] = variant_reports
        report["files_changed"] = changed
        report["diffs"] = {
            rel: _unified_diff(rel, old_texts[rel], new_texts[rel]) for rel in changed
        }

        if dry_run:
            stream.write(
                "update-prebuilt: dry run — planned changes (nothing written):\n"
            )
            for rel in changed:
                stream.write(report["diffs"][rel])
            _write_report(out_report, report)
            return report

        # --- atomic writes (all-or-nothing per family) --------------------
        for rel in changed:
            target = family_dir / rel
            _atomic_write_text(target, new_texts[rel])
            sys.stderr.write(f"update-prebuilt: updated {rel}\n")
        _write_report(out_report, report)
        stream.write(
            f"update-prebuilt: family '{family_name}' updated {old_tag} → "
            f"{new_tag} ({len(changed)} file(s) changed)\n"
        )
        return report
    finally:
        work.cleanup()


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="update-prebuilt-recipe",
        description=(
            "Update a mode = \"prebuilt\" recipe family to the newest "
            "verified upstream release: resolve tag + commit SHA, download "
            "and SHA-256-verify every pinned asset (plus companions), "
            "recompute executable digests, re-validate every recipe through "
            "the frozen v1 validator, and rewrite the family surgically "
            "(comments and formatting preserved). Nothing is written unless "
            "EVERY variant passes EVERY gate."
        ),
    )
    parser.add_argument(
        "family",
        help="recipe family directory name to update (e.g. llama.cpp-prebuilt)",
    )
    parser.add_argument(
        "--recipes-dir",
        default=str(REPO_ROOT / "recipes"),
        help="recipe directory containing the family (default: <repo>/recipes)",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help=(
            "explicit target release tag (default: the newest release whose "
            "assets cover the complete pinned Linux asset set)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "run the full pipeline (downloads, verification, candidate "
            "validation) but print the unified diff of every planned change "
            "and write NOTHING"
        ),
    )
    parser.add_argument(
        "--verify-elf",
        action="store_true",
        help=(
            "run verify-elf with the recipe's own linkage class on every "
            "variant's extracted package tree (companions included) before "
            "writing; ANY failure refuses the whole update"
        ),
    )
    parser.add_argument(
        "--out-report",
        default=None,
        help="write a JSON report of the run (digests, diffs, gates) to this path",
    )
    return parser


def main(argv: list[str] | None = None, transport=None, asset_transport=None) -> int:
    args = build_arg_parser().parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN") or None
    try:
        update_family(
            Path(args.recipes_dir),
            args.family,
            tag=args.tag,
            dry_run=args.dry_run,
            verify_elf=args.verify_elf,
            transport=transport,
            asset_transport=asset_transport,
            token=token,
            out_report=args.out_report,
        )
    except (cu.CheckError, UpdateError) as exc:
        sys.stderr.write(f"error: {cu.redact(str(exc), token)}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())