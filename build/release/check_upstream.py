#!/usr/bin/env python3
"""Upstream release drift checker for llm-manager recipe families.

Compares every recipe family under ``recipes/`` (the ``source.toml`` pin
plus the sibling ``mode = "prebuilt"`` variant asset pins) against the
latest upstream state on GitHub and reports whether a recipe update is
available. Normally invoked through the thin wrapper
``scripts/check-upstream-releases.sh``.

Per family:

* **Tag-tracked families** (``upstream_version`` is a release tag, e.g.
  ``b13465``, ``v0.9.5``): query ``GET /repos/<owner>/<repo>/releases?per_page=15``,
  skip drafts, and — for families carrying ``mode = "prebuilt"`` variants —
  pick the NEWEST release whose assets cover the COMPLETE set of pinned
  Linux asset filename templates (main assets + companion assets, e.g.
  llama.cpp's split ``cudart-*.tar.gz`` bundle). Empty semver-only releases
  with 0 Linux assets are skipped automatically. Stable (non-prerelease)
  releases are preferred; prereleases are used ONLY when no stable release
  qualifies, because upstream reality requires it: ggml-org/llama.cpp's
  release workflow marks every ``bXXXX`` binary release ``prerelease =
  true``, and those are the de-facto stable releases the recipes pin. The
  exact 40-char commit SHA for the candidate tag is then resolved via the
  GitHub API (``/git/ref/tags/<tag>``, annotated tags peeled cleanly through
  ``/git/tags/<tag-object-sha>``; ``git ls-remote`` with explicit argv as a
  fallback) and compared against the pin.
* **Branch-tracked families** (``upstream_version`` like ``main-d3d432da``,
  e.g. ik_llama.cpp): resolve the HEAD of ``refs/heads/main`` via
  ``GET /repos/<owner>/<repo>/commits/main`` (``git ls-remote`` fallback)
  and compare against the pinned commit.

Candidate asset SHA-256 digests are extracted WITHOUT downloading the
multi-GB binaries whenever upstream publishes them: from the GitHub API
asset ``digest`` field (``"sha256:..."``), a companion ``<asset>.sha256``
sidecar release asset, or a ``SHA256SUMS.txt`` release asset. Every digest
is reported with its ``digest_source`` (``github-api`` | ``sha256-asset`` |
``download-required``). Sidecar/checksum-asset fetches are best-effort: a
failed sidecar fetch degrades that asset to ``download-required`` instead of
failing the whole family check.

``GITHUB_TOKEN`` (optional) raises the API rate limit. It is sent ONLY to
``api.github.com`` / ``github.com`` — never to redirect targets (sidecar
bytes are fetched unauthenticated) and never to any other host — and it is
NEVER logged or printed: every captured error message is redacted before it
reaches stdout/stderr/JSON.

Output modes:

* table (default): ``FAMILY ENGINE MODE PINNED LATEST STATUS ASSET MATCH``.
* ``--json``: a machine-readable JSON array with pinned vs latest tag,
  commit SHA, and per-variant candidate asset URL + resolved SHA-256.
* ``--exit-code``: exit 0 when every checked family is ``up-to-date``,
  2 when any update is available, 1 on any network/parse error (ideal for
  automated CI/cron drift checks).

Python 3 stdlib only (``tomllib``, ``urllib.request``, ``json``, ``re``,
``subprocess`` with explicit argv — zero external pip dependencies). The
tool is read-only: it never downloads release binaries and never writes to
the filesystem.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

API_BASE = "https://api.github.com"
RELEASES_PAGE_SIZE = 15
# Hosts that may EVER receive the GITHUB_TOKEN bearer header (nothing else:
# redirect targets, CDNs and foreign hosts never see it).
TOKEN_HOSTS = frozenset({"api.github.com", "github.com"})
USER_AGENT = "llm-manager-check-upstream"
API_ACCEPT = "application/vnd.github+json"
REQUEST_TIMEOUT_SECONDS = 30
LS_REMOTE_TIMEOUT_SECONDS = 60
# JSON payloads are small (15 releases + assets); sidecar checksum files are
# tiny. Both caps keep a misbehaving host from exhausting memory.
MAX_JSON_BYTES = 8 * 1024 * 1024
SIDECAR_MAX_BYTES = 1 * 1024 * 1024

RE_COMMIT_SHA = re.compile(r"^[0-9a-f]{40}$")
RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
RE_GH_REPO_URL = re.compile(
    r"^https://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+?)(?:\.git)?/?$"
)
# Branch-tracking pins: upstream_version = "<branch>-<short-sha>" (e.g. the
# ik_llama.cpp source.toml records "main-d3d432da").
RE_BRANCH_PIN = re.compile(r"^(?P<branch>main|master)-(?P<short_sha>[0-9a-f]{7,40})$")
RE_API_DIGEST = re.compile(r"^sha256:(?P<hex>[0-9a-f]{64})$")
RE_SIDECAR_HEX = re.compile(r"^(?P<hex>[0-9a-f]{64})(?:\s|$)")

STATUS_UP_TO_DATE = "up-to-date"
STATUS_UPDATE_AVAILABLE = "update-available"
STATUS_ERROR = "error"

DIGEST_GITHUB_API = "github-api"
DIGEST_SHA256_ASSET = "sha256-asset"
DIGEST_DOWNLOAD_REQUIRED = "download-required"

# Placeholder for the pinned tag inside an asset-name template; NUL can never
# occur in a real asset filename.
TAG_PLACEHOLDER = "\x00TAG\x00"

# Names of companion checksum assets (checked in this order).
SUMS_ASSET_NAMES = ("SHA256SUMS.txt", "sha256sums.txt", "SHA256SUMS")


class CheckError(Exception):
    """Raised for recoverable per-family check failures (network/parse)."""


# --------------------------------------------------------------------------
# Secret hygiene
# --------------------------------------------------------------------------


def redact(text: str, token: str | None) -> str:
    """Remove the GITHUB_TOKEN value from any string before it is printed."""
    if token and token in text:
        return text.replace(token, "[REDACTED]")
    return text


# --------------------------------------------------------------------------
# HTTP transport (stdlib urllib only)
# --------------------------------------------------------------------------


class HttpTransport:
    """Live GitHub transport.

    Only the original HTTPS API request to a trusted GitHub host receives
    the optional token. Redirects and public sidecar/checksum downloads
    are unauthenticated.
    """

    def __init__(self, token: str | None = None, timeout: int = REQUEST_TIMEOUT_SECONDS):
        self.token = token or None
        self.timeout = timeout

    def json_headers(self, url: str) -> dict[str, str]:
        headers = {"User-Agent": USER_AGENT, "Accept": API_ACCEPT}
        parsed = urllib.parse.urlsplit(url)
        if (
            self.token and parsed.scheme == "https" and parsed.hostname in TOKEN_HOSTS
            and parsed.port in (None, 443) and parsed.username is None
        ):
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def get_json(self, url: str):
        headers = self.json_headers(url)
        auth = headers.pop("Authorization", None)
        request = urllib.request.Request(url, headers=headers)
        if auth:
            request.add_unredirected_header("Authorization", auth)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read(MAX_JSON_BYTES + 1)
        except urllib.error.HTTPError as exc:
            with exc:
                detail = redact(str(exc.reason or ""), self.token)
                raise CheckError(f"HTTP {exc.code} from {url}: {detail}") from None
        except urllib.error.URLError as exc:
            detail = redact(str(exc.reason), self.token)
            raise CheckError(f"network error contacting {url}: {detail}") from None
        if len(body) > MAX_JSON_BYTES:
            raise CheckError(f"response from {url} exceeds the {MAX_JSON_BYTES}-byte cap")
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CheckError(f"malformed JSON response from {url}: {exc}") from exc

    def get_text(self, url: str, max_bytes: int = SIDECAR_MAX_BYTES) -> str:
        # NOTE: deliberately NO Authorization header here — see the class doc.
        request = urllib.request.Request(
            url,
            headers={"User-Agent": USER_AGENT, "Accept": "application/octet-stream"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read(max_bytes + 1)
        except urllib.error.HTTPError as exc:
            with exc:
                raise CheckError(f"HTTP {exc.code} fetching {url}") from None
        except urllib.error.URLError as exc:
            detail = redact(str(exc.reason), self.token)
            raise CheckError(f"network error fetching {url}: {detail}") from None
        if len(body) > max_bytes:
            raise CheckError(f"{url} exceeds the {max_bytes}-byte sidecar cap")
        try:
            return body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CheckError(f"{url} is not valid UTF-8: {exc}") from exc


# --------------------------------------------------------------------------
# Recipe family loading (tomllib, read-only)
# --------------------------------------------------------------------------


def _load_toml(path: Path) -> dict:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except OSError as exc:
        raise CheckError(f"cannot read {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise CheckError(f"TOML parse error in {path}: {exc}") from exc


def _url_list(value) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item.strip()]


def load_family(family_dir: Path) -> dict:
    """Load one recipe family directory (source.toml + sibling variants)."""
    source_path = family_dir / "source.toml"
    source_doc = _load_toml(source_path)
    if not isinstance(source_doc, dict):
        raise CheckError(f"{source_path}: top level must be a table")
    source = source_doc.get("source")
    if not isinstance(source, dict):
        raise CheckError(f"{source_path}: missing [source] table")

    for key in ("repo", "commit", "upstream_version"):
        if not isinstance(source.get(key), str) or not source[key].strip():
            raise CheckError(f"{source_path}: [source].{key} must be a non-empty string")

    engine = source_doc.get("name")
    if not isinstance(engine, str) or not engine.strip():
        engine = family_dir.name

    variants: list[dict] = []
    for path in sorted(family_dir.glob("*.toml")):
        if path.name == "source.toml":
            continue
        doc = _load_toml(path)
        if not isinstance(doc, dict):
            raise CheckError(f"{path}: top level must be a table")
        mode = doc.get("mode")
        mode = mode if isinstance(mode, str) else None
        variant_name = doc.get("variant")
        if not isinstance(variant_name, str) or not variant_name.strip():
            variant_name = path.stem
        main_urls: list[str] = []
        companion_urls: list[str] = []
        prebuilt = doc.get("prebuilt")
        if mode == "prebuilt" and isinstance(prebuilt, dict):
            main_urls = _url_list(prebuilt.get("urls"))
            companions = prebuilt.get("companions")
            if isinstance(companions, list):
                for companion in companions:
                    if isinstance(companion, dict):
                        companion_urls.extend(_url_list(companion.get("urls")))
        variants.append(
            {
                "name": variant_name,
                "mode": mode,
                "main_urls": main_urls,
                "companion_urls": companion_urls,
            }
        )

    upstream_version = source["upstream_version"]
    tracking = "tag"
    branch = None
    branch_match = RE_BRANCH_PIN.match(upstream_version)
    if branch_match:
        tracking = "branch"
        branch = branch_match.group("branch")

    has_prebuilt = any(variant["mode"] == "prebuilt" for variant in variants)
    return {
        "dir": family_dir.name,
        "engine": engine,
        "repo": source["repo"],
        "commit": source["commit"],
        "upstream_version": upstream_version,
        "tracking": tracking,
        "branch": branch,
        "mode": "prebuilt" if has_prebuilt else "build",
        "variants": variants,
    }


def discover_families(recipes_dir: Path) -> list[Path]:
    """Every recipe family directory under recipes_dir (schema/ skipped)."""
    if not recipes_dir.is_dir():
        raise CheckError(f"recipes directory not found: {recipes_dir}")
    families = []
    for entry in sorted(recipes_dir.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name == "schema":
            continue
        if (entry / "source.toml").is_file():
            families.append(entry)
    return families


def parse_repo_url(repo_url: str) -> tuple[str, str]:
    """Parse GitHub ``owner``/``repo`` from a source.repo HTTPS URL."""
    match = RE_GH_REPO_URL.match(repo_url or "")
    if not match:
        raise CheckError(f"cannot parse GitHub owner/repo from source.repo: '{repo_url}'")
    return match.group("owner"), match.group("repo")


# --------------------------------------------------------------------------
# Asset template matching
# --------------------------------------------------------------------------


def _basename(url: str) -> str:
    return url.rsplit("/", 1)[-1]


def asset_template(name: str, pinned_tag: str) -> str:
    # stable-diffusion.cpp uses master-<build>-<sha> in the release
    # URL, but sd-master-<sha>-bin-... in the asset basename.
    match = re.fullmatch(r"master-\d+-([0-9a-f]+)", pinned_tag)
    if match and name.startswith(f"sd-master-{match[1]}-bin-"):
        return name.replace(f"master-{match[1]}", TAG_PLACEHOLDER, 1)
    return name.replace(pinned_tag, TAG_PLACEHOLDER, 1)


def build_asset_plan(family: dict) -> list[dict]:
    """Expected candidate assets: every prebuilt variant's main + companion
    asset filename templates (pinned tag replaced by a placeholder)."""
    plan: list[dict] = []
    pinned_tag = family["upstream_version"]
    for variant in family["variants"]:
        if variant["mode"] != "prebuilt":
            continue
        for role, urls in (("main", variant["main_urls"]), ("companion", variant["companion_urls"])):
            for url in urls:
                name = _basename(url)
                template = asset_template(name, pinned_tag)
                plan.append(
                    {"variant": variant["name"], "role": role, "url": url, "template": template}
                )
    return plan


def expected_name(plan_entry: dict, tag: str) -> str:
    template = plan_entry["template"]
    if template.startswith(f"sd-{TAG_PLACEHOLDER}-bin-"):
        tag = re.sub(r"^master-\d+-", "master-", tag)
    return template.replace(TAG_PLACEHOLDER, tag)


def _asset_names(release: dict) -> set[str]:
    assets = release.get("assets")
    if not isinstance(assets, list):
        raise CheckError(f"release '{release.get('tag_name')}' has no asset list")
    names = set()
    for asset in assets:
        if isinstance(asset, dict) and isinstance(asset.get("name"), str):
            names.add(asset["name"])
    return names


def pick_release(releases: list, plan: list[dict]) -> tuple[dict | None, list[dict] | None]:
    """Pick the newest usable release whose assets cover the plan.

    Drafts are always skipped. Selection is two-pass:

    1. STABLE pass: non-prerelease releases, newest first (the standard
       semantics for upstreams that publish proper stable releases).
    2. PRERELEASE fallback: when NO stable release qualifies (with a plan,
       when none matches; without, when none exists), prereleases are
       considered newest-first. This is required by upstream reality:
       ggml-org/llama.cpp's release workflow marks EVERY bXXXX binary
       release ``prerelease = true`` — those ARE the de-facto stable
       releases the recipes pin, so a literal "skip prereleases" rule would
       wrongly error on exactly the families the checker exists to watch.

    With a non-empty plan (a family with ``mode = "prebuilt"`` variants) the
    release must carry EVERY expected asset filename for its own tag — empty
    semver-only releases with 0 Linux assets (e.g. llama.cpp ``v1.2.0``) are
    skipped automatically. Without a plan (a from-source family) the newest
    usable release is returned.
    """
    usable = [release for release in releases if isinstance(release, dict) and not release.get("draft")]
    # Defensive: the API returns releases newest-first; sort explicitly by
    # created_at so the pick is deterministic regardless of payload order.
    usable.sort(key=lambda release: str(release.get("created_at") or ""), reverse=True)
    for want_prerelease in (False, True):
        candidates = [
            release for release in usable
            if bool(release.get("prerelease")) == want_prerelease
        ]
        if not plan:
            if candidates:
                return candidates[0], None
            continue
        for release in candidates:
            tag = release.get("tag_name")
            if not isinstance(tag, str) or not tag:
                continue
            names = _asset_names(release)
            expected = [
                dict(entry, name=expected_name(entry, tag))
                for entry in plan
            ]
            if all(entry["name"] in names for entry in expected):
                return release, expected
    return None, None


# --------------------------------------------------------------------------
# Commit SHA resolution (GitHub API first, git ls-remote fallback)
# --------------------------------------------------------------------------


def git_ls_remote(repo_url: str, refs: list[str]) -> str:
    """``git ls-remote <repo_url> <refs...>`` with explicit argv (no shell)."""
    argv = ["git", "ls-remote", repo_url, *refs]
    env = dict(os.environ)
    # Never hang on a credential prompt (public upstreams need no auth).
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=LS_REMOTE_TIMEOUT_SECONDS,
            stdin=subprocess.DEVNULL,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CheckError(f"git ls-remote could not run: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip()[:300]
        raise CheckError(f"git ls-remote exited {proc.returncode}: {detail}")
    return proc.stdout or ""


def resolve_tag_commit(
    transport, owner: str, repo: str, tag: str, repo_url: str
) -> str:
    """Resolve the 40-char commit SHA for a tag.

    The GitHub API ``/git/ref/tags/<tag>`` endpoint resolves lightweight tags
    directly to the commit; annotated tags (object type "tag") are peeled
    cleanly through ``/git/tags/<tag-object-sha>``. Any API failure falls
    back to ``git ls-remote`` (which reports the peeled ``^{}`` commit for
    annotated tags).
    """
    quoted = urllib.parse.quote(tag, safe="")
    try:
        ref = transport.get_json(f"{API_BASE}/repos/{owner}/{repo}/git/ref/tags/{quoted}")
        if not isinstance(ref, dict):
            raise CheckError(f"ref payload for tag '{tag}' is not an object")
        obj = ref.get("object")
        if not isinstance(obj, dict):
            raise CheckError(f"ref payload for tag '{tag}' has no object")
        obj_sha = obj.get("sha")
        obj_type = obj.get("type")
        if obj_type == "commit" and isinstance(obj_sha, str) and RE_COMMIT_SHA.match(obj_sha):
            return obj_sha
        if obj_type == "tag" and isinstance(obj_sha, str) and RE_COMMIT_SHA.match(obj_sha):
            tag_obj = transport.get_json(f"{API_BASE}/repos/{owner}/{repo}/git/tags/{obj_sha}")
            if not isinstance(tag_obj, dict):
                raise CheckError(f"tag object payload for '{tag}' is not an object")
            inner = tag_obj.get("object")
            commit_sha = inner.get("sha") if isinstance(inner, dict) else None
            if isinstance(commit_sha, str) and RE_COMMIT_SHA.match(commit_sha):
                return commit_sha
        raise CheckError(f"unexpected ref payload for tag '{tag}'")
    except (CheckError, OSError) as api_error:
        # Fallback: git ls-remote reports the peeled commit for annotated
        # tags (refs/tags/<tag>^{}) and the commit directly for lightweight
        # tags.
        try:
            output = git_ls_remote(repo_url, [f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}"])
        except CheckError:
            raise api_error from None
        peeled = None
        direct = None
        for line in output.splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue
            sha, ref_name = parts
            if ref_name == f"refs/tags/{tag}^{{}}" and RE_COMMIT_SHA.match(sha):
                peeled = sha
            elif ref_name == f"refs/tags/{tag}" and RE_COMMIT_SHA.match(sha):
                direct = sha
        resolved = peeled or direct
        if resolved:
            return resolved
        raise api_error from None


def resolve_branch_head(transport, owner: str, repo: str, branch: str, repo_url: str) -> str:
    """Resolve the HEAD commit SHA of a branch (API first, ls-remote fallback)."""
    quoted = urllib.parse.quote(branch, safe="")
    try:
        commits = transport.get_json(
            f"{API_BASE}/repos/{owner}/{repo}/commits/{quoted}?per_page=1"
        )
        # GitHub's /repos/{owner}/{repo}/commits/{ref} returns a single commit
        # dict; older fixtures/wrappers may return a single-element list.
        if isinstance(commits, dict):
            sha = commits.get("sha")
            if isinstance(sha, str) and RE_COMMIT_SHA.match(sha):
                return sha
        elif isinstance(commits, list) and commits and isinstance(commits[0], dict):
            sha = commits[0].get("sha")
            if isinstance(sha, str) and RE_COMMIT_SHA.match(sha):
                return sha
        raise CheckError(f"no commit returned for branch '{branch}'")
    except (CheckError, OSError) as api_error:
        try:
            output = git_ls_remote(repo_url, [f"refs/heads/{branch}"])
        except CheckError:
            raise api_error from None
        for line in output.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == f"refs/heads/{branch}" and RE_COMMIT_SHA.match(parts[0]):
                return parts[0]
        raise api_error from None


# --------------------------------------------------------------------------
# Digest extraction (never downloads the release binaries themselves)
# --------------------------------------------------------------------------


def _assets_by_name(release: dict) -> dict[str, dict]:
    assets_by_name: dict[str, dict] = {}
    for asset in release.get("assets") or []:
        if isinstance(asset, dict) and isinstance(asset.get("name"), str):
            assets_by_name[asset["name"]] = asset
    return assets_by_name


def resolve_asset_digest(
    asset: dict,
    assets_by_name: dict,
    transport,
    sums_cache: dict[str, str | None] | None = None,
) -> tuple[str | None, str]:
    """Return (sha256 | None, digest_source) for one candidate asset.

    Priority: the GitHub API asset ``digest`` field (``sha256:...``), then a
    ``<asset>.sha256`` sidecar release asset, then a ``SHA256SUMS.txt``-style
    checksum asset. Sidecar fetches are best-effort and unauthenticated.
    """
    digest = asset.get("digest")
    if isinstance(digest, str):
        match = RE_API_DIGEST.match(digest)
        if match:
            return match.group("hex"), DIGEST_GITHUB_API

    sidecar = assets_by_name.get(asset["name"] + ".sha256")
    if sidecar is not None and isinstance(sidecar.get("url"), str):
        try:
            text = transport.get_text(sidecar["url"])
        except (CheckError, OSError):
            text = None
        if text:
            match = RE_SIDECAR_HEX.match(text.strip())
            if match:
                return match.group("hex"), DIGEST_SHA256_ASSET

    for sums_name in SUMS_ASSET_NAMES:
        sums = assets_by_name.get(sums_name)
        if sums is None or not isinstance(sums.get("url"), str):
            continue
        sums_url = sums["url"]
        if sums_cache is not None and sums_url in sums_cache:
            text = sums_cache[sums_url]
        else:
            try:
                text = transport.get_text(sums_url)
            except (CheckError, OSError):
                text = None
            if sums_cache is not None:
                sums_cache[sums_url] = text
        if not text:
            continue
        for line in text.splitlines():
            parts = line.split()
            if len(parts) >= 2 and RE_SHA256.match(parts[0]) and parts[-1].lstrip("*") == asset["name"]:
                return parts[0], DIGEST_SHA256_ASSET

    return None, DIGEST_DOWNLOAD_REQUIRED


def build_variant_records(
    release: dict, expected: list[dict], transport
) -> list[dict]:
    """Per-variant candidate asset records with resolved digests.

    Returns one record per prebuilt variant (in plan order):
    ``{"variant", "mode", "assets": [...]}`` — the same shape the from-source
    summary uses, so ``result["variants"]`` is uniform across families.
    """
    assets_by_name = _assets_by_name(release)
    sums_cache: dict[str, str | None] = {}
    grouped: dict[str, list[dict]] = {}
    order: list[str] = []
    for entry in expected:
        variant = entry["variant"]
        if variant not in grouped:
            grouped[variant] = []
            order.append(variant)
        name = entry["name"]
        asset = assets_by_name.get(name)
        record = {
            "variant": variant,
            "role": entry["role"],
            "name": name,
            "url": None,
            "size": None,
            "sha256": None,
            "digest_source": DIGEST_DOWNLOAD_REQUIRED,
        }
        if asset is not None:
            browser_url = asset.get("browser_download_url")
            record["url"] = browser_url if isinstance(browser_url, str) else entry["url"]
            size = asset.get("size")
            record["size"] = size if isinstance(size, int) else None
            sha256, digest_source = resolve_asset_digest(
                asset, assets_by_name, transport, sums_cache=sums_cache
            )
            record["sha256"] = sha256
            record["digest_source"] = digest_source
        grouped[variant].append(record)
    return [
        {"variant": variant, "mode": "prebuilt", "assets": grouped[variant]}
        for variant in order
    ]


def build_source_variant_summary(family: dict) -> list[dict]:
    """From-source family: list the variants (names/modes) without assets."""
    return [
        {"variant": variant["name"], "mode": variant["mode"], "assets": []}
        for variant in family["variants"]
    ]


# --------------------------------------------------------------------------
# Per-family check
# --------------------------------------------------------------------------


def _empty_result(family_dir: Path) -> dict:
    return {
        "family": family_dir.name,
        "engine": None,
        "mode": None,
        "repo": None,
        "tracking": None,
        "pinned": None,
        "latest": None,
        "status": STATUS_ERROR,
        "error": None,
        "asset_match": None,
        "variants": [],
    }


def check_family(family_dir: Path, transport, token: str | None) -> dict:
    """Check one family against upstream; never raises (errors are recorded)."""
    result = _empty_result(family_dir)
    try:
        family = load_family(family_dir)
        result["engine"] = family["engine"]
        result["mode"] = family["mode"]
        result["tracking"] = family["tracking"]
        result["pinned"] = {
            "version": family["upstream_version"],
            "commit": family["commit"],
        }
        owner, repo = parse_repo_url(family["repo"])
        result["repo"] = f"{owner}/{repo}"

        if family["tracking"] == "branch":
            head = resolve_branch_head(
                transport, owner, repo, family["branch"], family["repo"]
            )
            result["latest"] = {
                "version": f"{family['branch']}-{head[:8]}",
                "commit": head,
                "published_at": None,
            }
            result["status"] = (
                STATUS_UP_TO_DATE if head == family["commit"] else STATUS_UPDATE_AVAILABLE
            )
            result["variants"] = build_source_variant_summary(family)
            return result

        releases = transport.get_json(
            f"{API_BASE}/repos/{owner}/{repo}/releases?per_page={RELEASES_PAGE_SIZE}"
        )
        if not isinstance(releases, list):
            raise CheckError("GitHub releases API returned an unexpected payload (expected an array)")

        plan = build_asset_plan(family)
        release, expected = pick_release(releases, plan)
        if release is None:
            if plan:
                raise CheckError(
                    "no release among the latest "
                    f"{RELEASES_PAGE_SIZE} carries the complete pinned Linux "
                    "asset set for this family's variants"
                )
            raise CheckError(
                "no usable release found among the latest "
                f"{RELEASES_PAGE_SIZE} (drafts skipped)"
            )

        tag = release.get("tag_name")
        if not isinstance(tag, str) or not tag:
            raise CheckError("candidate release has no tag_name")
        commit = resolve_tag_commit(transport, owner, repo, tag, family["repo"])
        result["latest"] = {
            "version": tag,
            "commit": commit,
            "published_at": release.get("published_at"),
        }
        result["status"] = (
            STATUS_UP_TO_DATE
            if tag == family["upstream_version"] and commit == family["commit"]
            else STATUS_UPDATE_AVAILABLE
        )
        if plan:
            result["asset_match"] = {"matched": len(expected), "total": len(plan)}
            result["variants"] = build_variant_records(release, expected, transport)
        else:
            result["variants"] = build_source_variant_summary(family)
    except Exception as exc:  # noqa: BLE001 — a broken family must not abort the run
        result["status"] = STATUS_ERROR
        message = str(exc) or type(exc).__name__
        result["error"] = redact(message, token)
    return result


def run_checks(
    recipes_dir: Path,
    family: str | None = None,
    transport=None,
    token: str | None = None,
) -> list[dict]:
    """Run the drift check for every (filtered) family; returns result records."""
    if transport is None:
        transport = HttpTransport(token=token)
    families = discover_families(recipes_dir)
    if family is not None:
        families = [entry for entry in families if entry.name == family]
        if not families:
            raise CheckError(f"unknown recipe family '{family}' under {recipes_dir}")
    return [check_family(entry, transport, token) for entry in families]


# --------------------------------------------------------------------------
# Rendering + CLI
# --------------------------------------------------------------------------


def render_table(results: list[dict]) -> str:
    headers = ("FAMILY", "ENGINE", "MODE", "PINNED", "LATEST", "STATUS", "ASSET MATCH")
    rows = [headers]
    for result in results:
        pinned = (result.get("pinned") or {}).get("version") or "-"
        latest = (result.get("latest") or {}).get("version") or "-"
        asset_match = result.get("asset_match")
        if asset_match:
            asset_cell = f"{asset_match['matched']}/{asset_match['total']} matched"
        elif result.get("tracking") == "branch":
            asset_cell = "branch-head"
        else:
            asset_cell = "n/a"
        rows.append(
            (
                result["family"],
                result.get("engine") or "-",
                result.get("mode") or "-",
                pinned,
                latest,
                result["status"],
                asset_cell,
            )
        )
    widths = [max(len(row[index]) for row in rows) for index in range(len(headers))]
    lines = []
    for row in rows:
        lines.append("  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row)).rstrip())
    return "\n".join(lines)


def render_summary(results: list[dict]) -> str:
    up = sum(1 for result in results if result["status"] == STATUS_UP_TO_DATE)
    behind = sum(1 for result in results if result["status"] == STATUS_UPDATE_AVAILABLE)
    errors = sum(1 for result in results if result["status"] == STATUS_ERROR)
    return (
        f"{len(results)} families checked: {up} up-to-date, "
        f"{behind} update-available, {errors} error"
    )


def exit_code_for(results: list[dict], use_exit_code: bool) -> int:
    """0 = all up-to-date, 2 = update available, 1 = any error (with --exit-code)."""
    if not use_exit_code:
        return 0
    statuses = {result["status"] for result in results}
    if STATUS_ERROR in statuses:
        return 1
    if STATUS_UPDATE_AVAILABLE in statuses:
        return 2
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check-upstream-releases",
        description=(
            "Compare every recipe family's pinned tag/commit (and prebuilt "
            "asset pins) against the latest upstream GitHub releases."
        ),
    )
    parser.add_argument(
        "--recipes-dir",
        default=str(REPO_ROOT / "recipes"),
        help="recipe directory to scan (default: <repo>/recipes)",
    )
    parser.add_argument(
        "--family",
        default=None,
        help="check only this recipe family directory (e.g. llama.cpp-prebuilt)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print a machine-readable JSON array instead of the table",
    )
    parser.add_argument(
        "--exit-code",
        action="store_true",
        help=(
            "exit 0 when all checked families are up-to-date, 2 when any "
            "update is available, 1 on network/parse error (CI/cron drift gate)"
        ),
    )
    return parser


def main(argv: list[str] | None = None, transport=None) -> int:
    args = build_arg_parser().parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN") or None
    try:
        results = run_checks(
            Path(args.recipes_dir),
            family=args.family,
            transport=transport,
            token=token,
        )
    except CheckError as exc:
        sys.stderr.write(f"error: {redact(str(exc), token)}\n")
        return 2

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        print(render_table(results))
        print(render_summary(results))
        for result in results:
            if result["status"] == STATUS_ERROR:
                sys.stderr.write(f"error: {result['family']}: {result['error']}\n")
    return exit_code_for(results, args.exit_code)


if __name__ == "__main__":
    sys.exit(main())
