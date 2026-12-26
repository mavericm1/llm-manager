#!/usr/bin/env python3
"""Hermetic offline tests for the upstream release drift checker.

Runnable via:
    nix develop --command python3 -m unittest discover -s build/tests -v

The suite is fully offline and hermetic: every "upstream" is a mocked
GitHub API JSON fixture served by a ``FakeTransport`` injected into
``build/release/check_upstream.py`` — no network access, no real recipes
touched, no subprocesses spawned (the ``git ls-remote`` fallback paths are
exercised with a patched ``subprocess.run``).

Coverage (per the workstream brief):

1. ``llama.cpp-prebuilt``: the empty semver-only ``v1.2.0`` release (0
   assets) is skipped, draft/prerelease releases are skipped, and ``b13500``
   is picked with matching cpu/vulkan/cuda12 + cudart companion assets;
   SHA-256 digests are extracted from the GitHub API ``digest`` field.
2. ``llamAmpere``: the ``.sha256`` sidecar asset is parsed cleanly for
   ``llamampere-v0.9.2-linux-x86_64-cuda12-server.tar``; an ANNOTATED tag
   is peeled cleanly to its commit SHA.
3. ``mistral.rs``: ``mistralrs-cpu-...tar.gz`` and
   ``mistralrs-cuda128-sm86-...tar.gz`` are matched (unrelated assets
   ignored).
4. ``ik_llama.cpp``: branch-head (``main-<sha>``) drift is detected cleanly.
5. ``--exit-code``: 0 when up-to-date, 2 when an update is available,
   1 on an API error; without the flag the exit code stays 0.
6. ``GITHUB_TOKEN`` is NEVER leaked in stdout/stderr/JSON output even on
   HTTP errors, and the bearer header is attached ONLY to
   api.github.com / github.com requests.
7. ``SHA256SUMS.txt`` fallback, ``download-required`` degradation,
   ``git ls-remote`` fallbacks (tag + branch), repo URL parsing, family
   discovery (``schema/`` skipped), table rendering and the JSON surface.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import shutil
import sys
import tempfile
import traceback
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "build" / "release"))

import check_upstream  # noqa: E402  (path set up above)

# --------------------------------------------------------------------------
# Fixture constants (all fake, but schema-valid: 40-hex commits, 64-hex digests)
# --------------------------------------------------------------------------

TOKEN = "ghp_UNITTEST_NEVER_LEAK_1234567890abcdef"

LLAMA_OWNER, LLAMA_REPO = "ggml-org", "llama.cpp"
AMPERE_OWNER, AMPERE_REPO = "JakeATX", "llamAmpere"
MISTRAL_OWNER, MISTRAL_REPO = "EricLBuehler", "mistral.rs"
IK_OWNER, IK_REPO = "ikawrakow", "ik_llama.cpp"

LLAMA_B13465_SHA = "42d85ab2dbb15e92b62028d8a2857da30c64ce54"
LLAMA_B13500_SHA = "9f8e7d6c5b4a39281706f5e4d3c2b1a091827364"
LLAMA_B13449_SHA = "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e"

AMPERE_V0911_SHA = "18045cace8db0375cf79ba964064b924ecda79f1"
AMPERE_V092_SHA = "abcdef0123456789abcdef0123456789abcdef01"
AMPERE_TAG_OBJECT_SHA = "8937a3d08327b98457b0ad811fd53395249bf135"

MISTRAL_V095_SHA = "0123456789abcdef0123456789abcdef01234567"
MISTRAL_V096_SHA = "fedcba9876543210fedcba9876543210fedcba98"

IK_PINNED_SHA = "d3d432da88ac67a9a16b1d7be8ed7da0b85e319b"
IK_HEAD_SHA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

DIGEST_PLACEHOLDER = "0" * 64
LLAMA_DIGEST_CPU = "1" * 64
LLAMA_DIGEST_VULKAN = "2" * 64
LLAMA_DIGEST_CUDA = "3" * 64
LLAMA_DIGEST_CUDART = "4" * 64
AMPERE_SIDECAR_HEX = "5" * 64
MISTRAL_DIGEST_CPU = "6" * 64
MISTRAL_DIGEST_CUDA = "7" * 64
SUMS_MATCH_HEX = "8" * 64
SUMS_OTHER_HEX = "9" * 64


# --------------------------------------------------------------------------
# Fake transport + fixture builders (fully offline)
# --------------------------------------------------------------------------


class FakeTransport:
    """Offline stand-in for HttpTransport: exact-URL fixture routing."""

    def __init__(self, json_routes=None, text_routes=None):
        self.json_routes = dict(json_routes or {})
        self.text_routes = dict(text_routes or {})
        self.json_calls: list[str] = []
        self.text_calls: list[str] = []

    def get_json(self, url):
        self.json_calls.append(url)
        if url not in self.json_routes:
            raise check_upstream.CheckError(f"FakeTransport: no JSON fixture for {url}")
        value = self.json_routes[url]
        if isinstance(value, Exception):
            raise value
        return copy.deepcopy(value)

    def get_text(self, url, max_bytes=check_upstream.SIDECAR_MAX_BYTES):
        self.text_calls.append(url)
        if url not in self.text_routes:
            raise check_upstream.CheckError(f"FakeTransport: no text fixture for {url}")
        value = self.text_routes[url]
        if isinstance(value, Exception):
            raise value
        return value


def releases_url(owner: str, repo: str) -> str:
    return f"https://api.github.com/repos/{owner}/{repo}/releases?per_page=15"


def ref_url(owner: str, repo: str, tag: str) -> str:
    return f"https://api.github.com/repos/{owner}/{repo}/git/ref/tags/{tag}"


def tag_object_url(owner: str, repo: str, sha: str) -> str:
    return f"https://api.github.com/repos/{owner}/{repo}/git/tags/{sha}"


def commits_url(owner: str, repo: str, branch: str) -> str:
    return f"https://api.github.com/repos/{owner}/{repo}/commits/{branch}?per_page=1"


def api_asset(owner: str, repo: str, asset_id: int, name: str, digest: str | None = None) -> dict:
    asset = {
        "id": asset_id,
        "name": name,
        "size": 4096,
        "url": f"https://api.github.com/repos/{owner}/{repo}/releases/assets/{asset_id}",
        "browser_download_url": (
            f"https://github.com/{owner}/{repo}/releases/download/fixture/{name}"
        ),
    }
    if digest is not None:
        asset["digest"] = f"sha256:{digest}"
    return asset


def api_release(tag: str, assets: list[dict], created_at: str, *,
                draft: bool = False, prerelease: bool = False) -> dict:
    return {
        "tag_name": tag,
        "draft": draft,
        "prerelease": prerelease,
        "created_at": created_at,
        "published_at": created_at,
        "assets": assets,
    }


def make_family(root: Path, name: str, *, engine: str, repo: str, commit: str,
                upstream_version: str, prebuilt_variants=None,
                build_variants=None) -> Path:
    """Write a minimal-but-real recipe family directory under root."""
    family_dir = root / name
    if family_dir.exists():
        shutil.rmtree(family_dir)
    family_dir.mkdir(parents=True)
    (family_dir / "source.toml").write_text(
        "schema = 1\n"
        f'name = "{engine}"\n'
        "\n"
        "[source]\n"
        f'repo = "{repo}"\n'
        f'commit = "{commit}"\n'
        f'upstream_version = "{upstream_version}"\n'
        "submodules = []\n"
        "dep = []\n",
        encoding="utf-8",
    )
    # prebuilt_variants: list of (variant, [main urls], [[companion url list], ...])
    for variant, urls, companions in prebuilt_variants or []:
        lines = [
            "revision = 1",
            f'variant = "{variant}"',
            'mode = "prebuilt"',
            "patches = []",
            "",
            "[prebuilt]",
            "urls = [",
        ]
        lines.extend(f'  "{url}",' for url in urls)
        lines.append("]")
        lines.append(f'sha256 = "{DIGEST_PLACEHOLDER}"')
        lines.append('archive_format = "tar.gz"')
        lines.append('executable_path = "llama-server"')
        for companion_urls in companions:
            lines.append("")
            lines.append("[[prebuilt.companions]]")
            lines.append("urls = [")
            lines.extend(f'  "{url}",' for url in companion_urls)
            lines.append("]")
            lines.append(f'sha256 = "{DIGEST_PLACEHOLDER}"')
            lines.append('archive_format = "tar.gz"')
        (family_dir / f"{variant}.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for variant in build_variants or []:
        (family_dir / f"{variant}.toml").write_text(
            "revision = 1\n"
            f'variant = "{variant}"\n'
            'mode = "build"\n'
            "patches = []\n",
            encoding="utf-8",
        )
    return family_dir


def make_llama_prebuilt_family(root: Path, *, pinned_tag: str, pinned_sha: str) -> Path:
    base = f"https://github.com/{LLAMA_OWNER}/{LLAMA_REPO}/releases/download/{pinned_tag}"
    return make_family(
        root,
        "llama.cpp-prebuilt",
        engine="llama.cpp",
        repo=f"https://github.com/{LLAMA_OWNER}/{LLAMA_REPO}.git",
        commit=pinned_sha,
        upstream_version=pinned_tag,
        prebuilt_variants=[
            ("prebuilt-cpu", [f"{base}/llama-{pinned_tag}-bin-ubuntu-x64.tar.gz"], []),
            ("prebuilt-vulkan", [f"{base}/llama-{pinned_tag}-bin-ubuntu-vulkan-x64.tar.gz"], []),
            (
                "prebuilt-cuda12",
                [f"{base}/llama-{pinned_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"],
                [[f"{base}/cudart-llama-{pinned_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"]],
            ),
        ],
    )


def llama_b13500_assets() -> list[dict]:
    return [
        api_asset(LLAMA_OWNER, LLAMA_REPO, 1, "llama-b13500-bin-ubuntu-x64.tar.gz", LLAMA_DIGEST_CPU),
        api_asset(LLAMA_OWNER, LLAMA_REPO, 2, "llama-b13500-bin-ubuntu-vulkan-x64.tar.gz", LLAMA_DIGEST_VULKAN),
        api_asset(LLAMA_OWNER, LLAMA_REPO, 3, "llama-b13500-bin-ubuntu-cuda-12.8-x64.tar.gz", LLAMA_DIGEST_CUDA),
        api_asset(LLAMA_OWNER, LLAMA_REPO, 4, "cudart-llama-b13500-bin-ubuntu-cuda-12.8-x64.tar.gz", LLAMA_DIGEST_CUDART),
    ]


def llama_releases_fixture() -> list[dict]:
    """Newest-first: draft b13501, rc prerelease, empty v1.2.0, then b13500."""
    return [
        api_release("b13501", llama_b13500_assets(), "2026-12-17T00:00:00Z", draft=True),
        api_release("v1.3.0-rc1", llama_b13500_assets(), "2026-12-17T00:00:00Z", prerelease=True),
        api_release("v1.2.0", [], "2026-12-17T00:00:00Z"),
        api_release("b13500", llama_b13500_assets(), "2026-12-16T00:00:00Z"),
        api_release(
            "b13465",
            [
                api_asset(LLAMA_OWNER, LLAMA_REPO, 11, "llama-b13465-bin-ubuntu-x64.tar.gz"),
                api_asset(LLAMA_OWNER, LLAMA_REPO, 12, "llama-b13500-bin-ubuntu-vulkan-x64.tar.gz"),
            ],
            "2026-12-10T00:00:00Z",
        ),
    ]


def llama_transport(*, pinned_tag: str = "b13465", latest_tag: str = "b13500",
                    latest_sha: str = LLAMA_B13500_SHA) -> FakeTransport:
    return FakeTransport(
        json_routes={
            releases_url(LLAMA_OWNER, LLAMA_REPO): llama_releases_fixture(),
            ref_url(LLAMA_OWNER, LLAMA_REPO, latest_tag): {
                "object": {"type": "commit", "sha": latest_sha},
            },
        }
    )


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


class RepoParsingTest(unittest.TestCase):
    def test_parses_git_suffix(self):
        self.assertEqual(
            check_upstream.parse_repo_url("https://github.com/ggml-org/llama.cpp.git"),
            ("ggml-org", "llama.cpp"),
        )

    def test_parses_without_git_suffix(self):
        self.assertEqual(
            check_upstream.parse_repo_url("https://github.com/EricLBuehler/mistral.rs"),
            ("EricLBuehler", "mistral.rs"),
        )

    def test_parses_trailing_slash(self):
        self.assertEqual(
            check_upstream.parse_repo_url("https://github.com/JakeATX/llamAmpere.git/"),
            ("JakeATX", "llamAmpere"),
        )

    def test_rejects_foreign_hosts(self):
        for bad in (
            "https://gitlab.com/x/y.git",
            "https://github.com/onlyonepart",
            "not-a-url",
            "",
            None,
        ):
            with self.subTest(repo=bad):
                with self.assertRaises(check_upstream.CheckError):
                    check_upstream.parse_repo_url(bad)


class FamilyDiscoveryTest(unittest.TestCase):
    def test_discovers_families_and_skips_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_family(root, "alpha", engine="alpha", repo="https://github.com/o/alpha.git",
                        commit="a" * 40, upstream_version="v1.0.0")
            make_family(root, "beta", engine="beta", repo="https://github.com/o/beta.git",
                        commit="b" * 40, upstream_version="v2.0.0")
            # schema/ must be skipped even if it somehow carried a source.toml
            schema_dir = root / "schema" / "v1"
            schema_dir.mkdir(parents=True)
            (schema_dir / "validate-recipe.py").write_text("# fixture\n", encoding="utf-8")
            (root / "schema" / "source.toml").write_text("schema = 1\n", encoding="utf-8")
            # A directory without source.toml is not a family.
            (root / "notafamily").mkdir()
            (root / "stray.txt").write_text("x", encoding="utf-8")

            families = check_upstream.discover_families(root)
            self.assertEqual([entry.name for entry in families], ["alpha", "beta"])

    def test_missing_recipes_dir_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(check_upstream.CheckError):
                check_upstream.discover_families(Path(tmp) / "nope")


class LlamaCppPrebuiltTest(unittest.TestCase):
    """llama.cpp-prebuilt: skip empty v1.2.0, pick b13500, API digests."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        make_llama_prebuilt_family(self.root, pinned_tag="b13465", pinned_sha=LLAMA_B13465_SHA)
        self.transport = llama_transport()

    def test_picks_b13500_skipping_empty_and_draft_releases(self):
        results = check_upstream.run_checks(self.root, transport=self.transport, token=TOKEN)
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertEqual(result["status"], check_upstream.STATUS_UPDATE_AVAILABLE)
        self.assertEqual(result["latest"]["version"], "b13500")
        self.assertEqual(result["latest"]["commit"], LLAMA_B13500_SHA)
        self.assertEqual(result["pinned"], {"version": "b13465", "commit": LLAMA_B13465_SHA})
        # The releases endpoint was queried with the pinned page size.
        self.assertIn(releases_url(LLAMA_OWNER, LLAMA_REPO), self.transport.json_calls)

    def test_asset_match_is_complete_set(self):
        results = check_upstream.run_checks(self.root, transport=self.transport, token=TOKEN)
        self.assertEqual(results[0]["asset_match"], {"matched": 4, "total": 4})

    def test_digests_come_from_github_api_digest_field(self):
        results = check_upstream.run_checks(self.root, transport=self.transport, token=TOKEN)
        variants = {record["variant"]: record for record in results[0]["variants"]}
        self.assertEqual(sorted(variants), ["prebuilt-cpu", "prebuilt-cuda12", "prebuilt-vulkan"])
        cpu = variants["prebuilt-cpu"]["assets"]
        self.assertEqual(len(cpu), 1)
        self.assertEqual(cpu[0]["name"], "llama-b13500-bin-ubuntu-x64.tar.gz")
        self.assertEqual(cpu[0]["sha256"], LLAMA_DIGEST_CPU)
        self.assertEqual(cpu[0]["digest_source"], check_upstream.DIGEST_GITHUB_API)
        self.assertTrue(cpu[0]["url"].endswith("llama-b13500-bin-ubuntu-x64.tar.gz"))
        cuda = variants["prebuilt-cuda12"]["assets"]
        self.assertEqual([record["role"] for record in cuda], ["main", "companion"])
        self.assertEqual(cuda[0]["sha256"], LLAMA_DIGEST_CUDA)
        self.assertEqual(cuda[1]["name"], "cudart-llama-b13500-bin-ubuntu-cuda-12.8-x64.tar.gz")
        self.assertEqual(cuda[1]["sha256"], LLAMA_DIGEST_CUDART)
        self.assertEqual(cuda[1]["digest_source"], check_upstream.DIGEST_GITHUB_API)
        # No sidecar/checksum downloads were needed.
        self.assertEqual(self.transport.text_calls, [])

    def test_up_to_date_when_pin_matches_latest(self):
        make_llama_prebuilt_family(self.root, pinned_tag="b13500", pinned_sha=LLAMA_B13500_SHA)
        transport = llama_transport(pinned_tag="b13500")
        results = check_upstream.run_checks(self.root, transport=transport, token=TOKEN)
        self.assertEqual(results[0]["status"], check_upstream.STATUS_UP_TO_DATE)
        self.assertEqual(results[0]["latest"]["version"], "b13500")

    def test_table_renders_asset_match_column(self):
        results = check_upstream.run_checks(self.root, transport=self.transport, token=TOKEN)
        table = check_upstream.render_table(results)
        self.assertIn("FAMILY", table)
        self.assertIn("ASSET MATCH", table)
        self.assertIn("4/4 matched", table)
        self.assertIn("update-available", table)

    def test_prerelease_only_upstream_falls_back_to_prereleases(self):
        """ggml-org/llama.cpp marks EVERY bXXXX release prerelease = true
        (live API reality, 2026-12-18): those ARE the de-facto stable
        releases. The checker must fall back to prereleases when no stable
        release qualifies — still skipping drafts and empty-asset releases."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_llama_prebuilt_family(root, pinned_tag="b13465", pinned_sha=LLAMA_B13465_SHA)
            transport = FakeTransport(
                json_routes={
                    releases_url(LLAMA_OWNER, LLAMA_REPO): [
                        api_release("b13468", [], "2026-12-18T00:00:00Z", prerelease=True),
                        api_release("b13501", llama_b13500_assets(), "2026-12-17T00:00:00Z",
                                    draft=True),
                        api_release("b13500", llama_b13500_assets(), "2026-12-16T00:00:00Z",
                                    prerelease=True),
                        api_release("b13465", llama_b13500_assets(), "2026-12-10T00:00:00Z",
                                    prerelease=True),
                    ],
                    ref_url(LLAMA_OWNER, LLAMA_REPO, "b13500"): {
                        "object": {"type": "commit", "sha": LLAMA_B13500_SHA},
                    },
                }
            )
            results = check_upstream.run_checks(root, transport=transport, token=TOKEN)
            result = results[0]
            self.assertEqual(result["status"], check_upstream.STATUS_UPDATE_AVAILABLE)
            self.assertEqual(result["latest"]["version"], "b13500")
            self.assertEqual(result["asset_match"], {"matched": 4, "total": 4})

    def test_stable_release_preferred_over_newer_prerelease(self):
        """When a stable release qualifies, a newer prerelease never wins."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_llama_prebuilt_family(root, pinned_tag="b13465", pinned_sha=LLAMA_B13465_SHA)
            transport = FakeTransport(
                json_routes={
                    releases_url(LLAMA_OWNER, LLAMA_REPO): [
                        api_release("b13600", llama_b13500_assets(), "2026-12-18T00:00:00Z",
                                    prerelease=True),
                        api_release("b13500", llama_b13500_assets(), "2026-12-16T00:00:00Z"),
                    ],
                    ref_url(LLAMA_OWNER, LLAMA_REPO, "b13500"): {
                        "object": {"type": "commit", "sha": LLAMA_B13500_SHA},
                    },
                }
            )
            results = check_upstream.run_checks(root, transport=transport, token=TOKEN)
            self.assertEqual(results[0]["latest"]["version"], "b13500")


class LlamAmpereSidecarTest(unittest.TestCase):
    """llamAmpere: .sha256 sidecar parsing + annotated-tag peeling."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        base = f"https://github.com/{AMPERE_OWNER}/{AMPERE_REPO}/releases/download/v0.9.1.1"
        make_family(
            self.root,
            "llamAmpere",
            engine="llamAmpere",
            repo=f"https://github.com/{AMPERE_OWNER}/{AMPERE_REPO}.git",
            commit=AMPERE_V0911_SHA,
            upstream_version="v0.9.1.1",
            prebuilt_variants=[
                (
                    "prebuilt-cuda12-sm86",
                    [f"{base}/llamampere-v0.9.1.1-linux-x86_64-cuda12-server.tar"],
                    [],
                ),
            ],
        )
        sidecar_url = f"https://api.github.com/repos/{AMPERE_OWNER}/{AMPERE_REPO}/releases/assets/21"
        self.transport = FakeTransport(
            json_routes={
                releases_url(AMPERE_OWNER, AMPERE_REPO): [
                    api_release(
                        "v0.9.2",
                        [
                            # Main archive WITHOUT a digest field: forces the
                            # sidecar path.
                            api_asset(
                                AMPERE_OWNER, AMPERE_REPO, 20,
                                "llamampere-v0.9.2-linux-x86_64-cuda12-server.tar",
                            ),
                            api_asset(
                                AMPERE_OWNER, AMPERE_REPO, 21,
                                "llamampere-v0.9.2-linux-x86_64-cuda12-server.tar.sha256",
                            ),
                        ],
                        "2026-12-17T00:00:00Z",
                    ),
                ],
                # v0.9.2 is an ANNOTATED tag: ref -> tag object -> commit.
                ref_url(AMPERE_OWNER, AMPERE_REPO, "v0.9.2"): {
                    "object": {"type": "tag", "sha": AMPERE_TAG_OBJECT_SHA},
                },
                tag_object_url(AMPERE_OWNER, AMPERE_REPO, AMPERE_TAG_OBJECT_SHA): {
                    "object": {"sha": AMPERE_V092_SHA},
                },
            },
            text_routes={
                sidecar_url: f"{AMPERE_SIDECAR_HEX}  llamampere-v0.9.2-linux-x86_64-cuda12-server.tar\n",
            },
        )

    def test_sidecar_digest_and_annotated_tag_peeling(self):
        results = check_upstream.run_checks(self.root, transport=self.transport, token=TOKEN)
        result = results[0]
        self.assertEqual(result["status"], check_upstream.STATUS_UPDATE_AVAILABLE)
        self.assertEqual(result["latest"]["version"], "v0.9.2")
        self.assertEqual(result["latest"]["commit"], AMPERE_V092_SHA)
        self.assertEqual(result["asset_match"], {"matched": 1, "total": 1})
        record = result["variants"][0]["assets"][0]
        self.assertEqual(record["name"], "llamampere-v0.9.2-linux-x86_64-cuda12-server.tar")
        self.assertEqual(record["sha256"], AMPERE_SIDECAR_HEX)
        self.assertEqual(record["digest_source"], check_upstream.DIGEST_SHA256_ASSET)
        # The sidecar was fetched exactly once, from the API asset URL.
        self.assertEqual(
            self.transport.text_calls,
            [f"https://api.github.com/repos/{AMPERE_OWNER}/{AMPERE_REPO}/releases/assets/21"],
        )


class MistralRsTest(unittest.TestCase):
    """mistral.rs: cpu + cuda128-sm86 asset templates match; extras ignored."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        base = f"https://github.com/{MISTRAL_OWNER}/{MISTRAL_REPO}/releases/download/v0.9.5"
        make_family(
            self.root,
            "mistral.rs",
            engine="mistral.rs",
            repo=f"https://github.com/{MISTRAL_OWNER}/{MISTRAL_REPO}.git",
            commit=MISTRAL_V095_SHA,
            upstream_version="v0.9.5",
            prebuilt_variants=[
                ("prebuilt-cpu", [f"{base}/mistralrs-cpu-x86_64-unknown-linux-gnu.tar.gz"], []),
                (
                    "prebuilt-cuda128-sm86",
                    [f"{base}/mistralrs-cuda128-sm86-x86_64-unknown-linux-gnu.tar.gz"],
                    [],
                ),
            ],
            build_variants=["cpu-generic"],
        )
        self.transport = FakeTransport(
            json_routes={
                releases_url(MISTRAL_OWNER, MISTRAL_REPO): [
                    api_release(
                        "v0.9.6",
                        [
                            api_asset(MISTRAL_OWNER, MISTRAL_REPO, 30,
                                      "mistralrs-cpu-x86_64-unknown-linux-gnu.tar.gz",
                                      MISTRAL_DIGEST_CPU),
                            api_asset(MISTRAL_OWNER, MISTRAL_REPO, 31,
                                      "mistralrs-cuda128-sm86-x86_64-unknown-linux-gnu.tar.gz",
                                      MISTRAL_DIGEST_CUDA),
                            # Unrelated asset (macOS): must not affect matching.
                            api_asset(MISTRAL_OWNER, MISTRAL_REPO, 32,
                                      "mistralrs-x86_64-apple-darwin.tar.gz"),
                        ],
                        "2026-12-16T00:00:00Z",
                    ),
                ],
                ref_url(MISTRAL_OWNER, MISTRAL_REPO, "v0.9.6"): {
                    "object": {"type": "commit", "sha": MISTRAL_V096_SHA},
                },
            }
        )

    def test_matches_both_linux_assets(self):
        results = check_upstream.run_checks(self.root, transport=self.transport, token=TOKEN)
        result = results[0]
        self.assertEqual(result["status"], check_upstream.STATUS_UPDATE_AVAILABLE)
        self.assertEqual(result["latest"]["version"], "v0.9.6")
        self.assertEqual(result["latest"]["commit"], MISTRAL_V096_SHA)
        self.assertEqual(result["asset_match"], {"matched": 2, "total": 2})
        records = {record["name"]: record for record in result["variants"][0]["assets"]} | {
            record["name"]: record for record in result["variants"][1]["assets"]
        }
        self.assertEqual(records["mistralrs-cpu-x86_64-unknown-linux-gnu.tar.gz"]["sha256"],
                         MISTRAL_DIGEST_CPU)
        self.assertEqual(records["mistralrs-cuda128-sm86-x86_64-unknown-linux-gnu.tar.gz"]["sha256"],
                         MISTRAL_DIGEST_CUDA)
        for record in records.values():
            self.assertEqual(record["digest_source"], check_upstream.DIGEST_GITHUB_API)


class IkLlamaBranchTest(unittest.TestCase):
    """ik_llama.cpp: branch-head (main-<sha>) drift detection."""

    def _make(self, root: Path) -> None:
        make_family(
            root,
            "ik_llama.cpp",
            engine="ik_llama.cpp",
            repo=f"https://github.com/{IK_OWNER}/{IK_REPO}.git",
            commit=IK_PINNED_SHA,
            upstream_version="main-d3d432da",
            build_variants=["cpu-avx2"],
        )

    def test_detects_branch_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make(root)
            transport = FakeTransport(
                json_routes={
                    commits_url(IK_OWNER, IK_REPO, "main"): [{"sha": IK_HEAD_SHA}],
                }
            )
            results = check_upstream.run_checks(root, transport=transport, token=TOKEN)
            result = results[0]
            self.assertEqual(result["tracking"], "branch")
            self.assertEqual(result["status"], check_upstream.STATUS_UPDATE_AVAILABLE)
            self.assertEqual(result["latest"]["commit"], IK_HEAD_SHA)
            self.assertEqual(result["latest"]["version"], "main-aaaaaaaa")
            self.assertIsNone(result["asset_match"])
            # Branch families never touch the releases endpoint.
            self.assertNotIn(releases_url(IK_OWNER, IK_REPO), transport.json_calls)

    def test_up_to_date_branch_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make(root)
            transport = FakeTransport(
                json_routes={
                    commits_url(IK_OWNER, IK_REPO, "main"): [{"sha": IK_PINNED_SHA}],
                }
            )
            results = check_upstream.run_checks(root, transport=transport, token=TOKEN)
            self.assertEqual(results[0]["status"], check_upstream.STATUS_UP_TO_DATE)
            self.assertEqual(results[0]["latest"]["version"], "main-d3d432da")


class SourceFamilyTest(unittest.TestCase):
    """From-source tag-tracked family (llama.cpp): newest release wins."""

    def test_source_family_tracks_latest_release_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_family(
                root,
                "llama.cpp",
                engine="llama.cpp",
                repo=f"https://github.com/{LLAMA_OWNER}/{LLAMA_REPO}.git",
                commit=LLAMA_B13449_SHA,
                upstream_version="b13449",
                build_variants=["cpu-generic", "cpu-avx2", "cuda12", "vulkan"],
            )
            transport = FakeTransport(
                json_routes={
                    releases_url(LLAMA_OWNER, LLAMA_REPO): [
                        api_release(
                            "b13465",
                            [api_asset(LLAMA_OWNER, LLAMA_REPO, 40, "llama-b13465-bin-ubuntu-x64.tar.gz")],
                            "2026-12-15T00:00:00Z",
                        ),
                        api_release("b13449", [], "2026-12-01T00:00:00Z"),
                    ],
                    ref_url(LLAMA_OWNER, LLAMA_REPO, "b13465"): {
                        "object": {"type": "commit", "sha": LLAMA_B13465_SHA},
                    },
                }
            )
            results = check_upstream.run_checks(root, transport=transport, token=TOKEN)
            result = results[0]
            self.assertEqual(result["mode"], "build")
            self.assertEqual(result["tracking"], "tag")
            self.assertEqual(result["status"], check_upstream.STATUS_UPDATE_AVAILABLE)
            self.assertEqual(result["latest"]["version"], "b13465")
            self.assertEqual(result["latest"]["commit"], LLAMA_B13465_SHA)
            self.assertIsNone(result["asset_match"])
            # Source variants are summarised without assets.
            self.assertEqual(
                [variant["variant"] for variant in result["variants"]],
                ["cpu-avx2", "cpu-generic", "cuda12", "vulkan"],
            )
            for variant in result["variants"]:
                self.assertEqual(variant["mode"], "build")
                self.assertEqual(variant["assets"], [])


class DigestFallbackTest(unittest.TestCase):
    """SHA256SUMS.txt fallback and download-required degradation."""

    def _family(self, root: Path) -> None:
        base = "https://github.com/o/tool/releases/download/v1.0.0"
        make_family(
            root,
            "tool",
            engine="tool",
            repo="https://github.com/o/tool.git",
            commit="c" * 40,
            upstream_version="v1.0.0",
            prebuilt_variants=[("prebuilt-cpu", [f"{base}/tool-v1.0.0-linux-x86_64.tar.gz"], [])],
        )

    def test_sums_txt_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._family(root)
            sums_url = "https://api.github.com/repos/o/tool/releases/assets/51"
            transport = FakeTransport(
                json_routes={
                    releases_url("o", "tool"): [
                        api_release(
                            "v1.1.0",
                            [
                                api_asset("o", "tool", 50, "tool-v1.1.0-linux-x86_64.tar.gz"),
                                api_asset("o", "tool", 51, "SHA256SUMS.txt"),
                            ],
                            "2026-12-17T00:00:00Z",
                        ),
                    ],
                    ref_url("o", "tool", "v1.1.0"): {
                        "object": {"type": "commit", "sha": "d" * 40},
                    },
                },
                text_routes={
                    sums_url: (
                        f"{SUMS_OTHER_HEX}  other-file.tar.gz\n"
                        f"{SUMS_MATCH_HEX}  tool-v1.1.0-linux-x86_64.tar.gz\n"
                    ),
                },
            )
            results = check_upstream.run_checks(root, transport=transport, token=TOKEN)
            record = results[0]["variants"][0]["assets"][0]
            self.assertEqual(record["sha256"], SUMS_MATCH_HEX)
            self.assertEqual(record["digest_source"], check_upstream.DIGEST_SHA256_ASSET)

    def test_download_required_when_nothing_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._family(root)
            transport = FakeTransport(
                json_routes={
                    releases_url("o", "tool"): [
                        api_release(
                            "v1.1.0",
                            [api_asset("o", "tool", 60, "tool-v1.1.0-linux-x86_64.tar.gz")],
                            "2026-12-17T00:00:00Z",
                        ),
                    ],
                    ref_url("o", "tool", "v1.1.0"): {
                        "object": {"type": "commit", "sha": "d" * 40},
                    },
                },
            )
            results = check_upstream.run_checks(root, transport=transport, token=TOKEN)
            record = results[0]["variants"][0]["assets"][0]
            self.assertIsNone(record["sha256"])
            self.assertEqual(record["digest_source"], check_upstream.DIGEST_DOWNLOAD_REQUIRED)


class LsRemoteFallbackTest(unittest.TestCase):
    """git ls-remote fallbacks (explicit argv) when the API ref calls fail."""

    def test_tag_fallback_peels_annotated_ref(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_llama_prebuilt_family(root, pinned_tag="b13465", pinned_sha=LLAMA_B13465_SHA)
            transport = FakeTransport(
                json_routes={
                    releases_url(LLAMA_OWNER, LLAMA_REPO): llama_releases_fixture(),
                    ref_url(LLAMA_OWNER, LLAMA_REPO, "b13500"): check_upstream.CheckError(
                        "HTTP 404 from ref endpoint"
                    ),
                }
            )
            completed = mock.Mock(returncode=0, stdout=(
                f"{AMPERE_TAG_OBJECT_SHA}\trefs/tags/b13500\n"
                f"{LLAMA_B13500_SHA}\trefs/tags/b13500^{{}}\n"
            ), stderr="")
            with mock.patch.object(check_upstream.subprocess, "run", return_value=completed) as run:
                results = check_upstream.run_checks(root, transport=transport, token=TOKEN)
            self.assertEqual(results[0]["latest"]["commit"], LLAMA_B13500_SHA)
            argv = run.call_args.args[0]
            self.assertEqual(
                argv,
                [
                    "git", "ls-remote",
                    f"https://github.com/{LLAMA_OWNER}/{LLAMA_REPO}.git",
                    "refs/tags/b13500",
                    "refs/tags/b13500^{}",
                ],
            )

    def test_branch_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_family(
                root,
                "ik_llama.cpp",
                engine="ik_llama.cpp",
                repo=f"https://github.com/{IK_OWNER}/{IK_REPO}.git",
                commit=IK_PINNED_SHA,
                upstream_version="main-d3d432da",
                build_variants=["cpu-avx2"],
            )
            transport = FakeTransport(
                json_routes={
                    commits_url(IK_OWNER, IK_REPO, "main"): check_upstream.CheckError(
                        "HTTP 503 from commits endpoint"
                    ),
                }
            )
            completed = mock.Mock(
                returncode=0, stdout=f"{IK_HEAD_SHA}\trefs/heads/main\n", stderr=""
            )
            with mock.patch.object(check_upstream.subprocess, "run", return_value=completed) as run:
                results = check_upstream.run_checks(root, transport=transport, token=TOKEN)
            self.assertEqual(results[0]["latest"]["commit"], IK_HEAD_SHA)
            argv = run.call_args.args[0]
            self.assertEqual(
                argv,
                ["git", "ls-remote", f"https://github.com/{IK_OWNER}/{IK_REPO}.git", "refs/heads/main"],
            )


class ExitCodeTest(unittest.TestCase):
    """--exit-code: 0 up-to-date, 2 update-available, 1 error."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def _up_to_date_transport(self) -> FakeTransport:
        make_llama_prebuilt_family(self.root, pinned_tag="b13500", pinned_sha=LLAMA_B13500_SHA)
        return llama_transport(pinned_tag="b13500")

    def test_exit_zero_when_up_to_date(self):
        transport = self._up_to_date_transport()
        with contextlib.redirect_stdout(io.StringIO()):
            code = check_upstream.main(
                ["--recipes-dir", str(self.root), "--exit-code"], transport=transport
            )
        self.assertEqual(code, 0)

    def test_exit_two_when_update_available(self):
        make_llama_prebuilt_family(self.root, pinned_tag="b13465", pinned_sha=LLAMA_B13465_SHA)
        transport = llama_transport()
        with contextlib.redirect_stdout(io.StringIO()):
            code = check_upstream.main(
                ["--recipes-dir", str(self.root), "--exit-code"], transport=transport
            )
        self.assertEqual(code, 2)

    def test_exit_one_on_api_error(self):
        make_llama_prebuilt_family(self.root, pinned_tag="b13465", pinned_sha=LLAMA_B13465_SHA)
        transport = FakeTransport(
            json_routes={
                releases_url(LLAMA_OWNER, LLAMA_REPO): check_upstream.CheckError(
                    "HTTP 403 from releases endpoint"
                ),
            }
        )
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = check_upstream.main(
                ["--recipes-dir", str(self.root), "--exit-code"], transport=transport
            )
        self.assertEqual(code, 1)
        self.assertIn("error", stderr.getvalue())

    def test_no_exit_code_flag_stays_zero(self):
        make_llama_prebuilt_family(self.root, pinned_tag="b13465", pinned_sha=LLAMA_B13465_SHA)
        transport = llama_transport()
        with contextlib.redirect_stdout(io.StringIO()):
            code = check_upstream.main(["--recipes-dir", str(self.root)], transport=transport)
        self.assertEqual(code, 0)

    def test_unknown_family_is_usage_error(self):
        transport = self._up_to_date_transport()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = check_upstream.main(
                ["--recipes-dir", str(self.root), "--family", "no-such-family"],
                transport=transport,
            )
        self.assertEqual(code, 2)
        self.assertIn("no-such-family", stderr.getvalue())


class TokenHygieneTest(unittest.TestCase):
    """GITHUB_TOKEN is never leaked — even on HTTP errors — and only goes to GitHub."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        make_llama_prebuilt_family(self.root, pinned_tag="b13465", pinned_sha=LLAMA_B13465_SHA)

    def _error_transport(self) -> FakeTransport:
        def http_error(url: str) -> urllib.error.HTTPError:
            error = urllib.error.HTTPError(
                url, 403, f"Forbidden: token {TOKEN} was rejected", {}, None
            )
            self.addCleanup(error.close)
            return error

        return FakeTransport(
            json_routes={
                releases_url(LLAMA_OWNER, LLAMA_REPO): http_error(
                    releases_url(LLAMA_OWNER, LLAMA_REPO)
                ),
            }
        )

    def test_token_never_leaked_in_table_or_json_output(self):
        transport = self._error_transport()
        stdout = io.StringIO()
        stderr = io.StringIO()
        env = {"GITHUB_TOKEN": TOKEN}
        with mock.patch.dict(os.environ, env), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = check_upstream.main(
                ["--recipes-dir", str(self.root)], transport=transport
            )
        combined = stdout.getvalue() + stderr.getvalue()
        self.assertEqual(code, 0)  # no --exit-code: informational only
        self.assertNotIn(TOKEN, combined)
        self.assertIn("[REDACTED]", combined)
        self.assertIn("error", stderr.getvalue())

        # JSON surface: valid array, error recorded, token absent.
        stdout_json = io.StringIO()
        stderr_json = io.StringIO()
        with mock.patch.dict(os.environ, env), \
                contextlib.redirect_stdout(stdout_json), contextlib.redirect_stderr(stderr_json):
            check_upstream.main(
                ["--recipes-dir", str(self.root), "--json"], transport=transport
            )
        payload = json.loads(stdout_json.getvalue())
        self.assertIsInstance(payload, list)
        self.assertEqual(payload[0]["status"], check_upstream.STATUS_ERROR)
        self.assertNotIn(TOKEN, stdout_json.getvalue() + stderr_json.getvalue())
        self.assertIn("[REDACTED]", payload[0]["error"])

    def test_bearer_header_only_for_github_hosts(self):
        transport = check_upstream.HttpTransport(token=TOKEN)
        for host in ("https://api.github.com/repos/x/y/releases", "https://github.com/x/y"):
            headers = transport.json_headers(host)
            self.assertEqual(headers.get("Authorization"), f"Bearer {TOKEN}", host)
        for host in (
            "https://objects.githubusercontent.com/x/y",
            "https://gist.githubusercontent.com/x",
            "https://example.com/x",
            "http://api.github.com/repos/x/y/releases",
            "https://github.com:8443/x/y",
        ):
            headers = transport.json_headers(host)
            self.assertNotIn("Authorization", headers, host)

    def test_bearer_header_is_not_redirected(self):
        transport = check_upstream.HttpTransport(token=TOKEN)
        url = releases_url(LLAMA_OWNER, LLAMA_REPO)
        with mock.patch.object(urllib.request, "urlopen") as opened:
            opened.return_value.__enter__.return_value.read.return_value = b"[]"
            self.assertEqual(transport.get_json(url), [])
        request = opened.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), f"Bearer {TOKEN}")
        redirected = urllib.request.HTTPRedirectHandler().redirect_request(
            request, None, 302, "Found", {}, "https://cdn.example.invalid/releases"
        )
        self.assertFalse(redirected.has_header("Authorization"))

    def test_transport_closes_http_errors_without_exposing_server_diagnostics(self):
        transport = check_upstream.HttpTransport(token=TOKEN)
        url = releases_url(LLAMA_OWNER, LLAMA_REPO)
        for fetch in (transport.get_json, transport.get_text):
            with self.subTest(fetch=fetch.__name__):
                failure = urllib.error.HTTPError(url, 403, f"rejected {TOKEN}", {}, io.BytesIO())
                self.addCleanup(failure.close)
                with mock.patch.object(urllib.request, "urlopen", side_effect=failure):
                    with self.assertRaises(check_upstream.CheckError) as caught:
                        fetch(url)
                self.assertTrue(failure.closed)
                self.assertNotIn(TOKEN, "".join(traceback.format_exception(caught.exception)))

    def test_network_errors_redact_the_token_in_tracebacks(self):
        transport = check_upstream.HttpTransport(token=TOKEN)
        url = releases_url(LLAMA_OWNER, LLAMA_REPO)
        for fetch in (transport.get_json, transport.get_text):
            with self.subTest(fetch=fetch.__name__):
                failure = urllib.error.URLError(f"request rejected {TOKEN}")
                with mock.patch.object(urllib.request, "urlopen", side_effect=failure):
                    with self.assertRaises(check_upstream.CheckError) as caught:
                        fetch(url)
                detail = "".join(traceback.format_exception(caught.exception))
                self.assertIn("[REDACTED]", detail)
                self.assertNotIn(TOKEN, detail)

    def test_no_token_means_no_header(self):
        transport = check_upstream.HttpTransport(token=None)
        headers = transport.json_headers("https://api.github.com/repos/x/y/releases")
        self.assertNotIn("Authorization", headers)


class JsonSurfaceTest(unittest.TestCase):
    """--json prints a clean machine-readable array with the full record."""

    def test_json_record_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_llama_prebuilt_family(root, pinned_tag="b13465", pinned_sha=LLAMA_B13465_SHA)
            transport = llama_transport()
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = check_upstream.main(["--recipes-dir", str(root), "--json"],
                                           transport=transport)
            self.assertEqual(code, 0)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(len(payload), 1)
            record = payload[0]
            self.assertEqual(record["family"], "llama.cpp-prebuilt")
            self.assertEqual(record["engine"], "llama.cpp")
            self.assertEqual(record["mode"], "prebuilt")
            self.assertEqual(record["repo"], "ggml-org/llama.cpp")
            self.assertEqual(record["pinned"]["version"], "b13465")
            self.assertEqual(record["pinned"]["commit"], LLAMA_B13465_SHA)
            self.assertEqual(record["latest"]["version"], "b13500")
            self.assertEqual(record["latest"]["commit"], LLAMA_B13500_SHA)
            self.assertEqual(record["status"], check_upstream.STATUS_UPDATE_AVAILABLE)
            self.assertEqual(record["asset_match"], {"matched": 4, "total": 4})
            self.assertEqual(len(record["variants"]), 3)
            for variant in record["variants"]:
                for asset in variant["assets"]:
                    self.assertIn(asset["digest_source"], (
                        check_upstream.DIGEST_GITHUB_API,
                        check_upstream.DIGEST_SHA256_ASSET,
                        check_upstream.DIGEST_DOWNLOAD_REQUIRED,
                    ))
                    if asset["sha256"] is not None:
                        self.assertRegex(asset["sha256"], r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
