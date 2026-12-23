#!/usr/bin/env python3
"""Hermetic offline tests for the automated prebuilt recipe updater.

Runnable via:
    nix develop --command python3 -m unittest discover -s build/tests -v

The suite is fully offline and hermetic: every "upstream" is a mocked
GitHub API JSON fixture (FakeTransport) plus synthetic release archives
served by a FakeAssetTransport injected into
``build/release/update_prebuilt.py`` — no network access, no real recipe
family touched, no verify-elf subprocess (the synthetic "ELF" files are
plain byte blobs; the verify-elf gate is exercised live, not here).

Coverage (per the workstream brief):

1. ``--dry-run`` prints a clean unified diff of every planned change and
   leaves every recipe file byte-identical.
2. A full offline update of a synthetic ``llama.cpp-prebuilt``-like family
   (3 variants + cudart companion, primary + companion ``.tar.gz`` served
   from fake transports): ``source.toml`` is updated, ``llama-b100/
   llama-server`` → ``llama-b200/llama-server``, the exact computed
   ``executable_sha256`` and companion ``sha256`` (download-required
   digest path) land, TOML comments are preserved, ``revision`` resets to
   1, and EVERY updated recipe passes the real frozen
   ``recipes/schema/v1/validate-recipe.py``.
3. Fail-closed behavior: a tampered asset (SHA-256 mismatch) OR a missing
   ``executable_path`` inside the new archive aborts with exit 1 and
   leaves ALL recipe files untouched.
4. A build-only family (ik_llama.cpp shape) and a branch-tracked family
   are both rejected clearly.
5. An up-to-date family is a no-op (exit 0, zero downloads).
6. ``--tag`` selects the explicit target release instead of the newest.
7. The same tag moving to a new commit bumps ``revision`` +1.
8. The thin ``scripts/update-prebuilt-recipe.sh`` wrapper delegates.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "build" / "release"))

import check_upstream  # noqa: E402  (path set up above)
import update_prebuilt  # noqa: E402

VALIDATOR = REPO_ROOT / "recipes" / "schema" / "v1" / "validate-recipe.py"
WRAPPER = REPO_ROOT / "scripts" / "update-prebuilt-recipe.sh"

FAMILY = "llama.cpp-prebuilt"
OWNER, REPO = "ggml-org", "llama.cpp"

OLD_TAG = "b100"
NEW_TAG = "b200"
OLD_COMMIT = "a" * 40
NEW_COMMIT = "b" * 40
MOVED_COMMIT = "c" * 40

OLD_SHA = "d" * 64
OLD_EXE_SHA = "e" * 64

DOWNLOAD_BASE = f"https://github.com/{OWNER}/{REPO}/releases/download/{NEW_TAG}"
ASSET_NAMES = {
    "cpu": f"llama-{NEW_TAG}-bin-ubuntu-x64.tar.gz",
    "vulkan": f"llama-{NEW_TAG}-bin-ubuntu-vulkan-x64.tar.gz",
    "cuda": f"llama-{NEW_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "cudart": f"cudart-llama-{NEW_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
}


# --------------------------------------------------------------------------
# Synthetic release archives (plain byte blobs — NOT real ELFs)
# --------------------------------------------------------------------------


def _tar_info(name: str, data: bytes | None, mode: int = 0o644,
              type_=None, linkname: str | None = None):
    import tarfile

    info = tarfile.TarInfo(name)
    info.mode = mode
    if type_ is not None:
        info.type = type_
    if linkname is not None:
        info.linkname = linkname
    if data is not None:
        info.size = len(data)
        return info, io.BytesIO(data)
    return info, None


def build_main_archive(tag: str, salt: str = "", *, with_exe: bool = True) -> bytes:
    """Synthetic llama.cpp-style bundle: wrapper dir + exe + LICENSE + a
    bundled .so with an in-root relative symlink version chain. The wrapper
    directory is ``llama-<tag>/`` exactly like the real upstream bundle."""
    import tarfile

    buf = io.BytesIO()
    wrapper = f"llama-{tag}"
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        entries = [
            _tar_info(f"{wrapper}/", None, 0o755, tarfile.DIRTYPE),
            _tar_info(f"{wrapper}/libllama-server-impl.so", f"impl-so-{salt}".encode()),
            _tar_info(f"{wrapper}/libggml.so.1.3.0", f"ggml-so-{salt}".encode()),
            _tar_info(f"{wrapper}/libggml.so.1", None, type_=tarfile.SYMTYPE,
                      linkname="libggml.so.1.3.0"),
            _tar_info(f"{wrapper}/libggml.so", None, type_=tarfile.SYMTYPE,
                      linkname="libggml.so.1"),
            _tar_info(f"{wrapper}/LICENSE", b"MIT License text\n"),
        ]
        if with_exe:
            entries.insert(
                1, _tar_info(f"{wrapper}/llama-server", f"fake-llama-server-{salt}".encode(), 0o755)
            )
        for info, stream in entries:
            tf.addfile(info, stream)
    return buf.getvalue()


def build_companion_archive(tag: str) -> bytes:
    """Synthetic cudart companion bundle: one wrapper dir of runtime .so."""
    import tarfile

    buf = io.BytesIO()
    wrapper = f"cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64"
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        entries = [
            _tar_info(f"{wrapper}/", None, 0o755, tarfile.DIRTYPE),
            _tar_info(f"{wrapper}/libcudart.so.12", b"cudart-so"),
            _tar_info(f"{wrapper}/libcublas.so.12", b"cublas-so"),
            _tar_info(f"{wrapper}/libcublasLt.so.12", b"cublaslt-so"),
        ]
        for info, stream in entries:
            tf.addfile(info, stream)
    return buf.getvalue()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------
# Fake transports (offline)
# --------------------------------------------------------------------------


class FakeTransport:
    """Offline stand-in for HttpTransport: exact-URL JSON fixture routing."""

    def __init__(self, json_routes):
        self.json_routes = dict(json_routes)
        self.json_calls: list[str] = []

    def get_json(self, url):
        self.json_calls.append(url)
        if url not in self.json_routes:
            raise check_upstream.CheckError(f"FakeTransport: no JSON fixture for {url}")
        value = self.json_routes[url]
        if isinstance(value, Exception):
            raise value
        return copy.deepcopy(value)

    def get_text(self, url, max_bytes=check_upstream.SIDECAR_MAX_BYTES):
        raise check_upstream.CheckError(f"FakeTransport: unexpected sidecar fetch {url}")


class FakeAssetTransport:
    """Offline stand-in for DownloadTransport: url → bytes routing."""

    def __init__(self, routes):
        self.routes = dict(routes)
        self.calls: list[str] = []

    def download(self, url, dest):
        self.calls.append(url)
        if url not in self.routes:
            raise update_prebuilt.UpdateError(f"FakeAssetTransport: no fixture for {url}")
        data = self.routes[url]
        dest.write_bytes(data)
        return len(data)


# --------------------------------------------------------------------------
# Fixture builders
# --------------------------------------------------------------------------


def releases_url() -> str:
    return f"{check_upstream.API_BASE}/repos/{OWNER}/{REPO}/releases?per_page=15"


def ref_url(tag: str) -> str:
    return f"{check_upstream.API_BASE}/repos/{OWNER}/{REPO}/git/ref/tags/{tag}"


def make_asset(name: str, asset_id: int, size: int, digest: str | None) -> dict:
    asset = {
        "id": asset_id,
        "name": name,
        "size": size,
        "url": f"{check_upstream.API_BASE}/repos/{OWNER}/{REPO}/releases/assets/{asset_id}",
        "browser_download_url": f"{DOWNLOAD_BASE}/{name}",
    }
    if digest is not None:
        asset["digest"] = f"sha256:{digest}"
    return asset


def make_release(tag: str, assets: list[dict], created_at: str, *,
                 draft: bool = False, prerelease: bool = False) -> dict:
    return {
        "tag_name": tag,
        "draft": draft,
        "prerelease": prerelease,
        "created_at": created_at,
        "published_at": created_at,
        "assets": assets,
    }


SOURCE_TEMPLATE = """\
# synthetic source.toml — SOURCE HEADER COMMENT MUST SURVIVE THE BUMP.
schema = 1
name = "llama.cpp"

[source]
repo = "https://github.com/{owner}/{repo}.git"
# Pinned release tag {tag} comment (MUST SURVIVE).
commit = "{commit}"
upstream_version = "{tag}"
submodules = []
dep = []
"""

VARIANT_CPU_TEMPLATE = """\
# prebuilt-cpu.toml — synthetic; CPU HEADER COMMENT MUST SURVIVE.
revision = {revision}
variant = "prebuilt-cpu"
mode = "prebuilt"
patches = []

[prebuilt]
urls = [
  "{base}/{old_tag}/llama-{old_tag}-bin-ubuntu-x64.tar.gz",
]
sha256 = "{old_sha}"
archive_format = "tar.gz"
executable_path = "llama-{old_tag}/llama-server"
# EXE DIGEST COMMENT MUST SURVIVE.
executable_sha256 = "{old_exe_sha}"

[compatibility]
os = "linux"
arch = "x86_64"
backend = "cpu"
cpu_features = []
linkage = "prebuilt-upstream"
glibc_min = "2.35"
formats = ["gguf"]

[package]
executable = "llama-server"
adapter = "llama-server"
adapter_version = 1
license_files = [
  "llama-{old_tag}/LICENSE",
]
"""

VARIANT_VULKAN_TEMPLATE = """\
# prebuilt-vulkan.toml — synthetic; VULKAN HEADER COMMENT MUST SURVIVE.
revision = {revision}
variant = "prebuilt-vulkan"
mode = "prebuilt"
patches = []

[prebuilt]
urls = [
  "{base}/{old_tag}/llama-{old_tag}-bin-ubuntu-vulkan-x64.tar.gz",
]
sha256 = "{old_sha}"
archive_format = "tar.gz"
executable_path = "llama-{old_tag}/llama-server"
executable_sha256 = "{old_exe_sha}"

[compatibility]
os = "linux"
arch = "x86_64"
backend = "vulkan"
cpu_features = []
linkage = "prebuilt-upstream"
glibc_min = "2.35"
formats = ["gguf"]

[compatibility.vulkan]
min_api_version = "1.2.0"
loader_discovery = "linked"

[package]
executable = "llama-server"
adapter = "llama-server"
adapter_version = 1
license_files = [
  "llama-{old_tag}/LICENSE",
]
"""

VARIANT_CUDA_TEMPLATE = """\
# prebuilt-cuda12.toml — synthetic; CUDA HEADER COMMENT MUST SURVIVE.
revision = {revision}
variant = "prebuilt-cuda12"
mode = "prebuilt"
patches = []

[prebuilt]
urls = [
  "{base}/{old_tag}/llama-{old_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz",
]
sha256 = "{old_sha}"
archive_format = "tar.gz"
executable_path = "llama-{old_tag}/llama-server"
executable_sha256 = "{old_exe_sha}"

# The split CUDA runtime bundle companion (comment MUST SURVIVE).
[[prebuilt.companions]]
urls = [
  "{base}/{old_tag}/cudart-llama-{old_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz",
]
sha256 = "{old_sha}"
archive_format = "tar.gz"

[compatibility]
os = "linux"
arch = "x86_64"
backend = "cuda"
cpu_features = []
linkage = "prebuilt-upstream"
glibc_min = "2.35"
formats = ["gguf"]

[compatibility.cuda]
toolkit_version = "12.8.2"
min_driver_version = "525.60.13"
sm_targets = ["86", "89", "120a"]
ptx_targets = ["50", "61", "70", "75", "80", "90"]

[package]
executable = "llama-server"
adapter = "llama-server"
adapter_version = 1
license_files = [
  "llama-{old_tag}/LICENSE",
]
"""


class DarwinVerificationTests(unittest.TestCase):
    ARM = 0x0100000C
    X86 = 0x01000007

    @staticmethod
    def executable(cpu):
        return struct.pack("<8I", 0xFEEDFACF, cpu, 0, 2, 0, 0, 0, 0)

    def universal(self, cpu=ARM, offset=96, size=32):
        # Same fat header and slice order as stable-diffusion.cpp master-1288.
        table = struct.pack(">12I", 0xCAFEBABE, 2, self.X86, 0, 64, 32, 4,
                            cpu, 0, offset, size, 4)
        return table.ljust(64, b"\0") + self.executable(self.X86) + self.executable(cpu)

    def verify(self, data):
        entry = {"variant": "prebuilt-metal", "doc": {"compatibility": {"os": "darwin"}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sd-server"
            path.write_bytes(data)
            update_prebuilt._run_verify_elf(entry, path, path.parent)

    def test_thin_and_universal_arm64(self):
        self.verify(self.executable(self.ARM))
        self.verify(self.universal())

    def test_reject_missing_forged_and_truncated_arm64(self):
        for data in (self.executable(self.X86), self.universal(self.X86),
                     self.universal()[:96] + self.executable(self.X86),
                     self.universal()[:24], self.universal()[:-1],
                     self.universal(offset=16), self.universal(size=8)):
            with self.subTest(header=data[:48].hex()), self.assertRaises(update_prebuilt.UpdateError):
                self.verify(data)


class UpdatePrebuiltTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="test-update-prebuilt-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.archives = {
            "cpu": build_main_archive(NEW_TAG, salt="cpu"),
            "vulkan": build_main_archive(NEW_TAG, salt="vulkan"),
            "cuda": build_main_archive(NEW_TAG, salt="cuda"),
            "cudart": build_companion_archive(NEW_TAG),
        }
        self.routes = {
            f"{DOWNLOAD_BASE}/{name}": data for name, data in self._asset_bytes().items()
        }
        self.asset_transport = FakeAssetTransport(self.routes)
        self.transport = self._make_transport()

    # -- fixture helpers ---------------------------------------------------

    def _asset_bytes(self) -> dict[str, bytes]:
        return {
            ASSET_NAMES["cpu"]: self.archives["cpu"],
            ASSET_NAMES["vulkan"]: self.archives["vulkan"],
            ASSET_NAMES["cuda"]: self.archives["cuda"],
            ASSET_NAMES["cudart"]: self.archives["cudart"],
        }

    def _make_transport(self, releases: list | None = None) -> FakeTransport:
        if releases is None:
            assets = [
                # cudart deliberately has NO published digest: the updater
                # must compute it from the download (download-required path).
                make_asset(ASSET_NAMES["cpu"], 1, len(self.archives["cpu"]),
                           sha256_hex(self.archives["cpu"])),
                make_asset(ASSET_NAMES["vulkan"], 2, len(self.archives["vulkan"]),
                           sha256_hex(self.archives["vulkan"])),
                make_asset(ASSET_NAMES["cuda"], 3, len(self.archives["cuda"]),
                           sha256_hex(self.archives["cuda"])),
                make_asset(ASSET_NAMES["cudart"], 4, len(self.archives["cudart"]), None),
            ]
            releases = [
                # Newest-first API order; the empty STABLE release must be
                # skipped (0 assets), and the prerelease b200 picked via the
                # prerelease fallback (llama.cpp marks every binary release
                # prerelease = true).
                make_release("v1.3.0", [], "2026-12-18T13:00:00Z"),
                make_release(NEW_TAG, assets, "2026-12-18T12:35:20Z", prerelease=True),
            ]
        routes = {
            releases_url(): releases,
            ref_url(NEW_TAG): {"object": {"sha": NEW_COMMIT, "type": "commit"}},
        }
        return FakeTransport(routes)

    def write_family(self, *, pinned_tag: str = OLD_TAG,
                     pinned_commit: str = OLD_COMMIT, revision: int = 1) -> Path:
        family = self.root / FAMILY
        if family.exists():
            shutil.rmtree(family)
        family.mkdir(parents=True)
        base = f"https://github.com/{OWNER}/{REPO}/releases/download"
        common = {
            "old_tag": pinned_tag,
            "old_exe_sha": OLD_EXE_SHA,
            "base": base,
            "revision": revision,
        }
        (family / "source.toml").write_text(
            SOURCE_TEMPLATE.format(owner=OWNER, repo=REPO, commit=pinned_commit,
                                   tag=pinned_tag),
            encoding="utf-8",
        )
        # Rotation validates archive uniqueness across all releases and variants.
        for variant, template in (("prebuilt-cpu", VARIANT_CPU_TEMPLATE),
                                  ("prebuilt-vulkan", VARIANT_VULKAN_TEMPLATE),
                                  ("prebuilt-cuda12", VARIANT_CUDA_TEMPLATE)):
            digest = sha256_hex(f"{pinned_tag}/{variant}".encode())
            (family / f"{variant}.toml").write_text(
                template.format(old_sha=digest, **common), encoding="utf-8"
            )
        return family

    def snapshot(self, family: Path) -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in sorted(family.iterdir())}

    def run_main(self, argv: list[str], transport=None, asset_transport=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = update_prebuilt.main(
                argv,
                transport=transport if transport is not None else self.transport,
                asset_transport=(asset_transport if asset_transport is not None
                                 else self.asset_transport),
            )
        return code, out.getvalue(), err.getvalue()

    def validate_all(self, family: Path):
        for name in ("prebuilt-cpu.toml", "prebuilt-vulkan.toml", "prebuilt-cuda12.toml"):
            proc = subprocess.run(
                [sys.executable, str(VALIDATOR), str(family / name)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"validator failed for {name}: {proc.stderr}")

    # -- tests ---------------------------------------------------------------

    def test_dry_run_prints_diff_and_leaves_files_byte_identical(self):
        family = self.write_family()
        before = self.snapshot(family)
        report_path = self.root / "report.json"

        code, out, _err = self.run_main(
            [FAMILY, "--recipes-dir", str(self.root), "--dry-run",
             "--out-report", str(report_path)]
        )
        self.assertEqual(code, 0)
        self.assertIn("dry run", out)
        self.assertIn("--- a/source.toml", out)
        self.assertIn("+++ b/source.toml", out)
        self.assertIn("-upstream_version = \"b100\"", out)
        self.assertIn("+upstream_version = \"b200\"", out)
        self.assertIn("--- a/prebuilt-cpu.toml", out)
        self.assertIn("-executable_path = \"llama-b100/llama-server\"", out)
        self.assertIn("+executable_path = \"llama-b200/llama-server\"", out)
        # Unified diff hygiene: every hunk header present, no full-file dumps.
        self.assertIn("@@", out)
        # Byte-identical: nothing was written.
        self.assertEqual(self.snapshot(family), before)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "planned")
        self.assertEqual(report["dry_run"], True)
        self.assertIn("source.toml", report["files_changed"])

    def test_full_update_rewrites_family_surgically(self):
        family = self.write_family()
        report_path = self.root / "report.json"

        code, _out, _err = self.run_main(
            [FAMILY, "--recipes-dir", str(self.root),
             "--out-report", str(report_path)]
        )
        self.assertEqual(code, 0)

        source_text = (family / "source.toml").read_text(encoding="utf-8")
        self.assertIn(f'commit = "{NEW_COMMIT}"', source_text)
        self.assertIn('upstream_version = "b200"', source_text)
        # Comments and formatting preserved byte-for-byte.
        self.assertIn("# synthetic source.toml — SOURCE HEADER COMMENT MUST SURVIVE THE BUMP.",
                      source_text)
        self.assertIn("# Pinned release tag b100 comment (MUST SURVIVE).", source_text)

        cpu_text = (family / "prebuilt-cpu.toml").read_text(encoding="utf-8")
        self.assertIn(f'"{DOWNLOAD_BASE}/{ASSET_NAMES["cpu"]}",', cpu_text)
        self.assertIn(f'sha256 = "{sha256_hex(self.archives["cpu"])}"', cpu_text)
        self.assertIn('executable_path = "llama-b200/llama-server"', cpu_text)
        self.assertIn(
            f'executable_sha256 = "{sha256_hex(b"fake-llama-server-cpu")}"', cpu_text
        )
        self.assertIn("revision = 1", cpu_text)
        self.assertIn('"llama-b200/LICENSE",', cpu_text)
        self.assertNotIn("llama-b100", cpu_text)
        self.assertIn("CPU HEADER COMMENT MUST SURVIVE.", cpu_text)
        self.assertIn("# EXE DIGEST COMMENT MUST SURVIVE.", cpu_text)

        cuda_text = (family / "prebuilt-cuda12.toml").read_text(encoding="utf-8")
        self.assertIn(f'"{DOWNLOAD_BASE}/{ASSET_NAMES["cuda"]}",', cuda_text)
        self.assertIn(f'"{DOWNLOAD_BASE}/{ASSET_NAMES["cudart"]}",', cuda_text)
        # cudart had NO published digest: the pin is the computed download digest.
        self.assertIn(
            f'sha256 = "{sha256_hex(self.archives["cudart"])}"', cuda_text
        )
        self.assertIn("CUDA HEADER COMMENT MUST SURVIVE.", cuda_text)
        self.assertIn("# The split CUDA runtime bundle companion (comment MUST SURVIVE).",
                      cuda_text)

        # Every updated recipe passes the REAL frozen validator.
        self.validate_all(family)

        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "updated")
        self.assertEqual(report["dry_run"], False)
        self.assertEqual(report["new"]["tag"], NEW_TAG)
        self.assertEqual(report["new"]["commit"], NEW_COMMIT)
        self.assertEqual(
            sorted(report["files_changed"]),
            sorted(["source.toml", "prebuilt-cpu.toml", "prebuilt-vulkan.toml",
                    "prebuilt-cuda12.toml"]),
        )
        cuda_report = next(v for v in report["variants"] if v["variant"] == "prebuilt-cuda12")
        cudart_record = cuda_report["companions"][0][0]
        self.assertEqual(cudart_record["digest_source"], "download-required")
        self.assertEqual(cudart_record["verified_sha256"],
                         sha256_hex(self.archives["cudart"]))
        cpu_report = next(v for v in report["variants"] if v["variant"] == "prebuilt-cpu")
        self.assertEqual(cpu_report["main_assets"][0]["digest_source"], "github-api")
        self.assertIn("source.toml", report["diffs"])

    def test_same_tag_moved_commit_bumps_revision(self):
        # Family pinned at b200 with a DIFFERENT (moved) commit: the tag
        # stays, revision bumps +1, the commit pin updates.
        family = self.write_family(pinned_tag=NEW_TAG, pinned_commit=MOVED_COMMIT,
                                   revision=3)
        moved_routes = {
            releases_url(): [
                make_release(
                    NEW_TAG,
                    [
                        make_asset(ASSET_NAMES["cpu"], 1, 1,
                                   sha256_hex(self.archives["cpu"])),
                        make_asset(ASSET_NAMES["vulkan"], 2, 1,
                                   sha256_hex(self.archives["vulkan"])),
                        make_asset(ASSET_NAMES["cuda"], 3, 1,
                                   sha256_hex(self.archives["cuda"])),
                        make_asset(ASSET_NAMES["cudart"], 4, 1,
                                   sha256_hex(self.archives["cudart"])),
                    ],
                    "2026-12-18T12:35:20Z",
                    prerelease=True,
                ),
            ],
            ref_url(NEW_TAG): {"object": {"sha": NEW_COMMIT, "type": "commit"}},
        }
        transport = FakeTransport(moved_routes)

        code, _out, err = self.run_main(
            [FAMILY, "--recipes-dir", str(self.root)], transport=transport
        )
        self.assertEqual(code, 0)
        source_text = (family / "source.toml").read_text(encoding="utf-8")
        self.assertIn(f'commit = "{NEW_COMMIT}"', source_text)
        self.assertIn('upstream_version = "b200"', source_text)
        cpu_text = (family / "prebuilt-cpu.toml").read_text(encoding="utf-8")
        self.assertIn("revision = 4", cpu_text)
        # Same tag: executable_path/license substitutions are no-ops.
        self.assertIn('executable_path = "llama-b200/llama-server"', cpu_text)
        self.assertIn('"llama-b200/LICENSE",', cpu_text)
        self.validate_all(family)

    def test_tampered_asset_aborts_and_touches_nothing(self):
        family = self.write_family()
        before = self.snapshot(family)
        # Serve tampered bytes for the vulkan asset (upstream digest still
        # describes the REAL archive): SHA-256 mismatch must abort.
        tampered_routes = dict(self.routes)
        tampered_routes[f"{DOWNLOAD_BASE}/{ASSET_NAMES['vulkan']}"] = b"tampered-bytes"

        code, _out, err = self.run_main(
            [FAMILY, "--recipes-dir", str(self.root)],
            asset_transport=FakeAssetTransport(tampered_routes),
        )
        self.assertEqual(code, 1)
        self.assertIn("SHA-256 mismatch", err)
        self.assertIn("prebuilt-vulkan", err)
        self.assertEqual(self.snapshot(family), before)

    def test_missing_executable_path_aborts_and_touches_nothing(self):
        family = self.write_family()
        before = self.snapshot(family)
        # New cpu archive WITHOUT llama-b200/llama-server (digest matches
        # the served bytes — the failure must be the missing executable).
        no_exe = build_main_archive(NEW_TAG, salt="cpu", with_exe=False)
        routes = dict(self.routes)
        routes[f"{DOWNLOAD_BASE}/{ASSET_NAMES['cpu']}"] = no_exe
        releases = [
            make_release(
                "v1.3.0", [], "2026-12-18T13:00:00Z",
            ),
            make_release(
                NEW_TAG,
                [
                    make_asset(ASSET_NAMES["cpu"], 1, len(no_exe), sha256_hex(no_exe)),
                    make_asset(ASSET_NAMES["vulkan"], 2, len(self.archives["vulkan"]),
                               sha256_hex(self.archives["vulkan"])),
                    make_asset(ASSET_NAMES["cuda"], 3, len(self.archives["cuda"]),
                               sha256_hex(self.archives["cuda"])),
                    make_asset(ASSET_NAMES["cudart"], 4, len(self.archives["cudart"]),
                               sha256_hex(self.archives["cudart"])),
                ],
                "2026-12-18T12:35:20Z",
                prerelease=True,
            ),
        ]

        code, _out, err = self.run_main(
            [FAMILY, "--recipes-dir", str(self.root)],
            transport=FakeTransport(
                {releases_url(): releases,
                 ref_url(NEW_TAG): {"object": {"sha": NEW_COMMIT, "type": "commit"}}}
            ),
            asset_transport=FakeAssetTransport(routes),
        )
        self.assertEqual(code, 1)
        self.assertIn("executable_path", err)
        self.assertIn("llama-b200/llama-server", err)
        self.assertEqual(self.snapshot(family), before)

    def test_build_only_family_rejected(self):
        # ik_llama.cpp shape: tag-tracked but build-only variants.
        family = self.root / "ik-like"
        family.mkdir()
        (family / "source.toml").write_text(
            "schema = 1\n"
            'name = "ik_llama.cpp"\n'
            "\n"
            "[source]\n"
            'repo = "https://github.com/ikawrakow/ik_llama.cpp.git"\n'
            f'commit = "{OLD_COMMIT}"\n'
            'upstream_version = "t0002"\n'
            "submodules = []\n"
            "dep = []\n",
            encoding="utf-8",
        )
        (family / "cpu-avx2.toml").write_text(
            "revision = 1\n"
            'variant = "cpu-avx2"\n'
            'mode = "build"\n'
            "patches = []\n",
            encoding="utf-8",
        )
        before = self.snapshot(family)
        code, _out, err = self.run_main(["ik-like", "--recipes-dir", str(self.root)])
        self.assertEqual(code, 1)
        self.assertIn("build-mode variant", err)
        self.assertIn('mode = "prebuilt"', err)
        self.assertEqual(self.snapshot(family), before)

    def test_branch_tracked_family_rejected(self):
        # Branch-tracked families (upstream_version like "main-<sha>") are
        # not release-tag families: clear rejection before any download.
        family = self.root / "branch-like"
        family.mkdir()
        (family / "source.toml").write_text(
            "schema = 1\n"
            'name = "branchy"\n'
            "\n"
            "[source]\n"
            f'repo = "https://github.com/{OWNER}/{REPO}.git"\n'
            f'commit = "{OLD_COMMIT}"\n'
            'upstream_version = "main-d3d432da"\n'
            "submodules = []\n"
            "dep = []\n",
            encoding="utf-8",
        )
        (family / "prebuilt-cpu.toml").write_text(
            VARIANT_CPU_TEMPLATE.format(
                old_tag="main-d3d432da", old_sha=OLD_SHA, old_exe_sha=OLD_EXE_SHA,
                base=f"https://github.com/{OWNER}/{REPO}/releases/download",
                revision=1,
            ),
            encoding="utf-8",
        )
        code, _out, err = self.run_main(["branch-like", "--recipes-dir", str(self.root)])
        self.assertEqual(code, 1)
        self.assertIn("tag-tracked", err)
        self.assertEqual(self.asset_transport.calls, [])

    def test_up_to_date_is_noop(self):
        family = self.write_family(pinned_tag=NEW_TAG, pinned_commit=NEW_COMMIT)
        before = self.snapshot(family)
        report_path = self.root / "report.json"

        code, out, _err = self.run_main(
            [FAMILY, "--recipes-dir", str(self.root), "--out-report", str(report_path)]
        )
        self.assertEqual(code, 0)
        self.assertIn("already up-to-date", out)
        self.assertEqual(self.asset_transport.calls, [])
        self.assertEqual(self.snapshot(family), before)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "up-to-date")
        self.assertEqual(report["files_changed"], [])

    def test_explicit_tag_selects_target_release(self):
        # A newer release b300 exists, but --tag b200 must select b200.
        family = self.write_family()
        b300_assets = [
            make_asset(f"llama-b300-bin-ubuntu-x64.tar.gz", 11, 1, None),
            make_asset(f"llama-b300-bin-ubuntu-vulkan-x64.tar.gz", 12, 1, None),
            make_asset(f"llama-b300-bin-ubuntu-cuda-12.8-x64.tar.gz", 13, 1, None),
            make_asset(f"cudart-llama-b300-bin-ubuntu-cuda-12.8-x64.tar.gz", 14, 1, None),
        ]
        b200_assets = [
            make_asset(ASSET_NAMES["cpu"], 1, len(self.archives["cpu"]),
                       sha256_hex(self.archives["cpu"])),
            make_asset(ASSET_NAMES["vulkan"], 2, len(self.archives["vulkan"]),
                       sha256_hex(self.archives["vulkan"])),
            make_asset(ASSET_NAMES["cuda"], 3, len(self.archives["cuda"]),
                       sha256_hex(self.archives["cuda"])),
            make_asset(ASSET_NAMES["cudart"], 4, len(self.archives["cudart"]),
                       sha256_hex(self.archives["cudart"])),
        ]
        transport = FakeTransport(
            {
                releases_url(): [
                    make_release("b300", b300_assets, "2026-12-19T00:00:00Z",
                                 prerelease=True),
                    make_release(NEW_TAG, b200_assets, "2026-12-18T12:35:20Z",
                                 prerelease=True),
                ],
                ref_url(NEW_TAG): {"object": {"sha": NEW_COMMIT, "type": "commit"}},
            }
        )

        code, _out, err = self.run_main(
            [FAMILY, "--recipes-dir", str(self.root), "--tag", NEW_TAG],
            transport=transport,
        )
        self.assertEqual(code, 0, err)
        source_text = (family / "source.toml").read_text(encoding="utf-8")
        self.assertIn('upstream_version = "b200"', source_text)
        self.assertNotIn("b300", source_text)
        cpu_text = (family / "prebuilt-cpu.toml").read_text(encoding="utf-8")
        self.assertIn(f'"{DOWNLOAD_BASE}/{ASSET_NAMES["cpu"]}",', cpu_text)
        self.validate_all(family)

    def test_wrapper_script_delegates(self):
        proc = subprocess.run(
            ["bash", str(WRAPPER), "--help"], capture_output=True, text=True
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("update-prebuilt-recipe", proc.stdout)
        self.assertIn("--dry-run", proc.stdout)
        self.assertIn("--verify-elf", proc.stdout)

    def test_single_line_urls_and_license_files_surgical_update(self):
        # Regression test for mistral.rs prebuilt-cuda132-sm*.toml: recipes
        # with single-line `urls = ["..."]` and `license_files = []` must
        # update cleanly instead of failing with "could not locate urls".
        raw = (
            'revision = 1\n'
            'variant = "prebuilt-cuda132-sm100"\n'
            'mode = "prebuilt"\n'
            'patches = []\n\n'
            '[prebuilt] # inline comment\n'
            'urls = ["https://example.invalid/v0.9.5/app.tar.gz"]\n'
            'sha256 = "' + "0" * 64 + '"\n'
            'archive_format = "tar.gz"\n'
            'executable_path = "mistralrs"\n'
            'executable_sha256 = "' + "1" * 64 + '"\n\n'
            '[package]\n'
            'executable = "mistralrs"\n'
            'adapter = "mistralrs"\n'
            'adapter_version = 1\n'
            'upstream_license = "MIT"\n'
            'license_files = []\n'
        )
        updated = update_prebuilt._update_variant_toml(
            raw,
            label="prebuilt-cuda132-sm100.toml",
            revision=1,
            prebuilt_plan={
                "urls": ["https://example.invalid/v0.9.6/app.tar.gz"],
                "sha256": "a" * 64,
                "executable_path": "mistralrs",
                "executable_sha256": "b" * 64,
            },
            companion_plans=[],
            license_files=[],
            old_tag="v0.9.5",
            new_tag="v0.9.6",
        )
        self.assertIn('urls = ["https://example.invalid/v0.9.6/app.tar.gz"]', updated)
        self.assertIn('sha256 = "' + "a" * 64 + '"', updated)
        self.assertIn("license_files = []", updated)

    def test_extract_zip_handles_directory_entries(self):
        import zipfile

        tmp = Path(tempfile.mkdtemp(prefix="test-zip-dir-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        zpath = tmp / "pkg.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("bin/", "")
            zf.writestr("bin/sd-server", b"hello")
        dest = tmp / "out"
        dest.mkdir()
        update_prebuilt._extract_zip(zpath, dest)
        self.assertEqual((dest / "bin" / "sd-server").read_bytes(), b"hello")


if __name__ == "__main__":
    unittest.main()