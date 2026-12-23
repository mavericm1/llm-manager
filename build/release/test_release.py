#!/usr/bin/env python3
"""0H release automation tests (build/release): packaging, SBOM, snapshots.

Runnable via:
    nix develop --command python3 -m unittest discover -s build/release -v

Fully offline: every test builds a SYNTHETIC verified staged artifact in a
temporary directory (fake executable bytes + frozen-contract meta.json /
manifest.unsigned.json for the pinned llama.cpp commit), runs the real
0H entrypoints (scripts/package-engine.sh -> build/release/package.py and
scripts/sign-snapshot.sh -> build/release/snapshot.py) against it, and
verifies the outputs. The snapshot tests sign with an EPHEMERAL Minisign
keypair generated under /tmp/opencode and deleted in tearDown — no private
key is ever committed or left behind — and validate end-to-end with the
frozen 0B validator (registry/schema/v1/validate-registry.py, exit 0).

Coverage (per the 0H workstream brief):
  1. Packaging happy path on a synthetic verified staged build: deterministic
     .tar.zst (building twice yields identical SHA-256), clean archive
     entries (zero symlinks, zero '..', fixed mtime/owner), SPDX 2.3 JSON
     SBOM with the 0F §8.2 aggregate license expression and component
     packages, 0F §8.1 notices bundled, .artifact.json valid.
  2. Hard Gate B: HOLD target (cuda12) and unlisted target are REFUSED.
  3. Hard Gate A: passed: false gate report and mismatched
     executable_sha256 are REFUSED.
  4. Snapshot assembly + ephemeral Minisign signing + multi-mirror
     --url-base + --revoke + end-to-end validation with 0B's
     validate-registry.py (asserts exit 0).
  5. mode == "prebuilt" artifact packaging/assembly preserves upstream
     HTTPS urls without re-archiving.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

# Keep the test run from littering build/release with __pycache__.
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_SH = REPO_ROOT / "scripts" / "package-engine.sh"
SIGN_SH = REPO_ROOT / "scripts" / "sign-snapshot.sh"
PREBUILT_ARTIFACTS_SH = REPO_ROOT / "scripts" / "prebuilt-artifacts.sh"
PUBLISH_STATUS = REPO_ROOT / "docs" / "licensing" / "publish-status.json"
NOTICES_DIR = REPO_ROOT / "docs" / "licensing" / "notices"
VALIDATE_REGISTRY = REPO_ROOT / "registry" / "schema" / "v1" / "validate-registry.py"
VALIDATE_RECIPE = REPO_ROOT / "recipes" / "schema" / "v1" / "validate-recipe.py"

# The frozen 0A llama.cpp pin (recipes/llama.cpp/source.toml). The SBOM
# component inventory in package.py is keyed by exactly this commit.
PINNED_COMMIT = "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e"
UPSTREAM_VERSION = "b13449"
RECIPE_REVISION = 1

# Deterministic SOURCE_DATE_EPOCH used by the packaging tests
# (2025-12-17T00:00:00Z).
EPOCH = 1765929600

EXE_BYTES = b"synthetic fake llama-server executable bytes for 0H tests\n" * 64
EXE_SHA256 = hashlib.sha256(EXE_BYTES).hexdigest()
RECIPE_SHA256 = hashlib.sha256(b"synthetic canonical merged recipe JSON").hexdigest()
FLAKE_LOCK_SHA256 = hashlib.sha256(b"synthetic flake.lock bytes").hexdigest()

# 0F §8.2 aggregate root licenseConcluded (verbatim expectation).
EXPECTED_AGGREGATE_LICENSE = (
    "MIT AND GPL-3.0-or-later WITH GCC-exception-3.1 AND (MIT OR Apache-2.0) "
    "AND (Unlicense OR MIT-0) AND MIT AND MIT AND Unlicense "
    "AND (LicenseRef-public-domain AND MIT)"
)

REQUIRED_TOOLCHAIN_NOTICES = (
    "musl-COPYRIGHT-1.2.6.txt",
    "gcc-runtime-library-exception-3.1.txt",
    "NOTICE-gcc-runtime-libraries.md",
    "miniaudio-dual-license-notice.txt",
    "sheredom-subprocess-unlicense.txt",
    "GPL-3.0.txt",
)

# Synthetic byte size of the upstream prebuilt asset recorded by the 0C
# driver as prebuilt.asset_size (deliberately != len(EXE_BYTES) so the
# tests prove the artifact 'size' comes from asset_size, not the fallback).
PREBUILT_ASSET_SIZE = 3141592


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class ReleaseTestBase(unittest.TestCase):
    """Shared fixtures: synthetic staged builds, gate reports, runners."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="0h-release-test-"))
        self.key_dir: Path | None = None

    def tearDown(self) -> None:
        # Delete ephemeral Minisign keys IMMEDIATELY (never leave a .sec
        # anywhere, per the 0H brief and AGENTGUIDE.md §4).
        if self.key_dir is not None and self.key_dir.exists():
            shutil.rmtree(self.key_dir)
        if self.tmp.exists():
            shutil.rmtree(self.tmp)

    # -- synthetic staged build ------------------------------------------

    def make_staged(self, *, variant: str = "cpu-generic", mode: str = "build",
                    backend: str = "cpu", linkage: str = "fully-static",
                    prebuilt_asset_size: int | None = PREBUILT_ASSET_SIZE) -> dict:
        """Create a recipe-schema §10 staged directory and return the manifest.

        prebuilt_asset_size: value recorded by the 0C prebuilt driver as
        prebuilt.asset_size; None simulates a legacy fragment without it."""
        staged = self.tmp / "staged" / variant
        licenses = staged / "licenses"
        licenses.mkdir(parents=True)
        for name in ("LICENSE", "LICENSE-jsonhpp", "LICENSE-shaderc"):
            (licenses / name).write_bytes(f"synthetic {name} license text\n".encode())
        exe = staged / "llama-server"
        exe.write_bytes(EXE_BYTES)
        os.chmod(exe, 0o755)

        manifest = {
            "schema": 1,
            "name": "llama.cpp",
            "variant": variant,
            "upstream_version": UPSTREAM_VERSION,
            "commit": PINNED_COMMIT,
            "recipe_revision": RECIPE_REVISION,
            "mode": mode,
            "adapter": "llama-server",
            "adapter_version": 1,
            "executable": "llama-server",
            "os": "linux",
            "arch": "x86_64",
            "backend": backend,
            "linkage": linkage,
            "cpu_features": [],
            "formats": ["gguf"],
            "executable_sha256": EXE_SHA256,
            "executable_size": len(EXE_BYTES),
            "license_files": ["LICENSE", "licenses/LICENSE-jsonhpp",
                              "licenses/LICENSE-shaderc"],
        }
        if linkage == "driver-dependent":
            manifest["glibc_min"] = "2.28"
        if backend == "cuda":
            manifest["cuda"] = {
                "toolkit_version": "12.6.3",
                "min_driver_version": "525.60.13",
                "sm_targets": ["75", "80", "86", "89", "90"],
                "ptx_targets": ["90"],
            }

        meta = {
            "schema": 1,
            "name": "llama.cpp",
            "variant": variant,
            "recipe_revision": RECIPE_REVISION,
            "mode": mode,
            "recipe_sha256": RECIPE_SHA256,
            "upstream_version": UPSTREAM_VERSION,
            "commit": PINNED_COMMIT,
            "submodules": [],
            "dep": [],
            "patches": [],
            "outputs": [{"path": "llama-server", "sha256": EXE_SHA256,
                         "size": len(EXE_BYTES)}],
        }
        if mode == "build":
            meta.update({
                "driver": "cmake",
                "toolchain": "nix:pkgsStatic" if linkage == "fully-static" else None,
                "image": None if linkage == "fully-static"
                else "registry.example/cuda@sha256:" + "0" * 64,
                "args": [],
                "targets": ["llama-server"],
                "environment": {
                    "flake_lock_digest": FLAKE_LOCK_SHA256,
                    "compiler": "x86_64-unknown-linux-musl-g++ (GCC) 16.2.0",
                    "cmake_version": "cmake version 4.5.0",
                    "cuda_version": None,
                    "container_digest": None,
                    "source_date_epoch": EPOCH,
                },
                "prebuilt": None,
            })
        else:
            prebuilt_fragment = {
                "urls": [
                    "https://github.com/example/example-engine/releases/download/"
                    "v1.2.3/example-engine-1.2.3-linux-x86_64.tar.zst",
                    "https://mirror.example.org/example-engine/v1.2.3/"
                    "example-engine-1.2.3-linux-x86_64.tar.zst",
                ],
                "sha256": sha256_bytes(b"synthetic upstream prebuilt asset"),
                "archive_format": "tar.zst",
                "executable_path": "llama-server",
                "executable_sha256": EXE_SHA256,
                "source": "local-file",
            }
            if prebuilt_asset_size is not None:
                prebuilt_fragment["asset_size"] = prebuilt_asset_size
            meta.update({
                "driver": None,
                "toolchain": None,
                "image": None,
                "args": [],
                "targets": [],
                "environment": None,
                "prebuilt": prebuilt_fragment,
            })

        write_json(staged / "manifest.unsigned.json", manifest)
        write_json(staged / "meta.json", meta)
        return manifest

    def make_gate_report(self, manifest: dict, *, passed: bool = True,
                         exe_sha256: str | None = None,
                         variant: str | None = None) -> Path:
        report = {
            "schema": 1,
            "name": manifest["name"],
            "variant": variant if variant is not None else manifest["variant"],
            "upstream_version": UPSTREAM_VERSION,
            "commit": PINNED_COMMIT,
            "recipe_revision": RECIPE_REVISION,
            "linkage": manifest["linkage"],
            "backend": manifest["backend"],
            "arch": "x86_64",
            "cpu_features": [],
            "executable": "llama-server",
            "executable_sha256": exe_sha256 if exe_sha256 is not None else EXE_SHA256,
            "executable_size": len(EXE_BYTES),
            "generated_at": "2026-12-17T00:00:00Z",
            "passed": passed,
            "gates": [],
        }
        path = self.tmp / "gate-report.json"
        write_json(path, report)
        return path

    # -- runners -----------------------------------------------------------

    def run_package(self, staged: Path, gate_report: Path, out_dir: Path,
                    *, epoch: int = EPOCH) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                str(PACKAGE_SH), str(staged),
                "--gate-report", str(gate_report),
                "--out-dir", str(out_dir),
                "--publish-status", str(PUBLISH_STATUS),
                "--notices-dir", str(NOTICES_DIR),
                "--source-date-epoch", str(epoch),
            ],
            capture_output=True, text=True, timeout=300,
        )

    def run_sign(self, artifact_paths: list[Path], out: Path, *,
                 channel: str = "stable", snapshot: int = 1,
                 url_bases: list[str] | None = None, ttl_days: int = 30,
                 revokes: list[str] | None = None,
                 sign: bool = True,
                 now: str = "2026-12-17T00:00:00Z") -> subprocess.CompletedProcess:
        argv = [
            str(SIGN_SH),
            "--channel", channel,
            "--snapshot", str(snapshot),
            "--out", str(out),
            "--ttl-days", str(ttl_days),
        ]
        for base in url_bases or []:
            argv += ["--url-base", base]
        for digest in revokes or []:
            argv += ["--revoke", digest]
        if sign:
            self.make_minisign_keys()
            argv += ["--secret-key", str(self.sec), "--pubkey", str(self.pub)]
        if now is not None:
            argv += ["--now", now]
        argv += [str(p) for p in artifact_paths]
        return subprocess.run(argv, capture_output=True, text=True, timeout=300)

    def make_minisign_keys(self) -> None:
        """Ephemeral TEST-ONLY Minisign keypair under /tmp/opencode.

        Deleted in tearDown immediately after the test — never committed,
        never left on disk (registry testdata README policy)."""
        if self.key_dir is not None:
            return
        os.makedirs("/tmp/opencode", exist_ok=True)
        self.key_dir = Path(tempfile.mkdtemp(prefix="0h-keys-", dir="/tmp/opencode"))
        self.sec = self.key_dir / "test-signing.sec"
        self.pub = self.key_dir / "test-signing.pub"
        proc = subprocess.run(
            ["minisign", "-GEW", "-f", "-p", str(self.pub), "-s", str(self.sec)],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"minisign keygen failed: {proc.stderr}")

    @staticmethod
    def read_archive(path: Path) -> tuple[dict[str, tarfile.TarInfo], dict[str, bytes]]:
        """Decompress a .tar.zst with zstd and return (members, file contents)."""
        proc = subprocess.run(
            ["zstd", "-d", "-q", "-c", str(path)],
            capture_output=True, timeout=120,
        )
        assert proc.returncode == 0, f"zstd decompression failed: {proc.stderr!r}"
        with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tf:
            members = tf.getmembers()
            contents = {m.name: tf.extractfile(m).read() for m in members if m.isfile()}
        return {m.name: m for m in members}, contents


# --------------------------------------------------------------------------
# 1. Packaging happy path (mode == "build")
# --------------------------------------------------------------------------


class TestPackageHappyPath(ReleaseTestBase):
    def base_name(self, variant: str = "cpu-generic") -> str:
        return f"llama.cpp-{variant}-{UPSTREAM_VERSION}-r{RECIPE_REVISION}-linux-x86_64"

    def test_deterministic_archive_sbom_and_artifact(self) -> None:
        manifest = self.make_staged(variant="cpu-generic")
        gate_report = self.make_gate_report(manifest)

        out1 = self.tmp / "out1"
        out2 = self.tmp / "out2"
        proc1 = self.run_package(self.tmp / "staged" / "cpu-generic", gate_report, out1)
        self.assertEqual(proc1.returncode, 0, proc1.stderr)
        # Building twice yields byte-identical outputs (determinism).
        proc2 = self.run_package(self.tmp / "staged" / "cpu-generic", gate_report, out2)
        self.assertEqual(proc2.returncode, 0, proc2.stderr)

        base = self.base_name()
        archive1 = out1 / f"{base}.tar.zst"
        archive2 = out2 / f"{base}.tar.zst"
        self.assertTrue(archive1.is_file())
        self.assertEqual(
            sha256_bytes(archive1.read_bytes()),
            sha256_bytes(archive2.read_bytes()),
            "two packaging runs must produce identical .tar.zst bytes",
        )
        sbom1 = (out1 / f"{base}.spdx.json").read_bytes()
        sbom2 = (out2 / f"{base}.spdx.json").read_bytes()
        self.assertEqual(sbom1, sbom2, "SBOM bytes must be deterministic")
        artifact1 = (out1 / f"{base}.artifact.json").read_bytes()
        artifact2 = (out2 / f"{base}.artifact.json").read_bytes()
        self.assertEqual(artifact1, artifact2, ".artifact.json must be deterministic")

        # Refuses to overwrite existing outputs.
        proc3 = self.run_package(self.tmp / "staged" / "cpu-generic", gate_report, out1)
        self.assertNotEqual(proc3.returncode, 0)
        self.assertIn("refusing to overwrite", proc3.stderr)

        # -- archive entries: clean, deterministic metadata ---------------
        members, contents = self.read_archive(archive1)
        expected_names = {
            "llama-server", "manifest.unsigned.json", "meta.json", "sbom.spdx.json",
            "licenses",
            "licenses/LICENSE", "licenses/LICENSE-jsonhpp", "licenses/LICENSE-shaderc",
        } | {f"licenses/{n}" for n in REQUIRED_TOOLCHAIN_NOTICES}
        self.assertEqual(set(members), expected_names)
        for name, member in members.items():
            self.assertFalse(member.issym(), f"symlink in archive: {name}")
            self.assertFalse(member.islnk(), f"hardlink in archive: {name}")
            self.assertTrue(member.isdir() or member.isreg(),
                            f"non-regular archive entry: {name}")
            self.assertNotIn("..", name.split("/"), f"traversal in archive: {name}")
            self.assertFalse(name.startswith("/"), f"absolute path in archive: {name}")
            self.assertEqual(member.mtime, EPOCH, f"non-fixed mtime: {name}")
            self.assertEqual(member.uid, 0, f"non-zero uid: {name}")
            self.assertEqual(member.gid, 0, f"non-zero gid: {name}")
            self.assertEqual(member.uname, "", f"non-empty uname: {name}")
            self.assertEqual(member.gname, "", f"non-empty gname: {name}")
        self.assertEqual(members["llama-server"].mode, 0o755)
        self.assertEqual(contents["llama-server"], EXE_BYTES)

        # -- notices bundled verbatim (0F §8.1) ---------------------------
        for notice in REQUIRED_TOOLCHAIN_NOTICES:
            self.assertIn(f"licenses/{notice}", contents)
            self.assertEqual(
                contents[f"licenses/{notice}"],
                (NOTICES_DIR / notice).read_bytes(),
                f"notice {notice} must be bundled verbatim",
            )
        self.assertEqual(contents["licenses/LICENSE"],
                         (self.tmp / "staged" / "cpu-generic" / "licenses" / "LICENSE").read_bytes())

        # -- SBOM: SPDX 2.3 with the 0F §8.2 structure --------------------
        sbom = json.loads(sbom1.decode())
        self.assertEqual(sbom["spdxVersion"], "SPDX-2.3")
        self.assertEqual(sbom["dataLicense"], "CC0-1.0")
        self.assertEqual(sbom["SPDXID"], "SPDXRef-DOCUMENT")
        self.assertEqual(sbom["name"], "llm-manager-llama.cpp-cpu-generic-b13449-r1")
        self.assertIn("cpu-generic", sbom["documentNamespace"])
        self.assertIn(EXE_SHA256, sbom["documentNamespace"])
        self.assertEqual(sbom["creationInfo"]["creators"],
                         ["Organization: llm-manager (0H release job)"])
        self.assertEqual(sbom["creationInfo"]["created"], "2025-12-17T00:00:00Z")
        self.assertTrue(sbom["creationInfo"]["licenseListVersion"])
        # The SBOM inside the archive is byte-identical to the published one.
        self.assertEqual(contents["sbom.spdx.json"], sbom1)

        packages = {p["SPDXID"]: p for p in sbom["packages"]}
        root = packages.get("SPDXRef-Package-llama-server")
        self.assertIsNotNone(root, "root package missing")
        self.assertEqual(root["name"], "llama-server")
        self.assertEqual(root["versionInfo"], "b13449-r1")
        self.assertEqual(root["downloadLocation"], "NONE")
        self.assertEqual(root["licenseConcluded"], EXPECTED_AGGREGATE_LICENSE,
                         "root licenseConcluded must be the 0F §8.2 aggregate")
        self.assertEqual(root["licenseDeclared"], "NOASSERTION")
        self.assertEqual(root["checksum"],
                         [{"algorithm": "SHA256", "checksumValue": EXE_SHA256}])
        self.assertFalse(root["filesAnalyzed"])

        gcc = packages.get("SPDXRef-Package-gcc-runtime")
        self.assertIsNotNone(gcc, "gcc-runtime package missing")
        self.assertEqual(gcc["licenseConcluded"], "GPL-3.0-or-later WITH GCC-exception-3.1")
        self.assertEqual(gcc["licenseDeclared"], "GPL-3.0-or-later WITH GCC-exception-3.1")
        musl = packages.get("SPDXRef-Package-musl")
        self.assertEqual(musl["licenseConcluded"], "MIT")
        self.assertIn("patches", musl.get("sourceInfo", ""))
        for suffix, expression in (
            ("llama-cpp-src", "MIT"),
            ("wuffs", "(MIT OR Apache-2.0)"),
            ("miniaudio", "(Unlicense OR MIT-0)"),
            ("cpp-httplib", "MIT"),
            ("nlohmann-json", "MIT"),
            ("sheredom-subprocess", "Unlicense"),
            ("hash-sha256", "LicenseRef-public-domain AND MIT"),
        ):
            pkg = packages.get(f"SPDXRef-Package-{suffix}")
            self.assertIsNotNone(pkg, f"component package {suffix} missing")
            self.assertEqual(pkg["licenseConcluded"], expression)
            self.assertFalse(pkg["filesAnalyzed"])

        describes = [r for r in sbom["relationships"] if r["relationshipType"] == "DESCRIBES"]
        self.assertEqual(len(describes), 1)
        self.assertEqual(describes[0]["spdxElementId"], "SPDXRef-DOCUMENT")
        self.assertEqual(describes[0]["relatedSpdxElement"], "SPDXRef-Package-llama-server")
        static_links = [r for r in sbom["relationships"]
                        if r["relationshipType"] == "STATIC_LINK"]
        self.assertEqual(len(static_links), len(sbom["packages"]) - 1)
        for rel in static_links:
            self.assertEqual(rel["spdxElementId"], "SPDXRef-Package-llama-server")
            self.assertIn("symbol audit", rel.get("relationshipComment", ""))

        # -- .artifact.json: exact 0B entry fields ------------------------
        artifact = json.loads(artifact1.decode())
        self.assertEqual(artifact["name"], "llama.cpp")
        self.assertEqual(artifact["variant"], "cpu-generic")
        self.assertEqual(artifact["upstream_version"], UPSTREAM_VERSION)
        self.assertEqual(artifact["commit"], PINNED_COMMIT)
        self.assertEqual(artifact["recipe_revision"], RECIPE_REVISION)
        self.assertEqual(artifact["mode"], "build")
        self.assertEqual(artifact["adapter"], "llama-server")
        self.assertEqual(artifact["adapter_version"], 1)
        self.assertEqual(artifact["executable"], "llama-server")
        self.assertEqual(artifact["os"], "linux")
        self.assertEqual(artifact["arch"], "x86_64")
        self.assertEqual(artifact["backend"], "cpu")
        self.assertEqual(artifact["linkage"], "fully-static")
        self.assertEqual(artifact["cpu_features"], [])
        self.assertEqual(artifact["formats"], ["gguf"])
        self.assertNotIn("glibc_min", artifact)
        self.assertNotIn("cuda", artifact)
        self.assertNotIn("vulkan", artifact)
        self.assertIsNone(artifact["supported_architectures"])
        self.assertEqual(artifact["features"], ["chat", "completions"])
        self.assertEqual(artifact["archive_format"], "tar.zst")
        self.assertEqual(artifact["executable_path"], "llama-server")
        self.assertEqual(artifact["sha256"], sha256_bytes(archive1.read_bytes()))
        self.assertEqual(artifact["size"], archive1.stat().st_size)
        self.assertEqual(artifact["executable_sha256"], EXE_SHA256)
        self.assertEqual(artifact["archive_filename"], f"{base}.tar.zst")
        self.assertEqual(
            artifact["provenance"],
            {
                "recipe_sha256": RECIPE_SHA256,
                "flake_lock_sha256": FLAKE_LOCK_SHA256,
                "sbom_sha256": sha256_bytes(sbom1),
            },
        )


# --------------------------------------------------------------------------
# 2. Hard Gate B — redistribution status (0F §8.3)
# --------------------------------------------------------------------------


class TestPackageGateB(ReleaseTestBase):
    def test_hold_target_cuda12_is_refused(self) -> None:
        manifest = self.make_staged(variant="cuda12", backend="cuda",
                                    linkage="driver-dependent")
        gate_report = self.make_gate_report(manifest)
        out_dir = self.tmp / "out"
        proc = self.run_package(self.tmp / "staged" / "cuda12", gate_report, out_dir)
        self.assertNotEqual(proc.returncode, 0, "HOLD target must be refused")
        self.assertIn("Hard Gate B", proc.stderr)
        self.assertIn("HOLD", proc.stderr)
        self.assertIn("redistribution-review", proc.stderr)
        self.assertEqual(list(out_dir.glob("*")) if out_dir.exists() else [], [])

    def test_unlisted_target_is_refused(self) -> None:
        manifest = self.make_staged(variant="cpu-avx512")
        gate_report = self.make_gate_report(manifest)
        out_dir = self.tmp / "out"
        proc = self.run_package(self.tmp / "staged" / "cpu-avx512", gate_report, out_dir)
        self.assertNotEqual(proc.returncode, 0, "unlisted target must be refused")
        self.assertIn("Hard Gate B", proc.stderr)
        self.assertIn("cpu-avx512", proc.stderr)
        self.assertIn("not listed", proc.stderr)
        self.assertEqual(list(out_dir.glob("*")) if out_dir.exists() else [], [])


# --------------------------------------------------------------------------
# 3. Hard Gate A — verification evidence
# --------------------------------------------------------------------------


class TestPackageGateA(ReleaseTestBase):
    def test_failed_gate_report_is_refused(self) -> None:
        manifest = self.make_staged()
        gate_report = self.make_gate_report(manifest, passed=False)
        out_dir = self.tmp / "out"
        proc = self.run_package(self.tmp / "staged" / "cpu-generic", gate_report, out_dir)
        self.assertNotEqual(proc.returncode, 0, "passed:false must be refused")
        self.assertIn("Hard Gate A", proc.stderr)
        self.assertEqual(list(out_dir.glob("*")) if out_dir.exists() else [], [])

    def test_mismatched_executable_sha256_is_refused(self) -> None:
        manifest = self.make_staged()
        gate_report = self.make_gate_report(manifest, exe_sha256=sha256_bytes(b"different bytes"))
        out_dir = self.tmp / "out"
        proc = self.run_package(self.tmp / "staged" / "cpu-generic", gate_report, out_dir)
        self.assertNotEqual(proc.returncode, 0, "mismatched sha256 must be refused")
        self.assertIn("Hard Gate A", proc.stderr)
        self.assertEqual(list(out_dir.glob("*")) if out_dir.exists() else [], [])

    def test_tampered_staged_executable_is_refused(self) -> None:
        manifest = self.make_staged()
        gate_report = self.make_gate_report(manifest)
        # Tamper the staged executable AFTER the gate report was produced.
        (self.tmp / "staged" / "cpu-generic" / "llama-server").write_bytes(b"tampered!")
        out_dir = self.tmp / "out"
        proc = self.run_package(self.tmp / "staged" / "cpu-generic", gate_report, out_dir)
        self.assertNotEqual(proc.returncode, 0, "tampered executable must be refused")
        self.assertEqual(list(out_dir.glob("*")) if out_dir.exists() else [], [])

    def test_gate_report_for_different_target_is_refused(self) -> None:
        manifest = self.make_staged(variant="cpu-generic")
        gate_report = self.make_gate_report(manifest, variant="cpu-avx2")
        out_dir = self.tmp / "out"
        proc = self.run_package(self.tmp / "staged" / "cpu-generic", gate_report, out_dir)
        self.assertNotEqual(proc.returncode, 0, "report for another target must be refused")
        self.assertIn("Hard Gate A", proc.stderr)
        self.assertEqual(list(out_dir.glob("*")) if out_dir.exists() else [], [])

    def test_missing_gate_report_is_refused(self) -> None:
        manifest = self.make_staged()
        out_dir = self.tmp / "out"
        proc = self.run_package(self.tmp / "staged" / "cpu-generic",
                                self.tmp / "nonexistent-report.json", out_dir)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(list(out_dir.glob("*")) if out_dir.exists() else [], [])


# --------------------------------------------------------------------------
# 4. Prebuilt asset_size provenance (0C records prebuilt.asset_size; 0H
#    reads it cleanly — no stderr fallback warning when present)
# --------------------------------------------------------------------------


class TestPrebuiltAssetSize(ReleaseTestBase):
    def package_prebuilt(self, variant: str = "cpu-generic") -> subprocess.CompletedProcess:
        staged = self.tmp / "staged" / variant
        manifest = json.loads(
            (staged / "manifest.unsigned.json").read_text(encoding="utf-8")
        )
        gate_report = self.make_gate_report(manifest)
        out_dir = self.tmp / f"out-{variant}"
        return self.run_package(staged, gate_report, out_dir)

    def rewrite_prebuilt_meta(self, variant: str, mutate) -> None:
        meta_path = self.tmp / "staged" / variant / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        mutate(meta["prebuilt"])
        write_json(meta_path, meta)

    def artifact_for(self, variant: str = "cpu-generic") -> dict:
        path = (
            self.tmp / f"out-{variant}"
            / f"llama.cpp-{variant}-{UPSTREAM_VERSION}-r{RECIPE_REVISION}-linux-x86_64.artifact.json"
        )
        return json.loads(path.read_text(encoding="utf-8"))

    def test_recorded_asset_size_is_used_without_warning(self) -> None:
        self.make_staged(variant="cpu-generic", mode="prebuilt")
        proc = self.package_prebuilt()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("WARNING", proc.stderr,
                         "a recorded prebuilt.asset_size must not trigger the fallback warning")
        self.assertEqual(self.artifact_for()["size"], PREBUILT_ASSET_SIZE)

    def test_malformed_asset_size_is_refused(self) -> None:
        self.make_staged(variant="cpu-generic", mode="prebuilt")
        self.rewrite_prebuilt_meta("cpu-generic", lambda p: p.update({"asset_size": "huge"}))
        proc = self.package_prebuilt()
        self.assertNotEqual(proc.returncode, 0, "malformed asset_size must be refused")
        self.assertIn("asset_size", proc.stderr)
        self.assertEqual(
            list((self.tmp / "out-cpu-generic").glob("*"))
            if (self.tmp / "out-cpu-generic").exists() else [],
            [],
            "no outputs may be written for a malformed asset_size",
        )

    def test_legacy_fragment_without_asset_size_falls_back_with_warning(self) -> None:
        self.make_staged(variant="cpu-generic", mode="prebuilt")
        self.rewrite_prebuilt_meta("cpu-generic", lambda p: p.pop("asset_size", None))
        proc = self.package_prebuilt()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("WARNING", proc.stderr,
                      "legacy fragments without asset_size must warn loudly")
        self.assertEqual(self.artifact_for()["size"], len(EXE_BYTES),
                         "legacy fallback size is the executable size")


# --------------------------------------------------------------------------
# 5. Snapshot assembly + ephemeral Minisign signing + 0B validation
# --------------------------------------------------------------------------


class TestSnapshot(ReleaseTestBase):
    def package_build_mode(self) -> Path:
        manifest = self.make_staged(variant="cpu-generic")
        gate_report = self.make_gate_report(manifest)
        out_dir = self.tmp / "out"
        proc = self.run_package(self.tmp / "staged" / "cpu-generic", gate_report, out_dir)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return out_dir / f"llama.cpp-cpu-generic-{UPSTREAM_VERSION}-r{RECIPE_REVISION}-linux-x86_64.artifact.json"

    def test_build_snapshot_multi_mirror_signing_and_validation(self) -> None:
        artifact = self.package_build_mode()
        revoked = sha256_bytes(b"revoked archive digest")
        snap = self.tmp / "engines-stable-s1.json"
        proc = self.run_sign(
            [artifact], snap,
            channel="stable", snapshot=1,
            url_bases=["https://origin.example/dl", "https://mirror.example/dl/"],
            ttl_days=30,
            revokes=[revoked],
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

        snapshot = json.loads(snap.read_text(encoding="utf-8"))
        self.assertEqual(snapshot["schema"], 1)
        self.assertEqual(snapshot["channel"], "stable")
        self.assertEqual(snapshot["snapshot"], 1)
        self.assertEqual(snapshot["published_at"], "2026-12-17T00:00:00Z")
        self.assertEqual(snapshot["expires"], "2027-01-16T00:00:00Z")
        self.assertEqual(snapshot["revoked_sha256"], [revoked])
        self.assertEqual(len(snapshot["artifacts"]), 1)
        entry = snapshot["artifacts"][0]
        archive_filename = f"llama.cpp-cpu-generic-{UPSTREAM_VERSION}-r{RECIPE_REVISION}-linux-x86_64.tar.zst"
        self.assertEqual(
            entry["urls"],
            [
                f"https://origin.example/dl/{archive_filename}",
                f"https://mirror.example/dl/{archive_filename}",
            ],
            "multi-mirror --url-base must produce one URL per base",
        )
        self.assertEqual(entry["mode"], "build")
        self.assertEqual(entry["provenance"]["flake_lock_sha256"], FLAKE_LOCK_SHA256)
        self.assertIsNone(entry["supported_architectures"])
        self.assertEqual(entry["features"], ["chat", "completions"])

        # Detached Minisign signature exists over the exact snapshot bytes.
        sig = snap.with_name(snap.name + ".minisig")
        self.assertTrue(sig.is_file(), "missing .minisig")
        self.assertIn("llm-manager signed registry snapshot", sig.read_text())

        # End-to-end validation with 0B's frozen validator (asserts exit 0).
        validate = subprocess.run(
            [
                sys.executable, str(VALIDATE_REGISTRY),
                "--index", str(snap), "--sig", str(sig),
                "--pubkey", str(self.pub),
                "--channel", "stable",
                "--now", "2026-12-17T00:00:00Z",
            ],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(validate.returncode, 0, f"validate-registry.py failed:\n{validate.stderr}")
        summary = json.loads(validate.stdout)
        self.assertEqual(summary["snapshot_sha256"], sha256_bytes(snap.read_bytes()))
        self.assertEqual(summary["artifact_count"], 1)
        self.assertEqual(summary["active_artifact_count"], 1)

    def test_prebuilt_snapshot_preserves_upstream_urls(self) -> None:
        # Package a synthetic PREBUILT staged build (gates + publish-status +
        # SBOM + artifact entry, but NO re-archiving).
        manifest = self.make_staged(variant="cpu-avx2", mode="prebuilt")
        gate_report = self.make_gate_report(manifest)
        out_dir = self.tmp / "out-prebuilt"
        proc = self.run_package(self.tmp / "staged" / "cpu-avx2", gate_report, out_dir)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        # Clean prebuilt.asset_size read: no stderr fallback warning.
        self.assertNotIn("WARNING", proc.stderr)
        self.assertNotIn("asset_size", proc.stderr)

        # Prebuilt-first policy: no .tar.zst is produced.
        self.assertEqual(list(out_dir.glob("*.tar.zst")), [])
        prebuilt = json.loads(
            (self.tmp / "staged" / "cpu-avx2" / "meta.json").read_text(encoding="utf-8")
        )["prebuilt"]
        artifact_path = out_dir / f"llama.cpp-cpu-avx2-{UPSTREAM_VERSION}-r{RECIPE_REVISION}-linux-x86_64.artifact.json"
        self.assertTrue(artifact_path.is_file())
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        self.assertEqual(artifact["mode"], "prebuilt")
        self.assertEqual(
            artifact["urls"], prebuilt["urls"],
            "prebuilt artifact must point at the verified upstream URLs",
        )
        self.assertEqual(artifact["sha256"], prebuilt["sha256"],
                         "prebuilt artifact sha256 must be the pinned upstream asset digest")
        self.assertEqual(artifact["archive_format"], "tar.zst")
        self.assertEqual(artifact["executable_path"], "llama-server")
        self.assertEqual(artifact["executable_sha256"], EXE_SHA256)
        self.assertEqual(
            artifact["size"], PREBUILT_ASSET_SIZE,
            "artifact size must be the recorded prebuilt.asset_size, "
            "not the executable-size fallback",
        )
        self.assertNotIn("flake_lock_sha256", artifact["provenance"],
                         "prebuilt provenance must not carry flake_lock_sha256")
        self.assertIn("recipe_sha256", artifact["provenance"])
        self.assertIn("sbom_sha256", artifact["provenance"])
        # An SBOM is still produced (audits the verified upstream binary).
        sbom_path = artifact_path.with_name(artifact_path.name.replace(".artifact.json", ".spdx.json"))
        self.assertTrue(sbom_path.is_file())
        sbom = json.loads(sbom_path.read_text(encoding="utf-8"))
        self.assertEqual(sbom["spdxVersion"], "SPDX-2.3")
        root = next(p for p in sbom["packages"] if p["SPDXID"] == "SPDXRef-Package-llama-server")
        self.assertEqual(root["checksum"],
                         [{"algorithm": "SHA256", "checksumValue": EXE_SHA256}])

        # Assemble + sign + validate an experimental-channel snapshot: the
        # upstream HTTPS urls are preserved verbatim (no re-hosting).
        snap = self.tmp / "engines-experimental-s2.json"
        proc = self.run_sign(
            [artifact_path], snap,
            channel="experimental", snapshot=2,
            url_bases=None,  # prebuilt-only: no project-hosted URLs needed
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        snapshot = json.loads(snap.read_text(encoding="utf-8"))
        self.assertEqual(snapshot["channel"], "experimental")
        self.assertEqual(snapshot["snapshot"], 2)
        entry = snapshot["artifacts"][0]
        self.assertEqual(entry["mode"], "prebuilt")
        self.assertEqual(
            entry["urls"], prebuilt["urls"],
            "prebuilt snapshot entry must preserve the verified upstream URLs",
        )
        sig = snap.with_name(snap.name + ".minisig")
        validate = subprocess.run(
            [
                sys.executable, str(VALIDATE_REGISTRY),
                "--index", str(snap), "--sig", str(sig),
                "--pubkey", str(self.pub),
                "--channel", "experimental",
                "--now", "2026-12-17T00:00:00Z",
            ],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(validate.returncode, 0, f"validate-registry.py failed:\n{validate.stderr}")

    def test_hold_target_never_appears_in_snapshot(self) -> None:
        # 0F §8.3: a HOLD target must never appear in a signed registry
        # snapshot, even as experimental. Hand-craft a cuda12 artifact entry.
        artifact = {
            "name": "llama.cpp",
            "variant": "cuda12",
            "upstream_version": UPSTREAM_VERSION,
            "commit": PINNED_COMMIT,
            "recipe_revision": RECIPE_REVISION,
            "mode": "build",
            "adapter": "llama-server",
            "adapter_version": 1,
            "executable": "llama-server",
            "os": "linux",
            "arch": "x86_64",
            "backend": "cuda",
            "linkage": "driver-dependent",
            "cpu_features": [],
            "formats": ["gguf"],
            "glibc_min": "2.28",
            "cuda": {
                "toolkit_version": "12.6.3",
                "min_driver_version": "525.60.13",
                "sm_targets": ["75", "80", "86", "89", "90"],
                "ptx_targets": ["90"],
            },
            "supported_architectures": None,
            "features": ["chat", "completions"],
            "archive_format": "tar.zst",
            "executable_path": "llama-server",
            "sha256": sha256_bytes(b"synthetic cuda archive"),
            "size": 12345678,
            "executable_sha256": sha256_bytes(b"synthetic cuda executable"),
            "archive_filename": f"llama.cpp-cuda12-{UPSTREAM_VERSION}-r{RECIPE_REVISION}-linux-x86_64.tar.zst",
            "provenance": {
                "recipe_sha256": RECIPE_SHA256,
                "flake_lock_sha256": FLAKE_LOCK_SHA256,
                "sbom_sha256": sha256_bytes(b"synthetic sbom"),
            },
        }
        artifact_path = self.tmp / "cuda12.artifact.json"
        write_json(artifact_path, artifact)
        snap = self.tmp / "should-not-exist.json"
        proc = self.run_sign(
            [artifact_path], snap,
            channel="experimental", snapshot=3,
            url_bases=["https://origin.example/dl"],
            sign=False,
        )
        self.assertNotEqual(proc.returncode, 0, "HOLD target must never be signed")
        self.assertIn("HOLD", proc.stderr)
        self.assertFalse(snap.exists(), "no snapshot may be written for a HOLD target")

    def test_prebuilt_without_sbom_and_with_companions_validates(self) -> None:
        # Option 1 amendment: mode == "prebuilt" may omit provenance.sbom_sha256
        # and carry companions (split upstream runtime archives).
        artifact = {
            "name": "llama.cpp",
            "variant": "prebuilt-cuda12",
            "upstream_version": "b13494",
            "commit": "22089e2be17c78565b3a63f3d3a2285ff008f83e",
            "recipe_revision": 1,
            "mode": "prebuilt",
            "adapter": "llama-server",
            "adapter_version": 1,
            "executable": "llama-server",
            "os": "linux",
            "arch": "x86_64",
            "backend": "cuda",
            "linkage": "prebuilt-upstream",
            "glibc_min": "2.38",
            "cuda": {
                "toolkit_version": "12.8.2",
                "min_driver_version": "525.60.13",
                "sm_targets": ["86", "89", "120a"],
                "ptx_targets": ["50", "61", "70", "75", "80", "90"],
            },
            "cpu_features": [],
            "formats": ["gguf"],
            "supported_architectures": None,
            "features": ["chat", "completions"],
            "archive_format": "tar.gz",
            "executable_path": "llama-b13494/llama-server",
            "sha256": sha256_bytes(b"synthetic upstream cuda archive"),
            "size": 98765432,
            "executable_sha256": EXE_SHA256,
            "urls": [
                "https://github.com/ggml-org/llama.cpp/releases/download/b13494/llama-b13494-bin-ubuntu-cuda-12.8-x64.tar.gz",
            ],
            "companions": [
                {
                    "urls": [
                        "https://github.com/ggml-org/llama.cpp/releases/download/b13494/cudart-llama-b13494-bin-ubuntu-cuda-12.8-x64.tar.gz",
                    ],
                    "sha256": sha256_bytes(b"synthetic cudart companion"),
                    "size": 12345678,
                    "archive_format": "tar.gz",
                }
            ],
            "provenance": {
                "recipe_sha256": RECIPE_SHA256,
            },
        }
        artifact_path = self.tmp / "prebuilt-cuda12.artifact.json"
        write_json(artifact_path, artifact)
        snap = self.tmp / "engines-stable-s1.json"
        proc = self.run_sign(
            [artifact_path], snap,
            channel="stable", snapshot=1,
            url_bases=None,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        snapshot = json.loads(snap.read_text(encoding="utf-8"))
        entry = snapshot["artifacts"][0]
        self.assertNotIn("sbom_sha256", entry["provenance"])
        self.assertEqual(len(entry["companions"]), 1)
        self.assertEqual(entry["companions"][0]["size"], 12345678)

        # Prior-state monotonicity check via --state: rollback (s1 -> s1 with
        # different bytes or s2 -> s1) is rejected; s1 -> s2 is accepted.
        prior_state = self.tmp / "prior-state.json"
        write_json(prior_state, {
            "schema": 1,
            "channels": {
                "stable": {
                    "last_snapshot": 2,
                    "last_sha256": sha256_bytes(b"previous snapshot 2 bytes"),
                    "known_revoked_sha256": [],
                }
            },
        })
        snap_rollback = self.tmp / "engines-stable-rollback.json"
        rollback_proc = subprocess.run(
            [
                str(SIGN_SH),
                "--channel", "stable",
                "--snapshot", "1",
                "--out", str(snap_rollback),
                "--secret-key", str(self.sec),
                "--pubkey", str(self.pub),
                "--state", str(prior_state),
                "--now", "2026-12-17T00:00:00Z",
                str(artifact_path),
            ],
            capture_output=True, text=True, timeout=120,
        )
        self.assertNotEqual(rollback_proc.returncode, 0, "rollback against --state must fail")
        self.assertIn("ROLLBACK", rollback_proc.stderr)

        snap_next = self.tmp / "engines-stable-s3.json"
        next_proc = subprocess.run(
            [
                str(SIGN_SH),
                "--channel", "stable",
                "--snapshot", "3",
                "--out", str(snap_next),
                "--secret-key", str(self.sec),
                "--pubkey", str(self.pub),
                "--state", str(prior_state),
                "--now", "2026-12-17T00:00:00Z",
                str(artifact_path),
            ],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(next_proc.returncode, 0, next_proc.stderr)

    def test_all_shipped_prebuilt_recipes_assemble_sign_and_validate(self) -> None:
        # Offline end-to-end proof: emit .artifact.json for every publishable
        # mode == "prebuilt" recipe under recipes/ using a synthetic
        # --sizes-json map, sign them into a single stable channel snapshot,
        # and validate with the frozen 0B validator (exit 0).
        sizes: dict[str, int] = {}
        expected_count = 0
        expected_managed = 0
        for p in sorted((REPO_ROOT / "recipes").glob("*/*.toml")):
            if p.name == "source.toml":
                continue
            proc = subprocess.run(
                [sys.executable, str(VALIDATE_RECIPE), str(p)],
                capture_output=True, text=True, check=True, timeout=60,
            )
            doc = json.loads(proc.stdout)
            if doc.get("mode") != "prebuilt":
                continue
            expected_count += 1
            if doc["compatibility"]["linkage"] == "managed-python":
                expected_managed += 1
            pb = doc["prebuilt"]
            for url in pb["urls"]:
                sizes[url] = 50_000_000 + expected_count
            for idx, comp in enumerate(pb.get("companions") or []):
                for url in comp["urls"]:
                    sizes[url] = 10_000_000 + expected_count * 10 + idx

        self.assertGreaterEqual(expected_count, 26)
        sizes_path = self.tmp / "sizes.json"
        write_json(sizes_path, sizes)

        out_dir = self.tmp / "prebuilt-artifacts"
        emit = subprocess.run(
            [
                str(PREBUILT_ARTIFACTS_SH),
                "--out-dir", str(out_dir),
                "--sizes-json", str(sizes_path),
            ],
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(emit.returncode, 0, emit.stderr)
        artifact_files = sorted(out_dir.glob("*.artifact.json"))
        self.assertEqual(len(artifact_files), expected_count)

        managed = [json.loads(f.read_text()) for f in artifact_files if "vllm" in f.name]
        self.assertGreaterEqual(expected_managed, 8)
        self.assertEqual(len(managed), expected_managed)
        self.assertEqual(len({a["sha256"] for a in managed}), len(managed))
        for a in managed:
            self.assertEqual(a["archive_format"], "python-lock")
            self.assertEqual(len(a["companions"]), 3 if a["backend"] == "rocm" else 2)
            self.assertIn("/internal/engines/installer/", a["urls"][0])
            self.assertEqual(a["executable"], "uv")
        snap = self.tmp / "engines-stable-prebuilt-s1.json"
        proc = self.run_sign(
            artifact_files, snap,
            channel="stable", snapshot=1,
            url_bases=None,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["artifact_count"], expected_count)
        self.assertEqual(summary["active_artifact_count"], expected_count)


if __name__ == "__main__":
    unittest.main()