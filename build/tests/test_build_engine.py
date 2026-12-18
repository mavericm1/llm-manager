#!/usr/bin/env python3
"""Offline end-to-end integration tests for scripts/build-engine.sh (0C).

Runnable via:
    nix develop --command python3 -m unittest discover -s build/tests -v

The suite is fully offline: every "upstream" is a temporary local git repo or
a local prebuilt asset file (--source-dir / --prebuilt-file), so no network
access is required. Builds run through the real entrypoint
``scripts/build-engine.sh``, which re-enters ``nix develop .#static-cpu``
itself when invoked outside the musl static toolchain shell.

Coverage (per the 0C workstream brief):

1. ``mode = "build"`` happy path: a tiny C++17 CMake project pinned by exact
   commit SHA builds fully static, passes ``verify-elf --class fully-static``,
   runs with expected stdout, and stages ``licenses/``, ``meta.json`` and
   ``manifest.unsigned.json`` matching the frozen recipe-schema §10 contract.
2. ``mode = "build"`` strict patch verification: a valid patch with matching
   sha256 applies and changes binary stdout; a tampered patch sha256 fails
   before compile; an unapplicable patch fails strictly.
3. ``mode = "build"`` native-ISA leakage audit: a rogue CMakeLists.txt that
   injects ``-march=native`` is caught by the ``compile_commands.json`` audit.
4. ``mode = "prebuilt"`` happy path plus tamper / traversal / non-static
   rejection via ``--prebuilt-file``.
5. Validation-before-fetch: an invalid recipe fails immediately with no
   staged output.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_ENGINE = REPO_ROOT / "scripts" / "build-engine.sh"
VERIFY_ELF = "verify-elf"

EXPECTED_STDOUT = "llama-server: fake engine v1 ok\n"
PATCHED_STDOUT = "llama-server: patched engine v1 ok\n"

CMAKELISTS = """cmake_minimum_required(VERSION 3.16)
project(fake_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(llama-server main.cpp)
"""

MAIN_CPP = """#include <iostream>

int main() {
  std::cout << "llama-server: fake engine v1 ok\\n";
  return 0;
}
"""

MAIN_CPP_PATCHED = """#include <iostream>

int main() {
  std::cout << "llama-server: patched engine v1 ok\\n";
  return 0;
}
"""

LICENSE_TEXT = "MIT-like test license text for offline fixtures.\n"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_git(args: list[str], cwd: Path) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def run_build(
    variant_toml: Path,
    out_dir: Path,
    *,
    work_dir: Path | None = None,
    source_dir: Path | None = None,
    prebuilt_file: Path | None = None,
    source_date_epoch: int | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        "bash",
        str(BUILD_ENGINE),
        str(variant_toml),
        "--out-dir",
        str(out_dir),
    ]
    if work_dir is not None:
        cmd += ["--work-dir", str(work_dir)]
    if source_dir is not None:
        cmd += ["--source-dir", str(source_dir)]
    if prebuilt_file is not None:
        cmd += ["--prebuilt-file", str(prebuilt_file)]
    if source_date_epoch is not None:
        cmd += ["--source-date-epoch", str(source_date_epoch)]
    return subprocess.run(cmd, capture_output=True, text=True)


def write_recipe(
    recipe_dir: Path,
    *,
    variant: str,
    commit: str,
    repo_url: str = "https://example.invalid/fake-engine.git",
    mode: str = "build",
    args: list[str] | None = None,
    targets: list[str] | None = None,
    patches: list[dict] | None = None,
    prebuilt: dict | None = None,
    revision: int = 1,
    name: str = "fake-engine",
    upstream_version: str = "v0.0.1",
    linkage: str = "fully-static",
    license_files: list[str] | None = None,
) -> Path:
    recipe_dir.mkdir(parents=True, exist_ok=True)
    (recipe_dir / "source.toml").write_text(
        f"schema = 1\nname = \"{name}\"\n\n"
        "[source]\n"
        f"repo = \"{repo_url}\"\n"
        f"commit = \"{commit}\"\n"
        f"upstream_version = \"{upstream_version}\"\n"
        "submodules = []\n"
        "dep = []\n",
        encoding="utf-8",
    )
    lines = [
        f"revision = {revision}",
        f"variant = \"{variant}\"",
        f"mode = \"{mode}\"",
    ]
    if patches:
        lines.append("")
        for patch in patches:
            lines.append("[[patches]]")
            lines.append(f"file = \"{patch['file']}\"")
            lines.append(f"sha256 = \"{patch['sha256']}\"")
            lines.append(f"purpose = \"{patch.get('purpose', 'test patch')}\"")
            lines.append(
                f"upstream_issue = \"{patch.get('upstream_issue', 'https://example.invalid/0')}\""
            )
            lines.append(
                f"removal_condition = \"{patch.get('removal_condition', 'never')}\""
            )
    else:
        lines.append("patches = []")
    lines.append("")
    if mode == "build":
        lines.append("[build]")
        lines.append("driver = \"cmake\"")
        lines.append("toolchain = \"nix:pkgsStatic\"")
        arg_list = args if args is not None else ["-DCMAKE_EXE_LINKER_FLAGS=-static"]
        lines.append("args = [")
        for arg in arg_list:
            lines.append(f"  \"{arg}\",")
        lines.append("]")
        target_list = targets if targets is not None else ["llama-server"]
        lines.append("targets = [")
        for target in target_list:
            lines.append(f"  \"{target}\",")
        lines.append("]")
    else:
        lines.append("[prebuilt]")
        assert prebuilt is not None
        lines.append("urls = [")
        for url in prebuilt["urls"]:
            lines.append(f"  \"{url}\",")
        lines.append("]")
        lines.append(f"sha256 = \"{prebuilt['sha256']}\"")
        lines.append(f"archive_format = \"{prebuilt['archive_format']}\"")
        lines.append(f"executable_path = \"{prebuilt['executable_path']}\"")
        if "executable_sha256" in prebuilt:
            lines.append(f"executable_sha256 = \"{prebuilt['executable_sha256']}\"")
    lines.append("")
    lines.append("[compatibility]")
    lines.append("os = \"linux\"")
    lines.append("arch = \"x86_64\"")
    lines.append("backend = \"cpu\"")
    lines.append("cpu_features = []")
    lines.append(f"linkage = \"{linkage}\"")
    lines.append("formats = [\"gguf\"]")
    lines.append("")
    lines.append("[package]")
    lines.append("executable = \"llama-server\"")
    lines.append("adapter = \"llama-server\"")
    lines.append("adapter_version = 1")
    lic_list = license_files if license_files is not None else ["LICENSE"]
    lines.append("license_files = [")
    for lic in lic_list:
        lines.append(f"  \"{lic}\",")
    lines.append("]")
    lines.append("")
    variant_path = recipe_dir / f"{variant}.toml"
    variant_path.write_text("\n".join(lines), encoding="utf-8")
    return variant_path


class EngineBuildTestCase(unittest.TestCase):
    """Base fixture helpers shared by all test cases."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="llm-manager-0c-test-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.out_dir = self.tmp / "out"
        self.work_dir = self.tmp / "work"
        self.work_dir.mkdir()

    def make_upstream_repo(self, name: str = "upstream") -> tuple[Path, str]:
        """Create a tiny C++17 CMake git repo; return (path, HEAD sha)."""
        repo = self.tmp / name
        repo.mkdir()
        (repo / "CMakeLists.txt").write_text(CMAKELISTS, encoding="utf-8")
        (repo / "main.cpp").write_text(MAIN_CPP, encoding="utf-8")
        (repo / "LICENSE").write_text(LICENSE_TEXT, encoding="utf-8")
        run_git(["init", "-q"], cwd=repo)
        run_git(["add", "-A"], cwd=repo)
        run_git(
            ["-c", "user.name=test", "-c", "user.email=test@example.invalid",
             "commit", "-q", "-m", "initial import"],
            cwd=repo,
        )
        sha = run_git(["rev-parse", "HEAD"], cwd=repo)
        self.assertRegex(sha, r"^[0-9a-f]{40}$")
        return repo, sha

    def make_patched_upstream_repo(self, name: str = "upstream-patched") -> tuple[Path, str, Path]:
        """Repo whose second commit changes stdout; returns (repo, first_sha, patch_path).

        The patch transforms the pinned first commit; afterwards the repo is
        reset back to the pinned commit (HEAD must equal source.commit for
        --source-dir, and the patch is what alters the tree).
        """
        repo, first_sha = self.make_upstream_repo(name)
        (repo / "main.cpp").write_text(MAIN_CPP_PATCHED, encoding="utf-8")
        run_git(["add", "-A"], cwd=repo)
        run_git(
            ["-c", "user.name=test", "-c", "user.email=test@example.invalid",
             "commit", "-q", "-m", "change banner"],
            cwd=repo,
        )
        patch_path = self.tmp / f"{name}-banner.patch"
        diff = run_git(["diff", f"{first_sha}", "HEAD"], cwd=repo)
        patch_path.write_text(diff + "\n", encoding="utf-8")
        run_git(["reset", "--hard", first_sha], cwd=repo)
        return repo, first_sha, patch_path

    def staged_dir(self, out_dir: Path, name: str = "fake-engine",
                   variant: str = "cpu-generic",
                   version: str = "v0.0.1", revision: int = 1) -> Path:
        return out_dir / name / variant / f"{version}-r{revision}"

    def assert_no_staged_output(self, out_dir: Path) -> None:
        if out_dir.exists():
            entries = list(out_dir.iterdir())
            self.assertEqual(
                entries, [],
                f"expected no staged output under {out_dir}, found {entries}",
            )


class TestBuildHappyPath(EngineBuildTestCase):
    """Test 1: mode = "build" end-to-end happy path."""

    def test_build_static_and_stage_contract(self) -> None:
        repo, sha = self.make_upstream_repo()
        recipe_dir = self.tmp / "recipes" / "fake-engine"
        variant_toml = write_recipe(recipe_dir, variant="cpu-generic", commit=sha)

        result = run_build(
            variant_toml,
            self.out_dir,
            work_dir=self.work_dir,
            source_dir=repo,
            source_date_epoch=1700000000,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)

        staged = self.staged_dir(self.out_dir)
        self.assertTrue(staged.is_dir(), msg=f"missing staged dir {staged}")

        exe = staged / "llama-server"
        self.assertTrue(exe.is_file())
        self.assertTrue(os.access(exe, os.X_OK), "staged executable must be mode 0755")

        # The staged executable must pass the fully-static ELF gate.
        verify = subprocess.run(
            [VERIFY_ELF, "--class", "fully-static", "--arch", "x86_64", str(exe)],
            capture_output=True, text=True,
        )
        self.assertEqual(verify.returncode, 0, msg=verify.stderr)

        # Running the binary prints the expected stdout.
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, msg=run.stderr)
        self.assertEqual(run.stdout, EXPECTED_STDOUT)

        # licenses/<basename> present with the source content.
        lic = staged / "licenses" / "LICENSE"
        self.assertTrue(lic.is_file())
        self.assertEqual(lic.read_text(encoding="utf-8"), LICENSE_TEXT)

        # meta.json: exact §10 provenance contract.
        meta = json.loads((staged / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["schema"], 1)
        self.assertEqual(meta["name"], "fake-engine")
        self.assertEqual(meta["variant"], "cpu-generic")
        self.assertEqual(meta["recipe_revision"], 1)
        self.assertEqual(meta["mode"], "build")
        self.assertEqual(meta["upstream_version"], "v0.0.1")
        self.assertEqual(meta["commit"], sha)
        self.assertEqual(meta["submodules"], [])
        self.assertEqual(meta["dep"], [])
        self.assertEqual(meta["patches"], [])
        self.assertEqual(meta["driver"], "cmake")
        self.assertEqual(meta["toolchain"], "nix:pkgsStatic")
        self.assertIsNone(meta["image"])
        self.assertIn("-DCMAKE_EXE_LINKER_FLAGS=-static", meta["args"])
        self.assertEqual(meta["targets"], ["llama-server"])
        env = meta["environment"]
        self.assertEqual(len(env["flake_lock_digest"]), 64)
        self.assertTrue(env["compiler"], "compiler must be recorded")
        self.assertTrue(env["cmake_version"], "cmake_version must be recorded")
        self.assertIsNone(env["cuda_version"])
        self.assertIsNone(env["container_digest"])
        self.assertEqual(env["source_date_epoch"], 1700000000)
        self.assertEqual(len(meta["recipe_sha256"]), 64)
        self.assertEqual(len(meta["outputs"]), 1)
        self.assertEqual(meta["outputs"][0]["path"], "llama-server")
        self.assertEqual(meta["outputs"][0]["sha256"], sha256_file(exe))
        self.assertEqual(meta["outputs"][0]["size"], exe.stat().st_size)
        self.assertIsNone(meta["prebuilt"])

        # manifest.unsigned.json: exact §10 unsigned manifest.
        manifest = json.loads(
            (staged / "manifest.unsigned.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["schema"], 1)
        self.assertEqual(manifest["name"], "fake-engine")
        self.assertEqual(manifest["variant"], "cpu-generic")
        self.assertEqual(manifest["upstream_version"], "v0.0.1")
        self.assertEqual(manifest["commit"], sha)
        self.assertEqual(manifest["recipe_revision"], 1)
        self.assertEqual(manifest["adapter"], "llama-server")
        self.assertEqual(manifest["adapter_version"], 1)
        self.assertEqual(manifest["executable"], "llama-server")
        self.assertEqual(manifest["os"], "linux")
        self.assertEqual(manifest["arch"], "x86_64")
        self.assertEqual(manifest["backend"], "cpu")
        self.assertEqual(manifest["linkage"], "fully-static")
        self.assertEqual(manifest["mode"], "build")
        self.assertEqual(manifest["cpu_features"], [])
        self.assertEqual(manifest["formats"], ["gguf"])
        self.assertNotIn("glibc_min", manifest)
        self.assertNotIn("cuda", manifest)
        self.assertNotIn("vulkan", manifest)
        self.assertEqual(manifest["executable_sha256"], sha256_file(exe))
        self.assertEqual(manifest["executable_size"], exe.stat().st_size)
        self.assertEqual(manifest["license_files"], ["LICENSE"])

    def test_build_without_source_dir_fails_clearly_offline(self) -> None:
        """Without --source-dir the harness would fetch from the network; the
        fixture repo URL is unreachable, so the build must fail cleanly and
        stage nothing (validation itself passes)."""
        repo, sha = self.make_upstream_repo("upstream-nofetch")
        # Point the recipe at a URL that cannot be fetched (invalid TLD).
        recipe_dir = self.tmp / "recipes-nofetch" / "fake-engine"
        variant_toml = write_recipe(
            recipe_dir, variant="cpu-generic", commit=sha,
            repo_url="https://rrrrrrrrrrrrrrrr.invalid/nope.git",
        )
        result = run_build(variant_toml, self.out_dir, work_dir=self.work_dir)
        self.assertNotEqual(result.returncode, 0)
        self.assert_no_staged_output(self.out_dir)


class TestPatchVerification(EngineBuildTestCase):
    """Test 2: strict patch verification (digest + zero-fuzz)."""

    def test_valid_patch_applies_and_changes_stdout(self) -> None:
        repo, sha, patch_path = self.make_patched_upstream_repo()
        patch_sha = sha256_file(patch_path)
        recipe_dir = self.tmp / "recipes-patched" / "fake-engine"
        (recipe_dir / "patches").mkdir(parents=True)
        applied = recipe_dir / "patches" / "0001-banner.patch"
        shutil.copyfile(patch_path, applied)
        variant_toml = write_recipe(
            recipe_dir,
            variant="cpu-generic",
            commit=sha,
            patches=[{"file": "patches/0001-banner.patch", "sha256": patch_sha}],
        )
        result = run_build(
            variant_toml, self.out_dir, work_dir=self.work_dir, source_dir=repo
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        staged = self.staged_dir(self.out_dir)
        run = subprocess.run(
            [str(staged / "llama-server")], capture_output=True, text=True
        )
        self.assertEqual(run.stdout, PATCHED_STDOUT)
        meta = json.loads((staged / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(
            meta["patches"],
            [{"file": "patches/0001-banner.patch", "sha256": patch_sha}],
        )

    def test_tampered_patch_sha256_fails_before_compile(self) -> None:
        repo, sha, patch_path = self.make_patched_upstream_repo()
        recipe_dir = self.tmp / "recipes-tampered" / "fake-engine"
        (recipe_dir / "patches").mkdir(parents=True)
        shutil.copyfile(patch_path, recipe_dir / "patches" / "0001-banner.patch")
        tampered = "0" * 64
        self.assertNotEqual(tampered, sha256_file(patch_path))
        variant_toml = write_recipe(
            recipe_dir,
            variant="cpu-generic",
            commit=sha,
            patches=[{"file": "patches/0001-banner.patch", "sha256": tampered}],
        )
        result = run_build(
            variant_toml, self.out_dir, work_dir=self.work_dir, source_dir=repo
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, r"(?i)sha|digest")
        self.assert_no_staged_output(self.out_dir)

    def test_unapplicable_patch_fails_strictly(self) -> None:
        repo, sha = self.make_upstream_repo()
        recipe_dir = self.tmp / "recipes-badpatch" / "fake-engine"
        (recipe_dir / "patches").mkdir(parents=True)
        # A diff whose context does not exist in the pinned tree: git apply
        # must reject it strictly (no fuzz).
        bad_patch = (
            "diff --git a/main.cpp b/main.cpp\n"
            "index 0000000..1111111 100644\n"
            "--- a/main.cpp\n"
            "+++ b/main.cpp\n"
            "@@ -1,2 +1,2 @@\n"
            "-this line does not exist anywhere in the source\n"
            "+this line is also fake\n"
            " #include <iostream>\n"
        )
        patch_path = recipe_dir / "patches" / "0001-bad.patch"
        patch_path.write_text(bad_patch, encoding="utf-8")
        variant_toml = write_recipe(
            recipe_dir,
            variant="cpu-generic",
            commit=sha,
            patches=[{"file": "patches/0001-bad.patch", "sha256": sha256_file(patch_path)}],
        )
        result = run_build(
            variant_toml, self.out_dir, work_dir=self.work_dir, source_dir=repo
        )
        self.assertNotEqual(result.returncode, 0)
        self.assert_no_staged_output(self.out_dir)


class TestNativeIsaAudit(EngineBuildTestCase):
    """Test 3: compile_commands.json audit rejects -march=native leakage."""

    def test_march_native_in_cmakelists_is_rejected(self) -> None:
        repo = self.tmp / "upstream-rogue"
        repo.mkdir()
        # Rogue upstream: injects a host-native ISA flag through CMake itself
        # (recipe args stay clean, so only the compile_commands.json audit
        # can catch this — ARCHITECTURE.md §5).
        rogue_cmakelists = CMAKELISTS + "\ntarget_compile_options(llama-server PRIVATE -march=native)\n"
        (repo / "CMakeLists.txt").write_text(rogue_cmakelists, encoding="utf-8")
        (repo / "main.cpp").write_text(MAIN_CPP, encoding="utf-8")
        (repo / "LICENSE").write_text(LICENSE_TEXT, encoding="utf-8")
        run_git(["init", "-q"], cwd=repo)
        run_git(["add", "-A"], cwd=repo)
        run_git(
            ["-c", "user.name=test", "-c", "user.email=test@example.invalid",
             "commit", "-q", "-m", "rogue native flags"],
            cwd=repo,
        )
        sha = run_git(["rev-parse", "HEAD"], cwd=repo)
        recipe_dir = self.tmp / "recipes-rogue" / "fake-engine"
        variant_toml = write_recipe(recipe_dir, variant="cpu-generic", commit=sha)
        result = run_build(
            variant_toml, self.out_dir, work_dir=self.work_dir, source_dir=repo
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, r"(?i)march=native|native")
        self.assert_no_staged_output(self.out_dir)


class TestPrebuiltMode(EngineBuildTestCase):
    """Test 4: mode = "prebuilt" happy path + tamper/traversal/non-static."""

    def make_static_asset(self) -> tuple[Path, Path, str]:
        """Build a real static binary via the harness, then package exe +
        LICENSE into a .tar.zst. Returns (asset_path, exe_path, archive_sha)."""
        repo, sha = self.make_upstream_repo("upstream-for-asset")
        recipe_dir = self.tmp / "recipes-asset" / "fake-engine"
        variant_toml = write_recipe(recipe_dir, variant="cpu-generic", commit=sha)
        asset_out = self.tmp / "out-asset"
        result = run_build(
            variant_toml, asset_out, work_dir=self.work_dir, source_dir=repo
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        staged = self.staged_dir(asset_out)
        exe = staged / "llama-server"
        # Package <exe as llama-server> + LICENSE into a tar.zst.
        pack = self.tmp / "pack"
        pack.mkdir()
        shutil.copyfile(exe, pack / "llama-server")
        (pack / "LICENSE").write_text(LICENSE_TEXT, encoding="utf-8")
        tar_path = self.tmp / "asset.tar"
        with tarfile.open(tar_path, "w") as tf:
            tf.add(pack / "llama-server", arcname="llama-server")
            tf.add(pack / "LICENSE", arcname="LICENSE")
        asset = self.tmp / "asset.tar.zst"
        subprocess.run(
            ["zstd", "-q", "-f", str(tar_path), "-o", str(asset)],
            check=True, capture_output=True,
        )
        return asset, exe, sha256_file(asset)

    def make_prebuilt_recipe(self, asset_sha: str, *, exe_sha: str | None = None,
                             bad_archive_sha: bool = False) -> Path:
        recipe_dir = self.tmp / "recipes-prebuilt" / "fake-engine"
        prebuilt = {
            "urls": ["https://example.invalid/releases/fake-engine.tar.zst"],
            "sha256": "0" * 64 if bad_archive_sha else asset_sha,
            "archive_format": "tar.zst",
            "executable_path": "llama-server",
        }
        if exe_sha is not None:
            prebuilt["executable_sha256"] = exe_sha
        return write_recipe(
            recipe_dir,
            variant="prebuilt-static",
            commit="0" * 40,
            mode="prebuilt",
            prebuilt=prebuilt,
        )

    def test_prebuilt_happy_path(self) -> None:
        asset, exe, archive_sha = self.make_static_asset()
        exe_sha = sha256_file(exe)
        variant_toml = self.make_prebuilt_recipe(archive_sha, exe_sha=exe_sha)
        result = run_build(
            variant_toml, self.out_dir, work_dir=self.work_dir, prebuilt_file=asset
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        staged = self.staged_dir(
            self.out_dir, variant="prebuilt-static"
        )
        self.assertTrue(staged.is_dir())
        staged_exe = staged / "llama-server"
        self.assertTrue(staged_exe.is_file())
        self.assertEqual(sha256_file(staged_exe), exe_sha)
        run = subprocess.run([str(staged_exe)], capture_output=True, text=True)
        self.assertEqual(run.stdout, EXPECTED_STDOUT)
        self.assertEqual(
            (staged / "licenses" / "LICENSE").read_text(encoding="utf-8"),
            LICENSE_TEXT,
        )
        meta = json.loads((staged / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["mode"], "prebuilt")
        # Build fields are null/empty: nothing was compiled by this project.
        self.assertIsNone(meta["driver"])
        self.assertIsNone(meta["toolchain"])
        self.assertIsNone(meta["image"])
        self.assertEqual(meta["args"], [])
        self.assertEqual(meta["targets"], [])
        self.assertIsNone(meta["environment"])
        self.assertEqual(meta["patches"], [])
        self.assertIsNotNone(meta["prebuilt"])
        self.assertEqual(meta["prebuilt"]["sha256"], archive_sha)
        self.assertEqual(meta["prebuilt"]["archive_format"], "tar.zst")
        self.assertEqual(meta["prebuilt"]["executable_path"], "llama-server")
        self.assertEqual(meta["prebuilt"]["executable_sha256"], exe_sha)
        # The driver records the exact byte size of the acquired upstream
        # asset (0H reads prebuilt.asset_size as the artifact 'size').
        self.assertEqual(meta["prebuilt"]["asset_size"], asset.stat().st_size)
        manifest = json.loads(
            (staged / "manifest.unsigned.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["mode"], "prebuilt")
        self.assertEqual(manifest["executable_sha256"], exe_sha)
        self.assertNotIn("glibc_min", manifest)

    def test_prebuilt_wrong_archive_sha256_fails_before_extraction(self) -> None:
        asset, _exe, _archive_sha = self.make_static_asset()
        variant_toml = self.make_prebuilt_recipe("0" * 64, bad_archive_sha=True)
        result = run_build(
            variant_toml, self.out_dir, work_dir=self.work_dir, prebuilt_file=asset
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, r"(?i)sha|digest")
        self.assert_no_staged_output(self.out_dir)

    def test_prebuilt_path_traversal_rejected_before_extraction(self) -> None:
        asset, _exe, archive_sha = self.make_static_asset()
        # Rebuild an archive whose second entry escapes the extraction root.
        tar_path = self.tmp / "evil.tar"
        with tarfile.open(tar_path, "w") as tf:
            info = tarfile.TarInfo("llama-server")
            data = b"#!/bin/sh\necho evil\n"
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
            evil = tarfile.TarInfo("../evil")
            evil_data = b"evil payload\n"
            evil.size = len(evil_data)
            tf.addfile(evil, io.BytesIO(evil_data))
        evil_asset = self.tmp / "evil.tar.zst"
        subprocess.run(
            ["zstd", "-q", "-f", str(tar_path), "-o", str(evil_asset)],
            check=True, capture_output=True,
        )
        variant_toml = self.make_prebuilt_recipe(sha256_file(evil_asset))
        result = run_build(
            variant_toml, self.out_dir, work_dir=self.work_dir,
            prebuilt_file=evil_asset,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, r"(?i)traversal|reject|unsafe|absolute|escape")
        self.assert_no_staged_output(self.out_dir)
        # Nothing named "evil" may exist anywhere under the work dir.
        escaped = [p for p in self.work_dir.rglob("*") if p.name == "evil"]
        self.assertEqual(escaped, [])
        self.assertFalse((self.tmp / "evil").exists())

    def test_prebuilt_nonstatic_binary_rejected_by_verify_elf(self) -> None:
        # Package a dynamically-linked ELF (the running Python interpreter is
        # a dynamic Nix-linked executable) as the "upstream" prebuilt asset.
        pack = self.tmp / "pack-dyn"
        pack.mkdir()
        shutil.copyfile(sys.executable, pack / "llama-server")
        (pack / "LICENSE").write_text(LICENSE_TEXT, encoding="utf-8")
        tar_path = self.tmp / "dyn.tar"
        with tarfile.open(tar_path, "w") as tf:
            tf.add(pack / "llama-server", arcname="llama-server")
            tf.add(pack / "LICENSE", arcname="LICENSE")
        asset = self.tmp / "dyn.tar.zst"
        subprocess.run(
            ["zstd", "-q", "-f", str(tar_path), "-o", str(asset)],
            check=True, capture_output=True,
        )
        # Sanity: the fixture really is not fully static.
        verify = subprocess.run(
            [VERIFY_ELF, "--class", "fully-static", "--arch", "x86_64",
             str(pack / "llama-server")],
            capture_output=True, text=True,
        )
        self.assertNotEqual(verify.returncode, 0, msg="fixture must be dynamic")
        variant_toml = self.make_prebuilt_recipe(sha256_file(asset))
        result = run_build(
            variant_toml, self.out_dir, work_dir=self.work_dir, prebuilt_file=asset
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, r"(?i)verify-elf|fully-static|linkage|ELF")
        # No staged directory may be published when the ELF gate fails.
        self.assert_no_staged_output(self.out_dir)


class TestValidationBeforeFetch(EngineBuildTestCase):
    """Test 5: invalid recipe fails immediately, before any fetch/staging."""

    def test_invalid_recipe_fails_immediately(self) -> None:
        repo, sha = self.make_upstream_repo("upstream-invalid")
        recipe_dir = self.tmp / "recipes-invalid" / "fake-engine"
        # -march=native in build args is a hard schema rejection (§5.2).
        variant_toml = write_recipe(
            recipe_dir,
            variant="cpu-generic",
            commit=sha,
            args=["-march=native"],
        )
        result = run_build(
            variant_toml,
            self.out_dir,
            work_dir=self.work_dir,
            source_dir=repo,  # would succeed if we ever got past validation
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, r"(?i)error|march=native|native")
        self.assert_no_staged_output(self.out_dir)

    def test_missing_recipe_file_fails(self) -> None:
        result = run_build(
            self.tmp / "does-not-exist.toml", self.out_dir, work_dir=self.work_dir
        )
        self.assertNotEqual(result.returncode, 0)
        self.assert_no_staged_output(self.out_dir)


if __name__ == "__main__":
    unittest.main()
