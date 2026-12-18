#!/usr/bin/env python3
"""Offline tests for the shared Cargo build driver (workstream 3B).

Runnable via:
    nix develop --command python3 -m unittest discover -s build/tests -v

The suite is fully offline and fast: the repository's Nix shells do NOT
provide a Rust toolchain (flake.nix is frozen), so the driver is exercised
against stub ``cargo``/``rustc`` executables that record their argv and
environment and produce a placeholder binary. This verifies every
decision the driver makes — toolchain discovery, musl target selection,
RUSTFLAGS pinning, --locked/--offline enforcement, host-native ISA
rejection, executable staging and the provenance fragment — without
compiling anything.

One integration test drives ``scripts/build-engine.sh`` end to end with a
cargo recipe and ``--source-dir`` to prove the driver dispatch wiring
(recipe validation → source verification → cargo.sh invocation with
--cargo-arg mapping). It stops at the driver's build failure by design:
the real verify-elf gate cannot pass a stub binary, and no Rust toolchain
exists in the shells to produce one.

Coverage:

1. fully-static happy path with stub toolchains: fetch --locked phase,
   build --locked --offline --release --target <musl> --bin <target>,
   RUSTFLAGS="-C target-feature=+crt-static", executable staged 0755,
   meta fragment {compiler, cargo_version, cmake_version: null, ...}.
2. --offline skips the fetch phase.
3. Host-native ISA leakage rejection (target-cpu=native spellings).
4. musl target std presence check and unsupported host triples.
5. Missing toolchain fails with an actionable error.
6. driver-dependent linkage requires build.image.
7. --cargo-arg pass-through and argument validation.
8. build-engine.sh dispatches driver = "cargo" to build/drivers/cargo.sh.
9. The shipped recipes/mistral.rs recipe validates against the v1 schema.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CARGO_DRIVER = REPO_ROOT / "build" / "drivers" / "cargo.sh"
BUILD_ENGINE = REPO_ROOT / "scripts" / "build-engine.sh"
VALIDATE_RECIPE = REPO_ROOT / "recipes" / "schema" / "v1" / "validate-recipe.py"
MISTRALRS_RECIPE = REPO_ROOT / "recipes" / "mistral.rs" / "cpu-generic.toml"


def run_git(args: list[str], cwd: Path) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


class StubToolchain:
    """A stub cargo/rustc pair recorded into a temp directory.

    The stubs log every invocation (one line, %q-quoted) to ``log``,
    record ``RUSTFLAGS`` at build time to ``rustflags_file`` and make the
    build phase produce a placeholder executable under
    ``$CARGO_TARGET_DIR/<target>/release/<executable>``.
    """

    def __init__(
        self,
        tmp: Path,
        *,
        host: str = "x86_64-unknown-linux-gnu",
        with_musl_std: bool = True,
        build_fails: bool = False,
        executable: str = "mistralrs",
    ) -> None:
        self.bin_dir = tmp / "stub-bin"
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        self.sysroot = tmp / "stub-sysroot"
        self.log = tmp / "cargo-invocations.log"
        self.rustflags_file = tmp / "rustflags.txt"
        self.executable = executable

        musl_triple = host.replace("-gnu", "-musl").replace("-apple-darwin", "-musl")
        if with_musl_std:
            (self.sysroot / "lib" / "rustlib" / musl_triple / "lib").mkdir(parents=True)
        else:
            (self.sysroot / "lib" / "rustlib").mkdir(parents=True)

        rustc = f"""#!/usr/bin/env bash
case "${{1-}}" in
  -vV)
    echo "rustc 1.90.0 (stub 2026-01-01)"
    echo "host: {host}"
    echo "release: 1.90.0"
    ;;
  --print)
    echo "{self.sysroot}"
    ;;
  --version)
    echo "rustc 1.90.0 (stub 2026-01-01)"
    ;;
  *)
    echo "stub rustc: unhandled invocation: $*" >&2
    exit 64
    ;;
esac
"""
        cargo = f"""#!/usr/bin/env bash
printf '%q ' "$@" >> "{self.log}"
printf '\\n' >> "{self.log}"
case "${{1-}}" in
  --version)
    echo "cargo 1.90.0 (stub 2026-01-01)"
    ;;
  fetch)
    exit 0
    ;;
  build)
    printf '%s' "${{RUSTFLAGS-<unset>}}" > "{self.rustflags_file}"
"""
        if build_fails:
            cargo += '    echo "stub cargo: simulated build failure" >&2\n    exit 3\n    ;;\n'
        else:
            cargo += f"""    target=""
    prev=""
    for arg in "$@"; do
      if [ "$prev" = "--target" ]; then target="$arg"; fi
      prev="$arg"
    done
    out_dir="${{CARGO_TARGET_DIR:-target}}/$target/release"
    mkdir -p "$out_dir"
    echo "stub binary for {executable}" > "$out_dir/{executable}"
    ;;
"""
        cargo += """  *)
    echo "stub cargo: unhandled invocation: $*" >&2
    exit 64
    ;;
esac
"""
        (self.bin_dir / "rustc").write_text(rustc, encoding="utf-8")
        (self.bin_dir / "cargo").write_text(cargo, encoding="utf-8")
        for name in ("rustc", "cargo"):
            os.chmod(self.bin_dir / name, 0o755)

    def env(self, base: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(base if base is not None else os.environ)
        env["PATH"] = f"{self.bin_dir}{os.pathsep}{env.get('PATH', '')}"
        return env

    def invocations(self) -> list[str]:
        if not self.log.exists():
            return []
        return self.log.read_text(encoding="utf-8").splitlines()

    def subcommand(self, name: str) -> list[str]:
        """All recorded invocations of a cargo subcommand."""
        return [line for line in self.invocations() if line.startswith(name + " ")]

    def rustflags(self) -> str:
        if not self.rustflags_file.exists():
            return "<never set>"
        return self.rustflags_file.read_text(encoding="utf-8")


class CargoDriverTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="llm-manager-3b-cargo-test-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        # A minimal cargo workspace fixture.
        self.src = self.tmp / "src"
        (self.src / "src").mkdir(parents=True)
        (self.src / "Cargo.toml").write_text(
            '[workspace]\nmembers = ["mistralrs-cli"]\n', encoding="utf-8"
        )
        (self.src / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
        self.build_dir = self.tmp / "build"
        self.out_file = self.tmp / "out" / "mistralrs"
        self.out_file.parent.mkdir(parents=True)
        self.meta_out = self.tmp / "meta-fragment.json"

    def run_driver(self, toolchain: StubToolchain | None, extra: list[str]) -> subprocess.CompletedProcess[str]:
        env = toolchain.env() if toolchain is not None else dict(os.environ)
        cmd = [
            "bash",
            str(CARGO_DRIVER),
            "--src",
            str(self.src),
            "--build",
            str(self.build_dir),
            "--out",
            str(self.out_file),
            "--executable",
            "mistralrs",
            "--meta-out",
            str(self.meta_out),
            "--target",
            "mistralrs",
            *extra,
        ]
        return subprocess.run(cmd, capture_output=True, text=True, env=env)


class TestFullyStatic(CargoDriverTestCase):
    def test_stub_happy_path(self) -> None:
        stub = StubToolchain(self.tmp)
        result = self.run_driver(stub, ["--linkage", "fully-static"])
        self.assertEqual(result.returncode, 0, result.stderr)

        invocations = stub.invocations()
        # fetch phase, build phase and the provenance `cargo --version`.
        fetches = stub.subcommand("fetch")
        self.assertEqual(len(fetches), 1, invocations)
        self.assertIn("fetch --locked", fetches[0])
        builds = stub.subcommand("build")
        self.assertEqual(len(builds), 1, invocations)
        build_line = builds[0]
        for expected in (
            "build --locked --offline --release",
            "--target x86_64-unknown-linux-musl",
            "--bin mistralrs",
        ):
            self.assertIn(expected, build_line)

        # crt-static is pinned by the driver, never ambient.
        self.assertEqual(stub.rustflags(), "-C target-feature=+crt-static")

        # The executable is staged mode 0755 with the built content.
        self.assertTrue(self.out_file.exists())
        mode = stat.S_IMODE(self.out_file.stat().st_mode)
        self.assertEqual(mode, 0o755)
        self.assertIn("stub binary", self.out_file.read_text(encoding="utf-8"))

        # Provenance fragment: rustc/cargo recorded, cmake null (Cargo
        # driver), no container digest for a host build.
        fragment = json.loads(self.meta_out.read_text(encoding="utf-8"))
        self.assertEqual(fragment["compiler"], "rustc 1.90.0 (stub 2026-01-01)")
        self.assertEqual(fragment["cargo_version"], "cargo 1.90.0 (stub 2026-01-01)")
        self.assertIsNone(fragment["cmake_version"])
        self.assertIsNone(fragment["cuda_version"])
        self.assertIsNone(fragment["container_digest"])

    def test_offline_skips_fetch(self) -> None:
        stub = StubToolchain(self.tmp)
        result = self.run_driver(stub, ["--linkage", "fully-static", "--offline"])
        self.assertEqual(result.returncode, 0, result.stderr)
        # Only the build phase and the provenance --version run: no fetch.
        self.assertEqual(stub.subcommand("fetch"), [])
        self.assertIn("--offline", stub.subcommand("build")[0])

    def test_cargo_arg_passthrough(self) -> None:
        stub = StubToolchain(self.tmp)
        result = self.run_driver(
            stub,
            ["--linkage", "fully-static", "--cargo-arg", "--features", "--cargo-arg", "slow-features"],
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        build_line = stub.subcommand("build")[0]
        self.assertIn("--features slow-features", build_line)

    def test_aarch64_host_maps_to_aarch64_musl(self) -> None:
        stub = StubToolchain(self.tmp, host="aarch64-unknown-linux-gnu")
        result = self.run_driver(stub, ["--linkage", "fully-static"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--target aarch64-unknown-linux-musl", stub.subcommand("build")[0])


class TestNativeIsaRejection(CargoDriverTestCase):
    def test_target_cpu_native_is_rejected(self) -> None:
        stub = StubToolchain(self.tmp)
        for arg in ("-Ctarget-cpu=native", "-C target-cpu=native", "--config target-cpu=native"):
            with self.subTest(arg=arg):
                result = self.run_driver(
                    stub, ["--linkage", "fully-static", "--cargo-arg", arg]
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("host-native ISA leakage", result.stderr)
        # The driver must refuse BEFORE invoking cargo at all.
        self.assertEqual(stub.invocations(), [])

    def test_rejection_applies_to_driver_dependent_too(self) -> None:
        stub = StubToolchain(self.tmp)
        result = self.run_driver(
            stub,
            [
                "--linkage",
                "driver-dependent",
                "--image",
                "example.invalid/rust@sha256:" + "0" * 64,
                "--cargo-arg",
                "-Ctarget-cpu=native",
            ],
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("host-native ISA leakage", result.stderr)


class TestToolchainGuards(CargoDriverTestCase):
    def test_missing_musl_std_rejected(self) -> None:
        stub = StubToolchain(self.tmp, with_musl_std=False)
        result = self.run_driver(stub, ["--linkage", "fully-static"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("musl target std not installed", result.stderr)

    def test_unsupported_host_triple_rejected(self) -> None:
        stub = StubToolchain(self.tmp, host="x86_64-apple-darwin")
        result = self.run_driver(stub, ["--linkage", "fully-static"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unsupported rustc host triple", result.stderr)

    @unittest.skipUnless(shutil.which("cargo") is None, "cargo exists on PATH")
    def test_missing_toolchain_fails_actionably(self) -> None:
        result = self.run_driver(None, ["--linkage", "fully-static"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cargo not found in PATH", result.stderr)


class TestArgumentValidation(CargoDriverTestCase):
    def test_invalid_linkage_rejected(self) -> None:
        stub = StubToolchain(self.tmp)
        result = self.run_driver(stub, ["--linkage", "dynamic"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--linkage must be fully-static or driver-dependent", result.stderr)

    def test_missing_cargo_toml_rejected(self) -> None:
        stub = StubToolchain(self.tmp)
        empty_src = self.tmp / "empty-src"
        empty_src.mkdir()
        env = stub.env()
        result = subprocess.run(
            [
                "bash",
                str(CARGO_DRIVER),
                "--src",
                str(empty_src),
                "--build",
                str(self.build_dir),
                "--out",
                str(self.out_file),
                "--executable",
                "mistralrs",
                "--linkage",
                "fully-static",
                "--target",
                "mistralrs",
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no Cargo.toml", result.stderr)

    def test_missing_target_rejected(self) -> None:
        stub = StubToolchain(self.tmp)
        result = subprocess.run(
            [
                "bash",
                str(CARGO_DRIVER),
                "--src",
                str(self.src),
                "--build",
                str(self.build_dir),
                "--out",
                str(self.out_file),
                "--executable",
                "mistralrs",
                "--linkage",
                "fully-static",
            ],
            capture_output=True,
            text=True,
            env=stub.env(),
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("at least one --target is required", result.stderr)

    def test_driver_dependent_requires_image(self) -> None:
        stub = StubToolchain(self.tmp)
        result = self.run_driver(stub, ["--linkage", "driver-dependent"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires build.image", result.stderr)


class TestBuildEngineDispatch(CargoDriverTestCase):
    """scripts/build-engine.sh must route driver = \"cargo\" to cargo.sh."""

    def make_cargo_repo(self) -> tuple[Path, str]:
        repo = self.tmp / "upstream"
        repo.mkdir()
        (repo / "Cargo.toml").write_text(
            '[workspace]\nmembers = ["mistralrs-cli"]\n', encoding="utf-8"
        )
        (repo / "LICENSE").write_text("MIT test license\n", encoding="utf-8")
        run_git(["init", "-b", "main"], cwd=repo)
        run_git(["config", "user.email", "test@example.invalid"], cwd=repo)
        run_git(["config", "user.name", "Test"], cwd=repo)
        run_git(["add", "."], cwd=repo)
        run_git(["commit", "-m", "fixture"], cwd=repo)
        return repo, run_git(["rev-parse", "HEAD"], cwd=repo)

    def write_cargo_recipe(self, commit: str) -> Path:
        recipe_dir = self.tmp / "recipes" / "fake-cargo-engine"
        recipe_dir.mkdir(parents=True)
        (recipe_dir / "source.toml").write_text(
            'schema = 1\nname = "fake-cargo-engine"\n\n'
            "[source]\n"
            'repo = "https://example.invalid/fake-cargo-engine.git"\n'
            f'commit = "{commit}"\n'
            'upstream_version = "v0.0.1"\n'
            "submodules = []\n"
            "dep = []\n",
            encoding="utf-8",
        )
        (recipe_dir / "cpu-generic.toml").write_text(
            "revision = 1\n"
            'variant = "cpu-generic"\n'
            'mode = "build"\n'
            "patches = []\n"
            "\n"
            "[build]\n"
            'driver = "cargo"\n'
            'toolchain = "nix:pkgsStatic"\n'
            "args = []\n"
            'targets = ["mistralrs"]\n'
            "\n"
            "[compatibility]\n"
            'os = "linux"\n'
            'arch = "x86_64"\n'
            'backend = "cpu"\n'
            "cpu_features = []\n"
            'linkage = "fully-static"\n'
            'formats = ["gguf"]\n'
            "\n"
            "[package]\n"
            'executable = "mistralrs"\n'
            'adapter = "mistralrs"\n'
            "adapter_version = 1\n"
            "license_files = [\n"
            '  "LICENSE",\n'
            "]\n",
            encoding="utf-8",
        )
        return recipe_dir / "cpu-generic.toml"

    def test_build_engine_dispatches_to_cargo_driver(self) -> None:
        repo, commit = self.make_cargo_repo()
        recipe = self.write_cargo_recipe(commit)
        # The stub fails the build phase with a distinctive message: the
        # driver must surface it, proving the dispatch reached cargo.sh
        # with the mapped --cargo-arg interface (no --cmake-arg).
        stub = StubToolchain(self.tmp, build_fails=True)
        out_dir = self.tmp / "out"
        result = subprocess.run(
            [
                "bash",
                str(BUILD_ENGINE),
                str(recipe),
                "--out-dir",
                str(out_dir),
                "--source-dir",
                str(repo),
            ],
            capture_output=True,
            text=True,
            env=stub.env(),
        )
        self.assertNotEqual(result.returncode, 0)
        combined = result.stdout + result.stderr
        self.assertIn("cargo driver:", combined)
        self.assertIn("cargo build failed", combined)
        # The driver ran the fetch and build phases through the stub.
        invocations = stub.invocations()
        self.assertTrue(any("fetch --locked" in line for line in invocations), invocations)
        self.assertTrue(
            any(
                line.startswith("build ")
                and "--target x86_64-unknown-linux-musl" in line
                and "--bin mistralrs" in line
                for line in invocations
            ),
            invocations,
        )
        # No cmake driver may be involved for a cargo recipe.
        self.assertNotIn("cmake", combined.lower().replace("cmake_version", ""))

    def test_native_cargo_arg_rejected_through_build_engine(self) -> None:
        repo, commit = self.make_cargo_repo()
        # Patch the recipe with a rogue cargo arg.
        recipe = self.write_cargo_recipe(commit)
        text = recipe.read_text(encoding="utf-8").replace("args = []", 'args = ["-Ctarget-cpu=native"]')
        recipe.write_text(text, encoding="utf-8")
        stub = StubToolchain(self.tmp)
        out_dir = self.tmp / "out2"
        result = subprocess.run(
            [
                "bash",
                str(BUILD_ENGINE),
                str(recipe),
                "--out-dir",
                str(out_dir),
                "--source-dir",
                str(repo),
            ],
            capture_output=True,
            text=True,
            env=stub.env(),
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("host-native ISA leakage", result.stdout + result.stderr)
        # Refused before any cargo invocation.
        self.assertEqual(stub.invocations(), [])


class TestShippedRecipe(unittest.TestCase):
    def test_mistralrs_recipe_validates(self) -> None:
        self.assertTrue(MISTRALRS_RECIPE.exists(), "recipes/mistral.rs/cpu-generic.toml is missing")
        result = subprocess.run(
            ["python3", str(VALIDATE_RECIPE), str(MISTRALRS_RECIPE)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        merged = json.loads(result.stdout)
        self.assertEqual(merged["build"]["driver"], "cargo")
        self.assertEqual(merged["compatibility"]["linkage"], "fully-static")
        self.assertEqual(merged["compatibility"]["formats"], ["safetensors", "gguf"])
        self.assertEqual(merged["package"]["adapter"], "mistralrs")


if __name__ == "__main__":
    unittest.main()