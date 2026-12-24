#!/usr/bin/env python3
"""Regression tests for 0E finding F1 (container build ownership & cleanup trap).

Runnable via:
    nix develop --command python3 -m unittest discover -s build/tests -v

F1 (docs/evidence/build-verification.md#portable-gpu-builds): container builds ran as
root, so files written into host-mounted bind directories (/build,
/cargo-home) were root-owned. The host user could not remove them and the
scripts/build-engine.sh cleanup trap exited non-zero AFTER a successful,
already-published build. The fix under test:

1. build/drivers/cmake.sh and build/drivers/cargo.sh pass
   ``--user "$(id -u):$(id -g)"`` and ``-e HOME=/tmp`` to every docker run
   invocation that writes into a host-mounted bind directory, so container
   builds produce host-user-owned files.
2. scripts/build-engine.sh's on_exit trap captures the script's real exit
   status (``local rc=$?``), guards every ``rm -rf`` with a stderr warning
   instead of letting a cleanup failure propagate, and re-exits with the
   captured status.

The driver tests are fully offline: a stub ``docker`` on PATH records every
invocation and emulates the container side of the driver-dependent build
(creating the artifacts the drivers expect under the host directory mounted
at /build). No Docker daemon is required.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CMAKE_DRIVER = REPO_ROOT / "build" / "drivers" / "cmake.sh"
CARGO_DRIVER = REPO_ROOT / "build" / "drivers" / "cargo.sh"
BUILD_ENGINE = REPO_ROOT / "scripts" / "build-engine.sh"

IMAGE = "example.invalid/builder@sha256:" + "0" * 64
EXPECTED_USER = f"{os.getuid()}:{os.getgid()}"

# Stub docker: records every invocation (one line, %q-quoted) to
# $STUB_DOCKER_LOG and emulates the container side of a driver-dependent
# build. STUB_DRIVER (cmake|cargo) and STUB_EXECUTABLE select which
# post-build artifacts are created under the host directory mounted at
# /build, so the real drivers complete their happy path offline.
STUB_DOCKER_SCRIPT = r"""#!/usr/bin/env bash
set -euo pipefail

: "${STUB_DOCKER_LOG:?STUB_DOCKER_LOG must be set}"
printf '%q ' "$@" >>"$STUB_DOCKER_LOG"
printf '\n' >>"$STUB_DOCKER_LOG"

args="$*"

case "$args" in
  *"/build/container-build.sh"*)
    build_dir=""
    prev=""
    for arg in "$@"; do
      if [ "$prev" = "-v" ]; then
        case "$arg" in
          *:/build) build_dir="${arg%:/build}" ;;
        esac
      fi
      prev="$arg"
    done
    [ -n "$build_dir" ] || { echo "stub docker: no /build mount found" >&2; exit 70; }
    case "${STUB_DRIVER:-cmake}" in
      cmake)
        mkdir -p "$build_dir/bin"
        # Benign compile_commands.json: the driver's native-ISA audit must
        # pass (no -march/-mtune=native anywhere).
        printf '[{"directory": "/build", "command": "stub c++", "file": "/src/main.cpp"}]\n' \
          >"$build_dir/compile_commands.json"
        printf 'stub engine binary\n' >"$build_dir/bin/${STUB_EXECUTABLE:?STUB_EXECUTABLE must be set}"
        chmod 0755 "$build_dir/bin/$STUB_EXECUTABLE"
        ;;
      cargo)
        mkdir -p "$build_dir/target/release"
        printf 'stub engine binary\n' >"$build_dir/target/release/${STUB_EXECUTABLE:?STUB_EXECUTABLE must be set}"
        chmod 0755 "$build_dir/target/release/$STUB_EXECUTABLE"
        ;;
    esac
    ;;
  *"cargo fetch"*)
    # Dependency fetch phase: succeeds; the real cargo would populate
    # /cargo-home (a host-mounted directory). Nothing to emulate offline.
    ;;
  *version*)
    case "$args" in
      *nvcc*) printf 'release 12.8\n' ;;
      *rustc*) printf 'rustc 1.90.0 (stub 2026-01-01)\n' ;;
      *cargo*) printf 'cargo 1.90.0 (stub 2026-01-01)\n' ;;
      *cmake*) printf 'cmake version 3.22.1\n' ;;
      *) printf 'stub-toolchain 11.4.0 (stub)\n' ;;
    esac
    ;;
  *)
    ;;
esac
"""


def make_stub_docker(tmp: Path, *, driver: str, executable: str) -> tuple[Path, Path, dict]:
    """Create the stub docker on PATH; return (stub_bin_dir, log_path, env)."""
    stub_dir = tmp / "stub-bin"
    stub_dir.mkdir(parents=True, exist_ok=True)
    script = stub_dir / "docker"
    script.write_text(STUB_DOCKER_SCRIPT, encoding="utf-8")
    os.chmod(script, 0o755)
    log = tmp / "docker-invocations.log"
    env = dict(os.environ)
    env["PATH"] = f"{stub_dir}{os.pathsep}{env.get('PATH', '')}"
    env["STUB_DOCKER_LOG"] = str(log)
    env["STUB_DRIVER"] = driver
    env["STUB_EXECUTABLE"] = executable
    return stub_dir, log, env


def read_invocations(log: Path) -> list[str]:
    if not log.exists():
        return []
    return log.read_text(encoding="utf-8").splitlines()


def assert_ownership_flags(test: unittest.TestCase, invocation: str) -> None:
    """Every bind-writing docker run must carry --user uid:gid and HOME=/tmp."""
    test.assertIn("--user", invocation)
    test.assertIn(EXPECTED_USER, invocation)
    test.assertIn("-e HOME=/tmp", invocation)


class TestCmakeDriverContainerOwnership(unittest.TestCase):
    """cmake.sh driver-dependent builds must run the container as the user."""

    def test_container_build_runs_as_invoking_user(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llm-manager-f1-cmake-") as tmp_name:
            tmp = Path(tmp_name)
            src = tmp / "src"
            src.mkdir()
            (src / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.16)\nproject(fake_engine LANGUAGES CXX)\n",
                encoding="utf-8",
            )
            out = tmp / "out" / "llama-server"
            out.parent.mkdir()
            meta = tmp / "meta-fragment.json"
            _stub_dir, log, env = make_stub_docker(tmp, driver="cmake", executable="llama-server")

            result = subprocess.run(
                [
                    "bash",
                    str(CMAKE_DRIVER),
                    "--src",
                    str(src),
                    "--build",
                    str(tmp / "build"),
                    "--out",
                    str(out),
                    "--executable",
                    "llama-server",
                    "--linkage",
                    "driver-dependent",
                    "--image",
                    IMAGE,
                    "--backend",
                    "cpu",
                    "--target",
                    "llama-server",
                    "--meta-out",
                    str(meta),
                ],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)

            invocations = read_invocations(log)
            self.assertTrue(invocations, "stub docker recorded no invocations")

            # Exactly one invocation mounts the writable /build directory:
            # the container build. It must run as the invoking user.
            build_lines = [line for line in invocations if ":/build" in line]
            self.assertEqual(len(build_lines), 1, invocations)
            assert_ownership_flags(self, build_lines[0])

            # The read-only /src mount must NOT be confused with a bind
            # write; sanity-check the full happy path completed instead.
            self.assertTrue(out.is_file())
            mode = stat.S_IMODE(out.stat().st_mode)
            self.assertEqual(mode, 0o755)
            fragment = json.loads(meta.read_text(encoding="utf-8"))
            self.assertEqual(fragment["container_digest"], IMAGE)


class TestCargoDriverContainerOwnership(unittest.TestCase):
    """cargo.sh driver-dependent fetch+build must run containers as the user."""

    def test_fetch_and_build_runs_as_invoking_user(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llm-manager-f1-cargo-") as tmp_name:
            tmp = Path(tmp_name)
            src = tmp / "src"
            (src / "src").mkdir(parents=True)
            (src / "Cargo.toml").write_text(
                '[workspace]\nmembers = ["mistralrs-cli"]\n', encoding="utf-8"
            )
            (src / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
            out = tmp / "out" / "mistralrs"
            out.parent.mkdir()
            meta = tmp / "meta-fragment.json"
            _stub_dir, log, env = make_stub_docker(tmp, driver="cargo", executable="mistralrs")

            result = subprocess.run(
                [
                    "bash",
                    str(CARGO_DRIVER),
                    "--src",
                    str(src),
                    "--build",
                    str(tmp / "build"),
                    "--out",
                    str(out),
                    "--executable",
                    "mistralrs",
                    "--linkage",
                    "driver-dependent",
                    "--image",
                    IMAGE,
                    "--backend",
                    "cpu",
                    "--target",
                    "mistralrs",
                    "--meta-out",
                    str(meta),
                ],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)

            invocations = read_invocations(log)
            # The fetch phase writes into the host-mounted /cargo-home bind.
            fetch_lines = [
                line for line in invocations if ":/cargo-home" in line and ":/build" not in line
            ]
            self.assertEqual(len(fetch_lines), 1, invocations)
            assert_ownership_flags(self, fetch_lines[0])
            # The offline build phase mounts both /build and /cargo-home.
            build_lines = [line for line in invocations if ":/build" in line]
            self.assertEqual(len(build_lines), 1, invocations)
            self.assertIn(":/cargo-home", build_lines[0])
            assert_ownership_flags(self, build_lines[0])

            self.assertTrue(out.is_file())
            mode = stat.S_IMODE(out.stat().st_mode)
            self.assertEqual(mode, 0o755)


class TestCleanupTrapContract(unittest.TestCase):
    """build-engine.sh's EXIT trap must preserve the real exit status."""

    def test_trap_captures_status_guards_cleanup_and_reexits(self) -> None:
        text = BUILD_ENGINE.read_text(encoding="utf-8")
        match = re.search(r"^on_exit\(\) \{(.*?)^\}", text, re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(match, "on_exit() trap function not found in build-engine.sh")
        body = match.group(1)
        # The real exit status is captured before ANY cleanup command runs.
        self.assertRegex(body, r"local rc=\$\?")
        # Every rm -rf is failure-guarded: a cleanup failure warns on stderr
        # instead of propagating and clobbering the script's status (F1).
        # (Comment lines are excluded so prose mentioning rm -rf cannot
        # skew the count.)
        code_lines = [
            s.strip() for s in body.splitlines() if s.strip() and not s.strip().startswith("#")
        ]
        rm_count = sum(1 for s in code_lines if "rm -rf" in s)
        guarded_count = sum(1 for s in code_lines if s.startswith("if ! rm -rf"))
        self.assertGreater(rm_count, 0)
        self.assertEqual(rm_count, guarded_count, body)
        # The trap re-exits with the captured status as its last statement.
        self.assertRegex(body, r'exit "\$rc"')
        self.assertEqual(code_lines[-1], 'exit "$rc"')

    def test_failing_build_keeps_exact_exit_status_and_cleans_tmp_dir(self) -> None:
        """Behavioral: a recipe rejected by the validator exits with die()'s
        exact status (1) — the trap must not clobber it — and removes the
        mktemp temp directory on the way out."""
        with tempfile.TemporaryDirectory(prefix="llm-manager-f1-trap-") as tmp_name:
            tmp = Path(tmp_name)
            tmpdir = tmp / "tmpdir"
            tmpdir.mkdir()
            out_dir = tmp / "out"
            recipe_dir = tmp / "recipes" / "fake-engine"
            recipe_dir.mkdir(parents=True)
            (recipe_dir / "source.toml").write_text(
                'schema = 1\nname = "fake-engine"\n\n'
                "[source]\n"
                'repo = "https://example.invalid/fake-engine.git"\n'
                'commit = "' + "0" * 40 + '"\n'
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
                'driver = "cmake"\n'
                'toolchain = "nix:pkgsStatic"\n'
                "args = [\n"
                '  "-march=native",\n'
                "]\n"
                "targets = [\n"
                '  "llama-server",\n'
                "]\n"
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
                'executable = "llama-server"\n'
                'adapter = "llama-server"\n'
                "adapter_version = 1\n"
                "license_files = [\n"
                '  "LICENSE",\n'
                "]\n",
                encoding="utf-8",
            )
            env = dict(os.environ)
            env["TMPDIR"] = str(tmpdir)
            result = subprocess.run(
                [
                    "bash",
                    str(BUILD_ENGINE),
                    str(recipe_dir / "cpu-generic.toml"),
                    "--out-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                env=env,
            )
            # die() exits 1; the trap must preserve exactly that status.
            self.assertEqual(result.returncode, 1, msg=result.stdout + result.stderr)
            self.assertIn("recipe validation failed", result.stderr)
            # The trap removed the mktemp TMP_DIR it created.
            self.assertEqual(
                list(tmpdir.iterdir()), [], "trap must remove the mktemp temp directory"
            )


@unittest.skipUnless(shutil.which("shellcheck"), "shellcheck not on PATH")
class TestOwnedScriptsShellcheck(unittest.TestCase):
    """The F1-owned shell scripts must pass shellcheck cleanly."""

    def test_owned_scripts_pass_shellcheck(self) -> None:
        for script in (CMAKE_DRIVER, CARGO_DRIVER, BUILD_ENGINE):
            with self.subTest(script=script.name):
                result = subprocess.run(
                    ["shellcheck", str(script)], capture_output=True, text=True
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
