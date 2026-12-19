#!/usr/bin/env python3
"""Hermetic end-to-end tests for the v0.1 release pipeline (workstream v0.1).

Runnable via:
    nix develop --command python3 -m unittest discover -s build/tests -v

Coverage:

1. Full local packaging (``scripts/package-llmmgr.sh --version v0.1``):
   all four release assets exist, ``sha256sum -c SHA256SUMS.txt`` passes,
   the raw binary passes ``verify-elf --class fully-static``, and
   ``llmmgr --version`` reports ``llmmgr 0.1``.
2. ``scripts/install.sh`` happy path over a loopback HTTP server: installs
   into a temp dir, the installed binary reports ``llmmgr 0.1``, and
   ``engine recipes --no-sync`` lists all 12 embedded recipes from a
   neutral working directory.
3. ``scripts/install.sh`` fail-closed tamper rejection: a 1-byte flip in
   the served ``.tar.gz`` makes the installer abort with a non-zero exit
   and NO ``llmmgr`` is created in the install dir.

The suite is fully offline and hermetic: the only "network" is a stdlib
``http.server`` on 127.0.0.1 serving the just-packaged assets.
"""

from __future__ import annotations

import http.server
import os
import pathlib
import shutil
import socket
import subprocess
import tempfile
import threading
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PACKAGE_SCRIPT = REPO_ROOT / "scripts" / "package-llmmgr.sh"
INSTALL_SCRIPT = REPO_ROOT / "scripts" / "install.sh"
VERIFY_ELF = REPO_ROOT / "nix" / "scripts" / "verify-elf.sh"

VERSION = "v0.1"
ASSET_BASE = f"llmmgr-{VERSION}-linux-x86_64"
EMBEDDED_RECIPE_COUNT = 12


def run(cmd: list[str], *, cwd: pathlib.Path | None = None,
        env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run a command, capturing output; the caller decides pass/fail."""
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
    )


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler with no per-request log spam."""

    def log_message(self, fmt: str, *args: object) -> None:  # noqa: A002
        pass


def serve_dir(directory: pathlib.Path) -> tuple[http.server.ThreadingHTTPServer, str]:
    """Serve ``directory`` on an ephemeral 127.0.0.1 port; return (server, base_url)."""
    handler = lambda *args, **kwargs: _QuietHandler(  # noqa: E731
        *args, directory=str(directory), **kwargs
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


class ReleasePackagingTest(unittest.TestCase):
    """Test 1: full local packaging, checksums, ELF gate and --version."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="llmmgr-release-test-"))
        cls.out_dir = cls.tmp / "dist"
        proc = run(
            [
                str(PACKAGE_SCRIPT),
                "--version",
                VERSION,
                "--out-dir",
                str(cls.out_dir),
            ],
            cwd=REPO_ROOT,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"package-llmmgr.sh failed ({proc.returncode}):\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_all_four_assets_exist(self) -> None:
        expected = {
            f"{ASSET_BASE}.tar.gz",
            f"{ASSET_BASE}.tar.zst",
            ASSET_BASE,
            "SHA256SUMS.txt",
        }
        actual = {p.name for p in self.out_dir.iterdir()}
        self.assertEqual(expected, actual, f"unexpected assets in {self.out_dir}")

    def test_sha256sums_verify(self) -> None:
        proc = run(["sha256sum", "-c", "SHA256SUMS.txt"], cwd=self.out_dir)
        self.assertEqual(proc.returncode, 0, f"sha256sum -c failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertEqual(proc.stdout.count("OK"), 3)

    def test_tarballs_contain_llmmgr_readme_license(self) -> None:
        for name in (f"{ASSET_BASE}.tar.gz", f"{ASSET_BASE}.tar.zst"):
            with self.subTest(archive=name):
                proc = run(["tar", "-tf", name], cwd=self.out_dir)
                self.assertEqual(proc.returncode, 0)
                self.assertEqual(
                    sorted(proc.stdout.split()),
                    ["LICENSE", "README.md", "llmmgr"],
                )

    def test_raw_binary_is_fully_static(self) -> None:
        proc = run(
            [str(VERIFY_ELF), "--class", "fully-static", "--arch", "x86_64", ASSET_BASE],
            cwd=self.out_dir,
        )
        self.assertEqual(proc.returncode, 0, f"verify-elf failed:\n{proc.stdout}\n{proc.stderr}")

    def test_raw_binary_reports_version(self) -> None:
        proc = run([f"./{ASSET_BASE}", "--version"], cwd=self.out_dir)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("llmmgr 0.1", proc.stdout)


class InstallScriptLoopbackTest(unittest.TestCase):
    """Tests 2+3: install.sh happy path and tamper rejection over loopback HTTP."""

    @classmethod
    def setUpClass(cls) -> None:
        # One packaging run feeds both the happy-path and tamper tests.
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="llmmgr-install-test-"))
        cls.assets = cls.tmp / "assets"
        proc = run(
            [
                str(PACKAGE_SCRIPT),
                "--version",
                VERSION,
                "--out-dir",
                str(cls.assets),
            ],
            cwd=REPO_ROOT,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"package-llmmgr.sh failed ({proc.returncode}):\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        cls.server, cls.base_url = serve_dir(cls.assets)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _install_env(self, install_dir: pathlib.Path) -> dict[str, str]:
        # Minimal, hermetic environment: neutral HOME, loopback release URL.
        env = dict(os.environ)
        env.update(
            {
                "LLMMGR_VERSION": VERSION,
                "LLMMGR_RELEASE_BASE_URL": self.base_url,
                "LLMMGR_INSTALL_DIR": str(install_dir),
                "HOME": str(self.tmp / "home"),
            }
        )
        (self.tmp / "home").mkdir(exist_ok=True)
        return env

    def test_happy_path_installs_and_lists_embedded_recipes(self) -> None:
        install_dir = self.tmp / "bin"
        proc = run(
            ["sh", str(INSTALL_SCRIPT)],
            cwd=self.tmp,
            env=self._install_env(install_dir),
        )
        self.assertEqual(proc.returncode, 0, f"install.sh failed:\n{proc.stdout}\n{proc.stderr}")

        binary = install_dir / "llmmgr"
        self.assertTrue(binary.is_file(), "llmmgr was not installed")

        proc = run([str(binary), "--version"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("llmmgr 0.1", proc.stdout)

        # The embedded recipe catalog (12 recipes) is reachable from a
        # neutral working directory (/tmp) with no repository checkout.
        proc = run([str(binary), "engine", "recipes", "--no-sync"], cwd=pathlib.Path("/tmp"))
        self.assertEqual(proc.returncode, 0, f"engine recipes failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn(f"{EMBEDDED_RECIPE_COUNT} recipe(s) listed", proc.stdout)

    def test_tampered_tarball_is_rejected_fail_closed(self) -> None:
        # Serve a TAMPERED copy: flip one byte in the middle of the .tar.gz.
        tampered_dir = self.tmp / "tampered"
        tampered_dir.mkdir()
        for asset in self.assets.iterdir():
            shutil.copy2(asset, tampered_dir / asset.name)
        tarball = tampered_dir / f"{ASSET_BASE}.tar.gz"
        data = bytearray(tarball.read_bytes())
        middle = len(data) // 2
        data[middle] ^= 0xFF
        tarball.write_bytes(bytes(data))

        server, base_url = serve_dir(tampered_dir)
        try:
            install_dir = self.tmp / "bin-tampered"
            env = self._install_env(install_dir)
            env["LLMMGR_RELEASE_BASE_URL"] = base_url
            proc = run(["sh", str(INSTALL_SCRIPT)], cwd=self.tmp, env=env)
            self.assertNotEqual(proc.returncode, 0, "install.sh must reject a tampered archive")
            self.assertFalse(
                (install_dir / "llmmgr").exists(),
                "llmmgr must NOT be installed from unverified bytes",
            )
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    # Bind-check guard: fail loudly if loopback networking is unavailable.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
    unittest.main()