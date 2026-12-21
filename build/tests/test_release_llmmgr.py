#!/usr/bin/env python3
"""Hermetic end-to-end tests for the multi-platform release pipeline.

Runnable via:
    nix develop --command python3 -m unittest discover -s build/tests -v

Coverage:

1. Full local packaging (``scripts/package-llmmgr.sh --version v0.1
   --target all``): all NINE release assets (linux-x86_64, linux-arm64 and
   darwin-arm64 x .tar.gz / .tar.zst / raw) plus SHA256SUMS.txt exist,
   ``sha256sum -c SHA256SUMS.txt`` passes over all of them, both Linux
   binaries pass ``verify-elf --class fully-static`` (x86_64 and aarch64),
   and the darwin-arm64 raw binary starts with the Mach-O 64-bit ARM64
   magic header.
2. ``scripts/install.sh`` happy path on the host (linux-x86_64) over a
   loopback HTTP server: installs into a temp dir, the installed binary
   reports ``llmmgr 0.1``, and ``engine recipes --no-sync`` lists all 13
   embedded recipes from a neutral working directory.
3. ``scripts/install.sh`` fail-closed tamper rejection: a 1-byte flip in
   the served ``.tar.gz`` makes the installer abort with a non-zero exit
   and NO ``llmmgr`` is created in the install dir.
4. ``scripts/install.sh`` platform-override selection: ``LLMMGR_OS=Darwin
   LLMMGR_ARCH=arm64`` and ``LLMMGR_OS=Linux LLMMGR_ARCH=aarch64``
   download and SHA-256-verify the EXACT darwin-arm64 / linux-arm64
   tarballs from loopback HTTP and install the matching binary (Mach-O
   ARM64 magic / fully-static AArch64 ELF), and an unsupported
   ``Darwin``/``x86_64`` combination is rejected cleanly.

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
TARGETS = ("linux-x86_64", "linux-arm64", "darwin-arm64")
ASSET_BASE = f"llmmgr-{VERSION}-linux-x86_64"

# Mach-O 64-bit ARM64 magic header: MH_MAGIC_64 (0xFEEDFACF, little-endian
# cf fa ed fe) + MH_CPU_TYPE_ARM64 (0x0100000C, little-endian 0c 00 00 01).
MACHO_ARM64_MAGIC = b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01"

# The embedded catalog ships 35 recipes including llama.cpp/prebuilt-metal and stable-diffusion.cpp.
EMBEDDED_RECIPE_COUNT = 35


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
    """Test 1: multi-platform packaging, checksums, linkage gates, magic."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="llmmgr-release-test-"))
        cls.out_dir = cls.tmp / "dist"
        proc = run(
            [
                str(PACKAGE_SCRIPT),
                "--version",
                VERSION,
                "--target",
                "all",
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

    def test_all_nine_assets_plus_manifest_exist(self) -> None:
        expected = {"SHA256SUMS.txt"}
        for target in TARGETS:
            base = f"llmmgr-{VERSION}-{target}"
            expected |= {f"{base}.tar.gz", f"{base}.tar.zst", base}
        actual = {p.name for p in self.out_dir.iterdir()}
        self.assertEqual(expected, actual, f"unexpected assets in {self.out_dir}")

    def test_sha256sums_verify(self) -> None:
        proc = run(["sha256sum", "-c", "SHA256SUMS.txt"], cwd=self.out_dir)
        self.assertEqual(proc.returncode, 0, f"sha256sum -c failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertEqual(proc.stdout.count("OK"), 9)

    def test_tarballs_contain_llmmgr_readme_license(self) -> None:
        for target in TARGETS:
            for name in (
                f"llmmgr-{VERSION}-{target}.tar.gz",
                f"llmmgr-{VERSION}-{target}.tar.zst",
            ):
                with self.subTest(archive=name):
                    proc = run(["tar", "-tf", name], cwd=self.out_dir)
                    self.assertEqual(proc.returncode, 0)
                    self.assertEqual(
                        sorted(proc.stdout.split()),
                        ["LICENSE", "README.md", "llmmgr"],
                    )

    def test_linux_binaries_are_fully_static(self) -> None:
        for target, arch in (("linux-x86_64", "x86_64"), ("linux-arm64", "aarch64")):
            with self.subTest(target=target):
                proc = run(
                    [
                        str(VERIFY_ELF),
                        "--class",
                        "fully-static",
                        "--arch",
                        arch,
                        f"llmmgr-{VERSION}-{target}",
                    ],
                    cwd=self.out_dir,
                )
                self.assertEqual(
                    proc.returncode, 0, f"verify-elf failed:\n{proc.stdout}\n{proc.stderr}"
                )

    def test_darwin_arm64_binary_has_macho_magic(self) -> None:
        raw = (self.out_dir / f"llmmgr-{VERSION}-darwin-arm64").read_bytes()
        self.assertEqual(raw[:8], MACHO_ARM64_MAGIC)


class InstallScriptLoopbackTest(unittest.TestCase):
    """Tests 2-4: happy path, tamper rejection, platform-override selection."""

    @classmethod
    def setUpClass(cls) -> None:
        # One packaging run feeds the happy-path, tamper and override tests.
        cls.tmp = pathlib.Path(tempfile.mkdtemp(prefix="llmmgr-install-test-"))
        cls.assets = cls.tmp / "assets"
        proc = run(
            [
                str(PACKAGE_SCRIPT),
                "--version",
                VERSION,
                "--target",
                "all",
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

        # The embedded recipe catalog (35 recipes) is reachable from a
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

    def test_platform_override_darwin_arm64_installs_macho_binary(self) -> None:
        # LLMMGR_OS/LLMMGR_ARCH overrides select the darwin-arm64 asset;
        # the installed binary must be the Mach-O 64-bit ARM64 executable
        # (the host cannot execute it — install.sh skips the self-test).
        install_dir = self.tmp / "bin-darwin"
        env = self._install_env(install_dir)
        env["LLMMGR_OS"] = "Darwin"
        env["LLMMGR_ARCH"] = "arm64"
        proc = run(["sh", str(INSTALL_SCRIPT)], cwd=self.tmp, env=env)
        self.assertEqual(proc.returncode, 0, f"install.sh failed:\n{proc.stdout}\n{proc.stderr}")

        binary = install_dir / "llmmgr"
        self.assertTrue(binary.is_file(), "darwin-arm64 llmmgr was not installed")
        self.assertEqual(
            binary.read_bytes()[:8],
            MACHO_ARM64_MAGIC,
            "installed binary is not the darwin-arm64 Mach-O 64-bit ARM64 executable",
        )

    def test_platform_override_linux_arm64_installs_static_aarch64_binary(self) -> None:
        # LLMMGR_OS/LLMMGR_ARCH overrides select the linux-arm64 asset; the
        # installed binary must be the fully-static AArch64 ELF.
        install_dir = self.tmp / "bin-linux-arm64"
        env = self._install_env(install_dir)
        env["LLMMGR_OS"] = "Linux"
        env["LLMMGR_ARCH"] = "aarch64"
        proc = run(["sh", str(INSTALL_SCRIPT)], cwd=self.tmp, env=env)
        self.assertEqual(proc.returncode, 0, f"install.sh failed:\n{proc.stdout}\n{proc.stderr}")

        binary = install_dir / "llmmgr"
        self.assertTrue(binary.is_file(), "linux-arm64 llmmgr was not installed")
        proc = run(
            [str(VERIFY_ELF), "--class", "fully-static", "--arch", "aarch64", str(binary)]
        )
        self.assertEqual(
            proc.returncode, 0,
            f"installed binary is not the fully-static linux-arm64 ELF:\n{proc.stdout}\n{proc.stderr}",
        )

    def test_unsupported_platform_darwin_x86_64_is_rejected(self) -> None:
        # Intel macOS has no release asset: the installer must fail cleanly
        # and install NOTHING.
        install_dir = self.tmp / "bin-unsupported"
        env = self._install_env(install_dir)
        env["LLMMGR_OS"] = "Darwin"
        env["LLMMGR_ARCH"] = "x86_64"
        proc = run(["sh", str(INSTALL_SCRIPT)], cwd=self.tmp, env=env)
        self.assertNotEqual(proc.returncode, 0, "install.sh must reject Darwin/x86_64")
        self.assertFalse(
            (install_dir / "llmmgr").exists(),
            "llmmgr must NOT be installed for an unsupported platform",
        )


if __name__ == "__main__":
    # Bind-check guard: fail loudly if loopback networking is unavailable.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
    unittest.main()