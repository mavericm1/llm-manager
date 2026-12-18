#!/usr/bin/env python3
"""Unit tests for the 0G package verification gates (build/verification/gates.py).

Runnable via:
    nix develop --command python3 -m unittest discover -s build/verification -v

All tests are offline and fast: gate logic is exercised against synthetic
staged directories, synthetic objdump lines, synthetic strace traces and a
fake crashing "server". The two tests that touch real host tools (Gate 2 on
a dynamic Nix binary, Gate 5 fast-crash under strace) skip cleanly when the
tools are absent, but pass inside `nix develop`.

Coverage (per the 0G workstream brief):
  1. Gate 1: tampered executable_sha256 fails; size/license/mode mismatches fail.
  2. Gate 2: a dynamic Nix-store binary fails the fully-static class.
  3. Gate 3: baseline audit rejects VEX/AVX2 instructions on cpu_features=[]
     while accepting the backward-compatible F3 0F BC / F3 0F BD tzcnt/lzcnt
     (rep bsf / rep bsr) encodings; avx2 audit rejects zmm/k-regs/EVEX and
     requires AVX2/VEX presence.
  4. Gate 4: the strace parser catches successful .so openat/openat2 lines
     (both strace line formats), ignores failed opens and pre-execve wrapper
     loads; the fully-static policy rejects any post-execve .so open; the
     driver-dependent policy allows system dirs but rejects /nix/store.
  5. Gate 5: a fast-crashing child fails immediately with its stderr tail
     instead of waiting out the startup timeout.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

# Keep the test run from littering build/verification with __pycache__.
sys.dont_write_bytecode = True

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gates  # noqa: E402

FAKE_SHA = hashlib.sha256(b"fake-executable-bytes").hexdigest()


def _write_json(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def make_staged(tmp: Path, *, exe_bytes: bytes = b"fake-executable-bytes",
                tamper_sha: str | None = None, tamper_size: int | None = None,
                licenses: tuple[str, ...] = ("LICENSE",),
                exe_mode: int = 0o755, exe_name: str = "llama-server") -> tuple[Path, dict]:
    """Create a minimal recipe-schema §10 staged directory and return
    (staged_dir, manifest)."""
    staged = tmp / "stage"
    (staged / "licenses").mkdir(parents=True)
    for name in licenses:
        (staged / "licenses" / name).write_text(f"license text for {name}\n", encoding="utf-8")
    exe = staged / exe_name
    exe.write_bytes(exe_bytes)
    os.chmod(exe, exe_mode)

    manifest = {
        "schema": 1,
        "name": "llama.cpp",
        "variant": "cpu-generic",
        "upstream_version": "b13449",
        "commit": "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e",
        "recipe_revision": 1,
        "mode": "build",
        "adapter": "llama-server",
        "adapter_version": 1,
        "executable": exe_name,
        "os": "linux",
        "arch": "x86_64",
        "backend": "cpu",
        "linkage": "fully-static",
        "cpu_features": [],
        "formats": ["gguf"],
        "executable_sha256": tamper_sha or hashlib.sha256(exe_bytes).hexdigest(),
        "executable_size": tamper_size if tamper_size is not None else len(exe_bytes),
        "license_files": list(licenses),
    }
    meta = {
        "schema": 1,
        "name": manifest["name"],
        "variant": manifest["variant"],
        "recipe_revision": 1,
        "mode": "build",
        "upstream_version": manifest["upstream_version"],
        "commit": manifest["commit"],
        "outputs": [{"path": exe_name, "sha256": manifest["executable_sha256"],
                     "size": manifest["executable_size"]}],
    }
    _write_json(staged / "manifest.unsigned.json", manifest)
    _write_json(staged / "meta.json", meta)
    return staged, manifest


def objdump_line(addr: str, byte_str: str, text: str) -> str:
    """Synthesize one objdump -d instruction line (tab-separated fields)."""
    return f"  {addr}:\t{byte_str}   \t{text}\n"


def rec(addr: str, byte_str: str, text: str) -> dict:
    parsed = gates.parse_objdump_line(objdump_line(addr, byte_str, text))
    assert parsed is not None, f"failed to parse synthetic line: {text!r}"
    return parsed


class TestGate1StagedContract(unittest.TestCase):
    def test_happy_path(self):
        with tempfile.TemporaryDirectory() as td:
            staged, manifest = make_staged(Path(td))
            result = gates.gate1_staged_contract(staged, manifest)
            self.assertEqual(result["status"], "pass", result["detail"])

    def test_tampered_executable_sha256_fails(self):
        with tempfile.TemporaryDirectory() as td:
            staged, manifest = make_staged(Path(td), tamper_sha="0" * 64)
            result = gates.gate1_staged_contract(staged, manifest)
            self.assertEqual(result["status"], "fail")
            joined = "\n".join(result["detail"])
            self.assertIn("sha256", joined)

    def test_wrong_size_fails(self):
        with tempfile.TemporaryDirectory() as td:
            staged, manifest = make_staged(Path(td), tamper_size=12345)
            result = gates.gate1_staged_contract(staged, manifest)
            self.assertEqual(result["status"], "fail")
            self.assertTrue(any("size" in d for d in result["detail"]))

    def test_missing_license_fails(self):
        with tempfile.TemporaryDirectory() as td:
            staged, manifest = make_staged(Path(td), licenses=("LICENSE", "LICENSE-extra"))
            # Manifest declares both, but only LICENSE is actually staged.
            (staged / "licenses" / "LICENSE-extra").unlink()
            result = gates.gate1_staged_contract(staged, manifest)
            self.assertEqual(result["status"], "fail")
            self.assertTrue(any("LICENSE-extra" in d for d in result["detail"]))

    def test_non_executable_mode_fails(self):
        with tempfile.TemporaryDirectory() as td:
            staged, manifest = make_staged(Path(td), exe_mode=0o644)
            result = gates.gate1_staged_contract(staged, manifest)
            self.assertEqual(result["status"], "fail")
            self.assertTrue(any("executable" in d for d in result["detail"]))

    def test_meta_manifest_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as td:
            staged, manifest = make_staged(Path(td))
            meta_path = staged / "meta.json"
            meta = json.loads(meta_path.read_text())
            meta["commit"] = "f" * 40
            _write_json(meta_path, meta)
            result = gates.gate1_staged_contract(staged, manifest)
            self.assertEqual(result["status"], "fail")
            self.assertTrue(any("commit" in d for d in result["detail"]))


class TestGate2ElfLinkage(unittest.TestCase):
    @unittest.skipUnless(shutil.which("verify-elf"), "verify-elf not in PATH")
    def test_dynamic_nix_binary_fails_fully_static(self):
        bash = shutil.which("bash")
        if not bash or "/nix/store/" not in bash:
            self.skipTest("no dynamic Nix-store binary available for this test")
        with tempfile.TemporaryDirectory() as td:
            staged, manifest = make_staged(Path(td), exe_bytes=Path(bash).read_bytes())
            result = gates.gate2_elf_linkage(staged, manifest)
            self.assertEqual(result["status"], "fail",
                             "dynamic Nix binary must fail the fully-static class")
            joined = "\n".join(result["detail"])
            self.assertTrue("DT_NEEDED" in joined or "PT_INTERP" in joined,
                            f"unexpected verify-elf failure output: {joined}")


class TestGate3IsaAudit(unittest.TestCase):
    def test_parse_objdump_line(self):
        r = rec("b1d37a", "f3 0f bc f8", "tzcnt  %eax,%edi")
        self.assertEqual(r["mnemonic"], "tzcnt")
        self.assertEqual(r["bytes"], ["f3", "0f", "bc", "f8"])
        self.assertEqual(r["operands"], "%eax,%edi")
        # Non-instruction lines parse to None.
        self.assertIsNone(gates.parse_objdump_line("Disassembly of section .text:"))
        self.assertIsNone(gates.parse_objdump_line(""))

    def test_baseline_rejects_vex(self):
        records = [rec("400100", "c5 fa 28 c1", "vaddps  %xmm1,%xmm0")]
        violations, metrics = gates.audit_baseline(records)
        self.assertEqual(metrics["vex_evex"], 1)
        self.assertTrue(any("vaddps" in v for v in violations))

    def test_baseline_rejects_ymm_and_sse3_plus(self):
        records = [
            rec("400104", "c5 f2 28 c1", "vaddps  %ymm1,%ymm0"),
            rec("400108", "f3 0f b8 c1", "popcnt  %ecx,%eax"),
        ]
        violations, metrics = gates.audit_baseline(records)
        self.assertEqual(metrics["ymm"], 1)
        self.assertEqual(metrics["sse3_plus"], 1)
        self.assertTrue(any("ymm" in v for v in violations))
        self.assertTrue(any("popcnt" in v for v in violations))

    def test_baseline_accepts_compatible_tzcnt_lzcnt(self):
        # F3 0F BC / F3 [REX] 0F BD are rep bsf / rep bsr on non-BMI CPUs
        # (0D report §6): NOT violations.
        records = [
            rec("b1d37a", "f3 0f bc f8", "tzcnt  %eax,%edi"),
            rec("b1d384", "f3 41 0f bc c8", "tzcnt  %r8d,%ecx"),
            rec("b05e45", "f3 48 0f bd ca", "lzcnt  %rdx,%rcx"),
            rec("400120", "0f bc c1", "bsf    %ecx,%eax"),
        ]
        violations, metrics = gates.audit_baseline(records)
        self.assertEqual(violations, [])
        self.assertEqual(metrics["tzcnt_compatible"], 2)
        self.assertEqual(metrics["lzcnt_compatible"], 1)

    def test_baseline_rejects_genuine_bmi1_tzcnt(self):
        # tzcnt WITHOUT the F3 prefix is the real BMI1 instruction.
        records = [rec("400124", "0f bc c1", "tzcnt  %ecx,%eax")]
        violations, metrics = gates.audit_baseline(records)
        self.assertEqual(metrics["tzcnt_lzcnt_violations"], 1)
        self.assertTrue(any("BMI1" in v for v in violations))

    def test_avx2_mode_requires_vex_and_rejects_avx512(self):
        ok = [rec("400100", "c5 fa 28 c1", "vaddps  %xmm1,%xmm0"),
              rec("400104", "c5 f2 28 c1", "vaddps  %ymm1,%ymm0")]
        violations, metrics = gates.audit_avx2(ok)
        self.assertEqual(violations, [])
        self.assertEqual(metrics["vex_evex"], 2)
        self.assertEqual(metrics["ymm"], 1)  # one instruction references ymm

        # zmm / k-regs / EVEX are AVX-512 → violations even in avx2 mode.
        bad = ok + [rec("400108", "62 f1 7c 48 28 c9", "vmovaps  %zmm1,%zmm0"),
                    rec("40010c", "62 f2 05 08 90 c1", "vpternlogd  $0x0,%k1,%k1,%zmm1")]
        violations, metrics = gates.audit_avx2(bad)
        self.assertGreaterEqual(metrics["zmm"], 1)
        self.assertGreaterEqual(metrics["kregs"], 1)
        self.assertGreaterEqual(metrics["evex"], 2)
        self.assertTrue(any("AVX-512" in v for v in violations))

    def test_avx2_mode_fails_without_avx2_instructions(self):
        records = [rec("400120", "0f bc c1", "bsf    %ecx,%eax")]
        violations, _ = gates.audit_avx2(records)
        self.assertTrue(any("no AVX2/VEX" in v for v in violations))

    def test_gate3_mode_selection(self):
        with tempfile.TemporaryDirectory() as td:
            staged, manifest = make_staged(Path(td))
            # cpu + no features → baseline; not a real ELF here, so only the
            # mode-selection logic is checked via a cuda manifest (skip).
            manifest_cuda = dict(manifest, backend="cuda")
            result = gates.gate3_isa_audit(staged, manifest_cuda)
            self.assertEqual(result["status"], "skip")


class TestGate4TraceParsing(unittest.TestCase):
    TRACE = "\n".join([
        '111 execve("/nix/store/xx-coreutils/bin/env", ["env", "-i"], 0x0 /* 2 vars */) = 0',
        '111 openat(AT_FDCWD, "/nix/store/xx-glibc/lib/libc.so.6", O_RDONLY|O_CLOEXEC) = 3',
        '111 openat(AT_FDCWD, "/nix/store/xx-gmp/lib/libgmp.so.10", O_RDONLY) = -1 ENOENT (No such file or directory)',
        '111 execve("/staged/llama-server", ["/staged/llama-server"], 0x0 /* 3 vars */) = 0',
        '222 openat(AT_FDCWD, "/nix/store/xx-plugin/libggml-cpu.so", O_RDONLY|O_CLOEXEC) = 5',
        '222 openat2(AT_FDCWD, "/staged/llama-server", { .flags = 0, .mode = 00 }, O_RDONLY) = 7',
        '[pid 333] openat(AT_FDCWD, "/usr/lib64/libcuda.so.1", O_RDONLY|O_CLOEXEC) = 8',
        '222 +++ exited with 0 +++',
    ]) + "\n"

    def parse(self, tmp: Path) -> dict:
        trace = tmp / "trace.txt"
        trace.write_text(self.TRACE, encoding="utf-8")
        return gates.parse_trace(trace, "/staged/llama-server")

    def test_is_so_path(self):
        self.assertTrue(gates.is_so_path("/x/libfoo.so"))
        self.assertTrue(gates.is_so_path("/x/libfoo.so.1"))
        self.assertTrue(gates.is_so_path("/x/libfoo.so.1.2.3"))
        self.assertFalse(gates.is_so_path("/x/libfoo.a"))
        self.assertFalse(gates.is_so_path("/x/model.gguf"))

    def test_parser_splits_pre_and_post_execve(self):
        with tempfile.TemporaryDirectory() as td:
            parsed = self.parse(Path(td))
            self.assertEqual(parsed["execve_line"], 3)
            # pre-execve: env's own successful libc.so.6 open; the libgmp
            # ENOENT (= -1) must NOT count.
            self.assertEqual([o["path"] for o in parsed["pre_so_opens"]],
                             ["/nix/store/xx-glibc/lib/libc.so.6"])
            # post-execve: the plugin .so (openat), the system libcuda (both
            # strace line formats); the non-.so openat2 of the binary itself
            # must NOT count.
            self.assertEqual([o["path"] for o in parsed["post_so_opens"]],
                             ["/nix/store/xx-plugin/libggml-cpu.so", "/usr/lib64/libcuda.so.1"])

    def test_fully_static_rejects_any_post_execve_so(self):
        with tempfile.TemporaryDirectory() as td:
            parsed = self.parse(Path(td))
            violations = gates.so_policy(parsed["post_so_opens"], "fully-static")
            self.assertEqual(len(violations), 2)

    def test_driver_dependent_allowlist(self):
        with tempfile.TemporaryDirectory() as td:
            parsed = self.parse(Path(td))
            violations = gates.so_policy(parsed["post_so_opens"], "driver-dependent")
            # /usr/lib64/libcuda.so.1 allowed; /nix/store plugin .so rejected.
            self.assertEqual(len(violations), 1)
            self.assertIn("/nix/store/xx-plugin/libggml-cpu.so", violations[0])

    def test_fully_static_zero_opens_passes(self):
        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "trace.txt"
            trace.write_text(
                '111 execve("/staged/llama-server", [], 0x0 /* 0 vars */) = 0\n'
                '111 openat(AT_FDCWD, "/staged/model.gguf", O_RDONLY) = 3\n'
                '111 +++ exited with 0 +++\n',
                encoding="utf-8",
            )
            parsed = gates.parse_trace(trace, "/staged/llama-server")
            self.assertEqual(parsed["post_so_opens"], [])
            self.assertEqual(gates.so_policy([], "fully-static"), [])


class TestGate5FastCrash(unittest.TestCase):
    @unittest.skipUnless(shutil.which("strace"), "strace not in PATH")
    def test_fast_crash_fails_immediately_with_stderr_tail(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            staged, manifest = make_staged(tmp)
            fake = staged / "llama-server"
            fake.write_text("#!/bin/sh\necho 'boom: fake crash marker' >&2\nexit 3\n",
                            encoding="utf-8")
            fake.chmod(0o755)
            manifest["executable"] = "llama-server"
            model = tmp / "model.gguf"
            model.write_bytes(b"GGUF")

            t0 = time.monotonic()
            g4, g5 = gates.run_inference_gates(staged, manifest, model,
                                               startup_timeout=30.0, grace=5.0)
            elapsed = time.monotonic() - t0

            self.assertEqual(g5["status"], "fail")
            detail = "\n".join(g5["detail"])
            self.assertIn("boom: fake crash marker", detail)
            self.assertIn("exited before becoming ready", detail)
            # Fast crash detection: returned far before the 30s timeout.
            self.assertLess(elapsed, 15.0,
                            f"gate 5 waited {elapsed:.1f}s instead of failing fast")
            # The crashed fake is a dynamic /bin/sh script: its own runtime
            # .so loads appear after its execve, so gate 4 must fail too.
            self.assertEqual(g4["status"], "fail")


class TestMainReport(unittest.TestCase):
    def test_gate1_failure_skips_remaining_gates_and_exits_1(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            staged, manifest = make_staged(tmp, tamper_sha="0" * 64)
            model = tmp / "model.gguf"
            model.write_bytes(b"GGUF")
            report_path = tmp / "report.json"
            rc = gates.main([str(staged), "--model", str(model),
                             "--report", str(report_path)])
            self.assertEqual(rc, 1)
            report = json.loads(report_path.read_text())
            self.assertFalse(report["passed"])
            self.assertEqual(len(report["gates"]), 5)
            self.assertEqual(report["gates"][0]["status"], "fail")
            self.assertTrue(all(g["status"] == "skip" for g in report["gates"][1:]))
            self.assertEqual(report["schema"], 1)
            self.assertEqual(report["variant"], "cpu-generic")


if __name__ == "__main__":
    unittest.main()
