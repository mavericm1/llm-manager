#!/usr/bin/env python3
"""0G package verification gates for llm-manager engine artifacts (Phase 0).

Implements the five release gates from ARCHITECTURE.md §5 ("Release
verification") against a 0C staged artifact directory (recipe-schema.md §10
layout: <executable>, licenses/, meta.json, manifest.unsigned.json):

  Gate 1 — staged contract & digest integrity: meta.json + manifest
           cross-checks, every manifest license file present under
           licenses/, executable existence/mode, exact executable_sha256
           and executable_size.
  Gate 2 — ELF linkage allowlist: runs the Nix-provided ``verify-elf``
           with the class/backend/glibc-max/arch derived from the staged
           manifest (fully-static: zero DT_NEEDED, no PT_INTERP;
           driver-dependent: standard interpreter, backend allowlist,
           glibc ceiling).
  Gate 3 — ISA disassembly audit (objdump -d):
           * backend == "cpu" and cpu_features == []: ZERO VEX/EVEX/
             ymm/zmm/k-register/FMA/F16C/SSE3+ instructions. GCC's
             backward-compatible tzcnt/lzcnt encodings (F3 0F BC /
             F3 0F BD = rep bsf / rep bsr, documented in
             docs/evidence/build-verification.md#cpu-instruction-audit) are recognized and
             NOT counted as violations, while genuine BMI/AVX/AVX2/AVX-512
             instructions (tzcnt/lzcnt WITHOUT the F3 prefix, VEX, EVEX)
             are still caught.
           * backend == "cpu" with "avx2" in cpu_features and no avx512*
             feature: AVX2/VEX instructions MUST be present AND there must
             be ZERO AVX-512 instructions (zmm, k-regs, EVEX).
  Gate 4 — clean-environment runtime shared-library load trace: the server
           runs inside ``env -i HOME=<tmp> TMPDIR=<tmp> PATH=/nonexistent``
           (zero LD_LIBRARY_PATH) under
           ``strace -f -e trace=openat,openat2,execve``. Every successful
           openat/openat2 of a *.so / *.so.* file AFTER the engine's execve
           is inspected (the wrapper ``env`` binary's own pre-exec library
           loads are excluded — they are not the engine's). fully-static:
           must open ZERO .so files. driver-dependent: every opened .so
           must be inside the OS/driver system-library allowlist; zero
           application .so and zero /nix/store/*.so.
  Gate 5 — real end-to-end inference smoke test on the same traced run:
           GET /health (raced against child exit — fast crash returns the
           stderr tail immediately), GET /v1/models, non-streaming and
           streaming POST /v1/chat/completions, then SIGTERM with bounded
           grace and SIGKILL escalation on hang.

Usage (normally via run-gates.sh):

    gates.py <staged-dir> --model <tiny.gguf> [--report <gate-report.json>]

Writes a canonical JSON per-digest evidence report to --report (or stdout
when omitted). Exit code: 0 iff ALL five gates pass, 1 otherwise.

Python 3 stdlib only. Never executes anything except the staged executable
(gated by Gates 1–2 first), strace, env, objdump and verify-elf.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------

GATE_NAMES = {
    1: "staged-contract-integrity",
    2: "elf-linkage-allowlist",
    3: "isa-disassembly-audit",
    4: "clean-env-so-load-trace",
    5: "real-inference-smoke-test",
}

# OS/driver system-library allowlist for driver-dependent runtime traces:
# host distro library directories only. Anything else (application .so,
# /nix/store/*.so, user paths) is a violation. GPU driver libraries
# (libcuda*, libnvidia-*, libvulkan) live in these directories on the
# supported baselines (ARCHITECTURE.md §5).
SYSTEM_SO_PREFIXES = ("/lib/", "/lib64/", "/usr/lib/", "/usr/lib64/")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return doc


def gate_result(gate_id: int, status: str, detail, metrics=None) -> dict:
    """status: "pass" | "fail" | "skip". Only "pass" counts as passed."""
    return {
        "gate": gate_id,
        "name": GATE_NAMES[gate_id],
        "status": status,
        "passed": status == "pass",
        "detail": detail if isinstance(detail, list) else [detail],
        "metrics": metrics or {},
    }


# --------------------------------------------------------------------------
# Gate 1 — staged contract & digest integrity
# --------------------------------------------------------------------------


def gate1_staged_contract(staged: Path, manifest: dict) -> dict:
    errors: list[str] = []
    metrics: dict = {}

    if manifest.get("schema") != 1:
        errors.append(f"manifest.unsigned.json: schema must be 1, got {manifest.get('schema')!r}")

    meta_path = staged / "meta.json"
    meta: dict | None = None
    if not meta_path.is_file():
        errors.append("meta.json: missing")
    else:
        try:
            meta = load_json(meta_path)
        except (OSError, ValueError) as exc:
            errors.append(f"meta.json: unreadable: {exc}")
    if meta is not None:
        if meta.get("schema") != 1:
            errors.append(f"meta.json: schema must be 1, got {meta.get('schema')!r}")
        for key in ("name", "variant", "upstream_version", "commit", "recipe_revision"):
            if meta.get(key) != manifest.get(key):
                errors.append(
                    f"meta.json: {key}={meta.get(key)!r} does not match "
                    f"manifest.unsigned.json {key}={manifest.get(key)!r}"
                )
        outputs = meta.get("outputs")
        if not isinstance(outputs, list) or not outputs:
            errors.append("meta.json: outputs must be a non-empty list")
        else:
            exe_name = manifest.get("executable")
            match = [o for o in outputs if isinstance(o, dict) and o.get("path") == exe_name]
            if not match:
                errors.append(f"meta.json: outputs has no entry for executable '{exe_name}'")
            else:
                out = match[0]
                if out.get("sha256") != manifest.get("executable_sha256"):
                    errors.append(
                        "meta.json: outputs sha256 does not match manifest executable_sha256"
                    )
                if out.get("size") != manifest.get("executable_size"):
                    errors.append("meta.json: outputs size does not match manifest executable_size")

    # licenses/: every manifest license_files entry must be staged under
    # licenses/<basename> (flat layout, unique basenames per recipe schema).
    license_files = manifest.get("license_files")
    if not isinstance(license_files, list) or not license_files:
        errors.append("manifest.unsigned.json: license_files must be a non-empty list")
        license_files = []
    missing_licenses = 0
    for rel in license_files:
        staged_license = staged / "licenses" / os.path.basename(str(rel))
        if not staged_license.is_file() or staged_license.stat().st_size == 0:
            errors.append(f"licenses/: missing or empty {staged_license.relative_to(staged)}")
            missing_licenses += 1
    metrics["license_files_expected"] = len(license_files)
    metrics["license_files_missing"] = missing_licenses

    # executable: existence, mode, exact size and digest
    exe_name = manifest.get("executable")
    exe = staged / str(exe_name)
    if not exe.is_file():
        errors.append(f"executable '{exe_name}': missing or not a regular file")
    else:
        mode = exe.stat().st_mode
        if not mode & 0o111:
            errors.append(f"executable '{exe_name}': not executable (mode {mode & 0o7777:04o})")
        metrics["executable_mode"] = f"{mode & 0o7777:04o}"
        actual_size = exe.stat().st_size
        metrics["executable_size_actual"] = actual_size
        metrics["executable_size_manifest"] = manifest.get("executable_size")
        if actual_size != manifest.get("executable_size"):
            errors.append(
                f"executable '{exe_name}': size {actual_size} != manifest executable_size "
                f"{manifest.get('executable_size')}"
            )
        actual_sha = sha256_file(exe)
        metrics["executable_sha256_actual"] = actual_sha
        metrics["executable_sha256_manifest"] = manifest.get("executable_sha256")
        if actual_sha != manifest.get("executable_sha256"):
            errors.append(
                f"executable '{exe_name}': sha256 {actual_sha} != manifest executable_sha256 "
                f"{manifest.get('executable_sha256')}"
            )

    return gate_result(1, "fail" if errors else "pass", errors or "staged contract intact", metrics)


# --------------------------------------------------------------------------
# Gate 2 — ELF linkage allowlist (verify-elf)
# --------------------------------------------------------------------------


def verify_elf_argv(manifest: dict, exe: Path, staged: Path | None = None) -> list[str]:
    linkage = manifest.get("linkage")
    argv = ["verify-elf", "--class", str(linkage), "--arch", str(manifest.get("arch"))]
    if linkage in ("driver-dependent", "prebuilt-upstream"):
        argv += [
            "--backend",
            str(manifest.get("backend")),
            "--glibc-max",
            str(manifest.get("glibc_min")),
        ]
    if linkage == "prebuilt-upstream":
        if staged is not None:
            argv += ["--package-root", str(staged)]
        if manifest.get("name"):
            argv += ["--engine", str(manifest.get("name"))]
    argv.append(str(exe))
    return argv


def gate2_elf_linkage(staged: Path, manifest: dict) -> dict:
    exe = staged / str(manifest.get("executable"))
    argv = verify_elf_argv(manifest, exe, staged=staged)
    proc = subprocess.run(argv, capture_output=True, text=True)
    output = (proc.stdout + proc.stderr).strip()
    metrics = {"verify_elf_argv": argv, "verify_elf_exit": proc.returncode}
    if proc.returncode == 0:
        return gate_result(2, "pass", output.splitlines() or ["verify-elf: PASS"], metrics)
    return gate_result(2, "fail", output.splitlines() or ["verify-elf failed"], metrics)


# --------------------------------------------------------------------------
# Gate 3 — ISA disassembly audit (objdump -d)
# --------------------------------------------------------------------------

# An objdump instruction line: "<spaces><addr>:\t<byte bytes>\t<mnemonic> <operands>"
_OBJDUMP_LINE = re.compile(r"^\s*(?P<addr>[0-9a-f]+):\t(?P<rest>.*)$")

_VEX_MNEMONIC = re.compile(r"^v[a-z]")
# NOTE: no leading \b — "%" is a non-word character, so \b% never matches.
_YMM_REG = re.compile(r"%ymm\d+")
_ZMM_REG = re.compile(r"%zmm\d+")
_KREG = re.compile(r"%k\d+")
_FMA_MNEMONIC = re.compile(r"^vf[n]?m(add|sub)")
_F16C_MNEMONICS = {"vcvtph2ps", "vcvtps2ph"}

# Non-VEX instructions that require a non-baseline ISA extension. Any of
# these in a cpu_features == [] binary is a violation (SSE3/SSSE3/SSE4.x,
# BMI1/BMI2, ADX, MOVBE). tzcnt/lzcnt are handled separately via their raw
# encoding (F3 0F BC / F3 0F BD backward-compatible forms are allowed).
_BASELINE_FORBIDDEN_MNEMONICS = frozenset(
    {
        # SSE3
        "lddqu", "fisttp", "fisttpl", "ldscr", "stscr",
        # SSSE3
        "pabsb", "pabsw", "pabsd", "pabsq", "phaddd", "phaddw", "phaddsw",
        "phsubd", "phsubw", "phsubsw", "pmaddubsw", "pmulhrsw", "pshufb",
        # SSE4.1
        "pcmpgtq", "pmulld", "pblendvb", "pblendvw", "ptest", "pcmpeqq",
        "pminsb", "pminsw", "pminuw", "pmaxsb", "pmaxsw", "pmaxuw",
        "pmovsxbw", "pmovsxwd", "pmovsxwq", "pmovzxbw", "pmovzxwd", "pmovzxwq",
        "phminposuw", "roundsd", "roundss", "blendvps", "blendvpd",
        "insertps", "extractps", "palignr",
        # SSE4.2
        "popcnt",
        # BMI1
        "andn", "blsr", "blsic", "blsmsk", "bzhi",
        # BMI2
        "pdep", "pext", "shlx", "shrx", "sarx", "rorx", "mulx",
        # ADX
        "adcx", "adox",
        # MOVBE
        "movbe",
    }
)

# SSE4.2 string-compare instructions (PCMPESTR*/PCMPISTR* in any objdump
# spelling) and AVX-512-specific mnemonics (all VEX/EVEX-prefixed).
_FORBIDDEN_PREFIXES = ("pcmpestr", "pcmpistr")
_AVX512_MNEMONIC_PREFIXES = (
    "vpternlog", "vpopcnt", "vpcompress", "vpexpand", "vscatter", "vgatherq",
    "vpconflict", "vpscdat", "vpsraqq", "vplzcnt", "vpmovm2",
    "vpmov2m", "vpord", "vpandd", "vptestm",
)

_REX_PREFIXES = frozenset(f"{i:02x}" for i in range(0x40, 0x50))


def parse_objdump_line(line: str) -> dict | None:
    """Parse one objdump -d instruction line; return None for non-instruction
    lines (headers, blanks, ...)."""
    m = _OBJDUMP_LINE.match(line)
    if not m:
        return None
    rest = m.group("rest")
    # rest is either "<bytes>\t<text>" or "\t<text>" or "<text>"
    if "\t" in rest:
        byte_part, text = rest.split("\t", 1)
    else:
        byte_part, text = "", rest
    byte_list = byte_part.split()
    if byte_list and not all(re.fullmatch(r"[0-9a-f]{2}", b) for b in byte_list):
        # Not a byte sequence — treat the whole rest as text.
        byte_list, text = [], rest
    text = text.strip()
    if not text:
        return None
    parts = text.split(None, 1)
    mnemonic = parts[0].lower()
    operands = parts[1] if len(parts) > 1 else ""
    if not re.fullmatch(r"[a-z][a-z0-9._]*", mnemonic):
        return None  # e.g. "(bad)" or filler
    return {
        "addr": m.group("addr"),
        "bytes": byte_list,
        "mnemonic": mnemonic,
        "operands": operands,
    }


def iter_disassembly(exe: Path):
    """Stream `objdump -d` and yield parsed instruction records."""
    proc = subprocess.Popen(
        ["objdump", "-d", str(exe)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1 << 16,
    )
    assert proc.stdout is not None
    assert proc.stderr is not None
    try:
        for line in proc.stdout:
            if "\t" not in line:
                continue
            rec = parse_objdump_line(line)
            if rec is not None:
                yield rec
    finally:
        proc.stdout.close()
        stderr_text = proc.stderr.read().strip()
        proc.stderr.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"objdump -d failed (exit {rc}): {stderr_text or exe}")


def _is_tzcnt_lzcnt_compatible(rec: dict) -> bool:
    """True when tzcnt/lzcnt uses the backward-compatible encoding
    F3 [REX] 0F BC (tzcnt == rep bsf) / F3 [REX] 0F BD (lzcnt == rep bsr),
    which executes as plain bsf/bsr on CPUs without BMI1/LZCNT
    (docs/evidence/build-verification.md#cpu-instruction-audit). A tzcnt/lzcnt WITHOUT the F3
    prefix is the genuine BMI1/LZCNT instruction and returns False."""
    b = rec["bytes"]
    op = "bc" if rec["mnemonic"] == "tzcnt" else "bd"
    if len(b) < 4 or b[0] != "f3":
        return False
    idx = 1
    if b[idx] in _REX_PREFIXES:
        idx += 1
    return idx + 1 < len(b) and b[idx] == "0f" and b[idx + 1] == op


def audit_baseline(records) -> tuple[list[str], dict]:
    """cpu_features == [] audit: only baseline x86_64 (SSE2 and earlier,
    plus the documented rep-bsf/rep-bsr-compatible tzcnt/lzcnt encodings)."""
    violations: list[str] = []
    metrics = {
        "instructions": 0,
        "vex_evex": 0,
        "ymm": 0,
        "zmm": 0,
        "kregs": 0,
        "evex": 0,
        "fma": 0,
        "f16c": 0,
        "sse3_plus": 0,
        "tzcnt_compatible": 0,
        "lzcnt_compatible": 0,
        "tzcnt_lzcnt_violations": 0,
    }
    for rec in records:
        metrics["instructions"] += 1
        mn, ops, b = rec["mnemonic"], rec["operands"], rec["bytes"]
        is_vex = bool(_VEX_MNEMONIC.match(mn))
        is_evex = bool(b) and b[0] == "62"
        if is_vex:
            metrics["vex_evex"] += 1
            if _FMA_MNEMONIC.match(mn):
                metrics["fma"] += 1
            if mn in _F16C_MNEMONICS:
                metrics["f16c"] += 1
            violations.append(f"{rec['addr']}: VEX/EVEX instruction '{mn}' (non-baseline ISA)")
        elif mn in ("tzcnt", "lzcnt"):
            if _is_tzcnt_lzcnt_compatible(rec):
                metrics["tzcnt_compatible" if mn == "tzcnt" else "lzcnt_compatible"] += 1
            else:
                metrics["tzcnt_lzcnt_violations"] += 1
                violations.append(
                    f"{rec['addr']}: '{mn}' without backward-compatible F3 0F BC/BD encoding "
                    f"(bytes: {' '.join(b[:6])}) — requires BMI1/LZCNT"
                )
        elif mn in ("bsf", "bsr"):
            pass  # baseline
        elif mn == "rep":
            # objdump may render F3 0F BC/BD as "rep bsf"/"rep bsr" — baseline-safe.
            pass
        elif mn in _BASELINE_FORBIDDEN_MNEMONICS or mn.startswith(_FORBIDDEN_PREFIXES):
            metrics["sse3_plus"] += 1
            violations.append(f"{rec['addr']}: '{mn}' requires a non-baseline ISA extension")
        if is_evex:
            metrics["evex"] += 1
            violations.append(f"{rec['addr']}: EVEX-encoded instruction (AVX-512 encoding)")
        if _YMM_REG.search(ops):
            metrics["ymm"] += 1
            violations.append(f"{rec['addr']}: ymm register reference (AVX)")
        if _ZMM_REG.search(ops):
            metrics["zmm"] += 1
            violations.append(f"{rec['addr']}: zmm register reference (AVX-512)")
        if _KREG.search(ops):
            metrics["kregs"] += 1
            violations.append(f"{rec['addr']}: k mask register reference (AVX-512)")
    return violations, metrics


def audit_avx2(records) -> tuple[list[str], dict]:
    """cpu_features contains avx2 (no avx512*): AVX2/VEX instructions MUST be
    present; ZERO AVX-512 (zmm / k-regs / EVEX) instructions."""
    violations: list[str] = []
    metrics = {
        "instructions": 0,
        "vex_evex": 0,
        "ymm": 0,
        "zmm": 0,
        "kregs": 0,
        "evex": 0,
        "fma": 0,
        "f16c": 0,
        "avx512": 0,
    }
    for rec in records:
        metrics["instructions"] += 1
        mn, ops, b = rec["mnemonic"], rec["operands"], rec["bytes"]
        is_vex = bool(_VEX_MNEMONIC.match(mn))
        is_evex = bool(b) and b[0] == "62"
        if is_vex:
            metrics["vex_evex"] += 1
            if _FMA_MNEMONIC.match(mn):
                metrics["fma"] += 1
            if mn in _F16C_MNEMONICS:
                metrics["f16c"] += 1
        if is_evex:
            metrics["evex"] += 1
            metrics["avx512"] += 1
            violations.append(f"{rec['addr']}: EVEX-encoded instruction (AVX-512)")
        if mn.startswith(_AVX512_MNEMONIC_PREFIXES):
            metrics["avx512"] += 1
            violations.append(f"{rec['addr']}: AVX-512 mnemonic '{mn}'")
        if _YMM_REG.search(ops):
            metrics["ymm"] += 1
        if _ZMM_REG.search(ops):
            metrics["zmm"] += 1
            metrics["avx512"] += 1
            violations.append(f"{rec['addr']}: zmm register reference (AVX-512)")
        if _KREG.search(ops):
            metrics["kregs"] += 1
            metrics["avx512"] += 1
            violations.append(f"{rec['addr']}: k mask register reference (AVX-512)")
    if metrics["vex_evex"] == 0:
        violations.append("no AVX2/VEX instructions found — variant declares avx2 but has none")
    return violations, metrics


def gate3_isa_audit(staged: Path, manifest: dict) -> dict:
    backend = manifest.get("backend")
    features = manifest.get("cpu_features") or []
    exe = staged / str(manifest.get("executable"))

    if backend != "cpu":
        return gate_result(
            3, "skip", f"ISA audit not defined for backend '{backend}' in 0G v1 scope",
            {"backend": backend},
        )
    arch = manifest.get("arch")
    if arch != "x86_64":
        return gate_result(
            3, "skip", f"x86_64 ISA audit not defined for arch '{arch}'",
            {"arch": arch},
        )
    if features == []:
        mode, auditor = "baseline", audit_baseline
    elif "avx2" in features and not any(str(f).startswith("avx512") for f in features):
        mode, auditor = "avx2", audit_avx2
    else:
        return gate_result(
            3, "skip",
            f"ISA audit mode undefined for cpu_features={features!r} in 0G v1 scope",
            {"cpu_features": features},
        )

    try:
        violations, metrics = auditor(iter_disassembly(exe))
    except (OSError, RuntimeError) as exc:
        return gate_result(3, "fail", [str(exc)], {"mode": mode})
    metrics["mode"] = mode
    detail: list[str] = []
    if violations:
        detail.append(f"{len(violations)} ISA violation(s) in mode '{mode}':")
        detail.extend(f"  {v}" for v in violations[:20])
        if len(violations) > 20:
            detail.append(f"  ... and {len(violations) - 20} more")
        return gate_result(3, "fail", detail, metrics)
    detail.append(f"ISA audit mode '{mode}': clean ({metrics['instructions']} instructions)")
    return gate_result(3, "pass", detail, metrics)


# --------------------------------------------------------------------------
# Gate 4 — clean-environment strace .so load trace parsing
# --------------------------------------------------------------------------

# strace line formats: "<pid> <syscall>(...)" (strace >= 7.x) and
# "[pid <n>] <syscall>(...)" (older). Capture the pid and the first quoted
# string (the path argument of openat/openat2).
_TRACE_OPEN = re.compile(
    r"^(?:\[\s*pid\s*(?P<pid>\d+)\]|(?P<pid2>\d+))\s+(?P<call>openat2?)\(.*?\"(?P<path>(?:[^\"\\]|\\.)*)\".*?\)\s*=\s*(?P<res>-?\d+|\?)"
)
_TRACE_EXECVE = re.compile(
    r"^(?:\[\s*pid\s*(?P<pid>\d+)\]|(?P<pid2>\d+))\s+execve\(\"(?P<path>[^\"]*)\""
)
_SO_BASENAME = re.compile(r"\.so(\.[0-9]+)*$")


def is_so_path(path: str) -> bool:
    base = os.path.basename(path)
    return bool(_SO_BASENAME.search(base))


def parse_trace(trace_path: Path, exe_abs: str) -> dict:
    """Parse a strace -f trace file. Returns:
      execve_line: 0-based index of the engine's execve line (or None)
      pre_so_opens / post_so_opens: successful .so opens before/after it
      all_so_opens: successful .so opens anywhere (diagnostic)
    """
    execve_line: int | None = None
    pre: list[dict] = []
    post: list[dict] = []
    all_opens: list[dict] = []
    with trace_path.open("r", encoding="utf-8", errors="replace") as fh:
        for idx, line in enumerate(fh):
            m = _TRACE_EXECVE.match(line)
            if m and execve_line is None and m.group("path").startswith(exe_abs):
                execve_line = idx
                continue
            m = _TRACE_OPEN.match(line)
            if not m:
                continue
            res = m.group("res")
            if res.startswith("-") or res == "?":
                continue  # failed or unfinished open — not a load
            path = m.group("path")
            if not is_so_path(path):
                continue
            entry = {
                "pid": int(m.group("pid") or m.group("pid2")),
                "call": m.group("call"),
                "path": path,
                "fd": int(res),
            }
            all_opens.append(entry)
            if execve_line is None:
                pre.append(entry)
            else:
                post.append(entry)
    return {
        "execve_line": execve_line,
        "pre_so_opens": pre,
        "post_so_opens": post,
        "all_so_opens": all_opens,
    }


def find_tracee_pid(trace_path: Path, exe_abs: str) -> int | None:
    """The pid of the process that execve'd the staged executable (the
    server itself; SIGTERM goes here, never to the strace wrapper)."""
    with trace_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _TRACE_EXECVE.match(line)
            if m and m.group("path").startswith(exe_abs):
                return int(m.group("pid") or m.group("pid2"))
    return None


def so_policy(
    violation_opens: list[dict], linkage: str, staged_root: str | None = None
) -> list[str]:
    if linkage == "fully-static":
        return [
            f"pid {o['pid']} {o['call']} {o['path']} = {o['fd']}"
            for o in violation_opens
        ]
    # driver-dependent: only OS/driver system library directories allowed.
    # prebuilt-upstream: OS/driver system libraries plus bundled .so files
    # strictly inside the immutable staged directory.
    staged_prefix = (staged_root.rstrip("/") + "/") if staged_root else None
    out = []
    for o in violation_opens:
        path = o["path"]
        if path.startswith(SYSTEM_SO_PREFIXES):
            continue
        if linkage == "prebuilt-upstream" and staged_prefix and path.startswith(staged_prefix):
            continue
        out.append(
            f"pid {o['pid']} {o['call']} {path} = {o['fd']} "
            "(outside OS/driver system-library allowlist)"
        )
    return out


# --------------------------------------------------------------------------
# Gate 5 (+ Gate 4 execution) — real traced inference run
# --------------------------------------------------------------------------

INFERENCE_PROMPT = "The capital of France is"
MAX_TOKENS = 16


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_request(url: str, data: bytes | None = None, timeout: float = 30.0):
    req = urllib.request.Request(url, data=data)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:  # non-2xx/3xx with a body
        return exc.code, dict(exc.headers), exc.read()
    with resp:
        return resp.status, dict(resp.headers), resp.read()


def tail_text(path: Path, max_lines: int = 40) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "<stderr log unavailable>"
    return "\n".join(lines[-max_lines:])


def run_inference_gates(
    staged: Path,
    manifest: dict,
    model: Path,
    startup_timeout: float = 90.0,
    grace: float = 20.0,
) -> tuple[dict, dict]:
    """One traced server run feeding Gate 4 (strace .so audit) and Gate 5
    (HTTP smoke test). Returns (gate4_result, gate5_result); expected run
    failures (crash, timeout, HTTP error, hang) become gate results instead
    of exceptions, so a fast crash fails immediately with its stderr tail."""
    exe_abs = str((staged / str(manifest.get("executable"))).resolve())
    model_abs = str(model.resolve())
    linkage = str(manifest.get("linkage"))
    port = pick_free_port()

    tmpdir = Path(tempfile.mkdtemp(prefix="0g-gates-"))
    trace_file = tmpdir / "strace.txt"
    stderr_file = tmpdir / "server.stderr.log"

    # Headless server: disable the built-in web UI. The flag spelling is
    # adapter-specific and must match the staged artifact's adapter:
    #   - "llama-server" (upstream llama.cpp): --no-webui
    #   - "ik-llama-server" (ik_llama.cpp fork, workstream 2E): --webui
    #     none — the fork has no --no-webui flag at all and rejects it as
    #     "unknown argument" (verified against the pinned fork build).
    adapter = str(manifest.get("adapter", "llama-server"))
    if adapter == "ik-llama-server":
        webui_args = ["--webui", "none"]
    else:
        webui_args = ["--no-webui"]

    argv = [
        "strace", "-f", "-e", "trace=openat,openat2,execve", "-o", str(trace_file),
        "env", "-i",
        f"HOME={tmpdir}",
        f"TMPDIR={tmpdir}",
        "PATH=/nonexistent",
        exe_abs,
        "--model", model_abs,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", "256",
        "--threads", "2",
        *webui_args,
    ]

    base = f"http://127.0.0.1:{port}"
    metrics: dict = {"port": port, "workdir": str(tmpdir)}
    tracee: int | None = None
    failure: str | None = None
    clean_shutdown = False
    shutdown_detail = "server run never reached shutdown"

    def kill_all() -> None:
        """Best-effort: make sure nothing of this run survives."""
        if tracee is not None:
            try:
                os.kill(tracee, signal.SIGKILL)
            except OSError:
                pass
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            pass

    with stderr_file.open("wb") as errfh:
        # cwd pins the engine's working directory to the gate's temp dir:
        # engines may write runtime side-files into their CWD (the
        # ik_llama.cpp fork's default LOG_TARGET lazily opens ./llama.log),
        # and the caller's directory must never be polluted by a gate run.
        proc = subprocess.Popen(
            argv, stdout=subprocess.DEVNULL, stderr=errfh,
            cwd=str(tmpdir), start_new_session=True
        )
        try:
            # --- readiness: race /health polling against child exit ----------
            t0 = time.monotonic()
            deadline = t0 + startup_timeout
            ready = False
            while time.monotonic() < deadline:
                rc = proc.poll()
                if rc is not None:
                    # Fast crash: fail immediately with the stderr tail instead
                    # of waiting out the startup timeout.
                    failure = (
                        f"server exited before becoming ready (exit {rc}); "
                        f"stderr tail:\n{tail_text(stderr_file)}"
                    )
                    break
                if tracee is None and trace_file.is_file():
                    tracee = find_tracee_pid(trace_file, exe_abs)
                try:
                    status, _, _ = http_request(f"{base}/health", timeout=2.0)
                    if status == 200:
                        ready = True
                        break
                except OSError:
                    pass
                time.sleep(0.2)
            metrics["startup_ms"] = int((time.monotonic() - t0) * 1000)
            metrics["tracee_pid"] = tracee
            if failure is None and not ready:
                failure = (
                    f"server not ready within {startup_timeout}s; "
                    f"stderr tail:\n{tail_text(stderr_file)}"
                )

            if failure is None:
                try:
                    # --- GET /v1/models --------------------------------------
                    status, _, body = http_request(f"{base}/v1/models", timeout=10.0)
                    if status != 200:
                        raise RuntimeError(f"GET /v1/models returned HTTP {status}")
                    models_doc = json.loads(body)
                    model_list = models_doc.get("data")
                    if not isinstance(model_list, list) or not model_list:
                        raise RuntimeError("GET /v1/models: 'data' is not a non-empty JSON list")
                    metrics["models_listed"] = len(model_list)

                    # --- POST /v1/chat/completions (non-streaming) ------------
                    chat_body = json.dumps(
                        {
                            "messages": [{"role": "user", "content": INFERENCE_PROMPT}],
                            "max_tokens": MAX_TOKENS,
                            "stream": False,
                        }
                    ).encode()
                    status, _, body = http_request(
                        f"{base}/v1/chat/completions", data=chat_body, timeout=60.0
                    )
                    if status != 200:
                        raise RuntimeError(
                            f"non-streaming /v1/chat/completions returned HTTP {status}"
                        )
                    doc = json.loads(body)
                    content = doc["choices"][0]["message"]["content"]
                    if not isinstance(content, str) or not content.strip():
                        raise RuntimeError("non-streaming completion content is empty")
                    metrics["completion_tokens"] = doc.get("usage", {}).get("completion_tokens")
                    metrics["completion_excerpt"] = content[:80]

                    # --- POST /v1/chat/completions (streaming SSE) ------------
                    chat_body = json.dumps(
                        {
                            "messages": [{"role": "user", "content": INFERENCE_PROMPT}],
                            "max_tokens": MAX_TOKENS,
                            "stream": True,
                        }
                    ).encode()
                    status, headers, body = http_request(
                        f"{base}/v1/chat/completions", data=chat_body, timeout=60.0
                    )
                    if status != 200:
                        raise RuntimeError(
                            f"streaming /v1/chat/completions returned HTTP {status}"
                        )
                    ctype = next(
                        (v for k, v in headers.items() if k.lower() == "content-type"),
                        "",
                    )
                    if not ctype.startswith("text/event-stream"):
                        raise RuntimeError(
                            f"streaming response Content-Type is {ctype!r}, not text/event-stream"
                        )
                    data_lines = [
                        ln[len("data:"):].strip()
                        for ln in body.decode("utf-8", "replace").splitlines()
                        if ln.startswith("data:")
                    ]
                    if not data_lines or data_lines[-1] != "[DONE]":
                        raise RuntimeError(
                            f"SSE stream did not end with 'data: [DONE]' "
                            f"(last: {data_lines[-1:]})"
                        )
                    chunks = [json.loads(p) for p in data_lines[:-1]]
                    streamed = "".join(
                        (chunk["choices"][0].get("delta") or {}).get("content") or ""
                        for chunk in chunks
                        if chunk.get("choices")
                    )
                    if not streamed.strip():
                        raise RuntimeError("streaming completion produced no content")
                    metrics["sse_chunks"] = len(chunks)
                    metrics["stream_excerpt"] = streamed[:80]

                    # --- SIGTERM the tracee (never the strace wrapper) --------
                    clean_shutdown = True
                    shutdown_detail = "clean SIGTERM shutdown"
                    if tracee is not None:
                        os.kill(tracee, signal.SIGTERM)
                    else:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                        shutdown_detail = (
                            "SIGTERM to process group (tracee pid not found in trace)"
                        )
                    t1 = time.monotonic()
                    try:
                        rc = proc.wait(timeout=grace)
                    except subprocess.TimeoutExpired:
                        kill_all()
                        proc.wait()
                        clean_shutdown = False
                        shutdown_detail = (
                            f"UNCLEAN: server hung on SIGTERM, SIGKILL required "
                            f"(grace {grace}s)"
                        )
                    metrics["shutdown_ms"] = int((time.monotonic() - t1) * 1000)
                    metrics["strace_exit"] = rc
                    if clean_shutdown and rc != 0:
                        clean_shutdown = False
                        shutdown_detail = f"UNCLEAN: strace wrapper exited with {rc}"
                    # The trace records the server's own exit status.
                    if clean_shutdown and tracee is not None and trace_file.is_file():
                        exited = re.search(
                            rf"^(?:\[\s*pid\s*{tracee}\]|{tracee})\s+\+\+\+ exited with (\d+)",
                            trace_file.read_text(encoding="utf-8", errors="replace"),
                            re.M,
                        )
                        if exited and exited.group(1) != "0":
                            clean_shutdown = False
                            shutdown_detail = (
                                f"UNCLEAN: server exited with status {exited.group(1)} "
                                "after SIGTERM"
                            )
                except (RuntimeError, OSError, ValueError, KeyError) as exc:
                    failure = f"{type(exc).__name__}: {exc}"
                    kill_all()
                    try:
                        proc.wait(timeout=grace)
                    except subprocess.TimeoutExpired:
                        pass
            metrics["clean_shutdown"] = clean_shutdown
        finally:
            if proc.poll() is None:
                kill_all()
                proc.wait()

    # --- Gate 4: analyze the trace (complete, or partial on a crashed run) ---
    g4_metrics = dict(metrics)
    g5_metrics = dict(metrics)
    g5_metrics.pop("so_open_paths", None)
    if failure is not None:
        g5 = gate_result(5, "fail", failure.splitlines(), g5_metrics)
    elif clean_shutdown:
        g5 = gate_result(
            5, "pass",
            "GET /health + GET /v1/models + non-streaming & streaming "
            f"/v1/chat/completions OK; {shutdown_detail}",
            g5_metrics,
        )
    else:
        g5 = gate_result(5, "fail", shutdown_detail, g5_metrics)

    try:
        if not trace_file.is_file():
            return gate_result(4, "fail", "strace trace file missing", g4_metrics), g5
        parsed = parse_trace(trace_file, exe_abs)
        if parsed["execve_line"] is None:
            return (
                gate_result(
                    4, "fail", "no execve of the staged executable found in trace", g4_metrics
                ),
                g5,
            )
        post = parsed["post_so_opens"]
        g4_metrics["so_open_count"] = len(post)
        g4_metrics["so_open_paths"] = sorted({o["path"] for o in post})[:20]
        g4_metrics["pre_execve_so_opens"] = len(parsed["pre_so_opens"])
        g4_metrics["pre_execve_note"] = (
            "successful .so opens before the engine execve belong to the `env` "
            "wrapper itself, not the engine, and are excluded"
        )
        violations = so_policy(post, linkage, staged_root=str(staged.resolve()))
        if violations:
            detail = [f"{len(violations)} disallowed .so open(s) after engine execve:"]
            detail.extend(f"  {v}" for v in violations[:20])
            g4 = gate_result(4, "fail", detail, g4_metrics)
        else:
            g4 = gate_result(
                4,
                "pass",
                f"zero disallowed .so opens after engine execve "
                f"({len(post)} total, class {linkage})",
                g4_metrics,
            )
        return g4, g5
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# --------------------------------------------------------------------------
# report & CLI
# --------------------------------------------------------------------------


def build_report(
    staged: Path,
    manifest: dict,
    model: Path,
    gate_results: list[dict],
) -> dict:
    passed = all(g["passed"] for g in gate_results) and len(gate_results) == 5
    return {
        "schema": 1,
        "name": manifest.get("name"),
        "variant": manifest.get("variant"),
        "upstream_version": manifest.get("upstream_version"),
        "commit": manifest.get("commit"),
        "recipe_revision": manifest.get("recipe_revision"),
        "linkage": manifest.get("linkage"),
        "backend": manifest.get("backend"),
        "arch": manifest.get("arch"),
        "cpu_features": manifest.get("cpu_features"),
        "executable": manifest.get("executable"),
        "executable_sha256": manifest.get("executable_sha256"),
        "executable_size": manifest.get("executable_size"),
        "staged_dir": str(staged),
        "model": {
            "path": str(model),
            "sha256": sha256_file(model) if model.is_file() else None,
            "size": model.stat().st_size if model.is_file() else None,
        },
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "passed": passed,
        "gates": gate_results,
    }


def canonical_json(doc: dict) -> str:
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def run_gates(staged: Path, model: Path, startup_timeout: float = 90.0) -> dict:
    manifest_path = staged / "manifest.unsigned.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"staged manifest missing: {manifest_path}")
    manifest = load_json(manifest_path)

    results: list[dict] = []
    g1 = gate1_staged_contract(staged, manifest)
    results.append(g1)
    if not g1["passed"]:
        # Never execute an artifact whose staged contract/digests do not hold.
        for gid in (2, 3, 4, 5):
            results.append(gate_result(gid, "skip", "skipped: gate 1 failed", {}))
        return build_report(staged, manifest, model, results)

    results.append(gate2_elf_linkage(staged, manifest))
    results.append(gate3_isa_audit(staged, manifest))
    if results[-2]["status"] == "fail":
        # Linkage policy violated: the binary is not an official runnable
        # artifact, so do not execute it for the runtime/inference gates.
        results.append(gate_result(4, "skip", "skipped: gate 2 failed (binary not runnable per linkage policy)", {}))
        results.append(gate_result(5, "skip", "skipped: gate 2 failed", {}))
        return build_report(staged, manifest, model, results)
    g4, g5 = run_inference_gates(staged, manifest, model, startup_timeout=startup_timeout)
    results.append(g4)
    results.append(g5)
    return build_report(staged, manifest, model, results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the five 0G package verification gates against a staged engine artifact."
    )
    parser.add_argument("staged_dir", help="0C staged artifact directory (recipe-schema.md §10)")
    parser.add_argument("--model", required=True, help="tiny GGUF model file for the inference gate")
    parser.add_argument("--report", help="write the canonical JSON gate report here (default: stdout)")
    parser.add_argument(
        "--startup-timeout", type=float, default=90.0,
        help="seconds to wait for server readiness before failing gate 5 (default: 90)",
    )
    args = parser.parse_args(argv)

    staged = Path(args.staged_dir).resolve()
    model = Path(args.model).resolve()
    if not staged.is_dir():
        print(f"error: staged directory not found: {staged}", file=sys.stderr)
        return 1
    if not model.is_file():
        print(f"error: model file not found: {model}", file=sys.stderr)
        return 1

    try:
        report = run_gates(staged, model, startup_timeout=args.startup_timeout)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    text = canonical_json(report)
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(text, encoding="utf-8")
        print(f"run-gates: report written to {report_path}", file=sys.stderr)
    else:
        sys.stdout.write(text)

    for g in report["gates"]:
        print(f"  gate {g['gate']} {g['name']}: {g['status']}", file=sys.stderr)
    print(f"run-gates: {'PASS' if report['passed'] else 'FAIL'}", file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
