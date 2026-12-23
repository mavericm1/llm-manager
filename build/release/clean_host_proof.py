#!/usr/bin/env python3
"""0I + 0J Phase 0 exit proof: signed publish spike + clean-host proof.

Workstreams 0I (publish spike) and 0J (clean-host proof), Phase 0. Invoked
by scripts/clean-host-proof.sh (the thin wrapper); implements every phase of
the repeatable Phase 0 exit proof (ARCHITECTURE.md §11: "a clean Linux host
downloads a verified engine and runs actual inference without build tools or
engine libraries") against BOTH real 0D staged llama.cpp CPU builds.

Phases:

  0I — local signed publish spike (all under the temp work dir):
    1. build/verification/run-gates.sh on both staged builds; assert the
       full 5/5 gate report passes for each.
    2. scripts/package-engine.sh on both; verify deterministic .tar.zst
       outputs (exact size + sha256 vs .artifact.json), SPDX 2.3 JSON
       validity, and licenses/GPL-3.0.txt + the other five 0F §8.1
       toolchain notices inside both archives.
    3. Ephemeral test Minisign Ed25519 keypair (minisign -GEW) — test-only,
       inside the work dir, deleted by the wrapper's EXIT trap; never
       committed, never logged.
    4. scripts/sign-snapshot.sh assembles stable-snapshot-1.json carrying
       BOTH artifacts and signs it; the frozen 0B validator must accept it
       (sign-snapshot.sh enforces this via --pubkey).
    5. Local loopback publish transport: openssl IS present in the Nix
       devShell, so the spike serves the publish directory over HTTPS on
       127.0.0.1 with an ephemeral self-signed TEST certificate. The signed
       snapshot URLs are the exact URLs the clean host downloads (no URL
       rewriting); the certificate is a test-only transport trust anchor —
       artifact trust comes from the Minisign signature + SHA-256 digests.

  0J — independent clean-host verification & inference proof:
    Starting from an EMPTY clean directory and ONLY the public key + the
    publish server (the client code paths below never read the secret key,
    the work-dir publish tree or any build output):
    1. Download the snapshot + signature over the transport; verify with
       registry/schema/v1/validate-registry.py (MUST exit 0; 2 active
       artifacts, 0 revoked; summary digest == downloaded bytes).
    2. Tamper rejection: flip exactly 1 byte of a COPY of the snapshot
       (still valid JSON); the validator MUST reject with [SIG_INVALID].
    3. Per artifact (cpu-generic, cpu-avx2):
       a. download the .tar.zst over the EXACT signed URL;
       b. verify the archive's size + sha256 against the SIGNED snapshot
          BEFORE any extraction;
       c. safely extract (rejecting '..', absolute paths, symlinks/hardlinks
          and device entries), assert meta.json, sbom.spdx.json and
          licenses/ (incl. GPL-3.0.txt + musl-COPYRIGHT-1.2.6.txt);
       d. verify the extracted llama-server executable_sha256 and the
          internal SBOM sha256 against the signed snapshot;
       e. run the extracted llama-server under
          `env -i HOME=<tmp> TMPDIR=<tmp> PATH=/nonexistent` (zero Nix PATH,
          zero build tools, zero LD_LIBRARY_PATH, zero engine .so
          libraries) on an ephemeral 127.0.0.1 port with the tiny GGUF;
       f. GET /health -> 200, GET /v1/models -> 200, non-streaming
          POST /v1/chat/completions -> 200 + non-empty text, streaming
          (stream: true) -> 200 + SSE chunks + data: [DONE], clean SIGTERM
          shutdown (exit 0).
    4. Write the machine-readable results JSON and the generated evidence
       record (docs/evidence/0J-clean-host-proof.md).

Python 3 stdlib only. Shells out to run-gates.sh, package-engine.sh,
sign-snapshot.sh, minisign, openssl, zstd, env and the extracted executable
only — always with explicit argv lists (never through a shell).
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import http.server
import io
import json
import os
import platform
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import NoReturn

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[2]

VARIANTS = ("cpu-generic", "cpu-avx2")
UPSTREAM_VERSION = "b13449"
RECIPE_REVISION = 1
SNAPSHOT_NAME = "stable-snapshot-1.json"
CHANNEL = "stable"
SNAPSHOT_NUMBER = 1

# 0F §8.1 toolchain notices that MUST be bundled inside every artifact
# archive (GPL-3.0.txt + the five 0F extracts; see
# docs/licensing/notices/README.md).
REQUIRED_NOTICES = (
    "GPL-3.0.txt",
    "musl-COPYRIGHT-1.2.6.txt",
    "gcc-runtime-library-exception-3.1.txt",
    "NOTICE-gcc-runtime-libraries.md",
    "miniaudio-dual-license-notice.txt",
    "sheredom-subprocess-unlicense.txt",
)

# Files that must be present in every extracted artifact (0J step c).
REQUIRED_EXTRACTED = (
    "meta.json",
    "sbom.spdx.json",
    "licenses",
    "licenses/GPL-3.0.txt",
    "licenses/musl-COPYRIGHT-1.2.6.txt",
)

INFERENCE_PROMPT = "The capital of France is"
MAX_TOKENS = 16
STARTUP_TIMEOUT = 90.0
SHUTDOWN_GRACE = 20.0

# Safe-extraction bounds (the archive is digest-verified before extraction;
# the bounds are defence in depth).
MAX_MEMBERS = 4096
MAX_TOTAL_UNCOMPRESSED = 512 * 1024 * 1024


class ProofError(Exception):
    """Fatal proof error; message goes to stderr, exit 1."""


def fail(message: str) -> NoReturn:
    raise ProofError(message)


def log(message: str) -> None:
    print(f"clean-host-proof: {message}", file=sys.stderr)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_json(doc: dict) -> str:
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def load_json(path: Path, what: str) -> dict:
    if not path.is_file():
        fail(f"{what} not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as exc:
        fail(f"{what} '{path}' is not readable JSON: {exc}")
    if not isinstance(doc, dict):
        fail(f"{what} '{path}': expected a JSON object")
    return doc


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def utc_now_rfc3339() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------
# 0I phase 1 — verification gates (run-gates.sh, 5/5 per build)
# --------------------------------------------------------------------------


def run_gate_phase(repo_root: Path, work: Path, model: Path) -> dict[str, dict]:
    reports: dict[str, dict] = {}
    gate_dir = work / "gate-reports"
    gate_dir.mkdir(parents=True)
    for variant in VARIANTS:
        staged = repo_root / "build" / "out" / "llama.cpp" / variant / f"{UPSTREAM_VERSION}-r{RECIPE_REVISION}"
        if not staged.is_dir():
            fail(
                f"staged build missing: {staged} — run scripts/build-engine.sh "
                f"for recipes/llama.cpp/{variant}.toml first"
            )
        report_path = gate_dir / f"{variant}.json"
        log(f"0I: running the five 0G verification gates for {variant} …")
        proc = subprocess.run(
            [
                str(repo_root / "build" / "verification" / "run-gates.sh"),
                str(staged),
                "--model", str(model),
                "--report", str(report_path),
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            fail(f"0G gates FAILED for {variant}:\n{proc.stderr.strip()}")
        report = load_json(report_path, "gate report")
        gates = report.get("gates")
        if not isinstance(gates, list) or len(gates) != 5:
            fail(f"gate report for {variant} does not carry exactly 5 gates")
        if report.get("passed") is not True or not all(g.get("passed") is True for g in gates):
            fail(f"gate report for {variant} did not pass 5/5 gates")
        log(f"0I: {variant}: 5/5 gates PASS")
        reports[variant] = report
    return reports


# --------------------------------------------------------------------------
# 0I phase 2 — deterministic packaging + output verification
# --------------------------------------------------------------------------


def run_package_phase(repo_root: Path, work: Path,
                      gate_reports: dict[str, dict]) -> list[dict]:
    publish_dl = work / "publish" / "dl"
    publish_dl.mkdir(parents=True)
    for variant, report in gate_reports.items():
        staged = (
            repo_root / "build" / "out" / "llama.cpp" / variant
            / f"{UPSTREAM_VERSION}-r{RECIPE_REVISION}"
        )
        log(f"0I: packaging {variant} (deterministic .tar.zst + SBOM + artifact) …")
        proc = subprocess.run(
            [
                str(repo_root / "scripts" / "package-engine.sh"),
                str(staged),
                "--gate-report", str(work / "gate-reports" / f"{variant}.json"),
                "--out-dir", str(publish_dl),
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            fail(f"packaging FAILED for {variant}:\n{proc.stderr.strip()}")
        if "WARNING" in proc.stderr:
            fail(f"packaging emitted a WARNING for {variant}:\n{proc.stderr.strip()}")

    artifacts: list[dict] = []
    for variant in VARIANTS:
        matches = sorted(publish_dl.glob(f"llama.cpp-{variant}-*.artifact.json"))
        if len(matches) != 1:
            fail(f"expected exactly one .artifact.json for {variant}, got {len(matches)}")
        artifact_path = matches[0]
        artifact = load_json(artifact_path, "artifact entry")
        archive = publish_dl / str(artifact["archive_filename"])
        if not archive.is_file():
            fail(f"archive missing: {archive}")
        data = archive.read_bytes()
        if len(data) != artifact["size"]:
            fail(
                f"archive size mismatch for {variant}: on-disk {len(data)} != "
                f"artifact size {artifact['size']}"
            )
        archive_sha = hashlib.sha256(data).hexdigest()
        if archive_sha != artifact["sha256"]:
            fail(f"archive sha256 mismatch for {variant}")

        sbom_path = artifact_path.with_name(
            artifact_path.name.replace(".artifact.json", ".spdx.json")
        )
        sbom = load_json(sbom_path, "SPDX SBOM")
        if sbom.get("spdxVersion") != "SPDX-2.3":
            fail(f"SBOM for {variant} is not SPDX-2.3")
        root_pkg = next(
            (p for p in sbom.get("packages", [])
             if p.get("SPDXID") == "SPDXRef-Package-llama-server"),
            None,
        )
        if root_pkg is None:
            fail(f"SBOM for {variant} has no root llama-server package")
        checksums = root_pkg.get("checksum", [])
        if not checksums or checksums[0].get("checksumValue") != artifact["executable_sha256"]:
            fail(f"SBOM for {variant}: root checksum does not match the executable digest")

        # Notices bundled inside the archive (0F §8.1, incl. GPL-3.0.txt).
        proc = subprocess.run(
            ["zstd", "-d", "-q", "-c", str(archive)],
            capture_output=True, timeout=600,
        )
        if proc.returncode != 0:
            fail(f"zstd decompression failed for {variant} archive")
        with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tf:
            names = {m.name for m in tf.getmembers()}
        missing = [n for n in REQUIRED_NOTICES if f"licenses/{n}" not in names]
        if missing:
            fail(f"archive for {variant} is missing notices: {missing}")

        log(
            f"0I: {variant}: archive {archive.name} "
            f"({artifact['size']} bytes, sha256 {archive_sha[:16]}…), "
            f"SBOM + all {len(REQUIRED_NOTICES)} notices verified"
        )
        artifacts.append(
            {
                "variant": variant,
                "archive_filename": str(artifact["archive_filename"]),
                "archive_size": int(artifact["size"]),
                "archive_sha256": archive_sha,
                "spdx_sha256": sha256_file(sbom_path),
                "artifact_sha256": sha256_file(artifact_path),
                "executable_sha256": str(artifact["executable_sha256"]),
                "notices_in_archive": list(REQUIRED_NOTICES),
            }
        )
    return artifacts


# --------------------------------------------------------------------------
# 0I phase 3 — ephemeral Minisign test keypair
# --------------------------------------------------------------------------


def run_keygen_phase(work: Path) -> tuple[Path, Path]:
    keys = work / "keys"
    keys.mkdir(parents=True)
    sec = keys / "proof-0j.sec"
    pub = keys / "proof-0j.pub"
    log("0I: generating the ephemeral test Minisign Ed25519 keypair …")
    proc = subprocess.run(
        ["minisign", "-GEW", "-f", "-p", str(pub), "-s", str(sec)],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60,
    )
    if proc.returncode != 0:
        fail(f"minisign keygen failed: {proc.stderr.strip()}")
    return sec, pub


# --------------------------------------------------------------------------
# 0I phase 4 — snapshot assembly + signing (frozen 0B validation inside)
# --------------------------------------------------------------------------


def run_sign_phase(repo_root: Path, work: Path, publish_dl: Path,
                   sec: Path, pub: Path, port: int) -> Path:
    out = work / "publish" / SNAPSHOT_NAME
    url_base = f"https://127.0.0.1:{port}/dl"
    artifact_paths = sorted(publish_dl.glob("*.artifact.json"))
    if len(artifact_paths) != len(VARIANTS):
        fail(f"expected {len(VARIANTS)} .artifact.json files, got {len(artifact_paths)}")
    log(f"0I: signing the {CHANNEL} snapshot (snapshot {SNAPSHOT_NUMBER}) with the ephemeral key …")
    argv = [
        str(repo_root / "scripts" / "sign-snapshot.sh"),
        "--channel", CHANNEL,
        "--snapshot", str(SNAPSHOT_NUMBER),
        "--out", str(out),
        "--url-base", url_base,
        "--ttl-days", "30",
        "--secret-key", str(sec),
        "--pubkey", str(pub),
    ] + [str(p) for p in artifact_paths]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        fail(f"snapshot signing/validation FAILED:\n{proc.stderr.strip()}")
    if not out.is_file() or not out.with_name(out.name + ".minisig").is_file():
        fail("snapshot or signature file missing after signing")
    log(f"0I: {out.name} signed + validated with the frozen 0B validator (exit 0)")
    return out


# --------------------------------------------------------------------------
# 0I phase 5 — ephemeral loopback TLS certificate (openssl, test-only)
# --------------------------------------------------------------------------


def run_tls_phase(work: Path) -> tuple[Path, Path]:
    tls = work / "tls"
    tls.mkdir(parents=True)
    cert = tls / "cert.pem"
    key = tls / "key.pem"
    log("0I: generating the ephemeral self-signed loopback test certificate …")
    proc = subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
            "-keyout", str(key), "-out", str(cert), "-days", "1",
            "-subj", "/CN=llm-manager-clean-host-spike",
            "-addext", "subjectAltName=IP:127.0.0.1",
            "-addext", "basicConstraints=critical,CA:TRUE",
            "-addext", "keyUsage=critical,digitalSignature,keyEncipherment",
            "-addext", "extendedKeyUsage=serverAuth",
        ],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        fail(f"openssl certificate generation failed: {proc.stderr.strip()}")
    return cert, key


# --------------------------------------------------------------------------
# Local publish server (loopback HTTPS stand-in for the production origin)
# --------------------------------------------------------------------------


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler with logging silenced (the proof prints its
    own progress)."""

    def log_message(self, fmt, *args) -> None:  # noqa: A002 - stdlib signature
        return


def start_publish_server(root: Path, cert: Path, key: Path,
                         port: int) -> http.server.ThreadingHTTPServer:
    handler = functools.partial(_QuietHandler, directory=str(root))
    try:
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError as exc:
        fail(f"cannot bind the publish server on 127.0.0.1:{port}: {exc}")
    httpd.daemon_threads = True
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=str(cert), keyfile=str(key))
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def fetch_url(url: str, cafile: Path | None, timeout: float = 120.0) -> tuple[int, bytes]:
    ctx = ssl.create_default_context(cafile=str(cafile)) if cafile is not None else None
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except OSError as exc:
        fail(f"fetch failed for {url}: {exc}")


# --------------------------------------------------------------------------
# Frozen 0B validator invocation
# --------------------------------------------------------------------------


def run_validator(validator: Path, index: Path, sig: Path, pubkey: Path,
                  channel: str) -> subprocess.CompletedProcess:
    argv = [
        sys.executable, str(validator),
        "--index", str(index),
        "--sig", str(sig),
        "--pubkey", str(pubkey),
        "--channel", channel,
    ]
    return subprocess.run(argv, capture_output=True, text=True, timeout=120)


# --------------------------------------------------------------------------
# Safe archive extraction (reject '..', absolute paths, links, devices)
# --------------------------------------------------------------------------


def safe_extract_zst(archive: Path, dest: Path) -> list[str]:
    proc = subprocess.run(
        ["zstd", "-d", "-q", "-c", str(archive)],
        capture_output=True, timeout=600,
    )
    if proc.returncode != 0:
        fail(f"zstd decompression failed for {archive.name}")
    tar_bytes = proc.stdout
    if len(tar_bytes) > MAX_TOTAL_UNCOMPRESSED:
        fail(f"decompressed archive exceeds the {MAX_TOTAL_UNCOMPRESSED}-byte bound")
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tf:
        members = tf.getmembers()
        if len(members) > MAX_MEMBERS:
            fail(f"archive has more than {MAX_MEMBERS} members")
        total = 0
        for member in members:
            name = member.name
            if not name or name.startswith("/") or "\\" in name:
                fail(f"unsafe archive entry (absolute/backslash path): {name!r}")
            parts = name.split("/")
            if any(part in ("", "..") for part in parts):
                fail(f"unsafe archive entry (traversal/empty component): {name!r}")
            if not (member.isreg() or member.isdir()):
                kind = (
                    "symlink" if member.issym()
                    else "hardlink" if member.islnk()
                    else "device/fifo/socket"
                )
                fail(f"unexpected {kind} archive entry rejected: {name!r}")
            if member.isreg():
                total += member.size
                if total > MAX_TOTAL_UNCOMPRESSED:
                    fail("archive expansion exceeds the uncompressed-size bound")
        dest.mkdir(parents=True)
        tf.extractall(dest, filter="data")
    return [m.name for m in members]


# --------------------------------------------------------------------------
# Clean-env inference run (env -i … PATH=/nonexistent)
# --------------------------------------------------------------------------


def http_json(url: str, data: bytes | None = None, timeout: float = 60.0):
    req = urllib.request.Request(url, data=data)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def one_line_excerpt(text: str) -> str:
    """Markdown-table-safe one-line excerpt (no newlines, no pipe chars)."""
    return text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def tail_text(path: Path, max_lines: int = 40) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "<stderr log unavailable>"
    return "\n".join(lines[-max_lines:])


def run_clean_env_inference(exe: Path, model: Path, run_dir: Path) -> dict:
    """Run the extracted llama-server under a zero-toolchain environment and
    exercise the OpenAI-compatible API. Returns the metrics dict; raises
    ProofError with the stderr tail on any failure."""
    run_home = run_dir / "home"
    run_tmp = run_dir / "tmp"
    run_home.mkdir(parents=True, exist_ok=True)
    run_tmp.mkdir(parents=True, exist_ok=True)
    stderr_path = run_dir / "server.stderr.log"
    port = pick_free_port()

    env_prefix = ["env", "-i", f"HOME={run_home}", f"TMPDIR={run_tmp}", "PATH=/nonexistent"]
    argv = env_prefix + [
        str(exe),
        "--model", str(model),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", "256",
        "--threads", "2",
        "--no-webui",
    ]
    metrics: dict = {
        "port": port,
        "env": " ".join(env_prefix),
        "argv_suffix": argv[len(env_prefix):],
    }

    with stderr_path.open("wb") as errfh:
        proc = subprocess.Popen(
            argv, stdout=subprocess.DEVNULL, stderr=errfh, start_new_session=True
        )
        try:
            # --- readiness: race /health polling against child exit ----------
            t0 = time.monotonic()
            deadline = t0 + STARTUP_TIMEOUT
            ready = False
            failure: str | None = None
            while time.monotonic() < deadline:
                rc = proc.poll()
                if rc is not None:
                    failure = (
                        f"server exited before becoming ready (exit {rc}); "
                        f"stderr tail:\n{tail_text(stderr_path)}"
                    )
                    break
                try:
                    status, _, _ = http_json(f"http://127.0.0.1:{port}/health", timeout=2.0)
                    if status == 200:
                        ready = True
                        break
                except OSError:
                    pass
                time.sleep(0.2)
            metrics["startup_ms"] = int((time.monotonic() - t0) * 1000)
            metrics["health_status"] = 200 if ready else None
            if failure is None and not ready:
                failure = (
                    f"server not ready within {STARTUP_TIMEOUT}s; "
                    f"stderr tail:\n{tail_text(stderr_path)}"
                )
            if failure is not None:
                fail(failure)

            base = f"http://127.0.0.1:{port}"

            # --- GET /v1/models ----------------------------------------------
            status, _, body = http_json(f"{base}/v1/models", timeout=10.0)
            if status != 200:
                fail(f"GET /v1/models returned HTTP {status}")
            models_doc = json.loads(body)
            model_list = models_doc.get("data")
            if not isinstance(model_list, list) or not model_list:
                fail("GET /v1/models: 'data' is not a non-empty JSON list")
            metrics["models_status"] = 200
            metrics["models_listed"] = len(model_list)
            metrics["model_id"] = model_list[0].get("id")

            # --- POST /v1/chat/completions (non-streaming) --------------------
            chat_body = json.dumps(
                {
                    "messages": [{"role": "user", "content": INFERENCE_PROMPT}],
                    "max_tokens": MAX_TOKENS,
                    "stream": False,
                }
            ).encode()
            status, _, body = http_json(f"{base}/v1/chat/completions", data=chat_body, timeout=120.0)
            if status != 200:
                fail(f"non-streaming /v1/chat/completions returned HTTP {status}")
            doc = json.loads(body)
            content = doc["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                fail("non-streaming completion content is empty")
            metrics["chat_status"] = 200
            metrics["completion_tokens"] = doc.get("usage", {}).get("completion_tokens")
            metrics["completion_excerpt"] = one_line_excerpt(content[:80])

            # --- POST /v1/chat/completions (streaming SSE) --------------------
            chat_body = json.dumps(
                {
                    "messages": [{"role": "user", "content": INFERENCE_PROMPT}],
                    "max_tokens": MAX_TOKENS,
                    "stream": True,
                }
            ).encode()
            status, headers, body = http_json(
                f"{base}/v1/chat/completions", data=chat_body, timeout=120.0
            )
            if status != 200:
                fail(f"streaming /v1/chat/completions returned HTTP {status}")
            ctype = next(
                (v for k, v in headers.items() if k.lower() == "content-type"),
                "",
            )
            if not ctype.startswith("text/event-stream"):
                fail(f"streaming response Content-Type is {ctype!r}, not text/event-stream")
            data_lines = [
                ln[len("data:"):].strip()
                for ln in body.decode("utf-8", "replace").splitlines()
                if ln.startswith("data:")
            ]
            if not data_lines or data_lines[-1] != "[DONE]":
                fail(f"SSE stream did not end with 'data: [DONE]' (last: {data_lines[-1:]})")
            chunks = [json.loads(p) for p in data_lines[:-1]]
            if not chunks:
                fail("SSE stream carried no data chunks before [DONE]")
            streamed = "".join(
                (chunk["choices"][0].get("delta") or {}).get("content") or ""
                for chunk in chunks
                if chunk.get("choices")
            )
            if not streamed.strip():
                fail("streaming completion produced no content")
            metrics["stream_status"] = 200
            metrics["sse_chunks"] = len(chunks)
            metrics["stream_excerpt"] = one_line_excerpt(streamed[:80])

            # --- clean SIGTERM shutdown ---------------------------------------
            t1 = time.monotonic()
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except OSError:
                os.kill(proc.pid, signal.SIGTERM)
            try:
                rc = proc.wait(timeout=SHUTDOWN_GRACE)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    os.kill(proc.pid, signal.SIGKILL)
                proc.wait()
                fail(f"server hung on SIGTERM; SIGKILL required (grace {SHUTDOWN_GRACE}s)")
            metrics["shutdown_ms"] = int((time.monotonic() - t1) * 1000)
            metrics["shutdown_exit_code"] = rc
            if rc != 0:
                fail(f"server exited with {rc} after SIGTERM (expected 0)")
            metrics["clean_shutdown"] = True
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    try:
                        os.kill(proc.pid, signal.SIGKILL)
                    except OSError:
                        pass
                proc.wait()
    return metrics


# --------------------------------------------------------------------------
# 0J — the independent clean-host proof
# --------------------------------------------------------------------------


def run_clean_host_phase(repo_root: Path, work: Path, server_base: str,
                         pubkey: Path, clean_dir: Path, model: Path,
                         validator: Path, cafile: Path,
                         expect_artifacts: int) -> dict:
    """The 0J client: consumes ONLY the public key, the publish server and
    the model fixture. Never reads the secret key, the work-dir publish tree
    or any build output."""
    result: dict = {}

    # The clean directory must start EMPTY.
    if clean_dir.exists():
        if any(clean_dir.iterdir()):
            fail(f"clean directory is not empty: {clean_dir}")
    else:
        clean_dir.mkdir(parents=True)

    # --- 1. download snapshot + signature over the transport ----------------
    snap_url = f"{server_base}/{SNAPSHOT_NAME}"
    log(f"0J: downloading {snap_url} …")
    status, snap_bytes = fetch_url(snap_url, cafile)
    if status != 200:
        fail(f"snapshot download returned HTTP {status}")
    snap_path = clean_dir / SNAPSHOT_NAME
    snap_path.write_bytes(snap_bytes)
    status, sig_bytes = fetch_url(snap_url + ".minisig", cafile)
    if status != 200:
        fail(f"signature download returned HTTP {status}")
    sig_path = clean_dir / (SNAPSHOT_NAME + ".minisig")
    sig_path.write_bytes(sig_bytes)
    snapshot = json.loads(snap_bytes)
    result["snapshot"] = {
        "url": snap_url,
        "size": len(snap_bytes),
        "sha256": hashlib.sha256(snap_bytes).hexdigest(),
        "signature_sha256": hashlib.sha256(sig_bytes).hexdigest(),
        "channel": snapshot.get("channel"),
        "snapshot_number": snapshot.get("snapshot"),
        "published_at": snapshot.get("published_at"),
        "expires": snapshot.get("expires"),
    }

    # --- 2. verify with the frozen 0B validator (MUST exit 0) ---------------
    log("0J: verifying the snapshot with the frozen 0B validator …")
    proc = run_validator(validator, snap_path, sig_path, pubkey, CHANNEL)
    if proc.returncode != 0:
        fail(f"validate-registry.py rejected the snapshot:\n{proc.stderr.strip()}")
    summary = json.loads(proc.stdout)
    if summary.get("snapshot_sha256") != result["snapshot"]["sha256"]:
        fail("validator summary digest does not match the downloaded snapshot bytes")
    if summary.get("artifact_count") != expect_artifacts:
        fail(f"expected {expect_artifacts} artifacts, validator reported {summary.get('artifact_count')}")
    if summary.get("active_artifact_count") != expect_artifacts:
        fail(f"expected {expect_artifacts} active artifacts, validator reported {summary.get('active_artifact_count')}")
    if summary.get("revoked_artifacts") or summary.get("merged_revoked_sha256"):
        fail("snapshot carries revocations; expected none")
    result["verification"] = {
        "validator": str(validator),
        "exit_code": 0,
        "summary": summary,
    }
    log(
        f"0J: snapshot verified — {summary['artifact_count']} artifacts, "
        f"{summary['active_artifact_count']} active, 0 revoked"
    )

    # --- 3. tamper rejection: flip exactly 1 byte of a COPY -----------------
    # Target the FIRST artifact's "sha256" digest value (a hex64 field): the
    # flip stays schema-valid (still 64 hex chars, still valid JSON), so the
    # rejection must come from the signature alone — proving the signature is
    # byte-bound to the exact snapshot bytes. (Flipping an arbitrary hex-digit
    # byte could land inside an enum string like "mode": "build" and yield a
    # schema error instead of SIG_INVALID.)
    log("0J: tamper-rejection test (1 flipped byte must yield SIG_INVALID) …")
    snap_text = snap_bytes.decode("utf-8")
    marker = '"sha256": "'
    mpos = snap_text.find(marker)
    if mpos < 0:
        fail("no 'sha256' digest field found in the snapshot to tamper")
    value_pos = mpos + len(marker)
    original = snap_text[value_pos]
    if original not in "0123456789abcdef":
        fail(f"digest field does not start with a hex digit (got {original!r})")
    replacement = "0" if original != "0" else "1"
    offset = len(snap_text[:value_pos].encode("utf-8"))
    tampered = bytearray(snap_bytes)
    tampered[offset] = ord(replacement)
    # Sanity: the tampered copy must still be valid JSON and the same length
    # (a pure 1-byte flip; the rejection must come from the signature).
    json.loads(bytes(tampered))
    if len(tampered) != len(snap_bytes):
        fail("tamper test changed the snapshot length")
    tampered_path = clean_dir / "tampered-snapshot-1.json"
    tampered_path.write_bytes(bytes(tampered))
    tampered_sig = clean_dir / "tampered-snapshot-1.json.minisig"
    tampered_sig.write_bytes(sig_bytes)  # same signature: proves byte-binding
    proc = run_validator(validator, tampered_path, tampered_sig, pubkey, CHANNEL)
    if proc.returncode == 0:
        fail("validator ACCEPTED a tampered snapshot — signature check is broken")
    if "[SIG_INVALID]" not in proc.stderr:
        fail(
            "tampered snapshot was rejected, but not with [SIG_INVALID]:\n"
            f"{proc.stderr.strip()}"
        )
    result["tamper"] = {
        "byte_offset": offset,
        "from": original,
        "to": replacement,
        "still_valid_json": True,
        "validator_exit_code": proc.returncode,
        "validator_stderr": proc.stderr.strip(),
    }
    log(f"0J: tamper rejected at byte {offset} ({original} -> {replacement}): SIG_INVALID")

    # --- 4. per-artifact download -> verify -> extract -> run ---------------
    artifacts_out: list[dict] = []
    entries = sorted(snapshot["artifacts"], key=lambda a: (a["name"], a["variant"]))
    if len(entries) != expect_artifacts:
        fail(f"snapshot carries {len(entries)} artifacts, expected {expect_artifacts}")
    downloads = clean_dir / "downloads"
    downloads.mkdir()
    for entry in entries:
        variant = str(entry["variant"])
        log(f"0J: processing artifact llama.cpp/{variant} …")
        urls = entry["urls"]
        for url in urls:
            if not url.startswith(f"{server_base}/"):
                fail(f"artifact URL does not point at the local publish server: {url}")
        url = urls[0]
        filename = url.rsplit("/", 1)[-1]

        a: dict = {"variant": variant, "signed_url": url}

        # a. download over the EXACT signed URL
        status, blob = fetch_url(url, cafile)
        if status != 200:
            fail(f"archive download returned HTTP {status} for {url}")
        archive_path = downloads / filename
        archive_path.write_bytes(blob)
        a["downloaded_bytes"] = len(blob)

        # b. verify size + sha256 against the SIGNED snapshot BEFORE extracting
        if len(blob) != entry["size"]:
            fail(
                f"{variant}: downloaded archive size {len(blob)} != signed "
                f"size {entry['size']}"
            )
        blob_sha = hashlib.sha256(blob).hexdigest()
        if blob_sha != entry["sha256"]:
            fail(f"{variant}: downloaded archive sha256 != signed sha256")
        a["archive_sha256_verified"] = True
        a["archive_size_verified"] = True

        # c. safe extraction + required files
        install_dir = clean_dir / "installed" / f"{entry['name']}-{variant}"
        members = safe_extract_zst(archive_path, install_dir)
        a["extracted_entries"] = len(members)
        missing = [
            rel for rel in REQUIRED_EXTRACTED
            if not (install_dir / rel).exists()
        ]
        if missing:
            fail(f"{variant}: extracted package is missing {missing}")
        a["required_files_present"] = list(REQUIRED_EXTRACTED)

        # d. executable + SBOM digests vs the signed snapshot
        exe = install_dir / str(entry["executable_path"])
        if not exe.is_file():
            fail(f"{variant}: executable '{entry['executable_path']}' missing after extraction")
        exe_sha = sha256_file(exe)
        if exe_sha != entry["executable_sha256"]:
            fail(f"{variant}: extracted executable sha256 != signed executable_sha256")
        a["executable_sha256"] = exe_sha
        a["executable_sha256_verified"] = True
        sbom_sha = sha256_file(install_dir / "sbom.spdx.json")
        if sbom_sha != entry["provenance"]["sbom_sha256"]:
            fail(f"{variant}: internal SBOM sha256 != signed provenance.sbom_sha256")
        a["sbom_sha256"] = sbom_sha
        a["sbom_sha256_verified"] = True

        # meta.json cross-check against the signed entry
        meta = load_json(install_dir / "meta.json", "extracted meta.json")
        if meta.get("name") != entry["name"] or meta.get("variant") != variant:
            fail(f"{variant}: extracted meta.json identity does not match the signed entry")
        if meta.get("mode") != entry["mode"]:
            fail(f"{variant}: extracted meta.json mode does not match the signed entry")

        # e+f. clean-env inference under env -i … PATH=/nonexistent
        log(f"0J: {variant}: running llama-server under env -i … PATH=/nonexistent …")
        metrics = run_clean_env_inference(exe, model, clean_dir / "runs" / variant)
        a["inference"] = metrics
        log(
            f"0J: {variant}: inference OK (startup {metrics['startup_ms']}ms, "
            f"{metrics['sse_chunks']} SSE chunks, SIGTERM exit "
            f"{metrics['shutdown_exit_code']} in {metrics['shutdown_ms']}ms)"
        )
        artifacts_out.append(a)

    result["artifacts"] = artifacts_out
    return result


# --------------------------------------------------------------------------
# Evidence + results rendering
# --------------------------------------------------------------------------


def render_evidence(results: dict) -> str:
    spike = results["spike"]
    clean = results["clean_host"]
    inputs = results["inputs"]
    lines: list[str] = []
    add = lines.append

    add("# 0J — Clean-host verification & inference proof (Phase 0 exit)")
    add("")
    add("Workstreams **0I** (local signed publish spike) + **0J** (clean-host")
    add("proof), Phase 0. **This file is generated by `scripts/clean-host-proof.sh`**")
    add(f"on {results['generated_at']} (host: {results['host']}) — it is the")
    add("machine-generated record of one full proof run against the real 0D")
    add("staged builds. Regenerate with:")
    add("")
    add("```sh")
    add("nix develop --command ./scripts/clean-host-proof.sh")
    add("```")
    add("")
    add("## 1. What this proves (ARCHITECTURE.md §11 Phase 0 exit)")
    add("")
    add("> \"a clean Linux host downloads a verified engine and runs actual")
    add("> inference without build tools or engine libraries\"")
    add("")
    add("- **0I — local signed publish spike:** both staged CPU builds pass the")
    add("  full 0G gate suite (5/5), are packaged deterministically (`.tar.zst`")
    add("  + SPDX 2.3 SBOM + 0B artifact entry, notices verified), and a")
    add("  `stable` channel snapshot carrying BOTH artifacts is assembled and")
    add("  signed with an **ephemeral test Minisign Ed25519 keypair** and")
    add("  validated with the frozen 0B validator (`scripts/sign-snapshot.sh`).")
    add("- **0J — independent clean-host proof:** from an EMPTY clean directory")
    add("  and ONLY the public key + the publish server: snapshot signature")
    add("  verification (exit 0, 2 active artifacts, 0 revoked), tamper")
    add("  rejection (`SIG_INVALID`), then per artifact: download over the")
    add("  exact signed URL → exact size/SHA-256 verification against the")
    add("  **signed** snapshot → safe extraction → executable/SBOM digest")
    add("  verification → real inference under")
    add("  `env -i HOME=<tmp> TMPDIR=<tmp> PATH=/nonexistent` (zero Nix PATH,")
    add("  zero build tools, zero `LD_LIBRARY_PATH`, zero engine `.so`")
    add("  libraries) → clean SIGTERM shutdown.")
    add("")
    add("## 2. Inputs")
    add("")
    add("| Input | Value |")
    add("| --- | --- |")
    add(f"| staged builds | `build/out/llama.cpp/cpu-generic/{UPSTREAM_VERSION}-r{RECIPE_REVISION}/`, `build/out/llama.cpp/cpu-avx2/{UPSTREAM_VERSION}-r{RECIPE_REVISION}/` (gitignored 0D outputs) |")
    add(f"| pinned commit | `{inputs['commit']}` (llama.cpp `{inputs['upstream_version']}`) |")
    for art in spike["packaging"]:
        add(f"| {art['variant']} executable SHA-256 | `{art['executable_sha256']}` |")
    add(f"| model | `{inputs['model_path']}` ({inputs['model_size']} bytes, SHA-256 `{inputs['model_sha256']}`) |")
    add("")
    add("## 3. 0I — local signed publish spike")
    add("")
    add("### 3.1 Verification gates (0G) — 5/5 PASS for both builds")
    add("")
    add("| Variant | Gate | Name | Status | Key metrics |")
    add("| --- | --- | --- | --- | --- |")
    for variant, report in spike["gates"].items():
        for g in report["gates"]:
            m = g.get("metrics", {})
            bits = []
            for key in ("executable_sha256_actual", "instructions", "so_open_count",
                        "startup_ms", "completion_tokens", "sse_chunks",
                        "shutdown_ms", "clean_shutdown"):
                if key in m:
                    bits.append(f"{key}={m[key]}")
            add(f"| `{variant}` | {g['gate']} | {g['name']} | **{g['status']}** | {', '.join(bits)} |")
    add("")
    add("### 3.2 Deterministic packaging")
    add("")
    add("| Variant | Archive | Size (bytes) | Archive SHA-256 | SBOM SHA-256 | Executable SHA-256 |")
    add("| --- | --- | --- | --- | --- | --- |")
    for art in spike["packaging"]:
        add(
            f"| `{art['variant']}` | `{art['archive_filename']}` | "
            f"{art['archive_size']:,} | `{art['archive_sha256']}` | "
            f"`{art['spdx_sha256']}` | `{art['executable_sha256']}` |"
        )
    add("")
    add(
        "Both archives verified: exact byte size + SHA-256 match the `.artifact.json` "
        "entries; SPDX 2.3 JSON valid (root package checksum == executable digest); "
        "all 0F §8.1 notices bundled inside both archives: "
        + ", ".join(f"`licenses/{n}`" for n in REQUIRED_NOTICES) + "."
    )
    add("")
    add("### 3.3 Snapshot signing")
    add("")
    sign = spike["signing"]
    add(f"- Snapshot: `{SNAPSHOT_NAME}` (channel `{CHANNEL}`, snapshot "
        f"{SNAPSHOT_NUMBER}), SHA-256 `{sign['snapshot_sha256']}`, "
        f"{sign['artifact_count']} artifacts, 0 revoked.")
    add(f"- Detached Minisign (Ed25519) signature: `{SNAPSHOT_NAME}.minisig` "
        f"(SHA-256 `{sign['signature_sha256']}`), made with an **ephemeral test "
        "keypair** generated under the temp work dir (`minisign -GEW`) and "
        "deleted on exit — never committed, never logged.")
    add("- Signed + validated with the frozen 0B validator "
        "(`registry/schema/v1/validate-registry.py`, exit 0) inside "
        "`scripts/sign-snapshot.sh`.")
    add("")
    add("### 3.4 Publish transport (honest note)")
    add("")
    transport = spike["transport"]
    add(f"- `openssl` IS present in the Nix devShell, so the spike serves the "
        f"publish directory over local HTTPS `{transport['server_base']}/` using "
        "an **ephemeral self-signed TEST certificate** (generated under the temp "
        "work dir, deleted on exit). The clean-host client pins this certificate "
        "as the trust anchor for the loopback transport ONLY.")
    add("- The signed snapshot URLs are the **exact** URLs the clean host "
        f"downloads (`{transport['url_base']}/<archive>`) — no URL rewriting or "
        "path mapping is involved.")
    add("- Artifact trust comes from the Minisign signature + SHA-256 digests in "
        "the signed snapshot, NOT from TLS. The certificate is a local-transport "
        "stand-in for the production HTTPS release origin (ARCHITECTURE.md §6: "
        "GitHub Releases; the real 0I publish step swaps the transport, not the "
        "trust model).")
    add("")
    add("## 4. 0J — independent clean-host verification & inference")
    add("")
    add("The clean host started from an empty directory and was given ONLY the "
        "Minisign public key and the publish server; the client code paths never "
        "read the secret key, the work-dir publish tree or any build output.")
    add("")
    add("### 4.1 Snapshot verification (frozen 0B validator)")
    add("")
    v = clean["verification"]
    s = clean["snapshot"]
    add(f"- Downloaded `{s['url']}` ({s['size']:,} bytes, SHA-256 `{s['sha256']}`) "
        f"+ detached signature ({s['signature_sha256'][:16]}…).")
    add(f"- `validate-registry.py` → **exit 0**; published_at `{s['published_at']}`, "
        f"expires `{s['expires']}`.")
    add(f"- Summary: artifact_count **{v['summary']['artifact_count']}**, active "
        f"**{v['summary']['active_artifact_count']}**, revoked **0**; summary "
        "digest matches the downloaded bytes.")
    add("")
    add("### 4.2 Tamper rejection")
    add("")
    t = clean["tamper"]
    add(f"- Flipped exactly 1 byte of a copy of the snapshot (offset {t['byte_offset']}, "
        f"`{t['from']}` → `{t['to']}`; the copy remains valid JSON, so the rejection "
        "is purely signature-based).")
    add(f"- `validate-registry.py` → **exit {t['validator_exit_code']}** with "
        "`[SIG_INVALID]` (stderr: "
        f"`{t['validator_stderr'][:160]}…`).")
    add("")
    add("### 4.3 Per-artifact download → verify → extract → run")
    for a in clean["artifacts"]:
        inf = a["inference"]
        add("")
        add(f"#### `llama.cpp/{a['variant']}`")
        add("")
        add("| Step | Result |")
        add("| --- | --- |")
        add(f"| download (exact signed URL) | `{a['signed_url']}` → {a['downloaded_bytes']:,} bytes |")
        add("| size + SHA-256 vs signed snapshot (before extraction) | **match** |")
        add(f"| safe extraction | {a['extracted_entries']} entries; zero symlinks/hardlinks/traversal/absolute paths |")
        add("| required files | " + ", ".join(f"`{r}`" for r in a["required_files_present"]) + " — all present |")
        add(f"| executable SHA-256 | `{a['executable_sha256']}` — **matches** signed `executable_sha256` |")
        add(f"| internal SBOM SHA-256 | `{a['sbom_sha256']}` — **matches** signed `provenance.sbom_sha256` |")
        add(f"| clean-env run | `{inf['env']}` (zero Nix PATH, zero build tools, zero `LD_LIBRARY_PATH`) |")
        add(f"| `GET /health` | **{inf['health_status']}** (ready in {inf['startup_ms']} ms) |")
        add(f"| `GET /v1/models` | **{inf['models_status']}**, {inf['models_listed']} model(s) (`{inf.get('model_id')}`) |")
        add(f"| `POST /v1/chat/completions` (non-streaming) | **{inf['chat_status']}**, "
            f"{inf['completion_tokens']} completion tokens, excerpt “{inf['completion_excerpt']}” |")
        add(f"| `POST /v1/chat/completions` (streaming) | **{inf['stream_status']}**, "
            f"text/event-stream, {inf['sse_chunks']} SSE `data:` chunks ending `data: [DONE]`, "
            f"excerpt “{inf['stream_excerpt']}” |")
        add(f"| `SIGTERM` shutdown | **exit {inf['shutdown_exit_code']}** in {inf['shutdown_ms']} ms |")
    add("")
    add("## 5. CUDA (0E) — independent conditional status")
    add("")
    add("Honest note: `llama.cpp/cuda12` is **HOLD** per the 0F redistribution "
        "review (`docs/licensing/redistribution-review.md` §5): 0E has not pinned "
        "an exact CUDA 12.x toolkit version/container digest and the version-exact "
        "NVIDIA EULA/Attachment A review is outstanding. Per ARCHITECTURE.md §11 "
        "(\"a failed CUDA gate must not block a validated CPU release or be counted "
        "as GPU support\") and §12, this does **not** block the validated CPU "
        "Phase 0 exit proven above, and this proof does not count as GPU support.")
    add("")
    add("## 6. Reproducibility & hygiene")
    add("")
    add("- Rerun: `nix develop --command ./scripts/clean-host-proof.sh` "
        "(repeatable; regenerates this file with the run's actual values).")
    add("- The archives are deterministic (same staged inputs ⇒ byte-identical "
        "`.tar.zst`); the snapshot/signature carry the run timestamp and differ "
        "between runs by design.")
    add("- The ephemeral Minisign secret key and the TLS private key live only "
        "inside the temp work dir under `/tmp/opencode/` and are deleted by the "
        "wrapper's EXIT trap; no `*.sec`/`*.key` is ever committed.")
    add("- No frozen document (`ARCHITECTURE.md`, `AGENTGUIDE.md`) was modified; "
        "their SHA-256 digests in `flake.nix` are untouched.")
    add("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="clean_host_proof.py",
        description=(
            "Phase 0 exit proof: 0I local signed publish spike + 0J independent "
            "clean-host verification & inference proof. Driven by "
            "scripts/clean-host-proof.sh."
        ),
    )
    parser.add_argument("--repo-root", default=str(REPO_ROOT_DEFAULT),
                        help="repository root (default: this file's repo)")
    parser.add_argument("--work-dir", required=True,
                        help="temp work dir (created by the wrapper; removed on exit)")
    parser.add_argument("--evidence-out", required=True,
                        help="markdown evidence report to write")
    parser.add_argument("--results-out",
                        help="machine-readable results JSON (default: <work-dir>/proof-results.json)")
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    work = Path(args.work_dir).resolve()
    evidence_out = Path(args.evidence_out).resolve()
    results_out = (
        Path(args.results_out).resolve() if args.results_out
        else work / "proof-results.json"
    )
    model = repo_root / "testdata" / "models" / "stories260K-f32.gguf"
    validator = repo_root / "registry" / "schema" / "v1" / "validate-registry.py"

    try:
        for required in (model, validator):
            if not required.is_file():
                fail(f"required input missing: {required}")
        if not work.is_dir():
            fail(f"work dir does not exist: {work}")

        # ---- 0I: gates, packaging, keygen, signing, TLS --------------------
        gate_reports = run_gate_phase(repo_root, work, model)
        packaging = run_package_phase(repo_root, work, gate_reports)
        sec, pub = run_keygen_phase(work)
        port = pick_free_port()
        snapshot_path = run_sign_phase(repo_root, work, work / "publish" / "dl",
                                       sec, pub, port)
        cert, key = run_tls_phase(work)

        server_base = f"https://127.0.0.1:{port}"
        snapshot_bytes = snapshot_path.read_bytes()
        sig_bytes = snapshot_path.with_name(snapshot_path.name + ".minisig").read_bytes()
        spike = {
            "gates": {
                variant: {
                    "passed": report["passed"],
                    "gates": report["gates"],
                }
                for variant, report in gate_reports.items()
            },
            "packaging": packaging,
            "signing": {
                "snapshot": SNAPSHOT_NAME,
                "snapshot_sha256": hashlib.sha256(snapshot_bytes).hexdigest(),
                "signature_sha256": hashlib.sha256(sig_bytes).hexdigest(),
                "artifact_count": len(packaging),
                "url_base": f"{server_base}/dl",
            },
            "transport": {
                "scheme": "https",
                "server_base": server_base,
                "url_base": f"{server_base}/dl",
                "certificate": "ephemeral self-signed TEST certificate (openssl, "
                               "generated under the work dir, deleted on exit)",
                "openssl": shutil.which("openssl"),
            },
        }

        # ---- 0J: serve + independent clean-host proof -----------------------
        httpd = start_publish_server(work / "publish", cert, key, port)
        try:
            clean_host = run_clean_host_phase(
                repo_root=repo_root,
                work=work,
                server_base=server_base,
                pubkey=pub,
                clean_dir=work / "clean-host",
                model=model,
                validator=validator,
                cafile=cert,
                expect_artifacts=len(VARIANTS),
            )
        finally:
            httpd.shutdown()
            httpd.server_close()

        inputs = {
            "commit": gate_reports[VARIANTS[0]]["commit"],
            "upstream_version": gate_reports[VARIANTS[0]]["upstream_version"],
            "model_path": "testdata/models/stories260K-f32.gguf",
            "model_size": model.stat().st_size,
            "model_sha256": sha256_file(model),
        }
        results = {
            "schema": 1,
            "workstream": "0I+0J",
            "generated_at": utc_now_rfc3339(),
            "host": platform.platform(),
            "passed": True,
            "inputs": inputs,
            "spike": spike,
            "clean_host": clean_host,
        }

        # ---- outputs ---------------------------------------------------------
        results_out.parent.mkdir(parents=True, exist_ok=True)
        results_out.write_text(canonical_json(results), encoding="utf-8")
        evidence_out.parent.mkdir(parents=True, exist_ok=True)
        evidence_out.write_text(render_evidence(results), encoding="utf-8")

        log(f"results JSON: {results_out}")
        log(f"evidence report: {evidence_out}")
        log("Phase 0 exit proof: PASS (0I signed publish spike + 0J clean-host "
            "verification & inference on both CPU variants)")
        return 0
    except ProofError as exc:
        print(f"clean-host-proof: ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())