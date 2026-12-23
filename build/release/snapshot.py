#!/usr/bin/env python3
"""0H channel snapshot assembly, Minisign signing and 0B validation.

Workstream 0H, Phase 0. Assembles the canonical Registry Schema v1 channel
snapshot (docs/contracts/registry-schema.md §3–§5) from 0H candidate
``.artifact.json`` files (emitted by build/release/package.py), optionally
signs it with an isolated Minisign (Ed25519) secret key, and optionally
validates the result with the frozen 0B validator
(registry/schema/v1/validate-registry.py).

Usage (normally via scripts/sign-snapshot.sh):

    snapshot.py --channel <stable|experimental> --snapshot <N>
        --out <snapshot.json> --url-base <https://...> [--url-base <mirror> ...]
        [--ttl-days 30] [--revoke <sha256> ...]
        [--secret-key <key.sec>] [--pubkey <key.pub>] [--now <RFC3339>]
        <artifact1.artifact.json> [...]

Semantics:

- The snapshot document is written canonically (sorted keys, 2-space indent,
  LF, single trailing newline). The Minisign signature covers the exact raw
  bytes — any re-encoding invalidates it.
- ``mode == "build"`` artifacts: ``urls`` are constructed by joining every
  repeatable ``--url-base`` (project-hosted release origin/mirrors) with the
  artifact's ``archive_filename`` (ARCHITECTURE.md §6: each entry supports
  multiple HTTPS URLs for identical bytes).
- ``mode == "prebuilt"`` artifacts: the verified upstream ``urls`` from the
  artifact are preserved verbatim — prebuilt-first policy (ARCHITECTURE.md
  §1/§4): upstream release assets are never re-hosted.
- Hard gate (0F §8.3): every artifact's ``(name, variant)`` must be
  ``PUBLISH`` in docs/licensing/publish-status.json. A ``HOLD`` target must
  never appear in a signed registry snapshot, even as ``experimental``.
- ``--secret-key``: creates the detached signature ``<out>.minisig`` via
  ``minisign -S -s <key> -m <out> -x <out>.minisig -c <comment>`` (never
  ``-E``; Ed25519 is the 2.x default). The key file is never read into logs.
  Production signing happens ONLY in the restricted release job
  (ARCHITECTURE.md §6: build jobs have no signing keys).
- ``--pubkey``: immediately runs the frozen 0B validator against the written
  snapshot + signature and fails if it does not exit 0 (requires
  ``--secret-key``).
- ``--now`` (RFC 3339 UTC) pins ``published_at``/``expires`` and the
  validator's clock for deterministic tests.

Python 3 stdlib only. Shells out to ``minisign`` and ``validate-registry.py``
with explicit argv lists (never through a shell).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NoReturn

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PUBLISH_STATUS = REPO_ROOT / "docs" / "licensing" / "publish-status.json"
VALIDATE_REGISTRY = REPO_ROOT / "registry" / "schema" / "v1" / "validate-registry.py"

MINISIGN_COMMENT = "llm-manager signed registry snapshot"

RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
RE_COMMIT = re.compile(r"^[0-9a-f]{40}$")
RE_RFC3339_UTC = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")

CHANNEL_VALUES = ("stable", "experimental")
MODE_VALUES = ("build", "prebuilt")
OS_VALUES = ("linux", "darwin")
LINKAGE_VALUES = ("fully-static", "driver-dependent", "prebuilt-upstream", "managed-python")
GLIBC_REQUIRED_LINKAGES = ("driver-dependent", "prebuilt-upstream", "managed-python")
BACKEND_VALUES = ("cpu", "cuda", "vulkan", "sycl", "rocm", "metal")
COMPANION_ARCHIVE_FORMAT_VALUES = ("tar.gz", "tar.zst", "tar.xz", "tar", "zip")
COMPANION_KEYS = {"urls", "sha256", "size", "archive_format"}

ARTIFACT_REQUIRED_KEYS = {
    "name", "variant", "upstream_version", "commit", "recipe_revision",
    "mode", "adapter", "adapter_version", "executable",
    "os", "arch", "backend", "linkage", "cpu_features", "formats",
    "features", "archive_format", "executable_path",
    "sha256", "size", "executable_sha256", "provenance",
}


class SnapshotError(Exception):
    """Fatal snapshot assembly error; message goes to stderr, exit 1."""


def fail(message: str) -> NoReturn:
    raise SnapshotError(message)


def canonical_bytes(doc: dict) -> bytes:
    return (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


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


def require_hex64(value: object, where: str, key: str) -> str:
    if not isinstance(value, str) or not RE_SHA256.match(value):
        fail(f"{where}: '{key}' must be a 64-character lowercase hex SHA-256, got {value!r}")
    return str(value)


def require_https_url(value: object, where: str, key: str) -> str:
    if not isinstance(value, str) or not value.startswith("https://") or len(value) <= len("https://"):
        fail(f"{where}: '{key}' must be an https:// URL, got {value!r}")
    if any(ch.isspace() for ch in value):
        fail(f"{where}: '{key}' must not contain whitespace: {value!r}")
    return value


# --------------------------------------------------------------------------
# artifact loading & validation (registry-schema.md §4–§5)
# --------------------------------------------------------------------------


def load_artifact(path: Path) -> dict:
    artifact = load_json(path, "artifact")
    missing = ARTIFACT_REQUIRED_KEYS - set(artifact)
    if missing:
        fail(f"artifact '{path}': missing required keys: {', '.join(sorted(missing))}")
    where = f"artifact '{path.name}'"

    if artifact["mode"] not in MODE_VALUES:
        fail(f"{where}: 'mode' must be one of {MODE_VALUES}, got {artifact['mode']!r}")
    if artifact["os"] not in OS_VALUES:
        fail(f"{where}: 'os' must be one of {OS_VALUES} in schema v1, got {artifact['os']!r}")
    if artifact["arch"] not in ("x86_64", "aarch64"):
        fail(f"{where}: 'arch' must be 'x86_64' or 'aarch64', got {artifact['arch']!r}")
    if artifact["backend"] not in BACKEND_VALUES:
        fail(f"{where}: 'backend' invalid: {artifact['backend']!r}")
    if artifact["backend"] == "metal" and artifact["os"] != "darwin":
        fail(f"{where}: backend 'metal' requires os 'darwin', got '{artifact['os']}'")
    if artifact["linkage"] not in LINKAGE_VALUES:
        fail(f"{where}: 'linkage' must be one of {LINKAGE_VALUES}, got {artifact['linkage']!r}")
    if artifact["linkage"] == "managed-python" or artifact["archive_format"] == "python-lock":
        if (artifact["linkage"] != "managed-python" or artifact["archive_format"] != "python-lock"
                or artifact["mode"] != "prebuilt" or artifact["name"] != "vllm"
                or len(artifact.get("companions") or []) != (3 if artifact["backend"] == "rocm" else 2)):
            fail(f"{where}: invalid managed Python artifact")
    if not RE_COMMIT.match(str(artifact["commit"])):
        fail(f"{where}: 'commit' must be a full 40-hex SHA, got {artifact['commit']!r}")
    if type(artifact["recipe_revision"]) is not int or artifact["recipe_revision"] < 1:
        fail(f"{where}: 'recipe_revision' must be an integer >= 1")
    if type(artifact["adapter_version"]) is not int or artifact["adapter_version"] < 1:
        fail(f"{where}: 'adapter_version' must be an integer >= 1")
    if type(artifact["size"]) is not int or artifact["size"] < 1:
        fail(f"{where}: 'size' must be an integer >= 1")
    require_hex64(artifact["sha256"], where, "sha256")
    require_hex64(artifact["executable_sha256"], where, "executable_sha256")
    for key in ("cpu_features", "formats", "features"):
        if not isinstance(artifact[key], list) or not all(isinstance(x, str) for x in artifact[key]):
            fail(f"{where}: '{key}' must be an array of strings")

    # Conditional compatibility fields (registry-schema.md §4.2), matching
    # registry/schema/v1/validate-registry.py: glibc_min is REQUIRED on
    # Linux iff linkage is "driver-dependent" or "prebuilt-upstream" (both
    # run against the host glibc runtime) and MUST BE ABSENT on darwin or
    # for linkage "fully-static".
    if "glibc_min" in artifact:
        if artifact["os"] == "darwin":
            fail(f"{where}: 'glibc_min' must be omitted for os 'darwin' (glibc is Linux-only)")
        elif artifact["linkage"] not in GLIBC_REQUIRED_LINKAGES:
            fail(
                f"{where}: 'glibc_min' must be omitted for linkage "
                f"'{artifact['linkage']}' (required only for 'driver-dependent' and "
                f"'prebuilt-upstream')"
            )
    elif artifact["os"] == "linux" and artifact["linkage"] in GLIBC_REQUIRED_LINKAGES:
        fail(
            f"{where}: linkage '{artifact['linkage']}' on linux requires 'glibc_min' "
            "(the minimum host glibc symbol version requirement)"
        )
    for key in ("cuda", "vulkan", "sycl", "rocm"):
        if artifact["backend"] == key and key not in artifact:
            fail(f"{where}: backend '{key}' requires a '{key}' object")
        if artifact["backend"] != key and key in artifact:
            fail(f"{where}: '{key}' must be absent unless backend == '{key}'")

    provenance = artifact["provenance"]
    if not isinstance(provenance, dict):
        fail(f"{where}: 'provenance' must be an object")
    require_hex64(provenance.get("recipe_sha256"), where, "provenance.recipe_sha256")
    if artifact["mode"] == "build":
        require_hex64(provenance.get("sbom_sha256"), where, "provenance.sbom_sha256")
        require_hex64(
            provenance.get("flake_lock_sha256"), where, "provenance.flake_lock_sha256"
        )
    else:
        # Owner-approved Option 1 amendment (registry-schema.md §5):
        # sbom_sha256 is optional (omitted or null) for mode == "prebuilt";
        # flake_lock_sha256 must be absent.
        if "sbom_sha256" in provenance and provenance["sbom_sha256"] is not None:
            require_hex64(provenance["sbom_sha256"], where, "provenance.sbom_sha256")
        if "flake_lock_sha256" in provenance:
            fail(f"{where}: mode 'prebuilt' must not carry provenance.flake_lock_sha256")

    if "companions" in artifact:
        if artifact["mode"] != "prebuilt":
            fail(f"{where}: 'companions' is only valid when mode == 'prebuilt'")
        companions = artifact["companions"]
        if not isinstance(companions, list):
            fail(f"{where}: 'companions' must be an array of objects")
        for idx, comp in enumerate(companions):
            cwhere = f"{where}: companions[{idx}]"
            if not isinstance(comp, dict):
                fail(f"{cwhere} must be an object")
            unknown = set(comp) - COMPANION_KEYS
            if unknown:
                fail(f"{cwhere}: unknown keys: {', '.join(sorted(unknown))}")
            missing_c = COMPANION_KEYS - set(comp)
            if missing_c:
                fail(f"{cwhere}: missing required keys: {', '.join(sorted(missing_c))}")
            comp_urls = comp["urls"]
            if not isinstance(comp_urls, list) or not comp_urls:
                fail(f"{cwhere}: 'urls' must be a non-empty array")
            for u in comp_urls:
                require_https_url(u, cwhere, "urls")
            require_hex64(comp["sha256"], cwhere, "sha256")
            if type(comp["size"]) is not int or comp["size"] < 1:
                fail(f"{cwhere}: 'size' must be an integer >= 1")
            if comp["archive_format"] not in COMPANION_ARCHIVE_FORMAT_VALUES:
                fail(
                    f"{cwhere}: 'archive_format' must be one of "
                    f"{COMPANION_ARCHIVE_FORMAT_VALUES}, got {comp['archive_format']!r}"
                )

    if artifact["mode"] == "prebuilt":
        urls = artifact.get("urls")
        if not isinstance(urls, list) or not urls:
            fail(f"{where}: mode 'prebuilt' requires the verified upstream 'urls'")
        for url in urls:
            require_https_url(url, where, "urls")
    else:
        if "archive_filename" not in artifact or not str(artifact["archive_filename"]).strip():
            fail(f"{where}: mode 'build' requires 'archive_filename'")
    return artifact


# --------------------------------------------------------------------------
# publish-status hard gate (0F §8.3)
# --------------------------------------------------------------------------


def check_publish_status(publish_status_path: Path, artifacts: list[dict]) -> None:
    doc = load_json(publish_status_path, "publish-status")
    if doc.get("schema") != 1:
        fail(
            f"'{publish_status_path}' has unsupported schema {doc.get('schema')!r} "
            f"(expected 1); refusing to assemble a snapshot"
        )
    targets = doc.get("targets")
    if not isinstance(targets, dict):
        fail(f"'{publish_status_path}' has no 'targets' object; refusing")
    for artifact in artifacts:
        target = f"{artifact['name']}/{artifact['variant']}"
        entry = targets.get(target)
        if entry is None:
            fail(
                f"target '{target}' is not listed in '{publish_status_path}'; "
                f"refusing to sign an unreviewed target into a snapshot "
                f"(fail closed — see docs/licensing/redistribution-review.md)"
            )
        if not isinstance(entry, dict) or entry.get("status") != "PUBLISH":
            status = entry.get("status") if isinstance(entry, dict) else None
            fail(
                f"target '{target}' status is {status!r}, not PUBLISH; a HOLD "
                f"target must never appear in a signed registry snapshot "
                f"(0F §8.3); refusing"
            )


# --------------------------------------------------------------------------
# signing & validation
# --------------------------------------------------------------------------


def minisign_sign(secret_key: Path, message: Path, sig_path: Path) -> None:
    """Detached Minisign signature over the exact raw snapshot bytes.

    Use an Ed25519 key generated with minisign -GEW. Do not pass -E to -S.
    The key file contents are never read or logged here.
    """
    minisign = shutil.which("minisign")
    if minisign is None:
        fail("minisign not found in PATH — run inside 'nix develop'")
    if not secret_key.is_file():
        fail(f"secret key file not found: {secret_key}")
    argv = [
        minisign, "-S",
        "-s", str(secret_key),
        "-m", str(message),
        "-x", str(sig_path),
        "-c", MINISIGN_COMMENT,
    ]
    proc = subprocess.run(argv, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        fail(f"minisign signing failed: {(proc.stderr or proc.stdout).strip()}")


def validate_snapshot(snapshot_path: Path, sig_path: Path, pubkeys: list[Path],
                      channel: str, now: str | None,
                      state: Path | None = None) -> str:
    """Run the frozen 0B validator; return its stdout summary. Fails loudly
    on any non-zero exit."""
    if not VALIDATE_REGISTRY.is_file():
        fail(f"frozen 0B validator not found: {VALIDATE_REGISTRY}")
    argv = [
        sys.executable, str(VALIDATE_REGISTRY),
        "--index", str(snapshot_path),
        "--sig", str(sig_path),
        "--channel", channel,
    ]
    for pubkey in pubkeys:
        argv += ["--pubkey", str(pubkey)]
    if state is not None:
        argv += ["--state", str(state)]
    if now is not None:
        argv += ["--now", now]
    proc = subprocess.run(argv, capture_output=True, text=True)
    if proc.returncode != 0:
        fail(
            "validate-registry.py rejected the snapshot (exit "
            f"{proc.returncode}):\n{proc.stderr.strip()}"
        )
    return proc.stdout


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def assemble(artifact_paths: list[Path], channel: str, snapshot_number: int,
             out_path: Path, url_bases: list[str], ttl_days: int,
             revokes: list[str], publish_status: Path) -> dict:
    if channel not in CHANNEL_VALUES:
        fail(f"--channel must be one of {CHANNEL_VALUES}, got {channel!r}")
    if type(snapshot_number) is not int or snapshot_number < 1:
        fail("--snapshot must be an integer >= 1")
    if ttl_days < 1:
        fail("--ttl-days must be >= 1")
    if not artifact_paths:
        fail("at least one .artifact.json is required")

    artifacts = [load_artifact(path) for path in artifact_paths]

    # Hard gate: PUBLISH targets only (0F §8.3).
    check_publish_status(publish_status, artifacts)

    # Cross-artifact uniqueness (registry-schema.md §6 item 3).
    identities: set[tuple[str, str, str, int]] = set()
    shas: set[str] = set()
    for artifact in artifacts:
        identity = (
            artifact["name"], artifact["variant"],
            artifact["commit"], artifact["recipe_revision"],
        )
        if identity in identities:
            fail(f"duplicate artifact identity (name, variant, commit, recipe_revision): {identity}")
        identities.add(identity)
        sha = str(artifact["sha256"])
        if sha in shas:
            fail(f"duplicate artifact 'sha256' {sha} within one snapshot")
        shas.add(sha)

    # URL bases: project-hosted release origins/mirrors for mode == "build".
    bases: list[str] = []
    for base in url_bases:
        require_https_url(base, "--url-base", "url base")
        base = base.rstrip("/")
        if base not in bases:
            bases.append(base)
    if any(a["mode"] == "build" for a in artifacts) and not bases:
        fail("at least one --url-base is required for mode == 'build' artifacts")

    revoked: list[str] = []
    for item in revokes:
        require_hex64(item, "--revoke", "revoked digest")
        if item not in revoked:
            revoked.append(item)
    revoked.sort()

    snapshot_artifacts = []
    for artifact in sorted(artifacts, key=lambda a: (a["name"], a["variant"],
                                                      str(a["upstream_version"]),
                                                      int(a["recipe_revision"]))):
        if artifact["mode"] == "build":
            filename = str(artifact["archive_filename"])
            urls = [f"{base}/{filename}" for base in bases]
            if len(set(urls)) != len(urls):
                fail("duplicate URL constructed for an artifact")
        else:
            # Prebuilt-first: preserve the verified upstream URLs verbatim.
            urls = list(artifact["urls"])

        provenance: dict[str, object] = {
            "recipe_sha256": artifact["provenance"]["recipe_sha256"],
        }
        if artifact["mode"] == "build":
            provenance["sbom_sha256"] = artifact["provenance"]["sbom_sha256"]
            provenance["flake_lock_sha256"] = artifact["provenance"]["flake_lock_sha256"]
        elif artifact["provenance"].get("sbom_sha256") is not None:
            provenance["sbom_sha256"] = artifact["provenance"]["sbom_sha256"]
        if "attestation_url" in artifact["provenance"]:
            provenance["attestation_url"] = artifact["provenance"]["attestation_url"]

        entry = {
            "name": artifact["name"],
            "variant": artifact["variant"],
            "upstream_version": artifact["upstream_version"],
            "commit": artifact["commit"],
            "recipe_revision": artifact["recipe_revision"],
            "mode": artifact["mode"],
            "adapter": artifact["adapter"],
            "adapter_version": artifact["adapter_version"],
            "executable": artifact["executable"],
            "os": artifact["os"],
            "arch": artifact["arch"],
            "backend": artifact["backend"],
            "linkage": artifact["linkage"],
            "cpu_features": artifact["cpu_features"],
            "formats": artifact["formats"],
            # Omitted or explicit null = compatibility UNKNOWN; never [].
            "supported_architectures": artifact.get("supported_architectures"),
            "features": artifact["features"],
            "archive_format": artifact["archive_format"],
            "executable_path": artifact["executable_path"],
            "sha256": artifact["sha256"],
            "size": artifact["size"],
            "executable_sha256": artifact["executable_sha256"],
            "urls": urls,
            "provenance": provenance,
        }
        if "glibc_min" in artifact:
            entry["glibc_min"] = artifact["glibc_min"]
        for key in ("cuda", "vulkan", "sycl", "rocm"):
            if key in artifact:
                entry[key] = artifact[key]
        if artifact.get("companions"):
            entry["companions"] = [
                {
                    "urls": list(c["urls"]),
                    "sha256": c["sha256"],
                    "size": c["size"],
                    "archive_format": c["archive_format"],
                }
                for c in artifact["companions"]
            ]
        snapshot_artifacts.append(entry)

    return {
        "schema": 1,
        "channel": channel,
        "snapshot": snapshot_number,
        "published_at": None,  # filled by caller with the resolved timestamp
        "expires": None,
        "revoked_sha256": revoked,
        "artifacts": snapshot_artifacts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="snapshot.py",
        description=(
            "Assemble a canonical Registry Schema v1 channel snapshot from 0H "
            "candidate artifacts, optionally sign it (isolated Minisign key) and "
            "validate it with the frozen 0B validator."
        ),
    )
    parser.add_argument("artifacts", nargs="+", help="0H .artifact.json files")
    parser.add_argument("--channel", required=True, choices=CHANNEL_VALUES)
    parser.add_argument("--snapshot", required=True, type=int,
                        help="monotonic per-channel snapshot number (>= 1)")
    parser.add_argument("--out", required=True, help="snapshot JSON output path")
    parser.add_argument("--url-base", action="append", default=[],
                        help="HTTPS base URL for build-mode archives (repeatable: origin + mirrors)")
    parser.add_argument("--ttl-days", type=int, default=30,
                        help="snapshot validity window in days (default: 30)")
    parser.add_argument("--revoke", action="append", default=[],
                        help="SHA-256 digest to list in revoked_sha256 (repeatable)")
    parser.add_argument("--secret-key", help="Minisign secret key file (signing; release jobs only)")
    parser.add_argument("--pubkey", action="append", default=[],
                        help="trusted Minisign public key (repeatable; validate after writing)")
    parser.add_argument("--state", help="prior-state JSON for monotonic snapshot validation")
    parser.add_argument("--now", help="RFC 3339 UTC timestamp override (deterministic tests)")
    parser.add_argument("--publish-status", default=str(DEFAULT_PUBLISH_STATUS),
                        help="publish/hold registry (default: docs/licensing/publish-status.json)")
    args = parser.parse_args(argv)

    if args.now is not None and not RE_RFC3339_UTC.match(args.now):
        print("error: --now must be an RFC 3339 UTC timestamp (YYYY-MM-DDTHH:MM:SSZ)",
              file=sys.stderr)
        return 1
    if args.pubkey and not args.secret_key:
        print("error: --pubkey validation requires a signature; pass --secret-key too",
              file=sys.stderr)
        return 1

    if args.now is not None:
        now = datetime.strptime(args.now, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    else:
        now = datetime.now(timezone.utc)
    published_at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    expires = (now + timedelta(days=args.ttl_days)).strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        snapshot = assemble(
            [Path(p) for p in args.artifacts],
            args.channel, args.snapshot, Path(args.out),
            args.url_base, args.ttl_days, args.revoke,
            Path(args.publish_status),
        )
        snapshot["published_at"] = published_at
        snapshot["expires"] = expires

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sig_path = out_path.with_name(out_path.name + ".minisig")
        data = canonical_bytes(snapshot)
        tmp_out = out_path.with_name(out_path.name + ".tmp")
        tmp_sig = sig_path.with_name(sig_path.name + ".tmp")
        signed = False
        try:
            with tmp_out.open("wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            if args.secret_key:
                minisign_sign(Path(args.secret_key), tmp_out, tmp_sig)
                signed = True
                print(f"snapshot: signed {out_path} -> {sig_path}", file=sys.stderr)
            if args.pubkey:
                val_sig = tmp_sig if signed else sig_path
                summary = validate_snapshot(
                    tmp_out,
                    val_sig,
                    [Path(p) for p in args.pubkey],
                    args.channel,
                    args.now,
                    Path(args.state) if args.state else None,
                )
                sys.stdout.write(summary)
                print("snapshot: validated with validate-registry.py (exit 0)", file=sys.stderr)
            tmp_out.replace(out_path)
            if signed:
                tmp_sig.replace(sig_path)
        except Exception:
            tmp_out.unlink(missing_ok=True)
            tmp_sig.unlink(missing_ok=True)
            raise

        snapshot_sha = hashlib.sha256(data).hexdigest()
        print(
            f"snapshot: channel={args.channel} snapshot={args.snapshot} "
            f"artifacts={len(snapshot['artifacts'])} sha256={snapshot_sha} "
            f"published_at={published_at} expires={expires} signed={signed}",
            file=sys.stderr,
        )
    except SnapshotError as exc:
        print(f"snapshot: ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())