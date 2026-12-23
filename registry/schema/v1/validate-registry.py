#!/usr/bin/env python3
"""Registry Schema v1 validator — frozen trust contract for llm-manager
signed channel snapshots.

Workstream 0B. See docs/contracts/registry-schema.md for the full frozen
contract this validator implements (and registry/schema/v1/schema.json for
the declarative JSON Schema encoding).

Usage:
    validate-registry.py --index <snapshot.json> --sig <snapshot.json.minisig> \
        --pubkey <trusted.pub> [--pubkey <rotation.pub> ...] \
        [--channel stable|experimental] [--state <prior-state.json>] \
        [--now <RFC3339 UTC>]

The tool implements the exact trust & verification sequence of
ARCHITECTURE.md §6 and docs/contracts/registry-schema.md §8:

  1. Enforce the size bound (<= 4 MiB index, <= 4 KiB signature file)
     BEFORE reading unbounded data.
  2. Verify the detached Minisign (Ed25519) signature over the exact raw
     snapshot bytes against at least one trusted public key BEFORE parsing
     the JSON or inspecting any URL/digest. Multiple --pubkey flags are
     tried (overlapping key rotation); any single success authorizes.
  3. Parse the JSON strictly: duplicate object keys, non-finite numbers,
     unknown fields, wrong types and unknown schema versions are rejected.
  4. Validate all schema and cross-field compatibility rules.
  5. Enforce expiry (now < expires) for authorizing new installations.
  6. Enforce monotonic snapshot and equivocation rules against the
     persisted channel history (--state): reject rollback
     (snapshot < last_snapshot); at snapshot == last_snapshot require
     identical raw bytes (same SHA-256).
  7. Enforce revocations: union the persisted known revocations with the
     snapshot's revoked_sha256 and filter every artifact whose sha256 OR
     executable_sha256 is revoked before selection/installation/rollback/
     launch.

On success a canonical verified summary JSON document is printed to stdout
and the exit code is 0. On failure one or more ``error: [<CODE>] <message>``
lines are printed to stderr and the exit code is 1.

The validator is stdlib-only Python 3.11+. It shells out to the ``minisign``
binary via subprocess.run() with an explicit argv list (never shell=True)
and performs no network I/O and no filesystem writes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1

# Hard size bounds, enforced before any unbounded read (ARCHITECTURE.md §6:
# "Verify a detached signature over the exact bounded index bytes").
MAX_INDEX_BYTES = 4 * 1024 * 1024  # 4 MiB
MAX_SIG_BYTES = 4 * 1024  # 4 KiB

# --------------------------------------------------------------------------
# Patterns (identical domains to recipe schema v1 where shared)
# --------------------------------------------------------------------------

RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
RE_COMMIT = re.compile(r"^[0-9a-f]{40}$")
RE_RFC3339_UTC = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
RE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
RE_VARIANT = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
RE_CPU_FEATURE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")
RE_FORMAT = re.compile(r"^[a-z0-9][a-z0-9._+-]*$")
RE_FEATURE_SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
RE_MODEL_ARCH = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
RE_GLIBC = re.compile(r"^[0-9]+\.[0-9]+$")
RE_SM_TARGET = re.compile(r"^[0-9]+[a-z]?$")
RE_EXECUTABLE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
RE_ADAPTER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

CHANNEL_VALUES = ("stable", "experimental")
MODE_VALUES = ("build", "prebuilt")
# "prebuilt-upstream" (owner-approved Option 1 amendment, ARCHITECTURE.md
# §5) classifies a verified official upstream Linux release binary: only
# valid with mode == "prebuilt" and requires glibc_min. "external" is
# rejected: external binaries are an import-side classification.
LINKAGE_VALUES = ("fully-static", "driver-dependent", "prebuilt-upstream", "managed-python")
GLIBC_REQUIRED_LINKAGES = ("driver-dependent", "prebuilt-upstream", "managed-python")
OS_VALUES = ("linux", "darwin")
BACKEND_VALUES = ("cpu", "cuda", "vulkan", "sycl", "rocm", "metal")
ARCHIVE_FORMAT_VALUES = ("tar.zst", "tar.gz", "tar.xz", "tar", "zip", "raw", "python-lock")
# Companion archives (split upstream runtime bundles, e.g. llama.cpp's
# cudart-*.tar.gz) are always real archives — never "raw".
COMPANION_ARCHIVE_FORMAT_VALUES = ("tar.gz", "tar.zst", "tar.xz", "tar", "zip")
SYCL_LOADER_VALUES = ("linked",)
LOADER_DISCOVERY_VALUES = ("volk", "linked")

TOP_KEYS = {"schema", "channel", "snapshot", "published_at", "expires",
            "revoked_sha256", "artifacts"}
ARTIFACT_KEYS = {
    "name", "variant", "upstream_version", "commit", "recipe_revision",
    "mode", "adapter", "adapter_version", "executable",
    "os", "arch", "backend", "linkage", "cpu_features", "formats",
    "supported_architectures", "features",
    "glibc_min", "cuda", "vulkan", "sycl", "rocm",
    "archive_format", "executable_path", "sha256", "size",
    "executable_sha256", "urls", "companions", "provenance",
}
# Conditional keys (glibc_min/cuda/vulkan/sycl/rocm/companions) and the
# nullable supported_architectures are NOT unconditionally required; their
# presence rules are checked per backend/linkage/mode below.
ARTIFACT_REQUIRED_KEYS = ARTIFACT_KEYS - {
    "supported_architectures", "glibc_min", "cuda", "vulkan", "sycl",
    "rocm", "companions",
}
CUDA_KEYS = {"toolkit_version", "min_driver_version", "sm_targets", "ptx_targets"}
VULKAN_KEYS = {"min_api_version", "loader_discovery"}
SYCL_KEYS = {"runtime_version", "loader_discovery"}
ROCM_KEYS = {"runtime_version", "gfx_targets"}
COMPANION_KEYS = {"urls", "sha256", "size", "archive_format"}
PROVENANCE_KEYS = {"recipe_sha256", "flake_lock_sha256", "sbom_sha256",
                   "attestation_url"}
STATE_TOP_KEYS = {"schema", "channels"}
STATE_CHANNEL_KEYS = {"last_snapshot", "last_sha256", "known_revoked_sha256"}

USAGE = """usage: validate-registry.py --index <snapshot.json> --sig <snapshot.json.minisig>
                            --pubkey <trusted.pub> [--pubkey <rotation.pub> ...]
                            [--channel stable|experimental]
                            [--state <prior-state.json>]
                            [--now <RFC3339 UTC>]

Verify a signed Registry Schema v1 channel snapshot (Minisign Ed25519
detached signature) and print the canonical verified summary JSON to
stdout. Exit code 0 on success, 1 on any failure.
"""


# --------------------------------------------------------------------------
# Error reporting
# --------------------------------------------------------------------------


class ValidatorError(Exception):
    """Fatal error with a trust-sequence error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def fail(errors: list[str], message: str) -> None:
    errors.append(message)


def check_unknown_keys(
    table: dict, allowed: set[str], where: str, errors: list[str]
) -> None:
    for key in table:
        if key not in allowed:
            fail(errors, f"{where}: unknown key '{key}'")


def check_missing_keys(
    table: dict, required: set[str], where: str, errors: list[str]
) -> None:
    for key in sorted(required):
        if key not in table:
            fail(errors, f"{where}: missing required key '{key}'")


def require_str(table: dict, key: str, where: str, errors: list[str]):
    if key not in table:
        fail(errors, f"{where}: missing required key '{key}'")
        return None
    value = table[key]
    if not isinstance(value, str):
        fail(errors, f"{where}: '{key}' must be a string")
        return None
    return value


def require_nonempty_str(table: dict, key: str, where: str, errors: list[str]):
    value = require_str(table, key, where, errors)
    if value is not None and value.strip() == "":
        fail(errors, f"{where}: '{key}' must be a non-empty string")
        return None
    return value


def require_int(table: dict, key: str, where: str, errors: list[str], minimum: int):
    if key not in table:
        fail(errors, f"{where}: missing required key '{key}'")
        return None
    value = table[key]
    # type() excludes bool, which is an int subclass in Python.
    if type(value) is not int:
        fail(errors, f"{where}: '{key}' must be an integer")
        return None
    if value < minimum:
        fail(errors, f"{where}: '{key}' must be >= {minimum}")
        return None
    return value


def require_hex_digest(table: dict, key: str, where: str, errors: list[str]):
    value = require_str(table, key, where, errors)
    if value is not None and not RE_SHA256.match(value):
        fail(
            errors,
            f"{where}: '{key}' must be a 64-character lowercase hex "
            f"SHA-256 digest, got '{value}'",
        )
        return None
    return value


def check_https_url(value: str, where: str, key: str, errors: list[str]) -> bool:
    ok = True
    if not isinstance(value, str):
        fail(errors, f"{where}: '{key}' must be a string")
        return False
    if not value.startswith("https://") or len(value) <= len("https://"):
        fail(errors, f"{where}: '{key}' must be an https:// URL: '{value}'")
        ok = False
    if any(ch.isspace() for ch in value):
        fail(errors, f"{where}: '{key}' must not contain whitespace: '{value}'")
        ok = False
    return ok


def check_str_list(
    table: dict,
    key: str,
    where: str,
    errors: list[str],
    *,
    nonempty: bool,
    pattern: re.Pattern[str] | None = None,
    dedupe: bool = False,
):
    """Validate an array-of-strings field; return the list or None."""
    if key not in table:
        fail(errors, f"{where}: missing required key '{key}'")
        return None
    value = table[key]
    if not isinstance(value, list):
        fail(errors, f"{where}: '{key}' must be an array of strings")
        return None
    if nonempty and len(value) == 0:
        fail(errors, f"{where}: '{key}' must be a non-empty array")
        return None
    result: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        if not isinstance(item, str):
            fail(errors, f"{where}: '{key}[{index}]' must be a string")
            continue
        if item.strip() == "":
            fail(errors, f"{where}: '{key}[{index}]' must be a non-empty string")
            continue
        if pattern is not None and not pattern.match(item):
            fail(
                errors,
                f"{where}: '{key}[{index}]' has an invalid format: '{item}'",
            )
            continue
        if dedupe:
            if item in seen:
                fail(errors, f"{where}: '{key}' contains duplicate entry '{item}'")
                continue
            seen.add(item)
        result.append(item)
    if nonempty and len(result) == 0:
        fail(errors, f"{where}: '{key}' must be a non-empty array")
        return None
    return result


def check_rel_path(value: str, where: str, key: str, errors: list[str]) -> bool:
    """Validate a relative path inside a snapshot (no traversal/absolute)."""
    ok = True
    if value == "":
        fail(errors, f"{where}: '{key}' must be a non-empty string")
        return False
    if value.startswith("/"):
        fail(errors, f"{where}: '{key}' must be a relative path, got absolute '{value}'")
        ok = False
    if "\\" in value:
        fail(errors, f"{where}: '{key}' must not contain backslashes: '{value}'")
        ok = False
    if any(ch.isspace() or ch == "\x00" for ch in value):
        fail(errors, f"{where}: '{key}' must not contain whitespace or NUL: '{value}'")
        ok = False
    parts = value.split("/")
    if any(part == ".." for part in parts):
        fail(errors, f"{where}: '{key}' must not contain path traversal: '{value}'")
        ok = False
    if any(part == "" for part in parts):
        fail(errors, f"{where}: '{key}' has an empty path component: '{value}'")
        ok = False
    if parts[0] == ".":
        fail(errors, f"{where}: '{key}' must not start with './': '{value}'")
        ok = False
    return ok


def parse_rfc3339_utc(value: str) -> datetime:
    """Parse a strict RFC 3339 UTC timestamp; raise ValueError when invalid."""
    if not RE_RFC3339_UTC.match(value):
        raise ValueError(f"not an RFC 3339 UTC timestamp: '{value}'")
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


# --------------------------------------------------------------------------
# Strict JSON parsing (duplicate keys and non-finite numbers rejected)
# --------------------------------------------------------------------------


def _reject_constant(name: str):
    raise ValueError(f"non-finite JSON number '{name}' is not allowed")


def _object_pairs_hook(pairs: list[tuple[str, object]]) -> dict:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for key, _ in pairs:
        if key in seen:
            duplicates.add(key)
        seen.add(key)
    if duplicates:
        raise ValueError(
            "duplicate JSON object key(s): "
            + ", ".join(repr(k) for k in sorted(duplicates))
        )
    return dict(pairs)


def strict_json_loads(data: bytes, where: str):
    """Parse JSON strictly; raise ValueError with a clear message."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{where}: not valid UTF-8: {exc}") from exc
    try:
        return json.loads(
            text, object_pairs_hook=_object_pairs_hook, parse_constant=_reject_constant
        )
    except ValueError as exc:
        raise ValueError(f"{where}: invalid JSON: {exc}") from exc


# --------------------------------------------------------------------------
# Snapshot schema validation (step 4 of the trust sequence)
# --------------------------------------------------------------------------


def validate_timestamp(table: dict, key: str, where: str, errors: list[str]):
    value = require_nonempty_str(table, key, where, errors)
    if value is None:
        return None
    try:
        return parse_rfc3339_utc(value)
    except ValueError:
        fail(
            errors,
            f"{where}: '{key}' must be an RFC 3339 UTC timestamp "
            f"(YYYY-MM-DDTHH:MM:SSZ), got '{value}'",
        )
        return None


def validate_cuda(cuda: object, where: str, errors: list[str]):
    where = f"{where}: cuda"
    if not isinstance(cuda, dict):
        fail(errors, f"{where}: must be an object")
        return None
    check_unknown_keys(cuda, CUDA_KEYS, where, errors)
    toolkit = require_nonempty_str(cuda, "toolkit_version", where, errors)
    min_driver = require_nonempty_str(cuda, "min_driver_version", where, errors)
    sm_targets = check_str_list(
        cuda, "sm_targets", where, errors, nonempty=True,
        pattern=RE_SM_TARGET, dedupe=True,
    )
    ptx_targets = check_str_list(
        cuda, "ptx_targets", where, errors, nonempty=False,
        pattern=RE_SM_TARGET, dedupe=True,
    )
    if toolkit is None or min_driver is None or sm_targets is None:
        return None
    return {
        "toolkit_version": toolkit,
        "min_driver_version": min_driver,
        "sm_targets": sm_targets,
        "ptx_targets": ptx_targets if ptx_targets is not None else [],
    }


def validate_vulkan(vulkan: object, where: str, errors: list[str]):
    where = f"{where}: vulkan"
    if not isinstance(vulkan, dict):
        fail(errors, f"{where}: must be an object")
        return None
    check_unknown_keys(vulkan, VULKAN_KEYS, where, errors)
    min_api = require_nonempty_str(vulkan, "min_api_version", where, errors)
    discovery = require_nonempty_str(vulkan, "loader_discovery", where, errors)
    if discovery is not None and discovery not in LOADER_DISCOVERY_VALUES:
        fail(
            errors,
            f"{where}: 'loader_discovery' must be one of "
            f"{', '.join(repr(v) for v in LOADER_DISCOVERY_VALUES)}, "
            f"got '{discovery}'",
        )
        discovery = None
    if min_api is None or discovery is None:
        return None
    return {"min_api_version": min_api, "loader_discovery": discovery}


def validate_sycl(sycl: object, where: str, errors: list[str]):
    where = f"{where}: sycl"
    if not isinstance(sycl, dict):
        fail(errors, f"{where}: must be an object")
        return None
    check_unknown_keys(sycl, SYCL_KEYS, where, errors)
    runtime_version = require_nonempty_str(sycl, "runtime_version", where, errors)
    discovery = require_nonempty_str(sycl, "loader_discovery", where, errors)
    if discovery is not None and discovery not in SYCL_LOADER_VALUES:
        fail(
            errors,
            f"{where}: 'loader_discovery' must be one of "
            f"{', '.join(repr(v) for v in SYCL_LOADER_VALUES)}, "
            f"got '{discovery}'",
        )
        discovery = None
    if runtime_version is None or discovery is None:
        return None
    return {"runtime_version": runtime_version, "loader_discovery": discovery}


def validate_rocm(rocm: object, where: str, errors: list[str]):
    where = f"{where}: rocm"
    if not isinstance(rocm, dict):
        fail(errors, f"{where}: must be an object")
        return None
    check_unknown_keys(rocm, ROCM_KEYS, where, errors)
    runtime_version = require_nonempty_str(rocm, "runtime_version", where, errors)
    if runtime_version is None:
        return None
    result = {"runtime_version": runtime_version}
    if "gfx_targets" in rocm:
        result["gfx_targets"] = check_str_list(
            rocm, "gfx_targets", where, errors, nonempty=True,
            pattern=re.compile(r"^gfx[0-9a-f]+$"), dedupe=True
        )
    return result


def validate_provenance(provenance: object, mode, where: str, errors: list[str]):
    where = f"{where}: provenance"
    if not isinstance(provenance, dict):
        fail(errors, f"{where}: must be an object")
        return None
    check_unknown_keys(provenance, PROVENANCE_KEYS, where, errors)
    # recipe_sha256: REQUIRED in both modes (canonical merged recipe JSON
    # digest — the stable identity of the recipe behind the artifact).
    check_missing_keys(provenance, {"recipe_sha256"}, where, errors)

    recipe_sha = require_hex_digest(provenance, "recipe_sha256", where, errors)

    # sbom_sha256: REQUIRED for mode == "build" (ARCHITECTURE.md §6:
    # generate and audit the SBOM). OPTIONAL for mode == "prebuilt"
    # (owner-approved Option 1 amendment): omitted or explicit null when
    # the artifact is not re-hosted by this project — the verified upstream
    # binary is consumed directly; a digest may still be recorded when an
    # SBOM auditing the upstream binary is published.
    sbom_sha = None
    if "sbom_sha256" in provenance:
        if not (mode == "prebuilt" and provenance["sbom_sha256"] is None):
            sbom_sha = require_hex_digest(
                provenance, "sbom_sha256", where, errors
            )
    elif mode == "build":
        fail(
            errors,
            f"{where}: mode 'build' requires 'sbom_sha256' (the digest of "
            "the published SPDX/CycloneDX SBOM)",
        )

    # flake_lock_sha256: REQUIRED iff mode == "build" (reproducible Nix
    # build provenance, ARCHITECTURE.md §4); MUST BE ABSENT for
    # mode == "prebuilt" (nothing was compiled by this project).
    has_flake_lock = "flake_lock_sha256" in provenance
    if mode == "build" and not has_flake_lock:
        fail(
            errors,
            f"{where}: mode 'build' requires 'flake_lock_sha256' "
            "(Nix flake input digest for reproducible builds)",
        )
    if mode == "prebuilt" and has_flake_lock:
        fail(
            errors,
            f"{where}: mode 'prebuilt' must NOT specify 'flake_lock_sha256' "
            "(no project build inputs)",
        )
    flake_lock = None
    if has_flake_lock:
        flake_lock = require_hex_digest(
            provenance, "flake_lock_sha256", where, errors
        )

    # attestation_url: OPTIONAL (SLSA-style attestation).
    attestation_url = None
    if "attestation_url" in provenance:
        attestation_url = require_str(provenance, "attestation_url", where, errors)
        if attestation_url is not None and not check_https_url(
            attestation_url, where, "attestation_url", errors
        ):
            attestation_url = None

    if recipe_sha is None:
        return None
    if mode == "build" and sbom_sha is None:
        return None
    if mode == "build" and flake_lock is None:
        return None
    result = {"recipe_sha256": recipe_sha}
    if sbom_sha is not None:
        result["sbom_sha256"] = sbom_sha
    if flake_lock is not None:
        result["flake_lock_sha256"] = flake_lock
    if attestation_url is not None:
        result["attestation_url"] = attestation_url
    return result


def validate_companions(companions: object, where: str, errors: list[str]) -> None:
    """Validate the optional artifact ``companions`` array.

    Each entry pins one split upstream runtime archive:
    ``{ urls, sha256, size, archive_format }``. Companion archives are
    always real archives (never ``"raw"``).
    """
    where = f"{where}: companions"
    if not isinstance(companions, list):
        fail(errors, f"{where}: must be an array of objects")
        return
    for index, comp in enumerate(companions):
        entry_where = f"{where}[{index}]"
        if not isinstance(comp, dict):
            fail(errors, f"{entry_where}: must be an object")
            continue
        check_unknown_keys(comp, COMPANION_KEYS, entry_where, errors)
        check_missing_keys(comp, COMPANION_KEYS, entry_where, errors)

        # urls: non-empty array of unique https:// URLs without whitespace.
        if "urls" in comp:
            raw_urls = comp["urls"]
            if not isinstance(raw_urls, list):
                fail(errors, f"{entry_where}: 'urls' must be an array of strings")
            else:
                comp_urls: list[str] = []
                seen_urls: set[str] = set()
                for url_index, url in enumerate(raw_urls):
                    url_where = f"{entry_where}: urls[{url_index}]"
                    if not isinstance(url, str):
                        fail(errors, f"{url_where} must be a string")
                        continue
                    if (
                        not url.startswith("https://")
                        or len(url) <= len("https://")
                        or any(ch.isspace() for ch in url)
                    ):
                        fail(
                            errors,
                            f"{url_where}: must be an https:// URL without "
                            f"whitespace: '{url}'",
                        )
                        continue
                    if url in seen_urls:
                        fail(
                            errors,
                            f"{entry_where}: 'urls' contains duplicate "
                            f"entry '{url}'",
                        )
                        continue
                    seen_urls.add(url)
                    comp_urls.append(url)
                if len(comp_urls) == 0:
                    fail(
                        errors,
                        f"{entry_where}: 'urls' must be a non-empty array",
                    )

        require_hex_digest(comp, "sha256", entry_where, errors)
        require_int(comp, "size", entry_where, errors, minimum=1)

        archive_format = require_nonempty_str(comp, "archive_format", entry_where, errors)
        if archive_format is not None and archive_format not in COMPANION_ARCHIVE_FORMAT_VALUES:
            fail(
                errors,
                f"{entry_where}: 'archive_format' must be one of "
                f"{', '.join(repr(v) for v in COMPANION_ARCHIVE_FORMAT_VALUES)} "
                f"(a companion is never a raw executable), got '{archive_format}'",
            )


def validate_artifact(artifact: object, index: int, errors: list[str]):
    where = f"artifacts[{index}]"
    if not isinstance(artifact, dict):
        fail(errors, f"{where}: must be an object")
        return None
    check_unknown_keys(artifact, ARTIFACT_KEYS, where, errors)
    check_missing_keys(artifact, ARTIFACT_REQUIRED_KEYS, where, errors)

    name = require_nonempty_str(artifact, "name", where, errors)
    if name is not None and not RE_NAME.match(name):
        fail(errors, f"{where}: 'name' has an invalid format: '{name}'")

    variant = require_nonempty_str(artifact, "variant", where, errors)
    if variant is not None and not RE_VARIANT.match(variant):
        fail(errors, f"{where}: 'variant' has an invalid format: '{variant}'")

    upstream_version = require_nonempty_str(artifact, "upstream_version", where, errors)
    if upstream_version is not None and any(ch.isspace() for ch in upstream_version):
        fail(errors, f"{where}: 'upstream_version' must not contain whitespace")

    commit = require_str(artifact, "commit", where, errors)
    if commit is not None and not RE_COMMIT.match(commit):
        fail(
            errors,
            f"{where}: 'commit' must be a full 40-character lowercase hex "
            f"git commit SHA, got '{commit}'",
        )

    recipe_revision = require_int(artifact, "recipe_revision", where, errors, minimum=1)

    mode = require_nonempty_str(artifact, "mode", where, errors)
    if mode is not None and mode not in MODE_VALUES:
        fail(
            errors,
            f"{where}: 'mode' must be one of "
            f"{', '.join(repr(v) for v in MODE_VALUES)}, got '{mode}'",
        )

    adapter = require_nonempty_str(artifact, "adapter", where, errors)
    if adapter is not None and not RE_ADAPTER.match(adapter):
        fail(errors, f"{where}: 'adapter' has an invalid format: '{adapter}'")

    adapter_version = require_int(artifact, "adapter_version", where, errors, minimum=1)

    executable = require_nonempty_str(artifact, "executable", where, errors)
    if executable is not None:
        if "/" in executable or not RE_EXECUTABLE.match(executable):
            fail(
                errors,
                f"{where}: 'executable' must be a plain file name inside the "
                f"package, got '{executable}'",
            )

    os_value = require_nonempty_str(artifact, "os", where, errors)
    if os_value is not None and os_value not in OS_VALUES:
        fail(
            errors,
            f"{where}: 'os' must be one of "
            f"{', '.join(repr(v) for v in OS_VALUES)} in schema v1, got '{os_value}'",
        )

    arch = require_nonempty_str(artifact, "arch", where, errors)
    if arch is not None and arch not in ("x86_64", "aarch64"):
        fail(
            errors,
            f"{where}: 'arch' must be one of 'x86_64', 'aarch64', got '{arch}'",
        )

    backend = require_nonempty_str(artifact, "backend", where, errors)
    if backend is not None and backend not in BACKEND_VALUES:
        fail(
            errors,
            f"{where}: 'backend' must be one of "
            f"{', '.join(repr(v) for v in BACKEND_VALUES)}, got '{backend}'",
        )
    if backend == "metal" and os_value is not None and os_value != "darwin":
        fail(
            errors,
            f"{where}: backend 'metal' requires os 'darwin', got '{os_value}'",
        )

    linkage = require_nonempty_str(artifact, "linkage", where, errors)
    if backend in ("sycl", "rocm") and (
        os_value != "linux" or arch != "x86_64" or not (
            linkage in ("prebuilt-upstream", "managed-python") or (backend == "rocm" and linkage == "driver-dependent")
        )
    ):
        fail(errors, f"{where}: native {backend} requires Linux x86_64 and supported GPU linkage")
    if linkage is not None and linkage not in LINKAGE_VALUES:
        if linkage == "external":
            fail(
                errors,
                f"{where}: linkage 'external' is not an official package "
                "linkage; published artifacts must declare 'fully-static', "
                "'driver-dependent' or 'prebuilt-upstream' "
                "(ARCHITECTURE.md §5: an external binary cannot be "
                "relabeled as an official package)",
            )
        else:
            fail(
                errors,
                f"{where}: 'linkage' must be one of "
                f"{', '.join(repr(v) for v in LINKAGE_VALUES)}, got '{linkage}'",
            )

    # Owner-approved Option 1 amendment (ARCHITECTURE.md §5): the
    # "prebuilt-upstream" class classifies a verified official upstream
    # Linux release binary and is only valid with mode == "prebuilt".
    if linkage == "prebuilt-upstream" and mode in MODE_VALUES and mode != "prebuilt":
        fail(
            errors,
            f"{where}: linkage 'prebuilt-upstream' is only valid with "
            "mode = \"prebuilt\" (it classifies a verified official "
            "upstream release binary; mode = \"build\" artifacts must be "
            "'fully-static' or 'driver-dependent')",
        )

    cpu_features = check_str_list(
        artifact, "cpu_features", where, errors,
        nonempty=False, pattern=RE_CPU_FEATURE, dedupe=True,
    )

    formats = check_str_list(
        artifact, "formats", where, errors, nonempty=True, pattern=RE_FORMAT, dedupe=True
    )

    # supported_architectures: OPTIONAL/nullable. Omitted or explicit null =
    # compatibility UNKNOWN; an empty array = tested, nothing verified. The
    # distinction must be preserved (never conflate absent/null with []).
    supported_architectures: list[str] | None = None
    supported_architectures_error = False
    if "supported_architectures" in artifact:
        value = artifact["supported_architectures"]
        if value is None:
            # Explicit null: compatibility UNKNOWN. Valid.
            pass
        elif not isinstance(value, list):
            fail(errors, f"{where}: 'supported_architectures' must be an array or null")
            supported_architectures_error = True
        else:
            supported_architectures = []
            seen: set[str] = set()
            for item_index, item in enumerate(value):
                item_where = f"{where}: supported_architectures[{item_index}]"
                if not isinstance(item, str):
                    fail(errors, f"{item_where}: must be a string")
                    supported_architectures_error = True
                    break
                if not RE_MODEL_ARCH.match(item):
                    fail(
                        errors,
                        f"{item_where}: has an invalid format: '{item}'",
                    )
                    supported_architectures_error = True
                    break
                if item in seen:
                    fail(
                        errors,
                        f"{where}: 'supported_architectures' contains "
                        f"duplicate entry '{item}'",
                    )
                    supported_architectures_error = True
                    break
                seen.add(item)
                supported_architectures.append(item)

    features = check_str_list(
        artifact, "features", where, errors,
        nonempty=False, pattern=RE_FEATURE_SLUG, dedupe=True,
    )

    # glibc_min: REQUIRED on Linux iff linkage is "driver-dependent" or
    # "prebuilt-upstream" (both run against the host glibc runtime);
    # MUST BE ABSENT on Darwin or when linkage == "fully-static".
    requires_glibc = os_value == "linux" and linkage in GLIBC_REQUIRED_LINKAGES
    if "glibc_min" in artifact:
        if os_value == "darwin":
            fail(
                errors,
                f"{where}: 'glibc_min' must be omitted for os 'darwin' "
                "(glibc is Linux-only)",
            )
        elif linkage not in GLIBC_REQUIRED_LINKAGES:
            fail(
                errors,
                f"{where}: 'glibc_min' must be omitted for linkage "
                f"'{linkage}' (required only for 'driver-dependent' and "
                "'prebuilt-upstream')",
            )
        else:
            glibc = require_str(artifact, "glibc_min", where, errors)
            if glibc is not None and not RE_GLIBC.match(glibc):
                fail(
                    errors,
                    f"{where}: 'glibc_min' must look like \"<major>.<minor>\" "
                    f"(e.g. \"2.28\"), got '{glibc}'",
                )
    elif requires_glibc:
        fail(
            errors,
            f"{where}: linkage '{linkage}' on linux requires 'glibc_min' "
            "(the minimum host glibc symbol version requirement)",
        )

    # cuda: REQUIRED iff backend == "cuda"; MUST BE ABSENT otherwise.
    if "cuda" in artifact:
        if backend != "cuda":
            fail(
                errors,
                f"{where}: 'cuda' must be omitted unless backend == \"cuda\" "
                f"(backend is '{backend}')",
            )
        else:
            validate_cuda(artifact["cuda"], where, errors)
    elif backend == "cuda":
        fail(
            errors,
            f"{where}: backend 'cuda' requires a 'cuda' object "
            "{ toolkit_version, min_driver_version, sm_targets, ptx_targets }",
        )

    # vulkan: REQUIRED iff backend == "vulkan"; MUST BE ABSENT otherwise.
    if "vulkan" in artifact:
        if backend != "vulkan":
            fail(
                errors,
                f"{where}: 'vulkan' must be omitted unless backend == \"vulkan\" "
                f"(backend is '{backend}')",
            )
        else:
            validate_vulkan(artifact["vulkan"], where, errors)
    elif backend == "vulkan":
        fail(
            errors,
            f"{where}: backend 'vulkan' requires a 'vulkan' object "
            "{ min_api_version, loader_discovery }",
        )

    # sycl: REQUIRED iff backend == "sycl"; MUST BE ABSENT otherwise.
    if "sycl" in artifact:
        if backend != "sycl":
            fail(
                errors,
                f"{where}: 'sycl' must be omitted unless backend == \"sycl\" "
                f"(backend is '{backend}')",
            )
        else:
            validate_sycl(artifact["sycl"], where, errors)
    elif backend == "sycl":
        fail(
            errors,
            f"{where}: backend 'sycl' requires a 'sycl' object "
            "{ runtime_version, loader_discovery }",
        )

    # rocm: REQUIRED iff backend == "rocm"; MUST BE ABSENT otherwise.
    if "rocm" in artifact:
        if backend != "rocm":
            fail(
                errors,
                f"{where}: 'rocm' must be omitted unless backend == \"rocm\" "
                f"(backend is '{backend}')",
            )
        else:
            validate_rocm(artifact["rocm"], where, errors)
    elif backend == "rocm":
        fail(
            errors,
            f"{where}: backend 'rocm' requires a 'rocm' object "
            "{ runtime_version }",
        )

    archive_format = require_nonempty_str(artifact, "archive_format", where, errors)
    if linkage == "managed-python" or archive_format == "python-lock":
        comps = artifact.get("companions")
        linux = os_value == "linux" and (backend in ("cpu", "cuda") or
                                         (arch == "x86_64" and backend in ("rocm", "sycl")))
        mac = os_value == "darwin" and arch == "aarch64" and backend in ("metal", "cpu")
        if (not (linux or mac) or linkage != "managed-python" or archive_format != "python-lock"
                or artifact.get("mode") != "prebuilt" or artifact.get("name") != "vllm"
                or artifact.get("adapter") != "vllm" or artifact.get("adapter_version") != 1
                or artifact.get("formats") != ["safetensors"] or artifact.get("executable") != "uv"
                or type(artifact.get("size")) is not int or artifact["size"] > 4 * 1024 * 1024
                or not isinstance(comps, list) or len(comps) != (3 if backend == "rocm" else 2)
                or any(not isinstance(c, dict) or c.get("archive_format") != "tar.gz" for c in comps)
                or len({str(c.get("sha256")) for c in comps} | {str(artifact.get("sha256"))}) != len(comps) + 1):
            fail(errors, f"{where}: invalid managed Python artifact")
    if archive_format is not None and archive_format not in ARCHIVE_FORMAT_VALUES:
        fail(
            errors,
            f"{where}: 'archive_format' must be one of "
            f"{', '.join(repr(v) for v in ARCHIVE_FORMAT_VALUES)}, "
            f"got '{archive_format}'",
        )

    executable_path = require_nonempty_str(artifact, "executable_path", where, errors)
    if executable_path is not None:
        check_rel_path(executable_path, where, "executable_path", errors)
        if (
            archive_format == "raw"
            and executable is not None
            and executable_path != executable
        ):
            fail(
                errors,
                f"{where}: with archive_format 'raw', 'executable_path' must "
                f"equal 'executable' '{executable}', got '{executable_path}'",
            )

    sha256 = require_hex_digest(artifact, "sha256", where, errors)
    size = require_int(artifact, "size", where, errors, minimum=1)
    executable_sha256 = require_hex_digest(
        artifact, "executable_sha256", where, errors
    )

    # urls: non-empty array of unique https:// URLs. mode == "prebuilt":
    # upstream release assets (optional mirror allowed); mode == "build":
    # project-hosted release archives/mirrors (ARCHITECTURE.md §6).
    urls = None
    if "urls" not in artifact:
        fail(errors, f"{where}: missing required key 'urls'")
    else:
        raw_urls = artifact["urls"]
        if not isinstance(raw_urls, list):
            fail(errors, f"{where}: 'urls' must be an array of strings")
        else:
            urls = []
            seen_urls: set[str] = set()
            for url_index, url in enumerate(raw_urls):
                entry_where = f"{where}: urls[{url_index}]"
                if not isinstance(url, str):
                    fail(errors, f"{entry_where} must be a string")
                    continue
                if (
                    not url.startswith("https://")
                    or len(url) <= len("https://")
                    or any(ch.isspace() for ch in url)
                ):
                    fail(
                        errors,
                        f"{entry_where}: must be an https:// URL without "
                        f"whitespace: '{url}'",
                    )
                    continue
                if url in seen_urls:
                    fail(errors, f"{where}: 'urls' contains duplicate entry '{url}'")
                    continue
                seen_urls.add(url)
                urls.append(url)
            if len(urls) == 0:
                fail(errors, f"{where}: 'urls' must be a non-empty array")
                urls = None

    provenance = validate_provenance(
        artifact.get("provenance"), mode, where, errors
    )

    # companions: OPTIONAL, only valid when mode == "prebuilt"
    # (owner-approved Option 1 amendment, ARCHITECTURE.md §4): split
    # upstream runtime archives (e.g. llama.cpp's cudart-*.tar.gz bundles)
    # extracted into the SAME immutable install directory as the main asset.
    if "companions" in artifact:
        if mode in MODE_VALUES and mode != "prebuilt":
            fail(
                errors,
                f"{where}: 'companions' is only valid when mode == "
                "\"prebuilt\" (split upstream runtime archives; mode "
                "\"build\" artifacts are packaged by this project)",
            )
        else:
            validate_companions(artifact["companions"], where, errors)

    if None in (
        name, variant, upstream_version, commit, recipe_revision, mode,
        adapter, adapter_version, executable, os_value, arch, backend,
        linkage, formats, archive_format, executable_path, sha256, size,
        executable_sha256,
    ):
        return None
    if cpu_features is None or features is None or urls is None:
        return None
    if supported_architectures_error:
        return None
    if provenance is None:
        return None
    return True


def validate_snapshot(doc: object) -> list[str]:
    """Validate a parsed snapshot document; return all violation messages."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        fail(errors, "top level must be a JSON object")
        return errors

    check_unknown_keys(doc, TOP_KEYS, "snapshot", errors)
    check_missing_keys(doc, TOP_KEYS, "snapshot", errors)
    if errors:
        return errors

    # schema: exactly the integer 1 (bools/floats/unknown versions rejected).
    schema = doc["schema"]
    if type(schema) is not int:
        fail(errors, "snapshot: 'schema' must be an integer")
    elif schema != SCHEMA_VERSION:
        fail(
            errors,
            f"snapshot: unsupported schema version {schema} "
            f"(expected {SCHEMA_VERSION})",
        )

    channel = doc["channel"]
    if not isinstance(channel, str) or channel not in CHANNEL_VALUES:
        fail(
            errors,
            f"snapshot: 'channel' must be one of "
            f"{', '.join(repr(v) for v in CHANNEL_VALUES)}, got {channel!r}",
        )

    if type(doc["snapshot"]) is not int:
        fail(errors, "snapshot: 'snapshot' must be an integer")
    elif doc["snapshot"] < 1:
        fail(errors, "snapshot: 'snapshot' must be >= 1")

    published_at = validate_timestamp(doc, "published_at", "snapshot", errors)
    expires = validate_timestamp(doc, "expires", "snapshot", errors)
    if (
        published_at is not None
        and expires is not None
        and expires <= published_at
    ):
        fail(
            errors,
            "snapshot: 'expires' must be strictly after 'published_at' "
            f"(published_at={doc['published_at']}, expires={doc['expires']})",
        )

    # revoked_sha256: unique 64-hex digests.
    revoked = None
    if "revoked_sha256" in doc:
        raw_revoked = doc["revoked_sha256"]
        if not isinstance(raw_revoked, list):
            fail(errors, "snapshot: 'revoked_sha256' must be an array of digests")
        else:
            revoked = []
            seen_revoked: set[str] = set()
            for index, item in enumerate(raw_revoked):
                entry_where = f"snapshot: revoked_sha256[{index}]"
                if not isinstance(item, str):
                    fail(errors, f"{entry_where}: must be a string")
                    continue
                if not RE_SHA256.match(item):
                    fail(
                        errors,
                        f"{entry_where}: must be a 64-character lowercase "
                        f"hex SHA-256 digest, got '{item}'",
                    )
                    continue
                if item in seen_revoked:
                    fail(
                        errors,
                        f"snapshot: 'revoked_sha256' contains duplicate "
                        f"entry '{item}'",
                    )
                    continue
                seen_revoked.add(item)
                revoked.append(item)
    else:
        fail(errors, "snapshot: missing required key 'revoked_sha256'")

    if "artifacts" not in doc:
        fail(errors, "snapshot: missing required key 'artifacts'")
        return errors
    artifacts = doc["artifacts"]
    if not isinstance(artifacts, list):
        fail(errors, "snapshot: 'artifacts' must be an array")
        return errors

    # Per-artifact validation plus cross-artifact uniqueness rules.
    identities: set[tuple[str, str, str, int]] = set()
    shas: set[str] = set()
    for index, artifact in enumerate(artifacts):
        if validate_artifact(artifact, index, errors) is None:
            continue
        if not isinstance(artifact, dict):
            continue
        identity = (
            artifact.get("name"),
            artifact.get("variant"),
            artifact.get("commit"),
            artifact.get("recipe_revision"),
        )
        if all(isinstance(part, (str, int)) for part in identity):
            if identity in identities:
                fail(
                    errors,
                    f"artifacts[{index}]: duplicate artifact identity "
                    f"(name, variant, commit, recipe_revision) = {identity!r}",
                )
            identities.add(identity)
        sha = artifact.get("sha256")
        if isinstance(sha, str):
            if sha in shas:
                fail(
                    errors,
                    f"artifacts[{index}]: duplicate artifact 'sha256' '{sha}' "
                    "within one snapshot",
                )
            shas.add(sha)

    return errors


# --------------------------------------------------------------------------
# Prior-state (persisted channel history) validation
# --------------------------------------------------------------------------


def validate_state(doc: object) -> list[str]:
    errors: list[str] = []
    if not isinstance(doc, dict):
        fail(errors, "state: top level must be a JSON object")
        return errors
    check_unknown_keys(doc, STATE_TOP_KEYS, "state", errors)
    check_missing_keys(doc, STATE_TOP_KEYS, "state", errors)
    if errors:
        return errors
    if type(doc["schema"]) is not int or doc["schema"] != SCHEMA_VERSION:
        fail(
            errors,
            f"state: unsupported schema version {doc['schema']!r} "
            f"(expected {SCHEMA_VERSION})",
        )
    channels = doc["channels"]
    if not isinstance(channels, dict):
        fail(errors, "state: 'channels' must be an object")
        return errors
    for channel, entry in channels.items():
        where = f"state: channels[{channel!r}]"
        errors_before = len(errors)
        if channel not in CHANNEL_VALUES:
            fail(errors, f"{where}: unknown channel")
            continue
        if not isinstance(entry, dict):
            fail(errors, f"{where}: must be an object")
            continue
        check_unknown_keys(entry, STATE_CHANNEL_KEYS, where, errors)
        check_missing_keys(entry, STATE_CHANNEL_KEYS, where, errors)
        if len(errors) > errors_before:
            continue
        if type(entry["last_snapshot"]) is not int or entry["last_snapshot"] < 1:
            fail(errors, f"{where}: 'last_snapshot' must be an integer >= 1")
        if not isinstance(entry["last_sha256"], str) or not RE_SHA256.match(
            entry["last_sha256"]
        ):
            fail(
                errors,
                f"{where}: 'last_sha256' must be a 64-character lowercase "
                "hex SHA-256 digest",
            )
        known = entry["known_revoked_sha256"]
        if not isinstance(known, list):
            fail(errors, f"{where}: 'known_revoked_sha256' must be an array")
            continue
        seen: set[str] = set()
        for index, item in enumerate(known):
            if not isinstance(item, str) or not RE_SHA256.match(item):
                fail(
                    errors,
                    f"{where}: known_revoked_sha256[{index}] must be a "
                    "64-character lowercase hex SHA-256 digest",
                )
            elif item in seen:
                fail(
                    errors,
                    f"{where}: known_revoked_sha256 contains duplicate "
                    f"entry '{item}'",
                )
            else:
                seen.add(item)
    return errors


# --------------------------------------------------------------------------
# Minisign verification (step 2 of the trust sequence)
# --------------------------------------------------------------------------


def verify_minisign(
    index_path: Path, sig_path: Path, pubkeys: list[Path]
) -> tuple[bool, str]:
    """Verify the detached signature against any of the trusted public keys.

    Returns (verified, detail). Shells out to minisign with an explicit argv
    list; never through a shell.
    """
    details: list[str] = []
    for pubkey in pubkeys:
        argv = [
            "minisign",
            "-V",
            "-p", str(pubkey),
            "-m", str(index_path),
            "-x", str(sig_path),
        ]
        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=60,
            )
        except FileNotFoundError:
            raise ValidatorError(
                "IO_ERROR",
                "minisign executable not found in PATH "
                "(run inside the Nix dev shell: nix develop)",
            )
        except subprocess.TimeoutExpired:
            raise ValidatorError("IO_ERROR", f"minisign timed out for {pubkey}")
        if proc.returncode == 0:
            return True, f"verified with public key {pubkey}"
        detail = (proc.stderr or proc.stdout).strip()
        details.append(f"{pubkey}: {detail or 'verification failed'}")
    return False, "; ".join(details)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


class Parser(argparse.ArgumentParser):
    """ArgumentParser that reports usage errors in the validator's format."""

    def error(self, message: str):  # type: ignore[override]
        sys.stderr.write(f"error: [USAGE] {message}\n" + USAGE)
        sys.exit(1)


def read_bounded(path: Path, limit: int, code: str, what: str) -> bytes:
    """Read a file with a hard size bound enforced before unbounded reads."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ValidatorError("IO_ERROR", f"cannot stat {what} '{path}': {exc}")
    if size > limit:
        raise ValidatorError(
            code,
            f"{what} '{path}' is {size} bytes, exceeds the {limit}-byte bound",
        )
    try:
        with path.open("rb") as handle:
            data = handle.read(limit + 1)
    except OSError as exc:
        raise ValidatorError("IO_ERROR", f"cannot read {what} '{path}': {exc}")
    if len(data) > limit:
        raise ValidatorError(code, f"{what} '{path}' exceeds the {limit}-byte bound")
    return data


def main(argv: list[str]) -> int:
    if len(argv) > 1 and argv[1] in ("-h", "--help"):
        sys.stdout.write(USAGE)
        return 0
    parser = Parser(
        prog="validate-registry.py",
        description="Validate a signed Registry Schema v1 channel snapshot.",
        add_help=False,
    )
    parser.add_argument("--index", required=True, help="snapshot JSON file")
    parser.add_argument("--sig", required=True, help="Minisign signature file")
    parser.add_argument(
        "--pubkey",
        action="append",
        required=True,
        help="trusted Minisign Ed25519 public key (repeatable for key rotation)",
    )
    parser.add_argument("--channel", choices=CHANNEL_VALUES, help="expected channel")
    parser.add_argument(
        "--state", help="prior-state JSON with persisted channel history"
    )
    parser.add_argument(
        "--now", help="override 'now' as an RFC 3339 UTC timestamp (for testing)"
    )
    args = parser.parse_args(argv[1:])

    if args.now is not None:
        try:
            now = parse_rfc3339_utc(args.now)
        except ValueError as exc:
            sys.stderr.write(f"error: [USAGE] --now: {exc}\n" + USAGE)
            return 1
    else:
        now = datetime.now(timezone.utc)

    index_path = Path(args.index)
    sig_path = Path(args.sig)
    pubkey_paths = [Path(p) for p in args.pubkey]

    # Step 1: enforce size bounds BEFORE reading unbounded data.
    index_bytes = read_bounded(index_path, MAX_INDEX_BYTES, "SIZE_EXCEEDED", "index")
    if not sig_path.exists():
        raise ValidatorError(
            "SIG_MISSING", f"signature file not found: '{sig_path}'"
        )
    read_bounded(sig_path, MAX_SIG_BYTES, "SIZE_EXCEEDED", "signature")
    for pubkey in pubkey_paths:
        if not pubkey.is_file():
            raise ValidatorError(
                "IO_ERROR", f"public key file not found: '{pubkey}'"
            )

    # Step 2: verify the detached Minisign signature over the exact raw
    # snapshot bytes BEFORE parsing JSON or inspecting any URL/digest.
    verified, detail = verify_minisign(index_path, sig_path, pubkey_paths)
    if not verified:
        raise ValidatorError(
            "SIG_INVALID",
            f"Minisign signature verification failed for all provided public "
            f"keys ({detail})",
        )

    # Step 3: parse the JSON strictly.
    try:
        doc = strict_json_loads(index_bytes, "snapshot")
    except ValueError as exc:
        raise ValidatorError("SCHEMA_INVALID", str(exc))

    # Step 4: validate all schema & cross-field compatibility rules.
    errors = validate_snapshot(doc)
    if errors:
        for message in errors:
            sys.stderr.write(f"error: [SCHEMA_INVALID] {message}\n")
        return 1

    assert isinstance(doc, dict)
    channel = doc["channel"]

    # Channel match against the expected channel, if specified.
    if args.channel is not None and channel != args.channel:
        raise ValidatorError(
            "CHANNEL_MISMATCH",
            f"snapshot channel '{channel}' does not match the expected "
            f"channel '{args.channel}'",
        )

    # Step 5: enforce expiry (now < expires) for authorizing new
    # installations. Previously verified local engines remain usable offline
    # subject to known revocations, with stale status exposed (the manager
    # owns that policy; this validator only decides snapshot authorization).
    expires = parse_rfc3339_utc(doc["expires"])
    if now >= expires:
        raise ValidatorError(
            "EXPIRED",
            f"snapshot expires at {doc['expires']}, which is not after "
            f"now {now.strftime('%Y-%m-%dT%H:%M:%SZ')}; an expired index "
            "cannot authorize new installations",
        )

    # Step 6: monotonic snapshot & equivocation against persisted channel
    # history.
    known_revoked: list[str] = []
    if args.state is not None:
        state_path = Path(args.state)
        state_bytes = read_bounded(state_path, MAX_INDEX_BYTES, "SIZE_EXCEEDED", "state")
        try:
            state = strict_json_loads(state_bytes, "state")
        except ValueError as exc:
            raise ValidatorError("STATE_INVALID", str(exc))
        state_errors = validate_state(state)
        if state_errors:
            for message in state_errors:
                sys.stderr.write(f"error: [STATE_INVALID] {message}\n")
            return 1
        entry = state["channels"].get(channel)
        if entry is not None:
            last_snapshot = entry["last_snapshot"]
            snapshot_number = doc["snapshot"]
            if snapshot_number < last_snapshot:
                raise ValidatorError(
                    "ROLLBACK",
                    f"snapshot {snapshot_number} is below the persisted "
                    f"last_snapshot {last_snapshot} for channel "
                    f"'{channel}'; rollback is rejected",
                )
            if snapshot_number == last_snapshot:
                snapshot_sha = hashlib.sha256(index_bytes).hexdigest()
                if snapshot_sha != entry["last_sha256"]:
                    raise ValidatorError(
                        "EQUIVOCATION",
                        f"snapshot {snapshot_number} matches the persisted "
                        f"last_snapshot for channel '{channel}' but the raw "
                        f"bytes differ (snapshot sha256 {snapshot_sha} != "
                        f"last_sha256 {entry['last_sha256']}); equivocation "
                        "is rejected",
                    )
            known_revoked = list(entry["known_revoked_sha256"])

    # Step 7: revocations — union persisted known revocations with the
    # snapshot's revoked_sha256 and filter every artifact whose sha256 OR
    # executable_sha256 is revoked, before selection, installation, rollback
    # and launch (including pinned installs).
    snapshot_revoked = list(doc["revoked_sha256"])
    merged_revoked = sorted(set(known_revoked) | set(snapshot_revoked))
    revoked_set = set(merged_revoked)
    artifacts = doc["artifacts"]
    revoked_artifacts = [
        {
            "name": artifact["name"],
            "variant": artifact["variant"],
            "sha256": artifact["sha256"],
            "executable_sha256": artifact["executable_sha256"],
        }
        for artifact in artifacts
        if artifact["sha256"] in revoked_set
        or artifact["executable_sha256"] in revoked_set
        or any(comp["sha256"] in revoked_set for comp in artifact.get("companions", []))
    ]
    active_count = len(artifacts) - len(revoked_artifacts)
    snapshot_sha = hashlib.sha256(index_bytes).hexdigest()

    # Success: canonical verified summary on stdout.
    summary = {
        "schema": SCHEMA_VERSION,
        "channel": channel,
        "snapshot": doc["snapshot"],
        "published_at": doc["published_at"],
        "expires": doc["expires"],
        "snapshot_sha256": snapshot_sha,
        "artifact_count": len(artifacts),
        "active_artifact_count": active_count,
        "revoked_artifacts": revoked_artifacts,
        "merged_revoked_sha256": merged_revoked,
        "next_state": {
            "channel": channel,
            "last_snapshot": doc["snapshot"],
            "last_sha256": snapshot_sha,
            "known_revoked_sha256": merged_revoked,
        },
    }
    sys.stdout.write(
        json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except ValidatorError as exc:
        sys.stderr.write(f"error: [{exc.code}] {exc.message}\n")
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
