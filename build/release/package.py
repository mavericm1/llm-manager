#!/usr/bin/env python3
"""0H deterministic release packaging for llm-manager engine artifacts.

Workstream 0H, Phase 0. Implements the release-candidate packaging step of
the phase-0 pipeline (ARCHITECTURE.md §4 "One build path", §6 "Registry,
distribution and trust") against a 0C/0G staged artifact directory
(docs/contracts/recipe-schema.md §10 layout: <executable>, licenses/,
meta.json, manifest.unsigned.json).

Usage (normally via scripts/package-engine.sh):

    package.py <staged-dir> --gate-report <gate-report.json>
        --out-dir <release-dir> [--publish-status <file>]
        [--notices-dir <dir>] [--source-date-epoch <int>]

Hard gates (both fail closed — nothing is written unless ALL pass):

  Gate A — verification evidence: the 0G gate report must exist, carry
           ``passed == true``, and its ``executable_sha256`` must match
           BOTH the staged ``manifest.unsigned.json`` AND the actual
           executable bytes on disk. Target identity (name/variant/
           executable/commit/upstream_version/recipe_revision) is
           cross-checked between report and manifest.
  Gate B — redistribution status (0F §8.3): the ``(name, variant)`` target
           must be listed as ``PUBLISH`` in
           docs/licensing/publish-status.json (derived from
           docs/licensing/redistribution-review.md §1). ``HOLD`` or
           unlisted targets are refused; a HOLD target must never be
           packaged nor appear in a signed snapshot.

Outputs in ``--out-dir`` (refuses to overwrite existing files):

  <base>.tar.zst       deterministic zstd-compressed tar archive
  <base>.spdx.json     SPDX 2.3 JSON SBOM (identical bytes as the archive's
                       internal sbom.spdx.json; published alongside the
                       archive per ARCHITECTURE.md §6)
  <base>.artifact.json the 0B artifact entry (docs/contracts/registry-schema.md
                       §4–§5) ready for snapshot assembly
  where <base> = <name>-<variant>-<upstream_version>-r<rev>-<os>-<arch>

Determinism: the archive is built with sorted entry names, fixed mtime
(--source-date-epoch, default 0), uid/gid 0, no symlinks; the SBOM's
creation timestamp derives from the same epoch; compression is zstd at the
fixed default level from the Nix flake. Packaging the same staged build
twice yields byte-identical outputs.

mode = "prebuilt" (ARCHITECTURE.md §1/§4 prebuilt-first policy): gates A/B,
the SPDX SBOM and the .artifact.json are still produced, but the artifact
points directly at the verified upstream release URLs and the pinned
upstream archive digest — nothing is re-archived or re-hosted.

The SPDX component inventory below is the 0F redistribution review
(docs/licensing/redistribution-review.md §3/§8.2) for the pinned llama.cpp
commit. Packaging any other commit is refused: an SBOM may not be invented
without a completed redistribution review.

Python 3 stdlib only. Shells out to the flake-provided ``zstd`` binary.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import NoReturn

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PUBLISH_STATUS = REPO_ROOT / "docs" / "licensing" / "publish-status.json"
DEFAULT_NOTICES_DIR = REPO_ROOT / "docs" / "licensing" / "notices"

RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
RE_COMMIT = re.compile(r"^[0-9a-f]{40}$")

# SPDX metadata (0F §8.2). licenseListVersion is pinned so SBOM bytes are a
# stable identity; bump it together with the flake toolchain pin.
SPDX_VERSION = "SPDX-2.3"
SPDX_LICENSE_LIST_VERSION = "3.26.0"
SPDX_CREATOR = "Organization: llm-manager (0H release job)"
SPDX_DATA_LICENSE = "CC0-1.0"

# 0B registry artifact capability metadata (registry-schema.md §4.3): the
# llama-server adapter contract v1 exposes chat + completions.
# supported_architectures stays explicit null (compatibility UNKNOWN —
# resolver must not assume anything; never conflate with []).
ADAPTER_FEATURES = ["chat", "completions"]
SUPPORTED_ARCHITECTURES = None

# 0F §8.1: toolchain/runtime notice files (docs/licensing/notices/) that must
# be bundled into every fully-static musl+GCC (nix:pkgsStatic) CPU artifact
# alongside the staged licenses/. GPL-3.0.txt is the verbatim GNU General
# Public License v3 text (extracted from the pinned GCC tarball's COPYING3):
# required alongside the exception because the GCC runtime libraries are
# GPL-3.0-or-later (0F §4/§8.1).
REQUIRED_TOOLCHAIN_NOTICES = (
    "musl-COPYRIGHT-1.2.6.txt",
    "gcc-runtime-library-exception-3.1.txt",
    "NOTICE-gcc-runtime-libraries.md",
    "miniaudio-dual-license-notice.txt",
    "sheredom-subprocess-unlicense.txt",
    "GPL-3.0.txt",
)

# 0F §8.2 aggregate root licenseConcluded for the statically-linked CPU
# artifacts (technically correct for a static combination; the per-component
# breakdown lives in licenseComments and the bundled notices).
AGGREGATE_LICENSE_CONCLUDED = (
    "MIT AND GPL-3.0-or-later WITH GCC-exception-3.1 AND (MIT OR Apache-2.0) "
    "AND (Unlicense OR MIT-0) AND MIT AND MIT AND Unlicense "
    "AND (LicenseRef-public-domain AND MIT)"
)

_GIT_URL = "git+https://github.com/ggml-org/llama.cpp.git@0e66caddc718cfabf35b7c04c4097a8cfa26eb4e"

# 0F §3/§8.2 component inventory, keyed by the pinned upstream commit.
# cpu-generic and cpu-avx2 share one entry: identical component set (same
# source commit, same toolchain; only ISA flags differ — 0F §1). Each
# component becomes an SPDX package STATIC_LINKed into the root package.
COMPONENT_INVENTORY: dict[str, list[dict]] = {
    "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e": [
        {
            "spdx_suffix": "llama-cpp-src",
            "name": "llama.cpp",
            "version_info": "b13449 (0e66caddc718cfabf35b7c04c4097a8cfa26eb4e)",
            "download_location": _GIT_URL,
            "license_concluded": "MIT",
            "license_declared": "MIT",
            "copyright_text": "Copyright (c) 2023-2026 The ggml authors",
        },
        {
            "spdx_suffix": "musl",
            "name": "musl",
            "version_info": "1.2.6",
            "download_location": "https://musl.libc.org/releases/musl-1.2.6.tar.gz",
            "license_concluded": "MIT",
            "license_declared": "MIT",
            "copyright_text": "Copyright \u00a9 2005-2020 Rich Felker, et al.",
            "source_info": (
                "musl 1.2.6 as built by nixpkgs (flake.lock) with 4 backported "
                "patches (300-relative, CVE-2026-6042, CVE-2026-40200, "
                "CVE-2026-107891); see 0F redistribution-review.md §3"
            ),
        },
        {
            "spdx_suffix": "gcc-runtime",
            "name": "gcc-runtime",
            "version_info": "16.2.0",
            "download_location": "https://ftp.gnu.org/gnu/gcc/gcc-16.2.0/gcc-16.2.0.tar.xz",
            "license_concluded": "GPL-3.0-or-later WITH GCC-exception-3.1",
            "license_declared": "GPL-3.0-or-later WITH GCC-exception-3.1",
            "copyright_text": (
                "Copyright (C) 1989-2026 Free Software Foundation, Inc. (libgcc.a); "
                "Copyright (C) 2005-2026 Free Software Foundation, Inc. (libgomp.a); "
                "FSF per-file notices (libstdc++.a)"
            ),
            "source_info": (
                "libgcc.a, libstdc++.a and libgomp.a from the nixpkgs-pinned GCC "
                "16.2.0 tarball (flake.lock)"
            ),
            "license_comments": (
                "GCC Runtime Library Exception v3.1 applies (0F §4): all three "
                "runtime archives carry the exception notice; the artifacts were "
                "compiled by an Eligible Compilation Process (x86_64-unknown-linux-musl-g++ "
                "GCC 16.2.0, nixpkgs); the exception text "
                "(gcc-runtime-library-exception-3.1.txt), the GPL-3.0 text and "
                "NOTICE-gcc-runtime-libraries.md are bundled in licenses/."
            ),
        },
        {
            "spdx_suffix": "wuffs",
            "name": "wuffs",
            "version_info": "vendored at b13449",
            "download_location": f"{_GIT_URL}#vendor/wuffs",
            "license_concluded": "(MIT OR Apache-2.0)",
            "license_declared": "(MIT OR Apache-2.0)",
            "copyright_text": "Copyright 2023 The Wuffs Authors",
        },
        {
            "spdx_suffix": "miniaudio",
            "name": "miniaudio",
            "version_info": "0.11.26 (incl. dr_flac 0.13.4, dr_wav)",
            "download_location": f"{_GIT_URL}#vendor/miniaudio",
            "license_concluded": "(Unlicense OR MIT-0)",
            "license_declared": "(Unlicense OR MIT-0)",
            "copyright_text": "David Reid; MIT-0 option: Copyright 2026 David Reid",
        },
        {
            "spdx_suffix": "cpp-httplib",
            "name": "cpp-httplib",
            "version_info": "vendored at b13449",
            "download_location": f"{_GIT_URL}#vendor/cpp-httplib",
            "license_concluded": "MIT",
            "license_declared": "MIT",
            "copyright_text": "Copyright (c) 2017 yhirose",
        },
        {
            "spdx_suffix": "nlohmann-json",
            "name": "nlohmann/json",
            "version_info": "3.12.0",
            "download_location": f"{_GIT_URL}#vendor/nlohmann",
            "license_concluded": "MIT",
            "license_declared": "MIT",
            "copyright_text": "Copyright (c) 2013-2025 Niels Lohmann",
        },
        {
            "spdx_suffix": "sheredom-subprocess",
            "name": "sheredom/subprocess.h",
            "version_info": "vendored at b13449",
            "download_location": f"{_GIT_URL}#vendor/sheredom",
            "license_concluded": "Unlicense",
            "license_declared": "Unlicense",
            "copyright_text": "NOASSERTION",
        },
        {
            "spdx_suffix": "hash-sha256",
            "name": "sha256 (Igor Pavlov) + rotate-bits",
            "version_info": "vendored at b13449",
            "download_location": f"{_GIT_URL}#vendor/hash",
            "license_concluded": "LicenseRef-public-domain AND MIT",
            "license_declared": "LicenseRef-public-domain AND MIT",
            "copyright_text": (
                "2010-06-11 : Igor Pavlov : Public domain; "
                "Copyright (c) 2021 William Casarin"
            ),
        },
    ],
}


class PackagingError(Exception):
    """Fatal packaging error (refusal); message goes to stderr, exit 1."""


def fail(message: str) -> NoReturn:
    raise PackagingError(message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# staged contract
# --------------------------------------------------------------------------

MANIFEST_REQUIRED_KEYS = (
    "schema", "name", "variant", "upstream_version", "commit",
    "recipe_revision", "mode", "adapter", "adapter_version", "executable",
    "os", "arch", "backend", "linkage", "cpu_features", "formats",
    "executable_sha256", "executable_size", "license_files",
)


def load_staged(staged: Path) -> tuple[dict, dict, Path]:
    """Load and cross-check the 0C staged contract; return (manifest, meta, exe)."""
    manifest = load_json(staged / "manifest.unsigned.json", "manifest.unsigned.json")
    for key in MANIFEST_REQUIRED_KEYS:
        if key not in manifest:
            fail(f"manifest.unsigned.json: missing required key '{key}'")
    if manifest["schema"] != 1:
        fail(f"manifest.unsigned.json: schema must be 1, got {manifest['schema']!r}")
    if manifest["mode"] not in ("build", "prebuilt"):
        fail(f"manifest.unsigned.json: invalid mode {manifest['mode']!r}")
    if not RE_COMMIT.match(str(manifest["commit"])):
        fail(f"manifest.unsigned.json: invalid commit '{manifest['commit']}'")
    if not RE_SHA256.match(str(manifest["executable_sha256"])):
        fail("manifest.unsigned.json: invalid executable_sha256")

    meta = load_json(staged / "meta.json", "meta.json")
    if meta.get("schema") != 1:
        fail(f"meta.json: schema must be 1, got {meta.get('schema')!r}")
    if meta.get("mode") != manifest["mode"]:
        fail(
            f"meta.json mode {meta.get('mode')!r} does not match "
            f"manifest.unsigned.json mode {manifest['mode']!r}"
        )
    for key in ("name", "variant", "upstream_version", "commit", "recipe_revision"):
        if meta.get(key) != manifest[key]:
            fail(f"meta.json: {key}={meta.get(key)!r} does not match manifest {manifest[key]!r}")

    exe = staged / str(manifest["executable"])
    if not exe.is_file():
        fail(f"staged executable '{manifest['executable']}' missing or not a regular file")
    if exe.is_symlink():
        fail(f"staged executable '{manifest['executable']}' is a symlink; refusing")

    exe_sha = sha256_file(exe)
    if exe_sha != manifest["executable_sha256"]:
        fail(
            f"staged executable bytes do not match manifest: "
            f"sha256(disk)={exe_sha} != manifest executable_sha256={manifest['executable_sha256']}"
        )
    exe_size = exe.stat().st_size
    if exe_size != manifest["executable_size"]:
        fail(
            f"staged executable size {exe_size} != manifest executable_size "
            f"{manifest['executable_size']}"
        )
    outputs = meta.get("outputs")
    if not isinstance(outputs, list):
        fail("meta.json: outputs must be a list")
    match = [o for o in outputs if isinstance(o, dict) and o.get("path") == manifest["executable"]]
    if not match:
        fail(f"meta.json: outputs has no entry for executable '{manifest['executable']}'")
    if match[0].get("sha256") != exe_sha or match[0].get("size") != exe_size:
        fail("meta.json: outputs entry does not match the staged executable digest/size")

    # Every manifest license file must be staged under licenses/<basename>.
    licenses_dir = staged / "licenses"
    if not licenses_dir.is_dir():
        fail(f"staged licenses/ directory missing: {licenses_dir}")
    for rel in manifest["license_files"]:
        if not (licenses_dir / os.path.basename(str(rel))).is_file():
            fail(f"staged licenses/: missing license file '{rel}'")
    return manifest, meta, exe


# --------------------------------------------------------------------------
# Hard Gate A — verification evidence
# --------------------------------------------------------------------------


def check_gate_a(gate_report_path: Path, manifest: dict, exe_sha: str) -> None:
    report = load_json(gate_report_path, "gate report")
    if report.get("passed") is not True:
        fail(
            f"Hard Gate A (verification evidence): gate report "
            f"'{gate_report_path}' does not carry passed == true; refusing to package"
        )
    for key in ("name", "variant", "executable"):
        if key not in report:
            fail(f"Hard Gate A: gate report is missing required key '{key}'")
        if report[key] != manifest[key]:
            fail(
                f"Hard Gate A: gate report {key}={report[key]!r} does not match the "
                f"staged manifest {key}={manifest[key]!r}; the report is for a "
                f"different target"
            )
    for key in ("commit", "upstream_version", "recipe_revision"):
        if key in report and report[key] != manifest[key]:
            fail(
                f"Hard Gate A: gate report {key}={report[key]!r} does not match the "
                f"staged manifest {manifest[key]!r}"
            )
    report_sha = report.get("executable_sha256")
    if not isinstance(report_sha, str) or not RE_SHA256.match(report_sha):
        fail("Hard Gate A: gate report has no valid executable_sha256")
    if report_sha != manifest["executable_sha256"]:
        fail(
            f"Hard Gate A: gate report executable_sha256 {report_sha} does not match "
            f"manifest.unsigned.json {manifest['executable_sha256']}; refusing to package"
        )
    if report_sha != exe_sha:
        fail(
            f"Hard Gate A: gate report executable_sha256 {report_sha} does not match "
            f"the actual executable bytes on disk ({exe_sha}); refusing to package"
        )


# --------------------------------------------------------------------------
# Hard Gate B — redistribution status (0F §8.3)
# --------------------------------------------------------------------------


def check_publish_status(publish_status_path: Path, name: str, variant: str) -> None:
    doc = load_json(publish_status_path, "publish-status")
    if doc.get("schema") != 1:
        fail(
            f"Hard Gate B: '{publish_status_path}' has unsupported schema "
            f"{doc.get('schema')!r} (expected 1); refusing to package"
        )
    targets = doc.get("targets")
    if not isinstance(targets, dict):
        fail(f"Hard Gate B: '{publish_status_path}' has no 'targets' object; refusing")
    target = f"{name}/{variant}"
    entry = targets.get(target)
    if entry is None:
        fail(
            f"Hard Gate B (redistribution status): target '{target}' is not listed "
            f"in '{publish_status_path}'; refusing to package an unreviewed target "
            f"(fail closed — see docs/licensing/redistribution-review.md)"
        )
    if not isinstance(entry, dict) or entry.get("status") != "PUBLISH":
        status = entry.get("status") if isinstance(entry, dict) else None
        reason = entry.get("reason") if isinstance(entry, dict) else None
        checklist = entry.get("checklist") if isinstance(entry, dict) else None
        detail = f"; reason: {reason}" if reason else ""
        detail += f"; checklist: {checklist}" if checklist else ""
        fail(
            f"Hard Gate B (redistribution status): target '{target}' status is "
            f"{status!r}, not PUBLISH; refusing to package{detail}; see "
            f"docs/licensing/redistribution-review.md §5"
        )


# --------------------------------------------------------------------------
# notices bundling (0F §8.1)
# --------------------------------------------------------------------------


def bundle_licenses(
    staged: Path, notices_dir: Path, need_toolchain_notices: bool
) -> dict[str, bytes]:
    """Return {basename: bytes} for the archive's licenses/ directory:
    every staged license file plus (for fully-static musl+GCC builds) the
    required 0F toolchain/runtime notices, collision-free."""
    bundle: dict[str, bytes] = {}
    licenses_dir = staged / "licenses"
    for entry in sorted(licenses_dir.iterdir()):
        if entry.is_symlink():
            fail(f"staged licenses/: symlink rejected: {entry.name}")
        if not entry.is_file():
            fail(f"staged licenses/: unexpected non-regular entry: {entry.name}")
        bundle[entry.name] = entry.read_bytes()
    if not bundle:
        fail("staged licenses/ is empty")

    if need_toolchain_notices:
        for notice in REQUIRED_TOOLCHAIN_NOTICES:
            src = notices_dir / notice
            if not src.is_file():
                fail(
                    f"required toolchain notice missing: {src} (0F §8.1 — a "
                    f"fully-static musl+GCC artifact must bundle it)"
                )
            data = src.read_bytes()
            if notice in bundle:
                if bundle[notice] != data:
                    fail(
                        f"notices collision: staged licenses/{notice} differs from "
                        f"'{src}'; refusing to package ambiguous notices"
                    )
                # Identical bytes: deduplicate silently.
            else:
                bundle[notice] = data
    return bundle


# --------------------------------------------------------------------------
# SPDX 2.3 JSON SBOM (0F §8.2)
# --------------------------------------------------------------------------


def build_sbom(
    manifest: dict, meta: dict, inventory: list[dict], exe_sha: str, epoch: int
) -> dict:
    created = datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    name = str(manifest["name"])
    variant = str(manifest["variant"])
    executable = str(manifest["executable"])
    version = f"{manifest['upstream_version']}-r{manifest['recipe_revision']}"
    root_id = f"SPDXRef-Package-{executable}"

    mode = manifest["mode"]
    provenance_note = (
        f"Provenance: meta.json (shipped in this package) records the recipe "
        f"identity (recipe_sha256 {meta.get('recipe_sha256')})"
    )
    if mode == "build":
        env = meta.get("environment") or {}
        provenance_note += (
            f", the Nix flake input digest (flake_lock_digest "
            f"{env.get('flake_lock_digest')}) and the build environment"
        )
    else:
        provenance_note += (
            "; mode = 'prebuilt': this is a verified upstream release asset — "
            "nothing was compiled by this project (meta.json records the "
            "upstream asset provenance); the component inventory below is 0F's "
            "audit of the pinned upstream source tree"
        )

    root = {
        "SPDXID": root_id,
        "name": executable,
        "versionInfo": version,
        "downloadLocation": "NONE",
        "licenseConcluded": AGGREGATE_LICENSE_CONCLUDED,
        "licenseDeclared": "NOASSERTION",
        "copyrightText": (
            "Copyright (c) 2023-2026 The ggml authors; component copyrights per "
            "the per-component packages and the bundled notices in licenses/"
        ),
        "checksum": [{"algorithm": "SHA256", "checksumValue": exe_sha}],
        "filesAnalyzed": False,
        "licenseComments": (
            "Statically-linked combination (SPDX 2.3 aggregate expression per 0F "
            "§8.2): llama.cpp/ggml (MIT), musl libc (MIT), GCC runtime libraries "
            "libgcc.a/libstdc++.a/libgomp.a (GPL-3.0-or-later WITH "
            "GCC-exception-3.1 — see the gcc-runtime package, "
            "NOTICE-gcc-runtime-libraries.md and "
            "gcc-runtime-library-exception-3.1.txt in licenses/), Wuffs "
            "((MIT OR Apache-2.0)), miniaudio ((Unlicense OR MIT-0)), "
            "cpp-httplib (MIT), nlohmann/json (MIT), sheredom/subprocess.h "
            "(Unlicense) and vendor/hash sha256+rotate-bits "
            "(LicenseRef-public-domain AND MIT). Verbatim notices: licenses/ "
            "inside this package. " + provenance_note + "."
        ),
    }

    packages = [root]
    relationships = [
        {
            "spdxElementId": "SPDXRef-DOCUMENT",
            "relatedSpdxElement": root_id,
            "relationshipType": "DESCRIBES",
        }
    ]
    for comp in inventory:
        pkg = {
            "SPDXID": f"SPDXRef-Package-{comp['spdx_suffix']}",
            "name": comp["name"],
            "versionInfo": comp["version_info"],
            "downloadLocation": comp["download_location"],
            "licenseConcluded": comp["license_concluded"],
            "licenseDeclared": comp["license_declared"],
            "copyrightText": comp["copyright_text"],
            "filesAnalyzed": False,
        }
        if "source_info" in comp:
            pkg["sourceInfo"] = comp["source_info"]
        if "license_comments" in comp:
            pkg["licenseComments"] = comp["license_comments"]
        packages.append(pkg)
        relationships.append(
            {
                "spdxElementId": root_id,
                "relatedSpdxElement": pkg["SPDXID"],
                "relationshipType": "STATIC_LINK",
                "relationshipComment": (
                    f"statically linked into {executable} (verified by symbol "
                    f"audit, 0F redistribution-review.md §3)"
                ),
            }
        )

    return {
        "spdxVersion": SPDX_VERSION,
        "dataLicense": SPDX_DATA_LICENSE,
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"llm-manager-{name}-{variant}-{version}",
        "documentNamespace": (
            f"https://github.com/mavericm1/llm-manager/sbom/"
            f"{name}/{variant}/{version}/{exe_sha}"
        ),
        "creationInfo": {
            "creators": [SPDX_CREATOR],
            "created": created,
            "licenseListVersion": SPDX_LICENSE_LIST_VERSION,
        },
        "packages": packages,
        "relationships": relationships,
    }


# --------------------------------------------------------------------------
# deterministic tar + zstd archive
# --------------------------------------------------------------------------


def build_deterministic_tar(payload: dict[str, tuple[bytes, int]], epoch: int) -> bytes:
    """Deterministic tar: sorted entry names (files + parent dirs), fixed
    mtime, uid/gid 0, empty uname/gname, explicit modes, regular files and
    directories only (zero symlinks, zero '..')."""
    names = sorted(payload)
    dirs: set[str] = set()
    for arcname in names:
        parts = arcname.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            dirs.add("/".join(parts[:i]))
    entries = sorted(set(names) | dirs)

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for arcname in entries:
            info = tarfile.TarInfo(arcname)
            info.mtime = epoch
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            if arcname in dirs:
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                info.size = 0
                tf.addfile(info)
            else:
                content, mode = payload[arcname]
                info.type = tarfile.REGTYPE
                info.mode = mode
                info.size = len(content)
                tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def compress_zstd(tar_bytes: bytes, out_path: Path) -> None:
    zstd = shutil.which("zstd")
    if zstd is None:
        fail("zstd not found in PATH — run inside 'nix develop'")
    with tempfile.TemporaryDirectory(prefix="llm-manager-package-") as td:
        tar_path = Path(td) / "payload.tar"
        tar_path.write_bytes(tar_bytes)
        proc = subprocess.run(
            [zstd, "-q", "-f", "-o", str(out_path), str(tar_path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            fail(f"zstd compression failed: {(proc.stderr or proc.stdout).strip()}")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def package(staged: Path, gate_report: Path, out_dir: Path,
            publish_status: Path, notices_dir: Path, epoch: int) -> dict:
    manifest, meta, exe = load_staged(staged)
    name = str(manifest["name"])
    variant = str(manifest["variant"])
    executable = str(manifest["executable"])
    exe_sha = str(manifest["executable_sha256"])

    # Hard Gate A — verification evidence (0G report, manifest, disk).
    check_gate_a(gate_report, manifest, exe_sha)

    # Hard Gate B — redistribution status (0F §8.3): PUBLISH only.
    check_publish_status(publish_status, name, variant)

    # SPDX 2.3 SBOM from the 0F component inventory for this exact commit.
    inventory = COMPONENT_INVENTORY.get(str(manifest["commit"]))
    if inventory is None:
        fail(
            f"no 0F redistribution-review component inventory is on file for "
            f"commit {manifest['commit']}; an SPDX SBOM may not be invented — "
            f"complete docs/licensing/redistribution-review.md first"
        )
    sbom = build_sbom(manifest, meta, inventory, exe_sha, epoch)
    sbom_bytes = canonical_bytes(sbom)
    sbom_sha = sha256_bytes(sbom_bytes)

    base = f"{name}-{variant}-{manifest['upstream_version']}-r{manifest['recipe_revision']}-{manifest['os']}-{manifest['arch']}"
    outputs = {
        "spdx": out_dir / f"{base}.spdx.json",
        "artifact": out_dir / f"{base}.artifact.json",
    }
    if manifest["mode"] == "build":
        outputs["archive"] = out_dir / f"{base}.tar.zst"

    # Refuse to overwrite anything (fail closed; no silent clobbering).
    for kind, path in sorted(outputs.items()):
        if path.exists():
            fail(f"refusing to overwrite existing output: {path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    artifact: dict = {
        "name": name,
        "variant": variant,
        "upstream_version": str(manifest["upstream_version"]),
        "commit": str(manifest["commit"]),
        "recipe_revision": int(manifest["recipe_revision"]),
        "mode": str(manifest["mode"]),
        "adapter": str(manifest["adapter"]),
        "adapter_version": int(manifest["adapter_version"]),
        "executable": executable,
        "os": str(manifest["os"]),
        "arch": str(manifest["arch"]),
        "backend": str(manifest["backend"]),
        "linkage": str(manifest["linkage"]),
        "cpu_features": list(manifest["cpu_features"]),
        "formats": list(manifest["formats"]),
        "supported_architectures": SUPPORTED_ARCHITECTURES,
        "features": list(ADAPTER_FEATURES),
        "executable_sha256": exe_sha,
        "provenance": {"recipe_sha256": str(meta.get("recipe_sha256")), "sbom_sha256": sbom_sha},
    }
    if manifest["linkage"] == "driver-dependent" or (
        manifest["linkage"] == "prebuilt-upstream" and manifest.get("os") != "darwin" and manifest.get("glibc_min")
    ):
        artifact["glibc_min"] = manifest["glibc_min"]
    backend = manifest["backend"]
    if backend in ("cuda", "vulkan", "sycl", "rocm"):
        artifact[backend] = manifest[backend]

    if manifest["mode"] == "build":
        # Notices: staged licenses + 0F toolchain notices for musl+GCC builds.
        need_toolchain_notices = (
            manifest["linkage"] == "fully-static"
            and meta.get("toolchain") == "nix:pkgsStatic"
        )
        licenses = bundle_licenses(staged, notices_dir, need_toolchain_notices)

        payload: dict[str, tuple[bytes, int]] = {
            executable: (exe.read_bytes(), 0o755),
            "manifest.unsigned.json": (canonical_bytes(manifest), 0o644),
            "meta.json": (canonical_bytes(meta), 0o644),
            "sbom.spdx.json": (sbom_bytes, 0o644),
        }
        for license_name in sorted(licenses):
            payload[f"licenses/{license_name}"] = (licenses[license_name], 0o644)

        tar_bytes = build_deterministic_tar(payload, epoch)
        archive_path = outputs["archive"]
        compress_zstd(tar_bytes, archive_path)
        artifact["archive_format"] = "tar.zst"
        artifact["executable_path"] = executable
        artifact["sha256"] = sha256_file(archive_path)
        artifact["size"] = archive_path.stat().st_size
        artifact["archive_filename"] = archive_path.name
        env = meta.get("environment") or {}
        flake_lock_digest = env.get("flake_lock_digest")
        if not isinstance(flake_lock_digest, str) or not RE_SHA256.match(flake_lock_digest):
            fail("meta.json: environment.flake_lock_digest missing/invalid (required for mode 'build')")
        artifact["provenance"]["flake_lock_sha256"] = flake_lock_digest
    else:
        # mode == "prebuilt": point directly at the verified upstream release
        # asset — no re-archiving, no re-hosting (ARCHITECTURE.md §1/§4,
        # prebuilt-first policy).
        prebuilt = meta.get("prebuilt")
        if not isinstance(prebuilt, dict):
            fail("meta.json: mode 'prebuilt' requires a 'prebuilt' provenance record")
        urls = prebuilt.get("urls")
        if not isinstance(urls, list) or not urls or any(not str(u).startswith("https://") for u in urls):
            fail("meta.json: prebuilt.urls must be a non-empty list of https:// URLs")
        artifact["archive_format"] = str(prebuilt["archive_format"])
        artifact["executable_path"] = str(prebuilt["executable_path"])
        artifact["sha256"] = str(prebuilt["sha256"])
        artifact["urls"] = list(urls)
        if prebuilt.get("companions"):
            artifact["companions"] = list(prebuilt["companions"])
        # The 0C prebuilt driver records the exact byte size of the upstream
        # asset (prebuilt.asset_size). Present => use it verbatim (fail closed
        # on a malformed value). Absent => legacy staged fragment: fall back to
        # the executable size and warn loudly.
        asset_size = prebuilt.get("asset_size")
        if asset_size is not None:
            if type(asset_size) is not int or asset_size < 1:
                fail(
                    "meta.json: prebuilt.asset_size must be an integer >= 1 "
                    f"(the exact upstream asset byte size), got {asset_size!r}"
                )
            artifact["size"] = asset_size
        else:
            print(
                "package: WARNING: meta.json prebuilt record has no asset_size; "
                "using the executable size as a fallback for the artifact 'size' "
                "field (legacy staged fragment — re-stage to record "
                "prebuilt.asset_size)",
                file=sys.stderr,
            )
            artifact["size"] = int(manifest["executable_size"])

    atomic_write_bytes(outputs["spdx"], sbom_bytes)
    atomic_write_bytes(outputs["artifact"], canonical_bytes(artifact))
    return artifact


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="package.py",
        description=(
            "Package a verified 0C/0G staged engine artifact into a deterministic "
            "release candidate (.tar.zst + SPDX 2.3 SBOM + 0B artifact entry). "
            "Hard gates A (verification evidence) and B (0F publish status) fail "
            "closed."
        ),
    )
    parser.add_argument("staged_dir", help="0C staged artifact directory (recipe-schema.md §10)")
    parser.add_argument("--gate-report", required=True,
                        help="0G gate report JSON (Hard Gate A evidence)")
    parser.add_argument("--out-dir", required=True, help="release candidate output directory")
    parser.add_argument("--publish-status", default=str(DEFAULT_PUBLISH_STATUS),
                        help="publish/hold registry (Hard Gate B; default: docs/licensing/publish-status.json)")
    parser.add_argument("--notices-dir", default=str(DEFAULT_NOTICES_DIR),
                        help="0F toolchain notice directory (default: docs/licensing/notices)")
    parser.add_argument("--source-date-epoch", type=int, default=0,
                        help="deterministic archive mtime + SBOM creation timestamp (default: 0)")
    args = parser.parse_args(argv)

    if args.source_date_epoch < 0:
        print("error: --source-date-epoch must be >= 0", file=sys.stderr)
        return 1

    staged = Path(args.staged_dir).resolve()
    if not staged.is_dir():
        print(f"error: staged directory not found: {staged}", file=sys.stderr)
        return 1
    try:
        artifact = package(
            staged,
            Path(args.gate_report),
            Path(args.out_dir).resolve(),
            Path(args.publish_status),
            Path(args.notices_dir),
            args.source_date_epoch,
        )
    except PackagingError as exc:
        print(f"package: ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"package: {artifact['name']}/{artifact['variant']} "
        f"({artifact['mode']}) packaged: sha256={artifact['sha256']} "
        f"size={artifact['size']}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())