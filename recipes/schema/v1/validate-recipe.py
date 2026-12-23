#!/usr/bin/env python3
"""Recipe Schema v1 validator — frozen contract for llm-manager build recipes.

Workstream 0A. See docs/contracts/recipe-schema.md for the full frozen
contract this validator implements.

Usage:
    validate-recipe.py <variant.toml>
    validate-recipe.py <source.toml> <variant.toml>

With one argument the sibling ``source.toml`` of the given variant file is
used automatically. The tool parses both files, merges them according to the
v1 merge rules, validates every v1 rule (unknown keys are rejected), and on
success prints the canonical merged JSON document to stdout.

Every variant declares a top-level ``mode = "build" | "prebuilt"`` (owner-
approved prebuilt-first amendment, ARCHITECTURE.md §1/§4): ``"build"``
requires ``[build]`` and forbids ``[prebuilt]``; ``"prebuilt"`` requires
``[prebuilt]`` (pinned upstream release asset) and forbids ``[build]``. The
canonical merged JSON always contains ``"mode"``, ``"build"`` (null for
``"prebuilt"``) and ``"prebuilt"`` (null for ``"build"``)::

    * UTF-8, keys sorted lexicographically, 2-space indent, LF newlines,
      exactly one trailing newline, no trailing whitespace.

The linkage class ``"prebuilt-upstream"`` (owner-approved Option 1
amendment, ARCHITECTURE.md §5) is only valid with ``mode = "prebuilt"``: it
classifies a verified official upstream Linux release binary and requires
``glibc_min`` exactly like ``"driver-dependent"``. ``[prebuilt]`` recipes
may carry optional ``companions`` (split upstream runtime archives) and
``[package]`` may record an ``upstream_license`` instead of in-archive
``license_files``.

On any failure (usage, I/O, TOML parse error, or validation error) a clear
``error: ...`` message is printed to stderr and the exit code is 1. On
success the exit code is 0.

The validator is pure and offline: it performs no network I/O, no filesystem
writes, and never executes anything from the recipe. It is the gate that the
build harness (0C) must run to completion before any network fetch.

Only the Python standard library is used (``tomllib`` requires Python 3.11+).
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path

SCHEMA_VERSION = 1

# --------------------------------------------------------------------------
# Patterns
# --------------------------------------------------------------------------

# Full 40-char lowercase hex git commit SHA.
RE_COMMIT = re.compile(r"^[0-9a-f]{40}$")
# 64-char lowercase hex SHA-256 digest.
RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
# Container image reference pinned by digest: <ref>@sha256:<64-hex>.
RE_IMAGE = re.compile(r"^\S+@sha256:[0-9a-f]{64}$")
# Engine family name (e.g. "llama.cpp"): identifier-ish, no whitespace.
RE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# Variant slug (e.g. "cpu-generic", "cuda12"): lowercase identifier-ish.
RE_VARIANT = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
# Lowercase Linux /proc/cpuinfo flag name (e.g. "avx2", "sse4_2", "f16c").
RE_CPU_FEATURE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")
# Model format string (e.g. "gguf", "safetensors").
RE_FORMAT = re.compile(r"^[a-z0-9][a-z0-9._+-]*$")
# glibc version string (e.g. "2.28", "2.35").
RE_GLIBC = re.compile(r"^[0-9]+\.[0-9]+$")
# CUDA SM / PTX target (e.g. "75", "90", "100", "120a").
RE_SM_TARGET = re.compile(r"^[0-9]+[a-z]?$")
# Executable filename and adapter identifier.
RE_EXECUTABLE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
RE_ADAPTER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# Published recipes must never enable native/host ISA selection. Matches
# GGML_NATIVE=ON / =true / =1 (case-insensitive) plus CMake's other truthy
# spellings; the value is whatever follows "=".
RE_NATIVE_ON = re.compile(r"GGML_NATIVE\s*=\s*(?:ON|TRUE|YES|Y|1)\b", re.IGNORECASE)

OS_VALUES = ("linux", "darwin")
ARCH_VALUES = ("x86_64", "aarch64")
BACKEND_VALUES = ("cpu", "cuda", "vulkan", "metal", "hip", "sycl", "rocm")
DRIVER_VALUES = ("cmake", "cargo")
SYCL_LOADER_VALUES = ("linked",)
LOADER_DISCOVERY_VALUES = ("volk", "linked")
# v1 recipes only build official artifacts; "external" is an import-side
# classification (ARCHITECTURE.md §5) and is rejected here.
# "prebuilt-upstream" (owner-approved Option 1 amendment, ARCHITECTURE.md
# §5) classifies a verified official upstream Linux release binary and is
# only valid with mode = "prebuilt" (enforced cross-field below).
LINKAGE_VALUES = ("fully-static", "driver-dependent", "prebuilt-upstream", "managed-python")
# Linkage classes that run against the host glibc runtime and therefore
# require an explicit glibc_min floor.
GLIBC_REQUIRED_LINKAGES = ("driver-dependent", "prebuilt-upstream", "managed-python")
TOOLCHAIN_VALUE = "nix:pkgsStatic"
# How the executable is produced (owner-approved prebuilt-first amendment,
# ARCHITECTURE.md §1/§4): "build" compiles from pinned source, "prebuilt"
# verifies and consumes an upstream release asset directly.
MODE_VALUES = ("build", "prebuilt")
# Accepted archive formats for a pinned upstream release asset.
ARCHIVE_FORMAT_VALUES = ("tar.gz", "tar.zst", "tar.xz", "tar", "zip", "raw")
# Companion archives (e.g. llama.cpp's split cudart-*.tar.gz runtime
# bundles extracted into the same immutable install directory) are always
# real archives — never a raw ELF.
COMPANION_ARCHIVE_FORMAT_VALUES = ("tar.gz", "tar.zst", "tar.xz", "tar", "zip")

SOURCE_TOP_KEYS = {"schema", "name", "source"}
VARIANT_TOP_KEYS = {
    "revision", "variant", "mode", "patches",
    "build", "prebuilt", "compatibility", "package",
}
SOURCE_KEYS = {"repo", "commit", "upstream_version", "submodules", "dep"}
SUBMODULE_KEYS = {"path", "commit"}
DEP_KEYS = {"name", "url", "sha256"}
PATCH_KEYS = {"file", "sha256", "purpose", "upstream_issue", "removal_condition"}
BUILD_KEYS = {"driver", "toolchain", "image", "args", "targets"}
PREBUILT_KEYS = {
    "urls", "sha256", "archive_format", "executable_path",
    "executable_sha256", "companions",
}
COMPANION_KEYS = {"urls", "sha256", "archive_format"}
COMPATIBILITY_KEYS = {
    "os", "arch", "backend", "cpu_features", "linkage", "formats",
    "glibc_min", "cuda", "vulkan", "gpu_targets", "sycl", "rocm",
}
CUDA_KEYS = {"toolkit_version", "min_driver_version", "sm_targets", "ptx_targets"}
VULKAN_KEYS = {"min_api_version", "loader_discovery"}
SYCL_KEYS = {"runtime_version", "loader_discovery"}
ROCM_KEYS = {"runtime_version", "gfx_targets"}
PACKAGE_KEYS = {"executable", "adapter", "adapter_version", "license_files", "upstream_license"}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


class ValidationError(Exception):
    """Raised for unrecoverable structural problems (parse/usage errors)."""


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
    """Return the value of key or None; record a type error when wrong."""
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


def check_rel_path(value: str, where: str, key: str, errors: list[str]) -> bool:
    """Validate a relative path used inside a recipe (no traversal/absolute)."""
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


def load_toml(path: Path, errors: list[str]):
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except OSError as exc:
        fail(errors, f"{path}: cannot read file: {exc}")
    except tomllib.TOMLDecodeError as exc:
        fail(errors, f"{path}: TOML parse error: {exc}")
    return None
# --------------------------------------------------------------------------
# source.toml validation
# --------------------------------------------------------------------------


def validate_source(doc, path: Path, errors: list[str]) -> dict | None:
    where = f"{path}: [source]"
    check_unknown_keys(doc, SOURCE_TOP_KEYS, str(path), errors)
    # schema
    if "schema" not in doc:
        fail(errors, f"{path}: missing required key 'schema'")
    else:
        schema = doc["schema"]
        if type(schema) is not int:
            fail(errors, f"{path}: 'schema' must be an integer")
        elif schema != SCHEMA_VERSION:
            fail(
                errors,
                f"{path}: unsupported schema version {schema} "
                f"(expected {SCHEMA_VERSION})",
            )
    # name
    name = require_nonempty_str(doc, "name", str(path), errors)
    if name is not None and not RE_NAME.match(name):
        fail(
            errors,
            f"{path}: 'name' has an invalid format: '{name}' "
            "(expected an engine family identifier)",
        )
    # source table
    if "source" not in doc:
        fail(errors, f"{path}: missing required table '[source]'")
        return None
    source = doc["source"]
    if not isinstance(source, dict):
        fail(errors, f"{path}: '[source]' must be a table")
        return None
    check_unknown_keys(source, SOURCE_KEYS, where, errors)
    check_missing_keys(source, {"repo", "commit", "upstream_version"}, where, errors)

    repo = require_nonempty_str(source, "repo", where, errors)
    if repo is not None:
        if not repo.startswith("https://") or len(repo) <= len("https://"):
            fail(errors, f"{where}: 'repo' must be an https:// URL: '{repo}'")
        if any(ch.isspace() for ch in repo):
            fail(errors, f"{where}: 'repo' must not contain whitespace")

    commit = require_str(source, "commit", where, errors)
    if commit is not None and not RE_COMMIT.match(commit):
        fail(
            errors,
            f"{where}: 'commit' must be a full 40-character lowercase hex "
            f"git commit SHA, got '{commit}'",
        )

    upstream_version = require_nonempty_str(source, "upstream_version", where, errors)
    if upstream_version is not None and any(ch.isspace() for ch in upstream_version):
        fail(errors, f"{where}: 'upstream_version' must not contain whitespace")

    normalized = {
        "repo": repo,
        "commit": commit,
        "upstream_version": upstream_version,
        "submodules": [],
        "dep": [],
    }

    # Optional submodule pins: [[source.submodules]] with path + commit.
    if "submodules" in source:
        submodules = source["submodules"]
        if not isinstance(submodules, list):
            fail(errors, f"{where}: 'submodules' must be an array of tables")
        else:
            seen_paths: set[str] = set()
            for index, entry in enumerate(submodules):
                entry_where = f"{where}: submodules[{index}]"
                if not isinstance(entry, dict):
                    fail(errors, f"{entry_where}: must be a table")
                    continue
                check_unknown_keys(entry, SUBMODULE_KEYS, entry_where, errors)
                entry_path = require_nonempty_str(entry, "path", entry_where, errors)
                if entry_path is not None and not check_rel_path(
                    entry_path, entry_where, "path", errors
                ):
                    entry_path = None
                if entry_path is not None:
                    if entry_path in seen_paths:
                        fail(
                            errors,
                            f"{entry_where}: duplicate submodule path '{entry_path}'",
                        )
                    seen_paths.add(entry_path)
                entry_commit = require_str(entry, "commit", entry_where, errors)
                if entry_commit is not None and not RE_COMMIT.match(entry_commit):
                    fail(
                        errors,
                        f"{entry_where}: 'commit' must be a full 40-character "
                        f"lowercase hex git commit SHA, got '{entry_commit}'",
                    )
                normalized["submodules"].append(
                    {k: entry[k] for k in ("path", "commit") if k in entry}
                )

    # Optional dependency pins: [[source.dep]] with name + url + sha256.
    if "dep" in source:
        deps = source["dep"]
        if not isinstance(deps, list):
            fail(errors, f"{where}: 'dep' must be an array of tables")
        else:
            seen_names: set[str] = set()
            for index, entry in enumerate(deps):
                entry_where = f"{where}: dep[{index}]"
                if not isinstance(entry, dict):
                    fail(errors, f"{entry_where}: must be a table")
                    continue
                check_unknown_keys(entry, DEP_KEYS, entry_where, errors)
                dep_name = require_nonempty_str(entry, "name", entry_where, errors)
                if dep_name is not None:
                    if (
                        any(ch.isspace() for ch in dep_name)
                        or "/" in dep_name
                        or "\\" in dep_name
                        or dep_name in (".", "..")
                        or ".." in dep_name
                    ):
                        fail(
                            errors,
                            f"{entry_where}: 'name' must be a single safe identifier without whitespace, slashes or '..'",
                        )
                    if dep_name in seen_names:
                        fail(
                            errors,
                            f"{entry_where}: duplicate dependency name '{dep_name}'",
                        )
                    seen_names.add(dep_name)
                dep_url = require_nonempty_str(entry, "url", entry_where, errors)
                if dep_url is not None:
                    if not dep_url.startswith("https://") or any(
                        ch.isspace() for ch in dep_url
                    ):
                        fail(
                            errors,
                            f"{entry_where}: 'url' must be an https:// URL "
                            f"without whitespace: '{dep_url}'",
                        )
                dep_sha = require_str(entry, "sha256", entry_where, errors)
                if dep_sha is not None and not RE_SHA256.match(dep_sha):
                    fail(
                        errors,
                        f"{entry_where}: 'sha256' must be a 64-character "
                        f"lowercase hex digest, got '{dep_sha}'",
                    )
                normalized["dep"].append(
                    {k: entry[k] for k in ("name", "url", "sha256") if k in entry}
                )

    return normalized


# --------------------------------------------------------------------------
# Variant file validation
# --------------------------------------------------------------------------


def validate_variant(doc, path: Path, errors: list[str]) -> dict | None:
    check_unknown_keys(doc, VARIANT_TOP_KEYS, str(path), errors)

    revision = require_int(doc, "revision", str(path), errors, minimum=1)

    variant = require_nonempty_str(doc, "variant", str(path), errors)
    if variant is not None:
        if not RE_VARIANT.match(variant):
            fail(
                errors,
                f"{path}: 'variant' has an invalid format: '{variant}' "
                "(expected a lowercase slug)",
            )
        if path.stem != variant:
            fail(
                errors,
                f"{path}: 'variant' = '{variant}' does not match the file name "
                f"stem '{path.stem}' (recipes/<engine>/<variant>.toml)",
            )

    mode = require_nonempty_str(doc, "mode", str(path), errors)
    if mode is not None and mode not in MODE_VALUES:
        fail(
            errors,
            f"{path}: 'mode' must be one of "
            f"{', '.join(repr(v) for v in MODE_VALUES)}, got '{mode}'",
        )

    result: dict = {"revision": revision, "variant": variant, "mode": mode}

    # patches (optional, defaults to [])
    patches: list[dict] = []
    if "patches" in doc:
        raw_patches = doc["patches"]
        if not isinstance(raw_patches, list):
            fail(errors, f"{path}: 'patches' must be an array of tables")
        else:
            seen_files: set[str] = set()
            for index, patch in enumerate(raw_patches):
                entry_where = f"{path}: patches[{index}]"
                if not isinstance(patch, dict):
                    fail(errors, f"{entry_where}: must be a table")
                    continue
                check_unknown_keys(patch, PATCH_KEYS, entry_where, errors)
                check_missing_keys(patch, PATCH_KEYS, entry_where, errors)
                file_value = require_nonempty_str(patch, "file", entry_where, errors)
                if file_value is not None and not check_rel_path(
                    file_value, entry_where, "file", errors
                ):
                    file_value = None
                if file_value is not None:
                    if file_value in seen_files:
                        fail(
                            errors,
                            f"{entry_where}: duplicate patch file '{file_value}'",
                        )
                    seen_files.add(file_value)
                sha = require_str(patch, "sha256", entry_where, errors)
                if sha is not None and not RE_SHA256.match(sha):
                    fail(
                        errors,
                        f"{entry_where}: 'sha256' must be a 64-character lowercase "
                        f"hex digest, got '{sha}'",
                    )
                for text_key in ("purpose", "upstream_issue", "removal_condition"):
                    require_nonempty_str(patch, text_key, entry_where, errors)
                patches.append(
                    {
                        "file": patch.get("file"),
                        "sha256": patch.get("sha256"),
                        "purpose": patch.get("purpose"),
                        "upstream_issue": patch.get("upstream_issue"),
                        "removal_condition": patch.get("removal_condition"),
                    }
                )
    if mode == "prebuilt" and patches:
        fail(
            errors,
            f"{path}: mode 'prebuilt' must not specify non-empty 'patches' "
            "(a prebuilt upstream binary cannot be patched)",
        )
    result["patches"] = patches

    return result
# --------------------------------------------------------------------------
# build / compatibility / package validation
# --------------------------------------------------------------------------


def validate_build(variant_doc: dict, path: Path, linkage, errors: list[str]):
    where = f"{path}: [build]"
    if "build" not in variant_doc:
        fail(errors, f"{path}: missing required table '[build]'")
        return None
    build = variant_doc["build"]
    if not isinstance(build, dict):
        fail(errors, f"{path}: '[build]' must be a table")
        return None
    check_unknown_keys(build, BUILD_KEYS, where, errors)

    driver = require_nonempty_str(build, "driver", where, errors)
    if driver is not None and driver not in DRIVER_VALUES:
        fail(
            errors,
            f"{where}: 'driver' must be one of "
            f"{', '.join(repr(v) for v in DRIVER_VALUES)}, got '{driver}'",
        )

    # toolchain / image are mutually exclusive and driven by linkage class.
    has_toolchain = "toolchain" in build
    has_image = "image" in build
    if linkage == "fully-static":
        if not has_toolchain:
            fail(
                errors,
                f"{where}: linkage 'fully-static' requires "
                f"'toolchain = \"{TOOLCHAIN_VALUE}\"'",
            )
        else:
            toolchain = build["toolchain"]
            if not isinstance(toolchain, str):
                fail(errors, f"{where}: 'toolchain' must be a string")
            elif toolchain != TOOLCHAIN_VALUE:
                fail(
                    errors,
                    f"{where}: 'toolchain' must be '{TOOLCHAIN_VALUE}' for "
                    f"linkage 'fully-static', got '{toolchain}'",
                )
        if has_image:
            fail(
                errors,
                f"{where}: linkage 'fully-static' must NOT specify 'image' "
                "(use 'toolchain' instead)",
            )
    elif linkage == "driver-dependent":
        if not has_image:
            fail(
                errors,
                f"{where}: linkage 'driver-dependent' requires 'image' pinned "
                "by digest: \"<ref>@sha256:<64-hex>\"",
            )
        else:
            image = build["image"]
            if not isinstance(image, str):
                fail(errors, f"{where}: 'image' must be a string")
            elif not RE_IMAGE.match(image):
                fail(
                    errors,
                    f"{where}: 'image' must be pinned by digest as "
                    f"\"<ref>@sha256:<64-hex>\", got '{image}'",
                )
        if has_toolchain:
            fail(
                errors,
                f"{where}: linkage 'driver-dependent' must NOT specify "
                "'toolchain' (use a pinned 'image' instead)",
            )

    args = check_str_list(build, "args", where, errors, nonempty=False)
    if args is not None:
        for arg in args:
            if "-march=native" in arg or "-mtune=native" in arg or "target-cpu=native" in arg:
                fail(
                    errors,
                    f"{where}: published recipes must not pass host-native ISA leakage flags ('-march=native', '-mtune=native', 'target-cpu=native'): '{arg}'",
                )
            if RE_NATIVE_ON.search(arg):
                fail(
                    errors,
                    f"{where}: published recipes must not enable host-native "
                    f"code generation (GGML_NATIVE must be OFF): '{arg}'",
                )

    targets = check_str_list(
        build, "targets", where, errors, nonempty=True, pattern=RE_EXECUTABLE
    )

    if driver is None or targets is None:
        return None
    result = {"driver": driver, "args": args if args is not None else [], "targets": targets}
    if has_toolchain and isinstance(build.get("toolchain"), str):
        result["toolchain"] = build["toolchain"]
    if has_image and isinstance(build.get("image"), str):
        result["image"] = build["image"]
    return result


def validate_prebuilt(
    variant_doc: dict, path: Path, package_executable, errors: list[str]
):
    """Validate the ``[prebuilt]`` table of a ``mode = "prebuilt"`` recipe.

    Pins the exact upstream release asset (URL(s), archive SHA-256, archive
    format, executable path). The build harness (0C) downloads the asset and
    0G verifies the exact same ELF through the identical linkage,
    clean-runtime and real-inference gates as a ``mode = "build"`` artifact
    (ARCHITECTURE.md §1, §4, §6).
    """
    where = f"{path}: [prebuilt]"
    if "prebuilt" not in variant_doc:
        fail(
            errors,
            f"{path}: mode 'prebuilt' requires a '[prebuilt]' table "
            "{ urls, sha256, archive_format, executable_path"
            "[, executable_sha256][, companions] }",
        )
        return None
    prebuilt = variant_doc["prebuilt"]
    if not isinstance(prebuilt, dict):
        fail(errors, f"{path}: '[prebuilt]' must be a table")
        return None
    check_unknown_keys(prebuilt, PREBUILT_KEYS, where, errors)

    # urls: non-empty array of https:// URLs, no whitespace, no duplicates.
    urls = None
    if "urls" not in prebuilt:
        fail(errors, f"{where}: missing required key 'urls'")
    else:
        raw_urls = prebuilt["urls"]
        if not isinstance(raw_urls, list):
            fail(errors, f"{where}: 'urls' must be an array of strings")
        else:
            urls = []
            seen_urls: set[str] = set()
            for index, url in enumerate(raw_urls):
                entry_where = f"{where}: urls[{index}]"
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

    archive_sha = require_str(prebuilt, "sha256", where, errors)
    if archive_sha is not None and not RE_SHA256.match(archive_sha):
        fail(
            errors,
            f"{where}: 'sha256' must be a 64-character lowercase hex digest "
            f"of the downloaded upstream asset, got '{archive_sha}'",
        )

    archive_format = require_nonempty_str(prebuilt, "archive_format", where, errors)
    if archive_format is not None and archive_format not in ARCHIVE_FORMAT_VALUES:
        fail(
            errors,
            f"{where}: 'archive_format' must be one of "
            f"{', '.join(repr(v) for v in ARCHIVE_FORMAT_VALUES)}, "
            f"got '{archive_format}'",
        )

    executable_path = require_nonempty_str(prebuilt, "executable_path", where, errors)
    if executable_path is not None:
        if any(ch.isspace() or ch == "\x00" for ch in executable_path):
            fail(
                errors,
                f"{where}: 'executable_path' must not contain whitespace or "
                f"NUL: '{executable_path}'",
            )
        check_rel_path(executable_path, where, "executable_path", errors)
        if (
            archive_format == "raw"
            and package_executable is not None
            and executable_path != package_executable
        ):
            fail(
                errors,
                f"{where}: with archive_format 'raw', 'executable_path' must "
                f"equal [package].executable '{package_executable}', got "
                f"'{executable_path}'",
            )

    # executable_sha256: OPTIONAL. Present = the digest is pinned ahead of
    # verification; absent = the digest is computed and recorded during 0C/0G
    # staging (the staged meta.json / release manifest then carries it).
    executable_sha = None
    if "executable_sha256" in prebuilt:
        executable_sha = require_str(prebuilt, "executable_sha256", where, errors)
        if executable_sha is not None and not RE_SHA256.match(executable_sha):
            fail(
                errors,
                f"{where}: 'executable_sha256' must be a 64-character "
                f"lowercase hex digest, got '{executable_sha}'",
            )

    # companions: OPTIONAL array of companion upstream archives (e.g.
    # llama.cpp's split cudart-*.tar.gz runtime bundles) extracted into the
    # SAME immutable install directory as the main asset (owner-approved
    # Option 1 amendment, ARCHITECTURE.md §4). Default [] in the canonical
    # merged JSON.
    companions = validate_companions(prebuilt, where, errors)

    if (
        urls is None
        or archive_sha is None
        or archive_format is None
        or executable_path is None
    ):
        return None
    result = {
        "urls": urls,
        "sha256": archive_sha,
        "archive_format": archive_format,
        "executable_path": executable_path,
        "companions": companions,
    }
    if executable_sha is not None:
        result["executable_sha256"] = executable_sha
    return result


def validate_companions(prebuilt: dict, where: str, errors: list[str]) -> list[dict]:
    """Validate the optional ``companions`` array of a ``[prebuilt]`` table.

    Each entry pins one split upstream runtime archive:
    ``{ urls, sha256, archive_format }``. Companion archives are always real
    archives (never ``"raw"``). The canonical merged JSON always carries the
    key (default ``[]``) so the merged shape is option-independent.
    """
    companions: list[dict] = []
    if "companions" not in prebuilt:
        return companions
    raw_companions = prebuilt["companions"]
    if not isinstance(raw_companions, list):
        fail(errors, f"{where}: 'companions' must be an array of tables")
        return companions
    for index, comp in enumerate(raw_companions):
        entry_where = f"{where}: companions[{index}]"
        if not isinstance(comp, dict):
            fail(errors, f"{entry_where}: must be a table")
            continue
        check_unknown_keys(comp, COMPANION_KEYS, entry_where, errors)
        check_missing_keys(comp, COMPANION_KEYS, entry_where, errors)

        # urls: non-empty array of https:// URLs, no whitespace, no duplicates.
        comp_urls = None
        if "urls" not in comp:
            fail(errors, f"{entry_where}: missing required key 'urls'")
        else:
            raw_urls = comp["urls"]
            if not isinstance(raw_urls, list):
                fail(errors, f"{entry_where}: 'urls' must be an array of strings")
            else:
                comp_urls = []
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
                    fail(errors, f"{entry_where}: 'urls' must be a non-empty array")
                    comp_urls = None

        comp_sha = require_str(comp, "sha256", entry_where, errors)
        if comp_sha is not None and not RE_SHA256.match(comp_sha):
            fail(
                errors,
                f"{entry_where}: 'sha256' must be a 64-character lowercase "
                f"hex digest, got '{comp_sha}'",
            )

        comp_format = require_nonempty_str(comp, "archive_format", entry_where, errors)
        if comp_format is not None and comp_format not in COMPANION_ARCHIVE_FORMAT_VALUES:
            fail(
                errors,
                f"{entry_where}: 'archive_format' must be one of "
                f"{', '.join(repr(v) for v in COMPANION_ARCHIVE_FORMAT_VALUES)} "
                f"(a companion is never a raw executable), got '{comp_format}'",
            )

        if comp_urls is not None and comp_sha is not None and comp_format is not None:
            companions.append(
                {
                    "urls": comp_urls,
                    "sha256": comp_sha,
                    "archive_format": comp_format,
                }
            )
    return companions


def validate_compatibility(variant_doc: dict, path: Path, mode, errors: list[str]):
    where = f"{path}: [compatibility]"
    if "compatibility" not in variant_doc:
        fail(errors, f"{path}: missing required table '[compatibility]'")
        return None
    compat = variant_doc["compatibility"]
    if not isinstance(compat, dict):
        fail(errors, f"{path}: '[compatibility]' must be a table")
        return None
    check_unknown_keys(compat, COMPATIBILITY_KEYS, where, errors)

    os_value = require_nonempty_str(compat, "os", where, errors)
    if os_value is not None and os_value not in OS_VALUES:
        fail(
            errors,
            f"{where}: 'os' must be one of "
            f"{', '.join(repr(v) for v in OS_VALUES)} in schema v1, "
            f"got '{os_value}'",
        )

    arch = require_nonempty_str(compat, "arch", where, errors)
    if arch is not None and arch not in ARCH_VALUES:
        fail(
            errors,
            f"{where}: 'arch' must be one of "
            f"{', '.join(repr(v) for v in ARCH_VALUES)}, got '{arch}'",
        )

    backend = require_nonempty_str(compat, "backend", where, errors)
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

    cpu_features = check_str_list(
        compat,
        "cpu_features",
        where,
        errors,
        nonempty=False,
        pattern=RE_CPU_FEATURE,
        dedupe=True,
    )

    linkage = require_nonempty_str(compat, "linkage", where, errors)
    if linkage is not None and linkage not in LINKAGE_VALUES:
        if linkage == "external":
            fail(
                errors,
                f"{where}: linkage 'external' is not a recipe-built linkage; "
                "v1 recipes must declare 'fully-static', 'driver-dependent' "
                "or 'prebuilt-upstream' "
                "(ARCHITECTURE.md §5: an external binary cannot be relabeled "
                "as an official package)",
            )
        else:
            fail(
                errors,
                f"{where}: 'linkage' must be one of "
                f"{', '.join(repr(v) for v in LINKAGE_VALUES)}, got '{linkage}'",
            )

    # Owner-approved Option 1 amendment (ARCHITECTURE.md §5): the
    # "prebuilt-upstream" class classifies a verified official upstream
    # Linux release binary and is only valid with mode = "prebuilt".
    if linkage in ("prebuilt-upstream", "managed-python") and mode != "prebuilt":
        fail(
            errors,
            f"{where}: linkage '{linkage}' is only valid with "
            "mode = \"prebuilt\" (it classifies a verified official "
            "upstream release binary; mode = \"build\" artifacts must be "
            "'fully-static' or 'driver-dependent')",
        )

    formats = check_str_list(
        compat, "formats", where, errors, nonempty=True, pattern=RE_FORMAT
    )

    result = {
        "os": os_value,
        "arch": arch,
        "backend": backend,
        "cpu_features": cpu_features if cpu_features is not None else [],
        "linkage": linkage,
        "formats": formats,
    }

    if linkage == "managed-python":
        linux = os_value == "linux" and (arch == "x86_64" or (arch == "aarch64" and backend in ("cpu", "cuda")))
        mac = os_value == "darwin" and arch == "aarch64" and backend in ("metal", "cpu")
        if not (linux or mac):
            fail(errors, f"{where}: unsupported managed Python platform")
        if any(fmt not in ("gguf", "safetensors") for fmt in formats or []):
            fail(errors, f"{where}: managed Python requires direct GGUF or safetensors support")
    native_sycl = backend == "sycl" and (linkage != "managed-python" or "sycl" in compat)
    if native_sycl or backend == "rocm":
        if os_value != "linux" or arch != "x86_64" or not (
            linkage in ("prebuilt-upstream", "managed-python") or (backend == "rocm" and linkage == "driver-dependent")
        ):
            fail(errors, f"{where}: native {backend} requires Linux x86_64 and supported GPU linkage")
    if backend == "hip" or (backend == "sycl" and not native_sycl):
        if linkage != "managed-python":
            fail(errors, f"{where}: {backend} requires managed-python linkage")
        pattern = re.compile(r"^gfx[0-9a-f]+$" if backend == "hip" else r"^intel-arc$")
        result["gpu_targets"] = check_str_list(
            compat, "gpu_targets", where, errors, nonempty=True, pattern=pattern, dedupe=True
        )
    elif "gpu_targets" in compat:
        fail(errors, f"{where}: gpu_targets requires hip or sycl")

    # glibc_min: REQUIRED on Linux iff linkage is "driver-dependent" or
    # "prebuilt-upstream" (both run against the host glibc runtime);
    # MUST BE ABSENT on Darwin or when linkage == "fully-static".
    requires_glibc = os_value == "linux" and linkage in GLIBC_REQUIRED_LINKAGES
    if "glibc_min" in compat:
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
            glibc = require_str(compat, "glibc_min", where, errors)
            if glibc is not None and not RE_GLIBC.match(glibc):
                fail(
                    errors,
                    f"{where}: 'glibc_min' must look like \"<major>.<minor>\" "
                    f"(e.g. \"2.28\"), got '{glibc}'",
                )
            if glibc is not None:
                result["glibc_min"] = glibc
    elif requires_glibc:
        fail(
            errors,
            f"{where}: linkage '{linkage}' on linux requires 'glibc_min' "
            "(the minimum host glibc symbol version requirement)",
        )

    # cuda: REQUIRED iff backend == "cuda"; MUST BE ABSENT otherwise.
    if "cuda" in compat:
        if backend != "cuda":
            fail(
                errors,
                f"{where}: '[compatibility.cuda]' must be omitted unless "
                f"backend == \"cuda\" (backend is '{backend}')",
            )
        else:
            cuda = compat["cuda"]
            cuda_where = f"{where}: cuda"
            if not isinstance(cuda, dict):
                fail(errors, f"{cuda_where}: must be a table")
            else:
                check_unknown_keys(cuda, CUDA_KEYS, cuda_where, errors)
                toolkit = require_nonempty_str(cuda, "toolkit_version", cuda_where, errors)
                min_driver = require_nonempty_str(
                    cuda, "min_driver_version", cuda_where, errors
                )
                sm_targets = check_str_list(
                    cuda,
                    "sm_targets",
                    cuda_where,
                    errors,
                    nonempty=True,
                    pattern=RE_SM_TARGET,
                    dedupe=True,
                )
                ptx_targets = check_str_list(
                    cuda,
                    "ptx_targets",
                    cuda_where,
                    errors,
                    nonempty=False,
                    pattern=RE_SM_TARGET,
                    dedupe=True,
                )
                if toolkit is not None and min_driver is not None and sm_targets is not None:
                    result["cuda"] = {
                        "toolkit_version": toolkit,
                        "min_driver_version": min_driver,
                        "sm_targets": sm_targets,
                        "ptx_targets": ptx_targets if ptx_targets is not None else [],
                    }
    elif backend == "cuda":
        fail(
            errors,
            f"{where}: backend 'cuda' requires a '[compatibility.cuda]' table "
            "{ toolkit_version, min_driver_version, sm_targets, ptx_targets }",
        )

    # vulkan: REQUIRED iff backend == "vulkan"; MUST BE ABSENT otherwise.
    if "vulkan" in compat:
        if backend != "vulkan":
            fail(
                errors,
                f"{where}: '[compatibility.vulkan]' must be omitted unless "
                f"backend == \"vulkan\" (backend is '{backend}')",
            )
        else:
            vulkan = compat["vulkan"]
            vulkan_where = f"{where}: vulkan"
            if not isinstance(vulkan, dict):
                fail(errors, f"{vulkan_where}: must be a table")
            else:
                check_unknown_keys(vulkan, VULKAN_KEYS, vulkan_where, errors)
                min_api = require_nonempty_str(
                    vulkan, "min_api_version", vulkan_where, errors
                )
                discovery = require_nonempty_str(
                    vulkan, "loader_discovery", vulkan_where, errors
                )
                if discovery is not None and discovery not in LOADER_DISCOVERY_VALUES:
                    fail(
                        errors,
                        f"{vulkan_where}: 'loader_discovery' must be one of "
                        f"{', '.join(repr(v) for v in LOADER_DISCOVERY_VALUES)}, "
                        f"got '{discovery}'",
                    )
                if min_api is not None and discovery in LOADER_DISCOVERY_VALUES:
                    result["vulkan"] = {
                        "min_api_version": min_api,
                        "loader_discovery": discovery,
                    }
    elif backend == "vulkan":
        fail(
            errors,
            f"{where}: backend 'vulkan' requires a '[compatibility.vulkan]' "
            "table { min_api_version, loader_discovery }",
        )

    # sycl: REQUIRED iff backend == "sycl"; MUST BE ABSENT otherwise.
    if "sycl" in compat:
        if not native_sycl:
            fail(
                errors,
                f"{where}: '[compatibility.sycl]' must be omitted unless "
                f"backend == \"sycl\" (backend is '{backend}')",
            )
        else:
            sycl = compat["sycl"]
            sycl_where = f"{where}: sycl"
            if not isinstance(sycl, dict):
                fail(errors, f"{sycl_where}: must be a table")
            else:
                check_unknown_keys(sycl, SYCL_KEYS, sycl_where, errors)
                runtime_version = require_nonempty_str(
                    sycl, "runtime_version", sycl_where, errors
                )
                discovery = require_nonempty_str(
                    sycl, "loader_discovery", sycl_where, errors
                )
                if discovery is not None and discovery not in SYCL_LOADER_VALUES:
                    fail(
                        errors,
                        f"{sycl_where}: 'loader_discovery' must be one of "
                        f"{', '.join(repr(v) for v in SYCL_LOADER_VALUES)}, "
                        f"got '{discovery}'",
                    )
                if runtime_version is not None and discovery in SYCL_LOADER_VALUES:
                    result["sycl"] = {
                        "runtime_version": runtime_version,
                        "loader_discovery": discovery,
                    }
    elif native_sycl:
        fail(
            errors,
            f"{where}: backend 'sycl' requires a '[compatibility.sycl]' "
            "table { runtime_version, loader_discovery }",
        )

    # rocm: REQUIRED iff backend == "rocm"; MUST BE ABSENT otherwise.
    if "rocm" in compat:
        if backend != "rocm":
            fail(
                errors,
                f"{where}: '[compatibility.rocm]' must be omitted unless "
                f"backend == \"rocm\" (backend is '{backend}')",
            )
        else:
            rocm = compat["rocm"]
            rocm_where = f"{where}: rocm"
            if not isinstance(rocm, dict):
                fail(errors, f"{rocm_where}: must be a table")
            else:
                check_unknown_keys(rocm, ROCM_KEYS, rocm_where, errors)
                runtime_version = require_nonempty_str(
                    rocm, "runtime_version", rocm_where, errors
                )
                if runtime_version is not None:
                    result["rocm"] = {"runtime_version": runtime_version}
                    if "gfx_targets" in rocm:
                        result["rocm"]["gfx_targets"] = check_str_list(
                            rocm, "gfx_targets", rocm_where, errors, nonempty=True,
                            pattern=re.compile(r"^gfx[0-9a-f]+$"), dedupe=True
                        )
    elif backend == "rocm":
        fail(
            errors,
            f"{where}: backend 'rocm' requires a '[compatibility.rocm]' "
            "table { runtime_version }",
        )

    if result.get("formats") is None:
        return None
    return result


def validate_package(variant_doc: dict, path: Path, mode, errors: list[str]):
    where = f"{path}: [package]"
    if "package" not in variant_doc:
        fail(errors, f"{path}: missing required table '[package]'")
        return None
    package = variant_doc["package"]
    if not isinstance(package, dict):
        fail(errors, f"{path}: '[package]' must be a table")
        return None
    check_unknown_keys(package, PACKAGE_KEYS, where, errors)

    executable = require_nonempty_str(package, "executable", where, errors)
    if executable is not None:
        if "/" in executable or not RE_EXECUTABLE.match(executable):
            fail(
                errors,
                f"{where}: 'executable' must be a plain file name inside the "
                f"package, got '{executable}'",
            )

    adapter = require_nonempty_str(package, "adapter", where, errors)
    if adapter is not None and not RE_ADAPTER.match(adapter):
        fail(
            errors,
            f"{where}: 'adapter' has an invalid format: '{adapter}'",
        )

    adapter_version = require_int(package, "adapter_version", where, errors, minimum=1)

    # upstream_license: OPTIONAL. Records the upstream license as an SPDX
    # expression (e.g. "MIT") or an https:// URL. Only valid for
    # mode = "prebuilt" recipes that ship no in-archive license files:
    # llmmgr downloads the verified binary directly from upstream rather
    # than redistributing license texts (owner-approved Option 1
    # amendment, ARCHITECTURE.md §4). MUST NOT be present for mode = "build"
    # (the pinned upstream tree's license texts are bundled instead).
    upstream_license = None
    if "upstream_license" in package:
        if mode != "prebuilt":
            fail(
                errors,
                f"{where}: 'upstream_license' is only valid for mode "
                "'prebuilt' recipes (mode 'build' must bundle "
                "'license_files' from the pinned upstream tree)",
            )
        else:
            upstream_license = require_nonempty_str(
                package, "upstream_license", where, errors
            )

    # license_files: REQUIRED non-empty for mode = "build". For
    # mode = "prebuilt" it may be omitted or empty IFF upstream_license is
    # set; otherwise at least one of the two must carry the license record.
    license_files: list[str] | None
    if mode == "build":
        license_files = check_str_list(
            package, "license_files", where, errors, nonempty=True
        )
    else:
        if "license_files" in package:
            license_files = check_str_list(
                package, "license_files", where, errors, nonempty=False
            )
        else:
            license_files = []
        if not license_files and upstream_license is None:
            fail(
                errors,
                f"{where}: mode 'prebuilt' requires non-empty "
                "'license_files' or an 'upstream_license' reference "
                "(SPDX expression or https:// URL)",
            )
    if license_files:
        seen_bases: set[str] = set()
        for index, entry in enumerate(license_files):
            if not check_rel_path(entry, where, f"license_files[{index}]", errors):
                continue
            base = entry.rsplit("/", 1)[-1]
            if base in seen_bases:
                fail(
                    errors,
                    f"{where}: license_files basename collision '{base}' — "
                    "staged licenses/ cannot hold two files with one name",
                )
                continue
            seen_bases.add(base)

    if executable is None or adapter is None or adapter_version is None:
        return None
    result = {
        "executable": executable,
        "adapter": adapter,
        "adapter_version": adapter_version,
    }
    if license_files is not None:
        result["license_files"] = license_files
    if upstream_license is not None:
        result["upstream_license"] = upstream_license
    return result
# --------------------------------------------------------------------------
# Merge + CLI
# --------------------------------------------------------------------------

USAGE = """usage: validate-recipe.py <variant.toml>
       validate-recipe.py <source.toml> <variant.toml>

Validate a Recipe Schema v1 document pair, merge it, and print the canonical
merged JSON to stdout. With one argument, the sibling source.toml of the
variant file is used. Exit code 0 on success, 1 on any failure.
"""


def canonical_json(document: dict) -> str:
    """Canonical encoding: sorted keys, 2-space indent, LF, one trailing NL."""
    return json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def validate_pair(source_path: Path, variant_path: Path) -> tuple[dict | None, list[str]]:
    errors: list[str] = []

    source_doc = load_toml(source_path, errors)
    variant_doc = load_toml(variant_path, errors)
    if source_doc is None or variant_doc is None:
        return None, errors
    if not isinstance(source_doc, dict):
        fail(errors, f"{source_path}: top level must be a table")
        return None, errors
    if not isinstance(variant_doc, dict):
        fail(errors, f"{variant_path}: top level must be a table")
        return None, errors

    source = validate_source(source_doc, source_path, errors)
    variant = validate_variant(variant_doc, variant_path, errors)
    if variant is None:
        return None, errors

    mode = variant["mode"]
    if mode not in MODE_VALUES:
        # The mode error is already recorded; without a valid mode the
        # [build]/[prebuilt] requirements are undecidable.
        return None, errors

    # Cross-field rules need the compatibility block first.
    compat_raw = variant_doc.get("compatibility")
    linkage = None
    if isinstance(compat_raw, dict):
        linkage_value = compat_raw.get("linkage")
        if isinstance(linkage_value, str) and linkage_value in LINKAGE_VALUES:
            linkage = linkage_value

    compatibility = validate_compatibility(variant_doc, variant_path, mode, errors)
    package = validate_package(variant_doc, variant_path, mode, errors)

    build = None
    prebuilt = None
    if mode == "build":
        if "prebuilt" in variant_doc:
            fail(
                errors,
                f"{variant_path}: mode 'build' must NOT specify a "
                "'[prebuilt]' table (only mode = \"prebuilt\" may)",
            )
        build = validate_build(variant_doc, variant_path, linkage, errors)
    else:  # mode == "prebuilt"
        if "build" in variant_doc:
            fail(
                errors,
                f"{variant_path}: mode 'prebuilt' must NOT specify a "
                "'[build]' table (upstream release assets are verified, "
                "not compiled)",
            )
        package_executable = (
            package.get("executable") if isinstance(package, dict) else None
        )
        prebuilt = validate_prebuilt(
            variant_doc, variant_path, package_executable, errors
        )

    if source is None or compatibility is None or package is None:
        return None, errors
    if mode == "build" and build is None:
        return None, errors
    if mode == "prebuilt" and prebuilt is None:
        return None, errors

    name = source_doc.get("name")
    schema = source_doc.get("schema")
    merged = {
        "schema": schema if type(schema) is int else None,
        "name": name if isinstance(name, str) else None,
        "revision": variant["revision"],
        "variant": variant["variant"],
        "mode": mode,
        "source": source,
        "patches": variant["patches"],
        # Exactly one of build/prebuilt is non-null, selected by mode; both
        # keys are always present so the merged shape is mode-independent.
        "build": build,
        "prebuilt": prebuilt,
        "compatibility": compatibility,
        "package": package,
    }
    return merged, errors


def main(argv: list[str]) -> int:
    args = argv[1:]
    if len(args) == 1 and args[0] in ("-h", "--help"):
        sys.stdout.write(USAGE)
        return 0
    if len(args) == 1:
        variant_path = Path(args[0])
        if variant_path.name == "source.toml":
            sys.stderr.write(
                "error: a single argument must be a variant recipe file, "
                "not source.toml\n" + USAGE
            )
            return 1
        source_path = variant_path.parent / "source.toml"
        if not source_path.is_file():
            sys.stderr.write(
                f"error: cannot locate sibling source.toml next to "
                f"{variant_path}\n"
            )
            return 1
    elif len(args) == 2:
        source_path = Path(args[0])
        variant_path = Path(args[1])
        if source_path.resolve() == variant_path.resolve():
            sys.stderr.write(
                "error: source and variant recipe files must differ\n" + USAGE
            )
            return 1
    else:
        sys.stderr.write("error: expected 1 or 2 recipe file arguments\n" + USAGE)
        return 1

    merged, errors = validate_pair(source_path, variant_path)
    if errors:
        for message in errors:
            sys.stderr.write(f"error: {message}\n")
        return 1
    assert merged is not None
    sys.stdout.write(canonical_json(merged))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))


