#!/usr/bin/env python3
"""Generate 0B .artifact.json entries from mode = "prebuilt" Recipe Schema v1 files.

Enables prebuilt-only channel snapshot publishing (prebuilt-first policy,
ARCHITECTURE.md §1/§4/§6) without running a source-build CI matrix:

  1. Discovers every recipes/*/*.toml (excluding source.toml) and validates it
     through the frozen 0A validator (recipes/schema/v1/validate-recipe.py).
  2. Selects mode == "prebuilt" recipes (optionally narrowed by --filter),
     enforcing the 0F publish-status hard gate (docs/licensing/publish-status.json:
     only targets with status == "PUBLISH" are emitted).
  3. Computes provenance.recipe_sha256 as the SHA-256 of the canonical merged
     recipe JSON produced by validate-recipe.py (registry-schema.md §5).
  4. Resolves the exact byte size of every pinned upstream archive and
     companion archive (via --sizes-json for offline tests, or HTTPS HEAD /
     Range probe against the pinned upstream URLs; fail-closed if unknown).
  5. Writes one canonical <base>.artifact.json per recipe into --out-dir,
     ready for scripts/sign-snapshot.sh (build/release/snapshot.py).

Python 3 stdlib only. Zero signing keys, zero re-hosting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import NoReturn

from engine_features import artifact_features

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCK_DIR = REPO_ROOT / "internal/engines/installer"
DEFAULT_RECIPES_DIR = REPO_ROOT / "recipes"
DEFAULT_PUBLISH_STATUS = REPO_ROOT / "docs" / "licensing" / "publish-status.json"
VALIDATE_RECIPE = REPO_ROOT / "recipes" / "schema" / "v1" / "validate-recipe.py"

USER_AGENT = "llm-manager-registry-builder/1"
HTTP_TIMEOUT_SECONDS = 30

RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
RE_CONTENT_RANGE = re.compile(r"^bytes\s+\d+-\d+/(\d+)$", re.IGNORECASE)


class PrebuiltArtifactError(Exception):
    """Fatal prebuilt artifact emission error; message goes to stderr, exit 1."""


def fail(message: str) -> NoReturn:
    raise PrebuiltArtifactError(message)


def canonical_bytes(doc: dict) -> bytes:
    return (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_publish_targets(path: Path) -> dict[str, dict]:
    if not path.is_file():
        fail(f"publish-status file not found: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        fail(f"publish-status '{path}' is not readable JSON: {exc}")
    if not isinstance(doc, dict) or doc.get("schema") != 1 or not isinstance(doc.get("targets"), dict):
        fail(f"publish-status '{path}' is malformed (expected schema 1 + targets object)")
    return doc["targets"]


def validate_recipe(recipe_path: Path) -> tuple[dict, str]:
    """Run the frozen 0A validator; return (merged_doc, canonical_json_sha256)."""
    if not VALIDATE_RECIPE.is_file():
        fail(f"frozen 0A validator not found: {VALIDATE_RECIPE}")
    proc = subprocess.run(
        [sys.executable, str(VALIDATE_RECIPE), str(recipe_path)],
        capture_output=True,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        fail(f"validate-recipe.py rejected '{recipe_path}':\n{detail}")
    raw = proc.stdout
    recipe_sha = hashlib.sha256(raw).hexdigest()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        fail(f"validate-recipe.py produced invalid JSON for '{recipe_path}': {exc}")
    return doc, recipe_sha


def probe_https_size(url: str, timeout: int = HTTP_TIMEOUT_SECONDS) -> int | None:
    """Resolve exact byte size of an HTTPS asset via HEAD (or Range: bytes=0-0 fallback)."""
    if not url.startswith("https://"):
        fail(f"refusing non-HTTPS URL: {url!r}")

    # 1. Try HEAD (most CDNs including GitHub Releases return Content-Length).
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cl = resp.headers.get("Content-Length")
            if cl is not None and cl.strip().isdigit():
                size = int(cl.strip())
                if size >= 1:
                    return size
    except urllib.error.HTTPError as exc:
        # Signed S3/Azure CDN URLs often return 403/400 on HEAD while
        # allowing GET with Range: bytes=0-0.
        if exc.code not in (400, 403, 405, 501):
            return None
    except (urllib.error.URLError, TimeoutError, OSError):
        return None

    # 2. Fallback: GET with Range: bytes=0-0 and parse Content-Range total size.
    req = urllib.request.Request(
        url,
        method="GET",
        headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cr = resp.headers.get("Content-Range")
            if cr:
                m = RE_CONTENT_RANGE.match(cr.strip())
                if m:
                    size = int(m.group(1))
                    if size >= 1:
                        return size
            cl = resp.headers.get("Content-Length")
            if resp.status == 200 and cl is not None and cl.strip().isdigit():
                size = int(cl.strip())
                if size >= 1:
                    return size
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
        return None
    return None


def resolve_urls_size(
    urls: list[str],
    sizes_map: dict[str, int] | None,
    cache: dict[str, int],
    label: str,
) -> int:
    for url in urls:
        if url in cache:
            return cache[url]
        if sizes_map is not None and url in sizes_map:
            val = sizes_map[url]
            if type(val) is not int or val < 1:
                fail(f"{label}: --sizes-json entry for '{url}' must be an integer >= 1, got {val!r}")
            cache[url] = val
            return val
    if sizes_map is not None:
        # Offline map was provided; fail closed if any URL is missing from it.
        fail(f"{label}: no URL found in --sizes-json: {urls}")
    for url in urls:
        size = probe_https_size(url)
        if size is not None:
            cache[url] = size
            return size
    fail(f"{label}: failed to resolve byte size via HTTPS HEAD/Range from any URL: {urls}")


def matches_filters(recipe_dir_name: str, name: str, variant: str, filters: list[str]) -> bool:
    if not filters:
        return True
    target = f"{name}/{variant}"
    for f in filters:
        if f in (recipe_dir_name, name, target):
            return True
    return False


def build_artifact(
    merged: dict,
    recipe_sha: str,
    sizes_map: dict[str, int] | None,
    size_cache: dict[str, int],
    recipe_path: Path,
) -> dict:
    name = str(merged["name"])
    variant = str(merged["variant"])
    target = f"{name}/{variant}"
    source = merged["source"]
    compat = merged["compatibility"]
    pkg = merged["package"]
    pb = merged["prebuilt"]

    exe_sha = pb.get("executable_sha256")
    if not isinstance(exe_sha, str) or not RE_SHA256.match(exe_sha):
        fail(
            f"{target}: prebuilt.executable_sha256 must be pinned (64-hex) "
            "before publishing into a signed snapshot"
        )

    urls = list(pb["urls"])
    size = resolve_urls_size(urls, sizes_map, size_cache, f"{target} main asset")

    artifact: dict = {
        "name": name,
        "variant": variant,
        "upstream_version": str(source["upstream_version"]),
        "commit": str(source["commit"]),
        "recipe_revision": int(merged["revision"]),
        "mode": "prebuilt",
        "adapter": str(pkg["adapter"]),
        "adapter_version": int(pkg["adapter_version"]),
        "executable": str(pkg["executable"]),
        "os": str(compat["os"]),
        "arch": str(compat["arch"]),
        "backend": str(compat["backend"]),
        "linkage": str(compat["linkage"]),
        "cpu_features": list(compat["cpu_features"]),
        "formats": list(compat["formats"]),
        "supported_architectures": None,
        "archive_format": str(pb["archive_format"]),
        "executable_path": str(pb["executable_path"]),
        "sha256": str(pb["sha256"]),
        "size": size,
        "executable_sha256": exe_sha,
        "urls": urls,
        "provenance": {
            "recipe_sha256": recipe_sha,
        },
    }
    if compat.get("glibc_min") is not None:
        artifact["glibc_min"] = str(compat["glibc_min"])
    backend = compat["backend"]
    if backend in ("cuda", "vulkan", "sycl", "rocm"):
        artifact[backend] = compat[backend]

    raw_companions = pb.get("companions") or []
    if raw_companions:
        companions = []
        for idx, comp in enumerate(raw_companions):
            comp_urls = list(comp["urls"])
            comp_size = resolve_urls_size(
                comp_urls, sizes_map, size_cache, f"{target} companion[{idx}]"
            )
            companions.append(
                {
                    "urls": comp_urls,
                    "sha256": str(comp["sha256"]),
                    "size": comp_size,
                    "archive_format": str(comp["archive_format"]),
                }
            )
        artifact["companions"] = companions
    if artifact["linkage"] == "managed-python":
        bind_python_lock(artifact, verified_python_lock(merged, recipe_path))
    artifact["features"] = artifact_features(artifact)
    return artifact


def python_lock_name(variant: str) -> str:
    if not re.fullmatch(r"prebuilt-[a-z0-9][a-z0-9._-]*", variant):
        fail(f"unsupported managed Python recipe {variant}")
    return f"vllm-{variant.removeprefix('prebuilt-')}-requirements.txt"


def python_lock_header(version: str, recipe: dict) -> str:
    uv = recipe["prebuilt"]
    header = f"# llmmgr vllm {version} {recipe['variant']} r{recipe['revision']} "
    return header + " ".join(c["sha256"] for c in [uv, *uv.get("companions", [])]) + "\n"


def verified_python_lock(merged: dict, recipe_path: Path, lock_dir=None) -> tuple[Path, str, int]:
    """Resolve the signed primary asset for both rotation and publication."""
    variant = merged["variant"]
    if merged["name"] != "vllm":
        fail(f"unsupported managed Python recipe {variant}")
    lock_name = python_lock_name(variant)
    path = Path("internal/engines/installer") / lock_name
    try:
        data = ((lock_dir or LOCK_DIR) / lock_name).read_bytes()
    except OSError as exc:
        fail(f"{variant}: unavailable wheel lock: {exc}")
    if len(data) > 4 * 1024 * 1024:
        fail(f"{variant}: oversized wheel lock")
    digest = hashlib.sha256(data).hexdigest()
    recipe = recipe_path.read_text()
    version = merged["source"]["upstream_version"]
    header = python_lock_header(version, merged)
    if not data.startswith(header.encode()) or f"{lock_name} SHA-256: {digest}" not in recipe:
        fail(f"{variant}: wheel lock does not match the version, recipe or companions")
    pins = data.decode().replace("\\\n", "").splitlines()[1:]
    for line in pins:
        if not line or line.startswith(("#", "--index-url https://", "--extra-index-url https://")):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_.-]+(?:==\S+| @ https://\S+\.whl)(?:\s+--hash=sha256:[0-9a-f]{64})+", line):
            fail(f"{variant}: unpinned wheel requirement {line[:80]}")
    ver = re.escape(version.removeprefix("v"))
    if not any(re.match(rf"vllm(?:=={ver}(?:\+\S+)? | @ https://\S+/vllm-{ver}(?:%2B|\+|-))", pin) for pin in pins):
        fail(f"{variant}: missing matching vLLM wheel")
    if merged["compatibility"]["backend"] == "metal" and not any(
            re.match(rf"vllm-metal @ https://\S+/vllm_metal-{ver}-", pin) for pin in pins):
        fail(f"{variant}: missing matching Metal wheel")
    return path, digest, len(data)


def bind_python_lock(artifact: dict, lock: tuple[Path, str, int]) -> None:
    path, digest, size = lock
    uv = {k: artifact[k] for k in ("urls", "sha256", "size", "archive_format")}
    companions = [uv, *artifact.get("companions", [])]
    revision = os.environ.get("GITHUB_SHA") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        fail("managed Python locks require an immutable Git revision")
    artifact.update(archive_format="python-lock", sha256=digest, size=size,
                    urls=[f"https://raw.githubusercontent.com/mavericm1/llm-manager/{revision}/{path}"],
                    companions=companions)


def emit_prebuilt_artifacts(
    recipes_dir: Path,
    out_dir: Path,
    publish_status_path: Path,
    filters: list[str],
    sizes_map: dict[str, int] | None,
) -> list[Path]:
    if not recipes_dir.is_dir():
        fail(f"recipes directory not found: {recipes_dir}")
    targets = load_publish_targets(publish_status_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    size_cache: dict[str, int] = {}
    written: list[Path] = []

    recipe_files = sorted(
        p for p in recipes_dir.glob("*/*.toml") if p.name != "source.toml"
    )
    for recipe_path in recipe_files:
        merged, recipe_sha = validate_recipe(recipe_path)
        if merged.get("mode") != "prebuilt":
            continue
        name = str(merged["name"])
        variant = str(merged["variant"])
        dir_name = recipe_path.parent.name
        if not matches_filters(dir_name, name, variant, filters):
            continue

        target = f"{name}/{variant}"
        entry = targets.get(target)
        if not isinstance(entry, dict) or entry.get("status") != "PUBLISH":
            status = entry.get("status") if isinstance(entry, dict) else "UNLISTED"
            fail(
                f"target '{target}' status is {status!r}, not PUBLISH in "
                f"'{publish_status_path}'; refusing to emit artifact"
            )

        artifact = build_artifact(merged, recipe_sha, sizes_map, size_cache, recipe_path)
        base = (
            f"{name}-{variant}-{artifact['upstream_version']}"
            f"-r{artifact['recipe_revision']}-{artifact['os']}-{artifact['arch']}"
        )
        out_path = out_dir / f"{base}.artifact.json"
        if out_path.exists():
            fail(f"refusing to overwrite existing output: {out_path}")
        atomic_write_bytes(out_path, canonical_bytes(artifact))
        written.append(out_path)
        print(
            f"prebuilt-artifacts: emitted {out_path.name} "
            f"(size={artifact['size']}, companions={len(artifact.get('companions', []))})",
            file=sys.stderr,
        )

    if not written:
        fail(
            f"no matching PUBLISH mode='prebuilt' recipes found under '{recipes_dir}' "
            f"(filters={filters or ['<all>']})"
        )
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="prebuilt_artifacts.py",
        description=(
            "Emit 0B .artifact.json entries from validated mode='prebuilt' "
            "Recipe Schema v1 files for channel snapshot signing."
        ),
    )
    parser.add_argument("--out-dir", required=True, help="output directory for .artifact.json files")
    parser.add_argument(
        "--recipes-dir",
        default=str(DEFAULT_RECIPES_DIR),
        help="recipes root directory (default: recipes/)",
    )
    parser.add_argument(
        "--publish-status",
        default=str(DEFAULT_PUBLISH_STATUS),
        help="publish/hold status JSON (default: docs/licensing/publish-status.json)",
    )
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        help="optional repeatable filter matching recipe dir, engine name, or name/variant",
    )
    parser.add_argument(
        "--sizes-json",
        help="optional JSON object mapping https:// URL -> integer byte size (for offline tests)",
    )
    args = parser.parse_args(argv)

    sizes_map: dict[str, int] | None = None
    if args.sizes_json:
        try:
            loaded = json.loads(Path(args.sizes_json).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"prebuilt-artifacts: ERROR: cannot read --sizes-json: {exc}", file=sys.stderr)
            return 1
        if not isinstance(loaded, dict):
            print("prebuilt-artifacts: ERROR: --sizes-json must be a JSON object", file=sys.stderr)
            return 1
        sizes_map = loaded

    try:
        written = emit_prebuilt_artifacts(
            Path(args.recipes_dir),
            Path(args.out_dir),
            Path(args.publish_status),
            args.filter,
            sizes_map,
        )
    except PrebuiltArtifactError as exc:
        print(f"prebuilt-artifacts: ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"prebuilt-artifacts: wrote {len(written)} artifact(s) to {args.out_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
