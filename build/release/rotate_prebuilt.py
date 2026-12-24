"""Rotate the embedded prebuilt catalog in a disposable checkout, before PR review."""
from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import tomllib

import check_upstream as upstream
import prebuilt_artifacts as artifacts
import update_prebuilt as updater
import vllm_locks

POLICY = Path(__file__).with_name("prebuilt-retention.toml")
TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")


def discover(root):
    groups = {}
    manual = set(tomllib.loads(POLICY.read_text()).get("manual_families", []))
    for path in upstream.discover_families(root):
        if path.is_symlink() or any(p.is_symlink() for p in path.glob("*.toml")):
            raise ValueError(f"symlink in recipe family {path}")
        family = upstream.load_family(path)
        if family["mode"] == "prebuilt" and path.name not in manual:
            group = groups.setdefault(family["engine"], {})
            tag = family["upstream_version"]
            if tag in group or not TAG.fullmatch(tag):
                raise ValueError(f"{path}: duplicate or unsupported tag {tag!r}")
            group[tag] = family
    return groups


def variants(family):
    return {v["name"] for v in family["variants"] if v["mode"] == "prebuilt"}


def template(group):
    base = min(group.values(), key=lambda f: len(f["dir"]))
    for family in group.values():
        suffix = family["dir"].removeprefix(base["dir"])
        if (family["repo"] != base["repo"] or family["tracking"] != "tag"
                or not family["dir"].startswith(base["dir"])
                or (suffix and not suffix.startswith("-"))
                or variants(family) != {name + suffix for name in variants(base)}):
            raise ValueError(f"ambiguous recipe layout in {family['dir']}")
    return base


def is_older(candidate, current):
    """Compare numeric releases and rolling build numbers within a tag series."""
    pattern = r"^(\D*)(\d+(?:\.\d+)*)"
    old, new = re.match(pattern, current), re.match(pattern, candidate)
    if not old or not new or old[1] != new[1]:
        return False
    return tuple(map(int, new[2].split("."))) < tuple(map(int, old[2].split(".")))


def select(group, policy, transport):
    base = template(group)
    defaults = policy["defaults"]
    options = policy.get("engines", {}).get(base["engine"], {})
    limits = [options.get(k, defaults[k]) for k in ("keep_stable", "keep_nightly")]
    if any(type(n) is not int or n < 0 for n in limits) or sum(limits) < 1:
        raise ValueError("retention counts must be non-negative integers with at least one retained release")
    max_pages = options.get("max_pages", defaults.get("max_pages", 5))
    if type(max_pages) is not int or max_pages < 1:
        raise ValueError("max_pages must be a positive integer")
    pins = set(options.get("pins", []))
    if pins - group.keys():
        raise ValueError(f"pins must be existing recipe tags: {sorted(pins - group.keys())}")
    patterns = [re.compile(p) for p in (defaults["nightly_pattern"], options.get("nightly_pattern")) if p]
    managed = base["engine"] == "vllm"
    metal = vllm_locks.metal_releases(transport, max_pages) if managed else None
    plan = [] if managed else upstream.build_asset_plan(base)
    owner, repo = upstream.parse_repo_url(base["repo"])
    url = f"{upstream.API_BASE}/repos/{owner}/{repo}/releases?per_page={upstream.RELEASES_PAGE_SIZE}"
    releases = {}
    buckets = [[], []]
    # Stable releases may be pages behind nightly builds; bound pagination to
    # max_pages so nightly-only or stable-only repos never exhaustively page
    # their entire multi-year release history on every cron run.
    seen = set()
    for page in itertools.count(1):
        batch = transport.get_json(url if page == 1 else f"{url}&page={page}")
        if not isinstance(batch, list):
            raise ValueError("invalid releases response")
        for release in batch:
            if not isinstance(release, dict):
                continue
            tag = release.get("tag_name")
            if not isinstance(tag, str) or release.get("draft") or not TAG.fullmatch(tag):
                continue
            if tag in group:
                seen.add(tag)
            if managed:
                wheels = vllm_locks.matched_wheels(release, metal)
                if wheels:
                    releases[tag] = {**release, "wheels": wheels}
                continue
            names = upstream._asset_names(release)
            if all(upstream.expected_name(a, tag) in names for a in plan):
                releases[tag] = release
        buckets = [[], []]
        for tag in sorted(
            releases,
            key=lambda t: releases[t].get("published_at") or releases[t].get("created_at") or "",
            reverse=True,
        ):
            nightly = bool(releases[tag].get("prerelease") or any(p.search(tag) for p in patterns))
            if len(buckets[nightly]) < limits[nightly]:
                buckets[nightly].append(tag)
        releases = {tag: releases[tag] for bucket in buckets for tag in bucket}
        if (
            len(batch) < upstream.RELEASES_PAGE_SIZE
            or list(map(len, buckets)) == limits
            or page >= max_pages
        ):
            break
    if not releases:
        raise ValueError("no releases with the complete configured asset set")
    for tag in group.keys() - seen:
        nightly = any(p.search(tag) for p in patterns)
        if len(buckets[nightly]) < limits[nightly]:
            pins.add(tag)
    keep = buckets[0] + buckets[1]
    # If the current release disappeared or lost assets, an older release
    # must not silently take over its short name.
    current = base["upstream_version"]
    if managed and limits[0] and not buckets[0]:
        raise ValueError("no complete stable vLLM release")
    if is_older(keep[0], current):
        raise ValueError(f"refusing to roll back {current} to {keep[0]}")
    keep.extend(sorted(pins - set(keep)))
    return keep, releases


def render(source, dest, old_suffix, suffix):
    """Give every variant a unique catalog key. Drop stale measurement comments."""
    dest.mkdir()
    for path in sorted(source.glob("*.toml")):
        text = path.read_text()
        filename = path.name
        if filename != "source.toml":
            name = path.stem.removesuffix(old_suffix) + suffix
            text, count = re.subn(r'^variant\s*=\s*"[^"]+"', f'variant = "{name}"', text, flags=re.M)
            if count != 1:
                raise ValueError(f"cannot rename variant in {path}")
            filename = name + ".toml"
        lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
        (dest / filename).write_text("# Generated by build/release/rotate_prebuilt.py\n" +
                                     "\n".join(lines).strip() + "\n")


def rotate(root, group, keep, releases, targets, transport, asset_transport=None, lock_dir=None):
    base = template(group)
    engine = base["engine"]
    mixed = len(base["variants"]) != len(variants(base))
    stem = base["dir"] + ("-prebuilt" if mixed else "")
    old_dirs = {f["dir"] for f in group.values()}
    approved = {"status": "PUBLISH", "mode": "prebuilt"}
    for family in group.values():
        for name in variants(family):
            if targets.get(f"{engine}/{name}") != approved:
                raise ValueError(f"{engine}/{name} requires explicit prebuilt PUBLISH approval")
        directory = root / family["dir"]
        if any(p.is_symlink() or p.suffix != ".toml" for p in directory.iterdir()):
            raise ValueError(f"unexpected files in {directory}")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        output = stage / "recipes"
        output.mkdir()
        new_targets = {}
        managed = engine == "vllm"
        if managed:
            if lock_dir is None or variants(base) != {"prebuilt-" + t for t in vllm_locks.TARGETS}:
                raise ValueError("expected staged locks and the complete vLLM target set")
            locks = stage / "locks"
            locks.mkdir()
        for tag in keep:
            existing = group.get(tag)
            suffix = "" if tag == keep[0] else "-" + tag.lower()
            if existing and existing != base and tag != keep[0]:
                suffix = existing["dir"][len(base["dir"]):]
            dest = output / (stem + suffix)
            if dest.exists() or ((root / dest.name).exists() and dest.name not in old_dirs):
                raise ValueError(f"directory collision: {dest.name}")
            original = existing or base
            src = root / original["dir"]
            if managed:
                vllm_locks.render(src, dest, original["dir"][len(base["dir"]):], suffix, tag,
                                  None if existing else releases[tag], transport, asset_transport, lock_dir, locks)
            elif existing and dest.name == src.name:
                shutil.copytree(src, dest)
            else:
                work = stage / ("work-" + tag)
                work.mkdir()
                for filename in ["source.toml", *(name + ".toml" for name in variants(original))]:
                    shutil.copyfile(src / filename, work / filename)
                if not existing:
                    updater.update_family(stage, work.name, tag=tag, verify_elf=True, transport=transport,
                                          asset_transport=asset_transport, releases=[releases[tag]])
                render(work, dest, original["dir"][len(base["dir"]):], suffix)
            for name in sorted(variants(base)):
                target = f"{engine}/{name}{suffix}"
                if target in new_targets or targets.get(target, approved) != approved:
                    raise ValueError(f"duplicate or unapproved target: {target}")
                path = dest / (name + suffix + ".toml")
                merged, _ = artifacts.validate_recipe(path)
                if managed:
                    artifacts.verified_python_lock(merged, path, locks)
                new_targets[target] = approved
        # Only after the entire replacement set passes, retire old variants.
        for family in group.values():
            directory = root / family["dir"]
            for name in variants(family):
                key = f"{engine}/{name}"
                if key not in new_targets:
                    del targets[key]
                (directory / (name + ".toml")).unlink()
            if len(family["variants"]) == len(variants(family)):
                (directory / "source.toml").unlink()
                directory.rmdir()
        if managed:
            for family in group.values():
                for name in variants(family):
                    (lock_dir / artifacts.python_lock_name(name)).unlink(missing_ok=True)
            shutil.copytree(locks, lock_dir, dirs_exist_ok=True)
        targets.update(new_targets)
        for path in output.iterdir():
            shutil.copytree(path, root / path.name)


def check_unique_artifacts(root, lock_dir=None):
    """Compare the primary SHA-256 values the registry will actually sign."""
    seen = {}
    for path in root.glob("*/*.toml"):
        data = tomllib.loads(path.read_text())
        if data.get("mode") != "prebuilt":
            continue
        if data.get("compatibility", {}).get("linkage") == "managed-python":
            # Several locks can legitimately use the same uv companion.
            merged, _ = artifacts.validate_recipe(path)
            _, digest, _ = artifacts.verified_python_lock(merged, path, lock_dir)
        else:
            digest = data["prebuilt"]["sha256"]
        if digest in seen:
            raise ValueError(f"duplicate archive in {seen[digest]} and {path}")
        seen[digest] = path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="write verified changes (default: dry run)")
    parser.add_argument("--engine", help="only rotate this engine")
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    policy = tomllib.loads(POLICY.read_text())
    status = artifacts.DEFAULT_PUBLISH_STATUS
    doc = json.loads(status.read_text())
    token = os.getenv("GITHUB_TOKEN")
    transport = upstream.HttpTransport(token)
    lines = ["## Prebuilt engine updates", ""]
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "recipes"
        shutil.copytree(artifacts.DEFAULT_RECIPES_DIR, root, symlinks=True)
        groups = discover(root)
        if args.engine:
            if args.engine not in groups:
                parser.error(f"unknown or manual engine: {args.engine}")
            groups = {args.engine: groups[args.engine]}
        lock_dir = None
        if "vllm" in groups:
            lock_dir = Path(tmp) / "locks"
            lock_dir.mkdir()
            for path in artifacts.LOCK_DIR.glob("vllm-*-requirements.txt"):
                shutil.copyfile(path, lock_dir / path.name)
            old_locks = {p.name for p in lock_dir.iterdir()}
        for engine, group in groups.items():
            try:
                keep, releases = select(group, policy, transport)
                added = [t for t in keep if t not in group]
                retired = sorted(group.keys() - set(keep))
                if added or retired or keep[0] != template(group)["upstream_version"]:
                    rotate(root, group, keep, releases, doc["targets"], transport, lock_dir=lock_dir)
                lines.append(f"- **{engine}** — add {', '.join(added) or 'none'}, "
                             f"retire {', '.join(retired) or 'none'}, default {keep[0]}")
                if engine == "vllm":
                    lines.append(f"  - vLLM and Metal versions for all {len(vllm_locks.TARGETS)} targets — "
                                 + ", ".join(keep))
            except (ValueError, upstream.CheckError, updater.UpdateError,
                    artifacts.PrebuiltArtifactError) as exc:
                failed = True
                print(upstream.redact(f"{engine}: {exc}", token), file=sys.stderr)
                lines.append(f"- **{engine}** — unchanged, verification failed. See run log.")
        check_unique_artifacts(root, lock_dir)
        if args.apply:
            if lock_dir:
                for path in lock_dir.iterdir():
                    dest = artifacts.LOCK_DIR / path.name
                    if not dest.exists() or dest.read_bytes() != path.read_bytes():
                        artifacts.atomic_write_bytes(dest, path.read_bytes())
                for name in old_locks - {p.name for p in lock_dir.iterdir()}:
                    (artifacts.LOCK_DIR / name).unlink()
                vllm_locks.pack_locks_archive(
                    artifacts.LOCK_DIR, artifacts.LOCK_DIR / vllm_locks.LOCKS_ARCHIVE
                )
            real = artifacts.DEFAULT_RECIPES_DIR
            for path in real.glob("*/*.toml"):
                if not (root / path.relative_to(real)).exists():
                    path.unlink()
            for entry in list(real.iterdir()):
                if entry.is_dir() and not any(entry.iterdir()):
                    entry.rmdir()
            for path in root.glob("*/*.toml"):
                dest = real / path.relative_to(root)
                dest.parent.mkdir(exist_ok=True)
                if not dest.exists() or path.read_bytes() != dest.read_bytes():
                    shutil.copyfile(path, dest)
            if doc != json.loads(status.read_text(encoding="utf-8")):
                artifacts.atomic_write_bytes(
                    status,
                    (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
                )
    summary = "\n".join(lines) + "\n"
    print(summary)
    if args.summary:
        args.summary.write_text(summary)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
