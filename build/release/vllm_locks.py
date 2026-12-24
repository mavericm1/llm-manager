"""Discover compatible vLLM and Metal wheels and prepare managed Python releases."""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import tomllib
from urllib.parse import quote

import check_upstream as upstream
import prebuilt_artifacts as artifacts
import update_prebuilt as updater


LOCKS_ARCHIVE = "vllm-locks.tar.zst"


def pack_locks_archive(lock_dir: Path, dest: Path) -> bytes:
    """Build a deterministic zstd-compressed tar of all vllm-*-requirements.txt files."""
    files = sorted(lock_dir.glob("vllm-*-requirements.txt"), key=lambda p: p.name)
    if not files:
        raise ValueError(f"no vllm-*-requirements.txt files found in {lock_dir}")
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:") as tf:
        for path in files:
            data = path.read_bytes()
            info = tarfile.TarInfo(name=path.name)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(data))
    try:
        from compression import zstd
        compressed = zstd.compress(raw.getvalue(), level=19)
    except ImportError:
        res = subprocess.run(["zstd", "-q", "-19", "-"], input=raw.getvalue(),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        compressed = res.stdout
    artifacts.atomic_write_bytes(dest, compressed)
    return compressed


# Keep the wheel ABI and glibc floors tied to the approved recipe platforms.
WHEELS = {
    "cpu": "+cpu-cp38-abi3-manylinux_2_39_x86_64",
    "cpu-arm64": "+cpu-cp38-abi3-manylinux_2_39_aarch64",
    "cpu-macos": "+cpu-cp38-abi3-macosx_11_0_arm64",
    "cuda13": "-cp38-abi3-manylinux_2_28_x86_64",
    "cuda13-arm64": "-cp38-abi3-manylinux_2_28_aarch64",
    "xpu": "+xpu-cp38-abi3-manylinux_2_34_x86_64",
}
TARGETS = {*WHEELS, "metal", "rocm"}
VERSION = re.compile(r"v\d+\.\d+\.\d+(?:(?:rc|a|b|\.dev|\.post)\d+)?")
ROCM_INDEX = "https://wheels.vllm.ai/rocm"
AMD = "https://stable.repo.amd.com/rocm/whl-next/rocm"


def metal_releases(transport, max_pages):
    result = {}
    for page in range(1, max_pages + 1):
        batch = transport.get_json(
            f"{upstream.API_BASE}/repos/vllm-project/vllm-metal/releases"
            f"?per_page={upstream.RELEASES_PAGE_SIZE}&page={page}")
        if not isinstance(batch, list):
            raise ValueError("invalid vllm-metal release list")
        for release in batch:
            if isinstance(release, dict) and not release.get("draft"):
                result[release.get("tag_name")] = release
        if len(batch) < upstream.RELEASES_PAGE_SIZE:
            break
    return result


def wheel(release, project, filename):
    """Construct canonical URLs and require GitHub's digest for every release wheel."""
    for asset in release.get("assets", []):
        if isinstance(asset, dict) and asset.get("name") == filename:
            digest = asset.get("digest") or ""
            if not digest.startswith("sha256:") or not artifacts.RE_SHA256.fullmatch(digest[7:]):
                raise ValueError(f"missing SHA-256 for {filename}")
            tag = release["tag_name"]
            url = f"https://github.com/vllm-project/{project}/releases/download/{tag}/{quote(filename)}"
            return url, digest[7:]
    return None


def matched_wheels(release, metal):
    tag = release["tag_name"]
    if not VERSION.fullmatch(tag) or tag not in metal:
        return None
    version = tag[1:]
    wheels = {name: wheel(release, "vllm", f"vllm-{version}{suffix}.whl")
              for name, suffix in WHEELS.items()}
    wheels["metal"] = wheel(metal[tag], "vllm-metal",
                            f"vllm_metal-{version}-cp312-cp312-macosx_15_0_arm64.whl")
    return wheels if all(wheels.values()) else None


def rocm_stack(version, commit, transport):
    base = f"{ROCM_INDEX}/{version}"
    indexes = transport.get_text(base + "/")
    for stack in sorted(set(re.findall(r'href="(rocm\d+)/"', indexes)),
                        key=lambda name: int(name[4:]), reverse=True):
        index = f"{base}/{stack}/"
        html = transport.get_text(index + "vllm/")
        for abi in ("314", "312"):
            filename = f"vllm-{version}%2B{stack}-cp{abi}-cp{abi}-manylinux_2_34_x86_64.whl"
            if f"/{commit}/{stack}-wheels/{filename}" not in html:
                continue
            helper = transport.get_text(index + "rocm/")
            match = re.search(re.escape(AMD) + r'/rocm-(\d+\.\d+\.\d+)\.tar\.gz"', helper)
            if not match:
                raise ValueError(f"unknown AMD SDK helper at {index}")
            return index, stack, abi, match[1]
    raise ValueError(f"no supported ROCm wheel at {base} for {commit}")


def xpu_kernel(commit, transport):
    requirements = transport.get_text(
        f"https://raw.githubusercontent.com/vllm-project/vllm/{commit}/requirements/xpu.txt")
    pin = re.search(r"^vllm[-_]xpu[-_]kernels\s*==\s*(\d+(?:\.\d+)+)\s*$", requirements, re.M)
    if not pin:
        raise ValueError("missing Intel XPU kernel pin")
    version = pin[1]
    release = transport.get_json(
        f"{upstream.API_BASE}/repos/vllm-project/vllm-xpu-kernels/releases/tags/v{version}")
    if release.get("tag_name") != "v" + version or release.get("draft"):
        raise ValueError("invalid XPU kernel release")
    result = wheel(release, "vllm-xpu-kernels",
                   f"vllm_xpu_kernels-{version}-cp38-abi3-manylinux_2_28_x86_64.whl")
    if not result:
        raise ValueError(f"no XPU kernel wheel for {version}")
    return result


def compile_lock(target, compat, python, requirements, indexes, expected, overrides=(), excludes=()):
    """Resolve wheels for the target, then check the actual install flags without installing."""
    platform = ("aarch64-apple-darwin" if compat["os"] == "darwin" else
                compat["arch"] + "-manylinux_" + compat["glibc_min"].replace(".", "_"))
    env = {key: os.environ[key] for key in
           ("PATH", "HOME", "TMPDIR", "XDG_CACHE_HOME", "SSL_CERT_FILE", "HTTPS_PROXY", "NO_PROXY")
           if key in os.environ}
    env.update(UV_PYTHON_DOWNLOADS="never", MACOSX_DEPLOYMENT_TARGET="15.0")
    common = ["--no-build", "--python-version", python, "--python-platform", platform]
    if compat["backend"] in ("cpu", "sycl"):
        common += ["--index-strategy", "unsafe-best-match"]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        # ROCm alone expands to tens of GiB. Release the runner's wheel cache
        # between platforms, keeping the local developer cache reusable.
        if os.environ.get("GITHUB_ACTIONS") == "true":
            env["UV_CACHE_DIR"] = str(work / "cache")
        (work / "requirements.in").write_text("\n".join(requirements) + "\n")
        args = ["compile", "requirements.in", "--generate-hashes", "--no-header", "--no-annotate",
                "--emit-index-url", "-o", "requirements.txt"]
        for index in indexes:
            args += ["--extra-index-url", index]
        for option, pins in (("--override", overrides), ("--excludes", excludes)):
            if pins:
                filename = option[2:] + ".txt"
                (work / filename).write_text("\n".join(pins) + "\n")
                args += [option, filename]
        verify = ["install", "--dry-run", "--require-hashes", "--target", "check", "-r", "requirements.txt"]
        if target in ("rocm", "metal"):
            verify.append("--no-deps")
        for command in (args, verify):
            try:
                result = subprocess.run(["uv", "--no-config", "pip", *command, *common], cwd=work,
                                        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                        text=True, timeout=1800)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise ValueError(f"{target}: uv {command[0]} failed: {exc}") from exc
            if result.returncode:
                raise ValueError(f"{target}: uv {command[0]} failed: {result.stderr[-1200:]}")
        body = (work / "requirements.txt").read_text()
    pins = body.replace("\\\n", "").splitlines()
    for url, digest in expected:
        if not any(f" @ {url} " in pin and f"--hash=sha256:{digest}" in pin for pin in pins):
            raise ValueError(f"{target}: wheel hash does not match GitHub for {url}")
    return body


def _rocm_python(abi, current, cpu_python, recipes_root=None):
    if abi == "312":
        return cpu_python
    if re.search(rf"/cpython-3\.{re.escape(abi[1:])}\.\d+%2B", current["urls"][0]):
        return current
    root = recipes_root or artifacts.DEFAULT_RECIPES_DIR
    for cand in sorted(root.glob("vllm*/prebuilt-rocm*.toml")):
        comp = tomllib.loads(cand.read_text())["prebuilt"]["companions"][0]
        if re.search(rf"/cpython-3\.{re.escape(abi[1:])}\.\d+%2B", comp["urls"][0]):
            return comp
    return current


def resolve(target, recipe, text, tag, wheels, commit, transport, asset_transport, cpu_python):
    compat = recipe["compatibility"]
    python = recipe["prebuilt"]["companions"][0]
    indexes, overrides, excludes = [], [], []
    expected = []
    if target == "rocm":
        index, stack, abi, sdk = rocm_stack(tag[1:], commit, transport)
        indexes.append(index)
        desired = _rocm_python(abi, python, cpu_python)
        if desired["urls"][0] != python["urls"][0]:
            text = text.replace(python["urls"][0], desired["urls"][0])
            text = text.replace(python["sha256"], desired["sha256"])
            python = desired
        old = recipe["prebuilt"]["companions"][1]
        url = f"{AMD}/rocm-{sdk}.tar.gz"
        if url != old["urls"][0]:
            with tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "rocm.tar.gz"
                (asset_transport or updater.DownloadTransport()).download(url, archive)
                digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            text = text.replace(old["urls"][0], url).replace(old["sha256"], digest)
            text = text.replace(f'runtime_version = "{compat["rocm"]["runtime_version"]}"',
                                f'runtime_version = "{sdk}"')
        requirements = [f"vllm=={tag[1:]}+{stack}", f"rocm-sdk-core=={sdk}", f"rocm-sdk-libraries=={sdk}"]
        requirements += [f"rocm-sdk-device-{gfx}=={sdk}" for gfx in compat["rocm"]["gfx_targets"]]
        excludes.append("rocm")  # Source-only SDK helper is a separate verified companion.
    else:
        expected.append(wheels[target])
        if target in ("cpu", "cpu-arm64"):
            indexes.append("https://download.pytorch.org/whl/cpu")
        elif target == "xpu":
            indexes += ["https://wheels.vllm.ai/xpu/", "https://download.pytorch.org/whl/xpu"]
            expected.append(xpu_kernel(commit, transport))
        elif target == "metal":
            expected.append(wheels["cpu-macos"])
            overrides.extend(["mlx-lm", "mlx-vlm"])  # Use released wheels in place of the plugin's git dependency.
        requirements = [url for url, _ in expected]
    version = re.search(r"/cpython-(3\.\d+\.\d+)%2B", python["urls"][0])
    if not version or (target == "rocm" and version[1].split(".")[1] != abi[1:]):
        raise ValueError(f"no approved Python runtime for {target}")
    text = re.sub(r"# Private CPython [\d.]+ ", f"# Private CPython {version[1]} ", text)
    body = compile_lock(target, compat, version[1], requirements, indexes, expected, overrides, excludes)
    if target in ("cpu", "cpu-arm64") and not re.search(r"^torch==\S+\+cpu ", body, re.M):
        raise ValueError("expected CPU-only PyTorch")
    if target == "xpu":
        if not re.search(r"^torch==\S+\+xpu ", body, re.M):
            raise ValueError("expected XPU PyTorch")
        runtime = re.search(r"^intel-sycl-rt==(\d+\.\d+\.\d+) ", body, re.M)
        if not runtime:
            raise ValueError("missing Intel SYCL runtime")
        text = text.replace(f'runtime_version = "{compat["sycl"]["runtime_version"]}"',
                            f'runtime_version = "{runtime[1]}"')
    if compat["backend"] == "cuda":
        toolkit = compat["cuda"]["toolkit_version"]
        if f"\nnvidia-cuda-runtime=={toolkit}." not in body:
            raise ValueError(f"expected CUDA {toolkit} for {target}")
    return text, body


def render(src, dest, old_suffix, suffix, tag, release, transport, asset_transport, lock_dir, output):
    """Rebind retained locks without resolving them. Resolve only newly selected releases."""
    dest.mkdir()
    source = (src / "source.toml").read_text()
    if release:
        repo = tomllib.loads(source)["source"]["repo"]
        commit = upstream.resolve_tag_commit(transport, *upstream.parse_repo_url(repo), tag, repo)
        source = updater._update_source_toml(source, label=str(src), commit=commit, upstream_version=tag)
        cpu_python = tomllib.loads((src / "prebuilt-cpu.toml").read_text())["prebuilt"]["companions"][0]
    (dest / "source.toml").write_text(source)
    for target in sorted(TARGETS):
        base = "prebuilt-" + target
        path = src / (base + old_suffix + ".toml")
        recipe, _ = artifacts.validate_recipe(path)
        original, _, _ = artifacts.verified_python_lock(recipe, path, lock_dir)
        text = path.read_text()
        if release:
            text, body = resolve(target, recipe, text, tag, release["wheels"], commit,
                                 transport, asset_transport, cpu_python)
            text = re.sub(r"^revision = \d+$", "revision = 1", text, flags=re.M)
        else:
            body = (lock_dir / original.name).read_text().partition("\n")[2]
        variant = base + suffix
        text = text.replace(f'variant = "{base}{old_suffix}"', f'variant = "{variant}"')
        data = tomllib.loads(text)
        name = artifacts.python_lock_name(variant)
        lock = (artifacts.python_lock_header(tag, data) + body).encode()
        digest = hashlib.sha256(lock).hexdigest()
        text = re.sub(r"^# vllm-.*-requirements.txt SHA-256: [0-9a-f]{64}$",
                      f"# {name} SHA-256: {digest}", text, flags=re.M)
        (output / name).write_bytes(lock)
        (dest / (variant + ".toml")).write_text(text)
