# build/toolchains — pinned build toolchain baselines

This directory holds the **pinned container definitions** for GPU engine
builds (ARCHITECTURE.md §4 "One build path", §5 "Backend rules", §10 repo
layout). CPU engines do **not** use containers here: they build hermetically
through Nix `pkgsStatic` (see `nix/static-cpu.nix`).

## Four toolchains, two linkage classes

| Toolchain | Location | Linkage class | Portable to |
| --- | --- | --- | --- |
| Nix `pkgsStatic` (musl) | `nix/static-cpu.nix` (`nix:pkgsStatic`) | `fully-static` | NixOS **and** every x86_64 Linux distro — zero `DT_NEEDED`, no `PT_INTERP` |
| Old-glibc CUDA 12 container | `build/toolchains/cuda12-ubuntu2204.Dockerfile` | `driver-dependent` | Distros with glibc ≥ the recorded ceiling, given the host GPU driver interface (`libcuda.so.1` or the Vulkan loader) |
| Old-glibc Vulkan container | `build/toolchains/vulkan-ubuntu2204.Dockerfile` | `driver-dependent` | Distros with glibc ≥ 2.35 (Ubuntu 22.04 baseline) plus a host Vulkan loader (`libvulkan.so.1`) and a Vulkan ≥ 1.2 driver |
| Old-glibc ROCm/HIP container | `build/toolchains/rocm-ubuntu2204.Dockerfile` | `driver-dependent` | Distros with glibc ≥ 2.35 (Ubuntu 22.04 baseline) plus `/dev/kfd` and matching AMD ROCm/HIP runtime libraries (`libamdhip64`, `libhipblas`, `librocblas`) |

### CPU: Nix `pkgsStatic` (musl), `fully-static`

CPU variants (`cpu-generic`, `cpu-avx2`, ...) build hermetically with the Nix
musl static toolchain — no container, no network. The result must be an ELF64
executable with **zero `DT_NEEDED` entries and no `PT_INTERP`**
(`verify-elf --class fully-static` enforces this; `mkStaticCpuEngine` runs the
gate on every installed executable during the build). Static glibc is
deliberately avoided: it is fragile around NSS and DNS.

### GPU: old-glibc container, `driver-dependent`

GPU release binaries must run on distros where no Nix store exists. Therefore
they are compiled inside the pinned old-glibc container so that:

- `PT_INTERP` is exactly `/lib64/ld-linux-x86-64.so.2` (the standard loader
  path), **never** a `/nix/store/...` interpreter;
- `DT_NEEDED` is a subset of the per-backend allowlist (`libc.so.6`,
  `libm.so.6`, `libdl.so.2`, `libpthread.so.0`, `librt.so.1`,
  `ld-linux-x86-64.so.2`, plus `libcuda.so.1` or `libvulkan.so.1` only);
- CUDA runtime libraries are linked **statically**
  (`libcudart_static`, `libcublas_static`, `libcublasLt_static`) so no CUDA
  shared libraries are required at runtime;
- engine code, ggml, the C++ runtime and compute libraries are linked
  statically; driver libraries are never shipped.

## Why `/nix/store` must NEVER appear in portable GPU `PT_INTERP`/`RPATH`/`RUNPATH`

A dynamic executable's `PT_INTERP` names the absolute path of the ELF
interpreter the kernel loads. On NixOS/Nix builds that path is a
`/nix/store/...-glibc-*/lib/ld-linux-x86-64.so.2` store path. A distro host
that did not build this very derivation has **no such path** — the kernel
refuses to execute the binary (`ENOENT`/`ENOEXEC`), and even a copied store
would be a broken, non-relocatable reference. The same applies to `RPATH` /
`RUNPATH`: embedded `/nix/store` search paths make the binary depend on store
contents that do not exist on a clean host. `verify-elf` rejects any
`/nix/store` occurrence in `PT_INTERP`, `DT_RPATH` or `DT_RUNPATH` for every
linkage class, and for `driver-dependent` additionally requires the standard
`/lib64/ld-linux-x86-64.so.2` interpreter.

## Glibc symbol ceilings

The glibc of the *oldest* supported distro defines the highest `GLIBC_<ver>`
symbol versions a portable binary may require. `verify-elf --class
driver-dependent --backend <cuda|vulkan> --glibc-max <X.Y>` asserts every
required `GLIBC_<ver>` is `<= <X.Y>` (numeric comparison, never string
compare):

| Baseline | glibc | `--glibc-max` |
| --- | --- | --- |
| Ubuntu 22.04 | 2.35 | `2.35` |
| AlmaLinux 8 | 2.28 | `2.28` |

Accidental `GLIBC_2.38+` requirements (e.g. from new symbols in `memcpy`,
`strlcpy`-style wrappers or `pthread` consolidation) break the portability
promise; the verifier is the gate that catches them. Record the actual
minimum glibc symbol version requirement in the artifact manifest.

## Exact digest-pinning workflow (workstream 0E — DONE 2026-12-18)

`cuda12-ubuntu2204.Dockerfile` now pins its base image by the exact immutable
registry digest (resolved from Docker Hub, never invented, verified with
`docker inspect`):

```sh
docker pull nvidia/cuda:12.8.1-devel-ubuntu22.04
docker inspect --format='{{index .RepoDigests 0}}' \
  nvidia/cuda:12.8.1-devel-ubuntu22.04
# -> nvidia/cuda@sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97
```

Pinned toolkit identity: **CUDA 12.8.1** (nvcc `V12.8.93`) on **Ubuntu
22.04.5 LTS** (glibc 2.35, gcc/g++ 11.4.0, CMake 3.22.1, Ninja 1.10.1).

1. **Resolve the base digest from the registry** (never invent one) — done
   above; the resolved digest is the `ARG CUDA_BASE_IMAGE` default in the
   Dockerfile.

2. **Build the toolchain image once** with the digest-pinned base:

   ```sh
   docker build \
     -f build/toolchains/cuda12-ubuntu2204.Dockerfile \
     -t llm-manager-cuda12-builder:local build/toolchains/
   ```

   The image bakes `build-essential`, `cmake`, `ninja-build`, `git`,
   `patchelf`, `binutils`, `ca-certificates`, `curl`, `python3`, `zstd` and
   self-verifies that `libcudart_static.a`, `libcublas_static.a`,
   `libcublasLt_static.a`, `libstdc++.a` and `libgcc.a` are present.

3. **Pin the built toolchain image by its own digest** and push it to the
   project registry; the digest is the immutable identity recorded in recipes
   (`image = "<registry>/<repo>@sha256:<digest>"`, frozen schema v1) and in
   signed registry snapshots. Re-resolving a tag later must never change the
   build. For the 0E spike the locally built image is pinned by its own
   digest in `recipes/llama.cpp/cuda12.toml` (see
   `docs/evidence/0E-cuda12-spike-report.md`); publishing that image to a
   registry is a release-task follow-up.

4. **Compile network-free**: after inputs (pinned source, submodules,
   dependencies) are staged into the container, run compilation with
   `--network=none`. The image bakes all build dependencies; no build step
   may install unpinned packages (ARCHITECTURE.md §4).

5. **Verify and record**: run `verify-elf --class driver-dependent --backend
   cuda --glibc-max 2.35` on every output, and record toolkit version,
   minimum driver, SM targets, PTX coverage and the actual max required
   `GLIBC_<ver>` in the artifact manifest.

## Vulkan builder container (workstream 2I — DONE 2026-12-18)

`vulkan-ubuntu2204.Dockerfile` follows the same digest-pinning workflow on a
plain `ubuntu:22.04` base (no CUDA toolkit):

```sh
docker pull ubuntu:22.04
docker inspect --format='{{index .RepoDigests 0}}' ubuntu:22.04
# -> ubuntu@sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f
#    (cross-checked against the Docker Hub API; ARG VULKAN_BASE_IMAGE default)

docker build -f build/toolchains/vulkan-ubuntu2204.Dockerfile \
  -t llm-manager-vulkan-builder:local build/toolchains/
# pinned in recipes/llama.cpp/vulkan.toml by the built image's own digest
```

Pinned identity: **Ubuntu 22.04** (glibc 2.35, gcc/g++ 11.4.0, CMake 3.22.1,
Ninja 1.10.1) + `libvulkan-dev` loader stub + two digest-verified baked
input trees (both fail the image build on any SHA-256 mismatch):

- **Vulkan-Headers 1.4.363.0** (commit `6802bb47…`, tarball
  `9044fbb3…`) installed into `/usr/local/include` — Ubuntu 22.04's own
  1.3.204 headers/Vulkan-Hpp are too old for current llama.cpp
  (`vk::DriverId::eMesaDozen`, value-returning `getProperties2`,
  `VK_HEADER_VERSION >= 301` guards). Only the *headers* move; the linked
  loader stub stays the system one (host loader resolves the API at runtime
  — the allowed driver boundary).
- **Shaderc + glslang + SPIRV-Tools + SPIRV-Headers** at the exact commits
  and SHA-256s from
  `ggml/src/ggml-vulkan/cmake/shaderc/sources.json`, laid out as
  `/opt/vk-shaderc/shaderc` (+ `third_party/…`) — the local checkout that
  `-DGGML_VULKAN_SHADERC_SOURCE_DIR` points the nested Shaderc
  ExternalProject at, so compilation runs `--network=none`.
  (`FETCHCONTENT_SOURCE_DIR_*` alone does NOT reach that nested build —
  2I finding.)

Vulkan-specific rules encoded in the image and recipe
(`recipes/llama.cpp/vulkan.toml`, evidence in
`docs/evidence/2I-vulkan-qualification-report.md`):

- **No `glslc`**: at current commits llama.cpp embeds GLSL as strings and
  compiles GLSL→SPIR-V **at runtime** with statically linked Shaderc
  (`libshaderc_combined.a`); zero `glslc` references exist in the tree.
  No `libshaderc.so` may ever appear in `DT_NEEDED`.
- The only driver-interface `DT_NEEDED` is `libvulkan.so.1` (ggml-vulkan
  links `Vulkan::Vulkan` directly — no volk/dlopen; the recipe records
  `loader_discovery = "linked"` and a loader-less host fails with a hard
  dynamic-linker error, proven in the 2I report).
- Gate: `verify-elf --class driver-dependent --backend vulkan
  --glibc-max 2.35` (min Vulkan API 1.2 at runtime).
- NixOS hosts additionally need `scripts/stage-nixos-vulkan-local.sh`
  (PT_INTERP/RUNPATH re-write to the host glibc + Vulkan loader store
  path; `--vulkan-loader-lib` for hosts whose `/run/opengl-driver/lib`
  carries only ICD driver libraries).