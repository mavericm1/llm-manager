# build/toolchains — pinned build toolchain baselines

This directory holds the **pinned container definitions** for GPU engine
builds (ARCHITECTURE.md §4 "One build path", §5 "Backend rules", §10 repo
layout). CPU engines do **not** use containers here: they build hermetically
through Nix `pkgsStatic` (see `nix/static-cpu.nix`).

## Two toolchains, two linkage classes

| Toolchain | Location | Linkage class | Portable to |
| --- | --- | --- | --- |
| Nix `pkgsStatic` (musl) | `nix/static-cpu.nix` (`nix:pkgsStatic`) | `fully-static` | NixOS **and** every x86_64 Linux distro — zero `DT_NEEDED`, no `PT_INTERP` |
| Old-glibc CUDA 12 container | `build/toolchains/cuda12-ubuntu2204.Dockerfile` | `driver-dependent` | Distros with glibc ≥ the recorded ceiling, given the host GPU driver interface (`libcuda.so.1` or the Vulkan loader) |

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

## Exact digest-pinning workflow (workstream 0E)

`cuda12-ubuntu2204.Dockerfile` references its base image by mutable tag on
purpose: the baseline must be reviewable before 0E exists, and inventing a
`@sha256:...` digest by hand would be worse than an honest tag. Workstream
0E finalizes pinning:

1. **Resolve the base digest from the registry** (never invent one):

   ```sh
   docker pull nvidia/cuda:12.6.3-devel-ubuntu22.04
   docker inspect --format='{{index .RepoDigests 0}}' \
     nvidia/cuda:12.6.3-devel-ubuntu22.04
   # -> nvidia/cuda@sha256:<64-hex-digest>
   ```

2. **Build the toolchain image once** with the digest-pinned base:

   ```sh
   docker buildx build \
     --build-arg CUDA_BASE_IMAGE=nvidia/cuda@sha256:<64-hex-digest> \
     -t <registry>/llm-manager-cuda12-ubuntu2204:cuda12-ubuntu2204 \
     build/toolchains/
   ```

3. **Pin the built toolchain image by its own digest** and push it; the
   digest is the immutable identity recorded in recipes
   (`image = "<registry>/<repo>@sha256:<digest>"`, frozen schema v1) and in
   signed registry snapshots. Re-resolving a tag later must never change the
   build.

4. **Compile network-free**: after inputs (pinned source, submodules,
   dependencies) are staged into the container, run compilation with
   `--network=none`. The image bakes all build dependencies; no build step
   may install unpinned packages (ARCHITECTURE.md §4).

5. **Verify and record**: run `verify-elf --class driver-dependent --backend
   cuda --glibc-max 2.35` on every output, and record toolkit version,
   minimum driver, SM targets, PTX coverage and the actual max required
   `GLIBC_<ver>` in the artifact manifest.