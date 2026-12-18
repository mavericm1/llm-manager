# syntax=docker/dockerfile:1
#
# cuda12-ubuntu2204 — pinned old-glibc CUDA 12 builder container baseline.
# Workstream 0N defines the baseline; workstream 0E finalizes and digest-pins
# it for the CUDA release gate (ARCHITECTURE.md §5 "Backend rules", §11 task 0E).
#
# WHY UBUNTU 22.04 (OLD GLIBC):
#   Driver-dependent GPU binaries (linkage class `driver-dependent`) must run
#   on every mainstream x86_64 Linux distro. Building against an old glibc
#   keeps the required symbol versions low:
#
#     Ubuntu 22.04  -> glibc 2.35   (--glibc-max 2.35)
#     AlmaLinux 8   -> glibc 2.28   (alternative baseline; --glibc-max 2.28)
#
#   Every binary produced here must pass:
#
#     verify-elf --class driver-dependent --backend cuda --glibc-max 2.35 <bin>
#
#   i.e. PT_INTERP exactly /lib64/ld-linux-x86-64.so.2, DT_NEEDED a subset of
#   the CUDA allowlist (libc.so.6, libm.so.6, libdl.so.2, libpthread.so.0,
#   librt.so.1, ld-linux-x86-64.so.2, libcuda.so.1), all required GLIBC_<ver>
#   <= 2.35, and NO /nix/store path in PT_INTERP, RPATH or RUNPATH.
#
# DIGEST PINNING (workstream 0E) — DO NOT SKIP:
#   This file intentionally references the base image by mutable TAG only, so
#   the baseline stays reviewable before 0E exists. Before any release build,
#   0E MUST pin the exact image digest, e.g.:
#
#     docker pull nvidia/cuda:12.6.3-devel-ubuntu22.04
#     docker inspect --format='{{index .RepoDigests 0}}' \
#       nvidia/cuda:12.6.3-devel-ubuntu22.04
#     # -> nvidia/cuda@sha256:<64-hex-digest>
#
#     docker buildx build \
#       --build-arg CUDA_BASE_IMAGE=nvidia/cuda@sha256:<64-hex-digest> \
#       -t <registry>/llm-manager-cuda12-ubuntu2204@sha256:<this-image-digest> \
#       build/toolchains/
#
#   The resolved digest is then recorded in the recipe (`image =
#   "<registry>/<repo>@sha256:<digest>"`, frozen schema v1) and in the signed
#   registry snapshot. Never invent or hand-copy a digest: resolve it from the
#   registry and verify with `docker image inspect`. A floating tag in a
#   release build is a moving input and violates ARCHITECTURE.md §4
#   (immutable inputs; bake dependencies into the pinned toolchain image).

ARG CUDA_BASE_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu22.04

FROM ${CUDA_BASE_IMAGE}

# Deterministic builder tooling. The apt package set below is installed once,
# at image-build time, and frozen into this image's digest; engine compilation
# itself never installs packages (see NETWORK-FREE COMPILE below). 0E pins the
# resulting image by digest.
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential \
      cmake \
      ninja-build \
      git \
      patchelf \
      binutils \
      ca-certificates \
      curl \
      python3 \
      zstd \
 && rm -rf /var/lib/apt/lists/*

# Record the exact toolchain identity for build provenance (ARCHITECTURE.md
# §4). glibc on Ubuntu 22.04 is 2.35 — the symbol ceiling for this baseline.
RUN set -eux; \
    cmake --version | head -n1; \
    ninja --version; \
    gcc --version | head -n1; \
    g++ --version | head -n1; \
    git --version; \
    patchelf --version; \
    readelf --version | head -n1; \
    ldd --version | head -n1

# Static CUDA libraries required for driver-dependent GPU linking
# (ARCHITECTURE.md §5 "CUDA"): link them explicitly so the final executable
# carries no CUDA DT_NEEDED entries, e.g.
#
#   -lcudart_static -lcublas_static -lcublasLt_static -ldl -lpthread -lrt
#
# Verify they are present in this devel image; if static linkage or
# redistribution is ever infeasible, withhold the package (do not silently
# fall back to dynamic CUDA libraries or a locally installed toolkit).
RUN set -eux; \
    test -f /usr/local/cuda/lib64/libcudart_static.a; \
    test -f /usr/local/cuda/lib64/libcublas_static.a; \
    test -f /usr/local/cuda/lib64/libcublasLt_static.a

# NETWORK-FREE COMPILE STEP (ARCHITECTURE.md §4):
# After this image is built and digest-pinned, engine compilation runs with
# network access disabled. All inputs (pinned source checkout, submodules,
# dependency snapshots) must be staged into the container beforehand:
#
#   docker run --rm --network=none \
#     -v "$SRC:/src:ro" -v "$OUT:/out" \
#     <registry>/llm-manager-cuda12-ubuntu2204@sha256:<digest> \
#     bash -c 'cmake -S /src -B /build -G Ninja \
#                -DBUILD_SHARED_LIBS=OFF ... && ninja -C /build ...'
#
# The driver-dependent output is then verified on the host (or via Nix-managed
# tooling) with `verify-elf --class driver-dependent --backend cuda
# --glibc-max 2.35` before it may be packaged.

CMD ["/bin/bash"]