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
# DIGEST PINNING (workstream 0E) — DONE 2026-12-18:
#   The base image below is pinned by its exact immutable registry digest,
#   resolved from Docker Hub (never invented) and verified with `docker
#   inspect`:
#
#     docker pull nvidia/cuda:12.8.1-devel-ubuntu22.04
#     docker inspect --format='{{index .RepoDigests 0}}' \
#       nvidia/cuda:12.8.1-devel-ubuntu22.04
#     # -> nvidia/cuda@sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97
#
#   Pinned toolkit: CUDA 12.8.1 (nvcc V12.8.93) on Ubuntu 22.04.5 LTS
#   (glibc 2.35). A floating tag in a release build is a moving input and
#   violates ARCHITECTURE.md §4 (immutable inputs; bake dependencies into the
#   pinned toolchain image), so the ARG default is the digest, not the tag.
#   The built toolchain image is additionally pinned by its own digest in
#   recipes/llama.cpp/cuda12.toml (`build.image =
#   "<ref>@sha256:<digest>"`, frozen schema v1) and in the signed registry
#   snapshot.
#
#   To rebuild with a different (still digest-pinned) base, override the ARG:
#
#     docker build \
#       --build-arg CUDA_BASE_IMAGE=nvidia/cuda@sha256:<64-hex-digest> \
#       -t llm-manager-cuda12-builder:local build/toolchains/

ARG CUDA_BASE_IMAGE=nvidia/cuda@sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97

FROM ${CUDA_BASE_IMAGE}

# Reset the entrypoint inherited from the base image. The base image's
# /opt/nvidia/nvidia_entrypoint.sh prints the NVIDIA DL-container license
# banner to STDOUT before exec'ing the command; that banner corrupts the
# deterministic stdout that build/drivers/cmake.sh reads for its toolchain
# provenance probes (compiler/CMake/nvcc versions). GPU/driver setup is
# irrelevant for the network-free COMPILE step (nvcc needs no device), and
# the runtime inference proof runs in a bare ubuntu:22.04 container, not in
# this image (0E spike report, §"builder container").
ENTRYPOINT []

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
    nvcc --version | tail -n1; \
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
# Also verify libstdc++.a / libgcc.a exist for -static-libstdc++
# -static-libgcc (the C++ runtime must not appear in DT_NEEDED either).
RUN set -eux; \
    test -f /usr/local/cuda/lib64/libcudart_static.a; \
    test -f /usr/local/cuda/lib64/libcublas_static.a; \
    test -f /usr/local/cuda/lib64/libcublasLt_static.a; \
    libstdcpp_a="$(g++ -print-file-name=libstdc++.a)"; \
    test "$libstdcpp_a" != "libstdc++.a"; \
    test -f "$libstdcpp_a"; \
    libgcc_a="$(g++ -print-file-name=libgcc.a)"; \
    test "$libgcc_a" != "libgcc.a"; \
    test -f "$libgcc_a"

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