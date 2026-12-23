# syntax=docker/dockerfile:1
#
# rocm-ubuntu2204 — pinned old-glibc ROCm/HIP builder container baseline.
#
# WHY UBUNTU 22.04 (OLD GLIBC):
#   Same reasoning as cuda12-ubuntu2204.Dockerfile: driver-dependent GPU
#   binaries must run on every mainstream x86_64 Linux distro, so the build
#   baseline keeps the required symbol versions low.
#
#     Ubuntu 22.04  -> glibc 2.35   (--glibc-max 2.35)
#
#   Every binary produced here must pass:
#
#     verify-elf --class driver-dependent --backend rocm --glibc-max 2.35 <bin>
#
#   i.e. PT_INTERP exactly /lib64/ld-linux-x86-64.so.2, DT_NEEDED a subset of
#   the ROCm allowlist, all required GLIBC_<ver> <= 2.35, and NO /nix/store
#   path in PT_INTERP, RPATH or RUNPATH.
#
# WHAT THIS IMAGE IS:
#   The official ROCm developer image rocm/dev-ubuntu-22.04:6.4.4 (pinned by
#   digest below), plus the build tooling the cmake driver needs inside it:
#   cmake, ninja, g++, git, patchelf, binutils — and the rocBLAS / hipBLAS
#   development packages that ggml-hip's CMake requires
#   (find_package(hipblas REQUIRED), find_package(rocblas REQUIRED)).
#
#   ROCm 6.4.4 is the toolkit upstream's llama.cpp CI builds against, and its
#   HIP toolchain compiles every AMD target this project cares about (verified
#   empirically with a hello-kernel spike on 2026-12-19, --offload-arch):
#
#     gfx1030 (RDNA2 dGPUs)  gfx1100/1101 (RDNA3 dGPUs)
#     gfx1102/1103 (Hawk Point APU)  gfx1150 (Strix Point APU)
#     gfx1151 (Strix Halo APU)       gfx1200/1201 (RDNA4)
#     gfx90a (CDNA2)
#
#   The engine recipe chooses its GPU_TARGETS per target machine; this image
#   deliberately carries NO baked-in architecture list (the driver passes
#   GPU_TARGETS explicitly, never -march=native, ARCHITECTURE.md §5).
#
# RUNTIME SHAPE (why the built engine still needs the AMD driver):
#   The image ships the HIP runtime and rocBLAS as shared libraries under
#   /opt/rocm. A built engine links libamdhip64.so.6, librocblas.so and
#   libhipblas.so; on a target machine those sonames resolve against the
#   installed AMD GPU driver / ROCm runtime stack — same driver-dependent
#   posture as CUDA's libcuda.so.1.
#
# DIGEST PINNING:
#   The base image digest below is the immutable multi-arch index digest of
#   rocm/dev-ubuntu-22.04:6.4.4 (verified 2026-12-19 via the Docker Registry
#   API; the amd64 manifest it selects is what this baseline builds on).
#   0H release work re-pins the FINAL image (this Dockerfile's build output)
#   by digest in the recipe, exactly like cuda12.
ARG ROCM_BASE_IMAGE=rocm/dev-ubuntu-22.04:6.4.4@sha256:af175a51072a2ea8d501c4b0fae5b5628d5138e6142ec49b830a87a459b488cd
FROM ${ROCM_BASE_IMAGE}

ENTRYPOINT []

# Deterministic builder tooling, installed once at image-build time and frozen
# into this image's digest; engine compilation itself never installs packages.
# rocblas-dev / hipblas-dev bring the HIP + hipify development files the
# ggml-hip backend needs (cmake configs under /opt/rocm/lib64/cmake).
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
      rocblas-dev \
      hipblas-dev \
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
    ldd --version | head -n1; \
    hipconfig --version; \
    hipcc --version | head -n1

CMD ["/bin/bash"]