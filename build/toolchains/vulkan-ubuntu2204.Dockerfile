# syntax=docker/dockerfile:1
#
# vulkan-ubuntu2204 — pinned old-glibc Vulkan builder container baseline.
# Workstream 2I defines and digest-pins it for the Vulkan qualification
# (ARCHITECTURE.md §5 "Backend rules" GPU, §11 task 2I).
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
#     verify-elf --class driver-dependent --backend vulkan --glibc-max 2.35 <bin>
#
#   i.e. PT_INTERP exactly /lib64/ld-linux-x86-64.so.2, DT_NEEDED a subset of
#   the Vulkan allowlist (libc.so.6, libm.so.6, libdl.so.2, libpthread.so.0,
#   librt.so.1, ld-linux-x86-64.so.2, libvulkan.so.1), all required
#   GLIBC_<ver> <= 2.35, and NO /nix/store path in PT_INTERP, RPATH or RUNPATH.
#
# DIGEST PINNING (workstream 2I) — DONE 2026-12-18:
#   The base image below is pinned by its exact immutable registry digest,
#   resolved from Docker Hub (never invented) and verified with `docker
#   inspect` + the Docker Hub API:
#
#     docker pull ubuntu:22.04
#     docker inspect --format='{{index .RepoDigests 0}}' ubuntu:22.04
#     # -> ubuntu@sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f
#     # cross-checked: https://hub.docker.com/v2/repositories/library/ubuntu/tags/22.04/
#     #   -> "digest": "sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f"
#
#   The built toolchain image is additionally pinned by its own digest in
#   recipes/llama.cpp/vulkan.toml (`build.image =
#   "<ref>@sha256:<digest>"`, frozen schema v1) and in the signed registry
#   snapshot.
#
#   To rebuild with a different (still digest-pinned) base, override the ARG:
#
#     docker build \
#       --build-arg VULKAN_BASE_IMAGE=ubuntu@sha256:<64-hex-digest> \
#       -t llm-manager-vulkan-builder:local build/toolchains/
#
# GLSLC IS DELIBERATELY NOT INSTALLED (2I finding, verified 2026-12-18):
#   A grep of the ENTIRE pinned llama.cpp tree
#   (0e66caddc718cfabf35b7c04c4097a8cfa26eb4e) for "glslc" returns ZERO
#   references. At this commit llama.cpp does NOT compile GLSL -> SPIR-V with
#   glslc at build time. Instead:
#
#     - ggml/src/ggml-vulkan/vulkan-shaders/*.glsl|*.comp sources are
#       embedded as STRINGS into the binary
#       (cmake/embed-shader-sources.cmake + vulkan-shaders-gen);
#     - at RUNTIME ggml-vulkan compiles GLSL -> SPIR-V with Shaderc, which is
#       linked STATICALLY (libshaderc_combined.a via the
#       ggml-vulkan-shaderc-build ExternalProject;
#       GGML_VULKAN_SHADERC_SHARED is OFF by default and GGML_STATIC forbids
#       the shared variant outright).
#
#   Consequence: no libshaderc.so can ever appear in DT_NEEDED, and installing
#   a glslc binary into this image would add an unused moving input. The
#   runtime GLSL->SPIR-V compiler is therefore a BUILD dependency baked into
#   this image (see below), not a runtime dependency of the artifact.
#
# NETWORK-FREE COMPILE — SHADERC DEPENDENCIES BAKED IN (ARCHITECTURE.md §4):
#   Upstream ggml-vulkan fetches its four build-time dependencies (shaderc,
#   glslang, spirv-tools, spirv-headers) via CMake FetchContent from the URLs
#   pinned in ggml/src/ggml-vulkan/cmake/shaderc/sources.json at the pinned
#   commit. Compilation must run with --network=none (the cmake driver does
#   so), so those exact archives are downloaded HERE — at image-build time,
#   with their exact upstream SHA-256 digests verified — and laid out as the
#   "local Shaderc checkout with its third_party dependencies" that upstream
#   documents for GGML_VULKAN_SHADERC_SOURCE_DIR:
#
#     /opt/vk-shaderc/shaderc/                        (shaderc tree)
#     /opt/vk-shaderc/shaderc/third_party/glslang/    (glslang tree)
#     /opt/vk-shaderc/shaderc/third_party/spirv-tools/
#     /opt/vk-shaderc/shaderc/third_party/spirv-headers/
#
#   The recipe then passes:
#
#     -DGGML_VULKAN_SHADERC_SOURCE_DIR=/opt/vk-shaderc/shaderc
#
#   which ggml/src/ggml-vulkan/cmake/shaderc.cmake propagates into the nested
#   shaderc ExternalProject build (it is in that module's settings list), and
#   the nested ggml/src/ggml-vulkan/cmake/shaderc/CMakeLists.txt takes its
#   GGML_VULKAN_SHADERC_SOURCE_DIR branch: it consumes the provided trees
#   directly and NEVER invokes FetchContent — zero network at compile time.
#   (FETCHCONTENT_SOURCE_DIR_* alone is NOT sufficient: the nested
#   ExternalProject build does not inherit those variables — 2I finding.)
#   If a future source pin changes sources.json, this Dockerfile MUST be
#   updated in lockstep (the sha256sum checks below fail the image build on
#   any mismatch).

ARG VULKAN_BASE_IMAGE=ubuntu@sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f

FROM ${VULKAN_BASE_IMAGE}

# Reset any inherited entrypoint (parity with the CUDA builder; keeps stdout
# deterministic for the build drivers' provenance probes).
ENTRYPOINT []

# Deterministic builder tooling. The apt package set below is installed once,
# at image-build time, and frozen into this image's digest; engine compilation
# itself never installs packages (see NETWORK-FREE COMPILE above). 2I pins the
# resulting image by digest in recipes/llama.cpp/vulkan.toml.
#
# libvulkan-dev provides the Vulkan headers and the loader stub
# (/usr/lib/x86_64-linux-gnu/libvulkan.so, SONAME libvulkan.so.1) that
# find_package(Vulkan REQUIRED) + Vulkan::Vulkan link against. The final
# binary's DT_NEEDED libvulkan.so.1 resolves against the HOST's Vulkan loader
# at runtime — the allowed driver boundary (ARCHITECTURE.md §5), never a
# shipped library.
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential \
      cmake \
      ninja-build \
      pkg-config \
      git \
      libvulkan-dev \
      binutils \
      ca-certificates \
      curl \
      python3 \
      zstd \
      patchelf \
 && rm -rf /var/lib/apt/lists/*

# Vulkan headers + Vulkan-Hpp: Ubuntu 22.04's libvulkan-dev ships Vulkan
# 1.3.204 headers/Hpp, but llama.cpp b13449 requires newer ones unconditionally
# (vk::DriverId::eMesaDozen; the value-returning PhysicalDevice::getProperties2
# overload; ggml-vulkan-types.h guards on VK_HEADER_VERSION >= 301). 2I pins
# Vulkan-Headers 1.4.363.0 — the release matching the vulkan-loader 1.4.363.0
# present on the 2I qualification host (mavlap-x7) — by its exact immutable
# commit (tag vulkan-sdk-1.4.363.0 is a lightweight tag; the tag SHA *is* the
# commit SHA) and the tarball's SHA-256, and installs the include tree into
# /usr/local/include, which the compiler searches before /usr/include. The
# libvulkan-dev loader STUB (/usr/lib/x86_64-linux-gnu/libvulkan.so, the only
# thing find_package(Vulkan)/Vulkan::Vulkan links) stays the system one: the
# runtime loader on the host resolves the API — the allowed driver boundary
# (ARCHITECTURE.md §5). Header/loader ABI coupling is safe: the loader's
# entry points are queried at runtime and the headers only declare them.
RUN set -eux; \
    cd /tmp; \
    curl -fsSL -o vulkan-headers.tar.gz \
      "https://codeload.github.com/KhronosGroup/Vulkan-Headers/tar.gz/6802bb4733b63ed5efd3adb308a6c885ef180ea1"; \
    echo "9044fbb356160e43201dc2094acb44c8a906722a63a35f48fc0f051579db9bb6  vulkan-headers.tar.gz" | sha256sum -c -; \
    mkdir x-vulkan-headers && tar -xzf vulkan-headers.tar.gz -C x-vulkan-headers --strip-components=1; \
    mkdir -p /usr/local/include; \
    cp -a x-vulkan-headers/include/. /usr/local/include/; \
    rm -rf x-vulkan-headers vulkan-headers.tar.gz; \
    grep -E '^#define VK_HEADER_VERSION ' /usr/local/include/vulkan/vulkan_core.h

# Bake the four Shaderc build-time dependencies with their EXACT upstream
# URLs and SHA-256 digests from
# ggml/src/ggml-vulkan/cmake/shaderc/sources.json at pinned commit
# 0e66caddc718cfabf35b7c04c4097a8cfa26eb4e (b13449), laid out as the local
# Shaderc checkout GGML_VULKAN_SHADERC_SOURCE_DIR expects (shaderc tree +
# third_party/{glslang,spirv-tools,spirv-headers}). Any digest mismatch fails
# the image build. --strip-components=1 removes each archive's single
# top-level directory so the project roots land exactly where upstream's
# CMakeLists checks them.
RUN set -eux; \
    mkdir -p /opt/vk-shaderc; \
    cd /tmp; \
    curl -fsSL -o shaderc.tar.gz \
      "https://codeload.github.com/google/shaderc/tar.gz/b64fd42c4a2a9d501c47aca5d3571f7673a5e9cc"; \
    echo "b0f73c2f50df5f24e78fae6d04f1e95131c65ea3ea13fd8998a317a5d632a51f  shaderc.tar.gz" | sha256sum -c -; \
    mkdir x-shaderc && tar -xzf shaderc.tar.gz -C x-shaderc --strip-components=1 \
      && mv x-shaderc /opt/vk-shaderc/shaderc; \
    mkdir -p /opt/vk-shaderc/shaderc/third_party; \
    curl -fsSL -o glslang.tar.gz \
      "https://codeload.github.com/KhronosGroup/glslang/tar.gz/e1b562a8bed273a02f30b59b66a5d499793cede5"; \
    echo "907174a24713c6202c146f164bf81783f1fbc79c8cb821a30f18f159eb980312  glslang.tar.gz" | sha256sum -c -; \
    mkdir x-glslang && tar -xzf glslang.tar.gz -C x-glslang --strip-components=1 \
      && mv x-glslang /opt/vk-shaderc/shaderc/third_party/glslang; \
    curl -fsSL -o spirv-tools.tar.gz \
      "https://codeload.github.com/KhronosGroup/SPIRV-Tools/tar.gz/ef96ed763b43b59b33b31b362f09a02b729fa1c9"; \
    echo "82c62146083fd558735a3171cf97cfc47903ca7d368482e87f94bd44883c0f00  spirv-tools.tar.gz" | sha256sum -c -; \
    mkdir x-spirv-tools && tar -xzf spirv-tools.tar.gz -C x-spirv-tools --strip-components=1 \
      && mv x-spirv-tools /opt/vk-shaderc/shaderc/third_party/spirv-tools; \
    curl -fsSL -o spirv-headers.tar.gz \
      "https://codeload.github.com/KhronosGroup/SPIRV-Headers/tar.gz/04fd3caa1e8267e4d95c806cad901181728e1006"; \
    echo "392f4801409aad9c4f1b77745f179952fd6264e4c8bd0fc1bc45dfa6807bf6d0  spirv-headers.tar.gz" | sha256sum -c -; \
    mkdir x-spirv-headers && tar -xzf spirv-headers.tar.gz -C x-spirv-headers --strip-components=1 \
      && mv x-spirv-headers /opt/vk-shaderc/shaderc/third_party/spirv-headers; \
    rm -f /tmp/*.tar.gz; \
    test -f /opt/vk-shaderc/shaderc/CMakeLists.txt; \
    test -f /opt/vk-shaderc/shaderc/third_party/glslang/CMakeLists.txt; \
    test -f /opt/vk-shaderc/shaderc/third_party/spirv-tools/CMakeLists.txt; \
    test -f /opt/vk-shaderc/shaderc/third_party/spirv-headers/CMakeLists.txt

# Record the exact toolchain identity for build provenance (ARCHITECTURE.md
# §4) and verify the builder prerequisites. glibc on Ubuntu 22.04 is 2.35 —
# the symbol ceiling for this baseline.
RUN set -eux; \
    cmake --version | head -n1; \
    ninja --version; \
    gcc --version | head -n1; \
    g++ --version | head -n1; \
    git --version; \
    patchelf --version; \
    readelf --version | head -n1; \
    ldd --version | head -n1; \
    echo "system libvulkan-dev headers (shadowed):"; \
    grep -rhE '^#define VK_HEADER_VERSION ' /usr/include/vulkan/vulkan_core.h; \
    echo "effective headers (/usr/local/include, searched first):"; \
    grep -rhE '^#define VK_HEADER_VERSION ' /usr/local/include/vulkan/vulkan_core.h; \
    test -f /usr/lib/x86_64-linux-gnu/libvulkan.so; \
    libstdcpp_a="$(g++ -print-file-name=libstdc++.a)"; \
    test "$libstdcpp_a" != "libstdc++.a"; \
    test -f "$libstdcpp_a"; \
    libgcc_a="$(g++ -print-file-name=libgcc.a)"; \
    test "$libgcc_a" != "libgcc.a"; \
    test -f "$libgcc_a"

# NETWORK-FREE COMPILE STEP (ARCHITECTURE.md §4):
# After this image is built and digest-pinned, engine compilation runs with
# network access disabled. All inputs (pinned source checkout, submodules,
# dependency snapshots, the baked Shaderc trees) must be staged into the
# container beforehand:
#
#   docker run --rm --network=none \
#     -v "$SRC:/src:ro" -v "$OUT:/build" \
#     <registry>/llm-manager-vulkan-builder@sha256:<digest> \
#     bash -c 'cmake -S /src -B /build -G Ninja \
#                -DBUILD_SHARED_LIBS=OFF -DGGML_VULKAN=ON \
#                -DGGML_VULKAN_SHADERC_SOURCE_DIR=/opt/vk-shaderc/shaderc \
#                ... && ninja -C /build ...'
#
# The driver-dependent output is then verified on the host (or via Nix-managed
# tooling) with `verify-elf --class driver-dependent --backend vulkan
# --glibc-max 2.35` before it may be packaged.

CMD ["/bin/bash"]
