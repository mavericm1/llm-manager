# Build engines from source

For a first run, follow the [quickstart](quickstart.md). Use this guide when you need a custom Linux build. For the examples below, start at the repository root with Docker available for CUDA builds and Nix with flakes enabled for the development shell. See [Nix setup](nixos.md#build-from-source) or the [Docker development environment](contributing.md).

```sh
nix build .#llmmgr
nix develop
```

The build script enters the static CPU shell automatically when needed. Run the following commands inside the development shell.

## CPU

```sh
# llama.cpp cpu-avx2 (pinned upstream b13449)
scripts/build-engine.sh recipes/llama.cpp/cpu-avx2.toml --out-dir build/out
./result/bin/llmmgr engine build \
  --staged-dir build/out/llama.cpp/cpu-avx2/b13449-r1 --activate

# ik_llama.cpp cpu-avx2 (pinned upstream main-d3d432da)
scripts/build-engine.sh recipes/ik_llama.cpp/cpu-avx2.toml --out-dir build/out
./result/bin/llmmgr engine build \
  --staged-dir build/out/ik_llama.cpp/cpu-avx2/main-d3d432da-r1 --activate
```

`engine build --staged-dir` verifies and ingests the staged package as a
`local-build` (origin recorded, distinct from signed registry releases);
`--activate` promotes it to its family's active pointer. Check with:

```sh
./result/bin/llmmgr engine list
```

## CUDA

The portable CUDA build compiles **network-free** inside the pinned
CUDA 12.8.1 / Ubuntu 22.04 builder container
([`../build/toolchains/`](../build/toolchains/README.md)). The shipped recipe
pins the builder image by its own digest; if you do not have that exact image
locally, follow the digest-pinning workflow in
[`../build/toolchains/README.md`](../build/toolchains/README.md) to build and
pin your own, then point `build.image` in the recipe at it.

```sh
# One-time: build the pinned toolchain image (see toolchains README for the
# digest-pinning workflow the recipe expects).
docker build \
  -f build/toolchains/cuda12-ubuntu2204.Dockerfile \
  -t llm-manager-cuda12-builder:local build/toolchains/

# The build takes ~17 min on 16 cores (0E evidence report).
scripts/build-engine.sh recipes/llama.cpp/cuda12.toml --out-dir build/out
./result/bin/llmmgr engine build \
  --staged-dir build/out/llama.cpp/cuda12/b13449-r1 --activate
```

The output links CUDA runtime/cuBLAS/cuBLASLt **statically** and needs only
the host NVIDIA driver (`libcuda.so.1`) at runtime — no CUDA toolkit.

On NixOS, follow the [local CUDA staging steps](nixos.md#local-cuda-build-on-nixos) to make a host-specific copy.
