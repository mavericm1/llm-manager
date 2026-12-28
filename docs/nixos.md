# NixOS and Nix

Use the flake app to run `llmmgr` with Nix and flakes enabled. On Linux the wrapper supplies tools and library paths used by engine installation and GPU detection.

[First run](#first-run) · [GPU checks](#gpu-checks) · [Build from source](#build-from-source) · [Quickstart](quickstart.md)

## First run

Run this in a shell with Nix available. You can start outside a checkout.

```sh
nix run github:mavericm1/llm-manager -- --version
```

To follow the regular CLI examples, define a temporary shell function that forwards every argument to the flake app.

```sh
llmmgr() {
  nix run github:mavericm1/llm-manager -- "$@"
}
llmmgr engine recipes --no-sync
```

Continue at [Choose a model](quickstart.md#2-choose-a-model). The function lasts for this shell. In a local checkout you can also run `nix run .#llmmgr -- tui`.

## GPU checks

On Linux the wrapper adds `vulkaninfo`, `patchelf`, binutils and glibc tools to the search path. It supplies default library locations for glibc, GCC and Vulkan. Your existing overrides take priority. The standalone binary relies on your environment.

```sh
nix run github:mavericm1/llm-manager -- catalog check
```

For Vulkan, test `vulkaninfo --summary` in the router’s environment. For NVIDIA, check `nvidia-smi`. See [hardware detection](hardware.md) and [router diagnostics](operations.md).

## Prebuilt engines

On NixOS hosts with stub-ld, the installer can adjust the executable loader and library search paths. Use the wrapper for installation so the tools are available. A patched executable can have a different digest from the upstream binary. Keep the compatibility record with the installed package during [upgrades](upgrading.md).

See [runtime hints](configuration.md) for `NIX_LD`, `NIX_GLIBC_LIB`, `NIX_GCC_LIB` and `NIX_VULKAN_LIB`. For [vLLM](engines.md#vllm) on stub-ld hosts, make sure `patchelf` is available during installation. Triton uses a C compiler at runtime.

## Build from source

For development, run the following from the repository root. The build creates `./result/bin/llmmgr`. This binary runs directly without the app wrapper.

```sh
nix build .#llmmgr
./result/bin/llmmgr --version
nix flake check
```

For source builds of the engines, see [Build engines](build-engines.md). For the development shell and test commands, see [Contributing](contributing.md).

## Local CUDA build on NixOS

After [building the portable CUDA package](build-engines.md#cuda), stage a separate local copy for hosts without the standard Linux loader. Run these commands from the repository root after building the manager.

```sh
nix develop   # needs patchelf, readelf, jq on PATH
scripts/stage-nixos-cuda-local.sh build/out/llama.cpp/cuda12/b13449-r1
./result/bin/llmmgr engine build \
  --staged-dir build/out/llama.cpp/cuda12-nixos-local/b13449-r1 --activate
```

Keep the local variant on the target host. Only the original portable artifact is eligible for distribution.
