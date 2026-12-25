# Hardware verification

These NixOS x86_64 runs used the [stories260K fixture](../../testdata/models/README.md)
on December 18, 2026. The tables show medians of three runs with 32 prompt
and 32 generation tokens requested. This tiny model emphasizes startup and
request overhead. Compare results only within the same host, model and profile.

## NVIDIA RTX 3090

The Ryzen 9 5950X host used driver 620.85.02 and an SM 86 GPU.
The [CUDA staging script](../../scripts/stage-nixos-cuda-local.sh) patched
a copy of the [portable build](build-verification.md#cuda-12) for the host's
Nix interpreter and library paths. The original stayed byte-identical.
The local executable SHA-256 was
`478de4ac17572371496edc9143947e2f506be4e8b720c6d881e10d7f8b085b90`.
Host-specific packages are ineligible for portable releases.

The resolver selected CUDA over both CPU engines. With about 602 MiB of
free VRAM the router rejected a 657 MiB estimated workload with HTTP 503.
With 21,811 MiB free, JSON and SSE completions returned 200, SIGTERM left
no running engine, and one router served CUDA and ik_llama.cpp CPU requests
concurrently. At verbosity 3, b13449 logged layer assignment to `CUDA0`.
The GPU name and six-layer offload summary required verbosity 4.

| Engine | Variant (origin) | Cold load | TTFT | Prefill | Generation | Peak RSS |
| --- | --- | --- | --- | --- | --- | --- |
| llama.cpp | `prebuilt-cuda12` (b13465 + companion cudart, prebuilt-upstream) | 366.5 ms | 0.8 ms | 3,289.5 tok/s | 3,979.5 tok/s | 797.6 MiB |
| llamAmpere | `prebuilt-cuda12-sm86` (v0.9.1.1, prebuilt-upstream) | 415.1 ms | 3.9 ms | 363.9 tok/s | 3,216.1 tok/s | 681.9 MiB |
| llama.cpp | `cuda12-nixos-local` (b13449, local-build) | 318.0 ms | 1.1 ms | 2,445.0 tok/s | 2,795.8 tok/s | 731.2 MiB |

The [acceptance tests](../../tests/acceptance/local_nixos_gpu_test.go)
require local staged llama.cpp and ik_llama.cpp AVX2 packages and the
portable CUDA package. The full run requires at least 1 GiB free VRAM.
Check for skipped tests on hosts without the fixtures or driver.

```sh
nix develop --command ./scripts/stage-nixos-cuda-local.sh \
  build/out/llama.cpp/cuda12/b13449-r1 --out-dir build/out
nix develop --command go test -v -count=1 -timeout 30m \
  -run 'TestLocalNixOSCUDAStagingAndExplain|TestLocalNixOSRTX3090Turnkey' ./tests/acceptance/
```

## Intel Core Ultra X7 358H

The static manager and CPU servers ran on a second machine with a stripped
environment. Both llama.cpp and ik_llama.cpp served the local import through
one router with `--max-loaded 2`. The default-profile benchmarks used the
same model set and hardware fingerprint.

| Engine / variant | runs | gen tok/s | prefill tok/s | TTFT ms | e2e ms | cold load ms | peak RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `llama.cpp` / `cpu-generic` (b13449-r1) | 3 | 1035.0 | 992.1 | 2.32 | 32.17 | 57.26 | 19.6 MiB |
| `llama.cpp` / `cpu-avx2` (b13449-r1) | 3 | 926.1 | 910.7 | 2.56 | 36.36 | 56.67 | 19.8 MiB |
| `ik_llama.cpp` / `cpu-avx2` (main-d3d432da-r1) | 3 | 997.5 | 1912.0 | 1.81 | 34.23 | 57.08 | 44.7 MiB |

In a separate two-run throughput search, the optimizer selected
ik_llama.cpp AVX2 with flash attention at 1,298.2 generation tokens/s.
Changing the context to 256 changed the profile fingerprint, so
`run --explain` no longer cited the default-profile results.

To repeat, use an isolated XDG environment with the three staged packages
installed via `llmmgr engine build --staged-dir <directory> --activate`.
Run the benchmark once per engine and variant.

```sh
llmmgr import testdata/models/stories260K-f32.gguf --copy --alias tiny
llmmgr bench tiny --engine llama.cpp --variant cpu-generic --prompt-tokens 32 --gen-tokens 32 --runs 3 --json
llmmgr bench tiny --engine llama.cpp --variant cpu-avx2 --prompt-tokens 32 --gen-tokens 32 --runs 3 --json
llmmgr bench tiny --engine ik_llama.cpp --variant cpu-avx2 --prompt-tokens 32 --gen-tokens 32 --runs 3 --json
llmmgr optimize tiny --goal throughput --prompt-tokens 32 --gen-tokens 32 --runs 2 --json
```

## Intel Arc B390

On the same Intel host, the [Vulkan staging script](../../scripts/stage-nixos-vulkan-local.sh)
used the Nix store loader and the host ICD. The resulting executable SHA-256
was `902372defc8c506e92067d07e0d2d3c37478be675a265e676a9e4482f53e49c6`.
A successful `vulkaninfo --summary` established loader availability even
when standard library paths were empty. A successful probe with zero devices
still leaves Vulkan unavailable for inference.

The b13449-r1 server offloaded 6/6 layers. Model, KV and compute buffers
appeared on `Vulkan0`. The benchmark recorded 828 ms cold load, 2.42 ms
to first token and 1,269.7 generation tokens/s. Only one prompt token was
reported. Zero reported peak VRAM means the probe lacked memory telemetry.

Set `LOADER_DIR` to the directory containing `libvulkan.so.1` and use the
same local import as above.

```sh
nix develop --command ./scripts/stage-nixos-vulkan-local.sh \
  build/out/llama.cpp/vulkan/b13449-r1 --out-dir build/out --vulkan-loader-lib "$LOADER_DIR"
llmmgr engine build --staged-dir build/out/llama.cpp/vulkan-nixos-local/b13449-r1 --activate
llmmgr bench tiny --engine llama.cpp --variant vulkan-nixos-local --prompt-tokens 32 --gen-tokens 32 --runs 3 --json
```

## Contention and recovery

The [mixed-engine acceptance test](../../tests/acceptance/p3_contention_test.go)
ran b13449 and main-d3d432da on CPU AVX2. Four concurrent requests, JSON and
SSE on each engine, returned 200 with both processes ready. The safetensors
snapshot test used a fixture server. The [router tests](../../internal/router/contention_test.go)
used simulated GPUs to verify that split reservations wait for active streams
to finish before eviction, and that failed loads release capacity.
These checks do not establish physical multi-GPU performance.

```sh
nix develop --command go test -count=1 -v ./internal/router ./tests/acceptance \
  -run 'TestMixedEngineChaosContention|TestMultiGPUSplitEvictionAndRecovery|TestP3'
```
