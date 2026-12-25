# Build verification

The December 17–18, 2026 checks used Linux x86_64 and llama.cpp b13449-r1
(commit `0e66caddc718cfabf35b7c04c4097a8cfa26eb4e`). The executable
digests identify the original staged binaries before any NixOS changes.
The [stories260K fixture](../../testdata/models/README.md) tests loading
and HTTP behavior. Its generated text is unsuitable for evaluating quality.

| Variant | Bytes | Executable SHA-256 |
| --- | ---: | --- |
| cpu-generic | 22,347,984 | `e6af94f9b966b89505f3e70738b7c887f0960ae7464209aebbbe6772eca2748f` |
| cpu-avx2 | 22,899,048 | `b938a4ab845481794a22bbef17f2133d282f1b6cd878a304defb73beab246837` |
| cuda12 | 1,089,339,456 | `7c37c964587f6d5e559e3ce33d7e07f4f0c871add39a811b3f1bce030d225b48` |
| vulkan | 35,289,272 | `777a36bbd163ab6762dfad4b12a730bee8319e01b7f1234122b2cc681d358720` |

## Static CPU builds

Both [CPU recipes](../../recipes/llama.cpp/) used Nix `pkgsStatic`, GCC
16.2 and musl 1.2.6 with static OpenMP. Both passed all five
[verification gates](../../build/verification/gates.py).

1. The executable mode, size, digest and all three license files matched
   the staged manifest.
2. Neither ELF had a `PT_INTERP` segment or any `DT_NEEDED` entries.
3. Disassembly matched the declared instruction sets, as detailed below.
4. Under `env -i` with an empty library environment and unusable PATH,
   strace recorded zero successful shared library opens after the server's
   `execve`. The wrapper loaded four libraries before that boundary.
5. Health, model discovery, JSON chat and streaming chat returned HTTP 200.
   Both streams ended in `data: [DONE]`. The processes exited on SIGTERM.

The [clean-host record](0J-clean-host-proof.md) covers the separate
signature, archive, extraction and inference checks.

### CPU instruction audit

| Variant | Instructions inspected | Observations |
| --- | ---: | --- |
| cpu-generic | 3,567,220 | No SSE3+, VEX, EVEX, FMA or F16C instructions |
| cpu-avx2 | 3,652,641 | 47,190 VEX encodings, 1,432 FMA and 432 F16C instructions, zero AVX-512 |

The generic recipe disables optional ggml extensions and defines
`WUFFS_CONFIG__AVOID_CPU_ARCH`. Without that macro the vendored image
decoder contributed 437 vector instructions despite the ggml settings.
The gate accepted 38 `tzcnt` and 25 `lzcnt` disassembly labels with
`F3 [REX] 0F BC/BD` encodings that older CPUs decode as `rep bsf/bsr`.
The AVX2 recipe requires AVX2, FMA, F16C and BMI2.

The Ryzen 9 5950X and Core Ultra X7 358H runs gave no basis for a
dedicated static AVX-512 release. The upstream CPU package already
dispatches among CPU plugins. Reconsider a static variant after recording
the exact extensions on an eligible host, measuring gains over both AVX2
and runtime dispatch with matching workloads, and auditing the resulting
binary against its declared features.

## Portable GPU builds

Both Ubuntu 22.04 builders compiled without network access after staging
their inputs. Both binaries passed `verify-elf` as `driver-dependent`
with the standard x86_64 interpreter, no Nix store paths and maximum
required GLIBC symbol version 2.34 against a 2.35 limit.
The [toolchain guide](../../build/toolchains/README.md) documents image
preparation. Container builds must preserve host ownership of outputs.

### CUDA 12

The CUDA 12.8.1 build used 16 parallel jobs to limit memory pressure.
It linked the CUDA runtime and cuBLAS statically.
In a clean Ubuntu 22.04 container without a toolkit, the process mapped
the host NVIDIA driver and system runtime libraries. It offloaded all
six layers to an RTX 3090. Health, discovery, JSON chat and streaming
chat passed, with 206 SSE chunks and a final done marker.
The [release status](../licensing/publish-status.json) tracks the separate
redistribution review for the source build.

### Vulkan

The builder supplied a local Shaderc checkout through
`GGML_VULKAN_SHADERC_SOURCE_DIR` for the nested build. Static Shaderc
compiles shaders at runtime. The only driver dependency in `DT_NEEDED`
was `libvulkan.so.1`. Without the loader the binary exited 127 before
startup, so the resolver must check for a loader and usable device.
See the [Intel hardware run](hardware-verification.md#intel-arc-b390)
for successful inference.

## Reproduce the checks

From the repository root, set `SOURCE` to a clean checkout of the
commit above. The CPU commands stage each variant and write a fresh
per-digest report.

```sh
for variant in cpu-generic cpu-avx2; do
  nix develop --command ./scripts/build-engine.sh "recipes/llama.cpp/$variant.toml" \
    --source-dir "$SOURCE" --out-dir build/out || exit 1
  nix develop --command ./build/verification/run-gates.sh \
    "build/out/llama.cpp/$variant/b13449-r1" \
    --model testdata/models/stories260K-f32.gguf \
    --report "build/out/$variant-gates.json" || exit 1
done
```

With the pinned builders available, repeat the GPU linkage checks.
Run the [hardware tests](hardware-verification.md) separately for inference.

```sh
for variant in cuda12 vulkan; do
  nix develop --command ./scripts/build-engine.sh "recipes/llama.cpp/$variant.toml" \
    --source-dir "$SOURCE" --out-dir build/out || exit 1
  nix develop --command verify-elf --class driver-dependent --backend "${variant%12}" \
    --glibc-max 2.35 --arch x86_64 "build/out/llama.cpp/$variant/b13449-r1/llama-server" || exit 1
done
```

## Install and recovery checks

The [CLI acceptance suite](../../tests/acceptance/) passed all nine original
scenarios. The host run used a real server for signed installation and
inference, local import with an external binary, corrupt GGUF rejection
and child cleanup after SIGKILL. A controlled server exercised cancellation
during a shared cold load and eviction during an active stream. Transfer
resume, tampered downloads, revocation and unknown-model rejection required
no inference.

```sh
nix develop --command go test -count=1 -timeout 20m -v ./tests/acceptance/...
```
