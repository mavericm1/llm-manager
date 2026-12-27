# Engine qualification

Run `llmmgr engine recipes` for current builds. The records below identify
the releases actually examined. See [engines](../engines.md) for installation
and the [API matrix](../engine-native-matrix.md) for route support.

## Prebuilt packages

On December 18, 2026, the following x86_64 packages passed staging and
`verify-elf --class prebuilt-upstream`. The columns show archive and
executable SHA-256 prefixes. Matching executables can ship with different
backend libraries, so the archive identity matters.

| Recipe | Release | Asset (bytes) | Asset SHA-256 (first 16) | Exec SHA-256 (first 16) | Max GLIBC | `verify-elf prebuilt-upstream` | Live proof |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `llama.cpp-prebuilt/prebuilt-cpu` | b13465 | 24,774,780 | `9e3aa2bfe94f6c99` | `61b17fd28f91838b` | 2.34 | **PASS** (cpu) | NixOS inference + Ubuntu 22.04 inference |
| `llama.cpp-prebuilt/prebuilt-vulkan` | b13465 | 29,342,044 | `c47129c62dbf55a8` | `61b17fd28f91838b` | 2.34 | **PASS** (vulkan) | build-stage only (no Vulkan ICD on this host) |
| `llama.cpp-prebuilt/prebuilt-cuda12` | b13465 | 246,086,112 (+ companion 594,379,618) | `6faf21a7b717ad25` (+ `be5a75485768d41f`) | `130b3f0092944df9` | 2.34 | **PASS** (cuda) | build-stage + companion extraction, later [GPU benchmark](hardware-verification.md#nvidia-rtx-3090) |
| `mistral.rs/prebuilt-cpu` | v0.9.5 | 36,346,799 | `9b542da90b6541ab` | `16dd96005ef8e663` | 2.35 | **PASS** (cpu) | NixOS `--version` + text generation |
| `mistral.rs/prebuilt-cuda128-sm86` | v0.9.5 | 1,118,171,934 | `b41878c584d55b3e` | `943ecf3c6795165c` | 2.35 | **PASS** (cuda) | NixOS `--version` + CUDA init on RTX 3090 |
| `llamAmpere/prebuilt-cuda12-sm86` | v0.9.1.1 | 1,953,761,280 | `0dadc837f8de342a` | `2b45d96e886e4007` | 2.35 across the bundle | **PASS** (cuda) | Ubuntu startup, NixOS CPU inference and later RTX 3090 benchmark |

The original llama.cpp and mistral.rs packages needed shared libraries
outside the self-built linkage classes. The prebuilt class checks the
interpreter, library dependencies and relative search paths, including
whether symlinks stay in the install directory. Check the complete bundle.
The llamAmpere executable required GLIBC 2.34, while its libraries required
2.35. That archive included CUDA 12.4 and targeted SM 86.

The NixOS install of llama.cpp b13465 required search paths on individual
shared objects. In a three-object probe on glibc 2.44 the executable found
`libfoo.so`, but `libfoo.so` could only load `libbar.so` after its own
search path was updated. In the real package, `libllama-common.so` needed
OpenSSL 3. Inspect `nixos-compat.json` for resolved host libraries and
patched objects. The clean Ubuntu 22.04 CPU test ran the unpatched bundle.

To check another release, verify the archive and companion digests, inspect
the executable and bundled libraries with `readelf -d -l -V`, then stage
the pinned recipe. In a clean test environment, follow the
[installation guide](../quickstart.md) and exercise the target workload.
Record the driver and layer assignment for GPU runs. The original Vulkan
prebuilt lacked a test ICD, and mistral.rs CUDA initialization alone left
generation unverified.

## Adapter behavior

### ik_llama.cpp

The main-d3d432da-r1 CPU AVX2 executable
(`b58e9dce03ff9fae95bc579489709c48b2d05b52ff5aae9c867523c6f19302fb`)
passed all five [build gates](build-verification.md#static-cpu-builds).
The [adapter](../../internal/engines/adapters/ikllama/) accounts for
these observed differences from llama.cpp b13449.

- Use `--webui none` for headless execution. The fork rejects `--no-webui`.
- GPU layers require an integer. Use `-1` for all layers on GPU builds.
  The literal `all` fails integer parsing.
- Health status `no slot available` with HTTP 200 means the server is busy
  and ready. Loading returns 503.
- Bind failures contain `couldn't bind to server socket`. Corrupt weights
  can report `invalid magic` without the expected-format suffix.
- The server may create `llama.log` in its working directory. Run fixture
  probes in a temporary directory.

See [endpoint verification](endpoint-verification.md) for the unresolved
intermittent failures and the raw completion check.

### mistral.rs

The v0.9.5 release binary's `serve --help` and negative probes in Ubuntu
22.04 established the following [adapter](../../internal/engines/adapters/mistralrs/)
constraints.

- Use `-m` for a local safetensors directory or `-f` for GGUF. Without
  `-m`, semicolon-separated shards must share one parent directory.
  A separate `--mmproj` requires GGUF.
- `-n, --device-layers` accepts an `ORD:NUM;...` map. `--cpu` forces CPU
  execution. The release lacks thread count, flash attention and alias flags.
- `--pa-cache-type` controls one cache type. It cannot represent independent
  K and V quantization requests.
- The pinned loader honors `HF_HUB_OFFLINE=1` for local serving.

## Backend checks

The December 22, 2026 review covered Linux x86_64 archives and source
builds. Coverage groups variants across releases of each family.
`hip` selects ROCm. Intel SYCL requires a Level Zero device.

| Engine and release | Embedded coverage | Verification and limits |
| --- | --- | --- |
| [Prism b12389](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12389-d9963a7) | ROCm 7.2, SYCL FP16 and FP32, CUDA 12.4, 12.8 and 13.3, plus existing CPU, Vulkan and Metal | All six new archives passed hash and ELF checks. CUDA 13.3 generated text from the stories260K GGUF on an RTX 3090 with flash attention disabled. CUDA and ROCm link OpenSSL 3 through server libraries. CUDA requires host cuDART and cuBLAS. Intel requires oneAPI 2025.3.3. |
| [llama.cpp b13494](https://github.com/ggml-org/llama.cpp/releases/tag/b13494) | SYCL FP16 and FP32 alongside CPU, CUDA, Vulkan and Metal | Both downloads passed hash and ELF checks. Intel requires oneAPI 2026.2. The separate b13449 ROCm 6.4.4 source recipe covers gfx1100–1103, gfx1150–1151 and gfx1200–1201. |
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1288-addada6) | ROCm 10.1.0 alongside CPU, Vulkan and Metal | The verified ZIP contains `build/bin/sd-server` and an AMD plugin that links HIP ABI 7, hipBLAS, hipBLASLt and rocBLAS. |
| [mistral.rs v0.9.5](https://github.com/EricLBuehler/mistral.rs/releases/tag/v0.9.5) | CUDA 13 alongside CPU, Metal and CUDA 12 | Verified a CUDA 13 archive per supported Linux x86_64 SM. The latest available toolkit in this release is 13.3 for SM 90 and 13.2 for SM 80, 86, 89, 100 and 120. |
| [Seppia v0.8.3](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.3) | CUDA 13.4 alongside CUDA 12.8 | Verified the cu134 archive and SM 86, 89 and 120 device code. |
| Seppia [v0.8.5](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.5) and [v0.8.6](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.6) | CUDA 13.4 alongside CUDA 12.8 | Verified both cu134 archive digests, executable hashes, ELF linkage, glibc 2.35 and SM 86, 89 and 120 device code. Both CUDA variants rotate together. |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/tree/d3d432da88ac67a9a16b1d7be8ed7da0b85e319b) | AVX2 source builds for CPU, Vulkan, CUDA 12 and ROCm | The Vulkan server passed ELF checks, offloaded 6/6 layers to a GeForce RTX 3090 and completed a request with the stories260K fixture. CUDA and HIP checks covered individual compilation units on SM 86 and gfx1100. Full builds and inference for those two variants remain unverified. |
| [llama-cpp-turboquant v0.4.0](https://github.com/TheTom/llama-cpp-turboquant/releases/tag/tqp-v0.4.0) | CPU, Vulkan | Apple Silicon Metal. |
| [llamAmpere v0.9.2.4](https://github.com/JakeATX/llamAmpere/releases/tag/v0.9.2.4) | CUDA 12 SM 86 | The Linux server archive targets CUDA 12. No HIP or SYCL server package found. |

Archive and executable hashes and ELF checks covered the new prebuilts.
Intel SYCL and AMD inference still need hardware testing. The rotation
policy keeps platform-specific directories in `manual_families` for
separate review of dependencies when updating pins.

## Model portability

Managed engines must load GGUF or Hugging Face safetensors directly.
[Basalt v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0)
required its own packs. [Strata v0.2.40](https://github.com/Niko1221/Strata/tree/v0.2.40)
converted inputs to prepared artifacts. The December 23 review covered
formats and launch paths only. Both integrations were retired. Historical
inventories remain readable. A managed Python runtime is eligible when
the engine loads standard files directly.
