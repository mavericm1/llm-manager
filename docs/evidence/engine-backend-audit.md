# Upstream engine backends

Checked on 2026-12-22 against the release assets linked below and the embedded recipes on this branch. Each row groups all recipe versions for one engine family. Run `llmmgr engine recipes` to see the variants available to your build and their compatibility with your host.

## Added Linux x86_64 variants

The catalog uses `rocm` for the AMD backend. `hip` selects the same backend. Intel SYCL requires a Level Zero device. All downloads retain the existing engine adapters and direct model formats.

| Engine and release | Embedded coverage | Verification and limits |
| --- | --- | --- |
| [Prism b12389](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12389-d9963a7) | ROCm 7.2, SYCL FP16 and FP32, CUDA 12.4, 12.8 and 13.3, plus existing CPU, Vulkan and Metal | All six new archives passed hash and ELF checks. CUDA 13.3 generated text from the stories260K GGUF on an RTX 3090 with flash attention disabled. CUDA and ROCm link OpenSSL 3 through server libraries. CUDA requires host cuDART and cuBLAS. Intel requires oneAPI 2025.3.3. |
| [llama.cpp b13494](https://github.com/ggml-org/llama.cpp/releases/tag/b13494) | SYCL FP16 and FP32 alongside CPU, CUDA, Vulkan and Metal | Both downloads passed hash and ELF checks. Intel requires oneAPI 2026.2. The separate b13449 ROCm 6.4.4 source recipe covers gfx1100–1103, gfx1150–1151 and gfx1200–1201. |
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1288-addada6) | ROCm 10.1.0 alongside CPU, Vulkan and Metal | The verified ZIP contains `build/bin/sd-server` and an AMD plugin that links HIP ABI 7, hipBLAS, hipBLASLt and rocBLAS. |
| [mistral.rs v0.9.5](https://github.com/EricLBuehler/mistral.rs/releases/tag/v0.9.5) | CUDA 13 alongside CPU, Metal and CUDA 12 | Verified a CUDA 13 archive per supported Linux x86_64 SM. The latest available toolkit in this release is 13.3 for SM 90 and 13.2 for SM 80, 86, 89, 100 and 120. |
| [Seppia v0.8.3](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.3) | CUDA 13.4 alongside CUDA 12.8 | Verified the cu134 archive and SM 86, 89 and 120 device code. |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/tree/d3d432da88ac67a9a16b1d7be8ed7da0b85e319b) | AVX2 source builds for CPU, Vulkan, CUDA 12 and ROCm | The Vulkan server passed ELF checks, offloaded 6/6 layers to a GeForce RTX 3090 and completed a request with the stories260K fixture. CUDA and HIP checks covered individual compilation units on SM 86 and gfx1100. Full builds and inference for those two variants remain unverified. |
| [llama-cpp-turboquant v0.4.0](https://github.com/TheTom/llama-cpp-turboquant/releases/tag/tqp-v0.4.0) | CPU, Vulkan | Apple Silicon Metal. |
| [Basalt v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) | None | Blackwell CUDA 13 builds require Basalt model packs. |
| [llamAmpere v0.9.2.4](https://github.com/JakeATX/llamAmpere/releases/tag/v0.9.2.4) | CUDA 12 SM 86 | The Linux server archive targets CUDA 12. No HIP or SYCL server package found. |
| [Strata v0.2.40 feed](https://github.com/Niko1221/Strata/releases/download/v0.2.40/strata-feed.json) | None | CUDA 12 and 13, four HIP targets, SYCL and Metal require model preparation. The feed lists model-specific workers separately under `shape_engines`. |

## Qualification and updates

The new prebuilts were downloaded from the tagged upstream releases. SHA-256 checks covered both the archives and the executables. The ELF review covered server binaries and GPU plugins. Intel and AMD inference still require hardware testing. The prebuilt rotation policy lists platform-specific directories under `manual_families` so a routine release update cannot replace a reviewed runtime ABI or remove a GPU-only archive. Refresh those pins separately after checking the release assets and their dependencies.

## Source build options

The following build switches are leads for separate qualification. An inherited GGML option can compile yet still lack the kernels a fork needs.

- [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/b13642/ggml/CMakeLists.txt) has HIP on Linux, plus options including OpenCL, MUSA, WebGPU and Hexagon.
- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/blob/master-1288-addada6/CMakeLists.txt) exposes HIPBLAS, CUDA, SYCL, OpenCL and MUSA.
- [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/blob/main/ggml/CMakeLists.txt) exposes HIPBLAS, SYCL, CUDA, Metal, Vulkan and MUSA.
- [TurboQuant](https://github.com/TheTom/llama-cpp-turboquant/blob/tqp-v0.4.0/ggml/CMakeLists.txt) and [llamAmpere](https://github.com/JakeATX/llamAmpere/blob/v0.9.2.4/ggml/CMakeLists.txt) include GGML backend options such as HIP and SYCL. Neither checked release includes a Linux HIP or SYCL package.

Before adding a package, check that it contains the expected server, verify its license and hashes, inspect bundled libraries and required drivers, and test model loading and inference on the target hardware. See the [model format research](pack-models.md) for the reasons Basalt and Strata were excluded.
