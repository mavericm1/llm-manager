# Upstream engine backends

Checked on 2026-12-22 against the release assets linked below and the embedded recipes on this branch. Each row groups all recipe versions for one engine family. Run `llmmgr engine recipes` to see the variants available to your build and their compatibility with your host.

## Additional downloads

The strongest candidates for Linux x86_64 are Prism for both AMD and Intel, llama.cpp for Intel, and stable-diffusion.cpp for AMD. HIP is the AMD programming interface. Release filenames generally identify the ROCm software stack. An Intel SYCL package and an OpenVINO package have different runtime requirements.

| Engine and release | Embedded coverage | Other upstream packages worth checking |
| --- | --- | --- |
| [Prism](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12389-d9963a7) | CPU, Vulkan, Metal | Linux x86_64 ROCm 7.2, SYCL FP16 and FP32, CUDA 12.4, 12.8 and 13.3. Apple Silicon also has a KleidiAI build. |
| [llama.cpp b13642](https://github.com/ggml-org/llama.cpp/releases/tag/b13642) | CPU, CUDA 12 and 13, Vulkan, Metal | Ubuntu x86_64 SYCL FP16 and FP32, OpenVINO 2026.5.1. The ROCm 10.0 archive is for Windows. Ubuntu s390x includes a zDNN variant outside llmmgr's architecture list. |
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1288-addada6) | CPU, Vulkan, Metal | Ubuntu 24.04 x86_64 ROCm 10.1.0. The CUDA package in this release targets Windows. |
| [llama-cpp-turboquant v0.4.0](https://github.com/TheTom/llama-cpp-turboquant/releases/tag/tqp-v0.4.0) | CPU, Vulkan | Apple Silicon Metal. |
| [mistral.rs v0.9.5](https://github.com/EricLBuehler/mistral.rs/releases/tag/v0.9.5) | CPU, Metal, CUDA 12 | Linux CUDA 13.0 through 13.3. Check each architecture and GPU compute capability separately. |
| [Seppia v0.8.3](https://github.com/sfumato-ai/seppia/releases/tag/v0.8.3) | CUDA 12.8 | Linux x86_64 CUDA 13.4. The generic Linux archive duplicates CUDA 12.8. |
| [Basalt v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) | Linux x86_64 CUDA 13 | Linux ARM64 Blackwell SM 121, outside the approved managed Python platforms for Basalt. |
| [llamAmpere v0.9.2.4](https://github.com/JakeATX/llamAmpere/releases/tag/v0.9.2.4) | CUDA 12 SM 86 | The Linux server archive targets CUDA 12. No HIP or SYCL server package found. |
| [ik_llama.cpp t0002](https://github.com/ikawrakow/ik_llama.cpp/releases/tag/t0002) | CPU AVX2 source build | No binary assets in this prerelease. |
| [Strata v0.2.40 feed](https://github.com/Niko1221/Strata/releases/download/v0.2.40/strata-feed.json) | CUDA 12 and 13, four HIP targets, SYCL, Metal | These eight recipes cover the main worker on Linux x86_64 and Apple Silicon. The feed lists model-specific workers separately under `shape_engines`. |

## Source build options

The following build switches are leads for separate qualification. An inherited GGML option can compile yet still lack the kernels a fork needs.

- [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/b13642/ggml/CMakeLists.txt) has HIP on Linux, plus options including OpenCL, MUSA, WebGPU and Hexagon.
- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp/blob/master-1288-addada6/CMakeLists.txt) exposes HIPBLAS, CUDA, SYCL, OpenCL and MUSA.
- [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/blob/main/ggml/CMakeLists.txt) exposes HIPBLAS, SYCL, CUDA, Metal, Vulkan and MUSA.
- [TurboQuant](https://github.com/TheTom/llama-cpp-turboquant/blob/tqp-v0.4.0/ggml/CMakeLists.txt) and [llamAmpere](https://github.com/JakeATX/llamAmpere/blob/v0.9.2.4/ggml/CMakeLists.txt) include GGML backend options such as HIP and SYCL. Neither checked release includes a Linux HIP or SYCL package.

Before adding a package, check that it contains the expected server, verify its license and hashes, inspect bundled libraries and required drivers, and test model loading and inference on the target hardware. Native HIP and SYCL engines need their own compatibility rules. The current Strata checks use its specific AMD targets and Intel Arc support.
