# Hardware selection

Start with `llmmgr engine recipes --no-sync` to check compatibility without updating the recipe inventory. Then use `llmmgr quants hf:org/repo` for advisory fit estimates. Allow extra memory for the context window, KV cache and concurrent requests.

| Host | What to check |
| --- | --- |
| Linux CPU | Match the host architecture, instruction set and glibc minimum. Use `--backend cpu --gpu-layers 0` for a CPU run. |
| NVIDIA CUDA | Check driver version, GPU compute capability and available VRAM. A recipe for one SM may exclude another. |
| Intel SYCL | Linux x86_64 requires a Level Zero GPU visible in `sycl-ls`. Native builds require host oneAPI libraries (Prism uses 2025.3.3 and llama.cpp uses 2026.2); `vllm/prebuilt-xpu` bundles pinned oneAPI wheels inside its private Python runtime. |
| AMD ROCm/HIP | Linux x86_64 requires `/dev/kfd` and a supported `gfx` device reported by `rocminfo`. Native builds also require matching host HIP and BLAS libraries; `vllm/prebuilt-rocm` bundles pinned ROCm SDK wheels inside its private Python runtime. Use `--backend rocm` or its alias `--backend hip`. |
| Vulkan | Confirm that the loader and vendor driver are installed. Containers also need device access. |
| Apple Silicon | Select a native ARM64 Metal variant and leave unified memory available for macOS. |

Vulkan detection runs `vulkaninfo --summary` with an eight-second default deadline. Several programs probing the driver at once can slow enumeration. If the check times out, run the command in the same environment as the router and reload the catalog after the driver responds. If the tool is missing, install `vulkan-tools` and make sure the router can find it on `PATH`. See [NixOS GPU checks](nixos.md#gpu-checks) for the flake wrapper.

An inconclusive probe keeps Vulkan engines unavailable until a successful check. Reloading the router catalog retries a failed probe immediately, even within the ten-second hardware cache lifetime.

The Intel and AMD probes report device identity. Memory fit stays uncertain when free GPU memory is unavailable. Check `llmmgr engine recipes --no-sync` for missing libraries. On conventional Linux distributions, register the libraries with the system loader. Engine subprocesses clear `LD_LIBRARY_PATH`. See [NixOS engine installation](nixos.md#prebuilt-engines) for systems that use store libraries.

For a GGUF already in your catalog, substitute its ID for `mymodel` and choose the matching command.

```sh
llmmgr run mymodel --engine llama.cpp --backend sycl --explain
llmmgr run mymodel --engine prism-llama.cpp --backend rocm --explain
```

Use `llmmgr run <ref> --explain` to see candidate rejections. This starts the workload and can acquire missing assets. The TUI explanation preview can evaluate an already local model without installing an engine.

If a compatible model exhausts memory, first reduce `--ctx`, then try fewer GPU layers on engines that support partial offload, or choose a smaller quantization. Compare actual throughput with `llmmgr bench`. See the [engine matrix](engines.md) and [container instructions](docker.md).
