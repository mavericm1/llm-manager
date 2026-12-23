# Hardware selection

Start with `llmmgr engine recipes --no-sync` to check compatibility without updating the recipe inventory. Then use `llmmgr quants hf:org/repo` for advisory fit estimates. Allow extra memory for the context window, KV cache and concurrent requests.

| Host | What to check |
| --- | --- |
| Linux CPU | Match the host architecture, instruction set and glibc minimum. Use `--backend cpu --gpu-layers 0` for a CPU run. |
| NVIDIA CUDA | Check driver version, GPU compute capability and available VRAM. A recipe for one SM may exclude another. |
| Vulkan | Confirm that the loader and vendor driver are installed. Containers also need device access. |
| Apple Silicon | Select a native ARM64 Metal variant and leave unified memory available for macOS. |

Use `llmmgr run <ref> --explain` to see candidate rejections. This starts the workload and can acquire missing assets. The TUI explanation preview can evaluate an already local model without installing an engine.

If a compatible model exhausts memory, first reduce `--ctx`, then try fewer GPU layers on engines that support partial offload, or choose a smaller quantization. Compare actual throughput with `llmmgr bench`. See the [engine matrix](engines.md) and [container instructions](docker.md).
