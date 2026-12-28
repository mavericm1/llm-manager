# Engines, formats & linkage classes

For protocol support by engine version, see the [native API compatibility matrix](engine-native-matrix.md). Use the [request examples](native-apis.md) to check the selected catalog entry. A compatible model format alone cannot establish support for a protocol, tool calls or reasoning.

| Engine / variant | Formats | Linkage class | Runtime requirement | Portability |
| --- | --- | --- | --- | --- |
| `llama.cpp/cpu-generic` | GGUF | `fully-static` (musl, Nix `pkgsStatic`) | none | any x86_64 Linux |
| `llama.cpp/cpu-avx2` | GGUF | `fully-static` (musl) | AVX2-class CPU (resolver filters on `cpu_features`) | any x86_64 Linux |
| `llama.cpp/cuda12` | GGUF | `driver-dependent` (CUDA 12.8.1 statically linked, glibc ≥ 2.35, standard loader) | NVIDIA driver (`libcuda.so.1`) — **no** CUDA toolkit | Ubuntu 22.04-class distros |
| `llama.cpp/vulkan` | GGUF | `driver-dependent` (source build, glibc ≥ 2.35) | Vulkan loader + driver (`libvulkan.so.1`, API ≥ 1.2) | Ubuntu 22.04-class distros |
| `llama.cpp/cuda12-nixos-local` | GGUF | [NixOS-local re-staging](nixos.md#local-cuda-build-on-nixos) of `cuda12` (interpreter rewritten by `scripts/stage-nixos-cuda-local.sh`) | NVIDIA driver on NixOS | bare NixOS only (not a portable release) |
| `llama.cpp/prebuilt-sycl-fp16`, `prebuilt-sycl-fp32` | GGUF | `prebuilt-upstream` | Intel Level Zero, oneAPI 2026.2, OpenSSL 3 | Linux x86_64, glibc ≥ 2.39 |
| `llama.cpp/rocm` | GGUF | `driver-dependent` | ROCm 6.4.4, RDNA 3/3.5/4 targets listed in the recipe | Linux x86_64, glibc ≥ 2.35 |
| `prism-llama.cpp/prebuilt-sycl-fp16-b12389`, `prebuilt-sycl-fp32-b12389` | GGUF | `prebuilt-upstream` | Intel Level Zero and oneAPI 2025.3.3 | Linux x86_64, glibc ≥ 2.39 |
| `prism-llama.cpp/prebuilt-rocm-b12389` | GGUF | `prebuilt-upstream` | ROCm 7.2 and OpenSSL 3 | Linux x86_64, glibc ≥ 2.39 |
| `prism-llama.cpp/prebuilt-cuda124-b12389`, `prebuilt-cuda128-b12389`, `prebuilt-cuda133-b12389` | GGUF | `prebuilt-upstream` | Host CUDA 12.4, 12.8 or 13.3 runtime, cuBLAS, cuBLASLt and OpenSSL 3 | Linux x86_64, glibc ≥ 2.35 |
| `stable-diffusion.cpp/prebuilt-cpu`, `prebuilt-vulkan`, `prebuilt-metal` | GGUF, safetensors | `prebuilt-upstream` (`sd-server`, `/v1/images/*`) | none (CPU) / Vulkan loader (`libvulkan.so.1`) / Apple Silicon Metal | Linux x86_64 (glibc ≥ 2.38), Apple Silicon macOS |
| `stable-diffusion.cpp/prebuilt-rocm-master-1288` | GGUF, safetensors | `prebuilt-upstream` (`sd-server`, `/v1/images/*`) | ROCm 10.1.0 including hipBLASLt | Linux x86_64, glibc ≥ 2.39 |
| `mistral.rs/prebuilt-cuda132-sm*`, `prebuilt-cuda133-sm90` | GGUF, safetensors | `prebuilt-upstream` | Driver ≥ 580.65.06, CUDA 13.2 for SM 80/86/89/100/120 or 13.3 for SM 90 | Linux x86_64, glibc ≥ 2.35 |
| `vllm/prebuilt-cpu`, `prebuilt-cpu-arm64` | safetensors | `managed-python` | AVX2 on x86_64 | Linux x86_64 or AArch64, glibc ≥ 2.39 |
| `vllm/prebuilt-cuda13`, `prebuilt-cuda13-arm64` | safetensors | `managed-python` | NVIDIA driver ≥ 580.65.06, one CUDA GPU, C compiler | Linux x86_64 or AArch64, glibc ≥ 2.35 |
| `vllm/prebuilt-rocm` | safetensors | `managed-python` | AMD ROCm 10.1, see recipe for supported gfx targets | Linux x86_64, glibc ≥ 2.35 |
| `vllm/prebuilt-xpu` | safetensors | `managed-python` | Intel XPU, SYCL and Level Zero | Linux x86_64, glibc ≥ 2.35 |
| `vllm/prebuilt-metal`, `prebuilt-cpu-macos` | safetensors | `managed-python` | Apple Silicon | macOS 15 or later |
| `seppia/prebuilt-cuda12`, `prebuilt-cuda13` | GGUF, safetensors | `prebuilt-upstream` | NVIDIA driver + CUDA 12.8 (SM 86, 89, 120) or CUDA 13.4 (driver ≥ 580.65.06) | Linux x86_64, glibc ≥ 2.35 |
| `ik_llama.cpp/vulkan`, `cuda12`, `rocm` | GGUF | Experimental `driver-dependent` source builds | AVX2, F16C, FMA and a matching GPU runtime | Linux x86_64, glibc ≥ 2.35 |
| `ik_llama.cpp/cpu-avx2` | GGUF | `fully-static` (musl) | AVX2-class CPU | any x86_64 Linux |
| `mistral.rs/cpu-generic` | safetensors + GGUF | `fully-static` (musl, Rust `crt-static`) | none | any x86_64 Linux |
| `llama.cpp/prebuilt-cpu` | GGUF | `prebuilt-upstream` (official release, glibc ≥ 2.35) | none | any x86_64 Linux (Ubuntu 22.04-class) |
| `llama.cpp/prebuilt-vulkan` | GGUF | `prebuilt-upstream` (official release) | Vulkan loader + driver (`libvulkan.so.1`) | any x86_64 Linux with a Vulkan ICD |
| `llama.cpp/prebuilt-cuda12` | GGUF | `prebuilt-upstream` (official release + cudart companion, glibc ≥ 2.38) | NVIDIA driver (`libcuda.so.1`) — **no** CUDA toolkit | Ubuntu 24.04-class distros |
| `llama.cpp/prebuilt-metal` | GGUF | `prebuilt-upstream` (official macOS ARM64 Mach-O bundle + `@rpath` dylibs) | Apple Silicon Metal GPU (macOS system frameworks only — no Python) | Apple Silicon macOS (`darwin/aarch64`) |
| `mistral.rs/prebuilt-cpu` | safetensors + GGUF | `prebuilt-upstream` (official release, glibc ≥ 2.35) | none | any x86_64 Linux |
| `mistral.rs/prebuilt-cuda128-sm86` | safetensors + GGUF | `prebuilt-upstream` (official release, CUDA 12.8 / SM 86) | NVIDIA driver (`libcuda.so.1`), SM 86 GPU | Ubuntu 22.04-class distros |
| `llamAmpere/prebuilt-cuda12-sm86` | GGUF | `prebuilt-upstream` (official llamAmpere release, CUDA 12.4 / SM 86-only SASS, glibc ≥ 2.35) | NVIDIA driver (`libcuda.so.1`) — **no** CUDA toolkit; RTX 30-series (Ampere) GPU | Ubuntu 22.04-class distros |
| `llama.cpp/prebuilt-cpu-aarch64` | GGUF | `prebuilt-upstream` (official release, glibc ≥ 2.38) | none | any Linux ARM64 (Ubuntu 24.04-class) |
| `llama.cpp/prebuilt-vulkan-aarch64` | GGUF | `prebuilt-upstream` (official release) | Vulkan loader + driver (`libvulkan.so.1`) | Linux ARM64 with a Vulkan ICD |
| `llama.cpp/prebuilt-cuda13` | GGUF | `prebuilt-upstream` (official CUDA 13.5 release + cudart companion, glibc ≥ 2.38) | NVIDIA driver ≥ 580.65.06 (`libcuda.so.1`) — **no** CUDA toolkit | Ubuntu 24.04-class distros |
| `llama.cpp/prebuilt-cuda13-aarch64` | GGUF | `prebuilt-upstream` (official CUDA 13.5 release + cudart companion, glibc ≥ 2.38) | NVIDIA driver ≥ 580.65.06 (`libcuda.so.1`) — **no** CUDA toolkit | Ubuntu 24.04-class distros (ARM64) |
| `mistral.rs/prebuilt-metal` | safetensors + GGUF | `prebuilt-upstream` (official macOS ARM64 binary) | Apple Silicon Metal GPU (macOS system frameworks only) | Apple Silicon macOS (`darwin/aarch64`) |
| `mistral.rs/prebuilt-cpu-aarch64` | safetensors + GGUF | `prebuilt-upstream` (official release, glibc ≥ 2.35) | none | any Linux ARM64 |
| `mistral.rs/prebuilt-cuda128-sm80` … `sm120` | safetensors + GGUF | `prebuilt-upstream` (official release, CUDA 12.8, one asset per SM: 80 / 89 / 90 / 100 / 120) | NVIDIA driver (`libcuda.so.1`), matching-generation GPU | Ubuntu 22.04-class distros |
| `mistral.rs/prebuilt-cuda129-sm121-aarch64` | safetensors + GGUF | `prebuilt-upstream` (official release, CUDA 12.9 / SM 121) | NVIDIA driver (`libcuda.so.1`), SM 121 GPU (DGX Spark / GB10) | Ubuntu 22.04-class distros (ARM64) |
| `prism-llama.cpp/prebuilt-cpu` (+ `-aarch64`), `prebuilt-vulkan` (+ `-aarch64`), `prebuilt-metal` | GGUF | `prebuilt-upstream` (official prism-llama.cpp release; x64 glibc ≥ 2.35, Linux ARM64 glibc ≥ 2.38) | none (CPU) / Vulkan loader / Apple Silicon Metal | x86_64 + ARM64 Linux, Apple Silicon macOS |
| `llama-cpp-turboquant/prebuilt-cpu`, `prebuilt-vulkan` | GGUF | `prebuilt-upstream` (official TurboQuant release, glibc ≥ 2.35) | none (CPU) / Vulkan loader + driver | any x86_64 Linux |

Each packaged engine has a pinned recipe
(Recipe Schema v1, [`docs/contracts/recipe-schema.md`](contracts/recipe-schema.md))
and Linux packages must pass the `verify-elf` linkage gate
before publication. The gate enforces one
of three linkage classes — `fully-static`, `driver-dependent` and
`prebuilt-upstream` (the official-upstream-release class added by the
Option-1 amendment: a bundled `.so` tree resolved inside the immutable
package root plus an allowlisted host base).

## GPU memory for llamAmpere vision

On `llamAmpere/prebuilt-cuda12-sm86` version `v0.9.3.2-r1`, the engine can
keep a vision projector on the GPU with only 512 MiB free. This can leave
too little space to process the prompt, even when text worked before the
first image.

For this managed build, llmmgr sets `LLAMA_VISION_DYNAMIC_CACHE=0`
when a model has a projector. The engine can still encode on the GPU
and releases the projector after each image. Raising the free memory
threshold alone leaves a [lower threshold between images in a single
prompt](https://github.com/JakeATX/llamAmpere/blob/de00bc7d9717437a80b850c9714fe3659a1e0a1f/tools/server/server-context.cpp#L4054-L4063).

Reloading the projector can make subsequent images slower. On a GPU with
enough spare memory, add `--mmproj-dynamic` to the profile's `extra_args`
to use the engine's own cache policy. Explicit settings that disable
dynamic mode or projector offload also take precedence.

## vLLM

Use a local Hugging Face safetensors directory with model configuration, tokenizer and weights. Chat also requires a chat template. Choose a model that fits in the selected device’s memory and works without remote Python code. Run `llmmgr engine recipes --no-sync` for the embedded catalog. The example uses CUDA. Substitute the variant for your platform from the table above.

```sh
llmmgr engine install-prebuilt vllm/prebuilt-cuda13 --activate
llmmgr import ./my-snapshot --copy --alias mymodel
llmmgr run mymodel --engine vllm --ctx 4096 --explain
```

Stop the foreground process with Ctrl+C before using the same GPU through the router.

```sh
llmmgr catalog add mychat mymodel --engine-policy vllm --ctx 4096
llmmgr serve
```

After registry publication, `llmmgr engine install vllm/prebuilt-cuda13` installs the signed version. The direct command above uses the exact recipe and lock embedded in the manager. Both paths verify uv, CPython and the wheel hashes. Neither requires a system Python or uv. Initial installation requires a network connection. Offline bundles cannot include these runtimes.

The short names select the current stable release. To select a retained version, use its full variant name, for example `llmmgr engine install-prebuilt vllm/prebuilt-metal-v0.34.0`.

vLLM 0.35.0 uses private CPython 3.12.16 except on ROCm, which uses 3.14.11. The retained 0.34.0 ROCm build uses CPython 3.12.16 and ROCm 10.0. Use a manager newer than 0.5.5 for that build. The AMD SDK Python module is extracted directly from its verified source archive. Metal pairs the macOS CPU wheel with the matching vLLM-Metal plugin and uses released MLX wheels in place of upstream Git pins. Validate your model on the target device before deployment.

Allow about 9 GiB for CUDA plus cache and model files. ROCm includes multiple device libraries and can require considerably more space. On NixOS, check the [prebuilt engine requirements](nixos.md#prebuilt-engines) before installing. Triton uses a C compiler at runtime.

The adapter serves offline on loopback. CUDA, ROCm and Intel XPU use one GPU, defaulting to device 0. The router reserves that device exclusively. Apple Silicon Metal uses unified memory and CPU runs use host RAM. The adapter excludes partial offload, tensor splitting, GGUF, embeddings and vision. Automatic engine selection skips vLLM.

## Prebuilt-first policy: upstream release recipes now ship

The project policy is **prebuilt-first**: when upstream ships release binaries
that pass our exact linkage/runtime gates, we verify and use them directly
(`mode = "prebuilt"`) instead of recompiling. The `prebuilt-upstream` linkage class accepts
reviewed bundles of shared libraries. The embedded catalog includes these
prebuilt recipes.

- `llama.cpp/prebuilt-cpu`, `prebuilt-vulkan`, `prebuilt-cuda12`,
  `prebuilt-metal`, `prebuilt-sycl-fp16`, `prebuilt-sycl-fp32`, plus the
  Tier-1 additions `prebuilt-cpu-aarch64`, `prebuilt-vulkan-aarch64`,
  `prebuilt-cuda13` and `prebuilt-cuda13-aarch64` (CUDA 13.5, driver floor
  580.65.06); `mistral.rs/prebuilt-cpu`, `prebuilt-metal`,
  `prebuilt-cpu-aarch64`, CUDA 12.8/12.9/13.2/13.3 SM fan-outs
  (`prebuilt-cuda128-sm80..sm120`, `prebuilt-cuda129-sm121-aarch64`,
  `prebuilt-cuda132-sm80..sm120`, `prebuilt-cuda133-sm90`);
  `llamAmpere/prebuilt-cuda12-sm86` (RTX 30-series / Ampere SM 86);
  `prism-llama.cpp` (CPU / Vulkan / Metal / CUDA / ROCm / SYCL);
  `llama-cpp-turboquant` (CPU / Vulkan); `seppia` (CUDA 12 / CUDA 13); and
  `stable-diffusion.cpp` (`sd-server`, CPU / Vulkan / Metal / ROCm for
  image generation and editing)
  — install with `llmmgr engine install-prebuilt <recipe.toml>` or
  the embedded-catalog short name `llmmgr engine install-prebuilt
  llama.cpp/prebuilt-cpu --activate` (see below).

Run `llmmgr engine recipes --mode prebuilt` to see the versions embedded in
your binary. If a registry refresh adds a version suffix to an installed
archive, its local name, active status and pin stay with the original
install. You can select the same archive by either name while it remains
in the registry. Both names respect the pin.

See [prebuilt package checks](evidence/engine-qualification.md#prebuilt-packages)
for tested versions, NixOS library resolution and runtime limits.
The from-source recipes remain the fallback and stay pinned (llama.cpp
`b13449`, ik_llama.cpp `main-d3d432da`, mistral.rs `v0.9.5`).
`llama.cpp/cuda12` **from-source** publication remains **HOLD** pending NVIDIA
EULA Attachment A review
([`docs/licensing/publish-status.json`](licensing/publish-status.json)) —
that HOLD binds artifacts llm-manager builds and stages itself. The
`prebuilt-cuda12` recipe instead consumes the official upstream asset
directly (no re-hosting, no redistribution by llm-manager); its upstream
license and bundled CUDA libraries are the licensor's/upstream's
redistribution questions ([0F scope
clarification](licensing/redistribution-review.md)).

- **Drift watch:** [`scripts/check-upstream-releases.sh`](../scripts/check-upstream-releases.sh)
  compares every recipe family's pinned tag/commit (and prebuilt asset pins)
  against the latest upstream GitHub releases — `--json` for machines,
  `--exit-code` for CI/cron drift gates (0 up-to-date, 2 update available,
  1 error).
- **Automated bump:** [`scripts/update-prebuilt-recipe.sh`](../scripts/update-prebuilt-recipe.sh)
  updates a `mode = "prebuilt"` family in place to the newest verified
  upstream release: it downloads and SHA-256-verifies every pinned asset
  (companions included), recomputes `executable_path`/`executable_sha256`,
  re-validates every recipe through the frozen schema validator before any
  write, and rewrites the TOML surgically (comments/formatting preserved) —
  `--dry-run` prints the exact planned diff, `--verify-elf` additionally
  gates every variant through `verify-elf` on the extracted package tree.

## Embedded recipe catalog: the zero-checkout single-binary UX

The recipe catalog is **embedded in the binary** (`//go:embed
recipes/*/*.toml`, single source of truth — zero duplicated recipe
files). The one `llmmgr` binary therefore carries all shipped recipes and the
short-name UX works from ANY working directory on Linux (`x86_64`/`aarch64`)
and Apple Silicon macOS (`darwin/aarch64`) with **no repository checkout at
all**:

```sh
# See the whole catalog with a per-recipe verdict for THIS machine
# (OS/arch, CPU features, glibc, NVIDIA CUDA, Vulkan, Intel SYCL, AMD ROCm, Metal):
llmmgr engine recipes
llmmgr engine recipes --mode prebuilt     # only the installable prebuilt recipes

# Install by short name — no .toml path, no network fetch of recipes:
llmmgr engine install-prebuilt llama.cpp/prebuilt-cpu --activate
llmmgr engine install-prebuilt mistral.rs/prebuilt-cpu --activate
```

`llmmgr engine recipes` probes the host and prints `RECIPE / MODE /
BACKEND / LINKAGE / VERSION / HOST COMPAT` (`yes` or `no: <concise
reason>`) so you see at a glance which recipes fit this machine; unless
`--no-sync` is given it also upserts the full catalog into
`knownRecipes.json` (`~/.local/state/llm-manager/`) so it stays populated
and inspectable. `--json` is the machine-readable surface; `--recipes-dir
<dir>` discovers a local recipe directory instead of the embedded catalog.

`llmmgr engine install-prebuilt <name>/<variant>` resolves the short name
against the embedded catalog (or `--recipes-dir`), syncs
`knownRecipes.json`, and installs through the exact same verified
prebuilt path (pinned SHA-256, safe extraction, NixOS compatibility
patch); a `mode = "build"` short name is refused with a pointer to
`llmmgr engine build`. The historical `<recipe.toml>` file form keeps
working verbatim (100% backward compatible).

## Cold-start auto-install: one command from a zero host to a running engine

`llmmgr run` (and `llmmgr bench`) bootstrap an engine with **one command** on
a completely cold host — no checkout, no registry, no manual `engine install`.
When resolution finds **no installed engine** and **no signed-registry
candidates**, the manager selects the best matching `mode = "prebuilt"` recipe
from the catalog embedded in the binary, verifies and installs it through the
exact same verified path as `llmmgr engine install-prebuilt`, and resolves the
resulting executable:

```sh
# Run from the repository root. The fixture is a small test model.
llmmgr import testdata/models/stories260K-f32.gguf --copy --alias tiny
llmmgr run tiny --explain
```

The selection is strictly gated and never overrides your trust decisions:

- **Only `run`/`bench` acquire.** `llmmgr serve` resolves with
  `AllowAcquire=false`, so the router **never** downloads — unprovisioned
  catalog entries answer 503 instead.
- **The signed registry and installed engines keep precedence.** The embedded
  catalog is the **last resort**: a host with registry candidates or any
  installed engine never auto-installs.
- **Revocations and pins are never bypassed.** If the resolver rejected a
  candidate because its digest is revoked or its variant is pinned, the
  auto-install refuses to work around it.
- **Explicit filters restrict strictly.** `--engine`, `--variant` and
  `--backend` narrow the selection; a non-matching recipe is rejected, never
  silently replaced by a different engine.
- **The model format must be supported** by the recipe (a safetensors model
  skips GGUF-only engines), and `--gpu-layers 0` restricts selection to CPU
  backends while a non-zero `--gpu-layers` requires a GPU (cuda/vulkan/metal/sycl/rocm)
  backend.

`--explain` prints the full cold-start report: the hardware evidence the
decision was made from, every rejected recipe with its concrete reason, and
the selected `<name>/<variant> <version>`.

## External engines (user-managed)

When you want to run a local HTTP inference server that is not shipped in the
managed registry or embedded recipe catalog — such as a locally compiled
`llama.cpp` or `ik_llama.cpp` fork, a self-managed `vLLM` or `SGLang` Python
virtual environment, or a custom `mistral.rs` build — define it in
`$XDG_CONFIG_HOME/llm-manager/external-engines.toml` and select it explicitly
with `external:<name>` (for example `--engine external:my-llama` or
`--engine-policy external:my-llama`).

- **Distinct from managed engines:** External definitions use `origin = "external"`
  and `linkage = "external"`. They are never signed, checksum-pinned against the
  registry, or checked by `verify-elf`, and they are **never auto-selected**
  under `--engine auto`.
- `--engine-bin <path>` selects a binary for one invocation. It uses the
  `sd-server` or `seppia` adapter for executables with those names and
  otherwise assumes `llama-server` flags. A catalog policy cannot store this
  override. `external-engines.toml` provides
  declarative `args`, `optional_args`, sanitized `environment`, `health` checks,
  operator-declared `capabilities`, and `resources` across `run`, `catalog`,
  `serve`, `bench`, `optimize`, and the TUI.

See the [External Inference Engines guide](external-engines.md) for the full
schema v1 reference, placeholders, security boundaries, and example
configurations.
