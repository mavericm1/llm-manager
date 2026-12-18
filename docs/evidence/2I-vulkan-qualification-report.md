# 2I — Vulkan backend recipe, portable build, missing-loader proof & real Intel Arc B390 GPU qualification

Date: 2026-12-18. Workstream 2I (ARCHITECTURE.md §11 task 2I, §5 "Backend
rules" GPU). Branch `main`, base commit `51faa5e`.

Deliverables (this workstream):

1. `build/toolchains/vulkan-ubuntu2204.Dockerfile` — digest-pinned Ubuntu
   22.04 Vulkan builder container (old-glibc baseline, glibc 2.35).
2. `recipes/llama.cpp/vulkan.toml` — validated portable Vulkan recipe
   (schema v1, `linkage = "driver-dependent"`, `backend = "vulkan"`).
3. End-to-end portable `llama-server` build (network-free container
   compile) + `verify-elf` gate PASS + missing-loader proof.
4. `scripts/stage-nixos-vulkan-local.sh` — NixOS Vulkan staging helper
   (shellcheck-clean), mirroring `stage-nixos-cuda-local.sh`.
5. Real Intel Arc B390 GPU qualification on remote host `mavlap-x7`
   (engine ingest, auto-selection, serving, benchmarks).

Frozen inputs untouched: `ARCHITECTURE.md` / `AGENTGUIDE.md` (mode 444,
SHA-256 pinned in `flake.nix`), `flake.nix`, `go.mod`,
`docs/licensing/publish-status.json`. Vulkan **publication** stays gated on
the separate 0F redistribution review; 2I only qualifies the artifact.

Upstream source pinned throughout: llama.cpp **b13449** @
`0e66caddc718cfabf35b7c04c4097a8cfa26eb4e` (detached HEAD, clean tree).

---

## 1. Host facts

### Build host (`gibson`, NixOS)

- NixOS, glibc 2.44-79
  (loader `/nix/store/fnbham638axrrfpkmkhrmkhs50d76cyh-glibc-2.44-79/lib/ld-linux-x86-64.so.2`),
  Docker available, no local Vulkan loader / GPU qualification hardware.

### Qualification host (`mavlap-x7`, NixOS, kernel 7.3.8)

- Intel Core Ultra X7 358H (16c/16t), glibc 2.44-57, hardware fingerprint
  `877c2ab0b590…` (as recorded in `mavlap-x7-intel-358h-proof.md`).
- Intel Arc B390 (PTL) discrete-looking **integrated** GPU at PCI
  `0000:00:02.0` (`vulkaninfo`: `vendorID 0x8086`, `deviceID 0xb082`,
  `PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`, Mesa 26.3.2, Vulkan 1.4.363).
- Vulkan loader **not** at `/run/opengl-driver/lib/libvulkan.so.1` (that
  directory carries only the Mesa ICD driver libraries); the loader lives in
  the nixpkgs store at
  `/nix/store/1l0a4cq8ahhpgwx0byq2zcsi316mlzm1-vulkan-loader-1.4.363.0/lib/libvulkan.so.1`,
  and `vulkaninfo` is at
  `/nix/store/awmp4y0sjsb2n226cp6n862w9qasyr7z-vulkan-tools-1.4.363.0/bin/vulkaninfo`.
  This host layout drove two 2I findings (§7 bug, §3 header pinning).

All remote work was confined to `/tmp/llmmgr-vulkan-test` on `mavlap-x7`
(§8 cleanup verification).

---

## 2. Proof 1 — digest-pinned builder container

### Base image resolution (never invented)

```text
$ docker pull ubuntu:22.04
$ docker inspect --format='{{index .RepoDigests 0}}' ubuntu:22.04
ubuntu@sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f
# cross-checked against the Docker Hub API:
# https://hub.docker.com/v2/repositories/library/ubuntu/tags/22.04/
#   -> "digest": "sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f"
```

The Dockerfile pins this as `ARG VULKAN_BASE_IMAGE` (overridable, still
digest-pinned).

### Built image identity (pinned in the recipe)

```text
$ docker build -f build/toolchains/vulkan-ubuntu2204.Dockerfile \
    -t llm-manager-vulkan-builder:local build/toolchains/
…
$ docker inspect --format '{{.Id}}' llm-manager-vulkan-builder:local
sha256:6c3a742ebcc2f52574df3c7a79aa7a0066b5bcf0fb29522edb6e0428127a6f1b
```

`recipes/llama.cpp/vulkan.toml` pins
`build.image = "llm-manager-vulkan-builder@sha256:6c3a742e…"` (full digest
in the recipe; frozen schema v1).

### Toolchain identity recorded at image-build time (verbatim)

```text
cmake version 3.22.1
1.10.1
gcc (Ubuntu 11.4.0-1ubuntu1~22.04.5) 11.4.0
git version 2.34.1
patchelf 0.14.3
ldd (Ubuntu GLIBC 2.35-0ubuntu3.19) 2.35
/usr/include/vulkan/vulkan_core.h:#define VK_HEADER_VERSION 204
/usr/local/include/vulkan/vulkan_core.h:#define VK_HEADER_VERSION 363
```

### Three 2I findings baked into the Dockerfile

1. **No `glslc` anywhere.** A grep of the ENTIRE pinned tree
   (`0e66cadd…`) for `glslc` returns **zero** references. GLSL→SPIR-V happens
   at **runtime**: shader sources are embedded as strings
   (`cmake/embed-shader-sources.cmake` + `vulkan-shaders-gen`) and compiled
   by Shaderc linked **statically** (`libshaderc_combined.a`;
   `GGML_VULKAN_SHADERC_SHARED` defaults OFF and `GGML_STATIC` forbids the
   shared variant). Installing `glslc` would add an unused moving input; no
   `libshaderc.so` can ever appear in `DT_NEEDED`. This deviates from the
   task statement's assumption and is documented in the Dockerfile header.

2. **`FETCHCONTENT_SOURCE_DIR_*` does NOT reach the nested Shaderc
   ExternalProject.** Verified empirically on CMake 3.22.1: the
   short-circuit works for a direct `FetchContent_Declare` (sets
   `<name>_SOURCE_DIR`, no download, no subbuild — even for hyphenated
   names), but llama.cpp's shaderc dependencies are fetched inside a nested
   `ExternalProject` build that receives only the variables listed in
   `ggml/src/ggml-vulkan/cmake/shaderc.cmake`'s propagated settings list.
   The working mechanism is upstream's documented escape hatch
   `-DGGML_VULKAN_SHADERC_SOURCE_DIR=/opt/vk-shaderc/shaderc` (present in
   that settings list), which switches the nested
   `cmake/shaderc/CMakeLists.txt` to its local-checkout branch. The image
   bakes the four archives from
   `ggml/src/ggml-vulkan/cmake/shaderc/sources.json` at the pinned commit —
   exact upstream URLs + SHA-256, verified at image-build time (any mismatch
   fails the build):

   | Dependency | Pinned commit | SHA-256 |
   | --- | --- | --- |
   | shaderc | `b64fd42c4a2a9d501c47aca5d3571f7673a5e9cc` | `b0f73c2f50df5f24e78fae6d04f1e95131c65ea3ea13fd8998a317a5d632a51f` |
   | glslang | `e1b562a8bed273a02f30b59b66a5d499793cede5` | `907174a24713c6202c146f164bf81783f1fbc79c8cb821a30f18f159eb980312` |
   | SPIRV-Tools | `ef96ed763b43b59b33b31b362f09a02b729fa1c9` | `82c62146083fd558735a3171cf97cfc47903ca7d368482e87f94bd44883c0f00` |
   | SPIRV-Headers | `04fd3caa1e8267e4d95c806cad901181728e1006` | `392f4801409aad9c4f1b77745f179952fd6264e4c8bd0fc1bc45dfa6807bf6d0` |

   Layout: `/opt/vk-shaderc/shaderc/` +
   `/opt/vk-shaderc/shaderc/third_party/{glslang,spirv-tools,spirv-headers}`
   (shaderc requires glslang ≥ 16.6.0 and checks those three
   `CMakeLists.txt` files exist).

3. **Ubuntu 22.04's Vulkan headers are too old for b13449.**
   `libvulkan-dev` 1.3.204 ships Vulkan-Hpp whose
   `PhysicalDevice::getProperties2` returns void and lacks
   `vk::DriverId::eMesaDozen`; b13449 needs both unconditionally (plus
   `VK_HEADER_VERSION >= 301` guards in `ggml-vulkan-types.h`). Fix: pin
   **Vulkan-Headers 1.4.363.0** (the release matching the qualification
   host's vulkan-loader 1.4.363.0) by its exact immutable commit
   `6802bb4733b63ed5efd3adb308a6c885ef180ea1` (lightweight tag — the tag SHA
   *is* the commit SHA; include tree verified identical to the tag
   tarball) with tarball SHA-256
   `9044fbb356160e43201dc2094acb44c8a906722a63a35f48fc0f051579db9bb6`,
   installed into `/usr/local/include` (searched before `/usr/include`;
   `vulkan/` **and** `vk_video/` trees). The loader **stub**
   (`/usr/lib/x86_64-linux-gnu/libvulkan.so`, SONAME `libvulkan.so.1`) stays
   the system one — that is the allowed driver boundary (ARCHITECTURE.md
   §5): the artifact's `DT_NEEDED libvulkan.so.1` resolves against the
   host's loader at runtime. Header/loader ABI coupling is safe: loader
   entry points are queried at runtime; headers only declare them.
   Verified inside the image:

   ```text
   $ g++ -std=gnu++17 t.cpp -lvulkan && ./t   # includes <vulkan/vulkan.hpp>
   VK_HEADER_VERSION=363
   ```

---

## 3. Proof 2 — recipe validation & network-free end-to-end build

Recipe validation (schema validator + `taplo`, both exit 0):

```text
$ nix develop --command python3 recipes/schema/v1/validate-recipe.py recipes/llama.cpp/vulkan.toml
VALIDATE-OK
$ nix develop --command taplo check recipes/llama.cpp/vulkan.toml   # OK
```

Key recipe values: `GGML_VULKAN=ON`, `GGML_STATIC=ON`,
`BUILD_SHARED_LIBS=OFF`, `GGML_BACKEND_DL=OFF`,
`GGML_NATIVE=OFF` + every ISA option explicitly OFF +
`GGML_OPENMP=OFF` (portable CPU baseline, `cpu_features = []`),
`LLAMA_OPENSSL=OFF`, `LLAMA_USE_PREBUILT_UI=OFF`,
`-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc`,
`-DGGML_VULKAN_SHADERC_SOURCE_DIR=/opt/vk-shaderc/shaderc`.

Build (compilation ran with `--network=none` inside the pinned image via
`build/drivers/cmake.sh`):

```text
$ nix develop --command ./scripts/build-engine.sh recipes/llama.cpp/vulkan.toml \
    --source-dir /tmp/opencode/llama.cpp-vulkan-b13449 --out-dir build/out
…
[212/220] Building CXX object ggml/src/ggml-vulkan/CMakeFiles/ggml-vulkan.dir/ggml-vulkan.cpp.o
[213/220] Linking CXX static library ggml/src/ggml-vulkan/libggml-vulkan.a
…
[220/220] Linking CXX executable bin/llama-server
build-engine: running verify-elf gate (class=driver-dependent)
verify-elf: PASS class=driver-dependent backend=vulkan arch=x86_64
  ELF:   ELF64 Advanced Micro Devices X86-64 executable
  DT_NEEDED entries: 4
  PT_INTERP: /lib64/ld-linux-x86-64.so.2
  max required GLIBC version: 2.34 (limit: 2.35)
build-engine: staged package published at:
  build/out/llama.cpp/vulkan/b13449-r1/
```

Staged package: `llama-server` (35,289,272 bytes,
sha256 `777a36bbd163ab6762dfad4b12a730bee8319e01b7f1234122b2cc681d358720`),
`manifest.unsigned.json`, `meta.json`, `licenses/` (LICENSE,
LICENSE-jsonhpp, LICENSE-shaderc). `meta.json` records
`container_digest = llm-manager-vulkan-builder@sha256:6c3a742e…`,
`recipe_sha256 = 074a66af…`, `flake_lock_digest = 74cfd17a…`,
`source_date_epoch = 0`.

---

## 4. Proof 3 — ELF portability gate (verbatim)

```text
$ nix develop --command verify-elf --class driver-dependent --backend vulkan \
    --glibc-max 2.35 --arch x86_64 build/out/llama.cpp/vulkan/b13449-r1/llama-server
verify-elf: PASS class=driver-dependent backend=vulkan arch=x86_64
  file:  build/out/llama.cpp/vulkan/b13449-r1/llama-server
  ELF:   ELF64 Advanced Micro Devices X86-64 executable
  DT_NEEDED entries: 4
  PT_INTERP: /lib64/ld-linux-x86-64.so.2
  max required GLIBC version: 2.34 (limit: 2.35)
```

`readelf -d` (complete dynamic dependency set — allowlist-clean):

```text
 0x0000000000000001 (NEEDED)             Shared library: [libvulkan.so.1]
 0x0000000000000001 (NEEDED)             Shared library: [libm.so.6]
 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]
 0x0000000000000001 (NEEDED)             Shared library: [ld-linux-x86-64.so.2]
```

`readelf -l`: `[Requesting program interpreter: /lib64/ld-linux-x86-64.so.2]`
(standard loader path, never `/nix/store`). No `libshaderc`/`libstdc++`/
`libgomp` in `DT_NEEDED` (statically linked or disabled by design).

Manifest (`manifest.unsigned.json`, verbatim):

```json
{
  "adapter": "llama-server",
  "adapter_version": 1,
  "arch": "x86_64",
  "backend": "vulkan",
  "commit": "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e",
  "cpu_features": [],
  "executable": "llama-server",
  "executable_sha256": "777a36bbd163ab6762dfad4b12a730bee8319e01b7f1234122b2cc681d358720",
  "executable_size": 35289272,
  "formats": ["gguf"],
  "glibc_min": "2.35",
  "license_files": ["LICENSE", "licenses/LICENSE-jsonhpp", "licenses/LICENSE-shaderc"],
  "linkage": "driver-dependent",
  "mode": "build",
  "name": "llama.cpp",
  "os": "linux",
  "recipe_revision": 1,
  "schema": 1,
  "upstream_version": "b13449",
  "variant": "vulkan",
  "vulkan": { "loader_discovery": "linked", "min_api_version": "1.2.0" }
}
```

`min_api_version = "1.2.0"`: ggml-vulkan enforces Vulkan 1.2 at runtime
(`ggml-vulkan.cpp`, `api_version < VK_API_VERSION_1_2` → "Vulkan 1.2
required"). `loader_discovery = "linked"`: truthful value — ggml-vulkan
links `Vulkan::Vulkan` directly (DT_NEEDED `libvulkan.so.1`); there is no
volk and no `dlopen` of the loader in the pinned tree (see §5 for the
honest consequence, and the deviation from ARCHITECTURE.md §5's volk
preference).

---

## 5. Proof 4 — missing-loader proof & size comparison

### Missing loader (bare `ubuntu:22.04`, no `libvulkan1` package)

```text
$ docker run --rm ubuntu:22.04 bash -c 'dpkg -l libvulkan1 2>&1 | tail -1; ls /lib/x86_64-linux-gnu/libvulkan.so.1 2>&1'
dpkg-query: no packages found matching libvulkan1
ls: cannot access '/lib/x86_64-linux-gnu/libvulkan.so.1': No such file or directory

$ docker run --rm -v "$PWD/build/out/llama.cpp/vulkan/b13449-r1:/p:ro" \
    ubuntu:22.04 /p/llama-server --version
/p/llama-server: error while loading shared libraries: libvulkan.so.1: cannot open shared object file: No such file or directory
exit code: 127
```

**Honest result vs ARCHITECTURE.md §5:** §5 prefers volk-style dynamic
discovery (graceful "backend unavailable"). llama.cpp b13449 does not
implement it — ggml-vulkan links the loader directly — so on a
loader-less host the dynamic linker refuses to start the binary with a
hard, clear error (exit 127) instead of a graceful fallback. The recipe
schema's `loader_discovery = "linked"` exists precisely to record this, and
the resolver gates `linked` artifacts on host loader presence
(`checkVulkanBackend`, `internal/engines/resolver/compat.go`).

### Contrast: loader present

```text
$ docker run --rm -v "$PWD/build/out/llama.cpp/vulkan/b13449-r1:/p:ro" \
    ubuntu:22.04 bash -c 'apt-get update -qq && apt-get install -y -qq libvulkan1 && /p/llama-server --version; echo exit=$?'
version: 1.2.0-dev (build 1, commit 0e66cad)
built with GNU 11.4.0 for Linux x86_64
exit=0
```

### Size vs the CUDA 12 build (same commit, same flags policy)

| Artifact | Raw | zstd |
| --- | --- | --- |
| `cuda12/b13449-r1/llama-server` | 1,089,339,456 B | 707,013,315 B |
| `vulkan/b13449-r1/llama-server` | 35,289,272 B | 12,328,133 B |

The Vulkan artifact is ~31× smaller raw / ~57× smaller compressed: the CUDA
build statically embeds the fatbin/cubins for every SM target, while the
Vulkan build embeds GLSL source strings and compiles them at runtime.

---

## 6. Proof 5 — NixOS Vulkan staging (`scripts/stage-nixos-vulkan-local.sh`)

New shellcheck-clean helper mirroring `stage-nixos-cuda-local.sh`, with one
Vulkan-specific addition: `--vulkan-loader-lib <dir>` appends an extra
RUNPATH directory for hosts whose `/run/opengl-driver/lib` does not carry
`libvulkan.so.1` (exactly the `mavlap-x7` layout — §1). Pipeline: validate
staged package + re-hash → discover the Nix glibc loader from the `PT_INTERP`
of a Nix-store binary on PATH (zero impure `nix eval`) → verify loader
locations (non-fatal warnings) → atomic copy +
`patchelf --set-interpreter "$NIX_LD" --set-rpath
"$NIX_GLIBC_LIB[:$VULKAN_LOADER_LIB]:/run/opengl-driver/lib"` → verify the
rewritten ELF (PT_INTERP/RUNPATH/DT_NEEDED allowlist; forbids
`libshaderc`/`libstdc++`/`libgomp`) → recompute digests and rewrite
`manifest.unsigned.json` (variant+digest+size only — the staged manifest is
parsed with `DisallowUnknownFields` downstream) and `meta.json`
(`nixos_local: true`, `portable_release_eligible: false`,
`source_portable_sha256`). The portable source package is never mutated.

```text
$ nix develop --command shellcheck scripts/stage-nixos-vulkan-local.sh   # clean
```

On `mavlap-x7` (staging tools via `nix-shell -p patchelf binutils jq` —
staging ONLY, never runtime):

```text
stage-nixos-vulkan-local: source executable verified: sha256 777a36bb…, size 35289272 bytes
stage-nixos-vulkan-local: Nix glibc loader: /nix/store/754mnxiiif3q5jm5qvczm0a0d50bp9zf-glibc-2.44-57/lib/ld-linux-x86-64.so.2
stage-nixos-vulkan-local: vulkan loader lib: /nix/store/1l0a4cq8ahhpgwx0byq2zcsi316mlzm1-vulkan-loader-1.4.363.0/lib/libvulkan.so.1 present
stage-nixos-vulkan-local: rewriting the ELF: interpreter -> …/glibc-2.44-57/lib/ld-linux-x86-64.so.2, RUNPATH -> …/glibc-2.44-57/lib:…/vulkan-loader-1.4.363.0/lib:/run/opengl-driver/lib
stage-nixos-vulkan-local: ELF verified: … 4 DT_NEEDED entries (allowlist clean)
stage-nixos-vulkan-local: re-staged executable: sha256 902372defc8c506e92067d07e0d2d3c37478be675a265e676a9e4482f53e49c6, size 35308688 bytes
```

Post-restage ELF on `mavlap-x7`: `PT_INTERP` = the host's glibc 2.44-57
loader; `RUNPATH` = glibc dir : vulkan-loader store lib :
`/run/opengl-driver/lib`; `DT_NEEDED` unchanged (4, allowlist-clean). The
portable original's sha256 on the build host was re-checked after staging
(`777a36bb…` unchanged).

Note: the gibson-built restaging (glibc 2.44-**79**) cannot run on
`mavlap-x7` (glibc 2.44-**57** has no such store path) — restaging is
host-specific by design, which is why it runs on the target host.

---

## 7. Proof 6 — real Intel Arc B390 qualification on `mavlap-x7`

### Host Vulkan stack (`vulkaninfo --summary`, verbatim excerpt)

```text
Devices:
GPU0:
	apiVersion         = 1.4.363
	driverVersion      = 26.3.2
	vendorID           = 0x8086
	deviceID           = 0xb082
	deviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
	deviceName         = Intel(R) Arc(tm) B390 (PTL)
	driverID           = DRIVER_ID_INTEL_OPEN_SOURCE_MESA
	driverName         = Intel open-source Mesa driver
	driverInfo         = Mesa 26.3.2
GPU1:
	… deviceName       = llvmpipe (LLVM 21.1.8, 256 bits)
	deviceType         = PHYSICAL_DEVICE_TYPE_CPU
```

### Engine ingest + model import (verbatim)

```text
$ llmmgr engine build --staged-dir out/llama.cpp/vulkan-nixos-local/b13449-r1 --activate
llmmgr: installed local build llama.cpp vulkan-nixos-local b13449-r1 (origin local-build, digest b779fbb94f70)
llmmgr:   active
$ llmmgr engine build --staged-dir staged/llama.cpp-cpu-avx2-portable/b13449-r1 --activate
llmmgr: installed local build llama.cpp cpu-avx2 b13449-r1 (origin local-build, digest 50c35dce0613)
llmmgr:   active
$ llmmgr import models/stories260K-f32.gguf --copy --alias tiny
llmmgr: imported GGUF local/stories260k-f32@sha256-270cb (copy mode, 1 member(s), digest 04857300a8e8)
```

`llmmgr engine list --json` → exactly 2 entries: `llama.cpp/vulkan-nixos-local`
(`"backend": "vulkan"`, `"linkage": "driver-dependent"`, digest
`b779fbb94f70…`) and `llama.cpp/cpu-avx2` (`"backend": "cpu"`,
`"linkage": "fully-static"`, digest `50c35dce0613…`), both
`"origin": "local-build"`, `"active": true`.

### Auto hardware detection & selection (with `vulkaninfo` on PATH)

`llmmgr run tiny --engine auto --explain --ctx 256` — hardware evidence
line (verbatim):

```text
  - vulkan: verified, 2 device(s): "Intel(R) Arc(tm) B390 (PTL)" (PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, API 1.4.363); "llvmpipe (LLVM 21.1.8, 256 bits)" (PHYSICAL_DEVICE_TYPE_CPU, API 1.4.363) (loader present: true)
```

Selected engine (verbatim):

```text
selected engine:
  name:            llama.cpp
  variant:         vulkan-nixos-local
  backend:         vulkan
  linkage:         driver-dependent
  digest:          b779fbb94f70fc645d9b3e7cf5ac7e00dcaa1d9fc8498a7b275c2a8980b28c1e
  executable sha:  902372defc8c506e92067d07e0d2d3c37478be675a265e676a9e4482f53e49c6
  fit:             uncertain
…
ranking reason:
  … Selected llama.cpp/vulkan-nixos-local@b779fbb94f70 over llama.cpp/cpu-avx2@50c35dce0613: llama.cpp/vulkan-nixos-local@b779fbb94f70 outranks llama.cpp/cpu-avx2 on backend order (vulkan scores 2 vs 1).
```

**vulkan > cpu auto-selection confirmed** (static preference order
cuda > vulkan > cpu, ARCHITECTURE.md §12). The `fit: uncertain` + advisory
VRAM notes are the documented behavior: `vulkaninfo --summary` does not
reliably report free VRAM (§8 advisory-only rule).

### Serving (llama-server on the Arc B390, all 200s)

```text
llmmgr: serving local/stories260k-f32@sha256-270cb
  endpoint: http://127.0.0.1:46153
  engine:   llama.cpp vulkan-nixos-local b13449-r1 (driver-dependent, local-build)
```

- `GET /health` → `200` `{"status":"ok"}`
- `GET /v1/models` → `200` (model listed; `n_vocab` 512, `n_params` 292800,
  `n_ctx` 256)
- `POST /v1/chat/completions` (non-streaming, `max_tokens: 8`) → `200`,
  `content: "Ticks on the sw"`, `usage.completion_tokens: 8`,
  `timings.predicted_per_second: 65.57` (first-request shader compilation
  included)
- `POST /v1/chat/completions` (`"stream": true`) → SSE chunks, final
  `timings.predicted_per_second: 1326.51`, ends `data: [DONE]`

### Layers actually on the GPU (direct run, `-lv 4`, verbatim)

```text
$ llama-server --list-devices
Available devices:
  Vulkan0: Intel(R) Arc(tm) B390 (PTL) (47829 MiB, 43046 MiB free)
```

```text
I cmn  common_param:   - Vulkan0 : Intel(R) Arc(tm) B390 (PTL) (47829 MiB, 43046 MiB free)
I llama_prepare_model_devices: using device Vulkan0 (Intel(R) Arc(tm) B390 (PTL)) (0000:00:02.0) - 43045 MiB free
I load_tensors: offloading output layer to GPU
I load_tensors: offloading 4 repeating layers to GPU
I load_tensors: offloaded 6/6 layers to GPU
I load_tensors:      Vulkan0 model buffer size =     0.99 MiB
I llama_kv_cache:    Vulkan0 KV buffer size =     0.16 MiB
I sched_reserve:    Vulkan0 compute buffer size =     0.83 MiB
```

**`Vulkan0` + `6/6` layers confirmed** — no silent CPU fallback: model,
KV-cache and compute buffers all live on the Intel Arc B390 (PCI
`0000:00:02.0`). Runtime GLSL→SPIR-V compilation via the statically linked
Shaderc demonstrably works on this host.

### Shutdown hygiene

```text
SIGTERM to llmmgr run → run-exit=0
llmmgr ps --json → []
pgrep -af llama-server → no llama-server processes
```

### Benchmark (verbatim JSON, `--runs 3`)

```text
$ llmmgr bench tiny --engine llama.cpp --variant vulkan-nixos-local \
    --prompt-tokens 32 --gen-tokens 32 --runs 3 --json
```

```json
{
  "schema": 1,
  "key": {
    "model_set_digest": "04857300a8e8d1a74ab5d580d4c271d7758cdf0c49e0cdd2f0e311cf60293c30",
    "engine_digest": "b779fbb94f70fc645d9b3e7cf5ac7e00dcaa1d9fc8498a7b275c2a8980b28c1e",
    "executable_sha256": "902372defc8c506e92067d07e0d2d3c37478be675a265e676a9e4482f53e49c6",
    "hardware_fingerprint": "ff83038d0a4892747b85fec1ec6a801e1b35ea9ae93c99118e2215ebe1204b54",
    "prompt_tokens": 32,
    "gen_tokens": 32,
    "method": "server-api"
  },
  "engine_name": "llama.cpp",
  "engine_variant": "vulkan-nixos-local",
  "engine_backend": "vulkan",
  "runs": 3,
  "metrics": {
    "cold_load_ms": 828.046589,
    "ttft_ms": 2.415201,
    "prefill_tokens_per_sec": 1075.268817204301,
    "gen_tokens_per_sec": 1269.659239842726,
    "end_to_end_ms": 26.598546,
    "prompt_tokens_actual": 1,
    "gen_tokens_actual": 32,
    "peak_rss_bytes": 123322368,
    "peak_vram_bytes": 0
  },
  "measured_at": "2026-12-18T17:00:52Z"
}
```

(`peak_vram_bytes: 0` — the Vulkan path cannot read VRAM through
`vulkaninfo --summary`; documented advisory limitation, §8. Per-sample
`gen_tokens_per_sec`: 1243.93 / 1269.66 / 1936.53.)

### Bug found & fixed (genuine, hardware-proven): `LoaderPresent` false negative

**Symptom (observed live on `mavlap-x7`):** `vulkaninfo --summary` ran
cleanly and enumerated the Arc B390 — yet `hwdetect.ProbeVulkan` reported
`LoaderPresent=false`, because its static path list
(`/lib64`, `/usr/lib64`, `/usr/lib/x86_64-linux-gnu`,
`/run/opengl-driver/lib`) cannot see the Nix-store loader location. The
resolver then rejected the `linked` Vulkan engine at compatibility
(`checkVulkanBackend`: "engine links the Vulkan loader but no Vulkan loader
library was found on the host") on a host where Vulkan was fully functional.

**Fix (`internal/hwdetect/gpu.go`, minimal):** a successful `vulkaninfo`
run is positive proof the loader is present — `vulkaninfo` carries a direct
`DT_NEEDED` on `libvulkan.so.1`, so the dynamic linker must have resolved
and loaded it for the process to start at all. `ProbeVulkan` now sets
`LoaderPresent = true` after any clean `vulkaninfo` run (both the
devices-found and the verified-empty-enumeration paths); the static path
list remains the fast path for the tool-missing case. `types.go` doc
comment updated to match.

**Regression tests (`internal/hwdetect/gpu_test.go`):**
`TestProbeVulkanLoaderInferredFromSuccessfulRun` (the exact `mavlap-x7`
scenario: clean run, no static path hits → `LoaderPresent` true, devices
parsed) and `TestProbeVulkanLoaderInferredOnEmptyEnumeration` (clean run,
zero devices → `LoaderPresent` true, `Available` false, verified). All
pre-existing `hwdetect` + `resolver` tests pass unchanged.

---

## 8. Cleanup verification

- `mavlap-x7`: `/tmp/llmmgr-vulkan-test` removed completely (verified:
  directory gone, no `llmmgr`/`llama-server` processes lingering); the SSH
  ControlMaster socket was NOT closed.
- Build host: `/tmp/opencode/llama.cpp-vulkan-b13449` (source clone),
  `./result`, all scratch (`/tmp/opencode/fctest`, `/tmp/opencode/vktest`,
  `/tmp/opencode/vh-check*`, tarballs, zstd outputs, `/tmp/nix-shell.*/
  llm-manager-build-work.*`) and the scratch docker image
  `llm-manager-vk-testtmp:1` deleted.
- `build/out/llama.cpp/vulkan/b13449-r1/` (portable artifact) and
  `build/out/llama.cpp/vulkan-nixos-local/b13449-r1/` (gibson restaging,
  reference only) remain on the build host, gitignored, never committed.
- Frozen docs still mode `444` and hash-identical to the `flake.nix` pins.

## 9. Publication gate

`docs/licensing/publish-status.json` untouched. Publishing the Vulkan
artifact (and the builder image to a registry) remains gated on the
separate **0F redistribution review** (Shaderc/glslang/SPIRV-Tools
third-party license surface — the staged `licenses/` carries
`LICENSE-shaderc` and `LICENSE-jsonhpp` for exactly that review).