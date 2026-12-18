# Option 1 (Step 3 of 3) — Prebuilt-Upstream Engine Proof

Workstream: **Option 1 Step 3 of 3** — wire `prebuilt-upstream` engine
spawning + NixOS RPATH hardening, author real upstream GitHub Release
recipes for `llama.cpp` and `mistral.rs`, and prove zero-compile live
inference. Owner-approved amendment to the prebuilt-first policy
(`ARCHITECTURE.md` §1/§4/§5) that supersedes the "no recipe authored"
conclusion of `docs/evidence/upstream-prebuilt-audit.md`: that audit ran
the **frozen** `verify-elf` gates and found zero upstream binaries pass the
`fully-static` / `driver-dependent` classes, so it authored nothing. This
workstream adds the third linkage class — `linkage = "prebuilt-upstream"` —
whose `verify-elf` class accepts the official upstream release layout
(bundle `.so` tree resolved inside the immutable package root, host base
libraries on an allowlist), and every recipe below now passes it.

Date: 2026-12-18 · Host: NixOS x86_64, RTX 3090 (compute cap 8.6), NVIDIA
driver 620.85.02, glibc 2.44, Docker available · All commands run via
`nix develop --command ...` per `AGENTGUIDE.md` §2. All downloads happened
in `/tmp/opencode/option1-live/` (deleted before commit; zero temp GB left).
`ARCHITECTURE.md` / `AGENTGUIDE.md` untouched (mode 444, SHA-256 pins in
`flake.nix` still verify under `nix flake check`). `flake.nix`, `go.mod` and
`recipes/llama.cpp/source.toml` (the `b13449` from-source pin) untouched so
the 0D/0F/0H/0J gates stay green.

**Method.** For every asset: real `curl` download from the upstream release
CDN, recorded byte size + SHA-256, `tar -tvzf` inventory (wrapper layout,
`.so` counts, in-root symlink chains, LICENSE presence), `readelf
-h/-d/-l/-V` on the executable, the exact `verify-elf --class
prebuilt-upstream` PASS/FAIL output, `validate-recipe.py` + `taplo check`
on every recipe, the full `scripts/build-engine.sh` staging pipeline, then
live `llmmgr engine install-prebuilt` + `llmmgr run` inference on this NixOS
host and a clean `docker run ubuntu:22.04` runtime probe.

## 1. Executive summary

| Recipe | Release | Asset (bytes) | Asset SHA-256 (first 16) | Exec SHA-256 (first 16) | Max GLIBC | `verify-elf prebuilt-upstream` | Live proof |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `llama.cpp-prebuilt/prebuilt-cpu` | b13465 | 24,774,780 | `9e3aa2bfe94f6c99` | `61b17fd28f91838b` | 2.34 | **PASS** (cpu) | NixOS inference + Ubuntu 22.04 inference |
| `llama.cpp-prebuilt/prebuilt-vulkan` | b13465 | 29,342,044 | `c47129c62dbf55a8` | `61b17fd28f91838b` | 2.34 | **PASS** (vulkan) | build-stage only (no Vulkan ICD on this host) |
| `llama.cpp-prebuilt/prebuilt-cuda12` | b13465 | 246,086,112 (+ companion 594,379,618) | `6faf21a7b717ad25` (+ `be5a75485768d41f`) | `130b3f0092944df9` | 2.34 | **PASS** (cuda) | build-stage + companion flatten |
| `mistral.rs/prebuilt-cpu` | v0.9.5 | 36,346,799 | `9b542da90b6541ab` | `16dd96005ef8e663` | 2.35 | **PASS** (cpu) | NixOS `--version` + text generation |
| `mistral.rs/prebuilt-cuda128-sm86` | v0.9.5 | 1,118,171,934 | `b41878c584d55b3e` | `943ecf3c6795165c` | 2.35 | **PASS** (cuda) | NixOS `--version` + CUDA init on RTX 3090 |

Full SHA-256 values (measured 2026-12-18, `sha256sum` of the downloaded
asset / extracted executable):

| Artifact | SHA-256 |
| --- | --- |
| `llama-b13465-bin-ubuntu-x64.tar.gz` | `9e3aa2bfe94f6c991dda3ad4b1f5b4b73cec563123eb9b0a67d2bd0e5012d096` |
| `llama-b13465-bin-ubuntu-vulkan-x64.tar.gz` | `c47129c62dbf55a860acd0e4bb0414fbe557d4998f0a0b74b1f5ba70fd71bb53` |
| `llama-b13465-bin-ubuntu-cuda-12.8-x64.tar.gz` | `6faf21a7b717ad25646bd2ff26c079d3820d1dab73f13171bda076d0ae972bec` |
| `cudart-llama-b13465-bin-ubuntu-cuda-12.8-x64.tar.gz` (companion) | `be5a75485768d41fa06680f0a1b0a11194d05bc1a45cb863e39f5da165156018` |
| `mistralrs-cpu-x86_64-unknown-linux-gnu.tar.gz` | `9b542da90b6541abd599ff275e3246fa6e144885bdcd67d1f0aefdba1729f7b5` |
| `mistralrs-cuda128-sm86-x86_64-unknown-linux-gnu.tar.gz` | `b41878c584d55b3eaa84fee519b8a5bcb88836a602674a62d2931272470875f4` |
| llama.cpp `llama-server` (cpu/vulkan thin stub) | `61b17fd28f91838b60e0893aa1cc33c8893825d771f1c2a5d4fc49352de12e24` |
| llama.cpp `llama-server` (cuda) | `130b3f0092944df99d79a5a5328d3316b904c3a7079128328af9fac37711d997` |
| mistral.rs `mistralrs` (cpu) | `16dd96005ef8e663104512c033a295b5cd3dc71ab3cb5c31bfebe353f4c11ab8` |
| mistral.rs `mistralrs` (cuda128-sm86) | `943ecf3c6795165c98576f0362d708f0ee9d1b097250fc1a6270998e0b398940` |

Upstream identity pins:
- **llama.cpp** release tag `b13465` → commit
  `42d85ab2dbb15e92b62028d8a2857da30c64ce54` (lightweight tag; GitHub API
  `git/ref/tags/b13465` resolves directly to this commit, object type
  `commit`, no peeling — verified 2026-12-18). This is a SEPARATE recipe
  family (`recipes/llama.cpp-prebuilt/`) from the from-source
  `recipes/llama.cpp/` (which stays pinned at `b13449`); both keep
  `name = "llama.cpp"` and differ by variant slug.
- **mistral.rs** release tag `v0.9.5` → commit
  `465191d0b0a7e2432d327b0de06204ab3f94d3a2` (reuses the existing pinned
  `recipes/mistral.rs/source.toml`).

## 2. Per-variant ELF facts

### 2.1 llama.cpp `prebuilt-cpu` / `prebuilt-vulkan` (b13465)

Asset layout: one wrapper directory (`llama-b13465/`) holding `llama-server`
plus ~29 distinct bundled `.so` files (version chains as in-root relative
symlinks, e.g. `libggml.so -> libggml.so.1 -> libggml.so.1.3.0`) and
`LICENSE`. The cpu and vulkan assets ship the **same** thin `llama-server`
stub (`61b17fd2…`); the backend difference is the bundled `libggml-*.so`
set. `llama-server` DT_NEEDED = `libllama-server-impl.so` (bundled) +
`libstdc++.so.6` / `libgcc_s.so.1` / `libc.so.6` (host base); RUNPATH
`[$ORIGIN]`; PT_INTERP `/lib64/ld-linux-x86-64.so.2`; max GLIBC symbol
version **2.34**. `libggml-vulkan.so` carries DT_NEEDED `libvulkan.so.1`
(direct Vulkan loader link, no volk, no dlopen — the same fact the
from-source `vulkan.toml` records).

```
verify-elf --class prebuilt-upstream --backend cpu    --glibc-max 2.35 --arch x86_64 --package-root <tree> llama-server
verify-elf: PASS class=prebuilt-upstream backend=cpu arch=x86_64
  max required GLIBC version: 2.34 (limit: 2.35)
```

### 2.2 llama.cpp `prebuilt-cuda12` (b13465)

Same bundle layout, with `libggml-cuda.so` in place of the other backends.
`libggml-cuda.so` DT_NEEDED includes `libcudart.so.12`, `libcublas.so.12`,
`libcublasLt.so.12` — the CUDA runtime/compute libraries the main asset does
**not** bundle. Upstream ships them as a separate companion archive
(`cudart-…tar.gz`, one wrapper dir with the three `.so`), which its
`release.yml` says to "extract next to the binaries (`$ORIGIN` rpath)". The
recipe pins it as `[[prebuilt.companions]]`; the installer extracts companion
entries beside the executable (§5). `libggml-cuda.so` also DT_NEEDEDs
`libcuda.so.1` (host NVIDIA driver interface, never shipped). Max GLIBC
**2.34**.

SM/PTX coverage (truthful record): the release workflow builds WITHOUT
`CMAKE_CUDA_ARCHITECTURES`, so ggml-cuda's default broad set applies
(`ggml/src/ggml-cuda/CMakeLists.txt` at the tag, CUDA 12.8 branch): SASS
(real) for **86, 89, 120a**; PTX (virtual) for **50, 61, 70, 75, 80, 90**.
Recorded as `sm_targets = ["86","89","120a"]`, `ptx_targets =
["50","61","70","75","80","90"]`.

### 2.3 mistral.rs `prebuilt-cpu` (v0.9.5)

Asset `mistralrs-cpu-…tar.gz`: **one archive entry** (`mistralrs`) — a
single self-contained dynamic ELF, no bundled `.so` tree. DT_NEEDED =
`libgcc_s.so.1` / `libm.so.6` / `libc.so.6` / `ld-linux-x86-64.so.2` — every
entry in the `prebuilt-upstream` host allowlist. NO RUNPATH/RPATH. Max GLIBC
**2.35** (exactly the declared `glibc_min`). The v0.9.5 tarball ships **no**
license text, so the recipe records `upstream_license = "MIT"` (the pinned
tree's LICENSE is MIT, verified via the GitHub API) with empty
`license_files`.

### 2.4 mistral.rs `prebuilt-cuda128-sm86` (v0.9.5)

Asset `mistralrs-cuda128-sm86-…tar.gz` (1,118,171,934 bytes): entries
`./`, `./lib/`, five NVIDIA SDK `.so` (`libcudart.so.12`, `libnccl.so.2`,
`libcublas.so.12`, `libcublasLt.so.12`, `libcurand.so.10`) bundled **in** the
archive, and `./mistralrs`. `mistralrs` DT_NEEDED = the five bundled SDK
`.so` (local, inside the package root) + `libcuda.so.1` (host driver,
allowlisted for cuda) + `libstdc++.so.6` / `libgcc_s.so.1` / `libm.so.6` /
`libc.so.6` / `ld-linux-x86-64.so.2`. RUNPATH `[$ORIGIN/lib]`. Max GLIBC
**2.35**. The same binary FAILS the stricter `driver-dependent` class (the
audit's §2 finding) — which is exactly why the `prebuilt-upstream` class
exists: the bundled SDK `.so` resolve inside the immutable package root.

> **Archive-shape note.** This tarball carries a bare `./` root-directory
> entry (and `./lib/`). The installer's frozen extraction rules rejected the
> `./` root entry (`entry "./" resolves to the destination root`), so the
> recipe was uninstallable until the owner-approved `extract.go` amendment
> (§6). The `./lib/` entry is a real subdirectory and is created normally.

## 3. Proof A — full `build-engine.sh` staging pipeline

`scripts/build-engine.sh <recipe> --prebuilt-file <local asset> --out-dir
/tmp/opencode/option1-live/build-out` ran the complete verify-stage pipeline
(SHA-256 asset gate → bounded extraction with in-root symlink rules →
`verify-elf --class prebuilt-upstream` → `meta.json` / manifest emission) for
all five recipes. Every one published a staged package:

```
llama.cpp/prebuilt-cpu/b13465-r1            (max GLIBC 2.34)
llama.cpp/prebuilt-vulkan/b13465-r1         (max GLIBC 2.34)
llama.cpp/prebuilt-cuda12/b13465-r1         (max GLIBC 2.34, companion recorded in meta.json)
mistral.rs/prebuilt-cpu/v0.9.5-r1           (max GLIBC 2.35)
mistral.rs/prebuilt-cuda128-sm86/v0.9.5-r1  (max GLIBC 2.35, lib/ SDK tree staged)
```

The `prebuilt-cuda12` `meta.json` records the companion pin verbatim
(`prebuilt.companions[0].sha256 = be5a7548…`); the build driver stages the
main tree only (companions are delivered alongside the archive and extracted
by the installer, §5).

## 4. Proof B — live install + inference on this NixOS host

`llmmgr engine install-prebuilt recipes/llama.cpp-prebuilt/prebuilt-cpu.toml
--asset <local> --activate` installed the engine (origin `prebuilt-upstream`,
linkage `prebuilt-upstream`), applied the NixOS compatibility patch (§5), and
activated it. `llmmgr run tiny --engine llama.cpp --ctx 256` (model
`testdata/models/stories260K-f32.gguf`, imported `--copy --alias tiny`)
started the engine under the supervisor and served a real OpenAI-compatible
completion:

```
llmmgr: installed prebuilt llama.cpp prebuilt-cpu b13465-r1 (origin prebuilt-upstream, digest 31fb3d5e6cc1)
GET /health            -> {"status":"ok"}
POST /v1/chat/completions -> 200, choices[0].message.content non-empty
```

(The test model is a 1.1 MB untrained f32 GGUF, so the generated text is
gibberish by construction; the proof is that the **zero-compile prebuilt
upstream binary** loaded the model and generated tokens end-to-end on NixOS.)

## 5. NixOS compatibility patch — the per-object rpath discovery

On NixOS the upstream binaries' standard `/lib64/ld-linux-x86-64.so.2`
PT_INTERP is a **stub-ld** placeholder that cannot load a foreign glibc
binary, and the host base libraries (`libstdc++.so.6`, `libgcc_s.so.1`,
`libgomp.so.1`, OpenSSL's `libssl.so.3`/`libcrypto.so.3`) are not on the
default loader path. `internal/engines/installer/nixos_compat.go` patches
the staged tree at install time (NO-OP on non-NixOS hosts, non-`prebuilt-
upstream` linkage, or `--no-nixos-patch`):

1. **Executable**: `patchelf --set-interpreter <NIX_LD> --force-rpath
   --set-rpath <combined>`, where `<combined>` = `$ORIGIN:$ORIGIN/lib` +
   original RUNPATH + discovered host dirs (glibc lib dir of `<NIX_LD>`,
   gcc-lib dir, vulkan-loader dir for the vulkan backend,
   `/run/opengl-driver/lib`, and `/nix/store` dirs resolved for the
   package's unresolved transitive host dependencies). `--force-rpath`
   writes DT_RPATH (precedence over `LD_LIBRARY_PATH`).
2. **Every bundled `.so` with a non-local DT_NEEDED**: its OWN rpath is
   extended with the same host dirs.

**The load-bearing empirical finding.** An rpath tag applies **per object to
that object's own direct dependencies only** — an executable's DT_RPATH does
NOT resolve a library needed by one of its dependency `.so` files. This was
verified directly on this host's glibc 2.44 with a three-object fixture
(`exe → libfoo.so → libbar.so`, all in dir `X`, `X` in the exe's DT_RPATH):
`libbar.so` was **not** found; giving `libfoo.so` the rpath to `X` made it
resolve. This disproves the earlier "DT_RPATH propagates transitively"
assumption and is why the patch extends **each** `.so`'s rpath, not just the
executable's. The upstream llama.cpp b13465 bundles need OpenSSL's
`libssl.so.3`/`libcrypto.so.3` transitively through `libllama-common.so`, so
without per-`.so` patching they fail to load on NixOS even with a correctly
patched executable.

**Generic host-dependency resolution.** The patch scans the package's
transitive DT_NEEDED closure (`scanPackageELFs`) and probes `/nix/store`
(`lib/` + `lib64/` of every store path, bounded readdir, ≤8 matches per
library) for anything the fixed discoveries do not already cover. For
llama.cpp b13465 this resolved `libssl.so.3`/`libcrypto.so.3` to the store's
openssl dirs; the result is recorded in `nixos-compat.json`
(`discovered_host_libraries`, `patched_shared_objects`). mistral.rs `cpu`
correctly resolves **no** extra dirs (all its deps are covered by glibc +
gcc), confirming the probe only fires when needed.

The post-patch executable digest (not the original upstream digest) is what
`engineInventory` records, so `ResolveExecutable` re-verification stays
green; `nixos-compat.json` preserves the original upstream digest beside it.

## 6. Owner-approved amendments (contract-level)

Three changes outside the originally-owned paths, each approved by the owner
during this workstream:

1. **`extract.go` root-directory skip.** The official mistral.rs v0.9.5 CUDA
   tarball carries a bare `./` root-directory entry, which the frozen
   extraction rules rejected (`entry "./" resolves to the destination
   root`), making the recipe uninstallable. Amendment: `extractTar` /
   `extractZip` SKIP directory entries whose cleaned name is `.` (the
   extraction root itself) as a no-op — the root's mode/ownership are never
   taken from archive metadata — while STILL rejecting any NON-directory
   entry that resolves to `.` and keeping every traversal/escape rejection.
   Regression tests cover both the benign `./` skip and the non-directory
   `.` rejection.
2. **Companion wrapper-dir flattening (`install.go`).** Upstream companion
   archives may wrap their payload in a SINGLE top-level directory (llama.cpp
   cudart ships one wrapper dir). `$ORIGIN`-relative loading only resolves
   flat siblings beside the executable, so `extractCompanion` now flattens a
   lone wrapper directory (same rule the build driver applies when staging
   the main tree); a flat multi-entry companion keeps its exact layout.
   Regression test `TestInstallRegistryCompanionWrapperDirFlattened`.
3. **`SkipNixOSPatch` install option** (mirrors `PrebuiltRecipeOptions`) so
   registry-path tests with fake non-ELF executables pass on the NixOS dev
   host; production default `false` applies the patch.

`ARCHITECTURE.md`, `AGENTGUIDE.md`, `flake.nix`, `go.mod` and
`recipes/llama.cpp/source.toml` were NOT touched.

## 7. Proof C — clean Ubuntu 22.04 runtime (glibc 2.35 baseline)

`docker run --rm -v <work>:/work ubuntu:22.04` with only the base runtime
packages (`libstdc++6 libgcc-s1 libgomp1 libssl3 curl`) — no Nix, no
patchelf — ran the UNPATCHED cpu `llama-server`:

```
container glibc: ldd (Ubuntu GLIBC 2.35-0ubuntu3.19) 2.35
llama-server --version -> version: 1.2.0-dev (build 13465, commit 42d85ab2d)
GET /health              -> {"status":"ok"}
POST /v1/chat/completions -> 200, system_fingerprint "b13465-42d85ab2d"
```

This empirically confirms the `glibc_min = "2.35"` claim: the binary's max
required GLIBC symbol version is 2.34, so any host with glibc ≥ 2.35 (Ubuntu
22.04 baseline) runs it with zero compilation and only base OS libraries.

## 8. Proof D — mistral.rs live on NixOS

**CPU variant.** `llmmgr engine install-prebuilt
recipes/mistral.rs/prebuilt-cpu.toml --asset <local> --activate` installed
and patched the engine; `mistralrs --version` prints `mistralrs 0.9.5`.
`llmmgr run tiny --engine mistral.rs --variant prebuilt-cpu` served
`/health` (`OK`) and `/v1/models` (model `status: "loaded"`), and
`POST /v1/completions` generated real text (`. You're the older to my
dance` — gibberish from the tiny untrained model, but genuine generation
through the patched upstream binary). `POST /v1/chat/completions` correctly
returns the upstream "model has no chat template" error for this
template-less test model (expected behavior, not a fault).

**CUDA variant (RTX 3090, SM 86).** `llmmgr engine install-prebuilt
recipes/mistral.rs/prebuilt-cuda128-sm86.toml --asset <local>` installed the
1.1 GB asset (exercising the `./` root-entry fix, §6), staged `lib/` with all
five SDK `.so`, and `mistralrs --version` prints `mistralrs 0.9.5`. Under
`llmmgr run … --variant prebuilt-cuda128-sm86` the binary **initialized CUDA
on the RTX 3090** (mistral.rs logged `cuda[0]`, reserved activation memory,
loaded the GGUF tokenizer) and reached the memory-reservation stage. Full
generation was blocked only because this host's GPU is occupied by the
user's own 21.5 GB `llama-server` (Qwen4-35B) — `nvidia-smi` shows 380 MiB
free — a purely environmental constraint, not a linkage/patch issue. The
binary, its NixOS patch, the CUDA driver interface (`/run/opengl-driver/lib`)
and the bundled SDK `.so` all resolve and run.

## 9. Verification checklist (all via `nix develop`, foreground)

- `shellcheck build/drivers/prebuilt.sh scripts/build-engine.sh` → pass
- `python3 -m unittest discover -s recipes/schema/v1` → 12 tests OK
- `python3 -m unittest discover -s build/tests` → 39 tests OK (incl.
  `TestPrebuiltUpstreamMode` offline regression suite)
- `go vet ./...` → pass
- `go test -race -count=1 ./internal/engines/adapters/... ./internal/engines/installer/...` → pass
- `go test -count=1 ./...` → pass
- `golangci-lint run` → 0 issues
- `validate-recipe.py` on all 10 variant recipes → OK; `taplo check` → clean
- `nix build .#llmmgr --no-link` + `nix flake check` → pass (frozen-doc pins verify)
- `/tmp/opencode/option1-live/` and `./result` deleted before commit; zero
  `build/out/` binaries staged.

## 10. Honest limitations

- **Vulkan runtime unproven on this host.** No Vulkan ICD is installed
  (`/run/opengl-driver/lib/libvulkan.so.1` absent), so `prebuilt-vulkan` is
  proven at the build/verify-elf stage only; live Vulkan inference needs a
  host with a Vulkan driver.
- **mistral.rs CUDA generation unproven end-to-end.** The GPU is occupied by
  the user's own model server; the binary runs and initializes CUDA but full
  generation could not be demonstrated without disturbing it.
- **OpenSSL store probe is best-effort.** If a host's `/nix/store` carries no
  OpenSSL (or a future bundle needs a host library absent from the store),
  the engine fails loudly at start with the loader's own error — never
  silently. The `nixos-compat.json` record shows exactly which dirs were
  resolved.
- The `b13465` llama.cpp pin tracks the latest release with Linux assets as
  of 2026-12-18; a future release will require re-measuring the digests and
  re-pinning (the recipes carry the measurement provenance in comments).