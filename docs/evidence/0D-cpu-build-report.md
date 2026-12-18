# 0D — Real static musl llama.cpp CPU builds: evidence report

Workstream **0D** (CPU recipes: musl `cpu-generic` + `cpu-avx2`), Phase 0.
Includes the **0N** `nix/static-cpu.nix` CC/CXX fix (committed separately
first, commit `e685bed`).

Date: 2026-12-17 · Host: NixOS x86_64 · All commands run via
`nix develop --command ...` / `nix flake check` per AGENTGUIDE.md §2.

## 1. Pinned upstream identity

| Field | Value |
| --- | --- |
| Repo | `https://github.com/ggml-org/llama.cpp.git` |
| Tag | `b13449` (lightweight; tag SHA **is** the commit SHA — re-verified here: `git tag --points-at HEAD` → `b13449`) |
| Commit | `0e66caddc718cfabf35b7c04c4097a8cfa26eb4e` |
| Commit subject | `sycl: Delay recording graph until it is likely to pay off (#34145)` |
| Submodules | none (`.gitmodules` empty at this commit) |
| License files present | `LICENSE` (MIT), `licenses/LICENSE-jsonhpp`, `licenses/LICENSE-shaderc` — match `package.license_files` in both recipes; no adjustment needed |

Source was cloned once to `/tmp/opencode/llama.cpp-b13449`, verified with
`git rev-parse HEAD == 0e66caddc718cfabf35b7c04c4097a8cfa26eb4e`, and used
for both builds via `build-engine.sh --source-dir` (harness copies it,
re-verifies HEAD and tree cleanliness). The clone was removed after the
builds (759 MB); staged outputs remain under `build/out/` (gitignored).

## 2. Toolchain (nix:pkgsStatic, from flake.lock)

| Component | Version |
| --- | --- |
| Compiler | `x86_64-unknown-linux-musl-gcc/g++ (GCC) 16.2.0` (target `x86_64-unknown-linux-musl`) |
| libc | musl **1.2.6** static (`musl-static-x86_64-unknown-linux-musl-1.2.6`, `CFLAGS=-fstack-protector-strong`, no `-march` override) |
| libgomp | `libgomp.a` present in the musl GCC lib dir (`x86_64-unknown-linux-musl-gcc-16.2.0-lib/.../lib/libgomp.a`) |
| CMake | 4.5.0 · Ninja 1.13.2 |
| nixpkgs | `23bf3288d87fd6d46b0f2ef6e7050b770839f5d6` (flake.lock) |
| flake.lock SHA-256 | `74cfd17a44fa1551431adb5a1c37478329068c868ac069931c2086285a81e2e1` (recorded in both `meta.json`) |

0N fix (commit `e685bed`): `staticCpuShell` now uses `pkgs.mkShellNoCC` and
exports `CC/CXX/AR/RANLIB/STRIP` as the target-prefixed musl tools from a
`shellHook` (which runs after every setup hook — the binutils-wrapper hook
otherwise re-exports unprefixed `AR/RANLIB/STRIP`, and the host cc-wrapper
hook in plain `mkShell` exported `CC=gcc`, the GNU glibc wrapper).
Verified: `nix develop .#static-cpu --command bash -c 'echo "CC=$CC CXX=$CXX" && "$CC" -dumpmachine && "$CXX" -dumpmachine'`
→ `CC=x86_64-unknown-linux-musl-gcc CXX=x86_64-unknown-linux-musl-g++`,
both `-dumpmachine` → `x86_64-unknown-linux-musl`.

## 3. Build commands (real harness, both variants)

```sh
nix develop --command ./scripts/build-engine.sh recipes/llama.cpp/cpu-generic.toml --source-dir /tmp/opencode/llama.cpp-b13449 --out-dir build/out
nix develop --command ./scripts/build-engine.sh recipes/llama.cpp/cpu-avx2.toml     --source-dir /tmp/opencode/llama.cpp-b13449 --out-dir build/out
```

Both runs: recipe validated first (frozen v1 validator, exit 0), source HEAD
verified, no patches, licenses copied, CMake+Ninja driver (`build/drivers/cmake.sh`),
`compile_commands.json` audited (zero `-march/-mtune=native` entries),
`verify-elf --class fully-static` gate passed inside the harness, staged
atomically under `build/out/llama.cpp/<variant>/b13449-r1/`.

### Exact CMake flags

Common to both variants (plus driver-added `-DCMAKE_BUILD_TYPE=Release`,
`-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`, `-DBUILD_SHARED_LIBS=OFF`,
`-DCMAKE_C_COMPILER/-DCMAKE_CXX_COMPILER=<musl>`):

```
-DBUILD_SHARED_LIBS=OFF  -DGGML_NATIVE=OFF  -DGGML_STATIC=ON
-DGGML_BACKEND_DL=OFF    -DGGML_CPU_ALL_VARIANTS=OFF  -DGGML_OPENMP=ON
-DLLAMA_BUILD_TESTS=OFF  -DLLAMA_BUILD_EXAMPLES=OFF  -DLLAMA_BUILD_SERVER=ON
-DLLAMA_OPENSSL=OFF      -DLLAMA_USE_PREBUILT_UI=OFF
-DCMAKE_EXE_LINKER_FLAGS=-static
```

- `cpu-generic` additionally: `-DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF
  -DGGML_BMI2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_AVX512=OFF` and
  `-DCMAKE_C_FLAGS=-DWUFFS_CONFIG__AVOID_CPU_ARCH` (see §6).
- `cpu-avx2` additionally: `-DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON
  -DGGML_BMI2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF`.

Flag rationale notes (verified against the actual b13449 tree):

- `GGML_NATIVE=OFF` + every `GGML_*` ISA option pinned explicitly: ggml's
  ISA defaults follow `INS_ENB`, which flips with `SOURCE_DATE_EPOCH`
  (always set by the harness) — explicit pins remove all host dependence.
- `GGML_OPENMP=ON` kept: the musl toolchain ships `libgomp.a`; a probe
  (`-fopenmp -static` hello-world with `omp_get_num_threads()`) linked with
  **zero DT_NEEDED / no PT_INTERP** and ran with 32 threads. CMake's
  `find_package(OpenMP)` succeeded (`OpenMP_C_FLAGS=-fopenmp`,
  `OpenMP_CXX_LIB_NAMES=gomp;dl;pthread`); 26 compile commands carry
  `-fopenmp`. ggml uses its own pthreads threadpool for graph scheduling
  regardless; OpenMP only parallelizes ggml-cpu internals.
- `GGML_STATIC=ON`: adds `-static` via `add_link_options` (belt-and-braces
  with `CMAKE_EXE_LINKER_FLAGS=-static`).
- `GGML_BACKEND_DL=OFF`, `GGML_CPU_ALL_VARIANTS=OFF`: both default OFF;
  pinned explicitly (no `dlopen`-able backend plugins — ARCHITECTURE.md §5
  "No application shared libraries").
- `LLAMA_OPENSSL=OFF` (defaults **ON** at b13449): avoids an OpenSSL static
  dependency; HTTPS is not needed for the loopback server.
- `LLAMA_USE_PREBUILT_UI=OFF` (defaults ON): b13449's `ui/apps/chat`
  provisioning downloads a prebuilt UI tarball from the Hugging Face bucket
  at build time (`scripts/ui-assets.cmake` priority 3). Disabling it keeps
  compilation network-free (ARCHITECTURE.md §4). `LLAMA_BUILD_UI` is OFF by
  default, so no npm build either.
- `LLAMA_CURL` no longer exists at b13449 (deprecated no-op
  `llama_option_depr(WARNING LLAMA_CURL)`); nothing to disable.
- `GGML_LLAMAFILE` left at its default (ON): its `sgemm.cpp` kernels are
  guarded by `#if defined(__AVX__)||...` compile-time macros, so with all
  ISA options OFF (cpu-generic) they compile to baseline code — no flags
  needed, verified by the §6 audit.
- `LLAMA_BUILD_TOOLS` must stay ON (default): the server links
  `llama-common`, which is only added when
  `LLAMA_BUILD_COMMON AND LLAMA_BUILD_TOOLS`.

## 4. Staged outputs

`build/out/llama.cpp/cpu-generic/b13449-r1/` and
`build/out/llama.cpp/cpu-avx2/b13449-r1/`, each containing
`llama-server`, `licenses/{LICENSE,LICENSE-jsonhpp,LICENSE-shaderc}`,
`meta.json`, `manifest.unsigned.json` (schema per recipe-schema.md §10).
Staged `meta.json` `recipe_sha256` re-verified equal to the SHA-256 of the
current canonical merged recipe JSON for both variants.

| Variant | Size (bytes) | SHA-256 | zstd -19 estimate (bytes) |
| --- | --- | --- | --- |
| cpu-generic | 22,347,984 (21.3 MiB) | `e6af94f9b966b89505f3e70738b7c887f0960ae7464209aebbbe6772eca2748f` | 8,603,813 (8.2 MiB) |
| cpu-avx2 | 22,899,048 (21.8 MiB) | `b938a4ab845481794a22bbef17f2133d282f1b6cd878a304defb73beab246837` | 8,765,088 (8.4 MiB) |

(`zstd -q -c` default level; 0H packaging may use a different level.)

## 5. Linkage verification (both variants)

`verify-elf --class fully-static --arch x86_64` → **PASS** for both staged
executables (also passed inside the harness at build time):

```
verify-elf: PASS class=fully-static backend=cpu arch=x86_64
  ELF:   ELF64 Advanced Micro Devices X86-64 executable
  DT_NEEDED entries: 0
  PT_INTERP: none
```

- `readelf -d` → `There is no dynamic section in this file.` (both).
- `readelf -l` → ELF type `EXEC`; 9 program headers
  (LOAD×4, NOTE, TLS, GNU_PROPERTY, GNU_STACK, GNU_RELRO); **no PT_INTERP**
  (both).
- `grep -c '/nix/store' <binary>` → **0** for both (no Nix store path
  leakage anywhere in the file, including debug/strings).
- OpenMP is linked statically (`libgomp.a`): no `DT_NEEDED` for it; the
  binaries carry no dynamic section at all.

### Native execution (no dynamic loader involved)

Both binaries were executed directly on this NixOS host:

```
$ ./llama-server --version
version: 1.2.0-dev (build 13449, commit 0e66caddc)
built with GNU 16.2.0 for Linux x86_64

$ ./llama-server --help | head -n 20
----- common params -----
-h,    --help, --usage                  print usage and exit
--version                               show version and build info
... (full option list; exit 0)
```

(identical output for both variants; cpu-avx2 was run on this
AVX2+FMA+F16C+BMI2 host, confirmed via `/proc/cpuinfo`.)

## 6. ISA instruction audit (`objdump -d`, full disassembly)

Method: `objdump -d --no-show-raw-insn` over the whole executable; every
instruction line classified; VEX-prefixed instructions (mnemonics starting
with `v` + letter), `ymm`/`zmm` register references, and AVX-512-specific
forms counted.

### cpu-generic — baseline x86_64: CLEAN

| Check | Count |
| --- | --- |
| VEX-prefixed (`v*`) instructions | **0** |
| `ymm` references | **0** |
| `zmm` references (AVX-512) | **0** |
| FMA (`vfmadd*`/`vfmsub*`/`vfnmadd*`) | **0** |
| F16C (`vcvtph2ps`/`vcvtps2ph`) | **0** |
| SSE3+ vector mnemonics (`lddqu`, `palignr`, `phadd*`, `pmulld`, `roundsd`, `blendv`, `dppd`, `popcnt`, `pcmpgtq`, …) | **0** |
| SSE/SSE2 (baseline) instructions | present, as expected (e.g. `movaps`, `movdqu`, `movss`, `pxor`, `punpcklwd`, `pand`) |

**wuffs finding (fixed):** the first cpu-generic build contained 437
VEX/`ymm` instructions — all inside exactly three vendored-wuffs functions
(`wuffs_jpeg__decoder__decode_idct_x86_avx2`,
`wuffs_private_impl__swizzle_ycc_bt601fr__convert_3_rgbx_x86_avx2`,
`..._bgrx_x86_avx2`). Wuffs defines its `X86_64_V2/V3` (SSE4.2/AVX2)
implementations unconditionally on GCC and dispatches at runtime via
`__attribute__((target(...)))` + cpuid, ignoring ggml's ISA options. The
documented wuffs configuration macro `WUFFS_CONFIG__AVOID_CPU_ARCH`
(`vendor/wuffs/wuffs-v0.4.c`, "Configuration" section) restricts wuffs to
its portable scalar paths; it is passed via
`-DCMAKE_C_FLAGS=-DWUFFS_CONFIG__AVOID_CPU_ARCH` (the macro is
wuffs-specific and inert for all other translation units). The rebuilt
binary has zero VEX instructions (table above). Trade-off: image decoding
is scalar-only in `cpu-generic`; `cpu-avx2` keeps wuffs' runtime-dispatched
SIMD (AVX2 is that variant's declared requirement). **No source patch was
needed — a flag alone suffices.**

### cpu-avx2 — AVX2 present, AVX-512 absent: CLEAN

| Check | Count |
| --- | --- |
| VEX-prefixed (`v*`) instructions | 47,190 |
| `ymm` references | 23,651 |
| `zmm` references (AVX-512) | **0** |
| `%k0`–`%k7` mask registers (AVX-512) | **0** |
| EVEX-only mnemonics (`vmovdqa16/32/64`, `vpternlog*`, …) | **0** |
| FMA (`vfmadd*`/`vfmsub*`/`vfnmadd*`) | 1,432 (e.g. 578 `vfmadd231ps`) |
| F16C | 280 `vcvtph2ps` + 152 `vcvtps2ph` |
| AVX2-only forms (`vpmovzx*`, `vpbroadcastw/q`, `vextractf128`, `vinsertf128`) | present, as expected |

### `tzcnt`/`lzcnt` disassembly notes (both variants) — backward-compatible encodings, not portability violations

The disassembly shows 38 `tzcnt` + 25 `lzcnt` mnemonics in cpu-generic
(3 in nixpkgs' musl `libc.a` itself — `__libc_malloc_impl`,
`__libc_realloc`, `alloc_slot` — and the rest in llama.cpp TUs plus
miniaudio's dr_flac). These are **not** BMI1/LZCNT-dependent instructions
in practice:

- `tzcnt` here is the encoding `F3 0F BC` = **`rep bsf`**. On CPUs without
  BMI1 the `rep` prefix is discarded and the instruction executes as plain
  `bsf`; on BMI1+ CPUs it executes as `tzcnt`. For non-zero inputs the
  results are identical, and GCC guards the `x == 0` case separately
  (`test`/`cmove` or explicit checks — visible in the disassembly). This is
  deliberate, long-standing GCC behavior for `__builtin_ctz` at baseline
  (GCC PR target/118342: "tzcnt expands to 'rep bsf' and we can use it even
  if !TARGET_BMI"); this GCC 16.2 emits it even at `-O0` and with explicit
  `-march=x86-64`, and nixpkgs' musl is built the same way. It is therefore
  a property of the whole `nix:pkgsStatic` toolchain, not of these recipes,
  and every pkgsStatic binary on this toolchain shares it.
- The 25 `lzcnt` (`F3 0F BD` = `rep bsr` encoding) are all in miniaudio's
  dr_flac `ma_dr_flac__clz_lzcnt`, reached only behind
  `ma_dr_flac__is_lzcnt_supported()` — a **runtime cpuid check** — with a
  portable `__builtin_clz` fallback otherwise.

Net: cpu-generic executes correctly on any x86_64 CPU (baseline SSE2 and
up); no optional ISA extension is required at runtime.

## 7. Upstream build quirks (GCC 16.2 / musl 1.2.6)

- **Zero patches required.** Both variants compiled cleanly; `patches = []`
  in both recipes. No upstream header fix was needed for GCC 16.2 or musl
  1.2.6.
- Warnings only (23 per build, identical classes):
  - 13× `-Wdeprecated-enum-enum-conversion` (e.g. `tools/mtmd/mtmd-graph.h`
    `GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS`),
  - 10× `-Wdeprecated-declarations` (`std::filesystem::u8path` in
    `tools/server/server-*.cpp`, deprecated by libstdc++ 16).
  `LLAMA_FATAL_WARNINGS` is OFF upstream, so these do not fail the build.
- b13449 specifics discovered: `LLAMA_OPENSSL` defaults ON;
  `LLAMA_USE_PREBUILT_UI` defaults ON and downloads from HF at build time
  (both disabled in the recipes); `LLAMA_CURL` is a deprecated no-op;
  `LLAMA_BUILD_TOOLS` gates `llama-common` (must stay ON for the server).
- The cmake driver's `compile_commands.json` audit found no
  `-march=native`/`-mtune=native` entries in either build.

## 8. Handoff to 0G

Verified staged builds are left in place (gitignored):

```
build/out/llama.cpp/cpu-generic/b13449-r1/llama-server   sha256 e6af94f9...eca2748f
build/out/llama.cpp/cpu-avx2/b13449-r1/llama-server      sha256 b938a4ab...eab246837
```

0G can run clean-env runtime load tracing (note: `strace` on a
no-PT_INTERP static binary still works; there is no `ld.so` to trace) and
real tiny-GGUF inference on both. The cpu-generic `tzcnt`/`lzcnt`
disassembly artifacts are explained in §6 — an ISA gate that naively greps
for `tzcnt`/`lzcnt` mnemonics must account for the `rep bsf`/`rep bsr`
encoding compatibility described there.