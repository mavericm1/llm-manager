# Upstream Prebuilt Engine Audit — empirical ELF/linkage evidence matrix

Workstream: **Upstream Prebuilt Engine Audit** (prebuilt-first policy probe:
mistral.rs CUDA, llama.cpp Vulkan/CUDA, koboldcpp, plus quick checks of
llamafile and ollama). Phase: cross-phase policy evidence supporting
`ARCHITECTURE.md` §1 (prebuilt-first), §4 (`mode = "prebuilt" | "build"`),
§5 (linkage policy & release verification) and frozen `recipe-schema.md`
§5.5 (`[prebuilt]`).

Date: 2026-12-18 · Host: NixOS x86_64, RTX 3090, NVIDIA driver 620.85.02,
Docker available · All commands run via `nix develop --command ...` per
`AGENTGUIDE.md` §2. All downloads and inspections happened in
`/tmp/opencode/prebuilt-audit/` (deleted after the audit; zero temp GB left).
`nix/scripts/verify-elf.sh` was run **unmodified** (frozen); no allowlist,
contract or frozen doc was touched.

**Method.** For every candidate: real `curl` download of the upstream release
asset, recorded release tag / asset filename / byte size / SHA-256,
`tar -tzf`/`tar -tvzf` archive inventory (`.so` counts, symlink structure,
LICENSE presence), `file`, `readelf -h/-d/-l/-V` on the executable
(`PT_INTERP`, full `DT_NEEDED`, `RPATH`/`RUNPATH`, max `GLIBC_*` symbol
version), and the exact `verify-elf` PASS/FAIL output. Clean-runtime probes
used `docker run --rm ... ubuntu:22.04`. No candidate was patched, relabeled
or worked around — every fact below is verbatim tool output.

## 1. Executive summary

| Engine / variant | Release tag | Asset (bytes) | App `.so` in archive | `DT_NEEDED` (count) | Max `GLIBC` | `verify-elf` result | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mistral.rs `cuda128-sm86` | v0.9.5 | 1,118,171,934 | 0 app `.so`; **5 NVIDIA SDK `.so` shipped** (`./lib/`) | 11 | 2.35 | **FAIL** `driver-dependent/cuda` (7 not in allowlist) | **Blocked** — ships SDK libs, dynamic libstdc++/libgcc_s, **no LICENSE in tarball** |
| mistral.rs `cpu` | v0.9.5 | 36,346,799 | 0 | 4 | 2.35 | **FAIL** `fully-static` (4 NEEDED + PT_INTERP) | **Blocked** — dynamic glibc; no compliance path for CPU prebuilt; stays `mode = "build"` (3B) |
| llama.cpp `vulkan` | b13435 | 29,285,949 | **29 distinct app `.so`** (39 entries incl. 10 symlinks) | 4 | 2.34 | **FAIL** `driver-dependent/vulkan` (3 not in allowlist) | **Blocked** — app `.so` bundle; symlink entries also rejected by `prebuilt.sh`; stays `mode = "build"` |
| llama.cpp `cuda12.8` | b13435 | 243,208,307 | **29 distinct app `.so`** (39 entries incl. symlinks) | 4 | 2.34 | **FAIL** `driver-dependent/cuda` (3 not in allowlist) | **Blocked** — same as vulkan; stays `mode = "build"` (0E) |
| koboldcpp `linux-x64-nocuda` | v1.126.2 | 109,352,008 (raw ELF) | 0 in file; **91 `.so` unpacked to `/tmp/_MEI*` at runtime** | 3 | 2.14 | **FAIL** `fully-static`; **PASS (mechanical) `driver-dependent/cuda`** | **Blocked** — PyInstaller 6.10.0 onefile bundle; mechanical PASS is a documented false-positive (§5 runtime-load rule) |
| llamafile (APE) | 0.10.7 | 367,091,253 (self-extracting zip) | **4 shared-lib members** (`ggml-cuda.so`, `ggml-vulkan.so`, +2 `.dll`) | n/a (not a plain ELF) | n/a | not run (not an ELF executable; APE zip bundle) | **Blocked** — self-extracting bundle shipping shared libraries |
| ollama | v0.40.24 | tar.zst bundles only (1.09–1.80 GB) | unverified (API-only check; not downloaded) | n/a | n/a | not run | **No candidate at API level** — no raw single-binary Linux asset exists |

**Result: zero upstream binaries pass the frozen `verify-elf` gates, so NO
`mode = "prebuilt"` recipe was authored.** Every engine keeps its existing
`mode = "build"` resolution (llama.cpp per frozen `recipe-schema.md` §11;
mistral.rs per `docs/evidence/3B-mistralrs-audit-report.md` §3–§4). The
owner decision callouts in §4 below record the exact trade-offs for the two
near-miss cases (mistral.rs CUDA; the koboldcpp false-positive).

Release-tag note (llama.cpp): the latest GitHub **release** carrying Linux
binary assets is `b13435` (verified via GitHub API 2026-12-18). The newer
semver release `v1.2.0` exists but ships **no** ubuntu/linux binary assets
(API query returned the tag with zero matching assets). The audit therefore
used `b13435`, matching the task brief.

## 2. Candidate 1 — `EricLBuehler/mistral.rs` v0.9.5

### 2.1 CUDA asset `mistralrs-cuda128-sm86-x86_64-unknown-linux-gnu.tar.gz`

| Fact | Value |
| --- | --- |
| Release tag | `v0.9.5` (GitHub API confirmed asset) |
| Asset bytes | 1,118,171,934 |
| Asset SHA-256 | `b41878c584d55b3eaa84fee519b8a5bcb88836a602674a62d2931272470875f4` |
| Archive entries | 8 total: `./`, `./lib/`, 5 × `.so`, `./mistralrs` |
| Shipped `.so` (all NVIDIA SDK, in `./lib/`) | `libcublasLt.so.12`, `libcublas.so.12`, `libcudart.so.12`, `libcurand.so.10`, `libnccl.so.2` |
| **LICENSE in tarball?** | **NO — no license/copying/notice entry exists in the archive** |
| Executable | `./mistralrs`, 575,417,248 bytes, SHA-256 `943ecf3c6795165c98576f0362d708f0ee9d1b097250fc1a6270998e0b398940` |

`file`:

```text
mistralrs: ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), dynamically linked, interpreter /lib64/ld-linux-x86-64.so.2, for GNU/Linux 3.2.0, BuildID[sha1]=20d57543c98544231f9530878b840ba42dc1063a, not stripped
```

`readelf -h`: `Class: ELF64`, `Type: DYN (Position-Independent Executable file)`,
`Machine: Advanced Micro Devices X86-64`.

`readelf -d` (dynamic entries, verbatim, reordered only for readability —
full output captured):

```text
 0x000000000000001d (RUNPATH)            Library runpath: [$ORIGIN/lib]
 0x0000000000000001 (NEEDED)             Shared library: [libcudart.so.12]
 0x0000000000000001 (NEEDED)             Shared library: [libstdc++.so.6]
 0x0000000000000001 (NEEDED)             Shared library: [libcuda.so.1]
 0x0000000000000001 (NEEDED)             Shared library: [libnccl.so.2]
 0x0000000000000001 (NEEDED)             Shared library: [libcurand.so.10]
 0x0000000000000001 (NEEDED)             Shared library: [libcublas.so.12]
 0x0000000000000001 (NEEDED)             Shared library: [libcublasLt.so.12]
 0x0000000000000001 (NEEDED)             Shared library: [libgcc_s.so.1]
 0x0000000000000001 (NEEDED)             Shared library: [libm.so.6]
 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]
 0x0000000000000001 (NEEDED)             Shared library: [ld-linux-x86-64.so.2]
```

`PT_INTERP` (verbatim): `[Requesting program interpreter: /lib64/ld-linux-x86-64.so.2]`
(standard — this part is compliant).

Required `GLIBC_*` symbol versions (`readelf -V`, full set):
`2.2.5, 2.3, 2.3.2, 2.3.4, 2.4, 2.5, 2.7, 2.9, 2.10, 2.14, 2.15, 2.16, 2.17,
2.18, 2.25, 2.27, 2.28, 2.29, 2.30, 2.32, 2.33, 2.34, 2.35` →
**max `GLIBC_2.35`** (Ubuntu 22.04 baseline — the glibc ceiling itself would
pass; the failures are all `DT_NEEDED`).

`verify-elf` (unmodified, frozen), `--class driver-dependent --backend cuda
--glibc-max 2.35 --arch x86_64` — **FAIL, rc=1** (verbatim):

```text
verify-elf: FAIL class=driver-dependent file=mistralrs-cuda/mistralrs
ERROR: DT_NEEDED 'libcudart.so.12' is not in the cuda allowlist
ERROR: DT_NEEDED 'libstdc++.so.6' is not in the cuda allowlist
ERROR: DT_NEEDED 'libnccl.so.2' is not in the cuda allowlist
ERROR: DT_NEEDED 'libcurand.so.10' is not in the cuda allowlist
ERROR: DT_NEEDED 'libcublas.so.12' is not in the cuda allowlist
ERROR: DT_NEEDED 'libcublasLt.so.12' is not in the cuda allowlist
ERROR: DT_NEEDED 'libgcc_s.so.1' is not in the cuda allowlist
```

(Also re-run with `--glibc-max 2.39`: identical 7 errors — the glibc ceiling
is not the blocker; `libcuda.so.1`, `libm.so.6`, `libc.so.6`,
`ld-linux-x86-64.so.2` are in the allowlist and pass.)

Clean-runtime probes (`docker run --rm`, bare `ubuntu:22.04`, no CUDA
toolkit, no driver):

```text
$ docker run --rm -v .../mistralrs-cuda:/p ubuntu:22.04 /p/mistralrs --version
/p/mistralrs: error while loading shared libraries: libcuda.so.1: cannot open shared object file: No such file or directory   (RC=127)
```

`libcuda.so.1` is a hard `DT_NEEDED` (not `dlopen`), so on any host without
the NVIDIA driver the binary **fails at load time** — there is no graceful
"backend unavailable" path (contrast: ARCHITECTURE.md §5 prefers volk-style
dynamic discovery for Vulkan).

With the host driver library mounted (`/run/opengl-driver/lib/libcuda.so.1`,
driver 620.85.02, copied dereferenced into the container) and the bundled
`./lib/` resolved via `RUNPATH $ORIGIN/lib`:

```text
$ docker run --rm -v .../mistralrs-cuda:/p -v .../driverlib:/driverlib:ro -e LD_LIBRARY_PATH=/driverlib ubuntu:22.04 /p/mistralrs --version
mistralrs 0.9.5
$ ... /p/mistralrs serve --help
Start HTTP/MCP server and (optionally) the UI at /ui
Usage: mistralrs serve [OPTIONS] [COMMAND]
...
```

So the binary **does run on bare Ubuntu 22.04 with no CUDA toolkit** — but
only with (a) the host NVIDIA driver present and (b) the five bundled
NVIDIA SDK shared libraries it carries in `./lib/`. Real inference was not
attempted: the artifact already failed the ELF gate, and the 0G inference
gate applies only to compliant artifacts.

**Verdict: BLOCKED.** Independent, compounding gaps:

1. Ships 5 NVIDIA SDK shared libraries (`libcudart`, `libcublas`,
   `libcublasLt`, `libcurand`, `libnccl`) — ARCHITECTURE.md §5: "The GPU
   exception covers the OS driver boundary, not arbitrary SDK libraries.
   Link engine code, ggml, C++ runtime and compute libraries statically.
   Do not ship driver libraries." and §5 CUDA: "link `libcudart_static`,
   `libcublas_static` and `libcublasLt_static` where permitted. If required
   static linkage or redistribution is infeasible, withhold the package."
2. Dynamic `libstdc++.so.6` + `libgcc_s.so.1` (policy requires static C++
   runtime linkage — same rationale as `recipes/llama.cpp/cuda12.toml`'s
   `-static-libstdc++ -static-libgcc`).
3. `libnccl.so.2` — NCCL is a shared communication library; our `cuda12`
   build recipe explicitly sets `GGML_CUDA_NCCL=OFF` for exactly this reason.
4. **No `LICENSE` file in the upstream tarball.** Even if the ELF passed,
   `recipe-schema.md` §5.4 requires non-empty `license_files` and
   `build/drivers/prebuilt.sh` fails closed: "license file 'LICENSE' not
   found in the prebuilt archive". A `mode = "prebuilt"` recipe cannot be
   staged cleanly from this asset today.

### 2.2 CPU asset `mistralrs-cpu-x86_64-unknown-linux-gnu.tar.gz` (re-verified)

Independently re-downloaded and re-verified (facts match
`3B-mistralrs-audit-report.md` §3 exactly):

| Fact | Value |
| --- | --- |
| Asset bytes / SHA-256 | 36,346,799 / `9b542da90b6541abd599ff275e3246fa6e144885bdcd67d1f0aefdba1729f7b5` |
| Archive contents | `./mistralrs` only — **no LICENSE, no `.so`** |
| Executable | 114,626,296 bytes, SHA-256 `16dd96005ef8e663104512c033a295b5cd3dc71ab3cb5c31bfebe353f4c11ab8` |
| ELF | `DYN` PIE, `PT_INTERP /lib64/ld-linux-x86-64.so.2`, no RPATH/RUNPATH |
| `DT_NEEDED` (4) | `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2` |
| Max `GLIBC` | 2.35 |

`verify-elf --class fully-static --arch x86_64` — **FAIL, rc=1** (verbatim):

```text
verify-elf: FAIL class=fully-static file=mistralrs-cpu/mistralrs
ERROR: fully-static binary must have zero DT_NEEDED entries, found 4: libgcc_s.so.1 libm.so.6 libc.so.6 ld-linux-x86-64.so.2 
ERROR: fully-static binary must not have a PT_INTERP program header (found: /lib64/ld-linux-x86-64.so.2)
```

**Verdict: BLOCKED** (unchanged from 3B): dynamic glibc PIE; a CPU binary
has no compliance path under the two linkage classes (`driver-dependent`
requires a cuda/vulkan backend); no LICENSE in the archive either. The
engine keeps `mode = "build"` (`recipes/mistral.rs/cpu-generic.toml`).

## 3. Candidates 2–4

### 3.1 Candidate 2 — `ggml-org/llama.cpp` b13435 (latest release with Linux assets)

**Vulkan:** `llama-b13435-bin-ubuntu-vulkan-x64.tar.gz` — 29,285,949 bytes,
SHA-256 `ee501b9984abf969c13f98bf05b71046f8d15020fcf7049af11bc17769afc2e4`.
63 archive entries; **39 `.so` entries = 29 distinct shared objects + 10
symlinks** (`libggml*.so`, `libllama*.so`, `libmtmd.so` version chains —
`tar -tvzf` confirms the `.so`/`.so.1`/`.so.1.3.0` names are symlinks, e.g.
`libggml.so -> libggml.so.1 -> libggml.so.1.3.0`). `LICENSE` **is** present.

`llama-server` (`file`): `ELF 64-bit LSB pie executable, x86-64, ...
dynamically linked, interpreter /lib64/ld-linux-x86-64.so.2, ... for GNU/Linux
3.2.0, not stripped`. `readelf -d`:

```text
 0x0000000000000001 (NEEDED)             Shared library: [libllama-server-impl.so]
 0x0000000000000001 (NEEDED)             Shared library: [libstdc++.so.6]
 0x0000000000000001 (NEEDED)             Shared library: [libgcc_s.so.1]
 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]
 0x000000000000001d (RUNPATH)            Library runpath: [$ORIGIN]
```

`PT_INTERP`: `/lib64/ld-linux-x86-64.so.2` (standard). Max `GLIBC`: **2.34**
(`GLIBC_2.2.5 … 2.34`).

`verify-elf --class driver-dependent --backend vulkan --glibc-max 2.35
--arch x86_64` — **FAIL, rc=1** (verbatim):

```text
verify-elf: FAIL class=driver-dependent file=llama-vulkan/llama-b13435/llama-server
ERROR: DT_NEEDED 'libllama-server-impl.so' is not in the vulkan allowlist
ERROR: DT_NEEDED 'libstdc++.so.6' is not in the vulkan allowlist
ERROR: DT_NEEDED 'libgcc_s.so.1' is not in the vulkan allowlist
```

**CUDA:** `llama-b13435-bin-ubuntu-cuda-12.8-x64.tar.gz` — 243,208,307
bytes, SHA-256
`1d675766960981da835b23a5ef0031a2d86992b3782572a0123f34157f18ac52`. Same
structure: 63 entries, **39 `.so` entries / 29 distinct** (with
`libggml-cuda.so` in place of `libggml-vulkan.so`), `LICENSE` present.
`llama-server` has the **identical** 4 `DT_NEEDED` entries and `RUNPATH
[$ORIGIN]`, standard `PT_INTERP`, max `GLIBC` **2.34**.

`verify-elf --class driver-dependent --backend cuda --glibc-max 2.35
--arch x86_64` — **FAIL, rc=1** (verbatim):

```text
verify-elf: FAIL class=driver-dependent file=llama-cuda/llama-b13435/llama-server
ERROR: DT_NEEDED 'libllama-server-impl.so' is not in the cuda allowlist
ERROR: DT_NEEDED 'libstdc++.so.6' is not in the cuda allowlist
ERROR: DT_NEEDED 'libgcc_s.so.1' is not in the cuda allowlist
```

**Definitive confirmation:** yes — the upstream Vulkan **and** CUDA releases
ship the same shared-`.so` plugin bundle as the CPU tarball (29 distinct app
shared objects each; `llama-server` is a thin stub whose only app dependency
is `libllama-server-impl.so`, resolved via `RUNPATH $ORIGIN`). This matches
the frozen `recipe-schema.md` §11 note ("upstream llama.cpp Linux releases
currently ship 30+ shared `.so` files"). Additionally, the 10 symlink entries
per tarball would be **rejected by `build/drivers/prebuilt.sh`'s strict
extraction** ("unexpected symlink archive entry rejected") even if the
linkage were compliant — a second, independent blocker.

**Verdict: BLOCKED for both variants.** llama.cpp remains `mode = "build"`
(`cpu-generic`/`cpu-avx2` P0; `cuda12` 0E; `vulkan` P1).

### 3.2 Candidate 3 — `LostRuins/koboldcpp` v1.126.2 `koboldcpp-linux-x64-nocuda`

| Fact | Value |
| --- | --- |
| Asset bytes / SHA-256 | 109,352,008 / `cbb0007d7b96ae6dc030af947601cf30f3ac1128f1c08eea9f6f96e80b1ea269` |
| Form | **raw single ELF asset** (no archive) |

`file`:

```text
koboldcpp-linux-x64-nocuda: ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), dynamically linked, interpreter /lib64/ld-linux-x86-64.so.2, for GNU/Linux 2.6.32, stripped
```

`readelf -d` (all dynamic deps):

```text
 0x0000000000000001 (NEEDED)             Shared library: [libdl.so.2]
 0x0000000000000001 (NEEDED)             Shared library: [libpthread.so.0]
 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]
 0x000000000000000f (RPATH)              Library rpath: [$ORIGIN/../../../../..]
```

`PT_INTERP`: `/lib64/ld-linux-x86-64.so.2`. Required `GLIBC_*`:
`2.3, 2.3.4, 2.4, 2.7, 2.14` → **max `GLIBC_2.14`** (very old baseline).

**Is it a compiled static ELF or a self-extracting bundle? Definitively the
latter — a PyInstaller 6.10.0 onefile bundle.** 100% honest evidence:

- `strings`: `pyinstaller-6.10.0.dist-info/...`, `_MEIPASS`, `_MEIXXXXH`,
  `_pyinstaller_pyz`, `PYINSTALLER_RESET_ENVIRONMENT`,
  `PYINSTALLER_STRICT_UNPACK_MODE`, `PYINSTALLER_SUPPRESS_SPLASH_SCREEN`,
  `Could not load PyInstaller's embedded PKG archive from the executable`,
  `Py_Initialize`, `libpython3.8.so.1.0`.
- ELF section table carries a non-standard **`pydata`** section (PyInstaller
  cookie/payload).
- Live runtime proof in bare `ubuntu:22.04` (process running):

```text
/tmp/_MEIMdO8TG/            <- extracted at startup
  koboldcpp_common.so  koboldcpp_default.so  koboldcpp_failsafe.so
  koboldcpp_noavx2.so  koboldcpp_vulkan.so  koboldcpp-launcher
  koboldcpp.py  base_library.zip  customtkinter/  jinja2/  ...
  libpython3.8.so.1.0  libXau.so.6  libbz2.so.1.0  lib-dynload/*.so ...
--- .so count in _MEI: 91
```

`verify-elf` results (verbatim):

```text
$ verify-elf --class fully-static --arch x86_64 koboldcpp-linux-x64-nocuda
verify-elf: FAIL class=fully-static file=koboldcpp-linux-x64-nocuda
ERROR: fully-static binary must have zero DT_NEEDED entries, found 3: libdl.so.2 libpthread.so.0 libc.so.6 
ERROR: fully-static binary must not have a PT_INTERP program header (found: /lib64/ld-linux-x86-64.so.2)
ERROR: fully-static binary must not have DT_RPATH (found: [$ORIGIN/../../../../..)
RC=1

$ verify-elf --class driver-dependent --backend cuda --glibc-max 2.35 --arch x86_64 koboldcpp-linux-x64-nocuda
verify-elf: PASS class=driver-dependent backend=cuda arch=x86_64
  file:  koboldcpp-linux-x64-nocuda
  ELF:   ELF64 Advanced Micro Devices X86-64 executable
  DT_NEEDED entries: 3
  PT_INTERP: /lib64/ld-linux-x86-64.so.2
  max required GLIBC version: 2.14 (limit: 2.35)
```

**The mechanical `driver-dependent` PASS is a FALSE POSITIVE and must not be
acted on.** The outer ELF's 3 `DT_NEEDED` entries happen to sit inside the
allowlist, but ARCHITECTURE.md §5 is explicit: "**No application shared
libraries may be shipped or loaded**, including backend plugins" and
"`DT_NEEDED` cannot reveal `dlopen`: inspect runtime library loads in a
clean environment". This binary ships and loads 91 shared objects (the entire
Python 3.8 runtime + `koboldcpp_*.so` backend plugins) unpacked into
`/tmp/_MEI*` at runtime. It also cannot be honestly labeled `driver-dependent`
for either backend: this is the **nocuda CPU-only** build (the release's
`koboldcpp-linux-x64`, 668,218,528 bytes, and `-cuda11/12` variants were not
probed — same PyInstaller packaging, larger bundles).

**Verdict: BLOCKED.** This is the audit's clearest demonstration that the
`verify-elf` `DT_NEEDED` allowlist alone is necessary but **not sufficient**;
the 0G clean-runtime library-load inspection gate is load-bearing and must
run for every prebuilt candidate before any `driver-dependent` label.

### 3.3 Candidate 4 — quick checks (llamafile, ollama)

**`Mozilla-Ocho/llamafile` 0.10.7** — asset `llamafile-0.10.7`,
367,091,253 bytes, SHA-256
`fc6c53ebb362257d3a87df0c20e424381b16bf0d790e4e25aa64e32adfe3e9a5`.
Honest APE status check (downloaded and inspected):

- `file`: `DOS/MBR boot sector; partition 1 : ID=0x7f, ...` — starts with
  `MZ`, **not an ELF executable**.
- Embedded ZIP: first local file header at offset 45,326,002; EOCD at
  367,091,231. Embedded self-extraction shell script found in strings
  (`dd if="$o" skip=... | gzip -dc >"$t.$$"`), plus `llamafile v0.10.7 - run
  LLMs locally` usage text.
- ZIP member count: 195, of which **4 are shared libraries**: `ggml-cuda.so`,
  `ggml-vulkan.so` (Linux) and `ggml-cuda.dll`, `ggml-vulkan.dll` (Windows);
  remainder are llama.cpp sources, Cosmopolitan artifacts (`.cosmo`,
  `.symtab.*`) and zoneinfo.

It is a self-extracting bundle that ships and unpacks shared libraries at
runtime — not a static/self-contained executable. **Verdict: BLOCKED** (no
deeper ELF inspection applicable; no download beyond the asset itself).

**`ollama/ollama` v0.40.24** — API-level check only (no multi-GB download).
Linux assets are exclusively `tar.zst` bundles: `ollama-linux-amd64.tar.zst`
(1,727,167,319 B), `-rocm` (1,086,132,695 B), `-mlx` (1,122,355,004 B),
`ollama-linux-arm64.tar.zst` (1,795,222,095 B), `-jetpack6` (289,998,181 B),
plus `install.sh`/`install.ps1`/`sha256sum.txt`. **No raw single-binary Linux
asset exists.** Not downloaded, so no ELF-level claims are made here; the
bundle layout (`bin/ollama` + `lib/*.so` runtime libraries) is well known but
unverified by this audit. **Verdict: no promising candidate at API level.**

## 4. Owner decision callouts (exact trade-offs — no unilateral action taken)

### 4.1 mistral.rs CUDA (`cuda128-sm86`): closest miss, still blocked on three independent gaps

The binary is a **single executable** (zero app `.so`) with a standard
`PT_INTERP`, `RUNPATH $ORIGIN/lib`, max `GLIBC_2.35`, and its only driver
dependency `libcuda.so.1` is inside the allowlist. It fails because of:

| Gap | Exact fact | Frozen-doc anchor |
| --- | --- | --- |
| SDK libs shipped | 5 `.so` in `./lib/`: `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`, `libcurand.so.10`, `libnccl.so.2` — all in `DT_NEEDED` | §5: "Do not ship driver libraries"; "link ... compute libraries statically"; CUDA rule: static `libcudart_static`/`libcublas_static`/`libcublasLt_static` "where permitted. If ... infeasible, withhold the package" |
| C++ runtime dynamic | `libstdc++.so.6`, `libgcc_s.so.1` in `DT_NEEDED` | §5: link "C++ runtime ... statically" |
| LICENSE missing from tarball | archive contains only `./mistralrs` + `./lib/*.so`; `license_files` is REQUIRED non-empty (§5.4) and `prebuilt.sh` fails closed if a license file is absent from the archive | `recipe-schema.md` §5.4/§5.5 |

Options for the owner (recommendation first):

1. **Keep `mode = "build"`** (current state; recommended): the cargo driver +
   0E old-glibc container qualification produces a compliant static-linked
   artifact under our own control. No contract changes.
2. Approve a targeted contract update (SDK-library allowlist for this one
   asset + license sourcing outside the archive, e.g. from the pinned repo
   tarball). This contradicts the frozen §5 static-linkage sentence and
   `prebuilt.sh`'s license-from-archive semantics; it would also mean
   accepting `libnccl.so.2` (multi-GPU comm lib our build recipe explicitly
   disables). Not recommended.
3. Upstream request: ask mistral.rs to ship `LICENSE` in release tarballs
   and/or a statically-linked compute build. Cheap, no contract change, and
   the LICENSE gap alone blocks staging today regardless of linkage.

### 4.2 koboldcpp: mechanical `verify-elf` PASS on a PyInstaller bundle

No contract change is proposed — this is evidence that the existing gate
design is correct: `DT_NEEDED` allowlisting cannot see runtime unpacking
(§5: "`DT_NEEDED` cannot reveal `dlopen`"). The 0G clean-runtime load
inspection must remain mandatory for every prebuilt candidate. Recorded here
so no future agent mistakes the mechanical PASS for compliance.

### 4.3 llama.cpp: frozen note re-confirmed empirically

Both the Vulkan and CUDA upstream tarballs ship 29 distinct app shared
objects (plus symlinks that `prebuilt.sh` would reject anyway). The frozen
`recipe-schema.md` §11 statement ("30+ shared `.so` files") stands; the
engine remains `mode = "build"` for every variant.

## 5. Negative results and what was NOT done

- **No `mode = "prebuilt"` recipe was authored** — no audited binary passed
  `verify-elf` cleanly, so the `recipes/` ownership condition was not met.
- No `verify-elf.sh`, allowlist, frozen doc or contract was modified.
- Real-inference gates (0G) were not run on any candidate: all failed the
  ELF gate first, and inference verification applies to compliant artifacts.
- koboldcpp CUDA/full variants (`koboldcpp-linux-x64`, 668 MB; `-cuda11/12`,
  `-oldpc`) were not downloaded — same PyInstaller packaging family as the
  audited nocuda asset; recorded as unprobed.
- ollama was not downloaded (API-level check only, stated as such).
- All downloaded artifacts (~4.2 GB in `/tmp/opencode/prebuilt-audit/`)
  were deleted after evidence capture; disk space verified recovered.

## 6. Reproduction

Every number above came from, in order: GitHub API asset queries
(`api.github.com/repos/{EricLBuehler/mistral.rs,ggml-org/llama.cpp,LostRuins/koboldcpp,Mozilla-Ocho/llamafile,ollama/ollama}/releases/...`),
`curl -fsSL` downloads, `sha256sum`, `tar -tzf`/`-tvzf`, `file`,
`readelf -h/-d/-l/-V`, the unmodified `verify-elf` from
`nix develop --command`, `strings`/section-table inspection, and
`docker run --rm ... ubuntu:22.04` probes (bare, driver-mounted, and
live-`/tmp`-inspection for koboldcpp). All ran inside
`nix develop --command ...` on 2026-12-18.
