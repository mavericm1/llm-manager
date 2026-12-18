# Niko1221/Strata v0.2.34 (`strata-engine` 0.1.84) — audit proof & integration verdict

Workstream: **Step C** — audit & integrate `Niko1221/Strata` `v0.2.34` /
`strata-engine-0.1.84` as a candidate `prebuilt-upstream` engine + dedicated
`strata` adapter. Date: 2026-12-18 · Host: NixOS x86_64, RTX 3090, Docker
available. All commands ran via `nix develop --command ...` per
`AGENTGUIDE.md` §2, strictly in the foreground. All downloads happened in
`/tmp/opencode/strata-audit/` (**deleted before commit**). `ARCHITECTURE.md`
/ `AGENTGUIDE.md` untouched (mode 444, SHA-256 pins in `flake.nix` verify
under `nix flake check`); `flake.nix`, `go.mod` and every frozen contract
untouched. **GPU hygiene:** every container probe ran with `--network none`
and no GPU/driver mounts — no CUDA context was ever created and the user's
Qwen4 `llama-server` on the RTX 3090 was never touched (re-verified alive
and VRAM-unchanged after the audit).

## 1. Executive summary — HONESTY GATE HELD: integration NOT performed

| Item | Value |
| --- | --- |
| Upstream | `Niko1221/Strata` (MIT), release `v0.2.34`, engine `strata-engine` 0.1.84 |
| Tag → commit | annotated tag `dcfc26ac607f8c44bc1d4879bd8611eaa8d5c231` → commit `eb6613fa60b2cf8ce565bd240950988ff67baf22` |
| CUDA 12 asset | `strata-engine-0.1.84-linux-x86_64-cuda-cuda12.tar.gz`, 865,142,529 bytes, SHA-256 `222fa2d30899b44011e771a5b18c25b0f146fb2fe61e1be1a4e1830a04ff8620` (verified against the official `SHA256SUMS.txt`) |
| SYCL asset | `strata-engine-0.1.84-linux-x86_64-sycl.tar.gz`, 194,636,931 bytes, SHA-256 `ccb217c53d7a9ce7961321833891ef2531dd9176c682b179477434f487f506d2` (verified) |
| Control asset (architecture audit) | `strata-control-0.1.84-linux-x86_64.tar.gz`, 96,857,790 bytes, SHA-256 `31dba1e9187041191e783fcfb5c0c9c1e65d96351fcad913d6f6f0851fc609c7` (verified) |
| ELF gate | `verify-elf --class prebuilt-upstream --backend cuda --glibc-max 2.35`: **PASS** (the binary is ELF-compliant) |
| OpenAI HTTP server | **ABSENT — the engine is NOT a standalone OpenAI HTTP server** |
| Verdict | **Integration held back** (AGENTGUIDE.md §4 honesty gate). No `recipes/strata/`, no `internal/engines/adapters/strata/`, no `cmd/llmmgr/app.go` change, no README/quickstart change. This document is the entire deliverable. |

**Why:** `strata-engine` is an internal **batch token-generation worker**,
not a server. It has no tokenizer, no HTTP listener and no OpenAI endpoints;
it consumes **pre-tokenized token IDs** and a Strata-specific **model pack
directory**. The OpenAI/Anthropic-compatible HTTP API (the part our frozen
runtime-adapter contract requires) lives in a **Python server**
(`serve/server.py`, 10,677 lines) shipped inside the separate
`strata-control` bundle together with a **bundled CPython 3.12.15 runtime
and ~20 pip packages**. Driving the engine therefore requires the whole
Python control plane — which violates the `prebuilt-upstream` policy
(ARCHITECTURE.md §5: "never Python/PyTorch") and the one-executable engine
model of the frozen adapter contract. Forcing a `strata` adapter would mean
inventing an unsupported engine shape; per the workstream brief and
AGENTGUIDE.md §4 the exact facts are recorded here instead.

## 2. Upstream identity (pinned commit)

`v0.2.34` is an **annotated** tag. Resolved via
`nix develop --command git ls-remote --tags
https://github.com/Niko1221/Strata.git refs/tags/v0.2.34 refs/tags/v0.2.34^{}`:

```
dcfc26ac607f8c44bc1d4879bd8611eaa8d5c231  refs/tags/v0.2.34          (tag object)
eb6613fa60b2cf8ce565bd240950988ff67baf22  refs/tags/v0.2.34^{}       (commit)
```

The pinned commit for any future recipe would be
`eb6613fa60b2cf8ce565bd240950988ff67baf22`. The release's own
`engine-component.json` records `build_id: "debef41f5c88+cuda12.9"` (CUDA
build) / `"debef41f5c88-oneapi2026.1.1"` (SYCL build) — upstream's internal
build identifier, distinct from the git tag commit.

## 3. Asset acquisition & verification

Downloaded with `curl -fsSL --proto '=https'` from
`https://github.com/Niko1221/Strata/releases/download/v0.2.34/...` and
verified with `sha256sum -c` against the official release asset
`SHA256SUMS.txt` (itself downloaded from the same release):

| Asset | Size (bytes) | SHA-256 | `sha256sum -c` |
| --- | --- | --- | --- |
| `strata-engine-0.1.84-linux-x86_64-cuda-cuda12.tar.gz` | 865,142,529 | `222fa2d30899b44011e771a5b18c25b0f146fb2fe61e1be1a4e1830a04ff8620` | **OK** |
| `strata-engine-0.1.84-linux-x86_64-sycl.tar.gz` | 194,636,931 | `ccb217c53d7a9ce7961321833891ef2531dd9176c682b179477434f487f506d2` | **OK** |
| `strata-control-0.1.84-linux-x86_64.tar.gz` | 96,857,790 | `31dba1e9187041191e783fcfb5c0c9c1e65d96351fcad913d6f6f0851fc609c7` | **OK** |

`SHA256SUMS.txt` additionally lists CUDA 13, four HIP (RX 6000/7900/9070,
Strix Halo "halo"), Metal (macOS arm64) and Windows variants of both engine
and `strata-q4-lite` packs, plus the desktop-app installers, an update feed
(`strata-feed.json` + `.sig`) and `latest.json`. The HIP/Metal/Windows
variants were **not** downloaded (out of scope); their existence is recorded
here for completeness.

## 4. CUDA 12 archive layout & ELF audit

### 4.1 Tar layout (`tar -tzf`): flat, 10 entries, no wrapper directory

| Member | Size (bytes) | SHA-256 (measured; matches `engine-component.json`) |
| --- | --- | --- |
| `strata` (executable) | 589,836,056 | `6d407e2dac7080b729ae42ff548207c78dc0d2e33af6148589c59fa034dc61f7` ✓ |
| `strata-vision` (vision/embedding helper) | 1,704,648 | `e7202b69c6c37b6d8017a826df7112721394fb4283b7d02b282f21ca88d8cccc` ✓ |
| `libcudart.so.12` (CUDA 12.9 runtime) | 741,088 | `256e6409e4f06f618e1fb53d4844a6b81cdded1013afa8ade40c22f99eb133b7` ✓ |
| `libcublas.so.12` | 105,140,976 | `5757ab5839fb4f203ca47ecb336110d10f4a5606b1e097f195fbca89774569e2` ✓ |
| `libcublasLt.so.12` | 749,210,000 | `2c9006a75c74b3bea2dc7ae2ec38ab038b0e45ea02cb4b717a915e8a5796acb1` ✓ |
| `BUILD.json`, `engine-component.json`, `SYSTEM-LIBS.txt` | — | provenance |
| `licenses/nvidia-cuda-runtime.txt`, `licenses/strata-static-components.txt` | — | license texts (CUDA runtime EULA; static-component notices incl. Zstd BSD-3-Clause) |

No symlinks, no `lib/` subdirectory — the bundled CUDA runtime sits beside
the executable (found via `RUNPATH $ORIGIN`). `engine-component.json` is
ed25519-signed by upstream (`key_id: 5d1bc23abbeffd0d`) and declares:
`backend: "cuda"`, `archs: [sm_60, sm_61, sm_70, sm_75, sm_80, sm_86,
sm_89, sm_120, compute_89]`, `min_driver.nvidia: "575.51"`,
`entrypoint: "strata"`, `variant: "cuda12"`. `BUILD.json`: CUDA 12.9,
archs `60;61;70;75;80;86;120;89`, `portable: true`. `SYSTEM-LIBS.txt`
(upstream's own host-dependency record): `libc.so.6, libdl.so.2,
libgcc_s.so.1, libm.so.6, libpthread.so.0, librt.so.1, libstdc++.so.6`.

### 4.2 `readelf` facts (`strata`, and identically `strata-vision`)

- ELF64 x86-64, DYN (PIE); `PT_INTERP` exactly
  `/lib64/ld-linux-x86-64.so.2`; `RUNPATH [$ORIGIN]`; no `RPATH`; zero
  `/nix/store` references anywhere.
- `DT_NEEDED` (7): `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`
  (all bundled in-archive) + `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`,
  `libc.so.6` (host base). The NVIDIA driver interface `libcuda.so.1` is
  **not** a `DT_NEEDED` — it is `dlopen`ed by `libcudart.so.12` at runtime
  (string present in the binary), which is the allowlisted host-driver
  pattern for `backend = "cuda"`.
- Bundled `.so`s: `RUNPATH [$ORIGIN]`, only host-base `DT_NEEDED`
  (`libc`, `libm`, `libdl`, `libpthread`, `librt`, `libstdc++`,
  `libgcc_s`, the loader) plus each other (`libcublas → libcublasLt`).
- Max required `GLIBC_*` (`readelf -V`): **2.34** on `strata` /
  `strata-vision`; 2.17 (`libcudart`, `libcublas`), 2.27 (`libcublasLt`) —
  an Ubuntu 22.04 (glibc 2.35) baseline would suffice.

### 4.3 `verify-elf` gate — PASS (recorded for completeness)

```
nix develop --command verify-elf --class prebuilt-upstream --backend cuda \
  --glibc-max 2.35 --arch x86_64 --package-root <extracted-tree> <tree>/strata
verify-elf: PASS class=prebuilt-upstream backend=cuda arch=x86_64
  DT_NEEDED entries: 7
  PT_INTERP: /lib64/ld-linux-x86-64.so.2
  max required GLIBC version: 2.34 (limit: 2.35)
```

The binary is ELF-compliant for `prebuilt-upstream`. **This gate alone does
not qualify an engine** — see §5.

### 4.4 Device-code (fatbin) coverage — measured from the 571,805,768-byte `.nv_fatbin`

Parsed directly (objcopy dump + ELF/zlib forensics; no cuobjdump needed):

- **612 SASS cubins** (ELF `e_machine = 190`, `ET_EXEC`), distributed by
  `e_flags` SM byte: `sm_60` × 77, `sm_61` × 77, `sm_70` × 77, `sm_75` × 77,
  `sm_80` × 76, `sm_86` × 76, `sm_89` × 76, `sm_120` × 76 (the `sm_120`
  cubins carry `e_flags` `0x06007802`/`0x0a007802` — `0x78` = 120 in the
  shifted encoding for 3-digit SMs). This matches the signed
  `engine-component.json` arch list exactly.
- **PTX**: 80 uncompressed PTX modules with `.target sm_89` (i.e.
  `compute_89` — the only PTX target upstream declares), plus 6
  compressed (custom LZ-style) `.target sm_XX` blobs per architecture
  (sm_60 … sm_120) observed in the fatbin. The signed manifest declares
  only `compute_89`; the extra compressed blobs are recorded as an observed
  fact, not treated as verified JIT targets.
- A recipe (had integration proceeded) would have recorded
  `sm_targets = ["60","61","70","75","80","86","89","120"]`,
  `ptx_targets = ["89"]`, `toolkit_version = "12.9"`,
  `min_driver_version = "575.51"` (CUDA 12.9 GA-era floor per upstream's
  own manifest).

## 5. CLI / API discovery — the engine is a worker, NOT an OpenAI HTTP server

All probes ran the unpatched binary inside `docker run --rm --network none
-v <tree>:/pkg:ro ubuntu:22.04` (no GPU mounts, no CUDA context).

### 5.1 Live binary facts

- `strata --version` → `strata 0.1.84`.
- `strata --help` → the only interface is
  `strata generate --pack DIR --tokens "1,2,3" [options]`:
  - `--pack DIR` — "the pack directory (default pack/full)": a
    **Strata-specific model pack**, not a GGUF file;
  - `--tokens LIST` / `--tokens-file PATH` — the prompt as
    **pre-tokenized token IDs**; running with no arguments prints
    `strata generate: --tokens is required (this build has no tokenizer;
    see the header of src/program/generate.cpp)` — **the engine has no
    tokenizer at all**;
  - there is **no `--model` flag** (`unknown argument: --model`), **no
    subcommands** (`unknown argument: serve`, `unknown argument: help`,
    `unknown argument: generate`), **no `--host`/`--port` flags**;
  - a `--serve` mode exists but is a **stdin/stdout line-protocol worker**
    (probed: `echo 'GEN 1' | strata --serve` proceeds past argument
    validation into model/memory setup — it never listens on a socket);
  - hundreds of low-level knobs (`--kv fp16|int8|q4_0|k8v4`,
    `--ple-*`, `--native-*`, `--mtp*`, `--spec*`, `--batch/--slots`, …)
    confirm a compute-worker role, not a server.
- **Zero HTTP/OpenAI strings**: `strings -a strata | grep -E
  '/v1/(chat|completions|models|embeddings)|OpenAI|openai'` → **no
  matches**. There is no `/health`, `/v1/models`,
  `/v1/chat/completions`, `/v1/completions` or `/v1/embeddings` endpoint
  to probe.
- `strata-vision` is a helper binary (`unknown argument --help`); per
  upstream docs it produces image embeddings for the Python server.

### 5.2 Where the OpenAI API actually lives (upstream source, pinned commit)

- Upstream `AGENTS.md` (at `eb6613fa`): "The engine and the server (`src/`,
  `include/`, … for the C++/CUDA/HIP/SYCL/Metal engine; **`serve/` for the
  Python server with an OpenAI- and Anthropic-compatible API** and a web
  page)". The desktop app and `strata launch` (Terminal) orchestrate both.
- `strata-control-0.1.84-linux-x86_64.tar.gz` (verified above) is a
  **Python bundle**: `BUNDLE.json` records a bundled **CPython 3.12.15**
  runtime (sha256 `5864001b…`) plus ~20 pip-installed packages (numpy,
  textual, requests, pillow, …) and 6,494 files including `serve/`
  (`server.py` — 10,677 lines — plus `openai_api.py`, `anthropic_api.py`,
  `http_api.py`), `strata_cli/`, `strata_control/`, tokenizer/dialect
  modules and model-pack data.
- `serve/server.py` (pinned commit) states the architecture explicitly:
  - "OpenAI and Anthropic endpoints over any engine that maps **token ids
    to tokens**"; "The engine boundary is
    `Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of
    token ids`"; the server "talks to it over **stdin/stdout**".
  - It spawns the engine as `popen("the Strata engine", [exe, "--serve",
    *args], stdin=PIPE, stdout=PIPE, ...)` and speaks a line protocol
    (`GEN` / `GENI` / `BGENI` request heads, `ERR` lines).
  - Default serving address `http://127.0.0.1:8080` with
    `POST /v1/chat/completions`, `POST /v1/responses`,
    `POST /v1/messages` (`docs/AI_REFERENCE.md`) — served by **this
    Python process**, never by the `strata` binary.

### 5.3 Verdict against the frozen contracts

| Requirement | `strata-engine` reality | Verdict |
| --- | --- | --- |
| Standalone OpenAI HTTP server (runtime-adapter.md §7: `HealthCheck` on `/health`, `/v1/models`, `/v1/chat/completions`, …) | No HTTP listener at all; stdin/stdout token-ID worker | **FAIL** |
| GGUF model file sets (recipe `formats = ["gguf"]`; frozen 1A store) | Strata-specific **pack directory** + pre-tokenized IDs; no tokenizer; no `--model` | **FAIL** |
| One engine executable, sanitized env (ARCHITECTURE.md §7) | Requires the `strata-control` Python bundle (bundled CPython + pip packages) as the serving plane | **FAIL** |
| `prebuilt-upstream` linkage (ARCHITECTURE.md §5: "never Python/PyTorch") | The OpenAI layer **is** Python | **FAIL** |
| ELF gates (§4.3) | PASS | pass (necessary, not sufficient) |

Per the workstream brief's honesty gate ("If `strata-engine` turns out NOT
to be a standalone OpenAI HTTP server (e.g. if it's an internal worker
requiring `strata-control`) … DO NOT force a hack — record the exact facts
cleanly … and report to the manager"), **no recipe, adapter, registration
or documentation row was created**. `recipes/strata/`,
`internal/engines/adapters/strata/` and `cmd/llmmgr/app.go` are untouched.

## 6. SYCL asset — honest audit (no recipe; backend enum stays `cpu|cuda|vulkan`)

`strata-engine-0.1.84-linux-x86_64-sycl.tar.gz` (194,636,931 bytes) was
downloaded and audited for the record only:

- `strata` (84,512,856 bytes, SHA-256
  `592a002772d2dd176e35dd5433718d531d4a017c86c5901ba409dbd50848c48a`,
  matches the signed manifest): ELF64 PIE, `PT_INTERP`
  `/lib64/ld-linux-x86-64.so.2`, `RUNPATH [$ORIGIN]`, max GLIBC 2.34.
- **Bundles the entire Intel oneAPI/MKL runtime**: `libsycl.so.9`,
  `libmkl_core/intel_lp64/sequential/sycl_blas/sycl_lapack/sycl_dft/
  sycl_sparse/sycl_rng/sycl_stats/sycl_vm/sycl_data_fitting`, `libur_*`
  (Level Zero/OpenCL adapters), `libimf`, `libintlc`, `libirng`, `libsvml`,
  `libumf`, `libhwloc`, `libz`.
- **`DT_NEEDED` includes `libOpenCL.so.1` — a host dependency that is NOT
  bundled and NOT allowlisted** (the prebuilt-upstream GPU-driver allowlist
  covers `libcuda.so.1` / `libvulkan.so.1` only). `verify-elf
  --class prebuilt-upstream` would therefore FAIL on the driver-dependency
  rule even before any policy question.
- `BUILD.json`: `"portable": false`, oneAPI DPC++ 2026.1.1 (JIT from
  SPIR-V). `engine-component.json`: `backend: "sycl"`, `archs:
  ["intel-arc"]`, `min_driver: {}`.
- License texts in-archive include **`GPL-3.txt`** (libhwloc) and the Intel
  oneAPI proprietary-binary licenses — redistribution/publication concerns
  on top of everything else.

**Recommendation to the owner: do NOT approve a `sycl` backend.** Beyond
the frozen v1 enum (`backend` is strictly `cpu | cuda | vulkan`), the SYCL
asset fails the allowlist (`libOpenCL.so.1`), is marked non-portable, ships
GPLv3 + Intel proprietary binaries, and — decisively — suffers the same
§5 architectural blocker (the engine binary is still the token-ID worker;
the SYCL serving plane is the same Python `serve/`). The same reasoning
applies a fortiori to the `hip-*` release variants: `hip` is not a valid v1
enum value and no HIP asset was audited here.

## 7. What a future integration would require (for the manager)

1. Upstream would need to ship a **standalone OpenAI-compatible HTTP
   server executable** (no Python control plane), or our contracts would
   need an owner-approved amendment for a two-process engine shape
   (control plane + worker) — a frozen-contract change (1B), not something
   any subagent may do.
2. The model format would need to become consumable from a verified GGUF
   file set (today: Strata pack directories + pre-tokenized IDs; the
   `strata-q4-lite-*` release assets indicate packs are distributed
   separately per engine variant).
3. Re-audit from scratch at that point: new tag/commit pin, new asset
   digests, fresh `verify-elf` + live HTTP proofs.

Nothing in this audit weakens any gate: `verify-elf.sh`, `flake.nix`,
`go.mod`, the frozen contracts and the frozen docs are untouched, and no
`backend` enum value outside `cpu | cuda | vulkan` was introduced.

## 8. Cleanup & hygiene record

- `/tmp/opencode/strata-audit/` (≈1.1 GB of downloads + extracted trees)
  was **deleted completely before the commit**.
- The user's Qwen4 `llama-server` (RTX 3090, ~21.4 GiB) was never touched:
  every probe ran in `--network none` containers without GPU mounts; the
  server was re-checked alive with unchanged VRAM after the audit.
- Git: this workstream's only change is this evidence document.
