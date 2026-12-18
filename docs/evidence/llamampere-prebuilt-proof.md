# llamAmpere v0.9.1.1 — verified `prebuilt-upstream` engine proof

Workstream: **Step B** — audit & integrate `JakeATX/llamAmpere` `v0.9.1.1`
as a verified `prebuilt-upstream` engine (owner-approved Option 1
amendment, `ARCHITECTURE.md` §1/§4/§5). Date: 2026-12-18 · Host: NixOS
x86_64, RTX 3090 (compute cap 8.6), NVIDIA driver 620.85.02, glibc 2.44,
Docker 29.10.1 available. All commands ran via `nix develop --command ...`
/ `nix run .#llmmgr` per `AGENTGUIDE.md` §2, strictly in the foreground.
All downloads happened in `/tmp/opencode/llamampere-audit/` (deleted
before commit; ~4 GB of temp files freed). `ARCHITECTURE.md` /
`AGENTGUIDE.md` untouched (mode 444, SHA-256 pins in `flake.nix` still
verify under `nix flake check`); `flake.nix`, `go.mod` and every frozen
contract untouched. **GPU hygiene:** the user's Qwen4 `llama-server`
(~23.6 GiB of the RTX 3090) was never touched — the live smoke test ran
with `CUDA_VISIBLE_DEVICES=` (zero VRAM allocation) and the container
probes mounted the driver libraries read-only without creating any CUDA
context; the user's server was confirmed alive and unaffected afterwards.

**Method.** Real `curl` download of the official release asset + its
official `.sha256` file, exact triple SHA-256 verification, `tar -tvf`
inventory, `readelf -h/-d/-l/-V` on the executable and every bundled
`.so`, the exact `verify-elf --class prebuilt-upstream` gate, a live
`--help` flag-by-flag comparison against the `llama-server` v1 adapter,
the full `scripts/build-engine.sh` staging pipeline, live
`llmmgr engine install-prebuilt` + NixOS RPATH patch + `engine list`,
unpatched-binary execution inside a clean `ubuntu:22.04` container, and a
live CPU-offload HTTP inference smoke test.

## 1. Executive summary

| Item | Value |
| --- | --- |
| Engine | `llamAmpere` (github.com/JakeATX/llamAmpere — llama.cpp-derived, RTX 30-series / Ampere SM 86 specialization) |
| Release | `v0.9.1.1` (published 2026-12-18T14:52:47Z) |
| Tag → commit | annotated tag `8937a3d08327b98457b0ad811fd53395249bf135` → commit `18045cace8db0375cf79ba964064b924ecda79f1` |
| Asset | `llamampere-v0.9.1.1-linux-x86_64-cuda12-server.tar`, 1,953,761,280 bytes (uncompressed tar) |
| Asset SHA-256 | `0dadc837f8de342a6c004d4b3de426c3be37719d5d3ad004014eab3b43cc3af9` |
| Executable | `llama-server`, 26,320 bytes, SHA-256 `2b45d96e886e4007c5c7c38fd022cb750b2998e271a8a09bf73a9f9965500d3f` |
| Max GLIBC | 2.34 (executable) / 2.35 (whole tree) → `glibc_min = "2.35"` |
| `verify-elf --class prebuilt-upstream` | **PASS** (backend cuda, glibc-max 2.35) |
| Adapter | `llama-server` v1 — **100% flag-compatible**, no new adapter needed |
| Live proofs | build-stage ✓ · install-prebuilt + NixOS patch ✓ · Ubuntu 22.04 container ✓ · NixOS patched-binary inference ✓ |

Recipes: `recipes/llamAmpere/source.toml` +
`recipes/llamAmpere/prebuilt-cuda12-sm86.toml` (both pass
`validate-recipe.py` and `taplo check`).

## 2. Upstream identity (pinned commit)

`v0.9.1.1` is an **annotated** tag. Resolved three independent ways, all
agreeing on commit `18045cace8db0375cf79ba964064b924ecda79f1`:

1. `nix develop --command git ls-remote --tags
   https://github.com/JakeATX/llamAmpere.git refs/tags/v0.9.1.1
   refs/tags/v0.9.1.1^{}` → tag object
   `8937a3d08327b98457b0ad811fd53395249bf135`, dereferenced commit
   `18045cace8db0375cf79ba964064b924ecda79f1`.
2. GitHub API `repos/JakeATX/llamAmpere/git/ref/tags/v0.9.1.1` → object
   type `tag` (peeling required, as `ls-remote` showed).
3. The archive's own `COMMIT` file: `18045cace8db0375cf79ba964064b924ecda79f1
   v0.9.1.1` — the release binary itself records the same commit.

`.gitmodules` at that commit is the empty blob `e69de29...` (verified via
the GitHub API contents endpoint) → `submodules = []`.

## 3. Asset acquisition & verification

```
URL:    https://github.com/JakeATX/llamAmpere/releases/download/v0.9.1.1/llamampere-v0.9.1.1-linux-x86_64-cuda12-server.tar
Size:   1,953,761,280 bytes (matches the GitHub releases API asset size)
SHA256: 0dadc837f8de342a6c004d4b3de426c3be37719d5d3ad004014eab3b43cc3af9
```

The official companion checksum asset
`llamampere-v0.9.1.1-linux-x86_64-cuda12-server.tar.sha256` (117 bytes)
contains exactly that digest, and the GitHub releases API records the
same `sha256:` digest — **three-way exact match**, verified with
`sha256sum -c` against the downloaded file.

### Tar layout (`tar -tvf`)

46 members, one wrapper directory
`llamampere-v0.9.1.1-linux-x86_64-cuda12-server/`, 1,953,724,320
extracted bytes:

- `llama-server` — 26,320-byte thin stub (the package executable), plus
  the in-root relative symlink `llama.cpp-server -> llama-server`
  (upstream's alternate name; allowed by the prebuilt-upstream
  in-root-symlink rule);
- bundled engine `.so` tree with version chains as in-root relative
  symlinks (e.g. `libggml.so -> libggml.so.1 -> libggml.so.1.0.0`):
  `libggml`, `libggml-base`, `libggml-cpu`, `libggml-cuda`
  (1,360,826,176-byte fatbin), `libllama`, `libllama-common`,
  `libllama-server-impl`, `libmtmd` — 15 relative symlinks total, all
  resolving strictly inside the wrapper directory;
- **bundled CUDA 12.4 runtime IN the same archive** (no companion
  needed, unlike llama.cpp's split cudart bundle): `libcudart.so.12`
  (12.4.127), `libcublas.so.12` (12.4.5.8), `libcublasLt.so.12`
  (12.4.5.8);
- **bundled GCC runtime**: `libstdc++.so.6`, `libgcc_s.so.1`,
  `libgomp.so.1` (GCC 16 PPA builds for Ubuntu 22.04, per
  `BUILD_INFO.txt`);
- license texts: `LICENSE` (MIT, "(c) 2023-2026 The ggml authors"),
  `COPYING3`, `COPYING.RUNTIME`, `CUDA-EULA.txt`,
  `GCC-RUNTIME-COPYRIGHT`, `GCC-RUNTIME-SOURCE.txt`,
  `licenses/LICENSE-cpp-httplib`, `licenses/LICENSE-exllamav3`,
  `licenses/LICENSE-jsonhpp`, `licenses/THIRD-PARTY-LIBS.txt`;
- provenance: `BUILD_INFO.txt`, `COMMIT`, `RELEASE_NOTES.md`,
  `SHA256SUMS` (the archive's internal digest list — every file I
  measured matches it, including `llama-server`).

`BUILD_INFO.txt` (upstream's own build record): built in an Ubuntu 22.04
root with g++-13 13.4.0 and CUDA 12.4 (nvcc 12.4.131); "Needs: x86-64
Linux with glibc 2.35+ (Ubuntu 22.04+) and an NVIDIA driver for CUDA
12.4 or newer (R550+); no CUDA toolkit needed".

## 4. ELF audit (`readelf`) & `verify-elf`

`llama-server`: ELF64 x86-64 (DYN/PIE), `PT_INTERP` exactly
`/lib64/ld-linux-x86-64.so.2`, `RUNPATH [$ORIGIN]`, no `RPATH`, no
`/nix/store` anywhere. DT_NEEDED (4): `libllama-server-impl.so`
(bundled), `libstdc++.so.6`, `libgcc_s.so.1`, `libc.so.6`.

Every bundled `.so` carries `RUNPATH [$ORIGIN]` and only
allowlisted-host-base / bundled-local DT_NEEDED entries:

| Object | DT_NEEDED (non-base) |
| --- | --- |
| `libllama-server-impl.so` | bundled `libllama-common.so.1`, `libmtmd.so.1`, `libllama.so.1`, `libggml.so.1`, `libggml-base.so.1` |
| `libllama.so.1.0.0` | bundled `libggml.so.1`, `libggml-cuda.so.1`, `libggml-base.so.1` |
| `libllama-common.so.1.0.0` | bundled `libllama.so.1`, `libggml.so.1`, `libggml-base.so.1` |
| `libggml-cuda.so.1.0.0` | bundled `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`, `libggml-cpu.so.1`, `libggml-base.so.1` + **`libcuda.so.1`** (the HOST NVIDIA driver interface — never shipped, allowlisted for cuda) |
| `libggml.so.1.0.0` | bundled `libggml-cuda.so.1`, `libggml-cpu.so.1`, `libggml-base.so.1` |
| `libggml-base.so.1.0.0` | bundled `libgomp.so.1` |
| `libggml-cpu.so.1.0.0` | bundled `libggml-base.so.1`, `libgomp.so.1` |
| `libmtmd.so.1.0.0` | bundled `libllama.so.1`, `libggml.so.1`, `libggml-base.so.1` |

Max required `GLIBC_*` (`readelf -V`): **2.34** on the executable;
**2.35** across the whole tree (the bundled GCC 16 `libgcc_s.so.1`).
No `libpython*`, no unexpected DT_NEEDED, no absolute or `/nix/store`
RPATH/RUNPATH entries anywhere — nothing had to be weakened.

```
verify-elf --class prebuilt-upstream --backend cuda --glibc-max 2.35 \
  --arch x86_64 --package-root <tree> llama-server
verify-elf: PASS class=prebuilt-upstream backend=cuda arch=x86_64
  DT_NEEDED entries: 4
  PT_INTERP: /lib64/ld-linux-x86-64.so.2
  max required GLIBC version: 2.34 (limit: 2.35)
```

PASS on the raw extracted tree AND on the staged tree produced by
`scripts/build-engine.sh` (§6).

### SM / PTX coverage (truthful record — RTX 3090 SM86 specialization)

The 1.36 GB `libggml-cuda.so.1.0.0` fatbin embeds **exclusively sm_86
SASS**: 462 `.target sm_86` cubin sections, **zero** `compute_XX` PTX.
(The single `sm_80` string in the binary is a human-readable log message
about a kernel's minimum Ampere requirement, not an embedded
architecture.) So the recipe records `sm_targets = ["86"]` and
`ptx_targets = []` — there is no JIT forward-compatibility path for
non-SM86 GPUs; this is the engine's namesake RTX 30-series (Ampere)
specialization. `BUILD_INFO.txt` also records the upstream build host's
`-march=znver3` CPU flag (fact recorded, not a recipe constraint).

## 5. CLI flag audit vs the `llama-server` v1 adapter

Captured the live `--help` of the installed v0.9.1.1 binary (1,378
lines) and compared **flag by flag** against
`internal/engines/adapters/llama/adapter.go` (pinned to b13449
spellings):

| Adapter flag / value | llamAmpere v0.9.1.1 `--help` | Verdict |
| --- | --- | --- |
| `--model FNAME` | `-m, --model FNAME` | identical |
| `--host HOST` | `--host HOST` | identical |
| `--port PORT` | `--port PORT` (default 8080) | identical |
| `--no-webui` | `--ui, --webui, --no-ui, --no-webui` | identical |
| `--alias STRING` (comma-separated) | `-a, --alias STRING` "comma-separated (to be used by API)" | identical (adapter's comma rejection rule stays correct) |
| `--ctx-size N` | `-c, --ctx-size N` | identical |
| `--threads N` | `-t, --threads N` | identical |
| `--n-gpu-layers N` (adapter maps -1 → `all`) | `-ngl, --gpu-layers, --n-gpu-layers N` — "either an exact number, 'auto', or 'all'" | identical (the `all` spelling the adapter emits is accepted) |
| `--parallel N` | `-np, --parallel N` | identical |
| `--batch-size N` | `-b, --batch-size N` | identical |
| `--flash-attn on\|off\|auto` | `-fa, --flash-attn [on\|off\|auto]` | identical |
| `--cache-type-k TYPE` | `-ctk, --cache-type-k TYPE` | identical |
| `--cache-type-v TYPE` | `-ctv, --cache-type-v TYPE` | identical |
| `--embeddings` | `--embedding, --embeddings` | identical |
| `--mmproj FILE` | `-mm, --mmproj FILE` | identical |

**Result: 100% compatible — the recipe reuses
`adapter = "llama-server"`, `adapter_version = 1` cleanly. No new
adapter package was authored and `cmd/llmmgr/app.go` is untouched.**
The live endpoint behavior was proven directly (§7 proof 3): `/health`
and `/v1/chat/completions` both answered 200 through this exact argv
shape.

`--version` output: `version: 1.0.0-dev (build 15662, commit 18045cace)`
/ `built with GNU 13.4.0 for Linux x86_64` — the OpenAI-compatible
`system_fingerprint` reported by the live server was
`b15662-18045cace`.

## 6. Proof 1 — `scripts/build-engine.sh` staging pipeline

```
nix develop --command ./scripts/build-engine.sh \
  recipes/llamAmpere/prebuilt-cuda12-sm86.toml \
  --prebuilt-file /tmp/opencode/llamampere-audit/llamampere-v0.9.1.1-linux-x86_64-cuda12-server.tar \
  --out-dir /tmp/opencode/llamampere-audit/stage-out
```

→ **PASS**: recipe validated before any fetch; archive SHA-256 verified
before extraction; strict safe extraction (all 15 in-root symlinks
accepted, nothing else); wrapper directory flattened; `verify-elf
--class prebuilt-upstream` PASS on the staged tree; staged package
published at `stage-out/llamAmpere/prebuilt-cuda12-sm86/v0.9.1.1-r1/`
with `meta.json` (`"mode": "prebuilt"`, full prebuilt provenance incl.
`asset_size: 1953761280`, `upstream_license: "MIT"`,
`recipe_sha256: c8a83fc4...`) and `manifest.unsigned.json` (complete
shared compatibility vocabulary: `glibc_min 2.35`, `cuda` object with
`sm_targets ["86"]`, `ptx_targets []`, `toolkit_version "12.4"`,
`min_driver_version "550.54.14"`).

## 7. Proof 2 — live `engine install-prebuilt` (isolated XDG)

```
XDG_STATE_HOME=.../xdg/state XDG_DATA_HOME=.../xdg/data \
XDG_CONFIG_HOME=.../xdg/config XDG_CACHE_HOME=.../xdg/cache \
nix run .#llmmgr -- engine install-prebuilt \
  recipes/llamAmpere/prebuilt-cuda12-sm86.toml \
  --asset /tmp/opencode/llamampere-audit/llamampere-v0.9.1.1-linux-x86_64-cuda12-server.tar \
  --activate --json
```

→ **PASS**:

```json
{
  "name": "llamAmpere",
  "variant": "prebuilt-cuda12-sm86",
  "version": "v0.9.1.1-r1",
  "digest": "d5613bff954b4cd751f68a3d9ea2dfb4e7c743789c52ba84be0cb41df5e8a560",
  "origin": "prebuilt-upstream",
  "executable_sha256": "901e954ad8b36983fdad422904a81f4221c62613e48bcf6c6ad70314b39ef911",
  "install_dir": ".../engines/llamAmpere/prebuilt-cuda12-sm86/v0.9.1.1-r1/d5613bff954b.../",
  "activated": true
}
```

- Uncompressed `.tar` extraction verified (SHA-256 checked before
  extraction; `llama.cpp-server -> llama-server` in-root symlink
  preserved);
- **NixOS per-object RPATH compat patch applied** (stub-ld host):
  `nixos-compat.json` records original executable SHA-256
  `2b45d96e...` → patched `901e954a...` (the digest `engineInventory`
  re-verifies), interpreter
  `/nix/store/fnbham638axrrfpkmkhrmkhs50d76cyh-glibc-2.44-79/lib/ld-linux-x86-64.so.2`,
  RUNPATH `$ORIGIN:$ORIGIN/lib:<nix glibc lib>:<nix gcc lib>:/run/opengl-driver/lib`,
  and **14 patched bundled shared objects** (every `.so` with
  non-local DT_NEEDED — each gets its own rpath so transitive host deps
  resolve with zero `LD_LIBRARY_PATH`);
- `prebuilt-recipe.json` records the full provenance (recipe SHA-256
  `43f55b91...`, source repo/commit, archive SHA-256,
  `nixos_patched: true`);
- `llmmgr engine list` →
  `llamAmpere prebuilt-cuda12-sm86 v0.9.1.1-r1 d5613bff954b active ... cuda prebuilt-upstream prebuilt-upstream`.

## 8. Proof 3 — live execution

### 8.1 NixOS-patched binary on the host

`<install-dir>/llamampere-v0.9.1.1-linux-x86_64-cuda12-server/llama-server
--version` → `version: 1.0.0-dev (build 15662, commit 18045cace)` —
the patched binary runs natively on NixOS (the stub-ld rejection the
unpatched binary hits is gone). `--help` runs and is byte-identical to
the container capture (§5).

### 8.2 Unpatched binary in a clean `ubuntu:22.04` container

```
docker run --rm --network none \
  -v <unpacked-tree>:/pkg:ro \
  -v /nix/store/0l7rd961r03rs67759wcbwb39ns4slb3-nvidia-x11-620.85.02/lib:/driverlib:ro \
  -e LD_LIBRARY_PATH=/driverlib ubuntu:22.04 /pkg/llama-server --version
→ version: 1.0.0-dev (build 15662, commit 18045cace)
```

**PASS** — the UNPATCHED binary runs on the Ubuntu 22.04 (glibc 2.35)
baseline, exactly as `glibc_min = "2.35"` records. Note: `libcuda.so.1`
(the host driver interface, correctly never bundled) must be present —
here provided by a read-only mount of the host driver libraries. That
mount is passive: `--version`/`--help` create no CUDA context and never
touched the GPU or the user's running server.

### 8.3 Model import + resolver behavior + CPU-offload inference smoke test

- `llmmgr import testdata/models/stories260K-f32.gguf --alias tiny` →
  imported (`local/stories260k-f32@sha256-270cb`, digest `eddd4ee1a614`).
- `llmmgr run tiny --engine llamAmpere --variant prebuilt-cuda12-sm86
  --ctx 256 --gpu-layers 0` → **rejected by the resolver as designed**
  (`internal/engines/resolver/compat.go`: "explicit CPU-only request
  (gpu_layers=0); GPU backends are excluded"). This is the frozen
  resolver contract for GPU backends, not a llamAmpere defect; per the
  workstream brief the CPU-offload path is proven directly instead:

```
CUDA_VISIBLE_DEVICES= <installed patched llama-server> \
  --model testdata/models/stories260K-f32.gguf \
  --host 127.0.0.1 --port 18742 --ctx-size 256 --n-gpu-layers 0 \
  --no-webui --alias tiny
```

(`CUDA_VISIBLE_DEVICES=` guarantees ZERO VRAM allocation — the user's
Qwen4 server on the same RTX 3090 could not be disturbed even
accidentally.)

- `GET /health` → **HTTP 200** `{"status":"ok"}`
- `POST /v1/chat/completions` (`model: "tiny"`, 16 max tokens) →
  **HTTP 200** with a real completion:
  `model: "tiny"`, `system_fingerprint: "b15662-18045cace"`,
  `usage: {prompt_tokens: 62, completion_tokens: 16}`,
  ~3,015 tok/s generation on CPU.
- Server exited cleanly on signal; the user's Qwen4 server was
  re-checked afterwards: still running, VRAM unchanged (~23.6 GiB).

This proves the full adapter argv shape (the exact flags the
`llama-server` v1 adapter emits) works end-to-end on this engine:
`/health` readiness, OpenAI-compatible chat completions, and GGUF
loading — with the NixOS-patched, installer-verified binary.

## 9. Recipe & validation status

- `recipes/llamAmpere/source.toml` — `schema = 1`,
  `name = "llamAmpere"`, pinned commit
  `18045cace8db0375cf79ba964064b924ecda79f1`,
  `upstream_version = "v0.9.1.1"`, `submodules = []`, `dep = []`.
- `recipes/llamAmpere/prebuilt-cuda12-sm86.toml` — `mode = "prebuilt"`,
  `archive_format = "tar"`, `linkage = "prebuilt-upstream"`,
  `backend = "cuda"`, `glibc_min = "2.35"`,
  `sm_targets = ["86"]`, `ptx_targets = []`, real URL / SHA-256 /
  executable path / executable SHA-256 (all measured 2026-12-18),
  `upstream_license = "MIT"`, `toolkit_version = "12.4"`,
  `min_driver_version = "550.54.14"` (the CUDA 12.4 GA Linux driver —
  upstream's "R550+" floor), `adapter = "llama-server"`,
  `adapter_version = 1`. **No companions**: the CUDA runtime is bundled
  in the main archive.
- `validate-recipe.py` → exit 0 (canonical merged JSON);
  `taplo check recipes/llamAmpere/*.toml` → clean.

## 10. Licensing note (for manager review)

llamAmpere itself is **MIT** (`LICENSE`, "(c) 2023-2026 The ggml
authors"). The archive bundles the NVIDIA CUDA 12.4 runtime
(`CUDA-EULA.txt` — EULA Attachment A redistributables) and the GCC
runtime (`COPYING3` + `COPYING.RUNTIME` — GPLv3 + GCC Runtime Library
Exception 3.1); every license text travels inside the immutable install
directory with the extracted tree, and the recipe records
`upstream_license = "MIT"`. The bundled-CUDA-runtime publication gate
is the same situation as `llama.cpp/prebuilt-cuda12`: 0H packaging must
keep refusing any target whose `docs/licensing/publish-status.json`
status is not `PUBLISH`. `llamAmpere/prebuilt-cuda12-sm86` has **no
entry yet** in that file and is out of scope for this workstream's owned
paths — flagged for the manager/licensing workstream to add; local
verification and use are unaffected.