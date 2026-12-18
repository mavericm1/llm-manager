# 2E — Experimental ik_llama.cpp engine: evidence report

Workstream **2E** (experimental engine and adapter record: pin real
upstream `ik_llama.cpp`, author validated recipes, build a real static musl
CPU binary, prove all 5 release gates, add the dedicated `ik-llama-server`
adapter with unit + real-binary conformance tests), Phase 2
(ARCHITECTURE.md §5 target priorities P2, §11 Phase 2 task 2E).

Date: 2026-12-18 · Host: NixOS x86_64 (32 threads, 62 GiB RAM) · All commands
run via `nix develop --command ...` / `nix flake check` per AGENTGUIDE.md §2.

**Status: EXPERIMENTAL.** `ik_llama.cpp` is an experimental engine channel:
it is NOT part of the stable `publish-status.json` engine list and is not
advertised by any default command path. It ships as a separate engine family
with its own adapter record (`ik-llama-server`), never as a llama.cpp
variant.

## 1. Scope and deliverables

- `recipes/ik_llama.cpp/source.toml` — shared source identity: repo
  `https://github.com/ikawrakow/ik_llama.cpp.git`, pinned commit
  `d3d432da88ac67a9a16b1d7be8ed7da0b85e319b`, `upstream_version =
  "main-d3d432da"`, empty `submodules` and `dep` (the fork's `.gitmodules`
  is empty at this commit; all third-party code — cpp-httplib, nlohmann/json,
  sheredom, stb, miniaudio, spm-headers — is vendored in-tree).
- `recipes/ik_llama.cpp/cpu-avx2.toml` — the only variant recipe (see §7
  for the honest exclusion of a cpu-generic variant): `mode = "build"`
  (the fork ships no Linux — or any — release binaries), `driver = "cmake"`,
  `toolchain = "nix:pkgsStatic"` (musl), `targets = ["llama-server"]`,
  `adapter = "ik-llama-server"`, `adapter_version = 1`,
  `license_files = ["LICENSE"]`, `cpu_features = ["avx2","fma","f16c"]`.
- Real static musl build staged at
  `build/out/ik_llama.cpp/cpu-avx2/main-d3d432da-r1/` (gitignored) via the
  production build entrypoint
  `scripts/build-engine.sh --source-dir /tmp/opencode/ik_llama.cpp-pin
  --out-dir build/out` (clean checkout, HEAD == pinned commit, as the
  script requires; the script re-entered `nix develop .#static-cpu` for the
  musl toolchain itself).
- All 5 release gates PASS (`build/verification/run-gates.sh`, §3).
- `internal/engines/adapters/ikllama/` — the dedicated `ik-llama-server`
  adapter (`AdapterName = "ik-llama-server"`, `AdapterVersion = 1`),
  stdlib-only, registered in `cmd/llmmgr/app.go` `AdapterRegistry()`
  alongside the llama-server adapter (both resolve side by side by
  (name, version)).
- 30 tests in `internal/engines/adapters/ikllama/` (28 hermetic unit tests
  + `TestRealIKLlamaServerConformance` and
  `TestRealIKLlamaServerConformanceCorruptModel` driving the REAL binary
  through `supervisor.Supervisor`), all green (§5).

### Pin rationale

The pin was taken 2026-12-18 via
`nix develop --command git ls-remote https://github.com/ikawrakow/ik_llama.cpp.git refs/heads/main`
→ `d3d432da88ac67a9a16b1d7be8ed7da0b85e319b` (commit date
2026-12-18 09:01:20 +0100, "CUDA Pascal: head size 256 vec_f32 instances
for quantized KV with GGML_CUDA_FA_ALL_QUANTS (#2991)"). The fork publishes
no release tags on `main` (its only tag, `t0002`, points at an older
commit), so `upstream_version` honestly records the pinned branch + short
SHA (`main-d3d432da`) rather than inventing a version. The staged variant
directory is therefore `main-d3d432da-r1` (recipe revision 1).

Per the fork's README: "Fork of llama.cpp, started in June 2024 and last
synced in August 2024. It adds SOTA quantization types and often better
performance. ... As of late 2026 it has diverged substantially from
upstream." Its CPU backend requires AVX2 or better (§7).

## 2. Build

Command (foreground, per AGENTGUIDE.md §2):

```sh
nix develop --command ./scripts/build-engine.sh \
  recipes/ik_llama.cpp/cpu-avx2.toml \
  --source-dir /tmp/opencode/ik_llama.cpp-pin \
  --out-dir build/out
```

Result: **success** — 183/183 build steps, `llama-server` linked static,
staged with `manifest.unsigned.json`, `meta.json`, `licenses/LICENSE`.
Toolchain: `nix:pkgsStatic` musl cross-toolchain, cmake 4.5.0, ninja
1.13.2, GCC 16.2.0.

Fork-specific CMake facts encoded in the recipe (each verified against the
pinned tree; the upstream b13449 flag list was NOT copied blindly):

| Fact | Consequence in `cpu-avx2.toml` |
| --- | --- |
| Old ggml layout: CPU backend inside `ggml.c`/`ggml-quants.c`, no `ggml-cpu/` directory | `GGML_SSE42`, `GGML_BMI2`, `GGML_BACKEND_DL`, `GGML_CPU_ALL_VARIANTS` **do not exist** in this fork — not passed |
| `GGML_NATIVE=OFF` leaves the ggml ISA defaults ON via `INS_ENB` (which defaults on in a native build) | every ISA option pinned explicitly: `GGML_NATIVE=OFF`, `GGML_AVX=ON`, `GGML_AVX2=ON`, `GGML_FMA=ON`, `GGML_F16C=ON`, `GGML_AVX512=OFF` |
| `GGML_STATIC=ON` is the fork's native static switch (`add_link_options(-static)` on non-MSVC, ggml/src/CMakeLists.txt) | `GGML_STATIC=ON` plus the belt-and-braces `-DCMAKE_EXE_LINKER_FLAGS=-static` used by the llama.cpp recipes |
| Server example nested under `LLAMA_BUILD_EXAMPLES` (examples/CMakeLists.txt) | `LLAMA_BUILD_EXAMPLES=ON` is **required** to build the `llama-server` target (tests stay `LLAMA_BUILD_TESTS=OFF`; only the named target is built) |
| Server option names are `LLAMA_SERVER_SSL` / `LLAMA_SERVER_SQLITE3` (upstream b13449 uses `LLAMA_OPENSSL`) | both pinned OFF; `LLAMA_CURL=OFF` too — no OpenSSL, no SQLite, no libcurl in the binary |
| `GGML_OPENMP` exists and the musl toolchain ships `libgomp.a` | `GGML_OPENMP=ON` kept (the same approach 0D proved for llama.cpp: static `libgomp.a` keeps the binary fully static); `GGML_CCACHE=OFF` for determinism |

The validator rejects `GGML_NATIVE` truthy and `-march=native`
(docs/contracts/recipe-schema.md); the recipe complies and validates
clean (§4).

## 3. Release gates: 5/5 PASS

Command:

```sh
nix develop --command ./build/verification/run-gates.sh \
  build/out/ik_llama.cpp/cpu-avx2/main-d3d432da-r1 \
  --model testdata/models/stories260K-f32.gguf \
  --report /tmp/opencode/ik-gate-report-cpu-avx2.json
```

Report: `passed: true`, all five gates PASS (canonical JSON report written;
`schema: 1`, per-gate metrics recorded below).

### Artifact identity

| Field | Value |
| --- | --- |
| staged dir | `build/out/ik_llama.cpp/cpu-avx2/main-d3d432da-r1/` (gitignored) |
| `executable_sha256` | `b58e9dce03ff9fae95bc579489709c48b2d05b52ff5aae9c867523c6f19302fb` |
| `executable_size` | 54,956,400 bytes (mode 0755) |
| linkage / backend | `fully-static` / `cpu`, `cpu_features = ["avx2","fma","f16c"]` |
| adapter | `ik-llama-server` v1 |
| Model | `testdata/models/stories260K-f32.gguf` (1,185,376 bytes, SHA-256 `270cba1b...bd256d`, MIT) |

### Per-gate results

| Gate | Status | Key metrics |
| --- | --- | --- |
| 1 staged-contract-integrity | **pass** | executable mode 0755; size 54,956,400 == manifest; sha256 matches manifest; 1/1 license file staged |
| 2 elf-linkage-allowlist | **pass** | `verify-elf --class fully-static --arch x86_64` → `verify-elf: PASS class=fully-static backend=cpu arch=x86_64`: ELF64 x86-64 executable, `DT_NEEDED` entries: **0**, `PT_INTERP`: **none** |
| 3 isa-disassembly-audit | **pass** | AVX2 mode, **9,246,215** instructions audited: VEX/EVEX **1,887,688** (present — required), ymm **1,398,265**, FMA **109,165**, F16C **49,645**, AVX-512: zmm **0**, k-regs **0**, EVEX **0** — violations **0**. Separately verified: zero BMI2 instructions (`shlx`/`shrx`/`sarx`/`bzhi`/`pdep`/`pext`/`mulx`/`rorx` all absent) and zero genuine (F3-less) BMI1 `tzcnt`/`lzcnt`, so the recipe's `cpu_features` honestly omits `bmi2` (unlike the upstream b13449 AVX2 build, whose 0G report lists `bmi2`) |
| 4 clean-env-so-load-trace | **pass** | clean-env strace (`env -i HOME/TMPDIR=<tmp> PATH=/nonexistent`): successful `.so` opens after engine execve = **0** (fully-static requires 0); `clean_shutdown: true`; the 4 pre-execve opens belong to the `env` wrapper itself and are excluded (0G §1 note) |
| 5 real-inference-smoke-test | **pass** | `GET /health` → 200 (startup **213 ms**); `GET /v1/models` → 200, 1 model; non-streaming `POST /v1/chat/completions` → 200, **16** completion tokens, content excerpt `"There, there was a little rabbace. He"`; streaming → 200, `text/event-stream`, **18** SSE `data:` chunks ending `data: [DONE]`, content excerpt `"Tom, see your capet," `; `SIGTERM` → clean shutdown in **15 ms**, strace wrapper exit 0 |

Excerpts are real model output (TinyStories-style text from the 260K
fixture, as expected).

### Gate-harness change (flagged for manager review)

`build/verification/gates.py` hardcoded upstream's `--no-webui` flag for
the Gate 4/5 server spawn. The fork has no `--no-webui` flag at all and
rejects it as `error: unknown argument: --no-webui` (first gate run failed
Gate 5 on exactly this). The fix is minimal and manifest-driven: the
headless flag pair is now selected from the staged manifest's `adapter`
field — `"llama-server"` → `--no-webui` (unchanged behavior for every
existing artifact), `"ik-llama-server"` → `--webui none`. The 22 existing
`test_gates.py` fixtures all use `adapter: "llama-server"` and are
unaffected; the rest of the smoke test is adapter-agnostic. This was the
smallest change that let the required `run-gates.sh` harness verify the
fork honestly (no gate logic was weakened).

The same harness also gained `cwd=<gate temp dir>` on its server `Popen`
(previously it inherited the caller's directory). Reason: the fork's server
default `LOG_TARGET` lazily opens `./llama.log` in its working directory
(common/log.h: "LOG_TARGET is non-null by default (log_handler() lazily
opens "llama.log")") — a runtime side-file no gate run should leave in the
caller's tree. Upstream b13449 has no such default. No gate logic changed.

## 4. Recipe validation

```sh
nix develop --command python3 recipes/schema/v1/validate-recipe.py \
  recipes/ik_llama.cpp/cpu-avx2.toml        # → VALID
nix develop --command python3 recipes/schema/v1/validate-recipe.py \
  recipes/ik_llama.cpp/source.toml          # (shared source; covered by variant validation)
nix develop --command taplo check recipes/ik_llama.cpp/*.toml   # → clean
```

## 5. Adapter conformance

`internal/engines/adapters/ikllama/` — 30 tests, all green
(`nix develop --command go test -v -count=1 ./internal/engines/adapters/ikllama/...`,
also under `-race`):

- **28 hermetic unit tests** (no binary needed): contract identity
  (`ik-llama-server` v1, distinct from `llama-server`, side-by-side
  registry coexistence), capability record (frozen nil-vs-empty
  architecture distinction preserved; CPU build reports
  `SupportsGPULayers false`), BuildCmd argv for every option class
  (minimal CPU, split GGUF first-shard selection, vision/mmproj,
  embeddings, flash attention on/off/nil, KV-cache types, GPU layers
  0/8/-1 on a GPU engine + pre-spawn rejection of nonzero offload on CPU,
  all-options, sanitized env poisoning proof, alias validation, invalid
  host/port/workload/format/NUL-arg rejection), HealthCheck (ready,
  empty-200, **"no slot available" → ready**, malformed-200, 503 loading
  envelopes, terminal failures, no-redirect, connection-refused →
  loading, canceled context, bounded body), ParseError against the fork's
  real stderr strings (§6), TranslateModelID.
- **`TestRealIKLlamaServerConformance`** — the REAL staged binary driven
  through the production `supervisor.Supervisor` over a byte-identical
  temp-dir copy of `testdata/models/stories260K-f32.gguf` (the copy keeps
  the git-tracked tree clean: the engine's CWD side-file `llama.log`, §6):
  Start → adapter HealthCheck
  ready → `/v1/models` lists the `--alias` → non-streaming chat completion
  with non-empty content → SSE streaming (`text/event-stream`, `data: {`
  chunks, `data: [DONE]`) → `Handle.Stop` (SIGTERM) → `ExitResult`
  intentional, exit code **0**, lease cleared from engineInventory.json,
  log file persisted, full state sequence
  starting → ready → stopping → stopped observed. Skips ONLY when
  `build/out/` is absent (e.g. the Nix check sandbox).
- **`TestRealIKLlamaServerConformanceCorruptModel`** — the REAL binary on a
  corrupt GGUF: supervisor Start fails fast with `*StartError`,
  classified `incompatible-weights` (terminal, non-retryable) from the
  fork's real `gguf_init_from_file: invalid magic characters '...'`
  stderr; non-zero process exit observed; adapter ParseError on the same
  tail agrees.

## 6. CLI and semantic divergences vs upstream llama.cpp b13449

Every divergence below was verified against the pinned tree's source AND
the built binary's `--help`/behavior; the adapter encodes the fork's
spelling, never upstream's.

| Area | Upstream b13449 | ik_llama.cpp main-d3d432da | Adapter handling |
| --- | --- | --- | --- |
| Headless server | `--no-webui` | **no `--no-webui` at all** (rejected: `error: unknown argument`); spelling is `--webui none` (`--webui {none,auto,llamacpp}`) | emits `--webui none` |
| GPU layers | `-ngl, --gpu-layers (N\|all)`; `--n-gpu-layers` accepted | `-ngl, --gpu-layers N` (`--n-gpu-layers` also accepted); value parsed with `std::stoi` — the **`all` keyword is NOT accepted**; not documented in `--help` of a CPU-only build | emits `--gpu-layers <int>`; contract `-1` maps to `-1` (fork's documented default meaning all layers); nonzero offload on CPU engines rejected pre-spawn |
| Flash attention | `--flash-attn (auto\|on\|off\|0\|1)` | same grammar (`-fa, --flash-attn (auto\|on\|off\|0\|1)`, default **on**) | explicit true/false → `on`/`off` |
| `/health` busy | `{"status":"no slot available"}` HTTP 200 (plus fork-only `fail_on_no_slot` query param → 503) | same busy status; fork adds `fail_on_no_slot` | the frozen llama adapter fails any non-`ok` 200 status; **this adapter maps `no slot available` → HealthReady** (the engine is up and serving — killing a healthy busy engine would be wrong); the adapter never sends `fail_on_no_slot` |
| `/health` loading | 503 `{"error":{"code":503,"message":"Loading model",...}}` | same envelope (`format_error_response`, `unavailable_error` → 503) | → HealthLoading |
| Bind failure stderr | `couldn't bind HTTP server socket, hostname: ..., port: ...` | `couldn't bind to server socket: hostname=%s port=%d` | ParseError marker follows the fork's spelling (+ `address already in use`) → `address-in-use` (retryable) |
| Corrupt GGUF stderr | `invalid magic characters: 'xxxx', expected 'GGUF'` | `gguf_init_from_file: invalid magic characters 'xxxx'` (**no `, expected 'GGUF'` suffix**) | marker `invalid magic` → `incompatible-weights` |
| Missing model stderr | `failed to open GGUF file '<path>' ...` | `gguf_init_from_file: failed to open '<path>': '<strerror>'` | marker `failed to open '` → `model-not-found` |
| Unknown model arch | `unknown model architecture` throw | `throw std::runtime_error("unknown model architecture: '<arch>'")` (src/llama.cpp) | marker `unknown model architecture` → `incompatible-weights` |
| Unknown argument | generic parse error | `error: unknown argument: <flag>` (common.cpp) | marker `unknown argument` → `invalid-args` |
| Fork-only flags | — | `--mla-use`, `--dsa` (sparse attention), `--nvfp4-precision`, `--fp8-*-precision`, `-ctk-first/-ctv-first/...`, `--defer-ple`, `-gfm` ... | untouched by the adapter (reachable via validated `ExtraArgs`); not part of the frozen option set |
| Model listing | `data[].id` = alias or `unknown` | same shape, plus a fork-specific `models` array (codex-style entries) | conformance asserts `data[].id` == `--alias` |
| Runtime CWD side-file | none | default `LOG_TARGET` lazily opens `./llama.log` in the engine's CWD (common/log.h) | the conformance test runs the fixture from a byte-identical temp-dir copy so the git-tracked tree stays clean; the gate harness pins the server CWD to its temp dir |

Endpoints verified present in the fork's server.cpp: `/health`,
`/v1/models`, `/props`, `/v1/chat/completions`, `/v1/completions`,
`/v1/embeddings` (gated on `--embeddings`), plus `SIGTERM` graceful
shutdown via sigaction (exit 0, proven by the conformance test).

## 7. Honest exclusions

- **No cpu-generic variant.** The fork's README documents its CPU backend
  as requiring "AVX2 or higher", and the tree proves it: a baseline build
  (`GGML_AVX/AVX2/FMA/F16C` all OFF) **fails to compile** —
  `ggml/src/iqk/iqk_quantize.cpp` uses AVX2 intrinsics without guards
  (`hsum_i32_8` not declared, `_mm256_*` without `-mavx2`). The IQK kernels
  self-disable without `__AVX2__` (`iqk_config.h`: `IQK_IMPLEMENT` only for
  AVX2/ARM-dotprod), but the legacy quant paths do not. Rather than ship a
  patch (the zero-patch policy) or an unsupportable variant, the recipe set
  contains exactly one variant, `cpu-avx2`, and this section records why.
- **`cpu_features` omits `bmi2`** (verified by disassembly, §3 gate 3) even
  though the upstream AVX2 recipe lists it.
- **Experimental channel.** Nothing in `publish-status.json`, the default
  engine list, or any stable command path references `ik_llama.cpp`; the
  engine is reachable only by explicitly staging/consuming its artifact.
- **License set is minimal and honest:** the root MIT `LICENSE` (covering
  ggml, llama.cpp and ik_llama.cpp authors) is the only license text in the
  pinned tree that covers the shipped binary. `gguf-py/LICENSE` (Python
  tooling, not compiled in) and `examples/server/sqlite_modern_cpp/License.txt`
  (`LLAMA_SERVER_SQLITE3=OFF`, not compiled in) are not bundled; vendored
  headers (cpp-httplib, nlohmann/json, sheredom, stb, miniaudio) ship with
  inline copyright notices and no separate license files.

## 8. Verification summary

| Check | Result |
| --- | --- |
| `validate-recipe.py` (both recipe files) | PASS |
| `taplo check recipes/ik_llama.cpp/*.toml` | clean |
| `scripts/build-engine.sh` (real musl static build) | PASS, 183/183 steps |
| `run-gates.sh` (all 5 gates) | **5/5 PASS** |
| `go vet ./...` | clean |
| `go test ./internal/engines/adapters/ikllama/...` (30 tests, incl. real-binary conformance) | PASS |
| `go test -race ./...` | PASS |
| `go test -count=1 ./...` (all packages) | PASS |
| `golangci-lint run` | 0 issues |
| `nix build .#llmmgr --no-link` | PASS |
| `nix flake check` | PASS (frozen docs untouched) |
| `build/out/` in git | never staged (gitignored) |

## 9. Handoff notes

- `/tmp/opencode/ik_llama.cpp-pin` (the build source checkout) was removed
  after the build; the staged artifact under `build/out/` is gitignored and
  stays on disk for local conformance runs.
- `build/verification/gates.py` carries the manifest-driven headless-flag
  change (§3) — outside the 2E owned paths, flagged here for manager review.
- No frozen document (`ARCHITECTURE.md`, `AGENTGUIDE.md`) was modified;
  their SHA-256 digests pinned in `flake.nix` are untouched.
- No new Go dependencies: the adapter imports only the standard library
  and the frozen contract packages (`adapters`, `store`; tests also use
  `config` and `supervisor`).
- Follow-ups for a future workstream (NOT in 2E scope): GPU (CUDA) variant
  once the driver-dependent gate path is exercised; performance comparison
  vs the b13449 baseline (the fork's stated purpose); revisiting a
  cpu-generic baseline only if upstream guards its AVX2 intrinsics.