# 3B — mistral.rs Rust engine: audit and conformance report

Workstream **3B** (shared Cargo build driver, `mistral.rs` recipes, dedicated
`safetensors`+GGUF runtime adapter and dir import), Phase 3
(ARCHITECTURE.md §5 target priorities P2: "Rust driver, safetensors set
support and adapter conformance", §11 Phase 3 task 3B).

Date: 2026-12-18 · Host: NixOS x86_64 · All commands run via
`nix develop --command ...` per AGENTGUIDE.md §2. Upstream CLI ground truth
was captured live from the official release binary inside a bare
`ubuntu:22.04` container (`docker run --rm -v <probe>:/p:ro ubuntu:22.04
/p/mistralrs ...`) and cross-checked against the pinned v0.9.5 source
(sparse clone, `mistralrs-cli`, `mistralrs-core`, `mistralrs-server-core`).

## 1. Scope and deliverables

- `build/drivers/cargo.sh` — the shared Cargo build driver (mode 0755,
  shellcheck-clean), mirroring `build/drivers/cmake.sh`'s interface:
  `--src --build --out --executable --linkage --image --backend --meta-out
  --source-date-epoch --target --cargo-arg` (plus `--offline`).
- `scripts/build-engine.sh` — driver dispatch: `driver = "cargo"` now routes
  to `build/drivers/cargo.sh` with `--cargo-arg` mapping (was a hard
  `die "not supported yet"`); the static-cpu shell re-entry and its
  toolchain check are now CMake-driver-only; `meta.json` records
  `cargo_version` alongside `compiler` when the driver fragment carries it.
- `recipes/mistral.rs/source.toml` + `recipes/mistral.rs/cpu-generic.toml` —
  validated recipe pair (`validate-recipe.py` + `taplo check` pass).
- `internal/engines/adapters/mistralrs/` — the dedicated `mistralrs`
  adapter (stdlib-only, frozen contract v1) with unit tests.
- `cmd/llmmgr/` — `mistralrs.Register` wired into `AdapterRegistry()`;
  `llmmgr import` accepts a safetensors snapshot directory (3A's
  `ImportSnapshotDir`) alongside GGUF files.
- `build/tests/test_cargo_driver.py` — 16 offline driver/dispatch tests.
- No `cuda12.toml` (see §4) and **no from-source Rust build was executed**
  (see §9): the repo's Nix shells provide no Rust toolchain and `flake.nix`
  is frozen, so the driver is proven by stub-toolchain tests plus the
  dispatch integration test instead of a 40-minute compile.

## 2. Source pin

| Field | Value |
| --- | --- |
| repo | `https://github.com/EricLBuehler/mistral.rs.git` |
| tag | `v0.9.5` (latest v0.9.x) |
| commit | `465191d0b0a7e2432d327b0de06204ab3f94d3a2` |
| tag type | lightweight (tag SHA *is* the commit SHA) |
| submodules | none — `.gitmodules` does not exist at this commit |
| license | root `LICENSE`, MIT (Copyright (c) 2024 Eric Buehler) |

Evidence:

```text
$ git ls-remote --tags https://github.com/EricLBuehler/mistral.rs.git
4400935451da5e2dc7379a3f92fbbada66557f6c	refs/tags/v0.9.4
465191d0b0a7e2432d327b0de06204ab3f94d3a2	refs/tags/v0.9.5
```

Dependency closure: the pinned tree's `Cargo.lock` pins every crates.io
dependency; the driver builds `--locked --offline` so no network is touched
during compilation (ARCHITECTURE.md §4). `dep = []` in the recipe.

## 3. Prebuilt-first audit (resolves to `mode = "build"`)

Upstream publishes CPU release binaries. Per the prebuilt-first policy
(ARCHITECTURE.md §1/§4) the CPU asset was downloaded and audited:

- asset: `mistralrs-cpu-x86_64-unknown-linux-gnu.tar.gz`
  (release v0.9.5, 36,346,799 bytes)
- tarball sha256: `9b542da90b6541abd599ff275e3246fa6e144885bdcd67d1f0aefdba1729f7b5`
- binary sha256: `16dd96005ef8e663104512c033a295b5cd3dc71ab3cb5c31bfebe353f4c11ab8`
  (114,626,296 bytes)

`verify-elf --class fully-static --arch x86_64` **FAILS** (rc=1):

```text
verify-elf: FAIL class=fully-static file=.../mistralrs
ERROR: fully-static binary must have zero DT_NEEDED entries, found 4: libgcc_s.so.1 libm.so.6 libc.so.6 ld-linux-x86-64.so.2
ERROR: fully-static binary must not have a PT_INTERP program header (found: /lib64/ld-linux-x86-64.so.2)
```

It is a dynamic glibc PIE with max symbol version `GLIBC_2.35`
(`readelf -d`/`-l`/`-V` evidence captured 2026-12-18). A driver-dependent
relabel is impossible: the backend is `cpu`, and the driver-dependent class
exists for GPU stacks with a pinned container + `glibc_min` — not for CPU
binaries. **Conclusion: the CPU prebuilt is not compliant with any linkage
class; the engine builds from the pinned source** (`mode = "build"`,
`linkage = "fully-static"`, musl + `crt-static` via the Cargo driver).

## 4. CUDA prebuilts: no `cuda12.toml` shipped

The v0.9.5 release carries 30+ CUDA assets (`mistralrs-cuda128-sm80-...`
through `mistralrs-cuda133-sm90-...`, x86_64/aarch64, tarballs + Python
wheels). All Linux CUDA tarballs are `-unknown-linux-gnu` (dynamic glibc)
builds: they belong to the driver-dependent class, which requires a pinned
container image and a qualified `glibc_min` (the 0E old-glibc container
qualification). None was qualified in this workstream, and the task rule
was explicit: ship `cuda12.toml` only if an upstream prebuilt passes the
verify-elf gate cleanly — it does not. A from-source CUDA build would need
the same 0E container qualification before publication. **Deferred; the
engine ships CPU-only for now.**

## 5. CLI ground truth (v0.9.5, verified live)

Captured from the official release binary (`mistralrs 0.9.5`) via
`--help` / `serve --help` in a bare `ubuntu:22.04` container, plus negative
probes. Flags the adapter relies on:

| Flag | Verified semantics |
| --- | --- |
| `serve` | subcommand; optional auto/text/multimodal/... sub-subcommands; plain `serve -m ...` / `serve -f ...` works |
| `-m, --model-id` | "Hugging Face model ID or local model directory" (safetensors: snapshot dir; `--format plain` allowed with it) |
| `-f, --quantized-file` | GGUF/GGML; semicolon-separated for split shards; format auto-detected from suffix; shards must share one parent dir when `-m` omitted |
| `--host` / `-p, --port` | defaults `0.0.0.0` / `1234` |
| `--no-ui` | disables the built-in web UI (`/ui`) |
| `--max-seqs` | max concurrent sequences (serve default 32) |
| `--max-model-len` | context window |
| `--max-num-batched-tokens` | paged-attention batch (default 4096) |
| `--paged-attn` | `auto\|on\|off`; `--pa-cache-type auto\|f8e4m3` — ONE unified KV cache type |
| `-n, --device-layers` | `ORD:NUM;...` device layer map |
| `--cpu` | CPU-only execution |
| `--mmproj` | vision projector (GGUF only — upstream validator rejects plain+mmproj) |

Flags that DO NOT exist in v0.9.5 (adapter must not emit them): threads
(`-nt`/`--threads`), flash attention, model alias.

Verified error strings (used by `ParseError` classification):

```text
error: unexpected argument '--bogus-flag' found
Error: --model-id (-m) is required unless `-f` is provided
Error: Local quantized model file `/nonexistent/model.gguf` does not exist or is not a file
Error: Auto loader could not determine model type: missing `config.json` and no diffusion/speech markers found.
Quantized model shards must share one parent directory when `--model-id` is omitted
```

Runtime network behavior: the loader reads `~/.cache/huggingface/token`;
`HF_HUB_OFFLINE` is honored — verified in the pinned source
(`mistralrs-core/src/pipeline/hf.rs`: `HF_HUB_OFFLINE_ENV =
"HF_HUB_OFFLINE"`, truthy values `1/true/yes/on`). The adapter therefore
always sets `HF_HUB_OFFLINE=1` in the sanitized spawn environment: model
files are already local and the engine must never phone home.

## 6. Adapter capability decisions (`internal/engines/adapters/mistralrs`)

| Capability | Value | Justification (§5 evidence) |
| --- | --- | --- |
| Formats | `["safetensors","gguf"]` | one executable serves both (`-m` plain / `-f` gguf) |
| Architectures | EngineRef passthrough | frozen nil-vs-empty distinction preserved |
| Endpoints | all 5 contract endpoints | route registry verified: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` (+`/v1/messages`, `/v1/responses`) |
| SupportsVision | true | `serve multimodal` + `--mmproj` (GGUF only; safetensors+mmproj rejected pre-spawn) |
| SupportsEmbeddings | true | `/v1/embeddings` + `serve embedding` |
| SupportsFlashAttention | false | no flash-attn flag exists; explicit requests rejected pre-spawn |
| SupportsKVCacheQuant | false | only unified `--pa-cache-type auto\|f8e4m3`; the contract's separate KVCacheTypeK/V cannot be represented faithfully — quantized KV requests rejected pre-spawn instead of mistranslated |
| SupportsStreaming | true | SSE `stream: true` chat completions |
| SupportsGPULayers | `Backend != "cpu"` | CPU build cannot offload; unknown backend (external) stays permitted |

Argv mapping: safetensors → `serve -m <snapshot-dir> --format plain`
(snapshot dir = parent of the `config.json` member; siblings discovered by
convention); GGUF → `serve -f <a.gguf[;b.gguf]> --format gguf` (sorted,
shared-parent-dir enforced pre-spawn); `ContextSize`→`--max-model-len`,
`ParallelSlots`→`--max-seqs`, `BatchSize`→`--max-num-batched-tokens`;
`GPULayers` 0→`--cpu`, nil/-1→omit, n>0→`--device-layers 0:n`; Threads not
mappable (no flag) — engine default applies; `ExtraArgs` appended last.

`/health` semantics (verified in `mistralrs-server-core/src/handlers.rs`):
`HEALTH_ROUTE = RouteInfo::new("/health", "GET", RouteKind::MistralRs)`;
the handler returns plain-text `OK` with HTTP 200; the router binds only
after the model loaded → dial-refused while the context is live means
"still loading" (`HealthLoading`), 200 means ready, 503 loading, other
4xx/5xx terminal. `TranslateModelID` maps every public ID to `"default"`
(`handlers.rs` `models()` lists the resident model as `id: "default"`;
v0.9.5 has no alias flag).

## 7. Cargo driver design (`build/drivers/cargo.sh`)

- **fully-static** (recipe toolchain `nix:pkgsStatic`): host rustc triple
  mapped to `<arch>-unknown-linux-musl`, musl target std presence checked
  in the sysroot, `RUSTFLAGS="-C target-feature=+crt-static"` set
  explicitly (ambient RUSTFLAGS can never leak), `cargo fetch --locked`
  (trusted fetch phase) then `cargo build --locked --offline --release
  --target <musl-triple> --bin <target>...`.
- **Host-native ISA guard**: any `--cargo-arg` containing
  `target-cpu=native` (both `-C ...` and `-C...` spellings) fails the
  build before cargo is invoked (ARCHITECTURE.md §5; tested through both
  the driver and `build-engine.sh`).
- **driver-dependent** (pinned `build.image`): `cargo fetch --locked` in
  a network-enabled container populating a shared `CARGO_HOME`, then
  `docker run --rm --network=none` build phase (`cargo build --locked
  --offline --release`), rustc/cargo/nvcc versions captured from the
  container for provenance.
- **Provenance fragment**: `{"compiler": "<rustc -vV line>",
  "cmake_version": null, "cargo_version": "<cargo --version line>",
  "cuda_version": ..., "container_digest": ...}`; `build-engine.sh` merges
  it into `meta.json` (adds `cargo_version` when present).
- `--offline` skips the fetch phase for pre-vendored dependency trees.

## 8. CLI wiring

- `cmd/llmmgr/app.go`: `mistralrs.NewAdapter(nil).Register(reg)` in
  `AdapterRegistry()` — three adapters now coexist (llama-server,
  ik-llama-server, mistralrs), resolved by (name, version).
- `cmd/llmmgr/cmd_model.go`: `llmmgr import <path>` now branches on
  `os.Stat`→`IsDir`: directories import through the frozen 3A
  `modelstore.ImportSnapshotDir` (requires root `config.json`, tokenizer
  file, sharded or single weights; headers validated before publish);
  `--copy/--symlink/--name/--quant/--alias` all honored; `--mmproj` with a
  directory is rejected (GGUF-only companion) rather than silently
  dropped. GGUF file behavior is unchanged.

## 9. Verification (all foreground, `nix develop --command`)

| Gate | Command | Result |
| --- | --- | --- |
| shellcheck | `shellcheck build/drivers/cargo.sh scripts/build-engine.sh` | PASS |
| recipe schema | `python3 recipes/schema/v1/validate-recipe.py recipes/mistral.rs/cpu-generic.toml` | PASS |
| TOML lint | `taplo check recipes/mistral.rs/*.toml` | PASS |
| build tests | `python3 -m unittest discover -s build/tests` | PASS (28 tests: 12 existing cmake e2e + 16 new cargo driver/dispatch) |
| go vet | `go vet ./...` | PASS |
| go test | `go test -count=1 ./...` | PASS (24 packages) |
| go test -race | `go test -race -count=1 ./internal/engines/adapters/mistralrs/... ./cmd/llmmgr/...` | PASS |
| lint | `golangci-lint run` | PASS (0 issues) |
| nix build | `nix build .#llmmgr` | PASS — `verify-elf: PASS class=fully-static backend=cpu arch=x86_64`, 0 DT_NEEDED, no PT_INTERP |
| flake check | `nix flake check` | PASS — all 5 checks (incl. SHA-pinned frozen docs) |
| frozen docs | `ls -l ARCHITECTURE.md AGENTGUIDE.md` + `git status --porcelain` on frozen paths | untouched (mode 444, no diff) |

The cargo driver tests are offline by design: the repo shells provide no
Rust toolchain (`flake.nix` frozen), so `build/tests/test_cargo_driver.py`
exercises the driver against recording stub `cargo`/`rustc` binaries
(fetch/build argv, RUSTFLAGS pinning, staging mode, meta fragment, native
rejection, musl-std check, host-triple mapping) and drives
`scripts/build-engine.sh` end-to-end with a cargo recipe + `--source-dir`
up to the driver invocation.

**Not done (deliberately):** no real `cargo build` of mistral.rs was
executed (no Rust toolchain in the frozen flake; a from-scratch compile of
the full Candle dependency tree is out of scope per the task brief). The
first real from-source build must happen in a workstream that adds a Rust
toolchain package to the flake, then run
`scripts/build-engine.sh recipes/mistral.rs/cpu-generic.toml --out-dir
build/out` and re-verify all 5 release gates.

## 10. Known limitations / future work

1. **Real build unverified** (§9): driver logic is proven by stub tests;
   the actual musl build of mistral.rs v0.9.5 (large dependency tree,
   ~30+ min) awaits a flake-provided Rust toolchain.
2. **No CUDA variant** (§4): needs 0E container qualification.
3. **Threads unmappable**: `RuntimeOptions.Threads` has no v0.9.5 flag
   counterpart; the engine default applies (documented in the adapter).
4. **KV-cache quantization**: unified `--pa-cache-type f8e4m3` exists
   upstream but cannot express the contract's separate K/V types; if the
   contract ever adopts a unified type, map it then.
5. `--format plain` is passed explicitly for safetensors and `--format
   gguf` for GGUF (upstream also auto-detects from the model-id suffix);
   explicit is deterministic.