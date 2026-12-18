# 1O — Phase 1 end-to-end acceptance suite & release evidence

Workstream **1O** (acceptance), Phase 1. Produced 2026-12-18 on
Linux x86_64 (NixOS-first workflow; all verification through the Nix flake).
This is the machine-verified record of the nine-scenario acceptance suite in
`tests/acceptance/` running against the **real compiled `llmmgr` binary** and
the **real Phase-0 static `llama-server` (b13449-r1)** where present, plus the
hermetic `fakellama` fallback that runs identically inside the Nix check
sandbox.

## 1. What this proves (ARCHITECTURE.md §11 Phase 1 exit)

> "with a cold store, `run` acquires a pinned GGUF set and verified engine,
> explains selection and produces a completion. A local import and external
> binary also work. Concurrent cold router requests spawn one child; a
> disconnected waiter does not break others. Unknown IDs cause no network
> fetch, active streams survive eviction pressure, and killing the manager
> leaves no engine holding resources."

Every clause is covered by a dedicated scenario (below), driven exclusively
through the compiled CLI binary — no in-process shortcuts.

## 2. Suite design

| Property | Implementation |
| --- | --- |
| Binary under test | `go build ./cmd/llmmgr` in `TestMain`; every scenario spawns the compiled binary as a subprocess |
| Isolation | One temp XDG root per scenario (`XDG_{CONFIG,DATA,CACHE,STATE}_HOME` + dedicated `HOME`); the real `~/.local/` is never touched |
| Mock Hub | In-test HTTPS server (ephemeral self-signed CA) speaking the frozen Hub wire shapes (`/api/models/<org>/<repo>/revision/<rev>`, `/tree`, `/resolve/<rev>/<path>` with LFS oid/size and Range/206 support) |
| Mock registry | In-test HTTPS server serving `snapshot.json` + detached **Minisign Ed25519** signatures; keys are **ephemeral per run** (generated in-test, never committed, never logged) |
| TLS trust | The compiled binary never enables `AllowInsecureLoopback`; the test CA is distributed via `SSL_CERT_FILE` (Go x509 honors it on Linux); config validation requires https endpoints, so the mocks are real HTTPS |
| Engine selection | Real `build/out/llama.cpp/{cpu-avx2,cpu-generic}/b13449-r1/llama-server` when present (host); the hermetic `tests/acceptance/fakellama` helper otherwise (Nix sandbox). `fakellama` is stdlib-only, golangci-lint-clean, speaks the exact b13449 argv surface and serves `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions` |
| fakellama knobs | Baked via `-ldflags "-X main.<var>"` at build time — the supervisor sanitizes the engine child env to `HOME`+`TMPDIR` only, so knobs cannot travel as environment variables |
| State seeding | Direct writes through the frozen `internal/store` types (same module) for catalog/serve provisioning; download/install paths are always exercised through the real CLI |

### Engine used per scenario (host run)

- **Real llama-server:** S1 (resolver-selected installed variant), S4
  (`--engine-bin` external), S6 (installed for provisioning; never launched —
  404 path), S8 (corrupt GGUF fast-fail), S9 (Pdeathsig orphan proof).
- **fakellama (deterministic fixtures):** S5 (`readyDelayMS=1200` — the
  cancellation race needs a controlled cold-load window) and S7
  (`streamIntervalMS=250`, `streamChunks=4` — SSE eviction needs paced
  streams). Both test **router-level** scheduling behavior that is
  engine-independent; the real-engine router path is covered by S1/S4/S6.
- **No engine involved:** S2 (transfer resume), S3 (trust boundaries — no
  engine ever launches in any of its three sub-scenarios).

## 3. Scenario results

Host run (real engine where applicable) and hermetic run (fakellama
everywhere, simulating the Nix sandbox) — both fully green:

| # | Scenario | Proves | Result (host) | Result (hermetic) |
| --- | --- | --- | --- | --- |
| S1 | Cold-store fresh install | `engine update` bootstrap + `engine install --variant`/`<name>/<variant>` from the signed registry (both variants), Hub `pull`, `run --explain --ctx 256` (resolver report + completion), SIGTERM clean shutdown, `ps --json` → `[]`, `engineList.json` snapshot persisted, 2 installs recorded, no `.partial` leftovers | **PASS** (0.76s) | **PASS** (0.55s) |
| S2 | Interrupted transfer resume | Hub truncates attempt 1 at exactly 50% (full `Content-Length`, short stream, dropped connection); client resumes with `Range: bytes=<half>-` → 206; exactly 2 observed attempts (fresh, then resume at the exact half offset — proving the `.partial` sat at 50%); committed set byte-identical to the fixture; bookkeeping deleted | **PASS** (0.35s) | **PASS** (0.30s) |
| S3a | Tampered snapshot | `engine update` on tampered bytes (original signature) fails with the signature-invalid class; `engineList.json` byte-identical after the failed refresh | **PASS** (0.21s) | **PASS** |
| S3b | Tampered archive | `engine install` on a corrupted `.tar.zst` (signed digest unchanged) fails `SHA-256 digest mismatch`; `engineInventory.json` never created; no `engines/` directory | **PASS** (0.26s) | **PASS** |
| S3c | Revocation | Snapshot 2 revokes the installed+pinned digest; `engine update` records it in `known_revoked_sha256` (snapshot high-water mark 2); the next `run` refuses with the resolver's "digest is revoked; revocations reject pinned and installed engines too" rejection; `ps --json` → `[]` | **PASS** (0.39s) | **PASS** |
| S4 | Import + external binary | `import --copy --alias local-tiny` → `run local-tiny --engine-bin <exe> --ctx 256` serves a completion, SIGTERM clean shutdown; symlink import whose target is mutated (truncated) is caught by the pre-launch revalidation (`ErrSymlinkTargetChanged`) — engine never spawns, `ps --json` → `[]` | **PASS** (0.21s) | **PASS** (0.18s) |
| S5 | Single-flight + cancellation | `serve --host 127.0.0.1 --port 0 --api-key acc-secret`; 4 concurrent cold requests → exactly ONE engine child (in-flight `ps` polling never sees >1 lease; final lease count 1); cancelling waiter #1 mid-load (300ms client cancel vs 1200ms ready delay) leaves waiters #2–#4 all 200; SIGTERM → exit 0, `ps --json` → `[]` | **PASS** (8.20s) | **PASS** (8.12s) |
| S6 | Unknown model 404 | `hf:attacker/huge-70b:Q4_K_M` → OpenAI-shaped 404 (`error.code = "model_not_found"`) on `/v1/chat/completions`, `/v1/completions` and `/v1/embeddings`; **ZERO** hits to the mock Hub and the mock registry for the whole exchange | **PASS** (0.20s) | **PASS** (0.17s) |
| S7 | SSE survival under eviction | `--min-residency 100ms`; stream A (4×250ms chunks) mid-flight when B arrives: A completes with `data: [DONE]`; engine-event logs prove A's `stream-done` ≤ A's `stop` **<** B's `start`; B answers 200 | **PASS** (6.40s) | **PASS** (6.22s) |
| S8 | Corrupt GGUF | Seeded corrupt-magic set → engine exits immediately; `run` exits non-zero in <5s classified `class "incompatible-weights"`; the instance log (found via `llmmgr logs`) contains the engine's `invalid magic` error; `ps --json` → `[]` | **PASS** (0.08s) | **PASS** (0.26s) |
| S9 | SIGKILL no orphans | Manager SIGKILLed while an engine runs: the kernel-delivered Pdeathsig (SIGKILL) removes the engine child within 3s (zero orphans); `ps --json` reconciles the stale lease (PID + start-time check) to `[]` | **PASS** (0.23s) | **PASS** (0.15s) |

Totals: host suite 17.97s (verbose run; final re-run 17.90s); hermetic suite
17.15s (final re-run); `go test -race` 29.83s — all green, zero skips in
both modes.

## 4. Static-binary verification

### 4.1 `llmmgr` (manager) — `nix build .#llmmgr`

```text
result: /nix/store/gfz7bm3f652lxi8xiim8mfnwm2x78n9i-llmmgr-0.1.0
verify-elf --class fully-static:
  file:  /nix/store/gfz7bm3f652lxi8xiim8mfnwm2x78n9i-llmmgr-0.1.0/bin/llmmgr
  ELF:   ELF64 Advanced Micro Devices X86-64 executable
  DT_NEEDED entries: 0
  PT_INTERP: none
size: 9,710,800 bytes
```

`CGO_ENABLED=0` via `buildGoModule`: fully static, zero `DT_NEEDED`, no
`PT_INTERP` — `verify-elf --class fully-static` passes.

### 4.2 Engine (Phase 0 artifacts, host)

```text
build/out/llama.cpp/cpu-avx2/b13449-r1/llama-server     22,899,048 bytes
build/out/llama.cpp/cpu-generic/b13449-r1/llama-server  22,347,984 bytes
verify-elf --class fully-static (cpu-avx2):
  DT_NEEDED entries: 0
  PT_INTERP: none
```

(0D staged builds; full 0G gate evidence in `docs/evidence/0J-clean-host-proof.md`.)

### 4.3 Test model

`testdata/models/stories260K-f32.gguf` — 1,185,376 bytes, SHA-256
`270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`.

## 5. Verification chain (all via Nix, foreground)

| Command | Result |
| --- | --- |
| `nix develop --command go vet ./...` | pass (0 issues) |
| `nix develop --command go test -v -count=1 -timeout 20m ./tests/acceptance/...` | **all 9 scenarios PASS** (17.97s host) |
| `nix develop --command go test -race -count=1 -timeout 25m ./tests/acceptance/...` | pass (29.83s) |
| `nix develop --command go test -count=1 ./...` | pass (all 18 packages) |
| `nix develop --command golangci-lint run` | **0 issues** |
| `nix build .#llmmgr --no-link --print-build-logs` | pass (static ELF, §4.1) |
| `nix flake check` | **all checks passed** (docs-check, pkgsStatic-smoke, verify-elf-unit, recipe-contract, registry-contract, go-test, llmmgr-static). The sandboxed `go-test` check runs the same suite hermetically (fakellama; `build/out` is gitignored and absent in the sandbox) |
| Hermetic simulation on host (`build/out` moved aside, suite re-run) | all 9 scenarios PASS (17.15s) |

Frozen documents (untouched, verified after the run):

```text
-r--r--r--  ARCHITECTURE.md  75b90321b26182ba6f4915e07c5c43e1ba4d2565ab2eeb8f12ddb3f432cdd901
-r--r--r--  AGENTGUIDE.md    0c9d67e047a83de28878e2426eeb5cf67cb09427b947af14978790d88e78ee87
```

Both hashes match the pins in `flake.nix`; both files remain mode `444`.

## 6. Phase 1 checklist (1A–1O, ARCHITECTURE.md §11)

| Task | Scope | Status |
| --- | --- | --- |
| 1A | Foundation: XDG layout, five typed JSON stores, atomic writes, flock | done (frozen contract) |
| 1B | Runtime contract: workload/adapter/handle/cancellation + fake engine | done (frozen contract) |
| 1C | Reference resolution: alias expansion, pinned HF tree matching | done |
| 1D | Transfer client: redirects, retries, Range resume, integrity | done (S2 proves resume end-to-end) |
| 1E | GGUF reader: bounded parsing, shard checks | done |
| 1F | Model store: pull publication, copy/symlink imports, lookup, removal | done (S1/S2/S4 prove pull + imports + symlink revalidation) |
| 1G | Index client: snapshot verification, expiry, rollback, revocations | done (S3a/S3c prove tamper + revocation boundaries) |
| 1H | Engine installer: safe extraction, pins, rollback, prune | done (S1/S3b prove verified install + tamper rejection) |
| 1I | Hardware probes | done |
| 1J | Selection: three-stage resolver + explanation | done (S1 `--explain` report asserted) |
| 1K | Llama adapter: options, health, failure classification | done (S8 proves corrupt-weights classification against the real b13449 binary) |
| 1L | CLI composition: run/serve/model/engine/catalog/ps/logs | done (Part-1 polish commit `152caff`: interspersed flags, serve tuning flags, `--json`, `engine install --variant`, `import --alias`) |
| 1M | Supervisor: spawn, port retry, readiness race, logs, Pdeathsig | done (S8/S9 prove failed-start logs + zero-orphan supervision) |
| 1N | Router: catalog, auth, bounded queue, single-flight, SSE, TTL | done (S5/S6/S7 prove coalescing, cancellation isolation, 404 isolation, SSE eviction fairness) |
| 1O | Acceptance: nine scenarios + release evidence | **done (this document)** |

## 7. Notes, deviations & caveats

1. **Cold `engine install` requires an index bootstrap.** `pickFamilyArtifact`
   only auto-refreshes when the persisted index is fresh-but-empty; a truly
   cold store answers "channel stable lists no artifacts (… use 'llmmgr
   engine update')". The scenarios follow the documented bootstrap path
   (`engine update` once, then install). Flagged for manager review: whether
   `engine install` should bootstrap cold caches itself (the `run` path
   already does via `resolveEngineRef`).
2. **S5/S7 use the fakellama engine on every host.** Their assertions need a
   controlled load window (S5) and SSE chunk pacing (S7), which the real
   b13449 binary cannot provide (no pacing flags; the engine child env is
   sanitized to HOME/TMPDIR). The behavior under test is router-level and
   engine-independent; the real engine is exercised through the router in
   S1/S4/S6 and end-to-end in S8/S9.
3. **S8 failure surface.** A corrupt GGUF fails during `Start` (the engine
   never reaches readiness), so `run` reports the classification in the
   StartError (`class "incompatible-weights"`) rather than the post-endpoint
   `failure class:` line; the raw `invalid magic` engine output is verified
   in the per-instance log via `llmmgr logs`.
4. **Ephemeral trust material.** Every run generates fresh Ed25519 Minisign
   keys and a fresh test CA; nothing is committed, logged or reused across
   scenarios.
5. `tests/acceptance` imports `internal/` packages (same module) only for
   store-type seeding and path resolution; no production code was modified.