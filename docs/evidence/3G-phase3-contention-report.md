# 3G — Phase 3 mixed-engine contention, recovery and multi-GPU stress report

Workstream **3G** (Phase 3 contention/stress suite + real dual-engine proof +
safetensors end-to-end proof), with the **3E headroom fix**, Phase 3
(ARCHITECTURE.md §11 Phase 3 exit criterion: "mixed workloads can coexist,
drain and recover without double-booking reservations or evicting live
streams").

Date: 2026-12-18 · Host: NixOS x86_64 · All commands run via
`nix develop --command ...` per AGENTGUIDE.md §2. `ARCHITECTURE.md` and
`AGENTGUIDE.md` untouched (mode 444, SHA-256 pins verified against
`flake.nix`; `nix flake check` re-validates both pins on every run).

## 1. Scope and deliverables

- `cmd/llmmgr/cmd_serve.go` — **3E headroom fix** (one line): the serve
  command built its resource ledger with a hardcoded `0.05` headroom
  percent instead of the shared `router.DefaultHeadroomPercent` (5.0),
  silently disagreeing with every other ledger consumer. Now
  `router.LedgerFromSnapshot(snap, router.DefaultHeadroomPercent)`.
- `internal/router/contention_test.go` — the hermetic Phase-3 stress suite
  (runs inside `nix flake check` and under `-race`):
  - `TestMixedEngineChaosContention` — chaos storm, §3.
  - `TestMultiGPUSplitEvictionAndRecovery` — multi-GPU lifecycle, §4.
- `tests/acceptance/p3_contention_test.go` — the acceptance proofs:
  - `TestP3RealMixedEngineCoexistence` (P3-A) — **real** dual-engine
    proof, §5.
  - `TestP3SafetensorsSnapshotEndToEnd` (P3-B) — safetensors snapshot
    lifecycle, hermetic in the Nix sandbox, §6.
- No production code changed beyond the one-line 3E fix; no genuine
  `internal/router/residency.go` bug was found while building the suite
  (§7 documents the one scheduler behavior that initially looked like a
  test bug but was correct-by-design).

## 2. Test fixture environment (hermetic chaos storm)

Synthetic ledger (deterministic, no host dependency): 2× CUDA GPUs at
24 GiB each, 64 GiB host RAM. Router: `MaxLoaded: 3`,
`MinResidency: 40ms`, `IdleTTL: 150ms` (aggressive idle churn), fake engine
loader over loopback. Five heterogeneous catalog entries covering **all
three registered adapters**:

| Workload | Adapter | Backend | Weights | Notes |
| --- | --- | --- | --- | --- |
| `chaos-llama-small` | `llama-server` | cuda | 10 GiB | single-GPU resident |
| `chaos-ik-medium` | `ik-llama-server` | cuda | 12 GiB | flaky: every 7th cold load fails (deterministic rule, starts 3/10/17/…; pre-storm warmup guarantees the first storm request fails) |
| `chaos-llama-large-split` | `llama-server` | cuda | 32 GiB | multi-GPU tensor split |
| `chaos-mistral-safetensors-cpu` | `mistralrs` | cpu | 8 GiB | safetensors format on the third adapter |
| `chaos-impossible-giant` | `llama-server` | cuda | 64 GiB | demonstrably impossible on 2×24 GiB (48 GiB + 400 MiB driver context < 64 GiB) |

Storm shape: 3 rounds × 16 concurrent goroutines mixing non-streaming
completions, SSE streams, mid-load waiter disconnects (context deadlines),
mid-stream client disconnects, dedicated feeds for the flaky workload and
the tensor-split model, plus a periodic crash injector (every 40 ms it kills
one `StateReady` fake engine, round-robin, recording the crash timestamp
*before* `InjectCrash()`). A background checker samples
`ledger.InvariantCheck()` every millisecond for the whole storm.

## 3. Chaos storm results (`TestMixedEngineChaosContention`)

Captured run (representative; metrics vary slightly between runs because
crash timing is wall-clock driven — the assertions are invariant):

```text
chaos storm metrics: nonStreamOK=16 streamDone=12 streamCancelled=6 streamAborted=0
nonStreamCrashAbort=0 admission503=3 crashRace502=2 loadTimeout504=0 queueFull429=0
waiterDrops=0 impossibleFastFails=3 acquireLoadFails=1 injectedFailures=1
injectedCrashes=10 invariantSamples=660 invariantViolations=0
--- PASS: TestMixedEngineChaosContention (1.30s)
```

Hard assertions, all green:

- **`ledger.InvariantCheck() == nil` on EVERY sample** — 660 samples
  (≥100 enforced), zero violations: no double-booking, `ReservedBytes`
  never exceeded `UsableBytes` on cuda:0, cuda:1 or host-ram at any
  instant of the storm.
- **`impossible-giant` always fast 503 `insufficient_capacity`** — the
  synchronous post-round probe asserted 503 + the exact error code in all
  3 rounds, and the loader recorded **zero** starts for the workload
  (impossible placement fails the group before any eviction or spawn —
  ARCHITECTURE.md §8). The scheduler-level waiter driver additionally
  observed `ErrPlacementImpossible` fail fast 3 times.
- **Zero non-disconnected, non-crashed SSE streams evicted mid-stream** —
  every started stream ended either with `data: [DONE]` (12), as an
  intentional client cancel (6), or inside an injected-crash window
  (0 aborts this run; the crash-window rule is asserted, so an abort
  without a nearby injected crash fails the test). The scheduler never
  stops a resident with in-flight references: leases hold an in-flight
  count for the whole request lifetime.
- **After `Router.Close(ctx)`**: `InvariantCheck() == nil`,
  `ReservedBytes == 0` on **every** device, and zero surviving active
  handles (every fake handle is stopped or crashed).
- Intermittent cold-load failures are **deterministic, not luck**: the
  every-7th-start rule on `chaos-ik-medium` fired (1 injected failure,
  surfaced to its waiter as `engine_start_failed`); the sanity gate fails
  the test if the rule never fires.
- 10 crashes were injected mid-flight; every crash fallout was accounted
  for (admission 503s and pre-first-byte 502 `upstream_error`s — the
  proxy's only legitimate mid-stream failure class before the first byte).

## 4. Multi-GPU tensor-split lifecycle (`TestMultiGPUSplitEvictionAndRecovery`)

Fixture: 2× 24 GiB CUDA + 64 GiB host RAM. Two single-GPU models
(`split-x`, `split-y`; 10 GiB weights + 6.5 GiB KV + 256 MiB compute +
400 MiB driver context ≈ 17.125 GiB booked each — sized so the 32 GiB
split **cannot** coexist even after one drain: 24 + 6.875 = 30.875 GiB
free < 32.4 GiB needed, forcing the exact wait→drain→evict-both flow).
`MaxLoaded: 2`, `IdleTTL: 30s` (eviction is demand-driven only).

Proven end to end (all assertions green):

1. **Coexistence**: X on cuda:0, Y on cuda:1 (2 × 17.1 GiB cannot pack
   onto one 24 GiB GPU); exact per-device `ReservedBytes` verified;
   options carry `--main-gpu 0/1 --split-mode none`.
2. **Live-stream drain wait, never kill**: both models stream (~500 ms);
   the 32 GiB split's `Acquire` was still waiting 150 ms in while X and Y
   were marked **draining but still `ready` and serving** (streaming
   handles verified `StateReady` throughout — zero eviction of live
   streams).
3. **Clean eviction on drain**: both streams completed `data: [DONE]`;
   after the in-flight counts hit zero the scheduler stopped, reaped and
   released X and Y; the split was then admitted.
4. **Deterministic tensor split**: S's recorded argv carries
   `--split-mode layer --tensor-split 0.50,0.50`; each GPU booked exactly
   (32 GiB + 400 MiB)/2; host-ram booked exactly S's 256 MiB host
   overhead; X/Y handles `stopped`.
5. **Served for real**: a non-streaming completion through the router
   returned 200.
6. **Crash releases BOTH GPUs**: `InjectCrash()` on S; the ledger hit
   `ReservedBytes == 0` on cuda:0, cuda:1 **and** host-ram after the reap;
   `InvariantCheck() == nil`; slot status `failed`.
7. **Recovery**: X and Y cleanly reload — one per GPU again, with exact
   booked bytes and `--main-gpu` options intact.
8. **Close**: `assertLedgerClean` (all devices 0 reserved, invariant nil).

## 5. Real dual-engine coexistence (P3-A, host-only)

`TestP3RealMixedEngineCoexistence` drives the **real** engines behind ONE
production `router.Router`:

| Engine | Build output | Commit |
| --- | --- | --- |
| llama.cpp | `build/out/llama.cpp/cpu-avx2/b13449-r1/llama-server` | `0e66caddc718cfabf35b7c04c4097a8cfa26eb4e` |
| ik_llama.cpp | `build/out/ik_llama.cpp/cpu-avx2/main-d3d432da-r1/llama-server` | `d3d432da88ac67a9a16b1d7be8ed7da0b85e319b` |

Shared model file: `testdata/models/stories260K-f32.gguf` (1,185,376
bytes, sha256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`),
run from a byte-identical temp-dir copy (the ik engine's default
`LOG_TARGET` would otherwise drop `./llama.log` into the git-tracked
`testdata/` tree — same guard the ikllama conformance test uses).

Setup: production `supervisor.Supervisor` with a persistent
`store.Manager`, `llama.NewAdapter(nil)` + `ikllama.NewAdapter(nil)`
registered; `router.NewRouter(Config{MaxLoaded: 2, Ledger: hostLedger})`
over the real `hwdetect` probe (synthetic host-RAM ledger fallback); the
two workloads differ in engine identity so the residency key (model-set
digest + engine digest + executable path) never collides — asserted.

Results (captured, `--- PASS (0.31s)` on this host):

- 4 concurrent requests — non-streaming + SSE against **both** engines —
  all returned HTTP 200: non-stream bodies parsed with non-empty
  `choices[0].message.content`; both SSE streams contained `data:` chunks
  and terminated with `data: [DONE]`.
- `GET /v1/models` reported **both** `p3-llama` and `p3-ik` as
  `status: "ready"` **simultaneously** (two real engine processes, one
  model file, one router).
- `ledger.InvariantCheck() == nil` with both residents booked.
- `Router.Close()`: both child PIDs verified fully reaped
  (`syscall.Kill(pid, 0)` → `ESRCH` within 15 s); `supervisor.ListLeases`
  empty; `engineInventory.json` `Leases` empty; every ledger device at
  `ReservedBytes == 0`.

The test skips cleanly (never fails) when either build output is absent —
that is the Nix check sandbox, where the hermetic suite (§3, §4, §6) is
the gate.

## 6. Safetensors snapshot end-to-end (P3-B, hermetic)

`TestP3SafetensorsSnapshotEndToEnd` runs the full lifecycle with **no**
engine binary and **no** network (runs inside `nix flake check`):

1. 2-shard synthetic safetensors snapshot dir (config.json,
   tokenizer.json, index, 2 shards) → real `llmmgr import <dir> --copy`
   via the built CLI (note: `import` has no `--json` flag; the import is
   verified through the inventory, per §6.2).
2. `modelInventory.json`: exactly one set, `Format == "safetensors"`,
   origin `import-copy`, 5 members (config/tokenizer/index/2 shards), and
   the parsed config metadata: `Architecture=llama`,
   `ContextLength=4096`, `LayerCount=2`, `KVHeads=1`,
   `HeadDim=32` (hidden_size 64 / 2 heads), `QuantType=bfloat16`
   (`torch_dtype`).
3. The verified mistralrs argv from `mistralrs.Adapter.BuildCmd`:
   `serve -m <snapshot-dir> --format plain` (+ host/port/`--no-ui`) with
   `HF_HUB_OFFLINE=1` in the sanitized env (3B's audited contract).
4. Routed traffic through the production `router.Router` with a
   `ResourceLedger` (fake loader serves; no mistralrs binary exists — 3B
   was audit-only): non-stream 200 with content, SSE to `data: [DONE]`,
   invariant clean while resident and after `Close`, every device back to
   0 reserved bytes.
5. The engine-side model ID was `"default"` — proving
   `TranslateModelID` (mistralrs has no alias flag) actually flowed
   through the router to the engine request.

## 7. Notes, corrections and honesty

- **3E headroom fix**: `cmd/llmmgr/cmd_serve.go` line 146 now uses
  `router.DefaultHeadroomPercent` (5.0) like every other ledger consumer
  instead of the hardcoded `0.05`. One line, comment updated. Covered by
  the existing serve tests (all green).
- **Not a bug**: the first multi-GPU draft observed the scheduler placing
  the 32 GiB split as `0.70,0.30` *co-resident* with Y instead of evicting
  both — that was **correct** behavior (the plan fit the free capacity
  without double-booking; the invariant held). The test was re-sized (§4)
  so coexistence is arithmetically impossible and the
  wait→drain→evict-both→0.50/0.50 flow is what's exercised.
- **Chaos determinism**: the intermittent-failure rule is a deterministic
  counter (every 7th start of `chaos-ik-medium` from the 3rd), so the
  "intermittent cold-load failure" driver can never silently stop firing;
  the test fails if it does.
- **3C (ARM64 / Jetson) remains deferred** per ARCHITECTURE.md §5 target
  priorities P2 — no ARM hardware work is claimed or performed here.
- No `internal/router/residency.go` change was needed: the suite found no
  production bug in the scheduler, ledger or proxy (the only production
  change in this workstream is the 3E one-liner).

## 8. Verification (all foreground, `nix develop --command`)

| Gate | Command | Result |
| --- | --- | --- |
| vet | `go vet ./...` | PASS |
| targeted suite | `go test -count=1 -run 'TestMixedEngineChaosContention\|TestMultiGPUSplitEvictionAndRecovery' -v ./internal/router/` | PASS (1.30s + 0.77s) |
| P3-B | `go test -count=1 -run 'TestP3SafetensorsSnapshotEndToEnd' -v ./tests/acceptance/` | PASS |
| P3-A | `go test -count=1 -run 'TestP3RealMixedEngineCoexistence' -v ./tests/acceptance/` | PASS (0.31s, real engines present on host) |
| packages | `go test -count=1 ./internal/router/... ./tests/acceptance/...` | PASS (router 8.1s, acceptance 17.9s) |
| race | `go test -race -count=1 ./internal/router/... ./tests/acceptance/...` | PASS (router 9.2s, acceptance 29.9s) |
| full repo | `go test -count=1 ./...` | PASS (all packages) |
| lint | `golangci-lint run` | PASS (0 issues, default linters — no repo `.golangci.yml`) |
| build | `nix build .#llmmgr --no-link --print-build-logs` | PASS |
| flake check | `nix flake check` | PASS — all 5 checks incl. SHA-pinned frozen docs |
| frozen docs | `ls -l ARCHITECTURE.md AGENTGUIDE.md` | `-r--r--r--`; sha256 `75b90321…` / `0c9d67e0…` match the `flake.nix` pins |

`git add` preceded every Nix command (dirty-tree warnings are expected and
harmless; the flake's frozen-doc check validates the working-tree files,
which are untouched).