# Runtime Adapter Contract v1 — frozen contract

> **Status: FROZEN (v1).** Producer: workstream 1B. Consumers: 1J (selection),
> 1K (llama-server adapter), 1L (CLI composition), 1M (supervisor), 1N
> (router), 1O (acceptance), 2A (runtime profiles), 2E (experimental
> engine), 3B (Rust engine). This document and `internal/engines/adapters/`
> (including the `fake/` test package) are the authoritative definition of
> the runtime contract. Changes require an explicit contract version bump
> and owner approval — see §10.
>
> The model-set identity (`store.ModelSet`, set digests, member records) is
> bound by the frozen 1A store contract (`docs/contracts/store-layout.md`
> §3.3) and the registry artifact identity by the frozen 0B contract
> (`docs/contracts/registry-schema.md`); this contract consumes them, never
> redefines them.
>
> **Amendment 2026-12-18 (owner-approved, Option 1 `prebuilt-upstream`):**
> `EngineRef.Origin` and `EngineRef.Linkage` gained the value
> `prebuilt-upstream` — the classification of an engine installed directly
> from a verified official upstream Linux release (`mode = "prebuilt"`,
> `llmmgr engine install-prebuilt`). No existing value changed meaning and
> no fixture changed; implements the owner-approved `ARCHITECTURE.md`
> §1/§4/§5/§6 amendment. See §2.1.

Related frozen docs: `ARCHITECTURE.md` §3 (model file sets), §5 (linkage
policy), §7 (runtime adapters & supervision), §9 (router, residency), §11
(work split). Go implementation: `internal/engines/adapters/`
(`workload.go`, `capabilities.go`, `adapter.go`, `lifecycle.go`) and
`internal/engines/adapters/fake/` (deterministic fake engine, adapter and
loader). Contract fixture: `testdata/runtime/workload-valid.json`.

## 1. Scope

One **workload** is one fully resolved, spawn-ready unit of work: a model
file set, its resolved members with absolute paths, the selected engine
executable reference, and the normalized runtime options. Everything
downstream — adapters, supervisor, CLI, router — consumes `Workload` and
never re-resolves references, guesses paths or re-interprets options.

The contract has five parts:

1. **Workload** (§2–§4): `EngineRef`, `RuntimeOptions`, `ResolvedMember`,
   `Workload`, validation rules, weights/projector helpers.
2. **ResidencyKey** (§5): the deterministic residency identity.
3. **Capabilities** (§6): the engine capability record and pre-spawn
   workload validation.
4. **Adapter** (§7–§8): the narrow interface (`BuildCmd`, `HealthCheck`,
   `ParseError`, `TranslateModelID`), `CmdSpec`, error classes and the
   `(name, version)` registry.
5. **Lifecycle** (§9): `InstanceState` transitions, `StateEvent`,
   `ExitResult`, `ProcessHandle`, `WorkloadLoader`, cancellation semantics.

## 2. Workload

```go
type Workload struct {
    ID            string           // unique workload instance request ID
    ModelSet      store.ModelSet   // frozen 1A file-set identity (§3.3)
    Members       []ResolvedMember // resolved members with absolute paths
    Engine        EngineRef        // selected engine executable reference
    Options       RuntimeOptions   // normalized runtime profile
    PublicModelID string           // router-facing catalog ID (may be "")
}
```

### 2.1 EngineRef

| Field | Type | Rule |
| --- | --- | --- |
| `Digest` | string | REQUIRED. Archive/install digest (registry artifact sha256, local-build digest, or external binary content digest). 64-char lowercase hex. |
| `ExecutableSHA256` | string | OPTIONAL but validated when set: 64-char lowercase hex digest of the executable binary. |
| `ExecutablePath` | string | REQUIRED. Validated absolute, canonical path of the engine executable (no control characters). |
| `Name`, `Variant`, `Version` | string | Engine family, variant slug, upstream+recipe version (e.g. `b13449-r1`). No control characters. |
| `Adapter`, `AdapterVersion` | string, int | Adapter identifier (e.g. `llama-server`) and contract version (`>= 1`; `1` in v1). |
| `Backend` | string | `cpu` \| `cuda` \| `vulkan` \| `metal` \| `sycl` \| `rocm` for `registry`/`local-build`/`prebuilt-upstream` origins; may be empty for `external` binaries with unknown backend. |
| `Linkage` | string | `fully-static` \| `driver-dependent` \| `external` \| `prebuilt-upstream` \| `managed-python` (ARCHITECTURE.md §5; `prebuilt-upstream` added by the 2026-12-18 Option 1 amendment; `managed-python` added for signed private-Python `vllm` installs). `external` never appears on a registry artifact; `prebuilt-upstream` only on engines installed directly from verified official upstream releases (`llmmgr engine install-prebuilt`). |
| `Origin` | string | `registry` \| `local-build` \| `external` \| `prebuilt-upstream` (same amendment: the install origin recorded by `engine install-prebuilt`). |
| `Features` | []string | Engine-advertised capability feature slugs (registry-schema.md §4.3). |
| `SupportedArchitectures` | []string \| nil | **Frozen 0B/1A distinction: `nil` = compatibility UNKNOWN** (no tested model architectures reported — never assume compatibility), **empty non-nil slice = tested, no model architectures verified as supported** (negative evidence). The two must never be conflated. |

### 2.2 RuntimeOptions

The manager owns option semantics (ARCHITECTURE.md §7); adapters translate
options into engine argv, never the other way around.

| Field | Type | Rule |
| --- | --- | --- |
| `ContextSize` | int | Context window in tokens; `0` = engine default; `< 0` rejected. |
| `Threads` | int | CPU thread count; `0` = engine default; `< 0` rejected. |
| `GPULayers` | *int | **nil = auto** (engine default), `0` = CPU only, `-1` = all layers, `n > 0` = n layers. `< -1` rejected. |
| `ParallelSlots` | int | Parallel request slots; `0` = engine default. |
| `BatchSize` | int | Logical batch size; `0` = engine default. |
| `FlashAttention` | *bool | **nil = engine default**, `false` = off, `true` = on. |
| `KVCacheTypeK`, `KVCacheTypeV` | string | KV-cache quantization types; `""` = engine default. `f16`/`bf16` mean unquantized; any other non-empty value requests quantization. No control characters. |
| `Embeddings` | bool | Requests an embeddings-capable workload. |
| `Vision` | bool | Requests a vision workload; **requires an `mmproj` member** (enforced by `Workload.Validate`). |
| `ExtraArgs` | []string | Additional engine arguments appended verbatim to argv. **Validated: no NUL bytes.** |

### 2.3 ResolvedMember

| Field | Type | Rule |
| --- | --- | --- |
| `Role` | string | One of `weights`, `weights-shard`, `mmproj`, `config`, `tokenizer` (closed set). `config`/`tokenizer` are reserved for later safetensors snapshot sets (ARCHITECTURE.md §11, 3A). |
| `RelativePath` | string | Path relative to the model set base directory (non-empty, no leading `/`, no `.`/`..`/empty segments, no backslashes, no control characters). Preserved so engines discover siblings by convention (ARCHITECTURE.md §3). |
| `AbsPath` | string | Validated absolute, canonical path; no control characters. |
| `Size` | int64 | `>= 0`. |
| `SHA256` | string | 64-char lowercase hex content digest. |

**Role mapping (frozen):** workstream 1L maps the store-level roles onto
adapter roles when building a `Workload`: a single store `model` member
becomes `weights`, split shards (`*-00001-of-*.gguf` etc.) become
`weights-shard`, and store `mmproj` stays `mmproj` (store-layout.md §3.3).

Duplicate `(role, relative_path)` pairs and duplicate `AbsPath` values are
rejected. `Workload.Validate()` rejects an empty member list, an invalid
model set digest, any engine-reference violation (§2.1), any option-range
violation (§2.2) and a vision workload without an `mmproj` member.

### 2.4 Weights & projector helpers

- `PrimaryWeightsPath() (string, error)` — the single `weights` member, or
  the `00001-of-*` first shard of a split set (shard naming
  `-NNNNN-of-MMMMM`, e.g. `model-00001-of-00004.gguf`). Errors on no
  weights, multiple single-weight members, a malformed shard name or a
  split set without its first shard. Engines discover the remaining shards
  by convention from this path.
- `MMProjPath() (string, bool)` — the `mmproj` member path, if present.

## 3. JSON encoding

All contract types carry stable JSON tags (snake_case) so fixtures, logs
and future persisted profiles round-trip. Pointer options marshal as
`null` (unset) versus explicit values; `SupportedArchitectures` marshals
`nil` as `null` (unknown) and an empty slice as `[]` (tested-none),
matching the frozen 0B/1A convention.

## 4. Canonical fixture

`testdata/runtime/workload-valid.json` is the canonical valid workload
fixture (split GGUF set + mmproj, registry CPU engine, explicit options).
The contract test recomputes `ResidencyKey` and compares it to the
committed `expected_residency_key`, pinning the key encoding of §5.

## 5. ResidencyKey (frozen)

`ResidencyKey() string` returns the lowercase hex SHA-256 of a canonical
encoding over:

1. `ModelSet.SetDigest` (model identity),
2. `Engine.Digest` and `Engine.ExecutablePath` (engine identity),
3. the **normalized** `RuntimeOptions` (effective profile).

ARCHITECTURE.md §9: "Key residency by model digest, engine digest and
effective options so incompatible profiles never share a process."

**Canonical encoding** (line-oriented; every line is `<key>=<value>\n`):

| Line | Value |
| --- | --- |
| `set=<len>:<raw>` | length-prefixed set digest |
| `engine=<len>:<raw>` | length-prefixed engine digest |
| `exe=<len>:<raw>` | length-prefixed executable path |
| `ctx=<int>`, `threads=<int>`, `slots=<int>`, `batch=<int>` | integers |
| `gpu=auto` \| `gpu=<int>` | nil vs explicit GPU layers |
| `flash=unset` \| `flash=off` \| `flash=on` | nil vs explicit flash attention |
| `kvc=<len>:<raw>`, `kvv=<len>:<raw>` | length-prefixed KV cache types |
| `emb=0|1`, `vis=0|1` | booleans |
| `extra=<count>` then `arg<i>=<len>:<raw>` per arg | count-prefixed extra args |

Length prefixes make the encoding injective regardless of field content;
nil-vs-set pointer states and extra-arg counts are distinguished.

**Guarantees (frozen):**

- Deterministic: the same workload always yields the same key.
- Distinct: any change to the set digest, engine digest, executable path or
  one option field yields a different key.
- `PublicModelID` is **deliberately excluded**: one resident engine may
  serve several public IDs via `Adapter.TranslateModelID`.
- Member list ordering/content does not affect the key (the set digest
  carries member identity).

## 6. Capabilities & pre-spawn validation

```go
type Capabilities struct {
    Formats                 []string   // supported model formats; empty = none
    Architectures           []string   // nil = unknown, empty = tested-none (§2.1)
    Backends                []string
    Endpoints               []Endpoint // health, models, chat.completions, completions, embeddings, images.generations, images.edits
    SupportsVision          bool
    SupportsEmbeddings      bool
    SupportsFlashAttention  bool
    SupportsKVCacheQuant    bool
    SupportsStreaming       bool
    SupportsGPULayers       bool       // CPU-only engines must report false
    SupportsImageGeneration bool       // diffusion engines (sd-server)
}
```

`Capabilities.ValidateWorkload(Workload) error` rejects, **before spawn**,
with actionable messages (ARCHITECTURE.md §7: "The manager owns option
semantics. Reject unsupported requested features before spawn"):

1. an invalid workload (§2.3);
2. an unsupported model format (format from `ModelSet.Format`, else the
   primary weights file extension);
3. a known model architecture that is not supported — honoring the
   frozen distinction: `nil` architectures (unknown) never reject, an
   empty list (tested-none) rejects any known architecture;
4. requested `Embeddings` without `SupportsEmbeddings`;
5. requested `Vision` without `SupportsVision` (and without an `mmproj`
   member);
6. explicitly-enabled `FlashAttention` without `SupportsFlashAttention`;
7. requested KV-cache quantization (any type other than `""`/`f16`/`bf16`)
   without `SupportsKVCacheQuant`;
8. GPU layer offload (`GPULayers` set to anything other than `0`/nil)
   without `SupportsGPULayers`.

## 7. Adapter interface

```go
type Adapter interface {
    Name() string
    Version() int
    Capabilities(engine EngineRef) Capabilities
    BuildCmd(workload Workload, host string, port int) (CmdSpec, error)
    HealthCheck(ctx context.Context, endpoint string) HealthResult
    ParseError(stderrTail string) ClassifiedError
    TranslateModelID(publicID string, workload Workload) string
}
```

Narrow by design (ARCHITECTURE.md §7: "a narrow internal interface rather
than a general plugin framework"). Adapters are compiled in and resolved by
`(Name, Version)` through `Registry` (`Register`, `Lookup`, `Latest`);
duplicate `(name, version)` registrations are rejected. One implementation
exists per engine family (`llama-server`, `ik-llama-server`, `mistralrs`,
`sd-server`, `seppia`, and `vllm`).

- `BuildCmd` validates the workload and host/port, then produces a
  `CmdSpec`: the executable path, an argument vector of individual
  validated arguments (never a shell), the **explicit sanitized
  environment** (`Env` — never the inherited one: no secrets, no loader
  overrides such as `LD_*`, ARCHITECTURE.md §7 step 3) and the working
  directory.
- `HealthCheck(ctx, endpoint)` probes the engine's base URL and returns a
  `HealthResult` with `State` ∈ {`loading`, `ready`, `failed`}, the
  observed `StatusCode`, a `Message` and the transport `Err`. It must
  honor context cancellation.
- `ParseError(stderrTail)` classifies a bounded stderr tail into an
  `ErrorClass` (§8).
- `TranslateModelID(publicID, workload)` maps a router-facing public ID
  onto the model identifier the engine expects (ARCHITECTURE.md §9).

## 8. Error classes

| Class | Value | Retryable | Meaning |
| --- | --- | --- | --- |
| `ErrClassNone` | `none` | — | No failure parsed. |
| `ErrClassIncompatibleWeights` | `incompatible-weights` | no | Model set cannot run on this engine build (unknown architecture, unsupported quant, corrupted weights). |
| `ErrClassInsufficientMemory` | `insufficient-memory` | no | RAM/VRAM allocation failed. |
| `ErrClassUnsupportedDevice` | `unsupported-device` | no | No usable device/backend (missing driver, Vulkan or Level Zero loader, HIP runtime, incompatible SM or gfx target). |
| `ErrClassAddressInUse` | `address-in-use` | **yes** | Port already bound: retryable on an ephemeral port bind race (ARCHITECTURE.md §7 step 2: reserve, release just before spawn, retry boundedly on a confirmed bind race). |
| `ErrClassInvalidArgs` | `invalid-args` | no | Engine rejected the argument vector. |
| `ErrClassModelNotFound` | `model-not-found` | no | Engine could not find/open the model file set. |
| `ErrClassUnknown` | `unknown` | no | Unclassified failure. |

`ClassifiedError` carries `Class`, a one-line `Summary`, `Retryable` and
the bounded `StderrTail` the classification was derived from.

## 9. Lifecycle, process handle & loader

### 9.1 Instance states (frozen transition graph)

```text
pulling → starting → ready → stopping → stopped
            │          │         │
            └──────────┴────┬────┘
                         crashed   (terminal)
```

`pulling → starting` (skipped for local sets); `starting → ready |
stopping | crashed`; `ready → stopping | crashed`; `stopping → stopped |
crashed`; `stopped` and `crashed` are terminal. Unexpected startup or
runtime exit enters `crashed`; intentional shutdown goes through
`stopping → stopped` (ARCHITECTURE.md §7 step 1). `ValidTransition(from,
to)` is the frozen checker.

### 9.2 StateEvent & ExitResult

- `StateEvent`: `InstanceID`, `State`, `At time.Time`, `Message` — one
  observed state change (logging, `ps`, router availability metadata).
- `ExitResult`: `ExitCode`, `Signal`, `Err`, `Classified ClassifiedError`,
  `ExitedAt time.Time`, `Intentional bool` — the terminal outcome of one
  supervised process. Intentional shutdowns carry `ErrClassNone` and
  `Intentional = true`.

### 9.3 ProcessHandle

```go
type ProcessHandle interface {
    ID() string
    Workload() Workload
    ResidencyKey() string
    Endpoint() string          // e.g. "http://127.0.0.1:<port>"
    PID() int
    State() InstanceState
    Wait() <-chan ExitResult   // exactly one delivery, buffered
    LogPath() string
    LogTail(maxBytes int) string
    Stop(ctx context.Context) error
}
```

Implemented by the 1M supervisor in production; consumed by 1L (run/ps/
logs) and 1N (proxy, residency, eviction). `Wait` receives **exactly one**
`ExitResult` when the process exits. `Stop` is idempotent on an exited
instance and honors `ctx` cancellation while shutting down.

### 9.4 WorkloadLoader

```go
type WorkloadLoader interface {
    Start(ctx context.Context, workload Workload) (ProcessHandle, error)
}
```

The seam through which 1L and 1N start and stop workloads: in production
backed by the 1M supervisor, in tests by `fake.Loader`. `Start` validates
the workload, spawns (or coalesces into one startup for the same residency
key) and waits for readiness, honoring `ctx` cancellation.

### 9.5 Cancellation semantics (frozen)

- Every blocking contract operation takes a `context.Context`:
  `WorkloadLoader.Start`, `ProcessHandle.Stop`, `Adapter.HealthCheck`.
- `HealthCheck` with a canceled context returns `HealthFailed` with the
  context error in `Err` — polling never hangs.
- Router request cancellation (ARCHITECTURE.md §9 step 4) propagates
  upstream to the engine: an SSE stream whose client disconnects must be
  observed by the engine (the fake engine tracks these via its request
  context; `Server.Cancellations()` exposes the count for tests).
- Disconnecting a cold-load waiter must not cancel a load still needed by
  others (ARCHITECTURE.md §9 step 3) — that is loader/scheduler policy,
  but the contract requires `Start` cancellation to be per-caller.

## 10. Fake engine & adapter (testing seam)

`internal/engines/adapters/fake/` is part of the contract surface:

- `Server`: pure `net/http` fake engine — `/health` (configurable loading
  ticks → ready, or terminal 503 failure), `/v1/models`,
  `/v1/chat/completions` (non-streaming and SSE `stream: true` with
  configurable chunk delay and client-disconnect cancellation tracking),
  `/v1/completions`, `/v1/embeddings`. OpenAI-shaped envelopes.
- `Adapter`: fake `adapters.Adapter` with configurable capabilities and
  `ParseError` patterns covering every `ErrorClass`.
- `Loader` / `FakeHandle`: fake `adapters.WorkloadLoader` /
  `adapters.ProcessHandle` with configurable start delay, start failure,
  crash injection (`InjectCrash`, `CrashAfter`), graceful stop, per-handle
  log files and a bounded diagnostic ring, and per-handle `Server`
  endpoints ready for direct HTTP proxying in 1N router tests.

## 11. Fixtures & tests

- `testdata/runtime/workload-valid.json` — canonical valid workload with
  the pinned `expected_residency_key` (§4).
- `internal/engines/adapters/*_test.go` — workload validation, weights/
  projector helpers, residency-key determinism/distinctness, capability
  rejections, registry behavior, transition graph.
- `internal/engines/adapters/fake/*_test.go` — fake server endpoints,
  SSE streaming + cancellation, adapter argv/health/ParseError, loader
  lifecycle and a full end-to-end run (start → health → models → chat →
  stream → completions → embeddings → crash/stop).

Fixtures are part of the contract: contract changes must update fixtures
in the same change.

## 12. Versioning rules

1. The contract is frozen at **v1** (`AdapterVersion = 1`). Any field-level
   change (new field, changed domain, new rejection rule, changed key
   encoding, changed transition graph) requires a contract version bump
   with a migration plan, owner approval and updated fixtures.
2. The `ResidencyKey` encoding (§5) and the fixture key (§4) are pinned:
   a change silently breaks residency accounting and must be treated as a
   breaking contract change.
3. `Capabilities.Architectures` and `EngineRef.SupportedArchitectures`
   keep the frozen `nil` (unknown) vs empty (tested-none) distinction;
   consumers must never conflate them (registry-schema.md §4.3).
4. New adapters register under new `(name, version)` pairs; existing
   pairs are immutable within a manager release.
