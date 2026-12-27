# Project review and next experiments

Review baseline `dev` at `e3e8917`, December 2026. This is an engineering
assessment and a list of proposals. See the [command reference](cli.md)
for what a particular checkout actually supports.

## Recommendation

Make the first successful request the unit of success. A user can currently
install an engine, register a model and get a healthy router while the route
their client needs is unavailable. Make the same provisioning verdict useful
before deployment, from the dashboard and during an upgrade. Then measure
where the time goes between accepting a request and delivering a token.

## Evidence from this review

- **Acquisition.** A test interrupted verification after all bytes arrived.
  The next download fetched the body again. With matching bookkeeping, size
  and expected digest, the transfer now rehashes the staged file locally.
  A chunked response previously wrote a 256 KiB chunk for a 16-byte expected
  file. The transfer now rejects that write. On a bad size the next
  configured mirror starts from byte zero. A digest mismatch stops the
  transfer. Paused shards wait before verification, including local recovery.
- **Local storage.** A fresh safetensors copy previously hashed the source
  and then read it again to copy it. GGUF and safetensors now share staging.
  If staging runs out of space, the importer rules out impossible matches
  using file names, roles and sizes. A repeat import verifies the existing
  copy or link before attaching aliases, even when the content is also
  present under another name or from the Hub. With complete Hub metadata,
  a pull can verify an existing copy before downloading. Two repositories
  forced to finish the same download together left one usable copy. Cleanup
  preserves shared projectors and requested companions. Concurrent imports
  under four names produced one copy with all four aliases. A new set still
  needs room for all its files. A failed multi-file import now removes
  newly placed files after checking that no published set needs them.
  Existing files and external targets survive cleanup. A directory in place
  of a managed weight now blocks removal before the inventory changes.
- **Serving.** A truncated request could reach parsing even when its body
  was shorter than the declared length. The router now fails the read and
  releases the reservation. A managed weight file with changed length is
  rejected during workload resolution. When a health probe wins the race
  with a child reporting a port conflict, startup now uses the same bounded
  retry as an early process exit. Each attempt uses its own error tail.
  If the engine exits with an error while the health check fails, the
  startup error retains both the probe diagnostic and the process status.
  After an abrupt manager exit, Linux can leave a dead child in the
  process table. Lease reconciliation now checks the state and thread
  count alongside the start time so the dead child stops blocking removal.
- **Catalog.** The router and TUI had a batch cache for engine work but
  reloaded model inventory for every ID. With 64 missing IDs and one local
  model on Linux amd64, the median of three 300 ms benchmark runs went
  from 1.90 ms to 0.095 ms per refresh. Allocations fell from roughly
  3,405 to 628. This isolates local lookup. It excludes engine validation,
  hardware probes, inference, network latency and terminal rendering.
- **Optimization.** The CLI constructed candidate paths from inventory
  while the TUI called the installer. Both now use the installer. Cache
  lookup uses the same full key as measurement, including executable,
  protocol and driver. The server benchmark rejects empty streams and
  in-band errors, including errors after partial output. The optimizer skips
  cached responses with no first content measurement. If two runs of the
  same configuration finish in the same second, the last saved result wins.
  JSON reports remain parseable with profile warnings and save confirmations.
- **Releases.** Tests now directly exercise numeric ordering, retained
  build names and hardware identity in `internal/engines/release`. The
  upstream checker keeps its GitHub token on the original HTTPS request
  and closes failed responses. Offline redirect and diagnostic tests use
  a synthetic token. Real backend qualification remains specific to a build
  and host. See
  [the evidence index](evidence/README.md).

Reproduce the catalog measurement with the same benchmark file on both
revisions. The original baseline lacks the benchmark.

```sh
nix develop --command go test ./internal/app -run '^$' \
  -bench '^BenchmarkCatalogMissingModels$' -count=3 -benchtime=300ms -benchmem
```

## Independent feature proposals implemented for evaluation

All four proposals below were merged for `v0.6.3`.

| Branch | Question the user can answer | Boundary |
| --- | --- | --- |
| `feat/catalog-preflight` | Will this public ID resolve locally and expose my client's required operation? | Uses the router resolver. Live inference and remote capacity need separate tests. |
| `feat/offline-model-verification` | Did the files survive a backup, move or interrupted disk copy? | Compares against recorded local identity. Does no repairs. |
| `feat/model-removal-preview` | Which aliases, links and files will I lose? | Reports logical bytes and live leases. Actual removal rechecks ownership. |
| `feat/router-latency-metrics` | How much time goes to engine startup, admission, the first response bytes and streaming? | Prometheus histograms, JSON and dashboard means. Failed starts are separate. First bytes may be SSE heartbeats. |

## What ran on real hardware

With all four features combined in a temporary checkout, the bundled
`stories260K-f32.gguf` fixture and a local `llama.cpp` CPU build completed
the following loop three times in isolated XDG directories.

1. Copy and verify the model. Check that the public ID accepts chat and
   rejects an unavailable embedding route without starting an engine.
2. Serve a streaming chat request. Check that the timing report has one
   observation for each phase and omits the prompt and public model ID.
3. Preview removal during the live lease and confirm that removal fails.
   Stop the router, check that the lease disappeared, remove the copy and
   confirm the original file remains. The catalog check now fails.

On the shared reliability branch, the real CPU tests covered supervised
inference, benchmark persistence and serving `llama.cpp` alongside
`ik_llama.cpp`. The NixOS RTX 3090 test covered CUDA layer placement,
streaming, benchmark JSON, simultaneous CPU and GPU serving, and shutdown.
These are local checks with tiny weights. The Hub and registry tests use
fixtures. Results say nothing about throughput on production-size models.

To repeat the hardware tests with matching local builds in `build/out`,
check the verbose output for skips when binaries or GPU resources are absent.

```sh
nix develop --command go test -v -count=1 -timeout 30m \
  -run '^Test(RealLlamaServerSupervised|RealLlamaServerBench|P3RealMixedEngineCoexistence|LocalNixOSRTX3090Turnkey)$' \
  ./internal/engines/supervisor ./internal/bench ./tests/acceptance
```

## Next experiments, in order

### 1. Show the consequences of a catalog change before reload

Compare the current and candidate catalogs in memory using
[the shared resolver](../internal/app/catalog.go). Show added and removed IDs,
route losses, changed engine choices and which existing workloads can stay
resident. Start with a local report. Keep explicit operator control over reload.

**Acceptance test.** Change a chat entry to embeddings while it has an
active SSE stream. The preview names the lost chat route. Preview starts no
process and changes no state. A failed reload keeps the old catalog and the
stream finishes. A valid reload affects new requests.

### 2. Compare time to first content through the router and directly

The [server benchmark](../internal/bench/server.go) already measures the
first nonempty chat content delta directly from the engine. The timing
branch measures transport and scheduling at the router. Extend the benchmark
to target a routed public ID and compare the same workload through both
paths. Add explicit parsers for other stream protocols. Keep prompts and
session data out of labels.

**Acceptance test.** A fake engine sends an immediate SSE comment, then a
role event and a delayed text delta. The router records the first write
while the benchmark records the later text. A long generation should leave
the first-content distribution unchanged.

### 3. Rehearse fleet placement without sending prompts

Feed a synthetic workload mix and a captured capacity snapshot through
[the placement rules](../internal/router/cluster_placement.go). Compare
worker loss, session affinity, a second replica and different idle TTLs.
Use anonymous workload classes and relative arrival times. Label predicted
queue pressure separately from measured throughput.

**Acceptance test.** Replay two long sessions and short independent requests
against heterogeneous fake workers. Same inputs produce the same decisions.
No result exceeds reserved memory or routes a pinned model to the wrong
host. Compare predictions with the existing contention suite before showing
recommendations.

### 4. Estimate peak disk use before a bulk copy

Extend the existing scan preview with total logical input bytes, likely
duplicates and the highest temporary space requirement on each destination.
Use relative names and sizes only to narrow possible matches. A definitive
duplicate requires content verification.

**Acceptance test.** Scan two copies of a split model and one incomplete
snapshot on a different filesystem. Show input size, a range for required
space and the missing shard. A preview never stages files or updates aliases.

### 5. Make an engine update earn promotion

Use a tiny operator-selected local workload to compare the candidate with
the active build before activation. Check a required route, stream completion,
memory headroom and a bounded latency regression. Preserve pins, revocation
checks and the last-known-good pointer. Avoid automatic promotion based on
one noisy sample.

**Acceptance test.** A candidate that starts but drops its first stream
never becomes active. A healthy candidate can be selected explicitly after
the comparison. The old binary remains available for rollback.

### 6. Test the whole operator journey on every interface

Use one fixture for CLI, TUI and HTTP assertions. Start with an empty
inventory, import, expose, serve, change a profile, reload, stop and remove.
Verify JSON output, narrow terminal layouts, keyboard-only operation and
recovery from a missing external target. Link failing steps to the relevant
troubleshooting entry.

**Acceptance test.** Run the flow offline using the fake engine. All three
interfaces agree on the public ID, available routes and why a load failed.
No live lease, child process or model file remains at the end.

## What to defer

Keep the five-store contract until measured lock hold times justify a
migration. Preserve the process boundary when adding engines. Defer new
stateful media endpoints until job ownership, cancellation and retention
are defined in the [route contracts](evidence/endpoint-coverage.md).
