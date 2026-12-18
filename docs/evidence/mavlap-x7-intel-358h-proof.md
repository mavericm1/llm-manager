# Cross-host zero-toolchain verification — `mavlap-x7` (Intel Core Ultra X7 358H)

Date: 2026-12-18 (UTC). Branch `main` @ `2f15a1c`. This is the empirical
record of running the freshly built static `llmmgr` and all three staged
static CPU engines on a **different physical host** (`mavlap-x7`) with
**zero Nix, zero toolchain, zero dynamic libraries** — pure prebuilt static
binaries copied from the build host (`gibson`) into an isolated
`/tmp/llmmgr-x7-test/` tree with isolated `XDG_*` directories.

Method (portability proof constraints):

- `llmmgr` and every engine were executed on `mavlap-x7` **without using
  `nix` on `mavlap-x7`** — the host has Nix installed, but nothing in this
  proof invokes it for any `llmmgr`/engine execution. The only on-host
  tooling used was `readelf` for *inspection* of copied ELFs (never to run
  anything) and `python3` to parse JSON output.
- All state lived under isolated
  `XDG_CONFIG_HOME=/tmp/llmmgr-x7-test/xdg/config`,
  `XDG_DATA_HOME=…/xdg/data`, `XDG_CACHE_HOME=…/xdg/cache`,
  `XDG_STATE_HOME=…/xdg/state`. Verified afterwards:
  **no `llm-manager` state exists in the host's real `~/.local`** and the
  temp tree was fully removed (last section).

## 1. Host facts (`mavlap-x7`)

| Fact | Value |
| --- | --- |
| CPU | `Intel(R) Core(TM) Ultra X7 358H` (Panther Lake) |
| Cores | 16 logical / 16 physical (`nproc` = 16) |
| ISA features (relevant) | `avx2`, `fma`, `f16c`, `bmi2`, `avx_vnni`, `gfni`, `vaes`, `vpclmulqdq` (full list in the `--explain` excerpts below) |
| RAM | 62 GiB total (`free -h`: 62Gi; `--explain`: total 62.3 GiB, available 52.5 GiB) |
| GPU | `00:02.0 VGA compatible controller: Intel Corporation Panther Lake [Arc B390] (rev 04)` (no NVIDIA driver; `nvidia-smi`/`vulkaninfo` absent — reported `unverified` by the prober) |
| glibc | 2.44 (per `--explain` hardware evidence) |
| Kernel | `Linux mavlap-x7 7.3.8 #1-NixOS SMP PREEMPT_DYNAMIC x86_64` |
| Hardware fingerprint (llmmgr) | `877c2ab0b59042d2cee5a5d0f4e2b59cc0bdbcb06ebdcaa4466beec303ab64cf` (all benchmark records below share it) |

## 2. Inputs

| Input | Value |
| --- | --- |
| `llmmgr` | `nix build .#llmmgr` @ `2f15a1c` → `llmmgr 0.1.0 (commit 2f15a1c, built 2026-12-18T16:21:38Z)`; SHA-256 `67ed09a69b52635f795e858536dce80543529da96b280d5b5b1f6b9238716e18`; `verify-elf --class fully-static` PASS (0 `DT_NEEDED`, no `PT_INTERP`) |
| staged engine 1 | `build/out/llama.cpp/cpu-generic/b13449-r1` — executable SHA-256 `e6af94f9b966b89505f3e70738b7c887f0960ae7464209aebbbe6772eca2748f`, `verify-elf` PASS |
| staged engine 2 | `build/out/llama.cpp/cpu-avx2/b13449-r1` — executable SHA-256 `b938a4ab845481794a22bbef17f2133d282f1b6cd878a304defb73beab246837`, `verify-elf` PASS |
| staged engine 3 | `build/out/ik_llama.cpp/cpu-avx2/main-d3d432da-r1` — executable SHA-256 `b58e9dce03ff9fae95bc579489709c48b2d05b52ff5aae9c867523c6f19302fb`, `verify-elf` PASS |
| model fixture | `testdata/models/stories260K-f32.gguf` — 1,185,376 bytes, SHA-256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`, imported set digest `04857300a8e8d1a74ab5d580d4c271d7758cdf0c49e0cdd2f0e311cf60293c30` |

Transfer: `scp` of `./result/bin/llmmgr` (chmod 0755) and the GGUF; the
three staged engine directories tar-streamed (`tar -C build/out -cf - … |
ssh … 'tar -xf - -C /tmp/llmmgr-x7-test/staged'`, 96 MiB total).

## 3. Proof 1 — pure static execution under stripped `env -i`

```text
$ env -i /tmp/llmmgr-x7-test/bin/llmmgr --version
llmmgr 0.1.0 (commit 2f15a1c, built 2026-12-18T16:21:38Z)
exit=0
```

Zero `PATH`, zero environment, zero dynamic libraries. Byte identity between
build host and target (SHA-256, identical on both sides):

```text
67ed09a69b52635f795e858536dce80543529da96b280d5b5b1f6b9238716e18  llmmgr
e6af94f9b966b89505f3e70738b7c887f0960ae7464209aebbbe6772eca2748f  llama.cpp/cpu-generic/llama-server
b938a4ab845481794a22bbef17f2133d282f1b6cd878a304defb73beab246837  llama.cpp/cpu-avx2/llama-server
b58e9dce03ff9fae95bc579489709c48b2d05b52ff5aae9c867523c6f19302fb  ik_llama.cpp/cpu-avx2/llama-server
```

On-host ELF inspection (host `readelf`, inspection only — nothing was run
with Nix):

```text
llmmgr:                DT_NEEDED=0  PT_INTERP=0
llama.cpp/cpu-generic: DT_NEEDED=0  PT_INTERP=0
llama.cpp/cpu-avx2:    DT_NEEDED=0  PT_INTERP=0
ik_llama.cpp/cpu-avx2: DT_NEEDED=0  PT_INTERP=0
```

All three engines also print their version under `env -i` (no PATH, no env,
no toolchain), exit 0:

```text
llama.cpp/cpu-generic: version: 1.2.0-dev (build 13449, commit 0e66caddc) built with GNU 16.2.0 for Linux x86_64
llama.cpp/cpu-avx2:    version: 1.2.0-dev (build 13449, commit 0e66caddc) built with GNU 16.2.0 for Linux x86_64
ik_llama.cpp/cpu-avx2: version: 5470 (d3d432da) built with x86_64-unknown-linux-musl-gcc (GCC) 16.2.0 for x86_64-unknown-linux-musl
```

## 4. Proof 2 — ingest all 3 static CPU engines + import model

```text
$ llmmgr engine build --staged-dir …/llama.cpp/cpu-generic/b13449-r1 --activate
llmmgr: installed local build llama.cpp cpu-generic b13449-r1 (origin local-build, digest c2dd2e693574)
llmmgr:   active
$ llmmgr engine build --staged-dir …/llama.cpp/cpu-avx2/b13449-r1 --activate
llmmgr: installed local build llama.cpp cpu-avx2 b13449-r1 (origin local-build, digest 50c35dce0613)
llmmgr:   active
$ llmmgr engine build --staged-dir …/ik_llama.cpp/cpu-avx2/main-d3d432da-r1 --activate
llmmgr: installed local build ik_llama.cpp cpu-avx2 main-d3d432da-r1 (origin local-build, digest b7b89c7119ca)
llmmgr:   active
```

`llmmgr engine list --json` → exactly 3 entries, each
`"origin": "local-build"`, `"active": true`, `"backend": "cpu"`,
`"linkage": "fully-static"` (full digests: `c2dd2e693574…`, `50c35dce0613…`,
`b7b89c7119ca…`).

```text
$ llmmgr import /tmp/llmmgr-x7-test/models/stories260K-f32.gguf --copy --alias tiny
llmmgr: imported GGUF local/stories260k-f32@sha256-270cb (copy mode, 1 member(s), digest 04857300a8e8)
```

`llmmgr list --json` → `stories260k-f32` with `"aliases": ["tiny"]`,
`"origin": "import-copy"`, parsed GGUF metadata (llama arch, 5 layers,
`n_vocab` 512, F32).

## 5. Proof 3 — auto hardware detection & selection (before any benchmarking)

`llmmgr run tiny --engine auto --explain --ctx 256` — verbatim `--explain`
excerpt (CPU feature list elided only where marked; the four key features
`avx2`, `fma`, `f16c`, `bmi2` are all present verbatim):

```text
llm-manager engine selection report
===================================

hardware evidence:
  - cpu: Intel(R) Core(TM) Ultra X7 358H, 16 logical / 16 physical cores, confidence verified, features: 3dnowprefetch, abm, acpi, adx, aes, aperfmperf, apic, arat, arch_capabilities, arch_lbr, arch_perfmon, art, avx, avx2, avx_vnni, bmi1, bmi2, […full verified flag list…], vaes, vme, vmx, vnmi, vpclmulqdq, vpid, waitpkg, wbnoinvd, x2apic, xgetbv1, xsave, xsavec, xsaveopt, xsaves, xtopology, xtpr
  - memory: total 62.3 GiB, available 52.5 GiB, free 4.5 GiB (verified)
  - glibc: 2.44 (confidence verified)
  - cuda: unverified (confidence unknown; nvidia-smi missing, failed or timed out) — GPU constraints cannot be confirmed
  - vulkan: unverified (confidence unknown; vulkaninfo missing, failed or timed out)

selected engine:
  name:            ik_llama.cpp
  variant:         cpu-avx2
  backend:         cpu
  linkage:         fully-static
  digest:          b7b89c7119ca625b6a3098a11a454d82cca16bc409c56cd0ac4820d0d952ac95
  executable sha:  b58e9dce03ff9fae95bc579489709c48b2d05b52ff5aae9c867523c6f19302fb
  state:           installed locally (/tmp/llmmgr-x7-test/xdg/data/llm-manager/engines/ik_llama.cpp/cpu-avx2/main-d3d432da-r1/b7b89c7119ca…)
  fit:             full
  memory estimate: total 257.3 MiB, certainty estimated

ranking reason:
  v1 static preference heuristic (ARCHITECTURE.md §12: a static preference order, never a speed claim): backend cuda > vulkan > cpu, then fit full > uncertain > partial-offload, then validated AVX2 over generic, installed/pinned preference when updates are not authorized, then stable tie-breaks (name asc, variant asc, recipe revision desc, digest asc). Selected ik_llama.cpp/cpu-avx2@b7b89c7119ca over llama.cpp/cpu-avx2@50c35dce0613: ik_llama.cpp/cpu-avx2@b7b89c7119ca and llama.cpp/cpu-avx2@50c35dce0613 tie on every preference key and are ordered by the stable tie-breaks (name, variant, recipe revision, digest).
```

The resolver **automatically prefers the `cpu-avx2` variants over
`cpu-generic`** ("validated AVX2 over generic" in the ranking reason; the
selected variant is `cpu-avx2`, and `cpu-generic` never wins while an
AVX2-validated candidate is feasible). Among the two AVX2 candidates the
documented stable tie-breaks pick `ik_llama.cpp` (name asc).

Serving output and loopback endpoint checks (all against
`http://127.0.0.1:39009`):

```text
llmmgr: serving local/stories260k-f32@sha256-270cb
  endpoint: http://127.0.0.1:39009
  instance: 04857300a8e8-b7b89c7119ca-1
  pid:      635234
  engine:   ik_llama.cpp cpu-avx2 main-d3d432da-r1 (fully-static, local-build)
  model:    local/stories260k-f32 (1 member(s), digest 04857300a8e8)
```

- `GET /health` → `200` `{"status":"ok","slots_idle":1,"slots_processing":0}`
- `GET /v1/models` → `200`, lists the model (`n_vocab` 512, `n_params` 292800, `max_model_len` 256)
- `POST /v1/chat/completions` (non-streaming, `max_tokens: 8`) → `200`,
  `content: "\"Come inside"`, `usage.completion_tokens: 8`,
  `timings.prompt_per_second: 17316.0`, `timings.predicted_per_second: 1552.5`
- `POST /v1/chat/completions` (`"stream": true`) → SSE chunks ending in
  `data: [DONE]`

`SIGTERM` to `llmmgr run` → `run-exit=0`, `llmmgr ps --json` → `[]`,
`pgrep llama-server` → none.

## 6. Proof 4 — 3-engine head-to-head benchmarks & optimizer (Intel 358H)

All records share model set digest `04857300a8e8…` and hardware
fingerprint `877c2ab0b590…` (mavlap-x7's Intel fingerprint), method
`server-api`, `prompt_tokens: 32`, `gen_tokens: 32`, default profile
(`7d0f88e06a07…`), median-of-N metrics:

| Engine / variant | runs | gen tok/s | prefill tok/s | TTFT ms | e2e ms | cold load ms | peak RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `llama.cpp` / `cpu-generic` (b13449-r1) | 3 | 1035.0 | 992.1 | 2.32 | 32.17 | 57.26 | 19.6 MiB |
| `llama.cpp` / `cpu-avx2` (b13449-r1) | 3 | 926.1 | 910.7 | 2.56 | 36.36 | 56.67 | 19.8 MiB |
| `ik_llama.cpp` / `cpu-avx2` (main-d3d432da-r1) | 3 | 997.5 | 1912.0 | 1.81 | 34.23 | 57.08 | 44.7 MiB |

(`ik_llama.cpp` shows the best prefill throughput and lowest TTFT;
`llama.cpp/cpu-generic` the best median generation throughput at the lowest
RSS for this 1.1 MiB toy model — absolute numbers are dominated by process
startup/teardown at this scale and are only comparable within this host,
profile and model, exactly as the record `reason` strings state.)

### 6.1 `llmmgr optimize tiny --goal throughput --prompt-tokens 32 --gen-tokens 32 --runs 2 --json`

Ranked comparison (verbatim summary; full JSON captured during the run):

| Rank | Engine / variant | Profile | gen tok/s | prefill tok/s | TTFT ms | e2e ms | RSS | Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1 (recommended)** | `ik_llama.cpp` / `cpu-avx2` | `a2c14b3f505b` (throughput, flash-attn) | **1298.2** | 1382.5 | 2.4 | 27.9 | 44.6 MiB | 0.9446 |
| 2 | `llama.cpp` / `cpu-avx2` | `a2c14b3f505b` | 1227.9 | 1143.5 | 2.1 | 27.6 | 19.8 MiB | 0.8763 |
| 3 | `llama.cpp` / `cpu-generic` | `7d0f88e06a07` (default) | 1035.0 | 992.1 | 2.3 | 32.2 | 19.6 MiB | 0.7416 |
| 4 | `ik_llama.cpp` / `cpu-avx2` | `7d0f88e06a07` | 997.5 | 1912.0 | 1.8 | 34.2 | 44.7 MiB | 0.8147 |
| 5 | `llama.cpp` / `cpu-avx2` | `7d0f88e06a07` | 926.1 | 910.7 | 2.6 | 36.4 | 19.8 MiB | 0.6659 |
| 6 | `llama.cpp` / `cpu-generic` | `a2c14b3f505b` | 793.7 | 733.5 | 2.8 | 41.9 | 19.6 MiB | 0.5658 |

Winner on Intel 358H: **`ik_llama.cpp/cpu-avx2` with the throughput
(flash-attention) profile — 1298.2 gen tok/s**, reason string:
`"goal throughput: 1298.2 gen tok/s, 1382.5 prefill tok/s, TTFT 2.4 ms,
e2e 27.9 ms, peak RSS 44.6 MiB; … comparable only for
hw=877c2ab0b590 profile=a2c14b3f505b model=04857300a8e8"`.

### 6.2 `--explain` after local benchmarking (verbatim excerpts)

Default-profile run (`llmmgr run tiny --engine auto --explain`) now cites
the matching local benchmark — and the measured ranking actually **flips
the selection** to `llama.cpp/cpu-generic` (best balanced composite of
throughput/latency/memory for this model on this host):

```text
selected engine:
  name:            llama.cpp
  variant:         cpu-generic
  …
ranking reason:
  ranked by matching local benchmark (goal=balanced: 1035.0 gen tok/s, 992.1 prefill tok/s, TTFT 2.3 ms, e2e 32.2 ms, RSS 19.6 MiB, hw=877c2ab0b590, profile=7d0f88e06a07; measured 2026-12-18T16:33:25Z): measured candidates outrank the v1 static preference heuristic (ARCHITECTURE.md §8 step 3); compatibility, feasibility, pins and revocations still apply.
```

Profile-scoped comparability note: benchmark evidence matches only when
the requested profile fingerprint matches (`matchEvidence`,
`internal/engines/resolver/ranking.go`: "comparable only for hw=…
profile=… model=…"). A `run --ctx 256` therefore does NOT cite records
measured under the default (ctx 0) profile — by design. Closing the loop:
after `llmmgr profile set ctx256 --ctx 256` +
`llmmgr bench tiny --engine ik_llama.cpp --variant cpu-avx2 --profile
ctx256 …` (record: 2620.9 gen tok/s, profile fingerprint
`3b62920cc2b3…`), the literal task command now cites the measurement:

```text
$ llmmgr run tiny --engine auto --explain --ctx 256
selected engine:
  name:            ik_llama.cpp
  variant:         cpu-avx2
  …
ranking reason:
  ranked by matching local benchmark (goal=balanced: 2620.9 gen tok/s, 13618.5 prefill tok/s, TTFT 16.8 ms, e2e 29.0 ms, RSS 42.8 MiB, hw=877c2ab0b590, profile=3b62920cc2b3; measured 2026-12-18T16:34:30Z): measured candidates outrank the v1 static preference heuristic (ARCHITECTURE.md §8 step 3); compatibility, feasibility, pins and revocations still apply.
```

Both post-benchmark runs exited 0 on SIGTERM with empty `llmmgr ps --json`.

## 7. Proof 5 — multi-engine local-import router (`serve --max-loaded 2`)

```text
$ llmmgr catalog add tiny-llama tiny --engine-policy llama.cpp --ctx 256
llmmgr: catalog tiny-llama -> local:stories260k-f32@sha256-270cba1bd510
$ llmmgr catalog add tiny-ik tiny --engine-policy ik_llama.cpp --ctx 256
llmmgr: catalog tiny-ik -> local:stories260k-f32@sha256-270cba1bd510
$ llmmgr serve --host 127.0.0.1 --port 0 --max-loaded 2
llmmgr: catalog tiny-ik: provisioned
llmmgr: catalog tiny-llama: provisioned
llmmgr: serving 2 catalog model(s) (2 provisioned) on http://127.0.0.1:38715
llmmgr: multi-model residency enabled (max-loaded 2, reservation-backed admission)
llmmgr: no API key configured; loopback-only bind policy applies
```

Simultaneous `POST /v1/chat/completions` to BOTH models (fired
concurrently, `max_tokens: 8`):

```text
tiny-llama http=200  {"choices":[{"message":{"content":"\"Mommy,\" re"},…,"model":"tiny-llama","system_fingerprint":"b13449-0e66caddc",…}]
tiny-ik    http=200  {"choices":[{"message":{"content":"At the farmer and"},…,"model":"tiny-ik",…}]
```

Both engines served concurrently — note the distinct
`system_fingerprint` (`b13449-0e66caddc`, llama.cpp) on `tiny-llama` and
different generated content per engine.

```text
$ curl -s http://127.0.0.1:38715/v1/models   # both resident at the same time
tiny-ik    status=ready
tiny-llama status=ready

$ curl -s -X POST …/v1/chat/completions -d '{"model": "nope", …}'
{"error":{"message":"the model nope is not in the provisioned catalog; configure it in downloadableModels.json","type":"invalid_request_error","param":"model","code":"model_not_found"}}
http=404
```

`SIGTERM` to `llmmgr serve` → `serve-exit=0`, log tail
`llmmgr: shutting down` / `llmmgr: stopped`, **zero lingering
`llama-server` PIDs** on `mavlap-x7`, `llmmgr ps --json` → `[]`.

## 8. Proof 6 — JSON state files (zero SQLite)

`/tmp/llmmgr-x7-test/xdg/state/llm-manager/` after the whole run:

```text
downloadableModels.json  schema=1  valid JSON
engineInventory.json     schema=1  valid JSON
knownRecipes.json        schema=1  valid JSON
modelInventory.json      schema=1  valid JSON
locks/  logs/
```

All present files are valid JSON carrying `"schema": 1`; a filesystem scan
found **zero SQLite/`.db` files** anywhere under the isolated XDG tree.

`engineList.json` (the fifth schema-1 document) is **absent by design on a
registry-less host**: it is materialized lazily on the first *write*, which
only happens when a signed registry snapshot is ingested
(`engine import`/index refresh). This air-gapped host never touched a
registry (all engines are `origin: local-build`; the explain report notes
"registry metadata is unavailable"). The lazy behavior is pinned by
`TestReadDefaultsWhenMissing` in `internal/store/store_test.go`, which
asserts that reading a missing store returns the schema-1 default WITHOUT
creating the file. No registry snapshot exists on the build host either,
so materializing the fifth file here would require fabricating signed
registry data — out of scope. **Verdict: not a bug**; the five-file
architecture holds (five files are the *only* possible state; each appears
on first write).

## 9. Cleanup verification

- `rm -rf /tmp/llmmgr-x7-test` on `mavlap-x7`; afterwards: directory gone,
  `pgrep -x llama-server` → none, `pgrep -x llmmgr` → none.
- Real host home untouched: `~/.local/state/llm-manager` does **not** exist
  on `mavlap-x7` (all state lived in the isolated XDG tree).
- `./result` symlink removed on the build host after verification.

## 10. Bugs found

**None.** Every command behaved per the frozen contracts. The one behavior
worth recording for future agents (not a bug): `--explain` cites local
benchmark evidence only for a *matching profile fingerprint* — a
`run --ctx 256` will not cite records measured under the default (ctx 0)
profile (§6.2 above demonstrates the intended profile-scoped loop).