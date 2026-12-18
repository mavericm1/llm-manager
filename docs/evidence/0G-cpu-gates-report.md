# 0G — Package verification gates: evidence report

Workstream **0G** (package verification gates: ELF allowlists, ISA checks,
clean-runtime load tracing, real inference), Phase 0.

Date: 2026-12-17/18 · Host: NixOS x86_64 · All commands run via
`nix develop --command ...` / `nix flake check` per AGENTGUIDE.md §2.

## 1. Scope and deliverables

This workstream delivers the five release gates from `ARCHITECTURE.md` §5
("Release verification") as runnable tooling, and runs them against the two
real 0D staged `llama.cpp` b13449 builds:

- `build/verification/run-gates.sh` (mode 0755, shellcheck-clean) — CLI
  entrypoint: `run-gates.sh <staged-dir> --model <tiny.gguf>
  [--report <gate-report.json>]`.
- `build/verification/gates.py` — Python 3 stdlib gate implementation
  (Gates 1–5, canonical JSON evidence report, exit 0 iff all gates pass).
- `build/verification/test_gates.py` — 22 offline unit tests covering gate
  logic and failure detection (see §6).
- `testdata/models/stories260K-f32.gguf` + `testdata/models/LICENSE` +
  `testdata/models/README.md` — the tiny MIT-licensed inference fixture
  (1,185,376 bytes, SHA-256
  `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`),
  converted in-repo by `build/verification/convert-stories260k.py` from the
  MIT-licensed karpathy/tinyllamas checkpoint; provenance and byte-identity
  against the ggml-org reference test model are documented in
  `testdata/models/README.md`. `llama-server` (both 0D variants) loads it
  cleanly — no conversion bug was found, so the fixture was reused as-is.

### The five gates

| Gate | Name | What it proves |
| --- | --- | --- |
| 1 | staged-contract-integrity | `meta.json`/`manifest.unsigned.json` present, schema 1, cross-consistent; every manifest license file staged under `licenses/`; executable exists, is mode-executable, and matches the exact `executable_sha256` + `executable_size` |
| 2 | elf-linkage-allowlist | `verify-elf` passes for the manifest-declared class (`fully-static`: zero `DT_NEEDED`, no `PT_INTERP`; `driver-dependent`: standard interpreter + backend allowlist + `--glibc-max <glibc_min>`) |
| 3 | isa-disassembly-audit | `objdump -d` full-disassembly audit: baseline mode (`cpu_features == []`) requires ZERO VEX/EVEX/ymm/zmm/k-reg/FMA/F16C/SSE3+ instructions while accepting GCC's backward-compatible `F3 0F BC`/`F3 0F BD` (`tzcnt`/`lzcnt` = `rep bsf`/`rep bsr`) encodings; AVX2 mode requires AVX2/VEX presence and ZERO AVX-512 |
| 4 | clean-env-so-load-trace | Server runs under `strace -f -e trace=openat,openat2,execve` inside `env -i HOME=<tmp> TMPDIR=<tmp> PATH=/nonexistent` (zero `LD_LIBRARY_PATH`); every **successful** `openat`/`openat2` of a `*.so`/`*.so.*` **after the engine's execve** must satisfy the linkage class (fully-static: ZERO) |
| 5 | real-inference-smoke-test | On the same traced run: `GET /health` (raced against child exit — fast crash fails immediately with the stderr tail), `GET /v1/models` (HTTP 200, valid JSON list), `POST /v1/chat/completions` non-streaming and streaming (`stream: true`, `max_tokens: 16`; HTTP 200, `text/event-stream`, valid SSE `data: {...}` chunks, final `data: [DONE]`, non-empty content), then `SIGTERM` with bounded grace and `SIGKILL` escalation on hang |

Gate 1 failure aborts the run (an artifact whose contract/digests do not hold
is never executed). Gate 2 failure skips Gates 4–5 (a linkage-violating
binary is not executed). Gate 3 skips (and therefore fails the overall
report) only for backends/feature sets outside the v1 CPU scope defined
above — both builds below are in scope and ran the full audit.

**Trace-filtering note (Gate 4):** the `env -i` wrapper binary is itself a
dynamic Nix-store program; its own library loads (4 successful `.so` opens
observed, e.g. `libselinux`) occur *before* the engine's `execve` and belong
to the wrapper, not the engine. The gate counts only successful `.so` opens
*after* the staged executable's `execve` line — i.e. during real model
loading and inference, as ARCHITECTURE.md §5 requires. Failed opens
(`= -1 ENOENT`, the loader probing paths) are never counted.

## 2. Commands run

```sh
git add build/verification/ testdata/models/ docs/evidence/0G-cpu-gates-report.md
nix develop --command shellcheck build/verification/run-gates.sh
nix develop --command python3 -m unittest discover -s build/verification -v
nix develop --command ./build/verification/run-gates.sh \
  build/out/llama.cpp/cpu-generic/b13449-r1 \
  --model testdata/models/stories260K-f32.gguf \
  --report /tmp/opencode/gate-report-cpu-generic.json
nix develop --command ./build/verification/run-gates.sh \
  build/out/llama.cpp/cpu-avx2/b13449-r1 \
  --model testdata/models/stories260K-f32.gguf \
  --report /tmp/opencode/gate-report-cpu-avx2.json
nix flake check
```

Both gate runs: **exit 0, all five gates PASS** (reports are canonical JSON,
`schema: 1`, per-digest evidence with per-gate metrics).

## 3. Per-digest results

### 3.1 `llama.cpp` `cpu-generic` b13449-r1

Staged dir: `build/out/llama.cpp/cpu-generic/b13449-r1/` (gitignored)

| Field | Value |
| --- | --- |
| `executable_sha256` | `e6af94f9b966b89505f3e70738b7c887f0960ae7464209aebbbe6772eca2748f` |
| `executable_size` | 22,347,984 bytes |
| linkage / backend | `fully-static` / `cpu`, `cpu_features = []` |
| Model | `testdata/models/stories260K-f32.gguf` (SHA-256 `270cba1b...bd256d`) |

| Gate | Status | Key metrics |
| --- | --- | --- |
| 1 | **pass** | executable mode 0755; size 22,347,984 == manifest; sha256 matches; 3/3 license files staged |
| 2 | **pass** | `verify-elf --class fully-static --arch x86_64` → PASS: ELF64 x86-64 executable, `DT_NEEDED` entries: **0**, `PT_INTERP`: **none** |
| 3 | **pass** | baseline mode, **3,567,220** instructions audited: VEX/EVEX **0**, ymm **0**, zmm **0**, k-regs **0**, EVEX **0**, FMA **0**, F16C **0**, SSE3+ **0**, violations **0**. Backward-compatible encodings correctly accepted: **38** `tzcnt` (`F3 [REX] 0F BC` = `rep bsf`) + **25** `lzcnt` (`F3 [REX] 0F BD` = `rep bsr`) — exactly the counts documented in 0D §6; zero genuine BMI1/LZCNT (F3-less) occurrences |
| 4 | **pass** | clean-env strace (`env -i HOME/TMPDIR=<tmp> PATH=/nonexistent`, zero `LD_LIBRARY_PATH`): successful `.so` opens after engine execve = **0** (fully-static requires 0). The 4 pre-execve opens belong to the `env` wrapper itself and are excluded (see §1 note) |
| 5 | **pass** | `GET /health` → 200 (startup **213 ms**); `GET /v1/models` → 200, JSON list with 1 model; non-streaming `POST /v1/chat/completions` → 200, **16** completion tokens, content excerpt `"Fly was perfecter to a boy"`; streaming → 200, `text/event-stream`, **18** SSE `data:` chunks ending `data: [DONE]`, content excerpt `"\"Heal your cake,\" \nGr"`; `SIGTERM` → clean shutdown in **15 ms**, server exit status 0 (`+++ exited with 0 +++` in trace), strace wrapper exit 0 |

### 3.2 `llama.cpp` `cpu-avx2` b13449-r1

Staged dir: `build/out/llama.cpp/cpu-avx2/b13449-r1/` (gitignored)

| Field | Value |
| --- | --- |
| `executable_sha256` | `b938a4ab845481794a22bbef17f2133d282f1b6cd878a304defb73beab246837` |
| `executable_size` | 22,899,048 bytes |
| linkage / backend | `fully-static` / `cpu`, `cpu_features = ["avx2","fma","f16c","bmi2"]` |
| Model | `testdata/models/stories260K-f32.gguf` (same fixture) |

| Gate | Status | Key metrics |
| --- | --- | --- |
| 1 | **pass** | executable mode 0755; size 22,899,048 == manifest; sha256 matches; 3/3 license files staged |
| 2 | **pass** | `verify-elf --class fully-static --arch x86_64` → PASS: `DT_NEEDED` entries: **0**, `PT_INTERP`: **none** |
| 3 | **pass** | AVX2 mode, **3,652,641** instructions audited: VEX/EVEX **47,190** present (required — and matches 0D §6 exactly), ymm **23,651** (matches 0D §6), FMA **1,432** (matches 0D §6), F16C **432** (280 `vcvtph2ps` + 152 `vcvtps2ph`, matches 0D §6), AVX-512: zmm **0**, k-regs **0**, EVEX **0**, AVX-512 mnemonics **0** — violations **0** |
| 4 | **pass** | same clean-env strace setup: successful `.so` opens after engine execve = **0** |
| 5 | **pass** | `GET /health` → 200 (startup **213 ms**); `GET /v1/models` → 200, 1 model; non-streaming → 200, **16** completion tokens, excerpt `"\"What is yours?\" he asked."`; streaming → 200, `text/event-stream`, **18** SSE chunks ending `data: [DONE]`, excerpt `"\"Hextry, Cape to ce"`; `SIGTERM` → clean shutdown in **15 ms**, exit status 0, strace exit 0 |

Cross-check against 0D §6: every ISA count produced by the new gate for both
variants matches the numbers documented in the 0D build report (VEX 47,190;
ymm 23,651; FMA 1,432; F16C 432; tzcnt 38 / lzcnt 25 compatible encodings;
zero AVX-512 everywhere), confirming the gate implements the same audit
method with the documented `rep bsf`/`rep bsr` compatibility rule.

## 4. Fixture verification

`llama-server` (both variants) loads `testdata/models/stories260K-f32.gguf`
without errors and serves real completions (excerpts above are actual model
output — TinyStories-style text from a 260K-parameter model, as expected for
this fixture). The fixture's SHA-256 recorded in the gate reports
(`270cba1b...bd256d`) equals the value documented in
`testdata/models/README.md`. No conversion bug was found; the pre-existing
fixture was reused unchanged.

## 5. Failure-detection proof (unit tests)

`build/verification/test_gates.py` (22 tests, all green under
`nix develop --command python3 -m unittest discover -s build/verification -v`)
proves the gates reject bad artifacts:

- **Gate 1:** tampered `executable_sha256` fails; wrong size fails; missing
  license file fails; non-executable mode fails; meta/manifest mismatch
  (e.g. different `commit`) fails; a gate-1 failure skips Gates 2–5, writes
  a `passed: false` report and exits 1.
- **Gate 2:** a real dynamic Nix-store binary (`bash` from `/nix/store`)
  fails the `fully-static` class (verify-elf reports `DT_NEEDED`/`PT_INTERP`).
- **Gate 3:** baseline audit rejects VEX (`vaddps`), ymm operands, SSE4.2
  `popcnt`, and genuine BMI1 `tzcnt` (encoding without `F3`), while accepting
  `F3 0F BC`/`F3 [REX] 0F BD` `tzcnt`/`lzcnt` and plain `bsf`/`bsr`; AVX2
  audit requires VEX presence (fails a VEX-free binary) and rejects zmm,
  k-reg and EVEX instructions.
- **Gate 4:** the strace parser (both strace line formats) catches
  successful `.so` `openat`/`openat2` lines, ignores `= -1 ENOENT` probes and
  non-`.so` opens, and splits pre-/post-execve; the fully-static policy
  rejects any post-execve `.so` open; the driver-dependent policy allows
  system dirs (`/usr/lib64/libcuda.so.1`) but rejects `/nix/store/*.so`.
- **Gate 5:** a fast-crashing child (fake server script, `exit 3`) fails the
  gate **immediately** (< 15 s against a 30 s startup timeout) with its
  stderr tail in the report, instead of waiting out the timeout.

## 6. Handoff notes

- `build/out/` remains gitignored; no build outputs were committed. The gate
  reports were written to `/tmp/opencode/` during this run (ephemeral); the
  canonical numbers are recorded above.
- The gate tooling is engine-agnostic: it reads everything it needs from the
  staged `manifest.unsigned.json` (class, backend, glibc, arch, cpu_features,
  license list, digests). GPU (`driver-dependent`) artifacts will exercise
  the Gate 2 `--glibc-max` path and the Gate 4 system-library allowlist once
  0E/0H stage such artifacts; Gate 3 currently skips (and fails the overall
  report) for non-CPU backends, by design, until a GPU ISA policy is defined.
- `gates.py` writes trace + stderr logs under a `0g-gates-*` temp dir
  (path recorded in the report's `metrics.workdir`) for post-mortem
  inspection; nothing else is written.
- No frozen document (`ARCHITECTURE.md`, `AGENTGUIDE.md`) was modified;
  their SHA-256 digests in `flake.nix` are untouched and `nix flake check`
  passes.
