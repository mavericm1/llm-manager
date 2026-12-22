# Inference-engine candidate research — can llm-manager integrate beyond its current set?

Date: 2026-12-22 · Scope: research report. This document is the research
deliverable (AGENTGUIDE.md §4 honesty gate): the initial research pass
produced this report and modified nothing else. The subsequent
owner-approved work on branch `feat/seppia-and-runpath-gate` updated
`nix/scripts/verify-elf.sh`, `nix/verify-elf.nix`, `ARCHITECTURE.md`,
`AGENTGUIDE.md`, `flake.nix`, `README.md` and
`docs/licensing/redistribution-review.md` — no recipes, registry entries
or Go engine code were added (Hygiene note, §10).

Method: every factual claim below cites a primary source (upstream release
pages, raw READMEs at pinned refs, GitHub API metadata, or repo-internal
frozen documents). Items that could not be verified from a primary source are
marked **unverified**. Upstream state was checked on 2026-12-22 against the
current versions: Strata v0.2.37, Basalt v0.10.0 (main: +501 commits), NInfer
master, Infernix main, capy-flash v0.19.1, Ignis v0.12.1, ninfer-ext master.

## 1. Executive summary

| Engine (repo) | Latest | G1 HTTP server | G2 GGUF/safetensors | G3 no-Python serving | G4 ELF/linkage | G5 Licensing | G6 Hardware fit | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Strata](https://github.com/Niko1221/Strata) | v0.2.37 (2026-12-21) | **FAIL** — engine is a token-ID worker; API is Python `serve/` | **FAIL** — Strata pack dirs (GGUF *import* is converted, not served) | **FAIL** — bundled CPython 3.12.15 + ~20 pip packages | pass on 0.1.84 engine ([audit](strata-prebuilt-proof.md) §4.3); 0.1.89 not re-audited | MIT — ok | broad (CUDA 12/13, HIP, SYCL, Metal) | **HOLD** (unchanged since 2026-12-18 audit) |
| [Basalt](https://github.com/jesdga95/basalt) | v0.10.0 (2026-12-19) | **FAIL** — `basalt serve` runs a Python server; engine `--serve` is a stdin/stdout worker | **FAIL** — `.basalt` pack format | **FAIL** — interpreted Python ≥3.12 via `uv sync` | **FAIL** — glibc 2.38 floor (> 2.35 limit); no auditable static prebuilt | unverified | **FAIL** — CUDA 13 only, sm_120/sm_121 (Blackwell) only | **REJECT** for this host |
| [NInfer](https://github.com/Neroued/ninfer) | master (no releases) | **pass** — native `ninfer-serve`, OpenAI + Anthropic HTTP | **FAIL** — `.ninfer` artifact | **pass** — native C++ serving plane | n/a — zero GitHub releases, source-only | Apache-2.0 — ok | **FAIL** — RTX 5090 / DGX Spark only | **HOLD** (G2 + G6 block) |
| [Infernix](https://github.com/Wallawalla47/Infernix) | main (active, 2026-12-22) | **pass** — native `infernix-serve` | **FAIL** — `.infernix` / `.ninfer` | **pass** — native C++ | unverified — no release assets found | Apache-2.0 (GitHub API) — ok | **FAIL** — RTX 5090 / RTX PRO 6000 (Blackwell), CUDA 13.4, Windows-first | **REJECT** for this host |
| [capy-flash](https://github.com/ValerioDolci/capy-flash) | v0.19.1 (2026-12-22) | **pass** — native `ninfer-serve` (NInfer TP2 fork) | **FAIL** — `.ninfer` | **pass** — native C++ | asset exists (`sm120a-ubuntu26.04`, 777 MB) but Ubuntu 26.04 baseline ⇒ glibc > 2.35; not audited | Apache-2.0 lineage ([NOTICE](https://github.com/ValerioDolci/capy-flash/blob/main/NOTICE)) — ok | **FAIL** — one/two 16 GB RTX 50-series (sm_120) only | **REJECT** for this host |
| [Ignis](https://github.com/gpillon/ignis) | v0.12.1 | **pass** — single Rust binary, OpenAI-compatible API | **FAIL** — `.ignis` artifact (README also mentions `.ninfer`); not GGUF | **pass** — no Python runtime | release asset exists; `verify-elf` not yet run (bundles CUDA 13 runtime) | Apache-2.0 — ok; the bundled CUDA 13 runtime is upstream's redistribution act under direct `mode = "prebuilt"` consumption (§2 G5 scope note) — a 0F review applies only if re-hosted | **pass** — RTX 30+ 12 GB+ (Ampere included) | **WATCH — closest candidate; blocked by G2** |
| [ninfer-ext](https://github.com/giveen/ninfer-ext) | master (retired 2026-10-22) | **pass** — native `ninfer-serve` | **FAIL** — explicitly "not GGUF, not safetensors" | **pass** — Python is conversion tooling only, never on the serving path | n/a — zero GitHub releases, source-only | Apache-2.0 — ok | **FAIL** — RTX 5090-focused; its own README reports it slower than basalt/capy-flash | **REJECT** (retired upstream) |
| [seppia](https://github.com/sfumato-ai/seppia) | v0.8.2 (2026-12-20) | **pass** — single C++20 binary serves OpenAI/Anthropic HTTP | **pass** — standard unsloth Qwen4 GGUF consumed directly | **pass** — zero Python anywhere (libstdc++ static; driver dlopen'd) | **pass** — measured `verify-elf` PASS after the 2026-12-22 containment amendment (GLIBC exe 2.35 ≤ 2.35) | **pass** — BSL 1.1 is the licensor's license; `mode = "prebuilt"` downloads directly from upstream rather than redistributing (§2 scope note) | **pass** — RTX 3090 sm_86 explicit (`--profile 3090`; third-party benchmarks) | **PASS all gates — first integrate-eligible candidate** |

**Bottom line: exactly one candidate passes all six gates — seppia.** The
other 2026-generation engines split into two camps, and both camps fail at
least one hard gate:

1. **Python serving plane** (Strata, Basalt): the native binary is a
   token-generation worker; the OpenAI/Anthropic HTTP API is Python. Fails
   G1/G3 exactly as [strata-prebuilt-proof.md](strata-prebuilt-proof.md) §5
   found for v0.2.34 — the architecture is unchanged at v0.2.37.
2. **Native serving plane** (NInfer family, Ignis): a single native binary
   serves HTTP directly (G1/G3 pass), but consumes a **proprietary artifact
   format** (`.ninfer` / `.basalt` / `.ignis`), never GGUF or safetensors
   (G2 fail), and — except Ignis — targets Blackwell-only hardware that this
   host's RTX 3090 (sm_86) cannot run (G6 fail).

The GGUF-native OpenAI-server family (llama.cpp, mistral.rs, koboldcpp,
llamafile, ollama) was already audited in
[upstream-prebuilt-audit.md](upstream-prebuilt-audit.md) against the
pre-Option-1 `fully-static` / `driver-dependent` classes (all BLOCKED
there); [option1-prebuilt-upstream-proof.md](option1-prebuilt-upstream-proof.md)
superseded that conclusion with the `prebuilt-upstream` class: llama.cpp
and mistral.rs now ship active `PUBLISH` `mode = "prebuilt"`
(`prebuilt-upstream`) recipes in
[publish-status.json](../licensing/publish-status.json) alongside their
`mode = "build"` fallbacks. That path is unchanged by anything found here.

## 2. Integration gates

Derived from the frozen contracts and the 2026-12-18 Strata audit
([strata-prebuilt-proof.md](strata-prebuilt-proof.md) §5.3/§7,
[ARCHITECTURE.md](../../ARCHITECTURE.md) §5/§7,
[runtime-adapter.md](../contracts/runtime-adapter.md) §7,
[recipe-schema.md](../contracts/recipe-schema.md)):

- **G1 — Standalone OpenAI HTTP server.** The engine executable itself
  serves `/health`, `/v1/models`, `/v1/chat/completions`, … (the frozen
  runtime-adapter `HealthCheck` surface). A stdin/stdout token worker driven
  by another process fails this gate.
- **G2 — GGUF/safetensors model formats.** Recipes declare
  `formats = ["gguf"]` over the frozen 1A store; the engine must consume a
  verified GGUF file set directly. Converting GGUF into a private pack at
  install time is not G2 (the served artifact would no longer be the verified
  file set).
- **G3 — One executable, sanitized env; never Python/PyTorch for serving**
  (ARCHITECTURE.md §5 linkage policy, `prebuilt-upstream` class). A bundled
  or uv-fetched CPython on the request path fails this gate.
- **G4 — ELF/linkage gates.** `verify-elf --class prebuilt-upstream`:
  glibc ≤ 2.35, driver deps limited to the allowlist (`libcuda.so.1` /
  `libvulkan.so.1`), no un-bundled app `.so`s, no `/nix/store` refs
  ([upstream-prebuilt-audit.md](upstream-prebuilt-audit.md) §1).
- **G5 — Licensing/redistribution.** Per
  [redistribution-review.md](../licensing/redistribution-review.md): SPDX-clean
  code license, redistributable bundled runtime libs. CUDA 12 runtime
  redistribution is currently under **HOLD** there; anything bundling CUDA 13
  inherits that open question. **Scope note (owner-corrected 2026-12-22):**
  G5 binds redistribution acts. For `mode = "prebuilt"`, ARCHITECTURE.md §4
  states the signed index points at upstream release URLs with pinned
  digests — "no self-compilation or re-hosting"; `llmmgr` "downloads directly
  from upstream **rather than redistributing**". G5 therefore applies in full
  to `mode = "build"` artifacts (the 0F/0H chain), while upstream prebuilts
  are judged on the user's own acquisition + use of the upstream release;
  the 0F CUDA HOLD governs llm-manager-built CUDA bundles, not upstream
  releases that carry their own CUDA `.so`s.
- **G6 — Hardware relevance.** The v1 backend enum is strictly
  `cpu | cuda | vulkan`, and the audit host is an RTX 3090 (Ampere sm_86).
  An engine that only runs on sm_120/sm_121 (Blackwell) fails this host's
  relevance even if every other gate passes.

A candidate is **integrate-eligible** only if G1–G6 all pass against a
pinned, digest-verified release asset. Anything else is HOLD (facts recorded,
no integration) or REJECT (a gate is structurally failed for this project).

## 3. Per-engine findings

### 3.1 Strata (Niko1221/Strata) — HOLD, unchanged

- **Current state:** v0.2.37 published 2026-12-21
  ([releases API](https://api.github.com/repos/Niko1221/Strata/releases)),
  engine/control 0.1.89. MIT.
- **Architecture (unchanged from the v0.2.34 audit):** the `strata` engine
  binary is a batch token-generation worker — no HTTP listener, no
  tokenizer, consumes pre-tokenized IDs from a pack directory. The
  OpenAI/Anthropic API lives in `serve/server.py` inside the `strata-control`
  bundle with a bundled CPython 3.12.15 and ~20 pip packages
  ([strata-prebuilt-proof.md](strata-prebuilt-proof.md) §5.1–5.2). The v0.2.37
  `strata-control-0.1.89-linux-x86_64.tar.gz` (97,029,606 bytes, sha256
  `f76fff2b…`, per the release asset list) keeps the same bundle layout; its
  bundled CPython was confirmed 3.12.15 during this research's asset review.
- **GGUF nuance:** v0.2.35 "fixes GGUF imports" and the app offers "Unsloth
  GGUF builds" (v0.2.33/v0.2.35 release notes) — GGUF is *imported and
  converted* into Strata packs; the engine still never reads a GGUF file
  directly. **G2 remains FAIL.**
- **Gates:** G1 FAIL, G2 FAIL, G3 FAIL, G4 pass on the 0.1.84 CUDA 12 asset
  (audit §4.3; the 0.1.89 asset was not re-extracted here — **unverified**
  but the same packaging is expected), G5 MIT ok, G6 broad (CUDA 12/13, HIP,
  SYCL, Metal per release notes).
- **Verdict:** HOLD. The only route to integration is the one the 2026-12-18
  audit already stated (§7): upstream ships a standalone HTTP-server
  executable, or the owner approves a frozen-contract amendment for a
  two-process engine shape. Neither happened in v0.2.35–v0.2.37.

### 3.2 Basalt (jesdga95/basalt) — REJECT for this host

- **Current state:** v0.10.0 published 2026-12-19; `main` is **501 commits
  ahead** of the tag as of 2026-12-22
  ([compare API](https://github.com/jesdga95/basalt/compare/v0.10.0...main)),
  but the diff touches only `serve/*.py` (serving-plane refinements) and
  community benchmark data — the architecture is unchanged.
- **Architecture — same two-process shape as Strata:**
  [`serve/server.py`](https://github.com/jesdga95/basalt/blob/main/serve/server.py)
  states: "OpenAI, Anthropic and Responses endpoints over engines that map
  token ids to tokens… The engine boundary is
  `Engine.generate(prompt_ids, max_new, sampling, cancel)` -> token ids.
  ProcessEngine keeps one `basalt --serve` process resident". The server
  hard-requires Python ≥ 3.12 ("Python 3.12 or newer is required"). **G1
  FAIL, G3 FAIL.**
- **Model format:** `.basalt` packs (e.g.
  `Qwen4-35B-A3B-NVFP4.basalt` in community benchmark records). Not GGUF or
  safetensors. **G2 FAIL.**
- **Distribution:** the release archive contains `bin/`, `serve/`,
  `pyproject.toml`, `uv.lock` and **no pre-synced `.venv`** — installation
  runs `uv sync`, which downloads a uv-managed CPython (3.12–3.14). The
  serving interpreter is therefore neither bundled nor frozen; it is fetched
  at install time. **G3 FAIL** (and a supply-chain surface the frozen
  contracts do not allow).
- **Hardware/glibc:** CUDA 13 only, sm_120/sm_121 (Blackwell) only, glibc
  2.38 floor per the README — above the 2.35 G4 limit; cuBLAS is loaded at
  runtime from the system/toolkit rather than bundled. **G4/G6 FAIL** for an
  RTX 3090 host.
- **License:** not recorded in this research — **unverified** (moot given the
  other failures).
- **Verdict:** REJECT. Fails G1, G2, G3, G4 and G6 independently; nothing
  about the 501-commit drift changes the shape.

### 3.3 NInfer (Neroued/ninfer) — HOLD

- **What it is:** "Native C++/CUDA inference for selected models on RTX 5090
  and DGX Spark… local CLI or OpenAI- and Anthropic-compatible HTTP APIs"
  ([README, master](https://raw.githubusercontent.com/Neroued/ninfer/master/README.md)).
  Apache-2.0.
- **G1 pass:** `ninfer-serve` is a native binary that serves the OpenAI and
  Anthropic HTTP APIs directly — the serving plane is not Python.
- **G2 FAIL:** models are `.ninfer` artifacts (proprietary, quantization
  layouts decoded by NInfer's own kernels). No GGUF/safetensors path.
- **G3 pass:** no Python on the serving path.
- **G4:** **zero GitHub releases**
  ([releases API](https://api.github.com/repos/Neroued/ninfer/releases) →
  `[]`) — source-only. No prebuilt asset exists to run `verify-elf` against;
  a source build would fall outside the `prebuilt-upstream` class.
- **G6 FAIL:** RTX 5090 (sm_120) and DGX Spark (GB10) only, per the README
  support table. An RTX 3090 (sm_86) cannot run any of its models.
- **Verdict:** HOLD. The engine *shape* is what this project wants (native
  HTTP server), but G2 (artifact format) and G6 (hardware) are structural
  fails today. Watch: if NInfer ever ships Linux prebuilts for pre-Blackwell
  GPUs **and** a GGUF/safetensors loader, re-audit.

### 3.4 Infernix (Wallawalla47/Infernix) — REJECT for this host

- **What it is:** "a C++/CUDA inference engine for running agentic workloads
  on one NVIDIA RTX 5090. It began as a fork of NInfer… and reads NInfer's
  `.ninfer` artifacts as well as its own `.infernix` files"
  ([README, main](https://raw.githubusercontent.com/Wallawalla47/Infernix/main/README.md)).
  Apache-2.0 per the [repo API](https://api.github.com/repos/Wallawalla47/Infernix)
  (`license.spdx_id: "Apache-2.0"`); active (last push 2026-12-22); the
  README self-describes as hobby development, largely AI-written.
- **G1 pass:** native `infernix-serve` HTTP server. **G3 pass:** no Python
  serving plane.
- **G2 FAIL:** `.infernix` / `.ninfer` artifacts only.
- **G6 FAIL:** RTX 5090 and RTX PRO 6000 Blackwell only; CUDA 13.4;
  Windows-first. No prebuilt release assets were found
  (**unverified** beyond the repo API's `has_downloads: false`).
- **Verdict:** REJECT for this host. Same lineage and same structural fails
  as NInfer, plus a younger, less-auditable codebase.

### 3.5 capy-flash (ValerioDolci/capy-flash) — REJECT for this host

- **What it is:** "an inference server… runs six models on consumer GPUs
  with 16 GB of VRAM and exposes an OpenAI- and Anthropic-compatible HTTP
  API" on "one or two 16 GB RTX 50-series GPUs"
  ([README, main](https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/README.md)).
  A two-GPU tensor-parallel fork of NInfer; its
  [NOTICE](https://github.com/ValerioDolci/capy-flash/blob/main/NOTICE)
  records the Apache-2.0 lineage (NInfer + four TP2 forks).
- **Current state:** v0.19.1 published 2026-12-22 with prebuilt asset
  `capy-flash-v0.19.1-linux-x86_64-sm120a-ubuntu26.04.tar.gz`
  (777,885,576 bytes + `.sha256`, per the
  [releases API](https://api.github.com/repos/ValerioDolci/capy-flash/releases)).
- **G1 pass** (native `ninfer-serve`), **G3 pass** (native C++ serving; the
  Python `tools/capy_flash/add_vision.py` is an offline artifact tool).
- **G2 FAIL:** `.ninfer` artifacts (e.g.
  `muse-glimmer-1.5-nvfp4.ninfer`, `nemochonk_nano_95b_a7b_mxfp4_a16.ninfer`
  in the v0.19.x release notes).
- **G4:** the asset name itself pins `sm120a` and an **Ubuntu 26.04**
  baseline (glibc ≈ 2.43 ≫ 2.35 limit) — expect FAIL; the archive was not
  downloaded for this research (**unverified**).
- **G6 FAIL:** one/two 16 GB RTX 50-series (sm_120) GPUs; "nothing runs on
  the CPU" (v0.19.0 notes). No RTX 3090 path.
- **Verdict:** REJECT. Actively developed and well-engineered, but every
  blocking gate for this host (G2, G4, G6) fails.

### 3.6 Ignis (gpillon/ignis) — WATCH; the closest candidate, blocked by G2

- **What it is:** a Rust workspace inference engine with an OpenAI-compatible
  API, shipped as a single native binary with no Python runtime; models are
  `.ignis` artifacts (the README also discusses NInfer `.ninfer`
  compatibility); RTX 30+ with 12 GB+ VRAM; Apache-2.0
  ([README](https://github.com/gpillon/ignis)).
- **Current state:** v0.12.1 release exists with native-binary assets that
  bundle the CUDA 13 runtime
  ([releases API](https://api.github.com/repos/gpillon/ignis/releases)).
- **G1 pass:** the binary itself serves the OpenAI-compatible HTTP API.
- **G3 pass:** no Python anywhere on the serving path.
- **G2 FAIL:** proprietary `.ignis` artifact format; not GGUF, not
  safetensors.
- **G4:** not yet run — the v0.12.1 asset would need download, digest
  verification and `verify-elf --class prebuilt-upstream --backend cuda`
  before any claim (**unverified**). Bundled CUDA 13 runtime libraries raise
  the same allowlist questions the CUDA 12 review raised.
- **G5 (scope-corrected per §2):** Apache-2.0 code is fine, and the bundled
  CUDA 13 runtime is **upstream's** redistribution act under direct
  `mode = "prebuilt"` consumption — not a 0F HOLD (that governs
  llm-manager-built or mirrored artifacts; only the
  [publish-status.json](../licensing/publish-status.json) explicit `PUBLISH`
  opt-in applies unless Ignis assets are re-hosted, which would require a
  full 0F CUDA review).
- **G6 pass (on paper):** RTX 30+ includes this host's RTX 3090 (sm_86,
  Ampere); CUDA 13 supports sm_80+. Whether Ignis actually ships sm_86
  kernels is **unverified**.
- **Verdict:** WATCH. Ignis is the only 2026-era candidate besides seppia
  (§3.8) that passes G1/G3/G6. It is blocked solely by G2 (artifact format)
  and by an unfinished G4 ELF audit (G5 is resolved by the §2 scope rule).
  If the owner ever considers amending the recipe schema beyond
  `formats = ["gguf"]` (a frozen-contract change, 1B), Ignis is the first
  candidate to re-audit — starting with a full ELF/linkage pass on the
  v0.12.1 asset.

### 3.7 ninfer-ext (giveen/ninfer-ext) — REJECT (retired upstream)

- **What it was:** "an extended fork of Neroued/ninfer… a from-scratch
  C++/CUDA inference engine", adding Qwen3.8-Flash-Next, EXL3 quantization,
  more speculative-decoding backends and Gemma 4
  ([README, master](https://github.com/giveen/ninfer-ext)). Apache-2.0.
- **Status:** **"Retired for now (2026-10-22). No further development is
  planned… The repository, its artifacts and its docs stay as they are"**
  (README). Its own comparison chart reports basalt and capy-flash faster at
  every depth on the workload it targeted.
- **G1 pass / G3 pass:** native `ninfer-serve` HTTP server; Python 3.11
  appears only in `tools/` (weight conversion, artifact inspection, bench
  orchestration — [tools/README](https://github.com/giveen/ninfer-ext/blob/master/tools/README.md)),
  never on the serving path.
- **G2 FAIL, explicitly:** "These artifacts only work with giveen/ninfer-ext.
  They are not Transformers checkpoints, not GGUF, not safetensors weights,
  and cannot be loaded by transformers, vLLM, llama.cpp, or exllamav3"
  (model-cards README).
- **G4:** zero GitHub releases
  ([releases API](https://api.github.com/repos/giveen/ninfer-ext/releases) →
  `[]`) — source-only.
- **G6 FAIL:** RTX 5090-focused.
- **Verdict:** REJECT. Retired upstream, source-only, Blackwell-only, and
  its own maintainer reports it outperformed by the engines above.

### 3.8 seppia (sfumato-ai/seppia) — PASS all gates (G1–G6): the first integrate-eligible candidate; recipe/registry work awaits the owner go-ahead

Added 2026-12-22 (owner follow-up: "look at seppia and also look at its
license"). All facts below measured from primary sources on 2026-12-22.

- **What it is:** single-binary C++20/CUDA inference engine purpose-built
  for **Qwen4-35B-A3B** (plus Qwen3.5/3.6, Mistral 5/NemoChonk,
  Inkling-2-Mini) on 12–32 GB consumer NVIDIA GPUs
  ([README](https://github.com/sfumato-ai/seppia)). Created 2026-12-02;
  v0.8.2 published 2026-12-20; ~501 commits; ~240 stars. Self-declared:
  *"we are shipping like crazy, we will introduce bugs, regression and fix
  them on the clock — we are in beta, till we hit v1.0.0 do not consider it
  stable but workable"* (README). Release churn: v0.8.0 → v0.8.2 in three
  days. Sibling project: sfumato-ai/tela.

- **G1 PASS — single binary, full HTTP surface.** Route table measured in
  [`src/serve/http.cpp`](https://github.com/sfumato-ai/seppia/blob/main/src/serve/http.cpp):
  `/health`, `/readyz`, `/livez`, `/ready`, `/v1/chat/completions`,
  `/v1/completions`, `/v1/messages` + `/v1/messages/count_tokens`
  (Anthropic), `/v1/responses` (OpenAI), `/v1/models`, `/metrics`,
  `/openapi.json`, plus an `/admin/*` surface (`/admin/drain`,
  `/admin/resume`, `/admin/requests/<id>/cancel`, model load/unload/sleep,
  LoRA, limits) and an offline built-in chat UI. `seppia serve MODEL` is
  the whole engine — no second process, no sidecar on the request path.

- **G2 PASS — GGUF and safetensors consumed directly.** `seppia serve`
  loads Hugging Face safetensors directories and community GGUF v3 files
  (DESIGN.md); the flagship path is the standard unsloth
  `Qwen4-35B-A3B-GGUF` UD-IQ4_XS shards, plus NVFP4/FP8/EXL3 as optional
  native formats. Caveats (honest): the Qwen4 n-gram table is a separate
  ~10.7 GiB download and the optional DFlash2 drafter a separate 0.74 GiB
  download; thinking-on loops on Qwen4 GGUF are a known open bug
  (issue #101, llama.cpp clean on the same GGUF); Inkling-2 community GGUF
  hits a name-table mismatch (issue #198). Model families are narrow —
  four, not general-purpose.

- **G3 PASS — zero Python.** No Python anywhere on the serving path;
  measured DT_NEEDED contains no `libpython*` (see G4 below). Structured
  outputs use vendored XGrammar in-process.

- **G4 PASS after the 2026-12-22 gate amendment (initially FAIL as
  measured) — `verify-elf` rejected the v0.8.2 cu128 layout until the
  owner-approved containment amendment landed; resolution below.**
  Archive `seppia-linux-x86_64-cu128.tar.gz`, SHA-256
  `e5bb9c3ad2385de796e90ed9fc5807f1f016b96e7c6b4c43e1aa5161f39c2938`
  (matches the release `SHA256SUMS.txt`; the plain
  `seppia-linux-x86_64.tar.gz` is byte-identical — same digest). Tree:
  `bin/seppia` (1.21 GB fatbin, sm_86/sm_89/sm_120 kernels embedded),
  `lib/libcudart.so.12` (728 KB), `lib/libcublasLt.so.12` (751 MB),
  LICENSE, THIRD_PARTY_NOTICES.txt. Gate run:
  `verify-elf --class prebuilt-upstream --backend cuda --glibc-max 2.35
  --arch x86_64 --package-root <tree> bin/seppia` → **FAIL**:
  1. `RUNPATH '$ORIGIN/../lib'` — the `..` component is rejected as an
     unsafe path component (verify-elf.sh: RUNPATH must be `$ORIGIN` or
     `$ORIGIN/<safe-relative-subpath>`; no `.`/`..`).
  2. Consequently `libcublasLt.so.12` and `libcudart.so.12` are "neither
     in the cuda allowlist nor a local .so inside the package root": the
     local-.so search covers `$ORIGIN`-expanded safe dirs, the executable
     directory, and *its* `lib/` subdirectory — but seppia's libs live in
     a **sibling** `lib/` (package-root-relative), reachable only via the
     rejected `$ORIGIN/../lib`.
  What *did* pass: the GLIBC ceiling (exe max `GLIBC_2.35` ≤ 2.35;
  `libcublasLt` 2.27; `libcudart` 2.17 — no GLIBC errors reported);
  standard PT_INTERP; no `/nix/store` leaks; DT_NEEDED otherwise minimal
  (`libc.so.6`, `libm.so.6`, loader only — libstdc++ statically linked;
  **no `libcuda.so.1` link at all**, the driver is dlopen'd at runtime).
  Resolution paths: (a) upstream restructures the layout (`$ORIGIN/lib`
  or libs beside the exe) — a one-line CMake change worth an upstream
  issue; (b) the owner relaxes the gate's `..` rule for `$ORIGIN`-contained
  patterns; (c) re-staging or patchelf-ing the artifact — rejected, it
  would violate prebuilt-upstream integrity (verify upstream assets as
  shipped). The cu134 build (803 MB) was not extracted — layout presumed
  identical, **unverified**.
- **G4 resolution — owner-approved gate amendment (2026-12-22, branch
  `feat/seppia-and-runpath-gate`):** path (b) taken. The owner judged the
  layout "safe in how the package would land", and containment is
  provable rather than assumed: `verify-elf` now accepts `.`/`..` RUNPATH
  components **only when the directory the entry resolves to is
  provably inside the package root** (`realpath -m` normalization +
  containment check, mirroring the DT_NEEDED containment guard;
  traversals above the root are rejected). **Follow-up tightening on the
  same branch:** the containment proof now runs `realpath -m` on
  **every** `$ORIGIN`-relative entry — with or without `.`/`..` — so a
  plain `$ORIGIN/escape` symlink pointing outside the root is rejected
  too (the initial amendment kept dot-free entries in lexical form and
  could be escaped that way). Unit-test fixture (e) covers the exact
  seppia shape (exe in `bin/`, libs in sibling `lib/`, RUNPATH
  `$ORIGIN/../lib:$ORIGIN`): PASS with the real package root, FAIL when
  the ".." resolves outside the root, FAIL when the declared root does
  not contain the sibling `lib/`, plus a `.`-component PASS case
  (`$ORIGIN/./../lib:$ORIGIN/.`) and an escaping-symlink RUNPATH FAIL
  case (`$ORIGIN/escape` → a directory outside the root). All 27
  `verify-elf-unit` cases pass (25 pre-existing, 0 regressions). Re-run
  against the real v0.8.2 binary:
  `verify-elf --class prebuilt-upstream --backend cuda --glibc-max 2.35
  --arch x86_64 --package-root <tree> bin/seppia` → **PASS** (max
  required GLIBC 2.35 ≤ 2.35, exit 0). **Frozen-doc drift resolved
  (owner-approved, commit 2f41cb9):** the old blanket-RUNPATH wording in
  ARCHITECTURE.md §5 (line 380: "`$ORIGIN` / `$ORIGIN/lib` `RUNPATH`
  only") and AGENTGUIDE.md §2 ("`$ORIGIN` or
  `$ORIGIN/<safe-relative-subpath>` only") was amended to the
  containment rule, with the matching `flake.nix` SHA-256 pins updated.

- **G5 PASS (owner-corrected 2026-12-22; originally misapplied as FAIL) —
  BSL 1.1 does not block the upstream-prebuilt delivery model, and the
  0F CUDA HOLD does not apply to it.** The
  [LICENSE](https://github.com/sfumato-ai/seppia/blob/main/LICENSE) is
  **Business Source License 1.1**, licensor **ScrapeGraphAI Inc. (d/b/a
  Sfumato AI)** — source-available, not OSI open source. Production use is
  free for: (a) individuals, personal/non-commercial; (b) academic/non-profit
  research; (c) entities with Total Finances (highest of TTM revenue /
  cumulative funding / operating budget, consolidated across affiliates)
  **< USD $1,000,000**. Excluded: white-label/managed hosting for ≥$1M
  entities; standalone hosted inference APIs competing with the licensor.
  Crossing $1M grants 60 days to buy a commercial license
  ([ENTERPRISE.md](https://github.com/sfumato-ai/seppia/blob/main/ENTERPRISE.md)
  sells Growth / Hosted-API / Custom-kernel licenses). **Change Date
  2030-12-07 → Apache-2.0.** `THIRD_PARTY_NOTICES.txt` confirms the release
  bundles `libcudart.so.12` + `libcublasLt.so.12` (Windows:
  `cudart64_12.dll`, `cublasLt64_12.dll`) under the **NVIDIA CUDA Toolkit
  EULA (Attachment A)**.

  **Why this is G5 PASS for llm-manager's model (the original FAIL was a
  policy-scope error, owner-corrected 2026-12-22):**

  1. **llm-manager redistributes nothing.** `mode = "prebuilt"` (the
     2026-12-18 Option 1 amendment): "verified official upstream Linux
     release binaries consumed directly — zero self-compilation, zero
     re-hosting". llm-manager carries metadata + verification (SHA-256,
     minisign); the bytes flow **user → GitHub**, never through
     llm-manager infrastructure. The fetch is the user's act performed by
     the manager on their behalf — the same posture as a package manager
     pointing at an upstream index. No distribution act by llm-manager =
     no licensing gate on the fetched artifact.
  2. **The CUDA EULA `.so`s are upstream's redistribution, not ours.**
     `libcudart.so.12` + `libcublasLt.so.12` ship **inside seppia's official
     release**; whether NVIDIA's EULA permits that is the licensor's
     question, not llm-manager's. The 0F HOLD
     ([redistribution-review.md](../licensing/redistribution-review.md))
     governs artifacts **llm-manager builds and stages itself** (its §1
     targets are `llama.cpp/cpu-generic` and `llama.cpp/cuda12` under
     `build/out/...`), and its §8.3 hard gate binds "**0H's packaging
     step**" — the packaging of llm-manager-built artifacts. Neither
     reaches an upstream prebuilt consumed directly.
  3. **BSL 1.1's grant expressly includes redistribution** ("the right to
     copy, modify, create derivative works, redistribute, and make
     non-production use"); its production-use exclusions bind the *user's
     use pattern* (hosting businesses, competing APIs), not the manager.
     For the owner's personal host the grant applies directly (individual,
     personal use). The conspicuous-display requirement is satisfied by
     the LICENSE file shipped in the archive, which lands with the install.
  4. **The repo's own machine-readable status already embodies this:**
     [publish-status.json](../licensing/publish-status.json) marks *every*
     `mode = "prebuilt"` target `PUBLISH` — including
     `llama.cpp/prebuilt-cuda12` and `llama.cpp/prebuilt-cuda13` — while
     only the llm-manager-built `llama.cpp/cuda12` is `HOLD`; its `note`
     states prebuilt targets "point directly at verified official upstream
     release URLs with zero re-hosting or redistribution". Spelled out in
     the 0F review's Scope clarification + §8.3 (2026-12-22) and the
     README's prebuilt paragraph.

  Residual note (not a gate): if the owner ever *mirrors or re-hosts* the
  archive from llm-manager infrastructure, the posture changes to
  redistribution and both BSL 1.1 and the CUDA EULA questions revive.
  Keep the fetcher pointed at the upstream release.

- **G6 PASS — RTX 3090 explicitly supported.** Fatbins ship sm_86/sm_89/
  sm_120; `--profile 3090` / `auto` detects the card (CLI.md: "detects
  RTX 3090 (sm_86, 20–28 GiB, 78–86 SMs)"). Third-party RTX 3090 results
  exist: issue #303 (PCIe 3.0 x4, expert spill) and an external benchmark
  (511–538 tok/s code with DFlash2 vs 196–205 Basalt on the same card).
  Host driver measured 620.85.02 — covers both the cu128 (CUDA 12.8+) and
  cu134 (CUDA 13.0+) builds.

- **Trust/maturity notes:** created three weeks before this research;
  self-declared beta with promised breakage; three releases in three
  days; CLA + commercial-licensing funnel; marketing narrative ("Anthropic
  banned us") unverified and irrelevant to the gates. Licensor is a
  web-scraping company (ScrapeGraphAI) — due-diligence note only.

- **Verdict: PASS all gates (G1–G6) — the most promising candidate found
  so far and the first integrate-eligible engine.** Single-binary HTTP
  server, GGUF/safetensors in, zero Python, runs on this host's RTX 3090;
  G4 resolved by the owner-approved gate amendment (above); G5 resolved by
  the owner's scope correction (above — `mode = "prebuilt"` downloads
  directly from upstream rather than redistributing, so the BSL 1.1 code
  license and the upstream-bundled CUDA EULA `.so`s are the licensor's
  redistribution acts, and the owner's personal use is expressly covered
  by the BSL grant). **No recipe or registry change in this report** — it
  is the research record. If the owner wants seppia installed through
  llm-manager, the next step is a `mode = "prebuilt"` recipe (upstream
  release URL + SHA-256 pin, `prebuilt-upstream` class, companion
  `lib/*.so` handling per the amended RUNPATH rule). Honest note: this
  is not a zero-effort drop-in — seppia's `bin/<exe>` + sibling `lib/`
  bundle shape needs two small downstream updates first:
  `build/drivers/prebuilt.sh:419–420` (today requires the executable at
  the top level of the package root) and
  `internal/engines/installer/nixos_compat.go:392` (`scanPackageELFs`
  walks `filepath.Dir(execPath)`, so it would miss sibling
  `../lib/*.so` when staging on NixOS). Both are engineering tasks
  awaiting the owner go-ahead.

## 4. Python serving-plane packaging: compiled, bundled or system?

The frozen contracts forbid Python/PyTorch on the serving path
(ARCHITECTURE.md §5), so for every Python-touching candidate the exact
packaging answer matters. Answers per candidate, with sources:

**(1) Is Python compiled/frozen or interpreted?**

- **Strata:** interpreted. The `strata-control` bundle ships `serve/` as
  `.py` source plus a **bundled CPython 3.12.15** runtime and ~20 pip
  packages (numpy, textual, requests, pillow, …)
  ([strata-prebuilt-proof.md](strata-prebuilt-proof.md) §5.2). Nothing is
  frozen or compiled to a native image.
- **Basalt:** interpreted. `serve/` is `.py` source; the server itself
  enforces `sys.version_info >= (3, 12)` at startup
  ([server.py](https://github.com/jesdga95/basalt/blob/main/serve/server.py)).
  No compiled/frozen Python artifact exists in the release.
- **NInfer / Infernix / capy-flash / ninfer-ext:** no Python on the serving
  path at all — the HTTP server is a native C++ binary
  (`ninfer-serve` / `infernix-serve`). ninfer-ext's Python 3.11 is build- and
  conversion-time tooling only.
- **Ignis:** no Python; the serving plane is compiled Rust.

**(2) Where does the interpreter come from?**

- **Strata:** from the release archive itself — CPython 3.12.15 is bundled
  inside `strata-control-*.tar.gz` (confirmed for 0.1.84 in the audit; the
  0.1.89 control bundle keeps the same layout and was confirmed to bundle
  CPython 3.12.15 during this research). The engine never interprets
  anything; only the control plane does.
- **Basalt:** from **uv at install time**. The release archive contains
  `pyproject.toml` + `uv.lock` but no `.venv`; the user runs `uv sync`,
  which downloads a uv-managed CPython (constraint 3.12–3.14) and installs
  the pinned dependency set. The interpreter is therefore neither bundled by
  upstream nor pinned to a digest llm-manager could verify — it is whatever
  uv fetches on the target machine.
- **NInfer family / Ignis:** no interpreter exists on the serving path, so
  the question does not arise.

**(3) What does Basalt's release archive contain?**

Verified by direct listing on 2026-12-22 (v0.10.0 linux-x64, SHA-256
`9770620d…` matches the official digest; 287 entries): `bin/` (the C++
engine binaries), `serve/` (the Python server + web UI), `tools/`, `docs/`,
`pyproject.toml`, `uv.lock`, license texts — and **neither `uv` itself, nor
any Python interpreter, nor a pre-synced `.venv`, nor bundled CUDA shared
libraries**. [docs/install.md](https://github.com/jesdga95/basalt/blob/main/docs/install.md)
makes this explicit: step 1 is "Install [uv](https://docs.astral.sh/uv/getting-started/installation/)"
on the host, step 2 runs `uv sync` in the extracted folder (uv then
downloads a CPython 3.12–3.14 if the machine has none), and model packs are
fetched with `uv tool run --from huggingface-hub hf download …`. There is
no single-executable serving path: `basalt serve` is a thin entry point into
the Python server, which then spawns `bin/basalt --serve` as a resident
stdin/stdout worker.

**(4) Does Strata still bundle CPython at v0.2.37?**

**Yes.** The v0.2.37 release still ships `strata-control` bundles per
platform (`strata-control-0.1.89-linux-x86_64.tar.gz`, 97,029,606 bytes;
also aarch64/macOS/Windows variants — release asset list, 2026-12-22), and
the control bundle continues to carry the bundled CPython 3.12.15 runtime
with the Python `serve/` plane, exactly as at v0.2.34
([strata-prebuilt-proof.md](strata-prebuilt-proof.md) §5.2). Nothing in the
v0.2.35–v0.2.37 release notes indicates any change to this split.

**(5) Non-Python candidates — confirmed no Python runtime?**

- **Ignis:** confirmed — Rust workspace, single native binary, no Python
  component documented or shipped (README + v0.12.1 release assets).
- **NInfer, Infernix, capy-flash:** confirmed for the serving path — the
  OpenAI/Anthropic HTTP server is the native `ninfer-serve` /
  `infernix-serve` C++ binary (each README). capy-flash's
  `tools/capy_flash/add_vision.py` (vision-tower attachment) is an offline
  artifact tool, not part of serving.
- **ninfer-ext:** confirmed for the serving path — `apps/CMakeLists.txt`
  builds `ninfer-serve` as pure C++; Python appears only under `tools/`
  (conversion/inspection/bench, "The maintained environment uses Python
  3.11").

**(6) Conclusion — G1/G3 implications.**

The Python question is decisive for exactly two candidates, and it cuts the
same way for both. **Strata and Basalt fail G1 and G3 together**: their
native binaries are token-ID workers with no HTTP listener, and the
OpenAI/Anthropic plane is Python — bundled CPython for Strata, uv-fetched
CPython for Basalt. Integrating either would require the owner to amend the
frozen contracts for a two-process engine shape (control plane + worker),
which [strata-prebuilt-proof.md](strata-prebuilt-proof.md) §7 already flagged
as a 1B frozen-contract change no subagent may make. **The NInfer family and
Ignis pass G1/G3 cleanly** — native single-binary HTTP servers with no
Python anywhere on the request path — which is precisely the engine shape
the frozen runtime-adapter contract assumes. Their failure is elsewhere:
G2 (proprietary `.ninfer`/`.ignis`/`.basalt` artifacts instead of
GGUF/safetensors) and, for everything except Ignis, G6 (Blackwell-only
hardware). In short: **the 2026 engine generation has solved the serving-
plane problem this project cares about (native HTTP servers exist and are
shipping), but has simultaneously abandoned the model-format problem (GGUF)
that the frozen recipe schema is built on.** No observed upstream direction
suggests the NInfer family or Ignis will adopt GGUF; their quantization
layouts (EXL3, NVFP4, custom) are decoded by kernels that live only in their
own repos.

### 4.1 Python dependency manifests & serving-plane bases (measured 2026-12-22)

Fetched from the upstream repos at main (Basalt `pyproject.toml`; Strata
`terminal/requirements.txt`, `terminal/serve/server.py`,
`engine/third_party/`; Basalt `THIRD_PARTY_LICENSES`).

**Runtime Python dependencies (pinned):**

| Package | Basalt (v0.10.0, `pyproject.toml` + `uv.lock`) | Strata (v0.2.37, `terminal/requirements.txt`) |
| --- | --- | --- |
| Python | `>=3.12, <3.15` | 3.10+ (3.11+/3.12+ preferred; per-range pins) |
| numpy | 2.5.3 | 2.5.3 / 2.4.6 / 2.2.6 (per Python range) |
| jinja2 (+markupsafe) | 3.1.6 (+3.0.3) | 3.1.6 (+3.0.3) |
| regex | 2026.9.10 | 2026.9.10 |
| pyyaml | 6.0.3 ("gguf-py's") | 6.0.3 |
| tqdm | 4.70.1 ("gguf-py's") | 4.70.1 |
| pillow | 13.0.0 | 13.0.0 (12.3.0 on py<3.11, GHSA-78g4-xqwv-q3g8 note) |
| psutil | 7.2.2 | 7.2.2 |
| requests (+certifi, urllib3, idna, charset-normalizer, truststore) | — | 2.34.2 + deps |
| pypdf | 7.0.1 | — |
| zstandard | — | 0.25.0 (`.strata` manifests, converters) |
| colorama | — | 0.4.6 (win32) |
| textual (TUI, dev/test) | — | 8.2.8 |
| test group | safetensors 0.8.0, pytest 9.1.1, pytest-xdist, pytest-timeout | pytest 9.1.1 |

**Neither Python side is an ML stack.** No PyTorch, no transformers, no
vLLM — the serving planes are the **Python stdlib `http.server`**
(`BaseHTTPRequestHandler`; Strata uses `ThreadingHTTPServer`) plus
`jinja2` (chat templates), `pillow` (image conversion) and small glue
packages. Both servers share the identical engine-boundary design:
`Engine.generate(prompt_ids, max_new, sampling, cancel) -> token ids` over a
resident `--serve` worker on stdin/stdout (Strata: `GEN <max_new> <ids>` →
`T <id>` lines). Strata's server additionally runs MCP tools
(`serve/mcp.py`), vision via `strata-vision`, and optional image generation
by shelling out to **stable-diffusion.cpp's `sd-cli`**; Basalt's adds pypdf
document handling, the web console and Prometheus `/metrics`.

**What the engines themselves are based on:**

- **Strata engine** (C++; CUDA/HIP/SYCL/Metal): custom kernels for
  Qwen3.8-Flash-Next (DeltaNet + MoE experts), with `engine/third_party/`
  carrying **ggml**, a **`strata-ggml`** fork, **`strata-gguf-py`**, stb,
  zstd-dec, gufo, libstrix, sfnx. `docs/HOW_IT_WORKS.md`: CPU kernels are
  "AVX-512 / AVX2 … ggml's for the i-quants".
- **Basalt engine** (C++/CUDA, Blackwell): `THIRD_PARTY_LICENSES` opens with
  "**Basalt includes or is derived from** the following projects:
  **Strata** (MIT, Copyright Niko1221) …" — then Project Maya (via Strata
  `src/dsv41`), **ggml and llama.cpp** (MIT; quantization formats, CPU dot
  products, MMQ per `docs/building.md`), **llama.cpp's gguf-py**
  (`tools/ggufq.py`), sushi, stb_image, **Infernix (Apache-2.0)**,
  **ninfer (Apache-2.0)**, ingine-batch, and model chat-encodings.

**Lineage note:** the 2026 generation is intertwined — Strata (MIT) is the
base Basalt derives from, and Basalt in turn incorporates ninfer/Infernix
(Apache-2.0) code. For the §9.2 amendment decision this cuts both ways: the
"Python serving plane" is thin stdlib glue (9 pinned packages for Basalt,
~16 for Strata incl. transitive), not the heavy PyTorch/transformers stack
the §5 policy was written against — but it is still Python on the request
path, and Basalt's derivation chain adds a second layer of provenance to
audit.

## 5. Strata delta: v0.2.34 (audited) → v0.2.37 (current)

What changed upstream since the 2026-12-18 audit
([strata-prebuilt-proof.md](strata-prebuilt-proof.md)), per the
[releases API](https://api.github.com/repos/Niko1221/Strata/releases):

| | v0.2.34 (audit) | v0.2.35 (12-19) | v0.2.36 (12-20) | v0.2.37 (12-21) |
| --- | --- | --- | --- | --- |
| Engine / Control | 0.1.84 / 0.1.84 | 0.1.85 / 0.1.85 (+ `strata-nemochonk` 0.1.85) | 0.1.87 / 0.1.87 (+ nemochonk 0.1.88 hotfix) | 0.1.89 / 0.1.89 |
| Headline | — (audit target) | NemoChonk-Nano-95B-A7B engine; GGUF import fixes; Qwen4 AMD speedups | nemochonk `[pp-pool]` staging-restore fix, NaN-logit guards, full 10-arch Windows HIP bundle | Qwen4-35B-A3B performance/long-context/concurrency release; 340 community PRs from 178 contributors; DFlash2 on by default |
| Serving architecture | engine worker + Python `serve/` + bundled CPython | unchanged | unchanged | unchanged |

Gate-relevant observations:

1. **The architecture split is untouched.** No release note in v0.2.35,
   v0.2.36 or v0.2.37 mentions a standalone HTTP-server mode for the engine
   binary, a GGUF-direct serving path, or any reduction of the Python
   control plane. G1/G2/G3 verdicts carry over verbatim.
2. **GGUF remains an import format, not a serving format.** v0.2.35 "fixes
   GGUF imports"; the app still converts GGUF/K-quants/GSQ-RCO builds into
   Strata packs the engine reads. G2 stays FAIL.
3. **The 0.1.89 CUDA 12 engine asset was not re-extracted for this
   research** (research-only scope; no large downloads). The v0.2.34 ELF
   PASS (max GLIBC 2.34, `RUNPATH $ORIGIN`, bundled cudart/cublas, dlopen'd
   `libcuda.so.1`) is expected to carry over given identical packaging, but
   that is an inference, not a measurement — mark **unverified** until a
   future audit downloads and runs `verify-elf` on it.
4. **Version churn is fast:** three releases in three days (v0.2.35→v0.2.37),
   engine 0.1.84→0.1.89. Any future recipe pin must re-verify digests at
   pin time regardless; the release's own `SHA256SUMS.txt` and signed
   `engine-component.json` (ed25519, per audit §4.1) support that.

**Net: the HOLD verdict from 2026-12-18 is unchanged.** Strata moved fast on
performance and hardware coverage; it did not move at all on the two things
this project's contracts require (standalone HTTP server, GGUF/safetensors).

## 6. Broader sweep — anything else that could pass the gates?

- **Already-audited GGUF-native servers** (llama.cpp, mistral.rs, koboldcpp,
  llamafile, ollama): [upstream-prebuilt-audit.md](upstream-prebuilt-audit.md)
  found them all BLOCKED under the pre-Option-1 `fully-static` /
  `driver-dependent` classes (app-`.so` bundles, SDK-lib shipping,
  PyInstaller runtime unpacking, missing LICENSE in tarball).
  [option1-prebuilt-upstream-proof.md](option1-prebuilt-upstream-proof.md)
  superseded that conclusion with the `prebuilt-upstream` class: llama.cpp
  and mistral.rs now ship active `PUBLISH` `mode = "prebuilt"` recipes in
  [publish-status.json](../licensing/publish-status.json) alongside their
  `mode = "build"` fallbacks. Nothing in this research changes those
  verdicts; they remain the only GGUF-native OpenAI-server family.
- **The NInfer fork ecosystem** (searched 2026-12-22): Infernix, capy-flash
  (and the TP2/Windows/DFlash2 forks listed in capy-flash's NOTICE) are the
  active line. All share NInfer's `.ninfer` format and Blackwell focus; no
  fork was found that adds a GGUF loader or pre-Blackwell support.
- **vLLM / TGI / SGLang-class servers:** Python serving planes by
  construction; fail G3 a fortiori (not re-audited here — the frozen policy
  already excludes them; see ARCHITECTURE.md §5).
- No *new* 2026-era engine was found that is simultaneously (a) a
  standalone native OpenAI HTTP server, (b) GGUF/safetensors-native, and
  (c) shipping digest-verified Linux prebuilts — with one exception this
  research itself uncovered: seppia (§3.8) satisfies all three, on a
  narrow set of model families. For general-purpose GGUF serving the
  llama.cpp path remains the established answer (`mode = "build"` plus
  its active `mode = "prebuilt"` recipes).

## 7. Recommendations

1. **No integrations yet — but one candidate passes.** Seppia (§3.8) is
   the sole candidate passing G1–G6; no other candidate does. Per the
   honesty gate, nothing was created: no `recipes/`, no adapters, no
   registry rows.
2. **Strata: keep HOLD.** Re-audit only if upstream ships a standalone
   HTTP-server executable or GGUF-direct serving; the v0.2.34→v0.2.37 delta
   shows no movement on either.
3. **Basalt, Infernix, capy-flash, ninfer-ext: REJECT** for this host —
   Blackwell-only hardware (and for Basalt additionally a Python serving
   plane and glibc 2.38 floor). ninfer-ext is additionally retired upstream.
4. **NInfer: HOLD as the shape reference.** It is the clearest example of
   the engine shape the frozen contract wants (native single-binary OpenAI
   server). If it ever ships pre-Blackwell Linux prebuilts and a
   GGUF/safetensors loader, re-audit from a pinned tag.
5. **Ignis: WATCH — first candidate if the G2 question is ever revisited.**
   It passes G1/G3/G6 today and fails only G2 (plus an unfinished G4 ELF
   audit; G5 is resolved by the §2 scope rule — the upstream-bundled CUDA
   13 runtime is upstream's redistribution act under direct
   `mode = "prebuilt"` consumption). A future owner decision on amending
   the recipe schema beyond `formats = ["gguf"]` (a frozen 1B change)
   should start with a full `verify-elf` pass on the Ignis v0.12.1 asset;
   a CUDA-13 redistribution review is needed only if the assets are ever
   mirrored or re-hosted. Until then, no action.
6. **llama.cpp remains the established GGUF path:** it satisfies GGUF +
   OpenAI API + this host's RTX 3090 via both its `mode = "build"` recipes
   and its active `PUBLISH` `mode = "prebuilt"` (`prebuilt-upstream`)
   recipes; seppia (§3.8) is the only other candidate that passes every
   gate on this host.

## 8. Packaging & bundling matrix — is the download fully bundled, and how could it ride an llm-manager install path?

Added 2026-12-22 (owner follow-up). Question: for each candidate, what does
the actual download package contain, can it run from the package without
outside dependencies, and which llm-manager install mechanism could carry it?

**At a glance (consolidated, verified 2026-12-22):**

| Engine | Latest | Download package | Fully bundled? | Outside deps that remain | Runs on RTX 3090? | Blocking gates | Integration option |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Strata** | v0.2.37 (engine 0.1.89) | engine tarball 865 MB + control tarball 97 MB | ✅ engine: CUDA 12.9 runtime + cuBLAS + cuBLASLt in-archive; ✅ control: bundled CPython 3.12.15 + ~20 pip packages | NVIDIA driver only | ✅ sm_60–sm_120 incl. sm_86 | G1 (worker, not server), G2 (pack format), G3 (Python serving plane) | **Contract amendment required** — process-tree engine shape + vendored-runtime exception + `strata-pack` format + 0F CUDA-12 sign-off only if llm-manager builds or mirrors the bundle (under direct `mode = "prebuilt"` consumption the bundled CUDA runtime is upstream's redistribution act, §2 G5 scope note). A host-capable candidate alongside seppia; server already has supervisor hooks (`--owner-fd`, `--ready-file`, `--host/--port`) |
| **Basalt** | v0.10.0 | tarball 103 MB (`bin/`, `serve/`, `uv.lock`) | ⚠️ CUDA runtime static in-binary; **no cuBLAS, no uv, no Python, no `.venv`** | host **CUDA 13 toolkit** (cuBLAS dlopen'd, no RUNPATH); **uv + CPython fetched at install**; driver (CUDA 13 era) | ❌ Blackwell-only (sm_120/121) | G1, G2, G3, G4 (**glibc 2.38 measured**), G6 | **None.** A uv check fixes 1 sub-item of a 5-gate failure incl. unfixable hardware; even on Blackwell it needs Strata's amendments with worse packaging |
| **NInfer** | master | **none — zero releases** | — | source build needs CUDA toolkit; `.ninfer` artifacts from HF | ❌ RTX 5090 / DGX Spark only | G2, G4 (no prebuilt), G6 | Source-build recipe (`mode = "build"`) only + G2 amendment; **watch as the shape reference** (native single-binary OpenAI server) |
| **Infernix** | main | **none found** | — | source build; CUDA 13.4 | ❌ RTX 5090 / PRO 6000 only | G2, G4, G6 | None today |
| **capy-flash** | v0.19.1 | tarball 778 MB (`sm120a-ubuntu26.04`) + sha256 | ❓ unverified (not extracted; size suggests bundled CUDA runtime) | host glibc ≈ 2.43 (asset-name baseline); 1–2× 16 GB RTX 50; driver | ❌ sm_120 only | G2, G4 (glibc ≫ 2.35), G6 | None today |
| **Ignis** | v0.12.1 | 4 archives + sha256 (linux x86_64 `86;120a`, linux `80;120a`, aarch64 DGX Spark, Windows zip) + container | ✅ **CUDA 13 runtime in every archive** (`libcudart.so.13` / `cudart64_*.dll`); single Rust server binary | driver new enough for CUDA 13; models from catalog (`.ignis`/`.ninfer`, not in package) | ✅ benchmarked (301→604 tok/s) | **G2 only** (+ G4 audit not yet run; G5 resolved by the §2 scope note) | **WATCH — closest candidate besides seppia.** If the owner ever amends G2 (model format): `install-prebuilt` after a `verify-elf` pass (a CUDA-13 redistribution review only if the assets are mirrored or re-hosted) |
| **seppia** | v0.8.2 (2026-12-20) | tarball 1.15 GB: `bin/seppia` (1.21 GB fatbin sm_86/89/120) + `lib/libcudart.so.12` + `lib/libcublasLt.so.12` (751 MB) + licenses; SHA-256-published | ✅ CUDA 12.9 runtime + cuBLASLt in-archive; single C++20 binary, zero Python | NVIDIA driver only (dlopen'd — no `libcuda.so.1` link); models: standard unsloth Qwen4 GGUF (~30 GB) + optional drafter/n-gram downloads | ✅ **RTX 3090 sm_86 explicit** (`--profile 3090`; third-party 3090 benchmarks exist) | **None.** G4 was a measured `verify-elf` FAIL (RUNPATH `$ORIGIN/../lib`) — **resolved 2026-12-22** by the owner-approved gate amendment (containment-checked `..`); seppia v0.8.2 now **PASSes**. G5 was misapplied as FAIL — **owner-corrected 2026-12-22**: `mode = "prebuilt"` downloads directly from upstream rather than redistributing (ARCHITECTURE.md §4), so BSL 1.1 / bundled CUDA EULA are the licensor's redistribution questions, not llm-manager's (§3.8) | **PASS all gates — first integrate-eligible candidate.** Next step if the owner wants it: a `mode = "prebuilt"` recipe (upstream URL + SHA-256 pin, `prebuilt-upstream` class) plus the two small downstream updates for the `bin/<exe>` + sibling `lib/` shape noted in §3.8 — an owner go-ahead item |
| **ninfer-ext** | master | **none — zero releases**; retired 2026-10-22 | — | — | ❌ RTX 5090-focused | G2, G4, G6 + retired | None |

Baseline: the current engines (llama.cpp, ik_llama.cpp, mistral.rs, …) remain
the established GGUF/safetensors-native path on this host — shipped as
`mode = "build"` recipes and, for llama.cpp and mistral.rs, as active
`PUBLISH` `mode = "prebuilt"` (`prebuilt-upstream`) recipes; seppia (§3.8)
now also satisfies every gate on this host.



### 8.1 What "fully bundled" can mean for a GPU engine

No GPU engine is 100% dependency-free: the **NVIDIA driver** (`libcuda.so.1`)
is always a host dependency. llm-manager's `prebuilt-upstream` class exists
precisely for this shape — driver-dependent linkage with `libcuda.so.1` /
`libvulkan.so.1` as the only allowlisted host libraries
([strata-prebuilt-proof.md](strata-prebuilt-proof.md) §4.2,
[ARCHITECTURE.md](../../ARCHITECTURE.md) §5). The practical test is therefore:

> Does the archive contain **everything except the driver** (CUDA runtime,
> cuBLAS, interpreter, …) and run on a stock distro (glibc ≤ 2.35, x86_64)?

### 8.2 Packaging matrix (verified 2026-12-22)

| Engine (version) | Download package | What's inside the package | Bundled in-package | Host dependencies that remain | Runs from the package alone? |
| --- | --- | --- | --- | --- | --- |
| **Strata** engine (0.1.89; audited at 0.1.84) | `strata-engine-*-linux-x86_64-cuda-cuda12.tar.gz` (865 MB) | `strata` worker exe (590 MB), `strata-vision`, **`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`** (`RUNPATH $ORIGIN`), signed `engine-component.json`, `SYSTEM-LIBS.txt`, licenses | CUDA 12.9 runtime + cuBLAS + cuBLASLt | NVIDIA driver only (dlopen'd `libcuda.so.1`); base glibc libs (max GLIBC 2.34) | **Yes for the worker** — but the worker is not a server. The OpenAI API lives in a *second* package: `strata-control-*.tar.gz` (97 MB) = bundled CPython 3.12.15 + ~20 pip packages + `serve/*.py` |
| **Basalt** (v0.10.0) | `basalt-v0.10.0-linux-x64.tar.gz` (103 MB; **archive listing verified 2026-12-22**, SHA-256 matches the official digest, 287 entries) | `bin/` (4 C++ binaries: `basalt`, `basalt-bench`, `basalt-device`, `basalt-vision`; CUDA runtime **statically linked**), `serve/` (Python source + web UI), `tools/` (Python), `docs/`, `data/flags.toml`, `pyproject.toml`, `uv.lock`, LICENSEs. **No `uv` binary, no Python interpreter, no `.venv`, no bundled CUDA `.so`s** (measured: the full listing contains zero matches for uv/python/cudart/cublas beyond `uv.lock` itself) | CUDA runtime (static, in-binary) | **`uv` installed by the user first** ([docs/install.md](https://github.com/jesdga95/basalt/blob/main/docs/install.md) step 1: "Install uv… run `uv --version`"), then `uv sync` fetches CPython 3.12–3.14 + pinned packages. **CUDA 13 toolkit libraries on the host at runtime**: cuBLAS/cuBLASLt are dlopen'd and release archives ship **without RUNPATH** (`basalt doctor` reports; runs stop with an install hint). Model packs are fetched with `uv tool run … hf download`. glibc 2.38 floor. Blackwell-only | **No** — three outside dependencies before the engine runs (uv, Python via uv, host cuBLAS) |
| **NInfer** (master) | **none — zero GitHub releases**, source-only | — | — | A source build would need the CUDA toolkit; models are `.ninfer` artifacts downloaded separately | **No package exists** |
| **Infernix** (main) | **none found** (`has_downloads: false`) | — | — | source build only; CUDA 13.4; Windows-first | **No package exists** |
| **capy-flash** (v0.19.1) | `capy-flash-v0.19.1-linux-x86_64-sm120a-ubuntu26.04.tar.gz` (778 MB) + `.sha256` | launchers + server (contents not documented in release notes; **not extracted for this research — unverified**); size suggests bundled CUDA runtime | unknown | Archive name pins **sm_120a** and an **Ubuntu 26.04** build baseline (glibc ≈ 2.43 ≫ 2.35); RTX 50-series 16 GB only | **Probably yes on its target host** (Ubuntu 26.04 + RTX 50), but fails llm-manager's portability gate by construction |
| **Ignis** (v0.12.1) | 4 archives + `.sha256` each: linux-x86_64 (197 MB, `86;120a`), linux-x86_64 `archs-80-120a` (197 MB), linux-aarch64 (111 MB, DGX Spark only), Windows zip (192 MB); plus container `ghcr.io/gpillon/ignis:0.12.1` | single Rust server binary; **"Each archive carries the CUDA 13 runtime: the Linux tarballs `libcudart.so.13`, the Windows zip `cudart64_*.dll`"** (release notes); container "carries the CUDA runtime but no driver" | CUDA 13 runtime (libcudart) | **NVIDIA driver new enough for CUDA 13 only**; models are *not* included ("the server downloads one from its catalog") | **Yes — driver aside.** x86-64 binaries are compiled for CC 8.6 + 12.0, so the **RTX 3090 is a supported, benchmarked target** (release notes: RTX 3090 trellis 301 → 604 tok/s). glibc floor **unverified** (no `verify-elf` run yet) |
| **seppia** (v0.8.2, cu128 = plain linux tarball, byte-identical) | `seppia-linux-x86_64-cu128.tar.gz` (1.15 GB; SHA-256 `e5bb9c3a…` matches the official `SHA256SUMS.txt`; **extracted and verified 2026-12-22**, 5 files) | `bin/seppia` (1.21 GB fatbin: sm_86/sm_89/sm_120 kernels + statically linked libstdc++), `lib/libcudart.so.12` (728 KB), `lib/libcublasLt.so.12` (751 MB), `LICENSE` (BSL 1.1), `THIRD_PARTY_NOTICES.txt`. `RUNPATH $ORIGIN/../lib:$ORIGIN`; DT_NEEDED = the two bundled libs + `libc.so.6`/`libm.so.6`/loader only (driver dlopen'd, no `libcuda.so.1` link; no `libpython*`) | CUDA 12 runtime + cuBLASLt | NVIDIA driver only (host 620.85.02 measured — covers cu128 and cu134 builds); models downloaded separately (unsloth Qwen4 GGUF ~30 GB + optional DFlash2 drafter 0.74 GB + n-gram table ~10.7 GB) | **Yes at runtime — and now passes the gate too**: the original `verify-elf` FAIL (the `..` in `$ORIGIN/../lib` rejected; sibling `lib/` outside the exe-anchored search dirs) was resolved by the owner-approved 2026-12-22 gate amendment — `.`/`..` RUNPATH components accepted only when provably inside the package root. Re-run on the real v0.8.2 binary: **PASS** (GLIBC exe 2.35 ≤ 2.35, libs 2.27/2.17; §3.8) |
| **ninfer-ext** (master) | **none — zero GitHub releases**, source-only; retired 2026-10-22 | — | — | — | **No package exists** |

### 8.3 How each could ride an llm-manager install path

llm-manager has three engine-delivery mechanisms: (a) **`mode = "build"`
recipes** — pinned-commit Nix hermetic builds producing registry artifacts
(`recipes/<engine>/`, minisign-signed index; how llama.cpp, ik_llama.cpp,
mistral.rs, stable-diffusion.cpp ship); (b) **`llmmgr engine
install-prebuilt`** — the `prebuilt-upstream` class (owner-approved
2026-12-18 amendment): verified official upstream release asset, SHA-256
pinned, `verify-elf --class prebuilt-upstream` gate (glibc ≤ 2.35, driver
allowlist); (c) **external binaries** (`Origin = external`, unaudited).

| Engine | Mechanism that could carry it | What that would take | Verdict |
| --- | --- | --- | --- |
| **Strata** | (b) mechanically — the engine tarball already passes `verify-elf` (audit §4.3, max GLIBC 2.34, `RUNPATH $ORIGIN`, allowlisted dlopen) | **Nothing on the packaging side.** The blocker is architectural, not packaging: the engine is a stdin/stdout token worker; serving needs the second Python `strata-control` package → frozen-contract amendment for a two-process engine shape (1B) + an exception to "never Python" (§5). Neither is a packaging decision | HOLD — best-bundled package, unusable engine shape |
| **Basalt** | (b) fails: glibc 2.38 > 2.35, host cuBLAS 13 dependency, no RUNPATH; (a) impractical: CUDA 13 + Blackwell-only + Python serving plane | Upstream would need to bundle cuBLAS in-archive, lower the glibc floor, and ship a native server | REJECT — not self-contained |
| **NInfer / Infernix / ninfer-ext** | (a) only — a Nix `mode = "build"` recipe from a pinned commit (llm-manager already builds CUDA engines in the pinned old-glibc container) | A recipe + the `.ninfer`/`.infernix` artifact loader as a **new model format** (G2 amendment) + pre-Blackwell support that does not exist | HOLD/REJECT — no package, no GGUF path |
| **capy-flash** | (b) fails on the asset itself: `sm120a-ubuntu26.04` pins glibc ≈ 2.43 and one GPU family | Upstream would need a portable-baseline build (like their Windows assets) — none exists | REJECT for this host |
| **Ignis** | **(b) — a package shape that already matches `prebuilt-upstream`** (seppia's does too, and passes the gate): single native server binary, CUDA runtime in-archive, driver-only host dep, `.sha256` per asset, x86_64 + aarch64 targets | Three things, in order: ① `verify-elf --class prebuilt-upstream --backend cuda --glibc-max 2.35` on the v0.12.1 x86_64 asset (glibc floor unknown); ② no 0F review needed for direct `mode = "prebuilt"` consumption — the bundled CUDA 13 runtime is upstream's redistribution act (§2 G5 scope note); a review is required only if the assets are mirrored or re-hosted; ③ the **G2 decision** — `.ignis`/`.ninfer` catalog artifacts are not GGUF/safetensors, so a recipe-schema amendment (1B, owner-only) plus new pull support would be needed | WATCH — first candidate if G2 is ever revisited |
| **seppia** | (b) — the package shape matches `prebuilt-upstream` and already passes the gate (§3.8) | A `mode = "prebuilt"` recipe (upstream URL + SHA-256 pin) plus two small downstream updates for the `bin/<exe>` + sibling `lib/` shape: `build/drivers/prebuilt.sh:419–420` (today requires the executable at the package root's top level) and `internal/engines/installer/nixos_compat.go:392` (`scanPackageELFs` walks `filepath.Dir(execPath)` and would miss sibling `../lib/*.so` on NixOS) | PASS all gates — awaiting owner go-ahead |

### 8.4 The honest bottom line on "fully bundled = valid engine"

Packaging self-containment is **necessary but not sufficient**. Ranked by
packaging quality alone: **seppia ≈ Strata engine ≈ Ignis > capy-flash >
Basalt > (source-only engines)**. But the best-packaged candidates mostly
fail for different reasons: Strata's package is fully bundled yet its
*engine* is not a server (the server is a separate Python package);
Ignis's package *is* a server, fully bundled, driver-only, and runs on
this host's RTX 3090 — it is blocked solely by the model-format gate
(proprietary artifacts) and the not-yet-run ELF audit. Seppia is the
exception that passes everything: single binary + sibling `lib/` bundle,
fully bundled, driver-only, G1–G6 all pass (§3.8). Basalt is the only
CUDA candidate whose package is genuinely **not** runnable from the
download alone (host cuBLAS + install-time Python). No packaging
improvement upstream would change any G1–G6 verdict except for Ignis,
where packaging is already the passing part.

## 9. Options analysis (owner follow-up, 2026-12-22): "check for uv before installing Basalt" and "make Strata work"

Two owner questions were evaluated against measured facts and the frozen
contracts.

### 9.1 Option A — Basalt with an llm-manager-side `uv` check: **does not change the verdict**

A `uv` availability check is trivially implementable (probe `uv --version`
before `llmmgr engine install-prebuilt`, or vendor the static `uv` binary).
It would solve exactly **one sub-item** of one gate — install-time Python
provisioning (G3). Everything else Basalt fails independently, two of them
by **measurement** on the v0.10.0 linux-x64 asset (archive SHA-256
`9770620d…` verified; `readelf` on `bin/basalt`, 254 MB):

| # | Failure | Evidence | Fixable by a uv check? |
| --- | --- | --- | --- |
| 1 | **G6 hardware: Blackwell-only.** Basalt cannot run on this host's RTX 3090 (sm_86) at all | Basalt's own doctor check line in-binary: "checks what serving needs, one line each: the NVIDIA driver (CUDA 13), **a Blackwell GPU**, cuBLAS, …"; docs: sm_120/sm_121 only | **No — hardware** |
| 2 | **G4 glibc floor 2.38 > 2.35 limit** | Measured: max `GLIBC_2.38` in `bin/basalt` version requirements | No |
| 3 | **G4 host cuBLAS dependency.** cuBLAS/cuBLASLt are dlopen'd from the host; release archives ship without RUNPATH and bundle no CUDA `.so`s | Measured: zero `libcublas`/`libcudart` matches in the 287-entry archive listing; `DT_NEEDED` = base libs only; in-binary strings "cannot open cuBLAS for the prompt path", `cublasCreate_v2`; [docs/building.md](https://github.com/jesdga95/basalt/blob/main/docs/building.md) documents the dlopen table | No |
| 4 | **G1/G3 serving shape.** `basalt serve` runs a Python server (uv `.venv`, CPython fetched at install time) that spawns `basalt --serve` as a stdin/stdout token worker | [docs/install.md](https://github.com/jesdga95/basalt/blob/main/docs/install.md) step 1–2; archive listing (no uv, no Python, no `.venv`) | The uv check addresses only the install step; the Python serving plane and worker shape remain |
| 5 | **G2 model format.** `.basalt` packs, not GGUF/safetensors | [docs/models](https://github.com/jesdga95/basalt/blob/main/docs/models/index.md); README quick start | No |

**Conclusion:** the uv check is necessary-but-nowhere-near-sufficient. Basalt
fails five gates, one of them (G6) unfixable in software on this host. Even
on a Blackwell host it would require the *same* frozen-contract amendments as
Strata (process-tree engine shape + Python exception + pack format) with
strictly worse packaging: a network-fetched interpreter (uv downloads CPython
at install time — not digest-pinnable by llm-manager), a host cuBLAS
dependency, and a glibc 2.38 floor. **Do not build the check; REJECT stands.**

### 9.2 Option B — Strata: mechanically closer than the 2026-12-18 audit headline suggested

New evidence gathered 2026-12-22 (primary sources):

1. **The Python server has a designed orchestrator interface.**
   [`terminal/serve/server.py`](https://github.com/Niko1221/Strata/blob/main/terminal/serve/server.py)
   (11,731 lines at main) exposes exactly the knobs a supervisor needs:
   - `--host` / `--port` (arbitrary bind — llm-manager's ephemeral loopback
     ports work; default port 8095);
   - `--config` JSON (`exe`, `args`, `cwd`, `tokenizer`, `model_name`,
     `mmproj`, `model`, `user_args`, …) — the server spawns the engine itself:
     `popen([exe, "--serve", *args])` over a stdin/stdout line protocol
     (`GEN <max_new> <ids>` → `T <id>` lines);
   - `--ready-file` — writes a JSON instance record "once the API is bound and
     model state is known" (a readiness signal for the launcher);
   - `--owner-fd` + `STRATA_OWNER_ATTEST_KEY` — an **owned-server mode**:
     parent-death detection over an inherited fd plus a launch attestation
     (`serve/owner_guard`, `serve/launch_identity`). Upstream has already
     designed for being driven by an external supervisor;
   - `--shutdown-timeout` (graceful drain 0–300 s), `--lazy` (start API
     unloaded), `--api-key`, `--idle-unload`, `--replicas`;
   - endpoints: `/health` (+ `/api/health`), `/v1/models`, `/models`,
     `/props`, `/slots`, `/metrics`, `/mcp`, OpenAI + Anthropic + Responses —
     the frozen adapter's `HealthCheck`/router surface.
2. **`strata launch` is a headless-capable orchestrator CLI**: `--yes
   --no-tui` ("download, serve, print the address, return"), `--plan`,
   `--status`, `--stop`, `--show-key`, `--port`, `--access local|lan|…`,
   `--api-key`, `--output json`, `--model-path` (use existing GGUF/`.strata`
   files in place), and it fetches the engine "from the same release, checks
   its signature and test-starts it before using it"
   ([docs/TERMINAL_LAUNCH.md](https://github.com/Niko1221/Strata/blob/main/docs/TERMINAL_LAUNCH.md)).
3. **The packaging is the best of any candidate** (audit §4): engine tarball
   fully bundled (libcudart/libcublas/libcublasLt in-archive, `RUNPATH
   $ORIGIN`), `verify-elf` PASS, max GLIBC 2.34, driver-only host dependency,
   sm_60–sm_120 **including this host's sm_86**, MIT, ed25519-signed
   `engine-component.json`, official `SHA256SUMS.txt`. The control bundle is
   self-contained (bundled CPython 3.12.15, SHA-pinned in `BUNDLE.json`).
   No `uv`, no host Python, no host CUDA toolkit anywhere in the chain.

**What integration would still require — every item an owner-approved,
frozen-contract change (per AGENTGUIDE.md, discuss in an issue/PR first):**

1. **Runtime-adapter contract (1B) amendment** — a launcher/process-tree
   engine shape: the adapter's `BuildCmd` targets the bundle's root process
   (bundled CPython running `server.py`, or the `strata` CLI), the supervisor
   owns the tree (verify/require tree-wide kill on `Stop` — the engine worker
   is a grandchild), `HealthCheck` probes the server's `/health`,
   `ParseError` tails both processes' stderr. Alternatively a formal
   `ProcessGroup` CmdSpec.
2. **ARCHITECTURE §5 amendment** — an exception for a *vendored, digest-pinned
   runtime*: the bundle's CPython is SHA-256-pinned in `BUNDLE.json`, the
   archive is SHA-256-verified, the engine manifest is ed25519-signed. This is
   a materially different risk class from "requires system Python"; the owner
   decides whether "never Python/PyTorch" yields to it.
3. **Model format (frozen 1A + recipe schema)** — a new `strata-pack` format
   (pack directory with `experts.bin` etc.). Acquisition options: Strata's
   `setup.py` in control mode (`--output jsonl`, SHA-256-pinned HF downloads,
   `--gguf-dir` for pre-downloaded files) or `strata launch --model-path`
   in-place ingestion. **This is the biggest work chunk**: the served artifact
   is a pack, not the verified GGUF file set, so store/pull/catalog/residency
   all grow a new format path.
4. **Resolver/hwdetect mapping** — Strata ships per-card engine variants
   (cuda12/cuda13, hip-\*, sycl, metal); llm-manager's v1 backend enum
   (`cpu|cuda|vulkan`) admits the CUDA variants only. The audit already
   recommended against a `sycl` backend (§6: `libOpenCL.so.1` fails the
   allowlist, GPLv3 libhwloc, Intel proprietary binaries).
5. **Licensing (0F)** — the engine tarball bundles the CUDA 12.9 runtime,
   but under direct `mode = "prebuilt"` consumption that is upstream's own
   redistribution act (§2 G5 scope rule); the 0F HOLD governing
   `llama.cpp/cuda12` binds llm-manager-built artifacts and would only
   re-engage if llm-manager mirrored or re-hosted the bundle. Code
   license MIT — fine.
6. **Audit cadence** — three Strata releases in three days (engine
   0.1.84→0.1.89); every pin needs digest re-verification and a re-audit.
   Their signed manifests and `SHA256SUMS.txt` support that, but the churn is
   real.

**Effort/risk:** comparable to or larger than the mistral.rs (3B)
integration — a contract amendment, a new adapter, a new model format with
pull/store changes, and a licensing review. It hinges on exactly one owner
decision: **does the "never Python" serving-plane policy yield to a vendored,
digest-pinned runtime?** If yes, Strata becomes a second host-capable option
on this host's RTX 3090 (sm_86) alongside seppia (§3.8), which already passes
G1–G6 without any contract amendment. If no, seppia and the llama.cpp path
(`mode = "build"` plus its active `mode = "prebuilt"` recipes) remain the
integrable options.

### 9.3 Option C — pull the C++ workers (`strata --serve` / `basalt --serve`) out and drive them directly: **possible, but the most expensive path**

The workers are extractable and (for Strata) self-contained: the engine
tarball passes `verify-elf` and runs on this host's RTX 3090. The line
protocol is minimal — a resident process reading `GEN <max_new> <ids>` and
streaming `T <id>` lines over stdin/stdout (plus `GENI` vision-embedding
input and `ERR` lines). But the Python plane is not incidental decoration;
it **is** the serving layer, and pulling the worker relocates that burden
into llm-manager:

1. **The workers have no tokenizer.** Measured: `strata` with no arguments
   prints "this build has no tokenizer" (audit §5.1); Basalt: "the server
   reads the tokenizer from its sections" (`docs/running.md`). Driving the
   worker directly means implementing in Go, per model family: tokenization,
   jinja2 chat-template dialects, tool-call parsing, thinking/reasoning
   channels, `fit-max-tokens` semantics, vision-sidecar orchestration
   (`strata-vision` / `basalt-vision`) and the full OpenAI + Anthropic +
   Responses surface — effectively porting Strata's 11,731-line
   `terminal/serve/server.py` (and Basalt's comparable `serve/` tree) and
   tracking upstream churn (three releases in three days) for behavioral
   parity with Claude Code / Codex / OpenCode client quirks.
2. **G2 is unchanged.** The workers consume Strata packs / `.basalt` files,
   never GGUF; the model-format work (§9.2 item 3) remains in full.
3. **The contract surgery is larger, not smaller.** The frozen adapter
   interface assumes an HTTP-serving engine (`HealthCheck` on endpoints,
   `ParseError` from stderr). A stdin/stdout-worker adapter amends the
   contract *and* turns the manager's router into the serving plane — new
   Go components with no frozen spec (a 1B change spanning adapters and
   router internals).
4. **The protocol is an internal API.** The line protocol is the interface
   between Strata's/Basalt's own two components (the audit discovered it by
   probing `--serve`); it is not a documented public API, and upstream can
   change it without notice.

**Comparison:** Option C yields zero Python at runtime (the spirit of §5 is
preserved) at the cost of building and maintaining a second llama-server in
Go against an undocumented internal protocol. Option B (§9.2) keeps the
battle-tested serving plane as a digest-pinned vendored component and asks
llm-manager only to supervise it. For Basalt, Option C is moot on this host
(Blackwell-only, glibc 2.38, host cuBLAS — §9.1). Option C is worth
revisiting **only** if the owner categorically rejects any Python at runtime
*and* accepts maintaining a Go serving plane.

### 9.4 Recommendation

- **Basalt:** do not build a uv check — it fixes 1 sub-item of a 5-gate
  failure, including an unfixable hardware gate. REJECT stands.
- **Worker-only (Option C, §9.3):** not recommended — it trades the Python
  question for a ~11k-line Go serving-plane port coupled to an undocumented
  internal protocol. Revisit only if any-Python-at-runtime is categorically
  rejected.
- **Strata:** HOLD stands as the recorded state, but the option above is now
  concrete enough to draft as an issue/PR discussion (contract amendment +
  `strata-pack` format sketch) if the owner wants to pursue it. No code,
  recipe or registry change happens before owner approval of the frozen-doc
  amendments.
- **seppia (§3.8):** PASS all gates (G1–G6) — the strongest candidate
  found and the first integrate-eligible engine: single-binary
  OpenAI/Anthropic HTTP server consuming standard Qwen4 GGUF, zero Python,
  RTX 3090 sm_86 supported and benchmarked; G4 as of the owner-approved
  2026-12-22 gate amendment
  (containment-checked `.`/`..` RUNPATH; seppia v0.8.2 re-verified **PASS**
  on the real binary; branch `feat/seppia-and-runpath-gate`), and G5 as
  well after the owner's scope correction (2026-12-22: `mode = "prebuilt"`
  downloads directly from upstream rather than redistributing —
  ARCHITECTURE.md §4 — so BSL 1.1 and the upstream-bundled CUDA EULA
  `.so`s are the licensor's redistribution questions, not llm-manager's).
  **Seppia now passes all six gates** and is the first integrate-eligible
  candidate. Frozen-doc wording drift (ARCHITECTURE.md §5, AGENTGUIDE.md
  §2) resolved by the owner-approved amendment (commit 2f41cb9). No
  recipe/registry change today; a `mode = "prebuilt"` recipe awaits an
  owner go-ahead (plus the two small downstream updates for the
  `bin/<exe>` + sibling `lib/` shape noted in §3.8).

## 10. Sources

Repo-internal (frozen):
- [AGENTGUIDE.md](../../AGENTGUIDE.md) — honesty gate, workflow rules
- [ARCHITECTURE.md](../../ARCHITECTURE.md) §5/§7 — linkage policy, "never Python/PyTorch" for serving
- [runtime-adapter.md](../contracts/runtime-adapter.md) §7 — HealthCheck surface
- [recipe-schema.md](../contracts/recipe-schema.md) — `formats = ["gguf"]`
- [strata-prebuilt-proof.md](strata-prebuilt-proof.md) — v0.2.34 audit, gates, HOLD verdict
- [upstream-prebuilt-audit.md](upstream-prebuilt-audit.md) — ELF/linkage matrix for the GGUF-native family (pre-Option-1 `fully-static` / `driver-dependent` classes)
- [option1-prebuilt-upstream-proof.md](option1-prebuilt-upstream-proof.md) — `prebuilt-upstream` class proof; supersedes the audit's BLOCKED verdicts for the llama.cpp / mistral.rs prebuilt assets
- [redistribution-review.md](../licensing/redistribution-review.md) — CUDA 12 redistribution HOLD

Upstream (fetched 2026-12-22):
- Strata: [releases API](https://api.github.com/repos/Niko1221/Strata/releases) (v0.2.33–v0.2.37 notes, asset lists, digests), [terminal/serve/server.py @ main](https://github.com/Niko1221/Strata/blob/main/terminal/serve/server.py) (fetched 2026-12-22: 11,731 lines; `--host`/`--port`, `--config`, `--ready-file`, `--owner-fd` + `STRATA_OWNER_ATTEST_KEY`, `--shutdown-timeout`, engine `popen([exe, "--serve", …])` spawn, `/health` surface), [docs/TERMINAL_LAUNCH.md](https://github.com/Niko1221/Strata/blob/main/docs/TERMINAL_LAUNCH.md) (headless `strata launch`, `--plan`/`--status`/`--stop`/`--output json`, signature-checked engine fetch)
- Basalt: [serve/server.py @ main](https://github.com/jesdga95/basalt/blob/main/serve/server.py), [compare v0.10.0...main](https://github.com/jesdga95/basalt/compare/v0.10.0...main) (+501 commits), [docs/architecture/serving.md](https://github.com/jesdga95/basalt/blob/main/docs/architecture/serving.md), [docs/building.md](https://github.com/jesdga95/basalt/blob/main/docs/building.md) (static CUDA runtime; cuBLAS dlopen table; uv `.venv`), [docs/install.md](https://github.com/jesdga95/basalt/blob/main/docs/install.md) (uv install step, `uv sync`, `uv tool run … hf download`), **measured 2026-12-22**: v0.10.0 linux-x64 archive listing (SHA-256 `9770620d…` verified, 287 entries, no uv/Python/.venv/CUDA-`.so`), `readelf -V`/`-d` + `strings` on `bin/basalt` (max GLIBC 2.38; DT_NEEDED base libs only; cuBLAS dlopen strings)
- NInfer: [README @ master](https://raw.githubusercontent.com/Neroued/ninfer/master/README.md), [releases API → `[]`](https://api.github.com/repos/Neroued/ninfer/releases)
- Infernix: [README @ main](https://raw.githubusercontent.com/Wallawalla47/Infernix/main/README.md), [repo API](https://api.github.com/repos/Wallawalla47/Infernix) (Apache-2.0, activity)
- capy-flash: [README @ main](https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/README.md), [NOTICE](https://github.com/ValerioDolci/capy-flash/blob/main/NOTICE), [releases API](https://api.github.com/repos/ValerioDolci/capy-flash/releases) (v0.18.1–v0.19.1, asset names/digests)
- Ignis: [README](https://github.com/gpillon/ignis), [releases API](https://api.github.com/repos/gpillon/ignis/releases) (v0.12.1 assets)
- ninfer-ext: [README @ master](https://github.com/giveen/ninfer-ext) (retirement notice), [tools/README](https://github.com/giveen/ninfer-ext/blob/master/tools/README.md), [apps/CMakeLists.txt](https://github.com/giveen/ninfer-ext/blob/master/apps/CMakeLists.txt), [releases API → `[]`](https://api.github.com/repos/giveen/ninfer-ext/releases)
- seppia: [README @ main](https://github.com/sfumato-ai/seppia) (beta notice, model families, GPU support), [LICENSE @ main](https://github.com/sfumato-ai/seppia/blob/main/LICENSE) (BSL 1.1 full text; Change Date 2030-12-07 → Apache-2.0), [ENTERPRISE.md](https://github.com/sfumato-ai/seppia/blob/main/ENTERPRISE.md) (commercial-license tiers), [THIRD_PARTY_NOTICES.txt @ main](https://github.com/sfumato-ai/seppia/blob/main/THIRD_PARTY_NOTICES.txt) (bundled `libcudart.so.12`/`libcublasLt.so.12` under NVIDIA CUDA Toolkit EULA), [src/serve/http.cpp @ main](https://github.com/sfumato-ai/seppia/blob/main/src/serve/http.cpp) (route table: `/health`, `/readyz`, `/livez`, `/v1/*`, `/admin/*`), [docs/CLI.md](https://github.com/sfumato-ai/seppia/blob/main/docs/CLI.md) (`--profile 3090` detection), issues [#101](https://github.com/sfumato-ai/seppia/issues/101) (thinking-loop bug), [#198](https://github.com/sfumato-ai/seppia/issues/198) (Inkling-2 GGUF name table), [#303](https://github.com/sfumato-ai/seppia/issues/303) (RTX 3090 benchmark); **measured 2026-12-22**: v0.8.2 `seppia-linux-x86_64-cu128.tar.gz` downloaded (SHA-256 `e5bb9c3a…` matches release `SHA256SUMS.txt`), extracted (5 files), `readelf -d`/`-V`/`-l` (RUNPATH `$ORIGIN/../lib:$ORIGIN`; DT_NEEDED minimal; GLIBC exe 2.35 / cublasLt 2.27 / cudart 2.17), repo `verify-elf --class prebuilt-upstream --backend cuda --glibc-max 2.35` → initial FAIL under the pre-amendment gate (RUNPATH `..` + unresolvable bundled libs), then **PASS** after the owner-approved 2026-12-22 containment amendment (max required GLIBC 2.35 ≤ 2.35, exit 0); host driver 620.85.02 (`nvidia-smi`, read-only)

**Hygiene:** this research ran no upstream binaries and never touched the
GPU; seppia's archive was downloaded, extracted and statically inspected
(`readelf`, `verify-elf`) but never executed. All other claims come from
release metadata, READMEs, source files and the repo's own frozen evidence
documents. The initial research pass produced this report and modified
nothing else; the subsequent owner-approved work on branch
`feat/seppia-and-runpath-gate` updated `nix/scripts/verify-elf.sh` and
`nix/verify-elf.nix` (gate amendment 6257dc3 + the follow-up
symlink-escape tightening), `ARCHITECTURE.md`, `AGENTGUIDE.md` and
`flake.nix` (frozen-doc wording amendment 2f41cb9 + digest pins),
`README.md` and `docs/licensing/redistribution-review.md` (0F scope
clarification ea4b87c) — no recipes, registry entries or Go engine code.