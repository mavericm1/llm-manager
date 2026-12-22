# llm-manager (`llmmgr`)

Package manager and runtime orchestrator for LLM inference engines and models.
You choose **what** to run; the manager determines **how** to run it well —
while keeping every important decision inspectable and overridable.

Run one model from a terminal (`llmmgr run`), or start an OpenAI-compatible
multi-model router (`llmmgr serve`) and let clients select among configured
models. Both paths share the same model store, engine resolver and process
supervisor.

## Overview

- **Static Go control plane.** One `llmmgr` binary built with `CGO_ENABLED=0`
  via Nix `buildGoModule`, verified fully static (zero `DT_NEEDED`, no
  `PT_INTERP`). It owns the CLI, configuration, state stores, downloads,
  process lifecycle and HTTP routing.
- **Engines are subprocesses, never linked in.** Inference runs in compiled
  engine executables (`llama.cpp` `llama-server`, `ik_llama.cpp`,
  `mistral.rs`) serving HTTP on an ephemeral loopback port — no `dlopen`, no
  FFI. An engine crash fails its requests without taking down the router.
- **Model formats.** GGUF (llama.cpp, ik_llama.cpp) and safetensors + GGUF
  (mistral.rs), acquired from Hugging Face (`llmmgr pull`) or fully locally
  (`llmmgr import` of a GGUF file or safetensors snapshot dir).
- **Five JSON state files, zero embedded database.** All local state lives in
  five dedicated, schema-versioned (`"schema": 1`) JSON files under
  `~/.local/state/llm-manager/` (honoring `XDG_STATE_HOME`), written
  atomically under per-file `flock` — see
  [`docs/contracts/store-layout.md`](docs/contracts/store-layout.md).
- **Nix-first.** `flake.nix` + `flake.lock` are the authoritative build,
  verification and tooling environment: Go, CMake, Ninja, the musl static
  toolchain, binutils, zstd, minisign and all linters come from Nix.
- **Portable Linux x86_64.** CPU engines build hermetically with Nix
  `pkgsStatic` (musl) → fully static ELFs that run on **any** x86_64 Linux
  distro. Portable GPU (`cuda12`) builds compile in a pinned old-glibc
  container (Ubuntu 22.04 baseline) against the host NVIDIA driver only —
  never a `/nix/store` interpreter, RPATH or RUNPATH.

## Install

One-line installer — auto-detects your platform: **Linux x86_64**,
**Linux arm64** and **Apple Silicon macOS (darwin/arm64, native Metal
GPU)** are supported; installs to `~/.local/bin`, SHA-256 verified before
extraction:

```sh
curl -fsSL https://raw.githubusercontent.com/mavericm1/llm-manager/main/scripts/install.sh | sh
```

Direct binary download from [GitHub Releases](https://github.com/mavericm1/llm-manager/releases)
(release targets: `linux-x86_64`, `linux-arm64`, `darwin-arm64`; the Linux
binaries are fully static `llmmgr` — zero `DT_NEEDED`, no `PT_INTERP`):

```sh
curl -fsSL -O https://github.com/mavericm1/llm-manager/releases/download/v0.1/llmmgr-v0.1-linux-x86_64.tar.gz
curl -fsSL -O https://github.com/mavericm1/llm-manager/releases/download/v0.1/SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt   # verifies every asset
tar -xzf llmmgr-v0.1-linux-x86_64.tar.gz
./llmmgr --version
```

Nix (builds or runs straight from the flake — no install step):

```sh
nix run github:mavericm1/llm-manager -- --help   # run the CLI directly
nix build github:mavericm1/llm-manager#llmmgr    # → ./result/bin/llmmgr
```

Docker (multi-arch production runtime image — **linux/amd64 + linux/arm64** —
published automatically on every release; Docker pulls the image matching
your host architecture automatically):

```sh
docker pull ghcr.io/mavericm1/llm-manager:latest
LLMMGR_API_KEY=secret docker compose -f docker-compose.serve.yml up -d
curl -fsS http://127.0.0.1:8080/healthz
```

Production containers use `Dockerfile` + `docker-compose.serve.yml`
(Ubuntu 26.04 runtime, GPU passthrough, persistent `/data` volume); the
Nix dev environment uses `Dockerfile.dev` + `docker-compose.yml` (see
[Contributing](#contributing)). Full guide:
**[docs/docker.md](docs/docker.md)**.

## Quick build & verify

```sh
nix build .#llmmgr            # → ./result/bin/llmmgr (fully static, portable)
./result/bin/llmmgr --help
nix run .#llmmgr -- --help    # same binary, straight from the flake
nix flake check               # docs guard + frozen-doc SHA-256, shellcheck,
                              # contract tests, go vet/test, static-binary gate
```

## Contributing

Full guide: **[docs/contributing.md](docs/contributing.md)** — read
[`AGENTGUIDE.md`](AGENTGUIDE.md) (mandatory onboarding, frozen) first.

**Docker-first (no Nix installation required):**

```sh
docker compose run --rm dev              # interactive Nix dev shell (first run caches the Nix store)
docker compose run --rm dev go test ./...
docker compose run --rm dev nix flake check
```

**Native Nix / NixOS:**

```sh
nix develop                              # dev shell
nix build .#llmmgr && nix flake check    # build + full verification gate
```

Essential rules: `git add` new files **before** any Nix command;
`ARCHITECTURE.md` & `AGENTGUIDE.md` are frozen (discuss changes in an
issue/PR first); activate the pre-commit guard with
`git config core.hooksPath .githooks`.

## CLI (every command verified against `--help`)

| Command | Purpose |
| --- | --- |
| `llmmgr run <model-ref>` | Resolve a model, ensure an engine, run & supervise it in the foreground (`--engine auto`, `--explain`, `--ctx`, `--threads`, `--gpu-layers`, `--profile`, …) |
| `llmmgr serve` | OpenAI-compatible multi-model router (`--host`, `--port`, `--max-loaded`, `--api-key`, `--idle-ttl`, `--placement-policy`, …) |
| `llmmgr search <query>` | Search Hugging Face for model repositories (`--format gguf\|safetensors\|all`, `--limit`, `--sort downloads\|likes\|trending\|lastModified`, `--json`) |
| `llmmgr quants <hf-ref\|alias>` | Inventory a repo's GGUF quants / safetensors snapshot with advisory host-fit hints (`--json`) |
| `llmmgr pull <hf-ref>` | Download a model without starting it (`hf:<org>/<repo>:<quant>`, `HF_TOKEN` for gated repos) |
| `llmmgr import <file.gguf\|snapshot-dir>` | Register a local model by copy (`--copy`) or managed symlink; `--alias`, `--mmproj`; split GGUF shards are auto-discovered; `--catalog` also registers a router-exposed catalog entry |
| `llmmgr import --scan <dir>` | Bulk-import every GGUF / safetensors model under `<dir>` (shards grouped, `mmproj` auto-paired, auxiliary files skipped); `--dry-run` previews, `--json`, `--catalog` |
| `llmmgr list` | List local model sets (`--json`) |
| `llmmgr inspect <model-ref>` | Members, hashes, metadata, aliases of a resolved set (`--json`) |
| `llmmgr rm <model-ref>` | Remove a model set (`--yes`) |
| `llmmgr ps` | Managed instances, workload, engine digest, PID, state (`--json`) |
| `llmmgr logs` | Engine logs, including the last failed start (`--tail`) |
| `llmmgr engine …` | Engine packages: `list`, `install`, `install-prebuilt`, `recipes`, `update`, `pin`, `unpin`, `rollback`, `prune`, `build`, `export`, `import` |
| `llmmgr catalog …` | Router-allowed downloadable-model catalog: `add`, `list`, `rm` |
| `llmmgr profile …` | Named runtime profiles (`profiles.toml`): `list`, `show`, `set`, `rm` |
| `llmmgr bench …` | Benchmark a model (server API or llama-bench), `list` records, `import-community` signed bundles |
| `llmmgr optimize <model>` | Measure & rank engine/profile candidates (`--goal balanced\|throughput\|latency\|memory`, `--save-profile`) |
| `llmmgr version` | Version, commit, build date |
| `llmmgr tui` | Interactive terminal user interface: every llmmgr capability in one TUI (`--tab`, `--no-mouse`, `--registry-url`, `--channel`, `--pubkey`) |

Step-by-step walkthrough: **[docs/quickstart.md](docs/quickstart.md)**.

### Interactive TUI (`llmmgr tui`)

The whole control plane in one terminal screen — **full CLI parity**: live
router server & direct model runs, unified `ps` with PID-verified external
lease stops, Hugging Face search with an interactive quant browser
(pinned commit, advisory HOST FIT badges), engine installs/updates/builds
(embedded prebuilt recipes & signed registry), scan-imports, catalog/alias/profile CRUD, bench &
optimize with ranked reports, log tailing and a validated `config.toml`
editor. **Full mouse navigation**: clickable tabs, contextual action
buttons, table rows (double-click opens), wheel scrolling and clickable
modal buttons (`--no-mouse` for keyboard-only). Secrets stay masked and
redacted; quitting lets you **detach** and automatically **reattach** on the
next `llmmgr tui`, or cleanly stop all active sessions with zero orphan
engine processes. Guide: **[docs/tui.md](docs/tui.md)**.

## Agent Skills (AI Agents)

The **[skills/](skills/)** directory bundles an
[Agent Skills](https://agentskills.io)-standard skill that equips your AI
agent (OpenCode, Claude Code, or any agent that reads `SKILL.md`) to set
up, configure, operate and troubleshoot `llmmgr` correctly the first time:
cold-start engine installation, Hugging Face pulls and local imports,
router catalog management (`llmmgr catalog …`), runtime profiles and
aliases, `llmmgr serve` endpoints with verified curl examples, and safety
rules for the JSON state stores. Every command, flag, config key and
endpoint in the skill is verified against the source code.

Let your agent use it — no installation strictly required, just point it at
the skill file:

```text
Read skills/llm-manager/SKILL.md and follow it to set up llmmgr and serve a model.
```

Or link it into your agent's skill directory (stays in sync with the repo):

```sh
# OpenCode (global or per project):
mkdir -p ~/.config/opencode/skills
ln -sfn "$(pwd)/skills/llm-manager" ~/.config/opencode/skills/llm-manager

# Claude Code:
mkdir -p ~/.claude/skills
ln -sfn "$(pwd)/skills/llm-manager" ~/.claude/skills/llm-manager
```

Details: **[skills/README.md](skills/README.md)**.

## Engines, formats & linkage classes

| Engine / variant | Formats | Linkage class | Runtime requirement | Portability |
| --- | --- | --- | --- | --- |
| `llama.cpp/cpu-generic` | GGUF | `fully-static` (musl, Nix `pkgsStatic`) | none | any x86_64 Linux |
| `llama.cpp/cpu-avx2` | GGUF | `fully-static` (musl) | AVX2-class CPU (resolver filters on `cpu_features`) | any x86_64 Linux |
| `llama.cpp/cuda12` | GGUF | `driver-dependent` (CUDA 12.8.1 statically linked, glibc ≥ 2.35, standard loader) | NVIDIA driver (`libcuda.so.1`) — **no** CUDA toolkit | Ubuntu 22.04-class distros |
| `llama.cpp/cuda12-nixos-local` | GGUF | NixOS-local re-staging of `cuda12` (interpreter rewritten by `scripts/stage-nixos-cuda-local.sh`) | NVIDIA driver on NixOS | bare NixOS only (not a portable release) |
| `ik_llama.cpp/cpu-avx2` | GGUF | `fully-static` (musl) | AVX2-class CPU | any x86_64 Linux |
| `mistral.rs/cpu-generic` | safetensors + GGUF | `fully-static` (musl, Rust `crt-static`) | none | any x86_64 Linux |
| `llama.cpp/prebuilt-cpu` | GGUF | `prebuilt-upstream` (official b13494 release, glibc ≥ 2.35) | none | any x86_64 Linux (Ubuntu 22.04-class) |
| `llama.cpp/prebuilt-vulkan` | GGUF | `prebuilt-upstream` (official b13494 release) | Vulkan loader + driver (`libvulkan.so.1`) | any x86_64 Linux with a Vulkan ICD |
| `llama.cpp/prebuilt-cuda12` | GGUF | `prebuilt-upstream` (official b13494 release + cudart companion) | NVIDIA driver (`libcuda.so.1`) — **no** CUDA toolkit | Ubuntu 22.04-class distros |
| `llama.cpp/prebuilt-metal` | GGUF | `prebuilt-upstream` (official b13494 macOS ARM64 Mach-O bundle + `@rpath` dylibs) | Apple Silicon Metal GPU (macOS system frameworks only — no Python) | Apple Silicon macOS (`darwin/aarch64`) |
| `mistral.rs/prebuilt-cpu` | safetensors + GGUF | `prebuilt-upstream` (official v0.9.5 release, glibc ≥ 2.35) | none | any x86_64 Linux |
| `mistral.rs/prebuilt-cuda128-sm86` | safetensors + GGUF | `prebuilt-upstream` (official v0.9.5 release, CUDA 12.8 / SM 86) | NVIDIA driver (`libcuda.so.1`), SM 86 GPU | Ubuntu 22.04-class distros |
| `llamAmpere/prebuilt-cuda12-sm86` | GGUF | `prebuilt-upstream` (official llamAmpere v0.9.1.2 release, CUDA 12.4 / SM 86-only SASS, glibc ≥ 2.35) | NVIDIA driver (`libcuda.so.1`) — **no** CUDA toolkit; RTX 30-series (Ampere) GPU | Ubuntu 22.04-class distros |
| `llama.cpp/prebuilt-cpu-aarch64` | GGUF | `prebuilt-upstream` (official b13494 release, glibc ≥ 2.38) | none | any Linux ARM64 (Ubuntu 24.04-class) |
| `llama.cpp/prebuilt-vulkan-aarch64` | GGUF | `prebuilt-upstream` (official b13494 release) | Vulkan loader + driver (`libvulkan.so.1`) | Linux ARM64 with a Vulkan ICD |
| `llama.cpp/prebuilt-cuda13` | GGUF | `prebuilt-upstream` (official b13494 CUDA 13.5 release + cudart companion, glibc ≥ 2.38) | NVIDIA driver ≥ 580.65.06 (`libcuda.so.1`) — **no** CUDA toolkit | Ubuntu 24.04-class distros |
| `llama.cpp/prebuilt-cuda13-aarch64` | GGUF | `prebuilt-upstream` (official b13494 CUDA 13.5 release + cudart companion, glibc ≥ 2.38) | NVIDIA driver ≥ 580.65.06 (`libcuda.so.1`) — **no** CUDA toolkit | Ubuntu 24.04-class distros (ARM64) |
| `mistral.rs/prebuilt-metal` | safetensors + GGUF | `prebuilt-upstream` (official v0.9.5 macOS ARM64 binary) | Apple Silicon Metal GPU (macOS system frameworks only) | Apple Silicon macOS (`darwin/aarch64`) |
| `mistral.rs/prebuilt-cpu-aarch64` | safetensors + GGUF | `prebuilt-upstream` (official v0.9.5 release, glibc ≥ 2.35) | none | any Linux ARM64 |
| `mistral.rs/prebuilt-cuda128-sm80` … `sm120` | safetensors + GGUF | `prebuilt-upstream` (official v0.9.5 release, CUDA 12.8, one asset per SM: 80 / 89 / 90 / 100 / 120) | NVIDIA driver (`libcuda.so.1`), matching-generation GPU | Ubuntu 22.04-class distros |
| `mistral.rs/prebuilt-cuda129-sm121-aarch64` | safetensors + GGUF | `prebuilt-upstream` (official v0.9.5 release, CUDA 12.9 / SM 121) | NVIDIA driver (`libcuda.so.1`), SM 121 GPU (DGX Spark / GB10) | Ubuntu 22.04-class distros (ARM64) |
| `prism-llama.cpp/prebuilt-cpu` (+ `-aarch64`), `prebuilt-vulkan` (+ `-aarch64`), `prebuilt-metal` | GGUF | `prebuilt-upstream` (official prism-llama.cpp `prism-b12368-cefef7c` release; x64 glibc ≥ 2.35, ARM64/macOS glibc ≥ 2.38) | none (CPU) / Vulkan loader / Apple Silicon Metal | x86_64 + ARM64 Linux, Apple Silicon macOS |
| `llama-cpp-turboquant/prebuilt-cpu`, `prebuilt-vulkan` | GGUF | `prebuilt-upstream` (official TurboQuant `tqp-v0.4.0` release, glibc ≥ 2.35) | none (CPU) / Vulkan loader + driver | any x86_64 Linux |

Every engine is built from a pinned, commit-verified source recipe
(Recipe Schema v1, [`docs/contracts/recipe-schema.md`](docs/contracts/recipe-schema.md))
and must pass the mandatory `verify-elf` linkage gate
(`nix run .#verify-elf -- --help`) before publication. The gate enforces one
of three linkage classes — `fully-static`, `driver-dependent` and
`prebuilt-upstream` (the official-upstream-release class added by the
Option-1 amendment: a bundled `.so` tree resolved inside the immutable
package root plus an allowlisted host base).

### Prebuilt-first policy: upstream release recipes now ship

The project policy is **prebuilt-first**: when upstream ships release binaries
that pass our exact linkage/runtime gates, we verify and use them directly
(`mode = "prebuilt"`) instead of recompiling. The original empirical audit
([`docs/evidence/upstream-prebuilt-audit.md`](docs/evidence/upstream-prebuilt-audit.md))
found that **zero** upstream binaries passed the then-frozen `fully-static` /
`driver-dependent` gates, so it authored nothing. The Option-1 amendment added
the third linkage class (`prebuilt-upstream`) and its `verify-elf` class, and
**twenty-six** real upstream recipes now ship and pass it with zero
compilation:

- `llama.cpp/prebuilt-cpu`, `prebuilt-vulkan`, `prebuilt-cuda12`,
  `prebuilt-metal` (release `b13494`) plus the Tier-1 additions
  `prebuilt-cpu-aarch64`, `prebuilt-vulkan-aarch64`, `prebuilt-cuda13` and
  `prebuilt-cuda13-aarch64` (CUDA 13.5, driver floor 580.65.06);
  `mistral.rs/prebuilt-cpu`, `prebuilt-cuda128-sm86` (release `v0.9.5`)
  plus `prebuilt-metal`, `prebuilt-cpu-aarch64` and the SM fan-out
  `prebuilt-cuda128-sm80/sm89/sm90/sm100/sm120` +
  `prebuilt-cuda129-sm121-aarch64`; `llamAmpere/prebuilt-cuda12-sm86`
  (llamAmpere release `v0.9.1.2`, the RTX 30-series / Ampere SM
  86-specialized llama.cpp fork); the `prism-llama.cpp` family (CPU /
  Vulkan / Metal, x86_64 + ARM64, release `prism-b12368-cefef7c`); and
  the `llama-cpp-turboquant` family (CPU / Vulkan, release `tqp-v0.4.0`)
  — install with `llmmgr engine install-prebuilt <recipe.toml>` or
  the embedded-catalog short name `llmmgr engine install-prebuilt
  llama.cpp/prebuilt-cpu --activate` (see below).

Each is proven end-to-end (build-stage pipeline, live install + inference on
NixOS, clean Ubuntu 22.04 runtime, NixOS RPATH hardening) in
[`docs/evidence/option1-prebuilt-upstream-proof.md`](docs/evidence/option1-prebuilt-upstream-proof.md);
llamAmpere additionally carries its own audit & proof
([`docs/evidence/llamampere-prebuilt-proof.md`](docs/evidence/llamampere-prebuilt-proof.md)).
The from-source recipes remain the fallback and stay pinned (llama.cpp
`b13449`, ik_llama.cpp `main-d3d432da`, mistral.rs `v0.9.5`).
`llama.cpp/cuda12` **from-source** publication remains **HOLD** pending NVIDIA
EULA Attachment A review
([`docs/licensing/publish-status.json`](docs/licensing/publish-status.json)) —
that HOLD binds artifacts llm-manager builds and stages itself. The
`prebuilt-cuda12` recipe instead consumes the official upstream asset
directly (no re-hosting, no redistribution by llm-manager); its upstream
license and bundled CUDA libraries are the licensor's/upstream's
redistribution questions ([0F scope
clarification](docs/licensing/redistribution-review.md)).

- **Drift watch:** [`scripts/check-upstream-releases.sh`](scripts/check-upstream-releases.sh)
  compares every recipe family's pinned tag/commit (and prebuilt asset pins)
  against the latest upstream GitHub releases — `--json` for machines,
  `--exit-code` for CI/cron drift gates (0 up-to-date, 2 update available,
  1 error).
- **Automated bump:** [`scripts/update-prebuilt-recipe.sh`](scripts/update-prebuilt-recipe.sh)
  updates a `mode = "prebuilt"` family in place to the newest verified
  upstream release: it downloads and SHA-256-verifies every pinned asset
  (companions included), recomputes `executable_path`/`executable_sha256`,
  re-validates every recipe through the frozen schema validator before any
  write, and rewrites the TOML surgically (comments/formatting preserved) —
  `--dry-run` prints the exact planned diff, `--verify-elf` additionally
  gates every variant through `verify-elf` on the extracted package tree.

### Embedded recipe catalog: the zero-checkout single-binary UX

The recipe catalog is **embedded in the binary** (`//go:embed
recipes/*/*.toml`, single source of truth — zero duplicated recipe
files). The one static `llmmgr` binary therefore carries all 32 shipped
recipes and the super-clean short-name UX works from ANY working directory
on ANY Linux host with **no repository checkout at all**:

```sh
# See the whole catalog with a per-recipe verdict for THIS machine
# (OS/arch, CPU features, glibc, NVIDIA driver/SM, Vulkan):
llmmgr engine recipes
llmmgr engine recipes --mode prebuilt     # only the installable prebuilt recipes

# Install by short name — no .toml path, no network fetch of recipes:
llmmgr engine install-prebuilt llama.cpp/prebuilt-cpu --activate
llmmgr engine install-prebuilt mistral.rs/prebuilt-cpu --activate
```

`llmmgr engine recipes` probes the host and prints `RECIPE / MODE /
BACKEND / LINKAGE / VERSION / HOST COMPAT` (`yes` or `no: <concise
reason>`) so you see at a glance which recipes fit this machine; unless
`--no-sync` is given it also upserts the full catalog into
`knownRecipes.json` (`~/.local/state/llm-manager/`) so it stays populated
and inspectable. `--json` is the machine-readable surface; `--recipes-dir
<dir>` discovers a local recipe directory instead of the embedded catalog.

`llmmgr engine install-prebuilt <name>/<variant>` resolves the short name
against the embedded catalog (or `--recipes-dir`), syncs
`knownRecipes.json`, and installs through the exact same verified
prebuilt path (pinned SHA-256, safe extraction, NixOS compatibility
patch); a `mode = "build"` short name is refused with a pointer to
`llmmgr engine build`. The historical `<recipe.toml>` file form keeps
working verbatim (100% backward compatible).

### Cold-start auto-install: one command from a zero host to a running engine

`llmmgr run` (and `llmmgr bench`) bootstrap an engine with **one command** on
a completely cold host — no checkout, no registry, no manual `engine install`.
When resolution finds **no installed engine** and **no signed-registry
candidates**, the manager selects the best matching `mode = "prebuilt"` recipe
from the catalog embedded in the binary, verifies and installs it through the
exact same verified path as `llmmgr engine install-prebuilt`, and resolves the
resulting executable:

```sh
# On a fresh host: pull a model, then ONE run command auto-installs a
# matching verified prebuilt engine and starts it:
llmmgr pull hf:testorg/tiny
llmmgr run tiny             # auto-installs e.g. llama.cpp/prebuilt-cpu
llmmgr run tiny --explain   # prints the hardware evidence, every rejected
                            # recipe with its reason, and the selected recipe
```

The selection is strictly gated and never overrides your trust decisions:

- **Only `run`/`bench` acquire.** `llmmgr serve` resolves with
  `AllowAcquire=false`, so the router **never** downloads — unprovisioned
  catalog entries answer 503 instead.
- **The signed registry and installed engines keep precedence.** The embedded
  catalog is the **last resort**: a host with registry candidates or any
  installed engine never auto-installs.
- **Revocations and pins are never bypassed.** If the resolver rejected a
  candidate because its digest is revoked or its variant is pinned, the
  auto-install refuses to work around it.
- **Explicit filters restrict strictly.** `--engine`, `--variant` and
  `--backend` narrow the selection; a non-matching recipe is rejected, never
  silently replaced by a different engine.
- **The model format must be supported** by the recipe (a safetensors model
  skips GGUF-only engines), and `--gpu-layers 0` restricts selection to CPU
  backends while a non-zero `--gpu-layers` requires a GPU (cuda/vulkan)
  backend.

`--explain` prints the full cold-start report: the hardware evidence the
decision was made from, every rejected recipe with its concrete reason, and
the selected `<name>/<variant> <version>`.

## Local state & layout (XDG)

| Path (default) | Contents |
| --- | --- |
| `~/.local/state/llm-manager/knownRecipes.json` | known engine build recipes, source pins, revisions |
| `~/.local/state/llm-manager/downloadableModels.json` | router-allowed downloadable-model catalog |
| `~/.local/state/llm-manager/modelInventory.json` | local model file sets, hashes, GGUF metadata |
| `~/.local/state/llm-manager/engineList.json` | verified engines from signed registry snapshots |
| `~/.local/state/llm-manager/engineInventory.json` | installed/built engines, active & last-known-good pointers, leases |
| `~/.config/llm-manager/` | `config.toml`, `aliases.toml`, `profiles.toml` |
| `~/.local/share/llm-manager/` | `models/`, `engines/` |
| `~/.cache/llm-manager/` | `downloads/`, `indexes/` |

All XDG bases are honored (`XDG_STATE_HOME`, `XDG_CONFIG_HOME`,
`XDG_DATA_HOME`, `XDG_CACHE_HOME`). Locks live in `state/locks/`, engine logs
in `state/logs/`.

## Documentation map

- **[docs/quickstart.md](docs/quickstart.md)** — verified turnkey local guide (build → engines → models → run → serve → profiles → state → other hosts)
- **[skills/](skills/)** — Agent Skills bundle: `skills/llm-manager/SKILL.md` + verified references (CLI, config & state, router API) so AI agents can operate `llmmgr` correctly; see [skills/README.md](skills/README.md) for agent install/link instructions
- **[docs/docker.md](docs/docker.md)** — production container guide: GHCR image, volumes & persistent storage, NVIDIA/Vulkan GPU passthrough, first-run provisioning inside Docker
- **[docs/tui.md](docs/tui.md)** — interactive TUI guide: launching & flags, interface layout, tab-by-tab keybindings, CLI↔TUI parity matrix, security guarantees
- **[docs/contributing.md](docs/contributing.md)** — contributor guide: Docker/Compose dev environment (no Nix needed), native Nix workflow, repo rules, recipe workflow, PR checklist
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — the design (frozen spec; owner-approved)
- **[AGENTGUIDE.md](AGENTGUIDE.md)** — mandatory onboarding for contributors & agents (frozen)
- **Frozen contracts** — [`docs/contracts/recipe-schema.md`](docs/contracts/recipe-schema.md),
  [`docs/contracts/registry-schema.md`](docs/contracts/registry-schema.md),
  [`docs/contracts/runtime-adapter.md`](docs/contracts/runtime-adapter.md),
  [`docs/contracts/store-layout.md`](docs/contracts/store-layout.md)
- **Evidence reports** — [`docs/evidence/`](docs/evidence/): CPU build (0D),
  CUDA 12 spike (0E), CPU gates (0G), clean-host proof (0J), Phase-1
  acceptance (1O), ik_llama conformance (2E), mistral.rs audit (3B),
  Phase-3 contention (3G), local NixOS RTX 3090 proof, upstream prebuilt audit,
  Option-1 prebuilt-upstream proof, llamAmpere prebuilt proof
- **Licensing** — [`docs/licensing/redistribution-review.md`](docs/licensing/redistribution-review.md),
  [`docs/licensing/publish-status.json`](docs/licensing/publish-status.json),
  [`docs/licensing/notices/`](docs/licensing/notices/)

## Repository layout

```text
cmd/llmmgr/        CLI entrypoint & command implementations (Go, CGO_ENABLED=0)
internal/          control-plane packages (store, router, engines, modelstore, …)
build/drivers/     shared engine build drivers (cmake.sh, cargo.sh, prebuilt.sh)
build/tests/       offline driver & harness regression tests (python unittest)
build/toolchains/  pinned container definitions for GPU builds
build/release/     packaging, snapshots & clean-host proof tooling
recipes/           Recipe Schema v1 engine recipes (llama.cpp, ik_llama.cpp, mistral.rs, llamAmpere)
skills/            Agent Skills bundle (SKILL.md + verified references for AI agents)
nix/               Nix library: verify-elf, pkgsStatic toolchain, smoke checks
scripts/           build-engine.sh, stage-nixos-cuda-local.sh, packaging, signing
registry/          signed registry schema & tooling
docs/              contracts, evidence reports, licensing, quickstart
```
