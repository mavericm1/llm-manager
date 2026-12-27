# Quickstart — turnkey local guide

For a first run with an installed binary, use the [short walkthrough](../README.md#run-a-model). This guide also covers building engines from source. Project overview: [`../README.md`](../README.md);
design: [`../ARCHITECTURE.md`](../ARCHITECTURE.md) (frozen); contributor
onboarding: [`../AGENTGUIDE.md`](../AGENTGUIDE.md) (frozen).

> **Using an AI agent?** Choose the [operating guide](../skills/llm-manager/SKILL.md),
> [cluster setup and diagnostics](../skills/llm-manager-cluster/SKILL.md),
> [external engine setup](../skills/llm-manager-external/SKILL.md) or
> [model tuning](../skills/llm-manager-tune/SKILL.md). See the
> [skills directory](../skills/README.md) for discovery and installation.

**Prerequisites**

- Linux (`x86_64` or `aarch64`) or Apple Silicon macOS (`darwin/aarch64`) with [Nix](https://nixos.org) (flakes enabled), or a prebuilt release binary from [`scripts/install.sh`](../scripts/install.sh).
- Docker — only for containerized `driver-dependent` GPU source builds (`cuda12`/`vulkan`/`rocm` in step 2).
- Host GPU driver/runtime — only to *run* GPU engines (NVIDIA driver for CUDA, Vulkan ICD/loader, Intel Level Zero + oneAPI for SYCL, AMD `/dev/kfd` + ROCm/HIP for ROCm, or Apple Silicon Metal on macOS).

Throughout this guide, `./result/bin/llmmgr` is the freshly built binary;
`nix run .#llmmgr -- <args>` is an equivalent drop-in.

## 1. Build `llmmgr`

```sh
nix build .#llmmgr
./result/bin/llmmgr --version
./result/bin/llmmgr --help
```

The result is a **fully static** ELF (zero `DT_NEEDED`, no `PT_INTERP`,
`CGO_ENABLED=0`), enforced by the `verify-elf` gate inside the Nix build. It
runs on any x86_64 Linux host — see step 8.

Verify the whole repository (docs guard, frozen-doc SHA-256, shellcheck,
contract tests, Go vet/test, static-binary gate):

```sh
nix flake check
```

## 2. Build & ingest local engines

Engine builds go through the single entrypoint `scripts/build-engine.sh`
(Recipe Schema v1, frozen contract:
[`contracts/recipe-schema.md`](contracts/recipe-schema.md) §10). Enter the
dev shell first — CPU builds re-enter the hermetic `nix develop .#static-cpu`
musl shell automatically when needed:

```sh
nix develop
```

### Zero compilation: install an official upstream prebuilt engine (recommended)

The fastest path needs **no toolchain and no compiler** — `install-prebuilt`
verifies the pinned official upstream release asset against its recorded
SHA-256, extracts it safely (in-root relative symlinks honored), applies the
NixOS interpreter/RPATH compatibility patch on stub-ld hosts, and commits the
install with origin `prebuilt-upstream`. (Even faster: on a cold host
`llmmgr run` auto-installs the matching prebuilt recipe with one command —
see step 4.)

The recipe catalog is **embedded in the `llmmgr` binary**, so the short-name
form works from any working directory with zero repository checkout. Start by
seeing what fits THIS machine:

```sh
./result/bin/llmmgr engine recipes               # catalog + HOST COMPAT verdict per recipe
./result/bin/llmmgr engine install-prebuilt llama.cpp/prebuilt-cpu --activate
./result/bin/llmmgr engine install-prebuilt mistral.rs/prebuilt-cpu --activate
```

`engine recipes` probes OS/arch, CPU features, glibc, NVIDIA CUDA driver/SM
coverage, Vulkan, Intel SYCL/Level Zero, AMD ROCm/HIP, and Apple Metal, prints
`yes` / `no: <reason>` per recipe, and syncs the catalog into
`knownRecipes.json` (opt out with `--no-sync`; `--mode prebuilt|build`,
`--recipes-dir <dir>` and `--json` are available). A `mode = "build"` short
name (e.g. `ik_llama.cpp/cpu-avx2`) is refused with a pointer to
`llmmgr engine build`.

The historical `<recipe.toml>` file form keeps working verbatim (offline /
deterministic installs point `--asset` at the exact release tarball you
already have — it must hash to the recipe's pinned sha256):

```sh
# CPU (any x86_64 Linux, glibc >= 2.35):
./result/bin/llmmgr engine install-prebuilt recipes/llama.cpp-prebuilt/prebuilt-cpu.toml --activate

# Offline install with the pinned archive already in the current directory:
recipe=recipes/llama.cpp-prebuilt/prebuilt-cpu.toml
archive=$(python3 -c 'import sys, tomllib
with open(sys.argv[1], "rb") as f:
    print(tomllib.load(f)["prebuilt"]["urls"][0].rsplit("/", 1)[-1])' "$recipe")
./result/bin/llmmgr engine install-prebuilt "$recipe" --asset "./$archive" --activate

# GPU variants (need the host NVIDIA driver; no CUDA toolkit):
./result/bin/llmmgr engine install-prebuilt recipes/llama.cpp-prebuilt/prebuilt-cuda12.toml --activate
#   the split cudart companion is fetched/pinned by the recipe; pass a local
#   copy with a repeatable --companion <file> for an offline install.
./result/bin/llmmgr engine install-prebuilt mistral.rs/prebuilt-cuda128-sm86 --activate
# llamAmpere (llama.cpp fork specialized for RTX 30-series / Ampere SM 86;
# CUDA 12.4 runtime bundled in the main archive — no companion):
./result/bin/llmmgr engine install-prebuilt recipes/llamAmpere/prebuilt-cuda12-sm86.toml --activate
```

Useful flags: `--activate` (promote to the family's active pointer), `--force`
(activate even when pinned to another digest), `--asset` / `--companion`
(offline local files), `--no-nixos-patch` (skip the compatibility patch),
`--json`. Provenance (recipe SHA-256, upstream pins, companion digests, the
NixOS patch record) lands in `prebuilt-recipe.json` / `nixos-compat.json`
inside the immutable install. See the [prebuilt package checks](evidence/engine-qualification.md#prebuilt-packages)
for results on NixOS and Ubuntu.

### CPU engines (fully static, hermetic musl builds)

```sh
# llama.cpp cpu-avx2 (pinned upstream b13449)
scripts/build-engine.sh recipes/llama.cpp/cpu-avx2.toml --out-dir build/out
./result/bin/llmmgr engine build \
  --staged-dir build/out/llama.cpp/cpu-avx2/b13449-r1 --activate

# ik_llama.cpp cpu-avx2 (pinned upstream main-d3d432da)
scripts/build-engine.sh recipes/ik_llama.cpp/cpu-avx2.toml --out-dir build/out
./result/bin/llmmgr engine build \
  --staged-dir build/out/ik_llama.cpp/cpu-avx2/main-d3d432da-r1 --activate
```

`engine build --staged-dir` verifies and ingests the staged package as a
`local-build` (origin recorded, distinct from signed registry releases);
`--activate` promotes it to its family's active pointer. Check with:

```sh
./result/bin/llmmgr engine list
```

### GPU engine: `llama.cpp/cuda12` (driver-dependent, needs Docker)

The portable CUDA build compiles **network-free** inside the pinned
CUDA 12.8.1 / Ubuntu 22.04 builder container
([`../build/toolchains/`](../build/toolchains/README.md)). The shipped recipe
pins the builder image by its own digest; if you do not have that exact image
locally, follow the digest-pinning workflow in
[`../build/toolchains/README.md`](../build/toolchains/README.md) to build and
pin your own, then point `build.image` in the recipe at it.

```sh
# One-time: build the pinned toolchain image (see toolchains README for the
# digest-pinning workflow the recipe expects).
docker build \
  -f build/toolchains/cuda12-ubuntu2204.Dockerfile \
  -t llm-manager-cuda12-builder:local build/toolchains/

# The build takes ~17 min on 16 cores (0E evidence report).
scripts/build-engine.sh recipes/llama.cpp/cuda12.toml --out-dir build/out
./result/bin/llmmgr engine build \
  --staged-dir build/out/llama.cpp/cuda12/b13449-r1 --activate
```

The output links CUDA runtime/cuBLAS/cuBLASLt **statically** and needs only
the host NVIDIA driver (`libcuda.so.1`) at runtime — no CUDA toolkit.

### Running CUDA natively on NixOS: local re-staging

The portable `cuda12` binary uses the standard `/lib64/ld-linux-x86-64.so.2`
loader, which does not exist on bare NixOS. Re-stage it locally (never
modifying the portable artifact):

```sh
nix develop   # needs patchelf, readelf, jq on PATH
scripts/stage-nixos-cuda-local.sh build/out/llama.cpp/cuda12/b13449-r1
./result/bin/llmmgr engine build \
  --staged-dir build/out/llama.cpp/cuda12-nixos-local/b13449-r1 --activate
```

The NixOS-local variant is explicitly **not** eligible for portable release
publication (recorded in its `meta.json`).

## 3. Acquire models

First discover what exists on Hugging Face — `search` lists model
repositories (GGUF by default) with downloads, likes and gating state, and
`quants` inventories the quantizations of one repository (pinned commit,
exact per-quant sizes, vision projectors) tagged with an advisory `HOST FIT`
verdict for THIS machine:

```sh
./result/bin/llmmgr search Qwen --limit 5                    # GGUF repos by downloads
./result/bin/llmmgr search qwen3 --format safetensors --sort likes
./result/bin/llmmgr quants hf:Qwen/Qwen3-8B-GGUF             # every quant + host fit
./result/bin/llmmgr quants hf:Qwen/Qwen3-8B-GGUF:Q4_K_M      # an explicit :<quant>
                                                              # still lists ALL quants
```

`quants` accepts `aliases.toml` names too, and both commands print
machine-readable output with `--json`. The `PULL / QUANTS REF` column of
`search` and the `REF` column of `quants` are the exact `hf:` references
`llmmgr pull` consumes.

From Hugging Face (gated repos need `HF_TOKEN` in the environment; it is
only ever sent to the configured trusted origin and never logged):

```sh
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx   # only for gated repos
./result/bin/llmmgr pull hf:Qwen/Qwen3-8B-GGUF:Q4_K_M
```

100% local — no network at all:

```sh
# A GGUF file (copied into the model directory; default is a managed symlink):
./result/bin/llmmgr import ./model.gguf --copy --alias mymodel

# A safetensors snapshot directory:
./result/bin/llmmgr import ./safetensors-dir --copy

./result/bin/llmmgr list
```

`--alias` is repeatable; `--quant`, `--name` and `--mmproj` (vision
projector, GGUF imports only) are available. Importing ANY shard of a
split GGUF set (`model-00001-of-00004.gguf`) automatically discovers and
imports the complete shard set. `--catalog` additionally registers the
imported set as a router-exposed entry in `downloadableModels.json`
(`llmmgr serve` can serve it immediately). Inspect what you got with
`./result/bin/llmmgr inspect mymodel`.

### Bulk local library import: `import --scan`

Point `--scan` at a directory tree (for example a Hugging Face CLI
download cache) and every importable model set is discovered and imported
in one pass — split shards are grouped, `mmproj` companions auto-paired
when unambiguous, and auxiliary files (imatrix calibration data, MTP /
draft heads, incomplete shard sets, hidden `.cache/` directories) are
reported as skipped instead of failing the scan:

```sh
# Preview what would be imported — no hashing, no store changes:
./result/bin/llmmgr import --scan ~/storage/llm/models --dry-run

# Import everything (managed symlinks by default, --copy to copy):
./result/bin/llmmgr import --scan ~/storage/llm/models

# Import AND expose everything on the router immediately:
./result/bin/llmmgr import --scan ~/storage/llm/models --catalog
```

`--dry-run` prints an `ALIAS / QUANT / SHARDS / MMPROJ / SIZE / PATH`
table plus the skipped-file summary (`--json` for machine-readable
output; progress lines always go to stderr). Already-imported sets are
skipped cleanly on re-runs (`imported X, already-present Y, failed Z`).

## 4. Run a single model (auto hardware selection)

```sh
./result/bin/llmmgr run mymodel --engine auto --explain
```

`--engine auto` lets the resolver pick among installed engines using local
hardware detection (CPU features, GPU presence/memory); `--explain` prints
the deterministic engine-selection report. Useful verified flags: `--ctx
8192`, `--threads 8`, `--gpu-layers -1` (all layers to GPU), `--backend
cuda`, `--profile fast` (step 6), `--variant cpu-avx2`, `--engine-bin
/path/to/llama-server` (bypass registry selection entirely).

For a [configured external engine](external-engines.md) named `my-llama`,
check how it will launch against a local model, then start it explicitly.
Only the first command is a dry run.

```sh
./result/bin/llmmgr engine external explain my-llama mymodel
./result/bin/llmmgr run mymodel --engine external:my-llama --explain
```

Use Ctrl+C to stop the foreground process before benchmarking or serving.
To select that same engine for a new router ID, use
`llmmgr catalog add mychat mymodel --engine-policy external:my-llama`.

### Cold start: `run` auto-installs the matching engine (one command)

On a completely cold host — no installed engine and no signed-registry
candidate — `llmmgr run` bootstraps an engine with **one command**: it selects
the best matching `mode = "prebuilt"` recipe from the catalog embedded in the
binary, verifies and installs it (the exact verified path of step 2's
`install-prebuilt`), and starts it:

```sh
./result/bin/llmmgr import testdata/models/stories260K-f32.gguf --copy --alias tiny
./result/bin/llmmgr run tiny --explain   # auto-installs e.g. llama.cpp/prebuilt-cpu
```

This is strictly the **last resort** and never overrides your trust decisions:

- a signed registry or an already-installed engine always keeps precedence;
- `llmmgr serve` resolves with `AllowAcquire=false`, so the router **never**
  downloads (unprovisioned entries answer 503);
- revocations and pins are **never** bypassed (a resolver policy rejection for
  a revoked digest or pinned variant blocks the auto-install);
- explicit `--engine` / `--variant` / `--backend` filters restrict the
  selection **strictly** (a non-matching recipe is rejected, never silently
  replaced);
- the model format must be supported by the recipe (a safetensors model skips
  GGUF-only engines), `--gpu-layers 0` restricts to CPU backends and a
  non-zero `--gpu-layers` requires a GPU (`cuda`/`vulkan`/`metal`/`sycl`/`rocm`)
  backend.

`--explain` prints the cold-start report: the hardware evidence, every
rejected recipe with its concrete reason, and the selected
`<name>/<variant> <version>`.

## 5. Multi-model OpenAI router

Register router-allowed models in the catalog (public id → reference; the
reference is an `hf:` ref, a `local:` ref, a `sha256:` set digest, or the
alias/digest of an already imported local model):

```sh
./result/bin/llmmgr catalog add qwen3-8b hf:Qwen/Qwen3-8B-GGUF:Q4_K_M
./result/bin/llmmgr catalog add local-model mymodel
./result/bin/llmmgr catalog list
```

Start a standalone router for this example, overriding any saved cluster role.

```sh
./result/bin/llmmgr serve --standalone --host 127.0.0.1 --port 8080 --max-loaded 2
```

`--max-loaded 2` enables reservation-backed multi-model residency (the
hardware is probed once at startup; default `1` keeps single-resident
scheduling). The router never downloads missing models or engines. On
standalone routers and workers, unprovisioned entries stay visible on
`GET /v1/models` and return `503` on inference. A [master or mesh node](cluster.md)
lists eligible local and worker offers. Check `llmmgr cluster status --json`
on each entry node for placement and conflicts.

LAN binding **requires** a bearer API key (bind policy is validated before
binding; the key is never printed or logged):

```sh
# Supply a private LLMMGR_API_KEY in the environment before launch.
./result/bin/llmmgr serve --standalone --host 0.0.0.0 --port 8080
```

Talk to it with any OpenAI client:

```sh
# List models:
curl -s http://127.0.0.1:8080/v1/models

# Chat completion:
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen3-8b", "messages": [{"role": "user", "content": "Hello"}]}'

# Streaming (SSE):
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen3-8b", "stream": true, "messages": [{"role": "user", "content": "Hello"}]}'

# With an API key configured, add to every request:
#   -H "Authorization: Bearer $LLMMGR_API_KEY"
```

## 6. Profiles, benchmarking & optimization

Named runtime profiles live in `~/.config/llm-manager/profiles.toml`:

```sh
./result/bin/llmmgr profile set fast --threads 8 --ctx 4096
./result/bin/llmmgr profile list
./result/bin/llmmgr profile show fast
./result/bin/llmmgr run mymodel --profile fast   # explicit flags override it
```

Benchmark a model (server-API measurements, median of N runs, persisted to
the local benchmark cache):

```sh
./result/bin/llmmgr bench mymodel
./result/bin/llmmgr bench list                 # all records (--model <substr> to filter)
```

Measure and rank engine/profile candidates for a model and save the winner
as a profile:

```sh
./result/bin/llmmgr optimize mymodel --goal balanced --save-profile balanced-fast
```

Choose `balanced` (default), `throughput`, `latency` or `memory`. Use
`--force` to remeasure cached candidates. A saved profile holds runtime
options only. Pass the winning engine separately when you run the model.
Combine `--json` and `--save-profile` to save the winner and capture the
report in one run. The confirmation goes to stderr and stdout contains the
JSON report.

The default optimizer compares installed managed engines. For an external
server that declares `chat_completions = true` and supports streaming, run
a separate comparison. Use the same prompt and generation sizes, warmup
count and runs for every engine you compare.

```sh
./result/bin/llmmgr bench mymodel --engine external:my-llama \
  --prompt-tokens 64 --gen-tokens 32 --warmup 1 --runs 3 --json
./result/bin/llmmgr optimize mymodel --engine external:my-llama --goal latency \
  --prompt-tokens 64 --gen-tokens 32 --warmup 1 --runs 3 --force --json
```

External engines support server-API measurements only. Use `--profiles`
with comma-separated profile names to test specific settings. The optimizer
skips settings the engine definition cannot express. Check stderr for
skipped named profiles and the report for failures. For a complete comparison
workflow see [the tuning skill](../skills/llm-manager-tune/SKILL.md).

## 7. Inspect state & logs

```sh
./result/bin/llmmgr ps                  # managed instances, workload, engine digest, PID, state
./result/bin/llmmgr logs                # engine logs, including the last failed start
./result/bin/llmmgr list                # local model sets
./result/bin/llmmgr inspect mymodel     # members, hashes, metadata, aliases
```

All (`ps`, `list`, `inspect`, `bench list`, `catalog list`, `engine list`,
`profile list`, `search`, `quants`) accept `--json`. `llmmgr logs --tail <bytes>` bounds the log
output (default 65536).

The complete local state is **five schema-versioned JSON files** (each
carrying `"schema": 1`) under `~/.local/state/llm-manager/` (honoring
`XDG_STATE_HOME`), written atomically under per-file `flock` — no embedded
database:

```text
~/.local/state/llm-manager/knownRecipes.json        # engine build recipes, source pins
~/.local/state/llm-manager/downloadableModels.json  # router-allowed model catalog
~/.local/state/llm-manager/modelInventory.json      # local model file sets + metadata
~/.local/state/llm-manager/engineList.json          # verified registry engines
~/.local/state/llm-manager/engineInventory.json     # installed engines, pointers, leases
~/.local/state/llm-manager/locks/                   # flock files
~/.local/state/llm-manager/logs/                    # engine logs
```

Config lives in `~/.config/llm-manager/` (`config.toml`, `aliases.toml`,
`profiles.toml`); models and engines in `~/.local/share/llm-manager/`;
downloads and registry index caches in `~/.cache/llm-manager/`.

## 8. Running on another Linux distro host

**`llmmgr` itself** — copy the single static binary anywhere; no Nix, no
toolchain, no dependencies. The recipe catalog is **embedded in the
binary**, so on the target you get the full zero-checkout UX immediately:

```sh
scp ./result/bin/llmmgr user@target:/usr/local/bin/
ssh user@target 'llmmgr --version'
ssh user@target 'llmmgr engine recipes'                              # host-compatibility verdicts
ssh user@target 'llmmgr engine install-prebuilt llama.cpp/prebuilt-cpu --activate'
```

**Engines:**

- `fully-static` CPU engines (llama.cpp `cpu-generic`/`cpu-avx2`,
  ik_llama.cpp `cpu-avx2`, mistral.rs `cpu-generic`) are static musl ELFs —
  they run on **any** x86_64 Linux distro as-is.
- `prebuilt-upstream` engines are the official upstream release binaries:
  for example, `llama.cpp/prebuilt-cpu` and `mistral.rs/prebuilt-cpu`/`prebuilt-cuda128-*`
  require glibc ≥ 2.35 (Ubuntu 22.04-class), while `llama.cpp/prebuilt-cuda12`,
  `prebuilt-cuda13`, and `stable-diffusion.cpp/prebuilt-*` require glibc ≥ 2.38
  (Ubuntu 24.04-class), and SYCL/ROCm builds require glibc ≥ 2.39 — check
  `llmmgr engine recipes --no-sync` for exact per-recipe ceilings. GPU variants
  need only the host GPU driver/runtime (for CUDA/Vulkan, **zero CUDA toolkit
  or Vulkan SDK** on the target). On bare **NixOS** the installer's
  compatibility patch (step 2) repoints the interpreter and extends the RPATH
  automatically at install time.
- The portable `cuda12` build needs glibc ≥ 2.35 (Ubuntu 22.04-class or
  newer) and the host NVIDIA driver only — **zero CUDA toolkit** on the
  target. On bare **NixOS** targets, use the `cuda12-nixos-local` re-staged
  variant instead (step 2).
- Locally built engines: copy the staged directory
  (`build/out/<name>/<variant>/<version>-r<rev>/`) to the target and ingest
  it there with `llmmgr engine build --staged-dir <dir> --activate`.

**Air-gapped registry exchange.** `engine export` / `engine import` move
*signed registry bundles* (verified snapshot + signature + exact archives)
with zero network on the target:

```sh
# On the connected machine (registry reachable, trusted keys configured):
./result/bin/llmmgr engine export --output bundle.tar.zst

# On the air-gapped target (identical trust rules: expiry, revocations,
# rollback, integrity — no fallbacks):
./result/bin/llmmgr engine import bundle.tar.zst --activate
```

**Models:** copy the model directories under
`~/.local/share/llm-manager/models/` or re-run `llmmgr import` on the target.

---

Next: [`contracts/`](contracts/README.md) for the frozen schemas,
[`evidence/`](evidence/README.md) for the empirical build/portability proofs, and
[`../ARCHITECTURE.md`](../ARCHITECTURE.md) for the full design.
