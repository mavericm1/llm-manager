# Model and engine workflows

Start with the [quickstart](quickstart.md) to install the CLI and run a model. These examples use `llmmgr` from your shell. [NixOS users can use the flake wrapper](nixos.md#first-run).

## Find and import models

Search Hugging Face for a model, then use `quants` to check the available files, sizes and estimated memory fit on this machine.

```sh
llmmgr search Qwen --limit 5
llmmgr search qwen3 --format safetensors --sort likes
llmmgr quants hf:Qwen/Qwen3-8B-GGUF
```

`quants` accepts `aliases.toml` names too, and both commands print
machine-readable output with `--json`. The `PULL / QUANTS REF` column of
`search` and the `REF` column of `quants` are the exact `hf:` references
`llmmgr pull` consumes.

Set `HF_TOKEN` in your environment if a repository requires access. To download a public model, use its full reference.

```sh
llmmgr pull hf:Qwen/Qwen3-8B-GGUF:Q4_K_M
```

For local files, replace the example paths. The GGUF example creates the alias `mymodel` used below.

```sh
# A GGUF file (copied into the model directory; default is a managed symlink):
llmmgr import ./model.gguf --copy --alias mymodel

# A safetensors snapshot directory:
llmmgr import ./safetensors-dir --copy

llmmgr list
```

`--alias` is repeatable; `--quant`, `--name` and `--mmproj` (vision
projector, GGUF imports only) are available. Importing any shard of a
split GGUF set (`model-00001-of-00004.gguf`) automatically discovers and
imports the complete shard set. `--catalog` additionally registers the
imported set as a router-exposed entry in `downloadableModels.json`
(install a compatible engine before serving). Inspect what you got with
`llmmgr inspect mymodel`.

### Bulk local library import: `import --scan`

Point `--scan` at a directory tree (for example a Hugging Face CLI
download cache) and every importable model set is discovered and imported
in one pass — split shards are grouped, `mmproj` companions auto-paired
when unambiguous, and auxiliary files (imatrix calibration data, MTP /
draft heads, incomplete shard sets, hidden `.cache/` directories) are
reported as skipped instead of failing the scan:

```sh
# Preview what would be imported — no hashing, no store changes:
llmmgr import --scan ~/storage/llm/models --dry-run

# Import everything (managed symlinks by default, --copy to copy):
llmmgr import --scan ~/storage/llm/models

# Import AND expose everything on the router immediately:
llmmgr import --scan ~/storage/llm/models --catalog
```

`--dry-run` prints an `ALIAS / QUANT / SHARDS / MMPROJ / SIZE / PATH`
table plus the skipped-file summary (`--json` for machine-readable
output; progress lines always go to stderr). Already-imported sets are
skipped cleanly on re-runs (`imported X, already-present Y, failed Z`).

### Companion files and draft models

Interactive GGUF pulls let you select draft models, adapters and support files. In the terminal, enter file numbers, type `all` or press Enter to skip. In the Hub pull form, choose **Companion files**, toggle files with Space and press Ctrl+S to apply. Press Ctrl+S again in the pull form to download.

Use `llmmgr quants` to see paths and sizes. For scripts, use `--companion all` or `--no-companions`. Repeat `--companion` for individual files. A kind such as `dflash`, `mtp`, `lora`, `imatrix`, `config`, `params` or `template` selects a single match. If several files match, specify the exact path.

Replace the example repositories and paths below with a compatible model and drafter. The first command pulls a drafter alongside the model. The second shows how to fetch a drafter from a separate repository. Use the verified path printed by the pull command when launching.

```sh
llmmgr pull hf:org/model:Q4_K_M --companion dflash
llmmgr pull hf:org/drafters --companions-only --companion dflash/head.gguf
llmmgr run hf:org/model:Q4_K_M --spec-type draft-dflash2 --draft-model /absolute/path/to/head.gguf
```

Companions stay in the pinned repository directory. Models can share them, and removing the weights leaves companions in place. Downloading a file does not enable it or change the model digest.

In **Catalog** or **Run**, use the arrows on **spec-type** to choose a DFlash or MTP file in the model directory. For another repository, press Ctrl+L on **draft-model** or enter an absolute path. Check the inferred mode against the model and engine build. For embedded MTP, select `draft-mtp` and leave the path empty. Choose `none` to disable speculation. Changes apply on the next launch.

The same `--spec-type` and `--draft-model` options work with `catalog add`, `profile set` and `bench` on compatible llama.cpp builds. LoRA adapters need their own engine arguments. Imatrix files are calibration data.

## Install a prebuilt engine

Run `llmmgr engine recipes` to check compatibility. On a compatible Linux x86_64 host, choose a CPU recipe such as the following.

```sh
llmmgr engine install-prebuilt llama.cpp/prebuilt-cpu --activate
```

`engine recipes` probes OS/arch, CPU features, glibc, NVIDIA CUDA driver/SM
coverage, Vulkan, Intel SYCL/Level Zero, AMD ROCm/HIP, and Apple Metal, prints
`yes` / `no: <reason>` per recipe, and syncs the catalog into
`knownRecipes.json` (opt out with `--no-sync`; `--mode prebuilt|build`,
`--recipes-dir <dir>` and `--json` are available). A `mode = "build"` short
name (e.g. `ik_llama.cpp/cpu-avx2`) is refused with a pointer to
`llmmgr engine build`.

See the [engine matrix](engines.md), [NixOS compatibility notes](nixos.md#prebuilt-engines) or [source builds](build-engines.md).

### Install from a recipe file

For these examples, run from the repository root with an appropriate Linux host. The offline archive example needs Python 3.11 or later and a matching archive in the current directory.

```sh
# CPU (any x86_64 Linux, glibc >= 2.35):
llmmgr engine install-prebuilt recipes/llama.cpp-prebuilt/prebuilt-cpu.toml --activate

# Offline install with the pinned archive already in the current directory:
recipe=recipes/llama.cpp-prebuilt/prebuilt-cpu.toml
archive=$(python3 -c 'import sys, tomllib
with open(sys.argv[1], "rb") as f:
    print(tomllib.load(f)["prebuilt"]["urls"][0].rsplit("/", 1)[-1])' "$recipe")
llmmgr engine install-prebuilt "$recipe" --asset "./$archive" --activate

# GPU variants (need the host NVIDIA driver; no CUDA toolkit):
llmmgr engine install-prebuilt recipes/llama.cpp-prebuilt/prebuilt-cuda12.toml --activate
#   the split cudart companion is fetched/pinned by the recipe; pass a local
#   copy with a repeatable --companion <file> for an offline install.
llmmgr engine install-prebuilt mistral.rs/prebuilt-cuda128-sm86 --activate
# llamAmpere (llama.cpp fork specialized for RTX 30-series / Ampere SM 86;
# CUDA 12.4 runtime bundled in the main archive — no companion):
llmmgr engine install-prebuilt recipes/llamAmpere/prebuilt-cuda12-sm86.toml --activate
```

## Choose an engine

```sh
llmmgr run mymodel --engine auto --explain
```

`--engine auto` lets the resolver pick among installed engines using local
hardware detection (CPU features, GPU presence/memory); `--explain` prints
the deterministic engine-selection report. Useful verified flags: `--ctx
8192`, `--threads 8`, `--gpu-layers -1` (all layers to GPU), `--backend
cuda`, `--profile fast` (see [profiles](#profiles-and-benchmarks)), `--variant cpu-avx2`, `--engine-bin
/path/to/llama-server` (bypass registry selection entirely).

For a [configured external engine](external-engines.md) named `my-llama`,
check how it will launch against a local model, then start it explicitly.
Only the first command is a dry run.

```sh
llmmgr engine external explain my-llama mymodel
llmmgr run mymodel --engine external:my-llama --explain
```

Use Ctrl+C to stop the foreground process before benchmarking or serving.
To select that same engine for a new router ID, use
`llmmgr catalog add mychat mymodel --engine-policy external:my-llama`.

For a first launch, `run` can install a compatible verified prebuilt engine. See [automatic installation](engines.md#cold-start-auto-install-one-command-from-a-zero-host-to-a-running-engine) for selection rules.

## Serve more than one model

Run the Qwen and local import examples above and provision each engine before serving. Stop any foreground run first.

```sh
llmmgr catalog add qwen3-8b hf:Qwen/Qwen3-8B-GGUF:Q4_K_M
llmmgr catalog add local-model mymodel
llmmgr catalog list
```

Start a standalone router for this example, overriding any saved cluster role.

```sh
llmmgr serve --standalone --host 127.0.0.1 --port 8080 --max-loaded 2
```

`--max-loaded 2` enables reservation-backed multi-model residency (the
hardware is probed once at startup; default `1` keeps single-resident
scheduling). The router never downloads missing models or engines. On
standalone routers and workers, unprovisioned entries stay visible on
`GET /v1/models` and return `503` on inference. A [master or mesh node](cluster.md)
lists eligible local and worker offers. Check `llmmgr cluster status --json`
on each entry node for placement and conflicts.

Use the [router guide](operations.md) for authentication and network access. To test on loopback with the default configuration, open a second terminal.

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

## Profiles and benchmarks

These examples assume you have imported a chat model as `mymodel` and installed a compatible engine. Stop the foreground run with Ctrl+C before benchmarking.

Named runtime profiles live in `~/.config/llm-manager/profiles.toml`:

```sh
llmmgr profile set fast --threads 8 --ctx 4096
llmmgr profile list
llmmgr profile show fast
llmmgr run mymodel --profile fast   # explicit flags override it
```

Stop the foreground run with Ctrl+C. Benchmark the model through the server API and list the saved measurements.

```sh
llmmgr bench mymodel
llmmgr bench list                 # all records (--model <substr> to filter)
```

Measure and rank engine/profile candidates for a model and save the winner
as a profile:

```sh
llmmgr optimize mymodel --goal balanced --save-profile balanced-fast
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
llmmgr bench mymodel --engine external:my-llama \
  --prompt-tokens 64 --gen-tokens 32 --warmup 1 --runs 3 --json
llmmgr optimize mymodel --engine external:my-llama --goal latency \
  --prompt-tokens 64 --gen-tokens 32 --warmup 1 --runs 3 --force --json
```

External engines support server-API measurements only. Use `--profiles`
with comma-separated profile names to test specific settings. The optimizer
skips settings the engine definition cannot express. Check stderr for
skipped named profiles and the report for failures. For a complete comparison
workflow see [the tuning skill](../skills/llm-manager-tune/SKILL.md).

## Inspect state and logs

```sh
llmmgr ps                  # managed instances, workload, engine digest, PID, state
llmmgr logs                # engine logs, including the last failed start
llmmgr list                # local model sets
llmmgr inspect mymodel     # members, hashes, metadata, aliases
```

All (`ps`, `list`, `inspect`, `bench list`, `catalog list`, `engine list`,
`profile list`, `search`, `quants`) accept `--json`. `llmmgr logs --tail <bytes>` bounds the log
output (default 65536).

The manager stores its inventories and catalogs in five JSON files under `~/.local/state/llm-manager/` or the corresponding `XDG_STATE_HOME` directory. Each file has a schema version and a separate lock.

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

## Transfer engines between machines

Check the target with `llmmgr engine recipes --no-sync`. Install the [release](quickstart.md) for the target architecture. For a local build, copy the staged directory and import it with `llmmgr engine build --staged-dir <dir> --activate`. See [engine requirements](engines.md) for system libraries and GPU drivers.

**Air-gapped registry exchange.** `engine export` / `engine import` move
*signed registry bundles* (verified snapshot + signature + exact archives)
with zero network on the target:

```sh
# On the connected machine (registry reachable, trusted keys configured):
llmmgr engine export --output bundle.tar.zst

# On the air-gapped target (identical trust rules: expiry, revocations,
# rollback, integrity — no fallbacks):
llmmgr engine import bundle.tar.zst --activate
```

**Models:** copy the model directories under
`~/.local/share/llm-manager/models/` or re-run `llmmgr import` on the target.
