---
name: llm-manager
description: >
  Install, configure and troubleshoot llm-manager (llmmgr). Use for engine
  installation, external engine selection, model downloads and imports, runtime profiles, catalog
  management, local inference and router API discovery, including OpenAI
  Responses, Anthropic Messages, reranking, audio, Realtime, image routes
  and multi-server cluster setup, placement and troubleshooting.
---

# llm-manager (`llmmgr`) agent skill

`llmmgr` manages **engines** (llama.cpp, ik_llama.cpp, mistral.rs, vllm, …) and
**models** (GGUF, safetensors). Use `llmmgr run` for foreground inference
or serve multiple catalog entries through the router with
`llmmgr serve`. The router forwards requests to supervised engines on loopback
ports. For `run`, `bench` and the router, select managed Python vLLM explicitly
with `--engine vllm` or `--engine-policy vllm`.

Prefer `--json` where supported (see `references/cli-reference.md`). For
measured engine and settings comparisons use `llm-manager-tune` if available.
`optimize --engine auto` tries installed managed builds only. When saving a
winner with `--save-profile --json`, read the report from stdout and the
confirmation from stderr.

## Quick-start decision tree

```text
Goal?
├─ Get llmmgr onto the host
│   ├─ Linux/macOS binary  → scripts/install.sh one-liner (README "Install")
│   ├─ Nix                 → nix run github:mavericm1/llm-manager -- --help
│   └─ Docker              → docker pull ghcr.io/mavericm1/llm-manager:latest
├─ Use a custom local HTTP server
│   ├─ Inspect: `llmmgr engine external list --json`
│   └─ Preview: `llmmgr engine external explain <name> <local-ref> --json`
├─ No engine installed yet
│   ├─ `llmmgr run <model-ref>` can pull weights, install a compatible
│   │   engine and start it, even with `--explain`
│   └─ Explicit: `llmmgr engine recipes --no-sync` → `llmmgr engine install-prebuilt
│       <name>/<variant> --activate`
├─ Get a model
│   ├─ From Hugging Face: `llmmgr search <query> --json` →
│   │   `llmmgr quants <hf-ref> --json` → `llmmgr pull hf:<org>/<repo>:<quant>`
│   └─ Local files: `llmmgr import <file.gguf|snapshot-dir>` or bulk
│       `llmmgr import --scan <dir> [--dry-run] [--json]`
├─ Expose models on the router  ← the core workflow, see below
│   ├─ One-shot: `llmmgr import --scan <dir> --catalog`
│   └─ Fine-grained: `llmmgr catalog add <id> <ref> [--engine-policy … --ctx …]`
├─ Route across hosts → `llmmgr cluster status --json` on each running node
├─ Run / serve
│   ├─ Single model, foreground: `llmmgr run <ref> [--profile p] [--explain]`
│   └─ Multi-model HTTP: `llmmgr serve --standalone --host 127.0.0.1 --port 8080`
└─ Something is wrong → `llmmgr ps --json`, `llmmgr logs`, `llmmgr inspect
    <ref> --json`, router 503/404 bodies (see references/router-api.md)
```

## Core workflow: catalog → per-model settings → `llmmgr serve`

In standalone mode only entries with `router_exposed = true` appear on the router.
Provision the local model and a compatible engine first (`llmmgr list --json`,
`llmmgr engine list --json`). The router never downloads missing components.
Standalone routers and workers show unprovisioned entries as `missing`
(or `loading` with `"verifying": true` while linked files are verified,
and `failed` after a failed check) and return HTTP 503. Masters and mesh
nodes combine eligible offers and hide ambiguous remote IDs. Check
[cluster operations](references/cluster.md) for a missing
ID on a master or mesh node.

For a user-managed foreground server check `llmmgr engine external validate`
and inspect its definition with `llmmgr engine external show NAME --json`.
Use the `llm-manager-external` skill if available for setup. Select it explicitly
with `--engine external:NAME` on `run`, `bench` or `optimize`, or
`--engine-policy external:NAME` on `catalog add`. Automatic selection skips
these definitions. The router starts the configured local executable on demand.

### Step 1 — provision the model set

Hugging Face:

```sh
llmmgr search qwen3 --limit 5 --json            # find repos (canonical hf: refs)
llmmgr quants hf:Qwen/Qwen3-8B-GGUF --json      # quants + advisory HOST FIT
# For gated repos supply HF_TOKEN through the environment.
llmmgr pull hf:Qwen/Qwen3-8B-GGUF:Q4_K_M --no-companions
```

For local files choose one import method. The default creates a managed
symlink. Use `--copy` for independent copies. Check existing IDs with
`llmmgr catalog list --json` before using `--catalog` or `catalog add`.
Both replace the entire entry at a matching ID, including custom settings.

```sh
llmmgr import ./model.gguf --alias mymodel --catalog          # single GGUF
llmmgr import ./model.gguf --mmproj ./mmproj.gguf --alias mymodel --catalog  # vision
llmmgr import ./safetensors-dir --catalog                      # snapshot dir
llmmgr import --scan ~/models --dry-run --json                 # preview IDs
llmmgr import --scan ~/models --catalog --json                 # bulk tree import
llmmgr list --json                                             # verify sets
```

`import --catalog` uses the first alias or repo name as the ID (the generated
alias for scans), exposes the entry, and sets `engine_policy = "auto"`.

### Step 2 — register / tune the router catalog entry

```sh
# Choose either source for qwen3-8b. An imported alias or digest prefix resolves to its
# canonical ref. The quant defaults to the set's quant.
llmmgr catalog add qwen3-8b mymodel

# Straight from the Hub (no local set yet — pull first or serve 503s):
llmmgr catalog add qwen3-8b hf:Qwen/Qwen3-8B-GGUF:Q4_K_M

# Per-model runtime settings persisted with the entry (any runtime flag or
# --profile persists a normalized runtime_options record + fingerprint):
llmmgr catalog add coder mymodel --engine-policy "llama.cpp/prebuilt-cuda12" \
  --ctx 16384 --gpu-layers -1 --slots 4 \
  --extra-arg=--no-mmap

# Vision model: import with --mmproj, then request vision at catalog time:
llmmgr catalog add vision-model mymodel --vision

# Embeddings workload:
llmmgr catalog add embedder mymodel --embeddings

# Register without exposing on the router:
llmmgr catalog add private-model hf:org/repo:Q4_K_M --no-router

# Verify (machine-readable):
llmmgr catalog list --json
```

`catalog add` accepts `--quant`, `--revision`, `--description`,
`--engine-policy` (`auto` | `<family>` | `<family>/<variant>` | `external:<name>`),
`--capabilities` (informational slug list), `--no-router`, `--profile <name>`,
plus the shared runtime flags `--ctx`, `--threads`, `--gpu-layers` (-1 = all,
0 = CPU only), `--flash-attention` or `--flash-attention=false`, `--slots`, `--batch`,
`--kv-cache-type-k`, `--kv-cache-type-v` (f32|f16|bf16|q8_0|q5_1|q5_0|q4_1|
q4_0|iq4_nl|sjkvarn4), `--embeddings`, `--vision`, `--spec-type`, `--draft-model`,
`--extra-arg <arg>` (repeatable). For named external engines check the
specific options with `engine external explain` first. Arbitrary extra
arguments, KV types and explicit flash attention off are unsupported.

`catalog add <id> <ref>` accepts
`hf:<org>/<repo>[:<quant>][@<rev>]`, `local:<repo>[:<quant>][@<rev>]`,
`sha256:<64-hex set digest>`, or the **alias / digest prefix of a local model** (resolved to its canonical source ref).

### Step 3 — per-model runtime settings (profiles, aliases)

Named runtime profiles (`~/.config/llm-manager/profiles.toml`) bundle the
same runtime options. Select them with `--profile` for `run`, `bench` and
`catalog add`, or `--profiles` for `optimize`.

```sh
llmmgr profile set coder-fast --ctx 16384 --threads 8 --gpu-layers -1 \
  --flash-attention --kv-cache-type-k q8_0 --kv-cache-type-v q8_0 \
  --slots 4 --description "coding workload"
llmmgr profile list --json
llmmgr profile show coder-fast
llmmgr run mymodel --profile coder-fast        # explicit flags override it
```

`profile set` has **REPLACE semantics** — flags not passed reset that field
to the engine default. Re-pass every field you want to keep.

Use `aliases.toml` for short names pointing to Hub references. Import
`--alias` adds a local lookup name to the model set. The catalog ID is the
public name clients send to the router.

Explicit runtime flags override profile settings. `catalog add --profile`
stores a snapshot. After editing a profile, re-add the entry with all desired
flags and reload the router to apply the change.

### Step 4 — start the router and verify

```sh
llmmgr catalog list --endpoints --json   # local POST paths per exposed ID
llmmgr catalog list --operations --json  # non-POST, e.g. GET /v1/realtime
llmmgr serve --standalone --host 127.0.0.1 --port 8080 --max-loaded 1
```

In another terminal check the running router. This example assumes a
keyless loopback server. When a key is configured add
`-H "Authorization: Bearer $LLMMGR_API_KEY"` to protected calls, using
the configured key. Only the two Anthropic routes also accept `x-api-key`.
Send one credential header per request.

```sh
curl -fsS http://127.0.0.1:8080/healthz
curl -fsS http://127.0.0.1:8080/v1/models
```

Check the exact catalog ID, status and advertised routes. The CLI resolves
local files, so the running router may differ until reloaded. Check each
required path in `endpoints`, including `/v1/responses`, `/v1/messages` and
`/v1/messages/count_tokens` independently. Check `operations` for Realtime.
Support depends on the engine build and workload. Catalog capability tags
cannot enable a route.

For a model advertising `/v1/chat/completions`, test generation with its
public ID. The first call may cold-load the engine.

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"Hello"}]}'
```

After catalog or external definition changes, send `kill -HUP "$serve_pid"` to the verified
`llmmgr serve` process and check `/v1/models` again. A rejected reload
leaves the previous catalog active.

See `references/router-api.md` for examples, errors and troubleshooting.

## Operating precautions

1. Use the CLI to change managed JSON state under
   `~/.local/state/llm-manager/` so writes stay atomic and locked.
   Read-only inspection with `cat` or `jq` is fine.
2. **Never edit `AGENTGUIDE.md` or `ARCHITECTURE.md`** — frozen, SHA-256
   guarded by `nix flake check` and a pre-commit hook.
3. **`git add` new files BEFORE any Nix command** (`nix build`,
   `nix flake check`, `nix develop`) — flakes only see tracked files.
4. Keep `HF_TOKEN` in the environment. Router keys and cluster tokens may
   also come from private `credentials.toml` (mode `0600`). Keep secrets
   out of `config.toml`, state, logs and commits.
5. **`config.toml` rejects unknown keys loudly** — verify key names against
   `references/config-and-state.md` before editing.
6. Review the executable and arguments of any external definition before
   starting it. Validation alone does not verify provenance.
7. Non-loopback binds require an API key. Network clusters also need a
   separate shared token and an encrypted private network.
8. For repository work follow `AGENTGUIDE.md`. Verify with `nix flake check`
   and `nix develop --command go test ./...`.

## Serve across machines

Use [cluster operations](references/cluster.md) for role selection, credentials
and diagnostics. Use the `llm-manager-cluster` skill when available.
For masterless routing use `--mesh URL,URL` on each node with all other
nodes as peers. The master uses `--cluster-master` and workers use
`--join URL`. Check `llmmgr cluster status --json` locally on each host.
Use the entry node's `models[].ready` for residency. A shared ID requires matching
model content and compatible settings. For older builds check `serve --help`
before using cluster flags or adding `[cluster]` to strict TOML.

## Common change workflows

| I want to… | Do this |
| --- | --- |
| Add a model for the router | `llmmgr import … --catalog` or `llmmgr catalog add <id> <ref>` → `kill -HUP` a running `serve` |
| Change a model's ctx / GPU layers / args | `llmmgr catalog add <id> <same-ref> --ctx N --gpu-layers N …` (re-add replaces the entry) → `kill -HUP` |
| Stop serving a model but keep files | `llmmgr catalog rm <id>` (or re-add with `--no-router`) → `kill -HUP` |
| Reuse runtime settings across models | `llmmgr profile set <name> …` then `--profile <name>` on `run`/`bench`/`catalog add` |
| Switch managed engine for a model | `llmmgr catalog add <id> <ref> --engine-policy "<family>/<variant>"` → `kill -HUP`; install the engine first (`llmmgr engine install-prebuilt …`) |
| Advertise vision (multimodal) | for GGUF import with `--mmproj`, then `catalog add <id> <ref> --vision`; `/v1/models` then shows `multimodal` + image input modality |
| Free disk | `llmmgr rm <model-ref> --yes`; `llmmgr engine prune`; `llmmgr logs prune` |
| Pin an engine against updates | `llmmgr engine pin <name> <variant> <digest>`; undo: `unpin`; recover: `rollback <name> <variant>` |
| Diagnose a failing model | `llmmgr ps --json` → `llmmgr logs <instance> --tail 200000` → `llmmgr inspect <ref> --json` → `llmmgr run <ref> --explain` only if launching the engine is intended |

## References (load on demand)

- `references/cli-reference.md` — command, subcommand and
  flag details (install, engine, model, catalog, profile, run, serve, ps, logs,
  cluster status, bench, optimize, tui) with `--json` notes.
- `references/config-and-state.md` — `config.toml`, `aliases.toml`,
  `profiles.toml`, `credentials.toml`, `external-engines.toml`, the
  `downloadableModels.json` entry schema, XDG paths and JSON state files.
- `references/cluster.md` — mesh and master/worker setup, membership, replica
  identity, placement, conflict diagnosis and safe retries.
- `references/router-api.md` — `llmmgr serve` endpoints, request/response
  curl examples, auth, model naming, status/capability semantics, error
  mapping and troubleshooting.
