---
name: llm-manager
description: >
  Set up, configure, operate and troubleshoot llm-manager (`llmmgr`), the
  package manager and runtime orchestrator for LLM inference engines and
  models. Use when working with the `llmmgr` CLI: installing engines,
  pulling/importing GGUF or safetensors models, managing the router catalog
  (`llmmgr catalog`), runtime profiles, aliases, and running or querying the
  OpenAI-compatible router (`llmmgr serve`: /v1/models, /v1/chat/completions,
  /v1/completions, /v1/embeddings, /v1/images/generations, /healthz,
  /metrics). Trigger on tasks like "serve a model with llmmgr", "add a model
  to the router", "install an inference engine", or "llmmgr serve returns
  503/404/401".
---

# llm-manager (`llmmgr`) agent skill

`llmmgr` manages **engines** (llama.cpp, ik_llama.cpp, mistral.rs, vllm, …) and
**models** (GGUF, safetensors) as verified packages, then runs them:
foreground via `llmmgr run`, or multi-model OpenAI-compatible HTTP via
`llmmgr serve`. Note: `vllm` (`managed-python`) is **opt-in** — `--engine auto`
skips it; select it explicitly with `--engine vllm` or `--engine-policy vllm`.
Engines are supervised subprocesses serving HTTP on ephemeral
loopback ports; the router proxies OpenAI-shaped requests to them. All local
state is five JSON files under `~/.local/state/llm-manager/` (never an
embedded DB); config is TOML under `~/.config/llm-manager/`.

**Machine-readable surface:** `list`, `inspect`, `ps`, `search`, `quants`,
`catalog list`, `profile list`, `bench list`, `engine list`, `engine
recipes`, `engine install-prebuilt`, `engine build`, `engine export`,
`engine import`, `import --scan`, `bench`, `optimize` all accept `--json`
(indented JSON on stdout; progress always on stderr). Prefer `--json` for
every agent decision.

## Quick-start decision tree

```text
Goal?
├─ Get llmmgr onto the host
│   ├─ Linux/macOS binary  → scripts/install.sh one-liner (README "Install")
│   ├─ Nix                 → nix run github:mavericm1/llm-manager -- --help
│   └─ Docker              → docker pull ghcr.io/mavericm1/llm-manager:latest
├─ No engine installed yet
│   ├─ Easiest: just `llmmgr run <model-ref>` — cold-start auto-installs the
│   │   best matching embedded prebuilt recipe (run/bench only; serve never)
│   └─ Explicit: `llmmgr engine recipes` → `llmmgr engine install-prebuilt
│       <name>/<variant> --activate`
├─ Get a model
│   ├─ From Hugging Face: `llmmgr search <query> --json` →
│   │   `llmmgr quants <hf-ref> --json` → `llmmgr pull hf:<org>/<repo>:<quant>`
│   └─ Local files: `llmmgr import <file.gguf|snapshot-dir>` or bulk
│       `llmmgr import --scan <dir> [--dry-run] [--json]`
├─ Expose models on the router  ← the core workflow, see below
│   ├─ One-shot: `llmmgr import --scan <dir> --catalog`
│   └─ Fine-grained: `llmmgr catalog add <id> <ref> [--engine-policy … --ctx …]`
├─ Run / serve
│   ├─ Single model, foreground: `llmmgr run <ref> [--profile p] [--explain]`
│   └─ Multi-model HTTP: `llmmgr serve [--host --port --max-loaded --api-key]`
└─ Something is wrong → `llmmgr ps --json`, `llmmgr logs`, `llmmgr inspect
    <ref> --json`, router 503/404 bodies (see references/router-api.md)
```

## Core workflow: catalog → per-model settings → `llmmgr serve`

The router serves **exactly** the entries in the downloadable-model catalog
(`downloadableModels.json`, managed only via `llmmgr catalog …` or
`llmmgr import --catalog`). A model is served when: (1) it has a catalog
entry with `router_exposed = true`, (2) its model set is present locally
(`llmmgr list --json`), and (3) a compatible engine is installed
(`llmmgr engine list --json`). The router **never downloads** anything:
missing pieces keep the entry visible on `GET /v1/models` with
`"status": "missing"` and inference answers **503** with an actionable
reason.

### Step 1 — provision the model set

Hugging Face:

```sh
llmmgr search qwen3 --limit 5 --json            # find repos (canonical hf: refs)
llmmgr quants hf:Qwen/Qwen3-8B-GGUF --json      # quants + advisory HOST FIT
export HF_TOKEN=hf_...                          # only for gated repos
llmmgr pull hf:Qwen/Qwen3-8B-GGUF:Q4_K_M
```

Local files (100% offline; default is a managed symlink, `--copy` copies):

```sh
llmmgr import ./model.gguf --alias mymodel --catalog          # single GGUF
llmmgr import ./model.gguf --mmproj ./mmproj.gguf --alias mymodel --catalog  # vision
llmmgr import ./safetensors-dir --catalog                      # snapshot dir
llmmgr import --scan ~/models --catalog --json                 # bulk tree import
llmmgr list --json                                             # verify sets
```

`import --catalog` registers every imported set with `id` = first `--alias`
(or repo name), `hf_ref` = the set's canonical `local:<repo>@<rev>` source,
`engine_policy = "auto"`, `router_exposed = true` — serve-ready immediately.

### Step 2 — register / tune the router catalog entry

```sh
# From an already-imported model (alias or digest prefix resolves to its
# canonical ref; quant defaults to the set's quant):
llmmgr catalog add qwen3-8b mymodel

# Straight from the Hub (no local set yet — pull first or serve 503s):
llmmgr catalog add qwen3-8b hf:Qwen/Qwen3-8B-GGUF:Q4_K_M

# Per-model runtime settings persisted with the entry (any runtime flag or
# --profile persists a normalized runtime_options record + fingerprint):
llmmgr catalog add coder mymodel --engine-policy "llama.cpp/prebuilt-cuda12" \
  --ctx 16384 --gpu-layers -1 --slots 4 \
  --extra-arg --no-mmap --profile coder-fast

# Vision model: import with --mmproj, then request vision at catalog time:
llmmgr catalog add vision-model mymodel --vision

# Embeddings workload:
llmmgr catalog add embedder mymodel --embeddings

# Register without exposing on the router:
llmmgr catalog add private-model hf:org/repo:Q4_K_M --no-router

# Verify (machine-readable):
llmmgr catalog list --json
```

Exact flags on `catalog add`: `--quant`, `--revision`, `--description`,
`--engine-policy` (`auto` | `<family>` | `<family>/<variant>`),
`--capabilities` (informational slug list), `--no-router`, `--profile <name>`,
plus the shared runtime flags `--ctx`, `--threads`, `--gpu-layers` (-1 = all,
0 = CPU only), `--flash-attention[=true|false]`, `--slots`, `--batch`,
`--kv-cache-type-k`, `--kv-cache-type-v` (f32|f16|bf16|q8_0|q5_1|q5_0|q4_1|
q4_0|iq4_nl), `--embeddings`, `--vision`, `--spec-type`, `--draft-model`,
`--extra-arg <arg>` (repeatable).
There is no separate `--engine`/`--variant` pair on `catalog add` — engine
and variant are both expressed through `--engine-policy "<family>/<variant>"`.

Reference forms accepted by `catalog add <id> <ref>`:
`hf:<org>/<repo>[:<quant>][@<rev>]`, `local:<repo>[:<quant>][@<rev>]`,
`sha256:<64-hex set digest>`, or the **alias / digest prefix of an imported
local model** (resolved to its canonical source ref).

### Step 3 — per-model runtime settings (profiles, aliases)

Named runtime profiles (`~/.config/llm-manager/profiles.toml`) bundle the
same runtime options for reuse across `run`, `bench`, `optimize` and
`catalog add`:

```sh
llmmgr profile set coder-fast --ctx 16384 --threads 8 --gpu-layers -1 \
  --flash-attention --kv-cache-type-k q8_0 --kv-cache-type-v q8_0 \
  --slots 4 --description "coding workload"
llmmgr profile list --json
llmmgr profile show coder-fast
llmmgr run mymodel --profile coder-fast        # explicit flags override it
llmmgr profile rm old-profile
```

`profile set` has **REPLACE semantics** — flags not passed reset that field
to the engine default; re-pass every field you want to keep.

CLI aliases (`~/.config/llm-manager/aliases.toml`) map short names to Hub
refs — edit via the file or use `--alias` at import time (repeatable). Alias
names are safe path segments; `hf_ref` must start with `hf:` and `quant`
must be lowercase.

Precedence (lowest → highest): defaults → named profile → catalog
`runtime_options` → explicit CLI flags.

### Step 4 — start the router and verify

```sh
llmmgr serve --host 127.0.0.1 --port 8080 --max-loaded 1
# Tuning knobs (flags win over config.toml [router]):
#   --idle-ttl 10m         unload idle engines (config: router.idle_ttl_seconds, default 300s)
#   --max-loaded 2         concurrent resident models (reservation-backed, >= 1)
#   --placement-policy single-first|tensor-split|cpu-only   multi-GPU placement
#   --api-key "$KEY"       bearer auth; LLMMGR_API_KEY env also works;
#                          NON-LOOPBACK BINDS REQUIRE A KEY (bind policy)
#   --load-timeout 5m      cold-load wait per request (default 3m, then 504)
#   --max-queue 64         admission queue depth (default 32, then 429)
#   --max-body-mb 32       per-request body limit (default 16 MiB, then 413)

curl -fsS http://127.0.0.1:8080/healthz                      # always open, no auth
curl -fsS http://127.0.0.1:8080/v1/models                    # + -H "Authorization: Bearer $KEY"
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"Hello"}]}'
```

Verify the full chain end-to-end:

1. `llmmgr catalog list --json` — entry present, `router_exposed: true`,
   expected `engine_policy` / `runtime_options`.
2. `curl /v1/models` — entry present; `"status": "ready"` (or `loading` /
   `unloaded` on demand). `"missing"` → fix the 503 reason from an inference
   attempt or the `serve` startup log (`missing: <reason>`).
3. Chat completion above — first request cold-loads the engine (may take up
   to `--load-timeout`); `"model"` must be the **catalog id** exactly.

After changing the catalog while `serve` runs, hot-reload without restart:

```sh
llmmgr catalog add new-model mymodel   # or catalog rm / re-add with new opts
kill -HUP "$(pgrep -f 'llmmgr serve')" # atomic catalog swap; invalid reloads
                                       # keep the previous catalog active
```

Full endpoint/auth/error/troubleshooting detail: `references/router-api.md`.

## Safety rules (non-negotiable)

1. **Never hand-edit the five JSON state files** under
   `~/.local/state/llm-manager/` while `llmmgr` is running (or at all when a
   CLI command exists). They are written atomically under per-file `flock`;
   use `llmmgr catalog/profile/engine/import/rm …` instead. Read-only
   inspection (`cat`, `jq`) is fine.
2. **Never edit `AGENTGUIDE.md` or `ARCHITECTURE.md`** — frozen, SHA-256
   guarded by `nix flake check` and a pre-commit hook.
3. **`git add` new files BEFORE any Nix command** (`nix build`,
   `nix flake check`, `nix develop`) — flakes only see tracked files.
4. **Secrets:** `HF_TOKEN` and the router API key live only in the
   environment (`--api-key` / `LLMMGR_API_KEY` / `LLMGR_ROUTER_API_KEY`);
   never write them into config, state, logs or commit them. `config.toml`
   carries env var *names* only (`download.token_env`, `router.api_key_env`).
5. **`config.toml` rejects unknown keys loudly** — verify key names against
   `references/config-and-state.md` before editing.
6. **The router never downloads.** Provision models (`pull`/`import`) and
   engines (`engine install*` / cold-start `run`) before expecting `serve` to
   work; only `run`/`bench` acquire.
7. Non-loopback `serve` binds **require** a bearer API key — the process
   refuses to bind otherwise (by design, not a bug to work around).
8. Run repo verification with Nix only: `nix flake check`,
   `nix develop --command go test ./...` (AGENTGUIDE.md §2).

## Common change workflows

| I want to… | Do this |
| --- | --- |
| Add a model for the router | `llmmgr import … --catalog` or `llmmgr catalog add <id> <ref>` → `kill -HUP` a running `serve` |
| Change a model's ctx / GPU layers / args | `llmmgr catalog add <id> <same-ref> --ctx N --gpu-layers N …` (re-add replaces the entry) → `kill -HUP` |
| Stop serving a model but keep files | `llmmgr catalog rm <id>` (or re-add with `--no-router`) → `kill -HUP` |
| Reuse runtime settings across models | `llmmgr profile set <name> …` then `--profile <name>` on `run`/`bench`/`catalog add` |
| Switch engine for a model | `llmmgr catalog add <id> <ref> --engine-policy "<family>/<variant>"` → `kill -HUP`; install the engine first (`llmmgr engine install-prebuilt …`) |
| Advertise vision (multimodal) | import with `--mmproj`, then `catalog add <id> <ref> --vision`; `/v1/models` then shows `multimodal` + image input modality |
| Free disk | `llmmgr rm <model-ref> --yes`; `llmmgr engine prune`; `llmmgr logs prune` |
| Pin an engine against updates | `llmmgr engine pin <name> <variant> <digest>`; undo: `unpin`; recover: `rollback <name> <variant>` |
| Diagnose a failing model | `llmmgr ps --json` → `llmmgr logs <instance> --tail 200000` → `llmmgr inspect <ref> --json` → `run <ref> --explain` |

## References (load on demand)

- `references/cli-reference.md` — every verified command, subcommand and
  flag (install, engine, model, catalog, profile, run, serve, ps, logs,
  bench, optimize, tui) with `--json` notes.
- `references/config-and-state.md` — exact `config.toml` / `aliases.toml` /
  `profiles.toml` schemas, the `downloadableModels.json` entry schema, XDG
  paths and the five JSON state files.
- `references/router-api.md` — `llmmgr serve` endpoints, request/response
  curl examples, auth, model naming, status/capability semantics, error
  mapping and troubleshooting.
