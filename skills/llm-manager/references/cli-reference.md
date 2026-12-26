# `llmmgr` CLI reference (verified against source)

Check `llmmgr <command> [subcommand] --help` against the installed version.

- Flags may appear **before or after** positional arguments; `--` ends flag
  parsing. Boolean flags never consume the next token (`--flag=false` to
  disable explicitly).
- Read `--json` on stdout and keep stderr separate. With `--json`, `bench`
  sends profile warnings to stderr and `optimize --save-profile` sends
  the save confirmation there too.
- Exit codes: `0` success, `1` runtime failure, `2` usage/flag error.
- Global: `llmmgr --version` / `llmmgr version`, `llmmgr help`.

## Installation & environment

| Method | Command |
| --- | --- |
| One-line installer (Linux x86_64/arm64, macOS arm64; installs `~/.local/bin`, SHA-256 verified) | `curl -fsSL https://raw.githubusercontent.com/mavericm1/llm-manager/main/scripts/install.sh \| sh` |
| Nix (run / build) | `nix run github:mavericm1/llm-manager -- --help` · `nix build github:mavericm1/llm-manager#llmmgr` |
| Docker (multi-arch amd64+arm64) | `docker pull ghcr.io/mavericm1/llm-manager:latest` · export a private `LLMMGR_API_KEY`, then `docker compose -f docker-compose.serve.yml up -d` |

`install.sh` env overrides: `LLMMGR_VERSION` (release tag),
`LLMMGR_INSTALL_DIR` (default `~/.local/bin`), `LLMMGR_REPO`,
`LLMMGR_RELEASE_BASE_URL`, `LLMMGR_OS`, `LLMMGR_ARCH`,
`LLMMGR_SKIP_SELF_TEST`.

Environment variables consumed by `llmmgr`:

| Variable | Purpose |
| --- | --- |
| `HF_TOKEN` | Hugging Face token for gated repos (name configurable via `download.token_env`) |
| `HF_ENDPOINT` | HTTPS Hub mirror when `download.hf_endpoint` is empty or omitted. The public Hub is the default when both are unset. |
| `LLMMGR_API_KEY` | Router bearer key (precedence: `--api-key` → `LLMMGR_API_KEY` → env named by `router.api_key_env`, default `LLMGR_ROUTER_API_KEY`, fallback `LLMMGR_ROUTER_API_KEY` → private `credentials.toml`) |
| `LLMMGR_CLUSTER_TOKEN` | Shared cluster token, overrides `cluster_token` in `credentials.toml` |
| `LLMMGR_TRUSTED_PUBKEY` | Extra trusted Minisign public key file or inline key (same as `--pubkey`) |
| `XDG_CONFIG_HOME` / `XDG_DATA_HOME` / `XDG_STATE_HOME` / `XDG_CACHE_HOME` | XDG base overrides (all honored) |
| `LLMMGR_REPO_ROOT` | Default repo root for `engine build` (`scripts/build-engine.sh` lookup) |
| `NIX_LD` / `NIX_GLIBC_LIB` / `NIX_GCC_LIB` / `NIX_VULKAN_LIB` | Optional NixOS compatibility-patch library hints |

## Top-level commands

`version` · `run` · `serve` · `cluster status` · `search` · `quants` · `pull` · `import` ·
`list` · `inspect` · `verify` · `rm` · `ps` · `logs` · `bench` · `optimize` · `engine` ·
`catalog` · `profile` · `tui` · `help`

## Model discovery & acquisition

### `llmmgr search <query>`

| Flag | Meaning |
| --- | --- |
| `--format` | `gguf` (default) \| `safetensors` \| `all` |
| `--limit` | 1–100 (default 15) |
| `--sort` | `downloads` (default) \| `likes` \| `trending` \| `lastModified` |
| `--json` | JSON array of results (canonical `hf:` refs) |

### `llmmgr quants <hf-ref-or-alias>`

Accepts `hf:<org>/<repo>[:<quant>][@<rev>]` or an `aliases.toml` name; an
explicit `:<quant>` still lists EVERY quant (with a note). `--json` prints
host evidence (`gpu_vram_bytes`, `host_ram_bytes`), per-quant advisory
`host_fit` (`vram`/`ram`/`tight`/`no`/`unknown`) and the full repo report
(quants, shards, sizes, pull refs, mmproj projectors, optional `companions`
such as DFlash/MTP drafters, LoRA, imatrix, and support files, pinned commit).

### `llmmgr pull <model-ref>`

| Flag | Meaning |
| --- | --- |
| `--quant` | Quantization override (merged with the reference quant) |
| `--gguf-file` | Exact repository GGUF path when multiple variants share a quant |
| `--include-vision` | Include the vision projector (mmproj) member |
| `--mmproj` | Projector disambiguator when the repo has several |
| `--companion` | Optional companion kind (`dflash`, `mtp`, `lora`, `imatrix`, `config`, `params`, `template`), exact repo path, or `all` (repeatable) |
| `--companions-only` | Download only selected companion files (for separate drafter/adapter repos) |
| `--no-companions` | Skip the interactive optional-companion prompt |
| `--refresh` | Force the full pipeline even when a pinned set is on disk |

Gated repos need `HF_TOKEN`. Resumable, SHA-verified transfer; commit
pinning; publishes into the model store.

### `llmmgr import [options] <file.gguf|snapshot-dir>`

| Flag | Meaning |
| --- | --- |
| `--name` | Display repo name (default: sanitized filename stem) |
| `--quant` | Quantization label |
| `--mmproj` | Companion vision projector file (GGUF file imports only) |
| `--alias` | Record a lookup alias on the set (repeatable) |
| `--copy` | Copy content into the model dir (default: managed symlink) |
| `--symlink` | Managed symlink (default) — `--copy` + `--symlink` is rejected |
| `--catalog` | Register or replace a router-exposed catalog entry (ID = first `--alias` or repo name) |
| `--json` | Print `kind`, `mode`, optional `catalog_id` and the imported `set` |

A directory source imports as a **safetensors snapshot set** (requires root
`config.json`, a tokenizer file and safetensors weights). Importing ANY
shard of a split GGUF set auto-discovers the complete shard set.

### `llmmgr import --scan [options] <dir>`

Bulk-imports every GGUF / safetensors set under `<dir>` (shards grouped,
mmproj auto-paired, auxiliary files skipped with reasons).

| Flag | Meaning |
| --- | --- |
| `--dry-run` | Print the discovery table, no hashing / no store changes |
| `--catalog` | Register every imported set as a router-exposed catalog entry |
| `--json` | Structured report (`imported`, `already_present`, `failed`, `results[]`); progress on stderr |
| `--copy` | Copy instead of symlink |

`--name/--quant/--alias/--mmproj` are rejected with `--scan` (derived per
discovered model). Check `failed` even when some imports succeeded.
Re-running with `--catalog` replaces matching IDs with exposed, automatic
entries even for sets reported as `already-present`. Preview aliases with
`--dry-run --json` and compare them with `catalog list --json` first.

### `llmmgr list` / `llmmgr inspect <query>` / `llmmgr rm <query>`

- `list --json` — all local model sets (digest, source, quant, format,
  members, origin `hub|import-copy|import-symlink`, last-used).
- `inspect <query> --json` — full report: members (role, relative_path,
  size, sha256, exists, status), parsed GGUF metadata (architecture, context
  length, quant type, layers), aliases, lease status, base dir.
- `verify <query> --json` or `verify --all --json` — hash local files offline. Read the per-set results even on exit 1.
- `rm <query> --yes` — remove a model set (interactive confirmation without
  `--yes`); shared files (e.g. mmproj referenced by another set) are kept.
- `rm <query> --dry-run --json` — preview aliases, file actions and logical
  managed bytes. Check `active` for live leases. Omit `--yes` when previewing.

## Engine management — `llmmgr engine <sub>`

Subcommands: `list`, `external`, `recipes`, `install`, `install-prebuilt`, `update`,
`activate` (alias `promote`), `deactivate`, `rm` (aliases `remove`,
`delete`), `pin`, `unpin`, `rollback`, `prune`, `build`, `export`, `import`.

| Invocation | Key flags |
| --- | --- |
| `engine list` | `--json` (name, variant, version, digest, origin, active, pinned, last_known_good, revoked, backend, linkage, install_dir) |
| `engine recipes` | `--mode all\|prebuilt\|build` (default `all`), `--recipes-dir <dir>`, `--sync` (default true) / `--no-sync` (skip `knownRecipes.json` upsert), `--json`. Prints per-recipe HOST COMPAT verdict (`yes` / `no: <reason>`) probed from THIS machine. Catalog is embedded in the binary (zero checkout). |
| `engine install <name>/<variant>` | `--digest` (required when the channel lists several), `--variant` (alternative to the slash form), `--force` (activate despite a pin), plus registry flags `--registry-url`, `--channel stable\|experimental`, `--pubkey` (repeatable) |
| `engine install-prebuilt <recipe.toml \| name/variant>` | `--activate`, `--force`, `--asset <file>` (offline local upstream asset, must hash to the recipe pin), `--companion <file>` (repeatable, recipe order), `--no-nixos-patch`, `--recipes-dir <dir>`, `--json`. Short names resolve against the embedded catalog; `mode = "build"` short names are refused with a pointer to `engine build`. |
| `engine update` | `--engine <family>`, `--variant`, `--force` (update pinned families too), registry flags. Never silently replaces a working engine. |
| `engine activate <digest>` | Promote an installed digest to active for its family |
| `engine deactivate <name> <variant>` | Also accepts `<name>/<variant>` as one positional; clears the family's active pointer so new workloads do not select it |
| `engine rm [--force] <digest>` | `--force` clears active/pin pointers (live process leases are refused even with `--force`) |
| `engine pin <name> <variant> <digest>` | Pin a family to an exact artifact digest |
| `engine unpin <name> <variant>` | Remove a family pin |
| `engine rollback <name> <variant>` | Promote the family's last-known-good digest back to active |
| `engine prune` | Remove installs no pointer, pin or live lease references; reconciles stale leases |
| `engine build [<recipe.toml>]` | `--staged-dir <dir>` (ingest a pre-staged build), `--repo-root` (default `$LLMMGR_REPO_ROOT` or `.`), `--source-dir` (local git checkout as pinned source), `--prebuilt-file`, `--activate`, `--force`, `--json` |
| `engine export --output <bundle.tar.zst>` | `--engine`, `--variant`, `--digest`, `--archive` (repeatable local verified archives), `--snapshot`, `--sig`, `--json`, plus registry flags (`--registry-url`, `--channel`, `--pubkey`) — signed offline bundle (includes companions; excludes `managed-python` / `vllm` artifacts) |
| `engine import <bundle.tar.zst>` | `--activate`, `--force`, `--engine`, `--variant`, `--digest`, `--json`, plus `--registry-url`, `--pubkey` — zero network I/O (rejects `managed-python` artifacts without wheel payload) |

### Configured local servers — `llmmgr engine external`

These commands inspect `external-engines.toml` without starting the executable.
All four accept `--json`. Check exit status even when a JSON report is present.

| Subcommand | What to check |
| --- | --- |
| `list` | Configured engines and their availability, separately from managed `engine list`. |
| `show <name>` | Executable path, config and identity digests, declared capabilities, health and placement settings. |
| `validate` | File syntax, schema and enabled engines' local availability. A missing file is valid with `exists: false`. |
| `explain <name> <model-ref>` | Dry run for a local model. Accepts `--alias`, `--profile` and runtime flags. Inspect `effective_options`, `dry_run_args`, `scheduling` and any `compatibility_error`. |

Select a configured server explicitly with `--engine external:<name>` for
`run`, `bench` or `optimize`. Omit `--variant` and `--engine-bin`. A backend
filter on `run` or `bench` must match the definition. Automatic selection
excludes configured servers. A positive `--startup-timeout` overrides the
definition's `health.startup_timeout` (default 3m).

## Router catalog — `llmmgr catalog <sub>`

### `llmmgr catalog add [options] <id> <ref>`

`<ref>` is one of: `hf:<org>/<repo>[:<quant>][@<rev>]`,
`local:<repo>[:<quant>][@<rev>]`, `sha256:<64-hex set digest>`, or an
**alias / digest prefix of an imported local model** (resolved to its
canonical source ref; `--quant` then defaults to the set's quant).

| Flag | Meaning |
| --- | --- |
| `--quant` | Quantization (normalized to lowercase) |
| `--revision` | Pinned revision or ref (default: main) |
| `--description` | Human-readable description |
| `--engine-policy` | `auto` (default) \| `<family>` \| `<family>/<variant>` \| `external:<name>` |
| `--capabilities` | Comma-separated capability slugs, e.g. `chat,completions,embeddings,vision,multimodal,image_generation` (informational; the router's actual capabilities come from the resolved engine adapter) |
| `--no-router` | Register without exposing on the router |
| `--profile` | Named runtime profile from `profiles.toml` persisted with the entry (explicit flags override it) |
| runtime flags | `--ctx`, `--threads`, `--gpu-layers`, `--flash-attention`, `--slots`, `--batch`, `--kv-cache-type-k`, `--kv-cache-type-v`, `--embeddings`, `--vision`, `--spec-type`, `--draft-model`, `--extra-arg` (repeatable) |

An unavailable or undefined external engine can produce a warning **after**
the entry is saved. Verify provisioning with `catalog list --endpoints --json`
and the live router before sending traffic.

Passing `--profile` or ANY runtime flag persists a normalized
`runtime_options` map (+ `profile_fingerprint` metadata key) with the entry;
`serve` provisions the entry with those options. Re-adding the same `<id>`
replaces the entry. A later profile edit requires re-adding the entry with
the full intended settings. Send SIGHUP to the target `llmmgr serve` process
to load changes.

### `llmmgr catalog check [id] [--require route] [--json]`

Check exposed local IDs using the router resolver without starting an engine.
Use `llmmgr catalog check chat --require /v1/chat/completions --json` to
gate a single deployment. Inspect `problem` on exit 1. An empty exposed
catalog fails the check. Cluster peers and live readiness are separate.

### `llmmgr catalog list [--endpoints | --operations] [--json]` / `llmmgr catalog rm <id>`

`list --json` prints the entries as a JSON array (id, hf_ref, quant,
revision, description, engine_policy, runtime_options, capabilities,
router_exposed, updated_at). `rm` deletes one entry.

Choose one discovery flag per call. Both resolve locally without downloads.
With `--json` each returns a map keyed by exposed catalog ID. An empty array
means no resolved routes of that kind.

- `llmmgr catalog list --endpoints --json` lists POST paths such as
  `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens` and `/v1/rerank`.
- `llmmgr catalog list --operations --json` lists non-POST operations such
  as `GET /v1/realtime`.

On a running router check `GET /v1/models` for the current `endpoints` and
`operations` of each ID. Empty fields may be omitted. Capability tags on a
catalog entry cannot add support for an endpoint.

## Runtime profiles — `llmmgr profile <sub>`

- `profile list [--json]` — name, fingerprint, updated (+ description).
- `profile show <name>` — full record with normalized fingerprint.
- `profile set <name> [options]` — **REPLACE semantics**: the whole profile
  is rebuilt from the flag set; flags not passed reset to engine defaults.
  Flags: `--description` + the shared runtime flags (`--ctx`, `--threads`,
  `--gpu-layers`, `--flash-attention`, `--slots`, `--batch`,
  `--kv-cache-type-k`, `--kv-cache-type-v`, `--embeddings`, `--vision`,
  `--spec-type`, `--draft-model`, `--extra-arg`).
- `profile rm <name>` — remove a profile.

Names must match `^[A-Za-z0-9][A-Za-z0-9._-]*$`.

## Running & serving

### `llmmgr run <model-ref>`

Resolves the model, pulling it if missing. It can install an engine from
the registry or a compatible embedded prebuilt recipe on a fresh host.
The engine runs in the foreground until it exits or receives Ctrl-C, SIGINT
or SIGTERM.

| Flag | Meaning |
| --- | --- |
| `--engine` | `auto` (default), managed family (e.g. `llama.cpp`) or `external:<name>` |
| `--variant` | Explicit variant filter (e.g. `cpu-avx2`) |
| `--backend` | `cpu` \| `cuda` \| `vulkan` \| `sycl` \| `rocm` (alias `hip`) \| `metal` |
| `--engine-bin <path>` | Absolute executable path using a built-in adapter. Bypasses registry selection and named definitions. |
| `--explain` | Print selection evidence and reasons during a normal run. This can pull a model, install an engine and start a foreground server. |
| `--quant` | Quantization override for the pull fallback |
| `--alias` | Router-facing public model ID (default derived from the ref; no commas/control chars) |
| `--profile` | Named runtime profile (explicit flags override it) |
| `--startup-timeout` | Readiness timeout (managed default 5m, external definition default 3m) |
| runtime flags | `--ctx`, `--threads`, `--gpu-layers`, `--flash-attention`, `--slots`, `--batch`, `--kv-cache-type-k`, `--kv-cache-type-v`, `--embeddings`, `--vision`, `--spec-type`, `--draft-model`, `--extra-arg` |
| registry flags | `--registry-url`, `--channel`, `--pubkey` |

For managed engines, only `run`/`bench` acquire; a signed registry
or installed engine keeps precedence; revocations/pins are never bypassed;
`--engine`/`--variant`/`--backend` restrict strictly; the model format must
be supported; `--gpu-layers 0` → CPU backends only, non-zero → GPU backend
required.

### `llmmgr serve`

See `references/router-api.md` for route contracts and examples. Use the
configured key in a Bearer header. Anthropic Messages and token counting
also accept `x-api-key`. Multiple credentials are rejected.

| Flag | Meaning (default) |
| --- | --- |
| `--host` | Bind host (config `router.bind` host, else `127.0.0.1`) |
| `--port` | Bind port; `0` = ephemeral (config `router.bind` port, else `8080`) |
| `--api-key` | Bearer key (else `LLMMGR_API_KEY`, else configured env or `credentials.toml`) |
| `--mesh URL,URL`, `--cluster-master`, `--join URL`, `--standalone` | Override the saved cluster role for this launch |
| `--prefix-worker-models[=false]` | On a master or mesh node, list each worker separately or restore grouping with `=false` |
| `--replicate-on-busy[=false]` | On a master or mesh node, start another copy when a shared model runs out of parallel slots |
| `--idle-ttl` | Unload idle engines after (config `router.idle_ttl_seconds`, else `5m`) |
| `--load-timeout` | Wait for engine readiness or a free slot, 504 on expiry (default `7m`) |
| `--startup-timeout` | Startup readiness bound (managed default `max(5m, --load-timeout)`). See external timeout rules in `router-api.md`. |
| `--orphan-load-grace` | Keep an in-flight cold load alive for retries after its last waiter leaves (default `30s`; `<0` disables) |
| `--min-residency` | Minimum time a resident engine stays before a switch (default `10s`) |
| `--max-queue` | Max queued waiters; 429 beyond (default `32`) |
| `--max-body-mb` | Per-request body limit in MiB; 413 beyond (default `16`; concurrent budget scales 4:1 → 64 MiB) |
| `--max-loaded` | Concurrently resident models, >= 1 (config `router.max_loaded`, else `1`) |
| `--placement-policy` | `single-first` (default) \| `tensor-split` \| `cpu-only` |
| registry flags | `--registry-url`, `--channel`, `--pubkey` |

SIGHUP reloads `downloadableModels.json` and `external-engines.toml` together
without downloads. An invalid reload preserves the previous configuration.
SIGINT/SIGTERM shut down HTTP, the router and its supervised engines.

### `llmmgr cluster status [--address host:port] [--json]`

Inspect the router on **this host**. Default to `router.bind`. For a dynamic
port or custom hostname pass the listening IP and actual port. Supply the
local router key via the environment or `credentials.toml`. The JSON object
contains `role`, `nodes` and `models`. On a worker check `master` and
`registered`. See [cluster operations](cluster.md) to diagnose conflicts
and distinguish providers from loaded replicas.

### `llmmgr ps [--json]`

Managed instances from persisted process leases (PID + process start
identity, stale entries reconciled): lease/instance ID (`<workload>-N`, the
stem of the per-instance log file), state, PID, endpoint, engine digest,
model set digest, created.

### `llmmgr logs …`

- `llmmgr logs` — list available instance log files.
- `llmmgr logs [--tail <bytes>] <instance>` — print a log tail (default
  65536 bytes), including the last failed start.
- `llmmgr logs prune [--dry-run]` — delete inactive logs (keeps active).
- `llmmgr logs rm [--force] <log-id>...` — delete chosen logs (aliases
  `delete`, `remove`; refuses active logs without `--force`).

## Benchmarking & optimization

### `llmmgr bench [options] <model-query>`

Requires a local model and may acquire a missing managed engine. The
benchmark runs synthetic streaming chat completions and saves the medians
and samples to a local cache. For `external:<name>`, both `bench` and
`optimize` require declared `chat_completions` and a working streaming chat
endpoint. External definitions cannot use `--llama-bench`. Test non-chat
workloads on their own endpoints.

| Flag | Meaning |
| --- | --- |
| `--engine` / `--variant` / `--backend` / `--engine-bin` | Engine selection (same semantics as `run`; supports `cpu`, `cuda`, `vulkan`, `sycl`, `rocm`/`hip`, `metal`) |
| `--profile` | Named runtime profile |
| `--startup-timeout` | Override server startup timeout |
| runtime flags | `--ctx`, `--threads`, `--gpu-layers`, `--flash-attention`, `--slots`, `--batch`, `--kv-cache-type-k`, `--kv-cache-type-v`, `--embeddings`, `--vision`, `--spec-type`, `--draft-model`, `--extra-arg` |
| `--prompt-tokens` / `--gen-tokens` | Synthetic prompt / completion size (defaults `64` / `32`) |
| `--runs` / `--warmup` | Measured iterations (median) / unrecorded warmups (defaults `3` / `1`) |
| `--llama-bench <path>` | Measure kernel throughput via llama-bench JSON instead |
| `--no-save` | Do not persist the record |
| `--json` | The benchmark record as JSON |
| registry flags | `--registry-url`, `--pubkey` (repeatable) |

### `llmmgr bench list [--model <substr>] [--json]`

Saved records with hardware/profile fingerprints; `--model` filters by
model ref substring or the full 64-character set digest.

### `llmmgr bench import-community <bundle.json>`

Verifies a signed community benchmark bundle (`--sig <file>`, default
`<bundle>.minisig`; `--registry-url`, `--pubkey` repeatable; `--json`) and
caches verified submissions as trusted secondary ranking evidence.

### `llmmgr optimize <model>`

Use a local model. The optimizer runs streaming chat benchmarks for the
selected engine and profile combinations. Check `engine list --json` before
running. The default search enumerates managed builds, including inactive
versions, independently of normal automatic selection. Use `bench` for
specific variants, backends, individual runtime flags or `--no-save`.
For `external:<name>`, incompatible profiles are removed before ranking.
Check stderr for skipped named profiles. The command fails if none qualify.

| Flag | Meaning |
| --- | --- |
| `--goal` | `balanced` (default) \| `throughput` \| `latency` \| `memory` |
| `--profiles` | Comma-separated names replace the two built-ins (engine defaults and flash attention enabled) |
| `--engine` / `--engine-bin` | Managed builds (`auto`), a family, `external:<name>` or an absolute binary path |
| `--startup-timeout` | Override server startup timeout |
| `--prompt-tokens` / `--gen-tokens` / `--runs` / `--warmup` | Measurement shape (defaults 32/32/2/1) |
| `--save-profile <name>` | Create or replace a profile with winning runtime options. Engine selection remains separate. |
| `--force` | Re-measure all candidates. A change in run or warmup count alone can reuse cached results. |
| `--json` | Check `ranked`, optional `recommended` and `failures`. Exit 0 is possible with no successful measurements. |

## `llmmgr tui`

Interactive terminal UI flags include `--tab` (dashboard, models,
hub, infer, downloads, engines, catalog, aliases, profiles, logs, bench,
config; unknown tab exits 2), `--no-mouse`, `--registry-url`, `--channel`,
`--pubkey`. Full guide: `docs/tui.md`.
