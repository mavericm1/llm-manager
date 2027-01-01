# Configuration & state reference (verified against source)

Keep secrets out of `config.toml` and the JSON state files. Use environment
variables for Hugging Face tokens. Router keys and cluster tokens may also
come from private `credentials.toml`. See [cluster operations](cluster.md)
for setup and diagnostics.

## XDG layout

| Base (default) | Directory | Contents |
| --- | --- | --- |
| `$XDG_CONFIG_HOME` → `~/.config/llm-manager/` | config home | `config.toml`, `aliases.toml`, `profiles.toml`, `external-engines.toml`, optional private `credentials.toml` (`0600`) |
| `$XDG_DATA_HOME` → `~/.local/share/llm-manager/` | data home | `models/`, `engines/` |
| `$XDG_STATE_HOME` → `~/.local/state/llm-manager/` | state home | the five JSON files, `locks/`, `logs/` |
| `$XDG_CACHE_HOME` → `~/.cache/llm-manager/` | cache home | `downloads/`, `indexes/`, `benchmarks/`, `tui-sessions.json`, `symlink-verify.json` |

The TUI uses `tui-sessions.json` to reattach to live sessions after checking
the PID and process start time. `symlink-verify.json` lets the router and
TUI reuse SHA-256 checks for linked files of at least 16 MiB while the file
identity and recorded digest match. Deleting that cache triggers rechecks.

Use `llmmgr bench list --json` to inspect local measurements cached in
`<cache>/benchmarks/records.json`. Verified community imports use
`<cache>/benchmarks/community.json`. Both follow `paths.cache_dir` and
are separate from the five state files.

All four XDG bases are honored. `config.toml` may additionally override
storage paths (see `[paths]` below) — the **config home is never
overridable** so `config.toml` itself stays locatable.

In Docker (`ghcr.io/mavericm1/llm-manager`): everything lives under a single
persistent `/data` volume (`/data/config`, `/data/share`, `/data/state`,
`/data/cache` → the XDG bases), container user `llmmgr` UID/GID `10001`.

## `config.toml` (`<config>/config.toml`)

Use `schema = 1` in `config.toml`. Unknown keys and invalid values are rejected.

```toml
schema = 1

[cluster]
role = "standalone"            # "standalone" (default) | "master" | "worker" | "mesh"
# mesh_peers = "http://10.0.0.11:8080,http://10.0.0.12:8080"  # mesh only
prefix_worker_models = false   # master or mesh, expose hostname-tag/model IDs
replicate_on_busy = false      # master or mesh, start another copy for a busy shared ID
# join = "http://10.0.0.10:8080"  # required when role = "worker"; forbidden otherwise

[router]
bind = "127.0.0.1:8080"        # host:port; default "127.0.0.1:8080"
max_loaded = 1                 # concurrently resident models; >= 1; default 1
idle_ttl_seconds = 300         # idle engine unload TTL; >= 0; default 300 (5m)
api_key_env = "LLMGR_ROUTER_API_KEY"   # env var NAME holding the bearer key
# Optional overrides (0 / "" = unset, use built-in default; CLI flags win):
load_timeout_seconds = 0       # wait for engine readiness or a free slot, default 420 seconds (7m)
startup_timeout_seconds = 0    # engine startup readiness bound; >= 0; default max(300s, load_timeout)
orphan_load_grace_seconds = 0  # orphaned cold-load grace; default 30s (<0 disables)
min_residency_seconds = 0      # minimum resident time before switch; >= 0; default 10s
max_queue = 0                  # maximum queued waiters; >= 0; default 32
max_body_mb = 0                # per-request body limit in MiB; >= 0; default 16
placement_policy = ""          # "" | "single-first" | "tensor-split" | "cpu-only"

[engine]
channel = "stable"             # "stable" (default) | "experimental"
registry_url = "https://mavericm1.github.io/llm-manager/registry/v1"  # must be https://

[download]
# hf_endpoint = "https://huggingface.co"  # Set only to override HF_ENDPOINT with an HTTPS URL.
token_env = "HF_TOKEN"                   # env var NAME for the HF token
concurrent = 4                           # concurrent file transfers; >= 1

[paths]                                 # ALL optional; empty = XDG default;
data_dir = ""                           # absolute or ~/... path (leading ~
models_dir = ""                         # expands), no control characters
engines_dir = ""
cache_dir = ""
state_dir = ""
logs_dir = ""
```

Precedence for `serve`: CLI flags > `config.toml [router]` / `[cluster]` > documented
defaults (`127.0.0.1:8080`, `max_loaded 1`, `idle_ttl 300s`, `cluster.role = "standalone"`).

## `credentials.toml` (`<config>/credentials.toml`)

Optional private credential store (mode `0600`, written atomically by the TUI
**Config → C** editor or created manually). Strict TOML with no `schema` field;
unknown keys or malformed TOML block `serve`, `cluster status` and the TUI
credential editor even if environment overrides exist. Repair the file
privately. Do not print its contents.

```toml
router_api_key = ""   # optional router bearer key default
cluster_token = ""    # optional shared cluster secret default (must differ from router_api_key)
```

Launch overrides take precedence over the environment, then saved defaults.
For the API key check `LLMMGR_API_KEY`, then the variable named by
`router.api_key_env`. Only the default name `LLMGR_ROUTER_API_KEY` permits
the fallback `LLMMGR_ROUTER_API_KEY`. Use `LLMMGR_CLUSTER_TOKEN` for the
shared token. There is no CLI `--cluster-token` flag.
Loopback-only standalone and cluster routers allow empty credentials;
non-loopback binds require a router API key, and non-loopback cluster
listeners or nodes advertising to non-loopback peers also require a distinct
cluster token.

## `external-engines.toml` (`<config>/external-engines.toml`)

Optional `schema = 1` file for trusted, user-maintained local foreground
HTTP servers. Maintain it separately from the signed engine inventory. Use
the TUI editor or merge into the existing file, preserving other definitions.
Keep credentials out of arguments and environment values. The TUI saves
with mode `0600`. Unknown keys invalidate the file.

- Each `[engines.<name>]` needs an absolute `executable`, `formats`
  (`gguf` or `safetensors`) and `backend` (`cpu`, `cuda`, `vulkan`, `sycl`,
  `rocm` or `metal`). Use a distinct local name like `my-llama`. Managed
  engine names are reserved.
- Include `${HOST}`, `${PORT}` and the model in unconditional `args` or
  `environment`. Use `${MODEL_PATH}` for GGUF and `${MODEL_DIR}` for a
  safetensors snapshot. Templates expand once without a shell.
- Declare at least one supported endpoint under `[engines.<name>.capabilities]`.
  Set `health.path` and `health.startup_timeout` if the server differs from
  `/health` and `180s`. The default ready and loading codes are 200 and 503.
- `defaults` can supply `context_size`, `gpu_layers`, `threads`, `batch_size`
  and `parallel_slots` below profile and explicit workload settings. Wire
  these options to the command, often via `[[engines.<name>.optional_args]]`.
  External definitions reject explicit `--flash-attention=false`, KV cache
  type overrides and arbitrary `--extra-arg` values.
- Run `llmmgr engine external validate --json` and then
  `llmmgr engine external explain <name> <local-ref> --json` before launch.
  The identity digest includes the definition, resolved executable path
  and executable hash. It cannot track changes to imported Python packages.

## `aliases.toml` (`<config>/aliases.toml`)

User-defined short names for Hub references. Authoritative for user names;
`modelInventory.json` stores resolved alias mappings as a convenience.

```toml
schema = 1

[alias.qwen3]
hf_ref = "hf:Qwen/Qwen3-8B-GGUF"   # REQUIRED, must start with "hf:",
                                    # must contain <org>/<repo>, optional
                                    # [:<quant>][@<rev>]
quant = "q4_k_m"                    # optional; MUST be lowercase
description = "my daily driver"     # optional free text
```

Alias names must be safe path segments (no `/`, `\`, whitespace, control
characters, excluding `.` and `..`). Hub resolution for `pull` and `quants`
uses this file. Local lookup for `inspect`, `rm`, `bench` and `optimize`
uses aliases recorded on installed sets. Adding a TOML alias alone does
not rename a local set. `run` tries local lookup first and can pull on a miss.
`llmmgr import --alias <name>` (repeatable) records aliases directly on the
imported set. For an unambiguous benchmark, use the full set digest.

## `profiles.toml` (`<config>/profiles.toml`)

Named runtime profiles (managed via `llmmgr profile set/show/list/rm`).
Names must match `^[A-Za-z0-9][A-Za-z0-9._-]*$`.

```toml
schema = 1

[profiles.coder-fast]
description = "coding workload, full GPU offload"
updated_at = "2026-12-21T00:00:00Z"    # stamped by `profile set`

[profiles.coder-fast.options]
context_size = 16384        # int, 0 = engine default
threads = 8                 # int, 0 = engine default
gpu_layers = -1             # -1 = all, 0 = CPU only, positive = layer count
parallel_slots = 4          # int, 0 = engine default
batch_size = 0              # int, 0 = engine default
flash_attention = true      # true or false
kv_cache_type_k = "q8_0"    # "" | f32 | f16 | bf16 | q8_0 | q5_1 | q5_0 | q4_1 | q4_0 | iq4_nl | sjkvarn4
kv_cache_type_v = "q8_0"    # same vocabulary
embeddings = false          # request an embeddings-capable workload
vision = false              # external safetensors vision can work without mmproj
extra_args = ["--no-mmap"]  # array of engine arguments
```

Omit `gpu_layers` and `flash_attention` to use engine defaults. TOML has
no `null` value. Unknown KV-cache types or out-of-range values fail the
whole profile file load.

Use `llmmgr profile set` with `--spec-type` and, when needed, `--draft-model`
(an absolute path). These map to `--spec-type` and `--spec-draft-model`
inside `extra_args` in profiles and catalog entries. There are no separate
`spec_type` or `draft_model` keys. Embedded MTP can use `--spec-type draft-mtp`
without a draft file.

## `downloadableModels.json` — the router catalog (state file #2)

Manage `<state>/downloadableModels.json` through `llmmgr catalog add/list/rm`,
`llmmgr import --catalog` or the TUI Catalog tab. Avoid manual edits.
`catalog add --profile` copies the merged options into the entry. After
changing a named profile, reapply it with the full catalog settings and
reload the running router to pick up the change.

```json
{
  "schema": 1,
  "models": {
    "qwen3-8b": {
      "id": "qwen3-8b",
      "hf_ref": "hf:Qwen/Qwen3-8B-GGUF:Q4_K_M",
      "quant": "q4_k_m",
      "revision": "",
      "description": "",
      "engine_policy": "auto",
      "runtime_options": {
        "context_size": 8192,
        "threads": 0,
        "gpu_layers": null,
        "parallel_slots": 0,
        "batch_size": 0,
        "flash_attention": null,
        "kv_cache_type_k": "",
        "kv_cache_type_v": "",
        "embeddings": false,
        "vision": false,
        "extra_args": null
      },
      "capabilities": ["chat"],
      "router_exposed": true,
      "updated_at": "2026-12-21T00:00:00Z"
    }
  }
}
```

### Catalog validation and runtime resolution

- Map key **must equal** `id`.
- `hf_ref` must be one of: `hf:<org>/<repo>[:<quant>][@<rev>]`,
  `local:<repo>[:<quant>][@<rev>]` (single safe segment repo), or
  `sha256:<64-hex lowercase set digest>`.
- `quant` must be lowercase when non-empty.
- `engine_policy` selects managed engines via `""`, `"auto"`, `"<family>"`
  or `"<family>/<variant>"`. Use `"external:<name>"` to require a named
  server from `external-engines.toml`. An unavailable server keeps the
  entry unprovisioned.
- `runtime_options`: the exact keys above (plus optional
  `profile_fingerprint`, 64-char lowercase hex). Unknown keys, wrong types
  or malformed values keep the entry **registered but unprovisioned** with
  an actionable reason — `serve` never crashes on one bad entry. `null`
  `gpu_layers`/`flash_attention`/`extra_args` mean "engine default".
- `router_exposed: false` (`catalog add --no-router`) → entry stays in the
  file but is NEVER served on the router HTTP API.
- `capabilities` contains informational tags. The router derives supported
  routes from the resolved model, engine build, adapter and runtime options.
  Check `llmmgr catalog list --endpoints --json` for POST paths and
  `llmmgr catalog list --operations --json` for other operations. These
  resolve locally. Check `endpoints` and `operations` on `GET /v1/models`
  for the running router. These fields are computed during discovery.

## The five JSON state files (never an embedded DB)

All under `<state>` (default `~/.local/state/llm-manager/`), each with
`"schema": 1` (unknown versions fail loudly). Write discipline: read-modify-
write under per-file `flock` (`<state>/locks/<name>.lock`) → sibling `.tmp`
→ `fsync` → atomic `rename` → `fsync` dir. Deterministic multi-file lock
order: `knownRecipes` → `downloadableModels` → `modelInventory` →
`engineList` → `engineInventory`. Locks are never held across network I/O.

**Inspect read-only (`jq`/`cat`) freely; never hand-write while `llmmgr`
runs — use the CLI commands below.**

### 1. `knownRecipes.json` — engine recipes

`{"schema":1,"recipes":{"<name>/<variant>":{...}}}` — per recipe: `name`,
`variant`, `mode` (`build`|`prebuilt`), `revision` (>=1),
`upstream_version`, `commit`, `recipe_sha256`, `updated_at`, and
`compatibility`: `os` (`linux`|`darwin`), `arch` (`x86_64`|`aarch64`),
`backend` (`cpu`|`cuda`|`vulkan`|`sycl`|`rocm`|`metal`, also `hip` in
some managed Python records), `linkage` (`fully-static`|`driver-dependent`|
`prebuilt-upstream`|`managed-python`), `cpu_features[]`, `formats[]`,
`glibc_min` (required for driver-dependent/prebuilt-upstream/managed-python on
Linux, absent for fully-static/darwin), `cuda{toolkit_version,
min_driver_version,sm_targets[],ptx_targets[]}` (iff backend=cuda),
`vulkan{min_api_version,loader_discovery}` (iff backend=vulkan),
`sycl{runtime_version,loader_discovery}` (native SYCL),
`rocm{runtime_version,gfx_targets[]}` (backend=rocm). Managed Python
records for `hip` or `sycl` without a native block use `gpu_targets[]`.
`engine recipes` syncs this file by default. Use `engine recipes --no-sync`
for read-only discovery.

### 2. `downloadableModels.json` — router catalog

See the section above.

### 3. `modelInventory.json` — local model sets

`{"schema":1,"sets":{"<set_digest>":{...}}}` — per set: `set_digest`
(deterministic digest of the canonical member encoding; map key must
equal it), `source`, `org`, `repo`, `revision`, `quant`, `format`, `origin`
(`hub`|`import-copy`|`import-symlink`), `base_dir`,
`members[]` (`role`, `relative_path`, `size`, `sha256`, optional
`symlink_target`), `metadata` (`architecture`, `context_length`,
`quant_type`, `layer_count`, `kv_heads`, `head_dim`, `file_type`),
`aliases[]`, `verified_origin`, `created_at`, `last_used_at`. Member roles
include the model weights and the vision `mmproj` projector. Optional
`--companion` downloads such as draft files and LoRAs stay outside
`members[]` and leave the set digest unchanged. A `--companions-only`
pull does not create a runnable model set.

### 4. `engineList.json` — verified registry engines

`{"schema":1,"channels":{"stable"|"experimental":{...}}}` — per channel:
frozen history fields `last_snapshot`, `last_sha256`,
`known_revoked_sha256[]`, plus `published_at`, `expires`,
`snapshot_verified_at` and `artifacts[]` (full signed registry artifact
records: identity, compatibility block, `archive_format` (including
`"python-lock"` for `managed-python` vLLM entries published via
`snapshot-managed.json`), `sha256`/`executable_sha256`,
`urls[]`, optional `companions[]`, `provenance{recipe_sha256,
flake_lock_sha256?, sbom_sha256?, attestation_url?}`).

### 5. `engineInventory.json` — installed engines & leases

```json
{
  "schema": 1,
  "installs": {
    "<digest>": {
      "digest": "...", "executable_sha256": "...", "name": "llama.cpp",
      "variant": "prebuilt-cpu", "version": "...", "upstream_version": "...",
      "commit": "...", "recipe_revision": 1, "adapter": "llama-server",
      "adapter_version": 1, "executable": "llama-server",
      "executable_path": "<optional, relative to install_dir>",
      "install_dir": "...", "origin": "registry|local-build|prebuilt-upstream",
      "linkage": "...", "backend": "...", "installed_at": "...",
      "compatibility": { "...": "saved host requirements for offline checks" },
      "python_runtime_sha256": "<optional, managed-python only>",
      "python_input_sha256": ["<optional, managed-python revocation inputs>"]
    }
  },
  "pointers": {
    "<name>/<variant>": {
      "active_digest": "...",
      "last_known_good_digest": "...",
      "pinned_digest": ""
    }
  },
  "leases": [
    {
      "lease_id": "...", "workload_id": "...", "model_set_digest": "...",
      "engine_digest": "...", "pid": 1234, "proc_start_time": 0,
      "endpoint": "http://127.0.0.1:<port>", "state": "...",
      "created_at": "..."
    }
  ]
}
```

`pointers` keys are always `"<name>/<variant>"`; `active_digest` is what
new workloads select, `pinned_digest` blocks updates for that family,
`last_known_good_digest` powers `engine rollback`. Leases carry PID **plus
process start identity** so a recycled PID can never impersonate a live
engine (this is what `llmmgr ps` reconciles).

## Engine logs & locks

- `<state>/logs/<instance>.log` — one log per supervised instance
  (`llmmgr logs <instance>`, `logs prune`, `logs rm`).
- `<state>/locks/<name>.lock` — per-file flock files.
