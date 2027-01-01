# Configuration

## Local state & layout (XDG)

| Path (default) | Contents |
| --- | --- |
| `~/.local/state/llm-manager/knownRecipes.json` | known engine build recipes, source pins, revisions |
| `~/.local/state/llm-manager/downloadableModels.json` | router-allowed downloadable-model catalog |
| `~/.local/state/llm-manager/modelInventory.json` | local model file sets, hashes, GGUF metadata |
| `~/.local/state/llm-manager/engineList.json` | verified engines from signed registry snapshots |
| `~/.local/state/llm-manager/engineInventory.json` | installed/built engines, active & last-known-good pointers, leases |
| `~/.config/llm-manager/` | `config.toml`, `aliases.toml`, `profiles.toml`, `external-engines.toml`, optional private `credentials.toml` |
| `~/.local/share/llm-manager/` | `models/`, `engines/` |
| `~/.cache/llm-manager/` | `downloads/`, `indexes/`, `benchmarks/`, `tui-sessions.json`, `symlink-verify.json` |

All XDG bases are honored (`XDG_STATE_HOME`, `XDG_CONFIG_HOME`,
`XDG_DATA_HOME`, `XDG_CACHE_HOME`). Locks live in `state/locks/`, engine logs
in `state/logs/`.

`tui-sessions.json` lets the TUI reattach to running sessions.
`symlink-verify.json` records successful [linked file checks](model-management.md#why-a-linked-model-may-need-another-check).
Removing it triggers a fresh read of each large linked file on next use.

## config.toml

Create `$XDG_CONFIG_HOME/llm-manager/config.toml` (normally `~/.config/llm-manager/config.toml`). Missing keys inherit defaults. Unknown keys and unsupported schema versions fail validation. Explicit CLI settings override the corresponding configuration values.

```toml
schema = 1

[cluster]
role = "standalone"
# For a master or mesh node, set prefix_worker_models = true to expose each worker separately.
# Set replicate_on_busy = true to start another copy for a busy shared ID.
# For role = "mesh", set mesh_peers = "http://10.0.0.11:8080,http://10.0.0.12:8080"
# For role = "worker", also set join = "http://10.0.0.10:8080"

[router]
bind = "127.0.0.1:8080"
max_loaded = 1
idle_ttl_seconds = 300
api_key_env = "LLMGR_ROUTER_API_KEY"
load_timeout_seconds = 0
startup_timeout_seconds = 0
orphan_load_grace_seconds = 0
min_residency_seconds = 0
max_queue = 0
max_body_mb = 0
placement_policy = "single-first"

[engine]
channel = "stable"
registry_url = "https://mavericm1.github.io/llm-manager/registry/v1"

[download]
# hf_endpoint = "https://huggingface.co"  # Set only to override HF_ENDPOINT.
token_env = "HF_TOKEN"
concurrent = 4

[paths]
# models_dir = "/mnt/ssd/models"
```

The timeout and capacity overrides below use zero to select defaults.

| Router field | Effective default | Purpose |
| --- | --- | --- |
| `load_timeout_seconds` | 420 s | Client wait for engine readiness or a free parallel slot |
| `startup_timeout_seconds` | Larger of 300 s and load timeout | Engine readiness deadline |
| `orphan_load_grace_seconds` | 30 s | Allow a client to retry an abandoned load. Negative disables the grace period. |
| `min_residency_seconds` | 10 s | Minimum residence before switching workloads |
| `max_queue` | 32 | Waiting requests |
| `max_body_mb` | 16 MiB | Individual request limit |

With both timeouts at zero, the router and managed engine supervisor allow
seven minutes for a cold start. An explicit startup timeout can shorten
the engine deadline. Setting a longer load timeout explicitly extends it.
Direct runs and benchmarks keep their own startup deadlines.

For [external engines](external-engines.md#health-checks), `llmmgr serve` uses
`health.startup_timeout` (default `180s`) unless you pass a positive
`--startup-timeout`. When starting the router from the TUI, a positive
Dashboard (`S`) `startup-timeout` overrides the engine deadline. If left blank,
a positive `router.startup_timeout_seconds` also overrides it in the TUI.
A longer, explicitly configured load timeout can raise that override.
`load_timeout_seconds` limits the total wait for engine readiness and a free parallel slot.

OpenAI Responses, Anthropic Messages and token counting share these limits, the resident pool and the existing router credential. Both Anthropic POST routes also accept that key in `x-api-key`. Use one authentication header per request. No extra configuration enables an unsupported engine route. Check [native API discovery and client examples](native-apis.md) before configuring clients.

Choose `single-first`, `tensor-split` or `cpu-only` for placement. Engine channels are `stable` and `experimental`. `engine.registry_url` and `download.hf_endpoint` require HTTPS. The token and API key fields name environment variables (note that the historical default `router.api_key_env` is `LLMGR_ROUTER_API_KEY` with one `M`, while the direct CLI fallback is `LLMMGR_API_KEY` with two `M`s; `LLMMGR_ROUTER_API_KEY` is also accepted when `api_key_env` is left at its default). Keep secret values outside `config.toml`.

Optional absolute directory overrides are `data_dir`, `models_dir`, `engines_dir`, `cache_dir`, `state_dir` and `logs_dir`. Changing a path does not migrate files. Stop the manager and move the corresponding data before switching paths.

## Cluster settings

The default role is `standalone`. For [mesh mode](cluster.md#mesh-mode), set `role = "mesh"` and use `mesh_peers` for a comma-separated list of the other nodes’ origins. Use `master` to combine offers or `worker`
to register with a master. Set `cluster.join` only for a worker. Use an HTTP
or HTTPS origin, such as `http://10.0.0.10:8080`, without credentials, a
path, query or fragment. An explicit port must be 1–65535. A secure join
URL alone cannot protect callbacks and forwarded requests, which use HTTP.
See [cluster network requirements](cluster.md#start-a-cluster).

## credentials.toml

Both router credentials default to empty. To save them, use **Config → C** in the TUI or create `credentials.toml` beside `config.toml`. The file contains plaintext. Keep it private (mode `0600`), exclude it from shared backups and replace the example values before starting a router.

```toml
router_api_key = "replace-with-this-routers-client-key"
cluster_token = "replace-with-the-shared-cluster-secret"
```

Each setting is optional. This file has no `schema` field. Unknown keys or
invalid TOML prevent startup and monitoring even with environment overrides.
Repair the file privately before reopening the editor.

A one-time launch value takes priority, followed by the environment and then the saved value. The router key uses the environment variables above. The cluster token uses `LLMMGR_CLUSTER_TOKEN`. Clearing a masked field in **Config → C** removes the saved value. It leaves any environment override in effect. Restart the router after changes.

A loopback-only [cluster](cluster.md) can run without either credential. Any local process can then register as a worker, so use a token on shared hosts. For non-loopback listeners, including wildcard addresses, the router warns and refuses startup without a client API key. Any clustered router on such a listener also needs a distinct shared token. Nodes advertising to a non-loopback destination always require the token.

## aliases.toml & profiles.toml

Both optional files live beside `config.toml` under `$XDG_CONFIG_HOME/llm-manager/` and require `schema = 1`:

```toml
# aliases.toml — short names expanded before HF ref parsing
schema = 1

[alias."qwen3:8b"]
hf_ref = "hf:Qwen/Qwen3-8B-GGUF"
quant = "q4_k_m"
description = "Qwen3 8B Q4_K_M"
```

```toml
# profiles.toml — named runtime profiles (manage with `llmmgr profile set/show/list/rm`)
schema = 1

[profiles.gpu-8k]
description = "GPU 8k context"

[profiles.gpu-8k.options]
context_size = 8192
gpu_layers = -1        # -1 = all layers, 0 = CPU only, N > 0 = N layers
flash_attention = true
kv_cache_type_k = "q8_0" # f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1, sjkvarn4
kv_cache_type_v = "q8_0"
parallel_slots = 2
batch_size = 512
# threads = 8
# embeddings = false
# vision = false
# extra_args = []
```

## external-engines.toml

Create `$XDG_CONFIG_HOME/llm-manager/external-engines.toml` (normally `~/.config/llm-manager/external-engines.toml`) to register user-managed local HTTP inference servers (custom `llama.cpp` forks, `vLLM`/`SGLang` virtual environments, local `mistral.rs` builds, etc.) under the explicit `external:<name>` namespace. The file requires `schema = 1`, rejects unknown keys and duplicate engine tables, forbids secret/loader/proxy overrides in `[environment]`, and is never auto-selected under `--engine auto`.

Validate changes with `llmmgr engine external validate` and inspect dry-run command expansion with `llmmgr engine external explain <name> <model-ref>`. See the [External Inference Engines guide](external-engines.md) for the complete schema v1 reference, placeholders, scheduling rules, and examples.

## Environment variables

| Variable | Purpose |
| --- | --- |
| `HF_TOKEN` | Hugging Face bearer token for gated repos (variable name configurable via `download.token_env`) |
| `HF_ENDPOINT` | HTTPS Hub mirror for search, quant listings and pulls. An explicit `download.hf_endpoint` wins, even when it names the public Hub. Clear the field in the TUI to use the environment again. An invalid environment value blocks Hub requests. Local inventory, benchmarks and serving stay available. |
| `LLMMGR_API_KEY` | Router bearer key (precedence: `--api-key` → `LLMMGR_API_KEY` → `router.api_key_env` / `LLMGR_ROUTER_API_KEY` → `LLMMGR_ROUTER_API_KEY` → `credentials.toml`) |
| `LLMMGR_CLUSTER_TOKEN` | Shared registration secret, overrides `cluster_token` in `credentials.toml` |
| `LLMMGR_TRUSTED_PUBKEY` | Extra trusted Minisign public key path or inline key (same as `--pubkey`) |
| `LLMMGR_REPO_ROOT` | Default repository checkout root for `llmmgr engine build` (`scripts/build-engine.sh`) |
| `NIX_LD`, `NIX_GLIBC_LIB`, `NIX_GCC_LIB`, `NIX_VULKAN_LIB` | Optional [NixOS runtime-library hints](nixos.md#prebuilt-engines) used by the automatic `prebuilt-upstream` compatibility patch |
| `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_STATE_HOME`, `XDG_CACHE_HOME` | Standard XDG base directory overrides |

Use [profiles](workflows.md#profiles-and-benchmarks) for per-workload settings. Explicit run flags override the selected profile. See the [store contract](contracts/store-layout.md) for JSON field definitions.
