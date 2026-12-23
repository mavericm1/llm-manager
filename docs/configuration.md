# Configuration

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

## config.toml

Create `$XDG_CONFIG_HOME/llm-manager/config.toml` (normally `~/.config/llm-manager/config.toml`). Missing keys inherit defaults. Unknown keys and unsupported schema versions fail validation. Explicit CLI settings override the corresponding configuration values.

```toml
schema = 1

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
hf_endpoint = "https://huggingface.co"
token_env = "HF_TOKEN"
concurrent = 4

[paths]
# models_dir = "/mnt/ssd/models"
```

The timeout and capacity overrides below use zero to select defaults.

| Router field | Effective default | Purpose |
| --- | --- | --- |
| `load_timeout_seconds` | 180 s | Client wait for a cold model |
| `startup_timeout_seconds` | Larger of 300 s and load timeout | Engine readiness deadline |
| `orphan_load_grace_seconds` | 30 s | Allow a client to retry an abandoned load. Negative disables the grace period. |
| `min_residency_seconds` | 10 s | Minimum residence before switching workloads |
| `max_queue` | 32 | Waiting requests |
| `max_body_mb` | 16 MiB | Individual request limit |

Choose `single-first`, `tensor-split` or `cpu-only` for placement. Engine channels are `stable` and `experimental`. Both remote URLs require HTTPS. The token and API key fields name environment variables. Keep their values outside TOML.

Optional absolute directory overrides are `data_dir`, `models_dir`, `engines_dir`, `cache_dir`, `state_dir` and `logs_dir`. Changing a path does not migrate files. Stop the manager and move the corresponding data before switching paths.

Use [profiles](quickstart.md) for per-workload settings. Explicit run flags override the selected profile. See the [store contract](contracts/store-layout.md) for JSON field definitions.
