# External Inference Engines (`external-engines.toml`)

External inference engine support lets you run and supervise your own local HTTP inference servers — such as a locally compiled `llama.cpp` or `ik_llama.cpp` fork, a self-managed `vLLM` or `SGLang` Python virtual environment, a custom `mistral.rs` build, or another OpenAI/Anthropic-compatible local server — through `llmmgr run`, `llmmgr catalog`, `llmmgr serve`, `llmmgr bench`, `llmmgr optimize`, and `llmmgr tui`.

External engines are **explicitly opt-in** under the `external:<name>` namespace. They are never treated as signed registry packages, never auto-selected by `--engine auto`, and never loaded from model directories or HTTP requests.

## Quickstart

1. Pick a local GGUF reference from `llmmgr list --json`. The examples call it
   `mymodel`. If needed, import a local file with
   `llmmgr import ./model.gguf --alias mymodel`.

2. Add the following definition to `$XDG_CONFIG_HOME/llm-manager/external-engines.toml`
   (default `~/.config/llm-manager/external-engines.toml`). Keep one top-level
   `schema = 1` and preserve any existing engines. Substitute your trusted
   CUDA server's absolute path. For a CPU build use `backend = "cpu"` and
   remove the GPU defaults and GPU argument groups. Adjust the example
   context lengths to fit your model and hardware.

```toml
schema = 1

[engines.my-llama]
description = "Locally compiled llama.cpp CUDA server"
executable = "/usr/local/bin/llama-server"
formats = ["gguf"]
backend = "cuda"
args = [
  "--model", "${MODEL_PATH}",
  "--host", "${HOST}",
  "--port", "${PORT}",
  "--alias", "${MODEL_ID}",
  "--no-webui",
]

[[engines.my-llama.optional_args]]
when = "context_size"
args = ["--ctx-size", "${CONTEXT_SIZE}"]

[[engines.my-llama.optional_args]]
when = "gpu_layers"
args = ["--n-gpu-layers", "${GPU_LAYERS}"]

[[engines.my-llama.optional_args]]
when = "main_gpu"
args = ["--main-gpu", "${MAIN_GPU}", "--split-mode", "none"]

[engines.my-llama.defaults]
context_size = 8192
gpu_layers = -1

[engines.my-llama.health]
path = "/health"
ready_status = [200]
loading_status = [503]
startup_timeout = "180s"

[engines.my-llama.capabilities]
chat_completions = true
completions = true
```

3. Validate the file and preview the workload. These commands inspect the
   executable without running it. Validation checks availability for enabled
   entries. A missing config counts as an empty file, so confirm that
   `my-llama` appears as `available`.

```sh
llmmgr engine external validate
llmmgr engine external list
llmmgr engine external explain my-llama mymodel --ctx 4096
```

4. Choose a foreground run or a router deployment. `run --explain` launches
   the server after printing the selection report and can pull a missing
   model. Stop it with Ctrl-C before switching to the router. Check that
   `mychat` is unused because `catalog add` replaces an existing entry.

```sh
# Direct foreground run
llmmgr run mymodel --engine external:my-llama --explain

# Expose through llmmgr serve
llmmgr catalog add mychat mymodel --engine-policy external:my-llama --ctx 8192
llmmgr catalog list --endpoints --json
llmmgr serve --host 127.0.0.1 --port 8080
```

An unavailable definition can still produce a saved catalog entry and a
warning. Verify `mychat` lists `/v1/chat/completions` locally, then check
`GET /v1/models` on the running router. In another terminal, send a chat
request using the public ID `mychat` to verify the binary actually serves
that route. These examples assume keyless loopback. See [authentication](operations.md)
if a key is configured.

```sh
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mychat","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

## File location and namespace rules

- **Location:** `$XDG_CONFIG_HOME/llm-manager/external-engines.toml` (defaults to `~/.config/llm-manager/external-engines.toml`). If the file does not exist, `llmmgr` treats it as an empty schema-1 configuration.
- **Namespace:** Always select an external engine explicitly with `external:<name>` (for example `--engine external:my-llama` or `--engine-policy external:my-llama`).
- **Never auto-selected:** `--engine auto` (and empty catalog `engine_policy`) only selects managed engines. External definitions are never consulted during automatic engine selection, and external resolution never queries the managed engine index or installs packages.
- **No variants:** External engines do not accept `--variant`. If `--backend` is also supplied, it must match the engine's configured `backend`.
- **Strict parsing:** Unknown TOML keys, missing `schema = 1`, and duplicate `[engines.<name>]` headers fail validation.

## Schema v1 reference

### Top-level document

| Key | Required | Type | Notes |
| --- | --- | --- | --- |
| `schema` | Yes | integer | Must be `1`. Omitting it fails validation. |
| `engines` | No | table map | Map of `[engines.<name>]` entries (maximum `128` engines). |

### Engine identifier rules (`<name>`)

- Must match `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$` (1–64 characters).
- Names are case-insensitively unique across the file.
- Reserved names that collide with policy keywords or managed engines are rejected: `auto`, `external`, `default`, `none`, `all`, `llama.cpp`, `prism-llama.cpp`, `llamampere`, `llama-cpp-turboquant`, `ik_llama.cpp`, `mistral.rs`, `seppia`, `vllm`, `stable-diffusion.cpp`, `llama-server`, `ik-llama-server`, `mistralrs`, `sd-server`.

### `[engines.<name>]`

| Field | Required | Type | Default | Constraints & notes |
| --- | --- | --- | --- | --- |
| `description` | No | string | `""` | Human-readable note (max 512 bytes, no control characters). |
| `enabled` | No | bool | `true` | Disabled engines stay visible in inspection with status `disabled` and cannot be launched. |
| `executable` | Yes | string | — | Clean canonical absolute path (no `..` or redundant separators). Must be a regular executable file when inspected or launched. |
| `working_directory` | No | string | inherit | Clean canonical absolute path. Must exist and be a directory when inspected or launched. |
| `formats` | Yes | `[]string` | — | Non-empty, deduplicated list of supported model formats: `"gguf"`, `"safetensors"`. |
| `backend` | Yes | string | — | Target compute backend: `"cpu"`, `"cuda"`, `"vulkan"`, `"sycl"`, `"rocm"`, or `"metal"`. |
| `upstream_model_id` | No | string | `""` | Fixed engine-facing model ID (max 256 bytes, no control chars). Overrides `${MODEL_ID}` and rewrites the top-level `"model"` field in proxied/bench requests. |
| `args` | No | `[]string` | — | Base argv passed to `executable` (max 256 items, max 4096 bytes each, no NUL bytes). Together with `environment`, must reference `${HOST}`, `${PORT}`, and `${MODEL_PATH}` or `${MODEL_DIR}`. |

### `[[engines.<name>.optional_args]]`

Repeatable array of tables (maximum `64` groups, maximum `256` total optional arguments across all groups). Each group is appended in declaration order only when its `when` condition is active.

| Field | Required | Type | Notes |
| --- | --- | --- | --- |
| `when` | Yes | string | One of the [12 supported `when` conditions](#optional_args-when-conditions). |
| `args` | Yes | `[]string` | Non-empty list of argv elements (max 4096 bytes each, no NUL bytes). Supports `${...}` placeholders. |

### `[engines.<name>.defaults]`

Engine-level default runtime options applied below explicit CLI/catalog options and named profiles.

| Field | Type | Default | Constraints |
| --- | --- | --- | --- |
| `context_size` | int | `0` (unset) | `>= 0` |
| `gpu_layers` | int | unset | `>= -1` (`-1` = all layers, `0` = CPU only; non-zero conflicts with `backend = "cpu"`) |
| `threads` | int | `0` (unset) | `>= 0` |
| `batch_size` | int | `0` (unset) | `>= 0` |
| `parallel_slots` | int | `0` (unset) | `>= 0` |

### `[engines.<name>.health]`

Native HTTP readiness polling against the supervisor-assigned loopback endpoint.

| Field | Type | Default | Constraints & notes |
| --- | --- | --- | --- |
| `path` | string | `"/health"` | Relative HTTP path starting with `/` (max 512 bytes; no `//`, `://`, `..` segments, whitespace, `#`, `\`, or control chars). |
| `ready_status` | `[]int` | `[200]` | HTTP status codes (100–599, excluding `3xx` redirects) indicating the server is ready. |
| `loading_status` | `[]int` | `[503]` | HTTP status codes (100–599, excluding `3xx` redirects) indicating the server is still loading. Must not overlap `ready_status`. |
| `startup_timeout` | string | `"180s"` | Go duration string (e.g. `"90s"`, `"5m"`). Bounded between `1s` and `30m`. |

### `[engines.<name>.capabilities]`

Operator-declared HTTP API routes supported by the external server. At least one endpoint capability must be `true`.

| Field | Type | Default | Mapped route / behavior |
| --- | --- | --- | --- |
| `chat_completions` | bool | `false` | `POST /v1/chat/completions` |
| `completions` | bool | `false` | `POST /v1/completions` |
| `embeddings` | bool | `false` | `POST /v1/embeddings` |
| `vision` | bool | `false` | Multimodal image input (requires at least one of `chat_completions`, `completions`, `responses`, or `anthropic_messages`) |
| `responses` | bool | `false` | `POST /v1/responses` (native OpenAI Responses) |
| `anthropic_messages` | bool | `false` | `POST /v1/messages` (native Anthropic Messages) |
| `anthropic_count_tokens` | bool | `false` | `POST /v1/messages/count_tokens` (native Anthropic token counting) |
| `image_generations` | bool | `false` | `POST /v1/images/generations` |
| `image_edits` | bool | `false` | `POST /v1/images/edits` |

### `[engines.<name>.environment]`

Optional `KEY = "VALUE"` map of environment variables added on top of the sanitized base environment (maximum `128` variables, key matching `^[A-Za-z_][A-Za-z0-9_]*$`, value max `8192` bytes, no control characters). Values support the same `${...}` placeholders as `args`. See [Environment variables and restrictions](#environment-variables-and-restrictions).

### `[engines.<name>.resources]`

Optional explicit scheduler resource budgets and GPU placement constraints.

| Field | Type | Default | Constraints & notes |
| --- | --- | --- | --- |
| `ram_mib` | int64 | `0` (unset) | `>= 0`. Host RAM budget in MiB (or host RAM overhead alongside a GPU workload). |
| `vram_mib` | int64 | `0` (unset) | `>= 0`. Device VRAM budget in MiB (`> 0` conflicts with `backend = "cpu"`). |
| `gpu_index` | int | unset | `>= 0`. Pins router placement to one GPU index (conflicts with `backend = "cpu"` and with conflicting hardcoded `CUDA_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES`/`ZE_AFFINITY_MASK`). For fixed CUDA placement also bind `${MAIN_GPU}` as described under [scheduling](#resource-scheduling-and-multi-gpu-placement). |
| `exclusive` | bool | unset | Overrides default exclusivity (`true` forces exclusive residency; `false` allows shared CUDA GPU ledger placement when `vram_mib` and enforceable GPU placement are configured). |

## Placeholders and `optional_args`

### Template expansion semantics

- Expansion happens in a **single left-to-right pass** with **no recursion** and **no shell interpolation**.
- Substituted values are never re-scanned for `${...}`.
- Arguments are passed directly to `execve` as discrete `argv` strings, so model paths containing spaces, quotes, Unicode characters, or shell metacharacters (`;`, `|`, `&`, `$(...)`, bare `$VAR`) are passed verbatim safely.
- Every `${` sequence in `args`, `optional_args`, or `environment` must be a valid `${KNOWN_NAME}` token from the allowlist below.
- If a required `args` or `environment` entry references a placeholder that has no value for the current workload (for example `${CONTEXT_SIZE}` with no CLI/profile/default value), `llmmgr` fails before spawning with an actionable error. Put optional flags under `[[engines.<name>.optional_args]]` instead.

### All 14 supported placeholders

| Placeholder | Value |
| --- | --- |
| `${HOST}` | Supervisor-assigned loopback IP address (e.g. `127.0.0.1`). Required in `args` or `environment`. |
| `${PORT}` | Supervisor-assigned ephemeral loopback port. Required in `args` or `environment`. |
| `${MODEL_PATH}` | Primary weights file path for GGUF workloads (including the first shard of a split GGUF set). Unset for `safetensors` workloads. |
| `${MODEL_DIR}` | Local snapshot directory containing `config.json` for `safetensors` workloads, or the model directory / weights parent directory for GGUF workloads. |
| `${MODEL_ID}` | Engine-facing model identifier: `upstream_model_id` if set, otherwise the public catalog/run model ID, otherwise the internal workload ID. |
| `${MMPROJ_PATH}` | Absolute path to the workload's multimodal projector (`mmproj`) file, when present. |
| `${CONTEXT_SIZE}` | Effective context length (positive integer), when configured. |
| `${GPU_LAYERS}` | Effective GPU layer offload count (`-1`, `0`, or `N > 0`), when configured. |
| `${THREADS}` | Effective CPU thread count (positive integer), when configured. |
| `${BATCH_SIZE}` | Effective batch size (positive integer), when configured. |
| `${PARALLEL_SLOTS}` | Effective concurrent slot / sequence count (positive integer), when configured. |
| `${MAIN_GPU}` | Assigned primary GPU index (from `resources.gpu_index`, a single-index device visibility env var, or router placement). |
| `${TENSOR_SPLIT}` | Comma-separated proportional GPU weight ratios (for example `0.50,0.50`) assigned by router multi-GPU placement. |
| `${DRAFT_MODEL_PATH}` | Validated speculative-decoding draft model path supplied via `--spec-type` / `--draft-model`. |

### `optional_args` `when` conditions

All 12 supported `when` identifiers:

| `when` value | Active when |
| --- | --- |
| `context_size` | Effective `context_size > 0` |
| `gpu_layers` | Effective `gpu_layers` is set (including `0` and `-1`) |
| `threads` | Effective `threads > 0` |
| `batch_size` | Effective `batch_size > 0` |
| `parallel_slots` | Effective `parallel_slots > 0` |
| `mmproj` | The resolved model set includes an `mmproj` projector member |
| `main_gpu` | A main GPU index is assigned (via `resources.gpu_index`, single-GPU visibility env, or router placement) |
| `tensor_split` | Router multi-GPU placement produces a tensor split across multiple GPUs |
| `draft_model_path` | A validated speculative-decoding draft model file path is provided |
| `embeddings` | Workload requests `--embeddings` **or** the external engine is embeddings-only (`capabilities.embeddings = true` with no generation endpoints) |
| `vision` | Workload requests `--vision` **or** the model set has an `mmproj` member and `capabilities.vision = true` |
| `flash_attention` | Workload explicitly requests `flash_attention = true` (`--flash-attention`) |

## Model formats

Schema v1 supports two model formats in `formats`:

- **`gguf`** — Single GGUF files and split GGUF sets (`-00001-of-0000N.gguf`). `${MODEL_PATH}` resolves to the primary shard; engines like `llama-server` discover sibling shards automatically. If the model set includes a multimodal projector, `${MMPROJ_PATH}` resolves to that projector and the `mmproj` `when` condition becomes active.
- **`safetensors`** — Local Hugging Face snapshot directories containing `config.json`, tokenizer files, and `.safetensors` weights/shards. `${MODEL_DIR}` resolves to the snapshot directory (and `${MODEL_PATH}` is not set). A `safetensors`-only engine definition cannot use `${MODEL_PATH}` without `${MODEL_DIR}`.

## Runtime option precedence and strict validation

Runtime options resolve in this order (highest precedence first):

1. Explicit CLI flags or persisted catalog entry options
2. Selected named profile (`profiles.toml`)
3. `[engines.<name>.defaults]` in `external-engines.toml`
4. Omitted (the external server's own built-in default applies)

`llmmgr` **never silently drops** an explicit runtime option that an external engine cannot represent:

- Use `llmmgr` flags `--ctx`, `--threads`, `--batch`, `--slots` and GPU offload `--gpu-layers`. Each requested value (except zero GPU layers on CPU) needs its placeholder in base `args`, `environment`, or an optional group with the matching `when`. For example, `--slots 2` supplies `${PARALLEL_SLOTS}` to the `parallel_slots` group, which can emit the upstream flag `--parallel 2`.
- `--flash-attention` needs a `flash_attention` group. A draft requires both `--spec-type` and `--draft-model` and a scoped `${DRAFT_MODEL_PATH}` placeholder. The template must supply any server-specific decoding mode.
- Requesting explicit `--flash-attention=false` is rejected as unrepresentable (the `flash_attention` `optional_args` condition only represents `true`; omit `--flash-attention` to use the external server's built-in default).
- Requesting `--embeddings` or `--vision` fails before spawn unless the matching capability is `true` under `[engines.<name>.capabilities]`.
- Requesting `--gpu-layers` with a non-zero value on `backend = "cpu"` fails before spawn.
- Requesting `--kv-cache-type-k` / `--kv-cache-type-v` is rejected for external engines (schema v1 has no KV-cache quantization placeholders; hardcode server-specific flags in `args` if needed).
- Combining `--engine external:<name>` with `--engine-bin` is rejected across `run`, `bench`, `optimize`, and the TUI (configure the binary path under `executable` in `external-engines.toml`).
- Arbitrary `--extra-arg` / `extra_args` values are rejected for external engines (except validated speculative-decoding draft-model arguments when `draft_model_path` is wired). Configure server-specific flags in `external-engines.toml`.

## Environment variables and restrictions

External engines launch with a **sanitized base environment** containing only `HOME` and `TMPDIR` (when non-empty), merged with `[engines.<name>.environment]`. Your shell's `PATH`, tokens, proxy settings, and dynamic-loader variables are **not** inherited automatically.

To prevent loader injection, shell hooks, proxy hijacking, and accidental secret persistence, `external-engines.toml` forbids:

- **Forbidden prefixes (case-insensitive):** `LD_*`, `DYLD_*`, `LLMMGR_*`, `LLMGR_*`.
- **Forbidden exact names (case-insensitive):** `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `BASH_ENV`, `ENV`, `IFS`, `SHELLOPTS`, `BASHOPTS`, `CDPATH`, `GLOBIGNORE`, `GCONV_PATH`, `GETCONF_DIR`, `HOSTALIASES`, `LOCALDOMAIN`, `LOCPATH`, `MALLOC_TRACE`, `NIS_PATH`, `NLSPATH`, `RESOLV_HOST_CONF`, `RES_OPTIONS`, `PYTHONSTARTUP`, `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `FTP_PROXY`.
- **Forbidden secret-looking keys (case-insensitive substring match):** any key containing `TOKEN`, `SECRET`, `PASSWORD`, `PASSWD`, `API_KEY`, `APIKEY`, `PRIVATE_KEY`, `BEARER`, `CREDENTIAL`, or `AUTH` is **rejected at validation time** based on the key name. Keep credentials out of arguments and environment values, which can appear in inspection output. As defense in depth, in-memory inspection and display helpers also redact values matching these key patterns as `<redacted>`.

When `llmmgr tui` saves or toggles `external-engines.toml`, the file is written atomically with `0600` (owner read/write only) permissions.

### Guidance for Python virtual environments (vLLM, SGLang, etc.)

Because `PATH` is not inherited from your shell, Python-based servers that invoke helper tools (such as a C compiler for Triton/TorchInductor or console scripts in the venv) typically need:

- `executable = "/abs/path/to/venv/bin/python"` (pointing directly at the venv's interpreter)
- `VIRTUAL_ENV = "/abs/path/to/venv"`
- `PATH = "/abs/path/to/venv/bin:/usr/bin:/bin"` (include the directories your server uses, such as `/run/current-system/sw/bin` on [NixOS](nixos.md))
- `HF_HUB_OFFLINE = "1"` so the server never phones home to Hugging Face when serving local snapshots
- Optional `PYTHONPATH` if your server package lives in an editable checkout
- Optional `CUDA_VISIBLE_DEVICES = "${MAIN_GPU}"` (or a pinned index matching `resources.gpu_index`) for GPU isolation

## Health checks

The engine or a worker in its process group must own the assigned listener
before the supervisor reports readiness. Keep the server in the foreground
and its workers in the same process group. On Linux the supervisor reads
the TCP socket tables and process descriptors under `/proc`. On macOS it
uses `/usr/sbin/lsof`. Startup fails if it cannot verify ownership. If a
different process takes the port, the supervisor retries with a fresh port.

The supervisor polls the external server for readiness using HTTP **`GET`** against `http://<loopback-host>:<port><health.path>`:

- **Loopback only:** Non-loopback endpoints are rejected.
- **No proxies, no redirects:** Environment proxies are disabled (`Proxy: nil`) and `3xx` redirects fail immediately rather than being followed (HTTP `3xx` codes are also rejected in `ready_status` and `loading_status`).
- **Bounded probes:** Each probe uses a 2-second dial timeout, 5-second total request timeout, and 64 KiB response body cap.
- **Status classification:**
  - Connection refused / dial error while starting → `loading` (keep polling until `startup_timeout`).
  - Status code in `health.ready_status` (default `[200]`) → `ready`.
  - Status code in `health.loading_status` (default `[503]`) → `loading`.
  - Any other HTTP status code (including `3xx`, `4xx`, or unlisted `5xx`) → `failed`.
- **Startup timeout** — `health.startup_timeout` (default `180s`, range `1s`–`30m`) sets the engine readiness deadline. Increase it for large models or slow Python cold starts.

A positive CLI `--startup-timeout` or TUI Run `startup-timeout` overrides
the engine deadline, including for detached runs. The TUI Bench and
Optimize forms use the engine deadline.
When launching the router from Dashboard (`S`), the TUI treats a positive
`startup-timeout` or, if omitted, a positive `router.startup_timeout_seconds`
as an override in both detached and in-process mode. See [router timeouts](configuration.md#configtoml).

## How the router uses declared capabilities

The router combines the declared capabilities with the resolved workload.
Check `llmmgr catalog list --endpoints --json` locally and `GET /v1/models`
on a running router. Schema v1 has no switches for reranking, audio, Realtime,
raw completion, infill or SD WebUI routes.

- `chat_completions`, `completions`, `image_generations` and `image_edits` declare the matching OpenAI-compatible routes.
- If a definition supports both text generation and embeddings, use a separate catalog ID with `--embeddings` to serve `/v1/embeddings`. That workload excludes chat, completions and native generation routes. A definition with embeddings and no text generation selects embedding mode automatically.
- `responses`, `anthropic_messages`, and `anthropic_count_tokens` enable native `POST /v1/responses`, `POST /v1/messages`, and `POST /v1/messages/count_tokens` forwarding (unless the workload is embeddings-only, in which case native generation routes are disabled).
- `vision = true` advertises multimodal input on `/v1/models` for provisioned `safetensors` models and for GGUF models with a non-audio-only `mmproj` projector.
- Streaming (`stream: true`) is enabled whenever any generation endpoint (`chat_completions`, `completions`, `responses`, or `anthropic_messages`) is declared.
- Tool definitions, tool calls, reasoning fields, and structured output parameters on declared generation routes are forwarded unchanged by the router, but whether they work depends entirely on the upstream server, flags, and model chat template.
- `upstream_model_id` decouples the public router model ID from the engine's internal model identifier: when set, `llmmgr` passes it as `${MODEL_ID}` at launch and rewrites the top-level `"model"` field in proxied HTTP requests and `llmmgr bench` requests.

> **Check each route with the selected model.** The operator declares capabilities in `external-engines.toml`. `llmmgr` does not probe upstream routes, verify tool-calling support, or guarantee model architecture compatibility (architecture compatibility is always reported as unverified). Declaring a route your external binary does not implement will forward traffic to that route and return the upstream server's error.

## Resource scheduling and multi-GPU placement

When running `llmmgr serve --max-loaded N` (`N > 1`), `llmmgr` derives a conservative scheduling policy for each external engine so managed-engine memory ledger accounting remains sound:

- **Explicit budgets (`resources.ram_mib`, `resources.vram_mib`):** Recorded as estimated memory requirements (`CertaintyEstimated`) for the router ledger. For ledger-tracked CUDA workloads, `ram_mib` overrides the default 256 MiB host RAM overhead. These budgets do not cap the process’s actual usage.
- **Tensor splitting:** Requires `${TENSOR_SPLIT}` in base arguments, the environment or a `when = "tensor_split"` group. When enabled and router placement spans multiple GPUs, the adapter exposes the primary index via `${MAIN_GPU}` and proportional ratios via `${TENSOR_SPLIT}`.
- **GPU pinning (`AllowedGPUs`):** Set `resources.gpu_index` **and** wire `${MAIN_GPU}` into base arguments, the environment or a `when = "main_gpu"` group. A fixed device visibility variable alone can affect the child process but does not pin the router ledger.
- **Per-backend scheduling policy:**
  - **`cpu`:** Ledger-tracked against host RAM using `resources.ram_mib` (or automatic workload estimate when unset). Set `resources.exclusive = true` to require full host exclusivity (`exclusive-all`).
  - **`metal`:** Ledger-tracked against Apple Silicon unified memory (`host-ram`) using `max(vram_mib, ram_mib)` (or automatic estimate). Set `resources.exclusive = true` for `exclusive-all`.
  - **`cuda`:**
    - `exclusive = true` reserves the entire router for this workload (`exclusive-all`). Omit the key for automatic placement. With no enforceable `${MAIN_GPU}` or `${TENSOR_SPLIT}` binding, the router also falls back to `exclusive-all`. A configured `gpu_index` specifically requires a `${MAIN_GPU}` binding, for example `CUDA_VISIBLE_DEVICES = "${MAIN_GPU}"`.
    - If GPU placement **is** enforceable and `resources.vram_mib > 0`, the router reserves the GPU using `vram_mib`. By default it uses **`exclusive-gpu`** (reserving one idle GPU exclusively); set `resources.exclusive = false` only if you want shared-GPU ledger-tracked co-residency with that VRAM budget.
    - If GPU placement **is** enforceable without `vram_mib`, GGUF workloads with complete header metadata (`LayerCount`, `KVHeads`, `HeadDim`) use **`exclusive-gpu`** with the automatic GGUF memory estimate; workloads lacking complete GGUF metadata (such as `safetensors` without `vram_mib`) fall back to **`exclusive-all`**.
  - **`vulkan`, `rocm`, `sycl`:** Always **`exclusive-all`** because per-device VRAM is untracked by the router ledger; isolating the external slot keeps managed-engine ledger accounting active for other models.

Use `llmmgr engine external explain <name> <model-ref>` to inspect the derived policy. Without a resource ledger, the router promotes `exclusive-gpu` to `exclusive-all`. A preview can show placeholders such as `<router-assigned-gpu>`. Direct `run`, `bench` and `optimize` have no router allocation, so give required placement fields fixed values or move placement arguments into optional groups.

## Deterministic workload identity and shared executables

Each resolved external engine gets a deterministic 64-character SHA-256 identity digest computed from:

1. The canonical configuration digest (engine name, executable path, working directory, backend, `upstream_model_id`, sorted formats, `args`, `optional_args`, `defaults`, effective `health`, declared `capabilities`, sorted `environment`, and `resources` — excluding ephemeral runtime ports).
2. The SHA-256 hash of the executable file on disk.
3. The symlink-resolved executable path.

Because this identity digest is part of the workload's residency key:

- Two external engines that share the same interpreter binary (for example `/usr/bin/python3` or the same venv `python` with different modules or flags for `vllm` and `sglang`) produce distinct digests and **never** collide or share a resident process.
- Changing a hashed setting or replacing the executable with different contents changes the digest. Editing a description or updating a Python package behind an unchanged interpreter can leave it unchanged. After upgrading a virtual environment, restart affected workloads and use `optimize --force` for fresh measurements.

## Security and trust boundaries

- **No binary verification or signing:** Unlike managed registry packages, `llmmgr` does not verify Minisign signatures, upstream checksums, or ELF linkage (`verify-elf`) for external executables. You are responsible for trusting and maintaining the binary or virtual environment you configure.
- **Local loopback only:** The external adapter refuses non-loopback bind hosts and refuses non-loopback health check targets.
- **No shell execution:** Arguments and environment values expand directly without invoking `/bin/sh`.
- **Process-group and worker cleanup:** External servers are spawned in their own process group (`Setpgid: true`) with the supervisor's worker-group watchdog enabled (and `Pdeathsig: SIGKILL` on Linux). Stopping a workload, crashing, or shutting down `llmmgr` sends `SIGTERM` to the entire process group, waits for the shutdown grace period, and escalates to `SIGKILL` — preventing orphaned vLLM/SGLang worker subprocesses.
- **Secret filtering and file permissions:** Secret-looking environment variable keys (`TOKEN`, `SECRET`, `PASSWORD`, `PASSWD`, `API_KEY`, `APIKEY`, `PRIVATE_KEY`, `BEARER`, `CREDENTIAL`, `AUTH`) and forbidden overrides are rejected at validation time, inherited shell secrets are stripped by the sanitized environment, and TUI-saved `external-engines.toml` files are written with `0600` permissions.

## Reload semantics and limitations

- **`SIGHUP` hot reload:** Sending `SIGHUP` to a running `llmmgr serve` process (or pressing `R` in `llmmgr tui`) re-reads `downloadableModels.json` and `external-engines.toml` using one external configuration snapshot for all catalog entries, updates the catalog and adapter registry, and prunes stale digest-pinned adapters no longer referenced by the catalog.
- **Last-known-good preservation:** If `external-engines.toml` contains a syntax or validation error on reload, `llmmgr serve` logs a non-fatal warning and keeps the previously working catalog and adapters active.
- **Unavailable definitions:** An absent file counts as an empty configuration. A removed, disabled or missing executable can leave a catalog ID unprovisioned after a successful reload. On initial startup, invalid external configuration causes a warning and leaves external entries unprovisioned. Check `GET /v1/models` after changes.
- **Existing running slots:** Active HTTP/SSE streams are never interrupted during reload. Running slots keep their digest-pinned immutable adapter until evicted or stopped. When the identity digest changes, new requests for the updated catalog entry start a fresh instance with the new configuration (evicting or draining the old slot according to scheduling rules).
- **v1 limitations (explicit non-goals):**
  - Local foreground HTTP servers only — no remote URLs, no daemonizing wrapper scripts.
  - No plugin ABI, no shell hooks, and no custom stop/reload commands.
  - No automatic HTTP capability probing or model architecture verification.
  - No `--engine auto` participation and no `--variant` selection.
  - No KV-cache quantization placeholders (`--kv-cache-type-k` / `--kv-cache-type-v`) and no explicit `--flash-attention=false` placeholder.
  - Supported formats are `gguf` and `safetensors` only.

## Comparison: Managed Engines vs External Engines vs `--engine-bin`

| Aspect | Managed Engines | External Engines (`external:<name>`) | `--engine-bin <path>` |
| --- | --- | --- | --- |
| Configuration | Signed registry, embedded recipes, or `engine build` | `$XDG_CONFIG_HOME/llm-manager/external-engines.toml` | Ad-hoc CLI flag on a single command |
| Verification | SHA-256 + Minisign (registry) / pinned recipe hashes + `verify-elf` | Operator-managed (no signature/linkage verification) | Operator-managed (no signature/linkage verification) |
| Selection | Automatic (`--engine auto`, except `vllm`) or explicit | Explicit only (`external:<name>`) | Explicit single-command bypass |
| Server types | Compiled-in Go adapters (`llama.cpp`, `ik_llama.cpp`, `mistral.rs`, `vllm`, `seppia`, `sd-server`, etc.) | Any local foreground HTTP server via declarative args/env/health | Uses the `sd-server` or `seppia` adapter for those binary names, otherwise `llama-server` |
| Router catalog & `serve` | Full support | Full support (`--engine-policy external:<name>`, `SIGHUP` reload) | Not persisted in catalog |
| `bench` / `optimize` / TUI | Full support | Full support (server-API `bench`, `optimize`, TUI Engines/Run/Catalog) | `run`, `bench` and `optimize` accept a binary path |
| Capabilities | Reviewed per adapter/version | Operator-declared assertions | Determined by the selected built-in adapter |

## CLI and TUI workflow

### CLI commands

```sh
# Validate external-engines.toml without launching anything
llmmgr engine external validate

# List all configured external engines and their local status (available/disabled/missing/invalid)
llmmgr engine external list
llmmgr engine external list --json

# Inspect one external engine (resolved symlink, SHA-256, identity digest, capabilities, health)
llmmgr engine external show my-llama
llmmgr engine external show my-llama --json

# Dry-run workload resolution, scheduling policy, and sanitized command/env expansion
llmmgr engine external explain my-llama mymodel --ctx 8192
llmmgr engine external explain my-llama mymodel --ctx 8192 --json

# Choose a foreground run or a router deployment. Stop it before benchmarking.
llmmgr run mymodel --engine external:my-llama --ctx 8192 --explain
llmmgr catalog add mychat mymodel --engine-policy external:my-llama --ctx 8192
llmmgr catalog list --endpoints --json
llmmgr serve --host 127.0.0.1 --port 8080
```

### Benchmark and tune an external engine

Use a local model and a server that declares `chat_completions = true` and
supports streaming `POST /v1/chat/completions`. External engines support the
server benchmark only. Omit `--llama-bench`, `--engine-bin` and `--variant`.
Use a positive `--startup-timeout` to override the engine's readiness deadline.

```sh
llmmgr bench mymodel --engine external:my-llama --ctx 8192 --json
llmmgr optimize mymodel --engine external:my-llama --goal throughput --force --json
```

With `bench --json`, read the record from stdout and check stderr for
warnings such as a context size above the trained length. Preview the same
settings with `engine external explain` and correct any unintended overrides.

A measured response must contain a nonempty `choices[].delta.content` and
end with `data: [DONE]`. Heartbeats and role updates do not start the token
measurement. If the server reports an error inside a stream, the benchmark
rejects the sample even when the HTTP status was 200.

The optimizer tests one external definition at a time. By default it tries
engine defaults and a flash-attention candidate. The quickstart definition
has no flash-attention group, so only defaults qualify. Use `--profiles a,b`
to replace the built-ins with existing profiles. The optimizer filters
unsupported combinations before measuring and reports skipped named profiles
on stderr. Inspect `ranked`, `failures` and `recommended` in the JSON report.
A saved profile holds runtime options. Keep selecting `--engine external:my-llama`
when reusing it.

Both `bench` and `optimize` fill unset profile options from
`[engines.<name>.defaults]` before computing the cache key. Explicit profile
values take precedence. With the same model, engine, hardware and token counts,
`optimize` can reuse a matching server benchmark. Use `--force` to remeasure.
Saved winning profiles include the inherited values, so later edits to the
engine defaults will not change those settings.

### TUI integration

- In the **Engines** tab (`5`), switch to the **External** view (`v` / `]`) to inspect (`Enter` / `i`), dry-run explain (`e`), add (`n`), edit (`E`), toggle enabled/disabled (`t`), or reload (`r`) definitions in `external-engines.toml` (never executes binaries).
- From any tab, open the command palette (`:` or `Ctrl+P`) and run **Add external engine** to create a new entry using starter presets (`custom`, `llama.cpp`, `vllm`, `sglang`, `mistral.rs`) with inline validation and atomic writes.
- In **Run** and **Catalog** add/edit forms, enter or pick `external:<name>` as the engine / engine policy.

## Example configurations

> **Note on examples:** All five configurations below are **illustrative templates** cross-checked against this repository's adapters (`llama`, `ikllama`, `mistralrs`, `vllm`) and upstream server documentation, not live-tested against every upstream release. Always verify exact flags against your installed binary (`<executable> --help`) and test with `llmmgr engine external validate` and `llmmgr engine external explain` before launching.

### 1. Locally compiled `llama.cpp` (`llama-server`) with GGUF + vision projector

```toml
schema = 1

[engines.local-llama]
description = "Locally compiled llama.cpp CUDA server (illustrative template)"
executable = "/opt/llama.cpp/build/bin/llama-server"
formats = ["gguf"]
backend = "cuda"
args = [
  "--model", "${MODEL_PATH}",
  "--host", "${HOST}",
  "--port", "${PORT}",
  "--alias", "${MODEL_ID}",
  "--no-webui",
]

[[engines.local-llama.optional_args]]
when = "mmproj"
args = ["--mmproj", "${MMPROJ_PATH}"]

[[engines.local-llama.optional_args]]
when = "context_size"
args = ["--ctx-size", "${CONTEXT_SIZE}"]

[[engines.local-llama.optional_args]]
when = "gpu_layers"
args = ["--n-gpu-layers", "${GPU_LAYERS}"]

[[engines.local-llama.optional_args]]
when = "threads"
args = ["--threads", "${THREADS}"]

[[engines.local-llama.optional_args]]
when = "batch_size"
args = ["--batch-size", "${BATCH_SIZE}"]

[[engines.local-llama.optional_args]]
when = "parallel_slots"
args = ["--parallel", "${PARALLEL_SLOTS}"]

[[engines.local-llama.optional_args]]
when = "flash_attention"
args = ["--flash-attn", "on"]

[[engines.local-llama.optional_args]]
when = "embeddings"
args = ["--embeddings"]

[[engines.local-llama.optional_args]]
when = "main_gpu"
args = ["--split-mode", "none", "--main-gpu", "${MAIN_GPU}"]

[[engines.local-llama.optional_args]]
when = "tensor_split"
args = ["--split-mode", "layer", "--tensor-split", "${TENSOR_SPLIT}"]

[engines.local-llama.defaults]
context_size = 8192
gpu_layers = -1

[engines.local-llama.health]
path = "/health"
ready_status = [200]
loading_status = [503]
startup_timeout = "180s"

[engines.local-llama.capabilities]
chat_completions = true
completions = true
embeddings = true
vision = true
responses = true
anthropic_messages = true
anthropic_count_tokens = true
```

*Note:* If you configure both `main_gpu` and `tensor_split` `optional_args` on `llama-server`, remember that multi-GPU placement sets both `${MAIN_GPU}` and `${TENSOR_SPLIT}` (`llama-server` uses the last `--split-mode` flag, so placing `tensor_split` after `main_gpu` ensures `--split-mode layer` wins).

### 2. Experimental `ik_llama.cpp` fork (`llama-server`)

`ik_llama.cpp` diverges from upstream `llama.cpp` on several flags (for example `--webui none` instead of `--no-webui`, and `--gpu-layers -1` requiring an integer rather than `"all"` — verified against `internal/engines/adapters/ikllama/adapter.go`):

```toml
schema = 1

[engines.custom-ikllama]
description = "Local ik_llama.cpp fork build (illustrative template)"
executable = "/opt/ik_llama.cpp/build/bin/llama-server"
formats = ["gguf"]
backend = "vulkan"
args = [
  "--model", "${MODEL_PATH}",
  "--host", "${HOST}",
  "--port", "${PORT}",
  "--alias", "${MODEL_ID}",
  "--webui", "none",
]

[[engines.custom-ikllama.optional_args]]
when = "mmproj"
args = ["--mmproj", "${MMPROJ_PATH}"]

[[engines.custom-ikllama.optional_args]]
when = "context_size"
args = ["--ctx-size", "${CONTEXT_SIZE}"]

[[engines.custom-ikllama.optional_args]]
when = "gpu_layers"
args = ["--gpu-layers", "${GPU_LAYERS}"]

[[engines.custom-ikllama.optional_args]]
when = "threads"
args = ["--threads", "${THREADS}"]

[[engines.custom-ikllama.optional_args]]
when = "batch_size"
args = ["--batch-size", "${BATCH_SIZE}"]

[[engines.custom-ikllama.optional_args]]
when = "parallel_slots"
args = ["--parallel", "${PARALLEL_SLOTS}"]

[[engines.custom-ikllama.optional_args]]
when = "flash_attention"
args = ["--flash-attn", "on"]

[engines.custom-ikllama.defaults]
context_size = 8192
gpu_layers = -1

[engines.custom-ikllama.health]
path = "/health"
ready_status = [200]
loading_status = [503]
startup_timeout = "180s"

[engines.custom-ikllama.capabilities]
chat_completions = true
completions = true
vision = true
```

### 3. User-managed `vLLM` Python virtual environment (safetensors)

Uses `python -m vllm.entrypoints.openai.api_server` serving a local safetensors snapshot (`${MODEL_DIR}`), with explicit `VIRTUAL_ENV`, `PATH`, `HF_HUB_OFFLINE`, and `CUDA_VISIBLE_DEVICES = "${MAIN_GPU}"`:

```toml
schema = 1

[engines.my-vllm]
description = "User-managed vLLM venv on CUDA (illustrative template)"
executable = "/opt/venvs/vllm/bin/python"
working_directory = "/opt/venvs/vllm"
formats = ["safetensors"]
backend = "cuda"
args = [
  "-m", "vllm.entrypoints.openai.api_server",
  "--model", "${MODEL_DIR}",
  "--host", "${HOST}",
  "--port", "${PORT}",
  "--served-model-name", "${MODEL_ID}",
  "--load-format", "safetensors",
  "--gpu-memory-utilization", "0.85",
  "--enforce-eager",
]

[[engines.my-vllm.optional_args]]
when = "context_size"
args = ["--max-model-len", "${CONTEXT_SIZE}"]

[[engines.my-vllm.optional_args]]
when = "parallel_slots"
args = ["--max-num-seqs", "${PARALLEL_SLOTS}"]

[[engines.my-vllm.optional_args]]
when = "batch_size"
args = ["--max-num-batched-tokens", "${BATCH_SIZE}"]

[engines.my-vllm.environment]
VIRTUAL_ENV = "/opt/venvs/vllm"
PATH = "/opt/venvs/vllm/bin:/usr/bin:/bin"
HF_HUB_OFFLINE = "1"
VLLM_NO_USAGE_STATS = "1"
DO_NOT_TRACK = "1"
CUDA_VISIBLE_DEVICES = "${MAIN_GPU}"

[engines.my-vllm.health]
path = "/health"
ready_status = [200]
loading_status = [503]
startup_timeout = "5m"

[engines.my-vllm.capabilities]
chat_completions = true
completions = true

[engines.my-vllm.resources]
vram_mib = 16384
gpu_index = 0
exclusive = true
```

*Tip:* Setting `resources.gpu_index = 0` alongside `CUDA_VISIBLE_DEVICES = "${MAIN_GPU}"` ensures `${MAIN_GPU}` resolves consistently in `explain`, `run`, `bench`, and `serve` (without `gpu_index`, `${MAIN_GPU}` is only populated when the `serve` router scheduler assigns a GPU). On vLLM builds that expose `/health_generate`, you can set `health.path = "/health_generate"` to verify generation readiness.

### 4. User-managed `SGLang` Python virtual environment (safetensors)

Uses `python -m sglang.launch_server` serving a local safetensors snapshot (`${MODEL_DIR}`) and polling `/ready` (or `/health` with `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION = "false"`):

```toml
schema = 1

[engines.my-sglang]
description = "User-managed SGLang venv on CUDA (illustrative template)"
executable = "/opt/venvs/sglang/bin/python"
working_directory = "/opt/venvs/sglang"
formats = ["safetensors"]
backend = "cuda"
args = [
  "-m", "sglang.launch_server",
  "--model-path", "${MODEL_DIR}",
  "--host", "${HOST}",
  "--port", "${PORT}",
  "--served-model-name", "${MODEL_ID}",
]

[engines.my-sglang.environment]
VIRTUAL_ENV = "/opt/venvs/sglang"
PATH = "/opt/venvs/sglang/bin:/usr/bin:/bin"
HF_HUB_OFFLINE = "1"
SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION = "false"
CUDA_VISIBLE_DEVICES = "${MAIN_GPU}"

[engines.my-sglang.health]
path = "/ready"
ready_status = [200]
loading_status = [503]
startup_timeout = "5m"

[engines.my-sglang.capabilities]
chat_completions = true
completions = true

[engines.my-sglang.resources]
vram_mib = 16384
gpu_index = 0
exclusive = true
```

### 5. Local `mistral.rs` (`mistralrs`) for safetensors chat, embeddings, and vision

`mistralrs` v0.9.5 exposes its loaded model under the fixed ID `"default"` on `/v1/models` (verified in `internal/engines/adapters/mistralrs/adapter.go`), so `upstream_model_id = "default"` lets `llmmgr` translate any public catalog model ID transparently:

```toml
schema = 1

[engines.local-mistralrs]
description = "Local mistralrs binary serving safetensors (illustrative template)"
executable = "/usr/local/bin/mistralrs"
formats = ["safetensors"]
backend = "cuda"
upstream_model_id = "default"
args = [
  "serve",
  "-m", "${MODEL_DIR}",
  "--format", "plain",
  "--host", "${HOST}",
  "--port", "${PORT}",
  "--no-ui",
]

[[engines.local-mistralrs.optional_args]]
when = "context_size"
args = ["--max-model-len", "${CONTEXT_SIZE}"]

[[engines.local-mistralrs.optional_args]]
when = "parallel_slots"
args = ["--max-seqs", "${PARALLEL_SLOTS}"]

[[engines.local-mistralrs.optional_args]]
when = "batch_size"
args = ["--max-num-batched-tokens", "${BATCH_SIZE}"]

[engines.local-mistralrs.environment]
HF_HUB_OFFLINE = "1"
CUDA_VISIBLE_DEVICES = "${MAIN_GPU}"

[engines.local-mistralrs.health]
path = "/health"
ready_status = [200]
loading_status = [503]
startup_timeout = "5m"

[engines.local-mistralrs.capabilities]
chat_completions = true
completions = true
embeddings = true
vision = true

[engines.local-mistralrs.resources]
vram_mib = 12288
gpu_index = 0
exclusive = true
```

## Troubleshooting

| Symptom | Cause & fix |
| --- | --- |
| `status: missing` or `executable not found` / `is not executable` | Ensure `executable` is a clean canonical absolute path (no `..` or `~`), points to a regular file, and has execute permissions (`chmod +x`). Check `working_directory` exists if set. |
| `unknown placeholder ${...}` or `malformed placeholder` | Only the [14 allowlisted placeholders](#all-14-supported-placeholders) are accepted. Every `${...}` sequence is parsed strictly; avoid stray `${` tokens in static args. |
| `must reference ${HOST}` / `${PORT}` / `${MODEL_PATH}` or `${MODEL_DIR}` | Every external engine must bind the supervisor-assigned `${HOST}` and `${PORT}` and accept the model path (`${MODEL_PATH}` for GGUF, `${MODEL_DIR}` for safetensors). |
| `placeholder ${CONTEXT_SIZE} has no value for this workload` | A placeholder used in required `args` was not set by CLI, profile, or `[defaults]`. Move the flag to `[[engines.<name>.optional_args]]` with `when = "context_size"` or set a default under `[defaults]`. |
| `does not support runtime option ...` or `does not accept arbitrary extra arguments` | External engines reject options they cannot map instead of silently ignoring them. Wire the matching placeholder/`optional_args` group in `external-engines.toml`, or move custom server flags into `args`. |
| `environment variable "..." is forbidden` or `appears to hold a secret or credential` | Remove blocked loader (`LD_*`, `DYLD_*`), secret-looking (`TOKEN`, `SECRET`, `PASSWORD`, `PASSWD`, `API_KEY`, `APIKEY`, `PRIVATE_KEY`, `BEARER`, `CREDENTIAL`, `AUTH`), proxy (`HTTP_PROXY`, etc.), or internal (`LLMMGR_*`/`LLMGR_*`) variables from `[environment]`. |
| Python venv fails to find `gcc`, `ninja`, or helper scripts | `SanitizedEnv` does not inherit `PATH`. Explicitly set `VIRTUAL_ENV` and `PATH = "/path/to/venv/bin:/usr/bin:/bin"` under `[engines.<name>.environment]`. |
| Health check times out or fails with `redirected (HTTP 3xx)` | Verify the server binds `${HOST}:${PORT}` and serves `health.path` with a status in `ready_status` (default `200`, never `3xx`) without redirecting. Raise `health.startup_timeout` (e.g. `"5m"`) for slow cold starts, and check `llmmgr logs <instance>`. |
| `SIGHUP` reload prints a warning and keeps old config | Fix the TOML or schema error reported by `llmmgr engine external validate`, then send `SIGHUP` again. Invalid reloads never crash `llmmgr serve` or replace the last-known-good catalog. |
| Router evicts all other models before starting an external GPU engine | The engine is running under `exclusive-all` scheduling (for example `vulkan`/`rocm`/`sycl`, explicit `exclusive = true`, or CUDA without enforceable placement or a safetensors VRAM budget). Inspect with `llmmgr engine external explain <name> <model-ref>`, and for CUDA wire `${MAIN_GPU}` (for example `CUDA_VISIBLE_DEVICES = "${MAIN_GPU}"` or `--split-mode none --main-gpu ${MAIN_GPU}`) and configure `resources.vram_mib`. |
