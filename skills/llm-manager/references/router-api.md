# `llmmgr serve` router API reference (verified against source)

The router (`internal/router/`) is an OpenAI-compatible HTTP surface over
the downloadable-model catalog. It **never downloads**: unprovisioned
entries stay visible on `GET /v1/models` and answer inference with an
actionable **503**. Engines are supervised subprocesses on ephemeral
loopback ports; the router reverse-proxies (unbuffered, SSE-aware) with
client-cancellation propagation.

## Starting

```sh
llmmgr serve [--host H] [--port P] [--api-key K] [--max-loaded N]
             [--idle-ttl 10m] [--placement-policy single-first|tensor-split|cpu-only]
             [--load-timeout 5m] [--startup-timeout 10m] [--orphan-load-grace 30s]
             [--min-residency 10s] [--max-queue 64] [--max-body-mb 32]
```

- Bind default: `127.0.0.1:8080` (config `router.bind`). `--port 0` picks an
  ephemeral port.
- **Bind policy:** non-loopback binds (e.g. `0.0.0.0`, LAN IPs) are
  **rejected without a bearer API key** — validated before binding.
- API key resolution: `--api-key` → `LLMMGR_API_KEY` → env named by
  `router.api_key_env` (default `LLMGR_ROUTER_API_KEY`) → `LLMMGR_ROUTER_API_KEY`
  fallback alias → `router_api_key` in private `credentials.toml`.
- Use `--cluster-master` to aggregate live worker catalogs, `--join URL`
  to register a worker and `--standalone` to disable saved cluster settings.
  Use an encrypted private network. Non-loopback clusters require a
  separate shared `LLMMGR_CLUSTER_TOKEN` or `cluster_token` in
  `credentials.toml`. Monitor with `llmmgr cluster status [--json]`.
- SIGHUP hot-reloads the catalog (`kill -HUP <pid>`): atomic swap, strictly
  no-download, active streams and residents untouched; a failed/invalid
  reload logs a warning and keeps the previous catalog.
- SIGINT/SIGTERM: clean shutdown of HTTP, router and every supervised
  engine.

Scheduler defaults (flags override): `--max-loaded 1` (config
`router.max_loaded`; >1 enables reservation-backed multi-model residency —
hardware probed once at startup, 5% safety headroom), `--idle-ttl` 5m
(config `router.idle_ttl_seconds`, default 300s), `--max-queue 32` (429
beyond), `--load-timeout 3m` (504 on expiry), `--orphan-load-grace 30s`,
`--min-residency 10s`, body limits 16 MiB per request / 64 MiB concurrent
global (`--max-body-mb` scales both at the documented 4:1 ratio).

## Endpoints

| Endpoint | Auth | Purpose |
| --- | --- | --- |
| `GET /healthz` | **none — always open** | `{"status":"ok"}`, independent of cold model state |
| `GET /metrics` | bearer (when key set) | Telemetry: Prometheus text by default; `?format=json` or `Accept: application/json` for the JSON snapshot (counters + per-device ledger gauges; never paths or credentials) |
| `GET /v1/models` | bearer | OpenAI list of ALL catalog entries (provisioned and missing) |
| `GET /v1/models/{id}` | bearer | Single entry; OpenAI-shaped 404 for unknown IDs (IDs may contain `/`, e.g. `unsloth/Qwen4-35B-A3B-GGUF:q4_k_xl`) |
| `POST /v1/chat/completions` | bearer | Chat completions (SSE streaming supported) |
| `POST /v1/completions` | bearer | Text completions |
| `POST /v1/embeddings` | bearer | Embeddings |
| `POST /v1/images/generations` | bearer | Image generation (diffusion engines, e.g. stable-diffusion.cpp `sd-server`) |
| `POST /v1/images/edits` | bearer | Image edits; body may be `multipart/form-data` (model is a form field) |
| anything else under `/v1/` | bearer | OpenAI-shaped 404 `not_found` |

## Authentication

When an API key is configured, every route except `/healthz` requires:

```
Authorization: Bearer <key>
```

Failures return HTTP 401 with the OpenAI error envelope
(`authentication_error`, code `missing_api_key` or `invalid_api_key`;
constant-time comparison, key never logged). Without a configured key the
surface is open but the bind policy keeps it loopback-only.

## Model naming & `/v1/models` semantics

The `"model"` field of every inference request must be the **exact catalog
id** (`catalog add <id> …`). Unknown IDs answer 404 `model_not_found` with
zero engine involvement. The adapter may translate the public ID to an
engine-side identifier transparently.

List-entry shape (llama.cpp-compatible; never carries filesystem paths):

```json
{
  "object": "list",
  "data": [
    {
      "id": "qwen3-8b",
      "object": "model",
      "created": 1766318400,
      "status": "ready",
      "capabilities": ["completion"],
      "architecture": {
        "input_modalities": ["text"],
        "output_modalities": ["text"]
      }
    }
  ]
}
```

- `status` ∈ `missing` (configured, not provisioned) · `downloading` ·
  `loading` · `ready` (engine resident & serving) · `unloaded` · `failed`.
- `capabilities`: `"completion"` (text-generation engine), `"multimodal"`
  (vision: provisioned + mmproj projector member + vision-capable engine or
  `vision` runtime option), `"image_generation"` (diffusion engine).
- `architecture.input_modalities` / `output_modalities` mirror what
  llama-server advertises (text/image in, text/image out) so OpenAI clients
  discover vision models correctly.

## Request/response examples

```sh
KEY=...   # only when a key is configured; AUTH=(-H "Authorization: Bearer $KEY")

# Health (no auth, safe probe):
curl -fsS http://127.0.0.1:8080/healthz

# List models:
curl -fsS -H "Authorization: Bearer $KEY" http://127.0.0.1:8080/v1/models

# Chat completion:
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"Hello"}]}'

# Streaming (SSE):
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-8b","stream":true,"messages":[{"role":"user","content":"Hello"}]}'

# Embeddings:
curl -fsS http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"embedder","input":"hello world"}'

# Image generation (stable-diffusion.cpp / sd-server):
curl -fsS http://127.0.0.1:8080/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux-dev","prompt":"a red fox in snow","size":"512x512"}'

# Image edits (multipart/form-data; model is a form field):
curl -fsS http://127.0.0.1:8080/v1/images/edits \
  -F 'model=flux-dev' \
  -F 'image=@./input.png' \
  -F 'prompt=add winter snow'

# Metrics (JSON):
curl -fsS -H "Authorization: Bearer $KEY" \
  'http://127.0.0.1:8080/metrics?format=json'
```

Any OpenAI-compatible client works: point `base_url` at
`http://127.0.0.1:8080/v1` with `api_key` = the configured key (or any
non-empty string when no key is set and the bind is loopback).

## Error mapping (OpenAI-shaped envelope)

```json
{"error": {"message": "...", "type": "server_error", "code": "model_unavailable", "param": "model"}}
```

| HTTP | Code | Meaning / fix |
| --- | --- | --- |
| 400 | `invalid_body` | Unreadable request body |
| 400 | `missing_model` | Body lacks a top-level string `"model"` field |
| 400 | `endpoint_unsupported` | The resolved engine does not serve that endpoint (check `capabilities` on `/v1/models`) |
| 401 | `missing_api_key` / `invalid_api_key` | Add/fix the `Authorization: Bearer` header |
| 404 | `not_found` | Unknown `/v1/*` route |
| 404 | `model_not_found` | `"model"` is not a catalog id — `llmmgr catalog list --json` |
| 413 | `request_too_large` | Body exceeds `--max-body-mb` (default 16 MiB) |
| 429 | `queue_full` | Admission queue full (default 32) — retry shortly or raise `--max-queue` |
| 502 | `upstream_error` | Resident engine endpoint unreachable or failed before response headers — check `llmmgr logs <instance>` |
| 503 | `model_unavailable` | Entry configured but **not provisioned**; the message carries the actionable reason (e.g. "model X is not available locally; run 'llmmgr pull …'" or "run 'llmmgr import <path>' …", or an engine/runtime_options problem) |
| 503 | `insufficient_capacity` | The workload can never fit the available devices — free memory or choose a smaller model/quant |
| 503 | `engine_start_failed` | Engine spawn/readiness failed — details stay in the manager logs (`llmmgr logs <instance>`), never in the response; incompatible weights include a safe model-format hint |
| 503 | `router_closing` | Router is shutting down |
| 504 | `load_timeout` | Cold-load wait expired (`--load-timeout`, default 3m) — raise it for large cold models |

## Troubleshooting workflow

1. **Startup log** — `serve` prints one line per catalog entry:
   `llmmgr: catalog <id>: provisioned` or `missing: <reason>`. The reason
   is the exact remediation (pull / import / install engine / fix
   runtime_options).
2. **`llmmgr catalog list --json`** — verify the entry exists,
   `router_exposed: true`, expected `engine_policy` and `runtime_options`.
3. **`curl /v1/models`** — check `status`: `missing` → follow the 503
   reason; `failed` → step 4; `unloaded`/`loading` are normal on-demand
   states.
4. **`llmmgr ps --json`** — managed instances, PID, endpoint, engine/model
   digests, state (stale leases reconciled via PID + process start
   identity).
5. **`llmmgr logs`** → **`llmmgr logs <instance> --tail 200000`** — engine
   logs including the last failed start.
6. **`llmmgr inspect <ref> --json`** — model set integrity (members,
   hashes, GGUF metadata, aliases).
7. **`llmmgr run <ref> --explain`** — deterministic engine-selection
   report (hardware evidence, every rejected recipe with reason) — the
   fastest way to see why an engine won't resolve for this model/host.
8. Catalog changes while serving: re-run `llmmgr catalog add …` (replaces
   the entry) then `kill -HUP <serve-pid>`.
