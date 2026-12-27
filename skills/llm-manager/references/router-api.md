# `llmmgr serve` router API

In standalone mode the router serves exposed catalog IDs through local engines. It never downloads
models or engines and never translates one inference protocol into another.
A path must be supported by the selected build **and** workload.

## Start and discover

```sh
llmmgr catalog list --json
llmmgr catalog list --endpoints --json
llmmgr catalog list --operations --json
llmmgr serve --standalone --host 127.0.0.1 --port 8080 --max-loaded 1
```

The last two catalog commands return local ID-to-list maps. Use them separately.
An empty list means no matching routes. On a master or mesh node, discovery combines
eligible offers across nodes. Use [cluster operations](cluster.md) for
per-node readiness, registration and conflicts.

- Bind default: `127.0.0.1:8080` (config `router.bind`). `--port 0` picks an
  ephemeral port.
- **Bind policy:** non-loopback binds (e.g. `0.0.0.0`, LAN IPs) are
  **rejected without a bearer API key** — validated before binding.
- API key resolution: `--api-key` → `LLMMGR_API_KEY` → env named by
  `router.api_key_env` (default `LLMGR_ROUTER_API_KEY`) → `LLMMGR_ROUTER_API_KEY`
  fallback alias → `router_api_key` in private `credentials.toml`.
- Use `--mesh URL,URL` to advertise to peers and route from any node,
  `--cluster-master` to aggregate live worker catalogs, `--join URL`
  to register a worker and `--standalone` to disable saved cluster settings.
  Use an encrypted private network. Non-loopback clusters require a
  separate shared `LLMMGR_CLUSTER_TOKEN` or `cluster_token` in
  `credentials.toml`. Monitor with `llmmgr cluster status [--json]`.
- SIGHUP hot-reloads the catalog (`kill -HUP <pid>`): atomic swap, strictly
  no-download, active streams and residents untouched; a failed/invalid
  reload logs a warning and keeps the previous catalog.
- Target only the verified router PID. The TUI reload action also refreshes
  `downloadableModels.json` and `external-engines.toml`. Existing streams
  keep their original adapters. Restart for bind or limit changes.

Check the **running** router in another terminal. The Bash examples below
use `LLMMGR_API_KEY` for the configured key. Leave it unset for keyless
loopback. Replace sample IDs with exact IDs from discovery.

```bash
base=http://127.0.0.1:8080
auth=()
if [[ -n ${LLMMGR_API_KEY:-} ]]; then
  auth=(-H "Authorization: Bearer $LLMMGR_API_KEY")
fi
curl -fsS "$base/healthz"
curl -fsS "${auth[@]}" "$base/v1/models"
curl -fsS "${auth[@]}" "$base/v1/models/coder"
curl -fsS "${auth[@]}" "$base/metrics?format=json"
```

- `GET /healthz` always returns `{"status":"ok"}` independently of model readiness.
- `GET /v1/models` and its list alias `GET /models` return exposed entries
  under `data`, including missing entries on standalone routers and workers. `GET /v1/models/{id}` returns one
  entry. IDs may contain slashes. A local import alias alone is insufficient.
- For each entry, match a POST path against `endpoints` or a non-POST method
  and path against `operations`, e.g. `["GET /v1/realtime"]`. Treat omitted
  arrays as empty. `capabilities` and `architecture.input_modalities` /
  `output_modalities` describe the workload. Catalog tags cannot enable routes.
- `status` may be `unloaded` (cold start on demand), `loading`, `ready`,
  `missing` (needs provisioning), `failed` or `downloading`.
- `"status":"loading"` with `"verifying":true` means local file checks are
  pending. That copy advertises no routes. With no matching peer, inference
  returns HTTP 503 with `Retry-After: 5`. Retry after five seconds.
- A failed provisioning check leaves a known local ID `failed` without
  routes. Run `llmmgr catalog check <id>` on that host. A master or mesh
  router can also show `failed` for a model that exceeds local capacity or
  lacks routes. A matching eligible peer can still serve a grouped ID.

## Configured external engines

Use `catalog add <id> <ref> --engine-policy external:<name>` to select a
supervised local server. If its definition is invalid at startup, managed
entries can still run. Check `llmmgr engine external validate --json` and
`llmmgr engine external explain <name> <local-ref> --alias <id> --json`
with the entry's runtime flags. Correct the definition and reload.

External routes come from operator declarations. Test the live server
before relying on them. Schema v1 covers chat, completions, embeddings,
image generation and edits, Responses, Messages and token counting.
Reranking, audio, Realtime and engine-specific extensions require supported
managed builds. An embeddings-only definition selects embedding mode
automatically. A vision-capable external safetensors model can advertise
image input without a separate projector. Always send the catalog ID even
when the definition specifies a different `upstream_model_id`.

## Authentication

Prefer environment variables. Keep secrets out of URLs and logs.
The double-M fallback applies only with the default environment name.

When a key is configured, send `Authorization: Bearer <key>` on every route
except `/healthz`, including discovery, metrics and WebSocket upgrades.
Only the two Anthropic POST routes also accept `x-api-key: <key>` instead.
Mixed or duplicate credentials fail with 401. Omit auth on keyless loopback
as native routes validate the syntax of supplied credentials. The proxy strips
client credentials and cookies. Anthropic requests can pass `anthropic-version`
and `anthropic-beta` to the engine.

## Inference routes

Include the exact public ID as the top-level `model` in uncompressed JSON,
a multipart form field for uploads, or the Realtime query parameter. POSTs
reach the same upstream path. The adapter may rewrite the engine-side ID.

| Method and path | Request and behavior |
| --- | --- |
| `POST /v1/chat/completions`, `POST /v1/completions` | Chat messages or text prompt. Use `stream: true` for SSE. Check image input support before sending vision requests. |
| `POST /v1/responses` | Native OpenAI Responses with `input`. JSON or SSE. |
| `POST /v1/messages` | Native Anthropic Messages with `messages` and `max_tokens`. JSON or SSE. |
| `POST /v1/messages/count_tokens` | Independently supported Anthropic token count. Can cold-load the model. |
| `POST /v1/embeddings` | Use a dedicated `--embeddings` entry and `input`. That ID cannot serve generation requests. |
| `POST /v1/rerank`, `POST /rerank`, `POST /reranking`, `POST /v1/reranking` | Ranking workload. Supply `query` and 1–1,000 nonempty text `documents`. Optional `top_n` and `return_documents`. |
| `POST /v1/audio/transcriptions` | Multipart with one `file` and `model`. Use a plain filename. Optional `prompt`, `language`, `response_format=json`, `stream`. |
| `POST /v1/audio/speech` | JSON with `input` and an engine-provided `voice`. Save binary WAV (default) or PCM to a file. |
| `GET /v1/realtime?model=ID` | HTTP/1.1 WebSocket upgrade from a server client. URL-encode the ID. Omit Origin and subprotocols, disable compression and close after use to release the slot. |
| `POST /completion`, `POST /infill` | Native llama.cpp string `prompt` or `input_prefix` and `input_suffix`. Optional `?autoload=false` requires an immediately ready resident. |
| `POST /v1/images/generations`, `POST /v1/images/edits` | OpenAI-style generation with `prompt` or multipart edits with `image` and `prompt`. |
| `POST /sdapi/v1/txt2img`, `POST /sdapi/v1/img2img` | SD.cpp WebUI subset requires `model` and `prompt`. For edits add `init_images` with one base64 PNG or JPEG. No scripts, path overrides or query parameters. |

## Examples

Reuse `base` and `auth` from discovery. Select only routes listed for each ID.
For SSE use curl's `-N` to avoid buffering. A disconnect cancels upstream work.
The router never retries a partial stream.

```bash
curl -sS "${auth[@]}" "$base/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"coder","messages":[{"role":"user","content":"Hello"}]}'

curl -sSN "${auth[@]}" "$base/v1/responses" -H 'Content-Type: application/json' \
  -d '{"model":"coder","input":"Name a planet.","max_output_tokens":64,"stream":true}'

curl -sS "${auth[@]}" "$base/v1/messages" -H 'anthropic-version: 2023-06-01' \
  -H 'Content-Type: application/json' \
  -d '{"model":"coder","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'

curl -sS "${auth[@]}" "$base/v1/messages/count_tokens" -H 'anthropic-version: 2023-06-01' \
  -H 'Content-Type: application/json' \
  -d '{"model":"coder","messages":[{"role":"user","content":"Hello"}]}'

curl -sS "${auth[@]}" "$base/v1/embeddings" -H 'Content-Type: application/json' \
  -d '{"model":"embedder","input":"hello world"}'

curl -sS "${auth[@]}" "$base/v1/rerank" -H 'Content-Type: application/json' \
  -d '{"model":"rank","query":"capital of France","documents":["Berlin","Paris"],"top_n":1}'

curl -sS "${auth[@]}" "$base/v1/audio/transcriptions" \
  -F model=audio -F file=@sample.wav -F response_format=json

curl -sS "${auth[@]}" "$base/v1/images/generations" -H 'Content-Type: application/json' \
  -d '{"model":"flux-dev","prompt":"a red fox in snow","size":"512x512"}'

curl -sS "${auth[@]}" "$base/v1/images/edits" \
  -F model=flux-dev -F image=@input.png -F 'prompt=add winter snow'
```

## Limits and metrics

Flags override `config.toml [router]`. The default bind is `127.0.0.1:8080`.
Use `--port 0` to select an ephemeral port and read the actual startup address.

| Control | Default |
| --- | --- |
| `--max-loaded`, `--idle-ttl`, `--min-residency` | 1 resident, 5m idle, 10s minimum residency |
| `--placement-policy` | `single-first` (also `tensor-split` or `cpu-only`) |
| `--load-timeout`, `--startup-timeout`, `--orphan-load-grace` | 7m request wait, max(5m, load timeout) managed startup, 30s grace |
| `--max-queue`, `--max-body-mb` | 32 waiters, 16 MiB per body and 4× that limit across concurrent bodies |

For external engines, `llmmgr serve` uses `health.startup_timeout` (default
3m) unless given a positive `--startup-timeout`. The TUI router treats a
positive Dashboard (`S`) `startup-timeout` or an inherited positive
`router.startup_timeout_seconds` as an override. A longer configured load
wait can raise that override. The per-request `--load-timeout` still applies.

Check `scheduling.policy_summary` in `engine external explain --json`
for exclusive placement. An external GPU engine with untracked memory
or unenforceable device selection may need the router to drain all other
residents even with `--max-loaded` above one.

With multiple residents, check startup warnings for slot-only scheduling
when device capacity is unavailable. The device ledger reserves 5% headroom.

`GET /metrics` returns Prometheus text by default. Use `?format=json` or
`Accept: application/json` for aggregate counters, resident and queue gauges,
device reservations, latency histograms (`llmmgr_router_cold_load_seconds`,
`llmmgr_router_failed_load_seconds`, and per-path
`llmmgr_router_endpoint_{admission,first_body,stream}_seconds`) and per-path
`endpoints`. The `llmmgr_router_endpoint_*` series track attempts, errors,
cancellations, streams started, active requests and cumulative duration
including queueing and streaming. Per-path attempts include auth and body
failures. Aggregate request counters begin after body read or WebSocket input
validation, and the router counts in-band SSE error events as failures.

`in_flight_requests` counts local engine leases. A handler can release
its lease just before it records the outcome. After stopping new traffic,
wait for `queued_waiters` and `in_flight_requests` to reach zero and for
`requests_succeeded` plus `requests_failed` to equal `requests_total` on
each router before checking the final counts.

`catalog_models_verifying` counts local IDs awaiting file verification.
Compare `catalog_reloads_total` with `catalog_reload_failures_total` to
distinguish successful reloads from rejected ones. A rejected reload keeps
the current catalog.

Latency histograms appear after the first observation. JSON includes
`count`, `sum_seconds` and cumulative `buckets`. The intervals overlap.
Prometheus prefixes load histograms with `llmmgr_router_` and per-path
histograms with `llmmgr_router_endpoint_`.

| JSON histogram | What it measures |
| --- | --- |
| `cold_load_seconds` | One successful local engine start through readiness, shared by all waiting requests. |
| `failed_load_seconds` | One failed or canceled local engine start. |
| `endpoints[].admission_seconds` | Time to acquire a local engine lease, including queueing and startup. Only successful admissions count. |
| `endpoints[].first_body_seconds` | Handler entry through the first nonempty 2xx body write. An SSE heartbeat counts, so this can precede the first token. |
| `endpoints[].stream_seconds` | From 2xx SSE headers or a WebSocket upgrade until handler exit, including disconnects. |

For forwarded requests, check startup and admission on the serving host.

## Diagnose failures

Use `curl -i` to retain status and error details. Router errors on Anthropic
paths carry `{"type":"error","error":{"type":"…","message":"…"}}`.
Other inference paths use OpenAI-style `error.code` values below. Engine HTTP
errors can carry their own payloads. SD WebUI errors are sanitized.

| HTTP | Router code or symptom | Next step |
| --- | --- | --- |
| 400 | `invalid_body`, `missing_model`, `invalid_upgrade` | Check encoding, route-specific fields and model selector. For Realtime send exactly one model query in the upgrade. |
| 400 | `endpoint_unsupported` or `unsupported_endpoint` | Check live `endpoints` or `operations` and choose a compatible build and workload. |
| 401 | `missing_api_key`, `invalid_api_key` | Supply one valid credential for this route. |
| 404 | `not_found`, `model_not_found` | Check method, path and exact ID in the running router. Reload if the local catalog differs. |
| 409 | `model_changed` | A worker no longer has the expected weights. Refresh discovery and verify the deployed model before resubmitting. |
| 409 | `model_alias_conflict` | For Realtime, raw completion or infill, use the resident's public alias or wait for eviction. |
| 413 | `request_too_large` | Reduce the body or review `--max-body-mb`. |
| 429 | `queue_full` | Back off and check queued waiters. |
| 502 | `upstream_error` | Check engine logs for a failed upstream request or WebSocket upgrade. |
| 503 | `model_unavailable` | Honor `Retry-After` while verification runs. For failed checks, run `llmmgr catalog check <id>` on the serving host. Check `llmmgr inspect <ref> --json` and `llmmgr engine list --json` or `llmmgr engine external list --json`. Fix provisioning and reload. |
| 503 | `model_not_loaded` | Omit `autoload=false` if a cold load is acceptable. |
| 503 | `insufficient_capacity`, `engine_start_failed` | Check free memory, file integrity and compatibility. Use `llmmgr ps --json`, `llmmgr logs` and `llmmgr logs <instance> --tail 200000`. |
| 503 | `router_closing` | Wait for the supervised service to restart. |
| 504 | `queue_timeout` | Check parallel slot availability and queued requests on the ready engine. |
| 504 | `load_timeout` | Check cold start and startup deadlines before raising `--load-timeout`. |
| 504 | `upstream_timeout` | The entry node dropped a provider that missed the response header deadline. Check worker logs before retrying because delivery is uncertain. |

For a standalone reproduction, `llmmgr run <ref> --explain` prints resolver
evidence and continues to start the engine. It can acquire a model or engine.
Check the local inventory first and stop only the process you started.
