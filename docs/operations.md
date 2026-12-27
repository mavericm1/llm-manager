# Operating the router

1. Install a compatible managed engine or [configure an external engine](#external-engines). Use `llmmgr import --catalog` for automatic managed selection or `llmmgr catalog add <id> <ref> --engine-policy <policy>` to choose the engine explicitly. Check `llmmgr catalog list --endpoints`.
2. Start `llmmgr serve --standalone --host 127.0.0.1 --port 8080 --max-loaded 1`. Keep the process supervised for persistent operation. Standalone CLI `llmmgr serve` sessions are automatically recorded in `<CacheHome>/tui-sessions.json` so `llmmgr tui` reattaches to them automatically. The [production Compose example](docker.md) provides a restart policy and persistent volume.
3. Check `curl -fsS http://127.0.0.1:8080/healthz` for router health and `curl -fsS http://127.0.0.1:8080/v1/models` for model availability. A healthy router may have no provisioned models.
4. After editing the catalog or `external-engines.toml`, send `kill -HUP "$router_pid"` to the running **llmmgr serve** process, or use the TUI reload action (`R` on Dashboard/Catalog). Validation runs before the atomic swap, so an invalid reload logs a warning and keeps the last-known-good catalog active. Existing streams can finish. Restart to apply changes to bind addresses, server limits, roles and credentials.

For [multi-server routing](cluster.md), choose `--mesh URL,URL`, `--cluster-master` or
`--join URL` instead of `--standalone`. Use `llmmgr cluster status --json`
on each entry node to see which providers have ready copies.

## While linked models are being verified

On startup and reload, `serve` makes verified entries available while it
checks [uncached linked files](model-management.md#why-a-linked-model-may-need-another-check)
in the background. The CLI reports the reason and byte counts on stderr.
Each verified entry becomes available as soon as its remaining provisioning
checks pass. You don't need to reload or change its router toggle.

- `/healthz` can return 200 during verification. The local `/v1/models`
  record shows `"status":"loading"` and `"verifying":true` with no advertised
  inference routes. The JSON metrics field `catalog_models_verifying` and
  Prometheus gauge `llmmgr_router_catalog_models_verifying` count pending IDs.
- A pending copy is never offered to peers. A verified peer with the same
  public ID and matching model content can still handle requests. Without an
  available copy, the local router returns HTTP 503 with `Retry-After` and
  leaves the inference queue free.
- A rejected reload keeps the current catalog and verification work active.
  The JSON metrics fields `catalog_reloads_total` and
  `catalog_reload_failures_total` count successful and rejected reloads
  separately. Failures include unreadable catalog or external engine files.
  A successful reload supersedes the previous checks. A failed check leaves
  the affected model unavailable and logs the reason for the operator.
- A linked file can change after its catalog entry becomes available.
  If verification fails at engine launch, the router returns HTTP 503
  with `model_unavailable` and increments `load_failures_total`. Check
  the instance log and run `llmmgr verify <model-ref>`. Restore the
  original files before retrying, or import the new content, update the
  catalog and reload.
- When a router tracks memory reservations and a newly available GPU backend
  has no measured capacity, that backend runs one model at a time, alone.
  This applies after verification and on later reloads. A restart with that
  backend already available uses the usual slot-count fallback.

## Check local provisioning before serving

Run `llmmgr catalog check` to check every exposed local ID or name a
single ID to check just that deployment. For example, to start the router
only when the local `chat` model supports the client’s route, run

```sh
llmmgr catalog check chat --require /v1/chat/completions &&
  llmmgr serve --standalone
```

Use the exact POST path from `catalog list --endpoints`. For a non-POST
operation, pass the quoted method and path from `catalog list --operations`.
The check resolves installed engines and model files using the local
router settings. It never starts an engine, downloads a model or queries
cluster peers. Startup, runtime capacity and live inference still need a
running server.

For Vulkan, run `vulkaninfo --summary` in the same environment as the
router. On NixOS, `nix run .#llmmgr -- catalog check` supplies vulkan-tools.
The portable `result/bin/llmmgr` relies on the caller’s PATH. A catalog
check runs at most one Vulkan probe across all entries. It allows up to
eight seconds for device enumeration. If the tool was missing, timed out
or failed, fix the cause and reload the router to retry immediately.

Reload also retries inconclusive CUDA, ROCm, SYCL or Metal checks when
the corresponding engine backend is installed. An automatic policy can
switch from a CPU fallback to the recovered GPU even when the number of
ready models stays the same. A successful scan that found no devices is
still a valid result.

Each process reuses its hardware snapshot for ten seconds because it
includes changing values such as free GPU memory. Expiry triggers no
background work. The next workload lookup refreshes the snapshot. Reopening
an unchanged, fully verified Catalog view reuses the displayed results.
Press F5 to request a fresh local check. The TUI and its detached router
have separate snapshots. Canceling a refresh leaves the last completed
snapshot intact. The [linked model verification
cache](model-management.md#why-a-linked-model-may-need-another-check)
is shared on disk and has no ten-second expiry.

Use `llmmgr catalog check --json` for an array of results in ID order.
A row can be `provisioned` and still have a `problem` when its required
route is unavailable. Exit 0 means all selected checks passed. Exit 1
covers an empty exposed catalog, an absent or hidden ID, a failed check
or a runtime error. Exit 2 means invalid arguments. Check one ID when
using `--require`. Keep stderr separate for warnings.

## External engines

Set `--engine-policy external:<name>` on the catalog entry. The router starts
the configured local executable on demand. For example, to expose a local
model named `mymodel` under a new ID `mychat`, first check the configuration
and preview the launch without running the executable.

```sh
llmmgr engine external validate
llmmgr engine external explain my-llama mymodel
llmmgr catalog add mychat mymodel --engine-policy external:my-llama
llmmgr catalog list --endpoints
```

- **Provisioning** — A saved entry can still be missing its engine. At startup,
  invalid external TOML leaves external entries unprovisioned while managed
  entries remain usable. A rejected SIGHUP reload keeps the previous catalog
  and definitions. A valid reload can mark individual models missing, such as
  when an executable disappears. Check the startup or reload log and verify
  the live routes with `GET /v1/models`.
- **Placement** — With `--max-loaded > 1`, external Vulkan, ROCm and SYCL
  workloads require exclusive residency. CUDA needs enforceable placement
  through `${MAIN_GPU}` or `${TENSOR_SPLIT}`. A fixed `resources.gpu_index`
  requires `${MAIN_GPU}`. Without an explicit VRAM budget the router can
  still reserve a GPU exclusively using complete GGUF metadata. Check the
  scheduling policy in the explanation before enabling concurrent models.
- **Capabilities** — The router filters operator-declared routes by workload.
  Test each required endpoint against the actual server. A successful
  readiness check does not verify protocol support.

See [External Inference Engines](external-engines.md) for schema details, reload semantics, and scheduling rules.

## HTTP API surface

| Endpoint | Auth | Notes |
| --- | --- | --- |
| `GET /healthz` | None | Always returns `200 {"status":"ok"}` independent of cold model state. |
| `GET /metrics` | Bearer (if set) | Prometheus text format by default; pass `?format=json` or `Accept: application/json` for a JSON `MetricsSnapshot`. |
| `GET /models`, `GET /v1/models`, `GET /v1/models/{id}` | Bearer (if set) | Standalone routers and workers show exposed IDs, including missing models. A master or mesh node combines eligible offers and hides ambiguous IDs. Discovery includes status, routes and modalities. |
| `POST /v1/chat/completions`, `POST /v1/completions` | Bearer (if set) | Streaming SSE (`FlushInterval = -1`) and non-streaming text/vision inference. |
| `POST /v1/responses` | Bearer (if set) | Native OpenAI Responses, JSON or SSE. |
| `POST /v1/messages` | Bearer or `x-api-key` (if set) | Native Anthropic Messages, JSON or SSE. |
| `POST /v1/messages/count_tokens` | Bearer or `x-api-key` (if set) | Independent capability. May cold-load the selected engine. |
| `POST /v1/embeddings` | Bearer (if set) | Use `--embeddings` on a capable engine. Embeddings-only external engines select this mode automatically. Use a separate ID for generation. |
| `POST /v1/images/generations`, `POST /v1/images/edits` | Bearer (if set) | OpenAI-compatible image generation (JSON) and editing (`multipart/form-data`) for `sd-server` or compatible external engines. |
| `POST /v1/rerank`, `/rerank`, `/reranking`, `/v1/reranking` | Bearer (if set) | Dedicated ranking profile. JSON text documents only. |
| `POST /v1/audio/transcriptions`, `POST /v1/audio/speech` | Bearer (if set) | Multipart upload or JSON speech request. Normal upload limits apply. |
| `GET /v1/realtime?model=ID` | Bearer (if set) | HTTP/1.1 WebSocket. A live session holds a slot until disconnect or router shutdown. |
| `POST /completion`, `POST /infill` | Bearer (if set) | Native text generation. Use `?autoload=false` to require a ready resident. |
| `POST /sdapi/v1/txt2img`, `POST /sdapi/v1/img2img` | Bearer (if set) | SD.cpp WebUI subset with explicit model and redacted metadata. |

Check POST paths with `llmmgr catalog list --endpoints` and other operations with `llmmgr catalog list --operations`. See the [coverage and workload requirements](evidence/endpoint-coverage.md). A 409 indicates a resident alias conflict on a route that reports the startup alias. Use that ID or wait for idle eviction.

Router errors use Anthropic JSON on the two Anthropic POST routes and OpenAI JSON on the other inference routes. Status codes include `400` for invalid input or unsupported capabilities, `401` for auth, `404` for unknown models or endpoints, `413` for body limits, `429` for a full queue, `502` for upstream connection failures, `503` for provisioning, capacity or startup failures and `504` for a cold-load timeout (`load_timeout`), a busy parallel slot (`queue_timeout`) or a cluster worker that missed the response header deadline (`upstream_timeout`). Check [delivery before retrying](troubleshooting.md) after `upstream_timeout`. Native HTTP errors retain their status and body except for sanitized SD WebUI errors. Failed engine WebSocket handshakes return 502. See [native API examples](native-apis.md).

JSON inference requests must contain one complete UTF-8 object. On OpenAI routes, malformed JSON returns `400 invalid_body` before model lookup or engine startup. A valid object without a usable top-level `model` string returns `400 missing_model`. An unknown model ID returns `404 model_not_found`.

## Authentication

Loopback is the default. A non-loopback bind requires a bearer key. The CLI checks `--api-key`, then `LLMMGR_API_KEY`, then the variable named by `router.api_key_env` (default `LLMGR_ROUTER_API_KEY` — note the single `M`; `LLMMGR_ROUTER_API_KEY` is also accepted as a fallback alias when using the default). The final fallback is `router_api_key` in [credentials.toml](configuration.md#credentialstoml). For example, with `LLMMGR_API_KEY` already set in the environment, use:

```sh
curl -fsS -H "Authorization: Bearer $LLMMGR_API_KEY" http://127.0.0.1:8080/v1/models
```

On the Anthropic routes, send the same router key in exactly one of `Authorization: Bearer <key>` or `x-api-key: <key>`. Duplicate or mixed credentials are rejected. Native routes also reject malformed credential headers on keyless loopback servers. Use Bearer for discovery and metrics. The router strips client credentials and cookies before forwarding.

## Monitor and stop

The `llmmgr_router_endpoint_*` series use fixed `endpoint` path labels. The JSON snapshot includes an `endpoints` array. Per-path attempts include authentication and body failures, while the aggregate request counters begin after the bounded body read or after WebSocket handshake input validation. Cumulative duration includes queueing and the full response. Stream counts measure SSE responses and WebSocket sessions started. An SSE stream can increment both the stream and failure counters even after HTTP 200. See [how the router detects stream errors](#find-out-where-a-request-spent-its-time).

`llmmgr ps` lists engine instances and `llmmgr logs <instance>` reads a log. Use `llmmgr logs prune --dry-run` to review inactive logs. Check `/metrics` (`llmmgr_router_requests_*`, `llmmgr_router_active_residents`, `llmmgr_router_cold_loads_total`, `llmmgr_router_evictions_total`, and per-device `llmmgr_router_device_*_bytes`) for aggregate activity. Increase `--max-loaded` only when memory capacity permits. Use Ctrl+C or SIGTERM for graceful shutdown.

See [configuration](configuration.md) for queue, memory and timeout settings.

### Find out where a request spent its time

Press `m` on the dashboard for means and sample counts since router startup.
For recent percentiles, scrape `GET /metrics`. The router publishes these
Prometheus histograms in seconds after the first sample. The JSON snapshot
includes `count`, `sum_seconds` and cumulative buckets with finite upper bounds
(`le`). The count includes durations above the final bound.

| Histogram | JSON field | One observation |
| --- | --- | --- |
| `llmmgr_router_cold_load_seconds` | `cold_load_seconds` | One successful local engine start through readiness. Requests sharing a start contribute one observation together. |
| `llmmgr_router_failed_load_seconds` | `failed_load_seconds` | One local engine start ending in failure or cancellation. |
| `llmmgr_router_endpoint_admission_seconds` | `endpoints[].admission_seconds` | Time to obtain a local engine lease, including any queue wait and shared startup. Rejected, timed-out and canceled waits have no sample. |
| `llmmgr_router_endpoint_first_body_seconds` | `endpoints[].first_body_seconds` | Time from handler entry through the first nonempty body write for a 2xx response. An SSE heartbeat counts. WebSocket upgrades and error responses are excluded. |
| `llmmgr_router_endpoint_stream_seconds` | `endpoints[].stream_seconds` | A 2xx SSE response header or a successful WebSocket upgrade through handler exit, including disconnects. |

These intervals overlap. A long admission with few cold starts suggests
checking available slots and queue depth. Fast admission followed by a slow
first write points to work elsewhere, including request upload, networking
or inference. First body includes any wait for the client to accept the write.
On routes supporting both streaming and buffered output, the same histogram
includes early stream events and completed responses. A client measuring time
to the first generated token must inspect the stream itself.
When a master forwards a request, the worker records local admission and
startup. Avoid counting both hops as independent client requests.

An HTTP 200 stream can still fail. The router counts explicit SSE
`error` and `response.failed` events, matching JSON event types and
non-null top-level JSON `error` fields as failures. The stream timing
still includes these responses. The router examines uncompressed events
with a 16 KiB limit on line and joined data inspection. Clients should
check their protocol’s completion marker too. A clean close alone cannot
confirm that generation finished.

HTTP 101 confirms a WebSocket upgrade. If a Realtime session ends and
the local engine refuses connections, the serving router counts the
session as a failure and stops sending new work to that engine. Check
the serving node’s metrics for forwarded sessions. The router can start
a replacement for queued requests, but it cannot replay a session that
was already open.

This PromQL query estimates the 95th percentile of time to the first body
write for each route over five minutes.

```promql
histogram_quantile(0.95,
  sum by (le, endpoint) (rate(llmmgr_router_endpoint_first_body_seconds_bucket[5m]))
)
```
