# Operating the router

1. Install a compatible engine and import a model with `--catalog`, or use `llmmgr catalog add <id> <ref>` for a provisioned set. Check `llmmgr engine list` and `llmmgr catalog list`.
2. Start `llmmgr serve --host 127.0.0.1 --port 8080 --max-loaded 1`. Keep the process supervised for persistent operation. Standalone CLI `llmmgr serve` sessions are automatically recorded in `<CacheHome>/tui-sessions.json` so `llmmgr tui` reattaches to them automatically. The [production Compose example](docker.md) provides a restart policy and persistent volume.
3. Check `curl -fsS http://127.0.0.1:8080/healthz` for router health and `curl -fsS http://127.0.0.1:8080/v1/models` for model availability. A healthy router may have no provisioned models.
4. After editing the catalog, send `kill -HUP "$router_pid"` to the running **llmmgr serve** process, or use the TUI reload action (`R` on Dashboard/Catalog). Existing streams can finish. Restart to apply changes to bind addresses and server limits.

## HTTP API surface

| Endpoint | Auth | Notes |
| --- | --- | --- |
| `GET /healthz` | None | Always returns `200 {"status":"ok"}` independent of cold model state. |
| `GET /metrics` | Bearer (if set) | Prometheus text format by default; pass `?format=json` or `Accept: application/json` for a JSON `MetricsSnapshot`. |
| `GET /v1/models`, `GET /v1/models/{id}` | Bearer (if set) | Lists exposed catalog IDs, live status (`missing`, `downloading`, `loading`, `ready`, `unloaded`, `failed`), and capabilities/modalities. Never exposes filesystem paths. |
| `POST /v1/chat/completions`, `POST /v1/completions` | Bearer (if set) | Streaming SSE (`FlushInterval = -1`) and non-streaming text/vision inference. |
| `POST /v1/embeddings` | Bearer (if set) | Requires an embedding-capable workload. |
| `POST /v1/images/generations`, `POST /v1/images/edits` | Bearer (if set) | OpenAI-compatible image generation (JSON) and editing (`multipart/form-data`) for `stable-diffusion.cpp` (`sd-server`) entries. |

Errors return OpenAI-shaped JSON envelopes (`400` invalid/missing model or unsupported endpoint, `401` auth, `404` unknown model/endpoint, `413` body limit exceeded, `429` queue full, `502` upstream engine failure, `503` unprovisioned/capacity/startup failure, `504` cold-load wait timeout).

## Authentication

Loopback is the default. A non-loopback bind requires a bearer key. The CLI checks `--api-key`, then `LLMMGR_API_KEY`, then the variable named by `router.api_key_env` (default `LLMGR_ROUTER_API_KEY` — note the single `M`; `LLMMGR_ROUTER_API_KEY` is also accepted as a fallback alias when using the default). For example, with `LLMMGR_API_KEY` already set in the environment, use:

```sh
curl -fsS -H "Authorization: Bearer $LLMMGR_API_KEY" http://127.0.0.1:8080/v1/models
```

## Monitor and stop

`llmmgr ps` lists engine instances and `llmmgr logs <instance>` reads a log. Use `llmmgr logs prune --dry-run` to review inactive logs. Check `/metrics` (`llmmgr_router_requests_*`, `llmmgr_router_active_residents`, `llmmgr_router_cold_loads_total`, `llmmgr_router_evictions_total`, and per-device `llmmgr_router_device_*_bytes`) for aggregate activity. Increase `--max-loaded` only when memory capacity permits. Use Ctrl+C or SIGTERM for graceful shutdown.

See [configuration](configuration.md) for queue, memory and timeout settings.
