# Operating the router

1. Install a compatible engine and import a model with `--catalog`, or use `llmmgr catalog add <id> <ref>` for a provisioned set. Check `llmmgr engine list` and `llmmgr catalog list`.
2. Start `llmmgr serve --host 127.0.0.1 --port 8080 --max-loaded 1`. Keep the process supervised for persistent operation. The [production Compose example](docker.md) provides a restart policy and persistent volume.
3. Check `curl -fsS http://127.0.0.1:8080/healthz` for router health and `curl -fsS http://127.0.0.1:8080/v1/models` for model availability. A healthy router may have no provisioned models.
4. After editing the catalog, send `kill -HUP "$router_pid"` to the running **llmmgr serve** process, or use the TUI reload action. Existing streams can finish. Restart to apply changes to bind addresses and server limits.

## Authentication

Loopback is the default. A non-loopback bind requires a bearer key. The CLI checks `--api-key`, then `LLMMGR_API_KEY`, then the variable named by `router.api_key_env`. For example, with `LLMMGR_API_KEY` already set in the environment, use:

```sh
curl -fsS -H "Authorization: Bearer $LLMMGR_API_KEY" http://127.0.0.1:8080/v1/models
```

## Monitor and stop

`llmmgr ps` lists engine instances and `llmmgr logs <instance>` reads a log. Use `llmmgr logs prune --dry-run` to review inactive logs. Check the router's `/metrics` endpoint for aggregate activity. Increase `--max-loaded` only when capacity permits. Use Ctrl+C or SIGTERM for graceful shutdown.

See [configuration](configuration.md) for queue, memory and timeout settings.
