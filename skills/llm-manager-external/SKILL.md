---
name: llm-manager-external
description: >
  Configure, validate or troubleshoot a user-managed local HTTP inference
  server with llm-manager's external-engines.toml and named external engine
  policies. Use for a custom build or Python environment, launch templates,
  health checks, dry runs, and exposing that server through llmmgr serve.
---

# Connect a local inference engine

Use this workflow for a trusted executable that runs in the foreground,
loads local weights and listens on a loopback host and port assigned by
`llmmgr`. Remote URLs, already-running services and daemonizing commands
cannot be registered this way. For a managed package use `llmmgr engine`
instead. The ad hoc `--engine-bin` option bypasses named definitions.

## Inspect before changing anything

```sh
llmmgr engine external validate --json
llmmgr engine external list --json
llmmgr list --json
```

Check exit status and `exists`, `valid` and `engines`. A missing configuration
is valid and empty. Disabled entries can pass validation. For an existing
definition inspect `llmmgr engine external show NAME --json`. Review the
executable, symlink target, arguments, environment, working directory and
identity digest. These inspection commands do not launch the server.
The digest identifies a build and configuration. It does not establish trust.

## Define the launch command

Use `$XDG_CONFIG_HOME/llm-manager/external-engines.toml` (default
`~/.config/llm-manager/external-engines.toml`). The TUI Engines → External
view can add or edit definitions. For a manual change preserve other entries,
keep one top-level `schema = 1` and write the file privately (0600).
For a preview, validate a candidate copy under a temporary `XDG_CONFIG_HOME`
before replacing the original. Keep the original model data and profile
paths available when explaining a workload.

Start with [the CPU llama-server example](assets/local-cpu.toml) for a GGUF
model. Replace the executable with its absolute path. Choose a unique name
such as `local-cpu`. Avoid managed family names. Quote TOML table keys
containing a dot. Adapt the definition to the actual installed server.

- Supply an argv array with one element per argument. Preserve literal
  `${HOST}`, `${PORT}` and `${MODEL_PATH}` (GGUF) or `${MODEL_DIR}`
  (safetensors snapshot). Use a quoted heredoc when writing via shell.
  Expansion is a single pass. There is no shell or venv activation.
  For Python use the venv interpreter and separate `"-m", "module.name"`
  arguments. Keep secrets out of the definition and diagnostics.
- Pass `${MODEL_ID}` as the served alias if supported. For a fixed server ID
  set `upstream_model_id`. Clients of the router still use the catalog ID.
- Wire each tunable setting using the server's flags. For example `--slots`
  maps to condition `parallel_slots` and `${PARALLEL_SLOTS}`, while `--batch`
  maps to `batch_size` and `${BATCH_SIZE}`. Keep optional placeholders inside
  their matching `optional_args` groups. Explicit options must be representable.
- Declare only endpoints the executable and model can actually serve.
  Readiness defaults to GET `/health` with 200 ready, 503 loading and a
  180-second deadline. Override in the engine's `health` table if necessary.
  Redirects fail. A positive CLI `--startup-timeout` or TUI Run
  `startup-timeout` overrides the deadline. A router launched from
  Dashboard (`S`) also treats a positive `startup-timeout`
  or inherited `router.startup_timeout_seconds` as an override.
- For GPU engines verify actual device placement. A scheduler budget is an
  estimate. A GPU index alone cannot force a server onto that device.
  Inspect the scheduling policy before relaxing exclusive placement.

## Preview the exact workload

Set `model` to a local alias or set digest. These commands use the example
name and an illustrative context. Use the intended runtime flags or profile.

```sh
llmmgr engine external validate --json
llmmgr engine external show local-cpu --json
llmmgr engine external explain local-cpu "$model" --alias trial --ctx 4096 --json
```

Check the exit code even if a report was printed. Inspect `compatibility_error`,
`warnings`, `effective_options`, `dry_run_args`, `upstream_model_id` and
`scheduling.policy_summary`. Confirm the model path, context and alias.
This is a dry run. **`llmmgr run --explain` starts a process** and may pull
a missing model. Stop here for configuration-only or preview requests.

## Verify and expose when requested

```sh
llmmgr run "$model" --engine external:local-cpu --alias trial --ctx 4096
```

Use the printed endpoint in another terminal. For the sample definition,
send a small real request and inspect the returned content.

```sh
curl -fsS "$endpoint/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"trial","messages":[{"role":"user","content":"Say hello"}],"max_tokens":32}'
```

For a fixed upstream ID use that ID on the direct connection. Check the
requested protocol even when health succeeds. Stop only your test process.
For benchmarking, select `--engine external:local-cpu` explicitly and use a
streaming chat server. Automatic selection excludes named external engines.

For router deployment, check for ID conflicts before adding a new entry.
Re-adding an ID replaces its settings. Preserve any required options.

```sh
llmmgr catalog list --json
llmmgr catalog add trial "$model" --engine-policy external:local-cpu --ctx 4096
llmmgr catalog list --endpoints --json
```

Start `llmmgr serve` or reload the verified router PID with SIGHUP. Check
the live `GET /v1/models` and repeat the request against the router using
the public ID and configured authentication. Discovery reflects declared
capabilities. Report separately what was validated, launched and tested.
If a reload fails, inspect the logs and correct the definition before retrying.

For a cluster, validate the definition and test its endpoint on each intended
provider. Reload each changed node. The master aggregates capabilities and
can select any replica supporting the endpoint. Keep input modalities and
context limits consistent or use different IDs. Check `llmmgr cluster status
--json` on the master for providers and ready copies.
