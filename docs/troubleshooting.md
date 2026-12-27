# Troubleshooting

| Symptom | Checks and next steps |
| --- | --- |
| Model missing or ambiguous | Run `llmmgr list` and inspect the digest. Use an exact digest or a reference with a quant and pinned revision. |
| `inspect` says `missing` or `mismatch` | Check the configured models directory and any external symlink targets. Restore the original source or reimport changed content as a new set. Use `pull --refresh` for a Hub download. |
| Import alias already belongs to another set | Inspect the existing alias. Choose a distinct alias for the second set or edit the original aliases in the TUI. |
| No compatible engine | Check `llmmgr engine recipes --no-sync` for architecture, driver and library requirements. Install a compatible variant explicitly. See [hardware](hardware.md). |
| Engine exits before readiness | Use `llmmgr logs` to find the failed instance and `llmmgr logs <instance>` to read stderr. Check memory, context size and required libraries. |
| Launch revocation check fails | Inspect `llmmgr logs <instance>` and the `REVOKED` column in `llmmgr engine list`. A pin cannot override a known revocation. Select a verified replacement and recheck the catalog. |
| Listener ownership check fails | Make sure the server uses its assigned port and stays in the supervisor's process group. Check [how the supervisor verifies the listener](external-engines.md#health-checks) on your platform. |
| Router returns 404 | Match the public catalog ID exactly, check router exposure and reload the catalog. |
| Responses or Messages returns 400 | Check the exact path in the model's `endpoints` and compare the [engine version](engine-native-matrix.md). Send uncompressed JSON with a single top-level string `model`. Try a [minimal request](native-apis.md) before adding tools or images. |
| Messages works but token counting fails | Check `/v1/messages/count_tokens` separately. The router cannot estimate a missing native count. |
| Client returns 401 | Use the configured router key. Remove duplicate credentials and inherited provider tokens. Only the two Anthropic POST routes accept `x-api-key`. |
| Client receives 404 at `/v1/v1/messages` | Set the Anthropic base URL to the router root. OpenAI SDKs use the base URL ending in `/v1`. |
| Stream stops or a response ID disappears | Check engine exit logs and eviction metrics. Resume with explicit history when possible. Check for completed tool side effects before retrying. |
| Router returns 503 | Check provisioning, hardware fit and startup logs. Serving never downloads a missing engine or model. |
| Engine ran out of memory while loading a model | Check free RAM and VRAM on the serving host. For llama.cpp with a nonzero `gpu-layers` value (including `-1`), clear the field in the preset to let llama.cpp choose how many layers to offload. Setting `0` selects CPU. For text models, try a shorter context or fewer parallel slots. A draft model also needs memory. The router returns HTTP 503 with a memory hint and leaves saved settings unchanged. |
| Qwen4 reports a missing embedded MTP block | Some GGUF exports declare a prediction layer but omit its tensors. For a single-file Qwen4 model with this mismatch, change `spec-type` to `none` in the catalog or use `--spec-type none` on a direct run. To keep embedded MTP, choose weights that include the prediction block. Run `llmmgr catalog check <id>` and reload the router after editing the entry. |
| Router returns 429 | Check queue pressure. Retry after current streams finish. |
| Inference returns `502 upstream_error` | The message identifies a resident engine or a serving node. Check whether that process is running and reachable. An invalid response can mean malformed output or a transfer interrupted after the backend sent its headers. A disconnected or canceled request may already have reached the backend, so check its state before resubmitting. |
| Router returns `504 queue_timeout` | All parallel slots stayed busy until the request deadline. Check the serving node’s active and queued counts with `llmmgr cluster status`. |
| Router returns `504 load_timeout` | Compare cold-load duration with the [request and startup deadlines](configuration.md#configtoml). |
| Master or mesh node returns `504 upstream_timeout` | The worker did not return response headers in time. Check worker logs and connectivity before retrying. The worker may already have processed the request. |
| Removal refused | Stop the active workload. Check `llmmgr ps` for remaining leases. |

## Cluster routing

| Symptom | Checks and next steps |
| --- | --- |
| Mesh discovery works in only one direction | If A cannot see B, check that B lists A in `mesh_peers`. Verify B can reach A and A can call back to B. Check `llmmgr cluster status --json` locally on both hosts. |
| A busy mesh node keeps queueing | Check for a pinned ID, matching replica weights, explicit `--slots`, spare host capacity and `--replicate-on-busy` on the receiving router. See [mesh settings](cluster.md#mesh-mode). |
| Worker missing | Run `llmmgr cluster status --json` on the worker. Check `registered`, its master URL, matching membership tokens and direct connectivity in both directions. |
| Status fails or returns 401 | Use the local listening IP and port with `--address`. Supply the running router's API key in the environment or private file, including after a one-time launch override. A standalone router has no cluster snapshot. |
| Worker lists an ID but the master returns 404 | Check provisioning, capacity and `models[].conflicts` on the master. See [replica checks](cluster.md#verify-placement). |
| Image chat fails intermittently | Verify that every provider of that ID's chat endpoint accepts images. Separate text-only and vision replicas under different IDs. |
| Credential editor will not open | Check that `credentials.toml` is readable, private and contains only the two supported [credential fields](configuration.md#credentialstoml). Avoid displaying secret values. |

## External engines (`external:<name>`)

- **Validation or placeholder errors:** Run `llmmgr engine external validate` and `llmmgr engine external explain <name> <model-ref>` to check `external-engines.toml` without launching the binary. Move optional runtime flags (`--ctx-size`, `--n-gpu-layers`, `--mmproj`, etc.) into `[[engines.<name>.optional_args]]` or set `[defaults]`.
- **Missing executable or Python venv tools not found:** Ensure `executable` is a clean absolute path with execute permission. Because `llmmgr` runs external engines with a sanitized environment, explicitly set `VIRTUAL_ENV` and `PATH` under `[engines.<name>.environment]` for Python virtual environments.
- **Router healthy but model unavailable** — `/healthz` only checks the router. Check `llmmgr engine external list` for an enabled, available entry and the startup log for the model's provisioning error. If validation passed but the list is empty, check the config path in `llmmgr engine external validate --json`. An absent file counts as an empty configuration.
- **Health timeout** — Confirm the child listens on `${HOST}:${PORT}` and returns a ready status (default `200`) at `health.path` without redirecting. For slow starts, check `health.startup_timeout` and the [CLI or TUI overrides](external-engines.md#health-checks). The router's `--load-timeout` separately bounds the client's wait.
- **Unexpected evictions** — Check the scheduling policy from `engine external explain`. A fixed `resources.gpu_index` alone cannot enforce CUDA placement. Wire `${MAIN_GPU}` into the launch arguments or environment and review the [resource settings](external-engines.md#resource-scheduling-and-multi-gpu-placement).
- **Benchmark refused or profile skipped** — Verify the server implements streaming chat and declares `chat_completions = true`. Preview the requested settings with `llmmgr engine external explain <name> <model-ref> --profile <profile>`. Remove unsupported options or map them in the definition before retrying.

See [External Inference Engines — Troubleshooting](external-engines.md#troubleshooting) for the full checklist.

For a bug report include the version, platform, engine variant, selected quantization and relevant redacted log lines. Omit tokens, signed URLs and private prompts.
