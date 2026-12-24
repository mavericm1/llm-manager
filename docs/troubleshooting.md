# Troubleshooting

| Symptom | Checks and next steps |
| --- | --- |
| Model missing or ambiguous | Run `llmmgr list` and inspect the digest. Use an exact digest or a reference with a quant and pinned revision. |
| `inspect` says `missing` or `mismatch` | Check the configured models directory and any external symlink targets. Restore the original source or reimport changed content as a new set. Use `pull --refresh` for a Hub download. |
| Import alias already belongs to another set | Inspect the existing alias. Choose a distinct alias for the second set or edit the original aliases in the TUI. |
| No compatible engine | Check `llmmgr engine recipes --no-sync` for architecture, driver and library requirements. Install a compatible variant explicitly. See [hardware](hardware.md). |
| Engine exits before readiness | Use `llmmgr logs` to find the failed instance and `llmmgr logs <instance>` to read stderr. Check memory, context size and required libraries. |
| Router returns 404 | Match the public catalog ID exactly, check router exposure and reload the catalog. |
| Responses or Messages returns 400 | Check the exact path in the model's `endpoints` and compare the [engine version](engine-native-matrix.md). Send uncompressed JSON with a single top-level string `model`. Try a [minimal request](native-apis.md) before adding tools or images. |
| Messages works but token counting fails | Check `/v1/messages/count_tokens` separately. The router cannot estimate a missing native count. |
| Client returns 401 | Use the configured router key. Remove duplicate credentials and inherited provider tokens. Only the two Anthropic POST routes accept `x-api-key`. |
| Client receives 404 at `/v1/v1/messages` | Set the Anthropic base URL to the router root. OpenAI SDKs use the base URL ending in `/v1`. |
| Stream stops or a response ID disappears | Check engine exit logs and eviction metrics. Resume with explicit history when possible. Check for completed tool side effects before retrying. |
| Router returns 503 | Check provisioning, hardware fit and startup logs. Serving never downloads a missing engine or model. |
| Router returns 429 or 504 | Check queue pressure and cold-load duration. Retry after current streams finish. Review [timeouts](configuration.md#configtoml) before increasing concurrency. |
| Removal refused | Stop the active workload. Check `llmmgr ps` for remaining leases. |

For a bug report include the version, platform, engine variant, selected quantization and relevant redacted log lines. Omit tokens, signed URLs and private prompts.
