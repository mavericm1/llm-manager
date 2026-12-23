# Troubleshooting

| Symptom | Checks and next steps |
| --- | --- |
| Model missing or ambiguous | Run `llmmgr list` and inspect the digest. Use an exact digest or a reference with a quant and pinned revision. |
| `inspect` says `missing` or `mismatch` | Check the configured models directory and any external symlink targets. Restore the original source or reimport changed content as a new set. Use `pull --refresh` for a Hub download. |
| Import alias already belongs to another set | Inspect the existing alias. Choose a distinct alias for the second set or edit the original aliases in the TUI. |
| No compatible engine | Check `llmmgr engine recipes --no-sync` for architecture, driver and library requirements. Install a compatible variant explicitly. See [hardware](hardware.md). |
| Engine exits before readiness | Use `llmmgr logs` to find the failed instance and `llmmgr logs <instance>` to read stderr. Check memory, context size and required libraries. |
| Router returns 404 | Match the public catalog ID exactly, check router exposure and reload the catalog. |
| Router returns 503 | Check provisioning, hardware fit and startup logs. Serving never downloads a missing engine or model. |
| Router returns 429 or 504 | Check queue pressure and cold-load duration. Retry after current streams finish. Review [timeouts](configuration.md#configtoml) before increasing concurrency. |
| Removal refused | Stop the active workload. Check `llmmgr ps` for remaining leases. |

For a bug report include the version, platform, engine variant, selected quantization and relevant redacted log lines. Omit tokens, signed URLs and private prompts.
