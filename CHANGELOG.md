# Changelog

## v0.6.6

- Added `sjkvarn4` to the supported KV cache type options across catalog/profile forms, CLI flags, validation, and documentation.

## v0.6.5

- Fixed video input discovery on `GET /v1/models` and `GET /v1/models/{id}` for supported llama.cpp and llamAmpere vision workloads. Clusters advertise video only when every eligible chat replica supports it.

## v0.6.4

- Fixed installation of Seppia v0.8.6 CUDA 12 in the TUI and CLI. The installer now allows up to 3 GiB of unpacked files for upstream Seppia CUDA packages while keeping the existing archive and per-file limits.
- Seppia CUDA 13.4 now tracks CUDA 12.8 in automatic updates. Both variants ship at v0.8.6 with v0.8.5 retained. Select `seppia/prebuilt-cuda13` to follow new releases. Existing v0.8.3 installations keep their versioned name.

## v0.6.3

- The router and TUI check linked weights in the background. Verified models remain available while other IDs show `verifying`. A matching cluster replica (master or mesh) can serve those IDs. Otherwise clients receive HTTP 503 with `Retry-After: 5` until verification finishes.
- The default cold-load timeout is now seven minutes. Slow Vulkan detection has up to eight seconds, and concurrent callers share one probe. Newer official llama.cpp `b<N>-r1` releases inherit compatible routes after the same model and workload checks, and verified native routes are enabled for `llamAmpere v0.9.3.2-r1` and `seppia v0.8.5-r1`.
- Cluster masters and mesh routers keep failed local models visible and reject replicas with different weights. When a resident engine loses its listener, the router drains the broken instance and releases queued requests for recovery. Local upstream connections now close after `"stream": true` on affected `llama.cpp` forks (`llamAmpere`, `ik_llama.cpp`, `prism-llama.cpp`, `llama-cpp-turboquant`) to prevent post-stream `502` errors.
- Added pre-launch and runtime compatibility guards: `llamAmpere/prebuilt-cuda12-sm86` `v0.9.3.2-r1` vision workloads set `LLAMA_VISION_DYNAMIC_CACHE=0` by default to prevent prompt OOM, Qwen4 (`qwen4exp`) models missing embedded MTP blocks are rejected before launch with a `--spec-type none` hint, and invalid `HF_ENDPOINT` / `download.hf_endpoint` values no longer block local serving.
- Catalog reloads validate the complete replacement before installing external adapters. The TUI reports reload failures, preserves session overrides across refreshes and prevents a background poll from reattaching a stopping server.
- Check catalog entries and required routes offline with [`llmmgr catalog check`](docs/cli.md#llmmgr-catalog-check). Verified llama.cpp CPU builds now advertise embedding support even when offline.
- [Verify installed models](docs/model-management.md) against their SHA-256 hashes with `llmmgr verify`. Preview which files would be deleted or kept with `llmmgr rm <query> --dry-run`.
- The TUI updates catalog visibility in place and reuses provisioning checks. The dashboard and `/metrics` now show router startup and request timings.
- Generated images omit local paths, image responses preserve public model IDs, and saved speech files have finalized WAV headers.
- Improved cleanup after interrupted model imports, engine startup error reporting, and router request validation. Automatic engine selection prefers usable installed engines after updates, and `memory` optimization ranks measured memory ahead of unmeasured runs.
- Hardened engine archive and companion extraction against symlink-parent chain escapes, duplicate-entry overwrites, wrapper-directory flattening escapes, and symlink `chmod` traversal, and enforced strict `..` segment rejection before path cleaning.
- Strengthened supervisor lifecycle and listener verification: `Handle.Stop` now waits for finalization on terminal states, process-group termination tracks child reaping directly, and macOS `lsof` checks accept IPv6 loopback and wildcard listeners (`*`, `0.0.0.0`, `[::]`) while rejecting foreign process groups.
- Hardened model/engine verification and revocation checks: verified listener ownership before readiness, preserved companion revocations across index refreshes and all-channel rechecks, bound imported symlink checksums to file identity, and detected same-size edits with restored mtimes.
- Optimized router, store, installer, download, and TUI hot paths; recovered cleanly from corrupt or unreadable completed `.partial` downloads; fixed double-counted CLI/TUI scan-import results on catalog registration failures; and aligned TUI external-engine optimize filtering with CLI `ValidateWorkloadStatic`.
- Updated engine and TUI documentation (`seppia/prebuilt-cuda12` CUDA 12.8 SM targets and CLI ↔ TUI parity matrix accuracy).

## v0.6.2

- The [TUI dashboard](docs/tui.md#1-dashboard--serve-run-instances) now shows live cluster status below Router Server and details below the selected instance at 96 columns or wider. Press `c` for the full monitor.
- Cluster routers now [keep conversations on the same eligible host](docs/cluster.md#keep-a-conversation-on-one-host) for KV cache reuse. Follow-ups wait in the host’s bounded queue while independent conversations can still use other replicas. Send the same `X-Session-ID` on each turn.
- The cluster configuration editor and stopped-server launch form reload saved settings when opened. Invalid settings produce an error instead of opening a stale form.
- The TUI dashboard separates router bind addresses from client URLs and distinguishes direct model runs, local catalog entries, resident slots and cluster totals. Press `m` for all suggested addresses and metrics.

## v0.6.1

- Added [mesh mode](docs/cluster.md#mesh-mode) for masterless routing with `--mesh` or `cluster.mesh_peers`, CLI and TUI controls, and a [cluster operations skill](skills/llm-manager-cluster/SKILL.md).
- Supported JSON and streaming responses preserve the requested model ID when multiple aliases share a resident engine.
- Cluster placement accounts for direct worker traffic alongside requests from the master. Waiting for a busy parallel slot now returns HTTP 504 with `queue_timeout` on expiry. Cold-load timeouts keep `load_timeout`.
- Cluster masters and mesh nodes can [list workers separately](docs/cluster.md#select-a-specific-worker) with `--prefix-worker-models` or `cluster.prefix_worker_models`. Requests using a prefixed ID stay on that worker even when replication is enabled. The master or mesh node restores the public ID in supported JSON and streaming responses.
- Cluster masters and mesh nodes can [load another replica when busy](docs/cluster.md#load-another-replica-when-busy) with `--replicate-on-busy` or `cluster.replicate_on_busy`. This is off by default.
- The router now queues requests when all configured parallel slots are busy, including after a cold start. Router metrics and cluster status show how many requests are waiting. With `--slots 0`, the engine still manages concurrency.

## v0.6.0

- Added optional [cluster routing](docs/cluster.md) to `llmmgr serve`. The master combines live model catalogs, prefers loaded replicas and idle workers, and removes unavailable providers when their membership expires.
- Added shared CLI and TUI cluster settings, `llmmgr cluster status` with JSON output, and a live Dashboard monitor for nodes, queues and model placement. Standalone serving remains the default.
- Added optional private `credentials.toml` and masked TUI fields for router keys and cluster tokens. Loopback-only clusters can run without credentials. Missing LAN credentials trigger a warning and block startup.
- Added generic external inference server support configured via `$XDG_CONFIG_HOME/llm-manager/external-engines.toml` (`schema = 1`) and selected explicitly under the `external:<name>` namespace across `run`, `catalog`, `serve`, `bench`, `optimize`, and `llmmgr tui` (never auto-selected by `--engine auto`).
- Supports GGUF and safetensors local foreground HTTP servers with single-pass non-recursive template expansion (14 placeholders, 12 `optional_args` `when` conditions), sanitized environment restrictions, loopback-only no-redirect HTTP health checks, operator-declared OpenAI/Anthropic API capabilities, `upstream_model_id` translation, conservative multi-GPU/exclusive resource scheduling, deterministic config+executable workload identity digests, process-group worker cleanup, `SIGHUP` hot reload with last-known-good preservation, `llmmgr engine external list|show|validate|explain`, and TUI Engines/Run/Catalog integration. See [docs/external-engines.md](docs/external-engines.md).

## v0.5.8

- `llmmgr serve` forwards native OpenAI Responses, Anthropic Messages and Anthropic token counting to compatible local engines. Responses and Messages support SSE. Both Anthropic routes accept the router key via `x-api-key` or Bearer authentication.
- Model discovery lists supported inference paths. Router metrics now break down attempts, errors, active requests, streams, cancellations and elapsed time by endpoint. The proxy filters client headers and rejects ambiguous credentials.

## v0.5.7

- Hub pulls now offer a **Companion files** submenu with individual selection, **Select all** and a size summary. GPT-OSS configuration, params and template files are available there.
- Interactive pulls now offer optional DFlash, MTP, LoRA, imatrix and support files (`config.json`, `generation_config.json`, `params`, `template`) with their sizes. Use **Select all** or `--companion all` for every companion, `--companion` to select files, `--companions-only` for separate repositories or `--no-companions` to skip the prompt.
- The Catalog companion guide previews engine arguments for drafting, vision and LoRA before saving.
- Catalog and Run now list local draft files and support embedded MTP. Use Ctrl+L on `draft-model` to browse other repositories. The CLI accepts `--spec-type` and `--draft-model` for runs, benchmarks, catalog entries and profiles.
- Resuming interrupted pulls restores companion selections. Downloaded companions can be shared across models without changing the model digest.
- Compressed the 16 embedded vLLM wheel lockfiles into a single `zstd` archive (~5.8 MiB smaller binary), fixed concurrent multi-shard download journal write throttling, avoided redundant TUI inventory reloads and disk walks, and fixed vLLM GPU runtime checks, router exclusive-GPU placement, Darwin worker-group supervision, Companion Guide validation, and companion discard protection.

## v0.5.6

- Automated paired vLLM and vLLM Metal release discovery, multi-ABI ROCm Python 3.12/3.14 support, and signed Python lock rotation (retaining vLLM v0.34.0 alongside v0.35.0 across all eight targets).
- Moved active jobs to a dedicated row above the TUI footer. Concurrent jobs rotate through the row every three seconds.
- Model downloads now show overall progress, pause all shards together and resume from a single entry after a restart. Resuming a vision model restores the selected projector, even when several share a filename.
- Stopping a download keeps its resumable row without adding a failure. In Downloads, press `D` to discard one partial file or the whole download, including completed shards and vision files. Shared files are kept.
- GGUF updates distinguish same-quant releases by path and hash. Hub selections and resumed pulls keep the chosen file. The CLI accepts `pull --gguf-file`.
- Hub revision checks now offer a confirmed pull of the selected update and show which catalog entries will follow it.
- Added filtering to Engines and corrected progress for multi-archive installs and recipe downloads.
- The TUI checks local model files at startup and when opening Models. In Infer, use the arrow keys or mouse to select a model and press `u` to unselect it without clearing the conversation.

## v0.5.5

- Added opt-in signed **vLLM** (`managed-python`) runtimes with private CPython and verified on-demand `uv` across eight targets (Linux x86_64/ARM64 CPU and CUDA 13, Linux x86_64 ROCm and Intel XPU, and Apple Silicon CPU and Metal), published via `snapshot-managed.json` with lock-identity verification.

- Optimized router proxying (shared loopback transport, zero-copy model-ID rewriting, eager body-budget release, RFC 8259 JSON escape decoding, lock-free aborted-load teardown, exact idle-TTL timer scheduling, unified Apple Silicon Metal and `sd-server` multi-model placement, and SSE-safe graceful shutdown).
- Accelerated GGUF header parsing with buffered reads, parallelized hardware probes, shared `hwdetect.Prober` caching across CLI commands, deduplicated catalog resolution & installer revocation checks, wired `download.concurrent` into sharded pulls, switched `import --copy` to single-pass hash+copy, parsed ELF headers in-process via `debug/elf` during NixOS compat patching, and streamed offline bundles with companion archive support.
- Reduced idle TUI store/procfs polling, coalesced fast SSE streams without goroutine leaks, and fixed stale Logs tab/help hints.
- Fixed prebuilt engine rotation & updater workflows (single-line TOML arrays for `mistral.rs`, bounded GitHub API pagination, ZIP directory entries, `cargo.sh` `/cargo-home` mount, `install.sh` relative install dirs, and CI/Nix fileset optimizations).
- Updated documentation, generated leaf CLI reference flags in `docs/cli.md`, and agent skills references.

## v0.5.4

- Added native Linux x86_64 Intel SYCL and AMD ROCm/HIP (`--backend sycl`, `--backend rocm`/`hip`) support and expanded GPU engine recipes (`llama.cpp` SYCL/ROCm, `prism-llama.cpp` CUDA/ROCm/SYCL, `mistral.rs` CUDA 13, `seppia` CUDA 13, `stable-diffusion.cpp` ROCm).
- Required direct loading of standard model files (GGUF / Hugging Face safetensors) and retired Basalt and Strata model-pack integrations while keeping historical inventories readable.
- Added model-mismatch warnings when catalog and engine choices conflict, universal Mach-O prebuilt support on Apple Silicon, retained-engine pin preservation, pinned quant resume, and Qwen4 PLE-only download warnings.
- The Engines tab shows available releases and separates registry checks, selected updates and bulk updates. Updates skip releases already installed.
- Catalog entries follow engine updates and deletions across versioned variant names. The TUI reloads the managed router and prompts for a replacement when needed.
- CUDA memory estimates respect explicit all-layer requests. The Linux Nix app and development shell include Vulkan detection tools.

## v0.5.3

- New GGUF imports keep copies, symlinks and projector combinations separate. Reimporting adds aliases and reports conflicts.
- Pinned downloads respect quantization and vision options. Removing a model distinguishes identical filenames in different directories.
- Text and JSON inspection agree on file-size mismatches.
- Managed model removal and startup lease registration are coordinated. Shared router aliases use the resident engine's model ID.
- The CLI and TUI share workload selection and catalog resolution. The TUI preview includes rejected recipes.
- Added [operational guides](docs/operations.md) and a [generated command reference](docs/cli.md). Review [upgrade notes](docs/upgrading.md) for existing libraries.
