# Command reference

Generated from built-in help. Run `llmmgr <command> --help` for live usage.

## llmmgr

```text
llmmgr — package manager and runtime orchestrator for LLM inference engines and models

Usage:
  llmmgr <command> [options]

Commands:
  version              Print version, commit and build date
  run                  Resolve a model reference, ensure an engine, run and supervise it
  serve                Start the local OpenAI and Anthropic router
  cluster status       Show local cluster membership and model placement
  search               Search Hugging Face for model repositories: GGUF / safetensors (--format, --limit, --sort)
  quants               Inventory a repo's GGUF quants / safetensors snapshot with advisory host-fit hints
  pull                 Download a model without starting it
  import               Register a local GGUF or safetensors snapshot dir by copy or symlink; --scan bulk-imports a directory tree
  list                 List local model sets
  inspect              Show a resolved model set: members, hashes, metadata, aliases
  verify               Check local model files against their recorded SHA-256 hashes
  rm                   Remove a model set
  ps                   Show managed instances, workload, engine digest, PID and state
  logs                 Read, prune, or delete engine logs (including the last failed start)
  bench                Benchmark a model (server-API or llama-bench), list records, or import a verified signed community benchmark bundle (import-community)
  optimize             Measure and rank engine/profile candidates for a model: explainable recommendation from local benchmarks
  engine               Manage engine packages: list, install, install-prebuilt, recipes, update, activate, deactivate, rm, pin, unpin, rollback, prune, build, export, import, external
  catalog              Manage the downloadable-model catalog: add, list, check, rm
  profile              Manage named runtime profiles: list, show, set, rm
  tui                  Interactive terminal user interface: every llmmgr capability in one TUI
  help                 Print this help

Options:
  -h, --help           Print this help
  --version            Print version information

Run "llmmgr <command> --help" for command-specific options.
```

## engine

```text
llmmgr engine — manage engine packages

Usage:
  llmmgr engine <subcommand> [options]

Subcommands:
  list               List installed engines with pointer status
  recipes            List the recipe catalog with per-recipe host-compatibility verdicts
  install            Install a channel artifact for one family (<name>/<variant>)
  install-prebuilt   Install a mode = "prebuilt" recipe directly (verified upstream release asset)
  update             Refresh the channel index and update installed families
  activate           Promote an installed engine digest to active for its family
  deactivate         Clear a family's active engine pointer so new workloads do not select it
  rm                 Delete an installed engine package by digest (--force clears active/pin pointers)
  pin                Pin a family to an exact artifact digest
  unpin              Remove a family pin
  rollback           Promote the family's last-known-good digest back to active
  prune              Remove installs no pointer, pin or live lease references
  build              Build an engine from a recipe or ingest an already-staged build
  export             Export a signed offline bundle
  import             Import a signed offline bundle (zero network I/O)
  external           Inspect and validate operator-configured external inference engines

Run "llmmgr engine <subcommand> --help" for subcommand-specific options.
```

## engine external

```text
llmmgr engine external — inspect and validate operator-configured external inference engines

Usage:
  llmmgr engine external <subcommand> [options]

Subcommands:
  list               List configured external engines and local executable status
  show               Show detailed configuration, executable digest, and scheduling policy for one engine
  validate           Validate external-engines.toml and check local executable availability
  explain            Dry-run external engine workload resolution and command generation without launching

Run "llmmgr engine external <subcommand> --help" for subcommand-specific options.
```

## catalog

```text
llmmgr catalog — manage the downloadable-model catalog

Usage:
  llmmgr catalog <subcommand> [options]

Subcommands:
  add                Register one router-allowed downloadable model
  list               List the configured catalog entries
  check              Check local provisioning and required routes before serving
  rm                 Remove one catalog entry

Run "llmmgr catalog <subcommand> --help" for subcommand-specific options.
```

## profile

```text
llmmgr profile — manage named runtime profiles (profiles.toml)

Usage:
  llmmgr profile <subcommand> [options]

Subcommands:
  list               List the configured profiles
  show               Show one full profile record with its fingerprint
  set                Create or replace one profile (REPLACE semantics)
  rm                 Remove one profile

Run "llmmgr profile <subcommand> --help" for subcommand-specific options.
```

## logs

```text
llmmgr logs — read, prune and delete engine/server logs

Usage:
  llmmgr logs                               List available log files
  llmmgr logs [--tail <bytes>] <instance>   Print the tail of one log file
  llmmgr logs prune [--dry-run]             Delete all inactive log files (keeps active logs)
  llmmgr logs rm [--force] <log-id>...      Delete chosen log file(s) (refuses active logs without --force)

Aliases:
  rm: delete, remove

Run "llmmgr logs prune --help" or "llmmgr logs rm --help" for subcommand-specific options.
```

## bench

```text
llmmgr bench — benchmark a model and inspect benchmark records

Usage:
  llmmgr bench [options] <model-query>      Measure one locally available model
  llmmgr bench list [options]               List the saved comparable benchmark records
  llmmgr bench import-community [options]   Import a signed community benchmark bundle

Run "llmmgr bench list --help" or "llmmgr bench import-community --help"
for subcommand-specific options.
```

## Leaf command options

### llmmgr run

```text
usage: llmmgr run [options] <model-ref>

options:
  -alias string
    router-facing public model ID served under GET /v1/models (default: derived from the model reference)
  -backend string
    explicit backend filter: cpu, cuda, vulkan, sycl, rocm (hip) or metal
  -batch int
    logical batch size (0 = engine default)
  -channel string
    registry channel: stable (default) or experimental
  -ctx int
    context window in tokens (0 = engine default)
  -draft-model string
    absolute draft GGUF path (optional for embedded MTP)
  -embeddings
    request an embeddings-capable workload
  -engine string
    engine family: auto (default), an explicit name (e.g. llama.cpp), or external:<name> (default "auto")
  -engine-bin string
    external engine binary (absolute path); bypasses registry selection
  -explain
    print engine selection and continue startup (use engine external explain for a dry run)
  -extra-arg value
    additional engine argument, appended verbatim (repeatable)
  -flash-attention
    flash attention: on/off (default: engine)
  -gpu-layers value
    GPU layer offload count (-1 = all, 0 = CPU only)
  -kv-cache-type-k string
    K-cache type (f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0, iq4_nl, sjkvarn4; "" = engine default)
  -kv-cache-type-v string
    V-cache type (same vocabulary as --kv-cache-type-k)
  -profile string
    named runtime profile from profiles.toml (explicit flags override it)
  -pubkey value
    trusted Minisign public key file or inline key (repeatable)
  -quant string
    quantization override for the pull fallback
  -registry-url string
    registry base URL (overrides config engine.registry_url)
  -slots int
    parallel request slots (0 = engine default)
  -spec-type string
    llama.cpp speculative decoding: none, draft-mtp, draft-dflash, draft-dflash2, draft-simple, draft-eagle3
  -startup-timeout duration
    override startup readiness timeout (default 5m for managed engines, health.startup_timeout for external:<name>)
  -threads int
    CPU thread count (0 = engine default)
  -variant string
    managed engine variant filter (e.g. cpu-avx2)
  -vision
    request a vision workload (GGUF requires an mmproj member)
```

### llmmgr serve

```text
usage: llmmgr serve [options]

Use Bearer authentication for protected routes. Anthropic POST routes also
accept the same key in x-api-key. See llmmgr catalog list --endpoints for POST
paths and llmmgr catalog list --operations for WebSocket discovery.

options:
  -api-key string
    bearer API key (else environment, then credentials.toml)
  -channel string
    registry channel: stable (default) or experimental
  -cluster-master
    aggregate workers (cluster token from environment or credentials.toml)
  -host string
    bind host (default: config router.bind host)
  -idle-ttl duration
    unload idle engines after this duration, e.g. 30s, 5m (default: config router.idle_ttl_seconds, else 5m)
  -join string
    register with a cluster master URL
  -load-timeout duration
    bound waiting for engine readiness or a free slot per request, 504 on expiry (default: config router.load_timeout_seconds, else 7m)
  -max-body-mb int
    per-request body limit in MiB; 413 beyond (default: config router.max_body_mb, else 16)
  -max-loaded int
    number of concurrently resident models, >= 1 (default: config router.max_loaded, else 1)
  -max-queue int
    maximum queued waiters; 429 beyond (default: config router.max_queue, else 32)
  -mesh string
    advertise local models to comma-separated peer URLs and route across live peers
  -min-residency duration
    minimum time a resident engine stays before a switch (default: config router.min_residency_seconds, else 10s)
  -orphan-load-grace duration
    keep an in-flight cold load alive for retries after its last waiter leaves (default: config router.orphan_load_grace_seconds, else 30s; <0 disables)
  -placement-policy string
    multi-GPU placement policy: "single-first" (default), "tensor-split" or "cpu-only" (default: config router.placement_policy)
  -port int
    bind port; 0 selects an ephemeral port (default: config router.bind port) (default -1)
  -prefix-worker-models
    prefix worker model IDs with hostname and address tag on a master or mesh node
  -pubkey value
    trusted Minisign public key file or inline key (repeatable)
  -registry-url string
    registry base URL (overrides config engine.registry_url)
  -replicate-on-busy
    load another replica on a free host when model slots are busy (master or mesh)
  -standalone
    disable saved cluster settings for this launch
  -startup-timeout duration
    bound engine startup readiness timeout (default: config router.startup_timeout_seconds, else max(5m, --load-timeout))
```

### llmmgr cluster status

```text
Usage of cluster status:
  -address string
    local router IP:port (default router.bind) (default "127.0.0.1:8080")
  -json
    print the cluster snapshot as JSON
```

### llmmgr pull

```text
usage: llmmgr pull [options] <model-ref>

options:
  -companion value
    optional companion: all, or repeat with dflash, mtp, lora, imatrix, config, params, template or an exact path
  -companions-only
    download selected companions without weights or model registration
  -gguf-file string
    exact repository path to a GGUF weight or shard when several sets share a quant
  -include-vision
    include the vision projector (mmproj) member
  -mmproj string
    projector disambiguator when the repository has several
  -no-companions
    skip the interactive offer of optional companion files
  -quant string
    quantization override (merged with the reference quant)
  -refresh
    force the full pipeline even when a pinned set is already on disk
```

### llmmgr import

```text
usage: llmmgr import [options] <file.gguf|snapshot-dir>
       llmmgr import --scan [options] <dir>

options:
  -alias value
    record a user-chosen lookup alias on the set (repeatable)
  -catalog
    also register each imported set as a router-exposed catalog entry (downloadableModels.json)
  -copy
    copy the content into the model directory (default: symlink)
  -dry-run
    with --scan: print the discovered models without hashing or modifying any store
  -json
    print structured JSON output (progress goes to stderr)
  -mmproj string
    companion vision projector file to import alongside (GGUF file imports only)
  -name string
    display repo name (default: sanitized filename stem)
  -quant string
    quantization label
  -scan
    scan <dir> recursively for GGUF & safetensors models instead of importing a single file/snapshot
  -symlink
    create a managed symlink to the file (default)
```

### llmmgr search

```text
usage: llmmgr search [options] <query>

  <query> is the free-text Hugging Face model search term.
  Results carry the canonical "hf:<org>/<repo>" pull reference.

options:
  -format string
    format filter: gguf (default), safetensors or all (default "gguf")
  -json
    print the results as a JSON array
  -limit int
    maximum results (1-100, default 15) (default 15)
  -sort string
    ordering: downloads (default), likes, trending or lastModified (default "downloads")
```

### llmmgr quants

```text
usage: llmmgr quants [options] <hf-ref-or-alias>

  <hf-ref-or-alias> is an aliases.toml name or
  "hf:<org>/<repo>[:<quant>][@<rev>]". An explicit :<quant> still
  lists EVERY quant of the repository (with a note).

options:
  -json
    print the quant report as JSON
```

### llmmgr list

```text
Usage of list:
  -json
    print the model sets as a JSON array
```

### llmmgr inspect

```text
Usage of inspect:
  -json
    print the full inspection report as JSON
```

### llmmgr verify

```text
usage: llmmgr verify <query> | --all [--json]
  -all
    check every local model set
  -json
    print a JSON array of set and member results
```

### llmmgr rm

```text
usage: llmmgr rm <query> [--dry-run [--json] | --yes]
  -dry-run
    preview managed bytes, shared files and links without removing anything
  -json
    print the removal preview as JSON (requires --dry-run)
  -yes
    skip the confirmation prompt
```

### llmmgr ps

```text
Usage of ps:
  -json
    print the process leases as a JSON array
```

### llmmgr tui

```text
usage: llmmgr tui [options]

Start the interactive terminal user interface.

options:
  --tab             initial tab (default "dashboard")
  --no-mouse        disable mouse support (clicks and wheel scrolling)
  --registry-url    registry base URL (overrides config engine.registry_url)
  --channel         registry channel: stable (default) or experimental
  --pubkey          trusted Minisign public key file or inline key (repeatable)
  -h                print this help
```

### llmmgr bench <model-query>

```text
usage: llmmgr bench [options] <model-query>

options:
  -backend string
    explicit backend filter: cpu, cuda, vulkan, sycl, rocm (hip) or metal
  -batch int
    logical batch size (0 = engine default)
  -ctx int
    context window in tokens (0 = engine default)
  -draft-model string
    absolute draft GGUF path (optional for embedded MTP)
  -embeddings
    request an embeddings-capable workload
  -engine string
    engine family: auto (default), an explicit name (e.g. llama.cpp), or external:<name> (default "auto")
  -engine-bin string
    external engine binary (absolute path); bypasses registry selection
  -extra-arg value
    additional engine argument, appended verbatim (repeatable)
  -flash-attention
    flash attention: on/off (default: engine)
  -gen-tokens int
    generated tokens per completion (default 32)
  -gpu-layers value
    GPU layer offload count (-1 = all, 0 = CPU only)
  -json
    print the benchmark record as JSON
  -kv-cache-type-k string
    K-cache type (f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0, iq4_nl, sjkvarn4; "" = engine default)
  -kv-cache-type-v string
    V-cache type (same vocabulary as --kv-cache-type-k)
  -llama-bench string
    path to a llama-bench binary: measure kernel throughput instead of the server API
  -no-save
    do not persist the record to the benchmark cache store
  -profile string
    named runtime profile from profiles.toml (explicit flags override it)
  -prompt-tokens int
    synthetic prompt size in tokens (default 64)
  -pubkey value
    trusted Minisign public key file or inline key (repeatable)
  -registry-url string
    registry base URL (overrides config engine.registry_url)
  -runs int
    measured iterations (median aggregation) (default 3)
  -slots int
    parallel request slots (0 = engine default)
  -spec-type string
    llama.cpp speculative decoding: none, draft-mtp, draft-dflash, draft-dflash2, draft-simple, draft-eagle3
  -startup-timeout duration
    override startup readiness timeout (default 5m for managed engines, health.startup_timeout for external:<name>)
  -threads int
    CPU thread count (0 = engine default)
  -variant string
    managed engine variant filter (e.g. cpu-avx2)
  -vision
    request a vision workload (GGUF requires an mmproj member)
  -warmup int
    unrecorded warmup completions (default 1)
```

### llmmgr bench list

```text
usage: llmmgr bench list [options]

options:
  -json
    print the records as a JSON array
  -model string
    filter records by model reference substring or set digest
```

### llmmgr bench import-community

```text
usage: llmmgr bench import-community [options] <bundle.json>

options:
  -json
    print the imported bundle as JSON
  -pubkey value
    trusted Minisign public key file or inline key (repeatable)
  -registry-url string
    registry base URL (overrides config engine.registry_url)
  -sig string
    detached Minisign signature file (default: <bundle>.minisig)
```

### llmmgr optimize

```text
usage: llmmgr optimize [options] <model-query>

options:
  -engine string
    engine family: auto (all installed managed engines), an explicit name (e.g. llama.cpp), or external:<name> (default "auto")
  -engine-bin string
    external engine binary (absolute path); bypasses registry selection
  -force
    re-measure every candidate instead of reusing cached matching records
  -gen-tokens int
    generated tokens per completion (default 32)
  -goal string
    optimization goal: balanced (default), throughput, latency or memory (default "balanced")
  -json
    print the optimize report as JSON
  -profiles string
    comma-separated named profiles from profiles.toml to evaluate (default: conservative built-in candidates)
  -prompt-tokens int
    synthetic prompt size in tokens (default 32)
  -runs int
    measured iterations (median aggregation) (default 2)
  -save-profile string
    save the winning options as this named profile in profiles.toml
  -startup-timeout duration
    override startup readiness timeout (default 5m for managed engines, health.startup_timeout for external:<name>)
  -warmup int
    unrecorded warmup completions (default 1)
```

### llmmgr catalog add

```text
usage: llmmgr catalog add [options] <id> <ref>

<ref> is one of:
  hf:<org>/<repo>[:<quant>][@<rev>]     canonical Hub reference
  local:<repo>[:<quant>][@<rev>]        locally imported model set
  sha256:<64-hex>                       exact model set digest
  <alias|digest-prefix>                 an imported local model (resolved to its canonical ref)

options:
  -batch int
    logical batch size (0 = engine default)
  -capabilities string
    comma-separated capability slugs (e.g. chat,completions,embeddings,vision,multimodal,image_generation)
  -ctx int
    context window in tokens (0 = engine default)
  -description string
    human-readable description
  -draft-model string
    absolute draft GGUF path (optional for embedded MTP)
  -embeddings
    request an embeddings-capable workload
  -engine-policy string
    engine selection policy: auto, an explicit family, or external:<name> (default "auto")
  -extra-arg value
    additional engine argument, appended verbatim (repeatable)
  -flash-attention
    flash attention: on/off (default: engine)
  -gpu-layers value
    GPU layer offload count (-1 = all, 0 = CPU only)
  -kv-cache-type-k string
    K-cache type (f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0, iq4_nl, sjkvarn4; "" = engine default)
  -kv-cache-type-v string
    V-cache type (same vocabulary as --kv-cache-type-k)
  -no-router
    register the model without exposing it on the router
  -profile string
    named runtime profile from profiles.toml persisted with the entry (explicit flags override it)
  -quant string
    quantization (normalized to lowercase)
  -revision string
    pinned revision or ref (default: main)
  -slots int
    parallel request slots (0 = engine default)
  -spec-type string
    llama.cpp speculative decoding: none, draft-mtp, draft-dflash, draft-dflash2, draft-simple, draft-eagle3
  -threads int
    CPU thread count (0 = engine default)
  -vision
    request a vision workload (GGUF requires an mmproj member)
```

### llmmgr catalog list

```text
usage: llmmgr catalog list [--endpoints | --operations] [--json]
  --endpoints    list resolved POST paths for exposed catalog IDs (local only)
  --json         print JSON (entries by default, ID-to-route map with --endpoints or --operations)
  --operations   list resolved non-POST operations for exposed catalog IDs (local only)
```

### llmmgr catalog check

```text
usage: llmmgr catalog check [id] [--require route] [--json]
  -json
    print a JSON array of local provisioning results
  -require string
    require a POST path or a method and path from catalog list --operations
```

### llmmgr profile set

```text
usage: llmmgr profile set <name> [options]

options:
  -batch int
    logical batch size (0 = engine default)
  -ctx int
    context window in tokens (0 = engine default)
  -description string
    human-readable profile description
  -draft-model string
    absolute draft GGUF path (optional for embedded MTP)
  -embeddings
    request an embeddings-capable workload
  -extra-arg value
    additional engine argument, appended verbatim (repeatable)
  -flash-attention
    flash attention: on/off (default: engine)
  -gpu-layers value
    GPU layer offload count (-1 = all, 0 = CPU only)
  -kv-cache-type-k string
    K-cache type (f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0, iq4_nl, sjkvarn4; "" = engine default)
  -kv-cache-type-v string
    V-cache type (same vocabulary as --kv-cache-type-k)
  -slots int
    parallel request slots (0 = engine default)
  -spec-type string
    llama.cpp speculative decoding: none, draft-mtp, draft-dflash, draft-dflash2, draft-simple, draft-eagle3
  -threads int
    CPU thread count (0 = engine default)
  -vision
    request a vision workload (GGUF requires an mmproj member)
```

### llmmgr engine recipes

```text
usage: llmmgr engine recipes [options]

List the Recipe Schema v1 recipe catalog embedded in this binary (or a
--recipes-dir override) with a per-recipe host-compatibility verdict
(OS/arch, CPU features, glibc, NVIDIA driver/SM, Vulkan):

  llmmgr engine recipes
  llmmgr engine recipes --mode prebuilt
  llmmgr engine install-prebuilt llama.cpp/prebuilt-cpu --activate

Unless --no-sync is given, the catalog is synced into knownRecipes.json
(~/.local/state/llm-manager/) so it stays populated and inspectable.

options:
  -json
    print the recipe catalog as a JSON array
  -mode string
    filter the catalog: all (default), prebuilt or build (default "all")
  -no-sync
    skip the knownRecipes.json sync
  -recipes-dir string
    discover the catalog from this recipe directory instead of the recipes embedded in this binary
  -sync
    upsert the discovered catalog into knownRecipes.json (the default; kept for explicitness)
```

### llmmgr engine install

```text
usage: llmmgr engine install [options] <name>/<variant>

options:
  -channel string
    registry channel: stable (default) or experimental
  -digest string
    install this exact artifact digest (required when the channel lists several)
  -force
    activate even when the family is pinned to another digest
  -pubkey value
    trusted Minisign public key file or inline key (repeatable)
  -registry-url string
    registry base URL (overrides config engine.registry_url)
  -variant string
    explicit variant (e.g. cpu-avx2); alternative to the <name>/<variant> form
```

### llmmgr engine install-prebuilt

```text
usage: llmmgr engine install-prebuilt <recipe.toml | name/variant> [options]

Install a Recipe Schema v1 mode = "prebuilt" recipe directly: the pinned
official upstream release asset is SHA-256-verified, safely extracted
(in-root symlinks allowed for linkage "prebuilt-upstream") and installed
under engines/<name>/<variant>/<version>/<digest>/ with origin
"prebuilt-upstream".

  # Short name from the recipes embedded in this binary (zero checkout):
  llmmgr engine install-prebuilt llama.cpp/prebuilt-cpu --activate
  llmmgr engine install-prebuilt mistral.rs/prebuilt-cpu --activate

  # Or a recipe file on disk (verbatim historical form):
  llmmgr engine install-prebuilt recipes/llama.cpp-prebuilt/prebuilt-vulkan.toml
  llmmgr engine install-prebuilt recipe.toml --asset ./llama-bin.tar.gz --activate

options:
  -activate
    promote the new install to its family's active pointer
  -asset string
    use this local file as the pinned upstream asset (offline install; must hash to the recipe's pinned sha256)
  -companion value
    local file for one companion archive (repeatable, in recipe order)
  -force
    activate even when the family is pinned to another digest
  -json
    print the install result as JSON
  -no-nixos-patch
    skip the NixOS interpreter/RUNPATH compatibility patch for prebuilt-upstream executables
  -recipes-dir string
    resolve a <name>/<variant> short name from this recipe directory instead of the recipes embedded in this binary
```

### llmmgr engine update

```text
usage: llmmgr engine update [options]

options:
  -channel string
    registry channel: stable (default) or experimental
  -engine string
    restrict the update to one engine family
  -force
    update pinned families too (overrides the pin during activation)
  -pubkey value
    trusted Minisign public key file or inline key (repeatable)
  -registry-url string
    registry base URL (overrides config engine.registry_url)
  -variant string
    restrict the update to one variant
```

### llmmgr engine build

```text
usage: llmmgr engine build [<recipe.toml>] [options]

Build an engine package from a Recipe Schema v1 recipe (or ingest an
already-staged build directory) and install it as a local-build:

  llmmgr engine build recipes/llama.cpp/cpu-avx2.toml
  llmmgr engine build --staged-dir build/out/llama.cpp/cpu-avx2/b13449-r1

The build runs scripts/build-engine.sh with explicit arguments (never a
shell); the staged package is verified, installed under
engines/<name>/<variant>/<version>/<local-digest>/ with origin
"local-build", and the temp build output is removed.

options:
  -activate
    promote the new build to its family's active pointer
  -force
    activate even when the family is pinned to another digest
  -json
    print the build result as JSON (build output is streamed to stderr)
  -prebuilt-file string
    use this local file as the prebuilt upstream asset (prebuilt recipes only)
  -repo-root string
    repository root containing scripts/build-engine.sh (default: $LLMMGR_REPO_ROOT or ".")
  -source-dir string
    use this local git checkout as the pinned source (recipe builds only)
  -staged-dir string
    ingest an already-staged build directory (recipe-schema.md §10) instead of building from a recipe
```

### llmmgr engine export

```text
usage: llmmgr engine export --output <bundle.tar.zst> [options]

options:
  -archive value
    local verified archive file to include (repeatable); fetched from the registry when omitted
  -channel string
    registry channel: stable (default) or experimental
  -digest string
    restrict the export to one exact artifact digest
  -engine string
    restrict the export to one engine family
  -json
    print the export result as JSON
  -output string
    write the signed offline bundle to this path (required)
  -pubkey value
    trusted Minisign public key file or inline key (repeatable)
  -registry-url string
    registry base URL (overrides config engine.registry_url)
  -sig string
    snapshot.json.minisig path (default: the cached signature for the channel)
  -snapshot string
    snapshot.json path (default: the verified cached snapshot for the channel)
  -variant string
    restrict the export to one variant
```

### llmmgr engine import

```text
usage: llmmgr engine import <bundle.tar.zst> [options]

options:
  -activate
    promote each installed engine to its family's active pointer
  -digest string
    install only this exact artifact digest
  -engine string
    install only this engine family
  -force
    activate even when the family is pinned to another digest
  -json
    print the import result as JSON
  -pubkey value
    trusted Minisign public key file or inline key (repeatable)
  -registry-url string
    registry base URL (overrides config engine.registry_url)
  -variant string
    install only this variant
```

### llmmgr engine external list

```text
usage: llmmgr engine external list [options]

options:
  -json
    print configured external engines as a JSON array
```

### llmmgr engine external show

```text
usage: llmmgr engine external show [options] <name>

options:
  -json
    print the external engine details as JSON
```

### llmmgr engine external validate

```text
usage: llmmgr engine external validate [options]

options:
  -json
    print the validation report as JSON
```

### llmmgr engine external explain

```text
usage: llmmgr engine external explain [options] <name> <model-ref>

options:
  -alias string
    router-facing public model ID (default: derived from the model reference)
  -batch int
    logical batch size (0 = engine default)
  -ctx int
    context window in tokens (0 = engine default)
  -draft-model string
    absolute draft GGUF path (optional for embedded MTP)
  -embeddings
    request an embeddings-capable workload
  -extra-arg value
    additional engine argument, appended verbatim (repeatable)
  -flash-attention
    flash attention: on/off (default: engine)
  -gpu-layers value
    GPU layer offload count (-1 = all, 0 = CPU only)
  -json
    print the dry-run explanation as JSON
  -kv-cache-type-k string
    K-cache type (f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0, iq4_nl, sjkvarn4; "" = engine default)
  -kv-cache-type-v string
    V-cache type (same vocabulary as --kv-cache-type-k)
  -profile string
    named runtime profile from profiles.toml (explicit flags override it)
  -slots int
    parallel request slots (0 = engine default)
  -spec-type string
    llama.cpp speculative decoding: none, draft-mtp, draft-dflash, draft-dflash2, draft-simple, draft-eagle3
  -threads int
    CPU thread count (0 = engine default)
  -vision
    request a vision workload (GGUF requires an mmproj member)
```
