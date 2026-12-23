# Command reference

Generated from built-in help. Run `llmmgr <command> --help` for individual flags.

## llmmgr

```text
llmmgr — package manager and runtime orchestrator for LLM inference engines and models

Usage:
  llmmgr <command> [options]

Commands:
  version              Print version, commit and build date
  run                  Resolve a model reference, ensure an engine, run and supervise it
  serve                Start the OpenAI-compatible router
  search               Search Hugging Face for model repositories: GGUF / safetensors (--format, --limit, --sort)
  quants               Inventory a repo's GGUF quants / safetensors snapshot with advisory host-fit hints
  pull                 Download a model without starting it
  import               Register a local GGUF or safetensors snapshot dir by copy or symlink; --scan bulk-imports a directory tree
  list                 List local model sets
  inspect              Show a resolved model set: members, hashes, metadata, aliases
  rm                   Remove a model set
  ps                   Show managed instances, workload, engine digest, PID and state
  logs                 Read, prune, or delete engine logs (including the last failed start)
  bench                Benchmark a model (server-API or llama-bench), list records, or import a verified signed community benchmark bundle (import-community)
  optimize             Measure and rank engine/profile candidates for a model: explainable recommendation from local benchmarks
  engine               Manage engine packages: list, install, install-prebuilt, recipes, update, activate, deactivate, rm, pin, unpin, rollback, prune, build, export, import
  catalog              Manage the downloadable-model catalog: add, list, rm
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

Run "llmmgr engine <subcommand> --help" for subcommand-specific options.
```

## catalog

```text
llmmgr catalog — manage the downloadable-model catalog

Usage:
  llmmgr catalog <subcommand> [options]

Subcommands:
  add                Register one router-allowed downloadable model
  list               List the configured catalog entries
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
