# Changelog

## v0.5.4 (unreleased)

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
