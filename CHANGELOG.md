# Changelog

## v0.5.3 (unreleased)

- New GGUF imports keep copies, symlinks and projector combinations separate. Reimporting adds aliases and reports conflicts.
- Pinned downloads respect quantization and vision options. Removing a model distinguishes identical filenames in different directories.
- Text and JSON inspection agree on file-size mismatches.
- Managed model removal and startup lease registration are coordinated. Shared router aliases use the resident engine's model ID.
- The CLI and TUI share workload selection and catalog resolution. The TUI preview includes rejected recipes.
- Added [operational guides](docs/operations.md) and a [generated command reference](docs/cli.md). Review [upgrade notes](docs/upgrading.md) for existing libraries.
