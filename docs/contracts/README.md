# Contracts

Frozen interface and schema specifications shared across the CLI, TUI, build pipeline and release validators:

- [Recipe Schema v1](recipe-schema.md) — `recipes/<engine>/source.toml` + `<variant>.toml` merge, validation, and prebuilt/build staging rules.
- [Registry Schema v1](registry-schema.md) — Minisign-signed channel snapshot format, trust sequence, monotonicity, and revocations.
- [Store Layout](store-layout.md) — XDG layout and the five schema-versioned (`"schema": 1`) JSON state files, locking order, and atomic writes.
- [Runtime Adapter](runtime-adapter.md) — Process supervision lifecycle, capabilities, health probes, error classes, and engine adapter contract.
