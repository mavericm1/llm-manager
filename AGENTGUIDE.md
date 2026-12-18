# AGENTGUIDE — mandatory onboarding for every subagent

This file is the first thing **every** agent (and human contributor) reads before
touching this repository. It defines non-negotiable workflow rules. `ARCHITECTURE.md`
defines the design. When they disagree, stop and raise it with the manager — do
not pick one silently.

## 1. Purpose & reading order

1. Read this `AGENTGUIDE.md` in full.
2. Then read the relevant sections of `ARCHITECTURE.md`:
   - §1 purpose & process boundary · §2 CLI & model identity
   - §3 local state & model acquisition (JSON stores, XDG layout)
   - §4 recipes & build provenance · §5 linkage policy & engine matrix
   - §6 registry & trust · §7 adapters & supervision · §8 hardware & selection
   - §9 router · §10 repo layout · §11 phases & work split · §12 open questions
3. Read your assigned workstream row in §11 and the frozen contracts listed
   there before writing any code.

## 2. Mandatory Nix workflow (NixOS)

This project is **Nix & NixOS first-class**. The flake (`flake.nix`,
`flake.lock`, `nix/`) is the authoritative build, dev-shell, verification and
tooling environment on NixOS and Linux.

- **NEVER rely on system-installed tools outside Nix.** Run all Go, build,
  lint, ELF-check, packaging and test commands via
  `nix develop --command ...`, `nix build` or `nix flake check`.
- **Always `git add` new files BEFORE running `nix develop`, `nix build` or
  `nix flake check`.** Nix flakes only see git-tracked files in a repo; an
  untracked file is invisible and stale results will confuse you.
- **If a task needs a new tool, add it to `flake.nix`** (devShell packages) and
  verify with `nix flake check`. Do not install tools ad hoc.
- **Static linking rules on NixOS:**
  - Go: `CGO_ENABLED=0`, built via `buildGoModule` → fully static binary.
  - CPU engines (`cpu-generic`, `cpu-avx2`): built hermetically via
    `pkgs.pkgsStatic` (musl) → `fully-static` ELF: zero `DT_NEEDED`, no
    `PT_INTERP`; portable across NixOS and all x86_64 Linux distros.
  - GPU engine releases (`driver-dependent`, `cuda12` / `vulkan`): distro-portable
    binaries must **never** leak `/nix/store` into `PT_INTERP`, `RPATH` or
    `RUNPATH`. `PT_INTERP` must be the standard `/lib64/ld-linux-x86-64.so.2`
    against an old-glibc baseline (AlmaLinux 8 / Ubuntu 22.04), orchestrated via
    Nix-managed tooling and pinned container definitions.
- Verify ELF linkage of any built binary with `readelf -d` / `readelf -l`
  before declaring it done.

## 3. Mandatory JSON state architecture (no SQLite, no embedded DB)

Local state is **five dedicated, schema-versioned (`"schema": 1`) JSON files**
under `~/.local/state/llm-manager/` (honoring `XDG_STATE_HOME`). Never add an
embedded database or any SQLite driver; the five JSON files are the only state.

| File | Responsibilities |
| --- | --- |
| `knownRecipes.json` | Known engine build recipes, source pins, variant metadata, recipe revisions |
| `downloadableModels.json` | Known/configured downloadable-model catalog: canonical HF refs, quants, aliases, router-allowed model definitions |
| `modelInventory.json` | Locally downloaded/imported model file sets: member records (`role`, `relative_path`, `size`, `sha256`), set digest, parsed GGUF metadata, shared file references, last-used timestamps |
| `engineList.json` | Verified engines/variants from signed registry snapshots, channel monotonic snapshot high-water marks, expiry, revocations |
| `engineInventory.json` | Locally installed/built engine packages, active & last-known-good pointers, pins, active process leases (PID + process start identity) |

Non-negotiable write rules:

- **Atomic write:** read-modify-write under lock → write a sibling `.tmp` file
  in the same directory → `fsync` the temp file → atomic `rename` over the
  target → `fsync` the directory.
- **Per-file `flock`** under `~/.local/state/llm-manager/locks/<name>.lock`.
- **Deterministic lock order** for any multi-file update (prevents deadlocks):
  `knownRecipes` → `downloadableModels` → `modelInventory` → `engineList` →
  `engineInventory`.
- **Never hold file locks** across network I/O, downloads or engine startup.
- Every document carries an explicit `"schema": 1`; unknown versions fail loudly.

## 4. Subagent responsibilities & boundaries

- **Stay strictly within your assigned workstream ID** (e.g. `0A`, `1D`) and
  your owned files/directories listed in `ARCHITECTURE.md` §10–§11. Do not
  "helpfully" edit another workstream's files.
- **Never unilaterally alter frozen shared contracts:**
  - `0A` recipe schema
  - `0B` registry/index schema
  - `1A` JSON store / XDG layout (the five files, locking, atomicity)
  - `1B` runtime adapter interface

  If a contract is insufficient for your task, **raise it to the manager** in
  your handoff report; do not fork or extend it yourself.
- **Go standards:**
  - `CGO_ENABLED=0` always; clean package boundaries.
  - Explicit error wrapping (`fmt.Errorf("...: %w", err)`); propagate
    `context.Context` through every layer.
  - No `sh -c` shell-outs; use `exec.Command` with individual validated args.
  - Strict path-traversal and symlink-escape validation on every path derived
    from input, archive entries or the Hub.
  - Never log secrets: `HF_TOKEN`, bearer keys, signed URLs, credentials.
- **Verification before finishing:**
  - Write unit tests + fixtures for your workstream.
  - Run all relevant tests and linters via `nix develop --command ...`
    (e.g. `go test ./...`, `golangci-lint run`, `shellcheck`).
  - For built binaries, verify ELF linkage with `readelf -d` / `readelf -l`
    (zero `DT_NEEDED` and no `PT_INTERP` for CPU static; standard interpreter
    and no `/nix/store` in `RPATH`/`RUNPATH` for GPU releases).
  - `nix flake check` must pass before you finish.
- **Git discipline:**
  - Keep changes focused; one workstream per commit where practical.
  - Never commit secrets, temp files, partial downloads or binaries.
  - Never git-ignore `flake.lock` or `go.sum`; they are part of reproducibility.
  - `git add` new files before Nix commands (see §2).

## 5. Required handoff report format

Every subagent ends with a report in exactly this shape:

```text
Workstream: <ID> — <status: done | blocked | partial>
Files created/modified:
  - <path> — <one-line summary>
Nix commands run & results:
  - <exact command> → <pass/fail + key output>
Contract assumptions / caveats / needs manager review:
  - <item or "none">
```

Include the exact commands you ran (not paraphrases), any deviations from this
guide, and anything a future agent must know about your workstream's state.