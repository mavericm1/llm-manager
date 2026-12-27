# Contributing to llm-manager

Welcome! This guide covers everything you need to build, test and verify
`llmmgr` — either entirely in **Docker** (no Nix installation required) or
with **native Nix / NixOS**.

Before you touch anything, read the two mandatory documents:

1. [`AGENTGUIDE.md`](../AGENTGUIDE.md) — mandatory onboarding & workflow rules
   (frozen).
2. [`ARCHITECTURE.md`](../ARCHITECTURE.md) — the design (frozen spec).

> The [bundled skills](../skills/README.md) cover CLI and router operations,
> external engine setup and model tuning. When changing the CLI or configuration
> schema, check the affected skill examples alongside the user guides.

---

## 1. Developing with Docker (no Nix installation required)

### Prerequisites

- **Docker** (any recent version) and **Docker Compose v2**
  (`docker compose version` should print `Docker Compose version v2.x` or
  newer).
- That's it. The dev image ships Nix; every tool (Go, `golangci-lint`,
  `shellcheck`, `cmake`, `ninja`, `verify-elf`, `taplo`, `minisign`, …) comes
  from the pinned `flake.lock` inside the container.

### How it works

`docker-compose.yml` builds `Dockerfile.dev` (base: `nixos/nix`) into
`llm-manager-dev:local` and bind-mounts this repo at `/workspace`. The
entrypoint (`docker/dev-entrypoint.sh`) dispatches:

| You run | Entrypoint executes |
| --- | --- |
| `docker compose run --rm dev` (no args) | `nix develop` — interactive dev shell |
| `docker compose run --rm dev nix flake check` | `nix flake check` (raw Nix passthrough) |
| `docker compose run --rm dev go test ./...` | `nix develop --command go test ./...` |
| `docker compose run --rm dev bash` | `nix develop --command bash` (shell inside the dev shell) |

### Interactive dev shell

```sh
docker compose build          # first time only (~1 min; Nix itself is cached)
docker compose run --rm dev   # → nix develop: Go, linters, cmake, ninja, ...
```

Inside the shell you have the exact same toolchain as native `nix develop`.
On Apple Silicon, Docker runs the `aarch64-linux` shell in a Linux VM; it
cannot build or exercise the native macOS Metal backend. The native
`aarch64-darwin` shell omits Linux-only ELF and tracing tools. Engine packages
and release checks remain supported on `x86_64-linux` only.

### One-off commands

```sh
docker compose run --rm dev go test ./...
docker compose run --rm dev golangci-lint run
docker compose run --rm dev nix flake check
docker compose run --rm dev ./scripts/package-llmmgr.sh --version v0.6.4
docker compose run --rm dev python3 -m unittest discover -s build/tests -v
docker compose run --rm dev nix build .#llmmgr
docker compose run --rm dev nix run .#llmmgr -- --version
```

**First-run note:** the first `nix develop` / `nix flake check` downloads the
whole Nix store closure (Go toolchain, linters, nixpkgs, …) into the named
volume `nix-store` — this can take several minutes. It is a **one-time** cost:
the volumes (`nix-store`, `nix-cache`, `go-mod-cache`, `go-build-cache`)
persist across container runs, so every subsequent
`docker compose run --rm dev ...` starts in under a second.

### Sandbox caveat (Docker vs native Nix)

Inside the container, `Dockerfile.dev` configures Nix with `sandbox = false`
(and `filter-syscalls = false`) so it runs **unprivileged** — no
`--privileged` needed. **Native Nix (host, NixOS, CI) always runs with the
full sandbox.** Nothing you do differently in Docker is a substitute for the
hermetic native verification below; treat `nix flake check` results from
either environment as equivalent gates.

### Testing `llmmgr serve` with published ports

Port `8080` is published on `127.0.0.1` only when the service is started with
ports (`up` / `--service-ports`); plain `docker compose run --rm dev ...`
never touches host port 8080:

```sh
docker compose run --rm --service-ports dev \
  nix run .#llmmgr -- serve --host 0.0.0.0 --port 8080 --api-key dev-secret
# from the host (non-loopback binds require --api-key by design):
curl -s -H "Authorization: Bearer dev-secret" http://127.0.0.1:8080/v1/models
```

### Optional: NVIDIA GPU passthrough

To test CUDA builds / GPU inference inside the container (host needs
`nvidia-container-toolkit`):

```sh
docker compose run --rm --gpus all dev
```

or uncomment the `deploy.resources.reservations.devices` snippet in
`docker-compose.yml` to always grant GPUs to the `dev` service.

### Cleanup

```sh
docker compose down -v            # removes containers + named volumes (Nix store cache!)
docker rmi llm-manager-dev:local  # optional: drop the dev image
```

`down -v` deletes the cached Nix store — the next run re-downloads it. Use
plain `docker compose down` when you just want to stop containers and keep
the cache.

---

## 2. Developing with native Nix / NixOS

On a supported Linux host (`x86_64-linux` / `aarch64-linux`) or Apple Silicon
macOS (`aarch64-darwin`) with Nix installed, from the repo root (`packages` and
`apps` support all three platforms; `nix flake check` currently targets
`x86_64-linux`):

```sh
nix develop                                   # dev shell (same tools as Docker)
nix build .#llmmgr                            # → ./result/bin/llmmgr (fully static)
nix run .#llmmgr -- --help                    # run straight from the flake
nix flake check                               # the full verification gate
```

The development shell defaults to `CGO_ENABLED=0` to match release builds.
The race detector needs CGO, so the [verification checklist](#5-pr-verification-checklist)
enables it for that test command alone.

Native Nix runs with the **full sandbox** — this is the authoritative
verification path (and what CI runs).

---

## 3. Essential repo rules

- **Always `git add` new files BEFORE running Nix commands.** Nix flakes only
  see git-tracked files; an untracked file is invisible and you'll get stale
  or confusing results.
- **Five JSON state files, no SQLite.** All local state lives in five
  dedicated, schema-versioned (`"schema": 1`) JSON files under
  `~/.local/state/llm-manager/` (see `AGENTGUIDE.md` §3 and
  [`docs/contracts/store-layout.md`](contracts/store-layout.md)). Never add
  an embedded database or SQLite driver.
- **Activate the pre-commit hook** (guards the frozen docs):

  ```sh
  git config core.hooksPath .githooks
  ```

- **`ARCHITECTURE.md` and `AGENTGUIDE.md` are FROZEN.** They are protected by
  a SHA-256 pin in `flake.nix`, the pre-commit hook, and read-only file
  permissions. Never edit them; if reality conflicts with them, raise it in
  an issue/PR and wait for owner approval (see `AGENTGUIDE.md` §4).
- **Keep `flake.lock` and `go.sum` tracked and committed.** They are part of
  reproducibility — never git-ignore them.
- **Go standards:** `CGO_ENABLED=0` always, explicit error wrapping
  (`%w`), `context.Context` propagated through every layer, no `sh -c`
  shell-outs, strict path-traversal validation, never log secrets.

---

## 4. Adding or updating engine recipes

The project policy is **prebuilt-first**: when upstream ships release
binaries that pass our exact linkage/runtime gates, we verify and use them
directly (`mode = "prebuilt"`, zero self-compilation, zero re-hosting)
instead of recompiling. From-source recipes remain the pinned fallback.

### Rotate the prebuilt catalog

On the default branch, open **Actions → Update prebuilt engines → Run workflow**.
Leave **dry_run** checked to verify new archives and see the proposed changes
in the run summary. Clear it to open a PR and start CI automatically.
Scheduled runs at 00:17 and 12:17 UTC do the same. While a bot update PR
is open, automatic updates wait for it to be merged or closed. Dry runs
still work.

The [retention policy](../build/release/prebuilt-retention.toml) keeps the
two newest stable releases and ten newest nightly builds **per engine**, by
publication date (bounded per run by `max_pages`). Platform-specific GPU
families listed under `manual_families` (such as SYCL and specialized GPU
packages) stay outside general rotation and are updated independently. GitHub
prereleases and tags matching the default or engine nightly pattern count as
nightly. Drafts and releases missing any configured asset or companion are
skipped. To retain an additional existing tag, add it to the engine's `pins`
list, for example `pins = ["b13581"]` under `[engines."llama.cpp"]`. The short
variant names track the newest eligible stable release, falling back to the
latest nightly. Other releases use versioned variant names. Existing versioned
recipes participate in rotation unless pinned. Retirement affects future
catalogs and snapshots only.

For vLLM, the updater matches release tags with vLLM-Metal and checks the
wheel set for all eight targets. It keeps the stable default if only a
prerelease is available. A Metal-only nightly is ineligible until vLLM
publishes the same tag. Run
`nix develop --command python3 build/release/rotate_prebuilt.py --engine vllm`
to see the versions without writing changes.

For each new version, the updater runs `uv pip compile` for each target
platform and Python version with source builds disabled. It checks direct
wheel hashes against GitHub and runs an install dry run with required hashes.
ROCm uses the release's Python ABI and SDK. Metal uses released MLX wheels
in place of upstream Git dependencies. Review those substitutions and test
on the target hardware before deployment. Unsupported runtime changes or a
failed resolution leave the entire vLLM family unchanged.

The update PR includes the recipes, publication entries and lock files in
`internal/engines/installer/`. When the default moves, retained releases keep
their dependency pins. The updater regenerates the lock header and recipe
digest for the versioned variant. The normal release workflow signs each
lock as a separate registry artifact.

New versions reuse the approved variant set. The updater verifies new
downloads, checks Linux ELF linkage or the Darwin ARM64 Mach-O header, and
validates the candidate recipes. It separates prebuilt variants from any
shared source build before changing the pin. A failed engine stays unchanged.
Other verified changes can still get a PR and CI, but a partial failure
disables automatic merging. Review the compatibility metadata, licenses and
proposed prebuilt `PUBLISH` entries before merging a partial update. An
existing HOLD or missing approval on the template blocks rotation.

Enable **Allow GitHub Actions to create and approve pull requests** in the
repository's Actions settings. The updater dispatches **CI** on the bot
branch using the built-in token. GitHub may also show a separate PR run
waiting for approval. The dispatched run needs no manual approval.

After successful verification and Linux, Docker and macOS checks, CI merges
only the exact commit proposed by the updater. Branch rules still apply.
If the branch changes, falls behind the default branch or fails a check,
inspect the PR or close it to let the next scheduled run regenerate it.

Merging the bot's PR dispatches **release engines** on the default branch with
`source=prebuilt`, `channel=stable` and `snapshot=auto`. Approve the existing
`release-signing` environment to publish. Automatic numbering advances past
both the channel's Pages snapshot and existing release tags. If dispatch or
publication fails, run **release engines** manually with those same inputs.

For local verification, use a GitHub API token via `GITHUB_TOKEN` for large
histories. The first run can download tens of GiB. Omit `--apply` for a
dry run. Use a clean checkout for writes.

```sh
nix develop --command python3 build/release/rotate_prebuilt.py
nix develop --command python3 build/release/rotate_prebuilt.py --apply
```

### Update a single family manually

1. **Check for drift / new upstream releases:**

   ```sh
   nix develop --command ./scripts/check-upstream-releases.sh          # human report
   nix develop --command ./scripts/check-upstream-releases.sh --json   # machine-readable
   ```

2. **For prebuilt families, bump in place** with the automated updater
   (downloads + SHA-256-verifies every pinned asset, recomputes executable
   hashes, re-validates every recipe through the frozen schema validator
   before any write):

   ```sh
   nix develop --command ./scripts/update-prebuilt-recipe.sh llama.cpp-prebuilt --dry-run  # planned diff
   nix develop --command ./scripts/update-prebuilt-recipe.sh llama.cpp-prebuilt --verify-elf
   ```

3. **Validate any recipe against the frozen schema v1:**

   ```sh
   nix develop --command python3 recipes/schema/v1/validate-recipe.py <recipe.toml>
   ```

4. **Verify ELF linkage of any produced/downloaded binary** with the
   mandatory `verify-elf` gate (choose the class matching the recipe:
   `fully-static` for musl CPU builds, `driver-dependent` for CUDA,
   `prebuilt-upstream` for verified upstream release binaries):

   ```sh
   nix run .#verify-elf -- --class fully-static --arch x86_64 <binary>
   nix run .#verify-elf -- --class prebuilt-upstream --backend cuda --glibc-max 2.38 --arch x86_64 --package-root <dir> <binary>
   ```

Recipe Schema v1 is a **frozen contract**
([`docs/contracts/recipe-schema.md`](contracts/recipe-schema.md)) — do not
extend or fork it yourself; raise schema changes to the project owner.

---

## 5. PR verification checklist

Before opening a PR, run (natively or via Docker — see §1 for the
`docker compose run --rm dev ...` equivalents). These are the exact gates CI
runs (`.github/workflows/ci.yml`):

```sh
git add -A                                # Nix only sees tracked files!
nix flake check                           # docs guard + frozen-doc SHA-256, shellcheck,
                                          # contract tests, go vet/test, static-binary gate
nix develop --command golangci-lint run   # Go lint — 0 issues required
nix develop --command bash -c 'CGO_ENABLED=1 go test -race -count=1 ./internal/router/... ./internal/download/... ./internal/modelstore/... ./internal/hwdetect/... ./internal/engines/{index,installer,supervisor}/... ./internal/tui/...'
nix develop --command python3 -m unittest discover -s build/tests -v
nix develop --command python3 -m unittest discover -s tests/skills -v
nix develop --command python3 -m unittest discover -s build/release -v
nix develop --command python3 -m unittest discover -s build/verification -v
nix develop --command ./scripts/package-llmmgr.sh --version ci-smoke --target all --out-dir /tmp/llmmgr-ci-dist
(cd /tmp/llmmgr-ci-dist && sha256sum -c SHA256SUMS.txt)
```

Plus:

- [ ] Unit tests + fixtures added for your change (`go test ./...` green).
- [ ] ELF linkage verified for any built binary (`verify-elf`, `readelf -d` /
      `readelf -l`).
- [ ] `ARCHITECTURE.md` / `AGENTGUIDE.md` untouched (frozen).
- [ ] `flake.lock` / `go.sum` committed, no secrets or binaries committed.

## Updating command documentation

After changing built-in command or subcommand help, regenerate the [CLI reference](cli.md) and commit the result.

```sh
nix develop --command go test ./cmd/llmmgr -run '^TestCLIReference$' -update-cli-reference
```

The normal Go suite compares the generated text to the tracked file. The [offline example](model-management.md#offline-smoke-test) uses the tracked model fixture.
