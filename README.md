# llm-manager (`llmmgr`)

Run local models from a terminal or serve several models through one OpenAI-compatible endpoint. The CLI and terminal UI share model storage, engine selection and process supervision. Use `--explain` to see why an engine was selected.

## Install

The installer supports Linux x86_64, Linux ARM64 and Apple Silicon macOS. It checks the release archive against its SHA-256 manifest and installs to `~/.local/bin`. Make sure that directory is on your `PATH`.

```sh
curl -fsSL https://raw.githubusercontent.com/mavericm1/llm-manager/main/scripts/install.sh | sh
llmmgr --version
```

You can also run `nix run github:mavericm1/llm-manager -- --help`, use the [Docker guide](docs/docker.md), or download a [release](https://github.com/mavericm1/llm-manager/releases).

<details>
<summary>Download and verify a specific Linux x86_64 release</summary>

Run in an empty directory. Set `VERSION` to the desired release tag.

```sh
set -eu
VERSION=${VERSION:-v0.5.4}
asset="llmmgr-$VERSION-linux-x86_64.tar.gz"
base="https://github.com/mavericm1/llm-manager/releases/download/$VERSION"
curl -fsSLO "$base/$asset"
curl -fsSLO "$base/SHA256SUMS.txt"
awk -v file="$asset" '$2 == file {print}' SHA256SUMS.txt | sha256sum -c -
tar -xzf "$asset" llmmgr
./llmmgr --version
```

</details>

## Run a model

For a model from Hugging Face, check which quantizations fit your hardware. Use the same full reference for download and launch.

```sh
llmmgr quants hf:Qwen/Qwen3-8B-GGUF
ref=hf:Qwen/Qwen3-8B-GGUF:Q4_K_M
llmmgr pull "$ref"
llmmgr run "$ref" --explain
```

For a local file, replace `./model.gguf` with its path. This example makes an independent copy and registers the public ID `mymodel` for the router.

```sh
llmmgr import ./model.gguf --copy --alias mymodel --catalog
llmmgr inspect mymodel
llmmgr run mymodel --explain
```

On a fresh host, `run` can download a compatible verified engine. It prints the engine endpoint and stays in the foreground. Press Ctrl+C to stop it. For a small local test, use the [bundled fixture](docs/model-management.md#offline-smoke-test).

### Basalt and Strata

Run `llmmgr engine recipes` to check GPU compatibility. These experimental engines run a private Python server with a native GPU worker. Install them directly from the pinned upstream recipes. The CLI and TUI use the same installer.

**Basalt v0.11.0** requires Linux x86_64, an NVIDIA Blackwell GPU (SM 120), AVX2, glibc 2.38+, an NVIDIA driver at least 580.95.05 and host CUDA 13 cuBLAS. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first. llmmgr checks `uv --version` before downloading Basalt. It runs frozen sync in a private environment, which may download Python and locked wheels even with a local archive. Keep the interpreter available after installation.

```sh
llmmgr engine install-prebuilt basalt/prebuilt-cuda13
llmmgr import ./model.basalt --alias my-basalt
llmmgr run my-basalt --engine basalt --explain
```

**Strata v0.2.40** bundles Python and needs no uv installation. Choose one worker from the [release feed](https://github.com/Niko1221/Strata/releases/download/v0.2.40/strata-feed.json). Linux workers require x86_64 and glibc 2.34+. llmmgr checks AMD targets with `rocminfo` and Intel Arc with `sycl-ls`. If the tool is missing or reports no matching device, selection skips that variant.

| Recipe | GPU requirement |
| --- | --- |
| `strata/prebuilt-cuda12` | NVIDIA including RTX 3090, driver 575.51+ |
| `strata/prebuilt-cuda13` | NVIDIA including RTX 3090, driver 580.65+ |
| `strata/prebuilt-hip-halo` | AMD Strix Halo, gfx1151 |
| `strata/prebuilt-hip-rx6000` | AMD gfx1030, gfx1031 or gfx1032 |
| `strata/prebuilt-hip-rx7900` | AMD gfx1100, gfx1101 or gfx1102 |
| `strata/prebuilt-hip-rx9070` | AMD gfx1200 or gfx1201 |
| `strata/prebuilt-sycl` | Intel Arc via Level Zero |
| `strata/prebuilt-metal` | Apple Silicon Mac with Metal |

See the [upstream backend audit](docs/evidence/engine-backend-audit.md) for other engines. For example, on an RTX 3090 you can install the CUDA 12 worker and inspect selection for a local pack.

```sh
llmmgr engine install-prebuilt strata/prebuilt-cuda12
llmmgr import ./full-pack --alias my-strata
llmmgr run my-strata --engine strata --explain
```

Model support starts with local [single-file Basalt v2 packs](https://github.com/jesdga95/basalt/blob/v0.11.0/docs/model-file.md) and [Strata full packs](https://github.com/Niko1221/Strata/blob/v0.2.40/terminal/tools/strata_pack.py). For Strata, place the original PLE table GGUF at `ple.gguf` alongside `experts.bin`, `dense.bin`, `embd.bin`, `index.txt` and `manifest.json`. The `tokenizer/` subdirectory must contain `vocab.json`, `merges.txt`, `token_type.json` and `tokenizer.json`. Use regular files throughout. The importer hashes the required files and ignores upstream launcher configs. Use `--copy` for an independent copy or keep the originals in place.

Both adapters support streaming chat and context size. Leave GPU layer counts and other tuning flags unset. Automatic selection only considers each engine for its matching pack format. Multipart Basalt packs, Strata native GGUF layouts, automatic pack downloads and bulk scanning of packs are unsupported.

**Copying a catalog entry** keeps the same model files and runtime settings. Switching a GGUF entry to Strata cannot convert it into a pack. For Qwen4-35B-A3B, upstream runs `strata` from the `strata-q4-lite` package after preparing the model. llmmgr lacks that package and preparation step. Keep a compatible GGUF engine for that entry. See [Basalt and Strata model files](docs/evidence/pack-models.md) for examples and version requirements.

Send the exact router ID from `GET /v1/models` in client requests. Local import aliases only work as router IDs when exposed under the same name.

## Serve models

After the local example, stop the foreground engine and start the router.

```sh
llmmgr serve --host 127.0.0.1 --port 8080
```

In a second terminal, check availability and send a request.

```sh
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mymodel","messages":[{"role":"user","content":"Hello"}]}'
```

These commands assume loopback defaults with no configured API key. The router only serves exposed catalog entries. Provision models and engines before serving. See [operations](docs/operations.md) for authentication, reloads and monitoring.

## Terminal UI

Run `llmmgr tui` to browse the Hub, import models, manage engines, chat, benchmark and monitor running processes. Press `:` for the command palette or `?` for shortcuts. See the [TUI guide](docs/tui.md).

![Command palette showing dashboard, models, Hub, inference, engines, catalog, logs and benchmark actions](docs/palette.svg)

## Engines and hardware

Use `llmmgr engine recipes` to see host compatibility for the recipes embedded in your binary. GGUF engines include llama.cpp and ik_llama.cpp. mistral.rs also supports safetensors snapshots. Available CPU, CUDA, Vulkan and Metal variants depend on the engine and platform.

[Hardware selection](docs/hardware.md) · [Engine matrix, release provenance and linkage](docs/engines.md) · [Redistribution review](docs/licensing/redistribution-review.md)

## How it works

```mermaid
flowchart LR
  CLI[CLI] --> App[Workload resolution]
  TUI[Terminal UI] --> App
  App --> Store[(Five JSON stores)]
  App --> Models[Model files]
  App --> Installer[Engine installer]
  App -->|direct run| Supervisor
  App -->|provisioned catalog| Router
  Client[API client] --> Router
  Router -->|load and evict| Supervisor
  Supervisor -->|spawn and monitor| Engines[Engine subprocesses]
  Router -->|loopback HTTP| Engines
```

## Documentation

- [Quickstart and build walkthrough](docs/quickstart.md) · [CLI reference](docs/cli.md) · [Agent skills](skills/README.md)
- [Configuration and storage](docs/configuration.md) · [Model management](docs/model-management.md) · [Troubleshooting](docs/troubleshooting.md)
- [Upgrading](docs/upgrading.md) · [Changelog](CHANGELOG.md) · [Evidence reports](docs/evidence/)

## Contributing

Read the [contributor guide](docs/contributing.md), [agent guide](AGENTGUIDE.md), [architecture](ARCHITECTURE.md) and [contracts](docs/contracts/). Build with `nix build .#llmmgr` and verify with `nix flake check`. The contributor guide also covers the Docker development environment.
