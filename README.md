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
VERSION=${VERSION:-v0.5.5}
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

### Model compatibility

Choose engines that load your GGUF files or Hugging Face safetensors snapshots directly. Check `llmmgr engine recipes` for available builds and the [backend audit](docs/evidence/engine-backend-audit.md) for other upstream options. Engine-specific model packs are outside llmmgr's scope. The [model format research](docs/evidence/pack-models.md) explains why.

**Copying a catalog entry** keeps the same model files and runtime settings. Select an engine that supports the model's format and architecture. A mismatch warning leaves the entry saved for editing.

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

Use `llmmgr engine recipes` to see host compatibility for the recipes embedded in your binary. Text engines include `llama.cpp`, `ik_llama.cpp`, `mistral.rs` (GGUF and safetensors), `prism-llama.cpp`, `llamAmpere`, `llama-cpp-turboquant`, and `seppia` (CUDA safetensors/GGUF). Image generation uses `stable-diffusion.cpp` (`sd-server`, serving `POST /v1/images/generations` and `POST /v1/images/edits`). Linux x86_64 users can select Intel GPUs with `--backend sycl` and AMD GPUs with `--backend rocm` or `--backend hip`. CUDA, Vulkan, Metal and CPU availability also depends on the engine and platform. See [GPU runtime requirements](docs/hardware.md).

[vLLM](docs/engines.md#vllm-on-one-nvidia-gpu) is available by explicit selection on Linux x86_64 with NVIDIA CUDA. Use `--engine vllm` with a compatible safetensors snapshot. The first install downloads a private Python runtime and CUDA wheels on demand.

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

- [Quickstart and build walkthrough](docs/quickstart.md) · [CLI reference](docs/cli.md) · [Terminal UI guide](docs/tui.md) · [Docker guide](docs/docker.md)
- [Operating the router](docs/operations.md) · [Configuration and storage](docs/configuration.md) · [Model management](docs/model-management.md) · [vLLM](docs/engines.md#vllm-on-one-nvidia-gpu) is available by explicit selection on Linux x86_64 with NVIDIA CUDA. Use `--engine vllm` with a compatible safetensors snapshot. The first install downloads a private Python runtime and CUDA wheels on demand.

[Hardware selection](docs/hardware.md) · [Engine matrix](docs/engines.md)
- [Troubleshooting](docs/troubleshooting.md) · [Upgrading](docs/upgrading.md) · [Changelog](CHANGELOG.md) · [Agent skills](skills/README.md) · [Evidence reports](docs/evidence/README.md)

## Contributing

Read the [contributor guide](docs/contributing.md), [agent guide](AGENTGUIDE.md), [architecture](ARCHITECTURE.md) and [contracts](docs/contracts/README.md). Build with `nix build .#llmmgr` and verify with `nix flake check`. The contributor guide also covers the Docker development environment.
