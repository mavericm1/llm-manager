# llm-manager

Run local LLMs and serve several models through one API. `llmmgr` can install a verified inference engine, explain why it picked that build and measure how well it runs your model.

[Quickstart](docs/quickstart.md) · [Install](#install) · [Run a model](#run-a-model) · [Terminal UI](#terminal-ui) · [Serve models](#serve-models) · [Docs](#documentation)

## What you can do

- **Reuse your models.** Pull from Hugging Face or import local files. Try the same GGUF or safetensors weights across compatible engines.
- **See what fits.** Check quantizations against available memory. Inspect the engine choice with `--explain` or override it with `--engine`.
- **Tune on your machine.** Compare engines and settings with `llmmgr optimize`, then save a profile for latency, throughput or memory.
- **Browse, chat and benchmark.** Open `llmmgr tui` to work with the same models and engines you use on the command line.
- **Route by model ID.** Send requests to one machine or a cluster. OpenAI and Anthropic endpoint support depends on the engine.

## Install

The installer verifies the release archive against its SHA-256 manifest and places `llmmgr` in `~/.local/bin`. Use these commands on Linux (x86_64 or ARM64) or Apple Silicon macOS. On [NixOS](docs/nixos.md), start with the flake wrapper.

```sh
curl -fsSL https://raw.githubusercontent.com/mavericm1/llm-manager/main/scripts/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
llmmgr --version
```

[Docker](docs/docker.md) · [Release archives](https://github.com/mavericm1/llm-manager/releases)

<details>
<summary>Download and verify a specific Linux x86_64 release</summary>

Run in an empty directory. Set `VERSION` to the desired release tag.

```sh
set -eu
VERSION=${VERSION:-v0.6.4}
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

Check the estimated memory fit before downloading. This example uses Qwen3 8B at Q4_K_M. If you choose another model, use its full reference for both the download and the router.

```sh
llmmgr quants hf:Qwen/Qwen3-8B-GGUF
ref=hf:Qwen/Qwen3-8B-GGUF:Q4_K_M
llmmgr pull "$ref"
llmmgr run "$ref" --explain
```

Press Enter to skip optional files if prompted. On first launch, `llmmgr` can download a verified engine. It explains the selection, prints the endpoint and runs in the foreground. Press Ctrl+C to stop it.

### Import a local file

Already have a GGUF? Replace `./model.gguf` with its path. This makes an independent copy and gives it the local alias `mymodel`.

```sh
llmmgr import ./model.gguf --copy --alias mymodel
llmmgr run mymodel --explain
```

For a smaller test, try the [bundled fixture](docs/model-management.md#offline-smoke-test).

## Terminal UI

Run `llmmgr tui` to browse Hugging Face, import local weights, chat, benchmark and monitor processes. The CLI and terminal UI share your models and engine installs.

![Command palette showing dashboard, models, Hub, inference, engines, catalog, logs and benchmark actions](docs/palette.svg)

Press `:` for the command palette or `?` for shortcuts. On the Dashboard, press `c` to inspect cluster nodes and models. See the [terminal UI guide](docs/tui.md).

## Serve models

For the Qwen example, stop the foreground engine with Ctrl+C. Register the same weights under the public ID `qwen3-8b` and start a local router. The router needs the model and engine installed in advance.

```sh
llmmgr catalog add qwen3-8b hf:Qwen/Qwen3-8B-GGUF:Q4_K_M
llmmgr serve --standalone --host 127.0.0.1 --port 8080
```

In a second terminal, list the models and send a chat request. This example assumes loopback defaults with no API key.

```sh
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-8b","messages":[{"role":"user","content":"Hello"}]}'
```

For the local import, register it with `llmmgr catalog add local-model mymodel` before starting the router and use `local-model` in the request. Clients always send the public ID from `/v1/models`.

### Connect a client

Check each model’s `endpoints` before connecting. OpenAI Responses, Anthropic Messages and token counting require native engine support. See [Codex CLI, Claude Code and SDK examples](docs/native-apis.md), the [engine compatibility matrix](docs/engine-native-matrix.md) and [endpoint coverage](docs/evidence/endpoint-coverage.md) for image, audio, embedding and other workloads.

By default the router keeps one model loaded at a time. With enough memory, use `--max-loaded 2` to keep two resident. See [operations](docs/operations.md) for authentication, live catalog reloads and monitoring.

### Serve across machines

In a [mesh](docs/cluster.md#mesh-mode), clients can connect to any node. For a single entry point, run a master with workers. The master prefers ready replicas before loading another copy. Each request runs on one host, so the model must fit there.

Use a private encrypted network, a shared cluster token and separate API keys. Follow the [cluster setup guide](docs/cluster.md) to configure addresses and credentials.

## Benchmark and tune

Which engine works best for your model on this machine? Stop any running example first. Measure the imported `mymodel` and compare installed managed engines and settings.

```sh
llmmgr bench mymodel
llmmgr optimize mymodel --goal balanced --save-profile balanced-fast
```

You can also optimize for latency, throughput or memory. The saved profile holds runtime settings. Select the winning engine separately when you run the model. See [profiles and benchmarks](docs/workflows.md#profiles-and-benchmarks).

## Engines and hardware

Use `llmmgr engine recipes` to check builds for your host. Support for CPU, CUDA, ROCm/HIP, SYCL, Vulkan and Metal varies by engine and platform. Check the [hardware guide](docs/hardware.md) and [engine matrix](docs/engines.md).

- **Text** — llama.cpp, ik_llama.cpp, mistral.rs, prism-llama.cpp, llamAmpere, llama-cpp-turboquant and seppia.
- **vLLM** — select [vLLM](docs/engines.md#vllm) explicitly with `--engine vllm` for local safetensors snapshots.
- **Images** — stable-diffusion.cpp serves image generation and editing through `sd-server`.
- **Your own server** — define an [external engine](docs/external-engines.md) and select it explicitly. The manager starts and supervises the process.

### Model compatibility

Reuse GGUF files or Hugging Face safetensors snapshots across engines that support the format and architecture. Copying a catalog entry reuses the same files and runtime settings. See [model portability](docs/evidence/engine-qualification.md#model-portability).

### Optional GGUF files and speculative decoding

Use `llmmgr quants` to find draft models, adapters and support files. Select **Companion files** in the Hub or use `--companion` when pulling. A compatible llama.cpp build can use `--spec-type` and `--draft-model` on launch. See [companion files and draft models](docs/workflows.md#companion-files-and-draft-models) for examples.

## How it works

The CLI and terminal UI resolve a model and engine from the same inventory. For a direct run, the supervisor starts and monitors the engine. For API requests, the router looks up the public model ID, loads or evicts engines as needed and forwards requests over loopback HTTP. See the [architecture](ARCHITECTURE.md).

<details>
<summary>See how the CLI, terminal UI and router share engines</summary>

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

</details>

## Documentation

- **Get started** — [Quickstart](docs/quickstart.md) · [CLI](docs/cli.md) · [Terminal UI](docs/tui.md) · [Docker](docs/docker.md) · [NixOS and Nix](docs/nixos.md)
- **Manage models** — [Model management](docs/model-management.md) · [Engine workflows](docs/workflows.md) · [Build engines](docs/build-engines.md)
- **Operate** — [Router](docs/operations.md) · [Cluster](docs/cluster.md) · [Configuration](docs/configuration.md) · [Troubleshooting](docs/troubleshooting.md)
- **Explore** — [Agent skills](skills/README.md) · [Evidence reports](docs/evidence/README.md) · [Redistribution review](docs/licensing/redistribution-review.md)
- **Upgrade** — [Upgrade guide](docs/upgrading.md) · [Changelog](CHANGELOG.md)

## Contributing

Read the [contributor guide](docs/contributing.md), [agent guide](AGENTGUIDE.md), [architecture](ARCHITECTURE.md) and [contracts](docs/contracts/README.md). Choose [Docker](docs/contributing.md) or the [Nix build instructions](docs/nixos.md#build-from-source).
