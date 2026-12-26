# llm-manager (`llmmgr`)

Run local models from a terminal or serve several models through one router with OpenAI and Anthropic APIs. The CLI and terminal UI share model storage, engine selection and process supervision. Use `--explain` to see why an engine was selected.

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
VERSION=${VERSION:-v0.6.3}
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

### Optional GGUF files and speculative decoding

Interactive GGUF pulls offer optional files before downloading, including draft models, adapters, and support files such as `config.json`, `generation_config.json`, `params` and `template`. In Hub, open **Companion files** from the pull form. Use Space on individual files or **Select all**, then Ctrl+S to apply. Press Ctrl+S again in the pull form to download. In a terminal, enter file numbers, type `all`, or press Enter to skip. For scripts, `--companion all` downloads every listed companion for the selected weights. Use `--no-companions` to skip the prompt. Noninteractive pulls keep their previous defaults.

`llmmgr quants` lists companion paths and sizes. Use `--companion` once per file. A kind (`dflash`, `mtp`, `lora`, `imatrix`, `config`, `params`, or `template`) selects a single match. If several match, use the exact repository path. For example, with a compatible model and drafter you can run

```sh
llmmgr pull hf:org/model:Q4_K_M --companion dflash
llmmgr pull hf:org/drafters --companions-only --companion dflash/head.gguf
llmmgr run hf:org/model:Q4_K_M --spec-type draft-dflash2 --draft-model /absolute/path/to/head.gguf
```

The pull prints verified paths. Companions stay in the pinned repository directory and can be shared across models. They do not change a model's digest or get removed with its weights. Pulling a file leaves runtime settings unchanged.

In the Hub search or quant browser, open Pull and choose **Companion files** to toggle files in the submenu (in manual Pull forms, press Ctrl+L on **companions** to look up files for the typed reference). In **Catalog** or **Run**, use the arrows on **spec-type** to select a DFlash or MTP file in the model directory. For files in other repositories, press Ctrl+L on **draft-model** or enter an absolute path. Check **spec-type** against the target model and engine build. The picker infers the mode from the filename and directory. For embedded MTP, select `draft-mtp` and leave the path empty. Use `none` to disable speculation. Changes take effect on the next launch.

The same `--spec-type` and `--draft-model` options work with `catalog add`, `profile set` and `bench`. These options use llama.cpp arguments and require a compatible engine. LoRA adapters need their own engine arguments. Imatrix files are calibration data.

### Import a local file

For a local file, replace `./model.gguf` with its path. This example makes an independent copy and registers the public ID `mymodel` for the router.

```sh
llmmgr import ./model.gguf --copy --alias mymodel --catalog
llmmgr inspect mymodel
llmmgr run mymodel --explain
```

On a fresh host, `run` can download a compatible verified engine. It prints the engine endpoint and stays in the foreground. Press Ctrl+C to stop it. For a small local test, use the [bundled fixture](docs/model-management.md#offline-smoke-test).

### Model compatibility

Choose engines that load your GGUF files or Hugging Face safetensors snapshots directly. Check `llmmgr engine recipes` for available builds and the [backend checks](docs/evidence/engine-qualification.md#backend-checks) for other upstream options. Engine-specific model packs are outside llmmgr's scope. See [model portability](docs/evidence/engine-qualification.md#model-portability) for details.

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

See the [endpoint coverage table](docs/evidence/endpoint-coverage.md) for reranking, transcription, speech, Realtime, raw completion, infill and SD.cpp WebUI support.

For OpenAI Responses, Anthropic Messages or Anthropic token counting, check the model's `endpoints` in `GET /v1/models`. Each route requires native support in the selected local engine. See [curl, Codex CLI, Claude Code and SDK examples](docs/native-apis.md) and the [engine compatibility matrix](docs/engine-native-matrix.md).

### Serve across machines

For [mesh mode](docs/cluster.md#mesh-mode), run `llmmgr serve --mesh http://PEER:8080,http://OTHER:8080` on each host, listing the other hosts. Clients can use any node.

Run `llmmgr serve --cluster-master` on one host and `llmmgr serve --join http://MASTER:8080` on each worker. For LAN use, configure a shared cluster token, separate router API keys and reachable bind addresses in **Config → C**. You can also use [credentials.toml](docs/configuration.md#credentialstoml) or environment variables. Use a private encrypted network. The master combines live catalogs and prefers a loaded copy or an idle machine before swapping models. See [cluster setup and routing](docs/cluster.md).

## Terminal UI

Run `llmmgr tui` to browse the Hub, import models, manage engines, chat, benchmark and monitor running processes. On the Dashboard, check live cluster status or press `c` for node and model details. Press `:` for the command palette or `?` for shortcuts. See the [TUI guide](docs/tui.md).

![Command palette showing dashboard, models, Hub, inference, engines, catalog, logs and benchmark actions](docs/palette.svg)

## Engines and hardware

Use `llmmgr engine recipes` to see host compatibility for the recipes embedded in your binary. Text engines include `llama.cpp`, `ik_llama.cpp`, `mistral.rs` (GGUF and safetensors), `prism-llama.cpp`, `llamAmpere`, `llama-cpp-turboquant`, and `seppia` (CUDA safetensors/GGUF). Image generation uses `stable-diffusion.cpp` (`sd-server`, serving `POST /v1/images/generations` and `POST /v1/images/edits`). Linux x86_64 users can select Intel GPUs with `--backend sycl` and AMD GPUs with `--backend rocm` or `--backend hip`. CUDA, Vulkan, Metal and CPU availability also depends on the engine and platform. See [GPU runtime requirements](docs/hardware.md).

[vLLM](docs/engines.md#vllm) supports local safetensors snapshots by explicit selection with `--engine vllm`. The manager downloads a private Python runtime and verified wheels on first install. Recipes cover Linux CPU, CUDA, ROCm, Intel XPU and Apple Silicon CPU and Metal.

[External inference engines](docs/external-engines.md) let `llmmgr` start and supervise your own local foreground HTTP server. Define it in `~/.config/llm-manager/external-engines.toml` or in the TUI's **Engines → External** view. For a definition named `my-llama`, preview the launch without executing the binary using `llmmgr engine external explain my-llama mymodel`. Select it with `--engine external:my-llama` for `run`, `bench` or `optimize`. For `serve`, use `catalog add` with `--engine-policy external:my-llama`. Automatic selection skips external engines.

[Hardware selection](docs/hardware.md) · [Engine matrix, release provenance and linkage](docs/engines.md) · [External engines](docs/external-engines.md) · [Redistribution review](docs/licensing/redistribution-review.md)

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
- [Operating the router](docs/operations.md) · [Configuration and storage](docs/configuration.md) · [Model management](docs/model-management.md) · [vLLM](docs/engines.md#vllm) · [External engines](docs/external-engines.md) · [Hardware selection](docs/hardware.md) · [Engine matrix](docs/engines.md)
- [Troubleshooting](docs/troubleshooting.md) · [Upgrading](docs/upgrading.md) · [Changelog](CHANGELOG.md) · [Agent skills](skills/README.md) · [Evidence reports](docs/evidence/README.md)

## Contributing

Read the [contributor guide](docs/contributing.md), [agent guide](AGENTGUIDE.md), [architecture](ARCHITECTURE.md) and [contracts](docs/contracts/README.md). Build with `nix build .#llmmgr` and verify with `nix flake check`. The contributor guide also covers the Docker development environment.
