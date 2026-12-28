# Quickstart

Run a model locally, then send it a chat request through the router. These commands work with the installed CLI on Linux (x86_64 or ARM64) and Apple Silicon macOS.

**Other setups** · [NixOS and Nix](nixos.md) · [Docker](docker.md) · [Build from source](contributing.md)

## 1. Install the CLI

If `llmmgr --version` already works, skip to [choose a model](#2-choose-a-model). Otherwise, use the installer or download a [release archive](https://github.com/mavericm1/llm-manager/releases).

```sh
curl -fsSL https://raw.githubusercontent.com/mavericm1/llm-manager/main/scripts/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
llmmgr --version
```

The installer checks the archive against its SHA-256 manifest. The export applies to this shell. Add it to your shell startup file if the directory is missing in new terminals.

Prefer an interactive session? Run `llmmgr tui` and open **Hub** to browse models. See the [terminal UI guide](tui.md).

## 2. Choose a model

Pick **one** of the following options. Keep the same terminal open so the next commands can use `$model`.

### Download from Hugging Face

```sh
llmmgr quants hf:Qwen/Qwen3-8B-GGUF
```

Check the download size and estimated memory fit before proceeding. If Q4_K_M is too large, [find a smaller model](workflows.md#find-and-import-models).

```sh
model=hf:Qwen/Qwen3-8B-GGUF:Q4_K_M
llmmgr pull "$model"
```

If prompted, press Enter to skip optional files.

### Use a local GGUF

Replace `./model.gguf` with the path to a chat model. This makes a separate copy.

```sh
model=mychat
llmmgr import ./model.gguf --copy --alias "$model"
```

## 3. Run it locally

```sh
llmmgr run "$model" --explain
```

The first run can download a verified engine. Look for the selected engine and its local endpoint. Press Ctrl+C to stop it before continuing.

If the engine fails to start, run `llmmgr engine recipes --no-sync` and check the [hardware guide](hardware.md). GPU engines need compatible host drivers. A compatible CPU engine can run without a GPU.

## 4. Send a chat request

In the same terminal, give the model the public ID `demo` and start the router. The router uses the files and engine you just tested.

```sh
llmmgr catalog add demo "$model"
llmmgr serve --standalone --host 127.0.0.1 --port 8080
```

Open a second terminal. This example assumes the default local setup without an API key. If you configured one, follow the [authentication guide](operations.md).

```sh
curl -fsS http://127.0.0.1:8080/v1/models
```

Look for `demo` and confirm that it supports chat completions. Then send a message.

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"demo","messages":[{"role":"user","content":"Hello"}]}'
```

Find the reply in `choices[0].message.content`. The first request can take longer while the engine loads. Stop the router with Ctrl+C in the first terminal.

## Where to go next

- [Connect a client](native-apis.md) or [serve across machines](cluster.md).
- [Compare engines and save a profile](workflows.md#profiles-and-benchmarks).
- [Import a library](workflows.md#find-and-import-models) or [install an engine manually](workflows.md#install-a-prebuilt-engine).
- [Troubleshoot startup](troubleshooting.md) or [inspect logs](workflows.md#inspect-state-and-logs).
