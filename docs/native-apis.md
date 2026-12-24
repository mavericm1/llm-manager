# Local Responses and Messages APIs

`llmmgr serve` forwards each POST to the **same path** on the local engine selected for the exact public catalog ID. The engine must implement that protocol. The router never converts requests to Chat Completions, chooses a replacement model or contacts a hosted inference service. Compatibility gives no access to proprietary models.

## Discover the model's routes

[Provision and expose a model](operations.md) first. The examples use the public ID `mymodel`. Replace it throughout with your own ID. Export `LLMMGR_API_KEY` with the same private router key in both terminals before launching the router and clients. Use a dedicated local key. For an unauthenticated loopback router you can omit the authentication headers in curl.

```sh
# Router terminal
llmmgr catalog list --endpoints
llmmgr serve --host 127.0.0.1 --port 8080
```

```sh
# Client terminal
base=http://127.0.0.1:8080
curl -fsS -H "Authorization: Bearer $LLMMGR_API_KEY" "$base/v1/models"
curl -fsS -H "Authorization: Bearer $LLMMGR_API_KEY" "$base/v1/models/mymodel"
```

Check the running router's `endpoints` array for each required POST path. It distinguishes Chat Completions, legacy Completions and Embeddings. For embeddings, use a separate catalog ID configured with `--embeddings`. That ID won't accept generation requests. The `multimodal` capability and `architecture.input_modalities` describe vision. An unloaded model can be ready to use on demand. A missing model needs provisioning.

For example, `llmmgr catalog list --endpoints --json` might show these paths for a local generation model.

```json
{
  "mymodel": [
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/messages/count_tokens"
  ]
}
```

The TUI **Infer** model picker shows native paths for models discovered on the target. The CLI lists only exposed IDs. An empty array indicates no provisioned routes. The CLI resolves the local catalog and may differ from a running router until [reload](operations.md).

| POST path | Capability | Output |
| --- | --- | --- |
| `/v1/responses` | `responses` | OpenAI response JSON or SSE |
| `/v1/messages` | `anthropic_messages` | Anthropic message JSON or SSE |
| `/v1/messages/count_tokens` | `anthropic_count_tokens` | Native token count JSON |

The [version matrix](engine-native-matrix.md) distinguishes real inference from source evidence. Adding a capability tag to the catalog cannot enable a route. Unknown builds and embedding-only workloads should be treated as unavailable for these APIs.

## Try the endpoints

Send uncompressed JSON. The router preserves unknown fields, structured inputs, tool definitions and results, reasoning and thinking blocks, and numeric values. Only the top-level `model` string may change if the engine requires a different identifier. The engine validates protocol fields and decides which options to honor. The router forwards `Accept` and `Content-Type`, along with `anthropic-version` and `anthropic-beta` on Anthropic requests. Credentials and cookies stay out of engine requests. Keep secrets out of URLs.

### OpenAI Responses

```sh
curl -sS "$base/v1/responses" \
  -H "Authorization: Bearer $LLMMGR_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"mymodel","input":"Name a planet.","max_output_tokens":64,"store":false}'

curl -sS -N "$base/v1/responses" \
  -H "Authorization: Bearer $LLMMGR_API_KEY" -H 'Content-Type: application/json' \
  -H 'Accept: text/event-stream' \
  -d '{"model":"mymodel","input":[{"role":"user","content":[{"type":"input_text","text":"Name a planet."}]}],"stream":true,"max_output_tokens":64}'
```

### Anthropic Messages and token counting

Use **one** credential header per request. Both examples of authentication below use the same configured router key. The optional `?beta=true` query reaches the engine. Support for beta features depends on that engine.

```sh
curl -sS "$base/v1/messages" \
  -H "x-api-key: $LLMMGR_API_KEY" -H 'anthropic-version: 2023-06-01' \
  -H 'Content-Type: application/json' \
  -d '{"model":"mymodel","messages":[{"role":"user","content":"Name a planet."}],"max_tokens":64}'

curl -sS -N "$base/v1/messages?beta=true" \
  -H "Authorization: Bearer $LLMMGR_API_KEY" -H 'anthropic-version: 2023-06-01' \
  -H 'Content-Type: application/json' -H 'Accept: text/event-stream' \
  -d '{"model":"mymodel","messages":[{"role":"user","content":[{"type":"text","text":"Name a planet."}]}],"max_tokens":64,"stream":true}'

curl -sS "$base/v1/messages/count_tokens" \
  -H "x-api-key: $LLMMGR_API_KEY" -H 'anthropic-version: 2023-06-01' \
  -H 'Content-Type: application/json' \
  -d '{"model":"mymodel","messages":[{"role":"user","content":"Name a planet."}]}'
```

The count request can queue and start the model. The router returns the engine's count unchanged and never estimates tokens. For SSE, `-N` disables curl's output buffering. The router forwards native events in order without adding termination markers. A disconnect cancels upstream work. A partial stream is never replayed by the router.

### Check a rejection

Replace `image-only` with a **provisioned** catalog ID lacking these routes. Both requests return HTTP 400 before the router queues a load or evicts a resident. An unknown ID returns 404 instead.

```sh
curl -i "$base/v1/responses" -H "Authorization: Bearer $LLMMGR_API_KEY" \
  -H 'Content-Type: application/json' -d '{"model":"image-only","input":"Hi"}'

curl -i "$base/v1/messages/count_tokens" -H "x-api-key: $LLMMGR_API_KEY" \
  -H 'anthropic-version: 2023-06-01' -H 'Content-Type: application/json' \
  -d '{"model":"image-only","messages":[{"role":"user","content":"Hi"}]}'
```

Look for `error.code = "unsupported_endpoint"` on Responses, or `type = "error"` and `error.type = "invalid_request_error"` on Anthropic routes. The message identifies the unsupported path. See [troubleshooting](troubleshooting.md) for other failures.

## Configure clients

These examples target the loopback router with authentication enabled. Try curl first. Client settings below follow the linked official documentation. Successful curl requests alone do not establish full coding-agent compatibility. Start the CLIs in a disposable working directory with unrelated provider credentials and integrations disabled.

### Codex CLI

Allow context space for client instructions and tool schemas. See the [tested Codex configuration and tool limitations](engine-native-matrix.md#client-and-tool-checks).

Use a temporary [Codex home and custom model provider](https://developers.openai.com/codex/config-advanced/). The provider base includes `/v1`. The [configuration reference](https://developers.openai.com/codex/config-reference/) describes HTTP transport and search settings.

```sh
(
  set -eu
  CODEX_HOME=$(mktemp -d)
  export CODEX_HOME
  cat >"$CODEX_HOME/config.toml" <<'TOML'
model = "mymodel"
model_provider = "llmmgr"
web_search = "disabled"

[model_providers.llmmgr]
name = "Local llmmgr"
base_url = "http://127.0.0.1:8080/v1"
env_key = "LLMMGR_API_KEY"
wire_api = "responses"
supports_websockets = false
TOML
  codex
)
```

### Claude Code

Use the [gateway base URL and Bearer credential](https://code.claude.com/docs/en/llm-gateway-connect) and an [explicit model ID](https://code.claude.com/docs/en/model-config). Claude Code adds `/v1`. This first check uses a [temporary configuration directory](https://code.claude.com/docs/en/env-vars) and [disables built-in tools](https://code.claude.com/docs/en/cli-reference).

```sh
(
  set -eu
  unset ANTHROPIC_API_KEY
  CLAUDE_CONFIG_DIR=$(mktemp -d)
  export CLAUDE_CONFIG_DIR
  export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
  export ANTHROPIC_AUTH_TOKEN="$LLMMGR_API_KEY"
  export ANTHROPIC_MODEL=mymodel
  export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
  claude -p --tools "" "Name a planet."
)
```

Both subshells leave temporary client state under the system temporary directory. Remove it after testing. If a client requests other model IDs for auxiliary work, configure those IDs explicitly or disable that work. The router never substitutes a different ID.

### SDKs

Use these snippets independently in an existing client environment with the relevant SDK. The router itself requires neither SDK. Setting `max_retries=0` helps isolate failures during testing.

[OpenAI Python SDK](https://github.com/openai/openai-python) with streaming and explicit history

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1",
                api_key=os.environ["LLMMGR_API_KEY"], max_retries=0)
history = [{"role": "user", "content": "Name a planet."}]
first = client.responses.create(model="mymodel", input=history, store=False)
history.append({"role": "assistant", "content": first.output_text})
history.append({"role": "user", "content": "How many moons does it have?"})
for event in client.responses.create(model="mymodel", input=history, stream=True, store=False):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
```

[Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python) with independent [counting and generation](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/resources/messages/messages.py)

```python
import os
from anthropic import Anthropic

client = Anthropic(base_url="http://127.0.0.1:8080",
                   api_key=os.environ["LLMMGR_API_KEY"], max_retries=0)
messages = [{"role": "user", "content": "Name a planet."}]
# Omit the next line if the model lacks the count_tokens route.
print(client.messages.count_tokens(model="mymodel", messages=messages).input_tokens)
print(client.messages.create(model="mymodel", messages=messages, max_tokens=64).content)
```

## Compatibility limits

- **State.** The router passes through `store` and `previous_response_id` without maintaining conversations. An engine can reject or ignore them. State may disappear on unload, restart, replacement or eviction. Keep history in the client, including any required tool calls and results.
- **Tools and reasoning.** The model, template, engine flags and server version determine tool selection, output format, reasoning, vision and context limits. A client must handle and authorize any local tool execution. The router supplies no hosted tools, web search, synthetic reasoning, fabricated usage or tool results.
- **Client features.** Only the listed POST routes are added. Responses retrieval, deletion, cancellation by ID, background polling, compaction, file uploads, WebSockets and conversation resources are unavailable. Some clients require additional fields, beta features or specific event sequences. Reproduce failures with the minimal requests above, then add features one at a time.

## Rerank text

Configure a dedicated, locally provisioned Qwen3 ranker using a [reviewed build and GGUF](evidence/ranking-engines.md). For example, with the local import alias `my-ranker` already present, add the public ID and reload the server catalog.

```bash
llmmgr catalog add --engine-policy llama.cpp --extra-arg=--reranking rank my-ranker
llmmgr catalog list --endpoints
curl -fsS http://127.0.0.1:8080/v1/rerank \
  -H "Authorization: Bearer $LLMMGR_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"rank","query":"capital of France","documents":["Berlin","Paris"],"top_n":1,"return_documents":true}'
```

Omit Authorization when running without a key. Supply 1–1,000 nonempty strings and a nonempty query. Results carry original zero-based indices and model-specific relevance scores in descending order. A positive integer `top_n` limits results. When `return_documents` is true the router attaches `document.text` from the original array and validates indices against a bounded 1 MiB upstream JSON response. Otherwise it streams the engine response unchanged. The same text subset works at `/rerank`, `/reranking` and `/v1/reranking`. Object documents, URL media, TEI `texts`, hosted metadata and provider-specific truncation controls are outside this subset.

## Audio, Realtime and native clients

Use `llmmgr catalog list --operations --json` for non-POST operations. Discovery lists those separately in `operations`, for example `["GET /v1/realtime"]`. Use `GET /models` as a list alias. All inference calls require an explicit public ID. The [coverage table](evidence/endpoint-coverage.md) lists deferred operations.

- [Transcription, speech and WebSocket examples](evidence/llama-audio.md) cover multipart uploads, streamed audio and the conversation handshake. Use a server-side client and a supported local voice.
- [llama.cpp examples](evidence/llama-native.md) cover `/completion`, `/infill` and the `autoload=false` option.
- [SD.cpp examples](evidence/media-endpoints.md#webui-client-examples) require a WebUI client that can set the extra `model` field.
