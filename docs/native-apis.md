# Local inference APIs

`llmmgr serve` forwards each POST to the **same path** on the local engine selected for the exact public catalog ID. The engine must implement that protocol. The router never converts requests to Chat Completions, chooses a replacement model or contacts a hosted inference service. Compatibility gives no access to proprietary models.

Jump to [embeddings](embeddings.md), [reranking](#rerank-text), [audio and Realtime](#audio-and-realtime),
[raw completion and infill](#raw-completion-and-infill) or [WebUI images](#webui-client-examples).
The [coverage table](evidence/endpoint-coverage.md) lists all supported and deferred routes.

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

For video attachments, check for `"video"` in `architecture.input_modalities` before sending a `video_url` content part to `/v1/chat/completions`. Catalog `--capabilities` tags are informational. The router checks the selected build and the GGUF projector's vision encoder when loading the catalog. Image support alone is insufficient. In a cluster, every replica eligible for Chat Completions under that ID must support video.

This covers [reviewed llama.cpp builds](engine-native-matrix.md) and newer official `b<N>-r1` releases, plus llamAmpere v0.9.2.4, v0.9.3, v0.9.3.2 and v0.9.4 (recipe revision 1). Discovery works while unloaded. It does not test the host's decoder tools (`ffmpeg` and `ffprobe`) or guarantee support for a particular codec.

Managed `llama-server` processes do not inherit your shell's `PATH`. If the engine cannot find `ffmpeg` and `ffprobe`, add `--video-ffmpeg-dir` and the absolute directory containing both tools to your profile's `extra_args`. For example, on NixOS with both tools installed system-wide, use `extra_args = ["--video-ffmpeg-dir", "/run/current-system/sw/bin"]`. Keep any existing arguments.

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

The TUI **Infer** model picker shows native paths for models discovered on the target. The CLI lists only exposed IDs. An empty array indicates no provisioned routes. The CLI resolves the local catalog and may differ from a running router until [reload](operations.md). A [cluster master](cluster.md#verify-placement) also includes eligible worker routes. Its advertised modalities combine all providers, so verify image support on every replica of a shared chat endpoint.

| POST path | Capability | Output |
| --- | --- | --- |
| `/v1/responses` | `responses` | OpenAI response JSON or SSE |
| `/v1/messages` | `anthropic_messages` | Anthropic message JSON or SSE |
| `/v1/messages/count_tokens` | `anthropic_count_tokens` | Native token count JSON |

The [version matrix](engine-native-matrix.md) distinguishes real inference from source evidence. Adding a capability tag to the catalog cannot enable a route. Newer official llama.cpp builds with recipe revision 1 inherit the reviewed routes after b13683. Other unreviewed builds and embedding workloads do not expose these APIs.

For user-managed [external engines](external-engines.md) (`external:<name>`), native routes (`responses`, `anthropic_messages`, and `anthropic_count_tokens`) are enabled solely by operator declarations under `[engines.<name>.capabilities]` in `external-engines.toml` (disabled for embeddings-only engines and entries using `--embeddings`). `llmmgr` does not probe or verify external routes — declare only the endpoints your server actually implements. When `upstream_model_id` is configured, the router rewrites the top-level `"model"` field to that ID before forwarding.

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
history.append({"type": "message", "role": "assistant", "content": first.output_text})
history.append({"role": "user", "content": "How many moons does it have?"})
for event in client.responses.create(model="mymodel", input=history, stream=True, store=False):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
```

The example keeps a text-only history. llama.cpp b13721-r1 rejects an
assistant entry without `"type": "message"` with HTTP 400. Keep tool calls
and results as separate items if the conversation uses tools.

Two details matter with llama.cpp b13721-r1 and OpenAI Python 3.14.1.

- Use `responses.create(..., stream=True)` as above to read events. The
  higher-level `responses.stream(...)` helper tries to append to an
  `output` list that the engine omits from `response.created`.
- For typed token probabilities, use
  `chat.completions.create(..., logprobs=True, top_logprobs=2)` and read
  `choices[0].logprobs.content`. For a raw prompt, `completions.create(..., logprobs=2)`
  returns the engine's rows in `choices[0].logprobs.model_dump()["content"]`.
  The SDK's `tokens` and `token_logprobs` fields are empty on this build.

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
- **Client features.** For Responses and Messages, only the listed POST routes are available. Responses retrieval, deletion, cancellation by ID, background polling, compaction, file uploads, WebSockets and conversation resources are unavailable. Some clients require additional fields, beta features or specific event sequences. Reproduce failures with the minimal requests above, then add features one at a time.

## Rerank text

Configure a dedicated, locally provisioned Qwen3 ranker using a [reviewed build and GGUF](evidence/endpoint-verification.md#reranking). For example, with the local import alias `my-ranker` already present, add the public ID and reload the server catalog.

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

### Audio and Realtime

Check the [model and projector requirements](evidence/endpoint-verification.md#audio-and-realtime) before starting a session.

Use the public ID `audio` below or substitute your exposed ID. Omit the Authorization header on a keyless loopback router.

```bash
base=http://127.0.0.1:8080
curl -fsS "$base/v1/audio/transcriptions" -H "Authorization: Bearer $LLMMGR_API_KEY" \
  -F model=audio -F file=@sample.wav -F response_format=json
curl -fsS "$base/v1/audio/speech" -H "Authorization: Bearer $LLMMGR_API_KEY" \
  -H 'Content-Type: application/json' --output speech.wav \
  -d '{"model":"audio","voice":"female","input":"Hello.","response_format":"wav"}'
```

Upload one nonempty file with a plain filename up to 255 bytes. Do not send filenames containing path separators or directory references. Optional text fields are `prompt`, `language`, `response_format=json` and `stream=true|false`. The engine decodes the file. The router checks the entire form, rejects duplicate fields and preserves the original boundary and payload under its normal body limits.

Speech requires a model-provided voice name and input text. To save a WAV file with final RIFF and data lengths, omit `stream_format` as in the example. For live playback, `"stream_format":"audio"` lets llama.cpp start sending audio before it knows the length. Some file readers warn about the resulting unknown sizes. The router forwards the stream unchanged. Explicit `pcm` uses the model's sample rate, which can differ from 24 kHz. Voice enrollment, speaker files, URL inputs, MP3 output and SSE speech are unavailable.

For a server-side Python client with `websockets` installed, use the following handshake. No browser Origin, subprotocol or first-event model selection is accepted. Authentication and the exact ID must be available before admission. The engine initiates the session, so deferring model selection until a client event would invert that order.

```python
import json, os
from urllib.parse import urlencode
from websockets.sync.client import connect

url = "ws://127.0.0.1:8080/v1/realtime?" + urlencode({"model": "audio"})
key = os.getenv("LLMMGR_API_KEY")
headers = {"Authorization": f"Bearer {key}"} if key else {}
with connect(url, additional_headers=headers, compression=None, open_timeout=180) as ws:
    print(json.loads(ws.recv())["type"])
    ws.send(json.dumps({"type": "session.update", "session": {"type": "realtime",
                         "output_modalities": ["text"]}}))
    print(json.loads(ws.recv())["type"])
```

Send base64 mono PCM16 using `input_audio_buffer.append` at the negotiated rate. The engine owns event validation. The router checks the upstream handshake, forwards frames unchanged with bounded copy buffers and holds the resident until disconnect. A resident started under another alias returns HTTP 409. Close clients when finished. A live connection prevents idle eviction.

### Raw completion and infill

These are engine extensions. Use a provisioned public ID from
`llmmgr catalog list --endpoints`. A cold POST may load its model. Add
`?autoload=false` or `?autoload=0` to require an immediately available
resident. A cold or draining workload then returns 503. A resident with
another public alias for the same workload returns 409 because the server
reports the alias chosen at startup. Omit the query or use `true` or `1`
to allow loading. No other query parameters are accepted on these POSTs.

See the [generation and infill requirements](evidence/endpoint-verification.md#raw-completion-and-infill) for compatible builds and vocabulary checks.

Use `Content-Type: application/json` and a single string `prompt` for
[raw completion](https://github.com/ggml-org/llama.cpp/blob/d5805a310531ead22814f7be4c148252bb0bcb4b/tools/server/README.md#L547-L573).
For [infill](https://github.com/ggml-org/llama.cpp/blob/d5805a310531ead22814f7be4c148252bb0bcb4b/tools/server/README.md#L964-L982)
supply string `input_prefix` and `input_suffix`. An optional `prompt` follows
the middle marker. Optional `input_extra` chunks contain `text` and optionally
`filename`, both strings. The engine [tokenizes these strings](https://github.com/ggml-org/llama.cpp/blob/d5805a310531ead22814f7be4c148252bb0bcb4b/tools/server/server-common.cpp)
without opening any file. Both routes allow `stream`, `cache_prompt`,
`ignore_eos`, `n_predict`, `seed`, `top_k`, `temperature`, `top_p`, `min_p`,
`repeat_penalty` and an array of `stop` strings. Unreviewed fields, media
objects, slot controls and multiple generations are rejected before admission.

With a catalog ID `coder` and the server's key in `LLMMGR_API_KEY`, run

```sh
base=http://127.0.0.1:8080
curl -H "Authorization: Bearer $LLMMGR_API_KEY" "$base/models"
curl -H "Authorization: Bearer $LLMMGR_API_KEY" "$base/completion" \
  --json '{"model":"coder","prompt":"def double(x):","n_predict":16}'
curl -N -H "Authorization: Bearer $LLMMGR_API_KEY" "$base/infill?autoload=false" \
  --json '{"model":"coder","input_prefix":"def double(x):\n    return","input_suffix":"\n","n_predict":8,"stream":true}'
```

### Image output and sampling

llmmgr starts managed `sd-server` processes with `--disable-image-metadata`. This keeps the generation program and its local file paths out of generated PNG, JPEG and WebP files. Restart existing image workers after upgrading. For an operator-supplied `--engine-bin /path/to/sd-server`, pass `--extra-arg=--disable-image-metadata` if the binary supports it. Otherwise generated files may include local paths. External image servers control their own [generation metadata](https://github.com/leejet/stable-diffusion.cpp/blob/0a45f1ec4c4dde81ac8fe1b231bed42756498649/docs/guides/generation_metadata.md#file-metadata).

For an explicit step count, use the WebUI routes below when the model advertises them. The [OpenAI-style image routes in sd-server](https://github.com/leejet/stable-diffusion.cpp/blob/0a45f1ec4c4dde81ac8fe1b231bed42756498649/examples/server/api.md#openai-api-1) can ignore a top-level `steps` field. The router forwards the selected protocol without translating its options.

### WebUI client examples

Choose a [supported SD.cpp build and checkpoint](evidence/endpoint-verification.md#sdcpp-webui).

Use a client that can supply the router's additional top-level `model` selector. Set `MODEL` to an ID listing these paths under `GET /v1/models`. Supply the configured bearer key as `LLMMGR_API_KEY`, or omit the Authorization header on an unauthenticated loopback instance. The examples use jq and a local input PNG.

```bash
BASE=http://127.0.0.1:8080
jq -n --arg model "$MODEL" '{model:$model,prompt:"snow in pine trees",steps:20}' |
  curl -fsS "$BASE/sdapi/v1/txt2img" -H "Authorization: Bearer $LLMMGR_API_KEY" \
    -H 'Content-Type: application/json' --data-binary @- > generated.json

base64 < input.png | tr -d '\r\n' |
  jq -Rs --arg model "$MODEL" '{model:$model,prompt:"summer",init_images:[.],denoising_strength:0.5}' |
  curl -fsS "$BASE/sdapi/v1/img2img" -H "Authorization: Bearer $LLMMGR_API_KEY" \
    -H 'Content-Type: application/json' --data-binary @- > edited.json
```

Requests require JSON with `model` and `prompt`. Optional controls are `negative_prompt`, `sampler_name`, `scheduler`, `seed` (−1 or nonnegative), `width` and `height` (1–4096), `steps` and `clip_skip` (1–200), `batch_size` (1–4), and `cfg_scale` (0–100). Use engine-supported sampler and scheduler names. Each string field is bounded at 64 KiB encoded. Image-to-image also requires one literal base64 PNG or JPEG, with optional matching data URL prefix, up to 4096 pixels per side, and accepts `denoising_strength` (0–1). The router checks base64, header and dimensions. The engine decodes pixels. Query parameters, overrides, scripts, LoRA paths, embedded `sd_cpp_extra_args` and unrecognized fields are rejected before admission.

Responses retain `images`, `parameters` and the JSON string `info`. The engine's [generation metadata](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/docs/guides/generation_metadata.md) can contain absolute component paths. The router bounds the synchronous upstream JSON at 64 MiB (including up to 2 MiB of decoded `info`), strips PNG metadata and removes `generation_info` and `infotexts` from `info`. Backend errors preserve the HTTP status and use a generic JSON error.
