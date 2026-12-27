# Endpoint verification

The [coverage table](endpoint-coverage.md) records which operations are exposed.
The [engine matrix](../engine-native-matrix.md#source-pins) identifies the revisions
reviewed for each workload. Source checks establish handler behavior at those
pins. The runtime results below apply only to the named builds and fixtures.

The [catalog](../../internal/app/native.go) also assumes forward compatibility
for official llama.cpp registry and managed upstream builds named `b<N>-r1`
with `N > 13683`. Eligible generation workloads inherit Responses, Messages
and token counting. Reranking, audio, Realtime, raw completion and infill
each retain the model and launch requirements below. The [version tests](../../internal/app/native_test.go)
and [model fixtures](../../internal/app/expanded_test.go) check discovery
for newer builds, including `b13721-r1`, without running inference.

| Workload | Strongest recorded check | Remaining limits |
| --- | --- | --- |
| Reranking | Four paths through the router, including document restoration | Qwen3 on llama.cpp b13449 CPU AVX2 and llamAmpere v0.9.3.2 CUDA |
| Audio and Realtime | WAV upload, generated audio and WebSocket session update | No full conversation or quality measurement |
| Raw completion | llama.cpp and ik_llama.cpp on CPU, llamAmpere on CUDA | Only the tested builds and fixtures |
| Infill | JSON and SSE on resident Qwen3-Coder and Qwen3-VL models | No assessment of generated code |
| SD.cpp WebUI | Source, simulated success and binary route registration | No image generated with real weights |

Run the [optional integration tests](../../internal/app/expanded_real_test.go)
with local fixtures and the staged b13449-r1 CPU AVX2 server. The tests skip
missing prerequisites. Check the verbose output for each subtest.

```sh
nix develop --command go test -count=1 -timeout=7m -v ./internal/app -run '^TestExpandedReal$'
```

During endpoint verification, an ik_llama.cpp Messages request returned 502
and a corrupt-model process once exited without an error. Both tests passed
ten isolated repetitions and the final suite. The cause remains unresolved.

## Reranking

[Cohere Rerank v1](https://docs.cohere.com/v1/reference/rerank) defines the
`POST /v1/rerank` operation. The text subset takes a model ID, a query string,
an ordered array of document strings and optional `top_n` and
`return_documents`. For each result, `index` identifies the original array
position, even when two documents have identical text. Scores are specific
to the local model. No hosted request ID or billing metadata is promised.

The three additional POST paths `/rerank`, `/reranking` and `/v1/reranking`
are llama.cpp aliases. All four paths use the same upstream path as the
incoming request and require JSON. They expose one capability.

### Build and model checks

The [pinned sources](../engine-native-matrix.md#source-pins)
cover each reviewed recipe revision. All use `-r1`.

| Engine | Reviewed versions | Evidence |
| --- | --- | --- |
| llama.cpp | b13449 | Source and direct CPU AVX2 inference |
| llama.cpp | b13494, b13665, b13673, b13675–b13683 | Source |
| prism-llama.cpp | Prism 10831, 12128, 12178, 12220, 12232, 12303, 12335, 12368, 12387, 12389 | Source |
| llamAmpere | v0.9.2.4, v0.9.3 | Source |
| llamAmpere | v0.9.3.2 | Source and supervised CUDA inference |
| llama-cpp-turboquant | tqp-v0.3.0, tqp-v0.4.0 | Source |

Each pin registers all four paths with the same handler. The pins share the
same result formatter, rank pooling value and Qwen3 classification head
support. These b13449 links show the checks to repeat for a new build.

1. The [argument handler](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/common/arg.cpp#L3608-L3615)
   sets both embedding mode and rank pooling with either `--rerank` or
   `--reranking`. The equivalent explicit profile uses `--embedding` or
   `--embeddings` with `--pooling rank`. The manager's normalized
   `embeddings` option supplies `--embeddings` too. Use separate arguments. The inline spelling `--pooling=rank` is recognized as a ranking request but is outside the verified launch forms.
   The rank profile permits only these extra arguments and no projector.
   Prefer `extra_args = ["--reranking"]`. The existing runtime options
   and residency key retain the exact launch arguments.
2. The [pooling enum](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/include/llama.h#L180-L186)
   assigns rank the value 4. The reviewed workload requires a primary
   GGUF declaring `general.architecture` as `qwen3` and
   `qwen3.pooling_type` as uint32 4. The bounded reader excludes
   missing, mistyped, duplicate and unrelated pooling declarations. A
   regular embedding model lacks this evidence. Use a dedicated reranker
   such as the [Qwen3 model](https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/tree/a02f48bb4f057028298c21fa033da2b30d7742d5)
   with a [classification head](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/src/models/qwen3.cpp#L29).
3. The [registrations](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/server/server.cpp#L226-L229)
   select a [handler](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/server/server-context.cpp#L7209-L7355)
   requiring both switches internally. The router excludes `texts` because it
   selects a different wire format. It excludes object inputs because some
   builds resolve media URLs.
4. The [formatter](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/server/server-common.cpp#L1833-L1877)
   sorts by descending `relevance_score`, preserves the zero-based index,
   and clips the array to `top_n`. A missing limit returns all results.
   The engine omits documents even when requested. The router uses those
   indices to attach `document.text` only on explicit opt-in.

### Direct inference check

The unmodified b13449-r1 CPU AVX2 server used the Qwen3 GGUF linked above
(SHA-256 `22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48`).
The loopback server used `--alias reranker --no-webui --threads 2
--ctx-size 512 --parallel 1` with separate runs for `--reranking`,
`--rerank` and `--embeddings --pooling rank`.

```json
{
  "model": "reranker",
  "query": "What is the capital of France?",
  "documents": ["Trains are fast.", "Paris is the capital of France.", "Berlin is the capital of Germany."],
  "top_n": 2,
  "return_documents": true
}
```

All four paths returned indices 1 and 2, with scores approximately 0.998
and 0.00066. The direct response also carried `model`, `object` and
`usage`. This test checks the engine's native response before the router
attaches requested documents. It provides no GPU or model-quality guarantee.

The [router integration test](../../internal/app/expanded_real_test.go) also verified `top_n=1` with document restoration on all four paths. A second alias on the same resident returned its requested public name. To reproduce, set `LLMMGR_TEST_RANK_GGUF` to the absolute path of the Qwen3 file and run `nix develop --command go test ./internal/app -run TestExpandedReal/rank -v` with the CPU AVX2 binary present.

### Other ranking candidates

- [ik_llama.cpp main-d3d432da-r1](https://github.com/ikawrakow/ik_llama.cpp/blob/d3d432da88ac67a9a16b1d7be8ed7da0b85e319b/examples/server/server.cpp)
  has no reranking handler.
- vLLM [v0.34.0-r1](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/pooling/scoring/api_router.py#L70-L99)
  and [v0.35.0-r1/r2](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/pooling/scoring/api_router.py#L70-L99)
  declare `/rerank` and `/v1/rerank` on the scoring router. Registration
  [depends on the resolved pooling task](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/pooling/utils.py#L220-L239).
  A classifier requires one label. The managed launcher and current snapshot
  metadata do not establish this scoring task before startup. Also,
  [v0.34.0](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/pooling/scoring/serving.py#L143-L177)
  always returns documents and
  [v0.35.0](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/pooling/scoring/protocol.py#L180-L185)
  defaults to returning them. Defer these builds until the launch profile
  and document behavior can both be verified.

## Audio and Realtime

The following routes are independent. The [OpenAI transcription](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create/), [speech](https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create/) and [WebSocket](https://developers.openai.com/api/docs/guides/realtime-websocket/) contracts describe the client side. The local subsets below require a provisioned model and its matching projector. The router never downloads either on demand.

| Method and public path | Selector and upstream | Media | Required evidence |
| --- | --- | --- | --- |
| POST `/v1/audio/transcriptions` | One multipart `model`, same upstream path | Multipart to JSON or SSE | Audio input, type `lfm3a` |
| POST `/v1/audio/speech` | JSON `model`, same upstream path | JSON to WAV or signed PCM16 | Audio generation, type `lfm3a_gen` |
| GET `/v1/realtime` | One URL-encoded `model` query value, same upstream path | HTTP/1.1 WebSocket, JSON conversation events | Streaming input, type `lfm3a` |

All three use the managed llama.cpp v1 adapter, GGUF architecture `lfm3`, a `clip` mmproj with modality-specific types and no generic projector type override, generation mode and no extra engine arguments. Require `clip.has_audio_encoder` and `clip.audio.projector_type` for input. Separately require `clip.has_gen_audio_encoder` and `clip.gen.audio.projector_type` for output. A vision projector alone proves neither capability. Use a compatible LFM3-Audio or Omni pair. The metadata checks cannot guarantee that two arbitrary files have compatible tensor dimensions or templates.

### Source and runtime checks

The thirteen [llama.cpp pins](../engine-native-matrix.md#source-pins) are b13449, b13494, b13665, b13673 and b13675–b13683, all r1. Each registers the three [literal routes](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/server/server.cpp#L215-L220). Source comparisons covered route registration, the server handlers, projector keys and the LFM3 streaming encoder. The later builds add internal prompt hints and a transcription template option. See the [earlier audio conversion](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/server/server-chat.cpp#L727-L833), [later handlers](https://github.com/ggml-org/llama.cpp/blob/d5805a310531ead22814f7be4c148252bb0bcb4b/tools/server/server-context.cpp#L6544-L6618), [projector selection](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/mtmd/mtmd-model.cpp#L130-L152), [streaming types](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/mtmd/mtmd.cpp#L6006-L6015) and [supported events](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/server/README.md#L1686-L1719). Other model families and forks lack this combined review.

On b13449-r1 CPU AVX2, [the optional integration test](../../internal/app/expanded_real_test.go) ran a [tiny LFM3-Omni test pair](https://huggingface.co/ggml-org-dev/tinyLFM3-Omni-for-testing-gguf/tree/c35594d03f861e4b3fde97c28a609684e770565b) through the production router and supervisor. One process returned JSON containing `text` for a silent WAV, generated RIFF audio and exchanged `session.created`, `session.update` and `session.updated` over a WebSocket. These checks cover protocol behavior. They do not assess intelligibility, recognition accuracy, GPU performance or a complete live conversation. Set `LLMMGR_TEST_AUDIO_GGUF` and `LLMMGR_TEST_AUDIO_PROJECTOR` to absolute local paths and run `nix develop --command go test ./internal/app -run TestExpandedReal/audio -v` with the CPU AVX2 build present.

### Other audio engines

- **vLLM v0.34.0-r1 and v0.35.0-r1/r2.** The [v0.34.0](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/launchers/api_server/routers.py) and [v0.35.0](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/launchers/api_server/routers.py) launchers conditionally mount speech-to-text handlers. [Whisper](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/whisper.py) uses the processor's feature extractor. The [snapshot planner](../../internal/catalog/aliases/safetensors.go) and [local importer](../../internal/modelstore/safetensors.go) omit `preprocessor_config.json`. An arbitrary untracked sibling cannot establish a managed offline workload. Both [earlier](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/speech_to_text/realtime/protocol.py) and [later](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/speech_to_text/realtime/protocol.py) Realtime protocols use 16 kHz PCM, top-level `session.update.model`, and `transcription.delta` / `transcription.done`. Even [OpenAI's dedicated transcription session](https://developers.openai.com/api/docs/guides/realtime-transcription) uses a different connection selector and nested session configuration.
- **mistral.rs v0.9.4-r1 and v0.9.5-r1.** The [v0.9.4](https://github.com/EricLBuehler/mistral.rs/blob/4400935451da5e2dc7379a3f92fbbada66557f6c/mistralrs-server-core/src/speech_generation.rs) and [v0.9.5](https://github.com/EricLBuehler/mistral.rs/blob/465191d0b0a7e2432d327b0de06204ab3f94d3a2/mistralrs-server-core/src/speech_generation.rs) handlers accept only WAV/PCM. The [speech guide](https://github.com/EricLBuehler/mistral.rs/blob/465191d0b0a7e2432d327b0de06204ab3f94d3a2/docs/src/content/docs/guides/models/use-speech-models.mdx) explains that voice, speed and instructions are ignored. The [loader](https://github.com/EricLBuehler/mistral.rs/blob/465191d0b0a7e2432d327b0de06204ab3f94d3a2/mistralrs-core/src/pipeline/speech.rs) also needs a DAC model, normally `EricB/dac_44khz`. The managed adapter supplies one offline model set. Voxtral accepts audio through chat.
- **Seppia.** The HTTP dispatchers for [v0.8.2-r1](https://github.com/sfumato-ai/seppia/blob/ea36f3c35904ffc8603fcc630f0da66388678e55/src/serve/http.cpp), [v0.8.3-r1](https://github.com/sfumato-ai/seppia/blob/2db56b2d330acfe5388029bdbba344bc5858c920/src/serve/http.cpp) and [v0.8.5-r1](https://github.com/sfumato-ai/seppia/blob/a34f3d7fe0c620d86badb84bfed6758fcef53fff/src/serve/http.cpp#L764-L782) omit these audio, Realtime and video routes.

## Raw completion and infill

For the exact commits see the [engine matrix](../engine-native-matrix.md#source-pins).
The reviewed generation builds are llama.cpp b13449, b13494, b13665, b13673
and b13675–b13683, Prism b10831, b12128, b12178, b12220, b12232, b12303,
b12335, b12368, b12387 and b12389, llamAmpere v0.9.2.4, v0.9.3 and v0.9.3.2,
llama-cpp-turboquant tqp-v0.3.0 and tqp-v0.4.0, and ik_llama.cpp
main-d3d432da. All require recipe revision r1, the corresponding managed
v1 adapter, readable GGUF metadata matching the catalog architecture,
generation mode, no decision declaration and no extra engine arguments. The alias `unknown` is
reserved because [ik_llama.cpp replaces it with a path](https://github.com/ikawrakow/ik_llama.cpp/blob/d3d432da88ac67a9a16b1d7be8ed7da0b85e319b/examples/server/server.cpp#L552-L554).

For the 28 builds using the llama-server adapter, source inspection covered
`tools/server/server.cpp`, `server-context.cpp`, `server-task.cpp` and
`src/llama-vocab.cpp` at each listed pin. The [native handlers](https://github.com/ggml-org/llama.cpp/blob/d5805a310531ead22814f7be4c148252bb0bcb4b/tools/server/server-context.cpp#L6355-L6444)
share the [completion result format](https://github.com/ggml-org/llama.cpp/blob/d5805a310531ead22814f7be4c148252bb0bcb4b/tools/server/server-task.cpp#L342-L365).
The [ik_llama.cpp handler](https://github.com/ikawrakow/ik_llama.cpp/blob/d3d432da88ac67a9a16b1d7be8ed7da0b85e319b/examples/server/server.cpp#L1214-L1286)
requires `prompt` even for [its infill route](https://github.com/ikawrakow/ik_llama.cpp/blob/d3d432da88ac67a9a16b1d7be8ed7da0b85e319b/examples/server/server.cpp#L1550-L1566).
Only its raw completion route qualifies.

The bounded GGUF reader checks for three distinct unsigned 32-bit
`tokenizer.ggml.fim_{pre,suf,mid}_token_id` values within the vocabulary.
Without explicit IDs it recognizes the [Qwen marker tokens](https://github.com/ggml-org/llama.cpp/blob/d5805a310531ead22814f7be4c148252bb0bcb4b/src/llama-vocab.cpp#L3448-L3509)
`<|fim_prefix|>`, `<|fim_suffix|>` and `<|fim_middle|>`. Other inferred
spellings are unverified. Token availability establishes protocol support,
without guaranteeing code quality.

[Router tests](../../internal/router/llama_native_test.go) use a simulated
HTTP backend for admission, JSON and SSE fidelity, alias conflicts and
credential stripping. [Metadata tests](../../internal/gguf/fim_test.go)
use generated GGUF headers.

### Real engine checks

The [supervised router tests](../../internal/router/real_test.go) exercised
`/completion` on llama.cpp b13449-r1 and ik_llama.cpp main-d3d432da-r1
on CPU AVX2 with the stories260K fixture. The [optional FIM test](../../internal/app/expanded_real_test.go)
used the local Qwen3-Coder-30B-A3B-Instruct Q4_K_M GGUF on llama.cpp
b13449-r1 CPU AVX2. Catalog resolution detected the Qwen tokens. A text
completion, a JSON infill with autoload disabled and an SSE infill all
succeeded on one cold load through the router and supervisor. The test
checks response markers and residency.

The same ranking and infill cases ran with a test-only Go overlay using
the registry's `llamAmpere/prebuilt-cuda12-sm86` v0.9.3.2-r1 server on
an RTX 3090. Qwen3-Reranker-0.6B Q8_0 passed all four paths
and the alternate model ID check. Qwen3-VL-8B-Instruct Q4_K_M passed
raw completion, JSON infill and SSE infill. These checks cover the
protocol and resident reuse. They do not evaluate generated code.

To repeat with local weights and the matching CPU binary under `build/out`,
set the absolute path to your GGUF file and run

```sh
export LLMMGR_TEST_FIM_GGUF=/path/to/model.gguf
nix develop --command go test ./internal/app -run '^TestExpandedReal$/^fim$' -count=1 -v
```

### Excluded llama.cpp operations

| Method and public path | Protocol and selector | Upstream and media | Build and workload | Decision and namespace |
| --- | --- | --- | --- | --- |
| `GET /props` | llama.cpp model properties, query `model` | Would be `GET /props`, JSON | llama.cpp b13683-r1 returns internal properties | Deferred. [The response](https://github.com/ggml-org/llama.cpp/blob/d5805a310531ead22814f7be4c148252bb0bcb4b/tools/server/server-context.cpp#L6113-L6143) includes the model path, UI configuration and potentially a connection code. No reviewed public response subset. |
| `POST /v1/systemone` | [TypeSafe System One](https://docs.typesafe.ai/api/system-one), explicit model, state and named questions | Would be the same path, JSON to JSON | llama.cpp b13449-r1 and b13683-r1 with a compatible decision model | Deferred. [Decision initialization](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/server/server-decision.cpp#L130-L225) requires the specific template, model-specific vocabulary or output head and calibration metadata. The catalog cannot verify these requirements before launch. |

## SD.cpp WebUI

The [WebUI API](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/API) and the [SD.cpp subset](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/examples/server/api.md#L552-L625) establish the wire shape. All eleven [source pins](../engine-native-matrix.md) below have byte-identical [routes_sdapi.cpp](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/examples/server/routes_sdapi.cpp) with SHA-256 `f6276ea8ccc4710a6a8f583eee837d5e2b87767457434d410606eda10e83793d`. Their [native jobs](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/examples/server/api.md#L1415-L1445) are separate.

- Require `stable-diffusion.cpp`, verified `prebuilt-upstream` origin and linkage, `sd-server` adapter v1, recipe revision 1. CPU, Vulkan and Metal use `prebuilt-<backend>` for [master-1288-addada6](https://github.com/mavericm1/llm-manager/tree/47ad59ed316650447492dd6ad6ed1aa7960f35ab/recipes/stable-diffusion.cpp) or `master-1300-43c763e`. ROCm uses `prebuilt-rocm-master-1288` on `master-1288-addada6`.
- Retained CPU, Vulkan and Metal recipes use `prebuilt-<backend>-<tag>` for `master-1290-a23ce37`, `master-1291-6dcded7`, `master-1292-3375dd8`, `master-1293-4d6d662`, `master-1294-d47b15f`, `master-1295-0ea696d`, `master-1297-56bf821`, `master-1298-20c6e04` and `master-1299-3972554`.
- Select a provisioned, single full SD 1, SD 2 or SDXL safetensors checkpoint, no extra arguments, embeddings or projector. Catalog resolution checks the [original tensor names](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/src/model_loader.cpp#L694-L751) for a four-channel U-Net, text encoder and both VAE directions in a header up to 4 MiB. The normal snapshot importer still requires root `config.json`, tokenizer data and `model.safetensors`. Shards, standalone GGUF, inpaint-specific weights, video and unknown layouts do not qualify for the WebUI routes.
- Only pinned source and simulated routing establish success here. A private Unix socket probe of the installed Vulkan `master-1288-addada6-r1` binary with `--backend cpu` and no weights returned `503 model_not_loaded` on both POSTs. No local complete SD checkpoint was available to verify generated pixels.

## Other media routes

The following native operations cannot be forwarded safely under the current catalog and job model.

| Method and path | Contract and selector | Upstream and media | Decision |
| --- | --- | --- | --- |
| GET `/sdapi/v1/loras` | WebUI listing, candidate query `model` | Same on SD.cpp, JSON | Defer. [LoRA records](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/examples/server/routes_sdapi.cpp#L669-L686) expose path fields and no managed LoRA library is provisioned. |
| GET `/sdcpp/v1/capabilities` | SD.cpp discovery, candidate query `model` | Same on SD.cpp, JSON | Defer. [Native output](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/examples/server/routes_sdcpp.cpp#L347-L385) includes checkpoint and media paths and advertises backend model selection. |
| POST `/sdcpp/v1/vid_gen` | Native job submission, JSON to 202 JSON | Same on SD.cpp | Conflict. Optional `model` is a recipe object that can replace the current model and choose component files. No verified video workload. |
| GET `/sdcpp/v1/jobs/{id}` | Native job ID to JSON including any inline result | Same on SD.cpp | Defer with submission. No public-to-private job ownership map. |
| POST `/sdcpp/v1/jobs/{id}/cancel` | Native job ID to JSON | Same on SD.cpp | Defer with submission. [Cancellation](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/examples/server/routes_sdcpp.cpp#L619-L654) removes queued work or signals an active worker. Terminal results remain. |
| POST `/audioapi/v1/tasks/run` | audio.cpp extension, JSON `model` and nested request | [Upstream generic task](https://github.com/0xShug0/audio.cpp/blob/c2b2ccca99123185612384c016b0460253e36bd1/app/server/api.md#L945-L986) documents `/v1/tasks/run`, JSON | Defer. No managed audio.cpp recipe or adapter. [Tasks](https://github.com/0xShug0/audio.cpp/blob/c2b2ccca99123185612384c016b0460253e36bd1/app/server/README.md#L275-L286) include speech synthesis, cloning, voice design, recognition and alignment. Audio, voice references and options can select server-local files. [Voice listing](https://github.com/0xShug0/audio.cpp/blob/c2b2ccca99123185612384c016b0460253e36bd1/app/server/api.md#L911-L943) is a separate GET operation. |
