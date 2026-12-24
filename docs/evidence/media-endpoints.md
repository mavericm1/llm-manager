# Media route evidence and compatibility

The [llama-swap route lists](https://github.com/mostlygeek/llama-swap/blob/d23881abee857e6282d146ac42ab7f6ae1289e02/internal/server/server.go#L158-L210) identify candidates. The following tables distinguish provider contracts from native extensions. Paths in the first column are public candidates. “Same” means the upstream handler has the same HTTP method and path. Deferred and conflicting variants have no forwarding rule.

## Audio and Realtime

See [llama.cpp audio](llama-audio.md) for the positive build and workload checks. The decisions below concern the other engines and the two independent voice operations.

| Method and path | Contract and selector | Upstream and media | Decision and collision risk |
| --- | --- | --- | --- |
| POST `/v1/audio/transcriptions` | [OpenAI file transcription](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create), multipart `model` + `file` | Same on vLLM transcription workloads. Multipart to JSON or event stream | Defer vLLM pending a complete offline processor snapshot. Chat with an audio content part has different semantics. |
| POST `/v1/audio/speech` | [OpenAI speech](https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create), JSON `model`, `input`, `voice` | Same on mistral.rs Dia. JSON to WAV or raw PCM | Defer Dia. Missing secondary decoder weights and no voice selection. |
| GET `/v1/audio/voices` | Engine-specific listing, e.g. audio.cpp query `model` | Same on audio.cpp, JSON list | Defer. No managed audio.cpp preset library or equivalent verified listing. No implicit single-model selection. |
| POST `/v1/audio/voices` | [OpenAI voice creation](https://developers.openai.com/api/reference/python/resources/audio/subresources/voices/methods/create), no catalog model selector | No verified upstream. JSON or multipart to saved voice metadata | Conflict with a list operation. Creation requires persistent resource ownership, and recorded samples require consent records. |
| GET `/v1/realtime` | [OpenAI conversation](https://developers.openai.com/api/docs/guides/realtime-conversations) with explicit model query, WebSocket JSON events | Same URL on vLLM, incompatible session and event schema | Defer vLLM even with first-event inspection. Its speech-to-text protocol cannot serve a conversation. |

- **vLLM v0.34.0-r1 and v0.35.0-r1/r2.** The [v0.34.0](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/launchers/api_server/routers.py) and [v0.35.0](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/launchers/api_server/routers.py) launchers conditionally mount speech-to-text handlers. [Whisper](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/whisper.py) uses the processor's feature extractor. The [snapshot planner](../../internal/catalog/aliases/safetensors.go) and [local importer](../../internal/modelstore/safetensors.go) omit `preprocessor_config.json`. An arbitrary untracked sibling cannot establish a managed offline workload. Both [earlier](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/speech_to_text/realtime/protocol.py) and [later](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/speech_to_text/realtime/protocol.py) Realtime protocols use 16 kHz PCM, top-level `session.update.model`, and `transcription.delta` / `transcription.done`. Even [OpenAI's dedicated transcription session](https://developers.openai.com/api/docs/guides/realtime-transcription) uses a different connection selector and nested session configuration.
- **mistral.rs v0.9.4-r1 and v0.9.5-r1.** The [v0.9.4](https://github.com/EricLBuehler/mistral.rs/blob/4400935451da5e2dc7379a3f92fbbada66557f6c/mistralrs-server-core/src/speech_generation.rs) and [v0.9.5](https://github.com/EricLBuehler/mistral.rs/blob/465191d0b0a7e2432d327b0de06204ab3f94d3a2/mistralrs-server-core/src/speech_generation.rs) handlers accept only WAV/PCM. The [speech guide](https://github.com/EricLBuehler/mistral.rs/blob/465191d0b0a7e2432d327b0de06204ab3f94d3a2/docs/src/content/docs/guides/models/use-speech-models.mdx) explains that voice, speed and instructions are ignored. The [loader](https://github.com/EricLBuehler/mistral.rs/blob/465191d0b0a7e2432d327b0de06204ab3f94d3a2/mistralrs-core/src/pipeline/speech.rs) also needs a DAC model, normally `EricB/dac_44khz`. The managed adapter supplies one offline model set. Voxtral accepts audio through chat.
- **Seppia v0.8.2-r1 and v0.8.3-r1.** Neither the [earlier](https://github.com/sfumato-ai/seppia/blob/ea36f3c35904ffc8603fcc630f0da66388678e55/src/serve/http.cpp) nor [later](https://github.com/sfumato-ai/seppia/blob/2db56b2d330acfe5388029bdbba344bc5858c920/src/serve/http.cpp) HTTP dispatcher provides these audio, Realtime or video routes.

## Video jobs

The [historical OpenAI client](https://github.com/openai/openai-python/blob/v2.14.0/src/openai/resources/videos.py) describes these paths. OpenAI documents the [Videos API shutdown](https://developers.openai.com/api/docs/guides/your-data). The compatibility question is whether any managed engine implements the same workflow locally. None qualified.

| Method and path | Selector and media | Upstream and disposition |
| --- | --- | --- |
| POST `/v1/videos` | Explicit model, prompt and optional reference, multipart to JSON video | No compatible creation handler. SD.cpp enqueues a different kind of job. |
| GET `/v1/videos/{id}` | Public video ID to JSON | No provider status resource. A native job ID is local to its process. |
| GET `/v1/videos/{id}/content` | Public video ID to streamed bytes | No matching download. SD.cpp returns embedded base64 in the job result. |
| DELETE `/v1/videos/{id}` | Public video ID to JSON deletion result | No deletion handler. A request to stop active work cannot implement deletion. |

No public job IDs are issued and no route accepts an upstream ID, URL or output path. A future workflow needs per-principal handles that track the model and live process, a lease while work is active, bounded expiry, invalidation across restarts and separate deletion and cancellation tests.

## Backend-native image and task APIs

| Method and path | Contract and selector | Upstream and media | Decision |
| --- | --- | --- | --- |
| POST `/sdapi/v1/txt2img` | WebUI subset with required JSON `model` extension | Same on reviewed SD.cpp, JSON to JSON with base64 PNGs | Supported. The server uses its startup checkpoint. |
| POST `/sdapi/v1/img2img` | As above plus a single inline `init_images` item | Same on reviewed SD.cpp, JSON to JSON with base64 PNGs | Supported. Multiple images would be silently discarded upstream. |
| GET `/sdapi/v1/loras` | WebUI listing, candidate query `model` | Same on SD.cpp, JSON | Defer. [LoRA records](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/examples/server/routes_sdapi.cpp#L669-L686) expose path fields and no managed LoRA library is provisioned. |
| GET `/sdcpp/v1/capabilities` | SD.cpp discovery, candidate query `model` | Same on SD.cpp, JSON | Defer. [Native output](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/examples/server/routes_sdcpp.cpp#L347-L385) includes checkpoint and media paths and advertises backend model selection. |
| POST `/sdcpp/v1/vid_gen` | Native job submission, JSON to 202 JSON | Same on SD.cpp | Conflict. Optional `model` is a recipe object that can replace the current model and choose component files. No verified video workload. |
| GET `/sdcpp/v1/jobs/{id}` | Native job ID to JSON including any inline result | Same on SD.cpp | Defer with submission. No public-to-private job ownership map. |
| POST `/sdcpp/v1/jobs/{id}/cancel` | Native job ID to JSON | Same on SD.cpp | Defer with submission. [Cancellation](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/examples/server/routes_sdcpp.cpp#L619-L654) removes queued work or signals an active worker. Terminal results remain. |
| POST `/audioapi/v1/tasks/run` | audio.cpp extension, JSON `model` and nested request | [Upstream generic task](https://github.com/0xShug0/audio.cpp/blob/c2b2ccca99123185612384c016b0460253e36bd1/app/server/api.md#L945-L986) documents `/v1/tasks/run`, JSON | Defer. No managed audio.cpp recipe or adapter. [Tasks](https://github.com/0xShug0/audio.cpp/blob/c2b2ccca99123185612384c016b0460253e36bd1/app/server/README.md#L275-L286) include speech synthesis, cloning, voice design, recognition and alignment. Audio, voice references and options can select server-local files. [Voice listing](https://github.com/0xShug0/audio.cpp/blob/c2b2ccca99123185612384c016b0460253e36bd1/app/server/api.md#L911-L943) is a separate GET operation. |

### SD.cpp requirements and verification

The [WebUI API](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/API) and the [SD.cpp subset](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/examples/server/api.md#L552-L625) establish the wire shape. All eleven [source pins](../engine-native-matrix.md) below have byte-identical [routes_sdapi.cpp](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/examples/server/routes_sdapi.cpp) with SHA-256 `f6276ea8ccc4710a6a8f583eee837d5e2b87767457434d410606eda10e83793d`. Their [native jobs](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/examples/server/api.md#L1415-L1445) are separate.

- Require `stable-diffusion.cpp`, verified `prebuilt-upstream` origin and linkage, `sd-server` adapter v1, recipe revision 1. CPU, Vulkan and Metal use `prebuilt-<backend>` for [master-1288-addada6](https://github.com/mavericm1/llm-manager/tree/47ad59ed316650447492dd6ad6ed1aa7960f35ab/recipes/stable-diffusion.cpp) or `master-1300-43c763e`. ROCm uses `prebuilt-rocm-master-1288` on `master-1288-addada6`.
- Retained CPU, Vulkan and Metal recipes use `prebuilt-<backend>-<tag>` for `master-1290-a23ce37`, `master-1291-6dcded7`, `master-1292-3375dd8`, `master-1293-4d6d662`, `master-1294-d47b15f`, `master-1295-0ea696d`, `master-1297-56bf821`, `master-1298-20c6e04` and `master-1299-3972554`.
- Select a provisioned, single full SD 1, SD 2 or SDXL safetensors checkpoint, no extra arguments, embeddings or projector. Catalog resolution checks the [original tensor names](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/src/model_loader.cpp#L694-L751) for a four-channel U-Net, text encoder and both VAE directions in a header up to 4 MiB. The normal snapshot importer still requires root `config.json`, tokenizer data and `model.safetensors`. Shards, standalone GGUF, inpaint-specific weights, video and unknown layouts do not qualify for the WebUI routes.
- Only pinned source and simulated routing establish success here. A private Unix socket probe of the installed Vulkan `master-1288-addada6-r1` binary with `--backend cpu` and no weights returned `503 model_not_loaded` on both POSTs. No local complete SD checkpoint was available to verify generated pixels.

### WebUI client examples

Use a client that can supply the router's additional top-level `model` selector. Set `MODEL` to an ID listing these paths under `GET /v1/models`. Supply the configured bearer key as `KEY`, or omit the Authorization header on an unauthenticated loopback instance. The examples use jq and a local input PNG.

```bash
BASE=http://127.0.0.1:8080
jq -n --arg model "$MODEL" '{model:$model,prompt:"snow in pine trees",steps:20}' |
  curl -fsS "$BASE/sdapi/v1/txt2img" -H "Authorization: Bearer $KEY" \
    -H 'Content-Type: application/json' --data-binary @- > generated.json

base64 < input.png | tr -d '\r\n' |
  jq -Rs --arg model "$MODEL" '{model:$model,prompt:"summer",init_images:[.],denoising_strength:0.5}' |
  curl -fsS "$BASE/sdapi/v1/img2img" -H "Authorization: Bearer $KEY" \
    -H 'Content-Type: application/json' --data-binary @- > edited.json
```

Requests require JSON with `model` and `prompt`. Optional controls are `negative_prompt`, `sampler_name`, `scheduler`, `seed` (−1 or nonnegative), `width` and `height` (1–4096), `steps` and `clip_skip` (1–200), `batch_size` (1–4), and `cfg_scale` (0–100). Use engine-supported sampler and scheduler names. Each string field is bounded at 64 KiB encoded. Image-to-image also requires one literal base64 PNG or JPEG, with optional matching data URL prefix, up to 4096 pixels per side, and accepts `denoising_strength` (0–1). The router checks base64, header and dimensions. The engine decodes pixels. Query parameters, overrides, scripts, LoRA paths, embedded `sd_cpp_extra_args` and unrecognized fields are rejected before admission.

Responses retain `images`, `parameters` and the JSON string `info`. The engine's [generation metadata](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/docs/guides/generation_metadata.md) can contain absolute component paths. The router bounds the synchronous upstream JSON at 64 MiB (including up to 2 MiB of decoded `info`), strips PNG metadata and removes `generation_info` and `infotexts` from `info`. Backend errors preserve the HTTP status and use a generic JSON error.
