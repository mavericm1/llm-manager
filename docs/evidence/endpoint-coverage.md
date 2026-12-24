# Endpoint coverage

Use [catalog discovery](../native-apis.md#discover-the-models-routes) to check a particular model.
A supported route still requires a compatible build and workload. See the
[engine matrix](../engine-native-matrix.md) for reviewed versions and the
[client guide](../native-apis.md#rerank-text) for examples.

## Method and path decisions

The router registers 18 inference POST paths. Aliases count separately.
Deferred routes lack a required capability. Conflicts would change the
meaning of an existing field or operation. Neither category is forwarded.

| Status | Method | Public paths | Contract or reason |
| --- | --- | --- | --- |
| Supported | GET | `/v1/models`, `/v1/models/{id...}` | Local public catalog and exact ID lookup |
| Supported | GET | `/healthz`, `/metrics` | Operations unchanged |
| Supported | POST | `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/images/generations`, `/v1/images/edits` | Adapter v1 |
| Supported | POST | `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens` | [Native generation contracts](../native-apis.md) |
| Supported | POST | `/v1/rerank` | [Cohere v1 text subset](endpoint-verification.md#reranking) |
| Aliases | POST | `/rerank`, `/reranking`, `/v1/reranking` | Same contract, each sent to its own matching upstream path |
| Supported | POST | `/v1/audio/transcriptions`, `/v1/audio/speech` | [OpenAI audio subsets](endpoint-verification.md#audio-and-realtime) |
| Supported | GET | `/v1/realtime` | [Server-side conversation WebSocket](endpoint-verification.md#audio-and-realtime) |
| Supported | POST | `/completion`, `/infill` | [llama.cpp text extensions](endpoint-verification.md#raw-completion-and-infill) |
| Supported | POST | `/sdapi/v1/txt2img`, `/sdapi/v1/img2img` | [SD.cpp WebUI subset](endpoint-verification.md#sdcpp-webui) with required model extension |
| Alias | GET | `/models` | Local authenticated list only |
| Deferred | GET | `/v1/audio/voices` | No managed listing contract |
| Conflict | POST | `/v1/audio/voices` | Creation requires persistent consent and voice records. Listing cannot implement creation. |
| Deferred | POST | `/v1/videos` | [No provider video workflow](#deferred-operations) |
| Deferred | GET | `/v1/videos/{id}`, `/v1/videos/{id}/content` | No provider status or byte download resource |
| Deferred | DELETE | `/v1/videos/{id}` | Native cancellation leaves job state in place |
| Deferred | GET | `/props` | Sensitive server configuration and paths |
| Deferred | POST | `/v1/systemone` | [Missing decision template and token verification](endpoint-verification.md#raw-completion-and-infill) |
| Deferred | GET | `/sdapi/v1/loras`, `/sdcpp/v1/capabilities` | Backend paths and unmanaged resources |
| Conflict | POST | `/sdcpp/v1/vid_gen` | [Native recipe object](endpoint-verification.md#other-media-routes) conflicts with public string selector |
| Deferred | GET | `/sdcpp/v1/jobs/{id}` | No safe submission or ownership binding |
| Deferred | POST | `/sdcpp/v1/jobs/{id}/cancel` | Same binding requirement, cancellation only |
| Deferred | POST | `/audioapi/v1/tasks/run` | No managed audio.cpp adapter. Local file references are unsafe. |

## Registration and verification

The [registry](../../internal/router/routes.go) contains exact paths. The existing Go mux maps HEAD to GET, but an authenticated HEAD on Realtime returns 405 with `Allow: GET`. No additional wildcard is registered. [Namespace tests](../../internal/router/expanded_test.go) cover escaped segments, trailing slashes, slash-bearing IDs, method overlap and the difference between the authenticated `/v1/` fallback and normal Go 404/405 behavior. The [operations guide](../operations.md) describes errors and metrics.

## Deferred operations

No managed engine implements the [video job workflow](https://github.com/openai/openai-python/blob/v2.14.0/src/openai/resources/videos.py).
SD.cpp returns inline results and can cancel work, but clients cannot
download a separate video resource or delete a completed job.

No public job IDs are issued and no route accepts an upstream ID, URL or output path. A future workflow needs per-principal handles that track the model and live process, a lease while work is active, bounded expiry, invalidation across restarts and separate deletion and cancellation tests.

For the upstream contracts behind the exclusions, see the
[media checks](endpoint-verification.md#other-media-routes) and the
[original route checklist](https://github.com/mostlygeek/llama-swap/blob/d23881abee857e6282d146ac42ab7f6ae1289e02/internal/server/server.go#L158-L210).
