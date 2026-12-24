# Endpoint compatibility handoff

Workstream 1N with 1E, 1K and 1L. The starting point is the native Responses and Messages branch at `41160ef`. [llama-swap d23881a](https://github.com/mostlygeek/llama-swap/blob/d23881abee857e6282d146ac42ab7f6ae1289e02/internal/server/server.go#L158-L210) supplies the checklist. Management, version rewriting and generic upstream forwarding are outside scope.

## Method and path decisions

Eight new inference capabilities add seven canonical POSTs and one WebSocket GET. Three additional ranking paths and one catalog alias bring the total to 12 new method/path pairs. The router now registers 18 inference POSTs. The following linked matrices give the request and response media, selectors, build revisions, required model evidence and client examples.

| Status | Method | Public paths | Contract or reason |
| --- | --- | --- | --- |
| Existing | GET | `/v1/models`, `/v1/models/{id...}` | Local public catalog and exact ID lookup |
| Existing | GET | `/healthz`, `/metrics` | Operations unchanged |
| Existing | POST | `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/images/generations`, `/v1/images/edits` | Adapter v1 |
| Existing | POST | `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens` | [Native generation contracts](../native-apis.md) |
| Added | POST | `/v1/rerank` | [Cohere v1 text subset](ranking-engines.md) |
| Aliases | POST | `/rerank`, `/reranking`, `/v1/reranking` | Same contract, each sent to its own matching upstream path |
| Added | POST | `/v1/audio/transcriptions`, `/v1/audio/speech` | [OpenAI audio subsets](llama-audio.md) |
| Added | GET | `/v1/realtime` | [Server-side conversation WebSocket](llama-audio.md) |
| Added | POST | `/completion`, `/infill` | [llama.cpp text extensions](llama-native.md) |
| Added | POST | `/sdapi/v1/txt2img`, `/sdapi/v1/img2img` | [SD.cpp WebUI subset](media-endpoints.md#webui-client-examples) with required model extension |
| Alias | GET | `/models` | Local authenticated list only |
| Deferred | GET | `/v1/audio/voices` | No managed listing contract |
| Conflict | POST | `/v1/audio/voices` | Creation requires persistent consent and voice records. Listing cannot implement creation. |
| Deferred | POST | `/v1/videos` | [No provider video workflow](media-endpoints.md#video-jobs) |
| Deferred | GET | `/v1/videos/{id}`, `/v1/videos/{id}/content` | No provider status or byte download resource |
| Deferred | DELETE | `/v1/videos/{id}` | Native cancellation leaves job state in place |
| Deferred | GET | `/props` | Sensitive server configuration and paths |
| Deferred | POST | `/v1/systemone` | [Missing decision template and token verification](llama-native.md) |
| Deferred | GET | `/sdapi/v1/loras`, `/sdcpp/v1/capabilities` | Backend paths and unmanaged resources |
| Conflict | POST | `/sdcpp/v1/vid_gen` | [Native recipe object](media-endpoints.md#backend-native-image-and-task-apis) conflicts with public string selector |
| Deferred | GET | `/sdcpp/v1/jobs/{id}` | No safe submission or ownership binding |
| Deferred | POST | `/sdcpp/v1/jobs/{id}/cancel` | Same binding requirement, cancellation only |
| Deferred | POST | `/audioapi/v1/tasks/run` | No managed audio.cpp adapter. Local file references are unsafe. |

## Registration and verification

The [registry](../../internal/router/routes.go) contains exact paths. The existing Go mux maps HEAD to GET, but an authenticated HEAD on Realtime returns 405 with `Allow: GET`. No additional wildcard is registered. [Namespace tests](../../internal/router/expanded_test.go) cover escaped segments, trailing slashes, slash-bearing IDs, method overlap and the difference between the authenticated `/v1/` fallback and normal Go 404/405 behavior. The [operations guide](../operations.md) describes errors and metrics.

[Real CPU tests](../../internal/app/expanded_real_test.go) cover all four ranking paths with document restoration, audio upload and output, a Realtime session update and code completion including streaming infill on llama.cpp b13449-r1. The [existing real router suite](../../internal/router/real_test.go) also exercises raw completion on ik_llama.cpp. Other positive declarations come from pinned source. SD.cpp success is simulated. No GPU inference, full SDK conformance, full Realtime conversation or generation quality is claimed.

The router uses the existing adapter interface, profiles and residency key. The bounded GGUF fields are transient. No frozen document, fixture, state schema or adapter domain changed. Each deferred operation needs the dependency described above before it can be exposed. No manager-only URL, persistent job ID or remote backend was introduced.

## Workstream: 1N with 1E, 1K and 1L — done

### Files created/modified

| Files (relative to the repository root) | Change |
| --- | --- |
| `internal/gguf/{reader,types,audio_test,fim_test,ranking_test}.go` | Read bounded workload metadata and reject ambiguous evidence |
| `internal/engines/adapters/llama/{ranking,ranking_test}.go` | Check the rank pooling launch profile |
| `internal/app/{catalog,native,sd_native,sd_native_test,expanded_test,expanded_real_test}.go` | Resolve operations and exercise provisioned workloads |
| `internal/router/{admission,catalog,metrics,proxy,router,routes,request_fields}.go` | Register, admit, discover and measure exact routes |
| `internal/router/{audio,realtime,rerank,llama_native,sd_native,sd_native_response}.go` | Validate and relay supported formats |
| `internal/router/{expanded_test,real_test,realtime_test,llama_native_test,sd_native_test,sd_native_response_test}.go` | Cover namespace, protocol, lifecycle and model identity |
| `cmd/llmmgr/{catalog_test,cmd_catalog,cmd_serve}.go`, `internal/tui/{backend_state,infer_test,tab_catalog,tab_infer}.go` | Separate POST endpoints and GET operations in discovery |
| `README.md`, `docs/{cli,engine-native-matrix,native-apis,operations,tui}.md` | Describe client use and operations |
| `docs/evidence/{endpoint-coverage,llama-audio,llama-native,media-endpoints,ranking-engines}.md` | Record the decisions and supporting evidence |

### Nix commands run & results

The following checks passed on x86_64-linux. The native flake check omitted aarch64-linux and aarch64-darwin. CGO was enabled only for the race detector in these commands.

```sh
nix develop --command go test ./...
nix develop --command golangci-lint run
nix develop --command env CGO_ENABLED=1 go test -race -count=1 ./internal/router/... ./internal/download/... ./internal/modelstore/... ./internal/hwdetect/... ./internal/engines/supervisor/... ./internal/tui/... ./internal/gguf ./internal/app ./internal/engines/adapters/llama
nix develop --command go test -count=10 ./internal/router -run TestRealtime -timeout=40s
nix develop --command go test -count=10 ./internal/router -run TestRealIKLlamaServerRouter
nix develop --command go test ./internal/engines/adapters/ikllama -count=10 -run '^TestRealIKLlamaServerConformanceCorruptModel$'
nix flake check
```

The opt-in CPU run passed all three subtests with the local fixture paths below. Substitute paths to your own matching files when repeating the run. The temporary ranking and audio fixtures are outside the repository.

```sh
nix develop --command bash -c 'for f in ~/.local/share/llm-manager/models/local/qwen3-coder-30b-a3b-instruct-q4_k_m/*/*.gguf; do LLMMGR_TEST_FIM_GGUF="$f" LLMMGR_TEST_RANK_GGUF=/tmp/rank-revs/qwen3-reranker-0.6b-q8_0.gguf LLMMGR_TEST_AUDIO_GGUF=/tmp/ep-src/model.gguf LLMMGR_TEST_AUDIO_PROJECTOR=/tmp/ep-src/mm.gguf go test -count=1 -timeout=7m -v ./internal/app -run TestExpandedReal || exit 1; done'
```

### Contract assumptions / caveats / needs manager review

Two intermediate runs saw intermittent ik_llama.cpp failures. A Messages request returned 502 and one corrupt-model process exited without an error. Each test passed ten isolated repetitions and the final suite passed. The cause remains unresolved. See the verification limits above and the linked evidence for each build. No frozen contract change needs approval.
