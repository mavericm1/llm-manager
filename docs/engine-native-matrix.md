# Native API compatibility by engine build

Use [the API guide](native-apis.md) to check a catalog ID and make requests.
The router forwards each POST to the same path on the resident engine.
Catalog resolution checks the adapter, build and workload configuration for each route. The table applies to
generation workloads with the reviewed recipe revisions. Versions use
`-r1` unless specified. See [source pins](#source-pins) for the exact commits.

| Engine | Upstream version | Responses | Messages | Count tokens | Streaming | Tool calls |
| --- | --- | --- | --- | --- | --- | --- |
| llama.cpp | b13449 | Real | Real | Real | Real | Real |
| llama.cpp | b13494, b13665, b13673, b13675–b13683 | Source | Source | Source | Source | Unverified |
| llama.cpp | Newer official builds after b13683 with recipe revision 1 | Assumed | Assumed | Assumed | Assumed | Unverified |
| ik_llama.cpp | main-d3d432da | Real | Real | Real | Real | Unverified |
| prism-llama.cpp | Prism builds 10831, 12128, 12178, 12220, 12232, 12303, 12335, 12368, 12387, 12389 | Source | Source | Source | Source | Unverified |
| llamAmpere | v0.9.2.4, v0.9.3 | Source | Source | Source | Source | Unverified |
| llamAmpere | v0.9.3.2 | CUDA | CUDA | CUDA | CUDA | Unverified |
| llama-cpp-turboquant | tqp-v0.3.0, tqp-v0.4.0 | Source | Source | Source | Source | Unverified |
| mistral.rs | v0.9.4, v0.9.5 | Source | Source | Source | Source | Source |
| seppia | v0.8.2, v0.8.3 | Source | Source | Source | Source | Source |
| seppia | v0.8.5 | CUDA | CUDA | CUDA | CUDA | CUDA |
| vLLM | v0.34.0, v0.35.0 (r1 and r2) | Source | Source | Source | Source | Unverified |
| stable-diffusion.cpp | master builds 1288, 1290–1295, 1297–1300 | No | No | No | N/A | N/A |
| Router test doubles | Synthetic requests | Simulated | Simulated | Simulated | Simulated | Simulated |
| Other managed builds or `--engine-bin` executables | Any unreviewed version | Unknown | Unknown | Unknown | Unknown | Unknown |

- **Real** means CPU AVX2 inference or counting through the production router
  and supervisor with `testdata/models/stories260K-f32.gguf`. The
  [real tests](../internal/router/real_test.go) exercise JSON and SSE for
  both generation routes. They skip missing local binaries. GPU builds
  and other model families have no implied real-inference coverage.
- **CUDA** records tests on an RTX 3090 with CUDA 12 prebuilts. Both
  llamAmpere SM 86 (Inkling and NemoChonk) and seppia (Qwen4) served
  JSON, streaming and token-count requests through local and peer routers.
  See the [projector memory policy](engines.md#gpu-memory-for-llamampere-vision)
  for image requests on the tested llamAmpere build.
- **Assumed** means that newer numbered llama.cpp builds from the registry
  or a managed upstream prebuilt inherit the reviewed routes. The version
  must match `b<number>-r1`. Older gaps, other recipe revisions, local
  builds and forks still require explicit review. Check discovery and run
  a short request after upgrading. A later engine may change its API.
- **Source** means the pinned server implements the route, SSE output or
  tool representation. Each model, template and parser still needs testing.
  The streaming column covers Responses and Messages. Count tokens returns JSON.
- **Simulated** covers HTTP forwarding and event framing only. **No** means
  unsupported. **Unknown** builds receive no native route declarations.
  **Unverified** tool behavior carries no promise of a valid tool call.

For [configured external engines](external-engines.md), the operator
declares Responses, Messages and token counting independently. These
declarations determine route discovery for generation workloads. Verify
each route against the actual server before relying on it.

## Client and tool checks

On llama.cpp b13449 CPU AVX2 with a local NVIDIA Nemotron 3 Nano 4B Q4_K_M
and a 16,384-token slot, Codex CLI 0.177.4 completed a basic streamed
`codex exec` request through `llmmgr serve`. llama.cpp skipped the
`namespace` and `web_search` tool types. A full coding workflow remains
unverified. The small stories fixture's 2,048-token slot rejected the
Codex prompt even when a larger context was requested.

Separate HTTP tests on the same 4B model supplied a function definition,
received a native `function_call` or `tool_use`, sent back a fixed test
result with the returned ID, and received a final answer on each protocol.
The test client supplied the result. No external tool or service was used.
Claude Code has documentation checks only.

On llama.cpp b13721-r1, the [Python SDK examples](native-apis.md#sdks)
passed locally and through a mesh peer with OpenAI 3.14.1 and Anthropic
2.3.0. These checks covered a second turn with streamed Responses events,
Messages and token counting. See the examples for the first event's
missing `output` field and the raw completion log probability format.
Both behaviors also reproduced against llama-server directly.

On seppia v0.8.5-r1 with Qwen4, the same clients completed Responses and
Messages tool calls through both routers. Each client sent a fixed result
with the returned call ID and received the expected final answer. The OpenAI
`responses.stream()` helper also assembled the final response on this build.

## Engine-specific limits

- The reviewed [llamAmpere](https://github.com/JakeATX/llamAmpere/blob/de00bc7d9717437a80b850c9714fe3659a1e0a1f/tools/server/server-http.cpp#L766-L787),
  [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/blob/d3d432da88ac67a9a16b1d7be8ed7da0b85e319b/examples/server/server.cpp#L1366-L1383),
  [Prism](https://github.com/PrismML-Eng/llama.cpp/blob/30256a29ac568755d53fc5ee2eea3facd0a780a9/tools/server/server-http.cpp#L647-L667) and
  [TurboQuant](https://github.com/TheTom/llama-cpp-turboquant/blob/bcb85fc3ae85efa0f5f392c6c880dfc524923860/tools/server/server-http.cpp#L551-L571) builds can close a connection after the final stream chunk
  despite advertising keep-alive. The next request can then fail with 502.
  For these engines the router closes the local HTTP connection after a
  `"stream": true` request. The model stays loaded. Ordinary JSON requests
  and the connections to clients and peers can still use keep-alive.
- [llama.cpp handlers](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/server/server-context.cpp#L6376)
  and [ik_llama.cpp handlers](https://github.com/ikawrakow/ik_llama.cpp/blob/d3d432da88ac67a9a16b1d7be8ed7da0b85e319b/examples/server/server.cpp#L1491)
  implement these protocols using the engine's own chat machinery. Their HTTP
  routes can accept less than the complete provider schema. llama.cpp
  [requires Jinja for tools](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/server/server-common.cpp#L1553).
- With mistral.rs, check the engine's [Responses](https://github.com/EricLBuehler/mistral.rs/blob/465191d0b0a7e2432d327b0de06204ab3f94d3a2/mistralrs-server-core/src/responses.rs)
  and [Messages](https://github.com/EricLBuehler/mistral.rs/blob/465191d0b0a7e2432d327b0de06204ab3f94d3a2/mistralrs-server-core/src/anthropic.rs)
  handlers for supported tool formats. Additional state-management routes
  in its source remain inaccessible through the router.
- seppia supports function calls in [Responses](https://github.com/sfumato-ai/seppia/blob/2db56b2d330acfe5388029bdbba344bc5858c920/src/serve/responses.cpp)
  and [Messages](https://github.com/sfumato-ai/seppia/blob/2db56b2d330acfe5388029bdbba344bc5858c920/src/serve/anthropic.cpp). It rejects
  non-null [`previous_response_id`](https://github.com/sfumato-ai/seppia/blob/2db56b2d330acfe5388029bdbba344bc5858c920/src/serve/responses.cpp#L355).
  Send full history in `input`.
- vLLM initializes [Responses](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/openai/responses/api_router.py)
  and [Anthropic](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/anthropic/api_router.py)
  handlers for the `generate` task. The managed launcher does not select a
  model-specific tool parser or enable automatic tool choice.

## Source pins

Each version links to its upstream route registrations. Recheck those
registrations and their handlers before adding a version to the [reviewed builds](../internal/app/native.go)
and [capability tests](../internal/app/native_test.go). Except for the newer llama.cpp builds described above, new engine releases
start with these routes disabled until their exact version and recipe
revision have been checked. Recheck `llmmgr catalog list --endpoints` after
an engine update.
The reviewed registry release b13665 is also included for existing installs.
A missing build number in the table, such as llama.cpp b13674, is intentional.

- **llama.cpp** — [b13449](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/server/server.cpp), [b13494](https://github.com/ggml-org/llama.cpp/blob/22089e2be17c78565b3a63f3d3a2285ff008f83e/tools/server/server.cpp), [b13665](https://github.com/ggml-org/llama.cpp/blob/868803eb50d0c014f8c68a6ab94a877e90920416/tools/server/server.cpp), [b13673](https://github.com/ggml-org/llama.cpp/blob/24cb0499694fbd7ebcbb48fc1e3e45ed79ee273b/tools/server/server.cpp), [b13675](https://github.com/ggml-org/llama.cpp/blob/122db2b140d0c1e6d151844e1f643ecc513ea252/tools/server/server.cpp), [b13676](https://github.com/ggml-org/llama.cpp/blob/d5a02350c7ed3bfba5195bab6359b3e9c118ba0f/tools/server/server.cpp), [b13677](https://github.com/ggml-org/llama.cpp/blob/bbc3aab975a73077fa2f5fbba35848221de1fd82/tools/server/server.cpp), [b13678](https://github.com/ggml-org/llama.cpp/blob/8fc66207115f6d567061819b19b01c632b1d4de9/tools/server/server.cpp), [b13679](https://github.com/ggml-org/llama.cpp/blob/3829b077cece59f7c68d2a09f4f2897e6a678c6a/tools/server/server.cpp), [b13680](https://github.com/ggml-org/llama.cpp/blob/d3b8b1d7ade42f50a92ff964f469385b182dc79b/tools/server/server.cpp), [b13681](https://github.com/ggml-org/llama.cpp/blob/1d113fe07aaf9ab8cd2348b386df10c6df711374/tools/server/server.cpp), [b13682](https://github.com/ggml-org/llama.cpp/blob/f8d1d48fd4856fbef46afc68c231255b2721eca0/tools/server/server.cpp), [b13683](https://github.com/ggml-org/llama.cpp/blob/d5805a310531ead22814f7be4c148252bb0bcb4b/tools/server/server.cpp).
- **ik_llama.cpp** — [main-d3d432da](https://github.com/ikawrakow/ik_llama.cpp/blob/d3d432da88ac67a9a16b1d7be8ed7da0b85e319b/examples/server/server.cpp).
- **prism-llama.cpp** — [prism-b10831-9d9efea](https://github.com/PrismML-Eng/llama.cpp/blob/9d9efeadbdd1d77458d98717a96fbfa3a016e159/tools/server/server.cpp), [prism-b12128-d7b2896](https://github.com/PrismML-Eng/llama.cpp/blob/d7b28968306207fd176e7ff10796ccb6be607865/tools/server/server.cpp), [prism-b12178-03ec600](https://github.com/PrismML-Eng/llama.cpp/blob/03ec60072cdd32a03ae931969af62e57bfb0c8dc/tools/server/server.cpp), [prism-b12220-41c86f7](https://github.com/PrismML-Eng/llama.cpp/blob/41c86f7d6d0ab27c5d0529958d7ee7aa3091309f/tools/server/server.cpp), [prism-b12232-f702476](https://github.com/PrismML-Eng/llama.cpp/blob/f70247610e588c7f843349f769c9a6fe7f683695/tools/server/server.cpp), [prism-b12303-ba8becb](https://github.com/PrismML-Eng/llama.cpp/blob/ba8becbe83fc7026ead9775f9f9696b576f64417/tools/server/server.cpp), [prism-b12335-2a9effa](https://github.com/PrismML-Eng/llama.cpp/blob/2a9effa088d9a7e42be223a108c3a9e1e2314eb9/tools/server/server.cpp), [prism-b12368-cefef7c](https://github.com/PrismML-Eng/llama.cpp/blob/cefef7c9d1415814ef2d00ca721ee1b8a6984d55/tools/server/server.cpp), [prism-b12387-38ae4ab](https://github.com/PrismML-Eng/llama.cpp/blob/38ae4abd37dece6f67bb98e1a7fca0bf1778461d/tools/server/server.cpp), [prism-b12389-d9963a7](https://github.com/PrismML-Eng/llama.cpp/blob/d9963a723f05424ff5608f6484d07d3b9f70c1c1/tools/server/server.cpp).
- **llamAmpere** — [v0.9.2.4](https://github.com/JakeATX/llamAmpere/blob/005919bf0875dbfaaad9cacce1d35e03decdc877/tools/server/server.cpp), [v0.9.3](https://github.com/JakeATX/llamAmpere/blob/04850848481d846998c32ad8b7182172a98e8659/tools/server/server.cpp), [v0.9.3.2](https://github.com/JakeATX/llamAmpere/blob/de00bc7d9717437a80b850c9714fe3659a1e0a1f/tools/server/server.cpp#L259-L291).
- **llama-cpp-turboquant** — [tqp-v0.3.0](https://github.com/TheTom/llama-cpp-turboquant/blob/30d6881eb97be0844b77ff7bc93175e15972d689/tools/server/server.cpp), [tqp-v0.4.0](https://github.com/TheTom/llama-cpp-turboquant/blob/bcb85fc3ae85efa0f5f392c6c880dfc524923860/tools/server/server.cpp).
- **mistral.rs** — [v0.9.4](https://github.com/EricLBuehler/mistral.rs/blob/4400935451da5e2dc7379a3f92fbbada66557f6c/mistralrs-server-core/src/route_registry.rs), [v0.9.5](https://github.com/EricLBuehler/mistral.rs/blob/465191d0b0a7e2432d327b0de06204ab3f94d3a2/mistralrs-server-core/src/route_registry.rs).
- **seppia** — [v0.8.2](https://github.com/sfumato-ai/seppia/blob/ea36f3c35904ffc8603fcc630f0da66388678e55/src/serve/http.cpp), [v0.8.3](https://github.com/sfumato-ai/seppia/blob/2db56b2d330acfe5388029bdbba344bc5858c920/src/serve/http.cpp), [v0.8.5](https://github.com/sfumato-ai/seppia/blob/a34f3d7fe0c620d86badb84bfed6758fcef53fff/src/serve/http.cpp#L764-L777).
- **vLLM** — [v0.34.0](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/generate/api_router.py), [v0.35.0](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/entrypoints/generate/api_router.py).
- **stable-diffusion.cpp** — [master-1288-addada6](https://github.com/leejet/stable-diffusion.cpp/blob/addada676a2a1f23b49c69ad416185b72b74084d/examples/server/routes_openai.cpp), [master-1290-a23ce37](https://github.com/leejet/stable-diffusion.cpp/blob/a23ce379777c3d11cf52d0c5a92fe13dd4abe634/examples/server/routes_openai.cpp), [master-1291-6dcded7](https://github.com/leejet/stable-diffusion.cpp/blob/6dcded753bf42eb7208452f9418f112103b9ee9f/examples/server/routes_openai.cpp), [master-1292-3375dd8](https://github.com/leejet/stable-diffusion.cpp/blob/3375dd827b4865bdf7a90c4226702913e4a48130/examples/server/routes_openai.cpp), [master-1293-4d6d662](https://github.com/leejet/stable-diffusion.cpp/blob/4d6d662a7145f613c6d7702bb726dbefbfd42e0f/examples/server/routes_openai.cpp), [master-1294-d47b15f](https://github.com/leejet/stable-diffusion.cpp/blob/d47b15fd804b8e20f1067cc5ef799954e4f1bb3a/examples/server/routes_openai.cpp), [master-1295-0ea696d](https://github.com/leejet/stable-diffusion.cpp/blob/0ea696d6e9d671612705ed218979167e9adc1206/examples/server/routes_openai.cpp), [master-1297-56bf821](https://github.com/leejet/stable-diffusion.cpp/blob/56bf821e9653765a5f11e431602da4dd24e32bbe/examples/server/routes_openai.cpp), [master-1298-20c6e04](https://github.com/leejet/stable-diffusion.cpp/blob/20c6e041aaf392462f7baf8c5bd9d5a52eb86cdb/examples/server/routes_openai.cpp), [master-1299-3972554](https://github.com/leejet/stable-diffusion.cpp/blob/3972554839a853ee82f8284d35187b40afa460d6/examples/server/routes_openai.cpp), [master-1300-43c763e](https://github.com/leejet/stable-diffusion.cpp/blob/43c763e8e1ea88b6fa50a0fa32d420c58ae027ff/examples/server/routes_openai.cpp).

## Additional inference operations

The table lists the builds reviewed at source. For reranking, audio,
Realtime, raw completion and infill, newer official llama.cpp builds also
qualify under the **Assumed** rule above. Registry and managed upstream
builds named `b<N>-r1` with `N > 13683` must still pass the same workload
and metadata checks. Check the model's `endpoints` and `operations` in
`GET /v1/models` after upgrading.

| Protocol | Reviewed builds | Model gate and verification |
| --- | --- | --- |
| Rerank and three aliases | All 28 llama-server adapter pins above | [Qwen3 with explicit rank pooling and ranking profile](evidence/endpoint-verification.md#reranking). Tested on b13449 CPU AVX2 and llamAmpere v0.9.3.2 CUDA. |
| Transcription, speech, Realtime | All 13 llama.cpp pins above | [LFM3 projector checks](evidence/endpoint-verification.md#audio-and-realtime). Real on b13449 CPU AVX2 through a WebSocket session update. |
| Raw completion | All 28 llama-server pins and ik_llama.cpp | [Generation workload](evidence/endpoint-verification.md#raw-completion-and-infill). Tested on b13449 and main-d3d432da CPU AVX2 and llamAmpere v0.9.3.2 CUDA. |
| Infill | All 28 llama-server pins | [FIM vocabulary](evidence/endpoint-verification.md#raw-completion-and-infill). Tested on b13449 CPU AVX2 and llamAmpere v0.9.3.2 CUDA. |
| SD WebUI txt2img and img2img | [Eleven SD.cpp builds with variant allowlist](evidence/endpoint-verification.md#sdcpp-webui) | Original full checkpoint header. Source and simulated success, binary registration probe only. |

The [method table](evidence/endpoint-coverage.md) includes the discovery alias and reasons for deferring incompatible operations.
