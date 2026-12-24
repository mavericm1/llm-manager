# Reranking evidence

## Public contract

[Cohere Rerank v1](https://docs.cohere.com/v1/reference/rerank) defines the
`POST /v1/rerank` operation. The text subset takes a model ID, a query string,
an ordered array of document strings and optional `top_n` and
`return_documents`. For each result, `index` identifies the original array
position, even when two documents have identical text. Scores are specific
to the local model. No hosted request ID or billing metadata is promised.

The three additional POST paths `/rerank`, `/reranking` and `/v1/reranking`
are llama.cpp aliases. All four paths use the same upstream path as the
incoming request and require JSON. They expose one capability.

## llama-server

The [pinned sources](../engine-native-matrix.md#source-pins)
cover each reviewed recipe revision. All use `-r1`.

| Engine | Reviewed versions | Evidence |
| --- | --- | --- |
| llama.cpp | b13449 | Source and direct CPU AVX2 inference |
| llama.cpp | b13494, b13665, b13673, b13675–b13683 | Source |
| prism-llama.cpp | Prism 10831, 12128, 12178, 12220, 12232, 12303, 12335, 12368, 12387, 12389 | Source |
| llamAmpere | v0.9.2.4, v0.9.3 | Source |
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

## Other candidates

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
