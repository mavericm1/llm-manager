# llama.cpp native HTTP compatibility

These are engine extensions. Use a provisioned public ID from
`llmmgr catalog list --endpoints`. A cold POST may load its model. Add
`?autoload=false` or `?autoload=0` to require an immediately available
resident. A cold or draining workload then returns 503. A resident with
another public alias for the same workload returns 409 because the server
reports the alias chosen at startup. Omit the query or use `true` or `1`
to allow loading. No other query parameters are accepted on these POSTs.

| Method and public path | Protocol and selector | Upstream and media | Build and workload | Decision and namespace |
|---|---|---|---|---|
| `POST /completion` | llama.cpp raw text generation, JSON body `model` | Same path, `application/json` to JSON or `text/event-stream` | Generation builds below, including ik_llama.cpp | Enabled. Separate response format from OpenAI `POST /v1/completions`. |
| `POST /infill` | llama.cpp code completion, JSON body `model` | Same path, `application/json` to JSON or `text/event-stream` | Generation builds below except ik_llama.cpp, with verified prefix, suffix and middle tokens | Enabled. Distinct literal path. |
| `GET /props` | llama.cpp model properties, query `model` | Would be `GET /props`, JSON | llama.cpp b13683-r1 returns internal properties | Deferred. [The response](https://github.com/ggml-org/llama.cpp/blob/d5805a310531ead22814f7be4c148252bb0bcb4b/tools/server/server-context.cpp#L6113-L6143) includes the model path, UI configuration and potentially a connection code. No reviewed public response subset. |
| `POST /v1/systemone` | [TypeSafe System One](https://docs.typesafe.ai/api/system-one), explicit model, state and named questions | Would be the same path, JSON to JSON | llama.cpp b13449-r1 and b13683-r1 with a compatible decision model | Deferred. [Decision initialization](https://github.com/ggml-org/llama.cpp/blob/0e66caddc718cfabf35b7c04c4097a8cfa26eb4e/tools/server/server-decision.cpp#L130-L225) requires the specific template, model-specific vocabulary or output head and calibration metadata. The catalog cannot verify these requirements before launch. |
| `GET /models` | Public catalog list, no selector | Local JSON, no engine request | All catalog entries, including unloaded models | Authenticated discovery alias for `GET /v1/models`. No model reload, cache management, process arguments or path disclosure. |

## Source checks

For the exact commits see the [engine matrix](../engine-native-matrix.md#source-pins).
The reviewed generation builds are llama.cpp b13449, b13494, b13665, b13673
and b13675–b13683, Prism b10831, b12128, b12178, b12220, b12232, b12303,
b12335, b12368, b12387 and b12389, llamAmpere v0.9.2.4 and v0.9.3,
llama-cpp-turboquant tqp-v0.3.0 and tqp-v0.4.0, and ik_llama.cpp
main-d3d432da. All require recipe revision r1, the corresponding managed
v1 adapter, readable GGUF metadata matching the catalog architecture,
generation mode, no decision declaration and no extra engine arguments. The alias `unknown` is
reserved because [ik_llama.cpp replaces it with a path](https://github.com/ikawrakow/ik_llama.cpp/blob/d3d432da88ac67a9a16b1d7be8ed7da0b85e319b/examples/server/server.cpp#L552-L554).

For the 27 builds using the llama-server adapter, source inspection covered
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

## Using the text subset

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

[Router tests](../../internal/router/llama_native_test.go) use a simulated
HTTP backend for admission, JSON and SSE fidelity, alias conflicts and
credential stripping. [Metadata tests](../../internal/gguf/fim_test.go)
use generated GGUF headers.

## Real engine checks

The [supervised router tests](../../internal/router/real_test.go) exercised
`/completion` on llama.cpp b13449-r1 and ik_llama.cpp main-d3d432da-r1
on CPU AVX2 with the stories260K fixture. The [optional FIM test](../../internal/app/expanded_real_test.go)
used the local Qwen3-Coder-30B-A3B-Instruct Q4_K_M GGUF on llama.cpp
b13449-r1 CPU AVX2. Catalog resolution detected the Qwen tokens. A text
completion, a JSON infill with autoload disabled and an SSE infill all
succeeded on one cold load through the router and supervisor. The test
checks response markers and residency. Code quality, other builds and GPU
inference remain unverified.

To repeat with local weights and the matching CPU binary under `build/out`,
set the absolute path to your GGUF file and run

```sh
export LLMMGR_TEST_FIM_GGUF=/path/to/model.gguf
nix develop --command go test ./internal/app -run '^TestExpandedReal$/^fim$' -count=1 -v
```
