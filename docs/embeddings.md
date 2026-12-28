# Local embeddings with llama.cpp

Use a dedicated catalog ID for `POST /v1/embeddings`. Choose an embedding
model with a supported pooling method. The example uses BGE small English
v1.5 Q8_0 and a verified CPU build on Linux x86-64.

The short name `llama.cpp/prebuilt-cpu` follows the latest release.
For a reproducible install, run the following from a clone of this
repository containing [the reviewed b13710 recipes](https://github.com/mavericm1/llm-manager/tree/d00bcfd6563ee2c24bc41cdd13ec99eed08f6222/recipes/llama.cpp-prebuilt).
Use both original files. Renaming the variant for a retained release
changes the direct install digest even when the upstream archive is identical.

```sh
(
  set -e
  recipe_dir=$(mktemp -d)
  trap 'rm -f "$recipe_dir/source.toml" "$recipe_dir/prebuilt-cpu.toml" && rmdir "$recipe_dir"' EXIT
  pin=d00bcfd6563ee2c24bc41cdd13ec99eed08f6222
  git show "$pin:recipes/llama.cpp-prebuilt/source.toml" > "$recipe_dir/source.toml"
  git show "$pin:recipes/llama.cpp-prebuilt/prebuilt-cpu.toml" > "$recipe_dir/prebuilt-cpu.toml"
  llmmgr engine install-prebuilt "$recipe_dir/prebuilt-cpu.toml" --activate
)
```

Import the [pinned BGE fixture](#verify-a-candidate-before-updating-the-records)
from its local path and check the route before starting the router.

```sh
llmmgr import --alias bge /path/to/bge-small-en-v1.5-q8_0.gguf
llmmgr catalog add --embeddings --engine-policy llama.cpp/prebuilt-cpu \
  --ctx 512 --threads 2 --slots 1 bge-small bge
llmmgr catalog check bge-small --require /v1/embeddings
```

When the check succeeds, [start the router](native-apis.md#discover-the-models-routes)
or reload its catalog, then send two inputs.

```sh
curl -fsS http://127.0.0.1:8080/v1/embeddings \
  -H "Authorization: Bearer $LLMMGR_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"bge-small","input":["A river","A violin"],"encoding_format":"float"}'
```

Expect two vectors of 384 values, with indices 0 and 1. For base64, change
`encoding_format` to `base64` and decode each vector as little-endian
32-bit floats. An embedding ID rejects chat and completion requests.
Ranking profiles use [separate routing](native-apis.md#rerank-text).

## Pooling

Catalog discovery checks engine support without loading the weights. Model
pooling is checked by llama.cpp during inference. If it returns HTTP 400
about pooling, check the model's documentation. BGE small uses its built-in
default. For a model that needs mean pooling, add
`--extra-arg=--pooling --extra-arg=mean` to the catalog command. The small
stories260K test fixture produces 64 values with this override and rejects
its default pooling on b13449. That fixture tests the protocol only.

## Reviewed engine builds

| Variant | Version | Test coverage |
| --- | --- | --- |
| `cpu-avx2` | b13449-r1 | Fully static executable |
| `cpu-generic` | b13449-r1 | Fully static executable |
| `prebuilt-cpu` | b13710-r1 | Upstream package and two verified NixOS builds |

The signed channel's feature list takes precedence for every listed
artifact, including a cached listing used offline. An expired listing
cannot authorize a new install. Older signed listings without
`embeddings` need a new signed release before those entries can use it.

Both release tools and the resolver use
[the reviewed build records](../internal/engines/release/llama_embeddings.json).
For a staged build or an installed digest that has left the index, the
resolver requires matching host metadata, engine, variant, adapter, source
revision and executable SHA-256. Dynamic builds also require the matching
archive or direct recipe install digest. On [NixOS](nixos.md#prebuilt-engines), the loader and library
search paths can differ across hosts. Even the same upstream archive can
produce different executable digests. Each patched executable needs its
own verification against the pinned BGE fixture. Unknown builds and legacy
installs without compatibility records remain ineligible. A known revocation
in any channel blocks the reviewed package, including when it names the original
archive or the executable before a loader patch. The manager checks again
before launching a previously resolved engine.

## Verify a candidate before updating the records

From the repository root, use Python 3, a trusted local server binary and
[the pinned BGE fixture](https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf/blob/d32f8c040ea3b516330eeb75b72bcc2d3a780ab7/bge-small-en-v1.5-q8_0.gguf).
The optional check validates the fixture digest, starts the server on
loopback, checks both encodings and reversed input order, and stops the
process. It prints the executable digest and the measured differences.

```sh
python3 build/verification/verify_embeddings.py \
  --executable /path/to/llama-server --model /path/to/bge-small-en-v1.5-q8_0.gguf
```

Keep the existing release gates. Record each tested binary with its exact
source and recipe identity. For prebuilt packages, verify the upstream
archive and record the direct install digest from `prebuilt-recipe.json`.
Test any patched executable separately. Rebuild the manager, repeat the
two-input test through the router, then review the generated artifact's
feature list before signing. The check never edits the records or publishes
a release.
