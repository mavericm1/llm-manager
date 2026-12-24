# Tiny engine test fixtures

## Tiny Random Llama in GGUF and safetensors

Use this pair to compare engine startup and token generation across formats.
The F16 GGUF works with llama.cpp and the safetensors snapshot includes the
tokenizer for mistral.rs. Together they use about 8.84 MiB. The weights are
random, so expect nonsense text.

From the repository root, run the following after `nix build`.

```sh
nix develop --command python3 build/verification/pull-tiny-llama.py --llmmgr ./result/bin/llmmgr
```

This opt-in check installs the two pinned revisions in the configured model
store, verifies both set digests and each file's SHA-256, and prints the GGUF
file and snapshot directory. It needs network access on first use. The files
stay outside Git and the offline verification gates still use stories260K.

| Format | Hugging Face source | Local set digest prefix |
| --- | --- | --- |
| GGUF F16 | [aladar/tiny-random-LlamaForCausalLM-GGUF](https://huggingface.co/aladar/tiny-random-LlamaForCausalLM-GGUF/tree/6a57244a5aa2fcff3bd09899c8266a6a2df714a9) | `7613c13fd655` |
| Safetensors | [hf-internal-testing/tiny-random-LlamaForCausalLM](https://huggingface.co/hf-internal-testing/tiny-random-LlamaForCausalLM/tree/9fb191250dd56d0ba7ec9785a025ed29c03d5998) | `81fd22249840` |

## Fixture: `stories260K-f32.gguf`

A tiny (260K-parameter) TinyStories model in GGUF v3 format, used by the
workstream 0G package verification gates
(`build/verification/run-gates.sh`) as the real-inference payload for
`llama-server` smoke tests. It is deliberately the smallest useful GGUF that
carries an explicit permissive license.

| Property | Value |
| --- | --- |
| File | `stories260K-f32.gguf` |
| Size | 1,185,376 bytes (1.13 MiB, < 2 MiB) |
| SHA-256 | `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d` |
| Architecture | `llama` (GGUF `general.architecture`), F32 tensors, 48 tensors |
| Model facts | dim=64, ffn=172, 5 layers, 8 heads, 4 KV heads, vocab=512, RoPE dim=8 |
| License | MIT (see `LICENSE` in this directory) |

## Provenance — source and license

The GGUF is **not downloaded as-is from anywhere**. It is converted by this
repository from the MIT-licensed upstream checkpoint:

- Source repo: `karpathy/tinyllamas` on Hugging Face
  (`https://huggingface.co/karpathy/tinyllamas`)
- Upstream commit (HF): `0bd21da7698eaf29a0d7de3992de8a46ef624add`
- Files used:
  - `stories260K/stories260K.bin` — 1,056,540 bytes,
    SHA-256 `b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696`
  - `stories260K/tok512.model` — 7,645 bytes (sentencepiece ModelProto),
    SHA-256 `dfff07d929db979913f166ec94a6f5ecad4c70cfed8eb5c9cbe7e464455e46f5`
- Upstream license: **MIT**, declared in the upstream repo's README
  frontmatter (`license: mit`). The upstream repo does **not** bundle a
  LICENSE file; `LICENSE` in this directory is the canonical MIT License
  text, with the copyright line following the author's convention in the
  related `karpathy/llama2.c` repository for this model series
  (`Copyright (c) 2023 Andrej`).

## Conversion (deterministic, reproducible)

```sh
nix develop --command python3 build/verification/convert-stories260k.py \
  --bin <path>/stories260K.bin \
  --tokenizer <path>/tok512.model \
  --out testdata/models/stories260K-f32.gguf
```

`build/verification/convert-stories260k.py` (stdlib-only Python 3) parses the
custom `stories260K.bin` weight layout (documented in that script's docstring)
and the sentencepiece vocabulary, and serializes GGUF v3. Every byte of the
output derives either from the two MIT-licensed inputs above or from that
converter; nothing else is redistributed.

## Verification against the ggml-org reference test model

The ggml-org project publishes the same model as an unlicensed test artifact
(`ggml-org/test-model-stories260K`, file `stories260K-f32.gguf`, used only
locally for verification — **not** redistributed here). The converter output
was verified to be **byte-identical** to that reference file (SHA-256
`270cba1b...` on both sides; identical 19 KV metadata pairs, identical 48
tensor names/dims/types, identical tensor data bytes). This confirms the
conversion is faithful; the committed bytes themselves come solely from the
MIT-licensed karpathy inputs via the converter.

## Behavioral verification

`llama-server` (llama.cpp b13449, both staged variants `cpu-generic` and
`cpu-avx2`) loads this fixture and serves non-streaming and streaming
`/v1/chat/completions` with non-empty content — see
[CPU verification results](../../docs/evidence/build-verification.md#static-cpu-builds).

## Why not a downloaded GGUF directly?

The only sub-2-MiB GGUF files found on Hugging Face are the `stories260K`
family (`ggml-org/tiny-llamas`, `ggml-org/test-model-stories260K`,
`ggml-org-dev/stories260K`, `klosax/tinyllamas-stories-gguf`,
`angt/test-split-model-stories260K`, ...). None of those repos carries a
license (all `license: null`, no LICENSE file), and committing them would
violate the 0G rule "do not commit an unlicensed file". The MIT-licensed
karpathy checkpoint of the same model is therefore converted in-repo, which
yields a byte-identical GGUF with clean, explicit MIT provenance.
