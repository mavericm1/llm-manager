# Model files for Strata and Basalt

Checked 2026-12-23 UTC against Strata v0.2.40 and Basalt v0.11.0. This is a check of upstream releases, file metadata and the llmmgr import and launch paths. Inference remains untested. All file sizes below use decimal GB.

## Decision

llmmgr excludes both engines under the [model portability policy](../../ARCHITECTURE.md). Basalt requires its own file format. Strata accepts some standard files as inputs to a preparation step that builds engine-specific artifacts. Managed Python remains eligible for engines that directly load standard files.

The following notes describe upstream behavior only. A file-list check found five main weights and two PLE choices in the official Qwen4 repository, giving ten possible text bundles. The SC117 revision has four main weights and two tables, giving eight possible bundles. These counts only describe file availability.

## Strata

### Prepared directories

The upstream [full pack builder](https://github.com/Niko1221/Strata/blob/v0.2.40/terminal/tools/strata_pack.py) targets [Qwen3.8-Flash-Next GSQ-RCO Q2_0](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) by default. A raw Hub download still needs preparation.

### Qwen4-35B-A3B has two ways to start

Both require the `q4_lite` build of the engine. The [release feed](https://github.com/Niko1221/Strata/releases/download/v0.2.40/strata-feed.json) lists the `strata-q4-lite` package under `shape_engines`, separately from the generic worker packages. Inside that package the [program is now called `strata`](https://github.com/Niko1221/Strata/blob/v0.2.40/terminal/strata_control/qwen4_family.py#L417-L422). The [upstream guide](https://github.com/Niko1221/Strata/blob/v0.2.40/docs/QWEN4_35B.md) describes the move away from the standalone executable and the conversion steps.

#### Reuse the Unsloth GGUF pair

For [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_XL), upstream uses [shard 1](https://github.com/Niko1221/Strata/blob/v0.2.40/terminal/strata_control/qwen4_family.py#L1756-L1757) for the model and [shard 2](https://github.com/Niko1221/Strata/blob/v0.2.40/terminal/strata_control/qwen4_family.py#L1898-L1906) for the IQ4_NL lookup table. The pair already supplies the table. Skip both standalone PLE downloads for this path. Match the hashes before reusing local files.

| Shard | Bytes | SHA-256 |
| --- | ---: | --- |
| 00001 | 24,719,106,144 | `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6` |
| 00002 | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

Strata prepares a 40-layer GGUF from the first shard. Its estimate allows about **27 GB of extra disk** for this build. The [launch arguments](https://github.com/Niko1221/Strata/blob/v0.2.40/terminal/strata_control/qwen4_family.py#L3174-L3191) point to the prepared GGUF and the second shard. Changing a catalog engine policy alone cannot prepare those files.

#### Download a native Strata tier

Choose **one** model file and **one** PLE table, plus the [four tokenizer assets](https://github.com/Niko1221/Strata/blob/v0.2.40/terminal/strata_control/qwen4_family.py#L1310-L1322) in `tokenizer/` (`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`). Strata converts the dense weights once and reads experts from the original `.strata` file. Keep it after conversion.

The [Hub file list](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/tree/7075570aadec5c33168c9295521d032bc2b83c48) includes two generations of Compact and Balanced. The [release's file mapping](https://github.com/Niko1221/Strata/blob/v0.2.40/terminal/strata_control/qwen4_family.py#L1561-L1584) selects v3 for new installs and accepts existing v2 files. The [model card](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) lists the earlier sizes. The totals include the tokenizer assets and exclude optional features, generated files and engine packages.

| File after `Qwen4-35B-A3B-` | Weights | Total with PLE-Q4 | Total with PLE-Q8_0 |
| --- | ---: | ---: | ---: |
| `Compact-v3.strata` | 15.26 GB | 26.80 GB | 37.04 GB |
| `Balanced-v3.strata` | 24.87 GB | 36.40 GB | 46.64 GB |
| `Ultra.strata` | 28.08 GB | 39.61 GB | 49.85 GB |
| `Compact.strata` (v2) | 11.49 GB | 23.02 GB | 33.26 GB |
| `Balanced.strata` (v2) | 22.64 GB | 34.17 GB | 44.41 GB |

- The [memory selection rules](https://github.com/Niko1221/Strata/blob/v0.2.40/terminal/strata_control/qwen4_fit.py) suggest Balanced for a 24 GiB discrete card. They favor `PLE-Q8_0.gguf` (21.76 GB) when system RAM allows and `PLE-Q4.gguf` (11.52 GB) otherwise. Expert weights can spill to system memory.
- [Optional files](https://github.com/Niko1221/Strata/blob/v0.2.40/terminal/strata_control/qwen4_family.py#L3226-L3231) include `MTP-ptq-e45bb9529f2e.strata` for speculative decoding, `Vision.strata` for images and `Loop.safetensors` for extra reasoning passes. Upstream can select Vision and MTP by default.
- The [official tree](https://huggingface.co/api/models/strata-engine/Qwen4-35B-A3B-Strata/tree/7075570aadec5c33168c9295521d032bc2b83c48) and [SC117 tree](https://huggingface.co/api/models/SC117/Qwen4-35B-A3B-abliterated-Strata/tree/3f9acd6430acda98cd9996cc2fa5e68a58acae51) list identical SHA-256 values for each corresponding PLE table. Their model weights differ. Sharing a verified table does not establish that Strata accepts a community model.

### Other Strata families

The [upstream catalog](https://github.com/Niko1221/Strata/blob/v0.2.40/README.md) and release feed distinguish more model-specific packages. Examples include [Inkling 2 Mini](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata), [Hy4 Flash](https://huggingface.co/strata-engine/Hy4-Flash-Strata), [Ling 3.2 Air](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata) and [NemoChonk Nano](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata). Each needs a separate file list and compatible engine build. Qwen4's PLE rules apply only to its own builds.

For example, [Hy4](https://huggingface.co/strata-engine/Hy4-Flash-Strata/tree/main) stores its Engram table in a separate `.strata` file. [Ling](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata/tree/main) splits SQ-96 across `.strata.part-aa` and `.strata.part-ab`. Selecting every file ending in `.strata` would miss both halves of Ling's weights and select its optional add-ons.

## Basalt

[Basalt v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) [requires an NVIDIA Blackwell SM 120 GPU on Linux x86_64](https://github.com/jesdga95/basalt/blob/v0.11.0/README.md#requirements). The [pack](https://github.com/jesdga95/basalt/blob/v0.11.0/docs/model-file.md) contains weights, tokenizer, chat template, metadata and any bundled drafter or vision projector. Raw GGUFs and safetensors need model-specific conversion.

### Ready-made Hugging Face packs

These examples cover [Basalt’s model list](https://github.com/jesdga95/basalt/blob/v0.11.0/docs/models/index.md). The first 12 bytes of each listed file verified as `BASALTMF` and little-endian version 2. These checks establish neither full file integrity nor successful inference.

| Hugging Face repository | Example file |
| --- | --- |
| [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/main) | `Qwen4-35B-A3B-NVFP4.basalt` |
| [jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/tree/main) | `Qwen3.8-FN-NVFP4-DQ6_K.basalt` |
| [jesdga/Qwen3.8-27B-Basalt](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/tree/main) | `Qwen3.8-27B-QUASAR-NVFP4.basalt` |
| [jesdga/Qwen3.6-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt/tree/main) | `Qwen3.6-35B-A3B-NVFP4.basalt` |
| [jesdga/DeepSeek-V4.1-Flash-1017-Basalt](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt/tree/main) | `DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt` |
| [jesdga/Gemma-4-Basalt](https://huggingface.co/jesdga/Gemma-4-Basalt/tree/main) | `Gemma-4-12B-it-F8.basalt`, `Gemma-4-26B-A4B-it-NVFP4-F8.basalt` or `Gemma-4-31B-it-NVFP4-F8.basalt` |
| [jesdga/Hy4-flash-Basalt](https://huggingface.co/jesdga/Hy4-flash-Basalt/tree/main) | `Hy4-flash-NVFP4.basalt` |
| [jesdga/Inkling-2-Mini-Basalt](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/tree/main) | `Inkling-2-Mini-NVFP4-MX8.basalt` |
| [jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/tree/main) | `Mistral-5-Nano-Preview-MXFP4.basalt` |
| [jesdga/Muse-Glimmer-1.5-Basalt](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt/tree/main) | `Muse-Glimmer-1.5-30B-NVFP4.basalt` |
| [florian862-art/ERNIE-5.5-Flash-Preview-Basalt](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt/tree/main) | `ERNIE-5.5-Flash-Preview-MXFP4.basalt` |
| [vwdubb/GLM-5.3-Flash-Basalt](https://huggingface.co/vwdubb/GLM-5.3-Flash-Basalt) | `GLM5.3-Flash-UD-IQ1_S.basalt` (community conversion) |

### Version traps

[Basalt reads v2 and v3](https://github.com/jesdga95/basalt/blob/v0.11.0/src/core/model_file.cpp#L348-L399). Its [writer](https://github.com/jesdga95/basalt/blob/v0.11.0/tools/model_file.py#L26-L76) defaults to v2 for one file and v3 for multiple parts. Older v1 packs need [migration](https://github.com/jesdga95/basalt/blob/v0.11.0/tools/migrations/README.md).

For [DeepSeek-V4.1-Flash-1214](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt), native MXFP4 requires keeping both numbered files together and opening `-01.basalt` in Basalt. Even the standalone [`DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt`](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt/blob/1e350a449593b6c9b260ddd514fce81d7bfa714a/DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt) has version 3 with zero extra parts in its header. Neither imports into llmmgr.
