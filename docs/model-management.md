# Model management

## Offline smoke test

From the repository root, use the small GGUF fixture to check local storage without installing an engine. Use a fresh state directory for this example. The final command removes the test copy.

```sh
llmmgr import testdata/models/stories260K-f32.gguf --copy --alias tiny
llmmgr import testdata/models/stories260K-f32.gguf --copy --alias demo
llmmgr inspect tiny
llmmgr inspect demo --json
llmmgr list
llmmgr rm demo --yes
```

Both aliases should resolve to the same digest. Removing either removes that set and its aliases. The repository fixture stays intact.

## Choose where the files live

- Default import creates a managed symlink and records the original location. Keep the source in place. Removal only unlinks the managed link.
- `--copy` needs space for an independent copy. A separate symlink import of the same weights gets its own identity. Use different aliases for the two.
- For a local vision model, include `--mmproj ./mmproj.gguf` during import. For a split GGUF, point at any shard and keep all parts together. For safetensors, supply a directory with weights, config and tokenizer.
- Preview bulk imports with `llmmgr import --scan /path/to/library --dry-run`. Review aliases and projector choices before removing `--dry-run`.

## Select a model

Hub references take the form `hf:org/repo:QUANT@revision`. A full commit pins the revision. Use `llmmgr quants hf:org/repo` to list options. Request vision with `pull --include-vision` and select among multiple projectors with `--mmproj`.

A pulled repository name alone does not create a short alias. Use the full reference, an explicit alias, or an unambiguous digest prefix from `llmmgr list`. For an exact catalog target use `sha256:<full-set-digest>`. Router public IDs live in the catalog separately from local aliases.

If a catalog entry shows **Model mismatch**, open it with Enter to see which files the engine accepts. Edit the ref to use a compatible model or change the engine policy to keep the current files. The entry stays saved. The [Basalt and Strata guide](../README.md#basalt-and-strata) lists their pack requirements.

## Resume an interrupted download

In Downloads, select the partial file and press `p`. llmmgr restores the quantization when it can match the original download record and pins the revision from the destination directory. If the record has expired, enter the original quantization in the pull form. From the CLI, repeat `llmmgr pull 'hf:org/repo:QUANT@commit'` with the original values. Use the same vision and projector options if applicable.

A Qwen4 file ending in `-PLE-Q4.gguf` or `-PLE-Q8_0.gguf` contains a lookup table. Downloading it alone leaves you without the model weights. For Strata, check the required pack layout before starting a large transfer.

## Verify and remove

Use `llmmgr inspect <ref>` before removal. It compares presence and size and displays stored hashes. A matching size alone cannot prove that content is unchanged. Symlink targets are revalidated before use.

Stop active runs first. `llmmgr rm <ref>` prompts before removing the selected set. Other sets keep files they share at the same managed path. Review `llmmgr catalog list` separately and remove obsolete public IDs with `llmmgr catalog rm <id>`.
