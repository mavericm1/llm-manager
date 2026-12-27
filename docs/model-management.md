# Model management

## Offline smoke test

From the repository root, use the small GGUF fixture to check local storage without installing an engine. Use a fresh state directory for this example. The final command removes the test copy.

```sh
llmmgr import testdata/models/stories260K-f32.gguf --copy --alias tiny
llmmgr import testdata/models/stories260K-f32.gguf --copy --alias demo
llmmgr inspect tiny
llmmgr inspect demo --json
llmmgr verify tiny
llmmgr list
llmmgr rm demo --dry-run
llmmgr rm demo --yes
```

Both aliases should resolve to the same digest. Removing either removes that set and its aliases. The repository fixture stays intact.

## Choose where the files live

- Default import creates a managed symlink and records the original location. Keep the source in place. Removal only unlinks the managed link.
- `--copy` needs space for an independent copy. A separate symlink import of the same weights gets its own identity. Use different aliases for the two.
- For a local vision model, include `--mmproj ./mmproj.gguf` during import. For a split GGUF, point at any shard and keep all parts together. For safetensors, supply a directory with weights, config and tokenizer.
- Preview bulk imports with `llmmgr import --scan /path/to/library --dry-run`. Review aliases and projector choices before removing `--dry-run`.

## Select a model

Hub references take the form `hf:org/repo:QUANT@revision`. A full commit pins the revision. Use `llmmgr quants hf:org/repo` to list quants, projectors and optional companions. Use `--gguf-file <path>` when multiple GGUF files share the same quant label. Request vision with `pull --include-vision` and select among multiple projectors with `--mmproj`.

Optional companion files (DFlash/MTP drafters, LoRA adapters, imatrix calibration files, and support files such as `config.json`, `generation_config.json`, `params`, and `template`) can be selected interactively, with `--companion <kind|path|all>`, or alone from separate repositories with `--companions-only`. Pass `--no-companions` to skip the interactive prompt. To configure llama.cpp speculative decoding, pass `--spec-type` and `--draft-model <abs-path>` to `run`, `bench`, `catalog add`, or `profile set`.

A pulled repository name alone does not create a short alias. Use the full reference, an explicit alias, or an unambiguous digest prefix from `llmmgr list`. For an exact catalog target use `sha256:<full-set-digest>`. Router public IDs live in the catalog separately from local aliases.

If a catalog entry shows **Model mismatch**, open it with Enter to see which files the engine accepts. Edit the ref to use a compatible model or change the engine policy to keep the current files. The entry stays saved.

## Resume, discard and update downloads

In Downloads, interrupted multi-file pulls appear as one resumable row. Select it and press `p` to restore the quantization, exact `--gguf-file`, vision projector, and companion selections while pinning the commit from the destination directory. If the journal record has expired, enter the original quantization in the pull form. From the CLI, repeat `llmmgr pull 'hf:org/repo:QUANT@commit'` with the original flags.

Press `D` on an interrupted row to discard either one partial file or the entire interrupted download (including its completed shards and projectors after confirmation; files shared by installed sets or completed pulls are kept). Press `U` (selected model) or `u` (all local models) to check Hub repositories for newer commits and pull updates with confirmed catalog switching.

A Qwen4 file ending in `-PLE-Q4.gguf` or `-PLE-Q8_0.gguf` contains a lookup table. Downloading it alone leaves you without the model weights. Choose complete weights supported by your engine before starting a large transfer.

## Verify and remove

Use `llmmgr inspect <ref>` before removal. It compares presence and size and displays stored hashes. A matching size alone cannot prove that content is unchanged. Symlink targets are revalidated before use.

### Why a linked model may need another check

For a linked file of at least 16 MiB, llmmgr reuses a successful SHA-256
check when the target path, size, device, inode, modification time, change
time and recorded digest still match. Smaller linked files are hashed on
each resolution. Changing `models_dir` leaves the original import mode
intact, even if the target is now inside the configured directory.

The manager checks linked files again just before starting an engine.
This catches changes after catalog startup or between an eviction and
the next load. Requests to an already running engine do not repeat the
check. Stop the engine before replacing files it may still have mapped.
The check covers members of the selected model set. Passing a path in an
engine argument does not add that file to the set. Use `llmmgr inspect`
to see which files have recorded checksums.

The disposable cache lives at `<CacheHome>/symlink-verify.json`. Schema 1
could pair a digest with the identity of a replacement file. Schema 2
binds the digest to the file read during verification. Upgrading from
schema 1 requires one full read of each linked file as it comes into use.
Missing, unreadable and malformed caches also trigger rechecks. A failed
cache write produces a warning and the next use checks the file again.

The [router](operations.md#while-linked-models-are-being-verified) and
TUI can share an in-progress check. A digest mismatch keeps that model
unavailable. Restore the original file or import the new content and
update the catalog before reloading.

### Check file contents offline

Run `llmmgr verify tiny` after moving a library or restoring a backup.
Use `llmmgr verify --all --json` to check every set in inventory order.
Verification reads every correctly sized regular file, including external
targets of managed links. Large libraries can take time. Ctrl+C cancels the
check. It never downloads, repairs or launches anything.

If an imported link is missing after changing `paths.models_dir`, verification
also checks the original `<data>/models` location. Only a link to the exact
recorded target qualifies. The report marks it with `default_link: true`
and still checks the target size and SHA-256. An existing entry in the
configured directory always takes precedence.

The JSON array contains a set digest, an `ok` flag and per-member results.
Exit 0 means every check passed (including an empty array for an empty
library). Exit 1 means a failed check or runtime error. Exit 2 means invalid
arguments. Each member has one of the following statuses.

| Status | Meaning |
| --- | --- |
| `ok` | The file matches the size and SHA-256 recorded in the local inventory. |
| `invalid_path` | The managed directory or member path failed validation, for example because a parent directory became a symlink. |
| `missing` | The managed file, managed link or external target is missing. |
| `link_mismatch` | The managed link no longer points to its recorded absolute target or has been replaced by a non-link. |
| `not_regular` | The managed copy or resolved link target is not a regular file, for example a directory. |
| `unreadable` | Verification could not inspect or read the file, for example because of a permissions error. |
| `size_mismatch` | The file is larger or smaller than expected. |
| `digest_mismatch` | The size matches but the SHA-256 differs. |

Compare expected and actual hashes in the JSON. A match establishes consistency
with the local inventory. For local imports, the original file is the baseline.

### Remove a model

Stop active runs first. `llmmgr rm <ref>` prompts before removing the selected set. Other sets keep files they share at the same managed path. Review `llmmgr catalog list` separately and remove obsolete public IDs with `llmmgr catalog rm <id>`.


### Preview a removal

Run `llmmgr rm demo --dry-run` before deleting a set. The preview lists its
aliases and each file action. `remove` counts the logical size of an owned
file. `unlink` leaves the external target intact. `keep_shared` identifies
members another set still needs. `missing` marks an absent member and
`keep_non_link` marks a replacement found in place of an expected link.
`keep_default_link` means a matching import link remains under the default
`<data>/models` directory after a change to `paths.models_dir`. Removal
leaves that link and its external target untouched.
These actions contribute zero bytes. Preview and removal both reject a directory
in place of a managed weight or projector file, even when it is shared.

For scripts, use `llmmgr rm demo --dry-run --json`. A successful preview
returns exit 0 even when `active` is true and removal is blocked.
`managed_bytes` sums logical file sizes. The space actually released can
differ on compressed filesystems or when hard links exist. Removal checks
leases and shared references again. Omit both preview flags to remove a
set. Combining `--dry-run` with `--yes` is a usage error.
