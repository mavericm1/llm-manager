# Upgrading

1. Record `llmmgr --version`, `llmmgr list --json`, installed engine versions and any pins. Keep the previous executable available.
2. Stop serving and running models, including detached sessions. Back up [configuration, state and managed data](configuration.md) together. Preserve symlinks and separately back up their external targets.
3. Install the desired manager release using the [installation instructions](../README.md#install). Verify the binary version and compare model and engine inventories before restarting.
4. Check `llmmgr engine recipes --no-sync` and test a known workload. Engine updates are separate from manager upgrades. Review `llmmgr engine update --help` before changing installed variants.

## Rollback

For an engine change, inspect the family's active and last-known-good pointers before using `llmmgr engine rollback <name> <variant>`. For a manager rollback, stop the new version and restore the prior executable. If it cannot read the state schema, restore the matching backup as a unit. Do not manually lower schema numbers.

## Existing model libraries

Existing imports keep their recorded revisions. New GGUF imports derive the revision from the complete member set. Reimporting an identical set adds requested aliases. This update does not recover a previously overwritten copy or automatically delete untracked files. Check older copies against their source before removing originals.
