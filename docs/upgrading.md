# Upgrading

1. Record `llmmgr --version`, `llmmgr list --json`, installed engine versions and any pins. Keep the previous executable available.
2. Stop serving and running models, including detached sessions. Back up [configuration, state and managed data](configuration.md) together. Preserve symlinks and separately back up their external targets.
3. Install the desired manager release using the [installation instructions](../README.md#install). Verify the binary version and compare model and engine inventories before restarting.
4. Check `llmmgr engine recipes --no-sync` and test a known workload. Engine updates are separate from manager upgrades. Review `llmmgr engine update --help` before changing installed variants.

## Installed engines

Revocations recorded by any channel apply to installed engines, including
pinned ones. Keep the provenance files alongside each engine when restoring
a backup. The manager uses them to check the original upstream archive,
executable and companion libraries even after an index update or a [NixOS
loader patch](nixos.md#prebuilt-engines).

New native registry installs record their companion archive digests in
`registry-companions.json` inside the package. An empty list means the
package used no separate runtime archives.

For older installs without this file, the manager checks the signed
listings it still has. If a refresh revokes a companion, the manager keeps
the affected listing for these checks even after the package leaves the
catalog. If the original listing disappeared before the revocation and
no other channel retains it, the manager cannot recover those digests.
Switch such installations to a freshly installed, verified build before
resuming service.

## Local benchmark history

Earlier server benchmarks could record partial output as a success if the
engine reported an error after the first token. These protocol 1 server
records remain visible in `llmmgr bench list`. Automatic selection ignores
them and `llmmgr optimize` measures those candidates again under protocol 2.
Existing `llama-bench` results and signed community bundles keep their
original protocol. No cache removal is needed.

Automatic selection compares local measurements made with the same
profile, driver, method, protocol, prompt length, generation length and
batch size. It prefers server API measurements, then the workload covering
the most eligible engines, then the most recent measurement. Use
`llmmgr run <model> --explain` to see the workload behind a local ranking.

## Clusters

Check each node's version and `llmmgr cluster status --json` before and
after upgrading. Verify registration on workers and the expected providers
on the master. For [mesh](cluster.md#mesh-mode), check that each binary lists
`-mesh string` in `llmmgr serve --help` before setting `role = "mesh"`.
The CLI accepts both `-mesh` and `--mesh`. Verify
each entry node sees its expected peers and providers. Protect plaintext `credentials.toml` separately from shared
backups. Keep it owner-only when restoring it.

## Rollback

For an engine change, inspect the family's active and last-known-good pointers before using `llmmgr engine rollback <name> <variant>`. For a manager rollback, stop the new version and restore the prior executable. If it cannot read the state schema, restore the matching backup as a unit. Do not manually lower schema numbers.

Before rolling back to a build without mesh support, restore a supported role and remove `mesh_peers`.
Before starting a pre-cluster build, restore a compatible `config.toml` or
remove its `[cluster]` section. Older builds reject unknown keys. Supply
the router key via the supported environment variables if the old version
does not read `credentials.toml`.

## Existing model libraries

Existing imports keep their recorded revisions. New GGUF imports derive the revision from the complete member set. Reimporting an identical set adds requested aliases. This update does not recover a previously overwritten copy or automatically delete untracked files. Check older copies against their source before removing originals.

The first use of a symlinked model after upgrading can take longer. The
manager discards old verification cache entries and rehashes each target
of 16 MiB or more once before reusing its checksum. If the target changed,
restore the original file or import the new content as a separate set.
