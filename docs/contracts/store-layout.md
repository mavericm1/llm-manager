# Store Layout & JSON State Contract — frozen contract

> **Status: FROZEN (v1).** Producer: workstream 1A. Consumers: 1F (model
> store), 1G (index client), 1H (engine installer), 1J (selection), 1M
> (supervisor), 1N (router), 1L (CLI), 1O (acceptance). This document and
> `internal/store/` + `internal/config/` are the authoritative definition
> of the local state contract. Changes require an explicit schema version
> bump (`"schema": 2`) with a migration plan and owner approval — see §9.
>
> The channel-history fields of `engineList.json` (`last_snapshot`,
> `last_sha256`, `known_revoked_sha256`) are embedded **verbatim** from
> `docs/contracts/registry-schema.md` §9 (frozen 0B contract) so 1G/1H can
> persist the validator's `next_state` summary atomically. The
> `RegistryArtifact` shape is aligned 100% with
> `registry/schema/v1/schema.json`.

Related frozen docs: `ARCHITECTURE.md` §3 (local state & model
acquisition), §6 (registry, distribution and trust), `docs/contracts/recipe-schema.md`
(0A), `docs/contracts/registry-schema.md` (0B).

## 1. Overview: five JSON files, no database

Local state is **five dedicated, schema-versioned (`"schema": 1`) JSON
files** under the XDG state directory. There is **no embedded database and
no database driver**; these five files are the only state (ARCHITECTURE.md
§3). Each file is an independent typed document owned by one store module
in `internal/store/`:

| File | StoreID (lock order) | Go type | Responsibility |
| --- | --- | --- | --- |
| `knownRecipes.json` | 0 `StoreKnownRecipes` | `KnownRecipesDoc` | Known engine build recipes, source pins, variant metadata, recipe revisions |
| `downloadableModels.json` | 1 `StoreDownloadableModels` | `DownloadableModelsDoc` | Known/configured downloadable-model catalog: canonical HF refs, quants, router-allowed model definitions |
| `modelInventory.json` | 2 `StoreModelInventory` | `ModelInventoryDoc` | Local model file sets: members, set digests, GGUF metadata, shared references, usage |
| `engineList.json` | 3 `StoreEngineList` | `EngineListDoc` | Verified registry engines per channel, monotonic snapshot high-water marks, expiry, revocations |
| `engineInventory.json` | 4 `StoreEngineInventory` | `EngineInventoryDoc` | Installed engines, active/last-known-good pointers, pins, process leases |

Every document carries an explicit `"schema": 1` field. A binary that
encounters a **missing or unknown schema version fails loudly** with
`ErrUnsupportedSchema` — it never guesses, migrates silently or drops
fields (ARCHITECTURE.md §3, §12). Corrupt JSON fails loudly with
`ErrCorruptStore`. Unknown JSON fields are rejected (strict decode).

## 2. XDG layout (config.Paths)

`internal/config` resolves the layout, honoring `XDG_CONFIG_HOME`,
`XDG_DATA_HOME`, `XDG_CACHE_HOME` and `XDG_STATE_HOME`. Unset, empty or
non-absolute variables fall back to the documented defaults
(ARCHITECTURE.md §3):

```text
~/.config/llm-manager/       config.toml, aliases.toml, credentials.toml (optional, 0600)
~/.local/share/llm-manager/
  models/<org>/<repo>/<rev>/<files...>
  engines/<name>/<variant>/<version>/<sha>/
    llama-server, LICENSE*, meta.json, SBOM
~/.cache/llm-manager/        downloads/, indexes/
~/.local/state/llm-manager/
  logs/
  locks/                     per-file flock lock files (<name>.lock)
  knownRecipes.json
  downloadableModels.json
  modelInventory.json
  engineList.json
  engineInventory.json
```

Path accessors (all on `config.Paths`):

| Accessor | Path |
| --- | --- |
| `ConfigFile()` | `<config>/config.toml` |
| `AliasesFile()` | `<config>/aliases.toml` |
| `CredentialsFile()` | `<config>/credentials.toml` (optional, mode `0600`) |
| `ModelsDir()` | `<data>/models` |
| `ModelDir(org, repo, rev)` | `<data>/models/<org>/<repo>/<rev>` (validated) |
| `EnginesDir()` | `<data>/engines` |
| `EngineInstallDir(name, variant, version, sha)` | `<data>/engines/<name>/<variant>/<version>/<sha>` (validated) |
| `DownloadsCacheDir()` | `<cache>/downloads` |
| `IndexesCacheDir()` | `<cache>/indexes` (disposable; persisted history lives in state) |
| `LogsDir()` | `<state>/logs` |
| `LocksDir()` | `<state>/locks` |
| `KnownRecipesPath()` … `EngineInventoryPath()` | the five `<state>/*.json` files |

`PathsFromRoot(root)` builds an isolated layout (`<root>/config`,
`<root>/data`, `<root>/cache`, `<root>/state`) for tests and future
`--root` overrides.

### 2.1 Safe path rules

Every path segment derived from input, archive entries or the Hub passes
`ValidateSegment`: rejected are empty strings, `"."`, `".."`, any `/` or
`\`, NUL bytes, whitespace and control characters, and absolute segments.
`SafeJoin(root, segments...)` joins validated segments and guarantees the
result is within `root`. `EnsureWithinRoot(root, p)` additionally resolves
symlinks of the deepest existing ancestor and rejects any path that
resolves outside `root` (symlink escape). Cache deletion must never remove
installed packages, models or trust history (ARCHITECTURE.md §3).

### 2.2 Configuration & secrets

- `config.toml` (`Config`): router bind/limits, engine channel + registry
  URL, download endpoint/token-env/concurrency. Defaults apply for omitted
  fields; a missing file yields the default configuration. Unknown keys
  and invalid values are rejected.
- `aliases.toml` (`Aliases`): `[[alias]]`-style table mapping names to
  `hf_ref` (+ optional lowercase `quant`). Authoritative for user-defined
  names; `modelInventory.json` stores resolved alias mappings as a
  convenience (ARCHITECTURE.md §3).
- `config.toml` references credentials by environment variable name only.
  The optional private [credentials.toml](../configuration.md#credentialstoml)
  supplies router and cluster defaults when launch options and environment
  variables are empty. Hugging Face tokens remain environment-only.
  JSON state and logs omit credentials. `Secrets.String()` and `Redacted()`
  expose presence only (ARCHITECTURE.md §3, §6).

## 3. Document schemas (v1)

All documents: JSON object, canonical encoding (§5), `"schema": 1`
required. Field names below are the exact JSON keys.

### 3.1 `knownRecipes.json` — `KnownRecipesDoc`

```json
{
  "schema": 1,
  "recipes": {
    "<name>/<variant>": {
      "name": "llama.cpp",
      "variant": "cpu-generic",
      "mode": "build",
      "revision": 1,
      "upstream_version": "b13449",
      "commit": "<full-40-hex>",
      "recipe_sha256": "<64-hex of the canonical merged recipe JSON>",
      "compatibility": {
        "os": "linux",
        "arch": "x86_64",
        "backend": "cpu",
        "linkage": "fully-static",
        "cpu_features": [],
        "formats": ["gguf"],
        "glibc_min": "<Linux driver-dependent/prebuilt-upstream/managed-python only; omitted for fully-static or darwin>",
        "cuda": { "...": "only when backend == cuda" },
        "vulkan": { "...": "only when backend == vulkan" },
        "sycl": { "...": "only when backend == sycl" },
        "rocm": { "...": "only when backend == rocm" }
      },
      "updated_at": "<RFC3339>"
    }
  }
}
```

- Map key MUST equal `"<name>/<variant>"`.
- `mode` is `"build"` | `"prebuilt"` (recipe-schema.md §5.1).
- `compatibility` uses the frozen shared vocabulary (recipe-schema.md §8 /
  registry-schema.md §4.2): `glibc_min` present on Linux iff `linkage` is
  `"driver-dependent"`, `"prebuilt-upstream"` or `"managed-python"` (absent
  for `"fully-static"` or `os == "darwin"`); `cuda` present iff `backend ==
  "cuda"`; `vulkan` present iff `backend == "vulkan"`. Native Linux x86_64
  `sycl` and `rocm` records carry their matching runtime block, including any
  ROCm `gfx_targets`. Installed engines preserve these requirements in
  `compatibility` for offline checks. Older records without this field remain
  readable.
- `recipe_sha256` is the digest of the canonical merged recipe JSON
  (recipe-schema.md §9) — a stable identity for the merged recipe.

### 3.2 `downloadableModels.json` — `DownloadableModelsDoc`

```json
{
  "schema": 1,
  "models": {
    "<id>": {
      "id": "qwen3:8b",
      "hf_ref": "hf:Qwen/Qwen3-8B-GGUF",
      "quant": "q4_k_m",
      "revision": "<commit-or-ref>",
      "description": "…",
      "engine_policy": "auto",
      "runtime_options": { "context_size": 8192 },
      "capabilities": ["chat", "completions"],
      "router_exposed": true,
      "updated_at": "<RFC3339>"
    }
  }
}
```

- Map key MUST equal `id`. `hf_ref` MUST start with exactly one of three
  reference prefixes (`Validate()` enforces this):
  - `hf:<org>/<repo>[:<quant>][@<rev>]` — the canonical Hub reference
    (the original schema-v1 rule, preserved unchanged),
  - `local:<repo>[:<quant>][@<rev>]` — a locally imported model set in
    the reserved local namespace (ARCHITECTURE.md §3); `<repo>` is a
    single safe path segment and the form matches the `local:<repo>@<rev>`
    source recorded for imports,
  - `sha256:<64-hex>` — an exact model set digest (the lowercase hex
    `set_digest` of `modelInventory.json` §3.3).
  Empty refs, bare unprefixed strings, malformed `sha256:` digests and
  refs with empty components, whitespace or traversal are rejected. This
  is an **additive schema-v1 relaxation**: every `downloadableModels.json`
  document that was valid under the `hf:`-only rule stays 100% valid, and
  no schema bump or migration is required.
- `quant` is lowercase when present.
- This is the router catalog (ARCHITECTURE.md §9): resolved by exact
  lookup only; **no request can trigger an arbitrary download**. It is
  distinct from CLI aliases. `local:` and `sha256:` entries reference
  locally imported model sets and never imply a Hugging Face download.

### 3.3 `modelInventory.json` — `ModelInventoryDoc`

```json
{
  "schema": 1,
  "sets": {
    "<set_digest>": {
      "set_digest": "<64-hex>",
      "source": "hf:Qwen/Qwen3-8B-GGUF:Q4_K_M",
      "org": "Qwen",
      "repo": "Qwen3-8B-GGUF",
      "revision": "<resolved-commit>",
      "quant": "q4_k_m",
      "format": "gguf",
      "origin": "hub",
      "base_dir": "models/Qwen/Qwen3-8B-GGUF/<rev>",
      "members": [
        {
          "role": "model",
          "relative_path": "Qwen3-8B-Q4_K_M-00001-of-00002.gguf",
          "size": 4612000000,
          "sha256": "<64-hex>",
          "symlink_target": "<omitted unless origin == import-symlink>"
        }
      ],
      "metadata": {
        "architecture": "qwen3",
        "context_length": 40960,
        "quant_type": "Q4_K_M",
        "layer_count": 36,
        "kv_heads": 8,
        "head_dim": 128,
        "file_type": "1"
      },
      "aliases": ["qwen3:8b"],
      "verified_origin": "hf-api-lfs-metadata",
      "created_at": "<RFC3339>",
      "last_used_at": "<RFC3339>"
    }
  }
}
```

- Map key MUST equal `set_digest`; `Validate()` **recomputes the digest
  from the members** and rejects any mismatch.
- `origin` is `"hub"` | `"import-copy"` | `"import-symlink"` (imports get
  a reserved local namespace and content-based revision; a symlink records
  `symlink_target` and is the explicit exception to managed-file ownership,
  ARCHITECTURE.md §3).
- `members` is a non-empty list of `(role, relative_path, size, sha256)`
  records; roles include `model` (single or split GGUF shards) and
  `mmproj` (vision projector).
- `aliases` records resolved alias mappings; `aliases.toml` remains
  authoritative.

#### 3.3.1 Canonical `set_digest` computation (frozen)

`ComputeSetDigest(members []FileMember) (string, error)`:

1. Reject an empty member list, empty `role`/`relative_path`/`sha256`,
   negative `size`, and duplicate `(role, relative_path)` pairs.
2. Sort members by `(role, relative_path, sha256)` — the digest is
   **order-independent**.
3. Hash the concatenation of one record per member:
   `<role>\x00<relative_path>\x00<size-decimal>\x00<sha256>\x00<symlink_target>\n`
   (empty `symlink_target` contributes an empty field).
4. The digest is the lowercase hex SHA-256 of those bytes (64 chars).

`SharedMemberRefCounts()` counts, per member `relative_path`, how many
sets reference it (a path counts at most once per set). For removal, scope
the count to sets with the same `base_dir`. Removal of one
quant MUST NOT delete a shared file (e.g. an `mmproj` still referenced by
another set) — check `SharedMemberRefCounts()[path] > 1` before unlinking
(ARCHITECTURE.md §3).

### 3.4 `engineList.json` — `EngineListDoc`

Persisted channel history, **outside** the disposable index cache
(`~/.cache/llm-manager/indexes/`). The three history fields are frozen by
registry-schema.md §9 and MUST keep their exact names/semantics:

```json
{
  "schema": 1,
  "channels": {
    "stable": {
      "last_snapshot": 42,
      "last_sha256": "<64-hex of the exact raw bytes of the last accepted snapshot>",
      "known_revoked_sha256": [],
      "published_at": "<RFC3339>",
      "expires": "<RFC3339>",
      "snapshot_verified_at": "<RFC3339>",
      "artifacts": [ "<RegistryArtifact>" ]
    },
    "experimental": { "…": "same shape" }
  }
}
```

- Channel keys are `"stable"` | `"experimental"` only.
- `last_snapshot`: high-water mark of the last accepted snapshot number
  (0 = no history yet). `last_sha256`: digest of the exact raw snapshot
  bytes (equivocation check, registry-schema.md §8 step 6).
- `known_revoked_sha256`: unique 64-hex digests revoked as of the last
  accepted state; **preserved across refresh failures** and unioned with
  each snapshot's `revoked_sha256` before filtering (registry-schema.md
  §8 step 7).
- `artifacts`: the artifacts of the currently listed snapshot; each is a
  `RegistryArtifact` **aligned 100% with registry-schema.md §4–§5**
  (identity, compatibility, capability metadata with the
  absent/null-vs-empty `supported_architectures` distinction, transport &
  verification, `provenance`). 1G persists the validator's `next_state`
  summary plus the accepted artifacts atomically via `Update`.

### 3.5 `engineInventory.json` — `EngineInventoryDoc`

```json
{
  "schema": 1,
  "installs": {
    "<archive-sha256-or-local-digest>": {
      "digest": "<64-hex>",
      "executable_sha256": "<64-hex>",
      "name": "llama.cpp",
      "variant": "cpu-generic",
      "version": "b13449-r1",
      "upstream_version": "b13449",
      "commit": "<full-40-hex>",
      "recipe_revision": 1,
      "adapter": "llama-server",
      "adapter_version": 1,
      "executable": "llama-server",
      "executable_path": "<optional, relative path inside install_dir>",
      "install_dir": "<data>/engines/llama.cpp/cpu-generic/b13449-r1/<digest>",
      "origin": "registry",
      "linkage": "fully-static",
      "backend": "cpu",
      "installed_at": "<RFC3339>",
      "compatibility": { "...": "optional saved host compatibility requirements" },
      "python_runtime_sha256": "<optional, managed-python verified runtime digest>",
      "python_input_sha256": ["<optional, managed-python uv/python/sdk/lock digests>"]
    }
  },
  "pointers": {
    "<name>/<variant>": {
      "active_digest": "<64-hex-or-empty>",
      "last_known_good_digest": "<64-hex-or-empty>",
      "pinned_digest": "<64-hex-or-empty>"
    }
  },
  "leases": [
    {
      "lease_id": "<unique>",
      "workload_id": "<unique>",
      "model_set_digest": "<64-hex>",
      "engine_digest": "<64-hex>",
      "pid": 1234,
      "proc_start_time": 2147483648,
      "endpoint": "127.0.0.1:34567",
      "state": "ready",
      "created_at": "<RFC3339>"
    }
  ]
}
```

- `installs` key MUST equal `digest`. `origin` is `"registry"` |
  `"local-build"` | `"prebuilt-upstream"`. The latter records a verified upstream
  release installed from a pinned recipe. Record the immutable install **before** changing its
  active pointer (ARCHITECTURE.md §6 step 5).
- `pointers` keys are `"<name>/<variant>"`. Empty digest strings mean
  "unset".
- `leases`: one entry per running engine process. `proc_start_time` is the
  process start identity from `/proc/<pid>/stat` field 22 (clock ticks
  since boot), read via `ReadProcStartTime(pid)`.

#### 3.5.1 Lease reconciliation contract (frozen)

`ReconcileStaleLeases(doc)` prunes a lease **iff** its PID is not alive
**or** the live process's start time does not equal the recorded
`proc_start_time` (PID-recycling guard, ARCHITECTURE.md §3: "Validate PID
plus process start identity when reconciling stale leases"). It returns
the removed leases and mutates the document in place; the caller persists
the result under the `engineInventory` lock. A process owned by another
user (EPERM on signal 0) counts as alive.

#### 3.5.2 Protected-digest contract (frozen)

`Manager.IsEngineDigestProtected(ctx, digest)` returns true iff the digest
is referenced by any lease (`engine_digest`) or by any pointer
(`active_digest`, `last_known_good_digest`, `pinned_digest`). Pruning and
rollback MUST respect it (ARCHITECTURE.md §6).
`Manager.IsModelSetActive(ctx, setDigest)` returns true iff any lease
references `model_set_digest`; active sets MUST NOT be removed.

## 4. Locking protocol (frozen)

- **Per-file `flock`** (`syscall.Flock`) on `<state>/locks/<name>.lock`
  (`knownRecipes.lock`, `downloadableModels.lock`, `modelInventory.lock`,
  `engineList.lock`, `engineInventory.lock`).
- **Canonical lock order** for ANY multi-file update, deduplicated before
  acquisition:
  `knownRecipes → downloadableModels → modelInventory → engineList → engineInventory`.
  `LockMany(ctx, locksDir, ids...)` sorts/deduplicates via
  `CanonicalOrder` and acquires in that order; `Unlock()` releases in
  reverse order. Deadlock-free by construction.
- Writers take `LOCK_EX`; readers (`Store.Read`) take `LOCK_SH`.
- Lock acquisition honors `context.Context` cancellation (non-blocking
  `LOCK_NB` polling with context checks; cancellation releases any
  partially acquired locks).
- **Never hold file locks across network I/O, downloads or engine
  startup** (ARCHITECTURE.md §3). `Store.Update`'s callback `fn` is a pure
  read-modify-write function; do the I/O outside.

## 5. Atomic write protocol (frozen)

`WriteJSONAtomic(path, doc)` (used by every `Store.Update`):

1. Marshal canonical JSON: 2-space indentation, UTF-8, map keys sorted
   (encoding/json order), exactly one trailing newline.
2. Write a sibling temp file `<name>.json.tmp.<pid>.<rand>` in the same
   directory (same filesystem guarantees atomic rename).
3. `file.Sync()` (fsync) → `file.Close()`.
4. `os.Rename()` over the target.
5. Open the parent directory and `dir.Sync()` (fsync the directory) so the
   rename is durable.
6. On ANY error the temp file is removed — no stray `.tmp` files survive.

Readers see only complete documents; after interruption, revalidate and
resume under the lock (ARCHITECTURE.md §3 pull transaction).

## 6. Typed store API (frozen surface)

```go
m := store.NewManager(config.Paths)            // or PathsFromRoot for tests
doc, err := m.ModelInventory().Read(ctx)       // LOCK_SH; missing file → clean schema-1 default (not created)
err := m.ModelInventory().Update(ctx, func(d *store.ModelInventoryDoc) error {
    // pure mutation only; validated + atomically published on return
    return nil
})
lock, err := m.LockMany(ctx, store.StoreEngineList, store.StoreEngineInventory)
defer lock.Unlock()                            // canonical order, reverse release
```

- `Store[T].Read` / `Store[T].Update` are generic over the five document
  types; `Document` (`StoreID()`, `Validate()`) is enforced on every read
  and before every write.
- Missing files are NOT created by `Read`; the first `Update` creates them
  (and the `locks/` directory) atomically.
- `ErrUnsupportedSchema` (missing/unknown `"schema"`), `ErrCorruptStore`
  (invalid JSON, unknown fields, trailing data, failed `Validate`) are
  the only failure classes; both are loud.

## 7. Fixtures

`testdata/store/valid/` contains one valid fixture per file;
`testdata/store/invalid/` contains, per file, one unsupported-schema
fixture (`"schema": 2`) and one corrupt-JSON fixture. Tests load every
fixture through the real store read path. Fixtures are part of the
contract: schema changes must update fixtures in the same change.

## 8. Consumers' obligations

- **1F** publishes model sets by rewriting `modelInventory.json` under its
  lock in one transaction (§5); revalidates already-renamed members after
  interruption; checks `SharedMemberRefCounts` and `IsModelSetActive`
  before removal.
- **1G** persists accepted snapshots into `engineList.json` atomically:
  `last_snapshot`/`last_sha256`/`known_revoked_sha256` per §9 of the
  registry contract, verbatim; never drops known revocations on failed
  refreshes.
- **1H** records immutable installs before pointer changes; prunes only
  unprotected digests; installs under `EngineInstallDir`.
- **1M/1N** create/release leases with PID + `proc_start_time`; reconcile
  stale leases at startup and before residency decisions.
- Nobody holds locks across network I/O; nobody writes state files outside
  `WriteJSONAtomic`.

## 9. Versioning rules

- `schema` is frozen at `1`. Any field-level change requires a version
  bump to `2` with a migration plan, owner approval and new fixtures.
  Older binaries MUST fail loudly on `schema: 2` (they do:
  `ErrUnsupportedSchema`); newer binaries own explicit migration rules
  from `1` (ARCHITECTURE.md §12).
- The `engineList.json` channel-history fields and `RegistryArtifact`
  shape are additionally bound by the frozen 0B registry contract; changes
  there require 0B/owner approval first.
- Lock order, atomic-write protocol and lease reconciliation rules are
  invariant under any future change (ARCHITECTURE.md §12).
