# Registry Schema v1 & Trust Contract — frozen contract

> **Status: FROZEN (v1).** Producer: workstream 0B. Consumers: 0H (release
> automation), 0I (publish spike), 1A (`engineList` store), 1G (index
> client), 1H (engine installer), 2F (offline bundles). This document,
> `registry/schema/v1/schema.json` and
> `registry/schema/v1/validate-registry.py` are the authoritative, mutually
> consistent definition of the contract. Changes require an explicit schema
> version bump and owner approval — see §12.
>
> **Amendment 2026-12-18 (owner-approved, Option 1 `prebuilt-upstream`):**
> added the `prebuilt-upstream` artifact linkage class (only valid with
> `mode = "prebuilt"`, `glibc_min` required), the optional artifact
> `companions` array (split upstream runtime archives, prebuilt-only) and
> made `provenance.sbom_sha256` optional (omitted or null) for
> `mode = "prebuilt"` while `recipe_sha256` stays required in both modes.
> Implements the owner-approved `ARCHITECTURE.md` §1/§4/§5/§6 amendment.
> No v1 snapshots had been published or consumed at amendment time; the
> schema, validator and fixtures were updated in the same change. See §4.2,
> §4.4, §5 and §12.
>
> The compatibility vocabulary in §4 is **frozen-identical** to
> `docs/contracts/recipe-schema.md` §8 (workstream 0A): the same field names,
> value domains and conditional rules apply to recipe `[compatibility]` /
> `[package]` fields and to signed index artifacts. Where this document and
> 0A's document describe the same field, they mean the same thing.

Related frozen docs: `ARCHITECTURE.md` §1 (prebuilt-first policy), §3 (local
state / `engineList.json`), §4 (recipes & build provenance), §5 (linkage
policy), §6 (registry, distribution and trust), §10 (repository layout), §11
(work split). Where `ARCHITECTURE.md` §6 only illustrates the signed payload
("Illustrative signed payload excerpt"), this document is the elaboration,
not a contradiction: the illustration itself states "The full schema also
carries compatibility constraints, tested architecture and feature support,
adapter contract version, provenance references and applicable GPU/glibc
fields."

## 1. Overview

A **channel snapshot** is the signed distribution unit of the registry: one
JSON document per channel (`stable`, `experimental`) listing the verified
engine artifacts available on that channel, published as

```text
<snapshot>.json           the snapshot document (§3, §4)
<snapshot>.json.minisig   detached Minisign (Ed25519) signature over the
                          exact raw snapshot bytes (§7)
```

Trust model (ARCHITECTURE.md §6): trusted Ed25519 public keys are embedded
in `llmmgr`; a detached Minisign signature over the exact bounded index bytes
is verified **before** any URL, digest or policy is used. "A checksum in an
unsigned index authenticates nothing." The signature is over the raw file
bytes — any re-encoding, re-formatting or re-ordering of the JSON invalidates
it.

**Prebuilt-first policy** (ARCHITECTURE.md §1/§4, 0A amendment): every
artifact declares `mode = "build" | "prebuilt"`. `mode = "prebuilt"` means
the artifact is a verified **upstream release asset** consumed directly — the
signed index `urls` point at the upstream release URL(s) (optional mirror
allowed) with pinned digests; nothing is recompiled or re-hosted by this
project. Official upstream Linux releases whose self-contained bundles run
against the host glibc/C/C++ runtime, the OS GPU driver interface and
upstream `.so` files confined to the immutable install directory are
verified under the **`prebuilt-upstream`** linkage class (owner-approved
Option 1 amendment, ARCHITECTURE.md §5). `mode = "build"` means the project
compiled the artifact from the pinned upstream source (only when upstream
ships no usable Linux binaries, or a `fully-static` build is explicitly
requested), hosted as project releases under the strict `fully-static` /
`driver-dependent` rules. Both modes pass the identical 0G verification
gates (ELF linkage, clean runtime, real inference) before the release job
signs them into a snapshot.

## 2. Repository layout

```text
registry/schema/v1/
  schema.json               JSON Schema Draft 2020-12 encoding (§3–§6)
  validate-registry.py      frozen v1 trust validator (stdlib-only CLI, §11)
  test_validate_registry.py unit tests against the fixtures
testdata/registry/
  test-signing.pub          TEST-ONLY trusted public key (fixtures)
  test-untrusted.pub        TEST-ONLY rotation-test public key (fixtures)
  README.md                 fixture provenance & regeneration notes
  valid/                    accepted snapshots, prior states + signatures
  invalid/                  rejected fixtures (one violation each)
docs/contracts/
  registry-schema.md        this document
```

## 3. Snapshot object (top level)

The snapshot document is a JSON object with **exactly** these keys — unknown
keys at every object level are rejected (§8 step 4):

| Key | Type | Rule |
| --- | --- | --- |
| `schema` | integer | REQUIRED. Must be exactly `1`. Booleans, floats (e.g. `1.0`) and unknown versions are rejected; unknown schema versions fail loudly everywhere. |
| `channel` | string | REQUIRED. `"stable"` \| `"experimental"`. `stable` is the validated default channel; `experimental` requires opt-in (ARCHITECTURE.md §6). |
| `snapshot` | integer | REQUIRED, `>= 1`. Monotonic per channel: strictly increasing across accepted snapshots for the same channel. Rollback and same-number-different-content are rejected against persisted channel history (§8 step 6, §9). |
| `published_at` | string | REQUIRED. RFC 3339 UTC timestamp, exactly `YYYY-MM-DDTHH:MM:SSZ` (real-calendar validated). |
| `expires` | string | REQUIRED. RFC 3339 UTC timestamp, strictly **after** `published_at`. An expired snapshot cannot authorize new installations (§8 step 5). |
| `revoked_sha256` | array of strings | REQUIRED (may be empty). Unique 64-character lowercase hex SHA-256 digests. Applies to **both** artifact `sha256` (archive/asset) and `executable_sha256` (binary). Unioned with persisted known revocations (§8 step 7). |
| `artifacts` | array of objects | REQUIRED (may be empty — e.g. a revocation-only refresh). Each entry is an artifact object (§4). Within one snapshot: duplicate `(name, variant, commit, recipe_revision)` tuples and duplicate `sha256` values are rejected. |

## 4. Artifact object

One artifact = one engine build or one verified prebuilt upstream release
asset. Exact key set (unknown keys rejected):

### 4.1 Identity

| Key | Type | Rule |
| --- | --- | --- |
| `name` | string | REQUIRED. Engine family identifier `^[A-Za-z0-9][A-Za-z0-9._-]*$` (e.g. `llama.cpp`). Identical domain to recipe schema v1 `name`. |
| `variant` | string | REQUIRED. Variant slug `^[a-z0-9][a-z0-9._-]*$` (e.g. `cpu-generic`, `cpu-avx2`, `cuda12`, `vulkan`). |
| `upstream_version` | string | REQUIRED. Upstream tag/release string (e.g. `b13449`); no whitespace. Kept for human traceability; identity is `commit`. |
| `commit` | string | REQUIRED. Full 40-character lowercase hex git commit SHA `^[0-9a-f]{40}$`. |
| `recipe_revision` | integer | REQUIRED, `>= 1`. The recipe's `revision` (recipe schema v1 §5.1). |
| `mode` | string | REQUIRED. `"build"` \| `"prebuilt"` — how the executable is produced (§1). Identical domain to recipe schema v1 `mode`. |
| `adapter` | string | REQUIRED. Adapter identifier `^[A-Za-z0-9][A-Za-z0-9._-]*$` (e.g. `llama-server`). |
| `adapter_version` | integer | REQUIRED, `>= 1`. Adapter contract version; `1` in v1. |
| `executable` | string | REQUIRED. Plain file name of the executable inside the package `^[A-Za-z0-9][A-Za-z0-9._+-]*$` (no path separators). Identical domain to recipe schema v1 `[package].executable`. |

### 4.2 Compatibility (frozen-identical to recipe schema v1 §8)

| Key | Type | Rule |
| --- | --- | --- |
| `os` | string | REQUIRED. `"linux"` \| `"darwin"` (owner-approved Darwin/Metal amendment). |
| `arch` | string | REQUIRED. `"x86_64"` \| `"aarch64"`. |
| `backend` | string | REQUIRED. `"cpu"` \| `"cuda"` \| `"vulkan"` \| `"metal"` \| `"sycl"` \| `"rocm"`. |
| `linkage` | string | Required. `fully-static`, `driver-dependent`, `prebuilt-upstream` or `managed-python`. The last two require `mode = "prebuilt"`. External binaries remain ineligible. |
| `cpu_features` | array of strings | REQUIRED (may be empty). Unique lowercase Linux `/proc/cpuinfo` flag names `^[a-z0-9]+(_[a-z0-9]+)*$` (e.g. `avx2`, `sse4_2`). Never inferred from variant labels. May be `[]` for upstream binaries that runtime-dispatch CPU backends. |
| `formats` | array of strings | REQUIRED, non-empty. Unique model format strings `^[a-z0-9][a-z0-9._+-]*$` (e.g. `["gguf"]`). |
| `glibc_min` | string | REQUIRED on `os == "linux"` **iff** `linkage` is `"driver-dependent"`, `"prebuilt-upstream"` or `"managed-python"`: minimum host glibc symbol version requirement `^[0-9]+\.[0-9]+$` (e.g. `"2.28"`, `"2.35"`, `"2.38"`). **MUST BE ABSENT/OMITTED** when `linkage == "fully-static"` or `os == "darwin"`. |
| `cuda` | object | REQUIRED **iff** `backend == "cuda"`; **MUST BE ABSENT** otherwise. Fields: `toolkit_version` (non-empty string), `min_driver_version` (non-empty string), `sm_targets` (non-empty array, entries `^[0-9]+[a-z]?$`, unique), `ptx_targets` (array, same pattern, may be empty, unique). |
| `vulkan` | object | REQUIRED **iff** `backend == "vulkan"`; **MUST BE ABSENT** otherwise. Fields: `min_api_version` (non-empty string, e.g. `"1.3.0"`), `loader_discovery` (`"volk"` \| `"linked"`). |
| `sycl` | object | Required for `sycl` on Linux x86_64 with `prebuilt-upstream` linkage or managed Intel XPU. Specify the oneAPI `runtime_version` and `loader_discovery = "linked"`. |
| `rocm` | object | Required only for `rocm` on Linux x86_64 with `driver-dependent`, `prebuilt-upstream` or `managed-python` linkage. Specify `runtime_version` and optionally `gfx_targets`, a nonempty array of distinct AMD processor names matching `^gfx[0-9a-f]+$`. |

### 4.3 Capability metadata

| Key | Type | Rule |
| --- | --- | --- |
| `supported_architectures` | array of strings \| null | OPTIONAL, nullable. **Omitted or explicit `null` = compatibility UNKNOWN** (no tested model architectures reported — the resolver must not assume compatibility). **Empty array `[]` = tested, no model architectures verified as supported** (negative evidence). Absent/null must never be conflated with empty. Entries (when present): unique lowercase model architecture slugs `^[a-z0-9][a-z0-9._-]*$` (GGUF `general.architecture` values, e.g. `llama`, `qwen2`). |
| `features` | array of strings | REQUIRED (may be empty). Unique lowercase capability feature slugs `^[a-z0-9][a-z0-9_-]*$` (e.g. `["chat", "completions", "embeddings"]`). An engine may advertise support at build time; enabling it is a runtime choice (ARCHITECTURE.md §4). |

### 4.4 Transport & verification

| Key | Type | Rule |
| --- | --- | --- |
| `archive_format` | string | REQUIRED. `"tar.zst"` \| `"tar.gz"` \| `"tar.xz"` \| `"tar"` \| `"zip"` \| `"raw"` \| `"python-lock"`. `"raw"` means the asset is the bare executable (no archive). |
| `executable_path` | string | REQUIRED. Safe relative path of the executable inside the archive: no leading `/`, no `..` components, no empty components, no trailing `/`, no whitespace/NUL, no backslashes. When `archive_format == "raw"`, it **MUST equal** `executable`. |
| `sha256` | string | REQUIRED. 64-character lowercase hex SHA-256 of the archive/asset (or of the raw executable when `archive_format == "raw"`). |
| `size` | integer | REQUIRED, `>= 1`. Archive/asset size in bytes. |
| `executable_sha256` | string | REQUIRED. 64-character lowercase hex SHA-256 of the executable binary. **Required here even though recipe schema v1 `[prebuilt].executable_sha256` is optional**: the index is published only after 0C/0G staging, when the digest is always known (recipe schema v1 §5.5). |
| `urls` | array of strings | REQUIRED, non-empty. Unique `https://` URLs without whitespace, serving **identical bytes** (mirrors allowed). `mode == "prebuilt"`: points directly at the verified **upstream release asset** URL(s) (optional mirror allowed) — no self-hosting. `mode == "build"`: **project-hosted** release archives/mirrors (ARCHITECTURE.md §6). |
| `companions` | array of objects | OPTIONAL, **only valid when `mode == "prebuilt"`** (owner-approved Option 1 amendment; default: absent). Split upstream runtime archives — e.g. `llama.cpp`'s `cudart-*.tar.gz` bundles — that `llmmgr` extracts into the **same immutable install directory** as the main asset. Each entry requires exactly `{ urls, sha256, size, archive_format }` (unknown keys rejected): `urls` non-empty array of unique `https://` URLs without whitespace serving identical bytes (optional mirror allowed); `sha256` 64-character lowercase hex digest; `size` integer `>= 1` (bytes); `archive_format` `"tar.gz"` \| `"tar.zst"` \| `"tar.xz"` \| `"tar"` \| `"zip"` (a companion is never `"raw"`). |
| `provenance` | object | REQUIRED. See §5. |

**Signed Python versions.** The `python-lock` format and `managed-python` linkage require each other. Only prebuilt `vllm` adapter version 1 with safetensors is eligible. The primary asset is a hash-locked requirements file of at most 4 MiB at an immutable manager Git revision. Its SHA-256 identifies the installation. The first line is `# llmmgr vllm <upstream_version> <variant> r<recipe_revision> <uv_sha256> <python_sha256> [<rocm_sdk_sha256>]`. Companions are distinct tar.gz archives in that order. Executable metadata identifies uv in the first companion. Inventory records the actual private interpreter, verified entry point and input digests. Reject offline imports without the wheel payload.

The project registry publishes `snapshot-managed.json` with all selected engines and `snapshot.json` for native readers. Each has a detached `.minisig`. Mixed releases reserve two increasing numbers with the full snapshot last. Managed-only releases retain the previous native snapshot. Default clients request the full snapshot first and retry the native path only on HTTP 404 for the document. A signature or validation failure is terminal. Custom registries keep the standard `snapshot.json` path.

## 5. `provenance` object

Provenance references required by ARCHITECTURE.md §4 (rebuildable releases)
and §6 ("publish the manifest, SBOM and provenance alongside the archive").
Exact key set; unknown keys rejected:

| Key | Type | Rule |
| --- | --- | --- |
| `recipe_sha256` | string | REQUIRED in **both** modes. 64-hex SHA-256 of the **canonical merged recipe JSON** produced by `recipes/schema/v1/validate-recipe.py` (recipe schema v1 §9) — its bytes are a stable identity for the merged recipe. |
| `flake_lock_sha256` | string | REQUIRED **iff** `mode == "build"` (Nix flake input digest, ARCHITECTURE.md §4 rebuildable releases). **MUST BE ABSENT** when `mode == "prebuilt"` (this project compiled nothing; there are no project build inputs). |
| `sbom_sha256` | string \| null | REQUIRED for `mode == "build"`: 64-hex SHA-256 of the published SPDX/CycloneDX SBOM for the artifact (ARCHITECTURE.md §6: generate and audit). OPTIONAL for `mode == "prebuilt"` (owner-approved Option 1 amendment): **omitted or explicit `null`** when the artifact is not re-hosted by this project — the verified upstream binary is consumed directly; a digest may still be recorded when an SBOM auditing the upstream binary is published. `null` is rejected for `mode == "build"`. |
| `attestation_url` | string | OPTIONAL in both modes. `https://` URL (no whitespace) of the SLSA-style build/release attestation linking inputs to output digests (ARCHITECTURE.md §4). |

## 6. What JSON Schema cannot express

`registry/schema/v1/schema.json` (Draft 2020-12) encodes every field-level
and conditional rule above **except** the following, which
`validate-registry.py` enforces as the authoritative implementation:

1. Duplicate JSON object keys (JSON parsers may silently accept them).
2. Strict integer typing: JSON Schema `type: "integer"` also matches `1.0`;
   the validator rejects floats and booleans for `schema`, `snapshot`,
   `recipe_revision`, `adapter_version` and `size`.
3. Cross-artifact uniqueness: duplicate `(name, variant, commit,
   recipe_revision)` and duplicate `sha256` within one snapshot.
4. `executable_path == executable` when `archive_format == "raw"` (a field
   equality JSON Schema cannot state).
5. Expiry, monotonicity/equivocation and revocation checks against
   persisted state (§8–§9).

## 7. Signature format & size bounds

- Detached **Minisign** signature (Ed25519), file `<snapshot>.json.minisig`,
  over the **exact raw snapshot bytes**. The signature covers the file as
  published; any re-encoding invalidates it.
- Size bounds, enforced **before reading unbounded data** (§8 step 1):
  - snapshot: **<= 4 MiB (`4194304` bytes)**;
  - signature file: **<= 4 KiB (`4096` bytes)**.
- Verification is performed with the `minisign` binary from the Nix flake
  (`minisign -V -p <pubkey> -m <snapshot> -x <signature>`), invoked with an
  explicit argv list — never through a shell.

## 8. Trust & verification sequence (exact order)

Aligned with `engineList.json` in ARCHITECTURE.md §3/§6 ("Trust and
installation sequence"). The validator implements this order exactly; any
step failing aborts with its error code.

1. **Size bounds.** Enforce `<= 4 MiB` on the snapshot and `<= 4 KiB` on the
   signature file **before** reading unbounded data (`SIZE_EXCEEDED`). A
   missing signature file is `SIG_MISSING`.
2. **Signature verification.** Verify the detached Minisign signature over
   the exact raw snapshot bytes against **one of** the trusted Ed25519 public
   keys embedded in `llmmgr` (or passed via `--pubkey`), **before** parsing
   the JSON or inspecting any URL/digest. Multiple trusted keys are tried in
   order (overlapping key rotation, §10); any single success authorizes.
   Failure with all keys: `SIG_INVALID`.
3. **Strict JSON parse.** Reject duplicate object keys, non-finite numbers,
   non-UTF-8 and malformed JSON (`SCHEMA_INVALID`). Parse into the snapshot
   document; reject unknown fields, wrong types, `schema != 1` (booleans,
   floats and unknown versions included), and invalid `channel`
   (`SCHEMA_INVALID`). If `--channel` was specified and the snapshot channel
   differs: `CHANNEL_MISMATCH`.
4. **Schema & cross-field validation.** All §3–§6 rules, including
   cross-artifact uniqueness (§6 item 3) and the `raw` executable-path rule.
   All collectable violations are reported in one run (`SCHEMA_INVALID`).
5. **Expiry.** Enforce `now < expires` for **authorizing new installations**
   (`EXPIRED`). Offline behavior: an expired index cannot authorize new
   installations, but previously verified local engines remain usable
   **offline subject to known revocations**, with stale status exposed
   (ARCHITECTURE.md §6 step 3). That offline policy is the manager's
   (1G/1H) responsibility; this contract only fixes the authorization rule.
6. **Monotonicity & equivocation.** Against the persisted channel history
   (§9): reject rollback (`snapshot < last_snapshot`, `ROLLBACK`); if
   `snapshot == last_snapshot`, require **identical raw bytes** — the
   snapshot's SHA-256 must equal the persisted `last_sha256`, otherwise
   reject equivocation (`EQUIVOCATION`). Re-validating the exact same
   accepted snapshot (same number, same bytes) is accepted (idempotent).
7. **Revocations.** Union the persisted `known_revoked_sha256` for the
   channel with the snapshot's `revoked_sha256`. Filter **any** artifact
   whose `sha256`, `executable_sha256`, **or** any `companions[].sha256` is
   revoked, before selection, installation, rollback and launch — **including
   pinned installs** (ARCHITECTURE.md §6 step 3). Known revocations are
   preserved across refresh failures: a failed refresh never drops them, and
   they keep applying to later snapshots and to already-listed artifacts.
8. **Bootstrap.** An embedded signed index inside `llmmgr` is for **first
   bootstrap only**, subject to the same checks; it must **never** bypass
   expiry or downgrade a known registry (§10).

Error output contract: one `error: [<CODE>] <message>` line per violation on
stderr; stdout stays empty on failure. Codes: `USAGE`, `IO_ERROR`,
`SIG_MISSING`, `SIG_INVALID`, `SIZE_EXCEEDED`, `SCHEMA_INVALID`,
`CHANNEL_MISMATCH`, `EXPIRED`, `ROLLBACK`, `EQUIVOCATION`, `STATE_INVALID`.

## 9. Persisted channel history (prior state)

ARCHITECTURE.md §3/§6: the manager persists registry channel history in
`engineList.json` ("verified registry engines, high-water marks,
revocations"), **outside** the disposable index cache
(`~/.cache/llm-manager/indexes/`). The full `engineList.json` store schema
is owned by workstream 1A; 0B freezes only the per-channel history fields
the trust sequence requires:

| Field | Type | Rule |
| --- | --- | --- |
| `last_snapshot` | integer | `>= 1`. High-water mark of the last accepted snapshot number for the channel. |
| `last_sha256` | string | 64-hex SHA-256 of the **exact raw bytes** of the last accepted snapshot. |
| `known_revoked_sha256` | array of strings | Unique 64-hex digests revoked as of the last accepted state; preserved across refresh failures. |

The validator's `--state` input is a minimal document carrying exactly this
per-channel history:

```json
{
  "schema": 1,
  "channels": {
    "stable": {
      "last_snapshot": 1,
      "last_sha256": "<64-hex of accepted snapshot raw bytes>",
      "known_revoked_sha256": []
    }
  }
}
```

Rules: `schema` must be exactly the integer `1`; `channels` keys are channel
names; unknown keys are rejected; a channel absent from the state has no
history yet (the next accepted snapshot for it starts the high-water mark).
A malformed state document is `STATE_INVALID`; an unreadable state file is
`IO_ERROR`. Accepted snapshots are recorded **atomically** (ARCHITECTURE.md
§6 step 2: "Record accepted snapshot digest, version and revocations
atomically") — the atomic write/lock mechanics belong to 1A's store
contract; the validator's `next_state` summary output (§11) is what a
consumer persists.

## 10. Key rotation & bootstrap

Key rotation (ARCHITECTURE.md §6): rotate keys by **distributing the next
trusted public key in a manager release before switching signers**, allowing
overlapping signatures, then **retiring the old key**. Concretely:

1. Generate the new keypair; the release custodian keeps the new signing
   key in the isolated signing workflow (build jobs have no signing keys).
2. Ship the new public key embedded in a new `llmmgr` release, **alongside
   the old one** (overlapping trusted set). Both keys verify during the
   overlap window.
3. Switch the signing workflow to the new signing key. New snapshots are
   signed with the new key; older snapshots remain verifiable via the old
   key still in the trusted set.
4. Retire the old key: a later `llmmgr` release drops it from the embedded
   trusted set once no accepted snapshot needs re-verification with it.

**Compromise recovery:** an emergency compromise requires a **trusted
manager update** (new embedded trusted key set, old keys dropped) and
**reissued metadata** — new snapshots signed with the new key, revoking the
compromised digests as needed (ARCHITECTURE.md §6). Consider TUF if
delegated publishers or more complex recovery become necessary (open
question, ARCHITECTURE.md §12).

**Bootstrap rule:** an embedded signed index in `llmmgr` is for **first
bootstrap only** (a fresh install with no persisted history). It is subject
to the same signature, schema, expiry and revocation checks; it must never
bypass expiry, and it must never downgrade or contradict a known registry
(persisted state always wins: a bootstrap index older than or equivocal to
persisted history is rejected by §8 step 6).

## 11. Validator CLI contract

```text
validate-registry.py --index <snapshot.json> --sig <snapshot.json.minisig> \
    --pubkey <trusted.pub> [--pubkey <rotation.pub> ...] \
    [--channel stable|experimental] [--state <prior-state.json>] \
    [--now <RFC3339 UTC>]
```

- `--pubkey` is repeatable (overlapping key rotation, §10); at least one is
  required. Any single key verifying the signature authorizes.
- `--channel` optionally pins the expected channel (`CHANNEL_MISMATCH`
  otherwise). Without it, either channel is accepted.
- `--state` supplies the persisted channel history (§9). Without it, no
  monotonicity/equivocation/known-revocation checks apply (first-contact
  verification).
- `--now` overrides the current time (RFC 3339 UTC) for deterministic
  testing; defaults to the real clock.
- Exit codes: `0` success, `1` any failure (usage, I/O, trust, schema).
- Stdlib-only Python 3.11+; shells out to `minisign` via `subprocess.run`
  with an explicit argv list (never `shell=True`); performs no network I/O
  and writes no files.

**On success**, the canonical verified summary JSON is printed to stdout
(UTF-8, keys sorted lexicographically, 2-space indent, LF newlines, exactly
one trailing newline; stdout contains nothing else):

| Key | Meaning |
| --- | --- |
| `schema`, `channel`, `snapshot`, `published_at`, `expires` | echoed snapshot envelope fields. |
| `snapshot_sha256` | SHA-256 of the exact raw snapshot bytes (the digest to persist as `last_sha256`). |
| `artifact_count` | total artifacts in the snapshot. |
| `active_artifact_count` | artifacts remaining after revocation filtering. |
| `revoked_artifacts` | filtered artifacts: `{ name, variant, sha256, executable_sha256 }`. |
| `merged_revoked_sha256` | sorted union of persisted `known_revoked_sha256` and the snapshot's `revoked_sha256`. |
| `next_state` | the channel-history record to persist atomically after acceptance: `{ channel, last_snapshot, last_sha256, known_revoked_sha256 }`. |

**On failure**, one `error: [<CODE>] <message>` line per violation on stderr
(§8); stdout stays empty.

## 12. Versioning rules

- `schema` is frozen at `1`. Any field-level change (new field, changed
  domain, new rejection rule) requires a schema version bump (`schema = 2`)
  with a migration plan, owner approval, and new fixtures. Unknown schema
  versions fail loudly everywhere (snapshots, state documents).
  **Documented exception:** the `prebuilt-upstream` linkage class, the
  artifact `companions` array and the optional `provenance.sbom_sha256` for
  `mode = "prebuilt"` were added within v1 on 2026-12-18 under explicit
  owner approval (Option 1 amendment, implementing the approved
  `ARCHITECTURE.md` §1/§4/§5/§6 amendment; see the header note). No v1
  snapshots had been published or consumed at that time, the schema,
  validator and fixtures were updated in the same change, and no migration
  is possible or needed.
- `snapshot` numbers are per-channel and monotonic; they are data, not
  schema versions. A new snapshot need not imply a new engine
  (ARCHITECTURE.md §6): re-publishing an unchanged artifact in a new
  snapshot is legal (see `testdata/registry/valid/stable-snapshot-2.json`,
  which re-lists the unchanged `cuda12` and prebuilt artifacts).
- Fixtures are part of the contract: every rule above has at least one
  fixture under `testdata/registry/` (valid → accepted with expected
  summary semantics; invalid → rejected with the specific error code).
  Contract changes must update fixtures in the same change.
- Fixtures are signed with **ephemeral TEST-ONLY keys**
  (`testdata/registry/test-signing.pub`, `testdata/registry/test-untrusted.pub`);
  no private key is committed anywhere. Production signing uses the
  isolated release signing workflow (0H/0I), never these test keys.

## 13. v1 scope decisions flagged for manager review

These are contract interpretations made by 0B that a future agent or the
manager may want to confirm (none contradicts the frozen docs):

1. `executable_sha256` is **required** in index artifacts even though
   recipe schema v1 `[prebuilt].executable_sha256` is optional: the index is
   published post-staging, when the digest is always known (§4.4).
2. `provenance.flake_lock_sha256` is required for `mode == "build"` and
   forbidden for `mode == "prebuilt"`; `sbom_sha256` is required for
   `mode == "build"` and optional (omitted or explicit null) for
   `mode == "prebuilt"` (owner-approved Option 1 amendment);
   `attestation_url` is optional in both (§5).
3. `features` is required (may be empty); `supported_architectures` is
   optional/nullable with the absent/null-vs-empty distinction of §4.3.
4. An empty `artifacts` array is legal (revocation-only refresh), §3.
5. The `--state` document is the minimal per-channel history projection of
   `engineList.json`; the full store schema (including installed engines,
   pins and leases) is 1A's contract. 1A must embed the §9 fields verbatim
   so 1G/1H can persist `next_state` atomically.
6. The validator does not fetch URLs, verify archive digests, or check ELF
   linkage — those are installer-side (1H) and gate-side (0G) obligations;
   the trust sequence here stops at authorizing the snapshot (§8).
7. `--now` exists for deterministic tests; production callers omit it.
