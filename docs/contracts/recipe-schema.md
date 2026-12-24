# Recipe Schema v1 — frozen contract

> **Status: FROZEN (v1).** Producer: workstream 0A. Consumers: 0B (index
> schema mapping), 0C (build harness), 0D/0E (recipe authors), 0G (package
> gates), 0H (release automation), 1A (`knownRecipes` store). This document
> and `recipes/schema/v1/validate-recipe.py` are the authoritative, mutually
> consistent definition of the contract. Changes require an explicit schema
> version bump and owner approval — see §12.
>
> **Amendment 2026-12-17 (owner-approved, workstream 0A-amendment):** added
> the required top-level `mode = "prebuilt" | "build"` key within schema v1,
> implementing the prebuilt-first policy in `ARCHITECTURE.md` §1/§4/§6. No v1
> recipes had been published or consumed at amendment time; every fixture was
> updated in the same change. See §5.1, §5.5 and §12.
>
> **Amendment 2026-12-18 (owner-approved, Option 1 `prebuilt-upstream`):**
> added the `prebuilt-upstream` linkage class (valid only with
> `mode = "prebuilt"`, `glibc_min` required), the optional
> `[prebuilt].companions` array (split upstream runtime archives extracted
> into the same immutable install directory) and the optional
> `[package].upstream_license` reference (a `mode = "prebuilt"` recipe may
> then omit in-archive `license_files` — `llmmgr` downloads directly from
> upstream rather than redistributing). Implements the owner-approved
> `ARCHITECTURE.md` §1/§4/§5/§6 amendment. No v1 recipes had been published
> or consumed at amendment time; all fixtures and the validator were updated
> in the same change. See §5.3, §5.4, §5.5, §8 and §12.

Related frozen docs: `ARCHITECTURE.md` §4 (recipes & build provenance), §5
(linkage policy), §10 (repository layout), §11 (work split). Where this
document gives concrete field-level rules that `ARCHITECTURE.md` §4 only
illustrates ("the short example is not a complete flag list"), this document
is the elaboration, not a contradiction.

## 1. Overview: the split model

A recipe is **two TOML documents** that merge into one schema-versioned
document:

1. `recipes/<engine>/source.toml` — **shared source identity**: `schema`,
   `name`, and the `[source]` table (repository, pinned commit, upstream
   version, submodule pins, dependency pins). Shared by every variant of the
   engine because all variants build the same immutable upstream tree.
2. `recipes/<engine>/<variant>.toml` — **per-variant definition**:
   `revision`, `variant`, `mode`, `patches`, `[build]` **or** `[prebuilt]`,
   `[compatibility]`, `[package]`. One file per variant; the file name
   **is** the variant slug (`cpu-generic`, `cpu-avx2`, `cuda12`, `vulkan`,
   ...). `mode` selects how the executable is produced: `"build"` compiles
   from the pinned upstream source (`[build]`), `"prebuilt"` verifies and
   consumes a pinned upstream release asset directly (`[prebuilt]`) — the
   owner-approved prebuilt-first policy (ARCHITECTURE.md §1/§4).

The merged document is what the build harness, the registry pipeline and the
`knownRecipes` store consume. The merge is mechanical and conflict-free by
construction: the two files own **disjoint top-level key sets** (§3). Any
attempt to place a source-owned key in a variant file (or vice versa) is an
unknown-key error.

**Validation precedes every network fetch.** The merged document must pass
`recipes/schema/v1/validate-recipe.py` (exit 0) before the build harness (0C)
clones the pinned repository, pulls a container image, or fetches anything
else. The validator is pure and offline: it performs no network I/O, no
filesystem writes, and never executes anything from the recipe.

## 2. Repository layout

```text
recipes/<engine>/
  source.toml          shared source identity + dependency pins
  <variant>.toml       one file per variant; file name == variant slug
  patches/             ordered, documented upstream deltas (optional)
recipes/schema/v1/
  validate-recipe.py   frozen v1 validator (stdlib-only CLI)
  test_validate_recipe.py
testdata/recipes/
  valid/               accepted fixtures + expected merged JSON
  invalid/             rejected fixtures (one violation each)
docs/contracts/
  recipe-schema.md     this document
```

Source checkouts, generated trees and upstream histories are never vendored
(ARCHITECTURE.md §4).

## 3. Merge rules (exact)

1. Parse both files as TOML. A parse error in either file fails validation.
2. **Allowed top-level keys in `source.toml`:** `schema`, `name`, `source`.
   **Allowed top-level keys in a variant file:** `revision`, `variant`,
   `mode`, `patches`, `build`, `prebuilt`, `compatibility`, `package`. Any
   other key in either file is an error (`unknown key '<key>'`), including
   keys that belong to the other document.
3. The merged document is exactly:

   ```json
   {
     "schema": 1,
     "name": "<engine>",
     "revision": 1,
     "variant": "<variant>",
     "mode": "build",
     "source": { ... },
     "patches": [ ... ],
     "build": { ... },
     "prebuilt": null,
     "compatibility": { ... },
     "package": { ... }
   }
   ```

   `mode` is `"build"` or `"prebuilt"`. `"build"` and `"prebuilt"` are
   **always both present**: exactly one is non-null, selected by `mode`
   (`"build"` non-null / `"prebuilt"` null, and vice versa), so the merged
   shape is mode-independent for consumers.
4. Normalization: `source.submodules` and `source.dep` default to `[]` when
   omitted; `patches` defaults to `[]` when omitted. The merged document
   always contains all of `source`, `patches`, `build`, `prebuilt`,
   `compatibility`, `package` plus the scalars `schema`, `name`, `revision`,
   `variant`, `mode`.
5. No conflict resolution exists: the key sets are disjoint, so a "merge
   conflict" can only manifest as an unknown-key error.
6. On success the validator prints the **canonical merged JSON** (§9); on any
   failure it prints `error: ...` lines to stderr and exits 1. All
   collectable errors are reported in one run.

## 4. `source.toml` reference

```toml
schema = 1
name = "llama.cpp"

[source]
repo = "https://github.com/ggml-org/llama.cpp.git"
commit = "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e"
upstream_version = "b13449"
submodules = []
dep = []
```

| Key | Type | Rule |
| --- | --- | --- |
| `schema` | integer | REQUIRED. Must be exactly `1`. Booleans and non-integers are rejected; unknown versions fail loudly. |
| `name` | string | REQUIRED. Engine family identifier: `^[A-Za-z0-9][A-Za-z0-9._-]*$` (e.g. `llama.cpp`). Used in registry keys and install paths. |
| `source.repo` | string | REQUIRED. `https://` git URL, no whitespace. |
| `source.commit` | string | REQUIRED. Full 40-character lowercase hex git commit SHA (`^[0-9a-f]{40}$`). A full commit is pinned even when tracking a release tag (ARCHITECTURE.md §4). |
| `source.upstream_version` | string | REQUIRED. Upstream tag/release string (e.g. `b13449`); no whitespace. Kept for human traceability; identity is `commit`. |
| `source.submodules` | array of tables | OPTIONAL (default `[]`). Each entry: `{ path, commit }` — relative path (no traversal) + full 40-hex commit SHA. Duplicate `path` values are rejected. |
| `source.dep` | array of tables | OPTIONAL (default `[]`). Additional immutable dependency pins: `{ name, url, sha256 }` — unique non-whitespace name, `https://` URL, 64-hex lowercase digest. |

Unknown keys in `source.toml` (top level or inside `[source]`, submodule or
dep entries) are rejected.

## 5. Variant file reference

```toml
revision = 1
variant = "cpu-generic"
mode = "build"
patches = []

[build]
driver = "cmake"
toolchain = "nix:pkgsStatic"
args = ["-DBUILD_SHARED_LIBS=OFF", "-DGGML_NATIVE=OFF", "..."]
targets = ["llama-server"]

[compatibility]
os = "linux"
arch = "x86_64"
backend = "cpu"
cpu_features = []
linkage = "fully-static"
formats = ["gguf"]

[package]
executable = "llama-server"
adapter = "llama-server"
adapter_version = 1
license_files = ["LICENSE", "licenses/LICENSE-jsonhpp", "licenses/LICENSE-shaderc"]
```

### 5.1 Scalars

| Key | Type | Rule |
| --- | --- | --- |
| `revision` | integer | REQUIRED. Recipe revision, `>= 1`. Bumped whenever the recipe changes in any way that affects the artifact (see §12). |
| `variant` | string | REQUIRED. Lowercase slug `^[a-z0-9][a-z0-9._-]*$`. **Must equal the file name stem** (`recipes/<engine>/<variant>.toml`). |
| `mode` | string | REQUIRED. `"build"` or `"prebuilt"` — how the executable is produced (ARCHITECTURE.md §1/§4 prebuilt-first policy). `"build"`: `[build]` REQUIRED, `[prebuilt]` MUST BE ABSENT, `patches` allowed (default `[]`). `"prebuilt"`: `[prebuilt]` REQUIRED (§5.5), `[build]` MUST BE ABSENT, `patches` MUST BE ABSENT or `[]`. Any other value is rejected. |
| `patches` | array of tables | OPTIONAL (default `[]`). Ordered patch entries, see §7. |

### 5.2 `[build]` (mode = "build")

REQUIRED when `mode == "build"` (rules below unchanged) and **MUST BE
ABSENT** when `mode == "prebuilt"` (a prebuilt upstream asset is verified,
not compiled).

| Key | Type | Rule |
| --- | --- | --- |
| `driver` | string | REQUIRED. `"cmake"` or `"cargo"`. |
| `toolchain` | string | REQUIRED iff `linkage == "fully-static"`; must be exactly `"nix:pkgsStatic"`. **MUST NOT** be present when `linkage == "driver-dependent"`. |
| `image` | string | REQUIRED iff `linkage == "driver-dependent"`; must be digest-pinned: `<ref>@sha256:<64-hex>` (no whitespace). **MUST NOT** be present when `linkage == "fully-static"`. |
| `args` | array of strings | REQUIRED (may be empty). Additional driver arguments, passed as individual argv entries (never through a shell). See the prohibitions below. |
| `targets` | array of strings | REQUIRED, non-empty. Build targets to produce (e.g. `["llama-server"]`). |

**`args` prohibitions (published recipes).** The validator rejects any
recipe whose `args` contain:

- `-march=native` (substring match — it is rejected even when smuggled
  inside a compound flag such as `-DCMAKE_C_FLAGS=-march=native`);
- `GGML_NATIVE` set to any truthy value: `GGML_NATIVE=ON`, `=true`, `=1`
  (case-insensitive; CMake truthy spellings `YES`/`Y` are also rejected).

Host-native code generation must never leak into published artifacts
(ARCHITECTURE.md §4–§5). The build harness (0C) additionally audits the
effective compile commands, but the recipe-level rejection is a hard schema
rule.

### 5.3 `[compatibility]`

Required fields (exact vocabulary — see §8 for the cross-workstream list):

| Key | Type | Rule |
| --- | --- | --- |
| `os` | string | REQUIRED. `"linux"` or `"darwin"` (owner-approved Darwin/Metal amendment, ARCHITECTURE.md). |
| `arch` | string | REQUIRED. `"x86_64"` or `"aarch64"`. |
| `backend` | string | REQUIRED. `"cpu"`, `"cuda"`, `"vulkan"`, `"metal"`, `"sycl"`, `"rocm"` (or legacy `"hip"` for `managed-python`). |
| `cpu_features` | array of strings | REQUIRED (may be empty). Lowercase Linux `/proc/cpuinfo` flag names (`^[a-z0-9]+(_[a-z0-9]+)*$`, e.g. `avx2`, `f16c`, `sse4_2`). No duplicates. Never inferred from variant labels. |
| `linkage` | string | REQUIRED. `"fully-static"`, `"driver-dependent"`, `"prebuilt-upstream"` or `"managed-python"`. `"prebuilt-upstream"` (owner-approved Option 1 amendment, ARCHITECTURE.md §5) and `"managed-python"` (direct or signed under ARCHITECTURE.md §6) are **only valid when `mode == "prebuilt"`**; a `mode == "build"` recipe must declare `"fully-static"` or `"driver-dependent"`. `"external"` is **rejected** in v1 recipes: external binaries are an import-side classification and cannot be relabeled as official packages (ARCHITECTURE.md §5). |
| `formats` | array of strings | REQUIRED, non-empty. Model format strings (e.g. `["gguf"]`), `^[a-z0-9][a-z0-9._+-]*$`. |
| `glibc_min` | string | REQUIRED on `os == "linux"` **iff** `linkage` is `"driver-dependent"`, `"prebuilt-upstream"` or `"managed-python"`: the minimum host glibc symbol version requirement, `^[0-9]+\.[0-9]+$` (e.g. `"2.28"`, `"2.35"`, `"2.38"`). **MUST BE ABSENT** when `linkage == "fully-static"` or `os == "darwin"`. |
| `cuda` | table | REQUIRED **iff** `backend == "cuda"`; **MUST BE ABSENT** otherwise. Fields: `toolkit_version` (non-empty string), `min_driver_version` (non-empty string), `sm_targets` (non-empty array, entries `^[0-9]+[a-z]?$` e.g. `"75"`, `"90"`, `"120a"`, no duplicates), `ptx_targets` (array, same pattern, may be empty). |
| `vulkan` | table | REQUIRED **iff** `backend == "vulkan"`; **MUST BE ABSENT** otherwise. Fields: `min_api_version` (non-empty string, e.g. `"1.3.0"`), `loader_discovery` (`"volk"` or `"linked"`). |
| `sycl` | table | Required for `sycl` on Linux x86_64 with `prebuilt-upstream` linkage or managed Intel XPU. Specify the oneAPI `runtime_version` and `loader_discovery = "linked"`. |
| `rocm` | table | Required only for `rocm` on Linux x86_64 with `driver-dependent`, `prebuilt-upstream` or `managed-python` linkage. Specify `runtime_version` and optionally `gfx_targets`, a nonempty array of distinct AMD processor names matching `^gfx[0-9a-f]+$`. |

Unknown compatibility keys are rejected. The CLI accepts `hip` as a selection alias for native `rocm`. Managed Python records keep their existing `gpu_targets` representation.

### 5.4 `[package]`

| Key | Type | Rule |
| --- | --- | --- |
| `executable` | string | REQUIRED. Plain file name of the executable inside the package (`^[A-Za-z0-9][A-Za-z0-9._+-]*$`; no path separators, no traversal). |
| `adapter` | string | REQUIRED. Adapter identifier (`^[A-Za-z0-9][A-Za-z0-9._-]*$`, e.g. `llama-server`). |
| `adapter_version` | integer | REQUIRED, `>= 1`. Adapter contract version (`1` in v1). |
| `license_files` | array of strings | REQUIRED, non-empty when `mode == "build"`. When `mode == "prebuilt"` it MAY be omitted or empty **iff** `upstream_license` is set (owner-approved Option 1 amendment: `llmmgr` downloads the verified binary directly from upstream rather than redistributing license texts); otherwise at least one of `license_files` / `upstream_license` must carry the license record. Relative paths (inside the pinned upstream tree) of the license texts to bundle. No absolute paths, no `..` traversal, no backslashes, no empty components. **Basenames must be unique** — the staged `licenses/` directory cannot hold two files with one name. Existence and content are verified by the build harness (0C) at staging time, not by the schema validator. |
| `upstream_license` | string | OPTIONAL. Only valid when `mode == "prebuilt"`. SPDX expression (e.g. `"MIT"`) or `https://` URL of the upstream license. **MUST NOT** be present when `mode == "build"` (the pinned tree's license texts are bundled via `license_files`). |

### 5.5 `[prebuilt]` (mode = "prebuilt")

REQUIRED when `mode == "prebuilt"` and **MUST BE ABSENT** when
`mode == "build"`. Pins the exact upstream release asset that the manager
verifies and consumes directly instead of recompiling (ARCHITECTURE.md §1/§4
prebuilt-first policy). `[build]` MUST BE ABSENT and `patches` MUST BE
ABSENT or `[]` in this mode — a prebuilt binary cannot be patched.

| Key | Type | Rule |
| --- | --- | --- |
| `urls` | array of strings | REQUIRED, non-empty. `https://` URLs of the upstream release asset(s) serving identical bytes (optional mirror allowed). No whitespace, no duplicates. |
| `sha256` | string | REQUIRED. 64-character lowercase hex SHA-256 of the downloaded upstream asset (archive, or the raw ELF when `archive_format == "raw"`). |
| `archive_format` | string | REQUIRED. `"tar.gz"` \| `"tar.zst"` \| `"tar.xz"` \| `"tar"` \| `"zip"` \| `"raw"`. |
| `executable_path` | string | REQUIRED. Safe relative path (no leading `/`, no `..`, no NUL/whitespace, no empty components) to the executable inside the archive. When `archive_format == "raw"`, it MUST equal `[package].executable`. |
| `executable_sha256` | string | OPTIONAL. 64-character lowercase hex SHA-256 of the executable. **Present** = the digest is pinned ahead of verification; **absent** = the digest is computed and recorded during 0C/0G staging (it then appears in the staged `meta.json` / release manifest). There is no null form in TOML: omit the key. |
| `companions` | array of tables | OPTIONAL (default `[]` in the canonical merged JSON; owner-approved Option 1 amendment). Split upstream runtime archives — e.g. `llama.cpp`'s `cudart-*.tar.gz` bundles — that `llmmgr` extracts into the **same immutable install directory** as the main asset. Each entry requires exactly `{ urls, sha256, archive_format }` (unknown keys rejected): `urls` non-empty array of unique `https://` URLs without whitespace serving identical bytes (optional mirror allowed); `sha256` 64-character lowercase hex digest; `archive_format` `"tar.gz"` \| `"tar.zst"` \| `"tar.xz"` \| `"tar"` \| `"zip"` (a companion is never `"raw"`). |

Unknown keys in `[prebuilt]` are rejected.

**Verification semantics.** The harness (0C) downloads the asset and 0G
verifies the **exact same ELF** through the identical gates as a
`mode = "build"` artifact: `readelf -d` / `readelf -l` linkage checks
against the per-backend allowlist for the declared `linkage` class,
clean-runtime library-load inspection, and real inference with the intended
backend (ARCHITECTURE.md §5). If compliant, the signed 0B index points
directly at the verified upstream release URL(s) (optional mirror allowed)
with the pinned digests — no self-compilation or re-hosting (§6). Both
modes produce the same staged output layout and `meta.json` provenance
contract (§10).

## 6. Build rules per linkage class

These rules apply to `mode = "build"` recipes (the `[build]` table is absent
in `mode = "prebuilt"` recipes, whose ELF outcome is verified by the same 0G
gates — §5.5):

| Class | `[build]` requirements | ELF outcome (verified by 0G) |
| --- | --- | --- |
| `fully-static` | `toolchain = "nix:pkgsStatic"` required; `image` forbidden; `glibc_min` forbidden | Zero `DT_NEEDED`, no `PT_INTERP` (musl static). |
| `driver-dependent` | `image = "<ref>@sha256:<64-hex>"` required (pinned container); `toolchain` forbidden; `glibc_min` required | Standard `/lib64/ld-linux-x86-64.so.2` `PT_INTERP`, no `/nix/store` paths in `PT_INTERP`/`RPATH`/`RUNPATH`; host glibc + GPU driver interface only (ARCHITECTURE.md §5). |

`linkage = "external"` is not a recipe-built linkage and is rejected (§5.3).
`linkage = "prebuilt-upstream"` is not a recipe-built linkage either: it is
rejected when `mode == "build"` (§5.3) and only classifies verified official
upstream Linux release binaries consumed via `mode = "prebuilt"` (§5.5).
Official published artifacts are `fully-static`, `driver-dependent` or
(`mode = "prebuilt"` only) `prebuilt-upstream`. Self-built official packages
(`mode = "build"`) still follow the strict `fully-static` /
`driver-dependent` rules.

## 7. Patch contract (`[[patches]]`)

When `mode == "prebuilt"`, `patches` MUST BE ABSENT or `[]`: a prebuilt
upstream binary cannot be patched. Otherwise (and by default) an ordered
list of patch entries applied strictly in order against the pinned
tree, with **zero fuzz** (ARCHITECTURE.md §4). Every entry requires exactly
these fields (unknown keys rejected):

| Key | Type | Rule |
| --- | --- | --- |
| `file` | string | REQUIRED. Relative path to the patch file (resolved relative to the directory containing the variant recipe), no traversal. Duplicate `file` values within one recipe are rejected. |
| `sha256` | string | REQUIRED. 64-character lowercase hex digest of the patch file. |
| `purpose` | string | REQUIRED, non-empty. Why the patch exists. |
| `upstream_issue` | string | REQUIRED, non-empty. Upstream issue/PR reference or URL. |
| `removal_condition` | string | REQUIRED, non-empty. Concrete condition under which the patch must be removed (e.g. "upstream fix merged and present in tag X+"). |

The validator checks the schema only; the build harness (0C) must verify
file existence, digest and strict zero-fuzz application at build time, and
must fail on any mismatch. Prefer upstream fixes: a large permanent patch
stack amounts to maintaining a fork and requires reconsidering the engine
choice (ARCHITECTURE.md §4).

## 8. Shared compatibility vocabulary (frozen, identical across 0A/0B)

These field names and value domains are shared verbatim between the recipe
schema (this document) and the registry index schema (0B):

| Field | Type / domain |
| --- | --- |
| `name` | engine family string (e.g. `"llama.cpp"`) |
| `variant` | variant slug (e.g. `"cpu-generic"`, `"cpu-avx2"`, `"cuda12"`, `"vulkan"`) |
| `upstream_version` | upstream tag/release string (e.g. `"b13449"`) |
| `commit` | full 40-character lowercase hex git commit SHA |
| `recipe_revision` | positive integer (`>= 1`) — the recipe's `revision` |
| `os` | `"linux"` \| `"darwin"` (mandatory in v1) |
| `arch` | `"x86_64"` \| `"aarch64"` (mandatory in v1) |
| `backend` | `"cpu"` \| `"cuda"` \| `"vulkan"` \| `"metal"` \| `"sycl"` \| `"rocm"` |
| `linkage` | `"fully-static"` \| `"driver-dependent"` \| `"prebuilt-upstream"` \| `"managed-python"` \| `"external"` (only `"fully-static"`, `"driver-dependent"`, or — with `mode = "prebuilt"` only — `"prebuilt-upstream"` / `"managed-python"` for official published artifacts; `"external"` is rejected in recipes) |
| `cpu_features` | array of lowercase Linux `/proc/cpuinfo` flag names (e.g. `[]` for `cpu-generic`; `["avx2","fma","f16c","bmi2"]` for `cpu-avx2`). Never infer flags from variant labels. |
| `formats` | non-empty array of model format strings (e.g. `["gguf"]`) |
| `adapter` | adapter identifier string (e.g. `"llama-server"`) |
| `adapter_version` | positive integer (`1` in v1) |
| `executable` | executable filename inside package (e.g. `"llama-server"`) |
| `glibc_min` | string (e.g. `"2.28"` or `"2.35"`) — REQUIRED iff `os == "linux"` and `linkage` is `"driver-dependent"`, `"prebuilt-upstream"`, or `"managed-python"`; MUST BE OMITTED/ABSENT when `linkage == "fully-static"` or `os == "darwin"` |
| `cuda` | object REQUIRED iff `backend == "cuda"` (MUST BE ABSENT otherwise): `{ toolkit_version, min_driver_version, sm_targets: string[], ptx_targets: string[] }` |
| `vulkan` | object REQUIRED iff `backend == "vulkan"` (MUST BE ABSENT otherwise): `{ min_api_version, loader_discovery: "volk" \| "linked" }` |
| `sycl` | Required for `sycl` on Linux x86_64 with `prebuilt-upstream` linkage or managed Intel XPU. Specify the oneAPI `runtime_version` and `loader_discovery = "linked"`. |
| `rocm` | Required only for `rocm` on Linux x86_64 with `driver-dependent`, `prebuilt-upstream` or `managed-python` linkage. Specify `runtime_version` and optionally `gfx_targets`, a nonempty array of distinct AMD processor names matching `^gfx[0-9a-f]+$`. |

## 9. Validator CLI contract

```text
validate-recipe.py <variant.toml>
validate-recipe.py <source.toml> <variant.toml>
```

- With one argument the given path must be a variant recipe file; the
  sibling `source.toml` next to it is located automatically.
- Exit codes: `0` on success, `1` on any failure (usage, I/O, TOML parse
  error, validation error).
- On success: canonical merged JSON on stdout — UTF-8, keys sorted
  lexicographically, 2-space indent, LF newlines, exactly one trailing
  newline, no trailing whitespace. Stdout contains nothing else.
- On failure: one `error: <location>: <message>` line per violation on
  stderr; stdout stays empty. All collectable violations are reported in a
  single run.
- The validator is stdlib-only Python 3.11+ (`tomllib`), performs no network
  I/O, writes no files, and executes nothing from the recipe.

The build harness (0C) MUST run the validator to completion (exit 0) before
any network fetch. Downstream consumers (0B mapping, 1A `knownRecipes`)
consume the canonical merged JSON; because the encoding is canonical, its
bytes are a stable identity for the merged recipe.

## 10. Staged output contract (consumed by 0C / 0G / 0H)

After a successful verified build (`mode = "build"`) or verified prebuilt
staging (`mode = "prebuilt"`), the harness stages the artifact as:

```text
<staged-root>/
  <executable>              # [package].executable, e.g. llama-server
  licenses/                 # copies of every [package].license_files entry
                            # (basenames are unique by schema rule)
  meta.json                 # provenance record (below)
  manifest.unsigned.json    # unsigned release manifest (below)
```

`manifest.unsigned.json` is produced by the build worker and consumed by the
restricted release job (0H), which verifies gates and maps it into a signed
0B index entry. It carries exactly the shared compatibility vocabulary so
the mapping is mechanical:

```json
{
  "schema": 1,
  "name": "llama.cpp",
  "variant": "cpu-generic",
  "upstream_version": "b13449",
  "commit": "0e66caddc718cfabf35b7c04c4097a8cfa26eb4e",
  "recipe_revision": 1,
  "adapter": "llama-server",
  "adapter_version": 1,
  "executable": "llama-server",
  "os": "linux",
  "arch": "x86_64",
  "backend": "cpu",
  "linkage": "fully-static",
  "cpu_features": [],
  "formats": ["gguf"],
  "glibc_min": "…",
  "cuda": { "…": "…" },
  "vulkan": { "…": "…" },
  "executable_sha256": "<64-hex>",
  "executable_size": 123456,
  "license_files": ["LICENSE", "…"]
}
```

Rules: `glibc_min` appears iff `os == "linux"` and `linkage` is
`"driver-dependent"`, `"prebuilt-upstream"`, or `"managed-python"`; `cuda`
appears iff `backend == "cuda"`; `vulkan` appears iff `backend == "vulkan"`. Native `sycl` and `rocm` carry their matching backend block. `upstream_license` appears iff set
(only possible for `mode = "prebuilt"`, §5.4). The archive SHA-256 and URL
list are added later by 0H packaging; they are not part of the staged
manifest.

`meta.json` is the provenance record required by ARCHITECTURE.md §4
(rebuildable releases). It records, at minimum:

```json
{
  "schema": 1,
  "name": "…", "variant": "…", "recipe_revision": 1,
  "mode": "build",
  "upstream_version": "…", "commit": "…",
  "submodules": [], "dep": [],
  "patches": [ { "file": "…", "sha256": "…" } ],
  "driver": "cmake",
  "toolchain": "nix:pkgsStatic",
  "image": null,
  "args": [], "targets": [],
  "environment": {
    "flake_lock_digest": "<digest of flake.lock inputs>",
    "compiler": "…",
    "cmake_version": "…",
    "cuda_version": null,
    "container_digest": null,
    "source_date_epoch": 0
  },
  "outputs": [ { "path": "llama-server", "sha256": "<64-hex>", "size": 0 } ]
}
```

`toolchain` is non-null for `fully-static` builds; `image`/`container_digest`
are non-null for `driver-dependent` builds; `cuda_version` is non-null for
CUDA builds. `SOURCE_DATE_EPOCH` and path remapping are used where
supported. GitHub build attestations with SLSA-style provenance link these
inputs to the output digests (0H).

Both modes go through the identical 0G ELF + clean-runtime + inference gates
and produce the same staged output layout and `meta.json` contract. For
`mode = "prebuilt"`, `meta.json` records `"mode": "prebuilt"` plus the
upstream release asset provenance — `prebuilt.urls`, `prebuilt.sha256`
(archive digest), `prebuilt.archive_format`, `prebuilt.executable_path` and
`executable_sha256` (pinned or computed during staging) — while the build
fields (`driver`, `toolchain`, `image`, `args`, `targets`,
`environment`) are null/empty: nothing was compiled by this project.

## 11. Initial llama.cpp pin (frozen by 0A)

- Engine: `llama.cpp`
- Upstream: `https://github.com/ggml-org/llama.cpp.git`
- Tag: `b13449` (lightweight tag; tag SHA *is* the commit SHA)
- Commit: `0e66caddc718cfabf35b7c04c4097a8cfa26eb4e`
- Verified: 2026-12-18 via `nix develop --command git ls-remote --tags
  --sort=-v:refname https://github.com/ggml-org/llama.cpp.git` and the
  GitHub API (`/git/ref/tags/b13449`, `/commits/<sha>`).
- Submodules: `.gitmodules` is empty at this commit; `submodules = []`.
- Licenses bundled: `LICENSE` (MIT), `licenses/LICENSE-jsonhpp`,
  `licenses/LICENSE-shaderc`.
- Variants in v1 scope: `cpu-generic`, `cpu-avx2` (P0, ARCHITECTURE.md §5).
  `cuda12` (0E gate) and `vulkan` (P1) recipes are not yet frozen.
- Both shipped variants declare `mode = "build"`: upstream `llama.cpp`
  Linux releases currently ship 30+ shared `.so` files and no compliant
  static/self-contained executable, so the prebuilt-first policy (0A-
  amendment) resolves to a source build for this engine.

Note for the manager: upstream has also moved to semver release tags
(`v1.0.0` … `v1.2.0`, latest `v1.2.0` = `7b923e60af99239b876f33c192b736623ab573cf`)
alongside the `bXXXX` tags. This contract pins a `bXXXX` tag as specified;
a future re-pin may prefer the semver release tags. This is a note, not a
contract conflict.

## 12. Versioning and revision rules

- `schema` is frozen at `1`. Any field-level change (new field, changed
  domain, new rejection rule) requires a schema version bump (`schema = 2`)
  with a migration plan, owner approval, and new fixtures. Unknown schema
  versions fail loudly everywhere.
  **Documented exception:** the `mode = "prebuilt" | "build"` key was added
  within v1 on 2026-12-17 under explicit owner approval (workstream
  0A-amendment, implementing the approved `ARCHITECTURE.md` prebuilt-first
  amendment). No v1 recipes had been published or consumed at that time,
  all fixtures and the validator were updated in the same change, and no
  migration is possible or needed. This is the only field-level change made
  without a version bump.
  **Documented exception (2):** the `prebuilt-upstream` linkage class,
  `[prebuilt].companions` and `[package].upstream_license` were added within
  v1 on 2026-12-18 under explicit owner approval (Option 1 amendment,
  implementing the approved `ARCHITECTURE.md` §1/§4/§5/§6 amendment). No v1
  recipes had been published or consumed at that time; all fixtures, the
  validator and 0B's registry schema were updated in the same change, and no
  migration is possible or needed.
- `revision` (per variant, `>= 1`) is bumped whenever anything that affects
  the artifact changes: source pin, patches, build args, targets,
  toolchain/image identity, or any `[compatibility]`/`[package]` field.
  Rebuilding the same upstream commit with different flags requires a new
  recipe revision and artifact identity (ARCHITECTURE.md §4).
- Fixtures are part of the contract: every rule above has at least one
  fixture under `testdata/recipes/` (valid → accepted + expected JSON;
  invalid → rejected + specific error). Contract changes must update
  fixtures in the same change.

## 13. v1 scope decisions flagged for manager review

These are contract interpretations made by 0A that a future agent or the
manager may want to confirm (none contradicts the frozen docs):

1. `linkage = "external"` is rejected in recipes (§5.3, §6): recipes produce
   official artifacts, and ARCHITECTURE.md §5 restricts official published
   artifacts to `fully-static`/`driver-dependent` (self-built) or
   `prebuilt-upstream` (`mode = "prebuilt"` only, owner-approved Option 1
   amendment).
2. `cpu_features` and `formats` are required in every recipe (empty arrays
   allowed for `cpu_features`), so compatibility data is always explicit.
3. The variant file name must equal the variant slug (§5.1).
4. `license_files` basenames must be unique (§5.4) because the staged
   `licenses/` layout is flat.
5. Patch file existence/digest is not checked by the schema validator; it is
   a 0C build-time obligation (§7).
6. `args` may be an empty array; only the native-ISA prohibitions are
   enforced at schema level (§5.2).
 7. `mode` is required in every variant file; there is no default (§5.1).
    `mode = "prebuilt"` recipes pin `executable_sha256` only when the
    digest is known ahead of verification — omission means the digest is
    computed and recorded during 0C/0G staging (§5.5).
 8. With `archive_format = "raw"`, `prebuilt.executable_path` must equal
    `[package].executable` (§5.5); for archive formats it is the path of
    the executable inside the archive.
