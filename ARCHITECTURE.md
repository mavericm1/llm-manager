# llm-manager architecture

**Status:** Proposed design · **CLI:** `llmmgr` · **v1:** Linux x86_64

> Users choose what they want to run. The manager determines how to run it well, while keeping every important decision inspectable and overridable.

## 1. Purpose and boundaries

`llm-manager` is a package manager and runtime orchestrator for inference engines
and models. A user can run one model from a terminal or start a router and let
OpenAI-compatible clients select among configured models. Both paths use the
same model store, engine resolver and process supervisor.

The distinction from a server switcher such as llama-swap is the combination of
model acquisition, a common interface across engines, and distribution of
verified, prebuilt static engine packages. Users need no build toolchain to run
an official package. This repository owns the build recipes and release process;
upstream engine source stays upstream.

### Process boundary

- **Control plane:** one statically built Go binary (`CGO_ENABLED=0`), built via
  Nix (`buildGoModule`). It owns the CLI, configuration, the five JSON state
  stores, downloads, process lifecycle and HTTP routing.
- **Inference:** one compiled engine executable per resident workload. It serves
  HTTP on an ephemeral loopback port. No engine is linked into the manager,
  loaded via `dlopen`, or called through an FFI.
- **Build plane:** Nix is the authoritative, hermetic build, verification and
  tooling environment (`flake.nix` + `flake.lock`); Go, CMake, Ninja, the musl
  static toolchain, binutils, zstd, minisign and linters all come from Nix.
  CPU engine variants build hermetically via `pkgs.pkgsStatic`. GPU variants
  distinguish Nix-native local builds from distro-portable release artifacts
  produced with pinned container definitions orchestrated by Nix-managed
  tooling. A normal installation consumes signed metadata and packages, without
  executing recipes.

All build, test and verification tooling runs inside the Nix flake
(`flake.nix`, `flake.lock`, `nix/`); `AGENTGUIDE.md` is the mandatory entry
point for contributors and subagents.

An engine crash fails its requests without taking down the router. Process exit
lets the OS and driver reclaim RAM and VRAM, including allocations the engine
cannot release reliably in-process. Engines can use conflicting toolchains and
upgrade independently. A subprocess provides fault isolation, not a security
sandbox: it normally runs with the user's privileges.

### Two paths through the system

1. `run`: resolve a reference, materialize its file set if missing, select and
   ensure an engine, start it, wait for readiness, then print its local endpoint
   and supervise it in the foreground.
2. `serve`: load the configured catalog, bind the router, and admit requests for
   known, provisioned workloads. Cold requests wait for an engine to start.
   The router owns the stable client endpoint across engine switches.

## 2. CLI and model identity

```sh
llmmgr run 'hf:Qwen/Qwen3-8B-GGUF:Q4_K_M@<rev>' --engine llama.cpp --ctx 8192
llmmgr run qwen3:8b --quant q4_k_m --engine auto --ctx 8192 --explain
llmmgr run qwen3:8b-q4_k_m --engine-bin /opt/llama/bin/llama-server
llmmgr pull hf:Qwen/Qwen3-8B-GGUF:Q4_K_M
llmmgr import ./local.gguf --copy
llmmgr serve
```

`<rev>` stands for a Hub revision; replace it with a tag, branch or commit.
The last two `run` examples assume local aliases. `run` attaches to the child
until exit; `serve` also stays in the foreground. Service installation is a
separate phase 2 convenience.

### Commands

- `run` defaults to `--engine auto`. An explicit engine restricts selection to
  that family. `--engine-bin <path>` bypasses registry selection, identifies the
  binary as external and uses the selected adapter (default: llama-server in v1).
  A user override never silently falls back to a different engine.
- `pull` downloads a model without starting it. `import` registers a local GGUF
  by symlink or managed copy. `list`, `inspect` and `rm` operate on model sets.
  `inspect` shows resolved revision, members, hashes, parsed metadata and aliases.
- `ps` shows managed instances, workload, engine digest, PID and state. `logs`
  reads the corresponding log, including the last failed start.
- `engine list`, `install`, `update`, `pin`, `rollback` and `prune` manage engine
  packages separately from models. `engine export` and `engine import` exchange
  signed offline bundles in phase 2. `engine build` wraps the repository build
  entrypoint in that phase; the script exists from phase 0.

### Resolution rules

The first-class form is `hf:<org>/<repo>[:<quant>][@<rev>]`. Resolve a floating
revision to a full commit **once** before enumerating files. Use that commit for
every subsequent metadata and content request. A locally resolved reference
can be reused offline; refreshing a moving reference is explicit via `pull`.

`aliases.toml` beside `config.toml` maps names such as `qwen3:8b` to a repository
and `qwen3:8b-q4_k_m` to a specific quantization. Ship example mappings only;
there is no project-maintained model catalog. Expand aliases before parsing HF
references. Reject cycles, conflicting explicit quants and ambiguous matches.
Normalize quant spelling case-insensitively while retaining original filenames.

Query the pinned repo tree, grouping shards before matching quant tokens. Pick
the unique matching set. If multiple sets remain, show candidates and require
a more specific selection; never guess by file size or download every quant.
Record the resolved set identity separately from the user's input spelling.

## 3. Local state and model acquisition

### XDG layout

Honor XDG environment variables; the following are the default paths:

```text
~/.config/llm-manager/       config.toml, aliases.toml
~/.local/share/llm-manager/
  models/<org>/<repo>/<rev>/<files...>
  engines/<name>/<variant>/<version>/<sha>/
    llama-server, LICENSE*, meta.json, SBOM
~/.cache/llm-manager/        downloads/, indexes/
~/.local/state/llm-manager/
  logs/
  locks/                     per-file flock lock files (<name>.lock)
  knownRecipes.json          engine build recipes, source pins, variants, revisions
  downloadableModels.json    known/configured downloadable-model catalog
  modelInventory.json        local model file sets, members, metadata, usage
  engineList.json            verified registry engines, high-water marks, revocations
  engineInventory.json       installed engines, pointers, pins, process leases
```

Configuration precedence is explicit CLI options, per-workload configuration,
global configuration, then conservative defaults. Resolve credentials separately
from environment or explicit secret options; omit them from logs and metadata.
Cache deletion must not remove installed packages, models or trust history.

### Store contract: five schema-versioned JSON files

Local state lives in five dedicated, schema-versioned (`"schema": 1`) JSON files
under `~/.local/state/llm-manager/`, honoring `XDG_STATE_HOME`. There is no
embedded database and no database driver; each file is an independent typed
document owned by one store module:

- `knownRecipes.json` — known engine build recipes, source pins, variant
  metadata and recipe revisions.
- `downloadableModels.json` — known/configured downloadable-model catalog:
  canonical HF refs, quants, aliases and router-allowed model definitions.
- `modelInventory.json` — locally downloaded/imported model file sets: member
  records (`role`, `relative_path`, `size`, `sha256`), set digest, parsed GGUF
  metadata, shared file references and last-used timestamps.
- `engineList.json` — verified available engines and variants from signed
  registry snapshots, channel monotonic snapshot high-water marks, expiry and
  revocations.
- `engineInventory.json` — locally installed/built engine packages, active and
  last-known-good pointers, pins and active process leases (PID + process start
  identity).

Every document carries an explicit `"schema": 1` field. Each store owns versioned
migration rules; a binary that encounters an unknown schema version fails loudly
rather than guessing or silently dropping fields.

#### Concurrency and atomicity

- Per-file `flock` under `~/.local/state/llm-manager/locks/<name>.lock`.
- Every mutation runs read-modify-write under lock: write to a sibling temporary
  file in the same directory, `fsync` the temp file, atomically `rename` over the
  target, then `fsync` the directory.
- Multi-file updates MUST acquire locks in a fixed deterministic order to prevent
  deadlocks: `knownRecipes` → `downloadableModels` → `modelInventory` →
  `engineList` → `engineInventory`.
- Never hold file locks during network I/O, downloads or engine startup.

#### Model file-set semantics

- A model is an immutable **file set**: source, resolved revision, selected
  quant, format and an ordered list of `(role, relative path, size, SHA-256)`.
  Hash a canonical encoding of the member records for the set digest. Preserve
  directory names so engines can discover siblings by convention.
- Members include a single GGUF, all parts of a split GGUF such as
  `*-00001-of-00004.gguf`, and a matching `mmproj-*.gguf` for a vision workload.
  Require contiguous shard numbers, consistent totals and an unambiguous
  projector. Later, a safetensors set includes shard indexes, weights, tokenizer
  and configuration. The adapter receives a set, not just a filename.
- Store parsed metadata, resolved alias mappings, verification origin and
  last-used times. `aliases.toml` remains authoritative for user definitions.
  Track shared files across sets; removing one quant cannot remove a projector
  still referenced by another. Reject removal of active sets.
- Give local imports a reserved local namespace and content-based revision.
  A symlink is an explicit exception to managed-file ownership. Record its
  target, revalidate changes before use, and unlink only the managed link on
  removal. Imported hashes describe local content, not Hub authentication.
- Track engine installations, pins, last-known-good pointers and process leases
  in `engineInventory.json`; registry snapshot state in `engineList.json`.
  Validate PID plus process start identity when reconciling stale leases.
  Persist registry high-water marks in `engineList.json`, outside the disposable
  index cache.

### Pull transaction

1. Validate reference components and relative paths. Reject traversal, absolute
   paths, escaping symlinks and duplicate destinations. Acquire a per-model
   `flock` keyed by repository and resolved revision, then recheck completeness.
   Serialize mutations of shared members, including `rm`.
2. Resolve sizes and expected digests from Hub LFS metadata, including
   `X-Linked-Size` and `X-Linked-Etag` where available. Normalize quoted digest
   values; a Git object ID or generic HTTP ETag is not a SHA-256. Require a
   trusted expected SHA-256 for remote weights. If missing, query file metadata
   or fail with a specific integrity error. Check free space for missing bytes
   and staging overhead on the actual destination filesystem.
3. Fetch pinned `/resolve/<commit>/<path>` URLs from the Hub or configured
   `HF_ENDPOINT`. Send `HF_TOKEN` only to the configured trusted origin. Strip
   `Authorization` on cross-origin CDN redirects and redact signed URLs.
4. Stream to a sibling `.partial` file. Cache transfer bookkeeping under
   `downloads/`; keep final renames on one filesystem. Resume with `Range` only
   for the same expected identity. Check `206` and `Content-Range`; restart on
   a full `200`. Re-resolve expired signed URLs at the pinned origin. Retry
   transient failures with bounded backoff and jitter. Report per-file and
   aggregate bytes, resumed progress and verification state.
5. Hash the entire file, including resumed bytes, compare size and digest, then
   atomically rename it. Discard corrupt partials. Parse GGUF headers with
   bounded reads for architecture, trained context length, quant type and
   available attention dimensions. Check shard consistency before publication.
6. Commit the complete set and metadata together by atomically rewriting
   `modelInventory.json` under its lock (sibling temp file, `fsync`, `rename`,
   directory `fsync`). Readers see only complete sets. After interruption,
   revalidate already renamed members and resume missing ones under the lock.
   Release the lock on every exit path.

## 4. Engine recipes and build provenance

The core repository asset is a collection of reviewed recipes. Static CPU
variants build hermetically through Nix (`pkgs.pkgsStatic`, musl static
toolchain) with no container; driver-dependent GPU variants clone the pinned
upstream revision in a pinned container. All tooling is provided by the Nix
flake. Source checkouts, generated trees and upstream histories are never
vendored here.

### Three independent documents

1. **Build recipe:** how to produce a particular executable from upstream.
2. **Artifact manifest / signed index entry:** what was produced, how to verify
   it, where it runs and which adapter understands it. The manager consumes this.
3. **Runtime profile:** how to run a workload, including context size, GPU layer
   offload, KV-cache quantization, flash attention and speculative decoding.
   An engine may advertise support at build time; enabling it is a runtime choice.

Changing context length does not require a new package. Rebuilding the same
upstream commit with different flags does require a new recipe revision and
artifact identity.

### Recipe schema v1

`source.toml` holds shared source identity and dependency pins. Each variant
declares its own target, toolchain, build settings and package. Validate the
merged document before fetching anything. The following is an illustrative
merged view; angle-bracket placeholders must be concrete in a real recipe.

```toml
schema = 1
revision = 3
variant = "cpu-generic"
patches = []

[source]
repo = "https://github.com/ggml-org/llama.cpp.git"
commit = "<full-40-hex-commit>"

[build]
driver = "cmake"
image = "<musl-toolchain>@sha256:<digest>"
args = ["-DBUILD_SHARED_LIBS=OFF", "-DGGML_NATIVE=OFF", "-DCMAKE_EXE_LINKER_FLAGS=-static"]
targets = ["llama-server"]

[compatibility]
os = "linux"
arch = "x86_64"
backend = "cpu"
cpu_features = []
linkage = "fully-static"

[package]
executable = "llama-server"
adapter = "llama-server"
```

`arch` is required from v1. Generic CPU builds must also explicitly disable
upstream ISA defaults above the baseline; the short example is not a complete
flag list. For CPU variants, `image` names the Nix-provided musl static
toolchain identity from `nix/`; for driver-dependent GPU variants it names the
pinned container image. Pin a full commit even when following a release tag.
Pin submodules, dependency revisions, source archives and toolchain identities
by immutable identity.

Ordered patch entries name a file, digest, purpose, upstream issue and removal
condition. Apply strictly in order against the pinned tree; fail on mismatch or
fuzz. Prefer upstream fixes. A large permanent patch stack amounts to maintaining
a fork and requires reconsidering the engine choice.

### One build path

`scripts/build-engine.sh <recipe>` is the identical local and CI entrypoint, run
inside the Nix dev shell. It resolves the merged recipe, prepares verified
inputs, then invokes a shared driver: CPU variants build hermetically with the
Nix musl static toolchain; GPU variants invoke the driver inside the pinned
container. Outputs are verified and staged as a package plus an unsigned
manifest for release review. `build/drivers/cmake.sh` serves the initial
variants; `cargo.sh` follows for Rust engines. Avoid per-variant shell scripts.

Require **rebuildable** releases in v1. Record upstream commit, dependency pins,
recipe and patch digests, Nix flake input digests (`flake.lock`), container
digest, compiler, CMake and CUDA versions where applicable, effective
compile/link flags, output hashes and byte sizes.
Use `SOURCE_DATE_EPOCH` and path remapping where supported. Emit GitHub build
attestations with SLSA-style provenance linking inputs to output digests.

A pinned container that installs unpinned packages during a build still has
moving inputs. Bake dependencies into the pinned toolchain or consume locked,
verified snapshots. Disable network access for compilation after fetching inputs.
Byte-identical independent rebuilds are a later goal, not a v1 guarantee.

## 5. Linkage policy and engine matrix

Official artifacts contain compiled executables and data only. **No application
shared libraries may be shipped or loaded**, including backend plugins. Display
the linkage class in engine listings and selection explanations.

| Class | Allowed runtime dependencies | Intended use |
| --- | --- | --- |
| `fully-static` | No ELF `DT_NEEDED` entries and no runtime shared-library loads | Official CPU builds |
| `driver-dependent` | Host glibc runtime and GPU driver interface only: `libcuda` or Vulkan loader and its system driver stack | Official GPU builds |
| `external` | User-managed executable and environment; no static guarantee | `--engine-bin` and possible later integrations |

The GPU exception covers the OS driver boundary, not arbitrary SDK libraries.
Link engine code, ggml, C++ runtime and compute libraries statically. Do not ship
driver libraries. An external binary cannot be relabeled as an official package.

### Backend rules

- **CPU:** build hermetically with Nix `pkgs.pkgsStatic` (musl static
  toolchain), producing fully-static ELF executables with zero `DT_NEEDED` and
  no `PT_INTERP`, portable across NixOS and all x86_64 Linux distros. Static
  glibc is fragile around NSS and DNS. Set `GGML_NATIVE=false` for published
  variants and audit effective compiler commands for `-march=native` and
  unintended ISA extensions.
- **GPU:** explicitly distinguish Nix-native local builds from distro-portable
  release artifacts. Distro-portable GPU release binaries MUST NOT embed a
  `/nix/store/...` ELF interpreter: `PT_INTERP` must be the standard
  `/lib64/ld-linux-x86-64.so.2` against an old-glibc baseline such as AlmaLinux
  8 or Ubuntu 22.04, and no `/nix/store` path may leak into `RPATH` or
  `RUNPATH`. Record the actual minimum glibc symbol version requirement and
  avoid accidental `GLIBC_2.38+` requirements. Orchestrate these builds with
  Nix-managed tooling and pinned container definitions. Prefer volk-style
  dynamic discovery of the Vulkan loader so its absence gives a useful
  backend-unavailable result.
- **CUDA:** link `libcudart_static`, `libcublas_static` and `libcublasLt_static`
  where permitted. If required static linkage or redistribution is infeasible,
  withhold the package. Do not silently require a locally installed toolkit.
  Publish one broad CUDA 12 package targeting SM 7.5, 8.0, 8.6, 8.9 and 9.0,
  plus newer targets supported by the pinned toolkit. Include forward-compatible
  PTX where practical. Record toolkit, minimum driver, actual SMs and PTX coverage.
  Static cuBLAS and multiple SM targets can cost hundreds of MB. Compress with
  zstd; split by GPU generation only if measured size forces it.

### Release verification

`BUILD_SHARED_LIBS=OFF` does not prove a static executable. Run `readelf -d` and
`readelf -l` on every executable and compare `DT_NEEDED` with a reviewed
per-backend allowlist (empty for CPU); CPU builds must additionally show no
`PT_INTERP`. GPU release binaries must show the standard
`/lib64/ld-linux-x86-64.so.2` interpreter and no `/nix/store` paths in
`PT_INTERP`, `RPATH` or `RUNPATH`. Check ELF architecture, versioned symbols and
effective ISA. `DT_NEEDED` cannot reveal `dlopen`: inspect runtime library loads
in a clean environment and exercise real inference with the intended backend.
Reject application `.so` files, hidden plugin dependencies and silent
GPU-to-CPU fallback. Test baseline CPU compatibility on restricted hardware or a
constrained VM.

### Target priorities

| Priority | Engine / variant | Promotion requirement |
| --- | --- | --- |
| P0 | llama.cpp `cpu-generic` | Portable x86_64 musl fallback, no optional ISA assumed |
| P0 | llama.cpp `cpu-avx2` | Static musl; verify every required CPU feature and usable OS state |
| P0 conditional | llama.cpp `cuda12` | Broad package passes static policy, licensing and real GPU inference |
| P1 | llama.cpp `vulkan` | Loader discovery and representative device correctness tests |
| P2 | llama.cpp `cpu-avx512` and specialized builds | Check runtime dispatch first; require measured gains and exact feature flags |
| P2 | `ik_llama.cpp` | Experimental engine and adapter record; test divergent flags, quants and backends |
| P2 | `mistral.rs` | Rust driver, safetensors set support and adapter conformance |
| P2 | Linux ARM64 | Separate generic server and Jetson CUDA targets; no official v1 builds |

Priorities describe investment, not automatic selection. vLLM, SGLang and
TensorRT-LLM stacks fall outside the static package promise because of their
runtime dependencies. Future external adapters can supervise them through the
same HTTP boundary.

## 6. Registry, distribution and trust

### Release identity and transport

Keep four independent identifiers: manager version, upstream version/full commit,
recipe revision and monotonic registry snapshot version. A content digest pins
the exact artifact. A new snapshot need not imply a new engine. `stable` is the
validated default channel; `experimental` requires opt-in.

Start with GitHub Releases (2 GiB per asset). Each entry supports multiple HTTPS
URLs for identical bytes, allowing an S3-compatible origin/CDN or optional HF Hub
mirror without changing the installer. Defer IPFS. Package with `tar.zst` and
publish the manifest, SBOM and provenance alongside the archive.

Illustrative signed payload excerpt (abbreviated identifiers, sizes and URLs):

```json
{
  "schema": 1, "channel": "stable", "snapshot": 42,
  "expires": "2027-02-01T00:00:00Z", "revoked_sha256": [],
  "artifacts": [{
    "name": "llama.cpp", "variant": "cpu-generic",
    "upstream_version": "<tag>", "commit": "<full-sha>", "recipe_revision": 3,
    "adapter": "llama-server", "executable": "llama-server",
    "os": "linux", "arch": "x86_64", "backend": "cpu",
    "linkage": "fully-static", "cpu_features": [], "formats": ["gguf"],
    "sha256": "<archive-sha256>", "size": 12345678,
    "executable_sha256": "<binary-sha256>",
    "urls": ["https://origin.example/a.tar.zst", "https://mirror.example/a.tar.zst"]
  }]
}
```

The full schema also carries compatibility constraints, tested architecture and
feature support, adapter contract version, provenance references and applicable
GPU/glibc fields. Distinguish absent requirements from unknown compatibility.
Do not infer required CPU flags from a variant label.

### Trust and installation sequence

1. Embed trusted Ed25519 public keys in `llmmgr`. Verify a detached signature
   over the exact bounded index bytes (Minisign or equivalent) **before** using
   URLs, digests or policy. A checksum in an unsigned index authenticates nothing.
2. Validate schema, channel, expiry and monotonic snapshot against persisted
   channel history. Reject rollback and different content at the same version.
   Record accepted snapshot digest, version and revocations atomically. An
   embedded signed index is for first bootstrap only, subject to the same checks;
   never use it to bypass expiry or downgrade a known registry.
3. Filter revoked digests before selection, installation, rollback and launch,
   including pinned installs. Preserve known revocations across refresh failures.
   An expired index cannot authorize new installations. Existing verified local
   engines can run offline subject to known revocations; expose stale status.
4. Fetch a candidate from signed URLs, trying mirrors on failure. Verify archive
   size and SHA-256 before extraction. Bound expansion, reject escaping paths,
   links and unexpected entries, verify the executable digest, then atomically
   promote a staged directory under an installation lock.
5. Install under `engines/<name>/<variant>/<version>/<sha>/`, where `version`
   identifies upstream plus recipe revision and `sha` is the archive digest.
   Include executable, license texts, SBOM and `meta.json` with provenance.
   Record the immutable install before changing its active pointer.

Build workers produce unsigned artifacts and attestations. A separate restricted
release job verifies gates and signs snapshots; build jobs have no signing keys.
Rotate keys by distributing the next trusted key in a manager release before
switching signers, allowing overlapping signatures, then retiring the old key.
Emergency compromise requires a trusted manager update and reissued metadata.
Consider TUF if delegated publishers or more complex recovery become necessary.

### Updates, rollback and licensing

An index refresh never silently replaces a working engine. Use explicit updates
or an explicitly configured policy. Stage candidates alongside the current build,
promote after validated startup, and retain the last-known-good installation for
rollback. Pruning respects active, last-known-good, pinned and running digests.
Model deletion and engine garbage collection are independent operations.

Offline bundles carry the signed snapshot, signatures, exact archives and
provenance. Import uses the same expiry, rollback, revocation and integrity checks
as online installation. Plan offline transfers within the metadata validity window.

Bundle upstream copyright and license texts with every artifact. Generate an
SPDX or CycloneDX SBOM and audit all statically linked dependencies. An MIT
engine license does not cover the whole executable. Verify NVIDIA redistribution
terms for the **exact** toolkit and library versions before publishing CUDA.
Check test and benchmark model licenses before redistribution or public use.

## 7. Runtime adapters and supervision

### Adapter contract

Implement the llama-server adapter directly in Go for v1. Use a narrow internal
interface rather than a general plugin framework:

- `Capabilities()` returns formats, architectures, endpoints, backends and
  features for the selected engine build.
- `BuildCmd(model, opts, port)` translates a validated file set and normalized
  runtime options into an executable argument vector and allowed environment.
- `HealthCheck(ctx, endpoint)` distinguishes loading, ready and terminal failure.
- `ParseError(stderrTail)` classifies failures such as incompatible weights,
  insufficient memory, unsupported device or address already in use.

The manager owns option semantics. Reject unsupported requested features before
spawn. Pin exact tested engine revisions in the index. Require conformance tests
for every bump: flags, `/props`, `/health`, endpoint behavior, error parsing,
streaming and cancellation can change even between nearby llama-server commits.

### Supervisor contract

The supervisor takes a resolved workload and returns a cancellable readiness
result, process handle, local endpoint, state changes and an eventual exit result.
`run` and `serve` share this implementation.

1. Track `pulling → starting → ready`, skipping pulling for local sets.
   Unexpected startup or runtime exit enters `crashed`; intentional shutdown
   goes through `stopping → stopped`. Keep a separate acquisition error when
   no process was started.
2. Reserve an ephemeral `127.0.0.1` port, release it just before spawn, and
   retry boundedly on a confirmed bind race. The gap is a TOCTOU window. Do not
   interpret an unrelated listener's response as successful child readiness.
3. Execute the resolved binary with `exec.Command` and individual validated
   arguments, never a shell. Sanitize inherited environment, especially loader
   overrides and tokens. Use validated store paths, not raw client strings.
4. Drain stdout and stderr continuously into per-instance logs and a bounded
   diagnostic ring. Race health polling and the startup deadline against a
   single process waiter. A fast crash returns its exit status and classified
   stderr tail immediately instead of waiting out a 60-second timeout.
5. Forward foreground termination signals. On shutdown or eviction, signal the
   process group with `SIGTERM`, allow a bounded grace period, then `SIGKILL`
   survivors and reap. Release residency and installation leases after exit.
6. Set Linux `Pdeathsig` for abrupt manager death. Linux ties this signal to the
   creating **thread**, not simply the process. Keep the spawning OS thread alive
   for the child's lifetime, address parent-death races, and disallow daemonizing
   adapters. A process group alone does not kill descendants on manager death.
   Test forced manager death, normal shutdown and VRAM release on Linux; require
   stronger containment for engines that spawn persistent workers.

## 8. Hardware detection and engine selection

There is no universally fastest engine. Model architecture, quantization, prompt
and context lengths, batch size, offload split and memory bandwidth all matter.
Fitting in VRAM, backend quant kernels, attention, KV settings and batching usually
matter more than CPU thread/ISA tuning; compiler flags and LTO are secondary.
Consider PGO later. `mmap` changes loading behavior, not guaranteed steady-state
throughput. KV quantization trades precision and kernel cost for capacity;
speculation adds draft-model memory and depends on acceptance rate.

### Hardware snapshot

Read `/proc/meminfo`, sysfs and `/proc/cpuinfo` for memory, topology and usable
CPU features. Probe `nvidia-smi` (NVIDIA only) or `vulkaninfo` when available,
with deadlines and short-lived caching. These probes can cost 150–300 ms or more.
Missing tools mean unknown capability, not necessarily absent hardware. Avoid
assuming compatibility when a mandatory driver or ISA constraint is unverified.

Estimate device memory as offloaded weights + resident KV cache + compute buffers
plus driver context (roughly 400 MB for CUDA, highly variable). For conventional
attention, approximate KV bytes per sequence as context tokens × layers × KV
heads × head dimension × (bytes per K element + bytes per V element). Account
for grouped-query attention, cache quantization, parallel slots and placement.
Alignment, graph workspaces, shared memory and architecture-specific caches can
invalidate this estimate. Free VRAM is a changing snapshot. Preflight is advisory
except for demonstrable impossibility; surface actual allocation failures promptly.

### `--engine auto` decision order

1. **Compatibility:** filter trusted candidates by channel, pins, OS, arch,
   linkage, CPU features, GPU SM and driver, model format and architecture,
   quant and required features such as embeddings or vision.
2. **Feasibility:** compare estimated RAM/VRAM with the requested profile.
   Reject hard impossibilities, flag uncertain fits and prefer feasible placement.
   Explain any proposed partial offload. Respect explicit runtime constraints.
3. **Preference:** rank by matching local benchmarks, then trusted comparable
   measurements, then conservative backend order CUDA → Vulkan → CPU. In v1
   only the static order applies. Prefer validated AVX2 over generic where
   supported. Use stable variant and digest tie-breaks within the selected
   release policy; do not let ranking bypass an installed pin or update policy.

`--engine auto --explain` prints hardware evidence, candidate rejections,
uncertainties, selected digest, effective profile and ranking reason. If nothing
fits, return concrete constraints and remedies rather than an opaque spawn error.

### Later measurement loop

Phase 2 `llmmgr bench` / `optimize` measures load time, time to first token,
prefill and generation tokens/s, and peak RAM/VRAM. Use both `llama-bench` and
the real server API to distinguish kernel throughput from end-to-end behavior.
Key results by model set digest, engine digest, driver and hardware fingerprint,
plus profile, prompt shape, batch and benchmark protocol. Compare only matching
workloads. Phase 3 can add trusted community measurements. Correctness gates
precede speed comparisons in every phase.

## 9. Router mode

`llmmgr serve` binds `127.0.0.1` by default. Support an optional bearer API key
from environment or flag in v1; require authentication for LAN binding. Protect
model and inference routes and avoid logging credentials or prompt bodies.

### API and catalog

- `GET /v1/models` lists configured public IDs with availability metadata:
  missing, downloading, loading, ready, unloaded or failed. Downloading reflects
  an operator-initiated pull. Never expose arbitrary filesystem paths.
- `POST /v1/chat/completions` and `POST /v1/completions` proxy supported requests.
  `POST /v1/embeddings` requires the selected workload's embedding capability.
- `GET /healthz` reports router health independently of cold model state.
  Add `/metrics` later.

The catalog maps allowed client IDs to provisioned model sets, engine policy and
runtime options. It is distinct from the user's CLI aliases and is persisted in
`downloadableModels.json`. Resolve incoming `model` values by exact catalog
lookup only. **No request can trigger an arbitrary
download.** Pre-provision models and engines before serving; missing configured
assets return an actionable unavailable error. Unknown IDs return OpenAI-shaped
HTTP 404 errors. Use the same `error` envelope with message, type, param and code
for validation, capability, capacity and startup errors.

### Request lifecycle

1. Authenticate and enforce a configurable request body limit before extracting
   `model`. Bound concurrent body memory as well as individual requests. Reject
   oversized or chunked-over-limit bodies with 413. Avoid decoding base64 vision
   payloads into extra copies. Preserve the bounded body for proxying.
2. Resolve the catalog entry and validate endpoint support. Key residency by
   model digest, engine digest and effective options so incompatible profiles
   never share a process.
3. Admit through a bounded queue. Coalesce concurrent loads for the same key:
   N cold requests share one startup and receive the same outcome. Hold requests
   until ready within a load deadline rather than immediately returning 503.
   Remove disconnected waiters without cancelling a load still needed by others.
4. Acquire an in-flight reference atomically with the ready-state check. Proxy
   to the local endpoint, translating the public model ID if the adapter requires
   it. Stream SSE without response buffering (`FlushInterval = -1`); propagate
   client cancellation upstream. Release the reference on completion, error or
   disconnect, including the full lifetime of a stream.
5. Return a capacity error for a full queue (429), unavailable/fit errors for
   failed startup (503) and a timeout error for expired waits (504). Once stream
   headers are sent, terminate a failed stream and record the engine failure;
   never replay partially generated output.

### Residency and fairness

Default `max-loaded=1` in v1. Never evict a process with in-flight references.
Group waiters by workload and serve older waiting groups fairly. Enforce a short
minimum residency to amortize starts, then stop admitting fresh requests for the
current workload when another group is due. Drain existing streams before
switching. A long stream may outlast another request's deadline.

Evict the least recently used eligible idle workload when capacity is needed;
unload idle engines after a configurable TTL (default **5 minutes**). Reserve the
slot through shutdown to avoid overlapping large allocations. Later multi-model
scheduling extends this admission policy with explicit resource reservations.

## 10. Proposed repository layout

```text
flake.nix                    authoritative Nix flake: dev shell, checks, tooling
flake.lock                   pinned flake inputs (always commit this file)
nix/                         Nix library code: static toolchains, build helpers
AGENTGUIDE.md                mandatory onboarding guide for agents and contributors
cmd/llmmgr/                  CLI composition and command entrypoint
internal/
  config/                    XDG paths, TOML and normalized options
  store/                     typed JSON stores: the five schema-versioned files,
                             migrations, atomic writes, flock locking
  modelstore/                file sets, transactions, locks and imports
  download/                  HTTP transfers, resume and integrity
  gguf/                      bounded metadata reader
  catalog/aliases/           model references and local aliases
  engines/
    registry/                manifest types, installed versions and pins
    index/                   signed index client and trust state
    resolver/                deterministic compatibility and ranking
    installer/               verified extraction and lifecycle
    adapters/                engine-specific CLI and HTTP contracts
    supervisor/              processes, readiness, logs and leases
  hwdetect/                  host capability snapshots
  router/                    catalog, admission, residency and proxy
  bench/                     later measurement loop
recipes/<engine>/
  source.toml                upstream pins
  <variant>.toml             cpu-generic, cpu-avx2, cuda12, vulkan, ...
  patches/                   ordered, documented upstream deltas
build/
  drivers/                   cmake.sh, later cargo.sh
  toolchains/                pinned container definitions
  verification/              ELF, runtime and inference checks
scripts/build-engine.sh      local and CI build entrypoint
.github/workflows/           recipe-derived engine matrix and release jobs
testdata/                    tiny licensed GGUF and protocol fixtures
docs/                        user, operator and maintainer guides
```

## 11. Delivery phases and subagent work split

Each numbered workstream is one assignable task with a single owner. `I` means
implementation, `T` test/verification and `R` research or release review.
Dependencies name required inputs; tasks with satisfied dependencies may run in
parallel. Fixtures allow early implementation, but integration requires the real
producer. **Bold IDs** mark the main delivery path or a conditional release gate.

| Phase | Goal | Exit proof |
| --- | --- | --- |
| 0 | Prove build and distribution | Clean host verifies, downloads and runs inference without a toolchain or application libraries |
| 1 | Ship a usable manager | One-command model start and bounded, streaming single-resident router work end to end |
| 2 | Optimize and extend | Local builds, measured profiles, experimental engine, offline and service workflows pass integration |
| 3 | Orchestrate heterogeneous workloads | Multiple engines and devices share capacity safely with evidence-based placement |

### Freeze shared contracts first

Freeze v1 field meanings, validation rules and representative success/failure
fixtures before parallel consumers implement them. Version changes explicitly.

- **Recipe schema:** shared/variant merge, immutable inputs, patch order, driver
  invocation, target compatibility and staged outputs. Producer: 0A.
- **Index schema:** signed bytes, snapshot rules, artifact identity, hashes,
  URL list, linkage, exact requirements, adapter contract and revocations. Producer: 0B.
- **Store layout:** XDG paths, the five JSON store schemas (`knownRecipes`,
  `downloadableModels`, `modelInventory`, `engineList`, `engineInventory`) with
  explicit `"schema": 1` versioning, per-file locks and the deterministic lock
  order, atomic publication transactions, leases and immutable engine paths.
  Producer: 1A, using phase 0 package fixtures.
- **Adapter interface:** normalized workload, capability record, argv, health,
  error classes, handle lifecycle and cancellation. Producer: 1B, using 0B types.

### Phase 0 — Engine build and distribution spike

**Goal:** prove the static package promise before investing in orchestration.
All tasks build and verify through the Nix flake (task 0N). The build critical
path is 0A → 0C → 0D → 0G → 0I → 0J. Registry design and release tooling proceed
alongside builds. CUDA has an additional independent gate.

| Task / type | Scope and output contract | Inputs and parallelism |
| --- | --- | --- |
| **0N** Nix build environment · I | `flake.nix`/`flake.lock` dev shell, `pkgsStatic` CPU toolchains in `nix/`, GPU pinned container definitions, flake checks → `nix develop`, `nix build` and `nix flake check` green; every other task builds through it | Start immediately; unblocks all phase 0 tasks |
| **0A** Recipe contract · I | Schema v1, merge validator and llama.cpp source pin → validated recipe fixtures | Start immediately alongside 0B |
| **0B** Registry contract · I | Index schema, signature format, trust rules → valid and rejected snapshot fixtures | Start alongside 0A; align target fields before freeze |
| **0C** Build harness · I | Container entrypoint, shared CMake driver, dependency locking → staged archive inputs and provenance | 0A; parallel with release tooling |
| **0D** CPU recipes · I | musl generic and AVX2 variants → two staged executables and required flag lists | 0C; parallel with 0E |
| **0E** CUDA spike · I | Old-glibc CUDA 12 toolchain and broad SM recipe → candidate, size and dependency report | 0C; independent of CPU builds |
| **0F** Redistribution review · R | Audit pinned CUDA libraries, static dependencies and fixture licenses → publish/hold record and notices | Start with 0A pins; finalize with 0D/0E SBOMs |
| **0G** Package gates · T | ELF allowlists, ISA checks, clean runtime load tracing and real inference → per-digest pass/fail evidence | Design against 0A/0B; run on 0D and 0E separately |
| 0H Release automation · I | Recipe-derived CI matrix, zstd packaging, SBOMs, attestations and isolated signing workflow → release candidate pipeline | 0A/0B; parallel with 0C–0G, integrate 0C outputs |
| **0I** Publish spike · I | Verify evidence, sign snapshot and publish GitHub Release → test registry URLs and trusted key fixture | 0F/0G/0H per eligible artifact |
| **0J** Clean-host proof · T | Independent signature/hash verification, download and inference → repeatable host evidence | 0I; run CPU and eligible GPU proofs in parallel |

**Exit:** a clean Linux host downloads a verified engine and runs actual inference
without build tools or engine libraries. GPU hosts supply only the documented
system runtime and driver interface. Produce a CUDA build report even if release
is blocked; a failed CUDA gate must not block a validated CPU release or be
counted as GPU support.

### Phase 1 — MVP manager

**Goal:** turn verified packages and file sets into a foreground runner and router.
All tasks build and verify through the Nix flake (`nix develop`, `nix build`,
`nix flake check`). The store, registry and supervisor paths converge at 1L.
Freeze 1A and 1B first; the router can develop against a fake supervisor during
integration.

| Task / type | Scope and output contract | Inputs and parallelism |
| --- | --- | --- |
| **1A** Foundation · I | Static Go skeleton via Nix (`buildGoModule`, `CGO_ENABLED=0`), config, XDG layout, typed JSON stores for the five state files with schema versioning, atomic writes and flock locking → paths, transactions and lease interfaces; `nix flake check` green | Phase 0 fixtures; parallel with 1B |
| **1B** Runtime contract · I | Define workload, adapter, process handle and cancellation semantics → interface fixtures and fake engine | 0B and 0J; align set identity with 1A |
| 1C Reference resolution · I | Alias expansion and pinned HF tree matching → member plan with roles and expected metadata | 1A; parallel with 1D/1E |
| 1D Transfer client · I | Auth-safe redirects, retries, Range, integrity and progress → verified staged file API | 1A; test against HTTP fixtures independently |
| 1E GGUF reader · I | Bounded parsing and shard checks → typed model metadata | 1A; independent of networking |
| **1F** Model store · I | Locking, pull publication, copy/symlink imports, list, inspect and removal → complete-set lookup and leases | 1A; integrate 1C/1D/1E |
| **1G** Index client · I | Verify snapshots, expiry, rollback and revocations → trusted candidate list | 0B/1A; parallel with model tasks |
| **1H** Engine installer · I | Safe extraction, installed registry, updates, pins, rollback and prune → leased executable by digest | 1A/1G; start with 0B fixtures |
| 1I Hardware probes · I | CPU, memory and GPU detection → bounded snapshot with unknowns and confidence | 1A; independent of engine installs |
| **1J** Selection · I | Three-stage resolver and explanation → selected digest, effective options or rejection report | 1B/1G/1I plus 1E types; use synthetic snapshots |
| 1K Llama adapter · I | Translate options, probe health and parse failures → conforming llama-server adapter | 1B and phase 0 binary; parallel with 1M |
| **1L** CLI composition · I | Wire model and engine commands, `run`, overrides, `ps` and `logs` → runnable CLI and shared workload loader | 1F/1H/1J/1K/1M; wire incrementally |
| **1M** Supervisor · I | Spawn, port retry, readiness race, logs, process groups and death handling → leased process handle | 1A/1B; fake child permits parallel 1K work |
| **1N** Router · I | Catalog, authenticated API, bounded queue, single-flight, SSE and TTL → `serve` with one resident slot | 1B fake loader first; integrate 1L |
| **1O** Acceptance · T | Fresh install, interrupted transfer, tamper, crash, cancellation and contention scenarios → release evidence | Author from frozen contracts; run against 1L/1N |

**Exit:** with a cold store, `run` acquires a pinned GGUF set and verified engine,
explains selection and produces a completion. A local import and external binary
also work. Concurrent cold router requests spawn one child; a disconnected waiter
does not break others. Unknown IDs cause no network fetch, active streams survive
eviction pressure, and killing the manager leaves no engine holding resources.

### Phase 2 — Optimization and extensibility

**Goal:** make choices measurable and enable additional deployment workflows.
The measurement path is 2A → 2C → 2D; independent operator features can ship
as soon as their phase 1 contracts are stable.

| Task / type | Scope and output contract | Inputs and parallelism |
| --- | --- | --- |
| **2A** Runtime profiles · I | Persist workload options and capability checks → normalized profile fingerprint | 1B/1J/1K; parallel with 2B/2E/2F/2G |
| 2B Local builds · I | Container-backed `engine build` → locally identified package with provenance, distinct from signed releases | 0C/1H; independent of benchmarks |
| **2C** Benchmark harness · I | `llama-bench` and server measurements → comparable records keyed by workload and host | 2A/1I/1M; use licensed fixtures |
| **2D** Optimization · I | `optimize` and local preference ranking → explainable profile recommendations and resolver inputs | 2C/1J; parallel with 2H |
| 2E Experimental engine · I | `ik_llama.cpp` recipe and adapter record → experimental package and conformance results | 0G/1B; integrate 2A feature mapping |
| 2F Offline bundles · I | Signed export/import → verified offline installation using existing trust rules | 1G/1H; independent of 2A |
| 2G Service integration · I | Generate systemd user unit → foreground `serve` lifecycle and shutdown test | 1N; independent of build changes |
| 2H ISA evaluation · R | Compare dispatch and AVX-512 candidates → publish recommendation with exact flags or no-build decision | 2C/0G; parallel with 2D |
| 2I Vulkan qualification · T | Validate Vulkan recipe, missing-loader behavior and real devices → P1 promotion evidence | 0C/0G/1I; advance earlier if capacity permits |

**Exit:** a local build runs through the same supervisor; results can be traced
to a workload and hardware fingerprint; offline import rejects stale or tampered
metadata; service shutdown and experimental-engine conformance pass. Publish
specialized packages only when their qualification evidence supports them.

### Phase 3 — Multi-engine orchestration

**Goal:** operate heterogeneous resident workloads within explicit resource limits.
The scheduler path is 3D → 3E → 3G. Engine and platform expansion proceed in parallel.

| Task / type | Scope and output contract | Inputs and parallelism |
| --- | --- | --- |
| 3A Snapshot sets · I | Safetensors shard indexes, tokenizer and config resolution → complete snapshot sets | 1C/1F; parallel with 3C/3D |
| 3B Rust engine · I | Cargo driver, `mistral.rs` recipe and adapter → qualified safetensors engine | 0A/1B; develop against fixtures, integrate 3A |
| 3C ARM64 targets · I | Generic ARM64 build and separate Jetson qualification → target-specific packages and compatibility data | 0G/1I; independent of scheduler |
| **3D** Resource accounting · I | Per-device inventory, reservations and release rules → capacity ledger | 1I/1M/2A; parallel with 3A/3C |
| **3E** Residency scheduler · I | Multi-model admission, fairness and eviction → reservation-backed load decisions | 3D/1N; parallel with 3F |
| 3F GPU placement · I | Multi-GPU split policy and adapter translation → validated placement plans | 3D/2A; integrate with 3E |
| **3G** Contention tests · T | Mixed engines, failed loads, disconnects and GPU pressure → invariant and recovery evidence | 3B/3E/3F; prepare synthetic workloads earlier |
| 3H Community evidence · I | Validate comparable benchmark submissions → trusted secondary ranking input | 2C/2D; independent of placement |

**Exit:** mixed workloads can coexist, drain and recover without double-booking
reservations or evicting live streams. Demonstrate safetensors inference, verified
target-specific packages and multi-GPU placement on supported hardware. Local
measurements outrank comparable trusted community results.

## 12. Open questions and risks

- **JSON schema migrations:** the five state files are schema-versioned
  (`"schema": 1`). Define forward-migration rules before a second writer exists;
  newer binaries must migrate older files, and older binaries must fail loudly
  on unknown schema versions rather than silently dropping fields.
- **Lock contention and large inventories:** whole-file atomic rewrites are fine
  at v1 scale. Measure `modelInventory.json` and `engineInventory.json` rewrite
  and lock-hold times as inventories grow; only then consider sharding,
  compaction or an index sidecar. Keep the deterministic lock order and the
  no-locks-during-network-I/O rule invariant under any future change.
- **Signing ownership:** name the release custodians, key storage and recovery
  owner before public distribution. Rehearse overlap, retirement and compromise
  recovery with test keys before trusting production keys.
- **Hosting trigger:** start on GitHub Releases. Add S3/CDN before a compressed
  asset approaches 2 GiB or when measured availability, throttling or geographic
  download performance warrants it. Decide the operational threshold and budget.
- **Vulkan timing:** recommend validated CUDA first, then Vulkan. Reprioritize
  Vulkan for broader portable coverage if CUDA licensing or test capacity stalls.
- **GPU CI:** fund self-hosted correctness runners or equivalent scheduled hardware.
  Define tested SM and Vulkan device coverage; compilation alone cannot qualify a
  backend. Keep unvalidated coverage visible in release evidence.
- **CUDA redistribution:** assign a release owner to check exact NVIDIA toolkit,
  static library and notice terms at each version change. This blocks publication
  independently of successful builds and performance.
- **Benchmark coverage:** choose representative CPUs, memory bandwidth classes,
  GPUs, model architectures, quantizations and prompt profiles. Until comparable
  evidence exists, report static preference as a heuristic, never as a speed claim.
