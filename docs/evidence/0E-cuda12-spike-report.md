# 0E — CUDA 12 build spike: evidence report

Workstream **0E** (CUDA 12 broad-SM driver-dependent `llama-server` spike),
Phase 0 / ARCHITECTURE.md §11 task 0E. Proves that a **static-cuBLAS,
network-free CUDA 12 build** of `llama-server` (upstream `b13449`) is
reproducible in a pinned builder container, passes the `verify-elf`
driver-dependent gate, and performs **real GPU inference on an NVIDIA
GeForce RTX 3090** inside a bare `ubuntu:22.04` runtime container with
**zero CUDA toolkit installed**.

Date: 2026-12-18 · Host: NixOS x86_64, RTX 3090 (driver 620.85.02),
Docker 29.10.1 (CDI enabled) · All Nix/validation commands run via
`nix develop --command ...` / `nix flake check` per AGENTGUIDE.md §2.

**Publication status: HOLD.** `docs/licensing/publish-status.json`
`llama.cpp/cuda12` remains `HOLD` pending owner sign-off of NVIDIA EULA
Attachment A for the CUDA 12.8.1 toolkit (see
`docs/licensing/redistribution-review.md` §5.3). Nothing in this spike
changes that; the artifacts under `build/out/` (gitignored) are for
internal proof only.

## 1. Pinned upstream identity

| Field | Value |
| --- | --- |
| Repo | `https://github.com/ggml-org/llama.cpp.git` |
| Tag | `b13449` |
| Commit | `0e66caddc718cfabf35b7c04c4097a8cfa26eb4e` |
| Submodules | none at this commit |
| License files | `LICENSE` (MIT), `licenses/LICENSE-jsonhpp`, `licenses/LICENSE-shaderc` — match `package.license_files` in `recipes/llama.cpp/cuda12.toml` |

Source cloned once to `/tmp/opencode/llama.cpp-cuda-b13449`, HEAD verified,
used for all builds via `build-engine.sh --source-dir` (harness re-verifies
HEAD + tree cleanliness). Clone removed after the spike; staged outputs
remain under `build/out/` (gitignored, never committed).

## 2. Base image pinning (real digest, never invented)

| Field | Value |
| --- | --- |
| Base image | `nvidia/cuda:12.8.1-devel-ubuntu22.04` |
| Resolved digest | `nvidia/cuda@sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97` |
| Resolution method | `docker inspect --format='{{index .RepoDigests 0}}'` on the pulled tag |
| Pinned as | `ARG CUDA_BASE_IMAGE` default in `build/toolchains/cuda12-ubuntu2204.Dockerfile` |

Ubuntu 22.04 base → glibc 2.35, which defines the `glibc_min = "2.35"` /
`--glibc-max 2.35` baseline (oldest-supported-distro rule, ARCHITECTURE.md
§5).

## 3. Builder container

`build/toolchains/cuda12-ubuntu2204.Dockerfile` builds the compile-only
image `llm-manager-cuda12-builder`:

| Field | Value |
| --- | --- |
| Builder image (final) | `llm-manager-cuda12-builder@sha256:4acbda100889f0e68e19772420193e28e7824f2c5e7a5a639e201d4b88ae843f` |
| First (pre-fix) digest | `llm-manager-cuda12-builder@sha256:48bd2917314ce62ca827ecc6c75641264b34f28dbee590937cf505bc3f1f7164` (superseded — see §6 bug B3) |
| Recipe `build.image` | the final digest above (local `name@sha256:` resolution verified working on Docker 29) |
| Entrypoint | reset to `ENTRYPOINT []` (see §6 bug B3) |

### Toolchain record (recorded in `meta.json` provenance)

| Component | Version |
| --- | --- |
| CMake | 3.22.1 |
| Ninja | 1.10.1 |
| gcc/g++ | 11.4.0 (Ubuntu 11.4.0-1ubuntu1~22.04) |
| nvcc | V12.8.93 (CUDA 12.8.1) |
| cuda-cudart-dev | 12.8.90-1 |
| libcublas-dev | 12.8.4.1-1 |
| glibc | 2.35 |
| binutils | 2.38 |
| flake.lock SHA-256 | `74cfd17a44fa1551431adb5a1c37478329068c868ac069931c2086285a81e2e1` |

### Static CUDA library provenance (redistribution checklist input, §5.3)

The static archives linked into the binary live inside the pinned image at
`/usr/local/cuda/lib64/`:

| Archive | Size (bytes) | SHA-256 |
| --- | --- | --- |
| `libcudart_static.a` | 1,373,394 | `548012438f65d00ecc28c30bd4a11ca6b090cc8773a990174ccc33e0b81aa966` |
| `libcublas_static.a` | 178,727,190 | `8740a87ca3eb43c14e68556fd97ad0a31368f1dc5fcea31ea58dd9c99106800d` |
| `libcublasLt_static.a` | 1,089,740,204 | `93e311fe6e0acbcb7a57c870bdb9c9d3f68ee7ffa662a98153215b70b66f2749` |

These sizes explain the ~1.0 GiB binary: cublasLt alone contributes ~1.04 GB
of static archive content. They are the exact artifacts the owner must
assess under NVIDIA EULA Attachment A before any public redistribution.

## 4. Recipe and build flags

`recipes/llama.cpp/cuda12.toml` (revision 1, variant `cuda12`, mode
`build`, driver `cmake`). Flag rationale (full text in the recipe's
header comments):

| Flag | Reason |
| --- | --- |
| `-DGGML_CUDA=ON` | the CUDA backend |
| `-DGGML_STATIC=ON` | upstream `ggml/src/ggml-cuda/CMakeLists.txt` then links `CUDA::cudart_static CUDA::cublas_static CUDA::cublasLt_static` (verified at the pinned commit) → no CUDA shared libs in DT_NEEDED |
| `-DBUILD_SHARED_LIBS=OFF` | everything static |
| `-DGGML_BACKEND_DL=OFF` | no runtime backend loading |
| `-DGGML_NATIVE=OFF` | build-host GPU never leaks into the artifact (also forced OFF by `SOURCE_DATE_EPOCH`, see §8) |
| `-DGGML_OPENMP=OFF` | GCC OpenMP would link shared `libgomp.so.1` (not allowlisted); ggml's pthreads threadpool covers scheduling (same rationale as `cpu-avx2.toml`) |
| `-DGGML_CUDA_NCCL=OFF` | NCCL defaults ON upstream; would link `libnccl.so.2` if present |
| `-DCMAKE_CUDA_ARCHITECTURES=75;80;86;89;90` | broad SM coverage: 7.5 Turing, 8.0 A100, 8.6 Ampere consumer (RTX 3090), 8.9 Ada, 9.0 Hopper. No suffix ⇒ each target compiles as BOTH SASS and forward-compatible PTX, so `ptx_targets == sm_targets` |
| `-DCMAKE_CUDA_RUNTIME_LIBRARY=Static` | static cudart |
| `-DLLAMA_BUILD_TESTS=OFF`, `-DLLAMA_BUILD_EXAMPLES=OFF`, `-DLLAMA_BUILD_SERVER=ON` | only `llama-server` |
| `-DLLAMA_OPENSSL=OFF` | cpp-httplib would otherwise link `libssl.so.3`/`libcrypto.so.3` (not allowlisted); model download is not a server requirement |
| `-DLLAMA_USE_PREBUILT_UI=OFF` | never fetch UI assets from the HF bucket (network-free compile; `--no-webui` at runtime) |
| `-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc` | keeps `libstdc++.so.6`/`libgcc_s.so.1` out of DT_NEEDED |

Network-free compile audit: `LLAMA_USE_PREBUILT_UI=OFF` stubs the UI
download path; `GGML_CUDA_CCCL_VERSION` is empty by default (no
FetchContent); no other upstream fetch triggers fire at configure time
(configure ran to completion; the container had no network requirement —
the build itself ran with `--network=none` semantics per the cmake driver's
container policy).

## 5. Build execution

Command (foreground, generous timeout):

```
taskset -c 0-15 nix develop --command bash scripts/build-engine.sh \
  recipes/llama.cpp/cuda12.toml \
  --source-dir /tmp/opencode/llama.cpp-cuda-b13449 \
  --out-dir build/out
```

- `taskset -c 0-15` caps the driver's `-j $(nproc)` at 16: 32 parallel
  `nvcc` processes on the fattn/mmq template instances could exceed ~41 GB
  free RAM (observed peak with 32 jobs approaches OOM territory).
- Result: **363/363 targets compiled, `llama-server` linked**, wall time
  **16m47s** on 16 cores.
- `verify-elf` gate ran automatically inside the pipeline and **PASSED**
  (see §7).
- Staged package published at `build/out/llama.cpp/cuda12/b13449-r1/`:
  `llama-server`, `meta.json`, `manifest.unsigned.json`, `licenses/`
  (`LICENSE`, `LICENSE-jsonhpp`, `LICENSE-shaderc`).

## 6. Bugs found and fixed (all minimal, all flagged)

### B1 — `build/drivers/cmake.sh` missing `--target` (fixed; sanctioned minimal-bug case)

Line 327 emitted `cmake --build /build <target> -j N` **without**
`--target`, so any recipe with `targets = [...]` failed after a full
successful compile ("cmake driver: ERROR"). Fixed to
`cmake --build /build --target <target> -j N`. First build attempt proved
configure + full compile succeed; the failure was purely this line.
**Flagged per workstream rules: this file was touched.**

### B2 — `nix/scripts/verify-elf.sh` GLIBC version comparison (fixed)

The gate compared `GLIBC_<ver>` strings **with** the prefix against the
bare `--glibc-max` value via `sort -V`. Since `sort -V` orders
letter-initial strings after digit-initial ones, **every** required
version was reported as exceeding the limit — the gate rejected 100% of
legitimate driver-dependent binaries (observed: `GLIBC_2.32 exceeds
--glibc-max 2.35`, which is numerically false). Fixed by stripping the
`GLIBC_` prefix before comparison (comment in-script records the 0E
finding). The existing unit tests only exercised FAIL paths for
driver-dependent binaries, so the positive comparison path had never been
tested — consistent with a latent bug. Post-fix: the 0E binary PASSes
(max GLIBC 2.34 ≤ 2.35).

### B3 — NVIDIA base-image ENTRYPOINT banner corrupted provenance probes (fixed in builder Dockerfile)

`nvidia/cuda` images ship `ENTRYPOINT
["/opt/nvidia/nvidia_entrypoint.sh"]`, which prints the DL-container
license banner to **stdout** before exec'ing the command. The cmake
driver's toolchain-provenance probes
(`docker run ... bash -ec 'c++ --version ...' | head -n 1`) captured the
banner's blank first line instead of the version line, producing empty
`meta.json` provenance and a driver error. Fixed by adding
`ENTRYPOINT []` to the builder Dockerfile: GPU/driver setup is irrelevant
for a network-free **compile** container, and deterministic stdout is
required for provenance. (The runtime inference proof runs in a bare
`ubuntu:22.04`, not in this image.) Builder digest changed accordingly
(§3).

### Finding F1 — cleanup trap fails on root-owned container files (NOT fixed; handed to 0C)

Container builds run as root, so files written into the host-mounted build
work dir under `/tmp/nix-shell.*` are root-owned; the host user cannot
`rm -rf` them and the post-success cleanup trap exits non-zero **after**
the staged package was already published (observed: `BUILD_EXIT=1` with
`verify-elf: PASS` and `staged package published at:` both in the log).
Workaround used here: delete via a throwaway root container
(`docker run --rm -v <dir>:/cleanup alpine rm -rf ...`). This is a
harness/0C concern (work-dir ownership or cleanup), not a build failure;
flagged for the next workstream.

## 7. ELF linkage verification

Binary: `build/out/llama.cpp/cuda12/b13449-r1/llama-server`
SHA-256 `7c37c964587f6d5e559e3ce33d7e07f4f0c871add39a811b3f1bce030d225b48`,
size **1,089,339,456 bytes** (1.014 GiB).

`readelf -d` DT_NEEDED — exactly four entries, all allowlisted for
class `driver-dependent` / backend `cuda`:

```
libcuda.so.1          (NVIDIA driver interface — the allowed driver boundary;
                       CUDA::cuda_driver links the stub, the real
                       libcuda.so.620.85.02 resolves from the host at runtime)
libm.so.6
libc.so.6
ld-linux-x86-64.so.2
```

Zero occurrences of: `libstdc++`, `libgcc_s`, `libgomp`, `libnccl`,
`libssl`, `libcrypto`, `libcudart`, `libcublas`, `libcublasLt` — every
CUDA compute/runtime library is statically linked.

Other checks:

| Check | Result |
| --- | --- |
| PT_INTERP | `/lib64/ld-linux-x86-64.so.2` (standard; no `/nix/store` interpreter) |
| RPATH/RUNPATH | none |
| `/nix/store` strings in ELF | 0 |
| Max required GLIBC symbol version | **2.34** (≤ 2.35 limit) |

Explicit gate run (identical to the pipeline's automatic run):

```
$ nix develop --command verify-elf --class driver-dependent --backend cuda \
    --glibc-max 2.35 --arch x86_64 build/out/llama.cpp/cuda12/b13449-r1/llama-server
verify-elf: PASS class=driver-dependent backend=cuda arch=x86_64
  DT_NEEDED entries: 4
  PT_INTERP: /lib64/ld-linux-x86-64.so.2
  max required GLIBC version: 2.34 (limit: 2.35)
```

## 8. Size and compression vs the 2 GiB GitHub Releases limit

| Metric | Bytes | % of raw |
| --- | --- | --- |
| Uncompressed binary | 1,089,339,456 | 100% |
| zstd level 3 (default) | 707,013,315 | 64.9% |
| zstd `--ultra -19` | 656,377,638 | 60.3% |
| GitHub limit | 2,147,483,648 | — |

**PASS at every compression level** — even the raw binary is under 2 GiB.
The cublasLt static archive (§3) is the dominant contributor; if a future
release needs more headroom, `-DCMAKE_CUDA_ARCHITECTURES` trimming (fewer
SM targets) or stripping debug sections are the levers, not compression.

Note on `meta.json` provenance: `source_date_epoch = 0` is exported by
`build-engine.sh`, which makes ggml set `GGML_NATIVE_DEFAULT=OFF` →
`INS_ENB=OFF` → CPU backend baseline `x86_64` only. For this CUDA variant
that is the desired portable fallback (the GPU code paths are governed by
`CMAKE_CUDA_ARCHITECTURES`, not by host CPU features), but it means the
CPU-side fallback ops carry no ISA extensions — documented here for the
record.

## 9. Real RTX 3090 inference proof (bare ubuntu:22.04, zero CUDA toolkit)

Runtime container: `ubuntu@sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f`
(bare `ubuntu:22.04` — **no CUDA toolkit, no NVIDIA userspace** except the
CDI-injected driver library). Mounts: ONLY the built binary
(`/opt/llama-server:ro`) and the model
`testdata/models/stories260K-f32.gguf` (`/model/stories260K-f32.gguf:ro`).

```
docker run -d --name cuda12-inference-proof3 \
  --network=host --device nvidia.com/gpu=all \
  -v <binary>:/opt/llama-server:ro \
  -v testdata/models/stories260K-f32.gguf:/model/stories260K-f32.gguf:ro \
  ubuntu:22.04 \
  /opt/llama-server --model /model/stories260K-f32.gguf \
    --n-gpu-layers all --ctx-size 256 --no-webui \
    --host 127.0.0.1 --port 8399 -lv 5
```

(`--network=host` because the server binds 127.0.0.1; API tests run from
the host via `nix develop --command python3`.)

### 9.1 GPU offload evidence (server log, `-lv 5`)

```
I cmn  common_param:   - CUDA0   : NVIDIA GeForce RTX 3090 (24143 MiB, 520 MiB free)
I cmn  common_param:   - CPU     : AMD Ryzen 9 5950X 16-Core Processor (64207 MiB, ...)
I cmn  common_param: system_info: ... | CUDA : ARCHS = 750,800,860,890,900 | USE_GRAPHS = 1 | ...
I llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 3090) (0000:0b:00.0)
D load_tensors: layer   0 assigned to device CUDA0, is_swa = 0
D load_tensors: layer   1 assigned to device CUDA0, is_swa = 0
D load_tensors: layer   2 assigned to device CUDA0, is_swa = 0
D load_tensors: layer   3 assigned to device CUDA0, is_swa = 0
D load_tensors: layer   4 assigned to device CUDA0, is_swa = 0
D load_tensors: layer   5 assigned to device CUDA0, is_swa = 0
I load_tensors: offloading output layer to GPU
I load_tensors: offloading 4 repeating layers to GPU
I load_tensors: offloaded 6/6 layers to GPU
```

- `ARCHS = 750,800,860,890,900` confirms the baked-in SASS/PTX list from §4.
- **All 6/6 layers on CUDA0** — no silent CPU fallback. Generation ran at
  GPU speed (thousands of tok/s for the 256-token context; a CPU-only run
  of this model is orders of magnitude slower).
- Memory breakdown at shutdown: `CUDA0 (RTX 3090) 24143 MiB total,
  23627 MiB accounted` vs `Host: 0 MiB` — the model + KV cache + compute
  buffers all live in VRAM. The only CPU-mapped tensor is the token
  embedding (upstream mmap placement detail, not a layer fallback).
- Known upstream warning (informational, not a failure):
  `resolve_fused_ops: layer 0 is assigned to device CUDA0 but Flash
  Attention is assigned to device CPU` → FA disabled for this f32 model
  with `--ctx-size 256`; upstream behavior at this commit, unrelated to
  linkage.

### 9.2 API conformance (host-side test script, stdlib only)

| Endpoint | Result |
| --- | --- |
| `GET /health` | **200** `{"status":"ok"}` |
| `GET /v1/models` | **200**, model id `/model/stories260K-f32.gguf` |
| `POST /v1/chat/completions` (`stream:false`) | **200**, non-empty completion text |
| `POST /v1/chat/completions` (`stream:true`) | **200**, `Content-Type: text/event-stream`, 206 SSE chunks, `data: [DONE]` received |

Test script: `/tmp/opencode/0e-inference-test.py` (throwaway; exit 0 =
all checks passed). The model is a tiny fixture
(`stories260K-f32.gguf`, 1,185,376 bytes, sha256
`270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`), so
completion text is gibberish by design — the proof is HTTP 200 + non-empty
content + SSE termination, not semantic quality.

### 9.3 Zero-toolkit runtime evidence

`/proc/1/maps` of the running server — the complete set of mapped
`.so` files:

```
/nix/store/0l7rd961r03rs67759wcbwb39ns4slb3-nvidia-x11-620.85.02/lib/libcuda.so.620.85.02   ← CDI-injected HOST driver
/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2
/usr/lib/x86_64-linux-gnu/libc.so.6
/usr/lib/x86_64-linux-gnu/libdl.so.2
/usr/lib/x86_64-linux-gnu/libm.so.6
/usr/lib/x86_64-linux-gnu/libpthread.so.0
/usr/lib/x86_64-linux-gnu/librt.so.1
```

- Exactly the DT_NEEDED set from §7 (glibc pieces split across
  `libc/libm/libdl/libpthread/librt` on 2.35) plus the host driver.
- **No** `libcudart`, `libcublas`, `libcublasLt`, `libnccl`, `libcuda`
  from any toolkit — those are statically inside the binary.
- Inside the container: `ls /usr/local/cuda` → `No such file or
  directory` (exit 2). Zero CUDA toolkit present.
- The driver library arrives via Docker CDI
  (`--device nvidia.com/gpu=all` → `/nix/store/...-nvidia-x11-620.85.02/`
  path injected by the host's CDI spec), i.e. the runtime depends only on
  the **host driver**, exactly as the `driver-dependent` linkage class
  requires.

### 9.4 Clean shutdown

`docker stop -s SIGTERM -t 60` → server exited with **code 0**
(`docker wait` → 0); log tail shows orderly
`operator(): cleaning up before exit...` and memory-breakdown print.

## 10. Provenance records (staged package)

`meta.json` (excerpt): commit `0e66cadd...`, all 15 CMake args, container
digest `llm-manager-cuda12-builder@sha256:4acbda...`, tool versions
(§3), `flake_lock_digest 74cfd17a...`, `source_date_epoch 0`.

`manifest.unsigned.json` (key fields): `backend: "cuda"`,
`linkage: "driver-dependent"`, `toolkit_version: "12.8.1"`,
`min_driver_version: "525.60.13"` (CUDA 12.x minor-version-compatibility
minimum; full 12.8 features pair with ≥ 570.26 — host driver 620.85.02
far exceeds both), `sm_targets`/`ptx_targets` = `["75","80","86","89","90"]`,
`glibc_min: "2.35"`, `executable_sha256: 7c37c964...`,
`executable_size: 1089339456`, license files as listed in §1.

## 11. Validation suite (final state, all green)

Run after all edits were staged (per AGENTGUIDE.md §2):

| Check | Result |
| --- | --- |
| `validate-recipe.py recipes/llama.cpp/cuda12.toml` | exit 0 |
| `taplo check recipes/llama.cpp/*.toml` | exit 0 |
| `python3 -m unittest discover -s recipes/schema/v1 -v` | all pass |
| `python3 -m unittest discover -s build/tests -v` | all pass |
| `nix flake check` | all pass |
| `verify-elf` (explicit + pipeline) | PASS (§7) |

Frozen docs untouched: `ARCHITECTURE.md` + `AGENTGUIDE.md` remain
`-r--r--r--` with SHA-256 matching the flake.nix pins.
`docs/licensing/publish-status.json` `llama.cpp/cuda12` = **HOLD** (unchanged).

## 12. Files changed by this workstream

| File | Change |
| --- | --- |
| `recipes/llama.cpp/cuda12.toml` | new — the 0E recipe (§4) |
| `build/toolchains/cuda12-ubuntu2204.Dockerfile` | digest-pinned base ARG, nvcc in tool record, static-archive presence checks, `ENTRYPOINT []` reset (B3) |
| `build/toolchains/README.md` | 0E pinning workflow (DONE section) |
| `build/drivers/cmake.sh` | **bug fix B1** (`--target` flag; sanctioned minimal-bug case — flagged) |
| `nix/scripts/verify-elf.sh` | **bug fix B2** (GLIBC_ prefix strip before numeric compare — flagged) |
| `docs/evidence/0E-cuda12-spike-report.md` | this report |

Nothing else touched. `build/out/` stays on disk, gitignored, uncommitted.

## 13. Open items / handoff notes

1. **HOLD stands**: `llama.cpp/cuda12` publication requires owner sign-off
   of NVIDIA EULA Attachment A for the statically linked CUDA 12.8.1
   libraries (§3 table lists the exact archives + hashes the review must
   cover). See `docs/licensing/redistribution-review.md` §5.3.
2. **F1** (root-owned work-dir cleanup trap) → 0C.
3. B2's fix changes `verify-elf` behavior for ALL classes (the comparison
   was broken for every binary, so the fix only turns false FAILs into
   true PASSes); the unit-test suite still passes, but a positive-path
   driver-dependent unit test would be a cheap 0G follow-up.
4. `min_driver_version = "525.60.13"` is the CUDA 12.x
   minor-version-compatibility floor; if 0E graduates to a supported
   variant, decide whether to raise it to 570.26 (full CUDA 12.8 feature
   pairing) — the spike's proof host (620.85.02) satisfies either.