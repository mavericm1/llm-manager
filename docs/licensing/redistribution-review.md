# 0F — Redistribution & licensing review

Workstream **0F** (redistribution review), Phase 0. Type: **R** (research /
release review). Owner contract: `ARCHITECTURE.md` §6 ("Updates, rollback and
licensing"), §5 ("CUDA"), §11 task 0F, §12 ("CUDA redistribution").

Date: 2026-12-17 · Host: NixOS x86_64 · All commands run via
`nix develop --command ...` / `nix eval` / `nix flake check` per
`AGENTGUIDE.md` §2 (exact commands in §9).

**Scope.** Audit the actual staged CPU build dependencies and their licenses
(0D outputs), the CUDA 12 static-library redistribution position (0E gate),
and the test/verification model fixture; produce a publish/hold record, a
statically-linked component inventory with SPDX identifiers, a concrete 0H
packaging checklist, and reusable toolchain/runtime notice files under
`docs/licensing/notices/`.

**Scope clarification (owner-approved 2026-12-22): this review binds
redistribution acts — artifacts llm-manager builds and stages itself.** The
publish/hold statuses and the 0H hard gate (§8.3) govern `mode = "build"`
targets and the fixtures llm-manager packages. Upstream prebuilt binaries
consumed directly via `mode = "prebuilt"` are **outside this review's
redistribution scope**: per `ARCHITECTURE.md` §4 (Option 1 amendment), the
signed index points at verified official upstream release URLs with pinned
digests — "no self-compilation or re-hosting" — and `llmmgr` "downloads
directly from upstream **rather than redistributing**" (the
`recipe-schema.md` contract carries the same rule for `license_files` /
`upstream_license`). For such targets the engine license and any runtime
libraries bundled inside the upstream release (including NVIDIA CUDA
`.so`s under the CUDA Toolkit EULA) are the **licensor's/upstream's**
redistribution acts, and the user's acquisition of the upstream release is
the user's own act; the 0F redistribution review / 0H packaging HOLD do
not gate them. `docs/licensing/publish-status.json` nevertheless still
applies to **both** modes: every snapshot entry — including
`mode = "prebuilt"` ones — must be an explicit `PUBLISH` target there,
checked fail-closed before any entry is emitted or signed
(`build/release/prebuilt_artifacts.py`, `build/release/snapshot.py`,
`build/release/package.py`). Corroboration: every
`mode = "prebuilt"` target in `docs/licensing/publish-status.json` —
including `llama.cpp/prebuilt-cuda12` and `llama.cpp/prebuilt-cuda13` — is
`PUBLISH`, while only the llm-manager-built `llama.cpp/cuda12` is `HOLD`.
**Caveat:** if the owner ever mirrors or re-hosts an upstream archive from
llm-manager infrastructure, that target's posture changes to
redistribution and this review applies in full — keep prebuilt fetchers
pointed at the upstream release.

**Frozen-doc compliance.** `ARCHITECTURE.md` and `AGENTGUIDE.md` were not
modified (SHA-256 digests in `flake.nix` untouched; verified in §9).

---

## 1. Executive publish / hold table

| Target | Status | Basis |
| --- | --- | --- |
| `llama.cpp/cpu-generic` (b13449-r1, sha256 `e6af94f9…eca2748f`) | **PUBLISH** | All statically-linked components are MIT / Apache-2.0 / Unlicense / MIT-0 / public-domain or GPL-3.0-or-later **with** the GCC Runtime Library Exception v3.1 (eligibility conditions verified, §4). Notices to bundle: §8. |
| `llama.cpp/cpu-avx2` (b13449-r1, sha256 `b938a4ab…eab246837`) | **PUBLISH** | Identical component set to `cpu-generic` (same source commit, same toolchain; only ISA flags differ — verified by symbol audit, §3). |
| `llama.cpp/cuda12` | **HOLD** | 0E has not pinned an exact CUDA 12.x toolkit version or container digest; NVIDIA EULA/Attachment A terms for the **exact** version have not been reviewed by the project owner. No legal sign-off may be invented. Blocking checklist + release-owner sign-off procedure: §5. Per `ARCHITECTURE.md` §12, this blocks publication independently of build success. |
| `testdata/models/stories260K-f32.gguf` | **PUBLISH** (repo + CI use) | MIT provenance fully documented and verified (§6): converted in-repo from the MIT-licensed `karpathy/tinyllamas` checkpoint; `testdata/models/LICENSE` + `README.md` present; byte-identical to the (unlicensed, **not** redistributed) ggml-org reference. |

The eight `vllm/prebuilt-*` targets in `publish-status.json` are **PUBLISH** for signed metadata and manager-authored dependency locks only. Clients download uv, standalone CPython, the AMD Python helper and wheels from upstream providers under their respective terms. This entry grants no permission to mirror or redistribute the binaries.

Machine-readable status for the 0H hard gate (§8.3):

```json
{
  "schema": 1,
  "workstream": "0F",
  "generated": "2026-12-17",
  "note": "0H must refuse to package any target whose status is HOLD.",
  "targets": {
    "llama.cpp/cpu-generic": { "status": "PUBLISH" },
    "llama.cpp/cpu-avx2": { "status": "PUBLISH" },
    "llama.cpp/cuda12": {
      "status": "HOLD",
      "reason": "CUDA 12.x toolkit version unpinned; NVIDIA EULA/Attachment A not reviewed for the exact version",
      "unblock": "0E pins toolkit+image digest; release owner completes the sign-off checklist in docs/licensing/redistribution-review.md §5"
    },
    "testdata/models/stories260K-f32.gguf": { "status": "PUBLISH" }
  }
}
```

*(Embedded here rather than a standalone `docs/licensing/publish-status.json`
because `docs/licensing/` root is outside 0F's owned paths; the manager may
promote this block to a standalone file if 0H prefers to parse it directly.
See handoff notes.)*

---

## 2. Method and pinned inputs

Everything below was audited against the **actual staged artifacts** and the
**exact pinned sources**, not against documentation alone:

- Staged outputs: `build/out/llama.cpp/{cpu-generic,cpu-avx2}/b13449-r1/`
  (`llama-server`, `licenses/`, `meta.json`, `manifest.unsigned.json`).
- Upstream source: llama.cpp tag `b13449`, commit
  `0e66caddc718cfabf35b7c04c4097a8cfa26eb4e` (pinned in
  `recipes/llama.cpp/source.toml`), fetched as the GitHub tarball for that
  commit and cross-checked against the GitHub git-tree API.
- Toolchain (from `flake.lock`, nixpkgs rev
  `23bf3288d87fd6d46b0f2ef6e7050b770839f5d6`):
  - musl: `pkgs.pkgsStatic.musl` → `musl-static-x86_64-unknown-linux-musl-1.2.6`,
    source tarball `/nix/store/1j3vmqzmlbx2j10q0j061fqychxd7q4i-musl-1.2.6.tar.gz`.
  - GCC: `pkgs.pkgsStatic.stdenv.cc.cc` → GCC 16.2.0
    (`x86_64-unknown-linux-musl-gcc-wrapper-16.2.0`), source tarball
    `/nix/store/chw5kxp89wq3wkc37f6fr8wiw4yc7paj-gcc-16.2.0.tar.xz`;
    runtime archives in
    `/nix/store/mibhnc1b1slsk2pql6gcarxirgm9sm6n-x86_64-unknown-linux-musl-gcc-16.2.0-lib/`
    (`libgomp.a`, `libstdc++.a`) and the gcc package lib dir (`libgcc.a`).
- Linkage evidence: `nm` symbol audits of both staged executables (§3).

---

## 3. Statically-linked component inventory

Every component below was **verified present in the linked executables** by
symbol inspection (`nm` on both staged `llama-server` binaries; counts below
are for `cpu-generic`, with `cpu-avx2` deltas noted). The executables are
`statically linked, not stripped` ELF64 x86-64 with zero `DT_NEEDED` and no
`PT_INTERP` (0D §5 / 0G Gate 2), so everything linked is statically embedded.

| # | Component | Where it comes from | Linked evidence (symbol counts, cpu-generic) | SPDX expression | Copyright / notice source |
| --- | --- | --- | --- | --- | --- |
| 1 | **llama.cpp** (application: `src/`, `common/`, `tools/server`, `tools/mtmd`, `include/`) + **ggml** (in-tree) | pinned commit `0e66cadd…` | present throughout (e.g. `common_*`, `server_*`, `ggml_*` symbols) | `MIT` | root `LICENSE`: "Copyright (c) 2023-2026 The ggml authors" |
| 2 | **musl libc** 1.2.6 (nixpkgs build) | `libc.a` from `pkgsStatic.musl` | `__libc_start_main` ×1 (plus all libc internals) | `MIT` | `musl-1.2.6/COPYRIGHT`: "Copyright © 2005-2020 Rich Felker, et al." (verbatim: `docs/licensing/notices/musl-COPYRIGHT-1.2.6.txt`) |
| 3 | **libgcc.a** (GCC 16.2.0 compiler support) | gcc package lib dir | always linked in static GCC builds | `GPL-3.0-or-later WITH GCC-exception-3.1` | FSF; `libgcc2.c`: "Copyright (C) 1989-2026 Free Software Foundation, Inc." |
| 4 | **libstdc++.a** (GCC 16.2.0 C++ runtime) | `…gcc-16.2.0-lib/…/lib/libstdc++.a` | `__gxx_personality` ×3, `_ZSt*` ×24, `__cxa_*` | `GPL-3.0-or-later WITH GCC-exception-3.1` | FSF; per-file notices reference "COPYING3 and COPYING.RUNTIME" |
| 5 | **libgomp.a** (GCC 16.2.0 OpenMP; `GGML_OPENMP=ON`) | `…gcc-16.2.0-lib/…/lib/libgomp.a` | `GOMP_parallel` ×18 | `GPL-3.0-or-later WITH GCC-exception-3.1` | FSF; `libgomp/libgomp.h`: "Copyright (C) 2005-2026 Free Software Foundation, Inc." |
| 6 | **Wuffs** (image codecs: PNG/JPEG/GIF/BMP; used by `tools/mtmd`) | `vendor/wuffs/` (`wuffs-v0.4.c`, `wuffs-image.c`) | `wuffs_*` ×740 (cpu-avx2: ×761 — wuffs SIMD enabled there) | `(MIT OR Apache-2.0)` — dual-licensed, verbatim `vendor/wuffs/LICENSE` | "Copyright 2023 The Wuffs Authors" |
| 7 | **miniaudio** v0.11.26, including embedded **dr_flac** 0.13.4 and **dr_wav** (audio decode; used by `tools/mtmd`) | `vendor/miniaudio/miniaudio.h` (single-header; dr_flac/dr_wav embedded inside) | `ma_dr_flac_*` ×57 (plus `ma_*` audio API) | `(Unlicense OR MIT-0)` — author's choice; verbatim dual notice: `docs/licensing/notices/miniaudio-dual-license-notice.txt` | "David Reid"; MIT-0 option: "Copyright 2026 David Reid"; public-domain option: Unlicense text |
| 8 | **cpp-httplib** (HTTP server/client; used by `common/` download/HF-cache and `tools/server`) | `vendor/cpp-httplib/httplib.h` | `httplib::*` symbols (guard vars, `Server::builtin_methods`, digest-auth `sha1`) | `MIT` | verbatim `vendor/cpp-httplib/LICENSE`: "Copyright (c) 2017 yhirose" |
| 9 | **nlohmann/json** 3.12.0 (`json_abi_v3_12_0` ABI) | `vendor/nlohmann/json.hpp` (+ llama.cpp-local `json-deep-nesting.patch`; still MIT) | `nlohmann::json_abi_v3_12_0::*` (cpu-avx2: ×171) | `MIT` | covered by staged `licenses/LICENSE-jsonhpp`: "Copyright (c) 2013-2025 Niels Lohmann" (same MIT text; `json.hpp` header carries `SPDX-License-Identifier: MIT`) |
| 10 | **sheredom/subprocess.h** (subprocess spawning; used by `common/subproc.h`, `tools/server`, `tools/mtmd`) | `vendor/sheredom/subprocess.h` | `subprocess_create` ×2, `subprocess_create_ex`, `subprocess_join` | `Unlicense` (public-domain dedication; verbatim: `docs/licensing/notices/sheredom-subprocess-unlicense.txt`) | no copyright line (public-domain dedication) |
| 11 | **vendor/hash**: `sha256.c` (Igor Pavlov SHA-256) + `rotate-bits.h` (macro header, compiled as part of `sha256.c`) | `vendor/hash/` (CMake target `vendor-hash`) | `hash_sha256*` ×3, `sha256_init` ×1 | `sha256.c`: public domain ("2010-06-11 : Igor Pavlov : Public domain", verbatim `vendor/hash/sha256/LICENSE`) → `LicenseRef-public-domain`; `rotate-bits.h`: `MIT` ("Copyright (c) 2021 William Casarin", `vendor/hash/rotate-bits/LICENSE.md`) | as stated |

### Present in the source tree / build graph but NOT linked into the executables

Verified by absence of symbols (`xxh*` ×0, standalone `sha1_*` ×0, no
`shaderc`/SPIR-V symbols, no UI assets):

| Component | Why not linked | License (for the record) |
| --- | --- | --- |
| `vendor/hash/xxhash.c` (xxHash) | compiled into the `vendor-hash` static lib but no symbol referenced by the final link (archive member not pulled in) | `BSD-2-Clause` ("Copyright (c) 2012-2021 Yann Collet", `vendor/hash/xxhash/LICENSE`) |
| `vendor/hash/sha1/sha1.c` | same (the only `sha1` symbols in the binary are httplib's internal digest-auth SHA-1) | public domain ("SHA-1 in C, By Steve Reid … 100% Public Domain") |
| ShaderC / SPIRV-Tools | only used by `ggml/src/ggml-vulkan`; `GGML_VULKAN` defaults **OFF** (`ggml/CMakeLists.txt:225`) and is not enabled by either CPU recipe | `Apache-2.0` (staged `licenses/LICENSE-shaderc` — bundled anyway by the recipes; harmless, see §7 gap 2) |
| `ui/` web UI + its vendored libs | `LLAMA_BUILD_UI` defaults OFF; `LLAMA_USE_PREBUILT_UI=OFF` in both recipes | not applicable to these artifacts |
| `gguf-py/` | Python package, not part of the C++ build | MIT (not linked) |

### Toolchain patch state (provenance, no license impact)

- **musl 1.2.6** as built by nixpkgs carries 4 patches (from
  `pkgs.pkgsStatic.musl.patches`): `300-relative.patch` (Makefile install-path
  packaging fix), `CVE-2026-6042` (iconv gb18030 decoder fix, Rich Felker),
  `CVE-2026-40200` (qsort leonardo heap-corruption fix, Rich Felker),
  `CVE-2026-107891` (regex `regcomp` int-overflow fix, Szabolcs Nagy). All are
  upstream musl fixes backported by nixpkgs; the license remains MIT. Record
  as "musl 1.2.6 (nixpkgs, 4 patches)" in provenance/SBOM `sourceInfo`.
- **GCC 16.2.0** as built by nixpkgs carries packaging/backport patches
  (from `pkgs.pkgsStatic.stdenv.cc.cc.patches`): `gcc-12-no-sys-dirs.patch`,
  `13/no-sys-dirs-riscv.patch`, `13/mangle-NIX_STORE-in-__FILE__.patch`,
  `ppc-musl.patch`, `cfi_startproc-reorder-label-14-1.diff`,
  `16/loongarch-fix-miscompile-of-both_non_zero.patch`, and
  `ng/16/libgomp/uid-buffer-size.patch` (libgomp `snprintf` buffer-size fix by
  John Ericson). None changes code generation for the linked program; the
  Runtime Library Exception's definition of "GCC" explicitly includes GCC
  "with or without modifications" (§4).
- **nixpkgs metadata caveat:** `pkgsStatic.musl.meta.license` = MIT (matches);
  `pkgsStatic.stdenv.cc.cc.meta.license` = "GNU General Public License v3.0 or
  later" — nixpkgs does **not** encode the runtime-library exception in gcc's
  meta. SBOMs must use `GPL-3.0-or-later WITH GCC-exception-3.1` for the three
  runtime archives, not the nixpkgs meta string alone.

---

## 4. GCC Runtime Library Exception v3.1 — eligibility analysis

The three GCC runtime archives (`libgcc.a`, `libstdc++.a`, `libgomp.a`) are
**GPL-3.0-or-later** with the **GCC Runtime Library Exception v3.1**
(`COPYING.RUNTIME`, verbatim text bundled as
`docs/licensing/notices/gcc-runtime-library-exception-3.1.txt`, SHA-256
`9d6b43ce4d8de0c878bf16b54d8e7a10d9bd42b75178153e3af6a815bdc90f74`).

**Is `libgomp.a` covered under the exception?** Yes. The exception applies to
any "Runtime Library" file bearing the copyright holder's notice that it is
governed by GPLv3 along with the Exception. Verified in the pinned GCC 16.2.0
source tree:

- `libgomp/libgomp.h` and the libgomp sources carry "GNU General Public
  License … either version 3, or (at your option) any later version" plus the
  Runtime Library Exception notice (the exception text appears in libgomp
  source files, e.g. `parallel.c`, `work.c`, `omp_lib.h.in`);
- `libstdc++-v3` sources carry the notice "…permissions described in the GCC
  Runtime Library Exception, version 3.1 … see the files COPYING3 and
  COPYING.RUNTIME respectively";
- `libgcc` sources carry the FSF GPL notice (e.g. `libgcc2.c`: "Copyright (C)
  1989-2026 Free Software Foundation, Inc.").

**Eligibility conditions (exception §0–§1), applied to this project:**

1. *Runtime Library bears the exception notice* — verified above for all three
   archives. ✔
2. *Eligible Compilation Process* — the exception defines "GCC" as "a version
   of the GNU Compiler Collection, **with or without modifications**, governed
   by version 3 (or a specified later version) of the GNU General Public
   License", and a process is "Eligible" if "done using GCC, alone or with
   other GPL-compatible software". The artifacts were compiled with
   `x86_64-unknown-linux-musl-g++ (GCC) 16.2.0` (nixpkgs). nixpkgs' GCC
   patches (§3) are modifications *of GCC itself*, which the definition
   explicitly accommodates; no non-GPL-compatible software transformed GCC
   intermediate representations. ✔
3. *Target Code* — `llama-server` is the output of the Compilation Process for
   a real target architecture, combining the Runtime Libraries with
   Independent Modules (llama.cpp/ggml MIT, musl MIT, and the permissive
   vendored components of §3). ✔
4. *Propagation under terms of your choice* — exception §1 permits conveying
   the combination "under terms of your choice, consistent with the licensing
   of the Independent Modules", provided all Target Code was generated by
   Eligible Compilation Processes. ✔
5. *No redistribution of modified Runtime Library sources by this project* —
   the project does not modify or redistribute libgcc/libstdc++/libgomp
   sources; the nixpkgs libgomp buffer-size patch is part of the toolchain
   build, and the resulting object code is linked into Target Code covered by
   the exception. ✔

**Conclusion.** Static linking of `libgcc.a`/`libstdc++.a`/`libgomp.a` into
the MIT-licensed `llama-server` and redistributing the result does **not**
subject the application code to GPLv3. The artifacts must still carry:
the GPL-3.0 text (the libraries' own license), the exception text, and the
attribution notice `docs/licensing/notices/NOTICE-gcc-runtime-libraries.md`.
SPDX expression for the runtime-library packages and for the binary's
aggregate expression: `GPL-3.0-or-later WITH GCC-exception-3.1`.

---

## 5. CUDA 12 static-library redistribution — explicit HOLD (0E gate)

**Status: HOLD.** No publish decision may be made for `llama.cpp/cuda12`
until all of the following are true. This section deliberately contains **no
legal sign-off and no guessed EULA text**: the governing terms are
version-specific, and the exact CUDA 12.x toolkit version is not yet pinned.

### 5.1 Current state (facts, not conclusions)

- `build/toolchains/cuda12-ubuntu2204.Dockerfile` (0N baseline) references the
  **mutable** tag `nvidia/cuda:12.6.3-devel-ubuntu2204` and explicitly states
  that workstream **0E must pin the exact image digest** before any release
  build ("Never invent or hand-copy a digest").
- No `cuda12` recipe exists yet (`recipes/llama.cpp/` contains only
  `source.toml`, `cpu-generic.toml`, `cpu-avx2.toml`, `patches/`).
- The planned static linkage is `libcudart_static.a`, `libcublas_static.a`,
  `libcublasLt_static.a` (Dockerfile lines 81–93; `ARCHITECTURE.md` §5
  "CUDA"), which would be embedded in a `driver-dependent` ELF.

### 5.2 Governing documents (to be checked for the *exact* pinned version)

- **CUDA Toolkit Supplement to Software License Agreement for NVIDIA Software
  Development Kits** (the CUDA EULA), current version:
  <https://docs.nvidia.com/cuda/eula/index.html> — §2.2 "Distribution" states
  the distributable portions of the SDK are listed in **Attachment A
  (Redistributable Software List)**; version-specific EULAs are archived at
  `https://docs.nvidia.com/cuda/archive/<version>/eula/` (e.g. 12.6.2).
- The **notices** required by that version's EULA/Attachment A (typical
  NVIDIA practice: copyright/acknowledgment text that must accompany
  redistributions; the exact required text is version-specific and must be
  taken from the pinned toolkit's EULA, not from memory or from another
  version).
- `ARCHITECTURE.md` §12: "CUDA redistribution: assign a release owner to check
  exact NVIDIA toolkit, static library and notice terms at each version change.
  This blocks publication independently of successful builds and performance."

### 5.3 Release-owner sign-off checklist (required before cuda12 may leave HOLD)

1. **Pin (0E):** exact CUDA 12.x toolkit version and container image digest;
   record the exact versions/builds of `libcudart_static.a`,
   `libcublas_static.a`, `libcublasLt_static.a` inside the pinned image
   (e.g. `nvcc --version`, package/`.a` provenance from the image).
2. **Obtain the version-exact EULA + Attachment A** for that toolkit version
   (from `docs.nvidia.com/cuda/archive/<ver>/eula/` or the EULA/notice files
   shipped inside the pinned toolkit/container), and record the URL/paths and
   retrieval date.
3. **Verify Attachment A lists the three static libraries** (Linux) as
   redistributable for that exact version; record the Attachment A rows.
4. **Verify static linkage is permitted** by that version's EULA terms; record
   the clause references. (Do not assume across versions.)
5. **Identify and bundle the required notices** for that version (exact text
   from the EULA/Attachment A/toolkit notice files); add them to the artifact
   bundle list (§8.1) and to the SBOM (`licenseComments`/notice files).
6. **Confirm no other NVIDIA components** are pulled into the final ELF
   (e.g. via `ldd`/symbol audit of the staged `llama-server` cuda build):
   only the three static libs + system/driver interface may be present;
   `verify-elf --class driver-dependent --backend cuda` must pass (0G).
7. **Record the sign-off:** append a dated entry to this document (§5.4) with
   toolkit version, EULA URL, Attachment A verification result, required
   notices bundled, signer name, and date. Only then flip the target status to
   PUBLISH in the §1 table and the §8.3 gate block.
8. **0H hard gate:** until step 7 is done, 0H must refuse to package
   `llama.cpp/cuda12` (§8.3).

### 5.4 Sign-off log

*(empty — no sign-off exists yet; this is the HOLD record)*

| Date | Toolkit version | EULA source | Attachment A verified | Notices bundled | Signed by |
| --- | --- | --- | --- | --- | --- |
| — | — | — | — | — | — |

---

## 6. Test & verification model fixture audit — PASS

`testdata/models/stories260K-f32.gguf` (1,185,376 bytes, SHA-256
`270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`), used by
the 0G gates as the real-inference payload.

Provenance chain (from `testdata/models/README.md`, re-verified here):

1. **Source:** `karpathy/tinyllamas` on Hugging Face
   (`https://huggingface.co/karpathy/tinyllamas`), upstream HF commit
   `0bd21da7698eaf29a0d7de3992de8a46ef624add`; files used:
   `stories260K/stories260K.bin` (1,056,540 bytes,
   SHA-256 `b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696`)
   and `stories260K/tok512.model` (7,645 bytes, SHA-256
   `dfff07d929db979913f166ec94a6f5ecad4c70cfed8eb5c9cbe7e464455e46f5`).
2. **License:** upstream repo declares `license: mit` in its README
   frontmatter (the upstream repo bundles no LICENSE file); this repo carries
   the canonical MIT text as `testdata/models/LICENSE` (SHA-256
   `e87b912002f04cdfa837eaf7f70548ab79b9cb62a285495edf575f3da875aec4`),
   copyright line "Copyright (c) 2023 Andrej" following the author's
   convention in the related `karpathy/llama2.c` repository.
3. **Conversion:** deterministic, stdlib-only in-repo converter
   (`build/verification/convert-stories260k.py`); every output byte derives
   from the two MIT-licensed inputs or the converter.
4. **Reference check:** output is byte-identical to the ggml-org reference
   test model (`ggml-org/test-model-stories260K`), which is **unlicensed and
   not redistributed** — the committed bytes come solely from the MIT
   karpathy inputs.

**Verdict: PASS for repo and CI use.** MIT permits use, modification and
redistribution provided the copyright/permission notice accompanies copies;
the fixture is used in-repo and in CI (0G), and if it were ever redistributed
the bundled `testdata/models/LICENSE` satisfies the notice requirement. No
action needed. (Note: the fixture is *not* part of any engine artifact bundle
— engine packages ship the executable + notices + SBOM only.)

---

## 7. Gaps discovered (flagged for manager review — 0F did not edit `recipes/`)

1. **`license_files` in `recipes/llama.cpp/{cpu-generic,cpu-avx2}.toml` is
   incomplete for the vendored components that are actually linked into the
   binaries.** The recipes list only `LICENSE`, `licenses/LICENSE-jsonhpp`,
   `licenses/LICENSE-shaderc` (0D confirmed these exist upstream and match).
   Missing notices for **linked** components:
   - `vendor/wuffs/LICENSE` — Wuffs is linked (`wuffs_*` symbols; image
     decoding via mtmd). Dual MIT/Apache-2.0 text. **Gap.**
   - `vendor/cpp-httplib/LICENSE` — cpp-httplib is linked (HTTP server,
     downloads). MIT text. **Gap.**
   - `vendor/hash/sha256/LICENSE` (public-domain dedication) and
     `vendor/hash/rotate-bits/LICENSE.md` (MIT) — linked via `vendor-hash`.
     **Gap** (both files are one-liners/short).
   - `vendor/miniaudio/miniaudio.h` and `vendor/sheredom/subprocess.h` have
     **no separate upstream license files** — their notices are embedded in
     the headers. 0F has extracted the verbatim notice texts into
     `docs/licensing/notices/` (`miniaudio-dual-license-notice.txt`,
     `sheredom-subprocess-unlicense.txt`) so 0H can bundle them without a
     recipe change.
   **Recommendation (manager/0A decision):** either extend `[package].
   license_files` in the next recipe revision with the four upstream files
   above, or have 0H bundle the `docs/licensing/notices/` extracts alongside
   the staged `licenses/`. Either way the SBOM (§8.2) must list every
   component. 0F did not touch `recipes/`.
2. **`licenses/LICENSE-shaderc` is bundled but ShaderC is not compiled into
   the CPU binaries** (`GGML_VULKAN` defaults OFF; §3). Bundling an unused
   Apache-2.0 notice is harmless/conservative; keep it (it will be needed for
   a future `vulkan` variant). Informational only.
3. **nixpkgs gcc `meta.license` omits the runtime-library exception** (§3).
   Informational: SBOMs must use
   `GPL-3.0-or-later WITH GCC-exception-3.1` for libgcc/libstdc++/libgomp.
4. **musl is nixpkgs-patched** (3 CVE backports + 1 packaging fix, §3): the
   artifact's libc is "musl 1.2.6 (nixpkgs, patched)", not vanilla upstream
   1.2.6. Record in provenance and SBOM `sourceInfo`. No license impact.
5. **libgomp is nixpkgs-patched** (`uid-buffer-size.patch`, §3): modified
   runtime-library object code linked into Target Code; the exception covers
   propagation (§4). No license impact; documented in
   `NOTICE-gcc-runtime-libraries.md`.

---

## 8. 0H packaging checklist (concrete)

### 8.1 Exact files to bundle in each CPU artifact `.tar.zst`

Staged `licenses/` (already produced by the harness — keep):

- `licenses/LICENSE` (llama.cpp MIT, SHA-256
  `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`)
- `licenses/LICENSE-jsonhpp` (nlohmann/json MIT, SHA-256
  `c0d068392ea65358b798b8c165103560f06e9e3b38c4ab4e2d8810a7b931af86`)
- `licenses/LICENSE-shaderc` (ShaderC/SPIRV-Tools Apache-2.0, SHA-256
  `41441f1c0fbb0da00f21c706a4a7ef1bc1e83327161520d59f7ae75eaef3b256` — not
  linked in CPU builds; bundled conservatively per the recipes)

Additional notices to bundle (from the pinned source tree at commit
`0e66cadd…` and from `docs/licensing/notices/`):

- `vendor/wuffs/LICENSE` (SHA-256
  `f8ac2c75e7f629a87565c80d61ff9fe5aa15cdea0bda997d52a4dc13fdbd19cb`)
- `vendor/cpp-httplib/LICENSE` (SHA-256
  `4b45cbe16d7b71b89ae6127e26e0d90a029198ca5e958ad8e3d0b8bbed364d8b`)
- `vendor/hash/sha256/LICENSE` (SHA-256
  `b81d0022ca6367918c67b57e9647d3513ee58809fd4b0ef0b3492f1356bced25`)
- `vendor/hash/rotate-bits/LICENSE.md` (SHA-256
  `ca0b44aec101afb6b46f4c39b23369fa06a64fb9c0add37c2689d702156fee55`)
- `docs/licensing/notices/musl-COPYRIGHT-1.2.6.txt`
- `docs/licensing/notices/gcc-runtime-library-exception-3.1.txt`
- `docs/licensing/notices/NOTICE-gcc-runtime-libraries.md`
- `docs/licensing/notices/miniaudio-dual-license-notice.txt`
- `docs/licensing/notices/sheredom-subprocess-unlicense.txt`
- GPL-3.0 full text (verbatim; e.g. `gcc-16.2.0/include/COPYING3` from the
  pinned GCC tarball or `https://www.gnu.org/licenses/gpl-3.0.txt`) — required
  because the runtime libraries are GPL-3.0-or-later (the exception relaxes
  Target-Code propagation only; §4).
- Optional but recommended for source-tree completeness:
  `vendor/hash/xxhash/LICENSE` (BSD-2-Clause) — component present in the
  build graph but not linked (§3).

Suggested bundle layout inside the archive:

```text
llama-server
licenses/
  LICENSE
  LICENSE-jsonhpp
  LICENSE-shaderc
  LICENSE-wuffs              # copy of vendor/wuffs/LICENSE
  LICENSE-cpp-httplib        # copy of vendor/cpp-httplib/LICENSE
  LICENSE-hash-sha256        # copy of vendor/hash/sha256/LICENSE
  LICENSE-hash-rotate-bits   # copy of vendor/hash/rotate-bits/LICENSE.md
  LICENSE-miniaudio          # docs/licensing/notices/miniaudio-dual-license-notice.txt
  LICENSE-sheredom-subprocess  # docs/licensing/notices/sheredom-subprocess-unlicense.txt
  NOTICE-gcc-runtime-libraries.md
  gcc-runtime-library-exception-3.1.txt
  musl-COPYRIGHT-1.2.6.txt
  GPL-3.0.txt
meta.json
manifest.unsigned.json
sbom.spdx.json               # §8.2
```

### 8.2 SPDX 2.3 JSON SBOM — exact fields to emit

Document-level (`spdxVersion: "SPDX-2.3"`):

- `SPDXID: "SPDXRef-DOCUMENT"`, `name`:
  `llm-manager-llama.cpp-<variant>-b13449-r1`,
  `documentNamespace`: stable per-artifact URI (include variant + executable
  SHA-256), `creationInfo`: `{ creators: ["Organization: llm-manager (0H release job)"], created: "<UTC ISO-8601>", licenseListVersion: "<current SPDX license list version>" }`,
  `dataLicense: "CC0-1.0"`.

Packages (one root + one per component; component packages use
`filesAnalyzed: false` per SPDX 2.3.1 §7.8.3 example 2 — they are represented
by their source, not by files in the archive):

| Package (SPDXID suffix) | `name` | `versionInfo` | `downloadLocation` | `licenseConcluded` | `licenseDeclared` | `copyrightText` |
| --- | --- | --- | --- | --- | --- | --- |
| `-llama-server` (root) | `llama-server` | `b13449-r1` | `NONE` (built artifact; see `meta.json` provenance) | aggregate expression (below) | `NOASSERTION` | `Copyright (c) 2023-2026 The ggml authors` + component notices |
| `-llama-cpp-src` | `llama.cpp` | `b13449` (`0e66caddc718cfabf35b7c04c4097a8cfa26eb4e`) | `git+https://github.com/ggml-org/llama.cpp.git@0e66caddc718cfabf35b7c04c4097a8cfa26eb4e` | `MIT` | `MIT` | `Copyright (c) 2023-2026 The ggml authors` |
| `-musl` | `musl` | `1.2.6` | `https://musl.libc.org/releases/musl-1.2.6.tar.gz` (nixpkgs-pinned tarball) | `MIT` | `MIT` | `Copyright © 2005-2020 Rich Felker, et al.` |
| `-gcc-runtime` | `gcc-runtime` (libgcc.a, libstdc++.a, libgomp.a) | `16.2.0` | nixpkgs gcc tarball (record URL) | `GPL-3.0-or-later WITH GCC-exception-3.1` | `GPL-3.0-or-later WITH GCC-exception-3.1` | `Copyright (C) 1989-2026 Free Software Foundation, Inc.` (libgcc); `Copyright (C) 2005-2026 Free Software Foundation, Inc.` (libgomp); FSF per-file notices (libstdc++) |
| `-wuffs` | `wuffs` | vendored at `b13449` | same git URL, `#vendor/wuffs` | `(MIT OR Apache-2.0)` | `(MIT OR Apache-2.0)` | `Copyright 2023 The Wuffs Authors` |
| `-miniaudio` | `miniaudio` | `0.11.26` (incl. dr_flac `0.13.4`, dr_wav) | same git URL, `#vendor/miniaudio` | `(Unlicense OR MIT-0)` | `(Unlicense OR MIT-0)` | `David Reid` / MIT-0 option: `Copyright 2026 David Reid` |
| `-cpp-httplib` | `cpp-httplib` | vendored at `b13449` | same git URL, `#vendor/cpp-httplib` | `MIT` | `MIT` | `Copyright (c) 2017 yhirose` |
| `-nlohmann-json` | `nlohmann/json` | `3.12.0` | same git URL, `#vendor/nlohmann` | `MIT` | `MIT` | `Copyright (c) 2013-2025 Niels Lohmann` |
| `-sheredom-subprocess` | `sheredom/subprocess.h` | vendored at `b13449` | same git URL, `#vendor/sheredom` | `Unlicense` | `Unlicense` | `NOASSERTION` (public-domain dedication) |
| `-hash-sha256` | `sha256 (Igor Pavlov)` + `rotate-bits` | vendored at `b13449` | same git URL, `#vendor/hash` | `LicenseRef-public-domain AND MIT` | `LicenseRef-public-domain AND MIT` | `2010-06-11 : Igor Pavlov : Public domain`; `Copyright (c) 2021 William Casarin` |

- Root package `licenseConcluded` (aggregate, technically correct for a
  statically-linked combination):
  `MIT AND GPL-3.0-or-later WITH GCC-exception-3.1 AND (MIT OR Apache-2.0) AND (Unlicense OR MIT-0) AND MIT AND MIT AND Unlicense AND (LicenseRef-public-domain AND MIT)`,
  with `licenseComments` explaining the breakdown and pointing at the
  per-component packages and the bundled notices. (If the project prefers the
  application-only expression `MIT` for the root, that must be a documented,
  owner-approved decision — 0F recommends the aggregate.)
- `licenseComments` on `-gcc-runtime`: explain the Runtime Library Exception
  eligibility (§4) and that the exception text + GPL-3.0 text are bundled.
- `sourceInfo` on `-musl`: "nixpkgs musl 1.2.6 with 4 backported patches
  (300-relative, CVE-2026-6042, CVE-2026-40200, CVE-2026-107891)".
- `checksum` on the root package: `SHA256: <executable_sha256>` from
  `manifest.unsigned.json`.
- Optionally list the **not-linked** components (`-xxhash` `BSD-2-Clause`,
  `-sha1` public-domain, `-shaderc` `Apache-2.0`) with a `relationshipComment`
  "present in the build graph / source tree but not linked into the final
  executable (no symbols)" — transparency over omission.

Relationships (SPDX 2.3.1 §11.1, Table 68):

- `SPDXRef-DOCUMENT DESCRIBES SPDXRef-Package-llama-server` (mandatory when
  >1 package).
- For every component package C: `SPDXRef-Package-llama-server STATIC_LINK
  C` (spec: "SPDXRef-A statically links to SPDXRef-B"), with
  `relationshipComment: "statically linked into llama-server (verified by
  symbol audit, 0F §3)"`. (`PACKAGE_OF` from C to the binary is an accepted
  alternative; pick one convention and apply it consistently.)

Publish the SBOM **alongside** the archive in the release (per
`ARCHITECTURE.md` §6: manifest, SBOM and provenance next to the archive), and
reference it from the signed index entry.

### 8.3 Hard gate: 0H must refuse HOLD targets

- This gate binds the 0H packaging chain — artifacts **llm-manager builds
  and stages itself** (the targets of the §1 table) — and, together with
  the 0F redistribution review, governs redistribution acts:
  `mode = "build"` artifacts and any project-hosted mirrors. It does not
  turn `mode = "prebuilt"` targets consumed directly from upstream
  release URLs into redistribution (see the Scope clarification above:
  no re-hosting, no redistribution by llm-manager).
  `docs/licensing/publish-status.json` remains an explicit `PUBLISH`
  allowlist for **both** modes: every target must carry an explicit
  `PUBLISH` record there, and the release scripts
  (`build/release/prebuilt_artifacts.py`, `build/release/snapshot.py`,
  `build/release/package.py`) check it fail-closed before emitting or
  signing any snapshot entry.
- 0H's packaging step **must fail closed** for any target whose 0F status is
  `HOLD` (currently only `llama.cpp/cuda12`). Concretely: before creating the
  `.tar.zst`, 0H checks the 0F status (§1 table / §8.3 JSON block); a `HOLD`
  target aborts packaging with a message pointing at
  `docs/licensing/redistribution-review.md` §5.
- A `HOLD` target must never appear in a signed registry snapshot, even as
  `experimental` (ARCHITECTURE.md §6: `experimental` is opt-in but still a
  publication).
- When 0E/§5.3 sign-off completes, the owner flips the status in the §1 table
  and the JSON block; 0H then packages normally with the §8.1 notice set
  extended by the NVIDIA notices required for that exact toolkit version.

---

## 9. Verification record (commands and results)

All via the Nix flake / nix tooling per `AGENTGUIDE.md` §2:

```text
nix eval --json --impure --expr '… pkgs.pkgsStatic.musl.meta.license …'
  → {"musl_license":"MIT License","cc_license":"GNU General Public License v3.0 or later"}
nix eval --raw --impure --expr '… pkgs.pkgsStatic.musl.src'
  → /nix/store/1j3vmqzmlbx2j10q0j061fqychxd7q4i-musl-1.2.6.tar.gz
nix eval --raw --impure --expr '… pkgs.pkgsStatic.stdenv.cc.cc.src'
  → /nix/store/chw5kxp89wq3wkc37f6fr8wiw4yc7paj-gcc-16.2.0.tar.xz
nix eval --json --impure --expr '… pkgs.pkgsStatic.musl.patches'
  → [300-relative.patch, CVE-2026-6042, CVE-2026-40200.patch, CVE-2026-107891.patch]
nix eval --json --impure --expr '… pkgs.pkgsStatic.stdenv.cc.cc.patches'
  → [gcc-12-no-sys-dirs.patch, no-sys-dirs-riscv.patch, mangle-NIX_STORE-in-__FILE__.patch,
     ppc-musl.patch, cfi_startproc-reorder-label-14-1.diff,
     loongarch-fix-miscompile-of-both_non_zero.patch, libgomp/uid-buffer-size.patch]
tar xzf <musl tarball> musl-1.2.6/COPYRIGHT            → verbatim (SHA-256 b870108e…)
tar xJf <gcc tarball> gcc-16.2.0/COPYING.RUNTIME       → verbatim (SHA-256 9d6b43ce…)
curl GitHub git-tree API at 0e66cadd…                  → licenses/ = {LICENSE-jsonhpp, LICENSE-shaderc};
                                                         vendor/ = {cpp-httplib, hash, miniaudio, nlohmann, sheredom, wuffs}
nix develop --command nm -C <staged llama-server>      → symbol counts (§3): GOMP_parallel 18,
                                                         __gxx_personality 3, __libc_start_main 1, wuffs_ 740/761,
                                                         ma_dr_flac 57, httplib present, nlohmann present,
                                                         subprocess_create 2, hash_sha256 3, sha256_init 1,
                                                         xxh* 0, standalone sha1 0
git add docs/licensing/
nix flake check                                        → all checks green (docs guard incl. frozen-doc
                                                         SHA-256, pkgsStatic-smoke, verify-elf-unit,
                                                         recipe-contract, registry-contract)
sha256sum ARCHITECTURE.md AGENTGUIDE.md                → match flake.nix pinned digests (frozen, untouched)
```

---

## 10. Handoff summary

- **PUBLISH:** `llama.cpp/cpu-generic`, `llama.cpp/cpu-avx2` (notices per
  §8.1, SBOM per §8.2), `testdata/models/stories260K-f32.gguf` (repo/CI).
- **HOLD:** `llama.cpp/cuda12` until 0E pins the toolkit and the release owner
  completes §5.3. 0H must refuse to package it (§8.3).
- **Manager decisions requested:** §7 gap 1 (recipe `license_files` extension
  vs. 0H bundling the notices extracts); §8.2 root `licenseConcluded`
  convention (0F recommends the aggregate expression); promotion of the §1
  JSON status block to a standalone file if 0H prefers (outside 0F owned
  paths).
- Reusable notice files: `docs/licensing/notices/` (README.md documents
  provenance + SHA-256 for every file).
