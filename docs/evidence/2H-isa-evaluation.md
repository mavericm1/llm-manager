# 2H — ISA evaluation: runtime dispatch vs a dedicated static AVX-512 build

Workstream **2H** (ISA evaluation · R), Phase 2 — closes `ARCHITECTURE.md`
§11 task **2H**:

> "2H ISA evaluation · R — Compare dispatch and AVX-512 candidates →
> publish recommendation with exact flags or no-build decision"
> (inputs: 2C benchmark harness, 0G package gates; parallel with 2D)

Date: 2026-12-18 · Hosts: `gibson` (NixOS x86_64, AMD Ryzen 9 5950X,
Zen 3) and `mavlap-x7` (Intel Core Ultra X7 358H, Panther Lake).

**Decision: explicit NO-BUILD for a dedicated static `cpu-avx512` llama.cpp
variant in v1/v2.** CPU AVX-512 coverage is delivered by the verified
upstream `prebuilt-upstream` package's runtime-dispatched CPU backend
plugins; the P0 fully-static musl `cpu-generic`/`cpu-avx2` builds remain the
portable fallback. Reopening criteria are defined in §4.

## 1. The question

`ARCHITECTURE.md` §5 lists the P2 target:

> "llama.cpp `cpu-avx512` and specialized builds — **Check runtime
> dispatch first; require measured gains and exact feature flags**"

So the evaluation order is fixed by the frozen spec: first determine whether
an existing verified package already provides AVX-512 kernels via runtime
dispatch; only then consider a dedicated build, and only with measured
gains and exact feature flags. This document applies that order to the
three CPU approaches this repository has actually measured or verified.

## 2. The three measured/verified CPU approaches

### 2.1 `llama.cpp` `prebuilt-upstream` (b13467) — runtime-dispatched CPU backend plugins

The official upstream Linux release (`llama-b13467-bin-ubuntu-x64.tar.gz`,
pinned in `recipes/llama.cpp-prebuilt/prebuilt-cpu.toml` with its archive
SHA-256 and executable digest) is built upstream with
`GGML_CPU_ALL_VARIANTS=ON` (upstream PR #18186 and successors): the bundle
ships **runtime-dispatched CPU backend plugins** —
`libggml-cpu-x64.so`, `libggml-cpu-sandybridge.so`,
`libggml-cpu-haswell.so`, `libggml-cpu-skylakex.so`,
`libggml-cpu-cascadelake.so`, `libggml-cpu-cooperlake.so`,
`libggml-cpu-icelake.so`, `libggml-cpu-zen4.so` (plus further microarch
variants) — and `llama-server` selects the best matching kernel set at
runtime via CPU feature detection. The `skylakex`/`cascadelake`/
`cooperlake`/`icelake` (and newer `sapphirerapids`) and `zen4` plugins
carry the AVX-512 kernels (AVX-512F/BW/VL/DQ/VNNI as compiled per
microarch), so **AVX-512 and Zen 4 kernels are selected automatically at
runtime when the host supports them** — with zero recipe multiplication,
zero compiler-flag matrix and zero dispatch code owned by this repository.

Verified state in this repository (no self-compilation, zero re-hosting):

- `recipes/llama.cpp-prebuilt/prebuilt-cpu.toml`: `mode = "prebuilt"`,
  archive SHA-256
  `05dcac78261de3e4fc38cd64f09fe748534924a3e639e4e59f24023ae5642253`,
  executable SHA-256 `9c1cf15d…356d`, 62 archive entries (llama-server +
  28 distinct bundled `.so` + in-root relative symlink version chains +
  LICENSE).
- Linkage: `prebuilt-upstream` — standard `/lib64/ld-linux-x86-64.so.2`
  `PT_INTERP`, `RUNPATH [$ORIGIN]`, max required GLIBC symbol version 2.34,
  `verify-elf --class prebuilt-upstream --backend cpu --glibc-max 2.35
  --arch x86_64` → **PASS** (re-verified 2026-12-18 against b13467; see
  `recipes/llama.cpp-prebuilt/prebuilt-cpu.toml` header and
  `docs/evidence/option1-prebuilt-upstream-proof.md`).

Honest limitation (§5): `prebuilt-upstream` is a dynamic ELF against the
host glibc/C/C++ runtime with its `.so` tree confined to the immutable
install directory — it is NOT a `fully-static` musl artifact. It is the
recommended AVX-512 path on standard distros (glibc ≥ 2.35) and on NixOS
via the frozen installer compatibility restaging; the fully-static fallback
for constrained/clean hosts is §2.2.

### 2.2 Self-built static musl `cpu-generic` and `cpu-avx2` (P0, measured)

Both are hermetic `pkgs.pkgsStatic` (musl) builds of llama.cpp
`b13449` (commit `0e66caddc718cfabf35b7c04c4097a8cfa26eb4e`), verified
`fully-static` (zero `DT_NEEDED`, no `PT_INTERP`, zero `/nix/store`
references) and exercised with real inference on the tiny licensed GGUF
fixture (0D §5–§6, 0G gates 1–5, 0J clean-host proof). Exact ISA-relevant
flags (0D §3):

- **`cpu-generic`** — baseline x86_64 SSE2, **no optional ISA assumed**:
  `GGML_NATIVE=OFF` plus `-DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF
  -DGGML_BMI2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_AVX512=OFF` and
  `-DCMAKE_C_FLAGS=-DWUFFS_CONFIG__AVOID_CPU_ARCH` (restricts vendored
  wuffs to its portable scalar paths). Full-disassembly audit: **0** VEX
  instructions, **0** `ymm`, **0** `zmm`, **0** FMA, **0** F16C.
- **`cpu-avx2`** — `avx2+fma+f16c+bmi2` (+ SSE4.2), **no AVX-512**:
  `-DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_BMI2=ON
  -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF`. Audit: 47,190 VEX
  instructions, 23,651 `ymm`, 1,432 FMA, 432 F16C, **0** `zmm`, **0**
  mask registers, **0** EVEX-only forms.

Verified hosts (neither has AVX-512):

- **`gibson`** — AMD Ryzen 9 5950X (Zen 3): `avx2`, `fma`, `f16c`, `bmi2`
  present; **no AVX-512** (Zen 3 maximum is AVX2). Both 0D variants ran
  real inference here (0G/0J; `docs/evidence/local-nixos-rtx3090-proof.md`
  records the host identity).
- **`mavlap-x7`** — Intel Core Ultra X7 358H (Panther Lake): verified flag
  list carries `avx2`, `fma`, `f16c`, `bmi2`, `avx_vnni`, `gfni`, `vaes`,
  `vpclmulqdq` — **no AVX-512** (Intel client cores since Meteor Lake
  ship without it). `llama.cpp/cpu-avx2` and `ik_llama.cpp/cpu-avx2`
  executed real inference here with `verify-elf` PASS
  (`docs/evidence/mavlap-x7-intel-358h-proof.md`).

### 2.3 Dedicated static `cpu-avx512` build — explicit NO-BUILD for v1/v2

A dedicated `mode = "build"` musl `cpu-avx512` variant (which would add
`-DGGML_AVX512=ON` and the per-subset `GGML_AVX512*` kernel options on top
of the `cpu-avx2` flag set) is **declined** for v1/v2, for three reasons:

1. **Upstream already covers it with zero matrix multiplication.** The
   verified `prebuilt-upstream` package (§2.1) selects AVX-512 kernels
   (Skylake-X, Cascade Lake, Cooper Lake, Ice Lake/Sapphire Rapids, Zen 4)
   at runtime through its bundled `libggml-cpu-*.so` plugins. A self-built
   static AVX-512 binary would duplicate an already-verified capability
   while adding a recipe, digest, index entry, SBOM and full 0G gate run to
   maintain — against `ARCHITECTURE.md` §5 P2's explicit "Check runtime
   dispatch first".
2. **"AVX-512" is not one ISA.** It is a fragmented family of largely
   incompatible subsets (`avx512f`, `avx512bw`, `avx512vl`, `avx512dq`,
   `avx512vnni`, `avx512bf16`, …). A single static binary must either
   compile to the intersection (losing the per-extension kernels that make
   the variant worthwhile) or fan out into a combinatorial set of
   microarch-targeted variants — exactly the recipe/digest/verification
   multiplication this project avoids. Upstream's per-microarch plugins
   (§2.1) solve this properly with runtime dispatch.
3. **No local host can satisfy the promotion gate.** `ARCHITECTURE.md` §5
   P2 requires "measured gains and exact feature flags", and §8/§12 forbid
   speed claims without comparable evidence. Neither `gibson` (Zen 3) nor
   `mavlap-x7` (Panther Lake) has AVX-512, so no measured-gain benchmark
   of a static AVX-512 build against `cpu-avx2`/`prebuilt-cpu` is possible
   on the available hardware. Shipping an unmeasured AVX-512 variant would
   violate the evidence policy; the honest state is "not built, not
   claimed".

## 3. Recommendation (closes task 2H)

- **Do not publish a dedicated `cpu-avx512` static variant in v1/v2.**
- AVX-512 hosts: use the verified `llama.cpp` `prebuilt-cpu`
  (`prebuilt-upstream`, b13467) — runtime dispatch selects the best kernel
  set automatically (no user flags, no variant choice).
- Portable/clean/air-gapped hosts: the P0 fully-static musl `cpu-generic`
  (baseline SSE2) and `cpu-avx2` builds remain the validated fallback, per
  the §8 static preference heuristic ("Prefer validated AVX2 over generic
  where supported").
- No new flags, recipes or index entries are introduced by this decision.

## 4. Reopening criteria

Revisit a dedicated static AVX-512 build **only if all of the following
hold**:

1. An **air-gapped AVX-512 host** is available for testing (static musl
   builds must be verifiable and runnable without network or host tooling,
   per the Phase 0 exit proof), with its exact CPU feature flags recorded
   (`avx512f/bw/vl/dq/vnni/bf16` presence verified from
   `/proc/cpuinfo`/cpuid, never inferred from a variant label — §6);
2. **Reproducible measured benchmark gains** are demonstrated with the 2C
   harness (`llmmgr bench <model-query>`: load time, time to first token,
   prefill and generation tokens/s) against the same model set, engine
   digest and host — i.e. the static AVX-512 build measurably beats
   `cpu-avx2` (and shows where `prebuilt-cpu` runtime dispatch already
   suffices);
3. The publication would carry **exact feature flags** (the full
   `GGML_AVX512*` option set and effective compiler flags, audited per 0D
   §6 methodology: zero unexpected ISA extensions, full disassembly
   audit) and pass the full 0G gate suite.

Until then, this NO-BUILD decision stands and task 2H is closed with the
recommendation of §3.

## 5. Evidence references

| Evidence | File |
| --- | --- |
| musl static build flags + ISA disassembly audits | `docs/evidence/0D-cpu-build-report.md` |
| Package gates (ELF allowlist, ISA audit, load trace, real inference) | `docs/evidence/0G-cpu-gates-report.md` |
| Clean-host download + inference proof | `docs/evidence/0J-clean-host-proof.md` |
| `prebuilt-upstream` option amendment + b13467 verification | `docs/evidence/option1-prebuilt-upstream-proof.md`, `recipes/llama.cpp-prebuilt/prebuilt-cpu.toml` |
| Upstream release-binary audit (dispatch/plugin landscape) | `docs/evidence/upstream-prebuilt-audit.md` |
| Zen 3 host (`gibson`, Ryzen 9 5950X) proofs | `docs/evidence/local-nixos-rtx3090-proof.md` |
| Panther Lake host (`mavlap-x7`, Core Ultra X7 358H) proof | `docs/evidence/mavlap-x7-intel-358h-proof.md` |
| Upstream runtime-dispatch mechanism | ggml-org/llama.cpp PR #18186 (`GGML_CPU_ALL_VARIANTS=ON` per-microarch `libggml-cpu-*.so` plugins) |
