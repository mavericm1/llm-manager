# docs/licensing/notices — reusable toolchain/runtime license notices

Workstream **0F** (redistribution & licensing review), Phase 0.

This directory holds **verbatim** license/notice texts extracted from the exact
pinned toolchain and vendored sources used by the `llama.cpp` CPU builds, so
workstream 0H can bundle them into release artifacts (`.tar.zst` payloads) and
SBOMs without re-deriving them. Every file here is either:

1. a **byte-verbatim copy** of an upstream license/notice file from a pinned
   source, or
2. a **byte-verbatim extraction** of a license notice embedded in a source
   file header (upstream ships no separate license file for it).

Nothing in this directory is a fabricated or paraphrased license text. The
provenance of every file (exact source path, extraction method, SHA-256) is
recorded below. The review itself — component inventory, SPDX expressions,
eligibility analysis and the publish/hold decisions — lives in
`docs/licensing/redistribution-review.md`.

## Files and provenance

All provenance was established on 2026-12-17 on the NixOS build host using the
project flake (`flake.lock` nixpkgs rev
`23bf3288d87fd6d46b0f2ef6e7050b770839f5d6`); see the review document §2 for
the exact commands.

| File | Content | Verbatim source | SHA-256 |
| --- | --- | --- | --- |
| `musl-COPYRIGHT-1.2.6.txt` | musl 1.2.6 `COPYRIGHT` file (MIT license text + full contributor/derived-works notes) | `musl-1.2.6/COPYRIGHT` from the nixpkgs-pinned source tarball `/nix/store/1j3vmqzmlbx2j10q0j061fqychxd7q4i-musl-1.2.6.tar.gz` (`pkgs.pkgsStatic.musl.src`), extracted with `tar xzf … musl-1.2.6/COPYRIGHT` | `b870108ec5e7790e9f9919064f1b9421d62d5f9b0e6c230c6adf7ea2da62e97b` |
| `gcc-runtime-library-exception-3.1.txt` | GCC Runtime Library Exception, version 3.1, 31 March 2009 (verbatim) | `gcc-16.2.0/COPYING.RUNTIME` from the nixpkgs-pinned source tarball `/nix/store/chw5kxp89wq3wkc37f6fr8wiw4yc7paj-gcc-16.2.0.tar.xz` (`pkgs.pkgsStatic.stdenv.cc.cc.src`), extracted with `tar xJf … gcc-16.2.0/COPYING.RUNTIME` | `9d6b43ce4d8de0c878bf16b54d8e7a10d9bd42b75178153e3af6a815bdc90f74` |
| `GPL-3.0.txt` | GNU General Public License, version 3, 29 June 2007 — the full GPL-3.0 text (verbatim; 35,147 bytes). Required because the statically-linked GCC runtime libraries (`libgcc.a`, `libstdc++.a`, `libgomp.a`) are GPL-3.0-or-later; the Runtime Library Exception relaxes Target-Code propagation only, it does not replace the GPL text for the library sources (0F §4/§8.1) | `gcc-16.2.0/COPYING3` from the nixpkgs-pinned source tarball `/nix/store/chw5kxp89wq3wkc37f6fr8wiw4yc7paj-gcc-16.2.0.tar.xz` (`pkgs.pkgsStatic.stdenv.cc.cc.src`), extracted with `tar xJf … gcc-16.2.0/COPYING3` (2026-12-18) | `8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903` |
| `miniaudio-dual-license-notice.txt` | miniaudio v0.11.26 header comment (lines 1–10) + the dual-license statement block at the end of the file (lines 96901–96949): "choice of public domain (Unlicense text) or MIT No Attribution (MIT-0)" | `vendor/miniaudio/miniaudio.h` at llama.cpp commit `0e66caddc718cfabf35b7c04c4097a8cfa26eb4e` (tag `b13449`); upstream ships **no** separate license file for miniaudio — the notice is embedded in the header. Extracted with `sed -n '1,10p'` + `sed -n '96901,96949p'` | `1ff3ac6c6a56008c3954f43dd3148c3a3d05a5c06b16a4f55cbf850c33ffc0f6` |
| `sheredom-subprocess-unlicense.txt` | The Unlicense (public-domain dedication) block from `vendor/sheredom/subprocess.h` (lines 6–31); upstream ships no separate license file | `vendor/sheredom/subprocess.h` at the same pinned commit; extracted with `sed -n '6,31p'` | `931b83928546167e6734ecb409f5d3094415f4c2ff69335980bd144d72b7d425` |
| `NOTICE-gcc-runtime-libraries.md` | Project-authored notice (clearly labeled as such) describing the GCC runtime libraries statically linked into the CPU artifacts, their SPDX expression and the Runtime Library Exception eligibility conditions | authored in workstream 0F; quotes only verbatim texts referenced above | (see review §7) |

## How 0H should use these files

- Bundle the verbatim texts listed above next to `licenses/` in every CPU
  artifact `.tar.zst` (exact list in `docs/licensing/redistribution-review.md`
  §8), **including `GPL-3.0.txt`** (the GPL-3.0 text is required alongside
  the exception because the runtime libraries are GPL-3.0-or-later; the
  exception only relaxes propagation of *Target Code* produced by eligible
  compilation processes — it does not replace the GPL text for the library
  sources). `build/release/package.py` bundles every file in this directory
  listed in its `REQUIRED_TOOLCHAIN_NOTICES` automatically.
- Do **not** edit these files. If a pinned version changes (musl upgrade, GCC
  upgrade, llama.cpp bump), re-extract from the new pinned source and update
  the SHA-256 table here in the same change.
- The SPDX identifiers to emit per component are specified in
  `docs/licensing/redistribution-review.md` §7–§8.
