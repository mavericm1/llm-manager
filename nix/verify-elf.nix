# nix/verify-elf.nix — packaging and unit tests for nix/scripts/verify-elf.sh.
#
# Exports:
#   verifyElf       the `verify-elf` CLI package. The script runs with
#                   binutils (readelf), coreutils, gnugrep, gawk, gnused and
#                   findutils wired cleanly into PATH via writeShellApplication
#                   runtimeInputs; shellcheck runs on the script at build time.
#   verifyElfUnit   the `verify-elf-unit` test derivation. It compiles
#                     (a) a static musl binary (pkgsStatic) and asserts PASS
#                         on --class fully-static and FAIL on
#                         --class driver-dependent,
#                     (b) a dynamic Nix-linked binary (glibc) and asserts
#                         FAIL on all classes (the /nix/store PT_INTERP and
#                         non-allowlisted linkage must be rejected), and
#                     (c) a prebuilt-upstream fixture: a glibc binary linked
#                         against a local libgglmock.so.1 (real
#                         libgglmock.so.1.0.0 + in-root relative symlink)
#                         under <root>/lib with RUNPATH $ORIGIN/lib and the
#                         standard /lib64/ld-linux-x86-64.so.2 interpreter —
#                         asserting PASS on --class prebuilt-upstream and
#                         FAIL for missing local .so, absolute RUNPATH,
#                         /nix/store PT_INTERP and libpython* DT_NEEDED, and
#                     (d) a transitive bundled-.so GLIBC-ceiling fixture: a
#                         libgglhigh.so.1 requiring GLIBC_2.38 (via
#                         __isoc23_strtol) next to an executable that itself
#                         requires less — asserting FAIL (naming the bundled
#                         .so) when --glibc-max covers only the executable
#                         and PASS when it covers both.
#                     (e) a seppia-style bin/ + sibling lib/ fixture
#                         (owner-approved 2026-12-22 gate amendment): exe at
#                         <root>/bin/mock-engine with RUNPATH
#                         $ORIGIN/../lib:$ORIGIN and a local libgglsep.so.1
#                         in the sibling <root>/lib — asserting PASS when the
#                         ".." resolves inside the package root, FAIL when it
#                         resolves outside, and FAIL when the declared
#                         package root does not contain the sibling lib;
#                         plus a "."-component case ($ORIGIN/./../lib plus
#                         $ORIGIN/. must PASS when both resolve inside the
#                         package root) and a non-".." escaping-symlink
#                         RUNPATH case ($ORIGIN/escape -> a directory outside
#                         the package root must FAIL, proving the realpath -m
#                         containment check closes symlink escapes for every
#                         $ORIGIN-relative entry).
{ pkgs }:

let
  # The pkgsStatic (musl) cc-wrapper only installs target-prefixed binaries
  # (x86_64-unknown-linux-musl-cc), so reference the compiler via its
  # targetPrefix.
  muslCc = "${pkgs.pkgsStatic.stdenv.cc.targetPrefix}cc";

  verifyElf = pkgs.writeShellApplication {
    name = "verify-elf";
    runtimeInputs = with pkgs; [
      binutils # readelf
      coreutils
      gnugrep
      gawk
      gnused
      findutils
      bash
    ];
    text = builtins.readFile ./scripts/verify-elf.sh;
  };

  helloC = pkgs.writeText "hello.c" ''
    #include <stdio.h>
    int main(void) {
      printf("fixture ok\n");
      return 0;
    }
  '';

  # Fixture (a): fully-static musl binary from the Nix pkgsStatic toolchain.
  staticMuslBin = pkgs.runCommand "static-musl-fixture" {
    nativeBuildInputs = [ pkgs.pkgsStatic.stdenv.cc ];
  } ''
    mkdir -p "$out/bin"
    ${muslCc} -static -O2 -o "$out/bin/static-musl-fixture" ${helloC}
  '';

  # Fixture (b): dynamic Nix-linked binary. Its PT_INTERP is a /nix/store
  # glibc loader path and its DT_NEEDED set is not driver-allowlist-clean,
  # so every linkage class must reject it.
  dynamicNixBin = pkgs.runCommand "dynamic-nix-fixture" {
    nativeBuildInputs = [ pkgs.stdenv.cc ];
  } ''
    mkdir -p "$out/bin"
    cc -O2 -o "$out/bin/dynamic-nix-fixture" ${helloC}
  '';

  # Fixture (c): prebuilt-upstream layout, mimicking an official upstream
  # Linux release bundle (owner-approved Option 1 amendment): the engine
  # binary lives at <root>/mock-engine with RUNPATH $ORIGIN/lib, and its
  # non-allowlisted DT_NEEDED (libgglmock.so.1) resolves to a local .so
  # inside the SAME immutable root via a relative in-root symlink
  # (libgglmock.so.1 -> libgglmock.so.1.0.0, ARCHITECTURE.md §6). The
  # interpreter is restaged to the standard distro loader path.
  prebuiltUpstreamFixture = pkgs.runCommand "prebuilt-upstream-fixture" {
    nativeBuildInputs = [ pkgs.stdenv.cc pkgs.patchelf ];
  } ''
    mkdir -p "$out/lib"
    cat > gglmock.c <<'EOF'
    int gglmock_add(int a, int b) { return a + b; }
    EOF
    cc -shared -fPIC -Wl,-soname,libgglmock.so.1 \
      -o "$out/lib/libgglmock.so.1.0.0" gglmock.c
    ln -s libgglmock.so.1.0.0 "$out/lib/libgglmock.so.1"
    # The Nix cc wrapper bakes /nix/store RUNPATHs into shared libraries;
    # the transitive bundled-.so check rejects those, and a genuine upstream
    # bundle would never carry them.
    patchelf --remove-rpath "$out/lib/libgglmock.so.1.0.0"

    cat > mock-engine.c <<'EOF'
    #include <stdio.h>
    extern int gglmock_add(int, int);
    int main(void) {
      printf("mock-engine ok %d\n", gglmock_add(20, 22));
      return 0;
    }
    EOF
    cc -O2 -o "$out/mock-engine" mock-engine.c \
      "$out/lib/libgglmock.so.1" -Wl,-rpath,'$ORIGIN/lib'

    # Replace the /nix/store rpaths the Nix cc wrapper baked in with the
    # single $ORIGIN-relative entry, and re-stage the interpreter to the
    # standard distro loader path.
    patchelf --set-rpath '$ORIGIN/lib' "$out/mock-engine"
    patchelf --set-interpreter /lib64/ld-linux-x86-64.so.2 "$out/mock-engine"
  '';

  # Fixture (d): transitive bundled-.so GLIBC-ceiling regression fixture.
  # libgglhigh.so.1 references __isoc23_strtol (a GLIBC_2.38 symbol), so
  # the bundled .so verneed requires GLIBC_2.38 while the mock-engine
  # executable itself requires clearly less — exactly the llama.cpp b13467
  # CUDA-bundle situation (executable GLIBC_2.34, bundled .so GLIBC_2.38).
  # The verifier must reject the tree when --glibc-max covers only the
  # executable and name the offending bundled .so in the error.
  prebuiltUpstreamGlibcCeilingFixture = pkgs.runCommand "prebuilt-upstream-glibc-ceiling-fixture" {
    nativeBuildInputs = [ pkgs.stdenv.cc pkgs.patchelf ];
  } ''
    mkdir -p "$out/lib"
    cat > gglhigh.c <<'EOF'
    /* __isoc23_strtol is versioned GLIBC_2.38 in glibc: referencing it
       forces the .so verneed to require GLIBC_2.38. */
    extern long __isoc23_strtol(const char *nptr, char **endptr, int base);
    int gglhigh_parse(const char *s) {
      return (int)__isoc23_strtol(s, (char **)0, 10);
    }
    EOF
    cc -shared -fPIC -Wl,-soname,libgglhigh.so.1 \
      -o "$out/lib/libgglhigh.so.1.0.0" gglhigh.c
    ln -s libgglhigh.so.1.0.0 "$out/lib/libgglhigh.so.1"
    patchelf --remove-rpath "$out/lib/libgglhigh.so.1.0.0"

    cat > mock-engine.c <<'EOF'
    #include <stdio.h>
    extern int gglhigh_parse(const char *);
    int main(void) {
      printf("mock-engine high ok %d\n", gglhigh_parse("42"));
      return 0;
    }
    EOF
    cc -O2 -o "$out/mock-engine" mock-engine.c \
      "$out/lib/libgglhigh.so.1" -Wl,-rpath,'$ORIGIN/lib'
    patchelf --set-rpath '$ORIGIN/lib' "$out/mock-engine"
    patchelf --set-interpreter /lib64/ld-linux-x86-64.so.2 "$out/mock-engine"
  '';

  # Fixture (e): seppia-style bin/ + sibling lib/ layout (owner-approved
  # 2026-12-22 gate amendment). Upstream seppia v0.8.2 ships
  # bin/seppia + lib/libcudart.so.12 + lib/libcublasLt.so.12 with RUNPATH
  # $ORIGIN/../lib:$ORIGIN — the exe in bin/ reaches the sibling lib/ only
  # via a ".." component. The gate must ACCEPT that entry when the
  # resolved directory is provably inside the package root, and REJECT it
  # when it resolves outside.
  prebuiltUpstreamSiblingLibFixture = pkgs.runCommand "prebuilt-upstream-sibling-lib-fixture" {
    nativeBuildInputs = [ pkgs.stdenv.cc pkgs.patchelf ];
  } ''
    mkdir -p "$out/bin" "$out/lib"
    cat > gglsep.c <<'EOF'
    int gglsep_add(int a, int b) { return a + b; }
    EOF
    cc -shared -fPIC -Wl,-soname,libgglsep.so.1 \
      -o "$out/lib/libgglsep.so.1.0.0" gglsep.c
    ln -s libgglsep.so.1.0.0 "$out/lib/libgglsep.so.1"
    # The Nix cc wrapper bakes /nix/store RUNPATHs into shared libraries;
    # a genuine upstream bundle would never carry them.
    patchelf --remove-rpath "$out/lib/libgglsep.so.1.0.0"

    cat > mock-engine.c <<'EOF'
    #include <stdio.h>
    extern int gglsep_add(int, int);
    int main(void) {
      printf("mock-engine sibling ok %d\n", gglsep_add(20, 22));
      return 0;
    }
    EOF
    cc -O2 -o "$out/bin/mock-engine" mock-engine.c \
      "$out/lib/libgglsep.so.1"
    # The seppia v0.8.2 shape: exe in bin/, libs in a sibling lib/,
    # RUNPATH $ORIGIN/../lib:$ORIGIN. Replace the /nix/store rpaths the
    # Nix cc wrapper baked in, and re-stage the interpreter to the
    # standard distro loader path.
    patchelf --set-rpath '$ORIGIN/../lib:$ORIGIN' "$out/bin/mock-engine"
    patchelf --set-interpreter /lib64/ld-linux-x86-64.so.2 "$out/bin/mock-engine"
  '';

  verifyElfUnit = pkgs.runCommand "verify-elf-unit" {
    nativeBuildInputs = [
      verifyElf
      pkgs.binutils # readelf (compute the fixture glibc ceilings)
      pkgs.patchelf # craft the absolute-RPATH and libpython failure cases
      pkgs.coreutils
      pkgs.gnugrep
      pkgs.gnused
    ];
  } ''
    set -euo pipefail
    WORK="$(mktemp -d)"

    STATIC="${staticMuslBin}/bin/static-musl-fixture"
    DYNAMIC="${dynamicNixBin}/bin/dynamic-nix-fixture"
    PU_ROOT="${prebuiltUpstreamFixture}"
    PU_BIN="$PU_ROOT/mock-engine"
    HIGH_ROOT="${prebuiltUpstreamGlibcCeilingFixture}"
    HIGH_BIN="$HIGH_ROOT/mock-engine"
    HIGH_SO_REL="lib/libgglhigh.so.1.0.0"

    pass_count=0

    # Highest required GLIBC_<ver> of an ELF (empty when it requires none):
    # the verneed strings stripped of the GLIBC_ prefix, version-sorted.
    # Used to derive --glibc-max ceilings dynamically from the fixtures so
    # the PASS cases stay correct across glibc bumps.
    glibc_max_of() {
      readelf -V "$1" \
        | grep -oE 'GLIBC_[0-9][0-9.]*' \
        | sed -e 's/^GLIBC_//' | sort -uV | tail -n 1 || true
    }

    # The fixture is compiled against this Nix glibc; derive the --glibc-max
    # ceiling dynamically from its own required symbol versions so the PASS
    # case stays correct across glibc bumps.
    PU_GLIBC_MAX="$(glibc_max_of "$PU_BIN")"
    if [ -z "$PU_GLIBC_MAX" ]; then
      echo "FAIL - could not derive a glibc ceiling from the fixture" >&2
      exit 1
    fi

    # Assert the verifier exits 0 for the given invocation.
    expect_pass() {
      local desc="$1"
      shift
      if "$@" > "$WORK/pass.log" 2>&1; then
        pass_count=$((pass_count + 1))
        echo "ok   - $desc"
      else
        echo "FAIL - $desc (expected exit 0, got non-zero)" >&2
        cat "$WORK/pass.log" >&2
        exit 1
      fi
    }

    # Assert the verifier exits non-zero AND explains itself with an
    # "ERROR: ..." line on stderr.
    expect_fail() {
      local desc="$1"
      shift
      if "$@" > "$WORK/fail.log" 2>&1; then
        echo "FAIL - $desc (expected non-zero exit, got 0)" >&2
        exit 1
      fi
      if ! grep -q '^ERROR: ' "$WORK/fail.log"; then
        echo "FAIL - $desc (expected an 'ERROR: ' line on stderr)" >&2
        cat "$WORK/fail.log" >&2
        exit 1
      fi
      pass_count=$((pass_count + 1))
      echo "ok   - $desc"
    }

    # Assert the verifier exits non-zero, explains itself with an
    # "ERROR: ..." line, AND the combined output matches the given grep
    # pattern (used where the failure REASON is the point of the test).
    expect_fail_matching() {
      local desc="$1" pattern="$2"
      shift 2
      if "$@" > "$WORK/fail-match.log" 2>&1; then
        echo "FAIL - $desc (expected non-zero exit, got 0)" >&2
        exit 1
      fi
      if ! grep -q '^ERROR: ' "$WORK/fail-match.log"; then
        echo "FAIL - $desc (expected an 'ERROR: ' line on stderr)" >&2
        cat "$WORK/fail-match.log" >&2
        exit 1
      fi
      if ! grep -q "$pattern" "$WORK/fail-match.log"; then
        echo "FAIL - $desc (expected the failure to match '$pattern')" >&2
        cat "$WORK/fail-match.log" >&2
        exit 1
      fi
      pass_count=$((pass_count + 1))
      echo "ok   - $desc"
    }

    # --help must succeed.
    expect_pass "--help exits 0" verify-elf --help

    # (a) static musl binary: PASS as fully-static, FAIL as driver-dependent
    #     (no PT_INTERP at all).
    expect_pass "static musl: fully-static PASS" \
      verify-elf --class fully-static --backend cpu --arch x86_64 "$STATIC"
    expect_fail "static musl: driver-dependent cuda FAIL (no PT_INTERP)" \
      verify-elf --class driver-dependent --backend cuda --glibc-max 2.35 "$STATIC"
    expect_fail "static musl: driver-dependent vulkan FAIL (no PT_INTERP)" \
      verify-elf --class driver-dependent --backend vulkan --glibc-max 2.28 "$STATIC"

    # (b) dynamic Nix-linked binary: FAIL every class because of the
    #     /nix/store PT_INTERP (and disallowed dynamic linkage).
    expect_fail "dynamic nix: fully-static FAIL (/nix/store PT_INTERP)" \
      verify-elf --class fully-static --backend cpu "$DYNAMIC"
    expect_fail "dynamic nix: driver-dependent cuda FAIL (/nix/store PT_INTERP)" \
      verify-elf --class driver-dependent --backend cuda --glibc-max 2.35 "$DYNAMIC"
    expect_fail "dynamic nix: driver-dependent vulkan FAIL (/nix/store PT_INTERP)" \
      verify-elf --class driver-dependent --backend vulkan --glibc-max 2.35 "$DYNAMIC"
    expect_fail "dynamic nix: prebuilt-upstream FAIL (/nix/store PT_INTERP)" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$PU_GLIBC_MAX" "$DYNAMIC"

    # (c) prebuilt-upstream fixture (owner-approved Option 1 amendment):
    #     local libgglmock.so.1 under <root>/lib via in-root relative
    #     symlink, RUNPATH $ORIGIN/lib, standard /lib64 interpreter.
    expect_pass "prebuilt-upstream fixture: cpu PASS (default package root)" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$PU_GLIBC_MAX" "$PU_BIN"
    expect_pass "prebuilt-upstream fixture: cpu PASS (explicit --package-root)" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$PU_GLIBC_MAX" \
      --package-root "$PU_ROOT" "$PU_BIN"
    expect_fail "static musl: prebuilt-upstream FAIL (no PT_INTERP)" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$PU_GLIBC_MAX" "$STATIC"

    # Missing external .so: the same binary in an empty package root can no
    # longer resolve libgglmock.so.1 anywhere inside the root.
    mkdir -p "$WORK/empty-root"
    cp "$PU_BIN" "$WORK/empty-root/mock-engine"
    expect_fail "prebuilt-upstream: missing local .so FAIL" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$PU_GLIBC_MAX" \
      --package-root "$WORK/empty-root" "$WORK/empty-root/mock-engine"

    # Absolute RUNPATH entry: $ORIGIN-relative only.
    cp "$PU_BIN" "$WORK/abs-rpath-engine"
    chmod +w "$WORK/abs-rpath-engine"
    patchelf --set-rpath /usr/local/lib "$WORK/abs-rpath-engine"
    expect_fail "prebuilt-upstream: absolute RUNPATH FAIL" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$PU_GLIBC_MAX" \
      "$WORK/abs-rpath-engine"

    # Trailing-colon RUNPATH entry ($ORIGIN/lib:): empty trailing entry means CWD.
    mkdir -p "$WORK/trail-root"
    cp -a "$PU_ROOT/lib" "$WORK/trail-root/"
    cp "$PU_BIN" "$WORK/trail-root/mock-engine"
    chmod +w "$WORK/trail-root/mock-engine"
    patchelf --set-rpath '$ORIGIN/lib:' "$WORK/trail-root/mock-engine"
    expect_fail_matching "prebuilt-upstream: trailing-colon RUNPATH FAIL (CWD)" \
      "empty entry" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$PU_GLIBC_MAX" \
      --package-root "$WORK/trail-root" "$WORK/trail-root/mock-engine"

    # libpython* DT_NEEDED: always rejected.
    cp "$PU_BIN" "$WORK/py-engine"
    chmod +w "$WORK/py-engine"
    patchelf --add-needed libpython3.0.so "$WORK/py-engine"
    expect_fail "prebuilt-upstream: libpython* DT_NEEDED FAIL" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$PU_GLIBC_MAX" \
      "$WORK/py-engine"

    # (d) Transitive bundled-.so GLIBC ceiling (regression from the
    #     upstream llama.cpp b13467 CUDA bundle: the executable fit the
    #     ceiling while a bundled .so overran it). Derive both ceilings
    #     from the fixture itself and assert the fixture invariant that
    #     the bundled .so ceiling exceeds the executable ceiling.
    HIGH_SO_MAX="$(glibc_max_of "$HIGH_ROOT/$HIGH_SO_REL")"
    HIGH_EXE_MAX="$(glibc_max_of "$HIGH_BIN")"
    if [ -z "$HIGH_SO_MAX" ] || [ -z "$HIGH_EXE_MAX" ]; then
      echo "FAIL - could not derive glibc ceilings from the high-glibc fixture" >&2
      exit 1
    fi
    if [ "$(printf '%s\n%s\n' "$HIGH_EXE_MAX" "$HIGH_SO_MAX" | sort -V | tail -n 1)" = "$HIGH_EXE_MAX" ]; then
      echo "FAIL - fixture invariant broken: bundled .so ceiling ($HIGH_SO_MAX) must exceed the executable ceiling ($HIGH_EXE_MAX)" >&2
      exit 1
    fi

    # Ceiling covering only the executable: the bundled .so overrun must
    # be rejected and the error must name the offending .so.
    expect_fail_matching "prebuilt-upstream: bundled .so GLIBC overrun FAIL (names the .so)" \
      "$HIGH_SO_REL" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$HIGH_EXE_MAX" \
      "$HIGH_BIN"

    # Ceiling covering BOTH the executable and the bundled .so: PASS.
    expect_pass "prebuilt-upstream: bundled .so covered by --glibc-max PASS" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$HIGH_SO_MAX" "$HIGH_BIN"

    # (e) seppia-style bin/ + sibling lib/ layout (owner-approved
    #     2026-12-22 gate amendment): RUNPATH $ORIGIN/../lib with the ".."
    #     resolving INSIDE the package root must PASS, with the sibling
    #     lib/ found as the local .so for the non-allowlisted DT_NEEDED.
    SIB_ROOT="${prebuiltUpstreamSiblingLibFixture}"
    SIB_BIN="$SIB_ROOT/bin/mock-engine"
    SIB_GLIBC_MAX="$(glibc_max_of "$SIB_BIN")"
    if [ -z "$SIB_GLIBC_MAX" ]; then
      echo "FAIL - could not derive a glibc ceiling from the sibling-lib fixture" >&2
      exit 1
    fi

    expect_pass "prebuilt-upstream: sibling lib/ via \$ORIGIN/../lib PASS" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$SIB_GLIBC_MAX" \
      --package-root "$SIB_ROOT" "$SIB_BIN"

    # The default package root (dirname of the binary = <root>/bin) does
    # NOT contain the sibling lib/: the ".." entry resolves outside the
    # declared root and must be rejected.
    expect_fail "prebuilt-upstream: sibling lib/ outside the declared package root FAIL" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$SIB_GLIBC_MAX" \
      "$SIB_BIN"

    # A ".." entry resolving OUTSIDE the package root must still FAIL,
    # with the containment error named.
    mkdir -p "$WORK/escape-root/bin"
    cp "$SIB_BIN" "$WORK/escape-root/bin/mock-engine"
    chmod +w "$WORK/escape-root/bin/mock-engine"
    patchelf --set-rpath '$ORIGIN/../../outside' "$WORK/escape-root/bin/mock-engine"
    expect_fail_matching "prebuilt-upstream: '..' outside the package root FAIL (names containment)" \
      "resolves outside the package root" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$SIB_GLIBC_MAX" \
      --package-root "$WORK/escape-root" "$WORK/escape-root/bin/mock-engine"

    # A "." component goes through the same containment proof: with
    # $ORIGIN/./../lib and $ORIGIN/. both resolving inside the declared
    # package root, the sibling-lib layout must still PASS.
    mkdir -p "$WORK/dot-root/bin"
    cp "$SIB_BIN" "$WORK/dot-root/bin/mock-engine"
    cp -a "$SIB_ROOT/lib" "$WORK/dot-root/"
    chmod +w "$WORK/dot-root/bin/mock-engine"
    patchelf --set-rpath '$ORIGIN/./../lib:$ORIGIN/.' "$WORK/dot-root/bin/mock-engine"
    expect_pass "prebuilt-upstream: '.' component (\$ORIGIN/./../lib) PASS" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$SIB_GLIBC_MAX" \
      --package-root "$WORK/dot-root" "$WORK/dot-root/bin/mock-engine"

    # A RUNPATH entry that escapes the package root through a SYMLINK
    # (no ".." involved) must FAIL too: $ORIGIN/escape points outside the
    # declared root, proving the realpath -m containment check closes
    # symlink escapes for every $ORIGIN-relative entry.
    mkdir -p "$WORK/symlink-escape-root/bin" "$WORK/outside-lib"
    ln -s "$WORK/outside-lib" "$WORK/symlink-escape-root/bin/escape"
    cp "$SIB_BIN" "$WORK/symlink-escape-root/bin/mock-engine"
    chmod +w "$WORK/symlink-escape-root/bin/mock-engine"
    patchelf --set-rpath '$ORIGIN/escape' "$WORK/symlink-escape-root/bin/mock-engine"
    expect_fail_matching "prebuilt-upstream: escaping-symlink RUNPATH FAIL (names containment)" \
      "resolves outside the package root" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$SIB_GLIBC_MAX" \
      --package-root "$WORK/symlink-escape-root" "$WORK/symlink-escape-root/bin/mock-engine"

    # Usage errors must fail with an ERROR: line as well.
    expect_fail "missing --class fails" verify-elf "$STATIC"
    expect_fail "driver-dependent without --backend fails" \
      verify-elf --class driver-dependent --glibc-max 2.35 "$STATIC"
    expect_fail "driver-dependent without --glibc-max fails" \
      verify-elf --class driver-dependent --backend cuda "$STATIC"
    expect_fail "prebuilt-upstream without --glibc-max fails" \
      verify-elf --class prebuilt-upstream "$PU_BIN"
    expect_fail "invalid --glibc-max fails" \
      verify-elf --class driver-dependent --backend cuda --glibc-max abc "$STATIC"
    expect_fail "nonexistent binary fails" \
      verify-elf --class fully-static "$WORK/does-not-exist"

    echo "verify-elf-unit: all $pass_count cases passed"
    touch "$out"
  '';
in
{
  inherit verifyElf;
  verifyElfUnit = verifyElfUnit;
  # Convenience alias matching the check name used in flake.nix.
  "verify-elf-unit" = verifyElfUnit;
}