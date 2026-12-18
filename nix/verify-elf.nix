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
#                         /nix/store PT_INTERP and libpython* DT_NEEDED.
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

  verifyElfUnit = pkgs.runCommand "verify-elf-unit" {
    nativeBuildInputs = [
      verifyElf
      pkgs.binutils # readelf (compute the fixture glibc ceiling)
      pkgs.patchelf # craft the absolute-RPATH and libpython failure cases
      pkgs.coreutils
      pkgs.gnugrep
      pkgs.gnused
    ];
  } ''
    set -euo pipefail
    mkdir -p "$out"

    STATIC="${staticMuslBin}/bin/static-musl-fixture"
    DYNAMIC="${dynamicNixBin}/bin/dynamic-nix-fixture"
    PU_ROOT="${prebuiltUpstreamFixture}"
    PU_BIN="$PU_ROOT/mock-engine"

    # The fixture is compiled against this Nix glibc; derive the --glibc-max
    # ceiling dynamically from its own required symbol versions so the PASS
    # case stays correct across glibc bumps.
    PU_GLIBC_MAX="$(readelf -V "$PU_BIN" \
      | grep -oE 'GLIBC_[0-9][0-9.]*' \
      | sed -e 's/^GLIBC_//' | sort -uV | tail -n 1)"
    if [ -z "$PU_GLIBC_MAX" ]; then
      echo "FAIL - could not derive a glibc ceiling from the fixture" >&2
      exit 1
    fi

    pass_count=0

    # Assert the verifier exits 0 for the given invocation.
    expect_pass() {
      local desc="$1"
      shift
      if "$@" > "$out/pass.log" 2>&1; then
        pass_count=$((pass_count + 1))
        echo "ok   - $desc"
      else
        echo "FAIL - $desc (expected exit 0, got non-zero)" >&2
        cat "$out/pass.log" >&2
        exit 1
      fi
    }

    # Assert the verifier exits non-zero AND explains itself with an
    # "ERROR: ..." line on stderr.
    expect_fail() {
      local desc="$1"
      shift
      if "$@" > "$out/fail.log" 2>&1; then
        echo "FAIL - $desc (expected non-zero exit, got 0)" >&2
        exit 1
      fi
      if ! grep -q '^ERROR: ' "$out/fail.log"; then
        echo "FAIL - $desc (expected an 'ERROR: ' line on stderr)" >&2
        cat "$out/fail.log" >&2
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
    mkdir -p "$out/empty-root"
    cp "$PU_BIN" "$out/empty-root/mock-engine"
    expect_fail "prebuilt-upstream: missing local .so FAIL" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$PU_GLIBC_MAX" \
      --package-root "$out/empty-root" "$out/empty-root/mock-engine"

    # Absolute RUNPATH entry: $ORIGIN-relative only.
    cp "$PU_BIN" "$out/abs-rpath-engine"
    chmod +w "$out/abs-rpath-engine"
    patchelf --set-rpath /usr/local/lib "$out/abs-rpath-engine"
    expect_fail "prebuilt-upstream: absolute RUNPATH FAIL" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$PU_GLIBC_MAX" \
      "$out/abs-rpath-engine"

    # libpython* DT_NEEDED: always rejected.
    cp "$PU_BIN" "$out/py-engine"
    chmod +w "$out/py-engine"
    patchelf --add-needed libpython3.0.so "$out/py-engine"
    expect_fail "prebuilt-upstream: libpython* DT_NEEDED FAIL" \
      verify-elf --class prebuilt-upstream --backend cpu --glibc-max "$PU_GLIBC_MAX" \
      "$out/py-engine"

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
      verify-elf --class fully-static "$out/does-not-exist"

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