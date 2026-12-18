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
#                         --class driver-dependent, and
#                     (b) a dynamic Nix-linked binary (glibc) and asserts
#                         FAIL on both classes (the /nix/store PT_INTERP and
#                         non-allowlisted linkage must be rejected).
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
  # so BOTH linkage classes must reject it.
  dynamicNixBin = pkgs.runCommand "dynamic-nix-fixture" {
    nativeBuildInputs = [ pkgs.stdenv.cc ];
  } ''
    mkdir -p "$out/bin"
    cc -O2 -o "$out/bin/dynamic-nix-fixture" ${helloC}
  '';

  verifyElfUnit = pkgs.runCommand "verify-elf-unit" {
    nativeBuildInputs = [
      verifyElf
      pkgs.coreutils
      pkgs.gnugrep
    ];
  } ''
    set -euo pipefail
    mkdir -p "$out"

    STATIC="${staticMuslBin}/bin/static-musl-fixture"
    DYNAMIC="${dynamicNixBin}/bin/dynamic-nix-fixture"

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

    # (b) dynamic Nix-linked binary: FAIL both classes because of the
    #     /nix/store PT_INTERP (and disallowed dynamic linkage).
    expect_fail "dynamic nix: fully-static FAIL (/nix/store PT_INTERP)" \
      verify-elf --class fully-static --backend cpu "$DYNAMIC"
    expect_fail "dynamic nix: driver-dependent cuda FAIL (/nix/store PT_INTERP)" \
      verify-elf --class driver-dependent --backend cuda --glibc-max 2.35 "$DYNAMIC"
    expect_fail "dynamic nix: driver-dependent vulkan FAIL (/nix/store PT_INTERP)" \
      verify-elf --class driver-dependent --backend vulkan --glibc-max 2.35 "$DYNAMIC"

    # Usage errors must fail with an ERROR: line as well.
    expect_fail "missing --class fails" verify-elf "$STATIC"
    expect_fail "driver-dependent without --backend fails" \
      verify-elf --class driver-dependent --glibc-max 2.35 "$STATIC"
    expect_fail "driver-dependent without --glibc-max fails" \
      verify-elf --class driver-dependent --backend cuda "$STATIC"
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