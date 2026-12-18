# nix/pkgsStatic-smoke.nix — tiny self-contained C++17 + CMake project built
# through mkStaticCpuEngine, proving the hermetic pkgsStatic musl CPU
# toolchain works end to end:
#
#   1. the engine builds via pkgs.pkgsStatic.stdenv (std::thread +
#      std::iostream exercise static pthread/libstdc++ linking),
#   2. `verify-elf --class fully-static` passes on the installed executable
#      (enforced again by the mkStaticCpuEngine postInstall gate), and
#   3. the static binary executes and prints the expected stdout.
#
# Exports:
#   engine           the built smoke engine package ($out/bin/smoke)
#   pkgsStaticSmoke  the `pkgsStatic-smoke` check derivation
{
  pkgs,
  mkStaticCpuEngine,
  verifyElf,
}:

let
  smokeSrc = pkgs.runCommand "pkgsstatic-smoke-src" {
    nativeBuildInputs = [ pkgs.coreutils ];
  } ''
    mkdir -p "$out"
    cp ${./smoke-src/CMakeLists.txt} "$out/CMakeLists.txt"
    cp ${./smoke-src/main.cpp} "$out/main.cpp"
  '';

  engine = mkStaticCpuEngine {
    pname = "pkgsstatic-smoke";
    version = "0.1.0";
    src = smokeSrc;
    targets = [ "smoke" ];
    installBins = [ "smoke" ];
  };

  pkgsStaticSmoke = pkgs.runCommand "pkgsStatic-smoke" {
    nativeBuildInputs = [
      verifyElf
      pkgs.coreutils
      pkgs.diffutils
    ];
  } ''
    set -euo pipefail
    mkdir -p "$out"

    # 1. Explicit, visible linkage gate (mkStaticCpuEngine already enforced
    #    this during the engine's postInstall phase).
    verify-elf --class fully-static --backend cpu ${engine}/bin/smoke

    # 2. Execute the static binary; stdout must match byte for byte.
    ${engine}/bin/smoke > "$out/actual.txt"
    printf '%s\n' \
      'smoke: c++17 static ok' \
      'sum=204' \
      'hello from std::iostream on musl static' \
      > "$out/expected.txt"
    diff -u "$out/expected.txt" "$out/actual.txt"

    echo "pkgsStatic-smoke: PASS (fully-static C++17 musl binary builds and runs)"
    touch "$out"
  '';
in
{
  inherit engine pkgsStaticSmoke;
  # Convenience aliases.
  smokeEngine = engine;
  check = pkgsStaticSmoke;
}