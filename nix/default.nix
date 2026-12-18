# nix/default.nix — aggregator for the llm-manager Nix library modules.
#
# Wires the phase-0 build-environment modules together so flake.nix (and any
# future consumer) can import this single module:
#
#   nix/verify-elf.nix      verify-elf CLI package + verify-elf-unit tests
#   nix/static-cpu.nix      pkgsStatic musl toolchain info, shell, mkStaticCpuEngine
#   nix/pkgsStatic-smoke.nix  C++17/CMake smoke project + pkgsStatic-smoke check
{
  pkgs,
  nixpkgsRev ? "unknown",
}:
let
  lib = pkgs.lib;

  verify = import ./verify-elf.nix { inherit pkgs; };

  staticCpu = import ./static-cpu.nix {
    inherit pkgs lib nixpkgsRev;
    verifyElf = verify.verifyElf;
  };

  smoke = import ./pkgsStatic-smoke.nix {
    inherit pkgs;
    mkStaticCpuEngine = staticCpu.mkStaticCpuEngine;
    verifyElf = verify.verifyElf;
  };
in
{
  inherit verify staticCpu smoke;

  # Flat re-exports for flake.nix.
  verifyElf = verify.verifyElf;
  verifyElfUnit = verify.verifyElfUnit;
  toolchainInfo = staticCpu.toolchainInfo;
  staticCpuShell = staticCpu.staticCpuShell;
  mkStaticCpuEngine = staticCpu.mkStaticCpuEngine;
  pkgsStaticSmokeEngine = smoke.engine;
  pkgsStaticSmokeCheck = smoke.pkgsStaticSmoke;
}