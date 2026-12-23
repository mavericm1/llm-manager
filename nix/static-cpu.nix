# nix/static-cpu.nix — hermetic Nix `pkgsStatic` (musl) CPU toolchain module.
#
# Exports:
#   toolchainInfo      machine-readable toolchain identity for recipes
#                      (`toolchain = "nix:pkgsStatic"`, ARCHITECTURE.md §4):
#                      compiler name/version, musl version, cmake/ninja
#                      versions and the nixpkgs revision.
#   staticCpuShell     devShell (`devShells.x86_64-linux.static-cpu`) with the
#                      pkgsStatic C/C++ compiler toolchain plus cmake, ninja,
#                      pkg-config, binutils, git, curl, jq, zstd, gnutar,
#                      python3 and verify-elf — ready for 0C
#                      (scripts/build-engine.sh).
#   mkStaticCpuEngine  builder function producing fully-static CPU engine
#                      packages via pkgs.pkgsStatic.stdenv.mkDerivation with
#                      SOURCE_DATE_EPOCH, static linking flags and a
#                      verify-elf --class fully-static gate on every installed
#                      executable (ARCHITECTURE.md §5).
{
  pkgs,
  lib,
  verifyElf ? (import ./verify-elf.nix { inherit pkgs; }).verifyElf,
  nixpkgsRev ? "unknown",
}:

let
  cc = pkgs.pkgsStatic.stdenv.cc;
in
{
  toolchainInfo = {
    id = "nix:pkgsStatic";
    compiler = {
      name = "cc (GNU Compiler Collection)";
      version = cc.version;
    };
    musl = {
      name = "musl";
      version = cc.libc.version;
    };
    cmake = {
      name = "cmake";
      version = pkgs.cmake.version;
    };
    ninja = {
      name = "ninja";
      version = pkgs.ninja.version;
    };
    nixpkgsRev = nixpkgsRev;
  };

  # mkShellNoCC, NOT mkShell: the default mkShell pulls in the HOST stdenv
  # cc-wrapper, whose setup hook exports CC=gcc / CXX=g++ (the GNU glibc
  # wrapper, x86_64-unknown-linux-gnu) and clobbers the musl exports below.
  # mkShellNoCC omits the host cc-wrapper so the pkgsStatic musl toolchain is
  # the only compiler in the shell.
  staticCpuShell = pkgs.mkShellNoCC {
    packages = with pkgs; [
      cc # pkgsStatic musl C/C++ compiler toolchain (target compiler + libs)
      cmake
      ninja
      pkg-config
      binutils # readelf, objdump (linkage verification)
      git
      curl
      jq
      zstd
      gnutar
      python3
      verifyElf
    ];

    # The pkgsStatic cc-wrapper installs only target-prefixed binaries
    # (x86_64-unknown-linux-musl-cc/-gcc/-g++/-c++/-ar/-ranlib/-strip). The
    # binutils-wrapper setup hook exports AR/RANLIB/STRIP (and friends) with
    # UNprefixed host names after the shell env is built, so the conventional
    # names are (re-)exported from shellHook — which runs after every setup
    # hook — pointing at the musl target tools
    # (cc.targetPrefix == "x86_64-unknown-linux-musl-"). This guarantees 0C
    # (scripts/build-engine.sh) and interactive use can never pick up the
    # host GNU toolchain.
    shellHook =
      let
        prefix = cc.targetPrefix;
      in
      ''
        export CC="${prefix}gcc"
        export CXX="${prefix}g++"
        export AR="${prefix}ar"
        export RANLIB="${prefix}ranlib"
        export STRIP="${prefix}strip"
      '';
  };

  mkStaticCpuEngine =
    {
      pname,
      version,
      src,
      cmakeFlags ? [ ],
      targets ? [ ],
      installBins ? [ ],
      sourceDateEpoch ? 1,
    }:
    pkgs.pkgsStatic.stdenv.mkDerivation (finalAttrs: {
      inherit pname version src;

      # Build-time tooling comes from the build-platform pkgs (host cmake,
      # ninja, pkg-config) while the target compiler and C/C++ libraries come
      # from pkgs.pkgsStatic.stdenv (musl static toolchain) — the latter is
      # implicit because this derivation is built on the static stdenv.
      nativeBuildInputs = [
        pkgs.cmake
        pkgs.ninja
        pkgs.pkg-config
        verifyElf
      ];

      # Reproducible timestamps (ARCHITECTURE.md §4).
      SOURCE_DATE_EPOCH = builtins.toString sourceDateEpoch;

      # Static linking policy (ARCHITECTURE.md §5): never build shared
      # libraries; link executables fully static. The static stdenv adapters
      # additionally append their own flags (e.g. -DBUILD_SHARED_LIBS:BOOL=OFF
      # and a -static NIX_CFLAGS_LINK) to this attribute, so consume
      # finalAttrs.cmakeFlags below rather than the raw parameter.
      cmakeFlags =
        cmakeFlags
        ++ [
          "-DBUILD_SHARED_LIBS=OFF"
          "-DCMAKE_EXE_LINKER_FLAGS=-static"
        ]
        ++ lib.optionals
          (lib.all (flag: !lib.hasPrefix "-DCMAKE_BUILD_TYPE" flag) cmakeFlags)
          [ "-DCMAKE_BUILD_TYPE=Release" ];

      # Explicit configure/build/install phases anchored at the source root.
      # Defining configurePhase keeps the nixpkgs cmake setup hook from
      # taking over (it would cd into cmakeBuildDir and consume cmakeFlags
      # itself); defining buildPhase/installPhase likewise keeps the ninja
      # setup hook out of the way.
      configurePhase = ''
        runHook preConfigure
        mkdir -p build
        cmake -G Ninja -S . -B build ${lib.escapeShellArgs finalAttrs.cmakeFlags}
        runHook postConfigure
      '';

      buildPhase = ''
        runHook preBuild
        ninja -C build ${lib.escapeShellArgs targets}
        runHook postBuild
      '';

      installPhase = ''
        runHook preInstall
        mkdir -p "$out/bin"
        ${lib.concatMapStringsSep "\n" (bin: ''
            if [ -x "build/${bin}" ]; then
              install -Dm755 "build/${bin}" "$out/bin/$(basename -- "${bin}")"
            elif [ -x "${bin}" ]; then
              install -Dm755 "${bin}" "$out/bin/$(basename -- "${bin}")"
            else
              echo "ERROR: installBins entry '${bin}' not found in the build tree" >&2
              exit 1
            fi
          '') installBins}
        runHook postInstall
      '';

      # Hard gate (ARCHITECTURE.md §5 "Release verification"): every installed
      # executable must be fully-static — zero DT_NEEDED, no PT_INTERP, no
      # RPATH/RUNPATH, no /nix/store leakage. Runs once during installCheckPhase
      # (and fails if zero binaries were installed).
      doInstallCheck = true;
      installCheckPhase = ''
        runHook preInstallCheck
        verified=0
        for exe in "$out"/bin/*; do
          [ -f "$exe" ] && [ -x "$exe" ] || continue
          verify-elf --class fully-static --backend cpu "$exe"
          verified=$((verified + 1))
        done
        if [ "$verified" -eq 0 ]; then
          echo "ERROR: mkStaticCpuEngine installed zero executables in $out/bin" >&2
          exit 1
        fi
        runHook postInstallCheck
      '';
    });
}