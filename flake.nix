{
  description = "llm-manager (llmmgr) — package manager and runtime orchestrator for LLM inference engines and models";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    {
      self,
      nixpkgs,
      ...
    }:
    let
      systems = [ "x86_64-linux" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
      pkgsFor = system: import nixpkgs { inherit system; };

      # Phase-0 Nix library modules (nix/): verify-elf, pkgsStatic musl CPU
      # toolchain (nix/static-cpu.nix), pkgsStatic smoke check.
      nixFor =
        system:
        import ./nix {
          pkgs = pkgsFor system;
          nixpkgsRev = nixpkgs.shortRev or nixpkgs.rev or "unknown";
        };
    in
    {
      devShells = forAllSystems (
        system:
        let
          pkgs = pkgsFor system;
          nix = nixFor system;
        in
        {
          default = pkgs.mkShell {
            packages = with pkgs; [
              # Go toolchain
              go
              gopls
              golangci-lint
              gotools

              # Build tools (engine recipes: cmake/ninja, musl static builds)
              cmake
              ninja
              pkg-config

              # Verification & packaging
              binutils # readelf, objdump
              file
              strace
              zstd
              gnutar
              minisign
              nix.verifyElf # ELF linkage-class verifier (nix/scripts/verify-elf.sh)

              # General utilities
              git
              curl
              jq
              python3
              shellcheck
              bash
              coreutils
              taplo # TOML lint/format for recipes and config
            ];
          };

          # Hermetic pkgsStatic (musl) CPU build shell for 0C
          # (scripts/build-engine.sh): static C/C++ toolchain + cmake/ninja +
          # verify-elf. See nix/static-cpu.nix.
          static-cpu = nix.staticCpuShell;
        }
      );

      packages = forAllSystems (
        system:
        let
          nix = nixFor system;
        in
        {
          verify-elf = nix.verifyElf;
        }
      );

      lib = forAllSystems (
        system:
        let
          nix = nixFor system;
        in
        {
          mkStaticCpuEngine = nix.mkStaticCpuEngine;
          verifyElf = nix.verifyElf;
          toolchainInfo = nix.toolchainInfo;
        }
      );

      checks = forAllSystems (
        system:
        let
          pkgs = pkgsFor system;
          nix = nixFor system;
        in
        {
          # Docs guard: required docs exist and contain no stale SQLite
          # references; the frozen markdown docs must match the owner-approved
          # SHA-256 digests pinned below; shellcheck every shell script and
          # the git pre-commit hook.
          docs = pkgs.runCommand "docs-check" { src = self; } ''
            test -f "$src/ARCHITECTURE.md" || { echo "missing ARCHITECTURE.md" >&2; exit 1; }
            test -f "$src/AGENTGUIDE.md" || { echo "missing AGENTGUIDE.md" >&2; exit 1; }
            if grep -niE 'state\.db|modernc\.org/sqlite' "$src/ARCHITECTURE.md" "$src/AGENTGUIDE.md"; then
              echo "error: stale SQLite references found in docs" >&2
              exit 1
            fi
            # Frozen markdown guard: if either doc differs from its approved
            # digest, stop and ask the project owner before changing the docs.
            check_frozen_doc() {
              local file="$1" expected="$2" actual
              actual=$(${pkgs.coreutils}/bin/sha256sum "$src/$file" | cut -d ' ' -f 1)
              if [ "$actual" != "$expected" ]; then
                echo "ERROR: $file is frozen and differs from approved SHA-256 — ask the project owner before changing frozen markdown" >&2
                echo "  expected: $expected" >&2
                echo "  actual:   $actual" >&2
                exit 1
              fi
            }
            check_frozen_doc ARCHITECTURE.md 75b90321b26182ba6f4915e07c5c43e1ba4d2565ab2eeb8f12ddb3f432cdd901
            check_frozen_doc AGENTGUIDE.md 0c9d67e047a83de28878e2426eeb5cf67cb09427b947af14978790d88e78ee87
            find "$src" -type f -name '*.sh' -exec ${pkgs.shellcheck}/bin/shellcheck {} +
            ${pkgs.shellcheck}/bin/shellcheck "$src/.githooks/pre-commit"
            touch "$out"
          '';

          # pkgsStatic musl CPU toolchain smoke: C++17/CMake project built via
          # mkStaticCpuEngine, verify-elf --class fully-static gate, and the
          # static binary is executed with expected stdout comparison.
          pkgsStatic-smoke = nix.pkgsStaticSmokeCheck;

          # Unit tests for the ELF verifier (static musl fixture vs dynamic
          # Nix-linked fixture; see nix/verify-elf.nix).
          verify-elf-unit = nix.verifyElfUnit;

          # Recipe schema v1 contract tests (workstream 0A, frozen).
          recipe-contract = pkgs.runCommand "recipe-contract" {
            src = self;
            nativeBuildInputs = [ pkgs.python3 ];
          } ''
            # $src in the Nix store is read-only: keep Python from writing
            # __pycache__ next to the test modules.
            export PYTHONDONTWRITEBYTECODE=1
            python3 -m unittest discover -s "$src/recipes/schema/v1" -v
            touch "$out"
          '';

          # Registry schema v1 contract tests (workstream 0B, frozen); the
          # validator shells out to minisign, which must be in PATH.
          registry-contract = pkgs.runCommand "registry-contract" {
            src = self;
            nativeBuildInputs = [
              pkgs.python3
              pkgs.minisign
            ];
          } ''
            export PYTHONDONTWRITEBYTECODE=1
            python3 -m unittest discover -s "$src/registry/schema/v1" -v
            touch "$out"
          '';
        }
      );
    };
}