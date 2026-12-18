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
    in
    {
      devShells = forAllSystems (
        system:
        let
          pkgs = pkgsFor system;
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
        }
      );

      checks = forAllSystems (
        system:
        let
          pkgs = pkgsFor system;
        in
        {
          # Lightweight docs guard: required docs exist and contain no stale
          # SQLite references; shellcheck any shell scripts when present.
          docs = pkgs.runCommand "docs-check" { src = self; } ''
            test -f "$src/ARCHITECTURE.md" || { echo "missing ARCHITECTURE.md" >&2; exit 1; }
            test -f "$src/AGENTGUIDE.md" || { echo "missing AGENTGUIDE.md" >&2; exit 1; }
            if grep -niE 'state\.db|modernc\.org/sqlite' "$src/ARCHITECTURE.md" "$src/AGENTGUIDE.md"; then
              echo "error: stale SQLite references found in docs" >&2
              exit 1
            fi
            scripts=$(find "$src" -type f -name '*.sh')
            if [ -n "$scripts" ]; then
              # shellcheck disable=SC2086  # word-splitting is intentional here
              ${pkgs.shellcheck}/bin/shellcheck $scripts
            fi
            touch "$out"
          '';
        }
      );
    };
}