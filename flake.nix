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
      devSystems = systems ++ [ "aarch64-linux" "aarch64-darwin" ];
      forDevSystems = nixpkgs.lib.genAttrs devSystems;
      pkgsFor = system: import nixpkgs { inherit system; };

      # Phase-0 Nix library modules (nix/): verify-elf, pkgsStatic musl CPU
      # toolchain (nix/static-cpu.nix), pkgsStatic smoke check.
      nixFor =
        system:
        import ./nix {
          pkgs = pkgsFor system;
          nixpkgsRev = nixpkgs.shortRev or nixpkgs.rev or "unknown";
        };

      # Go control-plane binary (workstream 1A): one statically built,
      # CGO_ENABLED=0 binary via buildGoModule, verified fully-static by
      # verify-elf at postInstall time (AGENTGUIDE.md §2).
      mkLLMmgr =
        system:
        let
          pkgs = pkgsFor system;
          nix = nixFor system;
          # Deterministic build date: nix flake populates
          # self.lastModifiedDate from the HEAD commit timestamp as a
          # "YYYYMMDDHHMMSS" UTC string; reformat it to RFC3339
          # ("YYYY-MM-DDTHH:MM:SSZ") for main.date. A flake source
          # without VCS metadata (no lastModifiedDate, or an
          # unexpected shape) falls back to "unknown".
          mainDate =
            let
              lmd = self.lastModifiedDate or "";
              valid = builtins.isString lmd && builtins.match "[0-9]{14}" lmd != null;
            in
            if valid
            then
              "${builtins.substring 0 4 lmd}-${builtins.substring 4 2 lmd}-${builtins.substring 6 2 lmd}T${builtins.substring 8 2 lmd}:${builtins.substring 10 2 lmd}:${builtins.substring 12 2 lmd}Z"
            else
              "unknown";
        in
        pkgs.buildGoModule {
          pname = "llmmgr";
          version = "0.5.4";
          src = self;
          subPackages = [ "cmd/llmmgr" ];
          vendorHash = "sha256-0s4UQoyb3gTx6e5WnQwwmiH5FPwU7Zy7L4CWUjy81+I=";
          env.CGO_ENABLED = "0";
          ldflags = [
            "-s"
            "-w"
            "-X"
            "main.version=0.5.4"
            "-X"
            "main.commit=${self.shortRev or self.dirtyShortRev or "unknown"}"
            "-X"
            "main.date=${mainDate}"
          ];
          doCheck = false; # tests run hermetically in checks.go-test
          postInstall = pkgs.lib.optionalString (system == "x86_64-linux") ''
            ${nix.verifyElf}/bin/verify-elf --class fully-static --arch x86_64 $out/bin/llmmgr
          '';
          meta.mainProgram = "llmmgr";
        };
    in
    {
      devShells = forDevSystems (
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
              file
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
            ] ++ pkgs.lib.optionals pkgs.stdenv.hostPlatform.isLinux [
              binutils # readelf, objdump
              patchelf # NixOS-local CUDA restaging
              strace
              vulkan-tools # vulkaninfo for engine compatibility checks
              nix.verifyElf
            ];
          };
        } // pkgs.lib.optionalAttrs (system == "x86_64-linux") {
          # Hermetic pkgsStatic (musl) CPU build shell for 0C
          # (scripts/build-engine.sh): static C/C++ toolchain + cmake/ninja +
          # verify-elf. See nix/static-cpu.nix.
          static-cpu = nix.staticCpuShell;
        }
      );

      packages = forDevSystems (
        system:
        let
          pkgs = pkgsFor system;
          nix = nixFor system;
        in
        {
          llmmgr = mkLLMmgr system;
        }
        // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
          verify-elf = nix.verifyElf;
        }
      );

      # `nix run .#llmmgr` app: packages.llmmgr stays the 100% pure static
      # ELF (AGENTGUIDE.md §2: CGO_ENABLED=0, zero DT_NEEDED, no PT_INTERP,
      # zero /nix/store references — portable to any Linux distro). This
      # thin shell wrapper extends the RUNTIME environment for Vulkan probes and the
      # NixOS prebuilt-upstream compatibility patch that the Go binary
      # applies at install time (internal/engines/installer/nixos_compat.go):
      #
      #   - patchelf, binutils and vulkaninfo are APPENDED to PATH (after the caller's
      #     PATH, so explicit user overrides keep precedence): a plain
      #     NixOS shell may lack these tools, and the patch fails loudly
      #     ("patchelf is required") without them;
      #   - NIX_GCC_LIB / NIX_GLIBC_LIB / NIX_VULKAN_LIB point at the
      #     deterministic Nix store runtime dirs the patch discovery reads
      #     (caller-provided values win via ${VAR:-default}).
      apps = forDevSystems (
        system:
        let
          pkgs = pkgsFor system;
          llmmgrPkg = mkLLMmgr system;
          llmmgrProgram =
            if pkgs.stdenv.hostPlatform.isLinux then
              "${
                pkgs.writeShellScriptBin "llmmgr-app" ''
                  export PATH="$PATH:${pkgs.patchelf}/bin:${pkgs.binutils}/bin:${pkgs.vulkan-tools}/bin"
                  export NIX_GCC_LIB="''${NIX_GCC_LIB:-${pkgs.gcc-unwrapped.lib}/lib}"
                  export NIX_GLIBC_LIB="''${NIX_GLIBC_LIB:-${pkgs.glibc}/lib}"
                  export NIX_VULKAN_LIB="''${NIX_VULKAN_LIB:-${pkgs.vulkan-loader}/lib}"
                  exec ${llmmgrPkg}/bin/llmmgr "$@"
                ''
              }/bin/llmmgr-app"
            else
              "${llmmgrPkg}/bin/llmmgr";
        in
        {
          llmmgr = {
            type = "app";
            program = llmmgrProgram;
            meta.description = "llm-manager (llmmgr) CLI";
          };
          default = {
            type = "app";
            program = llmmgrProgram;
            meta.description = "llm-manager (llmmgr) CLI (default app)";
          };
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
            check_frozen_doc ARCHITECTURE.md 828af98b8cea0acf0337124c4e620e4dcf04f10ccff154b0924264b27af9eb12
            check_frozen_doc AGENTGUIDE.md 850ead75cee8a6ee5bd91290c2768bda38b564e4eacdc41dab65e0ec03b7ba48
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

          # Go unit + vet tests (workstream 1A): runs go vet ./... and
          # go test ./... hermetically (vendored deps, no network) using
          # the same buildGoModule derivation as packages.llmmgr.
          go-test = (mkLLMmgr system).overrideAttrs (old: {
            doCheck = true;
            checkPhase = ''
              runHook preCheck
              go vet ./...
              go test ./...
              runHook postCheck
            '';
          });

          # Static-binary gate (workstream 1A): the packaged llmmgr runs
          # and is verified fully-static (zero DT_NEEDED, no PT_INTERP).
          llmmgr-static = pkgs.runCommand "llmmgr-static-check" { } ''
            ${mkLLMmgr system}/bin/llmmgr --version
            ${nix.verifyElf}/bin/verify-elf --class fully-static --arch x86_64 ${mkLLMmgr system}/bin/llmmgr
            touch "$out"
          '';
        }
      );
    };
}