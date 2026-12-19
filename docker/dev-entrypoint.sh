#!/usr/bin/env bash
# dev-entrypoint.sh — smart entrypoint for the llm-manager dev container.
#
# Dispatch rules (see docs/contributing.md):
#   - No arguments:            exec nix develop       (interactive dev shell)
#   - First arg is `nix`:      exec "$@"              (raw Nix passthrough,
#                              e.g. `nix flake check`, `nix build .#llmmgr`)
#   - Anything else:           exec nix develop --command "$@"
#                              (runs inside the flake dev shell, e.g.
#                              `go test ./...`, `golangci-lint run`, `bash`)
set -euo pipefail

cd /workspace

if [ "$#" -eq 0 ]; then
  exec nix develop
fi

if [ "$1" = "nix" ]; then
  exec "$@"
fi

exec nix develop --command "$@"
