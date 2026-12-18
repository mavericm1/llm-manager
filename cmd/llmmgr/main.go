// Command llmmgr is the static control-plane CLI for llm-manager.
//
// It owns CLI composition only: configuration, paths and the five JSON
// state stores live in internal/ packages and must stay decoupled from
// CLI printing. Subcommands beyond version/help are wired in workstream 1L.
package main

import (
	"fmt"
	"os"
)

// Build information, injected via -X ldflags by the Nix build
// (flake.nix packages.llmmgr).
var (
	version = "dev"
	commit  = "unknown"
	date    = "unknown"
)

const usageText = `llmmgr — package manager and runtime orchestrator for LLM inference engines and models

Usage:
  llmmgr <command> [options]

Commands:
  version              Print version, commit and build date
  run                  Resolve a model reference, ensure an engine, run and supervise it (1L)
  serve                Start the OpenAI-compatible router (1L)
  pull                 Download a model without starting it (1L)
  import               Register a local GGUF by copy or symlink (1L)
  list                 List local model sets (1L)
  inspect              Show a resolved model set: members, hashes, metadata, aliases (1L)
  rm                   Remove a model set (1L)
  ps                   Show managed instances, workload, engine digest, PID and state (1L)
  logs                 Read engine logs, including the last failed start (1L)
  engine               Manage engine packages: list, install, update, pin, rollback, prune (1L)
  help                 Print this help

Options:
  -h, --help           Print this help
  --version            Print version information
`

func main() {
	os.Exit(run(os.Args[1:]))
}

func run(args []string) int {
	if len(args) == 0 {
		fmt.Fprint(os.Stderr, usageText)
		return 2
	}
	switch args[0] {
	case "version":
		printVersion()
		return 0
	case "--version", "-v":
		printVersion()
		return 0
	case "help", "--help", "-h":
		fmt.Print(usageText)
		return 0
	default:
		fmt.Fprintf(os.Stderr, "llmmgr: unknown command %q\n\n", args[0])
		fmt.Fprint(os.Stderr, usageText)
		return 2
	}
}

func printVersion() {
	fmt.Printf("llmmgr %s (commit %s, built %s)\n", version, commit, date)
}
