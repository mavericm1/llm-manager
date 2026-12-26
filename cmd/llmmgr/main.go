// Command llmmgr is the static control-plane CLI for llm-manager.
//
// It owns CLI composition only: configuration, paths and the five JSON
// state stores live in internal/ packages and must stay decoupled from
// CLI printing. Subcommands beyond version/help are wired in workstream 1L.
package main

import (
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"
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
  run                  Resolve a model reference, ensure an engine, run and supervise it
  serve                Start the local OpenAI and Anthropic router
  cluster status       Show local cluster membership and model placement
  search               Search Hugging Face for model repositories: GGUF / safetensors (--format, --limit, --sort)
  quants               Inventory a repo's GGUF quants / safetensors snapshot with advisory host-fit hints
  pull                 Download a model without starting it
  import               Register a local GGUF or safetensors snapshot dir by copy or symlink; --scan bulk-imports a directory tree
  list                 List local model sets
  inspect              Show a resolved model set: members, hashes, metadata, aliases
  verify               Check local model files against their recorded SHA-256 hashes
  rm                   Remove a model set
  ps                   Show managed instances, workload, engine digest, PID and state
  logs                 Read, prune, or delete engine logs (including the last failed start)
  bench                Benchmark a model (server-API or llama-bench), list records, or import a verified signed community benchmark bundle (import-community)
  optimize             Measure and rank engine/profile candidates for a model: explainable recommendation from local benchmarks
  engine               Manage engine packages: list, install, install-prebuilt, recipes, update, activate, deactivate, rm, pin, unpin, rollback, prune, build, export, import, external
  catalog              Manage the downloadable-model catalog: add, list, check, rm
  profile              Manage named runtime profiles: list, show, set, rm
  tui                  Interactive terminal user interface: every llmmgr capability in one TUI
  help                 Print this help

Options:
  -h, --help           Print this help
  --version            Print version information

Run "llmmgr <command> --help" for command-specific options.
`

func main() {
	os.Exit(run(os.Args[1:]))
}

// run dispatches one argv; it returns the process exit code. Every
// subcommand receives the shared App wiring (paths, config, streams).
func run(args []string) int {
	if len(args) == 0 {
		_, _ = fmt.Fprint(os.Stderr, usageText)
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
	}

	app, err := newApp()
	if err != nil {
		_, _ = fmt.Fprintf(os.Stderr, "llmmgr: %v\n", err)
		return 1
	}
	return dispatch(app, args)
}

// dispatch routes a parsed argv to the subcommand implementation. It is
// the single entry point shared by main and the CLI tests.
func dispatch(app *App, args []string) int {
	if len(args) == 0 {
		_, _ = fmt.Fprint(app.Stderr, usageText)
		return 2
	}
	switch args[0] {
	case "run":
		return runCommand(app, args[1:])
	case "cluster":
		return clusterCommand(app, args[1:])
	case "serve":
		return serveCommand(app, args[1:])
	case "search":
		return searchCommand(app, args[1:])
	case "quants":
		return quantsCommand(app, args[1:])
	case "pull":
		return pullCommand(app, args[1:])
	case "import":
		return importCommand(app, args[1:])
	case "list":
		return listCommand(app, args[1:])
	case "verify":
		return verifyCommand(app, args[1:])
	case "inspect":
		return inspectCommand(app, args[1:])
	case "rm":
		return rmCommand(app, args[1:])
	case "ps":
		return psCommand(app, args[1:])
	case "logs":
		return logsCommand(app, args[1:])
	case "bench":
		return benchCommand(app, args[1:])
	case "optimize":
		return optimizeCommand(app, args[1:])
	case "engine":
		return engineCommand(app, args[1:])
	case "catalog":
		return catalogCommand(app, args[1:])
	case "profile":
		return profileCommand(app, args[1:])
	case "tui":
		return tuiCommand(app, args[1:])
	default:
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr: unknown command %q\n\n", args[0])
		_, _ = fmt.Fprint(app.Stderr, usageText)
		return 2
	}
}

func printVersion() {
	fmt.Printf("llmmgr %s (commit %s, built %s)\n", version, commit, date)
}

// stringListFlag collects a repeatable string flag (e.g. --pubkey).
type stringListFlag []string

func (s *stringListFlag) String() string { return strings.Join(*s, ",") }

func (s *stringListFlag) Set(v string) error {
	*s = append(*s, v)
	return nil
}

// optInt is an optional integer flag: when the flag is never set, Get
// returns nil ("unset"), which maps onto the pointer-typed runtime
// options (nil = engine default).
type optInt struct{ value *int }

func (o *optInt) String() string {
	if o.value == nil {
		return ""
	}
	return fmt.Sprintf("%d", *o.value)
}

func (o *optInt) Set(s string) error {
	v, err := strconv.Atoi(s)
	if err != nil {
		return fmt.Errorf("invalid integer %q", s)
	}
	o.value = &v
	return nil
}

// Get returns the pointer stored in the workload runtime options: nil
// when the flag was not set.
func (o *optInt) Get() *int { return o.value }

// optBool is an optional boolean flag: when the flag is never set, Get
// returns nil ("engine default"), which maps onto the pointer-typed flash
// attention option. It implements IsBoolFlag, so "--flash-attention" alone
// means true and "--flash-attention=false" explicitly disables it (the
// flag package never consumes the following token).
type optBool struct{ value *bool }

func (o *optBool) String() string {
	if o.value == nil {
		return ""
	}
	return fmt.Sprintf("%t", *o.value)
}

func (o *optBool) Set(s string) error {
	v, err := strconv.ParseBool(s)
	if err != nil {
		return fmt.Errorf("invalid boolean %q", s)
	}
	o.value = &v
	return nil
}

// IsBoolFlag marks the flag as a boolean flag for the flag package.
func (o *optBool) IsBoolFlag() bool { return true }

// Get returns the pointer stored in the workload runtime options: nil
// when the flag was not set.
func (o *optBool) Get() *bool { return o.value }

// applyCommonFlags registers the registry-related flags shared by the
// commands that consult the signed registry index, and applies their
// values to the App.
func applyCommonFlags(fs *flag.FlagSet, app *App, withChannel bool) (registryURL *string, channel *string, pubkeys *stringListFlag) {
	registryURL = fs.String("registry-url", "", "registry base URL (overrides config engine.registry_url)")
	pubkeys = &stringListFlag{}
	fs.Var(pubkeys, "pubkey", "trusted Minisign public key file or inline key (repeatable)")
	if withChannel {
		channel = fs.String("channel", "", "registry channel: stable (default) or experimental")
	}
	return registryURL, channel, pubkeys
}

// applyCommonFlagValues copies the parsed common flags onto the App. Empty
// flag values never clobber a pre-set App field (tests and future embedders
// may set the App before dispatch).
func applyCommonFlagValues(app *App, registryURL, channel *string, pubkeys *stringListFlag) {
	if registryURL != nil && strings.TrimSpace(*registryURL) != "" {
		app.RegistryURL = *registryURL
	}
	if channel != nil && strings.TrimSpace(*channel) != "" {
		app.Channel = *channel
	}
	if pubkeys != nil && len(*pubkeys) > 0 {
		app.Pubkeys = *pubkeys
	}
}
