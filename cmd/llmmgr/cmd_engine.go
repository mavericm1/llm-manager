package main

import (
	"flag"
	"fmt"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/store"
)

// parentHelpRequested reports whether a parent subcommand's argument list
// (the first argument after the parent name) requests help: -h, --help or
// the "help" subcommand form. Shared by every parent dispatcher
// (engine, catalog, profile, bench): a help request prints the structured
// parent usage to app.Stdout and exits 0, while a MISSING subcommand keeps
// exiting 2 with the usage message on stderr.
func parentHelpRequested(args []string) bool {
	return len(args) > 0 && (args[0] == "-h" || args[0] == "--help" || args[0] == "help")
}

// flagHelpRequested is parentHelpRequested restricted to the flag forms:
// leaf subcommands that accept positional arguments must not swallow a
// literal "help" positional.
func flagHelpRequested(args []string) bool {
	return len(args) > 0 && (args[0] == "-h" || args[0] == "--help")
}

// engineHelpText is the structured `llmmgr engine --help` usage printed to
// stdout (exit 0).
const engineHelpText = `llmmgr engine — manage engine packages

Usage:
  llmmgr engine <subcommand> [options]

Subcommands:
  list               List installed engines with pointer status
  recipes            List the recipe catalog with per-recipe host-compatibility verdicts
  install            Install a channel artifact for one family (<name>/<variant>)
  install-prebuilt   Install a mode = "prebuilt" recipe directly (verified upstream release asset)
  update             Refresh the channel index and update installed families
  activate           Promote an installed engine digest to active for its family
  deactivate         Clear a family's active engine pointer so new workloads do not select it
  rm                 Delete an installed engine package by digest (--force clears active/pin pointers)
  pin                Pin a family to an exact artifact digest
  unpin              Remove a family pin
  rollback           Promote the family's last-known-good digest back to active
  prune              Remove installs no pointer, pin or live lease references
  build              Build an engine from a recipe or ingest an already-staged build
  export             Export a signed offline bundle
  import             Import a signed offline bundle (zero network I/O)
  external           Inspect and validate operator-configured external inference engines

Run "llmmgr engine <subcommand> --help" for subcommand-specific options.
`

// engineCommand implements `llmmgr engine <subcommand>` (ARCHITECTURE.md
// §2/§6): engine package management separate from models — list, install,
// update, pin, unpin, rollback, prune, the phase-2 local build (build),
// the direct prebuilt-recipe install (install-prebuilt, owner-approved
// Option 1), the phase-2 signed offline bundle exchange (export/import),
// and operator-configured external inference servers (external). Every
// managed operation goes through the verified installer, which enforces
// revocations, index expiry, pins and the active / last-known-good
// pointer semantics.
func engineCommand(app *App, args []string) int {
	if parentHelpRequested(args) {
		_, _ = fmt.Fprint(app.Stdout, engineHelpText)
		return 0
	}
	if len(args) == 0 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine: a subcommand is required (list, install, install-prebuilt, recipes, update, activate, deactivate, rm, pin, unpin, rollback, prune, build, export, import, external)")
		return 2
	}
	switch args[0] {
	case "list":
		return engineListCommand(app, args[1:])
	case "install":
		return engineInstallCommand(app, args[1:])
	case "install-prebuilt":
		return engineInstallPrebuiltCommand(app, args[1:])
	case "recipes":
		return engineRecipesCommand(app, args[1:])
	case "update":
		return engineUpdateCommand(app, args[1:])
	case "activate", "promote":
		return engineActivateCommand(app, args[1:])
	case "deactivate":
		return engineDeactivateCommand(app, args[1:])
	case "rm", "remove", "delete":
		return engineRmCommand(app, args[1:])
	case "pin":
		return enginePinCommand(app, args[1:])
	case "unpin":
		return engineUnpinCommand(app, args[1:])
	case "rollback":
		return engineRollbackCommand(app, args[1:])
	case "prune":
		return enginePruneCommand(app, args[1:])
	case "build":
		return engineBuildCommand(app, args[1:])
	case "export":
		return engineExportCommand(app, args[1:])
	case "import":
		return engineImportCommand(app, args[1:])
	case "external":
		return engineExternalCommand(app, args[1:])
	default:
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr engine: unknown subcommand %q\n", args[0])
		return 2
	}
}

// engineListJSON is the machine-readable row of `engine list --json`.
type engineListJSON struct {
	Name          string `json:"name"`
	Variant       string `json:"variant"`
	Version       string `json:"version"`
	Digest        string `json:"digest"`
	Origin        string `json:"origin"`
	Active        bool   `json:"active"`
	Pinned        bool   `json:"pinned"`
	LastKnownGood bool   `json:"last_known_good"`
	Revoked       bool   `json:"revoked"`
	Backend       string `json:"backend,omitempty"`
	Linkage       string `json:"linkage,omitempty"`
	InstallDir    string `json:"install_dir,omitempty"`
}

// engineListCommand lists installed engines with their pointer status. The
// ORIGIN column makes local builds ("local-build", workstream 2B) and
// direct prebuilt-recipe installs ("prebuilt-upstream", Option 1) visually
// unmistakable from signed registry releases ("registry").
func engineListCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine list", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	asJSON := fs.Bool("json", false, "print the installed engines as a JSON array")
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	views, err := inst.List(ctx)
	if err != nil {
		return fail(app, err)
	}
	if *asJSON {
		rows := make([]engineListJSON, 0, len(views))
		for _, v := range views {
			in := v.Install
			rows = append(rows, engineListJSON{
				Name:          in.Name,
				Variant:       in.Variant,
				Version:       in.Version,
				Digest:        in.Digest,
				Origin:        in.Origin,
				Active:        v.Active,
				Pinned:        v.Pinned,
				LastKnownGood: v.LastKnownGood,
				Revoked:       v.Revoked,
				Backend:       in.Backend,
				Linkage:       in.Linkage,
				InstallDir:    in.InstallDir,
			})
		}
		if err := writeJSON(app.Stdout, rows); err != nil {
			return fail(app, err)
		}
		return 0
	}
	if len(views) == 0 {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: no engines installed (use 'llmmgr engine install <name>/<variant>' or 'llmmgr engine build')")
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "%-12s %-14s %-12s %-12s %-7s %-6s %-5s %-8s %-16s %-16s %s\n",
		"NAME", "VARIANT", "VERSION", "DIGEST", "ACTIVE", "PINNED", "LKG", "REVOKED", "BACKEND", "LINKAGE", "ORIGIN")
	for _, v := range views {
		in := v.Install
		_, _ = fmt.Fprintf(app.Stdout, "%-12s %-14s %-12s %-12s %-7s %-6s %-5s %-8s %-16s %-16s %s\n",
			in.Name, in.Variant, in.Version, shortDigest(in.Digest),
			yesNo(v.Active), yesNo(v.Pinned), yesNo(v.LastKnownGood), yesNo(v.Revoked),
			orDash(in.Backend), orDash(in.Linkage), orDash(in.Origin))
	}
	return 0
}

// splitFamily splits "<name>/<variant>" (the name may contain dots, the
// separator is the FIRST slash).
func splitFamily(s string) (string, string, error) {
	name, variant, ok := strings.Cut(s, "/")
	if !ok || name == "" || variant == "" || strings.Contains(variant, "/") {
		return "", "", fmt.Errorf("invalid family %q: expected <name>/<variant> (e.g. llama.cpp/cpu-avx2)", s)
	}
	return name, variant, nil
}

// versionString renders the immutable install version identifier.
func versionString(upstream string, recipeRevision int) string {
	return installer.VersionString(store.RegistryArtifact{
		UpstreamVersion: upstream,
		RecipeRevision:  recipeRevision,
	})
}
