package main

import (
	"flag"
	"fmt"
	"strings"
)

// engineActivateCommand implements `llmmgr engine activate <digest>`:
// promote an installed engine digest to active for its family.
func engineActivateCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine activate", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine activate <digest>")
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	digest := fs.Arg(0)
	if err := inst.Promote(ctx, digest); err != nil {
		return fail(app, fmt.Errorf("activate: %w", err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: activated %s\n", shortDigest(digest))
	return 0
}

// engineDeactivateCommand implements `llmmgr engine deactivate <name> <variant>`
// (also accepting `<name>/<variant>` as a single positional argument).
func engineDeactivateCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine deactivate", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	var name, variant string
	switch fs.NArg() {
	case 1:
		parts := strings.SplitN(fs.Arg(0), "/", 2)
		if len(parts) != 2 || strings.TrimSpace(parts[0]) == "" || strings.TrimSpace(parts[1]) == "" {
			_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine deactivate <name> <variant>")
			return 2
		}
		name, variant = parts[0], parts[1]
	case 2:
		name, variant = fs.Arg(0), fs.Arg(1)
	default:
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine deactivate <name> <variant>")
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	if err := inst.Deactivate(ctx, name, variant); err != nil {
		return fail(app, fmt.Errorf("deactivate: %w", err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: deactivated %s/%s\n", name, variant)
	return 0
}

// engineRmCommand implements `llmmgr engine rm [--force] <digest>`: delete
// one installed engine package (refuses live process leases even with --force;
// without --force also refuses active or pinned installs).
func engineRmCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine rm", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	force := fs.Bool("force", false, "clear active/pin pointers if the engine is currently active or pinned")
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine rm [--force] <digest>")
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	res, err := inst.Remove(ctx, fs.Arg(0), *force)
	if err != nil {
		return fail(app, fmt.Errorf("rm: %w", err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: removed %s/%s %s (%s)\n", res.Name, res.Variant, res.Version, shortDigest(res.Digest))
	return 0
}

// enginePinCommand implements `llmmgr engine pin <name> <variant> <digest>`.
func enginePinCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine pin", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 3 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine pin <name> <variant> <digest>")
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	if err := inst.Pin(ctx, fs.Arg(0), fs.Arg(1), fs.Arg(2)); err != nil {
		return fail(app, fmt.Errorf("pin: %w", err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: pinned %s/%s to %s\n", fs.Arg(0), fs.Arg(1), shortDigest(fs.Arg(2)))
	return 0
}

// engineUnpinCommand implements `llmmgr engine unpin <name> <variant>`.
func engineUnpinCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine unpin", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 2 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine unpin <name> <variant>")
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	if err := inst.Unpin(ctx, fs.Arg(0), fs.Arg(1)); err != nil {
		return fail(app, fmt.Errorf("unpin: %w", err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: unpinned %s/%s\n", fs.Arg(0), fs.Arg(1))
	return 0
}

// engineRollbackCommand implements `llmmgr engine rollback <name> <variant>`:
// promote the family's last-known-good digest back to active.
func engineRollbackCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine rollback", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 2 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine rollback <name> <variant>")
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	digest, err := inst.Rollback(ctx, fs.Arg(0), fs.Arg(1))
	if err != nil {
		return fail(app, fmt.Errorf("rollback: %w", err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: rolled back %s/%s to %s\n", fs.Arg(0), fs.Arg(1), shortDigest(digest))
	return 0
}

// enginePruneCommand implements `llmmgr engine prune`: remove installs no
// pointer, pin or live lease references (ARCHITECTURE.md §6).
func enginePruneCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine prune", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	result, err := inst.Prune(ctx)
	if err != nil {
		return fail(app, fmt.Errorf("prune: %w", err))
	}
	if len(result.Removed) == 0 {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: nothing to prune")
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: pruned %d install(s), reconciled %d stale lease(s)\n",
		len(result.Removed), result.LeasesReconciled)
	for _, d := range result.Removed {
		_, _ = fmt.Fprintf(app.Stdout, "  removed %s\n", shortDigest(d))
	}
	return 0
}
