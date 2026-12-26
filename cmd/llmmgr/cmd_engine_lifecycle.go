package main

import (
	"context"
	"flag"
	"fmt"
	"strings"

	"github.com/mavericm1/llm-manager/internal/engines/installer"
)

func runInstallerCmd(app *App, subcmd string, fn func(context.Context, *installer.Installer) error) int {
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	if err := fn(ctx, inst); err != nil {
		return fail(app, fmt.Errorf("%s: %w", subcmd, err))
	}
	return 0
}

func engineActivateCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine activate", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine activate <digest>")
		return 2
	}
	digest := fs.Arg(0)
	return runInstallerCmd(app, "activate", func(ctx context.Context, inst *installer.Installer) error {
		if err := inst.Promote(ctx, digest); err != nil {
			return err
		}
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: activated %s\n", shortDigest(digest))
		return nil
	})
}

func engineDeactivateCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine deactivate", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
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
	return runInstallerCmd(app, "deactivate", func(ctx context.Context, inst *installer.Installer) error {
		if err := inst.Deactivate(ctx, name, variant); err != nil {
			return err
		}
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: deactivated %s/%s\n", name, variant)
		return nil
	})
}

func engineRmCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine rm", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	force := fs.Bool("force", false, "clear active/pin pointers if the engine is currently active or pinned")
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine rm [--force] <digest>")
		return 2
	}
	return runInstallerCmd(app, "rm", func(ctx context.Context, inst *installer.Installer) error {
		res, err := inst.Remove(ctx, fs.Arg(0), *force)
		if err != nil {
			return err
		}
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: removed %s/%s %s (%s)\n", res.Name, res.Variant, res.Version, shortDigest(res.Digest))
		return nil
	})
}

func enginePinCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine pin", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 3 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine pin <name> <variant> <digest>")
		return 2
	}
	return runInstallerCmd(app, "pin", func(ctx context.Context, inst *installer.Installer) error {
		if err := inst.Pin(ctx, fs.Arg(0), fs.Arg(1), fs.Arg(2)); err != nil {
			return err
		}
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: pinned %s/%s to %s\n", fs.Arg(0), fs.Arg(1), shortDigest(fs.Arg(2)))
		return nil
	})
}

func engineUnpinCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine unpin", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 2 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine unpin <name> <variant>")
		return 2
	}
	return runInstallerCmd(app, "unpin", func(ctx context.Context, inst *installer.Installer) error {
		if err := inst.Unpin(ctx, fs.Arg(0), fs.Arg(1)); err != nil {
			return err
		}
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: unpinned %s/%s\n", fs.Arg(0), fs.Arg(1))
		return nil
	})
}

func engineRollbackCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine rollback", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 2 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine rollback <name> <variant>")
		return 2
	}
	return runInstallerCmd(app, "rollback", func(ctx context.Context, inst *installer.Installer) error {
		digest, err := inst.Rollback(ctx, fs.Arg(0), fs.Arg(1))
		if err != nil {
			return err
		}
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: rolled back %s/%s to %s\n", fs.Arg(0), fs.Arg(1), shortDigest(digest))
		return nil
	})
}

func enginePruneCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine prune", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	return runInstallerCmd(app, "prune", func(ctx context.Context, inst *installer.Installer) error {
		result, err := inst.Prune(ctx)
		if err != nil {
			return err
		}
		if len(result.Removed) == 0 {
			_, _ = fmt.Fprintln(app.Stdout, "llmmgr: nothing to prune")
			return nil
		}
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: pruned %d install(s), reconciled %d stale lease(s)\n",
			len(result.Removed), result.LeasesReconciled)
		for _, d := range result.Removed {
			_, _ = fmt.Fprintf(app.Stdout, "  removed %s\n", shortDigest(d))
		}
		return nil
	})
}
