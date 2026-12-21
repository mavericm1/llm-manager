package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/tui"
)

// tuiCommand implements `llmmgr tui`: the built-in Terminal User
// Interface — the full llmmgr control plane (serve, run, models, hub,
// engines, catalog, aliases, profiles, bench, optimize, logs, config) in
// a Bubble Tea application over the exact same internal packages and
// invariants as the CLI.
func tuiCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("tui", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	tabName := fs.String("tab", "dashboard", "initial tab: dashboard, models, hub, infer, downloads, engines, catalog, aliases, profiles, logs, bench or config")
	// The common registry flags of every other networked command, so
	// `llmmgr tui --registry-url ... --channel ... --pubkey ...` behaves
	// exactly like the CLI commands.
	registryURL, channel, pubkeys := applyCommonFlags(fs, app, true)
	noMouse := fs.Bool("no-mouse", false, "disable mouse support (clicks and wheel scrolling)")
	fs.Usage = func() {
		_, _ = fmt.Fprint(app.Stdout, `usage: llmmgr tui [options]

Start the interactive terminal user interface.

options:
  --tab             initial tab (default "dashboard")
  --no-mouse        disable mouse support (clicks and wheel scrolling)
  --registry-url    registry base URL (overrides config engine.registry_url)
  --channel         registry channel: stable (default) or experimental
  --pubkey          trusted Minisign public key file or inline key (repeatable)
  -h                print this help
`)
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	applyCommonFlagValues(app, registryURL, channel, pubkeys)
	startTab, ok := tui.TabFromName(*tabName)
	if !ok {
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr tui: unknown --tab %q (want dashboard, models, hub, infer, downloads, engines, catalog, aliases, profiles, logs, bench or config)\n", *tabName)
		return 2
	}
	return runTUI(app, startTab, tui.TabWantsProfilesView(*tabName), tui.TabWantsDownloadsView(*tabName), *noMouse)
}

// runTUI builds the TUI service over the App wiring, reattaches any live
// detached `serve`/`run` sessions, runs the Bubble Tea program and shuts
// down cleanly on stop/error — or leaves detached subprocesses running when
// the user explicitly chooses Detach & quit (for automatic reattach next
// time `llmmgr tui` runs).
func runTUI(app *App, startTab tui.Tab, profilesView, downloadsView, noMouse bool) int {
	// Resolve our own executable path so TUI-started `serve` and `run`
	// sessions run as detached `Setsid: true` subprocesses that survive
	// detach and reattach cleanly on the next launch.
	selfBin := ""
	if exe, err := os.Executable(); err == nil {
		if realExe, rerr := filepath.EvalSymlinks(exe); rerr == nil {
			exe = realExe
		}
		selfBin = exe
	}

	// Non-fatal service warnings are routed into the TUI activity feed
	// (never stderr — the alternate screen owns it). The buffered channel
	// is drained by the model's tick; a full sink drops warnings instead
	// of blocking the producer.
	warnCh := make(chan string, 64)
	svc, err := tui.NewService(tui.ServiceConfig{
		// The XDG BASE layout: the TUI applies the config.toml [paths]
		// overrides itself (from app.Config) and re-applies them on every
		// SaveConfig/ReloadConfig, so clearing an override in the TUI
		// cleanly reverts to the XDG default.
		Paths:                 app.BasePaths(),
		Config:                app.Config,
		Aliases:               app.Aliases,
		Version:               app.Version,
		Commit:                app.Commit,
		Date:                  app.Date,
		RegistryURL:           app.RegistryURL,
		Channel:               app.Channel,
		Pubkeys:               app.Pubkeys,
		RecipesFS:             app.RecipesFS,
		RecipesRoot:           app.RecipesRoot,
		AllowInsecureLoopback: app.AllowInsecureLoopback,
		DisableEmbeddedKeys:   app.DisableEmbeddedKeys,
		LoaderOverride:        app.loaderOverride,
		SelfBinary:            selfBin,
		Warn: func(format string, args ...any) {
			select {
			case warnCh <- "warning: " + fmt.Sprintf(format, args...):
			default: // sink full: dropping a warning beats blocking.
			}
		},
	})
	if err != nil {
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr: %v\n", err)
		return 1
	}

	rt := tui.NewRuntimeManager(svc)
	cmdCtx, cmdCancel := app.commandContext()
	defer cmdCancel()
	reattachCtx, reattachCancel := context.WithTimeout(cmdCtx, 5*time.Second)
	reattached := rt.Reattach(reattachCtx)
	reattachCancel()

	model := tui.New(svc, rt, startTab)
	defer model.CancelJobs()
	model.AttachWarningSink(warnCh)
	model.NotifyReattached(reattached)
	if profilesView {
		model.SetAliasesProfilesView(1) // --tab profiles opens the profiles sub-view
	}
	if downloadsView {
		model.SetHubDownloadsView(true) // --tab downloads opens the Hub Downloads sub-view
	}
	programOptions := []tea.ProgramOption{
		tea.WithAltScreen(),
		tea.WithInput(app.Stdin),
		tea.WithOutput(app.Stdout),
	}
	if !noMouse {
		// Mouse navigation: clickable tabs, action buttons and table rows
		// plus wheel scrolling (--no-mouse disables it so terminals with
		// flaky mouse reporting keep pure keyboard control).
		programOptions = append(programOptions, tea.WithMouseCellMotion())
	}
	program := tea.NewProgram(model, programOptions...)
	if _, runErr := program.Run(); runErr != nil {
		// Still shut everything down before reporting the failure.
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		if serr := rt.ShutdownAll(shutdownCtx); serr != nil {
			_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: shutdown: %v\n", serr)
		}
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr: tui: %v\n", runErr)
		return 1
	}

	if model.Detached() {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: detached — %s left running; run 'llmmgr tui' to reattach\n",
			model.DetachedSummary())
		return 0
	}

	shutdownCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if err := rt.ShutdownAll(shutdownCtx); err != nil {
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: shutdown: %v\n", err)
		return 1
	}
	return 0
}
