package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/mavericm1/llm-manager/internal/store"
	"github.com/mavericm1/llm-manager/internal/tui"
)

// psCommand implements `llmmgr ps` (ARCHITECTURE.md §2: "shows managed
// instances, workload, engine digest, PID and state"). It reads the
// persisted process leases (PID + process start identity), reconciling
// stale entries, so it works from any process.
//
// The INSTANCE column prints the lease ID — the exact supervisor instance
// ID (`<workload>-N`), which is also the stem of the per-instance log
// file (<LogsDir>/<instance>.log). Copy-pasting it into `llmmgr logs
// <instance>` therefore always works (the former WorkloadID rendering
// dropped the per-process "-N" suffix and did not name any log file).
func psCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("ps", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	asJSON := fs.Bool("json", false, "print the process leases as a JSON array")
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	sup, err := app.Supervisor()
	if err != nil {
		return fail(app, err)
	}
	leases, err := sup.ListLeases(ctx)
	if err != nil {
		return fail(app, err)
	}
	if *asJSON {
		if leases == nil {
			leases = []store.ProcessLease{}
		}
		sort.Slice(leases, func(i, j int) bool { return leases[i].CreatedAt < leases[j].CreatedAt })
		if err := writeJSON(app.Stdout, leases); err != nil {
			return fail(app, err)
		}
		return 0
	}
	if len(leases) == 0 {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: no managed instances (use 'llmmgr run' or 'llmmgr serve')")
		return 0
	}
	sort.Slice(leases, func(i, j int) bool { return leases[i].CreatedAt < leases[j].CreatedAt })
	_, _ = fmt.Fprintf(app.Stdout, "%-28s %-10s %-8s %-22s %-14s %-14s %s\n",
		"INSTANCE", "STATE", "PID", "ENDPOINT", "ENGINE", "MODEL", "CREATED")
	for _, l := range leases {
		_, _ = fmt.Fprintf(app.Stdout, "%-28s %-10s %-8d %-22s %-14s %-14s %s\n",
			l.LeaseID, l.State, l.PID, l.Endpoint,
			shortDigest(l.EngineDigest), shortDigest(l.ModelSetDigest), l.CreatedAt)
	}
	return 0
}

// logsHelpText is the structured `llmmgr logs --help` usage printed to
// stdout (exit 0).
const logsHelpText = `llmmgr logs — read, prune and delete engine/server logs

Usage:
  llmmgr logs                               List available log files
  llmmgr logs [--tail <bytes>] <instance>   Print the tail of one log file
  llmmgr logs prune [--dry-run]             Delete all inactive log files (keeps active logs)
  llmmgr logs rm [--force] <log-id>...      Delete chosen log file(s) (refuses active logs without --force)

Aliases:
  rm: delete, remove

Run "llmmgr logs prune --help" or "llmmgr logs rm --help" for subcommand-specific options.
`

// logsCommand implements `llmmgr logs <instance>` (ARCHITECTURE.md §2:
// "logs reads the corresponding log, including the last failed start"), plus
// `llmmgr logs prune [--dry-run]` and `llmmgr logs rm [--force] <log-id>...`.
// Without an argument it lists the available instance log files.
func logsCommand(app *App, args []string) int {
	if parentHelpRequested(args) {
		_, _ = fmt.Fprint(app.Stdout, logsHelpText)
		return 0
	}
	if len(args) > 0 {
		switch args[0] {
		case "prune":
			return logsPruneCommand(app, args[1:])
		case "rm", "delete", "remove":
			return logsRmCommand(app, args[1:])
		}
	}

	fs := flag.NewFlagSet("logs", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	tail := fs.Int("tail", 64*1024, "maximum bytes of log to print")
	if _, err := parseInterspersed(fs, args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if *tail <= 0 {
		return fail(app, fmt.Errorf("--tail must be positive"))
	}

	ids, err := instanceLogIDs(app.Paths.LogsDir())
	if err != nil {
		return fail(app, err)
	}
	if fs.NArg() == 0 {
		if len(ids) == 0 {
			_, _ = fmt.Fprintln(app.Stdout, "llmmgr: no engine logs yet")
			return 0
		}
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: instance logs:")
		for _, id := range ids {
			_, _ = fmt.Fprintf(app.Stdout, "  %s\n", id)
		}
		_, _ = fmt.Fprintln(app.Stdout, "usage: llmmgr logs <instance>")
		return 0
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr logs: exactly one instance is required")
		fs.Usage()
		return 2
	}
	instance := fs.Arg(0)

	sup, err := app.Supervisor()
	if err != nil {
		return fail(app, err)
	}
	content, err := sup.ReadLogFile(instance, *tail)
	if err != nil {
		if len(ids) > 0 {
			return fail(app, fmt.Errorf("%w (available: %s)", err, strings.Join(ids, ", ")))
		}
		return fail(app, err)
	}
	if content == "" {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: log for %s is empty\n", instance)
		return 0
	}
	_, _ = fmt.Fprint(app.Stdout, content)
	if !strings.HasSuffix(content, "\n") {
		_, _ = fmt.Fprintln(app.Stdout)
	}
	return 0
}

// logsPruneCommand implements `llmmgr logs prune [--dry-run]`: removes every
// inactive .log file in LogsDir while preserving active logs (open write FDs,
// live verified process leases, and live verified detached TUI sessions).
func logsPruneCommand(app *App, args []string) int {
	const pruneUsage = `usage: llmmgr logs prune [--dry-run]

Delete all inactive .log files in the logs directory while keeping active logs.

options:
  --dry-run    show inactive logs that would be removed without deleting them
`
	if flagHelpRequested(args) {
		_, _ = fmt.Fprint(app.Stdout, pruneUsage)
		return 0
	}
	fs := flag.NewFlagSet("logs prune", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	dryRun := fs.Bool("dry-run", false, "show inactive logs that would be removed without deleting them")
	fs.Usage = func() {
		_, _ = fmt.Fprint(app.Stderr, pruneUsage)
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 0 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr logs prune: unexpected positional arguments")
		fs.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()
	res, err := tui.PruneLogFiles(ctx, app.Paths, app.Stores(), nil, *dryRun)
	if err != nil {
		return fail(app, fmt.Errorf("logs prune: %w", err))
	}
	if len(res.Removed) == 0 {
		if len(res.KeptActive) > 0 {
			_, _ = fmt.Fprintf(app.Stdout, "llmmgr: nothing to prune (%d active log(s) kept)\n", len(res.KeptActive))
		} else {
			_, _ = fmt.Fprintln(app.Stdout, "llmmgr: nothing to prune")
		}
		return 0
	}
	if *dryRun {
		if len(res.KeptActive) > 0 {
			_, _ = fmt.Fprintf(app.Stdout, "llmmgr: would prune %d inactive log(s) (%s), keeping %d active\n",
				len(res.Removed), tui.HumanBytes(res.BytesFreed), len(res.KeptActive))
		} else {
			_, _ = fmt.Fprintf(app.Stdout, "llmmgr: would prune %d inactive log(s) (%s)\n",
				len(res.Removed), tui.HumanBytes(res.BytesFreed))
		}
		for _, item := range res.Removed {
			_, _ = fmt.Fprintf(app.Stdout, "  would remove %s (%s)\n", item.ID, tui.HumanBytes(item.Bytes))
		}
		return 0
	}
	if len(res.KeptActive) > 0 {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: pruned %d inactive log(s), freed %s (kept %d active)\n",
			len(res.Removed), tui.HumanBytes(res.BytesFreed), len(res.KeptActive))
	} else {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: pruned %d inactive log(s), freed %s\n",
			len(res.Removed), tui.HumanBytes(res.BytesFreed))
	}
	for _, item := range res.Removed {
		_, _ = fmt.Fprintf(app.Stdout, "  removed %s (%s)\n", item.ID, tui.HumanBytes(item.Bytes))
	}
	return 0
}

// logsRmCommand implements `llmmgr logs rm [--force] <log-id>...` (with
// `delete` and `remove` aliases): deletes chosen log file(s) by ID/stem
// (with or without `.log`), refusing active logs unless --force is set.
func logsRmCommand(app *App, args []string) int {
	const rmUsage = `usage: llmmgr logs rm [--force] <log-id>...

Delete chosen log file(s) by ID/stem (accepts with or without .log suffix).
Active logs are refused unless --force is passed.

options:
  --force    delete even if the log is currently active
`
	if flagHelpRequested(args) {
		_, _ = fmt.Fprint(app.Stdout, rmUsage)
		return 0
	}
	fs := flag.NewFlagSet("logs rm", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	force := fs.Bool("force", false, "delete even if the log is currently active")
	fs.Usage = func() {
		_, _ = fmt.Fprint(app.Stderr, rmUsage)
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() < 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr logs rm: at least one log id is required")
		fs.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()

	failed := false
	for _, rawID := range fs.Args() {
		res, err := tui.DeleteLogFile(ctx, app.Paths, app.Stores(), nil, rawID, *force)
		if err != nil {
			_, _ = fmt.Fprintf(app.Stderr, "llmmgr: logs rm %s: %v\n", rawID, err)
			failed = true
			continue
		}
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: removed log %s (%s)\n", res.ID, tui.HumanBytes(res.BytesFreed))
	}
	if failed {
		return 1
	}
	return 0
}

// instanceLogIDs lists the instance log file identifiers (file stems) in
// the logs directory, sorted.
func instanceLogIDs(logsDir string) ([]string, error) {
	entries, err := os.ReadDir(logsDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("llmmgr: read logs dir: %w", err)
	}
	var ids []string
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".log") {
			continue
		}
		ids = append(ids, strings.TrimSuffix(e.Name(), ".log"))
	}
	sort.Strings(ids)
	return ids, nil
}
