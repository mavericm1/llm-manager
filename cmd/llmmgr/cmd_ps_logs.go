package main

import (
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/llm-manager/llm-manager/internal/store"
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

// logsCommand implements `llmmgr logs <instance>` (ARCHITECTURE.md §2:
// "logs reads the corresponding log, including the last failed start").
// Without an argument it lists the available instance log files.
func logsCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("logs", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	tail := fs.Int("tail", 64*1024, "maximum bytes of log to print")
	if _, err := parseInterspersed(fs, args); err != nil {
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
