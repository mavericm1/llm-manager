package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"strings"
	"text/tabwriter"

	internalapp "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/config"
)

func clusterCommand(app *App, args []string) int {
	const usage = "usage: llmmgr cluster status [--address host:port] [--json]"
	if len(args) == 0 || args[0] != "status" {
		if len(args) == 1 && parentHelpRequested(args) {
			_, _ = fmt.Fprintln(app.Stdout, usage)
			return 0
		}
		if len(args) == 0 {
			_, _ = fmt.Fprintln(app.Stderr, "llmmgr cluster: a subcommand is required (status)")
		} else {
			_, _ = fmt.Fprintf(app.Stderr, "llmmgr cluster: unknown subcommand %q\n", args[0])
		}
		_, _ = fmt.Fprintln(app.Stderr, usage)
		return 2
	}
	fs := flag.NewFlagSet("cluster status", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	addr := fs.String("address", app.Config.Router.Bind, "local router IP:port (default router.bind)")
	asJSON := fs.Bool("json", false, "print the cluster snapshot as JSON")
	if err := parseInterspersedWithHelp(fs, args[1:], app.Stdout); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 0 {
		fs.Usage()
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	saved, err := app.BasePaths().LoadCredentials()
	if err != nil {
		return fail(app, err)
	}
	snap, err := internalapp.RouterMetrics(ctx, *addr, saved.Resolve(app.Config.Router, "", "").APIKey)
	if err != nil {
		return fail(app, err)
	}
	c := snap.Cluster
	if c == nil {
		return fail(app, fmt.Errorf("no cluster status available from this router (check the running role and version)"))
	}
	if *asJSON {
		if err := json.NewEncoder(app.Stdout).Encode(c); err != nil {
			return fail(app, err)
		}
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "%s  nodes %d  models %d\n", c.Role, len(c.Nodes), len(c.Models))
	if c.Role == config.ClusterRoleWorker {
		_, _ = fmt.Fprintf(app.Stdout, "master %s  registered %t\n", c.Master, c.Registered)
	}
	out := tabwriter.NewWriter(app.Stdout, 0, 4, 2, ' ', 0)
	_, _ = fmt.Fprintln(out, "NODE\tSLOTS\tACTIVE\tQUEUED\tLAST SEEN")
	for _, n := range c.Nodes {
		_, _ = fmt.Fprintf(out, "%s\t%d/%d\t%d\t%d\t%ds\n", n.Address, n.Occupied, n.MaxLoaded, n.Active, n.Queued, n.AgeSeconds)
	}
	_, _ = fmt.Fprintln(out, "\nMODEL\tSTATUS\tPROVIDERS\tREADY ON\tCONFLICTS")
	for _, m := range c.Models {
		_, _ = fmt.Fprintf(out, "%q\t%s\t%s\t%s\t%s\n", m.ID, m.Status, strings.Join(m.Providers, ", "), strings.Join(m.Ready, ", "), strings.Join(m.Conflicts, ", "))
	}
	if err := out.Flush(); err != nil {
		return fail(app, err)
	}
	return 0
}
