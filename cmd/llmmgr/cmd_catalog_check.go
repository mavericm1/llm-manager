package main

import (
	"errors"
	"flag"
	"fmt"
	"slices"
	"strings"

	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/router"
)

type offlineCatalogBackend struct {
	*App
}

func (b offlineCatalogBackend) ModelManager() (*modelstore.Manager, error) {
	return modelstore.NewManager(b.Paths, b.Stores(), nil, nil), nil
}

// Only export operator diagnostics. A resolved workload can contain local
// paths, engine arguments and environment overrides.
type catalogCheck struct {
	ID          string   `json:"id"`
	Provisioned bool     `json:"provisioned"`
	Engine      string   `json:"engine,omitempty"`
	Endpoints   []string `json:"endpoints"`
	Operations  []string `json:"operations"`
	Problem     string   `json:"problem,omitempty"`
}

func checkCatalogEntry(e router.CatalogEntry, required string) catalogCheck {
	row := catalogCheck{ID: e.PublicID, Provisioned: e.Provisioned, Endpoints: e.InferenceEndpoints(), Operations: e.Operations()}
	if !e.Provisioned {
		row.Problem = catalogEntryStatus(e)
		return row
	}
	row.Engine = e.Workload.Engine.Name
	if variant := e.Workload.Engine.Variant; variant != "" {
		row.Engine += "/" + variant
	}
	if required != "" && !slices.Contains(row.Endpoints, required) && !slices.Contains(row.Operations, required) {
		row.Problem = fmt.Sprintf("required route %q is unavailable", required)
	}
	return row
}

func catalogCheckCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("catalog check", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	asJSON := fs.Bool("json", false, "print a JSON array of local provisioning results")
	require := fs.String("require", "", "require a POST path or a method and path from catalog list --operations")
	fs.Usage = func() {
		_, _ = fmt.Fprintln(fs.Output(), "usage: llmmgr catalog check [id] [--require route] [--json]")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	id := strings.TrimSpace(fs.Arg(0))
	route := strings.TrimSpace(*require)
	if fs.NArg() > 1 || (fs.NArg() == 1 && id == "") || (flagExplicitlySet(fs, "require") && (route == "" || id == "")) {
		fs.Usage()
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	svc := app.workloads()
	svc.Backend = offlineCatalogBackend{app}
	svc.ProfileWarning = func(w string) { svc.Warn("warning: %s", w) }
	rows := []catalogCheck{}
	if id == "" {
		entries, _, err := svc.BuildServeCatalog(ctx)
		if err != nil {
			return fail(app, err)
		}
		for _, item := range entries {
			rows = append(rows, checkCatalogEntry(item.Entry, ""))
		}
	} else {
		doc, err := app.Stores().DownloadableModels().Read(ctx)
		if err != nil {
			return fail(app, err)
		}
		if m, ok := doc.Models[id]; ok && m.RouterExposed {
			models, err := svc.ModelManager()
			if err != nil {
				return fail(app, err)
			}
			rows = append(rows, checkCatalogEntry(svc.ResolveCatalogEntry(ctx, models, m), route))
		} else {
			rows = append(rows, catalogCheck{ID: id, Problem: "ID is absent or not exposed on this router", Endpoints: []string{}, Operations: []string{}})
		}
	}
	if err := ctx.Err(); err != nil {
		return fail(app, err)
	}
	code := 0
	if len(rows) == 0 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr: no local catalog IDs are exposed")
		code = 1
	}
	for _, row := range rows {
		status := "provisioned via " + row.Engine
		if row.Problem != "" {
			code = 1
			status = row.Problem
		}
		if !*asJSON {
			_, _ = fmt.Fprintf(app.Stdout, "%s\t%s\n", row.ID, status)
		}
	}
	if *asJSON {
		if err := writeJSON(app.Stdout, rows); err != nil {
			return fail(app, err)
		}
	}
	return code
}
