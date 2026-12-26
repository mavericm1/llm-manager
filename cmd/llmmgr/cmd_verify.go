package main

import (
	"errors"
	"flag"
	"fmt"
	"strings"

	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/store"
)

func verifyCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("verify", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	all := fs.Bool("all", false, "check every local model set")
	asJSON := fs.Bool("json", false, "print a JSON array of set and member results")
	fs.Usage = func() {
		_, _ = fmt.Fprintln(fs.Output(), "usage: llmmgr verify <query> | --all [--json]")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if (*all && fs.NArg() != 0) || (!*all && (fs.NArg() != 1 || strings.TrimSpace(fs.Arg(0)) == "")) {
		fs.Usage()
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	models := modelstore.NewManager(app.Paths, app.Stores(), nil, nil)
	var sets []store.ModelSet
	if *all {
		var err error
		sets, err = models.List(ctx)
		if err != nil {
			return fail(app, err)
		}
	} else {
		set, err := models.Lookup(ctx, fs.Arg(0))
		if err != nil {
			return fail(app, err)
		}
		sets = []store.ModelSet{set}
	}
	reports := make([]modelstore.Verification, 0, len(sets))
	code := 0
	for _, set := range sets {
		if !*asJSON {
			_, _ = fmt.Fprintf(app.Stdout, "%s (%s)\n", modelDisplayID(set), shortDigest(set.SetDigest))
		}
		report, err := models.Verify(ctx, set)
		if err != nil {
			return fail(app, err)
		}
		if !report.OK {
			code = 1
		}
		if *asJSON {
			reports = append(reports, report)
			continue
		}
		for _, member := range report.Members {
			_, _ = fmt.Fprintf(app.Stdout, "  %-16s %s\n", member.Status, member.RelativePath)
			if member.DefaultLink {
				_, _ = fmt.Fprintln(app.Stdout, "    Import link found in the default data directory outside paths.models_dir.")
			}
		}
	}
	if *asJSON {
		if err := writeJSON(app.Stdout, reports); err != nil {
			return fail(app, err)
		}
	} else if len(sets) == 0 {
		_, _ = fmt.Fprintln(app.Stdout, "No local models to verify.")
	}
	return code
}
