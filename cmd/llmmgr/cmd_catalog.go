package main

import (
	"flag"
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/llm-manager/llm-manager/internal/profiles"
	"github.com/llm-manager/llm-manager/internal/store"
)

// catalogCommand implements `llmmgr catalog <add|list|rm>`: management of
// the downloadable-model catalog (downloadableModels.json, ARCHITECTURE.md
// §3/§9) — the router-allowed model definitions, distinct from CLI aliases.
func catalogCommand(app *App, args []string) int {
	if len(args) == 0 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr catalog: a subcommand is required (add, list, rm)")
		return 2
	}
	switch args[0] {
	case "add":
		return catalogAddCommand(app, args[1:])
	case "list":
		return catalogListCommand(app, args[1:])
	case "rm":
		return catalogRmCommand(app, args[1:])
	default:
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr catalog: unknown subcommand %q\n", args[0])
		return 2
	}
}

// catalogAddCommand implements `llmmgr catalog add <id> <hf-ref>`: register
// one router-allowed downloadable model. The store enforces the frozen
// invariants (key == id, hf_ref "hf:" prefix, lowercase quant).
func catalogAddCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("catalog add", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	quant := fs.String("quant", "", "quantization (normalized to lowercase)")
	revision := fs.String("revision", "", "pinned revision or ref (default: main)")
	description := fs.String("description", "", "human-readable description")
	enginePolicy := fs.String("engine-policy", "auto", "engine selection policy: auto or an explicit family")
	capabilities := fs.String("capabilities", "", "comma-separated capability slugs (e.g. chat,completions)")
	noRouter := fs.Bool("no-router", false, "register the model without exposing it on the router")
	profileName := fs.String("profile", "", "named runtime profile from profiles.toml persisted with the entry (explicit flags override it)")
	rt := registerRuntimeFlags(fs)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr catalog add [options] <id> <hf-ref>\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 2 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr catalog add: an <id> and an <hf-ref> are required")
		fs.Usage()
		return 2
	}
	id, ref := fs.Arg(0), fs.Arg(1)
	if strings.TrimSpace(id) == "" {
		return fail(app, fmt.Errorf("catalog id must not be empty"))
	}
	if !strings.HasPrefix(ref, "hf:") {
		return fail(app, fmt.Errorf("catalog hf_ref %q must start with \"hf:\" (canonical form hf:<org>/<repo>[:<quant>][@<rev>])", ref))
	}

	ctx, cancel := app.commandContext()
	defer cancel()
	var caps []string
	for _, c := range strings.Split(*capabilities, ",") {
		if c = strings.TrimSpace(c); c != "" {
			caps = append(caps, c)
		}
	}
	// Runtime profile persistence (2A): when the user expressed runtime
	// intent (--profile or any runtime flag), persist the merged,
	// normalized options (plus the fingerprint metadata key) so serve
	// provisions the entry with them. Otherwise runtime_options stays nil
	// (the historical behavior).
	runtimeOpts, oerr := resolveRuntimeOptions(app, *profileName, rt)
	if oerr != nil {
		return fail(app, oerr)
	}
	var runtimeMap map[string]any
	if strings.TrimSpace(*profileName) != "" || runtimeIntentPresent(fs) {
		runtimeMap = profiles.ToMap(runtimeOpts)
		runtimeMap[profiles.FingerprintKey] = profiles.Fingerprint(runtimeOpts)
	}
	err := app.Stores().DownloadableModels().Update(ctx, func(d *store.DownloadableModelsDoc) error {
		d.Models[id] = store.DownloadableModel{
			ID:             id,
			HFRef:          ref,
			Quant:          strings.ToLower(strings.TrimSpace(*quant)),
			Revision:       strings.TrimSpace(*revision),
			Description:    strings.TrimSpace(*description),
			EnginePolicy:   strings.TrimSpace(*enginePolicy),
			RuntimeOptions: runtimeMap,
			Capabilities:   caps,
			RouterExposed:  !*noRouter,
			UpdatedAt:      time.Now().UTC().Format(time.RFC3339),
		}
		return nil
	})
	if err != nil {
		return fail(app, fmt.Errorf("catalog add %s: %w", id, err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: catalog %s -> %s\n", id, ref)
	return 0
}

// catalogListCommand lists the configured downloadable models.
func catalogListCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("catalog list", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	asJSON := fs.Bool("json", false, "print the catalog entries as a JSON array")
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	doc, err := app.Stores().DownloadableModels().Read(ctx)
	if err != nil {
		return fail(app, err)
	}
	ids := make([]string, 0, len(doc.Models))
	for id := range doc.Models {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	if *asJSON {
		rows := make([]store.DownloadableModel, 0, len(ids))
		for _, id := range ids {
			rows = append(rows, doc.Models[id])
		}
		if err := writeJSON(app.Stdout, rows); err != nil {
			return fail(app, err)
		}
		return 0
	}
	if len(doc.Models) == 0 {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: catalog is empty (use 'llmmgr catalog add <id> <hf-ref>')")
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "%-20s %-36s %-10s %-12s %-8s %-12s %s\n",
		"ID", "HF_REF", "QUANT", "REVISION", "ROUTER", "ENGINE", "CAPABILITIES")
	for _, id := range ids {
		m := doc.Models[id]
		_, _ = fmt.Fprintf(app.Stdout, "%-20s %-36s %-10s %-12s %-8s %-12s %s\n",
			m.ID, m.HFRef, orDash(m.Quant), orDash(m.Revision),
			yesNo(m.RouterExposed), orDash(m.EnginePolicy), strings.Join(m.Capabilities, ","))
		if m.Description != "" {
			_, _ = fmt.Fprintf(app.Stdout, "%-20s %s\n", "", m.Description)
		}
	}
	return 0
}

// catalogRmCommand removes one catalog entry.
func catalogRmCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("catalog rm", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr catalog rm <id>")
		return 2
	}
	id := fs.Arg(0)
	ctx, cancel := app.commandContext()
	defer cancel()
	err := app.Stores().DownloadableModels().Update(ctx, func(d *store.DownloadableModelsDoc) error {
		if _, ok := d.Models[id]; !ok {
			return fmt.Errorf("catalog: model %q is not configured", id)
		}
		delete(d.Models, id)
		return nil
	})
	if err != nil {
		return fail(app, err)
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: removed catalog entry %s\n", id)
	return 0
}
