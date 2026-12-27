package main

import (
	"flag"
	"fmt"
	"sort"
	"strings"
	"time"

	workloads "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// catalogHelpText is the structured `llmmgr catalog --help` usage printed
// to stdout (exit 0).
const catalogHelpText = `llmmgr catalog — manage the downloadable-model catalog

Usage:
  llmmgr catalog <subcommand> [options]

Subcommands:
  add                Register one router-allowed downloadable model
  list               List the configured catalog entries
  check              Check local provisioning and required routes before serving
  rm                 Remove one catalog entry

Run "llmmgr catalog <subcommand> --help" for subcommand-specific options.
`

// catalogCommand implements `llmmgr catalog <add|list|check|rm>`: management of
// the downloadable-model catalog (downloadableModels.json, ARCHITECTURE.md
// §3/§9) — the router-allowed model definitions, distinct from CLI aliases.
func catalogCommand(app *App, args []string) int {
	if parentHelpRequested(args) {
		_, _ = fmt.Fprint(app.Stdout, catalogHelpText)
		return 0
	}
	if len(args) == 0 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr catalog: a subcommand is required (add, list, check, rm)")
		return 2
	}
	switch args[0] {
	case "add":
		return catalogAddCommand(app, args[1:])
	case "list":
		return catalogListCommand(app, args[1:])
	case "check":
		return catalogCheckCommand(app, args[1:])
	case "rm":
		return catalogRmCommand(app, args[1:])
	default:
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr catalog: unknown subcommand %q\n", args[0])
		return 2
	}
}

// catalogAddCommand implements `llmmgr catalog add <id> <ref>`: register
// one router-allowed downloadable model. <ref> is an explicit
// "hf:<org>/<repo>[:<quant>][@<rev>]", "local:<repo>[:<quant>][@<rev>]" or
// "sha256:<64-hex>" reference, OR the alias / digest prefix of an already
// imported local model (resolved to its canonical source reference). The
// store enforces the frozen invariants (key == id, hf_ref prefix, lowercase
// quant; store-layout.md §3.2).
func catalogAddCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("catalog add", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	quant := fs.String("quant", "", "quantization (normalized to lowercase)")
	revision := fs.String("revision", "", "pinned revision or ref (default: main)")
	description := fs.String("description", "", "human-readable description")
	enginePolicy := fs.String("engine-policy", "auto", "engine selection policy: auto, an explicit family, or external:<name>")
	capabilities := fs.String("capabilities", "", "comma-separated capability slugs (e.g. chat,completions,embeddings,vision,multimodal,image_generation)")
	noRouter := fs.Bool("no-router", false, "register the model without exposing it on the router")
	profileName := fs.String("profile", "", "named runtime profile from profiles.toml persisted with the entry (explicit flags override it)")
	rt := registerRuntimeFlags(fs)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr catalog add [options] <id> <ref>\n\n"+
			"<ref> is one of:\n"+
			"  hf:<org>/<repo>[:<quant>][@<rev>]     canonical Hub reference\n"+
			"  local:<repo>[:<quant>][@<rev>]        locally imported model set\n"+
			"  sha256:<64-hex>                       exact model set digest\n"+
			"  <alias|digest-prefix>                 an imported local model (resolved to its canonical ref)\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 2 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr catalog add: an <id> and a <ref> are required")
		fs.Usage()
		return 2
	}
	id, ref := fs.Arg(0), strings.TrimSpace(fs.Arg(1))
	if strings.TrimSpace(id) == "" {
		return fail(app, fmt.Errorf("catalog id must not be empty"))
	}

	policy := strings.TrimSpace(*enginePolicy)
	if extName, isExt := config.ParseExternalEnginePolicy(policy); isExt {
		if err := config.ValidateExternalEngineName(extName); err != nil {
			return fail(app, fmt.Errorf("invalid --engine-policy %q: %w", policy, err))
		}
		policy = config.FormatExternalEnginePolicy(extName)
	}

	ctx, cancel := app.commandContext()
	defer cancel()

	// Reference resolution: explicit "hf:", "local:" and "sha256:" refs
	// pass through (the store validates their exact shape on write). Any
	// other argument must resolve to an already-imported local model by
	// alias or digest prefix; the entry then records the set's canonical
	// source reference (or its "sha256:" set digest).
	quantValue := strings.ToLower(strings.TrimSpace(*quant))
	if !strings.HasPrefix(ref, store.RefPrefixHub) &&
		!strings.HasPrefix(ref, store.RefPrefixLocal) &&
		!strings.HasPrefix(ref, store.RefPrefixSetDigest) {
		models, merr := app.ModelManager()
		if merr != nil {
			return fail(app, merr)
		}
		set, lerr := models.Lookup(ctx, ref)
		if lerr != nil {
			return fail(app, fmt.Errorf("catalog ref %q does not resolve to a local model: %w; "+
				"use \"hf:<org>/<repo>[:<quant>][@<rev>]\", \"local:<repo>[:<quant>][@<rev>]\", "+
				"\"sha256:<64-hex set digest>\", or the alias/digest prefix of an imported local model", ref, lerr))
		}
		if strings.HasPrefix(set.Source, store.RefPrefixHub) || strings.HasPrefix(set.Source, store.RefPrefixLocal) {
			ref = set.Source
		} else {
			ref = store.RefPrefixSetDigest + set.SetDigest
		}
		// Default the quant to the resolved set's quant (lowercased) when
		// --quant was not passed and the ref does not already carry one.
		if quantValue == "" && set.Quant != "" && !workloads.RefCarriesQuantSuffix(ref) {
			quantValue = strings.ToLower(set.Quant)
		}
	}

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
	entry := store.DownloadableModel{
		ID:             id,
		HFRef:          ref,
		Quant:          quantValue,
		Revision:       strings.TrimSpace(*revision),
		Description:    strings.TrimSpace(*description),
		EnginePolicy:   policy,
		RuntimeOptions: runtimeMap,
		Capabilities:   caps,
		RouterExposed:  !*noRouter,
		UpdatedAt:      time.Now().UTC().Format(time.RFC3339),
	}
	err := app.Stores().DownloadableModels().Update(ctx, func(d *store.DownloadableModelsDoc) error {
		d.Models[id] = entry
		return nil
	})
	if err != nil {
		return fail(app, fmt.Errorf("catalog add %s: %w", id, err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: catalog %s -> %s\n", id, ref)

	if extName, isExt := config.ParseExternalEnginePolicy(entry.EnginePolicy); isExt {
		cfgPath := app.BasePaths().ExternalEnginesFile()
		extCfg, extErr := config.LoadExternalEngines(cfgPath)
		switch {
		case extErr != nil:
			_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: external engine config %s is invalid (%v); catalog entry saved as unprovisioned until fixed\n", cfgPath, extErr)
		default:
			def, defined := extCfg.Engines[extName]
			if !defined {
				_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: external engine %q is not defined in %s; catalog entry saved as unprovisioned until configured\n", extName, cfgPath)
			} else {
				st := config.InspectExternalEngine(extName, def)
				switch st.Status {
				case "disabled":
					_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: external engine %q is disabled in %s; catalog entry saved as unprovisioned until enabled\n", extName, cfgPath)
				case "missing", "invalid":
					_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: external engine %q is %s (%s); catalog entry saved as unprovisioned until resolved\n", extName, st.Status, st.Issue)
				}
			}
		}
	}

	// Saving remains valid while models download. Warn only on a known
	// mismatch, using the same local-only resolution as the router.
	if entry.EnginePolicy != "" && entry.EnginePolicy != "auto" {
		if models, err := app.ModelManager(); err == nil {
			resolved := app.workloads().ResolveCatalogEntry(ctx, models, entry)
			if resolved.ModelMismatch {
				_, _ = fmt.Fprintf(app.Stderr, "llmmgr: saved with a model mismatch. %s\n", resolved.ProvisionError)
			}
		}
	}
	return 0
}

// catalogListCommand lists the configured downloadable models.
func catalogListCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("catalog list", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	asJSON := fs.Bool("json", false, "print JSON (entries by default, ID-to-route map with --endpoints or --operations)")
	endpoints := fs.Bool("endpoints", false, "list resolved POST paths for exposed catalog IDs (local only)")
	operations := fs.Bool("operations", false, "list resolved non-POST operations for exposed catalog IDs (local only)")
	fs.Usage = func() {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr catalog list [--endpoints | --operations] [--json]")
		fs.VisitAll(func(f *flag.Flag) { _, _ = fmt.Fprintf(app.Stderr, "  --%-12s %s\n", f.Name, f.Usage) })
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	if *endpoints && *operations {
		_, _ = fmt.Fprintln(app.Stderr, "choose either --endpoints or --operations")
		fs.Usage()
		return 2
	}
	if *endpoints || *operations {
		svc := app.workloads()
		svc.ProfileWarning = func(w string) { _, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: %s\n", w) }
		entries, _, err := svc.BuildServeCatalog(ctx)
		if err != nil {
			return fail(app, err)
		}
		paths := make(map[string][]string, len(entries))
		for _, item := range entries {
			id := item.Entry.PublicID
			if *operations {
				paths[id] = item.Entry.Operations()
			} else {
				paths[id] = item.Entry.InferenceEndpoints()
			}
			if !*asJSON {
				_, _ = fmt.Fprintf(app.Stdout, "%s\t%s\n", id, orDash(strings.Join(paths[id], ", ")))
			}
		}
		if *asJSON {
			if err := writeJSON(app.Stdout, paths); err != nil {
				return fail(app, err)
			}
		}
		return 0
	}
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
		return flagExitCode(err)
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
