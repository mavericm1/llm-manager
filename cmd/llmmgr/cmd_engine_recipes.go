package main

import (
	"flag"
	"fmt"
	"io/fs"
	"os"
	"strings"

	llmmanager "github.com/mavericm1/llm-manager"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// embeddedRecipesRoot is the catalog root inside the embedded FS
// (//go:embed recipes/*/*.toml keeps the "recipes/" prefix).
const embeddedRecipesRoot = "recipes"

// recipeCatalogFS resolves the recipe catalog filesystem: a non-empty dir
// names a local recipe directory (os.DirFS, root "."), otherwise the
// recipes EMBEDDED in this binary are used (root "recipes") — so the
// catalog works from ANY working directory with ZERO repository checkout.
func recipeCatalogFS(dir string) (fs.FS, string, error) {
	if d := strings.TrimSpace(dir); d != "" {
		st, err := os.Stat(d)
		if err != nil {
			return nil, "", fmt.Errorf("recipes dir %s: %w", d, err)
		}
		if !st.IsDir() {
			return nil, "", fmt.Errorf("recipes dir %s is not a directory", d)
		}
		return os.DirFS(d), ".", nil
	}
	return llmmanager.EmbeddedRecipes, embeddedRecipesRoot, nil
}

// engineRecipeJSON is the machine-readable row of `engine recipes --json`.
type engineRecipeJSON struct {
	Name            string `json:"name"`
	Variant         string `json:"variant"`
	Mode            string `json:"mode"`
	Backend         string `json:"backend"`
	Linkage         string `json:"linkage"`
	Version         string `json:"version"`
	UpstreamVersion string `json:"upstream_version"`
	Revision        int    `json:"revision"`
	RecipeSHA256    string `json:"recipe_sha256"`
	HostCompatible  bool   `json:"host_compatible"`
	CompatReason    string `json:"compat_reason,omitempty"`
}

// engineRecipesCommand implements `llmmgr engine recipes`: list the whole
// Recipe Schema v1 catalog (the recipes EMBEDDED in this binary, or a
// --recipes-dir override) with a per-recipe host-compatibility verdict —
// OS/arch, CPU ISA features, glibc floor, GPU backend and
// target availability — so the user sees at a glance which recipes fit
// THIS machine. Unless --no-sync is given, the discovered catalog is
// upserted into knownRecipes.json (schema 1, atomic) so it stays
// populated and inspectable.
func engineRecipesCommand(app *App, args []string) int {
	fset := flag.NewFlagSet("engine recipes", flag.ContinueOnError)
	fset.SetOutput(app.Stderr)
	mode := fset.String("mode", "all", "filter the catalog: all (default), prebuilt or build")
	recipesDir := fset.String("recipes-dir", "", "discover the catalog from this recipe directory instead of the recipes embedded in this binary")
	syncFlag := fset.Bool("sync", false, "upsert the discovered catalog into knownRecipes.json (the default; kept for explicitness)")
	noSync := fset.Bool("no-sync", false, "skip the knownRecipes.json sync")
	asJSON := fset.Bool("json", false, "print the recipe catalog as a JSON array")
	fset.Usage = func() {
		_, _ = fmt.Fprint(app.Stderr, `usage: llmmgr engine recipes [options]

List the Recipe Schema v1 recipe catalog embedded in this binary (or a
--recipes-dir override) with a per-recipe host-compatibility verdict
(OS/arch, CPU features, glibc, NVIDIA driver/SM, HIP, SYCL, Vulkan, Metal).

  llmmgr engine recipes
  llmmgr engine recipes --mode prebuilt
  llmmgr engine install-prebuilt llama.cpp/prebuilt-cpu --activate

Unless --no-sync is given, the catalog is synced into knownRecipes.json
(~/.local/state/llm-manager/) so it stays populated and inspectable.

options:
`)
		fset.PrintDefaults()
	}
	if _, err := parseInterspersed(fset, args); err != nil {
		return 2
	}
	if fset.NArg() != 0 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine recipes: takes no positional arguments")
		fset.Usage()
		return 2
	}
	switch *mode {
	case "all", "prebuilt", "build":
	default:
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr engine recipes: --mode must be all, prebuilt or build, got %q\n", *mode)
		fset.Usage()
		return 2
	}
	if *syncFlag && *noSync {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine recipes: --sync and --no-sync conflict")
		fset.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()

	fsys, root, err := recipeCatalogFS(*recipesDir)
	if err != nil {
		return fail(app, err)
	}
	entries, err := installer.DiscoverRecipes(fsys, root)
	if err != nil {
		return fail(app, fmt.Errorf("recipes: %w", err))
	}

	// Sync the FULL catalog (the --mode filter only narrows the display).
	synced := 0
	if !*noSync {
		n, serr := installer.SyncKnownRecipes(ctx, app.Stores(), entries)
		if serr != nil {
			return fail(app, serr)
		}
		synced = n
	}

	// Host probe: the compatibility verdict is per THIS machine.
	host, err := hwdetect.NewProber().Detect(ctx)
	if err != nil {
		return fail(app, fmt.Errorf("host probe: %w", err))
	}

	type recipeRow struct {
		entry      installer.RecipeEntry
		compatible bool
		reason     string
	}
	var rows []recipeRow
	prebuiltCount, buildCount := 0, 0
	for _, e := range entries {
		if e.Mode == store.ModePrebuilt {
			prebuiltCount++
		} else {
			buildCount++
		}
		if *mode != "all" && e.Mode != *mode {
			continue
		}
		compat, reason := installer.EvaluateRecipeCompatibility(e, host)
		rows = append(rows, recipeRow{entry: e, compatible: compat, reason: reason})
	}

	if *asJSON {
		out := make([]engineRecipeJSON, 0, len(rows))
		for _, r := range rows {
			out = append(out, engineRecipeJSON{
				Name:            r.entry.Name,
				Variant:         r.entry.Variant,
				Mode:            r.entry.Mode,
				Backend:         r.entry.Compatibility.Backend,
				Linkage:         r.entry.Compatibility.Linkage,
				Version:         versionString(r.entry.UpstreamVersion, r.entry.Revision),
				UpstreamVersion: r.entry.UpstreamVersion,
				Revision:        r.entry.Revision,
				RecipeSHA256:    r.entry.RecipeSHA256,
				HostCompatible:  r.compatible,
				CompatReason:    r.reason,
			})
		}
		if err := writeJSON(app.Stdout, out); err != nil {
			return fail(app, err)
		}
		return 0
	}

	// Clean table: RECIPE (<name>/<variant>), MODE, BACKEND, LINKAGE,
	// VERSION, HOST COMPAT (yes / no: <concise reason>).
	headers := []string{"RECIPE", "MODE", "BACKEND", "LINKAGE", "VERSION", "HOST COMPAT"}
	widths := make([]int, len(headers))
	for i, h := range headers {
		widths[i] = len(h)
	}
	cells := make([][]string, 0, len(rows))
	for _, r := range rows {
		compat := "yes"
		if !r.compatible {
			compat = "no: " + r.reason
		}
		row := []string{
			r.entry.Key(),
			r.entry.Mode,
			r.entry.Compatibility.Backend,
			r.entry.Compatibility.Linkage,
			versionString(r.entry.UpstreamVersion, r.entry.Revision),
			compat,
		}
		for i, c := range row {
			if len(c) > widths[i] {
				widths[i] = len(c)
			}
		}
		cells = append(cells, row)
	}
	printRow := func(row []string) {
		var b strings.Builder
		for i, c := range row {
			b.WriteString(c)
			if i < len(row)-1 {
				for j := len(c); j < widths[i]; j++ {
					b.WriteByte(' ')
				}
				b.WriteByte(' ')
			}
		}
		_, _ = fmt.Fprintln(app.Stdout, strings.TrimRight(b.String(), " "))
	}
	printRow(headers)
	for _, row := range cells {
		printRow(row)
	}
	if len(rows) == 0 {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: no recipes match --mode %s\n", *mode)
	}
	if *noSync {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: %d recipe(s) listed; catalog: %d prebuilt, %d build; knownRecipes.json not synced (--no-sync)\n",
			len(rows), prebuiltCount, buildCount)
	} else {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: %d recipe(s) listed; catalog: %d prebuilt, %d build; synced %d recipe(s) into knownRecipes.json\n",
			len(rows), prebuiltCount, buildCount, synced)
	}
	return 0
}
