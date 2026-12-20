package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"

	// The module-root package carries the embedded recipe catalog
	// (//go:embed recipes/*/*.toml): the single static binary IS the
	// recipe catalog, so the short-name UX works with zero checkout.
	llmmanager "github.com/mavericm1/llm-manager"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// parentHelpRequested reports whether a parent subcommand's argument list
// (the first argument after the parent name) requests help: -h, --help or
// the "help" subcommand form. Shared by every parent dispatcher
// (engine, catalog, profile, bench): a help request prints the structured
// parent usage to app.Stdout and exits 0, while a MISSING subcommand keeps
// exiting 2 with the usage message on stderr.
func parentHelpRequested(args []string) bool {
	return len(args) > 0 && (args[0] == "-h" || args[0] == "--help" || args[0] == "help")
}

// flagHelpRequested is parentHelpRequested restricted to the flag forms:
// leaf subcommands that accept positional arguments must not swallow a
// literal "help" positional.
func flagHelpRequested(args []string) bool {
	return len(args) > 0 && (args[0] == "-h" || args[0] == "--help")
}

// engineHelpText is the structured `llmmgr engine --help` usage printed to
// stdout (exit 0).
const engineHelpText = `llmmgr engine — manage engine packages

Usage:
  llmmgr engine <subcommand> [options]

Subcommands:
  list               List installed engines with pointer status
  recipes            List the recipe catalog with per-recipe host-compatibility verdicts
  install            Install a channel artifact for one family (<name>/<variant>)
  install-prebuilt   Install a mode = "prebuilt" recipe directly (verified upstream release asset)
  update             Refresh the channel index and update installed families
  activate           Promote an installed engine digest to active for its family
  deactivate         Clear a family's active engine pointer so new workloads do not select it
  rm                 Delete an installed engine package by digest (--force clears active/pin pointers)
  pin                Pin a family to an exact artifact digest
  unpin              Remove a family pin
  rollback           Promote the family's last-known-good digest back to active
  prune              Remove installs no pointer, pin or live lease references
  build              Build an engine from a recipe or ingest an already-staged build
  export             Export a signed offline bundle
  import             Import a signed offline bundle (zero network I/O)

Run "llmmgr engine <subcommand> --help" for subcommand-specific options.
`

// engineCommand implements `llmmgr engine <subcommand>` (ARCHITECTURE.md
// §2/§6): engine package management separate from models — list, install,
// update, pin, unpin, rollback, prune, the phase-2 local build (build),
// the direct prebuilt-recipe install (install-prebuilt, owner-approved
// Option 1) and the phase-2 signed offline bundle exchange
// (export/import). Every operation goes through the verified installer,
// which enforces revocations, index expiry, pins and the active /
// last-known-good pointer semantics.
func engineCommand(app *App, args []string) int {
	if parentHelpRequested(args) {
		_, _ = fmt.Fprint(app.Stdout, engineHelpText)
		return 0
	}
	if len(args) == 0 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine: a subcommand is required (list, install, install-prebuilt, recipes, update, activate, deactivate, rm, pin, unpin, rollback, prune, build, export, import)")
		return 2
	}
	switch args[0] {
	case "list":
		return engineListCommand(app, args[1:])
	case "install":
		return engineInstallCommand(app, args[1:])
	case "install-prebuilt":
		return engineInstallPrebuiltCommand(app, args[1:])
	case "recipes":
		return engineRecipesCommand(app, args[1:])
	case "update":
		return engineUpdateCommand(app, args[1:])
	case "activate", "promote":
		return engineActivateCommand(app, args[1:])
	case "deactivate":
		return engineDeactivateCommand(app, args[1:])
	case "rm", "remove", "delete":
		return engineRmCommand(app, args[1:])
	case "pin":
		return enginePinCommand(app, args[1:])
	case "unpin":
		return engineUnpinCommand(app, args[1:])
	case "rollback":
		return engineRollbackCommand(app, args[1:])
	case "prune":
		return enginePruneCommand(app, args[1:])
	case "build":
		return engineBuildCommand(app, args[1:])
	case "export":
		return engineExportCommand(app, args[1:])
	case "import":
		return engineImportCommand(app, args[1:])
	default:
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr engine: unknown subcommand %q\n", args[0])
		return 2
	}
}

// engineListJSON is the machine-readable row of `engine list --json`.
type engineListJSON struct {
	Name          string `json:"name"`
	Variant       string `json:"variant"`
	Version       string `json:"version"`
	Digest        string `json:"digest"`
	Origin        string `json:"origin"`
	Active        bool   `json:"active"`
	Pinned        bool   `json:"pinned"`
	LastKnownGood bool   `json:"last_known_good"`
	Revoked       bool   `json:"revoked"`
	Backend       string `json:"backend,omitempty"`
	Linkage       string `json:"linkage,omitempty"`
	InstallDir    string `json:"install_dir,omitempty"`
}

// engineListCommand lists installed engines with their pointer status. The
// ORIGIN column makes local builds ("local-build", workstream 2B) and
// direct prebuilt-recipe installs ("prebuilt-upstream", Option 1) visually
// unmistakable from signed registry releases ("registry").
func engineListCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine list", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	asJSON := fs.Bool("json", false, "print the installed engines as a JSON array")
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	views, err := inst.List(ctx)
	if err != nil {
		return fail(app, err)
	}
	if *asJSON {
		rows := make([]engineListJSON, 0, len(views))
		for _, v := range views {
			in := v.Install
			rows = append(rows, engineListJSON{
				Name:          in.Name,
				Variant:       in.Variant,
				Version:       in.Version,
				Digest:        in.Digest,
				Origin:        in.Origin,
				Active:        v.Active,
				Pinned:        v.Pinned,
				LastKnownGood: v.LastKnownGood,
				Revoked:       v.Revoked,
				Backend:       in.Backend,
				Linkage:       in.Linkage,
				InstallDir:    in.InstallDir,
			})
		}
		if err := writeJSON(app.Stdout, rows); err != nil {
			return fail(app, err)
		}
		return 0
	}
	if len(views) == 0 {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: no engines installed (use 'llmmgr engine install <name>/<variant>' or 'llmmgr engine build')")
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "%-12s %-14s %-12s %-12s %-7s %-6s %-5s %-8s %-16s %-16s %s\n",
		"NAME", "VARIANT", "VERSION", "DIGEST", "ACTIVE", "PINNED", "LKG", "REVOKED", "BACKEND", "LINKAGE", "ORIGIN")
	for _, v := range views {
		in := v.Install
		_, _ = fmt.Fprintf(app.Stdout, "%-12s %-14s %-12s %-12s %-7s %-6s %-5s %-8s %-16s %-16s %s\n",
			in.Name, in.Variant, in.Version, shortDigest(in.Digest),
			yesNo(v.Active), yesNo(v.Pinned), yesNo(v.LastKnownGood), yesNo(v.Revoked),
			orDash(in.Backend), orDash(in.Linkage), orDash(in.Origin))
	}
	return 0
}

// engineInstallCommand implements `llmmgr engine install <name>/<variant>`
// (also `llmmgr engine install <name> --variant <variant>`): install the
// channel's artifact for one family. Multiple artifacts for the same family
// require an explicit --digest.
func engineInstallCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine install", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	digest := fs.String("digest", "", "install this exact artifact digest (required when the channel lists several)")
	variantFlag := fs.String("variant", "", "explicit variant (e.g. cpu-avx2); alternative to the <name>/<variant> form")
	force := fs.Bool("force", false, "activate even when the family is pinned to another digest")
	registryURL, channel, pubkeys := applyCommonFlags(fs, app, true)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr engine install [options] <name>/<variant>\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	applyCommonFlagValues(app, registryURL, channel, pubkeys)
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine install: exactly one <name>/<variant> family is required")
		fs.Usage()
		return 2
	}
	name, variant, err := splitFamily(fs.Arg(0))
	if err != nil {
		// A bare family name is accepted when --variant supplies the
		// variant: "llmmgr engine install llama.cpp --variant cpu-avx2".
		if slash := strings.IndexByte(fs.Arg(0), '/'); slash < 0 && fs.Arg(0) != "" && strings.TrimSpace(*variantFlag) != "" {
			name, variant = fs.Arg(0), strings.TrimSpace(*variantFlag)
		} else {
			return fail(app, err)
		}
	} else if v := strings.TrimSpace(*variantFlag); v != "" && v != variant {
		return fail(app, fmt.Errorf("variant conflict: family %q says %q but --variant says %q", fs.Arg(0), variant, v))
	}
	if variant == "" {
		return fail(app, fmt.Errorf("variant is required: pass <name>/<variant> or --variant <variant>"))
	}

	ctx, cancel := app.commandContext()
	defer cancel()
	artifact, err := pickFamilyArtifact(ctx, app, name, variant, *digest)
	if err != nil {
		return fail(app, err)
	}
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	// Download progress renders on stderr only (TTY bar / milestone
	// lines), so the install result on stdout stays machine-greppable.
	pr := NewProgressRenderer(app.Stderr)
	install, err := inst.Install(ctx, artifact, installer.InstallOptions{
		Channel:    app.ChannelOrDefault(),
		Activate:   true,
		Force:      *force,
		OnProgress: downloadProgressAdapter(pr, name+"/"+variant),
	})
	if err != nil {
		return fail(app, fmt.Errorf("install %s/%s: %w", name, variant, err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: installed %s %s %s (digest %s, %s)\n",
		install.Name, install.Variant, install.Version, shortDigest(install.Digest), install.InstallDir)
	return 0
}

// engineInstallPrebuiltJSON is the machine-readable row of
// `engine install-prebuilt --json`.
type engineInstallPrebuiltJSON struct {
	Name             string `json:"name"`
	Variant          string `json:"variant"`
	Version          string `json:"version"`
	Digest           string `json:"digest"`
	Origin           string `json:"origin"`
	ExecutableSHA256 string `json:"executable_sha256"`
	InstallDir       string `json:"install_dir"`
	Activated        bool   `json:"activated"`
}

// engineInstallPrebuiltCommand implements
// `llmmgr engine install-prebuilt <recipe.toml | name/variant>` (owner-
// approved Option 1 amendment, ARCHITECTURE.md §1/§4/§5/§6): install a
// Recipe Schema v1 mode = "prebuilt" recipe DIRECTLY — the pinned official
// upstream release asset is verified against its pinned SHA-256, safely
// extracted (in-root relative symlinks honored for linkage
// "prebuilt-upstream"), NixOS-compatibility-patched on stub-ld hosts and
// committed with origin "prebuilt-upstream". The asset comes from the
// registry mirror URLs or from a local --asset file (offline); companions
// come from the recipe or matching --companion local files.
//
// Two argument forms are accepted:
//
//   - <recipe.toml>: a recipe file on disk (the historical form, kept
//     100% backward compatible — any argument ending in .toml or naming an
//     existing regular file goes through InstallFromPrebuiltRecipe
//     verbatim),
//   - <name>/<variant>: a catalog short name (e.g.
//     llama.cpp/prebuilt-cpu) resolved from --recipes-dir or the recipes
//     EMBEDDED in this binary (zero checkout, any working directory); the
//     catalog is synced into knownRecipes.json and the install runs
//     through InstallFromPrebuiltRecipeFS — the exact same verified path.
func engineInstallPrebuiltCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine install-prebuilt", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	activate := fs.Bool("activate", false, "promote the new install to its family's active pointer")
	force := fs.Bool("force", false, "activate even when the family is pinned to another digest")
	asset := fs.String("asset", "", "use this local file as the pinned upstream asset (offline install; must hash to the recipe's pinned sha256)")
	var companions stringListFlag
	fs.Var(&companions, "companion", "local file for one companion archive (repeatable, in recipe order)")
	noNixOSPatch := fs.Bool("no-nixos-patch", false, "skip the NixOS interpreter/RUNPATH compatibility patch for prebuilt-upstream executables")
	recipesDir := fs.String("recipes-dir", "", "resolve a <name>/<variant> short name from this recipe directory instead of the recipes embedded in this binary")
	asJSON := fs.Bool("json", false, "print the install result as JSON")
	fs.Usage = func() {
		_, _ = fmt.Fprint(app.Stderr, `usage: llmmgr engine install-prebuilt <recipe.toml | name/variant> [options]

Install a Recipe Schema v1 mode = "prebuilt" recipe directly: the pinned
official upstream release asset is SHA-256-verified, safely extracted
(in-root symlinks allowed for linkage "prebuilt-upstream") and installed
under engines/<name>/<variant>/<version>/<digest>/ with origin
"prebuilt-upstream".

  # Short name from the recipes embedded in this binary (zero checkout):
  llmmgr engine install-prebuilt llama.cpp/prebuilt-cpu --activate
  llmmgr engine install-prebuilt mistral.rs/prebuilt-cpu --activate

  # Or a recipe file on disk (verbatim historical form):
  llmmgr engine install-prebuilt recipes/llama.cpp/prebuilt-upstream-llama-vulkan.toml
  llmmgr engine install-prebuilt recipe.toml --asset ./llama-bin.tar.gz --activate

options:
`)
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine install-prebuilt: exactly one <recipe.toml> or <name>/<variant> is required")
		fs.Usage()
		return 2
	}
	arg := fs.Arg(0)

	// A .toml path — or any existing regular file — keeps the historical
	// direct-file behavior verbatim (100% backward compatible).
	asPath := strings.HasSuffix(arg, ".toml")
	if !asPath {
		if st, serr := os.Stat(arg); serr == nil && st.Mode().IsRegular() {
			asPath = true
		}
	}

	ctx, cancel := app.commandContext()
	defer cancel()

	if asPath {
		recipePath, err := filepath.Abs(arg)
		if err != nil {
			return fail(app, err)
		}
		rst, err := os.Stat(recipePath)
		if err != nil {
			return fail(app, fmt.Errorf("recipe %s: %w", arg, err))
		}
		if !rst.Mode().IsRegular() {
			return fail(app, fmt.Errorf("recipe %s is not a regular file", arg))
		}
		inst, err := app.Installer()
		if err != nil {
			return fail(app, err)
		}
		// Download progress renders on stderr only, so the --json result
		// on stdout stays a single parseable JSON document.
		pr := NewProgressRenderer(app.Stderr)
		install, err := inst.InstallFromPrebuiltRecipe(ctx, recipePath, installer.PrebuiltRecipeOptions{
			Activate:            *activate,
			Force:               *force,
			LocalAssetPath:      strings.TrimSpace(*asset),
			LocalCompanionPaths: []string(companions),
			SkipNixOSPatch:      *noNixOSPatch,
			OnProgress:          downloadProgressAdapter(pr, arg),
		})
		if err != nil {
			return fail(app, fmt.Errorf("install-prebuilt %s: %w", arg, err))
		}
		return reportPrebuiltInstall(app, ctx, install, *asJSON)
	}

	// Short name: resolve <name>/<variant> from --recipes-dir or the
	// recipes embedded in this binary.
	fsys, root, err := recipeCatalogFS(*recipesDir)
	if err != nil {
		return fail(app, err)
	}
	entries, err := installer.DiscoverRecipes(fsys, root)
	if err != nil {
		return fail(app, fmt.Errorf("recipes: %w", err))
	}
	entry, err := installer.LookupRecipe(entries, arg)
	if err != nil {
		return fail(app, fmt.Errorf("install-prebuilt %s: %w", arg, err))
	}
	if entry.Mode != store.ModePrebuilt {
		return fail(app, fmt.Errorf("install-prebuilt %s: %s is a mode = \"build\" recipe; build it with 'llmmgr engine build' (see 'llmmgr engine recipes --mode build' for the full catalog)", arg, entry.Key()))
	}
	// Keep knownRecipes.json populated and inspectable (best effort: the
	// install itself commits the recipe identity through the verified path).
	if _, serr := installer.SyncKnownRecipes(ctx, app.Stores(), entries); serr != nil {
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr: warning: knownRecipes.json sync failed: %v\n", serr)
	}
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	pr := NewProgressRenderer(app.Stderr)
	install, err := inst.InstallFromPrebuiltRecipeFS(ctx, fsys, entry, installer.PrebuiltRecipeOptions{
		Activate:            *activate,
		Force:               *force,
		LocalAssetPath:      strings.TrimSpace(*asset),
		LocalCompanionPaths: []string(companions),
		SkipNixOSPatch:      *noNixOSPatch,
		OnProgress:          downloadProgressAdapter(pr, arg),
	})
	if err != nil {
		return fail(app, fmt.Errorf("install-prebuilt %s: %w", arg, err))
	}
	return reportPrebuiltInstall(app, ctx, install, *asJSON)
}

// reportPrebuiltInstall prints (or JSON-prints) the result of one
// prebuilt-recipe install: the immutable install identity and the
// activation status.
func reportPrebuiltInstall(app *App, ctx context.Context, install store.EngineInstall, asJSON bool) int {
	activated := false
	if doc, derr := app.Stores().EngineInventory().Read(ctx); derr == nil {
		if ptr, ok := doc.Pointers[install.Name+"/"+install.Variant]; ok {
			activated = ptr.ActiveDigest == install.Digest
		}
	}
	if asJSON {
		if err := writeJSON(app.Stdout, engineInstallPrebuiltJSON{
			Name:             install.Name,
			Variant:          install.Variant,
			Version:          install.Version,
			Digest:           install.Digest,
			Origin:           install.Origin,
			ExecutableSHA256: install.ExecutableSHA256,
			InstallDir:       install.InstallDir,
			Activated:        activated,
		}); err != nil {
			return fail(app, err)
		}
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: installed prebuilt %s %s %s (origin %s, digest %s)\n",
		install.Name, install.Variant, install.Version, install.Origin, shortDigest(install.Digest))
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr:   install dir: %s\n", install.InstallDir)
	if activated {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr:   active")
	} else {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr:   staged (not active; the family's active digest is unchanged)")
	}
	return 0
}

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
// OS/arch, CPU ISA features, glibc floor, NVIDIA driver/SM coverage and
// Vulkan availability — so the user sees at a glance which recipes fit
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
(OS/arch, CPU features, glibc, NVIDIA driver/SM, Vulkan):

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

// engineUpdateCommand implements `llmmgr engine update` (ARCHITECTURE.md
// §6: "An index refresh never silently replaces a working engine. Use
// explicit updates"): refresh the channel index, then install newer
// artifacts for the installed families. Pinned families are skipped unless
// --force. Last-known-good installs are retained for rollback.
func engineUpdateCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine update", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	onlyEngine := fs.String("engine", "", "restrict the update to one engine family")
	onlyVariant := fs.String("variant", "", "restrict the update to one variant")
	force := fs.Bool("force", false, "update pinned families too (overrides the pin during activation)")
	registryURL, channel, pubkeys := applyCommonFlags(fs, app, true)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr engine update [options]\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	applyCommonFlagValues(app, registryURL, channel, pubkeys)
	ch := app.ChannelOrDefault()

	ctx, cancel := app.commandContext()
	defer cancel()
	idx, err := app.IndexClient()
	if err != nil {
		return fail(app, err)
	}
	// An explicit update is exactly when the index is refreshed.
	verified, err := idx.Refresh(ctx, ch)
	if err != nil {
		return fail(app, fmt.Errorf("refresh index (%s): %w", ch, err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: refreshed %s index: snapshot %d, expires %s\n",
		ch, verified.Snapshot, verified.Expires)

	view, err := idx.Candidates(ctx, ch)
	if err != nil {
		return fail(app, err)
	}
	if !view.AuthorizesNewInstalls {
		return fail(app, errors.New("the refreshed index is expired; it cannot authorize new installations"))
	}
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	installed, err := inst.List(ctx)
	if err != nil {
		return fail(app, err)
	}
	if len(installed) == 0 {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: no engines installed; nothing to update")
		return 0
	}

	// Group installed families deterministically.
	type family struct {
		name, variant string
		pinnedDigest  string
		installedSet  map[string]bool
	}
	families := map[string]*family{}
	var order []string
	for _, v := range installed {
		in := v.Install
		if *onlyEngine != "" && in.Name != *onlyEngine {
			continue
		}
		if *onlyVariant != "" && in.Variant != *onlyVariant {
			continue
		}
		key := in.Name + "/" + in.Variant
		f, ok := families[key]
		if !ok {
			f = &family{name: in.Name, variant: in.Variant, installedSet: map[string]bool{}}
			families[key] = f
			order = append(order, key)
		}
		f.installedSet[in.Digest] = true
		if v.Pinned {
			f.pinnedDigest = in.Digest
		}
	}

	// One renderer for the whole update: the label changes per family,
	// which resets the per-transfer progress state automatically.
	pr := NewProgressRenderer(app.Stderr)
	exit := 0
	for _, key := range order {
		f := families[key]
		// Candidate artifacts of this family from the fresh index,
		// excluding already-installed digests, sorted deterministically;
		// the newest (version, recipe revision, digest) wins.
		var candidates []store.RegistryArtifact
		for _, a := range view.Artifacts {
			if a.Name != f.name || a.Variant != f.variant || f.installedSet[a.SHA256] {
				continue
			}
			candidates = append(candidates, a)
		}
		if len(candidates) == 0 {
			_, _ = fmt.Fprintf(app.Stdout, "llmmgr: %s: already up to date\n", key)
			continue
		}
		sort.Slice(candidates, func(i, j int) bool {
			a, b := candidates[i], candidates[j]
			if a.UpstreamVersion != b.UpstreamVersion {
				return a.UpstreamVersion < b.UpstreamVersion
			}
			if a.RecipeRevision != b.RecipeRevision {
				return a.RecipeRevision < b.RecipeRevision
			}
			return a.SHA256 < b.SHA256
		})
		best := candidates[len(candidates)-1]

		if f.pinnedDigest != "" && f.pinnedDigest != best.SHA256 && !*force {
			_, _ = fmt.Fprintf(app.Stdout, "llmmgr: %s: pinned to %s; skipping (use --force to override)\n",
				key, shortDigest(f.pinnedDigest))
			continue
		}
		install, err := inst.Install(ctx, best, installer.InstallOptions{
			Channel:    ch,
			Activate:   true,
			Force:      *force,
			OnProgress: downloadProgressAdapter(pr, key),
		})
		if err != nil {
			_, _ = fmt.Fprintf(app.Stderr, "llmmgr: %s: update failed: %v\n", key, err)
			exit = 1
			continue
		}
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: %s: updated to %s %s (digest %s)\n",
			key, install.UpstreamVersion, versionString(install.UpstreamVersion, install.RecipeRevision), shortDigest(install.Digest))
	}
	return exit
}

// enginePinCommand implements `llmmgr engine pin <name> <variant> <digest>`.
// engineActivateCommand implements `llmmgr engine activate <digest>`:
// promote an installed engine digest to active for its family.
func engineActivateCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine activate", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine activate <digest>")
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	digest := fs.Arg(0)
	if err := inst.Promote(ctx, digest); err != nil {
		return fail(app, fmt.Errorf("activate: %w", err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: activated %s\n", shortDigest(digest))
	return 0
}

// engineDeactivateCommand implements `llmmgr engine deactivate <name> <variant>`
// (also accepting `<name>/<variant>` as a single positional argument).
func engineDeactivateCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine deactivate", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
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
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	if err := inst.Deactivate(ctx, name, variant); err != nil {
		return fail(app, fmt.Errorf("deactivate: %w", err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: deactivated %s/%s\n", name, variant)
	return 0
}

// engineRmCommand implements `llmmgr engine rm [--force] <digest>`: delete
// one installed engine package (refuses live process leases even with --force;
// without --force also refuses active or pinned installs).
func engineRmCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine rm", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	force := fs.Bool("force", false, "clear active/pin pointers if the engine is currently active or pinned")
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine rm [--force] <digest>")
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	res, err := inst.Remove(ctx, fs.Arg(0), *force)
	if err != nil {
		return fail(app, fmt.Errorf("rm: %w", err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: removed %s/%s %s (%s)\n", res.Name, res.Variant, res.Version, shortDigest(res.Digest))
	return 0
}

func enginePinCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine pin", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 3 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine pin <name> <variant> <digest>")
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	if err := inst.Pin(ctx, fs.Arg(0), fs.Arg(1), fs.Arg(2)); err != nil {
		return fail(app, fmt.Errorf("pin: %w", err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: pinned %s/%s to %s\n", fs.Arg(0), fs.Arg(1), shortDigest(fs.Arg(2)))
	return 0
}

// engineUnpinCommand implements `llmmgr engine unpin <name> <variant>`.
func engineUnpinCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine unpin", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 2 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine unpin <name> <variant>")
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	if err := inst.Unpin(ctx, fs.Arg(0), fs.Arg(1)); err != nil {
		return fail(app, fmt.Errorf("unpin: %w", err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: unpinned %s/%s\n", fs.Arg(0), fs.Arg(1))
	return 0
}

// engineRollbackCommand implements `llmmgr engine rollback <name> <variant>`:
// promote the family's last-known-good digest back to active.
func engineRollbackCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine rollback", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	if fs.NArg() != 2 {
		_, _ = fmt.Fprintln(app.Stderr, "usage: llmmgr engine rollback <name> <variant>")
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	digest, err := inst.Rollback(ctx, fs.Arg(0), fs.Arg(1))
	if err != nil {
		return fail(app, fmt.Errorf("rollback: %w", err))
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: rolled back %s/%s to %s\n", fs.Arg(0), fs.Arg(1), shortDigest(digest))
	return 0
}

// enginePruneCommand implements `llmmgr engine prune`: remove installs no
// pointer, pin or live lease references (ARCHITECTURE.md §6).
func enginePruneCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine prune", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	result, err := inst.Prune(ctx)
	if err != nil {
		return fail(app, fmt.Errorf("prune: %w", err))
	}
	if len(result.Removed) == 0 {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr: nothing to prune")
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: pruned %d install(s), reconciled %d stale lease(s)\n",
		len(result.Removed), result.LeasesReconciled)
	for _, d := range result.Removed {
		_, _ = fmt.Fprintf(app.Stdout, "  removed %s\n", shortDigest(d))
	}
	return 0
}

// engineBuildJSON is the machine-readable row of `engine build --json`.
type engineBuildJSON struct {
	Name             string `json:"name"`
	Variant          string `json:"variant"`
	Version          string `json:"version"`
	Digest           string `json:"digest"`
	Origin           string `json:"origin"`
	ExecutableSHA256 string `json:"executable_sha256"`
	InstallDir       string `json:"install_dir"`
	LocallyOptimized bool   `json:"locally_optimized"`
	Activated        bool   `json:"activated"`
}

// engineBuildCommand implements `llmmgr engine build` (ARCHITECTURE.md §2:
// "engine build wraps the repository build entrypoint in that phase"; §11
// phase 2, 2B: locally identified package with provenance, distinct from
// signed releases). Two modes:
//
//   - Mode A (--staged-dir <dir>): directly ingest an already-staged 0C
//     build directory (recipe-schema.md §10) via InstallLocalBuild,
//     validating digests and provenance.
//   - Mode B (<recipe.toml>): resolve scripts/build-engine.sh under
//     --repo-root (default $LLMMGR_REPO_ROOT or "."), run it with explicit
//     argv (NEVER through a shell) targeting a fresh temp --out-dir, stream
//     its output to the user (stderr when --json keeps stdout machine-
//     readable), locate the staged package it produced, ingest it via
//     InstallLocalBuild, and remove the temp output dir on exit.
func engineBuildCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine build", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	stagedDir := fs.String("staged-dir", "", "ingest an already-staged build directory (recipe-schema.md §10) instead of building from a recipe")
	repoRoot := fs.String("repo-root", "", "repository root containing scripts/build-engine.sh (default: $LLMMGR_REPO_ROOT or \".\")")
	sourceDir := fs.String("source-dir", "", "use this local git checkout as the pinned source (recipe builds only)")
	prebuiltFile := fs.String("prebuilt-file", "", "use this local file as the prebuilt upstream asset (prebuilt recipes only)")
	activate := fs.Bool("activate", false, "promote the new build to its family's active pointer")
	force := fs.Bool("force", false, "activate even when the family is pinned to another digest")
	asJSON := fs.Bool("json", false, "print the build result as JSON (build output is streamed to stderr)")
	fs.Usage = func() {
		_, _ = fmt.Fprint(app.Stderr, `usage: llmmgr engine build [<recipe.toml>] [options]

Build an engine package from a Recipe Schema v1 recipe (or ingest an
already-staged build directory) and install it as a local-build:

  llmmgr engine build recipes/llama.cpp/cpu-avx2.toml
  llmmgr engine build --staged-dir build/out/llama.cpp/cpu-avx2/b13449-r1

The build runs scripts/build-engine.sh with explicit arguments (never a
shell); the staged package is verified, installed under
engines/<name>/<variant>/<version>/<local-digest>/ with origin
"local-build", and the temp build output is removed.

options:
`)
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}

	staged := strings.TrimSpace(*stagedDir)
	if staged != "" {
		// Mode A: ingest an existing staged directory.
		if fs.NArg() != 0 {
			_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine build: --staged-dir ingests an existing staged directory; no recipe argument is accepted")
			fs.Usage()
			return 2
		}
		if strings.TrimSpace(*repoRoot) != "" || strings.TrimSpace(*sourceDir) != "" || strings.TrimSpace(*prebuiltFile) != "" {
			_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine build: --repo-root, --source-dir and --prebuilt-file are only valid with a recipe build (not with --staged-dir)")
			fs.Usage()
			return 2
		}
	} else if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine build: exactly one <recipe.toml> is required (or pass --staged-dir <dir>)")
		fs.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}

	opts := installer.LocalBuildOptions{Activate: *activate, Force: *force}

	if staged != "" {
		abs, aerr := filepath.Abs(staged)
		if aerr != nil {
			return fail(app, aerr)
		}
		install, ierr := inst.InstallLocalBuild(ctx, abs, opts)
		if ierr != nil {
			return fail(app, fmt.Errorf("install local build: %w", ierr))
		}
		return reportLocalBuild(app, ctx, install, *asJSON)
	}

	// Mode B: run the repository build entrypoint.
	recipeArg := fs.Arg(0)
	recipePath, err := filepath.Abs(recipeArg)
	if err != nil {
		return fail(app, err)
	}
	rst, err := os.Stat(recipePath)
	if err != nil {
		return fail(app, fmt.Errorf("recipe %s: %w", recipeArg, err))
	}
	if !rst.Mode().IsRegular() {
		return fail(app, fmt.Errorf("recipe %s is not a regular file", recipeArg))
	}

	root := strings.TrimSpace(*repoRoot)
	if root == "" {
		root = strings.TrimSpace(os.Getenv("LLMMGR_REPO_ROOT"))
	}
	if root == "" {
		root = "."
	}
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return fail(app, err)
	}
	scriptPath := filepath.Join(absRoot, "scripts", "build-engine.sh")
	sst, err := os.Stat(scriptPath)
	if err != nil {
		return fail(app, fmt.Errorf("build entrypoint %s: %w", scriptPath, err))
	}
	if !sst.Mode().IsRegular() {
		return fail(app, fmt.Errorf("build entrypoint %s is not a regular file", scriptPath))
	}
	if sst.Mode().Perm()&0o111 == 0 {
		return fail(app, fmt.Errorf("build entrypoint %s is not executable", scriptPath))
	}

	// Fresh temp output root, removed on exit (the package is ingested into
	// the immutable install dir before cleanup).
	outDir, err := os.MkdirTemp("", "llmmgr-engine-build-")
	if err != nil {
		return fail(app, fmt.Errorf("create build output dir: %w", err))
	}
	defer func() { _ = os.RemoveAll(outDir) }()

	scriptArgs := []string{recipePath, "--out-dir", outDir}
	if *sourceDir != "" {
		sd, serr := filepath.Abs(*sourceDir)
		if serr != nil {
			return fail(app, serr)
		}
		dst, serr := os.Stat(sd)
		if serr != nil {
			return fail(app, fmt.Errorf("--source-dir %s: %w", *sourceDir, serr))
		}
		if !dst.IsDir() {
			return fail(app, fmt.Errorf("--source-dir %s is not a directory", *sourceDir))
		}
		scriptArgs = append(scriptArgs, "--source-dir", sd)
	}
	if *prebuiltFile != "" {
		pf, perr := filepath.Abs(*prebuiltFile)
		if perr != nil {
			return fail(app, perr)
		}
		pst, perr := os.Stat(pf)
		if perr != nil {
			return fail(app, fmt.Errorf("--prebuilt-file %s: %w", *prebuiltFile, perr))
		}
		if !pst.Mode().IsRegular() {
			return fail(app, fmt.Errorf("--prebuilt-file %s is not a regular file", *prebuiltFile))
		}
		scriptArgs = append(scriptArgs, "--prebuilt-file", pf)
	}

	// exec.CommandContext with individual validated arguments — never a
	// shell (AGENTGUIDE.md §4). The build output is streamed to the user;
	// with --json the stdout stream stays machine-readable, so the build
	// output goes to stderr instead.
	cmd := exec.CommandContext(ctx, scriptPath, scriptArgs...)
	if *asJSON {
		cmd.Stdout = app.Stderr
		cmd.Stderr = app.Stderr
	} else {
		cmd.Stdout = app.Stdout
		cmd.Stderr = app.Stderr
	}
	if err := cmd.Run(); err != nil {
		return fail(app, fmt.Errorf("scripts/build-engine.sh failed: %w", err))
	}

	stagedPath, err := findStagedPackage(outDir)
	if err != nil {
		return fail(app, err)
	}
	install, err := inst.InstallLocalBuild(ctx, stagedPath, opts)
	if err != nil {
		return fail(app, fmt.Errorf("install local build: %w", err))
	}
	return reportLocalBuild(app, ctx, install, *asJSON)
}

// findStagedPackage locates the single staged package directory under the
// build output root: the directory containing manifest.unsigned.json
// (recipe-schema.md §10). In-flight ".staging-*" directories are skipped.
func findStagedPackage(outDir string) (string, error) {
	var found []string
	err := filepath.WalkDir(outDir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if path != outDir && strings.HasPrefix(d.Name(), ".staging-") {
				return fs.SkipDir
			}
			return nil
		}
		if d.Name() == "manifest.unsigned.json" {
			found = append(found, filepath.Dir(path))
		}
		return nil
	})
	if err != nil {
		return "", fmt.Errorf("locate staged package under %s: %w", outDir, err)
	}
	switch len(found) {
	case 0:
		return "", errors.New("scripts/build-engine.sh completed but produced no staged package under its output directory")
	case 1:
		return found[0], nil
	default:
		return "", fmt.Errorf("scripts/build-engine.sh produced %d staged packages under %s; expected exactly one", len(found), outDir)
	}
}

// reportLocalBuild prints (or JSON-prints) the result of a local-build
// ingestion: the immutable install identity, the locally-optimized
// distinction and the activation status.
func reportLocalBuild(app *App, ctx context.Context, install store.EngineInstall, asJSON bool) int {
	activated := false
	doc, err := app.Stores().EngineInventory().Read(ctx)
	if err == nil {
		if ptr, ok := doc.Pointers[install.Name+"/"+install.Variant]; ok {
			activated = ptr.ActiveDigest == install.Digest
		}
	}
	locallyOptimized := false
	if prov, perr := installer.ReadLocalBuildProvenance(install.InstallDir); perr == nil {
		locallyOptimized = prov.LocallyOptimized
	}
	if asJSON {
		if err := writeJSON(app.Stdout, engineBuildJSON{
			Name:             install.Name,
			Variant:          install.Variant,
			Version:          install.Version,
			Digest:           install.Digest,
			Origin:           install.Origin,
			ExecutableSHA256: install.ExecutableSHA256,
			InstallDir:       install.InstallDir,
			LocallyOptimized: locallyOptimized,
			Activated:        activated,
		}); err != nil {
			return fail(app, err)
		}
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: installed local build %s %s %s (origin local-build, digest %s)\n",
		install.Name, install.Variant, install.Version, shortDigest(install.Digest))
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr:   install dir: %s\n", install.InstallDir)
	if locallyOptimized {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr:   locally optimized build (native tuning recorded; distinct from portable builds)")
	}
	if activated {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr:   active")
	} else {
		_, _ = fmt.Fprintln(app.Stdout, "llmmgr:   staged (not active; the family's active digest is unchanged)")
	}
	return 0
}

// engineExportJSON is the machine-readable row of `engine export --json`.
type engineExportJSON struct {
	Channel    string   `json:"channel"`
	Snapshot   int      `json:"snapshot"`
	OutputPath string   `json:"output_path"`
	SizeBytes  int64    `json:"size_bytes"`
	Digests    []string `json:"digests"`
}

// engineExportCommand implements
// `llmmgr engine export --output <bundle.tar.zst>` (ARCHITECTURE.md §6:
// "Offline bundles carry the signed snapshot, signatures, exact archives
// and provenance"). The verified snapshot + detached signature are
// re-verified with the identical trust rules before anything is written;
// revoked digests are filtered out and every included archive's exact
// size + SHA-256 is checked against the signed snapshot.
func engineExportCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine export", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	output := fs.String("output", "", "write the signed offline bundle to this path (required)")
	onlyEngine := fs.String("engine", "", "restrict the export to one engine family")
	onlyVariant := fs.String("variant", "", "restrict the export to one variant")
	digest := fs.String("digest", "", "restrict the export to one exact artifact digest")
	var archives stringListFlag
	fs.Var(&archives, "archive", "local verified archive file to include (repeatable); fetched from the registry when omitted")
	snapshot := fs.String("snapshot", "", "snapshot.json path (default: the verified cached snapshot for the channel)")
	sig := fs.String("sig", "", "snapshot.json.minisig path (default: the cached signature for the channel)")
	asJSON := fs.Bool("json", false, "print the export result as JSON")
	registryURL, channel, pubkeys := applyCommonFlags(fs, app, true)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr engine export --output <bundle.tar.zst> [options]\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	applyCommonFlagValues(app, registryURL, channel, pubkeys)
	if strings.TrimSpace(*output) == "" {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine export: --output <bundle.tar.zst> is required")
		fs.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	res, err := inst.ExportBundle(ctx, installer.ExportOptions{
		Channel:       app.ChannelOrDefault(),
		OutputPath:    *output,
		SnapshotPath:  *snapshot,
		SignaturePath: *sig,
		ArchivePaths:  archives,
		EngineFilter:  *onlyEngine,
		VariantFilter: *onlyVariant,
		DigestFilter:  *digest,
	})
	if err != nil {
		return fail(app, fmt.Errorf("export bundle: %w", err))
	}
	if *asJSON {
		if err := writeJSON(app.Stdout, engineExportJSON{
			Channel:    res.Channel,
			Snapshot:   res.Snapshot,
			OutputPath: res.OutputPath,
			SizeBytes:  res.Size,
			Digests:    res.Digests,
		}); err != nil {
			return fail(app, err)
		}
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: exported %s bundle: channel %s, snapshot %d, %d archive(s), %d bytes\n",
		res.OutputPath, res.Channel, res.Snapshot, len(res.Digests), res.Size)
	for _, d := range res.Digests {
		_, _ = fmt.Fprintf(app.Stdout, "  %s\n", shortDigest(d))
	}
	return 0
}

// engineImportJSON is the machine-readable row of `engine import --json`.
type engineImportJSON struct {
	Channel   string              `json:"channel"`
	Snapshot  int                 `json:"snapshot"`
	Installed []engineImportedRow `json:"installed"`
}

// engineImportedRow is one installed engine of an import.
type engineImportedRow struct {
	Name    string `json:"name"`
	Variant string `json:"variant"`
	Version string `json:"version"`
	Digest  string `json:"digest"`
}

// engineImportCommand implements
// `llmmgr engine import <bundle.tar.zst>` (ARCHITECTURE.md §6: import uses
// the same expiry, rollback, revocation and integrity checks as online
// installation — with zero network I/O). The bundled snapshot is verified
// with the identical Minisign trust path and every archive is validated
// against it before anything is installed.
func engineImportCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine import", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	activate := fs.Bool("activate", false, "promote each installed engine to its family's active pointer")
	force := fs.Bool("force", false, "activate even when the family is pinned to another digest")
	onlyEngine := fs.String("engine", "", "install only this engine family")
	onlyVariant := fs.String("variant", "", "install only this variant")
	digest := fs.String("digest", "", "install only this exact artifact digest")
	asJSON := fs.Bool("json", false, "print the import result as JSON")
	registryURL, _, pubkeys := applyCommonFlags(fs, app, false)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(app.Stderr, "usage: llmmgr engine import <bundle.tar.zst> [options]\n\noptions:\n")
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return 2
	}
	applyCommonFlagValues(app, registryURL, nil, pubkeys)
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine import: exactly one <bundle.tar.zst> path is required")
		fs.Usage()
		return 2
	}

	ctx, cancel := app.commandContext()
	defer cancel()
	inst, err := app.Installer()
	if err != nil {
		return fail(app, err)
	}
	res, err := inst.ImportBundle(ctx, fs.Arg(0), installer.ImportBundleOptions{
		Activate:      *activate,
		Force:         *force,
		EngineFilter:  *onlyEngine,
		VariantFilter: *onlyVariant,
		DigestFilter:  *digest,
	})
	if err != nil {
		return fail(app, fmt.Errorf("import bundle: %w", err))
	}
	if *asJSON {
		rows := make([]engineImportedRow, 0, len(res.Installed))
		for _, in := range res.Installed {
			rows = append(rows, engineImportedRow{
				Name:    in.Name,
				Variant: in.Variant,
				Version: in.Version,
				Digest:  in.Digest,
			})
		}
		if err := writeJSON(app.Stdout, engineImportJSON{
			Channel:   res.Channel,
			Snapshot:  res.Snapshot,
			Installed: rows,
		}); err != nil {
			return fail(app, err)
		}
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: imported bundle: channel %s, snapshot %d, %d engine(s) installed\n",
		res.Channel, res.Snapshot, len(res.Installed))
	for _, in := range res.Installed {
		_, _ = fmt.Fprintf(app.Stdout, "  %s %s %s (digest %s)\n", in.Name, in.Variant, in.Version, shortDigest(in.Digest))
	}
	return 0
}

// pickFamilyArtifact resolves the channel artifact to install for one
// family: an explicit --digest wins; otherwise the family must have exactly
// one candidate (several require an explicit choice, never a guess).
func pickFamilyArtifact(ctx context.Context, app *App, name, variant, digest string) (store.RegistryArtifact, error) {
	ch := app.ChannelOrDefault()
	idx, err := app.IndexClient()
	if err != nil {
		return store.RegistryArtifact{}, err
	}
	view, err := idx.Candidates(ctx, ch)
	if err != nil {
		return store.RegistryArtifact{}, err
	}
	// Cold or stale cache: bootstrap from the registry once, exactly like
	// run does (workload.go resolveEngineRef). A truly cold store reports
	// an empty STALE view (AuthorizesNewInstalls false), so the refresh
	// must also fire on cold state when trusted keys and a registry URL
	// are configured; a failed refresh degrades silently to the existing
	// "channel lists no artifacts" error below.
	cold := view.LastSnapshot == 0 && view.LastSHA256 == ""
	canRefresh := len(idx.TrustedKeys) > 0 && strings.TrimSpace(idx.RegistryURL) != ""
	if len(view.Artifacts) == 0 && (view.AuthorizesNewInstalls || (cold && canRefresh)) {
		if _, rerr := idx.Refresh(ctx, ch); rerr == nil {
			if view, err = idx.Candidates(ctx, ch); err != nil {
				return store.RegistryArtifact{}, err
			}
		}
	}
	var matches []store.RegistryArtifact
	var available []string
	for _, a := range view.Artifacts {
		available = append(available, a.Name+"/"+a.Variant+"@"+shortDigest(a.SHA256))
		if a.Name == name && a.Variant == variant {
			matches = append(matches, a)
		}
	}
	if digest != "" {
		for _, a := range matches {
			if a.SHA256 == digest {
				return a, nil
			}
		}
		return store.RegistryArtifact{}, fmt.Errorf("digest %s does not match any %s/%s artifact in channel %s",
			shortDigest(digest), name, variant, ch)
	}
	switch len(matches) {
	case 0:
		if len(available) == 0 {
			return store.RegistryArtifact{}, fmt.Errorf("channel %s lists no artifacts (is the index bootstrapped? use --registry-url/--pubkey or 'llmmgr engine update')", ch)
		}
		return store.RegistryArtifact{}, fmt.Errorf("no %s/%s artifact in channel %s; available: %s",
			name, variant, ch, strings.Join(available, ", "))
	case 1:
		return matches[0], nil
	default:
		digests := make([]string, 0, len(matches))
		for _, a := range matches {
			digests = append(digests, a.UpstreamVersion+"@"+shortDigest(a.SHA256))
		}
		return store.RegistryArtifact{}, fmt.Errorf("channel %s lists %d %s artifacts (%s); pass --digest <sha256> to choose one",
			ch, len(matches), name+"/"+variant, strings.Join(digests, ", "))
	}
}

// splitFamily splits "<name>/<variant>" (the name may contain dots, the
// separator is the FIRST slash).
func splitFamily(s string) (string, string, error) {
	name, variant, ok := strings.Cut(s, "/")
	if !ok || name == "" || variant == "" || strings.Contains(variant, "/") {
		return "", "", fmt.Errorf("invalid family %q: expected <name>/<variant> (e.g. llama.cpp/cpu-avx2)", s)
	}
	return name, variant, nil
}

// versionString renders the immutable install version identifier.
func versionString(upstream string, recipeRevision int) string {
	return installer.VersionString(store.RegistryArtifact{
		UpstreamVersion: upstream,
		RecipeRevision:  recipeRevision,
	})
}
