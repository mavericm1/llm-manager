package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	internalapp "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/store"
)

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
		return flagExitCode(err)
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
  llmmgr engine install-prebuilt recipes/llama.cpp-prebuilt/prebuilt-vulkan.toml
  llmmgr engine install-prebuilt recipe.toml --asset ./llama-bin.tar.gz --activate

options:
`)
		fs.PrintDefaults()
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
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
	if entry.Compatibility.Linkage == store.LinkageManagedPython {
		space := "several GiB"
		switch entry.Compatibility.Backend {
		case "cuda":
			space = "about 9 GiB"
		case "rocm":
			space = "about 20+ GiB"
		}
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr: first install downloads uv, private Python and locked %s wheels. Allow %s plus download cache. Verification can take several minutes.\n", entry.Compatibility.Backend, space)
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
		return flagExitCode(err)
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

	pr := NewProgressRenderer(app.Stderr)
	exit := 0
	for _, plan := range installer.PlanUpdates(installed, view.Artifacts, *onlyEngine, *onlyVariant) {
		key := plan.Key
		if plan.Target == nil {
			_, _ = fmt.Fprintf(app.Stdout, "llmmgr: %s: already up to date\n", key)
			continue
		}
		if plan.PinnedDigest != "" && !*force {
			_, _ = fmt.Fprintf(app.Stdout, "llmmgr: %s: pinned to %s; skipping (use --force to override)\n",
				key, shortDigest(plan.PinnedDigest))
			continue
		}
		install, err := inst.ApplyUpdate(ctx, plan, installer.InstallOptions{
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

func pickFamilyArtifact(ctx context.Context, app *App, name, variant, digest string) (store.RegistryArtifact, error) {
	idx, err := app.IndexClient()
	if err != nil {
		return store.RegistryArtifact{}, err
	}
	return internalapp.PickFamilyArtifact(ctx, idx, app.ChannelOrDefault(), name, variant, digest)
}
