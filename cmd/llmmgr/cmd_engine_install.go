package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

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
