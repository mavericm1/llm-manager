package tui

// Engine management for the TUI: the exact logic of llmmgr engine
// list / install / install-prebuilt / recipes / update / pin / unpin /
// rollback / prune / build / export / import, composed from the frozen
// internal packages.

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	llmmanager "github.com/mavericm1/llm-manager"
	internalapp "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/index"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/store"
)

// recipeCatalogFS resolves the recipe catalog FS and root: recipesDir when
// non-empty (the CLI's --recipes-dir), else the catalog embedded in this
// binary (llmmanager.EmbeddedRecipes), else the injected override (tests).
func (s *Service) recipeCatalogFS(recipesDir string) (fs.FS, string) {
	if d := strings.TrimSpace(recipesDir); d != "" {
		return os.DirFS(d), "."
	}
	fsys := s.cfg.RecipesFS
	if fsys == nil {
		fsys = llmmanager.EmbeddedRecipes
	}
	root := strings.TrimSpace(s.cfg.RecipesRoot)
	if root == "" {
		root = "recipes"
	}
	return fsys, root
}

// ListInstalledEngines returns the deterministic installed-engine view
// with active / last-known-good / pinned / revoked status.
func (s *Service) ListInstalledEngines(ctx context.Context) ([]installer.InstalledView, error) {
	inst, err := s.Installer()
	if err != nil {
		return nil, err
	}
	return inst.List(ctx)
}

// RecipeView is one discovered recipe with its live host-compatibility
// verdict.
type RecipeView struct {
	// Entry is the discovered recipe.
	Entry installer.RecipeEntry
	// Compatible reports whether the recipe fits this host.
	Compatible bool
	// CompatReason is the concrete incompatibility reason (empty when
	// compatible).
	CompatReason string
}

// ListRecipes discovers the recipe catalog (embedded by default, or from
// recipesDir when non-empty) and evaluates every entry's compatibility
// against the probed host. modeFilter is "", "prebuilt" or "build";
// syncKnown also refreshes knownRecipes.json.
func (s *Service) ListRecipes(ctx context.Context, modeFilter, recipesDir string, syncKnown bool) ([]RecipeView, error) {
	fsys, root := s.recipeCatalogFS(recipesDir)
	entries, err := installer.DiscoverRecipes(fsys, root)
	if err != nil {
		return nil, fmt.Errorf("tui: read recipe catalog: %w", err)
	}
	if syncKnown {
		if _, serr := installer.SyncKnownRecipes(ctx, s.Stores(), entries); serr != nil {
			s.warn("warning: knownRecipes.json sync failed: %v", serr)
		}
	}
	host, err := s.DetectHardware(ctx)
	if err != nil {
		return nil, fmt.Errorf("tui: detect hardware: %w", err)
	}
	out := make([]RecipeView, 0, len(entries))
	for _, e := range entries {
		if modeFilter != "" && e.Mode != modeFilter {
			continue
		}
		v := RecipeView{Entry: e}
		v.Compatible, v.CompatReason = installer.EvaluateRecipeCompatibility(e, host)
		out = append(out, v)
	}
	return out, nil
}

// InstallPrebuiltOpts controls one InstallPrebuiltRecipe call: the exact
// option surface of `llmmgr engine install-prebuilt` (--activate, --force,
// --asset, --companion, --no-nixos-patch, --recipes-dir).
type InstallPrebuiltOpts struct {
	Activate   bool
	Force      bool
	OnProgress func(download.ProgressEvent)
	// LocalAssetPath is a locally available copy of the pinned upstream
	// asset (offline install; must hash to the recipe's pinned sha256).
	LocalAssetPath string
	// CompanionPaths are the local copies of companion archives, in recipe
	// order ("" entries fall back to downloading that companion).
	CompanionPaths []string
	// SkipNixOSPatch disables the NixOS interpreter/RUNPATH compatibility
	// patch for prebuilt-upstream executables.
	SkipNixOSPatch bool
	// RecipesDir, when non-empty, resolves the recipe from this directory
	// instead of the catalog embedded in this binary.
	RecipesDir string
}

// InstallPrebuiltRecipe verifies and installs one discovered prebuilt
// recipe through the exact verified FS path (the CLI's install-prebuilt
// <name>/<variant> form).
func (s *Service) InstallPrebuiltRecipe(ctx context.Context, entry installer.RecipeEntry, opts InstallPrebuiltOpts) (store.EngineInstall, error) {
	fsys, _ := s.recipeCatalogFS(opts.RecipesDir)
	inst, err := s.Installer()
	if err != nil {
		return store.EngineInstall{}, err
	}
	install, err := inst.InstallFromPrebuiltRecipeFS(ctx, fsys, entry, installer.PrebuiltRecipeOptions{
		Activate:            opts.Activate,
		Force:               opts.Force,
		LocalAssetPath:      strings.TrimSpace(opts.LocalAssetPath),
		LocalCompanionPaths: opts.CompanionPaths,
		SkipNixOSPatch:      opts.SkipNixOSPatch,
		OnProgress:          opts.OnProgress,
	})
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("tui: install-prebuilt %s: %w", entry.Key(), err)
	}
	return install, nil
}

// InstallPrebuiltRecipeFile installs one recipe FILE on disk through the
// verbatim historical path (the CLI's install-prebuilt <recipe.toml> form).
func (s *Service) InstallPrebuiltRecipeFile(ctx context.Context, recipePath string, opts InstallPrebuiltOpts) (store.EngineInstall, error) {
	recipePath = strings.TrimSpace(recipePath)
	if recipePath == "" {
		return store.EngineInstall{}, errors.New("tui: install-prebuilt requires a recipe file path")
	}
	abs, err := filepath.Abs(recipePath)
	if err != nil {
		return store.EngineInstall{}, err
	}
	st, err := os.Stat(abs)
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("tui: recipe %s: %w", recipePath, err)
	}
	if !st.Mode().IsRegular() {
		return store.EngineInstall{}, fmt.Errorf("tui: recipe %s is not a regular file", recipePath)
	}
	inst, err := s.Installer()
	if err != nil {
		return store.EngineInstall{}, err
	}
	install, err := inst.InstallFromPrebuiltRecipe(ctx, abs, installer.PrebuiltRecipeOptions{
		Activate:            opts.Activate,
		Force:               opts.Force,
		LocalAssetPath:      strings.TrimSpace(opts.LocalAssetPath),
		LocalCompanionPaths: opts.CompanionPaths,
		SkipNixOSPatch:      opts.SkipNixOSPatch,
		OnProgress:          opts.OnProgress,
	})
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("tui: install-prebuilt %s: %w", recipePath, err)
	}
	return install, nil
}

// Registry metadata pins the sizes of the primary archive and companions.
// The installer downloads them in sequence and emits completion once per file.
func registryProgress(a store.RegistryArtifact, report func(download.ProgressEvent)) func(download.ProgressEvent) {
	if report == nil || len(a.Companions) == 0 {
		return report
	}
	total := a.Size
	for _, comp := range a.Companions {
		total += comp.Size
	}
	totalFiles := 1 + len(a.Companions)
	var completed int64
	var filesDone int
	return func(e download.ProgressEvent) {
		e.BytesTransferred = completed + max(e.BytesTransferred, e.ResumedFrom)
		e.TotalBytes = total
		if e.Phase == download.PhaseComplete {
			completed = e.BytesTransferred
			filesDone++
			if filesDone < totalFiles {
				e.Phase = download.PhaseDownloading
			}
		}
		report(e)
	}
}

// InstallRegistryEngine installs one registry artifact by name/variant/
// digest (the CLI's engine install), activating it.
func (s *Service) InstallRegistryEngine(ctx context.Context, name, variant, digest string, force bool, onProgress func(download.ProgressEvent)) (store.EngineInstall, error) {
	ch := s.ChannelOrDefault()
	artifact, err := s.pickFamilyArtifact(ctx, name, variant, digest)
	if err != nil {
		return store.EngineInstall{}, err
	}
	inst, err := s.Installer()
	if err != nil {
		return store.EngineInstall{}, err
	}
	install, err := inst.Install(ctx, artifact, installer.InstallOptions{
		Channel:    ch,
		Activate:   true,
		Force:      force,
		OnProgress: registryProgress(artifact, onProgress),
	})
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("tui: install %s/%s: %w", name, variant, err)
	}
	return install, nil
}

// engineRegistry reads the verified cache unless an explicit action requests
// a signed refresh. Neither path downloads engine packages.
func (s *Service) engineRegistry(ctx context.Context, refresh bool) (index.CandidateView, error) {
	ch := s.ChannelOrDefault()
	idx, err := s.IndexClient()
	if err != nil {
		return index.CandidateView{}, err
	}
	if refresh {
		if _, err := idx.Refresh(ctx, ch); err != nil {
			return index.CandidateView{}, fmt.Errorf("refresh registry (%s): %w", ch, err)
		}
	}
	return idx.Candidates(ctx, ch)
}

// UpdateEngines refreshes the signed index and updates every installed
// family to the newest candidate (the CLI's engine update). Empty
// onlyEngine/onlyVariant update everything; force overrides pins.
func (s *Service) UpdateEngines(ctx context.Context, onlyEngine, onlyVariant string, force bool, onProgress func(download.ProgressEvent)) ([]store.EngineInstall, error) {
	view, err := s.engineRegistry(ctx, true)
	if err != nil {
		return nil, err
	}
	if !view.AuthorizesNewInstalls {
		return nil, errors.New("tui: the refreshed index is expired; it cannot authorize new installations")
	}
	inst, err := s.Installer()
	if err != nil {
		return nil, err
	}
	installed, err := inst.List(ctx)
	if err != nil {
		return nil, err
	}

	var updated []store.EngineInstall
	var failures []string
	for _, plan := range installer.PlanUpdates(installed, view.Artifacts, onlyEngine, onlyVariant) {
		key := plan.Key
		if plan.Target == nil {
			continue
		}
		if plan.PinnedDigest != "" && !force {
			s.warn("warning: %s is pinned to %s; skipped (force to override)", key, ShortDigest(plan.PinnedDigest))
			continue
		}
		install, ierr := inst.ApplyUpdate(ctx, plan, installer.InstallOptions{
			Channel:    view.Channel,
			MovePin:    force,
			Activate:   true,
			Force:      force,
			OnProgress: registryProgress(*plan.Target, onProgress),
		})
		if install.Digest != "" {
			updated = append(updated, install)
		}
		if ierr != nil {
			failures = append(failures, fmt.Sprintf("%s: %v", key, ierr))
		}
	}
	if len(failures) > 0 {
		return updated, fmt.Errorf("tui: engine update failed: %s", strings.Join(failures, "; "))
	}
	return updated, nil
}

// PromoteEngine activates one installed digest.
func (s *Service) PromoteEngine(ctx context.Context, digest string) error {
	inst, err := s.Installer()
	if err != nil {
		return err
	}
	return inst.Promote(ctx, digest)
}

// DeactivateEngine clears the active pointer of one (name, variant) family.
func (s *Service) DeactivateEngine(ctx context.Context, name, variant string) error {
	inst, err := s.Installer()
	if err != nil {
		return err
	}
	return inst.Deactivate(ctx, name, variant)
}

// EngineRemoveResult re-exports the installer remove outcome.
type EngineRemoveResult = installer.RemoveResult

// RemoveEngine deletes one installed engine package by digest.
func (s *Service) RemoveEngine(ctx context.Context, digest string, force bool) (EngineRemoveResult, error) {
	inst, err := s.Installer()
	if err != nil {
		return EngineRemoveResult{}, err
	}
	return inst.Remove(ctx, digest, force)
}

// PinEngine pins one (name, variant) family to a digest.
func (s *Service) PinEngine(ctx context.Context, name, variant, digest string) error {
	inst, err := s.Installer()
	if err != nil {
		return err
	}
	return inst.Pin(ctx, name, variant, digest)
}

// UnpinEngine removes the pin of one (name, variant) family.
func (s *Service) UnpinEngine(ctx context.Context, name, variant string) error {
	inst, err := s.Installer()
	if err != nil {
		return err
	}
	return inst.Unpin(ctx, name, variant)
}

// RollbackEngine rolls one (name, variant) family back to its
// last-known-good digest and returns it.
func (s *Service) RollbackEngine(ctx context.Context, name, variant string) (string, error) {
	inst, err := s.Installer()
	if err != nil {
		return "", err
	}
	return inst.Rollback(ctx, name, variant)
}

// PruneResult re-exports the installer prune outcome.
type PruneResult = installer.PruneResult

// PruneEngines removes unreferenced installs (the CLI's engine prune).
func (s *Service) PruneEngines(ctx context.Context) (PruneResult, error) {
	inst, err := s.Installer()
	if err != nil {
		return PruneResult{}, err
	}
	return inst.Prune(ctx)
}

// BuildOpts controls one BuildEngine call: the exact option surface of
// `llmmgr engine build`. Mode A (StagedDir) ingests an already-staged build
// directory; Mode B (RecipePath) runs scripts/build-engine.sh under RepoRoot
// with explicit validated arguments — never through a shell.
type BuildOpts struct {
	// StagedDir ingests a pre-staged build package (Mode A).
	StagedDir string
	// RecipePath is the <recipe.toml> file to build from (Mode B).
	RecipePath string
	// RepoRoot is the repository root containing scripts/build-engine.sh
	// ("" defaults to $LLMMGR_REPO_ROOT or ".").
	RepoRoot string
	// SourceDir uses this local git checkout as the pinned source.
	SourceDir string
	// PrebuiltFile uses this local file as the prebuilt upstream asset.
	PrebuiltFile string
	// Activate promotes the build on success.
	Activate bool
	// Force overrides a pin on a different digest during activation.
	Force bool
}

// BuildEngine installs an engine from a staged build directory or builds
// one from a recipe via scripts/build-engine.sh (exec.CommandContext with
// explicit validated args — never sh -c), then ingests it through the
// verified InstallLocalBuild path.
func (s *Service) BuildEngine(ctx context.Context, opts BuildOpts) (store.EngineInstall, error) {
	inst, err := s.Installer()
	if err != nil {
		return store.EngineInstall{}, err
	}
	buildOpts := installer.LocalBuildOptions{Activate: opts.Activate, Force: opts.Force}

	if staged := strings.TrimSpace(opts.StagedDir); staged != "" {
		abs, aerr := filepath.Abs(staged)
		if aerr != nil {
			return store.EngineInstall{}, aerr
		}
		install, ierr := inst.InstallLocalBuild(ctx, abs, buildOpts)
		if ierr != nil {
			return store.EngineInstall{}, fmt.Errorf("tui: install local build: %w", ierr)
		}
		return install, nil
	}

	recipeArg := strings.TrimSpace(opts.RecipePath)
	if recipeArg == "" {
		return store.EngineInstall{}, errors.New("tui: build requires a <recipe.toml> or --staged-dir <dir>")
	}
	recipePath, err := filepath.Abs(recipeArg)
	if err != nil {
		return store.EngineInstall{}, err
	}
	rst, err := os.Stat(recipePath)
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("tui: recipe %s: %w", recipeArg, err)
	}
	if !rst.Mode().IsRegular() {
		return store.EngineInstall{}, fmt.Errorf("tui: recipe %s is not a regular file", recipeArg)
	}

	root := strings.TrimSpace(opts.RepoRoot)
	if root == "" {
		root = strings.TrimSpace(os.Getenv("LLMMGR_REPO_ROOT"))
	}
	if root == "" {
		root = "."
	}
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return store.EngineInstall{}, err
	}
	scriptPath := filepath.Join(absRoot, "scripts", "build-engine.sh")
	sst, err := os.Stat(scriptPath)
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("tui: build entrypoint %s: %w", scriptPath, err)
	}
	if !sst.Mode().IsRegular() {
		return store.EngineInstall{}, fmt.Errorf("tui: build entrypoint %s is not a regular file", scriptPath)
	}
	if sst.Mode().Perm()&0o111 == 0 {
		return store.EngineInstall{}, fmt.Errorf("tui: build entrypoint %s is not executable", scriptPath)
	}

	// Fresh temp output root, removed on exit (the package is ingested
	// into the immutable install dir before cleanup).
	outDir, err := os.MkdirTemp("", "llmmgr-engine-build-")
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("tui: create build output dir: %w", err)
	}
	defer func() { _ = os.RemoveAll(outDir) }()

	scriptArgs := []string{recipePath, "--out-dir", outDir}
	if sd := strings.TrimSpace(opts.SourceDir); sd != "" {
		absSD, serr := filepath.Abs(sd)
		if serr != nil {
			return store.EngineInstall{}, serr
		}
		dst, serr := os.Stat(absSD)
		if serr != nil {
			return store.EngineInstall{}, fmt.Errorf("tui: --source-dir %s: %w", sd, serr)
		}
		if !dst.IsDir() {
			return store.EngineInstall{}, fmt.Errorf("tui: --source-dir %s is not a directory", sd)
		}
		scriptArgs = append(scriptArgs, "--source-dir", absSD)
	}
	if pf := strings.TrimSpace(opts.PrebuiltFile); pf != "" {
		absPF, perr := filepath.Abs(pf)
		if perr != nil {
			return store.EngineInstall{}, perr
		}
		pst, perr := os.Stat(absPF)
		if perr != nil {
			return store.EngineInstall{}, fmt.Errorf("tui: --prebuilt-file %s: %w", pf, perr)
		}
		if !pst.Mode().IsRegular() {
			return store.EngineInstall{}, fmt.Errorf("tui: --prebuilt-file %s is not a regular file", pf)
		}
		scriptArgs = append(scriptArgs, "--prebuilt-file", absPF)
	}

	cmd := exec.CommandContext(ctx, scriptPath, scriptArgs...)
	output, err := cmd.CombinedOutput()
	if err != nil {
		tail := string(output)
		if len(tail) > 4096 {
			tail = tail[len(tail)-4096:]
		}
		return store.EngineInstall{}, fmt.Errorf("tui: scripts/build-engine.sh failed: %w\n%s", err, tail)
	}
	stagedPath, err := findStagedPackage(outDir)
	if err != nil {
		return store.EngineInstall{}, err
	}
	install, err := inst.InstallLocalBuild(ctx, stagedPath, buildOpts)
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("tui: install local build: %w", err)
	}
	return install, nil
}

// ExportEngineBundleOpts controls one ExportEngineBundle call: the exact
// option surface of `llmmgr engine export` (--output, --engine, --variant,
// --digest, --archive repeatable, --snapshot, --sig).
type ExportEngineBundleOpts struct {
	OutputPath    string
	Channel       string
	EngineFilter  string
	VariantFilter string
	DigestFilter  string
	// ArchivePaths are the local verified archive files to include
	// (fetched from the registry when omitted).
	ArchivePaths []string
	// SnapshotPath pins the snapshot.json ("" = the verified cached
	// snapshot for the channel).
	SnapshotPath string
	// SignaturePath pins the snapshot.json.minisig ("" = the cached
	// signature for the channel).
	SignaturePath string
}

// ExportEngineBundle writes a signed offline bundle (the CLI's engine
// export). An empty Channel defaults to the configured/flag channel
// (the CLI resolves app.ChannelOrDefault()).
func (s *Service) ExportEngineBundle(ctx context.Context, opts ExportEngineBundleOpts) (installer.ExportResult, error) {
	inst, err := s.Installer()
	if err != nil {
		return installer.ExportResult{}, err
	}
	channel := strings.TrimSpace(opts.Channel)
	if channel == "" {
		channel = s.ChannelOrDefault()
	}
	return inst.ExportBundle(ctx, installer.ExportOptions{
		Channel:       channel,
		OutputPath:    opts.OutputPath,
		EngineFilter:  opts.EngineFilter,
		VariantFilter: opts.VariantFilter,
		DigestFilter:  opts.DigestFilter,
		SnapshotPath:  strings.TrimSpace(opts.SnapshotPath),
		SignaturePath: strings.TrimSpace(opts.SignaturePath),
		ArchivePaths:  opts.ArchivePaths,
	})
}

// ImportEngineBundleOpts controls one ImportEngineBundle call.
type ImportEngineBundleOpts struct {
	Activate      bool
	Force         bool
	EngineFilter  string
	VariantFilter string
	DigestFilter  string
}

// ImportEngineBundle installs engines from a signed offline bundle (the
// CLI's engine import).
func (s *Service) ImportEngineBundle(ctx context.Context, bundlePath string, opts ImportEngineBundleOpts) (installer.ImportBundleResult, error) {
	inst, err := s.Installer()
	if err != nil {
		return installer.ImportBundleResult{}, err
	}
	return inst.ImportBundle(ctx, bundlePath, installer.ImportBundleOptions{
		Activate:      opts.Activate,
		Force:         opts.Force,
		EngineFilter:  opts.EngineFilter,
		VariantFilter: opts.VariantFilter,
		DigestFilter:  opts.DigestFilter,
	})
}

func (s *Service) pickFamilyArtifact(ctx context.Context, name, variant, digest string) (store.RegistryArtifact, error) {
	idx, err := s.IndexClient()
	if err != nil {
		return store.RegistryArtifact{}, err
	}
	return internalapp.PickFamilyArtifact(ctx, idx, s.ChannelOrDefault(), name, variant, strings.TrimSpace(digest))
}

// findStagedPackage locates the single staged package directory under the
// build output root (the CLI's findStagedPackage, verbatim): the directory
// containing manifest.unsigned.json (recipe-schema.md §10). In-flight
// ".staging-*" directories are skipped.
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
		return "", fmt.Errorf("tui: locate staged package under %s: %w", outDir, err)
	}
	switch len(found) {
	case 0:
		return "", errors.New("tui: build completed but produced no staged package under its output directory")
	case 1:
		return found[0], nil
	default:
		return "", fmt.Errorf("tui: build produced %d staged packages under %s; expected exactly one", len(found), outDir)
	}
}

// RecipeMode constants (frozen store values).
const (
	ModePrebuilt = store.ModePrebuilt
	ModeBuild    = store.ModeBuild
)

// ---------------------------------------------------------------------------
// External (user-managed) inference engines (external-engines.toml).
// ---------------------------------------------------------------------------

// ExternalEngineRow summarizes one user-managed external inference engine from
// external-engines.toml for the Engines tab, inspect modal, and engine pickers.
// Every field is derived purely via static configuration validation and
// filesystem metadata — external binaries are NEVER executed.
type ExternalEngineRow struct {
	Name               string
	Policy             string // "external:<name>"
	Description        string
	Backend            string
	Formats            []string
	Status             string // "available" | "disabled" | "missing" | "invalid"
	Enabled            bool
	Available          bool
	Executable         string
	ResolvedExecutable string
	ExecutableSHA256   string
	ConfigDigest       string
	IdentityDigest     string
	WorkingDirectory   string
	UpstreamModelID    string
	DeclaredCaps       []string
	HealthPath         string
	HealthReadyStatus  []int
	HealthLoading      []int
	HealthTimeout      string
	SchedulingSummary  string
	Resources          config.ExternalResourcesConfig
	Defaults           config.ExternalEngineDefaults
	Args               []string
	OptionalArgs       []config.ExternalOptionalArgGroup
	Environment        []string // sorted "KEY=VALUE" entries with sensitive values redacted
	Notes              string   // non-empty issue/error note when unavailable or invalid
	ConfigPath         string
}

// ListExternalEngines reloads external-engines.toml (preserving the last valid
// configuration when the file currently fails validation) and inspects every
// configured external engine without ever executing external binaries. It
// returns the inspected rows plus any current configuration validation error.
func (s *Service) ListExternalEngines(ctx context.Context) ([]ExternalEngineRow, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	cfgErr := s.ReloadExternalEngines()
	cfg := s.ExternalEngines()
	cfgPath := s.BasePaths().ExternalEnginesFile()

	names := cfg.SortedNames()
	rows := make([]ExternalEngineRow, 0, len(names))
	for _, name := range names {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		def := cfg.Engines[name]
		st := config.InspectExternalEngine(name, def)
		cfgDigest := config.CanonicalConfigDigest(name, def)

		identityDigest := ""
		if st.ExecutableSHA256 != "" {
			resolved := st.ResolvedExecutable
			if resolved == "" {
				resolved = st.ExecutablePath
			}
			identityDigest = config.CanonicalIdentityDigest(name, def, st.ExecutableSHA256, resolved)
		}

		timeoutStr := def.Health.StartupTimeout
		if d, terr := def.Health.EffectiveStartupTimeout(); terr == nil {
			timeoutStr = d.String()
		}

		schedSummary := ""
		if extAdapter, aerr := external.NewAdapter(name, def, nil); aerr == nil {
			schedSummary = internalapp.ExternalSchedulingPolicy(extAdapter, adapters.Workload{}).PolicySummary
		} else if st.Issue == "" {
			st.Issue = aerr.Error()
		}

		rows = append(rows, ExternalEngineRow{
			Name:               name,
			Policy:             config.FormatExternalEnginePolicy(name),
			Description:        def.Description,
			Backend:            def.Backend,
			Formats:            slices.Clone(def.Formats),
			Status:             st.Status,
			Enabled:            st.Enabled,
			Available:          st.Available,
			Executable:         st.ExecutablePath,
			ResolvedExecutable: st.ResolvedExecutable,
			ExecutableSHA256:   st.ExecutableSHA256,
			ConfigDigest:       cfgDigest,
			IdentityDigest:     identityDigest,
			WorkingDirectory:   def.WorkingDirectory,
			UpstreamModelID:    def.UpstreamModelID,
			DeclaredCaps:       def.Capabilities.DeclaredList(),
			HealthPath:         def.Health.EffectivePath(),
			HealthReadyStatus:  def.Health.EffectiveReadyStatus(),
			HealthLoading:      def.Health.EffectiveLoadingStatus(),
			HealthTimeout:      timeoutStr,
			SchedulingSummary:  schedSummary,
			Resources:          def.Resources,
			Defaults:           def.Defaults,
			Args:               slices.Clone(def.Args),
			OptionalArgs:       slices.Clone(def.OptionalArgs),
			Environment:        formatRedactedExternalEnv(def.Environment),
			Notes:              st.Issue,
			ConfigPath:         cfgPath,
		})
	}
	return rows, cfgErr
}

// ExplainExternalEngine resolves modelRef locally (no download) and computes
// a dry-run ExternalExplanation for the named external engine without ever
// executing the external binary.
func (s *Service) ExplainExternalEngine(ctx context.Context, name, modelRef string, opts adapters.RuntimeOptions) (internalapp.ExternalExplanation, error) {
	if err := ctx.Err(); err != nil {
		return internalapp.ExternalExplanation{}, err
	}
	models, err := s.ModelManager()
	if err != nil {
		return internalapp.ExternalExplanation{}, err
	}
	ref := strings.TrimSpace(modelRef)
	set, err := models.Lookup(ctx, ref)
	if err != nil {
		return internalapp.ExternalExplanation{}, fmt.Errorf("tui: resolve model %s: %w", ref, err)
	}
	publicID := DefaultRunAlias(ref, set)
	return s.workloads().ExplainExternalWorkload(ctx, name, set, opts, publicID)
}

// GetExternalEngine returns the current in-memory configuration for one
// external engine by name (for lossless TUI editing).
func (s *Service) GetExternalEngine(name string) (config.ExternalEngineConfig, bool) {
	cfg := s.ExternalEngines()
	def, ok := cfg.Engines[strings.TrimSpace(name)]
	return def, ok
}

// SaveExternalEngine validates and atomically persists one external engine
// definition into external-engines.toml, then reloads the in-memory snapshot.
// If the existing external-engines.toml cannot currently be parsed/validated,
// SaveExternalEngine refuses to overwrite it so hand-edited files are never
// clobbered.
func (s *Service) SaveExternalEngine(ctx context.Context, name string, def config.ExternalEngineConfig, overwrite bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	name = strings.TrimSpace(name)
	if err := config.ValidateExternalEngineName(name); err != nil {
		return err
	}
	if err := config.ValidateExternalEngine(name, def); err != nil {
		return err
	}
	cfgPath := s.BasePaths().ExternalEnginesFile()
	cfg, err := config.LoadExternalEngines(cfgPath)
	if err != nil {
		return fmt.Errorf("cannot modify invalid %s (fix the existing file first): %w", cfgPath, err)
	}
	if cfg.Schema == 0 {
		cfg.Schema = config.ExternalEnginesSchemaVersion
	}
	if cfg.Engines == nil {
		cfg.Engines = map[string]config.ExternalEngineConfig{}
	}
	if !overwrite {
		if _, exists := cfg.Engines[name]; exists {
			return fmt.Errorf("external engine %q already exists", name)
		}
	}
	cfg.Engines[name] = def
	if err := config.SaveExternalEngines(cfgPath, cfg); err != nil {
		return err
	}
	return s.ReloadExternalEngines()
}

// SetExternalEngineEnabled updates the enabled flag for an existing external
// engine in external-engines.toml and reloads the in-memory snapshot.
func (s *Service) SetExternalEngineEnabled(ctx context.Context, name string, enabled bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	name = strings.TrimSpace(name)
	cfgPath := s.BasePaths().ExternalEnginesFile()
	cfg, err := config.LoadExternalEngines(cfgPath)
	if err != nil {
		return fmt.Errorf("cannot modify invalid %s (fix the existing file first): %w", cfgPath, err)
	}
	def, ok := cfg.Engines[name]
	if !ok {
		return fmt.Errorf("external engine %q not found", name)
	}
	v := enabled
	def.Enabled = &v
	cfg.Engines[name] = def
	if err := config.SaveExternalEngines(cfgPath, cfg); err != nil {
		return err
	}
	return s.ReloadExternalEngines()
}

func formatRedactedExternalEnv(env map[string]string) []string {
	if len(env) == 0 {
		return nil
	}
	redacted := config.RedactExternalEnv(env)
	keys := make([]string, 0, len(redacted))
	for k := range redacted {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]string, 0, len(keys))
	for _, k := range keys {
		out = append(out, k+"="+redacted[k])
	}
	return out
}
