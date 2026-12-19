package main

import (
	"context"
	"fmt"
	"io/fs"
	"sort"
	"strings"

	// The module-root package carries the embedded recipe catalog
	// (//go:embed recipes/*/*.toml): the cold-start auto-install selects a
	// matching recipe from the catalog embedded in this binary, so a fresh
	// machine bootstraps an engine with ZERO checkout and ZERO registry.
	llmmanager "github.com/mavericm1/llm-manager"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/engines/resolver"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/store"
)

// This file implements the cold-start AUTO-INSTALL of a matching embedded
// prebuilt-upstream engine (owner-approved prebuilt-first policy,
// ARCHITECTURE.md §1/§4): when `llmmgr run` resolves a workload on a host
// with NO installed engine and NO signed-registry candidates, the manager
// selects the best mode = "prebuilt" recipe from the embedded catalog,
// verifies and installs it through the exact same verified path as
// 'llmmgr engine install-prebuilt', and resolves the resulting executable.
//
// The auto-install is strictly gated (resolveEngineRef):
//
//   - ONLY `run` may acquire: serve's workload request carries
//     AllowAcquire=false, so the router NEVER downloads (unprovisioned
//     catalog entries answer 503 instead),
//   - a signed registry (len(view.Artifacts) != 0) or any installed engine
//     always keeps resolver precedence — the embedded catalog is the
//     LAST resort, never a silent override,
//   - a trust-policy rejection (a revoked digest or a pinned variant) is
//     NEVER bypassed: if the resolver rejected a candidate because it is
//     revoked or pinned, the auto-install refuses to work around it,
//   - explicit --engine / --variant / --backend filters restrict the
//     selection STRICTLY (a user override never silently falls back to a
//     different recipe),
//   - the model format must be supported by the recipe, and an explicit
//     --gpu-layers 0 restricts selection to CPU backends while a non-zero
//     --gpu-layers requires a GPU (cuda/vulkan) backend.

// embeddedRecipeCatalog resolves the recipe catalog filesystem and root
// used by the cold-start auto-install: App.RecipesFS (or the catalog
// EMBEDDED in this binary when nil) and App.RecipesRoot (default
// "recipes", the //go:embed prefix of the embedded catalog).
func (a *App) embeddedRecipeCatalog() (fs.FS, string) {
	fsys := a.RecipesFS
	if fsys == nil {
		fsys = llmmanager.EmbeddedRecipes
	}
	root := strings.TrimSpace(a.RecipesRoot)
	if root == "" {
		root = embeddedRecipesRoot
	}
	return fsys, root
}

// embeddedRejection is one embedded prebuilt recipe the cold-start selector
// considered and rejected, paired with the concrete reason (so `--explain`
// can report every candidate, never silently dropping one).
type embeddedRejection struct {
	// Key is the "<name>/<variant>" catalog key.
	Key string
	// Reason is the human-readable rejection cause.
	Reason string
}

// selectEmbeddedPrebuiltRecipe picks the best mode = "prebuilt" recipe from
// the catalog for one workload on one host. It is a PURE function (no I/O,
// no clock): the caller supplies the discovered entries, the host snapshot
// and the request. It enforces every cold-start invariant:
//
//   - only mode = "prebuilt" recipes are candidates (mode = "build" recipes
//     are never auto-installed),
//   - the recipe must fit the host (installer.EvaluateRecipeCompatibility:
//     OS/arch, CPU ISA, glibc floor, CUDA SM/PTX + driver, Vulkan loader),
//   - the model format must be supported (req.Set.Format is one of the
//     recipe's compatibility formats),
//   - an explicit --gpu-layers 0 restricts selection to CPU backends and a
//     non-zero --gpu-layers requires a GPU (cuda/vulkan) backend,
//   - explicit --engine / --variant / --backend filters restrict STRICTLY:
//     a non-matching recipe is rejected, never silently replaced,
//   - ranking: backend cuda > vulkan > cpu, then prefer llama.cpp when the
//     engine family is auto, then Name asc, then Variant asc.
//
// It returns the winning entry (ok = true) or, when nothing fits, the empty
// entry together with EVERY rejection and its reason (ok = false) so the
// `--explain` report can show concrete constraints.
func selectEmbeddedPrebuiltRecipe(entries []installer.RecipeEntry, host hwdetect.Snapshot, req workloadRequest) (installer.RecipeEntry, []embeddedRejection, bool) {
	familyIsAuto := req.EngineFamily == "" || req.EngineFamily == resolver.EngineFamilyAuto
	var candidates []installer.RecipeEntry
	var rejections []embeddedRejection

	for _, entry := range entries {
		if entry.Mode != store.ModePrebuilt {
			continue // mode = "build" recipes are never auto-installed
		}
		if !familyIsAuto && entry.Name != req.EngineFamily {
			rejections = append(rejections, embeddedRejection{entry.Key(),
				fmt.Sprintf("engine family filter %q does not match %q", req.EngineFamily, entry.Name)})
			continue
		}
		if req.Variant != "" && entry.Variant != req.Variant {
			rejections = append(rejections, embeddedRejection{entry.Key(),
				fmt.Sprintf("variant filter %q does not match %q", req.Variant, entry.Variant)})
			continue
		}
		if req.Backend != "" && entry.Compatibility.Backend != req.Backend {
			rejections = append(rejections, embeddedRejection{entry.Key(),
				fmt.Sprintf("backend filter %q does not match %q", req.Backend, entry.Compatibility.Backend)})
			continue
		}
		if ok, reason := installer.EvaluateRecipeCompatibility(entry, host); !ok {
			rejections = append(rejections, embeddedRejection{entry.Key(), reason})
			continue
		}
		if req.Set.Format != "" && !containsFormat(entry.Compatibility.Formats, req.Set.Format) {
			rejections = append(rejections, embeddedRejection{entry.Key(),
				fmt.Sprintf("recipe supports formats [%s] but the model format is %q",
					strings.Join(entry.Compatibility.Formats, ", "), req.Set.Format)})
			continue
		}
		if reason, blocked := gpuLayersBackendBlock(req, entry); blocked {
			rejections = append(rejections, embeddedRejection{entry.Key(), reason})
			continue
		}
		candidates = append(candidates, entry)
	}

	if len(candidates) == 0 {
		return installer.RecipeEntry{}, rejections, false
	}
	sortEmbeddedRecipes(candidates, familyIsAuto)
	return candidates[0], rejections, true
}

// gpuLayersBackendBlock enforces the --gpu-layers backend constraint of the
// cold-start selection: an explicit 0 (CPU-only offload) restricts selection
// to CPU backends, and any non-zero value (GPU offload requested) requires a
// GPU backend. A nil GPULayers (auto / engine default) imposes no backend
// constraint. It returns the rejection reason and whether the recipe is
// blocked.
func gpuLayersBackendBlock(req workloadRequest, entry installer.RecipeEntry) (string, bool) {
	gl := req.Options.GPULayers
	if gl == nil {
		return "", false // auto: no backend constraint from --gpu-layers
	}
	backend := entry.Compatibility.Backend
	if *gl == 0 {
		if backend != "cpu" {
			return fmt.Sprintf("--gpu-layers 0 requires a CPU backend but the recipe is %q", backend), true
		}
		return "", false
	}
	if backend != "cuda" && backend != "vulkan" && backend != "metal" {
		return fmt.Sprintf("--gpu-layers %d requires a GPU backend (cuda/vulkan/metal) but the recipe is %q", *gl, backend), true
	}
	return "", false
}

// sortEmbeddedRecipes orders the compatible candidates by the cold-start
// preference: backend cuda > vulkan > cpu, then — when the engine family is
// auto — prefer llama.cpp, then Name asc, then Variant asc. (name, variant)
// is unique per recipe, so this is a total order and the result is fully
// deterministic.
func sortEmbeddedRecipes(entries []installer.RecipeEntry, familyIsAuto bool) {
	sort.SliceStable(entries, func(i, j int) bool {
		a, b := entries[i], entries[j]
		if ra, rb := embeddedBackendRank(a.Compatibility.Backend), embeddedBackendRank(b.Compatibility.Backend); ra != rb {
			return ra > rb
		}
		if familyIsAuto {
			aLlama, bLlama := a.Name == "llama.cpp", b.Name == "llama.cpp"
			if aLlama != bLlama {
				return aLlama
			}
		}
		if a.Name != b.Name {
			return a.Name < b.Name
		}
		return a.Variant < b.Variant
	})
}

// embeddedBackendRank is the cold-start backend preference order: cuda >
// vulkan > cpu (the same backend precedence the resolver's stage-3 ranking
// uses, ARCHITECTURE.md §8 step 3).
func embeddedBackendRank(backend string) int {
	switch backend {
	case "cuda", "metal":
		return 3
	case "vulkan":
		return 2
	case "cpu":
		return 1
	default:
		return 0
	}
}

// containsFormat reports whether the recipe's compatibility format list
// carries the model format.
func containsFormat(formats []string, format string) bool {
	for _, f := range formats {
		if f == format {
			return true
		}
	}
	return false
}

// embeddedAutoInstallPolicyBlocked reports whether the resolver decision
// carries a trust-policy rejection — a revoked digest or a pinned variant —
// that the cold-start auto-install must NEVER bypass. Revocations and pins
// are hard trust boundaries (ARCHITECTURE.md §6): if the resolver rejected a
// candidate because its digest is revoked or its variant is pinned, the
// auto-install refuses to install something else to work around it.
func embeddedAutoInstallPolicyBlocked(decision resolver.Decision) bool {
	for _, r := range decision.Rejections {
		if r.Stage != resolver.StagePolicy {
			continue
		}
		if strings.Contains(r.Reason, "revoked") || strings.Contains(r.Reason, "pinned") {
			return true
		}
	}
	return false
}

// autoInstallEmbeddedPrebuilt selects the best matching embedded
// prebuilt-upstream recipe for one cold-start workload, verifies and
// installs it through the exact verified InstallFromPrebuiltRecipeFS path,
// and resolves the resulting executable. It is only reached when the
// caller's gate authorized acquisition (run with AllowAcquire, no
// signed-registry candidates, no installed engine, no policy rejection).
func (a *App) autoInstallEmbeddedPrebuilt(ctx context.Context, req workloadRequest, host hwdetect.Snapshot, decision resolver.Decision) (adapters.EngineRef, error) {
	fsys, root := a.embeddedRecipeCatalog()
	entries, err := installer.DiscoverRecipes(fsys, root)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: read recipe catalog: %w", err)
	}
	winner, rejections, ok := selectEmbeddedPrebuiltRecipe(entries, host, req)
	if req.Explain {
		a.printEmbeddedAutoInstallExplain(decision, rejections, winner, ok)
	}
	if !ok {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: no embedded prebuilt recipe matches this request (see the --explain report for the per-recipe reasons)")
	}

	// Keep knownRecipes.json populated and inspectable (best effort: the
	// install itself commits the recipe identity through the verified path).
	if _, serr := installer.SyncKnownRecipes(ctx, a.Stores(), entries); serr != nil {
		_, _ = fmt.Fprintf(a.Stderr, "llmmgr: warning: knownRecipes.json sync failed: %v\n", serr)
	}

	version := versionString(winner.UpstreamVersion, winner.Revision)
	_, _ = fmt.Fprintf(a.Stdout, "llmmgr: auto-installing verified prebuilt engine %s (%s) from upstream\n", winner.Key(), version)

	inst, err := a.Installer()
	if err != nil {
		return adapters.EngineRef{}, err
	}
	// The cold-start download progress renders on stderr only (TTY bar /
	// milestone lines); stdout keeps the startup summary machine-clean.
	pr := NewProgressRenderer(a.Stderr)
	install, err := inst.InstallFromPrebuiltRecipeFS(ctx, fsys, winner, installer.PrebuiltRecipeOptions{
		Activate:   true,
		OnProgress: downloadProgressAdapter(pr, winner.Key()),
	})
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: auto-install %s: %w", winner.Key(), err)
	}
	engineRef, err := inst.ResolveExecutable(ctx, install.Digest)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: resolve auto-installed engine: %w", err)
	}
	return engineRef, nil
}

// printEmbeddedAutoInstallExplain prints the cold-start auto-install
// selection report for --explain: the hardware evidence the decision was
// made from, every rejected recipe with its reason, and the selected
// <name>/<variant> <version>. It never prints secrets.
func (a *App) printEmbeddedAutoInstallExplain(decision resolver.Decision, rejections []embeddedRejection, winner installer.RecipeEntry, ok bool) {
	var b strings.Builder
	b.WriteString("embedded prebuilt auto-install:\n")
	if len(decision.HardwareEvidence) > 0 {
		b.WriteString("hardware evidence:\n")
		for _, line := range decision.HardwareEvidence {
			fmt.Fprintf(&b, "  - %s\n", line)
		}
	}
	if len(rejections) > 0 {
		b.WriteString("rejected recipes:\n")
		for _, r := range rejections {
			fmt.Fprintf(&b, "  - %s: %s\n", r.Key, r.Reason)
		}
	}
	if ok {
		fmt.Fprintf(&b, "selected: %s %s\n", winner.Key(), versionString(winner.UpstreamVersion, winner.Revision))
	} else {
		b.WriteString("selected: (none — no embedded prebuilt recipe matches)\n")
	}
	_, _ = fmt.Fprint(a.Stdout, b.String())
}
