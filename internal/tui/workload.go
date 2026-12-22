package tui

// Workload resolution and serve-catalog construction for the TUI: the
// exact composition the CLI performs (cmd/llmmgr workload.go and
// cmd_serve.go), reusing the same deterministic resolver, verified
// installer and strict no-download serve semantics.

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	llmmanager "github.com/mavericm1/llm-manager"
	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/sdcpp"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/seppia"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/engines/resolver"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

// WorkloadRequest is one shared workload resolution input (run, bench,
// optimize and serve all resolve engines through the same deterministic
// selection — ARCHITECTURE.md §8).
type WorkloadRequest struct {
	// Set is the resolved model file set the workload runs.
	Set store.ModelSet
	// EngineBin, when non-empty, bypasses registry selection: the binary
	// is identified as external and spawned through the default adapter.
	EngineBin string
	// EngineFamily restricts registry selection: "" or "auto" selects
	// among all candidates; any other name restricts strictly.
	EngineFamily string
	// Variant is an optional explicit variant filter.
	Variant string
	// Backend is an optional explicit backend filter.
	Backend string
	// Channel is the registry channel; "" defaults to the session channel.
	Channel string
	// Options is the normalized runtime profile requested by the user.
	Options adapters.RuntimeOptions
	// AllowAcquire authorizes downloading and installing a missing engine.
	// Serve sets it false (the router never downloads).
	AllowAcquire bool
	// PublicModelID is the router-facing model ID.
	PublicModelID string
}

// ResolveWorkload resolves a model set plus engine into a spawn-ready,
// validated workload with the CLI's exact invariants: member resolution,
// deterministic resolver selection (local-first, revocation-filtered),
// optional acquisition, launch-time executable re-verification and the
// pre-spawn capability check.
func (s *Service) ResolveWorkload(ctx context.Context, req WorkloadRequest) (adapters.Workload, error) {
	models, err := s.ModelManager()
	if err != nil {
		return adapters.Workload{}, err
	}
	members, err := models.ResolveMembers(ctx, req.Set)
	if err != nil {
		return adapters.Workload{}, fmt.Errorf("tui: resolve model members: %w", err)
	}

	engineRef, err := s.resolveEngineRef(ctx, req)
	if err != nil {
		return adapters.Workload{}, err
	}

	w := adapters.Workload{
		ID:            workloadID(req.Set, engineRef),
		ModelSet:      req.Set,
		Members:       members,
		Engine:        engineRef,
		Options:       req.Options,
		PublicModelID: req.PublicModelID,
	}
	if err := w.Validate(); err != nil {
		return adapters.Workload{}, fmt.Errorf("tui: invalid workload: %w", err)
	}
	// Pre-spawn capability check: a profile requesting an unsupported
	// feature fails here with an actionable message instead of an opaque
	// engine crash. Warnings are routed to the warn sink.
	adapter, aerr := s.AdapterRegistry().Lookup(w.Engine.Adapter, w.Engine.AdapterVersion)
	if aerr != nil {
		return adapters.Workload{}, fmt.Errorf("tui: %w", aerr)
	}
	hasMMProj := false
	for _, m := range w.Members {
		if m.Role == adapters.RoleMMProj {
			hasMMProj = true
			break
		}
	}
	check := profiles.ValidateForWorkload(w.Engine.Name, w.Options, adapter.Capabilities(w.Engine), w.ModelSet.Metadata, hasMMProj)
	for _, warning := range check.Warnings {
		s.warn("warning: %s", warning)
	}
	if check.Err != nil {
		return adapters.Workload{}, fmt.Errorf("tui: %w", check.Err)
	}
	return w, nil
}

// ExplainWorkload resolves the workload deterministically and returns the
// full resolver explain report (plus the embedded auto-install explanation
// when it applies) WITHOUT starting or installing anything: acquisition is
// disabled and the report is rendered instead of acted on.
func (s *Service) ExplainWorkload(ctx context.Context, req WorkloadRequest) (string, error) {
	decision, err := s.resolveDecision(ctx, req, true)
	if err != nil {
		return "", err
	}
	var b strings.Builder
	b.WriteString(resolver.FormatExplain(decision))
	if len(decision.Rejections) == 0 && decision.Selected == nil {
		b.WriteString(embeddedAutoInstallExplain(ctx, s, decision, req))
	}
	return b.String(), nil
}

// resolveEngineRef produces the engine reference for one workload request:
// the external binary bypass, or the deterministic resolver selection with
// optional installation (the CLI's resolveEngineRef, verbatim invariants).
func (s *Service) resolveEngineRef(ctx context.Context, req WorkloadRequest) (adapters.EngineRef, error) {
	if req.EngineBin != "" {
		return externalEngineRef(req.EngineBin)
	}

	channel := req.Channel
	if channel == "" {
		channel = s.ChannelOrDefault()
	}
	keys, _ := s.TrustedKeys()
	idx, err := s.IndexClient()
	if err != nil {
		return adapters.EngineRef{}, err
	}
	inventory, err := s.Stores().EngineInventory().Read(ctx)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("tui: read engine inventory: %w", err)
	}

	view, err := idx.Candidates(ctx, channel)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("tui: read registry candidates: %w", err)
	}
	if req.AllowAcquire && len(view.Artifacts) == 0 && len(keys) > 0 && len(inventory.Installs) == 0 {
		if _, rerr := idx.Refresh(ctx, channel); rerr == nil {
			if view, err = idx.Candidates(ctx, channel); err != nil {
				return adapters.EngineRef{}, fmt.Errorf("tui: read registry candidates: %w", err)
			}
		}
	}

	host, err := s.prober.Detect(ctx)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("tui: detect hardware: %w", err)
	}
	revoked := make(map[string]bool, len(view.KnownRevokedSHA256))
	for _, d := range view.KnownRevokedSHA256 {
		revoked[d] = true
	}

	family := req.EngineFamily
	if family == "" {
		family = resolver.EngineFamilyAuto
	}

	hwFingerprint := bench.HardwareFingerprint(host)
	profileFingerprint := ""
	if opts, nerr := profiles.NormalizeOptions(req.Options); nerr == nil {
		profileFingerprint = profiles.Fingerprint(opts)
	}
	evidence := s.localBenchmarkEvidence(ctx, req.Set.SetDigest, hwFingerprint)
	communityEvidence := s.communityBenchmarkEvidence(ctx)

	decision, resolveErr := resolver.Resolve(resolver.Request{
		EngineFamily:          family,
		Variant:               req.Variant,
		Backend:               req.Backend,
		Channel:               channel,
		Model:                 req.Set,
		Options:               req.Options,
		Host:                  host,
		Candidates:            view.Artifacts,
		AuthorizesNewInstalls: view.AuthorizesNewInstalls,
		Revoked:               revoked,
		Inventory:             *inventory,
		AllowUpdate:           false,
		HostFingerprint:       hwFingerprint,
		ProfileFingerprint:    profileFingerprint,
		OptimizeGoal:          resolver.OptimizeGoalBalanced,
		LocalBenchmarks:       evidence,
		CommunityBenchmarks:   communityEvidence,
	})
	if decision.Selected == nil {
		// Cold-start AUTO-INSTALL of a matching embedded prebuilt-upstream
		// recipe (prebuilt-first policy): strictly gated exactly like the
		// CLI — acquisition authorized, no registry candidates, no policy
		// rejection.
		if req.AllowAcquire && len(view.Artifacts) == 0 && !embeddedPolicyBlocked(decision) {
			return s.autoInstallEmbeddedPrebuilt(ctx, req, host, decision)
		}
		if resolveErr != nil {
			return adapters.EngineRef{}, resolveErr
		}
		return adapters.EngineRef{}, errors.New("tui: " + (&resolver.NoFitError{Rejections: decision.Rejections, Remedies: decision.Remedies}).Error())
	}
	sel := decision.Selected

	if sel.NeedsInstall {
		if !req.AllowAcquire {
			return adapters.EngineRef{}, fmt.Errorf(
				"tui: engine %s/%s (%s) is not installed; install it from the Engines tab or pass an external engine binary",
				sel.Artifact.Name, sel.Artifact.Variant, sel.Artifact.UpstreamVersion)
		}
		if _, ierr := s.installSelected(ctx, sel, channel); ierr != nil {
			return adapters.EngineRef{}, ierr
		}
	}

	inst, err := s.Installer()
	if err != nil {
		return adapters.EngineRef{}, err
	}
	engineRef, err := inst.ResolveExecutable(ctx, sel.Artifact.SHA256)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("tui: resolve engine executable: %w", err)
	}
	return engineRef, nil
}

// resolveDecision runs the deterministic resolver for one request and
// returns the full Decision (for --explain rendering). It never installs.
func (s *Service) resolveDecision(ctx context.Context, req WorkloadRequest, explain bool) (resolver.Decision, error) {
	channel := req.Channel
	if channel == "" {
		channel = s.ChannelOrDefault()
	}
	idx, err := s.IndexClient()
	if err != nil {
		return resolver.Decision{}, err
	}
	inventory, err := s.Stores().EngineInventory().Read(ctx)
	if err != nil {
		return resolver.Decision{}, fmt.Errorf("tui: read engine inventory: %w", err)
	}
	view, err := idx.Candidates(ctx, channel)
	if err != nil {
		return resolver.Decision{}, fmt.Errorf("tui: read registry candidates: %w", err)
	}
	host, err := s.prober.Detect(ctx)
	if err != nil {
		return resolver.Decision{}, fmt.Errorf("tui: detect hardware: %w", err)
	}
	revoked := make(map[string]bool, len(view.KnownRevokedSHA256))
	for _, d := range view.KnownRevokedSHA256 {
		revoked[d] = true
	}
	family := req.EngineFamily
	if family == "" {
		family = resolver.EngineFamilyAuto
	}
	hwFingerprint := bench.HardwareFingerprint(host)
	profileFingerprint := ""
	if opts, nerr := profiles.NormalizeOptions(req.Options); nerr == nil {
		profileFingerprint = profiles.Fingerprint(opts)
	}
	decision, _ := resolver.Resolve(resolver.Request{
		EngineFamily:          family,
		Variant:               req.Variant,
		Backend:               req.Backend,
		Channel:               channel,
		Model:                 req.Set,
		Options:               req.Options,
		Host:                  host,
		Candidates:            view.Artifacts,
		AuthorizesNewInstalls: view.AuthorizesNewInstalls,
		Revoked:               revoked,
		Inventory:             *inventory,
		AllowUpdate:           false,
		HostFingerprint:       hwFingerprint,
		ProfileFingerprint:    profileFingerprint,
		OptimizeGoal:          resolver.OptimizeGoalBalanced,
		LocalBenchmarks:       s.localBenchmarkEvidence(ctx, req.Set.SetDigest, hwFingerprint),
		CommunityBenchmarks:   s.communityBenchmarkEvidence(ctx),
	})
	return decision, nil
}

// localBenchmarkEvidence loads the cached benchmark records for this model
// set and host as resolver stage-3 evidence (best effort).
func (s *Service) localBenchmarkEvidence(ctx context.Context, modelSetDigest, hwFingerprint string) []resolver.BenchmarkEvidence {
	st := bench.NewStore(s.effPaths())
	records, err := st.List(ctx, bench.QueryFilter{
		ModelSetDigest:      modelSetDigest,
		HardwareFingerprint: hwFingerprint,
	})
	if err != nil {
		s.warn("warning: read benchmark cache: %v", err)
		return nil
	}
	out := make([]resolver.BenchmarkEvidence, 0, len(records))
	for _, rec := range records {
		out = append(out, resolver.BenchmarkEvidence{
			EngineDigest:        rec.Key.EngineDigest,
			ExecutableSHA256:    rec.Key.ExecutableSHA256,
			ModelSetDigest:      rec.Key.ModelSetDigest,
			HardwareFingerprint: rec.Key.HardwareFingerprint,
			ProfileFingerprint:  rec.Key.ProfileFingerprint,
			GenTokensPerSec:     rec.Metrics.GenTokensPerSec,
			PrefillTokensPerSec: rec.Metrics.PrefillTokensPerSec,
			TTFTMs:              rec.Metrics.TTFTMs,
			EndToEndMs:          rec.Metrics.EndToEndMs,
			PeakRSSBytes:        rec.Metrics.PeakRSSBytes,
			MeasuredAt:          rec.MeasuredAt,
		})
	}
	return out
}

// communityBenchmarkEvidence loads the non-expired verified community
// submissions as secondary resolver evidence (best effort).
func (s *Service) communityBenchmarkEvidence(ctx context.Context) []resolver.BenchmarkEvidence {
	cs := bench.NewCommunityStore(s.effPaths())
	subs, err := cs.ListValid(ctx, time.Now())
	if err != nil {
		s.warn("warning: read community benchmark cache: %v", err)
		return nil
	}
	out := make([]resolver.BenchmarkEvidence, 0, len(subs))
	for _, sub := range subs {
		out = append(out, resolver.BenchmarkEvidence{
			EngineDigest:        sub.EngineDigest,
			ExecutableSHA256:    sub.ExecutableSHA256,
			ModelSetDigest:      sub.ModelSetDigest,
			HardwareFingerprint: sub.HardwareFingerprint,
			ProfileFingerprint:  sub.ProfileFingerprint,
			GenTokensPerSec:     sub.Metrics.GenTokensPerSec,
			PrefillTokensPerSec: sub.Metrics.PrefillTokensPerSec,
			TTFTMs:              sub.Metrics.TTFTMs,
			EndToEndMs:          sub.Metrics.EndToEndMs,
			PeakRSSBytes:        sub.Metrics.PeakRSSBytes,
			MeasuredAt:          sub.VerifiedAt,
			SourceLabel:         sub.SourceLabel,
		})
	}
	return out
}

// installSelected installs the resolver-selected artifact (activated).
func (s *Service) installSelected(ctx context.Context, sel *resolver.SelectedCandidate, channel string) (store.EngineInstall, error) {
	inst, err := s.Installer()
	if err != nil {
		return store.EngineInstall{}, err
	}
	install, err := inst.Install(ctx, sel.Artifact, installer.InstallOptions{
		Channel:  channel,
		Activate: true,
	})
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("tui: install engine %s/%s: %w",
			sel.Artifact.Name, sel.Artifact.Variant, err)
	}
	return install, nil
}

// ---------------------------------------------------------------------------
// Embedded prebuilt auto-install (the CLI cold-start path).
// ---------------------------------------------------------------------------

// selectEmbeddedPrebuilt picks the best mode = "prebuilt" recipe from the
// embedded catalog for one workload on one host (the CLI's cold-start
// selection, condensed): compatibility, format support, strict filters and
// the cuda > vulkan > cpu / llama.cpp-preferred ranking.
func (s *Service) selectEmbeddedPrebuilt(entries []installer.RecipeEntry, host hwdetect.Snapshot, req WorkloadRequest) (installer.RecipeEntry, bool) {
	familyIsAuto := req.EngineFamily == "" || req.EngineFamily == resolver.EngineFamilyAuto
	var candidates []installer.RecipeEntry
	for _, entry := range entries {
		if entry.Mode != store.ModePrebuilt {
			continue
		}
		if !familyIsAuto && entry.Name != req.EngineFamily {
			continue
		}
		if req.Variant != "" && entry.Variant != req.Variant {
			continue
		}
		if req.Backend != "" && entry.Compatibility.Backend != req.Backend {
			continue
		}
		if ok, _ := installer.EvaluateRecipeCompatibility(entry, host); !ok {
			continue
		}
		if req.Set.Format != "" && !containsFormat(entry.Compatibility.Formats, req.Set.Format) {
			continue
		}
		if gl := req.Options.GPULayers; gl != nil {
			backend := entry.Compatibility.Backend
			if *gl == 0 && backend != "cpu" {
				continue
			}
			if *gl != 0 && backend != "cuda" && backend != "vulkan" && backend != "metal" {
				continue
			}
		}
		candidates = append(candidates, entry)
	}
	if len(candidates) == 0 {
		return installer.RecipeEntry{}, false
	}
	sort.SliceStable(candidates, func(i, j int) bool {
		a, b := candidates[i], candidates[j]
		ra, rb := embeddedBackendRank(a.Compatibility.Backend), embeddedBackendRank(b.Compatibility.Backend)
		if ra != rb {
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
	return candidates[0], true
}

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

func containsFormat(formats []string, format string) bool {
	for _, f := range formats {
		if f == format {
			return true
		}
	}
	return false
}

// embeddedPolicyBlocked reports whether the decision carries a trust-policy
// rejection (revoked digest / pinned variant) the auto-install must never
// bypass.
func embeddedPolicyBlocked(decision resolver.Decision) bool {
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

// embeddedAutoInstallExplain renders the cold-start auto-install report
// (hardware evidence, rejected recipes, selection) for the explain view.
func embeddedAutoInstallExplain(ctx context.Context, s *Service, decision resolver.Decision, req WorkloadRequest) string {
	var b strings.Builder
	b.WriteString("\nembedded prebuilt auto-install:\n")
	fsys := s.cfg.RecipesFS
	if fsys == nil {
		fsys = llmmanager.EmbeddedRecipes
	}
	root := strings.TrimSpace(s.cfg.RecipesRoot)
	if root == "" {
		root = "recipes"
	}
	entries, err := installer.DiscoverRecipes(fsys, root)
	if err != nil {
		fmt.Fprintf(&b, "  (recipe catalog unavailable: %v)\n", err)
		return b.String()
	}
	host, herr := s.prober.Detect(ctx)
	if herr != nil {
		fmt.Fprintf(&b, "  (hardware probe failed: %v)\n", herr)
		return b.String()
	}
	winner, ok := s.selectEmbeddedPrebuilt(entries, host, req)
	if len(decision.HardwareEvidence) > 0 {
		b.WriteString("hardware evidence:\n")
		for _, line := range decision.HardwareEvidence {
			fmt.Fprintf(&b, "  - %s\n", line)
		}
	}
	if ok {
		fmt.Fprintf(&b, "selected: %s %s\n", winner.Key(), winner.UpstreamVersion)
	} else {
		b.WriteString("selected: (none — no embedded prebuilt recipe matches)\n")
	}
	return b.String()
}

// autoInstallEmbeddedPrebuilt selects, verifies and installs the best
// matching embedded prebuilt-upstream recipe, then resolves the executable
// (the CLI cold-start path through the verified InstallFromPrebuiltRecipeFS).
func (s *Service) autoInstallEmbeddedPrebuilt(ctx context.Context, req WorkloadRequest, host hwdetect.Snapshot, decision resolver.Decision) (adapters.EngineRef, error) {
	fsys := s.cfg.RecipesFS
	if fsys == nil {
		fsys = llmmanager.EmbeddedRecipes
	}
	root := strings.TrimSpace(s.cfg.RecipesRoot)
	if root == "" {
		root = "recipes"
	}
	entries, err := installer.DiscoverRecipes(fsys, root)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("tui: read recipe catalog: %w", err)
	}
	winner, ok := s.selectEmbeddedPrebuilt(entries, host, req)
	if !ok {
		return adapters.EngineRef{}, errors.New("tui: no embedded prebuilt recipe matches this request (see the explain report for the per-recipe reasons)")
	}
	// Keep knownRecipes.json populated (best effort).
	if _, serr := installer.SyncKnownRecipes(ctx, s.Stores(), entries); serr != nil {
		s.warn("warning: knownRecipes.json sync failed: %v", serr)
	}
	inst, err := s.Installer()
	if err != nil {
		return adapters.EngineRef{}, err
	}
	install, err := inst.InstallFromPrebuiltRecipeFS(ctx, fsys, winner, installer.PrebuiltRecipeOptions{
		Activate: true,
	})
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("tui: auto-install %s: %w", winner.Key(), err)
	}
	engineRef, err := inst.ResolveExecutable(ctx, install.Digest)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("tui: resolve auto-installed engine: %w", err)
	}
	return engineRef, nil
}

// ---------------------------------------------------------------------------
// Serve catalog (strict no-download resolution).
// ---------------------------------------------------------------------------

// CatalogEntryStatus is one catalog entry with its live provisioning
// status (computed with AllowAcquire=false — the TUI never downloads for
// the catalog view).
type CatalogEntryStatus struct {
	// Entry is the router catalog entry.
	Entry router.CatalogEntry
	// Model is the underlying downloadableModels.json record.
	Model store.DownloadableModel
}

// BuildServeCatalog resolves every downloadableModels.json entry into a
// router catalog entry with strict no-download resolution: a missing model
// set or engine keeps the entry registered but unprovisioned.
func (s *Service) BuildServeCatalog(ctx context.Context) ([]CatalogEntryStatus, int, error) {
	doc, err := s.Stores().DownloadableModels().Read(ctx)
	if err != nil {
		return nil, 0, fmt.Errorf("tui: read downloadableModels: %w", err)
	}
	ids := make([]string, 0, len(doc.Models))
	for id := range doc.Models {
		ids = append(ids, id)
	}
	sort.Strings(ids)

	models, err := s.ModelManager()
	if err != nil {
		return nil, 0, err
	}

	out := make([]CatalogEntryStatus, 0, len(ids))
	provisioned := 0
	for _, id := range ids {
		m := doc.Models[id]
		if !m.RouterExposed {
			continue
		}
		entry := s.resolveCatalogEntry(ctx, models, m)
		if entry.Provisioned {
			provisioned++
		}
		out = append(out, CatalogEntryStatus{Entry: entry, Model: m})
	}
	return out, provisioned, nil
}

// CatalogModelRef builds the canonical modelstore query for one catalog
// entry (the CLI's catalogModelRef: quant/revision suffix rules preserved).
func CatalogModelRef(m store.DownloadableModel) string {
	ref := m.HFRef
	if strings.HasPrefix(ref, store.RefPrefixSetDigest) {
		return ref
	}
	body, rev := ref, ""
	if i := strings.Index(ref, "@"); i >= 0 {
		body, rev = ref[:i], ref[i:]
	}
	if m.Quant != "" && !refCarriesQuantSuffix(body) {
		body += ":" + m.Quant
	}
	if m.Revision != "" && rev == "" {
		rev = "@" + m.Revision
	}
	return body + rev
}

func refCarriesQuantSuffix(ref string) bool {
	trimmed := strings.TrimPrefix(ref, store.RefPrefixHub)
	trimmed = strings.TrimPrefix(trimmed, store.RefPrefixLocal)
	return strings.Contains(trimmed, ":")
}

// resolveCatalogEntry resolves one catalog entry without ever downloading:
// the model set must already be local and the engine must already be
// installed (the CLI's resolveCatalogEntry, verbatim semantics).
func (s *Service) resolveCatalogEntry(ctx context.Context, models *modelstore.Manager, m store.DownloadableModel) router.CatalogEntry {
	unprovisioned := func(reason string) router.CatalogEntry {
		return router.CatalogEntry{
			PublicID: m.ID,
			// The stub workload only needs an identity: the router never
			// loads unprovisioned entries.
			Workload:       adapters.Workload{ID: "catalog-" + m.ID, PublicModelID: m.ID},
			Provisioned:    false,
			ProvisionError: reason,
		}
	}

	ref := CatalogModelRef(m)
	set, err := models.Lookup(ctx, ref)
	if err != nil {
		if errors.Is(err, modelstore.ErrModelNotFound) {
			hint := "pull this model from the Models tab"
			if strings.HasPrefix(m.HFRef, store.RefPrefixLocal) || strings.HasPrefix(m.HFRef, store.RefPrefixSetDigest) {
				hint = "import the local model set first"
			}
			return unprovisioned(fmt.Sprintf("model %s is not available locally; %s", m.ID, hint))
		}
		return unprovisioned(fmt.Sprintf("model %s: %v", m.ID, err))
	}

	family, variant := parseEnginePolicy(m.EnginePolicy)
	var opts adapters.RuntimeOptions
	if m.RuntimeOptions != nil {
		parsed, perr := profiles.FromMap(m.RuntimeOptions)
		if perr != nil {
			return unprovisioned(fmt.Sprintf("runtime_options for %s: %v", m.ID, perr))
		}
		opts = parsed
	}
	w, err := s.ResolveWorkload(ctx, WorkloadRequest{
		Set:           set,
		EngineFamily:  family,
		Variant:       variant,
		Options:       opts,
		AllowAcquire:  false, // the router never downloads
		PublicModelID: m.ID,
	})
	if err != nil {
		return unprovisioned(fmt.Sprintf("engine for %s: %v", m.ID, err))
	}
	adapter, aerr := s.AdapterRegistry().Lookup(w.Engine.Adapter, w.Engine.AdapterVersion)
	if aerr != nil {
		return unprovisioned(fmt.Sprintf("engine for %s: %v", m.ID, aerr))
	}
	return router.CatalogEntry{
		PublicID:     m.ID,
		Workload:     w,
		Capabilities: adapter.Capabilities(w.Engine),
		Provisioned:  true,
		Adapter:      adapter,
	}
}

// parseEnginePolicy maps a catalog engine_policy onto the resolver's
// (EngineFamily, Variant) filter:
//   - "" or "auto" -> ("auto", "")
//   - "<family>/<variant>" (e.g. "llama.cpp/prebuilt-cuda12") -> ("<family>", "<variant>")
//   - "<family>" (legacy family-only policy) -> ("<family>", "")
func parseEnginePolicy(policy string) (string, string) {
	p := strings.TrimSpace(policy)
	if p == "" || p == "auto" {
		return "auto", ""
	}
	if family, variant, ok := strings.Cut(p, "/"); ok {
		family = strings.TrimSpace(family)
		variant = strings.TrimSpace(variant)
		if family == "" {
			return "auto", variant
		}
		return family, variant
	}
	return p, ""
}

// externalEngineRef validates an --engine-bin path and identifies the
// binary as an external engine (the CLI's externalEngineRef).
func externalEngineRef(bin string) (adapters.EngineRef, error) {
	if !filepath.IsAbs(bin) {
		return adapters.EngineRef{}, fmt.Errorf("tui: engine binary %q must be an absolute path", bin)
	}
	st, err := os.Stat(bin)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("tui: engine binary %q: %w", bin, err)
	}
	if !st.Mode().IsRegular() {
		return adapters.EngineRef{}, fmt.Errorf("tui: engine binary %q is not a regular file", bin)
	}
	if st.Mode().Perm()&0111 == 0 {
		return adapters.EngineRef{}, fmt.Errorf("tui: engine binary %q is not executable", bin)
	}
	digest, err := hashFile(bin)
	if err != nil {
		return adapters.EngineRef{}, err
	}
	return adapters.EngineRef{
		Digest:           digest,
		ExecutableSHA256: digest,
		ExecutablePath:   bin,
		Name:             "external",
		Version:          "external",
		Adapter:          externalAdapterName(bin),
		AdapterVersion:   1,
		Linkage:          adapters.LinkageExternal,
		Origin:           adapters.OriginExternal,
	}, nil
}

// externalAdapterName maps an external engine binary onto the adapter
// that can drive it (the CLI's externalAdapterName): the binary name is
// the only signal available without a registry artifact.
// stable-diffusion.cpp's sd-server gets its own adapter; every other
// binary keeps the v1 default llama-server adapter.
func externalAdapterName(bin string) string {
	base := filepath.Base(bin)
	if strings.EqualFold(base, sdcpp.AdapterName) {
		return sdcpp.AdapterName
	}
	if strings.EqualFold(base, seppia.AdapterName) {
		return seppia.AdapterName
	}
	return "llama-server"
}

// hashFile returns the SHA-256 of the file content as 64-char lowercase hex.
func hashFile(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("tui: open %s: %w", path, err)
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", fmt.Errorf("tui: hash %s: %w", path, err)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// workloadID derives the deterministic workload instance identity.
func workloadID(set store.ModelSet, engine adapters.EngineRef) string {
	setPart := ShortDigest(set.SetDigest)
	enginePart := ShortDigest(engine.Digest)
	if setPart == "" {
		setPart = "model"
	}
	if enginePart == "" {
		enginePart = "engine"
	}
	return setPart + "-" + enginePart
}

// ShortDigest renders the first 12 hex characters of a digest.
func ShortDigest(d string) string {
	if len(d) <= 12 {
		return d
	}
	return d[:12]
}
