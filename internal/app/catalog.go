package app

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/resolver"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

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
	models, err := s.ModelManager()
	if err != nil {
		return nil, 0, err
	}
	return s.withBatch().buildServeCatalog(ctx, models)
}

// PreparedCatalog is the initial snapshot and the resolver for its cold
// entries. The resolver runs serially, with the same pinned external
// configuration and inventory snapshot as the initial pass.
type PreparedCatalog struct {
	Entries     []router.CatalogEntry
	Provisioned int
	Resolve     func(context.Context, string) router.CatalogEntry
}

// PinCatalogAdapters binds each external workload to its immutable engine
// definition so requests in flight keep using the same adapter on reload.
func PinCatalogAdapters(sup *supervisor.Supervisor, entries []router.CatalogEntry) map[string]struct{} {
	var keep map[string]struct{}
	if sup == nil {
		return nil
	}
	for i := range entries {
		e := &entries[i]
		engine := e.Workload.Engine
		if !e.Provisioned || e.Adapter == nil || engine.Digest == "" || !external.IsExternalAdapter(engine.Adapter) {
			continue
		}
		if keep == nil {
			keep = make(map[string]struct{})
		}
		keep[engine.Digest] = struct{}{}
		sup.RegisterDigestAdapter(engine.Digest, e.Adapter)
	}
	return keep
}

// Reload installs the candidate registry and digest pins only after the
// router accepts every entry. A rejected catalog leaves both untouched.
func (p *PreparedCatalog) Reload(rt *router.Router, sup *supervisor.Supervisor, ext config.ExternalEnginesConfig) error {
	if sup == nil {
		return rt.ReloadCatalog(p.Entries...)
	}
	reg := AdapterRegistryWithExternal(ext)
	var keep map[string]struct{}
	if err := rt.ReloadCatalogWithSetup(p.Entries, func() {
		keep = PinCatalogAdapters(sup, p.Entries)
		sup.UpdateRegistry(reg)
	}); err != nil {
		return err
	}
	sup.PruneDigestAdapters(keep)
	return nil
}

// PrepareServeCatalog leaves only expensive, uncached imports pending.
// Offline catalog checks and direct launches continue to verify synchronously.
func (s *Service) PrepareServeCatalog(ctx context.Context) (*PreparedCatalog, error) {
	models, err := s.ModelManager()
	if err != nil {
		return nil, err
	}
	// A reload after fixing the driver or PATH should retry a failed
	// vulkaninfo immediately. The batch still probes at most once.
	if s.Prober != nil {
		s.Prober.InvalidateFailedVulkan()
	}
	batched := s.withBatch()
	batched.batch.cacheOnly = true
	batched.batch.retryHardware = true
	rows, provisioned, err := batched.buildServeCatalog(ctx, models)
	if err != nil {
		return nil, err
	}
	batched.batch.cacheOnly = false
	prepared := &PreparedCatalog{Entries: make([]router.CatalogEntry, len(rows)), Provisioned: provisioned}
	pending := make(map[string]store.DownloadableModel)
	for i, row := range rows {
		prepared.Entries[i] = row.Entry
		if row.Entry.Verifying {
			pending[row.Model.ID] = row.Model
		}
	}
	if len(pending) != 0 {
		prepared.Resolve = func(ctx context.Context, id string) router.CatalogEntry {
			return batched.ResolveCatalogEntry(ctx, models, pending[id])
		}
	}
	return prepared, nil
}

func (batched *Service) buildServeCatalog(ctx context.Context, models *modelstore.Manager) ([]CatalogEntryStatus, int, error) {
	doc, err := batched.Stores().DownloadableModels().Read(ctx)
	if err != nil {
		return nil, 0, fmt.Errorf("llmmgr: read downloadableModels: %w", err)
	}
	ids := make([]string, 0, len(doc.Models))
	for id := range doc.Models {
		ids = append(ids, id)
	}
	sort.Strings(ids)

	out := make([]CatalogEntryStatus, 0, len(ids))
	provisioned := 0
	for _, id := range ids {
		m := doc.Models[id]
		if !m.RouterExposed {
			continue
		}
		entry := batched.ResolveCatalogEntry(ctx, models, m)
		// Cancellation during verification is a failed catalog build, not a
		// missing model. Never publish a partially resolved batch on reload.
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		if entry.Provisioned {
			provisioned++
		}
		out = append(out, CatalogEntryStatus{Entry: entry, Model: m})
	}
	return out, provisioned, nil
}

// ResolveCatalogBatch resolves every catalog model in items using one shared
// batch cache (reading stores, benchmarks, hardware snapshot and verifying
// each distinct installed engine binary once instead of N times).
func (s *Service) ResolveCatalogBatch(ctx context.Context, models *modelstore.Manager, items []store.DownloadableModel) []router.CatalogEntry {
	batched := s.withBatch()
	out := make([]router.CatalogEntry, len(items))
	for i, m := range items {
		out[i] = batched.ResolveCatalogEntry(ctx, models, m)
	}
	return out
}

// CatalogModelRef builds the canonical modelstore query for one catalog
// entry. A "sha256:<64-hex>" set-digest ref passes through verbatim (a
// digest never carries quant or revision suffixes). For "hf:" and "local:"
// refs the quant and revision suffixes are appended ONLY when the recorded
// ref does not already carry them, so a ref like "hf:org/repo:f32" with
// Quant "f32" never degenerates into a double ":f32:f32" (which would miss
// the local set), and a pinned "hf:org/repo@rev" is not overwritten with
// another revision.
func CatalogModelRef(m store.DownloadableModel) string {
	ref := m.HFRef
	if strings.HasPrefix(ref, store.RefPrefixSetDigest) {
		return ref
	}
	// Split off any "@<rev>" suffix: the quant suffix (if present) lives
	// between the "<prefix><org>/<repo>" body and the revision.
	body, rev := ref, ""
	if i := strings.Index(ref, "@"); i >= 0 {
		body, rev = ref[:i], ref[i:]
	}
	// The quant suffix is present exactly when a ":" follows the
	// "hf:"/"local:" prefix in the ref body.
	if m.Quant != "" && !RefCarriesQuantSuffix(body) {
		body += ":" + m.Quant
	}
	if m.Revision != "" && rev == "" {
		rev = "@" + m.Revision
	}
	return body + rev
}

// RefCarriesQuantSuffix reports whether a catalog ref (with any "@<rev>"
// already split off) carries a ":<quant>" suffix beyond its "hf:" or
// "local:" prefix.
func RefCarriesQuantSuffix(ref string) bool {
	trimmed := strings.TrimPrefix(ref, store.RefPrefixHub)
	trimmed = strings.TrimPrefix(trimmed, store.RefPrefixLocal)
	return strings.Contains(trimmed, ":")
}

// A refresh sees a single inventory snapshot, including a consistent read
// error if the inventory cannot be loaded. A new batch always reads afresh.
func (a *Service) lookupCatalogModel(ctx context.Context, models *modelstore.Manager, ref string) (store.ModelSet, error) {
	if err := ctx.Err(); err != nil {
		return store.ModelSet{}, err
	}
	b := a.batch
	if b == nil {
		return models.Lookup(ctx, ref)
	}
	if b.models == nil && b.modelsErr == nil {
		b.models, b.modelsErr = models.Stores().ModelInventory().Read(ctx)
	}
	if b.modelsErr != nil {
		return store.ModelSet{}, fmt.Errorf("modelstore: lookup %q: %w", ref, b.modelsErr)
	}
	return modelstore.LookupInDoc(*b.models, ref)
}

// ResolveCatalogEntry resolves one catalog entry without ever downloading:
// the model set must already be local and the engine must already be
// installed.
func (a *Service) ResolveCatalogEntry(ctx context.Context, models *modelstore.Manager, m store.DownloadableModel) router.CatalogEntry {
	ref := CatalogModelRef(m)
	set, err := a.lookupCatalogModel(ctx, models, ref)
	if err != nil {
		return catalogLookupError(m, ref, err)
	}
	return a.resolveCatalogSet(ctx, models, m, set)
}

func unprovisionedCatalogEntry(id, reason string) router.CatalogEntry {
	return router.CatalogEntry{
		PublicID: id,
		// The stub workload only needs an identity: the router never
		// loads unprovisioned entries. No adapter is attached (the
		// entry has no resolved engine to translate for).
		Workload:       adapters.Workload{ID: "catalog-" + id, PublicModelID: id},
		Provisioned:    false,
		ProvisionError: reason,
	}
}

func catalogLookupError(m store.DownloadableModel, ref string, err error) router.CatalogEntry {
	if errors.Is(err, modelstore.ErrModelNotFound) {
		// Local imports are never "pulled": point at 'llmmgr import'
		// for local:/sha256: entries instead of the Hub pull flow.
		hint := fmt.Sprintf("run 'llmmgr pull %s'", ref)
		if strings.HasPrefix(m.HFRef, store.RefPrefixLocal) || strings.HasPrefix(m.HFRef, store.RefPrefixSetDigest) {
			hint = "run 'llmmgr import <path>' to provision this local model set"
		}
		return unprovisionedCatalogEntry(m.ID, fmt.Sprintf("model %s is not available locally; %s", m.ID, hint))
	}
	return unprovisionedCatalogEntry(m.ID, fmt.Sprintf("model %s: %v", m.ID, err))
}

// resolveCatalogSet runs the same provisioning checks for a standalone
// lookup or a model found in a catalog preview snapshot.
func (a *Service) resolveCatalogSet(ctx context.Context, models *modelstore.Manager, m store.DownloadableModel, set store.ModelSet) router.CatalogEntry {
	// Once inventory lookup succeeds, every local failure still identifies
	// the requested weights. Only a matching peer may serve the same ID.
	failed := unprovisionedCatalogEntry(m.ID, "")
	failed.Workload.ModelSet = set
	family, variant := ParseEnginePolicy(m.EnginePolicy)
	// Persisted runtime profile (2A): downloadableModels.json carries the
	// normalized options (plus the fingerprint metadata key). A malformed
	// record keeps the entry registered but unprovisioned with an
	// actionable reason — serve never crashes on one bad entry.
	var opts adapters.RuntimeOptions
	if m.RuntimeOptions != nil {
		parsed, perr := profiles.FromMap(m.RuntimeOptions)
		if perr != nil {
			failed.ProvisionError = fmt.Sprintf("runtime_options for %s: %v", m.ID, perr)
			return failed
		}
		opts = parsed
	}
	var headers previewHeaders
	if a.batch != nil {
		headers = a.batch.headers
	} else {
		headers = make(previewHeaders)
	}
	w, err := a.resolveWorkload(ctx, Request{
		Set:           set,
		EngineFamily:  family,
		Variant:       variant,
		Options:       opts,
		AllowAcquire:  false, // the router never downloads
		PublicModelID: m.ID,
	}, models, headers.read)
	if err != nil {
		if errors.Is(err, modelstore.ErrVerificationPending) || errors.Is(err, modelstore.ErrSymlinkTargetChanged) {
			failed.Verifying = errors.Is(err, modelstore.ErrVerificationPending)
			if !failed.Verifying {
				failed.ProvisionError = fmt.Sprintf("import verification for %s: %v", m.ID, err)
			}
			return failed
		}
		// For explicit policies, explain the selected engine's rejection
		// instead of listing unrelated variants rejected by the filter.
		var mismatch *adapters.ModelMismatchError
		if errors.As(err, &mismatch) {
			failed.ProvisionError = fmt.Sprintf("engine for %s: %s", m.ID, mismatch.Reason)
			failed.ModelMismatch = true
			return failed
		}
		var noFit *resolver.NoFitError
		if family != "" && family != resolver.EngineFamilyAuto && errors.As(err, &noFit) {
			var match *resolver.Rejection
			for i := range noFit.Rejections {
				r := &noFit.Rejections[i]
				if r.Name != family || (variant != "" && r.Variant != variant) {
					continue
				}
				// A family-only policy can span variants with different
				// constraints. Only summarize when the verdict is shared.
				if match != nil && match.Reason != r.Reason {
					match = nil
					break
				}
				match = r
			}
			if match != nil {
				failed.ProvisionError = fmt.Sprintf("engine for %s: %s · %s", m.ID, match.Stage, match.Reason)
				failed.ModelMismatch = match.ModelMismatch
				return failed
			}
		}
		failed.ProvisionError = fmt.Sprintf("engine for %s: %v", m.ID, err)
		return failed
	}
	// Dynamic multi-engine adapter lookup: the entry is driven by the
	// adapter the RESOLVED engine declares (llama-server, ik-llama-server
	// or mistralrs — ARCHITECTURE.md §7: adapters resolve by
	// (name, version)), never a hardcoded one, so every engine family in
	// the catalog gets its real adapter and Capabilities(engine).
	adapter, aerr := a.LookupAdapter(w)
	if aerr != nil {
		failed.ProvisionError = fmt.Sprintf("engine for %s: %v", m.ID, aerr)
		return failed
	}
	entry := router.CatalogEntry{
		PublicID:      m.ID,
		Workload:      w,
		Capabilities:  adapter.Capabilities(w.Engine),
		NativeAPIs:    nativeAPIs(adapter, w),
		EmbeddingMode: embeddingMode(w),
		Provisioned:   true,
		Adapter:       adapter,
	}
	if extAdapter, ok := adapter.(*external.Adapter); ok {
		sched := ExternalSchedulingPolicy(extAdapter, w)
		entry.MemoryEstimate = sched.MemoryEstimate
		entry.ExclusiveGPU = sched.ExclusiveGPU
		entry.ExclusiveAll = sched.ExclusiveAll
		entry.DisableTensorSplit = sched.DisableTensorSplit
		entry.AllowedGPUs = sched.AllowedGPUs
		entry.HostOverheadBytes = sched.HostOverheadBytes
		entry.EmbeddingMode = embeddingMode(w) || extAdapter.EmbeddingsOnly()
	}
	resolveAdditionalAPIs(&entry, headers.read)
	return entry
}

// ParseEnginePolicy maps a catalog engine_policy onto the resolver's
// (EngineFamily, Variant) filter:
//   - "" or "auto" -> ("auto", "")
//   - "external:<name>" -> ("external:<name>", "")
//   - "<family>/<variant>" (e.g. "llama.cpp/prebuilt-cuda12") -> ("<family>", "<variant>")
//   - "<family>" (legacy family-only policy) -> ("<family>", "")
func ParseEnginePolicy(policy string) (string, string) {
	p := strings.TrimSpace(policy)
	if p == "" || p == "auto" {
		return "auto", ""
	}
	if config.IsExternalEnginePolicy(p) {
		return p, ""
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
