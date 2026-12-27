// Package app coordinates workload selection and provisioning for the CLI and TUI.
package app

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/download"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/llama"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/sdcpp"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/seppia"
	"github.com/mavericm1/llm-manager/internal/engines/index"
	"github.com/mavericm1/llm-manager/internal/engines/installer"
	"github.com/mavericm1/llm-manager/internal/engines/resolver"
	"github.com/mavericm1/llm-manager/internal/gguf"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/router"
	"github.com/mavericm1/llm-manager/internal/store"
)

// Backend supplies session-specific clients and effective local state.
type Backend interface {
	ModelManager() (*modelstore.Manager, error)
	Stores() *store.Manager
	IndexClient() (*index.Client, error)
	TrustedKeys() ([]index.PublicKey, error)
	ChannelOrDefault() string
	AdapterRegistry() *adapters.Registry
	Installer() (*installer.Installer, error)
}

// Service shares resolution policy while leaving presentation to each client.
type Service struct {
	Backend
	Paths                      config.Paths
	Prober                     *hwdetect.Prober
	RecipesFS                  fs.FS
	RecipesRoot                string
	DisableEmbeddedAutoInstall bool
	Stdout                     io.Writer
	Warn                       func(string, ...any)
	ProfileWarning             func(string)
	Progress                   func(string) func(download.ProgressEvent)

	// ExternalEnginesConfig, when non-nil, pins this Service (and any derived
	// resolveBatch) to a single pre-validated external-engines.toml snapshot so
	// catalog construction and reloads never re-read external-engines.toml from
	// disk mid-operation.
	ExternalEnginesConfig *config.ExternalEnginesConfig

	// batch, when non-nil, holds read-once state scoped strictly to a single
	// BuildServeCatalog / ResolveCatalogBatch call so N catalog models do not
	// re-read the stores or re-hash the same engine binary N times.
	batch *resolveBatch

	extMu            sync.RWMutex
	externalAdapters map[string]*external.Adapter
}

type cachedExec struct {
	ref adapters.EngineRef
	err error
}

type cachedExternal struct {
	ref     adapters.EngineRef
	adapter *external.Adapter
	err     error
}

type resolveBatch struct {
	// The initial router pass must never wait on a cold imported file.
	cacheOnly         bool
	forceHardware     bool // explicit catalog refresh bypasses the shared prober TTL
	retryHardware     bool // retry inconclusive GPU probes on catalog reload
	models            *store.ModelInventoryDoc
	modelsErr         error
	headers           previewHeaders
	inventory         *store.EngineInventoryDoc
	views             map[string]selectionView
	host              *hwdetect.Snapshot
	hwFingerprint     string
	localBenchLoaded  bool
	localBenchByModel map[string][]resolver.BenchmarkEvidence
	communityLoaded   bool
	communityBench    []resolver.BenchmarkEvidence
	execByDigest      map[string]cachedExec
	previewRuntime    map[string][]previewFile // only display scans watch managed Python inputs
	adapterReg        *adapters.Registry
	externalLoaded    bool
	externalCfg       config.ExternalEnginesConfig
	externalErr       error
	externalResolved  map[string]cachedExternal
	externalAdapters  map[string]*external.Adapter
}

func (a *Service) withBatch() *Service {
	return &Service{
		Backend:                    a.Backend,
		Paths:                      a.Paths,
		Prober:                     a.Prober,
		RecipesFS:                  a.RecipesFS,
		RecipesRoot:                a.RecipesRoot,
		DisableEmbeddedAutoInstall: a.DisableEmbeddedAutoInstall,
		Stdout:                     a.Stdout,
		Warn:                       a.Warn,
		ProfileWarning:             a.ProfileWarning,
		Progress:                   a.Progress,
		ExternalEnginesConfig:      a.ExternalEnginesConfig,
		batch: &resolveBatch{
			headers:          make(previewHeaders),
			views:            map[string]selectionView{},
			execByDigest:     map[string]cachedExec{},
			externalResolved: map[string]cachedExternal{},
			externalAdapters: map[string]*external.Adapter{},
		},
	}
}

func (a *Service) rememberExternalAdapter(ref adapters.EngineRef, adapter *external.Adapter) {
	if adapter == nil {
		return
	}
	if a.batch != nil {
		if a.batch.externalAdapters == nil {
			a.batch.externalAdapters = map[string]*external.Adapter{}
		}
		if ref.Digest != "" {
			a.batch.externalAdapters[ref.Digest] = adapter
		}
		a.batch.externalAdapters[ref.Adapter] = adapter
		return
	}
	a.extMu.Lock()
	defer a.extMu.Unlock()
	if a.externalAdapters == nil {
		a.externalAdapters = map[string]*external.Adapter{}
	}
	if ref.Digest != "" {
		a.externalAdapters[ref.Digest] = adapter
	}
	a.externalAdapters[ref.Adapter] = adapter
}

// LookupAdapter resolves the adapter for a workload, checking any immutable
// external adapter resolved by this Service before falling back to the
// configured adapter registry.
func (a *Service) LookupAdapter(w adapters.Workload) (adapters.Adapter, error) {
	if external.IsExternalAdapter(w.Engine.Adapter) {
		if a.batch != nil && a.batch.externalAdapters != nil {
			if w.Engine.Digest != "" {
				if ext, ok := a.batch.externalAdapters[w.Engine.Digest]; ok {
					return ext, nil
				}
			}
			if ext, ok := a.batch.externalAdapters[w.Engine.Adapter]; ok {
				return ext, nil
			}
		}
		a.extMu.RLock()
		if a.externalAdapters != nil {
			if w.Engine.Digest != "" {
				if ext, ok := a.externalAdapters[w.Engine.Digest]; ok {
					a.extMu.RUnlock()
					return ext, nil
				}
			}
			if ext, ok := a.externalAdapters[w.Engine.Adapter]; ok {
				a.extMu.RUnlock()
				return ext, nil
			}
		}
		a.extMu.RUnlock()
	}
	return a.adapterRegistry().Lookup(w.Engine.Adapter, w.Engine.AdapterVersion)
}

func (a *Service) adapterRegistry() *adapters.Registry {
	if a.batch != nil {
		if a.batch.adapterReg == nil {
			a.batch.adapterReg = a.AdapterRegistry()
		}
		return a.batch.adapterReg
	}
	return a.AdapterRegistry()
}

// Request is one shared workload resolution input (run and serve
// share it; ARCHITECTURE.md §2: run and serve resolve engines through the
// same deterministic selection).
type Request struct {
	// Set is the resolved model file set the workload runs.
	Set store.ModelSet
	// EngineBin, when non-empty, bypasses registry selection entirely:
	// the binary is identified as external and spawned through the
	// default adapter (llama-server in v1). It must be an absolute path
	// to an executable regular file.
	EngineBin string
	// EngineFamily restricts registry selection: "" or "auto" selects
	// among all candidates; any other name restricts strictly to that
	// family (a user override never silently falls back).
	EngineFamily string
	// Variant is an optional explicit variant filter.
	Variant string
	// Backend is an optional explicit backend filter (including the "hip" alias for "rocm").
	Backend string
	// Channel is the registry channel; "" defaults to stable.
	Channel string
	// Options is the normalized runtime profile requested by the user.
	Options adapters.RuntimeOptions
	// Explain prints the deterministic resolver report (ARCHITECTURE.md
	// §8) to stdout before acting on the decision.
	Explain bool
	// AllowAcquire authorizes downloading and installing a missing
	// engine. run sets it true; serve sets it false (the router never
	// downloads: unprovisioned entries answer 503).
	AllowAcquire bool
	// PublicModelID is the router-facing model ID for serve catalog
	// entries and run workloads (--alias / derived from the query).
	PublicModelID string
}

// CheckLaunchModel closes the gap between resolving a catalog entry and
// starting its engine, which can happen hours later or after eviction.
// Reuse the normal file identity cache and check the original model set
// even if an alias now points elsewhere.
func (s *Service) CheckLaunchModel(ctx context.Context, w adapters.Workload) error {
	if w.ModelSet.Origin != store.OriginImportSymlink {
		return nil
	}
	models, err := s.ModelManager()
	if err == nil {
		_, err = models.ResolveMembers(ctx, w.ModelSet)
	}
	if err == nil {
		return nil
	}
	if canceled := ctx.Err(); canceled != nil {
		return canceled
	}
	if s.Warn != nil {
		id := w.PublicModelID
		if id == "" {
			id = w.ID
		}
		s.Warn("linked model %q failed verification before launch. Check the original files with llmmgr verify.", id)
	}
	return fmt.Errorf("%w: %w", router.ErrModelVerification, err)
}

// ResolveWorkload resolves a model set plus engine into a spawn-ready,
// validated workload (ARCHITECTURE.md §7/§8):
//
//   - --engine-bin: the binary is identified as external (Origin
//     "external", Linkage "external") and spawned through the default
//     llama-server adapter; the registry is never consulted.
//   - otherwise the deterministic resolver selects among the trusted
//     (revocation-filtered) channel candidates; with AllowAcquire the
//     winning candidate is installed when missing, and the executable is
//     resolved through installer.ResolveExecutable so the archive digest
//     and known revocations are re-enforced at launch time.
func (a *Service) ResolveWorkload(ctx context.Context, req Request) (adapters.Workload, error) {
	return a.resolveWorkload(ctx, req, nil, gguf.ParseFile)
}

// Catalog resolution already has a model manager and a per-batch header
// reader. Keep direct launches independent of both caches.
func (a *Service) resolveWorkload(ctx context.Context, req Request, models *modelstore.Manager, read readGGUF) (adapters.Workload, error) {
	if strings.TrimSpace(req.EngineBin) != "" && config.IsExternalEnginePolicy(req.EngineFamily) {
		return adapters.Workload{}, fmt.Errorf("llmmgr: cannot combine --engine %s with --engine-bin", strings.TrimSpace(req.EngineFamily))
	}
	if err := rejectInternalExternalDirectives(req.Options.ExtraArgs); err != nil {
		return adapters.Workload{}, fmt.Errorf("llmmgr: %w", err)
	}
	if models == nil {
		var err error
		models, err = a.ModelManager()
		if err != nil {
			return adapters.Workload{}, err
		}
	}
	resolve := models.ResolveMembers
	if a.batch != nil && a.batch.cacheOnly {
		resolve = models.ResolveCachedMembers
	}
	members, err := resolve(ctx, req.Set)
	if err != nil {
		return adapters.Workload{}, fmt.Errorf("llmmgr: resolve model members: %w", err)
	}

	engineRef, err := a.resolveEngineRef(ctx, req)
	if err != nil {
		return adapters.Workload{}, err
	}

	opts := req.Options
	if external.IsExternalAdapter(engineRef.Adapter) {
		if adapter, lerr := a.LookupAdapter(adapters.Workload{Engine: engineRef}); lerr == nil {
			if extAdapter, ok := adapter.(*external.Adapter); ok {
				opts = EffectiveExternalOptions(extAdapter.ExternalConfig().Defaults, opts)
			}
		}
	}

	w := adapters.Workload{
		ID:            WorkloadID(req.Set, engineRef),
		ModelSet:      req.Set,
		Members:       members,
		Engine:        engineRef,
		Options:       opts,
		PublicModelID: req.PublicModelID,
	}
	if err := w.Validate(); err != nil {
		return adapters.Workload{}, fmt.Errorf("llmmgr: invalid workload: %w", err)
	}
	// Pre-spawn capability check (ARCHITECTURE.md §7: "Reject unsupported
	// requested features before spawn"): run and serve share it, so a
	// profile that requests an unsupported feature fails here with an
	// actionable message instead of an opaque engine crash.
	if err := a.validateWorkloadCapabilities(w, read); err != nil {
		return adapters.Workload{}, err
	}
	return w, nil
}

// rejectInternalExternalDirectives rejects any user-supplied ExtraArgs
// attempting to spoof internal --llmmgr-external-* placement directives.
func rejectInternalExternalDirectives(extraArgs []string) error {
	for _, arg := range extraArgs {
		if strings.HasPrefix(arg, "--llmmgr-external") {
			return external.ValidateUserExtraArgs(extraArgs)
		}
	}
	return nil
}

// validateWorkloadCapabilities runs the 2A capability check for one
// validated workload against its engine adapter's capabilities and the
// model metadata, failing the resolution on a fatal mismatch and printing
// non-blocking warnings (e.g. context size above the trained length).
func (a *Service) validateWorkloadCapabilities(w adapters.Workload, read readGGUF) error {
	if err := rejectInternalExternalDirectives(w.Options.ExtraArgs); err != nil {
		return fmt.Errorf("llmmgr: %w", err)
	}
	adapter, err := a.LookupAdapter(w)
	if err != nil {
		return fmt.Errorf("llmmgr: %w", err)
	}
	caps := adapter.Capabilities(w.Engine)
	// Older installed engines may lack the recipe's format metadata.
	if err := caps.CheckModel(w.Engine.Name, w.ModelSet.Format, w.ModelSet.Metadata.Architecture); err != nil {
		return fmt.Errorf("llmmgr: %w", err)
	}
	if err := checkEmbeddedMTP(w, read); err != nil {
		return fmt.Errorf("llmmgr: %w", err)
	}
	hasMMProj := false
	for _, m := range w.Members {
		if m.Role == adapters.RoleMMProj {
			hasMMProj = true
			break
		}
	}
	check := profiles.ValidateForWorkload(w.Engine.Name, w.Options, caps, w.ModelSet.Metadata, hasMMProj)
	for _, warning := range check.Warnings {
		if a.ProfileWarning != nil {
			a.ProfileWarning(warning)
		}
	}
	if check.Err != nil {
		return fmt.Errorf("llmmgr: %w", check.Err)
	}
	// Validate external workloads statically before scheduler placement so
	// unrepresentable runtime options, missing placeholders, format conflicts,
	// and disallowed user extra_args fail cleanly while scheduler-assigned
	// ${MAIN_GPU}/${TENSOR_SPLIT} templates succeed and reach the router.
	if extAdapter, ok := adapter.(*external.Adapter); ok {
		if err := extAdapter.ValidateWorkloadStatic(w); err != nil {
			return fmt.Errorf("llmmgr: %w", err)
		}
	}
	return nil
}

// An explicit embedded MTP request can abort llama.cpp before readiness
// when the export kept the prediction metadata but omitted the block.
func checkEmbeddedMTP(w adapters.Workload, read readGGUF) error {
	if w.Engine.Name != "llama.cpp" || w.Engine.Adapter != llama.AdapterName ||
		w.ModelSet.Format != "gguf" || w.ModelSet.Metadata.Architecture != "qwen4exp" {
		return nil
	}
	mode, draft, _ := profiles.SplitSpecArgs(w.Options.ExtraArgs)
	if mode != "draft-mtp" || draft != "" {
		return nil
	}
	for _, member := range w.Members {
		if member.Role != adapters.RoleWeights {
			continue
		}
		info, err := read(member.AbsPath)
		if err != nil {
			return fmt.Errorf("check embedded MTP: %w", err)
		}
		if info.MissingMTPBlock {
			return &adapters.ModelMismatchError{Reason: "This Qwen4 GGUF declares an embedded MTP block but contains no tensors for it. Use --spec-type none or choose weights with embedded MTP."}
		}
	}
	return nil
}

// resolveEngineRef produces the engine reference for one workload request:
// the external binary bypass, an explicitly selected external:<name> server,
// or the deterministic resolver selection with optional installation.
func (a *Service) resolveEngineRef(ctx context.Context, req Request) (adapters.EngineRef, error) {
	if strings.TrimSpace(req.EngineBin) != "" && config.IsExternalEnginePolicy(req.EngineFamily) {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: cannot combine --engine %s with --engine-bin", strings.TrimSpace(req.EngineFamily))
	}
	if req.EngineBin != "" {
		return ExternalEngineRef(req.EngineBin)
	}
	if extName, ok := config.ParseExternalEnginePolicy(req.EngineFamily); ok {
		if strings.TrimSpace(req.Variant) != "" {
			return adapters.EngineRef{}, fmt.Errorf("llmmgr: external engine %q does not support --variant %q", extName, req.Variant)
		}
		engineRef, _, err := a.ResolveExternalEngine(ctx, extName)
		if err != nil {
			return adapters.EngineRef{}, err
		}
		if strings.TrimSpace(req.Backend) != "" {
			wantBackend := resolver.NormalizeBackend(req.Backend)
			if wantBackend != engineRef.Backend {
				return adapters.EngineRef{}, fmt.Errorf("llmmgr: external engine %q uses backend %q, which conflicts with requested backend %q",
					extName, engineRef.Backend, req.Backend)
			}
		}
		if req.Explain && a.Stdout != nil {
			expl, _ := a.ExplainExternalWorkload(ctx, extName, req.Set, req.Options, req.PublicModelID)
			if expl.EngineName != "" {
				_, _ = fmt.Fprintln(a.Stdout, expl.FormatText())
			}
		}
		return engineRef, nil
	}

	plan, err := a.selectEngine(ctx, req, !req.AllowAcquire && req.Variant == "")
	if err != nil {
		return adapters.EngineRef{}, err
	}
	decision, channel := plan.decision, plan.channel
	if req.Explain {
		_, _ = fmt.Fprintln(a.Stdout, resolver.FormatExplain(decision))
	}
	if decision.Selected == nil {
		if req.AllowAcquire && plan.embedded {
			return a.autoInstallEmbeddedPrebuilt(ctx, req, plan.host, decision)
		}
		if plan.resolveErr != nil {
			return adapters.EngineRef{}, plan.resolveErr
		}
		return adapters.EngineRef{}, errors.New("llmmgr: " + (&resolver.NoFitError{Rejections: decision.Rejections, Remedies: decision.Remedies}).Error())
	}
	sel := decision.Selected

	if sel.NeedsInstall {
		if !req.AllowAcquire {
			return adapters.EngineRef{}, fmt.Errorf(
				"llmmgr: engine %s/%s (%s) is not installed; install it with 'llmmgr engine install %s/%s --channel %s' or pass --engine-bin",
				sel.Artifact.Name, sel.Artifact.Variant, sel.Artifact.UpstreamVersion,
				sel.Artifact.Name, sel.Artifact.Variant, channel)
		}
		if _, ierr := a.installSelected(ctx, sel, channel); ierr != nil {
			return adapters.EngineRef{}, ierr
		}
	}

	// ResolveExecutable re-verifies the on-disk install against the
	// signed digest and rejects known revocations at launch time
	// (ARCHITECTURE.md §6 step 3: revocations apply even to installed
	// and pinned engines). Within a single catalog resolution batch, each
	// distinct installed digest is verified once instead of re-hashing the
	// engine binary for every catalog entry.
	if a.batch != nil {
		if cached, ok := a.batch.execByDigest[sel.Artifact.SHA256]; ok {
			if cached.err != nil {
				return adapters.EngineRef{}, cached.err
			}
			return cached.ref, nil
		}
	}
	inst, err := a.Installer()
	if err != nil {
		return adapters.EngineRef{}, err
	}
	if b := a.batch; b != nil && b.previewRuntime != nil {
		if in := b.inventory.Installs[sel.Artifact.SHA256]; in.Linkage == store.LinkageManagedPython {
			b.previewRuntime[in.Digest] = previewRuntimeFiles(in)
		}
	}
	engineRef, err := inst.ResolveExecutable(ctx, sel.Artifact.SHA256)
	if err != nil {
		wrapped := fmt.Errorf("llmmgr: resolve engine executable: %w", err)
		if a.batch != nil {
			a.batch.execByDigest[sel.Artifact.SHA256] = cachedExec{err: wrapped}
		}
		return adapters.EngineRef{}, wrapped
	}
	if a.batch != nil {
		a.batch.execByDigest[sel.Artifact.SHA256] = cachedExec{ref: engineRef}
	}
	return engineRef, nil
}

// localBenchmarkEvidence loads the cached 2C benchmark records for this
// model set and host from the benchmark cache store and converts them into
// resolver stage-3 evidence (workstream 2D). It is best-effort: a store
// failure warns and yields no evidence, so the v1 static heuristic keeps
// applying instead of failing the resolution.
func (a *Service) localBenchmarkEvidence(ctx context.Context, modelSetDigest, hwFingerprint string) []resolver.BenchmarkEvidence {
	if a.batch != nil {
		if !a.batch.localBenchLoaded {
			a.batch.localBenchLoaded = true
			a.batch.localBenchByModel = map[string][]resolver.BenchmarkEvidence{}
			st := bench.NewStore(a.Paths)
			records, err := st.List(ctx, bench.QueryFilter{ForRanking: true, HardwareFingerprint: hwFingerprint})
			if err != nil {
				a.Warn("warning: read benchmark cache: %v", err)
			} else {
				for _, rec := range records {
					ev := benchmarkEvidenceFromRecord(rec)
					a.batch.localBenchByModel[rec.Key.ModelSetDigest] = append(a.batch.localBenchByModel[rec.Key.ModelSetDigest], ev)
				}
			}
		}
		return a.batch.localBenchByModel[modelSetDigest]
	}
	st := bench.NewStore(a.Paths)
	records, err := st.List(ctx, bench.QueryFilter{
		ForRanking:          true,
		ModelSetDigest:      modelSetDigest,
		HardwareFingerprint: hwFingerprint,
	})
	if err != nil {
		a.Warn("warning: read benchmark cache: %v", err)
		return nil
	}
	if len(records) == 0 {
		return nil
	}
	out := make([]resolver.BenchmarkEvidence, 0, len(records))
	for _, rec := range records {
		out = append(out, benchmarkEvidenceFromRecord(rec))
	}
	return out
}

func benchmarkEvidenceFromRecord(rec bench.Record) resolver.BenchmarkEvidence {
	return resolver.BenchmarkEvidence{
		Shape: resolver.BenchmarkShape{
			Method: rec.Key.Method, ProtocolVersion: rec.Key.ProtocolVersion,
			PromptTokens: rec.Key.PromptTokens, GenTokens: rec.Key.GenTokens,
			BatchSize: rec.Key.BatchSize, DriverVersion: rec.Key.DriverVersion,
		},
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
	}
}

// communityBenchmarkEvidence loads the non-expired verified community
// submissions from the community cache store and converts them into
// resolver stage-3 evidence (workstream 3H). It is best-effort: a store
// failure warns and yields no evidence, so local benchmarks and the v1
// static heuristic keep applying instead of failing the resolution.
func (a *Service) communityBenchmarkEvidence(ctx context.Context) []resolver.BenchmarkEvidence {
	if a.batch != nil {
		if !a.batch.communityLoaded {
			a.batch.communityLoaded = true
			cs := bench.NewCommunityStore(a.Paths)
			subs, err := cs.ListValid(ctx, time.Now())
			if err != nil {
				a.Warn("warning: read community benchmark cache: %v", err)
			} else {
				a.batch.communityBench = communityEvidenceFromSubmissions(subs)
			}
		}
		return a.batch.communityBench
	}
	cs := bench.NewCommunityStore(a.Paths)
	subs, err := cs.ListValid(ctx, time.Now())
	if err != nil {
		a.Warn("warning: read community benchmark cache: %v", err)
		return nil
	}
	return communityEvidenceFromSubmissions(subs)
}

// communityEvidenceFromSubmissions converts verified community submissions
// into resolver benchmark evidence. The conversion lives in CLI composition
// so internal/bench never depends on internal/engines/resolver (no import
// cycle) while the resolver keeps its zero-dependency evidence contract.
func communityEvidenceFromSubmissions(subs []bench.CommunitySubmission) []resolver.BenchmarkEvidence {
	if len(subs) == 0 {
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

// installSelected installs the resolver-selected artifact and returns the
// immutable install record.
func (a *Service) installSelected(ctx context.Context, sel *resolver.SelectedCandidate, channel string) (store.EngineInstall, error) {
	inst, err := a.Installer()
	if err != nil {
		return store.EngineInstall{}, err
	}
	install, err := inst.Install(ctx, sel.Artifact, installer.InstallOptions{
		Channel:  channel,
		Activate: true,
	})
	if err != nil {
		return store.EngineInstall{}, fmt.Errorf("llmmgr: install engine %s/%s: %w",
			sel.Artifact.Name, sel.Artifact.Variant, err)
	}
	_, _ = fmt.Fprintf(a.Stdout, "llmmgr: installed %s %s %s (%s)\n",
		install.Name, install.Variant, install.Version, ShortDigest(install.Digest))
	return install, nil
}

// ExternalEngineRef validates an --engine-bin path and identifies the
// binary as an external engine (ARCHITECTURE.md §2: "--engine-bin <path>
// bypasses registry selection, identifies the binary as external and uses
// the selected adapter (default: llama-server in v1)"). The path must be
// absolute and an executable regular file; the content digest identifies
// the binary.
func ExternalEngineRef(bin string) (adapters.EngineRef, error) {
	if !filepath.IsAbs(bin) {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: --engine-bin %q must be an absolute path", bin)
	}
	st, err := os.Stat(bin)
	if err != nil {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: --engine-bin %q: %w", bin, err)
	}
	if !st.Mode().IsRegular() {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: --engine-bin %q is not a regular file", bin)
	}
	if st.Mode().Perm()&0111 == 0 {
		return adapters.EngineRef{}, fmt.Errorf("llmmgr: --engine-bin %q is not executable", bin)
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
		// Features and SupportedArchitectures stay nil: an external
		// binary reports no registry-tested compatibility (unknown, not
		// negative evidence).
	}, nil
}

// externalAdapterName maps an external engine binary onto the adapter
// that can drive it. Without a registry artifact the binary name is the
// only signal available: stable-diffusion.cpp's sd-server gets its own
// adapter (image generation/editing argv, health and error contract);
// every other binary keeps the v1 default llama-server adapter
// (ARCHITECTURE.md §2: "--engine-bin ... uses the selected adapter
// (default: llama-server in v1)").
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

// hashFile returns the SHA-256 of the file content as 64-char lowercase
// hex.
func hashFile(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("llmmgr: open %s: %w", path, err)
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", fmt.Errorf("llmmgr: hash %s: %w", path, err)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// WorkloadID derives the deterministic workload instance identity from the
// model set digest and the engine digest (12 hex characters each). The
// supervisor appends the per-process "-N" suffix.
func WorkloadID(set store.ModelSet, engine adapters.EngineRef) string {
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

// ShortDigest renders the first 12 hex characters of a digest for compact
// CLI output; shorter or empty values pass through unchanged.
func ShortDigest(d string) string {
	if len(d) <= 12 {
		return d
	}
	return d[:12]
}

// selection keeps the hardware snapshot and candidate decision together so
// previewing a plan never probes twice or installs anything.
type selection struct {
	channel    string
	host       hwdetect.Snapshot
	decision   resolver.Decision
	resolveErr error
	embedded   bool
}

type selectionView struct {
	index.CandidateView
	inputFailures map[string]string
}

// Collect provenance checks alongside the channel snapshot, once per batch.
// Keep filesystem access outside the resolver and exclude only the affected
// package when its inputs are revoked or cannot be verified.
func selectionCandidates(ctx context.Context, idx *index.Client, channel string, inventory *store.EngineInventoryDoc) (selectionView, error) {
	candidates, err := idx.Candidates(ctx, channel)
	view := selectionView{CandidateView: candidates}
	if err != nil || len(candidates.Revocations.Digests) == 0 {
		return view, err
	}
	view.inputFailures = make(map[string]string)
	for digest, in := range inventory.Installs {
		if err := installer.CheckInstalledInputs(ctx, in, candidates.Revocations); err != nil {
			if ctx.Err() != nil {
				return selectionView{}, ctx.Err()
			}
			view.inputFailures[digest] = err.Error()
		}
	}
	return view, nil
}

// A fallback can be provisioned even when a GPU probe failed. Only retry
// optional drivers for installed backends. Vulkan also supplies the TUI
// badge, so a failed vulkaninfo is relevant before an engine is installed.
func catalogProbeIncomplete(host hwdetect.Snapshot, inv *store.EngineInventoryDoc) bool {
	if host.Vulkan.ProbeFailed() {
		return true
	}
	for _, in := range inv.Installs {
		var confidence hwdetect.Confidence
		switch in.Backend {
		case "cuda":
			confidence = host.CUDA.Confidence
		case "sycl":
			confidence = host.SYCL.Confidence
		case "rocm":
			confidence = host.ROCM.Confidence
		case "metal":
			confidence = host.Metal.Confidence
		}
		if confidence == hwdetect.ConfidenceUnknown {
			return true
		}
	}
	return false
}

// Pin one snapshot for the whole batch, including any reused preview rows.
func (a *Service) selectionHardware(ctx context.Context, inv *store.EngineInventoryDoc) (hwdetect.Snapshot, error) {
	b := a.batch
	if b == nil {
		return a.Prober.Detect(ctx)
	}
	if b.host != nil {
		return *b.host, nil
	}
	fresh := b.forceHardware
	if !fresh && b.retryHardware {
		previous, ok := a.Prober.Latest()
		fresh = ok && catalogProbeIncomplete(previous, inv)
	}
	detect := a.Prober.Detect
	if fresh {
		detect = a.Prober.DetectFresh
	}
	host, err := detect(ctx)
	if err == nil {
		b.host = &host
		b.hwFingerprint = bench.HardwareFingerprint(host)
	}
	return host, err
}

func (a *Service) selectEngine(ctx context.Context, req Request, preferInstalled bool) (selection, error) {
	channel := req.Channel
	if channel == "" {
		channel = a.ChannelOrDefault()
	}
	var (
		inventory *store.EngineInventoryDoc
		view      selectionView
		err       error
	)
	if a.batch != nil && a.batch.inventory != nil {
		inventory = a.batch.inventory
	} else {
		inventory, err = a.Stores().EngineInventory().Read(ctx)
		if err != nil {
			return selection{}, fmt.Errorf("llmmgr: read engine inventory: %w", err)
		}
		if a.batch != nil {
			a.batch.inventory = inventory
		}
	}

	if a.batch != nil {
		if cachedView, ok := a.batch.views[channel]; ok {
			view = cachedView
		} else {
			idx, ierr := a.IndexClient()
			if ierr != nil {
				return selection{}, ierr
			}
			view, err = selectionCandidates(ctx, idx, channel, inventory)
			if err != nil {
				return selection{}, fmt.Errorf("llmmgr: read registry candidates: %w", err)
			}
			a.batch.views[channel] = view
		}
	} else {
		keys, _ := a.TrustedKeys()
		idx, ierr := a.IndexClient()
		if ierr != nil {
			return selection{}, ierr
		}
		view, err = selectionCandidates(ctx, idx, channel, inventory)
		if err != nil {
			return selection{}, fmt.Errorf("llmmgr: read registry candidates: %w", err)
		}
		// A cold or stale index cannot authorize anything, but installed
		// engines remain usable offline (ARCHITECTURE.md §6 step 3). With
		// acquisition authorized, trusted keys configured and NO local
		// installs, try one explicit refresh first so a fresh machine can
		// bootstrap from the signed registry; a local-only user without keys
		// never issues a doomed refresh, and a machine that already holds
		// engines keeps resolving them without any network I/O. A failed
		// refresh degrades to the persisted (possibly stale) view instead of
		// failing the command.
		if req.AllowAcquire && len(view.Artifacts) == 0 && len(keys) > 0 && len(inventory.Installs) == 0 {
			if _, rerr := idx.Refresh(ctx, channel); rerr == nil {
				if view, err = selectionCandidates(ctx, idx, channel, inventory); err != nil {
					return selection{}, fmt.Errorf("llmmgr: read registry candidates: %w", err)
				}
			}
		}
	}

	host, err := a.selectionHardware(ctx, inventory)
	if err != nil {
		return selection{}, fmt.Errorf("llmmgr: detect hardware: %w", err)
	}

	family := req.EngineFamily
	if family == "" {
		family = resolver.EngineFamilyAuto
	}

	// 2D local preference ranking inputs: the host and profile
	// fingerprints plus the cached comparable benchmark records. The
	// resolver only ranks eligible candidates by matching evidence —
	// compatibility, feasibility, pins and revocations always win.
	hwFingerprint := ""
	if a.batch != nil && a.batch.hwFingerprint != "" {
		hwFingerprint = a.batch.hwFingerprint
	} else {
		hwFingerprint = bench.HardwareFingerprint(host)
	}
	profileFingerprint := ""
	if opts, nerr := profiles.NormalizeOptions(req.Options); nerr == nil {
		profileFingerprint = profiles.Fingerprint(opts)
	}
	evidence := a.localBenchmarkEvidence(ctx, req.Set.SetDigest, hwFingerprint)
	// 3H community evidence: the non-expired verified community
	// submissions from the community cache store. The resolver treats
	// them as SECONDARY ranking evidence — they only apply when no
	// candidate carries matching local benchmark evidence (ARCHITECTURE.md
	// §11 Phase 3: "Local measurements outrank comparable trusted
	// community results").
	communityEvidence := a.communityBenchmarkEvidence(ctx)

	decision, resolveErr := resolver.Resolve(resolver.Request{
		EngineFamily:          family,
		Variant:               req.Variant,
		Backend:               req.Backend,
		Channel:               channel,
		Model:                 req.Set,
		Options:               req.Options,
		Host:                  host,
		Candidates:            view.Artifacts,
		PreferInstalled:       preferInstalled,
		AuthorizesNewInstalls: view.AuthorizesNewInstalls,
		Revoked:               view.Revocations.Digests,
		InstallInputFailures:  view.inputFailures,
		Inventory:             *inventory,
		AllowUpdate:           false, // an index refresh never silently replaces a working engine
		HostFingerprint:       hwFingerprint,
		ProfileFingerprint:    profileFingerprint,
		OptimizeGoal:          resolver.OptimizeGoalBalanced,
		LocalBenchmarks:       evidence,
		CommunityBenchmarks:   communityEvidence,
	})

	cold := len(inventory.Installs) == 0 && len(view.Artifacts) == 0
	return selection{
		channel: channel, host: host, decision: decision, resolveErr: resolveErr,
		embedded: cold && decision.Selected == nil && !a.DisableEmbeddedAutoInstall && !embeddedAutoInstallPolicyBlocked(decision),
	}, nil
}

// ExplainWorkload uses local inventory only, without refreshing or installing.
func (a *Service) ExplainWorkload(ctx context.Context, req Request) (string, error) {
	req.AllowAcquire = false
	if strings.TrimSpace(req.EngineBin) != "" && config.IsExternalEnginePolicy(req.EngineFamily) {
		return "", fmt.Errorf("llmmgr: cannot combine --engine %s with --engine-bin", strings.TrimSpace(req.EngineFamily))
	}
	if extName, ok := config.ParseExternalEnginePolicy(req.EngineFamily); ok {
		if strings.TrimSpace(req.Variant) != "" {
			return "", fmt.Errorf("llmmgr: external engine %q does not support --variant %q", extName, req.Variant)
		}
		expl, err := a.ExplainExternalWorkload(ctx, extName, req.Set, req.Options, req.PublicModelID)
		if strings.TrimSpace(req.Backend) != "" && expl.Backend != "" {
			wantBackend := resolver.NormalizeBackend(req.Backend)
			if wantBackend != expl.Backend {
				return expl.FormatText(), fmt.Errorf("llmmgr: external engine %q uses backend %q, which conflicts with requested backend %q",
					extName, expl.Backend, req.Backend)
			}
		}
		if err != nil {
			if expl.EngineName != "" {
				return expl.FormatText(), err
			}
			return "", err
		}
		return expl.FormatText(), nil
	}
	plan, err := a.selectEngine(ctx, req, false)
	if err != nil {
		return "", err
	}
	report := resolver.FormatExplain(plan.decision)
	if !plan.embedded {
		return report, nil
	}
	fsys, root := a.embeddedRecipeCatalog()
	entries, err := installer.DiscoverRecipes(fsys, root)
	if err != nil {
		return report, fmt.Errorf("read recipe catalog: %w", err)
	}
	winner, rejections, ok := SelectEmbeddedPrebuiltRecipe(entries, plan.host, req)
	return report + "\n" + formatEmbeddedExplain(plan.decision, rejections, winner, ok), nil
}
