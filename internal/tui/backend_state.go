package tui

// Catalog, aliases, profiles, config, benchmark and log operations for the
// TUI: the exact logic of llmmgr catalog / profile / bench / optimize /
// logs over the frozen internal packages and TOML documents.

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
	"time"

	workloads "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/bench"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/engines/supervisor"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/modelstore"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// ---------------------------------------------------------------------------
// Router catalog (downloadableModels.json).
// ---------------------------------------------------------------------------

// CatalogRow is one downloadableModels.json entry with its LIVE
// provisioning status (computed with AllowAcquire=false — the TUI never
// downloads for the catalog view).
type CatalogRow struct {
	// Model is the frozen catalog record.
	Model store.DownloadableModel
	// Engine and Version are resolved locally, never written into the policy.
	Engine, Version string
	// Available routes are retained while hidden. Only show them for
	// router-exposed entries, so a toggle needs no additional probe.
	Endpoints, Operations []string
	// Provisioned reports whether the model set and engine are locally
	// available.
	Provisioned bool
	// ModelMismatch distinguishes a known incompatibility from a missing download.
	ModelMismatch bool
	// Status includes the actionable reason when provisioning fails.
	Status string
}

// ListCatalog explicitly rechecks the catalog with live provisioning status.
func (s *Service) ListCatalog(ctx context.Context) ([]CatalogRow, error) {
	return s.listCatalog(ctx, true)
}

func (s *Service) listCatalog(ctx context.Context, force bool) ([]CatalogRow, error) {
	doc, err := s.Stores().DownloadableModels().Read(ctx)
	if err != nil {
		return nil, fmt.Errorf("tui: read downloadableModels: %w", err)
	}
	ids := sortedCatalogIDs(doc)

	models, err := s.ModelManager()
	if err != nil {
		return nil, err
	}
	items := make([]store.DownloadableModel, len(ids))
	for i, id := range ids {
		items[i] = doc.Models[id]
	}
	extSnap, _ := s.ReloadExternalEnginesSnapshot()
	entries, err := s.catalogPreview.Resolve(ctx, s.workloadsWithExternal(&extSnap), models, items, force)
	if err != nil {
		return nil, fmt.Errorf("tui: preview catalog: %w", err)
	}
	var installed map[string]bool
	var active map[string]string
	rows := make([]CatalogRow, 0, len(ids))
	for i, m := range items {
		row := CatalogRow{Model: m, Status: "provisioned"}
		entry := entries[i]
		row.Provisioned = entry.Provisioned
		if entry.Provisioned {
			row.Engine, row.Version = entry.Engine, entry.Version
			row.Endpoints, row.Operations = entry.Endpoints, entry.Operations
		} else if reason, ok := strings.CutPrefix(entry.ProvisionError, "engine for "+m.ID+": "); ok {
			if installed == nil {
				inv, err := s.Stores().EngineInventory().Read(ctx)
				if err != nil {
					return nil, fmt.Errorf("tui: read engine inventory: %w", err)
				}
				installed = map[string]bool{}
				active = map[string]string{}
				for key, ptr := range inv.Pointers {
					if in, ok := inv.Installs[ptr.ActiveDigest]; ok {
						active[key] = in.Version
					}
				}
				for _, in := range inv.Installs {
					installed[in.Name] = true
					installed[in.Name+"/"+in.Variant] = true
				}
			}
			policy := strings.TrimSpace(m.EnginePolicy)
			row.Version = active[policy]
			if entry.ModelMismatch {
				row.ModelMismatch = true
				row.Status = "Model mismatch · " + strings.TrimPrefix(reason, "compatibility · ")
			} else if config.IsExternalEnginePolicy(policy) {
				row.Status = "External engine · " + reason
			} else if policy != "" && policy != "auto" && !installed[policy] {
				row.Status = "Choose engine · " + policy + " is not installed. Edit this model (e) or reinstall the engine."
			} else {
				row.Status = catalogBlockedReason(reason)
			}
		} else {
			switch {
			case strings.HasPrefix(entry.ProvisionError, "runtime_options for "):
				row.Status = "Settings · " + entry.ProvisionError
			case strings.Contains(entry.ProvisionError, "is not available locally"):
				row.Status = "Missing model · " + entry.ProvisionError
			default:
				row.Status = "Model error · " + entry.ProvisionError
			}
		}
		rows = append(rows, row)
	}
	return rows, nil
}

// Keep the relevant probe visible even in a narrow status column.
func catalogBlockedReason(reason string) string {
	switch {
	case strings.Contains(reason, "Vulkan capability unverified"):
		return "Vulkan check · Run vulkaninfo --summary to verify the GPU. " + reason
	case strings.Contains(reason, "CUDA capability unverified"):
		return "CUDA check · Run nvidia-smi to verify the GPU. " + reason
	case strings.Contains(reason, "SYCL capability unverified"):
		return "SYCL check · Run sycl-ls to verify the Intel GPU. " + reason
	case strings.Contains(reason, "ROCm capability unverified"):
		return "ROCm check · Run rocminfo to verify the AMD GPU. " + reason
	default:
		return "Blocked · " + reason
	}
}

// UpsertCatalogEntry validates and writes (or replaces) one catalog entry.
// The store enforces the frozen invariants (id == key, ref prefixes,
// lowercase quant).
func (s *Service) UpsertCatalogEntry(ctx context.Context, entry store.DownloadableModel) error {
	if strings.TrimSpace(entry.ID) == "" {
		return errors.New("tui: catalog id must not be empty")
	}
	entry.UpdatedAt = nowRFC3339()
	return s.Stores().DownloadableModels().Update(ctx, func(d *store.DownloadableModelsDoc) error {
		d.Models[entry.ID] = entry
		return nil
	})
}

// RemoveCatalogEntry removes one catalog entry.
func (s *Service) RemoveCatalogEntry(ctx context.Context, id string) error {
	return s.Stores().DownloadableModels().Update(ctx, func(d *store.DownloadableModelsDoc) error {
		if _, ok := d.Models[id]; !ok {
			return fmt.Errorf("catalog: model %q is not configured", id)
		}
		delete(d.Models, id)
		return nil
	})
}

// ToggleCatalogExposed flips the stored flag under the catalog lock and
// returns the committed record, including its actual update timestamp.
func (s *Service) ToggleCatalogExposed(ctx context.Context, id string) (store.DownloadableModel, error) {
	var saved store.DownloadableModel
	err := s.Stores().DownloadableModels().Update(ctx, func(d *store.DownloadableModelsDoc) error {
		m, ok := d.Models[id]
		if !ok {
			return fmt.Errorf("catalog: model %q is not configured", id)
		}
		m.RouterExposed = !m.RouterExposed
		m.UpdatedAt = nowRFC3339()
		d.Models[id] = m
		saved = m
		return nil
	})
	if err != nil {
		return store.DownloadableModel{}, err
	}
	return saved, nil
}

// ---------------------------------------------------------------------------
// Global aliases (aliases.toml).
// ---------------------------------------------------------------------------

// AliasRow is one aliases.toml entry.
type AliasRow struct {
	Name  string
	Entry config.AliasEntry
}

// ListAliases returns the in-memory aliases sorted by name.
func (s *Service) ListAliases() []AliasRow {
	al := s.GetAliases()
	out := make([]AliasRow, 0, len(al.Entries))
	for name, e := range al.Entries {
		out = append(out, AliasRow{Name: name, Entry: e})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

func (s *Service) mutateAliases(fn func(entries map[string]config.AliasEntry) error) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	next := *s.cfg.Aliases
	entries := make(map[string]config.AliasEntry, len(next.Entries)+1)
	for k, v := range next.Entries {
		entries[k] = v
	}
	if err := fn(entries); err != nil {
		return err
	}
	next.Entries = entries
	doc := next
	if err := config.SaveAliases(s.cfg.Paths.AliasesFile(), &doc); err != nil {
		return err
	}
	s.cfg.Aliases = &doc
	return nil
}

// SetAlias validates, atomically saves and reloads one alias entry.
func (s *Service) SetAlias(name string, entry config.AliasEntry) error {
	return s.mutateAliases(func(entries map[string]config.AliasEntry) error {
		entries[name] = entry
		return nil
	})
}

// DeleteAlias removes one alias entry (atomic save + reload).
func (s *Service) DeleteAlias(name string) error {
	return s.mutateAliases(func(entries map[string]config.AliasEntry) error {
		if _, ok := entries[name]; !ok {
			return fmt.Errorf("config: alias %q is not configured", name)
		}
		delete(entries, name)
		return nil
	})
}

// RenameAlias atomically renames one alias entry in a single save.
func (s *Service) RenameAlias(oldName, newName string, entry config.AliasEntry) error {
	if oldName == newName {
		return s.SetAlias(oldName, entry)
	}
	return s.mutateAliases(func(entries map[string]config.AliasEntry) error {
		if _, ok := entries[oldName]; !ok {
			return fmt.Errorf("config: alias %q is not configured", oldName)
		}
		delete(entries, oldName)
		entries[newName] = entry
		return nil
	})
}

// ---------------------------------------------------------------------------
// Runtime profiles (profiles.toml).
// ---------------------------------------------------------------------------

// profilesPath returns the profiles.toml path.
func (s *Service) profilesPath() string {
	return profiles.DefaultPath(s.cfg.Paths.ConfigHome())
}

func (s *Service) mutateProfiles(fn func(doc map[string]profiles.Profile) error) error {
	path := s.profilesPath()
	doc, err := profiles.LoadProfiles(path)
	if err != nil {
		return err
	}
	if err := fn(doc); err != nil {
		return err
	}
	return profiles.SaveProfiles(path, doc)
}

// SaveProfile validates, normalizes and atomically saves one profile.
func (s *Service) SaveProfile(p profiles.Profile) error {
	return s.mutateProfiles(func(doc map[string]profiles.Profile) error {
		return profiles.Set(doc, p)
	})
}

// DeleteProfile removes one profile (atomic save).
func (s *Service) DeleteProfile(name string) error {
	return s.mutateProfiles(func(doc map[string]profiles.Profile) error {
		return profiles.Delete(doc, name)
	})
}

// RenameProfile atomically renames a profile in a single save.
func (s *Service) RenameProfile(oldName, newName string, p profiles.Profile) error {
	if oldName == newName {
		p.Name = newName
		return s.SaveProfile(p)
	}
	return s.mutateProfiles(func(doc map[string]profiles.Profile) error {
		if _, ok := doc[oldName]; !ok {
			return fmt.Errorf("profiles: profile %q is not configured", oldName)
		}
		if _, exists := doc[newName]; exists {
			return fmt.Errorf("profiles: profile %q already exists", newName)
		}
		p.Name = newName
		delete(doc, oldName)
		return profiles.Set(doc, p)
	})
}

// ResolveProfileOptions merges the named profile under explicit options
// (the CLI's resolveRuntimeOptions) and returns the normalized result.
func (s *Service) ResolveProfileOptions(profileName string, overrides adapters.RuntimeOptions) (adapters.RuntimeOptions, error) {
	opts := overrides
	if name := strings.TrimSpace(profileName); name != "" {
		doc, err := profiles.LoadProfiles(s.profilesPath())
		if err != nil {
			return adapters.RuntimeOptions{}, err
		}
		p, err := profiles.Get(doc, name)
		if err != nil {
			return adapters.RuntimeOptions{}, err
		}
		opts = profiles.MergeOptions(p.Options, overrides)
	}
	return profiles.NormalizeOptions(opts)
}

// ---------------------------------------------------------------------------
// Bench & Optimize.
// ---------------------------------------------------------------------------

// ListBenchRecords lists benchmark records, optionally filtered by model
// (a 64-hex value matches the exact set digest, anything else a
// case-insensitive substring of the model reference — the CLI's bench
// list --model semantics).
func (s *Service) ListBenchRecords(ctx context.Context, modelFilter string) ([]bench.Record, error) {
	st := bench.NewStore(s.effPaths())
	records, err := st.List(ctx, bench.QueryFilter{})
	if err != nil {
		return nil, err
	}
	q := strings.ToLower(strings.TrimSpace(modelFilter))
	if q == "" {
		return records, nil
	}
	out := make([]bench.Record, 0, len(records))
	for _, rec := range records {
		if benchRecordMatchesQuery(rec, q) {
			out = append(out, rec)
		}
	}
	return out, nil
}

func benchRecordMatchesQuery(rec bench.Record, lowerQuery string) bool {
	if len(lowerQuery) == 64 && isLowerHex(lowerQuery) {
		return strings.EqualFold(rec.Key.ModelSetDigest, lowerQuery)
	}
	return strings.Contains(strings.ToLower(rec.ModelRef), lowerQuery)
}

func isLowerHex(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return len(s) > 0
}

// BenchRunOpts controls one RunBenchmark call.
type BenchRunOpts struct {
	// Query is the model reference (must be locally available; bench never
	// silently pulls).
	Query string
	// EngineBin, EngineFamily, Variant, Backend restrict engine selection.
	EngineBin    string
	EngineFamily string
	Variant      string
	Backend      string
	// ProfileName is the named runtime profile (overrides layered on top).
	ProfileName string
	// Options are the explicit runtime option overrides.
	Options adapters.RuntimeOptions
	// PromptTokens, GenTokens, Runs, Warmup size the measurement.
	PromptTokens int
	GenTokens    int
	Runs         int
	Warmup       int
	// StartupTimeout optionally overrides engine startup readiness timeout
	// (0 uses the external adapter's health.startup_timeout or the default).
	StartupTimeout time.Duration
	// LlamaBench, when non-empty, measures kernel throughput with this
	// llama-bench binary instead of the server API.
	LlamaBench string
	// NoSave skips persisting the record.
	NoSave bool
}

// RunBenchmark measures one locally available model (the CLI's bench):
// server-API or llama-bench, persisted to the benchmark cache.
func (s *Service) RunBenchmark(ctx context.Context, opts BenchRunOpts) (bench.Record, error) {
	if config.IsExternalEnginePolicy(opts.EngineFamily) {
		if strings.TrimSpace(opts.EngineBin) != "" {
			return bench.Record{}, errors.New("tui: --engine external:<name> cannot be combined with --engine-bin")
		}
		if strings.TrimSpace(opts.LlamaBench) != "" {
			return bench.Record{}, errors.New("tui: --llama-bench cannot be used with --engine external:<name> (external engines only support server-API benchmarking)")
		}
	}
	models, err := s.ModelManager()
	if err != nil {
		return bench.Record{}, err
	}
	set, err := models.Lookup(ctx, opts.Query)
	if errors.Is(err, modelstore.ErrModelNotFound) {
		return bench.Record{}, fmt.Errorf("model %q is not available locally; pull it first", opts.Query)
	}
	if err != nil {
		return bench.Record{}, fmt.Errorf("tui: resolve model %s: %w", opts.Query, err)
	}
	options, oerr := s.ResolveProfileOptions(opts.ProfileName, opts.Options)
	if oerr != nil {
		return bench.Record{}, oerr
	}
	extSnap, _ := s.ReloadExternalEnginesSnapshot()
	w, resolvedAdapter, err := s.resolveWorkloadWithAdapterAndExternal(ctx, WorkloadRequest{
		Set:           set,
		EngineBin:     opts.EngineBin,
		EngineFamily:  opts.EngineFamily,
		Variant:       opts.Variant,
		Backend:       opts.Backend,
		Options:       options,
		AllowAcquire:  true,
		PublicModelID: DefaultRunAlias(opts.Query, set),
	}, extSnap)
	if err != nil {
		return bench.Record{}, err
	}

	var (
		extAdapter *external.Adapter
		benchModel string
	)
	if external.IsExternalAdapter(w.Engine.Adapter) {
		if strings.TrimSpace(opts.LlamaBench) != "" {
			return bench.Record{}, errors.New("tui: --llama-bench cannot be used with external engines (external engines only support server-API benchmarking)")
		}
		ea, ok := resolvedAdapter.(*external.Adapter)
		if !ok || ea == nil {
			return bench.Record{}, fmt.Errorf("tui: external adapter %q could not be resolved", w.Engine.Adapter)
		}
		if !ea.ExternalConfig().Capabilities.ChatCompletions {
			return bench.Record{}, fmt.Errorf("tui: external engine %q does not declare chat_completions capability (required for server-API benchmarking)", ea.EngineName())
		}
		extAdapter = ea
		benchModel = ea.TranslateModelID(w.PublicModelID, w)
	}

	snap, err := s.DetectHardware(ctx)
	if err != nil {
		return bench.Record{}, fmt.Errorf("tui: detect hardware: %w", err)
	}

	var rec bench.Record
	if bin := strings.TrimSpace(opts.LlamaBench); bin != "" {
		modelPath, perr := w.PrimaryWeightsPath()
		if perr != nil {
			return bench.Record{}, perr
		}
		key := benchKeyFor(w, options, snap, opts.PromptTokens, opts.GenTokens, bench.MethodLlamaBench)
		rec, err = bench.RunLlamaBench(ctx, bin, modelPath, options, bench.LlamaBenchConfig{
			Key:           key,
			EngineName:    w.Engine.Name,
			EngineVariant: w.Engine.Variant,
			EngineBackend: w.Engine.Backend,
			EngineOrigin:  w.Engine.Origin,
			ModelRef:      ModelDisplayID(set),
			ProfileName:   strings.TrimSpace(opts.ProfileName),
			Runs:          opts.Runs,
		})
	} else {
		loader, lerr := s.benchLoaderForExternal(opts.StartupTimeout, extSnap, w.Engine.Digest, extAdapter)
		if lerr != nil {
			return bench.Record{}, lerr
		}
		benchStartupTimeout := opts.StartupTimeout
		if benchStartupTimeout <= 0 && extAdapter != nil {
			benchStartupTimeout = extAdapter.StartupTimeout(w)
		}
		rec, err = bench.RunServerBenchmark(ctx, bench.ServerConfig{
			Loader:         loader,
			Workload:       w,
			ModelID:        benchModel,
			ProfileName:    strings.TrimSpace(opts.ProfileName),
			Hardware:       snap,
			DriverVersion:  snap.CUDA.DriverVersion,
			PromptTokens:   opts.PromptTokens,
			GenTokens:      opts.GenTokens,
			Runs:           opts.Runs,
			Warmup:         opts.Warmup,
			StartupTimeout: benchStartupTimeout,
		})
	}
	if err != nil {
		return bench.Record{}, err
	}
	if !opts.NoSave {
		st := bench.NewStore(s.effPaths())
		if serr := st.Save(ctx, rec); serr != nil {
			s.warn("warning: save benchmark record: %v", serr)
		}
	}
	return rec, nil
}

// benchLoaderForExternal resolves the workload loader for bench/optimize: the
// test override when set, else a fresh supervisor pinned to extSnap and (when
// extAdapter is non-nil) its digest-pinned immutable external adapter.
func (s *Service) benchLoaderForExternal(
	startupTimeout time.Duration,
	extSnap config.ExternalEnginesConfig,
	digest string,
	extAdapter *external.Adapter,
) (adapters.WorkloadLoader, error) {
	if s.cfg.LoaderOverride != nil {
		return s.cfg.LoaderOverride, nil
	}
	var supOpts []supervisor.Option
	if startupTimeout > 0 {
		supOpts = append(supOpts, supervisor.WithExplicitStartupTimeout(startupTimeout))
	}
	sup, err := supervisor.NewSupervisor(supervisor.Config{
		Paths:          s.effPaths(),
		Store:          s.Stores(),
		Registry:       s.AdapterRegistryForExternal(extSnap),
		StartupTimeout: startupTimeout,
		OnStateChange:  nil,
	}, supOpts...)
	if err != nil {
		return nil, err
	}
	if extAdapter != nil && digest != "" {
		sup.RegisterDigestAdapter(digest, extAdapter)
	}
	return sup, nil
}

// OptimizeOpts controls one RunOptimize call.
type OptimizeOpts struct {
	// Query is the model reference (locally available only).
	Query string
	// Engine restricts the candidate engines: "" / "auto" = all installed
	// managed engines, an explicit family name, or "external:<name>".
	Engine string
	// EngineBin is an external engine binary bypass.
	EngineBin string
	// ProfileNames are the named profiles to evaluate ("" = the
	// conservative built-in candidates).
	ProfileNames []string
	// Goal is the optimization objective.
	Goal bench.Goal
	// PromptTokens, GenTokens, Runs, Warmup size the measurement.
	PromptTokens int
	GenTokens    int
	Runs         int
	Warmup       int
	// Force re-measures every candidate.
	Force bool
	// SaveProfileName persists the winning options as this profile.
	SaveProfileName string
}

// RunOptimize evaluates the engine × profile candidate matrix and returns
// the deterministic ranked report (the CLI's optimize), optionally saving
// the winning profile.
func (s *Service) RunOptimize(ctx context.Context, opts OptimizeOpts) (bench.OptimizeReport, error) {
	if strings.TrimSpace(opts.EngineBin) != "" && config.IsExternalEnginePolicy(opts.Engine) {
		return bench.OptimizeReport{}, errors.New("tui: --engine external:<name> cannot be combined with --engine-bin")
	}
	models, err := s.ModelManager()
	if err != nil {
		return bench.OptimizeReport{}, err
	}
	set, err := models.Lookup(ctx, opts.Query)
	if err != nil {
		return bench.OptimizeReport{}, fmt.Errorf("tui: resolve model %s: %w", opts.Query, err)
	}
	members, err := models.ResolveMembers(ctx, set)
	if err != nil {
		return bench.OptimizeReport{}, fmt.Errorf("tui: resolve model members: %w", err)
	}

	extSnap, _ := s.ReloadExternalEnginesSnapshot()
	engines, extAdapter, err := s.optimizeEngines(ctx, opts.Engine, opts.EngineBin, set, extSnap)
	if err != nil {
		return bench.OptimizeReport{}, err
	}
	profileSets, err := s.optimizeProfiles(opts.ProfileNames)
	if err != nil {
		return bench.OptimizeReport{}, err
	}
	if extAdapter != nil {
		profileSets, err = s.filterExternalOptimizeProfiles(extAdapter, profileSets)
		if err != nil {
			return bench.OptimizeReport{}, err
		}
	}
	candidates := make([]bench.OptimizeCandidate, 0, len(engines)*len(profileSets))
	for _, eng := range engines {
		engineLabel := eng.Name + "/" + eng.Variant + "@" + ShortDigest(eng.Digest)
		for _, ps := range profileSets {
			candidates = append(candidates, bench.OptimizeCandidate{
				Label:       engineLabel + ":" + ps.label,
				Engine:      eng,
				ProfileName: ps.name,
				Options:     ps.opts,
			})
		}
	}

	snap, err := s.DetectHardware(ctx)
	if err != nil {
		return bench.OptimizeReport{}, fmt.Errorf("tui: detect hardware: %w", err)
	}
	loader, err := s.benchLoaderForExternal(0, extSnap, engines[0].Digest, extAdapter)
	if err != nil {
		return bench.OptimizeReport{}, err
	}

	template := adapters.Workload{
		ID:       "optimize-" + ShortDigest(set.SetDigest),
		ModelSet: set,
		Members:  members,
		Engine:   engines[0],
	}
	optStartupTimeout := bench.DefaultStartupTimeout
	if extAdapter != nil {
		template.PublicModelID = extAdapter.TranslateModelID(DefaultRunAlias(opts.Query, set), template)
		if d := extAdapter.StartupTimeout(template); d > 0 {
			optStartupTimeout = d
		}
	}
	report, err := bench.RunOptimize(ctx, bench.OptimizeConfig{
		Loader:         loader,
		Store:          bench.NewStore(s.effPaths()),
		Workload:       template,
		Candidates:     candidates,
		Goal:           opts.Goal,
		Hardware:       snap,
		DriverVersion:  snap.CUDA.DriverVersion,
		PromptTokens:   opts.PromptTokens,
		GenTokens:      opts.GenTokens,
		Runs:           opts.Runs,
		Warmup:         opts.Warmup,
		Force:          opts.Force,
		StartupTimeout: optStartupTimeout,
	})
	if err != nil {
		return report, err
	}
	if name := strings.TrimSpace(opts.SaveProfileName); name != "" {
		if report.Recommended == nil {
			return report, fmt.Errorf("tui: no candidate could be measured; save-profile %q needs a recommendation", name)
		}
		if serr := s.saveOptimizeProfile(name, report.Goal, *report.Recommended); serr != nil {
			return report, fmt.Errorf("tui: save optimized profile: %w", serr)
		}
	}
	return report, nil
}

type optimizeProfileSet struct {
	name  string
	label string
	opts  adapters.RuntimeOptions
}

// optimizeEngines builds the engine side of the candidate matrix: one
// --engine-bin binary, one explicitly selected external:<name> server, or
// every installed managed engine (filtered by family). External engines are
// NEVER included under "" / "auto".
func (s *Service) optimizeEngines(
	ctx context.Context,
	engine, engineBin string,
	set store.ModelSet,
	extSnap config.ExternalEnginesConfig,
) ([]adapters.EngineRef, *external.Adapter, error) {
	if strings.TrimSpace(engineBin) != "" {
		ref, err := workloads.ExternalEngineRef(strings.TrimSpace(engineBin))
		if err != nil {
			return nil, nil, err
		}
		return []adapters.EngineRef{ref}, nil, nil
	}
	if extName, isExt := config.ParseExternalEnginePolicy(engine); isExt {
		ref, extAdapter, err := s.workloadsWithExternal(&extSnap).ResolveExternalEngine(ctx, extName)
		if err != nil {
			return nil, nil, err
		}
		if !extAdapter.ExternalConfig().Capabilities.ChatCompletions {
			return nil, nil, fmt.Errorf("tui: external engine %q does not declare chat_completions capability (required for optimize benchmarking)", extAdapter.EngineName())
		}
		if err := extAdapter.Capabilities(ref).CheckModel(ref.Name, set.Format, set.Metadata.Architecture); err != nil {
			return nil, nil, err
		}
		return []adapters.EngineRef{ref}, extAdapter, nil
	}
	installed, err := s.ListInstalledEngines(ctx)
	if err != nil {
		return nil, nil, err
	}
	family := strings.TrimSpace(engine)
	if family == "auto" {
		family = ""
	}
	var out []adapters.EngineRef
	seen := map[string]bool{}
	for _, v := range installed {
		in := v.Install
		if family != "" && in.Name != family {
			continue
		}
		if seen[in.Name+"/"+in.Variant+"/"+in.Digest] {
			continue
		}
		seen[in.Name+"/"+in.Variant+"/"+in.Digest] = true
		ref, rerr := s.resolveInstalledExecutable(ctx, in.Digest)
		if rerr != nil {
			s.warn("warning: skip engine %s/%s: %v", in.Name, in.Variant, rerr)
			continue
		}
		out = append(out, ref)
	}
	if len(out) == 0 {
		return nil, nil, errors.New("tui: optimize found no eligible installed engine")
	}
	return out, nil, nil
}

// filterExternalOptimizeProfiles drops candidate profiles that request runtime
// options the external engine's configured templates/optional_args cannot
// represent, preventing unsupported flags from sweeping into guaranteed failures.
func (s *Service) filterExternalOptimizeProfiles(ext *external.Adapter, sets []optimizeProfileSet) ([]optimizeProfileSet, error) {
	kept := make([]optimizeProfileSet, 0, len(sets))
	var skippedReasons []string
	defaults := ext.ExternalConfig().Defaults
	for _, ps := range sets {
		ps.opts = workloads.EffectiveExternalOptions(defaults, ps.opts)
		if ok, reason := externalAdapterSupportsOptions(ext, ps.opts); ok {
			kept = append(kept, ps)
		} else {
			skippedReasons = append(skippedReasons, fmt.Sprintf("%s (%s)", ps.label, reason))
			if ps.name != "" {
				s.warn("warning: skipping profile %q for external engine %q: %s", ps.name, ext.EngineName(), reason)
			}
		}
	}
	if len(kept) == 0 {
		return nil, fmt.Errorf("tui: external engine %q supports none of the candidate profiles (%s)",
			ext.EngineName(), strings.Join(skippedReasons, "; "))
	}
	return kept, nil
}

func externalAdapterSupportsOptions(ext *external.Adapter, opts adapters.RuntimeOptions) (bool, string) {
	if opts.ContextSize > 0 && !ext.SupportsOption("context_size") {
		return false, "unsupported option context_size"
	}
	if opts.Threads > 0 && !ext.SupportsOption("threads") {
		return false, "unsupported option threads"
	}
	if opts.BatchSize > 0 && !ext.SupportsOption("batch_size") {
		return false, "unsupported option batch_size"
	}
	if opts.ParallelSlots > 0 && !ext.SupportsOption("parallel_slots") {
		return false, "unsupported option parallel_slots"
	}
	if opts.GPULayers != nil {
		if ext.ExternalConfig().Backend == "cpu" {
			if *opts.GPULayers != 0 {
				return false, fmt.Sprintf("gpu_layers=%d conflicts with cpu backend", *opts.GPULayers)
			}
		} else if !ext.SupportsOption("gpu_layers") {
			return false, "unsupported option gpu_layers"
		}
	}
	if opts.FlashAttention != nil {
		if !*opts.FlashAttention {
			return false, "explicit flash_attention=false is not representable"
		}
		if !ext.SupportsOption("flash_attention") {
			return false, "unsupported option flash_attention"
		}
	}
	if opts.KVCacheTypeK != "" || opts.KVCacheTypeV != "" {
		return false, "unsupported option kv_cache_type"
	}
	if opts.Embeddings && !ext.SupportsOption("embeddings") {
		return false, "unsupported option embeddings"
	}
	if opts.Vision && !ext.SupportsOption("vision") {
		return false, "unsupported option vision"
	}
	if len(opts.ExtraArgs) > 0 {
		mode, file, leftover := profiles.SplitSpecArgs(opts.ExtraArgs)
		if mode != "" && file != "" && len(leftover) == 0 {
			if !ext.SupportsOption("draft_model_path") {
				return false, "unsupported option draft_model_path"
			}
		} else {
			return false, "unsupported extra_args"
		}
	}
	return true, ""
}

func (s *Service) resolveInstalledExecutable(ctx context.Context, digest string) (adapters.EngineRef, error) {
	inst, err := s.Installer()
	if err != nil {
		return adapters.EngineRef{}, err
	}
	return inst.ResolveExecutable(ctx, digest)
}

// optimizeProfiles builds the profile side of the candidate matrix.
func (s *Service) optimizeProfiles(profileNames []string) ([]optimizeProfileSet, error) {
	if len(profileNames) > 0 {
		doc, err := profiles.LoadProfiles(s.profilesPath())
		if err != nil {
			return nil, err
		}
		var out []optimizeProfileSet
		for _, name := range profileNames {
			name = strings.TrimSpace(name)
			if name == "" {
				continue
			}
			p, err := profiles.Get(doc, name)
			if err != nil {
				return nil, err
			}
			out = append(out, optimizeProfileSet{name: name, label: name, opts: p.Options})
		}
		if len(out) == 0 {
			return nil, errors.New("tui: no valid profiles named")
		}
		return out, nil
	}
	flash := true
	return []optimizeProfileSet{
		{label: "default", opts: adapters.RuntimeOptions{}},
		{label: "flash-attn", opts: adapters.RuntimeOptions{FlashAttention: &flash}},
	}, nil
}

// saveOptimizeProfile persists the winning options as a named profile.
func (s *Service) saveOptimizeProfile(name string, goal bench.Goal, rec bench.RankedRecord) error {
	if err := profiles.ValidateName(name); err != nil {
		return err
	}
	doc, err := profiles.LoadProfiles(s.profilesPath())
	if err != nil {
		return err
	}
	desc := fmt.Sprintf("saved by llmmgr tui optimize (goal=%s: %.1f gen tok/s, TTFT %.1f ms, hw=%s)",
		goal, rec.Record.Metrics.GenTokensPerSec, rec.Record.Metrics.TTFTMs,
		ShortDigest(rec.Record.Key.HardwareFingerprint))
	if err := profiles.Set(doc, profiles.Profile{
		Name:        name,
		Description: desc,
		Options:     rec.Record.Options,
	}); err != nil {
		return err
	}
	return profiles.SaveProfiles(s.profilesPath(), doc)
}

// ImportCommunityBench verifies and imports one signed community benchmark
// bundle (the CLI's bench import-community).
func (s *Service) ImportCommunityBench(ctx context.Context, bundlePath, sigPath string) (bench.CommunityBundle, error) {
	keys, err := s.TrustedKeys()
	if err != nil {
		return bench.CommunityBundle{}, err
	}
	if len(keys) == 0 {
		return bench.CommunityBundle{}, errors.New("tui: no trusted public keys: community bundles are only trusted via explicitly supplied keys")
	}
	rawBundle, err := os.ReadFile(bundlePath)
	if err != nil {
		return bench.CommunityBundle{}, fmt.Errorf("tui: read community bundle %s: %w", bundlePath, err)
	}
	sig := strings.TrimSpace(sigPath)
	if sig == "" {
		sig = bundlePath + ".minisig"
	}
	rawSig, err := os.ReadFile(sig)
	if err != nil {
		return bench.CommunityBundle{}, fmt.Errorf("tui: read community bundle signature %s: %w", sig, err)
	}
	st := bench.NewCommunityStore(s.effPaths())
	return st.ImportVerified(ctx, keys, rawBundle, rawSig, time.Now())
}

// benchKeyFor assembles the comparability key of one benchmark.
func benchKeyFor(w adapters.Workload, options adapters.RuntimeOptions, snap hwdetect.Snapshot, promptTokens, genTokens int, method string) bench.BenchmarkKey {
	return bench.BenchmarkKey{
		ModelSetDigest:      w.ModelSet.SetDigest,
		EngineDigest:        w.Engine.Digest,
		ExecutableSHA256:    w.Engine.ExecutableSHA256,
		ProfileFingerprint:  profiles.Fingerprint(options),
		HardwareFingerprint: bench.HardwareFingerprint(snap),
		DriverVersion:       snap.CUDA.DriverVersion,
		PromptTokens:        promptTokens,
		GenTokens:           genTokens,
		BatchSize:           options.BatchSize,
		ProtocolVersion:     bench.ProtocolVersion,
		Method:              method,
	}
}

// ---------------------------------------------------------------------------
// Logs.
// ---------------------------------------------------------------------------

// ReadLog reads the tail of one instance log (maxBytes bounds the read) by
// seeking directly near EOF so tailing large multi-megabyte active logs
// stays instantaneous and bounded in memory. The instance ID is validated
// against the log directory (no traversal).
func (s *Service) ReadLog(instanceID string, maxBytes int) (string, error) {
	if maxBytes <= 0 {
		maxBytes = 64 * 1024
	}
	if err := config.ValidateSegment(instanceID); err != nil {
		return "", fmt.Errorf("tui: invalid instance id %q: %w", instanceID, err)
	}
	// Enforce both path-traversal and symlink-escape containment inside LogsDir.
	path, err := config.SafeJoin(s.effPaths().LogsDir(), instanceID+".log")
	if err != nil {
		return "", fmt.Errorf("tui: invalid log path for %q: %w", instanceID, err)
	}
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return "", fmt.Errorf("tui: log for %s does not exist", instanceID)
		}
		return "", fmt.Errorf("tui: read log %s: %w", instanceID, err)
	}
	defer func() { _ = f.Close() }()

	info, err := f.Stat()
	if err != nil {
		return "", fmt.Errorf("tui: stat log %s: %w", instanceID, err)
	}
	truncated := false
	if size := info.Size(); size > int64(maxBytes) {
		if _, err := f.Seek(size-int64(maxBytes), io.SeekStart); err != nil {
			return "", fmt.Errorf("tui: seek log %s: %w", instanceID, err)
		}
		truncated = true
	}
	// Cap read at maxBytes+64KiB so a rapidly growing file cannot cause
	// unbounded allocation in one refresh tick.
	data, err := io.ReadAll(io.LimitReader(f, int64(maxBytes)+64*1024))
	if err != nil {
		return "", fmt.Errorf("tui: read log %s: %w", instanceID, err)
	}
	if int64(len(data)) > int64(maxBytes) {
		data = data[int64(len(data))-int64(maxBytes):]
		truncated = true
	}
	if truncated {
		if nl := strings.IndexByte(string(data), '\n'); nl >= 0 && nl+1 < len(data) {
			data = data[nl+1:]
		}
	}
	return string(data), nil
}
