package app

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

const (
	// externalDryRunPort and externalDryRunPortAlt are synthetic loopback ports
	// of equal decimal length whose digits differ at every position, used only
	// for explain dry-runs so only exact ${PORT} expansions are replaced.
	externalDryRunPort    = 18080
	externalDryRunPortAlt = 29191

	externalDryRunPortLabel = "<supervisor-assigned-port>"

	// Synthetic equal-length placement probes used only when explaining an
	// external engine whose ${MAIN_GPU} / ${TENSOR_SPLIT} placeholders are
	// assigned dynamically by the router scheduler at launch.
	externalDryRunMainGPUA         = "90123"
	externalDryRunMainGPUB         = "81234"
	externalDryRunMainGPULabel     = "<router-assigned-gpu>"
	externalDryRunTensorSplitA     = "11,22"
	externalDryRunTensorSplitB     = "33,44"
	externalDryRunTensorSplitLabel = "<router-assigned-tensor-split>"

	externalCapabilitiesNote = "operator-declared assertions from external-engines.toml; not independently verified by llm-manager"
)

// ExternalScheduling describes the router admission and placement constraints
// derived for an operator-defined external inference engine.
type ExternalScheduling struct {
	MemoryEstimate     *hwdetect.MemoryEstimate `json:"memory_estimate,omitempty"`
	ExclusiveGPU       bool                     `json:"exclusive_gpu"`
	ExclusiveAll       bool                     `json:"exclusive_all"`
	DisableTensorSplit bool                     `json:"disable_tensor_split"`
	AllowedGPUs        []int                    `json:"allowed_gpus,omitempty"`
	HostOverheadBytes  uint64                   `json:"host_overhead_bytes,omitempty"`
	PolicySummary      string                   `json:"policy_summary"`
}

// ExternalExplanation summarizes how an operator-configured external inference
// engine resolves and would execute a workload, computed purely via static
// inspection and dry-run command construction without launching the binary.
type ExternalExplanation struct {
	ConfigPath           string                      `json:"config_path"`
	EngineName           string                      `json:"engine_name"`
	EnginePolicy         string                      `json:"engine_policy"`
	Status               config.ExternalEngineStatus `json:"status"`
	EngineRef            adapters.EngineRef          `json:"engine_ref"`
	WorkingDirectory     string                      `json:"working_directory,omitempty"`
	Backend              string                      `json:"backend"`
	Formats              []string                    `json:"formats"`
	DeclaredCapabilities []string                    `json:"declared_capabilities"`
	CapabilitiesNote     string                      `json:"capabilities_note"`
	UpstreamModelID      string                      `json:"upstream_model_id,omitempty"`
	EffectiveOptions     adapters.RuntimeOptions     `json:"effective_options"`
	Warnings             []string                    `json:"warnings,omitempty"`
	Scheduling           ExternalScheduling          `json:"scheduling"`
	DryRunExecutable     string                      `json:"dry_run_executable,omitempty"`
	DryRunArgs           []string                    `json:"dry_run_args,omitempty"`
	DryRunEnv            []string                    `json:"dry_run_env,omitempty"`
	HealthPath           string                      `json:"health_path"`
	HealthReadyStatus    []int                       `json:"health_ready_status"`
	HealthLoadingStatus  []int                       `json:"health_loading_status"`
	HealthStartupTimeout string                      `json:"health_startup_timeout"`
	CompatibilityError   string                      `json:"compatibility_error,omitempty"`
}

// ExternalEngines returns the external-engines.toml configuration for this
// service. When ExternalEnginesConfig is set on the Service, that pre-validated
// snapshot is returned verbatim without reading disk. Otherwise, inside a
// resolveBatch, the file is loaded and validated once per batch.
func (s *Service) ExternalEngines() (config.ExternalEnginesConfig, error) {
	if s.ExternalEnginesConfig != nil {
		return *s.ExternalEnginesConfig, nil
	}
	if s.batch != nil {
		if !s.batch.externalLoaded {
			s.batch.externalCfg, s.batch.externalErr = config.LoadExternalEngines(s.Paths.ExternalEnginesFile())
			s.batch.externalLoaded = true
		}
		return s.batch.externalCfg, s.batch.externalErr
	}
	return config.LoadExternalEngines(s.Paths.ExternalEnginesFile())
}

// ResolveExternalEngine resolves a single operator-defined external engine by
// name from external-engines.toml, verifying enabled state, executable
// integrity and working directory without ever launching the executable or
// consulting the managed engine registry.
func (s *Service) ResolveExternalEngine(ctx context.Context, name string) (adapters.EngineRef, *external.Adapter, error) {
	if err := ctx.Err(); err != nil {
		return adapters.EngineRef{}, nil, err
	}
	if parsed, ok := config.ParseExternalEnginePolicy(name); ok {
		name = parsed
	}
	name = strings.TrimSpace(name)

	if s.batch != nil {
		if cached, ok := s.batch.externalResolved[name]; ok {
			if cached.err != nil {
				return adapters.EngineRef{}, nil, cached.err
			}
			return cached.ref, cached.adapter, nil
		}
	}

	cacheResult := func(ref adapters.EngineRef, adapter *external.Adapter, err error) (adapters.EngineRef, *external.Adapter, error) {
		if s.batch != nil {
			if s.batch.externalResolved == nil {
				s.batch.externalResolved = map[string]cachedExternal{}
			}
			s.batch.externalResolved[name] = cachedExternal{ref: ref, adapter: adapter, err: err}
		}
		if err == nil && adapter != nil {
			s.rememberExternalAdapter(ref, adapter)
		}
		return ref, adapter, err
	}

	cfgPath := s.Paths.ExternalEnginesFile()
	cfg, err := s.ExternalEngines()
	if err != nil {
		return cacheResult(adapters.EngineRef{}, nil, err)
	}
	def, ok := cfg.Engines[name]
	if !ok {
		return cacheResult(adapters.EngineRef{}, nil, fmt.Errorf("llmmgr: external engine %q is not defined in %s", name, cfgPath))
	}
	if !def.IsEnabled() {
		return cacheResult(adapters.EngineRef{}, nil, fmt.Errorf("llmmgr: external engine %q is disabled in %s", name, cfgPath))
	}

	execSHA256, resolvedExec, err := config.HashExternalExecutable(def.Executable)
	if err != nil {
		return cacheResult(adapters.EngineRef{}, nil, fmt.Errorf("llmmgr: external engine %q: %w", name, err))
	}
	if def.WorkingDirectory != "" {
		info, wdErr := os.Stat(def.WorkingDirectory)
		if wdErr != nil {
			return cacheResult(adapters.EngineRef{}, nil, fmt.Errorf("llmmgr: external engine %q working_directory %s: %w", name, def.WorkingDirectory, wdErr))
		}
		if !info.IsDir() {
			return cacheResult(adapters.EngineRef{}, nil, fmt.Errorf("llmmgr: external engine %q working_directory %s is not a directory", name, def.WorkingDirectory))
		}
	}

	adapter, err := external.NewAdapter(name, def, nil)
	if err != nil {
		return cacheResult(adapters.EngineRef{}, nil, fmt.Errorf("llmmgr: external engine %q: %w", name, err))
	}

	identityDigest := config.CanonicalIdentityDigest(name, def, execSHA256, resolvedExec)
	var features []string
	if def.Capabilities.Embeddings {
		features = append(features, "embeddings")
	}
	if def.Capabilities.Vision {
		features = append(features, "vision")
	}

	ref := adapters.EngineRef{
		Digest:                 identityDigest,
		ExecutableSHA256:       execSHA256,
		ExecutablePath:         def.Executable,
		Name:                   config.FormatExternalEnginePolicy(name),
		Variant:                def.Backend,
		Version:                "external",
		Adapter:                external.AdapterName(name),
		AdapterVersion:         external.AdapterVersion,
		Backend:                def.Backend,
		Linkage:                adapters.LinkageExternal,
		Origin:                 adapters.OriginExternal,
		Features:               features,
		SupportedArchitectures: nil,
	}
	return cacheResult(ref, adapter, nil)
}

// ExternalSchedulingPolicy derives the router scheduling and device-placement
// policy for an external engine workload. It never fabricates RAM or VRAM
// budgets: when memory or GPU placement cannot be safely guaranteed, it selects
// a conservative exclusive policy so managed-engine ledger accounting remains
// sound across the rest of the router.
func ExternalSchedulingPolicy(a *external.Adapter, w adapters.Workload) ExternalScheduling {
	if a == nil {
		return ExternalScheduling{
			ExclusiveAll:       true,
			DisableTensorSplit: true,
			PolicySummary:      "exclusive-all (external adapter unavailable)",
		}
	}
	p := a.PlacementCapabilities()
	extCfg := a.ExternalConfig()
	canSingleGPU := a.HasEnforceableSingleGPUPlacement()
	canTensorSplit := a.HasEnforceableTensorSplit()
	fixedGPU, hasEnforceableFixedGPU := a.EnforceableFixedGPU()
	explicitExclusiveTrue := p.ExplicitExclusive != nil && *p.ExplicitExclusive

	sched := ExternalScheduling{
		DisableTensorSplit: !canTensorSplit,
	}
	if hasEnforceableFixedGPU {
		sched.AllowedGPUs = []int{fixedGPU}
	}

	explicitEstimate := func(mib int64, note string) *hwdetect.MemoryEstimate {
		bytes := uint64(mib) << 20
		return &hwdetect.MemoryEstimate{
			WeightsBytes: bytes,
			TotalBytes:   bytes,
			Certainty:    hwdetect.CertaintyEstimated,
			Notes:        []string{note},
		}
	}

	switch p.Backend {
	case "cpu":
		if p.RAMMiB > 0 {
			sched.MemoryEstimate = explicitEstimate(p.RAMMiB, fmt.Sprintf("operator-declared external RAM budget (%d MiB)", p.RAMMiB))
		}
		sched.ExclusiveAll = explicitExclusiveTrue
		if sched.ExclusiveAll {
			if p.RAMMiB > 0 {
				sched.PolicySummary = fmt.Sprintf("cpu exclusive-all with explicit RAM budget (%d MiB)", p.RAMMiB)
			} else {
				sched.PolicySummary = "cpu exclusive-all (explicitly configured) with automatic workload memory estimate"
			}
		} else {
			if p.RAMMiB > 0 {
				sched.PolicySummary = fmt.Sprintf("cpu ledger-tracked with explicit RAM budget (%d MiB)", p.RAMMiB)
			} else {
				sched.PolicySummary = "cpu ledger-tracked with automatic workload memory estimate"
			}
		}

	case "metal":
		if p.VRAMMiB > 0 || p.RAMMiB > 0 {
			mib := max(p.VRAMMiB, p.RAMMiB)
			sched.MemoryEstimate = explicitEstimate(mib, fmt.Sprintf("operator-declared external unified memory budget (%d MiB)", mib))
		}
		if extCfg.Resources.GPUIndex != nil && !canSingleGPU {
			sched.ExclusiveAll = true
			sched.PolicySummary = fmt.Sprintf("metal exclusive-all (resources.gpu_index=%d cannot be enforced without ${MAIN_GPU} wired into args or environment)", *extCfg.Resources.GPUIndex)
		} else if explicitExclusiveTrue {
			sched.ExclusiveAll = true
			if sched.MemoryEstimate != nil {
				sched.PolicySummary = fmt.Sprintf("metal exclusive-all with explicit unified memory budget (%d MiB)", max(p.VRAMMiB, p.RAMMiB))
			} else {
				sched.PolicySummary = "metal exclusive-all (explicitly configured) with automatic workload memory estimate"
			}
		} else {
			if sched.MemoryEstimate != nil {
				sched.PolicySummary = fmt.Sprintf("metal ledger-tracked with explicit unified memory budget (%d MiB)", max(p.VRAMMiB, p.RAMMiB))
			} else {
				sched.PolicySummary = "metal ledger-tracked with automatic workload memory estimate"
			}
		}

	case "cuda":
		if extCfg.Resources.GPUIndex != nil && !canSingleGPU {
			sched.ExclusiveAll = true
			sched.PolicySummary = fmt.Sprintf("cuda exclusive-all (resources.gpu_index=%d cannot be enforced without ${MAIN_GPU} wired into args or environment)", *extCfg.Resources.GPUIndex)
		} else if !canSingleGPU && !canTensorSplit {
			sched.ExclusiveAll = true
			sched.PolicySummary = "cuda exclusive-all (no enforceable ${MAIN_GPU} or ${TENSOR_SPLIT} placement wired into args or environment)"
		} else if explicitExclusiveTrue {
			if p.VRAMMiB > 0 {
				sched.MemoryEstimate = explicitEstimate(p.VRAMMiB, fmt.Sprintf("operator-declared external VRAM budget (%d MiB)", p.VRAMMiB))
			}
			if p.RAMMiB > 0 {
				sched.HostOverheadBytes = uint64(p.RAMMiB) << 20
			}
			sched.ExclusiveAll = true
			if p.VRAMMiB > 0 {
				sched.PolicySummary = fmt.Sprintf("cuda exclusive-all (explicitly configured) with explicit VRAM budget (%d MiB)", p.VRAMMiB)
			} else {
				sched.PolicySummary = "cuda exclusive-all (explicitly configured)"
			}
		} else if p.VRAMMiB > 0 {
			sched.MemoryEstimate = explicitEstimate(p.VRAMMiB, fmt.Sprintf("operator-declared external VRAM budget (%d MiB)", p.VRAMMiB))
			if p.RAMMiB > 0 {
				sched.HostOverheadBytes = uint64(p.RAMMiB) << 20
			}
			sched.ExclusiveGPU = p.ExplicitExclusive == nil || *p.ExplicitExclusive
			gpuLabel := "scheduler-assigned GPU"
			if hasEnforceableFixedGPU {
				gpuLabel = fmt.Sprintf("pinned GPU %d", fixedGPU)
			}
			if sched.ExclusiveGPU {
				sched.PolicySummary = fmt.Sprintf("cuda exclusive-gpu on %s with explicit VRAM budget (%d MiB)", gpuLabel, p.VRAMMiB)
			} else {
				sched.PolicySummary = fmt.Sprintf("cuda shared-gpu ledger-tracked on %s with explicit VRAM budget (%d MiB)", gpuLabel, p.VRAMMiB)
			}
		} else {
			hasGGUFDims := w.ModelSet.Format == "gguf" &&
				w.ModelSet.Metadata.LayerCount > 0 &&
				w.ModelSet.Metadata.KVHeads > 0 &&
				w.ModelSet.Metadata.HeadDim > 0
			if hasGGUFDims {
				sched.ExclusiveGPU = true
				if p.RAMMiB > 0 {
					sched.HostOverheadBytes = uint64(p.RAMMiB) << 20
				}
				gpuLabel := "scheduler-assigned GPU"
				if hasEnforceableFixedGPU {
					gpuLabel = fmt.Sprintf("pinned GPU %d", fixedGPU)
				}
				sched.PolicySummary = fmt.Sprintf("cuda exclusive-gpu on %s with automatic GGUF memory estimate (no explicit vram_mib)", gpuLabel)
			} else {
				sched.ExclusiveAll = true
				sched.PolicySummary = "cuda exclusive-all (no explicit vram_mib and workload lacks complete GGUF metadata)"
			}
		}

	case "vulkan", "rocm", "sycl":
		sched.ExclusiveAll = true
		if extCfg.Resources.GPUIndex != nil && !canSingleGPU {
			sched.PolicySummary = fmt.Sprintf("%s exclusive-all (resources.gpu_index=%d cannot be enforced without ${MAIN_GPU} wired into args or environment; backend VRAM is untracked by the router ledger)", p.Backend, *extCfg.Resources.GPUIndex)
		} else {
			sched.PolicySummary = fmt.Sprintf("%s exclusive-all (backend VRAM is untracked by the router ledger; isolated so managed-engine ledger accounting stays active)", p.Backend)
		}

	default:
		sched.ExclusiveAll = true
		sched.PolicySummary = fmt.Sprintf("%s exclusive-all (conservative default for external backend)", p.Backend)
	}

	if sched.DisableTensorSplit {
		sched.PolicySummary += "; tensor-split disabled"
	} else {
		sched.PolicySummary += "; tensor-split supported"
	}
	return sched
}

// ExplainExternalWorkload inspects an external engine definition, resolves the
// model set members and engine identity, validates capabilities, and dry-runs
// BuildCmd with synthetic loopback ports without ever executing the binary.
func (s *Service) ExplainExternalWorkload(
	ctx context.Context,
	name string,
	set store.ModelSet,
	opts adapters.RuntimeOptions,
	publicModelID string,
) (ExternalExplanation, error) {
	if err := ctx.Err(); err != nil {
		return ExternalExplanation{}, err
	}
	if parsed, ok := config.ParseExternalEnginePolicy(name); ok {
		name = parsed
	}
	name = strings.TrimSpace(name)
	cfgPath := s.Paths.ExternalEnginesFile()

	expl := ExternalExplanation{
		ConfigPath:       cfgPath,
		EngineName:       name,
		EnginePolicy:     config.FormatExternalEnginePolicy(name),
		CapabilitiesNote: externalCapabilitiesNote,
	}

	cfg, err := s.ExternalEngines()
	if err != nil {
		return expl, err
	}
	def, ok := cfg.Engines[name]
	if !ok {
		return expl, fmt.Errorf("llmmgr: external engine %q is not defined in %s", name, cfgPath)
	}

	expl.Status = config.InspectExternalEngine(name, def).Sanitized()
	expl.WorkingDirectory = def.WorkingDirectory
	expl.Backend = def.Backend
	expl.Formats = slices.Clone(def.Formats)
	expl.DeclaredCapabilities = def.Capabilities.DeclaredList()
	expl.EffectiveOptions = EffectiveExternalOptions(def.Defaults, opts)
	expl.HealthPath = def.Health.EffectivePath()
	expl.HealthReadyStatus = def.Health.EffectiveReadyStatus()
	expl.HealthLoadingStatus = def.Health.EffectiveLoadingStatus()
	if timeout, terr := def.Health.EffectiveStartupTimeout(); terr == nil {
		expl.HealthStartupTimeout = timeout.String()
	} else {
		expl.HealthStartupTimeout = def.Health.StartupTimeout
	}

	engineRef, extAdapter, err := s.ResolveExternalEngine(ctx, name)
	if err != nil {
		return expl, err
	}
	expl.EngineRef = engineRef

	models, err := s.ModelManager()
	if err != nil {
		return expl, err
	}
	members, err := models.ResolveMembers(ctx, set)
	if err != nil {
		return expl, fmt.Errorf("llmmgr: resolve model members: %w", err)
	}

	w := adapters.Workload{
		ID:            WorkloadID(set, engineRef),
		ModelSet:      set,
		Members:       members,
		Engine:        engineRef,
		Options:       expl.EffectiveOptions,
		PublicModelID: publicModelID,
	}
	expl.UpstreamModelID = extAdapter.TranslateModelID(publicModelID, w)
	expl.Scheduling = ExternalSchedulingPolicy(extAdapter, w)

	if err := w.Validate(); err != nil {
		expl.CompatibilityError = err.Error()
		return expl, fmt.Errorf("llmmgr: invalid workload: %w", err)
	}

	caps := extAdapter.Capabilities(engineRef)
	if err := caps.CheckModel(engineRef.Name, set.Format, set.Metadata.Architecture); err != nil {
		expl.CompatibilityError = err.Error()
		return expl, fmt.Errorf("llmmgr: %w", err)
	}

	hasMMProj := false
	for _, m := range members {
		if m.Role == adapters.RoleMMProj {
			hasMMProj = true
			break
		}
	}
	check := profiles.ValidateForWorkload(engineRef.Name, w.Options, caps, set.Metadata, hasMMProj)
	expl.Warnings = slices.Clone(check.Warnings)
	if check.Err != nil {
		expl.CompatibilityError = check.Err.Error()
		return expl, fmt.Errorf("llmmgr: %w", check.Err)
	}

	if err := extAdapter.ValidateWorkloadStatic(w); err != nil {
		expl.CompatibilityError = err.Error()
		return expl, fmt.Errorf("llmmgr: %w", err)
	}

	execPath, dryArgs, dryEnv, placementNote, err := buildExternalDryRun(extAdapter, w)
	if err != nil {
		expl.CompatibilityError = err.Error()
		return expl, fmt.Errorf("llmmgr: %w", err)
	}
	if placementNote != "" {
		expl.Warnings = append(expl.Warnings, placementNote)
	}
	expl.DryRunExecutable = execPath
	expl.DryRunArgs = dryArgs
	expl.DryRunEnv = dryEnv
	return expl, nil
}

// FormatText renders a human-readable, sanitized summary of the external
// engine configuration, resolved executable identity, declared capabilities,
// scheduling policy, health probe contract, and dry-run invocation.
func (e ExternalExplanation) FormatText() string {
	var b strings.Builder
	fmt.Fprintf(&b, "External engine: %s (%s)\n", e.EngineName, e.EnginePolicy)
	fmt.Fprintf(&b, "  config: %s\n", e.ConfigPath)
	if e.Status.Status != "" {
		if e.Status.Issue != "" {
			fmt.Fprintf(&b, "  status: %s (%s)\n", e.Status.Status, e.Status.Issue)
		} else {
			fmt.Fprintf(&b, "  status: %s\n", e.Status.Status)
		}
	}
	execPath := e.EngineRef.ExecutablePath
	if execPath == "" {
		execPath = e.Status.ExecutablePath
	}
	if execPath != "" {
		fmt.Fprintf(&b, "  executable: %s\n", execPath)
	}
	if e.Status.ResolvedExecutable != "" && e.Status.ResolvedExecutable != execPath {
		fmt.Fprintf(&b, "  symlink target: %s\n", e.Status.ResolvedExecutable)
	}
	sha := e.EngineRef.ExecutableSHA256
	if sha == "" {
		sha = e.Status.ExecutableSHA256
	}
	if sha != "" {
		fmt.Fprintf(&b, "  executable sha256: %s\n", sha)
	}
	if e.EngineRef.Digest != "" {
		fmt.Fprintf(&b, "  identity digest: %s\n", e.EngineRef.Digest)
	}
	if e.WorkingDirectory != "" {
		fmt.Fprintf(&b, "  working directory: %s\n", e.WorkingDirectory)
	} else {
		fmt.Fprintf(&b, "  working directory: (inherit)\n")
	}
	fmt.Fprintf(&b, "  backend: %s\n", e.Backend)
	fmt.Fprintf(&b, "  formats: %s\n", strings.Join(e.Formats, ", "))
	fmt.Fprintf(&b, "  declared capabilities (%s): %s\n", e.CapabilitiesNote, strings.Join(e.DeclaredCapabilities, ", "))
	if e.UpstreamModelID != "" {
		fmt.Fprintf(&b, "  upstream model id: %s\n", e.UpstreamModelID)
	}
	fmt.Fprintf(&b, "  effective options: %s\n", formatEffectiveOptions(e.EffectiveOptions))
	if e.Scheduling.PolicySummary != "" {
		fmt.Fprintf(&b, "  scheduling policy: %s\n", e.Scheduling.PolicySummary)
	}
	fmt.Fprintf(&b, "  health check: GET %s (ready=%v, loading=%v, startup_timeout=%s)\n",
		e.HealthPath, e.HealthReadyStatus, e.HealthLoadingStatus, e.HealthStartupTimeout)
	if e.DryRunExecutable != "" {
		fmt.Fprintf(&b, "  dry-run command (not executed; port replaced with %s):\n", externalDryRunPortLabel)
		fmt.Fprintf(&b, "    executable: %s\n", e.DryRunExecutable)
		fmt.Fprintf(&b, "    args: %s\n", formatQuotedSlice(e.DryRunArgs))
		fmt.Fprintf(&b, "    env: %s\n", formatQuotedSlice(e.DryRunEnv))
	}
	for _, w := range e.Warnings {
		fmt.Fprintf(&b, "  warning: %s\n", w)
	}
	if e.CompatibilityError != "" {
		fmt.Fprintf(&b, "  compatibility error: %s\n", e.CompatibilityError)
	}
	return strings.TrimRight(b.String(), "\n")
}

// EffectiveExternalOptions fills unset runtime options from an external engine's
// defaults so workload validation, benchmark keys and saved options agree.
func EffectiveExternalOptions(def config.ExternalEngineDefaults, opts adapters.RuntimeOptions) adapters.RuntimeOptions {
	eff := opts
	if eff.ContextSize == 0 {
		eff.ContextSize = def.ContextSize
	}
	if eff.Threads == 0 {
		eff.Threads = def.Threads
	}
	if eff.BatchSize == 0 {
		eff.BatchSize = def.BatchSize
	}
	if eff.ParallelSlots == 0 {
		eff.ParallelSlots = def.ParallelSlots
	}
	if eff.GPULayers == nil && def.GPULayers != nil {
		v := *def.GPULayers
		eff.GPULayers = &v
	}
	if opts.FlashAttention != nil {
		v := *opts.FlashAttention
		eff.FlashAttention = &v
	}
	eff.ExtraArgs = slices.Clone(opts.ExtraArgs)
	return eff
}

func formatEffectiveOptions(o adapters.RuntimeOptions) string {
	var parts []string
	if o.ContextSize > 0 {
		parts = append(parts, fmt.Sprintf("context_size=%d", o.ContextSize))
	}
	if o.GPULayers != nil {
		parts = append(parts, fmt.Sprintf("gpu_layers=%d", *o.GPULayers))
	}
	if o.Threads > 0 {
		parts = append(parts, fmt.Sprintf("threads=%d", o.Threads))
	}
	if o.BatchSize > 0 {
		parts = append(parts, fmt.Sprintf("batch_size=%d", o.BatchSize))
	}
	if o.ParallelSlots > 0 {
		parts = append(parts, fmt.Sprintf("parallel_slots=%d", o.ParallelSlots))
	}
	if o.FlashAttention != nil {
		parts = append(parts, fmt.Sprintf("flash_attention=%t", *o.FlashAttention))
	}
	if o.KVCacheTypeK != "" {
		parts = append(parts, "kv_cache_type_k="+o.KVCacheTypeK)
	}
	if o.KVCacheTypeV != "" {
		parts = append(parts, "kv_cache_type_v="+o.KVCacheTypeV)
	}
	if o.Embeddings {
		parts = append(parts, "embeddings=true")
	}
	if o.Vision {
		parts = append(parts, "vision=true")
	}
	if len(o.ExtraArgs) > 0 {
		parts = append(parts, fmt.Sprintf("extra_args=%q", o.ExtraArgs))
	}
	if len(parts) == 0 {
		return "(engine defaults)"
	}
	return strings.Join(parts, ", ")
}

type dryRunReplacement struct {
	tokA  string
	tokB  string
	label string
}

func buildExternalDryRun(extAdapter *external.Adapter, w adapters.Workload) (execPath string, args, env []string, note string, err error) {
	rules := []dryRunReplacement{
		{
			tokA:  strconv.Itoa(externalDryRunPort),
			tokB:  strconv.Itoa(externalDryRunPortAlt),
			label: externalDryRunPortLabel,
		},
	}

	buildPair := func(wA, wB adapters.Workload) (adapters.CmdSpec, adapters.CmdSpec, error) {
		specA, errA := extAdapter.BuildCmd(wA, "127.0.0.1", externalDryRunPort)
		if errA != nil {
			return adapters.CmdSpec{}, adapters.CmdSpec{}, errA
		}
		specB, errB := extAdapter.BuildCmd(wB, "127.0.0.1", externalDryRunPortAlt)
		if errB != nil {
			return adapters.CmdSpec{}, adapters.CmdSpec{}, errB
		}
		return specA, specB, nil
	}

	specA, specB, err := buildPair(w, w)
	if err != nil {
		// ValidateWorkloadStatic already passed, so BuildCmd can only fail here
		// when ${MAIN_GPU} or ${TENSOR_SPLIT} is deferred to the router scheduler.
		dryA := w
		dryB := w
		dryA.Options.ExtraArgs = slices.Clone(w.Options.ExtraArgs)
		dryB.Options.ExtraArgs = slices.Clone(w.Options.ExtraArgs)

		var deferred []string
		p := extAdapter.PlacementCapabilities()
		if extAdapter.HasEnforceableSingleGPUPlacement() && p.FixedGPUIndex == nil {
			dryA.Options.ExtraArgs = append(dryA.Options.ExtraArgs, external.PlacementArgMainGPU, externalDryRunMainGPUA)
			dryB.Options.ExtraArgs = append(dryB.Options.ExtraArgs, external.PlacementArgMainGPU, externalDryRunMainGPUB)
			rules = append(rules, dryRunReplacement{
				tokA:  externalDryRunMainGPUA,
				tokB:  externalDryRunMainGPUB,
				label: externalDryRunMainGPULabel,
			})
			deferred = append(deferred, "${MAIN_GPU}")
			specA, specB, err = buildPair(dryA, dryB)
		}
		if err != nil && extAdapter.HasEnforceableTensorSplit() {
			dryA.Options.ExtraArgs = append(dryA.Options.ExtraArgs, external.PlacementArgTensorSplit, externalDryRunTensorSplitA)
			dryB.Options.ExtraArgs = append(dryB.Options.ExtraArgs, external.PlacementArgTensorSplit, externalDryRunTensorSplitB)
			rules = append(rules, dryRunReplacement{
				tokA:  externalDryRunTensorSplitA,
				tokB:  externalDryRunTensorSplitB,
				label: externalDryRunTensorSplitLabel,
			})
			deferred = append(deferred, "${TENSOR_SPLIT}")
			specA, specB, err = buildPair(dryA, dryB)
		}
		if err != nil {
			return "", nil, nil, "", err
		}
		if len(deferred) > 0 {
			note = fmt.Sprintf("placement placeholder(s) %s will be assigned by the router scheduler at launch", strings.Join(deferred, ", "))
		}
	}

	return specA.Executable,
		sanitizeDryRunArgs(specA.Args, specB.Args, rules),
		sanitizeDryRunEnv(specA.Env, specB.Env, rules),
		note,
		nil
}

// replaceDryRunTokens compares sA and sB (produced by expanding the same
// template with equal-length synthetic probes) and replaces ONLY the exact
// spans where sA has tokA and sB has tokB. Static substrings in model paths or
// names are identical in both expansions and remain untouched.
func replaceDryRunTokens(sA, sB string, rules []dryRunReplacement) string {
	if sA == sB || len(sA) != len(sB) {
		return sA
	}
	var b strings.Builder
	b.Grow(len(sA))
	for i := 0; i < len(sA); {
		matched := false
		for _, r := range rules {
			n := len(r.tokA)
			if n > 0 && n == len(r.tokB) && i+n <= len(sA) && sA[i:i+n] == r.tokA && sB[i:i+n] == r.tokB {
				b.WriteString(r.label)
				i += n
				matched = true
				break
			}
		}
		if !matched {
			b.WriteByte(sA[i])
			i++
		}
	}
	return b.String()
}

func sanitizeDryRunArgs(argsA, argsB []string, rules []dryRunReplacement) []string {
	out := make([]string, len(argsA))
	for i, argA := range argsA {
		argB := argA
		if i < len(argsB) {
			argB = argsB[i]
		}
		out[i] = replaceDryRunTokens(argA, argB, rules)
	}
	return out
}

func sanitizeDryRunEnv(envA, envB []string, rules []dryRunReplacement) []string {
	envMap := make(map[string]string, len(envA))
	for i, pairA := range envA {
		k, vA, ok := strings.Cut(pairA, "=")
		if !ok {
			continue
		}
		vB := vA
		if i < len(envB) {
			if kB, valB, okB := strings.Cut(envB[i], "="); okB && kB == k {
				vB = valB
			}
		}
		envMap[k] = replaceDryRunTokens(vA, vB, rules)
	}
	redacted := config.RedactExternalEnv(envMap)
	out := make([]string, len(envA))
	for i, pairA := range envA {
		k, _, ok := strings.Cut(pairA, "=")
		if !ok {
			out[i] = pairA
			continue
		}
		out[i] = k + "=" + redacted[k]
	}
	return out
}

func formatQuotedSlice(items []string) string {
	if len(items) == 0 {
		return "[]"
	}
	quoted := make([]string, len(items))
	for i, item := range items {
		quoted[i] = strconv.Quote(item)
	}
	return "[" + strings.Join(quoted, " ") + "]"
}
