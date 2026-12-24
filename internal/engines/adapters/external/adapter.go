// Package external implements a generic, immutable Go adapter for
// operator-defined local HTTP inference servers configured via
// external-engines.toml.
package external

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/url"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/profiles"
)

const (
	// AdapterPrefix namespaces external engine adapters so they can never
	// collide with compiled-in managed adapters.
	AdapterPrefix = config.ExternalEnginePrefix

	// AdapterVersion is the v1 adapter contract version for external engines.
	AdapterVersion = 1

	// Internal placement directives injected only by internal/router/placement.go
	// when an external engine declares ${MAIN_GPU} / ${TENSOR_SPLIT} support.
	// BuildCmd consumes and strips these directives; they are never forwarded
	// verbatim to the child executable.
	PlacementArgMainGPU     = "--llmmgr-external-main-gpu"
	PlacementArgTensorSplit = "--llmmgr-external-tensor-split"

	internalDirectivePrefix = "--llmmgr-external"
)

// Compile-time check that *Adapter satisfies the frozen v1 adapters.Adapter contract.
var _ adapters.Adapter = (*Adapter)(nil)

// AdapterName returns the canonical adapter identifier for an external engine.
func AdapterName(engineName string) string {
	return AdapterPrefix + strings.TrimSpace(engineName)
}

// IsExternalAdapter reports whether adapterName belongs to the external namespace.
func IsExternalAdapter(adapterName string) bool {
	return strings.HasPrefix(strings.TrimSpace(adapterName), AdapterPrefix)
}

// EngineNameFromAdapter extracts the external engine name from an external
// adapter identifier.
func EngineNameFromAdapter(adapterName string) (string, bool) {
	if !IsExternalAdapter(adapterName) {
		return "", false
	}
	name := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(adapterName), AdapterPrefix))
	if name == "" {
		return "", false
	}
	return name, true
}

// PlacementCapabilities describes what device-placement controls an external
// engine configuration actually enforces.
type PlacementCapabilities struct {
	Backend             string
	RAMMiB              int64
	VRAMMiB             int64
	FixedGPUIndex       *int
	ExplicitExclusive   *bool
	CanPinSingleGPU     bool
	CanTensorSplit      bool
	SupportsMainGPU     bool
	SupportsTensorSplit bool
}

// Adapter is an immutable, configuration-specific implementation of
// adapters.Adapter for one external engine entry from external-engines.toml.
type Adapter struct {
	engineName     string
	adapterName    string
	cfg            config.ExternalEngineConfig
	configDigest   string
	startupTimeout time.Duration
	healthPath     string
	readyStatuses  map[int]bool
	loadingStatus  map[int]bool
	client         *http.Client

	// Precomputed scoped template metadata for deterministic validation.
	unconditionalPlaceholders map[string]bool
	optionalPlaceholders      map[string]map[string]bool
	whenSet                   map[string]bool
	placement                 PlacementCapabilities
}

// NewAdapter constructs an immutable external adapter from a validated
// ExternalEngineConfig. Callers may pass nil for client to use the default
// loopback-safe, no-proxy, no-redirect HTTP client.
func NewAdapter(name string, cfg config.ExternalEngineConfig, client *http.Client) (*Adapter, error) {
	if err := config.ValidateExternalEngine(name, cfg); err != nil {
		return nil, fmt.Errorf("external adapter: %w", err)
	}
	cloned := cloneExternalConfig(cfg)
	timeout, err := cloned.Health.EffectiveStartupTimeout()
	if err != nil {
		return nil, fmt.Errorf("external adapter %q: %w", name, err)
	}

	readyMap := map[int]bool{}
	for _, code := range cloned.Health.EffectiveReadyStatus() {
		readyMap[code] = true
	}
	loadingMap := map[int]bool{}
	for _, code := range cloned.Health.EffectiveLoadingStatus() {
		loadingMap[code] = true
	}

	unconditionalPlaceholders := map[string]bool{}
	collectInto := func(dst map[string]bool, s string) {
		vars, _ := config.ParseExternalTemplatePlaceholders(s)
		for _, v := range vars {
			dst[v] = true
		}
	}
	for _, arg := range cloned.Args {
		collectInto(unconditionalPlaceholders, arg)
	}
	for _, v := range cloned.Environment {
		collectInto(unconditionalPlaceholders, v)
	}

	whenSet := map[string]bool{}
	optionalPlaceholders := map[string]map[string]bool{}
	for _, grp := range cloned.OptionalArgs {
		whenSet[grp.When] = true
		if optionalPlaceholders[grp.When] == nil {
			optionalPlaceholders[grp.When] = map[string]bool{}
		}
		for _, arg := range grp.Args {
			collectInto(optionalPlaceholders[grp.When], arg)
		}
	}

	placement := computePlacementCapabilities(cloned, unconditionalPlaceholders, optionalPlaceholders)

	if client == nil {
		client = newExternalHealthClient()
	} else {
		cp := *client
		cp.CheckRedirect = func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		}
		client = &cp
	}

	return &Adapter{
		engineName:                name,
		adapterName:               AdapterName(name),
		cfg:                       cloned,
		configDigest:              config.CanonicalConfigDigest(name, cloned),
		startupTimeout:            timeout,
		healthPath:                cloned.Health.EffectivePath(),
		readyStatuses:             readyMap,
		loadingStatus:             loadingMap,
		client:                    client,
		unconditionalPlaceholders: unconditionalPlaceholders,
		optionalPlaceholders:      optionalPlaceholders,
		whenSet:                   whenSet,
		placement:                 placement,
	}, nil
}

func newExternalHealthClient() *http.Client {
	tr := &http.Transport{
		Proxy:                 nil, // Never route loopback health checks through environment proxies.
		DialContext:           (&net.Dialer{Timeout: 2 * time.Second}).DialContext,
		MaxIdleConns:          4,
		IdleConnTimeout:       30 * time.Second,
		ResponseHeaderTimeout: 5 * time.Second,
	}
	return &http.Client{
		Transport: tr,
		Timeout:   5 * time.Second,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

func cloneExternalConfig(cfg config.ExternalEngineConfig) config.ExternalEngineConfig {
	out := cfg
	if cfg.Enabled != nil {
		v := *cfg.Enabled
		out.Enabled = &v
	}
	out.Formats = slices.Clone(cfg.Formats)
	out.Args = slices.Clone(cfg.Args)
	if len(cfg.OptionalArgs) > 0 {
		out.OptionalArgs = make([]config.ExternalOptionalArgGroup, len(cfg.OptionalArgs))
		for i, g := range cfg.OptionalArgs {
			out.OptionalArgs[i] = config.ExternalOptionalArgGroup{
				When: g.When,
				Args: slices.Clone(g.Args),
			}
		}
	}
	if cfg.Defaults.GPULayers != nil {
		v := *cfg.Defaults.GPULayers
		out.Defaults.GPULayers = &v
	}
	out.Health.ReadyStatus = slices.Clone(cfg.Health.ReadyStatus)
	out.Health.LoadingStatus = slices.Clone(cfg.Health.LoadingStatus)
	if len(cfg.Environment) > 0 {
		out.Environment = make(map[string]string, len(cfg.Environment))
		for k, v := range cfg.Environment {
			out.Environment[k] = v
		}
	}
	if cfg.Resources.GPUIndex != nil {
		v := *cfg.Resources.GPUIndex
		out.Resources.GPUIndex = &v
	}
	if cfg.Resources.Exclusive != nil {
		v := *cfg.Resources.Exclusive
		out.Resources.Exclusive = &v
	}
	return out
}

func hasScopedPlaceholder(
	unconditional map[string]bool,
	byWhen map[string]map[string]bool,
	when string,
	placeholder string,
) bool {
	if unconditional[placeholder] {
		return true
	}
	if m := byWhen[when]; m != nil && m[placeholder] {
		return true
	}
	return false
}

func computePlacementCapabilities(
	cfg config.ExternalEngineConfig,
	unconditional map[string]bool,
	byWhen map[string]map[string]bool,
) PlacementCapabilities {
	canPin := hasScopedPlaceholder(unconditional, byWhen, "main_gpu", config.PlaceholderMainGPU)
	canSplit := hasScopedPlaceholder(unconditional, byWhen, "tensor_split", config.PlaceholderTensorSplit)
	p := PlacementCapabilities{
		Backend:             cfg.Backend,
		RAMMiB:              cfg.Resources.RAMMiB,
		VRAMMiB:             cfg.Resources.VRAMMiB,
		CanPinSingleGPU:     canPin,
		CanTensorSplit:      canSplit,
		SupportsMainGPU:     canPin,
		SupportsTensorSplit: canSplit,
	}
	if cfg.Resources.GPUIndex != nil {
		v := *cfg.Resources.GPUIndex
		p.FixedGPUIndex = &v
	} else if idx, ok := fixedGPUIndexFromEnv(cfg.Backend, cfg.Environment); ok {
		v := idx
		p.FixedGPUIndex = &v
	}
	if cfg.Resources.Exclusive != nil {
		v := *cfg.Resources.Exclusive
		p.ExplicitExclusive = &v
	}
	return p
}

func fixedGPUIndexFromEnv(backend string, env map[string]string) (int, bool) {
	var keys []string
	switch backend {
	case "cuda":
		keys = []string{"CUDA_VISIBLE_DEVICES"}
	case "rocm":
		keys = []string{"HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"}
	case "sycl":
		keys = []string{"ZE_AFFINITY_MASK"}
	default:
		return 0, false
	}
	for _, k := range keys {
		raw, ok := env[k]
		if !ok {
			continue
		}
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" || strings.Contains(trimmed, ",") || strings.Contains(trimmed, "${") {
			continue
		}
		n, err := strconv.Atoi(trimmed)
		if err == nil && n >= 0 {
			return n, true
		}
	}
	return 0, false
}

// Name implements adapters.Adapter.
func (a *Adapter) Name() string { return a.adapterName }

// Version implements adapters.Adapter.
func (a *Adapter) Version() int { return AdapterVersion }

// EngineName returns the unprefixed external engine identifier.
func (a *Adapter) EngineName() string { return a.engineName }

// ConfigDigest returns the canonical SHA-256 digest of the engine configuration.
func (a *Adapter) ConfigDigest() string { return a.configDigest }

// ExternalConfig returns a deep copy of the immutable external engine configuration.
func (a *Adapter) ExternalConfig() config.ExternalEngineConfig {
	return cloneExternalConfig(a.cfg)
}

// StartupTimeout implements the optional supervisor startupTimeoutProvider hook.
func (a *Adapter) StartupTimeout(_ adapters.Workload) time.Duration {
	return a.startupTimeout
}

// DeclaredNativeAPIs returns the operator-declared native OpenAI Responses and
// Anthropic Messages/count_tokens capability flags.
func (a *Adapter) DeclaredNativeAPIs() (responses, anthropicMessages, anthropicCountTokens bool) {
	c := a.cfg.Capabilities
	return c.Responses, c.AnthropicMessages, c.AnthropicCountTokens
}

// PlacementCapabilities returns the scheduling and device-placement metadata
// derived from the external engine configuration.
func (a *Adapter) PlacementCapabilities() PlacementCapabilities {
	out := a.placement
	if a.placement.FixedGPUIndex != nil {
		v := *a.placement.FixedGPUIndex
		out.FixedGPUIndex = &v
	}
	if a.placement.ExplicitExclusive != nil {
		v := *a.placement.ExplicitExclusive
		out.ExplicitExclusive = &v
	}
	return out
}

// HasEnforceableSingleGPUPlacement reports whether ${MAIN_GPU} is wired in
// unconditional args, optional_args with when="main_gpu", or environment.
func (a *Adapter) HasEnforceableSingleGPUPlacement() bool {
	return a.placement.CanPinSingleGPU
}

// HasEnforceableTensorSplit reports whether ${TENSOR_SPLIT} is wired in
// unconditional args, optional_args with when="tensor_split", or environment.
func (a *Adapter) HasEnforceableTensorSplit() bool {
	return a.placement.CanTensorSplit
}

// EnforceableFixedGPU returns the pinned GPU index and true only when both
// resources.gpu_index is explicitly configured and single-GPU placement is
// enforceably wired via ${MAIN_GPU}.
func (a *Adapter) EnforceableFixedGPU() (int, bool) {
	if a.cfg.Resources.GPUIndex == nil || !a.HasEnforceableSingleGPUPlacement() {
		return 0, false
	}
	return *a.cfg.Resources.GPUIndex, true
}

// ValidateUserExtraArgs rejects any user-supplied extra arguments for external
// engines, including spoofed internal placement directives (--llmmgr-external-*).
// External engine arguments must be declared in external-engines.toml.
func ValidateUserExtraArgs(extraArgs []string) error {
	if len(extraArgs) == 0 {
		return nil
	}
	for _, arg := range extraArgs {
		if strings.HasPrefix(arg, internalDirectivePrefix) {
			return fmt.Errorf("external engine rejects reserved internal directive %q in user extra_args", arg)
		}
	}
	return fmt.Errorf("external engine does not accept arbitrary extra arguments %v; configure arguments in external-engines.toml", extraArgs)
}

func (a *Adapter) hasScopedPlaceholder(when, placeholder string) bool {
	return hasScopedPlaceholder(a.unconditionalPlaceholders, a.optionalPlaceholders, when, placeholder)
}

// SupportsOption reports whether this external engine configuration can
// represent the named runtime option via an appropriately scoped placeholder
// or capability flag.
func (a *Adapter) SupportsOption(opt string) bool {
	switch opt {
	case "context_size":
		return a.hasScopedPlaceholder("context_size", config.PlaceholderContextSize)
	case "gpu_layers":
		return a.hasScopedPlaceholder("gpu_layers", config.PlaceholderGPULayers)
	case "threads":
		return a.hasScopedPlaceholder("threads", config.PlaceholderThreads)
	case "batch_size":
		return a.hasScopedPlaceholder("batch_size", config.PlaceholderBatchSize)
	case "parallel_slots":
		return a.hasScopedPlaceholder("parallel_slots", config.PlaceholderParallelSlots)
	case "mmproj":
		return a.hasScopedPlaceholder("mmproj", config.PlaceholderMMProjPath)
	case "main_gpu":
		return a.placement.CanPinSingleGPU
	case "tensor_split":
		return a.placement.CanTensorSplit
	case "draft_model_path":
		return a.hasScopedPlaceholder("draft_model_path", config.PlaceholderDraftModelPath)
	case "embeddings":
		return a.cfg.Capabilities.Embeddings
	case "vision":
		return a.cfg.Capabilities.Vision
	case "flash_attention":
		return a.whenSet["flash_attention"]
	default:
		return false
	}
}

// EmbeddingsOnly reports whether this external engine declares embeddings and
// no text-generation endpoints.
func (a *Adapter) EmbeddingsOnly() bool {
	c := a.cfg.Capabilities
	return c.Embeddings && !c.ChatCompletions && !c.Completions && !c.Responses && !c.AnthropicMessages
}

// Capabilities implements adapters.Adapter, returning strictly the
// operator-declared capabilities from external-engines.toml.
func (a *Adapter) Capabilities(_ adapters.EngineRef) adapters.Capabilities {
	c := a.cfg.Capabilities
	endpoints := []adapters.Endpoint{
		adapters.EndpointHealth,
		adapters.EndpointModels,
	}
	if c.ChatCompletions {
		endpoints = append(endpoints, adapters.EndpointChatCompletions)
	}
	if c.Completions {
		endpoints = append(endpoints, adapters.EndpointCompletions)
	}
	if c.Embeddings {
		endpoints = append(endpoints, adapters.EndpointEmbeddings)
	}
	if c.ImageGenerations {
		endpoints = append(endpoints, adapters.EndpointImagesGenerations)
	}
	if c.ImageEdits {
		endpoints = append(endpoints, adapters.EndpointImagesEdits)
	}
	return adapters.Capabilities{
		Formats:                 slices.Clone(a.cfg.Formats),
		Architectures:           nil, // Operator-managed external server; architectures are unverified.
		Backends:                []string{a.cfg.Backend},
		Endpoints:               endpoints,
		SupportsVision:          c.Vision,
		SupportsEmbeddings:      c.Embeddings,
		SupportsFlashAttention:  a.SupportsOption("flash_attention"),
		SupportsKVCacheQuant:    false,
		SupportsStreaming:       c.ChatCompletions || c.Completions || c.Responses || c.AnthropicMessages,
		SupportsGPULayers:       a.cfg.Backend != "cpu" && a.SupportsOption("gpu_layers"),
		SupportsImageGeneration: c.ImageGenerations || c.ImageEdits,
	}
}

// TranslateModelID implements adapters.Adapter. Public model IDs and
// engine-facing model IDs stay separate; when upstream_model_id is set it takes
// precedence over the public model ID.
func (a *Adapter) TranslateModelID(publicID string, workload adapters.Workload) string {
	if a.cfg.UpstreamModelID != "" {
		return a.cfg.UpstreamModelID
	}
	if workload.PublicModelID != "" {
		return workload.PublicModelID
	}
	if publicID != "" {
		return publicID
	}
	return workload.ID
}

// ValidateWorkloadStatic validates a workload before scheduler device
// placement: model format, model paths, mmproj/vision rules, runtime option
// representability, user ExtraArgs rejection (including spoofed
// --llmmgr-external-* directives), and template expansion. When ${MAIN_GPU} or
// ${TENSOR_SPLIT} is referenced without an assigned value yet, temporary
// sentinels ("0" / "1,1") are used for template expansion so multi-GPU
// scheduler-assigned engines validate cleanly prior to placement.
func (a *Adapter) ValidateWorkloadStatic(w adapters.Workload) error {
	_, err := a.buildCmd(w, "127.0.0.1", 18080, true)
	return err
}

// BuildCmd implements adapters.Adapter: validates the workload, loopback
// endpoint, model format, runtime option representability, expands argument
// templates in a single non-recursive pass without shell interpolation, and
// constructs a sanitized environment.
func (a *Adapter) BuildCmd(w adapters.Workload, host string, port int) (adapters.CmdSpec, error) {
	return a.buildCmd(w, host, port, false)
}

func (a *Adapter) buildCmd(w adapters.Workload, host string, port int, staticValidation bool) (adapters.CmdSpec, error) {
	var empty adapters.CmdSpec
	if err := w.Validate(); err != nil {
		return empty, fmt.Errorf("external %q: %w", a.engineName, err)
	}
	if w.Engine.Origin != adapters.OriginExternal || w.Engine.Linkage != adapters.LinkageExternal {
		return empty, fmt.Errorf("external %q: workload engine must have origin=external and linkage=external", a.engineName)
	}
	if !net.ParseIP(host).IsLoopback() {
		return empty, fmt.Errorf("external %q: host %q must be a loopback IP address", a.engineName, host)
	}
	if port < 1 || port > 65535 {
		return empty, fmt.Errorf("external %q: port %d out of range 1..65535", a.engineName, port)
	}

	caps := a.Capabilities(w.Engine)
	if err := caps.CheckModel(w.Engine.Name, w.ModelSet.Format, w.ModelSet.Metadata.Architecture); err != nil {
		return empty, fmt.Errorf("external %q: %w", a.engineName, err)
	}

	var (
		mainGPU     int
		hasMainGPU  bool
		tensorSplit string
		draftPath   string
		err         error
	)
	if staticValidation {
		draftPath, err = a.parseStaticExtraArgs(w.Options.ExtraArgs)
	} else {
		mainGPU, hasMainGPU, tensorSplit, draftPath, err = a.parseExtraArgs(w.Options.ExtraArgs)
	}
	if err != nil {
		return empty, err
	}
	if a.placement.FixedGPUIndex != nil {
		if hasMainGPU && mainGPU != *a.placement.FixedGPUIndex {
			return empty, fmt.Errorf("external %q: scheduler assigned GPU %d but engine is pinned to GPU %d",
				a.engineName, mainGPU, *a.placement.FixedGPUIndex)
		}
		mainGPU = *a.placement.FixedGPUIndex
		hasMainGPU = true
	}
	if tensorSplit != "" && !a.placement.CanTensorSplit {
		return empty, fmt.Errorf("external %q: does not support multi-GPU tensor splitting (no ${TENSOR_SPLIT} configured)", a.engineName)
	}

	// Validate explicitly supplied runtime options against engine capabilities/templates.
	if err := a.validateExplicitOptions(w.Options, draftPath); err != nil {
		return empty, err
	}

	// Resolve effective runtime options: external defaults < workload options.
	effCtx := w.Options.ContextSize
	if effCtx == 0 {
		effCtx = a.cfg.Defaults.ContextSize
	}
	effThreads := w.Options.Threads
	if effThreads == 0 {
		effThreads = a.cfg.Defaults.Threads
	}
	effBatch := w.Options.BatchSize
	if effBatch == 0 {
		effBatch = a.cfg.Defaults.BatchSize
	}
	effSlots := w.Options.ParallelSlots
	if effSlots == 0 {
		effSlots = a.cfg.Defaults.ParallelSlots
	}
	effGPULayers := w.Options.GPULayers
	if effGPULayers == nil {
		effGPULayers = a.cfg.Defaults.GPULayers
	}
	if a.cfg.Backend == "cpu" && effGPULayers != nil && *effGPULayers != 0 {
		return empty, fmt.Errorf("external %q: gpu_layers=%d is incompatible with cpu backend", a.engineName, *effGPULayers)
	}

	// Resolve validated model paths from the managed model inventory.
	modelPath, modelDir, err := resolveModelPaths(w)
	if err != nil {
		return empty, fmt.Errorf("external %q: %w", a.engineName, err)
	}
	mmprojPath, hasMMProj := w.MMProjPath()
	modelID := a.TranslateModelID(w.PublicModelID, w)
	if modelID == "" || strings.IndexFunc(modelID, func(r rune) bool { return r == 0 || unicode.IsControl(r) }) >= 0 {
		return empty, fmt.Errorf("external %q: invalid engine-facing model ID %q", a.engineName, modelID)
	}

	vars := map[string]string{
		config.PlaceholderHost:    host,
		config.PlaceholderPort:    strconv.Itoa(port),
		config.PlaceholderModelID: modelID,
	}
	if modelPath != "" {
		vars[config.PlaceholderModelPath] = modelPath
	}
	if modelDir != "" {
		vars[config.PlaceholderModelDir] = modelDir
	}
	if hasMMProj {
		vars[config.PlaceholderMMProjPath] = mmprojPath
	}
	if effCtx > 0 {
		vars[config.PlaceholderContextSize] = strconv.Itoa(effCtx)
	}
	if effGPULayers != nil {
		vars[config.PlaceholderGPULayers] = strconv.Itoa(*effGPULayers)
	}
	if effThreads > 0 {
		vars[config.PlaceholderThreads] = strconv.Itoa(effThreads)
	}
	if effBatch > 0 {
		vars[config.PlaceholderBatchSize] = strconv.Itoa(effBatch)
	}
	if effSlots > 0 {
		vars[config.PlaceholderParallelSlots] = strconv.Itoa(effSlots)
	}
	if hasMainGPU {
		vars[config.PlaceholderMainGPU] = strconv.Itoa(mainGPU)
	} else if staticValidation {
		vars[config.PlaceholderMainGPU] = "0"
	}
	if tensorSplit != "" {
		vars[config.PlaceholderTensorSplit] = tensorSplit
	} else if staticValidation {
		vars[config.PlaceholderTensorSplit] = "1,1"
	}
	if draftPath != "" {
		vars[config.PlaceholderDraftModelPath] = draftPath
	}

	lookup := func(name string) (string, bool) {
		v, ok := vars[name]
		return v, ok
	}

	args := make([]string, 0, len(a.cfg.Args)+len(a.cfg.OptionalArgs)*2)
	for i, raw := range a.cfg.Args {
		expanded, err := expandTemplate(raw, lookup)
		if err != nil {
			return empty, fmt.Errorf("external %q: args[%d]: %w", a.engineName, i, err)
		}
		args = append(args, expanded)
	}

	activeWhen := map[string]bool{
		"context_size":     effCtx > 0,
		"gpu_layers":       effGPULayers != nil,
		"threads":          effThreads > 0,
		"batch_size":       effBatch > 0,
		"parallel_slots":   effSlots > 0,
		"mmproj":           hasMMProj,
		"main_gpu":         hasMainGPU,
		"tensor_split":     tensorSplit != "",
		"draft_model_path": draftPath != "",
		"embeddings":       w.Options.Embeddings || a.EmbeddingsOnly(),
		"vision":           w.Options.Vision || (hasMMProj && a.cfg.Capabilities.Vision),
		"flash_attention":  w.Options.FlashAttention != nil && *w.Options.FlashAttention,
	}

	for i, grp := range a.cfg.OptionalArgs {
		if !activeWhen[grp.When] {
			continue
		}
		for j, raw := range grp.Args {
			expanded, err := expandTemplate(raw, lookup)
			if err != nil {
				return empty, fmt.Errorf("external %q: optional_args[%d] (%s) args[%d]: %w",
					a.engineName, i, grp.When, j, err)
			}
			args = append(args, expanded)
		}
	}

	env, err := a.buildEnv(lookup)
	if err != nil {
		return empty, err
	}

	return adapters.CmdSpec{
		Executable: w.Engine.ExecutablePath,
		Args:       args,
		Env:        env,
		WorkDir:    a.cfg.WorkingDirectory,
	}, nil
}

func (a *Adapter) parseStaticExtraArgs(extra []string) (draftPath string, err error) {
	if len(extra) == 0 {
		return "", nil
	}
	for _, arg := range extra {
		if strings.HasPrefix(arg, internalDirectivePrefix) {
			return "", fmt.Errorf("external %q: %w", a.engineName, ValidateUserExtraArgs(extra))
		}
	}
	if mode, file, leftover := profiles.SplitSpecArgs(extra); mode != "" && file != "" && len(leftover) == 0 {
		if !a.SupportsOption("draft_model_path") {
			return "", fmt.Errorf("external %q: does not support draft model option (add ${DRAFT_MODEL_PATH} or optional_args when = \"draft_model_path\")", a.engineName)
		}
		return file, nil
	}
	return "", fmt.Errorf("external %q: %w", a.engineName, ValidateUserExtraArgs(extra))
}

func (a *Adapter) parseExtraArgs(extra []string) (mainGPU int, hasMainGPU bool, tensorSplit, draftPath string, err error) {
	if len(extra) == 0 {
		return 0, false, "", "", nil
	}
	var rest []string
	for i := 0; i < len(extra); i++ {
		switch extra[i] {
		case PlacementArgMainGPU:
			if i+1 >= len(extra) {
				return 0, false, "", "", fmt.Errorf("external %q: missing value for internal placement directive %s", a.engineName, PlacementArgMainGPU)
			}
			n, perr := parseNonNegIntStrict(extra[i+1])
			if perr != nil {
				return 0, false, "", "", fmt.Errorf("external %q: invalid GPU index %q", a.engineName, extra[i+1])
			}
			mainGPU = n
			hasMainGPU = true
			i++
		case PlacementArgTensorSplit:
			if i+1 >= len(extra) {
				return 0, false, "", "", fmt.Errorf("external %q: missing value for internal placement directive %s", a.engineName, PlacementArgTensorSplit)
			}
			if terr := validateTensorSplit(extra[i+1]); terr != nil {
				return 0, false, "", "", fmt.Errorf("external %q: invalid tensor split %q: %w", a.engineName, extra[i+1], terr)
			}
			tensorSplit = extra[i+1]
			i++
		default:
			if strings.HasPrefix(extra[i], internalDirectivePrefix) {
				return 0, false, "", "", fmt.Errorf("external %q: unsupported internal placement directive %q", a.engineName, extra[i])
			}
			rest = append(rest, extra[i])
		}
	}
	if len(rest) == 0 {
		return mainGPU, hasMainGPU, tensorSplit, "", nil
	}
	// Check if remaining ExtraArgs are a validated speculative decoding draft model.
	if mode, file, leftover := profiles.SplitSpecArgs(rest); mode != "" && file != "" && len(leftover) == 0 {
		if !a.SupportsOption("draft_model_path") {
			return 0, false, "", "", fmt.Errorf("external %q: does not support draft model option (add ${DRAFT_MODEL_PATH} or optional_args when = \"draft_model_path\")", a.engineName)
		}
		return mainGPU, hasMainGPU, tensorSplit, file, nil
	}
	return 0, false, "", "", fmt.Errorf("external %q: does not accept arbitrary extra arguments %v; configure arguments in external-engines.toml", a.engineName, rest)
}

func parseNonNegIntStrict(s string) (int, error) {
	if s == "" {
		return 0, errors.New("empty integer")
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return 0, fmt.Errorf("non-digit character %q", s[i])
		}
	}
	n, err := strconv.Atoi(s)
	if err != nil || n < 0 {
		return 0, errors.New("invalid non-negative integer")
	}
	return n, nil
}

func validateTensorSplit(val string) error {
	if val == "" {
		return errors.New("must not be empty")
	}
	parts := strings.Split(val, ",")
	for _, part := range parts {
		if part == "" {
			return errors.New("must be comma-separated positive finite numbers without empty entries")
		}
		dots := 0
		digits := 0
		for i := 0; i < len(part); i++ {
			c := part[i]
			switch {
			case c >= '0' && c <= '9':
				digits++
			case c == '.':
				dots++
				if dots > 1 {
					return errors.New("must be comma-separated positive finite numbers")
				}
			default:
				return fmt.Errorf("contains invalid character %q (expected comma-separated positive numbers)", c)
			}
		}
		if digits == 0 {
			return errors.New("must be comma-separated positive finite numbers")
		}
		f, err := strconv.ParseFloat(part, 64)
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) || f <= 0 {
			return errors.New("each split weight must be a positive finite number")
		}
	}
	return nil
}

func (a *Adapter) validateExplicitOptions(o adapters.RuntimeOptions, draftPath string) error {
	if o.ContextSize > 0 && !a.SupportsOption("context_size") {
		return fmt.Errorf("external %q: does not support runtime option context_size (configure ${CONTEXT_SIZE} or optional_args when = \"context_size\")", a.engineName)
	}
	if o.Threads > 0 && !a.SupportsOption("threads") {
		return fmt.Errorf("external %q: does not support runtime option threads (configure ${THREADS} or optional_args when = \"threads\")", a.engineName)
	}
	if o.BatchSize > 0 && !a.SupportsOption("batch_size") {
		return fmt.Errorf("external %q: does not support runtime option batch_size (configure ${BATCH_SIZE} or optional_args when = \"batch_size\")", a.engineName)
	}
	if o.ParallelSlots > 0 && !a.SupportsOption("parallel_slots") {
		return fmt.Errorf("external %q: does not support runtime option parallel_slots (configure ${PARALLEL_SLOTS} or optional_args when = \"parallel_slots\")", a.engineName)
	}
	if o.GPULayers != nil {
		if a.cfg.Backend == "cpu" {
			if *o.GPULayers != 0 {
				return fmt.Errorf("external %q: gpu_layers=%d is unsupported on cpu backend", a.engineName, *o.GPULayers)
			}
		} else if !a.SupportsOption("gpu_layers") {
			return fmt.Errorf("external %q: does not support runtime option gpu_layers (configure ${GPU_LAYERS} or optional_args when = \"gpu_layers\")", a.engineName)
		}
	}
	if o.FlashAttention != nil {
		if !*o.FlashAttention {
			return fmt.Errorf("external %q: explicit flash_attention=false is not representable (omit flash_attention to use the engine default)", a.engineName)
		}
		if !a.SupportsOption("flash_attention") {
			return fmt.Errorf("external %q: does not support runtime option flash_attention (configure optional_args when = \"flash_attention\")", a.engineName)
		}
	}
	if o.KVCacheTypeK != "" || o.KVCacheTypeV != "" {
		return fmt.Errorf("external %q: does not support runtime options kv_cache_type_k / kv_cache_type_v", a.engineName)
	}
	if o.Embeddings && !a.cfg.Capabilities.Embeddings {
		return fmt.Errorf("external %q: does not declare embeddings capability", a.engineName)
	}
	if o.Vision && !a.cfg.Capabilities.Vision {
		return fmt.Errorf("external %q: does not declare vision capability", a.engineName)
	}
	if draftPath != "" && !a.SupportsOption("draft_model_path") {
		return fmt.Errorf("external %q: does not support draft_model_path", a.engineName)
	}
	return nil
}

func resolveModelPaths(w adapters.Workload) (modelPath, modelDir string, err error) {
	switch w.ModelSet.Format {
	case "safetensors":
		hasWeights := false
		for _, m := range w.Members {
			if m.Role == adapters.RoleConfig && m.RelativePath == "config.json" {
				modelDir = filepath.Dir(m.AbsPath)
			}
			if (m.Role == adapters.RoleWeights || m.Role == adapters.RoleWeightsShard) && m.AbsPath != "" {
				hasWeights = true
			}
		}
		if !hasWeights {
			return "", "", errors.New("safetensors workload has no weights member")
		}
		if modelDir == "" {
			if w.ModelSet.BaseDir != "" && filepath.IsAbs(w.ModelSet.BaseDir) {
				modelDir = filepath.Clean(w.ModelSet.BaseDir)
			} else {
				return "", "", errors.New("safetensors workload has no config.json or snapshot directory")
			}
		}
		return "", modelDir, nil
	default:
		primary, perr := w.PrimaryWeightsPath()
		if perr != nil {
			return "", "", perr
		}
		dir := filepath.Dir(primary)
		if w.ModelSet.BaseDir != "" && filepath.IsAbs(w.ModelSet.BaseDir) {
			dir = filepath.Clean(w.ModelSet.BaseDir)
		}
		return primary, dir, nil
	}
}

func (a *Adapter) buildEnv(lookup func(string) (string, bool)) ([]string, error) {
	base := adapters.SanitizedEnv()
	envMap := make(map[string]string, len(base)+len(a.cfg.Environment))
	order := make([]string, 0, len(base)+len(a.cfg.Environment))
	setEnv := func(k, v string) {
		if _, exists := envMap[k]; !exists {
			order = append(order, k)
		}
		envMap[k] = v
	}
	for _, pair := range base {
		k, v, ok := strings.Cut(pair, "=")
		if ok {
			setEnv(k, v)
		}
	}
	keys := make([]string, 0, len(a.cfg.Environment))
	for k := range a.cfg.Environment {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		expanded, err := expandTemplate(a.cfg.Environment[k], lookup)
		if err != nil {
			return nil, fmt.Errorf("external %q: environment.%s: %w", a.engineName, k, err)
		}
		if strings.IndexFunc(expanded, func(r rune) bool { return r == 0 || unicode.IsControl(r) }) >= 0 {
			return nil, fmt.Errorf("external %q: environment.%s expanded to a value containing control characters", a.engineName, k)
		}
		setEnv(k, expanded)
	}
	env := make([]string, 0, len(order))
	for _, k := range order {
		env = append(env, k+"="+envMap[k])
	}
	return env, nil
}

// expandTemplate substitutes `${VAR}` placeholders in a single left-to-right
// pass without ever re-scanning substituted values or invoking a shell.
func expandTemplate(tmpl string, lookup func(string) (string, bool)) (string, error) {
	var b strings.Builder
	b.Grow(len(tmpl))
	for i := 0; i < len(tmpl); {
		if tmpl[i] == '$' && i+1 < len(tmpl) && tmpl[i+1] == '{' {
			end := strings.IndexByte(tmpl[i+2:], '}')
			if end < 0 {
				return "", fmt.Errorf("malformed placeholder: unclosed '${' in %q", tmpl)
			}
			name := tmpl[i+2 : i+2+end]
			val, ok := lookup(name)
			if !ok {
				return "", fmt.Errorf("placeholder ${%s} has no value for this workload (set a default, pass the runtime option, or move the flag to optional_args)", name)
			}
			b.WriteString(val)
			i = i + 2 + end + 1
			continue
		}
		b.WriteByte(tmpl[i])
		i++
	}
	return b.String(), nil
}

// HealthCheck implements adapters.Adapter: sends a bounded GET request to the
// configured relative path against the supervisor-assigned loopback endpoint
// with redirects and environment proxies disabled.
func (a *Adapter) HealthCheck(ctx context.Context, endpoint string) adapters.HealthResult {
	if err := ctx.Err(); err != nil {
		return adapters.HealthResult{
			State:   adapters.HealthFailed,
			Message: "health check cancelled",
			Err:     err,
		}
	}
	u, err := url.Parse(endpoint)
	if err != nil || u.Scheme != "http" || u.Host == "" {
		return adapters.HealthResult{
			State:   adapters.HealthFailed,
			Message: fmt.Sprintf("invalid loopback endpoint %q", endpoint),
			Err:     err,
		}
	}
	if !isLoopbackHost(u.Hostname()) {
		return adapters.HealthResult{
			State:   adapters.HealthFailed,
			Message: fmt.Sprintf("refusing health check against non-loopback host %q", u.Hostname()),
		}
	}

	target := strings.TrimSuffix(endpoint, "/") + a.healthPath
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, target, nil)
	if err != nil {
		return adapters.HealthResult{
			State:   adapters.HealthFailed,
			Message: fmt.Sprintf("build health request: %v", err),
			Err:     err,
		}
	}
	resp, err := a.client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return adapters.HealthResult{
				State:   adapters.HealthFailed,
				Message: "health check cancelled",
				Err:     ctx.Err(),
			}
		}
		var opErr *net.OpError
		if errors.As(err, &opErr) && opErr.Op == "dial" {
			return adapters.HealthResult{
				State:   adapters.HealthLoading,
				Message: "server not yet listening",
				Err:     err,
			}
		}
		return adapters.HealthResult{
			State:   adapters.HealthFailed,
			Message: fmt.Sprintf("health probe failed: %v", err),
			Err:     err,
		}
	}
	defer func() { _ = resp.Body.Close() }()

	body, rerr := io.ReadAll(io.LimitReader(resp.Body, adapters.MaxHealthBodyBytes))
	text := strings.TrimSpace(string(body))
	if len(text) > adapters.MaxMessageBytes {
		text = text[:adapters.MaxMessageBytes]
	}

	if resp.StatusCode >= 300 && resp.StatusCode <= 399 {
		return adapters.HealthResult{
			State:      adapters.HealthFailed,
			StatusCode: resp.StatusCode,
			Message:    fmt.Sprintf("health check redirected (HTTP %d); redirects are not followed", resp.StatusCode),
		}
	}
	if a.readyStatuses[resp.StatusCode] {
		if rerr != nil {
			return adapters.HealthResult{
				State:      adapters.HealthFailed,
				StatusCode: resp.StatusCode,
				Message:    fmt.Sprintf("read health response: %v", rerr),
				Err:        rerr,
			}
		}
		return adapters.HealthResult{
			State:      adapters.HealthReady,
			StatusCode: resp.StatusCode,
			Message:    "ready",
		}
	}
	if a.loadingStatus[resp.StatusCode] {
		msg := fmt.Sprintf("loading (HTTP %d)", resp.StatusCode)
		if text != "" {
			msg = text
		}
		return adapters.HealthResult{
			State:      adapters.HealthLoading,
			StatusCode: resp.StatusCode,
			Message:    msg,
		}
	}
	msg := fmt.Sprintf("unexpected health status HTTP %d", resp.StatusCode)
	if text != "" {
		msg = fmt.Sprintf("HTTP %d: %s", resp.StatusCode, text)
	}
	return adapters.HealthResult{
		State:      adapters.HealthFailed,
		StatusCode: resp.StatusCode,
		Message:    msg,
	}
}

func isLoopbackHost(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// ParseError implements adapters.Adapter, classifying common startup and
// runtime failures from bounded stderr output.
func (a *Adapter) ParseError(stderrTail string) adapters.ClassifiedError {
	tail := stderrTail
	if len(tail) > adapters.MaxStderrTailBytes {
		tail = tail[len(tail)-adapters.MaxStderrTailBytes:]
	}
	lower := strings.ToLower(tail)
	switch {
	case strings.Contains(lower, "address already in use") ||
		strings.Contains(lower, "errno 98") ||
		strings.Contains(lower, "eaddrinuse"):
		return adapters.ClassifiedError{
			Class:      adapters.ErrClassAddressInUse,
			Summary:    "port already in use",
			Retryable:  true,
			StderrTail: tail,
		}
	case strings.Contains(lower, "out of memory") ||
		strings.Contains(lower, "cuda error: out of memory") ||
		strings.Contains(lower, "torch.cuda.outofmemoryerror") ||
		strings.Contains(lower, "insufficient memory") ||
		strings.Contains(lower, "failed to allocate"):
		return adapters.ClassifiedError{
			Class:      adapters.ErrClassInsufficientMemory,
			Summary:    "insufficient RAM or VRAM",
			StderrTail: tail,
		}
	case strings.Contains(lower, "no cuda-capable device") ||
		strings.Contains(lower, "cuda driver version is insufficient") ||
		strings.Contains(lower, "unsupported device") ||
		strings.Contains(lower, "vulkan") && strings.Contains(lower, "not found") ||
		strings.Contains(lower, "hip error"):
		return adapters.ClassifiedError{
			Class:      adapters.ErrClassUnsupportedDevice,
			Summary:    "unsupported or unavailable compute device",
			StderrTail: tail,
		}
	case strings.Contains(lower, "no such file or directory") ||
		strings.Contains(lower, "file not found") ||
		strings.Contains(lower, "cannot open"):
		return adapters.ClassifiedError{
			Class:      adapters.ErrClassModelNotFound,
			Summary:    "model or required file not found",
			StderrTail: tail,
		}
	case strings.Contains(lower, "unrecognized arguments") ||
		strings.Contains(lower, "unknown argument") ||
		strings.Contains(lower, "invalid argument") ||
		strings.Contains(lower, "flag provided but not defined"):
		return adapters.ClassifiedError{
			Class:      adapters.ErrClassInvalidArgs,
			Summary:    "invalid command-line argument",
			StderrTail: tail,
		}
	case strings.Contains(lower, "failed to load model") ||
		strings.Contains(lower, "unknown model architecture") ||
		strings.Contains(lower, "invalid gguf") ||
		strings.Contains(lower, "unsupported model"):
		return adapters.ClassifiedError{
			Class:      adapters.ErrClassIncompatibleWeights,
			Summary:    "incompatible model weights or format",
			StderrTail: tail,
		}
	default:
		summary := "external inference server exited with an error"
		if trimmed := strings.TrimSpace(tail); trimmed == "" {
			summary = "external inference server exited without stderr output"
		}
		return adapters.ClassifiedError{
			Class:      adapters.ErrClassUnknown,
			Summary:    summary,
			StderrTail: tail,
		}
	}
}
