package config

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/BurntSushi/toml"
)

// ExternalEnginesSchemaVersion is the supported schema version for
// external-engines.toml.
const ExternalEnginesSchemaVersion = 1

// ExternalEnginePrefix is the explicit operator namespace for user-defined
// external inference engines (e.g. "external:custom-llama").
const ExternalEnginePrefix = "external:"

// Bounds for external-engines.toml configuration validation.
const (
	MaxExternalEngines            = 128
	MaxExternalEngineNameLen      = 64
	MaxExternalDescriptionLen     = 512
	MaxExternalUpstreamModelLen   = 256
	MaxExternalArgs               = 256
	MaxExternalOptionalArgGroups  = 64
	MaxExternalArgLen             = 4096
	MaxExternalEnvVars            = 128
	MaxExternalEnvValLen          = 8192
	MaxExternalHealthPathLen      = 512
	MaxExternalMemoryMiB          = math.MaxInt64 >> 20
	MinExternalStartupTimeout     = 1 * time.Second
	MaxExternalStartupTimeout     = 30 * time.Minute
	DefaultExternalStartupTimeout = 180 * time.Second
	DefaultExternalHealthPath     = "/health"
)

// ExternalEnginesConfig is the decoded form of
// $XDG_CONFIG_HOME/llm-manager/external-engines.toml.
//
// External engines are operator-managed local executables. They are never
// treated as signed registry packages, never auto-selected under --engine auto,
// and never loaded from model directories or HTTP requests.
type ExternalEnginesConfig struct {
	Schema  int                             `toml:"schema" json:"schema"`
	Engines map[string]ExternalEngineConfig `toml:"engines" json:"engines"`
}

// ExternalEngineConfig defines one user-managed local HTTP inference server.
type ExternalEngineConfig struct {
	Description      string                     `toml:"description,omitempty" json:"description,omitempty"`
	Enabled          *bool                      `toml:"enabled,omitempty" json:"enabled,omitempty"`
	Executable       string                     `toml:"executable" json:"executable"`
	WorkingDirectory string                     `toml:"working_directory,omitempty" json:"working_directory,omitempty"`
	Formats          []string                   `toml:"formats" json:"formats"`
	Backend          string                     `toml:"backend" json:"backend"`
	UpstreamModelID  string                     `toml:"upstream_model_id,omitempty" json:"upstream_model_id,omitempty"`
	Args             []string                   `toml:"args" json:"args"`
	OptionalArgs     []ExternalOptionalArgGroup `toml:"optional_args,omitempty" json:"optional_args,omitempty"`
	Defaults         ExternalEngineDefaults     `toml:"defaults,omitempty" json:"defaults,omitempty"`
	Health           ExternalHealthConfig       `toml:"health,omitempty" json:"health,omitempty"`
	Capabilities     ExternalCapabilitiesConfig `toml:"capabilities,omitempty" json:"capabilities,omitempty"`
	Environment      map[string]string          `toml:"environment,omitempty" json:"environment,omitempty"`
	Resources        ExternalResourcesConfig    `toml:"resources,omitempty" json:"resources,omitempty"`
}

// ExternalOptionalArgGroup declares an argument group appended only when the
// named runtime option or model artifact condition is active.
type ExternalOptionalArgGroup struct {
	When string   `toml:"when" json:"when"`
	Args []string `toml:"args" json:"args"`
}

// ExternalEngineDefaults specifies engine-level default runtime options
// applied below profile, catalog, and explicit CLI options.
type ExternalEngineDefaults struct {
	ContextSize   int  `toml:"context_size,omitempty" json:"context_size,omitempty"`
	GPULayers     *int `toml:"gpu_layers,omitempty" json:"gpu_layers,omitempty"`
	Threads       int  `toml:"threads,omitempty" json:"threads,omitempty"`
	BatchSize     int  `toml:"batch_size,omitempty" json:"batch_size,omitempty"`
	ParallelSlots int  `toml:"parallel_slots,omitempty" json:"parallel_slots,omitempty"`
}

// ExternalHealthConfig defines native HTTP readiness polling against the
// supervisor-assigned loopback endpoint.
type ExternalHealthConfig struct {
	Path           string `toml:"path,omitempty" json:"path,omitempty"`
	ReadyStatus    []int  `toml:"ready_status,omitempty" json:"ready_status,omitempty"`
	LoadingStatus  []int  `toml:"loading_status,omitempty" json:"loading_status,omitempty"`
	StartupTimeout string `toml:"startup_timeout,omitempty" json:"startup_timeout,omitempty"`
}

// ExternalCapabilitiesConfig declares the native HTTP inference routes an
// external engine supports. These are operator assertions, not independently
// verified registry capabilities.
type ExternalCapabilitiesConfig struct {
	ChatCompletions      bool `toml:"chat_completions,omitempty" json:"chat_completions,omitempty"`
	Completions          bool `toml:"completions,omitempty" json:"completions,omitempty"`
	Embeddings           bool `toml:"embeddings,omitempty" json:"embeddings,omitempty"`
	Vision               bool `toml:"vision,omitempty" json:"vision,omitempty"`
	Responses            bool `toml:"responses,omitempty" json:"responses,omitempty"`
	AnthropicMessages    bool `toml:"anthropic_messages,omitempty" json:"anthropic_messages,omitempty"`
	AnthropicCountTokens bool `toml:"anthropic_count_tokens,omitempty" json:"anthropic_count_tokens,omitempty"`
	ImageGenerations     bool `toml:"image_generations,omitempty" json:"image_generations,omitempty"`
	ImageEdits           bool `toml:"image_edits,omitempty" json:"image_edits,omitempty"`
}

// ExternalResourcesConfig declares optional explicit scheduler resource
// requirements and device placement constraints for an external engine.
type ExternalResourcesConfig struct {
	RAMMiB    int64 `toml:"ram_mib,omitempty" json:"ram_mib,omitempty"`
	VRAMMiB   int64 `toml:"vram_mib,omitempty" json:"vram_mib,omitempty"`
	GPUIndex  *int  `toml:"gpu_index,omitempty" json:"gpu_index,omitempty"`
	Exclusive *bool `toml:"exclusive,omitempty" json:"exclusive,omitempty"`
}

// ExternalEngineStatus summarizes configuration, enabled state, and local
// executable/working-directory availability without launching the executable.
type ExternalEngineStatus struct {
	Name               string               `json:"name"`
	Status             string               `json:"status"` // "available" | "disabled" | "missing" | "invalid"
	Enabled            bool                 `json:"enabled"`
	Available          bool                 `json:"available"`
	ExecutablePath     string               `json:"executable"`
	ResolvedExecutable string               `json:"resolved_executable,omitempty"`
	ExecutableSHA256   string               `json:"executable_sha256,omitempty"`
	WorkingDirOK       bool                 `json:"working_dir_ok"`
	Issue              string               `json:"issue,omitempty"`
	Config             ExternalEngineConfig `json:"config"`
}

// Supported external-engine template placeholders.
const (
	PlaceholderHost           = "HOST"
	PlaceholderPort           = "PORT"
	PlaceholderModelPath      = "MODEL_PATH"
	PlaceholderModelDir       = "MODEL_DIR"
	PlaceholderModelID        = "MODEL_ID"
	PlaceholderMMProjPath     = "MMPROJ_PATH"
	PlaceholderContextSize    = "CONTEXT_SIZE"
	PlaceholderGPULayers      = "GPU_LAYERS"
	PlaceholderThreads        = "THREADS"
	PlaceholderBatchSize      = "BATCH_SIZE"
	PlaceholderParallelSlots  = "PARALLEL_SLOTS"
	PlaceholderMainGPU        = "MAIN_GPU"
	PlaceholderTensorSplit    = "TENSOR_SPLIT"
	PlaceholderDraftModelPath = "DRAFT_MODEL_PATH"
)

// SupportedExternalPlaceholders is the ordered allowlist of argument and
// environment template variables.
var SupportedExternalPlaceholders = []string{
	PlaceholderHost,
	PlaceholderPort,
	PlaceholderModelPath,
	PlaceholderModelDir,
	PlaceholderModelID,
	PlaceholderMMProjPath,
	PlaceholderContextSize,
	PlaceholderGPULayers,
	PlaceholderThreads,
	PlaceholderBatchSize,
	PlaceholderParallelSlots,
	PlaceholderMainGPU,
	PlaceholderTensorSplit,
	PlaceholderDraftModelPath,
}

// SupportedExternalOptionalWhen is the ordered allowlist of optional_args
// `when` condition identifiers.
var SupportedExternalOptionalWhen = []string{
	"context_size",
	"gpu_layers",
	"threads",
	"batch_size",
	"parallel_slots",
	"mmproj",
	"main_gpu",
	"tensor_split",
	"draft_model_path",
	"embeddings",
	"vision",
	"flash_attention",
}

var (
	reExternalEngineName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`)
	reExternalEnvName    = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

	validExternalFormats = map[string]bool{
		"gguf":        true,
		"safetensors": true,
	}
	validExternalBackends = map[string]bool{
		"cpu":    true,
		"cuda":   true,
		"vulkan": true,
		"sycl":   true,
		"rocm":   true,
		"metal":  true,
	}
	validExternalPlaceholders = func() map[string]bool {
		m := make(map[string]bool, len(SupportedExternalPlaceholders))
		for _, p := range SupportedExternalPlaceholders {
			m[p] = true
		}
		return m
	}()
	validExternalOptionalWhen = func() map[string]bool {
		m := make(map[string]bool, len(SupportedExternalOptionalWhen))
		for _, w := range SupportedExternalOptionalWhen {
			m[w] = true
		}
		return m
	}()
	reservedExternalNames = map[string]bool{
		"auto":                 true,
		"external":             true,
		"default":              true,
		"none":                 true,
		"all":                  true,
		"llama.cpp":            true,
		"prism-llama.cpp":      true,
		"llamampere":           true,
		"llama-cpp-turboquant": true,
		"ik_llama.cpp":         true,
		"mistral.rs":           true,
		"seppia":               true,
		"vllm":                 true,
		"stable-diffusion.cpp": true,
		"llama-server":         true,
		"ik-llama-server":      true,
		"mistralrs":            true,
		"sd-server":            true,
	}
	forbiddenExternalEnvExact = map[string]bool{
		"HF_TOKEN":               true,
		"HUGGING_FACE_HUB_TOKEN": true,
		"BASH_ENV":               true,
		"ENV":                    true,
		"IFS":                    true,
		"SHELLOPTS":              true,
		"BASHOPTS":               true,
		"CDPATH":                 true,
		"GLOBIGNORE":             true,
		"GCONV_PATH":             true,
		"GETCONF_DIR":            true,
		"HOSTALIASES":            true,
		"LOCALDOMAIN":            true,
		"LOCPATH":                true,
		"MALLOC_TRACE":           true,
		"NIS_PATH":               true,
		"NLSPATH":                true,
		"RESOLV_HOST_CONF":       true,
		"RES_OPTIONS":            true,
		"PYTHONSTARTUP":          true,
		"HTTP_PROXY":             true,
		"HTTPS_PROXY":            true,
		"ALL_PROXY":              true,
		"FTP_PROXY":              true,
	}
	forbiddenExternalEnvPrefixes = []string{
		"LD_",
		"DYLD_",
		"LLMMGR_",
		"LLMGR_",
	}
	sensitiveExternalEnvNeedles = []string{
		"TOKEN",
		"SECRET",
		"PASSWORD",
		"PASSWD",
		"API_KEY",
		"APIKEY",
		"PRIVATE_KEY",
		"BEARER",
		"CREDENTIAL",
		"AUTH",
	}
)

// IsSensitiveExternalEnvKey reports whether an external-engine environment
// variable key looks like a secret or credential (case-insensitive substring
// match across TOKEN, SECRET, PASSWORD, PASSWD, API_KEY, APIKEY, PRIVATE_KEY,
// BEARER, CREDENTIAL, and AUTH).
func IsSensitiveExternalEnvKey(key string) bool {
	upper := strings.ToUpper(strings.TrimSpace(key))
	if upper == "" {
		return false
	}
	for _, needle := range sensitiveExternalEnvNeedles {
		if strings.Contains(upper, needle) {
			return true
		}
	}
	return false
}

// RedactExternalEnv returns a cloned map with values for any sensitive key
// (per IsSensitiveExternalEnvKey) replaced by "<redacted>".
func RedactExternalEnv(env map[string]string) map[string]string {
	if len(env) == 0 {
		return nil
	}
	out := make(map[string]string, len(env))
	for k, v := range env {
		if IsSensitiveExternalEnvKey(k) {
			out[k] = "<redacted>"
		} else {
			out[k] = v
		}
	}
	return out
}

func cloneExternalEngineConfig(def ExternalEngineConfig) ExternalEngineConfig {
	out := def
	if def.Enabled != nil {
		v := *def.Enabled
		out.Enabled = &v
	}
	out.Formats = slices.Clone(def.Formats)
	out.Args = slices.Clone(def.Args)
	if len(def.OptionalArgs) > 0 {
		out.OptionalArgs = make([]ExternalOptionalArgGroup, len(def.OptionalArgs))
		for i, grp := range def.OptionalArgs {
			out.OptionalArgs[i] = ExternalOptionalArgGroup{
				When: grp.When,
				Args: slices.Clone(grp.Args),
			}
		}
	}
	if def.Defaults.GPULayers != nil {
		v := *def.Defaults.GPULayers
		out.Defaults.GPULayers = &v
	}
	out.Health.ReadyStatus = slices.Clone(def.Health.ReadyStatus)
	out.Health.LoadingStatus = slices.Clone(def.Health.LoadingStatus)
	if len(def.Environment) > 0 {
		out.Environment = make(map[string]string, len(def.Environment))
		for k, v := range def.Environment {
			out.Environment[k] = v
		}
	}
	if def.Resources.GPUIndex != nil {
		v := *def.Resources.GPUIndex
		out.Resources.GPUIndex = &v
	}
	if def.Resources.Exclusive != nil {
		v := *def.Resources.Exclusive
		out.Resources.Exclusive = &v
	}
	return out
}

// Sanitized returns a copy of s whose embedded Config is deep-cloned with any
// sensitive environment variable values redacted via RedactExternalEnv.
func (s ExternalEngineStatus) Sanitized() ExternalEngineStatus {
	out := s
	out.Config = cloneExternalEngineConfig(s.Config)
	out.Config.Environment = RedactExternalEnv(s.Config.Environment)
	return out
}

// DefaultExternalEnginesConfig returns an empty schema-v1 configuration.
func DefaultExternalEnginesConfig() ExternalEnginesConfig {
	return ExternalEnginesConfig{
		Schema:  ExternalEnginesSchemaVersion,
		Engines: map[string]ExternalEngineConfig{},
	}
}

// IsExternalEnginePolicy reports whether policy uses the explicit external
// engine namespace ("external:<name>").
func IsExternalEnginePolicy(policy string) bool {
	return strings.HasPrefix(strings.TrimSpace(policy), ExternalEnginePrefix)
}

// ParseExternalEnginePolicy extracts the external engine name from
// "external:<name>". It returns ("", false) when policy does not use the
// external namespace.
func ParseExternalEnginePolicy(policy string) (string, bool) {
	p := strings.TrimSpace(policy)
	if !strings.HasPrefix(p, ExternalEnginePrefix) {
		return "", false
	}
	return strings.TrimSpace(strings.TrimPrefix(p, ExternalEnginePrefix)), true
}

// FormatExternalEnginePolicy formats an external engine identifier in the
// explicit external namespace ("external:<name>").
func FormatExternalEnginePolicy(name string) string {
	return ExternalEnginePrefix + strings.TrimSpace(name)
}

// IsEnabled reports whether the external engine definition is enabled.
// Omitting `enabled` defaults to true.
func (e ExternalEngineConfig) IsEnabled() bool {
	return e.Enabled == nil || *e.Enabled
}

// EffectivePath returns the configured health path or "/health".
func (h ExternalHealthConfig) EffectivePath() string {
	if h.Path == "" {
		return DefaultExternalHealthPath
	}
	return h.Path
}

// EffectiveReadyStatus returns the configured ready HTTP status codes or [200].
func (h ExternalHealthConfig) EffectiveReadyStatus() []int {
	if len(h.ReadyStatus) == 0 {
		return []int{200}
	}
	return slices.Clone(h.ReadyStatus)
}

// EffectiveLoadingStatus returns the configured loading HTTP status codes or [503].
func (h ExternalHealthConfig) EffectiveLoadingStatus() []int {
	if len(h.LoadingStatus) == 0 {
		return []int{503}
	}
	return slices.Clone(h.LoadingStatus)
}

// EffectiveStartupTimeout parses the configured startup timeout or returns the
// default (180s).
func (h ExternalHealthConfig) EffectiveStartupTimeout() (time.Duration, error) {
	if strings.TrimSpace(h.StartupTimeout) == "" {
		return DefaultExternalStartupTimeout, nil
	}
	d, err := time.ParseDuration(strings.TrimSpace(h.StartupTimeout))
	if err != nil {
		return 0, fmt.Errorf("health.startup_timeout %q: %w", h.StartupTimeout, err)
	}
	return d, nil
}

// AnyEnabled reports whether at least one inference endpoint capability is declared.
func (c ExternalCapabilitiesConfig) AnyEnabled() bool {
	return c.ChatCompletions ||
		c.Completions ||
		c.Embeddings ||
		c.Responses ||
		c.AnthropicMessages ||
		c.AnthropicCountTokens ||
		c.ImageGenerations ||
		c.ImageEdits
}

// DeclaredList returns the sorted list of declared capability slugs.
func (c ExternalCapabilitiesConfig) DeclaredList() []string {
	var out []string
	if c.ChatCompletions {
		out = append(out, "chat_completions")
	}
	if c.Completions {
		out = append(out, "completions")
	}
	if c.Embeddings {
		out = append(out, "embeddings")
	}
	if c.Vision {
		out = append(out, "vision")
	}
	if c.Responses {
		out = append(out, "responses")
	}
	if c.AnthropicMessages {
		out = append(out, "anthropic_messages")
	}
	if c.AnthropicCountTokens {
		out = append(out, "anthropic_count_tokens")
	}
	if c.ImageGenerations {
		out = append(out, "image_generations")
	}
	if c.ImageEdits {
		out = append(out, "image_edits")
	}
	return out
}

// LoadExternalEngines reads and validates external-engines.toml. An absent
// file returns an empty schema-1 configuration and no error.
func LoadExternalEngines(path string) (ExternalEnginesConfig, error) {
	cfg := DefaultExternalEnginesConfig()
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return cfg, nil
		}
		return ExternalEnginesConfig{}, fmt.Errorf("config: read %s: %w", path, err)
	}
	if err := detectDuplicateExternalEngineTables(data); err != nil {
		return ExternalEnginesConfig{}, fmt.Errorf("config: %s: %w", path, err)
	}
	// Reset Schema to 0 before decoding so a file omitting `schema = 1` fails
	// loudly instead of inheriting the default.
	cfg.Schema = 0
	md, err := toml.Decode(string(data), &cfg)
	if err != nil {
		return ExternalEnginesConfig{}, fmt.Errorf("config: parse %s: %w", path, err)
	}
	if undecoded := md.Undecoded(); len(undecoded) > 0 {
		keys := make([]string, 0, len(undecoded))
		for _, k := range undecoded {
			keys = append(keys, k.String())
		}
		sort.Strings(keys)
		return ExternalEnginesConfig{}, fmt.Errorf("config: %s: unknown keys: %v", path, keys)
	}
	if cfg.Engines == nil {
		cfg.Engines = map[string]ExternalEngineConfig{}
	}
	if err := cfg.Validate(); err != nil {
		return ExternalEnginesConfig{}, fmt.Errorf("config: %s: %w", path, err)
	}
	return cfg, nil
}

// SaveExternalEngines validates and atomically writes external-engines.toml
// with private (0600) permissions.
func SaveExternalEngines(path string, cfg ExternalEnginesConfig) error {
	if cfg.Schema == 0 {
		cfg.Schema = ExternalEnginesSchemaVersion
	}
	if cfg.Engines == nil {
		cfg.Engines = map[string]ExternalEngineConfig{}
	}
	if err := cfg.Validate(); err != nil {
		return fmt.Errorf("config: %w", err)
	}
	var buf bytes.Buffer
	if err := toml.NewEncoder(&buf).Encode(cfg); err != nil {
		return fmt.Errorf("config: encode external-engines.toml: %w", err)
	}
	return WriteFileAtomicMode("config", path, buf.Bytes(), 0o600)
}

// SortedNames returns configured external engine names in deterministic order.
func (c ExternalEnginesConfig) SortedNames() []string {
	names := make([]string, 0, len(c.Engines))
	for name := range c.Engines {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// Validate checks the full external-engines.toml document.
func (c ExternalEnginesConfig) Validate() error {
	if c.Schema != ExternalEnginesSchemaVersion {
		return fmt.Errorf("unsupported schema version %d (want %d)", c.Schema, ExternalEnginesSchemaVersion)
	}
	if len(c.Engines) > MaxExternalEngines {
		return fmt.Errorf("too many external engines (%d > max %d)", len(c.Engines), MaxExternalEngines)
	}
	seenLower := make(map[string]string, len(c.Engines))
	for _, name := range c.SortedNames() {
		lower := strings.ToLower(name)
		if prev, dup := seenLower[lower]; dup {
			return fmt.Errorf("engine %q: duplicate external engine identifier (conflicts with %q)", name, prev)
		}
		seenLower[lower] = name
		if err := ValidateExternalEngine(name, c.Engines[name]); err != nil {
			return err
		}
	}
	return nil
}

// ValidateExternalEngineName validates one external engine identifier.
func ValidateExternalEngineName(name string) error {
	if name == "" {
		return errors.New("external engine name is empty")
	}
	if len(name) > MaxExternalEngineNameLen {
		return fmt.Errorf("external engine name %q exceeds %d characters", name, MaxExternalEngineNameLen)
	}
	if !reExternalEngineName.MatchString(name) {
		return fmt.Errorf("external engine name %q must match ^[A-Za-z0-9][A-Za-z0-9._-]*$", name)
	}
	if reservedExternalNames[strings.ToLower(name)] {
		return fmt.Errorf("external engine name %q is reserved and collides with managed engine identifiers", name)
	}
	return nil
}

// ValidateExternalEngine validates one external engine definition without
// touching the filesystem or launching the executable.
func ValidateExternalEngine(name string, def ExternalEngineConfig) error {
	if err := ValidateExternalEngineName(name); err != nil {
		return err
	}
	errf := func(field, format string, args ...any) error {
		return fmt.Errorf("engine %q: %s: %s", name, field, fmt.Sprintf(format, args...))
	}

	if len(def.Description) > MaxExternalDescriptionLen {
		return errf("description", "exceeds %d characters", MaxExternalDescriptionLen)
	}
	if hasInvalidControlChars(def.Description) {
		return errf("description", "contains control characters")
	}

	if err := validateExternalAbsPath(def.Executable); err != nil {
		return errf("executable", "%v", err)
	}
	if def.WorkingDirectory != "" {
		if err := validateExternalAbsPath(def.WorkingDirectory); err != nil {
			return errf("working_directory", "%v", err)
		}
	}

	if len(def.Formats) == 0 {
		return errf("formats", "must declare at least one model format (gguf, safetensors)")
	}
	seenFmt := make(map[string]bool, len(def.Formats))
	hasGGUF := false
	hasSafetensors := false
	for _, f := range def.Formats {
		if !validExternalFormats[f] {
			return errf("formats", "unsupported format %q (supported: gguf, safetensors)", f)
		}
		if seenFmt[f] {
			return errf("formats", "duplicate format %q", f)
		}
		seenFmt[f] = true
		if f == "gguf" {
			hasGGUF = true
		}
		if f == "safetensors" {
			hasSafetensors = true
		}
	}

	if !validExternalBackends[def.Backend] {
		return errf("backend", "unsupported backend %q (supported: cpu, cuda, vulkan, sycl, rocm, metal)", def.Backend)
	}

	if len(def.UpstreamModelID) > MaxExternalUpstreamModelLen {
		return errf("upstream_model_id", "exceeds %d characters", MaxExternalUpstreamModelLen)
	}
	if hasInvalidControlChars(def.UpstreamModelID) {
		return errf("upstream_model_id", "contains control characters")
	}

	if len(def.Args) > MaxExternalArgs {
		return errf("args", "too many arguments (%d > max %d)", len(def.Args), MaxExternalArgs)
	}
	if len(def.OptionalArgs) > MaxExternalOptionalArgGroups {
		return errf("optional_args", "too many groups (%d > max %d)", len(def.OptionalArgs), MaxExternalOptionalArgGroups)
	}

	requiredPlaceholders := map[string]bool{}
	for i, arg := range def.Args {
		if len(arg) > MaxExternalArgLen {
			return errf("args", "arg[%d] exceeds %d bytes", i, MaxExternalArgLen)
		}
		if strings.ContainsRune(arg, 0) {
			return errf("args", "arg[%d] contains NUL byte", i)
		}
		vars, err := ParseExternalTemplatePlaceholders(arg)
		if err != nil {
			return errf("args", "arg[%d]: %v", i, err)
		}
		for _, v := range vars {
			requiredPlaceholders[v] = true
		}
	}

	totalOptArgs := 0
	for i, grp := range def.OptionalArgs {
		if !validExternalOptionalWhen[grp.When] {
			return errf("optional_args", "group[%d]: unsupported when condition %q (supported: %s)",
				i, grp.When, strings.Join(SupportedExternalOptionalWhen, ", "))
		}
		if len(grp.Args) == 0 {
			return errf("optional_args", "group[%d] (%s): args must not be empty", i, grp.When)
		}
		totalOptArgs += len(grp.Args)
		if totalOptArgs > MaxExternalArgs {
			return errf("optional_args", "total optional arguments exceed max %d", MaxExternalArgs)
		}
		for j, arg := range grp.Args {
			if len(arg) > MaxExternalArgLen {
				return errf("optional_args", "group[%d].args[%d] exceeds %d bytes", i, j, MaxExternalArgLen)
			}
			if strings.ContainsRune(arg, 0) {
				return errf("optional_args", "group[%d].args[%d] contains NUL byte", i, j)
			}
			if _, err := ParseExternalTemplatePlaceholders(arg); err != nil {
				return errf("optional_args", "group[%d].args[%d]: %v", i, j, err)
			}
		}
	}

	if len(def.Environment) > MaxExternalEnvVars {
		return errf("environment", "too many variables (%d > max %d)", len(def.Environment), MaxExternalEnvVars)
	}
	envKeys := make([]string, 0, len(def.Environment))
	for k := range def.Environment {
		envKeys = append(envKeys, k)
	}
	sort.Strings(envKeys)
	for _, k := range envKeys {
		v := def.Environment[k]
		if err := ValidateExternalEnvVar(k, v); err != nil {
			return errf("environment", "%v", err)
		}
		vars, err := ParseExternalTemplatePlaceholders(v)
		if err != nil {
			return errf("environment", "%s: %v", k, err)
		}
		for _, p := range vars {
			requiredPlaceholders[p] = true
		}
	}

	if !requiredPlaceholders[PlaceholderHost] {
		return errf("args", "must reference ${HOST} in args or environment so the server binds the supervisor-assigned loopback host")
	}
	if !requiredPlaceholders[PlaceholderPort] {
		return errf("args", "must reference ${PORT} in args or environment so the server binds the supervisor-assigned port")
	}
	if !requiredPlaceholders[PlaceholderModelPath] && !requiredPlaceholders[PlaceholderModelDir] {
		return errf("args", "must reference ${MODEL_PATH} or ${MODEL_DIR} in args or environment")
	}
	if hasSafetensors && !hasGGUF && requiredPlaceholders[PlaceholderModelPath] && !requiredPlaceholders[PlaceholderModelDir] {
		return errf("args", "safetensors-only engine uses ${MODEL_PATH} without ${MODEL_DIR}; safetensors snapshots require ${MODEL_DIR}")
	}

	if err := validateExternalDefaults(def.Backend, def.Defaults); err != nil {
		return errf("defaults", "%v", err)
	}
	if err := validateExternalHealth(def.Health); err != nil {
		return errf("health", "%v", err)
	}
	if err := validateExternalCapabilities(def.Capabilities); err != nil {
		return errf("capabilities", "%v", err)
	}
	if err := validateExternalResources(def.Backend, def.Resources, def.Environment); err != nil {
		return errf("resources", "%v", err)
	}
	return nil
}

func validateExternalAbsPath(p string) error {
	if p == "" {
		return errors.New("must not be empty")
	}
	if hasInvalidControlChars(p) {
		return errors.New("contains control characters")
	}
	if !filepath.IsAbs(p) {
		return fmt.Errorf("%q must be an absolute path", p)
	}
	if filepath.Clean(p) != p {
		return fmt.Errorf("%q must be a clean canonical absolute path (no '..' or redundant separators)", p)
	}
	return nil
}

func hasInvalidControlChars(s string) bool {
	return strings.IndexFunc(s, func(r rune) bool {
		return r == 0 || unicode.IsControl(r)
	}) >= 0
}

// ValidateExternalEnvVar validates one environment variable name and value,
// rejecting invalid identifiers, control characters, sensitive/secret keys,
// and forbidden loader or internal overrides.
func ValidateExternalEnvVar(name, val string) error {
	if !reExternalEnvName.MatchString(name) {
		return fmt.Errorf("invalid environment variable name %q (must match ^[A-Za-z_][A-Za-z0-9_]*$)", name)
	}
	upper := strings.ToUpper(name)
	if forbiddenExternalEnvExact[upper] {
		return fmt.Errorf("environment variable %q is forbidden", name)
	}
	for _, prefix := range forbiddenExternalEnvPrefixes {
		if strings.HasPrefix(upper, prefix) {
			return fmt.Errorf("environment variable %q is forbidden (%s* overrides are not permitted)", name, prefix)
		}
	}
	if IsSensitiveExternalEnvKey(name) {
		return fmt.Errorf("environment variable %q appears to hold a secret or credential; do not persist secrets in external-engines.toml", name)
	}
	if len(val) > MaxExternalEnvValLen {
		return fmt.Errorf("environment variable %q value exceeds %d bytes", name, MaxExternalEnvValLen)
	}
	if hasInvalidControlChars(val) {
		return fmt.Errorf("environment variable %q value contains control characters", name)
	}
	return nil
}

// ParseExternalTemplatePlaceholders validates every `${...}` placeholder in s
// and returns the list of referenced placeholder names in order.
//
// Literal shell metacharacters (spaces, quotes, `;`, `|`, `&`, `$(...)`, `$foo`
// without `{`) remain literal text and are never interpreted by a shell.
// Any `${` sequence must be a well-formed `${KNOWN_NAME}` token.
func ParseExternalTemplatePlaceholders(s string) ([]string, error) {
	var found []string
	for i := 0; i < len(s); i++ {
		if s[i] == '$' && i+1 < len(s) && s[i+1] == '{' {
			end := strings.IndexByte(s[i+2:], '}')
			if end < 0 {
				return nil, fmt.Errorf("malformed placeholder: unclosed '${' in %q", s)
			}
			name := s[i+2 : i+2+end]
			if name == "" {
				return nil, fmt.Errorf("malformed placeholder: empty '${}' in %q", s)
			}
			if strings.ContainsAny(name, "${} \t\r\n") {
				return nil, fmt.Errorf("malformed placeholder ${%s} in %q", name, s)
			}
			if !validExternalPlaceholders[name] {
				return nil, fmt.Errorf("unknown placeholder ${%s} (supported: %s)",
					name, strings.Join(SupportedExternalPlaceholders, ", "))
			}
			found = append(found, name)
			i = i + 2 + end
		}
	}
	return found, nil
}

func validateExternalDefaults(backend string, d ExternalEngineDefaults) error {
	if d.ContextSize < 0 {
		return fmt.Errorf("context_size %d must be >= 0", d.ContextSize)
	}
	if d.Threads < 0 {
		return fmt.Errorf("threads %d must be >= 0", d.Threads)
	}
	if d.BatchSize < 0 {
		return fmt.Errorf("batch_size %d must be >= 0", d.BatchSize)
	}
	if d.ParallelSlots < 0 {
		return fmt.Errorf("parallel_slots %d must be >= 0", d.ParallelSlots)
	}
	if d.GPULayers != nil {
		if *d.GPULayers < -1 {
			return fmt.Errorf("gpu_layers %d must be >= -1", *d.GPULayers)
		}
		if backend == "cpu" && *d.GPULayers != 0 {
			return fmt.Errorf("gpu_layers %d conflicts with cpu backend", *d.GPULayers)
		}
	}
	return nil
}

func validateExternalHealth(h ExternalHealthConfig) error {
	p := h.EffectivePath()
	if len(p) > MaxExternalHealthPathLen {
		return fmt.Errorf("path exceeds %d characters", MaxExternalHealthPathLen)
	}
	if !strings.HasPrefix(p, "/") {
		return fmt.Errorf("path %q must be a relative HTTP path starting with '/'", p)
	}
	if strings.HasPrefix(p, "//") || strings.Contains(p, "://") {
		return fmt.Errorf("path %q must be a relative path, not an absolute URL or alternate host", p)
	}
	if strings.ContainsAny(p, " \t\r\n\\#") || hasInvalidControlChars(p) {
		return fmt.Errorf("path %q contains invalid characters", p)
	}
	pathPart, _, _ := strings.Cut(p, "?")
	for _, seg := range strings.Split(pathPart, "/") {
		if seg == ".." {
			return fmt.Errorf("path %q must not contain '..' segments", p)
		}
	}

	ready := h.EffectiveReadyStatus()
	loading := h.EffectiveLoadingStatus()
	readySet := make(map[int]bool, len(ready))
	for _, code := range ready {
		if code < 100 || code > 599 {
			return fmt.Errorf("ready_status %d must be a valid HTTP status code (100-599)", code)
		}
		if code >= 300 && code <= 399 {
			return fmt.Errorf("ready_status %d cannot be an HTTP 3xx redirect status (redirects are not followed)", code)
		}
		readySet[code] = true
	}
	for _, code := range loading {
		if code < 100 || code > 599 {
			return fmt.Errorf("loading_status %d must be a valid HTTP status code (100-599)", code)
		}
		if code >= 300 && code <= 399 {
			return fmt.Errorf("loading_status %d cannot be an HTTP 3xx redirect status (redirects are not followed)", code)
		}
		if readySet[code] {
			return fmt.Errorf("status code %d cannot appear in both ready_status and loading_status", code)
		}
	}
	d, err := h.EffectiveStartupTimeout()
	if err != nil {
		return err
	}
	if d < MinExternalStartupTimeout || d > MaxExternalStartupTimeout {
		return fmt.Errorf("startup_timeout %s must be between %s and %s",
			d, MinExternalStartupTimeout, MaxExternalStartupTimeout)
	}
	return nil
}

func validateExternalCapabilities(c ExternalCapabilitiesConfig) error {
	if !c.AnyEnabled() {
		return errors.New("must declare at least one supported endpoint capability")
	}
	if c.Vision && !c.ChatCompletions && !c.Completions && !c.Responses && !c.AnthropicMessages {
		return errors.New("vision requires at least one generation endpoint (chat_completions, completions, responses, or anthropic_messages)")
	}
	return nil
}

func validateExternalResources(backend string, r ExternalResourcesConfig, env map[string]string) error {
	if r.RAMMiB < 0 {
		return fmt.Errorf("ram_mib %d must be >= 0", r.RAMMiB)
	}
	if r.RAMMiB > MaxExternalMemoryMiB {
		return fmt.Errorf("ram_mib %d exceeds maximum %d", r.RAMMiB, MaxExternalMemoryMiB)
	}
	if r.VRAMMiB < 0 {
		return fmt.Errorf("vram_mib %d must be >= 0", r.VRAMMiB)
	}
	if r.VRAMMiB > MaxExternalMemoryMiB {
		return fmt.Errorf("vram_mib %d exceeds maximum %d", r.VRAMMiB, MaxExternalMemoryMiB)
	}
	if r.GPUIndex != nil {
		if *r.GPUIndex < 0 {
			return fmt.Errorf("gpu_index %d must be >= 0", *r.GPUIndex)
		}
		if backend == "cpu" {
			return fmt.Errorf("gpu_index %d conflicts with cpu backend", *r.GPUIndex)
		}
	}
	if backend == "cpu" && r.VRAMMiB > 0 {
		return fmt.Errorf("vram_mib %d conflicts with cpu backend", r.VRAMMiB)
	}
	if r.GPUIndex != nil {
		want := strconv.Itoa(*r.GPUIndex)
		for _, envKey := range deviceVisibilityEnvVars(backend) {
			if raw, ok := env[envKey]; ok {
				trimmed := strings.TrimSpace(raw)
				if trimmed != "" && trimmed != "${"+PlaceholderMainGPU+"}" && trimmed != want {
					return fmt.Errorf("gpu_index %d conflicts with environment.%s=%q", *r.GPUIndex, envKey, raw)
				}
			}
		}
	}
	return nil
}

func deviceVisibilityEnvVars(backend string) []string {
	switch backend {
	case "cuda":
		return []string{"CUDA_VISIBLE_DEVICES"}
	case "rocm":
		return []string{"HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"}
	case "sycl":
		return []string{"ZE_AFFINITY_MASK"}
	default:
		return nil
	}
}

// InspectExternalEngine checks local executable and working-directory
// availability for one validated external engine definition without executing
// the binary.
func InspectExternalEngine(name string, def ExternalEngineConfig) ExternalEngineStatus {
	sanitizedCfg := cloneExternalEngineConfig(def)
	sanitizedCfg.Environment = RedactExternalEnv(def.Environment)
	st := ExternalEngineStatus{
		Name:           name,
		Enabled:        def.IsEnabled(),
		ExecutablePath: def.Executable,
		WorkingDirOK:   true,
		Config:         sanitizedCfg,
	}
	if err := ValidateExternalEngine(name, def); err != nil {
		st.Status = "invalid"
		st.Issue = err.Error()
		return st
	}
	if !def.IsEnabled() {
		st.Status = "disabled"
		return st
	}
	info, err := os.Stat(def.Executable)
	if err != nil {
		st.Status = "missing"
		if errors.Is(err, os.ErrNotExist) {
			st.Issue = fmt.Sprintf("executable not found: %s", def.Executable)
		} else {
			st.Issue = fmt.Sprintf("stat executable %s: %v", def.Executable, err)
		}
		return st
	}
	if !info.Mode().IsRegular() {
		st.Status = "missing"
		st.Issue = fmt.Sprintf("executable %s is not a regular file", def.Executable)
		return st
	}
	if info.Mode().Perm()&0o111 == 0 {
		st.Status = "missing"
		st.Issue = fmt.Sprintf("executable %s is not executable", def.Executable)
		return st
	}
	if resolved, err := filepath.EvalSymlinks(def.Executable); err == nil {
		st.ResolvedExecutable = resolved
	}
	if def.WorkingDirectory != "" {
		wdInfo, wdErr := os.Stat(def.WorkingDirectory)
		if wdErr != nil || !wdInfo.IsDir() {
			st.WorkingDirOK = false
			st.Status = "missing"
			if wdErr != nil {
				st.Issue = fmt.Sprintf("working directory %s: %v", def.WorkingDirectory, wdErr)
			} else {
				st.Issue = fmt.Sprintf("working directory %s is not a directory", def.WorkingDirectory)
			}
			return st
		}
	}
	if sum, err := hashFileSHA256(def.Executable); err == nil {
		st.ExecutableSHA256 = sum
	}
	st.Available = true
	st.Status = "available"
	return st
}

// HashExternalExecutable computes the lowercase hex SHA-256 of an executable
// regular file after verifying it exists and has execute permissions.
func HashExternalExecutable(path string) (sha256Hex string, resolvedPath string, err error) {
	if err := validateExternalAbsPath(path); err != nil {
		return "", "", fmt.Errorf("external executable: %w", err)
	}
	info, err := os.Stat(path)
	if err != nil {
		return "", "", fmt.Errorf("external executable %s: %w", path, err)
	}
	if !info.Mode().IsRegular() {
		return "", "", fmt.Errorf("external executable %s is not a regular file", path)
	}
	if info.Mode().Perm()&0o111 == 0 {
		return "", "", fmt.Errorf("external executable %s is not executable", path)
	}
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		return "", "", fmt.Errorf("resolve external executable %s: %w", path, err)
	}
	sum, err := hashFileSHA256(path)
	if err != nil {
		return "", "", err
	}
	return sum, resolved, nil
}

func hashFileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", fmt.Errorf("open %s: %w", path, err)
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", fmt.Errorf("hash %s: %w", path, err)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// CanonicalConfigDigest returns a deterministic lowercase hex SHA-256 over all
// behavior-affecting fields of an external engine definition. Map ordering
// does not affect the digest, and ephemeral runtime values (such as ports) are
// excluded.
func CanonicalConfigDigest(name string, def ExternalEngineConfig) string {
	h := sha256.New()
	writeDigestStr(h, "domain", "llmmgr-external-engine-config-v1")
	writeDigestStr(h, "name", name)
	writeDigestStr(h, "executable", def.Executable)
	writeDigestStr(h, "working_directory", def.WorkingDirectory)
	writeDigestStr(h, "backend", def.Backend)
	writeDigestStr(h, "upstream_model_id", def.UpstreamModelID)

	fmts := slices.Clone(def.Formats)
	sort.Strings(fmts)
	writeDigestInt(h, "formats_len", len(fmts))
	for i, f := range fmts {
		writeDigestStr(h, fmt.Sprintf("format_%d", i), f)
	}

	writeDigestInt(h, "args_len", len(def.Args))
	for i, a := range def.Args {
		writeDigestStr(h, fmt.Sprintf("arg_%d", i), a)
	}

	writeDigestInt(h, "opt_args_len", len(def.OptionalArgs))
	for i, g := range def.OptionalArgs {
		writeDigestStr(h, fmt.Sprintf("opt_%d_when", i), g.When)
		writeDigestInt(h, fmt.Sprintf("opt_%d_len", i), len(g.Args))
		for j, a := range g.Args {
			writeDigestStr(h, fmt.Sprintf("opt_%d_arg_%d", i, j), a)
		}
	}

	writeDigestInt(h, "def_ctx", def.Defaults.ContextSize)
	writeDigestInt(h, "def_threads", def.Defaults.Threads)
	writeDigestInt(h, "def_batch", def.Defaults.BatchSize)
	writeDigestInt(h, "def_slots", def.Defaults.ParallelSlots)
	if def.Defaults.GPULayers == nil {
		writeDigestStr(h, "def_gpu_layers", "unset")
	} else {
		writeDigestInt(h, "def_gpu_layers", *def.Defaults.GPULayers)
	}

	writeDigestStr(h, "health_path", def.Health.EffectivePath())
	ready := def.Health.EffectiveReadyStatus()
	sort.Ints(ready)
	writeDigestInt(h, "health_ready_len", len(ready))
	for i, code := range ready {
		writeDigestInt(h, fmt.Sprintf("health_ready_%d", i), code)
	}
	loading := def.Health.EffectiveLoadingStatus()
	sort.Ints(loading)
	writeDigestInt(h, "health_loading_len", len(loading))
	for i, code := range loading {
		writeDigestInt(h, fmt.Sprintf("health_loading_%d", i), code)
	}
	if d, err := def.Health.EffectiveStartupTimeout(); err == nil {
		writeDigestStr(h, "health_timeout", d.String())
	} else {
		writeDigestStr(h, "health_timeout", def.Health.StartupTimeout)
	}

	caps := def.Capabilities.DeclaredList()
	writeDigestInt(h, "caps_len", len(caps))
	for i, c := range caps {
		writeDigestStr(h, fmt.Sprintf("cap_%d", i), c)
	}

	envKeys := make([]string, 0, len(def.Environment))
	for k := range def.Environment {
		envKeys = append(envKeys, k)
	}
	sort.Strings(envKeys)
	writeDigestInt(h, "env_len", len(envKeys))
	for _, k := range envKeys {
		writeDigestStr(h, "env_k", k)
		writeDigestStr(h, "env_v", def.Environment[k])
	}

	writeDigestStr(h, "res_ram", strconv.FormatInt(def.Resources.RAMMiB, 10))
	writeDigestStr(h, "res_vram", strconv.FormatInt(def.Resources.VRAMMiB, 10))
	if def.Resources.GPUIndex == nil {
		writeDigestStr(h, "res_gpu_index", "unset")
	} else {
		writeDigestInt(h, "res_gpu_index", *def.Resources.GPUIndex)
	}
	if def.Resources.Exclusive == nil {
		writeDigestStr(h, "res_exclusive", "unset")
	} else if *def.Resources.Exclusive {
		writeDigestStr(h, "res_exclusive", "true")
	} else {
		writeDigestStr(h, "res_exclusive", "false")
	}

	return hex.EncodeToString(h.Sum(nil))
}

// CanonicalIdentityDigest computes the stable 64-char hex workload engine
// identity digest for an external engine instance, combining the executable
// content digest, canonical executable path, resolved symlink path, and full
// canonical configuration digest.
func CanonicalIdentityDigest(name string, def ExternalEngineConfig, execSHA256, resolvedExecPath string) string {
	h := sha256.New()
	writeDigestStr(h, "domain", "llmmgr-external-engine-identity-v1")
	writeDigestStr(h, "config_digest", CanonicalConfigDigest(name, def))
	writeDigestStr(h, "executable_sha256", execSHA256)
	writeDigestStr(h, "resolved_executable", resolvedExecPath)
	return hex.EncodeToString(h.Sum(nil))
}

func writeDigestStr(h io.Writer, key, val string) {
	_, _ = fmt.Fprintf(h, "%s=%d:%s\n", key, len(val), val)
}

func writeDigestInt(h io.Writer, key string, val int) {
	_, _ = fmt.Fprintf(h, "%s=%d\n", key, val)
}

// detectDuplicateExternalEngineTables scans raw TOML bytes for duplicate
// `[engines.<name>]` table headers (which BurntSushi/toml otherwise merges or
// overwrites silently).
func detectDuplicateExternalEngineTables(data []byte) error {
	seen := map[string]int{}
	lines := strings.Split(string(data), "\n")
	inMultilineBasic := false
	inMultilineLiteral := false
	for idx, rawLine := range lines {
		line := strings.TrimSpace(rawLine)
		if inMultilineBasic {
			if strings.Contains(line, `"""`) {
				inMultilineBasic = false
			}
			continue
		}
		if inMultilineLiteral {
			if strings.Contains(line, `'''`) {
				inMultilineLiteral = false
			}
			continue
		}
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		// Track multiline strings started on non-header lines.
		if !strings.HasPrefix(line, "[") {
			if strings.Count(line, `"""`)%2 == 1 {
				inMultilineBasic = true
			} else if strings.Count(line, `'''`)%2 == 1 {
				inMultilineLiteral = true
			}
			continue
		}
		// Array-of-tables headers like [[engines.foo.optional_args]] can repeat legitimately.
		if strings.HasPrefix(line, "[[") {
			continue
		}
		end := strings.IndexByte(line, ']')
		if end <= 1 {
			continue
		}
		header := strings.TrimSpace(line[1:end])
		parts, err := splitTOMLTableHeader(header)
		if err != nil || len(parts) != 2 || parts[0] != "engines" {
			continue
		}
		name := parts[1]
		if prevLine, exists := seen[name]; exists {
			return fmt.Errorf("duplicate external engine %q (line %d conflicts with line %d)", name, idx+1, prevLine)
		}
		seen[name] = idx + 1
	}
	return nil
}

func splitTOMLTableHeader(header string) ([]string, error) {
	var parts []string
	var cur strings.Builder
	inQuote := byte(0)
	escaped := false
	hasToken := false
	for i := 0; i < len(header); i++ {
		ch := header[i]
		if inQuote != 0 {
			if inQuote == '"' && escaped {
				cur.WriteByte(ch)
				escaped = false
				continue
			}
			if inQuote == '"' && ch == '\\' {
				escaped = true
				continue
			}
			if ch == inQuote {
				inQuote = 0
				continue
			}
			cur.WriteByte(ch)
			continue
		}
		switch ch {
		case '"', '\'':
			inQuote = ch
			hasToken = true
		case '.':
			parts = append(parts, strings.TrimSpace(cur.String()))
			cur.Reset()
			hasToken = false
		case ' ', '\t':
			// Skip whitespace around dots.
		default:
			cur.WriteByte(ch)
			hasToken = true
		}
	}
	if inQuote != 0 {
		return nil, errors.New("unclosed quote in table header")
	}
	if hasToken || len(parts) > 0 {
		parts = append(parts, strings.TrimSpace(cur.String()))
	}
	return parts, nil
}
