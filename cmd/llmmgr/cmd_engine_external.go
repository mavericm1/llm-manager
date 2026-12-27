package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"

	internalapp "github.com/mavericm1/llm-manager/internal/app"
	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
	"github.com/mavericm1/llm-manager/internal/modelstore"
)

const externalCapabilitiesNote = "operator-declared assertions from external-engines.toml; not independently verified by llm-manager"

// engineExternalHelpText is the structured `llmmgr engine external --help`
// usage printed to stdout (exit 0).
const engineExternalHelpText = `llmmgr engine external — inspect and validate operator-configured external inference engines

Usage:
  llmmgr engine external <subcommand> [options]

Subcommands:
  list               List configured external engines and local executable status
  show               Show detailed configuration, executable digest, and scheduling policy for one engine
  validate           Validate external-engines.toml and check local executable availability
  explain            Dry-run external engine workload resolution and command generation without launching

Run "llmmgr engine external <subcommand> --help" for subcommand-specific options.
`

// engineExternalCommand dispatches `llmmgr engine external <subcommand>`.
func engineExternalCommand(app *App, args []string) int {
	if parentHelpRequested(args) {
		_, _ = fmt.Fprint(app.Stdout, engineExternalHelpText)
		return 0
	}
	if len(args) == 0 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine external: a subcommand is required (list, show, validate, explain)")
		return 2
	}
	switch args[0] {
	case "list":
		return engineExternalListCommand(app, args[1:])
	case "show":
		return engineExternalShowCommand(app, args[1:])
	case "validate":
		return engineExternalValidateCommand(app, args[1:])
	case "explain":
		return engineExternalExplainCommand(app, args[1:])
	default:
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr engine external: unknown subcommand %q\n", args[0])
		return 2
	}
}

type externalEngineListJSON struct {
	Name               string   `json:"name"`
	Policy             string   `json:"policy"`
	Backend            string   `json:"backend"`
	Formats            []string `json:"formats"`
	Status             string   `json:"status"`
	Enabled            bool     `json:"enabled"`
	Available          bool     `json:"available"`
	Executable         string   `json:"executable"`
	ResolvedExecutable string   `json:"resolved_executable,omitempty"`
	ExecutableSHA256   string   `json:"executable_sha256,omitempty"`
	ConfigDigest       string   `json:"config_digest"`
	WorkingDirOK       bool     `json:"working_dir_ok"`
	Issue              string   `json:"issue,omitempty"`
	Description        string   `json:"description,omitempty"`
}

// engineExternalListCommand implements `llmmgr engine external list [--json]`.
// It inspects external-engines.toml and local executable metadata without ever
// executing any external binary.
func engineExternalListCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine external list", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	asJSON := fs.Bool("json", false, "print configured external engines as a JSON array")
	fs.Usage = func() {
		_, _ = fmt.Fprintf(fs.Output(), "usage: llmmgr engine external list [options]\n\noptions:\n")
		fs.PrintDefaults()
	}
	if flagHelpRequested(args) {
		fs.SetOutput(app.Stdout)
		fs.Usage()
		return 0
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 0 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine external list: takes no positional arguments")
		fs.Usage()
		return 2
	}

	cfgPath := app.BasePaths().ExternalEnginesFile()
	cfg, err := config.LoadExternalEngines(cfgPath)
	if err != nil {
		return fail(app, err)
	}

	names := cfg.SortedNames()
	rows := make([]externalEngineListJSON, 0, len(names))
	for _, name := range names {
		def := cfg.Engines[name]
		st := config.InspectExternalEngine(name, def)
		rows = append(rows, externalEngineListJSON{
			Name:               name,
			Policy:             config.FormatExternalEnginePolicy(name),
			Backend:            def.Backend,
			Formats:            def.Formats,
			Status:             st.Status,
			Enabled:            st.Enabled,
			Available:          st.Available,
			Executable:         st.ExecutablePath,
			ResolvedExecutable: st.ResolvedExecutable,
			ExecutableSHA256:   st.ExecutableSHA256,
			ConfigDigest:       config.CanonicalConfigDigest(name, def),
			WorkingDirOK:       st.WorkingDirOK,
			Issue:              st.Issue,
			Description:        def.Description,
		})
	}

	if *asJSON {
		if err := writeJSON(app.Stdout, rows); err != nil {
			return fail(app, err)
		}
		return 0
	}
	if len(rows) == 0 {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: no external engines configured in %s\n", cfgPath)
		return 0
	}
	_, _ = fmt.Fprintf(app.Stdout, "%-20s %-10s %-18s %-10s %s\n",
		"NAME", "BACKEND", "FORMATS", "STATUS", "EXECUTABLE")
	for _, r := range rows {
		_, _ = fmt.Fprintf(app.Stdout, "%-20s %-10s %-18s %-10s %s\n",
			r.Name, r.Backend, orDash(strings.Join(r.Formats, ",")), r.Status, r.Executable)
		if r.Issue != "" {
			_, _ = fmt.Fprintf(app.Stdout, "  issue: %s\n", r.Issue)
		}
	}
	return 0
}

type externalEngineShowJSON struct {
	ConfigPath           string                           `json:"config_path"`
	Name                 string                           `json:"name"`
	Policy               string                           `json:"policy"`
	Description          string                           `json:"description,omitempty"`
	Status               config.ExternalEngineStatus      `json:"status"`
	ConfigDigest         string                           `json:"config_digest"`
	IdentityDigest       string                           `json:"identity_digest,omitempty"`
	Backend              string                           `json:"backend"`
	Formats              []string                         `json:"formats"`
	WorkingDirectory     string                           `json:"working_directory,omitempty"`
	UpstreamModelID      string                           `json:"upstream_model_id,omitempty"`
	DeclaredCapabilities []string                         `json:"declared_capabilities"`
	CapabilitiesNote     string                           `json:"capabilities_note"`
	HealthPath           string                           `json:"health_path"`
	HealthReadyStatus    []int                            `json:"health_ready_status"`
	HealthLoadingStatus  []int                            `json:"health_loading_status"`
	HealthStartupTimeout string                           `json:"health_startup_timeout"`
	Scheduling           internalapp.ExternalScheduling   `json:"scheduling"`
	Defaults             config.ExternalEngineDefaults    `json:"defaults"`
	Resources            config.ExternalResourcesConfig   `json:"resources"`
	Args                 []string                         `json:"args"`
	OptionalArgs         []config.ExternalOptionalArgGroup `json:"optional_args,omitempty"`
	Environment          map[string]string                `json:"environment,omitempty"`
}

// engineExternalShowCommand implements `llmmgr engine external show <name> [--json]`.
// It inspects configuration, resolved executable metadata/digests, operator-declared
// capabilities, health probe config, defaults, and resource scheduling policy
// without ever executing the external binary.
func engineExternalShowCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine external show", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	asJSON := fs.Bool("json", false, "print the external engine details as JSON")
	fs.Usage = func() {
		_, _ = fmt.Fprintf(fs.Output(), "usage: llmmgr engine external show [options] <name>\n\noptions:\n")
		fs.PrintDefaults()
	}
	if flagHelpRequested(args) {
		fs.SetOutput(app.Stdout)
		fs.Usage()
		return 0
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 1 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine external show: exactly one external engine name is required")
		fs.Usage()
		return 2
	}

	name := strings.TrimSpace(fs.Arg(0))
	if parsed, ok := config.ParseExternalEnginePolicy(name); ok {
		name = parsed
	}
	cfgPath := app.BasePaths().ExternalEnginesFile()
	cfg, err := config.LoadExternalEngines(cfgPath)
	if err != nil {
		return fail(app, err)
	}
	def, ok := cfg.Engines[name]
	if !ok {
		return fail(app, fmt.Errorf("external engine %q is not defined in %s", name, cfgPath))
	}

	st := config.InspectExternalEngine(name, def).Sanitized()
	cfgDigest := config.CanonicalConfigDigest(name, def)
	identityDigest := ""
	if st.ExecutableSHA256 != "" {
		resolved := st.ResolvedExecutable
		if resolved == "" {
			resolved = st.ExecutablePath
		}
		identityDigest = config.CanonicalIdentityDigest(name, def, st.ExecutableSHA256, resolved)
	}

	extAdapter, err := external.NewAdapter(name, def, nil)
	if err != nil {
		return fail(app, err)
	}
	scheduling := internalapp.ExternalSchedulingPolicy(extAdapter, adapters.Workload{})
	timeoutStr := def.Health.StartupTimeout
	if d, terr := def.Health.EffectiveStartupTimeout(); terr == nil {
		timeoutStr = d.String()
	}

	sanitizedEnv := config.RedactExternalEnv(def.Environment)

	out := externalEngineShowJSON{
		ConfigPath:           cfgPath,
		Name:                 name,
		Policy:               config.FormatExternalEnginePolicy(name),
		Description:          def.Description,
		Status:               st.Sanitized(),
		ConfigDigest:         cfgDigest,
		IdentityDigest:       identityDigest,
		Backend:              def.Backend,
		Formats:              def.Formats,
		WorkingDirectory:     def.WorkingDirectory,
		UpstreamModelID:      def.UpstreamModelID,
		DeclaredCapabilities: def.Capabilities.DeclaredList(),
		CapabilitiesNote:     externalCapabilitiesNote,
		HealthPath:           def.Health.EffectivePath(),
		HealthReadyStatus:    def.Health.EffectiveReadyStatus(),
		HealthLoadingStatus:  def.Health.EffectiveLoadingStatus(),
		HealthStartupTimeout: timeoutStr,
		Scheduling:           scheduling,
		Defaults:             def.Defaults,
		Resources:            def.Resources,
		Args:                 def.Args,
		OptionalArgs:         def.OptionalArgs,
		Environment:          sanitizedEnv,
	}

	if *asJSON {
		if err := writeJSON(app.Stdout, out); err != nil {
			return fail(app, err)
		}
		return 0
	}

	_, _ = fmt.Fprintf(app.Stdout, "External engine: %s (%s)\n", out.Name, out.Policy)
	_, _ = fmt.Fprintf(app.Stdout, "  config: %s\n", out.ConfigPath)
	if out.Description != "" {
		_, _ = fmt.Fprintf(app.Stdout, "  description: %s\n", out.Description)
	}
	if st.Issue != "" {
		_, _ = fmt.Fprintf(app.Stdout, "  status: %s (%s)\n", st.Status, st.Issue)
	} else {
		_, _ = fmt.Fprintf(app.Stdout, "  status: %s\n", st.Status)
	}
	_, _ = fmt.Fprintf(app.Stdout, "  executable: %s\n", st.ExecutablePath)
	if st.ResolvedExecutable != "" && st.ResolvedExecutable != st.ExecutablePath {
		_, _ = fmt.Fprintf(app.Stdout, "  symlink target: %s\n", st.ResolvedExecutable)
	}
	if st.ExecutableSHA256 != "" {
		_, _ = fmt.Fprintf(app.Stdout, "  executable sha256: %s\n", st.ExecutableSHA256)
	}
	_, _ = fmt.Fprintf(app.Stdout, "  config digest: %s\n", out.ConfigDigest)
	if out.IdentityDigest != "" {
		_, _ = fmt.Fprintf(app.Stdout, "  identity digest: %s\n", out.IdentityDigest)
	}
	if out.WorkingDirectory != "" {
		_, _ = fmt.Fprintf(app.Stdout, "  working directory: %s\n", out.WorkingDirectory)
	} else {
		_, _ = fmt.Fprintf(app.Stdout, "  working directory: (inherit)\n")
	}
	_, _ = fmt.Fprintf(app.Stdout, "  backend: %s\n", out.Backend)
	_, _ = fmt.Fprintf(app.Stdout, "  formats: %s\n", strings.Join(out.Formats, ", "))
	if out.UpstreamModelID != "" {
		_, _ = fmt.Fprintf(app.Stdout, "  upstream model id: %s\n", out.UpstreamModelID)
	}
	_, _ = fmt.Fprintf(app.Stdout, "  declared capabilities (%s): %s\n", out.CapabilitiesNote, strings.Join(out.DeclaredCapabilities, ", "))
	_, _ = fmt.Fprintf(app.Stdout, "  health check: GET %s (ready=%v, loading=%v, startup_timeout=%s)\n",
		out.HealthPath, out.HealthReadyStatus, out.HealthLoadingStatus, out.HealthStartupTimeout)
	_, _ = fmt.Fprintf(app.Stdout, "  scheduling policy: %s\n", out.Scheduling.PolicySummary)
	_, _ = fmt.Fprintf(app.Stdout, "  resources: %s\n", formatExternalResources(out.Resources))
	_, _ = fmt.Fprintf(app.Stdout, "  defaults: %s\n", formatExternalDefaults(out.Defaults))
	_, _ = fmt.Fprintf(app.Stdout, "  args: %s\n", formatQuotedArgs(out.Args))
	if len(out.OptionalArgs) > 0 {
		_, _ = fmt.Fprintln(app.Stdout, "  optional args:")
		for _, grp := range out.OptionalArgs {
			_, _ = fmt.Fprintf(app.Stdout, "    when %s: %s\n", grp.When, formatQuotedArgs(grp.Args))
		}
	}
	if len(sanitizedEnv) > 0 {
		keys := make([]string, 0, len(sanitizedEnv))
		for k := range sanitizedEnv {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		_, _ = fmt.Fprintln(app.Stdout, "  environment:")
		for _, k := range keys {
			_, _ = fmt.Fprintf(app.Stdout, "    %s=%s\n", k, sanitizedEnv[k])
		}
	}
	return 0
}

type externalValidateReportJSON struct {
	ConfigPath string                   `json:"config_path"`
	Exists     bool                     `json:"exists"`
	Valid      bool                     `json:"valid"`
	Error      string                   `json:"error,omitempty"`
	Errors     []string                 `json:"errors,omitempty"`
	Engines    []externalEngineListJSON `json:"engines"`
}

// engineExternalValidateCommand implements `llmmgr engine external validate [--json]`.
// It parses and validates external-engines.toml and checks local executable and
// working directory availability without ever executing any external binary.
func engineExternalValidateCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine external validate", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	asJSON := fs.Bool("json", false, "print the validation report as JSON")
	fs.Usage = func() {
		_, _ = fmt.Fprintf(fs.Output(), "usage: llmmgr engine external validate [options]\n\noptions:\n")
		fs.PrintDefaults()
	}
	if flagHelpRequested(args) {
		fs.SetOutput(app.Stdout)
		fs.Usage()
		return 0
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 0 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine external validate: takes no positional arguments")
		fs.Usage()
		return 2
	}

	cfgPath := app.BasePaths().ExternalEnginesFile()
	exists := true
	if _, statErr := os.Stat(cfgPath); errors.Is(statErr, os.ErrNotExist) {
		exists = false
	}

	report := externalValidateReportJSON{
		ConfigPath: cfgPath,
		Exists:     exists,
		Valid:      true,
		Engines:    []externalEngineListJSON{},
	}

	cfg, err := config.LoadExternalEngines(cfgPath)
	if err != nil {
		report.Valid = false
		report.Error = err.Error()
		report.Errors = []string{err.Error()}
		if *asJSON {
			if werr := writeJSON(app.Stdout, report); werr != nil {
				return fail(app, werr)
			}
			return 1
		}
		return fail(app, err)
	}

	for _, name := range cfg.SortedNames() {
		def := cfg.Engines[name]
		st := config.InspectExternalEngine(name, def)
		row := externalEngineListJSON{
			Name:               name,
			Policy:             config.FormatExternalEnginePolicy(name),
			Backend:            def.Backend,
			Formats:            def.Formats,
			Status:             st.Status,
			Enabled:            st.Enabled,
			Available:          st.Available,
			Executable:         st.ExecutablePath,
			ResolvedExecutable: st.ResolvedExecutable,
			ExecutableSHA256:   st.ExecutableSHA256,
			ConfigDigest:       config.CanonicalConfigDigest(name, def),
			WorkingDirOK:       st.WorkingDirOK,
			Issue:              st.Issue,
			Description:        def.Description,
		}
		report.Engines = append(report.Engines, row)
		if st.Enabled && !st.Available {
			report.Valid = false
			msg := fmt.Sprintf("engine %q: %s", name, st.Status)
			if st.Issue != "" {
				msg = fmt.Sprintf("engine %q: %s", name, st.Issue)
			}
			report.Errors = append(report.Errors, msg)
		}
	}

	if *asJSON {
		if err := writeJSON(app.Stdout, report); err != nil {
			return fail(app, err)
		}
		if !report.Valid {
			return 1
		}
		return 0
	}

	if !exists {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: %s does not exist (no external engines configured; valid)\n", cfgPath)
		return 0
	}
	if len(report.Engines) == 0 {
		_, _ = fmt.Fprintf(app.Stdout, "llmmgr: %s is valid (0 external engines configured)\n", cfgPath)
		return 0
	}
	for _, r := range report.Engines {
		if r.Issue != "" {
			_, _ = fmt.Fprintf(app.Stdout, "%-20s %-10s %s\n", r.Name, r.Status, r.Issue)
		} else {
			_, _ = fmt.Fprintf(app.Stdout, "%-20s %-10s %s\n", r.Name, r.Status, r.Executable)
		}
	}
	if !report.Valid {
		_, _ = fmt.Fprintf(app.Stderr, "llmmgr: validation failed with %d issue(s)\n", len(report.Errors))
		return 1
	}
	_, _ = fmt.Fprintf(app.Stdout, "llmmgr: %s is valid (%d external engine(s) checked)\n", cfgPath, len(report.Engines))
	return 0
}

type externalExplainJSON struct {
	internalapp.ExternalExplanation
	ConfigDigest   string `json:"config_digest,omitempty"`
	ModelRef       string `json:"model_ref,omitempty"`
	ModelSetDigest string `json:"model_set_digest,omitempty"`
}

// engineExternalExplainCommand implements
// `llmmgr engine external explain <name> <model-ref> [runtime flags / --profile] [--json]`.
// It performs a pure dry-run workload resolution and command generation without
// spawning any external process.
func engineExternalExplainCommand(app *App, args []string) int {
	fs := flag.NewFlagSet("engine external explain", flag.ContinueOnError)
	fs.SetOutput(app.Stderr)
	profileName := fs.String("profile", "", "named runtime profile from profiles.toml (explicit flags override it)")
	alias := fs.String("alias", "", "router-facing public model ID (default: derived from the model reference)")
	asJSON := fs.Bool("json", false, "print the dry-run explanation as JSON")
	rt := registerRuntimeFlags(fs)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(fs.Output(), "usage: llmmgr engine external explain [options] <name> <model-ref>\n\noptions:\n")
		fs.PrintDefaults()
	}
	if flagHelpRequested(args) {
		fs.SetOutput(app.Stdout)
		fs.Usage()
		return 0
	}
	if _, err := parseInterspersed(fs, args); err != nil {
		return flagExitCode(err)
	}
	if fs.NArg() != 2 {
		_, _ = fmt.Fprintln(app.Stderr, "llmmgr engine external explain: an external engine <name> and a <model-ref> are required")
		fs.Usage()
		return 2
	}

	name := strings.TrimSpace(fs.Arg(0))
	if parsed, ok := config.ParseExternalEnginePolicy(name); ok {
		name = parsed
	}
	ref := fs.Arg(1)

	ctx, cancel := app.commandContext()
	defer cancel()

	models, err := app.ModelManager()
	if err != nil {
		return fail(app, err)
	}
	set, err := models.Lookup(ctx, ref)
	if errors.Is(err, modelstore.ErrModelNotFound) {
		return fail(app, fmt.Errorf("model %q is not available locally; fetch it first with 'llmmgr pull %s' or import it with 'llmmgr import <path>'", ref, ref))
	}
	if err != nil {
		return fail(app, fmt.Errorf("resolve model %s: %w", ref, err))
	}

	publicID := strings.TrimSpace(*alias)
	if publicID != "" {
		if err := validateRunAlias(publicID); err != nil {
			return fail(app, err)
		}
	} else {
		publicID = defaultRunAlias(ref, set)
	}

	options, oerr := resolveRuntimeOptions(app, *profileName, rt)
	if oerr != nil {
		return fail(app, oerr)
	}

	extCfg, cfgErr := config.LoadExternalEngines(app.BasePaths().ExternalEnginesFile())
	if cfgErr != nil {
		return fail(app, cfgErr)
	}
	svc := app.workloadsWithExternal(&extCfg)
	expl, err := svc.ExplainExternalWorkload(ctx, name, set, options, publicID)
	expl.Status = expl.Status.Sanitized()
	expl.DryRunEnv = redactDryRunEnvPairs(expl.DryRunEnv)

	cfgDigest := ""
	if def, ok := extCfg.Engines[name]; ok {
		cfgDigest = config.CanonicalConfigDigest(name, def)
	}

	if *asJSON {
		if expl.EngineName == "" && err != nil {
			return fail(app, err)
		}
		payload := externalExplainJSON{
			ExternalExplanation: expl,
			ConfigDigest:        cfgDigest,
			ModelRef:            modelDisplayID(set),
			ModelSetDigest:      set.SetDigest,
		}
		if werr := writeJSON(app.Stdout, payload); werr != nil {
			return fail(app, werr)
		}
		if err != nil {
			return fail(app, err)
		}
		return 0
	}

	if expl.EngineName != "" {
		_, _ = fmt.Fprintf(app.Stdout, "Model: %s (format %s, digest %s)\n",
			modelDisplayID(set), orDash(set.Format), shortDigest(set.SetDigest))
		if cfgDigest != "" {
			_, _ = fmt.Fprintf(app.Stdout, "Config digest: %s\n", cfgDigest)
		}
		_, _ = fmt.Fprintln(app.Stdout, expl.FormatText())
	}
	if err != nil {
		return fail(app, err)
	}
	return 0
}

func formatExternalDefaults(d config.ExternalEngineDefaults) string {
	var parts []string
	if d.ContextSize > 0 {
		parts = append(parts, fmt.Sprintf("context_size=%d", d.ContextSize))
	}
	if d.GPULayers != nil {
		parts = append(parts, fmt.Sprintf("gpu_layers=%d", *d.GPULayers))
	}
	if d.Threads > 0 {
		parts = append(parts, fmt.Sprintf("threads=%d", d.Threads))
	}
	if d.BatchSize > 0 {
		parts = append(parts, fmt.Sprintf("batch_size=%d", d.BatchSize))
	}
	if d.ParallelSlots > 0 {
		parts = append(parts, fmt.Sprintf("parallel_slots=%d", d.ParallelSlots))
	}
	if len(parts) == 0 {
		return "(none)"
	}
	return strings.Join(parts, ", ")
}

func formatExternalResources(r config.ExternalResourcesConfig) string {
	var parts []string
	if r.RAMMiB > 0 {
		parts = append(parts, fmt.Sprintf("ram_mib=%d", r.RAMMiB))
	}
	if r.VRAMMiB > 0 {
		parts = append(parts, fmt.Sprintf("vram_mib=%d", r.VRAMMiB))
	}
	if r.GPUIndex != nil {
		parts = append(parts, fmt.Sprintf("gpu_index=%d", *r.GPUIndex))
	}
	if r.Exclusive != nil {
		parts = append(parts, fmt.Sprintf("exclusive=%t", *r.Exclusive))
	}
	if len(parts) == 0 {
		return "(default conservative scheduling)"
	}
	return strings.Join(parts, ", ")
}

func formatQuotedArgs(args []string) string {
	if len(args) == 0 {
		return "[]"
	}
	quoted := make([]string, len(args))
	for i, a := range args {
		quoted[i] = strconv.Quote(a)
	}
	return "[" + strings.Join(quoted, " ") + "]"
}

func redactDryRunEnvPairs(pairs []string) []string {
	if len(pairs) == 0 {
		return pairs
	}
	out := make([]string, len(pairs))
	for i, pair := range pairs {
		k, _, ok := strings.Cut(pair, "=")
		if ok && config.IsSensitiveExternalEnvKey(k) {
			out[i] = k + "=<redacted>"
		} else {
			out[i] = pair
		}
	}
	return out
}
