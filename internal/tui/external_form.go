package tui

import (
	"context"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/mavericm1/llm-manager/internal/config"
)

type externalEnginePreset struct {
	Label           string
	Backend         string
	Formats         string // "gguf", "safetensors", or "gguf,safetensors"
	Args            []string
	OptionalArgs    []config.ExternalOptionalArgGroup
	HealthPath      string
	ReadyStatus     []int
	LoadingStatus   []int
	StartupTimeout  string
	UpstreamModelID string
	Capabilities    config.ExternalCapabilitiesConfig
}

var externalEnginePresets = []externalEnginePreset{
	{
		Label:          "custom",
		Backend:        "cpu",
		Formats:        "gguf",
		Args:           []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}"},
		HealthPath:     "/health",
		ReadyStatus:    []int{200},
		LoadingStatus:  []int{503},
		StartupTimeout: "180s",
		Capabilities:   config.ExternalCapabilitiesConfig{ChatCompletions: true},
	},
	{
		Label:   "llama.cpp",
		Backend: "cuda",
		Formats: "gguf",
		Args:    []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}", "--alias", "${MODEL_ID}"},
		OptionalArgs: []config.ExternalOptionalArgGroup{
			{When: "mmproj", Args: []string{"--mmproj", "${MMPROJ_PATH}"}},
			{When: "context_size", Args: []string{"--ctx-size", "${CONTEXT_SIZE}"}},
			{When: "gpu_layers", Args: []string{"--n-gpu-layers", "${GPU_LAYERS}"}},
			{When: "threads", Args: []string{"--threads", "${THREADS}"}},
			{When: "batch_size", Args: []string{"--batch-size", "${BATCH_SIZE}"}},
			{When: "parallel_slots", Args: []string{"--parallel", "${PARALLEL_SLOTS}"}},
			{When: "main_gpu", Args: []string{"--split-mode", "none", "--main-gpu", "${MAIN_GPU}"}},
			{When: "tensor_split", Args: []string{"--split-mode", "layer", "--tensor-split", "${TENSOR_SPLIT}"}},
			{When: "draft_model_path", Args: []string{"--model-draft", "${DRAFT_MODEL_PATH}"}},
			{When: "embeddings", Args: []string{"--embeddings"}},
			{When: "flash_attention", Args: []string{"--flash-attn", "on"}},
		},
		HealthPath:     "/health",
		ReadyStatus:    []int{200},
		LoadingStatus:  []int{503},
		StartupTimeout: "180s",
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
			Completions:     true,
			Vision:          true,
		},
	},
	{
		Label:   "vllm",
		Backend: "cuda",
		Formats: "safetensors",
		Args: []string{
			"-m", "vllm.entrypoints.openai.api_server",
			"--host", "${HOST}",
			"--port", "${PORT}",
			"--model", "${MODEL_DIR}",
			"--served-model-name", "${MODEL_ID}",
		},
		OptionalArgs: []config.ExternalOptionalArgGroup{
			{When: "context_size", Args: []string{"--max-model-len", "${CONTEXT_SIZE}"}},
			{When: "parallel_slots", Args: []string{"--max-num-seqs", "${PARALLEL_SLOTS}"}},
		},
		HealthPath:     "/health",
		ReadyStatus:    []int{200},
		LoadingStatus:  []int{503},
		StartupTimeout: "300s",
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
			Completions:     true,
		},
	},
	{
		Label:   "sglang",
		Backend: "cuda",
		Formats: "safetensors",
		Args: []string{
			"-m", "sglang.launch_server",
			"--host", "${HOST}",
			"--port", "${PORT}",
			"--model-path", "${MODEL_DIR}",
			"--served-model-name", "${MODEL_ID}",
		},
		OptionalArgs: []config.ExternalOptionalArgGroup{
			{When: "context_size", Args: []string{"--context-length", "${CONTEXT_SIZE}"}},
		},
		HealthPath:     "/health",
		ReadyStatus:    []int{200},
		LoadingStatus:  []int{503},
		StartupTimeout: "300s",
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
			Completions:     true,
		},
	},
	{
		Label:   "mistral.rs",
		Backend: "cuda",
		Formats: "safetensors",
		Args: []string{
			"serve", "--no-ui",
			"--host", "${HOST}",
			"--port", "${PORT}",
			"-m", "${MODEL_DIR}",
			"--format", "plain",
		},
		OptionalArgs: []config.ExternalOptionalArgGroup{
			{When: "context_size", Args: []string{"--max-model-len", "${CONTEXT_SIZE}"}},
			{When: "parallel_slots", Args: []string{"--max-seqs", "${PARALLEL_SLOTS}"}},
			{When: "batch_size", Args: []string{"--max-num-batched-tokens", "${BATCH_SIZE}"}},
		},
		HealthPath:      "/health",
		ReadyStatus:     []int{200},
		LoadingStatus:   []int{503},
		StartupTimeout:  "240s",
		UpstreamModelID: "default",
		Capabilities: config.ExternalCapabilitiesConfig{
			ChatCompletions: true,
		},
	},
}

var (
	externalBackendChoices   = []string{"cpu", "cuda", "vulkan", "sycl", "rocm", "metal"}
	externalFormatChoices    = []string{"gguf", "safetensors", "gguf,safetensors"}
	externalExclusiveChoices = []string{"auto", "true", "false"}
)

// openExternalEngineForm opens the interactive modal to add a new external
// engine (editName == "") or edit an existing one in external-engines.toml.
// Editing starts from the existing ExternalEngineConfig so advanced TOML
// sections (optional_args, defaults, environment, ram_mib, ready/loading
// statuses) are preserved losslessly.
func (m *Model) openExternalEngineForm(editName string) tea.Cmd {
	editName = strings.TrimSpace(editName)
	editing := editName != ""

	var base config.ExternalEngineConfig
	if editing {
		if m.svc == nil {
			m.setStatusErr("external engine service unavailable")
			return nil
		}
		def, ok := m.svc.GetExternalEngine(editName)
		if !ok {
			m.setStatusErr("external engine %q not found", editName)
			return nil
		}
		base = cloneExternalEngineConfig(def)
	} else {
		base = presetToExternalConfig(externalEnginePresets[0])
	}

	presetIdx := 0
	cfgPath := "external-engines.toml"
	if m.svc != nil {
		cfgPath = m.svc.BasePaths().ExternalEnginesFile()
	}

	title := "Add external engine"
	if editing {
		title = "Edit external engine — " + config.FormatExternalEnginePolicy(editName)
	}

	backendIdx := choiceIndex(externalBackendChoices, base.Backend)
	formatsIdx := choiceIndex(externalFormatChoices, formatExternalFormatsChoice(base.Formats))
	exclusiveIdx := 0
	if base.Resources.Exclusive != nil {
		if *base.Resources.Exclusive {
			exclusiveIdx = 1
		} else {
			exclusiveIdx = 2
		}
	}
	vramStr := ""
	if base.Resources.VRAMMiB > 0 {
		vramStr = strconv.FormatInt(base.Resources.VRAMMiB, 10)
	}
	gpuStr := ""
	if base.Resources.GPUIndex != nil {
		gpuStr = strconv.Itoa(*base.Resources.GPUIndex)
	}

	var f *formModal
	fields := make([]formField, 0, 20)
	if !editing {
		presetLabels := make([]string, len(externalEnginePresets))
		for i, p := range externalEnginePresets {
			presetLabels[i] = p.Label
		}
		tmpl := newChoiceField("template", presetLabels, presetIdx)
		tmpl.Hint = "starter preset (Left/Right prefills args, health & caps)"
		tmpl.onCycle = func(idx int) {
			if idx < 0 || idx >= len(externalEnginePresets) {
				return
			}
			presetIdx = idx
			if f != nil {
				applyExternalPresetToForm(f, externalEnginePresets[idx])
			}
		}
		fields = append(fields,
			tmpl,
			newRequiredTextField("name", "", "identifier (becomes external:<name>)"),
		)
	}

	argsField := newRequiredTextField("args", "", "argv tokens; must include ${HOST}, ${PORT} and ${MODEL_PATH} or ${MODEL_DIR}")
	argsField.input.CharLimit = 0
	argsField.input.SetValue(joinExternalArgs(base.Args))

	fields = append(fields,
		newRequiredTextField("executable", base.Executable, "absolute path (e.g. /usr/local/bin/llama-server or venv python)"),
		newChoiceField("backend", externalBackendChoices, backendIdx),
		newChoiceField("formats", externalFormatChoices, formatsIdx),
		argsField,
		newTextField("description", base.Description, "optional operator note"),
		newTextField("working dir", base.WorkingDirectory, "optional absolute working directory"),
		newTextField("health path", base.Health.EffectivePath(), "GET readiness path on loopback (default /health)"),
		newTextField("startup timeout", effectiveStartupTimeoutText(base.Health), "Go duration (1s..30m, default 180s)"),
		newTextField("upstream model id", base.UpstreamModelID, "optional upstream model ID override (e.g. default)"),
		newTextField("vram mib", vramStr, "optional explicit VRAM estimate in MiB (blank = conservative)"),
		newTextField("gpu index", gpuStr, "optional fixed GPU index (blank = scheduler-chosen)"),
		newChoiceField("exclusive", externalExclusiveChoices, exclusiveIdx),
		newBoolField("enabled", base.IsEnabled()),
		newBoolField("chat completions", base.Capabilities.ChatCompletions),
		newBoolField("completions", base.Capabilities.Completions),
		newBoolField("embeddings", base.Capabilities.Embeddings),
		newBoolField("vision", base.Capabilities.Vision),
		newBoolField("responses", base.Capabilities.Responses),
		newBoolField("anthropic messages", base.Capabilities.AnthropicMessages),
	)

	buildFromForm := func(values map[string]string, checks map[string]bool) (string, config.ExternalEngineConfig, map[string]string) {
		errs := map[string]string{}
		name := editName
		if !editing {
			name = strings.TrimSpace(values["name"])
			if err := config.ValidateExternalEngineName(name); err != nil {
				errs["name"] = err.Error()
			} else if m.svc != nil {
				if _, exists := m.svc.GetExternalEngine(name); exists {
					errs["name"] = fmt.Sprintf("external engine %q already exists", name)
				}
			}
		}

		var def config.ExternalEngineConfig
		if editing {
			def = cloneExternalEngineConfig(base)
		} else {
			def = presetToExternalConfig(externalEnginePresets[presetIdx])
		}

		def.Executable = strings.TrimSpace(values["executable"])
		def.Backend = strings.TrimSpace(values["backend"])
		def.Formats = parseExternalFormatsChoice(values["formats"])
		def.Description = strings.TrimSpace(values["description"])
		def.WorkingDirectory = strings.TrimSpace(values["working dir"])
		def.UpstreamModelID = strings.TrimSpace(values["upstream model id"])

		enabled := checks["enabled"]
		def.Enabled = &enabled

		args, aerr := splitExternalArgs(values["args"])
		if aerr != nil {
			errs["args"] = aerr.Error()
		} else {
			def.Args = args
		}

		def.Health.Path = strings.TrimSpace(values["health path"])
		def.Health.StartupTimeout = strings.TrimSpace(values["startup timeout"])

		vramText := strings.TrimSpace(values["vram mib"])
		if vramText == "" {
			def.Resources.VRAMMiB = 0
		} else if n, err := strconv.ParseInt(vramText, 10, 64); err != nil || n < 0 {
			errs["vram mib"] = "must be a non-negative integer MiB"
		} else {
			def.Resources.VRAMMiB = n
		}

		gpuText := strings.TrimSpace(values["gpu index"])
		if gpuText == "" {
			def.Resources.GPUIndex = nil
		} else if n, err := strconv.Atoi(gpuText); err != nil || n < 0 {
			errs["gpu index"] = "must be a non-negative GPU index"
		} else {
			def.Resources.GPUIndex = &n
		}

		switch strings.TrimSpace(values["exclusive"]) {
		case "true":
			t := true
			def.Resources.Exclusive = &t
		case "false":
			fl := false
			def.Resources.Exclusive = &fl
		default:
			def.Resources.Exclusive = nil
		}

		def.Capabilities.ChatCompletions = checks["chat completions"]
		def.Capabilities.Completions = checks["completions"]
		def.Capabilities.Embeddings = checks["embeddings"]
		def.Capabilities.Vision = checks["vision"]
		def.Capabilities.Responses = checks["responses"]
		def.Capabilities.AnthropicMessages = checks["anthropic messages"]

		if len(errs) == 0 {
			if err := config.ValidateExternalEngine(name, def); err != nil {
				assignExternalValidationError(errs, err)
			}
		}
		return name, def, errs
	}

	f = &formModal{
		title:  title,
		fields: fields,
		note: func(_ *formModal) string {
			return fmt.Sprintf("Saves atomically to %s (binary is never executed on save)", cfgPath)
		},
		validate: func(values map[string]string) map[string]string {
			checks := formChecksSnapshot(f)
			_, _, errs := buildFromForm(values, checks)
			return errs
		},
		onSubmit: func(m *Model, values map[string]string, checks map[string]bool, _ map[string]int) tea.Cmd {
			name, def, errs := buildFromForm(values, checks)
			if len(errs) > 0 {
				for _, msg := range errs {
					m.setStatusErr("external engine: %s", msg)
					break
				}
				return nil
			}
			svc := m.svc
			policy := config.FormatExternalEnginePolicy(name)
			jobTitle := "add " + policy
			if editing {
				jobTitle = "edit " + policy
			}
			return m.startJob(jobTitle, func(ctx context.Context, _ jobEmitter) (any, error) {
				return nil, svc.SaveExternalEngine(ctx, name, def, editing)
			}, func(_ any, err error) tea.Cmd {
				if err != nil {
					m.setStatusErr("save %s: %v", policy, err)
					return nil
				}
				action := "added"
				if editing {
					action = "updated"
				}
				m.setStatus("%s %s in %s", action, policy, cfgPath)
				m.addActivity(fmt.Sprintf("%s external engine %s", action, policy))
				m.tab = TabEngines
				m.engines.view = 2
				m.engines.loaded = false
				return m.refreshExternalEngines()
			})
		},
	}
	return m.openModal(f)
}

func (m *Model) toggleSelectedExternalEngine() tea.Cmd {
	row, ok := m.selectedExternalEngine()
	if !ok {
		m.setStatusErr("no external engine selected")
		return nil
	}
	svc := m.svc
	next := !row.Enabled
	action := "enable"
	if !next {
		action = "disable"
	}
	return m.startJob(action+" "+row.Policy, func(ctx context.Context, _ jobEmitter) (any, error) {
		return nil, svc.SetExternalEngineEnabled(ctx, row.Name, next)
	}, func(_ any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("%s %s: %v", action, row.Policy, err)
			return nil
		}
		state := "enabled"
		if !next {
			state = "disabled"
		}
		m.setStatus("%s %s", row.Policy, state)
		return m.refreshExternalEngines()
	})
}

func formChecksSnapshot(f *formModal) map[string]bool {
	out := map[string]bool{}
	if f == nil {
		return out
	}
	for i := range f.fields {
		if f.fields[i].Kind == fieldBool {
			out[f.fields[i].Label] = f.fields[i].value
		}
	}
	return out
}

func applyExternalPresetToForm(f *formModal, p externalEnginePreset) {
	if field := f.findField("backend"); field != nil {
		field.idx = choiceIndex(field.options, p.Backend)
	}
	if field := f.findField("formats"); field != nil {
		field.idx = choiceIndex(field.options, p.Formats)
	}
	if field := f.findField("args"); field != nil {
		field.input.SetValue(joinExternalArgs(p.Args))
	}
	if field := f.findField("health path"); field != nil {
		field.input.SetValue(p.HealthPath)
	}
	if field := f.findField("startup timeout"); field != nil {
		field.input.SetValue(p.StartupTimeout)
	}
	if field := f.findField("upstream model id"); field != nil {
		field.input.SetValue(p.UpstreamModelID)
	}
	setFormBool(f, "chat completions", p.Capabilities.ChatCompletions)
	setFormBool(f, "completions", p.Capabilities.Completions)
	setFormBool(f, "embeddings", p.Capabilities.Embeddings)
	setFormBool(f, "vision", p.Capabilities.Vision)
	setFormBool(f, "responses", p.Capabilities.Responses)
	setFormBool(f, "anthropic messages", p.Capabilities.AnthropicMessages)
}

func setFormBool(f *formModal, label string, val bool) {
	if field := f.findField(label); field != nil && field.Kind == fieldBool {
		field.value = val
	}
}

func presetToExternalConfig(p externalEnginePreset) config.ExternalEngineConfig {
	enabled := true
	optArgs := make([]config.ExternalOptionalArgGroup, len(p.OptionalArgs))
	for i, g := range p.OptionalArgs {
		optArgs[i] = config.ExternalOptionalArgGroup{
			When: g.When,
			Args: slices.Clone(g.Args),
		}
	}
	return config.ExternalEngineConfig{
		Enabled:         &enabled,
		Backend:         p.Backend,
		Formats:         parseExternalFormatsChoice(p.Formats),
		UpstreamModelID: p.UpstreamModelID,
		Args:            slices.Clone(p.Args),
		OptionalArgs:    optArgs,
		Health: config.ExternalHealthConfig{
			Path:           p.HealthPath,
			ReadyStatus:    slices.Clone(p.ReadyStatus),
			LoadingStatus:  slices.Clone(p.LoadingStatus),
			StartupTimeout: p.StartupTimeout,
		},
		Capabilities: p.Capabilities,
	}
}

func cloneExternalEngineConfig(def config.ExternalEngineConfig) config.ExternalEngineConfig {
	out := def
	if def.Enabled != nil {
		v := *def.Enabled
		out.Enabled = &v
	}
	out.Formats = slices.Clone(def.Formats)
	out.Args = slices.Clone(def.Args)
	if len(def.OptionalArgs) > 0 {
		out.OptionalArgs = make([]config.ExternalOptionalArgGroup, len(def.OptionalArgs))
		for i, g := range def.OptionalArgs {
			out.OptionalArgs[i] = config.ExternalOptionalArgGroup{
				When: g.When,
				Args: slices.Clone(g.Args),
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

func effectiveStartupTimeoutText(h config.ExternalHealthConfig) string {
	if s := strings.TrimSpace(h.StartupTimeout); s != "" {
		return s
	}
	return config.DefaultExternalStartupTimeout.String()
}

func choiceIndex(options []string, target string) int {
	for i, opt := range options {
		if strings.EqualFold(opt, strings.TrimSpace(target)) {
			return i
		}
	}
	return 0
}

func formatExternalFormatsChoice(formats []string) string {
	hasGGUF := false
	hasSafe := false
	for _, f := range formats {
		switch strings.ToLower(strings.TrimSpace(f)) {
		case "gguf":
			hasGGUF = true
		case "safetensors":
			hasSafe = true
		}
	}
	switch {
	case hasGGUF && hasSafe:
		return "gguf,safetensors"
	case hasSafe:
		return "safetensors"
	default:
		return "gguf"
	}
}

func parseExternalFormatsChoice(choice string) []string {
	parts := strings.Split(choice, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if s := strings.ToLower(strings.TrimSpace(p)); s != "" {
			out = append(out, s)
		}
	}
	return out
}

func assignExternalValidationError(errs map[string]string, err error) {
	msg := err.Error()
	lower := strings.ToLower(msg)
	switch {
	case strings.Contains(lower, "executable"):
		errs["executable"] = msg
	case strings.Contains(lower, "working_directory"):
		errs["working dir"] = msg
	case strings.Contains(lower, "upstream_model_id"):
		errs["upstream model id"] = msg
	case strings.Contains(lower, "startup_timeout"):
		errs["startup timeout"] = msg
	case strings.Contains(lower, "health."):
		errs["health path"] = msg
	case strings.Contains(lower, "capabilities"):
		errs["chat completions"] = msg
	case strings.Contains(lower, "vram_mib"):
		errs["vram mib"] = msg
	case strings.Contains(lower, "gpu_index"):
		errs["gpu index"] = msg
	case strings.Contains(lower, "backend"):
		errs["backend"] = msg
	case strings.Contains(lower, "format"):
		errs["formats"] = msg
	default:
		errs["args"] = msg
	}
}

// splitExternalArgs parses an operator-entered argv string into individual
// argument tokens supporting single quotes, double quotes (with symmetric
// \\, \", \n, \r, \t escape decoding), and unquoted backslash escapes without
// invoking a shell.
func splitExternalArgs(raw string) ([]string, error) {
	var args []string
	var cur strings.Builder
	inToken := false
	var quote rune
	escaped := false

	for _, r := range raw {
		if escaped {
			if quote == '"' {
				switch r {
				case '\\', '"':
					cur.WriteRune(r)
				case 'n':
					cur.WriteRune('\n')
				case 'r':
					cur.WriteRune('\r')
				case 't':
					cur.WriteRune('\t')
				default:
					cur.WriteRune(r)
				}
			} else {
				cur.WriteRune(r)
			}
			escaped = false
			inToken = true
			continue
		}
		if quote != 0 {
			if quote == '"' && r == '\\' {
				escaped = true
				continue
			}
			if r == quote {
				quote = 0
				continue
			}
			cur.WriteRune(r)
			inToken = true
			continue
		}
		switch {
		case r == '\\':
			escaped = true
			inToken = true
		case r == '\'' || r == '"':
			quote = r
			inToken = true
		case unicode.IsSpace(r):
			if inToken {
				args = append(args, cur.String())
				cur.Reset()
				inToken = false
			}
		default:
			cur.WriteRune(r)
			inToken = true
		}
	}
	if escaped {
		return nil, fmt.Errorf("dangling trailing backslash in args")
	}
	if quote != 0 {
		return nil, fmt.Errorf("unterminated %c quote in args", quote)
	}
	if inToken {
		args = append(args, cur.String())
	}
	return args, nil
}

// joinExternalArgs renders argv tokens back into a single form input string
// losslessly, double-quoting empty tokens and any token containing whitespace
// (including Unicode whitespace), quotes, or backslashes using symmetric
// escapes (\\, \", \n, \r, \t) that round-trip identically through
// splitExternalArgs.
func joinExternalArgs(args []string) string {
	out := make([]string, len(args))
	for i, a := range args {
		if needsExternalArgQuoting(a) {
			out[i] = quoteExternalArg(a)
		} else {
			out[i] = a
		}
	}
	return strings.Join(out, " ")
}

func needsExternalArgQuoting(a string) bool {
	if a == "" {
		return true
	}
	for _, r := range a {
		if unicode.IsSpace(r) || r == '"' || r == '\'' || r == '\\' {
			return true
		}
	}
	return false
}

func quoteExternalArg(a string) string {
	var b strings.Builder
	b.Grow(len(a) + 2)
	b.WriteByte('"')
	for _, r := range a {
		switch r {
		case '\\':
			b.WriteString(`\\`)
		case '"':
			b.WriteString(`\"`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		default:
			b.WriteRune(r)
		}
	}
	b.WriteByte('"')
	return b.String()
}
