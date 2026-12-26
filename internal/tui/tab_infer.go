package tui

// Infer tab: interactive chat/inference console against any live target —
// the running router server (reads GET /v1/models and presents selectable
// router models with availability status), any running engine instance, a
// custom OpenAI-compatible URL, OR any local installed model (automatically
// launching a direct engine instance to test it when selected).

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"

	"github.com/mavericm1/llm-manager/internal/profiles"
	"github.com/mavericm1/llm-manager/internal/store"
)

// inferMessage is one turn in the Infer tab conversation transcript.
type inferMessage struct {
	Role    string // "user" | "assistant"
	Content string
	Stats   string // e.g. "42 tok · 1.2s · 35.0 tok/s"
	Err     string
}

// inferModelInfo is one model entry discovered from GET <endpoint>/v1/models.
type inferModelInfo struct {
	ID           string
	Status       string // e.g. "ready", "unloaded", "loading", "missing" (empty for raw engines)
	Endpoints    []string
	Operations   []string
	Capabilities []string // e.g. ["completion"], ["image_generation"]
}

// supportsChat reports whether the model can handle /v1/chat/completions.
func (mi inferModelInfo) supportsChat() bool {
	if len(mi.Endpoints) > 0 {
		return slices.Contains(mi.Endpoints, "/v1/chat/completions")
	}
	if len(mi.Capabilities) == 0 {
		return true
	}
	for _, c := range mi.Capabilities {
		switch strings.ToLower(strings.TrimSpace(c)) {
		case "completion", "chat", "multimodal":
			return true
		}
	}
	return false
}

// inferState is the Infer tab state.
type inferState struct {
	endpoint     string
	targetLabel  string
	apiKey       string // custom bearer key (memory-only, never logged or rendered)
	useServerKey bool   // true when targeting the TUI-managed router server

	models      []inferModelInfo
	modelsErr   string
	localModels []store.ModelSet
	modelIdx    int
	browsing    bool
	unselected  bool
	model       string

	systemPrompt string
	temperature  float64
	maxTokens    int

	messages []inferMessage
	scroll   int // lines scrolled up from bottom (0 = pinned to bottom)

	generating bool
	streamCh   chan inferStreamEvent
	cancel     context.CancelFunc

	inPrompt    bool
	promptInput textinput.Model
}

// inferTargetOption represents one selectable inference target.
type inferTargetOption struct {
	Label        string
	Endpoint     string
	Model        string
	UseServerKey bool
}

// inferModelsMsg carries the result of GET <endpoint>/v1/models (and optional
// local model inventory snapshot for direct launch).
type inferModelsMsg struct {
	endpoint    string
	models      []inferModelInfo
	localModels []store.ModelSet
	err         error
}

// inferStreamEvent is one event emitted by the background SSE streaming goroutine.
type inferStreamEvent struct {
	delta string
	stats string
	err   error
	done  bool
}

// inferStreamMsg delivers one inferStreamEvent into Bubble Tea Update.
type inferStreamMsg struct {
	event inferStreamEvent
	ch    chan inferStreamEvent
}

// initInferState initializes the Infer tab defaults.
func initInferState() inferState {
	ti := textinput.New()
	ti.Placeholder = "Type a prompt and press Enter to send (Esc to exit prompt)…"
	ti.CharLimit = 4096
	ti.Width = 72
	return inferState{
		temperature: 0.7,
		maxTokens:   1024,
		promptInput: ti,
	}
}

// normalizeInferEndpoint ensures an endpoint string has an http(s):// scheme,
// rewrites wildcard bind hosts (0.0.0.0 / ::) to 127.0.0.1 for client dialing,
// and strips any trailing slash.
func normalizeInferEndpoint(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	scheme := "http://"
	rest := s
	if strings.HasPrefix(s, "http://") {
		scheme = "http://"
		rest = strings.TrimPrefix(s, "http://")
	} else if strings.HasPrefix(s, "https://") {
		scheme = "https://"
		rest = strings.TrimPrefix(s, "https://")
	}
	rest = strings.TrimRight(rest, "/")
	if host, port, err := net.SplitHostPort(rest); err == nil {
		if host == "0.0.0.0" || host == "::" || host == "" {
			rest = net.JoinHostPort("127.0.0.1", port)
		}
	}
	return scheme + rest
}

// inferAuthKey returns the bearer key to send for the current target without
// ever exposing it to the UI or logs.
func (m *Model) inferAuthKey() string {
	if strings.TrimSpace(m.infer.apiKey) != "" {
		return strings.TrimSpace(m.infer.apiKey)
	}
	if m.infer.useServerKey {
		if m.rt != nil {
			if k := m.rt.ServerAPIKey(); k != "" {
				return k
			}
		}
		if m.svc != nil {
			if k := strings.TrimSpace(m.svc.Secrets().RouterAPIKey); k != "" {
				return k
			}
		}
	}
	return ""
}

// inferTargetOptions builds the list of live inference targets from the
// running router server and active instances.
func (m *Model) inferTargetOptions() []inferTargetOption {
	var opts []inferTargetOption
	seen := map[string]bool{}

	if m.server.Running && m.server.Address != "" {
		ep := normalizeInferEndpoint(m.server.Address)
		seen[ep] = true
		opts = append(opts, inferTargetOption{
			Label:        fmt.Sprintf("Router Server (%s)", ep),
			Endpoint:     ep,
			UseServerKey: true,
		})
	}
	for _, inst := range m.instances {
		if inst.Source == "tui-router" || strings.TrimSpace(inst.Endpoint) == "" {
			continue
		}
		ep := normalizeInferEndpoint(inst.Endpoint)
		if seen[ep] {
			continue
		}
		seen[ep] = true
		label := joinModelEngine(inst.ModelLabel, inst.EngineLabel)
		if label == "" {
			label = inst.InstanceID
		}
		opts = append(opts, inferTargetOption{
			Label:    fmt.Sprintf("%s (%s)", label, ep),
			Endpoint: ep,
			Model:    inst.ModelLabel,
		})
	}
	return opts
}

// refreshInfer auto-selects a live target when none is configured yet, queries
// GET <endpoint>/v1/models, and refreshes the local model list so the user can
// either pick a router model or launch a local model directly.
func (m *Model) refreshInfer() tea.Cmd {
	if m.infer.endpoint == "" {
		if opts := m.inferTargetOptions(); len(opts) > 0 {
			m.applyInferTarget(opts[0])
		}
	}
	return m.fetchInferModels()
}

// applyInferTarget switches the Infer tab to a selected live target.
func (m *Model) applyInferTarget(opt inferTargetOption) {
	// Direct instances may advertise local aliases. Router requests require
	// an exact catalog ID, including while discovery is still in flight.
	if opt.Endpoint != m.infer.endpoint || opt.UseServerKey != m.infer.useServerKey {
		m.infer.models = nil
		m.infer.model = ""
		m.infer.modelIdx = 0
	}
	m.infer.browsing = false
	m.infer.unselected = false
	m.infer.endpoint = opt.Endpoint
	m.infer.targetLabel = opt.Label
	m.infer.useServerKey = opt.UseServerKey
	m.infer.modelsErr = ""
	if opt.Model != "" && !opt.UseServerKey {
		m.infer.model = opt.Model
	}
}

// fetchInferModels queries GET <endpoint>/v1/models (when an endpoint is set)
// and reads the local model inventory asynchronously.
func (m *Model) fetchInferModels() tea.Cmd {
	endpoint := m.infer.endpoint
	key := m.inferAuthKey()
	direct := m.infer.useServerKey
	svc := m.svc
	return func() tea.Msg {
		var localModels []store.ModelSet
		if svc != nil {
			if list, err := svc.ListModels(context.Background()); err == nil {
				localModels = list
			}
		}
		if endpoint == "" {
			return inferModelsMsg{localModels: localModels}
		}
		models, err := queryOpenAIModels(endpoint, key, direct)
		return inferModelsMsg{
			endpoint:    endpoint,
			models:      models,
			localModels: localModels,
			err:         err,
		}
	}
}

var inferModelClient = &http.Client{Timeout: 5 * time.Second}

// queryOpenAIModels fetches /v1/models from an OpenAI-compatible server,
// preserving availability status and capabilities when advertised (router).
func queryOpenAIModels(endpoint, apiKey string, direct bool) ([]inferModelInfo, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint+"/v1/models", nil)
	if err != nil {
		return nil, err
	}
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	client := inferModelClient
	if direct {
		client = localRouterHTTPClient(5 * time.Second)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 512*1024))
	if resp.StatusCode >= 400 {
		return nil, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var parsed struct {
		Data []struct {
			ID           string   `json:"id"`
			Status       string   `json:"status"`
			Endpoints    []string `json:"endpoints"`
			Operations   []string `json:"operations"`
			Capabilities []string `json:"capabilities"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, fmt.Errorf("decode /v1/models: %w", err)
	}
	out := make([]inferModelInfo, 0, len(parsed.Data))
	for _, item := range parsed.Data {
		if id := strings.TrimSpace(item.ID); id != "" {
			out = append(out, inferModelInfo{
				ID:           id,
				Status:       strings.TrimSpace(item.Status),
				Capabilities: item.Capabilities,
				Endpoints:    item.Endpoints, Operations: item.Operations,
			})
		}
	}
	// Sort chat-capable models first, with ready > loading > unloaded > missing.
	sort.SliceStable(out, func(i, j int) bool {
		ri := inferModelRank(out[i])
		rj := inferModelRank(out[j])
		if ri != rj {
			return ri < rj
		}
		return out[i].ID < out[j].ID
	})
	return out, nil
}

func inferModelRank(mi inferModelInfo) int {
	if !mi.supportsChat() {
		return 50
	}
	switch strings.ToLower(mi.Status) {
	case "ready":
		return 0
	case "loading":
		return 1
	case "unloaded", "":
		return 2
	case "downloading":
		return 3
	case "missing", "failed", "error":
		return 40
	default:
		return 10
	}
}

// handleInferModelsMsg applies a completed /v1/models discovery response.
func (m *Model) handleInferModelsMsg(msg inferModelsMsg) {
	if len(msg.localModels) > 0 || m.infer.localModels == nil {
		m.infer.localModels = msg.localModels
	}
	if msg.endpoint == "" || msg.endpoint != m.infer.endpoint {
		return
	}
	if msg.err != nil {
		m.infer.modelsErr = msg.err.Error()
		m.setStatusErr("infer /v1/models: %v", msg.err)
		return
	}
	m.infer.modelsErr = ""
	m.infer.models = msg.models
	m.infer.browsing = false
	if m.infer.unselected {
		m.infer.modelIdx = 0
		return
	}
	if len(msg.models) == 0 && !m.infer.useServerKey {
		return
	}
	// Preserve current model if present and usable in the discovered list.
	for i, mi := range msg.models {
		if mi.ID == m.infer.model && mi.Status != "missing" && mi.supportsChat() {
			m.infer.modelIdx = i
			return
		}
	}
	// Auto-pick the highest-ranked chat-capable, non-missing model.
	for i, mi := range msg.models {
		if mi.Status != "missing" && mi.supportsChat() {
			m.infer.modelIdx = i
			m.infer.model = mi.ID
			return
		}
	}
	m.infer.modelIdx = 0
	m.infer.model = ""
}

// inferList returns endpoint indices in the same order used for drawing,
// keyboard navigation and mouse selection.
func (m *Model) inferList() (indices []int, cursor, page int) {
	if len(m.infer.messages) != 0 || m.infer.generating {
		return nil, 0, 0
	}
	for i, mi := range m.infer.models {
		if mi.supportsChat() {
			if i == m.infer.modelIdx {
				cursor = len(indices)
			}
			indices = append(indices, i)
		}
	}
	return indices, cursor, max(2, m.bodyBudget()-9)
}

func (m *Model) selectInferModel(i int) tea.Cmd {
	info := m.infer.models[i]
	if info.Status == "missing" {
		if m.infer.useServerKey {
			for _, row := range m.catalog.rows {
				if row.Model.ID == info.ID && row.ModelMismatch {
					return m.showModelMismatch(row)
				}
			}
		}
		m.setStatusErr("model %s is unavailable. Check the model and engine in Catalog", info.ID)
		return nil
	}
	m.infer.model = info.ID
	m.infer.modelIdx = i
	m.infer.unselected, m.infer.browsing = false, false
	m.setStatus("infer model: %s (via %s)", info.ID, m.infer.targetLabel)
	return nil
}

// updateInfer routes keys for the Infer tab (including inline prompt editing).
func (m *Model) updateInfer(key tea.KeyMsg) (tea.Model, tea.Cmd) {
	if m.infer.inPrompt {
		switch key.Type {
		case tea.KeyEsc:
			m.infer.inPrompt = false
			m.infer.promptInput.Blur()
			return m, nil
		case tea.KeyEnter:
			prompt := strings.TrimSpace(m.infer.promptInput.Value())
			if prompt == "" {
				m.infer.promptInput.SetValue("")
				m.infer.inPrompt = false
				m.infer.promptInput.Blur()
				return m, nil
			}
			if m.infer.unselected {
				m.setStatusErr("infer: no model selected — press m to choose a model")
				return m, nil
			}
			m.infer.promptInput.SetValue("")
			m.infer.inPrompt = false
			m.infer.promptInput.Blur()
			return m, m.sendInferPrompt(prompt)
		}
		var cmd tea.Cmd
		m.infer.promptInput, cmd = m.infer.promptInput.Update(key)
		return m, cmd
	}

	if indices, cursor, page := m.inferList(); len(indices) > 0 {
		next := cursor
		move := true
		switch key.String() {
		case "j", "down":
			next++
		case "k", "up":
			next--
		case "pgdown", "ctrl+d":
			next += page
		case "pgup", "ctrl+u":
			next -= page
		case "g":
			next = 0
		case "G":
			next = len(indices) - 1
		case "enter":
			move = false
			if m.infer.browsing || m.infer.model == "" {
				return m, m.selectInferModel(indices[cursor])
			}
		default:
			move = false
		}
		if move {
			m.infer.modelIdx = indices[max(0, min(next, len(indices)-1))]
			m.infer.browsing = true
			return m, nil
		}
	}

	switch key.String() {
	case "i", "enter":
		if m.infer.generating {
			m.setStatusErr("generation in progress (press x to abort)")
			return m, nil
		}
		m.infer.inPrompt = true
		m.infer.promptInput.Focus()
		return m, nil
	case "u":
		if m.infer.generating {
			m.setStatusErr("abort generation first (x)")
			return m, nil
		}
		m.infer.model = ""
		m.infer.unselected, m.infer.browsing = true, false
		m.setStatus("Model unselected · m picks a model · chat kept")
		return m, nil
	case "m": // open interactive model picker (router /v1/models + local direct-run models)
		return m, m.openInferModelPicker()
	case "t": // pick target endpoint (router, running engine, or custom)
		return m, m.openInferTargetModal()
	case "p": // edit endpoint / model / system prompt / sampling params
		return m, m.openInferParamsForm()
	case "x": // abort in-flight generation
		if m.infer.generating && m.infer.cancel != nil {
			m.infer.cancel()
			m.setStatus("aborting generation…")
		}
		return m, nil
	case "c": // clear conversation
		if m.infer.generating {
			m.setStatusErr("abort generation first (x)")
			return m, nil
		}
		m.infer.messages = nil
		m.infer.scroll = 0
		m.setStatus("conversation cleared")
		return m, nil
	case "r": // refresh target & /v1/models
		return m, m.refreshInfer()
	case "j", "down":
		if m.infer.scroll > 0 {
			m.infer.scroll--
		}
		return m, nil
	case "k", "up":
		m.infer.scroll++
		return m, nil
	case "pgup", "ctrl+u":
		m.infer.scroll += 8
		return m, nil
	case "pgdown", "ctrl+d":
		m.infer.scroll = max(0, m.infer.scroll-8)
		return m, nil
	case "g":
		m.infer.scroll = 1 << 20 // clamped in viewInfer
		return m, nil
	case "G":
		m.infer.scroll = 0
		return m, nil
	}
	return m, nil
}

// openInferModelPicker opens a searchable model selector combining:
//  1. Models advertised by GET <endpoint>/v1/models (e.g. the running router),
//     selecting one routes prompts through that endpoint;
//  2. Local installed models — selecting one targets its already-running
//     instance or automatically starts a direct model instance to test it.
func (m *Model) openInferModelPicker() tea.Cmd {
	var actions []paletteAction

	// 1. Models discovered from the active endpoint's /v1/models.
	for _, mi := range m.infer.models {
		if !mi.supportsChat() {
			continue
		}
		info := mi
		hint := "endpoint"
		if m.infer.useServerKey {
			hint = "router"
		}
		if info.Status != "" {
			hint += " · " + info.Status
		}
		for _, path := range info.Endpoints {
			switch path {
			case "/completion", "/infill", "/v1/audio/transcriptions", "/v1/audio/speech", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens":
				hint += " · " + strings.TrimPrefix(strings.TrimPrefix(path, "/v1/"), "/")
			}
		}
		if slices.Contains(info.Operations, "GET /v1/realtime") {
			hint += " · realtime"
		}
		actions = append(actions, paletteAction{
			Title: info.ID,
			Hint:  hint,
			Run: func(m *Model) tea.Cmd {
				for i, current := range m.infer.models {
					if current.ID == info.ID {
						return m.selectInferModel(i)
					}
				}
				m.setStatusErr("model list changed — press m to choose again")
				return nil
			},
		})
	}

	// 2. Local installed models (direct instance test — auto-starts if needed).
	local := m.infer.localModels
	if len(local) == 0 && m.svc != nil {
		if list, err := m.svc.ListModels(context.Background()); err == nil {
			local = list
			m.infer.localModels = list
		}
	}
	for _, set := range local {
		ms := set
		label := modelShortLabel(ms)
		fullID := ModelDisplayID(ms)
		ref := label
		if ref == "" || ref == fullID {
			ref = selectedSetRef(ms)
		}
		// Check if an instance of this model is already running.
		var runningInst *InstanceInfo
		for idx := range m.instances {
			inst := m.instances[idx]
			if inst.Source == "tui-router" || inst.Endpoint == "" {
				continue
			}
			if inst.ModelLabel == label || inst.ModelLabel == fullID {
				copyInst := inst
				runningInst = &copyInst
				break
			}
		}
		if runningInst == nil && m.models.unavailable[ms.SetDigest] != "" {
			continue
		}
		hint := "local · start & test"
		if runningInst != nil {
			hint = "running · direct"
		}
		title := label
		if fullID != "" && fullID != label {
			title = fmt.Sprintf("%s (%s)", label, fullID)
		}
		actions = append(actions, paletteAction{
			Title: title,
			Hint:  hint,
			Run: func(m *Model) tea.Cmd {
				if runningInst != nil {
					ep := normalizeInferEndpoint(runningInst.Endpoint)
					m.applyInferTarget(inferTargetOption{
						Label:    fmt.Sprintf("%s (%s)", joinModelEngine(runningInst.ModelLabel, runningInst.EngineLabel), ep),
						Endpoint: ep,
						Model:    runningInst.ModelLabel,
					})
					m.setStatus("connected to running instance %s at %s", runningInst.ModelLabel, ep)
					return m.fetchInferModels()
				}
				return m.startDirectInferModel(ref, label)
			},
		})
	}

	if len(actions) == 0 {
		m.setStatusErr("no router or local models found — start the router server or pull a model first")
		return m.openInferParamsForm()
	}
	return m.openModal(newPaletteModal(actions))
}

// startDirectInferModel launches a direct engine instance for the selected
// local model (inheriting any matching catalog entry's engine policy and
// runtime options such as --ple / extra_args) and connects the Infer tab to
// its endpoint once ready.
func (m *Model) startDirectInferModel(modelRef, label string) tea.Cmd {
	rt := m.rt
	opts := RunModelOpts{Ref: modelRef}
	if m.svc != nil {
		// Only the saved settings are needed here. The run job resolves
		// and verifies the chosen workload before launch.
		if doc, err := m.svc.Stores().DownloadableModels().Read(context.Background()); err == nil {
			for _, id := range sortedCatalogIDs(doc) {
				e := doc.Models[id]
				if e.ID == label || e.ID == modelRef || CatalogModelRef(e) == modelRef {
					if e.EnginePolicy != "" {
						opts.EngineFamily, opts.Variant = parseEnginePolicy(e.EnginePolicy)
					}
					if e.Quant != "" {
						opts.Quant = e.Quant
					}
					if e.RuntimeOptions != nil {
						if ro, rerr := profiles.FromMap(e.RuntimeOptions); rerr == nil {
							opts.Options = ro
						}
					}
					break
				}
			}
		}
	}
	return m.startJob("infer run "+label, func(ctx context.Context, emit jobEmitter) (any, error) {
		emit("starting", "launching "+label+" for direct inference", -1, 0, 0)
		return rt.StartModelRun(ctx, opts)
	}, func(value any, err error) tea.Cmd {
		if err != nil {
			m.setStatusErr("start %s: %v", label, err)
			return nil
		}
		info, _ := value.(InstanceInfo)
		ep := normalizeInferEndpoint(info.Endpoint)
		m.applyInferTarget(inferTargetOption{
			Label:    fmt.Sprintf("%s (%s)", joinModelEngine(info.ModelLabel, info.EngineLabel), ep),
			Endpoint: ep,
			Model:    info.ModelLabel,
		})
		m.setStatus("started %s at %s — press i or Enter to chat", label, ep)
		return tea.Batch(m.refreshInstances(), m.fetchInferModels())
	})
}

// openInferTargetModal opens a quick picker over live running targets (router
// server, running engine instances) plus a custom endpoint option.
func (m *Model) openInferTargetModal() tea.Cmd {
	opts := m.inferTargetOptions()
	actions := make([]paletteAction, 0, len(opts)+2)
	for _, o := range opts {
		opt := o
		hint := "engine"
		if opt.UseServerKey {
			hint = "router"
		}
		actions = append(actions, paletteAction{
			Title: opt.Label,
			Hint:  hint,
			Run: func(m *Model) tea.Cmd {
				m.applyInferTarget(opt)
				m.setStatus("target: %s", opt.Label)
				return m.fetchInferModels()
			},
		})
	}
	actions = append(actions,
		paletteAction{
			Title: "Pick / launch a local model directly…",
			Hint:  "run",
			Run: func(m *Model) tea.Cmd {
				return m.openInferModelPicker()
			},
		},
		paletteAction{
			Title: "Custom OpenAI-compatible endpoint…",
			Hint:  "URL",
			Run: func(m *Model) tea.Cmd {
				return m.openInferParamsForm()
			},
		},
	)
	return m.openModal(newPaletteModal(actions))
}

// openInferParamsForm opens the Infer configuration form (endpoint, model,
// system prompt, temperature, max tokens, and masked custom API key).
func (m *Model) openInferParamsForm() tea.Cmd {
	f := &formModal{
		title: "Inference target & sampling parameters",
		fields: []formField{
			newRequiredTextField("endpoint", m.infer.endpoint, "http://127.0.0.1:8080"),
			newTextField("model", m.infer.model, "model ID (empty = auto from /v1/models)"),
			newTextField("system-prompt", m.infer.systemPrompt, "optional system prompt"),
			newTextField("temperature", strconv.FormatFloat(m.infer.temperature, 'f', -1, 64), "0.0 - 2.0 (default 0.7)"),
			newTextField("max-tokens", strconv.Itoa(m.infer.maxTokens), "max completion tokens (0 = server default)"),
			newPasswordField("api-key", "", "optional bearer API key — masked, NEVER logged or rendered (empty keeps current)"),
		},
		onSubmit: func(m *Model, values map[string]string, _ map[string]bool, _ map[string]int) tea.Cmd {
			ep := normalizeInferEndpoint(values["endpoint"])
			if ep == "" {
				m.setStatusErr("endpoint is required")
				return nil
			}
			model := strings.TrimSpace(values["model"])
			if ep != m.infer.endpoint {
				router := m.server.Running && ep == normalizeInferEndpoint(m.server.Address)
				if router && model == m.infer.model {
					model = ""
				}
				m.applyInferTarget(inferTargetOption{Endpoint: ep, Label: ep, UseServerKey: router})
			}
			m.infer.model = model
			m.infer.unselected = false
			m.infer.systemPrompt = strings.TrimSpace(values["system-prompt"])
			if tStr := strings.TrimSpace(values["temperature"]); tStr != "" {
				v, err := strconv.ParseFloat(tStr, 64)
				if err != nil || v < 0 || v > 2 {
					m.setStatusErr("temperature must be a number between 0 and 2")
					return nil
				}
				m.infer.temperature = v
			}
			if mtStr := strings.TrimSpace(values["max-tokens"]); mtStr != "" {
				n, err := parseOptInt("max-tokens", mtStr)
				if err != nil || n < 0 {
					m.setStatusErr("max-tokens must be >= 0")
					return nil
				}
				m.infer.maxTokens = n
			}
			if k := strings.TrimSpace(values["api-key"]); k != "" {
				m.infer.apiKey = k
			}
			m.setStatus("infer target updated: %s", m.infer.endpoint)
			return m.fetchInferModels()
		},
	}
	return m.openModal(f)
}

// viewInfer renders the Infer tab: target/model banner, scrollable chat
// transcript, and inline prompt input bar.
func (m *Model) viewInfer() string {
	bodyH := m.bodyBudget()
	innerW := max(m.width-4, 20)

	// Target & model header bar (2 lines + rule).
	targetText := m.infer.targetLabel
	if targetText == "" {
		targetText = m.infer.endpoint
	}
	if targetText == "" {
		targetText = "none — press m to pick/start a model or t to pick a target"
	}
	modelText := orDash(m.infer.model)
	if len(m.infer.models) > 0 {
		chatCount := 0
		for _, mi := range m.infer.models {
			if mi.supportsChat() && mi.Status != "missing" {
				chatCount++
			}
		}
		if chatCount > 0 {
			modelText = fmt.Sprintf("%s (%d endpoint model(s) · m picker)", modelText, chatCount)
		}
	}
	statusBadge := badge("ok", "ready")
	if m.infer.generating {
		statusBadge = badge("warn", "streaming…")
	} else if m.infer.modelsErr != "" {
		statusBadge = badge("err", "error")
	} else if m.infer.endpoint == "" {
		statusBadge = badge("muted", "no target")
	}
	line1 := truncateLine(fmt.Sprintf("%s  target: %s", statusBadge, targetText), innerW)
	line2 := truncateLine(mutedStyle.Render(fmt.Sprintf("model: %s · temp: %.2g · max_tokens: %d  (i prompt · m pick/run model · t target · p params · c clear)",
		modelText, m.infer.temperature, m.infer.maxTokens)), innerW)
	if m.infer.modelsErr != "" {
		line2 = truncateLine(errStyle.Render("/v1/models error: "+m.infer.modelsErr), innerW)
	}
	rule := mutedStyle.Render(strings.Repeat("─", min(innerW, 80)))

	// Prompt input box at bottom (2 lines: rule + input).
	m.infer.promptInput.Width = max(innerW-12, 16)
	var promptLine string
	if m.infer.inPrompt {
		promptLine = promptStyle.Render("prompt › ") + m.infer.promptInput.View()
	} else if m.infer.generating {
		promptLine = mutedStyle.Render("generating… press x to abort")
	} else if m.infer.browsing || m.infer.unselected {
		promptLine = mutedStyle.Render("Enter selects a highlighted model · m opens the picker")
	} else {
		promptLine = mutedStyle.Render("press i or Enter to type a prompt…")
	}
	promptLine = truncateLine(promptLine, innerW)

	// Transcript area height: bodyH - 2 (borders) - 1 (title) - 3 (header) - 2 (prompt).
	transcriptH := max(bodyH-8, 3)

	var transcriptLines []string
	if len(m.infer.messages) == 0 {
		if indices, cursor, page := m.inferList(); len(indices) > 0 {
			start, end := tableScrollWindow(cursor, len(indices), page)
			transcriptLines = append(transcriptLines, mutedStyle.Render(truncateLine("Available from /v1/models: ↑↓ browse · Enter select · u unselect", innerW)))
			for _, i := range indices[start:end] {
				mi := m.infer.models[i]
				st := mi.Status
				if st == "" {
					st = "ready"
				}
				marker := "  "
				if mi.ID == m.infer.model {
					marker = "✓ "
				}
				line := clipCellANSI(marker+mi.ID+"  "+badge(statusClass(st), st), innerW-2)
				if i == indices[cursor] && (m.infer.browsing || m.infer.model == "") {
					line = selectedRowStyle.Render("› " + line)
				} else {
					line = "  " + line
				}
				transcriptLines = append(transcriptLines, line)
			}
		} else {
			transcriptLines = []string{mutedStyle.Render(truncateLine("  Press m to pick a model or t to switch endpoints.", innerW))}
		}
	} else {
		for _, msg := range m.infer.messages {
			prefix := badge("active", "you")
			if msg.Role == "assistant" {
				prefix = badge("ok", "model")
				if msg.Stats != "" {
					prefix += " " + mutedStyle.Render("("+msg.Stats+")")
				}
			}
			transcriptLines = append(transcriptLines, prefix)
			body := msg.Content
			if msg.Err != "" {
				if body != "" {
					body += "\n"
				}
				body += errStyle.Render("error: " + msg.Err)
			} else if body == "" && msg.Role == "assistant" && m.infer.generating {
				body = mutedStyle.Render("…")
			}
			for _, wrapped := range wrapProseLines(body, innerW-2) {
				transcriptLines = append(transcriptLines, "  "+wrapped)
			}
			transcriptLines = append(transcriptLines, "")
		}
	}

	// Apply scroll offset from bottom.
	maxScroll := max(0, len(transcriptLines)-transcriptH)
	if m.infer.scroll > maxScroll {
		m.infer.scroll = maxScroll
	}
	end := len(transcriptLines) - m.infer.scroll
	start := max(0, end-transcriptH)
	visible := transcriptLines[start:end]
	for len(visible) < transcriptH {
		visible = append(visible, "")
	}

	content := strings.Join([]string{
		line1,
		line2,
		rule,
		strings.Join(visible, "\n"),
		rule,
		promptLine,
	}, "\n")

	title := "Inference Console (OpenAI /v1/chat/completions)"
	if m.infer.scroll > 0 {
		title = fmt.Sprintf("Inference Console (scrolled +%d lines)", m.infer.scroll)
	}
	return pane(title, true, content, m.width, bodyH)
}

// wrapProseLines wraps multi-line text to maxW columns cleanly at word
// boundaries where possible.
func wrapProseLines(text string, maxW int) []string {
	if maxW < 8 {
		maxW = 8
	}
	var out []string
	for _, para := range strings.Split(strings.ReplaceAll(text, "\r", ""), "\n") {
		if para == "" {
			out = append(out, "")
			continue
		}
		for lipgloss.Width(para) > maxW {
			cut := maxW
			if cut > len(para) {
				cut = len(para)
			}
			// Prefer breaking on a space.
			if sp := strings.LastIndexByte(para[:cut], ' '); sp > maxW/3 {
				cut = sp
			}
			out = append(out, strings.TrimRight(para[:cut], " "))
			para = strings.TrimLeft(para[cut:], " ")
		}
		out = append(out, para)
	}
	return out
}
