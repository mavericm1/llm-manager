package tui

// Infer tab: interactive chat/inference console against any live target —
// the running router server (reads GET /v1/models and presents selectable
// router models with availability status), any running engine instance, a
// custom OpenAI-compatible URL, OR any local installed model (automatically
// launching a direct engine instance to test it when selected).

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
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
	Status       string   // e.g. "ready", "unloaded", "loading", "missing" (empty for raw engines)
	Capabilities []string // e.g. ["completion"], ["image_generation"]
}

// supportsChat reports whether the model can handle /v1/chat/completions.
func (mi inferModelInfo) supportsChat() bool {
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
		models, err := queryOpenAIModels(endpoint, key)
		return inferModelsMsg{
			endpoint:    endpoint,
			models:      models,
			localModels: localModels,
			err:         err,
		}
	}
}

// queryOpenAIModels fetches /v1/models from an OpenAI-compatible server,
// preserving availability status and capabilities when advertised (router).
func queryOpenAIModels(endpoint, apiKey string) ([]inferModelInfo, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint+"/v1/models", nil)
	if err != nil {
		return nil, err
	}
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	resp, err := (&http.Client{Timeout: 5 * time.Second}).Do(req)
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
	if len(msg.models) == 0 {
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
	m.infer.model = msg.models[0].ID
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
			m.infer.promptInput.SetValue("")
			if prompt == "" {
				m.infer.inPrompt = false
				m.infer.promptInput.Blur()
				return m, nil
			}
			m.infer.inPrompt = false
			m.infer.promptInput.Blur()
			return m, m.sendInferPrompt(prompt)
		}
		var cmd tea.Cmd
		m.infer.promptInput, cmd = m.infer.promptInput.Update(key)
		return m, cmd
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
	for idx, mi := range m.infer.models {
		if !mi.supportsChat() {
			continue
		}
		info := mi
		i := idx
		hint := "endpoint"
		if m.infer.useServerKey {
			hint = "router"
		}
		if info.Status != "" {
			hint += " · " + info.Status
		}
		actions = append(actions, paletteAction{
			Title: info.ID,
			Hint:  hint,
			Run: func(m *Model) tea.Cmd {
				if info.Status == "missing" {
					m.setStatusErr("model %s is not downloaded yet (pull it first or pick a local model)", info.ID)
					return nil
				}
				m.infer.model = info.ID
				m.infer.modelIdx = i
				m.setStatus("infer model: %s (via %s)", info.ID, m.infer.targetLabel)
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
		if ref == "" {
			ref = fullID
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
		if entries, err := m.svc.ListCatalog(context.Background()); err == nil {
			for _, row := range entries {
				e := row.Model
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
			if ep != m.infer.endpoint {
				m.infer.endpoint = ep
				m.infer.targetLabel = ep
				m.infer.useServerKey = m.server.Running && ep == normalizeInferEndpoint(m.server.Address)
			}
			m.infer.model = strings.TrimSpace(values["model"])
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

// sendInferPrompt appends the user turn and starts a streaming
// /v1/chat/completions request against the configured target.
func (m *Model) sendInferPrompt(prompt string) tea.Cmd {
	if m.infer.endpoint == "" {
		if opts := m.inferTargetOptions(); len(opts) > 0 {
			m.applyInferTarget(opts[0])
		}
	}
	if m.infer.endpoint == "" {
		m.setStatusErr("no target — press m to pick/start a model or t to set an endpoint")
		return nil
	}
	if m.infer.useServerKey && m.infer.model == "" {
		m.setStatusErr("no router model selected — press m to pick one from /v1/models")
		return nil
	}

	m.infer.messages = append(m.infer.messages,
		inferMessage{Role: "user", Content: prompt},
		inferMessage{Role: "assistant", Content: ""},
	)
	m.infer.scroll = 0
	m.infer.generating = true

	// Build chat messages payload.
	type apiMsg struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	}
	payloadMsgs := make([]apiMsg, 0, len(m.infer.messages)+1)
	if m.infer.systemPrompt != "" {
		payloadMsgs = append(payloadMsgs, apiMsg{Role: "system", Content: m.infer.systemPrompt})
	}
	for _, msg := range m.infer.messages[:len(m.infer.messages)-1] {
		if msg.Err != "" && msg.Content == "" {
			continue
		}
		payloadMsgs = append(payloadMsgs, apiMsg{Role: msg.Role, Content: msg.Content})
	}

	reqBody := map[string]any{
		"messages":    payloadMsgs,
		"stream":      true,
		"temperature": m.infer.temperature,
	}
	if m.infer.model != "" {
		reqBody["model"] = m.infer.model
	}
	if m.infer.maxTokens > 0 {
		reqBody["max_tokens"] = m.infer.maxTokens
	}

	endpoint := m.infer.endpoint
	apiKey := m.inferAuthKey()
	ctx, cancel := context.WithCancel(context.Background())
	ch := make(chan inferStreamEvent, 64)
	m.infer.cancel = cancel
	m.infer.streamCh = ch

	go streamChatCompletion(ctx, endpoint, apiKey, reqBody, ch)
	return waitInferStream(ch)
}

// waitInferStream waits for the next streaming event from ch.
func waitInferStream(ch chan inferStreamEvent) tea.Cmd {
	return func() tea.Msg {
		ev, ok := <-ch
		if !ok {
			return inferStreamMsg{event: inferStreamEvent{done: true}, ch: ch}
		}
		return inferStreamMsg{event: ev, ch: ch}
	}
}

// handleInferStreamMsg applies one streamed delta or completion event.
func (m *Model) handleInferStreamMsg(msg inferStreamMsg) tea.Cmd {
	if msg.ch != m.infer.streamCh {
		return nil
	}
	if len(m.infer.messages) > 0 {
		last := &m.infer.messages[len(m.infer.messages)-1]
		if msg.event.delta != "" {
			last.Content += msg.event.delta
		}
		if msg.event.stats != "" {
			last.Stats = msg.event.stats
		}
		if msg.event.err != nil {
			last.Err = msg.event.err.Error()
			m.setStatusErr("infer: %v", msg.event.err)
		}
	}
	if msg.event.done {
		m.infer.generating = false
		if m.infer.cancel != nil {
			m.infer.cancel()
			m.infer.cancel = nil
		}
		m.infer.streamCh = nil
		if msg.event.err == nil && msg.event.stats != "" {
			m.setStatus("infer done (%s)", msg.event.stats)
		}
		return nil
	}
	return waitInferStream(msg.ch)
}

// streamChatCompletion performs POST <endpoint>/v1/chat/completions and
// streams SSE token deltas (or a fallback non-streaming JSON response) to ch.
func streamChatCompletion(ctx context.Context, endpoint, apiKey string, payload map[string]any, ch chan<- inferStreamEvent) {
	defer close(ch)

	raw, err := json.Marshal(payload)
	if err != nil {
		ch <- inferStreamEvent{err: err, done: true}
		return
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint+"/v1/chat/completions", bytes.NewReader(raw))
	if err != nil {
		ch <- inferStreamEvent{err: err, done: true}
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	started := time.Now()
	resp, err := (&http.Client{}).Do(req)
	if err != nil {
		ch <- inferStreamEvent{err: err, done: true}
		return
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode >= 400 {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
		ch <- inferStreamEvent{err: fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body))), done: true}
		return
	}

	ct := strings.ToLower(resp.Header.Get("Content-Type"))
	if !strings.Contains(ct, "text/event-stream") {
		// Non-streaming JSON fallback.
		body, rerr := io.ReadAll(io.LimitReader(resp.Body, 4*1024*1024))
		if rerr != nil {
			ch <- inferStreamEvent{err: rerr, done: true}
			return
		}
		var out struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
			Usage struct {
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
		}
		if jerr := json.Unmarshal(body, &out); jerr != nil {
			ch <- inferStreamEvent{err: fmt.Errorf("decode response: %w", jerr), done: true}
			return
		}
		elapsed := time.Since(started)
		content := ""
		if len(out.Choices) > 0 {
			content = out.Choices[0].Message.Content
		}
		stats := formatInferStats(out.Usage.CompletionTokens, 0, elapsed)
		ch <- inferStreamEvent{delta: content, stats: stats, done: true}
		return
	}

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)

	var ttft time.Duration
	chunkCount := 0
	usageTokens := 0

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "" {
			continue
		}
		if data == "[DONE]" {
			break
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
				} `json:"delta"`
			} `json:"choices"`
			Usage struct {
				CompletionTokens int `json:"completion_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			continue
		}
		if chunk.Usage.CompletionTokens > 0 {
			usageTokens = chunk.Usage.CompletionTokens
		}
		if len(chunk.Choices) > 0 {
			delta := chunk.Choices[0].Delta.Content
			if delta == "" {
				delta = chunk.Choices[0].Delta.ReasoningContent
			}
			if delta != "" {
				if ttft == 0 {
					ttft = time.Since(started)
				}
				chunkCount++
				select {
				case ch <- inferStreamEvent{delta: delta}:
				case <-ctx.Done():
					ch <- inferStreamEvent{err: ctx.Err(), done: true}
					return
				}
			}
		}
	}
	if err := scanner.Err(); err != nil && ctx.Err() == nil {
		ch <- inferStreamEvent{err: err, done: true}
		return
	}
	if ctx.Err() != nil {
		ch <- inferStreamEvent{err: ctx.Err(), done: true}
		return
	}
	tokens := usageTokens
	if tokens == 0 {
		tokens = chunkCount
	}
	ch <- inferStreamEvent{
		stats: formatInferStats(tokens, ttft, time.Since(started)),
		done:  true,
	}
}

// formatInferStats renders compact latency & throughput metrics for one turn.
func formatInferStats(tokens int, ttft, elapsed time.Duration) string {
	secs := elapsed.Seconds()
	var parts []string
	if tokens > 0 {
		parts = append(parts, fmt.Sprintf("%d tok", tokens))
	}
	if ttft > 0 {
		parts = append(parts, fmt.Sprintf("ttft %dms", ttft.Milliseconds()))
	}
	parts = append(parts, fmt.Sprintf("%.2fs", secs))
	if tokens > 0 && secs > 0.01 {
		parts = append(parts, fmt.Sprintf("%.1f tok/s", float64(tokens)/secs))
	}
	return strings.Join(parts, " · ")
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
	} else {
		promptLine = mutedStyle.Render("press i or Enter to type a prompt…")
	}
	promptLine = truncateLine(promptLine, innerW)

	// Transcript area height: bodyH - 2 (borders) - 1 (title) - 3 (header) - 2 (prompt).
	transcriptH := max(bodyH-8, 3)

	var transcriptLines []string
	if len(m.infer.messages) == 0 {
		transcriptLines = []string{
			mutedStyle.Render("  Press m to pick a model from the router's /v1/models — or pick any local model to launch an instance directly."),
			mutedStyle.Render("  Press t to switch endpoints, p to configure sampling, i or Enter to send a prompt."),
		}
		if len(m.infer.models) > 0 {
			transcriptLines = append(transcriptLines, "")
			transcriptLines = append(transcriptLines, mutedStyle.Render("  Available from /v1/models:"))
			for _, mi := range m.infer.models {
				if !mi.supportsChat() {
					continue
				}
				marker := "  "
				if mi.ID == m.infer.model {
					marker = "▸ "
				}
				st := mi.Status
				if st == "" {
					st = "ready"
				}
				transcriptLines = append(transcriptLines, fmt.Sprintf("  %s%-36s %s", marker, mi.ID, badge(statusClass(st), st)))
			}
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
			for _, wrapped := range wrapInferLines(body, innerW-2) {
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

// wrapInferLines wraps multi-line text to maxW columns cleanly at word
// boundaries where possible.
func wrapInferLines(text string, maxW int) []string {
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
