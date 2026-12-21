package tui

// Infer tab: interactive chat/inference console against any live target —
// the running router server (with automatic in-memory bearer auth), any
// running TUI or external engine instance, or a custom OpenAI-compatible
// endpoint URL. Supports /v1/models discovery, live SSE token streaming,
// aborting in-flight generation, multi-turn conversation history, and
// configurable system prompt / sampling parameters.

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/charmbracelet/bubbles/textinput"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
)

// inferMessage is one turn in the Infer tab conversation transcript.
type inferMessage struct {
	Role    string // "user" | "assistant"
	Content string
	Stats   string // e.g. "42 tok · 1.2s · 35.0 tok/s"
	Err     string
}

// inferState is the Infer tab state.
type inferState struct {
	endpoint     string
	targetLabel  string
	apiKey       string // custom bearer key (memory-only, never logged or rendered)
	useServerKey bool   // true when targeting the TUI-managed router server

	models   []string
	modelIdx int
	model    string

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

// inferModelsMsg carries the result of GET <endpoint>/v1/models.
type inferModelsMsg struct {
	endpoint string
	models   []string
	err      error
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

// normalizeInferEndpoint ensures an endpoint string has an http(s):// scheme
// and no trailing slash.
func normalizeInferEndpoint(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	if !strings.HasPrefix(s, "http://") && !strings.HasPrefix(s, "https://") {
		s = "http://" + s
	}
	return strings.TrimRight(s, "/")
}

// inferAuthKey returns the bearer key to send for the current target without
// ever exposing it to the UI or logs.
func (m *Model) inferAuthKey() string {
	if strings.TrimSpace(m.infer.apiKey) != "" {
		return strings.TrimSpace(m.infer.apiKey)
	}
	if m.infer.useServerKey && m.rt != nil {
		return m.rt.ServerAPIKey()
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

// refreshInfer auto-selects a live target when none is configured yet and
// queries GET <endpoint>/v1/models asynchronously.
func (m *Model) refreshInfer() tea.Cmd {
	if m.infer.endpoint == "" {
		if opts := m.inferTargetOptions(); len(opts) > 0 {
			m.applyInferTarget(opts[0])
		}
	}
	if m.infer.endpoint == "" {
		return nil
	}
	return m.fetchInferModels()
}

// applyInferTarget switches the Infer tab to a selected live target.
func (m *Model) applyInferTarget(opt inferTargetOption) {
	m.infer.endpoint = opt.Endpoint
	m.infer.targetLabel = opt.Label
	m.infer.useServerKey = opt.UseServerKey
	if opt.Model != "" && !opt.UseServerKey {
		m.infer.model = opt.Model
	}
}

// fetchInferModels queries GET <endpoint>/v1/models asynchronously.
func (m *Model) fetchInferModels() tea.Cmd {
	endpoint := m.infer.endpoint
	if endpoint == "" {
		return nil
	}
	key := m.inferAuthKey()
	return func() tea.Msg {
		models, err := queryOpenAIModels(endpoint, key)
		return inferModelsMsg{endpoint: endpoint, models: models, err: err}
	}
}

// queryOpenAIModels fetches /v1/models from an OpenAI-compatible server.
func queryOpenAIModels(endpoint, apiKey string) ([]string, error) {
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
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, fmt.Errorf("decode /v1/models: %w", err)
	}
	out := make([]string, 0, len(parsed.Data))
	for _, item := range parsed.Data {
		if id := strings.TrimSpace(item.ID); id != "" {
			out = append(out, id)
		}
	}
	return out, nil
}

// handleInferModelsMsg applies a completed /v1/models discovery response.
func (m *Model) handleInferModelsMsg(msg inferModelsMsg) {
	if msg.endpoint != m.infer.endpoint {
		return
	}
	if msg.err != nil {
		m.setStatusErr("infer /v1/models: %v", msg.err)
		return
	}
	m.infer.models = msg.models
	if len(msg.models) == 0 {
		return
	}
	// Preserve current model if present in the discovered list; otherwise
	// pick the first discovered model.
	for i, id := range msg.models {
		if id == m.infer.model {
			m.infer.modelIdx = i
			return
		}
	}
	m.infer.modelIdx = 0
	m.infer.model = msg.models[0]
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
	case "t": // pick target endpoint (router, running engine, or custom)
		return m, m.openInferTargetModal()
	case "m": // cycle discovered models or open params form if none
		if len(m.infer.models) > 1 {
			m.infer.modelIdx = (m.infer.modelIdx + 1) % len(m.infer.models)
			m.infer.model = m.infer.models[m.infer.modelIdx]
			m.setStatus("infer model: %s (%d/%d)", m.infer.model, m.infer.modelIdx+1, len(m.infer.models))
			return m, nil
		}
		return m, m.openInferParamsForm()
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

// openInferTargetModal opens a quick picker over live running targets (router
// server, running engine instances) plus a custom endpoint option.
func (m *Model) openInferTargetModal() tea.Cmd {
	opts := m.inferTargetOptions()
	actions := make([]paletteAction, 0, len(opts)+1)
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
	actions = append(actions, paletteAction{
		Title: "Custom OpenAI-compatible endpoint…",
		Hint:  "URL",
		Run: func(m *Model) tea.Cmd {
			return m.openInferParamsForm()
		},
	})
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
		m.setStatusErr("no inference target — start a server/model or press t to set an endpoint")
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
		targetText = "none — press t to pick a running server/engine or custom URL"
	}
	modelText := orDash(m.infer.model)
	if len(m.infer.models) > 1 {
		modelText = fmt.Sprintf("%s (%d/%d, m cycles)", modelText, m.infer.modelIdx+1, len(m.infer.models))
	}
	statusBadge := badge("ok", "ready")
	if m.infer.generating {
		statusBadge = badge("warn", "streaming…")
	} else if m.infer.endpoint == "" {
		statusBadge = badge("muted", "no target")
	}
	line1 := truncateLine(fmt.Sprintf("%s  target: %s", statusBadge, targetText), innerW)
	line2 := truncateLine(mutedStyle.Render(fmt.Sprintf("model: %s · temp: %.2g · max_tokens: %d  (i prompt · t target · m model · p params · c clear)",
		modelText, m.infer.temperature, m.infer.maxTokens)), innerW)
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
			mutedStyle.Render("  Send a chat completion to a running router server, engine instance, or custom OpenAI endpoint."),
			mutedStyle.Render("  Press t to pick a target, m to cycle models, p to configure sampling, i or Enter to prompt."),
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
