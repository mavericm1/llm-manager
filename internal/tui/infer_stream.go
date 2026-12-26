package tui

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
)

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
	if m.infer.unselected {
		m.setStatusErr("no model selected — press m to choose one")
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
	direct := m.infer.useServerKey
	ctx, cancel := context.WithCancel(context.Background())
	ch := make(chan inferStreamEvent, 64)
	m.infer.cancel = cancel
	m.infer.streamCh = ch

	go streamChatCompletion(ctx, endpoint, apiKey, direct, reqBody, ch)
	return waitInferStream(ch)
}

// waitInferStream waits for the next streaming event from ch, coalescing any
// additional deltas already buffered in ch into a single message so fast GPU
// token streams (100+ tok/s) do not trigger a full terminal re-render per token.
func waitInferStream(ch chan inferStreamEvent) tea.Cmd {
	return func() tea.Msg {
		ev, ok := <-ch
		if !ok {
			return inferStreamMsg{event: inferStreamEvent{done: true}, ch: ch}
		}
		if ev.done || ev.err != nil {
			return inferStreamMsg{event: ev, ch: ch}
		}
		var sb strings.Builder
		sb.WriteString(ev.delta)
		for {
			select {
			case next, ok := <-ch:
				if !ok {
					ev.delta = sb.String()
					ev.done = true
					return inferStreamMsg{event: ev, ch: ch}
				}
				sb.WriteString(next.delta)
				if next.stats != "" {
					ev.stats = next.stats
				}
				if next.err != nil {
					ev.err = next.err
				}
				if next.done {
					ev.delta = sb.String()
					ev.done = true
					return inferStreamMsg{event: ev, ch: ch}
				}
			default:
				ev.delta = sb.String()
				return inferStreamMsg{event: ev, ch: ch}
			}
		}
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

var inferStreamClient = &http.Client{}

// streamChatCompletion performs POST <endpoint>/v1/chat/completions and
// streams SSE token deltas (or a fallback non-streaming JSON response) to ch.
func streamChatCompletion(ctx context.Context, endpoint, apiKey string, direct bool, payload map[string]any, ch chan<- inferStreamEvent) {
	defer close(ch)
	send := func(ev inferStreamEvent) bool {
		select {
		case ch <- ev:
			return true
		case <-ctx.Done():
			return false
		}
	}

	raw, err := json.Marshal(payload)
	if err != nil {
		send(inferStreamEvent{err: err, done: true})
		return
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint+"/v1/chat/completions", bytes.NewReader(raw))
	if err != nil {
		send(inferStreamEvent{err: err, done: true})
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}

	started := time.Now()
	client := inferStreamClient
	if direct {
		client = localRouterHTTPClient(0)
	}
	resp, err := client.Do(req)
	if err != nil {
		send(inferStreamEvent{err: err, done: true})
		return
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode >= 400 {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
		send(inferStreamEvent{err: fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body))), done: true})
		return
	}

	ct := strings.ToLower(resp.Header.Get("Content-Type"))
	if !strings.Contains(ct, "text/event-stream") {
		// Non-streaming JSON fallback.
		body, rerr := io.ReadAll(io.LimitReader(resp.Body, 4*1024*1024))
		if rerr != nil {
			send(inferStreamEvent{err: rerr, done: true})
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
			send(inferStreamEvent{err: fmt.Errorf("decode response: %w", jerr), done: true})
			return
		}
		elapsed := time.Since(started)
		content := ""
		if len(out.Choices) > 0 {
			content = out.Choices[0].Message.Content
		}
		stats := formatInferStats(out.Usage.CompletionTokens, 0, elapsed)
		send(inferStreamEvent{delta: content, stats: stats, done: true})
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
				if !send(inferStreamEvent{delta: delta}) {
					return
				}
			}
		}
	}
	if err := scanner.Err(); err != nil && ctx.Err() == nil {
		send(inferStreamEvent{err: err, done: true})
		return
	}
	if ctx.Err() != nil {
		return
	}
	tokens := usageTokens
	if tokens == 0 {
		tokens = chunkCount
	}
	send(inferStreamEvent{
		stats: formatInferStats(tokens, ttft, time.Since(started)),
		done:  true,
	})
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
