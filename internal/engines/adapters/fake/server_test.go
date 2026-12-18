package fake

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"
)

func TestServerHealthLoadingThenReady(t *testing.T) {
	s := NewServer(ServerConfig{LoadingTicks: 2})
	defer s.Close()

	for i := 1; i <= 2; i++ {
		resp, err := http.Get(s.URL() + "/health")
		if err != nil {
			t.Fatalf("health call %d: %v", i, err)
		}
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Errorf("health call %d: status %d, want 503", i, resp.StatusCode)
		}
		if strings.TrimSpace(string(body)) != "loading" {
			t.Errorf("health call %d: body %q, want loading", i, body)
		}
	}

	resp, err := http.Get(s.URL() + "/health")
	if err != nil {
		t.Fatalf("health call 3: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("health call 3: status %d, want 200", resp.StatusCode)
	}
	if strings.TrimSpace(string(body)) != "ok" {
		t.Errorf("health call 3: body %q, want ok", body)
	}
	if s.HealthCalls() != 3 {
		t.Errorf("HealthCalls = %d, want 3", s.HealthCalls())
	}
}

func TestServerHealthFailTerminal(t *testing.T) {
	s := NewServer(ServerConfig{HealthFail: true})
	defer s.Close()

	for i := 0; i < 3; i++ {
		resp, err := http.Get(s.URL() + "/health")
		if err != nil {
			t.Fatalf("health call: %v", err)
		}
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Errorf("status %d, want 503", resp.StatusCode)
		}
		if strings.TrimSpace(string(body)) != "failed" {
			t.Errorf("body %q, want failed", body)
		}
	}
}

func TestServerModels(t *testing.T) {
	s := NewServer(ServerConfig{ModelID: "qwen3:8b"})
	defer s.Close()

	resp, err := http.Get(s.URL() + "/v1/models")
	if err != nil {
		t.Fatalf("models: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	var got modelsResponse
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Errorf("status %d, want 200", resp.StatusCode)
	}
	if got.Object != "list" || len(got.Data) != 1 || got.Data[0].ID != "qwen3:8b" {
		t.Errorf("unexpected models response: %+v", got)
	}
	if s.ModelsRequests() != 1 {
		t.Errorf("ModelsRequests = %d, want 1", s.ModelsRequests())
	}
}

func TestServerChatCompletionsNonStreaming(t *testing.T) {
	s := NewServer(ServerConfig{ChatReply: "hello fake world"})
	defer s.Close()

	body := `{"model":"qwen3:8b","messages":[{"role":"user","content":"hi"}]}`
	resp, err := http.Post(s.URL()+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	var got chatCompletionResponse
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Errorf("status %d, want 200", resp.StatusCode)
	}
	if got.Object != "chat.completion" {
		t.Errorf("object = %q, want chat.completion", got.Object)
	}
	if got.Model != "qwen3:8b" {
		t.Errorf("model = %q, want qwen3:8b", got.Model)
	}
	if len(got.Choices) != 1 || got.Choices[0].Message == nil || got.Choices[0].Message.Content != "hello fake world" {
		t.Errorf("unexpected choices: %+v", got.Choices)
	}
	if got.Choices[0].FinishReason == nil || *got.Choices[0].FinishReason != "stop" {
		t.Errorf("finish_reason = %v, want stop", got.Choices[0].FinishReason)
	}
	if s.LastModel() != "qwen3:8b" {
		t.Errorf("LastModel = %q, want qwen3:8b", s.LastModel())
	}
	if s.ChatRequests() != 1 {
		t.Errorf("ChatRequests = %d, want 1", s.ChatRequests())
	}
}

func TestServerChatCompletionsMissingModel(t *testing.T) {
	s := NewServer(ServerConfig{})
	defer s.Close()

	resp, err := http.Post(s.URL()+"/v1/chat/completions", "application/json", strings.NewReader(`{"messages":[]}`))
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusBadRequest {
		t.Errorf("status %d, want 400", resp.StatusCode)
	}
}

func TestServerChatCompletionsInvalidJSON(t *testing.T) {
	s := NewServer(ServerConfig{})
	defer s.Close()

	resp, err := http.Post(s.URL()+"/v1/chat/completions", "application/json", strings.NewReader(`{not json`))
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusBadRequest {
		t.Errorf("status %d, want 400", resp.StatusCode)
	}
}

func TestServerChatCompletionsStreaming(t *testing.T) {
	s := NewServer(ServerConfig{ChatReply: "alpha beta gamma delta", StreamChunks: 4})
	defer s.Close()

	body := `{"model":"fake-model","messages":[{"role":"user","content":"hi"}],"stream":true}`
	resp, err := http.Post(s.URL()+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("chat stream: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Errorf("Content-Type = %q, want text/event-stream", ct)
	}
	chunks, done := readSSE(t, resp.Body)
	if !done {
		t.Fatal("stream did not terminate with data: [DONE]")
	}
	if len(chunks) != 4 {
		t.Fatalf("got %d chunks, want 4", len(chunks))
	}
	var rebuilt []string
	for _, chunk := range chunks {
		var c chatCompletionResponse
		if err := json.Unmarshal(chunk, &c); err != nil {
			t.Fatalf("chunk decode: %v", err)
		}
		if c.Object != "chat.completion.chunk" {
			t.Errorf("chunk object = %q, want chat.completion.chunk", c.Object)
		}
		if len(c.Choices) == 0 || c.Choices[0].Delta == nil {
			t.Fatalf("chunk without delta: %s", chunk)
		}
		rebuilt = append(rebuilt, c.Choices[0].Delta.Content)
	}
	joined := strings.Join(rebuilt, "")
	if !strings.HasPrefix(joined, "alpha beta gamma delta") {
		t.Errorf("reassembled content %q does not match the canned reply", joined)
	}
	// The final chunk carries finish_reason=stop.
	var last chatCompletionResponse
	if err := json.Unmarshal(chunks[len(chunks)-1], &last); err != nil {
		t.Fatalf("last chunk decode: %v", err)
	}
	if last.Choices[0].FinishReason == nil || *last.Choices[0].FinishReason != "stop" {
		t.Errorf("last chunk finish_reason = %v, want stop", last.Choices[0].FinishReason)
	}
}

func TestServerChatCompletionsStreamingCancellation(t *testing.T) {
	s := NewServer(ServerConfig{
		ChatReply:  "one two three four five six",
		ChunkDelay: 100 * time.Millisecond,
	})
	defer s.Close()

	ctx, cancel := context.WithCancel(context.Background())
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		s.URL()+"/v1/chat/completions",
		strings.NewReader(`{"model":"fake-model","stream":true}`))
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("chat stream: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()

	// Read the first chunk, then disconnect mid-stream.
	reader := bufio.NewReader(resp.Body)
	line, err := reader.ReadBytes('\n')
	if err != nil {
		t.Fatalf("first chunk read: %v", err)
	}
	if !strings.HasPrefix(string(line), "data: ") {
		t.Fatalf("first line %q is not an SSE data frame", line)
	}
	cancel()

	deadline := time.Now().Add(5 * time.Second)
	for s.Cancellations() == 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if s.Cancellations() == 0 {
		t.Fatal("server did not record the client-disconnect cancellation")
	}
}

func TestServerCompletions(t *testing.T) {
	s := NewServer(ServerConfig{ChatReply: "text completion reply"})
	defer s.Close()

	// Non-streaming.
	resp, err := http.Post(s.URL()+"/v1/completions", "application/json",
		strings.NewReader(`{"model":"fake-model","prompt":"hello"}`))
	if err != nil {
		t.Fatalf("completions: %v", err)
	}
	var got textCompletionResponse
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("status %d, want 200", resp.StatusCode)
	}
	if got.Object != "text_completion" || len(got.Choices) != 1 || got.Choices[0].Text != "text completion reply" {
		t.Errorf("unexpected completions response: %+v", got)
	}

	// Streaming.
	resp2, err := http.Post(s.URL()+"/v1/completions", "application/json",
		strings.NewReader(`{"model":"fake-model","prompt":"hello","stream":true}`))
	if err != nil {
		t.Fatalf("completions stream: %v", err)
	}
	defer func() { _ = resp2.Body.Close() }()
	chunks, done := readSSE(t, resp2.Body)
	if !done || len(chunks) == 0 {
		t.Fatalf("stream chunks = %d, done = %v", len(chunks), done)
	}
	if ct := resp2.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Errorf("Content-Type = %q, want text/event-stream", ct)
	}
	if s.CompletionsRequests() != 2 {
		t.Errorf("CompletionsRequests = %d, want 2", s.CompletionsRequests())
	}
}

func TestServerEmbeddings(t *testing.T) {
	s := NewServer(ServerConfig{EmbeddingDim: 4})
	defer s.Close()

	resp, err := http.Post(s.URL()+"/v1/embeddings", "application/json",
		strings.NewReader(`{"model":"fake-model","input":"hello"}`))
	if err != nil {
		t.Fatalf("embeddings: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	var got embeddingsResponse
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Errorf("status %d, want 200", resp.StatusCode)
	}
	if got.Object != "list" || len(got.Data) != 1 {
		t.Fatalf("unexpected embeddings response: %+v", got)
	}
	if len(got.Data[0].Embedding) != 4 {
		t.Errorf("embedding dim = %d, want 4", len(got.Data[0].Embedding))
	}
	if got.Data[0].Embedding[0] != 0 || got.Data[0].Embedding[1] != 0.25 {
		t.Errorf("unexpected embedding values: %v", got.Data[0].Embedding)
	}
	if s.EmbeddingsRequests() != 1 {
		t.Errorf("EmbeddingsRequests = %d, want 1", s.EmbeddingsRequests())
	}
}

func TestServerMethodNotAllowed(t *testing.T) {
	s := NewServer(ServerConfig{})
	defer s.Close()

	resp, err := http.Get(s.URL() + "/v1/chat/completions")
	if err != nil {
		t.Fatalf("GET chat: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusMethodNotAllowed {
		t.Errorf("status %d, want 405", resp.StatusCode)
	}
}

// readSSE reads SSE data frames until [DONE] or EOF. It returns the raw
// JSON payloads and whether the stream terminated with [DONE].
func readSSE(t *testing.T, r io.Reader) ([][]byte, bool) {
	t.Helper()
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	var frames [][]byte
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			return frames, true
		}
		frames = append(frames, []byte(payload))
	}
	return frames, false
}
