// Package fake provides a deterministic, in-process fake inference engine
// and adapter for testing the frozen runtime contract (workstream 1B):
//
//   - Server: a pure net/http test server implementing /health (configurable
//     loading ticks → ready, or terminal 503 failure), /v1/models,
//     /v1/chat/completions (non-streaming and SSE streaming with
//     configurable chunk delay and client-disconnect cancellation
//     tracking), /v1/completions, /v1/embeddings and the OpenAI-compatible
//     image endpoints /v1/images/generations and /v1/images/edits (JSON
//     and multipart/form-data).
//   - Adapter: a fake adapters.Adapter with configurable capabilities and
//     ParseError patterns covering every ErrorClass.
//   - Loader / FakeHandle: a fake adapters.WorkloadLoader +
//     adapters.ProcessHandle with configurable start delay, start failure,
//     crash injection and graceful stop, serving HTTP against a per-handle
//     Server — ready for 1N router tests.
//
// Everything is stdlib-only and fully deterministic; no engine binary, no
// network beyond loopback, no sleeps that tests cannot observe.
package fake

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"time"
)

// ServerConfig configures a fake engine HTTP server.
type ServerConfig struct {
	// ModelID is the model ID reported by /v1/models and echoed in
	// responses ("" → "fake-model").
	ModelID string
	// ChatReply is the canned completion text ("" → a deterministic
	// default sentence).
	ChatReply string
	// StreamChunks caps the number of SSE content chunks emitted
	// (<= 0 → one chunk per word of ChatReply).
	StreamChunks int
	// ChunkDelay is the delay inserted between SSE chunks (0 → no
	// delay). A non-zero delay lets tests observe client-disconnect
	// cancellation mid-stream.
	ChunkDelay time.Duration
	// EmbeddingDim is the dimension of the returned embedding vector
	// (<= 0 → 8).
	EmbeddingDim int
	// LoadingTicks is the number of /health responses that report 503
	// "loading" before the server becomes ready (0 → ready immediately).
	LoadingTicks int
	// HealthFail makes /health report a terminal 503 "failed" forever.
	HealthFail bool
}

func (c ServerConfig) withDefaults() ServerConfig {
	if c.ModelID == "" {
		c.ModelID = "fake-model"
	}
	if c.ChatReply == "" {
		c.ChatReply = "This is a deterministic fake response from the llm-manager fake engine."
	}
	if c.EmbeddingDim <= 0 {
		c.EmbeddingDim = 8
	}
	if c.StreamChunks < 0 {
		c.StreamChunks = 0
	}
	if c.ChunkDelay < 0 {
		c.ChunkDelay = 0
	}
	if c.LoadingTicks < 0 {
		c.LoadingTicks = 0
	}
	return c
}

// maxRequestBody bounds request bodies read by the fake server.
const maxRequestBody = 4 << 20 // 4 MiB

// Server is a deterministic fake inference engine HTTP server (OpenAI-shaped
// endpoints). It is safe for concurrent use; all counters are atomic or
// mutex-guarded.
type Server struct {
	cfg ServerConfig
	srv *httptest.Server

	mu                sync.Mutex
	healthCalls       int
	chatRequests      int
	completionsReqs   int
	embeddingsReqs    int
	imageGenReqs      int
	imageEditsReqs    int
	modelsRequests    int
	lastModel         string
	clientCancelCount int
}

// NewServer starts a fake engine server with the given configuration. The
// caller must Close it when done.
func NewServer(cfg ServerConfig) *Server {
	s := &Server{cfg: cfg.withDefaults()}
	mux := http.NewServeMux()
	mux.HandleFunc("/health", s.handleHealth)
	mux.HandleFunc("/v1/models", s.handleModels)
	mux.HandleFunc("/v1/chat/completions", s.handleChatCompletions)
	mux.HandleFunc("/v1/completions", s.handleCompletions)
	mux.HandleFunc("/v1/embeddings", s.handleEmbeddings)
	mux.HandleFunc("/v1/images/generations", s.handleImageGenerations)
	mux.HandleFunc("/v1/images/edits", s.handleImageEdits)
	s.srv = httptest.NewServer(mux)
	return s
}

// URL returns the server base URL (e.g. "http://127.0.0.1:34567").
func (s *Server) URL() string { return s.srv.URL }

// Close shuts the server down.
func (s *Server) Close() { s.srv.Close() }

// HealthCalls returns how many /health requests were served.
func (s *Server) HealthCalls() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.healthCalls
}

// ChatRequests returns how many /v1/chat/completions requests were served.
func (s *Server) ChatRequests() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.chatRequests
}

// CompletionsRequests returns how many /v1/completions requests were served.
func (s *Server) CompletionsRequests() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.completionsReqs
}

// EmbeddingsRequests returns how many /v1/embeddings requests were served.
func (s *Server) EmbeddingsRequests() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.embeddingsReqs
}

// ImageGenerationsRequests returns how many /v1/images/generations requests
// were served.
func (s *Server) ImageGenerationsRequests() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.imageGenReqs
}

// ImageEditsRequests returns how many /v1/images/edits requests were served.
func (s *Server) ImageEditsRequests() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.imageEditsReqs
}

// ModelsRequests returns how many /v1/models requests were served.
func (s *Server) ModelsRequests() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.modelsRequests
}

// LastModel returns the model field of the most recent completion request.
func (s *Server) LastModel() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.lastModel
}

// Cancellations returns how many in-flight requests (currently SSE streams)
// were abandoned because the client disconnected.
func (s *Server) Cancellations() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.clientCancelCount
}

// recordRequest bumps the per-endpoint counter and remembers the requested
// model ID.
func (s *Server) recordRequest(counter *int, model string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	*counter++
	s.lastModel = model
}

// recordCancellation records one client-disconnect cancellation.
func (s *Server) recordCancellation() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.clientCancelCount++
}

// ---------------------------------------------------------------------------
// Request/response shapes (OpenAI-compatible envelopes).
// ---------------------------------------------------------------------------

type completionRequest struct {
	Model     string          `json:"model"`
	Messages  []chatMessage   `json:"messages"`
	Prompt    string          `json:"prompt"`
	Stream    bool            `json:"stream"`
	MaxTokens int             `json:"max_tokens"`
	Input     json.RawMessage `json:"input"`
	Encoding  string          `json:"encoding_format"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type usageInfo struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type chatChoiceMsg struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatChoiceDelta struct {
	Role    string `json:"role,omitempty"`
	Content string `json:"content,omitempty"`
}

type chatChoice struct {
	Index        int              `json:"index"`
	Message      *chatChoiceMsg   `json:"message,omitempty"`
	Delta        *chatChoiceDelta `json:"delta,omitempty"`
	FinishReason *string          `json:"finish_reason"`
}

type chatCompletionResponse struct {
	ID      string       `json:"id"`
	Object  string       `json:"object"`
	Created int64        `json:"created"`
	Model   string       `json:"model"`
	Choices []chatChoice `json:"choices"`
	Usage   usageInfo    `json:"usage"`
}

type textChoice struct {
	Index        int     `json:"index"`
	Text         string  `json:"text"`
	FinishReason *string `json:"finish_reason"`
}

type textCompletionResponse struct {
	ID      string       `json:"id"`
	Object  string       `json:"object"`
	Created int64        `json:"created"`
	Model   string       `json:"model"`
	Choices []textChoice `json:"choices"`
	Usage   usageInfo    `json:"usage"`
}

type embeddingEntry struct {
	Object    string    `json:"object"`
	Index     int       `json:"index"`
	Embedding []float64 `json:"embedding"`
}

type embeddingsResponse struct {
	Object string           `json:"object"`
	Data   []embeddingEntry `json:"data"`
	Model  string           `json:"model"`
	Usage  usageInfo        `json:"usage"`
}

type modelEntry struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
}

// imagesResponse is the OpenAI-shaped image generation/editing response.
type imagesResponse struct {
	Created int64        `json:"created"`
	Data    []imageEntry `json:"data"`
}

// imageEntry is one generated/edited image: a deterministic tiny PNG in
// base64 (the fake engine never produces real image data).
type imageEntry struct {
	B64JSON string `json:"b64_json"`
}

// fakeImageB64JSON is a deterministic 1x1 PNG rendered as base64: every
// fake image response carries exactly this payload.
const fakeImageB64JSON = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

type modelsResponse struct {
	Object string       `json:"object"`
	Data   []modelEntry `json:"data"`
}

type errorDetail struct {
	Message string  `json:"message"`
	Type    string  `json:"type"`
	Param   *string `json:"param"`
	Code    *string `json:"code"`
}

type errorResponse struct {
	Error errorDetail `json:"error"`
}

// writeJSON writes v as a JSON response with the given status.
func writeJSON(w http.ResponseWriter, status int, v any) {
	buf, err := json.Marshal(v)
	if err != nil {
		writeAPIError(w, http.StatusInternalServerError, "fake engine: response encoding failed", "server_error")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(buf)
}

// writeAPIError writes an OpenAI-shaped error envelope.
func writeAPIError(w http.ResponseWriter, status int, message, typ string) {
	writeJSON(w, status, errorResponse{Error: errorDetail{Message: message, Type: typ}})
}

// decodeRequest reads and decodes a bounded JSON request body.
func decodeRequest(r *http.Request, v any) error {
	body, err := io.ReadAll(io.LimitReader(r.Body, maxRequestBody))
	if err != nil {
		return err
	}
	return json.NewDecoder(bytes.NewReader(body)).Decode(v)
}

// ---------------------------------------------------------------------------
// Handlers.
// ---------------------------------------------------------------------------

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeAPIError(w, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error")
		return
	}
	s.mu.Lock()
	s.healthCalls++
	calls := s.healthCalls
	fail := s.cfg.HealthFail
	s.mu.Unlock()

	w.Header().Set("Content-Type", "text/plain")
	if fail {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = fmt.Fprint(w, "failed")
		return
	}
	if calls <= s.cfg.LoadingTicks {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = fmt.Fprint(w, "loading")
		return
	}
	w.WriteHeader(http.StatusOK)
	_, _ = fmt.Fprint(w, "ok")
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeAPIError(w, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error")
		return
	}
	s.recordRequest(&s.modelsRequests, "")
	writeJSON(w, http.StatusOK, modelsResponse{
		Object: "list",
		Data: []modelEntry{{
			ID:      s.cfg.ModelID,
			Object:  "model",
			Created: time.Now().Unix(),
		}},
	})
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeAPIError(w, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error")
		return
	}
	var req completionRequest
	if err := decodeRequest(r, &req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid JSON request body: "+err.Error(), "invalid_request_error")
		return
	}
	s.recordRequest(&s.chatRequests, req.Model)
	if strings.TrimSpace(req.Model) == "" {
		writeAPIError(w, http.StatusBadRequest, "model is required", "invalid_request_error")
		return
	}
	if req.Stream {
		s.writeChatStream(w, r, req.Model)
		return
	}
	stop := "stop"
	words := s.responseWords()
	writeJSON(w, http.StatusOK, chatCompletionResponse{
		ID:      "chatcmpl-fake",
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   req.Model,
		Choices: []chatChoice{{
			Index:        0,
			Message:      &chatChoiceMsg{Role: "assistant", Content: s.cfg.ChatReply},
			FinishReason: &stop,
		}},
		Usage: usageInfo{
			PromptTokens:     len(req.Messages),
			CompletionTokens: len(words),
			TotalTokens:      len(req.Messages) + len(words),
		},
	})
}

func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeAPIError(w, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error")
		return
	}
	var req completionRequest
	if err := decodeRequest(r, &req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid JSON request body: "+err.Error(), "invalid_request_error")
		return
	}
	s.recordRequest(&s.completionsReqs, req.Model)
	if strings.TrimSpace(req.Model) == "" {
		writeAPIError(w, http.StatusBadRequest, "model is required", "invalid_request_error")
		return
	}
	if req.Stream {
		s.writeTextStream(w, r, req.Model)
		return
	}
	stop := "stop"
	writeJSON(w, http.StatusOK, textCompletionResponse{
		ID:      "cmpl-fake",
		Object:  "text_completion",
		Created: time.Now().Unix(),
		Model:   req.Model,
		Choices: []textChoice{{
			Index:        0,
			Text:         s.cfg.ChatReply,
			FinishReason: &stop,
		}},
		Usage: usageInfo{
			PromptTokens:     strings.Count(req.Prompt, " ") + 1,
			CompletionTokens: len(s.responseWords()),
			TotalTokens:      strings.Count(req.Prompt, " ") + 1 + len(s.responseWords()),
		},
	})
}

func (s *Server) handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeAPIError(w, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error")
		return
	}
	var req completionRequest
	if err := decodeRequest(r, &req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid JSON request body: "+err.Error(), "invalid_request_error")
		return
	}
	s.recordRequest(&s.embeddingsReqs, req.Model)
	if strings.TrimSpace(req.Model) == "" {
		writeAPIError(w, http.StatusBadRequest, "model is required", "invalid_request_error")
		return
	}
	embedding := make([]float64, s.cfg.EmbeddingDim)
	for i := range embedding {
		embedding[i] = float64(i) / float64(s.cfg.EmbeddingDim)
	}
	writeJSON(w, http.StatusOK, embeddingsResponse{
		Object: "list",
		Data: []embeddingEntry{{
			Object:    "embedding",
			Index:     0,
			Embedding: embedding,
		}},
		Model: req.Model,
		Usage: usageInfo{PromptTokens: 1, CompletionTokens: 0, TotalTokens: 1},
	})
}

// handleImageGenerations serves POST /v1/images/generations with a
// deterministic OpenAI-shaped response (JSON request body).
func (s *Server) handleImageGenerations(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeAPIError(w, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error")
		return
	}
	model, err := decodeImageModel(r)
	if err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid request body: "+err.Error(), "invalid_request_error")
		return
	}
	s.recordRequest(&s.imageGenReqs, model)
	if strings.TrimSpace(model) == "" {
		writeAPIError(w, http.StatusBadRequest, "model is required", "invalid_request_error")
		return
	}
	writeImageResponse(w)
}

// handleImageEdits serves POST /v1/images/edits. OpenAI image edits are
// multipart/form-data (the model is a form field alongside the image
// file); JSON edit requests are also accepted for router tests.
func (s *Server) handleImageEdits(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeAPIError(w, http.StatusMethodNotAllowed, "method not allowed", "invalid_request_error")
		return
	}
	model, err := decodeImageModel(r)
	if err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid request body: "+err.Error(), "invalid_request_error")
		return
	}
	s.recordRequest(&s.imageEditsReqs, model)
	if strings.TrimSpace(model) == "" {
		writeAPIError(w, http.StatusBadRequest, "model is required", "invalid_request_error")
		return
	}
	writeImageResponse(w)
}

// writeImageResponse writes the deterministic OpenAI image response.
func writeImageResponse(w http.ResponseWriter) {
	writeJSON(w, http.StatusOK, imagesResponse{
		Created: time.Now().Unix(),
		Data:    []imageEntry{{B64JSON: fakeImageB64JSON}},
	})
}

// decodeImageModel extracts the "model" field of an image request: JSON
// bodies are decoded structurally; multipart/form-data bodies (OpenAI
// /v1/images/edits) are parsed with mime/multipart and the "model" form
// field is returned. File parts are never buffered.
func decodeImageModel(r *http.Request) (string, error) {
	if strings.HasPrefix(r.Header.Get("Content-Type"), "multipart/form-data") {
		return decodeImageModelMultipart(r)
	}
	var req struct {
		Model string `json:"model"`
	}
	if err := decodeRequest(r, &req); err != nil {
		return "", err
	}
	return req.Model, nil
}

// maxFormValueBytes bounds a single multipart form-field value read by the
// fake server (the "model" field is tiny; anything larger is an error).
const maxFormValueBytes = 64 << 10

// decodeImageModelMultipart parses a multipart/form-data body and returns
// the first "model" form-field value. Parts other than "model" are closed
// without buffering their (potentially large) content.
func decodeImageModelMultipart(r *http.Request) (string, error) {
	_, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil {
		return "", fmt.Errorf("malformed multipart Content-Type: %w", err)
	}
	boundary, ok := params["boundary"]
	if !ok || boundary == "" {
		return "", fmt.Errorf("multipart Content-Type has no boundary")
	}
	mr := multipart.NewReader(r.Body, boundary)
	for {
		part, err := mr.NextPart()
		if err != nil {
			if errors.Is(err, io.EOF) {
				return "", nil // no "model" field: the caller reports it missing
			}
			return "", err
		}
		if part.FormName() == "model" {
			val, readErr := io.ReadAll(io.LimitReader(part, maxFormValueBytes+1))
			_ = part.Close()
			if readErr != nil {
				return "", readErr
			}
			if len(val) > maxFormValueBytes {
				return "", fmt.Errorf("multipart form field %q exceeds %d bytes", "model", maxFormValueBytes)
			}
			return string(val), nil
		}
		_ = part.Close()
	}
}

// responseWords splits the canned reply into deterministic stream chunks.
func (s *Server) responseWords() []string {
	words := strings.Fields(s.cfg.ChatReply)
	if len(words) == 0 {
		words = []string{s.cfg.ChatReply}
	}
	if s.cfg.StreamChunks > 0 && len(words) > s.cfg.StreamChunks {
		words = words[:s.cfg.StreamChunks]
	}
	return words
}

// writeChatStream streams an SSE chat completion. It honors
// ChunkDelay between chunks and tracks client-disconnect cancellation via
// the request context.
func (s *Server) writeChatStream(w http.ResponseWriter, r *http.Request, model string) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeAPIError(w, http.StatusInternalServerError, "streaming unsupported", "server_error")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	words := s.responseWords()
	for i, word := range words {
		if !s.awaitChunk(r, flusher) {
			return
		}
		content := word
		if i < len(words)-1 {
			content += " "
		}
		chunk := chatCompletionResponse{
			ID:      "chatcmpl-fake",
			Object:  "chat.completion.chunk",
			Created: time.Now().Unix(),
			Model:   model,
			Choices: []chatChoice{{Index: 0, Delta: &chatChoiceDelta{Content: content}}},
		}
		if i == len(words)-1 {
			stop := "stop"
			chunk.Choices[0].FinishReason = &stop
		}
		if !writeSSEData(w, flusher, chunk) {
			return
		}
	}
	writeSSEDone(w, flusher)
}

// writeTextStream streams an SSE text completion.
func (s *Server) writeTextStream(w http.ResponseWriter, r *http.Request, model string) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeAPIError(w, http.StatusInternalServerError, "streaming unsupported", "server_error")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	words := s.responseWords()
	for i, word := range words {
		if !s.awaitChunk(r, flusher) {
			return
		}
		content := word
		if i < len(words)-1 {
			content += " "
		}
		chunk := textCompletionResponse{
			ID:      "cmpl-fake",
			Object:  "text_completion.chunk",
			Created: time.Now().Unix(),
			Model:   model,
			Choices: []textChoice{{Index: 0, Text: content}},
		}
		if i == len(words)-1 {
			stop := "stop"
			chunk.Choices[0].FinishReason = &stop
		}
		if !writeSSEData(w, flusher, chunk) {
			return
		}
	}
	writeSSEDone(w, flusher)
}

// awaitChunk waits out the configured chunk delay, reporting false (and
// recording a cancellation) when the client disconnects first.
func (s *Server) awaitChunk(r *http.Request, flusher http.Flusher) bool {
	if s.cfg.ChunkDelay <= 0 {
		return r.Context().Err() == nil
	}
	timer := time.NewTimer(s.cfg.ChunkDelay)
	defer timer.Stop()
	select {
	case <-r.Context().Done():
		s.recordCancellation()
		return false
	case <-timer.C:
		return true
	}
}

// writeSSEData writes one SSE data frame and flushes it. It reports false
// when the write failed (client gone).
func writeSSEData(w http.ResponseWriter, flusher http.Flusher, v any) bool {
	data, err := json.Marshal(v)
	if err != nil {
		return false
	}
	if _, err := fmt.Fprintf(w, "data: %s\n\n", data); err != nil {
		return false
	}
	flusher.Flush()
	return true
}

// writeSSEDone terminates an SSE stream.
func writeSSEDone(w http.ResponseWriter, flusher http.Flusher) {
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	flusher.Flush()
}
