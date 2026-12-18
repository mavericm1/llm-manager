// Command fakellama is the acceptance-suite stand-in for llama-server: a
// stdlib-only HTTP engine that speaks the exact b13449 CLI surface the
// llama adapter emits (--model/--host/--port/--no-webui/--alias/--ctx-size/
// --threads/...) and serves /health, /v1/models, /v1/chat/completions and
// /v1/completions (streaming and non-streaming).
//
// It exists so the end-to-end acceptance suite can exercise the full
// llmmgr lifecycle (spawn, health polling, SSE proxying, clean shutdown,
// Pdeathsig supervision) without the 22 MiB real engine binary, which is
// gitignored and absent inside the Nix check sandbox. When the real
// build/out/llama.cpp/*/b13449-r1/llama-server is present, the suite uses
// it instead; fakellama is the hermetic fallback.
//
// Behaviour knobs are baked in via -ldflags "-X main.<var>" at build time
// because the supervisor sanitizes the engine child environment down to
// HOME and TMPDIR only:
//
//	go build -ldflags "-X main.readyDelayMS=1500 -X main.streamIntervalMS=200 -X main.streamChunks=8"
package main

import (
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// Knobs, overridden via -ldflags -X at build time (strings, parsed here).
var (
	readyDelayMS     = "0"  // 503 on /health until this many ms after start
	streamIntervalMS = "50" // pause between SSE chunks
	streamChunks     = "5"  // number of SSE content chunks before [DONE]
)

var (
	readyDelay     time.Duration
	streamInterval time.Duration
	chunkCount     int
	startTime      = time.Now()
	// engineAlias is the --alias value (the router-facing public ID),
	// captured once at startup for the request handlers.
	engineAlias string
)

func main() {
	readyDelay = time.Duration(parseInt(readyDelayMS, 0)) * time.Millisecond
	streamInterval = time.Duration(parseInt(streamIntervalMS, 50)) * time.Millisecond
	chunkCount = int(parseInt(streamChunks, 5))

	opts, err := parseArgs(os.Args[1:])
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(2)
	}
	engineAlias = opts.alias

	// GGUF magic validation: a corrupt model file must fail immediately
	// with a stderr line the llama adapter classifies (ErrClassIncompatibleWeights
	// matches the "invalid magic" marker, mirroring real b13449).
	if err := validateGGUF(opts.model); err != nil {
		fmt.Fprintf(os.Stderr, "%v\n", err)
		os.Exit(1)
	}

	mux := http.NewServeMux()
	srv := &http.Server{Handler: mux, ReadHeaderTimeout: 10 * time.Second}
	mux.HandleFunc("/health", handleHealth)
	mux.HandleFunc("/v1/models", handleModels)
	mux.HandleFunc("/v1/chat/completions", handleChat)
	mux.HandleFunc("/v1/completions", handleCompletions)

	ln, err := net.Listen("tcp", net.JoinHostPort(opts.host, strconv.Itoa(opts.port)))
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: listen %s:%d: %v\n", opts.host, opts.port, err)
		os.Exit(1)
	}
	emitEvent("start", map[string]any{"host": opts.host, "port": opts.port, "model": opts.model, "alias": opts.alias})

	// Clean shutdown on SIGTERM/SIGINT (the supervisor stops engines with
	// a process-group signal); record the stop event for ordering proofs.
	shutdown := make(chan struct{})
	go func() {
		ch := make(chan os.Signal, 1)
		signal.Notify(ch, syscall.SIGTERM, syscall.SIGINT)
		<-ch
		emitEvent("stop", nil)
		_ = srv.Close()
		close(shutdown)
	}()

	if err := srv.Serve(ln); err != nil && err != http.ErrServerClosed {
		fmt.Fprintf(os.Stderr, "error: serve: %v\n", err)
		os.Exit(1)
	}
	<-shutdown
}

type options struct {
	model string
	host  string
	port  int
	alias string
}

// knownFlags is the exact argv surface the llama adapter's BuildCmd emits.
var knownFlags = map[string]bool{
	"--model": true, "--host": true, "--port": true, "--alias": true,
	"--ctx-size": true, "--threads": true, "--n-gpu-layers": true,
	"--parallel": true, "--batch-size": true, "--flash-attn": true,
	"--cache-type-k": true, "--cache-type-v": true, "--mmproj": true,
	"--no-webui": true, "--embeddings": true,
}

// boolFlags never consume a value token.
var boolFlags = map[string]bool{"--no-webui": true, "--embeddings": true}

// parseArgs accepts exactly the argv the llama adapter's BuildCmd emits.
// Unknown flags are rejected (the InvalidArgs classification exists for
// that); value flags consume the next token.
func parseArgs(args []string) (options, error) {
	var o options
	o.host = "127.0.0.1"
	for i := 0; i < len(args); i++ {
		a := args[i]
		if !strings.HasPrefix(a, "-") || a == "-" {
			return o, fmt.Errorf("unexpected positional argument %q", a)
		}
		if !knownFlags[a] {
			return o, fmt.Errorf("unknown argument %q", a)
		}
		if boolFlags[a] {
			continue
		}
		if i+1 >= len(args) {
			return o, fmt.Errorf("missing value for %s", a)
		}
		i++
		v := args[i]
		switch a {
		case "--model":
			o.model = v
		case "--host":
			o.host = v
		case "--port":
			p, err := strconv.Atoi(v)
			if err != nil || p < 1 || p > 65535 {
				return o, fmt.Errorf("invalid value for --port: %q", v)
			}
			o.port = p
		case "--alias":
			o.alias = v
		}
		// All other value flags are accepted and ignored.
	}
	if o.model == "" {
		return o, fmt.Errorf("--model is required")
	}
	if o.port == 0 {
		return o, fmt.Errorf("--port is required")
	}
	return o, nil
}

func validateGGUF(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("failed to open GGUF file '%s' (No such file or directory)", path)
	}
	defer func() { _ = f.Close() }()
	var magic [4]byte
	if _, err := f.Read(magic[:]); err != nil {
		return fmt.Errorf("failed to read GGUF header: %v", err)
	}
	if string(magic[:]) != "GGUF" {
		return fmt.Errorf("invalid magic characters: '%s', expected 'GGUF'", string(magic[:]))
	}
	return nil
}

func handleHealth(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if time.Since(startTime) < readyDelay {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error":{"code":503,"message":"Loading model"}}`))
		return
	}
	_, _ = w.Write([]byte(`{"status":"ok"}`))
}

func handleModels(w http.ResponseWriter, _ *http.Request) {
	id := engineAlias
	if id == "" {
		id = "fakellama"
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"object": "list",
		"data": []map[string]any{{
			"id":       id,
			"object":   "model",
			"created":  startTime.Unix(),
			"owned_by": "fakellama",
		}},
	})
}

type completionRequest struct {
	Model     string              `json:"model"`
	Messages  []map[string]string `json:"messages"`
	Stream    bool                `json:"stream"`
	MaxTokens int                 `json:"max_tokens"`
}

func handleChat(w http.ResponseWriter, r *http.Request) {
	serveCompletion(w, r, "chat.completion")
}

func handleCompletions(w http.ResponseWriter, r *http.Request) {
	serveCompletion(w, r, "completion")
}

func serveCompletion(w http.ResponseWriter, r *http.Request, object string) {
	var req completionRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid request body")
		return
	}
	emitEvent("request", map[string]any{"path": r.URL.Path, "stream": req.Stream, "model": req.Model})

	modelID := engineAlias
	if modelID == "" {
		modelID = "fakellama"
	}
	if req.Stream {
		writeSSE(w, r, object, modelID)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"id":      "chatcmpl-fakellama",
		"object":  object,
		"created": startTime.Unix(),
		"model":   modelID,
		"choices": []map[string]any{{
			"index":         0,
			"message":       map[string]string{"role": "assistant", "content": "fake engine response"},
			"finish_reason": "stop",
		}},
		"usage": map[string]any{"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
	})
}

func writeSSE(w http.ResponseWriter, r *http.Request, object, modelID string) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeOpenAIError(w, http.StatusInternalServerError, "server_error", "streaming unsupported")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	chunks := chunkCount
	if chunks < 1 {
		chunks = 1
	}
	for i := 0; i < chunks; i++ {
		select {
		case <-r.Context().Done():
			emitEvent("client-gone", map[string]any{"path": r.URL.Path, "chunk": i})
			return
		case <-time.After(streamInterval):
		}
		payload := map[string]any{
			"id":      "chatcmpl-fakellama",
			"object":  "chat.completion.chunk",
			"created": startTime.Unix(),
			"model":   modelID,
			"choices": []map[string]any{{
				"index": 0,
				"delta": map[string]string{"content": "fake stream chunk " + strconv.Itoa(i)},
			}},
		}
		data, merr := json.Marshal(payload)
		if merr != nil {
			return
		}
		if _, err := fmt.Fprintf(w, "data: %s\n\n", data); err != nil {
			return
		}
		flusher.Flush()
	}
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	flusher.Flush()
	emitEvent("stream-done", map[string]any{"path": r.URL.Path})
}

func writeOpenAIError(w http.ResponseWriter, status int, errType, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{"message": message, "type": errType, "param": nil, "code": nil},
	})
}

func emitEvent(event string, fields map[string]any) {
	rec := map[string]any{"event": event, "ts": time.Now().UTC().Format(time.RFC3339Nano)}
	for k, v := range fields {
		rec[k] = v
	}
	data, _ := json.Marshal(rec)
	_, _ = fmt.Fprintf(os.Stdout, "fakellama: %s\n", data)
}

func parseInt(s string, def int64) int64 {
	v, err := strconv.ParseInt(strings.TrimSpace(s), 10, 64)
	if err != nil {
		return def
	}
	return v
}
