package router

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/llm-manager/llm-manager/internal/config"
	"github.com/llm-manager/llm-manager/internal/engines/adapters"
	"github.com/llm-manager/llm-manager/internal/engines/adapters/llama"
	"github.com/llm-manager/llm-manager/internal/engines/supervisor"
	"github.com/llm-manager/llm-manager/internal/store"
)

// This file is the workstream 1N real-binary gate: it wires the production
// supervisor.Supervisor + the llama-server adapter + the REAL Phase-0
// llama-server binary (build/out/llama.cpp/*/b13449-r1/llama-server,
// gitignored — absent inside the Nix check sandbox, where the test skips
// cleanly) behind the OpenAI-compatible Router and drives the full surface:
// /healthz, /v1/models (unloaded), concurrent cold chat completions
// (non-streaming + SSE stream), /v1/models (ready) and a clean Close that
// reaps the child.

// findRealLlamaServer locates the Phase-0 static llama-server binary,
// preferring the AVX2 build and falling back to the generic build. It
// returns ("", "") when neither exists.
func findRealLlamaServer() (variant, path string) {
	candidates := []struct {
		variant  string
		relative string
	}{
		{"cpu-avx2", "../../build/out/llama.cpp/cpu-avx2/b13449-r1/llama-server"},
		{"cpu-generic", "../../build/out/llama.cpp/cpu-generic/b13449-r1/llama-server"},
	}
	for _, c := range candidates {
		abs, err := filepath.Abs(c.relative)
		if err != nil {
			continue
		}
		st, err := os.Stat(abs)
		if err != nil || st.IsDir() || st.Mode()&0o111 == 0 {
			continue
		}
		return c.variant, abs
	}
	return "", ""
}

func fileSHA256Real(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// supervisorLoader wraps the production supervisor and records started
// handles for reaping assertions.
type supervisorLoader struct {
	inner *supervisor.Supervisor

	mu      sync.Mutex
	handles []adapters.ProcessHandle
}

// Start implements adapters.WorkloadLoader.
func (l *supervisorLoader) Start(ctx context.Context, w adapters.Workload) (adapters.ProcessHandle, error) {
	h, err := l.inner.Start(ctx, w)
	if h != nil {
		l.mu.Lock()
		l.handles = append(l.handles, h)
		l.mu.Unlock()
	}
	return h, err
}

func (l *supervisorLoader) snapshot() []adapters.ProcessHandle {
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make([]adapters.ProcessHandle, len(l.handles))
	copy(out, l.handles)
	return out
}

func (l *supervisorLoader) last() adapters.ProcessHandle {
	snap := l.snapshot()
	if len(snap) == 0 {
		return nil
	}
	return snap[len(snap)-1]
}

func tailOf(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return "...[truncated]\n" + s[len(s)-max:]
}

func TestRealLlamaServerRouter(t *testing.T) {
	variant, bin := findRealLlamaServer()
	if bin == "" {
		t.Skip("real llama-server binary not found under build/out/ (gitignored; skips inside the Nix check sandbox)")
	}
	modelPath, err := filepath.Abs("../../testdata/models/stories260K-f32.gguf")
	if err != nil {
		t.Fatalf("resolve model path: %v", err)
	}
	st, err := os.Stat(modelPath)
	if err != nil {
		// testdata/ is git-tracked: a missing fixture is a repo error.
		t.Fatalf("model %s missing (testdata is tracked in git): %v", modelPath, err)
	}
	modelDigest, err := fileSHA256Real(modelPath)
	if err != nil {
		t.Fatalf("hash model: %v", err)
	}

	// Production supervisor over the real binary.
	paths := config.PathsFromRoot(t.TempDir())
	reg := adapters.NewRegistry()
	llamaAdapter := llama.NewAdapter(nil)
	if err := reg.Register(llamaAdapter); err != nil {
		t.Fatalf("register llama adapter: %v", err)
	}
	sup, err := supervisor.NewSupervisor(supervisor.Config{
		Paths:              paths,
		Registry:           reg,
		StartupTimeout:     180 * time.Second, // model load on slow machines
		HealthPollInterval: 250 * time.Millisecond,
		ShutdownGrace:      15 * time.Second,
	})
	if err != nil {
		t.Fatalf("NewSupervisor: %v", err)
	}
	loader := &supervisorLoader{inner: sup}

	const publicID = "stories-router"
	w := adapters.Workload{
		ID: "real-router-workload",
		ModelSet: store.ModelSet{
			SetDigest: strings.Repeat("d", 64),
			Format:    "gguf",
			Origin:    store.OriginHub,
			BaseDir:   filepath.Dir(modelPath),
			Metadata:  store.GGUFMetadata{Architecture: "llama"},
		},
		Members: []adapters.ResolvedMember{{
			Role:         adapters.RoleWeights,
			RelativePath: "stories260K-f32.gguf",
			AbsPath:      modelPath,
			Size:         st.Size(),
			SHA256:       modelDigest,
		}},
		Engine: adapters.EngineRef{
			Digest:                 strings.Repeat("b", 64),
			ExecutablePath:         bin,
			Name:                   "llama.cpp",
			Variant:                variant,
			Version:                "b13449-r1",
			Adapter:                llama.AdapterName,
			AdapterVersion:         llama.AdapterVersion,
			Backend:                "cpu",
			Linkage:                adapters.LinkageFullyStatic,
			Origin:                 adapters.OriginRegistry,
			SupportedArchitectures: nil, // unknown: never assume compatibility
		},
		Options:       adapters.RuntimeOptions{ContextSize: 512, Threads: 2},
		PublicModelID: publicID,
	}
	if err := w.Validate(); err != nil {
		t.Fatalf("workload invalid: %v", err)
	}

	entry := CatalogEntry{
		PublicID:     publicID,
		Workload:     w,
		Capabilities: llamaAdapter.Capabilities(w.Engine),
		Provisioned:  true,
		Adapter:      llamaAdapter,
	}
	catalog, err := NewCatalog(entry)
	if err != nil {
		t.Fatalf("NewCatalog: %v", err)
	}
	rt, err := NewRouter(Config{
		Host:            "127.0.0.1",
		LoadTimeout:     180 * time.Second,
		MinResidency:    time.Second,
		ShutdownTimeout: 30 * time.Second,
	}, catalog, loader)
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	srv := httptest.NewServer(rt.Handler())
	t.Cleanup(srv.Close)
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
		defer cancel()
		_ = rt.Close(ctx) // idempotent; safety net on failure paths
	})

	client := &http.Client{Timeout: 300 * time.Second}

	// 1. /healthz is healthy independently of cold model state.
	resp, err := client.Get(srv.URL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /healthz = %d, want 200: %s", resp.StatusCode, body)
	}

	// 2. /v1/models reports the provisioned model as "unloaded" (cold).
	if got := modelsStatuses(t, srv)[publicID]; got != StatusUnloaded {
		t.Fatalf("GET /v1/models (cold) status = %q, want unloaded", got)
	}

	// 3. Concurrent cold chat completions: one non-streaming and one SSE
	//    stream. Both coalesce into ONE engine start.
	type outcome struct {
		status int
		body   string
	}
	nonStream := make(chan outcome, 1)
	stream := make(chan outcome, 1)

	go func() {
		resp, err := client.Post(srv.URL+"/v1/chat/completions", "application/json",
			strings.NewReader(`{"model":"`+publicID+`","messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":16,"stream":false}`))
		if err != nil {
			nonStream <- outcome{-1, err.Error()}
			return
		}
		defer func() { _ = resp.Body.Close() }()
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		nonStream <- outcome{resp.StatusCode, string(b)}
	}()
	go func() {
		req, err := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions",
			strings.NewReader(`{"model":"`+publicID+`","messages":[{"role":"user","content":"The quick"}],"max_tokens":16,"stream":true}`))
		if err != nil {
			stream <- outcome{-1, err.Error()}
			return
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := client.Do(req)
		if err != nil {
			stream <- outcome{-1, err.Error()}
			return
		}
		defer func() { _ = resp.Body.Close() }()
		if resp.StatusCode != http.StatusOK {
			b, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
			stream <- outcome{resp.StatusCode, string(b)}
			return
		}
		var sse strings.Builder
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			sse.WriteString(scanner.Text())
			sse.WriteString("\n")
		}
		stream <- outcome{http.StatusOK, sse.String()}
	}()

	var ns outcome
	select {
	case ns = <-nonStream:
	case <-time.After(280 * time.Second):
		t.Fatal("non-streaming completion timed out")
	}
	if ns.status != http.StatusOK {
		t.Fatalf("non-streaming completion = %d, want 200: %s", ns.status, ns.body)
	}
	var chat struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal([]byte(ns.body), &chat); err != nil {
		t.Fatalf("parse non-streaming completion: %v\nbody: %s", err, ns.body)
	}
	if len(chat.Choices) == 0 || strings.TrimSpace(chat.Choices[0].Message.Content) == "" {
		t.Errorf("non-streaming completion has no content: %s", tailOf(ns.body, 500))
	}

	var ss outcome
	select {
	case ss = <-stream:
	case <-time.After(280 * time.Second):
		t.Fatal("streaming completion timed out")
	}
	if ss.status != http.StatusOK {
		t.Fatalf("streaming completion = %d, want 200: %s", ss.status, ss.body)
	}
	if !strings.Contains(ss.body, "data: {") {
		t.Errorf("SSE stream contains no data chunks: %s", tailOf(ss.body, 500))
	}
	if !strings.Contains(ss.body, "data: [DONE]") {
		t.Errorf("SSE stream does not end with data: [DONE]: %s", tailOf(ss.body, 500))
	}

	// Exactly ONE engine process served both concurrent cold requests.
	if got := len(loader.snapshot()); got != 1 {
		t.Errorf("engine starts = %d, want 1 (single-flight coalescing)", got)
	}

	// 4. /v1/models now reports the resident model as "ready".
	if got := modelsStatuses(t, srv)[publicID]; got != StatusReady {
		t.Fatalf("GET /v1/models (warm) status = %q, want ready", got)
	}

	// 5. Router.Close gracefully stops the resident and the supervisor
	//    reaps the child completely.
	h := loader.last()
	if h == nil {
		t.Fatal("no engine handle recorded")
	}
	pid := h.PID()
	closeCtx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	if err := rt.Close(closeCtx); err != nil {
		t.Fatalf("Router.Close: %v", err)
	}
	// The child must be fully reaped: signaling it now fails with ESRCH.
	deadline := time.After(10 * time.Second)
	for {
		if err := syscall.Kill(pid, 0); err != nil {
			if errors.Is(err, syscall.ESRCH) {
				break
			}
			t.Fatalf("signal pid %d: %v", pid, err)
		}
		select {
		case <-deadline:
			t.Fatalf("child pid %d was not reaped after Close", pid)
		case <-time.After(50 * time.Millisecond):
		}
	}
}
