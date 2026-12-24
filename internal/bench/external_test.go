package bench

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/mavericm1/llm-manager/internal/config"
	"github.com/mavericm1/llm-manager/internal/engines/adapters"
	"github.com/mavericm1/llm-manager/internal/engines/adapters/external"
)

type recordingExternalLoader struct {
	mu           sync.Mutex
	seenModelIDs []string
}

func (l *recordingExternalLoader) Start(_ context.Context, w adapters.Workload) (adapters.ProcessHandle, error) {
	srv := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.NotFound(rw, r)
			return
		}
		var body struct {
			Model string `json:"model"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(rw, err.Error(), http.StatusBadRequest)
			return
		}
		l.mu.Lock()
		l.seenModelIDs = append(l.seenModelIDs, body.Model)
		l.mu.Unlock()

		rw.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := rw.(http.Flusher)
		for _, tok := range []string{"hello ", "external ", "world"} {
			_, _ = fmt.Fprintf(rw, "data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\n", tok)
			if flusher != nil {
				flusher.Flush()
			}
		}
		_, _ = fmt.Fprint(rw, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	}))
	return &recordingExternalHandle{
		id:       w.ID,
		workload: w,
		srv:      srv,
		done:     make(chan adapters.ExitResult, 1),
	}, nil
}

func (l *recordingExternalLoader) models() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make([]string, len(l.seenModelIDs))
	copy(out, l.seenModelIDs)
	return out
}

type recordingExternalHandle struct {
	id       string
	workload adapters.Workload
	srv      *httptest.Server
	once     sync.Once
	stopped  bool
	mu       sync.Mutex
	done     chan adapters.ExitResult
}

func (h *recordingExternalHandle) ID() string                  { return h.id }
func (h *recordingExternalHandle) Workload() adapters.Workload { return h.workload }
func (h *recordingExternalHandle) ResidencyKey() string        { return h.workload.ResidencyKey() }
func (h *recordingExternalHandle) Endpoint() string            { return h.srv.URL }
func (h *recordingExternalHandle) PID() int                    { return os.Getpid() }
func (h *recordingExternalHandle) State() adapters.InstanceState {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.stopped {
		return adapters.StateStopped
	}
	return adapters.StateReady
}
func (h *recordingExternalHandle) Wait() <-chan adapters.ExitResult { return h.done }
func (h *recordingExternalHandle) LogPath() string                  { return "" }
func (h *recordingExternalHandle) LogTail(int) string               { return "" }
func (h *recordingExternalHandle) Stop(_ context.Context) error {
	h.once.Do(func() {
		h.srv.Close()
		h.mu.Lock()
		h.stopped = true
		h.mu.Unlock()
		h.done <- adapters.ExitResult{Intentional: true}
		close(h.done)
	})
	return nil
}

func TestRunServerBenchmarkExternalModelIDAndDistinctKeys(t *testing.T) {
	binPath := filepath.Join(t.TempDir(), "shared-external-bin")
	if err := os.WriteFile(binPath, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatalf("write fake binary: %v", err)
	}
	execSHA, resolvedExec, err := config.HashExternalExecutable(binPath)
	if err != nil {
		t.Fatalf("HashExternalExecutable: %v", err)
	}

	defA := config.ExternalEngineConfig{
		Executable:      binPath,
		Formats:         []string{"gguf"},
		Backend:         "cpu",
		UpstreamModelID: "upstream-model-a",
		Args:            []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}", "--mode", "fast"},
		Capabilities:    config.ExternalCapabilitiesConfig{ChatCompletions: true},
	}
	defB := config.ExternalEngineConfig{
		Executable:      binPath,
		Formats:         []string{"gguf"},
		Backend:         "cpu",
		UpstreamModelID: "upstream-model-b",
		Args:            []string{"--host", "${HOST}", "--port", "${PORT}", "--model", "${MODEL_PATH}", "--mode", "accurate"},
		Capabilities:    config.ExternalCapabilitiesConfig{ChatCompletions: true},
	}

	adapterA, err := external.NewAdapter("ext-a", defA, nil)
	if err != nil {
		t.Fatalf("NewAdapter A: %v", err)
	}
	adapterB, err := external.NewAdapter("ext-b", defB, nil)
	if err != nil {
		t.Fatalf("NewAdapter B: %v", err)
	}

	base := testWorkload(t)
	makeExternalWorkload := func(name string, def config.ExternalEngineConfig, publicID string) adapters.Workload {
		w := base
		w.PublicModelID = publicID
		w.Engine = adapters.EngineRef{
			Digest:           config.CanonicalIdentityDigest(name, def, execSHA, resolvedExec),
			ExecutableSHA256: execSHA,
			ExecutablePath:   binPath,
			Name:             config.FormatExternalEnginePolicy(name),
			Variant:          def.Backend,
			Version:          "external",
			Adapter:          external.AdapterName(name),
			AdapterVersion:   external.AdapterVersion,
			Backend:          def.Backend,
			Linkage:          adapters.LinkageExternal,
			Origin:           adapters.OriginExternal,
		}
		if err := w.Validate(); err != nil {
			t.Fatalf("external workload %s invalid: %v", name, err)
		}
		return w
	}

	wA := makeExternalWorkload("ext-a", defA, "public-model")
	wB := makeExternalWorkload("ext-b", defB, "public-model")

	// 1. Explicit translated ModelID overrides PublicModelID and default.
	loaderA := &recordingExternalLoader{}
	translatedA := adapterA.TranslateModelID(wA.PublicModelID, wA)
	recA, err := RunServerBenchmark(context.Background(), ServerConfig{
		Loader:       loaderA,
		Workload:     wA,
		ModelID:      translatedA,
		Hardware:     sampleSnapshot(),
		PromptTokens: 8,
		GenTokens:    4,
		Runs:         2,
		Warmup:       1,
	})
	if err != nil {
		t.Fatalf("RunServerBenchmark A: %v", err)
	}
	for _, seen := range loaderA.models() {
		if seen != "upstream-model-a" {
			t.Errorf("server A saw model %q, want %q", seen, "upstream-model-a")
		}
	}

	// 2. Second external config sharing the exact same executable produces a distinct KeyHash.
	loaderB := &recordingExternalLoader{}
	translatedB := adapterB.TranslateModelID(wB.PublicModelID, wB)
	recB, err := RunServerBenchmark(context.Background(), ServerConfig{
		Loader:       loaderB,
		Workload:     wB,
		ModelID:      translatedB,
		Hardware:     sampleSnapshot(),
		PromptTokens: 8,
		GenTokens:    4,
		Runs:         2,
		Warmup:       1,
	})
	if err != nil {
		t.Fatalf("RunServerBenchmark B: %v", err)
	}
	for _, seen := range loaderB.models() {
		if seen != "upstream-model-b" {
			t.Errorf("server B saw model %q, want %q", seen, "upstream-model-b")
		}
	}
	if recA.Key.ExecutableSHA256 != recB.Key.ExecutableSHA256 {
		t.Fatalf("expected identical ExecutableSHA256, got %q vs %q", recA.Key.ExecutableSHA256, recB.Key.ExecutableSHA256)
	}
	if recA.Key.EngineDigest == recB.Key.EngineDigest {
		t.Fatalf("two distinct external configs sharing one executable collided on EngineDigest %q", recA.Key.EngineDigest)
	}
	if recA.KeyHash == recB.KeyHash {
		t.Fatalf("two distinct external configs sharing one executable collided on KeyHash %q", recA.KeyHash)
	}

	// Verify both records persist without overwriting each other in bench.Store.
	st := NewStore(config.PathsFromRoot(t.TempDir()))
	if err := st.Save(context.Background(), recA); err != nil {
		t.Fatalf("save recA: %v", err)
	}
	if err := st.Save(context.Background(), recB); err != nil {
		t.Fatalf("save recB: %v", err)
	}
	listed, err := st.List(context.Background(), QueryFilter{})
	if err != nil {
		t.Fatalf("list records: %v", err)
	}
	if len(listed) != 2 {
		t.Fatalf("store contains %d records, want 2 (no collision)", len(listed))
	}

	// 3. Fallback order: empty ServerConfig.ModelID uses Workload.PublicModelID, then "llmmgr-bench".
	loaderPub := &recordingExternalLoader{}
	if _, err := RunServerBenchmark(context.Background(), ServerConfig{
		Loader:       loaderPub,
		Workload:     wA,
		Hardware:     sampleSnapshot(),
		PromptTokens: 8,
		GenTokens:    4,
		Runs:         1,
		Warmup:       0,
	}); err != nil {
		t.Fatalf("RunServerBenchmark fallback PublicModelID: %v", err)
	}
	if got := loaderPub.models(); len(got) != 1 || got[0] != "public-model" {
		t.Errorf("PublicModelID fallback sent %v, want [public-model]", got)
	}

	loaderDef := &recordingExternalLoader{}
	wNoPub := wA
	wNoPub.PublicModelID = ""
	if _, err := RunServerBenchmark(context.Background(), ServerConfig{
		Loader:       loaderDef,
		Workload:     wNoPub,
		Hardware:     sampleSnapshot(),
		PromptTokens: 8,
		GenTokens:    4,
		Runs:         1,
		Warmup:       0,
	}); err != nil {
		t.Fatalf("RunServerBenchmark fallback default: %v", err)
	}
	if got := loaderDef.models(); len(got) != 1 || got[0] != "llmmgr-bench" {
		t.Errorf("default fallback sent %v, want [llmmgr-bench]", got)
	}
}
